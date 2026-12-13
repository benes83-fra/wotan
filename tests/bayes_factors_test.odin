package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Bayes factors in wotan/bayes on real data, against 40-digit references
// (mpmath) computed by formulas independent of wotan's:
//
// - ttest_bf / ttest_bf_t: Student's sleep data (paired and two-sample),
//   Darwin's Zea mays differences, the Nile before and after 1899, and t
//   statistics up to n = 10000, whole line and intervals (reference: the g
//   integral over g, and the δ integral with the noncentral t density in
//   its 1F1 form); BayesFactor's printed 17.25888 for the sleep data;
// - correlation_bf / correlation_bf_r: the sleep groups and the Nile
//   against the year, r up to 0.999 (reference: hyp2f1's closed form and Ly
//   et al.'s A + B likelihood);
// - proportion_bf: Mendel's round peas against 3/4, Berkeley's admissions,
//   the sleep data's signs;
// - contingency_bf: Berkeley's admissions by sex, hair against eye colour,
//   Fisher's tea tasting, every sampling plan, a = 1 and 2 (reference: the
//   marginal likelihoods derived afresh, the Poisson total by quadrature,
//   the hypergeometric by enumeration);
// - regression_bf / regression_bf_r2: Swiss fertility 1888 on four sets of
//   predictors with Zellner-Siow (r = √2/4, 1), hyper-g, hyper-g/n and
//   fixed-g priors (reference: R² in 40 digits, hyper-g's 2F1 form,
//   quadrature over g);
// - identities that hold exactly: the two halves of a one-sided test
//   average to the two-sided Bayes factor, the δ integral over a huge
//   interval equals the g integral, columns fixed equals rows fixed of the
//   transpose;
// - bridge_sampling on NUTS draws: the Nile's normal model and a conjugate
//   regression of Swiss fertility (7 parameters) against their exact
//   evidences; ok = false for invalid input.
bayes_factors_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: Bayes factors ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	worst :: proc(w: ^f64, where_: ^string, got, want: f64, name: string) {
		e := abs(got - want) / max(abs(want), 1)
		if math.is_nan(e) {e = math.inf_f64(1)}
		if e > w^ {w^, where_^ = e, name}
	}
	TOL :: 1e-11

	// 1. t-tests
	{
		w, where_ := 0.0, ""
		n_data := 0
		for c, k in _BF_T {
			got, ok := by.ttest_bf_t(c.t, c.n1, c.n2, c.r, c.lo, c.hi)
			if !ok {got = math.nan_f64()}
			worst(&w, &where_, got, c.want, fmt.tprintf("t case %d", k))
			if c.data == 0 {continue}
			// the same from the data
			d: f64
			switch c.data {
			case 1:
				d, ok = by.ttest_bf(
					_BF_SLEEP2[:],
					_BF_SLEEP1[:],
					paired = true,
					r = c.r,
					lo = c.lo,
					hi = c.hi,
				)
			case 2:
				d, ok = by.ttest_bf(_BF_SLEEP2[:], _BF_SLEEP1[:], r = c.r, lo = c.lo, hi = c.hi)
			case 3:
				d, ok = by.ttest_bf(_BF_DARWIN[:], r = c.r, lo = c.lo, hi = c.hi)
			case 4:
				d, ok = by.ttest_bf(_BF_NILE[:28], _BF_NILE[28:], r = c.r, lo = c.lo, hi = c.hi)
			}
			if !ok {d = math.nan_f64()}
			worst(&w, &where_, d, c.want, fmt.tprintf("t case %d from data", k))
			n_data += 1
		}
		// BayesFactor's ttestBF(sleep, paired = TRUE) prints 17.25888
		sleep, _ := by.ttest_bf(_BF_SLEEP2[:], _BF_SLEEP1[:], paired = true)
		printed := math.round(math.exp(sleep) * 1e5) / 1e5
		// a one-sided test's halves average to the two-sided Bayes factor;
		// the δ integral over a huge interval is the g integral
		ident := 0.0
		for c in _BF_T {
			if !math.is_inf(c.lo) || !math.is_inf(c.hi) {continue}
			two := c.want
			pos, _ := by.ttest_bf_t(c.t, c.n1, c.n2, c.r, lo = 0)
			neg, _ := by.ttest_bf_t(c.t, c.n1, c.n2, c.r, hi = 0)
			ident = max(ident, abs(math.ln(0.5 * math.exp(pos) + 0.5 * math.exp(neg)) - two))
			big, _ := by.ttest_bf_t(c.t, c.n1, c.n2, c.r, lo = -1e300, hi = 1e300)
			ident = max(ident, abs(big - two))
		}
		// far t with few observations: the noncentral t density's peak is
		// narrow there
		for c in ([][3]f64{{200, 30, 0}, {40, 3, 0}, {-60, 4, 5}, {1e4, 1e6, 0}}) {
			two, _ := by.ttest_bf_t(c[0], int(c[1]), int(c[2]))
			big, _ := by.ttest_bf_t(c[0], int(c[1]), int(c[2]), lo = -1e300, hi = 1e300)
			ident = max(ident, abs(big - two) / max(1, abs(two)))
		}
		expect(
			&passed,
			&total,
			w < TOL && printed == 17.25888 && ident < 1e-11,
			fmt.tprintf(
				"ttest_bf: %d cases (%d from data) against 40-digit references (worst %.1e at %s); BayesFactor's 17.25888 for the sleep data; one-sided halves and the δ integral, up to t = 10⁴, agree with the g integral (%.1e)",
				len(_BF_T),
				n_data,
				w,
				where_,
				ident,
			),
		)
	}

	// 2. correlation
	{
		w, where_ := 0.0, ""
		years: [100]f64
		for &y, i in years {y = f64(1871 + i)}
		ident := 0.0
		for c, k in _BF_C {
			got, ok := by.correlation_bf_r(c.r, c.n, c.kappa, c.lo, c.hi)
			if !ok {got = math.nan_f64()}
			worst(&w, &where_, got, c.want, fmt.tprintf("r case %d", k))
			d: f64
			switch c.data {
			case 1:
				d, ok = by.correlation_bf(_BF_SLEEP1[:], _BF_SLEEP2[:], c.kappa, c.lo, c.hi)
				worst(
					&w,
					&where_,
					d if ok else math.nan_f64(),
					c.want,
					fmt.tprintf("r case %d from data", k),
				)
			case 2:
				d, ok = by.correlation_bf(years[:], _BF_NILE[:], c.kappa, c.lo, c.hi)
				worst(
					&w,
					&where_,
					d if ok else math.nan_f64(),
					c.want,
					fmt.tprintf("r case %d from data", k),
				)
			}
			if c.lo == -1 && c.hi == 1 {
				// the integral over the whole range against the closed form,
				// and the two halves (prior probability 1/2 each)
				full, _ := by.correlation_bf_r(c.r, c.n, c.kappa, -1, 0.9999999999999999)
				pos, _ := by.correlation_bf_r(c.r, c.n, c.kappa, lo = 0)
				neg, _ := by.correlation_bf_r(c.r, c.n, c.kappa, hi = 0)
				ident = max(
					ident,
					abs(math.ln(0.5 * math.exp(pos) + 0.5 * math.exp(neg)) - c.want),
				)
				ident = max(ident, abs(full - c.want))
			}
		}
		expect(
			&passed,
			&total,
			w < TOL && ident < 1e-11,
			fmt.tprintf(
				"correlation_bf: %d cases against 40-digit references (worst %.1e at %s); the integral of the exact likelihood matches the closed form (%.1e)",
				len(_BF_C),
				w,
				where_,
				ident,
			),
		)
	}

	// 3. proportion
	{
		w, where_ := 0.0, ""
		ident := 0.0
		for c, k in _BF_P {
			got, ok := by.proportion_bf(c.y, c.n, c.p0, c.r, c.lo, c.hi)
			if !ok {got = math.nan_f64()}
			worst(&w, &where_, got, c.want, fmt.tprintf("p case %d", k))
			if c.lo == 0 && c.hi == 1 {
				// the halves below and above p0, weighted by their prior
				// probabilities (1/2 each: the logistic prior is centred on p0)
				up, _ := by.proportion_bf(c.y, c.n, c.p0, c.r, lo = c.p0)
				dn, _ := by.proportion_bf(c.y, c.n, c.p0, c.r, hi = c.p0)
				ident = max(ident, abs(math.ln(0.5 * math.exp(up) + 0.5 * math.exp(dn)) - c.want))
			}
		}
		expect(
			&passed,
			&total,
			w < TOL && ident < 1e-11,
			fmt.tprintf(
				"proportion_bf: %d cases against 40-digit references (worst %.1e at %s); halves average to the two-sided value (%.1e)",
				len(_BF_P),
				w,
				where_,
				ident,
			),
		)
	}

	// 4. contingency tables
	{
		w, where_ := 0.0, ""
		count := 0
		transposed := true
		for c, k in _BF_CT {
			tab := _BF_TABLES[c.table]
			for s in by.Contingency_Sampling {
				want := c.want[s]
				if math.is_nan(want) {continue}
				got, ok := by.contingency_bf(tab.counts[:tab.rows * tab.cols], tab.cols, s, c.a)
				if !ok {got = math.nan_f64()}
				worst(&w, &where_, got, want, fmt.tprintf("table %d %v a = %v", c.table, s, c.a))
				count += 1
			}
			// the transpose with rows fixed is the table with columns fixed
			tr: [16]f64
			for i in 0 ..< tab.rows {for j in 0 ..< tab.cols {tr[j * tab.rows + i] = tab.counts[i * tab.cols + j]}}
			a1, _ := by.contingency_bf(
				tab.counts[:tab.rows * tab.cols],
				tab.cols,
				.Cols_Fixed,
				c.a,
			)
			a2, _ := by.contingency_bf(tr[:tab.rows * tab.cols], tab.rows, .Rows_Fixed, c.a)
			transposed &= a1 == a2
			_ = k
		}
		expect(
			&passed,
			&total,
			w < TOL && transposed,
			fmt.tprintf(
				"contingency_bf: %d values (3 tables, 5 sampling plans, a = 1, 2) against marginal likelihoods derived afresh (worst %.1e at %s); columns fixed = rows fixed of the transpose",
				count,
				w,
				where_,
			),
		)
	}

	// 5. regression
	{
		w, where_ := 0.0, ""
		wr2 := 0.0
		priors := [5]by.G_Prior {
			by.ZELLNER_SIOW,
			{kind = .Zellner_Siow, r = 1},
			by.HYPER_G,
			by.HYPER_G_N,
			{kind = .Fixed_g, g = 47},
		}
		n := len(_BF_SWISS)
		for c, k in _BF_R {
			p := len(c.cols)
			x := make([]f64, n * p)
			y := make([]f64, n)
			defer {delete(x); delete(y)}
			for i in 0 ..< n {
				y[i] = _BF_SWISS[i][0]
				for j in 0 ..< p {x[i * p + j] = _BF_SWISS[i][c.cols[j]]}
			}
			for pr, m in priors {
				got, r2, ok := by.regression_bf(x, y, p, pr)
				if !ok {got = math.nan_f64()}
				worst(&w, &where_, got, c.want[m], fmt.tprintf("model %d prior %d", k, m))
				wr2 = max(wr2, abs(r2 - c.r2))
				g2, ok2 := by.regression_bf_r2(c.r2, n, p, pr)
				worst(
					&w,
					&where_,
					g2 if ok2 else math.nan_f64(),
					c.want[m],
					fmt.tprintf("model %d prior %d from R²", k, m),
				)
			}
		}
		expect(
			&passed,
			&total,
			w < TOL && wr2 < 1e-13,
			fmt.tprintf(
				"regression_bf: Swiss fertility on %d sets of predictors, 5 priors, from data and from R² (R² within %.1e) against 40-digit references (worst %.1e at %s)",
				len(_BF_R),
				wr2,
				w,
				where_,
			),
		)
	}

	// 6. bridge sampling
	{
		nig := _Bf_Nig{_BF_NILE[:], {900, 0.1, 3, 60000}}
		exact1 := by.normal_log_evidence(nig.prior, _BF_NILE[:])
		r1, ok1 := by.sample(_bf_nile_lp, &nig, 2, {init = []f64{900, 10}})
		defer by.sample_result_destroy(&r1)
		b1, bok1 := by.bridge_sampling(_bf_nile_lp, &nig, r1.samples, 2, r1.chains)

		rg := _Bf_Reg{2, 50}
		n := len(_BF_SWISS)
		// exact: y ~ t_{2a}(0, (b/a)(I + X V0 Xᵀ))
		sc := make([]f64, n * n)
		loc := make([]f64, n)
		y := make([]f64, n)
		defer {delete(sc); delete(loc); delete(y)}
		for i in 0 ..< n {
			y[i] = _BF_SWISS[i][0]
			for k in 0 ..< n {
				s := _BF_V0[0] + (1 if i == k else 0)
				for j in 1 ..< 6 {s += _BF_V0[j] * _BF_SWISS[i][j] * _BF_SWISS[k][j]}
				sc[i * n + k] = rg.b / rg.a * s
			}
		}
		exact2 := st.mv_t_logpdf(st.Mv_T{2 * rg.a, loc, sc}, y)
		init := []f64{60, 0, 0, 0, 0, 0, 4}
		r2, ok2 := by.sample(_bf_reg_lp, &rg, 7, {init = init, warmup = 2000, draws = 2000})
		defer by.sample_result_destroy(&r2)
		b2, bok2 := by.bridge_sampling(_bf_reg_lp, &rg, r2.samples, 7, r2.chains)
		lp, lok := by.laplace(_bf_reg_lp, &rg, 7, init = init)
		defer by.laplace_destroy(&lp)

		e1, e2 := b1.log_evidence - exact1, b2.log_evidence - exact2
		// invalid input
		_, f1 := by.bridge_sampling(_bf_nile_lp, &nig, r1.samples[:6], 2, 1)
		_, f2 := by.bridge_sampling(_bf_nile_lp, &nig, r1.samples, 3, 1)
		_, f3 := by.ttest_bf_t(math.inf_f64(1), 10)
		_, f4 := by.ttest_bf_t(1, 1)
		_, f5 := by.ttest_bf_t(1, 10, lo = 1, hi = 1)
		_, f6 := by.ttest_bf(_BF_DARWIN[:], _BF_DARWIN[:3], paired = true)
		_, f7 := by.correlation_bf_r(1, 10)
		_, f8 := by.correlation_bf_r(0.5, 2)
		_, f9 := by.proportion_bf(6, 5)
		_, f10 := by.proportion_bf(3, 5, p0 = 1)
		_, f11 := by.contingency_bf([]f64{1, 2, 3, 4, 5, 6}, 3, .Hypergeometric)
		_, f12 := by.contingency_bf([]f64{1, 2, 3, 4}, 2, .Joint_Multinomial, a = 0.5)
		_, f13 := by.contingency_bf([]f64{1, 2.5, 3, 4}, 2, .Poisson)
		_, f14 := by.regression_bf_r2(1, 10, 2)
		_, f15 := by.regression_bf_r2(0.5, 3, 2)
		_, f16 := by.regression_bf_r2(0.5, 10, 2, {kind = .Hyper_g, a = 2})
		invalid := !(f1 ||
			f2 ||
			f3 ||
			f4 ||
			f5 ||
			f6 ||
			f7 ||
			f8 ||
			f9 ||
			f10 ||
			f11 ||
			f12 ||
			f13 ||
			f14 ||
			f15 ||
			f16)
		expect(
			&passed,
			&total,
			ok1 &&
			ok2 &&
			bok1 &&
			bok2 &&
			lok &&
			b1.rel_error < 0.01 &&
			b2.rel_error < 0.01 &&
			abs(e1) < 4 * b1.rel_error &&
			abs(e2) < 4 * b2.rel_error &&
			abs(lp.log_evidence - exact2) > 0.1 &&
			invalid,
			fmt.tprintf(
				"bridge_sampling on NUTS draws: Nile normal model %.4f vs exact %.4f (error %.1e, estimated %.1e); Swiss conjugate regression, 7 parameters, %.4f vs %.4f (error %.1e, estimated %.1e; Laplace %.4f); ok = false for invalid input",
				b1.log_evidence,
				exact1,
				e1,
				b1.rel_error,
				b2.log_evidence,
				exact2,
				e2,
				b2.rel_error,
				lp.log_evidence,
			),
		)
	}

	fmt.printf("Bayes factors: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
_Bf_Nig :: struct {
	y:     []f64,
	prior: by.Normal_Inverse_Gamma,
}

@(private = "file")
_bf_log_ig :: proc(v, a, b: f64) -> f64 {
	return a * math.ln(b) - st.log_gamma(a) - (a + 1) * math.ln(v) - b / v
}

// x = (μ, ln σ²): the normal-inverse-gamma prior, its Jacobian and the
// normal likelihood, all constants
@(private = "file")
_bf_nile_lp :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	d := (^_Bf_Nig)(data)
	mu, s := x[0], x[1]
	v := math.exp(s)
	p := d.prior
	l := _bf_log_ig(v, p.alpha, p.beta) + s
	l += -0.5 * math.ln(2 * math.PI * v / p.kappa) - 0.5 * p.kappa * (mu - p.mu) * (mu - p.mu) / v
	for y in d.y {l += -0.5 * math.ln(2 * math.PI * v) - 0.5 * (y - mu) * (y - mu) / v}
	return l
}

// the conjugate regression's prior variances (over σ²) of the intercept
// and the five slopes
@(private = "file")
_BF_V0 := [6]f64{400, 1, 1, 1, 1, 1}

@(private = "file")
_Bf_Reg :: struct {
	a, b: f64, // σ² ~ IG(a, b)
}

// x = (β0..β5, ln σ²): fertility on the five Swiss predictors with β | σ²
// ~ N(0, σ² diag(V0)), σ² ~ IG(a, b)
@(private = "file")
_bf_reg_lp :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	d := (^_Bf_Reg)(data)
	s := x[6]
	v := math.exp(s)
	l := _bf_log_ig(v, d.a, d.b) + s
	for j in 0 ..< 6 {l += -0.5 * math.ln(2 * math.PI * v * _BF_V0[j]) - 0.5 * x[j] * x[j] / (v * _BF_V0[j])}
	for r in _BF_SWISS {
		m := x[0]
		for j in 1 ..< 6 {m += x[j] * r[j]}
		l += -0.5 * math.ln(2 * math.PI * v) - 0.5 * (r[0] - m) * (r[0] - m) / v
	}
	return l
}

@(private = "file")
_Bf_T_Case :: struct {
	t:      f64,
	n1, n2: int,
	r:      f64,
	lo, hi: f64,
	want:   f64,
	data:   int, // 1 sleep paired, 2 sleep two-sample, 3 Darwin, 4 Nile 1871-98 vs 1899-1970
}

@(private = "file")
_Bf_C_Case :: struct {
	r:      f64,
	n:      int,
	kappa:  f64,
	lo, hi: f64,
	want:   f64,
	data:   int, // 1 sleep groups, 2 Nile against year
}

@(private = "file")
_Bf_P_Case :: struct {
	y, n:   int,
	p0, r:  f64,
	lo, hi: f64,
	want:   f64,
}

@(private = "file")
_Bf_Table :: struct {
	counts:     [16]f64,
	rows, cols: int,
}

@(private = "file")
_Bf_Ct_Case :: struct {
	table: int,
	a:     f64,
	want:  [by.Contingency_Sampling]f64, // NaN: not applicable
}

@(private = "file")
_Bf_R_Case :: struct {
	cols: []int,
	r2:   f64,
	want: [5]f64, // Zellner-Siow √2/4 and 1, hyper-g 3, hyper-g/n 3, g = 47
}

// Student's sleep data (Cushny and Peebles 1905): extra hours of sleep
// with two drugs, the same ten patients
@(private = "file")
_BF_SLEEP1 := [10]f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
@(private = "file")
_BF_SLEEP2 := [10]f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}
// Darwin's Zea mays: crossed minus self-fertilized height, eighths of an inch
@(private = "file")
_BF_DARWIN := [15]f64{49, -67, 8, 16, 6, 23, 28, 41, 14, 29, 56, 24, 75, 60, -48}
// the Nile's annual flow at Aswan, 1871-1970
@(private = "file")
_BF_NILE := [100]f64 {
	1120,
	1160,
	963,
	1210,
	1160,
	1160,
	813,
	1230,
	1370,
	1140,
	995,
	935,
	1110,
	994,
	1020,
	960,
	1180,
	799,
	958,
	1140,
	1100,
	1210,
	1150,
	1250,
	1260,
	1220,
	1030,
	1100,
	774,
	840,
	874,
	694,
	940,
	833,
	701,
	916,
	692,
	1020,
	1050,
	969,
	831,
	726,
	456,
	824,
	702,
	1120,
	1100,
	832,
	764,
	821,
	768,
	845,
	864,
	862,
	698,
	845,
	744,
	796,
	1040,
	759,
	781,
	865,
	845,
	944,
	984,
	897,
	822,
	1010,
	771,
	676,
	649,
	846,
	812,
	742,
	801,
	1040,
	860,
	874,
	848,
	890,
	744,
	749,
	838,
	1050,
	918,
	986,
	797,
	923,
	975,
	815,
	1020,
	906,
	901,
	1170,
	912,
	746,
	919,
	718,
	714,
	740,
}
// Berkeley's 1973 graduate admissions (male, female x admitted, rejected),
// hair against eye colour of 592 students (black, brown, red, blond x
// brown, blue, hazel, green), Fisher's tea-tasting experiment
@(private = "file")
_BF_TABLES := [3]_Bf_Table {
	{{1198, 1493, 557, 1278, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 2, 2},
	{{68, 20, 15, 5, 119, 84, 54, 29, 26, 17, 14, 14, 7, 94, 10, 16}, 4, 4},
	{{3, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 2, 2},
}

// odinfmt: disable
// 40-digit references (mpmath): t statistic, n1, n2, r, interval, log BF10
@(private = "file")
_BF_T := [?]_Bf_T_Case{
	{4.062127683382037, 10, 0, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 2.8483268091460934, 1}, // sleep paired
	{4.062127683382037, 10, 0, 0.7071067811865476, 0.0, math.INF_F64, 3.5385487679742873, 1}, // sleep paired
	{4.062127683382037, 10, 0, 0.7071067811865476, math.NEG_INF_F64, 0.0, -2.2943732600658575, 1}, // sleep paired
	{4.062127683382037, 10, 0, 0.7071067811865476, 0.2, 1.5, 3.9385706081805094, 1}, // sleep paired
	{1.860813467486853, 10, 10, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 0.2358031984725027, 2}, // sleep two-sample
	{1.860813467486853, 10, 10, 0.7071067811865476, 0.0, math.INF_F64, 0.8576930623546334, 2}, // sleep two-sample
	{1.860813467486853, 10, 10, 0.7071067811865476, math.NEG_INF_F64, 0.0, -1.7479244962660556, 2}, // sleep two-sample
	{1.860813467486853, 10, 10, 0.7071067811865476, 0.2, 1.5, 1.321225866473663, 2}, // sleep two-sample
	{2.1479874613311205, 15, 0, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 0.4344309629385122, 3}, // darwin
	{2.1479874613311205, 15, 0, 0.7071067811865476, 0.0, math.INF_F64, 1.0946105261432397, 3}, // darwin
	{2.1479874613311205, 15, 0, 0.7071067811865476, math.NEG_INF_F64, 0.0, -2.301089871162137, 3}, // darwin
	{2.1479874613311205, 15, 0, 0.7071067811865476, 0.2, 1.5, 1.5775122015649286, 3}, // darwin
	{2.1479874613311205, 15, 0, 1.0, math.NEG_INF_F64, math.INF_F64, 0.2707028846708096, 3}, // darwin wide
	{8.713768956512759, 28, 72, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 24.9099109141926, 4}, // nile 1871-98 vs 1899-1970
	{8.713768956512759, 28, 72, 0.7071067811865476, 0.0, math.INF_F64, 25.60305809475232, 4}, // nile 1871-98 vs 1899-1970
	{8.713768956512759, 28, 72, 0.7071067811865476, math.NEG_INF_F64, 0.0, -3.5090797356483105, 4}, // nile 1871-98 vs 1899-1970
	{8.713768956512759, 28, 72, 0.7071067811865476, 0.2, 1.5, 23.624634915145613, 4}, // nile 1871-98 vs 1899-1970
	{0.0, 5, 0, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, -0.9229060034116157, 0}, // t 0, n 5
	{0.0, 5, 0, 0.7071067811865476, 0.0, math.INF_F64, -0.9229060034116157, 0}, // t 0, n 5
	{-3.0, 200, 0, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 1.802305612560804, 0}, // t -3, n 200
	{-3.0, 200, 0, 0.7071067811865476, math.NEG_INF_F64, 0.0, 2.4938238059819047, 0}, // t -3, n 200
	{-3.0, 200, 0, 0.7071067811865476, 0.0, math.INF_F64, -3.9251584343983024, 0}, // t -3, n 200
	{3.0, 10000, 0, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 0.012041236766417931, 0}, // t 3, n 10000
	{3.0, 10000, 0, 0.7071067811865476, 0.0, math.INF_F64, 0.7038322773600475, 0}, // t 3, n 10000
	{12.0, 2, 3, 0.7071067811865476, math.NEG_INF_F64, math.INF_F64, 2.8130095177258725, 0}, // t 12, n 2+3
	{12.0, 2, 3, 0.7071067811865476, 0.0, math.INF_F64, 3.4971179315588383, 0}, // t 12, n 2+3
}
@(private = "file")
_BF_C := [?]_Bf_C_Case{
	{0.7951702058335779, 10, 0.3333333333333333, -1.0, 1.0, 1.8371175224199405, 1}, // sleep groups
	{0.7951702058335779, 10, 0.3333333333333333, 0.0, 1.0, 2.5109698236125233, 1}, // sleep groups
	{0.7951702058335779, 10, 0.3333333333333333, -1.0, 0.0, -1.4272827605973568, 1}, // sleep groups
	{0.7951702058335779, 10, 1.0, -1.0, 1.0, 2.3424194858931853, 1}, // sleep groups uniform
	{0.7951702058335779, 10, 1.0, 0.0, 1.0, 3.029058672763537, 1}, // sleep groups uniform
	{-0.4653265570006894, 100, 0.3333333333333333, -1.0, 1.0, 9.805613689791686, 2}, // nile vs year
	{-0.4653265570006894, 100, 0.3333333333333333, -1.0, 0.0, 10.498759782294034, 2}, // nile vs year
	{-0.4653265570006894, 100, 0.3333333333333333, 0.0, 1.0, -3.232356146423887, 2}, // nile vs year
	{-0.4653265570006894, 100, 0.3333333333333333, -0.5, -0.2, 11.089100562959889, 2}, // nile vs year
	{0.95, 5, 2.0, -1.0, 1.0, 1.8531355062741657, 0}, // r .95 n 5 kappa 2
	{0.95, 5, 2.0, 0.0, 1.0, 2.532895451584202, 0}, // r .95 n 5 kappa 2
	{-0.12, 1000, 0.3333333333333333, -1.0, 1.0, 4.592952450418236, 0}, // r -.12 n 1000
	{-0.12, 1000, 0.3333333333333333, -1.0, 0.0, 5.2860250215390225, 0}, // r -.12 n 1000
	{0.6, 3, 1.0, -1.0, 1.0, -0.23714020454769486, 0}, // r .6 n 3 uniform
	{0.6, 3, 1.0, 0.0, 1.0, 0.0767470221903579, 0}, // r .6 n 3 uniform
	{0.999, 4, 1.0, -1.0, 1.0, 2.0175418023575205, 0}, // r .999 n 4 uniform
	{0.999, 4, 1.0, 0.0, 1.0, 2.6894689566097703, 0}, // r .999 n 4 uniform
}
@(private = "file")
_BF_P := [?]_Bf_P_Case{
	{5474, 7324, 0.75, 0.5, 0.0, 1.0, -3.259825384749369}, // mendel round peas
	{5474, 7324, 0.75, 0.5, 0.75, 1.0, -3.750954958436114}, // mendel round peas
	{5474, 7324, 0.75, 0.5, 0.0, 0.75, -2.931914534012887}, // mendel round peas
	{5474, 7324, 0.75, 0.5, 0.74, 0.76, -0.41024895366609576}, // mendel round peas
	{1755, 4526, 0.5, 0.5, 0.0, 1.0, 111.54762944556371}, // ucb admitted
	{1755, 4526, 0.5, 0.5, 0.0, 0.5, 112.24077662612366}, // ucb admitted
	{9, 9, 0.5, 0.5, 0.0, 1.0, 2.682976563550094}, // sleep signs 9 of 9
	{9, 9, 0.5, 0.5, 0.5, 1.0, 3.36954768671976}, // sleep signs 9 of 9
	{0, 5, 0.2, 0.7071067811865476, 0.0, 1.0, 0.10569567158650915}, // 0 of 5, p0 .2 wide
	{0, 5, 0.2, 0.7071067811865476, 0.0, 0.2, 0.6040168244291408}, // 0 of 5, p0 .2 wide
}
@(private = "file")
_BF_CT := [?]_Bf_Ct_Case{
	{0, 1, {.Poisson = 44.04484359262007, .Joint_Multinomial = 43.75738229508915, .Rows_Fixed = 43.38853062735527, .Cols_Fixed = 43.40379675479547, .Hypergeometric = 42.91330636766931}}, // ucb
	{0, 2, {.Poisson = 43.74519922943495, .Joint_Multinomial = 43.611888416937056, .Rows_Fixed = 43.494285589192714, .Cols_Fixed = 43.50952356995876, .Hypergeometric = 43.36242115545576}}, // ucb
	{1, 1, {.Poisson = 61.066653643196275, .Joint_Multinomial = 57.507776989567255, .Rows_Fixed = 56.81942814382512, .Cols_Fixed = 56.782286573757226, .Hypergeometric = math.QNAN_F64}}, // hair-eye
	{1, 2, {.Poisson = 57.30908878737465, .Joint_Multinomial = 55.810992022095085, .Rows_Fixed = 56.614037568816215, .Cols_Fixed = 56.5684518951501, .Hypergeometric = math.QNAN_F64}}, // hair-eye
	{2, 1, {.Poisson = 0.965080896043587, .Joint_Multinomial = 0.7644102005814359, .Rows_Fixed = 0.4542552722775964, .Cols_Fixed = 0.4542552722775964, .Hypergeometric = -0.13353139262452263}}, // tea
	{2, 2, {.Poisson = 0.4222129654093871, .Joint_Multinomial = 0.35322009392243564, .Rows_Fixed = 0.2680622855821288, .Cols_Fixed = 0.2680622855821288, .Hypergeometric = 0.07796154146971186}}, // tea
}
// Swiss fertility 1888 (fertility, agriculture, examination, education, catholic, infant mortality): R², log BF10
@(private = "file")
_BF_R := [?]_Bf_R_Case{
	{{3}, 0.44061564672392345, {10.37572326607032, 10.654674564582225, 9.815596204400528, 10.504370757639064, 11.051157816600066}}, // education
	{{1, 2, 3, 4, 5}, 0.7067350015927255, {16.996861536053043, 16.94083069058646, 16.44357429143538, 16.652620932166943, 17.408921889101702}}, // all five
	{{1, 3, 4, 5}, 0.6993475830776011, {18.05439954403638, 18.174247337135533, 17.482782890529187, 17.89244221650578, 18.810583341581943}}, // agri educ cath infant
	{{2}, 0.41716447050059063, {9.515681011416138, 9.748974192440425, 8.96678348438531, 9.598406194593775, 10.140523496550824}}, // examination
}
@(private = "file")
_BF_SWISS := [47][6]f64{
	{80.2, 17.0, 15.0, 12.0, 9.96, 22.2},
	{83.1, 45.1, 6.0, 9.0, 84.84, 22.2},
	{92.5, 39.7, 5.0, 5.0, 93.4, 20.2},
	{85.8, 36.5, 12.0, 7.0, 33.77, 20.3},
	{76.9, 43.5, 17.0, 15.0, 5.16, 20.6},
	{76.1, 35.3, 9.0, 7.0, 90.57, 26.6},
	{83.8, 70.2, 16.0, 7.0, 92.85, 23.6},
	{92.4, 67.8, 14.0, 8.0, 97.16, 24.9},
	{82.4, 53.3, 12.0, 7.0, 97.67, 21.0},
	{82.9, 45.2, 16.0, 13.0, 91.38, 24.4},
	{87.1, 64.5, 14.0, 6.0, 98.61, 24.5},
	{64.1, 62.0, 21.0, 12.0, 8.52, 16.5},
	{66.9, 67.5, 14.0, 7.0, 2.27, 19.1},
	{68.9, 60.7, 19.0, 12.0, 4.43, 22.7},
	{61.7, 69.3, 22.0, 5.0, 2.82, 18.7},
	{68.3, 72.6, 18.0, 2.0, 24.2, 21.2},
	{71.7, 34.0, 17.0, 8.0, 3.3, 20.0},
	{55.7, 19.4, 26.0, 28.0, 12.11, 20.2},
	{54.3, 15.2, 31.0, 20.0, 2.15, 10.8},
	{65.1, 73.0, 19.0, 9.0, 2.84, 20.0},
	{65.5, 59.8, 22.0, 10.0, 5.23, 18.0},
	{65.0, 55.1, 14.0, 3.0, 4.52, 22.4},
	{56.6, 50.9, 22.0, 12.0, 15.14, 16.7},
	{57.4, 54.1, 20.0, 6.0, 4.2, 15.3},
	{72.5, 71.2, 12.0, 1.0, 2.4, 21.0},
	{74.2, 58.1, 14.0, 8.0, 5.23, 23.8},
	{72.0, 63.5, 6.0, 3.0, 2.56, 18.0},
	{60.5, 60.8, 16.0, 10.0, 7.72, 16.3},
	{58.3, 26.8, 25.0, 19.0, 18.46, 20.9},
	{65.4, 49.5, 15.0, 8.0, 6.1, 22.5},
	{75.5, 85.9, 3.0, 2.0, 99.71, 15.1},
	{69.3, 84.9, 7.0, 6.0, 99.68, 19.8},
	{77.3, 89.7, 5.0, 2.0, 100.0, 18.3},
	{70.5, 78.2, 12.0, 6.0, 98.96, 19.4},
	{79.4, 64.9, 7.0, 3.0, 98.22, 20.2},
	{65.0, 75.9, 9.0, 9.0, 99.06, 17.8},
	{92.2, 84.6, 3.0, 3.0, 99.46, 16.3},
	{79.3, 63.1, 13.0, 13.0, 96.83, 18.1},
	{70.4, 38.4, 26.0, 12.0, 5.62, 20.3},
	{65.7, 7.7, 29.0, 11.0, 13.79, 20.5},
	{72.7, 16.7, 22.0, 13.0, 11.22, 18.9},
	{64.4, 17.6, 35.0, 32.0, 16.92, 23.0},
	{77.6, 37.6, 15.0, 7.0, 4.97, 20.0},
	{67.6, 18.7, 25.0, 7.0, 8.65, 19.5},
	{35.0, 1.2, 37.0, 53.0, 42.34, 18.0},
	{44.7, 46.6, 16.0, 29.0, 50.43, 18.2},
	{42.8, 27.7, 22.0, 29.0, 58.33, 19.3},
}
// odinfmt: enable
