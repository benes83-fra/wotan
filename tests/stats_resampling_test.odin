package tests

import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Resampling in wotan/stats: permutation tests and bootstrap intervals.
//
// - Exact permutation p-values against exact enumerations with the data
//   taken as exact decimals (310 random cases in validation, all equal to the
//   last bit; scipy 1.10's exact mode agrees): Student's sleep data (paired,
//   1024 sign patterns), two samples of decimals with ties (1716 splits;
//   without the 1e-14 tolerance four tied splits would be lost and the Less
//   p-value would be 1704/1716 instead of 1708/1716), a correlation (5040
//   orderings: exact, where scipy counts 7!^2 and samples at random), and
//   user statistics with user data: three independent samples, three paired
//   samples and a one-sample trend.
// - Monte Carlo: p = (b + 1) / (R + 1), reproducible from the seed, within
//   sampling error of the exact p-value (184,756 splits; 2^20 sign patterns).
// - bootstrap_interval on a fixed bootstrap distribution against exact
//   resample statistics and 40-digit BCa levels (280 random cases agree to
//   2e-14; where resample statistics tie with the observed one, scipy's BCa
//   moved an end by up to 10% of the width in 7 of them and was NaN in 1).
// - bootstrap: reproducible, keeps the distribution, and BCa covers the
//   mean of normal samples of 30 in about 95% of 300 seeded runs.
// - ok = false for invalid input; NaN where the result is undefined.

@(private = "file")
R_SLEEP1 := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
@(private = "file")
R_SLEEP2 := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}
@(private = "file")
R_MX := []f64{7.4, 6.1, 8.3, 7.4, 5.9, 6.8, 7.0}
@(private = "file")
R_MY := []f64{5.2, 6.1, 4.9, 6.6, 5.8, 6.1}
@(private = "file")
R_CX := []f64{1.2, 2.3, 2.9, 4.1, 5.0, 5.8, 7.2}
@(private = "file")
R_CY := []f64{2.1, 2.0, 3.5, 3.9, 3.7, 5.2, 6.0}
// bootstrap data: multiples of 1/8, so every resample mean is exact up to one rounding
@(private = "file")
R_BX := []f64{2.125, 3.5, 1.75, 4.0, 2.875, 3.25, 5.625, 2.5, 3.0, 4.375, 1.5, 3.875}
@(private = "file")
R_BY := []f64{1.25, 2.0, 2.625, 1.875, 3.125, 2.25, 1.0, 2.75}

@(private = "file")
_rel :: proc(got, want: f64) -> f64 {
	if math.is_nan(got) || math.is_nan(want) {
		return 0 if math.is_nan(got) && math.is_nan(want) else math.inf_f64(1)
	}
	if got == want {return 0}
	return abs(got - want) / max(abs(want), 1e-300)
}

// statistics for the callbacks
@(private = "file")
_ssb :: proc(s: [][]f64, _: rawptr) -> f64 {
	t := 0.0
	for x in s {
		m := 0.0
		for v in x {m += v}
		m /= f64(len(x))
		t += f64(len(x)) * m * m
	}
	return t
}

@(private = "file")
_lin :: proc(s: [][]f64, _: rawptr) -> f64 {
	t := 0.0
	for x, j in s {
		m := 0.0
		for v in x {m += v}
		t += f64(j + 1) * m / f64(len(x))
	}
	return t
}

// Σ w_i x_i with the weights passed as user data
@(private = "file")
_trend :: proc(s: [][]f64, user_data: rawptr) -> f64 {
	w := (^[]f64)(user_data)^
	t := 0.0
	for v, i in s[0] {t += w[i] * v}
	return t
}

@(private = "file")
_mean :: proc(s: [][]f64, _: rawptr) -> f64 {
	t := 0.0
	for v in s[0] {t += v}
	return t / f64(len(s[0]))
}

// mean(x) - mean(y) in one rounding for data in multiples of 1/8
@(private = "file")
_md :: proc(s: [][]f64, _: rawptr) -> f64 {
	a, b := 0.0, 0.0
	for v in s[0] {a += v}
	for v in s[1] {b += v}
	nx, ny := f64(len(s[0])), f64(len(s[1]))
	return (a * ny - b * nx) / (nx * ny)
}

@(private = "file")
_median :: proc(s: [][]f64, _: rawptr) -> f64 {
	n := len(s[0])
	x := make([]f64, n, context.temp_allocator)
	copy(x, s[0])
	for i in 1 ..< n {
		for j := i; j > 0 && x[j - 1] > x[j]; j -= 1 {x[j - 1], x[j] = x[j], x[j - 1]}
	}
	return x[n / 2] if n % 2 == 1 else (x[n / 2 - 1] + x[n / 2]) / 2
}

@(private = "file")
_nan_stat :: proc(s: [][]f64, _: rawptr) -> f64 {return math.nan_f64()}

// a deterministic bootstrap distribution: resample b takes the values
// (b·7919 + i·104729 + b·i·31) mod n
@(private = "file")
_det_dist :: proc(
	s: [][]f64,
	stat: st.Statistic_Proc,
	n_res: int,
	paired: bool,
	allocator := context.allocator,
) -> []f64 {
	idx :: proc(b, i, n: int) -> int {return (b * 7919 + i * 104729 + b * i * 31) % n}
	work := make([][]f64, len(s), context.temp_allocator)
	for x, j in s {work[j] = make([]f64, len(x), context.temp_allocator)}
	out := make([]f64, n_res, allocator)
	for b in 0 ..< n_res {
		for x, j in s {
			for i in 0 ..< len(x) {
				work[j][i] = x[idx(b, i, len(x))] if paired else x[idx(b + 1000 * j, i, len(x))]
			}
		}
		out[b] = stat(work, nil)
	}
	return out
}

stats_resampling_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Resampling ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	check :: proc(passed, total: ^int, worst: f64, what: string) {
		expect(passed, total, worst <= 1e-12, fmt.tprintf("%s (worst %.1e)", what, worst))
	}
	perm_err :: proc(
		r: st.Permutation_Result,
		ok: bool,
		stat, p: f64,
		n: int,
		exact := true,
	) -> f64 {
		if !ok || r.exact != exact || r.n_resamples != n {return math.inf_f64(1)}
		return max(_rel(r.statistic, stat), _rel(r.p_value, p))
	}

	// 1. prebuilt permutation tests, exact
	{
		e := 0.0
		e = max(e, perm_err(st.permutation_test_paired(R_SLEEP2, R_SLEEP1), 1.58, 1.0 / 256, 1024))
		e = max(e, perm_err(st.permutation_test_paired(R_SLEEP2, R_SLEEP1, .Less), 1.58, 1, 1024))
		e = max(
			e,
			perm_err(
				st.permutation_test_paired(R_SLEEP2, R_SLEEP1, .Greater),
				1.58,
				1.0 / 512,
				1024,
			),
		)
		md := 1.2023809523809523
		e = max(e, perm_err(st.permutation_test_means(R_MX, R_MY), md, 7.0 / 429, 1716))
		e = max(e, perm_err(st.permutation_test_means(R_MX, R_MY, .Less), md, 427.0 / 429, 1716))
		e = max(e, perm_err(st.permutation_test_means(R_MX, R_MY, .Greater), md, 7.0 / 858, 1716))
		r := 0.9507345967762393
		e = max(e, perm_err(st.permutation_test_correlation(R_CX, R_CY), r, 1.0 / 504, 5040))
		e = max(
			e,
			perm_err(st.permutation_test_correlation(R_CX, R_CY, .Less), r, 1259.0 / 1260, 5040),
		)
		e = max(
			e,
			perm_err(st.permutation_test_correlation(R_CX, R_CY, .Greater), r, 1.0 / 1008, 5040),
		)
		check(
			&passed,
			&total,
			e,
			"permutation tests, exact: sleep data paired (1024 sign patterns), decimal means with ties (1716 splits, Less 1708/1716 thanks to the tolerance), correlation (5040 orderings)",
		)
	}

	// 2. user statistics, exact
	{
		e := 0.0
		g := [][]f64{{3.5, 4.25, 5.0}, {6.0, 5.5, 7.25}, {4.0, 4.5, 6.5, 5.75}}
		r1, ok1 := st.permutation_test(g, _ssb, alternative = .Greater, keep_null = true)
		defer delete(r1.null_distribution)
		e = max(e, perm_err(r1, ok1, 279.015625, 0.12523809523809523, 4200))
		top := math.inf_f64(-1)
		for v in r1.null_distribution {top = max(top, v)}
		null_ok := len(r1.null_distribution) == 4200 && _rel(top, 284.0572916666667) <= 1e-14
		p3 := [][]f64{{1.0, 2.5, 0.5, 3.0}, {2.0, 3.5, 1.5, 3.25}, {2.75, 4.0, 2.5, 3.0}}
		r2, ok2 := st.permutation_test(p3, _lin, type = .Paired)
		e = max(e, perm_err(r2, ok2, r2.statistic, 0.006172839506172839, 1296))
		r3, ok3 := st.permutation_test(p3, _lin, type = .Paired, alternative = .Greater)
		e = max(e, perm_err(r3, ok3, r3.statistic, 0.0030864197530864196, 1296))
		w := []f64{1, 2, 3, 4, 5, 6}
		t1 := [][]f64{{2.0, 3.5, 3.0, 5.5, 6.0, 7.5}}
		r4, ok4 := st.permutation_test(t1, _trend, &w, .Pairings, .Greater)
		e = max(e, perm_err(r4, ok4, 115, 3.0 / 720, 720))
		check(
			&passed,
			&total,
			e,
			"permutation_test with user statistics: 3 independent samples (4200 splits, null kept), 3 paired samples (1296), one-sample trend with weights as user data (720)",
		)
		expect(
			&passed,
			&total,
			null_ok,
			"keep_null: the whole null distribution, its maximum exact",
		)
	}

	// 3. Monte Carlo
	{
		a := []f64{5.1, 4.8, 6.2, 5.9, 5.5, 6.8, 4.9, 6.1, 5.7, 6.4}
		b := []f64{4.6, 5.0, 4.4, 5.3, 4.9, 5.8, 4.1, 5.2, 4.7, 5.5}
		R := 9999
		g1 := rand.create(11)
		context.random_generator = rand.default_random_generator(&g1)
		r1, ok1 := st.permutation_test_means(a, b, .Greater, R)
		g2 := rand.create(11)
		context.random_generator = rand.default_random_generator(&g2)
		r2, _ := st.permutation_test_means(a, b, .Greater, R)
		// exact p 949 / 184756
		pe := 949.0 / 184756
		sd := math.sqrt(pe * (1 - pe) / f64(R))
		b_count := r1.p_value * f64(R + 1) - 1
		ok_means :=
			ok1 &&
			!r1.exact &&
			r1.n_resamples == R &&
			abs(b_count - math.round(b_count)) < 1e-9 &&
			abs(r1.p_value - pe) < 4 * sd + 1.0 / f64(R + 1) &&
			r1.p_value == r2.p_value
		d := []f64 {
			0.8,
			-0.3,
			1.1,
			0.4,
			-0.6,
			0.9,
			0.2,
			1.4,
			-0.1,
			0.7,
			0.3,
			-0.4,
			1.0,
			0.5,
			0.6,
			-0.2,
			0.9,
			0.1,
			1.2,
			-0.5,
		}
		zero := make([]f64, len(d))
		defer delete(zero)
		g3 := rand.create(12)
		context.random_generator = rand.default_random_generator(&g3)
		r3, ok3 := st.permutation_test_paired(d, zero, n_resamples = R)
		pe2 := 0.010381698608398438 // exact, 2^20 sign patterns
		sd2 := 2 * math.sqrt(pe2 / 2 * (1 - pe2 / 2) / f64(R))
		ok_paired := ok3 && !r3.exact && abs(r3.p_value - pe2) < 4 * sd2 + 2.0 / f64(R + 1)
		expect(
			&passed,
			&total,
			ok_means && ok_paired,
			fmt.tprintf(
				"Monte Carlo: p = (b + 1) / (R + 1), same seed same p, within sampling error of the exact p (means %.5f vs %.5f; paired %.5f vs %.5f)",
				r1.p_value,
				pe,
				r3.p_value,
				pe2,
			),
		)
	}

	// 4. bootstrap_interval on a fixed distribution
	{
		e := 0.0
		bi_err :: proc(r: st.Bootstrap_Result, ok: bool, want: [4]f64) -> f64 {
			if !ok {return math.inf_f64(1)}
			return max(
				_rel(r.statistic, want[0]),
				_rel(r.ci_low, want[1]),
				_rel(r.ci_high, want[2]),
				_rel(r.standard_error, want[3]),
			)
		}
		one := [][]f64{R_BX}
		d1 := _det_dist(one, _mean, 999, false, context.temp_allocator)
		e = max(
			e,
			bi_err(
				st.bootstrap_interval(one, _mean, d1),
				{3.1979166666666665, 2.96875, 3.5833333333333335, 0.2643115545874637},
			),
		)
		e = max(
			e,
			bi_err(
				st.bootstrap_interval(one, _mean, d1, method = .Percentile),
				{3.1979166666666665, 2.96875, 3.875, 0.2643115545874637},
			),
		)
		e = max(
			e,
			bi_err(
				st.bootstrap_interval(one, _mean, d1, method = .Basic),
				{3.1979166666666665, 2.5208333333333335, 3.4270833333333335, 0.2643115545874637},
			),
		)
		two := [][]f64{R_BX, R_BY}
		d2 := _det_dist(two, _md, 499, false, context.temp_allocator)
		e = max(
			e,
			bi_err(
				st.bootstrap_interval(two, _md, d2, confidence = 0.9),
				{1.0885416666666667, 0.7083333333333334, 1.3645833333333333, 0.21972177899574777},
			),
		)
		rev := []f64{3.875, 1.5, 4.375, 3.0, 2.5, 5.625, 3.25, 2.875, 4.0, 1.75, 3.5, 2.125}
		pr := [][]f64{R_BX, rev}
		d3 := _det_dist(pr, _md, 499, true, context.temp_allocator)
		e = max(
			e,
			bi_err(
				st.bootstrap_interval(pr, _md, d3, confidence = 0.99, paired = true),
				{0.0, -1.0625, 1.75, 0.7848183906888101},
			),
		)
		d4 := _det_dist(one, _median, 999, false, context.temp_allocator)
		e = max(
			e,
			bi_err(
				st.bootstrap_interval(one, _median, d4),
				{3.125, 3.125, 3.6875, 0.32945959498005795},
			),
		)
		check(
			&passed,
			&total,
			e,
			"bootstrap_interval: BCa, percentile and basic intervals and standard errors against exact resample statistics and 40-digit BCa levels (mean, two samples, paired, median)",
		)
	}

	// 5. bootstrap: reproducible, kept distribution, coverage
	{
		g1 := rand.create(5)
		context.random_generator = rand.default_random_generator(&g1)
		one := [][]f64{R_BX}
		r1, ok1 := st.bootstrap(one, _mean, keep_distribution = true)
		defer delete(r1.bootstrap_distribution)
		g2 := rand.create(5)
		context.random_generator = rand.default_random_generator(&g2)
		r2, _ := st.bootstrap(one, _mean)
		// the interval from the kept distribution is the same
		r3, _ := st.bootstrap_interval(one, _mean, r1.bootstrap_distribution)
		repro :=
			ok1 &&
			len(r1.bootstrap_distribution) == 9999 &&
			r2.bootstrap_distribution == nil &&
			r1.ci_low == r2.ci_low &&
			r1.ci_high == r2.ci_high &&
			r1.ci_low == r3.ci_low &&
			r1.ci_high == r3.ci_high &&
			r1.ci_low < r1.statistic &&
			r1.statistic < r1.ci_high
		g3 := rand.create(2026)
		context.random_generator = rand.default_random_generator(&g3)
		x := make([]f64, 30)
		defer delete(x)
		cover := 0
		reps := 300
		for _ in 0 ..< reps {
			for i in 0 ..< len(x) {x[i] = rand.norm_float64()}
			s := [][]f64{x}
			r, _ := st.bootstrap(s, _mean, n_resamples = 999)
			if r.ci_low <= 0 && 0 <= r.ci_high {cover += 1}
		}
		c := f64(cover) / f64(reps)
		expect(
			&passed,
			&total,
			repro && c > 0.91 && c < 0.98,
			fmt.tprintf(
				"bootstrap: same seed same interval, kept distribution gives the same interval; BCa coverage of the mean of 30 normal values %.3f",
				c,
			),
		)
	}

	// 6. conventions
	{
		x := []f64{1, 2, 3}
		y := []f64{4, 5}
		one_v := []f64{1}
		bad := []f64{1, math.nan_f64()}
		_, o1 := st.permutation_test([][]f64{x}, _md) // Independent needs 2 samples
		_, o2 := st.permutation_test([][]f64{x, one_v}, _md)
		_, o3 := st.permutation_test([][]f64{x, bad}, _md)
		_, o4 := st.permutation_test([][]f64{x, y}, _md, type = .Paired)
		_, o5 := st.permutation_test([][]f64{x, y}, _md, n_resamples = 0)
		_, o6 := st.permutation_test([][]f64{x, y}, nil)
		_, o7 := st.permutation_test_paired(x, y)
		_, o8 := st.bootstrap([][]f64{x}, _mean, confidence = 1)
		_, o9 := st.bootstrap([][]f64{x, y}, _md, paired = true)
		_, o10 := st.bootstrap([][]f64{x}, _mean, n_resamples = 1)
		_, o11 := st.bootstrap_interval([][]f64{x}, _mean, []f64{1})
		_, o12 := st.bootstrap([][]f64{}, _mean)
		invalid := !(o1 || o2 || o3 || o4 || o5 || o6 || o7 || o8 || o9 || o10 || o11 || o12)
		rn, okn := st.permutation_test([][]f64{x, y}, _nan_stat)
		c := [][]f64{{2, 2, 2, 2}}
		rc, okc := st.bootstrap(c, _mean, n_resamples = 99)
		rp, okp := st.bootstrap(c, _mean, method = .Percentile, n_resamples = 99)
		// a distribution entirely above the observed statistic
		above := []f64{5, 6, 7}
		ra, oka := st.bootstrap_interval([][]f64{x}, _mean, above)
		undefined :=
			okn &&
			math.is_nan(rn.p_value) &&
			okc &&
			math.is_nan(rc.ci_low) &&
			math.is_nan(rc.ci_high) &&
			okp &&
			rp.ci_low == 2 &&
			rp.ci_high == 2 &&
			rp.standard_error == 0 &&
			oka &&
			math.is_nan(ra.ci_low)
		expect(
			&passed,
			&total,
			invalid && undefined,
			"ok = false for invalid input (12 cases); NaN statistic gives NaN p; BCa NaN for constant data or a distribution on one side, percentile [2, 2]",
		)
	}

	fmt.printf("Resampling: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
