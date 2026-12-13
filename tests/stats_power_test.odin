package tests

import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"

// Power analysis and the noncentral distributions in wotan/stats.
//
// - Noncentral t, chi-squared and F: pdf, cdf, sf (to 1e-101), quantiles,
//   mean and variance against 50- to 160-digit references (mpmath): the
//   noncentral t from Lenth's series and the closed form of its density with
//   Kummer's function, the others from Poisson mixtures of mpmath's
//   incomplete gamma and beta functions and the Bessel form of the
//   chi-squared density; quantiles are roots of those tails. Relative
//   error 1e-12.
// - Power of the t, z, ANOVA, chi-squared and F tests against the same
//   references at 40 digits (critical values solved in mpmath), and
//   solutions for sample size, effect size and alpha against mpmath roots.
//   Rounded, the sample sizes are those of Cohen's (1988) tables: 64 per
//   group for d = 0.5, 392 for h = 0.2, 45 per group for f = 0.25 with 4
//   groups, 87 for w = 0.3 with 1 df.
// - Conventions, random draws (Kolmogorov-Smirnov), effect sizes, and
//   ok = false for invalid input or a power out of reach.
@(private = "file")
_PNAN :: math.QNAN_F64

@(private = "file")
_Nc_Ref :: struct {
	dist, fn:            string,
	p1, p2, p3, x, want: f64,
}

@(private = "file")
_Power_Ref :: struct {
	name:         string,
	es, n, alpha: f64,
	alt:          st.Alternative,
	e1, e2, want: f64,
}

@(private = "file")
_Solve_Ref :: struct {
	name:             string,
	es, n, alpha, pw: f64,
	alt:              st.Alternative,
	e1, e2, want:     f64,
}

@(private = "file")
NC_REFS := []_Nc_Ref {
	{"nct", "pdf", 10, 2, 0, 1.5, 3.3499315482728342938e-1},
	{"nct", "pdf", 3, -1.5, 0, 0.7, 3.2866454018624444323e-2},
	{"nct", "pdf", 30, 5, 0, -2, 3.2564077643124357457e-11},
	{"nct", "pdf", 1, 0.5, 0, 1000.0, 5.5676033544981742255e-7},
	{"nct", "pdf", 2, 1000, 0, 40, 2.502141822277248851e-270}, // noncentrality far above t: a narrow peak
	{"nct", "pdf", 29, 1000, 0, 200, 2.628425109577265453e-133},
	{"nct", "pdf", 5, 40, 0, 2, 2.6648185470389975972e-188},
	{"nct", "cdf", 10, 2, 0, 1.5, 3.0478544737604231241e-1},
	{"nct", "cdf", 5, 3, 0, -2, 7.7996360918320378611e-6},
	{"nct", "cdf", 50, 10, 0, 2, 2.1209705295033578226e-15},
	{"nct", "cdf", 2.5, -1, 0, -40, 3.168617220278227015e-4},
	{"nct", "cdf", 10000.0, 3, 0, -10, 9.358661006338394509e-39},
	{"nct", "sf", 10, 2, 0, 1.5, 6.9521455262395768759e-1},
	{"nct", "sf", 20, -2, 0, 6, 5.4414161761190948563e-10},
	{"nct", "sf", 100, 1, 0, 15, 3.8169548576930161455e-24},
	{"nct", "sf", 0.7, 1, 0, 1000000.0, 4.7029521149040155361e-5},
	{"nct", "ppf", 10, 2, 0, 0.025, 4.0965655490936374752e-2},
	{"nct", "ppf", 30, -4, 0, 1e-20, -4.2516097463311795576e+1},
	{"nct", "isf", 10, 2, 0, 0.05, 4.3574751786644004113},
	{"nct", "isf", 4, 1, 0, 1e-30, 6.6647638030210480814e+7},
	{"nct", "mean", 10, 2, 0, 0, 2.1674446158782872729},
	{"nct", "var", 10, 2, 0, 0, 1.552183837100223734},
	{"nct", "mean", 1000000.0, 3, 0, 0, 3.0000022500023437525},
	{"ncx2", "pdf", 3, 4, 0, 5, 9.6982238035972207544e-2},
	{"ncx2", "pdf", 0.5, 2, 0, 0.0001, 8.5335960559654514091e+1},
	{"ncx2", "pdf", 10, 100, 0, 300, 3.0071456504309814988e-13},
	{"ncx2", "cdf", 3, 4, 0, 5, 3.9933418953700140755e-1},
	{"ncx2", "cdf", 4, 50, 0, 1, 2.477063130306018586e-11},
	{"ncx2", "cdf", 2, 10000.0, 0, 9000, 1.3972570672119837625e-7},
	{"ncx2", "sf", 3, 4, 0, 5, 6.0066581046299859245e-1},
	{"ncx2", "sf", 1, 2, 0, 300, 2.8653204289063210837e-57},
	{"ncx2", "sf", 10, 100, 0, 1000, 9.5745470078984994319e-102},
	{"ncx2", "ppf", 3, 4, 0, 0.01, 4.1579333694372904386e-1},
	{"ncx2", "isf", 5, 20, 0, 1e-12, 1.3858479132356502138e+2},
	{"ncx2", "isf", 1, 0.5, 0, 0.3, 1.6832797614519561723},
	{"ncf", "pdf", 3, 10, 4, 2, 2.2713302262485229118e-1},
	{"ncf", "pdf", 1, 1, 2, 10000.0, 5.9240041935763202813e-7},
	{"ncf", "pdf", 10, 50, 30, 0.5, 8.7640130798374832005e-5},
	{"ncf", "cdf", 3, 10, 4, 2, 4.6636421604808010219e-1},
	{"ncf", "cdf", 5, 20, 40, 0.3, 8.9536418201710742558e-9},
	{"ncf", "cdf", 100, 100, 1000, 3, 1.7475023419927974224e-22},
	{"ncf", "sf", 3, 10, 4, 2, 5.3363578395191989781e-1},
	{"ncf", "sf", 2, 30, 1, 60, 6.7770396601572304697e-10},
	{"ncf", "sf", 20, 1000, 5, 40, 2.0317290164524831366e-101},
	{"ncf", "ppf", 3, 10, 4, 0.1, 5.9715097476426039155e-1},
	{"ncf", "isf", 4, 40, 12, 1e-09, 5.1003487927533685487e+1},
	{"ncf", "mean", 3, 10, 4, 0, 2.9166666666666666667},
	{"ncf", "var", 3, 10, 4, 0, 7.9282407407407407407},
}
@(private = "file")
POWER_REFS := []_Power_Ref {
	{"t1", 0.5, 20, 0.05, .Two_Sided, 0, 0, 5.6450441843902034969e-1},
	{"t1", 0.3, 50, 0.01, .Greater, 0, 0, 3.9608430199244051511e-1},
	{"t1", -0.4, 15, 0.05, .Less, 0, 0, 4.3215761662355099668e-1},
	{"t1", 1.2, 4, 0.05, .Two_Sided, 0, 0, 3.8315811748420760672e-1},
	{"t1", 1.5, 20, 0.01, .Less, 0, 0, 2.880836689785789532e-18},
	{"t2", 0.5, 64, 0.05, .Two_Sided, 1, 0, 8.014595579222540873e-1},
	{"t2", 0.8, 10, 0.05, .Greater, 2.5, 0, 6.7331161678030191833e-1},
	{"t2", -0.5, 250, 0.05, .Greater, 2.5, 0, 4.3530998909389051987e-17},
	{"z1", 0.3, 40, 0.05, .Two_Sided, 0, 0, 4.7510087057263797661e-1},
	{"z2", 0.2, 392, 0.05, .Two_Sided, 1, 0, 7.9955687143565147086e-1},
	{"z2", -0.25, 100, 0.01, .Less, 0.5, 0, 1.8862564569140750459e-1},
	{"anova", 0.25, 180, 0.05, .Two_Sided, 4, 0, 8.0398691286517571269e-1},
	{"anova", 0.1, 400, 0.05, .Two_Sided, 2, 0, 5.1408163748032852486e-1},
	{"gof", 0.3, 87, 0.05, .Two_Sided, 2, 0, 7.9905574587997301021e-1},
	{"gof", 0.1, 200, 0.05, .Two_Sided, 10, 1, 1.3105211811075444955e-1},
	{"ftest", 0.35, 60, 0.05, .Two_Sided, 3, 1, 6.1277404012480294115e-1},
	{"ftest", 0.15, 100, 0.01, .Two_Sided, 5, 0, 5.5675146484704301716e-2},
}
@(private = "file")
SOLVE_REFS := []_Solve_Ref {
	{"s_t2", 0.5, _PNAN, 0.05, 0.8, .Two_Sided, 1, 0, 6.3765610190952243362e+1},
	{"s_t1", _PNAN, 25, 0.05, 0.9, .Less, 0, 0, -6.026050832547826638e-1},
	{"s_t1", 0.5, 30, _PNAN, 0.8, .Greater, 0, 0, 3.4532125011800084911e-2},
	{"s_z2", 0.2, _PNAN, 0.05, 0.8, .Two_Sided, 1, 0, 3.9244302546630990186e+2},
	{"s_z1", _PNAN, 100, 0.01, 0.95, .Two_Sided, 0, 0, 4.2206829304484112682e-1},
	{"s_anova", 0.25, _PNAN, 0.05, 0.8, .Two_Sided, 4, 0, 1.7839709722439948934e+2},
	{"s_gof", 0.3, _PNAN, 0.05, 0.8, .Two_Sided, 2, 0, 8.7209561214735549884e+1},
	{"s_ftest", 0.35, _PNAN, 0.05, 0.8, .Two_Sided, 3, 1, 8.9002134580674614872e+1},
	{"s_anova", _PNAN, 120, 0.05, 0.9, .Two_Sided, 3, 0, 3.289393983913601332e-1},
	{"s_t2", _PNAN, 40, 0.05, 0.5, .Less, 1.5, 0, -3.3809101543089410623e-1},
}

@(private = "file")
_nc_eval :: proc(r: _Nc_Ref) -> f64 {
	eval :: proc(d: $D, fn: string, x: f64) -> f64 {
		switch fn {
		case "pdf":
			return st.pdf(d, x)
		case "cdf":
			return st.cdf(d, x)
		case "sf":
			return st.sf(d, x)
		case "ppf":
			return st.ppf(d, x)
		case "isf":
			return st.isf(d, x)
		case "mean":
			return st.mean(d)
		case "var":
			return st.variance(d)
		}
		return math.nan_f64()
	}
	switch r.dist {
	case "nct":
		return eval(st.Noncentral_T{r.p1, r.p2}, r.fn, r.x)
	case "ncx2":
		return eval(st.Noncentral_Chi_Squared{r.p1, r.p2}, r.fn, r.x)
	case "ncf":
		return eval(st.Noncentral_F{r.p1, r.p2, r.p3}, r.fn, r.x)
	}
	return math.nan_f64()
}

@(private = "file")
_power_of :: proc(r: _Power_Ref) -> f64 {
	switch r.name {
	case "t1":
		return st.power_t_one_sample(r.es, r.n, r.alpha, r.alt)
	case "t2":
		return st.power_t_two_sample(r.es, r.n, r.alpha, r.e1, r.alt)
	case "z1":
		return st.power_z_one_sample(r.es, r.n, r.alpha, r.alt)
	case "z2":
		return st.power_z_two_sample(r.es, r.n, r.alpha, r.e1, r.alt)
	case "anova":
		return st.power_anova(r.es, r.n, r.alpha, r.e1)
	case "gof":
		return st.power_chi2_gof(r.es, r.n, r.alpha, r.e1, r.e2)
	case "ftest":
		return st.power_f_test(r.es, r.e1, r.n, r.alpha, r.e2)
	}
	return math.nan_f64()
}

@(private = "file")
_solve_of :: proc(r: _Solve_Ref) -> (f64, bool) {
	switch r.name {
	case "s_t1":
		return st.solve_power_t_one_sample(r.es, r.n, r.alpha, r.pw, r.alt)
	case "s_t2":
		return st.solve_power_t_two_sample(r.es, r.n, r.alpha, r.pw, r.e1, r.alt)
	case "s_z1":
		return st.solve_power_z_one_sample(r.es, r.n, r.alpha, r.pw, r.alt)
	case "s_z2":
		return st.solve_power_z_two_sample(r.es, r.n, r.alpha, r.pw, r.e1, r.alt)
	case "s_anova":
		return st.solve_power_anova(r.es, r.n, r.alpha, r.pw, r.e1)
	case "s_gof":
		return st.solve_power_chi2_gof(r.es, r.n, r.alpha, r.pw, r.e1, r.e2)
	case "s_ftest":
		return st.solve_power_f_test(r.e1, r.es, r.n, r.alpha, r.pw, r.e2)
	}
	return math.nan_f64(), false
}

@(private = "file")
_rel :: proc(got, want: f64) -> f64 {
	if got == want {return 0}
	if math.is_nan(got) || math.is_nan(want) {return math.inf_f64(1)}
	return abs(got - want) / abs(want)
}

// sqrt(n) times the Kolmogorov-Smirnov distance of the draws to the cdf
@(private = "file")
_nc_ks :: proc(d: $D, n: int) -> f64 {
	xs := st.sample(d, n)
	defer delete(xs)
	slice.sort(xs)
	worst := 0.0
	for x, i in xs {
		f := st.cdf(d, x)
		worst = max(worst, abs(f - f64(i) / f64(n)), abs(f - f64(i + 1) / f64(n)))
	}
	return worst * math.sqrt(f64(n))
}

stats_power_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Power analysis and noncentral distributions ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	TOL :: 1e-12

	// 1. noncentral distributions against the references
	{
		worst := [3]f64{}
		names := [3]string{}
		for r in NC_REFS {
			k := 0 if r.dist == "nct" else 1 if r.dist == "ncx2" else 2
			e := _rel(_nc_eval(r), r.want)
			if !(e <= worst[k]) {
				worst[k] = e
				names[k] = fmt.tprintf(
					"%s %s(%v; %v, %v, %v)",
					r.dist,
					r.fn,
					r.x,
					r.p1,
					r.p2,
					r.p3,
				)
			}
		}
		labels := [3]string{"noncentral t", "noncentral chi-squared", "noncentral F"}
		for k in 0 ..< 3 {
			bad := !(worst[k] <= TOL)
			expect(
				&passed,
				&total,
				!bad,
				fmt.tprintf(
					"%s: pdf, cdf, sf, ppf, isf, mean, variance against mpmath (worst %.1e%s%s)",
					labels[k],
					worst[k],
					", " if bad else "",
					names[k] if bad else "",
				),
			)
		}
	}

	// 2. conventions
	{
		nan_ok :=
			math.is_nan(st.noncentral_t_cdf(st.Noncentral_T{0, 1}, 1)) &&
			math.is_nan(st.noncentral_t_cdf(st.Noncentral_T{3, math.inf_f64(1)}, 1)) &&
			math.is_nan(st.noncentral_chi_squared_cdf(st.Noncentral_Chi_Squared{-1, 2}, 1)) &&
			math.is_nan(st.noncentral_chi_squared_sf(st.Noncentral_Chi_Squared{2, -1}, 1)) &&
			math.is_nan(st.noncentral_f_pdf(st.Noncentral_F{1, 0, 1}, 1)) &&
			math.is_nan(st.noncentral_f_ppf(st.Noncentral_F{1, 2, 1}, 1.5)) &&
			math.is_nan(st.noncentral_t_mean(st.Noncentral_T{1, 2})) &&
			math.is_nan(st.noncentral_t_variance(st.Noncentral_T{2, 2})) &&
			math.is_nan(st.noncentral_f_mean(st.Noncentral_F{3, 2, 1})) &&
			math.is_nan(st.noncentral_f_variance(st.Noncentral_F{3, 4, 1}))
		central :=
			st.noncentral_t_cdf(st.Noncentral_T{5, 0}, 1.3) ==
				st.student_t_cdf(st.Student_T{5}, 1.3) &&
			_rel(
				st.noncentral_chi_squared_sf(st.Noncentral_Chi_Squared{4, 0}, 9),
				st.chi_squared_sf(st.Chi_Squared{4}, 9),
			) <
				1e-15 &&
			_rel(
				st.noncentral_f_cdf(st.Noncentral_F{3, 7, 0}, 0.4),
				st.fisher_f_cdf(st.Fisher_F{3, 7}, 0.4),
			) <
				1e-15 &&
			st.noncentral_t_sf(st.Noncentral_T{math.inf_f64(1), 1.5}, 2) ==
				st.normal_sf(st.Normal{1.5, 1}, 2)
		at_zero :=
			_rel(
				st.noncentral_chi_squared_pdf(st.Noncentral_Chi_Squared{2, 3}, 0),
				0.5 * math.exp(-1.5),
			) <
				1e-15 &&
			math.is_inf(st.noncentral_chi_squared_pdf(st.Noncentral_Chi_Squared{1, 3}, 0)) &&
			st.noncentral_chi_squared_pdf(st.Noncentral_Chi_Squared{3, 3}, 0) == 0 &&
			_rel(st.noncentral_f_pdf(st.Noncentral_F{2, 5, 3}, 0), math.exp(-1.5)) < 1e-15 &&
			st.noncentral_t_ppf(st.Noncentral_T{4, 1}, 0) == math.inf_f64(-1) &&
			st.noncentral_t_isf(st.Noncentral_T{4, 1}, 0) == math.inf_f64(1) &&
			st.noncentral_chi_squared_ppf(st.Noncentral_Chi_Squared{4, 1}, 0) == 0 &&
			math.is_inf(st.noncentral_f_isf(st.Noncentral_F{1, 1, 2}, 1e-200))
		// cdf + sf = 1 and quantile round trips
		sums, trips := 0.0, 0.0
		dt := st.Noncentral_T{7, -1.2}
		dc := st.Noncentral_Chi_Squared{3, 6}
		df := st.Noncentral_F{4, 9, 5}
		for x in ([]f64{-3, -0.5, 0.3, 2, 6}) {
			sums = max(sums, abs(st.cdf(dt, x) + st.sf(dt, x) - 1))
			// through the smaller tail: the other one rounds near 1
			p, q := st.cdf(dt, x), st.sf(dt, x)
			trips = max(trips, _rel(st.ppf(dt, p) if p < q else st.isf(dt, q), x))
			if x > 0 {
				sums = max(sums, abs(st.cdf(dc, 3 * x) + st.sf(dc, 3 * x) - 1))
				sums = max(sums, abs(st.cdf(df, x) + st.sf(df, x) - 1))
				trips = max(
					trips,
					_rel(st.isf(dc, st.sf(dc, 3 * x)), 3 * x),
					_rel(st.ppf(dc, st.cdf(dc, 3 * x)), 3 * x),
					_rel(st.ppf(df, st.cdf(df, x)), x),
					_rel(st.isf(df, st.sf(df, x)), x),
				)
			}
		}
		expect(
			&passed,
			&total,
			nan_ok && central && at_zero && sums < 1e-15 && trips < 1e-12,
			fmt.tprintf(
				"conventions: NaN for invalid parameters and undefined moments, nc = 0 is the central distribution, df = +Inf the normal, densities at 0, cdf + sf = 1 (%.1e), quantile round trips (%.1e)",
				sums,
				trips,
			),
		)
	}

	// 3. random draws
	{
		N :: 4000
		k1 := _nc_ks(st.Noncentral_T{4, 1.5}, N)
		k2 := _nc_ks(st.Noncentral_Chi_Squared{3, 5}, N)
		k3 := _nc_ks(st.Noncentral_F{4, 12, 6}, N)
		worst := max(k1, k2, k3)
		expect(
			&passed,
			&total,
			worst < 1.95,
			fmt.tprintf(
				"noncentral draws: Kolmogorov-Smirnov √n·D below 1.95 for t, chi-squared, F (largest %.2f)",
				worst,
			),
		)
	}

	// 4. power
	{
		worst := 0.0
		name := ""
		for r in POWER_REFS {
			e := _rel(_power_of(r), r.want)
			if !(e <= worst) {worst, name = e, fmt.tprintf("%s(%v, %v)", r.name, r.es, r.n)}
		}
		bad := !(worst <= TOL)
		expect(
			&passed,
			&total,
			!bad,
			fmt.tprintf(
				"power of one- and two-sample t and z tests (all alternatives, size ratios), ANOVA, chi-squared goodness of fit, F test against mpmath (worst %.1e%s%s)",
				worst,
				", " if bad else "",
				name if bad else "",
			),
		)
	}

	// 5. solving for sample size, effect size, alpha
	{
		worst := 0.0
		name := ""
		all_ok := true
		for r in SOLVE_REFS {
			v, ok := _solve_of(r)
			all_ok &&= ok
			e := _rel(v, r.want)
			if !(e <= worst) {worst, name = e, r.name}
		}
		n_t, _ := st.solve_power_t_two_sample(effect_size = 0.5, power = 0.8)
		n_h, _ := st.solve_power_z_two_sample(effect_size = 0.2, power = 0.8)
		n_f, _ := st.solve_power_anova(effect_size = 0.25, power = 0.8, k_groups = 4)
		n_w, _ := st.solve_power_chi2_gof(effect_size = 0.3, power = 0.8)
		cohen :=
			math.round(n_t) == 64 &&
			math.round(n_h) == 392 &&
			math.round(n_f / 4) == 45 &&
			math.round(n_w) == 87
		// solving for the power is the power itself
		pw, pok := st.solve_power_t_one_sample(effect_size = 0.5, nobs = 20)
		same := pok && pw == st.power_t_one_sample(0.5, 20)
		bad := !(worst <= TOL)
		expect(
			&passed,
			&total,
			!bad && all_ok && cohen && same,
			fmt.tprintf(
				"solve for sample size, effect size (sign of the alternative) and alpha against mpmath roots (worst %.1e%s%s); Cohen's tables: 64, 392, 45 per group, 87",
				worst,
				", " if bad else "",
				name if bad else "",
			),
		)
	}

	// 6. effect sizes
	{
		x := []f64{1000004.2, 1000005.1, 1000003.8, 1000006.0, 1000004.4}
		y := []f64{1000003.1, 1000002.9, 1000004.0, 1000003.5}
		d, dok := st.cohen_d(x, y)
		d1, d1ok := st.cohen_d_one_sample(x, 1000004)
		w, wok := st.cohen_w([]f64{0.25, 0.25, 0.25, 0.25}, []f64{1, 2, 3, 4})
		worst := max(
			_rel(d, 1.8206409992311952288),
			_rel(d1, 0.80829037687488580875),
			_rel(w, 0.44721359549995793928),
			_rel(st.cohen_h(0.65, 0.45), 0.40486007517695732855),
			_rel(st.cohen_f(0.2), 0.5),
		)
		_, b1 := st.cohen_d(x[:1], y[:1])
		_, b2 := st.cohen_w([]f64{0.5, 0.5}, []f64{1, 2, 3})
		_, b3 := st.cohen_w([]f64{0, 1}, []f64{0.5, 0.5})
		invalid :=
			!b1 && !b2 && !b3 && math.is_nan(st.cohen_h(1.2, 0.5)) && math.is_nan(st.cohen_f(-0.1))
		expect(
			&passed,
			&total,
			dok && d1ok && wok && worst < 1e-13 && invalid,
			fmt.tprintf(
				"effect sizes: Cohen's d (values near 1e6), one-sample d, h, f from eta², w (worst %.1e); invalid input",
				worst,
			),
		)
	}

	// 6b. the log-rank test: Schoenfeld's and Freedman's formulas against
	// 40-digit mpmath (closed forms, roots by mpmath's solvers); gsDesign's
	// nEvents(hr = 0.75) = 379.35 events
	{
		worst := 0.0
		M :: st.Logrank_Power_Method
		// method, value from the library, mpmath reference
		Case :: struct {
			got, want: f64,
		}
		cases := make([dynamic]Case, context.temp_allocator)
		wants := [2][7]f64 {
			{
				379.3508004143726981783,
				181.2021658911627583454,
				0.5296288995547364145930,
				0.3132694149820676187460,
				0.6058261679543884354160,
				1.624678905357931120943,
				0.07070821689094144275950,
			},
			{
				384.5941649569837465249,
				158.9247738042893693350,
				0.5240924362220981740839,
				0.3392105692327660854746,
				0.5992565468135116361262,
				1.568008260183495512133,
				0.07589581626037803812229,
			},
		}
		for m, k in ([2]M{.Schoenfeld, .Freedman}) {
			d1, _ := st.solve_power_logrank(hazard_ratio = 0.75, power = 0.8, method = m)
			d2, _ := st.solve_power_logrank(
				hazard_ratio = 0.6,
				power = 0.9,
				alpha = 0.025,
				allocation = 2.0 / 3,
				method = m,
				alternative = .Less,
			)
			p1 := st.power_logrank(0.75, 200, method = m)
			p2 := st.power_logrank(1.3, 150, allocation = 0.3, method = m)
			h1, _ := st.solve_power_logrank(events = 125, power = 0.8, method = m)
			h2, _ := st.solve_power_logrank(
				events = 125,
				power = 0.8,
				allocation = 0.3,
				method = m,
				alternative = .Greater,
			)
			a1, _ := st.solve_power_logrank(
				hazard_ratio = 0.7,
				events = 300,
				alpha = math.QNAN_F64,
				power = 0.9,
				method = m,
			)
			for g, j in ([7]f64{d1, d2, p1, p2, h1, h2, a1}) {append(&cases, Case{g, wants[k][j]})}
		}
		for c in cases {worst = max(worst, abs(c.got - c.want) / abs(c.want))}
		// two-sided Schoenfeld power is the same for HR and 1/HR; power = alpha at HR = 1
		sym :=
			abs(st.power_logrank(0.7, 250) - st.power_logrank(1 / 0.7, 250)) < 1e-15 &&
			abs(st.power_logrank(1, 250, alpha = 0.01) - 0.01) < 1e-15
		_, b1 := st.solve_power_logrank(hazard_ratio = 0.75, power = 0.8, allocation = 1)
		_, b2 := st.solve_power_logrank(events = 10, power = 0.999999, method = .Freedman) // Freedman's mean is bounded
		nan_ok :=
			math.is_nan(st.power_logrank(0, 100)) &&
			math.is_nan(st.power_logrank(0.7, 100, allocation = 0))
		expect(
			&passed,
			&total,
			worst <= 1e-13 && sym && !b1 && !b2 && nan_ok,
			fmt.tprintf(
				"log-rank power, Schoenfeld and Freedman: events, power, hazard ratio, alpha, unequal allocation, one-sided (worst %.1e); HR and 1/HR, HR = 1 gives alpha; invalid input",
				worst,
			),
		)
	}

	// 7. invalid input and powers out of reach
	{
		_, a1 := st.solve_power_t_one_sample(power = 0.8) // two unknowns
		_, a2 := st.solve_power_t_one_sample(effect_size = 0.5, nobs = 20, power = 0.8) // none
		_, a3 := st.solve_power_t_one_sample(nobs = 20, power = 0.03) // below alpha
		_, a4 := st.solve_power_t_two_sample(effect_size = 0, power = 0.8) // no effect
		_, a5 := st.solve_power_z_one_sample(effect_size = 0.3, power = 1)
		_, a6 := st.solve_power_anova(effect_size = 0.25, power = 0.8, k_groups = 1)
		_, a7 := st.solve_power_t_one_sample(effect_size = 0.5, nobs = 1, power = 0.8)
		_, a8 := st.solve_power_chi2_gof(effect_size = 0.3, power = 0.8, n_bins = 3, ddof = 2)
		nan_ok :=
			math.is_nan(st.power_t_one_sample(0.5, 1)) &&
			math.is_nan(st.power_t_two_sample(0.5, 20, 1.5)) &&
			math.is_nan(st.power_z_two_sample(0.5, 20, 0.05, 0)) &&
			math.is_nan(st.power_anova(0.25, 4, 0.05, 4)) &&
			math.is_nan(st.power_chi2_gof(0.3, 50, 0.05, 1)) &&
			math.is_nan(st.power_f_test(0.3, 0, 20)) &&
			math.is_nan(st.power_z_one_sample(math.nan_f64(), 20))
		// at zero effect the power is alpha
		zero :=
			abs(st.power_t_two_sample(0, 30) - 0.05) < 1e-15 &&
			abs(st.power_anova(0, 30, 0.01, 3) - 0.01) < 1e-15
		expect(
			&passed,
			&total,
			!a1 && !a2 && !a3 && !a4 && !a5 && !a6 && !a7 && !a8 && nan_ok && zero,
			"ok = false for no or two unknowns, a power at or below alpha, a zero effect, power 1, invalid groups, bins or nobs; NaN power for invalid arguments; power = alpha at zero effect",
		)
	}

	fmt.printf("Power analysis: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
