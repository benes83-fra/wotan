package tests

import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Trend tests and extreme values in wotan/stats.
//
// - mann_kendall (with and without the continuity correction, Hamed-Rao),
//   sens_slope (95% and 90% intervals), pettitt_test and
//   seasonal_mann_kendall against a line-by-line Python port of R's trend
//   package (mk.test, sens.slope, pettitt.test, smk.test) and of
//   modifiedmk::mmkh, each also checked against pymannkendall; on R's Nile
//   and nottem and on Potsdam's annual maximum temperatures.
// - identities: S against the O(n²) definition with ties, tau and the
//   uncorrected p-value = kendall's tau-b and asymptotic p-value against
//   time, Sen's slope with times = per step / step size, Pettitt on the
//   reversed series, seasons = mann_kendall of each season.
// - gev_return_level: Port Pirie (Coles 2001, ch. 3) against 40-digit
//   mpmath (fit, standard errors, delta method, profile likelihood at
//   T = 10) and an independent scipy profile likelihood (T = 100, Potsdam
//   precipitation); Coles' printed estimates.
// - gev_regression: Potsdam annual maxima with a linear trend in the
//   location against 40-digit mpmath (coefficients, observed-information
//   standard errors, log-likelihood, effective 100-year levels); a trend in
//   the log scale against scipy; no covariates = fit_gen_extreme.
// - ok = false for invalid input.

@(private = "file")
_tr_rel :: proc(got, want: f64) -> f64 {
	if want == 0 {return abs(got)}
	return abs(got - want) / abs(want)
}

@(private = "file")
_Worst :: struct {
	err:    f64,
	where_: string,
	count:  int,
}

@(private = "file")
_tr_check :: proc(w: ^_Worst, got, want: f64, name: string) {
	e := _tr_rel(got, want)
	if math.is_nan(got) != math.is_nan(want) {e = math.inf_f64(1)}
	if math.is_nan(want) && math.is_nan(got) {e = 0}
	w.count += 1
	if !(e <= w.err) {w.err, w.where_ = e, name}
}

stats_trend_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Trend tests and extreme values ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	report :: proc(passed, total: ^int, w: _Worst, tol: f64, name: string) {
		ok := w.count > 0 && w.err <= tol
		expect(
			passed,
			total,
			ok,
			fmt.tprintf(
				"%s (%d checks, worst %.1e%s%s)",
				name,
				w.count,
				w.err,
				" at " if !ok else "",
				w.where_ if !ok else "",
			),
		)
	}
	nile, txmax, nottem := _TR_NILE[:], _TR_TXMAX[:], _TR_NOTTEM[:]

	// 1. Mann-Kendall, Hamed-Rao, Sen, Pettitt against the R ports
	{
		Ref :: struct {
			s, var_s, z, p, tau, z_nc, p_nc: f64,
			hr_f, hr_var, hr_z, hr_p:        f64,
			slope, lo, hi, icpt, lo90, hi90: f64,
			pet_u:                           f64,
			pet_k:                           int,
			pet_p:                           f64,
		}
		refs := [2]Ref {
			{
				-1387,
				112728.33333333333,
				-4.128066522844101,
				3.658262921664327e-05,
				-0.28074133472461305,
				-4.131044925818736,
				3.6111799194816154e-05,
				2.1428983270987203,
				241565.3569166269,
				-2.8199791956451388,
				0.0048026763101827324,
				-2.6,
				-3.627906976744186,
				-1.4285714285714286,
				1022.2,
				-3.4285714285714284,
				-1.6590909090909092,
				1617,
				28,
				3.5910221769362927e-07,
			},
			{
				2185,
				264194.3333333333,
				4.249040639800695,
				2.1468797166357856e-05,
				0.25027573907614753,
				4.250986171229175,
				2.1283131030832085e-05,
				0.7917291482685217,
				209170.3545073699,
				4.775320970980298,
				1.7942084951990325e-06,
				0.01978938130759103,
				0.011009174311926632,
				0.02882882882882879,
				32.79390083369899,
				0.012359550561797768,
				0.027586206896551748,
				1891,
				89,
				0.00023440245291340463,
			},
		}
		w: _Worst
		all_ok := true
		for x, k in ([2][]f64{nile, txmax}) {
			r := refs[k]
			nm := "Nile" if k == 0 else "Potsdam"
			m, ok1 := st.mann_kendall(x)
			mn, ok2 := st.mann_kendall(x, {no_continuity = true})
			h, ok3 := st.mann_kendall(x, {hamed_rao = true})
			s, ok4 := st.sens_slope(x)
			s9, ok5 := st.sens_slope(x, confidence = 0.9)
			p, ok6 := st.pettitt_test(x)
			all_ok =
				all_ok &&
				ok1 &&
				ok2 &&
				ok3 &&
				ok4 &&
				ok5 &&
				ok6 &&
				p.change == r.pet_k &&
				m.n == len(x)
			_tr_check(&w, m.s, r.s, fmt.tprintf("%s S", nm))
			_tr_check(&w, m.var_s, r.var_s, fmt.tprintf("%s var S", nm))
			_tr_check(&w, m.z, r.z, fmt.tprintf("%s z", nm))
			_tr_check(&w, m.p_value, r.p, fmt.tprintf("%s p", nm))
			_tr_check(&w, m.tau, r.tau, fmt.tprintf("%s tau", nm))
			_tr_check(&w, mn.z, r.z_nc, fmt.tprintf("%s z no continuity", nm))
			_tr_check(&w, mn.p_value, r.p_nc, fmt.tprintf("%s p no continuity", nm))
			_tr_check(&w, h.correction, r.hr_f, fmt.tprintf("%s Hamed-Rao factor", nm))
			_tr_check(&w, h.var_s, r.hr_var, fmt.tprintf("%s Hamed-Rao var", nm))
			_tr_check(&w, h.z, r.hr_z, fmt.tprintf("%s Hamed-Rao z", nm))
			_tr_check(&w, h.p_value, r.hr_p, fmt.tprintf("%s Hamed-Rao p", nm))
			_tr_check(&w, s.slope, r.slope, fmt.tprintf("%s Sen slope", nm))
			_tr_check(&w, s.ci_low, r.lo, fmt.tprintf("%s Sen low", nm))
			_tr_check(&w, s.ci_high, r.hi, fmt.tprintf("%s Sen high", nm))
			_tr_check(&w, s.intercept, r.icpt, fmt.tprintf("%s Sen intercept", nm))
			_tr_check(&w, s9.ci_low, r.lo90, fmt.tprintf("%s Sen low 90", nm))
			_tr_check(&w, s9.ci_high, r.hi90, fmt.tprintf("%s Sen high 90", nm))
			_tr_check(&w, p.statistic, r.pet_u, fmt.tprintf("%s Pettitt U", nm))
			_tr_check(&w, p.p_value, r.pet_p, fmt.tprintf("%s Pettitt p", nm))
		}
		expect(
			&passed,
			&total,
			all_ok,
			"mann_kendall / sens_slope / pettitt_test run, change points 28 (Nile) and 89 (Potsdam)",
		)
		report(
			&passed,
			&total,
			w,
			1e-13,
			"Mann-Kendall, Hamed-Rao, Sen, Pettitt on Nile and Potsdam = R trend / modifiedmk ports",
		)
	}

	// 2. seasonal Mann-Kendall on nottem
	{
		season_s := [12]f64{-7, 3, 1, 31, -23, 45, -9, 80, 67, -2, 59, -21}
		season_p := [12]f64 {
			0.8451981008518327,
			0.9482355090600063,
			1.0,
			0.329625239669862,
			0.474045302615971,
			0.153205400986193,
			0.7951021437714049,
			0.010213630825139668,
			0.03173458484842397,
			0.9740631049636765,
			0.059464036786135835,
			0.5161913565020787,
		}
		season_slope := [12]f64 {
			-0.021428571428571228,
			0.007631578947368529,
			0.003846153846153901,
			0.04939393939393953,
			-0.05419580419580437,
			0.08901098901098922,
			-0.03650793650793613,
			0.2222222222222222,
			0.16666666666666666,
			0.0,
			0.23333333333333428,
			-0.09545454545454546,
		}
		r, ok := st.seasonal_mann_kendall(nottem, 12)
		defer st.seasonal_mann_kendall_destroy(&r)
		w: _Worst
		_tr_check(&w, r.s, 224, "S")
		_tr_check(&w, r.var_s, 11364, "var S")
		_tr_check(&w, r.z, 2.0918919588776657, "z")
		_tr_check(&w, r.p_value, 0.0364481815726198, "p")
		_tr_check(&w, r.slope, 0.05000000000000071, "seasonal slope")
		for g in 0 ..< 12 {
			_tr_check(&w, r.season[g].s, season_s[g], fmt.tprintf("S of month %d", g + 1))
			_tr_check(&w, r.season[g].p_value, season_p[g], fmt.tprintf("p of month %d", g + 1))
			_tr_check(&w, r.slopes[g], season_slope[g], fmt.tprintf("slope of month %d", g + 1))
		}
		expect(
			&passed,
			&total,
			ok && r.period == 12 && r.n == 240,
			"seasonal_mann_kendall on nottem runs",
		)
		report(
			&passed,
			&total,
			w,
			1e-13,
			"seasonal Mann-Kendall on nottem = R smk.test port and pymannkendall",
		)
	}

	// 3. identities
	{
		w: _Worst
		ok_all := true
		// S by its O(n²) definition, on data with many ties; tau and the
		// uncorrected p-value = Kendall's tau-b against time
		for trial in 0 ..< 20 {
			n := 5 + trial * 7
			x := make([]f64, n, context.temp_allocator)
			t := make([]f64, n, context.temp_allocator)
			for i in 0 ..< n {
				x[i] = math.round(rand.float64() * 6) + 0.1 * f64(i % 3)
				t[i] = f64(i)
			}
			s := 0.0
			for i in 0 ..< n {for j in i + 1 ..< n {s += math.sign(x[j] - x[i])}}
			m, ok := st.mann_kendall(x, {no_continuity = true})
			k, ok2 := st.kendall(t, x, method = .Asymptotic)
			ok_all = ok_all && ok && ok2
			_tr_check(&w, m.s, s, fmt.tprintf("S, n = %d", n))
			_tr_check(&w, m.tau, k.coefficient, fmt.tprintf("tau = tau-b, n = %d", n))
			_tr_check(&w, m.p_value, k.p_value, fmt.tprintf("p = kendall's, n = %d", n))
		}
		// Sen's slope: times 1893, 1894, ... give the slope per step; times
		// in steps of 2 halve it
		yrs := make([]f64, len(txmax), context.temp_allocator)
		half := make([]f64, len(txmax), context.temp_allocator)
		for i in 0 ..< len(txmax) {yrs[i] = f64(1893 + i); half[i] = 2 * f64(i)}
		s0, _ := st.sens_slope(txmax)
		s1, _ := st.sens_slope(txmax, yrs)
		s2, _ := st.sens_slope(txmax, half)
		_tr_check(&w, s1.slope, s0.slope, "Sen slope per year")
		_tr_check(&w, s1.ci_low, s0.ci_low, "Sen low per year")
		_tr_check(&w, s1.intercept, s0.intercept - 1893 * s0.slope, "Sen intercept at year 0")
		_tr_check(&w, s2.slope, 0.5 * s0.slope, "Sen slope per 2 steps")
		// Pettitt on the reversed series: the same statistic, the change at n - k
		rev := make([]f64, len(nile), context.temp_allocator)
		for v, i in nile {rev[len(nile) - 1 - i] = v}
		p0, _ := st.pettitt_test(nile)
		p1, _ := st.pettitt_test(rev)
		ok_all = ok_all && p1.change == len(nile) - p0.change
		_tr_check(&w, p1.statistic, p0.statistic, "Pettitt reversed")
		// seasons = mann_kendall of each season (series not a whole number of cycles)
		part := nottem[:233]
		sm, _ := st.seasonal_mann_kendall(part, 12)
		defer st.seasonal_mann_kendall_destroy(&sm)
		tot := 0.0
		for g in 0 ..< 12 {
			xs := make([dynamic]f64, context.temp_allocator)
			for i := g; i < len(part); i += 12 {append(&xs, part[i])}
			m, _ := st.mann_kendall(xs[:])
			ss, _ := st.sens_slope(xs[:])
			_tr_check(&w, sm.season[g].s, m.s, fmt.tprintf("season %d S", g))
			_tr_check(&w, sm.season[g].p_value, m.p_value, fmt.tprintf("season %d p", g))
			_tr_check(&w, sm.slopes[g], ss.slope, fmt.tprintf("season %d slope", g))
			tot += m.var_s
		}
		_tr_check(&w, sm.var_s, tot, "seasonal var = sum")
		expect(
			&passed,
			&total,
			ok_all,
			"identities run; Pettitt change of the reversed series = n - k",
		)
		report(
			&passed,
			&total,
			w,
			1e-14,
			"S = O(n²) definition, tau and p = kendall, Sen with times, Pettitt reversed, seasons",
		)
	}

	// 4. GEV return levels
	{
		pp := _TR_PORTPIRIE[:]
		f, ok := st.fit_gen_extreme(pp)
		w, wp: _Worst
		// 40-digit mpmath: the fit, its observed-information standard errors
		_tr_check(&w, f.dist.shape, -0.050109531519732964749, "Port Pirie shape")
		_tr_check(&w, f.dist.loc, 3.874749855058515805, "Port Pirie loc")
		_tr_check(&w, f.dist.scale, 0.19804395712221307515, "Port Pirie scale")
		_tr_check(&w, f.log_likelihood, 4.3390584736794197171, "Port Pirie log-likelihood")
		Lv :: struct {
			T, level, se, lo, hi: f64,
		}
		// profile limits at T = 10 from mpmath; at T = 100 from scipy
		lv := [2]Lv {
			{
				10,
				4.2962119390575400006,
				0.055016290434446228028,
				4.2046112558273856232,
				4.4450803293573532216,
			},
			{
				100,
				4.688403755908799292,
				0.15882055008286944236,
				4.490436810835341,
				5.260704571483175,
			},
		}
		for l in lv {
			d, ok1 := st.gev_return_level(f, nil, l.T, method = .Delta)
			p, ok2 := st.gev_return_level(f, pp, l.T)
			ok = ok && ok1 && ok2 && p.method == .Profile
			_tr_check(&w, d.level, l.level, fmt.tprintf("T %v level", l.T))
			_tr_check(&wp, d.std_error, l.se, fmt.tprintf("T %v se", l.T))
			_tr_check(
				&wp,
				d.ci_low,
				l.level - 1.959963984540054 * l.se,
				fmt.tprintf("T %v delta low", l.T),
			)
			_tr_check(&wp, p.ci_low, l.lo, fmt.tprintf("T %v profile low", l.T))
			_tr_check(&wp, p.ci_high, l.hi, fmt.tprintf("T %v profile high", l.T))
			_tr_check(&w, p.level, d.level, fmt.tprintf("T %v level by both", l.T))
		}
		// Potsdam's heavy-tailed precipitation maxima: scipy profile limits
		fp, okp := st.fit_gen_extreme(_TR_PMAX[:])
		pr := [2]Lv {
			{10, 0, 0, 50.71068046349372, 65.17439196908082},
			{100, 0, 0, 79.95849103727943, 151.7193151100114},
		}
		for l in pr {
			p, ok3 := st.gev_return_level(fp, _TR_PMAX[:], l.T)
			okp = okp && ok3
			_tr_check(&wp, p.ci_low, l.lo, fmt.tprintf("precipitation T %v low", l.T))
			_tr_check(&wp, p.ci_high, l.hi, fmt.tprintf("precipitation T %v high", l.T))
		}
		// Coles (2001) §3.4.1 prints 3.87 (0.028), 0.198 (0.020), -0.050 (0.098)
		pub :=
			abs(f.dist.loc - 3.87) <= 0.005 &&
			abs(f.dist.scale - 0.198) <= 0.0005 &&
			abs(f.dist.shape + 0.050) <= 0.0005 &&
			abs(f.se[1] - 0.028) <= 0.0005 &&
			abs(f.se[2] - 0.020) <= 0.0005 &&
			abs(f.se[0] - 0.098) <= 0.0005
		expect(
			&passed,
			&total,
			ok && okp && pub,
			"gev_return_level runs; Port Pirie = Coles' printed estimates",
		)
		report(&passed, &total, w, 1e-13, "return levels: fit and level = 40-digit mpmath")
		report(
			&passed,
			&total,
			wp,
			1e-9,
			"return levels: se (numeric Hessian), delta and profile limits = mpmath / scipy",
		)
	}

	// 5. GEV regression
	{
		yrs := make([]f64, len(txmax), context.temp_allocator)
		for i in 0 ..< len(txmax) {yrs[i] = f64(1893 + i)}
		w, ws: _Worst
		r, ok := st.gev_regression(txmax, {yrs}, {"year"}, nil, nil)
		defer st.gev_regression_destroy(&r)
		par := [4]f64 {
			-6.2167247803973743511,
			0.020213284536713769172,
			0.64201273684438094275,
			-0.29686118381467411813,
		}
		se := [4]f64 {
			8.3438036095144799285,
			0.004262844307817486931,
			0.06945368311465113048,
			0.062154760851822203012,
		}
		for j in 0 ..< 4 {
			_tr_check(&w, r.params[j], par[j], fmt.tprintf("coefficient %s", r.names[j]))
			_tr_check(&ws, r.std_errors[j], se[j], fmt.tprintf("se %s", r.names[j]))
		}
		_tr_check(&w, r.log_likelihood, -273.24052132598743368, "log-likelihood")
		_tr_check(&w, r.shape, par[3], "shape field")
		rl := [2][3]f64 {
			{1900, 36.956048370434344404, 0.47746293576123750569},
			{2025, 39.482708937523565551, 0.43649395378914618717},
		}
		for v in rl {
			l, ok1 := st.gev_regression_return_level(&r, 100, {v[0]})
			ok = ok && ok1
			_tr_check(&w, l.level, v[1], fmt.tprintf("100-year level in %v", v[0]))
			_tr_check(&ws, l.std_error, v[2], fmt.tprintf("100-year se in %v", v[0]))
		}
		d, _ := st.gev_regression_distribution(&r, {1950})
		_tr_check(&w, d.loc, r.location[1950 - 1893], "distribution = fitted location")
		_tr_check(&w, d.scale, r.scale[0], "constant scale")
		st0, _ := st.fit_gen_extreme(txmax)
		_tr_check(&w, r.stationary_log_likelihood, st0.log_likelihood, "stationary log-likelihood")
		_tr_check(&w, r.lr_statistic, 2 * (r.log_likelihood - st0.log_likelihood), "LR statistic")
		ok =
			ok &&
			r.converged &&
			r.lr_df == 1 &&
			r.n_location == 2 &&
			r.n_scale == 1 &&
			len(r.names) == 4
		ok =
			ok &&
			r.names[0] == "Intercept" &&
			r.names[1] == "year" &&
			r.names[2] == "scale_Intercept" &&
			r.names[3] == "shape"
		// a trend in the log scale as well: scipy (Nelder-Mead + BFGS)
		r2, ok2 := st.gev_regression(txmax, {yrs}, {"year"}, {yrs}, {"year"})
		defer st.gev_regression_destroy(&r2)
		par2 := [5]f64 {
			-1.2844549452146978,
			0.017692311030184395,
			-2.6354422521179925,
			0.0016695040982455467,
			-0.2923904093470964,
		}
		wsc: _Worst
		for j in 0 ..< 5 {_tr_check(&wsc, r2.params[j], par2[j], fmt.tprintf("scale model %s", r2.names[j]))}
		_tr_check(&w, r2.log_likelihood, -272.70355079644094, "scale model log-likelihood")
		ok = ok && ok2 && r2.names[3] == "scale_year" && r2.lr_df == 2
		// no covariates = the stationary fit
		r0, ok0 := st.gev_regression(txmax, nil, nil, nil, nil)
		defer st.gev_regression_destroy(&r0)
		_tr_check(&w, r0.log_likelihood, st0.log_likelihood, "no covariates: log-likelihood")
		_tr_check(&ws, r0.params[0], st0.dist.loc, "no covariates: loc")
		_tr_check(&ws, math.exp(r0.params[1]), st0.dist.scale, "no covariates: scale")
		_tr_check(&ws, r0.params[2], st0.dist.shape, "no covariates: shape")
		ok = ok && ok0 && r0.lr_df == 0 && math.is_nan(r0.lr_p_value)
		expect(
			&passed,
			&total,
			ok,
			"gev_regression runs and converges; names, LR test, distribution",
		)
		report(
			&passed,
			&total,
			w,
			1e-12,
			"GEV regression: coefficients, log-likelihood, return levels = 40-digit mpmath",
		)
		report(
			&passed,
			&total,
			ws,
			1e-9,
			"GEV regression: observed-information se = mpmath; no covariates = fit_gen_extreme",
		)
		report(&passed, &total, wsc, 1e-6, "GEV regression with a log-scale trend = scipy")
	}

	// 6. invalid input
	{
		nan := math.nan_f64()
		_, a := st.mann_kendall({1, 2})
		_, b := st.mann_kendall({1, nan, 3, 4})
		_, c := st.mann_kendall(nile, {hamed_rao = true, lag_significance = 1.5})
		_, d := st.sens_slope({1})
		_, e := st.sens_slope(nile, nile[:10])
		_, f := st.sens_slope({1, 2, 3}, {5, 5, 5})
		_, g := st.sens_slope(nile, confidence = 1)
		_, h := st.pettitt_test({1})
		_, i := st.seasonal_mann_kendall(nottem, 1)
		_, j := st.seasonal_mann_kendall(nottem[:30], 12)
		fit, _ := st.fit_gen_extreme(_TR_PORTPIRIE[:])
		_, k := st.gev_return_level(fit, nil, 1)
		_, l := st.gev_return_level(fit, nil, 10, confidence = 1)
		_, m := st.gev_return_level(fit, nil, 10)
		yrs := make([]f64, 10, context.temp_allocator)
		_, n := st.gev_regression(txmax, {yrs}, {"year"}, nil, nil)
		_, o := st.gev_regression(txmax[:4], {yrs[:4]}, {"year"}, nil, nil)
		_, p := st.gev_regression(txmax, nil, {"year"}, nil, nil)
		bad := [?]bool{a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p}
		none := true
		for v in bad {none = none && !v}
		expect(&passed, &total, none, "ok = false for invalid input (16 cases)")
	}

	fmt.printf("Trend tests and extreme values: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

// ---------------------------------------------------------------------------
// data

// R datasets::Nile: annual flow of the Nile at Aswan, 1871-1970 (10^8 m³)
@(private = "file")
_TR_NILE := [?]f64 {
	1120.0,
	1160.0,
	963.0,
	1210.0,
	1160.0,
	1160.0,
	813.0,
	1230.0,
	1370.0,
	1140.0,
	995.0,
	935.0,
	1110.0,
	994.0,
	1020.0,
	960.0,
	1180.0,
	799.0,
	958.0,
	1140.0,
	1100.0,
	1210.0,
	1150.0,
	1250.0,
	1260.0,
	1220.0,
	1030.0,
	1100.0,
	774.0,
	840.0,
	874.0,
	694.0,
	940.0,
	833.0,
	701.0,
	916.0,
	692.0,
	1020.0,
	1050.0,
	969.0,
	831.0,
	726.0,
	456.0,
	824.0,
	702.0,
	1120.0,
	1100.0,
	832.0,
	764.0,
	821.0,
	768.0,
	845.0,
	864.0,
	862.0,
	698.0,
	845.0,
	744.0,
	796.0,
	1040.0,
	759.0,
	781.0,
	865.0,
	845.0,
	944.0,
	984.0,
	897.0,
	822.0,
	1010.0,
	771.0,
	676.0,
	649.0,
	846.0,
	812.0,
	742.0,
	801.0,
	1040.0,
	860.0,
	874.0,
	848.0,
	890.0,
	744.0,
	749.0,
	838.0,
	1050.0,
	918.0,
	986.0,
	797.0,
	923.0,
	975.0,
	815.0,
	1020.0,
	906.0,
	901.0,
	1170.0,
	912.0,
	746.0,
	919.0,
	718.0,
	714.0,
	740.0,
}

// R datasets::nottem: monthly mean air temperature at Nottingham, 1920-1939 (°F)
@(private = "file")
_TR_NOTTEM := [?]f64 {
	40.6,
	40.8,
	44.4,
	46.7,
	54.1,
	58.5,
	57.7,
	56.4,
	54.3,
	50.5,
	42.9,
	39.8,
	44.2,
	39.8,
	45.1,
	47.0,
	54.1,
	58.7,
	66.3,
	59.9,
	57.0,
	54.2,
	39.7,
	42.8,
	37.5,
	38.7,
	39.5,
	42.1,
	55.7,
	57.8,
	56.8,
	54.3,
	54.3,
	47.1,
	41.8,
	41.7,
	41.8,
	40.1,
	42.9,
	45.8,
	49.2,
	52.7,
	64.2,
	59.6,
	54.4,
	49.2,
	36.3,
	37.6,
	39.3,
	37.5,
	38.3,
	45.5,
	53.2,
	57.7,
	60.8,
	58.2,
	56.4,
	49.8,
	44.4,
	43.6,
	40.0,
	40.5,
	40.8,
	45.1,
	53.8,
	59.4,
	63.5,
	61.0,
	53.0,
	50.0,
	38.1,
	36.3,
	39.2,
	43.4,
	43.4,
	48.9,
	50.6,
	56.8,
	62.5,
	62.0,
	57.5,
	46.7,
	41.6,
	39.8,
	39.4,
	38.5,
	45.3,
	47.1,
	51.7,
	55.0,
	60.4,
	60.5,
	54.7,
	50.3,
	42.3,
	35.2,
	40.8,
	41.1,
	42.8,
	47.3,
	50.9,
	56.4,
	62.2,
	60.5,
	55.4,
	50.2,
	43.0,
	37.3,
	34.8,
	31.3,
	41.0,
	43.9,
	53.1,
	56.9,
	62.5,
	60.3,
	59.8,
	49.2,
	42.9,
	41.9,
	41.6,
	37.1,
	41.2,
	46.9,
	51.2,
	60.4,
	60.1,
	61.6,
	57.0,
	50.9,
	43.0,
	38.8,
	37.1,
	38.4,
	38.4,
	46.5,
	53.5,
	58.4,
	60.6,
	58.2,
	53.8,
	46.6,
	45.5,
	40.6,
	42.4,
	38.4,
	40.3,
	44.6,
	50.9,
	57.0,
	62.1,
	63.5,
	56.3,
	47.3,
	43.6,
	41.8,
	36.2,
	39.3,
	44.5,
	48.7,
	54.2,
	60.8,
	65.5,
	64.9,
	60.1,
	50.2,
	42.1,
	35.8,
	39.4,
	38.2,
	40.4,
	46.9,
	53.4,
	59.6,
	66.5,
	60.4,
	59.2,
	51.2,
	42.8,
	45.8,
	40.0,
	42.6,
	43.5,
	47.1,
	50.0,
	60.5,
	64.6,
	64.0,
	56.8,
	48.6,
	44.2,
	36.4,
	37.3,
	35.0,
	44.0,
	43.9,
	52.7,
	58.6,
	60.0,
	61.1,
	58.1,
	49.6,
	41.6,
	41.3,
	40.8,
	41.0,
	38.4,
	47.4,
	54.1,
	58.6,
	61.4,
	61.8,
	56.3,
	50.9,
	41.4,
	37.1,
	42.1,
	41.2,
	47.3,
	46.6,
	52.4,
	59.0,
	59.6,
	60.4,
	57.0,
	50.7,
	47.8,
	39.2,
	39.4,
	40.9,
	42.4,
	47.8,
	52.4,
	58.0,
	60.7,
	61.8,
	58.2,
	46.7,
	46.6,
	37.8,
}

// texmex/ismev portpirie: annual maximum sea level at Port Pirie, South
// Australia, 1923-1987 (m), Coles (2001) ch. 3
@(private = "file")
_TR_PORTPIRIE := [?]f64 {
	4.03,
	3.83,
	3.65,
	3.88,
	4.01,
	4.08,
	4.18,
	3.8,
	4.36,
	3.96,
	3.98,
	4.69,
	3.85,
	3.96,
	3.85,
	3.93,
	3.75,
	3.63,
	3.57,
	4.25,
	3.97,
	4.05,
	4.24,
	4.22,
	3.73,
	4.37,
	4.06,
	3.71,
	3.96,
	4.06,
	4.55,
	3.79,
	3.89,
	4.11,
	3.85,
	3.86,
	3.86,
	4.21,
	4.01,
	4.11,
	4.24,
	3.96,
	4.21,
	3.74,
	3.85,
	3.88,
	3.66,
	4.11,
	3.71,
	4.18,
	3.9,
	3.78,
	3.91,
	3.72,
	4.0,
	3.66,
	3.62,
	4.33,
	4.55,
	3.75,
	4.08,
	3.9,
	3.88,
	3.94,
	4.33,
}

// DWD station 3987 Potsdam: annual maximum of the daily maximum air
// temperature (°C), 1893-2025
@(private = "file")
_TR_TXMAX := [?]f64 {
	33.0,
	35.8,
	34.9,
	31.6,
	32.5,
	33.1,
	30.9,
	34.2,
	31.7,
	31.0,
	32.4,
	35.9,
	34.8,
	32.9,
	31.7,
	34.7,
	32.0,
	32.0,
	35.7,
	32.2,
	30.6,
	31.7,
	35.0,
	29.5,
	34.9,
	33.1,
	34.1,
	32.5,
	35.6,
	36.8,
	35.3,
	32.4,
	34.6,
	32.0,
	32.3,
	35.1,
	34.7,
	33.7,
	32.4,
	37.2,
	33.7,
	33.2,
	34.5,
	34.7,
	35.0,
	33.9,
	31.6,
	30.2,
	32.4,
	32.8,
	37.4,
	34.1,
	33.0,
	36.0,
	35.5,
	33.8,
	34.9,
	32.7,
	33.4,
	34.6,
	32.5,
	34.1,
	30.5,
	30.9,
	34.8,
	32.2,
	38.4,
	33.3,
	34.0,
	30.3,
	35.9,
	35.2,
	29.9,
	32.9,
	32.4,
	33.1,
	34.4,
	31.9,
	34.4,
	33.2,
	32.9,
	35.5,
	34.2,
	36.3,
	31.9,
	32.6,
	33.0,
	32.2,
	31.8,
	34.1,
	36.5,
	35.3,
	32.7,
	36.2,
	32.8,
	30.7,
	35.3,
	33.2,
	35.4,
	38.6,
	30.8,
	37.5,
	33.6,
	33.4,
	33.7,
	35.9,
	35.2,
	36.6,
	35.4,
	34.2,
	35.5,
	31.5,
	33.2,
	36.1,
	37.2,
	34.6,
	33.4,
	38.2,
	33.3,
	36.2,
	35.1,
	34.7,
	37.6,
	35.4,
	32.3,
	37.8,
	38.4,
	36.4,
	36.0,
	38.9,
	35.7,
	35.2,
	38.8,
}

// the same station: annual maximum daily precipitation (mm), 1893-2025
@(private = "file")
_TR_PMAX := [?]f64 {
	34.2,
	39.2,
	32.2,
	32.7,
	21.3,
	29.1,
	45.7,
	19.0,
	52.5,
	44.1,
	37.1,
	48.9,
	32.8,
	28.6,
	37.9,
	32.0,
	36.8,
	35.5,
	16.7,
	18.8,
	18.0,
	25.1,
	32.7,
	29.4,
	22.4,
	24.8,
	35.5,
	51.1,
	24.6,
	44.8,
	15.7,
	40.1,
	22.4,
	43.6,
	83.1,
	19.4,
	22.1,
	48.4,
	56.5,
	21.9,
	44.0,
	31.7,
	33.6,
	32.7,
	58.8,
	24.4,
	27.9,
	69.2,
	35.9,
	20.8,
	23.3,
	19.5,
	37.7,
	51.9,
	43.2,
	68.0,
	48.2,
	27.3,
	28.5,
	25.0,
	45.4,
	54.2,
	29.1,
	28.8,
	34.5,
	41.7,
	39.4,
	37.3,
	28.1,
	34.4,
	21.8,
	41.6,
	23.4,
	24.3,
	23.4,
	37.8,
	78.6,
	22.2,
	26.4,
	36.6,
	22.3,
	34.2,
	55.7,
	15.4,
	36.4,
	104.8,
	22.7,
	61.3,
	41.9,
	21.3,
	31.5,
	18.9,
	21.2,
	39.6,
	26.4,
	19.1,
	24.6,
	40.8,
	68.0,
	28.3,
	46.0,
	45.1,
	30.5,
	19.0,
	30.2,
	32.3,
	19.8,
	30.4,
	29.0,
	84.1,
	21.0,
	26.9,
	37.3,
	50.1,
	36.7,
	20.0,
	20.4,
	39.1,
	57.3,
	45.5,
	37.5,
	49.4,
	46.3,
	23.3,
	73.5,
	32.4,
	79.7,
	22.3,
	50.5,
	33.0,
	39.0,
	37.6,
	25.1,
}
