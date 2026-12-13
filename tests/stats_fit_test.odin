package tests

import pl "../wotan/plot"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Maximum likelihood fits and probability plots in wotan/stats.
//
// - 29 fits of 18 distributions on published data (Lieblein and Zelen's
//   ball bearings, Coles' Port Pirie sea levels and daily rainfall over
//   30 mm, Bliss and Fisher's red mites, von Bortkiewicz's horse kicks) and
//   on fixed samples (beta, GEV with shape 0.25, GPD with shape -0.39,
//   geometric, Cauchy): estimates and log-likelihoods against the maximum
//   of the log-likelihood found by Newton's method at 40 digits (mpmath),
//   relative error 1e-11 (1e-12 for the log-likelihood); standard errors
//   against the 40-digit inverse observed information (1e-7).
// - The published estimates: Coles (2001) Port Pirie GEV and rainfall GPD
//   with standard errors, Bliss and Fisher's k = 1.025.
// - ok = false for invalid data; GEV on 3 points does not converge; data
//   near 5e8 fit as well as the same data near 0.
// - prob_plot against scipy.stats.probplot (normal; a fitted Weibull) and
//   R's ppoints (n = 8), 1e-13; qq_png writes plots/stats_qq_gev.png.
@(private = "file")
_Ft_Row :: struct {
	dist:  string,
	x:     []f64,
	extra: f64, // the GPD threshold, the binomial trials
	est:   [3]f64, // by field of the distribution; NaN = not compared
	se:    [3]f64,
	used:  [3]bool,
	ll:    f64,
}

@(private = "file")
NAN :: 0h7FF8_0000_0000_0000

@(private = "file")
_Ft_Got :: struct {
	est, se:   [3]f64,
	ll:        f64,
	converged: bool,
	ok:        bool,
}

@(private = "file")
_ft_got :: proc(r: st.Fit_Result($D), ok: bool, est: [3]f64) -> _Ft_Got {
	return {est, r.se, r.log_likelihood, r.converged, ok}
}

@(private = "file")
_ft_run :: proc(dist: string, x: []f64, extra: f64) -> _Ft_Got {
	switch dist {
	case "normal":
		r, ok := st.fit(x, st.Normal)
		return _ft_got(r, ok, {r.dist.mu, r.dist.sigma, 0})
	case "log_normal":
		r, ok := st.fit(x, st.Log_Normal)
		return _ft_got(r, ok, {r.dist.mu, r.dist.sigma, 0})
	case "exponential":
		r, ok := st.fit(x, st.Exponential)
		return _ft_got(r, ok, {r.dist.rate, 0, 0})
	case "gamma":
		r, ok := st.fit(x, st.Gamma)
		return _ft_got(r, ok, {r.dist.shape, r.dist.scale, 0})
	case "weibull":
		r, ok := st.fit(x, st.Weibull)
		return _ft_got(r, ok, {r.dist.shape, r.dist.scale, 0})
	case "gumbel":
		r, ok := st.fit(x, st.Gumbel)
		return _ft_got(r, ok, {r.dist.loc, r.dist.scale, 0})
	case "logistic":
		r, ok := st.fit(x, st.Logistic)
		return _ft_got(r, ok, {r.dist.loc, r.dist.scale, 0})
	case "cauchy":
		r, ok := st.fit(x, st.Cauchy)
		return _ft_got(r, ok, {r.dist.loc, r.dist.scale, 0})
	case "laplace":
		r, ok := st.fit(x, st.Laplace)
		return _ft_got(r, ok, {r.dist.loc, r.dist.scale, 0})
	case "pareto":
		r, ok := st.fit(x, st.Pareto)
		return _ft_got(r, ok, {r.dist.shape, r.dist.scale, 0})
	case "uniform":
		r, ok := st.fit(x, st.Uniform)
		return _ft_got(r, ok, {r.dist.low, r.dist.high, 0})
	case "gen_extreme":
		r, ok := st.fit(x, st.Gen_Extreme)
		return _ft_got(r, ok, {r.dist.shape, r.dist.loc, r.dist.scale})
	case "gen_pareto":
		r, ok := st.fit_gen_pareto(x, extra)
		return _ft_got(r, ok, {r.dist.shape, r.dist.loc, r.dist.scale})
	case "beta":
		r, ok := st.fit(x, st.Beta)
		return _ft_got(r, ok, {r.dist.a, r.dist.b, 0})
	case "negative_binomial":
		r, ok := st.fit(x, st.Negative_Binomial)
		return _ft_got(r, ok, {r.dist.n, r.dist.p, 0})
	case "poisson":
		r, ok := st.fit(x, st.Poisson)
		return _ft_got(r, ok, {r.dist.lambda, 0, 0})
	case "geometric":
		r, ok := st.fit(x, st.Geometric)
		return _ft_got(r, ok, {r.dist.p, 0, 0})
	case "binomial":
		r, ok := st.fit_binomial(x, int(extra))
		return _ft_got(r, ok, {f64(r.dist.n), r.dist.p, 0})
	}
	return {}
}

@(private = "file")
_ft_rel :: proc(got, want: f64) -> f64 {
	if got == want {return 0}
	if math.is_nan(got) && math.is_nan(want) {return 0}
	if math.is_nan(got) || math.is_nan(want) {return math.inf_f64(1)}
	return abs(got - want) / abs(want)
}

stats_fit_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Distribution fitting and probability plots ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// 1. fits against the 40-digit maximum
	{
		e_est, e_se, e_ll := 0.0, 0.0, 0.0
		all_ok := true
		for r in FT_REF {
			g := _ft_run(r.dist, r.x, r.extra)
			all_ok &&= g.ok && g.converged
			for i in 0 ..< 3 {
				if !r.used[i] {continue}
				e_est = max(e_est, _ft_rel(g.est[i], r.est[i]))
				e_se = max(e_se, _ft_rel(g.se[i], r.se[i]))
			}
			e_ll = max(e_ll, abs(g.ll - r.ll) / max(1, abs(r.ll)))
		}
		expect(&passed, &total, all_ok, fmt.tprintf("%d fits succeed and converge", len(FT_REF)))
		expect(
			&passed,
			&total,
			e_est <= 1e-11 && e_ll <= 1e-12,
			fmt.tprintf(
				"estimates (%.1e) and log-likelihoods (%.1e) at the 40-digit maximum",
				e_est,
				e_ll,
			),
		)
		expect(&passed, &total, e_se <= 1e-7, fmt.tprintf("standard errors (%.1e)", e_se))
	}

	// 2. published estimates
	{
		near :: proc(v, want, half_unit: f64) -> bool {return abs(v - want) <= half_unit}
		g, ok1 := st.fit(FT_PORT_PIRIE[:], st.Gen_Extreme)
		coles_gev :=
			ok1 &&
			near(g.dist.loc, 3.87, 0.005) &&
			near(g.dist.scale, 0.198, 0.0005) &&
			near(g.dist.shape, -0.050, 0.0005) &&
			near(g.se[1], 0.028, 0.0005) &&
			near(g.se[2], 0.020, 0.0005) &&
			near(g.se[0], 0.098, 0.0005) &&
			near(g.log_likelihood, 4.34, 0.005)
		expect(&passed, &total, coles_gev, "Port Pirie GEV as Coles (2001): 3.87, 0.198, -0.050")
		p, ok2 := st.fit_gen_pareto(FT_RAIN[:], 30)
		coles_gpd :=
			ok2 &&
			near(p.dist.scale, 7.44, 0.005) &&
			near(p.dist.shape, 0.184, 0.0006) &&
			near(p.se[2], 0.958, 0.001) &&
			near(p.se[0], 0.101, 0.0005) &&
			near(-p.log_likelihood, 485.1, 0.05)
		expect(&passed, &total, coles_gpd, "rainfall over 30 mm GPD as Coles (2001): 7.44, 0.184")
		nb, ok3 := st.fit(FT_MITES[:], st.Negative_Binomial)
		expect(
			&passed,
			&total,
			ok3 && near(nb.dist.n, 1.025, 0.0005),
			"red mites: k = 1.025 (Bliss and Fisher)",
		)
		wb, ok4 := st.fit(FT_BEARINGS[:], st.Weibull)
		expect(
			&passed,
			&total,
			ok4 && near(wb.dist.shape, 2.102, 0.0005) && near(wb.dist.scale, 81.88, 0.005),
			"ball bearings Weibull: shape 2.102, scale 81.88",
		)
	}

	// 3. invalid data, convergence, offsets
	{
		kicks := FT_KICKS
		_, b1 := st.fit(kicks[:], st.Negative_Binomial)
		_, b2 := st.fit([]f64{1, 2, -1}, st.Gamma)
		_, b3 := st.fit([]f64{3, 3, 3}, st.Weibull)
		_, b4 := st.fit([]f64{1, math.nan_f64()}, st.Normal)
		_, b5 := st.fit([]f64{0.2, 1}, st.Beta)
		_, b6 := st.fit([]f64{1.5, 2}, st.Poisson)
		_, b7 := st.fit_gen_pareto([]f64{1, 2, 3}, 2)
		_, b8 := st.fit_binomial([]f64{1, 9}, 8)
		_, b9 := st.fit([]f64{0, 1}, st.Geometric)
		_, b10 := st.fit([]f64{1}, st.Normal)
		expect(
			&passed,
			&total,
			!(b1 || b2 || b3 || b4 || b5 || b6 || b7 || b8 || b9 || b10),
			"ok = false for invalid data (incl. a negative binomial with variance <= mean)",
		)
		r3, ok3 := st.fit([]f64{1, 2, 3}, st.Gen_Extreme)
		expect(
			&passed,
			&total,
			ok3 && !r3.converged,
			"GEV on 3 points: no maximum, converged = false",
		)

		base := [?]f64{0, 1, 3, 2, 7, 4.5, 1.25}
		shifted: [len(base)]f64
		for v, i in base {shifted[i] = v + 5e8}
		a, oka := st.fit(base[:], st.Gumbel)
		b, okb := st.fit(shifted[:], st.Gumbel)
		expect(
			&passed,
			&total,
			oka &&
			okb &&
			b.converged &&
			_ft_rel(b.dist.loc - 5e8, a.dist.loc) < 1e-7 &&
			_ft_rel(b.dist.scale, a.dist.scale) < 1e-7 &&
			_ft_rel(b.se[1], a.se[1]) < 1e-6,
			"data near 5e8 fit as the same data near 0",
		)
		w, okw := st.fit(FT_BEARINGS[:], st.Weibull)
		n := f64(len(FT_BEARINGS))
		expect(
			&passed,
			&total,
			okw &&
			w.n == len(FT_BEARINGS) &&
			w.k == 2 &&
			_ft_rel(w.aic, -2 * w.log_likelihood + 4) < 1e-15 &&
			_ft_rel(w.bic, -2 * w.log_likelihood + 2 * math.ln(n)) < 1e-15 &&
			math.is_nan(w.se[2]) &&
			_ft_rel(w.cov[0][0], w.se[0] * w.se[0]) < 1e-15,
			"n, k, AIC, BIC and covariance",
		)
	}

	// 4. probability plots
	{
		a, ok1 := st.prob_plot(FT_PORT_PIRIE[:], st.Normal{0, 1})
		defer st.prob_plot_destroy(&a)
		pa :=
			ok1 &&
			_ft_rel(a.slope, 0.24103427444102105) < 1e-13 &&
			_ft_rel(a.intercept, 3.9806153846153847) < 1e-13 &&
			_ft_rel(a.r, 0.9810162173170072) < 1e-13 &&
			_ft_rel(a.theoretical[0], -2.304148802718514) < 1e-13 &&
			a.theoretical[32] == 0 &&
			a.ordered[0] == 3.57 &&
			a.ordered[64] == 4.69
		expect(&passed, &total, pa, "prob_plot of Port Pirie against the normal as scipy")

		w, _ := st.fit(FT_BEARINGS[:], st.Weibull)
		b, ok2 := st.prob_plot(FT_BEARINGS[:], w.dist)
		defer st.prob_plot_destroy(&b)
		pb :=
			ok2 &&
			_ft_rel(b.slope, 1.0557439916834725) < 1e-12 &&
			_ft_rel(b.intercept, -3.825511642248628) < 1e-12 &&
			_ft_rel(b.r, 0.9815386504818243) < 1e-13 &&
			_ft_rel(b.theoretical[0], 15.475301973687928) < 1e-13 &&
			_ft_rel(b.theoretical[22], 148.93561188923255) < 1e-13
		expect(&passed, &total, pb, "prob_plot against a fitted Weibull as scipy")

		c, ok3 := st.prob_plot(FT_BEARINGS[:8], st.Normal{0, 1}, .R_Ppoints)
		defer st.prob_plot_destroy(&c)
		pc :=
			ok3 &&
			_ft_rel(c.slope, 11.785134436681597) < 1e-13 &&
			_ft_rel(c.intercept, 38.67) < 1e-13 &&
			_ft_rel(c.r, 0.9686496884239879) < 1e-13 &&
			_ft_rel(c.theoretical[0], -1.4342001596863792) < 1e-13 &&
			_ft_rel(c.theoretical[7], 1.4342001596863792) < 1e-13
		expect(&passed, &total, pc, "R's ppoints (n = 8)")

		_, bad := st.prob_plot([]f64{1}, st.Normal{0, 1})
		expect(&passed, &total, !bad, "prob_plot: ok = false for one value")

		g, _ := st.fit(FT_PORT_PIRIE[:], st.Gen_Extreme)
		d, _ := st.prob_plot(FT_PORT_PIRIE[:], g.dist)
		defer st.prob_plot_destroy(&d)
		cfg := pl.PlotConfig {
			width      = 640,
			height     = 480,
			title      = "Port Pirie annual maxima against the fitted GEV",
			show_grid  = true,
			line_style = .Dashed,
		}
		expect(
			&passed,
			&total,
			pl.qq_png(
				d.theoretical,
				d.ordered,
				d.slope,
				d.intercept,
				"plots/stats_qq_gev.png",
				cfg,
			),
			"qq_png writes plots/stats_qq_gev.png",
		)
	}

	fmt.printf("Distribution fitting: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
FT_BEARINGS := [?]f64 {
	17.88,
	28.92,
	33.0,
	41.52,
	42.12,
	45.6,
	48.48,
	51.84,
	51.96,
	54.12,
	55.56,
	67.8,
	68.64,
	68.64,
	68.88,
	84.12,
	93.12,
	98.64,
	105.12,
	105.84,
	127.92,
	128.04,
	173.4,
}

@(private = "file")
FT_PORT_PIRIE := [?]f64 {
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

@(private = "file")
FT_RAIN := [?]f64 {
	31.8,
	32.5,
	31.8,
	44.5,
	30.5,
	43.2,
	35.6,
	38.1,
	32.0,
	31.8,
	33.0,
	39.1,
	30.5,
	31.8,
	32.3,
	33.0,
	30.5,
	32.5,
	48.5,
	35.3,
	40.6,
	30.5,
	34.3,
	32.8,
	30.5,
	45.7,
	31.8,
	33.5,
	33.5,
	31.8,
	34.8,
	35.3,
	37.8,
	76.7,
	32.3,
	34.0,
	33.8,
	36.6,
	30.5,
	45.7,
	86.6,
	35.6,
	47.8,
	47.5,
	34.3,
	48.5,
	30.7,
	43.4,
	59.4,
	35.1,
	53.3,
	33.5,
	30.5,
	30.2,
	40.9,
	42.7,
	83.3,
	54.9,
	59.2,
	31.8,
	37.3,
	32.5,
	34.0,
	67.3,
	31.2,
	30.2,
	36.1,
	36.8,
	38.4,
	31.0,
	33.3,
	47.0,
	32.0,
	33.0,
	38.1,
	30.5,
	72.4,
	34.3,
	37.1,
	33.0,
	40.9,
	39.9,
	47.0,
	36.3,
	30.5,
	30.5,
	55.9,
	31.8,
	51.3,
	85.3,
	41.9,
	30.5,
	33.0,
	35.6,
	55.9,
	44.2,
	38.1,
	34.3,
	31.8,
	32.0,
	31.8,
	35.6,
	45.2,
	30.5,
	39.4,
	30.2,
	44.5,
	31.8,
	33.8,
	51.6,
	35.3,
	59.4,
	33.5,
	35.3,
	30.5,
	36.8,
	47.8,
	42.9,
	37.6,
	55.4,
	35.3,
	42.4,
	33.0,
	33.0,
	40.1,
	34.8,
	38.1,
	39.4,
	34.0,
	35.6,
	34.3,
	33.5,
	31.0,
	36.6,
	36.3,
	38.4,
	38.1,
	47.0,
	31.0,
	30.5,
	31.2,
	35.6,
	48.8,
	41.9,
	31.7,
	31.2,
	51.3,
	33.5,
	37.6,
	39.4,
	39.4,
	45.7,
}

@(private = "file")
FT_MITES := [?]f64 {
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	3.0,
	3.0,
	3.0,
	3.0,
	3.0,
	3.0,
	3.0,
	3.0,
	3.0,
	3.0,
	4.0,
	4.0,
	4.0,
	4.0,
	4.0,
	4.0,
	4.0,
	4.0,
	4.0,
	5.0,
	5.0,
	5.0,
	6.0,
	6.0,
	7.0,
}

@(private = "file")
FT_KICKS := [?]f64 {
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	0.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	1.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	2.0,
	3.0,
	3.0,
	3.0,
	4.0,
}

@(private = "file")
FT_BETAS := [?]f64 {
	0.955928,
	0.963298,
	0.914589,
	0.999493,
	0.547507,
	0.959299,
	0.513468,
	0.836787,
	0.665426,
	0.383494,
	0.583402,
	0.880588,
	0.772863,
	0.890256,
	0.90242,
	0.999778,
	0.998639,
	0.980881,
	0.799419,
	0.746907,
	0.965312,
	0.886058,
	0.671038,
	0.926254,
	0.476855,
	0.415391,
	0.474325,
	0.976452,
	0.97905,
	0.919277,
	0.80278,
	0.86623,
	0.967338,
	0.972539,
	0.420952,
	0.870418,
	0.906105,
	0.970752,
	0.903625,
	0.789311,
	0.753659,
	0.871317,
	0.781585,
	0.936684,
	0.830266,
	0.538535,
	0.589488,
	0.949916,
	0.87186,
	0.806667,
	0.942959,
	0.816987,
	0.968424,
	0.98255,
	0.797329,
	0.837775,
	0.544951,
	0.98917,
	0.975248,
	0.812769,
}

@(private = "file")
FT_GEV_POS := [?]f64 {
	12.558329,
	34.165817,
	12.314348,
	11.043494,
	12.71183,
	16.364186,
	10.286495,
	12.484948,
	11.652444,
	11.561116,
	10.582373,
	10.063222,
	7.482665,
	14.056036,
	10.90782,
	11.740419,
	9.500023,
	10.969264,
	7.967231,
	10.676827,
	10.926965,
	9.603104,
	9.493226,
	11.65724,
	8.522733,
	8.688377,
	9.040681,
	9.867774,
	22.173405,
	14.875478,
	10.391152,
	12.307116,
	10.227718,
	13.395997,
	12.407701,
	7.582313,
	11.464067,
	9.427569,
	17.574436,
	11.671861,
	16.513364,
	14.042807,
	10.258529,
	16.230341,
	26.024415,
	9.272838,
	10.342239,
	8.401434,
	10.769368,
	10.479518,
	10.67586,
	8.750172,
	10.843093,
	10.040707,
	10.330537,
	13.260048,
	10.797249,
	7.791556,
	10.188646,
	16.185484,
	9.615891,
	8.864453,
	7.515287,
	11.253086,
	9.2007,
	9.798859,
	13.462628,
	16.012988,
	9.292917,
	9.070286,
	9.583447,
	20.456372,
	7.559814,
	12.901907,
	19.141437,
	9.882883,
	9.024076,
	14.812137,
	8.879911,
	12.698211,
}

@(private = "file")
FT_GPD_NEG := [?]f64 {
	6.750792,
	1.281179,
	0.284636,
	2.024412,
	3.43454,
	1.875074,
	1.285835,
	1.542406,
	3.161404,
	0.809216,
	1.987761,
	0.403641,
	3.381613,
	3.065712,
	0.554706,
	0.785144,
	1.064048,
	1.111637,
	1.070216,
	3.743174,
	0.104997,
	0.647634,
	2.80221,
	0.557566,
	4.557458,
	3.88914,
	3.973897,
	2.685242,
	0.134093,
	6.746932,
	0.401112,
	0.104825,
	2.003604,
	5.549513,
	1.164187,
	3.758046,
	1.797208,
	0.26582,
	2.698595,
	6.806805,
	3.060134,
	2.896092,
	2.418204,
	0.309902,
	1.481788,
	0.692602,
	2.36708,
	2.004865,
	0.155922,
	1.678204,
	3.470713,
	1.220848,
	2.627112,
	1.208065,
	0.225635,
	0.387145,
	0.0536,
	0.117669,
	3.039896,
	0.645332,
	4.710438,
	3.678197,
	3.397858,
	2.891625,
	5.767968,
	2.148004,
	0.919697,
	3.139898,
	0.416614,
	1.022733,
	0.047078,
	6.65426,
	0.997706,
	4.621588,
	5.165251,
	1.930912,
	3.511673,
	1.068398,
	1.478166,
	5.355017,
	6.606983,
	0.269899,
	4.115832,
	3.939424,
	1.555179,
	0.077434,
	1.70479,
	2.782422,
	0.462814,
	2.258612,
	5.378097,
	0.464268,
	2.998511,
	1.396998,
	3.682129,
	2.532931,
	1.475597,
	1.884766,
	0.206832,
	3.508708,
	1.128592,
	6.873578,
	4.937617,
	0.399926,
	6.975176,
	1.297127,
	3.178974,
	5.573357,
	0.685553,
	0.889167,
	5.242973,
	2.258029,
	1.403446,
	1.926337,
	2.972534,
	0.946393,
	0.012023,
	0.905005,
	5.100284,
	1.249155,
}

@(private = "file")
FT_GEO := [?]f64 {
	2.0,
	9.0,
	1.0,
	6.0,
	5.0,
	1.0,
	13.0,
	13.0,
	1.0,
	1.0,
	3.0,
	8.0,
	2.0,
	6.0,
	1.0,
	11.0,
	4.0,
	3.0,
	3.0,
	10.0,
	3.0,
	4.0,
	7.0,
	1.0,
	3.0,
	1.0,
	5.0,
	5.0,
	2.0,
	4.0,
	3.0,
	14.0,
	5.0,
	2.0,
	3.0,
	6.0,
	2.0,
	2.0,
	8.0,
	9.0,
	4.0,
	2.0,
	2.0,
	4.0,
	3.0,
	14.0,
	2.0,
	11.0,
	10.0,
	5.0,
	7.0,
	8.0,
	1.0,
	1.0,
	5.0,
	1.0,
	1.0,
	6.0,
	1.0,
	1.0,
	4.0,
	10.0,
	1.0,
	7.0,
	8.0,
	2.0,
	7.0,
	2.0,
	3.0,
	4.0,
	12.0,
	2.0,
	12.0,
	1.0,
	1.0,
	3.0,
	2.0,
	5.0,
	30.0,
	3.0,
	3.0,
	13.0,
	2.0,
	5.0,
	2.0,
	1.0,
	4.0,
	16.0,
	1.0,
	6.0,
	2.0,
	4.0,
	3.0,
	3.0,
	6.0,
	3.0,
	1.0,
	5.0,
	4.0,
	6.0,
}

@(private = "file")
FT_CAUCHY := [?]f64 {
	7.053965,
	-12.446041,
	12.894529,
	-320.539785,
	8.323201,
	5.16575,
	4.16591,
	7.62997,
	5.982803,
	8.054639,
	6.030304,
	5.979471,
	4.9121,
	6.312842,
	5.876161,
	4.319581,
	7.193985,
	4.857947,
	8.40793,
	6.209832,
	13.212775,
	10.643707,
	19.912394,
	4.082435,
	7.001686,
	28.236962,
	8.703206,
	2.342071,
	5.134786,
	3.062275,
	5.3543,
	8.771048,
	8.885689,
	1.403509,
	5.9577,
	4.973437,
	3.799549,
	5.944116,
	6.491153,
	1.350259,
	8.222135,
	4.503131,
	6.591086,
	3.493877,
	6.482238,
	-4.698896,
	11.342662,
	5.453742,
	9.726534,
	1.4065,
	3.643617,
	6.877268,
	-0.695673,
	8.01059,
	4.333873,
	3.672446,
	2.292714,
	-18.692574,
	7.86671,
	11.999081,
	5.21109,
	6.55397,
	8.034304,
	2.193146,
	5.001495,
	4.582444,
	2.799562,
	2.232237,
	6.379884,
	5.824135,
	7.977253,
	10.384852,
	-0.625462,
	37.141024,
	8.382274,
	5.725269,
	-12.987017,
	7.549772,
	3.049612,
	10.040382,
	6.353823,
	4.513579,
	-24.306048,
	5.64664,
	6.660354,
	11.089195,
	-5.356962,
	5.829991,
	0.001634,
	9.130314,
	1.596063,
	5.132017,
	6.393225,
	1.179726,
	8.224442,
	2.081518,
	4.342598,
	-32.75893,
	3.278481,
	6.091858,
}

@(private = "file")
FT_REF := [?]_Ft_Row {
	{
		"normal",
		FT_BEARINGS[:],
		0.0,
		{72.22434782608696, 36.664669384796156, NAN},
		{7.6451120533671375, 5.405910575866914, NAN},
		{true, true, false},
		-115.4772991629973,
	},
	{
		"log_normal",
		FT_BEARINGS[:],
		0.0,
		{4.1504544938938315, 0.5216493340456833, NAN},
		{0.10877140523179891, 0.07691299823859493, NAN},
		{true, true, false},
		-113.12856673717698,
	},
	{
		"exponential",
		FT_BEARINGS[:],
		0.0,
		{0.013845746345926942, NAN, NAN},
		{0.0028870376865038406, NAN, NAN},
		{true, false, false},
		-121.43487598084536,
	},
	{
		"gamma",
		FT_BEARINGS[:],
		0.0,
		{4.02541461792949, 17.942089121551465, NAN},
		{1.1412553826685647, 5.417806266550118, NAN},
		{true, true, false},
		-113.02928137216904,
	},
	{
		"weibull",
		FT_BEARINGS[:],
		0.0,
		{2.102058875194621, 81.87833405163154, NAN},
		{0.32868701296671243, 8.600445730496622, NAN},
		{true, true, false},
		-113.69129093232014,
	},
	{
		"gumbel",
		FT_BEARINGS[:],
		0.0,
		{55.66189400769882, 27.773579849372265, NAN},
		{6.087038371261688, 4.643995777375447, NAN},
		{true, true, false},
		-113.16974425006921,
	},
	{
		"logistic",
		FT_BEARINGS[:],
		0.0,
		{68.32180494887666, 20.474683148095863, NAN},
		{7.457468429495577, 3.559597259784835, NAN},
		{true, true, false},
		-115.35662168878916,
	},
	{
		"cauchy",
		FT_BEARINGS[:],
		0.0,
		{59.040745513077475, 19.158586379238173, NAN},
		{6.458652160069206, 5.403332337501564, NAN},
		{true, true, false},
		-118.15168583357213,
	},
	{
		"laplace",
		FT_BEARINGS[:],
		0.0,
		{67.8, 28.32, NAN},
		{5.905128206096357, 5.905128206096357, NAN},
		{true, true, false},
		-115.84445533586567,
	},
	{
		"pareto",
		FT_BEARINGS[:],
		0.0,
		{0.7894082106010141, 17.88, NAN},
		{0.16460299048531432, NAN, NAN},
		{true, true, false},
		-123.89930279862637,
	},
	{
		"uniform",
		FT_BEARINGS[:],
		0.0,
		{17.88, 173.4, NAN},
		{NAN, NAN, NAN},
		{true, true, false},
		-116.07580983637897,
	},
	{
		"gen_extreme",
		FT_BEARINGS[:],
		0.0,
		{0.06460870538585099, 54.71228565092539, 27.072628733614554},
		{0.18070284484340632, 6.4874206618134895, 4.886548272515208},
		{true, true, true},
		-113.10203903608866,
	},
	{
		"gen_extreme",
		FT_PORT_PIRIE[:],
		0.0,
		{-0.0501095315197329, 3.874749855058516, 0.19804395712221307},
		{0.09825553243497422, 0.027932180711480695, 0.02024923888651124},
		{true, true, true},
		4.339058473679418,
	},
	{
		"gumbel",
		FT_PORT_PIRIE[:],
		0.0,
		{3.8694435435400583, 0.19488944635346991, NAN},
		{0.025493856461985216, 0.01885484436260368, NAN},
		{true, true, false},
		4.2176818962617775,
	},
	{
		"weibull",
		FT_PORT_PIRIE[:],
		0.0,
		{15.492211833652476, 4.098353199278012, NAN},
		{1.3362453800386371, 0.034901289285924925, NAN},
		{true, true, false},
		-7.678274844952147,
	},
	{
		"gamma",
		FT_PORT_PIRIE[:],
		0.0,
		{284.899170245547, 0.013972014664642927, NAN},
		{49.94541082521507, 0.0024515719527134178, NAN},
		{true, true, false},
		1.7461428705710778,
	},
	{
		"logistic",
		FT_PORT_PIRIE[:],
		0.0,
		{3.9631810067806335, 0.13453363468899396, NAN},
		{0.0291113622302638, 0.013883706036006138, NAN},
		{true, true, false},
		0.8461852881117072,
	},
	{
		"normal",
		FT_PORT_PIRIE[:],
		0.0,
		{3.9806153846153847, 0.2386557025899407, NAN},
		{0.029601596728944364, 0.020931489780986082, NAN},
		{true, true, false},
		0.8966624815924135,
	},
	{
		"gen_extreme",
		FT_GEV_POS[:],
		0.0,
		{0.2527112385584449, 10.008811923211633, 2.059808849899},
		{0.09116585758445882, 0.26010121849096696, 0.21199278102485458},
		{true, true, true},
		-195.6642324898961,
	},
	{
		"gen_pareto",
		FT_RAIN[:],
		30.0,
		{0.18449905270150424, NAN, 7.440269033246957},
		{0.10120403350291694, NAN, 0.9585324050599837},
		{true, false, true},
		-485.0937213138592,
	},
	{
		"gen_pareto",
		FT_GPD_NEG[:],
		0.0,
		{-0.3893540307714884, NAN, 3.3045232313546653},
		{0.10063961657350623, NAN, 0.43336351061227363},
		{true, false, true},
		-216.71258104199444,
	},
	{
		"beta",
		FT_BETAS[:],
		0.0,
		{3.3278714770388027, 0.7355511336429452, NAN},
		{0.6618374696331858, 0.11544401904909665, NAN},
		{true, true, false},
		44.204107189731765,
	},
	{
		"negative_binomial",
		FT_MITES[:],
		0.0,
		{1.0245923867921254, 0.47188859623173973, NAN},
		{0.2759072923844234, 0.07258594108132248, NAN},
		{true, true, false},
		-222.4371535984348,
	},
	{
		"poisson",
		FT_MITES[:],
		0.0,
		{1.1466666666666667, NAN, NAN},
		{0.08743251365736, NAN, NAN},
		{true, false, false},
		-242.80994082100494,
	},
	{
		"poisson",
		FT_KICKS[:],
		0.0,
		{0.61, NAN, NAN},
		{0.055226805085936304, NAN, NAN},
		{true, false, false},
		-206.10672147175407,
	},
	{
		"geometric",
		FT_GEO[:],
		0.0,
		{0.20408163265306123, NAN, NAN},
		{0.018206991248974923, NAN, NAN},
		{true, false, false},
		-247.94439478424036,
	},
	{
		"cauchy",
		FT_CAUCHY[:],
		0.0,
		{5.791610614173233, 1.9649559915625845, NAN},
		{0.28458856130691657, 0.2719387272253673, NAN},
		{true, true, false},
		-311.3290115148049,
	},
	{
		"logistic",
		FT_CAUCHY[:],
		0.0,
		{5.229317579573901, 5.90687123145949, NAN},
		{0.9018831791920588, 0.5508352267905272, NAN},
		{true, true, false},
		-399.4317214514157,
	},
	{
		"binomial",
		FT_MITES[:],
		8.0,
		{NAN, 0.14333333333333334, NAN},
		{NAN, 0.010115536272194078, NAN},
		{false, true, false},
		-258.18619943901894,
	},
}
