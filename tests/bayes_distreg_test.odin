package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"

// Distributional regression in bayes_glm (aux_x: predictors of σ, φ, a or
// k) on real data:
//
// - the log likelihood of 10 models at 2 points each against scipy's
//   densities with brms's parametrizations (R's cars: Gaussian, Gaussian
//   with right-censored rows, Student t, lognormal, gamma, Weibull and
//   negative binomial with log σ / log φ / log a / log k linear in speed;
//   betareg's GasolineYield: beta with log φ linear in temperature; MASS's
//   quine: zero-inflated and hurdle negative binomial with log φ on
//   ethnicity and learner status); gradients against Richardson-
//   extrapolated differences, also with a group-level and a smooth term;
// - the beta model at the maximum-likelihood estimates of stats.betareg
//   (yield ~ batch + temp | temp, Cribari-Neto and Zeileis 2010): the same
//   log likelihood and a zero gradient;
// - cars (dist ~ speed, sigma ~ speed) by NUTS against its exact
//   posterior (the mean coefficients integrated analytically, log σ̄ and
//   the slope of log σ by quadrature; Python);
// - predictions with the row's σ; prior draws of the slopes; ok = false
//   for invalid input.
bayes_distreg_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: distributional regression ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// 1. log likelihoods against scipy; gradients
	{
		worst, wg := 0.0, 0.0
		ok_all := true
		for &pt in _BDR_POINTS {
			m, ok := _bdr_model(pt.kind)
			if !ok {ok_all = false; continue}
			defer by.bayes_glm_model_destroy(&m)
			f := by.Bayes_Glm {
				model = m,
			}
			lm := by.bayes_glm_loo_model(&f)
			ll := 0.0
			for i in 0 ..< m.n {ll += lm.log_lik_i(pt.x[:m.dim], i, &f)}
			worst = max(worst, abs(ll - pt.ll) / abs(pt.ll))
		}
		for kind in _Bdr_Kind {
			m, ok := _bdr_model(kind)
			if !ok {ok_all = false; continue}
			wg = max(wg, _bdr_grad_check(&m))
			by.bayes_glm_model_destroy(&m)
		}
		// with a group-level intercept and a spline
		{
			groups := make([]int, 50)
			defer delete(groups)
			for &g, i in groups {g = i % 5}
			o := by.Bayes_Glm_Options {
				aux_x   = _BDR_CARS_SPEED[:],
				aux_p   = 1,
				groups  = groups,
				smooths = []by.Glm_Smooth{{kind = .Spline, x = _BDR_CARS_SPEED[:], k = 6}},
			}
			m, ok := by.bayes_glm_model(_BDR_CARS_SPEED[:], _BDR_CARS_DIST[:], 1, .Gamma, o)
			if ok {wg = max(wg, _bdr_grad_check(&m))} else {ok_all = false}
			by.bayes_glm_model_destroy(&m)
		}
		fmt.printfln(
			"  20 points of 10 models vs scipy: log likelihood %.1e; gradients vs differences %.1e",
			worst,
			wg,
		)
		expect(
			&passed,
			&total,
			ok_all && worst < 1e-12 && wg < 1e-6,
			"aux_x: log likelihoods and gradients",
		)
	}

	// 2. the beta model at stats.betareg's maximum-likelihood estimates
	{
		n := 32
		cols := make([][]f64, 10)
		defer {for c in cols {delete(c)}; delete(cols)}
		names := make([]string, 10)
		defer delete(names)
		for k in 0 ..< 10 {
			cols[k] = make([]f64, n)
			names[k] = "x"
		}
		for i in 0 ..< n {
			for k in 0 ..< 9 {cols[k][i] = 1 if _BDR_GY_BATCH[i] == k + 2 else 0}
			cols[9][i] = _BDR_GY_TEMP[i]
		}
		r, rok := st.betareg(
			_BDR_GY_YIELD[:],
			cols,
			names,
			[][]f64{_BDR_GY_TEMP[:]},
			[]string{"temp"},
		)
		defer st.betareg_destroy(&r)
		m, mok := _bdr_model(.Beta)
		defer by.bayes_glm_model_destroy(&m)
		f := by.Bayes_Glm {
			model = m,
		}
		lm := by.bayes_glm_loo_model(&f)
		// the internal parameters: the intercept and log φ at the centred predictors
		th := make([]f64, m.dim)
		defer delete(th)
		a := r.params[0]
		for j in 0 ..< 10 {
			th[1 + j] = r.params[1 + j]
			a += r.params[1 + j] * m.x_mean[j]
		}
		th[0] = a
		th[11] = r.params[11] + r.params[12] * m.aux_x_mean[0]
		th[12] = r.params[12]
		sum :: proc(lm: by.Loo_Model, f: ^by.Bayes_Glm, th: []f64) -> f64 {
			s := 0.0
			for i in 0 ..< f.model.n {s += lm.log_lik_i(th, i, f)}
			return s
		}
		ll := sum(lm, &f, th)
		// the gradient with flat priors: the log likelihood's, plus 1 from the
		// Jacobian of log φ̄; scaled by the sd of the parameter's column
		xb := make([]f64, 32 * 10)
		defer delete(xb)
		for i in 0 ..< 32 {for k in 0 ..< 10 {xb[i * 10 + k] = cols[k][i]}}
		flat := by.Bayes_Glm_Options {
			aux_x = _BDR_GY_TEMP[:],
			aux_p = 1,
			prior = {kind = .Flat},
			prior_intercept = {kind = .Flat},
			prior_aux = {kind = .Improper_Uniform},
			prior_aux_coef = {kind = .Flat},
		}
		mf, fok := by.bayes_glm_model(xb, _BDR_GY_YIELD[:], 10, .Beta, flat)
		defer by.bayes_glm_model_destroy(&mf)
		g := make([]f64, mf.dim)
		defer delete(g)
		by.bayes_glm_log_density(th, g, &mf)
		g[11] -= 1
		gmax := 0.0
		for j in 0 ..< mf.dim {
			sc := 1.0
			if j >= 1 && j <= 10 {sc = _bdr_sd(cols[j - 1])}
			if j == 12 {sc = _bdr_sd(_BDR_GY_TEMP[:])}
			gmax = max(gmax, abs(g[j]) * sc)
		}
		if !fok {gmax = math.INF_F64}
		fmt.printfln(
			"  GasolineYield beta, at betareg's estimates: log likelihood %.6f vs %.6f, largest gradient (per sd of the predictor) %.1e",
			ll,
			r.log_likelihood,
			gmax,
		)
		expect(
			&passed,
			&total,
			rok && mok && abs(ll - r.log_likelihood) < 1e-9 * abs(ll) && gmax < 1e-5,
			"beta with log φ on temperature: betareg's maximum likelihood",
		)
	}

	// 3. cars: NUTS against the exact posterior
	{
		o := by.Bayes_Glm_Options {
			aux_x = _BDR_CARS_SPEED[:],
			aux_p = 1,
		}
		fit, ok := by.bayes_glm(_BDR_CARS_SPEED[:], _BDR_CARS_DIST[:], 1, .Gaussian, o)
		defer by.bayes_glm_destroy(&fit)
		S := fit.sample.chains * fit.sample.draws
		v := make([]f64, S)
		defer delete(v)
		worst := 0.0
		wbar := fit.model.aux_x_mean[0]
		sp := [3]f64{5, 15, 25}
		for q in 0 ..< 7 {
			for s in 0 ..< S {
				d := fit.draws[s * fit.q:]
				switch q {
				case 0:
					v[s] = d[0]
				case 1:
					v[s] = d[fit.slope_index]
				case 2:
					v[s] = d[fit.sigma_index]
				case 3:
					v[s] = d[fit.aux_slope_index]
				case:
					v[s] =
						d[fit.sigma_index] * math.exp(d[fit.aux_slope_index] * (sp[q - 4] - wbar))
				}
			}
			worst = max(worst, _bdr_z(fit.sample, v, _BDR_CARS_EXACT[q][0], _BDR_CARS_EXACT[q][1]))
		}
		fmt.printfln(
			"  cars, σ ~ speed: intercept, slope, σ̄, γ and σ at 5, 15, 25 mph within %.2f Monte Carlo errors of the exact posterior",
			worst,
		)
		expect(
			&passed,
			&total,
			ok && worst < 4.5,
			"Gaussian with log σ on speed: the exact posterior",
		)
	}

	// 4. predictions use the row's auxiliary parameter
	{
		o := by.Bayes_Glm_Options {
			aux_x = _BDR_CARS_SPEED[:],
			aux_p = 1,
			sample = {chains = 2, draws = 500},
		}
		fit, ok := by.bayes_glm(_BDR_CARS_SPEED[:], _BDR_CARS_DIST[:], 1, .Lognormal, o)
		defer by.bayes_glm_destroy(&fit)
		S := fit.sample.chains * fit.sample.draws
		// the lognormal mean e^(η + σ(w)²/2) with σ at w = 25
		mean := by.bayes_glm_mean(fit, []f64{20}, aux_new = []f64{25})
		defer delete(mean)
		same := ok
		for s in 0 ..< S {
			d := fit.draws[s * fit.q:]
			sg :=
				d[fit.sigma_index] *
				math.exp(d[fit.aux_slope_index] * (25 - fit.model.aux_x_mean[0]))
			want := math.exp(d[0] + 20 * d[fit.slope_index] + 0.5 * sg * sg)
			if abs(mean[s] - want) > 1e-12 * want {same = false}
		}
		// the spread of new log distances at 5 and 25 mph follows σ(w)
		lo, lok := by.bayes_glm_predict(fit, []f64{5}, {aux_x = []f64{5}})
		hi, hok := by.bayes_glm_predict(fit, []f64{5}, {aux_x = []f64{25}})
		_, bad := by.bayes_glm_predict(fit, []f64{5}, {})
		rep := by.bayes_glm_replicate(fit)
		defer {delete(lo); delete(hi); delete(rep)}
		sd :: proc(v: []f64) -> f64 {
			m, s := 0.0, 0.0
			for x in v {m += math.ln(x)}
			m /= f64(len(v))
			for x in v {s += (math.ln(x) - m) * (math.ln(x) - m)}
			return math.sqrt(s / f64(len(v) - 1))
		}
		// expected: √(E σ(25)² + var η) / √(E σ(5)² + var η), η at 5 mph
		ratio := sd(hi) / sd(lo)
		e5, e25, me, ve := 0.0, 0.0, 0.0, 0.0
		for s in 0 ..< S {
			d := fit.draws[s * fit.q:]
			g, sb, wb := d[fit.aux_slope_index], d[fit.sigma_index], fit.model.aux_x_mean[0]
			e5 += math.pow(sb * math.exp(g * (5 - wb)), 2) / f64(S)
			e25 += math.pow(sb * math.exp(g * (25 - wb)), 2) / f64(S)
			eta := d[0] + 5 * d[fit.slope_index]
			me += eta / f64(S)
			ve += eta * eta / f64(S)
		}
		ve -= me * me
		want := math.sqrt((e25 + ve) / (e5 + ve))
		fmt.printfln(
			"  lognormal: predictive sd of log dist at 25 / at 5 mph %.2f (σ ratio %.2f)",
			ratio,
			want,
		)
		expect(
			&passed,
			&total,
			same && lok && hok && !bad && len(rep) == S * 50 && abs(ratio / want - 1) < 0.08,
			"bayes_glm_mean, bayes_glm_predict: the row's σ",
		)
	}

	// 5. prior draws of the slopes; invalid input
	{
		pr, ok := by.bayes_glm_prior(
			_BDR_CARS_SPEED[:],
			_BDR_CARS_DIST[:],
			1,
			.Gamma,
			{aux_x = _BDR_CARS_SPEED[:], aux_p = 1},
			20000,
		)
		defer by.bayes_glm_destroy(&pr)
		ss := 0.0
		for s in 0 ..< 20000 {g := pr.draws[s * pr.q + pr.aux_slope_index]; ss += g * g}
		sx := 0.0
		{
			m := 0.0
			for v in _BDR_CARS_SPEED {m += v}
			m /= 50
			for v in _BDR_CARS_SPEED {sx += (v - m) * (v - m)}
			sx = math.sqrt(sx / 49)
		}
		ratio := math.sqrt(ss / 20000) / (2.5 / sx)
		bad := 0
		try :: proc(bad: ^int, family: by.Glm_Family, o: by.Bayes_Glm_Options) {
			m, ok := by.bayes_glm_model(_BDR_CARS_SPEED[:], _BDR_CARS_DIST[:], 1, family, o)
			if ok {bad^ += 1; by.bayes_glm_model_destroy(&m)}
		}
		w := _BDR_CARS_SPEED[:]
		cst := make([]f64, 50)
		defer delete(cst)
		for &v in cst {v = 3}
		nan := slice.clone(w)
		defer delete(nan)
		nan[2] = math.nan_f64()
		try(&bad, .Poisson, {aux_x = w, aux_p = 1})
		try(&bad, .Exponential, {aux_x = w, aux_p = 1})
		try(&bad, .Gaussian, {aux_x = w[:49], aux_p = 1})
		try(&bad, .Gaussian, {aux_x = w, aux_p = 0})
		try(&bad, .Gaussian, {aux_p = 1})
		try(&bad, .Gaussian, {aux_x = cst, aux_p = 1})
		try(&bad, .Gaussian, {aux_x = nan, aux_p = 1})
		try(&bad, .Gaussian, {aux_x = w, aux_p = 1, prior_aux_coef = {kind = .Horseshoe}})
		_, pok := by.bayes_glm_prior(
			w,
			_BDR_CARS_DIST[:],
			1,
			.Gaussian,
			{aux_x = w, aux_p = 1, prior_aux_coef = {kind = .Flat}},
		)
		if pok {bad += 1}
		fmt.printfln("  prior draws: sd of the slope %.3f of 2.5 / sd(speed)", ratio)
		expect(&passed, &total, ok && abs(ratio - 1) < 0.02, "bayes_glm_prior: the slopes' prior")
		expect(&passed, &total, bad == 0, "ok = false for invalid input")
	}

	fmt.printf("Distributional regression: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
_Bdr_Kind :: enum {
	Gauss,
	Censored,
	Student,
	Lognormal,
	Gamma,
	Weibull,
	Negbin,
	Beta,
	Zinb,
	Hurdle,
}

@(private = "file")
_Bdr_Point :: struct {
	kind: _Bdr_Kind,
	x:    [13]f64,
	ll:   f64,
}

// the models of the scipy points
@(private = "file")
_bdr_model :: proc(kind: _Bdr_Kind) -> (by.Bayes_Glm_Model, bool) {
	ta := context.temp_allocator
	switch kind {
	case .Gauss, .Censored, .Student, .Lognormal, .Gamma, .Weibull, .Negbin:
		fam := [_Bdr_Kind]by.Glm_Family {
			.Gauss     = .Gaussian,
			.Censored  = .Gaussian,
			.Student   = .Student_T,
			.Lognormal = .Lognormal,
			.Gamma     = .Gamma,
			.Weibull   = .Weibull,
			.Negbin    = .Negative_Binomial,
			.Beta      = .Beta,
			.Zinb      = .Zero_Inflated_Negative_Binomial,
			.Hurdle    = .Hurdle_Negative_Binomial,
		}
		o := by.Bayes_Glm_Options {
			aux_x = _BDR_CARS_SPEED[:],
			aux_p = 1,
		}
		if kind == .Censored {
			c := make([]by.Censoring, 50, ta)
			for i in 0 ..< 50 {if i % 5 == 0 {c[i] = .Right}}
			o.censoring = c
		}
		return by.bayes_glm_model(_BDR_CARS_SPEED[:], _BDR_CARS_DIST[:], 1, fam[kind], o)
	case .Beta:
		x := make([]f64, 32 * 10, ta)
		for i in 0 ..< 32 {
			for k in 0 ..< 9 {x[i * 10 + k] = 1 if _BDR_GY_BATCH[i] == k + 2 else 0}
			x[i * 10 + 9] = _BDR_GY_TEMP[i]
		}
		return by.bayes_glm_model(
			x,
			_BDR_GY_YIELD[:],
			10,
			.Beta,
			{aux_x = _BDR_GY_TEMP[:], aux_p = 1},
		)
	case .Zinb, .Hurdle:
		w := make([]f64, 146 * 2, ta)
		for i in 0 ..< 146 {
			w[2 * i] = _BDR_QUINE_X[i * 6]
			w[2 * i + 1] = _BDR_QUINE_X[i * 6 + 5]
		}
		fam :=
			by.Glm_Family.Zero_Inflated_Negative_Binomial if kind == .Zinb else .Hurdle_Negative_Binomial
		return by.bayes_glm_model(
			_BDR_QUINE_X[:],
			_BDR_QUINE_DAYS[:],
			6,
			fam,
			{aux_x = w, aux_p = 2},
		)
	}
	return {}, false
}

// the worst error of the analytic gradient against Richardson-extrapolated
// central differences, relative to max(1, |g|), at 3 points near zero
@(private = "file")
_bdr_grad_check :: proc(m: ^by.Bayes_Glm_Model) -> f64 {
	d := m.dim
	x := make([]f64, d)
	g := make([]f64, d)
	xs := make([]f64, d)
	defer {delete(x); delete(g); delete(xs)}
	worst := 0.0
	for _ in 0 ..< 3 {
		for &v in x {v = 0.1 * rand.norm_float64()}
		by.bayes_glm_log_density(x, g, m)
		for j in 0 ..< d {
			f :: proc(m: ^by.Bayes_Glm_Model, x, xs: []f64, j: int, h: f64) -> f64 {
				copy(xs, x)
				xs[j] += h
				return by.bayes_glm_log_density(xs, nil, m)
			}
			h := 1e-4
			d1 := f(m, x, xs, j, h) - f(m, x, xs, j, -h)
			d2 := f(m, x, xs, j, 2 * h) - f(m, x, xs, j, -2 * h)
			worst = max(worst, abs((8 * d1 - d2) / (12 * h) - g[j]) / max(1, abs(g[j])))
		}
	}
	return worst
}

@(private = "file")
_bdr_sd :: proc(v: []f64) -> f64 {
	m, s := 0.0, 0.0
	for x in v {m += x}
	m /= f64(len(v))
	for x in v {s += (x - m) * (x - m)}
	return math.sqrt(s / f64(len(v) - 1))
}

// |mean - ref| in Monte Carlo errors: the reference sd over √ESS
@(private = "file")
_bdr_z :: proc(r: by.Sample_Result, v: []f64, ref_mean, ref_sd: f64) -> f64 {
	ch := make([][]f64, r.chains, context.temp_allocator)
	for c in 0 ..< r.chains {ch[c] = v[c * r.draws:(c + 1) * r.draws]}
	m := 0.0
	for x in v {m += x}
	m /= f64(len(v))
	return abs(m - ref_mean) / (ref_sd / math.sqrt(by.ess_mean(ch)))
}

// odinfmt: disable
// R's cars (speed in mph, stopping distance in ft); betareg's
// GasolineYield (yield, temperature in °F, batch 1-10); MASS's quine (days
// absent; Eth N, Sex M, Age F1, F2, F3, Lrn SL); the summed log likelihoods
// of the models at 2 points each from scipy (internal parameters, padded
// with zeros)
@(private = "file") _BDR_CARS_SPEED := [50]f64{4, 4, 7, 7, 8, 9, 10, 10, 10, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 16, 16, 17, 17, 17, 18, 18, 18, 18, 19, 19, 19, 20, 20, 20, 20, 20, 22, 23, 24, 24, 24, 24, 25}
@(private = "file") _BDR_CARS_DIST := [50]f64{2, 10, 4, 22, 16, 10, 18, 26, 34, 17, 28, 14, 20, 24, 28, 26, 34, 34, 46, 26, 36, 60, 80, 20, 26, 54, 32, 40, 32, 40, 50, 42, 56, 76, 84, 36, 46, 68, 32, 48, 52, 56, 64, 66, 54, 70, 92, 93, 120, 85}
@(private = "file") _BDR_GY_YIELD := [32]f64{0.122, 0.223, 0.34700000000000003, 0.45700000000000002, 0.080000000000000002, 0.13100000000000001, 0.26600000000000001, 0.07400000000000001, 0.182, 0.30399999999999999, 0.069000000000000006, 0.152, 0.26000000000000001, 0.33600000000000002, 0.14400000000000002, 0.26800000000000002, 0.34899999999999998, 0.10000000000000001, 0.248, 0.317, 0.027999999999999997, 0.064000000000000001, 0.161, 0.27800000000000002, 0.050000000000000003, 0.17600000000000002, 0.32100000000000001, 0.14000000000000001, 0.23199999999999998, 0.085000000000000006, 0.14699999999999999, 0.17999999999999999}
@(private = "file") _BDR_GY_TEMP := [32]f64{205, 275, 345, 407, 218, 273, 347, 212, 272, 340, 235, 300, 365, 410, 307, 367, 395, 267, 360, 402, 235, 275, 358, 416, 285, 365, 444, 351, 424, 365, 379, 428}
@(private = "file") _BDR_GY_BATCH := [32]int{1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10}
@(private = "file") _BDR_QUINE_DAYS := [146]f64{2, 11, 14, 5, 5, 13, 20, 22, 6, 6, 15, 7, 14, 6, 32, 53, 57, 14, 16, 16, 17, 40, 43, 46, 8, 23, 23, 28, 34, 36, 38, 3, 5, 11, 24, 45, 5, 6, 6, 9, 13, 23, 25, 32, 53, 54, 5, 5, 11, 17, 19, 8, 13, 14, 20, 47, 48, 60, 81, 2, 0, 2, 3, 5, 10, 14, 21, 36, 40, 6, 17, 67, 0, 0, 2, 7, 11, 12, 0, 0, 5, 5, 5, 11, 17, 3, 4, 22, 30, 36, 8, 0, 1, 5, 7, 16, 27, 0, 30, 10, 14, 27, 41, 69, 25, 10, 11, 20, 33, 5, 7, 0, 1, 5, 5, 5, 5, 7, 11, 15, 5, 14, 6, 6, 7, 28, 0, 5, 14, 2, 2, 3, 8, 10, 12, 1, 1, 9, 22, 3, 3, 5, 15, 18, 22, 37}
@(private = "file") _BDR_QUINE_X := [876]f64{0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0}
@(private = "file") _BDR_POINTS := [20]_Bdr_Point{{.Gauss, {42.711240325284429, 3.4471807154081997, 2.8812196730891775, 0.28441728595301102, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -298.73858415547954}, {.Gauss, {43.199427605695881, 3.8355611256918052, 2.6971169528893761, 0.0062679557956206791, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -205.92021167138938}, {.Censored, {43.205236402043134, 4.0307951023240056, 2.7168068590732664, 0.15621854424692452, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -193.56842646704942}, {.Censored, {43.204045905096628, 3.956178757908249, 2.5452226819058534, 0.038780762833230079, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -174.22435465758736}, {.Student, {42.936001517470267, 3.6612229067075717, 2.2580708884497325, 0.072306884149983749, 1.6349521508922187, 0, 0, 0, 0, 0, 0, 0, 0}, -205.25556362455592}, {.Student, {43.062148225105815, 3.7799677754984264, 2.6854035371627454, 0.18276125621401773, 1.8490987863555506, 0, 0, 0, 0, 0, 0, 0, 0}, -217.75383866798234}, {.Lognormal, {3.4201103860426301, -0.20618791386166976, -0.59501151317466039, -0.028018190343416606, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -459.3244857114824}, {.Lognormal, {3.9073899496235747, 0.064359633025543747, -1.0931578826540891, -0.019427235876897216, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -242.28254193484568}, {.Gamma, {3.4149994249374367, 0.10704199730436301, 2.0386436249127389, 0.15519138708318084, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -208.68042199384871}, {.Gamma, {4.065145432678154, 0.1556272104308109, 1.8440041889153387, -0.11541769715558435, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -246.56466029250132}, {.Weibull, {3.4605505734379638, 0.14148100093662908, 0.65528657521738842, -0.026993356711035778, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -217.97115298217068}, {.Weibull, {3.5543695376619744, -0.073307499742903348, 1.1395034087248008, -0.27101823388246965, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -846.90288373313433}, {.Negbin, {3.6234285309910153, 0.25004508640007894, 1.9623926225885555, -0.032213394025348153, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -265.16018271037245}, {.Negbin, {3.4452190022091163, 0.47170303557624615, 2.1251712640966045, 0.057011437328613079, 0, 0, 0, 0, 0, 0, 0, 0, 0}, -674.5930392625088}, {.Beta, {-1.4922582486806262, 0.21984586166821291, 0.033146373719097594, 0.19763466580243214, 0.37082539791924951, 0.31743459274583286, 0.059718415897880101, 0.32247049699178043, 0.076772298313670481, -0.046231772463084686, 0.010786566586949188, 6.0944964446333332, 0.013057799249140257}, -451.53713914467323}, {.Beta, {-1.6259803452800026, 0.36594697076239968, 0.28782410271371267, 0.24314275266457419, 0.13876830494324835, 0.16567806789513756, 0.28006940647030987, 0.25442786070601692, 0.018662876895004787, 0.11164366209386906, 0.0098379981252175036, 6.1429245904603862, 0.010974892139198672}, -325.72462551802494}, {.Zinb, {2.6960080854498369, -0.53791137721416693, 0.34481163759719752, -0.37006687290742246, -0.0188377025126161, 0.1310383880054084, 0.35521796949244749, 0.40636939073191736, 0.11625423129589012, -0.37187607558146685, -1.9174676699774684, 0, 0}, -555.56781779566381}, {.Zinb, {2.7743894537959024, -0.44988750672647532, -0.043339399771590958, -0.29771696584287805, 0.28798569683709452, 0.089614904314591723, 0.56199094083437107, 0.44268056029786901, 0.34857489107607498, -0.45345778368142908, -1.78507553816372, 0, 0}, -566.41620409307882}, {.Hurdle, {2.7147964964171067, -0.43125477762142506, 0.21504106817956428, -0.048052316527416317, 0.083633509356804053, 0.30593637561539988, 0.34182286281939328, 0.18610562681824666, 0.034630367679297391, -0.50267537948925101, -2.0088453366185619, 0, 0}, -553.27865679520482}, {.Hurdle, {2.7489564270261408, -0.40913327129859939, 0.26500683498656591, -0.24571465562109288, -0.078272585150653606, 0.48182533050827703, 0.33874039693306784, 0.32590517129765645, -0.032921499634728457, -0.20095379690962636, -2.2215840144522589, 0, 0}, -549.4511299412294}}
// the exact posterior of cars (quadrature): mean and sd of the intercept, the slope, σ̄, γ, and σ at 5, 15 and 25 mph
@(private = "file") _BDR_CARS_EXACT := [7][2]f64{{-12.26455108, 5.253830868}, {3.543686512, 0.3945439342}, {14.78506332, 1.562615546}, {0.05848786141, 0.02325666111}, {8.296615198, 2.31073227}, {14.44417684, 1.536500028}, {26.57383675, 6.764225097}}
// odinfmt: enable
