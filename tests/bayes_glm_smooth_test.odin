package tests

import by "../wotan/bayes"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"

// Smooth terms in bayes_glm (Glm_Smooth: penalized splines and
// Hilbert-space approximate GPs; bayes_glm_smooth, smooth_new in
// bayes_glm_mean, smooth_x in bayes_glm_predict) on real data:
//
// - the log posterior density of HSGP models (mcycle, Gaussian, squared
//   exponential, m = 30; the coal disasters, Poisson, Matérn 3/2, m = 25)
//   at 6 points against mpmath at 30 digits from the formulas; the gradient
//   of models with slopes, a group-level term, a spline and GP terms of
//   every kernel against Richardson-extrapolated central differences;
// - mcycle (MASS: 133 head accelerations) with a spline (k = 20) and with
//   an HSGP (m = 30), sampled by NUTS, against their exact posteriors:
//   quadrature over the hyperparameters (σ, σ_s; σ, σ_f, ℓ) with the
//   coefficients integrated analytically, the spline basis built
//   independently with scipy (Python); the curve at 14 points, including
//   the spline's straight continuation beyond the data, and the
//   hyperparameters, within 4.5 Monte Carlo errors; the HSGP's exact
//   posterior is within 0.03 sds of the exact GP's;
// - the coal disasters with a GP term against an exact latent GP (a tensor
//   model with the same priors, NUTS); the predictions: bayes_glm_mean,
//   bayes_glm_smooth, bayes_glm_predict and bayes_glm_replicate agree;
// - prior draws, and ok = false for invalid input.
bayes_glm_smooth_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: smooth terms in GLMs ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	n := len(_BGS_MC_T)
	years := make([]f64, len(_BGS_COAL))
	defer delete(years)
	for &v, i in years {v = 1851 + f64(i)}

	// 1. log densities against mpmath; gradients
	{
		mc, ok1 := by.bayes_glm_model(
			nil,
			_BGS_MC_A[:],
			0,
			.Gaussian,
			{smooths = []by.Glm_Smooth{{kind = .Gp, x = _BGS_MC_T[:], k = 30}}},
		)
		co, ok2 := by.bayes_glm_model(
			nil,
			_BGS_COAL[:],
			0,
			.Poisson,
			{smooths = []by.Glm_Smooth{{kind = .Gp, x = years, k = 25, kernel = .Matern32}}},
		)
		defer {by.bayes_glm_model_destroy(&mc); by.bayes_glm_model_destroy(&co)}
		worst := 0.0
		for &p in _BGS_POINTS {
			m := &mc if p.model == 0 else &co
			v := by.bayes_glm_log_density(p.x[:m.dim], nil, m)
			worst = max(worst, abs(v - p.lp) / abs(p.lp))
		}
		// slopes, a group-level intercept, a spline and GP terms of every kernel
		x := make([]f64, n)
		defer delete(x)
		groups := make([]int, n)
		defer delete(groups)
		for i in 0 ..< n {
			x[i] = math.sin(f64(i))
			groups[i] = i % 4
		}
		wg := 0.0
		for family in ([2]by.Glm_Family{.Gaussian, .Poisson}) {
			y := _BGS_MC_A[:] if family == .Gaussian else _BGS_COAL[:]
			nn := len(y)
			for kern in ([4]by.Gp_Kernel{.Squared_Exponential, .Matern12, .Matern32, .Matern52}) {
				sm := []by.Glm_Smooth {
					{kind = .Spline, x = x[:nn], k = 8},
					{
						kind = .Gp,
						x = years[:nn] if family == .Poisson else _BGS_MC_T[:],
						k = 12,
						kernel = kern,
					},
				}
				m, ok := by.bayes_glm_model(
					x[:nn],
					y,
					1,
					family,
					{groups = groups[:nn], smooths = sm},
				)
				if !ok {wg = math.INF_F64; continue}
				wg = max(wg, _bgs_grad_check(&m))
				by.bayes_glm_model_destroy(&m)
			}
		}
		fmt.printfln(
			"  HSGP log densities vs mpmath (6 points) %.1e; gradients vs differences %.1e",
			worst,
			wg,
		)
		expect(
			&passed,
			&total,
			ok1 && ok2 && worst < 1e-13 && wg < 1e-6,
			"bayes_glm_log_density with smooth terms: values and gradients",
		)
	}

	// 2. mcycle: spline and HSGP against their exact posteriors
	{
		ok_all := true
		zs: [2]f64
		zh: [2]f64
		for kind, ki in ([2]by.Glm_Smooth_Kind{.Spline, .Gp}) {
			o := by.Bayes_Glm_Options {
				smooths = []by.Glm_Smooth {
					{kind = kind, x = _BGS_MC_T[:], k = 20 if kind == .Spline else 30},
				},
				sample = {target_accept = 0.95},
			}
			fit, ok := by.bayes_glm(nil, _BGS_MC_A[:], 0, .Gaussian, o)
			if !ok {ok_all = false; continue}
			defer by.bayes_glm_destroy(&fit)
			mean_ref := _BGS_SPLINE_MEAN if kind == .Spline else _BGS_HSGP_MEAN
			sd_ref := _BGS_SPLINE_SD if kind == .Spline else _BGS_HSGP_SD
			for xg, g in _BGS_GRID {
				eta := by.bayes_glm_mean(fit, nil, smooth_new = []f64{xg})
				defer delete(eta)
				zs[ki] = max(zs[ki], _bgs_z(fit.sample, eta, mean_ref[g], sd_ref[g]))
			}
			ix := fit.smooths[0]
			hyper := [3]int{fit.sigma_index, ix.sd, ix.ls}
			nh := 2 if kind == .Spline else 3
			for h in 0 ..< nh {
				col := make([]f64, fit.sample.chains * fit.sample.draws)
				defer delete(col)
				for &v, s in col {v = fit.draws[s * fit.q + hyper[h]]}
				hy := _BGS_SPLINE_HYPER[:] if kind == .Spline else _BGS_HSGP_HYPER[:]
				m, sd := hy[2 * h], hy[2 * h + 1]
				zh[ki] = max(zh[ki], _bgs_z(fit.sample, col, m, sd))
			}
		}
		gap := 0.0
		for g in 0 ..< 14 {gap = max(gap, abs(_BGS_HSGP_MEAN[g] - _BGS_EXACT_MEAN[g]) / _BGS_EXACT_SD[g])}
		fmt.printfln(
			"  mcycle vs quadrature: spline curve %.2f, hyperparameters %.2f; HSGP curve %.2f, hyperparameters %.2f Monte Carlo errors; exact HSGP vs exact GP %.3f sds",
			zs[0],
			zh[0],
			zs[1],
			zh[1],
			gap,
		)
		expect(
			&passed,
			&total,
			ok_all && max(zs[0], zh[0], zs[1], zh[1]) < 4.5 && gap < 0.03,
			"spline and HSGP terms: the exact posteriors",
		)
	}

	// 3. the coal disasters: an HSGP term against the exact latent GP
	{
		o := by.Bayes_Glm_Options {
			smooths = []by.Glm_Smooth{{kind = .Gp, x = years, k = 40}},
			sample = {target_accept = 0.99},
		}
		fit, ok := by.bayes_glm(nil, _BGS_COAL[:], 0, .Poisson, o)
		defer by.bayes_glm_destroy(&fit)
		worst := 0.0
		for row in _BGS_COAL_EXACT {
			r := by.bayes_glm_mean(fit, nil, smooth_new = []f64{row[0]})
			defer delete(r)
			m := 0.0
			for v in r {m += v}
			m /= f64(len(r))
			worst = max(worst, abs(m - row[1]) / row[2])
		}
		fmt.printfln(
			"  coal, Poisson HSGP vs the exact latent GP: rates within %.2f posterior sds",
			worst,
		)
		expect(&passed, &total, ok && worst < 0.2, "a Poisson HSGP term: the exact latent GP")
	}

	// 4. predictions
	{
		o := by.Bayes_Glm_Options {
			smooths = []by.Glm_Smooth {
				{kind = .Spline, x = _BGS_MC_T[:], k = 12},
				{kind = .Gp, x = _BGS_MC_T[:], k = 15},
			},
			sample = {chains = 2, draws = 200},
		}
		fit, ok := by.bayes_glm(nil, _BGS_MC_A[:], 0, .Gaussian, o)
		defer by.bayes_glm_destroy(&fit)
		S := fit.sample.chains * fit.sample.draws
		pts := []f64{3, 20, 57.6, 70}
		f0 := by.bayes_glm_smooth(fit, 0, pts)
		f1 := by.bayes_glm_smooth(fit, 1, pts)
		defer {delete(f0); delete(f1)}
		same := ok
		for xv, g in pts {
			eta := by.bayes_glm_mean(fit, nil, smooth_new = []f64{xv, xv})
			defer delete(eta)
			for s in 0 ..< S {
				want := fit.draws[s * fit.q] + f0[s * 4 + g] + f1[s * 4 + g]
				if abs(eta[s] - want) > 1e-12 * (1 + abs(want)) {same = false}
			}
		}
		// the spline is straight beyond the data, the GP undefined beyond L
		lin := by.bayes_glm_smooth(fit, 0, []f64{60, 64, 68, -2, -6})
		gp := by.bayes_glm_smooth(fit, 1, []f64{-40, 100})
		defer {delete(lin); delete(gp)}
		straight := true
		for s in 0 ..< S {
			r := lin[s * 5:]
			if abs(r[0] - 2 * r[1] + r[2]) > 1e-9 * (1 + abs(r[1])) {straight = false}
			if abs((r[1] - r[0]) / 4 - (r[2] - r[1]) / 4) >
			   1e-9 * (1 + abs(r[1])) {straight = false}
			if !math.is_nan(gp[s * 2]) || !math.is_nan(gp[s * 2 + 1]) {straight = false}
		}
		// bayes_glm_predict at the observed times has the replicates' mean
		yp, pok := by.bayes_glm_predict(fit, nil, {smooth_x = []f64{20, 20}})
		_, bad := by.bayes_glm_predict(fit, nil, {smooth_x = []f64{20, 100}})
		_, bad2 := by.bayes_glm_predict(fit, nil, {smooth_x = []f64{20}})
		rep := by.bayes_glm_replicate(fit)
		defer {delete(yp); delete(rep)}
		// replicates at row i ≈ the posterior mean of η there
		ri := 0 // the first reading at 20 ms or later
		for i in 0 ..< n {if _BGS_MC_T[i] >= 20 {ri = i; break}}
		eta := by.bayes_glm_mean(fit, nil, smooth_new = []f64{_BGS_MC_T[ri], _BGS_MC_T[ri]})
		defer delete(eta)
		me, mr, mp := 0.0, 0.0, 0.0
		for s in 0 ..< S {me += eta[s]; mr += rep[s * n + ri]; mp += yp[s]}
		me, mr, mp = me / f64(S), mr / f64(S), mp / f64(S)
		sig := fit.summary[fit.sigma_index].draws.mean
		near := abs(mr - me) < 4 * sig / math.sqrt(f64(S)) + 1 && abs(mp - me) < 40
		fmt.printfln(
			"  predictions: mean = intercept + smooths; replicates at %.1f ms %.1f, η %.1f",
			_BGS_MC_T[ri],
			mr,
			me,
		)
		expect(
			&passed,
			&total,
			same && straight && pok && !bad && !bad2 && near,
			"bayes_glm_smooth, bayes_glm_mean, bayes_glm_predict and bayes_glm_replicate",
		)
	}

	// 5. prior draws: σ_s, σ_f and ℓ follow their priors
	{
		o := by.Bayes_Glm_Options {
			smooths = []by.Glm_Smooth {
				{kind = .Spline, x = _BGS_MC_T[:]},
				{kind = .Gp, x = _BGS_MC_T[:]},
			},
		}
		pr, ok := by.bayes_glm_prior(nil, _BGS_MC_A[:], 0, .Gaussian, o, 20000)
		defer by.bayes_glm_destroy(&pr)
		S := 20000
		sy := 0.0
		{
			m := 0.0
			for v in _BGS_MC_A {m += v}
			m /= f64(n)
			for v in _BGS_MC_A {sy += (v - m) * (v - m)}
			sy = math.sqrt(sy / f64(n - 1))
		}
		ms, mf := 0.0, 0.0
		ls := make([]f64, S)
		defer delete(ls)
		for s in 0 ..< S {
			d := pr.draws[s * pr.q:]
			ms += d[pr.smooths[0].sd]
			mf += d[pr.smooths[1].sd]
			ls[s] = d[pr.smooths[1].ls]
		}
		ms, mf = ms / f64(S), mf / f64(S)
		slice.sort(ls)
		// inverse gamma(2, b): median b / 1.678346990016661
		b := (57.6 - 2.4) / 10
		med := ls[S / 2]
		good :=
			ok &&
			abs(ms / sy - 1) < 0.03 &&
			abs(mf / sy - 1) < 0.03 &&
			abs(med / (b / 1.678346990016661) - 1) < 0.03
		fmt.printfln(
			"  prior draws: σ_s %.3f s_y, σ_f %.3f s_y, median ℓ %.3f of the prior's",
			ms / sy,
			mf / sy,
			med / (b / 1.678346990016661),
		)
		expect(&passed, &total, good, "bayes_glm_prior: the smooth terms' priors")
	}

	// 6. invalid input
	{
		bad := 0
		try :: proc(bad: ^int, sm: by.Glm_Smooth, o := by.Bayes_Glm_Options{}) {
			oo := o
			oo.smooths = []by.Glm_Smooth{sm}
			m, ok := by.bayes_glm_model(nil, _BGS_MC_A[:], 0, .Gaussian, oo)
			if ok {bad^ += 1; by.bayes_glm_model_destroy(&m)}
		}
		t := _BGS_MC_T[:]
		try(&bad, {kind = .Spline, x = t, k = 4})
		try(&bad, {kind = .Spline, x = t[:10]})
		try(&bad, {kind = .Gp, x = t, c = 1})
		try(&bad, {kind = .Gp, x = t, kernel = .Rational_Quadratic})
		try(&bad, {kind = .Gp, x = t, k = -1})
		cst := make([]f64, n)
		defer delete(cst)
		try(&bad, {kind = .Spline, x = cst})
		few := make([]f64, n)
		defer delete(few)
		for &v, i in few {v = f64(i % 6)}
		try(&bad, {kind = .Spline, x = few, k = 10})
		nan := slice.clone(t)
		defer delete(nan)
		nan[3] = math.nan_f64()
		try(&bad, {kind = .Gp, x = nan})
		try(&bad, {kind = .Gp, x = t}, {prior_lengthscale = {kind = .Jeffreys}})
		try(&bad, {kind = .Gp, x = t}, {prior_smooth_sd = {kind = .Half_T, scale = -1}})
		// improper smooth priors: no prior draws
		_, pok := by.bayes_glm_prior(
			nil,
			_BGS_MC_A[:],
			0,
			.Gaussian,
			{
				smooths = []by.Glm_Smooth{{kind = .Gp, x = t}},
				prior_lengthscale = {kind = .Improper_Uniform},
			},
		)
		if pok {bad += 1}
		expect(&passed, &total, bad == 0, "ok = false for invalid input")
	}

	fmt.printf("Smooth terms in GLMs: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

// the worst error of the analytic gradient against Richardson-extrapolated
// central differences, relative to max(1, |g|), at 3 random points
@(private = "file")
_bgs_grad_check :: proc(m: ^by.Bayes_Glm_Model) -> f64 {
	d := m.dim
	x := make([]f64, d)
	g := make([]f64, d)
	xs := make([]f64, d)
	defer {delete(x); delete(g); delete(xs)}
	worst := 0.0
	for _ in 0 ..< 3 {
		for &v in x {v = 0.5 * rand.norm_float64()}
		by.bayes_glm_log_density(x, g, m)
		for j in 0 ..< d {
			f :: proc(m: ^by.Bayes_Glm_Model, x, xs: []f64, j: int, h: f64) -> f64 {
				copy(xs, x)
				xs[j] += h
				return by.bayes_glm_log_density(xs, nil, m)
			}
			h := 1e-3
			d1 := f(m, x, xs, j, h) - f(m, x, xs, j, -h)
			d2 := f(m, x, xs, j, 2 * h) - f(m, x, xs, j, -2 * h)
			num := (8 * d1 - d2) / (12 * h)
			worst = max(worst, abs(num - g[j]) / max(1, abs(g[j])))
		}
	}
	return worst
}

// |mean - ref| in Monte Carlo errors: the sd of the reference over the
// square root of the draws' ESS
@(private = "file")
_bgs_z :: proc(r: by.Sample_Result, v: []f64, ref_mean, ref_sd: f64) -> f64 {
	ch := make([][]f64, r.chains, context.temp_allocator)
	for c in 0 ..< r.chains {ch[c] = v[c * r.draws:(c + 1) * r.draws]}
	m := 0.0
	for x in v {m += x}
	m /= f64(len(v))
	return abs(m - ref_mean) / (ref_sd / math.sqrt(by.ess_mean(ch)))
}

@(private = "file")
_Bgs_Point :: struct {
	model: int, // 0 mcycle, 1 coal
	x:     [34]f64,
	lp:    f64,
}

// odinfmt: disable
// MASS mcycle: time (ms) and head acceleration (g)
@(private = "file") _BGS_MC_T := [133]f64{2.4, 2.6, 3.2, 3.6, 4.0, 6.2, 6.6, 6.8, 7.8, 8.2, 8.8, 8.8, 9.6, 10.0, 10.2, 10.6, 11.0, 11.4, 13.2, 13.6, 13.8, 14.6, 14.6, 14.6, 14.6, 14.6, 14.6, 14.8, 15.4, 15.4, 15.4, 15.4, 15.6, 15.6, 15.8, 15.8, 16.0, 16.0, 16.2, 16.2, 16.2, 16.4, 16.4, 16.6, 16.8, 16.8, 16.8, 17.6, 17.6, 17.6, 17.6, 17.8, 17.8, 18.6, 18.6, 19.2, 19.4, 19.4, 19.6, 20.2, 20.4, 21.2, 21.4, 21.8, 22.0, 23.2, 23.4, 24.0, 24.2, 24.2, 24.6, 25.0, 25.0, 25.4, 25.4, 25.6, 26.0, 26.2, 26.2, 26.4, 27.0, 27.2, 27.2, 27.2, 27.6, 28.2, 28.4, 28.4, 28.6, 29.4, 30.2, 31.0, 31.2, 32.0, 32.0, 32.8, 33.4, 33.8, 34.4, 34.8, 35.2, 35.2, 35.4, 35.6, 35.6, 36.2, 36.2, 38.0, 38.0, 39.2, 39.4, 40.0, 40.4, 41.6, 41.6, 42.4, 42.8, 42.8, 43.0, 44.0, 44.4, 45.0, 46.6, 47.8, 47.8, 48.8, 50.6, 52.0, 53.2, 55.0, 55.0, 55.4, 57.6}
@(private = "file") _BGS_MC_A := [133]f64{0.0, -1.3, -2.7, 0.0, -2.7, -2.7, -2.7, -1.3, -2.7, -2.7, -1.3, -2.7, -2.7, -2.7, -5.4, -2.7, -5.4, 0.0, -2.7, -2.7, 0.0, -13.3, -5.4, -5.4, -9.3, -16.0, -22.8, -2.7, -22.8, -32.1, -53.5, -54.9, -40.2, -21.5, -21.5, -50.8, -42.9, -26.8, -21.5, -50.8, -61.7, -5.4, -80.4, -59.0, -71.0, -91.1, -77.7, -37.5, -85.6, -123.1, -101.9, -99.1, -104.4, -112.5, -50.8, -123.1, -85.6, -72.3, -127.2, -123.1, -117.9, -134.0, -101.9, -108.4, -123.1, -123.1, -128.5, -112.5, -95.1, -81.8, -53.5, -64.4, -57.6, -72.3, -44.3, -26.8, -5.4, -107.1, -21.5, -65.6, -16.0, -45.6, -24.2, 9.5, 4.0, 12.0, -21.5, 37.5, 46.9, -17.4, 36.2, 75.0, 8.1, 54.9, 48.2, 46.9, 16.0, 45.6, 1.3, 75.0, -16.0, -54.9, 69.6, 34.8, 32.1, -37.5, 22.8, 46.9, 10.7, 5.4, -1.3, -21.5, -13.3, 30.8, -10.7, 29.4, 0.0, -10.7, 14.7, -1.3, 0.0, 10.7, 10.7, -26.8, -14.7, -13.3, 0.0, 10.7, -14.7, -2.7, 10.7, -2.7, 10.7}
// British coal mining disasters per year, 1851-1962 (Jarrett 1979)
@(private = "file") _BGS_COAL := [112]f64{4.0, 5.0, 4.0, 1.0, 0.0, 4.0, 3.0, 4.0, 0.0, 6.0, 3.0, 3.0, 4.0, 0.0, 2.0, 6.0, 3.0, 3.0, 5.0, 4.0, 5.0, 3.0, 1.0, 4.0, 4.0, 1.0, 5.0, 5.0, 3.0, 4.0, 2.0, 5.0, 2.0, 2.0, 3.0, 4.0, 2.0, 1.0, 3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 3.0, 2.0, 2.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 3.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 0.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0}
// the exact posteriors of the mcycle models (quadrature, Python): the mean
// and sd of α + f(x) at the grid; σ, σ_s / σ_f, ℓ
@(private = "file") _BGS_GRID := [14]f64{2.3999999999999999, 5, 10, 14, 16, 20, 25, 30, 35, 40, 50, 57.600000000000001, 60, 65}
@(private = "file") _BGS_SPLINE_MEAN := [14]f64{-1.1544907790469507, -2.0398943830785763, -0.001482402038179317, -10.999868507208333, -45.313824058645991, -112.18888298738209, -68.594556189959079, 29.152144700102653, 22.781175838241332, 4.1244927047155757, -8.0680084118393705, 9.0531369461366644, 14.769245022936706, 26.677803516270075}
@(private = "file") _BGS_SPLINE_SD := [14]f64{12.756587633230914, 8.8448830560008904, 7.3143206440169148, 5.9435148526257402, 4.3193717673872527, 6.4074356100872709, 5.807254467414837, 7.7702944936434228, 6.3897513522639091, 7.8469011354536873, 10.168605715355495, 18.290011937756443, 39.256137400536126, 87.696778408166125}
@(private = "file") _BGS_HSGP_MEAN := [14]f64{-1.046345814439452, -4.1886766467524161, 1.8122215382664908, -11.17661003007586, -44.543548041607437, -114.23011822903015, -68.746387510963871, 30.582536003887135, 22.15336177517095, 3.1528206285373259, -8.2036808466106645, 5.0865709105807548, 4.0933190420918573, -4.758032449855226}
@(private = "file") _BGS_HSGP_SD := [14]f64{11.538925677067169, 8.8073289269958224, 7.1198763116561947, 5.5227211456971821, 4.0763292790784984, 5.9863001299370451, 5.3692647867502838, 6.8844009917698248, 6.3049796726194751, 7.4315033477978361, 10.386351641693375, 16.2584897013488, 28.547186855236269, 48.410552231626447}
@(private = "file") _BGS_EXACT_MEAN := [14]f64{-1.045341974706371, -4.1896324570304033, 1.8187342155187933, -11.182380006317375, -44.543235812693482, -114.23143886989008, -68.744713497256313, 30.584514219164646, 22.156687434857222, 3.1546271864219175, -8.2050627928812379, 5.0884544389419899, 4.0976796143246368, -4.7098455653127207}
@(private = "file") _BGS_EXACT_SD := [14]f64{11.538715345664553, 8.8056703653716362, 7.1162438047672421, 5.5192382037332974, 4.0762476810435775, 5.9855685276967572, 5.368915658252809, 6.8841646533810854, 6.3035718160931724, 7.4301726191106274, 10.383823044529718, 16.257644809389284, 28.570407495232804, 50.470397444697454}
@(private = "file") _BGS_SPLINE_HYPER := [4]f64{22.810588707007906, 1.4911620466996518, 123.88715770849747, 25.722765664995794} // σ mean, sd; σ_s mean, sd
@(private = "file") _BGS_HSGP_HYPER := [6]f64{22.779873532290257, 1.4768266653548701, 50.755742257573409, 16.082582170158638, 5.1490925681274184, 0.85240120409118125} // σ, σ_f, ℓ: mean, sd
@(private = "file") _BGS_POINTS := [6]_Bgs_Point{{0, {-25.240579427576034, 2.7026923013115565, 3.8254915133714253, 1.7261335714196566, 0.90883722599171424, 0.087765119457446555, -0.44211785642898599, -0.62782428427542269, 0.59899661658767289, 1.307826434366862, 0.21821502067577742, -0.98666293122461735, -0.76661216434887103, 1.2800152711992894, 0.16230595240688672, -1.3857078739516679, -0.066956954253620651, -0.93058077875579892, -0.50343047524924367, -0.39040465862148599, -0.57065069730579487, 0.4427027762826316, -0.050468777540231324, -0.47154500642608382, 0.32771026124569358, 0.66388424564905923, -1.3144186971245417, -0.20538410109239524, -0.78459788483521009, -0.13852417988962565, -1.031534997403087, 0.016552315230072959, -0.030308592835254583, -0.24347020076679118}, -2339.8642889774537}, {0, {-25.314377951536073, 2.9811429008580723, 3.5726013294912873, 1.1934373761385784, 0.17982858596791451, -0.8874799503130929, 0.93623688094263469, 0.57327012469906891, -1.598253353959777, 0.2177030955299904, -0.88137330206483588, 0.026445776126615358, 0.034905594055537288, -1.5907438305848967, -0.18673801901261602, -0.20463202511951281, 0.7696004254744756, -0.94515744636497256, 0.59043351827654733, -0.87917821042912514, -0.2650327141599334, -0.67237853473776887, 1.1589850311373375, 0.45457047983063464, 1.94538600227617, 0.51353310326585644, 0.67599418697534031, 0.67254630101227209, -0.48528922872764135, -0.056022757310705662, 1.0803110941957008, -0.31724061213837729, 0.15103962503287893, -0.016978768333831839}, -954.0150840071525}, {0, {-24.817235052150178, 2.9905273774157881, 3.8542914333729454, 1.6727144286016453, 0.082418510789446162, -0.69197819702545615, 0.71662643455155506, -1.0387849665975295, -0.96089243904282129, -1.0259934357923697, 0.77357782314657186, -0.28848669511941599, -0.77682910281685247, -0.90881711535171739, 0.33690490996992495, -0.84387253006226803, -1.0176625680781137, 0.49119444997508871, -0.95736618175405652, -0.25795052060111784, -0.0054092322772174286, -0.35626829354384987, -0.043275169276358626, 1.0710187992438172, -0.41351532207142, -1.0074457271025821, -1.4693965641549438, -0.16381289346709366, -0.28180560832898438, 0.21207272554425882, -0.3713956733099853, -0.38291077044217964, -0.57705259827888378, -0.41580781789614307}, -1244.1657895430242}, {1, {0.44806801189522732, -0.41410581816454162, 2.7301325558497522, 1.5209497600266055, 0.38329452063755481, -1.260871876348181, 1.3868236684904856, 0.27824829599082834, -0.75313062916078777, 0.72563916614864821, 0.014124488727871178, -0.49217482642805532, -0.50680714034689311, -0.79474543220148597, 0.038495187191870867, 0.85505335499965263, -0.26004167904510295, 0.33665930004508393, 1.5005168430202234, -0.97167250638387981, 0.20601785913879339, -0.24514954148149948, -0.84740487986227575, -0.8206777595492778, -0.012228114532289761, 0.34709072896013549, -0.42527185659442557, 0.043512435487593981, 0, 0, 0, 0, 0, 0}, -311.51623235779738}, {1, {0.61666259633041298, -0.21103162592465241, 2.9606010569222678, 0.36911648652074175, 0.39040454054456764, 1.4613072519534525, 0.49853749895405342, 0.10357690588448738, 0.56795504275359898, -0.73529894040656829, -0.27016382860869587, 0.6345766833556824, 0.50462936007510717, 1.238689352665026, 0.0083784231349462689, -1.1698622323363612, 1.5577975447009651, 0.8743142484469999, -0.84698994688285334, 1.1006589359747332, 0.025922239023266899, -1.4511430159238936, -0.33628313713835745, -0.40712306719501429, 1.2726785282577937, -0.63365495633561908, -0.20289387230349445, -0.22140864547629713, 0, 0, 0, 0, 0, 0}, -262.75148372457119}, {1, {0.28630817110682116, -0.57422221830978559, 2.7657260727077033, 0.86144371713084367, 0.49918212093740166, -0.74199929284744826, -0.9198526057293519, 0.095178842865638935, -0.56526413089901562, -0.50413251907944068, -1.3437556630721315, 1.5603932821599718, 0.73329532203271153, -0.77912586552558116, 0.72656821343563749, 1.0739896846596984, -1.9116426797413106, -0.43915582845141199, -0.31037857450051054, 0.51860357627463249, -0.097172337840655321, -0.18434506868185632, -0.046697111257723599, 1.4826605662736019, 1.7279843758232099, -0.41986114961092497, -0.74099519460034691, 2.1540425179094855, 0, 0, 0, 0, 0, 0}, -240.74900727944112}}
// the coal disasters' rate under the exact latent GP with the GP term's
// default priors (a tensor model, NUTS, 4 x 1000 draws): year, posterior mean,
// and the width of the 95% interval / 3.92 as its sd
@(private = "file") _BGS_COAL_EXACT := [7][3]f64{{1851, 2.929, 0.7740}, {1871, 3.486, 0.5209}, {1886, 2.387, 0.4173}, {1891, 1.693, 0.3291}, {1901, 1.038, 0.2526}, {1921, 0.802, 0.2347}, {1962, 0.569, 0.2712}}
// odinfmt: enable
