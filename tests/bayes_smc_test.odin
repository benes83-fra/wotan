package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Sequential Monte Carlo with adaptive tempering (bayes.smc), on models with
// exact answers:
//
// - Swiss fertility on 5 predictors, a normal-inverse-gamma conjugate
//   regression (7 parameters): the log evidence against the closed form
//   (numpy, and linear_log_evidence) and the posterior means of the
//   coefficients and of log σ² against the conjugate posterior, with both
//   kernels;
// - the eight schools (10 parameters, non-centred): the log evidence against
//   quadrature over τ (30-digit mpmath and scipy);
// - two separated modes with masses 0.3 and 0.7: each mode's share of the
//   particles and the evidence (closed form);
// - bayes_glm with sampler = .SMC: Challenger's logistic model (its evidence
//   by quadrature, from bayes_glm_test) and Dyestuff's varying intercepts
//   (against bridge sampling of NUTS draws);
// - the same draws and evidence with any number of threads;
// - ok = false for invalid input.
//
// The tolerances are statistical: z = (estimate - exact) / standard error,
// the standard error from the spread of 8 independent runs.
bayes_smc_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: sequential Monte Carlo ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// 1. the conjugate regression
	{
		n := len(_BS_SWISS)
		x := make([]f64, n * 6)
		y := make([]f64, n)
		defer {delete(x); delete(y)}
		for r, i in _BS_SWISS {
			y[i] = r[0]
			x[i * 6] = 1
			for j in 1 ..< 6 {x[i * 6 + j] = r[j]}
		}
		prec := make([]f64, 36)
		defer delete(prec)
		for j in 0 ..< 6 {prec[j * 6 + j] = _BS_SWISS_LAM[j]}
		lz_lin := by.linear_log_evidence(
			x,
			y,
			6,
			{
				mean = make([]f64, 6, context.temp_allocator),
				precision = prec,
				alpha = 2,
				beta = 50,
			},
		)
		data := _Bs_Reg{x, y}
		zmax, zm := 0.0, 0.0
		all_ok := true
		for k in ([2]by.Smc_Kernel{.Random_Walk, .Independent}) {
			rand.reset(31)
			r, ok := by.smc(
				{_bs_reg_prior, _bs_reg_lik, _bs_reg_draw, &data},
				7,
				{runs = 8, kernel = k},
			)
			if !ok {all_ok = false; continue}
			zmax = max(zmax, abs(r.log_evidence - _BS_SWISS_LZ) / r.log_evidence_se)
			zm = max(zm, _bs_mean_z(r.draws, _BS_SWISS_MEAN[:]))
			by.smc_destroy(&r)
		}
		expect(
			&passed,
			&total,
			all_ok && abs(lz_lin - _BS_SWISS_LZ) < 1e-10 && zmax < 4 && zm < 4.5,
			fmt.tprintf(
				"Swiss conjugate regression (7 parameters), random-walk and independent kernels: log evidence within %.2f standard errors of the closed form %.4f (linear_log_evidence within %.1e); posterior means within %.2f",
				zmax,
				_BS_SWISS_LZ,
				abs(lz_lin - _BS_SWISS_LZ),
				zm,
			),
		)
	}

	// 2. eight schools
	{
		rand.reset(32)
		r, ok := by.smc(
			{_bs_schools_prior, _bs_schools_lik, _bs_schools_draw, nil},
			10,
			{runs = 8},
		)
		z := abs(r.log_evidence - _BS_SCHOOLS_LZ) / r.log_evidence_se if ok else math.inf_f64(1)
		expect(
			&passed,
			&total,
			ok && z < 4,
			fmt.tprintf(
				"eight schools (10 parameters): log evidence %.4f ± %.4f, exact (quadrature over τ) %.4f: %.2f standard errors; %d stages",
				r.log_evidence,
				r.log_evidence_se,
				_BS_SCHOOLS_LZ,
				z,
				len(r.betas[0]) if ok else 0,
			),
		)
		if ok {by.smc_destroy(&r)}
	}

	// 3. two modes
	{
		zs, zl := 0.0, 0.0
		all_ok := true
		lz := math.ln(
			0.3 * math.exp(st.normal_logpdf(st.Normal{0, math.sqrt(100.16)}, -4)) +
			0.7 * math.exp(st.normal_logpdf(st.Normal{0, math.sqrt(100.16)}, 4)),
		)
		for k in ([2]by.Smc_Kernel{.Random_Walk, .Independent}) {
			rand.reset(33)
			r, ok := by.smc(
				{_bs_wide_prior, _bs_two_modes, _bs_wide_draw, nil},
				1,
				{runs = 8, kernel = k},
			)
			if !ok {all_ok = false; continue}
			// each run's share of the right mode
			N := r.draws.draws
			shares: [8]f64
			for c in 0 ..< 8 {
				for i in 0 ..< N {if r.draws.samples[c * N + i] > 0 {shares[c] += 1 / f64(N)}}
			}
			m, v := 0.0, 0.0
			for s in shares {m += s / 8}
			for s in shares {v += (s - m) * (s - m) / 7}
			zs = max(zs, abs(m - 0.7) / math.sqrt(v / 8 + 1e-6))
			zl = max(zl, abs(r.log_evidence - lz) / r.log_evidence_se)
			by.smc_destroy(&r)
		}
		expect(
			&passed,
			&total,
			all_ok && zs < 4 && zl < 4,
			fmt.tprintf(
				"two modes at ±4 with masses 0.3 and 0.7, both kernels: the right mode's share within %.2f standard errors of 0.7, log evidence within %.2f",
				zs,
				zl,
			),
		)
	}

	// 4. bayes_glm with SMC
	{
		n := len(_BS_SHUTTLE)
		x, y := make([]f64, n), make([]f64, n)
		defer {delete(x); delete(y)}
		for r, i in _BS_SHUTTLE {x[i], y[i] = r[0], r[1]}
		rand.reset(34)
		fit, ok := by.bayes_glm(x, y, 1, .Binomial, {sample = {sampler = .SMC, chains = 8}})
		zc := math.inf_f64(1)
		p31 := 0.0
		if ok {
			zc = abs(fit.log_evidence - _BS_CHALLENGER_LZ) / fit.log_evidence_se
			pm := by.bayes_glm_mean(fit, []f64{31})
			for v in pm {p31 += v / f64(len(pm))}
			delete(pm)
			by.bayes_glm_destroy(&fit)
		}
		// Dyestuff: varying intercepts, against bridge sampling of NUTS
		dn := len(_BS_DYESTUFF)
		dy := make([]f64, dn)
		dg := make([]int, dn)
		defer {delete(dy); delete(dg)}
		for r, i in _BS_DYESTUFF {dg[i], dy[i] = int(r[0]), r[1]}
		o := by.Bayes_Glm_Options {
			groups = dg,
			prior_tau = {kind = .Half_T, df = 4, scale = 30},
			prior_intercept = {kind = .Student_T, df = 1, loc = 1500, scale = 100},
		}
		rand.reset(35)
		o.sample = {
			sampler = .SMC,
			chains  = 8,
		}
		sf, sok := by.bayes_glm(nil, dy, 0, .Gaussian, o)
		o.sample = {
			chains        = 4,
			draws         = 5000,
			target_accept = 0.95,
		}
		nf, nok := by.bayes_glm(nil, dy, 0, .Gaussian, o)
		zd := math.inf_f64(1)
		lb := 0.0
		if sok && nok {
			br, bok := by.bridge_sampling(
				by.bayes_glm_log_density,
				&nf.model,
				nf.sample.samples,
				nf.model.dim,
				nf.sample.chains,
			)
			lb = br.log_evidence
			if bok {zd = abs(sf.log_evidence - br.log_evidence) / math.sqrt(sf.log_evidence_se * sf.log_evidence_se + br.rel_error * br.rel_error)}
		}
		if sok {by.bayes_glm_destroy(&sf)}
		if nok {by.bayes_glm_destroy(&nf)}
		expect(
			&passed,
			&total,
			ok && sok && nok && zc < 4 && abs(p31 - _BS_CHALLENGER_P31) < 0.01 && zd < 4,
			fmt.tprintf(
				"bayes_glm with sampler = .SMC: Challenger's log evidence within %.2f standard errors of quadrature's %.4f, P(failure at 31 °F) %.4f (exact %.4f); Dyestuff's within %.2f of bridge sampling's %.3f",
				zc,
				_BS_CHALLENGER_LZ,
				p31,
				_BS_CHALLENGER_P31,
				zd,
				lb,
			),
		)
	}

	// 5. any number of threads
	{
		rand.reset(36)
		a, oka := by.smc(
			{_bs_schools_prior, _bs_schools_lik, _bs_schools_draw, nil},
			10,
			{runs = 4, particles = 500},
		)
		rand.reset(36)
		b, okb := by.smc(
			{_bs_schools_prior, _bs_schools_lik, _bs_schools_draw, nil},
			10,
			{runs = 4, particles = 500, serial = true},
		)
		same := oka && okb && a.log_evidence == b.log_evidence
		if same {for v, i in a.draws.samples {if v != b.draws.samples[i] {same = false}}}
		if oka {by.smc_destroy(&a)}
		if okb {by.smc_destroy(&b)}
		expect(
			&passed,
			&total,
			same,
			"the same draws and evidence with the particles moved in parallel and on one thread",
		)
	}

	// 6. invalid input
	{
		m := by.Smc_Model{_bs_wide_prior, _bs_two_modes, _bs_wide_draw, nil}
		bad :: proc(m: by.Smc_Model, dim: int, o: by.Smc_Options) -> bool {
			r, ok := by.smc(m, dim, o)
			if ok {by.smc_destroy(&r)}
			return !ok
		}
		no_lik := m
		no_lik.log_lik = nil
		_, s_ok := by.sample(_bs_two_modes, nil, 1, {sampler = .SMC})
		n := len(_BS_SHUTTLE)
		x, y := make([]f64, n), make([]f64, n)
		defer {delete(x); delete(y)}
		for r, i in _BS_SHUTTLE {x[i], y[i] = r[0], r[1]}
		_, g_ok := by.bayes_glm(
			x,
			y,
			1,
			.Binomial,
			{prior = {kind = .Flat}, sample = {sampler = .SMC}},
		)
		ok :=
			bad(m, 0, {}) &&
			bad(no_lik, 1, {}) &&
			bad(m, 1, {ess_threshold = 1.5}) &&
			bad(m, 1, {particles = 1}) &&
			!s_ok &&
			!g_ok
		expect(
			&passed,
			&total,
			ok,
			"ok = false for dim 0, a missing likelihood, an ess_threshold outside (0, 1), one particle, sample with .SMC, and bayes_glm's SMC with an improper prior",
		)
	}

	fmt.printf("bayes_smc_test: %d/%d passed\n", passed, total)
}

// the largest |mean - exact| / se over the coordinates, se from the runs' means
@(private = "file")
_bs_mean_z :: proc(r: by.Sample_Result, exact: []f64) -> f64 {
	R, N, d := r.chains, r.draws, r.dim
	worst := 0.0
	for j in 0 ..< d {
		m, v := 0.0, 0.0
		means := make([]f64, R, context.temp_allocator)
		for c in 0 ..< R {
			for i in 0 ..< N {means[c] += r.samples[(c * N + i) * d + j] / f64(N)}
			m += means[c] / f64(R)
		}
		for mc in means {v += (mc - m) * (mc - m) / f64(R - 1)}
		worst = max(worst, abs(m - exact[j]) / math.sqrt(v / f64(R)))
	}
	return worst
}

@(private = "file")
_Bs_Reg :: struct {
	x, y: []f64,
}

// x = (β_0 .. β_5, log σ²): σ² ~ IG(2, 50), β | σ² ~ N(0, σ² diag(1 / λ))
@(private = "file")
_bs_reg_prior :: proc(x, grad: []f64, data: rawptr) -> f64 {
	ls2 := x[6]
	s2 := math.exp(ls2)
	a, b := 2.0, 50.0
	lp := a * math.ln(b) - st.log_gamma(a) - (a + 1) * ls2 - b / s2 + ls2
	for j in 0 ..< 6 {lp += st.normal_logpdf(st.Normal{0, math.sqrt(s2 / _BS_SWISS_LAM[j])}, x[j])}
	return lp
}

@(private = "file")
_bs_reg_lik :: proc(x, grad: []f64, data: rawptr) -> f64 {
	d := (^_Bs_Reg)(data)
	sd := math.exp(0.5 * x[6])
	ll := 0.0
	for v, i in d.y {
		mu := 0.0
		for j in 0 ..< 6 {mu += d.x[i * 6 + j] * x[j]}
		ll += st.normal_logpdf(st.Normal{mu, sd}, v)
	}
	return ll
}

@(private = "file")
_bs_reg_draw :: proc(x: []f64, data: rawptr) {
	s2 := 1 / st.gamma_random(st.Gamma{2, 1.0 / 50})
	for j in 0 ..< 6 {x[j] = math.sqrt(s2 / _BS_SWISS_LAM[j]) * rand.norm_float64()}
	x[6] = math.ln(s2)
}

// eight schools, x = (μ, log τ, θ̃_1 .. θ̃_8): μ ~ N(0, 5²), τ ~ half-Cauchy(0, 5)
@(private = "file")
_bs_schools_prior :: proc(x, grad: []f64, data: rawptr) -> f64 {
	tau := math.exp(x[1])
	lp :=
		st.normal_logpdf(st.Normal{0, 5}, x[0]) +
		math.ln(2 / (math.PI * 5 * (1 + tau * tau / 25))) +
		x[1]
	for j in 0 ..< 8 {lp += st.normal_logpdf(st.STANDARD_NORMAL, x[2 + j])}
	return lp
}

@(private = "file")
_bs_schools_lik :: proc(x, grad: []f64, data: rawptr) -> f64 {
	tau := math.exp(x[1])
	ll := 0.0
	for j in 0 ..< 8 {ll += st.normal_logpdf(st.Normal{x[0] + tau * x[2 + j], _BS_SCHOOLS_S[j]}, _BS_SCHOOLS_Y[j])}
	return ll
}

@(private = "file")
_bs_schools_draw :: proc(x: []f64, data: rawptr) {
	x[0] = 5 * rand.norm_float64()
	x[1] = math.ln(5 * abs(st.cauchy_random(st.Cauchy{0, 1})))
	for j in 0 ..< 8 {x[2 + j] = rand.norm_float64()}
}

// θ ~ N(0, 10²); the likelihood 0.3 N(θ; -4, 0.4²) + 0.7 N(θ; 4, 0.4²) as a function of θ
@(private = "file")
_bs_wide_prior :: proc(x, grad: []f64, data: rawptr) -> f64 {return st.normal_logpdf(
		st.Normal{0, 10},
		x[0],
	)}

@(private = "file")
_bs_wide_draw :: proc(x: []f64, data: rawptr) {x[0] = 10 * rand.norm_float64()}

@(private = "file")
_bs_two_modes :: proc(x, grad: []f64, data: rawptr) -> f64 {
	a := math.ln(0.3) + st.normal_logpdf(st.Normal{-4, 0.4}, x[0])
	b := math.ln(0.7) + st.normal_logpdf(st.Normal{4, 0.4}, x[0])
	m := max(a, b)
	return m + math.ln(math.exp(a - m) + math.exp(b - m))
}

@(private = "file")
_BS_SCHOOLS_Y := [8]f64{28, 8, -3, 7, -1, 1, 18, 12}
@(private = "file")
_BS_SCHOOLS_S := [8]f64{15, 10, 16, 11, 9, 11, 10, 18}
// R's SpaceShuttle (vcd): launch temperature (°F), O-ring failure
@(private = "file")
_BS_SHUTTLE := [23][2]f64 {
	{66.0, 0.0},
	{70.0, 1.0},
	{69.0, 0.0},
	{68.0, 0.0},
	{67.0, 0.0},
	{72.0, 0.0},
	{73.0, 0.0},
	{70.0, 0.0},
	{57.0, 1.0},
	{63.0, 1.0},
	{70.0, 1.0},
	{78.0, 0.0},
	{67.0, 0.0},
	{53.0, 1.0},
	{67.0, 0.0},
	{75.0, 0.0},
	{70.0, 0.0},
	{81.0, 0.0},
	{76.0, 0.0},
	{79.0, 0.0},
	{75.0, 1.0},
	{58.0, 1.0},
	{76.0, 0.0},
}
// Challenger with bayes_glm's default priors: the log evidence and P(failure at 31 °F) by quadrature (bayes_glm_test)
@(private = "file")
_BS_CHALLENGER_LZ :: -13.236972808074093
@(private = "file")
_BS_CHALLENGER_P31 :: 0.9852630063201679
// lme4's Dyestuff: batch, yield
@(private = "file")
_BS_DYESTUFF := [30][2]f64 {
	{0.0, 1545.0},
	{0.0, 1440.0},
	{0.0, 1440.0},
	{0.0, 1520.0},
	{0.0, 1580.0},
	{1.0, 1540.0},
	{1.0, 1555.0},
	{1.0, 1490.0},
	{1.0, 1560.0},
	{1.0, 1495.0},
	{2.0, 1595.0},
	{2.0, 1550.0},
	{2.0, 1605.0},
	{2.0, 1510.0},
	{2.0, 1560.0},
	{3.0, 1445.0},
	{3.0, 1440.0},
	{3.0, 1595.0},
	{3.0, 1465.0},
	{3.0, 1545.0},
	{4.0, 1595.0},
	{4.0, 1630.0},
	{4.0, 1515.0},
	{4.0, 1635.0},
	{4.0, 1625.0},
	{5.0, 1520.0},
	{5.0, 1455.0},
	{5.0, 1450.0},
	{5.0, 1480.0},
	{5.0, 1445.0},
}
// the eight schools' log evidence by quadrature over τ (30-digit mpmath)
@(private = "file")
_BS_SCHOOLS_LZ :: -31.311347352292785
// R's swiss: Fertility, Agriculture, Examination, Education, Catholic, Infant.Mortality
@(private = "file")
_BS_SWISS := [?][6]f64 {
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
// the prior precisions of the coefficients (σ² ~ IG(2, 50), β | σ² ~ N(0, σ² / λ)): 1/100 for the intercept, var(x_j)/100
@(private = "file")
_BS_SWISS_LAM := [6]f64 {
	0.01,
	5.157994172062905,
	0.6364662349676226,
	0.9245605920444033,
	17.3929453718779,
	0.08483802035152632,
}
// the exact log evidence (numpy), posterior means of β and E[log σ²]
@(private = "file")
_BS_SWISS_LZ :: -182.38946120344946
@(private = "file")
_BS_SWISS_MEAN := [7]f64 {
	65.44489469603707,
	-0.16575631533052437,
	-0.2430207499844619,
	-0.8667511497852138,
	0.10431936799552975,
	1.1188065087094514,
	3.806601014978166,
}
