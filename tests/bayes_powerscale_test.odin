package tests

import by "../wotan/bayes"
import pl "../wotan/plot"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:os"

// Prior and likelihood sensitivity by power-scaling (bayes/powerscale.odin)
// on real data: the Nile's flow after the first Aswan dam (1899-1970) with
// priors from the years before (1871-1898), and MASS UScrime for bayes_glm.
//
// - powerscale_sensitivity against ArviZ 0.20's psens (_powerscale_sens,
//   _cjs_dist, PSIS) on the same draws: a normal mean with known σ and three
//   priors (lattice draws from the exact posterior), and a normal mean and
//   variance under a normal-inverse-gamma prior (quasi-random draws);
// - against the exact sensitivity: the power-scaled posteriors of the
//   normal mean are normal, and the CJS distances of their distribution
//   functions were integrated numerically over the draws' range; the
//   power-scaled means and standard deviations of powerscale_sequence
//   against their closed forms;
// - the diagnoses: a prior-data conflict for the precise prior from the
//   years before the dam, none for weak priors;
// - bayes_glm_log_prior against the stats package's densities on random
//   parameters of four models (group-level slopes with LKJ, Student t,
//   ordinal, horseshoe), and bayes_glm_powerscale on a fit;
// - powerscale_png writes its file; ok = false for invalid input.
bayes_powerscale_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: power-scaling sensitivity ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	before := _BPS_NILE[:28]
	after := _BPS_NILE[28:]
	n := len(after)
	mb, sb := _bps_mean_sd(before)
	ybar, sa := _bps_mean_sd(after)
	S :: 4000

	// draws of the known-σ model for prior k: lattice of the exact posterior
	known :: proc(after: []f64, ybar, sa, m0, s0: f64, th, lp, ll: []f64) -> (M, sd: f64) {
		n := f64(len(after))
		P := 1 / (s0 * s0) + n / (sa * sa)
		M = (m0 / (s0 * s0) + n * ybar / (sa * sa)) / P
		sd = 1 / math.sqrt(P)
		for i in 0 ..< len(th) {
			th[i] = M + sd * st.normal_ppf(st.Normal{0, 1}, (f64(i) + 0.5) / f64(len(th)))
			lp[i] = st.normal_logpdf(st.Normal{m0, s0}, th[i])
			ll[i] = 0
			for y in after {ll[i] += st.normal_logpdf(st.Normal{th[i], sa}, y)}
		}
		return
	}
	th := make([]f64, S)
	lp := make([]f64, S)
	ll := make([]f64, S)
	defer {delete(th); delete(lp); delete(ll)}
	priors := [3][2]f64{{mb, sb / math.sqrt(28.0)}, {mb, sb}, {1000, 500}}

	// 1. against ArviZ
	{
		worst := 0.0
		all_ok := true
		for pr, k in priors {
			known(after, ybar, sa, pr[0], pr[1], th, lp, ll)
			r, ok := by.powerscale_sensitivity(
				th,
				1,
				lp,
				ll,
				{lower_alpha = 1 / 1.01, upper_alpha = 1.01},
			)
			if !ok {all_ok = false; continue}
			worst = max(
				worst,
				abs(r.prior[0] - _BPS_KNOWN[k][2]),
				abs(r.likelihood[0] - _BPS_KNOWN[k][3]),
			)
			by.powerscale_sensitivity_destroy(&r)
		}
		// normal-inverse-gamma: (μ, σ) with pointwise log likelihoods
		X := make([]f64, 2 * S)
		lpn := make([]f64, S)
		llp := make([]f64, S * n)
		defer {delete(X); delete(lpn); delete(llp)}
		_bps_nig(after, mb, sb, X, lpn, llp)
		r, ok := by.powerscale_sensitivity(
			X,
			2,
			lpn,
			llp,
			{lower_alpha = 1 / 1.01, upper_alpha = 1.01},
		)
		if ok {
			for j in 0 ..< 2 {worst = max(worst, abs(r.prior[j] - _BPS_NIG[0][j]), abs(r.likelihood[j] - _BPS_NIG[1][j]))}
			by.powerscale_sensitivity_destroy(&r)
		}
		expect(
			&passed,
			&total,
			all_ok && ok && worst < 1e-9,
			fmt.tprintf(
				"powerscale_sensitivity against ArviZ 0.20's psens: normal mean (3 priors) and normal-inverse-gamma (μ, σ), 4000 draws each: worst %.1e",
				worst,
			),
		)
	}

	// 2. against the exact sensitivity and the closed-form power-scaled posteriors
	{
		worst_rel, worst_m, worst_s := 0.0, 0.0, 0.0
		all_ok := true
		for pr, k in priors {
			m0, s0 := pr[0], pr[1]
			known(after, ybar, sa, m0, s0, th, lp, ll)
			r, ok := by.powerscale_sensitivity(th, 1, lp, ll)
			q, qok := by.powerscale_sequence(th, 1, lp, ll)
			if !ok || !qok {all_ok = false; continue}
			worst_rel = max(
				worst_rel,
				abs(r.prior[0] - _BPS_KNOWN[k][4]) / (_BPS_KNOWN[k][4] + 1e-3),
			)
			worst_rel = max(
				worst_rel,
				abs(r.likelihood[0] - _BPS_KNOWN[k][5]) / (_BPS_KNOWN[k][5] + 1e-3),
			)
			for alpha, a in q.alphas {
				for c in 0 ..< 2 {
					ap := alpha if c == 0 else 1
					al := alpha if c == 1 else 1
					P := ap / (s0 * s0) + al * f64(n) / (sa * sa)
					Ma := (ap * m0 / (s0 * s0) + al * f64(n) * ybar / (sa * sa)) / P
					sA := 1 / math.sqrt(P)
					worst_m = max(worst_m, abs(q.mean[c][a] - Ma) / sA)
					worst_s = max(worst_s, abs(q.sd[c][a] / sA - 1))
				}
			}
			by.powerscale_sensitivity_destroy(&r)
			by.powerscale_sequence_destroy(&q)
		}
		expect(
			&passed,
			&total,
			all_ok && worst_rel < 5e-3 && worst_m < 5e-3 && worst_s < 1e-2,
			fmt.tprintf(
				"against the exact power-scaled posteriors (normal mean, 3 priors, 4000 lattice draws): sensitivities within %.1e relative; powerscale_sequence's means within %.1e sd and sds within %.1e, α 0.8 .. 1.25",
				worst_rel,
				worst_m,
				worst_s,
			),
		)
	}

	// 3. the diagnoses
	{
		d: [3]by.Powerscale_Diagnosis
		vals: [3][2]f64
		for pr, k in priors {
			known(after, ybar, sa, pr[0], pr[1], th, lp, ll)
			r, _ := by.powerscale_sensitivity(th, 1, lp, ll)
			d[k], vals[k] = r.diagnosis[0], {r.prior[0], r.likelihood[0]}
			by.powerscale_sensitivity_destroy(&r)
		}
		// a weak likelihood: a precise prior that agrees with the data, N(850, 5²), and two years of data
		known(after[:2], 0.5 * (after[0] + after[1]), sa, 850, 5, th, lp, ll)
		r, _ := by.powerscale_sensitivity(th, 1, lp, ll)
		weak := r.diagnosis[0]
		wv := [2]f64{r.prior[0], r.likelihood[0]}
		by.powerscale_sensitivity_destroy(&r)
		expect(
			&passed,
			&total,
			d[0] == .Prior_Data_Conflict &&
			d[1] == .None &&
			d[2] == .None &&
			weak == .Strong_Prior_Weak_Likelihood,
			fmt.tprintf(
				"diagnoses: N(1098, 26²) prior-data conflict (%.3f, %.3f); N(1098, 135²) none (%.3f, %.3f); N(1000, 500²) none (%.3f, %.3f); N(850, 5²) and 2 years strong prior, weak likelihood (%.3f, %.3f)",
				vals[0][0],
				vals[0][1],
				vals[1][0],
				vals[1][1],
				vals[2][0],
				vals[2][1],
				wv[0],
				wv[1],
			),
		)
	}

	// 4. bayes_glm_log_prior against the stats densities; bayes_glm_powerscale
	{
		p :: 15
		y := _BPS_USY[:]
		south := make([]int, 47)
		ycls := make([]f64, 47)
		defer {delete(south); delete(ycls)}
		for i in 0 ..< 47 {
			south[i] = int(_BPS_USX[i * p + 1])
			ycls[i] = 0 if y[i] < 6.6 else (1 if y[i] < 7.0 else 2)
		}
		terms := []by.Glm_Group_Term{{groups = south, slopes = {3}}}
		cases := [4]struct {
			family: by.Glm_Family,
			y:      []f64,
			o:      by.Bayes_Glm_Options,
		} {
			{.Gaussian, y, {terms = terms, lkj = 2}},
			{
				.Student_T,
				y,
				{
					prior = {kind = .Student_T, scale = 2.5, df = 3},
					prior_intercept = {kind = .Normal, loc = 5, scale = 2},
				},
			},
			{.Ordinal, ycls, {}},
			{.Gaussian, y, {prior = {kind = .Horseshoe, scale = 0.01}}},
		}
		worst := 0.0
		all_ok := true
		for c in cases {
			m, ok := by.bayes_glm_model(_BPS_USX[:], c.y, p, c.family, c.o)
			if !ok {all_ok = false; continue}
			x := make([]f64, m.dim)
			for _ in 0 ..< 20 {
				for &v in x {v = 0.7 * rand.norm_float64()}
				worst = max(worst, abs(by.bayes_glm_log_prior(&m, x) - _bps_ref_log_prior(&m, x)))
			}
			delete(x)
			by.bayes_glm_model_destroy(&m)
		}
		// a fit: the wrapper equals the generic call, and σ is data-dominated
		rand.reset(7)
		fit, fok := by.bayes_glm(
			_BPS_USX[:],
			y,
			p,
			.Gaussian,
			{sample = {chains = 2, draws = 500, warmup = 500}},
		)
		same, sigma_lik := false, 0.0
		if fok {
			r1, ok1 := by.bayes_glm_powerscale(&fit)
			lps := by.bayes_glm_log_priors(&fit)
			r2, ok2 := by.powerscale_sensitivity(fit.draws, fit.q, lps, fit.log_lik)
			same = ok1 && ok2
			for j in 0 ..< fit.q {same = same && r1.prior[j] == r2.prior[j] && r1.likelihood[j] == r2.likelihood[j]}
			sigma_lik = r1.likelihood[fit.sigma_index]
			by.powerscale_sensitivity_destroy(&r1)
			by.powerscale_sensitivity_destroy(&r2)
			delete(lps)
			by.bayes_glm_destroy(&fit)
		}
		expect(
			&passed,
			&total,
			all_ok && worst < 1e-10 && same && sigma_lik > 0.2,
			fmt.tprintf(
				"bayes_glm_log_prior: 4 models x 20 random parameters within %.1e of the stats densities; bayes_glm_powerscale on a UScrime fit (σ's likelihood sensitivity %.2f)",
				worst,
				sigma_lik,
			),
		)
	}

	// 5. the plot and invalid input
	{
		os.make_directory("plots")
		known(after, ybar, sa, mb, sb / math.sqrt(28.0), th, lp, ll)
		q, _ := by.powerscale_sequence(th, 1, lp, ll)
		png := pl.powerscale_png(
			q.alphas,
			{q.q05[0], q.median[0], q.q95[0], q.k_hat[0]},
			{q.q05[1], q.median[1], q.q95[1], q.k_hat[1]},
			"plots/bayes_powerscale.png",
			q.k_threshold,
		)
		bad_png :=
			!pl.powerscale_png(
				q.alphas,
				{q.q05[0][:3], q.median[0], q.q95[0], nil},
				{},
				"plots/x.png",
			) &&
			!pl.powerscale_png(q.alphas, {}, {}, "plots/x.png")
		by.powerscale_sequence_destroy(&q)

		uniform := make([]f64, S)
		defer delete(uniform)
		for &v in uniform {v = 1}
		cjs_ok :=
			by.cjs_distance(th, uniform) < 1e-6 &&
			math.is_nan(by.cjs_distance(th[:10], uniform)) &&
			by.cjs_distance([]f64{2, 2, 2}, []f64{1, 2, 3}) == 0
		constant := make([]f64, S)
		defer delete(constant)
		r, rok := by.powerscale_sensitivity(th, 1, nil, constant)
		partial :=
			rok &&
			math.is_nan(r.prior[0]) &&
			math.is_nan(r.likelihood[0]) &&
			r.diagnosis[0] == .None
		by.powerscale_sensitivity_destroy(&r)
		_, b1 := by.powerscale_sensitivity(th, 1, lp[:10], ll)
		_, b2 := by.powerscale_sensitivity(th, 3, lp, ll)
		_, b3 := by.powerscale_sensitivity(th, 1, nil, nil)
		_, b4 := by.powerscale_sensitivity(th, 1, lp, ll, {lower_alpha = 1.2})
		lp[5] = math.inf_f64(-1)
		_, b5 := by.powerscale_sensitivity(th, 1, lp, ll)
		_, b6 := by.powerscale_sequence(th, 1, nil, ll, lower_alpha = 1.5)
		_, _, b7 := by.powerscale_weights(ll, 0)
		expect(
			&passed,
			&total,
			png && bad_png && cjs_ok && partial && !b1 && !b2 && !b3 && !b4 && !b5 && !b6 && !b7,
			"powerscale_png writes its file; cjs_distance 0 for equal weights (to rounding) and constant draws; NaN for a missing or constant component; ok = false for invalid input",
		)
	}

	fmt.printf("bayes_powerscale_test: %d/%d passed\n", passed, total)
}

@(private = "file")
_bps_mean_sd :: proc(x: []f64) -> (m, sd: f64) {
	for v in x {m += v}
	m /= f64(len(x))
	for v in x {sd += (v - m) * (v - m)}
	return m, math.sqrt(sd / f64(len(x) - 1))
}

// the normal-inverse-gamma posterior of the years after the dam, with the
// reference posterior of the years before as its prior: (μ, σ) by the R2
// quasi-random sequence, the log prior of (μ, σ²) and the pointwise log
// likelihood
@(private = "file")
_bps_nig :: proc(after: []f64, mb, sb: f64, X, lp, ll: []f64) {
	n := len(after)
	ybar, sa := _bps_mean_sd(after)
	m0, k0, a0 := mb, 28.0, 27.0 / 2
	b0 := 27.0 / 2 * sb * sb
	kn := k0 + f64(n)
	mn := (k0 * m0 + f64(n) * ybar) / kn
	an := a0 + f64(n) / 2
	bn := b0 + 0.5 * sa * sa * f64(n - 1) + k0 * f64(n) * (ybar - m0) * (ybar - m0) / (2 * kn)
	g1, g2 := 0.7548776662466927, 0.5698402909980532
	S := len(lp)
	for s in 0 ..< S {
		u1 := math.mod(0.5 + f64(s) * g1, 1.0)
		u2 := math.mod(0.5 + f64(s) * g2, 1.0)
		s2 := st.inverse_gamma_ppf(st.Inverse_Gamma{an, bn}, u1)
		mu := mn + math.sqrt(s2 / kn) * st.normal_ppf(st.Normal{0, 1}, u2)
		X[2 * s], X[2 * s + 1] = mu, math.sqrt(s2)
		lp[s] =
			st.normal_logpdf(st.Normal{m0, math.sqrt(s2 / k0)}, mu) +
			st.inverse_gamma_logpdf(st.Inverse_Gamma{a0, b0}, s2)
		for y, i in after {ll[s * n + i] = st.normal_logpdf(st.Normal{mu, math.sqrt(s2)}, y)}
	}
}

// the log prior of a bayes_glm model's top-level parameters from the stats
// package's densities, transforming x independently
@(private = "file")
_bps_ref_log_prior :: proc(m: ^by.Bayes_Glm_Model, x: []f64) -> f64 {
	coef :: proc(c: by.Coef_Prior, scale, b: f64) -> f64 {
		#partial switch c.kind {
		case .Normal:
			return st.normal_logpdf(st.Normal{c.loc, c.scale}, b)
		case .Default:
			return st.normal_logpdf(st.Normal{c.loc, scale}, b)
		case .Student_T:
			return(
				st.student_t_logpdf(st.Student_T{c.df}, (b - c.loc) / c.scale) -
				math.ln(c.scale) \
			)
		}
		return 0
	}
	scale_lp :: proc(p: by.Scale_Prior, v: f64) -> f64 {
		#partial switch p.kind {
		case .Half_Normal:
			return math.LN2 + st.normal_logpdf(st.Normal{0, p.scale}, v)
		case .Half_Cauchy:
			return math.LN2 + st.cauchy_logpdf(st.Cauchy{0, p.scale}, v)
		case .Half_T:
			return(
				math.LN2 +
				st.student_t_logpdf(st.Student_T{p.df}, v / p.scale) -
				math.ln(p.scale) \
			)
		case .Exponential:
			return st.exponential_logpdf(st.Exponential{1 / p.scale}, v)
		case .Gamma:
			return st.gamma_logpdf(st.Gamma{p.df, p.scale}, v)
		case .Inverse_Gamma:
			return st.inverse_gamma_logpdf(st.Inverse_Gamma{p.df, p.scale}, v)
		}
		return math.nan_f64()
	}
	lp := 0.0
	if m.family == .Ordinal {
		c := x[0]
		lp += st.log_gamma(f64(m.n_icpt + 1))
		for k in 0 ..< m.n_icpt {
			if k > 0 {c += math.exp(x[k])}
			lp += coef(m.prior_intercept, 0, c)
		}
	} else {
		lp += coef(m.prior_intercept, 0, x[0])
	}
	b, p := m.slope_first, m.p
	if m.prior.kind == .Horseshoe {
		h := m.prior
		lp += scale_lp({kind = .Half_T, scale = h.scale, df = h.global_df}, math.exp(x[b + 2 * p]))
		lp += st.inverse_gamma_logpdf(
			st.Inverse_Gamma{0.5 * h.slab_df, 0.5 * h.slab_df * h.slab_scale * h.slab_scale},
			math.exp(x[b + 2 * p + 1]),
		)
	} else {
		for j in 0 ..< p {lp += coef(m.prior, m.slope_scale[j], x[b + j])}
	}
	if m.aux_first >= 0 {
		gs := m.family == .Gaussian || m.family == .Student_T
		lp += scale_lp(m.prior_sigma if gs else m.prior_aux, math.exp(x[m.aux_first]))
	}
	if m.nu_first >= 0 {lp += scale_lp(m.prior_df, math.exp(x[m.nu_first]))}
	for t in m.terms {
		for a in 0 ..< t.d {lp += scale_lp(m.prior_tau, math.exp(x[t.first + a]))}
		if t.d == 2 {
			// LKJ(η) for d = 2: r has density (1 - r²)^(η-1) / (2^(2η-1) B(η, η))
			r := math.tanh(x[t.first + 2])
			eta := m.lkj
			lp += (eta - 1) * math.ln(1 - r * r) - (2 * eta - 1) * math.LN2 - st.log_beta(eta, eta)
		}
	}
	return lp
}

// R's Nile: annual flow at Aswan, 1871-1970
@(private = "file")
_BPS_NILE := [100]f64 {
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
// MASS UScrime: the 15 predictors (raw), 47 x 15, and the log crime rate
@(private = "file")
_BPS_USX := [705]f64 {
	151.0,
	1.0,
	91.0,
	58.0,
	56.0,
	510.0,
	950.0,
	33.0,
	301.0,
	108.0,
	41.0,
	394.0,
	261.0,
	0.084602,
	26.2011,
	143.0,
	0.0,
	113.0,
	103.0,
	95.0,
	583.0,
	1012.0,
	13.0,
	102.0,
	96.0,
	36.0,
	557.0,
	194.0,
	0.029599,
	25.2999,
	142.0,
	1.0,
	89.0,
	45.0,
	44.0,
	533.0,
	969.0,
	18.0,
	219.0,
	94.0,
	33.0,
	318.0,
	250.0,
	0.083401,
	24.3006,
	136.0,
	0.0,
	121.0,
	149.0,
	141.0,
	577.0,
	994.0,
	157.0,
	80.0,
	102.0,
	39.0,
	673.0,
	167.0,
	0.015801,
	29.9012,
	141.0,
	0.0,
	121.0,
	109.0,
	101.0,
	591.0,
	985.0,
	18.0,
	30.0,
	91.0,
	20.0,
	578.0,
	174.0,
	0.041399,
	21.2998,
	121.0,
	0.0,
	110.0,
	118.0,
	115.0,
	547.0,
	964.0,
	25.0,
	44.0,
	84.0,
	29.0,
	689.0,
	126.0,
	0.034201,
	20.9995,
	127.0,
	1.0,
	111.0,
	82.0,
	79.0,
	519.0,
	982.0,
	4.0,
	139.0,
	97.0,
	38.0,
	620.0,
	168.0,
	0.0421,
	20.6993,
	131.0,
	1.0,
	109.0,
	115.0,
	109.0,
	542.0,
	969.0,
	50.0,
	179.0,
	79.0,
	35.0,
	472.0,
	206.0,
	0.040099,
	24.5988,
	157.0,
	1.0,
	90.0,
	65.0,
	62.0,
	553.0,
	955.0,
	39.0,
	286.0,
	81.0,
	28.0,
	421.0,
	239.0,
	0.071697,
	29.4001,
	140.0,
	0.0,
	118.0,
	71.0,
	68.0,
	632.0,
	1029.0,
	7.0,
	15.0,
	100.0,
	24.0,
	526.0,
	174.0,
	0.044498,
	19.5994,
	124.0,
	0.0,
	105.0,
	121.0,
	116.0,
	580.0,
	966.0,
	101.0,
	106.0,
	77.0,
	35.0,
	657.0,
	170.0,
	0.016201,
	41.6,
	134.0,
	0.0,
	108.0,
	75.0,
	71.0,
	595.0,
	972.0,
	47.0,
	59.0,
	83.0,
	31.0,
	580.0,
	172.0,
	0.031201,
	34.2984,
	128.0,
	0.0,
	113.0,
	67.0,
	60.0,
	624.0,
	972.0,
	28.0,
	10.0,
	77.0,
	25.0,
	507.0,
	206.0,
	0.045302,
	36.2993,
	135.0,
	0.0,
	117.0,
	62.0,
	61.0,
	595.0,
	986.0,
	22.0,
	46.0,
	77.0,
	27.0,
	529.0,
	190.0,
	0.0532,
	21.501,
	152.0,
	1.0,
	87.0,
	57.0,
	53.0,
	530.0,
	986.0,
	30.0,
	72.0,
	92.0,
	43.0,
	405.0,
	264.0,
	0.0691,
	22.7008,
	142.0,
	1.0,
	88.0,
	81.0,
	77.0,
	497.0,
	956.0,
	33.0,
	321.0,
	116.0,
	47.0,
	427.0,
	247.0,
	0.052099,
	26.0991,
	143.0,
	0.0,
	110.0,
	66.0,
	63.0,
	537.0,
	977.0,
	10.0,
	6.0,
	114.0,
	35.0,
	487.0,
	166.0,
	0.076299,
	19.1002,
	135.0,
	1.0,
	104.0,
	123.0,
	115.0,
	537.0,
	978.0,
	31.0,
	170.0,
	89.0,
	34.0,
	631.0,
	165.0,
	0.119804,
	18.1996,
	130.0,
	0.0,
	116.0,
	128.0,
	128.0,
	536.0,
	934.0,
	51.0,
	24.0,
	78.0,
	34.0,
	627.0,
	135.0,
	0.019099,
	24.9008,
	125.0,
	0.0,
	108.0,
	113.0,
	105.0,
	567.0,
	985.0,
	78.0,
	94.0,
	130.0,
	58.0,
	626.0,
	166.0,
	0.034801,
	26.401,
	126.0,
	0.0,
	108.0,
	74.0,
	67.0,
	602.0,
	984.0,
	34.0,
	12.0,
	102.0,
	33.0,
	557.0,
	195.0,
	0.0228,
	37.5998,
	157.0,
	1.0,
	89.0,
	47.0,
	44.0,
	512.0,
	962.0,
	22.0,
	423.0,
	97.0,
	34.0,
	288.0,
	276.0,
	0.089502,
	37.0994,
	132.0,
	0.0,
	96.0,
	87.0,
	83.0,
	564.0,
	953.0,
	43.0,
	92.0,
	83.0,
	32.0,
	513.0,
	227.0,
	0.0307,
	25.1989,
	131.0,
	0.0,
	116.0,
	78.0,
	73.0,
	574.0,
	1038.0,
	7.0,
	36.0,
	142.0,
	42.0,
	540.0,
	176.0,
	0.041598,
	17.6,
	130.0,
	0.0,
	116.0,
	63.0,
	57.0,
	641.0,
	984.0,
	14.0,
	26.0,
	70.0,
	21.0,
	486.0,
	196.0,
	0.069197,
	21.9003,
	131.0,
	0.0,
	121.0,
	160.0,
	143.0,
	631.0,
	1071.0,
	3.0,
	77.0,
	102.0,
	41.0,
	674.0,
	152.0,
	0.041698,
	22.1005,
	135.0,
	0.0,
	109.0,
	69.0,
	71.0,
	540.0,
	965.0,
	6.0,
	4.0,
	80.0,
	22.0,
	564.0,
	139.0,
	0.036099,
	28.4999,
	152.0,
	0.0,
	112.0,
	82.0,
	76.0,
	571.0,
	1018.0,
	10.0,
	79.0,
	103.0,
	28.0,
	537.0,
	215.0,
	0.038201,
	25.8006,
	119.0,
	0.0,
	107.0,
	166.0,
	157.0,
	521.0,
	938.0,
	168.0,
	89.0,
	92.0,
	36.0,
	637.0,
	154.0,
	0.0234,
	36.7009,
	166.0,
	1.0,
	89.0,
	58.0,
	54.0,
	521.0,
	973.0,
	46.0,
	254.0,
	72.0,
	26.0,
	396.0,
	237.0,
	0.075298,
	28.3011,
	140.0,
	0.0,
	93.0,
	55.0,
	54.0,
	535.0,
	1045.0,
	6.0,
	20.0,
	135.0,
	40.0,
	453.0,
	200.0,
	0.041999,
	21.7998,
	125.0,
	0.0,
	109.0,
	90.0,
	81.0,
	586.0,
	964.0,
	97.0,
	82.0,
	105.0,
	43.0,
	617.0,
	163.0,
	0.042698,
	30.9014,
	147.0,
	1.0,
	104.0,
	63.0,
	64.0,
	560.0,
	972.0,
	23.0,
	95.0,
	76.0,
	24.0,
	462.0,
	233.0,
	0.049499,
	25.5005,
	126.0,
	0.0,
	118.0,
	97.0,
	97.0,
	542.0,
	990.0,
	18.0,
	21.0,
	102.0,
	35.0,
	589.0,
	166.0,
	0.040799,
	21.6997,
	123.0,
	0.0,
	102.0,
	97.0,
	87.0,
	526.0,
	948.0,
	113.0,
	76.0,
	124.0,
	50.0,
	572.0,
	158.0,
	0.0207,
	37.4011,
	150.0,
	0.0,
	100.0,
	109.0,
	98.0,
	531.0,
	964.0,
	9.0,
	24.0,
	87.0,
	38.0,
	559.0,
	153.0,
	0.0069,
	44.0004,
	177.0,
	1.0,
	87.0,
	58.0,
	56.0,
	638.0,
	974.0,
	24.0,
	349.0,
	76.0,
	28.0,
	382.0,
	254.0,
	0.045198,
	31.6995,
	133.0,
	0.0,
	104.0,
	51.0,
	47.0,
	599.0,
	1024.0,
	7.0,
	40.0,
	99.0,
	27.0,
	425.0,
	225.0,
	0.053998,
	16.6999,
	149.0,
	1.0,
	88.0,
	61.0,
	54.0,
	515.0,
	953.0,
	36.0,
	165.0,
	86.0,
	35.0,
	395.0,
	251.0,
	0.047099,
	27.3004,
	145.0,
	1.0,
	104.0,
	82.0,
	74.0,
	560.0,
	981.0,
	96.0,
	126.0,
	88.0,
	31.0,
	488.0,
	228.0,
	0.038801,
	29.3004,
	148.0,
	0.0,
	122.0,
	72.0,
	66.0,
	601.0,
	998.0,
	9.0,
	19.0,
	84.0,
	20.0,
	590.0,
	144.0,
	0.0251,
	30.0001,
	141.0,
	0.0,
	109.0,
	56.0,
	54.0,
	523.0,
	968.0,
	4.0,
	2.0,
	107.0,
	37.0,
	489.0,
	170.0,
	0.088904,
	12.1996,
	162.0,
	1.0,
	99.0,
	75.0,
	70.0,
	522.0,
	996.0,
	40.0,
	208.0,
	73.0,
	27.0,
	496.0,
	224.0,
	0.054902,
	31.9989,
	136.0,
	0.0,
	121.0,
	95.0,
	96.0,
	574.0,
	1012.0,
	29.0,
	36.0,
	111.0,
	37.0,
	622.0,
	162.0,
	0.0281,
	30.0001,
	139.0,
	1.0,
	88.0,
	46.0,
	41.0,
	480.0,
	968.0,
	19.0,
	49.0,
	135.0,
	53.0,
	457.0,
	249.0,
	0.056202,
	32.5996,
	126.0,
	0.0,
	104.0,
	106.0,
	97.0,
	599.0,
	989.0,
	40.0,
	24.0,
	78.0,
	25.0,
	593.0,
	171.0,
	0.046598,
	16.6999,
	130.0,
	0.0,
	121.0,
	90.0,
	91.0,
	623.0,
	1049.0,
	3.0,
	22.0,
	113.0,
	40.0,
	588.0,
	160.0,
	0.052802,
	16.0997,
}
@(private = "file")
_BPS_USY := [47]f64 {
	6.673297967767654,
	7.399398083331354,
	6.359573868672378,
	7.585281078639126,
	7.1180162044653335,
	6.525029657843462,
	6.870053411798126,
	7.349230824613334,
	6.752270376141742,
	6.558197802812269,
	7.422971251049421,
	6.744059186311348,
	6.236369590203704,
	6.498282149476434,
	6.682108597449809,
	6.852242569051878,
	6.289715570908998,
	6.834108738813838,
	6.620073206530356,
	7.110696122978827,
	6.60934924316738,
	6.0844994130751715,
	7.103322062526113,
	6.875232087276577,
	6.259581464064923,
	7.597396320212795,
	5.834810737062605,
	7.103322062526113,
	6.949856455000773,
	6.54534966033442,
	5.921578419643816,
	6.625392368007956,
	6.977281341630747,
	6.827629234502852,
	6.481577129276431,
	7.148345743900068,
	6.7226297948554485,
	6.338594078203183,
	6.716594773520978,
	7.048386408721883,
	6.779921907472252,
	6.295266001439646,
	6.71295620067707,
	6.937314081223682,
	6.12029741895095,
	6.230481447578482,
	6.744059186311348,
}
// normal mean, known σ: m0, s0, ArviZ psens (prior, likelihood; lower α = 1/1.01),
// the exact sensitivity (prior, likelihood; α = 0.99, 1.01) over the draws' range
@(private = "file")
_BPS_KNOWN := [3][6]f64 {
	{
		1097.75,
		25.511882541154247,
		0.5450872105319169,
		0.5711210542343327,
		0.5442143647005403,
		0.5701120928125853,
	},
	{
		1097.75,
		134.99619336196938,
		0.02932333769552468,
		0.09963720144717159,
		0.029278273487874366,
		0.09939136928050027,
	},
	{
		1000.0,
		500.0,
		0.001332739613351577,
		0.0813595812931139,
		0.0013306230673162528,
		0.08120092833180848,
	},
}
// normal-inverse-gamma: ArviZ psens of (μ, σ) for the prior and the likelihood
@(private = "file")
_BPS_NIG := [2][2]f64 {
	{0.43048998039918224, 0.19141796098671618},
	{0.4452318182771927, 0.30525583499967585},
}
