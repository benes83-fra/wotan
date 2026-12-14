package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Bayesian meta-analysis and GLMs in wotan/bayes on real data:
//
// - bayes_meta: the eight schools and the BCG vaccine trials (log risk
//   ratios) under seven priors on τ (half-normal, half-Cauchy, half-t,
//   exponential, uniform, improper uniform, Jeffreys) with flat and normal
//   priors on μ, against 22-digit references (mpmath, integrals over τ
//   where wotan integrates over log τ, quantiles by root finding): the
//   summaries of τ, μ and a new study's effect, every study's shrunken
//   effect, densities and distribution functions, the evidence and the
//   Bayes factors. One study with a flat μ prior leaves τ's prior
//   unchanged.
// - bayes_glm_log_density: its gradient against central differences, and
//   its value against the stats package's densities, for five models.
// - laplace on the Challenger model: mode, covariance and evidence against
//   an exact Newton solution and quadrature.
// - bayes_glm (NUTS) against the exact posterior means and standard
//   deviations from quadrature, within 4.5 Monte Carlo standard errors:
//   Challenger's O-ring failures on temperature (logistic), Doll and Hill's
//   British doctors (Poisson with log person-years), the cars' stopping
//   distances (Gaussian), Dyestuff (Gaussian, batch intercepts) and cbpp
//   (binomial, herd intercepts); R-hat below 1.01.
// - the pointwise log likelihood feeds loo; ok = false for invalid input.
bayes_glm_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: meta-analysis and GLMs ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	worst :: proc(w: ^f64, where_: ^string, got, want: f64, name: string, floor := 1.0) {
		e := abs(got - want) / max(abs(want), floor)
		if math.is_nan(want) && math.is_nan(got) {e = 0}
		if math.is_nan(e) {e = math.inf_f64(1)}
		if e > w^ {w^, where_^ = e, name}
	}

	// 1. meta-analysis against 22-digit references
	{
		w, where_ := 0.0, ""
		for &c, ci in _BG_META {
			y, s := _bg_meta_data(c.data)
			m, ok := by.bayes_meta(y, s, c.tau_prior, c.mu_prior)
			if !ok {
				worst(&w, &where_, math.nan_f64(), 1, fmt.tprintf("case %d failed", ci))
				continue
			}
			defer by.bayes_meta_destroy(&m)
			sums := [3]by.Meta_Summary{m.tau, m.mu, m.prediction}
			for sm, t in sums {
				r := c.summaries[t]
				name := fmt.tprintf("case %d summary %d", ci, t)
				worst(&w, &where_, sm.mean, r.mean, name, r.sd)
				worst(&w, &where_, sm.sd, r.sd, name)
				worst(&w, &where_, sm.median, r.median, name, r.sd)
				worst(&w, &where_, sm.lower, r.lower, name, r.sd)
				worst(&w, &where_, sm.upper, r.upper, name, r.sd)
			}
			for i in 0 ..< m.k {
				worst(
					&w,
					&where_,
					m.theta_mean[i],
					c.theta_mean[i],
					fmt.tprintf("case %d theta %d", ci, i),
					c.theta_sd[i],
				)
				worst(
					&w,
					&where_,
					m.theta_sd[i],
					c.theta_sd[i],
					fmt.tprintf("case %d theta sd %d", ci, i),
				)
			}
			for pt, j in c.points {
				name := fmt.tprintf("case %d point %d", ci, j)
				worst(&w, &where_, by.bayes_meta_tau_pdf(m, pt.x), pt.v[0], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_tau_cdf(m, pt.x), pt.v[1], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_mu_pdf(m, pt.x), pt.v[2], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_mu_cdf(m, pt.x), pt.v[3], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_predictive_pdf(m, pt.x), pt.v[4], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_predictive_cdf(m, pt.x), pt.v[5], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_theta_pdf(m, 0, pt.x), pt.v[6], name, 1e-300)
				worst(&w, &where_, by.bayes_meta_theta_cdf(m, 0, pt.x), pt.v[7], name, 1e-300)
			}
			worst(&w, &where_, m.log_evidence, c.log_evidence, fmt.tprintf("case %d evidence", ci))
			worst(&w, &where_, m.log_bf_tau, c.log_bf_tau, fmt.tprintf("case %d bf tau", ci))
			worst(&w, &where_, m.log_bf_mu, c.log_bf_mu, fmt.tprintf("case %d bf mu", ci))
		}
		// one study with a flat μ prior: the data say nothing about τ
		one, ok1 := by.bayes_meta([]f64{0.3}, []f64{0.2}, {kind = .Half_Normal, scale = 0.5})
		defer by.bayes_meta_destroy(&one)
		w1 := 0.0
		for x in ([]f64{0.05, 0.3, 0.9}) {
			want := 2 * st.normal_cdf(st.Normal{0, 0.5}, x) - 1
			w1 = max(w1, abs(by.bayes_meta_tau_cdf(one, x) - want))
		}
		// the eight schools as sampled in bayes_samplers_test: μ ~ N(0, 5),
		// τ ~ half-Cauchy(0, 5); its 40-digit posterior means
		e8, ok8 := by.bayes_meta(
			_BG_SCHOOLS_Y[:],
			_BG_SCHOOLS_S[:],
			{kind = .Half_Cauchy, scale = 5},
			{0, 5},
		)
		defer by.bayes_meta_destroy(&e8)
		w8 := abs(e8.mu.mean - 4.396820713833003) / 4.396820713833003
		w8 = max(w8, abs(e8.tau.mean - 3.5977054840976637) / 3.5977054840976637)
		w8 = max(w8, abs(e8.theta_mean[0] - 6.211884204056291) / 6.211884204056291)
		expect(
			&passed,
			&total,
			w < 1e-10 && ok1 && w1 < 1e-12 && ok8 && w8 < 1e-12,
			fmt.tprintf(
				"bayes_meta: eight schools and BCG, %d prior combinations: τ, μ and prediction summaries, %s, densities, distribution functions, evidences and Bayes factors against 22-digit references (worst %.1e at %s); one study leaves τ's prior unchanged (%.1e); the eight-schools model of bayes_samplers_test: E[μ], E[τ], E[θ_1] = 40-digit quadrature (%.1e)",
				len(_BG_META),
				"shrunken study effects",
				w,
				where_,
				w1,
				w8,
			),
		)
	}

	// 2. the log density: gradient and constants
	{
		wg, wv := 0.0, 0.0
		for c in 0 ..< 5 {
			m, ok := _bg_model(c)
			if !ok {
				wg = math.inf_f64(1)
				continue
			}
			defer by.bayes_glm_model_destroy(&m)
			th := make([]f64, m.dim)
			g := make([]f64, m.dim)
			gn := make([]f64, m.dim)
			defer delete(th)
			defer delete(g)
			defer delete(gn)
			for trial in 0 ..< 3 {
				for &v in th {v = 0.6 * (rand.float64() - 0.5)}
				th[0] += _bg_center(c)
				lp := by.bayes_glm_log_density(th, g, &m)
				for j in 0 ..< m.dim {
					h := 1e-5 * max(1, abs(th[j]))
					keep := th[j]
					th[j] = keep + h
					a := by.bayes_glm_log_density(th, nil, &m)
					th[j] = keep - h
					b := by.bayes_glm_log_density(th, nil, &m)
					th[j] = keep
					gn[j] = (a - b) / (2 * h)
					wg = max(wg, abs(gn[j] - g[j]) / max(1, abs(g[j])))
				}
				// the value from the stats densities
				want := _bg_direct_log_density(&m, th)
				wv = max(wv, abs(lp - want) / max(1, abs(want)))
				_ = trial
			}
		}
		expect(
			&passed,
			&total,
			wg < 1e-6 && wv < 1e-12,
			fmt.tprintf(
				"bayes_glm_log_density: five models (logistic, Poisson with offset, Gaussian, Gaussian and binomial with group intercepts, Student-t and flat priors): gradient = central differences (worst %.1e), value = stats densities with every constant (worst %.1e)",
				wg,
				wv,
			),
		)
	}

	// 3. Laplace on the Challenger model
	{
		m, _ := _bg_model(0)
		defer by.bayes_glm_model_destroy(&m)
		lp, ok := by.laplace(by.bayes_glm_log_density, &m, m.dim, has_gradient = true)
		defer by.laplace_destroy(&lp)
		r := &_BG_GLM[0]
		w := 0.0
		for j in 0 ..< 2 {
			w = max(w, abs(lp.mode[j] - r.mode[j]) / math.sqrt(r.cov[j * 2 + j]))
			for l in 0 ..< 2 {
				w = max(
					w,
					abs(lp.cov[j * 2 + l] - r.cov[j * 2 + l]) /
					math.sqrt(r.cov[j * 2 + j] * r.cov[l * 2 + l]),
				)
			}
		}
		w = max(w, abs(lp.log_density - r.lp_mode))
		// Laplace's evidence against the exact one (quadrature): close, not equal
		gap := lp.log_evidence - r.log_evidence
		expect(
			&passed,
			&total,
			ok && w < 1e-6 && abs(gap) < 0.1,
			fmt.tprintf(
				"laplace on the Challenger model: mode, covariance and log density at the mode = Newton's exact solution (worst %.1e); Laplace evidence %.4f vs exact %.4f",
				w,
				lp.log_evidence,
				r.log_evidence,
			),
		)
	}

	// 4. NUTS against the exact posterior moments
	{
		names := [5]string{"Challenger", "British doctors", "cars", "Dyestuff", "cbpp"}
		worst_z, wz_where := 0.0, ""
		worst_rhat := 0.0
		divergences := 0
		all_ok := true
		p31_z := 0.0
		for c in 0 ..< 5 {
			x, y, p, fam, o := _bg_problem(c)
			defer _bg_problem_free(x, y, o)
			fit, ok := by.bayes_glm(x, y, p, fam, o)
			if !ok {
				all_ok = false
				continue
			}
			defer by.bayes_glm_destroy(&fit)
			r := &_BG_GLM[c]
			divergences += fit.sample.divergences
			for j in 0 ..< fit.q {
				s := fit.summary[j]
				z1 := abs(s.draws.mean - r.mean[j]) / s.mcse_mean
				z2 := abs(s.draws.sd - r.sd[j]) / s.mcse_sd
				if z1 > worst_z {worst_z, wz_where = z1, fmt.tprintf("%s mean %d", names[c], j)}
				if z2 > worst_z {worst_z, wz_where = z2, fmt.tprintf("%s sd %d", names[c], j)}
				worst_rhat = max(worst_rhat, s.rhat)
			}
			if c == 0 {
				// P(failure) at 31 °F, the launch temperature of 1986
				d := by.bayes_glm_mean(fit, []f64{31})
				defer delete(d)
				chains := make([][]f64, fit.sample.chains)
				defer delete(chains)
				for k in 0 ..< fit.sample.chains {chains[k] = d[k * fit.sample.draws:(k + 1) * fit.sample.draws]}
				s, _ := by.summarize_chains(chains)
				p31_z = abs(s.draws.mean - r.p31[0]) / s.mcse_mean
			}
		}
		expect(
			&passed,
			&total,
			all_ok && worst_z < 4.5 && p31_z < 4.5 && worst_rhat < 1.01 && divergences <= 5,
			fmt.tprintf(
				"bayes_glm (NUTS, 4 x 1000): Challenger, British doctors, cars, Dyestuff, cbpp: posterior means and sds of all parameters within %.2f MCSE of quadrature (at %s); P(failure at 31 °F) within %.2f MCSE; R-hat ≤ %.4f; %d divergences",
				worst_z,
				wz_where,
				p31_z,
				worst_rhat,
				divergences,
			),
		)
	}

	// 5. pointwise log likelihood, loo, predictions, invalid input
	{
		x, y, p, fam, o := _bg_problem(4) // cbpp
		defer _bg_problem_free(x, y, o)
		fit, ok := by.bayes_glm(x, y, p, fam, o)
		defer by.bayes_glm_destroy(&fit)
		// the log likelihood of draw 17 from the binomial pmf
		wl := 0.0
		d := fit.draws[17 * fit.q:18 * fit.q]
		for i in 0 ..< len(y) {
			eta := d[0] + d[fit.u_index + o.groups[i]]
			want := st.binomial_logpmf(
				st.Binomial{int(o.trials[i]), 1 / (1 + math.exp(-eta))},
				y[i],
			)
			wl = max(wl, abs(fit.log_lik[17 * len(y) + i] - want))
		}
		l, lok := by.loo(fit.log_lik, len(y))
		defer by.loo_destroy(&l)
		// a herd's own intercept against a new herd
		h, nh := by.bayes_glm_mean(fit, nil, 14), by.bayes_glm_mean(fit, nil, -1)
		defer delete(h)
		defer delete(nh)
		sh, _ := by.summarize_draws(h)
		sn, _ := by.summarize_draws(nh)

		bad := 0
		check :: proc(bad: ^int, ok: bool) {if ok {bad^ += 1}}
		glm_ok :: proc(x, y: []f64, p: int, fam: by.Glm_Family, o: by.Bayes_Glm_Options) -> bool {
			m, ok := by.bayes_glm_model(x, y, p, fam, o)
			by.bayes_glm_model_destroy(&m)
			return ok
		}
		yb := []f64{0, 1, 1, 0}
		xb := []f64{1, 2, 3, 4}
		check(&bad, glm_ok(xb, yb, 1, .Gamma, {}))
		check(&bad, glm_ok(xb[:3], yb, 1, .Binomial, {}))
		check(&bad, glm_ok(xb, []f64{0, 1, 2, 0}, 1, .Binomial, {}))
		check(&bad, glm_ok(xb, []f64{0, -1, 2, 0}, 1, .Poisson, {}))
		check(&bad, glm_ok([]f64{1, 1, 1, 1}, yb, 1, .Binomial, {}))
		check(&bad, glm_ok(xb, yb, 1, .Binomial, {groups = []int{0, 2, 2, 0}}))
		check(&bad, glm_ok(xb, yb, 1, .Binomial, {groups = []int{0, 1, -1, 0}}))
		check(&bad, glm_ok(xb, yb, 1, .Binomial, {prior = {kind = .Normal, scale = 0}}))
		check(
			&bad,
			glm_ok(
				xb,
				yb,
				1,
				.Binomial,
				{prior_tau = {kind = .Jeffreys}, groups = []int{0, 1, 1, 0}},
			),
		)
		check(&bad, glm_ok(xb, yb, 1, .Poisson, {trials = []f64{1, 1, 1, 1}}))
		check(&bad, glm_ok(xb, []f64{1, 1, 1, 1}, 1, .Gaussian, {}))
		meta_ok :: proc(y, s: []f64, tp: by.Scale_Prior, mp := by.Mu_Prior{}) -> bool {
			m, ok := by.bayes_meta(y, s, tp, mp)
			by.bayes_meta_destroy(&m)
			return ok
		}
		check(&bad, meta_ok([]f64{1, 2}, []f64{1, 1}, {kind = .Improper_Uniform}))
		check(&bad, meta_ok([]f64{1}, []f64{1}, {kind = .Jeffreys}))
		check(&bad, meta_ok([]f64{1, 2}, []f64{1, 0}, {kind = .Half_Normal, scale = 1}))
		check(&bad, meta_ok([]f64{1, 2}, []f64{1, 1}, {kind = .Half_Normal, scale = 0}))
		check(&bad, meta_ok([]f64{1, 2}, []f64{1, 1}, {kind = .Half_T, scale = 1}))
		check(&bad, meta_ok([]f64{1, 2}, []f64{1}, {kind = .Half_Normal, scale = 1}))
		check(&bad, meta_ok([]f64{1, 2}, []f64{1, 1}, {kind = .Half_Normal, scale = 1}, {0, -1}))
		// proper enough: flat τ with 2 studies and a normal μ prior, Jeffreys with 2
		good := meta_ok([]f64{1, 2}, []f64{1, 1}, {kind = .Improper_Uniform}, {0, 10})
		good = good && meta_ok([]f64{1, 2}, []f64{1, 1}, {kind = .Jeffreys})
		expect(
			&passed,
			&total,
			ok && wl < 1e-12 && lok && sn.sd > sh.sd && bad == 0 && good,
			fmt.tprintf(
				"cbpp: log_lik = binomial pmf (%.1e), loo elpd %.2f (p_loo %.1f); a new herd's incidence is less certain than herd 15's (sd %.3f vs %.3f); invalid input gives ok = false (%d accepted)",
				wl,
				l.elpd,
				l.p,
				sn.sd,
				sh.sd,
				bad,
			),
		)
	}

	fmt.printf("\nBayes meta-analysis and GLMs: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
_bg_meta_data :: proc(data: int) -> (y, s: []f64) {
	if data == 0 {return _BG_SCHOOLS_Y[:], _BG_SCHOOLS_S[:]}
	return _BG_BCG_Y[:], _BG_BCG_S[:]
}

// the five regression problems: 0 Challenger, 1 British doctors, 2 cars,
// 3 Dyestuff, 4 cbpp, with the default priors
@(private = "file")
_bg_problem :: proc(c: int) -> (x, y: []f64, p: int, fam: by.Glm_Family, o: by.Bayes_Glm_Options) {
	switch c {
	case 0:
		n := len(_BG_SHUTTLE)
		x, y = make([]f64, n), make([]f64, n)
		for r, i in _BG_SHUTTLE {x[i], y[i] = r[0], r[1]}
		return x, y, 1, .Binomial, {}
	case 1:
		n := len(_BG_BRESLOW)
		x, y = make([]f64, 2 * n), make([]f64, n)
		o.offset = make([]f64, n)
		for r, i in _BG_BRESLOW {
			x[2 * i], x[2 * i + 1] = r[1], (r[0] - 60) / 10
			y[i] = r[3]
			o.offset[i] = math.ln(r[2])
		}
		return x, y, 2, .Poisson, o
	case 2:
		n := len(_BG_CARS)
		x, y = make([]f64, n), make([]f64, n)
		for r, i in _BG_CARS {x[i], y[i] = r[0], r[1]}
		return x, y, 1, .Gaussian, {}
	case 3:
		n := len(_BG_DYESTUFF)
		y = make([]f64, n)
		o.groups = make([]int, n)
		for r, i in _BG_DYESTUFF {o.groups[i], y[i] = int(r[0]), r[1]}
		return nil, y, 0, .Gaussian, o
	case 4:
		n := len(_BG_CBPP)
		y = make([]f64, n)
		o.groups = make([]int, n)
		o.trials = make([]f64, n)
		for r, i in _BG_CBPP {o.groups[i], y[i], o.trials[i] = int(r[0]), r[1], r[2]}
		return nil, y, 0, .Binomial, o
	}
	return
}

@(private = "file")
_bg_problem_free :: proc(x, y: []f64, o: by.Bayes_Glm_Options) {
	delete(x)
	delete(y)
	delete(o.offset)
	delete(o.groups)
	delete(o.trials)
}

// models for the gradient check: the problems, with other priors
@(private = "file")
_bg_model :: proc(c: int) -> (m: by.Bayes_Glm_Model, ok: bool) {
	x, y, p, fam, o := _bg_problem(c)
	defer _bg_problem_free(x, y, o)
	switch c {
	case 1:
		o.prior = {
			kind  = .Student_T,
			df    = 3,
			loc   = 0.1,
			scale = 2,
		}
	case 2:
		o.prior = {
			kind = .Flat,
		}
		o.prior_sigma = {
			kind  = .Half_Cauchy,
			scale = 10,
		}
	case 3:
		o.prior_tau = {
			kind  = .Half_T,
			df    = 4,
			scale = 30,
		}
		o.prior_intercept = {
			kind  = .Student_T,
			df    = 1,
			loc   = 1500,
			scale = 100,
		}
	case 4:
		o.prior_tau = {
			kind  = .Half_Normal,
			scale = 1,
		}
	}
	return by.bayes_glm_model(x, y, p, fam, o)
}

// a sensible centre for the intercept of each model
@(private = "file")
_bg_center :: proc(c: int) -> f64 {
	switch c {
	case 1:
		return -5.6
	case 2:
		return 43
	case 3:
		return 1527
	case 4:
		return -2
	}
	return 0
}

// the log posterior density from the stats package's densities
@(private = "file")
_bg_direct_log_density :: proc(m: ^by.Bayes_Glm_Model, th: []f64) -> f64 {
	p, G := m.p, m.n_groups
	coef :: proc(c: by.Coef_Prior, def_scale, b: f64) -> f64 {
		#partial switch c.kind {
		case .Flat:
			return 0
		case .Default:
			return st.normal_logpdf(st.Normal{0, def_scale}, b)
		case .Normal:
			return st.normal_logpdf(st.Normal{c.loc, c.scale}, b)
		case .Student_T:
			return(
				st.student_t_logpdf(st.Student_T{c.df}, (b - c.loc) / c.scale) -
				math.ln(c.scale) \
			)
		}
		return 0
	}
	scale :: proc(s: by.Scale_Prior, v: f64) -> f64 {
		#partial switch s.kind {
		case .Half_Normal:
			return math.LN2 + st.normal_logpdf(st.Normal{0, s.scale}, v)
		case .Half_Cauchy:
			return math.LN2 + st.student_t_logpdf(st.Student_T{1}, v / s.scale) - math.ln(s.scale)
		case .Half_T:
			return(
				math.LN2 +
				st.student_t_logpdf(st.Student_T{s.df}, v / s.scale) -
				math.ln(s.scale) \
			)
		case .Exponential:
			return st.exponential_logpdf(st.Exponential{1 / s.scale}, v)
		}
		return 0
	}
	lp := coef(m.prior_intercept, 0, th[0])
	for j in 0 ..< p {lp += coef(m.prior, m.slope_scale[j], th[1 + j])}
	k := 1 + p
	sigma := 1.0
	if m.family == .Gaussian {
		sigma = math.exp(th[k])
		lp += scale(m.prior_sigma, sigma) + th[k]
		k += 1
	}
	tau := 0.0
	if G > 0 {
		tau = math.exp(th[k])
		lp += scale(m.prior_tau, tau) + th[k]
		k += 1
		for g in 0 ..< G {lp += st.normal_logpdf(st.STANDARD_NORMAL, th[k + g])}
	}
	for i in 0 ..< m.n {
		eta := th[0]
		for j in 0 ..< p {eta += th[1 + j] * m.x[i * p + j]}
		if m.offset != nil {eta += m.offset[i]}
		if G > 0 {eta += tau * th[k + m.groups[i]]}
		#partial switch m.family {
		case .Gaussian:
			lp += st.normal_logpdf(st.Normal{eta, sigma}, m.y[i])
		case .Binomial:
			t := int(m.trials[i]) if m.trials != nil else 1
			lp += st.binomial_logpmf(st.Binomial{t, 1 / (1 + math.exp(-eta))}, m.y[i])
		case .Poisson:
			lp += st.poisson_logpmf(st.Poisson{math.exp(eta)}, m.y[i])
		}
	}
	return lp
}

@(private = "file")
_Bg_Point :: struct {
	x: f64,
	v: [8]f64, // τ pdf, cdf; μ pdf, cdf; prediction pdf, cdf; θ_1 pdf, cdf
}

@(private = "file")
_Bg_Meta :: struct {
	data:                 int, // 0 eight schools, 1 BCG
	tau_prior:            by.Scale_Prior,
	mu_prior:             by.Mu_Prior,
	summaries:            [3]by.Meta_Summary, // τ, μ, prediction
	theta_mean, theta_sd: [13]f64,
	points:               [3]_Bg_Point,
	log_evidence:         f64,
	log_bf_tau:           f64,
	log_bf_mu:            f64,
}

@(private = "file")
_Bg_Glm :: struct {
	mean, sd:     [20]f64,
	p31:          [2]f64,
	mode:         [2]f64,
	cov:          [4]f64,
	lp_mode:      f64,
	log_evidence: f64,
}

// odinfmt: disable
// 22-digit references (mpmath)
@(private = "file")
_BG_META := [?]_Bg_Meta{
	{ // schools improper 0 0, mu [0, 0]
		data = 0, tau_prior = {kind = .Improper_Uniform, scale = 0.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 6.5754833467215965, sd = 5.650379336973565, median = 5.238514723140115, lower = 0.24269612069890534, upper = 20.752456128624807}, {mean = 7.932375018237783, sd = 5.1783947797227885, median = 7.891700247105554, lower = -2.090220382173314, upper = 18.21814307268633}, {mean = 7.932375018237783, sd = 10.098491985904188, median = 7.839853565378312, lower = -12.412834210433287, upper = 28.8603321078501}},
		theta_mean = {11.400260870444297, 7.894552283685993, 6.130746856933375, 7.644678624276224, 5.12642411193921, 6.138536242916732, 10.666983328144896, 8.456817827561537, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {8.341416237497297, 6.274835430203033, 7.765167387817734, 6.546261151438132, 6.357419744374223, 6.710294967695644, 6.78558662240166, 7.888198294004288, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.10281759342920899, 0.05147821228269925, 0.024352836771441375, 0.06679588739975287, 0.027175072704462663, 0.1598765317194675, 0.01807027231852359, 0.05790123519374928}}, {5.0, {0.08258707980223991, 0.48052251091552695, 0.0688505218392001, 0.27336061854811783, 0.052159823926242396, 0.3386157305626973, 0.04690432252592232, 0.2013387414115415}}, {12.0, {0.028516707976746793, 0.8582673041651709, 0.05575070714210069, 0.8005470794365547, 0.04430743705863455, 0.7234167649806273, 0.05195604003958387, 0.5978135189400676}}},
		log_evidence = math.QNAN_F64, log_bf_tau = math.QNAN_F64, log_bf_mu = math.QNAN_F64,
	},
	{ // schools half_cauchy 25 0, mu [0, 0]
		data = 0, tau_prior = {kind = .Half_Cauchy, scale = 25.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 5.8977374767005495, sd = 4.863994413865945, median = 4.783715837156587, lower = 0.22194300993708185, upper = 18.03256966056243}, {mean = 7.905489118683203, sd = 4.962038236115201, median = 7.872549608987264, lower = -1.7453802162357792, upper = 17.76452215260241}, {mean = 7.905489118683203, sd = 9.11392190326791, median = 7.8264844597464265, lower = -10.531175956740352, upper = 26.857544410073647}},
		theta_mean = {10.940775511531294, 7.880730888506185, 6.345605385409111, 7.656817664998027, 5.370789322756669, 6.310170662320483, 10.376688282774772, 8.362335231169084, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {7.872982132074029, 6.089763532068605, 7.375262242071288, 6.33083346476776, 6.165174730684626, 6.4736619246998846, 6.55039140304935, 7.483487214723548, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.11238678269724976, 0.05628427537796449, 0.024030214144494782, 0.06219342924647042, 0.027465891659410945, 0.14900987265171414, 0.018566621944913504, 0.05779738585980028}}, {5.0, {0.0868360896385029, 0.5189997623669663, 0.07006473032998983, 0.2704161592950237, 0.05415573009807271, 0.3328100302613219, 0.04895838286997903, 0.20681029298879247}}, {12.0, {0.025343964597415784, 0.893319411702743, 0.056181235843420115, 0.8071858699501991, 0.04569228607782307, 0.7329034431560734, 0.053261845445304455, 0.6187731054971545}}},
		log_evidence = math.QNAN_F64, log_bf_tau = -1.4870726888173968, log_bf_mu = math.QNAN_F64,
	},
	{ // schools half_normal 10 0, mu [0, 0]
		data = 0, tau_prior = {kind = .Half_Normal, scale = 10.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 4.844143183202833, sd = 3.7480967074450744, median = 4.049045746433169, lower = 0.1885377417469654, upper = 13.986082723424373}, {mean = 7.859631516340852, sd = 4.672591963805638, median = 7.838602190673367, lower = -1.2699280030108742, upper = 17.118243280283984}, {mean = 7.859631516340852, sd = 7.703704807944819, median = 7.803005126934503, lower = -7.716067068174822, upper = 23.8225525165855}},
		theta_mean = {10.17981297399924, 7.853941848823499, 6.6915617417044855, 7.6747347355047495, 5.800529648128662, 6.602834685846692, 9.867544806418598, 8.20609169030089, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {7.045415794254574, 5.753216421941327, 6.695204511186531, 5.941416434737368, 5.806979686693941, 6.044851713085922, 6.11265053666983, 6.780491612988648, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.13218662028591677, 0.06623774831174638, 0.023404649272700404, 0.05526879617999853, 0.027787740440599736, 0.12986039152093254, 0.01941568462000061, 0.05720409135045048}}, {5.0, {0.09381844541721322, 0.5951169448824329, 0.07204926532025474, 0.26588424285850737, 0.05776446284596155, 0.3222977449360886, 0.05276980615246602, 0.21638213551513388}}, {12.0, {0.01786776754408811, 0.9488189815273984, 0.05671929057147033, 0.8181859290505924, 0.04809446868793451, 0.7502011152211326, 0.05545084254959967, 0.6566089081376841}}},
		log_evidence = math.QNAN_F64, log_bf_tau = -0.5081090595645312, log_bf_mu = math.QNAN_F64,
	},
	{ // schools jeffreys 0 0, mu [0, 0]
		data = 0, tau_prior = {kind = .Jeffreys, scale = 0.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 8.227780182908791, sd = 5.246192107925219, median = 7.216898916256612, lower = 1.3210994451297489, upper = 21.11486277863562}, {mean = 8.009037947307156, sd = 5.437305887697586, median = 7.969767773859011, lower = -2.583990871680095, upper = 18.848875602120653}, {mean = 8.009037947307156, sd = 11.170639806560514, median = 7.921568855486701, lower = -14.620550768376091, upper = 31.11698245042523}},
		theta_mean = {12.57045505654433, 7.955629856757115, 5.637973830126748, 7.628741169063638, 4.3445134876828, 5.653822465823881, 11.582857260462896, 8.698310451995846, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {8.987000910597292, 6.811217881942233, 8.545024134339341, 7.142764550301128, 6.747929424213578, 7.279931971570407, 7.220949566943044, 8.739131672365442, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.014483120067843438, 0.00362884847394202, 0.025556341422901696, 0.07543325018233334, 0.028062208289047267, 0.19605534887605894, 0.016852843020434147, 0.061996848979115185}}, {5.0, {0.09413982712574566, 0.29431504994268753, 0.06577719034612249, 0.2792146509336662, 0.04466796154063926, 0.3611231873240771, 0.03836043034222683, 0.18445661942357722}}, {12.0, {0.04183492367159609, 0.8098418907811856, 0.055629083423063226, 0.7833858873943117, 0.04024661259483046, 0.6867389354594517, 0.049257728653703384, 0.5223067746786689}}},
		log_evidence = math.QNAN_F64, log_bf_tau = math.QNAN_F64, log_bf_mu = math.QNAN_F64,
	},
	{ // schools uniform 50 0, mu [0, 0]
		data = 0, tau_prior = {kind = .Uniform, scale = 50.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 6.556006475848425, sd = 5.551571211397702, median = 5.236291477213108, lower = 0.24260896697736273, upper = 20.678854193967698}, {mean = 7.932097559511376, sd = 5.161794638954794, median = 7.8916349032089546, lower = -2.079771647895284, upper = 18.20598649115489}, {mean = 7.932097559511376, sd = 10.022239655951592, median = 7.839820225165776, lower = -12.37287728187099, upper = 28.8183847025415}},
		theta_mean = {11.394728292932193, 7.8945072207213025, 6.133732767682357, 7.64488916790952, 5.128543216231208, 6.140286681102988, 10.664445197739147, 8.45564793177229, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {8.333216418515034, 6.273171143619838, 7.759402388628531, 6.54420735044904, 6.355335638153093, 6.707722488747957, 6.782901798215265, 7.882557955418793, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.10285451742344714, 0.051496699208431716, 0.024355377188697153, 0.06669394931163018, 0.027182567303063686, 0.15977307584676778, 0.018074829291396532, 0.057909218598986956}}, {5.0, {0.08261673858686089, 0.4806950768143443, 0.0688686446689016, 0.2733039408326641, 0.05217627460825926, 0.33856623158369176, 0.046917952741422936, 0.20138680998280273}}, {12.0, {0.028526948935768553, 0.8585755262888061, 0.05576410394904665, 0.8006329881417984, 0.04432106691318368, 0.7234894683933607, 0.05196882936465111, 0.5979725095938465}}},
		log_evidence = math.QNAN_F64, log_bf_tau = -1.639606442762089, log_bf_mu = math.QNAN_F64,
	},
	{ // schools half_t 10 3, mu [0, 0]
		data = 0, tau_prior = {kind = .Half_T, scale = 10.0, df = 3.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 4.836957373711382, sd = 3.8892961749626487, median = 3.9682613055877307, lower = 0.18386687274368368, upper = 14.4559148104473}, {mean = 7.858587341953619, sd = 4.685998199965539, median = 7.836618935067132, lower = -1.28638273930901, upper = 17.13828267450904}, {mean = 7.858587341953619, sd = 7.7769763084222046, median = 7.800921755934551, lower = -7.767889630392593, upper = 23.885621784182753}},
		theta_mean = {10.172644393228172, 7.851755294927031, 6.690773135850742, 7.673783473478973, 5.816525068098821, 6.609173198664225, 9.849504873347154, 8.204539298033835, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {7.069755314871722, 5.7421264273349655, 6.699412109359043, 5.930660964025144, 5.803393172222692, 6.038262616738038, 6.111400900909101, 6.782266104803429, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.1354897733147416, 0.06791176692901262, 0.023372695788838167, 0.055417351066368394, 0.027682897035069817, 0.12904327971324892, 0.01942593846980166, 0.0569285280847657}}, {5.0, {0.09288605155189585, 0.6033040948032882, 0.07206843336577816, 0.2659572838753634, 0.057972389657165266, 0.32165432589642073, 0.053040172109985795, 0.2166994185797421}}, {12.0, {0.01718456574305417, 0.9453970059767146, 0.056653004912355844, 0.8183141198516378, 0.04816504305823777, 0.7512641727939702, 0.05544420482814544, 0.6585940897961677}}},
		log_evidence = math.QNAN_F64, log_bf_tau = -0.6151567981996673, log_bf_mu = math.QNAN_F64,
	},
	{ // schools exponential 10 0, mu [0, 0]
		data = 0, tau_prior = {kind = .Exponential, scale = 10.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 4.436063850829617, sd = 3.838849945367126, median = 3.4576729720956965, lower = 0.14285781921048848, upper = 14.181852495368512}, {mean = 7.840562584456669, sd = 4.6246544636318925, median = 7.8198764522331325, lower = -1.1810430086301094, upper = 16.98873926940053}, {mean = 7.840562584456669, sd = 7.470131210338468, median = 7.786522578218408, lower = -7.058739319868263, upper = 23.137063777645483}},
		theta_mean = {9.907918414663664, 7.835597400438459, 6.798329323376357, 7.675992036228237, 6.007214952152148, 6.722349591908561, 9.627474601100458, 8.149624355785472, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {6.844986993862692, 5.593110797077171, 6.47558971169585, 5.765182894989616, 5.668744853568144, 5.870544854906562, 5.956616941003964, 6.546658076017314, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.1673265392878444, 0.08590671341208946, 0.023084052559890003, 0.05361650325897207, 0.02726634150568988, 0.12001355501005259, 0.019669115922087293, 0.0555413729983748}}, {5.0, {0.08569924339899676, 0.6526230192487067, 0.07277446957835036, 0.26472980695789716, 0.05992868780229748, 0.31566141187036073, 0.05534323032781771, 0.22073621120628267}}, {12.0, {0.014694612175794639, 0.9514173109614132, 0.05660803340040779, 0.8222339435810399, 0.04910434056860974, 0.7609188056332397, 0.05589967941236388, 0.6778325834178335}}},
		log_evidence = math.QNAN_F64, log_bf_tau = -0.5668002210826596, log_bf_mu = math.QNAN_F64,
	},
	{ // schools half_normal 10 0, mu [0, 100]
		data = 0, tau_prior = {kind = .Half_Normal, scale = 10.0, df = 0.0}, mu_prior = {0.0, 100.0},
		summaries = {{mean = 4.842303936560481, sd = 3.7466668331441064, median = 4.047496415818675, lower = 0.18846325698581887, upper = 13.980713912359532}, {mean = 7.842331620355652, sd = 4.666262322339969, median = 7.822110629948867, lower = -1.2772179585345047, upper = 17.085970488771732}, {mean = 7.842331620355652, sd = 7.698014278598139, median = 7.7874994456026965, lower = -7.728524052618843, upper = 23.78771810377812}},
		theta_mean = {10.1640507637049, 7.841286503628202, 6.6775220566032685, 7.6616987048959775, 5.789313504461057, 6.590319596494948, 9.853957420212016, 8.190775604429556, 0.0, 0.0, 0.0, 0.0, 0.0},
		theta_sd = {7.040877074878406, 5.750308368358919, 6.691725648418714, 5.938324861105413, 5.80403620844519, 6.0417882554545566, 6.109761317718893, 6.7762494916867055, 0.0, 0.0, 0.0, 0.0, 0.0},
		points = {{0.5, {0.13223842398427083, 0.06626385518174145, 0.023502205221752677, 0.05548088506021789, 0.02786235361717778, 0.13019147352460234, 0.019478658739780316, 0.05738664254081913}}, {5.0, {0.09382674365919136, 0.595294623453705, 0.07226010595818519, 0.266855603301816, 0.057875478035226705, 0.32308560294942706, 0.05289368918515995, 0.21701579748747327}}, {12.0, {0.017849797169913584, 0.9488997617605547, 0.056547808079870025, 0.819424007107091, 0.04800950664807031, 0.7511238864714439, 0.05538805236104298, 0.6575570634880217}}},
		log_evidence = -33.3875805740182, log_bf_tau = -0.5085042399068861, log_bf_mu = -1.5919592213032716,
	},
	{ // bcg half_normal 0.5 0, mu [0, 0]
		data = 1, tau_prior = {kind = .Half_Normal, scale = 0.5, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 0.5719096716201079, sd = 0.14300494897966912, median = 0.5537537972576367, lower = 0.34550381997737606, upper = 0.9018950855879757}, {mean = -0.7118600081818193, sd = 0.18732706041281175, median = -0.7091508231255456, lower = -1.0911968742049218, upper = -0.3469996735734457}, {mean = -0.7118600081818193, sd = 0.6185648838143034, median = -0.7084404417688308, lower = -1.9581103830786635, upper = 0.5172474268243834}},
		theta_mean = {-0.7966257197130238, -1.2404628717981763, -0.9836021681573294, -1.3921422458920873, -0.2921595583377091, -0.7841274393410248, -1.2335940563724785, 0.00175238139059041, -0.5085546260588748, -1.2366620736197742, -0.3550730553254645, -0.2784137243474396, -0.1545149487908582},
		theta_sd = {0.4090794128874568, 0.36523264604118044, 0.4415957026243656, 0.13923089148304735, 0.21182808242474527, 0.08219933602010326, 0.38192988177826726, 0.06272855754083188, 0.21929849620844927, 0.24987296010659152, 0.10945457437156544, 0.4742590212369736, 0.24658281264330267},
		points = {{0.1, {5.2438631987274564e-11, 1.808323536313223e-13, 0.001358486158900176, 0.9998884736864475, 0.24203184881883552, 0.9133477332038256, 0.08435586341075939, 0.9859199797067407}}, {0.3, {0.2140065670535133, 0.005192381916074953, 0.00011941676000442845, 0.9999898830168266, 0.14490076216851197, 0.951415144919069, 0.026604938495513146, 0.9960813668340138}}, {0.8, {0.6655466301363969, 0.9306890012078892, 3.8518156690130333e-07, 0.9999999644503781, 0.03285480404206531, 0.9898435886012419, 0.0007140288223589579, 0.9999167026558047}}},
		log_evidence = math.QNAN_F64, log_bf_tau = 57.80347671870433, log_bf_mu = math.QNAN_F64,
	},
	{ // bcg half_cauchy 1 0, mu [0, 4]
		data = 1, tau_prior = {kind = .Half_Cauchy, scale = 1.0, df = 0.0}, mu_prior = {0.0, 4.0},
		summaries = {{mean = 0.6149268788266037, sd = 0.17266278037647445, median = 0.5884061836498572, lower = 0.35737523209365213, upper = 1.0259418085435066}, {mean = -0.7132709035744081, sd = 0.19956606432971588, median = -0.7104857471002574, lower = -1.1177519045424256, upper = -0.3234958327220026}, {mean = -0.7132709035744081, sd = 0.6691592606120127, median = -0.7097864686837392, lower = -2.0633895963453086, upper = 0.6197372988356213}},
		theta_mean = {-0.8027391690298623, -1.2653854496923036, -1.0039889718141053, -1.3971140811882095, -0.2854701173312389, -0.7843591418985032, -1.2604579758650691, 0.0027929212739901924, -0.5051805470416718, -1.2486913889573594, -0.3535315269723373, -0.24408177074562465, -0.14266271854411766},
		theta_sd = {0.42085708263996197, 0.3733926812127657, 0.4568110414106836, 0.13953704332802766, 0.2133910628477585, 0.08229022494711587, 0.3914122823618213, 0.06275925712134199, 0.2210684817525963, 0.25220824976599165, 0.10966611593537542, 0.4950133574686863, 0.24904452098512897},
		points = {{0.1, {3.432715012329855e-11, 1.183148401069321e-13, 0.003184852466831864, 0.9996722767565485, 0.25115131062233154, 0.8999032259605656, 0.09058812924213525, 0.9842043322544339}}, {0.3, {0.15164394236656517, 0.003634898314417709, 0.0004530218885576233, 0.9999491474308996, 0.15825669066065207, 0.9403140374132652, 0.030157520133338424, 0.9953511049179239}}, {0.8, {0.9377362177564579, 0.8677129545535294, 6.744504931542054e-06, 0.9999990494298958, 0.042327359712751644, 0.9848754585172036, 0.0009637672503927544, 0.9998819992639284}}},
		log_evidence = -17.50779291137497, log_bf_tau = 57.31439193177827, log_bf_mu = 2.4169764007416528,
	},
	{ // bcg improper 0 0, mu [0, 0]
		data = 1, tau_prior = {kind = .Improper_Uniform, scale = 0.0, df = 0.0}, mu_prior = {0.0, 0.0},
		summaries = {{mean = 0.6452829275370278, sd = 0.19193376389627023, median = 0.6136949692553294, lower = 0.3665804374683115, upper = 1.1074494354319007}, {mean = -0.7170830789630284, sd = 0.20880889821942253, median = -0.7140162914074534, lower = -1.1411255125504272, upper = -0.3092285238208801}, {mean = -0.7170830789630284, sd = 0.7048615341113142, median = -0.7132925193908861, lower = -2.141020485799061, upper = 0.6882730903071711}},
		theta_mean = {-0.8079442622790136, -1.2824997046766144, -1.0189134724662687, -1.4003818399590686, -0.281516177837643, -0.7845512638797377, -1.278981419526565, 0.003419646959768191, -0.5033603257490996, -1.2567936239851718, -0.3526426773697131, -0.2224276077619777, -0.13548729798826364},
		theta_sd = {0.4284874095875714, 0.37825972987829115, 0.4665648064557621, 0.1396867674915032, 0.21433692852528993, 0.08234749076061074, 0.39710984261455184, 0.06277490625778215, 0.2221836817607715, 0.2535523034752265, 0.10979546272565274, 0.5080991692153686, 0.2504800307732075},
		points = {{0.1, {2.443726316595206e-11, 8.416247000285424e-14, 0.00474460613521292, 0.9994576744294174, 0.25501006424864797, 0.8914682214769101, 0.09406286910239774, 0.9831748836870384}}, {0.3, {0.11703491120310264, 0.0027747629765953207, 0.0008111663999380212, 0.9998975857741186, 0.16550389457298542, 0.9330489948797658, 0.03229137486787321, 0.9948920395861093}}, {0.8, {1.093429403743688, 0.8215024275052127, 1.914166074426099e-05, 0.9999968896846608, 0.04841750262188561, 0.9812641081336176, 0.0011329271412597241, 0.9998577782546058}}},
		log_evidence = math.QNAN_F64, log_bf_tau = math.QNAN_F64, log_bf_mu = math.QNAN_F64,
	},
}
// exact posterior moments by quadrature (float64): natural parameters
@(private = "file")
_BG_GLM := [5]_Bg_Glm{
	{ // shuttle
		mean = {16.401570122363495, -0.25194134461678125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		sd = {7.370029788839868, 0.10783760857029473, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		p31 = {0.9852630063201679, 0.06392661028525565}, mode = {-1.0264830131196159, -0.21118994783306627}, cov = {0.2944015408299731, 0.013188617359295217, 0.01318861735929518, 0.009273445916959413}, lp_mode = -12.159704301016102, log_evidence = -13.236972808074093,
	},
	{ // breslow
		mean = {-5.611978559594756, 0.40686807153591964, 0.8354766587931718, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		sd = {0.10002472331377922, 0.10717888491541357, 0.029030497672055833, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
	},
	{ // cars
		mean = {-17.505088354675475, 3.927603139913993, 15.689249893783206, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		sd = {6.927728074630921, 0.4259202579828913, 1.6410277059447016, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
	},
	{ // dyestuff
		mean = {1527.5000000000002, 52.15786485009648, 46.46603627553357, -16.385856040197996, 0.36413013422662155, 26.581499798543323, -21.483677919370706, 52.798869462860075, -41.87496543606151, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		sd = {22.72109835504828, 8.134380500527637, 22.3515689571822, 27.75075827998143, 27.395286066568367, 28.321450420051878, 28.00368308405, 30.888894056743666, 29.64083425883497, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
	},
	{ // cbpp
		mean = {-2.029961727295568, 0.8951550971096917, 0.6225010602511998, -0.3489804474407158, 0.31147940421887105, -0.06935922066490678, -0.32793848537126424, -0.6578528394007177, 0.9819261676046599, 1.1747705788420446, -0.4194125511109523, -0.783988390109804, -0.23842181549321925, -0.15056971865544463, -0.9944191530926235, 1.3779294897825394, -0.7553963505733176, 0.0, 0.0, 0.0},
		sd = {0.2654931392913742, 0.2268487086756189, 0.42949221089764716, 0.45881397163486004, 0.3848087279421596, 0.4994153211353633, 0.43838119677072124, 0.47577751345578106, 0.4138054206455832, 0.42668491530728986, 0.5714852492944311, 0.4725982408909709, 0.3981645192151731, 0.534392111423128, 0.5004255075796309, 0.45765533146242365, 0.5067432932781698, 0.0, 0.0, 0.0},
	},
}
// the eight schools (Rubin 1981): estimated coaching effects and standard errors
@(private = "file")
_BG_SCHOOLS_Y := [8]f64{28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0}
@(private = "file")
_BG_SCHOOLS_S := [8]f64{15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0}
// BCG vaccine trials (metafor's dat.bcg): log risk ratios and standard errors
@(private = "file")
_BG_BCG_Y := [13]f64{-0.8893113339202054, -1.5853886572014306, -1.348073148299693, -1.4415511900213054, -0.2175473222112957, -0.786115585818864, -1.6208982235983924, 0.011952333523841173, -0.4694176487381487, -1.3713448034727846, -0.33935882833839015, 0.4459134005713783, -0.017313948216879493}
@(private = "file")
_BG_BCG_S := [13]f64{0.5706003548929507, 0.44111350171825825, 0.644490469571091, 0.14145681992130169, 0.2262966463950159, 0.08310005087789513, 0.4722470196542432, 0.06294107798423641, 0.2375588568402554, 0.27023100046632126, 0.11141011610962319, 0.7297299810204818, 0.26721650339001574}
// R's SpaceShuttle (vcd): launch temperature (°F), O-ring failure; the flight without data left out
@(private = "file")
_BG_SHUTTLE := [23][2]f64{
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
// boot's breslow (Doll and Hill): age, smoker, person-years, coronary deaths
@(private = "file")
_BG_BRESLOW := [10][4]f64{
	{40.0, 0.0, 18790.0, 2.0},
	{50.0, 0.0, 10673.0, 12.0},
	{60.0, 0.0, 5710.0, 28.0},
	{70.0, 0.0, 2585.0, 28.0},
	{80.0, 0.0, 1462.0, 31.0},
	{40.0, 1.0, 52407.0, 32.0},
	{50.0, 1.0, 43248.0, 104.0},
	{60.0, 1.0, 28612.0, 206.0},
	{70.0, 1.0, 12663.0, 186.0},
	{80.0, 1.0, 5317.0, 102.0},
}
// R's cars: speed (mph), stopping distance (ft)
@(private = "file")
_BG_CARS := [50][2]f64{
	{4.0, 2.0},
	{4.0, 10.0},
	{7.0, 4.0},
	{7.0, 22.0},
	{8.0, 16.0},
	{9.0, 10.0},
	{10.0, 18.0},
	{10.0, 26.0},
	{10.0, 34.0},
	{11.0, 17.0},
	{11.0, 28.0},
	{12.0, 14.0},
	{12.0, 20.0},
	{12.0, 24.0},
	{12.0, 28.0},
	{13.0, 26.0},
	{13.0, 34.0},
	{13.0, 34.0},
	{13.0, 46.0},
	{14.0, 26.0},
	{14.0, 36.0},
	{14.0, 60.0},
	{14.0, 80.0},
	{15.0, 20.0},
	{15.0, 26.0},
	{15.0, 54.0},
	{16.0, 32.0},
	{16.0, 40.0},
	{17.0, 32.0},
	{17.0, 40.0},
	{17.0, 50.0},
	{18.0, 42.0},
	{18.0, 56.0},
	{18.0, 76.0},
	{18.0, 84.0},
	{19.0, 36.0},
	{19.0, 46.0},
	{19.0, 68.0},
	{20.0, 32.0},
	{20.0, 48.0},
	{20.0, 52.0},
	{20.0, 56.0},
	{20.0, 64.0},
	{22.0, 66.0},
	{23.0, 54.0},
	{24.0, 70.0},
	{24.0, 92.0},
	{24.0, 93.0},
	{24.0, 120.0},
	{25.0, 85.0},
}
// lme4's Dyestuff: batch (0-5), yield
@(private = "file")
_BG_DYESTUFF := [30][2]f64{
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
// lme4's cbpp: herd (0-14), incidence, size, period
@(private = "file")
_BG_CBPP := [56][4]f64{
	{0.0, 2.0, 14.0, 1.0},
	{0.0, 3.0, 12.0, 2.0},
	{0.0, 4.0, 9.0, 3.0},
	{0.0, 0.0, 5.0, 4.0},
	{1.0, 3.0, 22.0, 1.0},
	{1.0, 1.0, 18.0, 2.0},
	{1.0, 1.0, 21.0, 3.0},
	{2.0, 8.0, 22.0, 1.0},
	{2.0, 2.0, 16.0, 2.0},
	{2.0, 0.0, 16.0, 3.0},
	{2.0, 2.0, 20.0, 4.0},
	{3.0, 2.0, 10.0, 1.0},
	{3.0, 0.0, 10.0, 2.0},
	{3.0, 2.0, 9.0, 3.0},
	{3.0, 0.0, 6.0, 4.0},
	{4.0, 5.0, 18.0, 1.0},
	{4.0, 0.0, 25.0, 2.0},
	{4.0, 0.0, 24.0, 3.0},
	{4.0, 1.0, 4.0, 4.0},
	{5.0, 3.0, 17.0, 1.0},
	{5.0, 0.0, 17.0, 2.0},
	{5.0, 0.0, 18.0, 3.0},
	{5.0, 1.0, 20.0, 4.0},
	{6.0, 8.0, 16.0, 1.0},
	{6.0, 1.0, 10.0, 2.0},
	{6.0, 3.0, 9.0, 3.0},
	{6.0, 0.0, 5.0, 4.0},
	{7.0, 12.0, 34.0, 1.0},
	{8.0, 2.0, 9.0, 1.0},
	{8.0, 0.0, 6.0, 2.0},
	{8.0, 0.0, 8.0, 3.0},
	{8.0, 0.0, 6.0, 4.0},
	{9.0, 1.0, 22.0, 1.0},
	{9.0, 1.0, 22.0, 2.0},
	{9.0, 0.0, 18.0, 3.0},
	{9.0, 2.0, 22.0, 4.0},
	{10.0, 0.0, 25.0, 1.0},
	{10.0, 5.0, 27.0, 2.0},
	{10.0, 3.0, 22.0, 3.0},
	{10.0, 1.0, 22.0, 4.0},
	{11.0, 2.0, 10.0, 1.0},
	{11.0, 1.0, 8.0, 2.0},
	{11.0, 0.0, 6.0, 3.0},
	{11.0, 0.0, 5.0, 4.0},
	{12.0, 1.0, 21.0, 1.0},
	{12.0, 2.0, 24.0, 2.0},
	{12.0, 0.0, 19.0, 3.0},
	{12.0, 0.0, 23.0, 4.0},
	{13.0, 11.0, 19.0, 1.0},
	{13.0, 0.0, 2.0, 2.0},
	{13.0, 0.0, 3.0, 3.0},
	{13.0, 0.0, 2.0, 4.0},
	{14.0, 1.0, 19.0, 1.0},
	{14.0, 1.0, 15.0, 2.0},
	{14.0, 1.0, 15.0, 3.0},
	{14.0, 0.0, 15.0, 4.0},
}
// odinfmt: enable
