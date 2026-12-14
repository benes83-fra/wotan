package bayes

import w "../core"
import st "../stats"
import "core:math"
import "core:mem"

// Bayesian generalized linear models, sampled by NUTS with the analytic
// gradient, in the spirit of R's rstanarm (stan_glm, and stan_glmer with
// one group-level intercept):
//
//     η_i = α + Σ_j β_j x_ij + u_g(i) + offset_i,   y_i ~ family(η_i)
//
// with the canonical links: Gaussian (identity, noise σ), binomial (logit,
// with trials) and Poisson (log, with an offset such as log exposure).
// With groups, each group g has its own intercept u_g ~ N(0, τ²), sampled
// non-centred (u_g = τ z_g) so that small τ does not trap the sampler.
//
// The priors are on the intercept at the centred predictors (its value at
// the predictors' means), on every slope, on σ and on τ. The defaults are
// weakly informative and scaled to the data, as rstanarm's: an intercept
// N(ȳ, (2.5 s_y)²) (Gaussian) or N(0, 2.5²), slopes N(0, (2.5 s_y /
// sd(x_j))²) and σ, τ exponential with mean s_y, where s_y = sd(y) for the
// Gaussian family and 1 otherwise. (rstanarm's own prior for τ differs.)

// A prior on a coefficient
Coef_Prior_Kind :: enum {
	Default, // the weakly informative default above
	Normal, // N(loc, scale²)
	Student_T, // loc + scale t_df; df = 1 is the Cauchy (Gelman et al. 2008: Cauchy(0, 2.5) for logistic slopes)
	Flat, // improper uniform
}

Coef_Prior :: struct {
	kind:           Coef_Prior_Kind,
	loc, scale, df: f64,
}

// The model's options. A Scale_Prior with scale 0 (the zero value) is the
// default exponential prior.
Bayes_Glm_Options :: struct {
	trials:          []f64, // binomial: trials per row (nil = 1, y in {0, 1}); y counts successes
	offset:          []f64, // added to η (nil = 0); log exposure for Poisson rates
	groups:          []int, // the group 0 .. G-1 of every row (nil = none): a group-level intercept
	prior:           Coef_Prior, // every slope
	prior_intercept: Coef_Prior,
	prior_sigma:     Scale_Prior, // Gaussian
	prior_tau:       Scale_Prior, // with groups
	sample:          Sample_Options, // chains, warmup, draws, ...; has_gradient is set
}

// The model as a log density for sample, laplace, bridge_sampling and loo.
// The parameters, all unconstrained: the intercept at the centred
// predictors, the p slopes, log σ (Gaussian), log τ and the G standardized
// group effects z_g (with groups). Free with bayes_glm_model_destroy.
Bayes_Glm_Model :: struct {
	n, p, dim:              int,
	family:                 st.Family,
	x:                      []f64, // centred, n x p
	x_mean:                 []f64,
	y, trials, offset:      []f64,
	groups:                 []int,
	n_groups:               int,
	prior, prior_intercept: Coef_Prior, // resolved: no Default
	slope_scale:            []f64, // per slope, for the default
	prior_sigma, prior_tau: Scale_Prior,
	log_const:              f64, // the likelihood's constant: log binomial coefficients, -log y!, -n/2 log 2π
	allocator:              mem.Allocator,
}

bayes_glm_model_destroy :: proc(m: ^Bayes_Glm_Model) {
	a := m.allocator
	delete(m.x, a)
	delete(m.x_mean, a)
	delete(m.y, a)
	delete(m.trials, a)
	delete(m.offset, a)
	delete(m.groups, a)
	delete(m.slope_scale, a)
	m^ = {}
}

// Builds the model of y on the n x p row-major predictors x (without the
// intercept column; p may be 0). ok = false for a family other than
// Gaussian, Binomial and Poisson, sizes that do not match, values not
// finite, y outside the family's support (binomial: 0 ≤ y ≤ trials;
// Poisson: y ≥ 0), a constant predictor, group indices outside 0 .. G-1 or
// a group without rows, or a prior parameter out of range.
bayes_glm_model :: proc(
	x: []f64,
	y: []f64,
	p: int,
	family: st.Family,
	options := Bayes_Glm_Options{},
	allocator := context.allocator,
) -> (
	m: Bayes_Glm_Model,
	ok: bool,
) {
	o := options
	n := len(y)
	if n < 1 || p < 0 || len(x) != n * p {return}
	if family != .Gaussian && family != .Binomial && family != .Poisson {return}
	if o.trials != nil && (family != .Binomial || len(o.trials) != n) {return}
	if o.offset != nil && len(o.offset) != n {return}
	if o.groups != nil && len(o.groups) != n {return}
	for v in x {if !_finite1(v) {return}}
	for v in o.offset {if !_finite1(v) {return}}
	for v, i in y {
		if !_finite1(v) {return}
		switch family {
		case .Binomial:
			t := o.trials[i] if o.trials != nil else 1
			if !(t > 0) || !_finite1(t) || !(v >= 0 && v <= t) {return}
		case .Poisson:
			if !(v >= 0) {return}
		case .Gaussian, .Gamma, .Inverse_Gaussian, .Negative_Binomial:
		}
	}
	G := 0
	if o.groups != nil {
		for g in o.groups {
			if g < 0 || g >= n {return}
			G = max(G, g + 1)
		}
		w.TEMP_GUARD()
		seen := make([]bool, G, context.temp_allocator)
		for g in o.groups {seen[g] = true}
		for s in seen {if !s {return}}
	}
	ym, ss, _ := _mean_ss(y)
	sy := 1.0
	if family == .Gaussian {
		if n < 2 || !(ss > 0) {return}
		sy = math.sqrt(ss / f64(n - 1))
	}
	// priors
	coef_ok :: proc(c: Coef_Prior) -> bool {
		switch c.kind {
		case .Default, .Flat:
			return true
		case .Normal:
			return c.scale > 0 && _finite1(c.scale) && _finite1(c.loc)
		case .Student_T:
			return(
				c.scale > 0 &&
				_finite1(c.scale) &&
				_finite1(c.loc) &&
				c.df > 0 &&
				_finite1(c.df) \
			)
		}
		return false
	}
	if !coef_ok(o.prior) || !coef_ok(o.prior_intercept) {return}
	scale_prior :: proc(s: Scale_Prior, sy: f64) -> (Scale_Prior, bool) {
		if s.scale == 0 && s.kind != .Improper_Uniform && s.kind != .Jeffreys {
			return {kind = .Exponential, scale = sy}, true
		}
		return s, _scale_prior_ok(s, false)
	}
	ps, oks := scale_prior(o.prior_sigma, sy)
	pt, okt := scale_prior(o.prior_tau, sy)
	if !oks || !okt {return}

	m.n, m.p, m.family, m.allocator = n, p, family, allocator
	m.n_groups = G
	m.dim = 1 + p + (1 if family == .Gaussian else 0) + (1 + G if G > 0 else 0)
	m.prior_sigma, m.prior_tau = ps, pt
	m.prior, m.prior_intercept = o.prior, o.prior_intercept
	if m.prior_intercept.kind == .Default {
		m.prior_intercept = {
			kind  = .Normal,
			loc   = ym if family == .Gaussian else 0,
			scale = 2.5 * sy,
		}
	}
	m.x = make([]f64, n * p, allocator)
	m.x_mean = make([]f64, p, allocator)
	m.slope_scale = make([]f64, p, allocator)
	for j in 0 ..< p {
		s := 0.0
		for i in 0 ..< n {s += x[i * p + j]}
		m.x_mean[j] = s / f64(n)
		v := 0.0
		for i in 0 ..< n {
			d := x[i * p + j] - m.x_mean[j]
			m.x[i * p + j] = d
			v += d * d
		}
		if !(v > 0) {
			bayes_glm_model_destroy(&m)
			return {}, false
		}
		m.slope_scale[j] = 2.5 * sy / math.sqrt(v / f64(max(n - 1, 1)))
	}
	m.y = make([]f64, n, allocator)
	copy(m.y, y)
	if o.trials != nil {
		m.trials = make([]f64, n, allocator)
		copy(m.trials, o.trials)
	}
	if o.offset != nil {
		m.offset = make([]f64, n, allocator)
		copy(m.offset, o.offset)
	}
	if o.groups != nil {
		m.groups = make([]int, n, allocator)
		copy(m.groups, o.groups)
	}
	for i in 0 ..< n {m.log_const += _glm_log_const(&m, i)}
	return m, true
}

// the constant of observation i's log likelihood
@(private = "file")
_glm_log_const :: proc(m: ^Bayes_Glm_Model, i: int) -> f64 {
	y := m.y[i]
	#partial switch m.family {
	case .Gaussian:
		return -0.5 * math.ln(2 * math.PI)
	case .Binomial:
		t := m.trials[i] if m.trials != nil else 1
		return st.log_gamma(t + 1) - st.log_gamma(y + 1) - st.log_gamma(t - y + 1)
	case .Poisson:
		return -st.log_gamma(y + 1)
	}
	return 0
}

// log density and its derivative of a coefficient prior
@(private = "file")
_coef_prior_log :: proc(c: Coef_Prior, scale: f64, b: f64) -> (lp, d: f64) {
	switch c.kind {
	case .Flat:
		return 0, 0
	case .Normal, .Default:
		s := scale if c.kind == .Default else c.scale
		z := (b - c.loc) / s
		return -0.5 * z * z - math.ln(s) - 0.5 * math.ln(2 * math.PI), -z / s
	case .Student_T:
		nu, s := c.df, c.scale
		z := (b - c.loc) / s
		lc :=
			st.log_gamma(0.5 * (nu + 1)) -
			st.log_gamma(0.5 * nu) -
			0.5 * math.ln(nu * math.PI) -
			math.ln(s)
		return lc - 0.5 * (nu + 1) * math.log1p(z * z / nu),
			-(nu + 1) * z / (s * nu * (1 + z * z / nu))
	}
	return math.nan_f64(), 0
}

// The log posterior density of the model's parameters (with every
// constant, so that its integral is the evidence when the priors are
// proper), with its gradient when grad is not nil. data: ^Bayes_Glm_Model.
bayes_glm_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	m := (^Bayes_Glm_Model)(data)
	p, G := m.p, m.n_groups
	if grad != nil {for &v in grad {v = 0}}
	alpha := x[0]
	beta := x[1:1 + p]
	k := 1 + p
	sigma, ls := 1.0, 0.0
	if m.family == .Gaussian {
		ls = x[k]
		sigma = math.exp(ls)
		k += 1
	}
	tau, lt := 0.0, 0.0
	kt := k
	if G > 0 {
		lt = x[k]
		tau = math.exp(lt)
		k += 1
	}
	z := x[k:k + G]
	kz := k

	// priors
	lp, d := _coef_prior_log(m.prior_intercept, 0, alpha)
	if grad != nil {grad[0] += d}
	for j in 0 ..< p {
		l, dj := _coef_prior_log(m.prior, m.slope_scale[j], beta[j])
		lp += l
		if grad != nil {grad[1 + j] += dj}
	}
	if m.family == .Gaussian {
		l, dl := _scale_prior_log(m.prior_sigma, sigma)
		lp += l + ls // the Jacobian of σ = e^ls
		if grad != nil {grad[1 + p] += dl * sigma + 1}
	}
	if G > 0 {
		l, dl := _scale_prior_log(m.prior_tau, tau)
		lp += l + lt
		if grad != nil {grad[kt] += dl * tau + 1}
		for g in 0 ..< G {
			lp -= 0.5 * z[g] * z[g] + 0.5 * math.ln(2 * math.PI)
			if grad != nil {grad[kz + g] -= z[g]}
		}
	}
	if math.is_inf(lp, -1) || math.is_nan(lp) {return lp}

	// likelihood
	ll := m.log_const
	inv2 := 1 / (sigma * sigma)
	for i in 0 ..< m.n {
		eta := alpha
		row := m.x[i * p:(i + 1) * p]
		for j in 0 ..< p {eta += beta[j] * row[j]}
		if m.offset != nil {eta += m.offset[i]}
		g := -1
		if G > 0 {
			g = m.groups[i]
			eta += tau * z[g]
		}
		y := m.y[i]
		de: f64 // d log p(y_i) / dη
		#partial switch m.family {
		case .Gaussian:
			r := y - eta
			ll += -ls - 0.5 * r * r * inv2
			de = r * inv2
			if grad != nil {grad[1 + p] += -1 + r * r * inv2}
		case .Binomial:
			t := m.trials[i] if m.trials != nil else 1
			ll += y * eta - t * _log1pexp(eta)
			de = y - t * _sigmoid(eta)
		case .Poisson:
			mu := math.exp(eta)
			ll += y * eta - mu
			de = y - mu
		}
		if grad != nil {
			grad[0] += de
			for j in 0 ..< p {grad[1 + j] += de * row[j]}
			if g >= 0 {
				grad[kz + g] += de * tau
				grad[kt] += de * tau * z[g]
			}
		}
	}
	return lp + ll
}

@(private)
_sigmoid :: proc(x: f64) -> f64 {
	if x >= 0 {return 1 / (1 + math.exp(-x))}
	e := math.exp(x)
	return e / (1 + e)
}

// A fitted Bayesian GLM. draws holds the parameters on their natural
// scale, draw by draw: the intercept (for the uncentred predictors), the p
// slopes, σ (Gaussian, at sigma_index), τ (at tau_index) and the G group
// effects u_g = τ z_g (from u_index); an index is -1 when absent. Free with
// bayes_glm_destroy.
Bayes_Glm :: struct {
	model:       Bayes_Glm_Model,
	sample:      Sample_Result, // the sampler's draws of the model's parameters, with its statistics
	q:           int, // natural parameters per draw
	draws:       []f64, // [(c * n_draws + i) * q + j]
	summary:     []Chain_Summary, // per natural parameter: mean, sd, interval, MCSE, ESS, R-hat
	log_lik:     []f64, // S x n pointwise log likelihood (given the group effects), for loo and waic
	sigma_index: int,
	tau_index:   int,
	u_index:     int,
	allocator:   mem.Allocator,
}

bayes_glm_destroy :: proc(f: ^Bayes_Glm) {
	a := f.allocator
	bayes_glm_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.draws, a)
	delete(f.summary, a)
	delete(f.log_lik, a)
	f^ = {}
}

// Fits the model of bayes_glm_model by NUTS (options.sample; has_gradient is
// set, and chains start near the prior's centre with the intercept at the
// data's link-scale mean). ok = false for invalid input or when sampling
// fails.
bayes_glm :: proc(
	x: []f64,
	y: []f64,
	p: int,
	family: st.Family,
	options := Bayes_Glm_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Glm,
	ok: bool,
) {
	m := bayes_glm_model(x, y, p, family, options, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	so := options.sample
	so.has_gradient = true
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	init := make([]f64, m.dim, context.temp_allocator)
	if so.init == nil {
		// the intercept at the link-scale mean of y, the rest at zero
		ym, _, _ := _mean_ss(y)
		#partial switch family {
		case .Gaussian:
			init[0] = ym
			_, ss, _ := _mean_ss(y)
			init[1 + p] = 0.5 * math.ln(ss / f64(len(y)))
		case .Binomial:
			ts := 0.0
			for i in 0 ..< len(y) {ts += options.trials[i] if options.trials != nil else 1}
			ys := ym * f64(len(y))
			q := clamp(ys / ts, 0.01, 0.99)
			init[0] = math.ln(q / (1 - q))
		case .Poisson:
			e := 0.0
			for i in 0 ..< len(y) {e += math.exp(options.offset[i]) if options.offset != nil else 1}
			init[0] = math.ln(max(ym * f64(len(y)), 0.5) / e)
		}
		so.init = init
	}
	sres, sok := sample(bayes_glm_log_density, &fit.model, m.dim, so, allocator)
	if !sok {
		bayes_glm_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	_glm_finish(&fit)
	return fit, true
}

// the natural parameters, their summary and the pointwise log likelihood
// from fit.sample
@(private)
_glm_finish :: proc(fit: ^Bayes_Glm) {
	m := &fit.model
	sres := fit.sample
	p := m.p
	family := m.family
	allocator := fit.allocator
	G := m.n_groups
	fit.q = 1 + p + (1 if family == .Gaussian else 0) + (1 + G if G > 0 else 0)
	fit.sigma_index, fit.tau_index, fit.u_index = -1, -1, -1
	k := 1 + p
	if family == .Gaussian {
		fit.sigma_index = k
		k += 1
	}
	if G > 0 {
		fit.tau_index = k
		fit.u_index = k + 1
	}
	S := sres.chains * sres.draws
	fit.draws = make([]f64, S * fit.q, allocator)
	fit.log_lik = make([]f64, S * m.n, allocator)
	for s in 0 ..< S {
		th := sres.samples[s * m.dim:(s + 1) * m.dim]
		out := fit.draws[s * fit.q:(s + 1) * fit.q]
		icpt := th[0]
		for j in 0 ..< p {
			out[1 + j] = th[1 + j]
			icpt -= th[1 + j] * m.x_mean[j]
		}
		out[0] = icpt
		if fit.sigma_index >= 0 {out[fit.sigma_index] = math.exp(th[1 + p])}
		if G > 0 {
			kt := fit.tau_index
			tau := math.exp(th[kt])
			out[kt] = tau
			for g in 0 ..< G {out[fit.u_index + g] = tau * th[kt + 1 + g]}
		}
		_glm_pointwise(m, th, fit.log_lik[s * m.n:(s + 1) * m.n])
	}
	view := Sample_Result {
		dim     = fit.q,
		chains  = sres.chains,
		draws   = sres.draws,
		samples = fit.draws,
	}
	fit.summary = sample_summary(view, 0.95, allocator)
}

// the log likelihood of each observation at the parameters th
@(private = "file")
_glm_pointwise :: proc(m: ^Bayes_Glm_Model, th: []f64, out: []f64) {
	p, G := m.p, m.n_groups
	k := 1 + p
	sigma := 1.0
	if m.family == .Gaussian {
		sigma = math.exp(th[k])
		k += 1
	}
	tau := 0.0
	if G > 0 {tau = math.exp(th[k]); k += 1}
	for i in 0 ..< m.n {
		eta := th[0]
		for j in 0 ..< p {eta += th[1 + j] * m.x[i * p + j]}
		if m.offset != nil {eta += m.offset[i]}
		if G > 0 {eta += tau * th[k + m.groups[i]]}
		y := m.y[i]
		l := _glm_log_const(m, i)
		#partial switch m.family {
		case .Gaussian:
			r := (y - eta) / sigma
			l += -math.ln(sigma) - 0.5 * r * r
		case .Binomial:
			t := m.trials[i] if m.trials != nil else 1
			l += y * eta - t * _log1pexp(eta)
		case .Poisson:
			l += y * eta - math.exp(eta)
		}
		out[i] = l
	}
}

// Draws of the mean response at the predictors x_new (p values): the
// probability (binomial; times trials for the expected count), the rate
// per unit of exposure (Poisson, offset 0) or the mean (Gaussian), for a
// group's intercept (0 .. G-1) or a new group (-1: the group effect drawn
// from N(0, τ²) with the context's generator; none without groups).
// Allocated; delete it.
bayes_glm_mean :: proc(
	fit: Bayes_Glm,
	x_new: []f64,
	group := -1,
	allocator := context.allocator,
) -> []f64 {
	p := fit.model.p
	assert(len(x_new) == p, "bayes_glm_mean: x_new needs one value per predictor")
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S, allocator)
	for s in 0 ..< S {
		d := fit.draws[s * fit.q:(s + 1) * fit.q]
		eta := d[0]
		for j in 0 ..< p {eta += d[1 + j] * x_new[j]}
		if fit.tau_index >= 0 {
			if group >= 0 && group < fit.model.n_groups {
				eta += d[fit.u_index + group]
			} else {
				eta += d[fit.tau_index] * st.normal_random(st.STANDARD_NORMAL)
			}
		}
		#partial switch fit.model.family {
		case .Binomial:
			out[s] = _sigmoid(eta)
		case .Poisson:
			out[s] = math.exp(eta)
		case:
			out[s] = eta
		}
	}
	return out
}
