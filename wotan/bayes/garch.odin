package bayes

import w "../core"
import st "../stats"
import "core:math"
import "core:mem"

// ============================================================================
// Bayesian GARCH models
// ============================================================================
// bayes_garch samples the posterior of a GARCH(p, q) or GJR-GARCH model of
// returns y_t = μ + ε_t, ε_t = σ_t z_t:
//
//     σ²_t = ω + Σ_i (α_i + γ 1[ε_{t-i} < 0]) ε²_{t-i} + Σ_j β_j σ²_{t-j},
//
// z_t standard normal or standardized Student t with ν > 2 degrees of
// freedom (unit variance). The conventions are those of analytics'
// garch_fit_spec: σ²_t = mean(ε²) for t < max(p, q), and those first
// observations only start the recursion (the likelihood is conditional on
// them). NUTS runs on the analytic gradient.
//
// The parameters are sampled unconstrained: log ω, log(ν - 2), and the
// components α_1 .. α_p, β_1 .. β_q, γ/2 (GJR) together with the slack
// 1 - persistence as a point of the simplex (softmax). So every component is
// positive and the persistence Σα + Σβ + γ/2 stays below 1. The priors:
// - the components and the slack: Dirichlet(a, ..., a) with a = dirichlet
//   (1: uniform over the covariance-stationary region);
// - ω exponential with mean var(y); ν - 2 exponential with mean 100 (rate
//   0.01, as Ardia's bayesGARCH); μ ~ N(ȳ, (2.5 s_y)²).

Garch_Dist :: enum {
	Normal,
	Student_T,
}

Garch_Options :: struct {
	gjr:         bool, // the leverage term γ
	dist:        Garch_Dist,
	no_mean:     bool, // μ = 0 (y already demeaned)
	prior_mean:  Coef_Prior, // μ (Default: N(ȳ, (2.5 s_y)²))
	prior_omega: Scale_Prior, // ω (scale 0: exponential with mean var(y))
	prior_df:    Scale_Prior, // ν - 2 (scale 0: exponential with mean 100)
	dirichlet:   f64, // the Dirichlet concentration a of the components and the slack (0 = 1)
	sample:      Sample_Options, // has_gradient is set
}

// The model as a log density of the unconstrained parameters: μ (unless
// no_mean), log ω, the c = p + q (+1 with GJR) logits of the components
// against the slack, log(ν - 2) (Student t). Free with
// bayes_garch_model_destroy.
Bayes_Garch_Model :: struct {
	y:           []f64,
	p, q:        int,
	gjr:         bool,
	dist:        Garch_Dist,
	no_mean:     bool,
	dim:         int,
	c:           int, // components
	prior_mean:  Coef_Prior,
	prior_omega: Scale_Prior,
	prior_df:    Scale_Prior,
	dirichlet:   f64,
	allocator:   mem.Allocator,
}

bayes_garch_model_destroy :: proc(m: ^Bayes_Garch_Model) {
	delete(m.y, m.allocator)
	m^ = {}
}

// The model of y. ok = false for p < 1, q < 0, fewer than max(p, q) + 2
// values, values not finite, a constant series, or invalid priors.
bayes_garch_model :: proc(
	y: []f64,
	p, q: int,
	options := Garch_Options{},
	allocator := context.allocator,
) -> (
	m: Bayes_Garch_Model,
	ok: bool,
) {
	o := options
	n := len(y)
	if p < 1 || q < 0 || n < max(p, q) + 2 {return}
	for v in y {if !_finite1(v) {return}}
	ym, ss, _ := _mean_ss(y)
	vy := ss / f64(n - 1)
	if !(vy > 0) {return}
	a := o.dirichlet if o.dirichlet != 0 else 1
	if !(a > 0) || !_finite1(a) {return}
	resolve :: proc(s: Scale_Prior, d: Scale_Prior) -> (Scale_Prior, bool) {
		if s.scale == 0 && s.kind != .Improper_Uniform && s.kind != .Jeffreys {return d, true}
		if s.kind == .Jeffreys {return s, false}
		return s, _scale_prior_ok(s, false)
	}
	po, ok1 := resolve(o.prior_omega, {kind = .Exponential, scale = vy})
	pd, ok2 := resolve(o.prior_df, {kind = .Exponential, scale = 100})
	if !ok1 || !ok2 {return}
	pm := o.prior_mean
	if pm.kind == .Default {pm = {
			kind  = .Normal,
			loc   = ym,
			scale = 2.5 * math.sqrt(vy),
		}}
	if pm.kind == .Horseshoe {return}
	m.y = make([]f64, n, allocator)
	copy(m.y, y)
	m.p, m.q, m.gjr, m.dist, m.no_mean = p, q, o.gjr, o.dist, o.no_mean
	m.c = p + q + (1 if o.gjr else 0)
	m.dim = (0 if o.no_mean else 1) + 1 + m.c + (1 if o.dist == .Student_T else 0)
	m.prior_mean, m.prior_omega, m.prior_df, m.dirichlet = pm, po, pd, a
	m.allocator = allocator
	return m, true
}

// the natural parameters of a GARCH model
@(private)
_Garch_Par :: struct {
	mu, omega, gamma, nu: f64,
	alpha, beta:          []f64,
}

// unconstrained x -> natural parameters, and the softmax weights w (c + 1,
// the slack last)
@(private = "file")
_garch_unpack :: proc(m: ^Bayes_Garch_Model, x: []f64, par: ^_Garch_Par, wts: []f64) {
	k := 0
	par.mu = 0
	if !m.no_mean {
		par.mu = x[0]
		k = 1
	}
	par.omega = math.exp(x[k])
	z := x[k + 1:k + 1 + m.c]
	top := 0.0
	for v in z {top = max(top, v)}
	tot := math.exp(-top)
	for v in z {tot += math.exp(v - top)}
	for v, i in z {wts[i] = math.exp(v - top) / tot}
	wts[m.c] = math.exp(-top) / tot
	for i in 0 ..< m.p {par.alpha[i] = wts[i]}
	for j in 0 ..< m.q {par.beta[j] = wts[m.p + j]}
	par.gamma = 2 * wts[m.c - 1] if m.gjr else 0
	par.nu = 0
	if m.dist == .Student_T {par.nu = 2 + math.exp(x[k + 1 + m.c])}
}

// The log likelihood (conditional on the first max(p, q) values) at the
// natural parameters; with g (not nil) its gradient by μ, ω, α (p), β (q),
// γ (GJR), ν (Student t), in that order; with ll_t (not nil, n values)
// the pointwise one-step-ahead log densities (0 for the start); with h_out
// (not nil, n values) the conditional variances.
@(private)
_garch_loglik :: proc(
	y: []f64,
	par: ^_Garch_Par,
	gjr: bool,
	dist: Garch_Dist,
	g: []f64,
	ll_t: []f64 = nil,
	h_out: []f64 = nil,
) -> f64 {
	p, q := len(par.alpha), len(par.beta)
	n := len(y)
	mm := max(p, q)
	w.TEMP_GUARD()
	ta := context.temp_allocator
	eps := make([]f64, n, ta)
	s0, se := 0.0, 0.0
	for v, t in y {
		eps[t] = v - par.mu
		s0 += eps[t] * eps[t]
		se += eps[t]
	}
	s0 /= f64(n)
	ds0_mu := -2 * se / f64(n)
	h := h_out if h_out != nil else make([]f64, n, ta)
	// tangents: μ, ω, α_i, β_j, γ
	kv := 2 + p + q + (1 if gjr else 0)
	with_grad := g != nil
	dh := make([]f64, n * kv, ta) if with_grad else nil
	for t in 0 ..< mm {
		h[t] = s0
		if with_grad {dh[t * kv] = ds0_mu}
	}
	nu := par.nu
	lc := 0.0
	if dist == .Student_T {
		lc =
			st.log_gamma(0.5 * (nu + 1)) -
			st.log_gamma(0.5 * nu) -
			0.5 * math.ln((nu - 2) * math.PI)
	}
	if with_grad {for &v in g {v = 0}}
	g_nu := 0.0
	ll := 0.0
	if ll_t != nil {for &v in ll_t {v = 0}}
	for t in mm ..< n {
		v := par.omega
		for i in 0 ..< p {
			e := eps[t - i - 1]
			ai := par.alpha[i] + (par.gamma if gjr && e < 0 else 0)
			v += ai * e * e
		}
		for j in 0 ..< q {v += par.beta[j] * h[t - j - 1]}
		h[t] = v
		if with_grad {
			d := dh[t * kv:(t + 1) * kv]
			// μ
			s := 0.0
			for i in 0 ..< p {
				e := eps[t - i - 1]
				ai := par.alpha[i] + (par.gamma if gjr && e < 0 else 0)
				s += ai * -2 * e
			}
			d[0] = s
			d[1] = 1
			for i in 0 ..< p {d[2 + i] = eps[t - i - 1] * eps[t - i - 1]}
			for j in 0 ..< q {d[2 + p + j] = h[t - j - 1]}
			if gjr {
				gs := 0.0
				for i in 0 ..< p {
					e := eps[t - i - 1]
					if e < 0 {gs += e * e}
				}
				d[kv - 1] = gs
			}
			for j in 0 ..< q {
				b := par.beta[j]
				prev := dh[(t - j - 1) * kv:(t - j) * kv]
				for k in 0 ..< kv {d[k] += b * prev[k]}
			}
		}
		e := eps[t]
		lt, dl_dh, dl_de: f64
		switch dist {
		case .Normal:
			lt = -0.5 * (math.ln(2 * math.PI) + math.ln(v) + e * e / v)
			dl_dh = -0.5 * (1 / v - e * e / (v * v))
			dl_de = -e / v
		case .Student_T:
			c := nu - 2
			u := e * e / (c * v)
			lt = lc - 0.5 * math.ln(v) - 0.5 * (nu + 1) * math.log1p(u)
			dl_dh = -0.5 / v + 0.5 * (nu + 1) * (u / v) / (1 + u)
			dl_de = -(nu + 1) * e / (c * v) / (1 + u)
			if with_grad {
				g_nu +=
					0.5 * st.digamma(0.5 * (nu + 1)) -
					0.5 * st.digamma(0.5 * nu) -
					0.5 / c -
					0.5 * math.log1p(u) +
					0.5 * (nu + 1) * (u / c) / (1 + u)
			}
		}
		ll += lt
		if ll_t != nil {ll_t[t] = lt}
		if with_grad {
			d := dh[t * kv:(t + 1) * kv]
			g[0] += dl_dh * d[0] - dl_de // dε/dμ = -1
			for k in 1 ..< kv {g[k] += dl_dh * d[k]}
		}
	}
	if with_grad && dist == .Student_T {g[kv] = g_nu}
	return ll
}

// The log likelihood of the model at its unconstrained parameters x
bayes_garch_log_likelihood :: proc(m: ^Bayes_Garch_Model, x: []f64) -> f64 {
	w.TEMP_GUARD()
	ta := context.temp_allocator
	par := _Garch_Par {
		alpha = make([]f64, m.p, ta),
		beta  = make([]f64, m.q, ta),
	}
	wts := make([]f64, m.c + 1, ta)
	_garch_unpack(m, x, &par, wts)
	return _garch_loglik(m.y, &par, m.gjr, m.dist, nil)
}

// The log posterior density and its gradient: a Log_Density with data
// ^Bayes_Garch_Model
bayes_garch_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	m := (^Bayes_Garch_Model)(data)
	p, q, c := m.p, m.q, m.c
	w.TEMP_GUARD()
	ta := context.temp_allocator
	par := _Garch_Par {
		alpha = make([]f64, p, ta),
		beta  = make([]f64, q, ta),
	}
	wts := make([]f64, c + 1, ta)
	_garch_unpack(m, x, &par, wts)
	kv := 2 + c
	g := make([]f64, kv + 1, ta) if grad != nil else nil
	ll := _garch_loglik(m.y, &par, m.gjr, m.dist, g)
	if !_finite1(ll) {return math.inf_f64(-1)}
	lp := ll
	k := 0 if m.no_mean else 1
	if grad != nil {for &v in grad {v = 0}}
	if !m.no_mean {
		l, dl := _coef_prior_log(m.prior_mean, 0, par.mu)
		lp += l
		if grad != nil {grad[0] = g[0] + dl}
	}
	// ω = e^x
	l, dl := _scale_prior_log(m.prior_omega, par.omega)
	lp += l + x[k]
	if grad != nil {grad[k] = (g[1] + dl) * par.omega + 1}
	// the simplex: Dirichlet(a) with the Jacobian Π w
	a := m.dirichlet
	lp += st.log_gamma(f64(c + 1) * a) - f64(c + 1) * st.log_gamma(a)
	for v in wts {lp += a * math.ln(v)}
	if grad != nil {
		// natural gradient by the components (γ/2 for GJR: 2 dℓ/dγ)
		gc := make([]f64, c, ta)
		for i in 0 ..< p + q {gc[i] = g[2 + i]}
		if m.gjr {gc[c - 1] = 2 * g[2 + p + q]}
		mean := 0.0
		for i in 0 ..< c {mean += gc[i] * wts[i]}
		for l in 0 ..< c {grad[k + 1 + l] = wts[l] * (gc[l] - mean) + a * (1 - f64(c + 1) * wts[l])}
	}
	if m.dist == .Student_T {
		xv := x[k + 1 + c]
		l2, dl2 := _scale_prior_log(m.prior_df, par.nu - 2)
		lp += l2 + xv
		if grad != nil {grad[k + 1 + c] = (g[kv] + dl2) * (par.nu - 2) + 1}
	}
	return lp
}

// A fitted GARCH model. draws holds per draw μ (mean_index; -1 with
// no_mean), ω (omega_index), α_1 .. α_p (alpha_index), β_1 .. β_q
// (beta_index), γ (gamma_index; -1 without GJR), ν (nu_index; -1 for
// normal errors). log_lik holds the one-step-ahead predictive log
// densities, S x n (0 for the first max(p, q) values). Free with
// bayes_garch_destroy.
Bayes_Garch :: struct {
	model:       Bayes_Garch_Model,
	sample:      Sample_Result,
	q:           int, // natural parameters per draw
	draws:       []f64,
	summary:     []Chain_Summary,
	log_lik:     []f64,
	mean_index:  int,
	omega_index: int,
	alpha_index: int,
	beta_index:  int,
	gamma_index: int,
	nu_index:    int,
	allocator:   mem.Allocator,
}

bayes_garch_destroy :: proc(f: ^Bayes_Garch) {
	a := f.allocator
	bayes_garch_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.draws, a)
	delete(f.summary, a)
	delete(f.log_lik, a)
	f^ = {}
}

// Fits the GARCH(p, q) model of y by NUTS (options.sample; chains start
// near α = 0.05, β = 0.9 in total and ω at 5% of the variance, apart by
// init_jitter 0.5). ok = false for invalid input (bayes_garch_model) or
// when sampling fails.
bayes_garch :: proc(
	y: []f64,
	p, q: int,
	options := Garch_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Garch,
	ok: bool,
) {
	m := bayes_garch_model(y, p, q, options, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	so := options.sample
	so.has_gradient = true
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	if so.init == nil && so.inits == nil {
		init := make([]f64, m.dim, context.temp_allocator)
		ym, ss, _ := _mean_ss(m.y)
		vy := ss / f64(len(m.y) - 1)
		k := 0
		if !m.no_mean {init[0] = ym; k = 1}
		init[k] = math.ln(0.05 * vy)
		// components against the slack 0.05: α 0.05 (GJR: 0.03, γ/2 0.03), β 0.9 in total
		slack := 0.05
		at := 0.03 if m.gjr else 0.05
		for i in 0 ..< m.p {init[k + 1 + i] = math.ln(at / f64(m.p) / slack)}
		bt := 0.9 - (0.03 if m.gjr else 0)
		for j in 0 ..< m.q {init[k + 1 + m.p + j] = math.ln(bt / f64(m.q) / slack)}
		if m.gjr {init[k + m.c] = math.ln(0.03 / slack)}
		if m.dist == .Student_T {init[k + 1 + m.c] = math.ln(6.0)}
		so.init = init
		if so.init_jitter == 0 {so.init_jitter = 0.5}
	}
	sres, sok := sample(bayes_garch_log_density, &fit.model, m.dim, so, allocator)
	if !sok {
		bayes_garch_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	_garch_finish(&fit)
	return fit, true
}

@(private = "file")
_garch_finish :: proc(fit: ^Bayes_Garch) {
	m := &fit.model
	a := fit.allocator
	p, q := m.p, m.q
	k := 0 if m.no_mean else 1
	fit.mean_index = -1 if m.no_mean else 0
	fit.omega_index = k
	fit.alpha_index = k + 1
	fit.beta_index = k + 1 + p
	nq := k + 1 + p + q
	fit.gamma_index = -1
	if m.gjr {
		fit.gamma_index = nq
		nq += 1
	}
	fit.nu_index = -1
	if m.dist == .Student_T {
		fit.nu_index = nq
		nq += 1
	}
	fit.q = nq
	r := fit.sample
	S := r.chains * r.draws
	n := len(m.y)
	fit.draws = make([]f64, S * nq, a)
	fit.log_lik = make([]f64, S * n, a)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(a))
	ta := context.temp_allocator
	par := _Garch_Par {
		alpha = make([]f64, p, ta),
		beta  = make([]f64, q, ta),
	}
	wts := make([]f64, m.c + 1, ta)
	for s in 0 ..< S {
		x := r.samples[s * m.dim:(s + 1) * m.dim]
		_garch_unpack(m, x, &par, wts)
		d := fit.draws[s * nq:(s + 1) * nq]
		if !m.no_mean {d[0] = par.mu}
		d[k] = par.omega
		copy(d[k + 1:], par.alpha)
		copy(d[k + 1 + p:], par.beta)
		if m.gjr {d[fit.gamma_index] = par.gamma}
		if m.dist == .Student_T {d[fit.nu_index] = par.nu}
		_garch_loglik(m.y, &par, m.gjr, m.dist, nil, fit.log_lik[s * n:(s + 1) * n])
	}
	view := Sample_Result {
		dim     = nq,
		chains  = r.chains,
		draws   = r.draws,
		samples = fit.draws,
	}
	fit.summary = sample_summary(view, 0.95, a)
}

// the natural parameters of draw s
@(private = "file")
_garch_par_of :: proc(fit: ^Bayes_Garch, s: int, par: ^_Garch_Par) {
	d := fit.draws[s * fit.q:(s + 1) * fit.q]
	m := &fit.model
	par.mu = d[fit.mean_index] if fit.mean_index >= 0 else 0
	par.omega = d[fit.omega_index]
	copy(par.alpha, d[fit.alpha_index:fit.alpha_index + m.p])
	copy(par.beta, d[fit.beta_index:fit.beta_index + m.q])
	par.gamma = d[fit.gamma_index] if fit.gamma_index >= 0 else 0
	par.nu = d[fit.nu_index] if fit.nu_index >= 0 else 0
}

// Draws of the conditional standard deviations σ_t of the observed
// period: S x n, row-major
bayes_garch_volatility :: proc(fit: ^Bayes_Garch, allocator := context.allocator) -> []f64 {
	m := &fit.model
	S := fit.sample.chains * fit.sample.draws
	n := len(m.y)
	out := make([]f64, S * n, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	par := _Garch_Par {
		alpha = make([]f64, m.p, ta),
		beta  = make([]f64, m.q, ta),
	}
	for s in 0 ..< S {
		_garch_par_of(fit, s, &par)
		h := out[s * n:(s + 1) * n]
		_garch_loglik(m.y, &par, m.gjr, m.dist, nil, nil, h)
		for &v in h {v = math.sqrt(v)}
	}
	return out
}

// Draws from the posterior predictive distribution of the next h values:
// the conditional standard deviations σ_{n+1} .. σ_{n+h} and the returns
// y_{n+1} .. y_{n+h}, each S x h, row-major. Per draw the recursion runs on
// with simulated shocks.
bayes_garch_forecast :: proc(
	fit: ^Bayes_Garch,
	h: int,
	allocator := context.allocator,
) -> (
	sigma: []f64,
	y: []f64,
) {
	m := &fit.model
	S := fit.sample.chains * fit.sample.draws
	hh := max(h, 0)
	sigma = make([]f64, S * hh, allocator)
	y = make([]f64, S * hh, allocator)
	if hh == 0 {return}
	n := len(m.y)
	p, q := m.p, m.q
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	par := _Garch_Par {
		alpha = make([]f64, p, ta),
		beta  = make([]f64, q, ta),
	}
	hv := make([]f64, n + hh, ta)
	eps := make([]f64, n + hh, ta)
	for s in 0 ..< S {
		_garch_par_of(fit, s, &par)
		_garch_loglik(m.y, &par, m.gjr, m.dist, nil, nil, hv[:n])
		for t in 0 ..< n {eps[t] = m.y[t] - par.mu}
		for k in 0 ..< hh {
			t := n + k
			v := par.omega
			for i in 0 ..< p {
				e := eps[t - i - 1]
				v += (par.alpha[i] + (par.gamma if m.gjr && e < 0 else 0)) * e * e
			}
			for j in 0 ..< q {v += par.beta[j] * hv[t - j - 1]}
			hv[t] = v
			z: f64
			if m.dist == .Student_T {
				z = st.student_t_random(st.Student_T{par.nu}) * math.sqrt((par.nu - 2) / par.nu)
			} else {
				z = st.normal_random(st.STANDARD_NORMAL)
			}
			eps[t] = math.sqrt(v) * z
			sigma[s * hh + k] = math.sqrt(v)
			y[s * hh + k] = par.mu + eps[t]
		}
	}
	return
}
