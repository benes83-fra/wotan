package bayes

import st "../stats"
import "core:math"
import "core:mem"

// Bayesian random-effects meta-analysis, as R's bayesmeta package (Röver
// 2020): the normal-normal hierarchical model
//
//     y_i | θ_i ~ N(θ_i, σ_i²),  θ_i | μ, τ ~ N(μ, τ²),  i = 1 .. k,
//
// with the estimates y_i and their standard errors σ_i, a normal or flat
// prior on the overall effect μ and a prior on the heterogeneity τ. Given
// τ everything is normal, so the posterior is exact up to one integral over
// τ, done by adaptive Gauss-Kronrod quadrature over log τ (bayesmeta
// discretizes τ instead). The same model is the classical hierarchical
// model of the eight schools.

// A prior on a scale parameter (τ here, σ and τ in bayes_glm), on (0, ∞)
Scale_Prior_Kind :: enum {
	Half_Normal, // |N(0, scale²)|
	Half_Cauchy, // |Cauchy(0, scale)|
	Half_T, // |t_df(0, scale)|
	Exponential, // mean scale
	Uniform, // on (0, scale)
	Gamma, // shape df, scale scale (mean df scale); Chung et al. (2013) use shape 2 for τ
	Inverse_Gamma, // shape df, scale scale (mean scale / (df - 1)): keeps length scales away from 0
	Improper_Uniform, // flat on (0, ∞): needs enough data for a proper posterior
	Jeffreys, // bayes_meta only: Jeffreys' prior for τ, √Σ (τ/(σ_i² + τ²))², improper
}

Scale_Prior :: struct {
	kind:  Scale_Prior_Kind,
	scale: f64,
	df:    f64, // Half_T; Gamma: the shape
}

// The prior of μ: N(mean, sd²), or flat when sd = 0 (the zero value)
Mu_Prior :: struct {
	mean, sd: f64,
}

// The summary of a posterior distribution: mean, sd, median and the
// equal-tailed 95% interval
Meta_Summary :: struct {
	mean, sd, median, lower, upper: f64,
}

// The posterior of the meta-analysis. y, sigma, theta_mean and theta_sd
// are owned; free with bayes_meta_destroy. The procedures bayes_meta_*_pdf,
// _cdf and _quantile give the posterior distributions of τ, μ, a new
// study's effect θ_new and each study's θ_i.
Bayes_Meta :: struct {
	k:            int,
	y, sigma:     []f64,
	tau_prior:    Scale_Prior,
	mu_prior:     Mu_Prior,
	tau:          Meta_Summary, // heterogeneity
	mu:           Meta_Summary, // overall effect
	prediction:   Meta_Summary, // the effect θ_new of a new study
	theta_mean:   []f64, // E[θ_i | y]: the shrunken study effects
	theta_sd:     []f64,
	log_evidence: f64, // log p(y); NaN unless both priors are proper
	log_bf_tau:   f64, // log BF of τ > 0 against τ = 0 (homogeneity); NaN for an improper τ prior
	log_bf_mu:    f64, // log BF of μ ≠ 0 against μ = 0 (Savage-Dickey); NaN for a flat μ prior
	// the integration over u = log τ
	breaks:       [st.INTEGRATION_BREAKS]f64,
	nb:           int,
	peak:         f64, // the largest log posterior density of u (unnormalized)
	log_z:        f64, // log ∫ e^(log posterior - peak) du
	allocator:    mem.Allocator,
}

bayes_meta_destroy :: proc(m: ^Bayes_Meta) {
	delete(m.y, m.allocator)
	delete(m.sigma, m.allocator)
	delete(m.theta_mean, m.allocator)
	delete(m.theta_sd, m.allocator)
	m^ = {}
}

// The meta-analysis of the estimates y with standard errors sigma. ok =
// false for empty or unequal inputs, values not finite, a σ_i ≤ 0, a prior
// parameter out of range (scale ≤ 0, df ≤ 0, mu_prior.sd < 0) or an
// improper posterior: a flat τ prior needs k ≥ 3 (k ≥ 2 with a normal μ
// prior), Jeffreys' k ≥ 2 (k ≥ 1).
bayes_meta :: proc(
	y, sigma: []f64,
	tau_prior: Scale_Prior,
	mu_prior := Mu_Prior{},
	allocator := context.allocator,
) -> (
	m: Bayes_Meta,
	ok: bool,
) {
	k := len(y)
	if k < 1 || len(sigma) != k {return}
	for v in y {if !_finite1(v) {return}}
	for v in sigma {if !(v > 0) || math.is_inf(v) {return}}
	if !_finite1(mu_prior.mean) || !(mu_prior.sd >= 0) || math.is_inf(mu_prior.sd) {return}
	if !_scale_prior_ok(tau_prior, true) {return}
	tail := k if mu_prior.sd > 0 else k - 1 // p(y | τ) falls like τ^-tail
	#partial switch tau_prior.kind {
	case .Improper_Uniform:
		if tail < 2 {return}
	case .Jeffreys:
		if tail < 1 {return}
	}
	m.k = k
	m.tau_prior, m.mu_prior = tau_prior, mu_prior
	m.allocator = allocator
	m.y = make([]f64, k, allocator)
	m.sigma = make([]f64, k, allocator)
	copy(m.y, y)
	copy(m.sigma, sigma)

	// the posterior of u = log τ
	hi := math.INF_F64
	if tau_prior.kind == .Uniform {hi = math.ln(tau_prior.scale)}
	s2 := 0.0
	for v in sigma {s2 += v * v}
	guess := min(0.5 * math.ln(s2 / f64(k)), hi - 1)
	m.nb, m.peak = st.log_integrate_breaks(
		_meta_log_post,
		&m,
		math.NEG_INF_F64,
		hi,
		guess,
		0.5,
		m.breaks[:],
	)
	if m.nb < 2 || math.is_inf(m.peak) {
		bayes_meta_destroy(&m)
		return {}, false
	}
	z := _meta_expect(&m, .One)
	m.log_z = math.ln(z)

	// the summaries
	proper_tau := tau_prior.kind != .Improper_Uniform && tau_prior.kind != .Jeffreys
	log_y := m.peak + m.log_z
	m.log_evidence = log_y if proper_tau && mu_prior.sd > 0 else math.nan_f64()
	m.log_bf_tau = log_y - _meta_log_lik(&m, 0) if proper_tau else math.nan_f64()
	m.tau = _meta_summary(&m, .Tau, -1)
	m.mu = _meta_summary(&m, .Mu, -1)
	m.prediction = _meta_summary(&m, .Prediction, -1)
	m.log_bf_mu = math.nan_f64()
	if mu_prior.sd > 0 {
		m.log_bf_mu =
			st.normal_logpdf(st.Normal{mu_prior.mean, mu_prior.sd}, 0) -
			math.ln(bayes_meta_mu_pdf(m, 0))
	}
	m.theta_mean = make([]f64, k, allocator)
	m.theta_sd = make([]f64, k, allocator)
	for i in 0 ..< k {
		e1 := _meta_moment(&m, .Theta, i, 1)
		e2 := _meta_moment(&m, .Theta, i, 2)
		m.theta_mean[i] = e1
		m.theta_sd[i] = math.sqrt(max(e2 - e1 * e1, 0))
	}
	return m, true
}

// The posterior density of τ
bayes_meta_tau_pdf :: proc(m: Bayes_Meta, x: f64) -> f64 {
	if !(x > 0) || math.is_inf(x) {return 0}
	mm := m
	u := math.ln(x)
	return math.exp(_meta_log_post(&mm, u) - mm.peak - mm.log_z) / x
}

// P(τ ≤ x | y)
bayes_meta_tau_cdf :: proc(m: Bayes_Meta, x: f64) -> f64 {
	if !(x > 0) {return 0}
	if math.is_inf(x) {return 1}
	mm := m
	t := _Meta_Fn {
		m    = &mm,
		what = .One,
	}
	return clamp(_meta_integrate_to(&mm, &t, math.ln(x)) / math.exp(mm.log_z), 0, 1)
}

// The quantile of τ at probability p (0 < p < 1)
bayes_meta_tau_quantile :: proc(m: Bayes_Meta, p: f64) -> f64 {
	if !(p > 0 && p < 1) {return math.nan_f64()}
	// bisection on log τ between the outer breaks
	a, b := m.breaks[0], m.breaks[m.nb - 1]
	if math.is_inf(a, -1) || a < b - 200 {a = b - 200}
	for _ in 0 ..< 200 {
		c := 0.5 * (a + b)
		if bayes_meta_tau_cdf(m, math.exp(c)) < p {a = c} else {b = c}
		if b - a <= 1e-14 * max(1, abs(a)) {break}
	}
	return math.exp(0.5 * (a + b))
}

// The posterior density of μ
bayes_meta_mu_pdf :: proc(m: Bayes_Meta, x: f64) -> f64 {return _meta_mix(m, .Mu, -1, x, false)}
bayes_meta_mu_cdf :: proc(m: Bayes_Meta, x: f64) -> f64 {return _meta_mix(m, .Mu, -1, x, true)}
bayes_meta_mu_quantile :: proc(m: Bayes_Meta, p: f64) -> f64 {return _meta_quantile(m, .Mu, -1, p)}

// The posterior predictive distribution of a new study's effect θ_new
bayes_meta_predictive_pdf :: proc(m: Bayes_Meta, x: f64) -> f64 {return _meta_mix(
		m,
		.Prediction,
		-1,
		x,
		false,
	)}
bayes_meta_predictive_cdf :: proc(m: Bayes_Meta, x: f64) -> f64 {return _meta_mix(
		m,
		.Prediction,
		-1,
		x,
		true,
	)}
bayes_meta_predictive_quantile :: proc(m: Bayes_Meta, p: f64) -> f64 {
	return _meta_quantile(m, .Prediction, -1, p)
}

// The posterior of study i's effect θ_i, shrunk toward μ
bayes_meta_theta_pdf :: proc(m: Bayes_Meta, i: int, x: f64) -> f64 {return _meta_mix(
		m,
		.Theta,
		i,
		x,
		false,
	)}
bayes_meta_theta_cdf :: proc(m: Bayes_Meta, i: int, x: f64) -> f64 {return _meta_mix(
		m,
		.Theta,
		i,
		x,
		true,
	)}
bayes_meta_theta_quantile :: proc(m: Bayes_Meta, i: int, p: f64) -> f64 {return _meta_quantile(
		m,
		.Theta,
		i,
		p,
	)}

// ---------------------------------------------------------------------------

@(private)
_finite1 :: proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}

@(private)
_scale_prior_ok :: proc(p: Scale_Prior, allow_jeffreys: bool) -> bool {
	switch p.kind {
	case .Half_Normal, .Half_Cauchy, .Exponential, .Uniform:
		return p.scale > 0 && !math.is_inf(p.scale)
	case .Half_T, .Gamma, .Inverse_Gamma:
		return p.scale > 0 && !math.is_inf(p.scale) && p.df > 0 && !math.is_inf(p.df)
	case .Improper_Uniform:
		return true
	case .Jeffreys:
		return allow_jeffreys
	}
	return false
}

// log p(x) and d/dx log p(x) of a scale prior at x > 0 (Jeffreys excluded)
@(private)
_scale_prior_log :: proc(p: Scale_Prior, x: f64) -> (lp, dlp: f64) {
	s := p.scale
	switch p.kind {
	case .Half_Normal:
		z := x / s
		return math.LN2 - math.ln(s) - 0.5 * math.ln(2 * math.PI) - 0.5 * z * z, -z / s
	case .Half_Cauchy:
		z := x / s
		return math.LN2 - math.ln(math.PI * s) - math.log1p(z * z), -2 * z / (s * (1 + z * z))
	case .Half_T:
		nu := p.df
		z := x / s
		lc :=
			math.LN2 +
			st.log_gamma(0.5 * (nu + 1)) -
			st.log_gamma(0.5 * nu) -
			0.5 * math.ln(nu * math.PI) -
			math.ln(s)
		return lc - 0.5 * (nu + 1) * math.log1p(z * z / nu),
			-(nu + 1) * z / (s * nu * (1 + z * z / nu))
	case .Exponential:
		return -math.ln(s) - x / s, -1 / s
	case .Gamma:
		k := p.df
		return -st.log_gamma(k) - k * math.ln(s) + (k - 1) * math.ln(x) - x / s,
			(k - 1) / x - 1 / s
	case .Inverse_Gamma:
		k := p.df
		return k * math.ln(s) - st.log_gamma(k) - (k + 1) * math.ln(x) - s / x, -(k + 1) / x + s / (x * x)
	case .Uniform:
		if x > s {return math.NEG_INF_F64, 0}
		return -math.ln(s), 0
	case .Improper_Uniform, .Jeffreys:
		return 0, 0
	}
	return math.nan_f64(), 0
}

// μ | τ, y ~ N(mean, var) with μ integrated against its prior; log p(y | τ)
@(private = "file")
_meta_mu_given :: proc(m: ^Bayes_Meta, tau: f64) -> (mean, var, loglik: f64) {
	t2 := tau * tau
	prec, s := 0.0, 0.0
	if m.mu_prior.sd > 0 {
		v0 := m.mu_prior.sd * m.mu_prior.sd
		prec = 1 / v0
		s = m.mu_prior.mean / v0
	}
	ld := 0.0
	for i in 0 ..< m.k {
		w := 1 / (m.sigma[i] * m.sigma[i] + t2)
		prec += w
		s += w * m.y[i]
		ld += math.ln(w)
	}
	mean = s / prec
	var = 1 / prec
	q := 0.0
	for i in 0 ..< m.k {
		d := m.y[i] - mean
		q += d * d / (m.sigma[i] * m.sigma[i] + t2)
	}
	// ∫ Π N(y_i; μ, σ_i² + τ²) p(μ) dμ
	loglik =
		0.5 * ld -
		0.5 * f64(m.k) * math.ln(2 * math.PI) -
		0.5 * q +
		0.5 * math.ln(2 * math.PI * var)
	if m.mu_prior.sd > 0 {
		d := mean - m.mu_prior.mean
		loglik +=
			-0.5 * math.ln(2 * math.PI) -
			math.ln(m.mu_prior.sd) -
			0.5 * d * d / (m.mu_prior.sd * m.mu_prior.sd)
	}
	return
}

@(private = "file")
_meta_log_lik :: proc(m: ^Bayes_Meta, tau: f64) -> f64 {
	_, _, ll := _meta_mu_given(m, tau)
	return ll
}

// the log posterior density of u = log τ, unnormalized: log p(y | τ) +
// log p(τ) + u
@(private = "file")
_meta_log_post :: proc(data: rawptr, u: f64) -> f64 {
	m := (^Bayes_Meta)(data)
	tau := math.exp(u)
	if tau == 0 || math.is_inf(tau) {return math.NEG_INF_F64}
	lp: f64
	if m.tau_prior.kind == .Jeffreys {
		s := 0.0
		for v in m.sigma {
			q := tau / (v * v + tau * tau)
			s += q * q
		}
		lp = 0.5 * math.ln(s)
	} else {
		lp, _ = _scale_prior_log(m.tau_prior, tau)
	}
	if math.is_inf(lp, -1) {return lp}
	return _meta_log_lik(m, tau) + lp + u
}

@(private = "file")
_Meta_What :: enum {
	One,
	Tau,
	Mu,
	Prediction,
	Theta,
}

// the normal distribution of the target given τ
@(private = "file")
_meta_given :: proc(m: ^Bayes_Meta, what: _Meta_What, i: int, tau: f64) -> (mean, var: f64) {
	mm, mv, _ := _meta_mu_given(m, tau)
	#partial switch what {
	case .Mu:
		return mm, mv
	case .Prediction:
		return mm, mv + tau * tau
	case .Theta:
		s2 := m.sigma[i] * m.sigma[i]
		b := s2 / (s2 + tau * tau)
		return (1 - b) * m.y[i] + b * mm, (1 - b) * s2 + b * b * mv
	}
	return tau, 0
}

@(private = "file")
_Meta_Fn :: struct {
	m:     ^Bayes_Meta,
	what:  _Meta_What,
	i:     int,
	power: int, // moment 1 or 2; 0 with x: the density (pdf) or cdf of the mixture at x
	x:     f64,
	cdf:   bool,
}

@(private = "file")
_meta_fn :: proc(data: rawptr, u: f64) -> f64 {
	t := (^_Meta_Fn)(data)
	w := math.exp(_meta_log_post(t.m, u) - t.m.peak)
	if w == 0 || t.what == .One {return w}
	tau := math.exp(u)
	if t.what == .Tau {return w * (tau if t.power == 1 else tau * tau)}
	mean, var := _meta_given(t.m, t.what, t.i, tau)
	switch t.power {
	case 1:
		return w * mean
	case 2:
		return w * (var + mean * mean)
	}
	sd := math.sqrt(var)
	z := (t.x - mean) / sd
	if t.cdf {return w * st.normal_cdf(st.STANDARD_NORMAL, z)}
	return w * math.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.PI))
}

@(private = "file")
_meta_expect :: proc(m: ^Bayes_Meta, what: _Meta_What) -> f64 {
	t := _Meta_Fn {
		m    = m,
		what = what,
	}
	return st.integrate_panels(_meta_fn, &t, m.breaks[:m.nb])
}

// ∫ over u up to `upper`
@(private = "file")
_meta_integrate_to :: proc(m: ^Bayes_Meta, t: ^_Meta_Fn, upper: f64) -> f64 {
	b: [st.INTEGRATION_BREAKS + 1]f64
	n := 0
	for v in m.breaks[:m.nb] {
		if v >= upper {break}
		b[n] = v
		n += 1
	}
	if n == 0 {return 0}
	b[n] = upper
	n += 1
	return st.integrate_panels(_meta_fn, t, b[:n])
}

@(private = "file")
_meta_moment :: proc(m: ^Bayes_Meta, what: _Meta_What, i, power: int) -> f64 {
	t := _Meta_Fn {
		m     = m,
		what  = what,
		i     = i,
		power = power,
	}
	return st.integrate_panels(_meta_fn, &t, m.breaks[:m.nb]) / math.exp(m.log_z)
}

@(private = "file")
_meta_mix :: proc(m: Bayes_Meta, what: _Meta_What, i: int, x: f64, cdf: bool) -> f64 {
	if math.is_nan(x) {return math.nan_f64()}
	if math.is_inf(x) {return (1 if x > 0 else 0) if cdf else 0}
	if what == .Theta && (i < 0 || i >= m.k) {return math.nan_f64()}
	mm := m
	t := _Meta_Fn {
		m    = &mm,
		what = what,
		i    = i,
		x    = x,
		cdf  = cdf,
	}
	v := st.integrate_panels(_meta_fn, &t, mm.breaks[:mm.nb]) / math.exp(mm.log_z)
	return clamp(v, 0, 1) if cdf else max(v, 0)
}

@(private = "file")
_meta_quantile :: proc(m: Bayes_Meta, what: _Meta_What, i: int, p: f64) -> f64 {
	if !(p > 0 && p < 1) {return math.nan_f64()}
	if what == .Theta && (i < 0 || i >= m.k) {return math.nan_f64()}
	s: Meta_Summary
	switch what {
	case .Mu:
		s = m.mu
	case .Prediction:
		s = m.prediction
	case .Theta:
		s = {
			mean = m.theta_mean[i],
			sd   = m.theta_sd[i],
		}
	case .One, .Tau:
	}
	return _meta_quantile_from(m, what, i, p, s.mean, s.sd)
}

@(private = "file")
_meta_quantile_from :: proc(m: Bayes_Meta, what: _Meta_What, i: int, p, mean, sd: f64) -> f64 {
	// bracket, then bisection with secant steps (Illinois)
	a, b := mean - 4 * sd, mean + 4 * sd
	fa := _meta_mix(m, what, i, a, true) - p
	for fa > 0 {
		a -= 4 * sd * 2
		fa = _meta_mix(m, what, i, a, true) - p
	}
	fb := _meta_mix(m, what, i, b, true) - p
	for fb < 0 {
		b += 4 * sd * 2
		fb = _meta_mix(m, what, i, b, true) - p
	}
	side := 0
	for _ in 0 ..< 200 {
		c := (a * fb - b * fa) / (fb - fa)
		if !(c > a && c < b) {c = 0.5 * (a + b)}
		fc := _meta_mix(m, what, i, c, true) - p
		if fc == 0 {return c}
		if (fc > 0) == (fb > 0) {
			b, fb = c, fc
			if side == -1 {fa *= 0.5}
			side = -1
		} else {
			a, fa = c, fc
			if side == 1 {fb *= 0.5}
			side = 1
		}
		if b - a <= 1e-13 * max(abs(a), abs(b), sd * 1e-3) {break}
	}
	return 0.5 * (a + b)
}

@(private = "file")
_meta_summary :: proc(m: ^Bayes_Meta, what: _Meta_What, i: int) -> (s: Meta_Summary) {
	e1 := _meta_moment(m, what, i, 1)
	e2 := _meta_moment(m, what, i, 2)
	s.mean = e1
	s.sd = math.sqrt(max(e2 - e1 * e1, 0))
	if what == .Tau {
		s.median = bayes_meta_tau_quantile(m^, 0.5)
		s.lower = bayes_meta_tau_quantile(m^, 0.025)
		s.upper = bayes_meta_tau_quantile(m^, 0.975)
		return
	}
	s.median = _meta_quantile_from(m^, what, i, 0.5, s.mean, s.sd)
	s.lower = _meta_quantile_from(m^, what, i, 0.025, s.mean, s.sd)
	s.upper = _meta_quantile_from(m^, what, i, 0.975, s.mean, s.sd)
	return
}
