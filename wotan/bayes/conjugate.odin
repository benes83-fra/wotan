package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "core:math"

// Conjugate models: a prior from a family that the likelihood keeps closed,
// so the posterior is in the same family and everything is in closed form.
// For each model:
//
// - <model>_posterior(prior, data) -> (posterior, ok): the updated
//   distribution. ok = false for invalid data or a posterior that is not
//   proper (an improper prior with too little data).
// - <model>_predictive(posterior, ...): the distribution of new data.
// - <model>_log_evidence(prior, data): the log marginal likelihood
//   log p(data) = log ∫ p(data | θ) p(θ) dθ, which compares models by Bayes
//   factors. NaN for an improper prior.
//
// The models, by likelihood (prior -> posterior, predictive):
//
//   binomial          Beta -> Beta, Beta_Binomial
//   poisson           Gamma on the rate (with exposures) -> Gamma, Negative_Binomial
//   exponential       Gamma on the rate -> Gamma, Lomax (as Gen_Pareto)
//   normal_mean       Normal on the mean, known σ -> Normal, Normal
//   normal            Normal_Inverse_Gamma on (μ, σ²) -> Normal_Posterior (marginals Scaled_T, Inverse_Gamma)
//   mv_normal         Normal_Inverse_Wishart on (μ, Σ) -> Mv_Normal_Posterior (marginals Mv_T, Inverse_Wishart)
//   multinomial       Dirichlet -> Dirichlet
//
// Gamma priors use stats' parametrization by shape and scale; the rate
// is 1 / scale, and a scale of +Inf is a rate of 0.

// ---------------------------------------------------------------------------
// Binomial with a beta prior

// Beta{a + successes, b + failures}. The prior may be improper (a, b >= 0,
// Haldane's Beta(0, 0)) as long as the posterior has both shapes > 0.
binomial_posterior :: proc(
	prior: st.Beta,
	successes, trials: int,
) -> (
	posterior: st.Beta,
	ok: bool,
) {
	if !(prior.a >= 0 && prior.b >= 0) ||
	   math.is_inf(prior.a) ||
	   math.is_inf(prior.b) {return {}, false}
	if trials < 0 || successes < 0 || successes > trials {return {}, false}
	posterior = st.Beta{prior.a + f64(successes), prior.b + f64(trials - successes)}
	return posterior, posterior.a > 0 && posterior.b > 0
}

// The number of successes in `trials` new trials
binomial_predictive :: proc(posterior: st.Beta, trials: int) -> st.Beta_Binomial {
	return st.Beta_Binomial{trials, posterior.a, posterior.b}
}

// log P(successes | trials): the beta-binomial probability under the prior
binomial_log_evidence :: proc(prior: st.Beta, successes, trials: int) -> f64 {
	return st.beta_binomial_logpmf(st.Beta_Binomial{trials, prior.a, prior.b}, f64(successes))
}

// ---------------------------------------------------------------------------
// Poisson with a gamma prior on the rate

// the rate 1/scale of a gamma prior (0 for scale +Inf); false when invalid
@(private = "file")
_gamma_rate :: proc(prior: st.Gamma) -> (rate: f64, ok: bool) {
	if !(prior.shape >= 0) || math.is_inf(prior.shape) || !(prior.scale > 0) {return 0, false}
	return 1 / prior.scale, true
}

// Counts y_i observed over exposures t_i (nil = 1 each: one count per unit
// of time, area, ...): Gamma{α + Σy, 1 / (β + Σt)} for the prior
// Gamma{α, 1/β}. The prior may be improper (α >= 0, β >= 0).
poisson_posterior :: proc(
	prior: st.Gamma,
	counts: []int,
	exposure: []f64 = nil,
) -> (
	posterior: st.Gamma,
	ok: bool,
) {
	beta, pok := _gamma_rate(prior)
	sy, st_ := _poisson_sums(counts, exposure) or_return
	if !pok {return {}, false}
	posterior = st.Gamma{prior.shape + sy, 1 / (beta + st_)}
	return posterior, posterior.shape > 0 && beta + st_ > 0
}

@(private = "file")
_poisson_sums :: proc(counts: []int, exposure: []f64) -> (sy, sum_t: f64, ok: bool) {
	if exposure != nil && len(exposure) != len(counts) {return 0, 0, false}
	for y, i in counts {
		t := exposure[i] if exposure != nil else 1
		if y < 0 || !(t > 0) || math.is_inf(t) {return 0, 0, false}
		sy += f64(y)
		sum_t += t
	}
	return sy, sum_t, true
}

// The count over a new exposure t: Negative_Binomial{α, 1 / (1 + t / β)}
// for the posterior Gamma{α, 1/β}
poisson_predictive :: proc(posterior: st.Gamma, exposure := 1.0) -> st.Negative_Binomial {
	return st.Negative_Binomial{posterior.shape, 1 / (1 + exposure * posterior.scale)}
}

// Σ (y_i log t_i - log y_i!) + α log β - log Γ(α) + log Γ(α + Σy)
// - (α + Σy) log(β + Σt)
poisson_log_evidence :: proc(prior: st.Gamma, counts: []int, exposure: []f64 = nil) -> f64 {
	beta, pok := _gamma_rate(prior)
	sy, sum_t, ok := _poisson_sums(counts, exposure)
	if !pok || !ok || !(prior.shape > 0) || !(beta > 0) {return math.nan_f64()}
	a := prior.shape
	l :=
		a * math.ln(beta) -
		st.log_gamma(a) +
		st.log_gamma(a + sy) -
		(a + sy) * math.ln(beta + sum_t)
	for y, i in counts {
		if exposure != nil {l += f64(y) * math.ln(exposure[i])}
		l -= st.log_gamma(f64(y) + 1)
	}
	return l
}

// ---------------------------------------------------------------------------
// Exponential with a gamma prior on the rate

// Waiting times x_i > 0: Gamma{α + n, 1 / (β + Σx)} for the prior
// Gamma{α, 1/β}; the prior may be improper (α >= 0, β >= 0).
exponential_posterior :: proc(prior: st.Gamma, x: []f64) -> (posterior: st.Gamma, ok: bool) {
	beta, pok := _gamma_rate(prior)
	sx := _positive_sum(x) or_return
	if !pok {return {}, false}
	posterior = st.Gamma{prior.shape + f64(len(x)), 1 / (beta + sx)}
	return posterior, posterior.shape > 0 && beta + sx > 0
}

@(private = "file")
_positive_sum :: proc(x: []f64) -> (s: f64, ok: bool) {
	for v in x {
		if !(v >= 0) || math.is_inf(v) {return 0, false}
		s += v
	}
	return s, true
}

// A new waiting time: the Lomax distribution α β^α / (β + x)^(α+1) for the
// posterior Gamma{α, 1/β}, which is Gen_Pareto{shape = 1/α, loc = 0,
// scale = β/α}
exponential_predictive :: proc(posterior: st.Gamma) -> st.Gen_Pareto {
	return st.Gen_Pareto{1 / posterior.shape, 0, 1 / (posterior.shape * posterior.scale)}
}

// α log β - log Γ(α) + log Γ(α + n) - (α + n) log(β + Σx)
exponential_log_evidence :: proc(prior: st.Gamma, x: []f64) -> f64 {
	beta, pok := _gamma_rate(prior)
	sx, ok := _positive_sum(x)
	if !pok || !ok || !(prior.shape > 0) || !(beta > 0) {return math.nan_f64()}
	a, n := prior.shape, f64(len(x))
	return a * math.ln(beta) - st.log_gamma(a) + st.log_gamma(a + n) - (a + n) * math.ln(beta + sx)
}

// ---------------------------------------------------------------------------
// Normal mean with known standard deviation

// mean and sum of squared deviations, two passes; false for an empty or
// non-finite x
@(private = "file")
_mean_ss :: proc(x: []f64) -> (mean, ss: f64, ok: bool) {
	if len(x) == 0 {return 0, 0, false}
	for v in x {
		if math.is_nan(v) || math.is_inf(v) {return 0, 0, false}
		mean += v
	}
	mean /= f64(len(x))
	for v in x {ss += (v - mean) * (v - mean)}
	return mean, ss, true
}

// The mean μ of normal data with known standard deviation sigma and the
// prior μ ~ prior: precisions add, Normal{(μ0/τ0² + n x̄/σ²) / P, 1/√P} with
// P = 1/τ0² + n/σ². prior.sigma = +Inf is the flat prior (posterior
// Normal{x̄, σ/√n}).
normal_mean_posterior :: proc(
	prior: st.Normal,
	x: []f64,
	sigma: f64,
) -> (
	posterior: st.Normal,
	ok: bool,
) {
	if !(prior.sigma > 0) || math.is_nan(prior.mu) || math.is_inf(prior.mu) {return {}, false}
	if !(sigma > 0) || math.is_inf(sigma) {return {}, false}
	xbar, _ := _mean_ss(x) or_return
	n := f64(len(x))
	if math.is_inf(prior.sigma) {return st.Normal{xbar, sigma / math.sqrt(n)}, true}
	p0 := 1 / (prior.sigma * prior.sigma)
	pd := n / (sigma * sigma)
	p := p0 + pd
	return st.Normal{(p0 * prior.mu + pd * xbar) / p, 1 / math.sqrt(p)}, true
}

// A new observation: Normal{μn, sqrt(τn² + σ²)}
normal_mean_predictive :: proc(posterior: st.Normal, sigma: f64) -> st.Normal {
	return st.Normal{posterior.mu, math.sqrt(posterior.sigma * posterior.sigma + sigma * sigma)}
}

// x ~ N(μ0 1, σ² I + τ0² 1 1ᵀ): -n/2 log(2πσ²) - 1/2 log(1 + nτ0²/σ²)
// - SS / (2σ²) - n (x̄ - μ0)² / (2(σ² + nτ0²)), SS = Σ(x_i - x̄)²
normal_mean_log_evidence :: proc(prior: st.Normal, x: []f64, sigma: f64) -> f64 {
	if !(prior.sigma > 0) ||
	   math.is_inf(prior.sigma) ||
	   math.is_nan(prior.mu) ||
	   math.is_inf(prior.mu) {
		return math.nan_f64()
	}
	if !(sigma > 0) || math.is_inf(sigma) {return math.nan_f64()}
	xbar, ss, ok := _mean_ss(x)
	if !ok {return math.nan_f64()}
	n := f64(len(x))
	s2, t2 := sigma * sigma, prior.sigma * prior.sigma
	d := xbar - prior.mu
	return(
		-0.5 * n * math.ln(2 * math.PI * s2) -
		0.5 * math.log1p(n * t2 / s2) -
		0.5 * ss / s2 -
		0.5 * n * d * d / (s2 + n * t2) \
	)
}

// ---------------------------------------------------------------------------
// Normal with unknown mean and variance

// The normal-inverse-gamma distribution of (μ, σ²): σ² ~ Inverse_Gamma{alpha,
// beta} and μ | σ² ~ N(mu, σ² / kappa); kappa is the prior's weight in
// observations.
Normal_Inverse_Gamma :: struct {
	mu:    f64,
	kappa: f64,
	alpha: f64,
	beta:  f64,
}

// The reference prior p(μ, σ²) ∝ 1/σ² (improper; kappa = 0, alpha = -1/2,
// beta = 0). Its posterior needs n >= 2 and gives the classical answers:
// the marginal of μ is x̄ + s/√n T with T ~ t(n-1), so its equal-tailed
// interval is the t confidence interval.
NORMAL_REFERENCE_PRIOR :: Normal_Inverse_Gamma{0, 0, -0.5, 0}

// The posterior of the normal model with its marginal and predictive
// distributions. All are values; nothing to free.
Normal_Posterior :: struct {
	params:     Normal_Inverse_Gamma, // the posterior's parameters
	mean:       st.Scaled_T, // μ: Scaled_T{2α, μn, sqrt(β / (α κ))}
	variance:   st.Inverse_Gamma, // σ²: Inverse_Gamma{α, β}
	predictive: st.Scaled_T, // a new observation: Scaled_T{2α, μn, sqrt(β (κ + 1) / (α κ))}
}

// κn = κ0 + n, μn = (κ0 μ0 + n x̄) / κn, αn = α0 + n/2,
// βn = β0 + SS/2 + κ0 n (x̄ - μ0)² / (2 κn). The prior may be improper
// (κ0 >= 0, β0 >= 0, any α0) as long as the posterior has κ, α, β > 0.
normal_posterior :: proc(
	prior: Normal_Inverse_Gamma,
	x: []f64,
) -> (
	post: Normal_Posterior,
	ok: bool,
) {
	if !(prior.kappa >= 0) || !(prior.beta >= 0) || math.is_nan(prior.alpha) {return {}, false}
	if math.is_inf(prior.kappa) ||
	   math.is_inf(prior.beta) ||
	   math.is_inf(prior.alpha) {return {}, false}
	if math.is_nan(prior.mu) || math.is_inf(prior.mu) {return {}, false}
	xbar, ss := _mean_ss(x) or_return
	n := f64(len(x))
	k := prior.kappa + n
	d := xbar - prior.mu
	p := Normal_Inverse_Gamma {
		mu    = (prior.kappa * prior.mu + n * xbar) / k if prior.kappa > 0 else xbar,
		kappa = k,
		alpha = prior.alpha + 0.5 * n,
		beta  = prior.beta + 0.5 * ss + 0.5 * prior.kappa * n * d * d / k,
	}
	if !(p.alpha > 0) || !(p.beta > 0) {return {}, false}
	return normal_inverse_gamma_marginals(p), true
}

// The marginal and predictive distributions of a normal-inverse-gamma
// distribution (kappa, alpha, beta > 0)
normal_inverse_gamma_marginals :: proc(p: Normal_Inverse_Gamma) -> Normal_Posterior {
	return Normal_Posterior {
		params = p,
		mean = st.Scaled_T{2 * p.alpha, p.mu, math.sqrt(p.beta / (p.alpha * p.kappa))},
		variance = st.Inverse_Gamma{p.alpha, p.beta},
		predictive = st.Scaled_T {
			2 * p.alpha,
			p.mu,
			math.sqrt(p.beta * (p.kappa + 1) / (p.alpha * p.kappa)),
		},
	}
}

// log Γ(αn) - log Γ(α0) + α0 log β0 - αn log βn + 1/2 log(κ0 / κn)
// - n/2 log(2π)
normal_log_evidence :: proc(prior: Normal_Inverse_Gamma, x: []f64) -> f64 {
	if !(prior.kappa > 0) || !(prior.alpha > 0) || !(prior.beta > 0) {return math.nan_f64()}
	post, ok := normal_posterior(prior, x)
	if !ok {return math.nan_f64()}
	p := post.params
	n := f64(len(x))
	return(
		st.log_gamma(p.alpha) -
		st.log_gamma(prior.alpha) +
		prior.alpha * math.ln(prior.beta) -
		p.alpha * math.ln(p.beta) +
		0.5 * math.ln(prior.kappa / p.kappa) -
		0.5 * n * math.ln(2 * math.PI) \
	)
}

// ---------------------------------------------------------------------------
// Multivariate normal with unknown mean and covariance

// The normal-inverse-Wishart distribution of (μ, Σ) for d-vectors:
// Σ ~ Inverse_Wishart{nu, psi} and μ | Σ ~ N(mu, Σ / kappa). psi is d x d,
// row-major.
Normal_Inverse_Wishart :: struct {
	mu:    []f64,
	kappa: f64,
	nu:    f64,
	psi:   []f64,
}

// The posterior of the multivariate normal model. params, mean and
// predictive own their slices; covariance views params.psi. Free with
// mv_normal_posterior_destroy.
Mv_Normal_Posterior :: struct {
	params:     Normal_Inverse_Wishart,
	mean:       st.Mv_T, // μ: Mv_T{ν - d + 1, μn, Ψn / (κn (ν - d + 1))}
	covariance: st.Inverse_Wishart, // Σ: Inverse_Wishart{νn, Ψn}
	predictive: st.Mv_T, // a new observation: Mv_T{ν - d + 1, μn, Ψn (κn + 1) / (κn (ν - d + 1))}
}

mv_normal_posterior_destroy :: proc(p: ^Mv_Normal_Posterior, allocator := context.allocator) {
	delete(p.params.mu, allocator)
	delete(p.params.psi, allocator)
	delete(p.mean.scale, allocator)
	delete(p.predictive.scale, allocator)
	p^ = {}
}

// the dimension of a normal-inverse-Wishart prior (0 when invalid); mu and
// psi may be nil (zero) for an improper prior
@(private = "file")
_niw_dim :: proc(prior: Normal_Inverse_Wishart, x: [][]f64) -> int {
	if len(x) == 0 {return 0}
	d := len(x[0])
	if d == 0 {return 0}
	if prior.mu != nil && len(prior.mu) != d {return 0}
	if prior.psi != nil && len(prior.psi) != d * d {return 0}
	if !(prior.kappa >= 0) ||
	   math.is_inf(prior.kappa) ||
	   math.is_nan(prior.nu) ||
	   math.is_inf(prior.nu) {
		return 0
	}
	for v in prior.mu {if math.is_nan(v) || math.is_inf(v) {return 0}}
	for v in prior.psi {if math.is_nan(v) || math.is_inf(v) {return 0}}
	for r in x {
		if len(r) != d {return 0}
		for v in r {if math.is_nan(v) || math.is_inf(v) {return 0}}
	}
	return d
}

// Rows x[i] of d values. κn = κ0 + n, νn = ν0 + n,
// μn = (κ0 μ0 + n x̄) / κn, Ψn = Ψ0 + S + κ0 n / κn (x̄ - μ0)(x̄ - μ0)ᵀ with
// S = Σ (x_i - x̄)(x_i - x̄)ᵀ. The prior may be improper: mu and psi nil
// mean zero, kappa = 0 and nu = -1 give the reference prior
// p(μ, Σ) ∝ |Σ|^(-(d+1)/2), whose marginal of μ is
// Mv_T{n - d, x̄, S / (n (n - d))}. ok = false unless νn > d - 1 and Ψn
// is positive definite.
mv_normal_posterior :: proc(
	prior: Normal_Inverse_Wishart,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	post: Mv_Normal_Posterior,
	ok: bool,
) {
	d := _niw_dim(prior, x)
	if d == 0 {return {}, false}
	n := f64(len(x))
	k := prior.kappa + n
	nu := prior.nu + n
	if !(nu > f64(d - 1)) {return {}, false}
	mu := make([]f64, d, allocator)
	psi := make([]f64, d * d, allocator)
	xbar := make([]f64, d, context.temp_allocator)
	defer delete(xbar, context.temp_allocator)
	for r in x {for v, j in r {xbar[j] += v}}
	for &v in xbar {v /= n}
	for r in x {
		for i in 0 ..< d {
			di := r[i] - xbar[i]
			for j in 0 ..< d {psi[i * d + j] += di * (r[j] - xbar[j])}
		}
	}
	for i in 0 ..< d {
		m0i := prior.mu[i] if prior.mu != nil else 0
		mu[i] = (prior.kappa * m0i + n * xbar[i]) / k if prior.kappa > 0 else xbar[i]
		for j in 0 ..< d {
			m0j := prior.mu[j] if prior.mu != nil else 0
			if prior.psi != nil {psi[i * d + j] += prior.psi[i * d + j]}
			if prior.kappa > 0 {
				psi[i * d + j] += prior.kappa * n / k * (xbar[i] - m0i) * (xbar[j] - m0j)
			}
		}
	}
	p := Normal_Inverse_Wishart{mu, k, nu, psi}
	post, ok = normal_inverse_wishart_marginals(p, allocator)
	if !ok {
		delete(mu, allocator)
		delete(psi, allocator)
		return {}, false
	}
	return post, true
}

// The marginal and predictive distributions of a normal-inverse-Wishart
// distribution (kappa > 0, nu > d - 1, psi positive definite). The result
// takes over p's slices (do not free them separately) and allocates the
// two t scale matrices; ok = false (nothing allocated) when p is invalid.
normal_inverse_wishart_marginals :: proc(
	p: Normal_Inverse_Wishart,
	allocator := context.allocator,
) -> (
	post: Mv_Normal_Posterior,
	ok: bool,
) {
	d := len(p.mu)
	if d == 0 || len(p.psi) != d * d || !(p.kappa > 0) || !(p.nu > f64(d - 1)) {return {}, false}
	{
		w.TEMP_GUARD()
		l := make([]f64, d * d, context.temp_allocator)
		copy(l, p.psi)
		if !la.chol_factor(l, d) {return {}, false}
	}
	df := p.nu - f64(d) + 1
	ms := make([]f64, d * d, allocator)
	ps := make([]f64, d * d, allocator)
	for v, i in p.psi {
		ms[i] = v / (p.kappa * df)
		ps[i] = v * (p.kappa + 1) / (p.kappa * df)
	}
	return Mv_Normal_Posterior {
			params = p,
			mean = st.Mv_T{df, p.mu, ms},
			covariance = st.Inverse_Wishart{p.nu, p.psi},
			predictive = st.Mv_T{df, p.mu, ps},
		},
		true
}

// -nd/2 log π + log Γ_d(νn/2) - log Γ_d(ν0/2) + ν0/2 log|Ψ0| - νn/2 log|Ψn|
// + d/2 log(κ0/κn); NaN unless the prior is proper (kappa > 0,
// nu > d - 1, psi positive definite)
mv_normal_log_evidence :: proc(prior: Normal_Inverse_Wishart, x: [][]f64) -> f64 {
	d := _niw_dim(prior, x)
	if d == 0 ||
	   prior.mu == nil ||
	   prior.psi == nil ||
	   !(prior.kappa > 0) ||
	   !(prior.nu > f64(d - 1)) {
		return math.nan_f64()
	}
	w.TEMP_GUARD()
	post, ok := mv_normal_posterior(prior, x, context.temp_allocator)
	if !ok {return math.nan_f64()}
	l0 := make([]f64, d * d, context.temp_allocator)
	ln := make([]f64, d * d, context.temp_allocator)
	copy(l0, prior.psi)
	copy(ln, post.params.psi)
	if !la.chol_factor(l0, d) || !la.chol_factor(ln, d) {return math.nan_f64()}
	ld0, ldn := 0.0, 0.0
	for i in 0 ..< d {
		ld0 += 2 * math.ln(l0[i * d + i])
		ldn += 2 * math.ln(ln[i * d + i])
	}
	n, fd := f64(len(x)), f64(d)
	p := post.params
	return(
		-0.5 * n * fd * math.ln(math.PI) +
		st.log_multigamma(0.5 * p.nu, d) -
		st.log_multigamma(0.5 * prior.nu, d) +
		0.5 * prior.nu * ld0 -
		0.5 * p.nu * ldn +
		0.5 * fd * math.ln(prior.kappa / p.kappa) \
	)
}

// ---------------------------------------------------------------------------
// Multinomial with a Dirichlet prior

// Dirichlet{α_i + c_i} for category counts c_i; the posterior's alpha is
// allocated (free with delete). The prior may be improper (α_i >= 0) as
// long as every posterior α_i > 0. The probabilities of the next
// observation's category are st.dirichlet_mean(posterior).
multinomial_posterior :: proc(
	prior: st.Dirichlet,
	counts: []int,
	allocator := context.allocator,
) -> (
	posterior: st.Dirichlet,
	ok: bool,
) {
	k := len(prior.alpha)
	if k < 2 || len(counts) != k {return {}, false}
	for a, i in prior.alpha {
		if !(a >= 0) ||
		   math.is_inf(a) ||
		   counts[i] < 0 ||
		   a + f64(counts[i]) <= 0 {return {}, false}
	}
	alpha := make([]f64, k, allocator)
	for a, i in prior.alpha {alpha[i] = a + f64(counts[i])}
	return st.Dirichlet{alpha}, true
}

// The Dirichlet-multinomial probability of the counts:
// log n! - Σ log c_i! + log Γ(A) - log Γ(A + n) + Σ (log Γ(α_i + c_i) - log Γ(α_i)),
// A = Σ α_i, n = Σ c_i
multinomial_log_evidence :: proc(prior: st.Dirichlet, counts: []int) -> f64 {
	k := len(prior.alpha)
	if k < 2 || len(counts) != k {return math.nan_f64()}
	A, n, l := 0.0, 0.0, 0.0
	for a, i in prior.alpha {
		if !(a > 0) || math.is_inf(a) || counts[i] < 0 {return math.nan_f64()}
		c := f64(counts[i])
		A += a
		n += c
		l += st.log_gamma(a + c) - st.log_gamma(a) - st.log_gamma(c + 1)
	}
	return l + st.log_gamma(n + 1) + st.log_gamma(A) - st.log_gamma(A + n)
}
