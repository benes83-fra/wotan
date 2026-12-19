package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "core:math"
import "core:mem"

// ============================================================================
// Bayesian ARMA models
// ============================================================================
// bayes_arma samples the posterior of an ARIMA(p, d, q) model,
//
//     x_t = Δ^d y_t,   x_t - μ = Σ_i φ_i (x_{t-i} - μ) + ε_t + Σ_j θ_j ε_{t-j},
//     ε_t ~ N(0, σ²),
//
// with the exact Gaussian likelihood: a Kalman filter from the stationary
// distribution (Harvey's state space form), as statsmodels' SARIMAX and
// R's arima(method = "ML"). Its gradient comes from the filter's
// forward-mode derivatives, so NUTS runs on the exact gradient.
//
// The parameters are sampled unconstrained: φ through its partial
// autocorrelations r_k = tanh(z_k) (Monahan 1984, Jones 1987), which
// keeps the process stationary, and θ the same way, which keeps it
// invertible. The priors:
// - every partial autocorrelation: (r + 1)/2 ~ beta(a, a) with a =
//   pacf_shape (1: uniform on (-1, 1), Jones's reference prior; for AR(1)
//   uniform on the stationary φ);
// - μ ~ N(x̄, (2.5 s_x)²) and σ exponential with mean s_x (x̄ and s_x of the
//   differenced series), as bayes_glm's defaults.

Arma_Options :: struct {
	d:           int, // differences before fitting
	no_mean:     bool, // μ = 0 (for example after differencing a series without drift)
	prior_mean:  Coef_Prior, // μ (Default: N(x̄, (2.5 s_x)²))
	prior_sigma: Scale_Prior, // σ (scale 0: exponential with mean s_x)
	pacf_shape:  f64, // a of the beta(a, a) prior of the partial autocorrelations (0 = 1)
	sample:      Sample_Options, // has_gradient is set
}

// The model as a log density of the unconstrained parameters: μ (unless
// no_mean), log σ, then the p and q values z = atanh(r) of the AR and MA
// partial autocorrelations. Free with bayes_arma_model_destroy.
Bayes_Arma_Model :: struct {
	x:           []f64, // the differenced series
	y:           []f64, // the original series
	p, q, d:     int,
	r:           int, // the state dimension max(p, q + 1)
	dim:         int,
	no_mean:     bool,
	prior_mean:  Coef_Prior, // resolved
	prior_sigma: Scale_Prior, // resolved
	pacf_shape:  f64,
	allocator:   mem.Allocator,
}

bayes_arma_model_destroy :: proc(m: ^Bayes_Arma_Model) {
	delete(m.x, m.allocator)
	delete(m.y, m.allocator)
	m^ = {}
}

// The model of y. ok = false for p, q or d negative, values not finite, a
// differenced series shorter than p + q + 2 or constant, or invalid priors.
bayes_arma_model :: proc(
	y: []f64,
	p, q: int,
	options := Arma_Options{},
	allocator := context.allocator,
) -> (
	m: Bayes_Arma_Model,
	ok: bool,
) {
	o := options
	if p < 0 || q < 0 || o.d < 0 || len(y) <= o.d {return}
	for v in y {if !_finite1(v) {return}}
	n := len(y) - o.d
	if n < p + q + 2 {return}
	a := o.pacf_shape if o.pacf_shape != 0 else 1
	if !(a > 0) || !_finite1(a) {return}
	m.x = make([]f64, n, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	cur := make([]f64, len(y), context.temp_allocator)
	copy(cur, y)
	for k in 0 ..< o.d {
		for i in 0 ..< len(y) - k - 1 {cur[i] = cur[i + 1] - cur[i]}
	}
	copy(m.x, cur[:n])
	m.y = make([]f64, len(y), allocator)
	copy(m.y, y)
	m.allocator = allocator
	xm, ss, _ := _mean_ss(m.x)
	sx := math.sqrt(ss / f64(n - 1))
	if !(sx > 0) {
		bayes_arma_model_destroy(&m)
		return {}, false
	}
	m.p, m.q, m.d, m.no_mean, m.pacf_shape = p, q, o.d, o.no_mean, a
	m.r = max(p, q + 1)
	m.dim = (0 if o.no_mean else 1) + 1 + p + q
	m.prior_mean = o.prior_mean
	if m.prior_mean.kind == .Default {m.prior_mean = {
			kind  = .Normal,
			loc   = xm,
			scale = 2.5 * sx,
		}}
	if m.prior_mean.kind == .Horseshoe {
		bayes_arma_model_destroy(&m)
		return {}, false
	}
	m.prior_sigma = o.prior_sigma
	if m.prior_sigma.scale == 0 &&
	   m.prior_sigma.kind != .Improper_Uniform &&
	   m.prior_sigma.kind != .Jeffreys {
		m.prior_sigma = {
			kind  = .Exponential,
			scale = sx,
		}
	}
	if m.prior_sigma.kind != .Jeffreys && !_scale_prior_ok(m.prior_sigma, false) {
		bayes_arma_model_destroy(&m)
		return {}, false
	}
	return m, true
}

// The coefficients from partial autocorrelations r (Durbin-Levinson), and
// d coef[i] / d r[k] into jac (m x m, row i) when not nil
@(private)
_pacf_to_coef :: proc(r: []f64, coef: []f64, jac: []f64) {
	m := len(r)
	if m == 0 {return}
	w.TEMP_GUARD()
	prev := make([]f64, m, context.temp_allocator)
	pj := make([]f64, m * m, context.temp_allocator)
	for &v in coef {v = 0}
	if jac != nil {for &v in jac {v = 0}}
	for k in 0 ..< m {
		copy(prev, coef)
		if jac != nil {copy(pj, jac)}
		coef[k] = r[k]
		if jac != nil {for c in 0 ..< m {jac[k * m + c] = 1 if c == k else 0}}
		for j in 0 ..< k {
			coef[j] = prev[j] - r[k] * prev[k - 1 - j]
			if jac != nil {
				for c in 0 ..< m {
					jac[j * m + c] = pj[j * m + c] - r[k] * pj[(k - 1 - j) * m + c]
				}
				jac[j * m + k] -= prev[k - 1 - j]
			}
		}
	}
}

// the natural parameters at x: μ, σ, φ, θ (and the partial
// autocorrelations, and their Jacobians when the slices are not nil)
@(private = "file")
_arma_unpack :: proc(
	m: ^Bayes_Arma_Model,
	x: []f64,
	phi, theta, r_ar, r_ma, jac_ar, jac_ma: []f64,
) -> (
	mu, sigma: f64,
) {
	k := 0
	if !m.no_mean {
		mu = x[0]
		k = 1
	}
	sigma = math.exp(x[k])
	k += 1
	for i in 0 ..< m.p {r_ar[i] = math.tanh(x[k + i])}
	for j in 0 ..< m.q {r_ma[j] = math.tanh(x[k + m.p + j])}
	_pacf_to_coef(r_ar, phi, jac_ar)
	_pacf_to_coef(r_ma, theta, jac_ma)
	for &v in theta {v = -v}
	for &v in jac_ma {v = -v}
	return
}

// The exact log likelihood at the natural parameters, and its gradient by
// μ, σ², φ (p) and θ (q) into g (2 + p + q) when not nil; pointwise
// one-step-ahead log densities into ll_t when not nil. False when the
// stationary covariance cannot be solved.
@(private)
_arma_loglik :: proc(
	x: []f64,
	mu, sigma: f64,
	phi, theta: []f64,
	g: []f64,
	ll_t: []f64,
	state_out: ^_Arma_State = nil,
) -> (
	ll: f64,
	ok: bool,
) {
	p, q := len(phi), len(theta)
	r := max(p, q + 1)
	n := len(x)
	w.TEMP_GUARD()
	ta := context.temp_allocator
	T := make([]f64, r * r, ta)
	R := make([]f64, r, ta)
	for i in 0 ..< p {T[i * r] = phi[i]}
	for i in 0 ..< r - 1 {T[i * r + i + 1] = 1}
	R[0] = 1
	for j in 0 ..< q {R[j + 1] = theta[j]}
	// the stationary covariance (in units of σ²): (I - T ⊗ T) vec P = vec RRᵀ
	r2 := r * r
	A := make([]f64, r2 * r2, ta)
	for i in 0 ..< r {
		for j in 0 ..< r {
			row := i * r + j
			for k in 0 ..< r {
				for l in 0 ..< r {A[row * r2 + k * r + l] = -T[i * r + k] * T[j * r + l]}
			}
			A[row * r2 + row] += 1
		}
	}
	piv := make([]int, r2, ta)
	if !la.lu_factor(A, r2, piv) {return 0, false}
	P := make([]f64, r2, ta)
	for i in 0 ..< r {for j in 0 ..< r {P[i * r + j] = R[i] * R[j]}}
	la.lu_solve_factored(A, r2, piv, P)
	nk := p + q // tangents of T and R; μ separately
	with_grad := g != nil
	dP := make([]f64, nk * r2, ta)
	da := make([]f64, (nk + 1) * r, ta) // tangent nk: μ
	dT := make([]f64, r2, ta)
	dR := make([]f64, r, ta)
	tmp := make([]f64, r2, ta)
	tmp2 := make([]f64, r2, ta)
	if with_grad {
		for k in 0 ..< nk {
			for &v in dT {v = 0}
			for &v in dR {v = 0}
			if k < p {dT[k * r] = 1} else {dR[k - p + 1] = 1}
			// rhs = dT P Tᵀ + T P dTᵀ + dR Rᵀ + R dRᵀ
			rhs := dP[k * r2:(k + 1) * r2]
			_mat_mul3(dT, P, T, r, tmp, tmp2, rhs, true)
			_mat_mul3(T, P, dT, r, tmp, tmp2, rhs, false)
			for i in 0 ..< r {for j in 0 ..< r {rhs[i * r + j] += dR[i] * R[j] + R[i] * dR[j]}}
			la.lu_solve_factored(A, r2, piv, rhs)
		}
	}
	for &v in g {v = 0}
	s2 := sigma * sigma
	a := make([]f64, r, ta)
	an := make([]f64, r, ta)
	M := make([]f64, r2, ta)
	dM := make([]f64, r2, ta)
	Pn := make([]f64, r2, ta)
	K := make([]f64, r, ta)
	dK := make([]f64, r, ta)
	g_s2 := 0.0
	ll = 0
	for t in 0 ..< n {
		F := P[0]
		v := x[t] - mu - a[0]
		lt := -0.5 * (math.ln(2 * math.PI) + math.ln(s2 * F) + v * v / (s2 * F))
		ll += lt
		if ll_t != nil {ll_t[t] = lt}
		// M = T P, K = M[:, 0] / F
		for i in 0 ..< r {
			for j in 0 ..< r {
				s := 0.0
				for k in 0 ..< r {s += T[i * r + k] * P[k * r + j]}
				M[i * r + j] = s
			}
			K[i] = M[i * r] / F
		}
		if with_grad {
			dl_dv := -v / (s2 * F)
			dl_dF := -0.5 * (1 / F - v * v / (s2 * F * F))
			g_s2 += -0.5 * (1 / s2 - v * v / (s2 * s2 * F))
			// μ: v = x - μ - a[0]
			dv_mu := -1 - da[nk * r]
			g[0] += dl_dv * dv_mu
			for k in 0 ..< nk {
				dvk := -da[k * r]
				dFk := dP[k * r2]
				g[2 + k] += dl_dv * dvk + dl_dF * dFk
			}
			// tangents of a and P
			for k in 0 ..< nk + 1 {
				dak := da[k * r:(k + 1) * r]
				dvk := -dak[0] - (1 if k == nk else 0)
				if k == nk {
					// μ: only a moves; P, K fixed
					for i in 0 ..< r {
						s := 0.0
						for j in 0 ..< r {s += T[i * r + j] * dak[j]}
						an[i] = s + K[i] * dvk
					}
					copy(dak, an)
					continue
				}
				for &e in dT {e = 0}
				for &e in dR {e = 0}
				if k < p {dT[k * r] = 1} else {dR[k - p + 1] = 1}
				dPk := dP[k * r2:(k + 1) * r2]
				dFk := dPk[0]
				// dM = dT P + T dP
				for i in 0 ..< r {
					for j in 0 ..< r {
						s := 0.0
						for l in 0 ..< r {s += dT[i * r + l] * P[l * r + j] + T[i * r + l] * dPk[l * r + j]}
						dM[i * r + j] = s
					}
					dK[i] = (dM[i * r] * F - M[i * r] * dFk) / (F * F)
				}
				// da' = dT a + T da + dK v + K dv
				for i in 0 ..< r {
					s := 0.0
					for j in 0 ..< r {s += dT[i * r + j] * a[j] + T[i * r + j] * dak[j]}
					an[i] = s + dK[i] * v + K[i] * dvk
				}
				// dP' = dM Tᵀ + M dTᵀ + dR Rᵀ + R dRᵀ - (dM0 M0ᵀ + M0 dM0ᵀ)/F + M0 M0ᵀ dF/F²
				for i in 0 ..< r {
					for j in 0 ..< r {
						s := 0.0
						for l in 0 ..< r {s += dM[i * r + l] * T[j * r + l] + M[i * r + l] * dT[j * r + l]}
						s += dR[i] * R[j] + R[i] * dR[j]
						s -= (dM[i * r] * M[j * r] + M[i * r] * dM[j * r]) / F
						s += M[i * r] * M[j * r] * dFk / (F * F)
						tmp[i * r + j] = s
					}
				}
				copy(dPk, tmp)
				copy(dak, an)
			}
		}
		// a' = T a + K v; P' = M Tᵀ + R Rᵀ - M0 M0ᵀ / F
		for i in 0 ..< r {
			s := 0.0
			for j in 0 ..< r {s += T[i * r + j] * a[j]}
			an[i] = s + K[i] * v
		}
		copy(a, an)
		for i in 0 ..< r {
			for j in 0 ..< r {
				s := 0.0
				for l in 0 ..< r {s += M[i * r + l] * T[j * r + l]}
				Pn[i * r + j] = s + R[i] * R[j] - M[i * r] * M[j * r] / F
			}
		}
		copy(P, Pn)
	}
	if with_grad {g[1] = g_s2}
	if state_out != nil {
		copy(state_out.a, a)
		copy(state_out.P, P)
	}
	return ll, true
}

// the filtered state after the last observation: mean a (r values) and
// covariance P (r x r, in units of σ²) of the next state, in slices of the
// caller
@(private)
_Arma_State :: struct {
	a, P: []f64,
}

// out += A B Cᵀ (first = true: out = A B Cᵀ), r x r
@(private = "file")
_mat_mul3 :: proc(A, B, C: []f64, r: int, tmp, tmp2, out: []f64, first: bool) {
	for i in 0 ..< r {
		for j in 0 ..< r {
			s := 0.0
			for k in 0 ..< r {s += A[i * r + k] * B[k * r + j]}
			tmp[i * r + j] = s
		}
	}
	for i in 0 ..< r {
		for j in 0 ..< r {
			s := 0.0
			for k in 0 ..< r {s += tmp[i * r + k] * C[j * r + k]}
			out[i * r + j] = s if first else out[i * r + j] + s
		}
	}
}

// The exact log likelihood of the model at its unconstrained parameters x
bayes_arma_log_likelihood :: proc(m: ^Bayes_Arma_Model, x: []f64) -> f64 {
	w.TEMP_GUARD()
	ta := context.temp_allocator
	phi := make([]f64, m.p, ta)
	theta := make([]f64, m.q, ta)
	ra := make([]f64, m.p, ta)
	rm := make([]f64, m.q, ta)
	mu, sigma := _arma_unpack(m, x, phi, theta, ra, rm, nil, nil)
	ll, ok := _arma_loglik(m.x, mu, sigma, phi, theta, nil, nil)
	return ll if ok else math.inf_f64(-1)
}

// The log posterior density (up to a constant; the priors' constants
// included) and its gradient: a Log_Density with data ^Bayes_Arma_Model
bayes_arma_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	m := (^Bayes_Arma_Model)(data)
	p, q := m.p, m.q
	w.TEMP_GUARD()
	ta := context.temp_allocator
	phi := make([]f64, p, ta)
	theta := make([]f64, q, ta)
	ra := make([]f64, p, ta)
	rm := make([]f64, q, ta)
	ja := make([]f64, p * p, ta)
	jm := make([]f64, q * q, ta)
	mu, sigma := _arma_unpack(
		m,
		x,
		phi,
		theta,
		ra,
		rm,
		ja if grad != nil else nil,
		jm if grad != nil else nil,
	)
	g := make([]f64, 2 + p + q, ta) if grad != nil else nil
	ll, ok := _arma_loglik(m.x, mu, sigma, phi, theta, g, nil)
	if !ok || !_finite1(ll) {return math.inf_f64(-1)}
	lp := ll
	k := 0 if m.no_mean else 1
	if grad != nil {for &v in grad {v = 0}}
	if !m.no_mean {
		l, dl := _coef_prior_log(m.prior_mean, 0, mu)
		lp += l
		if grad != nil {grad[0] = g[0] + dl}
	}
	// σ = e^x: the prior, its Jacobian σ, and dℓ/dσ² · 2σ²
	l, dl := _scale_prior_log(m.prior_sigma, sigma)
	lp += l + x[k]
	if grad != nil {grad[k] = dl * sigma + 1 + g[1] * 2 * sigma * sigma}
	// the partial autocorrelations: beta(a, a) on (r + 1)/2 and the
	// Jacobian 1 - r² of tanh
	a := m.pacf_shape
	lbeta := st.log_beta(a, a)
	pacf :: proc(r: f64, a, lbeta: f64) -> (lp, dz: f64) {
		u := 0.5 * (1 + r)
		lp = (a - 1) * math.ln(u * (1 - u)) - lbeta - math.LN2 + math.ln(1 - r * r)
		dz = -2 * a * r
		return
	}
	for i in 0 ..< p {
		lpi, dz := pacf(ra[i], a, lbeta)
		lp += lpi
		if grad != nil {
			// dℓ/dz_c = Σ_i dℓ/dφ_i dφ_i/dr_c (1 - r_c²)
			s := 0.0
			for j in 0 ..< p {s += g[2 + j] * ja[j * p + i]}
			grad[k + 1 + i] = s * (1 - ra[i] * ra[i]) + dz
		}
	}
	for i in 0 ..< q {
		lpi, dz := pacf(rm[i], a, lbeta)
		lp += lpi
		if grad != nil {
			s := 0.0
			for j in 0 ..< q {s += g[2 + p + j] * jm[j * q + i]}
			grad[k + 1 + p + i] = s * (1 - rm[i] * rm[i]) + dz
		}
	}
	return lp
}

// A fitted ARMA model. draws holds per draw μ (mean_index; -1 with
// no_mean), σ (sigma_index), φ_1 .. φ_p (ar_index) and θ_1 .. θ_q
// (ma_index). log_lik holds the one-step-ahead predictive log densities
// (S x n of the differenced series): their sum is the log likelihood;
// they are not leave-one-out terms. Free with bayes_arma_destroy.
Bayes_Arma :: struct {
	model:       Bayes_Arma_Model,
	sample:      Sample_Result,
	q:           int, // natural parameters per draw
	draws:       []f64,
	summary:     []Chain_Summary,
	log_lik:     []f64,
	mean_index:  int,
	sigma_index: int,
	ar_index:    int,
	ma_index:    int,
	allocator:   mem.Allocator,
}

bayes_arma_destroy :: proc(f: ^Bayes_Arma) {
	a := f.allocator
	bayes_arma_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.draws, a)
	delete(f.summary, a)
	delete(f.log_lik, a)
	f^ = {}
}

// Fits the ARIMA(p, d, q) model of y by NUTS (options.sample; chains start
// at the mean, the series' sd and zero partial autocorrelations). ok =
// false for invalid input (bayes_arma_model) or when sampling fails.
bayes_arma :: proc(
	y: []f64,
	p, q: int,
	options := Arma_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Arma,
	ok: bool,
) {
	m := bayes_arma_model(y, p, q, options, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	so := options.sample
	so.has_gradient = true
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	if so.init == nil && so.inits == nil {
		init := make([]f64, m.dim, context.temp_allocator)
		xm, ss, _ := _mean_ss(m.x)
		k := 0
		if !m.no_mean {init[0] = xm; k = 1}
		init[k] = 0.5 * math.ln(ss / f64(len(m.x) - 1))
		so.init = init
		if so.init_jitter == 0 {so.init_jitter = 0.5}
	}
	sres, sok := sample(bayes_arma_log_density, &fit.model, m.dim, so, allocator)
	if !sok {
		bayes_arma_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	_arma_finish(&fit)
	return fit, true
}

@(private = "file")
_arma_finish :: proc(fit: ^Bayes_Arma) {
	m := &fit.model
	a := fit.allocator
	p, q := m.p, m.q
	fit.mean_index = -1 if m.no_mean else 0
	k := 0 if m.no_mean else 1
	fit.sigma_index = k
	fit.ar_index = k + 1
	fit.ma_index = k + 1 + p
	fit.q = k + 1 + p + q
	r := fit.sample
	S := r.chains * r.draws
	n := len(m.x)
	fit.draws = make([]f64, S * fit.q, a)
	fit.log_lik = make([]f64, S * n, a)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(a))
	ta := context.temp_allocator
	phi := make([]f64, p, ta)
	theta := make([]f64, q, ta)
	ra := make([]f64, p, ta)
	rm := make([]f64, q, ta)
	for s in 0 ..< S {
		x := r.samples[s * m.dim:(s + 1) * m.dim]
		mu, sigma := _arma_unpack(m, x, phi, theta, ra, rm, nil, nil)
		d := fit.draws[s * fit.q:(s + 1) * fit.q]
		if !m.no_mean {d[0] = mu}
		d[k] = sigma
		copy(d[k + 1:], phi)
		copy(d[k + 1 + p:], theta)
		_arma_loglik(m.x, mu, sigma, phi, theta, nil, fit.log_lik[s * n:(s + 1) * n])
	}
	view := Sample_Result {
		dim     = fit.q,
		chains  = r.chains,
		draws   = r.draws,
		samples = fit.draws,
	}
	fit.summary = sample_summary(view, 0.95, a)
}

// Draws from the posterior predictive distribution of the next h values
// of the original series y (undifferenced): S x h, row-major. Per draw,
// the filtered state after the last observation is drawn and the model
// runs forward with new shocks.
bayes_arma_forecast :: proc(fit: ^Bayes_Arma, h: int, allocator := context.allocator) -> []f64 {
	m := &fit.model
	p, q, r := m.p, m.q, m.r
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S * max(h, 0), allocator)
	if h <= 0 {return out}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	// the last value of every differencing level
	d := m.d
	last := make([]f64, d, ta)
	{
		cur := make([]f64, len(m.y), ta)
		copy(cur, m.y)
		nn := len(m.y)
		for k in 0 ..< d {
			last[k] = cur[nn - 1]
			for i in 0 ..< nn - 1 {cur[i] = cur[i + 1] - cur[i]}
			nn -= 1
		}
	}
	lv := make([]f64, d, ta)
	alpha := make([]f64, r, ta)
	an := make([]f64, r, ta)
	L := make([]f64, r * r, ta)
	skip := make([]bool, r, ta)
	z := make([]f64, r, ta)
	T := make([]f64, r * r, ta)
	R := make([]f64, r, ta)
	stt := _Arma_State{make([]f64, r, ta), make([]f64, r * r, ta)}
	for s in 0 ..< S {
		dr := fit.draws[s * fit.q:(s + 1) * fit.q]
		mu := dr[fit.mean_index] if fit.mean_index >= 0 else 0
		sigma := dr[fit.sigma_index]
		phi := dr[fit.ar_index:fit.ar_index + p]
		theta := dr[fit.ma_index:fit.ma_index + q]
		_arma_loglik(m.x, mu, sigma, phi, theta, nil, nil, &stt)
		// α ~ N(a, σ² P)
		copy(L, stt.P)
		la.chol_factor_semidefinite(L, r, 1e-12, skip)
		for i in 0 ..< r {z[i] = st.normal_random(st.STANDARD_NORMAL)}
		for i in 0 ..< r {
			v := stt.a[i]
			for j in 0 ..= i {if !skip[j] {v += sigma * L[i * r + j] * z[j]}}
			alpha[i] = v
		}
		for &e in T {e = 0}
		for i in 0 ..< p {T[i * r] = phi[i]}
		for i in 0 ..< r - 1 {T[i * r + i + 1] = 1}
		R[0] = 1
		for j in 0 ..< q {R[j + 1] = theta[j]}
		for i in 1 ..< r {if i > q {R[i] = 0}}
		copy(lv, last)
		for t in 0 ..< h {
			if t > 0 {
				e := sigma * st.normal_random(st.STANDARD_NORMAL)
				for i in 0 ..< r {
					v := 0.0
					for j in 0 ..< r {v += T[i * r + j] * alpha[j]}
					an[i] = v + R[i] * e
				}
				copy(alpha, an)
			}
			val := mu + alpha[0]
			// undifference: level k = level k+1's new value + its last value
			for k := d - 1; k >= 0; k -= 1 {
				val += lv[k]
				lv[k] = val
			}
			out[s * h + t] = val
		}
	}
	return out
}
