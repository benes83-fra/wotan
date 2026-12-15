package bayes

import w "../core"
import la "../linalg"
import "../util"
import "core:math"
import "core:math/rand"
import "core:mem"

// Dynamic linear models (structural time series): the observation is the sum
// of a trend, a seasonal pattern, regression effects and noise,
//
//   y_t = μ_t + γ_t + x_tᵀβ + ε_t,            ε_t ~ N(0, σ_ε²)
//   μ_{t+1} = μ_t + ν_t + ξ_t,                ξ_t ~ N(0, σ_level²)
//   ν_{t+1} = ν_t + ζ_t,                      ζ_t ~ N(0, σ_slope²)
//   γ_{t+1} = -(γ_t + ... + γ_{t-s+2}) + ω_t, ω_t ~ N(0, σ_seasonal²)
//
// written as a state space model α_{t+1} = T α_t + η_t, y_t = z_tᵀ α_t + ε_t.
// The first state α_0 (level, slope, seasonal effects, β) has a flat prior,
// which makes the likelihood the exact diffuse likelihood of Durbin and
// Koopman (2012, section 7.2; statsmodels' UnobservedComponents). It is
// computed by de Jong's augmented Kalman filter, its gradient by the
// disturbance smoother. The standard deviations get Scale_Prior priors and
// are sampled by NUTS on the log scale; the states are drawn for every
// posterior draw by the simulation smoother of Durbin and Koopman (2002).
// Missing observations are NaN.

// The trend component
Dlm_Trend :: enum {
	Local_Level, // random walk level: μ_{t+1} = μ_t + ξ_t
	Local_Linear_Trend, // level and slope both random walks
	Smooth_Trend, // integrated random walk: μ_{t+1} = μ_t + ν_t, ν_{t+1} = ν_t + ζ_t
	Random_Walk_Drift, // μ_{t+1} = μ_t + ν + ξ_t with a constant slope ν
	Constant, // a constant level
	None, // no level (the series is centred, or the regressors hold an intercept)
}

// The components with a standard deviation, in the order of the parameters
Dlm_Component :: enum {
	Irregular, // σ_ε
	Level, // σ_level
	Slope, // σ_slope
	Seasonal, // σ_seasonal
}

Dlm_Spec :: struct {
	trend:          Dlm_Trend,
	seasonal:       int, // the period s >= 2 of a dummy seasonal; 0 = none
	fixed_seasonal: bool, // a seasonal pattern that does not change (σ_seasonal = 0)
	x:              []f64, // n x p regressors, row-major, with constant coefficients β; no NaN
	p:              int,
	priors:         [Dlm_Component]Scale_Prior, // on the standard deviations; scale 0 = Exponential with mean sd(y)
}

// The model of a series: its data, the state space matrices and the priors.
// Built by dlm_model; free with dlm_model_destroy.
Dlm_Model :: struct {
	y:                                        []f64, // n, NaN = missing
	x:                                        []f64, // n x p
	n, p, n_obs:                              int,
	dim:                                      int, // states
	trend:                                    Dlm_Trend,
	seasonal:                                 int,
	level_at, slope_at, seasonal_at, beta_at: int, // their positions in the state; -1 when absent
	z:                                        []f64, // the observation row without the regressors
	components:                               []Dlm_Component, // the parameters: Irregular first
	state_of:                                 []int, // per parameter: the state its disturbance enters (-1 for Irregular)
	priors:                                   []Scale_Prior, // per parameter
	// the transition T as its nonzero entries
	ti, tj:                                   []int,
	tv:                                       []f64,
	allocator:                                mem.Allocator,
}

dlm_model_destroy :: proc(m: ^Dlm_Model) {
	a := m.allocator
	delete(m.y, a)
	delete(m.x, a)
	delete(m.z, a)
	delete(m.components, a)
	delete(m.state_of, a)
	delete(m.priors, a)
	delete(m.ti, a)
	delete(m.tj, a)
	delete(m.tv, a)
	m^ = {}
}

// The model of y under spec (copies the data). ok = false for invalid input:
// y shorter than 2 or with infinite values, fewer observed values than states
// plus one, x not n x p or not finite, a period of 1 or less than 0, or an
// invalid prior (Jeffreys is bayes_meta's).
dlm_model :: proc(
	y: []f64,
	spec: Dlm_Spec,
	allocator := context.allocator,
) -> (
	m: Dlm_Model,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	n := len(y)
	p := spec.p
	if n < 2 || p < 0 || len(spec.x) != n * p {return}
	if spec.seasonal < 0 || spec.seasonal == 1 {return}
	n_obs := 0
	sum, ss := 0.0, 0.0
	for v in y {
		if math.is_inf(v) {return}
		if math.is_nan(v) {continue}
		n_obs += 1
		sum += v
	}
	if n_obs < 2 {return}
	mean := sum / f64(n_obs)
	for v in y {if !math.is_nan(v) {ss += (v - mean) * (v - mean)}}
	sy := math.sqrt(ss / f64(n_obs - 1))
	for v in spec.x {if !_finite1(v) {return}}

	level, slope := false, false
	level_var, slope_var := false, false
	switch spec.trend {
	case .Local_Level:
		level, level_var = true, true
	case .Local_Linear_Trend:
		level, slope, level_var, slope_var = true, true, true, true
	case .Smooth_Trend:
		level, slope, slope_var = true, true, true
	case .Random_Walk_Drift:
		level, slope, level_var = true, true, true
	case .Constant:
		level = true
	case .None:
	}
	dim := 0
	m.level_at, m.slope_at, m.seasonal_at, m.beta_at = -1, -1, -1, -1
	if level {m.level_at = dim; dim += 1}
	if slope {m.slope_at = dim; dim += 1}
	if spec.seasonal >= 2 {m.seasonal_at = dim; dim += spec.seasonal - 1}
	if p > 0 {m.beta_at = dim; dim += p}
	if dim == 0 || n_obs <= dim {return}

	comps := make([dynamic]Dlm_Component, 0, 4, context.temp_allocator)
	states := make([dynamic]int, 0, 4, context.temp_allocator)
	append(&comps, Dlm_Component.Irregular)
	append(&states, -1)
	if level_var {append(&comps, Dlm_Component.Level); append(&states, m.level_at)}
	if slope_var {append(&comps, Dlm_Component.Slope); append(&states, m.slope_at)}
	if spec.seasonal >= 2 && !spec.fixed_seasonal {
		append(&comps, Dlm_Component.Seasonal)
		append(&states, m.seasonal_at)
	}
	priors := make([]Scale_Prior, len(comps), context.temp_allocator)
	for c, i in comps {
		s := spec.priors[c]
		if s.kind == .Jeffreys {return}
		if s.scale == 0 && s.kind != .Improper_Uniform {
			if !(sy > 0) {return}
			s = {
				kind  = .Exponential,
				scale = sy,
			}
		} else if !_scale_prior_ok(s, false) {return}
		priors[i] = s
	}

	ti := make([dynamic]int, 0, 2 * dim, context.temp_allocator)
	tj := make([dynamic]int, 0, 2 * dim, context.temp_allocator)
	tv := make([dynamic]f64, 0, 2 * dim, context.temp_allocator)
	put :: proc(ti, tj: ^[dynamic]int, tv: ^[dynamic]f64, i, j: int, v: f64) {
		append(ti, i)
		append(tj, j)
		append(tv, v)
	}
	if level {put(&ti, &tj, &tv, m.level_at, m.level_at, 1)}
	if slope {
		put(&ti, &tj, &tv, m.level_at, m.slope_at, 1)
		put(&ti, &tj, &tv, m.slope_at, m.slope_at, 1)
	}
	if spec.seasonal >= 2 {
		g := m.seasonal_at
		for j in 0 ..< spec.seasonal - 1 {put(&ti, &tj, &tv, g, g + j, -1)}
		for j in 1 ..< spec.seasonal - 1 {put(&ti, &tj, &tv, g + j, g + j - 1, 1)}
	}
	for j in 0 ..< p {put(&ti, &tj, &tv, m.beta_at + j, m.beta_at + j, 1)}

	m.allocator = allocator
	m.n, m.p, m.n_obs, m.dim = n, p, n_obs, dim
	m.trend, m.seasonal = spec.trend, spec.seasonal if spec.seasonal >= 2 else 0
	m.y = make([]f64, n, allocator)
	copy(m.y, y)
	m.x = make([]f64, n * p, allocator)
	copy(m.x, spec.x)
	m.z = make([]f64, dim, allocator)
	if level {m.z[m.level_at] = 1}
	if spec.seasonal >= 2 {m.z[m.seasonal_at] = 1}
	m.components = make([]Dlm_Component, len(comps), allocator)
	copy(m.components, comps[:])
	m.state_of = make([]int, len(states), allocator)
	copy(m.state_of, states[:])
	m.priors = make([]Scale_Prior, len(priors), allocator)
	copy(m.priors, priors)
	m.ti = make([]int, len(ti), allocator)
	copy(m.ti, ti[:])
	m.tj = make([]int, len(tj), allocator)
	copy(m.tj, tj[:])
	m.tv = make([]f64, len(tv), allocator)
	copy(m.tv, tv[:])
	return m, true
}

// ---------------------------------------------------------------------------
// products with the sparse transition T (X is rows x c or rows x dim, row-major)

// out = T X (X is dim x c)
@(private = "file")
_t_x :: proc(m: ^Dlm_Model, x: []f64, c: int, out: []f64) {
	for &v in out[:m.dim * c] {v = 0}
	for e in 0 ..< len(m.tv) {
		row := out[m.ti[e] * c:][:c]
		src := x[m.tj[e] * c:][:c]
		v := m.tv[e]
		for k in 0 ..< c {row[k] += v * src[k]}
	}
}

// out = Tᵀ X (X is dim x c)
@(private = "file")
_tt_x :: proc(m: ^Dlm_Model, x: []f64, c: int, out: []f64) {
	for &v in out[:m.dim * c] {v = 0}
	for e in 0 ..< len(m.tv) {
		row := out[m.tj[e] * c:][:c]
		src := x[m.ti[e] * c:][:c]
		v := m.tv[e]
		for k in 0 ..< c {row[k] += v * src[k]}
	}
}

// out = X Tᵀ (X is rows x dim)
@(private = "file")
_x_tt :: proc(m: ^Dlm_Model, x: []f64, rows: int, out: []f64) {
	d := m.dim
	for &v in out[:rows * d] {v = 0}
	for r in 0 ..< rows {
		o := out[r * d:][:d]
		s := x[r * d:][:d]
		for e in 0 ..< len(m.tv) {o[m.ti[e]] += m.tv[e] * s[m.tj[e]]}
	}
}

// out = X T (X is rows x dim)
@(private = "file")
_x_t :: proc(m: ^Dlm_Model, x: []f64, rows: int, out: []f64) {
	d := m.dim
	for &v in out[:rows * d] {v = 0}
	for r in 0 ..< rows {
		o := out[r * d:][:d]
		s := x[r * d:][:d]
		for e in 0 ..< len(m.tv) {o[m.tj[e]] += m.tv[e] * s[m.ti[e]]}
	}
}

// the observation row z_t
@(private = "file")
_dlm_z :: proc(m: ^Dlm_Model, t: int, z: []f64) {
	copy(z, m.z)
	for j in 0 ..< m.p {z[m.beta_at + j] = m.x[t * m.p + j]}
}

@(private = "file")
_dot :: proc(a, b: []f64) -> f64 {
	s := 0.0
	for v, i in a {s += v * b[i]}
	return s
}

// ---------------------------------------------------------------------------
// the augmented Kalman filter and the disturbance smoother

// One run of the filter at given variances. a_t = a0_t + A_t δ is the
// predicted state given y_0..y_{t-1} and the first state δ; v_t = v0_t - V_t δ
// the innovation. δ | y ~ N(S⁻¹ s, S⁻¹) under the flat prior.
@(private = "file")
_Dlm_Run :: struct {
	m:           ^Dlm_Model,
	h:           f64, // σ_ε²
	q:           []f64, // dim: the state disturbance variances
	keep:        bool, // keep a0, A, P for smoothing
	K, V, v0, F: []f64, // n x dim, n x dim, n, n (F = 0 when y_t is missing)
	a0, A, P:    []f64, // n x dim, n x dim x dim, n x dim x dim (keep)
	ls:          []f64, // the Cholesky factor of S
	dhat:        []f64, // S⁻¹ s
	loglik:      f64,
	ok:          bool,
}

// variances: [σ_ε², then the state variances per parameter of the model]
@(private = "file")
_dlm_run_init :: proc(m: ^Dlm_Model, variances: []f64, keep: bool) -> (r: _Dlm_Run) {
	d, n := m.dim, m.n
	a := context.temp_allocator
	r.m = m
	r.keep = keep
	r.h = variances[0]
	r.q = make([]f64, d, a)
	for k in 1 ..< len(m.components) {r.q[m.state_of[k]] = variances[k]}
	r.K = make([]f64, n * d, a)
	r.V = make([]f64, n * d, a)
	r.v0 = make([]f64, n, a)
	r.F = make([]f64, n, a)
	if keep {
		r.a0 = make([]f64, n * d, a)
		r.A = make([]f64, n * d * d, a)
		r.P = make([]f64, n * d * d, a)
	}
	r.ls = make([]f64, d * d, a)
	r.dhat = make([]f64, d, a)
	return
}

@(private = "file")
_dlm_forward :: proc(r: ^_Dlm_Run) {
	m := r.m
	d, n := m.dim, m.n
	ta := context.temp_allocator
	P := make([]f64, d * d, ta)
	X := make([]f64, d * d, ta)
	a := make([]f64, d, ta)
	tmp := make([]f64, d, ta)
	A := make([]f64, d * d, ta)
	AX := make([]f64, d * d, ta)
	for i in 0 ..< d {A[i * d + i] = 1}
	// the rows V_t / √F_t with responses v0_t / √F_t: S = RᵀR, s = Rᵀz and
	// q0 - sᵀS⁻¹s is the residual sum of squares
	g := la.givens_lsq_init(d, ta)
	row := make([]f64, d, ta)
	z := make([]f64, d, ta)
	pz := make([]f64, d, ta)
	log_f := 0.0
	for t in 0 ..< n {
		_dlm_z(m, t, z)
		if r.keep {
			copy(r.a0[t * d:][:d], a)
			copy(r.A[t * d * d:][:d * d], A)
			copy(r.P[t * d * d:][:d * d], P)
		}
		yt := m.y[t]
		// P ← T P Tᵀ (+ Q below)
		_t_x(m, P, d, X)
		observed := !math.is_nan(yt)
		if observed {
			for i in 0 ..< d {pz[i] = _dot(P[i * d:][:d], z)}
			f := _dot(z, pz) + r.h
			v0 := yt - _dot(z, a)
			V := r.V[t * d:][:d]
			for k in 0 ..< d {
				acc := 0.0
				for i in 0 ..< d {acc += z[i] * A[i * d + k]}
				V[k] = acc
			}
			K := r.K[t * d:][:d]
			_t_x(m, pz, 1, K)
			for &v in K {v /= f}
			r.v0[t], r.F[t] = v0, f
			log_f += math.ln(f)
			sf := math.sqrt(f)
			for i in 0 ..< d {row[i] = V[i] / sf}
			la.givens_lsq_add(&g, row, v0 / sf)
			_t_x(m, a, 1, tmp)
			for i in 0 ..< d {a[i] = tmp[i] + K[i] * v0}
			_t_x(m, A, d, AX)
			for i in 0 ..< d {for k in 0 ..< d {A[i * d + k] = AX[i * d + k] - K[i] * V[k]}}
			_x_tt(m, X, d, P)
			for i in 0 ..< d {for j in 0 ..< d {P[i * d + j] -= f * K[i] * K[j]}}
		} else {
			r.F[t] = 0
			_t_x(m, a, 1, tmp)
			copy(a, tmp)
			_t_x(m, A, d, AX)
			copy(A, AX)
			_x_tt(m, X, d, P)
		}
		for i in 0 ..< d {
			P[i * d + i] += r.q[i]
			for j in 0 ..< i {
				v := 0.5 * (P[i * d + j] + P[j * d + i])
				P[i * d + j], P[j * d + i] = v, v
			}
		}
	}
	// δ̂ = R⁻¹z; the Cholesky factor of S is Rᵀ with its rows' signs made
	// positive; log |S| = 2 Σ log |R_ii|
	half_log_det := 0.0
	for i in 0 ..< d {
		rii := g.R[i * d + i]
		if !(abs(rii) > 1e-13 * math.sqrt(_dot(g.R[i * d:][:d], g.R[i * d:][:d])) + 1e-300) {
			r.ok = false
			r.loglik = math.NEG_INF_F64
			return
		}
		half_log_det += math.ln(abs(rii))
		sgn := 1.0 if rii > 0 else -1.0
		for j in 0 ..< d {r.ls[j * d + i] = sgn * g.R[i * d + j] if j >= i else 0}
	}
	la.givens_lsq_solve(g, r.dhat)
	r.loglik =
		-0.5 * f64(m.n_obs) * math.ln(2 * math.PI) -
		0.5 * log_f -
		0.5 * la.givens_lsq_rss(g) -
		half_log_det
	r.ok = true
}

// vᵀ S⁻¹ v
@(private = "file")
_dlm_quad :: proc(r: ^_Dlm_Run, v: []f64, work: []f64) -> f64 {
	copy(work, v)
	la.lower_solve(r.ls, r.m.dim, work)
	return _dot(work, work)
}

// The backward pass: d log p(y) / d(variance) per parameter (grad, optional)
// and, when r.keep, the smoothed states: mean n x dim and cov n x dim x dim
@(private = "file")
_dlm_backward :: proc(r: ^_Dlm_Run, grad: []f64, mean, cov: []f64) {
	m := r.m
	d, n := m.dim, m.n
	ta := context.temp_allocator
	rv := make([]f64, d, ta)
	RA := make([]f64, d * d, ta)
	Nm := make([]f64, d * d, ta)
	X := make([]f64, d * d, ta)
	Y := make([]f64, d * d, ta)
	tmp := make([]f64, d, ta)
	work := make([]f64, d, ta)
	U := make([]f64, d, ta)
	nk := make([]f64, d, ta)
	kn := make([]f64, d, ta)
	z := make([]f64, d, ta)
	nc := len(m.components)
	g := make([]f64, nc, ta)
	smooth := mean != nil
	B, PN, BL: []f64
	if smooth {
		B = make([]f64, d * d, ta)
		PN = make([]f64, d * d, ta)
		BL = make([]f64, d * d, ta)
	}
	for t := n - 1; t >= 0; t -= 1 {
		if grad != nil {
			// η_t: E[η_t² | y] - q = q² (E[r_t²] - N_t)
			for k in 1 ..< nc {
				c := m.state_of[k]
				row := RA[c * d:][:d]
				rh := rv[c] + _dot(row, r.dhat)
				g[k] += 0.5 * (rh * rh + _dlm_quad(r, row, work) - Nm[c * d + c])
			}
		}
		if r.F[t] > 0 {
			f := r.F[t]
			K := r.K[t * d:][:d]
			V := r.V[t * d:][:d]
			_dlm_z(m, t, z)
			u0 := r.v0[t] / f - _dot(K, rv)
			for k in 0 ..< d {
				acc := -V[k] / f
				for i in 0 ..< d {acc -= K[i] * RA[i * d + k]}
				U[k] = acc
			}
			for i in 0 ..< d {nk[i] = _dot(Nm[i * d:][:d], K)}
			if grad != nil {
				uh := u0 + _dot(U, r.dhat)
				g[0] += 0.5 * (uh * uh + _dlm_quad(r, U, work) - (1 / f + _dot(K, nk)))
			}
			// r ← Tᵀ r + z u0;  RA ← Tᵀ RA + z U
			_tt_x(m, rv, 1, tmp)
			for i in 0 ..< d {rv[i] = tmp[i] + z[i] * u0}
			_tt_x(m, RA, d, X)
			for i in 0 ..< d {for k in 0 ..< d {RA[i * d + k] = X[i * d + k] + z[i] * U[k]}}
			// N ← z zᵀ / f + Lᵀ N L with L = T - K zᵀ
			_x_t(m, Nm, d, X)
			for i in 0 ..< d {for j in 0 ..< d {X[i * d + j] -= nk[i] * z[j]}}
			_tt_x(m, X, d, Y)
			for j in 0 ..< d {
				acc := 0.0
				for i in 0 ..< d {acc += K[i] * X[i * d + j]}
				kn[j] = acc
			}
			for i in 0 ..< d {
				for j in 0 ..< d {Nm[i * d + j] = Y[i * d + j] - z[i] * kn[j] + z[i] * z[j] / f}
			}
		} else {
			_tt_x(m, rv, 1, tmp)
			copy(rv, tmp)
			_tt_x(m, RA, d, X)
			copy(RA, X)
			_x_t(m, Nm, d, X)
			_tt_x(m, X, d, Nm)
		}
		for i in 0 ..< d {
			for j in 0 ..< i {
				v := 0.5 * (Nm[i * d + j] + Nm[j * d + i])
				Nm[i * d + j], Nm[j * d + i] = v, v
			}
		}
		if smooth {
			// α̂_t = a0 + P r + (A + P RA) δ;  Var = P - P N P + B S⁻¹ Bᵀ
			P := r.P[t * d * d:][:d * d]
			A := r.A[t * d * d:][:d * d]
			a0 := r.a0[t * d:][:d]
			mt := mean[t * d:][:d]
			for i in 0 ..< d {
				pr := _dot(P[i * d:][:d], rv)
				for k in 0 ..< d {
					acc := A[i * d + k]
					for j in 0 ..< d {acc += P[i * d + j] * RA[j * d + k]}
					B[i * d + k] = acc
				}
				mt[i] = a0[i] + pr + _dot(B[i * d:][:d], r.dhat)
			}
			for i in 0 ..< d {
				for j in 0 ..< d {
					acc := 0.0
					for k in 0 ..< d {acc += P[i * d + k] * Nm[k * d + j]}
					PN[i * d + j] = acc
				}
			}
			// BL = B L⁻ᵀ row by row: solve L x = B_iᵀ
			for i in 0 ..< d {
				row := BL[i * d:][:d]
				copy(row, B[i * d:][:d])
				la.lower_solve(r.ls, d, row)
			}
			ct := cov[t * d * d:][:d * d]
			for i in 0 ..< d {
				for j in 0 ..= i {
					acc := P[i * d + j] + _dot(BL[i * d:][:d], BL[j * d:][:d])
					for k in 0 ..< d {acc -= PN[i * d + k] * P[k * d + j]}
					ct[i * d + j], ct[j * d + i] = acc, acc
				}
			}
		}
	}
	if grad != nil {copy(grad, g)}
}

@(private = "file")
_dlm_variances_ok :: proc(m: ^Dlm_Model, sd: []f64) -> bool {
	if len(sd) != len(m.components) {return false}
	if !(sd[0] > 0) || !_finite1(sd[0]) {return false}
	for v in sd[1:] {if !(v >= 0) || !_finite1(v) {return false}}
	return true
}

// The exact diffuse log likelihood log p(y | σ) at the standard deviations sd
// (one per m.components, in that order), and its gradient with respect to sd
// in grad when grad is not nil. -Inf when the data do not determine the first
// state; NaN for invalid sd (σ_ε must be > 0, the others >= 0).
dlm_log_likelihood :: proc(m: ^Dlm_Model, sd: []f64, grad: []f64 = nil) -> f64 {
	if !_dlm_variances_ok(m, sd) || (grad != nil && len(grad) != len(sd)) {return math.nan_f64()}
	w.TEMP_GUARD()
	nc := len(sd)
	vars := make([]f64, nc, context.temp_allocator)
	for v, i in sd {vars[i] = v * v}
	r := _dlm_run_init(m, vars, false)
	_dlm_forward(&r)
	if !r.ok {
		if grad != nil {for &g in grad {g = 0}}
		return r.loglik
	}
	if grad != nil {
		_dlm_backward(&r, grad, nil, nil)
		for &g, i in grad {g *= 2 * sd[i]}
	}
	return r.loglik
}

// The log posterior density of the log standard deviations θ = log σ (the
// order of m.components) with the Jacobian, for sample, laplace and
// bridge_sampling; data is ^Dlm_Model. Fills grad when it is not nil.
dlm_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	m := (^Dlm_Model)(data)
	nc := len(m.components)
	w.TEMP_GUARD()
	vars := make([]f64, nc, context.temp_allocator)
	lp := 0.0
	for i in 0 ..< nc {
		if !_finite1(x[i]) {return math.NEG_INF_F64}
		vars[i] = math.exp(2 * x[i])
	}
	r := _dlm_run_init(m, vars, false)
	_dlm_forward(&r)
	if !r.ok || !_finite1(r.loglik) {return math.NEG_INF_F64}
	if grad != nil {_dlm_backward(&r, grad, nil, nil)}
	lp = r.loglik
	for i in 0 ..< nc {
		s := math.exp(x[i])
		pl, dpl := _scale_prior_log(m.priors[i], s)
		lp += pl + x[i]
		if grad != nil {grad[i] = grad[i] * 2 * vars[i] + dpl * s + 1}
	}
	return lp
}

// The states given y at fixed standard deviations, with the first state's
// uncertainty: mean n x dim and cov n x dim x dim, row-major. Free with
// dlm_smoothed_destroy.
Dlm_Smoothed :: struct {
	n, dim:    int,
	mean:      []f64,
	cov:       []f64,
	allocator: mem.Allocator,
}

dlm_smoothed_destroy :: proc(s: ^Dlm_Smoothed) {
	delete(s.mean, s.allocator)
	delete(s.cov, s.allocator)
	s^ = {}
}

// The smoothed states E[α_t | y, σ] and Var[α_t | y, σ] at the standard
// deviations sd (statsmodels' smoothed_state and smoothed_state_cov). ok =
// false for invalid sd or when the data do not determine the first state.
dlm_smooth :: proc(
	m: ^Dlm_Model,
	sd: []f64,
	allocator := context.allocator,
) -> (
	s: Dlm_Smoothed,
	ok: bool,
) {
	if !_dlm_variances_ok(m, sd) {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	vars := make([]f64, len(sd), context.temp_allocator)
	for v, i in sd {vars[i] = v * v}
	r := _dlm_run_init(m, vars, true)
	_dlm_forward(&r)
	if !r.ok {return}
	d := m.dim
	s = {m.n, d, make([]f64, m.n * d, allocator), make([]f64, m.n * d * d, allocator), allocator}
	_dlm_backward(&r, nil, s.mean, s.cov)
	return s, true
}

// One draw of the states given y (n x dim into out) by the simulation
// smoother, from a run that kept its states; uses context.random_generator.
@(private = "file")
_dlm_draw :: proc(r: ^_Dlm_Run, out: []f64) {
	m := r.m
	d, n := m.dim, m.n
	ta := context.temp_allocator
	z := make([]f64, d, ta)
	tmp := make([]f64, d, ta)
	alpha := make([]f64, d, ta)
	a := make([]f64, d, ta)
	v := make([]f64, n, ta)
	ap := make([]f64, n * d, ta) // a_t of the corrected series
	// δ̃ ~ N(δ̂, S⁻¹): δ̂ + L⁻ᵀ e
	delta := make([]f64, d, ta)
	for &e in delta {e = rand.norm_float64()}
	la.lower_t_solve(r.ls, d, delta)
	for i in 0 ..< d {delta[i] += r.dhat[i]}
	// α⁺ from the model with α_0 = 0, stored in out; ỹ = y - y⁺ in v
	sh := math.sqrt(r.h)
	for t in 0 ..< n {
		copy(out[t * d:][:d], alpha)
		_dlm_z(m, t, z)
		if r.F[t] > 0 {v[t] = m.y[t] - (_dot(z, alpha) + sh * rand.norm_float64())}
		_t_x(m, alpha, 1, tmp)
		for i in 0 ..< d {
			alpha[i] = tmp[i]
			if r.q[i] > 0 {alpha[i] += math.sqrt(r.q[i]) * rand.norm_float64()}
		}
	}
	// the conditional smoother of ỹ given α_0 = δ̃
	copy(a, delta)
	for t in 0 ..< n {
		copy(ap[t * d:][:d], a)
		_dlm_z(m, t, z)
		_t_x(m, a, 1, tmp)
		if r.F[t] > 0 {
			v[t] -= _dot(z, a)
			K := r.K[t * d:][:d]
			for i in 0 ..< d {a[i] = tmp[i] + K[i] * v[t]}
		} else {
			copy(a, tmp)
		}
	}
	rv := make([]f64, d, ta)
	for t := n - 1; t >= 0; t -= 1 {
		if r.F[t] > 0 {
			_dlm_z(m, t, z)
			u := v[t] / r.F[t] - _dot(r.K[t * d:][:d], rv)
			_tt_x(m, rv, 1, tmp)
			for i in 0 ..< d {rv[i] = tmp[i] + z[i] * u}
		} else {
			_tt_x(m, rv, 1, tmp)
			copy(rv, tmp)
		}
		P := r.P[t * d * d:][:d * d]
		o := out[t * d:][:d]
		for i in 0 ..< d {o[i] += ap[t * d + i] + _dot(P[i * d:][:d], rv)}
	}
}

// draws x n x dim states given y at the standard deviations sd, by the
// simulation smoother (Durbin and Koopman 2002) with the first state drawn
// from its posterior; uses context.random_generator. nil for invalid input.
dlm_simulate_states :: proc(
	m: ^Dlm_Model,
	sd: []f64,
	draws: int,
	allocator := context.allocator,
) -> []f64 {
	if !_dlm_variances_ok(m, sd) || draws < 1 {return nil}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	vars := make([]f64, len(sd), context.temp_allocator)
	for v, i in sd {vars[i] = v * v}
	r := _dlm_run_init(m, vars, true)
	_dlm_forward(&r)
	if !r.ok {return nil}
	nd := m.n * m.dim
	out := make([]f64, draws * nd, allocator)
	for s in 0 ..< draws {
		w.TEMP_GUARD()
		_dlm_draw(&r, out[s * nd:][:nd])
	}
	return out
}

// The model of y extended by h missing values (and x by x_future, h x p)
@(private = "file")
_dlm_extend :: proc(
	m: ^Dlm_Model,
	h: int,
	x_future: []f64,
	allocator: mem.Allocator,
) -> (
	e: Dlm_Model,
	ok: bool,
) {
	if h < 1 || len(x_future) != h * m.p {return}
	for v in x_future {if !_finite1(v) {return}}
	e = m^
	e.n = m.n + h
	e.y = make([]f64, e.n, allocator)
	copy(e.y, m.y)
	for t in m.n ..< e.n {e.y[t] = math.nan_f64()}
	e.x = make([]f64, e.n * m.p, allocator)
	copy(e.x, m.x)
	copy(e.x[m.n * m.p:], x_future)
	return e, true
}

// The forecast of y_n .. y_{n+h-1} at fixed standard deviations sd: the
// predictive means and variances (with the irregular), as statsmodels'
// get_forecast. x_future holds h x p regressors. ok = false for invalid input.
dlm_predict :: proc(
	m: ^Dlm_Model,
	sd: []f64,
	h: int,
	x_future: []f64 = nil,
	allocator := context.allocator,
) -> (
	mean, variance: []f64,
	ok: bool,
) {
	if !_dlm_variances_ok(m, sd) {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	e := _dlm_extend(m, h, x_future, context.temp_allocator) or_return
	s := dlm_smooth(&e, sd, context.temp_allocator) or_return
	d := m.dim
	z := make([]f64, d, context.temp_allocator)
	mean = make([]f64, h, allocator)
	variance = make([]f64, h, allocator)
	for k in 0 ..< h {
		t := m.n + k
		_dlm_z(&e, t, z)
		mean[k] = _dot(z, s.mean[t * d:][:d])
		c := s.cov[t * d * d:][:d * d]
		acc := sd[0] * sd[0]
		for i in 0 ..< d {acc += z[i] * _dot(c[i * d:][:d], z)}
		variance[k] = acc
	}
	return mean, variance, true
}

// ---------------------------------------------------------------------------
// the posterior

Dlm_Options :: struct {
	sample: Sample_Options, // NUTS by default; has_gradient is set
	prob:   f64, // the summaries' interval probability; 0 = 0.95
}

// The posterior: draws of the standard deviations and of the states. Free
// with dlm_destroy.
Dlm_Fit :: struct {
	model:     Dlm_Model,
	sample:    Sample_Result, // the sampler's draws of log σ, with its statistics
	sd:        []f64, // S x k: the standard deviations, columns in model.components order
	summary:   []Chain_Summary, // per standard deviation
	level:     []f64, // S x n: μ_t per draw; nil without a level
	slope:     []f64, // S x n: ν_t; nil without a slope
	seasonal:  []f64, // S x n: γ_t; nil without a seasonal
	beta:      []f64, // S x p: the regression coefficients
	state:     []f64, // S x dim: the last state α_{n-1}, for dlm_forecast
	allocator: mem.Allocator,
}

dlm_destroy :: proc(f: ^Dlm_Fit) {
	a := f.allocator
	dlm_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.sd, a)
	delete(f.summary, a)
	delete(f.level, a)
	delete(f.slope, a)
	delete(f.seasonal, a)
	delete(f.beta, a)
	delete(f.state, a)
	f^ = {}
}

// The posterior of the model of y under spec: NUTS on the log standard
// deviations (chains start at log(sd(y) / 2) unless options.sample.init is
// set), then one draw of the states per posterior draw by the simulation
// smoother. Draws are reproducible from context.random_generator and do not
// depend on the number of threads. ok = false for invalid input or when
// sampling fails.
dlm :: proc(
	y: []f64,
	spec: Dlm_Spec,
	options := Dlm_Options{},
	allocator := context.allocator,
) -> (
	fit: Dlm_Fit,
	ok: bool,
) {
	m := dlm_model(y, spec, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	mp := &fit.model
	nc := len(m.components)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	so := options.sample
	so.has_gradient = true
	if so.init == nil {
		sum, ss, k := 0.0, 0.0, 0
		for v in m.y {if !math.is_nan(v) {sum += v; k += 1}}
		mu := sum / f64(k)
		for v in m.y {if !math.is_nan(v) {ss += (v - mu) * (v - mu)}}
		init := make([]f64, nc, context.temp_allocator)
		for &v in init {v = math.ln(0.5 * math.sqrt(ss / f64(k - 1)))}
		so.init = init
	}
	sres, sok := sample(dlm_log_density, mp, nc, so, allocator)
	if !sok {
		dlm_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	S := sres.chains * sres.draws
	fit.sd = make([]f64, S * nc, allocator)
	for i in 0 ..< S * nc {fit.sd[i] = math.exp(sres.samples[i])}
	view := sres
	view.samples = fit.sd
	prob := options.prob if options.prob > 0 else 0.95
	fit.summary = sample_summary(view, prob, allocator)
	n, d := m.n, m.dim
	if m.level_at >= 0 {fit.level = make([]f64, S * n, allocator)}
	if m.slope_at >= 0 {fit.slope = make([]f64, S * n, allocator)}
	if m.seasonal_at >= 0 {fit.seasonal = make([]f64, S * n, allocator)}
	if m.p > 0 {fit.beta = make([]f64, S * m.p, allocator)}
	fit.state = make([]f64, S * d, allocator)

	Job :: struct {
		fit:   ^Dlm_Fit,
		seeds: []u64,
		ok:    []bool,
	}
	job := Job {
		&fit,
		make([]u64, sres.chains, context.temp_allocator),
		make([]bool, sres.chains, context.temp_allocator),
	}
	for &s in job.seeds {s = rand.uint64()}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		f := jb.fit
		m := &f.model
		n, d, nc := m.n, m.dim, len(m.components)
		for c in begin ..< end {
			state := rand.create(jb.seeds[c])
			context.random_generator = rand.default_random_generator(&state)
			jb.ok[c] = true
			for i in 0 ..< f.sample.draws {
				w.TEMP_GUARD()
				s := c * f.sample.draws + i
				vars := make([]f64, nc, context.temp_allocator)
				for k in 0 ..< nc {vars[k] = f.sd[s * nc + k] * f.sd[s * nc + k]}
				r := _dlm_run_init(m, vars, true)
				_dlm_forward(&r)
				if !r.ok {jb.ok[c] = false; break}
				alpha := make([]f64, n * d, context.temp_allocator)
				_dlm_draw(&r, alpha)
				for t in 0 ..< n {
					if f.level != nil {f.level[s * n + t] = alpha[t * d + m.level_at]}
					if f.slope != nil {f.slope[s * n + t] = alpha[t * d + m.slope_at]}
					if f.seasonal != nil {f.seasonal[s * n + t] = alpha[t * d + m.seasonal_at]}
				}
				for j in 0 ..< m.p {f.beta[s * m.p + j] = alpha[m.beta_at + j]}
				copy(f.state[s * d:][:d], alpha[(n - 1) * d:][:d])
			}
		}
	}
	util.parallel_for(sres.chains, &job, body, 1 if so.serial else sres.chains)
	for v in job.ok {
		if !v {
			dlm_destroy(&fit)
			return {}, false
		}
	}
	return fit, true
}

// Draws from the posterior predictive distribution of y_n .. y_{n+h-1}: S x h,
// one path per posterior draw, from its last state with fresh disturbances
// and irregular; x_future holds h x p regressors. Uses
// context.random_generator. nil for invalid input.
dlm_forecast :: proc(
	fit: ^Dlm_Fit,
	h: int,
	x_future: []f64 = nil,
	allocator := context.allocator,
) -> []f64 {
	m := &fit.model
	if h < 1 || len(x_future) != h * m.p || fit.state == nil {return nil}
	for v in x_future {if !_finite1(v) {return nil}}
	d, nc := m.dim, len(m.components)
	S := len(fit.state) / d
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	out := make([]f64, S * h, allocator)
	alpha := make([]f64, d, context.temp_allocator)
	tmp := make([]f64, d, context.temp_allocator)
	z := make([]f64, d, context.temp_allocator)
	q := make([]f64, d, context.temp_allocator)
	for s in 0 ..< S {
		copy(alpha, fit.state[s * d:][:d])
		for &v in q {v = 0}
		for k in 1 ..< nc {q[m.state_of[k]] = fit.sd[s * nc + k]}
		for k in 0 ..< h {
			_t_x(m, alpha, 1, tmp)
			for i in 0 ..< d {
				alpha[i] = tmp[i]
				if q[i] > 0 {alpha[i] += q[i] * rand.norm_float64()}
			}
			copy(z, m.z)
			for j in 0 ..< m.p {z[m.beta_at + j] = x_future[k * m.p + j]}
			out[s * h + k] = _dot(z, alpha) + fit.sd[s * nc] * rand.norm_float64()
		}
	}
	return out
}
