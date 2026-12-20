package bayes

import w "../core"
import st "../stats"
import "../util"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

// ============================================================================
// Multivariate regression
// ============================================================================
// Several continuous responses of the same rows, modelled jointly, as brms's
// mvbind(y1, y2) ~ ... with set_rescor(TRUE):
//
//     y_i = (y_i1 .. y_ir) ~ N_r(μ_i, Σ)   or   t_r(ν, μ_i, Σ),
//     μ_ik = α_k + Σ_j β_kj x_kij + Σ_t (group-level effects of response k),
//     Σ = diag(σ) Ω diag(σ),
//
// with a residual sd σ_k per response and the residual correlation matrix
// Ω (LKJ(η) prior on its Cholesky factor, as brms). Each response has its
// own intercept, slopes and predictors (seemingly unrelated regressions
// when they differ). The Student t family is the multivariate t: one ν for
// all responses, so that an outlying row is outlying in all of them.
//
// Group-level terms: a term gives every response a varying intercept and
// varying slopes; by default the effects of all responses form one vector
// per group, u_g = diag(τ) L z_g, with one correlation matrix across
// responses (brms's (1 | p | g) in every formula): the correlation of two
// responses' school effects is part of the posterior. separate makes them
// independent across responses (brms's (1 | g)).
//
// Missing responses: NaN in y. A row's likelihood is the density of its
// observed responses (the marginal of N_r or t_r), so that rows with some
// responses missing still inform the others; bayes_mvreg_impute draws the
// missing values from their conditional distribution given the observed
// ones. Every row needs at least one observed response.
//
// The default priors are bayes_glm's Gaussian ones, response by response:
// α_k (at the centred predictors) N(ȳ_k, (2.5 s_k)²), slopes N(0, (2.5 s_k
// / sd(x_kj))²), σ_k and every τ of response k exponential with mean s_k
// (s_k = sd of response k's observed values), ν gamma(2, rate 0.1), LKJ(1)
// for the residual and group-level correlations.

Mvreg_Family :: enum {
	Gaussian,
	Student_T, // the multivariate t: one ν for all responses
}

// The predictors of one response: n x p row-major, without the intercept
// column (p may be 0)
Mvreg_X :: struct {
	x: []f64,
	p: int,
}

// A group-level term: the group (0 .. G-1) of every row, with a varying
// intercept (unless no_intercept) and varying slopes of the predictor
// columns in slopes (the same column index in every response's
// predictors) for every response. separate: no correlations between the
// responses' effects (one correlation matrix per response).
Mvreg_Group_Term :: struct {
	groups:       []int,
	no_intercept: bool,
	slopes:       []int,
	separate:     bool,
}

// The model's options. A Scale_Prior with scale 0 (the zero value) is the
// default above; Coef_Prior .Default as well (.Horseshoe is not supported).
Bayes_Mvreg_Options :: struct {
	family:          Mvreg_Family,
	groups:          []int, // shorthand for a first term with a varying intercept per response: the group 0 .. G-1 of every row
	terms:           []Mvreg_Group_Term, // group-level terms (after the one of groups)
	no_rescor:       bool, // independent residuals (brms's set_rescor(FALSE)): Ω = I
	prior:           Coef_Prior, // every slope
	prior_intercept: Coef_Prior, // every intercept (Default: per response)
	prior_sigma:     Scale_Prior, // every σ_k (default: exponential with mean s_k)
	prior_tau:       Scale_Prior, // every group-level sd (default: exponential with mean s_k of its response)
	prior_df:        Scale_Prior, // Student t ν (default gamma(2, rate 0.1))
	lkj_rescor:      f64, // the LKJ shape η of the residual correlations (0 = 1, uniform)
	lkj:             f64, // the LKJ shape η of the group-level correlations (0 = 1)
	sample:          Sample_Options, // chains, warmup, draws, ...; has_gradient is set
}

// A resolved group-level term of the model
Mvreg_Term :: struct {
	groups:    []int,
	n_groups:  int,
	d:         int, // coefficients per group
	first:     int, // its first parameter: d log τ, d(d-1)/2 correlation parameters, G d values z (group-major)
	response:  []int, // per coefficient: the response it enters
	column:    []int, // per coefficient: -1 for the intercept, else the predictor column
	user_term: int, // the term of options it comes from (separate terms give one per response)
}

// The model as a log density for sample, laplace, bridge_sampling and loo.
// The parameters, all unconstrained, in this order:
// - per response k: the intercept at the centred predictors and its p_k
//   slopes;
// - log σ_k (r values);
// - the residual correlations' Cholesky factor (r(r-1)/2 values, as Stan;
//   none with no_rescor or r = 1);
// - log ν (Student t);
// - per group-level term: log τ (d), the correlations' Cholesky factor
//   (d(d-1)/2) and the standardized effects z (G x d). A term's
//   coefficients are ordered by response, the intercept first.
// Free with bayes_mvreg_model_destroy.
Bayes_Mvreg_Model :: struct {
	n, r, dim:       int,
	family:          Mvreg_Family,
	y:               []f64, // n x r, NaN = missing
	p:               []int, // per response
	x:               [][]f64, // per response: centred, n x p_k
	x_mean:          [][]f64,
	slope_scale:     [][]f64, // per response and slope, for the default: 2.5 s_k / sd(x_kj)
	y_mean, y_sd:    []f64, // per response, of the observed values
	coef_first:      []int, // per response: the intercept's parameter, its slopes after it
	sigma_first:     int,
	cor_first:       int, // -1 without residual correlations
	nu_first:        int, // -1 for the Gaussian family
	terms:           []Mvreg_Term,
	n_user_terms:    int,
	pattern:         []int, // per row: its pattern of observed responses
	patterns:        [][]int, // per pattern: the observed responses
	pattern_rows:    []int, // per pattern: its number of rows
	n_obs:           int, // observed values
	prior:           Coef_Prior, // every slope (Default: N(0, slope_scale²))
	prior_intercept: []Coef_Prior, // per response, resolved
	prior_sigma:     []Scale_Prior, // per response, resolved
	prior_tau:       []Scale_Prior, // per response, resolved
	prior_df:        Scale_Prior,
	lkj_rescor, lkj: f64,
	allocator:       mem.Allocator,
}

bayes_mvreg_model_destroy :: proc(m: ^Bayes_Mvreg_Model) {
	a := m.allocator
	delete(m.y, a)
	delete(m.p, a)
	for v in m.x {delete(v, a)}
	delete(m.x, a)
	for v in m.x_mean {delete(v, a)}
	delete(m.x_mean, a)
	for v in m.slope_scale {delete(v, a)}
	delete(m.slope_scale, a)
	delete(m.y_mean, a)
	delete(m.y_sd, a)
	delete(m.coef_first, a)
	for t in m.terms {
		delete(t.groups, a)
		delete(t.response, a)
		delete(t.column, a)
	}
	delete(m.terms, a)
	delete(m.pattern, a)
	for v in m.patterns {delete(v, a)}
	delete(m.patterns, a)
	delete(m.pattern_rows, a)
	delete(m.prior_intercept, a)
	delete(m.prior_sigma, a)
	delete(m.prior_tau, a)
	m^ = {}
}

// Builds the model of the n x r row-major responses y (NaN = missing) on
// the predictors xs: one Mvreg_X shared by all responses, or one per
// response. ok = false for sizes that do not match, r < 1 or r > 64, a
// value of y that is infinite, a row without an observed response, a
// response with fewer than two observed values or no spread, a predictor
// value not finite or a constant predictor, a term with group indices
// outside 0 .. G-1, a group without rows, no coefficients or a slope
// column missing from a response's predictors, or a prior parameter out
// of range.
bayes_mvreg_model :: proc(
	y: []f64,
	r: int,
	xs: []Mvreg_X,
	options := Bayes_Mvreg_Options{},
	allocator := context.allocator,
) -> (
	m: Bayes_Mvreg_Model,
	ok: bool,
) {
	o := options
	if r < 1 || r > 64 || len(y) % r != 0 {return}
	n := len(y) / r
	if n < 2 {return}
	if len(xs) != 1 && len(xs) != r {return}
	for d in xs {
		if d.p < 0 || len(d.x) != n * d.p {return}
		for v in d.x {if !_finite1(v) {return}}
	}
	xk :: proc(xs: []Mvreg_X, k: int) -> Mvreg_X {return xs[0] if len(xs) == 1 else xs[k]}
	for v in y {if math.is_inf(v) {return}}
	for i in 0 ..< n {
		any_obs := false
		for k in 0 ..< r {if !math.is_nan(y[i * r + k]) {any_obs = true}}
		if !any_obs {return}
	}
	if o.groups != nil && len(o.groups) != n {return}
	// the terms: options.groups first
	n_user := (1 if o.groups != nil else 0) + len(o.terms)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	spec := make([]Mvreg_Group_Term, n_user, ta)
	if o.groups != nil {spec[0] = {
			groups = o.groups,
		}}
	for t, i in o.terms {spec[i + (1 if o.groups != nil else 0)] = t}
	for t in spec {
		if len(t.groups) != n {return}
		if t.no_intercept && len(t.slopes) == 0 {return}
		for c, i in t.slopes {
			for k in 0 ..< r {if c < 0 || c >= xk(xs, k).p {return}}
			for c2 in t.slopes[:i] {if c2 == c {return}}
		}
		G := 0
		for g in t.groups {
			if g < 0 || g >= n {return}
			G = max(G, g + 1)
		}
		seen := make([]bool, G, ta)
		for g in t.groups {seen[g] = true}
		for s in seen {if !s {return}}
	}
	// the responses' observed means and sds
	ym := make([]f64, r, ta)
	ysd := make([]f64, r, ta)
	{
		col := make([dynamic]f64, 0, n, ta)
		for k in 0 ..< r {
			clear(&col)
			for i in 0 ..< n {if v := y[i * r + k]; !math.is_nan(v) {append(&col, v)}}
			if len(col) < 2 {return}
			mk, ss, _ := _mean_ss(col[:])
			if !(ss > 0) {return}
			ym[k], ysd[k] = mk, math.sqrt(ss / f64(len(col) - 1))
		}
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
		case .Horseshoe:
			return false
		}
		return false
	}
	if !coef_ok(o.prior) || !coef_ok(o.prior_intercept) {return}
	scale_ok :: proc(s: Scale_Prior) -> bool {
		if s.scale == 0 && s.kind != .Improper_Uniform && s.kind != .Jeffreys {return true}
		if s.kind == .Jeffreys {return false}
		return _scale_prior_ok(s, false)
	}
	if !scale_ok(o.prior_sigma) || !scale_ok(o.prior_tau) || !scale_ok(o.prior_df) {return}
	resolve :: proc(s: Scale_Prior, default_: Scale_Prior) -> Scale_Prior {
		if s.scale == 0 && s.kind != .Improper_Uniform {return default_}
		return s
	}
	lkj_r := o.lkj_rescor if o.lkj_rescor != 0 else 1
	lkj := o.lkj if o.lkj != 0 else 1
	if !(lkj_r > 0) || !_finite1(lkj_r) || !(lkj > 0) || !_finite1(lkj) {return}

	m.n, m.r, m.family, m.allocator = n, r, o.family, allocator
	m.lkj_rescor, m.lkj = lkj_r, lkj
	m.prior = o.prior
	m.prior_df = resolve(o.prior_df, {kind = .Gamma, df = 2, scale = 10})
	m.y = make([]f64, n * r, allocator)
	copy(m.y, y)
	m.y_mean = make([]f64, r, allocator)
	m.y_sd = make([]f64, r, allocator)
	copy(m.y_mean, ym)
	copy(m.y_sd, ysd)
	m.prior_intercept = make([]Coef_Prior, r, allocator)
	m.prior_sigma = make([]Scale_Prior, r, allocator)
	m.prior_tau = make([]Scale_Prior, r, allocator)
	for k in 0 ..< r {
		pi := o.prior_intercept
		if pi.kind == .Default {pi = {
				kind  = .Normal,
				loc   = ym[k],
				scale = 2.5 * ysd[k],
			}}
		m.prior_intercept[k] = pi
		m.prior_sigma[k] = resolve(o.prior_sigma, {kind = .Exponential, scale = ysd[k]})
		m.prior_tau[k] = resolve(o.prior_tau, {kind = .Exponential, scale = ysd[k]})
	}
	// the predictors, centred
	m.p = make([]int, r, allocator)
	m.x = make([][]f64, r, allocator)
	m.x_mean = make([][]f64, r, allocator)
	m.slope_scale = make([][]f64, r, allocator)
	m.coef_first = make([]int, r, allocator)
	k0 := 0
	for k in 0 ..< r {
		d := xk(xs, k)
		p := d.p
		m.p[k] = p
		m.coef_first[k] = k0
		k0 += 1 + p
		m.x[k] = make([]f64, n * p, allocator)
		m.x_mean[k] = make([]f64, p, allocator)
		m.slope_scale[k] = make([]f64, p, allocator)
		for j in 0 ..< p {
			s := 0.0
			for i in 0 ..< n {s += d.x[i * p + j]}
			m.x_mean[k][j] = s / f64(n)
			v := 0.0
			for i in 0 ..< n {
				c := d.x[i * p + j] - m.x_mean[k][j]
				m.x[k][i * p + j] = c
				v += c * c
			}
			if !(v > 0) {
				bayes_mvreg_model_destroy(&m)
				return {}, false
			}
			m.slope_scale[k][j] = 2.5 * ysd[k] / math.sqrt(v / f64(n - 1))
		}
	}
	m.sigma_first = k0
	k0 += r
	m.cor_first, m.nu_first = -1, -1
	if !o.no_rescor && r > 1 {
		m.cor_first = k0
		k0 += r * (r - 1) / 2
	}
	if o.family == .Student_T {
		m.nu_first = k0
		k0 += 1
	}
	// the terms: a separate term becomes one term per response
	m.n_user_terms = n_user
	n_terms := 0
	for t in spec {n_terms += r if t.separate else 1}
	m.terms = make([]Mvreg_Term, n_terms, allocator)
	ti := 0
	for t, ui in spec {
		G := 0
		for g in t.groups {G = max(G, g + 1)}
		d0 := (0 if t.no_intercept else 1) + len(t.slopes)
		parts := r if t.separate else 1
		for part in 0 ..< parts {
			resp_lo, resp_hi := 0, r
			if t.separate {resp_lo, resp_hi = part, part + 1}
			d := d0 * (resp_hi - resp_lo)
			mt := Mvreg_Term {
				groups    = make([]int, n, allocator),
				n_groups  = G,
				d         = d,
				first     = k0,
				response  = make([]int, d, allocator),
				column    = make([]int, d, allocator),
				user_term = ui,
			}
			copy(mt.groups, t.groups)
			a := 0
			for k in resp_lo ..< resp_hi {
				if !t.no_intercept {
					mt.response[a], mt.column[a] = k, -1
					a += 1
				}
				for c in t.slopes {
					mt.response[a], mt.column[a] = k, c
					a += 1
				}
			}
			m.terms[ti] = mt
			ti += 1
			k0 += d + d * (d - 1) / 2 + G * d
		}
	}
	m.dim = k0
	// the patterns of observed responses
	m.pattern = make([]int, n, allocator)
	masks := make([dynamic]u64, 0, ta)
	for i in 0 ..< n {
		mask: u64
		for k in 0 ..< r {if !math.is_nan(y[i * r + k]) {mask |= 1 << u64(k)}}
		idx := -1
		for v, j in masks {if v == mask {idx = j}}
		if idx < 0 {
			idx = len(masks)
			append(&masks, mask)
		}
		m.pattern[i] = idx
	}
	m.patterns = make([][]int, len(masks), allocator)
	m.pattern_rows = make([]int, len(masks), allocator)
	for mask, j in masks {
		c := 0
		for k in 0 ..< r {if mask & (1 << u64(k)) != 0 {c += 1}}
		m.patterns[j] = make([]int, c, allocator)
		c = 0
		for k in 0 ..< r {
			if mask & (1 << u64(k)) != 0 {
				m.patterns[j][c] = k
				c += 1
			}
		}
	}
	for pi in m.pattern {
		m.pattern_rows[pi] += 1
		m.n_obs += len(m.patterns[pi])
	}
	return m, true
}

// The model's parameters at x, ready for the likelihood
@(private = "file")
_Mv_State :: struct {
	beta:       [][]f64, // per response: intercept (centred), slopes (views of x)
	sigma:      []f64,
	L:          []f64, // r x r: the residual correlations' Cholesky factor
	A:          []f64, // r x r: diag(σ) L, Σ = A Aᵀ
	nu:         f64,
	tau, Lt, U: [][]f64, // per term: d, d x d, G x d
	chol:       [][]f64, // per pattern: the Cholesky factor of Σ_OO
	inv:        [][]f64, // per pattern: Σ_OO⁻¹
	pconst:     []f64, // per pattern: the log likelihood's terms that do not depend on the residuals
	dnu_const:  f64, // their derivative by ν, summed over rows
	ok:         bool, // every Σ_OO positive definite
}

@(private = "file")
_mv_state :: proc(m: ^Bayes_Mvreg_Model, x: []f64, allocator: mem.Allocator) -> (s: _Mv_State) {
	r := m.r
	s.beta = make([][]f64, r, allocator)
	for k in 0 ..< r {s.beta[k] = x[m.coef_first[k]:m.coef_first[k] + 1 + m.p[k]]}
	s.sigma = make([]f64, r, allocator)
	for k in 0 ..< r {s.sigma[k] = math.exp(x[m.sigma_first + k])}
	s.L = make([]f64, r * r, allocator)
	if m.cor_first >= 0 {
		_cholesky_corr_constrain(x[m.cor_first:m.cor_first + r * (r - 1) / 2], r, s.L)
	} else {
		for k in 0 ..< r {s.L[k * r + k] = 1}
	}
	s.A = make([]f64, r * r, allocator)
	for k in 0 ..< r {for j in 0 ..= k {s.A[k * r + j] = s.sigma[k] * s.L[k * r + j]}}
	s.nu = math.exp(x[m.nu_first]) if m.nu_first >= 0 else 0
	nt := len(m.terms)
	s.tau = make([][]f64, nt, allocator)
	s.Lt = make([][]f64, nt, allocator)
	s.U = make([][]f64, nt, allocator)
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		s.tau[ti] = make([]f64, d, allocator)
		s.Lt[ti] = make([]f64, d * d, allocator)
		s.U[ti] = make([]f64, t.n_groups * d, allocator)
		for a in 0 ..< d {s.tau[ti][a] = math.exp(x[t.first + a])}
		_cholesky_corr_constrain(x[t.first + d:t.first + d + K], d, s.Lt[ti])
		z0 := t.first + d + K
		for g in 0 ..< t.n_groups {
			for a in 0 ..< d {
				v := 0.0
				for b in 0 ..= a {v += s.Lt[ti][a * d + b] * x[z0 + g * d + b]}
				s.U[ti][g * d + a] = s.tau[ti][a] * v
			}
		}
	}
	// Σ = A Aᵀ, and per pattern the factor and inverse of Σ_OO
	Sig := make([]f64, r * r, allocator)
	for a in 0 ..< r {
		for b in 0 ..= a {
			v := 0.0
			for c in 0 ..= b {v += s.A[a * r + c] * s.A[b * r + c]}
			Sig[a * r + b] = v
			Sig[b * r + a] = v
		}
	}
	np := len(m.patterns)
	s.chol = make([][]f64, np, allocator)
	s.inv = make([][]f64, np, allocator)
	s.pconst = make([]f64, np, allocator)
	s.ok = true
	nu := s.nu
	for obs, pi in m.patterns {
		mo := len(obs)
		C := make([]f64, mo * mo, allocator)
		for a in 0 ..< mo {for b in 0 ..< mo {C[a * mo + b] = Sig[obs[a] * r + obs[b]]}}
		if !_mv_chol(C, mo) {
			s.ok = false
			return
		}
		s.chol[pi] = C
		s.inv[pi] = _mv_chol_inverse(C, mo, allocator)
		logdet := 0.0
		for a in 0 ..< mo {logdet += 2 * math.ln(C[a * mo + a])}
		fm := f64(mo)
		cnt := f64(m.pattern_rows[pi])
		if m.family == .Gaussian {
			s.pconst[pi] = -0.5 * logdet - 0.5 * fm * math.ln(2 * math.PI)
		} else {
			s.pconst[pi] =
				st.log_gamma(0.5 * (nu + fm)) -
				st.log_gamma(0.5 * nu) -
				0.5 * fm * math.ln(nu * math.PI) -
				0.5 * logdet
			s.dnu_const +=
				cnt *
				(0.5 * st.digamma(0.5 * (nu + fm)) - 0.5 * st.digamma(0.5 * nu) - 0.5 * fm / nu)
		}
	}
	return s
}

// the lower Cholesky factor of the m x m matrix a, in place (the upper
// triangle set to 0); false unless positive definite
@(private = "file")
_mv_chol :: proc(a: []f64, m: int) -> bool {
	for i in 0 ..< m {
		for j in 0 ..= i {
			s := a[i * m + j]
			for k in 0 ..< j {s -= a[i * m + k] * a[j * m + k]}
			if i == j {
				if !(s > 0) || !_finite1(s) {return false}
				a[i * m + i] = math.sqrt(s)
			} else {
				a[i * m + j] = s / a[j * m + j]
			}
		}
		for j in i + 1 ..< m {a[i * m + j] = 0}
	}
	return true
}

// (L Lᵀ)⁻¹ from the lower factor L (m x m)
@(private = "file")
_mv_chol_inverse :: proc(L: []f64, m: int, allocator: mem.Allocator) -> []f64 {
	inv := make([]f64, m * m, allocator)
	col := make([]f64, m, context.temp_allocator)
	defer delete(col, context.temp_allocator)
	for c in 0 ..< m {
		for &v in col {v = 0}
		col[c] = 1
		_mv_solve(L, m, col)
		for a in 0 ..< m {inv[a * m + c] = col[a]}
	}
	return inv
}

// v ← (L Lᵀ)⁻¹ v, returning |L⁻¹ v|² of the v given
@(private = "file")
_mv_solve :: proc(L: []f64, m: int, v: []f64) -> f64 {
	q := 0.0
	for a in 0 ..< m {
		s := v[a]
		for b in 0 ..< a {s -= L[a * m + b] * v[b]}
		v[a] = s / L[a * m + a]
		q += v[a] * v[a]
	}
	for a := m - 1; a >= 0; a -= 1 {
		s := v[a]
		for b in a + 1 ..< m {s -= L[b * m + a] * v[b]}
		v[a] = s / L[a * m + a]
	}
	return q
}

// row i's means μ_ik (r values) at the state
@(private = "file")
_mv_mu :: proc(m: ^Bayes_Mvreg_Model, s: ^_Mv_State, i: int, mu: []f64) {
	for k in 0 ..< m.r {
		b := s.beta[k]
		p := m.p[k]
		v := b[0]
		xr := m.x[k][i * p:(i + 1) * p]
		for j in 0 ..< p {v += b[1 + j] * xr[j]}
		mu[k] = v
	}
	for &t, ti in m.terms {
		g := t.groups[i]
		u := s.U[ti][g * t.d:(g + 1) * t.d]
		for a in 0 ..< t.d {mu[t.response[a]] += _mv_term_weight(m, &t, i, a) * u[a]}
	}
}

// the value of a term's coefficient a in row i: 1 for an intercept, else
// the (uncentred) predictor
@(private = "file")
_mv_term_weight :: proc(m: ^Bayes_Mvreg_Model, t: ^Mvreg_Term, i, a: int) -> f64 {
	c := t.column[a]
	if c < 0 {return 1}
	k := t.response[a]
	return m.x[k][i * m.p[k] + c] + m.x_mean[k][c]
}

// sums over rows of the log likelihood and of its derivatives
@(private = "file")
_Mv_Acc :: struct {
	ll, dnu: f64,
	grad:    []f64, // the parameters' gradient: the intercepts' and slopes' slots
	sums:    [][]f64, // per term and group: Σ_i dℓ/dμ_ik w_ia
	gpat:    [][]f64, // per pattern: Σ_i c_i w_i w_iᵀ (mo x mo), w_i = Σ_OO⁻¹ (y_i - μ_i)_O
	ll_rows: []f64, // when not nil: every row's log likelihood
}

// rows begin ..< end of the likelihood into acc
@(private = "file")
_mv_rows :: proc(
	m: ^Bayes_Mvreg_Model,
	s: ^_Mv_State,
	begin, end: int,
	acc: ^_Mv_Acc,
	with_grad: bool,
) {
	r := m.r
	w.TEMP_GUARD()
	ta := context.temp_allocator
	mu := make([]f64, r, ta)
	v := make([]f64, r, ta)
	gmu := make([]f64, r, ta)
	nu := s.nu
	student := m.family == .Student_T
	for i in begin ..< end {
		pi := m.pattern[i]
		obs := m.patterns[pi]
		mo := len(obs)
		_mv_mu(m, s, i, mu)
		for k, a in obs {v[a] = m.y[i * r + k] - mu[k]}
		q := _mv_solve(s.chol[pi], mo, v[:mo]) // v = Σ_OO⁻¹ residual
		c := 1.0
		li: f64
		if student {
			fm := f64(mo)
			l1 := math.log1p(q / nu)
			li = -0.5 * (nu + fm) * l1
			c = (nu + fm) / (nu + q)
			acc.dnu += -0.5 * l1 + 0.5 * (nu + fm) * q / (nu * (nu + q))
		} else {
			li = -0.5 * q
		}
		acc.ll += li
		if acc.ll_rows != nil {acc.ll_rows[i] = li + s.pconst[pi]}
		if !with_grad {continue}
		for &g in gmu {g = 0}
		for k, a in obs {gmu[k] = c * v[a]}
		for k in 0 ..< r {
			g := gmu[k]
			if g == 0 {continue}
			c0 := m.coef_first[k]
			p := m.p[k]
			acc.grad[c0] += g
			xr := m.x[k][i * p:(i + 1) * p]
			for j in 0 ..< p {acc.grad[c0 + 1 + j] += g * xr[j]}
		}
		for &t, ti in m.terms {
			g := t.groups[i]
			sg := acc.sums[ti][g * t.d:(g + 1) * t.d]
			for a in 0 ..< t.d {sg[a] += gmu[t.response[a]] * _mv_term_weight(m, &t, i, a)}
		}
		gp := acc.gpat[pi]
		for a in 0 ..< mo {
			ca := c * v[a]
			for b in 0 ..< mo {gp[a * mo + b] += ca * v[b]}
		}
	}
}

// the likelihood's rows, in MV_CHUNKS fixed chunks from glm_parallel_min
// rows on (the same sums with any number of threads)
@(private = "file")
MV_CHUNKS :: 64

@(private = "file")
_mv_all_rows :: proc(m: ^Bayes_Mvreg_Model, s: ^_Mv_State, acc: ^_Mv_Acc, with_grad: bool) {
	if m.n < glm_parallel_min {
		_mv_rows(m, s, 0, m.n, acc, with_grad)
		return
	}
	Job :: struct {
		m:         ^Bayes_Mvreg_Model,
		s:         ^_Mv_State,
		parts:     []_Mv_Acc,
		with_grad: bool,
	}
	ta := context.temp_allocator
	jb := Job{m, s, make([]_Mv_Acc, MV_CHUNKS, ta), with_grad}
	for &a in jb.parts {
		a.ll_rows = acc.ll_rows
		if !with_grad {continue}
		a.grad = make([]f64, len(acc.grad), ta)
		a.sums = make([][]f64, len(acc.sums), ta)
		for v, k in acc.sums {a.sums[k] = make([]f64, len(v), ta)}
		a.gpat = make([][]f64, len(acc.gpat), ta)
		for v, k in acc.gpat {a.gpat[k] = make([]f64, len(v), ta)}
	}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		n := jb.m.n
		for c in begin ..< end {
			_mv_rows(
				jb.m,
				jb.s,
				c * n / MV_CHUNKS,
				(c + 1) * n / MV_CHUNKS,
				&jb.parts[c],
				jb.with_grad,
			)
		}
	}
	util.parallel_for(MV_CHUNKS, &jb, body)
	add :: proc(to, from: []f64) {for v, k in from {to[k] += v}}
	for &a in jb.parts {
		acc.ll += a.ll
		acc.dnu += a.dnu
		if !with_grad {continue}
		add(acc.grad, a.grad)
		for v, k in a.sums {add(acc.sums[k], v)}
		for v, k in a.gpat {add(acc.gpat[k], v)}
	}
}

// The log posterior density of the model's parameters (with every
// constant, so that its integral is the evidence when the priors are
// proper), with its gradient when grad is not nil. data:
// ^Bayes_Mvreg_Model.
bayes_mvreg_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	lp, ll := _mv_log_density((^Bayes_Mvreg_Model)(data), x, grad)
	return lp + ll
}

// The log likelihood alone (every row's density of its observed responses,
// given the group-level effects), at the model's parameters x
bayes_mvreg_log_likelihood :: proc(m: ^Bayes_Mvreg_Model, x: []f64) -> f64 {
	assert(len(x) == m.dim, "bayes_mvreg_log_likelihood: x needs the model's dim values")
	w.TEMP_GUARD()
	s := _mv_state(m, x, context.temp_allocator)
	if !s.ok {return math.inf_f64(-1)}
	acc: _Mv_Acc
	_mv_all_rows(m, &s, &acc, false)
	ll := acc.ll
	for c, pi in s.pconst {ll += f64(m.pattern_rows[pi]) * c}
	return ll
}

// the log prior (with the Jacobians of the transformations) and the log
// likelihood, with the gradient of their sum when grad is not nil
@(private = "file")
_mv_log_density :: proc(m: ^Bayes_Mvreg_Model, x: []f64, grad: []f64) -> (lp, ll: f64) {
	r := m.r
	if grad != nil {for &v in grad {v = 0}}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	s := _mv_state(m, x, ta)
	// the coefficients
	for k in 0 ..< r {
		c0 := m.coef_first[k]
		l, dl := _coef_prior_log(m.prior_intercept[k], 0, x[c0])
		lp += l
		if grad != nil {grad[c0] += dl}
		for j in 0 ..< m.p[k] {
			l, dl = _coef_prior_log(m.prior, m.slope_scale[k][j], x[c0 + 1 + j])
			lp += l
			if grad != nil {grad[c0 + 1 + j] += dl}
		}
	}
	// σ, the residual correlations, ν
	for k in 0 ..< r {
		sg := s.sigma[k]
		l, dl := _scale_prior_log(m.prior_sigma[k], sg)
		lp += l + x[m.sigma_first + k]
		if grad != nil {grad[m.sigma_first + k] += dl * sg + 1}
	}
	Kr := r * (r - 1) / 2
	dLr: []f64
	if m.cor_first >= 0 {
		Lw := make([]f64, r * r, ta)
		dLr = make([]f64, Kr * r * r, ta) if grad != nil else nil
		dlp := make([]f64, Kr, ta)
		lp += _chol_corr(x[m.cor_first:m.cor_first + Kr], r, m.lkj_rescor, Lw, dLr, dlp)
		if grad != nil {for q in 0 ..< Kr {grad[m.cor_first + q] += dlp[q]}}
	}
	if m.nu_first >= 0 {
		l, dl := _scale_prior_log(m.prior_df, s.nu)
		lp += l + x[m.nu_first]
		if grad != nil {grad[m.nu_first] += dl * s.nu + 1}
	}
	// the group-level terms
	dLs := make([][]f64, len(m.terms), ta)
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		for a in 0 ..< d {
			tau := s.tau[ti][a]
			l, dl := _scale_prior_log(m.prior_tau[t.response[a]], tau)
			lp += l + x[t.first + a]
			if grad != nil {grad[t.first + a] += dl * tau + 1}
		}
		if K > 0 {
			Lw := make([]f64, d * d, ta)
			dLs[ti] = make([]f64, K * d * d, ta) if grad != nil else nil
			dlp := make([]f64, K, ta)
			lp += _chol_corr(x[t.first + d:t.first + d + K], d, m.lkj, Lw, dLs[ti], dlp)
			if grad != nil {for q in 0 ..< K {grad[t.first + d + q] += dlp[q]}}
		}
		z0 := t.first + d + K
		for q in 0 ..< t.n_groups * d {
			z := x[z0 + q]
			lp -= 0.5 * z * z + 0.5 * math.ln(2 * math.PI)
			if grad != nil {grad[z0 + q] -= z}
		}
	}
	if math.is_inf(lp, -1) || math.is_nan(lp) {return lp, 0}
	if !s.ok {return lp, math.inf_f64(-1)}

	// the likelihood
	acc := _Mv_Acc {
		grad = grad,
		sums = make([][]f64, len(m.terms), ta),
		gpat = make([][]f64, len(m.patterns), ta),
	}
	if grad != nil {
		for t, ti in m.terms {acc.sums[ti] = make([]f64, t.n_groups * t.d, ta)}
		for obs, pi in m.patterns {acc.gpat[pi] = make([]f64, len(obs) * len(obs), ta)}
	}
	_mv_all_rows(m, &s, &acc, grad != nil)
	ll = acc.ll
	for c, pi in s.pconst {ll += f64(m.pattern_rows[pi]) * c}
	if grad == nil {return lp, ll}

	// dℓ/dΣ = ½ Σ_patterns (Σ c w wᵀ - rows Σ_OO⁻¹), then Σ = A Aᵀ with A =
	// diag(σ) L: dℓ/dA = 2 (dℓ/dΣ) A
	G := make([]f64, r * r, ta)
	for obs, pi in m.patterns {
		mo := len(obs)
		cnt := f64(m.pattern_rows[pi])
		for a in 0 ..< mo {
			for b in 0 ..< mo {
				G[obs[a] * r + obs[b]] +=
					0.5 * acc.gpat[pi][a * mo + b] - 0.5 * cnt * s.inv[pi][a * mo + b]
			}
		}
	}
	dL := make([]f64, r * r, ta)
	for k in 0 ..< r {
		ds := 0.0
		for j in 0 ..= k {
			v := 0.0
			for l in 0 ..< r {v += G[k * r + l] * s.A[l * r + j]}
			v *= 2 // dℓ/dA_kj
			ds += v * s.L[k * r + j]
			dL[k * r + j] = v * s.sigma[k]
		}
		grad[m.sigma_first + k] += ds * s.sigma[k]
	}
	if m.cor_first >= 0 {
		for q in 0 ..< Kr {
			v := 0.0
			for e in 0 ..< r * r {v += dL[e] * dLr[q * r * r + e]}
			grad[m.cor_first + q] += v
		}
	}
	if m.nu_first >= 0 {grad[m.nu_first] += (acc.dnu + s.dnu_const) * s.nu}
	// the group-level effects u_g = diag(τ) L z_g
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		z0 := t.first + d + K
		L := s.Lt[ti]
		tau := s.tau[ti]
		dLt := make([]f64, d * d, ta)
		for g in 0 ..< t.n_groups {
			sg := acc.sums[ti][g * d:(g + 1) * d]
			zg := x[z0 + g * d:z0 + (g + 1) * d]
			for a in 0 ..< d {
				grad[t.first + a] += sg[a] * s.U[ti][g * d + a]
				for b in 0 ..= a {
					grad[z0 + g * d + b] += sg[a] * tau[a] * L[a * d + b]
					dLt[a * d + b] += sg[a] * tau[a] * zg[b]
				}
			}
		}
		for q in 0 ..< K {
			v := 0.0
			for e in 0 ..< d * d {v += dLt[e] * dLs[ti][q * d * d + e]}
			grad[t.first + d + q] += v
		}
	}
	return lp, ll
}

// Where a term's natural parameters are in a draw
Mvreg_Term_Index :: struct {
	tau:       int, // d standard deviations
	cor:       int, // d(d-1)/2 correlations, (1,0), (2,0), (2,1), ...; -1 for d = 1
	u:         int, // G x d effects, group-major: u[g * d + a]
	d:         int,
	n_groups:  int,
	response:  []int, // per coefficient: its response (a view of the model's term)
	column:    []int, // per coefficient: -1 for the intercept, else the predictor column
	user_term: int,
}

// A fitted multivariate regression. draws holds the parameters on their
// natural scale, draw by draw:
// - per response k from coef_index[k]: its intercept for the uncentred
//   predictors, then its p_k slopes;
// - σ_1 .. σ_r from sigma_index;
// - the residual correlations Ω_ab from rescor_index, in the order (1,0),
//   (2,0), (2,1), ... (-1 with no_rescor or one response);
// - ν (nu_index: Student t);
// - per group-level term (terms): its τ, correlations and effects u_g.
// An index is -1 when absent. Free with bayes_mvreg_destroy.
Bayes_Mvreg :: struct {
	model:        Bayes_Mvreg_Model,
	sample:       Sample_Result, // the sampler's draws of the model's parameters, with its statistics
	q:            int, // natural parameters per draw
	draws:        []f64, // [(c * n_draws + i) * q + j]
	summary:      []Chain_Summary, // per natural parameter
	log_lik:      []f64, // S x n: every row's log density of its observed responses (given the group effects), for loo and waic
	coef_index:   []int,
	sigma_index:  int,
	rescor_index: int,
	nu_index:     int,
	terms:        []Mvreg_Term_Index,
	allocator:    mem.Allocator,
}

bayes_mvreg_destroy :: proc(f: ^Bayes_Mvreg) {
	a := f.allocator
	bayes_mvreg_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.draws, a)
	delete(f.summary, a)
	delete(f.log_lik, a)
	delete(f.coef_index, a)
	delete(f.terms, a)
	f^ = {}
}

// Fits the model of bayes_mvreg_model by NUTS (options.sample; has_gradient
// is set, and chains start near the intercepts at the responses' means and
// σ_k at their sds), or another sampler of options.sample (not .SMC).
// ok = false for invalid input or when sampling fails.
bayes_mvreg :: proc(
	y: []f64,
	r: int,
	xs: []Mvreg_X,
	options := Bayes_Mvreg_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Mvreg,
	ok: bool,
) {
	if options.sample.sampler == .SMC {return}
	m := bayes_mvreg_model(y, r, xs, options, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	so := options.sample
	so.has_gradient = true
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	if so.init == nil && so.inits == nil {
		init := make([]f64, m.dim, context.temp_allocator)
		for k in 0 ..< r {
			init[m.coef_first[k]] = m.y_mean[k]
			init[m.sigma_first + k] = math.ln(m.y_sd[k])
		}
		if m.nu_first >= 0 {init[m.nu_first] = math.ln(10.0)}
		so.init = init
	}
	sres, sok := sample(bayes_mvreg_log_density, &fit.model, m.dim, so, allocator)
	if !sok {
		bayes_mvreg_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	_mv_finish(&fit)
	return fit, true
}

// the layout of the natural parameters
@(private = "file")
_mv_layout :: proc(fit: ^Bayes_Mvreg) {
	m := &fit.model
	a := fit.allocator
	r := m.r
	fit.coef_index = make([]int, r, a)
	q := 0
	for k in 0 ..< r {
		fit.coef_index[k] = q
		q += 1 + m.p[k]
	}
	fit.sigma_index = q
	q += r
	fit.rescor_index, fit.nu_index = -1, -1
	if m.cor_first >= 0 {
		fit.rescor_index = q
		q += r * (r - 1) / 2
	}
	if m.nu_first >= 0 {
		fit.nu_index = q
		q += 1
	}
	fit.terms = make([]Mvreg_Term_Index, len(m.terms), a)
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		fit.terms[ti] = {
			tau       = q,
			cor       = q + d if K > 0 else -1,
			u         = q + d + K,
			d         = d,
			n_groups  = t.n_groups,
			response  = t.response,
			column    = t.column,
			user_term = t.user_term,
		}
		q += d + K + t.n_groups * d
	}
	fit.q = q
}

// the correlations of the Cholesky factor L (d x d) in the order (1,0),
// (2,0), (2,1), ...
@(private = "file")
_mv_cor_out :: proc(L: []f64, d: int, out: []f64) {
	kk := 0
	for a in 1 ..< d {
		for b in 0 ..< a {
			v := 0.0
			for c in 0 ..= b {v += L[a * d + c] * L[b * d + c]}
			out[kk] = v
			kk += 1
		}
	}
}

// the natural parameters, their summary and the pointwise log likelihood
// from fit.sample
@(private = "file")
_mv_finish :: proc(fit: ^Bayes_Mvreg) {
	m := &fit.model
	_mv_layout(fit)
	a := fit.allocator
	S := fit.sample.chains * fit.sample.draws
	fit.draws = make([]f64, S * fit.q, a)
	fit.log_lik = make([]f64, S * m.n, a)
	body :: proc(data: rawptr, begin, end: int) {
		fit := (^Bayes_Mvreg)(data)
		m := &fit.model
		q := fit.q
		r := m.r
		for sd in begin ..< end {
			w.TEMP_GUARD()
			x := fit.sample.samples[sd * m.dim:(sd + 1) * m.dim]
			s := _mv_state(m, x, context.temp_allocator)
			out := fit.draws[sd * q:(sd + 1) * q]
			for k in 0 ..< r {
				c := fit.coef_index[k]
				b := s.beta[k]
				shift := 0.0
				for j in 0 ..< m.p[k] {
					out[c + 1 + j] = b[1 + j]
					shift += b[1 + j] * m.x_mean[k][j]
				}
				out[c] = b[0] - shift
				out[fit.sigma_index + k] = s.sigma[k]
			}
			if fit.rescor_index >= 0 {_mv_cor_out(s.L, r, out[fit.rescor_index:])}
			if fit.nu_index >= 0 {out[fit.nu_index] = s.nu}
			for t, ti in fit.terms {
				for aa in 0 ..< t.d {out[t.tau + aa] = s.tau[ti][aa]}
				if t.cor >= 0 {_mv_cor_out(s.Lt[ti], t.d, out[t.cor:])}
				copy(out[t.u:t.u + t.n_groups * t.d], s.U[ti])
			}
			ll := fit.log_lik[sd * m.n:(sd + 1) * m.n]
			if !s.ok {
				for &v in ll {v = math.inf_f64(-1)}
				continue
			}
			acc := _Mv_Acc {
				ll_rows = ll,
			}
			_mv_rows(m, &s, 0, m.n, &acc, false)
		}
	}
	util.parallel_for(S, fit, body)
	view := Sample_Result {
		dim     = fit.q,
		chains  = fit.sample.chains,
		draws   = fit.sample.draws,
		samples = fit.draws,
	}
	fit.summary = sample_summary(view, 0.95, a)
}

// ----------------------------------------------------------------------------
// Predictions and missing values
// ----------------------------------------------------------------------------

// The group-level terms' groups of new rows, one slice per term (in the
// order of options: groups first): per row a group of the fit (0 .. G-1),
// a new group (≥ G; rows with the same index share it) or -1 (a new group
// of its own). nil, or a nil slice, = -1 for every row. A new group's
// effects are drawn from N(0, Σ_term) of each posterior draw.
Mvreg_New_Data :: struct {
	groups: [][]int,
}

// the expected responses (noise = false) or draws of new responses of the
// m new rows into S x m x r values
@(private = "file")
_mv_simulate :: proc(
	fit: ^Bayes_Mvreg,
	xs: []Mvreg_X,
	m_rows: int,
	new: Mvreg_New_Data,
	noise: bool,
	allocator: mem.Allocator,
) -> []f64 {
	mod := &fit.model
	r := mod.r
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S * m_rows * r, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	xk :: proc(xs: []Mvreg_X, k: int) -> Mvreg_X {return xs[0] if len(xs) == 1 else xs[k]}
	// per term: the group of every row, new groups numbered from G on
	nt := len(fit.terms)
	slot := make([][]int, nt, ta)
	n_new := make([]int, nt, ta)
	u_new := make([][]f64, nt, ta)
	for &t, ti in fit.terms {
		gs := new.groups[t.user_term] if t.user_term < len(new.groups) else nil
		G := t.n_groups
		slot[ti] = make([]int, m_rows, ta)
		max_g := G - 1
		for i in 0 ..< m_rows {max_g = max(max_g, gs[i] if gs != nil else -1)}
		n_new[ti] = max_g - G + 1
		for i in 0 ..< m_rows {
			g := gs[i] if gs != nil else -1
			if g < 0 {
				slot[ti][i] = G + n_new[ti]
				n_new[ti] += 1
			} else {
				slot[ti][i] = g
			}
		}
		u_new[ti] = make([]f64, n_new[ti] * t.d, ta)
	}
	mu := make([]f64, r, ta)
	L := make([]f64, r * r, ta)
	z := make([]f64, r, ta)
	for s in 0 ..< S {
		d := fit.draws[s * fit.q:(s + 1) * fit.q]
		for &t, ti in fit.terms {
			gi := Glm_Term_Index {
				tau = t.tau,
				cor = t.cor,
				d   = t.d,
			}
			for g in 0 ..< n_new[ti] {_term_new_effect(&gi, d, u_new[ti][g * t.d:(g + 1) * t.d])}
		}
		if noise {_mv_draw_chol(fit, d, L)}
		for i in 0 ..< m_rows {
			for k in 0 ..< r {
				xd := xk(xs, k)
				c := fit.coef_index[k]
				v := d[c]
				for j in 0 ..< xd.p {v += d[c + 1 + j] * xd.x[i * xd.p + j]}
				mu[k] = v
			}
			for &t, ti in fit.terms {
				g := slot[ti][i]
				u :=
					d[t.u + g * t.d:t.u + (g + 1) * t.d] if g < t.n_groups else u_new[ti][(g - t.n_groups) * t.d:(g - t.n_groups + 1) * t.d]
				for a in 0 ..< t.d {
					k := t.response[a]
					wv := 1.0
					if t.column[a] >= 0 {
						xd := xk(xs, k)
						wv = xd.x[i * xd.p + t.column[a]]
					}
					mu[k] += wv * u[a]
				}
			}
			o := out[(s * m_rows + i) * r:(s * m_rows + i + 1) * r]
			if !noise {
				copy(o, mu)
				continue
			}
			for &v in z {v = st.normal_random(st.STANDARD_NORMAL)}
			scale := 1.0
			if fit.nu_index >= 0 {
				nu := d[fit.nu_index]
				scale = math.sqrt(nu / st.chi_squared_random(st.Chi_Squared{nu}))
			}
			for k in 0 ..< r {
				e := 0.0
				for j in 0 ..= k {e += L[k * r + j] * z[j]}
				o[k] = mu[k] + d[fit.sigma_index + k] * e * scale
			}
		}
	}
	return out
}

// the Cholesky factor (r x r) of a draw's residual correlation matrix
@(private = "file")
_mv_draw_chol :: proc(fit: ^Bayes_Mvreg, d: []f64, L: []f64) {
	r := fit.model.r
	for &v in L {v = 0}
	for k in 0 ..< r {L[k * r + k] = 1}
	if fit.rescor_index < 0 {return}
	kk := 0
	for a in 1 ..< r {
		for b in 0 ..< a {
			L[a * r + b] = d[fit.rescor_index + kk]
			L[b * r + a] = d[fit.rescor_index + kk]
			kk += 1
		}
	}
	for a in 0 ..< r {
		for b in 0 ..= a {
			s := L[a * r + b]
			for c in 0 ..< b {s -= L[a * r + c] * L[b * r + c]}
			L[a * r + b] = math.sqrt(max(s, 0)) if a == b else s / L[b * r + b]
		}
		for b in a + 1 ..< r {L[a * r + b] = 0}
	}
}

// checks the new rows' predictors and groups; returns their number
@(private = "file")
_mv_new_rows :: proc(fit: ^Bayes_Mvreg, xs: []Mvreg_X, new: Mvreg_New_Data) -> (m: int, ok: bool) {
	mod := &fit.model
	r := mod.r
	if len(xs) != 1 && len(xs) != r {return}
	m = -1
	for k in 0 ..< r {
		d := xs[0] if len(xs) == 1 else xs[k]
		p := mod.p[k]
		if d.p != p {return}
		if p == 0 {continue}
		if len(d.x) % p != 0 {return}
		mk := len(d.x) / p
		if m >= 0 && mk != m {return}
		m = mk
		for v in d.x {if !_finite1(v) {return}}
	}
	for g in new.groups {
		if g == nil {continue}
		if m < 0 {m = len(g)}
		if len(g) != m {return}
	}
	if len(new.groups) > mod.n_user_terms {return}
	if m < 1 {return}
	return m, true
}

// Draws from the posterior predictive distribution of new rows with the
// predictors xs (one Mvreg_X shared by all responses, or one per response,
// as the fit's; at least one row) and the groups of new: S x m x r values,
// [(s * m + i) * r + k]. ok = false for sizes that do not match or values
// not finite. A model without predictors needs new.groups for the row
// count.
bayes_mvreg_predict :: proc(
	fit: ^Bayes_Mvreg,
	xs: []Mvreg_X,
	new := Mvreg_New_Data{},
	allocator := context.allocator,
) -> (
	y_rep: []f64,
	ok: bool,
) {
	m := _mv_new_rows(fit, xs, new) or_return
	return _mv_simulate(fit, xs, m, new, true, allocator), true
}

// The expected responses μ_ik of new rows (as bayes_mvreg_predict, without
// the residuals): S x m x r values
bayes_mvreg_mean :: proc(
	fit: ^Bayes_Mvreg,
	xs: []Mvreg_X,
	new := Mvreg_New_Data{},
	allocator := context.allocator,
) -> (
	mu: []f64,
	ok: bool,
) {
	m := _mv_new_rows(fit, xs, new) or_return
	return _mv_simulate(fit, xs, m, new, false, allocator), true
}

// Draws of the missing responses (the NaN of y) from their distribution
// given the row's observed responses and each posterior draw (the
// conditional normal, or the conditional multivariate t with ν + m_O
// degrees of freedom). cells lists them as row * r + response, in order;
// draws is S x len(cells). Rows without a missing value add nothing.
bayes_mvreg_impute :: proc(
	fit: ^Bayes_Mvreg,
	allocator := context.allocator,
) -> (
	draws: []f64,
	cells: []int,
) {
	m := &fit.model
	r, n := m.r, m.n
	nc := 0
	for v in m.y {if math.is_nan(v) {nc += 1}}
	cells = make([]int, nc, allocator)
	nc = 0
	for v, c in m.y {
		if math.is_nan(v) {
			cells[nc] = c
			nc += 1
		}
	}
	S := fit.sample.chains * fit.sample.draws
	draws = make([]f64, S * nc, allocator)
	if nc == 0 {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	mu := make([]f64, r, ta)
	Sig := make([]f64, r * r, ta)
	cond := make([]f64, r * r, ta)
	v := make([]f64, r, ta)
	z := make([]f64, r, ta)
	miss := make([]int, r, ta)
	for s in 0 ..< S {
		x := fit.sample.samples[s * m.dim:(s + 1) * m.dim]
		w.TEMP_GUARD()
		stt := _mv_state(m, x, context.temp_allocator)
		if !stt.ok {
			for c in 0 ..< nc {draws[s * nc + c] = math.nan_f64()}
			continue
		}
		for a in 0 ..< r {
			for b in 0 ..< r {
				t := 0.0
				for c in 0 ..= min(a, b) {t += stt.A[a * r + c] * stt.A[b * r + c]}
				Sig[a * r + b] = t
			}
		}
		ci := 0
		for i in 0 ..< n {
			pi := m.pattern[i]
			obs := m.patterns[pi]
			mo := len(obs)
			if mo == r {continue}
			nm := 0
			for k in 0 ..< r {
				if math.is_nan(m.y[i * r + k]) {
					miss[nm] = k
					nm += 1
				}
			}
			_mv_mu(m, &stt, i, mu)
			for k, a in obs {v[a] = m.y[i * r + k] - mu[k]}
			q := _mv_solve(stt.chol[pi], mo, v[:mo]) // Σ_OO⁻¹ residual
			// mean μ_M + Σ_MO Σ_OO⁻¹ r_O, covariance Σ_MM - Σ_MO Σ_OO⁻¹ Σ_OM
			inv := stt.inv[pi]
			for a in 0 ..< nm {
				ka := miss[a]
				for b in 0 ..< nm {
					kb := miss[b]
					t := Sig[ka * r + kb]
					for c in 0 ..< mo {
						for e in 0 ..< mo {t -= Sig[ka * r + obs[c]] * inv[c * mo + e] * Sig[obs[e] * r + kb]}
					}
					cond[a * nm + b] = t
				}
			}
			scale := 1.0
			if m.family == .Student_T {
				nu := stt.nu
				fm := f64(mo)
				// t_{ν + m_O} with the scale matrix times (ν + q) / (ν + m_O)
				scale =
					math.sqrt((nu + q) / (nu + fm)) *
					math.sqrt((nu + fm) / st.chi_squared_random(st.Chi_Squared{nu + fm}))
			}
			_mv_chol(cond[:nm * nm], nm)
			for a in 0 ..< nm {z[a] = st.normal_random(st.STANDARD_NORMAL)}
			for a in 0 ..< nm {
				ka := miss[a]
				t := mu[ka]
				for c in 0 ..< mo {t += Sig[ka * r + obs[c]] * v[c]}
				e := 0.0
				for b in 0 ..= a {e += cond[a * nm + b] * z[b]}
				draws[s * nc + ci + a] = t + e * scale
			}
			ci += nm
		}
	}
	return draws, cells
}

// ----------------------------------------------------------------------------
// DataFrames and names
// ----------------------------------------------------------------------------
// bayes_mvreg_from_df fits bayes_mvreg to the columns of a DataFrame:
//
//     d := by.Mvreg_Df_Options{groups = "school"}
//     fit, design, ok := by.bayes_mvreg_from_df(&df, {"written", "course"}, {"gender"}, d)
//     defer {by.bayes_mvreg_destroy(&fit); by.mvreg_design_destroy(&design)}
//
// - the responses are numeric columns; a null is a missing response (rows
//   where every response is null are left out);
// - the predictors are terms of stats.model_matrix, shared by all responses
//   or given per response (df_options.predictors);
// - group-level terms name their grouping column and their varying slopes
//   by design column name (the same column of every response's design);
// - rows with a null in a predictor or grouping column are left out;
//   design.rows lists the rows used.
// The slices of options that these columns replace (groups, terms) are
// ignored; its family, priors and sampler options apply.

// A group-level term by column: the grouping column, the varying slopes as
// names of design columns, and separate as in Mvreg_Group_Term
Mvreg_Df_Term :: struct {
	groups:       string,
	no_intercept: bool,
	slopes:       []string,
	separate:     bool,
}

Mvreg_Df_Options :: struct {
	predictors: [][]string, // per response: the terms of its predictors (nil = the shared predictors for all)
	groups:     string, // shorthand for a first term with a varying intercept per value of this column
	terms:      []Mvreg_Df_Term, // group-level terms (after the one of groups)
	design:     st.Model_Matrix_Options, // levels and factors of the designs (no_intercept is not supported)
}

// The columns behind a bayes_mvreg_from_df fit. Free with
// mvreg_design_destroy.
Mvreg_Design :: struct {
	x:             []st.Model_Matrix, // one design shared by all responses, or one per response
	responses:     []string,
	rows:          []int, // the DataFrame rows used
	group_columns: []string, // per term
	group_labels:  [][]string, // per term: the label of each group index
	allocator:     mem.Allocator,
}

mvreg_design_destroy :: proc(d: ^Mvreg_Design) {
	a := d.allocator
	for &mm in d.x {st.model_matrix_destroy(&mm)}
	delete(d.x, a)
	for s in d.responses {delete(s, a)}
	delete(d.responses, a)
	delete(d.rows, a)
	for s in d.group_columns {delete(s, a)}
	delete(d.group_columns, a)
	for g in d.group_labels {
		for s in g {delete(s, a)}
		delete(g, a)
	}
	delete(d.group_labels, a)
	d^ = {}
}

// bayes_mvreg on DataFrame columns (see above). ok = false for a missing
// column or one of the wrong type, predictors for a number of responses
// other than len(responses), a slope that is not a column of every
// response's design (at the same position), no rows left, or what
// bayes_mvreg rejects.
bayes_mvreg_from_df :: proc(
	df: ^w.DataFrame,
	responses: []string,
	predictors: []string,
	df_options := Mvreg_Df_Options{},
	options := Bayes_Mvreg_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Mvreg,
	design: Mvreg_Design,
	ok: bool,
) {
	d := df_options
	r := len(responses)
	if r < 1 || d.design.no_intercept {return}
	if d.predictors != nil && len(d.predictors) != r {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator

	// every column whose nulls drop a row: predictors and groups
	req := make([dynamic]string, 0, ta)
	for s in d.design.required {append(&req, s)}
	add_vars :: proc(req: ^[dynamic]string, terms: []string) {
		for t in terms {
			for part in strings.split_multi(t, {"*", ":"}, context.temp_allocator) {
				nm := strings.trim_space(part)
				if nm != "" && !slice.contains(req[:], nm) {append(req, nm)}
			}
		}
	}
	plist := make([][]string, r, ta)
	for k in 0 ..< r {plist[k] = d.predictors[k] if d.predictors != nil else predictors}
	for pl in plist {add_vars(&req, pl)}
	term_spec := make([dynamic]Mvreg_Df_Term, 0, ta)
	if d.groups != "" {append(&term_spec, Mvreg_Df_Term{groups = d.groups})}
	for t in d.terms {append(&term_spec, t)}
	for t in term_spec {if !slice.contains(req[:], t.groups) {append(&req, t.groups)}}

	mo := d.design
	mo.order = .Formula
	mo.required = req[:]
	mo.intercept_column = false
	design.allocator = allocator
	nx := r if d.predictors != nil else 1
	design.x = make([]st.Model_Matrix, nx, allocator)
	built := 0
	fail := true
	defer if fail {
		design.x = design.x[:built]
		mvreg_design_destroy(&design)
	}
	for k in 0 ..< nx {
		design.x[k] = st.model_matrix(df, plist[k], mo, allocator) or_return
		built += 1
		if !slice.equal(design.x[k].rows, design.x[0].rows) {return}
	}
	design.responses = make([]string, r, allocator)
	for s, k in responses {design.responses[k] = strings.clone(s, allocator)}

	// the responses: rows with at least one value
	cand := design.x[0].rows
	ycols := make([]^w.Column, r, ta)
	for name, k in responses {
		c := _df_column(df, name) or_return
		if c.type != .Int && c.type != .Float && c.type != .Bool {return}
		ycols[k] = c
	}
	pos := make([dynamic]int, 0, len(cand), ta) // positions in the design's rows
	yv := make([dynamic]f64, 0, len(cand) * r, ta)
	for row, i in cand {
		any_obs := false
		for c in ycols {if _, null := w.column_at_numeric(c, row); !null {any_obs = true}}
		if !any_obs {continue}
		append(&pos, i)
		for c in ycols {
			v, null := w.column_at_numeric(c, row)
			append(&yv, math.nan_f64() if null else v)
		}
	}
	n := len(pos)
	if n < 2 {return}
	xs := make([]Mvreg_X, nx, ta)
	for k in 0 ..< nx {
		mm := &design.x[k]
		p := mm.p
		x := make([]f64, n * p, ta)
		for i0, i in pos {copy(x[i * p:(i + 1) * p], mm.x[i0 * p:(i0 + 1) * p])}
		xs[k] = {x, p}
	}
	rows := make([]int, n, ta)
	for i0, i in pos {rows[i] = cand[i0]}

	// group-level terms
	nt := len(term_spec)
	design.group_columns = make([]string, nt, allocator)
	design.group_labels = make([][]string, nt, allocator)
	terms := make([]Mvreg_Group_Term, nt, ta)
	for t, ti in term_spec {
		design.group_columns[ti] = strings.clone(t.groups, allocator)
		codes, labels := st.factor_codes(df, t.groups, ta) or_return
		remap := make([]int, len(labels), ta)
		for &v in remap {v = -1}
		for row in rows {remap[codes[row]] = 0}
		used := make([dynamic]string, 0, ta)
		for &v, l in remap {
			if v == 0 {
				v = len(used)
				append(&used, labels[l])
			}
		}
		g := make([]int, n, ta)
		for row, i in rows {g[i] = remap[codes[row]]}
		design.group_labels[ti] = make([]string, len(used), allocator)
		for l, k in used {design.group_labels[ti][k] = strings.clone(l, allocator)}
		sl := make([]int, len(t.slopes), ta)
		for name, k in t.slopes {
			j, found := slice.linear_search(design.x[0].names, name)
			if !found {return}
			for &mm in design.x[1:] {if j >= mm.p || mm.names[j] != name {return}}
			sl[k] = j
		}
		terms[ti] = {
			groups       = g,
			no_intercept = t.no_intercept,
			slopes       = sl,
			separate     = t.separate,
		}
	}
	o := options
	o.groups = nil
	o.terms = terms
	fit = bayes_mvreg(yv[:], r, xs, o, allocator) or_return
	design.rows = make([]int, n, allocator)
	copy(design.rows, rows)
	fail = false
	return fit, design, true
}

// The predictors (one Mvreg_X per design) and Mvreg_New_Data of the rows of
// df for a fit of bayes_mvreg_from_df, with the variables in set held at
// values (stats.model_matrix_new), for bayes_mvreg_predict and
// bayes_mvreg_mean. Groups map to the fitted ones by label; an unknown label
// is a new group (rows with the same label share it), a null one a new
// group of its own. Rows with a null in a predictor are left out (rows
// lists the rest). ok = false for a missing column or a level unknown to
// the design. Free with mvreg_new_destroy.
mvreg_design_new :: proc(
	design: ^Mvreg_Design,
	df: ^w.DataFrame,
	set: []st.Model_Set = nil,
	allocator := context.allocator,
) -> (
	xs: []Mvreg_X,
	new: Mvreg_New_Data,
	rows: []int,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	nx := len(design.x)
	px := make([][]f64, nx, ta)
	pr := make([][]int, nx, ta)
	for k in 0 ..< nx {
		mm := &design.x[k]
		sk := make([dynamic]st.Model_Set, 0, ta)
		for s in set {if slice.contains(mm.var_names, s.name) {append(&sk, s)}}
		px[k], pr[k] = st.model_matrix_new(mm, df, sk[:], ta) or_return
	}
	nrow := df.rows
	keep := make([]bool, nrow, ta)
	for &k in keep {k = true}
	for k in 0 ..< nx {
		in_part := make([]bool, nrow, ta)
		for row in pr[k] {if row < nrow {in_part[row] = true}}
		for &kp, row in keep {kp = kp && in_part[row]}
	}
	kept := make([dynamic]int, 0, ta)
	for k, row in keep {if k {append(&kept, row)}}
	m := len(kept)
	if m < 1 {return}
	xs = make([]Mvreg_X, nx, allocator)
	for k in 0 ..< nx {
		p := design.x[k].p
		out := make([]f64, m * p, allocator)
		j := 0
		for row, i in pr[k] {
			for j < m && kept[j] < row {j += 1}
			if j < m && kept[j] == row {copy(out[j * p:(j + 1) * p], px[k][i * p:(i + 1) * p])}
		}
		xs[k] = {out, p}
	}
	nt := len(design.group_columns)
	new.groups = make([][]int, nt, allocator)
	for name, t in design.group_columns {
		new.groups[t] = make([]int, m, allocator)
		codes, labels := st.factor_codes(df, name, ta) or_return
		G := len(design.group_labels[t])
		next := G
		idx := make([]int, len(labels), ta)
		for l, k in labels {
			j, found := slice.linear_search(design.group_labels[t], l)
			if found {idx[k] = j} else {idx[k] = next; next += 1}
		}
		for row, i in kept {new.groups[t][i] = idx[codes[row]] if codes[row] >= 0 else -1}
	}
	rows = make([]int, m, allocator)
	copy(rows, kept[:])
	return xs, new, rows, true
}

// Frees the predictors and Mvreg_New_Data of mvreg_design_new
mvreg_new_destroy :: proc(xs: []Mvreg_X, new: ^Mvreg_New_Data, allocator := context.allocator) {
	for d in xs {delete(d.x, allocator)}
	delete(xs, allocator)
	for g in new.groups {delete(g, allocator)}
	delete(new.groups, allocator)
	new^ = {}
}

// Names of the natural parameters of fit, in the order of Bayes_Mvreg.draws,
// after brms's multivariate models: b_y1_Intercept, b_y1[j] (the slopes),
// sigma_y1, rescor__y1__y2, nu, per group-level term t (from 1)
// sd_t__y1_Intercept, sd_t__y1_b[j], cor_t__y1_Intercept__y2_Intercept and
// r_t__y1[g,Intercept] (g from 1), with the responses numbered y1 .. yr.
// With the design of bayes_mvreg_from_df the names use the columns:
// b_written_Intercept, b_written_gender[T.M], sigma_course,
// rescor__written__course, sd_school__course_Intercept,
// cor_school__written_Intercept__course_Intercept,
// r_school__written[20920,Intercept]. Allocated with allocator (the slice
// and each string).
bayes_mvreg_param_names :: proc(
	fit: ^Bayes_Mvreg,
	allocator := context.allocator,
	design: ^Mvreg_Design = nil,
) -> []string {
	m := &fit.model
	r := m.r
	dz := design
	resp := make([]string, r, context.temp_allocator)
	for k in 0 ..< r {resp[k] = dz.responses[k] if dz != nil else fmt.tprintf("y%d", k + 1)}
	col :: proc(dz: ^Mvreg_Design, k, j: int) -> string {
		if dz == nil {return fmt.tprintf("b[%d]", j + 1)}
		return dz.x[k if len(dz.x) > 1 else 0].names[j]
	}
	out := make([]string, fit.q, allocator)
	for k in 0 ..< r {
		c := fit.coef_index[k]
		out[c] = fmt.aprintf("b_%s_Intercept", resp[k], allocator = allocator)
		for j in 0 ..< m.p[k] {
			if dz != nil {
				out[c + 1 + j] = fmt.aprintf(
					"b_%s_%s",
					resp[k],
					col(dz, k, j),
					allocator = allocator,
				)
			} else {
				out[c + 1 + j] = fmt.aprintf("b_%s[%d]", resp[k], j + 1, allocator = allocator)
			}
		}
		out[fit.sigma_index + k] = fmt.aprintf("sigma_%s", resp[k], allocator = allocator)
	}
	if fit.rescor_index >= 0 {
		kk := 0
		for a in 1 ..< r {
			for b in 0 ..< a {
				out[fit.rescor_index + kk] = fmt.aprintf(
					"rescor__%s__%s",
					resp[b],
					resp[a],
					allocator = allocator,
				)
				kk += 1
			}
		}
	}
	if fit.nu_index >= 0 {out[fit.nu_index] = fmt.aprintf("nu", allocator = allocator)}
	for &t in fit.terms {
		tname := dz.group_columns[t.user_term] if dz != nil else fmt.tprintf("%d", t.user_term + 1)
		coef := make([]string, t.d, context.temp_allocator)
		for a in 0 ..< t.d {
			k := t.response[a]
			cn := "Intercept" if t.column[a] < 0 else col(dz, k, t.column[a])
			coef[a] = fmt.tprintf("%s_%s", resp[k], cn)
		}
		for a in 0 ..< t.d {out[t.tau + a] = fmt.aprintf("sd_%s__%s", tname, coef[a], allocator = allocator)}
		kk := 0
		for a in 1 ..< t.d {
			for b in 0 ..< a {
				out[t.cor + kk] = fmt.aprintf(
					"cor_%s__%s__%s",
					tname,
					coef[b],
					coef[a],
					allocator = allocator,
				)
				kk += 1
			}
		}
		for g in 0 ..< t.n_groups {
			gl := dz.group_labels[t.user_term][g] if dz != nil else fmt.tprintf("%d", g + 1)
			for a in 0 ..< t.d {
				k := t.response[a]
				cn := "Intercept" if t.column[a] < 0 else col(dz, k, t.column[a])
				out[t.u + g * t.d + a] = fmt.aprintf(
					"r_%s__%s[%s,%s]",
					tname,
					resp[k],
					gl,
					cn,
					allocator = allocator,
				)
			}
		}
	}
	return out
}

// The natural draws of fit (Bayes_Mvreg.draws) in a DataFrame with chain
// and draw columns, named by bayes_mvreg_param_names. Free it with
// core.destroy_dataframe.
bayes_mvreg_draws_frame :: proc(
	fit: ^Bayes_Mvreg,
	allocator := context.allocator,
	design: ^Mvreg_Design = nil,
) -> w.DataFrame {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	names := bayes_mvreg_param_names(fit, context.temp_allocator, design)
	view := Sample_Result {
		dim     = fit.q,
		chains  = fit.sample.chains,
		draws   = fit.sample.draws,
		samples = fit.draws,
	}
	return draws_frame(view, names, allocator)
}
