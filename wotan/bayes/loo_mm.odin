package bayes

import w "../core"
import la "../linalg"
import "../util"
import "core:math"

// Moment matching for PSIS-LOO (Paananen, Piironen, Bürkner and Vehtari
// 2021, "Implicitly adaptive importance sampling"; R's loo_moment_match).
//
// When an observation's Pareto k̂ is high, the posterior without it is far
// from the full posterior, and reweighting the draws by 1 / p(y_i | θ) is
// unreliable. Moment matching then moves the draws towards the leave-one-out
// posterior with the affine maps of iwmm (powerscale_moment_match): to the
// weighted mean, mean and marginal variances, or mean and covariance, on the
// unconstrained scale. After a map the draws' log weights are
//
//     log w(u') = log p(u') - log p(y_i | u') - log p(u),
//
// with p the posterior density and u the draw before any map. A map is kept
// when it lowers k̂; the maps are tried in that order, again from the first
// after every success, while k̂ is above the threshold.
//
// The split step then makes the estimate consistent: half of the original
// draws are moved by the total map T, the other half are kept, and the draws
// are weighted against the mixture of the two (multiple importance
// sampling), with T⁻¹ for the density of the moved half. elpd_i is
// log Σ_s w_s p(y_i | u_s) with these weights. Moment matching needs the
// model itself, not only the log likelihood at the draws.

// A model for loo_moment_match. The functions are evaluated at unconstrained
// parameters, in parallel over the draws: they must be safe to call from
// several threads at once (temp allocations are thread-local).
Loo_Model :: struct {
	log_density: Log_Density, // the posterior's log density on the unconstrained scale, with Jacobians (as for sample; called with grad = nil)
	log_lik_i:   proc(x: []f64, i: int, data: rawptr) -> f64, // log p(y_i | x), observation i of 0 ..< n_obs
	data:        rawptr,
}

Loo_Mm_Options :: struct {
	max_iter:    int, // the most maps kept per observation (0 = 30)
	k_threshold: f64, // match observations with k̂ above it, and stop at or below it (0 = pareto_k_threshold(S))
	no_cov:      bool, // skip the third map (the covariance)
	no_split:    bool, // skip the split step: elpd_i from the moved draws alone
}

// PSIS-LOO with moment matching: loo of the model's log likelihood at the
// posterior draws upars (S x dim on the unconstrained scale:
// Sample_Result.samples), then moment matching for every observation whose
// k̂ is above the threshold. log_lik is the log likelihood at the draws as
// for loo, when it is at hand (fit.log_lik of bayes_glm); nil = evaluated
// from the model. The result is loo's, with elpd_i and k̂ of the
// matched observations replaced (k̂ after the last map kept), mm_steps the
// maps kept per observation and n_flagged recounted; p uses the plain lpd.
// An observation no map improves keeps its plain values. r_eff as for loo
// (nil = 1). ok = false for invalid input (sizes, no draws, a missing
// function, non-finite draws or log densities, a NaN or +Inf log
// likelihood). Free with loo_destroy.
loo_moment_match :: proc(
	model: Loo_Model,
	upars: []f64,
	dim: int,
	n_obs: int,
	log_lik: []f64 = nil,
	r_eff: []f64 = nil,
	options := Loo_Mm_Options{},
	allocator := context.allocator,
) -> (
	res: Loo_Result,
	ok: bool,
) {
	if dim < 1 || n_obs < 1 || len(upars) == 0 || len(upars) % dim != 0 {return}
	S := len(upars) / dim
	if S < 2 || model.log_density == nil || model.log_lik_i == nil {return}
	if r_eff != nil && len(r_eff) != n_obs {return}
	if log_lik != nil && len(log_lik) != S * n_obs {return}
	if !(options.k_threshold >= 0) || options.max_iter < 0 {return}
	for v in upars {if !_finite1(v) {return}}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	mdl := model
	ld0 := make([]f64, S, ta)
	ll := log_lik
	if ll == nil {ll = make([]f64, S * n_obs, ta)}
	base := _Loo_Base {
		model = &mdl,
		u     = upars,
		dim   = dim,
		n     = n_obs if log_lik == nil else 0,
		ld    = ld0,
		ll    = ll,
	}
	util.parallel_for(S, &base, _loo_base_body)
	for v in ld0 {if !_finite1(v) {return}}
	res = loo(ll, n_obs, r_eff, allocator) or_return
	res.mm_steps = make([]int, n_obs, allocator)
	thr := options.k_threshold if options.k_threshold > 0 else res.k_threshold
	col := make([]f64, S, ta)
	lpd := 0.0
	for i in 0 ..< n_obs {
		for s in 0 ..< S {col[s] = ll[s * n_obs + i]}
		lpd += _lse(col) - math.ln(f64(S))
		if !(res.k_hat[i] > thr) {continue}
		re := r_eff[i] if r_eff != nil else 1
		elpd, k, steps := _loo_mm_i(&mdl, upars, dim, ld0, col, i, re, thr, options)
		if steps > 0 {
			res.pointwise[i], res.k_hat[i], res.mm_steps[i] = elpd, k, steps
		}
	}
	res.n_flagged = 0
	for k in res.k_hat {if !(k <= res.k_threshold) {res.n_flagged += 1}}
	_ic_totals(&res, lpd)
	return res, true
}

// The Loo_Model of a bayes_glm fit, for loo_moment_match from
// fit.sample.samples: the model's log density (bayes_glm_log_density) and
// each observation's log likelihood with its constants, as in fit.log_lik.
// data is fit, which must outlive the model.
bayes_glm_loo_model :: proc(fit: ^Bayes_Glm) -> Loo_Model {
	ld :: proc(x, grad: []f64, data: rawptr) -> f64 {
		return bayes_glm_log_density(x, grad, &(^Bayes_Glm)(data).model)
	}
	ll :: proc(x: []f64, i: int, data: rawptr) -> f64 {
		w.TEMP_GUARD()
		m := &(^Bayes_Glm)(data).model
		s := _glm_state(m, x, context.temp_allocator)
		l, _, _, _, _, _, _ := _glm_row(m, &s, i, _glm_eta(m, &s, i), true)
		return l + _glm_log_const(m, i)
	}
	return Loo_Model{ld, ll, fit}
}

// PSIS-LOO of a bayes_glm fit from fit.log_lik, with the relative
// efficiencies of its chains (loo_relative_eff). With moment_match,
// observations whose k̂ is above the threshold are moment matched
// (loo_moment_match with bayes_glm_loo_model). Free with loo_destroy.
bayes_glm_loo :: proc(
	fit: ^Bayes_Glm,
	moment_match := false,
	mm := Loo_Mm_Options{},
	allocator := context.allocator,
) -> (
	res: Loo_Result,
	ok: bool,
) {
	n := fit.model.n
	r := fit.sample
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	r_eff := loo_relative_eff(fit.log_lik, n, r.chains, context.temp_allocator)
	if moment_match {
		return loo_moment_match(
			bayes_glm_loo_model(fit),
			r.samples,
			fit.model.dim,
			n,
			fit.log_lik,
			r_eff,
			mm,
			allocator,
		)
	}
	return loo(fit.log_lik, n, r_eff, allocator)
}

// ---------------------------------------------------------------------------
// internals

// the log density and every observation's log likelihood (n = 0: none) at
// the draws
@(private = "file")
_Loo_Base :: struct {
	model:  ^Loo_Model,
	u:      []f64,
	dim, n: int,
	ld:     []f64, // S
	ll:     []f64, // S x n
}

@(private = "file")
_loo_base_body :: proc(data: rawptr, begin, end: int) {
	e := (^_Loo_Base)(data)
	m := e.model
	for s in begin ..< end {
		w.TEMP_GUARD()
		x := e.u[s * e.dim:][:e.dim]
		e.ld[s] = m.log_density(x, nil, m.data)
		for i in 0 ..< e.n {e.ll[s * e.n + i] = m.log_lik_i(x, i, m.data)}
	}
}

// the log density and observation i's log likelihood at the draws (nil:
// skip)
@(private = "file")
_Loo_Eval :: struct {
	model:  ^Loo_Model,
	u:      []f64,
	dim, i: int,
	ld, ll: []f64,
}

@(private = "file")
_loo_eval_body :: proc(data: rawptr, begin, end: int) {
	e := (^_Loo_Eval)(data)
	m := e.model
	for s in begin ..< end {
		w.TEMP_GUARD()
		x := e.u[s * e.dim:][:e.dim]
		if e.ld != nil {e.ld[s] = m.log_density(x, nil, m.data)}
		if e.ll != nil {e.ll[s] = m.log_lik_i(x, e.i, m.data)}
	}
}

@(private = "file")
_loo_eval :: proc(model: ^Loo_Model, u: []f64, dim, i: int, ld, ll: []f64) {
	e := _Loo_Eval {
		model = model,
		u     = u,
		dim   = dim,
		i     = i,
		ld    = ld,
		ll    = ll,
	}
	util.parallel_for(len(u) / dim, &e, _loo_eval_body)
}

// moment matching of observation i from the draws upars with log density
// ld0 and log likelihood ll0 of observation i at them: elpd_i, k̂ after the
// last map kept, and the number of maps kept (0: none helped)
@(private = "file")
_loo_mm_i :: proc(
	model: ^Loo_Model,
	upars: []f64,
	d: int,
	ld0, ll0: []f64,
	i: int,
	r_eff, thr: f64,
	options: Loo_Mm_Options,
) -> (
	elpd, k: f64,
	steps: int,
) {
	w.TEMP_GUARD()
	ta := context.temp_allocator
	S := len(upars) / d
	max_iter := options.max_iter if options.max_iter > 0 else 30
	u := make([]f64, S * d, ta)
	un := make([]f64, S * d, ta)
	copy(u, upars)
	ll := make([]f64, S, ta)
	lln := make([]f64, S, ta)
	copy(ll, ll0)
	ld := make([]f64, S, ta)
	lr := make([]f64, S, ta)
	lw := make([]f64, S, ta)
	lwn := make([]f64, S, ta)
	for v, s in ll {lr[s] = -v}
	k = _mm_psis(lr, lw, r_eff)
	if math.is_inf(k) {return}
	// the total map T(x) = A x + c (A row-major, then c), and one step's
	T := make([]f64, d * d + d, ta)
	for j in 0 ..< d {T[j * d + j] = 1}
	aff := make([]f64, d * d + d, ta)
	tmp := make([]f64, d * d + d, ta)
	for steps < max_iter && k > thr {
		improved := false
		for kind in 0 ..< 3 {
			if kind == 2 && options.no_cov {break}
			for &v in aff {v = 0}
			_mm_map(kind, u, S, d, lw, un, aff)
			_loo_eval(model, un, d, i, ld, lln)
			for s in 0 ..< S {
				v := ld[s] - lln[s] - ld0[s]
				lr[s] = v if !math.is_nan(v) else math.NEG_INF_F64
			}
			kn := _mm_psis(lr, lwn, r_eff)
			if kn < k {
				u, un = un, u
				lw, lwn = lwn, lw
				ll, lln = lln, ll
				k = kn
				_loo_compose(T, aff, tmp, d)
				improved = true
				break
			}
		}
		if !improved {break}
		steps += 1
	}
	if steps > 0 && !options.no_split {
		_loo_split(model, upars, d, i, r_eff, T, ll, lw)
	}
	for s in 0 ..< S {lr[s] = ll[s] + lw[s]}
	return _lse(lr), k, steps
}

// T = step ∘ T for affine maps stored as A (d x d) then c
@(private = "file")
_loo_compose :: proc(T, step, tmp: []f64, d: int) {
	for a in 0 ..< d {
		for b in 0 ..< d {
			acc := 0.0
			for j in 0 ..< d {acc += step[a * d + j] * T[j * d + b]}
			tmp[a * d + b] = acc
		}
		acc := step[d * d + a]
		for j in 0 ..< d {acc += step[a * d + j] * T[d * d + j]}
		tmp[d * d + a] = acc
	}
	copy(T, tmp)
}

// the split step (loo's loo_moment_match_split, with the exact inverse map):
// the first half of the draws moved by T, the second half kept; the log
// weights against the mixture of the posterior and its image under T,
// whose density at y is p(T⁻¹ y) / |det A|, Pareto smoothed into lw, and
// observation i's log likelihood at these draws into ll. Leaves ll and lw
// as they are when A is singular or the weights cannot be smoothed.
@(private = "file")
_loo_split :: proc(
	model: ^Loo_Model,
	upars: []f64,
	d, i: int,
	r_eff: f64,
	T: []f64,
	ll, lw: []f64,
) {
	w.TEMP_GUARD()
	ta := context.temp_allocator
	S := len(upars) / d
	half := S / 2
	A, c := T[:d * d], T[d * d:]
	lu := make([]f64, d * d, ta)
	copy(lu, A)
	piv := make([]int, d, ta)
	if !la.lu_factor(lu, d, piv) {return}
	logdet := 0.0
	for j in 0 ..< d {logdet += math.ln(abs(lu[j * d + j]))}
	fwd := make([]f64, S * d, ta) // T(θ) in the first half, θ in the second
	inv := make([]f64, S * d, ta) // θ in the first half, T⁻¹(θ) in the second
	copy(fwd, upars)
	copy(inv, upars)
	for s in 0 ..< half {
		x := upars[s * d:][:d]
		for a in 0 ..< d {
			acc := c[a]
			for b in 0 ..< d {acc += A[a * d + b] * x[b]}
			fwd[s * d + a] = acc
		}
	}
	for s in half ..< S {
		y := inv[s * d:][:d]
		for a in 0 ..< d {y[a] -= c[a]}
		la.lu_solve_factored(lu, d, piv, y)
	}
	lpf := make([]f64, S, ta)
	lpi := make([]f64, S, ta)
	llh := make([]f64, S, ta)
	_loo_eval(model, fwd, d, i, lpf, llh)
	_loo_eval(model, inv, d, i, lpi, nil)
	lr := make([]f64, S, ta)
	for s in 0 ..< S {
		a, b := lpf[s], lpi[s] - logdet
		mx := max(a, b)
		v := math.NEG_INF_F64
		if !math.is_inf(mx, -1) && !math.is_nan(mx) {
			den := mx + math.log1p(math.exp(min(a, b) - mx))
			v = a - llh[s] - den
		}
		lr[s] = v if !math.is_nan(v) else math.NEG_INF_F64
	}
	lws := make([]f64, S, ta)
	if math.is_inf(_mm_psis(lr, lws, r_eff)) {return}
	copy(lw, lws)
	copy(ll, llh)
}
