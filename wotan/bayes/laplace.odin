package bayes

import w "../core"
import la "../linalg"
import opt "../optimize"
import st "../stats"
import "core:math"
import "core:mem"

// The Laplace approximation: the posterior approximated by the normal
// distribution centred at its mode, with covariance the inverse of the
// negative Hessian of the log density there. It is exact for normal
// posteriors and close for nearly normal ones; its log evidence
// log p(mode) + d/2 log 2π + 1/2 log|Σ| approximates the log marginal
// likelihood when the log density includes all constants.
//
// The mode is found by L-BFGS on the negative log density and polished by
// Newton steps; the Hessian comes from central differences of the gradient
// (analytic, or itself by central differences) with Richardson
// extrapolation, on steps of a tenth of each coordinate's posterior
// standard deviation.

Laplace_Result :: struct {
	mode:         []f64,
	cov:          []f64, // dim x dim, row-major: the inverse negative Hessian at the mode
	log_density:  f64, // at the mode
	log_evidence: f64, // log_density + dim/2 log 2π + 1/2 log |cov|
	allocator:    mem.Allocator,
}

laplace_destroy :: proc(r: ^Laplace_Result) {
	delete(r.mode, r.allocator)
	delete(r.cov, r.allocator)
	r^ = {}
}

// The approximation as a multivariate normal (a view of r's slices)
laplace_normal :: proc(r: Laplace_Result) -> st.Mv_Normal {
	return st.Mv_Normal{r.mode, r.cov}
}

// The Laplace approximation of the distribution with log density f from
// init (nil = zeros). ok = false when the log density is not finite at
// init, or the Hessian at the optimum is not negative definite (no mode).
laplace :: proc(
	f: Log_Density,
	data: rawptr,
	dim: int,
	init: []f64 = nil,
	has_gradient := false,
	allocator := context.allocator,
) -> (
	res: Laplace_Result,
	ok: bool,
) {
	if dim < 1 || f == nil || (init != nil && len(init) != dim) {return {}, false}
	mode := make([]f64, dim, allocator)
	cov := make([]f64, dim * dim, allocator)
	defer if !ok {
		delete(mode, allocator)
		delete(cov, allocator)
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	t := _Target{f, data, dim, has_gradient}
	if init != nil {copy(mode, init)}
	g := make([]f64, dim, context.temp_allocator)
	lp := _logp(&t, mode, g)
	if math.is_nan(lp) || math.is_inf(lp) {return {}, false}

	// L-BFGS on -log p
	neg :: proc(x, grad: []f64, data: rawptr) -> f64 {
		t := (^_Target)(data)
		v := _logp(t, x, grad)
		for &e in grad {e = -e}
		return -v if !math.is_nan(v) else math.inf_f64(1)
	}
	opt.lbfgs_minimize(
		neg,
		mode,
		&t,
		max_iter = 2000,
		gtol = 1e-9,
		allocator = context.temp_allocator,
	)

	// Newton steps with the Hessian, the last on steps of a tenth of the
	// posterior standard deviations
	gradf :: proc(x, grad: []f64, data: rawptr) -> (f64, bool) {
		v := _logp((^_Target)(data), x, grad)
		return v, !math.is_nan(v) && !math.is_inf(v)
	}
	steps := make([]f64, dim, context.temp_allocator)
	hess := make([]f64, dim * dim, context.temp_allocator)
	l := make([]f64, dim * dim, context.temp_allocator)
	for j in 0 ..< dim {steps[j] = 1e-4 * max(abs(mode[j]), 1)}
	for it in 0 ..< 6 {
		if !opt.hessian_from_gradient(gradf, mode, steps, hess, &t) {return {}, false}
		for v, k in hess {l[k] = -v}
		if !la.chol_factor(l, dim) {return {}, false}
		lp = _logp(&t, mode, g)
		delta := make([]f64, dim, context.temp_allocator)
		copy(delta, g)
		la.chol_solve(l, dim, delta)
		la.chol_inverse(l, dim, cov)
		// take the step only while it raises the log density
		trial := make([]f64, dim, context.temp_allocator)
		for j in 0 ..< dim {trial[j] = mode[j] + delta[j]}
		lt := _logp(&t, trial, nil)
		if lt > lp {copy(mode, trial)}
		for j in 0 ..< dim {steps[j] = 0.1 * math.sqrt(cov[j * dim + j])}
		small := true
		for j in 0 ..< dim {if abs(delta[j]) > 1e-10 * math.sqrt(cov[j * dim + j]) {small = false}}
		if small && it >= 1 {break}
	}
	// the final Hessian at the mode
	if !opt.hessian_from_gradient(gradf, mode, steps, hess, &t) {return {}, false}
	for v, k in hess {l[k] = -v}
	if !la.chol_factor(l, dim) {return {}, false}
	la.chol_inverse(l, dim, cov)
	lp = _logp(&t, mode, nil)
	logdet := 0.0
	for j in 0 ..< dim {logdet -= 2 * math.ln(l[j * dim + j])} 	// log |cov| = -log |-H|
	res = Laplace_Result {
		mode         = mode,
		cov          = cov,
		log_density  = lp,
		log_evidence = lp + 0.5 * f64(dim) * math.ln(2 * math.PI) + 0.5 * logdet,
		allocator    = allocator,
	}
	return res, true
}
