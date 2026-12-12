package optimize

import l "../linalg"
import "core:math"

// ============================================================================
// Damped Newton's method with analytic derivatives
// ============================================================================
// For smooth objectives of a few dozen parameters whose gradient and Hessian
// are known (log-likelihoods of regression models, for example): Newton
// converges quadratically near the optimum, where L-BFGS slows down, and the
// Hessian at the end gives standard errors.

// f at x; also the gradient (grad != nil) and the Hessian (hess != nil, n x n
// row-major) there. ok = false where f is not defined (outside its domain):
// the line search then shortens the step.
Newton_Func :: proc(x, grad, hess: []f64, user_data: rawptr) -> (f: f64, ok: bool)

// Called after every step: returning true stops the iteration, reported as
// not converged (for example, a parameter running to infinity)
Newton_Stop :: proc(x: []f64, user_data: rawptr) -> bool

Newton_Options :: struct {
	max_iter: int, // 0: 100
	stop:     Newton_Stop, // nil: none
}

Newton_Result :: struct {
	f:          f64, // the objective at the final x
	iterations: int,
	converged:  bool,
	ok:         bool, // false: f was not defined at the starting point
}

// Minimizes f from x, which receives the minimizer. Each step solves
// (H + λ I) s = -g by Cholesky, with λ = 0 unless H is not positive
// definite (λ then grows from 1e-8 max |H_jj| until it is), and halves the
// step until f does not rise (up to 60 times; an undefined f counts as a
// rise). Converged when the step, relative to max(1, |x_j|) in each
// component, falls below 1e-15, or below 1e-12 for three steps in a row
// (the rounding floor). Not converged when max_iter is reached, the
// derivatives overflow, λ exceeds 1e12 max |H_jj|, no shortened step keeps
// f from rising (converged nevertheless if that step was below 1e-10), or
// options.stop returns true.
newton_minimize :: proc(
	f: Newton_Func,
	x: []f64,
	user_data: rawptr,
	options := Newton_Options{},
) -> Newton_Result {
	return _newton(f, x, user_data, options, -1)
}

// newton_maximize maximizes f (a log-likelihood, say) in the same way:
// (-H + λ I) s = g, halving until f does not fall
newton_maximize :: proc(
	f: Newton_Func,
	x: []f64,
	user_data: rawptr,
	options := Newton_Options{},
) -> Newton_Result {
	return _newton(f, x, user_data, options, 1)
}

// s = 1 maximizes, s = -1 minimizes; the code is that of maximizing s f,
// with every multiplication by s exact
@(private)
_newton :: proc(
	f: Newton_Func,
	theta: []f64,
	user_data: rawptr,
	options: Newton_Options,
	s: f64,
) -> (
	res: Newton_Result,
) {
	d := len(theta)
	max_iter := options.max_iter if options.max_iter > 0 else 100
	ta := context.temp_allocator
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	grad2 := make([]f64, d, ta)
	hess2 := make([]f64, d * d, ta)
	a := make([]f64, d * d, ta)
	step := make([]f64, d, ta)
	trial := make([]f64, d, ta)
	defer {
		delete(trial, ta)
		delete(step, ta)
		delete(a, ta)
		delete(hess2, ta)
		delete(grad2, ta)
		delete(hess, ta)
		delete(grad, ta)
	}
	fv, ok := f(theta, grad, hess, user_data)
	if !ok {return {f = fv}}
	res.ok = true
	small := 0
	for res.iterations < max_iter {
		res.iterations += 1
		// derivatives that overflowed (an extreme trial point): stop
		finite := true
		for v in grad {finite = finite && !math.is_nan(v) && !math.is_inf(v)}
		for v in hess {finite = finite && !math.is_nan(v) && !math.is_inf(v)}
		if !finite {break}
		lambda := 0.0
		diag := 0.0
		for j in 0 ..< d {diag = max(diag, abs(hess[j * d + j]))}
		solved := false
		for {
			for i in 0 ..< d * d {a[i] = -s * hess[i]}
			for j in 0 ..< d {a[j * d + j] += lambda; step[j] = s * grad[j]}
			if l.chol_factor(a, d) {l.chol_solve(a, d, step); solved = true; break}
			lambda = max(2 * lambda, 1e-8 * max(diag, 1))
			if lambda > 1e12 * max(diag, 1) {break}
		}
		if !solved {break}
		size := 0.0
		for j in 0 ..< d {size = max(size, abs(step[j]) / max(1, abs(theta[j])))}
		// the full step is evaluated with its derivatives, which are kept
		// when it is accepted (the usual case)
		t := 1.0
		accepted := false
		new_f: f64
		for k in 0 ..< 60 {
			for j in 0 ..< d {trial[j] = theta[j] + t * step[j]}
			v, vok := f(trial, grad2 if k == 0 else nil, hess2 if k == 0 else nil, user_data)
			if vok && s * v >= s * fv - 1e-12 * abs(fv) {accepted = true; new_f = v; break}
			t /= 2
		}
		if !accepted {res.converged = size < 1e-10; break}
		copy(theta, trial)
		if t == 1 {
			fv = new_f
			grad, grad2 = grad2, grad
			hess, hess2 = hess2, hess
		} else {
			v, vok := f(theta, grad, hess, user_data)
			if !vok {res.ok = false; break}
			fv = v
		}
		if options.stop != nil && options.stop(theta, user_data) {break}
		if size * t < 1e-15 {res.converged = true; break}
		if size * t < 1e-12 {small += 1; if small >= 3 {res.converged = true; break}}
	}
	res.f = fv
	return res
}
