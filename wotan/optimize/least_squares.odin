package optimize

import w "../core"
import l "../linalg"
import "../util"
import "core:math"
import "core:mem"

// ============================================================================
// Bounded nonlinear least squares (Levenberg-Marquardt)
// ============================================================================
// Minimizes ½·Σ r_i(x)² over box-bounded parameters, the standard method for
// fitting model prices or volatilities to quotes.
//
// Projected Levenberg-Marquardt with an active set: every iterate stays in the
// box. A parameter on a bound whose gradient points out of the box is held
// there for the iteration; the others take the step solving
// (JᵀJ + μ·diag(JᵀJ))·δ = −Jᵀr, computed by QR (linalg.lstsq) on the stacked
// system [J; √(μ·D)]·δ ≈ [−r; 0] so that the conditioning of J is not squared,
// and clipped to the box. The damping μ follows the
// ratio of actual to predicted decrease of the step actually taken (Nielsen
// 1999). The Jacobian comes from central differences (one-sided at a bound),
// its 2n probes optionally in parallel, unless config.jacobian gives it
// analytically. Solutions on a bound are found exactly.
//
// Stops (converged) when the relative decrease of the cost falls below ftol,
// the step below xtol·(|x| + xtol), or the projected gradient below gtol.
// The .scale field of the parameters is not used.
//
// method = .Trust_Region runs MINPACK's lmder instead (scipy.optimize.leastsq,
// R's minpack.lm): the step minimizes the Gauss-Newton model within a
// trust region ‖D·δ‖ <= Δ, D the largest column norms of J seen so far, Δ
// starting at 100·‖D·x₀‖ and following the gain ratio; the damping that puts
// the step on the region's boundary comes from MINPACK's lmpar (pivoted QR of
// J, Givens updates per trial damping). It reaches minima that the damping
// rule above misses when a parameter's column vanishes on a plateau. Bounds
// use the same active set and clipping; without bounds the iterates are
// MINPACK's. Its tolerances have MINPACK's meaning: ftol the relative
// decrease of the sum of squares (actual and predicted), xtol the trust
// radius relative to ‖D·x‖, gtol the largest cosine between the residuals
// and a column of J (defaults ftol = xtol = 1.49012e-8, gtol = 0, as scipy).
// converged is false when a tolerance below machine precision ends the run.

// Fills residuals (length n_residuals) at the parameter values x
Residual_Func :: proc(x: []f64, residuals: []f64, user_data: rawptr)

// Fills jac (n_residuals x n, row-major) with the derivatives of the
// residuals by the parameters at x
Jacobian_Func :: proc(x: []f64, jac: []f64, user_data: rawptr)

Least_Squares_Method :: enum {
	Levenberg_Marquardt, // damping by the gain ratio (Nielsen), the default
	Trust_Region, // MINPACK lmder (scipy leastsq)
}

Least_Squares_Config :: struct {
	method:             Least_Squares_Method,
	max_iter:           int, // Jacobian evaluations (0 = 100)
	ftol:               f64, // 0 = 1e-12 (Trust_Region: 1.49012e-8)
	xtol:               f64, // 0 = 1e-10 (Trust_Region: 1.49012e-8)
	gtol:               f64, // 0 = 1e-14 (Trust_Region: 0)
	fd_step:            f64, // finite-difference step, scaled by 1 + |x| (0 = 1e-6)
	// Evaluate the 2n Jacobian probes in parallel. The residual function must
	// then be safe to call from several threads (scratch memory from
	// context.temp_allocator only). Results are identical to a serial run.
	parallel:           bool,
	// Analytic Jacobian of the residuals; nil = central differences
	jacobian:           Jacobian_Func,
	// Damp each parameter by the largest diag(JᵀJ) seen so far instead of the
	// current one (MINPACK's lmder scaling): keeps parameters whose column
	// vanishes on a plateau (an exponential that underflows) from jumping
	accumulate_scaling: bool,
}

Least_Squares_Result :: struct {
	x:           []f64, // parameters at the minimum
	cost:        f64, // ½·Σ r²
	rms:         f64, // √(Σ r² / n_residuals)
	converged:   bool, // a tolerance was met (false: max_iter or no further progress)
	iterations:  int,
	evaluations: int, // residual evaluations
	allocator:   mem.Allocator,
}

least_squares :: proc(
	params: []Calibration_Param,
	residual: Residual_Func,
	n_residuals: int,
	user_data: rawptr,
	config: Least_Squares_Config = {},
	allocator := context.allocator,
) -> Least_Squares_Result {
	n, m := len(params), n_residuals
	max_iter := config.max_iter if config.max_iter > 0 else 100
	ftol := config.ftol if config.ftol > 0 else 1e-12
	xtol := config.xtol if config.xtol > 0 else 1e-10
	gtol := config.gtol if config.gtol > 0 else 1e-14
	fd_step := config.fd_step if config.fd_step > 0 else 1e-6

	result := Least_Squares_Result {
		x         = make([]f64, n, allocator),
		allocator = allocator,
	}
	x := make([]f64, n, allocator)
	x_new := make([]f64, n, allocator)
	lo := make([]f64, n, allocator)
	hi := make([]f64, n, allocator)
	r := make([]f64, m, allocator)
	r_new := make([]f64, m, allocator)
	J := l.matrix_new(f64, m, n, allocator)
	free := make([]bool, n, allocator)
	idx := make([]int, n, allocator)
	steps := make([]f64, 2 * n, allocator) // signed offsets of the probes (0: base point)
	probes := make([]f64, 2 * n * n, allocator)
	probe_res := make([]f64, 2 * n * m, allocator)
	defer {
		delete(x, allocator)
		delete(x_new, allocator)
		delete(lo, allocator)
		delete(hi, allocator)
		delete(r, allocator)
		delete(r_new, allocator)
		l.matrix_free(&J)
		delete(free, allocator)
		delete(idx, allocator)
		delete(steps, allocator)
		delete(probes, allocator)
		delete(probe_res, allocator)
	}

	for p, i in params {
		lo[i], hi[i] = p.lower, p.upper
		x[i] = clamp(p.init, p.lower, p.upper)
	}
	residual(x, r, user_data)
	result.evaluations += 1
	cost := _ls_cost(r)

	job := _LS_Job {
		residual  = residual,
		user_data = user_data,
		x         = x,
		steps     = steps,
		probes    = probes,
		probe_res = probe_res,
		n         = n,
		m         = m,
	}

	if config.method == .Trust_Region {
		_ls_trust_region(&job, config, &result, x, r, lo, hi, J.data, &cost, fd_step, max_iter)
		copy(result.x, x)
		result.cost = cost
		result.rms = math.sqrt(2.0 * cost / f64(max(m, 1)))
		return result
	}

	mu, nu := 0.0, 2.0
	scale := make([]f64, n, allocator)
	defer delete(scale, allocator)
	outer: for iter in 0 ..< max_iter {
		result.iterations = iter + 1
		w.TEMP_GUARD() // per-iteration scratch

		result.evaluations += _ls_jacobian(&job, config, J.data, r, lo, hi, fd_step)

		// Gradient g = Jᵀr and Gauss-Newton matrix A = JᵀJ (gain ratio, scaling)
		A := l.xtx_simd(&J, context.temp_allocator)
		g := l.xty(&J, r, context.temp_allocator)
		max_diag := 0.0
		for a in 0 ..< n {max_diag = max(max_diag, A.data[a * n + a])}
		for a in 0 ..< n {
			d := A.data[a * n + a]
			scale[a] = max(scale[a], d) if config.accumulate_scaling else d
		}

		// Active set: parameters on a bound that the descent direction −g leaves
		n_free := 0
		pg := 0.0
		for a in 0 ..< n {
			free[a] = !(x[a] <= lo[a] && g[a] > 0) && !(x[a] >= hi[a] && g[a] < 0)
			if free[a] {
				idx[n_free] = a
				n_free += 1
				pg = max(pg, abs(g[a]))
			}
		}
		if !_ls_finite(pg) {break}
		if pg <= gtol {
			result.converged = true
			break
		}
		if iter == 0 {mu = 1e-3 * max_diag}

		// Stacked system [J_free; √(μ·D)]·δ ≈ [−r; 0] over the free parameters,
		// D = diag(JᵀJ) floored for parameters with no effect. Its least-squares
		// solution is the step (JᵀJ + μ·D)δ = −Jᵀr; QR avoids squaring cond(J).
		stacked := l.matrix_new(f64, m + n_free, n_free, context.temp_allocator)
		rhs := make([]f64, m + n_free, context.temp_allocator)
		for i in 0 ..< m {
			for a in 0 ..< n_free {stacked.data[i * n_free + a] = J.data[i * n + idx[a]]}
			rhs[i] = -r[i]
		}

		for {
			for a in 0 ..< n_free {
				ia := idx[a]
				row := stacked.data[(m + a) * n_free:][:n_free]
				for &v in row {v = 0}
				row[a] = math.sqrt(mu * max(scale[ia], 1e-12 * max_diag))
			}
			sol := l.lstsq(&stacked, rhs, .QR, context.temp_allocator)
			delta := sol.beta
			ok := true
			for d in delta {ok &&= _ls_finite(d)}
			if !ok {
				mu, nu = mu * nu, nu * 2
				if nu > 1e30 {break outer}
				continue
			}

			// Step clipped to the box
			copy(x_new, x)
			for a in 0 ..< n_free {
				ia := idx[a]
				x_new[ia] = clamp(x[ia] + delta[a], lo[ia], hi[ia])
			}
			step_norm, x_norm := 0.0, 0.0
			for a in 0 ..< n {
				d := x_new[a] - x[a]
				step_norm += d * d
				x_norm += x[a] * x[a]
			}
			if math.sqrt(step_norm) <= xtol * (math.sqrt(x_norm) + xtol) {
				result.converged = true
				break outer
			}

			residual(x_new, r_new, user_data)
			result.evaluations += 1
			cost_new := _ls_cost(r_new)

			// Decrease predicted by the Gauss-Newton model for the step taken:
			// −gᵀs − ½·sᵀAs
			pred := 0.0
			for a in 0 ..< n {
				sa := x_new[a] - x[a]
				As := 0.0
				for b in 0 ..< n {As += A.data[a * n + b] * (x_new[b] - x[b])}
				pred -= g[a] * sa + 0.5 * sa * As
			}
			rho := (cost - cost_new) / pred if pred > 0 else -1
			if _ls_finite(cost_new) && rho > 0 {
				decrease := cost - cost_new
				copy(x, x_new)
				copy(r, r_new)
				cost = cost_new
				mu *= max(1.0 / 3.0, 1.0 - math.pow(2.0 * rho - 1.0, 3))
				nu = 2
				if decrease <= ftol * cost {
					result.converged = true
					break outer
				}
				break
			}
			mu, nu = mu * nu, nu * 2
			if nu > 1e30 {break outer} 	// no further progress possible
		}
	}

	copy(result.x, x)
	result.cost = cost
	result.rms = math.sqrt(2.0 * cost / f64(max(m, 1)))
	return result
}

least_squares_result_free :: proc(result: ^Least_Squares_Result) {
	delete(result.x, result.allocator)
	result.x = nil
}

@(private = "file")
_ls_finite :: #force_inline proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}

@(private = "file")
_ls_cost :: proc(r: []f64) -> f64 {
	s := 0.0
	for v in r {s += v * v}
	return 0.5 * s if _ls_finite(s) else math.inf_f64(1)
}

@(private = "file")
_LS_Job :: struct {
	residual:  Residual_Func,
	user_data: rawptr,
	x:         []f64,
	steps:     []f64,
	probes:    []f64,
	probe_res: []f64,
	n, m:      int,
}

// Probe k moves parameter k/2 by steps[k]; zero steps (bounds) are skipped
@(private = "file")
_ls_probe_range :: proc(data: rawptr, begin, end: int) {
	job := (^_LS_Job)(data)
	n, m := job.n, job.m
	for k in begin ..< end {
		if job.steps[k] == 0 {continue}
		probe := job.probes[k * n:][:n]
		copy(probe, job.x)
		probe[k / 2] += job.steps[k]
		w.TEMP_GUARD()
		job.residual(probe, job.probe_res[k * m:][:m], job.user_data)
	}
}

// Jacobian (m x n row-major) at job.x into jac: analytic, or central
// differences, one-sided where a bound is within h. Returns the residual
// evaluations used.
@(private = "file")
_ls_jacobian :: proc(
	job: ^_LS_Job,
	config: Least_Squares_Config,
	jac: []f64,
	r, lo, hi: []f64,
	fd_step: f64,
) -> int {
	x, n, m := job.x, job.n, job.m
	if config.jacobian != nil {
		config.jacobian(x, jac, job.user_data)
		return 0
	}
	steps, probe_res := job.steps, job.probe_res
	for j in 0 ..< n {
		h := fd_step * (1.0 + abs(x[j]))
		steps[2 * j] = h if x[j] + h <= hi[j] else 0
		steps[2 * j + 1] = -h if x[j] - h >= lo[j] else 0
	}
	if config.parallel {
		util.parallel_for(2 * n, job, _ls_probe_range)
	} else {
		_ls_probe_range(job, 0, 2 * n)
	}
	for j in 0 ..< n {
		hp, hm := steps[2 * j], steps[2 * j + 1]
		plus := probe_res[(2 * j) * m:][:m] if hp != 0 else r
		minus := probe_res[(2 * j + 1) * m:][:m] if hm != 0 else r
		span := hp - hm
		for i in 0 ..< m {jac[i * n + j] = (plus[i] - minus[i]) / span if span > 0 else 0}
	}
	return 2 * n
}

// ============================================================================
// MINPACK lmder (Moré, Garbow, Hillstrom 1980), with the active set of the
// bounded problem. Matrices are column-major with leading dimension ld, as
// in MINPACK; indices are 0-based.
// ============================================================================

@(private = "file")
_ls_trust_region :: proc(
	job: ^_LS_Job,
	config: Least_Squares_Config,
	result: ^Least_Squares_Result,
	x, r, lo, hi, J: []f64,
	cost: ^f64,
	fd_step: f64,
	max_iter: int,
) {
	n, m := job.n, job.m
	ftol := config.ftol if config.ftol > 0 else 1.49012e-8
	xtol := config.xtol if config.xtol > 0 else 1.49012e-8
	gtol := config.gtol
	EPS :: 2.220446049250313e-16
	FACTOR :: 100.0
	ld := max(m, n) // rows of the factored matrix (zero rows when m < n)
	ta := context.temp_allocator
	w.TEMP_GUARD()
	diag := make([]f64, n, ta) // per parameter, kept across active-set changes
	fjac := make([]f64, ld * n, ta)
	free_idx := make([]int, n, ta)
	ipvt := make([]int, n, ta)
	rdiag := make([]f64, n, ta)
	acnorm := make([]f64, n, ta)
	dsub := make([]f64, n, ta)
	qtf := make([]f64, n, ta)
	p := make([]f64, n, ta)
	sdiag := make([]f64, n, ta)
	wa := make([]f64, ld, ta)
	wb := make([]f64, n, ta)
	wc := make([]f64, n, ta)
	x_new := make([]f64, n, ta)
	r_new := make([]f64, m, ta)
	Js := make([]f64, m, ta)

	fnorm := _ls_enorm(r)
	par, delta, xnorm := 0.0, 0.0, 0.0
	first := true // MINPACK's iter == 1: until the first successful step
	outer: for iter in 0 ..< max_iter {
		result.iterations = iter + 1
		w.TEMP_GUARD() // per-iteration scratch of the callbacks
		result.evaluations += _ls_jacobian(job, config, J, r, lo, hi, fd_step)

		// Active set: parameters on a bound that the descent direction −Jᵀr leaves
		nf := 0
		for a in 0 ..< n {
			g := 0.0
			for i in 0 ..< m {g += J[i * n + a] * r[i]}
			if !(x[a] <= lo[a] && g > 0) && !(x[a] >= hi[a] && g < 0) {
				free_idx[nf] = a
				nf += 1
			}
		}
		if nf == 0 {
			result.converged = true
			break
		}
		for c in 0 ..< nf {
			col := fjac[c * ld:][:ld]
			for i in 0 ..< m {col[i] = J[i * n + free_idx[c]]}
			for i in m ..< ld {col[i] = 0}
		}
		_ls_qrfac(ld, nf, fjac, ld, ipvt, rdiag, acnorm, wb)
		// a Jacobian with NaN or Inf gives no direction: stop, not converged
		for c in 0 ..< nf {
			if !_ls_finite(acnorm[c]) {break outer}
		}

		// Scaling: column norms on the first iteration (and when a parameter
		// first becomes free), then their running maximum
		for c in 0 ..< nf {
			a := free_idx[c]
			if diag[a] == 0 {diag[a] = acnorm[c] if acnorm[c] != 0 else 1}
		}
		if first {
			for a in 0 ..< n {wc[a] = diag[a] * x[a]}
			xnorm = _ls_enorm(wc[:n])
			delta = FACTOR * xnorm
			if delta == 0 {delta = FACTOR}
		}

		// Qᵀr into qtf (first nf entries)
		copy(wa[:m], r)
		for i in m ..< ld {wa[i] = 0}
		for j in 0 ..< nf {
			cj := fjac[j * ld:][:ld]
			if cj[j] != 0 {
				s := 0.0
				for i in j ..< ld {s += cj[i] * wa[i]}
				t := -s / cj[j]
				for i in j ..< ld {wa[i] += cj[i] * t}
			}
			cj[j] = rdiag[j]
			qtf[j] = wa[j]
		}

		// Largest cosine between r and a column of J
		gnorm := 0.0
		if fnorm != 0 {
			for j in 0 ..< nf {
				l := ipvt[j]
				if acnorm[l] == 0 {continue}
				s := 0.0
				for i in 0 ..= j {s += fjac[j * ld + i] * (qtf[i] / fnorm)}
				gnorm = max(gnorm, abs(s / acnorm[l]))
			}
		}
		if gnorm <= gtol {
			result.converged = true
			break
		}
		for c in 0 ..< nf {
			a := free_idx[c]
			diag[a] = max(diag[a], acnorm[c])
			dsub[c] = diag[a]
		}

		for {
			// Step of the damping par that puts ‖D·p‖ near the radius delta
			_ls_lmpar(nf, fjac, ld, ipvt, dsub[:nf], qtf[:nf], delta, &par, p[:nf], sdiag, wb, wc)
			clipped := false
			copy(x_new, x)
			for c in 0 ..< nf {
				a := free_idx[c]
				p[c] = -p[c]
				v := x[a] + p[c]
				if v < lo[a] || v > hi[a] {
					clipped = true
					v = clamp(v, lo[a], hi[a])
				}
				x_new[a] = v
			}
			if clipped {for c in 0 ..< nf {p[c] = x_new[free_idx[c]] - x[free_idx[c]]}}
			for c in 0 ..< nf {wb[c] = dsub[c] * p[c]}
			pnorm := _ls_enorm(wb[:nf])
			if first {delta = min(delta, pnorm)}

			job.residual(x_new, r_new, job.user_data)
			result.evaluations += 1
			fnorm1 := _ls_enorm(r_new)
			actred := -1.0
			if 0.1 * fnorm1 < fnorm {actred = 1 - (fnorm1 / fnorm) * (fnorm1 / fnorm)}

			// Reduction predicted by the linear model, and the directional derivative
			prered, dirder: f64
			if !clipped {
				for j in 0 ..< nf {
					wc[j] = 0
				}
				for j in 0 ..< nf {
					t := p[ipvt[j]]
					for i in 0 ..= j {wc[i] += fjac[j * ld + i] * t}
				}
				t1 := _ls_enorm(wc[:nf]) / fnorm
				t2 := math.sqrt(par) * pnorm / fnorm
				prered = t1 * t1 + t2 * t2 / 0.5
				dirder = -(t1 * t1 + t2 * t2)
			} else {
				// a clipped step is not the model's minimizer: evaluate the model
				rjs, jsjs := 0.0, 0.0
				for i in 0 ..< m {
					s := 0.0
					for c in 0 ..< nf {s += J[i * n + free_idx[c]] * p[c]}
					Js[i] = s
					rjs += r[i] * s
					jsjs += s * s
				}
				prered = -(2 * rjs + jsjs) / (fnorm * fnorm)
				dirder = rjs / (fnorm * fnorm)
			}
			ratio := actred / prered if prered != 0 else 0
			// derivatives or a step beyond the f64 range: the radius cannot be
			// adjusted any more, so no further progress is possible
			if math.is_nan(ratio) || math.is_nan(pnorm) || math.is_nan(delta) {break outer}

			// Radius and damping
			if ratio <= 0.25 {
				t := 0.5 if actred >= 0 else 0.5 * dirder / (dirder + 0.5 * actred)
				if 0.1 * fnorm1 >= fnorm || t < 0.1 || math.is_nan(t) {t = 0.1}
				delta = t * min(delta, pnorm / 0.1)
				par /= t
			} else if par == 0 || ratio >= 0.75 {
				delta = pnorm / 0.5
				par *= 0.5
			}
			if ratio >= 1e-4 {
				copy(x, x_new)
				copy(r, r_new)
				for a in 0 ..< n {wc[a] = diag[a] * x[a]}
				xnorm = _ls_enorm(wc[:n])
				fnorm = fnorm1
				first = false
			}

			if (abs(actred) <= ftol && prered <= ftol && 0.5 * ratio <= 1) ||
			   delta <= xtol * xnorm {
				result.converged = true
				break outer
			}
			// tolerances below machine precision: no further progress possible
			if abs(actred) <= EPS && prered <= EPS && 0.5 * ratio <= 1 {break outer}
			if delta <= EPS * xnorm {break outer}
			if gnorm <= EPS {
				result.converged = true
				break outer
			}
			if ratio >= 1e-4 {break}
		}
	}
	cost^ = _ls_cost(r)
}

// Euclidean norm without destructive underflow or overflow (MINPACK enorm)
@(private = "file")
_ls_enorm :: proc(v: []f64) -> f64 {
	RDWARF :: 3.834e-20
	RGIANT :: 1.304e19
	s1, s2, s3, x1max, x3max := 0.0, 0.0, 0.0, 0.0, 0.0
	agiant := RGIANT / f64(max(len(v), 1))
	for e in v {
		xabs := abs(e)
		if xabs > RDWARF && xabs < agiant {
			s2 += xabs * xabs
		} else if xabs <= RDWARF {
			if xabs > x3max {
				s3 = 1 + s3 * (x3max / xabs) * (x3max / xabs)
				x3max = xabs
			} else if xabs != 0 {
				s3 += (xabs / x3max) * (xabs / x3max)
			}
		} else {
			if xabs > x1max {
				s1 = 1 + s1 * (x1max / xabs) * (x1max / xabs)
				x1max = xabs
			} else {
				s1 += (xabs / x1max) * (xabs / x1max)
			}
		}
	}
	if s1 != 0 {return x1max * math.sqrt(s1 + (s2 / x1max) / x1max)}
	if s2 != 0 {
		if s2 >= x3max {return math.sqrt(s2 * (1 + (x3max / s2) * (x3max * s3)))}
		return math.sqrt(x3max * ((s2 / x3max) + (x3max * s3)))
	}
	return x3max * math.sqrt(s3)
}

// Householder QR with column pivoting of the m x n matrix a (MINPACK qrfac,
// pivot = true): column j of AP is column ipvt[j] of A. On return the strict
// upper triangle of a holds R, rdiag its diagonal, the lower part and the
// diagonal of a the reflectors; acnorm the column norms of A. wa: n scratch.
@(private = "file")
_ls_qrfac :: proc(m, n: int, a: []f64, ld: int, ipvt: []int, rdiag, acnorm, wa: []f64) {
	EPS :: 2.220446049250313e-16
	for j in 0 ..< n {
		acnorm[j] = _ls_enorm(a[j * ld:][:m])
		rdiag[j] = acnorm[j]
		wa[j] = rdiag[j]
		ipvt[j] = j
	}
	for j in 0 ..< min(m, n) {
		kmax := j
		for k in j ..< n {if rdiag[k] > rdiag[kmax] {kmax = k}}
		if kmax != j {
			for i in 0 ..< m {a[j * ld + i], a[kmax * ld + i] = a[kmax * ld + i], a[j * ld + i]}
			rdiag[kmax] = rdiag[j]
			wa[kmax] = wa[j]
			ipvt[j], ipvt[kmax] = ipvt[kmax], ipvt[j]
		}
		cj := a[j * ld:][:m]
		ajnorm := _ls_enorm(cj[j:])
		if ajnorm != 0 {
			if cj[j] < 0 {ajnorm = -ajnorm}
			for i in j ..< m {cj[i] /= ajnorm}
			cj[j] += 1
			for k in j + 1 ..< n {
				ck := a[k * ld:][:m]
				s := 0.0
				for i in j ..< m {s += cj[i] * ck[i]}
				t := s / cj[j]
				for i in j ..< m {ck[i] -= t * cj[i]}
				if rdiag[k] != 0 {
					t = ck[j] / rdiag[k]
					rdiag[k] *= math.sqrt(max(0, 1 - t * t))
					if 0.05 * (rdiag[k] / wa[k]) * (rdiag[k] / wa[k]) <= EPS {
						rdiag[k] = _ls_enorm(ck[j + 1:])
						wa[k] = rdiag[k]
					}
				}
			}
		}
		rdiag[j] = -ajnorm
	}
}

// Solves the least-squares problem [A; D]·x ≈ [b; 0] given the pivoted QR
// of A (r: R in the upper triangle, ipvt) and qtb = Qᵀb (MINPACK qrsolv).
// On return the strict lower triangle of r holds Sᵀ, sdiag the diagonal of
// S, where PᵀAᵀAP + PᵀDDP = SᵀS; the upper triangle of r is kept. wa: n.
@(private = "file")
_ls_qrsolv :: proc(n: int, r: []f64, ld: int, ipvt: []int, diag, qtb, x, sdiag, wa: []f64) {
	for j in 0 ..< n {
		for i in j ..< n {r[j * ld + i] = r[i * ld + j]}
		x[j] = r[j * ld + j]
		wa[j] = qtb[j]
	}
	// eliminate D with Givens rotations
	for j in 0 ..< n {
		l := ipvt[j]
		if diag[l] != 0 {
			for k in j ..< n {sdiag[k] = 0}
			sdiag[j] = diag[l]
			qtbpj := 0.0
			for k in j ..< n {
				if sdiag[k] == 0 {continue}
				rkk := r[k * ld + k]
				sn, cs: f64
				if abs(rkk) < abs(sdiag[k]) {
					cotan := rkk / sdiag[k]
					sn = 0.5 / math.sqrt(0.25 + 0.25 * cotan * cotan)
					cs = sn * cotan
				} else {
					tn := sdiag[k] / rkk
					cs = 0.5 / math.sqrt(0.25 + 0.25 * tn * tn)
					sn = cs * tn
				}
				r[k * ld + k] = cs * rkk + sn * sdiag[k]
				t := cs * wa[k] + sn * qtbpj
				qtbpj = -sn * wa[k] + cs * qtbpj
				wa[k] = t
				for i in k + 1 ..< n {
					t = cs * r[k * ld + i] + sn * sdiag[i]
					sdiag[i] = -sn * r[k * ld + i] + cs * sdiag[i]
					r[k * ld + i] = t
				}
			}
		}
		sdiag[j] = r[j * ld + j]
		r[j * ld + j] = x[j]
	}
	// triangular solve; a singular system gets a least-squares solution
	nsing := n
	for j in 0 ..< n {
		if sdiag[j] == 0 && nsing == n {nsing = j}
		if nsing < n {wa[j] = 0}
	}
	for j := nsing - 1; j >= 0; j -= 1 {
		s := 0.0
		for i in j + 1 ..< nsing {s += r[j * ld + i] * wa[i]}
		wa[j] = (wa[j] - s) / sdiag[j]
	}
	for j in 0 ..< n {x[ipvt[j]] = wa[j]}
}

// Levenberg-Marquardt parameter (MINPACK lmpar): par >= 0 such that the
// solution x of [A; √par·D]·x ≈ [b; 0] has ‖D·x‖ within 10 % of delta,
// or par = 0 when the Gauss-Newton step is inside the region. r, ipvt, qtb
// as for _ls_qrsolv; sdiag, wa1, wa2: n scratch.
@(private = "file")
_ls_lmpar :: proc(
	n: int,
	r: []f64,
	ld: int,
	ipvt: []int,
	diag, qtb: []f64,
	delta: f64,
	par: ^f64,
	x, sdiag, wa1, wa2: []f64,
) {
	DWARF :: 2.2250738585072014e-308
	// Gauss-Newton direction (least squares if R is singular)
	nsing := n
	for j in 0 ..< n {
		wa1[j] = qtb[j]
		if r[j * ld + j] == 0 && nsing == n {nsing = j}
		if nsing < n {wa1[j] = 0}
	}
	for k := nsing - 1; k >= 0; k -= 1 {
		wa1[k] /= r[k * ld + k]
		t := wa1[k]
		for i in 0 ..< k {wa1[i] -= r[k * ld + i] * t}
	}
	for j in 0 ..< n {x[ipvt[j]] = wa1[j]}
	for j in 0 ..< n {wa2[j] = diag[j] * x[j]}
	dxnorm := _ls_enorm(wa2[:n])
	fp := dxnorm - delta
	if fp <= 0.1 * delta {
		par^ = 0
		return
	}

	// Lower bound parl from the Newton step (only for nonsingular R)
	parl := 0.0
	if nsing >= n {
		for j in 0 ..< n {
			l := ipvt[j]
			wa1[j] = diag[l] * (wa2[l] / dxnorm)
		}
		for j in 0 ..< n {
			s := 0.0
			for i in 0 ..< j {s += r[j * ld + i] * wa1[i]}
			wa1[j] = (wa1[j] - s) / r[j * ld + j]
		}
		t := _ls_enorm(wa1[:n])
		parl = ((fp / delta) / t) / t
	}
	// Upper bound paru
	for j in 0 ..< n {
		s := 0.0
		for i in 0 ..= j {s += r[j * ld + i] * qtb[i]}
		wa1[j] = s / diag[ipvt[j]]
	}
	gnorm := _ls_enorm(wa1[:n])
	paru := gnorm / delta
	if paru == 0 {paru = DWARF / min(delta, 0.1)}

	p := par^
	p = max(p, parl)
	p = min(p, paru)
	if p == 0 {p = gnorm / dxnorm}
	for iter := 1;; iter += 1 {
		if p == 0 {p = max(DWARF, 0.001 * paru)}
		t := math.sqrt(p)
		for j in 0 ..< n {wa1[j] = t * diag[j]}
		_ls_qrsolv(n, r, ld, ipvt, wa1[:n], qtb, x, sdiag, wa2)
		for j in 0 ..< n {wa2[j] = diag[j] * x[j]}
		dxnorm = _ls_enorm(wa2[:n])
		prev := fp
		fp = dxnorm - delta
		if abs(fp) <= 0.1 * delta || (parl == 0 && fp <= prev && prev < 0) || iter == 10 {break}
		// Newton correction
		for j in 0 ..< n {
			l := ipvt[j]
			wa1[j] = diag[l] * (wa2[l] / dxnorm)
		}
		for j in 0 ..< n {
			wa1[j] /= sdiag[j]
			t = wa1[j]
			for i in j + 1 ..< n {wa1[i] -= r[j * ld + i] * t}
		}
		t = _ls_enorm(wa1[:n])
		parc := ((fp / delta) / t) / t
		if fp > 0 {parl = max(parl, p)}
		if fp < 0 {paru = min(paru, p)}
		p = max(parl, p + parc)
	}
	par^ = p
}
