package bayes

import w "../core"
import la "../linalg"
import opt "../optimize"
import "../util"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"
import "core:time"

// Variational inference: the posterior approximated by a normal
// distribution on the unconstrained scale, found by optimization instead of
// sampling. Much faster than MCMC, but approximate: check the Pareto k̂ of
// the result before trusting it.
//
// - Pathfinder (Zhang, Carpenter, Gelman and Vehtari 2022), as in Stan:
//   L-BFGS runs towards the mode; at each iterate the inverse Hessian
//   estimate of the last `history` steps (with a diagonal from Gilbert and
//   Lemaréchal's update) gives a normal approximation, whose evidence
//   lower bound (ELBO) is estimated from a few draws; the best iterate's
//   normal is kept. Several paths from random starts run in parallel, and
//   their pooled draws are importance-resampled with Pareto-smoothed
//   weights (PSIS).
// - ADVI, automatic differentiation variational inference (Kucukelbir,
//   Tran, Ranganath, Gelman and Blei 2017): the normal (mean-field: a
//   diagonal covariance; full-rank: any covariance, by its Cholesky
//   factor) that maximizes the ELBO E_q[log p(θ)] + H(q). By default the
//   expectation is an average over a fixed set of standard normal draws,
//   maximized by L-BFGS (deterministic ADVI, Giordano, Ingram and
//   Broderick 2024): reproducible, with a clear convergence test. The
//   stochastic option is Stan's algorithm: stochastic gradient ascent with
//   an adaptive step size, stopped when the relative change of the ELBO is
//   small.
//
// The log density is the same as for sample: x unconstrained, gradient
// optional (central differences otherwise), constants may be left out.
//
// The diagnostic is the k̂ of PSIS on log p(θ) - log q(θ) over the draws
// (Yao, Vehtari, Simpson and Gelman 2018): below 0.7 the approximation is
// close enough for importance sampling to correct it; above, means and
// especially variances of the approximation can be far off. Mean-field
// approximations understate the posterior variances when parameters are
// correlated.

Vi_Method :: enum {
	Pathfinder,
	Meanfield, // ADVI, diagonal covariance
	Fullrank, // ADVI, full covariance
}

// The zero value is Pathfinder with Stan's defaults: 4 paths, history 5,
// 25 ELBO draws per iterate, 1000 draws per path, 1000 resampled draws.
Vi_Options :: struct {
	method:           Vi_Method,
	draws:            int, // draws returned; 0 = 1000 (Pathfinder without resampling: paths x path_draws)
	init:             []f64, // the start (ADVI: the first mean); nil = Pathfinder uniform(-init_radius, init_radius) per path, ADVI zeros
	inits:            []f64, // Pathfinder: one start per path instead, paths x dim, row-major
	init_radius:      f64, // Pathfinder's random starts; 0 = 2
	has_gradient:     bool, // the log density fills grad; otherwise central differences
	iterations:       int, // the most L-BFGS iterations (Pathfinder, deterministic ADVI: 0 = 1000) or gradient steps (stochastic: 0 = 10000)
	serial:           bool, // Pathfinder paths one after another; ADVI draws on the calling thread
	// Pathfinder
	paths:            int, // 0 = 4
	history:          int, // L-BFGS pairs in the approximation; 0 = 5
	elbo_draws:       int, // per iterate; 0 = 25
	path_draws:       int, // per path from its best normal; 0 = 1000
	no_resample:      bool, // return every path's draws instead of resampling the pool
	// ADVI
	stochastic:       bool, // Stan's stochastic gradient ascent instead of fixed draws
	fixed_draws:      int, // deterministic: draws in the ELBO average; 0 = 30 (Meanfield), 200 (Fullrank)
	base_draws:       []f64, // deterministic: your own standard normal draws (fixed_draws x dim) instead
	tol_grad:         f64, // deterministic: converged when moving any parameter by the approximation's sd changes the ELBO by less (first order); 0 = 1e-3
	grad_samples:     int, // stochastic: draws per gradient; 0 = 1
	elbo_samples:     int, // stochastic: draws per ELBO check; 0 = 100
	eval_elbo:        int, // stochastic: iterations between ELBO checks; 0 = 100
	eta:              f64, // stochastic: the step size; 0 = adapted from 100, 10, 1, 0.1, 0.01
	adapt_iterations: int, // stochastic: iterations per trial step size; 0 = 50
	tol_rel_obj:      f64, // stochastic: the relative ELBO change that stops; 0 = 0.01
}

// The approximation and its draws. Free with vi_destroy.
Vi_Result :: struct {
	method:         Vi_Method,
	dim:            int,
	mean:           []f64, // of the normal (Pathfinder: of the path with the highest ELBO)
	cov:            []f64, // dim x dim, row-major
	elbo:           f64, // ADVI: mean of log p - log q over the draws; Pathfinder: the best path's estimate
	draws:          Sample_Result, // one chain; log_density = log p at each draw
	log_q:          []f64, // the approximation's log density at each draw (Pathfinder: of the path that drew it)
	k_hat:          f64, // PSIS k̂ of log p - log q (Pathfinder: over the pooled draws before resampling)
	converged:      bool, // ADVI: the scaled gradient (deterministic) or relative ELBO change (stochastic) test passed; Pathfinder: every path's L-BFGS stopped before its iteration limit
	iterations:     int, // L-BFGS iterations (summed over paths) or gradient steps
	evaluations:    int, // calls of the log density, with or without gradient
	eta:            f64, // stochastic ADVI: the step size used
	path_elbo:      []f64, // Pathfinder: per path, -Inf where the path failed
	path_iteration: []int, // Pathfinder: the L-BFGS iteration of each path's best normal
	allocator:      mem.Allocator,
}

vi_destroy :: proc(r: ^Vi_Result) {
	a := r.allocator
	delete(r.mean, a)
	delete(r.cov, a)
	delete(r.log_q, a)
	delete(r.path_elbo, a)
	delete(r.path_iteration, a)
	sample_result_destroy(&r.draws)
	r^ = {}
}

// The normal approximation of the distribution with log density f (up to a
// constant) over dim coordinates, and draws from it. ok = false for dim < 1,
// an init, inits or base_draws of the wrong length, a negative
// init_radius, a log density that is not finite at the start, or when no
// Pathfinder path succeeds / the ADVI optimization fails (stochastic: no
// step size raises the ELBO).
variational :: proc(
	f: Log_Density,
	data: rawptr,
	dim: int,
	options := Vi_Options{},
	allocator := context.allocator,
) -> (
	res: Vi_Result,
	ok: bool,
) {
	o := options
	if dim < 1 || f == nil {return {}, false}
	if o.init != nil && len(o.init) != dim {return {}, false}
	if !(o.init_radius >= 0) || math.is_inf(o.init_radius) {return {}, false}
	if o.init_radius == 0 {o.init_radius = 2}
	if o.draws <= 0 {o.draws = 1000}
	if o.paths <= 0 {o.paths = 4}
	if o.inits != nil {
		if len(o.inits) != o.paths * dim {return {}, false}
		for v in o.inits {if !_finite1(v) {return {}, false}}
	}
	if o.history <= 0 {o.history = 5}
	if o.elbo_draws <= 0 {o.elbo_draws = 25}
	if o.path_draws <= 0 {o.path_draws = 1000}
	if o.fixed_draws <= 0 {o.fixed_draws = 200 if o.method == .Fullrank else 30}
	if o.base_draws != nil {
		if len(o.base_draws) % dim != 0 || len(o.base_draws) == 0 {return {}, false}
		o.fixed_draws = len(o.base_draws) / dim
	}
	if !(o.tol_grad > 0) {o.tol_grad = 1e-3}
	if o.grad_samples <= 0 {o.grad_samples = 1}
	if o.elbo_samples <= 0 {o.elbo_samples = 100}
	if o.eval_elbo <= 0 {o.eval_elbo = 100}
	if o.adapt_iterations <= 0 {o.adapt_iterations = 50}
	if !(o.tol_rel_obj > 0) {o.tol_rel_obj = 0.01}
	if o.iterations <=
	   0 {o.iterations = 10000 if o.stochastic && o.method != .Pathfinder else 1000}
	t := _Target{f, data, dim, o.has_gradient}
	switch o.method {
	case .Pathfinder:
		return _pathfinder(&t, o, allocator)
	case .Meanfield, .Fullrank:
		return _advi(&t, o, allocator)
	}
	return {}, false
}

// ---------------------------------------------------------------------------
// The normal approximation from an L-BFGS history (Pathfinder's building
// block)

// The normal N(x + H g, H) at an L-BFGS iterate x with gradient g of the log
// density, where H is the inverse Hessian estimate of BFGS updates from
// diag(alpha) by the history pairs (s, y) — s a step, y the change of the
// gradient of the NEGATIVE log density (sᵀy > 0) — in the compact form of
// Byrd, Nocedal and Schnabel: H = A + W M Wᵀ with A = diag(alpha),
// W = [A Y, S] and M from the triangle R of SᵀY. With 2 J ≥ dim pairs H is
// formed and factored; otherwise the factor A^½ (I + Q (L̄ - I) Qᵀ) uses the
// QR factorization A^-½ W = Q R̄ and L̄ = chol(I + R̄ M R̄ᵀ), O(dim J²).
Lbfgs_Normal :: struct {
	dim, pairs: int,
	mean:       []f64,
	log_det:    f64, // log of the factor's determinant: ½ log |H|
	dense:      bool,
	alpha:      []f64,
	w:          []f64, // dim x 2J, row-major
	m:          []f64, // 2J x 2J
	chol:       []f64, // dense: the lower Cholesky factor of H; otherwise L̄ (2J x 2J)
	qr, qraux:  []f64, // otherwise: the Householder QR of A^-½ W (column-major)
	allocator:  mem.Allocator,
}

lbfgs_normal_destroy :: proc(a: ^Lbfgs_Normal) {
	al := a.allocator
	delete(a.mean, al)
	delete(a.alpha, al)
	delete(a.w, al)
	delete(a.m, al)
	delete(a.chol, al)
	delete(a.qr, al)
	delete(a.qraux, al)
	a^ = {}
}

// The approximation at x with log-density gradient grad, from J pairs
// s, y (pair i at [i*dim:(i+1)*dim], oldest first) and the diagonal alpha.
// ok = false when H is not positive definite or a slice has the wrong
// length.
lbfgs_normal :: proc(
	x, grad, s, y, alpha: []f64,
	allocator := context.allocator,
) -> (
	a: Lbfgs_Normal,
	ok: bool,
) {
	d := len(x)
	if d < 1 ||
	   len(grad) != d ||
	   len(alpha) != d ||
	   len(s) != len(y) ||
	   len(s) % d != 0 {return {}, false}
	for v in alpha {if !(v > 0) || math.is_inf(v) {return {}, false}}
	J := len(s) / d
	r := 2 * J
	a = Lbfgs_Normal {
		dim       = d,
		pairs     = J,
		mean      = make([]f64, d, allocator),
		alpha     = make([]f64, d, allocator),
		w         = make([]f64, d * r, allocator),
		m         = make([]f64, r * r, allocator),
		dense     = r >= d,
		allocator = allocator,
	}
	defer if !ok {lbfgs_normal_destroy(&a)}
	copy(a.alpha, alpha)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	if J > 0 {
		// R = triu(SᵀY), D its diagonal, YᵀAY; M = [[0, -R⁻¹], [-R⁻ᵀ, R⁻ᵀ(D + YᵀAY)R⁻¹]]
		R := make([]f64, J * J, context.temp_allocator)
		ri := make([]f64, J * J, context.temp_allocator)
		b := make([]f64, J * J, context.temp_allocator)
		for i in 0 ..< J {
			si := s[i * d:][:d]
			yi := y[i * d:][:d]
			for j in i ..< J {R[i * J + j] = la.dot_simd(si, y[j * d:][:d])}
			for j in 0 ..< J {
				yj := y[j * d:][:d]
				acc := 0.0
				for k in 0 ..< d {acc += yi[k] * alpha[k] * yj[k]}
				b[i * J + j] = acc
			}
		}
		for i in 0 ..< J {
			if !(R[i * J + i] > 0) {return a, false}
			b[i * J + i] += R[i * J + i]
		}
		// R⁻¹ by back substitution, column by column
		for c in 0 ..< J {
			for i := c; i >= 0; i -= 1 {
				v := 1.0 if i == c else 0.0
				for k in i + 1 ..= c {v -= R[i * J + k] * ri[k * J + c]}
				ri[i * J + c] = v / R[i * J + i]
			}
		}
		// B = R⁻ᵀ b R⁻¹
		tmp := make([]f64, J * J, context.temp_allocator)
		for i in 0 ..< J {
			for j in 0 ..< J {
				acc := 0.0
				for k in 0 ..< J {acc += b[i * J + k] * ri[k * J + j]}
				tmp[i * J + j] = acc
			}
		}
		for i in 0 ..< J {
			for j in 0 ..< J {
				acc := 0.0
				for k in 0 ..< J {acc += ri[k * J + i] * tmp[k * J + j]}
				a.m[(J + i) * r + J + j] = acc
			}
		}
		for i in 0 ..< J {
			for j in 0 ..< J {
				a.m[i * r + J + j] = -ri[i * J + j]
				a.m[(J + j) * r + i] = -ri[i * J + j]
			}
		}
		for k in 0 ..< d {
			for i in 0 ..< J {
				a.w[k * r + i] = alpha[k] * y[i * d + k]
				a.w[k * r + J + i] = s[i * d + k]
			}
		}
	}
	// the mean x + H g
	_lbfgs_h_times(&a, grad, a.mean)
	for k in 0 ..< d {a.mean[k] += x[k]}
	if a.dense {
		a.chol = make([]f64, d * d, allocator)
		lbfgs_normal_cov(a, a.chol)
		if !la.chol_factor(a.chol, d) {return a, false}
		for k in 0 ..< d {a.log_det += math.ln(a.chol[k * d + k])}
	} else {
		a.qr = make([]f64, d * r, allocator)
		a.qraux = make([]f64, r, allocator)
		for k in 0 ..< d {
			sa := math.sqrt(alpha[k])
			for p in 0 ..< r {a.qr[p * d + k] = a.w[k * r + p] / sa}
		}
		la.qr_factor(a.qr, d, r, a.qraux)
		// C = I + R̄ M R̄ᵀ
		rm := make([]f64, r * r, context.temp_allocator)
		for i in 0 ..< r {
			for j in 0 ..< r {
				acc := 0.0
				for k in i ..< r {acc += a.qr[k * d + i] * a.m[k * r + j]}
				rm[i * r + j] = acc
			}
		}
		a.chol = make([]f64, r * r, allocator)
		for i in 0 ..< r {
			for j in 0 ..< r {
				acc := 1.0 if i == j else 0.0
				for k in j ..< r {acc += rm[i * r + k] * a.qr[k * d + j]}
				a.chol[i * r + j] = acc
			}
		}
		if !la.chol_factor(a.chol, r) {return a, false}
		for k in 0 ..< r {a.log_det += math.ln(a.chol[k * r + k])}
		for k in 0 ..< d {a.log_det += 0.5 * math.ln(alpha[k])}
	}
	if math.is_nan(a.log_det) || math.is_inf(a.log_det) {return a, false}
	for v in a.mean {if math.is_nan(v) || math.is_inf(v) {return a, false}}
	return a, true
}

// out = H v
@(private = "file")
_lbfgs_h_times :: proc(a: ^Lbfgs_Normal, v, out: []f64) {
	d, r := a.dim, 2 * a.pairs
	for k in 0 ..< d {out[k] = a.alpha[k] * v[k]}
	if r == 0 {return}
	wv := make([]f64, r, context.temp_allocator)
	mw := make([]f64, r, context.temp_allocator)
	defer delete(wv, context.temp_allocator)
	defer delete(mw, context.temp_allocator)
	for k in 0 ..< d {for p in 0 ..< r {wv[p] += a.w[k * r + p] * v[k]}}
	for p in 0 ..< r {for q in 0 ..< r {mw[p] += a.m[p * r + q] * wv[q]}}
	for k in 0 ..< d {out[k] += la.dot_simd(a.w[k * r:][:r], mw)}
}

// The covariance H (dim x dim, row-major) into out
lbfgs_normal_cov :: proc(a: Lbfgs_Normal, out: []f64) {
	d, r := a.dim, 2 * a.pairs
	slice.fill(out[:d * d], 0)
	w.TEMP_GUARD()
	wm := make([]f64, d * r, context.temp_allocator)
	for k in 0 ..< d {
		for q in 0 ..< r {
			acc := 0.0
			for p in 0 ..< r {acc += a.w[k * r + p] * a.m[p * r + q]}
			wm[k * r + q] = acc
		}
	}
	for i in 0 ..< d {
		for j in 0 ..= i {
			v := la.dot_simd(wm[i * r:][:r], a.w[j * r:][:r]) if r > 0 else 0
			if i == j {v += a.alpha[i]}
			out[i * d + j] = v
			out[j * d + i] = v
		}
	}
}

// A draw out = mean + F u from standard normal u (len dim), with F Fᵀ = H;
// returns the log density of the approximation at out.
lbfgs_normal_draw :: proc(a: Lbfgs_Normal, u, out: []f64) -> (log_q: f64) {
	d := a.dim
	if a.dense {
		for i in 0 ..< d {out[i] = a.mean[i] + la.dot_simd(a.chol[i * d:][:i + 1], u[:i + 1])}
	} else {
		r := 2 * a.pairs
		w.TEMP_GUARD()
		v := make([]f64, d, context.temp_allocator)
		z := make([]f64, d, context.temp_allocator)
		copy(v, u)
		if r > 0 {
			la.qr_qty(a.qr, d, a.qraux, r, v)
			for i in 0 ..< r {
				// (L̄ - I) v
				acc := la.dot_simd(a.chol[i * r:][:i + 1], v[:i + 1]) - v[i]
				z[i] = acc
			}
			la.qr_qy(a.qr, d, a.qraux, r, z)
		}
		for i in 0 ..< d {out[i] = a.mean[i] + math.sqrt(a.alpha[i]) * (u[i] + z[i])}
	}
	return -a.log_det - 0.5 * (la.dot_simd(u, u) + f64(d) * math.ln(2 * math.PI))
}

// Gilbert and Lemaréchal's (1989) update of the diagonal inverse Hessian
// estimate alpha by a step s with gradient change y (of the negative log
// density), as Pathfinder: alpha_j ← yᵀs / (yᵀAy / alpha_j + y_j² -
// yᵀAy (s_j / alpha_j)² / sᵀA⁻¹s). Only when the pair passes the curvature
// test yᵀs > 0, yᵀy / yᵀs ≤ 1e12 (returns whether it did); alpha is kept
// if an updated entry would not be positive.
lbfgs_diagonal_update :: proc(alpha, s, y: []f64) -> bool {
	d := len(alpha)
	if len(s) != d || len(y) != d {return false}
	ys := la.dot_simd(y, s)
	yy := la.dot_simd(y, y)
	if !(ys > 0) || !(yy / ys <= 1e12) {return false}
	yay, sas := 0.0, 0.0
	for k in 0 ..< d {
		yay += alpha[k] * y[k] * y[k]
		sas += s[k] * s[k] / alpha[k]
	}
	w.TEMP_GUARD()
	nw := make([]f64, d, context.temp_allocator)
	for k in 0 ..< d {
		sk := s[k] / alpha[k]
		v := ys / (yay / alpha[k] + y[k] * y[k] - yay / sas * sk * sk)
		if !(v > 0) || math.is_inf(v) {return true}
		nw[k] = v
	}
	copy(alpha, nw)
	return true
}

// ---------------------------------------------------------------------------
// Pathfinder

@(private = "file")
_Path :: struct {
	t:             ^_Target,
	o:             ^Vi_Options,
	d:             int,
	// the curvature pairs (oldest first after _pf_pairs), ring of o.history
	s, y:          []f64,
	count, next:   int,
	alpha:         []f64,
	x_prev:        []f64,
	g_prev:        []f64,
	iter:          int,
	evals:         int,
	// the best iterate: its point, gradient, pairs and diagonal
	best_elbo:     f64,
	best_iter:     int,
	best_x:        []f64,
	best_g:        []f64,
	best_s:        []f64,
	best_y:        []f64,
	best_alpha:    []f64,
	best_pairs:    int,
	failed:        bool,
	// the path's draws
	draws, lp, lq: []f64,
	lbfgs_iter:    int,
	lbfgs_conv:    bool,
}

// the pairs in order oldest to newest into s, y (count x d)
@(private = "file")
_pf_pairs :: proc(p: ^_Path, s, y: []f64) {
	d, h := p.d, p.o.history
	start := (p.next - p.count + h) % h
	for i in 0 ..< p.count {
		j := (start + i) % h
		copy(s[i * d:][:d], p.s[j * d:][:d])
		copy(y[i * d:][:d], p.y[j * d:][:d])
	}
}

@(private = "file")
_pf_iterate :: proc(x, g: []f64, fval: f64, data: rawptr) {
	p := (^_Path)(data)
	d := p.d
	if p.iter == 0 {
		copy(p.x_prev, x)
		copy(p.g_prev, g)
		p.iter = 1
		return
	}
	w.TEMP_GUARD()
	h := p.o.history
	sn := p.s[p.next * d:][:d]
	yn := p.y[p.next * d:][:d]
	for k in 0 ..< d {
		sn[k] = x[k] - p.x_prev[k]
		yn[k] = g[k] - p.g_prev[k]
	}
	if lbfgs_diagonal_update(p.alpha, sn, yn) {
		p.next = (p.next + 1) % h
		p.count = min(p.count + 1, h)
	}
	copy(p.x_prev, x)
	copy(p.g_prev, g)
	defer p.iter += 1

	s := make([]f64, p.count * d, context.temp_allocator)
	y := make([]f64, p.count * d, context.temp_allocator)
	_pf_pairs(p, s, y)
	lg := make([]f64, d, context.temp_allocator)
	for k in 0 ..< d {lg[k] = -g[k]}
	a, ok := lbfgs_normal(x, lg, s, y, p.alpha, context.temp_allocator)
	if !ok {return}
	u := make([]f64, d, context.temp_allocator)
	th := make([]f64, d, context.temp_allocator)
	elbo := 0.0
	for _ in 0 ..< p.o.elbo_draws {
		for &v in u {v = rand.norm_float64()}
		lq := lbfgs_normal_draw(a, u, th)
		lp := _logp(p.t, th, nil)
		p.evals += 1
		if math.is_nan(lp) || math.is_inf(lp) {elbo = math.inf_f64(-1); break}
		elbo += lp - lq
	}
	elbo /= f64(p.o.elbo_draws)
	if !math.is_inf(elbo) && !math.is_nan(elbo) && elbo > p.best_elbo {
		p.best_elbo = elbo
		p.best_iter = p.iter
		copy(p.best_x, x)
		copy(p.best_g, lg)
		copy(p.best_s, s)
		copy(p.best_y, y)
		copy(p.best_alpha, p.alpha)
		p.best_pairs = p.count
	}
}

@(private = "file")
_pf_run :: proc(p: ^_Path, init: []f64, radius: f64) {
	d := p.d
	x := make([]f64, d, context.temp_allocator)
	g := make([]f64, d, context.temp_allocator)
	if _, ok := _initial(p.t, init, radius, 0, x, g, &p.evals); !ok {p.failed = true; return}
	neg :: proc(x, grad: []f64, data: rawptr) -> f64 {
		p := (^_Path)(data)
		p.evals += 1
		v := _logp(p.t, x, grad)
		for &e in grad {e = -e}
		return -v if !math.is_nan(v) else math.inf_f64(1)
	}
	lb := opt.lbfgs_minimize(
		neg,
		x,
		p,
		max_iter = p.o.iterations,
		gtol = 1e-8,
		m = p.o.history,
		allocator = context.temp_allocator,
		iterate = _pf_iterate,
	)
	p.lbfgs_iter = lb.n_iter
	p.lbfgs_conv = lb.n_iter < p.o.iterations
	if math.is_inf(p.best_elbo) {p.failed = true; return}
	// draws from the best normal
	J := p.best_pairs
	a, ok := lbfgs_normal(
		p.best_x,
		p.best_g,
		p.best_s[:J * d],
		p.best_y[:J * d],
		p.best_alpha,
		context.temp_allocator,
	)
	if !ok {p.failed = true; return}
	n := p.o.path_draws
	u := make([]f64, d, context.temp_allocator)
	for i in 0 ..< n {
		for &v in u {v = rand.norm_float64()}
		th := p.draws[i * d:][:d]
		p.lq[i] = lbfgs_normal_draw(a, u, th)
		lp := _logp(p.t, th, nil)
		p.evals += 1
		p.lp[i] = lp if !math.is_nan(lp) else math.inf_f64(-1)
	}
}

@(private = "file")
_pathfinder :: proc(
	t: ^_Target,
	o: Vi_Options,
	allocator: mem.Allocator,
) -> (
	res: Vi_Result,
	ok: bool,
) {
	o := o
	d, np, h, n := t.dim, o.paths, o.history, o.path_draws
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	paths := make([]_Path, np, context.temp_allocator)
	for &p in paths {
		p = _Path {
			t          = t,
			o          = &o,
			d          = d,
			s          = make([]f64, h * d, context.temp_allocator),
			y          = make([]f64, h * d, context.temp_allocator),
			alpha      = make([]f64, d, context.temp_allocator),
			x_prev     = make([]f64, d, context.temp_allocator),
			g_prev     = make([]f64, d, context.temp_allocator),
			best_elbo  = math.inf_f64(-1),
			best_x     = make([]f64, d, context.temp_allocator),
			best_g     = make([]f64, d, context.temp_allocator),
			best_s     = make([]f64, h * d, context.temp_allocator),
			best_y     = make([]f64, h * d, context.temp_allocator),
			best_alpha = make([]f64, d, context.temp_allocator),
			draws      = make([]f64, n * d, context.temp_allocator),
			lp         = make([]f64, n, context.temp_allocator),
			lq         = make([]f64, n, context.temp_allocator),
		}
		slice.fill(p.alpha, 1)
	}
	Job :: struct {
		paths:  []_Path,
		seeds:  []u64,
		init:   []f64,
		inits:  []f64,
		radius: f64,
	}
	job := Job{paths, make([]u64, np, context.temp_allocator), o.init, o.inits, o.init_radius}
	for &s in job.seeds {s = rand.uint64()}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		for c in begin ..< end {
			state := rand.create(jb.seeds[c])
			context.random_generator = rand.default_random_generator(&state)
			w.TEMP_GUARD()
			d := jb.paths[c].d
			_pf_run(
				&jb.paths[c],
				jb.inits[c * d:(c + 1) * d] if jb.inits != nil else jb.init,
				jb.radius,
			)
		}
	}
	util.parallel_for(np, &job, body, 1 if o.serial else np)

	res.method = .Pathfinder
	res.dim = d
	res.allocator = allocator
	res.path_elbo = make([]f64, np, allocator)
	res.path_iteration = make([]int, np, allocator)
	best := -1
	good := 0
	res.converged = true
	for &p, c in paths {
		res.evaluations += p.evals
		res.iterations += p.lbfgs_iter
		res.path_elbo[c] = math.inf_f64(-1) if p.failed else p.best_elbo
		res.path_iteration[c] = p.best_iter
		if p.failed {continue}
		res.converged &&= p.lbfgs_conv
		good += 1
		if best < 0 || p.best_elbo > paths[best].best_elbo {best = c}
	}
	if best < 0 {
		delete(res.path_elbo, allocator)
		delete(res.path_iteration, allocator)
		return {}, false
	}
	// the best path's normal
	bp := &paths[best]
	J := bp.best_pairs
	a, aok := lbfgs_normal(
		bp.best_x,
		bp.best_g,
		bp.best_s[:J * d],
		bp.best_y[:J * d],
		bp.best_alpha,
		context.temp_allocator,
	)
	assert(aok)
	res.mean = make([]f64, d, allocator)
	res.cov = make([]f64, d * d, allocator)
	copy(res.mean, a.mean)
	lbfgs_normal_cov(a, res.cov)
	res.elbo = bp.best_elbo

	// pool, Pareto-smooth and resample
	pool := good * n
	ratios := make([]f64, pool, context.temp_allocator)
	src := make([]int, pool, context.temp_allocator) // path * n + draw
	k := 0
	for &p, c in paths {
		if p.failed {continue}
		for i in 0 ..< n {
			ratios[k] = p.lp[i] - p.lq[i]
			src[k] = c * n + i
			k += 1
		}
	}
	ps, pok := psis(ratios, 1, context.temp_allocator)
	res.k_hat = ps.k_hat if pok else math.inf_f64(1)
	picks: []int
	if o.no_resample || !pok {
		picks = src
	} else {
		picks = make([]int, o.draws, context.temp_allocator)
		cum := make([]f64, pool, context.temp_allocator)
		acc := 0.0
		for v, i in ps.log_weights {acc += math.exp(v); cum[i] = acc}
		for &pk in picks {
			u := rand.float64() * acc
			i, _ := slice.binary_search_by(cum, u, proc(a, b: f64) -> slice.Ordering {
				return .Less if a < b else (.Greater if a > b else .Equal)
			})
			pk = src[min(i, pool - 1)]
		}
		slice.sort(picks)
	}
	S := len(picks)
	res.draws = Sample_Result {
		dim         = d,
		chains      = 1,
		draws       = S,
		samples     = make([]f64, S * d, allocator),
		log_density = make([]f64, S, allocator),
		sampler     = .Variational,
		allocator   = allocator,
	}
	res.log_q = make([]f64, S, allocator)
	for pk, i in picks {
		p := &paths[pk / n]
		j := pk % n
		copy(res.draws.samples[i * d:][:d], p.draws[j * d:][:d])
		res.draws.log_density[i] = p.lp[j]
		res.log_q[i] = p.lq[j]
	}
	return res, true
}

@(private = "file")
_vi_finite :: proc(x: []f64) -> bool {
	for v in x {if math.is_nan(v) || math.is_inf(v) {return false}}
	return true
}

// ---------------------------------------------------------------------------
// ADVI

// The variational parameters: the mean (dim), then mean-field log standard
// deviations (dim) or the full-rank Cholesky factor's lower triangle, row
// by row (dim (dim + 1) / 2).
@(private = "file")
_Advi :: struct {
	t:      ^_Target,
	d:      int,
	full:   bool,
	z:      []f64, // deterministic: the fixed draws, M x d
	m:      int,
	serial: bool,
	// per draw work space for the parallel evaluation
	th, g:  []f64, // M x d
	lp:     []f64, // M
	evals:  int,
}

@(private = "file")
_advi_np :: proc(d: int, full: bool) -> int {return d + (d * (d + 1) / 2 if full else d)}

// θ = μ + L z
@(private = "file")
_advi_transform :: proc(a: ^_Advi, p, z, th: []f64) {
	d := a.d
	if a.full {
		for i in 0 ..< d {
			row := p[d + i * (i + 1) / 2:][:i + 1]
			th[i] = p[i] + la.dot_simd(row, z[:i + 1])
		}
	} else {
		for i in 0 ..< d {th[i] = p[i] + math.exp(p[d + i]) * z[i]}
	}
}

// Σ log |scale|: the entropy less ½ d (1 + log 2π)
@(private = "file")
_advi_log_scale :: proc(a: ^_Advi, p: []f64) -> f64 {
	d := a.d
	s := 0.0
	if a.full {
		for i in 0 ..< d {s += math.ln(abs(p[d + i * (i + 1) / 2 + i]))} 	// -Inf for a zero diagonal
	} else {
		for i in 0 ..< d {s += p[d + i]}
	}
	return s
}

@(private = "file")
_advi_entropy :: proc(a: ^_Advi, p: []f64) -> f64 {
	return 0.5 * f64(a.d) * (1 + math.ln(2 * math.PI)) + _advi_log_scale(a, p)
}

// grad += ∇ with respect to the parameters of log p(μ + L z), given g = ∇ log p
@(private = "file")
_advi_accumulate :: proc(a: ^_Advi, z, g, grad: []f64) {
	d := a.d
	for i in 0 ..< d {grad[i] += g[i]}
	if a.full {
		for i in 0 ..< d {
			row := grad[d + i * (i + 1) / 2:][:i + 1]
			for j in 0 ..= i {row[j] += g[i] * z[j]}
		}
	} else {
		for i in 0 ..< d {grad[d + i] += g[i] * z[i]}
	}
}

// after averaging: the chain rule for exp(ω) and the entropy's gradient
@(private = "file")
_advi_finish_grad :: proc(a: ^_Advi, p, grad: []f64) {
	d := a.d
	if a.full {
		for i in 0 ..< d {
			k := d + i * (i + 1) / 2 + i
			grad[k] += 1 / p[k]
		}
	} else {
		for i in 0 ..< d {grad[d + i] = grad[d + i] * math.exp(p[d + i]) + 1}
	}
}

// log p at the m fixed draws (with gradients when grad), in parallel over
// the draws; the sums are then taken in draw order, so the result does not
// depend on the number of threads
@(private = "file")
_advi_eval :: proc(a: ^_Advi, p: []f64, with_grad: bool) {
	Job :: struct {
		a:    ^_Advi,
		p:    []f64,
		grad: bool,
	}
	job := Job{a, p, with_grad}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		a := jb.a
		d := a.d
		for i in begin ..< end {
			th := a.th[i * d:][:d]
			_advi_transform(a, jb.p, a.z[i * d:][:d], th)
			a.lp[i] = _logp(a.t, th, a.g[i * d:][:d] if jb.grad else nil)
		}
	}
	util.parallel_for(a.m, &job, body, 1 if a.serial else 0)
	a.evals += a.m
}

// deterministic ADVI: minus the average ELBO over the fixed draws
@(private = "file")
_advi_objective :: proc(p, grad: []f64, data: rawptr) -> f64 {
	a := (^_Advi)(data)
	d := a.d
	// full rank: the factor's diagonal stays positive. With fixed draws each
	// sign pattern of the diagonal is a different objective (a column's sign
	// flips its draws); over positive diagonals it has a single optimum when
	// log p is concave.
	if a.full {for i in 0 ..< d {if !(p[d + i * (i + 1) / 2 + i] > 0) {return math.inf_f64(1)}}}
	_advi_eval(a, p, true)
	slice.fill(grad, 0)
	sum := 0.0
	for i in 0 ..< a.m {
		lp := a.lp[i]
		if math.is_nan(lp) ||
		   math.is_inf(lp) ||
		   !_vi_finite(a.g[i * d:][:d]) {return math.inf_f64(1)}
		sum += lp
		_advi_accumulate(a, a.z[i * d:][:d], a.g[i * d:][:d], grad)
	}
	inv := 1 / f64(a.m)
	for &v in grad {v *= inv}
	_advi_finish_grad(a, p, grad)
	for &v in grad {v = -v}
	elbo := sum * inv + _advi_entropy(a, p)
	return -elbo if !math.is_nan(elbo) && !math.is_inf(elbo) else math.inf_f64(1)
}

// Stan's calc_ELBO: n draws with finite log density (others dropped and
// redrawn, failing once n have been dropped)
@(private = "file")
_advi_mc_elbo :: proc(a: ^_Advi, p: []f64, n: int) -> (elbo: f64, ok: bool) {
	d := a.d
	z := make([]f64, d, context.temp_allocator)
	th := make([]f64, d, context.temp_allocator)
	defer delete(z, context.temp_allocator)
	defer delete(th, context.temp_allocator)
	sum := 0.0
	dropped := 0
	for i := 0; i < n; {
		for &v in z {v = rand.norm_float64()}
		_advi_transform(a, p, z, th)
		lp := _logp(a.t, th, nil)
		a.evals += 1
		if math.is_nan(lp) || math.is_inf(lp) {
			dropped += 1
			if dropped >= n {return 0, false}
			continue
		}
		sum += lp
		i += 1
	}
	return sum / f64(n) + _advi_entropy(a, p), true
}

// Stan's calc_grad: n draws with finite gradients (up to 10 n dropped)
@(private = "file")
_advi_mc_grad :: proc(a: ^_Advi, p: []f64, n: int, grad: []f64) -> bool {
	d := a.d
	z := make([]f64, d, context.temp_allocator)
	th := make([]f64, d, context.temp_allocator)
	g := make([]f64, d, context.temp_allocator)
	defer delete(z, context.temp_allocator)
	defer delete(th, context.temp_allocator)
	defer delete(g, context.temp_allocator)
	slice.fill(grad, 0)
	dropped := 0
	for i := 0; i < n; {
		for &v in z {v = rand.norm_float64()}
		_advi_transform(a, p, z, th)
		lp := _logp(a.t, th, g)
		a.evals += 1
		if math.is_nan(lp) || math.is_inf(lp) || !_vi_finite(g) {
			dropped += 1
			if dropped >= 10 * n {return false}
			continue
		}
		_advi_accumulate(a, z, g, grad)
		i += 1
	}
	inv := 1 / f64(n)
	for &v in grad {v *= inv}
	_advi_finish_grad(a, p, grad)
	return true
}

// Stan's adaptive step: h = g² at the first iteration, then 0.9 h + 0.1 g²;
// p += eta / sqrt(iter) g / (1 + sqrt(h))
@(private = "file")
_advi_step :: proc(p, g, h: []f64, eta: f64, iter: int) {
	for v, k in g {
		h[k] = v * v if iter == 1 else 0.9 * h[k] + 0.1 * v * v
		p[k] += eta / math.sqrt(f64(iter)) * v / (1 + math.sqrt(h[k]))
	}
}

@(private = "file")
_advi_reset :: proc(a: ^_Advi, p: []f64, init: []f64) {
	d := a.d
	slice.fill(p, 0)
	if init != nil {copy(p[:d], init)}
	if a.full {for i in 0 ..< d {p[d + i * (i + 1) / 2 + i] = 1}}
}

// Stan's adapt_eta: try 100, 10, 1, 0.1, 0.01 for adapt_iterations steps
// each, keep going while the ELBO improves
@(private = "file")
_advi_adapt_eta :: proc(a: ^_Advi, p: []f64, o: Vi_Options) -> (eta: f64, ok: bool) {
	np := len(p)
	g := make([]f64, np, context.temp_allocator)
	h := make([]f64, np, context.temp_allocator)
	_advi_reset(a, p, o.init)
	elbo_init, iok := _advi_mc_elbo(a, p, o.elbo_samples)
	if !iok {return 0, false}
	seq := [5]f64{100, 10, 1, 0.1, 0.01}
	elbo_best := -math.F64_MAX
	eta_best := seq[0]
	for e, k in seq {
		_advi_reset(a, p, o.init)
		slice.fill(h, 0)
		for it in 1 ..= o.adapt_iterations {
			if !_advi_mc_grad(a, p, o.grad_samples, g) {slice.fill(g, 0)}
			_advi_step(p, g, h, e, it)
		}
		elbo, eok := _advi_mc_elbo(a, p, o.elbo_samples)
		if !eok || math.is_nan(elbo) {elbo = -math.F64_MAX}
		if elbo < elbo_best && elbo_best > elbo_init {return eta_best, true}
		if k < len(seq) - 1 {
			elbo_best = elbo
			eta_best = e
		} else {
			if elbo > elbo_init {return e, true}
			return 0, false
		}
	}
	return 0, false
}

@(private = "file")
_advi :: proc(t: ^_Target, o: Vi_Options, allocator: mem.Allocator) -> (res: Vi_Result, ok: bool) {
	d := t.dim
	full := o.method == .Fullrank
	np := _advi_np(d, full)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	a := _Advi {
		t      = t,
		d      = d,
		full   = full,
		serial = o.serial,
	}
	p := make([]f64, np, context.temp_allocator)
	res.method = o.method
	res.dim = d
	res.allocator = allocator
	if !o.stochastic {
		a.m = o.fixed_draws
		a.z = make([]f64, a.m * d, context.temp_allocator)
		if o.base_draws !=
		   nil {copy(a.z, o.base_draws)} else {for &v in a.z {v = rand.norm_float64()}}
		a.th = make([]f64, a.m * d, context.temp_allocator)
		a.g = make([]f64, a.m * d, context.temp_allocator)
		a.lp = make([]f64, a.m, context.temp_allocator)
		_advi_reset(&a, p, o.init)
		grad := make([]f64, np, context.temp_allocator)
		// threads only pay off for log densities that take a while
		a.serial = true
		t0 := time.tick_now()
		if math.is_inf(_advi_objective(p, grad, &a)) {return {}, false}
		per_draw := time.duration_seconds(time.tick_since(t0)) / f64(a.m)
		a.serial = o.serial || per_draw < 20e-6
		lb := opt.lbfgs_minimize(
			_advi_objective,
			p,
			&a,
			max_iter = o.iterations,
			gtol = 1e-9,
			allocator = context.temp_allocator,
		)
		if math.is_inf(lb.f) || math.is_nan(lb.f) {return {}, false}
		res.iterations = lb.n_iter
		// the gradient in units of the approximation's standard deviations:
		// μ_i and the factor's row i by sd_i, log sds as they are
		_advi_objective(p, grad, &a)
		mx := 0.0
		for i in 0 ..< d {
			sd := 0.0
			if full {
				row := p[d + i * (i + 1) / 2:][:i + 1]
				sd = math.sqrt(la.dot_simd(row, row))
				for v in grad[d + i * (i + 1) / 2:][:i + 1] {mx = max(mx, abs(v) * sd)}
			} else {
				sd = math.exp(p[d + i])
				mx = max(mx, abs(grad[d + i]))
			}
			mx = max(mx, abs(grad[i]) * sd)
		}
		res.converged = mx <= o.tol_grad
	} else {
		eta := o.eta
		if !(eta > 0) {
			e, eok := _advi_adapt_eta(&a, p, o)
			if !eok {return {}, false}
			eta = e
		}
		res.eta = eta
		_advi_reset(&a, p, o.init)
		g := make([]f64, np, context.temp_allocator)
		h := make([]f64, np, context.temp_allocator)
		cb := make(
			[]f64,
			max(int(0.1 * f64(o.iterations) / f64(o.eval_elbo)), 2),
			context.temp_allocator,
		)
		cb_n, cb_next := 0, 0
		elbo, elbo_prev := 0.0, 0.0
		for it in 1 ..= o.iterations {
			if !_advi_mc_grad(&a, p, o.grad_samples, g) {return {}, false}
			_advi_step(p, g, h, eta, it)
			res.iterations = it
			if it % o.eval_elbo == 0 {
				elbo_prev = elbo
				e, eok := _advi_mc_elbo(&a, p, o.elbo_samples)
				if !eok {return {}, false}
				elbo = e
				cb[cb_next] = abs((elbo_prev - elbo) / elbo)
				cb_next = (cb_next + 1) % len(cb)
				cb_n = min(cb_n + 1, len(cb))
				mean := 0.0
				for v in cb[:cb_n] {mean += v}
				mean /= f64(cb_n)
				tmp := make([]f64, cb_n, context.temp_allocator)
				copy(tmp, cb[:cb_n])
				slice.sort(tmp)
				median := tmp[cb_n / 2]
				delete(tmp, context.temp_allocator)
				if mean < o.tol_rel_obj || median < o.tol_rel_obj {
					res.converged = true
					break
				}
			}
		}
	}
	// the normal and its draws
	res.mean = make([]f64, d, allocator)
	res.cov = make([]f64, d * d, allocator)
	copy(res.mean, p[:d])
	for i in 0 ..< d {
		for j in 0 ..= i {
			v := 0.0
			if full {
				ri := p[d + i * (i + 1) / 2:][:i + 1]
				rj := p[d + j * (j + 1) / 2:][:j + 1]
				v = la.dot_simd(ri[:j + 1], rj[:j + 1])
			} else if i == j {
				v = math.exp(2 * p[d + i])
			}
			res.cov[i * d + j] = v
			res.cov[j * d + i] = v
		}
	}
	S := o.draws
	res.draws = Sample_Result {
		dim         = d,
		chains      = 1,
		draws       = S,
		samples     = make([]f64, S * d, allocator),
		log_density = make([]f64, S, allocator),
		sampler     = .Variational,
		allocator   = allocator,
	}
	res.log_q = make([]f64, S, allocator)
	ls := _advi_log_scale(&a, p)
	z := make([]f64, d, context.temp_allocator)
	ratios := make([]f64, S, context.temp_allocator)
	all_finite := true
	sum := 0.0
	for i in 0 ..< S {
		for &v in z {v = rand.norm_float64()}
		th := res.draws.samples[i * d:][:d]
		_advi_transform(&a, p, z, th)
		res.log_q[i] = -ls - 0.5 * (la.dot_simd(z, z) + f64(d) * math.ln(2 * math.PI))
		lp := _logp(t, th, nil)
		a.evals += 1
		if math.is_nan(lp) || math.is_inf(lp) {lp = math.inf_f64(-1); all_finite = false}
		res.draws.log_density[i] = lp
		ratios[i] = lp - res.log_q[i]
		sum += ratios[i]
	}
	res.elbo = sum / f64(S) if all_finite else math.inf_f64(-1)
	ps, pok := psis(ratios, 1, context.temp_allocator)
	res.k_hat = ps.k_hat if pok else math.inf_f64(1)
	res.evaluations = a.evals
	return res, true
}
