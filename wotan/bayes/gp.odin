package bayes

import w "../core"
import la "../linalg"
import opt "../optimize"
import st "../stats"
import "../util"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Gaussian processes. A GP puts a prior on a whole function f: any finite
// set of values f(x_1), ..., f(x_n) is multivariate normal with covariance
// k(x_i, x_j), the kernel. Regression observes y = f(x) + Hβ + ε with
// normal noise, so the hyperparameters' likelihood (the marginal likelihood)
// and the predictions are exact matrix computations (Rasmussen and Williams
// 2006, chapters 2 and 5). The mean Hβ has basis functions with a flat prior
// on β (section 2.7), so the likelihood is the REML likelihood. Binary
// classification uses the Laplace approximation (chapter 3).
//
// Hyperparameters are handled on the log scale, in this order: the noise
// sd (regression only), then per kernel term its sd, its length scales (one,
// or one per input dimension with ard), α (rational quadratic) and the decay
// length (decay). gp_param_names lists them.

// The base kernels of a term; r is the scaled distance |x - x'| / ℓ (per
// dimension with ard), d the plain distance
Gp_Kernel :: enum {
	Squared_Exponential, // exp(-r²/2)
	Matern12, // exp(-r)
	Matern32, // (1 + √3 r) exp(-√3 r)
	Matern52, // (1 + √5 r + 5r²/3) exp(-√5 r)
	Rational_Quadratic, // (1 + r²/(2α))^-α
	Periodic, // exp(-2 sin²(π d / period) / ℓ²), period fixed
	Linear, // x·x' (no length scale)
}

// One term of a kernel: sd² times the base kernel, times exp(-d²/(2ℓ_d²))
// with decay. dims selects the input columns it sees (nil = all).
Gp_Term :: struct {
	kernel: Gp_Kernel,
	ard:    bool, // one length scale per dimension (not Periodic, Linear)
	decay:  bool, // times a squared exponential with its own length ℓ_d
	period: f64, // Periodic: the period (fixed, > 0)
	dims:   []int,
}

// The mean function
Gp_Mean :: enum {
	Zero,
	Constant, // β₀
	Linear, // β₀ + βᵀx
	Basis, // the user's n x m basis (Gp_Options.basis)
}

Gp_Options :: struct {
	mean:              Gp_Mean,
	basis:             []f64, // .Basis: n x m, row-major
	m:                 int,
	priors:            []Scale_Prior, // per hyperparameter (natural scale), nil or scale 0 = default
	sample:            Sample_Options, // gp: NUTS (has_gradient is set)
	prob:              f64, // the summaries' interval; 0 = 0.95
	approx:            Gp_Approx, // regression: exact or through inducing points (gp_sparse.odin)
	inducing:          []f64, // VFE, FITC: the M x d inducing inputs (nil = chosen by k-means)
	n_inducing:        int, // VFE, FITC without inducing: M (0 = min(n, 100))
	jitter:            f64, // VFE, FITC: added to the diagonal of K_uu (0 = 1e-8 var(y))
	optimize_inducing: bool, // VFE, FITC: gp_fit_ml (and gp's start) moves the inducing inputs too
}

// A GP model: data, kernel, mean basis, priors. Built by gp_model; free
// with gp_model_destroy.
Gp_Model :: struct {
	x:              []f64, // n x d
	y:              []f64,
	n, d:           int,
	terms:          []Gp_Term,
	mean:           Gp_Mean,
	h:              []f64, // n x m basis
	m:              int,
	dim:            int, // hyperparameters
	classification: bool,
	priors:         []Scale_Prior,
	approx:         Gp_Approx,
	inducing:       []f64, // VFE, FITC: M x d inducing inputs
	n_inducing:     int, // M
	jitter:         f64, // added to the diagonal of K_uu
	opt_inducing:   bool, // gp_fit_ml moves the inducing inputs
	_first:         []int, // per term: its first hyperparameter
	_dims:          []int, // all terms' dims, concatenated
	_dim_off:       []int, // per term: offset and count into _dims
	allocator:      mem.Allocator,
}

gp_model_destroy :: proc(m: ^Gp_Model) {
	a := m.allocator
	delete(m.x, a)
	delete(m.y, a)
	delete(m.terms, a)
	delete(m.h, a)
	delete(m.priors, a)
	delete(m.inducing, a)
	delete(m._first, a)
	delete(m._dims, a)
	delete(m._dim_off, a)
	m^ = {}
}

// the number of hyperparameters of a term with nd input dimensions
@(private = "file")
_gp_term_size :: proc(t: Gp_Term, nd: int) -> int {
	k := 1 // sd
	switch t.kernel {
	case .Linear:
	case .Periodic:
		k += 1
	case .Squared_Exponential, .Matern12, .Matern32, .Matern52:
		k += nd if t.ard else 1
	case .Rational_Quadratic:
		k += (nd if t.ard else 1) + 1
	}
	if t.decay {k += 1}
	return k
}

// The model of y at inputs x (n x d, row-major; copied). For classification
// y holds 0 and 1, there is no noise parameter and the mean is zero. ok =
// false for invalid input: no data, x not n x d or not finite, y not finite
// (or not 0/1), no terms, a term's dims out of range, ard with Periodic or
// Linear, a Periodic term without a period, a basis that is not n x m, a
// prior that is invalid (Jeffreys) or a wrong number of priors; with
// approx VFE or FITC also for classification, inducing inputs that are not
// M x d or not finite, n_inducing < 0 or a negative jitter.
gp_model :: proc(
	x: []f64,
	y: []f64,
	d: int,
	terms: []Gp_Term,
	options := Gp_Options{},
	classification := false,
	allocator := context.allocator,
) -> (
	m: Gp_Model,
	ok: bool,
) {
	n := len(y)
	if n < 1 || d < 1 || len(x) != n * d || len(terms) == 0 {return}
	for v in x {if !_finite1(v) {return}}
	for v in y {
		if !_finite1(v) {return}
		if classification && v != 0 && v != 1 {return}
	}
	mean := options.mean
	if classification {mean = .Zero}
	mb := 0
	switch mean {
	case .Zero:
	case .Constant:
		mb = 1
	case .Linear:
		mb = 1 + d
	case .Basis:
		mb = options.m
		if mb < 1 || len(options.basis) != n * mb {return}
		for v in options.basis {if !_finite1(v) {return}}
	}
	if mb >= n {return}
	if options.approx != .Exact {
		if classification || options.n_inducing < 0 {return}
		if !(options.jitter >= 0) || !_finite1(options.jitter) {return}
		if options.inducing != nil {
			if len(options.inducing) % d != 0 {return}
			for v in options.inducing {if !_finite1(v) {return}}
		}
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	first := make([]int, len(terms), context.temp_allocator)
	off := make([]int, 2 * len(terms), context.temp_allocator)
	dims := make([dynamic]int, 0, d * len(terms), context.temp_allocator)
	dim := 0 if classification else 1
	for t, i in terms {
		if (t.ard && (t.kernel == .Periodic || t.kernel == .Linear)) {return}
		if t.kernel == .Periodic && !(t.period > 0 && _finite1(t.period)) {return}
		off[2 * i] = len(dims)
		if t.dims == nil {
			for k in 0 ..< d {append(&dims, k)}
		} else {
			if len(t.dims) == 0 {return}
			for k in t.dims {
				if k < 0 || k >= d {return}
				append(&dims, k)
			}
		}
		off[2 * i + 1] = len(dims) - off[2 * i]
		first[i] = dim
		dim += _gp_term_size(t, off[2 * i + 1])
	}
	if options.priors != nil && len(options.priors) != dim {return}

	// default priors: sds exponential with mean sd(y) (1 for classification),
	// length scales inverse gamma(2, range / 10) (mean range / 10), α gamma(2, 1)
	sy := 1.0
	if !classification {
		mu, ss := 0.0, 0.0
		for v in y {mu += v}
		mu /= f64(n)
		for v in y {ss += (v - mu) * (v - mu)}
		sy = math.sqrt(ss / f64(max(n - 1, 1)))
		if !(sy > 0) {sy = 1}
	}
	rng := make([]f64, d, context.temp_allocator)
	for k in 0 ..< d {
		lo, hi := x[k], x[k]
		for i in 0 ..< n {lo, hi = min(lo, x[i * d + k]), max(hi, x[i * d + k])}
		rng[k] = hi - lo if hi > lo else 1
	}
	priors := make([]Scale_Prior, dim, allocator)
	dflt := make([]Scale_Prior, dim, context.temp_allocator)
	if !classification {dflt[0] = {
			kind  = .Exponential,
			scale = sy,
		}}
	for t, i in terms {
		j := first[i]
		dflt[j] = {
			kind  = .Exponential,
			scale = sy,
		}
		j += 1
		td := dims[off[2 * i]:][:off[2 * i + 1]]
		dist := 0.0
		for k in td {dist += rng[k] * rng[k]}
		dist = math.sqrt(dist)
		switch t.kernel {
		case .Linear:
		case .Periodic:
			dflt[j] = {
				kind  = .Inverse_Gamma,
				df    = 2,
				scale = 0.1,
			}
			j += 1
		case .Squared_Exponential, .Matern12, .Matern32, .Matern52, .Rational_Quadratic:
			if t.ard {
				for k in td {
					dflt[j] = {
						kind  = .Inverse_Gamma,
						df    = 2,
						scale = rng[k] / 10,
					}
					j += 1
				}
			} else {
				dflt[j] = {
					kind  = .Inverse_Gamma,
					df    = 2,
					scale = dist / 10,
				}
				j += 1
			}
			if t.kernel == .Rational_Quadratic {
				dflt[j] = {
					kind  = .Gamma,
					df    = 2,
					scale = 1,
				}
				j += 1
			}
		}
		if t.decay {dflt[j] = {
				kind  = .Inverse_Gamma,
				df    = 2,
				scale = dist / 10,
			}}
	}
	for i in 0 ..< dim {
		s := options.priors[i] if options.priors != nil else Scale_Prior{}
		if s.kind == .Jeffreys {delete(priors, allocator); return}
		if s.scale == 0 && s.kind != .Improper_Uniform {
			s = dflt[i]
		} else if !_scale_prior_ok(s, false) {delete(priors, allocator); return}
		priors[i] = s
	}

	m = Gp_Model {
		n              = n,
		d              = d,
		mean           = mean,
		m              = mb,
		dim            = dim,
		classification = classification,
		priors         = priors,
		allocator      = allocator,
	}
	m.x = make([]f64, n * d, allocator)
	copy(m.x, x)
	m.y = make([]f64, n, allocator)
	copy(m.y, y)
	m.terms = make([]Gp_Term, len(terms), allocator)
	copy(m.terms, terms)
	for &t in m.terms {t.dims = nil}
	m._first = make([]int, len(terms), allocator)
	copy(m._first, first)
	m._dims = make([]int, len(dims), allocator)
	copy(m._dims, dims[:])
	m._dim_off = make([]int, len(off), allocator)
	copy(m._dim_off, off)
	m.h = make([]f64, n * mb, allocator)
	_gp_basis(&m, x, n, options.basis, m.h)
	if options.approx != .Exact {
		m.approx = options.approx
		m.opt_inducing = options.optimize_inducing
		m.jitter = options.jitter if options.jitter > 0 else 1e-8 * sy * sy
		if options.inducing != nil {
			m.n_inducing = len(options.inducing) / d
			m.inducing = make([]f64, len(options.inducing), allocator)
			copy(m.inducing, options.inducing)
		} else {
			M := options.n_inducing if options.n_inducing > 0 else min(n, 100)
			m.inducing = _gp_kmeans(m.x, n, d, M, allocator)
			m.n_inducing = len(m.inducing) / d
		}
	}
	return m, true
}

// the mean basis at n inputs x (n x d) into out (n x m); basis: the user's
@(private)
_gp_basis :: proc(m: ^Gp_Model, x: []f64, n: int, basis: []f64, out: []f64) {
	mb, d := m.m, m.d
	switch m.mean {
	case .Zero:
	case .Constant:
		for i in 0 ..< n {out[i] = 1}
	case .Linear:
		for i in 0 ..< n {
			out[i * mb] = 1
			for k in 0 ..< d {out[i * mb + 1 + k] = x[i * d + k]}
		}
	case .Basis:
		copy(out, basis[:n * mb])
	}
}

// The names of the hyperparameters, in order ("noise", "1.sd", "1.length",
// "1.length.2", "1.alpha", "1.decay", ...; terms counted from 1); temp
gp_param_names :: proc(m: ^Gp_Model) -> []string {
	out := make([]string, m.dim, context.temp_allocator)
	j := 0
	if !m.classification {out[0] = "noise"; j = 1}
	for t, i in m.terms {
		out[j] = fmt.tprintf("%d.sd", i + 1)
		j += 1
		nd := m._dim_off[2 * i + 1]
		switch t.kernel {
		case .Linear:
		case .Periodic:
			out[j] = fmt.tprintf("%d.length", i + 1)
			j += 1
		case .Squared_Exponential, .Matern12, .Matern32, .Matern52, .Rational_Quadratic:
			if t.ard {
				for k in 0 ..< nd {
					out[j] = fmt.tprintf("%d.length.%d", i + 1, m._dims[m._dim_off[2 * i] + k] + 1)
					j += 1
				}
			} else {
				out[j] = fmt.tprintf("%d.length", i + 1)
				j += 1
			}
			if t.kernel == .Rational_Quadratic {
				out[j] = fmt.tprintf("%d.alpha", i + 1)
				j += 1
			}
		}
		if t.decay {
			out[j] = fmt.tprintf("%d.decay", i + 1)
			j += 1
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// kernels

// k(a, b) for inputs a, b (d values each) at the hyperparameters ev = exp(θ), and
// its derivatives by every hyperparameter into dk (dim values) when dk is
// not nil, and by the inputs a into da (d values, added to) when da is not
// nil. The noise is not included.
@(private)
_gp_k :: proc(m: ^Gp_Model, ev: []f64, a, b: []f64, dk: []f64, da: []f64 = nil) -> f64 {
	total := 0.0
	if dk != nil {for &v in dk {v = 0}}
	for t, ti in m.terms {
		j := m._first[ti]
		td := m._dims[m._dim_off[2 * ti]:][:m._dim_off[2 * ti + 1]]
		s2 := ev[j] * ev[j]
		lj := j + 1 // the first length scale
		// plain and scaled squared distances
		d2, r2 := 0.0, 0.0
		for k, q in td {
			e := a[k] - b[k]
			d2 += e * e
			if t.ard {
				l := ev[lj + q]
				r2 += e * e / (l * l)
			}
		}
		if !t.ard && t.kernel != .Linear && t.kernel != .Periodic {
			l := ev[lj]
			r2 = d2 / (l * l)
		}
		g := 0.0
		// dg / d log ℓ_k = coef * s_k with s_k the dimension's share of r²;
		// dg_own: dg / d of a parameter of its own (α, the period's length) at own_at
		coef, dg_own := 0.0, 0.0
		own_at := -1
		switch t.kernel {
		case .Squared_Exponential:
			g = math.exp(-0.5 * r2)
			coef = g
		case .Matern12:
			r := math.sqrt(r2)
			g = math.exp(-r)
			coef = g / r if r > 0 else 0
		case .Matern32:
			r := math.sqrt(3 * r2)
			e := math.exp(-r)
			g = (1 + r) * e
			coef = 3 * e
		case .Matern52:
			r := math.sqrt(5 * r2)
			e := math.exp(-r)
			g = (1 + r + r * r / 3) * e
			coef = 5.0 / 3 * (1 + r) * e
		case .Rational_Quadratic:
			alpha := ev[lj + (len(td) if t.ard else 1)]
			u := r2 / (2 * alpha)
			lu := math.log1p(u)
			g = math.exp(-alpha * lu)
			coef = math.exp(-(alpha + 1) * lu)
			own_at = lj + (len(td) if t.ard else 1)
			dg_own = alpha * g * (-lu + u / (1 + u))
		case .Periodic:
			l := ev[lj]
			sn := math.sin(math.PI * math.sqrt(d2) / t.period)
			q := 2 * sn * sn / (l * l)
			g = math.exp(-q)
			own_at = lj
			dg_own = g * 2 * q
		case .Linear:
			for k in td {g += a[k] * b[k]}
		}
		hd := 1.0
		if t.decay {
			jd := j + _gp_term_size(t, len(td)) - 1
			ld := ev[jd]
			hd = math.exp(-0.5 * d2 / (ld * ld))
			if dk != nil {dk[jd] += s2 * g * hd * d2 / (ld * ld)}
		}
		kv := s2 * g * hd
		total += kv
		if da != nil {
			// ∂k/∂a_k = s2 (∂g/∂a_k hd + g ∂hd/∂a_k), with ∂g/∂r² = -coef/2
			// for the kernels of r
			ld2 := 0.0
			if t.decay {
				ld := ev[j + _gp_term_size(t, len(td)) - 1]
				ld2 = ld * ld
			}
			pg := 0.0 // Periodic: ∂g/∂d / d
			if t.kernel == .Periodic && d2 > 0 {
				l := ev[lj]
				dd := math.sqrt(d2)
				pg =
					-g *
					2 *
					math.PI /
					(t.period * l * l) *
					math.sin(2 * math.PI * dd / t.period) /
					dd
			}
			for k, q in td {
				e := a[k] - b[k]
				dg := 0.0
				switch t.kernel {
				case .Squared_Exponential, .Matern12, .Matern32, .Matern52, .Rational_Quadratic:
					l := ev[lj]
					if t.ard {l = ev[lj + q]}
					dg = -coef * e / (l * l)
				case .Periodic:
					dg = pg * e
				case .Linear:
					dg = b[k]
				}
				v := dg * hd
				if t.decay {v -= g * hd * e / ld2}
				da[k] += s2 * v
			}
		}
		if dk != nil {
			dk[j] += 2 * kv
			if own_at >= 0 {dk[own_at] += s2 * hd * dg_own}
			#partial switch t.kernel {
			case .Squared_Exponential, .Matern12, .Matern32, .Matern52, .Rational_Quadratic:
				if t.ard {
					for k, q in td {
						l := ev[lj + q]
						e := a[k] - b[k]
						dk[lj + q] += s2 * hd * coef * e * e / (l * l)
					}
				} else {
					dk[lj] += s2 * hd * coef * r2
				}
			case .Periodic, .Linear:
			}
		}
	}
	return total
}

// the hyperparameters exp(θ) (temp)
@(private)
_gp_ev :: proc(th: []f64) -> []f64 {
	ev := make([]f64, len(th), context.temp_allocator)
	for v, i in th {ev[i] = math.exp(v)}
	return ev
}

// ---------------------------------------------------------------------------
// regression: the marginal likelihood

// the factor of K and the pieces of the likelihood at th
@(private = "file")
_Gp_Fit_State :: struct {
	L:      []f64, // n x n Cholesky factor of K + σ²I
	alpha:  []f64, // P y = K⁻¹ (y - H β̂)
	beta:   []f64, // β̂ (m)
	la:     []f64, // m x m Cholesky factor of Hᵀ K⁻¹ H
	kih:    []f64, // K⁻¹ H, n x m
	loglik: f64,
	ok:     bool,
}

@(private = "file")
_gp_state :: proc(m: ^Gp_Model, th: []f64) -> (s: _Gp_Fit_State) {
	ev := _gp_ev(th)
	n, d, mb := m.n, m.d, m.m
	ta := context.temp_allocator
	s.L = make([]f64, n * n, ta)
	noise := math.exp(2 * th[0])
	// K + σ²I, lower triangle, rows in parallel (each value by one task)
	Fill :: struct {
		m:  ^Gp_Model,
		ev: []f64,
		L:  []f64,
	}
	fill := Fill{m, ev, s.L}
	fill_rows :: proc(data: rawptr, begin, end: int) {
		f := (^Fill)(data)
		n, d := f.m.n, f.m.d
		for t in begin ..< end {
			i := _gp_zig(t, n)
			for j in 0 ..= i {f.L[i * n + j] = _gp_k(f.m, f.ev, f.m.x[i * d:][:d], f.m.x[j * d:][:d], nil)}
		}
	}
	util.parallel_for(n, &fill, fill_rows)
	for i in 0 ..< n {s.L[i * n + i] += noise}
	if !la.chol_factor(s.L, n) {s.loglik = math.NEG_INF_F64; return}
	half_log_det := 0.0
	for i in 0 ..< n {half_log_det += math.ln(s.L[i * n + i])}
	s.alpha = make([]f64, n, ta)
	copy(s.alpha, m.y)
	la.chol_solve(s.L, n, s.alpha)
	nm := n - mb
	if mb > 0 {
		s.kih = make([]f64, n * mb, ta)
		col := make([]f64, n, ta)
		for c in 0 ..< mb {
			for i in 0 ..< n {col[i] = m.h[i * mb + c]}
			la.chol_solve(s.L, n, col)
			for i in 0 ..< n {s.kih[i * mb + c] = col[i]}
		}
		s.la = make([]f64, mb * mb, ta)
		s.beta = make([]f64, mb, ta)
		for a in 0 ..< mb {
			for b in 0 ..= a {
				acc := 0.0
				for i in 0 ..< n {acc += m.h[i * mb + a] * s.kih[i * mb + b]}
				s.la[a * mb + b] = acc
			}
			acc := 0.0
			for i in 0 ..< n {acc += s.kih[i * mb + a] * m.y[i]}
			s.beta[a] = acc
		}
		if !la.chol_factor(s.la, mb) {s.loglik = math.NEG_INF_F64; return}
		la.chol_solve(s.la, mb, s.beta)
		for c in 0 ..< mb {half_log_det += math.ln(s.la[c * mb + c])}
		// P y = K⁻¹ y - K⁻¹ H β̂
		for i in 0 ..< n {for c in 0 ..< mb {s.alpha[i] -= s.kih[i * mb + c] * s.beta[c]}}
	}
	ypy := 0.0
	for i in 0 ..< n {ypy += m.y[i] * s.alpha[i]}
	s.loglik = -0.5 * ypy - half_log_det - 0.5 * f64(nm) * math.ln(2 * math.PI)
	s.ok = true
	return
}

// the gradient of the log likelihood by the log hyperparameters:
// ½ αᵀ ∂K α - ½ tr(P ∂K), P = K⁻¹ - K⁻¹H A⁻¹ HᵀK⁻¹
@(private = "file")
_gp_gradient :: proc(m: ^Gp_Model, th: []f64, s: ^_Gp_Fit_State, grad: []f64) {
	ev := _gp_ev(th)
	n, d, mb := m.n, m.d, m.m
	ta := context.temp_allocator
	P := make([]f64, n * n, ta)
	la.chol_inverse(s.L, n, P)
	if mb > 0 {
		// subtract K⁻¹H A⁻¹ (K⁻¹H)ᵀ: W = K⁻¹H L_A⁻ᵀ, P -= W Wᵀ
		wv := make([]f64, n * mb, ta)
		row := make([]f64, mb, ta)
		for i in 0 ..< n {
			copy(row, s.kih[i * mb:][:mb])
			la.lower_solve(s.la, mb, row)
			copy(wv[i * mb:][:mb], row)
		}
		for i in 0 ..< n {
			for j in 0 ..= i {
				acc := 0.0
				for c in 0 ..< mb {acc += wv[i * mb + c] * wv[j * mb + c]}
				P[i * n + j] -= acc
				if j != i {P[j * n + i] -= acc}
			}
		}
	}
	for &g in grad {g = 0}
	if n >= GP_PARALLEL_MIN {
		_gp_gradient_chunks(m, ev, th, s, P, grad)
		return
	}
	dk := make([]f64, m.dim, ta)
	for i in 0 ..< n {
		for j in 0 ..= i {
			_gp_k(m, ev, m.x[i * d:][:d], m.x[j * d:][:d], dk)
			c := (s.alpha[i] * s.alpha[j] - P[i * n + j]) * (1 if i == j else 2)
			for q in 1 ..< m.dim {grad[q] += 0.5 * c * dk[q]}
		}
		// the noise: ∂K/∂ log σ = 2σ² I
		grad[0] += 0.5 * (s.alpha[i] * s.alpha[i] - P[i * n + i]) * 2 * math.exp(2 * th[0])
	}
}

// From this many data points the exact gradient's sum over pairs runs in
// GP_CHUNKS fixed chunks of rows on the threads, added in chunk order (the
// result does not depend on the number of threads; below it, the pairs are
// summed in order on one thread)
GP_PARALLEL_MIN :: 256
@(private = "file")
GP_CHUNKS :: 64

// the t-th row in an order that alternates between the short and the long
// rows of a triangle, so that contiguous ranges get similar work
@(private)
_gp_zig :: #force_inline proc(t, n: int) -> int {return t / 2 if t % 2 == 0 else n - 1 - t / 2}

@(private = "file")
_gp_gradient_chunks :: proc(
	m: ^Gp_Model,
	ev, th: []f64,
	s: ^_Gp_Fit_State,
	P: []f64,
	grad: []f64,
) {
	Job :: struct {
		m:         ^Gp_Model,
		ev, alpha: []f64,
		P:         []f64,
		noise:     f64,
		part, dk:  []f64, // per chunk: the sums, scratch
	}
	dim := m.dim
	ta := context.temp_allocator
	jb := Job {
		m,
		ev,
		s.alpha,
		P,
		math.exp(2 * th[0]),
		make([]f64, GP_CHUNKS * dim, ta),
		make([]f64, GP_CHUNKS * dim, ta),
	}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		m := jb.m
		n, d, dim := m.n, m.d, m.dim
		for c in begin ..< end {
			g := jb.part[c * dim:][:dim]
			dk := jb.dk[c * dim:][:dim]
			for t in c * n / GP_CHUNKS ..< (c + 1) * n / GP_CHUNKS {
				i := _gp_zig(t, n)
				for j in 0 ..= i {
					_gp_k(m, jb.ev, m.x[i * d:][:d], m.x[j * d:][:d], dk)
					w := (jb.alpha[i] * jb.alpha[j] - jb.P[i * n + j]) * (1 if i == j else 2)
					for q in 1 ..< dim {g[q] += 0.5 * w * dk[q]}
				}
				g[0] += 0.5 * (jb.alpha[i] * jb.alpha[i] - jb.P[i * n + i]) * 2 * jb.noise
			}
		}
	}
	util.parallel_for(GP_CHUNKS, &jb, body)
	for c in 0 ..< GP_CHUNKS {for q in 0 ..< dim {grad[q] += jb.part[c * dim + q]}}
}

@(private)
_gp_th_ok :: proc(m: ^Gp_Model, th: []f64) -> bool {
	if len(th) != m.dim {return false}
	for v in th {if !_finite1(v) {return false}}
	return true
}

// The log marginal likelihood log p(y | θ) of a regression model at the log
// hyperparameters th (gp_param_names order), with its gradient by th when
// grad is not nil. With a mean basis it is the REML likelihood (β
// integrated out under a flat prior). For VFE it is Titsias' lower bound,
// for FITC the likelihood of the FITC model (gp_sparse.odin); grad_inducing
// (M x d) then receives the gradient by the inducing inputs. -Inf when K is
// not positive definite; NaN for invalid input (grad_inducing for an exact
// model, or of the wrong size).
gp_log_likelihood :: proc(
	m: ^Gp_Model,
	th: []f64,
	grad: []f64 = nil,
	grad_inducing: []f64 = nil,
) -> f64 {
	if m.classification ||
	   !_gp_th_ok(m, th) ||
	   (grad != nil && len(grad) != m.dim) {return math.nan_f64()}
	if m.approx != .Exact {
		if grad_inducing != nil && len(grad_inducing) != len(m.inducing) {return math.nan_f64()}
		w.TEMP_GUARD()
		return _gps_loglik(m, th, m.inducing, grad, grad_inducing)
	}
	if grad_inducing != nil {return math.nan_f64()}
	w.TEMP_GUARD()
	s := _gp_state(m, th)
	if !s.ok {
		if grad != nil {for &g in grad {g = 0}}
		return s.loglik
	}
	if grad != nil {_gp_gradient(m, th, &s, grad)}
	return s.loglik
}

// The log posterior density of the log hyperparameters (the priors on the
// natural scale with the Jacobian), for sample, laplace and
// bridge_sampling; data is ^Gp_Model. Regression uses the exact marginal
// likelihood, classification its Laplace approximation.
gp_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	m := (^Gp_Model)(data)
	for v in x {if !_finite1(v) {return math.NEG_INF_F64}}
	lp := 0.0
	if m.classification {
		lp = _gpc_laplace(m, x, grad, nil)
	} else {
		lp = gp_log_likelihood(m, x, grad)
	}
	if !_finite1(lp) {return math.NEG_INF_F64}
	return _gp_add_priors(m, x, lp, grad)
}

// lp plus the log priors of the log hyperparameters x with the Jacobian;
// their gradient added to grad
@(private)
_gp_add_priors :: proc(m: ^Gp_Model, x: []f64, lp: f64, grad: []f64) -> f64 {
	lp := lp
	for i in 0 ..< m.dim {
		v := math.exp(x[i])
		pl, dpl := _scale_prior_log(m.priors[i], v)
		lp += pl + x[i]
		if grad != nil {grad[i] += dpl * v + 1}
	}
	return lp
}

// The predictions at the new inputs xs (k x d): the mean and the variance of
// f and of a new observation (f plus the noise; classification: the latent
// f only). basis_new: the mean basis at xs for .Basis. Free with
// gp_prediction_destroy.
Gp_Prediction :: struct {
	mean:      []f64, // E[f(x*)] (with the mean function)
	var_f:     []f64, // Var[f(x*)], β's uncertainty included
	var_y:     []f64, // Var[y*] = var_f + σ² (regression)
	prob:      []f64, // classification: P(y* = 1) = ∫ σ(f) N(f; mean, var_f) df
	cov:       []f64, // k x k covariance of f (when asked for)
	allocator: mem.Allocator,
}

gp_prediction_destroy :: proc(p: ^Gp_Prediction) {
	a := p.allocator
	delete(p.mean, a)
	delete(p.var_f, a)
	delete(p.var_y, a)
	delete(p.prob, a)
	delete(p.cov, a)
	p^ = {}
}

// The predictive distribution at fixed hyperparameters th (Rasmussen and
// Williams 2.25-2.26 and 2.42; for classification 3.21-3.24). full_cov: the
// whole covariance of f at the k inputs. ok = false for invalid input.
gp_predict :: proc(
	m: ^Gp_Model,
	th: []f64,
	xs: []f64,
	basis_new: []f64 = nil,
	full_cov := false,
	allocator := context.allocator,
) -> (
	p: Gp_Prediction,
	ok: bool,
) {
	if !_gp_th_ok(m, th) || len(xs) == 0 || len(xs) % m.d != 0 {return}
	for v in xs {if !_finite1(v) {return}}
	k := len(xs) / m.d
	if m.mean == .Basis && len(basis_new) != k * m.m {return}
	if m.approx != .Exact {return _gps_predict(m, th, xs, basis_new, full_cov, allocator)}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	n, d, mb := m.n, m.d, m.m
	ta := context.temp_allocator
	ev := _gp_ev(th)
	// the factor and weights: regression K + σ²I; classification B = I + W½ K W½
	kx := make([]f64, k * n, ta) // k(x*_a, x_i)
	for a in 0 ..< k {
		for i in 0 ..< n {kx[a * n + i] = _gp_k(m, ev, xs[a * d:][:d], m.x[i * d:][:d], nil)}
	}
	p.allocator = allocator
	p.mean = make([]f64, k, allocator)
	p.var_f = make([]f64, k, allocator)
	v := make([]f64, k * n, ta) // the solves for the variances
	if m.classification {
		c := _gpc_mode(m, th)
		if !c.ok {delete(p.mean, allocator); delete(p.var_f, allocator); return {}, false}
		for a in 0 ..< k {
			acc := 0.0
			for i in 0 ..< n {acc += kx[a * n + i] * (m.y[i] - c.pi[i])}
			p.mean[a] = acc
			row := v[a * n:][:n]
			for i in 0 ..< n {row[i] = c.sw[i] * kx[a * n + i]}
			la.lower_solve(c.L, n, row)
		}
	} else {
		s := _gp_state(m, th)
		if !s.ok {delete(p.mean, allocator); delete(p.var_f, allocator); return {}, false}
		hs := make([]f64, k * mb, ta)
		_gp_basis(m, xs, k, basis_new, hs)
		for a in 0 ..< k {
			acc := 0.0
			for i in 0 ..< n {acc += kx[a * n + i] * s.alpha[i]}
			for c in 0 ..< mb {acc += hs[a * mb + c] * s.beta[c]}
			p.mean[a] = acc
			row := v[a * n:][:n]
			copy(row, kx[a * n:][:n])
			la.lower_solve(s.L, n, row)
		}
		if mb > 0 {
			// R = H* - (K⁻¹H)ᵀ K*: the basis correction Rᵀ A⁻¹ R, kept in hs as
			// L_A⁻¹ R per point
			for a in 0 ..< k {
				r := hs[a * mb:][:mb]
				for c in 0 ..< mb {
					acc := 0.0
					for i in 0 ..< n {acc += s.kih[i * mb + c] * kx[a * n + i]}
					r[c] -= acc
				}
				la.lower_solve(s.la, mb, r)
			}
		}
		if full_cov {p.cov = make([]f64, k * k, allocator)}
		for a in 0 ..< k {
			for b in 0 ..= a {
				if b != a && !full_cov {continue}
				acc := _gp_k(m, ev, xs[a * d:][:d], xs[b * d:][:d], nil)
				for i in 0 ..< n {acc -= v[a * n + i] * v[b * n + i]}
				for c in 0 ..< mb {acc += hs[a * mb + c] * hs[b * mb + c]}
				if a == b {p.var_f[a] = acc}
				if full_cov {p.cov[a * k + b], p.cov[b * k + a] = acc, acc}
			}
		}
		p.var_y = make([]f64, k, allocator)
		noise := math.exp(2 * th[0])
		for a in 0 ..< k {p.var_y[a] = p.var_f[a] + noise}
		return p, true
	}
	// classification variances and probabilities
	for a in 0 ..< k {
		acc := _gp_k(m, ev, xs[a * d:][:d], xs[a * d:][:d], nil)
		for i in 0 ..< n {acc -= v[a * n + i] * v[a * n + i]}
		p.var_f[a] = acc
	}
	if full_cov {
		p.cov = make([]f64, k * k, allocator)
		for a in 0 ..< k {
			for b in 0 ..= a {
				acc := _gp_k(m, ev, xs[a * d:][:d], xs[b * d:][:d], nil)
				for i in 0 ..< n {acc -= v[a * n + i] * v[b * n + i]}
				p.cov[a * k + b], p.cov[b * k + a] = acc, acc
			}
		}
	}
	p.prob = make([]f64, k, allocator)
	for a in 0 ..< k {p.prob[a] = _logistic_normal_mean(p.mean[a], p.var_f[a])}
	return p, true
}

// ∫ σ(f) N(f; mu, v) df, by integrating its log over panels around the peak
@(private = "file")
_logistic_normal_mean :: proc(mu, v: f64) -> f64 {
	if !(v > 0) {return 1 / (1 + math.exp(-mu))}
	D :: struct {
		mu, sd: f64,
	}
	dd := D{mu, math.sqrt(v)}
	g :: proc(data: rawptr, f: f64) -> f64 {
		d := (^D)(data)
		z := (f - d.mu) / d.sd
		return -st.log1pexp(-f) - 0.5 * z * z - math.ln(d.sd) - 0.5 * math.ln(2 * math.PI)
	}
	s := dd.sd
	return math.exp(st.log_integrate(g, &dd, mu - 40 * s - 40, mu + 40 * s + 40, mu, s))
}

// ---------------------------------------------------------------------------
// classification: the Laplace approximation

@(private = "file")
_Gpc_Mode :: struct {
	f, pi, sw: []f64, // the mode, σ(f), √W
	a:         []f64, // K⁻¹ f = y - π at the mode
	L:         []f64, // the factor of B = I + W½ K W½
	K:         []f64,
	loglik:    f64, // the approximate log marginal likelihood
	ok:        bool,
}

// Newton's method for the mode of p(f | y) (Rasmussen and Williams,
// algorithm 3.1, logistic likelihood)
@(private = "file")
_gpc_mode :: proc(m: ^Gp_Model, th: []f64) -> (c: _Gpc_Mode) {
	ev := _gp_ev(th)
	n, d := m.n, m.d
	ta := context.temp_allocator
	c.K = make([]f64, n * n, ta)
	for i in 0 ..< n {
		for j in 0 ..= i {
			v := _gp_k(m, ev, m.x[i * d:][:d], m.x[j * d:][:d], nil)
			c.K[i * n + j], c.K[j * n + i] = v, v
		}
	}
	c.f = make([]f64, n, ta)
	c.pi = make([]f64, n, ta)
	c.sw = make([]f64, n, ta)
	c.a = make([]f64, n, ta)
	c.L = make([]f64, n * n, ta)
	b := make([]f64, n, ta)
	t := make([]f64, n, ta)
	obj := math.NEG_INF_F64
	for iter in 0 ..< 200 {
		for i in 0 ..< n {
			c.pi[i] = 1 / (1 + math.exp(-c.f[i]))
			c.sw[i] = math.sqrt(c.pi[i] * (1 - c.pi[i]))
		}
		for i in 0 ..< n {
			for j in 0 ..= i {
				c.L[i * n + j] = c.sw[i] * c.K[i * n + j] * c.sw[j] + (1 if i == j else 0)
			}
			for j in i + 1 ..< n {c.L[i * n + j] = 0}
		}
		if !la.chol_factor(c.L, n) {return}
		for i in 0 ..< n {b[i] = c.sw[i] * c.sw[i] * c.f[i] + (m.y[i] - c.pi[i])}
		// a = b - W½ B⁻¹ W½ K b
		for i in 0 ..< n {
			acc := 0.0
			for j in 0 ..< n {acc += c.K[i * n + j] * b[j]}
			t[i] = c.sw[i] * acc
		}
		la.chol_solve(c.L, n, t)
		for i in 0 ..< n {c.a[i] = b[i] - c.sw[i] * t[i]}
		for i in 0 ..< n {
			acc := 0.0
			for j in 0 ..< n {acc += c.K[i * n + j] * c.a[j]}
			c.f[i] = acc
		}
		// Ψ(f) = -½ aᵀf + Σ log σ((2y - 1) f)
		new_obj := 0.0
		for i in 0 ..< n {
			new_obj += -0.5 * c.a[i] * c.f[i] - st.log1pexp(-(2 * m.y[i] - 1) * c.f[i])
		}
		done := abs(new_obj - obj) <= 1e-13 * max(1, abs(new_obj))
		obj = new_obj
		if done && iter > 0 {break}
	}
	// at the mode: π, W, B and its factor once more
	for i in 0 ..< n {
		c.pi[i] = 1 / (1 + math.exp(-c.f[i]))
		c.sw[i] = math.sqrt(c.pi[i] * (1 - c.pi[i]))
		c.a[i] = m.y[i] - c.pi[i]
	}
	for i in 0 ..< n {
		for j in 0 ..= i {c.L[i * n + j] = c.sw[i] * c.K[i * n + j] * c.sw[j] + (1 if i == j else 0)}
		for j in i + 1 ..< n {c.L[i * n + j] = 0}
	}
	if !la.chol_factor(c.L, n) {return}
	ll := 0.0
	for i in 0 ..< n {
		ll +=
			-0.5 * c.a[i] * c.f[i] -
			st.log1pexp(-(2 * m.y[i] - 1) * c.f[i]) -
			math.ln(c.L[i * n + i])
	}
	c.loglik = ll
	c.ok = true
	return
}

// the approximate log marginal likelihood and its gradient (Rasmussen and
// Williams, algorithm 5.1)
@(private = "file")
_gpc_laplace :: proc(m: ^Gp_Model, th: []f64, grad: []f64, out_mode: ^_Gpc_Mode) -> f64 {
	w.TEMP_GUARD(ignore = out_mode != nil)
	c := _gpc_mode(m, th)
	if out_mode != nil {out_mode^ = c}
	if !c.ok {
		if grad != nil {for &g in grad {g = 0}}
		return math.NEG_INF_F64
	}
	if grad == nil {return c.loglik}
	n, d := m.n, m.d
	ta := context.temp_allocator
	ev := _gp_ev(th)
	// R = W½ B⁻¹ W½; C = L⁻¹ W½ K; s2 = -½ (diag K - diag CᵀC) ∂W/∂f
	R := make([]f64, n * n, ta)
	la.chol_inverse(c.L, n, R)
	for i in 0 ..< n {for j in 0 ..< n {R[i * n + j] *= c.sw[i] * c.sw[j]}}
	C := make([]f64, n * n, ta)
	col := make([]f64, n, ta)
	for j in 0 ..< n {
		for i in 0 ..< n {col[i] = c.sw[i] * c.K[i * n + j]}
		la.lower_solve(c.L, n, col)
		for i in 0 ..< n {C[i * n + j] = col[i]}
	}
	s2 := make([]f64, n, ta)
	for i in 0 ..< n {
		cc := 0.0
		for k in 0 ..< n {cc += C[k * n + i] * C[k * n + i]}
		p := c.pi[i]
		// the mode's dependence on θ through log |B|: W = -∇∇ log p, so
		// ∂W_ii/∂f_i = -∇³ log p_i = π(1 - π)(1 - 2π) for the logistic
		// likelihood, whatever y is
		s2[i] = -0.5 * (c.K[i * n + i] - cc) * p * (1 - p) * (1 - 2 * p)
	}
	// for each hyperparameter: s1 = ½ aᵀ Cj a - ½ tr(R Cj); b = Cj ∇log p;
	// s3 = b - K R b; grad = s1 + s2ᵀ s3
	dk := make([]f64, m.dim, ta)
	dK := make([]f64, m.dim * n * n, ta)
	for i in 0 ..< n {
		for j in 0 ..= i {
			_gp_k(m, ev, m.x[i * d:][:d], m.x[j * d:][:d], dk)
			for q in 0 ..< m.dim {
				dK[(q * n + i) * n + j] = dk[q]
				dK[(q * n + j) * n + i] = dk[q]
			}
		}
	}
	bv := make([]f64, n, ta)
	rb := make([]f64, n, ta)
	for q in 0 ..< m.dim {
		Cj := dK[q * n * n:][:n * n]
		s1 := 0.0
		for i in 0 ..< n {
			acc, tr := 0.0, 0.0
			for j in 0 ..< n {
				acc += Cj[i * n + j] * c.a[j]
				tr += R[i * n + j] * Cj[j * n + i]
			}
			s1 += 0.5 * c.a[i] * acc - 0.5 * tr
			bv[i] = acc // Cj ∇log p, with ∇log p = y - π = a
		}
		for i in 0 ..< n {
			acc := 0.0
			for j in 0 ..< n {acc += R[i * n + j] * bv[j]}
			rb[i] = acc
		}
		g := s1
		for i in 0 ..< n {
			acc := 0.0
			for j in 0 ..< n {acc += c.K[i * n + j] * rb[j]}
			g += s2[i] * (bv[i] - acc)
		}
		grad[q] = g
	}
	return c.loglik
}

// The Laplace approximation of log p(y | θ) of a classification model and
// its gradient by the log hyperparameters (sklearn's
// GaussianProcessClassifier.log_marginal_likelihood). NaN for invalid input.
gp_classify_log_likelihood :: proc(m: ^Gp_Model, th: []f64, grad: []f64 = nil) -> f64 {
	if !m.classification ||
	   !_gp_th_ok(m, th) ||
	   (grad != nil && len(grad) != m.dim) {return math.nan_f64()}
	return _gpc_laplace(m, th, grad, nil)
}

// ---------------------------------------------------------------------------
// fitting

// Type-II maximum likelihood (empirical Bayes): the log hyperparameters
// maximizing the (Laplace) marginal likelihood, from init (nil: the priors'
// medians, noise at sd(y) / 4); with map = true the posterior mode of the
// log hyperparameters (gp_log_density) instead. Returns them in th (temp
// unless allocator is given) with the log likelihood at the optimum. A
// sparse model built with optimize_inducing moves its inducing inputs
// (m.inducing) to the optimum too.
gp_fit_ml :: proc(
	m: ^Gp_Model,
	init: []f64 = nil,
	map_ := false,
	allocator := context.allocator,
) -> (
	th: []f64,
	loglik: f64,
	ok: bool,
) {
	if init != nil && !_gp_th_ok(m, init) {return nil, math.nan_f64(), false}
	th = make([]f64, m.dim, allocator)
	if init != nil {copy(th, init)} else {_gp_init(m, th)}
	D :: struct {
		m:    ^Gp_Model,
		map_: bool,
	}
	dd := D{m, map_}
	if m.approx != .Exact && m.opt_inducing {
		// the hyperparameters and the inducing inputs together
		fz :: proc(x, g: []f64, data: rawptr) -> f64 {
			d := (^D)(data)
			dim := d.m.dim
			for v in x {if !_finite1(v) {for &e in g {e = 0}; return math.INF_F64}}
			w.TEMP_GUARD()
			v := _gps_loglik(d.m, x[:dim], x[dim:], g[:dim], g[dim:])
			if d.map_ && _finite1(v) {v = _gp_add_priors(d.m, x[:dim], v, g[:dim])}
			if !_finite1(v) {for &e in g {e = 0}; return math.INF_F64}
			for &e in g {e = -e}
			return -v
		}
		w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
		x := make([]f64, m.dim + len(m.inducing), context.temp_allocator)
		copy(x, th)
		copy(x[m.dim:], m.inducing)
		res := opt.lbfgs_minimize(fz, x, &dd, 2000, 1e-7)
		if !_finite1(res.f) {
			delete(th, allocator)
			return nil, math.nan_f64(), false
		}
		copy(th, x[:m.dim])
		copy(m.inducing, x[m.dim:])
		return th, gp_log_likelihood(m, th), true
	}
	f :: proc(x, g: []f64, data: rawptr) -> f64 {
		d := (^D)(data)
		v: f64
		if d.map_ {
			v = gp_log_density(x, g, d.m)
		} else if d.m.classification {
			v = gp_classify_log_likelihood(d.m, x, g)
		} else {
			v = gp_log_likelihood(d.m, x, g)
		}
		for &e in g {e = -e}
		return -v
	}
	res := opt.lbfgs_minimize(f, th, &dd, 2000, 1e-7)
	if !_finite1(res.f) {
		delete(th, allocator)
		return nil, math.nan_f64(), false
	}
	loglik = gp_classify_log_likelihood(m, th) if m.classification else gp_log_likelihood(m, th)
	return th, loglik, true
}

// a start: sds at sd(y) (noise at a quarter of it), length scales and decays
// at their prior's scale, α 1
@(private)
_gp_init :: proc(m: ^Gp_Model, th: []f64) {
	for p, i in m.priors {
		v := 1.0
		#partial switch p.kind {
		case .Exponential, .Half_Normal, .Half_Cauchy, .Half_T:
			v = p.scale
		case .Inverse_Gamma:
			v = p.scale
		case .Gamma:
			v = 1
		case .Uniform:
			v = p.scale / 2
		}
		th[i] = math.ln(v)
	}
	if !m.classification {th[0] -= math.ln(4.0)}
}

// The posterior of a GP model's hyperparameters, sampled by NUTS. Free with
// gp_destroy.
Gp_Fit :: struct {
	model:     Gp_Model,
	sample:    Sample_Result, // draws of the log hyperparameters
	params:    []f64, // S x dim: the hyperparameters (natural scale)
	summary:   []Chain_Summary,
	allocator: mem.Allocator,
}

gp_destroy :: proc(f: ^Gp_Fit) {
	a := f.allocator
	gp_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.params, a)
	delete(f.summary, a)
	f^ = {}
}

// The GP of y at x under terms with its hyperparameters sampled by NUTS
// (gp_log_density; chains start near the type-II maximum likelihood
// estimate unless options.sample.init is set). ok = false for invalid input
// or when sampling fails.
gp :: proc(
	x, y: []f64,
	d: int,
	terms: []Gp_Term,
	options := Gp_Options{},
	classification := false,
	allocator := context.allocator,
) -> (
	fit: Gp_Fit,
	ok: bool,
) {
	m := gp_model(x, y, d, terms, options, classification, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	mp := &fit.model
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	so := options.sample
	so.has_gradient = true
	if so.init == nil {
		th, _, mok := gp_fit_ml(mp, nil, true, context.temp_allocator)
		if mok {so.init = th}
	}
	sres, sok := sample(gp_log_density, mp, mp.dim, so, allocator)
	if !sok {
		gp_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	S := sres.chains * sres.draws
	fit.params = make([]f64, S * mp.dim, allocator)
	for i in 0 ..< S * mp.dim {fit.params[i] = math.exp(sres.samples[i])}
	view := sres
	view.samples = fit.params
	fit.summary = sample_summary(view, options.prob if options.prob > 0 else 0.95, allocator)
	return fit, true
}

// Draws of f at the new inputs xs (k x d) from the posterior: for each
// posterior draw of the hyperparameters, one joint draw of f(xs) given them
// (S x k), for classification of P(y* = 1) given them instead. basis_new as
// gp_predict. Uses context.random_generator; chains in parallel with their
// own generators, so the draws do not depend on the number of threads. nil
// for invalid input.
gp_predict_draws :: proc(
	fit: ^Gp_Fit,
	xs: []f64,
	basis_new: []f64 = nil,
	allocator := context.allocator,
) -> []f64 {
	m := &fit.model
	if len(xs) == 0 || len(xs) % m.d != 0 {return nil}
	k := len(xs) / m.d
	if m.mean == .Basis && len(basis_new) != k * m.m {return nil}
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S * k, allocator)
	Job :: struct {
		fit:       ^Gp_Fit,
		xs, basis: []f64,
		k:         int,
		out:       []f64,
		seeds:     []u64,
		ok:        []bool,
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	job := Job {
		fit,
		xs,
		basis_new,
		k,
		out,
		make([]u64, fit.sample.chains, context.temp_allocator),
		make([]bool, fit.sample.chains, context.temp_allocator),
	}
	for &s in job.seeds {s = rand.uint64()}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		f := jb.fit
		m := &f.model
		k := jb.k
		for c in begin ..< end {
			state := rand.create(jb.seeds[c])
			context.random_generator = rand.default_random_generator(&state)
			jb.ok[c] = true
			for i in 0 ..< f.sample.draws {
				w.TEMP_GUARD()
				s := c * f.sample.draws + i
				th := f.sample.samples[s * m.dim:][:m.dim]
				p, ok := gp_predict(
					m,
					th,
					jb.xs,
					jb.basis,
					!m.classification,
					context.temp_allocator,
				)
				if !ok {jb.ok[c] = false; break}
				o := jb.out[s * k:][:k]
				if m.classification {
					copy(o, p.prob)
					continue
				}
				// mean + L z with a small jitter for a semidefinite covariance
				cv := p.cov
				jit := 0.0
				for a in 0 ..< k {jit = max(jit, cv[a * k + a])}
				jit *= 1e-10
				for tries in 0 ..< 6 {
					lcv := make([]f64, k * k, context.temp_allocator)
					copy(lcv, cv)
					for a in 0 ..< k {lcv[a * k + a] += jit}
					if la.chol_factor(lcv, k) {
						z := make([]f64, k, context.temp_allocator)
						for &e in z {e = rand.norm_float64()}
						for a in 0 ..< k {
							acc := p.mean[a]
							for b in 0 ..= a {acc += lcv[a * k + b] * z[b]}
							o[a] = acc
						}
						break
					}
					jit = jit * 100 if jit > 0 else 1e-12
					if tries == 5 {jb.ok[c] = false}
				}
			}
		}
	}
	util.parallel_for(fit.sample.chains, &job, body, fit.sample.chains)
	for v in job.ok {if !v {delete(out, allocator); return nil}}
	return out
}
