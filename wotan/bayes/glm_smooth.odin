package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "core:math"
import "core:mem"
import "core:slice"

// Smooth terms of bayes_glm: a smooth function f(x) of one covariate added
// to the linear predictor, as brms's s(x) and gp(x, k = m).
//
// - .Spline, a penalized cubic regression spline (O'Sullivan splines, Wand
//   and Ormerod 2008) in mixed-model form, as brms and gamm4 fit mgcv's
//   smooths. On x scaled to [0, 1], a cubic B-spline basis with k functions
//   (interior knots at quantiles of the distinct values) has the roughness
//   penalty Ω = ∫ B''(u) B''(u)ᵀ du. Its null space, the straight lines, is
//   the linear part β (x - x̄) with the slopes' prior; the other k - 2
//   eigenvectors give the penalized part Z b with b ~ N(0, σ_s² I), so that
//   ∫ f''² ∝ |b|². Z is centred over the rows (f has mean 0 over the data)
//   and scaled so that its mean square is 1: σ_s is then the typical size of
//   f's departure from a line, in the units of the linear predictor. Beyond
//   the range of x the spline continues as a straight line.
// - .Gp, a Hilbert-space approximate Gaussian process (Solin and Särkkä
//   2020; Riutort-Mayol, Bürkner, Andersen, Solin and Vehtari 2023):
//   f(x) = Σ_j φ_j(x) √S(√λ_j) z_j with z_j ~ N(0, 1), the eigenfunctions
//   φ_j(x) = sin(√λ_j (x - c_x + L)) / √L of the Laplacian on [c_x - L,
//   c_x + L] (c_x the centre of the range of x, L = c times half the
//   range), √λ_j = jπ / (2L), and S the kernel's spectral density with sd
//   σ_f and length scale ℓ. It costs O(n m) per evaluation instead of the
//   exact GP's O(n³). The approximation needs more functions for shorter
//   length scales: m ≥ 1.75 c / (ℓ / (half the range)) for the squared
//   exponential (their recommendation); outside [c_x - L, c_x + L] it is
//   not defined.
//
// The priors: σ_s and σ_f prior_smooth_sd (default exponential with mean
// s_y, as τ), ℓ prior_lengthscale (default inverse gamma(2, range / 10),
// as gp), z ~ N(0, 1) (non-centred).

Glm_Smooth_Kind :: enum {
	Spline,
	Gp,
}

// A smooth term of one covariate
Glm_Smooth :: struct {
	kind:   Glm_Smooth_Kind,
	x:      []f64, // the covariate, one value per row
	k:      int, // Spline: the basis dimension (0 = 10, ≥ 5; at most the distinct values of x); Gp: the number m of basis functions (0 = 20)
	c:      f64, // Gp: the boundary factor (0 = 1.5; > 1)
	kernel: Gp_Kernel, // Gp: Squared_Exponential (the zero value), Matern12, Matern32 or Matern52
}

// A resolved smooth term of the model
Glm_Smooth_Term :: struct {
	kind:        Glm_Smooth_Kind,
	kernel:      Gp_Kernel,
	k:           int, // coefficients: Spline k - 2 penalized ones, Gp m
	first:       int, // its first parameter: Spline the linear slope, log σ_s; Gp log σ_f, log ℓ; then the k values z
	basis:       []f64, // n x k: Z (Spline) or φ_j(x_i) (Gp)
	xc:          []f64, // Spline: x - x̄ per row
	center:      f64, // Spline: x̄; Gp: the centre of the range
	lo, hi:      f64, // the range of x
	knots:       []f64, // Spline: the knot sequence on the scaled x
	transform:   []f64, // Spline: (k + 2) x k, from the B-spline basis to Z
	col_mean:    []f64, // Spline: the column means of B · transform, subtracted
	lin_scale:   f64, // Spline: the linear slope's default prior scale, 2.5 s_y / sd(x)
	L:           f64, // Gp
	sqrt_lambda: []f64, // Gp: √λ_j
	ls_prior:    Scale_Prior, // Gp: the length scale's prior
}

// Where a smooth term's natural parameters are in a draw of Bayes_Glm
Glm_Smooth_Index :: struct {
	kind: Glm_Smooth_Kind,
	lin:  int, // Spline: the linear slope per unit of x; -1 for Gp
	sd:   int, // σ_s or σ_f
	ls:   int, // Gp: the length scale ℓ; -1 for Spline
	coef: int, // the k coefficients on the basis: Spline b, Gp √S(√λ_j) z_j
	k:    int,
}

// Draws of a smooth term's function at the points x_grid: S x len(x_grid),
// row-major, for the fit's draws. Spline: the linear part plus the
// penalized part (mean 0 over the data rows; straight beyond the range of
// x); Gp: f(x), NaN outside the basis's domain. Allocated; delete it.
bayes_glm_smooth :: proc(
	fit: Bayes_Glm,
	term: int,
	x_grid: []f64,
	allocator := context.allocator,
) -> []f64 {
	assert(term >= 0 && term < len(fit.smooths), "bayes_glm_smooth: no such smooth term")
	t := &fit.model.smooths[term]
	ix := fit.smooths[term]
	S := fit.sample.chains * fit.sample.draws
	G := len(x_grid)
	out := make([]f64, S * G, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	row := make([]f64, t.k, context.temp_allocator)
	for xv, g in x_grid {
		if !_glm_smooth_row(t, xv, row) {
			for s in 0 ..< S {out[s * G + g] = math.nan_f64()}
			continue
		}
		for s in 0 ..< S {
			d := fit.draws[s * fit.q:(s + 1) * fit.q]
			out[s * G + g] = _glm_smooth_value(t, ix, d, row, xv)
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// internals

@(private)
_glm_smooth_destroy :: proc(t: ^Glm_Smooth_Term, a: mem.Allocator) {
	delete(t.basis, a)
	delete(t.xc, a)
	delete(t.knots, a)
	delete(t.transform, a)
	delete(t.col_mean, a)
	delete(t.sqrt_lambda, a)
}

// the resolved term of spec on n rows, its first parameter at first; sy
// scales the default priors. ok = false for invalid input.
@(private)
_glm_smooth_build :: proc(
	spec: Glm_Smooth,
	n: int,
	first: int,
	sy: f64,
	prior_ls: Scale_Prior,
	allocator: mem.Allocator,
) -> (
	t: Glm_Smooth_Term,
	ok: bool,
) {
	if len(spec.x) != n || n < 2 {return}
	lo, hi := math.INF_F64, math.NEG_INF_F64
	for v in spec.x {
		if !_finite1(v) {return}
		lo, hi = min(lo, v), max(hi, v)
	}
	if !(hi > lo) {return}
	t.kind, t.first, t.lo, t.hi = spec.kind, first, lo, hi
	switch spec.kind {
	case .Spline:
		k := spec.k if spec.k != 0 else 10
		if k < 5 {return}
		w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
		ta := context.temp_allocator
		u := make([]f64, n, ta)
		for v, i in spec.x {u[i] = (v - lo) / (hi - lo)}
		uniq := slice.clone(u, ta)
		slice.sort(uniq)
		uniq = slice.unique(uniq)
		if len(uniq) < k {return}
		// knots: 0 and 1 four times, k - 4 interior ones at quantiles (type
		// 7) of the distinct values
		ki := k - 4
		knots := make([]f64, k + 4, allocator)
		for j in 0 ..< 4 {knots[j], knots[k + j] = 0, 1}
		for j in 1 ..= ki {
			h := f64(len(uniq) - 1) * f64(j) / f64(ki + 1)
			a := int(math.floor(h))
			b := min(a + 1, len(uniq) - 1)
			knots[3 + j] = uniq[a] + (h - f64(a)) * (uniq[b] - uniq[a])
		}
		t.knots = knots
		// the penalty: B'' is linear on each knot interval, so Simpson's rule
		// is exact for the products
		omega := la.matrix_new(f64, k, k, ta)
		pts := [3]f64{}
		d2 := [3]int{2, 2, 2}
		for a in 3 ..< k {
			t0, t1 := knots[a], knots[a + 1]
			if !(t1 > t0) {continue}
			pts = {t0, 0.5 * (t0 + t1), t1}
			des, dok := st.spline_design(knots, pts[:], 4, d2[:], false, ta)
			if !dok {_glm_smooth_destroy(&t, allocator); return {}, false}
			wts := [3]f64{(t1 - t0) / 6, 4 * (t1 - t0) / 6, (t1 - t0) / 6}
			for i in 0 ..< k {
				for j in 0 ..= i {
					acc := 0.0
					for q in 0 ..< 3 {acc += wts[q] * des[i][q] * des[j][q]}
					omega.data[i * k + j] += acc
				}
			}
		}
		for i in 0 ..< k {for j in 0 ..< i {omega.data[j * k + i] = omega.data[i * k + j]}}
		ev, vecs, eok := la.eigh(&omega, .Descending, ta)
		if !eok ||
		   !(ev[k - 3] > 1e-9 * ev[0]) {_glm_smooth_destroy(&t, allocator); return {}, false}
		kr := k - 2
		t.k = kr
		t.transform = make([]f64, k * kr, allocator)
		for j in 0 ..< kr {
			sc := 1 / math.sqrt(ev[j])
			for i in 0 ..< k {t.transform[i * kr + j] = vecs.data[i * k + j] * sc}
		}
		B, bok := st.spline_design(knots, u, 4, nil, false, ta)
		if !bok {_glm_smooth_destroy(&t, allocator); return {}, false}
		t.basis = make([]f64, n * kr, allocator)
		for i in 0 ..< n {
			for j in 0 ..< kr {
				acc := 0.0
				for c in 0 ..< k {acc += B[c][i] * t.transform[c * kr + j]}
				t.basis[i * kr + j] = acc
			}
		}
		// centred over the rows, then a mean square of 1
		t.col_mean = make([]f64, kr, allocator)
		for j in 0 ..< kr {
			s := 0.0
			for i in 0 ..< n {s += t.basis[i * kr + j]}
			t.col_mean[j] = s / f64(n)
		}
		ms := 0.0
		for i in 0 ..< n {
			for j in 0 ..< kr {
				t.basis[i * kr + j] -= t.col_mean[j]
				ms += t.basis[i * kr + j] * t.basis[i * kr + j]
			}
		}
		r := math.sqrt(ms / f64(n))
		for &v in t.basis {v /= r}
		for &v in t.transform {v /= r}
		for &v in t.col_mean {v /= r}
		// the linear part on x - x̄
		xm := 0.0
		for v in spec.x {xm += v}
		xm /= f64(n)
		t.center = xm
		t.xc = make([]f64, n, allocator)
		vs := 0.0
		for v, i in spec.x {
			t.xc[i] = v - xm
			vs += t.xc[i] * t.xc[i]
		}
		t.lin_scale = 2.5 * sy / math.sqrt(vs / f64(n - 1))
	case .Gp:
		m := spec.k if spec.k != 0 else 20
		c := spec.c if spec.c != 0 else 1.5
		if m < 1 || !(c > 1) || !_finite1(c) {return}
		#partial switch spec.kernel {
		case .Squared_Exponential, .Matern12, .Matern32, .Matern52:
		case:
			return
		}
		t.kernel = spec.kernel
		t.k = m
		t.center = 0.5 * (lo + hi)
		t.L = c * 0.5 * (hi - lo)
		t.sqrt_lambda = make([]f64, m, allocator)
		for j in 0 ..< m {t.sqrt_lambda[j] = f64(j + 1) * math.PI / (2 * t.L)}
		t.basis = make([]f64, n * m, allocator)
		for v, i in spec.x {_hsgp_row(&t, v, t.basis[i * m:(i + 1) * m])}
		t.ls_prior = prior_ls
		if t.ls_prior.scale == 0 && t.ls_prior.kind != .Improper_Uniform {
			t.ls_prior = {
				kind  = .Inverse_Gamma,
				df    = 2,
				scale = (hi - lo) / 10,
			}
		}
	}
	return t, true
}

// the HSGP basis functions at x into row (m values)
@(private = "file")
_hsgp_row :: proc(t: ^Glm_Smooth_Term, x: f64, row: []f64) {
	rl := 1 / math.sqrt(t.L)
	for j in 0 ..< t.k {row[j] = rl * math.sin(t.sqrt_lambda[j] * (x - t.center + t.L))}
}

// the log spectral density at ω of the kernel with unit sd and length scale
// ls, and its derivative by log ls
@(private)
_hsgp_log_spectral :: proc(kernel: Gp_Kernel, ls, omega: f64) -> (ls_: f64, dls: f64) {
	#partial switch kernel {
	case .Squared_Exponential:
		lw := ls * omega
		return 0.5 * math.ln(2 * math.PI) + math.ln(ls) - 0.5 * lw * lw, 1 - lw * lw
	case .Matern12, .Matern32, .Matern52:
		nu := 0.5 if kernel == .Matern12 else (1.5 if kernel == .Matern32 else 2.5)
		// 2√π Γ(ν + 1/2) / Γ(ν) (2ν)^ν ℓ^(-2ν) (2ν/ℓ² + ω²)^-(ν + 1/2)
		lc :=
			math.LN2 +
			0.5 * math.ln(math.PI) +
			st.log_gamma(nu + 0.5) -
			st.log_gamma(nu) +
			nu * math.ln(2 * nu)
		a := 2 * nu / (ls * ls)
		return lc - 2 * nu * math.ln(ls) - (nu + 0.5) * math.ln(a + omega * omega),
			-2 * nu + (nu + 0.5) * 2 * a / (a + omega * omega)
	}
	return math.nan_f64(), 0
}

// the scales √S(√λ_j) of the HSGP's coefficients at sd and ls into s, and
// half the derivatives of log S by log ls into dh (nil: skip)
@(private)
_hsgp_scales :: proc(t: ^Glm_Smooth_Term, sd, ls: f64, s, dh: []f64) {
	for j in 0 ..< t.k {
		l, d := _hsgp_log_spectral(t.kernel, ls, t.sqrt_lambda[j])
		s[j] = sd * math.exp(0.5 * l)
		if dh != nil {dh[j] = 0.5 * d}
	}
}

// the basis row of a smooth term at a new x (k values); false where it is
// not defined (Gp outside its domain, x not finite)
@(private)
_glm_smooth_row :: proc(t: ^Glm_Smooth_Term, x: f64, row: []f64) -> bool {
	if !_finite1(x) {return false}
	switch t.kind {
	case .Gp:
		if abs(x - t.center) > t.L {return false}
		_hsgp_row(t, x, row)
	case .Spline:
		w.TEMP_GUARD()
		u := (x - t.lo) / (t.hi - t.lo)
		u0 := clamp(u, 0, 1)
		kb := t.k + 2
		pts := [2]f64{u0, u0}
		der := [2]int{0, 1}
		des, ok := st.spline_design(t.knots, pts[:], 4, der[:], false, context.temp_allocator)
		if !ok {return false}
		for j in 0 ..< t.k {
			acc := 0.0
			for c in 0 ..< kb {acc += (des[c][0] + (u - u0) * des[c][1]) * t.transform[c * t.k + j]}
			row[j] = acc - t.col_mean[j]
		}
	}
	return true
}

// a smooth term's value at a draw d of the natural parameters, with the
// basis row of x
@(private)
_glm_smooth_value :: proc(
	t: ^Glm_Smooth_Term,
	ix: Glm_Smooth_Index,
	d, row: []f64,
	x: f64,
) -> f64 {
	v := 0.0
	for j in 0 ..< t.k {v += row[j] * d[ix.coef + j]}
	if t.kind == .Spline {v += d[ix.lin] * (x - t.center)}
	return v
}

// the prior of the spline's linear slope: the slopes' prior (the horseshoe's
// slopes take the default)
@(private)
_glm_smooth_lin_prior :: proc(m: ^Bayes_Glm_Model) -> Coef_Prior {
	c := m.prior
	if c.kind == .Horseshoe {c = {}}
	return c
}

// per smooth term in the state: the coefficients on the basis, and for the
// gradient (Gp) half of d log S / d log ℓ
@(private)
_Glm_Smooth_State :: struct {
	lin, sd, ls: f64,
	coef:        []f64,
	scale:       []f64, // Gp: √S(√λ_j)
	dh:          []f64, // Gp
}

@(private)
_glm_smooth_state :: proc(
	t: ^Glm_Smooth_Term,
	x: []f64,
	allocator: mem.Allocator,
) -> (
	s: _Glm_Smooth_State,
) {
	f := t.first
	s.coef = make([]f64, t.k, allocator)
	z := x[f + 2:f + 2 + t.k]
	switch t.kind {
	case .Spline:
		s.lin = x[f]
		s.sd = math.exp(x[f + 1])
		for j in 0 ..< t.k {s.coef[j] = s.sd * z[j]}
	case .Gp:
		s.sd = math.exp(x[f])
		s.ls = math.exp(x[f + 1])
		s.scale = make([]f64, t.k, allocator)
		s.dh = make([]f64, t.k, allocator)
		_hsgp_scales(t, s.sd, s.ls, s.scale, s.dh)
		for j in 0 ..< t.k {s.coef[j] = s.scale[j] * z[j]}
	}
	return
}

// the term's contribution to row i's linear predictor
@(private)
_glm_smooth_eta :: proc(t: ^Glm_Smooth_Term, s: ^_Glm_Smooth_State, i: int) -> f64 {
	row := t.basis[i * t.k:(i + 1) * t.k]
	v := 0.0
	for j in 0 ..< t.k {v += row[j] * s.coef[j]}
	if t.kind == .Spline {v += s.lin * t.xc[i]}
	return v
}

// the log prior of the term's parameters on the sampled scale (with the
// Jacobians), and its gradient into grad (not nil)
@(private)
_glm_smooth_log_prior :: proc(
	m: ^Bayes_Glm_Model,
	t: ^Glm_Smooth_Term,
	s: ^_Glm_Smooth_State,
	x, grad: []f64,
) -> f64 {
	f := t.first
	lp := 0.0
	switch t.kind {
	case .Spline:
		l, dl := _coef_prior_log(_glm_smooth_lin_prior(m), t.lin_scale, s.lin)
		lp += l
		if grad != nil {grad[f] += dl}
		l2, d2 := _scale_prior_log(m.prior_smooth_sd, s.sd)
		lp += l2 + x[f + 1]
		if grad != nil {grad[f + 1] += d2 * s.sd + 1}
	case .Gp:
		l, dl := _scale_prior_log(m.prior_smooth_sd, s.sd)
		lp += l + x[f]
		if grad != nil {grad[f] += dl * s.sd + 1}
		l2, d2 := _scale_prior_log(t.ls_prior, s.ls)
		lp += l2 + x[f + 1]
		if grad != nil {grad[f + 1] += d2 * s.ls + 1}
	}
	for j in 0 ..< t.k {
		z := x[f + 2 + j]
		lp -= 0.5 * z * z + 0.5 * math.ln(2 * math.PI)
		if grad != nil {grad[f + 2 + j] -= z}
	}
	return lp
}

// the prior density of the term's natural hyperparameters (as
// bayes_glm_log_prior: the linear slope, σ and ℓ, without Jacobians)
@(private)
_glm_smooth_natural_prior :: proc(
	m: ^Bayes_Glm_Model,
	t: ^Glm_Smooth_Term,
	s: ^_Glm_Smooth_State,
) -> f64 {
	lp := 0.0
	if t.kind == .Spline {
		l, _ := _coef_prior_log(_glm_smooth_lin_prior(m), t.lin_scale, s.lin)
		lp += l
	}
	l, _ := _scale_prior_log(m.prior_smooth_sd, s.sd)
	lp += l
	if t.kind == .Gp {
		l2, _ := _scale_prior_log(t.ls_prior, s.ls)
		lp += l2
	}
	return lp
}

// the chain rule from g_j = Σ_i dℓ/dη_i basis_ij and glin = Σ_i dℓ/dη_i
// (x_i - x̄) into grad
@(private)
_glm_smooth_grad :: proc(
	t: ^Glm_Smooth_Term,
	s: ^_Glm_Smooth_State,
	g: []f64,
	glin: f64,
	grad: []f64,
) {
	f := t.first
	switch t.kind {
	case .Spline:
		grad[f] += glin
		for j in 0 ..< t.k {
			grad[f + 2 + j] += g[j] * s.sd
			grad[f + 1] += g[j] * s.coef[j]
		}
	case .Gp:
		for j in 0 ..< t.k {
			grad[f + 2 + j] += g[j] * s.scale[j]
			grad[f] += g[j] * s.coef[j]
			grad[f + 1] += g[j] * s.coef[j] * s.dh[j]
		}
	}
}

// a draw of the term's parameters from the priors into th
@(private)
_glm_smooth_prior_draw :: proc(m: ^Bayes_Glm_Model, t: ^Glm_Smooth_Term, th: []f64) {
	f := t.first
	switch t.kind {
	case .Spline:
		th[f] = _coef_prior_random(_glm_smooth_lin_prior(m), t.lin_scale)
		th[f + 1] = math.ln(_scale_prior_random(m.prior_smooth_sd))
	case .Gp:
		th[f] = math.ln(_scale_prior_random(m.prior_smooth_sd))
		th[f + 1] = math.ln(_scale_prior_random(t.ls_prior))
	}
	for j in 0 ..< t.k {th[f + 2 + j] = st.normal_random(st.STANDARD_NORMAL)}
}
