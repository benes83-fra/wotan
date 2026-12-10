package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:mem"

// Maximum-likelihood factor analysis (R's factanal). The correlation
// matrix R of p variables is modelled as Λ Λᵀ + Ψ with k common factors
// (loadings Λ, p x k) and diagonal uniquenesses Ψ. For given Ψ the best Λ
// comes from the eigenvectors of Ψ^(-1/2) R Ψ^(-1/2) (eigenvalues e):
// Λ = Ψ^(1/2) V_k diag(sqrt(max(e - 1, 0))), and Ψ minimises
//
//     F(Ψ) = Σ_{j>k} (e_j - log e_j) - (p - k),
//
// over lower <= ψ_i <= 1. R minimises F with L-BFGS-B, which stops about
// 1e-8 short of the minimum; here a projected Newton method converges to
// it (the analytic gradient, a difference Hessian, uniquenesses at the
// bound held fixed: Heywood cases). The loadings are then rotated
// (rotate_loadings, varimax by default as R), and ordered and signed as
// R's factanal does: columns by decreasing sum of squares, each column's
// sum positive.
//
// finance.factor_analysis is principal axis factoring (psych's fa(fm =
// "pa")); this is the likelihood method with its test of fit.

Factor_Scores :: enum {
	None,
	Regression, // Thomson's: Z R⁻¹ Λ (times Φ after an oblique rotation: the structure matrix)
	Bartlett, // weighted least squares: (Λᵀ Ψ⁻¹ Λ)⁻¹ Λᵀ Ψ⁻¹ z
}

Factanal_Options :: struct {
	rotation:    Rotation_Options, // varimax by default, to the maximum (eps = 1e-5 for R's iterations); see rotate_loadings
	no_rotation: bool, // keep the unrotated solution (R's rotation = "none")
	scores:      Factor_Scores, // factanal only (needs the data)
	lower:       f64, // lower bound of the uniquenesses (0 = 0.005, R's default)
	start:       []f64, // starting uniquenesses (nil = R's (1 - k / 2p) / diag(R⁻¹))
}

Factanal_Result :: struct {
	loadings:       []f64, // p x k row-major, rotated and ordered
	uniquenesses:   []f64, // ψ_i (1 - communality)
	rotation:       []f64, // k x k: loadings = unrotated · rotation (unrotated: Ψ^(1/2) V_k diag(sqrt(e - 1)), each column summing positive), columns ordered with the loadings (nil without rotation)
	phi:            []f64, // k x k factor correlations of an oblique rotation (nil otherwise)
	scores:         []f64, // n x k row-major (nil unless asked)
	objective:      f64, // F at the minimum
	statistic:      f64, // Bartlett's χ² = (n - 1 - (2p + 5)/6 - 2k/3) F (NaN without n or with dof = 0)
	dof:            f64, // ((p - k)² - p - k) / 2
	p_value:        f64,
	// fit indices (NaN without n or with dof = 0)
	rmsea:          f64, // sqrt(max(χ² - dof, 0) / (dof (n - 1)))
	rmsea_low:      f64, // 90% interval from the noncentral χ² (Steiger and Lind)
	rmsea_high:     f64,
	tli:            f64, // Tucker-Lewis index (χ²₀/dof₀ - χ²/dof) / (χ²₀/dof₀ - 1)
	cfi:            f64, // comparative fit index 1 - max(χ² - dof, 0) / max(χ²₀ - dof₀, χ² - dof, 0)
	bic:            f64, // χ² - dof ln n (psych's BIC; compare models on the same data)
	null_statistic: f64, // χ²₀ of independent variables: -(n - 1 - (2p + 5)/6) ln det R
	null_dof:       f64, // p (p - 1) / 2
	converged:      bool,
	iterations:     int,
	n_obs:          int, // 0 when the covariance came without n
	n_vars:         int,
	n_factors:      int,
}

factanal_destroy :: proc(r: ^Factanal_Result, allocator := context.allocator) {
	delete(r.loadings, allocator)
	delete(r.uniquenesses, allocator)
	delete(r.rotation, allocator)
	delete(r.phi, allocator)
	delete(r.scores, allocator)
	r^ = {}
}

// Factor analysis of the rows of x (n observations of p variables). ok is
// false for ragged or non-finite rows, a constant column, a singular
// correlation matrix, k < 1, too many factors (dof < 0, R's "factors are
// too many"), n <= p, or invalid options.
factanal :: proc(
	x: [][]f64,
	factors: int,
	options := Factanal_Options{},
	allocator := context.allocator,
) -> (
	res: Factanal_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	n := len(x)
	if n <= p {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	c := make([]f64, p, context.temp_allocator)
	for row in x {for j in 0 ..< p {c[j] += row[j]}}
	for j in 0 ..< p {c[j] /= f64(n)}
	_, s := _mv_moments(x, c, p)
	sd := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {
		sd[j] = math.sqrt(s[j * p + j])
		if !(sd[j] > 0) {return}
	}
	res = _factanal_fit(s, p, factors, n, options, allocator) or_return
	if options.scores != .None {
		// standardised data: means refined by _mv_moments, divisor n - 1
		m, _ := _mv_moments(x, c, p)
		z := make([]f64, n * p, context.temp_allocator)
		for row, i in x {for j in 0 ..< p {z[i * p + j] = ((row[j] - c[j]) - m[j]) / sd[j]}}
		res.scores = _factanal_scores(&res, s, sd, z, n, options.scores, allocator)
	}
	return res, true
}

// Factor analysis from a p x p covariance or correlation matrix
// (factanal(covmat = , n.obs = )); n_obs = 0 leaves out the test. No
// scores.
factanal_from_cov :: proc(
	cov: [][]f64,
	factors: int,
	n_obs := 0,
	options := Factanal_Options{},
	allocator := context.allocator,
) -> (
	res: Factanal_Result,
	ok: bool,
) {
	p := _mv_columns(cov) or_return
	if len(cov) != p || n_obs < 0 || options.scores != .None {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	s := make([]f64, p * p, context.temp_allocator)
	for i in 0 ..< p {
		for j in 0 ..< p {
			if abs(cov[i][j] - cov[j][i]) > 1e-10 * (abs(cov[i][j]) + abs(cov[j][i])) {return}
			s[i * p + j] = cov[i][j]
		}
		if !(cov[i][i] > 0) {return}
	}
	return _factanal_fit(s, p, factors, n_obs, options, allocator)
}

// factanal on numeric DataFrame columns (all Int, Float and Bool columns
// when names is nil), leaving out rows with a null or NaN.
factanal_from_df :: proc(
	df: ^w.DataFrame,
	factors: int,
	names: []string = nil,
	options := Factanal_Options{},
	allocator := context.allocator,
) -> (
	res: Factanal_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	rows, _ := _df_complete_rows(df, names, context.temp_allocator) or_return
	return factanal(rows, factors, options, allocator)
}

// ---------------------------------------------------------------------------

@(private = "file")
_Fa :: struct {
	r:    []f64, // correlation matrix p x p
	p, k: int,
	m:    la.Matrix(f64), // work for the eigen problem
}

// F(ψ) and, with g != nil, its gradient diag(Λ Λᵀ + Ψ - R) / ψ²; with
// load != nil also the loadings (p x k)
@(private = "file")
_fa_eval :: proc(fa: ^_Fa, psi: []f64, g: []f64 = nil, load: []f64 = nil) -> (f: f64, ok: bool) {
	p, k := fa.p, fa.k
	for i in 0 ..< p {
		for j in 0 ..< p {fa.m.data[i * p + j] = fa.r[i * p + j] / math.sqrt(psi[i] * psi[j])}
	}
	ev, vm := la.eigh(&fa.m, .Descending, context.temp_allocator) or_return
	for j in k ..< p {
		if !(ev[j] > 0) {return math.inf_f64(1), true}
		f += ev[j] - math.ln(ev[j])
	}
	f -= f64(p - k)
	if g == nil && load == nil {return f, true}
	lo := load if load != nil else make([]f64, p * k, context.temp_allocator)
	for i in 0 ..< p {
		for j in 0 ..< k {
			lo[i * k + j] = math.sqrt(psi[i]) * vm.data[i * p + j] * math.sqrt(max(ev[j] - 1, 0))
		}
	}
	if g != nil {
		for i in 0 ..< p {
			t := 0.0
			for j in 0 ..< k {t += lo[i * k + j] * lo[i * k + j]}
			g[i] = (t + psi[i] - fa.r[i * p + i]) / (psi[i] * psi[i])
		}
	}
	return f, true
}

@(private = "file")
_factanal_fit :: proc(
	s: []f64,
	p, k, n: int,
	options: Factanal_Options,
	allocator: mem.Allocator,
) -> (
	res: Factanal_Result,
	ok: bool,
) {
	dof := 0.5 * f64((p - k) * (p - k) - p - k)
	if k < 1 || p < 1 || dof < 0 {return}
	lower := options.lower if options.lower != 0 else 0.005
	if !(lower > 0 && lower < 1) {return}
	if options.start != nil && len(options.start) != p {return}
	// correlation matrix and the start
	r := make([]f64, p * p, context.temp_allocator)
	for i in 0 ..< p {
		for j in 0 ..< p {r[i * p + j] = s[i * p + j] / math.sqrt(s[i * p + i] * s[j * p + j])}
		r[i * p + i] = 1
	}
	psi := make([]f64, p, context.temp_allocator)
	if options.start != nil {
		for v, i in options.start {
			if !(v > 0) || math.is_inf(v) {return}
			psi[i] = v
		}
	} else {
		l := make([]f64, p * p, context.temp_allocator)
		copy(l, r)
		if !la.chol_factor(l, p, 1e-12) {return}
		inv := make([]f64, p * p, context.temp_allocator)
		la.chol_inverse(l, p, inv)
		for i in 0 ..< p {psi[i] = (1 - 0.5 * f64(k) / f64(p)) / inv[i * p + i]}
	}
	for &v in psi {v = clamp(v, lower, 1)}

	fa := _Fa {
		r = r,
		p = p,
		k = k,
		m = la.matrix_new(f64, p, p, context.temp_allocator),
	}
	res.iterations, res.converged = _fa_newton(&fa, psi, lower) or_return
	load := make([]f64, p * k, context.temp_allocator)
	res.objective = _fa_eval(&fa, psi, nil, load) or_return
	// the eigenvectors' signs are arbitrary: each unrotated column sums positive
	for j in 0 ..< k {
		t := 0.0
		for i in 0 ..< p {t += load[i * k + j]}
		if t < 0 {for i in 0 ..< p {load[i * k + j] = -load[i * k + j]}}
	}

	res.n_vars, res.n_factors, res.n_obs, res.dof = p, k, n, dof
	nan := math.nan_f64()
	res.statistic, res.p_value = nan, nan
	res.rmsea, res.rmsea_low, res.rmsea_high, res.tli, res.cfi, res.bic =
		nan, nan, nan, nan, nan, nan
	res.null_statistic, res.null_dof = nan, 0.5 * f64(p * (p - 1))
	if n > 0 && dof > 0 {
		res.statistic = (f64(n) - 1 - f64(2 * p + 5) / 6 - 2 * f64(k) / 3) * res.objective
		res.p_value = chi_squared_sf(Chi_Squared{df = dof}, res.statistic)
		_factanal_fit_indices(&res, r, n)
	}
	res.uniquenesses = make([]f64, p, allocator)
	copy(res.uniquenesses, psi)

	rot := make([]f64, k * k, context.temp_allocator)
	phi: []f64
	if !options.no_rotation && k > 1 {
		rr := rotate_loadings(load, k, options.rotation, context.temp_allocator) or_return
		copy(load, rr.loadings)
		copy(rot, rr.rotation)
		if options.rotation.method == .Promax {phi = rr.phi}
	} else {
		for i in 0 ..< k {rot[i * k + i] = 1}
	}
	// R's sortLoadings: columns by decreasing sum of squares, sums positive
	order := make([]int, k, context.temp_allocator)
	ssq := make([]f64, k, context.temp_allocator)
	sgn := make([]f64, k, context.temp_allocator)
	for j in 0 ..< k {
		order[j] = j
		for i in 0 ..< p {ssq[j] += load[i * k + j] * load[i * k + j]}
	}
	for a in 1 ..< k {
		for b := a; b > 0 && ssq[order[b]] > ssq[order[b - 1]]; b -= 1 {
			order[b], order[b - 1] = order[b - 1], order[b]
		}
	}
	for j in 0 ..< k {
		t := 0.0
		for i in 0 ..< p {t += load[i * k + order[j]]}
		sgn[j] = -1 if t < 0 else 1
	}
	res.loadings = make([]f64, p * k, allocator)
	for i in 0 ..< p {for j in 0 ..< k {res.loadings[i * k + j] = sgn[j] * load[i * k + order[j]]}}
	if !options.no_rotation && k > 1 {
		res.rotation = make([]f64, k * k, allocator)
		for i in 0 ..< k {for j in 0 ..< k {res.rotation[i * k + j] = sgn[j] * rot[i * k + order[j]]}}
	}
	if phi != nil {
		res.phi = make([]f64, k * k, allocator)
		for i in 0 ..< k {
			for j in 0 ..< k {res.phi[i * k + j] = sgn[i] * sgn[j] * phi[order[i] * k + order[j]]}
		}
	}
	return res, true
}

// RMSEA with its 90% interval, TLI, CFI and BIC from Bartlett's χ² and
// that of the null model (uncorrelated variables, Bartlett's multiplier
// without the factor term), as psych's fa reports them.
@(private = "file")
_factanal_fit_indices :: proc(res: ^Factanal_Result, r: []f64, n: int) {
	p := res.n_vars
	l := make([]f64, p * p, context.temp_allocator)
	copy(l, r)
	if !la.chol_factor(l, p, 1e-12) {return}
	logdet := 0.0
	for i in 0 ..< p {logdet += 2 * math.ln(l[i * p + i])}
	chi, dof := res.statistic, res.dof
	chi0, dof0 := -(f64(n) - 1 - f64(2 * p + 5) / 6) * logdet, res.null_dof
	res.null_statistic = chi0
	scale := dof * f64(n - 1)
	res.rmsea = math.sqrt(max(chi - dof, 0) / scale)
	res.rmsea_low = math.sqrt(_ncx2_ncp(chi, dof, 0.05, true) / scale)
	res.rmsea_high = math.sqrt(_ncx2_ncp(chi, dof, 0.05, false) / scale)
	res.tli = (chi0 / dof0 - chi / dof) / (chi0 / dof0 - 1)
	d := max(chi - dof, 0)
	d0 := max(chi0 - dof0, d)
	res.cfi = 1 - d / d0 if d0 > 0 else 1
	res.bic = chi - dof * math.ln(f64(n))
}

// Projected Newton on lower <= ψ <= 1 (Bertsekas 1982): uniquenesses
// within ε of a bound with the gradient pushing outwards (ε the size of
// the projected gradient step) take a diagonally scaled gradient step and
// so reach the bound; the others a Newton step with a central-difference
// Hessian of the analytic gradient (a scaled gradient step when it is not
// positive definite); Armijo backtracking along the projection arc, and
// once F no longer resolves the decrease, full steps that halve the
// projected gradient. Stops when the projected gradient is below 1e-11.
@(private = "file")
_fa_newton :: proc(
	fa: ^_Fa,
	psi: []f64,
	lower: f64,
) -> (
	iterations: int,
	converged: bool,
	ok: bool,
) {
	p := fa.p
	g := make([]f64, p, context.temp_allocator)
	gp := make([]f64, p, context.temp_allocator)
	gm := make([]f64, p, context.temp_allocator)
	free := make([dynamic]int, 0, p, context.temp_allocator)
	act := make([]bool, p, context.temp_allocator)
	h := make([]f64, p * p, context.temp_allocator)
	hf := make([]f64, p * p, context.temp_allocator)
	rhs := make([]f64, p, context.temp_allocator)
	d := make([]f64, p, context.temp_allocator)
	trial := make([]f64, p, context.temp_allocator)
	work := make([]f64, p, context.temp_allocator)
	f := _fa_eval(fa, psi, g) or_return
	if math.is_inf(f) {return}
	pg := math.inf_f64(1)
	for it in 1 ..= 200 {
		iterations = it
		// projected gradient and the ε-active set
		pg = 0
		for i in 0 ..< p {pg = max(pg, abs(clamp(psi[i] - g[i], lower, 1) - psi[i]))}
		if pg <= 1e-11 {return it, true, true}
		eps_b := min(pg, 0.1 * (1 - lower))
		clear(&free)
		for i in 0 ..< p {
			act[i] = (psi[i] <= lower + eps_b && g[i] > 0) || (psi[i] >= 1 - eps_b && g[i] < 0)
			if !act[i] {append(&free, i)}
		}
		// difference Hessian (all coordinates: the diagonal scales the active steps)
		copy(work, psi)
		for a in 0 ..< p {
			hs := 1e-5 * psi[a]
			work[a] = psi[a] + hs
			_fa_eval(fa, work, gp) or_return
			work[a] = psi[a] - hs
			_fa_eval(fa, work, gm) or_return
			work[a] = psi[a]
			for b in 0 ..< p {h[b * p + a] = (gp[b] - gm[b]) / (2 * hs)}
		}
		for i in 0 ..< p {
			hd := (h[i * p + i] + h[i * p + i]) / 2
			d[i] = -g[i] / hd if hd > 0 else -g[i] * psi[i] * psi[i]
		}
		nf := len(free)
		for a, ai in free {
			for b, bi in free {hf[ai * nf + bi] = (h[a * p + b] + h[b * p + a]) / 2}
			rhs[ai] = -g[a]
		}
		if nf > 0 && la.chol_factor(hf[:nf * nf], nf, 1e-14) {
			la.chol_solve(hf[:nf * nf], nf, rhs[:nf])
			for a, ai in free {d[a] = rhs[ai]}
		}
		// Armijo along the projection arc
		t := 1.0
		improved := false
		ft: f64
		for _ in 0 ..< 60 {
			dec := 0.0
			for i in 0 ..< p {
				trial[i] = clamp(psi[i] + t * d[i], lower, 1)
				dec += g[i] * (trial[i] - psi[i])
			}
			ft = _fa_eval(fa, trial, nil) or_return
			if ft <= f + 1e-4 * dec && ft < f {
				improved = true
				break
			}
			t /= 2
		}
		if !improved {
			// near the minimum the decrease of F is below its rounding: take the
			// full step while it still shrinks the projected gradient
			for i in 0 ..< p {trial[i] = clamp(psi[i] + d[i], lower, 1)}
			ft = _fa_eval(fa, trial, gp) or_return
			pg_new := 0.0
			for i in 0 ..< p {pg_new = max(pg_new, abs(clamp(trial[i] - gp[i], lower, 1) - trial[i]))}
			if !(pg_new < 0.5 * pg) {return it, pg <= 1e-7, true}
		}
		copy(psi, trial)
		f = _fa_eval(fa, psi, g) or_return
	}
	return 200, pg <= 1e-7, true
}

// regression or Bartlett scores (R's factanal) from the standardised
// data z (n x p)
@(private = "file")
_factanal_scores :: proc(
	r: ^Factanal_Result,
	s, sd, z: []f64,
	n: int,
	kind: Factor_Scores,
	allocator: mem.Allocator,
) -> []f64 {
	p, k := r.n_vars, r.n_factors
	lam := r.loadings
	wgt := make([]f64, p * k, context.temp_allocator) // scores = z · wgt
	switch kind {
	case .None:
		return nil
	case .Regression:
		c := make([]f64, p * p, context.temp_allocator)
		for i in 0 ..< p {for j in 0 ..< p {c[i * p + j] = s[i * p + j] / (sd[i] * sd[j])}}
		la.chol_factor(c, p)
		col := make([]f64, p, context.temp_allocator)
		for j in 0 ..< k {
			for i in 0 ..< p {col[i] = lam[i * k + j]}
			la.chol_solve(c, p, col)
			for i in 0 ..< p {wgt[i * k + j] = col[i]}
		}
		if r.phi != nil {
			t := make([]f64, p * k, context.temp_allocator)
			_matmul(wgt, r.phi, t, p, k, k)
			copy(wgt, t)
		}
	case .Bartlett:
		// wgt = Ψ⁻¹ Λ (Λᵀ Ψ⁻¹ Λ)⁻¹
		a := make([]f64, k * k, context.temp_allocator)
		for i in 0 ..< k {
			for j in 0 ..< k {
				t := 0.0
				for v in 0 ..< p {t += lam[v * k + i] * lam[v * k + j] / r.uniquenesses[v]}
				a[i * k + j] = t
			}
		}
		la.chol_factor(a, k)
		ai := make([]f64, k * k, context.temp_allocator)
		la.chol_inverse(a, k, ai)
		for v in 0 ..< p {
			for j in 0 ..< k {
				t := 0.0
				for i in 0 ..< k {t += lam[v * k + i] * ai[i * k + j]}
				wgt[v * k + j] = t / r.uniquenesses[v]
			}
		}
	}
	sc := make([]f64, n * k, allocator)
	_matmul(z, wgt, sc, n, p, k)
	return sc
}
