package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:mem"

// Principal component analysis as in R's prcomp (princomp with
// population): the singular value decomposition X = U D Vᵀ of the centred,
// optionally standardised n x p data gives the loadings V (R's rotation),
// the scores X V (R's x) and the standard deviations of the components
// d / sqrt(n - 1). pca_from_cov starts from a covariance or correlation
// matrix instead (princomp's covmat). The sign of a component is
// arbitrary; here the largest-magnitude loading of each component is
// positive (R's signs come from LAPACK and may be flipped).
//
// analytics' pca_dataframe / pca_from_cov are the lighter tools for
// finance pipelines (sklearn's components_ and explained_variance_); this
// one adds scaling, scores, rank truncation and the variance summary.

Pca_Options :: struct {
	scale:      bool, // divide each variable by its standard deviation: the PCA of the correlation matrix (R's scale. = TRUE, princomp's cor = TRUE)
	no_center:  bool, // don't subtract the means (R's center = FALSE); scale then divides by the root mean square
	population: bool, // divisor n instead of n - 1 for sdev and scale (princomp)
	rank:       int, // keep only the first rank components in loadings and scores (0 = all; R's rank.)
	tol:        f64, // also drop components with sdev <= tol · sdev[0] from loadings and scores (R's tol; 0 = keep all)
}

Pca_Result :: struct {
	sdev:         []f64, // standard deviations of all min(n, p) components, decreasing (R's sdev)
	proportion:   []f64, // share of the total variance per component (summary's "Proportion of Variance")
	cumulative:   []f64, // the running sum of proportion (for a scree plot)
	loadings:     []f64, // p x k row-major: column j is component j (R's rotation)
	scores:       []f64, // n x k row-major (R's x); nil from pca_from_cov
	center:       []f64, // the subtracted means (nil with no_center and from pca_from_cov)
	scale:        []f64, // the divisors (nil without scale)
	n_obs:        int, // rows used (0 from pca_from_cov)
	n_vars:       int, // p
	n_components: int, // k, the columns of loadings and scores
}

pca_destroy :: proc(r: ^Pca_Result, allocator := context.allocator) {
	delete(r.sdev, allocator)
	delete(r.proportion, allocator)
	delete(r.cumulative, allocator)
	delete(r.loadings, allocator)
	delete(r.scores, allocator)
	delete(r.center, allocator)
	delete(r.scale, allocator)
	r^ = {}
}

// PCA of the rows of x (n observations of p variables, all finite). ok is
// false for fewer than 2 rows, ragged or non-finite rows, a constant
// column with scale (R: "cannot rescale a constant/zero column"), or a
// negative rank or tol.
pca :: proc(
	x: [][]f64,
	options := Pca_Options{},
	allocator := context.allocator,
) -> (
	res: Pca_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	n := len(x)
	if n < 2 || options.rank < 0 || !(options.tol >= 0) || math.is_inf(options.tol) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	div := f64(n) if options.population else f64(n - 1)

	center := make([]f64, p, context.temp_allocator)
	if !options.no_center {
		// mean refined by the mean of the residuals
		for row in x {for j in 0 ..< p {center[j] += row[j]}}
		for j in 0 ..< p {center[j] /= f64(n)}
		r := make([]f64, p, context.temp_allocator)
		for row in x {for j in 0 ..< p {r[j] += row[j] - center[j]}}
		for j in 0 ..< p {center[j] += r[j] / f64(n)}
	}
	a := make([]f64, n * p, context.temp_allocator)
	for row, i in x {for j in 0 ..< p {a[i * p + j] = row[j] - center[j]}}
	scale: []f64
	if options.scale {
		scale = make([]f64, p, context.temp_allocator)
		for j in 0 ..< p {
			ss := 0.0
			for i in 0 ..< n {ss += a[i * p + j] * a[i * p + j]}
			scale[j] = math.sqrt(ss / div)
			if !(scale[j] > 0) {return}
		}
		for i in 0 ..< n {for j in 0 ..< p {a[i * p + j] /= scale[j]}}
	}

	// loadings p x m, m = min(n, p)
	m := min(n, p)
	s, vecs := _svd_right(a, n, p)
	_pca_orient(vecs, p, m)

	sdev := make([]f64, m, context.temp_allocator)
	for j in 0 ..< m {sdev[j] = s[j] / math.sqrt(div)}
	k := _pca_keep(sdev, options.rank, options.tol)

	res = _pca_new(sdev, vecs, p, m, k, allocator)
	res.n_obs = n
	res.scores = make([]f64, n * k, allocator)
	for i in 0 ..< n {
		for c in 0 ..< k {
			t := 0.0
			for j in 0 ..< p {t += a[i * p + j] * res.loadings[j * k + c]}
			res.scores[i * k + c] = t
		}
	}
	if !options.no_center {
		res.center = make([]f64, p, allocator)
		copy(res.center, center)
	}
	if options.scale {
		res.scale = make([]f64, p, allocator)
		copy(res.scale, scale)
	}
	return res, true
}

// PCA from a p x p covariance matrix (princomp(covmat = )), or from the
// correlation matrix it implies with options.scale (then res.scale holds
// the standard deviations sqrt(cov_ii)). The eigenvalues are the component
// variances. No scores and no center; pca_predict then only scales and
// rotates. no_center and population are ignored. ok is false for a
// non-square, non-symmetric or non-finite matrix, a zero variance with
// scale, or an eigenvalue below -10 eps · the largest (princomp: "not
// non-negative definite"); smaller negative ones count as 0.
pca_from_cov :: proc(
	cov: [][]f64,
	options := Pca_Options{},
	allocator := context.allocator,
) -> (
	res: Pca_Result,
	ok: bool,
) {
	p := _mv_columns(cov) or_return
	if len(cov) != p ||
	   options.rank < 0 ||
	   !(options.tol >= 0) ||
	   math.is_inf(options.tol) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	am := la.matrix_new(f64, p, p, context.temp_allocator)
	for i in 0 ..< p {for j in 0 ..< p {am.data[i * p + j] = cov[i][j]}}
	scale: []f64
	if options.scale {
		scale = make([]f64, p, context.temp_allocator)
		for i in 0 ..< p {
			if !(cov[i][i] > 0) {return}
			scale[i] = math.sqrt(cov[i][i])
		}
		for i in 0 ..< p {for j in 0 ..< p {am.data[i * p + j] /= scale[i] * scale[j]}}
		for i in 0 ..< p {am.data[i * p + i] = 1}
	}
	ev, vm := la.eigh(&am, .Descending, context.temp_allocator) or_return
	if ev[0] < 0 || ev[p - 1] < -10 * 2.220446049250313e-16 * abs(ev[0]) {return}
	sdev := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {sdev[j] = math.sqrt(max(ev[j], 0))}
	_pca_orient(vm.data, p, p)
	k := _pca_keep(sdev, options.rank, options.tol)
	res = _pca_new(sdev, vm.data, p, p, k, allocator)
	if options.scale {
		res.scale = make([]f64, p, allocator)
		copy(res.scale, scale)
	}
	return res, true
}

// pca on numeric DataFrame columns (all Int, Float and Bool columns when
// names is nil), leaving out rows with a null or NaN (R's na.omit).
pca_from_df :: proc(
	df: ^w.DataFrame,
	names: []string = nil,
	options := Pca_Options{},
	allocator := context.allocator,
) -> (
	res: Pca_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	rows, _ := _df_complete_rows(df, names, context.temp_allocator) or_return
	return pca(rows, options, allocator)
}

// Scores of new observations (R's predict.prcomp): (x - center) / scale
// times the loadings, n x k row-major. ok is false for rows that are not
// n_vars long or not finite.
pca_predict :: proc(
	r: ^Pca_Result,
	newdata: [][]f64,
	allocator := context.allocator,
) -> (
	scores: []f64,
	ok: bool,
) {
	p, k := r.n_vars, r.n_components
	if p == 0 {return}
	for row in newdata {if len(row) != p || !_all_finite(row) {return}}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	z := make([]f64, p, context.temp_allocator)
	scores = make([]f64, len(newdata) * k, allocator)
	for row, i in newdata {
		for j in 0 ..< p {
			z[j] = row[j]
			if r.center != nil {z[j] -= r.center[j]}
			if r.scale != nil {z[j] /= r.scale[j]}
		}
		for c in 0 ..< k {
			t := 0.0
			for j in 0 ..< p {t += z[j] * r.loadings[j * k + c]}
			scores[i * k + c] = t
		}
	}
	return scores, true
}

// ---------------------------------------------------------------------------

// sdev, the variance shares and the first k of the m columns of vecs
// (p x m row-major) as loadings
@(private = "file")
_pca_new :: proc(sdev, vecs: []f64, p, m, k: int, allocator: mem.Allocator) -> (res: Pca_Result) {
	nc := len(sdev)
	res.sdev = make([]f64, nc, allocator)
	res.proportion = make([]f64, nc, allocator)
	res.cumulative = make([]f64, nc, allocator)
	copy(res.sdev, sdev)
	total := 0.0
	for v in sdev {total += v * v}
	run := 0.0
	for v, j in sdev {
		res.proportion[j] = v * v / total if total > 0 else math.nan_f64()
		run += v * v
		res.cumulative[j] = run / total if total > 0 else math.nan_f64()
	}
	res.loadings = make([]f64, p * k, allocator)
	for i in 0 ..< p {for c in 0 ..< k {res.loadings[i * k + c] = vecs[i * m + c]}}
	res.n_vars = p
	res.n_components = k
	return
}

// the number of components kept by rank and tol (R's prcomp)
@(private = "file")
_pca_keep :: proc(sdev: []f64, rank: int, tol: f64) -> int {
	k := len(sdev)
	if rank > 0 {k = min(k, rank)}
	if tol > 0 {
		kept := 0
		for v in sdev {if v > tol * sdev[0] {kept += 1}}
		k = min(k, kept)
	}
	return k
}

// Singular values (min(m, n), decreasing) and right singular vectors
// (n x min(m, n) row-major) of the row-major m x n matrix a (not
// modified), by one-sided Jacobi on a (m >= n) or on aᵀ (m < n), the
// columns of numerically null singular values then completed to an
// orthonormal set. Temp allocator.
@(private)
_svd_right :: proc(a: []f64, m, n: int) -> (s, v: []f64) {
	k := min(m, n)
	s = make([]f64, max(m, n), context.temp_allocator)
	v = make([]f64, n * k, context.temp_allocator)
	if m >= n {
		u := make([]f64, m * n, context.temp_allocator)
		copy(u, a[:m * n])
		la.svd_jacobi_inplace(u, m, n, v, s[:n])
	} else {
		at := make([]f64, n * m, context.temp_allocator)
		for i in 0 ..< m {for j in 0 ..< n {at[j * m + i] = a[i * n + j]}}
		vm := make([]f64, m * m, context.temp_allocator)
		la.svd_jacobi_inplace(at, n, m, vm, s[:m])
		copy(v, at)
		_pca_complete(v, n, m, s[:m])
	}
	return s[:k], v
}

// For n < p the loadings are the left singular vectors of the data's
// transpose, whose columns for numerically null singular values the
// one-sided Jacobi SVD leaves unnormalised: replace them by an orthonormal
// completion (Gram-Schmidt on the unit vectors).
@(private = "file")
_pca_complete :: proc(vecs: []f64, p, m: int, s: []f64) {
	null_tol := 1e-13 * s[0] if s[0] > 0 else 0
	cand := 0
	for j in 0 ..< m {
		if s[j] > null_tol {continue}
		for cand < p {
			e := cand
			cand += 1
			for i in 0 ..< p {vecs[i * m + j] = 1 if i == e else 0}
			for pass in 0 ..< 2 {
				_ = pass
				for c in 0 ..< m {
					if c == j || (s[c] <= null_tol && c > j) {continue}
					d := 0.0
					for i in 0 ..< p {d += vecs[i * m + c] * vecs[i * m + j]}
					for i in 0 ..< p {vecs[i * m + j] -= d * vecs[i * m + c]}
				}
			}
			nrm := 0.0
			for i in 0 ..< p {nrm += vecs[i * m + j] * vecs[i * m + j]}
			if nrm > 1e-2 {
				nrm = math.sqrt(nrm)
				for i in 0 ..< p {vecs[i * m + j] /= nrm}
				break
			}
		}
	}
}

// each column's largest-magnitude entry positive (the first of ties)
@(private)
_pca_orient :: proc(vecs: []f64, p, m: int) {
	for c in 0 ..< m {
		big := 0
		for i in 1 ..< p {if abs(vecs[i * m + c]) > abs(vecs[big * m + c]) {big = i}}
		if vecs[big * m + c] < 0 {for i in 0 ..< p {vecs[i * m + c] = -vecs[i * m + c]}}
	}
}
