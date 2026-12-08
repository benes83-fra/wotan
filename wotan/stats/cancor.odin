package stats

import w "../core"
import la "../linalg"
import "core:math"

// Canonical correlation analysis (R's cancor): the centred x (n x p) and
// y (n x q) are reduced by pivoted QR (R's tolerance 1e-7; aliased columns
// get zero coefficients), and the singular value decomposition of
// Q_xᵀ Q_y gives the canonical correlations and, by back substitution,
// the coefficients. As in R, the canonical variates x·xcoef have unit sum
// of squares (variance 1 / (n - 1)): multiply the coefficients by
// sqrt(n - 1) for unit variance. Only the min(rank x, rank y) canonical
// pairs are returned (R also pads xcoef / ycoef with an arbitrary
// completion). Signs: the largest-magnitude x coefficient of each pair is
// positive (R's come from LAPACK).
//
// The sequential tests that the correlations from the j-th on are all
// zero use Wilks' lambda Π_{i>=j} (1 - r_i²) with Bartlett's χ² and Rao's
// F (SAS's CANCORR, statsmodels' CanCorr.corr_test, CCP's p.asym).

Cancor_Options :: struct {
	no_xcenter: bool, // don't centre x (R's xcenter = FALSE)
	no_ycenter: bool,
}

Cancor_Test :: struct {
	wilks:        f64, // Π_{i>=j} (1 - r_i²)
	chi_square:   f64, // Bartlett: -(n - 1 - (p + q + 1) / 2) log wilks
	df:           f64, // (p - j)(q - j), p and q the ranks
	p_chi_square: f64,
	f:            f64, // Rao's F approximation
	df1, df2:     f64,
	p_f:          f64,
}

Cancor_Result :: struct {
	cor:         []f64, // canonical correlations, decreasing (m = min(rank x, rank y))
	xcoef:       []f64, // p x m row-major (R's xcoef, first m columns)
	ycoef:       []f64, // q x m row-major
	xcenter:     []f64, // means subtracted (zeros with no_xcenter)
	ycenter:     []f64,
	x_structure: []f64, // p x m: correlation of each x variable with each x canonical variate
	y_structure: []f64, // q x m
	tests:       []Cancor_Test, // m sequential tests, tests[j]: correlations j .. m-1 are zero
	n_obs:       int,
	x_rank:      int,
	y_rank:      int,
}

cancor_destroy :: proc(r: ^Cancor_Result, allocator := context.allocator) {
	delete(r.cor, allocator)
	delete(r.xcoef, allocator)
	delete(r.ycoef, allocator)
	delete(r.xcenter, allocator)
	delete(r.ycenter, allocator)
	delete(r.x_structure, allocator)
	delete(r.y_structure, allocator)
	delete(r.tests, allocator)
	r^ = {}
}

// Canonical correlations of the rows of x and y (the same observations).
// ok is false for ragged or non-finite rows, different row counts, fewer
// than 2 rows, or a block of rank 0.
cancor :: proc(
	x, y: [][]f64,
	options := Cancor_Options{},
	allocator := context.allocator,
) -> (
	res: Cancor_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	q := _mv_columns(y) or_return
	n := len(x)
	if len(y) != n || n < 2 {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ax, cx := _cc_block(x, n, p, options.no_xcenter)
	ay, cy := _cc_block(y, n, q, options.no_ycenter)
	// keep the centred blocks for the structure correlations
	xc := make([]f64, n * p, context.temp_allocator)
	yc := make([]f64, n * q, context.temp_allocator)
	copy(xc, ax)
	copy(yc, ay)
	qx := make([]f64, p, context.temp_allocator)
	qy := make([]f64, q, context.temp_allocator)
	px := make([]int, p, context.temp_allocator)
	py := make([]int, q, context.temp_allocator)
	dx, _ := la.qr_factor(ax, n, p, qx, .Skip, 1e-14, px)
	dy, _ := la.qr_factor(ay, n, q, qy, .Skip, 1e-14, py)
	if dx == 0 || dy == 0 {return}
	// explicit Q_x (n x dx) and Q_y, column-major
	ux := _cc_q(ax, n, dx, qx, px)
	uy := _cc_q(ay, n, dy, qy, py)
	// M = Q_xᵀ Q_y, SVD with rows >= columns
	m := min(dx, dy)
	big, small := max(dx, dy), m
	mm := make([]f64, big * small, context.temp_allocator)
	for a in 0 ..< dx {
		for b in 0 ..< dy {
			t := la.dot_simd(ux[a * n:(a + 1) * n], uy[b * n:(b + 1) * n])
			if dx >= dy {mm[a * small + b] = t} else {mm[b * small + a] = t}
		}
	}
	vv := make([]f64, small * small, context.temp_allocator)
	sv := make([]f64, small, context.temp_allocator)
	la.svd_jacobi_inplace(mm, big, small, vv, sv)
	// singular vectors: x side (dx x m) and y side (dy x m)
	sx := make([]f64, dx * m, context.temp_allocator)
	sy := make([]f64, dy * m, context.temp_allocator)
	for j in 0 ..< m {
		if dx >= dy {
			for a in 0 ..< dx {sx[a * m + j] = mm[a * small + j]}
			for b in 0 ..< dy {sy[b * m + j] = vv[b * small + j]}
		} else {
			for a in 0 ..< dx {sx[a * m + j] = vv[a * small + j]}
			for b in 0 ..< dy {sy[b * m + j] = mm[b * small + j]}
		}
	}
	res.cor = make([]f64, m, allocator)
	for j in 0 ..< m {res.cor[j] = min(sv[j], 1)}
	res.xcoef = _cc_coef(ax, n, p, dx, px, sx, m, allocator)
	res.ycoef = _cc_coef(ay, n, q, dy, py, sy, m, allocator)
	for j in 0 ..< m {
		big_i := 0
		for i in 1 ..< p {if abs(res.xcoef[i * m + j]) > abs(res.xcoef[big_i * m + j]) {big_i = i}}
		if res.xcoef[big_i * m + j] < 0 {
			for i in 0 ..< p {res.xcoef[i * m + j] = -res.xcoef[i * m + j]}
			for i in 0 ..< q {res.ycoef[i * m + j] = -res.ycoef[i * m + j]}
		}
	}
	res.xcenter = make([]f64, p, allocator)
	res.ycenter = make([]f64, q, allocator)
	copy(res.xcenter, cx)
	copy(res.ycenter, cy)
	res.x_structure = _cc_structure(xc, n, p, res.xcoef, m, allocator)
	res.y_structure = _cc_structure(yc, n, q, res.ycoef, m, allocator)
	res.n_obs, res.x_rank, res.y_rank = n, dx, dy

	res.tests = make([]Cancor_Test, m, allocator)
	nf, pf, qf := f64(n), f64(dx), f64(dy)
	for j in 0 ..< m {
		t := &res.tests[j]
		lam := 1.0
		for i in j ..< m {lam *= 1 - res.cor[i] * res.cor[i]}
		t.wilks = lam
		pj, qj := pf - f64(j), qf - f64(j)
		t.df = pj * qj
		t.chi_square = -(nf - 1 - (pf + qf + 1) / 2) * math.ln(lam)
		t.p_chi_square = chi_squared_sf(Chi_Squared{df = t.df}, t.chi_square)
		de := pj * pj + qj * qj - 5
		s := math.sqrt((pj * pj * qj * qj - 4) / de) if de > 0 else 1
		t.df1 = t.df
		t.df2 = (nf - 1.5 - (pf + qf) / 2) * s - t.df / 2 + 1
		ls := math.pow(lam, 1 / s)
		t.f = (1 - ls) / ls * t.df2 / t.df1
		t.p_f = fisher_f_sf(Fisher_F{d1 = t.df1, d2 = t.df2}, t.f)
	}
	return res, true
}

// cancor on two sets of numeric DataFrame columns, leaving out rows with a
// null or NaN in any of them.
cancor_from_df :: proc(
	df: ^w.DataFrame,
	x_names, y_names: []string,
	options := Cancor_Options{},
	allocator := context.allocator,
) -> (
	res: Cancor_Result,
	ok: bool,
) {
	if len(x_names) == 0 || len(y_names) == 0 {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	all := make([]string, len(x_names) + len(y_names), context.temp_allocator)
	copy(all, x_names)
	copy(all[len(x_names):], y_names)
	rows, _ := _df_complete_rows(df, all, context.temp_allocator) or_return
	px := len(x_names)
	x := make([][]f64, len(rows), context.temp_allocator)
	y := make([][]f64, len(rows), context.temp_allocator)
	for r, i in rows {
		x[i] = r[:px]
		y[i] = r[px:]
	}
	return cancor(x, y, options, allocator)
}

// ---------------------------------------------------------------------------

// the block centred (means refined), column-major n x p, and its means
@(private = "file")
_cc_block :: proc(x: [][]f64, n, p: int, no_center: bool) -> (a, c: []f64) {
	c = make([]f64, p, context.temp_allocator)
	if !no_center {
		for row in x {for j in 0 ..< p {c[j] += row[j]}}
		for j in 0 ..< p {c[j] /= f64(n)}
		r := make([]f64, p, context.temp_allocator)
		for row in x {for j in 0 ..< p {r[j] += row[j] - c[j]}}
		for j in 0 ..< p {c[j] += r[j] / f64(n)}
	}
	a = make([]f64, n * p, context.temp_allocator)
	for row, i in x {for j in 0 ..< p {a[j * n + i] = row[j] - c[j]}}
	return
}

// the first d columns of Q (column-major n x d) of qr_factor
@(private = "file")
_cc_q :: proc(a: []f64, n, d: int, qraux: []f64, cols: []int) -> []f64 {
	u := make([]f64, n * d, context.temp_allocator)
	for j in 0 ..< d {
		col := u[j * n:(j + 1) * n]
		col[j] = 1
		la.qr_qy(a, n, qraux, d, col, cols)
	}
	return u
}

// R⁻¹ times the singular vectors, rows in the original column order
// (zero for aliased columns), p x m row-major
@(private = "file")
_cc_coef :: proc(
	a: []f64,
	n, p, d: int,
	cols: []int,
	s: []f64,
	m: int,
	allocator := context.allocator,
) -> []f64 {
	out := make([]f64, p * m, allocator)
	y := make([]f64, d, context.temp_allocator)
	for j in 0 ..< m {
		for i in 0 ..< d {y[i] = s[i * m + j]}
		la.qr_r_solve(a, n, d, y, cols)
		for i in 0 ..< d {out[cols[i] * m + j] = y[i]}
	}
	return out
}

// correlation of each column of the centred block (column-major) with the
// canonical variates block · coef
@(private = "file")
_cc_structure :: proc(
	xc: []f64,
	n, p: int,
	coef: []f64,
	m: int,
	allocator := context.allocator,
) -> []f64 {
	out := make([]f64, p * m, allocator)
	u := make([]f64, n, context.temp_allocator)
	for j in 0 ..< m {
		for &v in u {v = 0}
		for i in 0 ..< p {
			if coef[i * m + j] != 0 {la.axpy_simd(coef[i * m + j], xc[i * n:(i + 1) * n], u)}
		}
		uu := la.dot_simd(u, u)
		for i in 0 ..< p {
			col := xc[i * n:(i + 1) * n]
			out[i * m + j] = la.dot_simd(col, u) / math.sqrt(la.dot_simd(col, col) * uu)
		}
	}
	return out
}
