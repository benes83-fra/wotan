package wotan_linalg

import "core:math"

// Least squares by Givens rotations, one row at a time: after rows x_i, y_i
// the upper triangular R (k x k, row-major) and z = Qᵀy satisfy
// XᵀX = RᵀR and Xᵀy = Rᵀz, and rss is the residual sum of squares of the
// rows so far, exact for every prefix (compensated sum). Nothing squares
// the condition number of X, unlike the normal equations. A row that meets
// an empty pivot fills it, so R is singular until k independent rows.
Givens_Lsq :: struct {
	R, z, row: []f64,
	k:         int,
	rss, comp: f64, // the residual sum of squares and its compensation; use givens_lsq_rss
}

givens_lsq_init :: proc(k: int, allocator := context.allocator) -> Givens_Lsq {
	return {
		R = make([]f64, k * k, allocator),
		z = make([]f64, k, allocator),
		row = make([]f64, k, allocator),
		k = k,
	}
}

givens_lsq_destroy :: proc(g: ^Givens_Lsq, allocator := context.allocator) {
	delete(g.R, allocator)
	delete(g.z, allocator)
	delete(g.row, allocator)
	g^ = {}
}

// Adds the row x (k values) with response y
givens_lsq_add :: proc(g: ^Givens_Lsq, x: []f64, y: f64) {
	k, R, z, row := g.k, g.R, g.z, g.row
	copy(row, x)
	yt := y
	for c in 0 ..< k {
		if row[c] == 0 {continue}
		r := R[c * k + c]
		if r == 0 {
			// an empty pivot takes the row: no residual
			for j in c ..< k {R[c * k + j] = row[j]}
			z[c] = yt
			yt = 0
			break
		}
		hyp := math.hypot(r, row[c])
		cs, sn := r / hyp, row[c] / hyp
		for j in c ..< k {
			a, b := R[c * k + j], row[j]
			R[c * k + j] = cs * a + sn * b
			row[j] = -sn * a + cs * b
		}
		a, b := z[c], yt
		z[c] = cs * a + sn * b
		yt = -sn * a + cs * b
	}
	// what is left of y once the row is rotated in is a residual (Neumaier sum)
	v := yt * yt
	t := g.rss + v
	if abs(g.rss) >= abs(v) {g.comp += (g.rss - t) + v} else {g.comp += (v - t) + g.rss}
	g.rss = t
}

// The residual sum of squares of the rows added so far
givens_lsq_rss :: proc(g: Givens_Lsq) -> f64 {
	return g.rss + g.comp
}

// The coefficients R⁻¹ z into beta (k); false when R is singular
givens_lsq_solve :: proc(g: Givens_Lsq, beta: []f64) -> bool {
	k := g.k
	for c := k - 1; c >= 0; c -= 1 {
		d := g.R[c * k + c]
		if d == 0 {return false}
		v := g.z[c]
		for j in c + 1 ..< k {v -= g.R[c * k + j] * beta[j]}
		beta[c] = v / d
	}
	return true
}
