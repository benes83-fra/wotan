package wotan_linalg

import "../util"
import "core:math"

// Slice kernels: the factorizations behind the Matrix procedures, working in
// place on caller buffers (no allocation unless noted) and returning ok
// instead of panicking. Square matrices are row-major n x n slices; the QR
// kernels take a column-major m x n slice (column j at a[j*m:][:m]), which
// keeps every reflection on contiguous memory for tall designs.

// ---------------------------------------------------------------------------
// Cholesky
// ---------------------------------------------------------------------------

// A = L Lᵀ in place: L in the lower triangle, the upper triangle zeroed.
// False (a left partly factored) unless every pivot d is positive and
// d > rel_tol * a_jj, the diagonal entry before factoring. From n =
// CHOL_BLOCKED_MIN on it works in blocks of CHOL_BLOCK columns, with the
// panels and the trailing updates spread over the threads (see
// _chol_blocked); below that, and within each diagonal block, column by
// column. The results do not depend on the number of threads.
chol_factor :: proc(a: []f64, n: int, rel_tol := 0.0) -> bool {
	if n >= CHOL_BLOCKED_MIN {return _chol_blocked(a, n, rel_tol)}
	for j in 0 ..< n {
		ajj := a[j * n + j]
		sum := ajj
		if j > 0 {
			row := a[j * n:j * n + j]
			sum -= dot_simd(row, row)
		}
		if !(sum > 0) || !(sum > rel_tol * abs(ajj)) {return false}
		d := math.sqrt(sum)
		a[j * n + j] = d
		for i in j + 1 ..< n {
			s := a[i * n + j]
			if j > 0 {s -= dot_simd(a[i * n:i * n + j], a[j * n:j * n + j])}
			a[i * n + j] = s / d
		}
	}
	for i in 0 ..< n {for j in i + 1 ..< n {a[i * n + j] = 0}}
	return true
}

// The size from which chol_factor and chol_inverse work in blocks and threads
CHOL_BLOCKED_MIN :: 256
// The columns of a block of the blocked Cholesky factorization
CHOL_BLOCK :: 128

// Right-looking blocked Cholesky: for each block of columns k ..< k + b,
// (1) the diagonal block column by column as chol_factor, (2) the panel
// below it, L21 = A21 L11⁻ᵀ, one row per task, (3) the trailing matrix,
// A22 -= L21 L21ᵀ (lower triangle), in strips of rows through
// matmul_nt_acc_simd. Every value is computed by one task in a fixed order.
@(private = "file")
_chol_blocked :: proc(a: []f64, n: int, rel_tol: f64) -> bool {
	ta := context.temp_allocator
	diag := make([]f64, n, ta)
	defer delete(diag, ta)
	for j in 0 ..< n {diag[j] = a[j * n + j]}
	Job :: struct {
		a:    []f64,
		n:    int,
		k, b: int,
	}
	panel :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		a, n, k, b := jb.a, jb.n, jb.k, jb.b
		for r in k + b + begin ..< k + b + end {
			x := a[r * n + k:][:b]
			for j in 0 ..< b {
				s := x[j]
				if j > 0 {s -= dot_simd(a[(k + j) * n + k:][:j], x[:j])}
				x[j] = s / a[(k + j) * n + k + j]
			}
		}
	}
	STRIP :: 256
	for k := 0; k < n; k += CHOL_BLOCK {
		b := min(CHOL_BLOCK, n - k)
		// (1) the diagonal block
		for j in k ..< k + b {
			ajj := diag[j]
			sum := a[j * n + j]
			if j > k {
				row := a[j * n + k:j * n + j]
				sum -= dot_simd(row, row)
			}
			if !(sum > 0) || !(sum > rel_tol * abs(ajj)) {return false}
			d := math.sqrt(sum)
			a[j * n + j] = d
			for i in j + 1 ..< k + b {
				s := a[i * n + j]
				if j > k {s -= dot_simd(a[i * n + k:i * n + j], a[j * n + k:j * n + j])}
				a[i * n + j] = s / d
			}
		}
		m := n - k - b
		if m == 0 {break}
		// (2) the panel
		jb := Job{a, n, k, b}
		util.parallel_for(m, &jb, panel)
		// (3) the trailing update, strip by strip: T = P[s0 ..< s1] P[0 ..< s1]ᵀ
		P := make([]f64, m * b, ta)
		for r in 0 ..< m {copy(P[r * b:][:b], a[(k + b + r) * n + k:][:b])}
		T := make([]f64, min(STRIP, m) * m, ta)
		for s0 := 0; s0 < m; s0 += STRIP {
			s1 := min(s0 + STRIP, m)
			h := s1 - s0
			t := T[:h * s1]
			for &v in t {v = 0}
			ma := Matrix(f64) {
				rows = h,
				cols = b,
				data = P[s0 * b:s1 * b],
			}
			mb := Matrix(f64) {
				rows = s1,
				cols = b,
				data = P[:s1 * b],
			}
			mo := Matrix(f64) {
				rows = h,
				cols = s1,
				data = t,
			}
			matmul_nt_acc_simd(&ma, &mb, &mo)
			for i in 0 ..< h {
				r := k + b + s0 + i
				row := a[r * n + k + b:][:s0 + i + 1]
				for c in 0 ..= s0 + i {row[c] -= t[i * s1 + c]}
			}
		}
		delete(T, ta)
		delete(P, ta)
	}
	for i in 0 ..< n {for j in i + 1 ..< n {a[i * n + j] = 0}}
	return true
}

// Cholesky of a positive semi-definite A that skips pivots d <= rel_tol *
// max(a_jj, 1e-300) (their rows and columns are left out: a generalized
// inverse, as R's survdiff). skip[j] marks them; returns the rank.
chol_factor_semidefinite :: proc(a: []f64, n: int, rel_tol: f64, skip: []bool) -> (rank: int) {
	for j in 0 ..< n {
		ajj := a[j * n + j]
		d := ajj
		for k in 0 ..< j {if !skip[k] {d -= a[j * n + k] * a[j * n + k]}}
		skip[j] = !(d > rel_tol * max(ajj, 1e-300))
		if skip[j] {continue}
		d = math.sqrt(d)
		a[j * n + j] = d
		for i in j + 1 ..< n {
			s := a[i * n + j]
			for k in 0 ..< j {if !skip[k] {s -= a[i * n + k] * a[j * n + k]}}
			a[i * n + j] = s / d
		}
		rank += 1
	}
	return rank
}

// L x = b in place (L lower triangular, row-major)
lower_solve :: proc(l: []f64, n: int, b: []f64) {
	for i in 0 ..< n {
		s := b[i]
		if i > 0 {s -= dot_simd(l[i * n:i * n + i], b[:i])}
		b[i] = s / l[i * n + i]
	}
}

// Lᵀ x = b in place
lower_t_solve :: proc(l: []f64, n: int, b: []f64) {
	for i := n - 1; i >= 0; i -= 1 {
		s := b[i]
		for k in i + 1 ..< n {s -= l[k * n + i] * b[k]}
		b[i] = s / l[i * n + i]
	}
}

// L X = B in place for B with ncol columns (row-major n x ncol)
lower_solve_matrix :: proc(l: []f64, n: int, b: []f64, ncol: int) {
	for i in 0 ..< n {
		for c in 0 ..< ncol {
			s := b[i * ncol + c]
			for j in 0 ..< i {s -= l[i * n + j] * b[j * ncol + c]}
			b[i * ncol + c] = s / l[i * n + i]
		}
	}
}

// (L Lᵀ) x = b in place, from the factor of chol_factor
chol_solve :: proc(l: []f64, n: int, b: []f64) {
	lower_solve(l, n, b)
	lower_t_solve(l, n, b)
}

// (L Lᵀ)⁻¹ into inv (n x n), exactly symmetric: W = L⁻¹ by substitution,
// then inv = Wᵀ W over the lower triangle, about n³/3 multiply-adds. Temp
// allocator for W.
chol_inverse :: proc(l: []f64, n: int, inv: []f64) {
	if n >= CHOL_BLOCKED_MIN {_chol_inverse_rows(l, n, inv); return}
	w := make([]f64, n * n, context.temp_allocator)
	for j in 0 ..< n {
		w[j * n + j] = 1 / l[j * n + j]
		for i in j + 1 ..< n {
			s := 0.0
			for k in j ..< i {s += l[i * n + k] * w[k * n + j]}
			w[i * n + j] = -s / l[i * n + i]
		}
	}
	for i in 0 ..< n {
		for j in 0 ..= i {
			s := 0.0
			for k in i ..< n {s += w[k * n + i] * w[k * n + j]}
			inv[i * n + j], inv[j * n + i] = s, s
		}
	}
	delete(w, context.temp_allocator)
}

// chol_inverse for large n, in two passes:
// (1) the rows of Wᵀ, W = L⁻¹, by contiguous dot products, the rows in a
//     zigzag order so that the tasks get similar work:
//     Wᵀ[j, i] = -L[i, j ..< i] · Wᵀ[j, j ..< i] / L[i, i];
// (2) inv = Wᵀ (Wᵀ)ᵀ (Wᵀ is zero left of its diagonal), in strips of rows
//     s0 ..< s1 through matmul_nt_acc_simd on the columns s0 ..< n, the
//     lower triangle kept and mirrored.
@(private = "file")
_chol_inverse_rows :: proc(l: []f64, n: int, inv: []f64) {
	Job :: struct {
		l, inv, wt: []f64,
		n:          int,
	}
	zig :: #force_inline proc(t, n: int) -> int {return t / 2 if t % 2 == 0 else n - 1 - t / 2}
	pass1 :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		l, wt, n := jb.l, jb.wt, jb.n
		for t in begin ..< end {
			j := zig(t, jb.n)
			row := wt[j * n:][:n]
			row[j] = 1 / l[j * n + j]
			for i in j + 1 ..< n {
				row[i] = -dot_simd(l[i * n + j:i * n + i], row[j:i]) / l[i * n + i]
			}
		}
	}
	ta := context.temp_allocator
	wt := make([]f64, n * n, ta) // zeroed: Wᵀ is upper triangular
	jb := Job{l, inv, wt, n}
	util.parallel_for(n, &jb, pass1)
	STRIP :: 256
	for s0 := 0; s0 < n; s0 += STRIP {
		s1 := min(s0 + STRIP, n)
		h, w := s1 - s0, n - s0
		A := make([]f64, h * w, ta)
		B := make([]f64, s1 * w, ta)
		T := make([]f64, h * s1, ta)
		for r in 0 ..< s1 {copy(B[r * w:][:w], wt[r * n + s0:][:w])}
		copy(A, B[s0 * w:])
		ma := Matrix(f64) {
			rows = h,
			cols = w,
			data = A,
		}
		mb := Matrix(f64) {
			rows = s1,
			cols = w,
			data = B,
		}
		mo := Matrix(f64) {
			rows = h,
			cols = s1,
			data = T,
		}
		matmul_nt_acc_simd(&ma, &mb, &mo)
		for i in 0 ..< h {copy(inv[(s0 + i) * n:][:s0 + i + 1], T[i * s1:][:s0 + i + 1])}
		delete(T, ta)
		delete(B, ta)
		delete(A, ta)
	}
	for i in 0 ..< n {for j in 0 ..< i {inv[j * n + i] = inv[i * n + j]}}
	delete(wt, ta)
}

// ---------------------------------------------------------------------------
// LU with partial pivoting (unblocked)
// ---------------------------------------------------------------------------

// P A = L U in place: the multipliers of L below the diagonal, U on and above
// it, piv[c] the row swapped with row c at step c. False when a pivot is not
// above rel_tol * max|a| (rel_tol = 0: when it is zero).
lu_factor :: proc(a: []f64, n: int, piv: []int, rel_tol := 0.0) -> bool {
	tol := 0.0
	if rel_tol > 0 {
		scale := 0.0
		for v in a[:n * n] {scale = max(scale, abs(v))}
		if scale == 0 {return false}
		tol = rel_tol * scale
	}
	for c in 0 ..< n {
		p := c
		for r in c + 1 ..< n {if abs(a[r * n + c]) > abs(a[p * n + c]) {p = r}}
		if !(abs(a[p * n + c]) > tol) {return false}
		piv[c] = p
		if p != c {
			for j in 0 ..< n {a[c * n + j], a[p * n + j] = a[p * n + j], a[c * n + j]}
		}
		for r in c + 1 ..< n {
			f := a[r * n + c] / a[c * n + c]
			a[r * n + c] = f
			if f == 0 {continue}
			for j in c + 1 ..< n {a[r * n + j] -= f * a[c * n + j]}
		}
	}
	return true
}

// A x = b in place from the factors of lu_factor
lu_solve_factored :: proc(lu: []f64, n: int, piv: []int, b: []f64) {
	for c in 0 ..< n {if piv[c] != c {b[c], b[piv[c]] = b[piv[c]], b[c]}}
	for c in 0 ..< n {
		bc := b[c]
		if bc == 0 {continue}
		for r in c + 1 ..< n {b[r] -= lu[r * n + c] * bc}
	}
	for c := n - 1; c >= 0; c -= 1 {
		s := b[c]
		for j in c + 1 ..< n {s -= lu[c * n + j] * b[j]}
		b[c] = s / lu[c * n + c]
	}
}

// A⁻¹ into inv by Gauss-Jordan elimination with partial pivoting; a is
// overwritten. False when a pivot is zero.
gauss_jordan_inverse :: proc(a: []f64, n: int, inv: []f64) -> bool {
	for i in 0 ..< n * n {inv[i] = 0}
	for i in 0 ..< n {inv[i * n + i] = 1}
	for c in 0 ..< n {
		p, best := c, abs(a[c * n + c])
		for r in c + 1 ..< n {if abs(a[r * n + c]) > best {p, best = r, abs(a[r * n + c])}}
		if !(best > 0) {return false}
		if p != c {
			for j in 0 ..< n {
				a[c * n + j], a[p * n + j] = a[p * n + j], a[c * n + j]
				inv[c * n + j], inv[p * n + j] = inv[p * n + j], inv[c * n + j]
			}
		}
		d := a[c * n + c]
		for j in 0 ..< n {a[c * n + j] /= d; inv[c * n + j] /= d}
		for r in 0 ..< n {
			if r == c || a[r * n + c] == 0 {continue}
			f := a[r * n + c]
			for j in 0 ..< n {a[r * n + j] -= f * a[c * n + j]; inv[r * n + j] -= f * inv[c * n + j]}
		}
	}
	return true
}

// ---------------------------------------------------------------------------
// Householder QR, column-major (LINPACK dqrdc layout)
// ---------------------------------------------------------------------------

// What qr_factor does with a column whose part below the current rank has
// squared norm <= tol times its full squared norm (a combination of the
// columns before it)
QR_Aliased :: enum {
	Keep, // factor it anyway (LINPACK dqrdc without pivoting)
	Fail, // stop: ok = false
	Skip, // leave it out: no reflector, the rank does not grow (R's lm)
}

// A = QR in place on the column-major m x n slice a. Reflector k (k = 0 ..
// rank-1) lives in column cols[k] (= k unless columns were skipped), rows k
// .. m-1, with qraux[k]; R is the upper triangle of those columns (R[k][l] =
// a[cols[l]*m + k]). The sign convention is LINPACK's (and R's): the
// diagonal of R is -sign(a_kk) |column|. cols (len n) may be nil when
// aliased != .Skip.
qr_factor :: proc(
	a: []f64,
	m, n: int,
	qraux: []f64,
	aliased := QR_Aliased.Keep,
	tol := 0.0,
	cols: []int = nil,
) -> (
	rank: int,
	ok: bool,
) {
	r := 0
	for j in 0 ..< n {
		if r >= m {break}
		col := a[j * m:(j + 1) * m]
		nrm2 := dot_simd(col[r:], col[r:])
		if aliased != .Keep {
			full := nrm2
			if r > 0 {full += dot_simd(col[:r], col[:r])}
			if !(nrm2 > tol * full) || nrm2 == 0 {
				if aliased == .Fail {return r, false}
				continue
			}
		}
		if cols != nil {cols[r] = j}
		qraux[r] = 0
		if r == m - 1 || nrm2 == 0 {
			r += 1
			continue
		}
		nrmxl := math.sqrt(nrm2)
		if col[r] != 0 {nrmxl = math.copy_sign(nrmxl, col[r])}
		inv := 1 / nrmxl
		for i in r ..< m {col[i] *= inv}
		col[r] += 1
		for jj in j + 1 ..< n {
			cj := a[jj * m:(jj + 1) * m]
			t := -dot_simd(col[r:], cj[r:]) / col[r]
			if t != 0 {axpy_simd(t, col[r:], cj[r:])}
		}
		qraux[r] = col[r]
		col[r] = -nrmxl
		r += 1
	}
	return r, true
}

// y <- Qᵀ y (len m) with the reflectors of qr_factor
qr_qty :: proc(a: []f64, m: int, qraux: []f64, rank: int, y: []f64, cols: []int = nil) {
	for k in 0 ..< min(rank, m - 1) {
		_qr_reflect(a, m, qraux, k, cols, y)
	}
}

// y <- Q y
qr_qy :: proc(a: []f64, m: int, qraux: []f64, rank: int, y: []f64, cols: []int = nil) {
	for k := min(rank, m - 1) - 1; k >= 0; k -= 1 {
		_qr_reflect(a, m, qraux, k, cols, y)
	}
}

@(private = "file")
_qr_reflect :: proc(a: []f64, m: int, qraux: []f64, k: int, cols: []int, y: []f64) {
	if qraux[k] == 0 {return}
	j := cols[k] if cols != nil else k
	col := a[j * m:(j + 1) * m]
	t := qraux[k] * y[k]
	if k + 1 < m {t += dot_simd(col[k + 1:], y[k + 1:])}
	t = -t / qraux[k]
	y[k] += t * qraux[k]
	if k + 1 < m {axpy_simd(t, col[k + 1:], y[k + 1:])}
}

// R b = y in place for the first rank entries of y (back substitution)
qr_r_solve :: proc(a: []f64, m: int, rank: int, y: []f64, cols: []int = nil) {
	for k := rank - 1; k >= 0; k -= 1 {
		s := y[k]
		for l in k + 1 ..< rank {
			cl := cols[l] if cols != nil else l
			s -= a[cl * m + k] * y[l]
		}
		ck := cols[k] if cols != nil else k
		y[k] = s / a[ck * m + k]
	}
}

// (RᵀR)⁻¹ = R⁻¹R⁻ᵀ (rank x rank, row-major) into cov. Temp allocator for R⁻¹.
qr_r_inverse_cross :: proc(a: []f64, m: int, rank: int, cov: []f64, cols: []int = nil) {
	p := rank
	R :: #force_inline proc(a: []f64, m: int, cols: []int, i, j: int) -> f64 {
		c := cols[j] if cols != nil else j
		return a[c * m + i]
	}
	ri := make([]f64, p * p, context.temp_allocator)
	for j in 0 ..< p {
		ri[j * p + j] = 1 / R(a, m, cols, j, j)
		for i := j - 1; i >= 0; i -= 1 {
			s := 0.0
			for k in i + 1 ..= j {s += R(a, m, cols, i, k) * ri[k * p + j]}
			ri[i * p + j] = -s / R(a, m, cols, i, i)
		}
	}
	for i in 0 ..< p {
		for j in 0 ..< p {
			s := 0.0
			for k in max(i, j) ..< p {s += ri[i * p + k] * ri[j * p + k]}
			cov[i * p + j] = s
		}
	}
	delete(ri, context.temp_allocator)
}

// ---------------------------------------------------------------------------
// Banded Cholesky (LINPACK dpbfa layout)
// ---------------------------------------------------------------------------

// A symmetric positive definite n x n matrix with m bands above the diagonal
// is stored as its upper band, column by column: entry (i, j), j-m <= i <= j,
// at abd[j*(m+1) + m + i - j], so the diagonal is abd[j*(m+1) + m]. Entries
// of the first columns that fall outside the matrix are not referenced.

// A = RᵀR in place (R upper triangular with the same band), LINPACK's dpbfa.
// False (abd partly factored) unless every pivot is positive.
band_chol_factor :: proc(abd: []f64, n, m: int) -> bool {
	ld := m + 1
	for j in 0 ..< n {
		s := 0.0
		r0 := max(j - m, 0)
		for i in r0 ..< j {
			// R[i][j] = (A[i][j] - sum over r < i of R[r][i] R[r][j]) / R[i][i]
			dot := 0.0
			for r in r0 ..< i {dot += abd[i * ld + m + r - i] * abd[j * ld + m + r - j]}
			t := (abd[j * ld + m + i - j] - dot) / abd[i * ld + m]
			abd[j * ld + m + i - j] = t
			s += t * t
		}
		s = abd[j * ld + m] - s
		if !(s > 0) {return false}
		abd[j * ld + m] = math.sqrt(s)
	}
	return true
}

// (RᵀR) x = b in place from the factor of band_chol_factor (LINPACK dpbsl)
band_chol_solve :: proc(abd: []f64, n, m: int, b: []f64) {
	ld := m + 1
	for k in 0 ..< n {
		t := 0.0
		for r in max(k - m, 0) ..< k {t += abd[k * ld + m + r - k] * b[r]}
		b[k] = (b[k] - t) / abd[k * ld + m]
	}
	for k := n - 1; k >= 0; k -= 1 {
		b[k] /= abd[k * ld + m]
		t := -b[k]
		for r in max(k - m, 0) ..< k {b[r] += t * abd[k * ld + m + r - k]}
	}
}

// The entries of (RᵀR)⁻¹ inside the band, in the same layout as abd, from
// the factor of band_chol_factor without forming the inverse: the
// recursion of Hutchinson and de Hoog in the form of R's sinerp (which
// smooth.spline uses for leverages), with c_k = R[j][j+k] / R[j][j]:
// Σ[j][l] = -Σ_k c_k Σ[j+k][l] and Σ[j][j] = 1/R[j][j]² + Σ_k Σ_l c_k c_l Σ[j+k][j+l].
band_chol_inverse_band :: proc(abd: []f64, n, m: int, sig: []f64) {
	ld := m + 1
	S :: #force_inline proc(sig: []f64, ld, m, i, j: int) -> f64 {
		a, b := min(i, j), max(i, j)
		return sig[b * ld + m + a - b]
	}
	c: [64]f64
	assert(m < len(c))
	for j := n - 1; j >= 0; j -= 1 {
		c0 := 1 / abd[j * ld + m]
		kmax := min(m, n - 1 - j)
		for k in 1 ..= kmax {c[k] = abd[(j + k) * ld + m - k] * c0}
		// sums run from the farthest band inwards, as sinerp
		for l in 1 ..= kmax {
			s := 0.0
			for k := kmax; k >= 1; k -= 1 {s += c[k] * S(sig, ld, m, j + k, j + l)}
			sig[(j + l) * ld + m - l] = 0 - s
		}
		d := c0 * c0
		for k := kmax; k >= 1; k -= 1 {
			d += c[k] * c[k] * S(sig, ld, m, j + k, j + k)
			for l := k - 1; l >= 1; l -= 1 {d += 2 * c[k] * c[l] * S(sig, ld, m, j + k, j + l)}
		}
		sig[j * ld + m] = d
	}
}

// ---------------------------------------------------------------------------
// One-sided Jacobi SVD
// ---------------------------------------------------------------------------

// A = U diag(s) Vᵀ for the row-major m x n slice u (overwritten by U, columns
// of unit norm where s > 1e-15), v (n x n row-major) receives V; s (len n)
// sorted decreasing with the columns of U and V. work: at least 2m values
// (nil = temp allocator). Rotations until |u_p·u_q| <= sqrt(m) eps |u_p||u_q|
// (LAPACK dgesvj); columns below eps ||A||_F are left alone.
svd_jacobi_inplace :: proc(u: []f64, m, n: int, v: []f64, s: []f64, work: []f64 = nil) {
	for i in 0 ..< n {for j in 0 ..< n {v[i * n + j] = 1 if i == j else 0}}
	wk := work
	if len(wk) < 2 * m {wk = make([]f64, 2 * m, context.temp_allocator)}
	col_p := wk[:m]
	col_q := wk[m:2 * m]
	eps := math.sqrt(f64(m)) * 2.220446049250313e-16
	fro2 := dot_simd(u[:m * n], u[:m * n])
	tiny2 := 2.220446049250313e-16 * 2.220446049250313e-16 * fro2
	for _ in 0 ..< 100 {
		changed := false
		for p in 0 ..< n {
			for q in p + 1 ..< n {
				for i in 0 ..< m {
					col_p[i] = u[i * n + p]
					col_q[i] = u[i * n + q]
				}
				alpha := dot_simd(col_p, col_p)
				beta := dot_simd(col_q, col_q)
				gamma := dot_simd(col_p, col_q)
				if alpha <= tiny2 || beta <= tiny2 {continue}
				if abs(gamma) <= eps * math.sqrt(alpha) * math.sqrt(beta) {continue}
				changed = true
				tau := (beta - alpha) / (2.0 * gamma)
				t: f64
				if tau >= 0.0 {
					t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
				} else {
					t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
				}
				c := 1.0 / math.sqrt(1.0 + t * t)
				sn := c * t
				rotate_pair_simd(c, sn, col_p, col_q, m)
				for i in 0 ..< m {
					u[i * n + p] = col_p[i]
					u[i * n + q] = col_q[i]
				}
				for i in 0 ..< n {
					vp := v[i * n + p]
					vq := v[i * n + q]
					v[i * n + p] = c * vp - sn * vq
					v[i * n + q] = sn * vp + c * vq
				}
			}
		}
		if !changed {break}
	}
	for j in 0 ..< n {
		norm2 := 0.0
		for i in 0 ..< m {norm2 += u[i * n + j] * u[i * n + j]}
		sigma := math.sqrt(norm2)
		s[j] = sigma
		if sigma > 1e-15 {
			inv := 1.0 / sigma
			for i in 0 ..< m {u[i * n + j] *= inv}
		}
	}
	svd_sort_desc(u, m, n, s, v, n)
	if len(work) < 2 * m {delete(wk, context.temp_allocator)}
}

// s sorted decreasing (selection sort) with the columns of u (rows x ncol
// row-major, ncol = len(s)) and of v (vrows x len(s) row-major)
svd_sort_desc :: proc(u: []f64, rows, ncol: int, s: []f64, v: []f64, vrows: int) {
	n := len(s)
	for i in 0 ..< n {
		max_i := i
		for j in i + 1 ..< n {if s[j] > s[max_i] {max_i = j}}
		if max_i == i {continue}
		s[i], s[max_i] = s[max_i], s[i]
		for r in 0 ..< rows {
			u[r * ncol + i], u[r * ncol + max_i] = u[r * ncol + max_i], u[r * ncol + i]
		}
		for r in 0 ..< vrows {
			v[r * n + i], v[r * n + max_i] = v[r * n + max_i], v[r * n + i]
		}
	}
}
