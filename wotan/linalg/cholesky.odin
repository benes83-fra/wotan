package wotan_linalg

import "core:fmt"
import "core:math"
import "core:mem"


Cholesky_Mode :: enum {
	Unblocked,
	Blocked,
}

cholesky :: proc(A: ^Matrix(f64), mode: Cholesky_Mode) {
	switch mode {
	case .Unblocked:
		cholesky_decompose(A)
	case .Blocked:
		cholesky_decompose_blocked(A)
	}
}


// Cholesky decomposition: A = L * Lᵀ
// A is symmetric positive definite, stored as full matrix.
// L is written in-place into A (lower triangle), upper triangle is left unspecified.
cholesky_decompose :: proc(A: ^Matrix(f64)) {
	if !cholesky_try(A) {
		panic("cholesky_decompose: matrix not positive definite")
	}
}

// In-place Cholesky (lower triangle, upper zeroed) without panicking:
// returns false if A is not (numerically) positive definite; A is then partial
cholesky_try :: proc(A: ^Matrix(f64)) -> bool {
	n := A.rows
	if A.cols != n do panic("cholesky_try: non-square matrix")
	return chol_factor(A.data[:n * n], n)
}

// Forward solve: L z = b, L lower-triangular (from Cholesky)
forward_substitute_simd :: proc(
	L: ^Matrix(f64),
	b: []f64,
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	n := L.rows
	if L.cols != n || len(b) != n {
		panic("forward_substitute_simd: dimension mismatch")
	}
	z := make([]f64, n, allocator)
	copy(z, b)
	lower_solve(L.data[:n * n], n, z)
	return z
}


// Backward solve: Lᵀ x = z, L lower-triangular
backward_substitute_simd :: proc(
	L: ^Matrix(f64),
	z: []f64,
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	n := L.rows
	if L.cols != n || len(z) != n {
		panic("backward_substitute_simd: dimension mismatch")
	}
	x := make([]f64, n, allocator)
	copy(x, z)
	lower_t_solve(L.data[:n * n], n, x)
	return x
}


// Solve (A) x = b where A is SPD, via Cholesky
solve_spd_cholesky :: proc(
	A: ^Matrix(f64),
	b: []f64,
	mode: Cholesky_Mode = .Blocked, // default to fast version
	allocator: mem.Allocator = context.allocator,
) -> []f64 {

	n := A.rows
	if A.cols != n || len(b) != n {
		panic("solve_spd_cholesky: dimension mismatch")
	}

	L := matrix_new(f64, n, n, allocator)
	defer matrix_free(&L) // scratch factor; only x is returned
	copy(L.data, A.data)

	cholesky(&L, mode)

	z := forward_substitute_simd(&L, b, context.temp_allocator)
	defer delete(z, context.temp_allocator)
	x := backward_substitute_simd(&L, z, allocator)
	return x
}


spd_inverse :: proc(
	A: ^Matrix(f64),
	mode: Cholesky_Mode = .Blocked,
	allocator: mem.Allocator = context.allocator,
) -> Matrix(f64) {

	n := A.rows
	if A.cols != n do panic("spd_inverse: non-square")

	Acopy := matrix_new(f64, n, n, allocator)
	defer matrix_free(&Acopy) // scratch factor; only inv is returned
	copy(Acopy.data, A.data)

	cholesky(&Acopy, mode)

	inv := matrix_new(f64, n, n, allocator)
	e := make([]f64, n, context.temp_allocator)
	defer delete(e, context.temp_allocator)

	for k := 0; k < n; k += 1 {
		for i := 0; i < n; i += 1 do e[i] = 0
		e[k] = 1

		z := forward_substitute_simd(&Acopy, e, context.temp_allocator)
		x := backward_substitute_simd(&Acopy, z, context.temp_allocator)

		for i := 0; i < n; i += 1 {
			inv.data[i * n + k] = x[i]
		}
		delete(x, context.temp_allocator)
		delete(z, context.temp_allocator)
	}

	return inv
}

// Blocked Cholesky: A = L Lᵀ, in-place on A (lower triangle filled)
cholesky_decompose_blocked :: proc(A: ^Matrix(f64)) {
	n := A.rows
	if A.cols != n do panic("cholesky_decompose_blocked: non-square matrix")

	block := tile_for_matmul()

	for k := 0; k < n; k += block {
		b := min(block, n - k)

		// ----------------------------------------------------
		// 1) Factor diagonal block A11 = A[k:k+b, k:k+b]
		//    Use existing unblocked Cholesky as panel kernel
		// ----------------------------------------------------
		A11 := matrix_new(f64, b, b, context.temp_allocator)
		defer matrix_free(&A11)
		for i := 0; i < b; i += 1 {
			for j := 0; j < b; j += 1 {
				A11.data[i * A11.cols + j] = A.data[(k + i) * A.cols + (k + j)]
			}
		}

		cholesky_decompose(&A11)

		// write back L11 into A (lower triangle)
		for i := 0; i < b; i += 1 {
			for j := 0; j <= i; j += 1 {
				A.data[(k + i) * A.cols + (k + j)] = A11.data[i * A11.cols + j]
			}
		}

		// ----------------------------------------------------
		// 2) Compute L21: A21 := A21 * inv(L11ᵀ)
		//    For rows i = k+b .. n-1, columns j = k .. k+b-1
		// ----------------------------------------------------
		// ----------------------------------------------------
		// 2) Compute L21: Solve L11 * L21ᵀ = A21ᵀ
		//    A21 has shape (rows_A21) × b
		//    For each ROW i of A21 (length b), solve L11 * x = row
		// ----------------------------------------------------
		rows_A21 := n - (k + b)
		if rows_A21 > 0 {
			for i in 0 ..< rows_A21 {
				// Extract row i of A21 (length b)
				row := make([]f64, b, context.temp_allocator)
				for j in 0 ..< b {
					row[j] = A.data[(k + b + i) * A.cols + (k + j)]
				}

				// Solve L11 * x = row (forward substitution)
				x := forward_substitute_simd(&A11, row, context.temp_allocator)

				// Store solution as row i of L21 (overwrites A21 in-place)
				for j in 0 ..< b {
					A.data[(k + b + i) * A.cols + (k + j)] = x[j]
				}

				delete(row, context.temp_allocator)
				delete(x, context.temp_allocator)
			}
		}

		// ----------------------------------------------------
		// 3) Trailing update: A22 := A22 - L21 * L21ᵀ
		//    Use rank-1 updates with axpy_simd
		// ----------------------------------------------------
		if rows_A21 > 0 {
			m := rows_A21 // size of A22: m×m
			for j := 0; j < b; j += 1 {
				// v = column j of L21 (length m)
				v := make([]f64, m, context.temp_allocator)
				for i := 0; i < m; i += 1 {
					v[i] = A.data[(k + b + i) * A.cols + (k + j)]
				}

				// A22 -= v vᵀ
				for i := 0; i < m; i += 1 {
					row_start := (k + b + i) * A.cols + (k + b)
					row := A.data[row_start:row_start + m]
					axpy_simd(-v[i], v, row)
				}
				delete(v, context.temp_allocator)
			}
		}
	}

	// Optional: zero upper triangle
	for i := 0; i < n; i += 1 {
		for j := i + 1; j < n; j += 1 {
			A.data[i * A.cols + j] = 0.0
		}
	}
}
