package tensor

import l "../linalg"
import "core:math"

// ============================================================================
// Linear algebra ops: the Cholesky factor and triangular solves, for models
// built on covariance matrices (Gaussian processes, multivariate normals
// with parameter-dependent covariances).
// ============================================================================

// The largest n of a matrix factored or solved on the GPU (the solve holds a
// column in workgroup memory); larger ones run on the CPU.
DEVICE_LINALG_MAX :: 2048

// tensor_cholesky: the lower triangular L with A = L Lᵀ of a symmetric
// positive definite n x n matrix; only A's lower triangle is read, and L's
// upper triangle is 0. A matrix that is not positive definite gives NaN in
// every entry, so that a log density built on it is NaN (which samplers
// reject) rather than a panic.
//
// Backward (Murray 2016), with the gradient symmetrized as in PyTorch, for an
// A that is symmetric by construction: Ā = ½ (S + Sᵀ) with
// S = L⁻ᵀ Φ(Lᵀ L̄) L⁻¹, where Φ keeps the lower triangle and halves the
// diagonal.
tensor_cholesky :: proc(a: ^Tensor) -> ^Tensor {
	n := a.data.rows
	assert(a.data.cols == n, "tensor_cholesky: a square matrix")
	if n <= DEVICE_LINALG_MAX && _device_use(.Cholesky, a) {
		out := _device_new_op(n, n, {n, n, 1, 1}, a.requires_grad, _op_alloc(a))
		_device_forward(.Cholesky, out, {a}, {n})
		if out.requires_grad {
			out.op = .Cholesky
			append(&out.inputs, a)
		}
		return out
	}
	_host_inputs(.Cholesky, a)
	allocator := _op_alloc(a)
	m := l.matrix_new(f64, n, n, allocator)
	for i in 0 ..< n {for j in 0 ..= i {m.data[i * n + j] = a.data.data[i * n + j]}}
	if !l.chol_factor(m.data, n) {for &v in m.data {v = math.nan_f64()}}
	out := _tensor_new_op(m, {n, n, 1, 1}, a.requires_grad, allocator)
	if out.requires_grad {
		out.op = .Cholesky
		append(&out.inputs, a)
	}
	return out
}

// tensor_triangular_solve: X with L X = B (transpose = false) or Lᵀ X = B
// (transpose = true), for a lower triangular n x n L (only its lower
// triangle is read) and an n x m B.
//
// Backward: B̄ = L⁻ᵀ X̄ and L̄ = -tril(B̄ Xᵀ); transposed, B̄ = L⁻¹ X̄ and
// L̄ = -tril(X B̄ᵀ).
tensor_triangular_solve :: proc(lt, b: ^Tensor, transpose := false) -> ^Tensor {
	n, m := lt.data.rows, b.data.cols
	assert(
		lt.data.cols == n && b.data.rows == n,
		"tensor_triangular_solve: L is n x n and B n x m",
	)
	rg := lt.requires_grad || b.requires_grad
	if n <= DEVICE_LINALG_MAX && _device_use(.TriangularSolve, lt, b) {
		out := _device_new_op(n, m, {n, m, 1, 1}, rg, _op_alloc(b))
		_device_forward(.TriangularSolve, out, {lt, b}, {n, m, int(transpose)})
		if out.requires_grad {
			out.op = .TriangularSolve
			append(&out.inputs, lt, b)
			append(&out.int_metadata, int(transpose))
		}
		return out
	}
	_host_inputs(.TriangularSolve, lt, b)
	allocator := _op_alloc(b)
	x := l.matrix_new(f64, n, m, allocator)
	copy(x.data, b.data.data)
	_tri_solve_columns(lt.data.data, n, x.data, m, transpose)
	out := _tensor_new_op(x, {n, m, 1, 1}, rg, allocator)
	if out.requires_grad {
		out.op = .TriangularSolve
		append(&out.inputs, lt, b)
		append(&out.int_metadata, int(transpose))
	}
	return out
}

// solves L X = B or Lᵀ X = B in place for the m columns of the row-major n x m x
@(private = "file")
_tri_solve_columns :: proc(lt: []f64, n: int, x: []f64, m: int, transpose: bool) {
	col := make([]f64, n, context.temp_allocator)
	defer delete(col, context.temp_allocator)
	for c in 0 ..< m {
		for i in 0 ..< n {col[i] = x[i * m + c]}
		if transpose {l.lower_t_solve(lt, n, col)} else {l.lower_solve(lt, n, col)}
		for i in 0 ..< n {x[i * m + c] = col[i]}
	}
}

@(private)
_cholesky_backward :: proc(node: ^Tensor) {
	a := node.inputs[0]
	if !a.requires_grad {return}
	tensor_ensure_grad(a)
	n := node.data.rows
	L := node.data.data
	G := node.grad.data
	ta := context.temp_allocator
	p := make([]f64, n * n, ta)
	defer delete(p, ta)
	// P = Φ(Lᵀ tril(L̄)): (Lᵀ L̄)_ij = Σ_{k ≥ i} L_ki L̄_kj for j ≤ i
	for i in 0 ..< n {
		for j in 0 ..= i {
			s := 0.0
			for k in i ..< n {s += L[k * n + i] * G[k * n + j]}
			p[i * n + j] = 0.5 * s if i == j else s
		}
	}
	// Y = L⁻ᵀ P, then Z = L⁻ᵀ Yᵀ, so that S = L⁻ᵀ P L⁻¹ = Zᵀ
	_tri_solve_columns(L, n, p, n, true)
	yt := make([]f64, n * n, ta)
	defer delete(yt, ta)
	for i in 0 ..< n {for j in 0 ..< n {yt[i * n + j] = p[j * n + i]}}
	_tri_solve_columns(L, n, yt, n, true)
	for i in 0 ..< n {
		for j in 0 ..< n {a.grad.data[i * n + j] += 0.5 * (yt[i * n + j] + yt[j * n + i])}
	}
}

@(private)
_triangular_solve_backward :: proc(node: ^Tensor) {
	lt, b := node.inputs[0], node.inputs[1]
	if !lt.requires_grad && !b.requires_grad {return}
	transpose := node.int_metadata[0] != 0
	n, m := node.data.rows, node.data.cols
	X := node.data.data
	ta := context.temp_allocator
	bbar := make([]f64, n * m, ta)
	defer delete(bbar, ta)
	copy(bbar, node.grad.data)
	_tri_solve_columns(lt.data.data, n, bbar, m, !transpose)
	if b.requires_grad {
		tensor_ensure_grad(b)
		for v, i in bbar {b.grad.data[i] += v}
	}
	if lt.requires_grad {
		tensor_ensure_grad(lt)
		// L̄ = -tril(U Vᵀ): U = B̄, V = X; transposed U = X, V = B̄
		u, v := bbar, X
		if transpose {u, v = X, bbar}
		for i in 0 ..< n {
			for j in 0 ..= i {
				s := 0.0
				for c in 0 ..< m {s += u[i * m + c] * v[j * m + c]}
				lt.grad.data[i * n + j] -= s
			}
		}
	}
}
