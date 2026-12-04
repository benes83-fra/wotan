package stats

import la "../linalg"

// The linear algebra of the package comes from linalg's slice kernels; these
// adapters only fix the conventions the statistics use (inputs left
// unchanged, temp allocator for the factors, the tolerances below).

// Cholesky pivots below SPD_REL_TOL times their diagonal entry count as not
// positive definite
SPD_REL_TOL :: 1e-13

// L of A = L Lᵀ (row-major, upper triangle zero) in the temp allocator
@(private)
_cholesky :: proc(a: []f64, p: int) -> (l: []f64, ok: bool) {
	l = make([]f64, p * p, context.temp_allocator)
	copy(l, a[:p * p])
	if !la.chol_factor(l, p, SPD_REL_TOL) {return nil, false}
	return l, true
}

// A x = b for a symmetric positive definite p x p A
@(private)
_spd_solve :: proc(a, b, x: []f64, p: int) -> bool {
	l := _cholesky(a, p) or_return
	copy(x[:p], b[:p])
	la.chol_solve(l, p, x)
	return true
}

// A⁻¹ (exactly symmetric) for a symmetric positive definite A
@(private)
_spd_inverse :: proc(a, inv: []f64, p: int) -> bool {
	l := _cholesky(a, p) or_return
	la.chol_inverse(l, p, inv)
	return true
}

// A x = b with A overwritten by its Cholesky factor and b by x; false unless
// A is positive definite
@(private)
_chol_solve_in_place :: proc(a, b: []f64, n: int) -> bool {
	la.chol_factor(a, n) or_return
	la.chol_solve(a, n, b)
	return true
}

// A x = b by Gaussian elimination with partial pivoting (A overwritten, b
// receives x); false when a pivot is below rel_tol times the largest entry
// of A (rel_tol = 0: when it is zero)
@(private)
_solve_in_place :: proc(a, b: []f64, m: int, rel_tol := 1e-13) -> bool {
	piv := make([]int, m, context.temp_allocator)
	la.lu_factor(a, m, piv, rel_tol) or_return
	la.lu_solve_factored(a, m, piv, b)
	return true
}
