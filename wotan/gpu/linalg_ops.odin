package gpu

import t "../tensor"

// ============================================================================
// Device Cholesky factor and triangular solves (tensor/linalg_ops.odin)
// ============================================================================
//
// The factor is computed by one workgroup stepping through the columns; a
// solve by one workgroup per right-hand column. The backward passes are
// built from the same solves: for the Cholesky factor P = Φ(Lᵀ L̄),
// Y = L⁻ᵀ P, Z = L⁻ᵀ Yᵀ and Ā += (Z + Zᵀ) / 2; for a solve B̄ = L⁻ᵀ X̄ (or
// L⁻¹ X̄ transposed) and L̄ -= tril(B̄ Xᵀ) (or tril(X B̄ᵀ)).

@(private)
_cholesky_forward :: proc(out, a: ^t.Tensor, n: int) {
	_dispatch(.Chol_Fwd, _p({u32(n), 0, 0, 0, 0, 0, 0, 0}), {_data(a), _data(out)}, 1, 1)
}

@(private)
_tri_solve_forward :: proc(out, lt, b: ^t.Tensor, n, m: int, transpose: bool) {
	u := [8]u32{u32(n), u32(m), u32(transpose), 0, 0, 0, 0, 0}
	_dispatch_rows(.Tri_Solve, _p(u), {_data(lt), _data(b), _data(out)}, m)
}

@(private)
_cholesky_backward :: proc(node: ^t.Tensor, dy: Bind) -> bool {
	a := node.inputs[0]
	if !a.requires_grad {return true}
	n := node.data.rows
	L := _in_data(node)
	nn := n * n
	P := Bind{_acquire(nn), nn}
	Y := Bind{_acquire(nn), nn}
	Z := Bind{_acquire(nn), nn}
	_dispatch_1d(.Chol_Phi, _p({u32(n), 0, 0, 0, 0, 0, 0, 0}), {L, dy, P}, nn)
	_dispatch_rows(.Tri_Solve, _p({u32(n), u32(n), 1, 0, 0, 0, 0, 0}), {L, P, Y}, n)
	_dispatch_rows(.Tri_Solve, _p({u32(n), u32(n), 1, 1, 0, 0, 0, 0}), {L, Y, Z}, n)
	g, fresh := _out_grad(a)
	_dispatch_1d(.Sym_Acc, _p({u32(n), 0, 0, 0, 0, 0, 0, u32(fresh)}), {Z, g}, nn)
	_release_buf(P.buf)
	_release_buf(Y.buf)
	_release_buf(Z.buf)
	t._grad_written_on_device(a)
	return true
}

@(private)
_tri_solve_backward :: proc(node: ^t.Tensor, dy: Bind) -> bool {
	lt, b := node.inputs[0], node.inputs[1]
	if !lt.requires_grad && !b.requires_grad {return true}
	transpose := node.int_metadata[0] != 0
	n, m := node.data.rows, node.data.cols
	L := _in_data(lt)
	X := _in_data(node)
	bbar := Bind{_acquire(n * m), n * m}
	_dispatch_rows(
		.Tri_Solve,
		_p({u32(n), u32(m), u32(!transpose), 0, 0, 0, 0, 0}),
		{L, dy, bbar},
		m,
	)
	if b.requires_grad {
		g, fresh := _out_grad(b)
		_dispatch_1d(
			.Unary_Bwd,
			_p({u32(n * m), U_COPY, 0, 0, 0, 0, 0, u32(fresh)}, {1, 0, 0, 0, 0, 0, 0, 0}),
			{bbar, bbar, bbar, g},
			n * m,
		)
		t._grad_written_on_device(b)
	}
	if lt.requires_grad {
		u, v := bbar, X
		if transpose {u, v = X, bbar}
		g, fresh := _out_grad(lt)
		_dispatch_1d(
			.Tril_Outer,
			_p({u32(n), u32(m), 0, 0, 0, 0, 0, u32(fresh)}),
			{u, v, g},
			n * n,
		)
		t._grad_written_on_device(lt)
	}
	_release_buf(bbar.buf)
	return true
}
