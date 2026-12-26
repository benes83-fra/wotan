package capi

// Hand-written wrappers of tensor: the reverse-mode autodiff engine. A
// wotan_tensor is a node of the computation graph itself (not a copy), so the
// result of an op keeps pointers to its inputs; every op checks its shapes
// first and fails with WOTAN_INVALID_ARGUMENT instead of stopping the process.

import "base:runtime"
import la "../wotan/linalg"
import wt "../wotan/tensor"

// A tensor: a node of a computation graph. Created by wotan_tensor_new (a
// leaf) or by an op (a node that refers to its inputs); see the tensor section
// of the guide for who frees what.
Tensor :: struct {
	value: wt.Tensor,
}

// A graph scope: one arena for all op results made while it is active (see
// wotan_tensor_scope_begin).
Tensor_Scope :: struct {
	value: wt.Graph_Scope,
}

@(private = "file")
_tt :: #force_inline proc "contextless" (h: ^Tensor) -> ^wt.Tensor {return (^wt.Tensor)(rawptr(h))}

@(private = "file")
_th :: #force_inline proc "contextless" (t: ^wt.Tensor) -> ^Tensor {return (^Tensor)(rawptr(t))}

@(private = "file")
_begin :: proc(fn: string, out: ^^Tensor, inputs: ..^Tensor) -> Status {
	_clear_error()
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	for x in inputs {if x == nil {return _fail_in(.Invalid_Argument, fn, "a tensor is NULL")}}
	return .Ok
}

@(private = "file")
_same :: proc(a, b: ^Tensor) -> bool {
	return a.value.data.rows == b.value.data.rows && a.value.data.cols == b.value.data.cols
}

@(private = "file")
_numel :: proc(a: ^Tensor) -> int {return wt.tensor_numel(&a.value)}

@(private = "file")
_unary :: proc(fn: string, a: ^Tensor, out: ^^Tensor, f: proc(a: ^wt.Tensor) -> ^wt.Tensor) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin(fn, out, a); s != .Ok {return s}
	out^ = _th(f(_tt(a)))
	return .Ok
}

@(private = "file")
Same :: enum {
	Matrix, // the same rows and columns
	Numel, // the same number of elements
}

@(private = "file")
_binary :: proc(fn: string, a, b: ^Tensor, out: ^^Tensor, same: Same, f: proc(a, b: ^wt.Tensor) -> ^wt.Tensor) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin(fn, out, a, b); s != .Ok {return s}
	switch same {
	case .Matrix:
		if !_same(a, b) {return _fail_in(.Invalid_Argument, fn, "the tensors differ in rows or columns")}
	case .Numel:
		if _numel(a) != _numel(b) {return _fail_in(.Invalid_Argument, fn, "the tensors differ in their number of elements")}
	}
	out^ = _th(f(_tt(a), _tt(b)))
	return .Ok
}

// ---------------------------------------------------------------------------
// Creating, reading and freeing tensors
// ---------------------------------------------------------------------------

// A new leaf tensor of rows x cols values (row-major, copied); requires_grad
// non-zero gives it a gradient that wotan_tensor_backward fills. Free it with
// wotan_tensor_free.
@(export, link_name = "wotan_tensor_new")
wotan_tensor_new :: proc "c" (data: [^]f64, data_len: i64, rows, cols: i64, requires_grad: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_new"
	if s := _begin(fn, out); s != .Ok {return s}
	v, ok := _slice(data, data_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "data is NULL or its length is negative")}
	if rows < 1 || cols < 1 || rows > i64(max(i32)) || cols > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "rows and cols must be at least 1")}
	if i64(len(v)) != rows * cols {return _fail_in(.Invalid_Argument, fn, "data must hold rows * cols values")}
	// copied to the heap: the tensor owns its matrix
	out^ = _th(wt.tensor_new(la.matrix_from_flat(v, int(rows), int(cols)), requires_grad != 0))
	return .Ok
}

// A new leaf tensor of logical shape [n, c, h, w] (a 1 x n*c*h*w matrix, as
// the convolution and sequence ops expect) holding data (copied).
@(export, link_name = "wotan_tensor_new_4d")
wotan_tensor_new_4d :: proc "c" (data: [^]f64, data_len: i64, n, c, h, w: i64, requires_grad: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_new_4d"
	if s := _begin(fn, out); s != .Ok {return s}
	v, ok := _slice(data, data_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "data is NULL or its length is negative")}
	LIM :: i64(max(i32))
	if n < 1 || c < 1 || h < 1 || w < 1 || n > LIM || c > LIM || h > LIM || w > LIM || n * c > LIM || h * w > LIM {
		return _fail_in(.Invalid_Argument, fn, "every dimension must be at least 1")
	}
	if i64(len(v)) != n * c * h * w {return _fail_in(.Invalid_Argument, fn, "data must hold n * c * h * w values")}
	t := wt.tensor_new_4d(int(n), int(c), int(h), int(w), requires_grad != 0)
	copy(t.data.data, v)
	out^ = _th(t)
	return .Ok
}

// Frees one tensor (NULL is ignored): a leaf, or an op result nothing else
// refers to any more. To free a whole graph use wotan_tensor_free_graph.
@(export, link_name = "wotan_tensor_free")
wotan_tensor_free :: proc "c" (t: ^Tensor) {
	if t == nil {return}
	context = _context()
	wt.tensor_free(_tt(t))
}

// Frees every op result reachable from the roots (NULL roots are skipped) in
// one pass; leaves made by wotan_tensor_new stay. Roots that share nodes must
// be freed in the same call. An op none of whose inputs requires a gradient
// records no graph: its result is a leaf, freed with wotan_tensor_free.
@(export, link_name = "wotan_tensor_free_graph")
wotan_tensor_free_graph :: proc "c" (roots: [^]^Tensor, roots_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	r, ok := _slice(roots, roots_len)
	if !ok {return _fail_in(.Invalid_Argument, "wotan_tensor_free_graph", "roots is NULL or its length is negative")}
	wt.tensor_free_graph(..transmute([]^wt.Tensor)r)
	return .Ok
}

// The rows of the tensor's matrix (0 for NULL)
@(export, link_name = "wotan_tensor_rows")
wotan_tensor_rows :: proc "c" (t: ^Tensor) -> i64 {
	return 0 if t == nil else i64(t.value.data.rows)
}

// The columns of the tensor's matrix (0 for NULL)
@(export, link_name = "wotan_tensor_cols")
wotan_tensor_cols :: proc "c" (t: ^Tensor) -> i64 {
	return 0 if t == nil else i64(t.value.data.cols)
}

// The number of values (0 for NULL)
@(export, link_name = "wotan_tensor_numel")
wotan_tensor_numel :: proc "c" (t: ^Tensor) -> i64 {
	return 0 if t == nil else i64(t.value.data.rows * t.value.data.cols)
}

// The logical shape [n, c, h, w] into out_shape (4 values)
@(export, link_name = "wotan_tensor_shape")
wotan_tensor_shape :: proc "c" (t: ^Tensor, out_shape: [^]i64) -> Status {
	context = _context()
	_clear_error()
	if t == nil || out_shape == nil {return _fail_in(.Invalid_Argument, "wotan_tensor_shape", "t or out_shape is NULL")}
	for d in 0 ..< 4 {out_shape[d] = i64(t.value.shape[d])}
	return .Ok
}

// 1 if the tensor records gradients, else 0
@(export, link_name = "wotan_tensor_requires_grad")
wotan_tensor_requires_grad :: proc "c" (t: ^Tensor) -> i32 {
	return 1 if t != nil && t.value.requires_grad else 0
}

// Copies up to out_len values (row-major) into out and returns the number of
// values the tensor holds (0 for NULL).
@(export, link_name = "wotan_tensor_values")
wotan_tensor_values :: proc "c" (t: ^Tensor, out: [^]f64, out_len: i64) -> i64 {
	if t == nil {return 0}
	context = _context()
	v := wt.tensor_values(_tt(t))
	if out != nil && out_len > 0 {copy(out[:min(int(out_len), len(v))], v)}
	return i64(len(v))
}

// Copies up to out_len gradient values into out and returns the number of
// gradient values: 0 when the tensor holds no gradient (no backward pass reached
// it, or it does not require one).
@(export, link_name = "wotan_tensor_grad")
wotan_tensor_grad :: proc "c" (t: ^Tensor, out: [^]f64, out_len: i64) -> i64 {
	if t == nil {return 0}
	context = _context()
	if !wt.tensor_has_grad(_tt(t)) {return 0}
	g := wt.tensor_grad_values(_tt(t))
	if out != nil && out_len > 0 {copy(out[:min(int(out_len), len(g))], g)}
	return i64(len(g))
}

// Overwrites the values of the tensor (data_len must be its number of values),
// e.g. a parameter after an optimizer step. Results computed from it before
// keep the old values; compute them again.
@(export, link_name = "wotan_tensor_set_values")
wotan_tensor_set_values :: proc "c" (t: ^Tensor, data: [^]f64, data_len: i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_tensor_set_values"
	if t == nil {return _fail_in(.Invalid_Argument, fn, "t is NULL")}
	v, ok := _slice(data, data_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "data is NULL or its length is negative")}
	if len(v) != _numel(t) {return _fail_in(.Invalid_Argument, fn, "data_len must be the number of values")}
	copy(wt.tensor_values(_tt(t)), v)
	wt.tensor_mark_host_dirty(_tt(t))
	return .Ok
}

// The value of a one-element tensor (a loss)
@(export, link_name = "wotan_tensor_item")
wotan_tensor_item :: proc "c" (t: ^Tensor, out: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_tensor_item"
	if t == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "t or out is NULL")}
	if _numel(t) != 1 {return _fail_in(.Invalid_Argument, fn, "the tensor has more than one value")}
	out^ = wt.tensor_item(_tt(t))
	return .Ok
}

// Back-propagates from root: every tensor of its graph that requires a
// gradient adds d root / d tensor to its gradient (a root with several values
// is seeded with ones). Does nothing when root requires no gradient.
@(export, link_name = "wotan_tensor_backward")
wotan_tensor_backward :: proc "c" (root: ^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if root == nil {return _fail_in(.Invalid_Argument, "wotan_tensor_backward", "root is NULL")}
	wt.tensor_backward(_tt(root))
	return .Ok
}

// Back-propagates from root with grad (one value per value of root) as the
// upstream gradient.
@(export, link_name = "wotan_tensor_backward_with_grad")
wotan_tensor_backward_with_grad :: proc "c" (root: ^Tensor, grad: [^]f64, grad_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_tensor_backward_with_grad"
	if root == nil {return _fail_in(.Invalid_Argument, fn, "root is NULL")}
	g, ok := _slice(grad, grad_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "grad is NULL or its length is negative")}
	if len(g) != _numel(root) {return _fail_in(.Invalid_Argument, fn, "grad_len must be the number of values of root")}
	wt.tensor_backward_with_grad(_tt(root), g)
	return .Ok
}

// Sets the gradient to zeros (gradients accumulate over backward passes)
@(export, link_name = "wotan_tensor_zero_grad")
wotan_tensor_zero_grad :: proc "c" (t: ^Tensor) -> Status {
	context = _context()
	_clear_error()
	if t == nil {return _fail_in(.Invalid_Argument, "wotan_tensor_zero_grad", "t is NULL")}
	wt.tensor_zero_grad(_tt(t))
	return .Ok
}

// A copy of the values as a new leaf that requires no gradient
@(export, link_name = "wotan_tensor_detach")
wotan_tensor_detach :: proc "c" (t: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_detach", out, t); s != .Ok {return s}
	out^ = _th(wt.tensor_detach(_tt(t)))
	return .Ok
}

// ---------------------------------------------------------------------------
// Graph scopes
// ---------------------------------------------------------------------------

// A new graph scope (inactive); free it with wotan_tensor_scope_free.
@(export, link_name = "wotan_tensor_scope_new")
wotan_tensor_scope_new :: proc "c" () -> ^Tensor_Scope {
	context = _context()
	return new(Tensor_Scope)
}

// Makes the scope the active one of the calling thread: until
// wotan_tensor_scope_end, every op result made on this thread lives in its
// arena. no_grad non-zero records no graph (inference). Fails if the scope is
// already active.
@(export, link_name = "wotan_tensor_scope_begin")
wotan_tensor_scope_begin :: proc "c" (scope: ^Tensor_Scope, no_grad: i32) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_tensor_scope_begin"
	if scope == nil {return _fail_in(.Invalid_Argument, fn, "scope is NULL")}
	if scope.value.active {return _fail_in(.Invalid_Argument, fn, "the scope is already active")}
	wt.graph_begin(&scope.value, no_grad != 0)
	return .Ok
}

// Ends the scope and releases every op result made in it at once (they must
// not be used or freed afterwards; leaves stay). Fails unless the scope is the
// innermost active scope of the calling thread.
@(export, link_name = "wotan_tensor_scope_end")
wotan_tensor_scope_end :: proc "c" (scope: ^Tensor_Scope) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_tensor_scope_end"
	if scope == nil {return _fail_in(.Invalid_Argument, fn, "scope is NULL")}
	if wt.graph_active_scope() != &scope.value {return _fail_in(.Invalid_Argument, fn, "the scope is not the innermost active scope of this thread")}
	wt.graph_end(&scope.value)
	return .Ok
}

// Returns the scope's memory and frees it (NULL is ignored). Fails while the
// scope is active.
@(export, link_name = "wotan_tensor_scope_free")
wotan_tensor_scope_free :: proc "c" (scope: ^Tensor_Scope) -> Status {
	context = _context()
	_clear_error()
	if scope == nil {return .Ok}
	if scope.value.active {return _fail_in(.Invalid_Argument, "wotan_tensor_scope_free", "the scope is still active")}
	wt.graph_scope_destroy(&scope.value)
	free(scope)
	return .Ok
}

// ---------------------------------------------------------------------------
// Element-wise ops: the result has the shape of a
// ---------------------------------------------------------------------------

// a + b (same rows and columns)
@(export, link_name = "wotan_tensor_add")
wotan_tensor_add :: proc "c" (a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_add", a, b, out, .Matrix, wt.tensor_add)
}

// a - b (same rows and columns)
@(export, link_name = "wotan_tensor_sub")
wotan_tensor_sub :: proc "c" (a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_sub", a, b, out, .Matrix, wt.tensor_sub)
}

// a * b element-wise (same rows and columns)
@(export, link_name = "wotan_tensor_mul")
wotan_tensor_mul :: proc "c" (a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_mul", a, b, out, .Matrix, wt.tensor_mul)
}

// a / b element-wise (same rows and columns)
@(export, link_name = "wotan_tensor_div")
wotan_tensor_div :: proc "c" (a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_div", a, b, out, .Matrix, wt.tensor_div)
}

// a plus a 1 x D bias row added to every row: a has D columns, or is one row
// of a multiple of D values (a flattened sequence).
@(export, link_name = "wotan_tensor_add_bias")
wotan_tensor_add_bias :: proc "c" (a, bias: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_add_bias"
	if s := _begin(fn, out, a, bias); s != .Ok {return s}
	D := bias.value.data.cols
	ac := a.value.data.cols
	if bias.value.data.rows != 1 || !(ac == D || (a.value.data.rows == 1 && ac % D == 0)) {
		return _fail_in(.Invalid_Argument, fn, "bias must be 1 x D and a must have D columns (or one row of a multiple of D)")
	}
	out^ = _th(wt.tensor_add_bias(_tt(a), _tt(bias)))
	return .Ok
}

// x * gate[n] for every row n of x ([N, D]); gate holds at least N values
@(export, link_name = "wotan_tensor_gate_mul")
wotan_tensor_gate_mul :: proc "c" (x, gate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_gate_mul"
	if s := _begin(fn, out, x, gate); s != .Ok {return s}
	if _numel(gate) < x.value.shape[0] {return _fail_in(.Invalid_Argument, fn, "gate needs one value per row of x")}
	out^ = _th(wt.tensor_gate_mul(_tt(x), _tt(gate)))
	return .Ok
}

// a * scalar
@(export, link_name = "wotan_tensor_scale")
wotan_tensor_scale :: proc "c" (a: ^Tensor, scalar: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_scale", out, a); s != .Ok {return s}
	out^ = _th(wt.tensor_scale(_tt(a), scalar))
	return .Ok
}

// Each value clamped to [lo, hi]
@(export, link_name = "wotan_tensor_clamp")
wotan_tensor_clamp :: proc "c" (a: ^Tensor, lo, hi: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_clamp", out, a); s != .Ok {return s}
	out^ = _th(wt.tensor_clamp(_tt(a), lo, hi))
	return .Ok
}

// max(x, alpha x) (alpha: 0.01 in PyTorch)
@(export, link_name = "wotan_tensor_leaky_relu")
wotan_tensor_leaky_relu :: proc "c" (a: ^Tensor, alpha: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_leaky_relu", out, a); s != .Ok {return s}
	out^ = _th(wt.tensor_leaky_relu(_tt(a), alpha))
	return .Ok
}

// Inverted dropout: when training is non-zero, zeroes each value with
// probability drop_prob in [0, 1) and scales the rest by 1 / (1 - drop_prob);
// otherwise a copy. The random stream follows wotan_seed.
@(export, link_name = "wotan_tensor_dropout")
wotan_tensor_dropout :: proc "c" (a: ^Tensor, drop_prob: f64, training: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_dropout"
	if s := _begin(fn, out, a); s != .Ok {return s}
	if !(drop_prob >= 0 && drop_prob < 1) {return _fail_in(.Invalid_Argument, fn, "drop_prob must be in [0, 1)")}
	out^ = _th(wt.tensor_dropout(_tt(a), drop_prob, training != 0))
	return .Ok
}

// max(x, 0)
@(export, link_name = "wotan_tensor_relu")
wotan_tensor_relu :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_relu", a, out, wt.tensor_relu)
}

// GELU with the exact normal CDF
@(export, link_name = "wotan_tensor_gelu")
wotan_tensor_gelu :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_gelu", a, out, wt.tensor_gelu)
}

// GELU with the tanh approximation
@(export, link_name = "wotan_tensor_gelu_tanh")
wotan_tensor_gelu_tanh :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_gelu_tanh", a, out, wt.tensor_gelu_tanh)
}

// 1 / (1 + exp(-x))
@(export, link_name = "wotan_tensor_sigmoid")
wotan_tensor_sigmoid :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_sigmoid", a, out, wt.tensor_sigmoid)
}

// tanh(x)
@(export, link_name = "wotan_tensor_tanh")
wotan_tensor_tanh :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_tanh", a, out, wt.tensor_tanh)
}

// log(1 + exp(x))
@(export, link_name = "wotan_tensor_softplus")
wotan_tensor_softplus :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_softplus", a, out, wt.tensor_softplus)
}

// -x
@(export, link_name = "wotan_tensor_neg")
wotan_tensor_neg :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_neg", a, out, wt.tensor_neg)
}

// exp(x)
@(export, link_name = "wotan_tensor_exp")
wotan_tensor_exp :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_exp", a, out, wt.tensor_exp)
}

// log(x)
@(export, link_name = "wotan_tensor_log")
wotan_tensor_log :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_log", a, out, wt.tensor_log)
}

// sqrt(x)
@(export, link_name = "wotan_tensor_sqrt")
wotan_tensor_sqrt :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_sqrt", a, out, wt.tensor_sqrt)
}

// |x|
@(export, link_name = "wotan_tensor_abs")
wotan_tensor_abs :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_abs", a, out, wt.tensor_abs)
}

// sin(x)
@(export, link_name = "wotan_tensor_sin")
wotan_tensor_sin :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_sin", a, out, wt.tensor_sin)
}

// cos(x)
@(export, link_name = "wotan_tensor_cos")
wotan_tensor_cos :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_cos", a, out, wt.tensor_cos)
}

// sign(x) (gradient 0)
@(export, link_name = "wotan_tensor_sign")
wotan_tensor_sign :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_sign", a, out, wt.tensor_sign)
}

// log Γ(x) (gradient: digamma)
@(export, link_name = "wotan_tensor_lgamma")
wotan_tensor_lgamma :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_lgamma", a, out, wt.tensor_lgamma)
}

// The standard normal CDF Φ(x)
@(export, link_name = "wotan_tensor_norm_cdf")
wotan_tensor_norm_cdf :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_norm_cdf", a, out, wt.tensor_norm_cdf)
}

// ---------------------------------------------------------------------------
// Reductions and rows
// ---------------------------------------------------------------------------

// The sum of all values (1 x 1)
@(export, link_name = "wotan_tensor_sum")
wotan_tensor_sum :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_sum", a, out, wt.tensor_sum)
}

// The mean of all values (1 x 1)
@(export, link_name = "wotan_tensor_mean")
wotan_tensor_mean :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_mean", a, out, wt.tensor_mean)
}

// The row sums of an [N, D] tensor (N x 1)
@(export, link_name = "wotan_tensor_sum_dim1")
wotan_tensor_sum_dim1 :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_sum_dim1", a, out, wt.tensor_sum_dim1)
}

// log Σ exp over each row of num_actions values of a [batch, num_actions]
// tensor (batch x 1)
@(export, link_name = "wotan_tensor_logsumexp_dim1")
wotan_tensor_logsumexp_dim1 :: proc "c" (q: ^Tensor, num_actions: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_logsumexp_dim1"
	if s := _begin(fn, out, q); s != .Ok {return s}
	if num_actions < 1 || i64(q.value.shape[0]) * num_actions > i64(_numel(q)) {
		return _fail_in(.Invalid_Argument, fn, "num_actions must be at least 1 and shape[0] * num_actions at most the number of values")
	}
	out^ = _th(wt.tensor_logsumexp_dim1(_tt(q), int(num_actions)))
	return .Ok
}

// Softmax over the last dimension of the logical shape
@(export, link_name = "wotan_tensor_softmax")
wotan_tensor_softmax :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_softmax", a, out, wt.tensor_softmax)
}

// Log-softmax over the last dimension of the logical shape
@(export, link_name = "wotan_tensor_log_softmax")
wotan_tensor_log_softmax :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_log_softmax", a, out, wt.tensor_log_softmax)
}

// -Σ p log p over all values with p > 1e-10 (1 x 1)
@(export, link_name = "wotan_tensor_entropy")
wotan_tensor_entropy :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_entropy", a, out, wt.tensor_entropy)
}

// Σ mask[i] · x over the values of x grouped by mask position: x holds a
// multiple of mask_len values, consecutive blocks belong to one mask entry
// (1 x 1).
@(export, link_name = "wotan_tensor_masked_sum")
wotan_tensor_masked_sum :: proc "c" (x: ^Tensor, mask: [^]f64, mask_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _masked("wotan_tensor_masked_sum", x, mask, mask_len, out, false)
}

// The masked sum divided by Σ mask times the block size; the mask must sum to
// more than 0.
@(export, link_name = "wotan_tensor_masked_mean")
wotan_tensor_masked_mean :: proc "c" (x: ^Tensor, mask: [^]f64, mask_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _masked("wotan_tensor_masked_mean", x, mask, mask_len, out, true)
}

@(private = "file")
_masked :: proc(fn: string, x: ^Tensor, mask: [^]f64, mask_len: i64, out: ^^Tensor, mean: bool) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin(fn, out, x); s != .Ok {return s}
	m, ok := _slice(mask, mask_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "mask is NULL or its length is negative")}
	if len(m) == 0 || _numel(x) % len(m) != 0 {return _fail_in(.Invalid_Argument, fn, "mask_len must divide the number of values of x")}
	if mean {
		total := 0.0
		for v in m {total += v}
		if !(total > 0) {return _fail_in(.Invalid_Argument, fn, "the mask must sum to more than 0")}
		out^ = _th(wt.tensor_masked_mean(_tt(x), m))
	} else {
		out^ = _th(wt.tensor_masked_sum(_tt(x), m))
	}
	return .Ok
}

// A 0/1 mask of the k largest values in each row of an [N, E] tensor
// (1 <= k <= E); no gradient flows through it.
@(export, link_name = "wotan_tensor_top_k_mask")
wotan_tensor_top_k_mask :: proc "c" (probs: ^Tensor, k: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_top_k_mask"
	if s := _begin(fn, out, probs); s != .Ok {return s}
	if k < 1 || k > i64(probs.value.shape[1]) {return _fail_in(.Invalid_Argument, fn, "k must be in 1 ..= shape[1]")}
	out^ = _th(wt.tensor_top_k_mask(_tt(probs), int(k)))
	return .Ok
}

// ---------------------------------------------------------------------------
// Matrices and shapes
// ---------------------------------------------------------------------------

// a @ b: a has as many columns as b has rows, or is one row of a multiple of
// b's rows (a flattened sequence, each block multiplied).
@(export, link_name = "wotan_tensor_matmul")
wotan_tensor_matmul :: proc "c" (a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_matmul"
	if s := _begin(fn, out, a, b); s != .Ok {return s}
	if !_inner_ok(a, b) {return _fail_in(.Invalid_Argument, fn, "the columns of a must match the rows of b")}
	out^ = _th(wt.tensor_matmul(_tt(a), _tt(b)))
	return .Ok
}

@(private = "file")
_inner_ok :: proc(a, b: ^Tensor) -> bool {
	k, ac := b.value.data.rows, a.value.data.cols
	return ac == k || (a.value.data.rows == 1 && ac % k == 0)
}

// x @ w + b: a dense layer; b is a 1 x out row, or NULL for none.
@(export, link_name = "wotan_tensor_linear")
wotan_tensor_linear :: proc "c" (x, w, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_linear"
	if s := _begin(fn, out, x, w); s != .Ok {return s}
	if !_inner_ok(x, w) {return _fail_in(.Invalid_Argument, fn, "the columns of x must match the rows of w")}
	if b != nil && (b.value.data.rows != 1 || b.value.data.cols != w.value.data.cols) {
		return _fail_in(.Invalid_Argument, fn, "b must be 1 x (columns of w)")
	}
	out^ = _th(wt.tensor_linear(_tt(x), _tt(w), _tt(b)))
	return .Ok
}

// The transpose of the matrix
@(export, link_name = "wotan_tensor_transpose")
wotan_tensor_transpose :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_transpose", a, out, wt.tensor_transpose)
}

// [n, c, h, w] to [n, c*h*w]
@(export, link_name = "wotan_tensor_flatten")
wotan_tensor_flatten :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _unary("wotan_tensor_flatten", a, out, wt.tensor_flatten)
}

// The same values under the logical shape [n, c, h, w] (same number of values)
@(export, link_name = "wotan_tensor_reshape")
wotan_tensor_reshape :: proc "c" (a: ^Tensor, n, c, h, w: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_reshape"
	if s := _begin(fn, out, a); s != .Ok {return s}
	LIM :: i64(max(i32))
	if n < 1 || c < 1 || h < 1 || w < 1 || n > LIM || c > LIM || h > LIM || w > LIM || n * c * h * w != i64(_numel(a)) {
		return _fail_in(.Invalid_Argument, fn, "the dimensions must be at least 1 and multiply to the number of values")
	}
	out^ = _th(wt.tensor_reshape(_tt(a), {int(n), int(c), int(h), int(w)}))
	return .Ok
}

// The columns start ..< start + count of an [N, C] matrix
@(export, link_name = "wotan_tensor_slice_cols")
wotan_tensor_slice_cols :: proc "c" (a: ^Tensor, start, count: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_slice_cols"
	if s := _begin(fn, out, a); s != .Ok {return s}
	if start < 0 || count < 1 || start + count > i64(a.value.data.cols) {return _fail_in(.Invalid_Argument, fn, "the columns are out of range")}
	out^ = _th(wt.tensor_slice_cols(_tt(a), int(start), int(count)))
	return .Ok
}

// The tensors joined along dimension dim (0 ..= 3) of their logical shapes;
// the other dimensions must agree. The result is one row of all values with
// the joined logical shape.
@(export, link_name = "wotan_tensor_concat")
wotan_tensor_concat :: proc "c" (tensors: [^]^Tensor, tensors_len: i64, dim: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_concat"
	if s := _begin(fn, out); s != .Ok {return s}
	ts, ok := _slice(tensors, tensors_len)
	if !ok || len(ts) == 0 {return _fail_in(.Invalid_Argument, fn, "tensors is NULL or empty")}
	if dim < 0 || dim > 3 {return _fail_in(.Invalid_Argument, fn, "dim must be in 0 ..= 3")}
	for x in ts {
		if x == nil {return _fail_in(.Invalid_Argument, fn, "a tensor is NULL")}
		for d in 0 ..< 4 {
			if i64(d) != dim && x.value.shape[d] != ts[0].value.shape[d] {return _fail_in(.Invalid_Argument, fn, "the shapes differ outside dim")}
		}
	}
	out^ = _th(wt.tensor_concat(transmute([]^wt.Tensor)ts, int(dim)))
	return .Ok
}

// The lower Cholesky factor of a square symmetric matrix (NaN everywhere when
// it is not positive definite)
@(export, link_name = "wotan_tensor_cholesky")
wotan_tensor_cholesky :: proc "c" (a: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_cholesky"
	if s := _begin(fn, out, a); s != .Ok {return s}
	if a.value.data.rows != a.value.data.cols {return _fail_in(.Invalid_Argument, fn, "a must be square")}
	out^ = _th(wt.tensor_cholesky(_tt(a)))
	return .Ok
}

// Solves L X = B (transpose non-zero: Lᵀ X = B) for a lower-triangular n x n L
// and an n x m B.
@(export, link_name = "wotan_tensor_triangular_solve")
wotan_tensor_triangular_solve :: proc "c" (lt, b: ^Tensor, transpose: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_triangular_solve"
	if s := _begin(fn, out, lt, b); s != .Ok {return s}
	n := lt.value.data.rows
	if lt.value.data.cols != n || b.value.data.rows != n {return _fail_in(.Invalid_Argument, fn, "L must be n x n and B n x m")}
	out^ = _th(wt.tensor_triangular_solve(_tt(lt), _tt(b), transpose != 0))
	return .Ok
}

// ---------------------------------------------------------------------------
// Losses: a 1 x 1 result
// ---------------------------------------------------------------------------

// The mean squared error (same rows and columns)
@(export, link_name = "wotan_tensor_mse_loss")
wotan_tensor_mse_loss :: proc "c" (pred, target: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_mse_loss", pred, target, out, .Matrix, proc(a, b: ^wt.Tensor) -> ^wt.Tensor {return wt.tensor_mse_loss(a, b)})
}

// The mean absolute error (same number of values)
@(export, link_name = "wotan_tensor_l1_loss")
wotan_tensor_l1_loss :: proc "c" (pred, target: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_l1_loss", pred, target, out, .Numel, proc(a, b: ^wt.Tensor) -> ^wt.Tensor {return wt.tensor_l1_loss(a, b)})
}

// The binary cross-entropy of probabilities pred against 0/1 targets (same
// rows and columns; pred clipped to [1e-7, 1 - 1e-7])
@(export, link_name = "wotan_tensor_binary_cross_entropy")
wotan_tensor_binary_cross_entropy :: proc "c" (pred, target: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_binary_cross_entropy", pred, target, out, .Matrix, wt.tensor_binary_cross_entropy)
}

// The binary cross-entropy as in tensor_bce_loss (same number of values)
@(export, link_name = "wotan_tensor_bce_loss")
wotan_tensor_bce_loss :: proc "c" (prediction, target: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_bce_loss", prediction, target, out, .Numel, wt.tensor_bce_loss)
}

// The KL divergence of N(mu, exp(log_var)) from N(0, 1), summed over the last
// dimension and averaged over the rest (same number of values)
@(export, link_name = "wotan_tensor_kl_divergence")
wotan_tensor_kl_divergence :: proc "c" (mu, log_var: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _binary("wotan_tensor_kl_divergence", mu, log_var, out, .Numel, proc(a, b: ^wt.Tensor) -> ^wt.Tensor {return wt.tensor_kl_divergence(a, b)})
}

// The cross-entropy of logits [N, C] against class indices (one per row, each
// in 0 ..< C), averaged over the rows; a single row of N * C values is read as
// N rows.
@(export, link_name = "wotan_tensor_cross_entropy_loss")
wotan_tensor_cross_entropy_loss :: proc "c" (logits: ^Tensor, targets: [^]i64, targets_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_cross_entropy_loss"
	if s := _begin(fn, out, logits); s != .Ok {return s}
	tg, ok := _slice(targets, targets_len)
	if !ok || len(tg) == 0 {return _fail_in(.Invalid_Argument, fn, "targets is NULL or empty")}
	N, C := logits.value.data.rows, logits.value.data.cols
	if N == 1 && C > len(tg) && C % len(tg) == 0 {C, N = C / len(tg), len(tg)}
	if N != len(tg) {return _fail_in(.Invalid_Argument, fn, "needs one target per row of logits")}
	for v in tg {if v < 0 || v >= i64(C) {return _fail_in(.Invalid_Argument, fn, "a target is outside 0 ..< C")}}
	out^ = _th(wt.tensor_cross_entropy_loss(_tt(logits), transmute([]int)tg))
	return .Ok
}

// The negative Sharpe ratio (mean - risk_free_rate) / std of the returns
@(export, link_name = "wotan_tensor_sharpe_loss")
wotan_tensor_sharpe_loss :: proc "c" (returns: ^Tensor, risk_free_rate: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_sharpe_loss", out, returns); s != .Ok {return s}
	out^ = _th(wt.tensor_sharpe_loss(_tt(returns), risk_free_rate))
	return .Ok
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

// The most values an op may create from integer arguments (2^28, 2 GiB):
// paddings, lengths and the work buffers of convolutions above it are refused,
// as an allocation that fails would end the process.
TENSOR_MAX_NUMEL :: 1 << 28

// whether every factor is in 0 ..= TENSOR_MAX_NUMEL and so is their product
@(private = "file")
_fits :: proc(xs: ..i64) -> bool {
	p: i64 = 1
	for x in xs {
		if x < 0 || x > TENSOR_MAX_NUMEL {return false}
		p *= x
		if p > TENSOR_MAX_NUMEL {return false}
	}
	return true
}

@(private = "file")
_shape :: proc(t: ^Tensor) -> [4]i64 {
	s := t.value.shape
	return {i64(s[0]), i64(s[1]), i64(s[2]), i64(s[3])}
}

// How wotan_tensor_pad_time fills the new steps (torch's pad modes): zeros,
// the mirror image without the edge step, or copies of the edge step
Tensor_Time_Pad :: enum i32 {
	Zero      = 0,
	Reflect   = 1,
	Replicate = 2,
}

// How wotan_tensor_ctc_loss reduces the losses of a batch (torch's reduction)
Tensor_Loss_Reduction :: enum i32 {
	Mean = 0, // each loss divided by its target length, then averaged
	Sum  = 1,
	None = 2, // the losses [batch]
}

@(private = "file")
_pool :: proc(fn: string, input: ^Tensor, kh, kw, stride: i64, out: ^^Tensor, avg: bool) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin(fn, out, input); s != .Ok {return s}
	sh := _shape(input)
	if kh < 1 || kw < 1 || stride < 1 || kh > sh[2] || kw > sh[3] {
		return _fail_in(.Invalid_Argument, fn, "the kernel must be 1 ..= H by 1 ..= W and the stride at least 1")
	}
	k, s := int(kh), int(stride)
	out^ = _th(wt.tensor_avg_pool2d(_tt(input), k, int(kw), s) if avg else wt.tensor_max_pool2d(_tt(input), k, int(kw), s))
	return .Ok
}

// Max pooling of [n, c, h, w] with a kh x kw kernel: [n, c, (h - kh) / stride
// + 1, (w - kw) / stride + 1]
@(export, link_name = "wotan_tensor_max_pool2d")
wotan_tensor_max_pool2d :: proc "c" (input: ^Tensor, kh, kw, stride: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _pool("wotan_tensor_max_pool2d", input, kh, kw, stride, out, false)
}

// Average pooling of [n, c, h, w], as wotan_tensor_max_pool2d
@(export, link_name = "wotan_tensor_avg_pool2d")
wotan_tensor_avg_pool2d :: proc "c" (input: ^Tensor, kh, kw, stride: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _pool("wotan_tensor_avg_pool2d", input, kh, kw, stride, out, true)
}

// 2-D convolution of input [n, c_in, h, w] with weight [c_out, c_in, kh, kw]
// and bias [1, c_out] (or NULL): strides at least 1, paddings not negative;
// [n, c_out, (h + 2 pad_h - kh) / stride_h + 1, (w + 2 pad_w - kw) / stride_w + 1]
@(export, link_name = "wotan_tensor_conv2d")
wotan_tensor_conv2d :: proc "c" (input, weight, bias: ^Tensor, stride_h, stride_w, pad_h, pad_w: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_conv2d"
	if s := _begin(fn, out, input, weight); s != .Ok {return s}
	x, w := _shape(input), _shape(weight)
	if w[1] != x[1] {return _fail_in(.Invalid_Argument, fn, "weight must be [c_out, c_in, kh, kw] with the c_in of input")}
	if bias != nil && i64(_numel(bias)) != w[0] {return _fail_in(.Invalid_Argument, fn, "bias must hold c_out values")}
	if stride_h < 1 || stride_w < 1 || pad_h < 0 || pad_w < 0 || !_fits(pad_h, pad_w) || x[2] + 2 * pad_h < w[2] || x[3] + 2 * pad_w < w[3] {
		return _fail_in(.Invalid_Argument, fn, "strides must be at least 1, paddings 0 ..= 2^28, and the padded input at least the kernel")
	}
	oh, ow := (x[2] + 2 * pad_h - w[2]) / stride_h + 1, (x[3] + 2 * pad_w - w[3]) / stride_w + 1
	if !_fits(x[0], x[1] * w[2] * w[3], oh, ow) || !_fits(x[0], w[0], oh, ow) {
		return _fail_in(.Invalid_Argument, fn, "the output or its work buffer exceeds 2^28 values")
	}
	out^ = _th(wt.tensor_conv2d(_tt(input), _tt(weight), _tt(bias), int(stride_h), int(pad_h), stride_w = int(stride_w), pad_w = int(pad_w)))
	return .Ok
}

// 1-D convolution of a channels-last sequence x [batch, t, c_in] with weight
// [c_out, c_in / groups, k] (torch's layout) and bias [1, c_out] (or NULL);
// [batch, t_out, c_out] with t_out = (t + pad_left + pad_right - dilation (k -
// 1) - 1) / stride + 1, as torch's conv1d
@(export, link_name = "wotan_tensor_conv1d")
wotan_tensor_conv1d :: proc "c" (x, weight, bias: ^Tensor, dilation, pad_left, pad_right, stride, groups: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_conv1d"
	if s := _begin(fn, out, x, weight); s != .Ok {return s}
	xs, ws := _shape(x), _shape(weight)
	B, T, C_in, C_out, K := xs[0], xs[1], xs[2], ws[0], ws[2]
	if xs[3] != 1 {return _fail_in(.Invalid_Argument, fn, "x must be [batch, t, c_in]")}
	if groups < 1 || C_in % groups != 0 || C_out % groups != 0 {return _fail_in(.Invalid_Argument, fn, "groups must divide c_in and c_out")}
	if ws[1] != C_in / groups || ws[3] != 1 {return _fail_in(.Invalid_Argument, fn, "weight must be [c_out, c_in / groups, k]")}
	if bias != nil && i64(_numel(bias)) != C_out {return _fail_in(.Invalid_Argument, fn, "bias must hold c_out values")}
	if dilation < 1 || stride < 1 || pad_left < 0 || pad_right < 0 || !_fits(dilation, K) || !_fits(pad_left) || !_fits(pad_right) {
		return _fail_in(.Invalid_Argument, fn, "dilation and stride must be at least 1, paddings 0 ..= 2^28")
	}
	span := T + pad_left + pad_right - dilation * (K - 1)
	if span < 1 {return _fail_in(.Invalid_Argument, fn, "the padded sequence is shorter than the receptive field")}
	t_out := (span - 1) / stride + 1
	if !_fits(B, t_out, C_out) || !_fits(B, t_out, K, C_in) || !_fits(B, T + pad_left + pad_right, C_in) {
		return _fail_in(.Invalid_Argument, fn, "the output or its work buffer exceeds 2^28 values")
	}
	out^ = _th(wt.tensor_conv1d(_tt(x), _tt(weight), _tt(bias), int(dilation), int(pad_left), int(pad_right), int(stride), int(groups)))
	return .Ok
}

// Batch normalisation of [n, c, h, w] per channel with weight, bias,
// running_mean and running_var of c values each. training non-zero uses the
// batch statistics and updates the running ones in place (momentum, torch's
// unbiased running variance); otherwise the running statistics are used.
@(export, link_name = "wotan_tensor_batch_norm_2d")
wotan_tensor_batch_norm_2d :: proc "c" (input, weight, bias, running_mean, running_var: ^Tensor, training: i32, momentum, eps: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_batch_norm_2d"
	if s := _begin(fn, out, input, weight, bias, running_mean, running_var); s != .Ok {return s}
	C := input.value.shape[1]
	for p in ([]^Tensor{weight, bias, running_mean, running_var}) {
		if _numel(p) != C {return _fail_in(.Invalid_Argument, fn, "weight, bias, running_mean and running_var must hold c values each")}
	}
	out^ = _th(wt.tensor_batch_norm_2d(_tt(input), _tt(weight), _tt(bias), _tt(running_mean), _tt(running_var), training != 0, momentum, eps))
	return .Ok
}

// Layer normalisation of every row of d values, with gamma and beta [1, d]:
// input has d columns, or is one row of a multiple of d values.
@(export, link_name = "wotan_tensor_layer_norm")
wotan_tensor_layer_norm :: proc "c" (input, gamma, beta: ^Tensor, eps: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_layer_norm"
	if s := _begin(fn, out, input, gamma, beta); s != .Ok {return s}
	d := gamma.value.data.cols
	ic := input.value.data.cols
	if gamma.value.data.rows != 1 || beta.value.data.rows != 1 || beta.value.data.cols != d || !(ic == d || (input.value.data.rows == 1 && ic % d == 0)) {
		return _fail_in(.Invalid_Argument, fn, "gamma and beta must be [1, d] and input have d columns (or one row of a multiple of d)")
	}
	out^ = _th(wt.tensor_layer_norm(_tt(input), _tt(gamma), _tt(beta), eps))
	return .Ok
}

// RMS normalisation of every d values with gamma [1, d] (the number of values
// of input a multiple of d)
@(export, link_name = "wotan_tensor_rms_norm")
wotan_tensor_rms_norm :: proc "c" (input, gamma: ^Tensor, eps: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_rms_norm"
	if s := _begin(fn, out, input, gamma); s != .Ok {return s}
	if gamma.value.data.rows != 1 || _numel(input) % gamma.value.data.cols != 0 {
		return _fail_in(.Invalid_Argument, fn, "gamma must be [1, d] and the values of input a multiple of d")
	}
	out^ = _th(wt.tensor_rms_norm(_tt(input), _tt(gamma), eps))
	return .Ok
}

// The rows of weight [vocab, dim] picked by the indices in input [batch, seq]
// (values 0 ..< vocab): [1, batch * seq * dim], logical [batch, seq, dim]
@(export, link_name = "wotan_tensor_embedding")
wotan_tensor_embedding :: proc "c" (input, weight: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_embedding"
	if s := _begin(fn, out, input, weight); s != .Ok {return s}
	ws := weight.value.shape
	if ws[2] != 1 || ws[3] != 1 {return _fail_in(.Invalid_Argument, fn, "weight must be [vocab, dim]")}
	n := input.value.shape[0] * input.value.shape[1]
	for v in wt.tensor_values(_tt(input))[:n] {
		if !(v >= 0 && v < f64(ws[0])) {return _fail_in(.Invalid_Argument, fn, "an index is outside 0 ..< vocab")}
	}
	out^ = _th(wt.tensor_embedding(_tt(input), _tt(weight)))
	return .Ok
}

// the sizes of a recurrent cell with G gates: x [batch, seq, in], w_ih [in,
// G·H], w_hh [H, G·H], bias G·H (an RNN: H) values, h_0 (and c_0) batch·H
@(private = "file")
_recurrent_bad :: proc(x, h_0, c_0, w_ih, w_hh, bias: ^Tensor, G, bias_n: int) -> bool {
	xs, ws := x.value.shape, w_ih.value.shape
	if xs[3] != 1 || ws[0] != xs[2] || ws[2] != 1 || ws[3] != 1 || ws[1] % G != 0 {return true}
	H := ws[1] / G
	if _numel(w_hh) != H * G * H || _numel(bias) != bias_n * H || _numel(h_0) != xs[0] * H {return true}
	return c_0 != nil && _numel(c_0) != xs[0] * H
}

// An Elman RNN over x [batch, seq, in]: h_t = tanh(x_t w_ih + h_{t-1} w_hh +
// bias) with w_ih [in, H], w_hh [H, H], bias H values and h_0 [batch, H]; the
// states [batch, seq, H]
@(export, link_name = "wotan_tensor_rnn")
wotan_tensor_rnn :: proc "c" (x, h_0, w_ih, w_hh, bias: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_rnn"
	if s := _begin(fn, out, x, h_0, w_ih, w_hh, bias); s != .Ok {return s}
	if _recurrent_bad(x, h_0, nil, w_ih, w_hh, bias, 1, 1) {return _fail_in(.Invalid_Argument, fn, "the sizes of x, h_0, w_ih, w_hh and bias do not agree")}
	out^ = _th(wt.tensor_rnn(_tt(x), _tt(h_0), _tt(w_ih), _tt(w_hh), _tt(bias)))
	return .Ok
}

// A GRU over x [batch, seq, in] with w_ih [in, 3H], w_hh [H, 3H] (gates r, z,
// n), bias 3H values, bias_hn H values (torch's b_hn inside r ⊙ (...); NULL:
// none) and h_0 [batch, H]; the states [batch, seq, H]
@(export, link_name = "wotan_tensor_gru")
wotan_tensor_gru :: proc "c" (x, h_0, w_ih, w_hh, bias, bias_hn: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_gru"
	if s := _begin(fn, out, x, h_0, w_ih, w_hh, bias); s != .Ok {return s}
	if _recurrent_bad(x, h_0, nil, w_ih, w_hh, bias, 3, 3) || (bias_hn != nil && _numel(bias_hn) != w_ih.value.shape[1] / 3) {
		return _fail_in(.Invalid_Argument, fn, "the sizes of x, h_0, w_ih, w_hh, bias and bias_hn do not agree")
	}
	out^ = _th(wt.tensor_gru(_tt(x), _tt(h_0), _tt(w_ih), _tt(w_hh), _tt(bias), _tt(bias_hn)))
	return .Ok
}

// An LSTM over x [batch, seq, in] with w_ih [in, 4H], w_hh [H, 4H] (gates i,
// f, g, o), bias 4H values, h_0 and c_0 [batch, H]; the hidden states [batch,
// seq, H]
@(export, link_name = "wotan_tensor_lstm")
wotan_tensor_lstm :: proc "c" (x, h_0, c_0, w_ih, w_hh, bias: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_lstm"
	if s := _begin(fn, out, x, h_0, c_0, w_ih, w_hh, bias); s != .Ok {return s}
	if _recurrent_bad(x, h_0, c_0, w_ih, w_hh, bias, 4, 4) {return _fail_in(.Invalid_Argument, fn, "the sizes of x, h_0, c_0, w_ih, w_hh and bias do not agree")}
	out^ = _th(wt.tensor_lstm(_tt(x), _tt(h_0), _tt(c_0), _tt(w_ih), _tt(w_hh), _tt(bias)))
	return .Ok
}

// A selective state-space scan (Mamba): x and delta [batch, seq, d_model], a
// [d_model, d_state], b and c [batch, seq, d_state], h_0 batch·d_model·d_state
// values, d d_model values; y [batch, seq, d_model]
@(export, link_name = "wotan_tensor_ssm")
wotan_tensor_ssm :: proc "c" (x, h_0, a, b, c, delta, d: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_ssm"
	if s := _begin(fn, out, x, h_0, a, b, c, delta, d); s != .Ok {return s}
	xs, as := x.value.shape, a.value.shape
	B, S, D, N := xs[0], xs[1], xs[2], as[1]
	if xs[3] != 1 || as[0] != D || as[2] != 1 || as[3] != 1 || _numel(h_0) != B * D * N || _numel(b) != B * S * N ||
	   _numel(c) != B * S * N || _numel(delta) != B * S * D || _numel(d) != D {
		return _fail_in(.Invalid_Argument, fn, "the sizes of x, h_0, a, b, c, delta and d do not agree")
	}
	if !_fits(i64(B), i64(S), i64(D), i64(N)) {return _fail_in(.Invalid_Argument, fn, "the saved states exceed TENSOR_MAX_NUMEL values")}
	out^ = _th(wt.tensor_ssm(_tt(x), _tt(h_0), _tt(a), _tt(b), _tt(c), _tt(delta), _tt(d)))
	return .Ok
}

// q [batch, seq_q, d_k], k [batch, seq_k, d_k], v [batch, seq_k, d_v]
@(private = "file")
_qkv_bad :: proc(q, k, v: ^Tensor) -> bool {
	qs, ks, vs := q.value.shape, k.value.shape, v.value.shape
	return qs[3] != 1 || ks[3] != 1 || vs[3] != 1 || ks[0] != qs[0] || vs[0] != qs[0] || ks[2] != qs[2] || vs[1] != ks[1]
}

// softmax(q kᵀ / √d_k) v for q [batch, seq_q, d_k], k [batch, seq_k, d_k] and
// v [batch, seq_k, d_v]: [batch, seq_q, d_v]
@(export, link_name = "wotan_tensor_scaled_dot_product_attention")
wotan_tensor_scaled_dot_product_attention :: proc "c" (q, k, v: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_scaled_dot_product_attention"
	if s := _begin(fn, out, q, k, v); s != .Ok {return s}
	if _qkv_bad(q, k, v) {return _fail_in(.Invalid_Argument, fn, "q, k and v must be [batch, seq_q, d_k], [batch, seq_k, d_k] and [batch, seq_k, d_v]")}
	out^ = _th(wt.tensor_scaled_dot_product_attention(_tt(q), _tt(k), _tt(v)))
	return .Ok
}

// Attention with an additive mask added to the scaled scores: seq_q·seq_k
// values for every sequence, or batch·seq_q·seq_k (-1e9 hides a key)
@(export, link_name = "wotan_tensor_masked_scaled_dot_product_attention")
wotan_tensor_masked_scaled_dot_product_attention :: proc "c" (q, k, v: ^Tensor, mask: [^]f64, mask_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_masked_scaled_dot_product_attention"
	if s := _begin(fn, out, q, k, v); s != .Ok {return s}
	if _qkv_bad(q, k, v) {return _fail_in(.Invalid_Argument, fn, "q, k and v must be [batch, seq_q, d_k], [batch, seq_k, d_k] and [batch, seq_k, d_v]")}
	m, ok := _slice(mask, mask_len)
	n := q.value.shape[1] * k.value.shape[1]
	if !ok || (len(m) != n && len(m) != q.value.shape[0] * n) {return _fail_in(.Invalid_Argument, fn, "mask must hold seq_q * seq_k or batch * seq_q * seq_k values")}
	out^ = _th(wt.tensor_masked_scaled_dot_product_attention(_tt(q), _tt(k), _tt(v), m))
	return .Ok
}

// Attention computed in tiles with an online softmax (the same values, less
// memory); causal non-zero hides the keys after each query.
@(export, link_name = "wotan_tensor_flash_attention")
wotan_tensor_flash_attention :: proc "c" (q, k, v: ^Tensor, causal: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_flash_attention"
	if s := _begin(fn, out, q, k, v); s != .Ok {return s}
	if _qkv_bad(q, k, v) {return _fail_in(.Invalid_Argument, fn, "q, k and v must be [batch, seq_q, d_k], [batch, seq_k, d_k] and [batch, seq_k, d_v]")}
	out^ = _th(wt.tensor_flash_attention(_tt(q), _tt(k), _tt(v), causal != 0))
	return .Ok
}

// The attention step of multi-head attention on projected q [batch, seq_q,
// heads·head_dim] and k, v [batch, seq_k, heads·head_dim]; head h is columns
// h·head_dim ..< (h + 1)·head_dim. Optional (NULL, 0 for none): an additive
// mask of seq_q·seq_k or batch·heads·seq_q·seq_k values, or key_padding of
// batch·seq_k values (1 attend, 0 hidden), not both. flash uses tiled
// attention (no mask); causal needs flash or key_padding.
@(export, link_name = "wotan_tensor_multi_head_attention")
wotan_tensor_multi_head_attention :: proc "c" (
	q, k, v: ^Tensor,
	batch, seq_q, seq_k, num_heads, head_dim: i64,
	mask: [^]f64,
	mask_len: i64,
	flash, causal: i32,
	key_padding: [^]f64,
	key_padding_len: i64,
	out: ^^Tensor,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_multi_head_attention"
	if s := _begin(fn, out, q, k, v); s != .Ok {return s}
	if batch < 1 || seq_q < 1 || seq_k < 1 || num_heads < 1 || head_dim < 1 || !_fits(batch, num_heads, seq_q, seq_k) || !_fits(batch, max(seq_q, seq_k), num_heads, head_dim) {
		return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and the scores at most 2^28 values")
	}
	d := num_heads * head_dim
	if i64(_numel(q)) != batch * seq_q * d || i64(_numel(k)) != batch * seq_k * d || i64(_numel(v)) != batch * seq_k * d {
		return _fail_in(.Invalid_Argument, fn, "q must hold batch * seq_q * heads * head_dim values, k and v batch * seq_k * heads * head_dim")
	}
	m, mok := _slice(mask, mask_len)
	kp, kok := _slice(key_padding, key_padding_len)
	if !mok || !kok {return _fail_in(.Invalid_Argument, fn, "mask or key_padding is NULL with a length, or its length is negative")}
	n := seq_q * seq_k
	switch {
	case m != nil && kp != nil:
		return _fail_in(.Invalid_Argument, fn, "give mask or key_padding, not both")
	case flash != 0 && (m != nil || kp != nil):
		return _fail_in(.Invalid_Argument, fn, "flash attention takes no mask")
	case causal != 0 && flash == 0 && kp == nil:
		return _fail_in(.Invalid_Argument, fn, "causal needs flash or key_padding (pass a causal mask as mask otherwise)")
	case kp != nil && i64(len(kp)) != batch * seq_k:
		return _fail_in(.Invalid_Argument, fn, "key_padding must hold batch * seq_k values")
	case m != nil && i64(len(m)) != n && i64(len(m)) != batch * num_heads * n:
		return _fail_in(.Invalid_Argument, fn, "mask must hold seq_q * seq_k or batch * heads * seq_q * seq_k values")
	}
	out^ = _th(wt.tensor_multi_head_attention(_tt(q), _tt(k), _tt(v), int(batch), int(seq_q), int(seq_k), int(num_heads), int(head_dim), m, flash != 0, causal != 0, kp))
	return .Ok
}

@(private = "file")
_permute :: proc(fn: string, x: ^Tensor, dims: [4]i64, out: ^^Tensor, f: proc(x: ^wt.Tensor, a, b, c, d: int) -> ^wt.Tensor) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin(fn, out, x); s != .Ok {return s}
	if dims[0] < 1 || dims[1] < 1 || dims[2] < 1 || dims[3] < 1 || !_fits(dims[0], dims[1], dims[2], dims[3]) || dims[0] * dims[1] * dims[2] * dims[3] != i64(_numel(x)) {
		return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and multiply to the number of values")
	}
	out^ = _th(f(_tt(x), int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3])))
	return .Ok
}

// [batch, seq, heads·head_dim] to [batch·heads, seq, head_dim] (each head a
// sequence of its own)
@(export, link_name = "wotan_tensor_permute_mha")
wotan_tensor_permute_mha :: proc "c" (x: ^Tensor, batch, seq_len, num_heads, head_dim: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _permute("wotan_tensor_permute_mha", x, {batch, seq_len, num_heads, head_dim}, out, wt.tensor_permute_mha)
}

// The inverse of wotan_tensor_permute_mha: [batch·heads, seq, head_dim] to
// [batch, seq, heads·head_dim]
@(export, link_name = "wotan_tensor_permute_mha_inverse")
wotan_tensor_permute_mha_inverse :: proc "c" (x: ^Tensor, batch, seq_len, num_heads, head_dim: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _permute("wotan_tensor_permute_mha_inverse", x, {batch, seq_len, num_heads, head_dim}, out, wt.tensor_permute_mha_inverse)
}

// The feature maps of a convolution over a limit order book, [batch, c_out,
// t_out, l_out], as a sequence [batch, t_out, c_out·l_out] (DeepLOB)
@(export, link_name = "wotan_tensor_permute_lob")
wotan_tensor_permute_lob :: proc "c" (x: ^Tensor, batch, c_out, t_out, l_out: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _permute("wotan_tensor_permute_lob", x, {batch, c_out, t_out, l_out}, out, proc(x: ^wt.Tensor, a, b, c, d: int) -> ^wt.Tensor {
		return wt.tensor_permute_lob(x, a, b, c, d, context.allocator)
	})
}

// The values as a true rows x cols matrix (sequence tensors are stored as one
// row); gradients flow back to x
@(export, link_name = "wotan_tensor_as_matrix")
wotan_tensor_as_matrix :: proc "c" (x: ^Tensor, rows, cols: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_as_matrix"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if rows < 1 || cols < 1 || !_fits(rows, cols) || rows * cols != i64(_numel(x)) {return _fail_in(.Invalid_Argument, fn, "rows * cols must be the number of values")}
	out^ = _th(wt.tensor_as_matrix(_tt(x), int(rows), int(cols)))
	return .Ok
}

// Z-scores along the time axis (dim 2) of [batch, channels, time, levels]
@(export, link_name = "wotan_tensor_normalize_time")
wotan_tensor_normalize_time :: proc "c" (input: ^Tensor, eps: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_normalize_time", out, input); s != .Ok {return s}
	out^ = _th(wt.tensor_normalize_time(_tt(input), eps))
	return .Ok
}

// ---------------------------------------------------------------------------
// Sequences [batch, t, c] (channels last)
// ---------------------------------------------------------------------------

// The time steps of x picked by indices: out[b, t] = x[b, indices[t]], or
// x[b, indices[b·t_out + t]] when per_sequence is non-zero; -1 gives a zero
// step. Indices may repeat.
@(export, link_name = "wotan_tensor_index_select_time")
wotan_tensor_index_select_time :: proc "c" (x: ^Tensor, indices: [^]i64, indices_len: i64, per_sequence: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_index_select_time"
	if s := _begin(fn, out, x); s != .Ok {return s}
	idx, ok := _slice(indices, indices_len)
	rows := x.value.shape[0] if per_sequence != 0 else 1
	if !ok || len(idx) < rows || len(idx) % rows != 0 {return _fail_in(.Invalid_Argument, fn, "needs t_out indices (per sequence: batch * t_out)")}
	T := i64(x.value.shape[1])
	for i in idx {if i < -1 || i >= T {return _fail_in(.Invalid_Argument, fn, "an index is outside -1 ..< t")}}
	if !_fits(i64(len(idx) / rows), i64(_numel(x)) / T) {return _fail_in(.Invalid_Argument, fn, "the output exceeds 2^28 values")}
	out^ = _th(wt.tensor_index_select_time(_tt(x), transmute([]int)idx, per_sequence != 0))
	return .Ok
}

// The time steps start ..< start + length of x: [batch, length, c]
@(export, link_name = "wotan_tensor_slice_time")
wotan_tensor_slice_time :: proc "c" (x: ^Tensor, start, length: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_slice_time"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if start < 0 || length < 1 || start + length > i64(x.value.shape[1]) {return _fail_in(.Invalid_Argument, fn, "the steps are outside the sequence")}
	out^ = _th(wt.tensor_slice_time(_tt(x), int(start), int(length)))
	return .Ok
}

// x with left steps before and right after: [batch, left + t + right, c];
// reflect needs left and right below t.
@(export, link_name = "wotan_tensor_pad_time")
wotan_tensor_pad_time :: proc "c" (x: ^Tensor, left, right: i64, mode: Tensor_Time_Pad, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_pad_time"
	if s := _begin(fn, out, x); s != .Ok {return s}
	T := i64(x.value.shape[1])
	if mode < .Zero || mode > .Replicate {return _fail_in(.Invalid_Argument, fn, "mode is not a wotan_tensor_time_pad")}
	if left < 0 || right < 0 || !_fits(left) || !_fits(right) || (mode == .Reflect && (left >= T || right >= T)) {
		return _fail_in(.Invalid_Argument, fn, "the paddings must not be negative (reflect: below t)")
	}
	if !_fits(left + T + right, i64(_numel(x)) / T) {return _fail_in(.Invalid_Argument, fn, "the output exceeds 2^28 values")}
	out^ = _th(wt.tensor_pad_time(_tt(x), int(left), int(right), wt.Time_Pad(mode)))
	return .Ok
}

// Every step of x [batch, t, c] repeated by its duration (t values per
// sequence, not negative), padded with zero steps to the longest sequence or
// cut / padded to max_len (-1: the longest); out_lengths receives each
// sequence's length (an array handle).
@(export, link_name = "wotan_tensor_length_regulate")
wotan_tensor_length_regulate :: proc "c" (x: ^Tensor, durations: [^]i64, durations_len: i64, max_len: i64, out: ^^Tensor, out_lengths: ^^Array_I64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_length_regulate"
	if out_lengths == nil {_clear_error(); return _fail_in(.Invalid_Argument, fn, "out_lengths is NULL")}
	out_lengths^ = nil
	if s := _begin(fn, out, x); s != .Ok {return s}
	dur, ok := _slice(durations, durations_len)
	B, T := i64(x.value.shape[0]), i64(x.value.shape[1])
	if !ok || i64(len(dur)) != B * T {return _fail_in(.Invalid_Argument, fn, "needs batch * t durations")}
	t_out: i64 = 0
	for b in 0 ..< B {
		total: i64 = 0
		for d in dur[b * T:][:T] {
			if d < 0 || d > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "a duration is negative or above 2^28")}
			total += d
		}
		t_out = max(t_out, total)
	}
	if max_len >= 0 {t_out = max_len}
	if t_out < 1 || !_fits(B, t_out, i64(_numel(x)) / (B * T)) {return _fail_in(.Invalid_Argument, fn, "the output is empty or exceeds 2^28 values")}
	o, lengths := wt.tensor_length_regulate(_tt(x), transmute([]int)dur, int(max_len))
	out^ = _th(o)
	out_lengths^ = new_clone(Array_I64{transmute([]i64)lengths})
	return .Ok
}

// Weighted overlap-add of frames [batch, f, n] (frame i starts at sample i·hop)
// into signals [batch, length]: the synthesis step of an inverse STFT. window
// holds n values (NULL, 0: unweighted, no normalisation); the window and hop
// must leave no gap. The output starts at sample start (-1: 0, or n / 2 with
// center non-zero); length -1 drops as many samples at the end as at the start.
@(export, link_name = "wotan_tensor_overlap_add")
wotan_tensor_overlap_add :: proc "c" (frames: ^Tensor, hop: i64, window: [^]f64, window_len: i64, center: i32, length, start: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_overlap_add"
	if s := _begin(fn, out, frames); s != .Ok {return s}
	fs := _shape(frames)
	B, F, N := fs[0], fs[1], fs[2]
	w, ok := _slice(window, window_len)
	if fs[3] != 1 {return _fail_in(.Invalid_Argument, fn, "frames must be [batch, f, n]")}
	if hop < 1 || !_fits(hop, F) {return _fail_in(.Invalid_Argument, fn, "hop must be 1 ..= 2^28")}
	if !ok || (w != nil && i64(len(w)) != N) {return _fail_in(.Invalid_Argument, fn, "window must hold n values")}
	full := (F - 1) * hop + N
	st := start
	if st < 0 {st = N / 2 if center != 0 else 0}
	L := length if length >= 0 else full - 2 * st
	if st >= full || L < 1 || !_fits(B, L) {return _fail_in(.Invalid_Argument, fn, "start is past the signal, or the output is empty or exceeds 2^28 values")}
	if w != nil {
		// the summed squared window must not vanish on a sample the output covers
		for t in 0 ..< L {
			s := t + st
			if s >= full {break}
			env := 0.0
			f_lo: i64 = 0 if s < N else (s - N) / hop + 1
			for f in f_lo ..= min(F - 1, s / hop) {env += w[s - f * hop] * w[s - f * hop]}
			if !(env > 1e-11) {return _fail_in(.Invalid_Argument, fn, "the window and hop leave a gap")}
		}
	}
	out^ = _th(wt.tensor_overlap_add(_tt(frames), int(hop), w, center != 0, int(length), int(start)))
	return .Ok
}

// The [batch, t] 0/1 mask of a padded batch: mask[b·t + i] = 1 for i <
// lengths[b], for wotan_tensor_masked_sum and _mean (an array handle)
@(export, link_name = "wotan_tensor_sequence_mask")
wotan_tensor_sequence_mask :: proc "c" (lengths: [^]i64, lengths_len: i64, t: i64, out: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_tensor_sequence_mask"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	l, ok := _slice(lengths, lengths_len)
	if !ok || t < 1 || !_fits(i64(len(l)), t) {return _fail_in(.Invalid_Argument, fn, "lengths is NULL, or t is below 1 or too large")}
	out^ = new_clone(Array_F64{wt.sequence_mask(transmute([]int)l, int(t))})
	return .Ok
}

// The CTC loss (torch's ctc_loss) of log-probabilities log_probs [batch, t, c]:
// sample b uses its first input_lengths[b] steps (1 ..= t) and the next
// target_lengths[b] labels of targets (all samples one after the other; labels
// in 0 ..< c, not blank). zero_infinity non-zero turns impossible alignments
// into 0.
@(export, link_name = "wotan_tensor_ctc_loss")
wotan_tensor_ctc_loss :: proc "c" (
	log_probs: ^Tensor,
	targets: [^]i64,
	targets_len: i64,
	input_lengths: [^]i64,
	input_lengths_len: i64,
	target_lengths: [^]i64,
	target_lengths_len: i64,
	blank: i64,
	reduction: Tensor_Loss_Reduction,
	zero_infinity: i32,
	out: ^^Tensor,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_tensor_ctc_loss"
	if s := _begin(fn, out, log_probs); s != .Ok {return s}
	tg, tok := _slice(targets, targets_len)
	il, iok := _slice(input_lengths, input_lengths_len)
	tl, lok := _slice(target_lengths, target_lengths_len)
	if !tok || !iok || !lok {return _fail_in(.Invalid_Argument, fn, "an array is NULL or its length is negative")}
	ps := _shape(log_probs)
	B, T, C := ps[0], ps[1], ps[2] * ps[3]
	if reduction < .Mean || reduction > .None {return _fail_in(.Invalid_Argument, fn, "reduction is not a wotan_tensor_loss_reduction")}
	if i64(len(il)) != B || i64(len(tl)) != B {return _fail_in(.Invalid_Argument, fn, "needs batch input and target lengths")}
	if blank < 0 || blank >= C {return _fail_in(.Invalid_Argument, fn, "blank is outside 0 ..< c")}
	n: i64 = 0
	for b in 0 ..< B {
		if il[b] < 1 || il[b] > T || tl[b] < 0 || tl[b] > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "an input length is outside 1 ..= t or a target length is negative")}
		n += tl[b]
	}
	if i64(len(tg)) != n {return _fail_in(.Invalid_Argument, fn, "the target lengths must add up to the number of targets")}
	for v in tg {if v < 0 || v >= C || v == blank {return _fail_in(.Invalid_Argument, fn, "a label is outside 0 ..< c or the blank")}}
	out^ = _th(wt.tensor_ctc_loss(_tt(log_probs), transmute([]int)tg, transmute([]int)il, transmute([]int)tl, int(blank), wt.Loss_Reduction(reduction), zero_infinity != 0))
	return .Ok
}

// ---------------------------------------------------------------------------
// Prospect theory (Tversky and Kahneman 1992), differentiable
// ---------------------------------------------------------------------------

// v(x) = x^alpha for gains, -lambda (-x)^beta for losses (0.88, 0.88, 2.25)
@(export, link_name = "wotan_tensor_prospect_value")
wotan_tensor_prospect_value :: proc "c" (returns: ^Tensor, alpha, beta, lambda: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_prospect_value", out, returns); s != .Ok {return s}
	out^ = _th(wt.tensor_prospect_value(_tt(returns), alpha, beta, lambda))
	return .Ok
}

// w(p) = p^γ / (p^γ + (1 - p)^γ)^(1/γ) (γ: 0.61 for gains, 0.69 for losses)
@(export, link_name = "wotan_tensor_prob_weighting")
wotan_tensor_prob_weighting :: proc "c" (p: ^Tensor, gamma: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_prob_weighting", out, p); s != .Ok {return s}
	out^ = _th(wt.tensor_prob_weighting(_tt(p), gamma))
	return .Ok
}

// -mean v(r) over the returns: a loss whose minimum trades like prospect theory
@(export, link_name = "wotan_tensor_prospect_utility")
wotan_tensor_prospect_utility :: proc "c" (returns: ^Tensor, alpha, beta, lambda: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_tensor_prospect_utility", out, returns); s != .Ok {return s}
	out^ = _th(wt.tensor_prospect_utility(_tt(returns), alpha, beta, lambda))
	return .Ok
}
