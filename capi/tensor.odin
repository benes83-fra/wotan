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
