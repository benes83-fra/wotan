package capi

// Hand-written wrappers of bayes's tensor models: a log density written in C
// with tensor operations, whose gradient the autodiff engine computes, and the
// common log densities as tensor operations. Everything here runs inside a
// graph scope: the one wotan_bayes_tensor_log_density opens around your model,
// or your own (wotan_tensor_scope_begin); the scope frees the results.

import "base:runtime"
import "core:math"
import "core:sync"
import bay "../wotan/bayes"
import la "../wotan/linalg"
import wt "../wotan/tensor"

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

// A log density of the parameters p, a 1 x n tensor: with a layout the
// constrained values, else the sampler's x. Returns a 1 x 1 tensor made from p
// with tensor operations, or NULL when an operation failed (the density is
// then NaN). Free nothing: a graph scope around the call holds the results. It
// is called from several threads at once (one per chain).
Bayes_Tensor_Model_Fn :: #type proc "c" (p: ^Tensor, data: rawptr) -> ^Tensor

// A tensor model with its data and its parameter layout
Bayes_Tensor_Problem :: struct {
	model:  Bayes_Tensor_Model_Fn,
	data:   rawptr,
	layout: ^Bayes_Param_Layout_Result,
	mutex:  sync.Mutex,
	scopes: [dynamic]^wt.Graph_Scope, // the idle ones, kept between evaluations
}

// Pairs model and data with a parameter layout (wotan_bayes_param_layout;
// borrowed, keep it until the problem is freed), or NULL: the model sees the
// sampler's x itself. With a layout the log Jacobian is added for you. Free it
// with wotan_bayes_tensor_problem_free.
@(export, link_name = "wotan_bayes_tensor_problem_new")
wotan_bayes_tensor_problem_new :: proc "c" (model: Bayes_Tensor_Model_Fn, data: rawptr, layout: ^Bayes_Param_Layout_Result, out: ^^Bayes_Tensor_Problem) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_bayes_tensor_problem_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	if layout != nil && layout.value.dim < 1 {return _fail_in(.Invalid_Argument, fn, "the layout has no free parameters")}
	out^ = new(Bayes_Tensor_Problem)
	out^^ = {model = model, data = data, layout = layout}
	return .Ok
}

// Frees the problem (NULL is ignored), not its layout or data.
@(export, link_name = "wotan_bayes_tensor_problem_free")
wotan_bayes_tensor_problem_free :: proc "c" (h: ^Bayes_Tensor_Problem) {
	if h == nil {return}
	context = runtime.default_context()
	for s in h.scopes {
		wt.graph_scope_destroy(s)
		free(s)
	}
	delete(h.scopes)
	free(h)
}

// The wotan_bayes_log_density of a tensor model, with its exact gradient;
// data: the wotan_bayes_tensor_problem. Pass both to wotan_bayes_sample (with
// has_gradient set), wotan_bayes_laplace, wotan_bayes_variational or
// wotan_bayes_bridge_sampling, with the layout's dim. NaN when the model
// returns NULL or a tensor that is not 1 x 1.
@(export, link_name = "wotan_bayes_tensor_log_density")
wotan_bayes_tensor_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	nan := math.nan_f64()
	pr := (^Bayes_Tensor_Problem)(data)
	if pr == nil || x == nil || x_len < 1 || (out_grad_len != 0 && (out_grad == nil || out_grad_len != x_len)) {return nan}
	if pr.layout != nil && x_len != i64(pr.layout.value.dim) {return nan}
	grad := out_grad[:out_grad_len] if out_grad_len > 0 else nil
	for &g in grad {g = 0}

	scope: ^wt.Graph_Scope
	sync.lock(&pr.mutex)
	if len(pr.scopes) > 0 {scope = pop(&pr.scopes)}
	sync.unlock(&pr.mutex)
	if scope == nil {scope = new(wt.Graph_Scope)}
	wt.graph_begin(scope)
	defer {
		// a scope the model began and did not end
		for s := wt.graph_active_scope(); s != nil && s != scope; s = wt.graph_active_scope() {wt.graph_end(s)}
		if wt.graph_active_scope() == scope {wt.graph_end(scope)}
		sync.lock(&pr.mutex)
		append(&pr.scopes, scope)
		sync.unlock(&pr.mutex)
	}

	alloc := wt.graph_allocator(scope)
	m := la.matrix_new(f64, 1, int(x_len), alloc)
	copy(m.data, x[:x_len])
	X := wt.tensor_new(m, grad != nil, alloc)
	out, lj: ^wt.Tensor
	if pr.layout != nil {
		vals: ^wt.Tensor
		vals, lj = bay.tensor_constrain(pr.layout.value, X)
		out = _tt(pr.model(_th(vals), pr.data))
	} else {
		out = _tt(pr.model(_th(X), pr.data))
	}
	if out == nil || out.data.rows != 1 || out.data.cols != 1 || wt.graph_active_scope() != scope {return nan}
	if lj != nil {out = wt.tensor_add(out, lj)}
	lp := out.data.data[0]
	if grad != nil && !math.is_nan(lp) && !math.is_inf(lp) && out.requires_grad {
		wt.tensor_backward(out)
		if X.grad.data != nil {copy(grad, X.grad.data)}
	}
	return lp
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

// clears the error and the output; the inputs must be rows and a graph scope
// must be active, which owns the constants the operations make
@(private = "file")
_tb_begin :: proc(fn: string, out: ^^Tensor, inputs: ..^Tensor) -> Status {
	if s := _begin(fn, out, ..inputs); s != .Ok {return s}
	if wt.graph_active_scope() == nil {
		return _fail_in(.Invalid_Argument, fn, "no graph scope is active: call it inside a model or after wotan_tensor_scope_begin")
	}
	for x in inputs {if x.value.data.rows != 1 || x.value.data.cols < 1 {return _fail_in(.Invalid_Argument, fn, "every tensor must be a row (1 x n)")}}
	return .Ok
}

// rows of n or 1 values; n is the longest (at least floor)
@(private = "file")
_tb_rows :: proc(fn: string, floor: int, inputs: ..^Tensor) -> Status {
	n := max(floor, 1)
	if floor == 0 {for x in inputs {n = max(n, x.value.data.cols)}}
	for x in inputs {
		if x.value.data.cols != 1 && x.value.data.cols != n {return _fail_in(.Invalid_Argument, fn, "every row needs 1 value or one per observation")}
	}
	return .Ok
}

@(private = "file")
_lp2 :: proc(fn: string, out: ^^Tensor, a, b: ^Tensor, f: proc(a, b: ^wt.Tensor) -> ^wt.Tensor) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _tb_begin(fn, out, a, b); s != .Ok {return s}
	if s := _tb_rows(fn, 0, a, b); s != .Ok {return s}
	out^ = _th(f(_tt(a), _tt(b)))
	return .Ok
}

@(private = "file")
_lp3 :: proc(fn: string, out: ^^Tensor, a, b, c: ^Tensor, f: proc(a, b, c: ^wt.Tensor) -> ^wt.Tensor) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _tb_begin(fn, out, a, b, c); s != .Ok {return s}
	if s := _tb_rows(fn, 0, a, b, c); s != .Ok {return s}
	out^ = _th(f(_tt(a), _tt(b), _tt(c)))
	return .Ok
}

@(private = "file")
_lp4 :: proc(fn: string, out: ^^Tensor, a, b, c, d: ^Tensor, f: proc(a, b, c, d: ^wt.Tensor) -> ^wt.Tensor) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _tb_begin(fn, out, a, b, c, d); s != .Ok {return s}
	if s := _tb_rows(fn, 0, a, b, c, d); s != .Ok {return s}
	out^ = _th(f(_tt(a), _tt(b), _tt(c), _tt(d)))
	return .Ok
}

// ---------------------------------------------------------------------------
// Constants and building blocks
// ---------------------------------------------------------------------------

@(private = "file")
_const_new :: proc(fn: string, values: [^]f64, len_, rows, cols: i64, out: ^^Tensor) -> Status {
	if s := _tb_begin(fn, out); s != .Ok {return s}
	v, ok := _slice(values, len_)
	if !ok {return _fail_in(.Invalid_Argument, fn, "values is NULL or its length is negative")}
	if rows < 1 || cols < 1 || rows > i64(max(i32)) || cols > i64(max(i32)) || i64(len(v)) != rows * cols {
		return _fail_in(.Invalid_Argument, fn, "needs at least one value, rows * cols of them")
	}
	alloc := wt.graph_allocator(wt.graph_active_scope())
	m := la.matrix_new(f64, int(rows), int(cols), alloc)
	copy(m.data, v)
	out^ = _th(wt.tensor_new(m, false, alloc))
	return .Ok
}

// A constant row (1 x n, no gradient) with the values (copied): the data of a
// model
@(export, link_name = "wotan_bayes_const_row")
wotan_bayes_const_row :: proc "c" (values: [^]f64, n: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _const_new("wotan_bayes_const_row", values, n, 1, n, out)
}

// A constant rows x cols matrix (row-major values, copied). For a design: a
// parameter row (1 x p) times its transpose (p x n) with wotan_tensor_matmul
// gives the linear predictors of n observations.
@(export, link_name = "wotan_bayes_const_matrix")
wotan_bayes_const_matrix :: proc "c" (values: [^]f64, values_len: i64, rows, cols: i64, out: ^^Tensor) -> Status {
	context = _context()
	return _const_new("wotan_bayes_const_matrix", values, values_len, rows, cols, out)
}

// A constant row of n copies of v
@(export, link_name = "wotan_bayes_const_fill")
wotan_bayes_const_fill :: proc "c" (v: f64, n: i64, out: ^^Tensor) -> Status {
	context = _context()
	fn :: "wotan_bayes_const_fill"
	if s := _tb_begin(fn, out); s != .Ok {return s}
	if n < 1 || n > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "n must be at least 1")}
	alloc := wt.graph_allocator(wt.graph_active_scope())
	m := la.matrix_new(f64, 1, int(n), alloc)
	for &e in m.data {e = v}
	out^ = _th(wt.tensor_new(m, false, alloc))
	return .Ok
}

// a (1 x 1) repeated n times as a row; a row of n values unchanged
@(export, link_name = "wotan_bayes_broadcast")
wotan_bayes_broadcast :: proc "c" (a: ^Tensor, n: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_broadcast"
	if s := _tb_begin(fn, out, a); s != .Ok {return s}
	if n < 1 || n > i64(max(i32)) || (a.value.data.cols != 1 && i64(a.value.data.cols) != n) {return _fail_in(.Invalid_Argument, fn, "needs n >= 1 and a row of 1 or n values")}
	out^ = _th(bay.broadcast(_tt(a), int(n)))
	return .Ok
}

// values[index[i]] for every i, a row of n: the group effects of the
// observations
@(export, link_name = "wotan_bayes_gather")
wotan_bayes_gather :: proc "c" (values: ^Tensor, index: [^]i64, n: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_gather"
	if s := _tb_begin(fn, out, values); s != .Ok {return s}
	ix, ok := _slice(index, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "index is NULL or empty")}
	for i in ix {if i < 0 || i >= i64(values.value.data.cols) {return _fail_in(.Invalid_Argument, fn, "index holds a value outside the row")}}
	out^ = _th(bay.gather(_tt(values), transmute([]int)ix))
	return .Ok
}

// The values of the parameter named name in p, the row a model is given
@(export, link_name = "wotan_bayes_tensor_param")
wotan_bayes_tensor_param :: proc "c" (layout: ^Bayes_Param_Layout_Result, p: ^Tensor, name: cstring, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_tensor_param"
	if s := _tb_begin(fn, out, p); s != .Ok {return s}
	if layout == nil || name == nil {return _fail_in(.Invalid_Argument, fn, "layout or name is NULL")}
	if p.value.data.cols != layout.value.n_values {return _fail_in(.Invalid_Argument, fn, "p does not hold the layout's values")}
	if bay.param_value_index(layout.value, string(name)) < 0 {return _fail_in(.Invalid_Argument, fn, "the layout has no parameter of that name")}
	out^ = _th(bay.tensor_param(layout.value, _tt(p), string(name)))
	return .Ok
}

// The constrained values of the sampler's x (1 x dim) and the log Jacobian
// (1 x 1), as wotan_bayes_tensor_log_density applies them for you
@(export, link_name = "wotan_bayes_tensor_constrain")
wotan_bayes_tensor_constrain :: proc "c" (layout: ^Bayes_Param_Layout_Result, x: ^Tensor, out_values: ^^Tensor, out_log_jacobian: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_tensor_constrain"
	if out_log_jacobian != nil {out_log_jacobian^ = nil}
	if s := _tb_begin(fn, out_values, x); s != .Ok {return s}
	if out_log_jacobian == nil || layout == nil {return _fail_in(.Invalid_Argument, fn, "layout or out_log_jacobian is NULL")}
	if layout.value.dim < 1 || x.value.data.cols != layout.value.dim {return _fail_in(.Invalid_Argument, fn, "x needs the layout's dim values")}
	v, lj := bay.tensor_constrain(layout.value, _tt(x))
	out_values^, out_log_jacobian^ = _th(v), _th(lj)
	return .Ok
}

// The n x n covariance matrix of a Gaussian process at points with the
// pairwise distances dist (n x n, row-major) for the kernels
// Squared_Exponential, Matern12, Matern32 and Matern52, plus jitter (for
// example 1e-8) on the diagonal; sd and length are 1 x 1. With
// wotan_tensor_cholesky it gives a latent Gaussian process.
@(export, link_name = "wotan_bayes_tensor_gp_cov")
wotan_bayes_tensor_gp_cov :: proc "c" (kernel: Bayes_Gp_Kernel, dist: [^]f64, dist_len: i64, n: i64, sd, length: ^Tensor, jitter: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_tensor_gp_cov"
	if s := _tb_begin(fn, out, sd, length); s != .Ok {return s}
	#partial switch kernel {
	case .Squared_Exponential, .Matern12, .Matern32, .Matern52:
	case:
		return _fail_in(.Invalid_Argument, fn, "kernel must be Squared_Exponential, Matern12, Matern32 or Matern52")
	}
	d, ok := _slice(dist, dist_len)
	if !ok || n < 1 || n > i64(max(i32)) || i64(len(d)) != n * n {return _fail_in(.Invalid_Argument, fn, "dist needs n * n values, n >= 1")}
	if sd.value.data.cols != 1 || length.value.data.cols != 1 {return _fail_in(.Invalid_Argument, fn, "sd and length must be 1 x 1")}
	out^ = _th(bay.tensor_gp_cov(bay.Gp_Kernel(kernel), d, int(n), _tt(sd), _tt(length), jitter))
	return .Ok
}

// ---------------------------------------------------------------------------
// Log densities: wotan_bayes_lp_<name> is the sum over a row of observations
// (1 x 1), the _pointwise form the 1 x n row of its terms, for mixtures and
// pointwise log likelihoods. A 1 x 1 argument counts for every observation.
// ---------------------------------------------------------------------------

// Normal with mean mu and standard deviation sigma
@(export, link_name = "wotan_bayes_lp_normal")
wotan_bayes_lp_normal :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_normal", out, y, mu, sigma, bay.lp_normal)
}

// The terms of wotan_bayes_lp_normal, one per observation
@(export, link_name = "wotan_bayes_lp_normal_pointwise")
wotan_bayes_lp_normal_pointwise :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_normal_pointwise", out, y, mu, sigma, bay.lp_normal_pointwise)
}

// Lognormal: mu and sigma are the mean and standard deviation of log y
@(export, link_name = "wotan_bayes_lp_lognormal")
wotan_bayes_lp_lognormal :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_lognormal", out, y, mu, sigma, bay.lp_lognormal)
}

// The terms of wotan_bayes_lp_lognormal, one per observation
@(export, link_name = "wotan_bayes_lp_lognormal_pointwise")
wotan_bayes_lp_lognormal_pointwise :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_lognormal_pointwise", out, y, mu, sigma, bay.lp_lognormal_pointwise)
}

// Student t with nu degrees of freedom, location mu and scale sigma
@(export, link_name = "wotan_bayes_lp_student_t")
wotan_bayes_lp_student_t :: proc "c" (y, nu, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp4("wotan_bayes_lp_student_t", out, y, nu, mu, sigma, bay.lp_student_t)
}

// The terms of wotan_bayes_lp_student_t, one per observation
@(export, link_name = "wotan_bayes_lp_student_t_pointwise")
wotan_bayes_lp_student_t_pointwise :: proc "c" (y, nu, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp4("wotan_bayes_lp_student_t_pointwise", out, y, nu, mu, sigma, bay.lp_student_t_pointwise)
}

// Cauchy with location mu and scale sigma
@(export, link_name = "wotan_bayes_lp_cauchy")
wotan_bayes_lp_cauchy :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_cauchy", out, y, mu, sigma, bay.lp_cauchy)
}

// The terms of wotan_bayes_lp_cauchy, one per observation
@(export, link_name = "wotan_bayes_lp_cauchy_pointwise")
wotan_bayes_lp_cauchy_pointwise :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_cauchy_pointwise", out, y, mu, sigma, bay.lp_cauchy_pointwise)
}

// Exponential with rate rate
@(export, link_name = "wotan_bayes_lp_exponential")
wotan_bayes_lp_exponential :: proc "c" (y, rate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp2("wotan_bayes_lp_exponential", out, y, rate, bay.lp_exponential)
}

// The terms of wotan_bayes_lp_exponential, one per observation
@(export, link_name = "wotan_bayes_lp_exponential_pointwise")
wotan_bayes_lp_exponential_pointwise :: proc "c" (y, rate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp2("wotan_bayes_lp_exponential_pointwise", out, y, rate, bay.lp_exponential_pointwise)
}

// Gamma with shape shape and rate rate
@(export, link_name = "wotan_bayes_lp_gamma")
wotan_bayes_lp_gamma :: proc "c" (y, shape, rate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_gamma", out, y, shape, rate, bay.lp_gamma)
}

// The terms of wotan_bayes_lp_gamma, one per observation
@(export, link_name = "wotan_bayes_lp_gamma_pointwise")
wotan_bayes_lp_gamma_pointwise :: proc "c" (y, shape, rate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_gamma_pointwise", out, y, shape, rate, bay.lp_gamma_pointwise)
}

// Inverse gamma with shape shape and scale scale
@(export, link_name = "wotan_bayes_lp_inv_gamma")
wotan_bayes_lp_inv_gamma :: proc "c" (y, shape, scale: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_inv_gamma", out, y, shape, scale, bay.lp_inv_gamma)
}

// The terms of wotan_bayes_lp_inv_gamma, one per observation
@(export, link_name = "wotan_bayes_lp_inv_gamma_pointwise")
wotan_bayes_lp_inv_gamma_pointwise :: proc "c" (y, shape, scale: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_inv_gamma_pointwise", out, y, shape, scale, bay.lp_inv_gamma_pointwise)
}

// Beta with shapes a and b
@(export, link_name = "wotan_bayes_lp_beta")
wotan_bayes_lp_beta :: proc "c" (y, a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_beta", out, y, a, b, bay.lp_beta)
}

// The terms of wotan_bayes_lp_beta, one per observation
@(export, link_name = "wotan_bayes_lp_beta_pointwise")
wotan_bayes_lp_beta_pointwise :: proc "c" (y, a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_beta_pointwise", out, y, a, b, bay.lp_beta_pointwise)
}

// Weibull with shape shape and scale scale
@(export, link_name = "wotan_bayes_lp_weibull")
wotan_bayes_lp_weibull :: proc "c" (y, shape, scale: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_weibull", out, y, shape, scale, bay.lp_weibull)
}

// The terms of wotan_bayes_lp_weibull, one per observation
@(export, link_name = "wotan_bayes_lp_weibull_pointwise")
wotan_bayes_lp_weibull_pointwise :: proc "c" (y, shape, scale: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_weibull_pointwise", out, y, shape, scale, bay.lp_weibull_pointwise)
}

// log P(Y > y) of the Weibull: right-censored observations
@(export, link_name = "wotan_bayes_lp_weibull_lccdf")
wotan_bayes_lp_weibull_lccdf :: proc "c" (y, shape, scale: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_weibull_lccdf", out, y, shape, scale, bay.lp_weibull_lccdf)
}

// The terms of wotan_bayes_lp_weibull_lccdf, one per observation
@(export, link_name = "wotan_bayes_lp_weibull_lccdf_pointwise")
wotan_bayes_lp_weibull_lccdf_pointwise :: proc "c" (y, shape, scale: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_weibull_lccdf_pointwise", out, y, shape, scale, bay.lp_weibull_lccdf_pointwise)
}

// log P(Y > y) of the exponential: right-censored observations
@(export, link_name = "wotan_bayes_lp_exponential_lccdf")
wotan_bayes_lp_exponential_lccdf :: proc "c" (y, rate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp2("wotan_bayes_lp_exponential_lccdf", out, y, rate, bay.lp_exponential_lccdf)
}

// The terms of wotan_bayes_lp_exponential_lccdf, one per observation
@(export, link_name = "wotan_bayes_lp_exponential_lccdf_pointwise")
wotan_bayes_lp_exponential_lccdf_pointwise :: proc "c" (y, rate: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp2("wotan_bayes_lp_exponential_lccdf_pointwise", out, y, rate, bay.lp_exponential_lccdf_pointwise)
}

// log P(Y <= y) of the normal: left-censored observations
@(export, link_name = "wotan_bayes_lp_normal_lcdf")
wotan_bayes_lp_normal_lcdf :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_normal_lcdf", out, y, mu, sigma, bay.lp_normal_lcdf)
}

// The terms of wotan_bayes_lp_normal_lcdf, one per observation
@(export, link_name = "wotan_bayes_lp_normal_lcdf_pointwise")
wotan_bayes_lp_normal_lcdf_pointwise :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_normal_lcdf_pointwise", out, y, mu, sigma, bay.lp_normal_lcdf_pointwise)
}

// log P(Y > y) of the normal: right-censored observations
@(export, link_name = "wotan_bayes_lp_normal_lccdf")
wotan_bayes_lp_normal_lccdf :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_normal_lccdf", out, y, mu, sigma, bay.lp_normal_lccdf)
}

// The terms of wotan_bayes_lp_normal_lccdf, one per observation
@(export, link_name = "wotan_bayes_lp_normal_lccdf_pointwise")
wotan_bayes_lp_normal_lccdf_pointwise :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_normal_lccdf_pointwise", out, y, mu, sigma, bay.lp_normal_lccdf_pointwise)
}

// log P(Y > y) of the lognormal: right-censored observations
@(export, link_name = "wotan_bayes_lp_lognormal_lccdf")
wotan_bayes_lp_lognormal_lccdf :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_lognormal_lccdf", out, y, mu, sigma, bay.lp_lognormal_lccdf)
}

// The terms of wotan_bayes_lp_lognormal_lccdf, one per observation
@(export, link_name = "wotan_bayes_lp_lognormal_lccdf_pointwise")
wotan_bayes_lp_lognormal_lccdf_pointwise :: proc "c" (y, mu, sigma: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	return _lp3("wotan_bayes_lp_lognormal_lccdf_pointwise", out, y, mu, sigma, bay.lp_lognormal_lccdf_pointwise)
}

// Poisson: n counts k with the log rates eta
@(export, link_name = "wotan_bayes_lp_poisson_log")
wotan_bayes_lp_poisson_log :: proc "c" (k: [^]f64, n: i64, eta: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_poisson_log"
	if s := _tb_begin(fn, out, eta); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty")}
	if s := _tb_rows(fn, int(n), eta); s != .Ok {return s}
	out^ = _th(bay.lp_poisson_log(kv, _tt(eta)))
	return .Ok
}

// The terms of wotan_bayes_lp_poisson_log, one per observation
@(export, link_name = "wotan_bayes_lp_poisson_log_pointwise")
wotan_bayes_lp_poisson_log_pointwise :: proc "c" (k: [^]f64, n: i64, eta: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_poisson_log_pointwise"
	if s := _tb_begin(fn, out, eta); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty")}
	if s := _tb_rows(fn, int(n), eta); s != .Ok {return s}
	out^ = _th(bay.lp_poisson_log_pointwise(kv, _tt(eta)))
	return .Ok
}

// Binomial: k successes in trials (n values each) with the log odds eta
@(export, link_name = "wotan_bayes_lp_binomial_logit")
wotan_bayes_lp_binomial_logit :: proc "c" (k, trials: [^]f64, n: i64, eta: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_binomial_logit"
	if s := _tb_begin(fn, out, eta); s != .Ok {return s}
	kv, ok := _slice(k, n)
	tv, tok := _slice(trials, n)
	if !ok || !tok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k or trials is NULL or empty")}
	if s := _tb_rows(fn, int(n), eta); s != .Ok {return s}
	out^ = _th(bay.lp_binomial_logit(kv, tv, _tt(eta)))
	return .Ok
}

// The terms of wotan_bayes_lp_binomial_logit, one per observation
@(export, link_name = "wotan_bayes_lp_binomial_logit_pointwise")
wotan_bayes_lp_binomial_logit_pointwise :: proc "c" (k, trials: [^]f64, n: i64, eta: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_binomial_logit_pointwise"
	if s := _tb_begin(fn, out, eta); s != .Ok {return s}
	kv, ok := _slice(k, n)
	tv, tok := _slice(trials, n)
	if !ok || !tok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k or trials is NULL or empty")}
	if s := _tb_rows(fn, int(n), eta); s != .Ok {return s}
	out^ = _th(bay.lp_binomial_logit_pointwise(kv, tv, _tt(eta)))
	return .Ok
}

// Negative binomial: n counts k with the log means eta and dispersion phi (variance mu + mu^2 / phi)
@(export, link_name = "wotan_bayes_lp_neg_binomial_2_log")
wotan_bayes_lp_neg_binomial_2_log :: proc "c" (k: [^]f64, n: i64, eta, phi: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_neg_binomial_2_log"
	if s := _tb_begin(fn, out, eta, phi); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty")}
	if s := _tb_rows(fn, int(n), eta, phi); s != .Ok {return s}
	out^ = _th(bay.lp_neg_binomial_2_log(kv, _tt(eta), _tt(phi)))
	return .Ok
}

// The terms of wotan_bayes_lp_neg_binomial_2_log, one per observation
@(export, link_name = "wotan_bayes_lp_neg_binomial_2_log_pointwise")
wotan_bayes_lp_neg_binomial_2_log_pointwise :: proc "c" (k: [^]f64, n: i64, eta, phi: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_neg_binomial_2_log_pointwise"
	if s := _tb_begin(fn, out, eta, phi); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty")}
	if s := _tb_rows(fn, int(n), eta, phi); s != .Ok {return s}
	out^ = _th(bay.lp_neg_binomial_2_log_pointwise(kv, _tt(eta), _tt(phi)))
	return .Ok
}

// Multivariate normal: the n rows of y (n x d, row-major) with mean mu (1 x d) and covariance L L', L (1 x d*d, row-major) lower triangular: a Cholesky_Cov parameter
@(export, link_name = "wotan_bayes_lp_multi_normal_cholesky")
wotan_bayes_lp_multi_normal_cholesky :: proc "c" (y: [^]f64, n, d: i64, mu, L: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_multi_normal_cholesky"
	if s := _tb_begin(fn, out, mu, L); s != .Ok {return s}
	if n < 1 || d < 1 || d > 32768 || n > max(i64) / d {return _fail_in(.Invalid_Argument, fn, "needs n >= 1 rows of d >= 1 values")}
	yv, ok := _slice(y, n * d)
	if !ok {return _fail_in(.Invalid_Argument, fn, "y is NULL")}
	if i64(mu.value.data.cols) != d || i64(L.value.data.cols) != d * d {return _fail_in(.Invalid_Argument, fn, "mu needs d values and L d * d")}
	out^ = _th(bay.lp_multi_normal_cholesky(yv, int(d), _tt(mu), _tt(L)))
	return .Ok
}

// The terms of wotan_bayes_lp_multi_normal_cholesky, one per observation
@(export, link_name = "wotan_bayes_lp_multi_normal_cholesky_pointwise")
wotan_bayes_lp_multi_normal_cholesky_pointwise :: proc "c" (y: [^]f64, n, d: i64, mu, L: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_multi_normal_cholesky_pointwise"
	if s := _tb_begin(fn, out, mu, L); s != .Ok {return s}
	if n < 1 || d < 1 || d > 32768 || n > max(i64) / d {return _fail_in(.Invalid_Argument, fn, "needs n >= 1 rows of d >= 1 values")}
	yv, ok := _slice(y, n * d)
	if !ok {return _fail_in(.Invalid_Argument, fn, "y is NULL")}
	if i64(mu.value.data.cols) != d || i64(L.value.data.cols) != d * d {return _fail_in(.Invalid_Argument, fn, "mu needs d values and L d * d")}
	out^ = _th(bay.lp_multi_normal_cholesky_pointwise(yv, int(d), _tt(mu), _tt(L)))
	return .Ok
}

// Categories k (n values in 0 .. n_categories - 1) with the logits of each category in etas (rows of n or 1 values; fix one category's at 0)
@(export, link_name = "wotan_bayes_lp_categorical_logit")
wotan_bayes_lp_categorical_logit :: proc "c" (k: [^]i64, n: i64, etas: [^]^Tensor, n_categories: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_categorical_logit"
	es, eok := _slice(etas, n_categories)
	if !eok || n_categories < 2 {
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "needs the logits of at least 2 categories")
	}
	if s := _tb_begin(fn, out, ..es); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty")}
	for v in kv {if v < 0 || v >= n_categories {return _fail_in(.Invalid_Argument, fn, "k holds a category outside 0 .. n_categories - 1")}}
	if s := _tb_rows(fn, int(n), ..es); s != .Ok {return s}
	out^ = _th(bay.lp_categorical_logit(transmute([]int)kv, transmute([]^wt.Tensor)es))
	return .Ok
}

// The terms of wotan_bayes_lp_categorical_logit, one per observation
@(export, link_name = "wotan_bayes_lp_categorical_logit_pointwise")
wotan_bayes_lp_categorical_logit_pointwise :: proc "c" (k: [^]i64, n: i64, etas: [^]^Tensor, n_categories: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_categorical_logit_pointwise"
	es, eok := _slice(etas, n_categories)
	if !eok || n_categories < 2 {
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "needs the logits of at least 2 categories")
	}
	if s := _tb_begin(fn, out, ..es); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty")}
	for v in kv {if v < 0 || v >= n_categories {return _fail_in(.Invalid_Argument, fn, "k holds a category outside 0 .. n_categories - 1")}}
	if s := _tb_rows(fn, int(n), ..es); s != .Ok {return s}
	out^ = _th(bay.lp_categorical_logit_pointwise(transmute([]int)kv, transmute([]^wt.Tensor)es))
	return .Ok
}

// Ordered logistic: categories k (n values in 0 .. K-1) with the linear predictors eta and increasing cutpoints cuts (1 x K-1): an Ordered parameter
@(export, link_name = "wotan_bayes_lp_ordered_logistic")
wotan_bayes_lp_ordered_logistic :: proc "c" (k: [^]i64, n: i64, eta, cuts: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_ordered_logistic"
	if s := _tb_begin(fn, out, eta, cuts); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 || i64(eta.value.data.cols) != n {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty, or eta does not hold n values")}
	for v in kv {if v < 0 || v > i64(cuts.value.data.cols) {return _fail_in(.Invalid_Argument, fn, "k holds a category outside 0 .. the number of cutpoints")}}
	out^ = _th(bay.lp_ordered_logistic(transmute([]int)kv, _tt(eta), _tt(cuts)))
	return .Ok
}

// The terms of wotan_bayes_lp_ordered_logistic, one per observation
@(export, link_name = "wotan_bayes_lp_ordered_logistic_pointwise")
wotan_bayes_lp_ordered_logistic_pointwise :: proc "c" (k: [^]i64, n: i64, eta, cuts: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_ordered_logistic_pointwise"
	if s := _tb_begin(fn, out, eta, cuts); s != .Ok {return s}
	kv, ok := _slice(k, n)
	if !ok || n < 1 || i64(eta.value.data.cols) != n {return _fail_in(.Invalid_Argument, fn, "k is NULL or empty, or eta does not hold n values")}
	for v in kv {if v < 0 || v > i64(cuts.value.data.cols) {return _fail_in(.Invalid_Argument, fn, "k holds a category outside 0 .. the number of cutpoints")}}
	out^ = _th(bay.lp_ordered_logistic_pointwise(transmute([]int)kv, _tt(eta), _tt(cuts)))
	return .Ok
}

// A finite mixture: log_weights (1 x K, such as the log of a Simplex parameter) and in terms the _pointwise log densities of the observations under each of the K components
@(export, link_name = "wotan_bayes_lp_mixture")
wotan_bayes_lp_mixture :: proc "c" (log_weights: ^Tensor, terms: [^]^Tensor, n_terms: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_mixture"
	ts, tok := _slice(terms, n_terms)
	if !tok || n_terms < 1 {
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "needs the terms of at least one component")
	}
	if s := _tb_begin(fn, out, ..ts); s != .Ok {return s}
	if s := _tb_begin(fn, out, log_weights); s != .Ok {return s}
	if i64(log_weights.value.data.cols) != n_terms {return _fail_in(.Invalid_Argument, fn, "log_weights needs one value per component")}
	for t in ts {if t.value.data.cols != ts[0].value.data.cols {return _fail_in(.Invalid_Argument, fn, "every row of terms needs the same length")}}
	out^ = _th(bay.lp_mixture(_tt(log_weights), transmute([]^wt.Tensor)ts))
	return .Ok
}

// The terms of wotan_bayes_lp_mixture, one per observation
@(export, link_name = "wotan_bayes_lp_mixture_pointwise")
wotan_bayes_lp_mixture_pointwise :: proc "c" (log_weights: ^Tensor, terms: [^]^Tensor, n_terms: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_mixture_pointwise"
	ts, tok := _slice(terms, n_terms)
	if !tok || n_terms < 1 {
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "needs the terms of at least one component")
	}
	if s := _tb_begin(fn, out, ..ts); s != .Ok {return s}
	if s := _tb_begin(fn, out, log_weights); s != .Ok {return s}
	if i64(log_weights.value.data.cols) != n_terms {return _fail_in(.Invalid_Argument, fn, "log_weights needs one value per component")}
	for t in ts {if t.value.data.cols != ts[0].value.data.cols {return _fail_in(.Invalid_Argument, fn, "every row of terms needs the same length")}}
	out^ = _th(bay.lp_mixture_pointwise(_tt(log_weights), transmute([]^wt.Tensor)ts))
	return .Ok
}

// Dirichlet(alpha) at the simplex theta (both 1 x K)
@(export, link_name = "wotan_bayes_lp_dirichlet")
wotan_bayes_lp_dirichlet :: proc "c" (theta, alpha: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_dirichlet"
	if s := _tb_begin(fn, out, theta, alpha); s != .Ok {return s}
	if theta.value.data.cols < 2 || theta.value.data.cols != alpha.value.data.cols {return _fail_in(.Invalid_Argument, fn, "theta and alpha need the same number of values, at least 2")}
	out^ = _th(bay.lp_dirichlet(_tt(theta), _tt(alpha)))
	return .Ok
}

// LKJ(eta) at the Cholesky factor L (1 x d*d, row-major) of a correlation matrix: a Cholesky_Corr parameter
@(export, link_name = "wotan_bayes_lp_lkj_cholesky")
wotan_bayes_lp_lkj_cholesky :: proc "c" (L: ^Tensor, d: i64, eta: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_bayes_lp_lkj_cholesky"
	if s := _tb_begin(fn, out, L); s != .Ok {return s}
	if d < 1 || d > 32768 || i64(L.value.data.cols) != d * d || !(eta > 0) || math.is_inf(eta) {return _fail_in(.Invalid_Argument, fn, "needs L with d * d values and eta > 0")}
	out^ = _th(bay.lp_lkj_cholesky(_tt(L), int(d), eta))
	return .Ok
}
