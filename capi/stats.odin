package capi

// Maximum likelihood fits of the distributions of stats (stats.fit_*), which
// return the generic Fit_Result(D): in C one struct for all of them.

import "base:runtime"
import "core:reflect"
import st "../wotan/stats"

// A maximum likelihood fit of a distribution. params holds the fitted
// parameters in the order of the distribution's functions
// (wotan_stats_<distribution>_pdf and the others take them first, in that
// order); unused entries are 0. Standard errors and covariances of a
// parameter that is fixed (the binomial's n, the generalized Pareto's loc)
// or unused are NaN.
Stats_Distribution_Fit :: struct {
	params:         [3]f64,
	n_params:       i64, // the entries of params in use
	se:             [3]f64, // standard errors of params
	cov:            [9]f64, // their covariance matrix, 3 x 3, row-major
	log_likelihood: f64,
	aic:            f64, // -2 log L + 2k
	bic:            f64, // -2 log L + k log n
	n:              i64, // observations
	k:              i64, // estimated parameters
	converged:      i32, // 1: the gradient vanishes and the Hessian is negative definite
}

// copies a Fit_Result(D) into out; D's fields are f64 or int
@(private = "file")
_fit_out :: proc(fn: string, r: st.Fit_Result($D), ok: bool, out: ^Stats_Distribution_Fit) -> Status {
	if !ok {return _fail_in(.Failed, fn, "no fit: too few or invalid observations for this distribution, or the optimizer did not converge")}
	d := r.dist
	fields := reflect.struct_fields_zipped(D)
	o: Stats_Distribution_Fit
	o.n_params = i64(len(fields))
	for f, i in fields {
		p := rawptr(uintptr(&d) + f.offset)
		switch f.type.id {
		case f64:
			o.params[i] = (^f64)(p)^
		case int:
			o.params[i] = f64((^int)(p)^)
		}
	}
	o.se = r.se
	for i in 0 ..< 3 {for j in 0 ..< 3 {o.cov[i * 3 + j] = r.cov[i][j]}}
	o.log_likelihood, o.aic, o.bic = r.log_likelihood, r.aic, r.bic
	o.n, o.k = i64(r.n), i64(r.k)
	o.converged = 1 if r.converged else 0
	out^ = o
	return .Ok
}

// The maximum likelihood fit of a normal distribution to x; params: mu, sigma.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_normal")
wotan_stats_fit_normal :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_normal: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_normal: x is NULL or its length is negative")}
	r, ok := st.fit_normal(xs)
	return _fit_out("wotan_stats_fit_normal", r, ok, out)
}

// The maximum likelihood fit of a log normal distribution to x; params: mu, sigma (of the logarithm).
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_log_normal")
wotan_stats_fit_log_normal :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_log_normal: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_log_normal: x is NULL or its length is negative")}
	r, ok := st.fit_log_normal(xs)
	return _fit_out("wotan_stats_fit_log_normal", r, ok, out)
}

// The maximum likelihood fit of a exponential distribution to x; params: rate.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_exponential")
wotan_stats_fit_exponential :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_exponential: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_exponential: x is NULL or its length is negative")}
	r, ok := st.fit_exponential(xs)
	return _fit_out("wotan_stats_fit_exponential", r, ok, out)
}

// The maximum likelihood fit of a uniform distribution to x; params: low, high.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_uniform")
wotan_stats_fit_uniform :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_uniform: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_uniform: x is NULL or its length is negative")}
	r, ok := st.fit_uniform(xs)
	return _fit_out("wotan_stats_fit_uniform", r, ok, out)
}

// The maximum likelihood fit of a laplace distribution to x; params: loc, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_laplace")
wotan_stats_fit_laplace :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_laplace: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_laplace: x is NULL or its length is negative")}
	r, ok := st.fit_laplace(xs)
	return _fit_out("wotan_stats_fit_laplace", r, ok, out)
}

// The maximum likelihood fit of a pareto distribution to x; params: shape, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_pareto")
wotan_stats_fit_pareto :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_pareto: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_pareto: x is NULL or its length is negative")}
	r, ok := st.fit_pareto(xs)
	return _fit_out("wotan_stats_fit_pareto", r, ok, out)
}

// The maximum likelihood fit of a poisson distribution to x; params: lambda.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_poisson")
wotan_stats_fit_poisson :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_poisson: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_poisson: x is NULL or its length is negative")}
	r, ok := st.fit_poisson(xs)
	return _fit_out("wotan_stats_fit_poisson", r, ok, out)
}

// The maximum likelihood fit of a geometric distribution to x; params: p.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_geometric")
wotan_stats_fit_geometric :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_geometric: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_geometric: x is NULL or its length is negative")}
	r, ok := st.fit_geometric(xs)
	return _fit_out("wotan_stats_fit_geometric", r, ok, out)
}

// The maximum likelihood fit of a binomial distribution to x; params: n (= trials), p. trials: the number of trials of each observation.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_binomial")
wotan_stats_fit_binomial :: proc "c" (x: [^]f64, x_len: i64, trials: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_binomial: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_binomial: x is NULL or its length is negative")}
	r, ok := st.fit_binomial(xs, int(trials))
	return _fit_out("wotan_stats_fit_binomial", r, ok, out)
}

// The maximum likelihood fit of a gamma distribution to x; params: shape, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_gamma")
wotan_stats_fit_gamma :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_gamma: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_gamma: x is NULL or its length is negative")}
	r, ok := st.fit_gamma(xs)
	return _fit_out("wotan_stats_fit_gamma", r, ok, out)
}

// The maximum likelihood fit of a beta distribution to x; params: a, b.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_beta")
wotan_stats_fit_beta :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_beta: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_beta: x is NULL or its length is negative")}
	r, ok := st.fit_beta(xs)
	return _fit_out("wotan_stats_fit_beta", r, ok, out)
}

// The maximum likelihood fit of a weibull distribution to x; params: shape, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_weibull")
wotan_stats_fit_weibull :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_weibull: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_weibull: x is NULL or its length is negative")}
	r, ok := st.fit_weibull(xs)
	return _fit_out("wotan_stats_fit_weibull", r, ok, out)
}

// The maximum likelihood fit of a gumbel distribution to x; params: loc, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_gumbel")
wotan_stats_fit_gumbel :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_gumbel: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_gumbel: x is NULL or its length is negative")}
	r, ok := st.fit_gumbel(xs)
	return _fit_out("wotan_stats_fit_gumbel", r, ok, out)
}

// The maximum likelihood fit of a logistic distribution to x; params: loc, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_logistic")
wotan_stats_fit_logistic :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_logistic: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_logistic: x is NULL or its length is negative")}
	r, ok := st.fit_logistic(xs)
	return _fit_out("wotan_stats_fit_logistic", r, ok, out)
}

// The maximum likelihood fit of a cauchy distribution to x; params: loc, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_cauchy")
wotan_stats_fit_cauchy :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_cauchy: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_cauchy: x is NULL or its length is negative")}
	r, ok := st.fit_cauchy(xs)
	return _fit_out("wotan_stats_fit_cauchy", r, ok, out)
}

// The maximum likelihood fit of a gen extreme distribution to x; params: shape, loc, scale.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_gen_extreme")
wotan_stats_fit_gen_extreme :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_gen_extreme: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_gen_extreme: x is NULL or its length is negative")}
	r, ok := st.fit_gen_extreme(xs)
	return _fit_out("wotan_stats_fit_gen_extreme", r, ok, out)
}

// The maximum likelihood fit of a gen pareto distribution to x; params: shape, loc (= the loc given), scale. loc: the known location (0 in Odin), below every observation.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_gen_pareto")
wotan_stats_fit_gen_pareto :: proc "c" (x: [^]f64, x_len: i64, loc: f64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_gen_pareto: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_gen_pareto: x is NULL or its length is negative")}
	r, ok := st.fit_gen_pareto(xs, loc)
	return _fit_out("wotan_stats_fit_gen_pareto", r, ok, out)
}

// The maximum likelihood fit of a negative binomial distribution to x; params: n, p.
// FAILED if x does not fit the distribution (too few, or outside its support).
@(export, link_name = "wotan_stats_fit_negative_binomial")
wotan_stats_fit_negative_binomial :: proc "c" (x: [^]f64, x_len: i64, out: ^Stats_Distribution_Fit) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_stats_fit_negative_binomial: out is NULL")}
	out^ = {}
	xs, xok := _slice(x, x_len)
	if !xok {return _fail(.Invalid_Argument, "wotan_stats_fit_negative_binomial: x is NULL or its length is negative")}
	r, ok := st.fit_negative_binomial(xs)
	return _fit_out("wotan_stats_fit_negative_binomial", r, ok, out)
}
