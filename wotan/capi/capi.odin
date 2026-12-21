package capi

// The C interface of wotan: a shared library that C, C++, Rust, Python, Java
// and any other language with a C foreign function interface can call. The
// declarations are in wotan.h next to this file. Build it with
//
//     odin build wotan/capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
//
// (wotan.so on Linux, wotan.dylib on macOS), which also writes the import
// library wotan.lib on Windows. On Windows use lld: the default linker
// writes an import library that MSVC's link.exe rejects.
//
// Conventions, the same for every function:
//   - Arrays are a pointer and a length; matrices are row-major.
//   - Functions that can fail return a Wotan_Status; on failure
//     wotan_last_error() gives the reason (per thread).
//   - Options are structs whose first field is struct_size; a zero field
//     means the default, so zero the struct and set struct_size (or call the
//     *_options_init function). A caller built against an older, shorter
//     struct keeps working: the fields it does not know get their defaults.
//   - Results that hold arrays are opaque handles, read through accessors and
//     freed with their *_free function. Pointers returned by accessors are
//     borrowed: they stay valid until the handle is freed.
//   - Booleans and enums are 32-bit integers.
//   - Inputs are checked before wotan sees them, so invalid arguments give
//     an error status rather than ending the process.

import "base:runtime"
import "core:math/rand"
import "core:mem"
import bay "../bayes"
import fin "../finance"
import st "../stats"
import "../util"

#assert(size_of(int) == 8, "the C interface assumes a 64-bit target")

API_VERSION :: 1

Status :: enum i32 {
	Ok               = 0,
	Invalid_Argument = 1,
	Failed           = 2,
}

@(private = "file", thread_local)
_error_buf: [512]u8

@(private = "file")
_fail :: proc(status: Status, msg: string) -> Status {
	n := min(len(msg), len(_error_buf) - 1)
	copy(_error_buf[:n], msg)
	_error_buf[n] = 0
	return status
}

@(private = "file")
_clear_error :: proc() {
	_error_buf[0] = 0
}

// a slice over n values at p; ok = false for a negative n or a nil pointer
// with n > 0
@(private = "file")
_slice :: proc(p: [^]$T, n: i64) -> ([]T, bool) {
	if n < 0 || (p == nil && n > 0) {return nil, false}
	if n == 0 {return nil, true}
	return p[:n], true
}

// the options struct at p, the fields beyond the caller's struct_size left
// at zero (their defaults); a nil p gives all defaults
@(private = "file")
_read_options :: proc(p: rawptr, $T: typeid) -> (o: T, ok: bool) {
	if p == nil {return {}, true}
	size := (^i64)(p)^
	if size < size_of(i64) {return {}, false}
	mem.copy(&o, p, min(int(size), size_of(T)))
	return o, true
}

// ---------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------

@(export, link_name = "wotan_api_version")
wotan_api_version :: proc "c" () -> i32 {
	return API_VERSION
}

@(export, link_name = "wotan_last_error")
wotan_last_error :: proc "c" () -> cstring {
	return cstring(&_error_buf[0])
}

// threads used by wotan's parallel loops: 0 = one per logical processor,
// 1 = serial. Set it before calling other functions.
@(export, link_name = "wotan_set_max_threads")
wotan_set_max_threads :: proc "c" (n: i32) {
	util.parallel_max_threads = max(int(n), 0)
}

// ---------------------------------------------------------------------------
// stats: t-tests
// ---------------------------------------------------------------------------

Mean_Test :: struct {
	statistic: f64,
	p_value:   f64,
	df:        f64,
	estimate:  f64,
	std_error: f64,
	ci_low:    f64,
	ci_high:   f64,
}

@(private = "file")
_mean_test :: proc(r: st.Mean_Test_Result) -> Mean_Test {
	return {r.statistic, r.p_value, r.df, r.estimate, r.std_error, r.ci_low, r.ci_high}
}

@(private = "file")
_alternative :: proc(a: i32) -> (st.Alternative, bool) {
	if a < 0 || a > i32(max(st.Alternative)) {return {}, false}
	return st.Alternative(a), true
}

@(export, link_name = "wotan_t_test_one_sample")
wotan_t_test_one_sample :: proc "c" (
	x: [^]f64,
	n: i64,
	mu: f64,
	alternative: i32,
	confidence: f64,
	out: ^Mean_Test,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	xs, xok := _slice(x, n)
	alt, aok := _alternative(alternative)
	if !xok || !aok || out == nil {
		return _fail(.Invalid_Argument, "wotan_t_test_one_sample: invalid argument")
	}
	conf := confidence if confidence != 0 else 0.95
	r, ok := st.t_test_one_sample(xs, mu, alt, conf)
	if !ok {
		return _fail(.Failed, "wotan_t_test_one_sample: needs 2 finite values and a confidence in (0, 1)")
	}
	out^ = _mean_test(r)
	return .Ok
}

@(export, link_name = "wotan_t_test_two_sample")
wotan_t_test_two_sample :: proc "c" (
	x: [^]f64,
	nx: i64,
	y: [^]f64,
	ny: i64,
	mu: f64,
	equal_var: i32,
	alternative: i32,
	confidence: f64,
	out: ^Mean_Test,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	xs, xok := _slice(x, nx)
	ys, yok := _slice(y, ny)
	alt, aok := _alternative(alternative)
	if !xok || !yok || !aok || out == nil {
		return _fail(.Invalid_Argument, "wotan_t_test_two_sample: invalid argument")
	}
	conf := confidence if confidence != 0 else 0.95
	r, ok := st.t_test_two_sample(xs, ys, mu, equal_var != 0, alt, conf)
	if !ok {
		return _fail(
			.Failed,
			"wotan_t_test_two_sample: needs 2 finite values per sample and a confidence in (0, 1)",
		)
	}
	out^ = _mean_test(r)
	return .Ok
}

// ---------------------------------------------------------------------------
// finance: Black-Scholes
// ---------------------------------------------------------------------------

Greeks :: struct {
	price: f64,
	delta: f64,
	gamma: f64,
	vega:  f64, // per percentage point of sigma
	theta: f64, // per calendar day, the change as time passes
	rho:   f64, // per percentage point of r
}

// is_put: 0 = call, 1 = put
@(export, link_name = "wotan_black_scholes")
wotan_black_scholes :: proc "c" (
	S, K, T, r, sigma: f64,
	is_put: i32,
	out: ^Greeks,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	if out == nil || !(S > 0) || !(K > 0) || !(T > 0) || !(sigma > 0) || r != r {
		return _fail(
			.Invalid_Argument,
			"wotan_black_scholes: S, K, T and sigma must be positive and r a number",
		)
	}
	g := fin.compute_greeks(S, K, T, r, sigma, .Put if is_put != 0 else .Call)
	out^ = {g.price, g.delta, g.gamma, g.vega, g.theta, g.rho}
	return .Ok
}

// ---------------------------------------------------------------------------
// bayes: summaries of draws
// ---------------------------------------------------------------------------

Chain_Summary :: struct {
	n:         i64,
	mean:      f64,
	sd:        f64,
	median:    f64,
	lower:     f64,
	upper:     f64,
	hdi_lower: f64,
	hdi_upper: f64,
	prob:      f64,
	mcse_mean: f64,
	mcse_sd:   f64,
	ess_bulk:  f64,
	ess_tail:  f64,
	rhat:      f64,
}

@(private = "file")
_chain_summary :: proc(s: bay.Chain_Summary) -> Chain_Summary {
	d := s.draws
	return {
		i64(d.n),
		d.mean,
		d.sd,
		d.median,
		d.lower,
		d.upper,
		d.hdi_lower,
		d.hdi_upper,
		d.prob,
		s.mcse_mean,
		s.mcse_sd,
		s.ess_bulk,
		s.ess_tail,
		s.rhat,
	}
}

// ---------------------------------------------------------------------------
// bayes: MCMC on a log density written in the calling language
// ---------------------------------------------------------------------------

// The log density (up to a constant) at x[0 .. dim-1]. With has_gradient set
// it also writes the gradient into grad when grad is not NULL; grad is NULL
// when only the value is needed. It is called from several threads at once
// (one per chain) unless serial is set.
Log_Density :: #type proc "c" (x: [^]f64, grad: [^]f64, dim: i64, user: rawptr) -> f64

Sample_Options :: struct {
	struct_size:  i64,
	sampler:      i32, // 0 NUTS, 1 Metropolis, 2 Slice, 3 Variational
	chains:       i32, // 0 = 4
	warmup:       i32, // 0 = 1000, -1 = none
	draws:        i32, // 0 = 1000
	has_gradient: i32, // the log density fills grad; otherwise central differences
	serial:       i32, // run the chains one after another on the calling thread
	seed:         u64, // 0 = a random seed
	init_radius:  f64, // random starts uniform in (-r, r); 0 = 2
	init:         [^]f64, // NULL, or the start of every chain (dim values)
}
#assert(size_of(Sample_Options) == 56)

@(private = "file")
_Callback :: struct {
	f:    Log_Density,
	user: rawptr,
}

@(private = "file")
_trampoline :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	cb := (^_Callback)(data)
	return cb.f(raw_data(x), raw_data(grad), i64(len(x)), cb.user)
}

@(export, link_name = "wotan_sample_options_init")
wotan_sample_options_init :: proc "c" (o: ^Sample_Options) {
	if o == nil {return}
	o^ = {}
	o.struct_size = size_of(Sample_Options)
}

@(export, link_name = "wotan_sample")
wotan_sample :: proc "c" (
	f: Log_Density,
	user: rawptr,
	dim: i64,
	options: ^Sample_Options,
	out: ^^bay.Sample_Result,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_sample: out is NULL")}
	out^ = nil
	o, ook := _read_options(options, Sample_Options)
	if f == nil || dim < 1 || !ook {
		return _fail(.Invalid_Argument, "wotan_sample: needs a log density, dim >= 1 and valid options")
	}
	if o.sampler < 0 || o.sampler > i32(bay.Sampler.Variational) {
		return _fail(.Invalid_Argument, "wotan_sample: sampler must be 0 (NUTS) to 3 (Variational)")
	}
	if o.chains < 0 || o.draws < 0 || o.warmup < -1 {
		return _fail(.Invalid_Argument, "wotan_sample: chains and draws must be >= 0, warmup >= -1")
	}
	init, _ := _slice(o.init, dim if o.init != nil else 0)
	so := bay.Sample_Options {
		sampler      = bay.Sampler(o.sampler),
		chains       = int(o.chains),
		warmup       = int(o.warmup),
		draws        = int(o.draws),
		has_gradient = o.has_gradient != 0,
		serial       = o.serial != 0,
		init_radius  = o.init_radius,
		init         = init,
	}
	// at function scope: a context change inside a block ends with the block
	state := rand.create(o.seed if o.seed != 0 else rand.uint64())
	context.random_generator = rand.default_random_generator(&state)
	cb := _Callback{f, user}
	res := new(bay.Sample_Result)
	ok: bool
	res^, ok = bay.sample(_trampoline, &cb, int(dim), so)
	if !ok {
		free(res)
		return _fail(
			.Failed,
			"wotan_sample: invalid options, or no chain found a finite starting point",
		)
	}
	out^ = res
	return .Ok
}

@(export, link_name = "wotan_sample_free")
wotan_sample_free :: proc "c" (h: ^bay.Sample_Result) {
	if h == nil {return}
	context = runtime.default_context()
	bay.sample_result_destroy(h)
	free(h)
}

@(export, link_name = "wotan_sample_dims")
wotan_sample_dims :: proc "c" (h: ^bay.Sample_Result, chains, draws, dim: ^i64) {
	if h == nil {return}
	if chains != nil {chains^ = i64(h.chains)}
	if draws != nil {draws^ = i64(h.draws)}
	if dim != nil {dim^ = i64(h.dim)}
}

// chain c, draw i, coordinate j at [(c * draws + i) * dim + j]; borrowed
@(export, link_name = "wotan_sample_draws")
wotan_sample_draws :: proc "c" (h: ^bay.Sample_Result) -> [^]f64 {
	if h == nil {return nil}
	return raw_data(h.samples)
}

@(export, link_name = "wotan_sample_divergences")
wotan_sample_divergences :: proc "c" (h: ^bay.Sample_Result) -> i64 {
	if h == nil {return 0}
	return i64(h.divergences)
}

// the summary and diagnostics of coordinate j over all chains; prob 0 = 0.95
@(export, link_name = "wotan_sample_summary")
wotan_sample_summary :: proc "c" (
	h: ^bay.Sample_Result,
	j: i64,
	prob: f64,
	out: ^Chain_Summary,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	if h == nil || out == nil || j < 0 || j >= i64(h.dim) {
		return _fail(.Invalid_Argument, "wotan_sample_summary: invalid handle, output or index")
	}
	p := prob if prob != 0 else 0.95
	chains := bay.sample_chains(h^, int(j), context.temp_allocator)
	s, ok := bay.summarize_chains(chains, p)
	if !ok {return _fail(.Failed, "wotan_sample_summary: prob outside (0, 1) or too few draws")}
	out^ = _chain_summary(s)
	return .Ok
}

// ---------------------------------------------------------------------------
// bayes: GLMs
// ---------------------------------------------------------------------------

Bayes_Glm_Options :: struct {
	struct_size: i64,
	chains:      i32, // 0 = 4
	warmup:      i32, // 0 = 1000, -1 = none
	draws:       i32, // 0 = 1000
	serial:      i32,
	seed:        u64, // 0 = a random seed
	trials:      [^]f64, // binomial: n trials per row, or NULL (y in {0, 1})
	offset:      [^]f64, // n values added to the linear predictor, or NULL
	groups:      [^]i64, // n group indices 0 .. G-1 for a varying intercept, or NULL
}
#assert(size_of(Bayes_Glm_Options) == 56)

@(export, link_name = "wotan_bayes_glm_options_init")
wotan_bayes_glm_options_init :: proc "c" (o: ^Bayes_Glm_Options) {
	if o == nil {return}
	o^ = {}
	o.struct_size = size_of(Bayes_Glm_Options)
}

// x: n x p predictors, row-major (without an intercept column); y: n values.
// family: the order of wotan's Glm_Family (0 Gaussian, 1 Binomial,
// 2 Poisson, 3 Negative_Binomial, 4 Gamma, 5 Student_T, ...).
@(export, link_name = "wotan_bayes_glm")
wotan_bayes_glm :: proc "c" (
	x: [^]f64,
	y: [^]f64,
	n: i64,
	p: i64,
	family: i32,
	options: ^Bayes_Glm_Options,
	out: ^^bay.Bayes_Glm,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_bayes_glm: out is NULL")}
	out^ = nil
	o, ook := _read_options(options, Bayes_Glm_Options)
	if !ook {return _fail(.Invalid_Argument, "wotan_bayes_glm: struct_size of the options is not set")}
	if n < 1 || p < 0 || n > max(i64) / max(p, 1) {
		return _fail(.Invalid_Argument, "wotan_bayes_glm: needs n >= 1 and p >= 0")
	}
	xs, xok := _slice(x, n * p)
	ys, yok := _slice(y, n)
	if !xok || !yok {return _fail(.Invalid_Argument, "wotan_bayes_glm: x or y is NULL")}
	if family < 0 || family > i32(max(bay.Glm_Family)) {
		return _fail(.Invalid_Argument, "wotan_bayes_glm: unknown family")
	}
	if o.chains < 0 || o.draws < 0 || o.warmup < -1 {
		return _fail(.Invalid_Argument, "wotan_bayes_glm: chains and draws must be >= 0, warmup >= -1")
	}
	trials, _ := _slice(o.trials, n if o.trials != nil else 0)
	offset, _ := _slice(o.offset, n if o.offset != nil else 0)
	groups_i64, _ := _slice(o.groups, n if o.groups != nil else 0)
	go := bay.Bayes_Glm_Options {
		trials = trials,
		offset = offset,
		groups = transmute([]int)groups_i64,
	}
	go.sample.chains = int(o.chains)
	go.sample.warmup = int(o.warmup)
	go.sample.draws = int(o.draws)
	go.sample.serial = o.serial != 0
	// at function scope: a context change inside a block ends with the block
	state := rand.create(o.seed if o.seed != 0 else rand.uint64())
	context.random_generator = rand.default_random_generator(&state)
	fit := new(bay.Bayes_Glm)
	ok: bool
	fit^, ok = bay.bayes_glm(xs, ys, int(p), bay.Glm_Family(family), go)
	if !ok {
		free(fit)
		return _fail(
			.Failed,
			"wotan_bayes_glm: invalid data for the family, or no chain found a finite starting point",
		)
	}
	out^ = fit
	return .Ok
}

@(export, link_name = "wotan_bayes_glm_free")
wotan_bayes_glm_free :: proc "c" (h: ^bay.Bayes_Glm) {
	if h == nil {return}
	context = runtime.default_context()
	bay.bayes_glm_destroy(h)
	free(h)
}

// q: the natural parameters per draw (intercept first, then the p slopes at
// slope_index, then the family's other parameters); draws: all chains
@(export, link_name = "wotan_bayes_glm_dims")
wotan_bayes_glm_dims :: proc "c" (h: ^bay.Bayes_Glm, draws, q, slope_index: ^i64) {
	if h == nil {return}
	if draws != nil {draws^ = i64(h.sample.chains * h.sample.draws)}
	if q != nil {q^ = i64(h.q)}
	if slope_index != nil {slope_index^ = i64(h.slope_index)}
}

// draw s, parameter j at [s * q + j]; borrowed
@(export, link_name = "wotan_bayes_glm_draws")
wotan_bayes_glm_draws :: proc "c" (h: ^bay.Bayes_Glm) -> [^]f64 {
	if h == nil {return nil}
	return raw_data(h.draws)
}

@(export, link_name = "wotan_bayes_glm_summary")
wotan_bayes_glm_summary :: proc "c" (h: ^bay.Bayes_Glm, j: i64, out: ^Chain_Summary) -> Status {
	context = runtime.default_context()
	_clear_error()
	if h == nil || out == nil || j < 0 || j >= i64(len(h.summary)) {
		return _fail(.Invalid_Argument, "wotan_bayes_glm_summary: invalid handle, output or index")
	}
	out^ = _chain_summary(h.summary[j])
	return .Ok
}

// The posterior draws of the mean response at the p predictors x_new, into
// out (at least draws values). group: a fitted group's index, or -1 for a
// new group (its effect drawn from the population). Not for categorical
// fits or fits with zero-inflation, auxiliary or smooth predictors.
@(export, link_name = "wotan_bayes_glm_mean")
wotan_bayes_glm_mean :: proc "c" (
	h: ^bay.Bayes_Glm,
	x_new: [^]f64,
	p: i64,
	group: i64,
	out: [^]f64,
	out_len: i64,
) -> Status {
	context = runtime.default_context()
	defer free_all(context.temp_allocator)
	_clear_error()
	if h == nil || out == nil {return _fail(.Invalid_Argument, "wotan_bayes_glm_mean: invalid handle or output")}
	m := &h.model
	if m.family == .Categorical || m.zi_p != 0 || m.aux_p != 0 || len(m.smooths) != 0 {
		return _fail(
			.Invalid_Argument,
			"wotan_bayes_glm_mean: not for categorical fits or fits with zero-inflation, auxiliary or smooth predictors",
		)
	}
	xs, xok := _slice(x_new, p)
	if !xok || int(p) != m.p {
		return _fail(.Invalid_Argument, "wotan_bayes_glm_mean: x_new needs one value per predictor")
	}
	S := i64(h.sample.chains * h.sample.draws)
	if out_len < S {return _fail(.Invalid_Argument, "wotan_bayes_glm_mean: out is shorter than the draws")}
	mu := bay.bayes_glm_mean(h^, xs, int(group), allocator = context.temp_allocator)
	copy(out[:S], mu)
	return .Ok
}
