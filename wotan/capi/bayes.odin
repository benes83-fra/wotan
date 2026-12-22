package capi

import "base:runtime"
import "core:math/rand"
import bay "../bayes"

// ---------------------------------------------------------------------------
// MCMC on a log density written in the calling language
// ---------------------------------------------------------------------------

// The log density (up to a constant) at x[0 .. dim-1]. With has_gradient
// set, write the gradient into grad when grad is not NULL; grad is NULL when
// only the value is needed. It is called from several threads at once (one
// per chain) unless serial is set.
Bayes_Log_Density :: #type proc "c" (x: [^]f64, grad: [^]f64, dim: i64, user: rawptr) -> f64

Bayes_Sample_Options :: struct {
	struct_size:  i64,
	sampler:      Bayes_Sampler, // NUTS (default), Metropolis, Slice, Variational
	chains:       i32, // 0 = 4
	warmup:       i32, // 0 = 1000, -1 = none
	draws:        i32, // 0 = 1000
	has_gradient: i32, // the log density fills grad; otherwise central differences
	serial:       i32, // run the chains one after another on the calling thread
	seed:         u64, // 0 = a random seed
	init_radius:  f64, // random starts uniform in (-r, r); 0 = 2
	init:         [^]f64, // NULL, or the start of every chain (dim values)
}
#assert(size_of(Bayes_Sample_Options) == 56)

@(private = "file")
_Callback :: struct {
	f:    Bayes_Log_Density,
	user: rawptr,
}

@(private = "file")
_trampoline :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	cb := (^_Callback)(data)
	return cb.f(raw_data(x), raw_data(grad), i64(len(x)), cb.user)
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_sample_options_init")
wotan_bayes_sample_options_init :: proc "c" (out: ^Bayes_Sample_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Sample_Options)
}

// Draws from the distribution with log density f over dim coordinates; user
// is passed to f. options NULL = defaults. Free the result with
// wotan_bayes_sample_result_free.
@(export, link_name = "wotan_bayes_sample")
wotan_bayes_sample :: proc "c" (
	f: Bayes_Log_Density,
	user: rawptr,
	dim: i64,
	options: ^Bayes_Sample_Options,
	out: ^^Bayes_Sample_Result,
) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD() // rolls back only this call's temp memory
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_bayes_sample: out is NULL")}
	out^ = nil
	o, ook := _read_options(options, Bayes_Sample_Options)
	if f == nil || dim < 1 || !ook {
		return _fail(.Invalid_Argument, "wotan_bayes_sample: needs a log density, dim >= 1 and options with struct_size set")
	}
	if o.sampler < .NUTS || o.sampler > .Variational {
		return _fail(.Invalid_Argument, "wotan_bayes_sample: sampler is not a valid wotan_bayes_sampler")
	}
	if o.chains < 0 || o.draws < 0 || o.warmup < -1 {
		return _fail(.Invalid_Argument, "wotan_bayes_sample: chains and draws must be >= 0, warmup >= -1")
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
	res := new(Bayes_Sample_Result)
	ok: bool
	res.value, ok = bay.sample(_trampoline, &cb, int(dim), so)
	if !ok {
		free(res)
		return _fail(.Failed, "wotan_bayes_sample: invalid options, or no chain found a finite starting point")
	}
	out^ = res
	return .Ok
}

// The summary and diagnostics of coordinate j over all chains; prob 0 = 0.95.
@(export, link_name = "wotan_bayes_sample_summary")
wotan_bayes_sample_summary :: proc "c" (
	h: ^Bayes_Sample_Result,
	j: i64,
	prob: f64,
	out: ^Bayes_Chain_Summary,
) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD() // rolls back only this call's temp memory
	_clear_error()
	if h == nil || out == nil || j < 0 || j >= i64(h.value.dim) {
		return _fail(.Invalid_Argument, "wotan_bayes_sample_summary: invalid handle, output or index")
	}
	p := prob if prob != 0 else 0.95
	chains := bay.sample_chains(h.value, int(j), context.temp_allocator)
	s, ok := bay.summarize_chains(chains, p)
	if !ok {return _fail(.Failed, "wotan_bayes_sample_summary: prob outside (0, 1) or too few draws")}
	out^ = _bayes_chain_summary(s)
	return .Ok
}

// ---------------------------------------------------------------------------
// GLMs
// ---------------------------------------------------------------------------

#assert(len(Bayes_Glm_Family) == len(bay.Glm_Family))

Bayes_Glm_Options :: struct {
	struct_size: i64,
	chains:      i32, // 0 = 4
	warmup:      i32, // 0 = 1000, -1 = none
	draws:       i32, // 0 = 1000
	serial:      i32, // run the chains one after another on the calling thread
	seed:        u64, // 0 = a random seed
	trials:      [^]f64, // binomial: n trials per row, or NULL (y in {0, 1})
	offset:      [^]f64, // n values added to the linear predictor, or NULL
	groups:      [^]i64, // n group indices 0 .. G-1 for a varying intercept, or NULL
}
#assert(size_of(Bayes_Glm_Options) == 56)

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_options_init")
wotan_bayes_glm_options_init :: proc "c" (out: ^Bayes_Glm_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_Options)
}

// A Bayesian GLM sampled by NUTS with wotan's default priors. x: n x p
// predictors, row-major, without an intercept column; y: n values. options
// NULL = defaults. Free the fit with wotan_bayes_bayes_glm_free.
@(export, link_name = "wotan_bayes_glm")
wotan_bayes_glm :: proc "c" (
	x: [^]f64,
	y: [^]f64,
	n: i64,
	p: i64,
	family: Bayes_Glm_Family,
	options: ^Bayes_Glm_Options,
	out: ^^Bayes_Bayes_Glm,
) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD() // rolls back only this call's temp memory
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
	if family < min(Bayes_Glm_Family) || family > max(Bayes_Glm_Family) {
		return _fail(.Invalid_Argument, "wotan_bayes_glm: family is not a valid wotan_bayes_glm_family")
	}
	if o.chains < 0 || o.draws < 0 || o.warmup < -1 {
		return _fail(.Invalid_Argument, "wotan_bayes_glm: chains and draws must be >= 0, warmup >= -1")
	}
	trials, _ := _slice(o.trials, n if o.trials != nil else 0)
	offset, _ := _slice(o.offset, n if o.offset != nil else 0)
	groups, _ := _slice(o.groups, n if o.groups != nil else 0)
	go := bay.Bayes_Glm_Options {
		trials = trials,
		offset = offset,
		groups = transmute([]int)groups,
	}
	go.sample.chains = int(o.chains)
	go.sample.warmup = int(o.warmup)
	go.sample.draws = int(o.draws)
	go.sample.serial = o.serial != 0
	state := rand.create(o.seed if o.seed != 0 else rand.uint64())
	context.random_generator = rand.default_random_generator(&state)
	fit := new(Bayes_Bayes_Glm)
	ok: bool
	fit.value, ok = bay.bayes_glm(xs, ys, int(p), bay.Glm_Family(family), go)
	if !ok {
		free(fit)
		return _fail(.Failed, "wotan_bayes_glm: invalid data for the family, or no chain found a finite starting point")
	}
	out^ = fit
	return .Ok
}
