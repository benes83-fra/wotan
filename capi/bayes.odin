package capi

import "base:runtime"
import "core:math"
import bay "../wotan/bayes"

// ---------------------------------------------------------------------------
// MCMC on a log density written in the calling language
// ---------------------------------------------------------------------------

// Draws from the distribution with log density f (wotan_bayes_log_density,
// generated) over dim coordinates; user is passed to f. With has_gradient
// set, f writes the gradient into grad when grad_len > 0; grad is NULL when
// only the value is needed. f is called from several threads at once (one per
// chain) unless serial is set. options NULL = defaults (NUTS, 4 chains of 1000 draws after
// 1000 warmup iterations); seed with wotan_set_seed. Free the result with
// wotan_bayes_sample_result_free.
@(export, link_name = "wotan_bayes_sample")
wotan_bayes_sample :: proc "c" (
	f: Bayes_Log_Density,
	user: rawptr,
	dim: i64,
	options: ^Bayes_Sample_Options,
	out: ^^Bayes_Sample_Result,
) -> Status {
	context = _context() // with the seed of wotan_set_seed
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD() // rolls back only this call's temp memory
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_bayes_sample: out is NULL")}
	out^ = nil
	if f == nil || dim < 1 {return _fail(.Invalid_Argument, "wotan_bayes_sample: needs a log density and dim >= 1")}
	so, msg := _bayes_sample_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_bayes_sample", msg)}
	if so.sampler == .SMC {
		return _fail(.Invalid_Argument, "wotan_bayes_sample: SMC needs the prior and the likelihood apart; it is not for a log density")
	}
	cb := _Bayes_Log_Density_Ctx{f, user}
	res := new(Bayes_Sample_Result)
	ok: bool
	res.value, ok = bay.sample(_bayes_log_density_tramp, &cb, int(dim), so)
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
	trials:      [^]f64, // binomial: n trials per row, or NULL (y in {0, 1})
	offset:      [^]f64, // n values added to the linear predictor, or NULL
	groups:      [^]i64, // n group indices 0 .. G-1 for a varying intercept, or NULL
	sample:      ^Bayes_Sample_Options, // the sampler's options, or NULL for its defaults
}
#assert(size_of(Bayes_Glm_Options) == 40)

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
	context = _context() // with the seed of wotan_set_seed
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
	so, msg := _bayes_sample_options_in(o.sample)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_bayes_glm", msg)}
	trials, _ := _slice(o.trials, n if o.trials != nil else 0)
	offset, _ := _slice(o.offset, n if o.offset != nil else 0)
	groups, _ := _slice(o.groups, n if o.groups != nil else 0)
	go := bay.Bayes_Glm_Options {
		trials = trials,
		offset = offset,
		groups = transmute([]int)groups,
		sample = so,
	}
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

// ---------------------------------------------------------------------------
// Models as callbacks: SMC, LOO moment matching, power-scaling, SBC, k-fold
// ---------------------------------------------------------------------------

// A log density or likelihood at x, value only
Bayes_Log_Value_Fn :: #type proc "c" (x: [^]f64, x_len: i64, data: rawptr) -> f64

// Writes a draw from the prior into out_x
Bayes_Prior_Draw_Fn :: #type proc "c" (out_x: [^]f64, out_x_len: i64, data: rawptr)

// log p(y_i | x) of observation i
Bayes_Log_Lik_I_Fn :: #type proc "c" (x: [^]f64, x_len: i64, i: i64, data: rawptr) -> f64

// The reported quantities at x: out_len values into out
Bayes_Transform_Fn :: #type proc "c" (x: [^]f64, x_len: i64, out: [^]f64, out_len: i64, data: rawptr)

// The callbacks of an SMC model: the normalized log prior (with the Jacobian
// of the sampled scale) and the log likelihood (with its constants; -INFINITY
// where impossible), both called with grad_len = 0, and a prior draw. They
// may be called from several threads at once.
Bayes_Smc_Callbacks :: struct {
	log_prior:  Bayes_Log_Density,
	log_lik:    Bayes_Log_Density,
	prior_draw: Bayes_Prior_Draw_Fn,
	data:       rawptr,
}

// The callbacks of a LOO model: the posterior's log density on the
// unconstrained scale (with Jacobians; grad_len = 0) and log p(y_i | x)
Bayes_Loo_Callbacks :: struct {
	log_density: Bayes_Log_Density,
	log_lik_i:   Bayes_Log_Lik_I_Fn,
	data:        rawptr,
}

// The callbacks of a power-scaling model: the posterior's log density (as for
// LOO), the power-scaled log prior and the log likelihood (either may be NULL
// to skip that component), and optionally a transform to out_dim reported
// quantities (NULL: x itself)
Bayes_Powerscale_Callbacks :: struct {
	log_density: Bayes_Log_Density,
	log_prior:   Bayes_Log_Value_Fn,
	log_lik:     Bayes_Log_Value_Fn,
	transform:   Bayes_Transform_Fn,
	out_dim:     i64,
	data:        rawptr,
}

// An SMC model (from callbacks or a GLM): give it to wotan_bayes_smc; free it
// with wotan_bayes_smc_model_free
Bayes_Smc_Model :: struct {
	value: bay.Smc_Model,
	c:     Bayes_Smc_Callbacks,
	dim:   int, // a GLM's dimension (0: any)
}

// A LOO model (from callbacks or a fitted GLM) for
// wotan_bayes_loo_moment_match
Bayes_Loo_Model :: struct {
	value: bay.Loo_Model,
	c:     Bayes_Loo_Callbacks,
	dim:   int,
	n_obs: int,
}

// A power-scaling model (from callbacks or a fitted GLM) for
// wotan_bayes_powerscale_sensitivity_model, _sequence_model and
// _moment_match
Bayes_Powerscale_Model :: struct {
	value: bay.Powerscale_Model,
	c:     Bayes_Powerscale_Callbacks,
	dim:   int,
}

@(private)
_smc_c_prior :: proc(x, grad: []f64, data: rawptr) -> f64 {
	h := (^Bayes_Smc_Model)(data)
	return h.c.log_prior(raw_data(x), i64(len(x)), raw_data(grad), i64(len(grad)), h.c.data)
}

@(private)
_smc_c_lik :: proc(x, grad: []f64, data: rawptr) -> f64 {
	h := (^Bayes_Smc_Model)(data)
	return h.c.log_lik(raw_data(x), i64(len(x)), raw_data(grad), i64(len(grad)), h.c.data)
}

@(private)
_smc_c_draw :: proc(x: []f64, data: rawptr) {
	h := (^Bayes_Smc_Model)(data)
	h.c.prior_draw(raw_data(x), i64(len(x)), h.c.data)
}

// An SMC model of C callbacks (copied; data is passed to them)
@(export, link_name = "wotan_bayes_smc_model_new")
wotan_bayes_smc_model_new :: proc "c" (callbacks: ^Bayes_Smc_Callbacks, out: ^^Bayes_Smc_Model) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_bayes_smc_model_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if callbacks == nil || callbacks.log_prior == nil || callbacks.log_lik == nil || callbacks.prior_draw == nil {return _fail_in(.Invalid_Argument, fn, "needs log_prior, log_lik and prior_draw")}
	h := new(Bayes_Smc_Model)
	h.c = callbacks^
	h.value = {_smc_c_prior, _smc_c_lik, _smc_c_draw, h}
	out^ = h
	return .Ok
}

// The SMC model of a GLM's model (wotan_bayes_bayes_glm_get_model): borrowed,
// keep the GLM until the model is freed. Fails for a model with an improper
// prior.
@(export, link_name = "wotan_bayes_glm_smc_model")
wotan_bayes_glm_smc_model :: proc "c" (m: ^Bayes_Bayes_Glm_Model, out: ^^Bayes_Smc_Model) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_bayes_glm_smc_model"
	if out == nil || m == nil {return _fail_in(.Invalid_Argument, fn, "m or out is NULL")}
	out^ = nil
	model, ok := bay.bayes_glm_smc_model(&m.value)
	if !ok {return _fail_in(.Failed, fn, "the model's prior is improper (SMC draws from the prior)")}
	out^ = new_clone(Bayes_Smc_Model{value = model, dim = m.value.dim})
	return .Ok
}

// Frees an SMC model (NULL is ignored)
@(export, link_name = "wotan_bayes_smc_model_free")
wotan_bayes_smc_model_free :: proc "c" (h: ^Bayes_Smc_Model) {
	if h == nil {return}
	context = _context()
	free(h)
}

// Sequential Monte Carlo (tempering from the prior to the posterior) on a
// model of dim coordinates: draws, the log evidence and its standard error.
// options NULL = defaults; seed with wotan_set_seed.
@(export, link_name = "wotan_bayes_smc")
wotan_bayes_smc :: proc "c" (model: ^Bayes_Smc_Model, dim: i64, options: ^Bayes_Smc_Options, out: ^^Bayes_Smc_Result) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_smc"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	if dim < 1 || dim > 1 << 20 || (model.dim != 0 && dim != i64(model.dim)) {return _fail_in(.Invalid_Argument, fn, "dim must be at least 1 (the GLM's dimension for a GLM's model)")}
	o, msg := _bayes_smc_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	res, ok := bay.smc(model.value, int(dim), o)
	if !ok {return _fail_in(.Failed, fn, "invalid options, or no finite prior draws")}
	out^ = new_clone(Bayes_Smc_Result{res})
	return .Ok
}

@(private)
_loo_c_ld :: proc(x, grad: []f64, data: rawptr) -> f64 {
	h := (^Bayes_Loo_Model)(data)
	return h.c.log_density(raw_data(x), i64(len(x)), raw_data(grad), i64(len(grad)), h.c.data)
}

@(private)
_loo_c_ll :: proc(x: []f64, i: int, data: rawptr) -> f64 {
	h := (^Bayes_Loo_Model)(data)
	return h.c.log_lik_i(raw_data(x), i64(len(x)), i64(i), h.c.data)
}

// A LOO model of C callbacks (copied)
@(export, link_name = "wotan_bayes_loo_model_new")
wotan_bayes_loo_model_new :: proc "c" (callbacks: ^Bayes_Loo_Callbacks, out: ^^Bayes_Loo_Model) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_bayes_loo_model_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if callbacks == nil || callbacks.log_density == nil || callbacks.log_lik_i == nil {return _fail_in(.Invalid_Argument, fn, "needs log_density and log_lik_i")}
	h := new(Bayes_Loo_Model)
	h.c = callbacks^
	h.value = {_loo_c_ld, _loo_c_ll, h}
	out^ = h
	return .Ok
}

// The LOO model of a fitted GLM: borrowed, keep the fit until the model is
// freed
@(export, link_name = "wotan_bayes_glm_loo_model")
wotan_bayes_glm_loo_model :: proc "c" (fit: ^Bayes_Bayes_Glm, out: ^^Bayes_Loo_Model) -> Status {
	context = _context()
	_clear_error()
	if out == nil || fit == nil {return _fail_in(.Invalid_Argument, "wotan_bayes_glm_loo_model", "fit or out is NULL")}
	out^ = new_clone(Bayes_Loo_Model{value = bay.bayes_glm_loo_model(&fit.value), dim = fit.value.model.dim, n_obs = fit.value.model.n})
	return .Ok
}

// Frees a LOO model (NULL is ignored)
@(export, link_name = "wotan_bayes_loo_model_free")
wotan_bayes_loo_model_free :: proc "c" (h: ^Bayes_Loo_Model) {
	if h == nil {return}
	context = _context()
	free(h)
}

// PSIS-LOO with moment matching for the observations whose Pareto k is too
// high: upars are the posterior draws on the unconstrained scale (S x dim,
// row-major), log_lik the S x n_obs pointwise log likelihoods (NULL: computed
// from the model), r_eff the relative efficiency per observation (NULL: 1).
// options NULL = defaults.
@(export, link_name = "wotan_bayes_loo_moment_match")
wotan_bayes_loo_moment_match :: proc "c" (
	model: ^Bayes_Loo_Model,
	upars: [^]f64,
	upars_len, dim, n_obs: i64,
	log_lik: [^]f64,
	log_lik_len: i64,
	r_eff: [^]f64,
	r_eff_len: i64,
	options: ^Bayes_Loo_Mm_Options,
	out: ^^Bayes_Loo_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_loo_moment_match"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	u, ok1 := _slice(upars, upars_len)
	ll, ok2 := _slice(log_lik, log_lik_len)
	re, ok3 := _slice(r_eff, r_eff_len)
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "upars, log_lik or r_eff is NULL with a positive length, or a length is negative")}
	if dim < 1 || n_obs < 1 || (model.dim != 0 && (dim != i64(model.dim) || n_obs != i64(model.n_obs))) {return _fail_in(.Invalid_Argument, fn, "dim and n_obs must be at least 1 (a GLM's dimension and rows for a GLM's model)")}
	if len(u) == 0 || i64(len(u)) % dim != 0 {return _fail_in(.Invalid_Argument, fn, "upars must hold S x dim values")}
	S := i64(len(u)) / dim
	if S < 2 || !_fits(S, n_obs) {return _fail_in(.Invalid_Argument, fn, "needs at least 2 draws (S x n_obs at most 2^28)")}
	if len(ll) != 0 && i64(len(ll)) != S * n_obs {return _fail_in(.Invalid_Argument, fn, "log_lik must hold S x n_obs values")}
	if len(re) != 0 && i64(len(re)) != n_obs {return _fail_in(.Invalid_Argument, fn, "r_eff must hold n_obs values")}
	o, msg := _bayes_loo_mm_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	res, ok := bay.loo_moment_match(model.value, u, int(dim), int(n_obs), ll if len(ll) > 0 else nil, re if len(re) > 0 else nil, o)
	if !ok {return _fail_in(.Failed, fn, "invalid options or draws")}
	out^ = new_clone(Bayes_Loo_Result{res})
	return .Ok
}

@(private)
_ps_c_ld :: proc(x, grad: []f64, data: rawptr) -> f64 {
	h := (^Bayes_Powerscale_Model)(data)
	return h.c.log_density(raw_data(x), i64(len(x)), raw_data(grad), i64(len(grad)), h.c.data)
}

@(private)
_ps_c_prior :: proc(x: []f64, data: rawptr) -> f64 {
	h := (^Bayes_Powerscale_Model)(data)
	return h.c.log_prior(raw_data(x), i64(len(x)), h.c.data)
}

@(private)
_ps_c_lik :: proc(x: []f64, data: rawptr) -> f64 {
	h := (^Bayes_Powerscale_Model)(data)
	return h.c.log_lik(raw_data(x), i64(len(x)), h.c.data)
}

@(private)
_ps_c_transform :: proc(x: []f64, out: []f64, data: rawptr) {
	h := (^Bayes_Powerscale_Model)(data)
	h.c.transform(raw_data(x), i64(len(x)), raw_data(out), i64(len(out)), h.c.data)
}

// A power-scaling model of C callbacks (copied)
@(export, link_name = "wotan_bayes_powerscale_model_new")
wotan_bayes_powerscale_model_new :: proc "c" (callbacks: ^Bayes_Powerscale_Callbacks, out: ^^Bayes_Powerscale_Model) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_bayes_powerscale_model_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if callbacks == nil || callbacks.log_density == nil {return _fail_in(.Invalid_Argument, fn, "needs log_density")}
	if callbacks.log_prior == nil && callbacks.log_lik == nil {return _fail_in(.Invalid_Argument, fn, "needs log_prior, log_lik or both")}
	if callbacks.transform != nil && (callbacks.out_dim < 1 || callbacks.out_dim > 1 << 20) {return _fail_in(.Invalid_Argument, fn, "a transform needs out_dim >= 1")}
	h := new(Bayes_Powerscale_Model)
	h.c = callbacks^
	h.value = {
		log_density = _ps_c_ld,
		log_prior   = _ps_c_prior if callbacks.log_prior != nil else nil,
		log_lik     = _ps_c_lik if callbacks.log_lik != nil else nil,
		transform   = _ps_c_transform if callbacks.transform != nil else nil,
		out_dim     = int(callbacks.out_dim) if callbacks.transform != nil else 0,
		data        = h,
	}
	out^ = h
	return .Ok
}

// The power-scaling model of a fitted GLM: borrowed, keep the fit until the
// model is freed
@(export, link_name = "wotan_bayes_glm_powerscale_model")
wotan_bayes_glm_powerscale_model :: proc "c" (fit: ^Bayes_Bayes_Glm, out: ^^Bayes_Powerscale_Model) -> Status {
	context = _context()
	_clear_error()
	if out == nil || fit == nil {return _fail_in(.Invalid_Argument, "wotan_bayes_glm_powerscale_model", "fit or out is NULL")}
	out^ = new_clone(Bayes_Powerscale_Model{value = bay.bayes_glm_powerscale_model(&fit.value), dim = fit.value.model.dim})
	return .Ok
}

// Frees a power-scaling model (NULL is ignored)
@(export, link_name = "wotan_bayes_powerscale_model_free")
wotan_bayes_powerscale_model_free :: proc "c" (h: ^Bayes_Powerscale_Model) {
	if h == nil {return}
	context = _context()
	free(h)
}

@(private)
_ps_upars :: proc(fn: string, model: ^Bayes_Powerscale_Model, upars: [^]f64, upars_len, dim: i64) -> ([]f64, Status) {
	if model == nil {return nil, _fail_in(.Invalid_Argument, fn, "model is NULL")}
	u, ok := _slice(upars, upars_len)
	if !ok {return nil, _fail_in(.Invalid_Argument, fn, "upars is NULL or its length is negative")}
	if dim < 1 || dim > 1 << 20 || (model.dim != 0 && dim != i64(model.dim)) {return nil, _fail_in(.Invalid_Argument, fn, "dim must be at least 1 (the GLM's dimension for a GLM's model)")}
	if len(u) == 0 || i64(len(u)) % dim != 0 || i64(len(u)) / dim < 2 {return nil, _fail_in(.Invalid_Argument, fn, "upars must hold S x dim values, S >= 2")}
	return u, .Ok
}

// Prior and likelihood sensitivity of the model's posterior draws upars (S x
// dim, unconstrained), moving the draws by moment matching where the Pareto
// k of the importance weights is too high. options, mm NULL = defaults.
@(export, link_name = "wotan_bayes_powerscale_sensitivity_model")
wotan_bayes_powerscale_sensitivity_model :: proc "c" (model: ^Bayes_Powerscale_Model, upars: [^]f64, upars_len, dim: i64, options: ^Bayes_Powerscale_Options, mm: ^Bayes_Powerscale_Mm_Options, out: ^^Bayes_Powerscale_Sensitivity_Result) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_powerscale_sensitivity_model"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	u, st := _ps_upars(fn, model, upars, upars_len, dim)
	if st != .Ok {return st}
	o, msg := _bayes_powerscale_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	m, mmsg := _bayes_powerscale_mm_options_in(mm)
	if mmsg != "" {return _fail_in(.Invalid_Argument, fn, mmsg)}
	res, ok := bay.powerscale_sensitivity_model(model.value, u, int(dim), o, m)
	if !ok {return _fail_in(.Failed, fn, "invalid options or draws")}
	out^ = new_clone(Bayes_Powerscale_Sensitivity_Result{res})
	return .Ok
}

// The posterior summaries over a sequence of power-scaling factors (steps
// from lower_alpha to 1/lower_alpha; 0 = the library's defaults), with moment
// matching. mm NULL = defaults.
@(export, link_name = "wotan_bayes_powerscale_sequence_model")
wotan_bayes_powerscale_sequence_model :: proc "c" (model: ^Bayes_Powerscale_Model, upars: [^]f64, upars_len, dim: i64, lower_alpha: f64, steps: i64, mm: ^Bayes_Powerscale_Mm_Options, out: ^^Bayes_Powerscale_Sequence_Result) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_powerscale_sequence_model"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	u, st := _ps_upars(fn, model, upars, upars_len, dim)
	if st != .Ok {return st}
	if steps < 0 || steps > 10000 || !(lower_alpha >= 0 && lower_alpha < 1) {return _fail_in(.Invalid_Argument, fn, "needs lower_alpha in [0, 1) and 0 <= steps <= 10000")}
	m, mmsg := _bayes_powerscale_mm_options_in(mm)
	if mmsg != "" {return _fail_in(.Invalid_Argument, fn, mmsg)}
	res, ok := bay.powerscale_sequence_model(model.value, u, int(dim), lower_alpha, int(steps), m)
	if !ok {return _fail_in(.Failed, fn, "invalid settings or draws")}
	out^ = new_clone(Bayes_Powerscale_Sequence_Result{res})
	return .Ok
}

// Moment matching of the draws power-scaled by alpha in one component (0 the
// prior, 1 the likelihood): the moved draws, their weights and Pareto k.
// options NULL = defaults.
@(export, link_name = "wotan_bayes_powerscale_moment_match")
wotan_bayes_powerscale_moment_match :: proc "c" (model: ^Bayes_Powerscale_Model, upars: [^]f64, upars_len, dim, component: i64, alpha: f64, options: ^Bayes_Powerscale_Mm_Options, out: ^^Bayes_Powerscale_Mm) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_powerscale_moment_match"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	u, st := _ps_upars(fn, model, upars, upars_len, dim)
	if st != .Ok {return st}
	if component != 0 && component != 1 {return _fail_in(.Invalid_Argument, fn, "component must be 0 (prior) or 1 (likelihood)")}
	if (component == 0 && model.value.log_prior == nil) || (component == 1 && model.value.log_lik == nil) {return _fail_in(.Invalid_Argument, fn, "the model has no callback for that component")}
	if !(alpha > 0) || math.is_inf(alpha) {return _fail_in(.Invalid_Argument, fn, "alpha must be positive and finite")}
	o, msg := _bayes_powerscale_mm_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	res, ok := bay.powerscale_moment_match(model.value, u, int(dim), int(component), alpha, o)
	if !ok {return _fail_in(.Failed, fn, "invalid settings or draws")}
	out^ = new_clone(Bayes_Powerscale_Mm{res})
	return .Ok
}

// ---------------------------------------------------------------------------
// Simulation-based calibration and k-fold cross-validation
// ---------------------------------------------------------------------------

// Simulates n observations into out_y from parameters theta
Bayes_Simulate_Fn :: #type proc "c" (theta: [^]f64, theta_len: i64, out_y: [^]f64, out_y_len: i64, data: rawptr)

// Fits the model to y and returns its posterior draws (S x dim values,
// row-major; Wotan copies them before the next call), S in out_n_draws; NULL
// on failure
Bayes_Posterior_Fn :: #type proc "c" (y: [^]f64, y_len: i64, data: rawptr, out_n_draws: ^i64) -> [^]f64

// Fits the model to the train rows and returns the pointwise log likelihoods
// of the test rows under S draws (S x n_test values, row-major; copied), S
// in out_n_draws; NULL on failure
Bayes_Kfold_Fit_Fn :: #type proc "c" (train: [^]i64, n_train: i64, test: [^]i64, n_test: i64, data: rawptr, out_n_draws: ^i64) -> [^]f64

// The model of simulation-based calibration: dim parameters, n observations
// per simulated data set, a prior draw, a simulator and a posterior
Bayes_Sbc_Callbacks :: struct {
	dim:       i64,
	n:         i64,
	prior:     Bayes_Prior_Draw_Fn,
	simulate:  Bayes_Simulate_Fn,
	posterior: Bayes_Posterior_Fn,
	data:      rawptr,
}

@(private)
_Sbc_Ctx :: struct {
	c:      ^Bayes_Sbc_Callbacks,
	failed: bool,
}

@(private)
_sbc_prior :: proc(theta: []f64, data: rawptr) {
	c := (^_Sbc_Ctx)(data).c
	c.prior(raw_data(theta), i64(len(theta)), c.data)
}

@(private)
_sbc_simulate :: proc(theta: []f64, y: []f64, data: rawptr) {
	c := (^_Sbc_Ctx)(data).c
	c.simulate(raw_data(theta), i64(len(theta)), raw_data(y), i64(len(y)), c.data)
}

@(private)
_sbc_posterior :: proc(y: []f64, data: rawptr, allocator: runtime.Allocator) -> ([]f64, bool) {
	c := (^_Sbc_Ctx)(data).c
	S: i64
	p := c.posterior(raw_data(y), i64(len(y)), c.data, &S)
	if p == nil || S < 1 || !_fits(S, c.dim) {return nil, false}
	out := make([]f64, S * c.dim, allocator)
	copy(out, p[:S * c.dim])
	return out, true
}

// Simulation-based calibration: sims times, draw theta from the prior,
// simulate y, fit the posterior and rank theta among its draws (thinned by
// thin); bins 0 = the library's default. Simulations whose posterior fails
// are counted and skipped.
@(export, link_name = "wotan_bayes_sbc")
wotan_bayes_sbc :: proc "c" (model: ^Bayes_Sbc_Callbacks, sims, thin, bins: i64, out: ^^Bayes_Sbc_Result) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_sbc"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if model == nil || model.prior == nil || model.simulate == nil || model.posterior == nil {return _fail_in(.Invalid_Argument, fn, "needs prior, simulate and posterior")}
	if model.dim < 1 || model.n < 1 || !_fits(model.dim, model.n) {return _fail_in(.Invalid_Argument, fn, "needs dim and n of at least 1")}
	if sims < 1 || sims > 1 << 20 || thin < 1 || bins < 0 || bins > 1 << 20 || !_fits(sims, model.dim) {return _fail_in(.Invalid_Argument, fn, "needs sims >= 1, thin >= 1 and bins >= 0")}
	ctx := _Sbc_Ctx{c = model}
	m := bay.Sbc_Model{dim = int(model.dim), n = int(model.n), data = &ctx, prior = _sbc_prior, simulate = _sbc_simulate, posterior = _sbc_posterior}
	res, ok := bay.sbc(m, int(sims), int(thin), int(bins))
	if !ok {return _fail_in(.Failed, fn, "invalid settings, or every simulation failed")}
	out^ = new_clone(Bayes_Sbc_Result{res})
	return .Ok
}

@(private)
_Kfold_Ctx :: struct {
	fn:   Bayes_Kfold_Fit_Fn,
	data: rawptr,
}

@(private)
_kfold_fit :: proc(train: []int, test: []int, data: rawptr, allocator: runtime.Allocator) -> ([]f64, bool) {
	c := (^_Kfold_Ctx)(data)
	S: i64
	p := c.fn(raw_data(transmute([]i64)train), i64(len(train)), raw_data(transmute([]i64)test), i64(len(test)), c.data, &S)
	if p == nil || S < 1 || !_fits(S, i64(len(test))) {return nil, false}
	out := make([]f64, S * i64(len(test)), allocator)
	copy(out, p[:S * i64(len(test))])
	return out, true
}

// K-fold cross-validation: folds gives each observation's fold (0 ..< K, K >=
// 2); fit is called once per fold with the training and test rows and
// returns the test rows' pointwise log likelihoods. The result is a LOO-style
// summary of the elpd.
@(export, link_name = "wotan_bayes_kfold")
wotan_bayes_kfold :: proc "c" (folds: [^]i64, folds_len: i64, fit: Bayes_Kfold_Fit_Fn, data: rawptr, out: ^^Bayes_Loo_Result) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_kfold"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	f, ok := _slice(folds, folds_len)
	if !ok || len(f) < 2 {return _fail_in(.Invalid_Argument, fn, "folds needs at least 2 observations")}
	if fit == nil {return _fail_in(.Invalid_Argument, fn, "fit is NULL")}
	k: i64 = 0
	for v in f {
		if v < 0 || v >= i64(len(f)) {return _fail_in(.Invalid_Argument, fn, "every fold index must be in 0 ..< the observations")}
		k = max(k, v + 1)
	}
	ctx := _Kfold_Ctx{fit, data}
	res, rok := bay.kfold(transmute([]int)f, _kfold_fit, &ctx)
	if !rok {return _fail_in(.Failed, fn, "a fold is empty or a fit failed")}
	out^ = new_clone(Bayes_Loo_Result{res})
	return .Ok
}

// ---------------------------------------------------------------------------
// The power-scaling results' arrays the generated accessors leave out
// ---------------------------------------------------------------------------

// The diagnosis of a coordinate's power-scaling sensitivity
Bayes_Ps_Diagnosis :: enum i32 {
	None                         = 0,
	Prior_Data_Conflict          = 1, // prior and likelihood both above the threshold
	Strong_Prior_Weak_Likelihood = 2, // prior above, likelihood below
}

// The diagnosis of coordinate i (None for an invalid handle or index)
@(export, link_name = "wotan_bayes_powerscale_sensitivity_result_get_diagnosis")
wotan_bayes_powerscale_sensitivity_result_get_diagnosis :: proc "c" (h: ^Bayes_Powerscale_Sensitivity_Result, i: i64) -> Bayes_Ps_Diagnosis {
	if h == nil || i < 0 || i >= i64(len(h.value.diagnosis)) {return .None}
	return Bayes_Ps_Diagnosis(h.value.diagnosis[i])
}

// Pareto k of the importance weights of component (0 prior, 1 likelihood)
// and side (0 the lower alpha, 1 the upper); NaN for invalid arguments
@(export, link_name = "wotan_bayes_powerscale_sensitivity_result_get_k_hat")
wotan_bayes_powerscale_sensitivity_result_get_k_hat :: proc "c" (h: ^Bayes_Powerscale_Sensitivity_Result, component, side: i64) -> f64 {
	if h == nil || component < 0 || component > 1 || side < 0 || side > 1 {return math.nan_f64()}
	return h.value.k_hat[component][side]
}

// Whether the draws of component and side were moved by moment matching
@(export, link_name = "wotan_bayes_powerscale_sensitivity_result_get_matched")
wotan_bayes_powerscale_sensitivity_result_get_matched :: proc "c" (h: ^Bayes_Powerscale_Sensitivity_Result, component, side: i64) -> i32 {
	if h == nil || component < 0 || component > 1 || side < 0 || side > 1 {return 0}
	return 1 if h.value.matched[component][side] else 0
}

// A statistic of a power-scaling sequence
Bayes_Ps_Stat :: enum i32 {
	Mean   = 0,
	Sd     = 1,
	Q05    = 2,
	Median = 3,
	Q95    = 4,
	Cjs    = 5, // cumulative Jensen-Shannon distance from the unscaled posterior
	K_Hat  = 6, // Pareto k of the importance weights
}

// The statistic of a power-scaling sequence for component (0 prior, 1
// likelihood), borrowed: per coordinate j and alpha a at [j * n_alphas + a]
// (the alphas from wotan_bayes_powerscale_sequence_result_get_alphas), per
// alpha for K_Hat (-INFINITY at alpha = 1); NULL with out_len 0 for a
// component the model did not give or that is constant
@(export, link_name = "wotan_bayes_powerscale_sequence_result_get_stat")
wotan_bayes_powerscale_sequence_result_get_stat :: proc "c" (h: ^Bayes_Powerscale_Sequence_Result, stat: Bayes_Ps_Stat, component: i64, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0}
	if h == nil || component < 0 || component > 1 {return nil}
	v := &h.value
	s: []f64
	switch stat {
	case .Mean:
		s = v.mean[component]
	case .Sd:
		s = v.sd[component]
	case .Q05:
		s = v.q05[component]
	case .Median:
		s = v.median[component]
	case .Q95:
		s = v.q95[component]
	case .Cjs:
		s = v.cjs[component]
	case .K_Hat:
		s = v.k_hat[component]
	case:
		return nil
	}
	if out_len != nil {out_len^ = i64(len(s))}
	return raw_data(s)
}

// Whether the draws for alpha index a of component were moved by moment
// matching
@(export, link_name = "wotan_bayes_powerscale_sequence_result_get_matched")
wotan_bayes_powerscale_sequence_result_get_matched :: proc "c" (h: ^Bayes_Powerscale_Sequence_Result, component, a: i64) -> i32 {
	if h == nil || component < 0 || component > 1 || a < 0 || a >= i64(len(h.value.matched[component])) {return 0}
	return 1 if h.value.matched[component][a] else 0
}
