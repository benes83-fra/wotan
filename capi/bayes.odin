package capi

import "base:runtime"
import "core:math"
import "core:slice"
import bay "../wotan/bayes"
import st "../wotan/stats"
import w "../wotan/core"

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

// How an observation is censored
Bayes_Censoring :: enum i32 {
	None     = 0,
	Right    = 1, // the value exceeds y
	Left     = 2, // the value is at most y
	Interval = 3, // the value lies in (y, y_upper]
}
#assert(len(Bayes_Censoring) == len(bay.Censoring))

// A group-level term: the group (0 .. G-1) of every row, with a varying
// intercept (unless no_intercept) and varying slopes of the predictor
// columns in slopes (0 .. p-1)
Bayes_Glm_Group_Term :: struct {
	struct_size:  i64,
	groups:       [^]i64, // n group indices
	groups_len:   i64,
	no_intercept: i32,
	slopes:       [^]i64,
	slopes_len:   i64,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_group_term_init")
wotan_bayes_glm_group_term_init :: proc "c" (out: ^Bayes_Glm_Group_Term) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_Group_Term)
}

// A smooth term of one covariate: a penalized spline or an approximate
// Gaussian process
Bayes_Glm_Smooth :: struct {
	struct_size: i64,
	kind:        Bayes_Glm_Smooth_Kind,
	x:           [^]f64, // the covariate, n values (a DataFrame fit takes the column instead)
	x_len:       i64,
	k:           i64, // Spline: the basis dimension (0 = 10, at least 5, at most the distinct values of x); Gp: the number of basis functions (0 = 20)
	c:           f64, // Gp: the boundary factor (0 = 1.5; above 1)
	kernel:      Bayes_Gp_Kernel, // Gp: Squared_Exponential, Matern12, Matern32 or Matern52
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_smooth_init")
wotan_bayes_glm_smooth_init :: proc "c" (out: ^Bayes_Glm_Smooth) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_Smooth)
}

// The options of a GLM: the data beyond x and y, the terms, the priors and
// the sampler. A prior left at zero is the default of the family, scaled to
// the data. Arrays without a length hold one value per row.
Bayes_Glm_Options :: struct {
	struct_size:       i64,
	trials:            [^]f64, // binomial: n trials per row, or NULL (y in {0, 1})
	offset:            [^]f64, // n values added to the linear predictor, or NULL
	groups:            [^]i64, // n group indices 0 .. G-1 for a varying intercept, or NULL
	sample:            ^Bayes_Sample_Options, // the sampler's options, or NULL for its defaults
	terms:             [^]Bayes_Glm_Group_Term, // group-level terms (after the one of groups); each needs its struct_size
	terms_len:         i64,
	prior:             Bayes_Coef_Prior, // every slope
	prior_intercept:   Bayes_Coef_Prior, // the intercept; ordinal: every cutpoint
	prior_sigma:       Bayes_Scale_Prior, // Gaussian, Student t, Lognormal
	prior_aux:         Bayes_Scale_Prior, // the dispersion (negative binomial, beta) or shape (gamma, Weibull)
	prior_zi:          Bayes_Stats_Beta, // zero-inflated and hurdle families: the probability of a zero (zero = beta(1, 1))
	zi_x:              [^]f64, // zero-inflated and hurdle families: n x zi_p row-major predictors of its logit, or NULL
	zi_p:              i64,
	prior_zi_coef:     Bayes_Coef_Prior, // the slopes of zi_x (not Horseshoe)
	aux_x:             [^]f64, // n x aux_p row-major predictors of the log auxiliary parameter (sigma, dispersion or shape), or NULL
	aux_p:             i64,
	prior_aux_coef:    Bayes_Coef_Prior, // the slopes of aux_x (not Horseshoe)
	censoring:         [^]Bayes_Censoring, // n values (Gaussian, Lognormal, Weibull, Exponential), or NULL
	y_upper:           [^]f64, // with censoring: n upper bounds, read in the Interval rows, or NULL
	prior_df:          Bayes_Scale_Prior, // Student t: the degrees of freedom
	prior_tau:         Bayes_Scale_Prior, // every group-level standard deviation
	lkj:               f64, // the LKJ shape of the group-level correlations (0 = 1, uniform)
	smooths:           [^]Bayes_Glm_Smooth, // smooth terms; each needs its struct_size
	smooths_len:       i64,
	prior_smooth_sd:   Bayes_Scale_Prior, // every smooth term's standard deviation
	prior_lengthscale: Bayes_Scale_Prior, // every Gp smooth term's length scale
	categories:        i64, // ordinal and categorical: the number of categories (0 = max(y) + 1), at most 10000
}
// the first five fields are those of the first version of the struct
#assert(offset_of(Bayes_Glm_Options, terms) == 40)

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_options_init")
wotan_bayes_glm_options_init :: proc "c" (out: ^Bayes_Glm_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_Options)
}

@(private = "file")
_MAX_CATEGORIES :: 10_000

@(private = "file")
_coef_in :: proc(c: Bayes_Coef_Prior, name: string) -> (o: bay.Coef_Prior, msg: string) {
	if c.kind < min(Bayes_Coef_Prior_Kind) || c.kind > max(Bayes_Coef_Prior_Kind) {
		return {}, _nested_msg(name, "options.kind is out of range")
	}
	return {bay.Coef_Prior_Kind(c.kind), c.loc, c.scale, c.df, c.global_df, c.slab_df, c.slab_scale}, ""
}

@(private = "file")
_scale_in :: proc(c: Bayes_Scale_Prior, name: string) -> (o: bay.Scale_Prior, msg: string) {
	if c.kind < min(Bayes_Scale_Prior_Kind) || c.kind > max(Bayes_Scale_Prior_Kind) {
		return {}, _nested_msg(name, "options.kind is out of range")
	}
	return {kind = bay.Scale_Prior_Kind(c.kind), scale = c.scale, df = c.df}, ""
}

@(private = "file")
_smooth_in :: proc(p: ^Bayes_Glm_Smooth) -> (o: bay.Glm_Smooth, msg: string) {
	m, ok := _read_options(p, Bayes_Glm_Smooth)
	if !ok {return {}, "struct_size of the options is not set"}
	if m.kind < min(Bayes_Glm_Smooth_Kind) || m.kind > max(Bayes_Glm_Smooth_Kind) {return {}, "options.kind is out of range"}
	if m.kernel < min(Bayes_Gp_Kernel) || m.kernel > max(Bayes_Gp_Kernel) {return {}, "options.kernel is out of range"}
	if m.k < 0 || m.k > 10_000 {return {}, "options.k must be between 0 and 10000"}
	x, xok := _slice(m.x, m.x_len)
	if !xok {return {}, "options.x is NULL or its length is negative"}
	return {kind = bay.Glm_Smooth_Kind(m.kind), x = x, k = int(m.k), c = m.c, kernel = bay.Gp_Kernel(m.kernel)}, ""
}

// one value per row (and column) of an optional array; false when their
// number overflows
@(private = "file")
_rows_of :: proc(p: [^]$T, n, cols: i64) -> ([]T, bool) {
	if p == nil {return nil, true}
	if cols < 0 || n > max(i64) / max(cols, 1) {return nil, false}
	return p[:n * cols], true
}

// The options in wotan's form (n rows), or the reason they are refused.
// frame: the options of a DataFrame fit, whose per-row data are columns (the
// arrays are not read).
@(private = "file")
_glm_options_in :: proc(p: ^Bayes_Glm_Options, n: i64, frame := false) -> (go: bay.Bayes_Glm_Options, msg: string) {
	o, ook := _read_options(p, Bayes_Glm_Options)
	if !ook {return {}, "struct_size of the options is not set"}
	go.sample, msg = _bayes_sample_options_in(o.sample)
	if msg != "" {return}
	for q in ([4]struct {
			src:  Bayes_Coef_Prior,
			dst:  ^bay.Coef_Prior,
			name: string,
		} {
			{o.prior, &go.prior, "prior"},
			{o.prior_intercept, &go.prior_intercept, "prior_intercept"},
			{o.prior_zi_coef, &go.prior_zi_coef, "prior_zi_coef"},
			{o.prior_aux_coef, &go.prior_aux_coef, "prior_aux_coef"},
		}) {
		q.dst^, msg = _coef_in(q.src, q.name)
		if msg != "" {return}
	}
	for q in ([6]struct {
			src:  Bayes_Scale_Prior,
			dst:  ^bay.Scale_Prior,
			name: string,
		} {
			{o.prior_sigma, &go.prior_sigma, "prior_sigma"},
			{o.prior_aux, &go.prior_aux, "prior_aux"},
			{o.prior_df, &go.prior_df, "prior_df"},
			{o.prior_tau, &go.prior_tau, "prior_tau"},
			{o.prior_smooth_sd, &go.prior_smooth_sd, "prior_smooth_sd"},
			{o.prior_lengthscale, &go.prior_lengthscale, "prior_lengthscale"},
		}) {
		q.dst^, msg = _scale_in(q.src, q.name)
		if msg != "" {return}
	}
	go.prior_zi = {o.prior_zi.a, o.prior_zi.b}
	go.lkj = o.lkj
	if o.categories < 0 || o.categories > _MAX_CATEGORIES {return {}, "options.categories must be between 0 and 10000"}
	go.categories = int(o.categories)
	if frame {return go, ""}

	go.trials, _ = _rows_of(o.trials, n, 1)
	go.offset, _ = _rows_of(o.offset, n, 1)
	groups, _ := _rows_of(o.groups, n, 1)
	go.groups = transmute([]int)groups
	go.y_upper, _ = _rows_of(o.y_upper, n, 1)
	ok: bool
	go.zi_x, ok = _rows_of(o.zi_x, n, o.zi_p)
	if !ok {return {}, "options.zi_p is negative or too large"}
	go.zi_p = int(o.zi_p)
	go.aux_x, ok = _rows_of(o.aux_x, n, o.aux_p)
	if !ok {return {}, "options.aux_p is negative or too large"}
	go.aux_p = int(o.aux_p)
	if o.censoring != nil {
		go.censoring = make([]bay.Censoring, n, context.temp_allocator)
		for &c, i in go.censoring {
			v := o.censoring[i]
			if v < min(Bayes_Censoring) || v > max(Bayes_Censoring) {return {}, "options.censoring holds a value out of range"}
			c = bay.Censoring(v)
		}
	}
	terms, tok := _slice(o.terms, o.terms_len)
	if !tok {return {}, "options.terms is NULL or its length is negative"}
	gt := make([]bay.Glm_Group_Term, len(terms), context.temp_allocator)
	for &t, i in terms {
		m, mok := _read_options(&t, Bayes_Glm_Group_Term)
		if !mok {return {}, "options.terms[i]: struct_size of the options is not set"}
		g, gok := _slice(m.groups, m.groups_len)
		s, sok := _slice(m.slopes, m.slopes_len)
		if !gok || !sok {return {}, "options.terms[i]: groups or slopes is NULL or its length is negative"}
		gt[i] = {transmute([]int)g, m.no_intercept != 0, transmute([]int)s}
	}
	go.terms = gt
	smooths, mok := _slice(o.smooths, o.smooths_len)
	if !mok {return {}, "options.smooths is NULL or its length is negative"}
	gs := make([]bay.Glm_Smooth, len(smooths), context.temp_allocator)
	for &s, i in smooths {
		gs[i], msg = _smooth_in(&s)
		if msg != "" {return {}, _nested_msg("smooths[i]", msg)}
	}
	go.smooths = gs
	return go, ""
}

@(private = "file")
_Glm_Input :: struct {
	x, y:    []f64,
	p:       int,
	family:  bay.Glm_Family,
	options: bay.Bayes_Glm_Options,
}

// the data, family and options of a GLM; not Ok: the error is set
@(private = "file")
_glm_in :: proc(fn: string, x, y: [^]f64, n, p: i64, family: Bayes_Glm_Family, options: ^Bayes_Glm_Options) -> (g: _Glm_Input, s: Status) {
	if n < 1 || p < 0 || n > max(i64) / max(p, 1) {return {}, _fail_in(.Invalid_Argument, fn, "needs n >= 1 and p >= 0")}
	xok, yok: bool
	g.x, xok = _slice(x, n * p)
	g.y, yok = _slice(y, n)
	if !xok || !yok {return {}, _fail_in(.Invalid_Argument, fn, "x or y is NULL")}
	if family < min(Bayes_Glm_Family) || family > max(Bayes_Glm_Family) {
		return {}, _fail_in(.Invalid_Argument, fn, "family is not a valid wotan_bayes_glm_family")
	}
	g.p = int(p)
	g.family = bay.Glm_Family(family)
	msg: string
	g.options, msg = _glm_options_in(options, n)
	if msg != "" {return {}, _fail_in(.Invalid_Argument, fn, msg)}
	if g.family == .Ordinal || g.family == .Categorical {
		// max(y) + 1 categories: a wild value would ask for as many parameters
		for v in g.y {if !(v >= 0 && v < _MAX_CATEGORIES) {return {}, _fail_in(.Invalid_Argument, fn, "the categories in y must be 0 .. K-1, at most 10000 of them")}}
	}
	return g, .Ok
}

// A Bayesian GLM sampled by NUTS (options.sample; or another sampler). x:
// n x p predictors, row-major, without an intercept column; y: n values.
// options NULL = defaults, with weakly informative priors scaled to the
// data. Free the fit with wotan_bayes_bayes_glm_free.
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
	fn :: "wotan_bayes_glm"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	g, s := _glm_in(fn, x, y, n, p, family, options)
	if s != .Ok {return s}
	fit, ok := bay.bayes_glm(g.x, g.y, g.p, g.family, g.options)
	if !ok {return _fail_in(.Failed, fn, "invalid data, terms or priors for the family, or no chain found a finite starting point")}
	out^ = new_clone(Bayes_Bayes_Glm{fit})
	return .Ok
}

// The model of wotan_bayes_glm without sampling it: its log density
// (wotan_bayes_glm_log_density) for wotan_bayes_laplace, wotan_bayes_sample
// or wotan_bayes_bridge_sampling, and its layout. Free it with
// wotan_bayes_bayes_glm_model_free.
@(export, link_name = "wotan_bayes_glm_model_new")
wotan_bayes_glm_model_new :: proc "c" (
	x: [^]f64,
	y: [^]f64,
	n: i64,
	p: i64,
	family: Bayes_Glm_Family,
	options: ^Bayes_Glm_Options,
	out: ^^Bayes_Bayes_Glm_Model,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_model_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	g, s := _glm_in(fn, x, y, n, p, family, options)
	if s != .Ok {return s}
	m, ok := bay.bayes_glm_model(g.x, g.y, g.p, g.family, g.options)
	if !ok {return _fail_in(.Failed, fn, "invalid data, terms or priors for the family")}
	out^ = new_clone(Bayes_Bayes_Glm_Model{m})
	return .Ok
}

// Draws of the parameters from their priors alone, as a fit with one chain:
// wotan_bayes_bayes_glm_replicate and _predict of it give the prior
// predictive distribution. y scales the default priors. Fails for improper
// priors.
@(export, link_name = "wotan_bayes_glm_prior")
wotan_bayes_glm_prior :: proc "c" (
	x: [^]f64,
	y: [^]f64,
	n: i64,
	p: i64,
	family: Bayes_Glm_Family,
	options: ^Bayes_Glm_Options,
	draws: i64,
	out: ^^Bayes_Bayes_Glm,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_prior"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	g, s := _glm_in(fn, x, y, n, p, family, options)
	if s != .Ok {return s}
	if draws < 2 || draws > 10_000_000 {return _fail_in(.Invalid_Argument, fn, "draws must be between 2 and 10000000")}
	fit, ok := bay.bayes_glm_prior(g.x, g.y, g.p, g.family, g.options, int(draws))
	if !ok {return _fail_in(.Failed, fn, "invalid data, terms or priors for the family, or an improper prior")}
	out^ = new_clone(Bayes_Bayes_Glm{fit})
	return .Ok
}

// Loads a fit of wotan_bayes_bayes_glm_save, for the data and options it was
// fitted with. Fails (the reason also on stderr) for a file that is missing,
// damaged or of another model.
@(export, link_name = "wotan_bayes_glm_load")
wotan_bayes_glm_load :: proc "c" (
	path: cstring,
	x: [^]f64,
	y: [^]f64,
	n: i64,
	p: i64,
	family: Bayes_Glm_Family,
	options: ^Bayes_Glm_Options,
	out: ^^Bayes_Bayes_Glm,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if path == nil {return _fail_in(.Invalid_Argument, fn, "path is NULL")}
	g, s := _glm_in(fn, x, y, n, p, family, options)
	if s != .Ok {return s}
	fit, ok := bay.bayes_glm_load(string(path), g.x, g.y, g.p, g.family, g.options)
	if !ok {return _fail_in(.Failed, fn, "the file cannot be read, is not a fit, or is the fit of another model")}
	out^ = new_clone(Bayes_Bayes_Glm{fit})
	return .Ok
}

// New rows for wotan_bayes_bayes_glm_predict: m rows of the data besides the
// predictors x_new. NULL arrays take their defaults; the arrays have m rows.
Bayes_Glm_New_Rows :: struct {
	struct_size: i64,
	groups:      [^][^]i64, // one array per group-level term: a group of the fit (0 .. G-1), a new group (G or more; rows with the same index share it) or -1 (a new group of its own); a NULL array: new groups
	terms:       i64, // the number of those arrays
	trials:      [^]f64, // binomial (NULL = 1)
	offset:      [^]f64, // (NULL = 0)
	zi_x:        [^]f64, // m x zi_p, row-major (needed when the fit has zi_x)
	zi_p:        i64,
	smooth_x:    [^]f64, // m x smooths, row-major: the covariate of every smooth term (needed with smooth terms)
	smooths:     i64,
	aux_x:       [^]f64, // m x aux_p, row-major (needed when the fit has aux_x)
	aux_p:       i64,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_new_rows_init")
wotan_bayes_glm_new_rows_init :: proc "c" (out: ^Bayes_Glm_New_Rows) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_New_Rows)
}

// The new data of m rows as the handle wotan_bayes_bayes_glm_predict takes
// (copied). Free it with wotan_bayes_glm_new_data_free.
@(export, link_name = "wotan_bayes_glm_new_data_new")
wotan_bayes_glm_new_data_new :: proc "c" (m: i64, rows: ^Bayes_Glm_New_Rows, out: ^^Bayes_Glm_New_Data) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_new_data_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	r, rok := _read_options(rows, Bayes_Glm_New_Rows)
	if !rok {return _fail_in(.Invalid_Argument, fn, "struct_size of rows is not set")}
	if m < 1 {return _fail_in(.Invalid_Argument, fn, "m must be at least 1")}
	gs, gok := _slice(r.groups, r.terms)
	if !gok {return _fail_in(.Invalid_Argument, fn, "rows.groups is NULL or rows.terms is negative")}
	zi, ok1 := _rows_of(r.zi_x, m, r.zi_p)
	sm, ok2 := _rows_of(r.smooth_x, m, r.smooths)
	ax, ok3 := _rows_of(r.aux_x, m, r.aux_p)
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "rows.zi_p, rows.smooths or rows.aux_p is negative or too large")}
	trials, _ := _rows_of(r.trials, m, 1)
	offset, _ := _rows_of(r.offset, m, 1)
	d := bay.Glm_New_Data {
		trials   = slice.clone(trials),
		offset   = slice.clone(offset),
		zi_x     = slice.clone(zi),
		smooth_x = slice.clone(sm),
		aux_x    = slice.clone(ax),
	}
	copy_groups :: proc(p: [^]i64, m: i64) -> []int {
		if p == nil {return nil}
		return slice.clone(transmute([]int)p[:m])
	}
	if len(gs) > 0 {d.groups = copy_groups(gs[0], m)}
	if len(gs) > 1 {
		d.more_groups = make([][]int, len(gs) - 1)
		for &g, i in d.more_groups {g = copy_groups(gs[i + 1], m)}
	}
	out^ = new_clone(Bayes_Glm_New_Data{d})
	return .Ok
}

// ---------------------------------------------------------------------------
// GLMs from DataFrame columns
// ---------------------------------------------------------------------------

// A group-level term by column: the grouping column, and the varying slopes
// as names of design columns ("Days", "wc[T.yes]")
Bayes_Glm_Df_Term :: struct {
	struct_size:  i64,
	groups:       cstring,
	no_intercept: i32,
	slopes:       [^]cstring,
	slopes_len:   i64,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_df_term_init")
wotan_bayes_glm_df_term_init :: proc "c" (out: ^Bayes_Glm_Df_Term) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_Df_Term)
}

// The columns of a GLM besides the response and the predictors (NULL: none)
Bayes_Glm_Df_Options :: struct {
	struct_size:         i64,
	groups:              cstring, // a varying intercept per value of this column
	terms:               [^]Bayes_Glm_Df_Term, // group-level terms (after the one of groups); each needs its struct_size
	terms_len:           i64,
	trials:              cstring, // binomial trials
	offset:              cstring, // added to the linear predictor
	zi:                  [^]cstring, // model terms of the predictors of the zero probability (zero-inflated and hurdle families)
	zi_len:              i64,
	aux:                 [^]cstring, // model terms of the predictors of the log auxiliary parameter
	aux_len:             i64,
	smooths:             [^]Bayes_Glm_Smooth, // smooth terms of the columns in smooth_columns (their x is ignored); each needs its struct_size
	smooth_columns:      [^]cstring, // smooths_len names
	smooths_len:         i64,
	censoring:           cstring, // text none / right / left / interval, or integers 0 .. 3
	y_upper:             cstring, // the upper bounds of the interval-censored rows
	response_levels:     [^]cstring, // a text response's labels in order (default: sorted)
	response_levels_len: i64,
	design:              ^Stats_Model_Matrix_Options, // levels and factors of the design (no_intercept is not supported)
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_glm_df_options_init")
wotan_bayes_glm_df_options_init :: proc "c" (out: ^Bayes_Glm_Df_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Glm_Df_Options)
}

// A Bayesian GLM of DataFrame columns. predictors are model terms ("age", a
// text column as treatment contrasts, "a:b", "a*b"); the response is numeric
// or text (binomial: two labels, the second is 1; ordinal and categorical:
// the labels are the categories). Rows with a null in a column used are left
// out. The priors, sampler and lkj of options apply; its per-row data and
// terms do not (columns replace them). out_design (may be NULL) describes
// the columns: it names the parameters and builds the data of new rows. Free
// both.
@(export, link_name = "wotan_bayes_glm_from_df")
wotan_bayes_glm_from_df :: proc "c" (
	df: ^Core_Dataframe,
	response: cstring,
	predictors: [^]cstring,
	predictors_len: i64,
	family: Bayes_Glm_Family,
	df_options: ^Bayes_Glm_Df_Options,
	options: ^Bayes_Glm_Options,
	out: ^^Bayes_Bayes_Glm,
	out_design: ^^Bayes_Glm_Design,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_from_df"
	if out_design != nil {out_design^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if df == nil || response == nil {return _fail_in(.Invalid_Argument, fn, "df or response is NULL")}
	pr, pok := _strings(predictors, predictors_len)
	if !pok {return _fail_in(.Invalid_Argument, fn, "predictors is NULL or its length is negative")}
	if family < min(Bayes_Glm_Family) || family > max(Bayes_Glm_Family) {
		return _fail_in(.Invalid_Argument, fn, "family is not a valid wotan_bayes_glm_family")
	}
	c, cok := _read_options(df_options, Bayes_Glm_Df_Options)
	if !cok {return _fail_in(.Invalid_Argument, fn, "struct_size of df_options is not set")}
	d := bay.Glm_Df_Options {
		groups    = string(c.groups),
		trials    = string(c.trials),
		offset    = string(c.offset),
		censoring = string(c.censoring),
		y_upper   = string(c.y_upper),
	}
	ok1, ok2, ok3: bool
	d.zi, ok1 = _strings(c.zi, c.zi_len)
	d.aux, ok2 = _strings(c.aux, c.aux_len)
	d.response_levels, ok3 = _strings(c.response_levels, c.response_levels_len)
	if c.response_levels_len == 0 {d.response_levels = nil}
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "df_options: zi, aux or response_levels is NULL or its length is negative")}
	terms, tok := _slice(c.terms, c.terms_len)
	if !tok {return _fail_in(.Invalid_Argument, fn, "df_options: terms is NULL or its length is negative")}
	dt := make([]bay.Glm_Df_Term, len(terms), context.temp_allocator)
	for &t, i in terms {
		m, mok := _read_options(&t, Bayes_Glm_Df_Term)
		if !mok {return _fail_in(.Invalid_Argument, fn, "df_options.terms[i]: struct_size is not set")}
		s, sok := _strings(m.slopes, m.slopes_len)
		if !sok || m.groups == nil {return _fail_in(.Invalid_Argument, fn, "df_options.terms[i]: groups or slopes is NULL")}
		dt[i] = {string(m.groups), m.no_intercept != 0, s}
	}
	d.terms = dt
	smooths, sok := _slice(c.smooths, c.smooths_len)
	cols, colok := _strings(c.smooth_columns, c.smooths_len)
	if !sok || !colok {return _fail_in(.Invalid_Argument, fn, "df_options: smooths or smooth_columns is NULL or their length is negative")}
	ds := make([]bay.Glm_Df_Smooth, len(smooths), context.temp_allocator)
	for &s, i in smooths {
		sm := s
		if s.struct_size >= size_of(Bayes_Glm_Smooth) {sm.x, sm.x_len = nil, 0}
		g, smsg := _smooth_in(&sm)
		if smsg != "" {return _fail_in(.Invalid_Argument, fn, _nested_msg("smooths[i]", smsg))}
		ds[i] = {cols[i], g}
	}
	d.smooths = ds
	msg: string
	d.design, msg = _stats_model_matrix_options_in(c.design)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, _nested_msg("design", msg))}
	if d.design.no_intercept {return _fail_in(.Invalid_Argument, fn, "df_options.design.no_intercept is not supported")}
	go, gmsg := _glm_options_in(options, 0, frame = true)
	if gmsg != "" {return _fail_in(.Invalid_Argument, fn, gmsg)}
	if family == .Ordinal || family == .Categorical {
		if !_categories_ok(df, string(response)) {return _fail_in(.Invalid_Argument, fn, "the response's categories must be 0 .. K-1, at most 10000 of them")}
	}
	fit, design, ok := bay.bayes_glm_from_df(&df.df, string(response), pr, bay.Glm_Family(family), d, go)
	if !ok {return _fail_in(.Failed, fn, "a column is missing or of the wrong type, no rows are left, or the data, terms or priors are invalid for the family")}
	out^ = new_clone(Bayes_Bayes_Glm{fit})
	if out_design != nil {
		out_design^ = new_clone(Bayes_Glm_Design{design})
	} else {
		bay.glm_design_destroy(&design)
	}
	return .Ok
}

// a numeric response of categories holds no wild value (a missing column or
// a text one is left to the fit)
@(private = "file")
_categories_ok :: proc(h: ^Core_Dataframe, name: string) -> bool {
	idx, found := h.df.name_to_index[name]
	if !found {return true}
	c := &h.df.columns[idx]
	if c.type == .String {return true}
	for i in 0 ..< h.df.rows {
		v, null := w.column_at_numeric(c, i)
		if !null && !(v >= 0 && v < _MAX_CATEGORIES) {return false}
	}
	return true
}

// The predictors x (rows x p, row-major) and the new data of the rows of df,
// for a fit of wotan_bayes_glm_from_df, with the variables in set held at
// values: for wotan_bayes_bayes_glm_predict, and with fitted_rows (df is then
// the fit's own DataFrame) the counterfactual designs of
// wotan_bayes_bayes_glm_avg_comparison_at. Groups map to the fitted ones by
// label; an unknown label is a new group. Rows with a null in a column used
// are left out: out_rows lists the rest. Free the three handles.
@(export, link_name = "wotan_bayes_glm_design_new")
wotan_bayes_glm_design_new :: proc "c" (
	design: ^Bayes_Glm_Design,
	df: ^Core_Dataframe,
	set: [^]Stats_Model_Set,
	set_len: i64,
	fitted_rows: i32,
	out_x: ^^Array_F64,
	out_new: ^^Bayes_Glm_New_Data,
	out_rows: ^^Array_I64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_design_new"
	if out_x == nil || out_new == nil || out_rows == nil {return _fail_in(.Invalid_Argument, fn, "an output is NULL")}
	out_x^, out_new^, out_rows^ = nil, nil, nil
	if design == nil || df == nil {return _fail_in(.Invalid_Argument, fn, "design or df is NULL")}
	ms, msg := _model_sets_in(set, set_len)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	x, new_, rows, ok := bay.glm_design_new(&design.value, &df.df, ms, fitted_rows != 0)
	if !ok {return _fail_in(.Failed, fn, "a column or a fitted row is missing, or a level is unknown to the design")}
	out_x^ = new_clone(Array_F64{x})
	out_new^ = new_clone(Bayes_Glm_New_Data{new_})
	out_rows^ = new_clone(Array_I64{transmute([]i64)rows})
	return .Ok
}

@(private)
_model_sets_in :: proc(set: [^]Stats_Model_Set, n: i64) -> (out: []st.Model_Set, msg: string) {
	s, ok := _slice(set, n)
	if !ok {return nil, "set is NULL or its length is negative"}
	out = make([]st.Model_Set, len(s), context.temp_allocator)
	for &e, i in s {
		out[i], msg = _stats_model_set_in(&e)
		if msg != "" {return nil, _nested_msg("set[i]", msg)}
	}
	return out, ""
}

// The design of the predictors, borrowed from the design handle (do not free
// it): its column names are wotan_stats_model_matrix_result_get_names.
@(export, link_name = "wotan_bayes_glm_design_get_x")
wotan_bayes_glm_design_get_x :: proc "c" (h: ^Bayes_Glm_Design) -> ^Stats_Model_Matrix_Result {
	return nil if h == nil else (^Stats_Model_Matrix_Result)(&h.value.x)
}

// The design of the zero probability's predictors (borrowed), NULL without.
@(export, link_name = "wotan_bayes_glm_design_get_zi")
wotan_bayes_glm_design_get_zi :: proc "c" (h: ^Bayes_Glm_Design) -> ^Stats_Model_Matrix_Result {
	return nil if h == nil || !h.value.has_zi else (^Stats_Model_Matrix_Result)(&h.value.zi)
}

// The design of the auxiliary parameter's predictors (borrowed), NULL without.
@(export, link_name = "wotan_bayes_glm_design_get_aux")
wotan_bayes_glm_design_get_aux :: proc "c" (h: ^Bayes_Glm_Design) -> ^Stats_Model_Matrix_Result {
	return nil if h == nil || !h.value.has_aux else (^Stats_Model_Matrix_Result)(&h.value.aux)
}

// The number of groups of group-level term term (0 for no such term).
@(export, link_name = "wotan_bayes_glm_design_count_group_labels")
wotan_bayes_glm_design_count_group_labels :: proc "c" (h: ^Bayes_Glm_Design, term: i64) -> i64 {
	if h == nil || term < 0 || term >= i64(len(h.value.group_labels)) {return 0}
	return i64(len(h.value.group_labels[term]))
}

// The label of group g of term term, copied into out_buf; -1 for none.
@(export, link_name = "wotan_bayes_glm_design_get_group_labels")
wotan_bayes_glm_design_get_group_labels :: proc "c" (h: ^Bayes_Glm_Design, term, g: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if g < 0 || g >= wotan_bayes_glm_design_count_group_labels(h, term) {return -1}
	return _copy_string(h.value.group_labels[term][g], out_buf, buf_len)
}

// The names of the parameters of a draw (wotan_bayes_bayes_glm_get_draws),
// after brms: Intercept, b[1], sigma, sd_1[1], ...; with the design of
// wotan_bayes_glm_from_df (else NULL) by column: b_age, sd_Subject[Days].
@(export, link_name = "wotan_bayes_glm_param_names")
wotan_bayes_glm_param_names :: proc "c" (fit: ^Bayes_Bayes_Glm, design: ^Bayes_Glm_Design, out: ^^String_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_glm_param_names"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if fit == nil {return _fail_in(.Invalid_Argument, fn, "fit is NULL")}
	if design != nil && _glm_design_bad(&fit.value, &design.value) {return _fail_in(.Invalid_Argument, fn, "design is of another fit")}
	out^ = new_clone(String_List{bay.bayes_glm_param_names(&fit.value, design = nil if design == nil else &design.value)})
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
