package capi

// Hand-written wrappers of bayes, beside bayes.odin: the log densities of
// wotan's models as callbacks for the samplers, multivariate regression from
// DataFrame columns and its predictions, and procedures whose results or
// parameters have no generated form.

import "base:runtime"
import "core:math"
import "core:slice"
import "core:strings"
import bay "../wotan/bayes"
import st "../wotan/stats"

// ---------------------------------------------------------------------------
// The log densities of wotan's models
// ---------------------------------------------------------------------------
// Each is a wotan_bayes_log_density: pass it with the model's handle as the
// user pointer and the model's dim to wotan_bayes_sample, wotan_bayes_laplace,
// wotan_bayes_variational or wotan_bayes_bridge_sampling, or call it yourself.
// NaN for a NULL model or an x (or gradient) without dim values; grad may be
// NULL with a length of 0.

@(private = "file")
_model_density :: proc(x: [^]f64, x_len: i64, grad: [^]f64, grad_len: i64, dim: int, f: bay.Log_Density, model: rawptr) -> f64 {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if x == nil || x_len != i64(dim) || (grad_len != 0 && (grad == nil || grad_len != x_len)) {return math.nan_f64()}
	return f(x[:x_len], grad[:grad_len] if grad_len > 0 else nil, model)
}

// The log posterior density of a GLM; data: a wotan_bayes_bayes_glm_model
// (wotan_bayes_glm_model_new, or wotan_bayes_bayes_glm_get_model of a fit)
@(export, link_name = "wotan_bayes_glm_log_density")
wotan_bayes_glm_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	m := (^Bayes_Bayes_Glm_Model)(data)
	if m == nil {return math.nan_f64()}
	return _model_density(x, x_len, out_grad, out_grad_len, m.value.dim, bay.bayes_glm_log_density, &m.value)
}

// The log posterior density of a multivariate regression; data: a
// wotan_bayes_bayes_mvreg_model_result
@(export, link_name = "wotan_bayes_mvreg_log_density")
wotan_bayes_mvreg_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	m := (^Bayes_Bayes_Mvreg_Model_Result)(data)
	if m == nil {return math.nan_f64()}
	return _model_density(x, x_len, out_grad, out_grad_len, m.value.dim, bay.bayes_mvreg_log_density, &m.value)
}

// The log posterior density of an ARMA model; data: a
// wotan_bayes_bayes_arma_model_result
@(export, link_name = "wotan_bayes_arma_log_density")
wotan_bayes_arma_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	m := (^Bayes_Bayes_Arma_Model_Result)(data)
	if m == nil {return math.nan_f64()}
	return _model_density(x, x_len, out_grad, out_grad_len, m.value.dim, bay.bayes_arma_log_density, &m.value)
}

// The log posterior density of a GARCH model; data: a
// wotan_bayes_bayes_garch_model_result
@(export, link_name = "wotan_bayes_garch_log_density")
wotan_bayes_garch_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	m := (^Bayes_Bayes_Garch_Model_Result)(data)
	if m == nil {return math.nan_f64()}
	return _model_density(x, x_len, out_grad, out_grad_len, m.value.dim, bay.bayes_garch_log_density, &m.value)
}

// The log posterior density of the log standard deviations of a dynamic
// linear model (one per component: wotan_bayes_dlm_model_result_count_priors);
// data: a wotan_bayes_dlm_model_result
@(export, link_name = "wotan_bayes_dlm_log_density")
wotan_bayes_dlm_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	m := (^Bayes_Dlm_Model_Result)(data)
	if m == nil {return math.nan_f64()}
	return _model_density(x, x_len, out_grad, out_grad_len, len(m.value.components), bay.dlm_log_density, &m.value)
}

// The log posterior density of the log hyperparameters of a Gaussian
// process; data: a wotan_bayes_gp_model_result
@(export, link_name = "wotan_bayes_gp_log_density")
wotan_bayes_gp_log_density :: proc "c" (x: [^]f64, x_len: i64, out_grad: [^]f64, out_grad_len: i64, data: rawptr) -> f64 {
	context = _context()
	m := (^Bayes_Gp_Model_Result)(data)
	if m == nil {return math.nan_f64()}
	return _model_density(x, x_len, out_grad, out_grad_len, m.value.dim, bay.gp_log_density, &m.value)
}

// The names of the hyperparameters of a Gaussian process, in order: noise,
// 1.sd, 1.length, ... (terms counted from 1)
@(export, link_name = "wotan_bayes_gp_param_names")
wotan_bayes_gp_param_names :: proc "c" (m: ^Bayes_Gp_Model_Result, out: ^^String_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_gp_param_names"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if m == nil {return _fail_in(.Invalid_Argument, fn, "m is NULL")}
	names := bay.gp_param_names(&m.value) // in temp memory
	own := make([]string, len(names))
	for n, i in names {own[i] = strings.clone(n)}
	out^ = new_clone(String_List{own})
	return .Ok
}

// ---------------------------------------------------------------------------
// Multivariate regression
// ---------------------------------------------------------------------------

// A group-level term by column: the grouping column, the varying slopes as
// names of design columns, and separate (no correlations between the
// responses' effects)
Bayes_Mvreg_Df_Term :: struct {
	struct_size:  i64,
	groups:       cstring,
	no_intercept: i32,
	slopes:       [^]cstring,
	slopes_len:   i64,
	separate:     i32,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_mvreg_df_term_init")
wotan_bayes_mvreg_df_term_init :: proc "c" (out: ^Bayes_Mvreg_Df_Term) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Mvreg_Df_Term)
}

// The columns of a multivariate regression besides the responses and the
// shared predictors
Bayes_Mvreg_Df_Options :: struct {
	struct_size:      i64,
	predictors:       [^][^]cstring, // per response: the model terms of its predictors; NULL: the shared predictors for all
	predictors_lens:  [^]i64,
	predictors_count: i64, // the number of responses, or 0
	groups:           cstring, // a varying intercept per value of this column, or NULL
	terms:            [^]Bayes_Mvreg_Df_Term, // group-level terms (after the one of groups); each needs its struct_size
	terms_len:        i64,
	design:           ^Stats_Model_Matrix_Options, // levels and factors of the designs (no_intercept is not supported)
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_bayes_mvreg_df_options_init")
wotan_bayes_mvreg_df_options_init :: proc "c" (out: ^Bayes_Mvreg_Df_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Bayes_Mvreg_Df_Options)
}

// A multivariate regression of DataFrame columns: numeric responses (a null
// is a missing response), the predictors as model terms shared by the
// responses (or per response, df_options.predictors). Rows with a null in a
// predictor or grouping column are left out. The groups and terms of options
// do not apply (columns replace them). out_design (may be NULL) names the
// parameters and builds the data of new rows. Free both.
@(export, link_name = "wotan_bayes_mvreg_from_df")
wotan_bayes_mvreg_from_df :: proc "c" (
	df: ^Core_Dataframe,
	responses: [^]cstring,
	responses_len: i64,
	predictors: [^]cstring,
	predictors_len: i64,
	df_options: ^Bayes_Mvreg_Df_Options,
	options: ^Bayes_Bayes_Mvreg_Options,
	out: ^^Bayes_Bayes_Mvreg_Result,
	out_design: ^^Bayes_Mvreg_Design,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_mvreg_from_df"
	if out_design != nil {out_design^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	rs, rok := _strings(responses, responses_len)
	pr, pok := _strings(predictors, predictors_len)
	if !rok || !pok {return _fail_in(.Invalid_Argument, fn, "responses or predictors is NULL or its length is negative")}
	if len(rs) < 1 || len(rs) > 64 {return _fail_in(.Invalid_Argument, fn, "needs 1 to 64 responses")}
	c, cok := _read_options(df_options, Bayes_Mvreg_Df_Options)
	if !cok {return _fail_in(.Invalid_Argument, fn, "struct_size of df_options is not set")}
	d := bay.Mvreg_Df_Options {
		groups = string(c.groups),
	}
	if c.predictors_count != 0 {
		if c.predictors_count != i64(len(rs)) || c.predictors == nil || c.predictors_lens == nil {
			return _fail_in(.Invalid_Argument, fn, "df_options.predictors needs one array per response")
		}
		d.predictors = make([][]string, len(rs), context.temp_allocator)
		for &p, i in d.predictors {
			ok: bool
			p, ok = _strings(c.predictors[i], c.predictors_lens[i])
			if !ok {return _fail_in(.Invalid_Argument, fn, "df_options.predictors holds a NULL or a negative length")}
		}
	}
	terms, tok := _slice(c.terms, c.terms_len)
	if !tok {return _fail_in(.Invalid_Argument, fn, "df_options: terms is NULL or its length is negative")}
	dt := make([]bay.Mvreg_Df_Term, len(terms), context.temp_allocator)
	for &t, i in terms {
		m, mok := _read_options(&t, Bayes_Mvreg_Df_Term)
		if !mok {return _fail_in(.Invalid_Argument, fn, "df_options.terms[i]: struct_size is not set")}
		s, sok := _strings(m.slopes, m.slopes_len)
		if !sok || m.groups == nil {return _fail_in(.Invalid_Argument, fn, "df_options.terms[i]: groups or slopes is NULL")}
		dt[i] = {string(m.groups), m.no_intercept != 0, s, m.separate != 0}
	}
	d.terms = dt
	msg: string
	d.design, msg = _stats_model_matrix_options_in(c.design)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, _nested_msg("design", msg))}
	if d.design.no_intercept {return _fail_in(.Invalid_Argument, fn, "df_options.design.no_intercept is not supported")}
	mo, omsg := _bayes_bayes_mvreg_options_in(options)
	if omsg != "" {return _fail_in(.Invalid_Argument, fn, omsg)}
	fit, design, ok := bay.bayes_mvreg_from_df(&df.df, rs, pr, d, mo)
	if !ok {return _fail_in(.Failed, fn, "a column is missing or of the wrong type, no rows are left, or the data, terms or priors are invalid")}
	out^ = new_clone(Bayes_Bayes_Mvreg_Result{fit})
	if out_design != nil {
		out_design^ = new_clone(Bayes_Mvreg_Design{design})
	} else {
		bay.mvreg_design_destroy(&design)
	}
	return .Ok
}

@(private = "file")
_mvreg_new :: proc(
	fn: string,
	fit: ^Bayes_Bayes_Mvreg_Result,
	xs: [^]Bayes_Mvreg_X,
	xs_len: i64,
	groups: [^][^]i64,
	groups_count, m: i64,
	noise: bool,
	out: ^^Array_F64,
) -> Status {
	_clear_error()
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if fit == nil {return _fail_in(.Invalid_Argument, fn, "fit is NULL")}
	if m < 1 || m > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "m must be at least 1")}
	xc, xok := _slice(xs, xs_len)
	gc, gok := _slice(groups, groups_count)
	if !xok || !gok {return _fail_in(.Invalid_Argument, fn, "xs or groups is NULL or its length is negative")}
	x := make([]bay.Mvreg_X, len(xc), context.temp_allocator)
	for &e, i in xc {
		msg: string
		x[i], msg = _bayes_mvreg_x_in(&e)
		if msg != "" {return _fail_in(.Invalid_Argument, fn, _nested_msg("xs[i]", msg))}
		if x[i].p > 0 && i64(len(x[i].x)) != i64(x[i].p) * m {return _fail_in(.Invalid_Argument, fn, "every element of xs needs m rows")}
	}
	g := make([][]int, max(len(gc), 1), context.temp_allocator)
	// NULL arrays are written out as new groups (-1): with a model without
	// predictors they set the number of rows
	fresh := make([]int, m, context.temp_allocator)
	for &v in fresh {v = -1}
	for p, i in gc {g[i] = fresh if p == nil else transmute([]int)p[:m]}
	if len(gc) == 0 {
		g[0] = fresh
		if fit.value.model.n_user_terms == 0 {
			any_x := false
			for e in x {any_x ||= e.p > 0}
			if !any_x {return _fail_in(.Invalid_Argument, fn, "the model has neither predictors nor terms")}
			g = nil
		}
	}
	res: []f64
	ok: bool
	if noise {
		res, ok = bay.bayes_mvreg_predict(&fit.value, x, {groups = g})
	} else {
		res, ok = bay.bayes_mvreg_mean(&fit.value, x, {groups = g})
	}
	if !ok {return _fail_in(.Failed, fn, "xs or groups do not match the fit, or hold values that are not finite")}
	out^ = new_clone(Array_F64{res})
	return .Ok
}

// Draws of new responses of m new rows, S x m x r values: [(s * m + i) * r +
// k]. xs: one element shared by the responses or one per response, as in the
// fit; groups: one array of m groups per group-level term (0 .. G-1, G or
// more for a new group, -1 for a new group of its own); a NULL array, or
// groups_count 0: new groups.
@(export, link_name = "wotan_bayes_mvreg_predict")
wotan_bayes_mvreg_predict :: proc "c" (
	fit: ^Bayes_Bayes_Mvreg_Result,
	xs: [^]Bayes_Mvreg_X,
	xs_len: i64,
	groups: [^][^]i64,
	groups_count: i64,
	m: i64,
	out: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	return _mvreg_new("wotan_bayes_mvreg_predict", fit, xs, xs_len, groups, groups_count, m, true, out)
}

// Draws of the expected responses of m new rows (as wotan_bayes_mvreg_predict,
// without the residuals)
@(export, link_name = "wotan_bayes_mvreg_mean")
wotan_bayes_mvreg_mean :: proc "c" (
	fit: ^Bayes_Bayes_Mvreg_Result,
	xs: [^]Bayes_Mvreg_X,
	xs_len: i64,
	groups: [^][^]i64,
	groups_count: i64,
	m: i64,
	out: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	return _mvreg_new("wotan_bayes_mvreg_mean", fit, xs, xs_len, groups, groups_count, m, false, out)
}

// Draws for the rows of df from a fit of wotan_bayes_mvreg_from_df and its
// design: of new responses, or with mean non-zero of the expected ones, S x
// rows x r. The variables in set are held at values; groups map to the fitted
// ones by label (an unknown label is a new group). Rows with a null in a
// predictor are left out: out_rows lists the rest. Free both arrays.
@(export, link_name = "wotan_bayes_mvreg_predict_df")
wotan_bayes_mvreg_predict_df :: proc "c" (
	fit: ^Bayes_Bayes_Mvreg_Result,
	design: ^Bayes_Mvreg_Design,
	df: ^Core_Dataframe,
	set: [^]Stats_Model_Set,
	set_len: i64,
	mean: i32,
	out: ^^Array_F64,
	out_rows: ^^Array_I64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_mvreg_predict_df"
	if out == nil || out_rows == nil {return _fail_in(.Invalid_Argument, fn, "an output is NULL")}
	out^, out_rows^ = nil, nil
	if fit == nil || design == nil || df == nil {return _fail_in(.Invalid_Argument, fn, "fit, design or df is NULL")}
	if _mvreg_design_bad(&fit.value, &design.value) {return _fail_in(.Invalid_Argument, fn, "design is of another fit")}
	ms, msg := _model_sets_in(set, set_len)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	xs, new_, rows, ok := bay.mvreg_design_new(&design.value, &df.df, ms)
	if !ok {return _fail_in(.Failed, fn, "a column is missing, a level is unknown to the design, or no rows are left")}
	defer bay.mvreg_new_destroy(xs, &new_)
	any_x := false
	for e in xs {any_x ||= e.p > 0}
	if !any_x && len(new_.groups) == 0 {
		delete(rows)
		return _fail_in(.Invalid_Argument, fn, "the model has neither predictors nor terms")
	}
	res: []f64
	pok: bool
	if mean != 0 {
		res, pok = bay.bayes_mvreg_mean(&fit.value, xs, new_)
	} else {
		res, pok = bay.bayes_mvreg_predict(&fit.value, xs, new_)
	}
	if !pok {
		delete(rows)
		return _fail_in(.Failed, fn, "a predictor is not finite")
	}
	out^ = new_clone(Array_F64{res})
	out_rows^ = new_clone(Array_I64{transmute([]i64)rows})
	return .Ok
}

// The number of designs: one shared by the responses, or one per response.
@(export, link_name = "wotan_bayes_mvreg_design_count_x")
wotan_bayes_mvreg_design_count_x :: proc "c" (h: ^Bayes_Mvreg_Design) -> i64 {
	return 0 if h == nil else i64(len(h.value.x))
}

// Design i, borrowed from the design handle (do not free it): its column
// names are wotan_stats_model_matrix_result_get_names. NULL for none.
@(export, link_name = "wotan_bayes_mvreg_design_get_x")
wotan_bayes_mvreg_design_get_x :: proc "c" (h: ^Bayes_Mvreg_Design, i: i64) -> ^Stats_Model_Matrix_Result {
	return nil if h == nil || i < 0 || i >= i64(len(h.value.x)) else (^Stats_Model_Matrix_Result)(&h.value.x[i])
}

// The number of groups of group-level term term (0 for no such term).
@(export, link_name = "wotan_bayes_mvreg_design_count_group_labels")
wotan_bayes_mvreg_design_count_group_labels :: proc "c" (h: ^Bayes_Mvreg_Design, term: i64) -> i64 {
	if h == nil || term < 0 || term >= i64(len(h.value.group_labels)) {return 0}
	return i64(len(h.value.group_labels[term]))
}

// The label of group g of term term, copied into out_buf; -1 for none.
@(export, link_name = "wotan_bayes_mvreg_design_get_group_labels")
wotan_bayes_mvreg_design_get_group_labels :: proc "c" (h: ^Bayes_Mvreg_Design, term, g: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if g < 0 || g >= wotan_bayes_mvreg_design_count_group_labels(h, term) {return -1}
	return _copy_string(h.value.group_labels[term][g], out_buf, buf_len)
}

// The names of the parameters of a draw, after brms: b_y1_Intercept,
// sigma_y1, rescor__y1__y2, ...; with the design of wotan_bayes_mvreg_from_df
// (else NULL) by column: b_written_Intercept.
@(export, link_name = "wotan_bayes_mvreg_param_names")
wotan_bayes_mvreg_param_names :: proc "c" (fit: ^Bayes_Bayes_Mvreg_Result, design: ^Bayes_Mvreg_Design, out: ^^String_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_mvreg_param_names"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if fit == nil {return _fail_in(.Invalid_Argument, fn, "fit is NULL")}
	if design != nil && _mvreg_design_bad(&fit.value, &design.value) {return _fail_in(.Invalid_Argument, fn, "design is of another fit")}
	out^ = new_clone(String_List{bay.bayes_mvreg_param_names(&fit.value, design = nil if design == nil else &design.value)})
	return .Ok
}

// ---------------------------------------------------------------------------
// Draws, importance sampling and model weights
// ---------------------------------------------------------------------------

// The draws of coordinate j, one row per chain: the form wotan_bayes_rhat and
// the other diagnostics take. Free it with wotan_array_array_f64_free.
@(export, link_name = "wotan_bayes_sample_chains")
wotan_bayes_sample_chains :: proc "c" (h: ^Bayes_Sample_Result, j: i64, out: ^^Array_Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_sample_chains"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil || j < 0 || j >= i64(h.value.dim) {return _fail_in(.Invalid_Argument, fn, "h is NULL or has no coordinate j")}
	rows := bay.sample_chains(h.value, int(j), context.temp_allocator)
	r := make([][]f64, len(rows))
	for c, i in rows {r[i] = slice.clone(c)}
	out^ = new_clone(Array_Array_F64{r})
	return .Ok
}

// Pareto-smoothed importance sampling of n log importance ratios (the log
// target minus the log proposal density at each draw). r_eff: the relative
// efficiency of the draws (1 for independent ones). out_log_weights: the
// normalized log weights; out_k_hat: the Pareto shape (reliable below 0.7,
// infinity when the tail could not be fitted); out_ess: the effective sample
// size; out_tail_length: the ratios smoothed. The last three may be NULL.
@(export, link_name = "wotan_bayes_psis")
wotan_bayes_psis :: proc "c" (
	log_ratios: [^]f64,
	n: i64,
	r_eff: f64,
	out_log_weights: ^^Array_F64,
	out_k_hat: ^f64,
	out_ess: ^f64,
	out_tail_length: ^i64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_psis"
	if out_log_weights == nil {return _fail_in(.Invalid_Argument, fn, "out_log_weights is NULL")}
	out_log_weights^ = nil
	v, vok := _slice(log_ratios, n)
	if !vok {return _fail_in(.Invalid_Argument, fn, "log_ratios is NULL or its length is negative")}
	if math.is_inf(r_eff) {return _fail_in(.Invalid_Argument, fn, "r_eff must be finite")}
	r, ok := bay.psis(v, r_eff)
	if !ok {return _fail_in(.Failed, fn, "needs at least 2 ratios, none NaN or +infinity, and r_eff > 0")}
	out_log_weights^ = new_clone(Array_F64{r.log_weights})
	if out_k_hat != nil {out_k_hat^ = r.k_hat}
	if out_ess != nil {out_ess^ = r.ess}
	if out_tail_length != nil {out_tail_length^ = i64(r.tail_length)}
	return .Ok
}

// How wotan_bayes_loo_model_weights weighs models
Bayes_Model_Weight_Method :: enum i32 {
	Stacking        = 0, // the mixture that predicts best (Yao et al. 2018)
	Pseudo_Bma_Plus = 1, // from the elpds, with the Bayesian bootstrap
	Pseudo_Bma      = 2, // from the elpds alone
}
#assert(len(Bayes_Model_Weight_Method) == len(bay.Model_Weight_Method))

// The weights of n_models models from their leave-one-out results over the
// same observations. bootstrap: the draws of Pseudo_Bma_Plus (0 = 1000).
@(export, link_name = "wotan_bayes_loo_model_weights")
wotan_bayes_loo_model_weights :: proc "c" (
	models: [^]^Bayes_Loo_Result,
	n_models: i64,
	method: Bayes_Model_Weight_Method,
	bootstrap: i64,
	out: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_loo_model_weights"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	ms, mok := _slice(models, n_models)
	if !mok {return _fail_in(.Invalid_Argument, fn, "models is NULL or its length is negative")}
	if method < min(Bayes_Model_Weight_Method) || method > max(Bayes_Model_Weight_Method) {return _fail_in(.Invalid_Argument, fn, "method is out of range")}
	rs := make([]bay.Loo_Result, len(ms), context.temp_allocator)
	for m, i in ms {
		if m == nil {return _fail_in(.Invalid_Argument, fn, "a model is NULL")}
		rs[i] = m.value
	}
	res, ok := bay.loo_model_weights(rs, bay.Model_Weight_Method(method), int(bootstrap))
	if !ok {return _fail_in(.Failed, fn, "needs models of the same observations with finite pointwise elpds")}
	out^ = new_clone(Array_F64{res})
	return .Ok
}

// ---------------------------------------------------------------------------
// Statistics for wotan_bayes_ppc_stat (data is not used); NaN without values
// ---------------------------------------------------------------------------

@(private = "file")
_ppc :: proc(y: [^]f64, n: i64, f: bay.Ppc_Stat) -> f64 {
	if y == nil || n < 1 {return math.nan_f64()}
	return f(y[:n], nil)
}

// The mean
@(export, link_name = "wotan_bayes_ppc_mean")
wotan_bayes_ppc_mean :: proc "c" (y: [^]f64, y_len: i64, data: rawptr) -> f64 {context = _context(); return _ppc(y, y_len, bay.ppc_mean)}

// The standard deviation (divisor n - 1)
@(export, link_name = "wotan_bayes_ppc_sd")
wotan_bayes_ppc_sd :: proc "c" (y: [^]f64, y_len: i64, data: rawptr) -> f64 {context = _context(); return _ppc(y, y_len, bay.ppc_sd)}

// The minimum
@(export, link_name = "wotan_bayes_ppc_min")
wotan_bayes_ppc_min :: proc "c" (y: [^]f64, y_len: i64, data: rawptr) -> f64 {context = _context(); return _ppc(y, y_len, bay.ppc_min)}

// The maximum
@(export, link_name = "wotan_bayes_ppc_max")
wotan_bayes_ppc_max :: proc "c" (y: [^]f64, y_len: i64, data: rawptr) -> f64 {context = _context(); return _ppc(y, y_len, bay.ppc_max)}

// The share of zeros
@(export, link_name = "wotan_bayes_ppc_zeros")
wotan_bayes_ppc_zeros :: proc "c" (y: [^]f64, y_len: i64, data: rawptr) -> f64 {context = _context(); return _ppc(y, y_len, bay.ppc_zeros)}

// ---------------------------------------------------------------------------
// Conjugate updates and model averaging
// ---------------------------------------------------------------------------

// The Dirichlet posterior of the k probabilities of a multinomial: out_alpha
// gets the k values alpha_i + counts_i.
@(export, link_name = "wotan_bayes_multinomial_posterior")
wotan_bayes_multinomial_posterior :: proc "c" (alpha: [^]f64, counts: [^]i64, k: i64, out_alpha: [^]f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_multinomial_posterior"
	a, aok := _slice(alpha, k)
	c, cok := _slice(counts, k)
	if !aok || !cok || (k > 0 && out_alpha == nil) {return _fail_in(.Invalid_Argument, fn, "alpha, counts or out_alpha is NULL or k is negative")}
	r, ok := bay.multinomial_posterior(st.Dirichlet{a}, transmute([]int)c, context.temp_allocator)
	if !ok {return _fail_in(.Failed, fn, "needs k >= 2, alpha and counts >= 0 and every sum > 0")}
	copy(out_alpha[:k], r.alpha)
	return .Ok
}

// The log probability of the counts under a Dirichlet(alpha) prior
// (Dirichlet-multinomial, with the multinomial coefficient); NaN for invalid
// input.
@(export, link_name = "wotan_bayes_multinomial_log_evidence")
wotan_bayes_multinomial_log_evidence :: proc "c" (alpha: [^]f64, counts: [^]i64, k: i64, out: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_bayes_multinomial_log_evidence"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = math.nan_f64()
	a, aok := _slice(alpha, k)
	c, cok := _slice(counts, k)
	if !aok || !cok {return _fail_in(.Invalid_Argument, fn, "alpha or counts is NULL or k is negative")}
	out^ = bay.multinomial_log_evidence(st.Dirichlet{a}, transmute([]int)c)
	return .Ok
}

// The median probability model: bit j is set when predictor j has an
// inclusion probability above 1/2 (0 for NULL).
@(export, link_name = "wotan_bayes_bma_median_model")
wotan_bayes_bma_median_model :: proc "c" (h: ^Bayes_Bma_Result) -> u64 {
	context = _context()
	return 0 if h == nil else bay.bma_median_model(h.value)
}

// The predictors of model i: bit j is set when predictor j is in (0 for no
// such model).
@(export, link_name = "wotan_bayes_bma_result_get_models_include")
wotan_bayes_bma_result_get_models_include :: proc "c" (h: ^Bayes_Bma_Result, i: i64) -> u64 {
	return 0 if h == nil || i < 0 || i >= i64(len(h.value.models)) else h.value.models[i].include
}

// The multivariate t distribution of a posterior: degrees of freedom,
// location (d values) and scale matrix (d x d, row-major). The arrays are
// borrowed from the posterior.
Bayes_Mv_T :: struct {
	df:    f64,
	dim:   i64,
	loc:   [^]f64,
	scale: [^]f64,
}

@(private = "file")
_mv_t_out :: proc "contextless" (d: st.Mv_T, out: ^Bayes_Mv_T) -> Status {
	out^ = {d.df, i64(len(d.loc)), raw_data(d.loc), raw_data(d.scale)}
	return .Ok
}

// The posterior of the coefficients of a linear regression.
@(export, link_name = "wotan_bayes_linear_posterior_result_get_coefficients")
wotan_bayes_linear_posterior_result_get_coefficients :: proc "c" (h: ^Bayes_Linear_Posterior_Result, out: ^Bayes_Mv_T) -> Status {
	if h == nil || out == nil {return .Invalid_Argument}
	return _mv_t_out(h.value.coefficients, out)
}

// The posterior of the mean vector.
@(export, link_name = "wotan_bayes_mv_normal_posterior_result_get_mean")
wotan_bayes_mv_normal_posterior_result_get_mean :: proc "c" (h: ^Bayes_Mv_Normal_Posterior_Result, out: ^Bayes_Mv_T) -> Status {
	if h == nil || out == nil {return .Invalid_Argument}
	return _mv_t_out(h.value.mean, out)
}

// The predictive distribution of a new observation. (The covariance matrix is
// inverse Wishart with the degrees of freedom _get_params_nu and the scale
// _get_params_psi.)
@(export, link_name = "wotan_bayes_mv_normal_posterior_result_get_predictive")
wotan_bayes_mv_normal_posterior_result_get_predictive :: proc "c" (h: ^Bayes_Mv_Normal_Posterior_Result, out: ^Bayes_Mv_T) -> Status {
	if h == nil || out == nil {return .Invalid_Argument}
	return _mv_t_out(h.value.predictive, out)
}
