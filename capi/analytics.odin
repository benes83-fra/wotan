package capi

// Hand-written parts of analytics: rolling and exponentially weighted
// windows over DataFrame columns, PCAs per row (rolling_pca, ewm_pca), VAR
// impulse responses and the quantiles of the GARCH error distributions.

import "base:runtime"
import "core:math"
import ana "../wotan/analytics"
import w "../wotan/core"
import la "../wotan/linalg"

// A rolling window over a column of a DataFrame: the window for row i is rows
// [i - window + 1, i], or with centered (nonzero) rows
// [i - window/2, i + (window - 1)/2]. A row's result is null (NaN in the
// arrays) when its window holds fewer than max(min_periods, 1) non-null
// values. The EWM functions ignore window and centered.
Analytics_Rolling_Window :: struct {
	df:          ^Core_Dataframe,
	column:      cstring,
	window:      i64,
	min_periods: i64,
	centered:    i32,
}

// the library window of a C one, or why it is not valid
@(private = "file")
_window_in :: proc(r: ^Analytics_Rolling_Window) -> (out: ana.RollingWindow, msg: string) {
	if r == nil {return {}, "the window is NULL"}
	if r.df == nil {return {}, "the window's df is NULL"}
	i, ok := r.df.df.name_to_index[string(r.column)]
	if !ok {return {}, "the window's column names no column of df"}
	if r.df.df.columns[i].type == .Invalid {return {}, "the window's column has no type"}
	if r.window < 0 {return {}, "the window's window must be >= 0"}
	return ana.RollingWindow {
			df = &r.df.df,
			column = string(r.column),
			window = int(r.window),
			min_periods = int(r.min_periods),
			centered = r.centered != 0,
		},
		""
}

// why an aggregation cannot run over the window (empty: it can)
@(private = "file")
_agg_bad :: proc(r: ana.RollingWindow, a: w.Aggregator) -> string {
	src := w.column(r.df, r.column).type
	if src != .Int && src != .Float {return ""} // the other types give nulls for kinds they lack
	#partial switch a.kind {
	case .Corr, .Cov, .EWM_Cov, .EWM_Corr:
		i, ok := r.df.name_to_index[a.other]
		if !ok {return "the aggregator's other names no column of df"}
		ot := r.df.columns[i].type
		if (a.kind == .Cov || a.kind == .EWM_Cov) && ot != .Int && ot != .Float {return "Cov and EWM_Cov need other to name an Int or Float column"}
	}
	#partial switch a.kind {
	case .EWM_Mean, .EWM_Var, .EWM_Std, .EWM_Cov, .EWM_Corr:
		if !(a.alpha > 0 && a.alpha <= 1) {return "the EWM kinds need 0 < alpha <= 1"}
	}
	return ""
}

// The aggregation agg over the rolling window: a DataFrame with one column
// named agg.name, one row per row of the window's df. Sum, Min, Max and Count
// of an Int column stay Int; Mean, Median and Quantile give Float; Var, Cov
// and Corr use the sample estimator. Through this function the EWM kinds use
// adjust = false (wotan_analytics_ewm_*_column take adjust). Kinds a column
// type has no meaning for (Mean of a String column) give nulls.
@(export, link_name = "wotan_analytics_rolling_apply")
wotan_analytics_rolling_apply :: proc "c" (window: ^Analytics_Rolling_Window, agg: ^Core_Aggregator, out_result: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_analytics_rolling_apply"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if agg == nil {return _fail_in(.Invalid_Argument, fn, "agg is NULL")}
	return _rolling_frame(fn, window, ([^]Core_Aggregator)(agg), 1, out_result)
}

// Several aggregations over one rolling window: a DataFrame with one column
// per aggregator (named by its name; the names must differ).
@(export, link_name = "wotan_analytics_rolling_apply_many")
wotan_analytics_rolling_apply_many :: proc "c" (window: ^Analytics_Rolling_Window, aggs: [^]Core_Aggregator, aggs_len: i64, out_result: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_analytics_rolling_apply_many"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if _, ok := _slice(aggs, aggs_len); !ok {return _fail_in(.Invalid_Argument, fn, "aggs is NULL or its length is negative")}
	return _rolling_frame(fn, window, aggs, aggs_len, out_result)
}

@(private = "file")
_rolling_frame :: proc(fn: string, window: ^Analytics_Rolling_Window, aggs: [^]Core_Aggregator, n: i64, out: ^^Core_Dataframe) -> Status {
	r, msg := _window_in(window)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	list := make([]w.Aggregator, n, context.temp_allocator)
	for i in 0 ..< n {
		a, amsg := _aggregator_in(&aggs[i])
		if amsg != "" {return _fail_in(.Invalid_Argument, fn, amsg)}
		if bad := _agg_bad(r, a); bad != "" {return _fail_in(.Invalid_Argument, fn, bad)}
		for b in list[:i] {if b.name == a.name {return _fail_in(.Invalid_Argument, fn, "the aggregators' names must differ")}}
		list[i] = a
	}
	df := w.dataframe_new()
	for a in list {
		col := ana.rolling_apply(r, a)
		w.column_own_name(&col, a.name) // the caller's string may not outlive the call
		w.add_column(&df, col)
	}
	df.rows = df.columns[0].len if len(df.columns) > 0 else 0
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// The rows [out_start, out_end) of the window labelled at row i (0 <= i < rows)
@(export, link_name = "wotan_analytics_rolling_bounds")
wotan_analytics_rolling_bounds :: proc "c" (window: ^Analytics_Rolling_Window, i: i64, out_start: ^i64, out_end: ^i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_analytics_rolling_bounds"
	if out_start == nil || out_end == nil {return _fail_in(.Invalid_Argument, fn, "out_start or out_end is NULL")}
	r, msg := _window_in(window)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if i < 0 || i >= i64(r.df.rows) {return _fail_in(.Invalid_Argument, fn, "i must be a row of df")}
	s, e := ana.rolling_bounds(r, int(i))
	out_start^, out_end^ = i64(s), i64(e)
	return .Ok
}

// The kind of an exponentially weighted column statistic
@(private = "file")
_Ewm :: enum {
	Mean,
	Var,
	Std,
	Cov,
	Corr,
}

@(private = "file")
_ewm :: proc(fn: string, kind: _Ewm, window: ^Analytics_Rolling_Window, other: cstring, alpha: f64, adjust, bias, ignore_na: i32, out: ^^Array_F64) -> Status {
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out^ = nil
	r, msg := _window_in(window)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if !(alpha > 0 && alpha <= 1) {return _fail_in(.Invalid_Argument, fn, "alpha must be in (0, 1]")}
	oc: ^w.Column
	if kind == .Cov || kind == .Corr {
		i, ok := r.df.name_to_index[string(other)]
		if !ok {return _fail_in(.Invalid_Argument, fn, "other names no column of df")}
		oc = &r.df.columns[i]
	}
	col: w.Column
	switch kind {
	case .Mean:
		col = ana.ewm_mean_column(r, alpha, adjust != 0, ignore_na != 0)
	case .Var:
		col = ana.ewm_var_column(r, alpha, adjust != 0, bias != 0, ignore_na != 0)
	case .Std:
		col = ana.ewm_std_column(r, alpha, adjust != 0, bias != 0, ignore_na != 0)
	case .Cov:
		col = ana.ewm_cov_column(r, oc, alpha, adjust != 0, bias != 0, ignore_na != 0)
	case .Corr:
		col = ana.ewm_corr_column(r, oc, alpha, adjust != 0, ignore_na != 0)
	}
	out^ = new_clone(Array_F64{_column_f64(&col)})
	return .Ok
}

// The exponentially weighted mean of the window's column (pandas
// ewm(alpha, adjust, ignore_na).mean()), one value per row, NaN where the
// row has fewer than max(min_periods, 1) values so far. Int and Bool columns
// are read as numbers, other types as nulls.
@(export, link_name = "wotan_analytics_ewm_mean_column")
wotan_analytics_ewm_mean_column :: proc "c" (window: ^Analytics_Rolling_Window, alpha: f64, adjust: i32, ignore_na: i32, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _ewm("wotan_analytics_ewm_mean_column", .Mean, window, nil, alpha, adjust, 0, ignore_na, out_result)
}

// The exponentially weighted variance (pandas ewm(...).var(bias)); bias
// nonzero: without the bias correction
@(export, link_name = "wotan_analytics_ewm_var_column")
wotan_analytics_ewm_var_column :: proc "c" (window: ^Analytics_Rolling_Window, alpha: f64, adjust: i32, bias: i32, ignore_na: i32, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _ewm("wotan_analytics_ewm_var_column", .Var, window, nil, alpha, adjust, bias, ignore_na, out_result)
}

// The exponentially weighted standard deviation (the square root of
// wotan_analytics_ewm_var_column)
@(export, link_name = "wotan_analytics_ewm_std_column")
wotan_analytics_ewm_std_column :: proc "c" (window: ^Analytics_Rolling_Window, alpha: f64, adjust: i32, bias: i32, ignore_na: i32, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _ewm("wotan_analytics_ewm_std_column", .Std, window, nil, alpha, adjust, bias, ignore_na, out_result)
}

// The exponentially weighted covariance of the window's column with the
// column named other of the same DataFrame (pandas ewm(...).cov(other, bias))
@(export, link_name = "wotan_analytics_ewm_cov_column")
wotan_analytics_ewm_cov_column :: proc "c" (window: ^Analytics_Rolling_Window, other: cstring, alpha: f64, adjust: i32, bias: i32, ignore_na: i32, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _ewm("wotan_analytics_ewm_cov_column", .Cov, window, other, alpha, adjust, bias, ignore_na, out_result)
}

// The exponentially weighted correlation of the window's column with the
// column named other (pandas ewm(...).corr(other))
@(export, link_name = "wotan_analytics_ewm_corr_column")
wotan_analytics_ewm_corr_column :: proc "c" (window: ^Analytics_Rolling_Window, other: cstring, alpha: f64, adjust: i32, ignore_na: i32, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _ewm("wotan_analytics_ewm_corr_column", .Corr, window, other, alpha, adjust, 0, ignore_na, out_result)
}

// ---------------------------------------------------------------------------
// PCAs per row
// ---------------------------------------------------------------------------

// One PCA per row of a DataFrame (wotan_analytics_rolling_pca,
// wotan_analytics_ewm_pca); a row whose window has too few points has an empty
// PCA (no eigenvalues). Free it with wotan_analytics_pca_list_free.
Analytics_Pca_List :: struct {
	items: []Analytics_PCAResult,
}

@(private = "file")
_pca_list :: proc(res: []ana.PCAResult) -> ^Analytics_Pca_List {
	l := new(Analytics_Pca_List)
	l.items = make([]Analytics_PCAResult, len(res))
	for r, i in res {l.items[i].value = r}
	delete(res)
	return l
}

// The PCA of the rolling sample covariance of cols (Int or Float columns of
// df) at each row: one PCA per row, the window as in
// wotan_analytics_rolling_cov_matrix.
@(export, link_name = "wotan_analytics_rolling_pca")
wotan_analytics_rolling_pca :: proc "c" (df: ^Core_Dataframe, cols: [^]cstring, cols_len: i64, window: i64, min_periods: i64, out_result: ^^Analytics_Pca_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_analytics_rolling_pca"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	c, ok := _strings(cols, cols_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "cols is NULL or its length is negative")}
	if !_numeric_columns(df, c) || window < 0 {return _fail_in(.Invalid_Argument, fn, "cols must name Int or Float columns of df, window >= 0")}
	out_result^ = _pca_list(ana.rolling_pca(&df.df, c, int(window), int(min_periods)))
	return .Ok
}

// The PCA of the exponentially weighted covariance of cols at each row, the
// covariance as in wotan_analytics_ewm_cov_matrix (0 < alpha <= 1).
@(export, link_name = "wotan_analytics_ewm_pca")
wotan_analytics_ewm_pca :: proc "c" (df: ^Core_Dataframe, cols: [^]cstring, cols_len: i64, alpha: f64, min_periods: i64, bias: i32, adjust: i32, out_result: ^^Analytics_Pca_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_analytics_ewm_pca"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	c, ok := _strings(cols, cols_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "cols is NULL or its length is negative")}
	if !_numeric_columns(df, c) || !(alpha > 0 && alpha <= 1) {return _fail_in(.Invalid_Argument, fn, "cols must name Int or Float columns of df, 0 < alpha <= 1")}
	out_result^ = _pca_list(ana.ewm_pca(&df.df, c, alpha, int(min_periods), bias != 0, adjust != 0))
	return .Ok
}

// The number of PCAs (0 for NULL).
@(export, link_name = "wotan_analytics_pca_list_count")
wotan_analytics_pca_list_count :: proc "c" (h: ^Analytics_Pca_List) -> i64 {
	return 0 if h == nil else i64(len(h.items))
}

// PCA i (NULL for a bad index); read it with the wotan_analytics_pcaresult_get_...
// functions. Borrowed: valid while h lives; do not free it.
@(export, link_name = "wotan_analytics_pca_list_get")
wotan_analytics_pca_list_get :: proc "c" (h: ^Analytics_Pca_List, i: i64) -> ^Analytics_PCAResult {
	if h == nil || i < 0 || i >= i64(len(h.items)) {return nil}
	return &h.items[i]
}

// Frees the list and its PCAs (NULL is ignored).
@(export, link_name = "wotan_analytics_pca_list_free")
wotan_analytics_pca_list_free :: proc "c" (h: ^Analytics_Pca_List) {
	if h == nil {return}
	context = runtime.default_context()
	for it in h.items {ana.destroy_pca_result(it.value)}
	delete(h.items)
	free(h)
}

// ---------------------------------------------------------------------------
// VAR impulse responses, GARCH quantiles
// ---------------------------------------------------------------------------

// The impulse responses of a fitted VAR for horizons 0 to periods (statsmodels
// irf().irfs; orthogonalized nonzero: irf().orth_irfs, with the lower Cholesky
// factor of the residual covariance): (periods + 1) k × k matrices, entry
// [(h * k + i) * k + m] the response of variable i at horizon h to a shock in
// variable m. Fails when orthogonalized and the residual covariance is not
// positive definite.
@(export, link_name = "wotan_analytics_var_irf")
wotan_analytics_var_irf :: proc "c" (res: ^Analytics_VARResult, periods: i64, orthogonalized: i32, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_analytics_var_irf"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if res == nil {return _fail_in(.Invalid_Argument, fn, "res is NULL")}
	k := i64(res.value.k)
	if periods < 0 || periods >= (1 << 26) / max(k * k, 1) {return _fail_in(.Invalid_Argument, fn, "periods must be >= 0, with at most 2^26 values in all")}
	if orthogonalized != 0 {
		P := la.matrix_new(f64, int(k), int(k), context.temp_allocator)
		copy(P.data, res.value.sigma_u.data)
		if !la.cholesky_try(&P) {return _fail_in(.Failed, fn, "the residual covariance is not positive definite")}
	}
	phi := ana.var_irf(&res.value, int(periods), orthogonalized != 0)
	defer ana.var_irf_free(phi)
	out := make([]f64, (periods + 1) * k * k)
	for m, h in phi {copy(out[i64(h) * k * k:], m.data)}
	out_result^ = new_clone(Array_F64{out})
	return .Ok
}

// The prob quantile of the unit-variance error distribution of a GARCH model:
// N(0, 1); Student-t(nu) scaled by sqrt((nu - 2) / nu) (nu > 2, else normal);
// GED(shape) (shape > 0, else normal). -INFINITY for prob <= 0, INFINITY for
// prob >= 1.
@(export, link_name = "wotan_analytics_garch_std_quantile")
wotan_analytics_garch_std_quantile :: proc "c" (dist: Analytics_GARCH_Dist, nu: f64, shape: f64, prob: f64, out_result: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_analytics_garch_std_quantile"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	if dist < min(Analytics_GARCH_Dist) || dist > max(Analytics_GARCH_Dist) {return _fail_in(.Invalid_Argument, fn, "dist is not a wotan_analytics_garch_dist")}
	if math.is_nan(prob) || math.is_nan(nu) || math.is_nan(shape) {return _fail_in(.Invalid_Argument, fn, "prob, nu or shape is NaN")}
	p := ana.GARCH_Params {
		dist  = ana.GARCH_Dist(dist),
		nu    = nu,
		shape = shape,
	}
	out_result^ = ana.garch_std_quantile(&p, prob)
	return .Ok
}
