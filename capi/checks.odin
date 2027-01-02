package capi

// Input checks the generated wrappers make before calling a procedure that
// would panic, assert or index out of bounds on bad input (see PRECHECKS in
// tools/capi_gen). Each returns true when the input must be rejected.

import "base:intrinsics"
import "core:slice"
import ana "../wotan/analytics"
import w "../wotan/core"
import bay "../wotan/bayes"
import bf "../wotan/behavioral_finance"
import fin "../wotan/finance"
import la "../wotan/linalg"
import wplot "../wotan/plot"
import "core:math"
import wml "../wotan/analytics/ML"
import wmlf "../wotan/ml_finance"
import wnn "../wotan/nn"
import wt "../wotan/tensor"

// does every name in cols name an Int or Float (with bools, also Bool) column of h?
@(private)
_numeric_columns :: proc(h: ^Core_Dataframe, cols: []string, bools := false) -> bool {
	if h == nil {return false}
	for c in cols {
		i, ok := h.df.name_to_index[c]
		if !ok {return false}
		#partial switch h.df.columns[i].type {
		case .Int, .Float:
		case .Bool:
			if !bools {return false}
		case:
			return false
		}
	}
	return true
}

// arch_lm_test's lag rule: nlags, or min(10, n / 5) when negative; it needs
// at least one lag and more than 2 * lags + 1 observations
@(private)
_arch_lags_bad :: proc "contextless" (n: int, nlags: i64) -> bool {
	q := int(nlags) if nlags >= 0 else min(10, n / 5)
	return q < 1 || q >= n || n - q <= q + 1
}

// n_series series of equal length, row-major
@(private)
_series_layout_bad :: proc "contextless" (n: int, n_series: i64) -> bool {
	return n_series < 1 || n < int(n_series) || n % int(n_series) != 0
}

// a state-space model of dimension N: F, Q, P0 N x N, H 1 x N, R 1 x 1, x0 N
@(private)
_kalman_bad :: proc "contextless" (N: i64, F, Q, P0, H, R, x0: []f64) -> bool {
	if N < 1 {return true}
	n := int(N)
	return len(F) != n * n || len(Q) != n * n || len(P0) != n * n || len(H) != n || len(R) != 1 || len(x0) != n
}

// returns as rows of observations (returns[t][asset]): at least 2 rows of
// equal length >= 1, and no asset constant over the rows
@(private)
_return_rows_bad :: proc "contextless" (rows: [][]f64) -> bool {
	if len(rows) < 2 || len(rows[0]) < 1 {return true}
	for r in rows {if len(r) != len(rows[0]) {return true}}
	for j in 0 ..< len(rows[0]) {
		varies := false
		for r in rows {if r[j] != rows[0][j] {varies = true}}
		if !varies {return true}
	}
	return false
}

// columns factor analysis can read: at least 2 rows, no column constant, and
// with fa also what the scores need
@(private)
_factor_frame_bad :: proc(h: ^Core_Dataframe, cols: []string, fa: ^Finance_FactorAnalysisResult = nil) -> bool {
	if len(cols) == 0 || !_numeric_columns(h, cols, bools = true) {return true}
	data := ana.extract_numeric_matrix(&h.df, cols, context.temp_allocator)
	return _return_rows_bad(data) || (fa != nil && _factor_scores_bad(data, fa))
}

// data compute_factor_scores cannot score: rows that are not fa's variables, a
// constant variable or a singular correlation matrix
@(private)
_factor_scores_bad :: proc(data: [][]f64, fa: ^Finance_FactorAnalysisResult) -> bool {
	if _return_rows_bad(data) || len(fa.value.loadings) != fa.value.n_factors {return true}
	p := len(data[0])
	for row in fa.value.loadings {if len(row) != p {return true}}
	// the correlation matrix as compute_factor_scores sums it
	R := la.matrix_new(f64, p, p, context.temp_allocator)
	for row in fin._standardize_data(data, context.temp_allocator) {
		for i in 0 ..< p {
			for j in 0 ..= i {R.data[i * p + j] += row[i] * row[j]}
		}
	}
	for i in 0 ..< p {
		for j in 0 ..= i {
			v := R.data[i * p + j] / f64(len(data) - 1)
			R.data[i * p + j], R.data[j * p + i] = v, v
		}
	}
	return _spd_bad(R)
}

// a local-volatility grid: at least 2 x 2, the arrays as long as the counts say
@(private)
_lv_bad :: proc "contextless" (lv: fin.LocalVolSurface) -> bool {
	return lv.num_strikes < 2 || lv.num_expiries < 2 || len(lv.strikes) < lv.num_strikes || len(lv.expiries) < lv.num_expiries || len(lv.lv_data) < lv.num_strikes * lv.num_expiries
}

// path of paths stored as rows of n_steps + 1 prices
@(private)
_path_bad :: proc "contextless" (n: int, path, n_steps: i64) -> bool {
	return path < 0 || n_steps < 0 || (path + 1) * (n_steps + 1) > i64(n)
}

// fewer than d x d values, or d < 0 (no overflow for any d)
@(private)
_square_bad :: proc(n: int, d: i64) -> bool {
	return d < 0 || (d > 0 && i64(n) / d < d)
}

// new data for bayes_glm_mean: not categorical, and one value per predictor
// of the mean, of π, of the auxiliary parameter and per smooth term
@(private)
_glm_new_bad :: proc(f: ^bay.Bayes_Glm, n_x, n_zi, n_smooth, n_aux: int) -> bool {
	m := &f.model
	return m.family == .Categorical || n_x != m.p || n_zi != m.zi_p || n_aux != m.aux_p || n_smooth != len(f.smooths)
}

// engle_granger: at least one series in y1, each as long as y0, and more
// observations than the regressors (the series and the trend terms) plus 2
@(private)
_eg_bad :: proc "contextless" (y0: []f64, y1: [][]f64, trend: Analytics_CointTrend) -> bool {
	if len(y1) < 1 || len(y1) > 11 {return true} // critical values up to 12 variables
	for s in y1 {if len(s) != len(y0) {return true}}
	return len(y0) <= len(y1) + int(trend) + 2
}

// seasonal_decompose: two full periods of finite values (positive for the
// multiplicative model)
@(private)
_decompose_bad :: proc "contextless" (x: []f64, period: i64, multiplicative: bool) -> bool {
	if period < 2 || i64(len(x)) / 2 < period {return true}
	for v in x {if !(v - v == 0) || (multiplicative && !(v > 0)) {return true}}
	return false
}

// stl_decompose: two full periods; the window lengths given (> 0) odd and >= 3
@(private)
_stl_bad :: proc "contextless" (n: int, period, seasonal, trend, low_pass: i64) -> bool {
	if period < 2 || i64(n) / 2 < period {return true}
	for w in ([3]i64{seasonal, trend, low_pass}) {if w > 1 << 24 || (w > 0 && (w < 3 || w % 2 == 0)) {return true}}
	return false
}

// Holt-Winters: a damped trend needs a trend, a season period >= 2, two full
// seasons (at least 4 values), positive values for multiplicative seasonality
@(private)
_hw_bad :: proc "contextless" (y: []f64, trend: Analytics_HWTrend, damped: i32, seasonal: Analytics_HWSeasonal, period: i64) -> bool {
	if damped != 0 && trend == .None {return true}
	if seasonal != .None && period < 2 {return true}
	m := period if seasonal != .None else 0
	if len(y) < 4 || i64(len(y)) / 2 < m {return true}
	if seasonal == .Multiplicative {for v in y {if !(v > 0) {return true}}}
	return false
}

// not a non-empty square matrix
@(private)
_sq_bad :: proc "contextless" (rows, cols: i64) -> bool {
	return rows < 1 || rows != cols
}

// a non-empty square matrix and a vector of its size (a triangular solve, a
// covariance with portfolio weights)
@(private)
_tri_bad :: proc "contextless" (rows, cols, n: i64) -> bool {
	return _sq_bad(rows, cols) || n != rows
}

// pivots from lu_decompose: n of them, each a row index below n
@(private)
_piv_bad :: proc "contextless" (piv: []i64, n: i64) -> bool {
	if i64(len(piv)) != n {return true}
	for p in piv {if p < 0 || p >= n {return true}}
	return false
}

// not positive definite (or not square): a Cholesky factorization of a copy
// fails, where the procedure would panic
@(private)
_spd_bad :: proc(m: la.Matrix(f64)) -> bool {
	if m.rows < 1 || m.rows != m.cols {return true}
	c := m
	c.data = slice.clone(m.data, context.temp_allocator)
	return !la.cholesky_try(&c)
}

// ARIMAX: X with one row per observation and at least one column, orders >= 0,
// more differenced observations than p + q + columns + 2, and no column of X
// zero after differencing (the library's own differencing polynomial)
@(private)
_arimax_bad :: proc(y: []f64, X: la.Matrix(f64), p, d, q: i64) -> bool {
	n, k := len(y), X.cols
	if X.rows != n || k < 1 || p < 0 || d < 0 || q < 0 || d >= i64(n) || p >= i64(n) || q >= i64(n) {return true}
	if i64(n) - d <= p + q + i64(k) + 2 {return true}
	c := ana._arima_diff_poly(int(d), 0, 0, context.temp_allocator)
	m := len(c) - 1
	for j in 0 ..< k {
		zero := true
		for t in m ..< n {
			s := 0.0
			for i in 0 ..= m {s += c[i] * X.data[(t - i) * k + j]}
			if s != 0 {zero = false; break}
		}
		if zero {return true}
	}
	return false
}

// Black-Litterman: cov n x n, P k x n with k >= 1, prior n, Q k, omega k x k
// when given, k confidences when given, and P τΣ Pᵀ + Ω positive definite (built
// as the procedure builds it, then a Cholesky factorization)
@(private)
_bl_bad :: proc(cov, P: la.Matrix(f64), prior, Q: []f64, tau: f64, omega: la.Matrix(f64), has_omega: bool, conf: []f64) -> bool {
	n, k := cov.rows, P.rows
	if n < 1 || k < 1 || cov.cols != n || P.cols != n || len(prior) != n || len(Q) != k {return true}
	if has_omega && (omega.rows != k || omega.cols != k) {return true}
	if !has_omega && conf != nil && len(conf) != k {return true}
	B := make([]f64, k * n, context.temp_allocator)
	for v in 0 ..< k {
		for j in 0 ..< n {
			s := 0.0
			for i in 0 ..< n {s += P.data[v * n + i] * cov.data[i * n + j]}
			B[v * n + j] = tau * s
		}
	}
	om := make([]f64, k * k, context.temp_allocator)
	if has_omega {
		copy(om, omega.data)
	} else {
		for v in 0 ..< k {
			pSp := 0.0
			for j in 0 ..< n {pSp += B[v * n + j] * P.data[v * n + j]}
			om[v * k + v] = pSp
			if conf != nil {
				c := conf[v]
				om[v * k + v] = pSp * (1.0 / c - 1.0) if c > 0 else 1e6
			}
		}
	}
	A := la.Matrix(f64){rows = k, cols = k, data = make([]f64, k * k, context.temp_allocator), allocator = context.temp_allocator}
	for a in 0 ..< k {
		for b in 0 ..< k {
			s := 0.0
			for j in 0 ..< n {s += B[a * n + j] * P.data[b * n + j]}
			A.data[a * k + b] = s + om[a * k + b]
		}
	}
	return !la.cholesky_try(&A)
}

// Breusch-Godfrey: exog with one row per residual, at least one lag (nlags < 0:
// min(10, n / 5)), and more residuals than columns + 1 + lags
@(private)
_bg_bad :: proc "contextless" (n: int, exog_rows, exog_cols, nlags: i64) -> bool {
	q := nlags if nlags >= 0 else i64(min(10, n / 5))
	return q < 1 || q >= i64(n) || exog_rows != i64(n) || i64(n) <= exog_cols + 1 + q
}

// VAR(p) with k variables: k >= 1, p >= 0 and more than 1 + k p observations
// after the presample rows (p for var_fit, max_lags for var_select_order)
@(private)
_var_bad :: proc "contextless" (rows, cols, p, presample: i64) -> bool {
	return cols < 1 || p < 0 || p > rows || rows - presample <= 1 + cols * p
}

// is any index outside 0 ..< n?
@(private)
_idx_bad :: proc "contextless" (idx: []int, n: i64) -> bool {
	for i in idx {if i < 0 || i64(i) >= n {return true}}
	return false
}

// sample weights the ML fits refuse (ML _effective_weights): given (not
// empty) but not one per sample, negative, infinite or NaN, or summing to 0
@(private)
_ml_weights_bad :: proc "contextless" (w: []f64, n: int) -> bool {
	if len(w) == 0 {return false}
	if len(w) != n {return true}
	total := 0.0
	for v in w {
		if !(v >= 0) || math.is_inf(v) {return true}
		total += v
	}
	return !(total > 0)
}

@(private)
_any_nan :: proc "contextless" (x: []f64) -> bool {
	for v in x {if v != v {return true}}
	return false
}

// does a tree split on a feature at or beyond cols (or have no root)?
@(private)
_ml_tree_cols_bad :: proc "contextless" (t: ^wml.DecisionTree, cols: i64) -> bool {
	if t.root_idx < 0 || t.root_idx >= len(t.nodes) {return true}
	for n in t.nodes {if n.left_idx >= 0 && i64(n.feature_idx) >= cols {return true}}
	return false
}

@(private)
_ml_forest_cols_bad :: proc "contextless" (f: ^wml.RandomForest, cols: i64) -> bool {
	for &t in f.trees {if _ml_tree_cols_bad(&t, cols) {return true}}
	return false
}

@(private)
_ml_gb_cols_bad :: proc "contextless" (g: ^wml.GradientBoosting, cols: i64) -> bool {
	for &t in g.trees {if _ml_tree_cols_bad(&t, cols) {return true}}
	return false
}

// kernel models read X rows as long as the stored support vectors
@(private)
_ml_sv_cols_bad :: proc "contextless" (sv: la.Matrix(f64), n_sv: int, cols: i64) -> bool {
	return n_sv > 0 && i64(sv.cols) != cols
}

@(private)
_ml_ovr_cols_bad :: proc "contextless" (m: ^wml.OvRClassifier, cols: i64) -> bool {
	for &b in m.models {
		switch b.type {
		case .Logistic:
			if i64(len(b.logistic.weights)) != cols {return true}
		case .LinearSVM:
			if i64(len(b.linear_svm.weights)) != cols {return true}
		case .KernelSVM:
			if _ml_sv_cols_bad(b.kernel_svm.sv_data, len(b.kernel_svm.support_vectors), cols) {return true}
		}
	}
	return false
}

@(private)
_ml_linear_cols_bad :: proc "contextless" (beta: []f64, cols: i64) -> bool {
	return i64(len(beta)) != cols && i64(len(beta)) != cols + 1
}

// would pipeline_predict panic on an X with cols columns?
@(private)
_ml_pipeline_bad :: proc "contextless" (p: ^wml.Pipeline, cols: i64) -> bool {
	if !p.is_fitted {return true}
	if len(p.steps) > 0 {
		s := &p.steps[0]
		switch s.type {
		case .StandardScaler:
			if i64(s.standard_scaler.n_features) != cols {return true}
		case .MinMaxScaler:
			if i64(s.minmax_scaler.n_features) != cols {return true}
		case .RobustScaler:
			if i64(s.robust_scaler.n_features) != cols {return true}
		}
		return false // the model was fitted on the scaled columns
	}
	m := &p.model
	#partial switch m.type {
	case .Logistic:
		return i64(len(m.logistic.weights)) != cols
	case .LinearSVM:
		return i64(len(m.linear_svm.weights)) != cols
	case .KernelSVM:
		return _ml_sv_cols_bad(m.kernel_svm.sv_data, len(m.kernel_svm.support_vectors), cols)
	case .SVR:
		return _ml_sv_cols_bad(m.svr.sv_data, len(m.svr.support_vectors), cols)
	case .KNN:
		return i64(m.knn.X_train.cols) != cols
	case .Ridge:
		return _ml_linear_cols_bad(m.ridge.beta, cols)
	case .Lasso:
		return _ml_linear_cols_bad(m.lasso.beta, cols)
	case .ElasticNet:
		return _ml_linear_cols_bad(m.elastic_net.beta, cols)
	case .OLS:
		return _ml_linear_cols_bad(m.ols.beta, cols)
	case .DecisionTree:
		return _ml_tree_cols_bad(&m.dt, cols)
	case .RandomForest:
		return _ml_forest_cols_bad(&m.rf, cols)
	case .GradientBoosting:
		return _ml_gb_cols_bad(&m.gb, cols)
	case .GaussianNB:
		return i64(m.gnb.theta.cols) != cols
	case .OvR_Logistic:
		return _ml_ovr_cols_bad(&m.ovr_logistic, cols)
	case .OvR_LinearSVM:
		return _ml_ovr_cols_bad(&m.ovr_linear_svm, cols)
	case .OvR_KernelSVM:
		return _ml_ovr_cols_bad(&m.ovr_kernel_svm, cols)
	case .MLP:
		return m.mlp.n_layers > 0 && i64(m.mlp.weights[0].rows) != cols
	}
	return false
}

// would holdout_split(n, _, fraction) panic?
@(private)
_holdout_bad :: proc "contextless" (n: i64, fraction: f64) -> bool {
	if !(fraction > 0 && fraction < 1) {return true}
	n_val := i64(math.ceil(fraction * f64(n)))
	return n_val < 1 || n_val >= n
}

// fewer than two distinct values?
@(private)
_one_class :: proc "contextless" (y: []f64) -> bool {
	for v in y {if v != y[0] {return false}}
	return true
}

// tree fits (dt_fit, rf_fit): one y and weight per row, at least one row;
// class weights and NaN-free labels for the classification criteria
@(private)
_ml_tree_fit_bad :: proc "contextless" (rows: i64, y, w: []f64, regression: bool, class_weight: bool) -> bool {
	if rows != i64(len(y)) || rows == 0 || _ml_weights_bad(w, len(y)) {return true}
	return regression ? class_weight : _any_nan(y)
}

// gb_fit: as the trees, and early stopping needs a holdout split; log loss
// needs two classes, and with early stopping two classes in the training rows
// of the (stratified) holdout and every validation label among them: the
// split of gb_fit is made here the same way
@(private)
_ml_gb_fit_bad :: proc(rows: i64, y, w: []f64, log_loss: bool, n_iter_no_change: i64, validation_fraction: f64, random_state: i64) -> bool {
	if rows != i64(len(y)) || rows == 0 || _ml_weights_bad(w, len(y)) {return true}
	if log_loss && (_any_nan(y) || _one_class(y)) {return true}
	if n_iter_no_change <= 0 {return false}
	if n_iter_no_change > 1 << 24 {return true}
	frac := validation_fraction if validation_fraction > 0 else 0.1
	if _holdout_bad(rows, frac) {return true}
	tr, va := wml.holdout_split(len(y), y, frac, log_loss, int(random_state), context.temp_allocator)
	if len(w) != 0 { 	// the training rows need some weight
		total := 0.0
		for i in tr {total += w[i]}
		if !(total > 0) {return true}
	}
	if !log_loss {return false}
	ytr := make([]f64, len(tr), context.temp_allocator)
	for i, j in tr {ytr[j] = y[i]}
	if _one_class(ytr) {return true}
	for i in va {if !slice.contains(ytr, y[i]) {return true}}
	return false
}

// ols_fit_robust / ols_set_robust_cov: a robust type, one group per row for
// Cluster (at least two distinct), more rows than columns
@(private)
_ml_robust_bad :: proc "contextless" (spec: wml.RobustCovSpec, rows, cols: i64) -> bool {
	if spec.type == .NonRobust || rows <= cols || cols < 1 {return true}
	if spec.type == .Cluster {
		if i64(len(spec.groups)) != rows {return true}
		for g in spec.groups {if g != spec.groups[0] {return false}}
		return true
	}
	return false
}

// cv_cpcv_path: equal-length split values, 1 <= n_groups <= n, path inside
// paths and every path entry naming a split
@(private)
_cpcv_path_bad :: proc "contextless" (splits: [][]f64, paths: []int, n_groups, path: i64) -> bool {
	if len(splits) == 0 {return true}
	n := i64(len(splits[0]))
	for s in splits {if i64(len(s)) != n {return true}}
	if n_groups < 1 || n_groups > n || path < 0 || path >= i64(len(paths)) / n_groups {return true}
	for g in 0 ..< n_groups {
		v := paths[path * n_groups + g]
		if v < 0 || v >= len(splits) {return true}
	}
	return false
}

// would pipeline_fit panic? (the model fits' own checks, by model type)
@(private)
_ml_pipeline_fit_bad :: proc(p: ^wml.Pipeline, rows: i64, y, w: []f64) -> bool {
	m := &p.model
	if m.type == .None || rows != i64(len(y)) || rows == 0 {return true}
	#partial switch m.type {
	case .Logistic: if _ml_counts_bad(m.logistic_params) {return true}
	case .OvR_Logistic: if _ml_counts_bad(m.ovr_logistic_params) {return true}
	case .LinearSVM: if _ml_counts_bad(m.lsvm_params) {return true}
	case .OvR_LinearSVM: if _ml_counts_bad(m.ovr_lsvm_params) {return true}
	case .KernelSVM: if _ml_counts_bad(m.ksvm_params) {return true}
	case .OvR_KernelSVM: if _ml_counts_bad(m.ovr_ksvm_params) {return true}
	case .SVR: if _ml_counts_bad(m.svr_params) {return true}
	case .Lasso: if _ml_counts_bad(m.lasso_params) {return true}
	case .ElasticNet: if _ml_counts_bad(m.elastic_net_params) {return true}
	case .RandomForest: if _ml_counts_bad(m.rf_params) {return true}
	case .GradientBoosting: if _ml_counts_bad(m.gb_params) {return true}
	}
	#partial switch m.type {
	case .Logistic, .LinearSVM, .KernelSVM, .SVR, .DecisionTree, .RandomForest, .GradientBoosting:
		if _ml_weights_bad(w, len(y)) {return true}
	case:
		if len(w) != 0 {return true}
	}
	#partial switch m.type {
	case .Logistic:
		if !(m.logistic_params.C > 0) {return true}
		for v in y {if v != 0 && v != 1 {return true}}
	case .OvR_Logistic:
		if !(m.ovr_logistic_params.C > 0) {return true}
	case .LinearSVM, .KernelSVM:
		for v in y {if v != 1 && v != -1 {return true}}
	case .KNN:
		return m.knn_params.k < 1 || _any_nan(y)
	case .Ridge:
		return !(m.ridge_params.lambda >= 0)
	case .Lasso:
		return !(m.lasso_params.lambda >= 0)
	case .ElasticNet:
		return !(m.elastic_net_params.lambda >= 0) || !(m.elastic_net_params.l1_ratio >= 0 && m.elastic_net_params.l1_ratio <= 1)
	case .DecisionTree:
		return _ml_tree_fit_bad(rows, y, w, m.dt_params.criterion == .MSE, m.dt_params.class_weight != .None)
	case .RandomForest:
		return _ml_tree_fit_bad(rows, y, w, m.rf_params.criterion == .MSE, m.rf_params.class_weight != .None)
	case .GradientBoosting:
		gp := m.gb_params
		return _ml_gb_fit_bad(rows, y, w, gp.loss == .Log_Loss, i64(gp.n_iter_no_change), gp.validation_fraction, i64(gp.random_state))
	case .MLP:
		return _ml_mlp_fit_bad(rows, y, m.mlp_params)
	}
	return false
}

// metrics_silhouette(_samples): one non-negative label per row, between 2
// and n - 1 distinct labels
@(private)
_silhouette_bad :: proc(rows: i64, labels: []i64) -> bool {
	if i64(len(labels)) != rows {return true}
	for v in labels {if v < 0 {return true}}
	seen := make(map[i64]struct{}, context.temp_allocator)
	for v in labels {seen[v] = {}}
	return len(seen) < 2 || i64(len(seen)) > rows - 1
}

// wls_fit: one weight per row, every weight > 0
@(private)
_ml_wls_weights_bad :: proc "contextless" (w: []f64, n: int) -> bool {
	if len(w) != n {return true}
	for v in w {if !(v > 0) {return true}}
	return false
}

// logistic_fit: one y (and weight) per row, at least one row, C > 0 and
// labels 0 or 1
@(private)
_ml_logistic_fit_bad :: proc "contextless" (rows: i64, y, w: []f64, C: f64) -> bool {
	if rows != i64(len(y)) || rows == 0 || !(C > 0) || _ml_weights_bad(w, len(y)) {return true}
	for v in y {if v != 0 && v != 1 {return true}}
	return false
}

// svm_fit_linear, kernel_svm_fit: one y (and weight) per row, at least one
// row and labels -1 or +1
@(private)
_ml_svm_fit_bad :: proc "contextless" (rows: i64, y, w: []f64) -> bool {
	if rows != i64(len(y)) || rows == 0 || _ml_weights_bad(w, len(y)) {return true}
	for v in y {if v != 1 && v != -1 {return true}}
	return false
}

// mlp_fit: one y per row, at least one row, hidden layers of at least one
// unit, and room for the validation rows of early stopping
@(private)
_ml_mlp_fit_bad :: proc "contextless" (rows: i64, y: []f64, p: wml.MLPParams) -> bool {
	if rows != i64(len(y)) || rows == 0 {return true}
	if _ml_counts_bad(p) {return true}
	before: i64 = 1
	for h in p.hidden_layers { 	// at most 2^24 weights between two layers
		if h < 1 || i64(h) > 1 << 24 || i64(h) * before > 1 << 24 {return true}
		before = i64(h)
	}
	frac := p.validation_fraction if p.validation_fraction > 0 else 0.1
	if !p.early_stopping {return false}
	return _holdout_bad(rows, frac) || (p.task == .BinaryClassification && _any_nan(y)) // stratified
}

// n x n values do not fit in have (n negative or so large that n * n overflows)
@(private)
_n2_bad :: proc "contextless" (n, have: i64) -> bool {
	return n < 0 || n > 3_037_000_499 || have < n * n
}

// n x k values do not fit in have
@(private)
_nk_bad :: proc "contextless" (n, k, have: i64) -> bool {
	return n < 0 || k < 0 || (n > 0 && k > max(i64) / n) || have < n * k
}

// a panel of rows of one length, at least one row (behavioral_finance's
// cross sections: [asset][time])
@(private)
_ragged :: proc "contextless" (rows: [][]f64) -> bool {
	if len(rows) == 0 {return true}
	for r in rows {if len(r) != len(rows[0]) {return true}}
	return false
}

// the day bounds of the monthly measures (behavioral_finance _check_months):
// at least one month, increasing bounds within the days of an even panel
@(private)
_months_bad :: proc "contextless" (returns: [][]f64, months: []i64) -> bool {
	if _ragged(returns) || len(months) < 2 {return true}
	if months[0] < 0 || months[len(months) - 1] > i64(len(returns[0])) {return true}
	for k in 1 ..< len(months) {if months[k] < months[k - 1] {return true}}
	return false
}

// trades odean_disposition refuses: a day outside the prices, an asset out of
// range, prices of unequal length, or a sale larger than the position (the
// positions replayed per account in the order of the procedure)
@(private)
_odean_bad :: proc(trades: []bf.Trade, prices: [][]f64) -> bool {
	n_assets := len(prices)
	n_days := len(prices[0]) if n_assets > 0 else 0
	for p in prices {if len(p) != n_days {return true}}
	order := make([]int, len(trades), context.temp_allocator)
	for &o, i in order {
		o = i
		t := trades[i]
		if t.day < 0 || t.day >= n_days || t.asset < 0 || t.asset >= n_assets {return true}
	}
	context.user_ptr = raw_data(trades)
	slice.sort_by(order, proc(a, b: int) -> bool {
		tr := ([^]bf.Trade)(context.user_ptr)
		x, y := tr[a], tr[b]
		if x.account != y.account {return x.account < y.account}
		if x.day != y.day {return x.day < y.day}
		return a < b
	})
	qty := make([]f64, n_assets, context.temp_allocator)
	for i := 0; i < len(order); {
		acct := trades[order[i]].account
		for &q in qty {q = 0}
		for ; i < len(order) && trades[order[i]].account == acct; i += 1 {
			t := trades[order[i]]
			if t.quantity > 0 {
				qty[t.asset] += t.quantity
			} else {
				if !(-t.quantity <= qty[t.asset] * (1 + 1e-12)) {return true}
				qty[t.asset] = max(0, qty[t.asset] + t.quantity)
			}
		}
	}
	return false
}

// behavioral_finance's mental accounts (bpt_optimize): an n x n covariance
// for n means, shares summing to 1, each a probability in (0, 1) and a
// universe of n flags (or none) holding an asset
@(private)
_bpt_bad :: proc "contextless" (mu_len, cov_rows, cov_cols: i64, accounts: []bf.Mental_Account) -> bool {
	if cov_rows != mu_len || cov_cols != mu_len {return true}
	total := 0.0
	for a in accounts {
		total += a.share
		if !(a.probability > 0 && a.probability < 1) {return true}
		if a.universe != nil && i64(len(a.universe)) != mu_len {return true}
		held := false
		for i in 0 ..< mu_len {held ||= a.universe == nil || a.universe[i]}
		if !held {return true}
	}
	return !(abs(total - 1) < 1e-9)
}

// two panels of the same shape (behavioral_finance weights and returns)
@(private)
_rows_differ :: proc "contextless" (a, b: [][]f64) -> bool {
	if len(a) != len(b) {return true}
	for r, i in a {if len(r) != len(b[i]) {return true}}
	return false
}

// a row whose length is not n
@(private)
_rows_len_bad :: proc "contextless" (rows: [][]f64, n: i64) -> bool {
	for r in rows {if i64(len(r)) != n {return true}}
	return false
}

// ml_finance's HRP: a square covariance with a positive variance per asset
@(private)
_hrp_cov_bad :: proc "contextless" (cov: la.Matrix(f64)) -> bool {
	if cov.rows != cov.cols {return true}
	for i in 0 ..< cov.rows {if !(cov.data[i * cov.cols + i] > 0) {return true}}
	return false
}

// ml_finance's HRP of returns: at least 2 rows (none: no assets), and the
// covariance of the returns with a positive variance per asset
@(private)
_hrp_returns_bad :: proc(m: la.Matrix(f64)) -> bool {
	if m.cols == 0 {return false}
	if m.rows < 2 {return true}
	m := m
	cov := la.covariance(&m, context.temp_allocator)
	return _hrp_cov_bad(cov)
}

// ml_finance's IPCA panels: one date (>= 0) per row of X, one return per row
// (or none) and an observation on every date up to the last
@(private)
_ipca_bad :: proc(rows, y_len: i64, times: []i64) -> bool {
	if i64(len(times)) != rows || (y_len != 0 && y_len != rows) {return true}
	T: i64 = 0
	for t in times {
		if t < 0 || t >= rows {return true} // more dates than rows leave one empty
		T = max(T, t + 1)
	}
	seen := make([]bool, T, context.temp_allocator)
	for t in times {seen[t] = true}
	for v in seen {if !v {return true}}
	return false
}

// raw limit-order-book windows of 4 channels: sizes >= 0 and enough values
@(private)
_lob_bad :: proc "contextless" (raw_len, n_windows, time_steps, price_levels: i64) -> bool {
	if max(n_windows, time_steps, price_levels) > 1 << 28 {return true}
	if n_windows < 0 || time_steps < 0 || price_levels < 0 {return true}
	tl := time_steps * price_levels
	if price_levels > 0 && tl / price_levels != time_steps {return true}
	return _nk_bad(n_windows, 4 * tl, raw_len) || (tl > max(i64) / 4)
}

// probabilities in [0, 1] (NaN refused)
@(private)
_unit_bad :: proc "contextless" (v: []f64) -> bool {
	for x in v {if !(x >= 0 && x <= 1) {return true}}
	return false
}

// groups of column indices in [0, n)
@(private)
_groups_bad :: proc "contextless" (groups: [][]int, n: i64) -> bool {
	for g in groups {if _idx_bad(g, n) {return true}}
	return false
}

// the largest image side the C interface draws (16384 x 16384 RGBA is 1 GiB):
// an allocation that fails is not reported by plot, whose drawing then
// indexes an empty image
PLOT_MAX_SIDE :: 16384

// a chart config whose image (after the defaults for zero fields) is too large
@(private)
_plot_config_bad :: proc(c: wplot.PlotConfig) -> bool {
	r := wplot.config_resolve(c)
	return r.width > PLOT_MAX_SIDE || r.height > PLOT_MAX_SIDE
}

// a chart that grows with its rows (forest_png, posterior_intervals_png): its
// height is that of the rows when the config's is smaller
@(private)
_plot_rows_bad :: proc(c: wplot.PlotConfig, n_rows: i64) -> bool {
	if _plot_config_bad(c) {return true}
	r := wplot.config_resolve(c)
	size := r.font_size if r.font_size > 0 else wplot.font_size_for_scale(r.font_scale)
	lh := f64(wplot.line_height(wplot.font_get(size)))
	return 1.6 * lh * f64(n_rows + 2) + 6 * lh > PLOT_MAX_SIDE
}

// pairs_png: k panels of max(side / k, 200) pixels a side, k the coordinates
@(private)
_plot_pairs_bad :: proc(c: wplot.PlotConfig, n_coords, dim: i64) -> bool {
	if _plot_config_bad(c) {return true}
	r := wplot.config_resolve(c)
	k := n_coords if n_coords > 0 else dim
	if k < 1 {return false} // refused by pairs_png itself
	pw := max(i64(max(r.width, r.height)) / k, 200)
	return k > PLOT_MAX_SIDE / 200 || k * pw > PLOT_MAX_SIDE - 400 // room for a title
}

// a conditional autoencoder config with a size that is not positive
@(private)
_ca_config_bad :: proc(c: wmlf.CAConfig) -> bool {
	if c.n_chars <= 0 || c.n_factors <= 0 || !(c.l1 >= 0) {return true}
	for h in c.hidden {if h <= 0 {return true}}
	return false
}

// the inputs new_multi_asset_env asserts on
@(private)
_env_bad :: proc(prices, volumes: []f64, n_assets, n_indicators, window: i64, actions: []wmlf.ActionDef) -> bool {
	if n_assets < 1 || window < 1 || n_indicators < 0 {return true}
	n := i64(len(prices))
	if n % n_assets != 0 || n / n_assets <= window || len(volumes) != len(prices) {return true}
	for a in actions {if i64(len(a.weights)) != n_assets {return true}}
	return false
}

@(private)
_token_forecaster_config_bad :: proc(context_length, prediction_length, n_tokens: i64, low, high: f64, d_model, num_heads, d_ff, num_layers: i64, dropout: f64) -> bool {
	if context_length <= 0 || prediction_length <= 0 || d_model <= 0 || num_heads <= 0 || d_ff <= 0 || num_layers <= 0 {return true}
	if d_model % num_heads != 0 || !(dropout >= 0 && dropout < 1) {return true}
	if n_tokens != 0 && n_tokens < 5 {return true}
	if !(low == 0 && high == 0) && !(high > low) {return true}
	tokens := n_tokens if n_tokens != 0 else 512
	return !_fits(tokens, d_model) || !_fits(context_length + prediction_length, d_model) || !_fits(d_model, d_ff)
}

// token_forecaster_sample: a NaN or empty context, no samples, or a KV cache
// (n_samples × positions × d_model) too large
@(private)
_token_sample_bad :: proc(context_values: []f64, n_samples: i64, model: ^Ml_Finance_TokenForecaster) -> bool {
	if len(context_values) == 0 || n_samples < 1 {return true}
	for v in context_values {if math.is_nan(v) {return true}}
	if model == nil {return false} // refused as NULL by the wrapper
	c := model.value.config
	return !_fits(n_samples, i64(c.context_length + c.prediction_length), i64(max(c.d_model, c.n_tokens)))
}

// build_multi_asset_obs: the window's first day after the data, or fewer
// current prices than assets
@(private)
_obs_bad :: proc(e: ^Ml_Finance_MultiAssetEnv, step_idx: i64, curr_prices: []f64) -> bool {
	if e == nil {return false} // refused as NULL by the wrapper
	v := &e.value
	days := i64(len(v.prices) / max(v.n_assets, 1))
	return step_idx - i64(v.window) + 1 >= days || i64(len(curr_prices)) < i64(v.n_assets)
}

// ca_panel_new: a date whose Z_t' Z_t is not positive definite (the
// library's Cholesky solve panics on it); call after _ipca_bad
@(private)
_ca_panel_singular :: proc(X: la.Matrix(f64), y: []f64, times: []i64) -> bool {
	X := X
	port := wmlf.ipca_portfolios(&X, y if len(y) > 0 else nil, transmute([]int)times, context.temp_allocator)
	defer wmlf.ipca_portfolios_free(&port)
	L := port.L
	W := la.matrix_new(f64, L, L, context.temp_allocator)
	defer la.matrix_free(&W)
	for d in 0 ..< port.T {
		copy(W.data, port.W[d * L * L:][:L * L])
		if !la.cholesky_try(&W) {return true}
	}
	return false
}

// a conditional autoencoder and a panel of another width, or lambda of
// another length than the factors
@(private)
_ca_misfit :: proc(m: ^Ml_Finance_ConditionalAutoencoder, p: ^Ml_Finance_CAPanel, lambda: []f64 = nil) -> bool {
	if m == nil || p == nil {return false} // refused as NULL by the wrapper
	c := m.value.config
	if p.value.Z.data.cols != c.n_chars || p.value.P.data.cols != c.n_chars {return true}
	return len(lambda) != 0 && len(lambda) != c.n_factors
}

// n sequences of a TimeGAN (of steps steps, 0: its seq_len) exceed 2^28
// values in its widest layer
@(private)
_timegan_too_large :: proc(tg: ^Ml_Finance_TimeGAN, n: i64, steps: i64 = 0) -> bool {
	if tg == nil {return false} // refused as NULL by the wrapper
	v := &tg.value
	widest := max(v.feature_dim, v.latent_dim)
	for net in ([]^wnn.Sequential{v.embedder, v.recovery, v.generator, v.discriminator, v.supervisor}) {
		if net == nil {continue}
		ps := make([dynamic]^wt.Tensor, context.temp_allocator)
		for &layer in net.layers {wnn.layer_parameters(&layer, &ps, all = true)}
		for q in ps {widest = max(widest, q.data.cols)}
	}
	return !_fits(n, steps if steps > 0 else i64(v.seq_len), i64(widest))
}

// triple-barrier labels whose spans leave the bars 0 ..< n_bars (or a bar
// count that is negative or above 2^28)
@(private)
_labels_bad :: proc "contextless" (labels: []wmlf.TripleBarrierLabel, n_bars: i64) -> bool {
	if n_bars < 0 || n_bars > 1 << 28 {return true}
	for l in labels {
		if l.start > l.end {continue}
		if l.start < 0 || i64(l.end) >= n_bars {return true}
	}
	return false
}

@(private)
_date_lt :: proc "contextless" (a, b: Core_Date) -> bool {
	if a.year != b.year {return a.year < b.year}
	if a.month != b.month {return a.month < b.month}
	return a.day < b.day
}

// make_schedule: the dates must run forward (effective < termination, stubs
// inside); the library loops on a schedule that never reaches its end
@(private)
_schedule_bad :: proc(effective, termination: Core_Date, tenor_n: i64, unit: fin.TimeUnit, first, next_to_last: Core_Date) -> bool {
	if tenor_n < 0 || !_date_lt(effective, termination) {return true}
	if tenor_n > 0 && _span_periods(fin.date_to_time(_date_in(effective), _date_in(termination)) * 365, tenor_n, unit) > SCHEDULE_MAX_PERIODS {return true}
	if first != {} && (_date_lt(first, effective) || _date_lt(termination, first)) {return true}
	if next_to_last != {} && (_date_lt(next_to_last, effective) || _date_lt(termination, next_to_last)) {return true}
	return false
}

// The most periods a schedule may have: the library's schedule generation
// takes time quadratic in them (10000 periods: about 3 s)
SCHEDULE_MAX_PERIODS :: 10000

// the fewest days of n units (months as 28 days)
@(private)
_period_days :: proc "contextless" (n: i64, unit: fin.TimeUnit) -> f64 {
	switch unit {
	case .Days:
		return f64(n)
	case .Weeks:
		return 7 * f64(n)
	case .Months:
		return 28 * f64(n)
	case .Years:
		return 365 * f64(n)
	}
	return f64(n)
}

// the periods of length (n, unit) in a span of days, at most
@(private)
_span_periods :: proc "contextless" (days: f64, n: i64, unit: fin.TimeUnit) -> f64 {
	return days / max(_period_days(n, unit), 1)
}

// make_standard_cds: a tenor whose maturity is not after the trade date
@(private)
_standard_cds_bad :: proc(trade: Core_Date, tenor_n: i64, unit: fin.TimeUnit, rule: fin.DateGenerationRule) -> bool {
	if tenor_n < 1 || tenor_n > 1200 || _span_periods(_period_days(tenor_n, unit), 3, .Months) > SCHEDULE_MAX_PERIODS {return true}
	end := fin.cds_maturity_date(_date_in(trade), {int(tenor_n), unit}, rule)
	return !_date_lt(trade, _date_out(end))
}

// swap conventions the library cannot build schedules with
@(private)
_swap_conv_bad :: proc "contextless" (c: fin.SwapConventions) -> bool {
	return c.fixed_tenor.n < 1 || c.float_tenor.n < 1 || u64(c.settlement_days) > 10000 || u64(c.payment_lag) > 10000 || u64(c.fixing_days) > 10000 || u64(c.lookback_days) > 10000 || u64(c.lockout_days) > 10000
}

// a swap of tenor (n, unit) whose schedules would exceed SCHEDULE_MAX_PERIODS
// (or a tenor outside 1 ..= 1200 units)
@(private)
_swap_tenor_bad :: proc "contextless" (n: i64, unit: fin.TimeUnit, c: fin.SwapConventions) -> bool {
	if n < 1 || n > 1200 {return true}
	days := _period_days(n, unit)
	return _span_periods(days, i64(c.fixed_tenor.n), c.fixed_tenor.unit) > SCHEDULE_MAX_PERIODS || _span_periods(days, i64(c.float_tenor.n), c.float_tenor.unit) > SCHEDULE_MAX_PERIODS
}

// bootstrap_yield_curve_dated: quotes of tenors 1 to 1200 units (each swap
// quote builds a dated swap) under conventions it can build
@(private)
_dated_bootstrap_bad :: proc "contextless" (quotes: []fin.CurveQuote, conv: fin.SwapConventions) -> bool {
	if _swap_conv_bad(conv) {return true}
	for q in quotes {if _swap_tenor_bad(i64(q.tenor.n), q.tenor.unit, conv) {return true}}
	return false
}

// rows of different lengths (no rows: none)
@(private)
_uneven :: proc(rows: [][]f64) -> bool {
	for r in rows {if len(r) != len(rows[0]) {return true}}
	return false
}

// a long-format covariance frame (rolling_cov_matrix's layout) that
// extract_cov_matrix_row cannot read: missing or mistyped columns, or
// col_i / col_j naming no entry of cols
@(private)
_cov_long_bad :: proc(h: ^Core_Dataframe, cols: []string) -> bool {
	if h == nil {return true}
	want := [4]struct {
		name: string,
		type: w.ColumnType,
	}{{"row", .Int}, {"col_i", .String}, {"col_j", .String}, {"cov", .Float}}
	for c in want {
		i, ok := h.df.name_to_index[c.name]
		if !ok || h.df.columns[i].type != c.type {return true}
	}
	ci := w.column(&h.df, "col_i")
	cj := w.column(&h.df, "col_j")
	for r in 0 ..< h.df.rows {
		a, _ := w.column_at_string(ci, r)
		b, _ := w.column_at_string(cj, r)
		if !slice.contains(cols, a) || !slice.contains(cols, b) {return true}
	}
	return false
}

// a label of y that is not among classes
@(private)
_labels_missing :: proc "contextless" (y, classes: []f64) -> bool {
	outer: for v in y {
		for c in classes {if c == v {continue outer}}
		return true
	}
	return false
}

// a design of glm_design that does not belong to the fit
@(private)
_glm_design_bad :: proc(f: ^bay.Bayes_Glm, d: ^bay.Glm_Design) -> bool {
	m := &f.model
	if d.x.p != m.p || d.has_zi != (m.zi_p > 0) || d.has_aux != (m.aux_p > 0) {return true}
	if (d.has_zi && d.zi.p != m.zi_p) || (d.has_aux && d.aux.p != m.aux_p) {return true}
	nb := max(m.blocks, 1)
	if len(d.group_columns) * nb != len(m.terms) || len(d.smooth_columns) != len(m.smooths) {return true}
	for g, t in d.group_labels {if len(g) != m.terms[t * nb].n_groups {return true}}
	return false
}

// a design of mvreg_design that does not belong to the fit
@(private)
_mvreg_design_bad :: proc(f: ^bay.Bayes_Mvreg, d: ^bay.Mvreg_Design) -> bool {
	m := &f.model
	if len(d.responses) != m.r || (len(d.x) != 1 && len(d.x) != m.r) || len(d.group_columns) != m.n_user_terms {return true}
	for p, k in m.p {if d.x[k if len(d.x) > 1 else 0].p != p {return true}}
	for t in m.terms {if len(d.group_labels[t.user_term]) != t.n_groups {return true}}
	return false
}

// the series of baker_wurgler_sentiment: one length, at least a month
@(private)
_bw_bad :: proc "contextless" (d: bf.BW_Sentiment_Data) -> bool {
	n := len(d.cefd)
	for x in ([?][]f64{d.nipo, d.ripo, d.pdnd, d.s, d.indpro, d.consdur, d.consnon, d.consserv, d.employ, d.cpi, d.recess}) {if len(x) != n {return true}}
	return n == 0
}

// the quotes of the prospect-theory calibrations
@(private)
_prospect_quotes_bad :: proc "contextless" (quotes: []fin.VolSurfacePoint, types: []fin.OptionType, setup: bf.Prospect_Calibration_Setup, S, r: f64) -> bool {
	if len(quotes) == 0 || (types != nil && len(types) != len(quotes)) || setup.n_points < 0 || setup.n_points == 1 || !(S > 0) || !_all_finite({S, r}) {return true}
	for q in quotes {if !(q.strike > 0 && q.expiry > 0) || !_all_finite({q.strike, q.expiry}) {return true}}
	return false
}

// a phi whose impulse response the Hong-Stein moments cannot sum: not finite,
// or stationary with a root so close to 1 that it needs over 1e7 periods
@(private)
_hs_phi_bad :: proc(phi: f64, j: i64) -> bool {
	if !_all_finite({phi}) {return true}
	r := bf.hong_stein_ar_radius(phi, int(j))
	return r > 1 - 1e-6 && r < 1
}

// positive, increasing tenors, n of them, at least one and at most 1000 years
@(private)
_tenors_bad :: proc "contextless" (tenors: []f64, n: int) -> bool {
	if len(tenors) == 0 || len(tenors) != n {return true}
	prev := 0.0
	for t in tenors {
		if !(t > prev && t <= 1000) {return true}
		prev = t
	}
	return false
}

// n states without an SDF value each (or, where given, a probability each)
@(private)
_states_bad :: proc "contextless" (sdf: ^Finance_StochasticDiscountFactor, n: int, probabilities: []f64 = nil) -> bool {
	return n == 0 || len(sdf.value.values) != n || (probabilities != nil && len(probabilities) != n)
}

@(private)
_rows_finite :: proc "contextless" (rows: [][]f64) -> bool {
	for r in rows {if !_all_finite(r) {return false}}
	return true
}

// a covariance matrix whose variances are not all positive
@(private)
_cov_diag_bad :: proc "contextless" (cov: la.Matrix(f64)) -> bool {
	if cov.rows < 1 || cov.rows != cov.cols || !_all_finite(cov.data) {return true}
	for i in 0 ..< cov.rows {if !(cov.data[i * cov.cols + i] > 0) {return true}}
	return false
}

@(private)
_budgets_bad :: proc "contextless" (b: []f64) -> bool {
	total := 0.0
	for x in b {
		if !(x >= 0) {return true}
		total += x
	}
	return len(b) > 0 && !(total > 0 && total <= max(f64))
}

// constraints on n weights that are not finite, or that no portfolio meets:
// bounds on the weights that cannot add up to the budget of 1, a group with an
// asset twice, or one whose limits the bounds and the budget put out of reach. The library would return weights that break the limits.
@(private)
_constraints_bad :: proc(c: fin.PortfolioConstraints, n: i64) -> bool {
	if n < 1 || !_all_finite({c.max_weight, c.min_weight}) {return true}
	EPS :: 1e-9
	lo, hi := math.inf_f64(-1), math.inf_f64(1)
	if c.no_short_selling || c.min_weight_if_held {lo = 0}
	if c.min_weight > 0 && !c.min_weight_if_held {lo = c.min_weight}
	if c.max_weight > 0 {hi = c.max_weight}
	times :: proc "contextless" (k: int, x: f64) -> f64 {return 0 if k == 0 else f64(k) * x}
	if lo > hi || times(int(n), lo) > 1 + EPS || times(int(n), hi) < 1 - EPS {return true}
	if c.min_weight_if_held && c.min_weight > 0 {
		// the most assets that fit at the least weight must reach the budget
		k := min(f64(n), math.floor(1 / c.min_weight + EPS))
		if k < 1 || k * hi < 1 - EPS {return true}
	}
	if len(c.group_limits) == 0 {return false}
	seen := make([]int, n, context.temp_allocator)
	for g, j in c.group_limits {
		if !_all_finite({g.max_weight, g.min_weight}) {return true}
		k := 0
		for i in g.asset_indices {
			if i < 0 || i64(i) >= n {continue}
			if seen[i] == j + 1 {return true}
			seen[i] = j + 1
			k += 1
		}
		// the sums the bounds and the budget allow the group
		a := max(times(k, lo), 1 - times(int(n) - k, hi))
		b := min(times(k, hi), 1 - times(int(n) - k, lo))
		if g.max_weight > 0 {b = min(b, g.max_weight)}
		if g.min_weight != 0 {a = max(a, g.min_weight)}
		if a > b + EPS {return true}
	}
	return false
}

@(private)
_grid_ok :: proc "contextless" (n: i64) -> bool {return n >= 0 && n <= 1 << 24}

@(private)
_bond_bad :: proc "contextless" (maturity, issue, settlement: f64) -> bool {
	return !_all_finite({maturity, issue, settlement}) || maturity > 1000
}

@(private)
_heston_bad :: proc "contextless" (T, v0, kappa, theta, sigma, rho: f64) -> bool {
	return !_all_finite({v0, kappa, theta, sigma, rho}) || !(T > 0 && T <= 1000) || !(v0 >= 0 && theta >= 0 && v0 + theta > 0) || !(kappa >= 0 && sigma >= 0)
}

@(private)
_cdo_bad :: proc "contextless" (p: fin.CDO_Params) -> bool {
	for n in p.names {if !_all_finite({n.notional, n.lambda, n.recovery, n.rho}) {return true}}
	return !_all_finite({p.lambda, p.recovery, p.r, p.rho, p.maturity, p.payment_freq}) || p.maturity > 1000 || (p.payment_freq > 0 && p.payment_freq < 1.0 / 366) || p.N > 1 << 24
}

@(private)
_freq_bad :: proc "contextless" (maturity, freq: f64) -> bool {
	return !_all_finite({maturity, freq}) || maturity > 1000 || !(freq >= 1.0 / 366)
}

@(private)
_irs_bad :: proc "contextless" (s: fin.InterestRateSwap) -> bool {
	return !_all_finite({s.effective_date}) || _freq_bad(s.maturity - s.effective_date, s.payer_leg.payment_frequency) || _freq_bad(s.maturity, s.receiver_leg.payment_frequency)
}

// steps of a calendar or a tenor whose dates stay representable
@(private)
_date_steps_ok :: proc "contextless" (n: i64) -> bool {return n >= -100_000 && n <= 100_000}

// the quotes of the dated CDS bootstraps
@(private)
_cds_quotes_bad :: proc "contextless" (tenors: []fin.Period, quotes: []f64, recovery: f64, settlement: i64) -> bool {
	if len(tenors) == 0 || len(tenors) != len(quotes) || !_all_finite(quotes) || !(recovery < 1 && recovery > -max(f64)) || settlement < 0 || settlement > 10000 {return true}
	for t in tenors {if t.n < 1 || t.n > 1200 || _span_periods(_period_days(i64(t.n), t.unit), 3, .Months) > SCHEDULE_MAX_PERIODS {return true}}
	return false
}

@(private)
_dated_bond_bad :: proc "contextless" (b: fin.DatedBond) -> bool {
	return len(b.schedule.dates) < 2 || b.settlement_days < 0 || b.settlement_days > 10000
}


// any count negative or over 2^24
@(private)
_count_bad :: proc "contextless" (counts: ..i64) -> bool {
	for c in counts {if c < 0 || c > 1 << 24 {return true}}
	return false
}

// orders of a SARIMA(p,d,q)(P,D,Q)_s model the library cannot build: negative,
// d over 10000, more than 2^20 values lost to differencing, or more than 2000
// states (their covariance has the square of that)
@(private)
_arma_orders_bad :: proc "contextless" (p, d, q, P, D, Q, s: i64) -> bool {
	if _count_bad(p, d, q, P, D, Q, s) || d > 10000 || D > 10000 {return true}
	return d + D * s > 1 << 20 || max(p + P * s, q + Q * s + 1) > 2000
}

// variables of a causality test: none, or one twice
@(private)
_causality_bad :: proc "contextless" (v: []i64) -> bool {
	for a, i in v {for b in v[:i] {if a == b {return true}}}
	return len(v) == 0
}


// a count (trees, iterations, starts) over 2^24, more than any call finishes
@(private)
_over :: proc "contextless" (counts: ..i64) -> bool {
	for c in counts {if c > 1 << 24 {return true}}
	return false
}

// a count field of model parameters over 2^24
@(private)
_ml_counts_bad :: proc "contextless" (p: $P) -> bool {
	when intrinsics.type_has_field(P, "max_iter") {if p.max_iter > 1 << 24 {return true}}
	when intrinsics.type_has_field(P, "n_init") {if p.n_init > 1 << 24 {return true}}
	when intrinsics.type_has_field(P, "n_trees") {if p.n_trees > 1 << 24 {return true}}
	when intrinsics.type_has_field(P, "n_estimators") {if p.n_estimators > 1 << 24 {return true}}
	return false
}

// penalties of a cross-validated ridge or lasso: at least one, none negative
@(private)
_lambdas_bad :: proc "contextless" (lambdas: []f64) -> bool {
	for v in lambdas {if !(v >= 0) {return true}}
	return len(lambdas) == 0
}

// backtest paths of a combinatorial purged CV: 1 <= k < n groups, at most 2^20
// splits and 2^24 values
@(private)
_cpcv_paths_bad :: proc(n, k: i64) -> bool {
	if k < 1 || k >= n || n > 1 << 20 {return true}
	splits := wml.binomial(int(n), int(k))
	return splits > 1 << 20 || i64(splits) * k > 1 << 24
}


// a network of `layers` hidden layers over 1024, a weight matrix (rows x cols
// in pairs) over 2^28 values, or all hidden layers together over that
@(private)
_net_too_large :: proc(layers, hidden: i64, pairs: ..[2]i64) -> bool {
	if layers > 1024 {return true}
	for p in pairs {if !_fits(p[0], p[1]) {return true}}
	return !_fits(max(layers, 1), hidden, hidden)
}

// transformer blocks: 4 attention and 2 feed-forward matrices each
@(private)
_transformer_too_large :: proc(layers, d_model, d_ff: i64) -> bool {
	if !_fits(d_model, d_model) || !_fits(d_model, d_ff) {return true}
	return _net_too_large(layers, 1) || !_fits(layers, 4 * d_model * d_model + 2 * d_model * d_ff)
}

@(private)
_ca_too_large :: proc(c: wmlf.CAConfig) -> bool {
	if len(c.hidden) > 1024 || !_fits(i64(c.n_chars), i64(c.n_factors)) {return true}
	prev, total := i64(c.n_chars), i64(0)
	for h in c.hidden {
		if !_fits(prev, i64(h)) {return true}
		total += prev * i64(h)
		prev = i64(h)
	}
	return !_fits(prev, i64(c.n_factors)) || total > TENSOR_MAX_NUMEL
}

// every block's layers and bases: theta has input_size + horizon (generic),
// 2 (degree + 1) (trend) or about 2 harmonics * horizon (seasonality) columns
@(private)
_nbeats_too_large :: proc(input_size, horizon, blocks, layers, layer_size, seasonality_size, degree, harmonics: i64, interpretable: bool) -> bool {
	if blocks > 1024 || layers > 1024 || !_fits(input_size, 1) || !_fits(horizon, 1) {return true}
	window := input_size + horizon
	if !interpretable {return !_fits(layers * blocks, layer_size, layer_size) || !_fits(layer_size, window)}
	if !_fits(degree, 1) || !_fits(harmonics, horizon) {return true}
	for size in ([2]i64{layer_size, seasonality_size}) {
		if !_fits(layers, size, size) || !_fits(size, window) {return true}
	}
	p := harmonics * horizon / 2 + 2
	return !_fits(degree + 1, window) || !_fits(2 * (degree + 1), layer_size) || !_fits(p, window) || !_fits(4 * p, seasonality_size)
}

@(private)
_patchtst_too_large :: proc(input_size, horizon, patch_len, stride, d_model, d_ff, layers, channels: i64) -> bool {
	if !_fits(input_size, 1) || !_fits(channels, 1) || !_fits(d_model, 1) || stride <= 0 {return true}
	np := (input_size - patch_len) / stride + 2
	if !_fits(np, patch_len, input_size) || !_fits(np, d_model) || !_fits(np * d_model, horizon) || !_fits(patch_len, d_model) {return true}
	return _transformer_too_large(layers, d_model, d_ff)
}

// a column whose variance is 0, which has no correlation (NaN counts as
// uncorrelated)
@(private)
_constant_column :: proc(m: la.Matrix(f64)) -> bool {
	m := m
	cov := la.covariance(&m, context.temp_allocator)
	for i in 0 ..< cov.rows {if cov.data[i * cov.cols + i] <= 0 {return true}}
	return false
}

@(private)
_cql_differ :: proc(a, b: ^Ml_Finance_CQLNetwork) -> bool {
	x, y := a.value.fc1.weights.data, b.value.fc1.weights.data
	return x.rows != y.rows || x.cols != y.cols || a.value.fc2.weights.data.cols != b.value.fc2.weights.data.cols
}
