package capi

// Input checks the generated wrappers make before calling a procedure that
// would panic, assert or index out of bounds on bad input (see PRECHECKS in
// tools/capi_gen). Each returns true when the input must be rejected.

import "core:slice"
import ana "../wotan/analytics"
import bay "../wotan/bayes"
import fin "../wotan/finance"
import la "../wotan/linalg"

// does every name in cols name an Int or Float column of h?
@(private)
_numeric_columns :: proc(h: ^Core_Dataframe, cols: []string) -> bool {
	if h == nil {return false}
	for c in cols {
		i, ok := h.df.name_to_index[c]
		if !ok {return false}
		#partial switch h.df.columns[i].type {
		case .Int, .Float:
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
	return q < 1 || n - q <= q + 1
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
	if len(y1) < 1 {return true}
	for s in y1 {if len(s) != len(y0) {return true}}
	return len(y0) <= len(y1) + int(trend) + 2
}

// seasonal_decompose: two full periods of finite values (positive for the
// multiplicative model)
@(private)
_decompose_bad :: proc "contextless" (x: []f64, period: i64, multiplicative: bool) -> bool {
	if period < 2 || i64(len(x)) < 2 * period {return true}
	for v in x {if !(v - v == 0) || (multiplicative && !(v > 0)) {return true}}
	return false
}

// stl_decompose: two full periods; the window lengths given (> 0) odd and >= 3
@(private)
_stl_bad :: proc "contextless" (n: int, period, seasonal, trend, low_pass: i64) -> bool {
	if period < 2 || i64(n) < 2 * period {return true}
	for w in ([3]i64{seasonal, trend, low_pass}) {if w > 0 && (w < 3 || w % 2 == 0) {return true}}
	return false
}

// Holt-Winters: a damped trend needs a trend, a season period >= 2, two full
// seasons (at least 4 values), positive values for multiplicative seasonality
@(private)
_hw_bad :: proc "contextless" (y: []f64, trend: Analytics_HWTrend, damped: i32, seasonal: Analytics_HWSeasonal, period: i64) -> bool {
	if damped != 0 && trend == .None {return true}
	if seasonal != .None && period < 2 {return true}
	m := period if seasonal != .None else 0
	if i64(len(y)) < max(2 * m, 4) {return true}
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
	if X.rows != n || k < 1 || p < 0 || d < 0 || q < 0 || d >= i64(n) {return true}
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
	return q < 1 || exog_rows != i64(n) || i64(n) <= exog_cols + 1 + q
}

// VAR(p) with k variables: k >= 1, p >= 0 and more than 1 + k p observations
// after the presample rows (p for var_fit, max_lags for var_select_order)
@(private)
_var_bad :: proc "contextless" (rows, cols, p, presample: i64) -> bool {
	return cols < 1 || p < 0 || p > rows || rows - presample <= 1 + cols * p
}
