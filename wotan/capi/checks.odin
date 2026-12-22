package capi

// Input checks the generated wrappers make before calling a procedure that
// would panic, assert or index out of bounds on bad input (see PRECHECKS in
// tools/capi_gen). Each returns true when the input must be rejected.

import bay "../bayes"
import fin "../finance"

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
