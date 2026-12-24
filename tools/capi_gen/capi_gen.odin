package capi_gen

// The generator of wotan's C interface. It does two things:
//
// 1. For each package in PACKAGES it reads the package's source with Odin's
//    own parser and writes capi/gen_<package>.odin: an exported C
//    wrapper for every public procedure whose signature has a C form (see
//    _param_kind and _result_kind), with mirror structs and enums for the
//    types they use.
// 2. It reads every file of capi, the hand-written ones and the
//    generated ones, and writes the C header capi/wotan.h from the
//    exported procedures, types and constants, with their comments.
//
// Run it from the repository root after changing capi or a wrapped
// package:   odin run tools/capi_gen/cmd
// generate(write = false) only checks that the files are current.

import "core:fmt"
import "core:math"
import "core:odin/ast"
import "core:odin/parser"
import "core:odin/tokenizer"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"

// The packages whose procedures are wrapped. Add a package here once its
// procedures validate their input (an assert or a failed bounds check inside
// a wrapped procedure ends the calling process).
Wrapped_Package :: struct {
	name:   string, // of the generated file and in EXCLUDE etc.; the directory under wotan/ unless dir is set
	prefix: string, // of the C names: wotan_<prefix>_...
	dir:    string, // the directory under wotan/ when it differs from name
}
// in dependency order: a package may use enums of the packages before it
// (ml uses optimize's OptimizerType); the header keeps this order
PACKAGES := []Wrapped_Package{{"finance", "finance", ""}, {"analytics", "analytics", ""}, {"bayes", "bayes", ""}, {"optimize", "optimize", ""}, {"linalg", "linalg", ""}, {"stats", "stats", ""}, {"ml", "ml", "analytics/ML"}}

// Procedures left out although their signature has a C form
// (package.procedure); hand-written in capi instead
EXCLUDE := []string {
	"ml.dt_build_node", // one recursion step of dt_fit: grows a tree in place from row indices
	"bayes.sample",
	// LINPACK-style kernels that factor in place (a []bool output, packed
	// layouts); qr_decompose and cholesky cover them
	"linalg.chol_factor_semidefinite",
	"linalg.qr_factor",
	"linalg.band_chol_factor",
	"linalg.tile_for_matmul", // internal: the tile size of the build
	// panics on collinear series (S_kk not positive definite), which only the
	// test itself finds
	"analytics.johansen_test",
	// panics on a file without a Date column; try_load_market_data reports it
	"finance.load_market_data",
}

// Slice parameters a wrapped procedure writes (package.procedure.parameter).
// They are named out_<name> in C, which makes them non-const in the header.
// Slice parameters whose Odin name starts with out are found without this.
OUTPUT_PARAMS := []string {
	"stats.chi_square_contingency.expected",
	// the start, overwritten with the minimiser
	"optimize.lbfgs_minimize.x",
	"optimize.newton_minimize.x",
	"optimize.newton_maximize.x",
	"stats.log_integrate_breaks.breaks",
	// factored in place
	"linalg.cholesky_try.A",
	"linalg.chol_factor.a",
	"linalg.lu_factor.a",
	"linalg.lu_factor.piv",
	"linalg.gauss_jordan_inverse.a",
	"linalg.gauss_jordan_inverse.inv",
}

// Checks a wrapper makes before the call, for procedures that panic or
// assert on bad input (which would end the calling process). The condition
// is Odin over the wrapper's C parameters: scalars by their C name (i64 for
// int), slices as a_<name>, flat structs as <name>_<field>, a DataFrame as
// the handle. True means the input is rejected with Invalid_Argument.
Precheck :: struct {
	proc_: string, // package.procedure
	bad:   string,
	msg:   string,
}
PRECHECKS := []Precheck {
	{"linalg.back_subst_upper_simd", "_tri_bad(U_rows, U_cols, y_len)", "needs a square U and y of its size"},
	{"linalg.backward_substitute_simd", "_tri_bad(L_rows, L_cols, z_len)", "needs a square L and z of its size"},
	{"linalg.forward_substitute_simd", "_tri_bad(L_rows, L_cols, b_len)", "needs a square L and b of its size"},
	{"linalg.forward_subst_unit_lower_simd", "_tri_bad(L_rows, L_cols, b_len)", "needs a square L and b of its size"},
	{"linalg.upper_tri_solve", "R_rows < b_len || R_cols < b_len", "R needs at least len(b) rows and columns"},
	{"linalg.cond2_sym", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.rcond2_sym", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.eigh", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.jacobi_eigen_symmetric", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.lu_decompose", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.lu_det", "_sq_bad(LU_rows, LU_cols)", "LU must be square and non-empty"},
	{"linalg.lu_extract_LU", "_sq_bad(LU_rows, LU_cols)", "LU must be square and non-empty"},
	{"linalg.mat_inverse_lu", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.matrix_inverse", "_sq_bad(A_rows, A_cols)", "A must be square and non-empty"},
	{"linalg.rcond1", "_sq_bad(A_rows, A_cols) || Ainv_rows != A_rows || Ainv_cols != A_cols", "A and Ainv must be square, non-empty and of the same size"},
	{"linalg.spd_inverse", "_spd_bad(a_A)", "A must be square and positive definite"},
	{"linalg.solve_spd_cholesky", "b_len != A_rows || _spd_bad(a_A)", "A must be square and positive definite, b of its size"},
	{"linalg.lu_solve", "_sq_bad(LU_rows, LU_cols) || b_len != LU_rows || _piv_bad(a_piv, LU_rows)", "needs a square LU, b of its size and its pivots from lu_decompose"},
	{"linalg.lu_solve_simd", "_sq_bad(LU_rows, LU_cols) || b_len != LU_rows || _piv_bad(a_piv, LU_rows)", "needs a square LU, b of its size and its pivots from lu_decompose"},
	{"linalg.apply_pivots_vec", "_piv_bad(a_piv, b_len)", "needs one pivot per value of b, each an index of b"},
	{"linalg.lu_factor", "n < 1 || out_a_len < n * n || out_piv_len < n", "needs n >= 1, n * n values in out_a and n in out_piv"},
	{"linalg.gauss_jordan_inverse", "n < 1 || out_a_len < n * n || out_inv_len < n * n", "needs n >= 1 and n * n values in out_a and out_inv"},
	{"linalg.covariance", "X_rows < 2", "X needs at least 2 rows"},
	{"linalg.correlation", "X_rows < 2", "X needs at least 2 rows"},
	{"linalg.dot", "a_len != b_len", "a and b differ in length"},
	{"linalg.dot_simd", "a_len != b_len", "a and b differ in length"},
	{"linalg.matvec_dyn", "x_len != m_cols", "x needs one value per column of m"},
	{"linalg.matvec_dyn_simd", "x_len != m_cols", "x needs one value per column of m"},
	{"linalg.xty", "y_len != X_rows", "y needs one value per row of X"},
	{"analytics.engle_granger", "_eg_bad(a_y0, a_y1, trend)", "y1 needs at least one series, each as long as y0, and y0 more values than the regressors plus 2"},
	{"analytics.seasonal_decompose", "_decompose_bad(a_x, period, model == .Multiplicative)", "needs period >= 2 and two full periods of finite values (positive for the multiplicative model)"},
	{"analytics.stl_decompose", "_stl_bad(len(a_x), params_period, params_seasonal, params_trend, params_low_pass)", "needs period >= 2, two full periods, and odd windows >= 3 where given"},
	{"analytics.garch_fit", "p < 0 || q < 0 || p + q < 1", "needs p, q >= 0 and p + q >= 1"},
	{"analytics.create_garch_volatility", "p < 0 || q < 0 || p + q < 1", "needs p, q >= 0 and p + q >= 1"},
	{"analytics.holt_winters_filter", "_hw_bad(a_y, spec_trend, spec_damped, spec_seasonal, spec_period)", "needs two full seasons (at least 4 values), period >= 2 for a season, a trend to damp, positive values for multiplicative seasonality"},
	{"analytics.holt_winters_fit", "_hw_bad(a_y, spec_trend, spec_damped, spec_seasonal, spec_period)", "needs two full seasons (at least 4 values), period >= 2 for a season, a trend to damp, positive values for multiplicative seasonality"},
	{"finance.build_lv_surface_from_heston", "num_strikes < 3 || num_expiries < 3 || !(0 < strike_lo && strike_lo < strike_hi) || !(2 * max_expiry / f64(num_expiries) > 1.0 / 365)", "needs at least 3 strikes and 3 expiries, 0 < strike_lo < strike_hi, and max_expiry > num_expiries / 730"},
	{"finance.factor_analysis", "_return_rows_bad(a_data)", "need at least 2 rows (observations) of equal length, no variable constant"},
	{"finance.decompose_risk", "_return_rows_bad(a_returns_data)", "need at least 2 rows (observations) of equal length, no asset constant"},
	{"optimize.lr_step_decay", "step_size < 1", "step_size must be positive"},
	{"optimize.lr_linear_decay", "total_steps <= warmup_steps", "total_steps must exceed warmup_steps"},
	{"optimize.lr_cosine", "total_steps <= warmup_steps", "total_steps must exceed warmup_steps"},
	{"stats.log_integrate_breaks", "len(a_out_breaks) < w_stats.INTEGRATION_BREAKS", "out_breaks needs at least 128 values (stats.INTEGRATION_BREAKS)"},
	{"finance.generate_fbm_path", "!(H > 0 && H < 1)", "H must be in (0, 1)"},
	{"finance.portfolio_return", "len(a_weights) != len(a_expected_returns)", "weights and expected_returns differ in length"},
	{"finance.rbergomi_mc_call", "!(params_H > 0 && params_H < 1) || n_steps < 1 || n_paths < 1", "need 0 < params.H < 1, n_steps >= 1 and n_paths >= 1"},
	{"finance.rbergomi_mc_calls", "!(params_H > 0 && params_H < 1) || n_steps < 1 || n_paths < 1", "need 0 < params.H < 1, n_steps >= 1 and n_paths >= 1"},
	{"analytics.arch_lm_test", "_arch_lags_bad(len(a_resid), nlags)", "need nlags >= 1 (or enough data for the default) and more than 2 * nlags + 1 observations"},
	{"analytics.hp_filter", "len(a_x) < 3", "need at least 3 observations"},
	{"analytics.mackinnon_critical_values", "n_vars < 1 || n_vars > 12", "n_vars must be 1 to 12"},
	{"analytics.mackinnon_pvalue", "n_vars < 1 || n_vars > 6", "n_vars must be 1 to 6"},
	{"analytics.phillips_perron_test", "trend == .ConstantTrendSq || len(a_y) - 1 <= 3 + int(trend)", "trend must be None, Constant or ConstantTrend, and y longer than 4 + trend terms"},
	{"analytics.rolling_corr_matrix", "!_numeric_columns(df, a_cols) || window < 0", "cols must name Int or Float columns of df, window >= 0"},
	{"analytics.rolling_var_matrix", "!_numeric_columns(df, a_cols) || window < 0", "cols must name Int or Float columns of df, window >= 0"},
	{"analytics.rolling_cov_matrix", "!_numeric_columns(df, a_cols) || window < 0", "cols must name Int or Float columns of df, window >= 0"},
	{"analytics.log_returns", "_series_layout_bad(len(a_prices), n_series)", "need n_series >= 1 and len(prices) a positive multiple of it"},
	{"analytics.simple_returns", "_series_layout_bad(len(a_prices), n_series)", "need n_series >= 1 and len(prices) a positive multiple of it"},
	{"analytics.kalman_loglik_scalar", "_kalman_bad(N, a_F, a_Q, a_P0, a_H, a_R, a_x0)", "need N >= 1, F, Q, P0 of N * N values, H and x0 of N, R of 1"},
	{"analytics.kalman_filter_last_scalar", "_kalman_bad(N, a_F, a_Q, a_P0, a_H, a_R, a_x0)", "need N >= 1, F, Q, P0 of N * N values, H and x0 of N, R of 1"},
	{"analytics.kalman_filter_residuals", "_kalman_bad(N, a_F, a_Q, a_P0, a_H, a_R, a_x0)", "need N >= 1, F, Q, P0 of N * N values, H and x0 of N, R of 1"},
	{"finance.extract_market_factor", "_return_rows_bad(a_returns_data)", "need at least 2 rows (observations) of equal length, no asset constant"},
	{"finance.get_local_vol", "_lv_bad(lv.value)", "the surface needs at least 2 strikes and 2 expiries and arrays of those sizes"},
	{"finance.lv_mc_barrier_option", "_lv_bad(lv.value) || n_paths < 1 || n_steps < 1", "need a surface of at least 2 x 2, n_paths >= 1 and n_steps >= 1"},
	{"finance.mc_generate_heston_paths", "n_paths < 1 || n_steps < 1 || i64(len(a_norm_data)) < 2 * n_paths * n_steps", "need n_paths, n_steps >= 1 and 2 * n_paths * n_steps normal draws"},
	{"finance.mc_generate_mjd_paths", "n_paths < 1 || n_steps < 1 || i64(len(a_norm_data)) < 2 * n_paths * n_steps || i64(len(a_unif_data)) < n_paths * n_steps", "need n_paths, n_steps >= 1, 2 * n_paths * n_steps normal and n_paths * n_steps uniform draws"},
	{"finance.mc_compute_asian_average", "_path_bad(len(a_S_paths), path, n_steps)", "path is not a row of S_paths (rows of n_steps + 1 prices)"},
	{"finance.mc_compute_asian_average_to_step", "_path_bad(len(a_S_paths), path, n_steps) || step < 0 || step > n_steps", "path is not a row of S_paths (rows of n_steps + 1 prices) or step is out of range"},
	{"finance.mc_check_barrier_breached", "_path_bad(len(a_S_paths), path, n_steps)", "path is not a row of S_paths (rows of n_steps + 1 prices)"},
	{"finance.mc_check_double_barrier_breached", "_path_bad(len(a_S_paths), path, n_steps)", "path is not a row of S_paths (rows of n_steps + 1 prices)"},
	{"finance.mc_compute_lookback_max", "_path_bad(len(a_S_paths), path, n_steps)", "path is not a row of S_paths (rows of n_steps + 1 prices)"},
	{"finance.mc_compute_lookback_min", "_path_bad(len(a_S_paths), path, n_steps)", "path is not a row of S_paths (rows of n_steps + 1 prices)"},
	{"analytics.arimax_fit", "_arimax_bad(a_y, a_X, p, d, q)", "X needs one row per observation and at least one column, p, d, q >= 0, more than p + q + columns + 2 observations after differencing, and no column of X constant after differencing"},
	{"analytics.arimax_loglik", "_arimax_bad(a_y, a_X, i64(len(a_phi)), d, i64(len(a_theta))) || len(a_beta) != a_X.cols", "X needs one row per observation and at least one column, one beta per column, d >= 0, enough observations after differencing and no column of X constant after differencing"},
	{"analytics.breusch_godfrey_test", "_bg_bad(len(a_resid), exog_rows, exog_cols, nlags)", "exog needs one row per residual, at least one lag, and more residuals than columns + 1 + lags"},
	{"analytics.breusch_pagan_test", "exog_het_rows != i64(len(a_resid)) || len(a_resid) < 1", "exog_het needs one row per residual"},
	{"analytics.white_test", "exog_rows != i64(len(a_resid)) || exog_cols < 2", "exog needs one row per residual, a constant and at least one regressor"},
	{"analytics.var_fit", "_var_bad(Y_rows, Y_cols, p, p)", "need at least one column, p >= 0 and more than 1 + columns * p rows after the first p"},
	{"analytics.var_select_order", "_var_bad(Y_rows, Y_cols, max_lags, max_lags)", "need at least one column, max_lags >= 0 and more than 1 + columns * max_lags rows after the first max_lags"},
	{"finance.bl_optimal_weights", "_tri_bad(cov_rows, cov_cols, i64(len(a_mu))) || _spd_bad(a_cov)", "cov must be n x n for the n values of mu, and positive definite"},
	{"finance.black_litterman", "_bl_bad(a_cov, a_P, a_prior, a_Q, tau, a_omega, omega != nil, a_confidences)", "need cov n x n, P k x n (k >= 1), n prior values, k Q values, omega k x k and k confidences where given, and P tau cov P^T + omega positive definite"},
	{"finance.constrained_max_sharpe_portfolio", "_tri_bad(cov_rows, cov_cols, i64(len(a_returns)))", "cov must be n x n for the n returns"},
	{"finance.constrained_mean_variance_portfolio", "_tri_bad(cov_rows, cov_cols, i64(len(a_returns)))", "cov must be n x n for the n returns"},
	{"finance.constrained_risk_aversion_portfolio", "_tri_bad(cov_rows, cov_cols, i64(len(a_returns)))", "cov must be n x n for the n returns"},
	{"finance.covariance_matrix", "returns_data_rows < 2", "need at least 2 rows (observations)"},
	{"finance.cvar_gradient", "returns_data_cols != i64(len(a_weights))", "returns_data needs one column per weight"},
	{"finance.fbm_cholesky", "!(H > 0 && H < 1)", "H must be in (0, 1)"},
	{"finance.max_sharpe_portfolio", "_tri_bad(cov_matrix_rows, cov_matrix_cols, i64(len(a_expected_returns))) || _spd_bad(a_cov_matrix)", "cov_matrix must be n x n for the n expected returns, and positive definite"},
	{"finance.min_cvar_portfolio", "!(confidence > 0 && confidence < 1)", "confidence must be in (0, 1)"},
	{"finance.min_variance_portfolio", "_spd_bad(a_cov_matrix)", "cov_matrix must be square and positive definite"},
	{"finance.negative_sharpe", "_tri_bad(cov_rows, cov_cols, i64(len(a_weights))) || len(a_returns) != len(a_weights)", "cov must be n x n for the n weights, and returns as long as weights"},
	{"finance.negative_sharpe_gradient", "_tri_bad(cov_rows, cov_cols, i64(len(a_weights))) || len(a_returns) != len(a_weights)", "cov must be n x n for the n weights, and returns as long as weights"},
	{"finance.portfolio_returns", "returns_data_cols != i64(len(a_weights))", "returns_data needs one column per weight"},
	{"finance.portfolio_variance", "_tri_bad(cov_rows, cov_cols, i64(len(a_weights)))", "cov must be n x n for the n weights"},
	{"finance.portfolio_variance_gradient", "_tri_bad(cov_rows, cov_cols, i64(len(a_weights)))", "cov must be n x n for the n weights"},
	{"finance.portfolio_volatility", "_tri_bad(cov_matrix_rows, cov_matrix_cols, i64(len(a_weights)))", "cov_matrix must be n x n for the n weights"},
	{"finance.rbergomi_covariance", "!(H > 0 && H < 1) || n_steps < 1", "need 0 < H < 1 and n_steps >= 1"},
	{"finance.risk_aversion_portfolio", "!(gamma > 0) || _tri_bad(cov_matrix_rows, cov_matrix_cols, i64(len(a_expected_returns))) || _spd_bad(a_cov_matrix)", "need gamma > 0 and cov_matrix n x n for the n expected returns, and positive definite"},
	{"finance.risk_contributions", "_tri_bad(cov_matrix_rows, cov_matrix_cols, i64(len(a_weights)))", "cov_matrix must be n x n for the n weights"},
	{"finance.risk_decomposition", "_tri_bad(cov_rows, cov_cols, i64(len(a_weights)))", "cov must be n x n for the n weights"},
	{"analytics.ewm_cov_matrix", "!_numeric_columns(df, a_cols) || !(alpha > 0 && alpha <= 1)", "cols must name Int or Float columns of df, 0 < alpha <= 1"},
	{"ml.logistic_fit", "_ml_logistic_fit_bad(X_rows, a_y, a_sample_weight, params_C)", "need one y (and sample weight) per row, at least one row, labels 0 or 1 and C > 0"},
	{"ml.svm_fit_linear", "_ml_svm_fit_bad(X_in_rows, a_y_in, a_sample_weight)", "need one y (and sample weight) per row, at least one row and labels -1 or +1"},
	{"ml.kernel_svm_fit", "_ml_svm_fit_bad(X_in_rows, a_y_in, a_sample_weight)", "need one y (and sample weight) per row, at least one row and labels -1 or +1"},
	{"ml.svr_fit", "i64(len(a_y_in)) != X_in_rows || X_in_rows == 0 || _ml_weights_bad(a_sample_weight, len(a_y_in))", "need one y (and sample weight) per row and at least one row"},
	{"ml.mlp_fit", "_ml_mlp_fit_bad(X_in_rows, a_y_in, a_params)", "need one y per row, at least one row, hidden layers of at least one unit, and room for the validation rows"},
	{"ml.ovr_logistic_fit", "i64(len(a_y)) != X_rows || X_rows == 0 || !(params_C > 0)", "need one y per row, at least one row and C > 0"},
	{"ml.ovr_linear_svm_fit", "i64(len(a_y)) != X_rows || X_rows == 0", "need one y per row and at least one row"},
	{"ml.ovr_kernel_svm_fit", "i64(len(a_y)) != X_rows || X_rows == 0", "need one y per row and at least one row"},
	{"ml.cv_subset", "_idx_bad(transmute([]int)a_idx, min(X_rows, i64(len(a_y))))", "every idx must name a row of X and y"},
	{"ml.cv_block_starts", "k < 1 || k > n", "need 1 <= k <= n"},
	{"ml.cv_cpcv_paths", "n_test_groups < 1 || n_test_groups >= n_groups", "need 1 <= n_test_groups < n_groups"},
	{"ml.cv_cpcv_path", "_cpcv_path_bad(a_split_values, transmute([]int)a_paths, n_groups, path)", "split_values need equal lengths n, 1 <= n_groups <= n, and path a row of paths naming splits"},
	{"ml.dt_fit", "_ml_tree_fit_bad(X_rows, a_y, a_sample_weight, params_criterion == .MSE, params_class_weight != .None)", "need one y (and sample weight) per row, at least one row, labels without NaN for Gini/Entropy and class_weight only with them; weights >= 0, finite, not all 0"},
	{"ml.dt_predict", "_ml_tree_cols_bad(&tree.value, X_cols)", "X has fewer columns than the tree splits on"},
	{"ml.dt_predict_batch", "_ml_tree_cols_bad(&tree.value, X_cols)", "X has fewer columns than the tree splits on"},
	{"ml.dt_predict_proba", "len(tree.value.classes) == 0 || _ml_tree_cols_bad(&tree.value, X_cols)", "needs a classification tree and X with the columns the tree splits on"},
	{"ml.dt_predict_single", "sample_idx < 0 || sample_idx >= X_rows || _ml_tree_cols_bad(&tree.value, X_cols)", "sample_idx must be a row of X, X with the columns the tree splits on"},
	{"ml.gls_fit", "i64(len(a_y)) != X_rows || Omega_rows != X_rows || Omega_cols != X_rows || _spd_bad(a_Omega)", "need one y per row and Omega n x n positive definite"},
	{"ml.gls_fit_kron", "i64(len(a_y)) != X_rows || _sq_bad(Omega_A_rows, Omega_A_cols) || _sq_bad(Omega_B_rows, Omega_B_cols) || Omega_A_rows * Omega_B_rows != X_rows || _spd_bad(a_Omega_A) || _spd_bad(a_Omega_B)", "need one y per row, Omega_A and Omega_B square, positive definite, rows(A) * rows(B) = rows(X)"},
	{"ml.gmm_score_samples", "X_cols != i64(g.value.n_features)", "X needs the fitted number of columns"},
	{"ml.gmm_score", "X_cols != i64(g.value.n_features)", "X needs the fitted number of columns"},
	{"ml.gmm_predict_proba", "X_cols != i64(g.value.n_features)", "X needs the fitted number of columns"},
	{"ml.gmm_predict", "X_cols != i64(g.value.n_features)", "X needs the fitted number of columns"},
	{"ml.gmm_bic", "X_cols != i64(g.value.n_features)", "X needs the fitted number of columns"},
	{"ml.gmm_aic", "X_cols != i64(g.value.n_features)", "X needs the fitted number of columns"},
	{"ml.gmm_sample", "n < 0", "n must be >= 0"},
	{"ml.gb_fit", "_ml_gb_fit_bad(X_rows, a_y, a_sample_weight, params_loss == .Log_Loss, params_n_iter_no_change, params_validation_fraction)", "need one y (and sample weight) per row, at least one row, two classes without NaN for Log_Loss, and room for the validation rows"},
	{"ml.gb_predict", "_ml_gb_cols_bad(&model.value, X_cols)", "X has fewer columns than the trees split on"},
	{"ml.gb_decision_function", "model.value.loss != .Log_Loss || _ml_gb_cols_bad(&model.value, X_cols)", "needs a Log_Loss model and X with the columns the trees split on"},
	{"ml.gb_predict_proba", "model.value.loss != .Log_Loss || _ml_gb_cols_bad(&model.value, X_cols)", "needs a Log_Loss model and X with the columns the trees split on"},
	{"ml.km_fit", "a_params.n_clusters < 1 || i64(a_params.n_clusters) > X_rows || X_cols == 0 || (len(a_params.init_centers) != 0 && i64(len(a_params.init_centers)) != i64(a_params.n_clusters) * X_cols)", "need 1 <= n_clusters <= rows, at least one column, init_centers n_clusters x cols"},
	{"ml.km_predict", "X_cols != i64(model.value.centroids.cols)", "X needs the fitted number of columns"},
	{"ml.knn_fit", "i64(len(a_y)) != X_rows || params_k < 1", "need one y per row and k >= 1"},
	{"ml.knn_predict", "model.value.X_train.rows > 0 && X_cols != i64(model.value.X_train.cols)", "X needs the fitted number of columns"},
	{"ml.knn_predict_proba", "model.value.X_train.rows == 0 || X_cols != i64(model.value.X_train.cols)", "needs a fitted model and X with its number of columns"},
	{"ml.lasso_fit", "i64(len(a_y)) != X_rows || !(lambda >= 0)", "need one y per row and lambda >= 0"},
	{"ml.elastic_net_fit", "i64(len(a_y)) != X_rows || !(lambda >= 0) || !(l1_ratio >= 0 && l1_ratio <= 1)", "need one y per row, lambda >= 0, 0 <= l1_ratio <= 1"},
	{"ml.logistic_predict_proba", "X_cols != i64(len(model.value.weights))", "X needs the fitted number of columns"},
	{"ml.logistic_predict", "X_cols != i64(len(model.value.weights))", "X needs the fitted number of columns"},
	{"ml.mlp_predict", "model.value.n_layers > 0 && X_cols != i64(model.value.weights[0].rows)", "X needs the fitted number of columns"},
	{"ml.subset_matrix", "_idx_bad(transmute([]int)a_indices, X_rows)", "every index must name a row of X"},
	{"ml.subset_slice", "_idx_bad(transmute([]int)a_indices, i64(len(a_y)))", "every index must name an element of y"},
	{"ml.holdout_split", "_holdout_bad(n, fraction) || (stratify != 0 && i64(len(a_y)) != n)", "need 0 < fraction < 1 leaving rows on both sides, and y of length n to stratify"},
	{"ml.ovr_predict", "_ml_ovr_cols_bad(&model.value, X_cols)", "X needs the fitted number of columns"},
	{"ml.gnb_fit", "i64(len(a_y)) != X_rows || X_rows == 0", "need one y per row and at least one row"},
	{"ml.gnb_predict", "X_cols != i64(model.value.theta.cols)", "X needs the fitted number of columns"},
	{"ml.gnb_predict_proba", "X_cols != i64(model.value.theta.cols)", "X needs the fitted number of columns"},
	{"ml.ols_xty", "i64(len(a_y)) != X_rows", "need one y per row"},
	{"ml.ols_fit", "i64(len(a_y)) != X_rows", "need one y per row"},
	{"ml.ols_fit_full", "i64(len(a_y)) != X_rows", "need one y per row"},
	{"ml.ols_fit_robust", "i64(len(a_y)) != X_rows || _ml_robust_bad(a_spec, X_rows, X_cols)", "need one y per row, more rows than columns, a robust covariance type (Cluster: one group per row, two or more groups)"},
	{"ml.ols_set_robust_cov", "i64(len(res.value.beta)) != X_cols || i64(len(res.value.residuals)) != X_rows || _ml_robust_bad(a_spec, X_rows, X_cols)", "res must be fitted on X; more rows than columns, a robust covariance type (Cluster: one group per row, two or more groups)"},
	{"ml.pcr_fit", "X_rows < 2 || i64(len(a_y)) != X_rows", "need at least 2 rows and one y per row"},
	{"ml.pcr_predict", "X_cols != i64(len(model.value.means))", "X needs the fitted number of columns"},
	{"ml.pipeline_fit", "_ml_pipeline_fit_bad(&pipe.value, X_rows, a_y, a_sample_weight)", "needs a model, one y per row and at least one row, sample weights only for models taking them, and the model's own conditions (labels 0/1 for Logistic, -1/+1 for SVMs, k >= 1, lambda >= 0, ...)"},
	{"ml.pipeline_predict", "_ml_pipeline_bad(&pipe.value, X_cols)", "needs a fitted pipeline and X with the fitted number of columns"},
	{"ml.rf_fit", "_ml_tree_fit_bad(X_rows, a_y, a_sample_weight, params_criterion == .MSE, params_class_weight != .None)", "need one y (and sample weight) per row, at least one row, labels without NaN for Gini/Entropy and class_weight only with them; weights >= 0, finite, not all 0"},
	{"ml.rf_predict", "_ml_forest_cols_bad(&forest.value, X_cols)", "X has fewer columns than the trees split on"},
	{"ml.rf_predict_proba", "len(forest.value.classes) == 0 || _ml_forest_cols_bad(&forest.value, X_cols)", "needs a classification forest and X with the columns the trees split on"},
	{"ml.ridge_fit", "i64(len(a_y)) != X_rows || !(lambda >= 0)", "need one y per row and lambda >= 0"},
	{"ml.standard_scaler_fit", "X_rows == 0", "need at least one row"},
	{"ml.standard_scaler_transform", "X_cols != i64(scaler.value.n_features)", "X needs the fitted number of columns"},
	{"ml.standard_scaler_inverse_transform", "X_cols != i64(scaler.value.n_features)", "X needs the fitted number of columns"},
	{"ml.minmax_scaler_fit", "X_rows == 0", "need at least one row"},
	{"ml.minmax_scaler_transform", "X_cols != i64(scaler.value.n_features)", "X needs the fitted number of columns"},
	{"ml.minmax_scaler_inverse_transform", "X_cols != i64(scaler.value.n_features)", "X needs the fitted number of columns"},
	{"ml.robust_scaler_fit", "X_rows == 0 || !(0 <= quantile_range[0] && quantile_range[0] <= quantile_range[1] && quantile_range[1] <= 100)", "need at least one row and 0 <= q_lo <= q_hi <= 100"},
	{"ml.robust_scaler_transform", "X_cols != i64(s.value.n_features)", "X needs the fitted number of columns"},
	{"ml.robust_scaler_inverse_transform", "X_cols != i64(s.value.n_features)", "X needs the fitted number of columns"},
	{"ml.svm_predict_linear", "X_cols != i64(len(model.value.weights))", "X needs the fitted number of columns"},
	{"ml.kernel_svm_predict", "_ml_sv_cols_bad(model.value.sv_data, len(model.value.support_vectors), X_cols)", "X needs the fitted number of columns"},
	{"ml.svr_predict", "_ml_sv_cols_bad(model.value.sv_data, len(model.value.support_vectors), X_cols)", "X needs the fitted number of columns"},
	{"ml.tree_compute_metrics", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.wls_fit", "i64(len(a_y)) != X_rows || _ml_wls_weights_bad(a_weights, len(a_y))", "need one y and one positive weight per row"},
	{"ml.metrics_mse", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_mae", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_rmse", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_r2", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_mape", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_explained_variance", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_accuracy", "len(a_y_true) != len(a_y_pred) || (len(a_sample_weight) != 0 && len(a_sample_weight) != len(a_y_true))", "y_true, y_pred (and sample_weight) need equal lengths"},
	{"ml.metrics_precision", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_recall", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_f1", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.metrics_roc_auc", "len(a_y_true) != len(a_scores) || _any_nan(a_scores)", "y_true and scores need equal lengths, scores without NaN"},
	{"ml.metrics_roc_curve", "len(a_y_true) != len(a_scores) || _any_nan(a_scores)", "y_true and scores need equal lengths, scores without NaN"},
	{"ml.metrics_average_precision", "len(a_y_true) != len(a_scores) || _any_nan(a_scores)", "y_true and scores need equal lengths, scores without NaN"},
	{"ml.metrics_roc_auc_ovr", "proba_rows != i64(len(a_y_true)) || proba_cols != i64(len(a_classes)) || _any_nan(a_proba.data)", "proba must be n x n_classes, without NaN"},
	{"ml.metrics_brier_score", "len(a_y_true) != len(a_p_pos)", "y_true and p_pos need equal lengths"},
	{"ml.metrics_silhouette", "_silhouette_bad(X_rows, a_labels)", "need one non-negative label per row and 2 <= distinct labels <= rows - 1"},
	{"ml.metrics_silhouette_samples", "_silhouette_bad(X_rows, a_labels)", "need one non-negative label per row and 2 <= distinct labels <= rows - 1"},
	{"ml.metrics_adjusted_rand", "len(a_labels_true) != len(a_labels_pred)", "labels_true and labels_pred need equal lengths"},
	{"bayes.draws_frame", "len(a_names) != 0 && len(a_names) != r.value.dim", "names needs one name per coordinate"},
	{"bayes.lkj_cholesky_log_density", "_square_bad(len(a_L), d) || (len(a_dL) != 0 && _square_bad(len(a_dL), d))", "L (and dL) need d x d values"},
	{"bayes.bayes_glm_mean", "_glm_new_bad(&fit.value, len(a_x_new), len(a_zi_new), len(a_smooth_new), len(a_aux_new))", "not for categorical fits; x_new, zi_new, smooth_new and aux_new need one value per predictor (or smooth term)"},
	{"bayes.bayes_glm_probs", "fit.value.model.family != .Categorical || len(a_x_new) != fit.value.model.p", "needs a categorical fit and one value of x_new per predictor"},
	{"bayes.bayes_glm_smooth", "term < 0 || term >= i64(len(fit.value.smooths))", "no such smooth term"},
}

Report :: struct {
	wrapped:    map[string]int, // per package
	skipped:    map[string]int, // per reason
	left_out:   [dynamic]string, // "package.procedure: reason"
	accessors:  map[string]int, // per package: functions reading handles
	up_to_date: bool, // every file already had the generated content
	changed:    [dynamic]string, // files that differ (written unless check only)
	enum_mirrors: map[string]Foreign_Enum, // "package.Type" -> the mirror its generated file declares
}

// an enum of another wrapped package, used through that package's mirror
Foreign_Enum :: struct {
	mirror: string, // Optimize_OptimizerType
	dir:    string, // the package's directory under wotan/
	pkg:    string, // its name in PACKAGES
	type:   string, // the Odin type name
}

// Generates the wrappers and the header under root (the repository root);
// write = false only compares. Allocates with context.allocator, which
// should be an arena.
generate :: proc(root: string, write: bool) -> (r: Report, ok: bool) {
	r.up_to_date = true
	capi_dir := _join({root, "capi"})
	outputs := make(map[string]string)
	for p in PACKAGES {
		code, gok := _wrap_package(root, p, &r)
		if !gok {return r, false}
		outputs[_join({capi_dir, fmt.aprintf("gen_%s.odin", p.name)})] = code
	}
	// the header is built from the package as it will be: the hand-written
	// files on disk and the generated files' new content
	header, hok := _header(capi_dir, outputs)
	if !hok {return r, false}
	outputs[_join({capi_dir, "wotan.h"})] = header
	paths := make([dynamic]string)
	for path in outputs {append(&paths, path)}
	slice.sort(paths[:])
	for path in paths {
		want := outputs[path]
		have, rerr := os.read_entire_file(path, context.allocator)
		if rerr == nil && string(have) == want {continue}
		r.up_to_date = false
		append(&r.changed, path)
		if write {
			if os.write_entire_file(path, transmute([]u8)want) != nil {return r, false}
		}
	}
	return r, true
}

// ---------------------------------------------------------------------------
// Reading a package
// ---------------------------------------------------------------------------

Enum_Info :: struct {
	names:      []string,
	contiguous: bool, // values 0, 1, 2, ... (no explicit values)
}

Package_Info :: struct {
	enums:       map[string]Enum_Info,
	structs:     map[string]^ast.Struct_Type,
	struct_docs: map[string]^ast.Comment_Group,
	procs:       [dynamic]Proc_Decl,
	destroy:     map[string]Proc_Decl, // struct name -> its public destroy procedure
	destroy_by_value: map[string]bool, // the destroy procedure takes the struct itself, not a pointer
	consts:      map[string]Const_Info, // numeric constants, for default values
	callbacks:   map[string]Callback_Info, // procedure types
	files:       [dynamic]^ast.File,
	other_enums: map[string]Foreign_Enum, // "optim.OptimizerType" as written -> the enum of another wrapped package
}

Callback_Info :: struct {
	pt:   ^ast.Proc_Type,
	docs: ^ast.Comment_Group,
}

Const_Info :: struct {
	ty:   Ty,
	text: string, // the value as written
}

Proc_Decl :: struct {
	name: string,
	decl: ^ast.Value_Decl,
	lit:  ^ast.Proc_Lit,
	file: ^ast.File,
}

_join :: proc(parts: []string) -> string {
	s, _ := filepath.join(parts)
	return s
}

_parse :: proc(dir: string) -> (pkg: ^ast.Package, ok: bool) {
	p := parser.default_parser({.Optional_Semicolons})
	return parser.parse_package_from_path(dir, &p)
}

// the value of a constant expression: literals, + - * /, parentheses, the
// package's constants and a few of core:math's; is_float unless all are integers
_eval :: proc(exprs: map[string]^ast.Expr, e: ^ast.Expr, depth: int) -> (x: f64, is_float, ok: bool) {
	if e == nil || depth > 20 {return}
	#partial switch v in e.derived_expr {
	case ^ast.Basic_Lit:
		#partial switch v.tok.kind {
		case .Integer, .Float:
			text, _ := strings.replace_all(v.tok.text, "_", "", context.temp_allocator)
			val, vok := strconv.parse_f64(text)
			return val, v.tok.kind == .Float, vok
		}
	case ^ast.Paren_Expr:
		return _eval(exprs, v.expr, depth + 1)
	case ^ast.Unary_Expr:
		a, af, aok := _eval(exprs, v.expr, depth + 1)
		if !aok {return}
		#partial switch v.op.kind {
		case .Sub:
			return -a, af, true
		case .Add:
			return a, af, true
		}
	case ^ast.Binary_Expr:
		a, af := _eval(exprs, v.left, depth + 1) or_return
		b, bf := _eval(exprs, v.right, depth + 1) or_return
		fl := af || bf
		#partial switch v.op.kind {
		case .Add:
			return a + b, fl, true
		case .Sub:
			return a - b, fl, true
		case .Mul:
			return a * b, fl, true
		case .Quo:
			if !fl {return} // integer division: leave it out
			return a / b, true, true
		}
	case ^ast.Ident:
		if inner, found := exprs[v.name]; found {return _eval(exprs, inner, depth + 1)}
	case ^ast.Selector_Expr:
		if _name_of(v.expr) != "math" {return}
		switch v.field.name {
		case "PI":
			return math.PI, true, true
		case "TAU":
			return math.TAU, true, true
		case "E":
			return math.E, true, true
		case "SQRT_TWO":
			return math.SQRT_TWO, true, true
		case "LN2":
			return math.LN2, true, true
		case "LN10":
			return math.LN10, true, true
		}
	}
	return
}

_sorted_files :: proc(pkg: ^ast.Package, first := "") -> []^ast.File {
	files := make([dynamic]^ast.File)
	for _, f in pkg.files {append(&files, f)}
	slice.sort_by(files[:], proc(a, b: ^ast.File) -> bool {return a.fullpath < b.fullpath})
	if first != "" {
		for f, i in files {
			if filepath.base(f.fullpath) == first {
				ordered_remove(&files, i)
				inject_at(&files, 0, f)
				break
			}
		}
	}
	return files[:]
}

_is_private :: proc(d: ^ast.Value_Decl, name: string) -> bool {
	if strings.has_prefix(name, "_") {return true}
	for a in d.attributes {
		for e in a.elems {
			#partial switch v in e.derived_expr {
			case ^ast.Ident:
				if v.name == "private" {return true}
			case ^ast.Field_Value:
				if id, iok := v.field.derived_expr.(^ast.Ident); iok && id.name == "private" {return true}
			}
		}
	}
	return false
}

_name_of :: proc(e: ^ast.Expr) -> string {
	if id, ok := e.derived_expr.(^ast.Ident); ok {return id.name}
	return ""
}

_src :: proc(f: ^ast.File, n: ^ast.Node) -> string {
	return f.src[n.pos.offset:n.end.offset]
}

_collect :: proc(pkg: ^ast.Package) -> Package_Info {
	info: Package_Info
	exprs := make(map[string]^ast.Expr) // every constant's value, for _eval
	for f in _sorted_files(pkg) {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if vok && !vd.is_mutable && len(vd.names) == 1 && len(vd.values) == 1 {exprs[_name_of(vd.names[0])] = vd.values[0]}
		}
	}
	for f in _sorted_files(pkg) {
		append(&info.files, f)
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || vd.is_mutable || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if name == "" {continue}
			#partial switch v in vd.values[0].derived_expr {
			case ^ast.Enum_Type:
				names := make([dynamic]string)
				contiguous := true
				for fe in v.fields {
					#partial switch fv in fe.derived_expr {
					case ^ast.Ident:
						append(&names, fv.name)
					case ^ast.Field_Value:
						append(&names, _name_of(fv.field))
						contiguous = false
					}
				}
				info.enums[name] = {names[:], contiguous && v.base_type == nil}
			case ^ast.Struct_Type:
				if v.poly_params == nil && !v.is_raw_union {
					info.structs[name] = v
					info.struct_docs[name] = vd.docs
				}
			case ^ast.Proc_Lit:
				if !_is_private(vd, name) {append(&info.procs, Proc_Decl{name, vd, v, f})}
			case ^ast.Proc_Type:
				if !_is_private(vd, name) {info.callbacks[name] = {v, vd.docs}}
			case ^ast.Helper_Type:
				if pt, pok := v.type.derived_expr.(^ast.Proc_Type); pok && !_is_private(vd, name) {info.callbacks[name] = {pt, vd.docs}}
			case ^ast.Basic_Lit, ^ast.Unary_Expr:
				lit, lok := vd.values[0].derived_expr.(^ast.Basic_Lit)
				if u, uok := vd.values[0].derived_expr.(^ast.Unary_Expr); uok && u.expr != nil {
					lit, lok = u.expr.derived_expr.(^ast.Basic_Lit)
				}
				if lok && lit.tok.kind == .Float {info.consts[name] = {{kind = .F64}, _src(f, vd.values[0])}}
				if lok && lit.tok.kind == .Integer {info.consts[name] = {{kind = .Int}, _src(f, vd.values[0])}}
			case ^ast.Binary_Expr, ^ast.Paren_Expr:
				// arithmetic on literals, constants and core:math's constants
				if x, is_float, eok := _eval(exprs, vd.values[0], 0); eok {
					info.consts[name] = {{kind = .F64 if is_float else .Int}, fmt.aprintf("%.17g", x)}
				}
			}
		}
	}
	// a destroy procedure: named ..._destroy or destroy_... (else ..._free or
	// free_...), a struct of the package (or a pointer to one) first, every
	// other parameter with a default
	for affix in ([]string{"_destroy", "destroy_", "_free", "free_"}) do for pd in info.procs {
		if affix[0] == '_' ? !strings.has_suffix(pd.name, affix) : !strings.has_prefix(pd.name, affix) {continue}
		pt := pd.lit.type
		if pt.params == nil || len(pt.params.list) == 0 || len(pt.params.list[0].names) != 1 {continue}
		by_value := false
		tn: string
		if ptr, pok := pt.params.list[0].type.derived_expr.(^ast.Pointer_Type); pok {
			tn = _name_of(ptr.elem)
		} else {
			tn, by_value = _name_of(pt.params.list[0].type), true
		}
		if tn not_in info.structs || tn in info.destroy {continue}
		rest_default := true
		for f in pt.params.list[1:] {if f.default_value == nil {rest_default = false}}
		if rest_default && (pt.results == nil || len(pt.results.list) == 0) {
			info.destroy[tn] = pd
			if by_value {info.destroy_by_value[tn] = true}
		}
	}
	return info
}

// ---------------------------------------------------------------------------
// The header
// ---------------------------------------------------------------------------

HEADER_PRELUDE :: `/*
 * wotan.h: the C interface of wotan.
 *
 * Generated by tools/capi_gen from capi. DO NOT EDIT; regenerate with
 *     odin run tools/capi_gen/cmd
 *
 * Build the library with
 *     odin build capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
 * and link against wotan.lib (Windows) or wotan.so / wotan.dylib. The guide is
 * docs/capi_guide.md.
 *
 * Conventions:
 *   - Names are wotan_<package>_<procedure> and wotan_<package>_<type>.
 *   - Arrays are a pointer and a length; matrices are row-major. Arrays a
 *     function writes are named out...; all other arrays are only read.
 *   - Functions that can fail return a wotan_status; on failure
 *     wotan_last_error() gives the reason (per thread, valid until the next
 *     call on that thread). Results are written through out_... pointers.
 *   - C has no default arguments: every argument is passed. The comment of a
 *     function lists the defaults of the Odin procedure it wraps.
 *   - Options structs start with struct_size. A zero field means the
 *     default, so zero the struct and set struct_size, or call its
 *     *_options_init function. Passing NULL gives all defaults.
 *   - Results that hold arrays are opaque handles, read through accessors
 *     and freed with their *_free function. Pointers returned by accessors
 *     are borrowed and stay valid until the handle is freed.
 *   - Booleans and enums are 32-bit integers.
 *   - Every function may be called from any thread.
 */
#ifndef WOTAN_H
#define WOTAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(WOTAN_STATIC)
#define WOTAN_API __declspec(dllimport)
#else
#define WOTAN_API
#endif
`

HEADER_END :: `
#ifdef __cplusplus
}
#endif

#endif /* WOTAN_H */
`

Capi_Type_Kind :: enum {
	Enum,
	Struct,
	Opaque,
	Callback,
}

Header_State :: struct {
	types: map[string]Capi_Type_Kind,
	file:  ^ast.File,
}

_c_type_name :: proc(name: string) -> string {
	return fmt.aprintf("wotan_%s", strings.to_lower(name))
}

// the C type of an Odin type in capi; mutable: the pointee is written
_c_type :: proc(h: ^Header_State, t: ^ast.Expr, mutable: bool) -> (ctype: string, ok: bool) {
	#partial switch v in t.derived_expr {
	case ^ast.Ident:
		switch v.name {
		case "f64":
			return "double", true
		case "f32":
			return "float", true
		case "i64":
			return "int64_t", true
		case "i32":
			return "int32_t", true
		case "u64":
			return "uint64_t", true
		case "u32":
			return "uint32_t", true
		case "u8":
			return "uint8_t", true
		case "byte":
			return "char", true
		case "rawptr":
			return "void *", true
		case "cstring":
			return "const char *", true
		}
		if _, known := h.types[v.name]; known {return _c_type_name(v.name), true}
	case ^ast.Multi_Pointer_Type:
		inner := _c_type(h, v.elem, false) or_return
		if strings.has_suffix(inner, "*") {
			// an array of pointers (or of strings): the pointers are read
			return fmt.aprintf("%s const *", inner), true
		}
		return fmt.aprintf("%s%s *", "" if mutable else "const ", inner), true
	case ^ast.Pointer_Type:
		if inner, iok := v.elem.derived_expr.(^ast.Pointer_Type); iok {
			n := _name_of(inner.elem)
			if h.types[n] == .Opaque {return fmt.aprintf("%s **", _c_type_name(n)), true}
			return "", false
		}
		n := _name_of(v.elem)
		if k, known := h.types[n]; known && k == .Opaque {return fmt.aprintf("%s *", _c_type_name(n)), true}
		inner := _c_type(h, v.elem, false) or_return
		return fmt.aprintf("%s%s *", "" if mutable else "const ", inner), true
	}
	return "", false
}

// a fixed array of a C type with a literal length: [4]f64, [4]Stats_Prior
_fixed_field :: proc(h: ^Header_State, t: ^ast.Expr) -> (elem: string, n: int, ok: bool) {
	a := t.derived_expr.(^ast.Array_Type) or_return
	if a.len == nil {return}
	lit := a.len.derived_expr.(^ast.Basic_Lit) or_return
	if lit.tok.kind != .Integer {return}
	for c in lit.tok.text {
		if c < '0' || c > '9' {return}
		n = n * 10 + int(c - '0')
	}
	elem = _c_type(h, a.elem, false) or_return
	return elem, n, !strings.has_suffix(elem, "*")
}

_decl :: proc(ctype, name: string) -> string {
	if strings.has_suffix(ctype, "*") {return fmt.aprintf("%s%s", ctype, name)}
	return fmt.aprintf("%s %s", ctype, name)
}

_mutable_name :: proc(name: string) -> bool {
	return strings.has_prefix(name, "out") || name == "grad"
}

_write_doc :: proc(b: ^strings.Builder, g: ^ast.Comment_Group, indent := "") {
	lines := _comment_lines(g)
	if len(lines) == 0 {return}
	if len(lines) == 1 {
		fmt.sbprintf(b, "%s/* %s */\n", indent, lines[0])
		return
	}
	fmt.sbprintf(b, "%s/*\n", indent)
	for l in lines {
		if l == "" {fmt.sbprintf(b, "%s *\n", indent)} else {fmt.sbprintf(b, "%s * %s\n", indent, l)}
	}
	fmt.sbprintf(b, "%s */\n", indent)
}

_params :: proc(h: ^Header_State, pt: ^ast.Proc_Type, where_: string) -> (s: string, ok: bool) {
	parts := make([dynamic]string)
	if pt.params != nil {
		for f in pt.params.list {
			for n in f.names {
				name := _name_of(n)
				ct, cok := _c_type(h, f.type, _mutable_name(name))
				if !cok {
					fmt.eprintfln("capi_gen: %s: parameter %s has no C type", where_, name)
					return "", false
				}
				append(&parts, _decl(ct, name))
			}
		}
	}
	if len(parts) == 0 {return "void", true}
	one := strings.join(parts[:], ", ")
	if len(one) <= 70 {return one, true}
	return fmt.aprintf("\n    %s", strings.join(parts[:], ",\n    ")), true
}

_result_type :: proc(h: ^Header_State, pt: ^ast.Proc_Type, where_: string) -> (string, bool) {
	if pt.results == nil || len(pt.results.list) == 0 {return "void", true}
	if len(pt.results.list) > 1 || len(pt.results.list[0].names) > 1 {
		fmt.eprintfln("capi_gen: %s returns several values", where_)
		return "", false
	}
	ct, ok := _c_type(h, pt.results.list[0].type, false)
	if !ok {fmt.eprintfln("capi_gen: %s: the result has no C type", where_)}
	// a handle (a borrowed nested one): "struct" declares the type, which may
	// come later in the header
	if ptr, pok := pt.results.list[0].type.derived_expr.(^ast.Pointer_Type); ok && pok && h.types[_name_of(ptr.elem)] == .Opaque {
		ct = fmt.aprintf("struct %s", ct)
	}
	return ct, ok
}

_link_name :: proc(d: ^ast.Value_Decl) -> (name: string, exported: bool) {
	for a in d.attributes {
		for e in a.elems {
			#partial switch v in e.derived_expr {
			case ^ast.Ident:
				if v.name == "export" {exported = true}
			case ^ast.Field_Value:
				fname := _name_of(v.field)
				if fname == "export" {exported = true}
				if fname == "link_name" {
					if lit, ok := v.value.derived_expr.(^ast.Basic_Lit); ok {name = strings.trim(lit.tok.text, "\"")}
				}
			}
		}
	}
	return
}

// the header from the files of dir; generated files' new content in overrides
_header :: proc(dir: string, overrides: map[string]string) -> (header: string, ok: bool) {
	pkg, pok := parser.collect_package(dir)
	if !pok {return "", false}
	for path, content in overrides {
		base := filepath.base(path)
		found := false
		for _, f in pkg.files {
			if filepath.base(f.fullpath) == base {
				f.src = content
				found = true
			}
		}
		if !found {
			f := ast.new(ast.File, tokenizer.Pos{}, tokenizer.Pos{})
			f.pkg = pkg
			f.src = content
			f.fullpath = _join({pkg.fullpath, base})
			pkg.files[f.fullpath] = f
		}
	}
	p := parser.default_parser({.Optional_Semicolons})
	if !parser.parse_package(pkg, &p) {return "", false}
	h: Header_State
	// C needs a type declared before its use: the library (capi.odin), the
	// DataFrame (core.odin) the generated files use, the generated files, then
	// the other hand-written files, which may use generated types
	files := _sorted_files(pkg, "capi.odin")
	slice.stable_sort_by(files[1:], proc(a, b: ^ast.File) -> bool {
		rank :: proc(f: ^ast.File) -> int {
			base := filepath.base(f.fullpath)
			if base == "core.odin" {return 0}
			if strings.has_prefix(base, "gen_") {
				for p, i in PACKAGES {
					if base == fmt.tprintf("gen_%s.odin", p.name) {return 1 + i}
				}
			}
			return 1 + len(PACKAGES)
		}
		return rank(a) < rank(b)
	})
	// the types, first pass
	for f in files {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if _is_private(vd, name) {continue}
			#partial switch v in vd.values[0].derived_expr {
			case ^ast.Enum_Type:
				h.types[name] = .Enum
			case ^ast.Struct_Type:
				h.types[name] = .Struct
			case ^ast.Helper_Type, ^ast.Proc_Type:
				h.types[name] = .Callback
			}
		}
	}
	// structs with a field C cannot hold are opaque
	for f in files {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			st, sok := vd.values[0].derived_expr.(^ast.Struct_Type)
			if !sok || h.types[name] != .Struct {continue}
			for fld in st.fields.list {
				if _, _, aok := _fixed_field(&h, fld.type); aok {continue}
				if _, cok := _c_type(&h, fld.type, false); !cok || .Using in fld.flags {
					h.types[name] = .Opaque
					break
				}
			}
		}
	}

	// every C name once: C has one namespace for types and functions
	seen := make(map[string]string)
	for f in files {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if _is_private(vd, name) {continue}
			cn: string
			if _, is_type := h.types[name]; is_type {
				cn = _c_type_name(name)
			} else if _, is_proc := vd.values[0].derived_expr.(^ast.Proc_Lit); is_proc {
				link, exported := _link_name(vd)
				if !exported {continue}
				cn = link if link != "" else name
			} else {
				continue
			}
			if prev, dup := seen[cn]; dup {
				fmt.eprintfln("capi_gen: the C name %s is used by %s and %s", cn, prev, name)
				return "", false
			}
			seen[cn] = name
		}
	}

	b := strings.builder_make()
	strings.write_string(&b, HEADER_PRELUDE)
	for f in files {
		h.file = f
		base := filepath.base(f.fullpath)
		section := strings.trim_suffix(strings.trim_prefix(base, "gen_"), ".odin")
		if base == "capi.odin" {section = "library"}
		generated := strings.has_prefix(base, "gen_")
		public := false // a file of private helpers gets no section
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if vok && len(vd.names) == 1 && !_is_private(vd, _name_of(vd.names[0])) {public = true}
		}
		if !public {continue}
		fmt.sbprintf(&b, "\n/* ---- %s%s ---- */\n", section, " (generated from the package's procedures)" if generated else "")
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if _is_private(vd, name) {continue}
			where_ := fmt.aprintf("%s: %s", base, name)
			#partial switch v in vd.values[0].derived_expr {
			case ^ast.Basic_Lit:
				if !vd.is_mutable && v.tok.kind == .Integer {
					strings.write_string(&b, "\n")
					_write_doc(&b, vd.docs)
					fmt.sbprintf(&b, "#define WOTAN_%s %s\n", strings.to_upper(name), v.tok.text)
				}
			case ^ast.Enum_Type:
				cn := _c_type_name(name)
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				fmt.sbprintf(&b, "typedef int32_t %s;\nenum {{\n", cn)
				value := 0
				for fe in v.fields {
					fname: string
					#partial switch fv in fe.derived_expr {
					case ^ast.Ident:
						fname = fv.name
					case ^ast.Field_Value:
						fname = _name_of(fv.field)
						lit, lok := fv.value.derived_expr.(^ast.Basic_Lit)
						if !lok {
							fmt.eprintfln("capi_gen: %s: enum values must be integer literals", where_)
							return "", false
						}
						value = 0
						for c in lit.tok.text {value = value * 10 + int(c - '0')}
					}
					fmt.sbprintf(&b, "    WOTAN_%s_%s = %d,\n", strings.to_upper(name), strings.to_upper(fname), value)
					value += 1
				}
				strings.write_string(&b, "};\n")
			case ^ast.Struct_Type:
				cn := _c_type_name(name)
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				if h.types[name] == .Opaque {
					fmt.sbprintf(&b, "typedef struct %s %s;\n", cn, cn)
					continue
				}
				fmt.sbprintf(&b, "typedef struct %s {{\n", cn)
				for fld in v.fields.list {
					comment := strings.join(_comment_lines(fld.comment), " ")
					for fn in fld.names {
						fname := _name_of(fn)
						decl: string
						if elem, n, aok := _fixed_field(&h, fld.type); aok {
							decl = fmt.aprintf("%s %s[%d]", elem, fname, n)
						} else {
							ct, _ := _c_type(&h, fld.type, false)
							decl = _decl(ct, fname)
						}
						if comment != "" {
							fmt.sbprintf(&b, "    %s; /* %s */\n", decl, comment)
						} else {
							fmt.sbprintf(&b, "    %s;\n", decl)
						}
					}
				}
				fmt.sbprintf(&b, "}} %s;\n", cn)
			case ^ast.Helper_Type, ^ast.Proc_Type:
				pt: ^ast.Proc_Type
				#partial switch hv in vd.values[0].derived_expr {
				case ^ast.Helper_Type:
					pt, _ = hv.type.derived_expr.(^ast.Proc_Type)
				case ^ast.Proc_Type:
					pt = hv
				}
				if pt == nil {continue}
				ps := _params(&h, pt, where_) or_return
				rt := _result_type(&h, pt, where_) or_return
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				fmt.sbprintf(&b, "typedef %s(*%s)(%s);\n", rt if strings.has_suffix(rt, "*") else fmt.aprintf("%s ", rt), _c_type_name(name), ps)
			case ^ast.Proc_Lit:
				link, exported := _link_name(vd)
				if !exported {continue}
				if link == "" {link = name}
				ps := _params(&h, v.type, where_) or_return
				rt := _result_type(&h, v.type, where_) or_return
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				fmt.sbprintf(&b, "WOTAN_API %s(%s);\n", _decl(rt, link), ps)
			}
		}
	}
	strings.write_string(&b, HEADER_END)
	return strings.to_string(b), true
}

