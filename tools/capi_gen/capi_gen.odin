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
// in dependency order: a package's enums and structs of numbers are visible
// to the packages after it (and the header declares them first)
PACKAGES := []Wrapped_Package{{"linalg", "linalg", ""}, {"optimize", "optimize", ""}, {"stats", "stats", ""}, {"analytics", "analytics", ""}, {"ml", "ml", "analytics/ML"}, {"plot", "plot", ""}, {"finance", "finance", ""}, {"behavioral_finance", "behavioral_finance", ""}, {"bayes", "bayes", ""}, {"ml_finance", "ml_finance", ""}}

// Procedures left out although their signature has a C form
// (package.procedure); hand-written in capi instead
EXCLUDE := []string {
	"ml.dt_build_node", // one recursion step of dt_fit: grows a tree in place from row indices
	"finance.load_option_chain", // panics on a file without the expected columns: try_load_option_chain reports it
	"bayes.sample",
	"stats.nls", // the fit keeps the callback: hand-written with a context the handle owns
	"bayes.sample_summary", // hand-written beside bayes.sample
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
	// steps of factorizations that are left out (qr_factor, band_chol_factor,
	// the Jacobi SVD sweep): their inputs cannot be made from C
	"linalg.qr_qty",
	"linalg.qr_qy",
	"linalg.qr_r_inverse_cross",
	"linalg.qr_r_solve",
	"linalg.band_chol_solve",
	"linalg.band_chol_inverse_band",
	"linalg.svd_jacobi_inplace",
	"linalg.svd_sort_desc",
	// panic on a matrix that is not positive definite; cholesky_try reports it
	"linalg.cholesky",
	"linalg.cholesky_decompose",
	"linalg.cholesky_decompose_blocked",
	// one regression step of mc_lsm_price, on its internal path layout
	"finance.mc_lsm_regression_step",
	// the objective of prospect_portfolio_optimize, on its private context
	"behavioral_finance.prospect_objective_fn",
	// frees a [][]f64 result: wotan_array_array_f64_free does it in C
	"behavioral_finance.signal_panel_free",
	// print to standard output only
	"ml_finance.print_dispersion_signal",
	"ml_finance.print_vrp_signal",
	"ml_finance.print_decision",
	"ml_finance.print_selection_stats",
	"ml_finance.print_conformal_stats",
	"ml_finance.print_backtest_result",
	"analytics.compare_volatility_models",
	"analytics.print_matrix",
	"ml.tree_stats_print",
	"ml.km_stats_print",
}

// Destroy procedures whose names the rule (..._destroy, destroy_..., ..._free,
// free_...) misses.
EXTRA_DESTROY := []string{"metrics_free_classification_report"}

// Statements that free what a hand-written constructor added to a handle,
// before its destroy procedure runs (package.type, statement)
EXTRA_FREE := [][2]string {
	{"stats.Nls_Result", "free(h.value.user_data)"},
	{"finance.DatedSwap", "delete(h.value.overnight_fixings)"}, // wotan_finance_datedswap_set_overnight_fixings
}

// Procedures whose [][]f64 result owns each row (allocated row by row with
// the allocator), so that a wotan_array_array_f64 can free it
OWNED_ROWS := []string {
	"analytics.covariance_matrix",
	"analytics.extract_cov_matrix_row",
	"analytics.extract_numeric_matrix",
	"analytics.pca_inverse_transform",
	"analytics.pca_transform",
	"behavioral_finance.compute_anchoring_signal",
	"behavioral_finance.information_discreteness",
	"behavioral_finance.max_daily_return",
	"behavioral_finance.past_return",
	"behavioral_finance.salience_theory_value",
	"finance.compute_factor_scores",
	"finance.compute_factor_scores_df",
	"finance.varimax_rotation",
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
	// solved, accumulated or updated in place
	"linalg.axpy_simd.y",
	"linalg.chol_solve.b",
	"linalg.chol_inverse.inv",
	"linalg.lower_solve.b",
	"linalg.lower_solve_matrix.b",
	"linalg.lower_t_solve.b",
	"linalg.lu_solve_factored.b",
	"linalg.ger_simd.A",
	"linalg.rotate_pair_simd.col_p",
	"linalg.rotate_pair_simd.col_q",
	"linalg.vec_fma_inplace_simd.c",
	"linalg.vec_sub_inplace_simd.a",
	"linalg.vec_relu_backward_simd.grad_in",
	"optimize.adam_update.w",
	"optimize.adam_update.m",
	"optimize.adam_update.v",
	"optimize.rmsprop_update.w",
	"optimize.rmsprop_update.v",
	"optimize.sgd_update.w",
	"optimize.sgd_update.velocity",
	"optimize.hessian_from_gradient.hess",
	"finance.project_box.weights",
	"bayes.params_unconstrain.x",
	"bayes.params_constrain.values",
	"finance.project_groups.weights",
	"ml_finance.time_decay_weights.weights",
	// the group of each element, written by the sort
	"behavioral_finance.double_sort.g1",
	"behavioral_finance.double_sort.g2",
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
	{"plot.trace_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.rank_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.ppc_density_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.ppc_stat_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.forest_png", "_plot_rows_bad(a_config, labels_len)", "the image of the config or its rows is larger than 16384 pixels a side"},
	{"plot.funnel_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.scatter_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.histogram_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.line_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.bar_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.multi_line_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.heatmap_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.posterior_intervals_png", "_plot_rows_bad(a_config, coords_len if coords_len > 0 else dim)", "the image of the config or its rows is larger than 16384 pixels a side"},
	{"plot.energy_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.autocorrelation_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.posterior_density_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.pareto_k_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.pit_ecdf_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.powerscale_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.qq_png", "_plot_config_bad(a_config)", "the image of the config is larger than 16384 pixels a side"},
	{"plot.pairs_png", "_plot_pairs_bad(a_config, coords_len, dim)", "the image of the config (a panel of at least 200 pixels per coordinate) is larger than 16384 pixels a side"},
	{"plot.nice_ticks", "max_ticks > PLOT_MAX_SIDE", "max_ticks is larger than 16384"},
	{"plot.image_new", "w < 0 || h < 0 || w > PLOT_MAX_SIDE || h > PLOT_MAX_SIDE", "needs 0 <= w, h <= 16384"},
	{"analytics.granger_causality_test", "y_len != x_len || max_lag < 1 || y_len - 3 * max_lag - 1 <= 0", "needs x and y of one length, max_lag >= 1 and more than 3 max_lag + 1 values"},
	{"ml_finance.probabilistic_sharpe_ratio", "n < 2", "needs n >= 2"},
	{"ml_finance.probabilistic_sharpe_ratio_returns", "returns_len < 2", "needs at least 2 returns"},
	{"ml_finance.deflated_sharpe_ratio", "n < 2", "needs n >= 2"},
	{"ml_finance.deflated_sharpe_trials", "returns_rows < 2 || returns_cols < 2", "needs at least 2 returns of at least 2 trials"},
	{"ml_finance.backtest_overfitting", "n_blocks < 2 || n_blocks % 2 != 0 || returns_rows < n_blocks || returns_cols < 2", "needs an even n_blocks >= 2, at least n_blocks rows and 2 trials"},
	{"ml_finance.ca_panel_new", "X_rows < 1 || X_cols < 1 || y_len == 0 || _ipca_bad(X_rows, y_len, a_times) || _ca_panel_singular(a_X, a_y, a_times)", "needs rows and columns, one date and return per row of X, an observation on every date and an invertible Z_t' Z_t on every date"},
	{"ml_finance.ipca_portfolios", "X_rows < 1 || _ipca_bad(X_rows, y_len, a_times)", "needs at least one row, one date per row of X, one return per row (or none) and an observation on every date"},
	{"ml_finance.ipca_fit", "X_rows < 1 || y_len == 0 || _ipca_bad(X_rows, y_len, a_times) || params_n_factors < 1 || params_n_factors > X_cols || params_n_factors + (1 if params_intercept != 0 else 0) > X_cols || _over(params_max_iter)", "needs at least one row, one date and return per row of X, an observation on every date, 1 <= n_factors (+ intercept) <= the columns of X and max_iter at most 2^24"},
	{"ml_finance.ipca_fit_portfolios", "p.value.Q == nil || params_n_factors < 1 || params_n_factors > i64(p.value.L) || params_n_factors + (1 if params_intercept != 0 else 0) > i64(p.value.L) || _over(params_max_iter)", "needs portfolios with returns, 1 <= n_factors (+ intercept) <= the characteristics and max_iter at most 2^24"},
	{"ml_finance.generate_ar1_closes", "n < 1 || n > 1 << 28", "needs n >= 1, n at most 2^28"},
	{"ml_finance.deep_heston_features", "ivs_len != w_ml_finance.DEEP_HESTON_N_GRID || out_len != w_ml_finance.DEEP_HESTON_N_GRID", "needs DEEP_HESTON_N_GRID values in ivs and out"},
	{"ml_finance.deep_heston_surface", "out_len != w_ml_finance.DEEP_HESTON_N_GRID", "needs DEEP_HESTON_N_GRID values in out"},
	{"ml_finance.deep_heston_grid_from_surface", "out_len != w_ml_finance.DEEP_HESTON_N_GRID", "needs DEEP_HESTON_N_GRID values in out"},
	{"ml_finance.compute_lob_microstructure", "_lob_bad(raw_data_len, n_windows, time_steps, price_levels)", "needs sizes >= 0 and n_windows * 4 * time_steps * price_levels values"},
	{"ml_finance.calculate_pairwise_correlation", "weights_len != comp_vars_len", "needs one weight per component"},
	{"ml_finance.mdi_from_tree_importances", "_groups_bad(a_groups, imp_cols)", "needs groups of column indices of imp"},
	{"ml_finance.mda_from_scores", "base_len != permuted_rows", "needs one base score per row of permuted"},
	{"ml_finance.cluster_features", "X_cols < 3 || X_rows < 2 || _constant_column(a_X) || _over(n_init)", "needs at least 3 features and 2 rows, no constant feature, n_init at most 2^24"},
	{"ml_finance.compute_trading_features", "prices_len != volumes_len", "needs one volume per price"},
	{"ml_finance.hrp_allocate", "_hrp_returns_bad(a_returns)", "needs at least 2 rows and a positive variance per asset"},
	{"ml_finance.hrp_allocate_cov", "_hrp_cov_bad(a_cov)", "needs a square cov with a positive variance per asset"},
	{"ml_finance.daily_volatility", "span < 1", "needs span >= 1"},
	{"ml_finance.triple_barrier_labels", "(side_len != 0 && side_len != events_len) || _idx_bad(transmute([]int)a_events, target_len)", "needs events within target and one side per event (or none)"},
	{"ml_finance.time_decay_weights", "out_weights_len < uniqueness_len", "needs a weight per uniqueness"},
	{"ml_finance.frac_diff_weights", "!(threshold > 0)", "needs threshold > 0"},
	{"ml_finance.frac_diff_ffd", "!(threshold > 0)", "needs threshold > 0"},
	{"ml_finance.rank_ic_series", "preds_len != targets_len || num_assets < 1 || preds_len % num_assets != 0", "needs preds and targets of one length, a multiple of num_assets >= 1"},
	{"ml_finance.forecast_windows", "input_size < 1 || horizon < 1 || input_size > series_len || horizon > series_len || series_len - input_size - horizon + 1 <= 0", "needs input_size, horizon >= 1 and a series longer than input_size + horizon - 1"},
	{"ml_finance.sdf_pricing_errors", "_nk_bad(m_len, num_assets, returns_len) || returns_len != m_len * num_assets", "needs returns of len(m) x num_assets"},
	{"ml_finance.neural_sdf_optimum", "num_assets < 1 || returns_len < 1 || returns_len % num_assets != 0 || !(variance_penalty > 0)", "needs returns of T x num_assets (T >= 1) and variance_penalty > 0"},
	{"ml_finance.prob_forecast_student_t_var_es", "!(nu > 1)", "needs nu > 1"},
	{"ml_finance.prob_forecast_student_t_crps", "!(nu > 1)", "needs nu > 1"},
	{"ml_finance.prob_forecast_sample_quantiles", "out_len < levels_len || _unit_bad(a_levels)", "needs levels in [0, 1] and an output per level"},
	{"ml_finance.prob_forecast_pinball", "_nk_bad(y_len, quantiles_len, pred_len)", "needs len(y) x len(quantiles) predictions"},
	{"ml_finance.prob_forecast_coverage", "Q < 1 || _nk_bad(y_len, Q, pred_len)", "needs Q >= 1 and len(y) x Q predictions"},
	{"ml_finance.prob_forecast_sort_quantiles", "Q < 1", "needs Q >= 1"},
	{"ml_finance.prepare_market_data", "volumes_len != prices_len || _nk_bad(prices_len, n_indicators, indicators_len) || indicators_len != prices_len * n_indicators || seq_len < 1", "needs one volume and n_indicators indicators per price and seq_len >= 1"},
	{"ml_finance.rebalance_cost", "before_len != after_len || (sigma_len != 0 && sigma_len != after_len) || (adv_len != 0 && adv_len != after_len)", "needs before and after of one length and one sigma and adv per asset (or none)"},
	{"ml_finance.position_costs", "(sigma_len != 0 && sigma_len != positions_len) || (adv_len != 0 && adv_len != positions_len)", "needs one sigma and adv per period (or none)"},
	{"ml_finance.liquidity_estimates", "close_len != volume_len || window < 2", "needs one volume per close and window >= 2"},
	{"ml_finance.net_of_costs", "gross_len != cost_len", "needs one cost per gross return"},
	// constructors of models whose library pointer is the handle
	{"ml_finance.ca_new", "_ca_config_bad(a_config) || _ca_too_large(a_config)", "n_chars, n_factors and the hidden widths must be positive, l1 >= 0, at most 2^28 values per weight matrix and 1024 hidden layers"},
	{"ml_finance.new_multi_asset_env", "_env_bad(a_prices, a_volumes, n_assets, n_indicators, window, a_action_defs) || (n_assets > 0 && n_indicators >= 0 && !_fits(window, n_assets, n_indicators + 2))", "needs n_assets >= 1, window >= 1, n_indicators >= 0, prices of more than window days for every asset, one volume per price and n_assets weights per action, an observation of at most 2^28 values"},
	{"ml_finance.nbeats_new", "config_input_size <= 0 || config_horizon <= 0 || config_blocks <= 0 || config_layers <= 0 || config_layer_size <= 0 || (config_interpretable != 0 && (config_seasonality_layer_size <= 0 || config_harmonics <= 0 || config_degree < 0)) || _nbeats_too_large(config_input_size, config_horizon, config_blocks, config_layers, config_layer_size, config_seasonality_layer_size, config_degree, config_harmonics, config_interpretable != 0)", "the sizes must be positive (interpretable: also seasonality_layer_size and harmonics, degree >= 0), at most 1024 blocks and layers and 2^28 values per matrix"},
	{"ml_finance.neural_sdf_new", "config_input_size <= 0 || config_hidden_size <= 0 || config_num_assets <= 0 || config_num_layers < 0 || !(config_epsilon >= 0) || !(config_variance_penalty >= 0) || _net_too_large(config_num_layers, config_hidden_size, {config_input_size, config_hidden_size}) || config_num_assets > 1 << 28", "the sizes must be positive, epsilon and variance_penalty >= 0, at most 1024 layers and 2^28 weights"},
	{"ml_finance.patchtst_new", "!(config_input_size >= config_patch_len && config_patch_len > 0 && config_stride > 0 && config_horizon > 0) || config_n_heads <= 0 || config_d_model <= 0 || config_d_model % config_n_heads != 0 || config_d_ff <= 0 || config_n_layers <= 0 || config_channels <= 0 || _patchtst_too_large(config_input_size, config_horizon, config_patch_len, config_stride, config_d_model, config_d_ff, config_n_layers, config_channels)", "needs input_size >= patch_len > 0, stride, horizon, d_ff, n_layers and channels > 0, d_model a positive multiple of n_heads, at most 1024 layers and 2^28 values per matrix (also input_size * patches * patch_len)"},
	{"ml_finance.new_timegan", "seq_len < 2 || feature_dim <= 0 || latent_dim <= 0 || hidden_dim <= 0 || _net_too_large(1, 2 * hidden_dim, {feature_dim, 4 * hidden_dim}, {latent_dim, 4 * hidden_dim}) || seq_len > 1 << 28", "needs seq_len >= 2 and positive sizes, at most 2^28 values per weight matrix"},
	{"ml_finance.deep_hedger_new", "config_state_size <= 0 || config_hidden_size <= 0 || config_num_layers < 0 || config_num_assets < 0 || _net_too_large(config_num_layers, config_hidden_size, {config_state_size, config_hidden_size}, {config_hidden_size, config_num_assets})", "state_size and hidden_size must be positive, num_layers and num_assets not negative, at most 1024 layers and 2^28 weights"},
	{"ml_finance.new_ppo_agent", "obs_dim <= 0 || action_space <= 0 || hidden_dim <= 0 || _net_too_large(1, 1, {obs_dim, hidden_dim}, {hidden_dim, action_space})", "obs_dim, action_space and hidden_dim must be positive, at most 2^28 values per weight matrix"},
	{"ml_finance.new_rollout_buffer", "capacity < 0 || capacity > 1 << 24", "capacity must not be negative, nor above 2^24"},
	{"ml_finance.ca_gradients", "_ca_misfit(m, p)", "needs panels with n_chars characteristics (and lambda empty or of n_factors values)"},
	{"ml_finance.ca_mse", "_ca_misfit(m, p, a_lambda)", "needs panels with n_chars characteristics (and lambda empty or of n_factors values)"},
	{"ml_finance.ca_factors", "_ca_misfit(m, p)", "needs panels with n_chars characteristics (and lambda empty or of n_factors values)"},
	{"ml_finance.ca_mean_factor", "_ca_misfit(m, p)", "needs panels with n_chars characteristics (and lambda empty or of n_factors values)"},
	{"ml_finance.ca_r2", "_ca_misfit(m, p, a_lambda)", "needs panels with n_chars characteristics (and lambda empty or of n_factors values)"},
	{"finance.make_sobol", "dims < 1 || dims > 2048", "needs 1 to 2048 dimensions"},
	{"finance.mc_generate_sobol_normals", "n_paths < 0 || n_steps < 1 || n_factors < 1 || n_steps > 2048 || n_factors > 2048 || n_steps * n_factors > 2048 || !_fits(n_paths, n_steps * n_factors)", "needs n_paths >= 0 and 1 <= n_steps * n_factors <= 2048 (the values at most 2^28)"},
	{"finance.sobol_next", "i64(len(a_out)) < i64(s.value.dims) || s.value.index >= (1 << 32) - 1", "needs room for dims values, and the sequence ends at point 2^32 - 1"},
	{"ml.grid_search_decision_tree", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"decision_tree\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_elastic_net", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"elastic_net\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_gradient_boosting", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"gradient_boosting\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_kernel_svm", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"kernel_svm\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_knn", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"knn\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_lasso", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"lasso\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_linear_svm", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"linear_svm\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_logistic", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"logistic\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_random_forest", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"random_forest\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_ridge", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"ridge\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml.grid_search_svr", "n_splits < 2 || n_splits > X_rows || i64(len(a_y)) != X_rows || _ml_grid_bad(\"svr\", a_y, n_splits, a_param_grid)", "needs one y per row of X, 2 <= n_splits <= rows, and every candidate valid on the training rows of every fold (the model's own conditions)"},
	{"ml_finance.label_concurrency", "_labels_bad(a_labels, n_bars)", "needs n_bars in 0 ..= 2^28 and label spans inside 0 ..< n_bars"},
	{"ml_finance.sequential_bootstrap", "_labels_bad(a_labels, n_bars) || n_draws > 1 << 28 || (len(a_labels) == 0 && n_draws > 0)", "needs labels with spans inside 0 ..< n_bars (n_bars, n_draws at most 2^28)"},
	{"finance.bates_prices_cos", "len(a_out) != len(a_strikes)", "needs one out value per strike"},
	{"finance.schedule_reference_period", "k < 0 || k + 1 >= i64(len(s.value.dates))", "needs k in 0 ..< the schedule's periods"},
	{"finance.hw_mc_cap_option", "n_caplets < 1 || i64(len(a_T_start)) < n_caplets || i64(len(a_T_end)) < n_caplets || i64(len(a_delta)) < n_caplets || n_paths < 1 || !_fits(n_paths, n_caplets, 4)", "needs n_caplets >= 1 with as many start, end and delta values, and n_paths >= 1"},
	{"finance.hw2_mc_cap_option", "n_caplets < 1 || i64(len(a_T_start)) < n_caplets || i64(len(a_T_end)) < n_caplets || i64(len(a_delta)) < n_caplets || n_paths < 1 || !_fits(n_paths, n_caplets, 4)", "needs n_caplets >= 1 with as many start, end and delta values, and n_paths >= 1"},
	{"finance.hw_mc_floor_option", "n_floorlets < 1 || i64(len(a_T_start)) < n_floorlets || i64(len(a_T_end)) < n_floorlets || i64(len(a_delta)) < n_floorlets || n_paths < 1 || !_fits(n_paths, n_floorlets, 4)", "needs n_floorlets >= 1 with as many start, end and delta values, and n_paths >= 1"},
	{"finance.hw_mc_swaption_option", "n_paths < 1 || n_paths > 1 << 22 || !(delta > 0) || !(T_maturity > T_exp) || !(T_exp >= 0) || (T_maturity - T_exp) / delta > 10000", "needs 1 <= n_paths <= 2^22, delta > 0, 0 <= T_exp < T_maturity and at most 10000 payments"},
	{"finance.hw2f_mc_bermudan_option", "n_paths < 1 || n_paths > 1 << 22 || !(delta > 0) || !(maturity >= 0) || maturity / delta > 10000 || len(a_exercise_dates) > 10000", "needs 1 <= n_paths <= 2^22, delta > 0, a maturity >= 0 with at most 10000 payments, at most 10000 exercise dates"},
	{"finance.hw2f_swaption_price_strip", "n_swaptions < 0 || n_swaptions > i64(len(a_swaptions))", "needs n_swaptions in 0 ..= the swaptions given"},
	{"finance.calibrate_hull_white_2f_joint", "n_caplets < 0 || n_swaptions < 0 || i64(min(len(a_cap_market), len(a_cap_T_start), len(a_cap_T_end), len(a_cap_F), len(a_cap_K), len(a_cap_P))) < n_caplets || i64(min(len(a_swaption_specs), len(a_swaption_market))) < n_swaptions", "needs n_caplets values in every cap array and n_swaptions specs and market prices"},
	{"finance.make_schedule", "_schedule_bad(effective, termination, tenor_n, w_finance.TimeUnit(tenor_unit), first_date, next_to_last_date)", "needs effective < termination, stub dates between them, a tenor >= 0 and at most 10000 periods"},
	{"finance.make_standard_cds", "_standard_cds_bad(trade_date, tenor_n, w_finance.TimeUnit(tenor_unit), w_finance.DateGenerationRule(rule)) || cash_settlement_days < 0 || cash_settlement_days > 10000", "needs a tenor of 1 to 1200 units (at most 10000 quarterly periods) whose maturity is after the trade date, cash_settlement_days of 0 to 10000"},
	{"finance.make_dated_swap", "_swap_conv_bad(a_conv) || _swap_tenor_bad(tenor_n, w_finance.TimeUnit(tenor_unit), a_conv)", "needs tenors of at least 1 (the swap's at most 1200), lags of 0 to 10000 and at most 10000 periods per leg"},
	{"finance.bootstrap_yield_curve_dated", "_dated_bootstrap_bad(a_quotes, a_conv)", "needs quote tenors of 1 to 1200 units (at most 10000 periods per leg), convention tenors of at least 1 and lags of 0 to 10000"},
	{"finance.dated_swap_last_relevant_date", "len(swap.value.float_schedule.dates) < 2 || len(swap.value.fixed_schedule.dates) < 1", "needs a swap with at least one floating period"},
	{"finance.garch_out_of_sample", "n_train < 1 || n_train > i64(len(a_returns)) || p < 0 || q < 0 || p + q < 1 || refit_every < 0", "needs 1 <= n_train <= the returns, p, q >= 0 with p + q >= 1 and refit_every >= 0"},
	{"finance.garch_risk_metrics", "p < 0 || q < 0 || p + q < 1 || refit_every < 0 || !(train_fraction > 0 && train_fraction <= 1)", "needs p, q >= 0 with p + q >= 1, refit_every >= 0 and train_fraction in (0, 1]"},
	{"ml.cv_folds", "k < 2 || k > n || n > 1 << 28", "needs 2 <= k <= n (n at most 2^28)"},
	{"ml.ridge_cv", "_lambdas_bad(a_lambdas) || i64(len(a_y)) != X_rows || k < 2 || k > X_rows", "needs lambdas >= 0, one y per row of X and 2 <= k <= rows"},
	{"ml.lasso_cv", "_lambdas_bad(a_lambdas) || i64(len(a_y)) != X_rows || k < 2 || k > X_rows || _over(max_iter)", "needs lambdas >= 0, one y per row of X, 2 <= k <= rows, max_iter at most 2^24"},
	{"ml_finance.orchestrator_mark_to_market", "len(a_returns) != state.value.n_assets", "needs one return per asset of the state"},
	{"ml_finance.generate_quotes", "len(a_prices) < state.value.n_assets", "needs a price per asset of the state"},
	{"ml_finance.compute_rebalance_trades", "len(a_target_weights) < state.value.n_assets || len(a_prices) < state.value.n_assets", "needs a target weight and a price per asset of the state"},
	{"ml_finance.ca_fit", "_ca_misfit(m, train) || _ca_misfit(m, valid) || _over(epochs)", "needs panels with n_chars characteristics (and lambda empty or of n_factors values), epochs at most 2^24"},
	{"ml_finance.train_embedder_recovery", "batch_size < 1 || _timegan_too_large(tg, batch_size)", "needs batch_size >= 1 (batch_size * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.train_supervisor", "batch_size < 1 || _timegan_too_large(tg, batch_size)", "needs batch_size >= 1 (batch_size * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.train_generator", "batch_size < 1 || _timegan_too_large(tg, batch_size)", "needs batch_size >= 1 (batch_size * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.train_embedder_joint", "batch_size < 1 || _timegan_too_large(tg, batch_size)", "needs batch_size >= 1 (batch_size * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.train_discriminator", "batch_size < 1 || _timegan_too_large(tg, batch_size)", "needs batch_size >= 1 (batch_size * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.timegan_train_joint_step", "batch_size < 1 || _timegan_too_large(tg, batch_size)", "needs batch_size >= 1 (batch_size * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.generate_synthetic_data", "n_sequences < 0 || _timegan_too_large(tg, n_sequences)", "needs n_sequences >= 0 (n_sequences * seq_len * the widest layer at most 2^28)"},
	{"ml_finance.build_multi_asset_obs", "_obs_bad(t_env, step_idx, a_curr_prices)", "needs one current price per asset and step_idx - window + 1 before the last day"},
	{"ml_finance.token_forecaster_new", "_token_forecaster_config_bad(config_context_length, config_prediction_length, config_n_tokens, config_low, config_high, config_d_model, config_num_heads, config_d_ff, config_num_layers, config_dropout) || _transformer_too_large(config_num_layers, config_d_model, config_d_ff)", "needs positive window lengths and model sizes, d_model a multiple of num_heads, dropout in [0, 1), n_tokens 0 or at least 5, and low < high (or both 0), at most 1024 layers and 2^28 weights"},
	{"ml_finance.token_forecaster_sample", "_token_sample_bad(a_context_values, n_samples, model)", "needs a non-empty context without NaN and n_samples >= 1 (n_samples * the model's positions * d_model at most 2^28)"},
	{"behavioral_finance.compute_anchoring_signal", "lookback < 1", "needs lookback >= 1"},
	{"behavioral_finance.long_short_portfolio", "!(fraction > 0 && fraction <= 0.5)", "needs fraction in (0, 0.5]"},
	{"behavioral_finance.overlapping_strategy_returns", "hold < 1 || skip < 0 || weights_count != returns_count || _rows_differ(a_weights, a_returns)", "needs hold >= 1, skip >= 0 and weights and returns of the same shape"},
	{"behavioral_finance.behavioral_kalman_filter", "anchors_len != 0 && anchors_len != observations_len", "needs one anchor per observation (or none)"},
	{"behavioral_finance.behavioral_heston_precompute", "!(S > 0 && K > 0 && T > 0) || n_grid < 2 || !(heston_params_v0 >= 0 && heston_params_theta >= 0 && heston_params_v0 + heston_params_theta > 0) || !_all_finite({S, K, T, r, heston_params_v0, heston_params_kappa, heston_params_theta, heston_params_sigma, heston_params_rho}) || n_int < 1", "needs S, K, T > 0 and n_grid >= 2, finite parameters with v0, theta >= 0 and not both 0, and n_int >= 1"},
	{"behavioral_finance.behavioral_heston_price", "!(S > 0 && K > 0 && T > 0) || n_grid < 2 || !(heston_params_v0 >= 0 && heston_params_theta >= 0 && heston_params_v0 + heston_params_theta > 0) || !_all_finite({S, K, T, r, heston_params_v0, heston_params_kappa, heston_params_theta, heston_params_sigma, heston_params_rho}) || n_int < 1", "needs S, K, T > 0 and n_grid >= 2, finite parameters with v0, theta >= 0 and not both 0, and n_int >= 1"},
	{"behavioral_finance.bsv_price_coefficients", "!(p_delta > 0)", "needs delta > 0"},
	{"behavioral_finance.bsv_simulate_path", "!(p_delta > 0)", "needs delta > 0"},
	{"behavioral_finance.bsv_sufficient_conditions", "!(p_delta > 0)", "needs delta > 0"},
	{"behavioral_finance.reference_price", "prices_len != turnover_len || window < 1", "needs one turnover per price and window >= 1"},
	{"behavioral_finance.capital_gains_overhang", "prices_len != turnover_len || window < 1", "needs one turnover per price and window >= 1"},
	{"behavioral_finance.odean_disposition", "_odean_bad(a_trades, a_prices)", "needs prices of one length, trades on its days and assets, and no sale larger than the position"},
	{"behavioral_finance.xcapm_solve", "!(p_r > 0 && p_gamma > 0 && p_sigma_D > 0 && p_beta > 0 && p_mu >= 0 && p_mu <= 1)", "needs r, gamma, sigma_D, beta > 0 and mu in [0, 1]"},
	{"behavioral_finance.xcapm_price_change_covariance", "!(t2 >= t1 && t3 >= t2)", "needs t1 <= t2 <= t3"},
	{"behavioral_finance.xcapm_simulate", "z_len % 2 != 0 || !(dt > 0)", "needs two normals per step and dt > 0"},
	{"behavioral_finance.cross_sectional_dispersion", "_ragged(a_returns) || (market_len != 0 && market_len != i64(len(a_returns[0])))", "needs returns of one length and one market return per period (or none)"},
	{"behavioral_finance.christie_huang_regression", "cssd_len != market_len || !(tail > 0 && tail < 0.5)", "needs one market return per CSSD and tail in (0, 0.5)"},
	{"behavioral_finance.cck_regression", "csad_len != market_len", "needs one market return per CSAD"},
	{"behavioral_finance.hong_stein_ar_radius", "j < 1 || !_all_finite({phi})", "needs j >= 1 and a finite phi"},
	{"behavioral_finance.hong_stein_stationary", "j < 1 || !_all_finite({phi})", "needs j >= 1 and a finite phi"},
	{"behavioral_finance.hong_stein_impulse", "p_z < 1 || p_j < 1 || n < 0", "needs z, j >= 1 and n >= 0"},
	{"behavioral_finance.hong_stein_autocovariances", "p_z < 1 || p_j < 1 || max_lag < 0 || _hs_phi_bad(phi, p_j)", "needs z, j >= 1, max_lag >= 0 and a finite phi whose largest root is not within 1e-6 of 1"},
	{"behavioral_finance.hong_stein_pricing_error_sd", "p_z < 1 || p_j < 1 || _hs_phi_bad(phi, p_j)", "needs z, j >= 1 and a finite phi whose largest root is not within 1e-6 of 1"},
	{"behavioral_finance.hong_stein_best_response", "p_z < 1 || p_j < 1 || _hs_phi_bad(phi, p_j)", "needs z, j >= 1 and a finite phi whose largest root is not within 1e-6 of 1"},
	{"behavioral_finance.hong_stein_simulate", "p_z < 1 || p_j < 1", "needs z, j >= 1"},
	{"behavioral_finance.hong_stein_equilibrium", "p_z < 1 || p_j < 1 || !(p_gamma > 0) || !(p_sigma > 0) || !(step >= 1e-6 && step <= 1)", "needs z, j >= 1 and gamma, sigma > 0 and step in [1e-6, 1]"},
	{"behavioral_finance.trailing_sum", "window < 1", "needs window >= 1"},
	{"behavioral_finance.trailing_weighted_mean", "x_len != w_len || window < 1", "needs one weight per value and window >= 1"},
	{"behavioral_finance.sentiment_index", "proxies_count < 2 || _ragged(a_proxies) || (use_len != 0 && use_len != i64(len(a_proxies[0])))", "needs at least two proxies of one length and one use flag per period (or none)"},
	{"behavioral_finance.sentiment_select_lags", "current_count < 1 || lagged_count != current_count || _ragged(a_current) || _ragged(a_lagged) || len(a_current[0]) != len(a_lagged[0]) || (use_len != 0 && use_len != i64(len(a_current[0])))", "needs as many lagged as current proxies, all of one length, and one use flag per period (or none)"},
	{"behavioral_finance.sentiment_conditional_returns", "returns_len != sentiment_len", "needs one sentiment value per return"},
	{"behavioral_finance.salience_weights", "m_len != r_len || out_len != r_len || !(theta > 0 && delta > 0 && delta <= 1) || !_all_finite(a_r) || !_all_finite(a_m)", "needs one market return and one weight per return, theta > 0 and delta in (0, 1], all returns finite"},
	{"behavioral_finance.salience_value", "m_len != r_len || !(theta > 0 && delta > 0 && delta <= 1) || !_all_finite(a_r) || !_all_finite(a_m)", "needs one market return per return, theta > 0 and delta in (0, 1], all returns finite"},
	{"behavioral_finance.salience_theory_value", "_months_bad(a_returns, a_months) || (market_len != 0 && market_len != i64(len(a_returns[0]))) || !(theta > 0 && delta > 0 && delta <= 1)", "needs returns of one length, increasing month bounds within them, one market return per day (or none), theta > 0 and delta in (0, 1]"},
	{"behavioral_finance.max_daily_return", "_months_bad(a_returns, a_months) || n < 1", "needs returns of one length, increasing month bounds within them and n >= 1"},
	{"behavioral_finance.past_return", "lookback < 1 || skip < 0 || (market_len != 0 && _rows_len_bad(a_returns, market_len))", "needs lookback >= 1, skip >= 0 and one market return per period (or none)"},
	{"behavioral_finance.information_discreteness", "_months_bad(a_daily, a_months) || lookback < 1 || skip < 0", "needs returns of one length, increasing month bounds within them, lookback >= 1 and skip >= 0"},
	{"behavioral_finance.quantile_groups", "n_groups < 1 || out_len != values_len", "needs n_groups >= 1 and one group per value"},
	{"behavioral_finance.double_sort", "n1 < 1 || n2 < 1 || second_len != first_len || out_g1_len != first_len || out_g2_len != first_len", "needs n1, n2 >= 1 and one second value and two groups per value"},
	{"behavioral_finance.double_sort_portfolio", "n1 < 2 || g < 0 || g >= n2 || second_len != first_len", "needs n1 >= 2, g in [0, n2) and one second value per value"},
	{"behavioral_finance.dssw_price_slope", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_price_risk", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_price", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_mean_price", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_price_variance", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_demands", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_expected_excess_return", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_conditional_return_gap", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_expected_return_gap", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_critical_shares", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1"},
	{"behavioral_finance.dssw_simulate", "!(p_r > 0 && p_gamma > 0 && p_mu >= 0 && p_mu <= 1 && p_sigma >= 0 && p_sigma_eps >= 0 && abs(p_phi) < 1) || (eps_len != 0 && eps_len != rho_len)", "needs r > 0, gamma > 0, mu in [0, 1], sigma >= 0, sigma_eps >= 0 and |phi| < 1, and one shock per period (or none)"},
	{"behavioral_finance.prospect_metrics", "weights_len != returns_data_cols", "needs one weight per column of returns_data"},
	{"behavioral_finance.shortfall_probability", "mu_len != weights_len || cov_rows != weights_len || cov_cols != weights_len", "needs mu and an n x n cov for n weights"},
	{"behavioral_finance.bpt_optimize", "_bpt_bad(mu_len, cov_rows, cov_cols, a_accounts) || _spd_bad(a_cov)", "needs a positive definite n x n cov for n means and accounts with shares summing to 1, probabilities in (0, 1) and universes of n flags holding an asset"},
	{"behavioral_finance.prospect_lognormal_grid", "!(S > 0 && K > 0 && T > 0 && sigma > 0) || n_points < 2", "needs S, K, T, sigma > 0 and n_points >= 2"},
	{"behavioral_finance.prospect_theory_price", "!(S > 0 && K > 0 && T > 0 && sigma > 0) || n_points < 2 || !(params_alpha > 0 && params_beta > 0 && params_lambda > 0)", "needs S, K, T, sigma > 0, n_points >= 2 and alpha, beta, lambda > 0"},
	{"behavioral_finance.prospect_price_precomputed", "!(params_alpha > 0 && params_beta > 0 && params_lambda > 0)", "needs alpha, beta, lambda > 0"},
	{"behavioral_finance.prospect_option_value", "!(params_alpha > 0 && params_beta > 0 && params_lambda > 0)", "needs alpha, beta, lambda > 0"},
	{"behavioral_finance.tk_value", "window < 1 || (benchmark_len != 0 && benchmark_len != returns_len)", "needs window >= 1 and one benchmark return per return (or none)"},
	{"linalg.axpy_simd", "x_len != out_y_len", "x and y need the same length"},
	{"linalg.chol_solve", "_n2_bad(n, l_len) || out_b_len < n", "needs n >= 0, n * n values in l and n in b"},
	{"linalg.lower_solve", "_n2_bad(n, l_len) || out_b_len < n", "needs n >= 0, n * n values in l and n in b"},
	{"linalg.lower_t_solve", "_n2_bad(n, l_len) || out_b_len < n", "needs n >= 0, n * n values in l and n in b"},
	{"linalg.chol_inverse", "_n2_bad(n, l_len) || _n2_bad(n, out_inv_len)", "needs n >= 0 and n * n values in l and out_inv"},
	{"linalg.lower_solve_matrix", "_n2_bad(n, l_len) || _nk_bad(n, ncol, out_b_len)", "needs n >= 0, ncol >= 0, n * n values in l and n * ncol in b"},
	{"linalg.lu_solve_factored", "_n2_bad(n, lu_len) || piv_len < n || out_b_len < n || _idx_bad(transmute([]int)a_piv[:n], n)", "needs n >= 0, n * n values in lu, n in b and n pivots in [0, n)"},
	{"linalg.ger_simd", "x_len != out_A_rows || y_len != out_A_cols", "needs len(x) rows and len(y) columns in A"},
	{"linalg.matmul_nn_acc_simd", "a_cols != b_rows || out_rows != a_rows || out_cols != b_cols", "needs a.cols == b.rows and out of a.rows x b.cols"},
	{"linalg.matmul_nt_acc_simd", "a_cols != b_cols || out_rows != a_rows || out_cols != b_rows", "needs a.cols == b.cols and out of a.rows x b.rows"},
	{"linalg.matmul_tn_acc_simd", "a_rows != b_rows || out_rows != a_cols || out_cols != b_cols", "needs a.rows == b.rows and out of a.cols x b.cols"},
	{"linalg.rotate_pair_simd", "length < 0 || length > out_col_p_len || length > out_col_q_len", "needs 0 <= length <= the lengths of col_p and col_q"},
	{"linalg.vec_add_simd", "a_len != b_len || a_len != out_len", "a, b and out need the same length"},
	{"linalg.vec_sub_simd", "a_len != b_len || a_len != out_len", "a, b and out need the same length"},
	{"linalg.vec_mul_simd", "a_len != b_len || a_len != out_len", "a, b and out need the same length"},
	{"linalg.vec_fma_inplace_simd", "a_len != b_len || a_len != out_c_len", "a, b and c need the same length"},
	{"linalg.vec_relu_backward_simd", "grad_out_len != a_in_len || grad_out_len != out_grad_in_len", "grad_out, a_in and grad_in need the same length"},
	{"linalg.vec_sigmoid_backward_simd", "grad_len != a_len || grad_len != out_len", "grad, a and out need the same length"},
	{"linalg.vec_tanh_backward_simd", "grad_len != a_len || grad_len != out_len", "grad, a and out need the same length"},
	{"linalg.vec_sub_inplace_simd", "out_a_len != b_len", "a and b need the same length"},
	{"linalg.vec_neg_simd", "a_len != out_len", "a and out need the same length"},
	{"linalg.vec_relu_simd", "a_len != out_len", "a and out need the same length"},
	{"linalg.vec_sigmoid_simd", "a_len != out_len", "a and out need the same length"},
	{"linalg.vec_tanh_simd", "a_len != out_len", "a and out need the same length"},
	{"linalg.vec_leaky_relu_simd", "a_len != out_len", "a and out need the same length"},
	{"linalg.vec_scale_simd", "a_len != out_len", "a and out need the same length"},
	{"optimize.adam_update", "g_len < out_w_len || out_m_len < out_w_len || out_v_len < out_w_len", "g, m and v need at least len(w) values"},
	{"optimize.rmsprop_update", "g_len < out_w_len || out_v_len < out_w_len", "g and v need at least len(w) values"},
	{"optimize.sgd_update", "g_len < out_w_len || out_velocity_len < out_w_len", "g and velocity need at least len(w) values"},
	{"bayes.params_constrain", "x_len != i64(l.value.dim) || out_values_len != i64(l.value.n_values)", "needs dim values in x and n_values in values"},
	{"bayes.params_draws", "r.value.dim != l.value.dim", "the draws need the layout's dim coordinates"},
	{"bayes.bayes_arma_log_likelihood", "x_len != i64(m.value.dim)", "x needs the model's dim values"},
	{"bayes.bayes_garch_log_likelihood", "x_len != i64(m.value.dim)", "x needs the model's dim values"},
	{"bayes.bayes_mvreg_log_likelihood", "x_len != i64(m.value.dim)", "x needs the model's dim values"},
	{"bayes.bayes_glm_log_prior", "x_len != i64(m.value.dim)", "x needs the model's dim values"},
	{"bayes.bayes_glm_natural", "x_len != i64(m.value.dim)", "x needs the model's dim values"},
	{"bayes.bayes_arma_forecast", "h > 1_000_000", "h is at most 1000000"},
	{"bayes.bayes_garch_forecast", "h > 1_000_000", "h is at most 1000000"},
	{"bayes.dlm_forecast", "h > 1_000_000", "h is at most 1000000"},
	{"bayes.dlm_predict", "h > 1_000_000", "h is at most 1000000"},
	{"bayes.bma_predict", "x_new_len != i64(r.value.p)", "x_new needs one value per predictor"},
	{"bayes.linear_coefficient", "j < 0 || j >= i64(post.value.k)", "no such coefficient"},
	{"bayes.linear_mean_response", "x_new_len != i64(post.value.k)", "x_new needs one value per coefficient"},
	{"bayes.linear_predictive", "x_new_len != i64(post.value.k)", "x_new needs one value per coefficient"},
	{"bayes.lbfgs_normal_draw", "u_len != i64(a.value.dim) || out_len != u_len", "u and out need dim values"},
	{"bayes.params_gradient", "x_len != i64(l.value.dim) || dvalues_len != i64(l.value.n_values) || grad_len != i64(l.value.dim)", "needs dim values in x and grad and n_values in dvalues"},
	{"bayes.params_unconstrain", "out_x_len != i64(l.value.dim) || values_len != i64(l.value.n_values)", "needs dim values in x and n_values in values"},
	{"bayes.lbfgs_normal_cov", "_n2_bad(i64(a.value.dim), out_len)", "out needs dim * dim values"},
	{"finance.heston_prices_cos", "out_len != strikes_len", "out needs one value per strike"},
	{"finance.heston_prices_same_expiry", "out_len != strikes_len", "out needs one value per strike"},
	{"finance.merton_prices_cos", "out_len != strikes_len", "out needs one value per strike"},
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
	{"analytics.engle_granger", "_eg_bad(a_y0, a_y1, trend)", "y1 needs at least one series, at most 11, each as long as y0, and y0 more values than the regressors plus 2"},
	{"analytics.seasonal_decompose", "_decompose_bad(a_x, period, model == .Multiplicative)", "needs period >= 2 and two full periods of finite values (positive for the multiplicative model)"},
	{"analytics.stl_decompose", "_stl_bad(len(a_x), params_period, params_seasonal, params_trend, params_low_pass) || _count_bad(params_seasonal_jump, params_trend_jump, params_low_pass_jump, params_inner_iter, params_outer_iter)", "needs period >= 2, two full periods, and odd windows >= 3 where given, jumps and iterations >= 0"},
	{"analytics.garch_fit", "p < 0 || q < 0 || p + q < 1 || max_iter > 1 << 20", "needs p, q >= 0 and p + q >= 1, max_iter at most 2^20"},
	{"analytics.create_garch_volatility", "p < 0 || q < 0 || p + q < 1", "needs p, q >= 0 and p + q >= 1"},
	{"analytics.holt_winters_filter", "_hw_bad(a_y, spec_trend, spec_damped, spec_seasonal, spec_period) || (spec_seasonal != .None && i64(len(a_params.season0)) != spec_period)", "needs two full seasons (at least 4 values), period >= 2 for a season, a trend to damp, positive values for multiplicative seasonality, one initial seasonal state per period"},
	{"analytics.holt_winters_fit", "_hw_bad(a_y, spec_trend, spec_damped, spec_seasonal, spec_period)", "needs two full seasons (at least 4 values), period >= 2 for a season, a trend to damp, positive values for multiplicative seasonality"},
	{"finance.build_lv_surface_from_heston", "num_strikes < 3 || num_expiries < 3 || !(0 < strike_lo && strike_lo < strike_hi) || !(2 * max_expiry / f64(num_expiries) > 1.0 / 365)", "needs at least 3 strikes and 3 expiries, 0 < strike_lo < strike_hi, and max_expiry > num_expiries / 730"},
	{"finance.factor_analysis", "n_factors < 1 || _return_rows_bad(a_data) || max_iter < 1 || !_rows_finite(a_data)", "need n_factors >= 1 and at least 2 rows (observations) of equal length, no variable constant, finite, and max_iter >= 1"},
	{"finance.factor_analysis_df", "n_factors < 1 || _factor_frame_bad(df, a_cols)", "need n_factors >= 1, Int, Float or Bool columns of df and at least 2 rows, no column constant"},
	{"finance.compute_factor_scores", "_factor_scores_bad(a_data, fa)", "need at least 2 rows (observations) of fa's variables, none constant, whose correlation matrix is positive definite"},
	{"finance.compute_factor_scores_df", "_factor_frame_bad(df, a_cols, fa)", "need Int, Float or Bool columns of df, one per variable of fa, and at least 2 rows, no column constant, whose correlation matrix is positive definite"},
	{"finance.varimax_rotation", "_ragged(a_loadings) || len(a_loadings[0]) == 0", "needs a row per factor, each with the loadings of the same variables"},
	{"finance.factor_model_covariance", "len(a_assets_data) < 2 || len(a_factors_data) != len(a_assets_data) || _ragged(a_assets_data) || _ragged(a_factors_data) || len(a_assets_data[0]) == 0 || len(a_factors_data[0]) == 0", "needs at least 2 rows (observations) of equal length, and as many rows of factors"},
	{"finance.hw_price_cap_floor_strip", "len(a_T_start) == 0 || len(a_T_end) != len(a_T_start) || len(a_delta) != len(a_T_start)", "needs as many start, end and delta values, at least one"},
	{"finance.decompose_risk", "_return_rows_bad(a_returns_data) || !_rows_finite(a_returns_data) || n_factors < 1", "need at least 2 rows (observations) of equal length, no asset constant, all finite, and n_factors >= 1"},
	{"stats.ecdf_band", "_over(n)", "n must be at most 2^24"},
	{"stats.kde", "_over(i64(a_options.bins))", "options.bins must be at most 2^24"},
	{"stats.betareg", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.betareg_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.fine_gray", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.fine_gray_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.cox_ph", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.cox_ph_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.concordance_index", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.gev_regression", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.factanal", "_over(i64(a_options.rotation.max_iter))", "options.rotation.max_iter must be at most 2^24"},
	{"stats.factanal_from_cov", "_over(i64(a_options.rotation.max_iter))", "options.rotation.max_iter must be at most 2^24"},
	{"stats.factanal_from_df", "_over(i64(a_options.rotation.max_iter))", "options.rotation.max_iter must be at most 2^24"},
	{"stats.gam", "_over(i64(a_options.max_iter), i64(a_options.bf_max_iter))", "options.max_iter and options.bf_max_iter must be at most 2^24"},
	{"stats.gam_from_df", "_over(i64(a_options.max_iter), i64(a_options.bf_max_iter))", "options.max_iter and options.bf_max_iter must be at most 2^24"},
	{"stats.gee", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.gee_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.glm", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.glm_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.glmm", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.glmm_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.linear_contrasts", "_over(i64(a_options.mvt.max_evaluations))", "options.mvt.max_evaluations must be at most 2^24"},
	{"stats.glm_contrasts", "_over(i64(a_options.mvt.max_evaluations))", "options.mvt.max_evaluations must be at most 2^24"},
	{"stats.glm_pairwise", "_over(i64(a_options.mvt.max_evaluations))", "options.mvt.max_evaluations must be at most 2^24"},
	{"stats.mixed_lm", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.mixed_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.mnlogit", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.mnlogit_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.glm_step", "_over(i64(a_options.max_steps))", "options.max_steps must be at most 2^24"},
	{"stats.mvn_probability", "_over(i64(a_options.max_evaluations))", "options.max_evaluations must be at most 2^24"},
	{"stats.mvn_cdf", "_over(i64(a_options.max_evaluations))", "options.max_evaluations must be at most 2^24"},
	{"stats.mvt_probability", "_over(i64(a_options.max_evaluations))", "options.max_evaluations must be at most 2^24"},
	{"stats.mvt_cdf", "_over(i64(a_options.max_evaluations))", "options.max_evaluations must be at most 2^24"},
	{"stats.polr", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.polr_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.rlm", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.rlm_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.rotate_loadings", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.smooth_spline", "_over(i64(a_options.max_iterations))", "options.max_iterations must be at most 2^24"},
	{"stats.smooth_spline_from_df", "_over(i64(a_options.max_iterations))", "options.max_iterations must be at most 2^24"},
	{"stats.loess", "_over(i64(a_options.iterations))", "options.iterations must be at most 2^24"},
	{"stats.loess_from_df", "_over(i64(a_options.iterations))", "options.iterations must be at most 2^24"},
	{"stats.survreg", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.survreg_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.tobit", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.tobit_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.zeroinfl", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.hurdle", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.zeroinfl_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.hurdle_from_df", "_over(i64(a_options.max_iter))", "options.max_iter must be at most 2^24"},
	{"stats.kde_bandwidth", "_over(bins)", "bins must be at most 2^24"},
	{"stats.spec_pgram", "len(a_x) > 0 && !_fits(i64(len(a_x)), 1 + i64(clamp(a_options.pad, 0, 1 << 40)))", "options.pad: the padded series must have at most 2^28 values"},
	{"stats.cross_spectrum", "len(a_x) > 0 && !_fits(i64(len(a_x)), 1 + i64(clamp(a_options.pad, 0, 1 << 40)))", "options.pad: the padded series must have at most 2^28 values"},
	{"stats.welch", "_over(i64(a_options.fft_length))", "options.fft_length must be at most 2^24"},
	{"stats.parallel_analysis", "_over(i64(a_options.iterations)) || !_fits(i64(max(a_options.iterations, 1)), 1 + i64(len(a_x) > 0 ? len(a_x[0]) : 0))", "options.iterations must be at most 2^24, and its eigenvalues at most 2^28"},
	{"stats.parallel_analysis_from_cor", "_over(n_obs, i64(a_options.iterations)) || !_fits(max(n_obs, 1), 1 + i64(len(a_r))) || !_fits(i64(max(a_options.iterations, 1)), 1 + i64(len(a_r)))", "n_obs and options.iterations must be at most 2^24, and their product with the variables at most 2^28"},
	{"stats.beta_binomial_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.beta_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.binomial_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.cauchy_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.chi_squared_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.exponential_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.fisher_f_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.gamma_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.gen_extreme_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.gen_pareto_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.geometric_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.gumbel_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.hypergeometric_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.inverse_gamma_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.kde_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.laplace_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.log_normal_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.logistic_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.negative_binomial_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.noncentral_chi_squared_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.noncentral_f_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.noncentral_t_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.normal_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.pareto_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.poisson_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.scaled_t_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.student_t_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.uniform_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.weibull_sample", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.mv_normal_sample", "_count_bad(n) || !_fits(n, i64(len(a_d.mean)))", "n must be from 0 to 2^24, and the draws at most 2^28 values"},
	{"stats.mv_t_sample", "_count_bad(n) || !_fits(n, i64(len(a_d.loc)))", "n must be from 0 to 2^24, and the draws at most 2^28 values"},
	{"stats.dirichlet_sample", "_count_bad(n) || !_fits(n, i64(len(a_d.alpha)))", "n must be from 0 to 2^24, and the draws at most 2^28 values"},
	{"stats.wishart_sample", "_count_bad(n) || !_fits(n, i64(len(a_d.scale)))", "n must be from 0 to 2^24, and the draws at most 2^28 values"},
	{"stats.inverse_wishart_sample", "_count_bad(n) || !_fits(n, i64(len(a_d.scale)))", "n must be from 0 to 2^24, and the draws at most 2^28 values"},
	{"stats.gaussian_kde_sample", "_count_bad(n) || !_fits(n, i64(k.value.d))", "n must be from 0 to 2^24, and the draws at most 2^28 values"},
	{"stats.kde_grid", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.plotting_positions", "_count_bad(n)", "n must be from 0 to 2^24"},
	{"stats.spec_ar", "_count_bad(n_freq)", "n_freq must be from 0 to 2^24"},
	{"stats.beta_binomial_cdf", "_over(d_n)", "sums over the n + 1 outcomes, so n must be at most 2^24"},
	{"stats.beta_binomial_sf", "_over(d_n)", "sums over the n + 1 outcomes, so n must be at most 2^24"},
	{"stats.beta_binomial_ppf", "_over(d_n)", "sums over the n + 1 outcomes, so n must be at most 2^24"},
	{"stats.beta_binomial_isf", "_over(d_n)", "sums over the n + 1 outcomes, so n must be at most 2^24"},
	{"ml_finance.hmm_fit", "_over(max_iter)", "needs max_iter <= 2^24"},
	{"ml_finance.deep_heston_calibrate", "ivs_len != w_ml_finance.DEEP_HESTON_N_GRID", "needs DEEP_HESTON_N_GRID values in ivs"},
	{"ml_finance.almgren_chriss_solve", "params_n_steps > 1 << 24", "needs n_steps <= 2^24"},
	{"ml_finance.sentiment_analyzer_new", "vocab_size < 1 || d_model < 1 || num_heads < 1 || d_ff < 1 || max_seq_len < 1 || num_layers < 1 || d_model % num_heads != 0 || !_fits(vocab_size, d_model) || !_fits(max_seq_len, d_model) || _transformer_too_large(num_layers, d_model, d_ff)", "needs positive sizes, d_model a multiple of num_heads, at most 1024 layers and 2^28 values per matrix"},
	{"ml_finance.cql_network_new", "config_state_dim < 1 || config_num_actions < 1 || config_hidden_dim < 1 || _net_too_large(1, 1, {config_state_dim, config_hidden_dim}, {config_hidden_dim, config_num_actions})", "needs positive sizes, at most 2^28 values per weight matrix"},
	{"ml_finance.deep_bsde_model_new", "d < 1 || N < 1 || hidden_size < 1 || num_layers < 0 || d >= 1 << 28 || _net_too_large(num_layers, hidden_size, {1 + d, hidden_size})", "needs d, N and hidden_size >= 1, num_layers >= 0, at most 1024 layers and 2^28 weights"},
	{"ml_finance.deep_heston_calibrator_new", "hidden_dim < 1 || _net_too_large(1, hidden_dim, {w_ml_finance.DEEP_HESTON_N_GRID, hidden_dim})", "needs hidden_dim >= 1, at most 2^28 values per weight matrix"},
	{"ml_finance.inception_block_new", "in_channels < 1 || out_channels < 1 || !_fits(in_channels, out_channels) || !_fits(25, out_channels, out_channels)", "needs in_channels and out_channels >= 1 and at most 2^28 values per kernel"},
	{"ml_finance.volatility_forecaster_new", "flat_input < 1 || hidden_size < 1 || _net_too_large(1, hidden_size, {flat_input, hidden_size})", "needs positive sizes, at most 2^28 values per weight matrix"},
	{"ml_finance.hmm_new", "n_states < 1 || !_fits(n_states, n_states)", "needs n_states >= 1, its square at most 2^28"},
	{"ml_finance.orchestrator_init", "n_assets < 1 || n_assets > 1 << 24", "needs 1 <= n_assets <= 2^24"},
	{"ml_finance.average_uniqueness", "_labels_bad(a_labels, concurrency_len)", "needs label spans inside the bars of concurrency"},
	{"ml_finance.sequential_bootstrap_probabilities", "_labels_bad(a_labels, drawn_count_len)", "needs label spans inside the bars of drawn_count"},
	{"ml_finance.return_attribution_weights", "_labels_bad(a_labels, min(close_len, concurrency_len))", "needs label spans inside the bars of close and concurrency"},
	{"ml_finance.frac_diff_min_d", "!(threshold > 0) || !(step > 0) || !(max_d / step <= 1 << 20)", "needs threshold > 0, step > 0 and max_d at most 2^20 steps"},
	{"ml_finance.extract_float_col", "!_numeric_columns(df, {string(col_name)})", "col_name must name an Int or Float column of df"},
	{"ml_finance.kalman_pairs_strategy", "!_numeric_columns(df, {string(col_x), string(col_y)})", "col_x and col_y must name Int or Float columns of df"},
	{"ml_finance.kalman_pairs_grid_search", "!_numeric_columns(df, {string(col_x), string(col_y)})", "col_x and col_y must name Int or Float columns of df"},
	{"ml_finance.ensemble_term_structure_vol", "horizon_days > 1 << 24", "needs horizon_days <= 2^24"},
	{"ml_finance.ensemble_price_and_greeks", "T_years * 252 > 1 << 24", "needs at most 2^24 trading days"},
	{"ml_finance.ipca_predict", "times_len != X_rows || X_cols != i64(m.value.gamma.rows) || (mean_factor == 0 && _idx_bad(transmute([]int)a_times, i64(m.value.factors.cols)))", "needs one date per row of X, the characteristics of the fit and dates inside the fit (unless mean_factor)"},
	{"ml_finance.ipca_r2", "times_len != X_rows || y_len != X_rows || X_cols != i64(m.value.gamma.rows) || _idx_bad(transmute([]int)a_times, i64(m.value.factors.cols))", "needs one date and return per row of X, the characteristics of the fit and dates inside the fit"},
	{"ml_finance.ipca_r2_out_of_sample", "_ipca_bad(X_rows, y_len, a_times) || y_len == 0 || X_cols != i64(m.value.gamma.rows)", "needs one date and return per row of X, an observation on every date and the characteristics of the fit"},
	{"ml_finance.ipca_factor_at", "Z_rows < 1 || Z_cols != i64(m.value.gamma.rows) || r_len != Z_rows || f_len != i64(m.value.n_factors)", "needs at least one row of the characteristics of the fit, one return per row and room for n_factors values"},
	{"ml_finance.cql_backtest", "net.value.fc1.weights.data.rows != w_ml_finance.CQL_STATE_DIM || net.value.fc2.weights.data.cols != 3", "needs a network of 4 state values and 3 actions"},
	{"ml_finance.cql_greedy_action", "state_len != i64(net.value.fc1.weights.data.rows)", "needs state_dim values"},
	{"ml_finance.cql_soft_update", "_cql_differ(main_net, target_net)", "the networks must have the same sizes"},
	{"ml_finance.cql_network_copy", "_cql_differ(src, dst)", "the networks must have the same sizes"},
	{"ml.tree_feature_importance", "_count_bad(n_features)", "needs 0 <= n_features <= 2^24"},
	{"ml.ols_from_df", "len(a_x_names) == 0 || !_numeric_columns(df, a_x_names) || !_numeric_columns(df, {string(y_name)})", "y_name and x_names (at least one) must name Int or Float columns of df"},
	{"ml.gmm_fit", "_ml_counts_bad(a_params)", "max_iter and n_init must be at most 2^24"},
	{"ml.gmm_select", "_ml_counts_bad(a_params)", "max_iter and n_init must be at most 2^24"},
	{"analytics.pca_from_cov", "_uneven(a_cov)", "all rows of cov must have the same length"},
	{"analytics.garch_fit_spec", "max_iter > 1 << 20", "max_iter must be at most 2^20"},
	{"analytics.acf", "max_lag > 1 << 24", "max_lag must be at most 2^24"},
	{"analytics.df_residual_acf", "max_lag > 1 << 24", "max_lag must be at most 2^24"},
	{"analytics.pacf", "max_lag > 1 << 14", "max_lag must be at most 2^14"},
	{"analytics.df_residual_pacf", "max_lag > 1 << 14", "max_lag must be at most 2^14"},
	{"analytics.df_residual_diagnostics", "max_lag > 1 << 14", "max_lag must be at most 2^14"},
	{"analytics.df_acf", "!_numeric_columns(df, {string(col)}) || max_lag > 1 << 24", "col must name an Int or Float column of df, max_lag at most 2^24"},
	{"analytics.df_pacf", "!_numeric_columns(df, {string(col)}) || max_lag > 1 << 14", "col must name an Int or Float column of df, max_lag at most 2^14"},
	{"analytics.arima_fit", "_arma_orders_bad(p, d, q, 0, 0, 0, 0)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.arima_auto", "_arma_orders_bad(max_p, max_d, max_q, 0, 0, 0, 0)", "needs maximum orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.arima_auto_with_tests", "_arma_orders_bad(max_p, 0, max_q, 0, 0, 0, 0)", "needs maximum orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.df_arima_auto_with_tests", "_arma_orders_bad(max_p, 0, max_q, 0, 0, 0, 0)", "needs maximum orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.sarima_auto_with_tests", "_arma_orders_bad(max_p, max_d, max_q, max_P, max_D, max_Q, s)", "needs maximum orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.sarima_fit", "_arma_orders_bad(p, d, q, P, D, Q, s)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.arima_forecast", "_count_bad(d, h) || d > 10000", "needs 0 <= d <= 10000 and 0 <= h <= 2^24"},
	{"analytics.df_residuals", "_count_bad(d)", "needs 0 <= d <= 2^24"},
	{"analytics.inverse_difference", "d > 10000", "d must be at most 10000"},
	{"analytics.sarima_state_space", "_arma_orders_bad(i64(len(a_phi)), 0, i64(len(a_theta)), i64(len(a_Phi)), 0, i64(len(a_Theta)), s)", "needs s >= 0 and at most 2000 states"},
	{"analytics.sarima_expand_to_arma", "_arma_orders_bad(i64(len(a_phi)), 0, i64(len(a_theta)), i64(len(a_Phi)), 0, i64(len(a_Theta)), s)", "needs s >= 0 and at most 2000 states"},
	{"analytics.sarima_innovations", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), i64(len(a_Phi)), D, i64(len(a_Theta)), s)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.sarima_residuals", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), i64(len(a_Phi)), D, i64(len(a_Theta)), s)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.sarima_residual_diagnostics", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), i64(len(a_Phi)), D, i64(len(a_Theta)), s) || max_lag > 1 << 14", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states) and max_lag at most 2^14"},
	{"analytics.df_sarima_residual_diagnostics", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), i64(len(a_Phi)), D, i64(len(a_Theta)), s) || max_lag > 1 << 14", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states) and max_lag at most 2^14"},
	{"analytics.sarima_forecast", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), i64(len(a_Phi)), D, i64(len(a_Theta)), s) || _count_bad(h)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states) and 0 <= h <= 2^24"},
	{"analytics.simulate_sarima_pdqPDQ", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), i64(len(a_Phi)), D, i64(len(a_Theta)), s) || _count_bad(T)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states) and 0 <= T <= 2^24"},
	{"analytics.simulate_arima_pdq", "_arma_orders_bad(i64(len(a_phi)), d, i64(len(a_theta)), 0, 0, 0, 0) || _count_bad(T)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states) and 0 <= T <= 2^24"},
	{"analytics.arma_pq_fundamental_state_space", "_arma_orders_bad(i64(len(a_phi)), 0, i64(len(a_theta)), 0, 0, 0, 0)", "needs at most 2000 states"},
	{"analytics.arima_state_space", "_arma_orders_bad(i64(len(a_phi)), 0, i64(len(a_theta)), 0, 0, 0, 0)", "needs at most 2000 states"},
	{"analytics.arima_loglik", "_arma_orders_bad(i64(len(a_phi)), 0, i64(len(a_theta)), 0, 0, 0, 0)", "needs at most 2000 states"},
	{"analytics.arma22_simulate", "_arma_orders_bad(i64(len(a_phi)), 0, i64(len(a_theta)), 0, 0, 0, 0) || _count_bad(T)", "needs at most 2000 states and 0 <= T <= 2^24"},
	{"analytics.seasonal_difference_with_history", "_arma_orders_bad(0, 0, 0, 0, D, 0, s)", "needs D and s >= 0, at most 10000 and 2^20 in all"},
	{"analytics.seasonal_inverse_difference", "_arma_orders_bad(0, 0, 0, 0, D, 0, s)", "needs D and s >= 0, at most 10000 and 2^20 in all"},
	{"analytics.sarima_inverse_difference", "_arma_orders_bad(0, d, 0, 0, D, 0, s)", "needs orders >= 0 (at most 10000 differences, 2^20 in a season, 2000 states)"},
	{"analytics.arimax_forecast", "i64(a_X.rows) != i64(len(a_y)) || a_X_future.cols != a_X.cols || len(fit.value.beta) != a_X.cols || _count_bad(d) || d > 10000", "X needs one row per observation and the columns of the fit, X_future the same columns, 0 <= d <= 10000"},
	{"analytics.garch_forecast", "len(a_residuals) > len(result.value.conditional_var) || horizon > 1 << 24", "needs at most as many residuals as the fit had, horizon at most 2^24"},
	{"analytics.holt_winters_forecast", "h > 1 << 24", "h must be at most 2^24"},
	{"analytics.matrix_inverse", "k < 1 || k > 10000 || i64(len(a_A)) != k * k", "A needs k * k values, k >= 1"},
	{"analytics.var_forecast", "_count_bad(steps) || steps * i64(res.value.k) > 1 << 26", "needs steps >= 0, at most 2^26 values in all"},
	{"analytics.var_forecast_interval", "_count_bad(steps) || steps * i64(res.value.k) * i64(res.value.k) > 1 << 26", "needs steps >= 0, at most 2^26 values in all"},
	{"analytics.var_test_causality", "res.value.p < 1 || _causality_bad(a_caused) || _causality_bad(a_causing) || _idx_bad(transmute([]int)a_caused, i64(res.value.k)) || _idx_bad(transmute([]int)a_causing, i64(res.value.k))", "needs a fit with lags, and caused and causing to name variables of it, each once"},
	{"analytics.create_ewma_volatility", "!_numeric_columns(df, {string(column)}) || !(alpha > 0 && alpha <= 1)", "column must name an Int or Float column of df, 0 < alpha <= 1"},
	{"analytics.create_rolling_volatility", "!_numeric_columns(df, {string(column)}) || window < 1", "column must name an Int or Float column of df, window >= 1"},
	{"finance.calendar_advance_period", "!_date_steps_ok(p_n)", "needs a period of -100000 to 100000 units"},
	{"finance.dated_bond_cashflows", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.dated_bond_settlement_date", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.dated_bond_accrued_interest", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.dated_bond_dirty_price", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.dated_bond_clean_price", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.dated_bond_yield", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.dated_bond_duration_convexity", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.price_dated_bond", "_dated_bond_bad(a_bond)", "needs a schedule of at least one period and settlement_days of 0 to 10000"},
	{"finance.inflation_linked_bond_cashflows", "len(a_b.schedule.dates) < 2 || a_b.lag_months < 0 || a_b.lag_months > 1200", "needs a schedule of at least one period and lag_months of 0 to 1200"},
	{"finance.inflation_linked_bond_dirty_price", "len(a_b.schedule.dates) < 2 || a_b.lag_months < 0 || a_b.lag_months > 1200", "needs a schedule of at least one period and lag_months of 0 to 1200"},
	{"finance.inflation_linked_bond_index_ratio", "len(a_b.schedule.dates) < 2 || a_b.lag_months < 0 || a_b.lag_months > 1200", "needs a schedule of at least one period and lag_months of 0 to 1200"},
	{"finance.inflation_linked_bond_accrued_interest", "len(a_b.schedule.dates) < 2 || a_b.lag_months < 0 || a_b.lag_months > 1200", "needs a schedule of at least one period and lag_months of 0 to 1200"},
	{"finance.inflation_linked_bond_clean_price", "len(a_b.schedule.dates) < 2 || a_b.lag_months < 0 || a_b.lag_months > 1200", "needs a schedule of at least one period and lag_months of 0 to 1200"},
	{"finance.inflation_linked_bond_real_yield", "len(a_b.schedule.dates) < 2 || a_b.lag_months < 0 || a_b.lag_months > 1200", "needs a schedule of at least one period and lag_months of 0 to 1200"},
	{"finance.american_option_binomial", "n_steps < 0 || n_steps > 1 << 16", "needs n_steps of 0 to 65536"},
	{"finance.american_call_binomial", "n_steps < 0 || n_steps > 1 << 16", "needs n_steps of 0 to 65536"},
	{"finance.american_put_binomial", "n_steps < 0 || n_steps > 1 << 16", "needs n_steps of 0 to 65536"},
	{"finance.american_option_trinomial", "n_steps < 0 || n_steps > 1 << 16", "needs n_steps of 0 to 65536"},
	{"finance.american_call_trinomial", "n_steps < 0 || n_steps > 1 << 16", "needs n_steps of 0 to 65536"},
	{"finance.american_put_trinomial", "n_steps < 0 || n_steps > 1 << 16", "needs n_steps of 0 to 65536"},
	{"finance.heston_mc_barrier_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_barrier_call", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_asian_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_asian_call", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_lookback_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_lookback_call", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_basket_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.heston_mc_basket_call", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.mjd_mc_barrier_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.mjd_mc_asian_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.callable_bond_oas", "n_paths < 1 || n_paths > 1 << 26 || poly_degree < 0 || poly_degree > 20 || !(a_bond.maturity > 0 && a_bond.maturity <= 1000) || a_bond.coupon_frequency > 366 || !_all_finite({a_bond.face_value, a_bond.coupon_rate, a_bond.issue_time, a, sigma, r0})", "needs 1 to 2^26 paths, poly_degree of 0 to 20, a maturity in (0, 1000] years, at most 366 coupons a year and finite inputs"},
	{"finance.callable_bond_lsm_hw1f", "n_paths < 1 || n_paths > 1 << 26 || poly_degree < 0 || poly_degree > 20 || !(a_bond.maturity > 0 && a_bond.maturity <= 1000) || a_bond.coupon_frequency > 366 || !_all_finite({a_bond.face_value, a_bond.coupon_rate, a_bond.issue_time, a, sigma, r0})", "needs 1 to 2^26 paths, poly_degree of 0 to 20, a maturity in (0, 1000] years, at most 366 coupons a year and finite inputs"},
	{"finance.monte_carlo_asian_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.monte_carlo_barrier_asian_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.monte_carlo_basket_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.monte_carlo_lookback_call_option", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.monte_carlo_barrier_call_bs", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1, 2)", "needs n_paths, n_steps >= 1 and at most 2^27 path steps"},
	{"finance.fbm_european_call_price", "n_paths < 1 || n_paths > 1 << 26", "needs 1 to 2^26 paths"},
	{"finance.puttable_bond_oas", "n_paths < 1 || n_paths > 1 << 26 || poly_degree < 0 || poly_degree > 20 || !(a_bond.maturity > 0 && a_bond.maturity <= 1000) || a_bond.coupon_frequency > 366 || !_all_finite({a_bond.face_value, a_bond.coupon_rate, a_bond.issue_time, a, sigma, r0})", "needs 1 to 2^26 paths, poly_degree of 0 to 20, a maturity in (0, 1000] years, at most 366 coupons a year and finite inputs"},
	{"finance.puttable_bond_lsm_hw1f", "n_paths < 1 || n_paths > 1 << 26 || poly_degree < 0 || poly_degree > 20 || !(a_bond.maturity > 0 && a_bond.maturity <= 1000) || a_bond.coupon_frequency > 366 || !_all_finite({a_bond.face_value, a_bond.coupon_rate, a_bond.issue_time, a, sigma, r0})", "needs 1 to 2^26 paths, poly_degree of 0 to 20, a maturity in (0, 1000] years, at most 366 coupons a year and finite inputs"},
	{"finance.compute_par_swap_rate", "_freq_bad(maturity, payment_frequency)", "needs a finite maturity of at most 1000 years and payment_frequency >= 1/366 years"},
	{"finance.compute_swap_pv01", "_freq_bad(maturity, payment_frequency)", "needs a finite maturity of at most 1000 years and payment_frequency >= 1/366 years"},
	{"finance.compute_swap_duration", "_freq_bad(maturity, payment_frequency)", "needs a finite maturity of at most 1000 years and payment_frequency >= 1/366 years"},
	{"finance.price_cds", "_freq_bad(maturity, payment_freq)", "needs a finite maturity of at most 1000 years and payment_freq >= 1/366 years"},
	{"finance.price_cds_full", "_freq_bad(maturity, payment_freq)", "needs a finite maturity of at most 1000 years and payment_freq >= 1/366 years"},
	{"finance.price_cds_full", "len(curve.value.tenors) == 0", "needs a curve with pillars"},
	{"finance.price_swap", "_irs_bad(a_swap)", "needs finite dates, a maturity of at most 1000 years after the effective date and payment frequencies >= 1/366 years"},
	{"finance.swap_spot_date", "_swap_conv_bad(a_conv)", "needs convention tenors of at least 1 and lags of 0 to 10000"},
	{"finance.calendar_advance", "!_date_steps_ok(n)", "needs n of -100000 to 100000"},
	{"finance.swap_maturity_date", "!_date_steps_ok(tenor_n)", "needs a tenor of -100000 to 100000 units"},
	{"finance.cds_maturity_date", "!_date_steps_ok(tenor_n)", "needs a tenor of -100000 to 100000 units"},
	{"finance.cpi_observation", "lag_months < 0 || lag_months > 1200", "needs lag_months of 0 to 1200"},
	{"finance.bootstrap_zero_inflation_curve", "lag_months < 0 || lag_months > 1200", "needs lag_months of 0 to 1200"},
	{"finance.zcis_cashflows", "s_lag_months < 0 || s_lag_months > 1200", "needs s_lag_months of 0 to 1200"},
	{"finance.zcis_fair_rate", "s_lag_months < 0 || s_lag_months > 1200", "needs s_lag_months of 0 to 1200"},
	{"finance.zcis_npv", "s_lag_months < 0 || s_lag_months > 1200", "needs s_lag_months of 0 to 1200"},
	{"finance.bootstrap_cds_curve_dated", "_cds_quotes_bad(a_tenors, a_spreads, recovery, 0)", "needs one finite spread per tenor, at least one, tenors of 1 to 1200 units (at most 10000 quarters) and recovery < 1"},
	{"finance.bootstrap_cds_curve_dated_upfront", "_cds_quotes_bad(a_tenors, a_upfronts, recovery, upfront_settlement_days)", "needs one finite upfront per tenor, at least one, tenors of 1 to 1200 units (at most 10000 quarters), recovery < 1 and upfront_settlement_days of 0 to 10000"},
	{"finance.cds_upfront_from_quoted_spread", "_cds_quotes_bad({{int(tenor_n), w_finance.TimeUnit(tenor_unit)}}, {0}, recovery, 0)", "needs a tenor of 1 to 1200 units (at most 10000 quarters) and recovery < 1"},
	{"finance.cds_quoted_spread_from_upfront", "_cds_quotes_bad({{int(tenor_n), w_finance.TimeUnit(tenor_unit)}}, {0}, recovery, 0)", "needs a tenor of 1 to 1200 units (at most 10000 quarters) and recovery < 1"},
	{"finance.simulate_terminal_prices", "!_fits(n_simulations)", "needs n_simulations of 0 to 2^28"},
	{"finance.mc_generate_normals", "!_fits(n)", "needs n of 0 to 2^28"},
	{"finance.mc_generate_uniforms", "!_fits(n)", "needs n of 0 to 2^28"},
	{"finance.var_monte_carlo", "!_fits(n_simulations)", "needs n_simulations of 0 to 2^28"},
	{"finance.value_at_risk", "!_fits(n_simulations)", "needs n_simulations of 0 to 2^28"},
	{"finance.fx_dnt_pde_price", "!_grid_ok(n_space) || !_grid_ok(n_time)", "needs n_space, n_time of 0 to 2^24"},
	{"finance.pdpm_grid_search", "len(a_market_returns) == 0 || option_chain.value.n_options < 1 || n_grid < 2", "needs market returns, an option and n_grid >= 2"},
	{"finance.heston_price", "n_points < 1 || !_grid_ok(n_points)", "needs n_points of 1 to 2^24"},
	{"finance.variance_swap_fair_variance", "n_panels < 1 || !_grid_ok(n_panels)", "needs n_panels of 1 to 2^24"},
	{"finance.garch_term_structure_vol", "horizon_days > 1 << 24", "needs a horizon of at most 2^24 days"},
	{"finance.get_coupon_dates", "_bond_bad(bond_maturity, bond_issue_date, bond_settlement_date)", "needs finite bond dates and a maturity of at most 1000 years"},
	{"finance.calculate_accrued_interest", "_bond_bad(bond_maturity, bond_issue_date, bond_settlement_date)", "needs finite bond dates and a maturity of at most 1000 years"},
	{"finance.price_bond_from_yield_curve", "_bond_bad(bond_maturity, bond_issue_date, bond_settlement_date)", "needs finite bond dates and a maturity of at most 1000 years"},
	{"finance.price_bond_from_curve", "_bond_bad(bond_maturity, bond_issue_date, bond_settlement_date)", "needs finite bond dates and a maturity of at most 1000 years"},
	{"finance.solve_ytm", "_bond_bad(bond_maturity, bond_issue_date, bond_settlement_date)", "needs finite bond dates and a maturity of at most 1000 years"},
	{"finance.calculate_duration_convexity", "_bond_bad(bond_maturity, bond_issue_date, bond_settlement_date)", "needs finite bond dates and a maturity of at most 1000 years"},
	{"finance.bootstrap_cds_curve", "_tenors_bad(a_tenors, len(a_market_spreads)) || !_all_finite(a_market_spreads) || !_all_finite({recovery, r}) || !(recovery < 1) || !(payment_freq >= 1.0 / 366)", "needs one finite spread per tenor, at least one, positive increasing tenors, recovery < 1 and payment_freq >= 1/366 years"},
	{"finance.heston_fair_volatility", "_heston_bad(T, p_v0, p_kappa, p_theta, p_sigma, p_rho)", "needs 0 < T <= 1000 and finite parameters, v0, theta >= 0 and not both 0, kappa, sigma >= 0"},
	{"finance.heston_fair_variance", "_heston_bad(T, p_v0, p_kappa, p_theta, p_sigma, p_rho)", "needs 0 < T <= 1000 and finite parameters, v0, theta >= 0 and not both 0, kappa, sigma >= 0"},
	{"finance.price_cdo_tranche_mc", "_cdo_bad(a_params)", "needs finite params, maturity <= 1000, payment_freq of 0 or at least 1/366 years, N <= 2^24"},
	{"finance.price_cdo_tranche_t_copula_mc", "_cdo_bad(a_params)", "needs finite params, maturity <= 1000, payment_freq of 0 or at least 1/366 years, N <= 2^24"},
	{"behavioral_finance.baker_wurgler_sentiment", "_bw_bad(a_data)", "needs the twelve series of data at the same length, at least one month"},
	{"behavioral_finance.extract_heston_cdf_grid", "n_int < 1 || !(S > 0 && T > 0 && u_max > 0)", "needs S, T, u_max > 0 and n_int >= 1"},
	{"behavioral_finance.orthogonalize", "_rows_len_bad(a_controls, y_len) || (use_len != 0 && use_len != y_len)", "needs controls as long as y and one use flag per value (or none)"},
	{"finance.bl_implied_returns", "_tri_bad(cov_rows, cov_cols, i64(len(a_market_weights)))", "cov must be n x n for the n market weights"},
	{"finance.bootstrap_yield_curve_from_swaps", "_tenors_bad(a_tenors, len(a_par_swap_rates)) || !(payment_frequency >= 1.0 / 366)", "needs one rate per tenor, at least one, positive increasing tenors and payment_frequency >= 1/366 years"},
	{"finance.brownian_bridge_transform", "len(a_z) != b.value.size || len(a_out) != b.value.size", "z and out need one value per step of the bridge"},
	{"finance.make_brownian_bridge", "n_steps < 1 || n_steps > 1 << 24", "needs 1 to 2^24 steps"},
	{"finance.calculate_macro_factor", "window < 1", "needs window >= 1"},
	{"finance.calculate_momentum", "window < 0", "needs window >= 0"},
	{"finance.calibrate_hull_white", "n_caplets < 1 || i64(min(len(a_market_prices), len(a_T_start), len(a_T_end), len(a_F), len(a_K), len(a_P))) < n_caplets", "needs n_caplets >= 1 and that many values in every array"},
	{"finance.calibrate_hull_white_2f", "n_caplets < 1 || i64(min(len(a_market_prices), len(a_T_start), len(a_T_end), len(a_F), len(a_K), len(a_P))) < n_caplets", "needs n_caplets >= 1 and that many values in every array"},
	{"finance.price_payoff", "_states_bad(sdf, len(a_payoff), a_probabilities)", "needs at least one state, and one SDF value per state (and one probability, where given)"},
	{"finance.dybvig_distributional_price", "_states_bad(sdf, len(a_payoff))", "needs at least one state, and one SDF value per state"},
	{"finance.price_european_call", "_states_bad(sdf, len(a_terminal_prices))", "needs at least one state, and one SDF value per state"},
	{"finance.price_european_put", "_states_bad(sdf, len(a_terminal_prices))", "needs at least one state, and one SDF value per state"},
	{"finance.price_bull_spread", "_states_bad(sdf, len(a_terminal_prices))", "needs at least one state, and one SDF value per state"},
	{"finance.plot_option_payoff_profile", "_states_bad(sdf, len(a_terminal_prices))", "needs at least one state, and one SDF value per state"},
	{"finance.compare_to_black_scholes", "_states_bad(sdf, len(a_terminal_prices)) || !(spot_price > 0 && strike > 0 && time_to_expiry > 0 && volatility > 0)", "needs at least one state, and one SDF value per state, and a spot, strike, expiry and volatility > 0"},
	{"finance.plot_pdpm_analysis", "_states_bad(sdf, len(a_payoffs)) || len(a_market_returns) != len(a_payoffs)", "needs at least one state, and one SDF value per state and one market return"},
	{"finance.estimate_state_price_density", "_states_bad(sdf, len(a_market_returns)) || !(bandwidth > 0) || n_points < 2", "needs at least one state, and one SDF value per state, bandwidth > 0 and n_points >= 2"},
	{"finance.analyze_payoff_distribution", "len(a_payoffs) == 0 || (a_probabilities != nil && len(a_probabilities) != len(a_payoffs))", "needs at least one payoff, and one probability per payoff (or none)"},
	{"finance.pdpm_grid_search_multifactor_2d", "len(a_factors) != 2 || _ragged(a_factors) || len(a_factors[0]) == 0 || option_chain.value.n_options < 1 || n_grid < 2", "needs 2 factors of one length, an option and n_grid >= 2"},
	{"finance.pdpm_grid_search_multifactor_4d", "len(a_factors) != 4 || _ragged(a_factors) || len(a_factors[0]) == 0 || option_chain.value.n_options < 1 || n_grid < 2", "needs 4 factors of one length, an option and n_grid >= 2"},
	{"finance.pdpm_grid_search_power_utility", "len(a_market_returns) == 0 || option_chain.value.n_options < 1 || n_grid < 2", "needs market returns, an option and n_grid >= 2"},
	{"finance.pdpm_grid_search_quadratic", "len(a_market_returns) == 0 || option_chain.value.n_options < 1 || n_grid < 2", "needs market returns, an option and n_grid >= 2"},
	{"finance.pdpm_grid_search_exponential", "len(a_market_returns) == 0 || option_chain.value.n_options < 1 || n_grid < 2", "needs market returns, an option and n_grid >= 2"},
	{"finance.constrained_min_variance_portfolio", "_sq_bad(cov_rows, cov_cols) || !_all_finite(a_cov.data) || max_iter < 0 || _constraints_bad(a_constraints, cov_rows)", "cov must be square, non-empty and finite, max_iter >= 0 and constraints that can be met"},
	{"finance.enforce_constraints", "len(a_weights) == 0 || !_all_finite(a_weights) || _constraints_bad(a_constraints, i64(len(a_weights)))", "needs finite weights, at least one, and constraints that can be met"},
	{"finance.project_constraints", "len(a_weights) == 0 || !_all_finite(a_weights) || _constraints_bad(a_constraints, i64(len(a_weights)))", "needs finite weights, at least one, and constraints that can be met"},
	{"finance.risk_parity_portfolio", "_cov_diag_bad(a_cov_matrix) || (budgets_len != 0 && budgets_len != cov_matrix_rows) || _budgets_bad(a_budgets) || max_iter < 0 || _constraints_bad(a_constraints, cov_matrix_rows)", "cov_matrix must be square and finite with positive variances, budgets one value >= 0 per asset (or none), not all 0, max_iter >= 0 and constraints that can be met"},
	{"finance.crank_nicolson_european", "!_all_finite({S, K, T, r, sigma, q}) || !(S > 0 && K > 0 && sigma > 0) || !_grid_ok(n_space) || !_grid_ok(n_time)", "needs S, K, sigma > 0, finite inputs and n_space, n_time of 0 to 2^24"},
	{"finance.crank_nicolson_call", "!_all_finite({S, K, T, r, sigma, q}) || !(S > 0 && K > 0 && sigma > 0) || !_grid_ok(n_space) || !_grid_ok(n_time)", "needs S, K, sigma > 0, finite inputs and n_space, n_time of 0 to 2^24"},
	{"finance.crank_nicolson_put", "!_all_finite({S, K, T, r, sigma, q}) || !(S > 0 && K > 0 && sigma > 0) || !_grid_ok(n_space) || !_grid_ok(n_time)", "needs S, K, sigma > 0, finite inputs and n_space, n_time of 0 to 2^24"},
	{"finance.finite_difference_american", "!_all_finite({S, K, T, r, sigma, q}) || !(S > 0 && K > 0 && sigma > 0) || !_grid_ok(n_space) || !_grid_ok(n_time)", "needs S, K, sigma > 0, finite inputs and n_space, n_time of 0 to 2^24"},
	{"finance.fd_american_call", "!_all_finite({S, K, T, r, sigma, q}) || !(S > 0 && K > 0 && sigma > 0) || !_grid_ok(n_space) || !_grid_ok(n_time)", "needs S, K, sigma > 0, finite inputs and n_space, n_time of 0 to 2^24"},
	{"finance.fd_american_put", "!_all_finite({S, K, T, r, sigma, q}) || !(S > 0 && K > 0 && sigma > 0) || !_grid_ok(n_space) || !_grid_ok(n_time)", "needs S, K, sigma > 0, finite inputs and n_space, n_time of 0 to 2^24"},
	{"finance.lsm_american_vanilla", "n_paths < 1 || n_steps < 1 || n_exercise_dates < 1 || poly_degree < 0 || poly_degree > 20 || !_fits(n_paths, n_steps) || !_all_finite({S_0, K, T, r, sigma, q})", "needs n_paths, n_steps, n_exercise_dates >= 1, poly_degree of 0 to 20 and finite inputs"},
	{"finance.lsm_american_call", "n_paths < 1 || n_steps < 1 || n_exercise_dates < 1 || poly_degree < 0 || poly_degree > 20 || !_fits(n_paths, n_steps) || !_all_finite({S_0, K, T, r, sigma, q})", "needs n_paths, n_steps, n_exercise_dates >= 1, poly_degree of 0 to 20 and finite inputs"},
	{"finance.lsm_american_put", "n_paths < 1 || n_steps < 1 || n_exercise_dates < 1 || poly_degree < 0 || poly_degree > 20 || !_fits(n_paths, n_steps) || !_all_finite({S_0, K, T, r, sigma, q})", "needs n_paths, n_steps, n_exercise_dates >= 1, poly_degree of 0 to 20 and finite inputs"},
	{"finance.lsm_american_asian_call", "n_paths < 1 || n_steps < 1 || n_exercise_dates < 1 || poly_degree < 0 || poly_degree > 20 || !_fits(n_paths, n_steps) || !_all_finite({S_0, K, T, r, sigma, q})", "needs n_paths, n_steps, n_exercise_dates >= 1, poly_degree of 0 to 20 and finite inputs"},
	{"finance.lsm_american_vanilla_reduced", "n_paths < 1 || n_steps < 1 || n_exercise_dates < 1 || poly_degree < 0 || poly_degree > 20 || !_fits(n_paths, n_steps) || !_all_finite({S_0, K, T, r, sigma, q})", "needs n_paths, n_steps, n_exercise_dates >= 1, poly_degree of 0 to 20 and finite inputs"},
	{"finance.fbm_path_from_cholesky", "_sq_bad(L_rows, L_cols)", "L must be square and non-empty"},
	{"finance.garch_price_and_greeks", "!(T_years <= 10000)", "needs T_years <= 10000"},
	{"finance.mc_apply_control_variate", "n_paths < 1 || i64(min(len(a_payoffs), len(a_control_payoffs))) < n_paths", "needs n_paths >= 1 and that many payoffs and control payoffs"},
	{"finance.mc_generate_gbm_paths", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1) || i64(len(a_norm_data)) < n_paths * n_steps", "needs n_paths, n_steps >= 1 and n_paths * n_steps normal draws"},
	{"finance.mc_generate_hw1f_paths", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1) || i64(len(a_norm_data)) < n_paths * n_steps", "needs n_paths, n_steps >= 1 and n_paths * n_steps normal draws"},
	{"finance.mc_generate_gbm_paths_antithetic", "n_paths < 1 || n_steps < 1 || !_fits(n_paths, n_steps + 1) || i64(len(a_norm_data)) < (n_paths + 1) / 2 * n_steps", "needs n_paths, n_steps >= 1 and (n_paths + 1) / 2 * n_steps normal draws"},
	{"finance.ewm_cov_matrix", "!_numeric_columns(df, a_cols) || !(alpha > 0 && alpha <= 1)", "cols must name Int or Float columns of df, 0 < alpha <= 1"},
	{"finance.rolling_corr_matrix", "!_numeric_columns(df, a_cols) || window < 0", "cols must name Int or Float columns of df, window >= 0"},
	{"finance.rolling_cov_matrix", "!_numeric_columns(df, a_cols) || window < 0", "cols must name Int or Float columns of df, window >= 0"},
	{"finance.ewma_rolling_volatility", "!_numeric_columns(df, {string(col)}) || !(alpha > 0 && alpha <= 1)", "col must name an Int or Float column of df, 0 < alpha <= 1"},
	{"finance.ewma_volatility_df", "!_numeric_columns(df, {string(returns_col)}) || !(alpha > 0 && alpha <= 1)", "returns_col must name an Int or Float column of df, 0 < alpha <= 1"},
	{"finance.historical_volatility_rolling", "!_numeric_columns(df, {string(returns_col)}) || window < 0", "returns_col must name an Int or Float column of df, window >= 0"},
	{"finance.rolling_volatility", "!_numeric_columns(df, {string(col)}) || window < 0", "col must name an Int or Float column of df, window >= 0"},
	{"finance.rolling_sharpe", "!_numeric_columns(df, {string(col)}) || window < 1", "col must name an Int or Float column of df, window >= 1"},
	{"finance.plot_drawdown", "!_numeric_columns(df, {string(col)})", "col must name an Int or Float column of df"},
	{"finance.plot_cumulative_returns", "!_numeric_columns(df, a_cols)", "cols must name Int or Float columns of df"},
	{"finance.risk_metrics_from_df", "!_numeric_columns(df, {string(column_name)}) || (string(benchmark_column) != \"\" && !_numeric_columns(df, {string(benchmark_column)}))", "column_name (and benchmark_column, where given) must name an Int or Float column of df"},
	{"finance.rolling_beta", "!_numeric_columns(df, {string(port_col), string(bench_col)}) || window < 1", "port_col and bench_col must name Int or Float columns of df, window >= 1"},
	{"finance.rolling_beta_df", "!_numeric_columns(df, {string(returns_col), string(benchmark_col)}) || window < 0", "returns_col and benchmark_col must name Int or Float columns of df, window >= 0"},
	{"finance.rolling_correlation_df", "!_numeric_columns(df, {string(returns_col), string(benchmark_col)}) || window < 0", "returns_col and benchmark_col must name Int or Float columns of df, window >= 0"},
	{"finance.rolling_risk_metrics_df", "!_numeric_columns(df, {string(returns_col)}) || (string(benchmark_col) != \"\" && !_numeric_columns(df, {string(benchmark_col)})) || window < 0", "returns_col (and benchmark_col, where given) must name an Int or Float column of df, window >= 0"},
	{"optimize.lr_step_decay", "step_size < 1", "step_size must be positive"},
	{"optimize.lr_linear_decay", "total_steps <= warmup_steps", "total_steps must exceed warmup_steps"},
	{"optimize.lr_cosine", "total_steps <= warmup_steps", "total_steps must exceed warmup_steps"},
	{"stats.log_integrate_breaks", "len(a_out_breaks) < w_stats.INTEGRATION_BREAKS", "out_breaks needs at least 128 values (stats.INTEGRATION_BREAKS)"},
	{"finance.generate_fbm_path", "!(H > 0 && H < 1)", "H must be in (0, 1)"},
	{"finance.portfolio_return", "len(a_weights) != len(a_expected_returns)", "weights and expected_returns differ in length"},
	{"finance.rbergomi_mc_call", "!(params_H > 0 && params_H < 1) || n_steps < 1 || n_paths < 1", "need 0 < params.H < 1, n_steps >= 1 and n_paths >= 1"},
	{"finance.rbergomi_mc_calls", "!(params_H > 0 && params_H < 1) || n_steps < 1 || n_paths < 1", "need 0 < params.H < 1, n_steps >= 1 and n_paths >= 1"},
	{"analytics.arch_lm_test", "_arch_lags_bad(len(a_resid), nlags)", "need nlags >= 1 (or enough data for the default) and more than 2 * nlags + 1 observations"},
	{"analytics.hp_filter", "len(a_x) < 3 || !(lambda >= 0 && lambda <= max(f64))", "need at least 3 observations, and a finite lambda >= 0"},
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
	{"finance.constrained_max_sharpe_portfolio", "_tri_bad(cov_rows, cov_cols, i64(len(a_returns))) || !_all_finite(a_returns) || !_all_finite(a_cov.data) || max_iter < 0 || _constraints_bad(a_constraints, cov_rows)", "cov must be n x n for the n returns, all finite, max_iter >= 0 and constraints that can be met"},
	{"finance.constrained_mean_variance_portfolio", "_tri_bad(cov_rows, cov_cols, i64(len(a_returns))) || !_all_finite(a_returns) || !_all_finite(a_cov.data) || max_iter < 0 || _constraints_bad(a_constraints, cov_rows)", "cov must be n x n for the n returns, all finite, max_iter >= 0 and constraints that can be met"},
	{"finance.constrained_risk_aversion_portfolio", "_tri_bad(cov_rows, cov_cols, i64(len(a_returns))) || !_all_finite(a_returns) || !_all_finite(a_cov.data) || max_iter < 0 || _constraints_bad(a_constraints, cov_rows)", "cov must be n x n for the n returns, all finite, max_iter >= 0 and constraints that can be met"},
	{"finance.covariance_matrix", "returns_data_rows < 2", "need at least 2 rows (observations)"},
	{"finance.cvar_gradient", "returns_data_cols != i64(len(a_weights))", "returns_data needs one column per weight"},
	{"finance.fbm_cholesky", "!(H > 0 && H < 1)", "H must be in (0, 1)"},
	{"finance.max_sharpe_portfolio", "_tri_bad(cov_matrix_rows, cov_matrix_cols, i64(len(a_expected_returns))) || _spd_bad(a_cov_matrix)", "cov_matrix must be n x n for the n expected returns, and positive definite"},
	{"finance.min_cvar_portfolio", "!(confidence > 0 && confidence < 1) || returns_data_rows < 1 || returns_data_cols < 1 || !_all_finite(a_returns_data.data) || max_iter < 0 || _constraints_bad(a_constraints, returns_data_cols)", "confidence must be in (0, 1), returns_data finite with at least one row and column, max_iter >= 0 and constraints that can be met"},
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
	{"analytics.covariance_matrix", "_uneven(a_data)", "all rows of data must have the same length"},
	{"analytics.pca_dataframe", "!_numeric_columns(df, a_cols, bools = true)", "cols must name Int, Float or Bool columns of df"},
	{"analytics.ewm_pca_last", "!_numeric_columns(df, a_cols) || !(alpha > 0 && alpha <= 1)", "cols must name Int or Float columns of df, 0 < alpha <= 1"},
	{"analytics.extract_numeric_matrix", "!_numeric_columns(df, a_cols, bools = true)", "cols must name Int, Float or Bool columns of df"},
	{"analytics.extract_cov_matrix_row", "_cov_long_bad(cov_df, a_cols)", "cov_df needs the Int column row, the String columns col_i and col_j naming entries of cols, and the Float column cov"},
	{"analytics.pca_transform", "_uneven(a_data) || (len(a_data) > 0 && len(a_data[0]) > 0 && len(pca.value.eigenvectors) > 0 && len(a_data[0]) != len(pca.value.eigenvectors[0]))", "all rows of data must have one value per variable of the PCA"},
	{"analytics.pca_inverse_transform", "_uneven(a_scores)", "all rows of scores must have the same length"},
	{"analytics.ewm_cov_matrix", "!_numeric_columns(df, a_cols) || !(alpha > 0 && alpha <= 1)", "cols must name Int or Float columns of df, 0 < alpha <= 1"},
	{"ml.logistic_fit", "_ml_logistic_fit_bad(X_rows, a_y, a_sample_weight, params_C) || _over(params_max_iter)", "need one y (and sample weight) per row, at least one row, labels 0 or 1 and C > 0, max_iter at most 2^24"},
	{"ml.svm_fit_linear", "_ml_svm_fit_bad(X_in_rows, a_y_in, a_sample_weight) || _over(params_max_iter)", "need one y (and sample weight) per row, at least one row and labels -1 or +1, max_iter at most 2^24"},
	{"ml.kernel_svm_fit", "_ml_svm_fit_bad(X_in_rows, a_y_in, a_sample_weight) || _over(params_max_iter)", "need one y (and sample weight) per row, at least one row and labels -1 or +1, max_iter at most 2^24"},
	{"ml.svr_fit", "i64(len(a_y_in)) != X_in_rows || X_in_rows == 0 || _ml_weights_bad(a_sample_weight, len(a_y_in)) || _over(params_max_iter)", "need one y (and sample weight) per row and at least one row, max_iter at most 2^24"},
	{"ml.mlp_fit", "_ml_mlp_fit_bad(X_in_rows, a_y_in, a_params)", "need one y per row, at least one row, hidden layers of at least one unit, and room for the validation rows"},
	{"ml.ovr_logistic_fit", "i64(len(a_y)) != X_rows || X_rows == 0 || !(params_C > 0) || _over(params_max_iter)", "need one y per row, at least one row and C > 0, max_iter at most 2^24"},
	{"ml.ovr_linear_svm_fit", "i64(len(a_y)) != X_rows || X_rows == 0 || _over(params_max_iter)", "need one y per row and at least one row, max_iter at most 2^24"},
	{"ml.ovr_kernel_svm_fit", "i64(len(a_y)) != X_rows || X_rows == 0 || _over(params_max_iter)", "need one y per row and at least one row, max_iter at most 2^24"},
	{"ml.cv_subset", "_idx_bad(transmute([]int)a_idx, min(X_rows, i64(len(a_y))))", "every idx must name a row of X and y"},
	{"ml.cv_block_starts", "k < 1 || k > n || k > 1 << 24", "need 1 <= k <= n, k at most 2^24"},
	{"ml.cv_cpcv_paths", "_cpcv_paths_bad(n_groups, n_test_groups)", "need 1 <= n_test_groups < n_groups, at most 2^20 splits and 2^24 values"},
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
	{"ml.gmm_sample", "n < 0 || n > 1 << 24", "n must be >= 0, n at most 2^24"},
	{"ml.gb_fit", "_ml_gb_fit_bad(X_rows, a_y, a_sample_weight, params_loss == .Log_Loss, params_n_iter_no_change, params_validation_fraction, params_random_state) || _over(params_n_estimators)", "need one y (and sample weight) per row, at least one row, two classes without NaN for Log_Loss (also in the training rows of the early-stopping holdout, with every validation label among them), and room for the validation rows, at most 2^24 estimators"},
	{"ml.gb_predict", "_ml_gb_cols_bad(&model.value, X_cols)", "X has fewer columns than the trees split on"},
	{"ml.gb_decision_function", "model.value.loss != .Log_Loss || _ml_gb_cols_bad(&model.value, X_cols)", "needs a Log_Loss model and X with the columns the trees split on"},
	{"ml.gb_predict_proba", "model.value.loss != .Log_Loss || _ml_gb_cols_bad(&model.value, X_cols)", "needs a Log_Loss model and X with the columns the trees split on"},
	{"ml.km_fit", "a_params.n_clusters < 1 || i64(a_params.n_clusters) > X_rows || X_cols == 0 || (len(a_params.init_centers) != 0 && i64(len(a_params.init_centers)) != i64(a_params.n_clusters) * X_cols) || _ml_counts_bad(a_params)", "need 1 <= n_clusters <= rows, at least one column, init_centers n_clusters x cols, max_iter and n_init at most 2^24"},
	{"ml.km_predict", "X_cols != i64(model.value.centroids.cols)", "X needs the fitted number of columns"},
	{"ml.knn_fit", "i64(len(a_y)) != X_rows || params_k < 1 || _any_nan(a_y)", "need one y per row, k >= 1 and labels without NaN"},
	{"ml.knn_predict", "model.value.X_train.rows > 0 && X_cols != i64(model.value.X_train.cols)", "X needs the fitted number of columns"},
	{"ml.knn_predict_proba", "model.value.X_train.rows == 0 || X_cols != i64(model.value.X_train.cols)", "needs a fitted model and X with its number of columns"},
	{"ml.lasso_fit", "i64(len(a_y)) != X_rows || !(lambda >= 0) || _over(max_iter)", "need one y per row and lambda >= 0, max_iter at most 2^24"},
	{"ml.elastic_net_fit", "i64(len(a_y)) != X_rows || !(lambda >= 0) || !(l1_ratio >= 0 && l1_ratio <= 1) || _over(max_iter)", "need one y per row, lambda >= 0, 0 <= l1_ratio <= 1, max_iter at most 2^24"},
	{"ml.logistic_predict_proba", "X_cols != i64(len(model.value.weights))", "X needs the fitted number of columns"},
	{"ml.logistic_predict", "X_cols != i64(len(model.value.weights))", "X needs the fitted number of columns"},
	{"ml.mlp_predict", "model.value.n_layers > 0 && X_cols != i64(model.value.weights[0].rows)", "X needs the fitted number of columns"},
	{"ml.subset_matrix", "_idx_bad(transmute([]int)a_indices, X_rows)", "every index must name a row of X"},
	{"ml.subset_slice", "_idx_bad(transmute([]int)a_indices, i64(len(a_y)))", "every index must name an element of y"},
	{"ml.holdout_split", "_holdout_bad(n, fraction) || (stratify != 0 && i64(len(a_y)) != n) || n > 1 << 28 || (stratify != 0 && _any_nan(a_y))", "need 0 < fraction < 1 leaving rows on both sides, and y of length n to stratify, n at most 2^28, no NaN in y to stratify"},
	{"ml.ovr_predict", "_ml_ovr_cols_bad(&model.value, X_cols)", "X needs the fitted number of columns"},
	{"ml.gnb_fit", "i64(len(a_y)) != X_rows || X_rows == 0", "need one y per row and at least one row"},
	{"ml.gnb_predict", "X_cols != i64(model.value.theta.cols)", "X needs the fitted number of columns"},
	{"ml.gnb_predict_proba", "X_cols != i64(model.value.theta.cols)", "X needs the fitted number of columns"},
	{"ml.ols_xty", "i64(len(a_y)) != X_rows", "need one y per row"},
	{"ml.ols_fit", "i64(len(a_y)) != X_rows", "need one y per row"},
	{"ml.ols_fit_full", "i64(len(a_y)) != X_rows", "need one y per row"},
	{"ml.ols_fit_robust", "i64(len(a_y)) != X_rows || _ml_robust_bad(a_spec, X_rows, X_cols)", "need one y per row, more rows than columns, a robust covariance type (Cluster: one group per row, two or more groups)"},
	{"ml.ols_set_robust_cov", "i64(len(res.value.beta)) != X_cols || i64(len(res.value.residuals)) != X_rows || _ml_robust_bad(a_spec, X_rows, X_cols)", "res must be fitted on X; more rows than columns, a robust covariance type (Cluster: one group per row, two or more groups)"},
	{"ml.pcr_fit", "X_rows < 2 || i64(len(a_y)) != X_rows || X_cols < 1", "need at least 2 rows and one y per row, at least one column"},
	{"ml.pcr_predict", "X_cols != i64(len(model.value.means))", "X needs the fitted number of columns"},
	{"ml.pipeline_fit", "_ml_pipeline_fit_bad(&pipe.value, X_rows, a_y, a_sample_weight)", "needs a model, one y per row and at least one row, sample weights only for models taking them, and the model's own conditions (labels 0/1 for Logistic, -1/+1 for SVMs, k >= 1, lambda >= 0, ...)"},
	{"ml.pipeline_predict", "_ml_pipeline_bad(&pipe.value, X_cols)", "needs a fitted pipeline and X with the fitted number of columns"},
	{"ml.rf_fit", "_ml_tree_fit_bad(X_rows, a_y, a_sample_weight, params_criterion == .MSE, params_class_weight != .None) || _over(params_n_trees)", "need one y (and sample weight) per row, at least one row, labels without NaN for Gini/Entropy and class_weight only with them; weights >= 0, finite, not all 0, at most 2^24 trees"},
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
	{"ml.metrics_classification_report", "len(a_y_true) != len(a_y_pred)", "y_true and y_pred need equal lengths"},
	{"ml.dt_compute_stats", "i64(len(a_y)) != X_rows || _ml_tree_cols_bad(&tree.value, X_cols)", "needs one y per row of X and X with the columns the tree splits on"},
	{"ml.rf_compute_stats", "i64(len(a_y)) != X_rows || _ml_forest_cols_bad(&forest.value, X_cols)", "needs one y per row of X and X with the columns the trees split on"},
	{"ml.km_compute_stats", "X_cols != i64(model.value.centroids.cols) || X_rows != i64(len(model.value.labels))", "X needs the fitted number of columns and one row per fitted label (the training data)"},
	{"ml.metrics_log_loss", "proba_rows != i64(len(a_y_true)) || proba_cols != i64(len(a_classes)) || (len(a_sample_weight) != 0 && len(a_sample_weight) != len(a_y_true)) || _labels_missing(a_y_true, a_classes)", "proba must be n x n_classes, sample_weight (if any) of length n, and every label of y_true among classes"},
	{"ml.metrics_log_loss_binary", "len(a_y_true) != len(a_p_pos)", "y_true and p_pos need equal lengths"},
	{"ml.metrics_brier_score", "len(a_y_true) != len(a_p_pos)", "y_true and p_pos need equal lengths"},
	{"ml.metrics_silhouette", "_silhouette_bad(X_rows, a_labels)", "need one non-negative label per row and 2 <= distinct labels <= rows - 1"},
	{"ml.metrics_silhouette_samples", "_silhouette_bad(X_rows, a_labels)", "need one non-negative label per row and 2 <= distinct labels <= rows - 1"},
	{"ml.metrics_adjusted_rand", "len(a_labels_true) != len(a_labels_pred)", "labels_true and labels_pred need equal lengths"},
	{"bayes.draws_frame", "len(a_names) != 0 && len(a_names) != r.value.dim", "names needs one name per coordinate"},
	{"bayes.lkj_cholesky_log_density", "_square_bad(len(a_L), d) || (len(a_dL) != 0 && _square_bad(len(a_dL), d))", "L (and dL) need d x d values"},
	{"bayes.bayes_glm_draws_frame", "design != nil && _glm_design_bad(&fit.value, &design.value)", "design is of another fit"},
	{"bayes.bayes_mvreg_draws_frame", "design != nil && _mvreg_design_bad(&fit.value, &design.value)", "design is of another fit"},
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
	infos:      map[string]^Package_Info, // the packages wrapped so far, by directory
	pkg_of_dir: map[string]string, // their names in PACKAGES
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
	destroy_frees: map[string]bool, // the destroy procedure also frees the struct (its pointer argument)
	consts:      map[string]Const_Info, // numeric constants, for default values
	callbacks:   map[string]Callback_Info, // procedure types
	files:       [dynamic]^ast.File,
	other_enums: map[string]Foreign_Enum, // "optim.OptimizerType" as written -> the enum of another wrapped package
	other_structs: map[string]Foreign_Enum, // "fin.Heston_Params" as written -> a struct of numbers of another wrapped package (in structs as "finance.Heston_Params")
	struct_consts: map[string]^ast.Expr, // constants that are struct literals: their type
	bit_sets:    map[string]string, // bit_set types of an enum of the package: name -> the enum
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
				// a backing integer type keeps the values 0, 1, ... (the mirror is int32_t)
				base_ok := v.base_type == nil || slice.contains([]string{"u8", "i8", "u16", "i16", "u32", "i32", "int", "i64", "u64"}, _name_of(v.base_type))
				info.enums[name] = {names[:], contiguous && base_ok}
			case ^ast.Bit_Set_Type:
				if v.underlying == nil {
					if e, eok := v.elem.derived_expr.(^ast.Ident); eok {info.bit_sets[name] = e.name}
				}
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
			case ^ast.Comp_Lit:
				if v.type != nil {info.struct_consts[name] = v.type}
			case ^ast.Call_Expr:
				// a typed literal: f64(0h7FF8_0000_0000_0000) (NaN) or f64(2)
				if _name_of(v.expr) == "f64" && len(v.args) == 1 {
					if _, lok := v.args[0].derived_expr.(^ast.Basic_Lit); lok {info.consts[name] = {{kind = .F64}, _src(f, vd.values[0])}}
				}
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
	for affix in ([]string{"_destroy", "destroy_", "_free", "free_", "*"}) do for pd in info.procs {
		if affix == "*" {
			if !slice.contains(EXTRA_DESTROY, pd.name) {continue}
		} else if affix[0] == '_' ? !strings.has_suffix(pd.name, affix) : !strings.has_prefix(pd.name, affix) {continue}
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
			// free(<the parameter>, ...): it frees the struct itself
			param := _name_of(pt.params.list[0].names[0])
			body := _src(pd.file, pd.lit)
			if !by_value && (strings.contains(body, fmt.tprintf("free(%s,", param)) || strings.contains(body, fmt.tprintf("free(%s)", param))) {
				info.destroy_frees[tn] = true
			}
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
	// the other hand-written files, which may use generated types (tensor.odin
	// first: nn.odin uses its tensors)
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
			if base == "tensor.odin" {return 1 + len(PACKAGES)}
			return 2 + len(PACKAGES)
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
							// a pointer to an opaque handle declared later in the header
							if fpt, fok := fld.type.derived_expr.(^ast.Pointer_Type); fok {
								if k, known := h.types[_name_of(fpt.elem)]; known && k == .Opaque {ct = fmt.aprintf("struct %s", ct)}
							}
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

