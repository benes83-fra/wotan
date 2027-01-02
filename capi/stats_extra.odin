package capi

// Hand-written wrappers of stats, beside stats.odin: tests and plots that take
// a distribution, tests that evaluate your statistic, 2 x 2 tables, tests on
// matrices of groups, spline bases, nonlinear least squares, summaries as
// text, and fields the generated accessors leave out.

import "base:runtime"
import "core:math"
import st "../wotan/stats"

// ---------------------------------------------------------------------------
// Distributions as arguments
// ---------------------------------------------------------------------------

// A distribution, with its parameters in params in the order given here,
// which is the order wotan_stats_<distribution>_cdf takes them
Stats_Distribution :: enum i32 {
	Normal                 = 0, // mu, sigma
	Log_Normal             = 1, // mu, sigma (of the logarithm)
	Student_T              = 2, // df
	Chi_Squared            = 3, // df
	Fisher_F               = 4, // d1, d2
	Noncentral_T           = 5, // df, nc
	Noncentral_Chi_Squared = 6, // df, nc
	Noncentral_F           = 7, // d1, d2, nc
	Studentized_Range      = 8, // k, df
	Gamma                  = 9, // shape, scale
	Beta                   = 10, // a, b
	Exponential            = 11, // rate
	Uniform                = 12, // low, high
	Cauchy                 = 13, // loc, scale
	Laplace                = 14, // loc, scale
	Logistic               = 15, // loc, scale
	Gumbel                 = 16, // loc, scale
	Weibull                = 17, // shape, scale
	Gen_Extreme            = 18, // shape, loc, scale
	Pareto                 = 19, // shape, scale
	Gen_Pareto             = 20, // shape, loc, scale
	Binomial               = 21, // n (whole), p
	Poisson                = 22, // lambda
	Negative_Binomial      = 23, // n, p
	Geometric              = 24, // p
	Hypergeometric         = 25, // population, successes, draws (whole)
	Inverse_Gamma          = 26, // shape, scale
	Scaled_T               = 27, // df, loc, scale
	Beta_Binomial          = 28, // n (whole), a, b
}

@(private = "file")
_Dist_Op :: struct {
	kind:        enum {Ks, Cvm, Plot},
	x:           []f64,
	alternative: st.Alternative,
	method:      st.Method,
	positions:   st.Plotting_Positions,
	res:         st.Test_Result,
	plot:        st.Prob_Plot,
	ok:          bool,
}

@(private = "file")
_dist_op :: proc(d: $D, op: ^_Dist_Op) {
	switch op.kind {
	case .Ks:
		op.res, op.ok = st.ks_test_one_sample(op.x, d, op.alternative, op.method)
	case .Cvm:
		op.res, op.ok = st.cramer_von_mises(op.x, d)
	case .Plot:
		op.plot, op.ok = st.prob_plot(op.x, d, op.positions)
	}
}

// runs op with the distribution; a message when the arguments do not name one
@(private = "file")
_with_dist :: proc(dist: Stats_Distribution, params: [^]f64, params_len: i64, op: ^_Dist_Op) -> string {
	if dist < min(Stats_Distribution) || dist > max(Stats_Distribution) {return "dist is not a valid stats_distribution"}
	@(static, rodata)
	counts := [Stats_Distribution]i64 {
		.Normal = 2,
		.Log_Normal = 2,
		.Student_T = 1,
		.Chi_Squared = 1,
		.Fisher_F = 2,
		.Noncentral_T = 2,
		.Noncentral_Chi_Squared = 2,
		.Noncentral_F = 3,
		.Studentized_Range = 2,
		.Gamma = 2,
		.Beta = 2,
		.Exponential = 1,
		.Uniform = 2,
		.Cauchy = 2,
		.Laplace = 2,
		.Logistic = 2,
		.Gumbel = 2,
		.Weibull = 2,
		.Gen_Extreme = 3,
		.Pareto = 2,
		.Gen_Pareto = 3,
		.Binomial = 2,
		.Poisson = 1,
		.Negative_Binomial = 2,
		.Geometric = 1,
		.Hypergeometric = 3,
		.Inverse_Gamma = 2,
		.Scaled_T = 3,
		.Beta_Binomial = 3,
	}
	if params == nil || params_len != counts[dist] {return "params does not hold the number of parameters of dist"}
	p := params[:params_len]
	#partial switch dist {
	case .Binomial, .Beta_Binomial, .Hypergeometric:
		for v, i in p {
			if (i == 0 || dist == .Hypergeometric) && (v != math.floor(v) || !(abs(v) <= 1 << 53)) {return "params: a count is not a whole number"}
		}
	}
	if dist == .Beta_Binomial && p[0] > 1 << 24 {return "params: the beta-binomial sums over its n + 1 outcomes, so n must be at most 2^24"}
	switch dist {
	case .Normal:
		_dist_op(st.Normal{p[0], p[1]}, op)
	case .Log_Normal:
		_dist_op(st.Log_Normal{p[0], p[1]}, op)
	case .Student_T:
		_dist_op(st.Student_T{p[0]}, op)
	case .Chi_Squared:
		_dist_op(st.Chi_Squared{p[0]}, op)
	case .Fisher_F:
		_dist_op(st.Fisher_F{p[0], p[1]}, op)
	case .Noncentral_T:
		_dist_op(st.Noncentral_T{p[0], p[1]}, op)
	case .Noncentral_Chi_Squared:
		_dist_op(st.Noncentral_Chi_Squared{p[0], p[1]}, op)
	case .Noncentral_F:
		_dist_op(st.Noncentral_F{p[0], p[1], p[2]}, op)
	case .Studentized_Range:
		_dist_op(st.Studentized_Range{p[0], p[1]}, op)
	case .Gamma:
		_dist_op(st.Gamma{p[0], p[1]}, op)
	case .Beta:
		_dist_op(st.Beta{p[0], p[1]}, op)
	case .Exponential:
		_dist_op(st.Exponential{p[0]}, op)
	case .Uniform:
		_dist_op(st.Uniform{p[0], p[1]}, op)
	case .Cauchy:
		_dist_op(st.Cauchy{p[0], p[1]}, op)
	case .Laplace:
		_dist_op(st.Laplace{p[0], p[1]}, op)
	case .Logistic:
		_dist_op(st.Logistic{p[0], p[1]}, op)
	case .Gumbel:
		_dist_op(st.Gumbel{p[0], p[1]}, op)
	case .Weibull:
		_dist_op(st.Weibull{p[0], p[1]}, op)
	case .Gen_Extreme:
		_dist_op(st.Gen_Extreme{p[0], p[1], p[2]}, op)
	case .Pareto:
		_dist_op(st.Pareto{p[0], p[1]}, op)
	case .Gen_Pareto:
		_dist_op(st.Gen_Pareto{p[0], p[1], p[2]}, op)
	case .Binomial:
		_dist_op(st.Binomial{int(p[0]), p[1]}, op)
	case .Poisson:
		_dist_op(st.Poisson{p[0]}, op)
	case .Negative_Binomial:
		_dist_op(st.Negative_Binomial{p[0], p[1]}, op)
	case .Geometric:
		_dist_op(st.Geometric{p[0]}, op)
	case .Hypergeometric:
		_dist_op(st.Hypergeometric{int(p[0]), int(p[1]), int(p[2])}, op)
	case .Inverse_Gamma:
		_dist_op(st.Inverse_Gamma{p[0], p[1]}, op)
	case .Scaled_T:
		_dist_op(st.Scaled_T{p[0], p[1], p[2]}, op)
	case .Beta_Binomial:
		_dist_op(st.Beta_Binomial{int(p[0]), p[1], p[2]}, op)
	}
	return ""
}

// One-sample Kolmogorov-Smirnov test: does x come from dist, its parameters
// fixed in advance? The statistic is D = sup |F_n - F|; for LESS / GREATER the
// one-sided D- = sup (F - F_n) and D+ = sup (F_n - F). AUTO and EXACT use the
// exact distribution of D, ASYMPTOTIC Kolmogorov's limit.
@(export, link_name = "wotan_stats_ks_test_one_sample")
wotan_stats_ks_test_one_sample :: proc "c" (
	x: [^]f64,
	x_len: i64,
	dist: Stats_Distribution,
	params: [^]f64,
	params_len: i64,
	alternative: Stats_Alternative,
	method: Stats_Method,
	out: ^Stats_Test_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_ks_test_one_sample"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if method < min(Stats_Method) || method > max(Stats_Method) {return _fail_in(.Invalid_Argument, fn, "method is not a valid stats_method")}
	op := _Dist_Op{kind = .Ks, x = xs, alternative = st.Alternative(alternative), method = st.Method(method)}
	if msg := _with_dist(dist, params, params_len, &op); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if !op.ok {return _fail_in(.Failed, fn, "the input is not valid for stats.ks_test_one_sample")}
	out^ = _stats_test_result(op.res)
	return .Ok
}

// Cramer-von Mises test that x comes from dist, its parameters fixed in
// advance; the p-value uses Csorgo and Faraway's finite-sample correction.
// At least 2 values.
@(export, link_name = "wotan_stats_cramer_von_mises")
wotan_stats_cramer_von_mises :: proc "c" (
	x: [^]f64,
	x_len: i64,
	dist: Stats_Distribution,
	params: [^]f64,
	params_len: i64,
	out: ^Stats_Test_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_cramer_von_mises"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	op := _Dist_Op{kind = .Cvm, x = xs}
	if msg := _with_dist(dist, params, params_len, &op); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if !op.ok {return _fail_in(.Failed, fn, "the input is not valid for stats.cramer_von_mises")}
	out^ = _stats_test_result(op.res)
	return .Ok
}

// A cumulative distribution function of your own: P(X <= x)
Stats_Cdf_Fn :: #type proc "c" (x: f64, user_data: rawptr) -> f64

// the library's cdf_fn takes no user pointer
@(private = "file", thread_local)
_cdf_fn: Stats_Cdf_Fn
@(private = "file", thread_local)
_cdf_data: rawptr
@(private = "file")
_cdf_tramp :: proc(x: f64) -> f64 {return _cdf_fn(x, _cdf_data)}

// wotan_stats_ks_test_one_sample against a distribution function of your own,
// called once per value of x.
@(export, link_name = "wotan_stats_ks_test_one_sample_fn")
wotan_stats_ks_test_one_sample_fn :: proc "c" (
	x: [^]f64,
	x_len: i64,
	cdf: Stats_Cdf_Fn,
	user_data: rawptr,
	alternative: Stats_Alternative,
	method: Stats_Method,
	out: ^Stats_Test_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_ks_test_one_sample_fn"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	if cdf == nil {return _fail_in(.Invalid_Argument, fn, "cdf is NULL")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if method < min(Stats_Method) || method > max(Stats_Method) {return _fail_in(.Invalid_Argument, fn, "method is not a valid stats_method")}
	old_fn, old_data := _cdf_fn, _cdf_data // the callback may run a test of its own
	_cdf_fn, _cdf_data = cdf, user_data
	res, ok := st.ks_test_one_sample_fn(xs, _cdf_tramp, st.Alternative(alternative), st.Method(method))
	_cdf_fn, _cdf_data = old_fn, old_data
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.ks_test_one_sample_fn")}
	out^ = _stats_test_result(res)
	return .Ok
}

// wotan_stats_cramer_von_mises against a distribution function of your own,
// called once per value of x.
@(export, link_name = "wotan_stats_cramer_von_mises_fn")
wotan_stats_cramer_von_mises_fn :: proc "c" (
	x: [^]f64,
	x_len: i64,
	cdf: Stats_Cdf_Fn,
	user_data: rawptr,
	out: ^Stats_Test_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_cramer_von_mises_fn"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	if cdf == nil {return _fail_in(.Invalid_Argument, fn, "cdf is NULL")}
	old_fn, old_data := _cdf_fn, _cdf_data
	_cdf_fn, _cdf_data = cdf, user_data
	res, ok := st.cramer_von_mises_fn(xs, _cdf_tramp)
	_cdf_fn, _cdf_data = old_fn, old_data
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.cramer_von_mises_fn")}
	out^ = _stats_test_result(res)
	return .Ok
}

// The line of a probability plot: ordered = intercept + slope * theoretical by
// least squares
Stats_Prob_Plot_Line :: struct {
	slope:     f64,
	intercept: f64,
	r:         f64, // correlation of the points (the PPCC)
}

// A probability plot (Q-Q plot) of x against dist: the quantiles of dist at the
// plotting positions, x in increasing order, and the line through them.
// out_theoretical and out_ordered may be NULL.
@(export, link_name = "wotan_stats_prob_plot")
wotan_stats_prob_plot :: proc "c" (
	x: [^]f64,
	x_len: i64,
	dist: Stats_Distribution,
	params: [^]f64,
	params_len: i64,
	positions: Stats_Plotting_Positions_Kind,
	out_line: ^Stats_Prob_Plot_Line,
	out_theoretical: ^^Array_F64,
	out_ordered: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_prob_plot"
	if out_theoretical != nil {out_theoretical^ = nil}
	if out_ordered != nil {out_ordered^ = nil}
	if out_line == nil {return _fail_in(.Invalid_Argument, fn, "out_line is NULL")}
	out_line^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	if positions < min(Stats_Plotting_Positions_Kind) || positions > max(Stats_Plotting_Positions_Kind) {return _fail_in(.Invalid_Argument, fn, "positions is not a valid stats_plotting_positions_kind")}
	op := _Dist_Op{kind = .Plot, x = xs, positions = st.Plotting_Positions(positions)}
	if msg := _with_dist(dist, params, params_len, &op); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if !op.ok {return _fail_in(.Failed, fn, "the input is not valid for stats.prob_plot")}
	out_line^ = {op.plot.slope, op.plot.intercept, op.plot.r}
	_give(out_theoretical, op.plot.theoretical)
	_give(out_ordered, op.plot.ordered)
	return .Ok
}

// hands v over as an array handle, or frees it when the caller wants none
@(private = "file")
_give :: proc(out: ^^Array_F64, v: []f64) {
	if out == nil {delete(v); return}
	out^ = new_clone(Array_F64{v})
}

@(private = "file")
_give_labels :: proc(out: ^^String_List, v: []string) {
	if out == nil {
		for s in v {delete(s)}
		delete(v)
		return
	}
	out^ = new_clone(String_List{v})
}

// The maximum likelihood fit of dist to x: wotan_stats_fit_<distribution>
// chosen by its kind. INVALID_ARGUMENT for a distribution without one
// (BINOMIAL needs the trials: wotan_stats_fit_binomial; the generalized
// Pareto's loc is 0 here). FAILED if x does not fit the distribution.
@(export, link_name = "wotan_stats_fit")
wotan_stats_fit :: proc "c" (x: [^]f64, x_len: i64, dist: Stats_Distribution, out: ^Stats_Distribution_Fit) -> Status {
	#partial switch dist {
	case .Normal:
		return wotan_stats_fit_normal(x, x_len, out)
	case .Log_Normal:
		return wotan_stats_fit_log_normal(x, x_len, out)
	case .Exponential:
		return wotan_stats_fit_exponential(x, x_len, out)
	case .Uniform:
		return wotan_stats_fit_uniform(x, x_len, out)
	case .Laplace:
		return wotan_stats_fit_laplace(x, x_len, out)
	case .Pareto:
		return wotan_stats_fit_pareto(x, x_len, out)
	case .Poisson:
		return wotan_stats_fit_poisson(x, x_len, out)
	case .Geometric:
		return wotan_stats_fit_geometric(x, x_len, out)
	case .Gamma:
		return wotan_stats_fit_gamma(x, x_len, out)
	case .Beta:
		return wotan_stats_fit_beta(x, x_len, out)
	case .Weibull:
		return wotan_stats_fit_weibull(x, x_len, out)
	case .Gumbel:
		return wotan_stats_fit_gumbel(x, x_len, out)
	case .Logistic:
		return wotan_stats_fit_logistic(x, x_len, out)
	case .Cauchy:
		return wotan_stats_fit_cauchy(x, x_len, out)
	case .Gen_Extreme:
		return wotan_stats_fit_gen_extreme(x, x_len, out)
	case .Negative_Binomial:
		return wotan_stats_fit_negative_binomial(x, x_len, out)
	case .Gen_Pareto:
		return wotan_stats_fit_gen_pareto(x, x_len, 0, out)
	}
	context = _context()
	_clear_error()
	if out != nil {out^ = {}}
	return _fail_in(.Invalid_Argument, "wotan_stats_fit", "dist has no maximum likelihood fit")
}

// The period-block return level of a fit of wotan_stats_fit_gen_extreme to the
// block maxima x, with its interval. PROFILE refits for the profile likelihood
// and needs x, the data of the fit; DELTA needs none (NULL, 0). period > 1.
@(export, link_name = "wotan_stats_gev_return_level")
wotan_stats_gev_return_level :: proc "c" (
	fit: ^Stats_Distribution_Fit,
	x: [^]f64,
	x_len: i64,
	period: f64,
	confidence: f64,
	method: Stats_Return_Level_Method,
	out: ^Stats_Return_Level,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_gev_return_level"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	if fit == nil {return _fail_in(.Invalid_Argument, fn, "fit is NULL")}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	if method < min(Stats_Return_Level_Method) || method > max(Stats_Return_Level_Method) {return _fail_in(.Invalid_Argument, fn, "method is not a valid stats_return_level_method")}
	if fit.n_params != 3 {return _fail_in(.Invalid_Argument, fn, "fit is not a fit of the generalized extreme value distribution")}
	f: st.Fit_Result(st.Gen_Extreme)
	f.dist = {fit.params[0], fit.params[1], fit.params[2]}
	f.se = fit.se
	for i in 0 ..< 3 {for j in 0 ..< 3 {f.cov[i][j] = fit.cov[i * 3 + j]}}
	f.log_likelihood, f.aic, f.bic = fit.log_likelihood, fit.aic, fit.bic
	f.n, f.k, f.converged = int(fit.n), int(fit.k), fit.converged != 0
	res, ok := st.gev_return_level(f, xs, period, confidence, st.Return_Level_Method(method))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.gev_return_level")}
	out^ = _stats_return_level(res)
	return .Ok
}

// ---------------------------------------------------------------------------
// Tests that evaluate your statistic
// ---------------------------------------------------------------------------

// A statistic of samples_count samples, sample j holding samples_lens[j]
// values (one fewer than yours when BCa leaves out each value in turn). With parallel it is called from several threads at once. The
// samples are only valid during the call.
Stats_Statistic_Fn :: #type proc "c" (samples: [^][^]f64, samples_lens: [^]i64, samples_count: i64, user_data: rawptr) -> f64

@(private = "file")
_Stat_Ctx :: struct {
	fn:   Stats_Statistic_Fn,
	data: rawptr,
}

@(private = "file")
_stat_tramp :: proc(samples: [][]f64, user_data: rawptr) -> f64 {
	c := (^_Stat_Ctx)(user_data)
	Sample :: struct {
		p: [^]f64,
		n: i64, // the jackknife of BCa leaves one value out
	}
	small: #soa[8]Sample
	k := len(samples)
	if k <= len(small) {
		for s, j in samples {small[j] = {raw_data(s), i64(len(s))}}
		return c.fn(&small.p[0], &small.n[0], i64(k), c.data)
	}
	ptrs := make([][^]f64, k)
	defer delete(ptrs)
	lens := make([]i64, k)
	defer delete(lens)
	for s, j in samples {ptrs[j], lens[j] = raw_data(s), i64(len(s))}
	return c.fn(raw_data(ptrs), raw_data(lens), i64(k), c.data)
}

@(private = "file")
_MAX_RESAMPLES :: 100_000_000

// What is exchangeable under the null hypothesis of a permutation test
Stats_Permutation_Type :: enum i32 {
	Independent = 0, // the observations between the samples
	Paired      = 1, // the values within each observation across the samples (one sample: the signs)
	Pairings    = 2, // which observations belong together (no association)
}

Stats_Permutation_Result :: struct {
	statistic:   f64, // on the observed data
	p_value:     f64,
	n_resamples: i64, // permutations evaluated
	exact:       i32, // 1: every distinct permutation was evaluated
}

@(private = "file")
_perm_out :: proc(r: st.Permutation_Result) -> Stats_Permutation_Result {
	return {r.statistic, r.p_value, i64(r.n_resamples), 1 if r.exact else 0}
}

// Permutation test of your statistic on the samples: exact, over every distinct
// permutation, when there are at most n_resamples of them (INDEPENDENT
// N! / (n_1! ... n_k!), PAIRED (k!)^n, 2^n for one sample, PAIRINGS
// (n!)^(k - 1)), otherwise over n_resamples random ones, with the p-value
// (b + 1) / (n_resamples + 1). TWO_SIDED is twice the smaller tail, at most 1.
// n_resamples: 1 .. 100000000 (9999 in Odin). out_null: the statistic of every
// permutation, or NULL. parallel: evaluate random permutations on several
// threads.
@(export, link_name = "wotan_stats_permutation_test")
wotan_stats_permutation_test :: proc "c" (
	samples: [^][^]f64,
	samples_lens: [^]i64,
	samples_count: i64,
	statistic: Stats_Statistic_Fn,
	user_data: rawptr,
	type: Stats_Permutation_Type,
	alternative: Stats_Alternative,
	n_resamples: i64,
	parallel: i32,
	out: ^Stats_Permutation_Result,
	out_null: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_permutation_test"
	if out_null != nil {out_null^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ss, ss_ok := _slices(samples, samples_lens, samples_count)
	if !ss_ok {return _fail_in(.Invalid_Argument, fn, "samples, samples_lens or samples_count is not valid")}
	if statistic == nil {return _fail_in(.Invalid_Argument, fn, "statistic is NULL")}
	if type < min(Stats_Permutation_Type) || type > max(Stats_Permutation_Type) {return _fail_in(.Invalid_Argument, fn, "type is not a valid stats_permutation_type")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if n_resamples < 1 || n_resamples > _MAX_RESAMPLES {return _fail_in(.Invalid_Argument, fn, "n_resamples is not in 1 .. 100000000")}
	ctx := _Stat_Ctx{statistic, user_data}
	res, ok := st.permutation_test(ss, _stat_tramp, &ctx, st.Permutation_Type(type), st.Alternative(alternative), int(n_resamples), out_null != nil, parallel != 0)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.permutation_test")}
	out^ = _perm_out(res)
	if out_null != nil {out_null^ = new_clone(Array_F64{res.null_distribution})}
	return .Ok
}

// Permutation test of mean(x) - mean(y) for two independent samples.
// n_resamples: 1 .. 100000000 (9999 in Odin); exact when there are no more
// permutations than that.
@(export, link_name = "wotan_stats_permutation_test_means")
wotan_stats_permutation_test_means :: proc "c" (
	x: [^]f64,
	x_len: i64,
	y: [^]f64,
	y_len: i64,
	alternative: Stats_Alternative,
	n_resamples: i64,
	out: ^Stats_Permutation_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_permutation_test_means"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	ys, ys_ok := _slice(y, y_len)
	if !ys_ok {return _fail_in(.Invalid_Argument, fn, "y is NULL or its length is negative")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if n_resamples < 1 || n_resamples > _MAX_RESAMPLES {return _fail_in(.Invalid_Argument, fn, "n_resamples is not in 1 .. 100000000")}
	res, ok := st.permutation_test_means(xs, ys, st.Alternative(alternative), int(n_resamples))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.permutation_test_means")}
	out^ = _perm_out(res)
	return .Ok
}

// Paired permutation test of the mean of x[i] - y[i]: the signs of the
// differences are exchangeable under the null.
// n_resamples: 1 .. 100000000 (9999 in Odin); exact when there are no more
// permutations than that.
@(export, link_name = "wotan_stats_permutation_test_paired")
wotan_stats_permutation_test_paired :: proc "c" (
	x: [^]f64,
	x_len: i64,
	y: [^]f64,
	y_len: i64,
	alternative: Stats_Alternative,
	n_resamples: i64,
	out: ^Stats_Permutation_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_permutation_test_paired"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	ys, ys_ok := _slice(y, y_len)
	if !ys_ok {return _fail_in(.Invalid_Argument, fn, "y is NULL or its length is negative")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if n_resamples < 1 || n_resamples > _MAX_RESAMPLES {return _fail_in(.Invalid_Argument, fn, "n_resamples is not in 1 .. 100000000")}
	res, ok := st.permutation_test_paired(xs, ys, st.Alternative(alternative), int(n_resamples))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.permutation_test_paired")}
	out^ = _perm_out(res)
	return .Ok
}

// Permutation test of Pearson's correlation of x and y.
// n_resamples: 1 .. 100000000 (9999 in Odin); exact when there are no more
// permutations than that.
@(export, link_name = "wotan_stats_permutation_test_correlation")
wotan_stats_permutation_test_correlation :: proc "c" (
	x: [^]f64,
	x_len: i64,
	y: [^]f64,
	y_len: i64,
	alternative: Stats_Alternative,
	n_resamples: i64,
	out: ^Stats_Permutation_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_permutation_test_correlation"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	ys, ys_ok := _slice(y, y_len)
	if !ys_ok {return _fail_in(.Invalid_Argument, fn, "y is NULL or its length is negative")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if n_resamples < 1 || n_resamples > _MAX_RESAMPLES {return _fail_in(.Invalid_Argument, fn, "n_resamples is not in 1 .. 100000000")}
	res, ok := st.permutation_test_correlation(xs, ys, st.Alternative(alternative), int(n_resamples))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.permutation_test_correlation")}
	out^ = _perm_out(res)
	return .Ok
}

// The interval of a bootstrap
Stats_Bootstrap_Method :: enum i32 {
	BCa        = 0, // bias-corrected and accelerated
	Percentile = 1,
	Basic      = 2, // reverse percentile
}

// How a resample is drawn from a sample of n values
Stats_Bootstrap_Resample :: enum i32 {
	IID          = 0, // n values with replacement
	Moving_Block = 1, // blocks of block_size consecutive values
	Stationary   = 2, // blocks of geometric length with mean block_size, wrapping around the end
}

Stats_Bootstrap_Result :: struct {
	statistic:      f64, // on the observed data
	ci_low:         f64,
	ci_high:        f64,
	standard_error: f64, // standard deviation of the bootstrap distribution
}

// Options of wotan_stats_bootstrap: zero the struct and set struct_size (or
// call wotan_stats_bootstrap_options_init); a zero field is the default.
Stats_Bootstrap_Options :: struct {
	struct_size: i64,
	confidence:  f64, // 0 = 0.95
	method:      Stats_Bootstrap_Method,
	paired:      i32, // resample the same observations of every sample
	n_resamples: i64, // 2 .. 100000000 (0 = 9999)
	resample:    Stats_Bootstrap_Resample,
	parallel:    i32, // draw and evaluate the resamples on several threads
	block_size:  i64, // MOVING_BLOCK and STATIONARY (0 = 1); these need PERCENTILE or BASIC
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_stats_bootstrap_options_init")
wotan_stats_bootstrap_options_init :: proc "c" (out: ^Stats_Bootstrap_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Stats_Bootstrap_Options)
}

// The bootstrap confidence interval of your statistic: resamples drawn with
// replacement, each sample on its own or, with options.paired, the same
// observations of every sample. options NULL = defaults (BCa, 95%, 9999
// resamples). out_distribution: the statistic of every resample, or NULL. The
// BCa interval is NaN when the whole distribution lies on one side of the
// observed statistic.
@(export, link_name = "wotan_stats_bootstrap")
wotan_stats_bootstrap :: proc "c" (
	samples: [^][^]f64,
	samples_lens: [^]i64,
	samples_count: i64,
	statistic: Stats_Statistic_Fn,
	user_data: rawptr,
	options: ^Stats_Bootstrap_Options,
	out: ^Stats_Bootstrap_Result,
	out_distribution: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_bootstrap"
	if out_distribution != nil {out_distribution^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ss, ss_ok := _slices(samples, samples_lens, samples_count)
	if !ss_ok {return _fail_in(.Invalid_Argument, fn, "samples, samples_lens or samples_count is not valid")}
	if statistic == nil {return _fail_in(.Invalid_Argument, fn, "statistic is NULL")}
	o, o_ok := _read_options(options, Stats_Bootstrap_Options)
	if !o_ok {return _fail_in(.Invalid_Argument, fn, "struct_size of the options is not set")}
	if o.confidence == 0 {o.confidence = 0.95}
	if o.n_resamples == 0 {o.n_resamples = 9999}
	if o.block_size == 0 {o.block_size = 1}
	if o.method < min(Stats_Bootstrap_Method) || o.method > max(Stats_Bootstrap_Method) {return _fail_in(.Invalid_Argument, fn, "options.method is out of range")}
	if o.resample < min(Stats_Bootstrap_Resample) || o.resample > max(Stats_Bootstrap_Resample) {return _fail_in(.Invalid_Argument, fn, "options.resample is out of range")}
	if o.n_resamples < 2 || o.n_resamples > _MAX_RESAMPLES {return _fail_in(.Invalid_Argument, fn, "options.n_resamples is not in 2 .. 100000000")}
	ctx := _Stat_Ctx{statistic, user_data}
	res, ok := st.bootstrap(
		ss,
		_stat_tramp,
		&ctx,
		o.confidence,
		st.Bootstrap_Method(o.method),
		int(o.n_resamples),
		o.paired != 0,
		out_distribution != nil,
		o.parallel != 0,
		st.Bootstrap_Resample(o.resample),
		int(o.block_size),
	)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.bootstrap")}
	out^ = {res.statistic, res.ci_low, res.ci_high, res.standard_error}
	if out_distribution != nil {out_distribution^ = new_clone(Array_F64{res.bootstrap_distribution})}
	return .Ok
}

// The bootstrap interval and standard error from a bootstrap distribution you
// have: from wotan_stats_bootstrap, or resamples drawn another way. The samples
// and the statistic are needed for the observed value and BCa's jackknife.
@(export, link_name = "wotan_stats_bootstrap_interval")
wotan_stats_bootstrap_interval :: proc "c" (
	samples: [^][^]f64,
	samples_lens: [^]i64,
	samples_count: i64,
	statistic: Stats_Statistic_Fn,
	user_data: rawptr,
	distribution: [^]f64,
	distribution_len: i64,
	confidence: f64,
	method: Stats_Bootstrap_Method,
	paired: i32,
	out: ^Stats_Bootstrap_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_bootstrap_interval"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ss, ss_ok := _slices(samples, samples_lens, samples_count)
	if !ss_ok {return _fail_in(.Invalid_Argument, fn, "samples, samples_lens or samples_count is not valid")}
	if statistic == nil {return _fail_in(.Invalid_Argument, fn, "statistic is NULL")}
	ds, ds_ok := _slice(distribution, distribution_len)
	if !ds_ok {return _fail_in(.Invalid_Argument, fn, "distribution is NULL or its length is negative")}
	if method < min(Stats_Bootstrap_Method) || method > max(Stats_Bootstrap_Method) {return _fail_in(.Invalid_Argument, fn, "method is not a valid stats_bootstrap_method")}
	ctx := _Stat_Ctx{statistic, user_data}
	res, ok := st.bootstrap_interval(ss, _stat_tramp, ds, &ctx, confidence, st.Bootstrap_Method(method), paired != 0)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.bootstrap_interval")}
	out^ = {res.statistic, res.ci_low, res.ci_high, res.standard_error}
	return .Ok
}

// ---------------------------------------------------------------------------
// 2 x 2 tables
// ---------------------------------------------------------------------------
// tables holds n_tables tables of four counts each: a, b, c, d for the table
// {a, b; c, d}, one table (stratum or study) after the other. For the
// meta-analyses a row is a group: events, then non-events.

@(private = "file")
_tables :: proc(p: [^]i64, n: i64) -> (t: [][2][2]int, ok: bool) {
	if n < 0 || n > max(i64) / 32 || (p == nil && n > 0) {return}
	for v in p[:4 * n] {if v < 0 || v > 1 << 50 {return}}
	return ([^][2][2]int)(p)[:n], true
}

// The Cochran-Mantel-Haenszel test of stratified 2 x 2 tables
Stats_Cmh_Result :: struct {
	statistic:  f64, // chi-squared on 1 df; the sum of the top-left counts for the exact test
	p_value:    f64,
	odds_ratio: f64, // the Mantel-Haenszel common odds ratio; the conditional MLE for the exact test
	ci_low:     f64,
	ci_high:    f64,
}

// The Cochran-Mantel-Haenszel test that the common odds ratio of the tables is
// 1, with the odds ratio and its interval. correction: Yates' continuity
// correction (1 in Odin); exact: the exact conditional test, for at most 100000
// observations in all.
@(export, link_name = "wotan_stats_cmh_test")
wotan_stats_cmh_test :: proc "c" (
	tables: [^]i64,
	n_tables: i64,
	correction: i32,
	exact: i32,
	alternative: Stats_Alternative,
	confidence: f64,
	out: ^Stats_Cmh_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_cmh_test"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ts, ts_ok := _tables(tables, n_tables)
	if !ts_ok {return _fail_in(.Invalid_Argument, fn, "tables is NULL, n_tables is negative, or a count is negative or above 2^50")}
	if alternative < min(Stats_Alternative) || alternative > max(Stats_Alternative) {return _fail_in(.Invalid_Argument, fn, "alternative is not a valid stats_alternative")}
	if exact != 0 {
		total := 0
		for t in ts {
			for r in t {for v in r {total = min(total + v, 1 << 50)}}
		}
		if total > 100_000 {return _fail_in(.Invalid_Argument, fn, "the exact test takes at most 100000 observations")}
	}
	res, ok := st.cmh_test(ts, correction != 0, exact != 0, st.Alternative(alternative), confidence)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.cmh_test")}
	out^ = {res.statistic, res.p_value, res.odds_ratio, res.ci_low, res.ci_high}
	return .Ok
}

// The Breslow-Day test that the odds ratios of at least 2 tables are equal.
// tarone: with Tarone's correction.
@(export, link_name = "wotan_stats_breslow_day_test")
wotan_stats_breslow_day_test :: proc "c" (
	tables: [^]i64,
	n_tables: i64,
	tarone: i32,
	out: ^Stats_Test_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_breslow_day_test"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ts, ts_ok := _tables(tables, n_tables)
	if !ts_ok {return _fail_in(.Invalid_Argument, fn, "tables is NULL, n_tables is negative, or a count is negative or above 2^50")}
	res, ok := st.breslow_day_test(ts, tarone != 0)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.breslow_day_test")}
	out^ = _stats_test_result(res)
	return .Ok
}

// The effect size of a 2 x 2 table
Stats_Binary_Measure :: enum i32 {
	Log_Odds_Ratio      = 0,
	Log_Risk_Ratio      = 1,
	Risk_Difference     = 2,
	Peto_Log_Odds_Ratio = 3,
}

// The effect wotan_stats_meta_mantel_haenszel pools
Stats_Mh_Measure :: enum i32 {
	Odds_Ratio      = 0,
	Risk_Ratio      = 1,
	Risk_Difference = 2,
}

// The effect size and sampling variance of every table, written to out_yi and
// out_vi (n_tables values each), ready for wotan_stats_meta_analysis. add is
// added to the counts of a table with a zero (0.5 in Odin). NaN where the
// measure does not exist.
@(export, link_name = "wotan_stats_effect_sizes_binary")
wotan_stats_effect_sizes_binary :: proc "c" (
	tables: [^]i64,
	n_tables: i64,
	measure: Stats_Binary_Measure,
	add: f64,
	out_yi: [^]f64,
	out_vi: [^]f64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_effect_sizes_binary"
	ts, ts_ok := _tables(tables, n_tables)
	if !ts_ok {return _fail_in(.Invalid_Argument, fn, "tables is NULL, n_tables is negative, or a count is negative or above 2^50")}
	if measure < min(Stats_Binary_Measure) || measure > max(Stats_Binary_Measure) {return _fail_in(.Invalid_Argument, fn, "measure is not a valid stats_binary_measure")}
	if n_tables > 0 && (out_yi == nil || out_vi == nil) {return _fail_in(.Invalid_Argument, fn, "out_yi or out_vi is NULL")}
	yi, vi, ok := st.effect_sizes_binary(ts, st.Binary_Measure(measure), add, context.temp_allocator)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.effect_sizes_binary")}
	copy(out_yi[:n_tables], yi)
	copy(out_vi[:n_tables], vi)
	return .Ok
}

// The Mantel-Haenszel fixed-effect meta-analysis of 2 x 2 tables; ratios are
// pooled on the log scale. correct: the continuity correction of the
// Cochran-Mantel-Haenszel test (1 in Odin).
@(export, link_name = "wotan_stats_meta_mantel_haenszel")
wotan_stats_meta_mantel_haenszel :: proc "c" (
	tables: [^]i64,
	n_tables: i64,
	measure: Stats_Mh_Measure,
	correct: i32,
	confidence: f64,
	out: ^Stats_Meta_Mh_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_meta_mantel_haenszel"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ts, ts_ok := _tables(tables, n_tables)
	if !ts_ok {return _fail_in(.Invalid_Argument, fn, "tables is NULL, n_tables is negative, or a count is negative or above 2^50")}
	if measure < min(Stats_Mh_Measure) || measure > max(Stats_Mh_Measure) {return _fail_in(.Invalid_Argument, fn, "measure is not a valid stats_mh_measure")}
	res, ok := st.meta_mantel_haenszel(ts, st.Mh_Measure(measure), correct != 0, confidence)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.meta_mantel_haenszel")}
	out^ = _stats_meta_mh_result(res)
	return .Ok
}

// Peto's fixed-effect meta-analysis of the log odds ratios of 2 x 2 tables.
@(export, link_name = "wotan_stats_meta_peto")
wotan_stats_meta_peto :: proc "c" (
	tables: [^]i64,
	n_tables: i64,
	confidence: f64,
	out: ^Stats_Meta_Mh_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_meta_peto"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	ts, ts_ok := _tables(tables, n_tables)
	if !ts_ok {return _fail_in(.Invalid_Argument, fn, "tables is NULL, n_tables is negative, or a count is negative or above 2^50")}
	res, ok := st.meta_peto(ts, confidence)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.meta_peto")}
	out^ = _stats_meta_mh_result(res)
	return .Ok
}

// ---------------------------------------------------------------------------
// Groups of vectors, raters
// ---------------------------------------------------------------------------
// groups: one matrix per group, observations in rows, row-major with cols
// columns; groups_rows[g] is the number of rows of group g.

@(private = "file")
_group_matrices :: proc(groups: [^][^]f64, rows: [^]i64, count, cols: i64) -> (out: [][][]f64, ok: bool) {
	if count < 0 || cols < 1 || (count > 0 && (groups == nil || rows == nil)) {return}
	out = make([][][]f64, count, context.temp_allocator)
	for g in 0 ..< count {
		n := rows[g]
		if n < 0 || n > max(i64) / 8 / cols || (groups[g] == nil && n > 0) {return nil, false}
		out[g] = make([][]f64, n, context.temp_allocator)
		for i in 0 ..< n {out[g][i] = groups[g][i * cols:][:cols]}
	}
	return out, true
}

// One of the four statistics of a multivariate analysis of variance
Stats_Manova_Test :: struct {
	value:     f64, // the statistic itself
	statistic: f64, // its F approximation
	df1:       f64,
	df2:       f64,
	p_value:   f64,
}

Stats_Manova_Result :: struct {
	pillai:           Stats_Manova_Test, // Pillai's trace: the most robust
	wilks:            Stats_Manova_Test, // Wilks' lambda; small values reject
	hotelling_lawley: Stats_Manova_Test,
	roy:              Stats_Manova_Test, // Roy's largest root; its p is a lower bound
	df_hypothesis:    f64, // groups - 1
	df_error:         f64, // observations - groups
}

@(private = "file")
_manova_test_out :: proc(t: st.Manova_Test) -> Stats_Manova_Test {return {t.value, t.statistic, t.df1, t.df2, t.p_value}}

// Box's M test of equal covariance matrices
Stats_Box_M_Result :: struct {
	m:         f64,
	chi2:      f64, // the chi-squared approximation
	df_chi2:   f64,
	p_chi2:    f64,
	statistic: f64, // the F approximation
	df1:       f64,
	df2:       f64,
	p_value:   f64, // from the F approximation
}

// One-way multivariate analysis of variance: do the groups have the same mean
// vector? At least 2 groups and more observations than groups + cols - 1.
@(export, link_name = "wotan_stats_manova_oneway")
wotan_stats_manova_oneway :: proc "c" (
	groups: [^][^]f64,
	groups_rows: [^]i64,
	groups_count: i64,
	cols: i64,
	out: ^Stats_Manova_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_manova_oneway"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	gs, gs_ok := _group_matrices(groups, groups_rows, groups_count, cols)
	if !gs_ok {return _fail_in(.Invalid_Argument, fn, "groups, groups_rows, groups_count or cols is not valid")}
	res, ok := st.manova_oneway(gs)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.manova_oneway")}
	out^ = {
		pillai           = _manova_test_out(res.tests[.Pillai]),
		wilks            = _manova_test_out(res.tests[.Wilks]),
		hotelling_lawley = _manova_test_out(res.tests[.Hotelling_Lawley]),
		roy              = _manova_test_out(res.tests[.Roy]),
		df_hypothesis    = res.df_hypothesis,
		df_error         = res.df_error,
	}
	return .Ok
}

// Box's M test that the groups have the same covariance matrix. Every group
// needs more than cols observations.
@(export, link_name = "wotan_stats_box_m")
wotan_stats_box_m :: proc "c" (
	groups: [^][^]f64,
	groups_rows: [^]i64,
	groups_count: i64,
	cols: i64,
	out: ^Stats_Box_M_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_box_m"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	gs, gs_ok := _group_matrices(groups, groups_rows, groups_count, cols)
	if !gs_ok {return _fail_in(.Invalid_Argument, fn, "groups, groups_rows, groups_count or cols is not valid")}
	res, ok := st.box_m(gs)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.box_m")}
	out^ = {res.m, res.chi2, res.df_chi2, res.p_chi2, res.statistic, res.df1, res.df2, res.p_value}
	return .Ok
}

// One intraclass correlation
Stats_Icc_Row :: struct {
	icc:     f64,
	f:       f64, // F test of icc = 0
	df1:     f64,
	df2:     f64,
	p_value: f64,
	lower:   f64, // confidence interval
	upper:   f64,
}

// The six intraclass correlations of Shrout and Fleiss: icc1 one-way random,
// icc2 random raters with absolute agreement, icc3 fixed raters with
// consistency; the k forms are for the mean of all raters
Stats_Icc_Result :: struct {
	icc1:        Stats_Icc_Row,
	icc2:        Stats_Icc_Row,
	icc3:        Stats_Icc_Row,
	icc1k:       Stats_Icc_Row,
	icc2k:       Stats_Icc_Row,
	icc3k:       Stats_Icc_Row,
	ms_subjects: f64, // mean squares: between subjects
	ms_raters:   f64, // between raters
	ms_error:    f64, // residual of the two-way layout
	ms_within:   f64, // within subjects
	n_subjects:  i64,
	n_raters:    i64,
}

@(private = "file")
_icc_out :: proc(r: st.Icc_Result) -> (o: Stats_Icc_Result) {
	row :: proc(x: st.Icc_Row) -> Stats_Icc_Row {return {x.icc, x.f, x.df1, x.df2, x.p_value, x.lower, x.upper}}
	o.icc1, o.icc2, o.icc3 = row(r.rows[.ICC1]), row(r.rows[.ICC2]), row(r.rows[.ICC3])
	o.icc1k, o.icc2k, o.icc3k = row(r.rows[.ICC1k]), row(r.rows[.ICC2k]), row(r.rows[.ICC3k])
	o.ms_subjects, o.ms_raters, o.ms_error, o.ms_within = r.ms_subjects, r.ms_raters, r.ms_error, r.ms_within
	o.n_subjects, o.n_raters = i64(r.n_subjects), i64(r.n_raters)
	return
}

// Intraclass correlations of x, one array per subject with a value per rater.
// confidence 0 = 0.95.
@(export, link_name = "wotan_stats_icc")
wotan_stats_icc :: proc "c" (
	x: [^][^]f64,
	x_lens: [^]i64,
	x_count: i64,
	confidence: f64,
	out: ^Stats_Icc_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_icc"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	xs, xs_ok := _slices(x, x_lens, x_count)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x, x_lens or x_count is not valid")}
	res, ok := st.icc(xs, confidence)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.icc")}
	out^ = _icc_out(res)
	return .Ok
}

// wotan_stats_icc on the rater columns of a DataFrame (raters NULL: all numeric
// columns); subjects with a null or NaN are left out.
@(export, link_name = "wotan_stats_icc_from_df")
wotan_stats_icc_from_df :: proc "c" (
	df: ^Core_Dataframe,
	raters: [^]cstring,
	raters_len: i64,
	confidence: f64,
	out: ^Stats_Icc_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_icc_from_df"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	names, names_ok := _strings(raters, raters_len)
	if !names_ok {return _fail_in(.Invalid_Argument, fn, "raters is NULL or its length is negative")}
	if raters_len == 0 {names = nil}
	res, ok := st.icc_from_df(&df.df, names, confidence)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.icc_from_df")}
	out^ = _icc_out(res)
	return .Ok
}

// ---------------------------------------------------------------------------
// Survival by columns
// ---------------------------------------------------------------------------

// wotan_stats_logrank_test on DataFrame columns: time (numeric), event (Bool or
// numeric, nonzero = event), group and an optional strata column (NULL = none;
// Int, Bool or String). Rows with a null in a column used are left out. Groups
// are numbered in sorted order of their labels, which out_group_labels returns
// (may be NULL). options.strata is not used.
@(export, link_name = "wotan_stats_logrank_test_from_df")
wotan_stats_logrank_test_from_df :: proc "c" (
	df: ^Core_Dataframe,
	time: cstring,
	event: cstring,
	group: cstring,
	options: ^Stats_Logrank_Options,
	strata: cstring,
	out: ^^Stats_Logrank_Result,
	out_group_labels: ^^String_List,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_logrank_test_from_df"
	if out_group_labels != nil {out_group_labels^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	o, msg := _stats_logrank_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	res, labels, ok := st.logrank_test_from_df(&df.df, string(time), string(event), string(group), o, string(strata))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.logrank_test_from_df")}
	out^ = new_clone(Stats_Logrank_Result{res})
	_give_labels(out_group_labels, labels)
	return .Ok
}

// wotan_stats_cumulative_incidence on DataFrame columns: time numeric, cause
// whole-number codes (0 = censored), optional group and strata columns (NULL =
// none), numbered in sorted order of their labels. out_group_labels: the
// labels of the groups (may be NULL; an empty list without group). Rows with a
// null in a column used are left out.
@(export, link_name = "wotan_stats_cumulative_incidence_from_df")
wotan_stats_cumulative_incidence_from_df :: proc "c" (
	df: ^Core_Dataframe,
	time: cstring,
	cause: cstring,
	group: cstring,
	strata: cstring,
	rho: f64,
	out: ^^Stats_Cif_Result,
	out_group_labels: ^^String_List,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_cumulative_incidence_from_df"
	if out_group_labels != nil {out_group_labels^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	res, labels, ok := st.cumulative_incidence_from_df(&df.df, string(time), string(cause), string(group), string(strata), rho)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.cumulative_incidence_from_df")}
	out^ = new_clone(Stats_Cif_Result{res})
	_give_labels(out_group_labels, labels)
	return .Ok
}

// Curve i of a cumulative incidence at time t, with its variance (out_variance
// may be NULL): 0 before the curve's first time, NaN after the group's last
// time.
@(export, link_name = "wotan_stats_cif_at")
wotan_stats_cif_at :: proc "c" (
	h: ^Stats_Cif_Result,
	i: i64,
	t: f64,
	out_estimate: ^f64,
	out_variance: ^f64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_cif_at"
	if out_estimate == nil {return _fail_in(.Invalid_Argument, fn, "out_estimate is NULL")}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if i < 0 || i >= i64(len(h.value.curves)) {return _fail_in(.Invalid_Argument, fn, "i is not the index of a curve")}
	e, v := st.cif_at(&h.value.curves[i], t)
	out_estimate^ = e
	if out_variance != nil {out_variance^ = v}
	return .Ok
}

// The number of Gray's tests of a cumulative incidence: one per cause, 0 with
// a single group.
@(export, link_name = "wotan_stats_cif_result_count_tests")
wotan_stats_cif_result_count_tests :: proc "c" (h: ^Stats_Cif_Result) -> i64 {
	return 0 if h == nil else i64(len(h.value.tests))
}

// Gray's test i that the groups have the same cumulative incidence, and its
// cause (out_cause may be NULL).
@(export, link_name = "wotan_stats_cif_result_get_tests")
wotan_stats_cif_result_get_tests :: proc "c" (
	h: ^Stats_Cif_Result,
	i: i64,
	out_cause: ^i64,
	out: ^Stats_Test_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_cif_result_get_tests"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if i < 0 || i >= i64(len(h.value.tests)) {return _fail_in(.Invalid_Argument, fn, "i is not the index of a test")}
	t := h.value.tests[i]
	out^ = _stats_test_result(t.test)
	if out_cause != nil {out_cause^ = i64(t.cause)}
	return .Ok
}

// ---------------------------------------------------------------------------
// Splines and smoothing
// ---------------------------------------------------------------------------

Stats_Spline_Kind :: enum i32 {
	B_Spline = 0, // R's bs()
	Natural  = 1, // R's ns(): linear beyond the boundary knots
}

// Options of a spline basis: zero the struct and set struct_size (or call
// wotan_stats_spline_options_init); a zero field is the default.
Stats_Spline_Options :: struct {
	struct_size:  i64,
	df:           i64, // degrees of freedom: interior knots at quantiles of x (0 = not given; at most 10000)
	knots:        [^]f64, // interior knots (override df)
	knots_len:    i64,
	degree:       i64, // B_SPLINE only: degree of the pieces (0 = 3; at most 31)
	intercept:    i32, // keep the first basis function
	boundary:     [^]f64, // the two boundary knots (NULL = the range of x)
	boundary_len: i64,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_stats_spline_options_init")
wotan_stats_spline_options_init :: proc "c" (out: ^Stats_Spline_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Stats_Spline_Options)
}

// A spline basis: evaluate it with wotan_stats_spline_basis_predict, free it
// with wotan_stats_spline_basis_free.
Stats_Spline_Basis :: struct {
	value: st.Spline_Basis,
}

// Frees the handle (NULL is ignored).
@(export, link_name = "wotan_stats_spline_basis_free")
wotan_stats_spline_basis_free :: proc "c" (h: ^Stats_Spline_Basis) {
	if h == nil {return}
	context = runtime.default_context()
	st.spline_basis_destroy(&h.value)
	free(h)
}

// The number of columns of the basis (0 for NULL)
@(export, link_name = "wotan_stats_spline_basis_get_columns")
wotan_stats_spline_basis_get_columns :: proc "c" (h: ^Stats_Spline_Basis) -> i64 {return 0 if h == nil else i64(h.value.columns)}

// The degree of the pieces (0 for NULL)
@(export, link_name = "wotan_stats_spline_basis_get_degree")
wotan_stats_spline_basis_get_degree :: proc "c" (h: ^Stats_Spline_Basis) -> i64 {return 0 if h == nil else i64(h.value.degree)}

// The interior knots; borrowed, valid while the handle lives
@(export, link_name = "wotan_stats_spline_basis_get_knots")
wotan_stats_spline_basis_get_knots :: proc "c" (h: ^Stats_Spline_Basis, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.value.knots))}
	return nil if h == nil else raw_data(h.value.knots)
}

// The two boundary knots; borrowed, valid while the handle lives
@(export, link_name = "wotan_stats_spline_basis_get_boundary")
wotan_stats_spline_basis_get_boundary :: proc "c" (h: ^Stats_Spline_Basis, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0 if h == nil else 2}
	return nil if h == nil else raw_data(h.value.boundary[:])
}

// A spline basis of x and its columns at x, ready as predictors of
// wotan_stats_glm and the other regressions (R's bs and ns). A NaN in x gives a
// row of NaN. options NULL = defaults. out_design: one row of the result per
// column of the basis (may be NULL).
@(export, link_name = "wotan_stats_spline_basis_new")
wotan_stats_spline_basis_new :: proc "c" (
	kind: Stats_Spline_Kind,
	x: [^]f64,
	x_len: i64,
	options: ^Stats_Spline_Options,
	out: ^^Stats_Spline_Basis,
	out_design: ^^Array_Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_spline_basis_new"
	if out_design != nil {out_design^ = nil}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if kind < min(Stats_Spline_Kind) || kind > max(Stats_Spline_Kind) {return _fail_in(.Invalid_Argument, fn, "kind is not a valid stats_spline_kind")}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	o, o_ok := _read_options(options, Stats_Spline_Options)
	if !o_ok {return _fail_in(.Invalid_Argument, fn, "struct_size of the options is not set")}
	knots, knots_ok := _slice(o.knots, o.knots_len)
	if !knots_ok {return _fail_in(.Invalid_Argument, fn, "options.knots is NULL or its length is negative")}
	boundary, boundary_ok := _slice(o.boundary, o.boundary_len)
	if !boundary_ok {return _fail_in(.Invalid_Argument, fn, "options.boundary is NULL or its length is negative")}
	if o.df < 0 || o.df > 10_000 {return _fail_in(.Invalid_Argument, fn, "options.df is not in 0 .. 10000")}
	so := st.Spline_Options{int(o.df), knots, int(o.degree), o.intercept != 0, boundary}
	b: st.Spline_Basis
	design: [][]f64
	ok: bool
	if kind == .B_Spline {b, design, ok = st.bs_basis(xs, so)} else {b, design, ok = st.ns_basis(xs, so)}
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.bs_basis or ns_basis")}
	out^ = new_clone(Stats_Spline_Basis{b})
	if out_design != nil {out_design^ = new_clone(Array_Array_F64{design})} else {st.spline_design_destroy(design)}
	return .Ok
}

// The columns of the basis at new points: the same knots, values beyond the
// boundary knots extrapolated as R does.
@(export, link_name = "wotan_stats_spline_basis_predict")
wotan_stats_spline_basis_predict :: proc "c" (
	h: ^Stats_Spline_Basis,
	x: [^]f64,
	x_len: i64,
	out: ^^Array_Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_spline_basis_predict"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	design, ok := st.spline_basis_predict(&h.value, xs)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.spline_basis_predict")}
	out^ = new_clone(Array_Array_F64{design})
	return .Ok
}

// The names prefix1, prefix2, ... of the columns.
@(export, link_name = "wotan_stats_spline_basis_names")
wotan_stats_spline_basis_names :: proc "c" (
	h: ^Stats_Spline_Basis,
	prefix: cstring,
	out: ^^String_List,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_spline_basis_names"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	out^ = new_clone(String_List{st.spline_basis_names(&h.value, string(prefix))})
	return .Ok
}

// R's splineDesign: the B-spline basis of order ord (degree ord - 1; 1 .. 32,
// 4 in Odin) on the knots, or its derivatives (derivs, recycled over x; NULL =
// the values), as knots_len - ord columns. Without outer_ok, x must lie between
// knots[ord - 1] and knots[knots_len - ord].
@(export, link_name = "wotan_stats_spline_design")
wotan_stats_spline_design :: proc "c" (
	knots: [^]f64,
	knots_len: i64,
	x: [^]f64,
	x_len: i64,
	ord: i64,
	derivs: [^]i64,
	derivs_len: i64,
	outer_ok: i32,
	out: ^^Array_Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_spline_design"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	ks, ks_ok := _slice(knots, knots_len)
	if !ks_ok {return _fail_in(.Invalid_Argument, fn, "knots is NULL or its length is negative")}
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	ds, ds_ok := _slice(derivs, derivs_len)
	if !ds_ok {return _fail_in(.Invalid_Argument, fn, "derivs is NULL or its length is negative")}
	design, ok := st.spline_design(ks, xs, int(ord), transmute([]int)ds, outer_ok != 0)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.spline_design")}
	out^ = new_clone(Array_Array_F64{design})
	return .Ok
}

// R's lowess: the smooth of y at the increasing x. f: the share of the points in
// each local fit (2/3 in Odin); iterations: robustifying iterations (3; at most
// 1000); delta: points closer than this to the last fitted one are interpolated
// (negative = 0.01 * range(x)). out_x: x in increasing order, out_order: the
// index in the input of each (both may be NULL).
@(export, link_name = "wotan_stats_lowess")
wotan_stats_lowess :: proc "c" (
	x: [^]f64,
	x_len: i64,
	y: [^]f64,
	y_len: i64,
	f: f64,
	iterations: i64,
	delta: f64,
	out_fitted: ^^Array_F64,
	out_x: ^^Array_F64,
	out_order: ^^Array_I64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_lowess"
	if out_x != nil {out_x^ = nil}
	if out_order != nil {out_order^ = nil}
	if out_fitted == nil {return _fail_in(.Invalid_Argument, fn, "out_fitted is NULL")}
	out_fitted^ = nil
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	ys, ys_ok := _slice(y, y_len)
	if !ys_ok {return _fail_in(.Invalid_Argument, fn, "y is NULL or its length is negative")}
	if iterations < 0 || iterations > 1000 {return _fail_in(.Invalid_Argument, fn, "iterations is not in 0 .. 1000")}
	res, ok := st.lowess(xs, ys, f, int(iterations), delta)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.lowess")}
	out_fitted^ = new_clone(Array_F64{res.fitted})
	_give(out_x, res.x)
	if out_order != nil {out_order^ = new_clone(Array_I64{transmute([]i64)res.order})} else {delete(res.order)}
	return .Ok
}

// R's loess.smooth: a loess smooth of y at evaluation equally spaced points over
// the range of x (1 .. 1000000; 50 in Odin). span 2/3, LINEAR and SYMMETRIC in
// Odin. out_grid may be NULL.
@(export, link_name = "wotan_stats_loess_smooth")
wotan_stats_loess_smooth :: proc "c" (
	x: [^]f64,
	x_len: i64,
	y: [^]f64,
	y_len: i64,
	span: f64,
	degree: Stats_Loess_Degree,
	family: Stats_Loess_Family,
	evaluation: i64,
	out_smooth: ^^Array_F64,
	out_grid: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_loess_smooth"
	if out_grid != nil {out_grid^ = nil}
	if out_smooth == nil {return _fail_in(.Invalid_Argument, fn, "out_smooth is NULL")}
	out_smooth^ = nil
	xs, xs_ok := _slice(x, x_len)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x is NULL or its length is negative")}
	ys, ys_ok := _slice(y, y_len)
	if !ys_ok {return _fail_in(.Invalid_Argument, fn, "y is NULL or its length is negative")}
	if degree < min(Stats_Loess_Degree) || degree > max(Stats_Loess_Degree) {return _fail_in(.Invalid_Argument, fn, "degree is not a valid stats_loess_degree")}
	if family < min(Stats_Loess_Family) || family > max(Stats_Loess_Family) {return _fail_in(.Invalid_Argument, fn, "family is not a valid stats_loess_family")}
	if evaluation < 1 || evaluation > 1_000_000 {return _fail_in(.Invalid_Argument, fn, "evaluation is not in 1 .. 1000000")}
	grid, smooth, ok := st.loess_smooth(xs, ys, span, st.Loess_Degree(degree), st.Loess_Family(family), int(evaluation))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.loess_smooth")}
	out_smooth^ = new_clone(Array_F64{smooth})
	_give(out_grid, grid)
	return .Ok
}

// The contribution of every term of a generalized additive model to its
// predictor at new points: x as in wotan_stats_gam_predict, one row of the
// result per predictor.
@(export, link_name = "wotan_stats_gam_predict_terms")
wotan_stats_gam_predict_terms :: proc "c" (
	r: ^Stats_Gam_Result,
	x: [^][^]f64,
	x_lens: [^]i64,
	x_count: i64,
	out: ^^Array_Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_gam_predict_terms"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if r == nil {return _fail_in(.Invalid_Argument, fn, "r is NULL")}
	xs, xs_ok := _slices(x, x_lens, x_count)
	if !xs_ok {return _fail_in(.Invalid_Argument, fn, "x, x_lens or x_count is not valid")}
	terms, ok := st.gam_predict_terms(&r.value, xs)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.gam_predict_terms")}
	out^ = new_clone(Array_Array_F64{terms})
	return .Ok
}

// ---------------------------------------------------------------------------
// Nonlinear least squares
// ---------------------------------------------------------------------------

// Fills out_fitted (one value per observation) with the model at params.
Stats_Nls_Model_Func :: #type proc "c" (params: [^]f64, params_len: i64, out_fitted: [^]f64, out_fitted_len: i64, user_data: rawptr)

// Fills out_jac (observations x parameters, row-major) with the derivatives of
// the fitted values by the parameters.
Stats_Nls_Jacobian_Func :: #type proc "c" (params: [^]f64, params_len: i64, out_jac: [^]f64, out_jac_len: i64, user_data: rawptr)

// Options: zero the struct and set struct_size (or call
// wotan_stats_nls_options_init); a zero field is the default.
Stats_Nls_Options :: struct {
	struct_size: i64,
	weights:     [^]f64, // prior weights >= 0 (NULL = 1); weight 0 leaves an observation out
	weights_len: i64,
	lower:       [^]f64, // bounds per parameter (NULL = none; infinities allowed)
	lower_len:   i64,
	upper:       [^]f64,
	upper_len:   i64,
	max_iter:    i64, // trust-region iterations (0 = 5000)
	confidence:  f64, // level of ci_low / ci_high (0 = 0.95)
	jacobian:    Stats_Nls_Jacobian_Func, // NULL: Richardson-extrapolated differences
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_stats_nls_options_init")
wotan_stats_nls_options_init :: proc "c" (out: ^Stats_Nls_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Stats_Nls_Options)
}

// the user_data of a fit made from C; the handle owns it (EXTRA_FREE in
// tools/capi_gen), because the later calls on the fit evaluate the model
@(private = "file")
_Nls_Ctx :: struct {
	model:    Stats_Nls_Model_Func,
	jacobian: Stats_Nls_Jacobian_Func,
	data:     rawptr,
}

@(private = "file")
_nls_model_tramp :: proc(params: []f64, fitted: []f64, user_data: rawptr) {
	c := (^_Nls_Ctx)(user_data)
	c.model(raw_data(params), i64(len(params)), raw_data(fitted), i64(len(fitted)), c.data)
}

@(private = "file")
_nls_jacobian_tramp :: proc(params: []f64, jac: []f64, user_data: rawptr) {
	c := (^_Nls_Ctx)(user_data)
	c.jacobian(raw_data(params), i64(len(params)), raw_data(jac), i64(len(jac)), c.data)
}

// Nonlinear least squares: fits the model to y from the start values. names (one
// per parameter) may be NULL ("b1", "b2", ... then). FAILED for lengths that
// differ, non-finite y or start, negative weights, a start outside the bounds,
// no more observations than parameters, or a model that is not finite at the
// start. The fit keeps the model, the Jacobian and user_data, and the profile
// intervals, robust covariances and predictions call them again: what user_data
// points to must live as long as the fit is used. options NULL = defaults.
@(export, link_name = "wotan_stats_nls")
wotan_stats_nls :: proc "c" (
	y: [^]f64,
	y_len: i64,
	model: Stats_Nls_Model_Func,
	start: [^]f64,
	start_len: i64,
	names: [^]cstring,
	names_len: i64,
	user_data: rawptr,
	options: ^Stats_Nls_Options,
	out: ^^Stats_Nls_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_nls"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	ys, ys_ok := _slice(y, y_len)
	if !ys_ok {return _fail_in(.Invalid_Argument, fn, "y is NULL or its length is negative")}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	ss, ss_ok := _slice(start, start_len)
	if !ss_ok {return _fail_in(.Invalid_Argument, fn, "start is NULL or its length is negative")}
	ns, ns_ok := _strings(names, names_len)
	if !ns_ok {return _fail_in(.Invalid_Argument, fn, "names is NULL or its length is negative")}
	if names_len == 0 {ns = nil}
	m, m_ok := _read_options(options, Stats_Nls_Options)
	if !m_ok {return _fail_in(.Invalid_Argument, fn, "struct_size of the options is not set")}
	if _over(m.max_iter) {return _fail_in(.Invalid_Argument, fn, "options.max_iter must be at most 2^24")}
	o := st.Nls_Options{max_iter = int(m.max_iter), confidence = m.confidence}
	sok: bool
	if o.weights, sok = _slice(m.weights, m.weights_len); !sok {return _fail_in(.Invalid_Argument, fn, "options.weights is NULL or its length is negative")}
	if o.lower, sok = _slice(m.lower, m.lower_len); !sok {return _fail_in(.Invalid_Argument, fn, "options.lower is NULL or its length is negative")}
	if o.upper, sok = _slice(m.upper, m.upper_len); !sok {return _fail_in(.Invalid_Argument, fn, "options.upper is NULL or its length is negative")}
	if m.jacobian != nil {o.jacobian = _nls_jacobian_tramp}
	ctx := new_clone(_Nls_Ctx{model, m.jacobian, user_data})
	res, ok := st.nls(ys, _nls_model_tramp, ss, ns, ctx, o)
	if !ok {free(ctx)}
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.nls")}
	out^ = new_clone(Stats_Nls_Result{res})
	return .Ok
}

// Predictions of the model at m new points, with delta-method standard errors
// and the intervals of options.interval. user_data describes the new points as
// the fit's user_data describes the data: the fit's model fills m values from
// it. options.offset is not used. options NULL = defaults.
@(export, link_name = "wotan_stats_nls_prediction")
wotan_stats_nls_prediction :: proc "c" (
	r: ^Stats_Nls_Result,
	user_data: rawptr,
	m: i64,
	options: ^Stats_Predict_Options,
	out: ^^Stats_Model_Prediction,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_nls_prediction"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if r == nil {return _fail_in(.Invalid_Argument, fn, "r is NULL")}
	o, msg := _stats_predict_options_in(options)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if m < 1 || m > 100_000_000 {return _fail_in(.Invalid_Argument, fn, "m is not in 1 .. 100000000")}
	ctx := (^_Nls_Ctx)(r.value.user_data)^
	ctx.data = user_data
	pred, ok := st.nls_prediction(&r.value, &ctx, int(m), o)
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.nls_prediction")}
	out^ = new_clone(Stats_Model_Prediction{pred})
	return .Ok
}

// ---------------------------------------------------------------------------
// Summaries as text
// ---------------------------------------------------------------------------
// Each writes the summary table to out_buf, NUL-terminated and cut to buf_len
// - 1 bytes, and returns its full length (without the NUL), so that you can
// call it with NULL, 0 first to size the buffer. -1 for a NULL handle.

// The summary of a repeated-measures analysis of variance as text; returns its length.
@(export, link_name = "wotan_stats_anova_rm_summary")
wotan_stats_anova_rm_summary :: proc "c" (r: ^Stats_Rm_Anova_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.anova_rm_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a Cox regression as text; returns its length.
@(export, link_name = "wotan_stats_cox_summary")
wotan_stats_cox_summary :: proc "c" (r: ^Stats_Cox_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.cox_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a generalized additive model as text; returns its length.
@(export, link_name = "wotan_stats_gam_summary")
wotan_stats_gam_summary :: proc "c" (r: ^Stats_Gam_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.gam_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a generalized linear model as text; returns its length.
@(export, link_name = "wotan_stats_glm_summary")
wotan_stats_glm_summary :: proc "c" (r: ^Stats_Glm_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.glm_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a generalized linear mixed model as text; returns its length.
@(export, link_name = "wotan_stats_glmm_summary")
wotan_stats_glmm_summary :: proc "c" (r: ^Stats_Glmm_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.glmm_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a loess fit as text; returns its length.
@(export, link_name = "wotan_stats_loess_summary")
wotan_stats_loess_summary :: proc "c" (r: ^Stats_Loess_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.loess_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a linear mixed model as text; returns its length.
@(export, link_name = "wotan_stats_mixed_summary")
wotan_stats_mixed_summary :: proc "c" (r: ^Stats_Mixed_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.mixed_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// The summary of a nonlinear least-squares fit as text; returns its length.
@(export, link_name = "wotan_stats_nls_summary")
wotan_stats_nls_summary :: proc "c" (r: ^Stats_Nls_Result, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if r == nil {return -1}
	return _copy_string(st.nls_summary(&r.value, context.temp_allocator), out_buf, buf_len)
}

// ---------------------------------------------------------------------------
// Fields of handles, factors
// ---------------------------------------------------------------------------

// A rule of thumb an observation breaks; wotan_stats_glm_influence_result_get_flags
// returns the sum of 1 << flag
Stats_Influence_Flag :: enum i32 {
	Dfbetas  = 0, // some |dfbetas| > 1
	Dffits   = 1, // |dffits| > 3 sqrt(p / (n - p))
	Covratio = 2, // |1 - covratio| > 3 p / (n - p)
	Cooks    = 3, // the F(p, n - p) distribution function at Cook's distance > 0.5
	Hat      = 4, // leverage > 3 p / n
}

// The rules of thumb observation i breaks, as the sum of 1 << flag (0 for an
// invalid handle or index)
@(export, link_name = "wotan_stats_glm_influence_result_get_flags")
wotan_stats_glm_influence_result_get_flags :: proc "c" (h: ^Stats_Glm_Influence_Result, i: i64) -> u32 {
	if h == nil || i < 0 || i >= i64(len(h.value.flags)) {return 0}
	return _set_out(h.value.flags[i])
}

// The term of parametric row i; returns the length of the text, -1 for an
// invalid handle or index.
@(export, link_name = "wotan_stats_gam_anova_result_get_parametric_term")
wotan_stats_gam_anova_result_get_parametric_term :: proc "c" (h: ^Stats_Gam_Anova_Result, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.parametric)) {return -1}
	return _copy_string(h.value.parametric[i].term, out_buf, buf_len)
}

// The term of nonparametric row i; returns the length of the text, -1 for an
// invalid handle or index.
@(export, link_name = "wotan_stats_gam_anova_result_get_nonparametric_term")
wotan_stats_gam_anova_result_get_nonparametric_term :: proc "c" (h: ^Stats_Gam_Anova_Result, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.nonparametric)) {return -1}
	return _copy_string(h.value.nonparametric[i].term, out_buf, buf_len)
}

// The number of levels of factor i of a design (0 for an invalid handle or index)
@(export, link_name = "wotan_stats_model_matrix_result_count_factors_levels")
wotan_stats_model_matrix_result_count_factors_levels :: proc "c" (h: ^Stats_Model_Matrix_Result, i: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.factors)) {return 0}
	return i64(len(h.value.factors[i].levels))
}

// Level j of factor i of a design; returns the length of the text, -1 for an
// invalid handle or index.
@(export, link_name = "wotan_stats_model_matrix_result_get_factors_levels")
wotan_stats_model_matrix_result_get_factors_levels :: proc "c" (h: ^Stats_Model_Matrix_Result, i: i64, j: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.factors)) || j < 0 || j >= i64(len(h.value.factors[i].levels)) {return -1}
	return _copy_string(h.value.factors[i].levels[j], out_buf, buf_len)
}

// The number of String predictors of a fit of wotan_stats_glm_from_df
@(export, link_name = "wotan_stats_glm_result_count_factors")
wotan_stats_glm_result_count_factors :: proc "c" (h: ^Stats_Glm_Result) -> i64 {
	return 0 if h == nil else i64(len(h.value.data.factors))
}

// The column of String predictor i; returns the length of the text, -1 for an
// invalid handle or index.
@(export, link_name = "wotan_stats_glm_result_get_factors_name")
wotan_stats_glm_result_get_factors_name :: proc "c" (h: ^Stats_Glm_Result, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.data.factors)) {return -1}
	return _copy_string(h.value.data.factors[i].name, out_buf, buf_len)
}

// The number of levels of String predictor i (0 for an invalid handle or index)
@(export, link_name = "wotan_stats_glm_result_count_factors_levels")
wotan_stats_glm_result_count_factors_levels :: proc "c" (h: ^Stats_Glm_Result, i: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.data.factors)) {return 0}
	return i64(len(h.value.data.factors[i].levels))
}

// Level j of String predictor i; returns the length of the text, -1 for an
// invalid handle or index.
@(export, link_name = "wotan_stats_glm_result_get_factors_levels")
wotan_stats_glm_result_get_factors_levels :: proc "c" (h: ^Stats_Glm_Result, i: i64, j: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.data.factors)) || j < 0 || j >= i64(len(h.value.data.factors[i].levels)) {return -1}
	return _copy_string(h.value.data.factors[i].levels[j], out_buf, buf_len)
}

// Covariate j of a Cox regression as fitted, one value per row; borrowed,
// valid while the handle lives. NULL for an invalid handle or index.
@(export, link_name = "wotan_stats_cox_result_get_x")
wotan_stats_cox_result_get_x :: proc "c" (h: ^Stats_Cox_Result, j: i64, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0}
	if h == nil || j < 0 || j >= i64(len(h.value.data.x)) {return nil}
	if out_len != nil {out_len^ = i64(len(h.value.data.x[j]))}
	return raw_data(h.value.data.x[j])
}

// The generalized Pareto fit of a peaks-over-threshold analysis; params: shape,
// loc (= the threshold), scale.
@(export, link_name = "wotan_stats_pot_result_get_fit")
wotan_stats_pot_result_get_fit :: proc "c" (
	h: ^Stats_Pot_Result,
	out: ^Stats_Distribution_Fit,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_pot_result_get_fit"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	return _fit_out(fn, h.value.fit, true, out)
}

// The columns of a design as arrays, one row of the result per column: the
// predictors as wotan_stats_glm and the other regressions take them.
@(export, link_name = "wotan_stats_model_matrix_columns")
wotan_stats_model_matrix_columns :: proc "c" (
	mm: ^Stats_Model_Matrix_Result,
	out: ^^Array_Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_model_matrix_columns"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if mm == nil {return _fail_in(.Invalid_Argument, fn, "mm is NULL")}
	out^ = new_clone(Array_Array_F64{st.model_matrix_columns(&mm.value)})
	return .Ok
}

// The codes 0, 1, ... of a categorical column (Int, Bool or String) in sorted
// order of its labels, -1 for a null, and the labels (out_labels may be NULL).
@(export, link_name = "wotan_stats_factor_codes")
wotan_stats_factor_codes :: proc "c" (
	df: ^Core_Dataframe,
	name: cstring,
	out_codes: ^^Array_I64,
	out_labels: ^^String_List,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_stats_factor_codes"
	if out_labels != nil {out_labels^ = nil}
	if out_codes == nil {return _fail_in(.Invalid_Argument, fn, "out_codes is NULL")}
	out_codes^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	codes, labels, ok := st.factor_codes(&df.df, string(name))
	if !ok {return _fail_in(.Failed, fn, "the input is not valid for stats.factor_codes")}
	out_codes^ = new_clone(Array_I64{transmute([]i64)codes})
	_give_labels(out_labels, labels)
	return .Ok
}
