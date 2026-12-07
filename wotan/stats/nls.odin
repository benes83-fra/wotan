package stats

import w "../core"
import la "../linalg"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

// Nonlinear least squares (R's nls, scipy's curve_fit): the parameters θ
// that minimize Σ w_i (y_i - f_i(θ))² for a model f given as a procedure,
// with standard errors, t tests and Wald intervals from the linearization
// at the solution (summary.nls), profile-t confidence intervals
// (confint.nls), the log-likelihood with AIC and BIC (logLik.nls) and the
// F test of nested models (anova.nls).
//
// The fit runs optimize.least_squares (bounded Levenberg-Marquardt) from
// the start values, then polishes with Gauss-Newton steps (Householder QR
// of √W J, step halving) until Bates and Watts' relative offset - the
// convergence criterion R reports - stops falling. The Jacobian is the
// analytic one when options.jacobian is given, else central differences
// refined by Richardson extrapolation (about 11 correct digits; R uses
// forward differences, about 7).

// Fills fitted (one value per observation) with the model at params.
Nls_Model_Func :: proc(params: []f64, fitted: []f64, user_data: rawptr)

// Fills jac (observations x parameters, row-major) with the derivatives
// of the fitted values by the parameters at params.
Nls_Jacobian_Func :: proc(params: []f64, jac: []f64, user_data: rawptr)

Nls_Options :: struct {
	weights:    []f64, // prior weights >= 0 (nil = 1); weight 0 leaves an observation out
	jacobian:   Nls_Jacobian_Func, // nil: Richardson-extrapolated differences
	lower:      []f64, // bounds per parameter (nil = none; ±Inf allowed)
	upper:      []f64,
	max_iter:   int, // Levenberg-Marquardt iterations (0 = 500)
	confidence: f64, // level of ci_low / ci_high (0 = 0.95)
}

Nls_Result :: struct {
	names:          []string,
	params:         []f64,
	std_errors:     []f64,
	statistics:     []f64, // t = params / std_errors
	p_values:       []f64, // two-sided, t with df_resid
	ci_low:         []f64, // Wald intervals params ± t std_errors (see nls_profile_intervals)
	ci_high:        []f64,
	cov:            []f64, // σ² (Jᵀ W J)⁻¹, p x p row-major (see nls_set_robust_cov)
	cov_type:       Cov_Type, // .Model, or the sandwich set by nls_set_robust_cov
	clusters:       int, // groups of a Cluster covariance (t statistics on clusters - 1 df)
	fitted:         []f64,
	residuals:      []f64, // y - fitted (unweighted)
	n:              int, // observations with positive weight
	df_resid:       f64, // n - p
	rss:            f64, // Σ w (y - fitted)²
	sigma:          f64, // √(rss / df_resid): the residual standard error
	log_likelihood: f64, // with σ² estimated (R's logLik.nls)
	aic:            f64, // -2 llf + 2 (p + 1)
	bic:            f64,
	convergence:    f64, // relative offset at the solution (R's "achieved convergence tolerance")
	confidence:     f64, // level of ci_low / ci_high
	iterations:     int, // Levenberg-Marquardt + Gauss-Newton iterations
	converged:      bool, // relative offset <= 1e-6 (R's default stops at 1e-5)
	// the problem, kept for nls_profile_intervals (user_data must still be valid then)
	model:          Nls_Model_Func,
	jacobian:       Nls_Jacobian_Func,
	user_data:      rawptr,
	y, weights:     []f64,
	lower, upper:   []f64,
	allocator:      mem.Allocator,
}

// Fits the model to y from the start values. names (one per parameter)
// may be nil ("b1", "b2", ... then). ok is false for invalid input (lengths
// that differ, non-finite y or start, negative weights, start outside the
// bounds, no more observations than parameters) or when the model gives
// non-finite values at the start. A fit whose Jacobian is rank deficient
// at the solution has NaN standard errors.
//
//     // y = b1 (1 - exp(-b2 x))
//     model :: proc(b: []f64, f: []f64, data: rawptr) {
//         x := (^[]f64)(data)^
//         for xi, i in x {f[i] = b[0] * (1 - math.exp(-b[1] * xi))}
//     }
//     fit, _ := stats.nls(y, model, {500, 1e-4}, {"b1", "b2"}, &x)
//     defer stats.nls_destroy(&fit)
nls :: proc(
	y: []f64,
	model: Nls_Model_Func,
	start: []f64,
	names: []string = nil,
	user_data: rawptr = nil,
	options := Nls_Options{},
	allocator := context.allocator,
) -> (
	res: Nls_Result,
	ok: bool,
) {
	n, p := len(y), len(start)
	if p == 0 || model == nil || !_all_finite(y) || !_all_finite(start) {return}
	if names != nil && len(names) != p {return}
	if options.weights != nil {
		if len(options.weights) != n {return}
		for v in options.weights {if !(v >= 0) || math.is_inf(v) {return}}
	}
	lower, upper := options.lower, options.upper
	if lower != nil && len(lower) != p {return}
	if upper != nil && len(upper) != p {return}
	for j in 0 ..< p {
		lo := lower[j] if lower != nil else math.inf_f64(-1)
		hi := upper[j] if upper != nil else math.inf_f64(1)
		if math.is_nan(lo) || math.is_nan(hi) || !(start[j] >= lo && start[j] <= hi) {return}
	}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	pr := _Nls_Problem {
		y         = y,
		weights   = options.weights,
		model     = model,
		jacobian  = options.jacobian,
		user_data = user_data,
		lower     = lower,
		upper     = upper,
		p         = p,
		max_iter  = options.max_iter if options.max_iter > 0 else 5000,
	}
	n_pos := n
	if options.weights != nil {
		n_pos = 0
		for v in options.weights {if v > 0 {n_pos += 1}}
	}
	if n_pos <= p {return}

	theta := slice.clone(start, context.temp_allocator)
	{
		f := make([]f64, n, context.temp_allocator)
		model(theta, f, user_data)
		if !_all_finite(f) {return}
	}
	fit := _nls_fit(&pr, theta, -1)
	if !fit.ok {return}

	// statistics at the solution
	res.allocator = allocator
	res.n = n_pos
	res.df_resid = f64(n_pos - p)
	res.rss = fit.rss
	res.sigma = math.sqrt(fit.rss / res.df_resid)
	res.convergence = fit.offset
	res.iterations = fit.iterations
	res.converged = fit.offset <= 1e-6
	res.params = slice.clone(theta, allocator)
	res.names = make([]string, p, allocator)
	for j in 0 ..< p {
		res.names[j] =
			strings.clone(names[j], allocator) if names != nil else fmt.aprintf("b%d", j + 1, allocator = allocator)
	}
	res.fitted = make([]f64, n, allocator)
	model(theta, res.fitted, user_data)
	res.residuals = make([]f64, n, allocator)
	for i in 0 ..< n {res.residuals[i] = y[i] - res.fitted[i]}

	// (Jᵀ W J)⁻¹ from the QR of √W J
	cov_u := make([]f64, p * p, context.temp_allocator)
	{
		a := _nls_weighted_jacobian(&pr, theta, nil)
		qraux := make([]f64, p, context.temp_allocator)
		rank, fok := la.qr_factor(a, n, p, qraux, .Fail, 1e-28)
		if fok && rank == p {
			la.qr_r_inverse_cross(a, n, p, cov_u)
		} else {
			for &v in cov_u {v = math.nan_f64()}
		}
	}
	s2 := res.sigma * res.sigma
	res.cov = make([]f64, p * p, allocator)
	for v, i in cov_u {res.cov[i] = v * s2}
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	res.confidence = conf
	_nls_wald_table(&res)

	// log-likelihood (R's logLik.nls; zero weights left out)
	{
		nf := f64(n_pos)
		slw: _Sum
		if options.weights !=
		   nil {for v in options.weights {if v > 0 {_sum_add(&slw, math.ln(v))}}}
		res.log_likelihood =
			-nf * (math.ln(2 * math.PI) + 1 - math.ln(nf) - _sum(slw) / nf + math.ln(fit.rss)) / 2
		k := f64(p + 1)
		res.aic = -2 * res.log_likelihood + 2 * k
		res.bic = -2 * res.log_likelihood + k * math.ln(nf)
	}

	res.model, res.jacobian, res.user_data = model, options.jacobian, user_data
	res.y = slice.clone(y, allocator)
	if options.weights != nil {res.weights = slice.clone(options.weights, allocator)}
	if lower != nil {res.lower = slice.clone(lower, allocator)}
	if upper != nil {res.upper = slice.clone(upper, allocator)}
	return res, true
}

nls_destroy :: proc(r: ^Nls_Result) {
	a := r.allocator
	for s in r.names {delete(s, a)}
	delete(r.names, a)
	delete(r.params, a)
	delete(r.std_errors, a)
	delete(r.statistics, a)
	delete(r.p_values, a)
	delete(r.ci_low, a)
	delete(r.ci_high, a)
	delete(r.cov, a)
	delete(r.fitted, a)
	delete(r.residuals, a)
	delete(r.y, a)
	delete(r.weights, a)
	delete(r.lower, a)
	delete(r.upper, a)
	r^ = {}
}

// Profile-t confidence intervals (R's confint.nls, Bates and Watts 1988):
// for parameter j the limits are the values c where the profile statistic
// τ(c) = sign(c - θ_j) √(S(c) - S(θ)) / σ, S(c) the residual sum of
// squares minimized over the other parameters with θ_j = c, equals the
// t quantile on df_resid degrees of freedom. Unlike Wald intervals they
// follow the curvature of the model. The limits are solved exactly (R
// interpolates a spline through a sampled profile, good to about 3
// digits); a limit the profile never reaches (within the bounds, or 1000
// standard errors) is NaN. Uses the model and user_data of the fit.
nls_profile_intervals :: proc(
	r: ^Nls_Result,
	level := 0.95,
	allocator := context.allocator,
) -> (
	low, high: []f64,
	ok: bool,
) {
	p := len(r.params)
	if p == 0 || r.model == nil || !_valid_confidence(level) || !(r.df_resid > 0) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	pr := _nls_problem_of(r)
	crit := student_t_isf(Student_T{r.df_resid}, (1 - level) / 2)
	low = make([]f64, p, allocator)
	high = make([]f64, p, allocator)
	for j in 0 ..< p {
		low[j] = _nls_profile_limit(&pr, r, j, -1, crit)
		high[j] = _nls_profile_limit(&pr, r, j, 1, crit)
	}
	return low, high, true
}

// One point of the profile of parameter j: the other parameters refitted
// with θ_j = value, and τ = sign(value - θ_j) √(S(value) - S(θ)) / σ (a
// row of R's profile.nls). params has all parameters, value at j.
nls_profile_point :: proc(
	r: ^Nls_Result,
	j: int,
	value: f64,
	allocator := context.allocator,
) -> (
	tau: f64,
	params: []f64,
	ok: bool,
) {
	p := len(r.params)
	if j < 0 || j >= p || r.model == nil || math.is_nan(value) || math.is_inf(value) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	pr := _nls_problem_of(r)
	theta := slice.clone(r.params, context.temp_allocator)
	theta[j] = value
	fit := _nls_fit(&pr, theta, j)
	if !fit.ok {return}
	tau = math.sqrt(max(fit.rss - r.rss, 0)) / r.sigma
	if value < r.params[j] {tau = -tau}
	return tau, slice.clone(theta, allocator), true
}

// Predictions at m new points with delta-method standard errors and
// intervals (R's predict.nls gives the values only; the intervals are
// those of investr::predFit). user_data describes the new points the way
// the fit's user_data describes the data: the fit's model fills m values
// from it, and its jacobian (or Richardson differences) the gradient g of
// each prediction. se_fit = √(gᵀ V g) with V the parameter covariance (the
// fit's or options.cov); intervals are fit ± t se_fit, or
// fit ± t √(se_fit² + σ²/w) for prediction intervals, t on df_resid
// (clusters - 1 for confidence intervals after a Cluster
// nls_set_robust_cov).
// options.offset is not used (ok = false when given).
nls_prediction :: proc(
	r: ^Nls_Result,
	user_data: rawptr,
	m: int,
	options := Predict_Options{},
	allocator := context.allocator,
) -> (
	pred: Model_Prediction,
	ok: bool,
) {
	p := len(r.params)
	if m <= 0 || p == 0 || r.model == nil || options.offset != nil || !(r.df_resid > 0) {return}
	opts := options
	cov, conf := _predict_check(&opts, r.cov, m, p) or_return
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	pr := _nls_problem_of(r)
	pr.y = make([]f64, m, context.temp_allocator)
	pr.weights = nil
	pr.user_data = user_data
	jac := make([]f64, m * p, context.temp_allocator)
	if pr.jacobian != nil {
		pr.jacobian(r.params, jac, user_data)
	} else {
		_nls_fd_jacobian(&pr, r.params, jac)
	}

	pred.residual_scale = r.sigma
	pred.df = r.df_resid if opts.interval == .Prediction else _nls_wald_df(r)
	q := student_t_isf(Student_T{pred.df}, (1 - conf) / 2) if opts.interval != .None else 0
	_predict_alloc(&pred, m, opts.interval, allocator)
	r.model(r.params, pred.fit, user_data)
	s2 := r.sigma * r.sigma
	for i in 0 ..< m {
		se := _quad_se(cov, jac[i * p:(i + 1) * p])
		pred.se_fit[i] = se
		mu := pred.fit[i]
		switch opts.interval {
		case .None:
		case .Confidence:
			pred.low[i], pred.high[i] = mu - q * se, mu + q * se
		case .Prediction:
			wi := opts.weights[i] if opts.weights != nil else 1
			s := math.sqrt(se * se + s2 / wi)
			pred.low[i], pred.high[i] = mu - q * s, mu + q * s
		}
	}
	return pred, true
}

// The sandwich covariance of the parameters (R's sandwich::vcovHC and
// friends on an nls fit; see sandwich_cov): bread (Jᵀ W J)⁻¹, scores
// w_i e_i J_i, leverages of √W J. Observations with weight 0 are left out
// (groups are given for all observations of the fit); cluster_adjust
// Default is Full. .Model gives the fit's σ² (Jᵀ W J)⁻¹. Uses the model
// and user_data of the fit.
nls_robust_cov :: proc(
	r: ^Nls_Result,
	options: Robust_Cov_Options,
	allocator := context.allocator,
) -> (
	cov: []f64,
	ok: bool,
) {
	cov, _, ok = _nls_robust_cov(r, options, allocator)
	return
}

// Replaces the covariance of the fit by a sandwich (or, with .Model, the
// model-based one again) and recomputes std_errors, statistics, p_values
// and the Wald intervals (t on df_resid, clusters - 1 for Cluster). Sets
// cov_type and clusters; nls_prediction uses the new covariance. Leaves
// the fit unchanged when ok is false.
nls_set_robust_cov :: proc(r: ^Nls_Result, options: Robust_Cov_Options) -> (ok: bool) {
	w.TEMP_GUARD()
	cov, G := _nls_robust_cov(r, options, context.temp_allocator) or_return
	if len(r.cov) != len(cov) {return}
	copy(r.cov, cov)
	r.cov_type = options.type
	r.clusters = G
	_nls_wald_table(r)
	return true
}

@(private = "file")
_nls_wald_df :: proc(r: ^Nls_Result) -> f64 {
	return f64(r.clusters - 1) if r.cov_type == .Cluster else r.df_resid
}

@(private = "file")
_nls_wald_table :: proc(r: ^Nls_Result) {
	p := len(r.params)
	df := _nls_wald_df(r)
	crit := student_t_isf(Student_T{df}, (1 - r.confidence) / 2)
	for j in 0 ..< p {
		se := math.sqrt(r.cov[j * p + j])
		b := r.params[j]
		r.std_errors[j] = se
		r.statistics[j] = b / se
		r.p_values[j] = _p_t(r.statistics[j], df, .Two_Sided)
		r.ci_low[j], r.ci_high[j] = b - crit * se, b + crit * se
	}
}

@(private = "file")
_nls_robust_cov :: proc(
	r: ^Nls_Result,
	options: Robust_Cov_Options,
	allocator: mem.Allocator,
) -> (
	cov: []f64,
	clusters: int,
	ok: bool,
) {
	p := len(r.params)
	if p == 0 || r.model == nil {return}
	n := len(r.y)
	if options.type == .Cluster && len(options.groups) != n {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	pr := _nls_problem_of(r)
	// QR of √W J: bread (Jᵀ W J)⁻¹ and the leverages
	a := _nls_weighted_jacobian(&pr, r.params, nil)
	qraux := make([]f64, p, ta)
	rank, fok := la.qr_factor(a, n, p, qraux, .Fail, 1e-28)
	if !fok || rank < p {return}
	bread := make([]f64, p * p, ta)
	la.qr_r_inverse_cross(a, n, p, bread)
	if options.type == .Model {
		cov = make([]f64, p * p, allocator)
		s2 := r.sigma * r.sigma
		for v, i in bread {cov[i] = v * s2}
		return cov, 0, true
	}
	hat := make([]f64, n, ta)
	{
		col := make([]f64, n, ta)
		for j in 0 ..< p {
			for &v in col {v = 0}
			col[j] = 1
			la.qr_qy(a, n, qraux, p, col)
			for i in 0 ..< n {hat[i] += col[i] * col[i]}
		}
	}
	// unweighted Jacobian rows of the observations with positive weight
	full := make([]f64, n * p, ta)
	if pr.jacobian != nil {
		pr.jacobian(r.params, full, pr.user_data)
	} else {
		_nls_fd_jacobian(&pr, r.params, full)
	}
	m := r.n
	x := make([]f64, m * p, ta)
	res := make([]f64, m, ta)
	h := make([]f64, m, ta)
	opts := options
	if options.type == .Cluster {opts.groups = make([]int, m, ta)}
	k := 0
	for i in 0 ..< n {
		wi := r.weights[i] if r.weights != nil else 1
		if wi == 0 {continue}
		copy(x[k * p:(k + 1) * p], full[i * p:(i + 1) * p])
		res[k] = wi * r.residuals[i]
		h[k] = hat[i]
		if options.type == .Cluster {opts.groups[k] = options.groups[i]}
		k += 1
	}
	return sandwich_cov(bread, x, res, h, opts, allocator)
}

// F test of nested fits to the same data (R's anova.nls): restricted has
// fewer parameters. F = ((RSS_r - RSS_f) / (p_f - p_r)) / (RSS_f / df_f).
nls_anova :: proc(restricted, full: ^Nls_Result) -> (res: Test_Result, ok: bool) {
	df := full.df_resid
	d := restricted.df_resid - df
	if !(d > 0) || full.n != restricted.n || !(df > 0) {return}
	res.statistic = ((restricted.rss - full.rss) / d) / (full.rss / df)
	res.df, res.df2 = d, df
	res.p_value = fisher_f_sf(Fisher_F{d, df}, res.statistic)
	return res, true
}

// A summary table in the style of R's summary.nls.
nls_summary :: proc(r: ^Nls_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	fmt.sbprintf(
		&b,
		"Nonlinear least squares: %d observations, %d parameters\n\n",
		r.n,
		len(r.params),
	)
	fmt.sbprintf(
		&b,
		"%-12s %14s %14s %10s %10s\n",
		"",
		"Estimate",
		"Std. Error",
		"t value",
		"Pr(>|t|)",
	)
	for nm, j in r.names {
		fmt.sbprintf(
			&b,
			"%-12s %14.6g %14.6g %10.3f %10.4g\n",
			nm,
			r.params[j],
			r.std_errors[j],
			r.statistics[j],
			r.p_values[j],
		)
	}
	fmt.sbprintf(
		&b,
		"\nResidual standard error: %.6g on %.0f degrees of freedom\n",
		r.sigma,
		r.df_resid,
	)
	fmt.sbprintf(&b, "Log-likelihood %.6g, AIC %.6g, BIC %.6g\n", r.log_likelihood, r.aic, r.bic)
	fmt.sbprintf(
		&b,
		"Iterations: %d, achieved convergence tolerance: %.3g%s\n",
		r.iterations,
		r.convergence,
		"" if r.converged else " (not converged)",
	)
	return strings.to_string(b)
}

// ---------------------------------------------------------------------------
// internals

@(private = "file")
_Nls_Problem :: struct {
	y, weights:   []f64,
	model:        Nls_Model_Func,
	jacobian:     Nls_Jacobian_Func,
	user_data:    rawptr,
	lower, upper: []f64,
	p:            int,
	max_iter:     int,
	// during a fit: the full parameter vector and the fixed parameter
	theta:        []f64,
	fixed:        int,
	free:         []int,
}

@(private = "file")
_nls_problem_of :: proc(r: ^Nls_Result) -> _Nls_Problem {
	return _Nls_Problem {
		y = r.y,
		weights = r.weights,
		model = r.model,
		jacobian = r.jacobian,
		user_data = r.user_data,
		lower = r.lower,
		upper = r.upper,
		p = len(r.params),
		max_iter = 5000,
	}
}

@(private = "file")
_Nls_Fit :: struct {
	rss:        f64,
	offset:     f64,
	iterations: int,
	ok:         bool,
}

@(private = "file")
_nls_lo :: proc(pr: ^_Nls_Problem, j: int) -> f64 {return(
		pr.lower[j] if pr.lower != nil else math.inf_f64(-1) \
	)}
@(private = "file")
_nls_hi :: proc(pr: ^_Nls_Problem, j: int) -> f64 {return(
		pr.upper[j] if pr.upper != nil else math.inf_f64(1) \
	)}

// Σ w (y - f)² at theta (Inf when f is not finite); f is filled
@(private = "file")
_nls_rss :: proc(pr: ^_Nls_Problem, theta, f: []f64) -> f64 {
	pr.model(theta, f, pr.user_data)
	s: _Sum
	for v, i in f {
		wi := pr.weights[i] if pr.weights != nil else 1
		if wi == 0 {continue}
		d := pr.y[i] - v
		_sum_add(&s, wi * d * d)
	}
	r := _sum(s)
	return r if !math.is_nan(r) else math.inf_f64(1)
}

// √W J over the columns cols (nil = all), column-major n x len(cols), in
// the temp allocator
@(private = "file")
_nls_weighted_jacobian :: proc(pr: ^_Nls_Problem, theta: []f64, cols: []int) -> []f64 {
	n, p := len(pr.y), pr.p
	ta := context.temp_allocator
	full := make([]f64, n * p, ta) // row-major n x p
	if pr.jacobian != nil {
		pr.jacobian(theta, full, pr.user_data)
	} else {
		_nls_fd_jacobian(pr, theta, full)
	}
	k := len(cols) if cols != nil else p
	a := make([]f64, n * k, ta)
	for c in 0 ..< k {
		j := cols[c] if cols != nil else c
		for i in 0 ..< n {
			sw := math.sqrt(pr.weights[i]) if pr.weights != nil else 1
			a[c * n + i] = sw * full[i * p + j]
		}
	}
	return a
}

// central differences at steps h, h/2, h/4, h/8 combined by Richardson
// extrapolation (error terms h², h⁴, h⁶ removed). The first step h is
// 10⁻², 10⁻³ or 10⁻⁴ of |θ_j|; the one whose last extrapolation changed
// the column least is kept (too large a step misses narrow features, too
// small a step loses digits to rounding).
@(private = "file")
_nls_fd_jacobian :: proc(pr: ^_Nls_Problem, theta: []f64, jac: []f64) {
	n, p := len(pr.y), pr.p
	ta := context.temp_allocator
	LEVELS :: 4
	t := slice.clone(theta, ta)
	fp := make([]f64, n, ta)
	fm := make([]f64, n, ta)
	D := make([]f64, LEVELS * n, ta)
	col := make([]f64, n, ta)
	for j in 0 ..< p {
		best_err := math.inf_f64(1)
		for rel in ([3]f64{1e-2, 1e-3, 1e-4}) {
			h := rel * abs(theta[j]) if theta[j] != 0 else rel
			for lv in 0 ..< LEVELS {
				t[j] = theta[j] + h
				hp := t[j] - theta[j]
				pr.model(t, fp, pr.user_data)
				t[j] = theta[j] - h
				hm := theta[j] - t[j]
				pr.model(t, fm, pr.user_data)
				t[j] = theta[j]
				for i in 0 ..< n {D[lv * n + i] = (fp[i] - fm[i]) / (hp + hm)}
				h *= 0.5
			}
			// Richardson: v_k = (4^m v_{k+1} - v_k) / (4^m - 1); the error
			// estimate is the change made by the last step
			err, size := 0.0, 0.0
			for i in 0 ..< n {
				v: [LEVELS]f64
				for lv in 0 ..< LEVELS {v[lv] = D[lv * n + i]}
				fac := 4.0
				prev := 0.0
				for m in 1 ..< LEVELS {
					prev = v[0]
					for k in 0 ..< LEVELS - m {v[k] = (fac * v[k + 1] - v[k]) / (fac - 1)}
					fac *= 4
				}
				col[i] = v[0]
				err = max(err, abs(v[0] - prev))
				size = max(size, abs(v[0]))
			}
			if math.is_nan(err) {continue}
			e := err / max(size, 1e-300)
			if e < best_err {
				best_err = e
				for i in 0 ..< n {jac[i * p + j] = col[i]}
			}
		}
		if math.is_inf(best_err) {for i in 0 ..< n {jac[i * p + j] = math.nan_f64()}}
	}
}

// residual callback of optimize.least_squares over the free parameters
@(private = "file")
_nls_ls_residual :: proc(x: []f64, r: []f64, data: rawptr) {
	pr := (^_Nls_Problem)(data)
	t := slice.clone(pr.theta, context.temp_allocator)
	for j, c in pr.free {t[j] = x[c]}
	pr.model(t, r, pr.user_data)
	for v, i in r {
		sw := math.sqrt(pr.weights[i]) if pr.weights != nil else 1
		r[i] = sw * (v - pr.y[i])
		if math.is_nan(r[i]) {r[i] = math.inf_f64(1)}
	}
}

@(private = "file")
_nls_ls_jacobian :: proc(x: []f64, jac: []f64, data: rawptr) {
	pr := (^_Nls_Problem)(data)
	n, p, k := len(pr.y), pr.p, len(pr.free)
	t := slice.clone(pr.theta, context.temp_allocator)
	for j, c in pr.free {t[j] = x[c]}
	full := make([]f64, n * p, context.temp_allocator)
	pr.jacobian(t, full, pr.user_data)
	for i in 0 ..< n {
		sw := math.sqrt(pr.weights[i]) if pr.weights != nil else 1
		for j, c in pr.free {jac[i * k + c] = sw * full[i * p + j]}
	}
}

// Fits the free parameters (all but fixed; -1 = none) from theta, in place:
// Levenberg-Marquardt, then Gauss-Newton until the relative offset stops
// falling
@(private = "file")
_nls_fit :: proc(pr: ^_Nls_Problem, theta: []f64, fixed: int) -> (fit: _Nls_Fit) {
	n, p := len(pr.y), pr.p
	ta := context.temp_allocator
	free := make([dynamic]int, 0, p, ta)
	for j in 0 ..< p {if j != fixed {append(&free, j)}}
	k := len(free)
	pr.theta, pr.fixed, pr.free = theta, fixed, free[:]
	f := make([]f64, n, ta)
	if k == 0 {
		fit.rss = _nls_rss(pr, theta, f)
		fit.ok = !math.is_inf(fit.rss)
		return
	}

	// Levenberg-Marquardt
	{
		params := make([]opt.Calibration_Param, k, ta)
		for j, c in free {params[c] = {
				init  = theta[j],
				lower = _nls_lo(pr, j),
				upper = _nls_hi(pr, j),
			}}
		cfg := opt.Least_Squares_Config {
			max_iter           = pr.max_iter,
			// stop only when no step lowers the cost (or max_iter): the
			// Gauss-Newton polish below decides convergence
			ftol               = 1e-300,
			xtol               = 1e-300,
			gtol               = 1e-300,
			jacobian           = _nls_ls_jacobian if pr.jacobian != nil else nil,
			accumulate_scaling = true,
		}
		ls := opt.least_squares(params, _nls_ls_residual, n, pr, cfg, ta)
		ok := true
		for v in ls.x {ok &&= !math.is_nan(v) && !math.is_inf(v)}
		if ok {for j, c in free {theta[j] = ls.x[c]}}
		fit.iterations = ls.iterations
	}

	// Gauss-Newton polish on the QR of √W J. Far from the solution a step
	// must lower the residual sum of squares (halving it if not); close to
	// it the decrease is below the rounding of the sum, so full steps are
	// taken and judged by the relative offset, keeping the best point.
	rss := _nls_rss(pr, theta, f)
	if math.is_inf(rss) {return}
	r := make([]f64, n, ta)
	cand := make([]f64, p, ta)
	qraux := make([]f64, k, ta)
	best := slice.clone(theta, ta)
	best_rss := rss
	best_offset := math.inf_f64(1)
	rr := make([]f64, n, ta)
	step_v := make([]f64, k, ta)
	act := make([dynamic]int, 0, k, ta)
	for _ in 0 ..< 100 {
		fit.iterations += 1
		for i in 0 ..< n {
			sw := math.sqrt(pr.weights[i]) if pr.weights != nil else 1
			r[i] = sw * (pr.y[i] - f[i])
		}
		// active set: a parameter on a bound whose step leaves the box is held
		// there; the offset and the step are over the others
		full := _nls_weighted_jacobian(pr, theta, free[:])
		clear(&act)
		for c in 0 ..< k {append(&act, c)}
		offset := 0.0
		qr_ok := true
		for {
			for &v in step_v {v = 0}
			ka := len(act)
			if ka == 0 {offset = 0; break}
			a := make([]f64, n * ka, ta)
			for c, ci in act {copy(a[ci * n:(ci + 1) * n], full[c * n:(c + 1) * n])}
			copy(rr, r)
			rank, fok := la.qr_factor(a, n, ka, qraux[:ka], .Fail, 1e-28)
			if !fok || rank < ka {qr_ok = false; break}
			la.qr_qty(a, n, qraux[:ka], ka, rr)
			// relative offset (Bates and Watts): ‖Q₁ᵀr‖² / k against ‖Q₂ᵀr‖² / (n - k)
			s1, s2: _Sum
			for i in 0 ..< n {
				if i < ka {_sum_add(&s1, rr[i] * rr[i])} else {_sum_add(&s2, rr[i] * rr[i])}
			}
			offset = math.sqrt((_sum(s1) / f64(ka)) / (_sum(s2) / f64(max(n - ka, 1))))
			if _sum(s2) == 0 {offset = 0 if _sum(s1) == 0 else math.inf_f64(1)}
			la.qr_r_solve(a, n, ka, rr)
			removed := false
			for ci := ka - 1; ci >= 0; ci -= 1 {
				c := act[ci]
				j := free[c]
				d := rr[ci]
				step_v[c] = d
				if (theta[j] <= _nls_lo(pr, j) && d < 0) || (theta[j] >= _nls_hi(pr, j) && d > 0) {
					ordered_remove(&act, ci)
					removed = true
				}
			}
			if !removed {break}
		}
		if !qr_ok {break}
		if offset < best_offset {
			best_offset = offset
			copy(best, theta)
			best_rss = rss
		} else if best_offset < 1e-3 {
			break // no further progress: at the rounding floor
		}
		if offset == 0 {break}
		if offset < 1e-3 {
			for j, c in free {theta[j] = clamp(theta[j] + step_v[c], _nls_lo(pr, j), _nls_hi(pr, j))}
			rss = _nls_rss(pr, theta, f)
			if math.is_inf(rss) {break}
			continue
		}
		accepted := false
		step := 1.0
		for _ in 0 ..< 40 {
			copy(cand, theta)
			for j, c in free {cand[j] = clamp(theta[j] + step * step_v[c], _nls_lo(pr, j), _nls_hi(pr, j))}
			nr := _nls_rss(pr, cand, f)
			if nr < rss {
				copy(theta, cand)
				rss = nr
				accepted = true
				break
			}
			step *= 0.5
		}
		if !accepted {break}
	}
	copy(theta, best)
	rss = best_rss
	offset := best_offset
	fit.rss = rss
	fit.offset = offset
	fit.ok = true
	return
}

// One limit of the profile-t interval of parameter j (side -1 or +1)
@(private = "file")
_nls_profile_limit :: proc(pr: ^_Nls_Problem, r: ^Nls_Result, j, side: int, crit: f64) -> f64 {
	ta := context.temp_allocator
	se := r.std_errors[j]
	if !(se > 0) {return math.nan_f64()}
	s := r.sigma
	base := r.params[j]
	lo, hi := _nls_lo(pr, j), _nls_hi(pr, j)
	sd := f64(side)
	theta := slice.clone(r.params, ta)
	warm := slice.clone(r.params, ta)
	// τ at c, warm-started from the nearest fitted point
	tau :: proc(pr: ^_Nls_Problem, theta, warm: []f64, j: int, c, base, rss0, s: f64) -> f64 {
		copy(theta, warm)
		theta[j] = c
		fit := _nls_fit(pr, theta, j)
		if !fit.ok {return math.nan_f64()}
		d := max(fit.rss - rss0, 0)
		v := math.sqrt(d) / s
		return v if c >= base else -v
	}
	// bracket: from the Wald guess outwards
	inner_c, inner_t := base, 0.0
	dist := crit * se
	outer_c, outer_t := math.nan_f64(), math.nan_f64()
	for _ in 0 ..< 60 {
		c := base + sd * dist
		if c < lo || c > hi {
			c = lo if sd < 0 else hi
			if math.is_inf(c) {return math.nan_f64()}
		}
		t := tau(pr, theta, warm, j, c, base, r.rss, s)
		if math.is_nan(t) {return math.nan_f64()}
		if abs(t) >= crit {
			outer_c, outer_t = c, t
			break
		}
		inner_c, inner_t = c, t
		copy(warm, theta)
		if c == lo || c == hi || dist > 1000 * se {return math.nan_f64()}
		dist *= 2
	}
	if math.is_nan(outer_c) {return math.nan_f64()}
	// Illinois on τ(c) - side crit
	target := sd * crit
	fa, fb := inner_t - target, outer_t - target
	a, b := inner_c, outer_c
	side_kept := 0
	for _ in 0 ..< 100 {
		c := b - fb * (b - a) / (fb - fa)
		if !(c > min(a, b) && c < max(a, b)) {c = 0.5 * (a + b)}
		t := tau(pr, theta, warm, j, c, base, r.rss, s)
		if math.is_nan(t) {return math.nan_f64()}
		fc := t - target
		if fc == 0 {return c}
		if (fc > 0) == (fb > 0) {
			b, fb = c, fc
			if side_kept == -1 {fa *= 0.5}
			side_kept = -1
		} else {
			a, fa = c, fc
			copy(warm, theta)
			if side_kept == 1 {fb *= 0.5}
			side_kept = 1
		}
		if abs(b - a) <= 1e-13 * max(abs(a), abs(b)) || abs(fc) <= 1e-12 * crit {break}
	}
	return b if abs(fb) < abs(fa) else a
}
