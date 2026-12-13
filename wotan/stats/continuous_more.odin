package stats

import "core:math"

// Two more continuous distributions, the marginal posteriors of the normal
// model in wotan/bayes: Inverse_Gamma (of a variance) and Scaled_T (of a
// mean, and of a new observation). Same procedures as the other continuous
// distributions (<name>_pdf, _logpdf, _cdf, _sf, _ppf, _isf, _mean,
// _variance, _random, _sample, and the groups in stats.odin).

// ---------------------------------------------------------------------------
// Inverse gamma

// The inverse gamma distribution with `shape` a > 0 and `scale` b > 0: 1/X
// for X ~ Gamma{shape = a, scale = 1/b}, density b^a x^(-a-1) e^(-b/x) / Γ(a)
// (scipy's invgamma(a, scale = b)). The mean exists for a > 1, the variance
// for a > 2; otherwise they give +Inf, as in scipy.
Inverse_Gamma :: struct {
	shape, scale: f64,
}

@(private)
_invgamma_ok :: #force_inline proc(d: Inverse_Gamma) -> bool {
	return d.shape > 0 && d.scale > 0 && !math.is_inf(d.shape) && !math.is_inf(d.scale)
}

inverse_gamma_pdf :: proc(d: Inverse_Gamma, x: f64) -> f64 {
	if !_invgamma_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 || math.is_inf(x) {return 0}
	return math.exp(inverse_gamma_logpdf(d, x))
}

// the gamma density of 1/x times the Jacobian 1/x², which keeps the
// gamma's accurate form for large shapes
inverse_gamma_logpdf :: proc(d: Inverse_Gamma, x: f64) -> f64 {
	if !_invgamma_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 || math.is_inf(x) {return math.inf_f64(-1)}
	return gamma_logpdf(Gamma{d.shape, 1 / d.scale}, 1 / x) - 2 * math.ln(x)
}

// P(X <= x) = Q(a, b/x), the upper regularized gamma function
inverse_gamma_cdf :: proc(d: Inverse_Gamma, x: f64) -> f64 {
	if !_invgamma_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 0}
	if math.is_inf(x) {return 1}
	return gamma_q(d.shape, d.scale / x)
}

inverse_gamma_sf :: proc(d: Inverse_Gamma, x: f64) -> f64 {
	if !_invgamma_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 1}
	if math.is_inf(x) {return 0}
	return gamma_p(d.shape, d.scale / x)
}

inverse_gamma_ppf :: proc(d: Inverse_Gamma, p: f64) -> f64 {
	if !_invgamma_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.scale / gamma_q_inv(d.shape, p)
}

inverse_gamma_isf :: proc(d: Inverse_Gamma, q: f64) -> f64 {
	if !_invgamma_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.scale / gamma_p_inv(d.shape, q)
}

inverse_gamma_mean :: proc(d: Inverse_Gamma) -> f64 {
	if !_invgamma_ok(d) {return math.nan_f64()}
	return d.scale / (d.shape - 1) if d.shape > 1 else math.inf_f64(1)
}

inverse_gamma_variance :: proc(d: Inverse_Gamma) -> f64 {
	if !_invgamma_ok(d) {return math.nan_f64()}
	if d.shape <= 2 {return math.inf_f64(1)}
	a1 := d.shape - 1
	return d.scale * d.scale / (a1 * a1 * (d.shape - 2))
}

inverse_gamma_random :: proc(d: Inverse_Gamma) -> f64 {
	if !_invgamma_ok(d) {return math.nan_f64()}
	return d.scale / _std_gamma(d.shape)
}

inverse_gamma_sample :: proc(d: Inverse_Gamma, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, inverse_gamma_random, allocator)
}

// ---------------------------------------------------------------------------
// Scaled t

// The t distribution with `df` > 0 degrees of freedom shifted by `loc` and
// stretched by `scale` > 0: loc + scale T for T ~ Student_T{df} (scipy's
// t(df, loc, scale), R's metRology dt.scaled). df = +Inf is the normal
// distribution. Mean loc for df > 1, variance scale² df / (df - 2) for
// df > 2; otherwise +Inf (NaN for the variance when df <= 1), as for
// Student_T.
Scaled_T :: struct {
	df, loc, scale: f64,
}

@(private)
_scaled_t_ok :: #force_inline proc(d: Scaled_T) -> bool {
	return d.df > 0 && _ls_ok(d.loc, d.scale)
}

scaled_t_pdf :: proc(d: Scaled_T, x: f64) -> f64 {
	return math.exp(scaled_t_logpdf(d, x))
}

scaled_t_logpdf :: proc(d: Scaled_T, x: f64) -> f64 {
	if !_scaled_t_ok(d) || math.is_nan(x) {return math.nan_f64()}
	return student_t_logpdf(Student_T{d.df}, (x - d.loc) / d.scale) - math.ln(d.scale)
}

scaled_t_cdf :: proc(d: Scaled_T, x: f64) -> f64 {
	if !_scaled_t_ok(d) || math.is_nan(x) {return math.nan_f64()}
	return student_t_cdf(Student_T{d.df}, (x - d.loc) / d.scale)
}

scaled_t_sf :: proc(d: Scaled_T, x: f64) -> f64 {
	if !_scaled_t_ok(d) || math.is_nan(x) {return math.nan_f64()}
	return student_t_sf(Student_T{d.df}, (x - d.loc) / d.scale)
}

scaled_t_ppf :: proc(d: Scaled_T, p: f64) -> f64 {
	if !_scaled_t_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.loc + d.scale * student_t_ppf(Student_T{d.df}, p)
}

scaled_t_isf :: proc(d: Scaled_T, q: f64) -> f64 {
	if !_scaled_t_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.loc + d.scale * student_t_isf(Student_T{d.df}, q)
}

scaled_t_mean :: proc(d: Scaled_T) -> f64 {
	if !_scaled_t_ok(d) {return math.nan_f64()}
	return d.loc if d.df > 1 else math.inf_f64(1)
}

scaled_t_variance :: proc(d: Scaled_T) -> f64 {
	if !_scaled_t_ok(d) {return math.nan_f64()}
	return d.scale * d.scale * student_t_variance(Student_T{d.df})
}

scaled_t_random :: proc(d: Scaled_T) -> f64 {
	if !_scaled_t_ok(d) {return math.nan_f64()}
	return d.loc + d.scale * student_t_random(Student_T{d.df})
}

scaled_t_sample :: proc(d: Scaled_T, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, scaled_t_random, allocator)
}
