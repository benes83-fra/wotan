package bayes

import w "../core"
import opt "../optimize"
import st "../stats"
import "core:math"
import "core:slice"

// Posterior summaries: of draws (from a sampler, or a distribution's
// _sample procedure) and of distributions in closed form.
//
// Two kinds of credible interval hold a probability prob of the posterior:
//
// - equal-tailed: the (1 - prob)/2 and (1 + prob)/2 quantiles, (1 - prob)/2
//   in each tail. For a distribution: stats.ppf(d, (1 - prob)/2) and
//   stats.isf(d, (1 - prob)/2).
// - highest density (HDI, or HPD): the shortest interval, where every value
//   inside is more probable than every value outside. It differs from the
//   equal-tailed one for skewed posteriors, and it includes the boundary
//   when the density is highest there (Beta(0.5, 1) at 0).

// A summary of draws from one parameter's posterior
Draws_Summary :: struct {
	n:                    int,
	mean, sd:             f64, // sd with divisor n - 1
	median:               f64,
	lower, upper:         f64, // equal-tailed interval: quantiles (R's type 7, as numpy)
	hdi_lower, hdi_upper: f64, // highest-density interval of the draws
	prob:                 f64,
}

// The summary of draws; ok = false for fewer than 2 draws, a NaN, or prob
// outside (0, 1) or too large for the number of draws.
summarize_draws :: proc(draws: []f64, prob := 0.95) -> (s: Draws_Summary, ok: bool) {
	n := len(draws)
	if n < 2 || !(prob > 0 && prob < 1) {return {}, false}
	w.TEMP_GUARD()
	sorted := slice.clone(draws, context.temp_allocator)
	for v in sorted {if math.is_nan(v) {return {}, false}}
	slice.sort(sorted)
	s.n, s.prob = n, prob
	for v in sorted {s.mean += v}
	s.mean /= f64(n)
	ss := 0.0
	for v in sorted {ss += (v - s.mean) * (v - s.mean)}
	s.sd = math.sqrt(ss / f64(n - 1))
	s.median = st.quantile_sorted(sorted, 0.5)
	s.lower = st.quantile_sorted(sorted, 0.5 * (1 - prob))
	s.upper = st.quantile_sorted(sorted, 0.5 * (1 + prob))
	s.hdi_lower, s.hdi_upper = _hdi_sorted(sorted, prob) or_return
	return s, true
}

// The highest-density interval of draws, as ArviZ's hdi: of the intervals
// between sorted draws x[i] and x[i + floor(prob n)], the narrowest (the
// first of equal ones). ok = false for no draws, a NaN, prob outside
// (0, 1), or floor(prob n) = n.
hdi_draws :: proc(draws: []f64, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	if len(draws) == 0 || !(prob > 0 && prob < 1) {return 0, 0, false}
	w.TEMP_GUARD()
	sorted := slice.clone(draws, context.temp_allocator)
	for v in sorted {if math.is_nan(v) {return 0, 0, false}}
	slice.sort(sorted)
	return _hdi_sorted(sorted, prob)
}

@(private = "file")
_hdi_sorted :: proc(x: []f64, prob: f64) -> (lower, upper: f64, ok: bool) {
	n := len(x)
	inc := int(math.floor(prob * f64(n)))
	m := n - inc
	if m <= 0 {return 0, 0, false}
	best := 0
	for i in 1 ..< m {
		if x[i + inc] - x[i] < x[best + inc] - x[best] {best = i}
	}
	return x[best], x[best + inc], true
}

// ---------------------------------------------------------------------------
// Highest-density intervals of distributions

// The highest-density interval [lower, upper] holding probability prob of a
// unimodal distribution: lower = ppf(p) and upper = isf(1 - prob - p) with
// equal densities at both ends, found as the root in p of the difference
// of the log densities; an end stays at the support's boundary when the
// density is highest there. Symmetric distributions (Normal, Student_T,
// Scaled_T) give the equal-tailed interval. ok = false for invalid
// parameters, prob outside (0, 1), or a U-shaped beta (both shapes < 1),
// whose highest-density region is not an interval. A flat density (Beta(1,
// 1)) gives the interval that starts at the lower boundary.
hdi :: proc {
	hdi_beta,
	hdi_gamma,
	hdi_inverse_gamma,
	hdi_chi_squared,
	hdi_log_normal,
	hdi_normal,
	hdi_student_t,
	hdi_scaled_t,
}

hdi_beta :: proc(d: st.Beta, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	if d.a < 1 && d.b < 1 {return 0, 0, false}
	return _hdi_unimodal(d, prob, st.beta_logpdf, st.beta_ppf, st.beta_isf)
}

hdi_gamma :: proc(d: st.Gamma, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_unimodal(d, prob, st.gamma_logpdf, st.gamma_ppf, st.gamma_isf)
}

hdi_inverse_gamma :: proc(d: st.Inverse_Gamma, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_unimodal(
		d,
		prob,
		st.inverse_gamma_logpdf,
		st.inverse_gamma_ppf,
		st.inverse_gamma_isf,
	)
}

hdi_chi_squared :: proc(d: st.Chi_Squared, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_unimodal(d, prob, st.chi_squared_logpdf, st.chi_squared_ppf, st.chi_squared_isf)
}

hdi_log_normal :: proc(d: st.Log_Normal, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_unimodal(d, prob, st.log_normal_logpdf, st.log_normal_ppf, st.log_normal_isf)
}

hdi_normal :: proc(d: st.Normal, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_symmetric(d, prob, st.normal_ppf, st.normal_isf)
}

hdi_student_t :: proc(d: st.Student_T, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_symmetric(d, prob, st.student_t_ppf, st.student_t_isf)
}

hdi_scaled_t :: proc(d: st.Scaled_T, prob := 0.95) -> (lower, upper: f64, ok: bool) {
	return _hdi_symmetric(d, prob, st.scaled_t_ppf, st.scaled_t_isf)
}

@(private = "file")
_hdi_symmetric :: proc(
	d: $D,
	prob: f64,
	ppf, isf: proc(d: D, p: f64) -> f64,
) -> (
	lower, upper: f64,
	ok: bool,
) {
	if !(prob > 0 && prob < 1) {return 0, 0, false}
	t := 0.5 * (1 - prob)
	lower, upper = ppf(d, t), isf(d, t)
	if math.is_nan(lower) || math.is_nan(upper) {return 0, 0, false}
	return lower, upper, true
}

@(private = "file")
_Hdi :: struct($D: typeid) {
	d:      D,
	prob:   f64,
	logpdf: proc(d: D, x: f64) -> f64,
	ppf:    proc(d: D, p: f64) -> f64,
	isf:    proc(d: D, q: f64) -> f64,
}

// the interval for a lower tail p, and log f(lower) - log f(upper): positive
// when the interval widens as p grows (the density is higher at its lower end)
@(private = "file")
_hdi_at :: proc(h: ^_Hdi($D), p: f64) -> (lower, upper, g: f64) {
	lower = h.ppf(h.d, p)
	upper = h.isf(h.d, max(0, (1 - h.prob) - p))
	return lower, upper, _hdi_logpdf(h, lower) - _hdi_logpdf(h, upper)
}

// the log density, -Inf at an infinite end of the support
@(private = "file")
_hdi_logpdf :: proc(h: ^_Hdi($D), x: f64) -> f64 {
	return math.inf_f64(-1) if math.is_inf(x) else h.logpdf(h.d, x)
}

@(private = "file")
_hdi_unimodal :: proc(
	d: $D,
	prob: f64,
	logpdf: proc(d: D, x: f64) -> f64,
	ppf, isf: proc(d: D, p: f64) -> f64,
) -> (
	lower, upper: f64,
	ok: bool,
) {
	if !(prob > 0 && prob < 1) {return 0, 0, false}
	h := _Hdi(D){d, prob, logpdf, ppf, isf}
	pmax := 1 - prob
	l0, u0, g0 := _hdi_at(&h, 0)
	if math.is_nan(l0) || math.is_nan(u0) || math.is_nan(g0) {return 0, 0, false}
	if g0 >= 0 {return l0, u0, true}
	l1, u1, g1 := _hdi_at(&h, pmax)
	if math.is_nan(g1) {return 0, 0, false}
	if g1 <= 0 {return l1, u1, true}
	f :: proc(p: f64, data: rawptr) -> f64 {
		_, _, g := _hdi_at((^_Hdi(D))(data), p)
		return g
	}
	p := opt.find_root_from(f, 0, pmax, g0, g1, &h) or_return
	lower, upper, _ = _hdi_at(&h, p)
	return lower, upper, true
}
