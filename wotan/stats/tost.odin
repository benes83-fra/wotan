package stats

import opt "../optimize"
import "core:math"

// Equivalence tests by two one-sided tests (TOST): is the effect inside the
// equivalence region (low, upp)? The null hypothesis is that it lies
// outside: effect <= low or effect >= upp. Both one-sided nulls must be
// rejected, so the p-value is the larger of the two one-sided p-values.
// Equivalence at level α holds exactly when the 1 - 2α confidence interval
// lies inside (low, upp), which is why the interval defaults to 90%.
//
// The bounds are in the units of the effect (a difference of means, a
// proportion, a difference of proportions). For bounds in standard
// deviations, multiply them by the standard deviation first. The tests
// follow statsmodels' ttost_ind, ttost_paired, ztost, binom_tost and
// tost_proportions_2indep. ok is false for low >= upp, a non-finite bound,
// or input the matching ordinary test rejects.

Tost_Result :: struct {
	p_value:         f64, // max(p_lower, p_upper): equivalence at level α when below α
	p_lower:         f64, // test of effect <= low against effect > low
	p_upper:         f64, // test of effect >= upp against effect < upp
	statistic_lower: f64, // t or z of the lower test (NaN for the exact binomial test)
	statistic_upper: f64, // t or z of the upper test
	df:              f64, // degrees of freedom of the t reference; 0 for z and binomial tests
	estimate:        f64, // the mean, difference or proportion
	std_error:       f64, // NaN for the exact binomial test
	ci_low:          f64, // confidence interval at the requested level (1 - 2α):
	ci_high:         f64, // equivalence when it lies inside (low, upp)
}

// TOST for the mean of one sample, with t-tests. Needs 2 values.
tost_one_sample :: proc(
	x: []f64,
	low, upp: f64,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	if len(x) < 2 || !_all_finite(x) || !_tost_bounds_ok(low, upp, confidence) {return}
	n := f64(len(x))
	m, v := _mean_var(x)
	se := math.sqrt(v / n)
	return _tost_mean(m, _shifted_mean(x, low), _shifted_mean(x, upp), se, n - 1, confidence), true
}

// TOST for the mean of the differences x[i] - y[i] (statsmodels'
// ttost_paired).
tost_paired :: proc(
	x, y: []f64,
	low, upp: f64,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	if len(x) != len(y) || len(x) < 2 {return}
	d := make([]f64, len(x))
	defer delete(d)
	for i in 0 ..< len(x) {d[i] = x[i] - y[i]}
	return tost_one_sample(d, low, upp, confidence)
}

// TOST for mean(x) - mean(y) with t-tests: Welch's by default, as
// t_test_two_sample; equal_var uses the pooled variance (statsmodels'
// ttost_ind with usevar = "unequal" or "pooled"). Needs 2 values in each
// sample.
tost_two_sample :: proc(
	x, y: []f64,
	low, upp: f64,
	equal_var := false,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	lo := t_test_two_sample(x, y, low, equal_var, .Greater, 0.5) or_return
	if !_tost_bounds_ok(low, upp, confidence) {return}
	diff := lo.estimate
	return _tost_mean(diff, diff - low, diff - upp, lo.std_error, lo.df, confidence), true
}

// TOST for the mean of one sample with z-tests (statsmodels' ztost with
// ddof = 1). Suited to large samples.
tost_z_one_sample :: proc(
	x: []f64,
	low, upp: f64,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	if len(x) < 2 || !_all_finite(x) || !_tost_bounds_ok(low, upp, confidence) {return}
	n := f64(len(x))
	m, v := _mean_var(x)
	return _tost_mean(
			m,
			_shifted_mean(x, low),
			_shifted_mean(x, upp),
			math.sqrt(v / n),
			0,
			confidence,
		),
		true
}

// TOST for mean(x) - mean(y) with z-tests and the pooled variance
// (statsmodels' ztost with x2 and usevar = "pooled").
tost_z_two_sample :: proc(
	x, y: []f64,
	low, upp: f64,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	lo := z_test_two_sample(x, y, low, .Greater, 0.5) or_return
	if !_tost_bounds_ok(low, upp, confidence) {return}
	diff := lo.estimate
	return _tost_mean(diff, diff - low, diff - upp, lo.std_error, 0, confidence), true
}

// TOST for a proportion from k successes in n trials, with exact binomial
// tests (statsmodels' binom_tost) and the Clopper-Pearson interval. Needs
// 0 <= low < upp <= 1.
tost_proportion :: proc(
	k, n: int,
	low, upp: f64,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	if !_tost_bounds_ok(low, upp, confidence) || low < 0 || upp > 1 {return}
	lo := binomial_test(k, n, low, .Greater, confidence) or_return
	hi := binomial_test(k, n, upp, .Less, confidence) or_return
	ci := binomial_test(k, n, 0.5, .Two_Sided, confidence) or_return
	res.p_lower, res.p_upper = lo.p_value, hi.p_value
	res.p_value = max(res.p_lower, res.p_upper)
	res.statistic_lower, res.statistic_upper = math.nan_f64(), math.nan_f64()
	res.std_error = math.nan_f64()
	res.estimate = ci.estimate
	res.ci_low, res.ci_high = ci.ci_low, ci.ci_high
	return res, true
}

// How tost_proportions_two_sample tests a difference of proportions.
Proportion_Diff_Method :: enum {
	Score, // Miettinen-Nurminen score test, the variance at the constrained maximum likelihood
	Wald, // the variance at the observed proportions
	Agresti_Caffo, // Wald with one success and one failure added to each group
}

// TOST for the difference of two proportions k1 / n1 - k2 / n2 with z-tests
// (statsmodels' tost_proportions_2indep with compare = "diff"; its default
// method is Agresti_Caffo). The interval is the one the method's test
// inverts (statsmodels' confint_proportions_2indep). Needs -1 <= low < upp
// <= 1.
tost_proportions_two_sample :: proc(
	k1, n1, k2, n2: int,
	low, upp: f64,
	method := Proportion_Diff_Method.Score,
	confidence := 0.90,
) -> (
	res: Tost_Result,
	ok: bool,
) {
	if n1 < 1 || n2 < 1 || k1 < 0 || k2 < 0 || k1 > n1 || k2 > n2 {return}
	if !_tost_bounds_ok(low, upp, confidence) || low < -1 || upp > 1 {return}
	pd := _Prop_Diff{f64(k1), f64(n1), f64(k2), f64(n2), method}
	res.estimate = pd.k1 / pd.n1 - pd.k2 / pd.n2
	res.statistic_lower = _prop_diff_z(&pd, low)
	res.statistic_upper = _prop_diff_z(&pd, upp)
	res.p_lower = normal_sf(STANDARD_NORMAL, res.statistic_lower)
	res.p_upper = normal_cdf(STANDARD_NORMAL, res.statistic_upper)
	res.p_value = max(res.p_lower, res.p_upper)
	z := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	switch method {
	case .Wald, .Agresti_Caffo:
		a := 1.0 if method == .Agresti_Caffo else 0
		p1, p2 := (pd.k1 + a) / (pd.n1 + 2 * a), (pd.k2 + a) / (pd.n2 + 2 * a)
		res.std_error = math.sqrt(
			p1 * (1 - p1) / (pd.n1 + 2 * a) + p2 * (1 - p2) / (pd.n2 + 2 * a),
		)
		res.ci_low, res.ci_high = p1 - p2 - z * res.std_error, p1 - p2 + z * res.std_error
	case .Score:
		p1, p2 := pd.k1 / pd.n1, pd.k2 / pd.n2
		res.std_error = math.sqrt(p1 * (1 - p1) / pd.n1 + p2 * (1 - p2) / pd.n2)
		// the differences δ whose score statistic is ±z; it decreases in δ
		res.ci_low = _prop_diff_bound(&pd, z, res.estimate, -1)
		res.ci_high = _prop_diff_bound(&pd, -z, res.estimate, 1)
	}
	return res, true
}

@(private)
_tost_bounds_ok :: proc(low, upp, confidence: f64) -> bool {
	return _es_finite(low) && _es_finite(upp) && low < upp && _valid_confidence(confidence)
}

// the two one-sided tests of a mean (difference) estimate with the given
// excesses over the bounds; df = 0 for the normal reference
@(private)
_tost_mean :: proc(est, excess_low, excess_upp, se, df, confidence: f64) -> (r: Tost_Result) {
	r.estimate = est
	r.std_error = se
	r.df = df
	r.statistic_lower = excess_low / se
	r.statistic_upper = excess_upp / se
	if df == 0 {
		r.p_lower = _p_normal(r.statistic_lower, .Greater)
		r.p_upper = _p_normal(r.statistic_upper, .Less)
		r.ci_low, r.ci_high = _ci(est, se, confidence, .Two_Sided, _upper_q_normal, nil)
	} else {
		r.p_lower = _p_t(r.statistic_lower, df, .Greater)
		r.p_upper = _p_t(r.statistic_upper, df, .Less)
		d := df
		r.ci_low, r.ci_high = _ci(est, se, confidence, .Two_Sided, _upper_q_t, &d)
	}
	r.p_value = max(r.p_lower, r.p_upper)
	return
}

@(private)
_Prop_Diff :: struct {
	k1, n1, k2, n2: f64,
	method:         Proportion_Diff_Method,
}

// z statistic of the hypothesis p1 - p2 = delta
@(private)
_prop_diff_z :: proc(pd: ^_Prop_Diff, delta: f64) -> f64 {
	switch pd.method {
	case .Wald, .Agresti_Caffo:
		a := 1.0 if pd.method == .Agresti_Caffo else 0
		n1, n2 := pd.n1 + 2 * a, pd.n2 + 2 * a
		p1, p2 := (pd.k1 + a) / n1, (pd.k2 + a) / n2
		return (p1 - p2 - delta) / math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
	case .Score:
		n := pd.n1 + pd.n2
		k := pd.k1 + pd.k2
		q1, q0: f64 // the proportions at the maximum likelihood under p1 - p2 = delta
		if delta == 0 {
			q1 = k / n
			q0 = q1
		} else {
			// Farrington and Manning's closed form (the root of a cubic)
			t3 := n
			t2 := (pd.n1 + 2 * pd.n2) * delta - n - k
			t1 := (pd.n2 * delta - n - 2 * pd.k2) * delta + k
			t0 := pd.k2 * delta * (1 - delta)
			b := t2 / (3 * t3)
			q := b * b * b - t1 * t2 / (6 * t3 * t3) + t0 / (2 * t3)
			p := math.sqrt(max(0, b * b - t1 / (3 * t3)))
			if q < 0 {p = -p}
			c := clamp(q / (p * p * p), -1, 1) if p != 0 else 0
			q0 = 2 * p * math.cos((math.PI + math.acos(c)) / 3) - b
			q1 = q0 + delta
		}
		v := (q1 * (1 - q1) / pd.n1 + q0 * (1 - q0) / pd.n2) * n / (n - 1)
		return (pd.k1 / pd.n1 - pd.k2 / pd.n2 - delta) / math.sqrt(v)
	}
	return math.nan_f64()
}

// the δ between the estimate and the end (-1 or 1) where the decreasing
// score statistic equals target; the end when it never does
@(private)
_prop_diff_bound :: proc(pd: ^_Prop_Diff, target, est, end: f64) -> f64 {
	Data :: struct {
		pd:     ^_Prop_Diff,
		target: f64,
	}
	gap :: proc(delta: f64, data: rawptr) -> f64 {
		d := (^Data)(data)
		return d.target - _prop_diff_z(d.pd, delta)
	}
	data := Data{pd, target}
	e := end * (1 - 1e-15)
	if (end < 0 && !(e < est)) || (end > 0 && !(e > est)) {return end}
	g := gap(e, &data)
	// no sign change between the estimate and the end
	if (end < 0 && !(g < 0)) || (end > 0 && !(g > 0)) {return end}
	lo, hi := est, e
	if end < 0 {lo, hi = e, est}
	r, _ := opt.find_root(gap, lo, hi, &data)
	return r
}
