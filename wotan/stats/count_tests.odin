package stats

import "core:math"

// Tests for counts: the exact Poisson test of a rate and of the ratio of two
// rates (R's poisson.test), and the Cochran-Armitage test for a trend in
// proportions (R's prop.trend.test).

// How a two-sided p-value is formed from a discrete distribution.
Two_Sided_Method :: enum {
	Minlike, // add the outcomes no more likely than the observed one (R's default)
	Central, // twice the smaller tail, at most 1
}

// Result of poisson_test and poisson_test_two_sample.
Poisson_Test_Result :: struct {
	estimate: f64, // the rate x / t, or the rate ratio (x1 / t1) / (x2 / t2)
	p_value:  f64,
	ci_low:   f64, // exact interval of the rate or the rate ratio, one-sided
	ci_high:  f64, // for a one-sided alternative
	expected: f64, // the expected count (of the first sample) under the null
}

// Exact test that x events in time (or exposure) t come from a Poisson
// process with the given rate: x ~ Poisson(rate · t). The interval of the
// rate comes from gamma quantiles (Garwood). ok is false for x < 0, t or
// rate not positive and finite, or a confidence level outside (0, 1).
poisson_test :: proc(
	x: int,
	t := 1.0,
	rate := 1.0,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
	two_sided_method := Two_Sided_Method.Minlike,
) -> (
	res: Poisson_Test_Result,
	ok: bool,
) {
	if x < 0 ||
	   !(t > 0) ||
	   math.is_inf(t) ||
	   !(rate > 0) ||
	   math.is_inf(rate) ||
	   !_valid_confidence(confidence) {
		return
	}
	m := rate * t
	d := Poisson{m}
	xf := f64(x)
	switch alternative {
	case .Less:
		res.p_value = poisson_cdf(d, xf)
	case .Greater:
		res.p_value = poisson_sf(d, xf - 1)
	case .Two_Sided:
		switch two_sided_method {
		case .Central:
			res.p_value = min(1, 2 * min(poisson_cdf(d, xf), poisson_sf(d, xf - 1)))
		case .Minlike:
			res.p_value = _poisson_minlike(d, xf)
		}
	}
	res.estimate = xf / t
	res.expected = m
	lower := proc(x: f64, alpha: f64) -> f64 {
		return 0 if x == 0 else gamma_ppf(Gamma{x, 1}, alpha)
	}
	upper := proc(x: f64, alpha: f64) -> f64 {return gamma_isf(Gamma{x + 1, 1}, alpha)}
	alpha := 1 - confidence
	switch alternative {
	case .Less:
		res.ci_low, res.ci_high = 0, upper(xf, alpha) / t
	case .Greater:
		res.ci_low, res.ci_high = lower(xf, alpha) / t, math.inf_f64(1)
	case .Two_Sided:
		res.ci_low, res.ci_high = lower(xf, alpha / 2) / t, upper(xf, alpha / 2) / t
	}
	return res, true
}

// Exact test of the ratio of two Poisson rates, x1 events in t1 against x2
// in t2: given x1 + x2, x1 is binomial with p = ratio·t1/(ratio·t1 + t2)
// (R's poisson.test with two counts). The interval of the rate ratio maps
// the Clopper-Pearson interval of p, computed as odds from F quantiles so
// that p near 1 loses nothing. Greater means a ratio above `ratio`.
// expected is (x1 + x2) p; R reports (x1 + x2) ratio·t1/(t1 + ratio·t2)
// there, which differs unless ratio = 1. ok is false for negative counts,
// no events at all, t1 or t2 or ratio not positive and finite, or a
// confidence level outside (0, 1).
poisson_test_two_sample :: proc(
	x1: int,
	t1: f64,
	x2: int,
	t2: f64,
	ratio := 1.0,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
	two_sided_method := Two_Sided_Method.Minlike,
) -> (
	res: Poisson_Test_Result,
	ok: bool,
) {
	if x1 < 0 || x2 < 0 || x1 + x2 == 0 {return}
	for v in ([3]f64{t1, t2, ratio}) {if !(v > 0) || math.is_inf(v) {return}}
	if !_valid_confidence(confidence) {return}
	n := x1 + x2
	p := ratio * t1 / (ratio * t1 + t2)
	if two_sided_method == .Central && alternative == .Two_Sided {
		d := Binomial{n, p}
		res.p_value = min(1, 2 * min(binomial_cdf(d, f64(x1)), binomial_sf(d, f64(x1) - 1)))
	} else {
		b := binomial_test(x1, n, p, alternative, confidence) or_return
		res.p_value = b.p_value
	}
	res.estimate = (f64(x1) / t1) / (f64(x2) / t2)
	res.expected = f64(n) * p
	// Clopper-Pearson bounds as odds: a Beta(a, b) quantile q has
	// q / (1 - q) = (a / b) F with F the quantile of F(2a, 2b)
	xf, nf := f64(x1), f64(n)
	odds_low :: proc(x, n, alpha: f64) -> f64 {
		if x == 0 {return 0}
		return x / (n - x + 1) * fisher_f_ppf(Fisher_F{2 * x, 2 * (n - x + 1)}, alpha)
	}
	odds_high :: proc(x, n, alpha: f64) -> f64 {
		if x == n {return math.inf_f64(1)}
		return (x + 1) / (n - x) * fisher_f_isf(Fisher_F{2 * (x + 1), 2 * (n - x)}, alpha)
	}
	alpha := 1 - confidence
	lo, hi: f64
	switch alternative {
	case .Less:
		lo, hi = 0, odds_high(xf, nf, alpha)
	case .Greater:
		lo, hi = odds_low(xf, nf, alpha), math.inf_f64(1)
	case .Two_Sided:
		lo, hi = odds_low(xf, nf, alpha / 2), odds_high(xf, nf, alpha / 2)
	}
	res.ci_low, res.ci_high = lo * t2 / t1, hi * t2 / t1
	return res, true
}

// R's minlike two-sided p-value of x under Poisson(m): the outcomes on the
// other side of the mean with probability at most dpois(x) (1 + 1e-7). The
// pmf rises up to the mode and falls after it, so the boundary is found by
// bisection; the comparison is on the log scale, where tails cannot
// underflow.
@(private)
_poisson_minlike :: proc(d: Poisson, x: f64) -> f64 {
	m := d.lambda
	if x == m {return 1}
	thresh := poisson_logpmf(d, x) + math.ln(1 + 1e-7)
	if x < m {
		// smallest j >= ceil(m) with logpmf(j) <= thresh
		lo := math.ceil(m)
		if poisson_logpmf(d, lo) <=
		   thresh {return min(1, poisson_cdf(d, x) + poisson_sf(d, lo - 1))}
		hi := lo + 1
		for poisson_logpmf(d, hi) > thresh {hi = lo + 2 * (hi - lo)}
		for hi - lo > 1 {
			mid := lo + math.floor((hi - lo) / 2)
			if poisson_logpmf(d, mid) > thresh {lo = mid} else {hi = mid}
		}
		return min(1, poisson_cdf(d, x) + poisson_sf(d, hi - 1))
	}
	// largest j <= floor(m) with logpmf(j) <= thresh, or none
	top := math.floor(m)
	if poisson_logpmf(d, 0) > thresh {return min(1, poisson_sf(d, x - 1))}
	lo, hi := 0.0, top + 1 // logpmf(lo) <= thresh, hi is past the last candidate
	for hi - lo > 1 {
		mid := lo + math.floor((hi - lo) / 2)
		if poisson_logpmf(d, mid) <= thresh {lo = mid} else {hi = mid}
	}
	return min(1, poisson_cdf(d, lo) + poisson_sf(d, x - 1))
}

// Cochran-Armitage test for a trend in proportions: x[i] events out of n[i]
// in groups with scores (default 1, 2, ..., k). The statistic is
// z = Σ x_i (s_i - s̄) / √(p (1 - p) Σ n_i (s_i - s̄)²) with p the pooled
// proportion and s̄ the n-weighted mean score; z² is the chi-squared
// statistic of R's prop.trend.test, and z itself the statistic of
// DescTools' CochranArmitageTest. Greater means the proportion rises with
// the score. df is 0 (a z statistic). The statistic is NaN when every
// count is 0 or every count is n, or when the scores do not vary. ok is
// false for fewer than 2 groups, slices of different lengths, x < 0,
// x > n, n < 1, or a non-finite score.
cochran_armitage_test :: proc(
	x, n: []int,
	scores: []f64 = nil,
	alternative := Alternative.Two_Sided,
) -> (
	res: Test_Result,
	ok: bool,
) {
	k := len(x)
	if k < 2 ||
	   len(n) != k ||
	   (scores != nil && (len(scores) != k || !_all_finite(scores))) {return}
	for i in 0 ..< k {if x[i] < 0 || x[i] > n[i] || n[i] < 1 {return}}
	score :: proc(scores: []f64, i: int) -> f64 {return scores[i] if scores != nil else f64(i + 1)}
	// n-weighted mean score, refined once
	sn: _Sum
	nt, xt := 0, 0
	for i in 0 ..< k {
		nt += n[i]
		xt += x[i]
	}
	c := score(scores, 0)
	for i in 0 ..< k {_sum_add(&sn, f64(n[i]) * (score(scores, i) - c))}
	sbar := c + _sum(sn) / f64(nt)
	num, ss: _Sum
	for i in 0 ..< k {
		dv := score(scores, i) - sbar
		_sum_add(&num, f64(x[i]) * dv)
		_sum_add(&ss, f64(n[i]) * dv * dv)
	}
	// Σ n (s - s̄) is 0 in exact arithmetic; take out what rounding left
	rest: _Sum
	for i in 0 ..< k {_sum_add(&rest, f64(n[i]) * (score(scores, i) - sbar))}
	p := f64(xt) / f64(nt)
	t := _sum(num) - p * _sum(rest)
	q := f64(nt - xt) / f64(nt)
	res.statistic = t / math.sqrt(p * q * _sum(ss))
	res.p_value = _p_normal(res.statistic, alternative)
	return res, true
}
