package stats

import w "../core"
import "core:math"
import "core:slice"

// Trend and change-point tests for series observed in time order (R's trend
// package; pymannkendall): the Mann-Kendall test of a monotonic trend, with
// the Hamed-Rao variance for autocorrelated series; the seasonal
// Mann-Kendall test (Hirsch-Slack); Sen's slope with its confidence
// interval; and Pettitt's test of a single shift. All are rank based: they
// need no normality, and one outlier moves them little.

// Options of mann_kendall and seasonal_mann_kendall. The zero value is R's
// mk.test(x): two-sided, with the continuity correction, the variance
// corrected for ties.
Mann_Kendall_Options :: struct {
	alternative:      Alternative,
	no_continuity:    bool, // z = S / sd instead of sign(S) (|S| - 1) / sd
	// Hamed and Rao (1998): inflate the variance of S for serial correlation,
	// from the autocorrelations of the ranks of the series detrended by
	// Sen's slope (R's modifiedmk::mmkh, pymannkendall's
	// hamed_rao_modification_test); mann_kendall only
	hamed_rao:        bool,
	lags:             int, // Hamed-Rao: autocorrelations used (0 = all, n - 1)
	lag_significance: f64, // Hamed-Rao: only lags with |r| > z(1 - a/2) / sqrt(n) count (0 = 0.05)
}

Mann_Kendall_Result :: struct {
	n:          int,
	s:          f64, // S = Σ_{i<j} sign(x_j - x_i): pairs rising minus pairs falling
	var_s:      f64, // its variance under no trend (ties corrected, times the Hamed-Rao factor)
	z:          f64,
	p_value:    f64,
	tau:        f64, // Kendall's tau of x against time: S / D (R's mk.test)
	correction: f64, // the Hamed-Rao factor n / n* (1 without it)
}

// The Mann-Kendall test of a monotonic trend in x (in time order, at least
// 3 values; equal values are ties). Under no trend and independent values
// S is approximately normal with variance
// (n (n-1) (2n+5) - Σ t (t-1) (2t+5)) / 18 over groups of t ties. Positive
// serial correlation makes the plain test find trends too often; the
// Hamed-Rao option corrects for it. O(n log n) (O(n²) with Hamed-Rao).
mann_kendall :: proc(
	x: []f64,
	options := Mann_Kendall_Options{},
) -> (
	res: Mann_Kendall_Result,
	ok: bool,
) {
	n := len(x)
	if n < 3 || !_all_finite(x) {return {}, false}
	sig := options.lag_significance if options.lag_significance != 0 else 0.05
	if options.hamed_rao && !(sig > 0 && sig < 1) {return {}, false}
	if options.lags < 0 {return {}, false}
	w.TEMP_GUARD()
	res = _mk_core(x)
	res.correction = 1
	if options.hamed_rao {
		res.correction = _hamed_rao_factor(x, options.lags, sig)
		res.var_s *= res.correction
	}
	res.z, res.p_value = _mk_z(res.s, res.var_s, !options.no_continuity, options.alternative)
	return res, true
}

// S, its ties-corrected variance and tau (temp allocator)
@(private)
_mk_core :: proc(x: []f64) -> (res: Mann_Kendall_Result) {
	n := len(x)
	r := _dense_ranks(x)
	falls := _count_inversions(r) // pairs i < j with x_i > x_j
	ties, _, v1 := _rank_ties(r)
	tot := n * (n - 1) / 2
	nf := f64(n)
	res.n = n
	res.s = f64(tot - ties - 2 * falls)
	res.var_s = (nf * (nf - 1) * (2 * nf + 5) - v1) / 18
	res.tau = res.s / (math.sqrt(f64(tot - ties)) * math.sqrt(f64(tot)))
	if tot == ties {res.tau = math.nan_f64()}
	return
}

@(private)
_mk_z :: proc(s, var_s: f64, continuity: bool, alternative: Alternative) -> (z, p: f64) {
	if !(var_s > 0) {return math.nan_f64(), math.nan_f64()}
	z = s / math.sqrt(var_s)
	if continuity {z = math.sign(s) * (abs(s) - 1) / math.sqrt(var_s)}
	return z, _p_normal(z, alternative)
}

// n / n* = 1 + 2 / (n (n-1) (n-2)) Σ (n-k)(n-k-1)(n-k-2) r_k over the
// significant lags k of the ranks of x - slope * index
@(private)
_hamed_rao_factor :: proc(x: []f64, lags: int, sig: f64) -> f64 {
	n := len(x)
	slope := _sen_median_index(x)
	d := make([]f64, n, context.temp_allocator)
	for v, i in x {d[i] = v - slope * f64(i + 1)}
	rk := make([]f64, n, context.temp_allocator)
	_rank(d, rk)
	mean := 0.5 * f64(n + 1)
	c0 := 0.0
	for v in rk {c0 += (v - mean) * (v - mean)}
	if !(c0 > 0) {return 1}
	bound := normal_isf(STANDARD_NORMAL, sig / 2) / math.sqrt(f64(n))
	maxlag := n - 1 if lags == 0 else min(lags, n - 1)
	nf := f64(n)
	acc: _Sum
	for k in 1 ..= maxlag {
		ck := 0.0
		for i in 0 ..< n - k {ck += (rk[i] - mean) * (rk[i + k] - mean)}
		r := ck / c0
		if abs(r) <= bound {continue}
		m := f64(n - k)
		_sum_add(&acc, m * (m - 1) * (m - 2) * r)
	}
	return 1 + 2 / (nf * (nf - 1) * (nf - 2)) * _sum(acc)
}

// Sen's slope of x against its index (temp allocator)
@(private)
_sen_median_index :: proc(x: []f64) -> f64 {
	n := len(x)
	d := make([]f64, n * (n - 1) / 2, context.temp_allocator)
	k := 0
	for i in 0 ..< n - 1 {for j in i + 1 ..< n {d[k] = (x[j] - x[i]) / f64(j - i); k += 1}}
	slice.sort(d)
	return _median_sorted(d)
}

// ---------------------------------------------------------------------------
// Seasonal Mann-Kendall

Seasonal_Mann_Kendall_Result :: struct {
	n:       int,
	period:  int,
	s:       f64, // Σ of the seasons' S
	var_s:   f64, // Σ of their variances (seasons taken as independent)
	z:       f64,
	p_value: f64,
	slope:   f64, // seasonal Sen slope per cycle: the median of the within-season slopes
	// by season (index i belongs to season i % period)
	season:  []Mann_Kendall_Result,
	slopes:  []f64, // Sen's slope of each season, per cycle
}

// The seasonal Mann-Kendall test (Hirsch, Slack and Smith 1982; R's
// smk.test, pymannkendall's seasonal_test): x is a series with `period`
// seasons per cycle (12 for monthly data), in time order and starting with
// season 0; the Mann-Kendall statistics of the seasons, each compared
// across cycles, are added up. A trend that differs between seasons (warmer
// winters, cooler summers) still counts as long as the seasons agree on its
// sign. Every season needs 3 values. Free with
// seasonal_mann_kendall_destroy.
seasonal_mann_kendall :: proc(
	x: []f64,
	period: int,
	options := Mann_Kendall_Options{},
	allocator := context.allocator,
) -> (
	res: Seasonal_Mann_Kendall_Result,
	ok: bool,
) {
	n := len(x)
	if period < 2 || n < 3 * period || !_all_finite(x) || options.hamed_rao {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	res.n, res.period = n, period
	res.season = make([]Mann_Kendall_Result, period, allocator)
	res.slopes = make([]f64, period, allocator)
	all := make([dynamic]f64, ta)
	for g in 0 ..< period {
		xs := make([dynamic]f64, ta)
		for i := g; i < n; i += period {append(&xs, x[i])}
		r := _mk_core(xs[:])
		r.correction = 1
		r.z, r.p_value = _mk_z(r.s, r.var_s, !options.no_continuity, options.alternative)
		res.season[g] = r
		res.s += r.s
		res.var_s += r.var_s
		m := len(xs)
		start := len(all)
		for i in 0 ..< m - 1 {for j in i + 1 ..< m {append(&all, (xs[j] - xs[i]) / f64(j - i))}}
		own := slice.clone(all[start:], ta)
		slice.sort(own)
		res.slopes[g] = _median_sorted(own)
	}
	res.z, res.p_value = _mk_z(res.s, res.var_s, !options.no_continuity, options.alternative)
	slice.sort(all[:])
	res.slope = _median_sorted(all[:])
	return res, true
}

seasonal_mann_kendall_destroy :: proc(
	r: ^Seasonal_Mann_Kendall_Result,
	allocator := context.allocator,
) {
	delete(r.season, allocator)
	delete(r.slopes, allocator)
	r^ = {}
}

// ---------------------------------------------------------------------------
// Sen's slope

Sens_Slope_Result :: struct {
	n:         int,
	slope:     f64, // the median of the pairwise slopes
	intercept: f64, // median(x) - slope * median(t)
	ci_low:    f64, // NaN when the interval reaches beyond the slopes (very short series)
	ci_high:   f64,
	pairs:     int, // pairwise slopes (pairs with distinct times)
}

// Sen's (1968) slope, the Theil-Sen estimate of a linear trend: the median
// of the slopes (x_j - x_i) / (t_j - t_i) over all pairs. t are the times
// (nil = 0, 1, ..., n-1, so the slope is per step). The confidence interval
// is R's trend::sens.slope: with C = z(1 - a/2) sqrt(Var S) (the
// Mann-Kendall variance with ties) and k slopes in order, the slopes number
// round((k - C)/2) and round((k + C)/2 + 1), rounding half to even as R
// does. O(n²) time and memory.
sens_slope :: proc(
	x: []f64,
	t: []f64 = nil,
	confidence := 0.95,
) -> (
	res: Sens_Slope_Result,
	ok: bool,
) {
	n := len(x)
	if n < 2 || !_all_finite(x) || !_valid_confidence(confidence) {return {}, false}
	if t != nil && (len(t) != n || !_all_finite(t)) {return {}, false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	time :: proc(t: []f64, i: int) -> f64 {return t[i] if t != nil else f64(i)}
	d := make([dynamic]f64, 0, n * (n - 1) / 2, ta)
	for i in 0 ..< n - 1 {
		for j in i + 1 ..< n {
			dt := time(t, j) - time(t, i)
			if dt != 0 {append(&d, (x[j] - x[i]) / dt)}
		}
	}
	k := len(d)
	if k == 0 {return {}, false}
	slice.sort(d[:])
	res.n, res.pairs = n, k
	res.slope = _median_sorted(d[:])
	xs := slice.clone(x, ta)
	slice.sort(xs)
	ts := make([]f64, n, ta)
	for i in 0 ..< n {ts[i] = time(t, i)}
	slice.sort(ts)
	res.intercept = _median_sorted(xs) - res.slope * _median_sorted(ts)
	_, _, v1 := _rank_ties(_dense_ranks(x))
	nf := f64(n)
	var_s := (nf * (nf - 1) * (2 * nf + 5) - v1) / 18
	c := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2) * math.sqrt(var_s)
	lo := int(_round_half_even((f64(k) - c) / 2))
	hi := int(_round_half_even((f64(k) + c) / 2 + 1))
	res.ci_low = d[lo - 1] if lo >= 1 && lo <= k else math.nan_f64()
	res.ci_high = d[hi - 1] if hi >= 1 && hi <= k else math.nan_f64()
	return res, true
}

// ---------------------------------------------------------------------------
// Pettitt's change-point test

Pettitt_Result :: struct {
	n:         int,
	statistic: f64, // K = max |U_k|
	change:    int, // the first k where |U_k| is largest: x[:change] before the shift, x[change:] after
	p_value:   f64, // 2 exp(-6 K² / (n³ + n²)), at most 1 (good for p <= 0.5)
}

// Pettitt's (1979) test of a single shift in the level of x (R's
// trend::pettitt.test): with the average ranks r of x,
// U_k = 2 Σ_{i<=k} r_i - k (n + 1) is the Mann-Whitney statistic of the
// first k values against the rest; the change point is where |U_k| peaks.
// The p-value is Pettitt's approximation. A smooth trend also gives a
// small p-value: the test says the two parts differ, not that the change
// was abrupt.
pettitt_test :: proc(x: []f64) -> (res: Pettitt_Result, ok: bool) {
	n := len(x)
	if n < 2 || !_all_finite(x) {return {}, false}
	w.TEMP_GUARD()
	r := make([]f64, n, context.temp_allocator)
	_rank(x, r)
	nf := f64(n)
	cum := 0.0
	for k in 1 ..= n {
		cum += r[k - 1]
		u := abs(2 * cum - f64(k) * (nf + 1))
		if u > res.statistic {res.statistic, res.change = u, k}
	}
	res.n = n
	if res.change == 0 {res.change = 1}
	k2 := res.statistic * res.statistic
	res.p_value = min(1, 2 * math.exp(-6 * k2 / (nf * nf * nf + nf * nf)))
	return res, true
}
