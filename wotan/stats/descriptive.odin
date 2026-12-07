package stats

import w "../core"
import "core:math"
import "core:mem"

// Descriptive statistics: sample quantiles of R's nine types, the median,
// IQR and Tukey's five-number summary, skewness and kurtosis with the
// usual estimators and their standard errors, the empirical distribution
// function, weighted means and variances, and a one-call summary of a
// sample or of DataFrame columns (describe).
//
// Quantiles follow R's quantile() exactly, including its handling of
// rounding (a relative fuzz of 4 eps in types 1-6, 8, 9). ok is false for
// a NaN value (R stops), no values, or a parameter out of range.

// R's quantile types (Hyndman and Fan 1996). Types 1-3 are discontinuous:
// 1 inverts the empirical CDF, 2 averages at the discontinuities, 3 takes
// the nearest even order statistic (SAS definition 2). Types 4-9
// interpolate between the order statistics x[j] and x[j+1] at
// n p + m = a + p (n + 1 - a - b):
//
//     4  a = 0,   b = 1     linear interpolation of the empirical CDF
//     5  a = b = 1/2        piecewise linear, knots at the midpoints
//     6  a = b = 0          p_k = E F(x[k])  (Minitab, SPSS, Excel PERCENTILE.EXC)
//     7  a = b = 1          p_k = mode F(x[k])  (R and numpy default, Excel PERCENTILE.INC)
//     8  a = b = 1/3        median-unbiased, for any distribution
//     9  a = b = 3/8        approximately unbiased for normal data
//
// numpy's percentile methods inverted_cdf .. normal_unbiased are the same
// nine types.
QUANTILE_TYPE_DEFAULT :: 7

// Quantile of x at probability p, of the given type (1-9, see above).
// p within 100 eps of [0, 1] is clamped; a NaN p gives NaN. Infinite
// values are allowed (as in R).
quantile :: proc(x: []f64, p: f64, type := QUANTILE_TYPE_DEFAULT) -> (q: f64, ok: bool) {
	if !_quantile_args_ok(x, type) || !_quantile_p_ok(p) {return}
	w.TEMP_GUARD()
	return quantile_sorted(_sorted(x), p, type), true
}

// Quantiles of x at each of probs (sorts x once).
quantiles :: proc(
	x: []f64,
	probs: []f64,
	type := QUANTILE_TYPE_DEFAULT,
	allocator := context.allocator,
) -> (
	q: []f64,
	ok: bool,
) {
	if !_quantile_args_ok(x, type) {return}
	for p in probs {if !_quantile_p_ok(p) {return}}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	s := _sorted(x)
	q = make([]f64, len(probs), allocator)
	for p, i in probs {q[i] = quantile_sorted(s, p, type)}
	return q, true
}

// Quantile of values already sorted ascending (no NaN; not checked), for
// repeated use on one sample. type must be in 1..9; p outside [0, 1] is
// clamped.
quantile_sorted :: proc(s: []f64, p: f64, type := QUANTILE_TYPE_DEFAULT) -> f64 {
	n := len(s)
	if n == 0 || math.is_nan(p) {return math.nan_f64()}
	p := clamp(p, 0, 1)
	if type == 7 {
		// R: index = 1 + (n - 1) p, no fuzz; interpolate only between
		// different values (so that infinities stay exact)
		index := 1 + f64(n - 1) * p
		lo := math.floor(index)
		hi := math.ceil(index)
		q := s[int(lo) - 1]
		if index > lo && s[int(hi) - 1] != q {
			h := index - lo
			q = (1 - h) * q + h * s[int(hi) - 1]
		}
		return q
	}
	FUZZ :: 4 * 2.220446049250313e-16
	nf := f64(n)
	nppm, j, h: f64
	if type <= 3 {
		nppm = nf * p - 0.5 if type == 3 else nf * p
		j = math.floor(nppm * (1 + FUZZ))
		switch type {
		case 1:
			h = 1 if nppm > j else 0
		case 2:
			h = 1 if nppm > j else 0.5
		case:
			odd := j - 2 * math.floor(j / 2) == 1
			h = 1 if nppm != j || odd else 0
		}
	} else {
		a, b: f64
		switch type {
		case 4:
			a, b = 0, 1
		case 5:
			a, b = 0.5, 0.5
		case 6:
			a, b = 0, 0
		case 8:
			a, b = 1.0 / 3, 1.0 / 3
		case:
			a, b = 3.0 / 8, 3.0 / 8
		}
		nppm = a + p * (nf + 1 - a - b)
		j = math.floor(nppm * (1 + FUZZ))
		h = nppm - j
		if abs(h) < FUZZ {h = 0}
	}
	// R pads the order statistics: x[1], x[1], x[1..n], x[n], x[n], and
	// takes positions j + 2 and j + 3 (1-based)
	padded :: proc(s: []f64, k: int) -> f64 {
		n := len(s)
		if k <= 2 {return s[0]}
		if k >= n + 3 {return s[n - 1]}
		return s[k - 3]
	}
	ji := int(j)
	lo, hi := padded(s, ji + 2), padded(s, ji + 3)
	if h == 1 {return hi}
	if h > 0 && h < 1 && lo != hi {return (1 - h) * lo + h * hi}
	return lo
}

// Median of x (the mean of the two middle values for even n).
median :: proc(x: []f64) -> (med: f64, ok: bool) {
	if len(x) == 0 || _has_nan(x) {return}
	w.TEMP_GUARD()
	return _median_sorted(_sorted(x)), true
}

// Interquartile range: quantile(0.75) - quantile(0.25) of the given type
// (R's IQR).
iqr :: proc(x: []f64, type := QUANTILE_TYPE_DEFAULT) -> (range: f64, ok: bool) {
	if !_quantile_args_ok(x, type) {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	return quantile_sorted(s, 0.75, type) - quantile_sorted(s, 0.25, type), true
}

// Tukey's five-number summary: minimum, lower hinge, median, upper hinge,
// maximum (R's fivenum). The hinges are medians of the lower and upper
// halves, the median included in both for odd n.
fivenum :: proc(x: []f64) -> (summary: [5]f64, ok: bool) {
	if len(x) == 0 || _has_nan(x) {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	n := f64(len(s))
	n4 := math.floor((n + 3) / 2) / 2
	d := [5]f64{1, n4, (n + 1) / 2, n + 1 - n4, n}
	for v, i in d {
		summary[i] = 0.5 * (s[int(math.floor(v)) - 1] + s[int(math.ceil(v)) - 1])
	}
	return summary, true
}

@(private)
_has_nan :: proc(x: []f64) -> bool {
	for v in x {if v != v {return true}}
	return false
}

@(private = "file")
_quantile_args_ok :: proc(x: []f64, type: int) -> bool {
	return len(x) > 0 && type >= 1 && type <= 9 && !_has_nan(x)
}

@(private = "file")
_quantile_p_ok :: proc(p: f64) -> bool {
	EPS :: 100 * 2.220446049250313e-16
	return math.is_nan(p) || (p >= -EPS && p <= 1 + EPS)
}

// ---------------------------------------------------------------------------
// skewness and kurtosis

// Estimators of skewness and kurtosis, from the biased central moments
// m_k = Σ (x - mean)^k / n and g1 = m3 / m2^1.5, g2 = m4 / m2² - 3
// (Joanes and Gill 1998; R e1071's types 1-3):
//
//     Adjusted  G1 = g1 √(n (n - 1)) / (n - 2)
//               G2 = ((n + 1) g2 + 6) (n - 1) / ((n - 2)(n - 3))
//               SAS, SPSS, Excel, pandas, scipy with bias = false; e1071 type 2
//     Moment    g1, g2: scipy's default (bias = true); e1071 type 1
//     Minitab   b1 = g1 ((n - 1) / n)^1.5, b2 = (g2 + 3)(1 - 1/n)² - 3:
//               Minitab, BMDP, R psych's describe; e1071 type 3
Moment_Estimator :: enum {
	Adjusted,
	Moment,
	Minitab,
}

// Sample skewness. Needs 3 values for Adjusted, 2 otherwise; NaN for
// constant data. Values far from 0 are computed relative to the mean, so a
// common offset costs nothing.
skewness :: proc(x: []f64, estimator := Moment_Estimator.Adjusted) -> (skew: f64, ok: bool) {
	n := len(x)
	if n < (3 if estimator == .Adjusted else 2) || !_all_finite(x) {return}
	g1, _ := _skew_kurt(x)
	return _skew_from_g1(g1, f64(n), estimator), true
}

// Sample kurtosis, excess (0 for normal data) unless excess = false.
// Needs 4 values for Adjusted, 2 otherwise; NaN for constant data.
kurtosis :: proc(
	x: []f64,
	estimator := Moment_Estimator.Adjusted,
	excess := true,
) -> (
	kurt: f64,
	ok: bool,
) {
	n := len(x)
	if n < (4 if estimator == .Adjusted else 2) || !_all_finite(x) {return}
	_, b2 := _skew_kurt(x)
	k := _kurt_from_g2(b2 - 3, f64(n), estimator)
	return k if excess else k + 3, true
}

// Standard error of the adjusted skewness of n normal values,
// √(6 n (n - 1) / ((n - 2)(n + 1)(n + 3))) (SPSS, SAS). NaN for n < 3.
skewness_se :: proc(n: int) -> f64 {
	if n < 3 {return math.nan_f64()}
	m := f64(n)
	return math.sqrt(6 * m * (m - 1) / ((m - 2) * (m + 1) * (m + 3)))
}

// Standard error of the adjusted kurtosis of n normal values,
// 2 se_skewness √((n² - 1) / ((n - 3)(n + 5))) (SPSS, SAS). NaN for n < 4.
kurtosis_se :: proc(n: int) -> f64 {
	if n < 4 {return math.nan_f64()}
	m := f64(n)
	return 2 * skewness_se(n) * math.sqrt((m * m - 1) / ((m - 3) * (m + 5)))
}

@(private = "file")
_skew_from_g1 :: proc(g1, n: f64, estimator: Moment_Estimator) -> f64 {
	switch estimator {
	case .Adjusted:
		return g1 * math.sqrt(n * (n - 1)) / (n - 2)
	case .Moment:
		return g1
	case .Minitab:
		r := (n - 1) / n
		return g1 * r * math.sqrt(r)
	}
	return g1
}

@(private = "file")
_kurt_from_g2 :: proc(g2, n: f64, estimator: Moment_Estimator) -> f64 {
	switch estimator {
	case .Adjusted:
		return ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))
	case .Moment:
		return g2
	case .Minitab:
		r := 1 - 1 / n
		return (g2 + 3) * r * r - 3
	}
	return g2
}

// ---------------------------------------------------------------------------
// empirical distribution function

// Empirical CDF: the distinct values and the fraction of the sample at or
// below each (R's ecdf).
Ecdf :: struct {
	values:     []f64, // distinct values, ascending
	cumulative: []f64, // cumulative[i] = #{x <= values[i]} / n
	n:          int,
	allocator:  mem.Allocator,
}

// Empirical CDF of x (no NaN; infinite values allowed). Free with
// ecdf_destroy.
ecdf :: proc(x: []f64, allocator := context.allocator) -> (e: Ecdf, ok: bool) {
	if len(x) == 0 || _has_nan(x) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	s := _sorted(x)
	n := len(s)
	k := 1
	for i in 1 ..< n {if s[i] != s[i - 1] {k += 1}}
	e = Ecdf {
		values     = make([]f64, k, allocator),
		cumulative = make([]f64, k, allocator),
		n          = n,
		allocator  = allocator,
	}
	j := 0
	for i in 0 ..< n {
		if i + 1 < n && s[i + 1] == s[i] {continue}
		e.values[j] = s[i]
		e.cumulative[j] = f64(i + 1) / f64(n)
		j += 1
	}
	return e, true
}

// F(t): the fraction of the sample at or below t (a right-continuous
// step function; NaN for NaN t).
ecdf_eval :: proc(e: ^Ecdf, t: f64) -> f64 {
	if math.is_nan(t) {return math.nan_f64()}
	// number of distinct values <= t
	lo, hi := 0, len(e.values)
	for lo < hi {
		mid := (lo + hi) / 2
		if e.values[mid] <= t {lo = mid + 1} else {hi = mid}
	}
	return 0 if lo == 0 else e.cumulative[lo - 1]
}

ecdf_destroy :: proc(e: ^Ecdf) {
	delete(e.values, e.allocator)
	delete(e.cumulative, e.allocator)
	e^ = {}
}

// ---------------------------------------------------------------------------
// weighted mean and variance

// What the weights of a weighted variance mean, which sets its divisor
// (V1 = Σ w, V2 = Σ w²):
//
//     Frequency    w_i copies of x_i: divisor V1 - 1 (R Hmisc's wtd.var,
//                  SAS VARDEF=WDF); needs V1 > 1
//     Reliability  w_i proportional to 1 / variance of x_i: divisor
//                  V1 - V2 / V1, unbiased for any scaling of the weights
//                  (R's cov.wt, Hmisc normwt = TRUE)
//     Population   divisor V1 (numpy's average-based variance)
Weights_Kind :: enum {
	Frequency,
	Reliability,
	Population,
}

// Σ w x / Σ w (R's weighted.mean). Weights must be finite and >= 0 with a
// positive sum; values with weight 0 may be anything but NaN.
weighted_mean :: proc(x, weights: []f64) -> (mean: f64, ok: bool) {
	if !_weights_ok(x, weights) {return}
	m, _, _, _ := _weighted_moments(x, weights)
	return m, true
}

// Weighted variance Σ w (x - m)² / divisor, m the weighted mean; the
// divisor depends on kind (see Weights_Kind).
weighted_variance :: proc(
	x, weights: []f64,
	kind := Weights_Kind.Frequency,
) -> (
	variance: f64,
	ok: bool,
) {
	if !_weights_ok(x, weights) {return}
	_, ss, v1, v2 := _weighted_moments(x, weights)
	div: f64
	switch kind {
	case .Frequency:
		div = v1 - 1
	case .Reliability:
		div = v1 - v2 / v1
	case .Population:
		div = v1
	}
	if !(div > 0) {return}
	return ss / div, true
}

@(private = "file")
_weights_ok :: proc(x, weights: []f64) -> bool {
	if len(x) == 0 || len(x) != len(weights) {return false}
	pos := false
	for v, i in weights {
		if !(v >= 0) || math.is_inf(v) {return false}
		if v > 0 {
			if math.is_nan(x[i]) || math.is_inf(x[i]) {return false}
			pos = true
		}
	}
	return pos
}

// weighted mean (relative to the first value with positive weight,
// refined once), Σ w (x - m)², Σ w, Σ w²
@(private = "file")
_weighted_moments :: proc(x, weights: []f64) -> (mean, ss, v1, v2: f64) {
	c := 0.0
	for v, i in weights {if v > 0 {c = x[i]; break}}
	sw, sw2, sd: _Sum
	for v, i in weights {
		if v == 0 {continue}
		_sum_add(&sw, v)
		_sum_add(&sw2, v * v)
		_sum_add(&sd, v * (x[i] - c))
	}
	v1, v2 = _sum(sw), _sum(sw2)
	m := _sum(sd) / v1
	r, s2: _Sum
	for v, i in weights {
		if v == 0 {continue}
		d := (x[i] - c) - m
		_sum_add(&r, v * d)
		_sum_add(&s2, v * d * d)
	}
	corr := _sum(r) / v1
	// Σ w (d - corr)² = Σ w d² - v1 corr²
	return c + (m + corr), _sum(s2) - v1 * corr * corr, v1, v2
}

// ---------------------------------------------------------------------------
// describe

// Summary of a sample. Statistics that need more values than there are
// (sd of 1 value, adjusted skewness of 2) are NaN.
Description :: struct {
	n:            int, // values used
	missing:      int, // NaN values left out
	mean:         f64,
	sd:           f64, // divisor n - 1
	variance:     f64,
	se_mean:      f64, // sd / √n
	min:          f64,
	q1:           f64,
	median:       f64,
	q3:           f64,
	max:          f64,
	range:        f64,
	iqr:          f64,
	mad:          f64, // median absolute deviation times mad_constant
	trimmed_mean: f64,
	skewness:     f64,
	kurtosis:     f64, // excess
	se_skewness:  f64, // skewness_se(n)
	se_kurtosis:  f64, // kurtosis_se(n)
	sum:          f64,
}

Describe_Options :: struct {
	quantile_type: int, // for q1, q3 and iqr; 0 = 7
	estimator:     Moment_Estimator, // skewness and kurtosis; default Adjusted
	trim:          Maybe(f64), // trimmed mean, nil = 0.1 (R psych)
	mad_constant:  Maybe(f64), // nil = 1.4826 (R's mad)
}

// Summary statistics of x, leaving out NaN values (counted in missing).
// ok is false for an infinite value, no values left, or an option out of
// range.
describe :: proc(x: []f64, options := Describe_Options{}) -> (d: Description, ok: bool) {
	qt := options.quantile_type if options.quantile_type != 0 else QUANTILE_TYPE_DEFAULT
	trim := options.trim.? or_else 0.1
	madc := options.mad_constant.? or_else 1.4826
	if qt < 1 || qt > 9 || !(trim >= 0 && trim < 0.5) || !(madc > 0) || math.is_inf(madc) {return}
	w.TEMP_GUARD()
	vals := make([dynamic]f64, 0, len(x), context.temp_allocator)
	for v in x {
		if math.is_nan(v) {d.missing += 1; continue}
		if math.is_inf(v) {return}
		append(&vals, v)
	}
	if len(vals) == 0 {return}
	v := vals[:]
	s := _sorted(v)
	n := len(v)
	nf := f64(n)
	nan := math.nan_f64()
	d.n = n
	mean, m2, _, _ := _central_moments(v)
	d.mean = mean
	d.variance = m2 * nf / (nf - 1) if n > 1 else nan
	d.sd = math.sqrt(d.variance)
	d.se_mean = d.sd / math.sqrt(nf)
	d.min, d.max = s[0], s[n - 1]
	d.range = d.max - d.min
	d.q1 = quantile_sorted(s, 0.25, qt)
	d.median = _median_sorted(s)
	d.q3 = quantile_sorted(s, 0.75, qt)
	d.iqr = d.q3 - d.q1
	d.mad = _mad_sorted(s, madc)
	d.trimmed_mean = _trimmed_mean_sorted(s, trim)
	sum: _Sum
	for u in v {_sum_add(&sum, u)}
	d.sum = _sum(sum)
	need_s := 3 if options.estimator == .Adjusted else 2
	need_k := 4 if options.estimator == .Adjusted else 2
	g1, b2 := nan, nan
	if n >= 2 {g1, b2 = _skew_kurt(v)}
	d.skewness = _skew_from_g1(g1, nf, options.estimator) if n >= need_s else nan
	d.kurtosis = _kurt_from_g2(b2 - 3, nf, options.estimator) if n >= need_k else nan
	d.se_skewness = skewness_se(n)
	d.se_kurtosis = kurtosis_se(n)
	return d, true
}

// describe() for numeric DataFrame columns (all Int, Float and Bool
// columns when names is nil), one row per column like R psych's describe:
// a String column "variable", Int columns "n" and "missing" (nulls and
// NaN), and Float columns mean, sd, se_mean, min, q1, median, q3, max,
// range, iqr, mad, trimmed_mean, skewness, kurtosis. A column with no
// values gives a row of NaN. ok is false for an unknown or non-numeric
// column, an infinite value, or an option out of range. Free with
// core's destroy_dataframe.
describe_from_df :: proc(
	df: ^w.DataFrame,
	names: []string = nil,
	options := Describe_Options{},
	allocator := context.allocator,
) -> (
	out: w.DataFrame,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	cols := make([dynamic]string, 0, 8, context.temp_allocator)
	if names == nil {
		for &c in df.columns {
			if c.type == .Int || c.type == .Float || c.type == .Bool {append(&cols, c.name)}
		}
	} else {
		for nm in names {append(&cols, nm)}
	}
	descs := make([]Description, len(cols), context.temp_allocator)
	nan := math.nan_f64()
	for nm, i in cols {
		c := _numeric_column(df, nm) or_return
		vals := make([dynamic]f64, 0, c.len, context.temp_allocator)
		missing := 0
		for r in 0 ..< c.len {
			v, null := w.column_at_numeric(c, r)
			if null || math.is_nan(v) {missing += 1} else {append(&vals, v)}
		}
		if len(vals) == 0 {
			// still validate the options
			if _, vok := describe({0}, options); !vok {return}
			descs[i] = Description {
				missing      = missing,
				mean         = nan,
				sd           = nan,
				variance     = nan,
				se_mean      = nan,
				min          = nan,
				q1           = nan,
				median       = nan,
				q3           = nan,
				max          = nan,
				range        = nan,
				iqr          = nan,
				mad          = nan,
				trimmed_mean = nan,
				skewness     = nan,
				kurtosis     = nan,
				se_skewness  = nan,
				se_kurtosis  = nan,
				sum          = 0,
			}
			continue
		}
		descs[i] = describe(vals[:], options) or_return
		descs[i].missing = missing
	}
	k := len(cols)
	out = w.dataframe_new(allocator)
	label := w.column_new("variable", .String, k, allocator)
	for nm in cols {w.append_string(&label, nm)}
	w.add_column(&out, label)
	for field in ([2]string{"n", "missing"}) {
		col := w.column_new(field, .Int, k, allocator)
		for d in descs {w.append_int(&col, d.n if field == "n" else d.missing)}
		w.add_column(&out, col)
	}
	FIELDS :: [14]string {
		"mean",
		"sd",
		"se_mean",
		"min",
		"q1",
		"median",
		"q3",
		"max",
		"range",
		"iqr",
		"mad",
		"trimmed_mean",
		"skewness",
		"kurtosis",
	}
	for field, f in FIELDS {
		col := w.column_new(field, .Float, k, allocator)
		for d in descs {
			vals := [14]f64 {
				d.mean,
				d.sd,
				d.se_mean,
				d.min,
				d.q1,
				d.median,
				d.q3,
				d.max,
				d.range,
				d.iqr,
				d.mad,
				d.trimmed_mean,
				d.skewness,
				d.kurtosis,
			}
			w.append_float(&col, vals[f])
		}
		w.add_column(&out, col)
	}
	return out, true
}
