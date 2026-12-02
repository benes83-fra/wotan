package stats

import "core:math"

// Effect sizes for meta-analysis from the summary data of each study
// (metafor's escalc), and the Mantel-Haenszel and Peto methods that pool
// 2 x 2 tables and person-time data directly (rma.mh, rma.peto).
//
// Every effect_sizes_* proc returns the estimates yi and their sampling
// variances vi, ready for meta_analysis and meta_regression; the slices are
// allocated with the given allocator. A study whose effect is undefined
// gets NaN in both.
//
// Zero cells: as escalc, add (default 1/2) is added to every cell of a
// table (both counts of a proportion or rate) that has a zero, and only
// there; add = 0 leaves the counts alone.

Binary_Measure :: enum {
	Log_Odds_Ratio,
	Log_Risk_Ratio,
	Risk_Difference,
	Peto_Log_Odds_Ratio, // (a - E[a]) / V with the hypergeometric mean and variance
}

Mean_Measure :: enum {
	Hedges_G, // standardized mean difference, pooled SD, exact small-sample correction
	Mean_Difference,
	Log_Ratio_Of_Means, // log(m1 / m2), for positive means
}

Proportion_Measure :: enum {
	Proportion,
	Log_Proportion,
	Logit_Proportion,
}

Rate_Measure :: enum {
	Log_Rate_Ratio,
	Rate_Difference,
}

// Effect sizes of 2 x 2 tables {{a, b}, {c, d}}: rows are the groups
// (treated, control), columns the outcome (event, no event). The variances
// are the large-sample ones of escalc (vtype = "LS"). ok is false for a
// negative count, a table with an empty row or add < 0.
effect_sizes_binary :: proc(
	tables: [][2][2]int,
	measure: Binary_Measure,
	add := 0.5,
	allocator := context.allocator,
) -> (
	yi, vi: []f64,
	ok: bool,
) {
	if !(add >= 0) {return}
	for t in tables {
		for r in t {for v in r {if v < 0 {return}}}
		if t[0][0] + t[0][1] == 0 || t[1][0] + t[1][1] == 0 {return}
	}
	yi = make([]f64, len(tables), allocator)
	vi = make([]f64, len(tables), allocator)
	for t, i in tables {
		a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
		if a == 0 || b == 0 || c == 0 || d == 0 {a += add; b += add; c += add; d += add}
		n1, n2 := a + b, c + d
		y, v: f64
		switch measure {
		case .Log_Odds_Ratio:
			y = math.ln((a * d) / (b * c))
			v = 1 / a + 1 / b + 1 / c + 1 / d
		case .Log_Risk_Ratio:
			y = math.ln((a / n1) / (c / n2))
			v = 1 / a - 1 / n1 + 1 / c - 1 / n2
		case .Risk_Difference:
			p1, p2 := a / n1, c / n2
			y = p1 - p2
			v = p1 * (b / n1) / n1 + p2 * (d / n2) / n2
		case .Peto_Log_Odds_Ratio:
			n := n1 + n2
			xt, yt := a + c, b + d
			// a - E[a] = (a d - b c) / n without cancellation
			e := (a * d - b * c) / n
			vv := xt * yt * (n1 / n) * (n2 / n) / (n - 1)
			y, v = e / vv, 1 / vv
		}
		if math.is_inf(v) || math.is_nan(v) || math.is_inf(y) || math.is_nan(y) {
			y, v = math.nan_f64(), math.nan_f64()
		}
		yi[i], vi[i] = y, v
	}
	return yi, vi, true
}

// Effect sizes of two groups with means m, standard deviations sd and sizes
// n. ok is false for slices of different lengths, a non-finite value, a
// negative SD or a size below 1.
effect_sizes_means :: proc(
	m1, sd1, n1, m2, sd2, n2: []f64,
	measure: Mean_Measure,
	allocator := context.allocator,
) -> (
	yi, vi: []f64,
	ok: bool,
) {
	k := len(m1)
	all := [6][]f64{m1, sd1, n1, m2, sd2, n2}
	for s in all {if len(s) != k || !_all_finite(s) {return}}
	for i in 0 ..< k {if sd1[i] < 0 || sd2[i] < 0 || n1[i] < 1 || n2[i] < 1 {return}}
	yi = make([]f64, k, allocator)
	vi = make([]f64, k, allocator)
	for i in 0 ..< k {
		y, v: f64
		switch measure {
		case .Mean_Difference:
			y = m1[i] - m2[i]
			v = sd1[i] * sd1[i] / n1[i] + sd2[i] * sd2[i] / n2[i]
		case .Hedges_G:
			df := n1[i] + n2[i] - 2
			if df <= 1 {
				y, v = math.nan_f64(), math.nan_f64()
				break
			}
			sp := math.sqrt(((n1[i] - 1) * sd1[i] * sd1[i] + (n2[i] - 1) * sd2[i] * sd2[i]) / df)
			y = _hedges_j(df) * (m1[i] - m2[i]) / sp
			v = 1 / n1[i] + 1 / n2[i] + y * y / (2 * (n1[i] + n2[i]))
		case .Log_Ratio_Of_Means:
			y = math.log1p((m1[i] - m2[i]) / m2[i]) // exact difference: no rounding of m1/m2 near 1
			v =
				sd1[i] * sd1[i] / (n1[i] * m1[i] * m1[i]) +
				sd2[i] * sd2[i] / (n2[i] * m2[i] * m2[i])
		}
		if math.is_inf(v) || math.is_nan(v) || math.is_inf(y) || math.is_nan(y) {
			y, v = math.nan_f64(), math.nan_f64()
		}
		yi[i], vi[i] = y, v
	}
	return yi, vi, true
}

// Correlations r of samples of size n: Fisher's z = atanh(r) with variance
// 1/(n - 3) (NaN for n <= 3), or r itself with (1 - r²)²/(n - 1). ok is
// false for slices of different lengths, |r| > 1 or n < 1.
effect_sizes_correlations :: proc(
	r, n: []f64,
	fisher_z := true,
	allocator := context.allocator,
) -> (
	yi, vi: []f64,
	ok: bool,
) {
	k := len(r)
	if len(n) != k || !_all_finite(r) || !_all_finite(n) {return}
	for i in 0 ..< k {if abs(r[i]) > 1 || n[i] < 1 {return}}
	yi = make([]f64, k, allocator)
	vi = make([]f64, k, allocator)
	nan := math.nan_f64()
	for i in 0 ..< k {
		if fisher_z {
			yi[i] = math.atanh(r[i])
			vi[i] = 1 / (n[i] - 3) if n[i] > 3 else nan
			if math.is_inf(yi[i]) {yi[i], vi[i] = nan, nan}
		} else {
			yi[i] = r[i]
			s := (1 - r[i]) * (1 + r[i])
			vi[i] = s * s / (n[i] - 1) if n[i] > 1 else nan
		}
	}
	return yi, vi, true
}

// Proportions of x events in n trials. ok is false for slices of
// different lengths, x < 0, x > n, n < 1 or add < 0.
effect_sizes_proportions :: proc(
	x, n: []int,
	measure: Proportion_Measure,
	add := 0.5,
	allocator := context.allocator,
) -> (
	yi, vi: []f64,
	ok: bool,
) {
	k := len(x)
	if len(n) != k || !(add >= 0) {return}
	for i in 0 ..< k {if x[i] < 0 || x[i] > n[i] || n[i] < 1 {return}}
	yi = make([]f64, k, allocator)
	vi = make([]f64, k, allocator)
	for i in 0 ..< k {
		xi, mi := f64(x[i]), f64(n[i] - x[i])
		if xi == 0 || mi == 0 {xi += add; mi += add}
		ni := xi + mi
		p, q := xi / ni, mi / ni
		y, v: f64
		switch measure {
		case .Proportion:
			y, v = p, p * q / ni
		case .Log_Proportion:
			y, v = math.ln(p), mi / (xi * ni) // 1/x - 1/n
		case .Logit_Proportion:
			y, v = math.ln(xi / mi), 1 / xi + 1 / mi
		}
		if math.is_inf(v) || math.is_nan(v) || math.is_inf(y) || math.is_nan(y) {
			y, v = math.nan_f64(), math.nan_f64()
		}
		yi[i], vi[i] = y, v
	}
	return yi, vi, true
}

// Incidence rates: x1 events in person-time t1 against x2 in t2. ok is
// false for slices of different lengths, a negative count, a person-time
// that is not positive and finite, or add < 0.
effect_sizes_rates :: proc(
	x1: []int,
	t1: []f64,
	x2: []int,
	t2: []f64,
	measure: Rate_Measure,
	add := 0.5,
	allocator := context.allocator,
) -> (
	yi, vi: []f64,
	ok: bool,
) {
	k := len(x1)
	if !_rates_ok(x1, t1, x2, t2) || !(add >= 0) {return}
	yi = make([]f64, k, allocator)
	vi = make([]f64, k, allocator)
	for i in 0 ..< k {
		a, b := f64(x1[i]), f64(x2[i])
		if a == 0 || b == 0 {a += add; b += add}
		r1, r2 := a / t1[i], b / t2[i]
		y, v: f64
		switch measure {
		case .Log_Rate_Ratio:
			y, v = math.ln(r1 / r2), 1 / a + 1 / b
		case .Rate_Difference:
			y, v = r1 - r2, r1 / t1[i] + r2 / t2[i]
		}
		if math.is_inf(v) || math.is_nan(v) || math.is_inf(y) || math.is_nan(y) {
			y, v = math.nan_f64(), math.nan_f64()
		}
		yi[i], vi[i] = y, v
	}
	return yi, vi, true
}

@(private)
_rates_ok :: proc(x1: []int, t1: []f64, x2: []int, t2: []f64) -> bool {
	k := len(x1)
	if len(t1) != k || len(x2) != k || len(t2) != k {return false}
	for i in 0 ..< k {
		if x1[i] < 0 || x2[i] < 0 {return false}
		if !(t1[i] > 0) || !(t2[i] > 0) || math.is_inf(t1[i]) || math.is_inf(t2[i]) {return false}
	}
	return true
}

// ---------------------------------------------------------------------------
// Mantel-Haenszel and Peto pooling

Mh_Measure :: enum {
	Odds_Ratio,
	Risk_Ratio,
	Risk_Difference,
}

// Result of the Mantel-Haenszel and Peto methods. Ratios are on the log
// scale. q tests heterogeneity with the escalc estimates of the tables that
// have events (and non-events) in some arm, on k_used - 1 degrees of
// freedom; i2 (%) and h2 follow from q as in the fixed-effect model.
Meta_Mh_Result :: struct {
	estimate:            f64,
	std_error:           f64,
	statistic:           f64, // z
	p_value:             f64,
	ci_low:              f64,
	ci_high:             f64,
	q:                   f64,
	q_df:                f64,
	q_p_value:           f64,
	i2:                  f64,
	h2:                  f64,
	cmh:                 f64, // Cochran-Mantel-Haenszel test (odds ratios and rate ratios); NaN otherwise
	cmh_p_value:         f64,
	breslow_day:         f64, // odds ratios only; NaN otherwise
	breslow_day_p_value: f64,
	tarone:              f64, // Breslow-Day with Tarone's correction
	tarone_p_value:      f64,
	k:                   int,
}

// Mantel-Haenszel pooling of 2 x 2 tables {{a, b}, {c, d}} as metafor's
// rma.mh: the Robins-Breslow-Greenland variance for odds ratios, Greenland
// and Robins' for risk ratios, Sato, Greenland and Robins' for risk
// differences. For odds ratios also the Cochran-Mantel-Haenszel test
// (correct subtracts 1/2, always, as rma.mh) and the Breslow-Day and Tarone
// tests over the tables in which the expected counts are positive. The
// pooled estimate is NaN when it is undefined (no events in one arm of
// every table, say). ok is false for no tables, a negative count, a table
// with an empty row or a confidence level outside (0, 1).
meta_mantel_haenszel :: proc(
	tables: [][2][2]int,
	measure := Mh_Measure.Odds_Ratio,
	correct := true,
	confidence := 0.95,
) -> (
	res: Meta_Mh_Result,
	ok: bool,
) {
	if len(tables) == 0 || !_valid_confidence(confidence) {return}
	for t in tables {
		for r in t {for v in r {if v < 0 {return}}}
		if t[0][0] + t[0][1] == 0 || t[1][0] + t[1][1] == 0 {return}
	}
	nan := math.nan_f64()
	res.k = len(tables)
	res.cmh, res.cmh_p_value = nan, nan
	res.breslow_day, res.breslow_day_p_value, res.tarone, res.tarone_p_value = nan, nan, nan, nan
	switch measure {
	case .Odds_Ratio:
		r, s, pr, ps_qr, qs: _Sum
		for t in tables {
			a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
			n := a + b + c + d
			pi, qi := (a + d) / n, (b + c) / n
			ri, si := a / n * d, b / n * c
			_sum_add(&r, ri)
			_sum_add(&s, si)
			_sum_add(&pr, pi * ri)
			_sum_add(&ps_qr, pi * si + qi * ri)
			_sum_add(&qs, qi * si)
		}
		R, S := _sum(r), _sum(s)
		if R == 0 || S == 0 {
			res.estimate, res.std_error = nan, nan
		} else {
			res.estimate = math.ln(R / S)
			res.std_error = math.sqrt(
				0.5 * (_sum(pr) / (R * R) + _sum(ps_qr) / (R * S) + _sum(qs) / (S * S)),
			)
		}
		// Cochran-Mantel-Haenszel test
		dev, vr: _Sum
		sx, sy := 0.0, 0.0
		for t in tables {
			a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
			n1, n2 := a + b, c + d
			n := n1 + n2
			xt, yt := a + c, b + d
			sx += xt
			sy += yt
			_sum_add(&dev, (a * d - b * c) / n)
			if n > 1 {_sum_add(&vr, (n1 / n) * (n2 / n) * (xt * (yt / (n - 1))))}
		}
		if sx > 0 && sy > 0 {
			cc := 0.5 if correct else 0
			dd := abs(_sum(dev)) - cc
			res.cmh = dd * dd / _sum(vr)
			res.cmh_p_value = chi_squared_sf(Chi_Squared{1}, res.cmh)
		}
		if !math.is_nan(res.estimate) {
			psi := R / S
			bd, num, den: _Sum
			kpos := 0
			for t in tables {
				a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
				n1, n2 := a + b, c + d
				xt, yt := a + c, b + d
				// expected a under psi: the root of a quadratic, in its stable form
				aa := psi * (n1 + xt) + (n2 - xt)
				disc := aa * aa - 4 * n1 * xt * psi * (psi - 1)
				e11 := 2 * n1 * xt * psi / (aa + math.sqrt(max(0, disc)))
				if !(e11 > 0 && xt > 0 && yt > 0) {continue}
				kpos += 1
				e12, e21 := n1 - e11, xt - e11
				e22 := (n2 - xt) + e11
				inv := 1 / e11 + 1 / e12 + 1 / e21 + 1 / e22
				_sum_add(&bd, (a - e11) * (a - e11) * inv)
				_sum_add(&num, a - e11)
				_sum_add(&den, 1 / inv)
			}
			res.breslow_day = max(0, _sum(bd))
			res.tarone = max(0, _sum(bd) - _sum(num) * _sum(num) / _sum(den))
			if kpos > 1 {
				res.breslow_day_p_value = chi_squared_sf(
					Chi_Squared{f64(kpos - 1)},
					res.breslow_day,
				)
				res.tarone_p_value = chi_squared_sf(Chi_Squared{f64(kpos - 1)}, res.tarone)
			}
		}
	case .Risk_Ratio:
		r, s, v: _Sum
		sa, sc := 0, 0
		for t in tables {
			a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
			n1, n2 := a + b, c + d
			n := n1 + n2
			_sum_add(&r, a * (n2 / n))
			_sum_add(&s, c * (n1 / n))
			_sum_add(&v, (n1 / n) * (n2 / n) * (a + c) - (a / n) * c)
			sa += t[0][0]
			sc += t[1][0]
		}
		if sa == 0 || sc == 0 {
			res.estimate, res.std_error = nan, nan
		} else {
			R, S := _sum(r), _sum(s)
			res.estimate = math.ln(R / S)
			res.std_error = math.sqrt(_sum(v) / (R * S))
		}
	case .Risk_Difference:
		num, w, t1, t2: _Sum
		for t in tables {
			a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
			n1, n2 := a + b, c + d
			n := n1 + n2
			_sum_add(&num, (a * d - b * c) / n) // a n2/N - c n1/N
			_sum_add(&w, n1 * (n2 / n))
			_sum_add(
				&t1,
				c * (n1 / n) * (n1 / n) -
				a * (n2 / n) * (n2 / n) +
				(n1 / n) * (n2 / n) * (n2 - n1) / 2,
			)
			_sum_add(&t2, (a * (n2 - c) / n + c * (n1 - a) / n) / 2)
		}
		W := _sum(w)
		res.estimate = _sum(num) / W
		res.std_error = math.sqrt((res.estimate * _sum(t1) + _sum(t2)) / (W * W))
	}
	_mh_finish(&res, confidence)
	m := Binary_Measure.Log_Odds_Ratio
	switch measure {
	case .Odds_Ratio:
		m = .Log_Odds_Ratio
	case .Risk_Ratio:
		m = .Log_Risk_Ratio
	case .Risk_Difference:
		m = .Risk_Difference
	}
	_mh_heterogeneity_tables(&res, tables, m)
	return res, true
}

// Mantel-Haenszel pooling of person-time data (x1 events in t1 against x2
// in t2) as rma.mh: rate ratios (log scale) with the Cochran-Mantel-Haenszel
// test, or rate differences. ok is false for invalid data (see
// effect_sizes_rates), no studies or a confidence level outside (0, 1).
meta_mantel_haenszel_rates :: proc(
	x1: []int,
	t1: []f64,
	x2: []int,
	t2: []f64,
	measure := Rate_Measure.Log_Rate_Ratio,
	correct := true,
	confidence := 0.95,
) -> (
	res: Meta_Mh_Result,
	ok: bool,
) {
	k := len(x1)
	if k == 0 || !_rates_ok(x1, t1, x2, t2) || !_valid_confidence(confidence) {return}
	nan := math.nan_f64()
	res.k = k
	res.cmh, res.cmh_p_value = nan, nan
	res.breslow_day, res.breslow_day_p_value, res.tarone, res.tarone_p_value = nan, nan, nan, nan
	switch measure {
	case .Log_Rate_Ratio:
		r, s, v, dev, vr: _Sum
		s1, s2 := 0, 0
		for i in 0 ..< k {
			a, b := f64(x1[i]), f64(x2[i])
			T := t1[i] + t2[i]
			_sum_add(&r, a * (t2[i] / T))
			_sum_add(&s, b * (t1[i] / T))
			_sum_add(&v, (t1[i] / T) * (t2[i] / T) * (a + b))
			_sum_add(&dev, (a * t2[i] - b * t1[i]) / T) // x1 - xt t1/T
			_sum_add(&vr, (a + b) * (t1[i] / T) * (t2[i] / T))
			s1 += x1[i]
			s2 += x2[i]
		}
		if s1 == 0 || s2 == 0 {
			res.estimate, res.std_error = nan, nan
		} else {
			R, S := _sum(r), _sum(s)
			res.estimate = math.ln(R / S)
			res.std_error = math.sqrt(_sum(v) / (R * S))
		}
		if s1 + s2 > 0 {
			dd := abs(_sum(dev)) - (0.5 if correct else 0)
			res.cmh = dd * dd / _sum(vr)
			res.cmh_p_value = chi_squared_sf(Chi_Squared{1}, res.cmh)
		}
	case .Rate_Difference:
		num, w, v: _Sum
		for i in 0 ..< k {
			a, b := f64(x1[i]), f64(x2[i])
			T := t1[i] + t2[i]
			wi := (t1[i] / T) * t2[i]
			_sum_add(&num, (a * t2[i] - b * t1[i]) / T)
			_sum_add(&w, wi)
			_sum_add(&v, wi * wi * (a / (t1[i] * t1[i]) + b / (t2[i] * t2[i])))
		}
		W := _sum(w)
		res.estimate = _sum(num) / W
		res.std_error = math.sqrt(_sum(v)) / W
	}
	_mh_finish(&res, confidence)
	// heterogeneity from the escalc estimates, studies without events left out
	ys := make([dynamic]f64, 0, k, context.temp_allocator)
	vs := make([dynamic]f64, 0, k, context.temp_allocator)
	defer delete(ys)
	defer delete(vs)
	for i in 0 ..< k {
		if x1[i] == 0 && x2[i] == 0 {continue}
		yy, vv, _ := effect_sizes_rates(
			x1[i:i + 1],
			t1[i:i + 1],
			x2[i:i + 1],
			t2[i:i + 1],
			measure,
			0.5,
			context.temp_allocator,
		)
		append(&ys, yy[0])
		append(&vs, vv[0])
		delete(yy, context.temp_allocator)
		delete(vv, context.temp_allocator)
	}
	_mh_q(&res, ys[:], vs[:])
	return res, true
}

// Peto's method for 2 x 2 tables (metafor's rma.peto): the log odds ratio
// Σ (a - E[a]) / Σ V with variance 1 / Σ V, E and V the hypergeometric mean
// and variance of a given the margins. ok as meta_mantel_haenszel.
meta_peto :: proc(tables: [][2][2]int, confidence := 0.95) -> (res: Meta_Mh_Result, ok: bool) {
	if len(tables) == 0 || !_valid_confidence(confidence) {return}
	for t in tables {
		for r in t {for v in r {if v < 0 {return}}}
		if t[0][0] + t[0][1] == 0 || t[1][0] + t[1][1] == 0 {return}
	}
	nan := math.nan_f64()
	res.k = len(tables)
	res.cmh, res.cmh_p_value = nan, nan
	res.breslow_day, res.breslow_day_p_value, res.tarone, res.tarone_p_value = nan, nan, nan, nan
	se, sv, sq: _Sum
	kpos := 0
	for t in tables {
		a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
		n1, n2 := a + b, c + d
		n := n1 + n2
		xt, yt := a + c, b + d
		e := (a * d - b * c) / n
		v := xt * yt * (n1 / n) * (n2 / n) / (n - 1) if n > 1 else 0
		_sum_add(&se, e)
		_sum_add(&sv, v)
		if v > 0 {
			kpos += 1
			_sum_add(&sq, e * e / v)
		}
	}
	SV := _sum(sv)
	if SV == 0 {
		res.estimate, res.std_error = nan, nan
	} else {
		res.estimate = _sum(se) / SV
		res.std_error = math.sqrt(1 / SV)
	}
	_mh_finish(&res, confidence)
	res.q_df = f64(kpos - 1)
	if kpos > 1 {
		res.q = max(0, _sum(sq) - _sum(se) * _sum(se) / SV)
		res.q_p_value = chi_squared_sf(Chi_Squared{res.q_df}, res.q)
		res.i2 = max(0, 100 * (res.q - res.q_df) / res.q)
		res.h2 = res.q / res.q_df
	} else {
		res.q, res.q_p_value, res.i2, res.h2 = 0, 1, 0, 1
	}
	return res, true
}

// z test and interval of the pooled estimate
@(private)
_mh_finish :: proc(res: ^Meta_Mh_Result, confidence: f64) {
	res.statistic = res.estimate / res.std_error
	res.p_value = _p_normal(res.statistic, .Two_Sided)
	crit := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	res.ci_low = res.estimate - crit * res.std_error
	res.ci_high = res.estimate + crit * res.std_error
}

// Q of the escalc estimates of the tables with events and non-events
// somewhere (escalc's drop00), around the pooled estimate
@(private)
_mh_heterogeneity_tables :: proc(res: ^Meta_Mh_Result, tables: [][2][2]int, m: Binary_Measure) {
	ys := make([dynamic]f64, 0, len(tables), context.temp_allocator)
	vs := make([dynamic]f64, 0, len(tables), context.temp_allocator)
	defer delete(ys)
	defer delete(vs)
	for t, i in tables {
		if (t[0][0] == 0 && t[1][0] == 0) || (t[0][1] == 0 && t[1][1] == 0) {continue}
		yy, vv, _ := effect_sizes_binary(tables[i:i + 1], m, 0.5, context.temp_allocator)
		append(&ys, yy[0])
		append(&vs, vv[0])
		delete(yy, context.temp_allocator)
		delete(vv, context.temp_allocator)
	}
	_mh_q(res, ys[:], vs[:])
}

@(private)
_mh_q :: proc(res: ^Meta_Mh_Result, ys, vs: []f64) {
	k := len(ys)
	res.q_df = f64(k - 1)
	if k <= 1 {
		res.q, res.q_p_value, res.i2, res.h2 = 0, 1, 0, 1
		return
	}
	q: _Sum
	for y, i in ys {
		d := y - res.estimate
		_sum_add(&q, d * d / vs[i])
	}
	res.q = max(0, _sum(q))
	res.q_p_value = chi_squared_sf(Chi_Squared{res.q_df}, res.q)
	res.i2 = max(0, 100 * (res.q - res.q_df) / res.q)
	res.h2 = res.q / res.q_df
}
