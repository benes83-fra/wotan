package stats

import w "../core"
import "core:math"
import "core:slice"

// Robust statistics: trimmed means and Yuen's trimmed t-tests, robust
// scale estimators (MAD, Qn, Sn) and M-estimators of location (Huber,
// Tukey's biweight). They follow R: WRS2 for the trimmed tests, robustbase
// for Qn and Sn, MASS for the Huber estimators. ok is false for too few
// values, a non-finite value, or a parameter out of range.

// 1 / Φ⁻¹(3/4): makes the MAD a consistent estimate of the standard
// deviation of normal data (scipy's scale = "normal"; R's mad uses 1.4826)
MAD_NORMAL :: 1.482602218505602

// Mean of x without the lowest and the highest ⌊trim n⌋ values (scipy's
// trim_mean, R's mean(x, trim)). 0 <= trim < 0.5; needs 1 value.
trimmed_mean :: proc(x: []f64, trim := 0.2) -> (mean: f64, ok: bool) {
	if len(x) == 0 || !_all_finite(x) || !(trim >= 0 && trim < 0.5) {return}
	w.TEMP_GUARD()
	return _trimmed_mean_sorted(_sorted(x), trim), true
}

// Winsorized variance: the variance (divisor n - 1) of x with the lowest
// ⌊trim n⌋ values set to the next one up and the highest to the next one
// down (WRS2's winvar). 0 <= trim < 0.5; needs 2 values.
winsorized_variance :: proc(x: []f64, trim := 0.2) -> (variance: f64, ok: bool) {
	if len(x) < 2 || !_all_finite(x) || !(trim >= 0 && trim < 0.5) {return}
	w.TEMP_GUARD()
	_, v := _mean_var(_winsorized(x, trim))
	return v, true
}

// One-sample trimmed t-test: is the trimmed mean equal to mu? The standard
// error is √(winsorized variance) / ((1 - 2 trim) √n), on n - 2⌊trim n⌋ - 1
// degrees of freedom (WRS2's trimci). trim = 0 is the ordinary t-test.
// Needs 2 values left after trimming.
trimmed_t_test_one_sample :: proc(
	x: []f64,
	mu := 0.0,
	trim := 0.2,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Mean_Test_Result,
	ok: bool,
) {
	if !_all_finite(x) || !(trim >= 0 && trim < 0.5) || !_valid_confidence(confidence) {return}
	n := len(x)
	h := n - 2 * int(math.floor(trim * f64(n)))
	if h < 2 {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	tm := _trimmed_mean_sorted(s, trim)
	_, v := _mean_var(_winsorized(x, trim))
	se := math.sqrt(v) / ((1 - 2 * trim) * math.sqrt(f64(n)))
	excess := _shifted_mean(_trim_part(s, trim), mu)
	return _mean_test(tm, excess, se, f64(h - 1), alternative, confidence), true
}

// Paired trimmed t-test (Yuen's test for dependent samples, WRS2's yuend):
// is the trimmed mean of x minus the trimmed mean of y equal to mu? Uses the
// winsorized variances and covariance of the pairs, on h - 1 degrees of
// freedom, h = n - 2⌊trim n⌋. Note that this compares trimmed means, not
// the trimmed mean of the differences.
trimmed_t_test_paired :: proc(
	x, y: []f64,
	mu := 0.0,
	trim := 0.2,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Mean_Test_Result,
	ok: bool,
) {
	if len(x) != len(y) ||
	   !_all_finite(x) ||
	   !_all_finite(y) ||
	   !(trim >= 0 && trim < 0.5) ||
	   !_valid_confidence(confidence) {return}
	n := len(x)
	h := n - 2 * int(math.floor(trim * f64(n)))
	if h < 2 {return}
	w.TEMP_GUARD()
	wx, wy := _winsorized(x, trim), _winsorized(y, trim)
	cx, cy := _center(wx), _center(wy)
	sxx, syy, sxy: _Sum
	for i in 0 ..< n {
		dx, dy := _dev(cx, wx[i]), _dev(cy, wy[i])
		_sum_add(&sxx, dx * dx)
		_sum_add(&syy, dy * dy)
		_sum_add(&sxy, dx * dy)
	}
	hf := f64(h)
	se := math.sqrt((_sum(sxx) + _sum(syy) - 2 * _sum(sxy)) / (hf * (hf - 1)))
	diff := _mean_diff(_trim_part(_sorted(x), trim), _trim_part(_sorted(y), trim))
	return _mean_test(diff, diff - mu, se, hf - 1, alternative, confidence), true
}

// Yuen's two-sample trimmed t-test: is the difference of the trimmed means
// equal to mu? Welch-type, with the winsorized variances (scipy's
// ttest_ind(trim = ...), WRS2's yuen). trim = 0 is Welch's t-test. Needs 2
// values left after trimming in each sample.
trimmed_t_test_two_sample :: proc(
	x, y: []f64,
	mu := 0.0,
	trim := 0.2,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Mean_Test_Result,
	ok: bool,
) {
	if !_all_finite(x) ||
	   !_all_finite(y) ||
	   !(trim >= 0 && trim < 0.5) ||
	   !_valid_confidence(confidence) {
		return
	}
	n1, n2 := len(x), len(y)
	h1 := n1 - 2 * int(math.floor(trim * f64(n1)))
	h2 := n2 - 2 * int(math.floor(trim * f64(n2)))
	if h1 < 2 || h2 < 2 {return}
	w.TEMP_GUARD()
	_, v1 := _mean_var(_winsorized(x, trim))
	_, v2 := _mean_var(_winsorized(y, trim))
	a1, a2 := f64(h1), f64(h2)
	q1 := f64(n1 - 1) * v1 / (a1 * (a1 - 1))
	q2 := f64(n2 - 1) * v2 / (a2 * (a2 - 1))
	df := (q1 + q2) * (q1 + q2) / (q1 * q1 / (a1 - 1) + q2 * q2 / (a2 - 1))
	diff := _mean_diff(_trim_part(_sorted(x), trim), _trim_part(_sorted(y), trim))
	return _mean_test(diff, diff - mu, math.sqrt(q1 + q2), df, alternative, confidence), true
}

// Median absolute deviation from the median, times constant (MAD_NORMAL
// by default; 1 gives the raw MAD, 1.4826 R's mad). Needs 1 value.
mad :: proc(x: []f64, constant := MAD_NORMAL) -> (scale: f64, ok: bool) {
	if len(x) == 0 || !_all_finite(x) {return}
	w.TEMP_GUARD()
	return _mad_sorted(_sorted(x), constant), true
}

// Rousseeuw and Croux's Qn: the k-th smallest of the |x_i - x_j|, i < j,
// with k = C(⌊n/2⌋ + 1, 2), about the first quartile of the distances.
// Efficient (82% at the normal) and robust to half of the data. With
// finite_correction it is R's robustbase Qn(x): times 2.21914 and the
// finite-sample correction; without, times 1 / (√2 Φ⁻¹(5/8)) =
// 2.2191444... (statsmodels' qn_scale). Exact, in O(n log n). Needs 2
// values.
qn_scale :: proc(x: []f64, finite_correction := true) -> (scale: f64, ok: bool) {
	n := len(x)
	if n < 2 || !_all_finite(x) {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	h := n / 2 + 1
	k := h * (h - 1) / 2
	// the smallest t with at least k distances <= t, by bisection over the
	// ordered bit patterns of the non-negative doubles
	count :: proc(s: []f64, t: f64) -> int {
		c, j := 0, 0
		for i in 0 ..< len(s) {
			j = max(j, i + 1)
			for j < len(s) && s[j] - s[i] <= t {j += 1}
			c += j - i - 1
		}
		return c
	}
	lo, hi := u64(0), transmute(u64)(s[n - 1] - s[0])
	for lo < hi {
		mid := lo + (hi - lo) / 2
		if count(s, transmute(f64)mid) >= k {hi = mid} else {lo = mid + 1}
	}
	r := transmute(f64)lo
	if !finite_correction {return r / (math.SQRT_TWO * normal_ppf(STANDARD_NORMAL, 0.625)), true}
	r *= 2.21914
	if n <= 12 {
		@(static, rodata)
		dn := [11]f64 {
			0.399356,
			0.99365,
			0.51321,
			0.84401,
			0.61220,
			0.85877,
			0.66993,
			0.87344,
			0.72014,
			0.88906,
			0.75743,
		}
		return r * dn[n - 2], true
	}
	nf := f64(n)
	c :=
		(1.60188 + (-2.1284 - 5.172 / nf) / nf) if n % 2 == 1 else (3.67561 + (1.9654 + (6.987 - 77 / nf) / nf) / nf)
	return r / (c / nf + 1), true
}

// Rousseeuw and Croux's Sn: the low median over i of the low median over
// j != i of |x_i - x_j|, times 1.1926 (58% efficient at the normal, robust
// to half of the data). With finite_correction, R's robustbase Sn(x);
// without, its Sn(x, finite.corr = FALSE). Exact, in O(n log n). Needs 2
// values.
sn_scale :: proc(x: []f64, finite_correction := true) -> (scale: f64, ok: bool) {
	n := len(x)
	if n < 2 || !_all_finite(x) {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	a := make([]f64, n, context.temp_allocator)
	m := n / 2 // the low median of n - 1 values is the m-th smallest
	for i in 0 ..< n {
		// the m-th smallest of the distances to the left (s[i] - s[i-1], ...)
		// and to the right (s[i+1] - s[i], ...), both ascending
		nl, nr := i, n - 1 - i
		lo, hi := max(0, m - nr), min(m, nl)
		for lo < hi {
			t := (lo + hi) / 2 // t from the left, m - t from the right
			if s[i] - s[i - 1 - t] < s[i + m - t] - s[i] {lo = t + 1} else {hi = t}
		}
		v := math.inf_f64(-1)
		if lo > 0 {v = s[i] - s[i - lo]}
		if m - lo > 0 {v = max(v, s[i + m - lo] - s[i])}
		a[i] = v
	}
	slice.sort(a)
	r := 1.1926 * a[(n + 1) / 2 - 1]
	if !finite_correction {return r, true}
	if n <= 9 {
		@(static, rodata)
		cn := [8]f64{0.743, 1.851, 0.954, 1.351, 0.993, 1.198, 1.005, 1.131}
		return r * cn[n - 2], true
	}
	if n % 2 == 1 {return r * f64(n) / (f64(n) - 0.9), true}
	return r, true
}

// An M-estimate of location, with the scale it used.
M_Estimate :: struct {
	location:  f64,
	scale:     f64,
	converged: bool,
}

// Huber M-estimate of location with a fixed scale: the μ with Σ ψ((x - μ) /
// scale) = 0, ψ(r) = max(-k, min(k, r)) (MASS's huber). scale = 0 uses
// mad(x); MASS uses R's mad, so pass scale = mad(x, 1.4826) to match it.
// Solved exactly: the set of clipped values is iterated until it no longer
// changes. ok is false for k <= 0, a negative scale, or a zero MAD.
huber_location :: proc(x: []f64, k := 1.5, scale := 0.0) -> (res: M_Estimate, ok: bool) {
	if len(x) == 0 || !_all_finite(x) || !(k > 0) || !(scale >= 0) || math.is_inf(scale) {return}
	w.TEMP_GUARD()
	srt := _sorted(x)
	c0 := srt[len(srt) / 2] // subtracted from the data, exactly for values near it
	for &v in srt {v -= c0}
	z := make([]f64, len(x), context.temp_allocator)
	for v, i in x {z[i] = v - c0}
	s := scale if scale > 0 else _mad_sorted(srt, MAD_NORMAL)
	if s == 0 {return}
	res.scale = s
	mu := _median_sorted(srt)
	n := f64(len(x))
	for _ in 0 ..< 500 {
		// μ from the current partition: Σ_inside x + k s (n_high - n_low) = n_inside μ
		lo, hi := mu - k * s, mu + k * s
		inside: _Sum
		n_in, n_lo, n_hi := 0.0, 0.0, 0.0
		for v in z {
			switch {
			case v < lo:
				n_lo += 1
			case v > hi:
				n_hi += 1
			case:
				_sum_add(&inside, v)
				n_in += 1
			}
		}
		next: f64
		if n_in > 0 {
			next = (_sum(inside) + k * s * (n_hi - n_lo)) / n_in
		} else {
			// all clipped: one step of the fixed point mean(clip(x))
			next = mu + k * s * (n_hi - n_lo) / n
		}
		if next == mu || abs(next - mu) <= 1e-15 * max(abs(mu), s) {
			res.location = next + c0
			res.converged = true
			return res, true
		}
		mu = next
	}
	res.location = mu + c0
	return res, true
}

// Huber's proposal 2: location and scale estimated together (MASS's
// hubers), the solution of Σ ψ(r) = 0 and Σ ψ(r)² = (n - 1) β with r = (x -
// μ) / s and β = E ψ(Z)² for standard normal Z, starting from the median and
// the MAD. statsmodels' robust.scale.Huber uses n instead of n - 1. ok is
// false for k <= 0, fewer than 2 values, or a zero MAD.
huber_proposal2 :: proc(x: []f64, k := 1.5) -> (res: M_Estimate, ok: bool) {
	n := len(x)
	if n < 2 || !_all_finite(x) || !(k > 0) {return}
	w.TEMP_GUARD()
	srt := _sorted(x)
	c0 := srt[len(srt) / 2] // subtracted from the data, exactly for values near it
	for &v in srt {v -= c0}
	z := make([]f64, len(x), context.temp_allocator)
	for v, i in x {z[i] = v - c0}
	mu := _median_sorted(srt)
	s := _mad_sorted(srt, MAD_NORMAL)
	if s == 0 {return}
	th := 2 * normal_cdf(STANDARD_NORMAL, k) - 1
	beta := th + k * k * (1 - th) - 2 * k * normal_pdf(STANDARD_NORMAL, k)
	yy := make([]f64, n, context.temp_allocator)
	prev := math.inf_f64(1)
	for _ in 0 ..< 10000 {
		for v, i in z {yy[i] = clamp(v, mu - k * s, mu + k * s)}
		c := _center(yy)
		mu1 := c.c + c.m
		ss: _Sum
		for v in yy {
			d := _dev(c, v)
			_sum_add(&ss, d * d)
		}
		s1 := math.sqrt(_sum(ss) / (f64(n - 1) * beta))
		// converged at 1e-15, or down to rounding noise below 1e-12
		change := max(abs(mu1 - mu) / max(abs(mu), s), abs(s1 - s) / s)
		if change <= 1e-15 || (change <= 1e-12 && change >= prev) {
			return {mu1 + c0, s1, true}, true
		}
		prev = change
		mu, s = mu1, s1
	}
	return {mu + c0, s, false}, true
}

// Tukey's biweight M-estimate of location with a fixed scale: the μ with Σ
// ψ((x - μ) / scale) = 0, ψ(r) = r (1 - (r/c)²)² for |r| < c and 0 beyond,
// found by iteratively reweighted means from the median. c = 4.685 gives 95%
// efficiency at the normal. scale = 0 uses mad(x). Values farther than c
// scales from the estimate get no weight. ok is false for c <= 0, a negative
// scale, or a zero MAD.
tukey_biweight_location :: proc(
	x: []f64,
	c := 4.685,
	scale := 0.0,
) -> (
	res: M_Estimate,
	ok: bool,
) {
	if len(x) == 0 || !_all_finite(x) || !(c > 0) || !(scale >= 0) || math.is_inf(scale) {return}
	w.TEMP_GUARD()
	srt := _sorted(x)
	c0 := srt[len(srt) / 2] // subtracted from the data, exactly for values near it
	for &v in srt {v -= c0}
	z := make([]f64, len(x), context.temp_allocator)
	for v, i in x {z[i] = v - c0}
	s := scale if scale > 0 else _mad_sorted(srt, MAD_NORMAL)
	if s == 0 {return}
	res.scale = s
	mu := _median_sorted(srt)
	prev := math.inf_f64(1)
	for _ in 0 ..< 1000 {
		sw, swx: _Sum
		for v in z {
			r := (v - mu) / (c * s)
			if abs(r) >= 1 {continue}
			wt := (1 - r * r) * (1 - r * r)
			_sum_add(&sw, wt)
			_sum_add(&swx, wt * (v - mu))
		}
		if _sum(sw) == 0 {break}
		step := _sum(swx) / _sum(sw)
		mu += step
		change := abs(step) / max(abs(mu), s)
		if change <= 1e-15 || (change <= 1e-12 && change >= prev) {
			res.location = mu + c0
			res.converged = true
			return res, true
		}
		prev = change
	}
	res.location = mu + c0
	return res, true
}

// mean of a sorted slice without the ⌊trim n⌋ lowest and highest values
@(private)
_trimmed_mean_sorted :: proc(s: []f64, trim: f64) -> f64 {
	c := _center(_trim_part(s, trim))
	return c.c + c.m
}

// a sorted slice without the ⌊trim n⌋ lowest and highest values
@(private)
_trim_part :: proc(s: []f64, trim: f64) -> []f64 {
	g := int(math.floor(trim * f64(len(s))))
	return s[g:len(s) - g]
}

// x winsorized at ⌊trim n⌋ from each end, in the original order (temp allocator)
@(private)
_winsorized :: proc(x: []f64, trim: f64) -> []f64 {
	n := len(x)
	s := _sorted(x)
	g := int(math.floor(trim * f64(n)))
	lo, hi := s[g], s[n - 1 - g]
	out := make([]f64, n, context.temp_allocator)
	for v, i in x {out[i] = clamp(v, lo, hi)}
	return out
}

@(private)
_mad_sorted :: proc(s: []f64, constant: f64) -> f64 {
	med := _median_sorted(s)
	d := make([]f64, len(s), context.temp_allocator)
	for v, i in s {d[i] = abs(v - med)}
	slice.sort(d)
	return constant * _median_sorted(d)
}
