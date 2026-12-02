package stats

import w "../core"
import "core:math"
import "core:slice"

// Rank tests for differences in scale: the Fligner-Killeen test for k
// samples, and the Ansari-Bradley and Mood tests for two (scipy's fligner,
// ansari and mood; R's fligner.test, ansari.test and mood.test).

// Fligner-Killeen test: do k samples have the same spread? Ranks the
// absolute deviations from each sample's centre over all samples, turns
// rank r into the normal score Φ⁻¹(1/2 + r / (2 (N + 1))) and compares the
// mean scores of the samples; chi-squared on k - 1 df. center and
// proportion_to_cut as in levene (Trimmed trims the samples themselves);
// the median, the default, is R's fligner.test. Robust to non-normal data.
// ok is false for fewer than 2 samples, an empty sample, a non-finite value
// or proportion_to_cut outside [0, 0.5).
fligner_killeen :: proc(
	samples: [][]f64,
	center := Levene_Center.Median,
	proportion_to_cut := 0.05,
) -> (
	res: Test_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 || !(proportion_to_cut >= 0 && proportion_to_cut < 0.5) {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	sm := make([][]f64, k, ta)
	n := 0
	for s, i in samples {
		if len(s) == 0 || !_all_finite(s) {return}
		sm[i] = s
		if center == .Trimmed {
			srt := _sorted(s)
			cut := int(proportion_to_cut * f64(len(s)))
			sm[i] = srt[cut:len(s) - cut]
			if len(sm[i]) == 0 {return}
		}
		n += len(sm[i])
	}
	z := make([]f64, n, ta)
	o := 0
	for s in sm {
		c: f64
		switch center {
		case .Median:
			c = _median_sorted(_sorted(s))
		case .Mean, .Trimmed:
			c, _ = _mean_var(s, 0)
		}
		for v in s {z[o] = abs(v - c); o += 1}
	}
	r := make([]f64, n, ta)
	_rank(z, r)
	nf := f64(n)
	a := make([]f64, n, ta)
	// Φ⁻¹(1/2 + r/(2(N+1))) as the upper quantile of (N + 1 - r)/(2(N + 1))
	for v, i in r {a[i] = normal_isf(STANDARD_NORMAL, (nf + 1 - v) / (2 * (nf + 1)))}
	abar, va := _mean_var(a)
	num: _Sum
	o = 0
	for s in sm {
		m: _Sum
		for _ in s {_sum_add(&m, a[o]); o += 1}
		d := _sum(m) / f64(len(s)) - abar
		_sum_add(&num, f64(len(s)) * d * d)
	}
	res.statistic = _sum(num) / va
	res.df = f64(k - 1)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, res.statistic)
	return res, true
}

// Ansari-Bradley test: do x and y have the same scale (given a common
// location)? The statistic AB is the sum over x of the scores
// min(r, N + 1 - r) of the ranks r of all N values; small AB means x is
// more spread out. Greater means x has the larger scale (scipy). Method
// Auto uses the exact null distribution when both samples have fewer than
// 55 values and there are no ties (scipy's rule; R's is 50), otherwise the
// normal approximation, with the variance corrected for ties. The exact
// two-sided p-value is twice the smaller tail, as scipy (R's ansari.test
// splits at the centre of the distribution instead). Exact with ties gives
// ok = false; df is 0. ok is false also for an empty sample or a non-finite
// value.
ansari_bradley :: proc(
	x, y: []f64,
	alternative := Alternative.Two_Sided,
	method := Method.Auto,
) -> (
	res: Test_Result,
	ok: bool,
) {
	n, m := len(x), len(y)
	if n == 0 || m == 0 || !_all_finite(x) || !_all_finite(y) {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	nt := n + m
	all := make([]f64, nt, ta)
	copy(all, x)
	copy(all[n:], y)
	r := make([]f64, nt, ta)
	tie_term := _rank(all, r)
	ties := tie_term != 0
	nf, mf, N := f64(n), f64(m), f64(nt)
	ab, fac: _Sum
	for v, i in r {
		s := min(v, N - v + 1)
		if i < n {_sum_add(&ab, s)}
		_sum_add(&fac, s * s)
	}
	res.statistic = _sum(ab)
	exact := false
	switch method {
	case .Exact:
		if ties {return {}, false}
		exact = true
	case .Asymptotic:
	case .Auto:
		exact = n < 55 && m < 55 && !ties
	}
	if exact {
		lo, hi := _ansari_tails(n, nt, int(math.round(res.statistic)))
		switch alternative {
		case .Greater:
			res.p_value = lo
		case .Less:
			res.p_value = hi
		case .Two_Sided:
			res.p_value = min(1, 2 * min(lo, hi))
		}
		return res, true
	}
	mean, variance: f64
	if nt % 2 == 1 {
		mean = nf * (N + 1) * (N + 1) / (4 * N)
		variance = nf * mf * (N + 1) * (3 + N * N) / (48 * N * N)
		if ties {variance = mf * nf * (16 * N * _sum(fac) - (N + 1) * (N + 1) * (N + 1) * (N + 1)) / (16 * N * N * (N - 1))}
	} else {
		mean = nf * (N + 2) / 4
		variance = mf * nf * (N + 2) * (N - 2) / (48 * (N - 1))
		if ties {variance = mf * nf * (16 * _sum(fac) - N * (N + 2) * (N + 2)) / (16 * N * (N - 1))}
	}
	// small AB means a larger scale of x: z grows with it
	res.p_value = _p_normal((mean - res.statistic) / math.sqrt(variance), alternative)
	return res, true
}

// P(AB <= ab) and P(AB >= ab) under the null without ties: the sum of the
// scores of n positions drawn without replacement from 1..N. Counts by
// dynamic programming over the positions (positive sums only), as
// probabilities at the end.
@(private)
_ansari_tails :: proc(n, nt, ab: int) -> (lo, hi: f64) {
	ta := context.temp_allocator
	maxsum := 0
	{
		sc := make([]int, nt, ta)
		for i in 1 ..= nt {sc[i - 1] = min(i, nt + 1 - i)}
		slice.reverse_sort(sc)
		for i in 0 ..< n {maxsum += sc[i]}
	}
	w := maxsum + 1
	cnt := make([]f64, (n + 1) * w, ta) // cnt[j * w + s]: ways to pick j positions with score sum s
	cnt[0] = 1
	for i in 1 ..= nt {
		s := min(i, nt + 1 - i)
		for j := min(i, n); j >= 1; j -= 1 {
			row, prev := cnt[j * w:(j + 1) * w], cnt[(j - 1) * w:j * w]
			for t := maxsum; t >= s; t -= 1 {row[t] += prev[t - s]}
		}
	}
	last := cnt[n * w:(n + 1) * w]
	total, l, h: _Sum
	for v, t in last {
		_sum_add(&total, v)
		if t <= ab {_sum_add(&l, v)}
		if t >= ab {_sum_add(&h, v)}
	}
	return min(1, _sum(l) / _sum(total)), min(1, _sum(h) / _sum(total))
}

// Mood's test for a difference in scale: M = Σ over x of (r - (N + 1)/2)²
// with the ranks r of all N values, as a z statistic (scipy's mood). With
// ties, each tied value gets the mean of (r - (N + 1)/2)² over the
// positions of its tie block and the variance is Mielke's (scipy; R's
// mood.test uses midranks without correction). Greater means x has the
// larger scale. ok is false for an empty sample, fewer than 3 values in
// all or a non-finite value.
mood_test :: proc(
	x, y: []f64,
	alternative := Alternative.Two_Sided,
) -> (
	res: Test_Result,
	ok: bool,
) {
	n, m := len(x), len(y)
	if n == 0 || m == 0 || n + m < 3 || !_all_finite(x) || !_all_finite(y) {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	nt := n + m
	Item :: struct {
		v:   f64,
		isx: bool,
	}
	items := make([]Item, nt, ta)
	for v, i in x {items[i] = {v, true}}
	for v, i in y {items[n + i] = {v, false}}
	slice.sort_by(items, proc(a, b: Item) -> bool {return a.v < b.v})
	N := f64(nt)
	half := (N + 1) / 2
	t_sum, corr: _Sum
	s_prev := 0
	for i := 0; i < nt; {
		j := i
		for j + 1 < nt && items[j + 1].v == items[i].v {j += 1}
		t := j - i + 1
		ax := 0
		phi: _Sum
		for p in i ..= j {
			d := f64(p + 1) - half
			_sum_add(&phi, d * d)
			if items[p].isx {ax += 1}
		}
		_sum_add(&t_sum, f64(ax) * _sum(phi) / f64(t))
		s := s_prev + t
		tf := f64(t)
		if t > 1 {
			e := N - f64(s) - f64(s_prev)
			_sum_add(&corr, tf * (tf * tf - 1) * (tf * tf - 4 + 15 * e * e))
		}
		s_prev = s
		i = j + 1
	}
	nf, mf := f64(n), f64(m)
	mean := nf * (N * N - 1) / 12
	variance := mf * nf * (N + 1) * (N * N - 4) / 180 - mf * nf / (180 * N * (N - 1)) * _sum(corr)
	res.statistic = (_sum(t_sum) - mean) / math.sqrt(variance)
	res.p_value = _p_normal(res.statistic, alternative)
	return res, true
}
