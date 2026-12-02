package stats

import w "../core"
import "core:math"
import "core:slice"

// More rank and median tests: Mood's median test (scipy's median_test), the
// Brunner-Munzel test (scipy's brunnermunzel, R's lawstat) and the
// Jonckheere-Terpstra test for ordered alternatives (R's clinfun and
// DescTools).

// Where median_test counts values equal to the grand median.
Median_Ties :: enum {
	Below, // with the values below (scipy's default)
	Above,
	Ignore, // leave them out
}

// Result of median_test.
Median_Test_Result :: struct {
	statistic:    f64, // the chi-squared (or power-divergence) statistic of the 2 x k table
	p_value:      f64,
	df:           f64, // k - 1
	grand_median: f64,
}

// Mood's median test: do k samples share a median? Counts the values of
// each sample above and below the median of all values and tests the
// 2 x k table with chi_square_contingency (Yates' correction for two
// samples with `correction`, the statistic chosen by `divergence`), as
// scipy's median_test. ok is false for fewer than 2 samples, an empty
// sample, a non-finite value, or a table with an empty row or column (all
// values on one side of the median, or with ties = Ignore a sample whose
// values all equal it).
median_test :: proc(
	samples: [][]f64,
	ties := Median_Ties.Below,
	correction := true,
	divergence := Divergence.Pearson,
) -> (
	res: Median_Test_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 {return}
	n := 0
	for s in samples {
		if len(s) == 0 || !_all_finite(s) {return}
		n += len(s)
	}
	w.TEMP_GUARD()
	all := make([]f64, n, context.temp_allocator)
	o := 0
	for s in samples {copy(all[o:], s); o += len(s)}
	slice.sort(all)
	med := _median_sorted(all)
	table := make([]f64, 2 * k, context.temp_allocator) // row 0 above, row 1 below
	for s, j in samples {
		above, below, equal := 0, 0, 0
		for v in s {
			if v > med {above += 1} else if v < med {below += 1} else {equal += 1}
		}
		switch ties {
		case .Below:
			below += equal
		case .Above:
			above += equal
		case .Ignore:
		}
		table[j] = f64(above)
		table[k + j] = f64(below)
	}
	r := chi_square_contingency(table, k, correction, divergence) or_return
	return {r.statistic, r.p_value, r.df, med}, true
}

// Result of brunner_munzel_test.
Brunner_Munzel_Result :: struct {
	statistic: f64, // positive when y tends to be larger (as scipy and lawstat)
	p_value:   f64,
	df:        f64, // Welch-type degrees of freedom (NaN-free only when the placements vary)
	estimate:  f64, // P(X < Y) + P(X = Y) / 2
	ci_low:    f64, // interval of the estimate (lawstat's), two-sided at `confidence`
	ci_high:   f64,
}

// Brunner-Munzel test: is P(X < Y) + P(X = Y)/2 equal to 1/2? Unlike the
// Mann-Whitney test it allows the two distributions to differ in spread.
// The statistic uses the placements of each value among the other sample;
// with use_t it is compared with the t distribution on the Welch-type df,
// otherwise with the normal. Greater means x tends to be larger (scipy's
// "greater"). The estimate and its interval are those of R's lawstat. When
// one sample lies entirely above the other the variances are 0 and the
// statistic infinite, with a NaN p-value (as scipy). ok is false for a
// sample with fewer than 2 values, a non-finite value or a confidence
// level outside (0, 1).
brunner_munzel_test :: proc(
	x, y: []f64,
	alternative := Alternative.Two_Sided,
	use_t := true,
	confidence := 0.95,
) -> (
	res: Brunner_Munzel_Result,
	ok: bool,
) {
	n1, n2 := len(x), len(y)
	if n1 < 2 ||
	   n2 < 2 ||
	   !_all_finite(x) ||
	   !_all_finite(y) ||
	   !_valid_confidence(confidence) {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	n := n1 + n2
	all := make([]f64, n, ta)
	copy(all, x)
	copy(all[n1:], y)
	r := make([]f64, n, ta)
	r1 := make([]f64, n1, ta)
	r2 := make([]f64, n2, ta)
	_rank(all, r)
	_rank(x, r1)
	_rank(y, r2)
	f1, f2 := f64(n1), f64(n2)
	m1s, m2s: _Sum
	for i in 0 ..< n1 {_sum_add(&m1s, r[i])}
	for i in 0 ..< n2 {_sum_add(&m2s, r[n1 + i])}
	m1, m2 := _sum(m1s) / f1, _sum(m2s) / f2
	v1s, v2s: _Sum
	for i in 0 ..< n1 {d := r[i] - r1[i] - m1 + (f1 + 1) / 2; _sum_add(&v1s, d * d)}
	for i in 0 ..< n2 {d := r[n1 + i] - r2[i] - m2 + (f2 + 1) / 2; _sum_add(&v2s, d * d)}
	v1, v2 := _sum(v1s) / (f1 - 1), _sum(v2s) / (f2 - 1)
	s := f1 * v1 + f2 * v2
	res.statistic = f1 * f2 * (m2 - m1) / ((f1 + f2) * math.sqrt(s))
	res.df = s * s / ((f1 * v1) * (f1 * v1) / (f1 - 1) + (f2 * v2) * (f2 * v2) / (f2 - 1))
	res.estimate = (m2 - (f2 + 1) / 2) / f1
	// p-values from the lower tail of the statistic for Greater, as scipy
	lower, upper: f64
	if use_t {
		d := Student_T{res.df}
		lower, upper = student_t_cdf(d, res.statistic), student_t_sf(d, res.statistic)
	} else {
		lower, upper =
			normal_cdf(STANDARD_NORMAL, res.statistic), normal_sf(STANDARD_NORMAL, res.statistic)
	}
	switch alternative {
	case .Greater:
		res.p_value = lower
	case .Less:
		res.p_value = upper
	case .Two_Sided:
		res.p_value = min(1, 2 * min(lower, upper))
	}
	crit :=
		student_t_isf(Student_T{res.df}, (1 - confidence) / 2) if use_t else normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	se := math.sqrt(v1 / (f1 * f2 * f2) + v2 / (f2 * f1 * f1))
	res.ci_low, res.ci_high = res.estimate - crit * se, res.estimate + crit * se
	return res, true
}

// Jonckheere-Terpstra test for an ordered alternative: do the samples,
// given in their hypothesised order, tend to increase (Greater) or
// decrease (Less)? The statistic JT counts the pairs of values from
// samples i < j with the value of sample i below that of sample j, ties as
// 1/2 (R's clinfun and DescTools). Method Auto uses the exact null
// distribution without ties for up to 100 values (clinfun's rule),
// otherwise the normal approximation. With ties the normal approximation
// uses the variance corrected for ties (Hollander and Wolfe); clinfun and
// DescTools use the variance without ties, which is larger. Exact with
// ties gives ok = false. df is 0. ok is false also for fewer than 2
// samples, an empty sample or a non-finite value.
jonckheere_terpstra_test :: proc(
	samples: [][]f64,
	alternative := Alternative.Two_Sided,
	method := Method.Auto,
) -> (
	res: Test_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 {return}
	n := 0
	for s in samples {
		if len(s) == 0 || !_all_finite(s) {return}
		n += len(s)
	}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	// JT: for each sample, the pairs with every later sample, from the
	// ranks of the sample within the union of it and the later ones
	jt: _Sum
	mean := 0.0
	for i in 0 ..< k - 1 {
		na := len(samples[i])
		nb := 0
		for j in i + 1 ..< k {nb += len(samples[j])}
		u := make([]f64, na + nb, ta)
		copy(u, samples[i])
		o := na
		for j in i + 1 ..< k {copy(u[o:], samples[j]); o += len(samples[j])}
		rk := make([]f64, na + nb, ta)
		_rank(u, rk)
		rs := 0.0
		for a in 0 ..< na {rs += rk[a]}
		// rs - na (na + 1)/2 counts the pairs with the later value below, ties 1/2
		_sum_add(&jt, f64(na) * f64(nb) - (rs - f64(na) * f64(na + 1) / 2))
		mean += f64(na) * f64(nb) / 2
	}
	res.statistic = _sum(jt)
	// ties among all values
	all := make([]f64, n, ta)
	o := 0
	for s in samples {copy(all[o:], s); o += len(s)}
	slice.sort(all)
	ties := false
	t2, t3, tv: f64 // Σ t(t-1), Σ t(t-1)(t-2), Σ t²(2t+3) over tie groups
	for i := 0; i < n; {
		j := i
		for j + 1 < n && all[j + 1] == all[i] {j += 1}
		t := f64(j - i + 1)
		if t > 1 {ties = true}
		t2 += t * (t - 1)
		t3 += t * (t - 1) * (t - 2)
		tv += t * t * (2 * t + 3)
		i = j + 1
	}
	exact := false
	switch method {
	case .Exact:
		if ties {return {}, false}
		exact = true
	case .Asymptotic:
	case .Auto:
		exact = !ties && n <= 100
	}
	if exact {
		pdf := _jt_pdf(samples)
		// P(JT <= j) and P(JT >= j), j an integer without ties
		jv := int(math.round(res.statistic))
		lo_s, hi_s: _Sum
		for v, i in pdf {
			if i <= jv {_sum_add(&lo_s, v)}
			if i >= jv {_sum_add(&hi_s, v)}
		}
		lo, hi := min(1, _sum(lo_s)), min(1, _sum(hi_s))
		switch alternative {
		case .Greater:
			res.p_value = hi
		case .Less:
			res.p_value = lo
		case .Two_Sided:
			res.p_value = min(1, 2 * min(lo, hi))
		}
		return res, true
	}
	nf := f64(n)
	sn2, sn3, snv: f64
	for s in samples {
		m := f64(len(s))
		sn2 += m * (m - 1)
		sn3 += m * (m - 1) * (m - 2)
		snv += m * m * (2 * m + 3)
	}
	variance :=
		(nf * nf * (2 * nf + 3) - snv - tv) / 72 +
		sn3 * t3 / (36 * nf * (nf - 1) * (nf - 2)) +
		sn2 * t2 / (8 * nf * (nf - 1))
	z := (res.statistic - mean) / math.sqrt(variance)
	res.p_value = _p_normal(z, alternative)
	return res, true
}

// Exact null distribution of JT without ties: the sum over i of the
// Mann-Whitney counts of sample i against the union of the later samples,
// which are independent (van de Wiel). Each Mann-Whitney distribution comes
// from p(m, n, u) = m/(m+n) p(m-1, n, u-n) + n/(m+n) p(m, n-1, u), sums of
// positive terms only. In temp memory.
@(private)
_jt_pdf :: proc(samples: [][]f64) -> []f64 {
	ta := context.temp_allocator
	k := len(samples)
	pdf := make([]f64, 1, ta)
	pdf[0] = 1
	later := 0
	for i := k - 1; i >= 0; i -= 1 {
		m := len(samples[i])
		if later > 0 {
			mw := _mw_pdf(m, later)
			out := make([]f64, len(pdf) + len(mw) - 1, ta)
			for a, ia in pdf {
				if a == 0 {continue}
				for b, ib in mw {out[ia + ib] += a * b}
			}
			pdf = out
		}
		later += m
	}
	return pdf
}

// probabilities of the Mann-Whitney count u = 0..m n under the null
@(private)
_mw_pdf :: proc(m, n: int) -> []f64 {
	ta := context.temp_allocator
	// row[j] holds p(i, j, .) for the current i, j = 0..n
	row := make([][]f64, n + 1, ta)
	for j in 0 ..= n {
		row[j] = make([]f64, 1, ta)
		row[j][0] = 1 // p(0, j, 0) = 1
	}
	for i in 1 ..= m {
		// p(i, 0, .) stays the point mass at 0
		for j in 1 ..= n {
			up := row[j] // p(i-1, j, .)
			left := row[j - 1] // p(i, j-1, .)
			cur := make([]f64, i * j + 1, ta)
			fi, fj := f64(i), f64(j)
			a, b := fi / (fi + fj), fj / (fi + fj)
			for u in 0 ..< len(up) {cur[u + j] += a * up[u]}
			for u in 0 ..< len(left) {cur[u] += b * left[u]}
			row[j] = cur
		}
	}
	return row[n]
}
