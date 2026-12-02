package stats

import w "../core"
import "core:math"

// Partial correlation (R's ppcor::pcor.test) and tests comparing
// correlations (R's psych::r.test).

// Result of partial_correlation.
Partial_Correlation_Result :: struct {
	coefficient: f64, // the partial correlation of x and y given the covariates
	statistic:   f64, // t = r √(df / (1 - r²))
	df:          f64, // n - 2 - number of covariates
	p_value:     f64,
	ci_low:      f64, // Fisher-z interval with standard error 1/√(n - 3 - covariates),
	ci_high:     f64, // open on one side for a one-sided alternative
}

// Partial correlation of x and y given the covariates (covariates[j] holds
// covariate j for every observation): the correlation of the residuals of
// x and y after least-squares regression on the covariates and a
// constant. With spearman, all variables are replaced by their ranks
// first. The t test on n - 2 - g df (g covariates) is ppcor's pcor.test.
// Greater tests for a positive partial correlation. ok is false for
// slices of different lengths, a non-finite value, collinear covariates,
// fewer than g + 3 observations or a confidence level outside (0, 1).
partial_correlation :: proc(
	x, y: []f64,
	covariates: [][]f64,
	spearman := false,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Partial_Correlation_Result,
	ok: bool,
) {
	n := len(x)
	g := len(covariates)
	if len(y) != n ||
	   n < g + 3 ||
	   !_all_finite(x) ||
	   !_all_finite(y) ||
	   !_valid_confidence(confidence) {return}
	for c in covariates {if len(c) != n || !_all_finite(c) {return}}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	prep :: proc(v: []f64, spearman: bool) -> []f64 {
		if !spearman {return v}
		r := make([]f64, len(v), context.temp_allocator)
		_rank(v, r)
		return r
	}
	xs, ys := prep(x, spearman), prep(y, spearman)
	cols := make([][]f64, g + 1, ta)
	one := make([]f64, n, ta)
	for &v in one {v = 1}
	cols[0] = one
	for c, j in covariates {
		// centred: the constant is a column, and values near 1e6 would
		// otherwise be nearly parallel to it
		v := prep(c, spearman)
		cc := _center(v)
		col := make([]f64, n, ta)
		for i in 0 ..< n {col[i] = _dev(cc, v[i])}
		cols[j + 1] = col
	}
	// residuals of x and y on the columns (x and y centred first: the
	// constant is a column, so nothing changes but precision near 1e6)
	cx, cy := _center(xs), _center(ys)
	xc := make([]f64, n, ta)
	yc := make([]f64, n, ta)
	for i in 0 ..< n {xc[i], yc[i] = _dev(cx, xs[i]), _dev(cy, ys[i])}
	q, _ := _meta_qr(cols, one) or_return
	ex := _meta_resid(q, xc, n, g + 1)
	ey := _meta_resid(q, yc, n, g + 1)
	sxy, sxx, syy: _Sum
	for i in 0 ..< n {
		_sum_add(&sxy, ex[i] * ey[i])
		_sum_add(&sxx, ex[i] * ex[i])
		_sum_add(&syy, ey[i] * ey[i])
	}
	r := _sum(sxy) / math.sqrt(_sum(sxx) * _sum(syy))
	r = clamp(r, -1, 1)
	res.coefficient = r
	res.df = f64(n - 2 - g)
	res.statistic = r * math.sqrt(res.df / ((1 - r) * (1 + r)))
	res.p_value = _p_t(res.statistic, res.df, alternative)
	nan := math.nan_f64()
	res.ci_low, res.ci_high = nan, nan
	if n - 3 - g > 0 {
		z := math.atanh(r)
		se := 1 / math.sqrt(f64(n - 3 - g))
		lo, hi := _ci(z, se, confidence, alternative, _upper_q_normal, nil)
		res.ci_low, res.ci_high = math.tanh(lo), math.tanh(hi)
	}
	return res, true
}

// Test whether two correlations from independent samples differ: Fisher's
// z = (atanh r1 - atanh r2) / √(1/(n1 - 3) + 1/(n2 - 3)) (psych's r.test with
// r12, r34, n and n2, which reports |z|). Greater means r1 > r2. df is 0.
// ok is false for |r| >= 1 or a sample size below 4.
compare_correlations :: proc(
	r1: f64,
	n1: int,
	r2: f64,
	n2: int,
	alternative := Alternative.Two_Sided,
) -> (
	res: Test_Result,
	ok: bool,
) {
	if !(abs(r1) < 1) || !(abs(r2) < 1) || n1 < 4 || n2 < 4 {return}
	res.statistic =
		(math.atanh(r1) - math.atanh(r2)) / math.sqrt(1 / f64(n1 - 3) + 1 / f64(n2 - 3))
	res.p_value = _p_normal(res.statistic, alternative)
	return res, true
}

// Test whether two dependent correlations that share a variable differ,
// r12 against r13 in one sample of n with r23 the correlation of the other
// two variables: Williams' t on n - 3 df (psych's r.test with r12, r13 and
// r23). Greater means r12 > r13. ok is false for |r| >= 1 or n below 4.
compare_dependent_correlations :: proc(
	r12, r13, r23: f64,
	n: int,
	alternative := Alternative.Two_Sided,
) -> (
	res: Test_Result,
	ok: bool,
) {
	if !(abs(r12) < 1) || !(abs(r13) < 1) || !(abs(r23) < 1) || n < 4 {return}
	nf := f64(n)
	det := 1 - r12 * r12 - r23 * r23 - r13 * r13 + 2 * r12 * r23 * r13
	av := (r12 + r13) / 2
	cube := (1 - r23) * (1 - r23) * (1 - r23)
	res.statistic =
		(r12 - r13) *
		math.sqrt((nf - 1) * (1 + r23) / (2 * (nf - 1) / (nf - 3) * det + av * av * cube))
	res.df = nf - 3
	res.p_value = _p_t(res.statistic, res.df, alternative)
	return res, true
}

// Test whether two dependent correlations without a shared variable
// differ, r12 against r34 in one sample of n, given the cross
// correlations r13, r14, r23 and r24: Steiger's z (psych's r.test with all
// six). pooled uses the mean of r12 and r34 in the covariance, as psych's
// default. Greater means r12 > r34. ok is false for |r| >= 1 or n below 4.
compare_dependent_correlations_nonoverlapping :: proc(
	r12, r34, r13, r14, r23, r24: f64,
	n: int,
	pooled := true,
	alternative := Alternative.Two_Sided,
) -> (
	res: Test_Result,
	ok: bool,
) {
	for r in ([6]f64{r12, r34, r13, r14, r23, r24}) {if !(abs(r) < 1) {return}}
	if n < 4 {return}
	c: f64
	if pooled {
		p := (r12 + r34) / 2
		r1234 :=
			0.5 *
			((r13 - p * r23) * (r24 - r23 * p) +
					(r14 - r13 * p) * (r23 - p * r13) +
					(r13 - r14 * p) * (r24 - p * r14) +
					(r14 - p * r24) * (r23 - r24 * p))
		c = r1234 / ((1 - p * p) * (1 - p * p))
	} else {
		r1234 :=
			0.5 *
			((r13 - r12 * r23) * (r24 - r23 * r34) +
					(r14 - r13 * r34) * (r23 - r12 * r13) +
					(r13 - r14 * r34) * (r24 - r12 * r14) +
					(r14 - r12 * r24) * (r23 - r24 * r34))
		c = r1234 / ((1 - r12 * r12) * (1 - r34 * r34))
	}
	res.statistic =
		(math.atanh(r12) - math.atanh(r34)) * math.sqrt(f64(n - 3)) / math.sqrt(2 * (1 - c))
	res.p_value = _p_normal(res.statistic, alternative)
	return res, true
}
