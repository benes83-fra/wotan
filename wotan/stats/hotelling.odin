package stats

import w "../core"
import "core:math"
import "core:mem"

// Hotelling's T² tests on mean vectors, with simultaneous confidence
// intervals for the components.

// Kind of simultaneous confidence intervals for the components of the mean
// (or of the difference of means).
Hotelling_Interval :: enum {
	// from the T² distribution itself: holds jointly for every linear
	// combination of the components, so wide when there are many
	Scheffe,
	// t intervals at level 1 - (1 - confidence) / p each: narrower when only
	// the p components themselves are of interest
	Bonferroni,
}

// Result of a Hotelling T² test. estimate, ci_low and ci_high have one
// entry per variable and are freed with hotelling_destroy.
Hotelling_Result :: struct {
	t2:        f64, // Hotelling's T²
	statistic: f64, // T² scaled to the F distribution
	df1, df2:  f64, // degrees of freedom of the F reference
	p_value:   f64,
	estimate:  []f64, // the mean vector, or the difference of means x - y
	ci_low:    []f64, // simultaneous confidence intervals for the estimate,
	ci_high:   []f64, // jointly at the requested level
}

hotelling_destroy :: proc(r: ^Hotelling_Result, allocator := context.allocator) {
	delete(r.estimate, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	r^ = {}
}

// One-sample Hotelling T² test: is the mean vector of x equal to mu? x[i]
// is observation i (every row the same length p); mu = nil tests the zero
// vector. With the sample mean x̄ and covariance S,
// T² = n (x̄ - mu)' S⁻¹ (x̄ - mu), and (n - p) / (p (n - 1)) T² follows
// F(p, n - p) under the null (statsmodels' test_mvmean). The intervals are
// for the components of the mean (Scheffé's as statsmodels'
// confint_mvmean with simult = true).
//
// Needs more observations than variables and a nonsingular covariance.
hotelling_one_sample :: proc(
	x: [][]f64,
	mu: []f64 = nil,
	confidence := 0.95,
	intervals := Hotelling_Interval.Scheffe,
	allocator := context.allocator,
) -> (
	res: Hotelling_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	n := len(x)
	if n <= p ||
	   (mu != nil && (len(mu) != p || !_all_finite(mu))) ||
	   !_valid_confidence(confidence) {
		return {}, false
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	c := x[0]
	m, s := _mv_moments(x, c, p)
	fn := f64(n)
	d := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {d[j] = (c[j] - (mu[j] if mu != nil else 0)) + m[j]}
	z := make([]f64, p, context.temp_allocator)
	_spd_solve(s, d, z, p) or_return
	t2 := 0.0
	for j in 0 ..< p {t2 += d[j] * z[j]}
	res.t2 = fn * t2
	fp := f64(p)
	res.df1, res.df2 = fp, fn - fp
	res.statistic = (fn - fp) / (fp * (fn - 1)) * res.t2
	res.p_value = fisher_f_sf(Fisher_F{res.df1, res.df2}, res.statistic)

	crit: f64
	switch intervals {
	case .Scheffe:
		crit = math.sqrt(
			fp * (fn - 1) / (fn - fp) * fisher_f_isf(Fisher_F{res.df1, res.df2}, 1 - confidence),
		)
	case .Bonferroni:
		crit = student_t_isf(Student_T{fn - 1}, (1 - confidence) / (2 * fp))
	}
	_hotelling_alloc(&res, p, allocator)
	for j in 0 ..< p {
		res.estimate[j] = c[j] + m[j]
		h := crit * math.sqrt(s[j * p + j] / fn)
		res.ci_low[j], res.ci_high[j] = res.estimate[j] - h, res.estimate[j] + h
	}
	return res, true
}

// Two-sample Hotelling T² test: is mean(x) - mean(y) equal to mu (nil: the
// zero vector)? Rows are observations, all of the same length p.
//
// With equal_cov (the default) the covariances are pooled:
// T² = d' (S_p (1/n1 + 1/n2))⁻¹ d, d the difference of means minus mu,
// and (n1 + n2 - p - 1) / (p (n1 + n2 - 2)) T² follows
// F(p, n1 + n2 - p - 1) (statsmodels' test_mvmean_2indep).
//
// Without it, the covariances may differ (the multivariate Behrens-Fisher
// problem): T² = d' (S1/n1 + S2/n2)⁻¹ d with Krishnamoorthy and Yu's (2004)
// degrees of freedom ν; (ν - p + 1) / (ν p) T² is referred to
// F(p, ν - p + 1). For p = 1 this is Welch's t-test. The Bonferroni
// intervals then use Welch's degrees of freedom for each component.
//
// Needs at least two observations in each sample, a nonsingular
// covariance, and with equal_cov n1 + n2 > p + 1.
hotelling_two_sample :: proc(
	x, y: [][]f64,
	mu: []f64 = nil,
	equal_cov := true,
	confidence := 0.95,
	intervals := Hotelling_Interval.Scheffe,
	allocator := context.allocator,
) -> (
	res: Hotelling_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	py := _mv_columns(y) or_return
	n1, n2 := len(x), len(y)
	if py != p ||
	   n1 < 2 ||
	   n2 < 2 ||
	   !_valid_confidence(confidence) ||
	   (mu != nil && (len(mu) != p || !_all_finite(mu))) {return {}, false}
	if equal_cov && n1 + n2 <= p + 1 {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	// both samples centred on the first row of x, so the difference of
	// means loses nothing to a large common offset
	c := x[0]
	m1, s1 := _mv_moments(x, c, p)
	m2, s2 := _mv_moments(y, c, p)
	f1, f2, fp := f64(n1), f64(n2), f64(p)
	d := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {d[j] = (m1[j] - m2[j]) - (mu[j] if mu != nil else 0)}
	// v: the covariance of the difference of means
	v := make([]f64, p * p, context.temp_allocator)
	if equal_cov {
		ft := f1 + f2 - 2
		for i in 0 ..< p * p {
			v[i] = ((f1 - 1) * s1[i] + (f2 - 1) * s2[i]) / ft * (1 / f1 + 1 / f2)
		}
	} else {
		for i in 0 ..< p * p {
			s1[i] /= f1
			s2[i] /= f2
			v[i] = s1[i] + s2[i]
		}
	}
	z := make([]f64, p, context.temp_allocator)
	_spd_solve(v, d, z, p) or_return
	t2 := 0.0
	for j in 0 ..< p {t2 += d[j] * z[j]}
	res.t2 = t2

	nu: f64 // equal_cov: n1 + n2 - 2
	if equal_cov {
		nu = f1 + f2 - 2
	} else {
		// ν = (p + p²) / Σ_i [tr((V_i V⁻¹)²) + tr(V_i V⁻¹)²] / (n_i - 1)
		b := make([]f64, p * p, context.temp_allocator)
		col := make([]f64, p, context.temp_allocator)
		den := 0.0
		vs := [2][]f64{s1, s2}
		for vi, k in vs {
			// b = V⁻¹ V_i, column by column (V_i is symmetric)
			for j in 0 ..< p {
				_spd_solve(v, vi[j * p:(j + 1) * p], col, p) or_return
				for i in 0 ..< p {b[i * p + j] = col[i]}
			}
			tr, tr2 := 0.0, 0.0
			for i in 0 ..< p {
				tr += b[i * p + i]
				for j in 0 ..< p {tr2 += b[i * p + j] * b[j * p + i]}
			}
			den += (tr2 + tr * tr) / (f1 - 1 if k == 0 else f2 - 1)
		}
		nu = (fp + fp * fp) / den
	}
	res.df1, res.df2 = fp, nu - fp + 1
	if !(res.df2 > 0) {return {}, false}
	res.statistic = res.df2 / (fp * nu) * t2
	res.p_value = fisher_f_sf(Fisher_F{res.df1, res.df2}, res.statistic)

	scheffe := 0.0
	if intervals == .Scheffe {
		scheffe = math.sqrt(
			fp * nu / res.df2 * fisher_f_isf(Fisher_F{res.df1, res.df2}, 1 - confidence),
		)
	}
	q := (1 - confidence) / (2 * fp)
	_hotelling_alloc(&res, p, allocator)
	for j in 0 ..< p {
		res.estimate[j] = m1[j] - m2[j]
		crit := scheffe
		if intervals == .Bonferroni {
			df := nu
			if !equal_cov {
				a, bb := s1[j * p + j], s2[j * p + j]
				df = (a + bb) * (a + bb) / (a * a / (f1 - 1) + bb * bb / (f2 - 1))
			}
			crit = student_t_isf(Student_T{df}, q)
		}
		h := crit * math.sqrt(v[j * p + j])
		res.ci_low[j], res.ci_high[j] = res.estimate[j] - h, res.estimate[j] + h
	}
	return res, true
}

// the number of columns of x: every row the same length, at least one,
// all finite
@(private)
_mv_columns :: proc(x: [][]f64) -> (p: int, ok: bool) {
	if len(x) == 0 {return 0, false}
	p = len(x[0])
	if p == 0 {return 0, false}
	for row in x {if len(row) != p || !_all_finite(row) {return 0, false}}
	return p, true
}

// mean of x - c by column (refined by the mean of the residuals) and the
// sample covariance (divisor n - 1), row-major p x p, temp allocator
@(private)
_mv_moments :: proc(x: [][]f64, c: []f64, p: int) -> (m, s: []f64) {
	n := f64(len(x))
	m = make([]f64, p, context.temp_allocator)
	s = make([]f64, p * p, context.temp_allocator)
	for row in x {for j in 0 ..< p {m[j] += row[j] - c[j]}}
	for j in 0 ..< p {m[j] /= n}
	r := make([]f64, p, context.temp_allocator)
	for row in x {for j in 0 ..< p {r[j] += (row[j] - c[j]) - m[j]}}
	for j in 0 ..< p {m[j] += r[j] / n}
	e := make([]f64, p, context.temp_allocator)
	for row in x {
		for j in 0 ..< p {e[j] = (row[j] - c[j]) - m[j]}
		for i in 0 ..< p {for j in 0 ..= i {s[i * p + j] += e[i] * e[j]}}
	}
	for i in 0 ..< p {
		for j in 0 ..= i {
			s[i * p + j] /= n - 1
			s[j * p + i] = s[i * p + j]
		}
	}
	return
}

@(private = "file")
_hotelling_alloc :: proc(r: ^Hotelling_Result, p: int, allocator: mem.Allocator) {
	r.estimate = make([]f64, p, allocator)
	r.ci_low = make([]f64, p, allocator)
	r.ci_high = make([]f64, p, allocator)
}
