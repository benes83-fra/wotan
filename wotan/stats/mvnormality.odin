package stats

import w "../core"
import "core:math"

// Tests of multivariate normality (Mardia, Henze-Zirkler, Royston) as in
// R's MVN package, the Shapiro-Francia test, and Bartlett's test of
// sphericity. Data are rows of observations, every row the same length p.

// Result of Mardia's test: the skewness and kurtosis parts.
Mardia_Result :: struct {
	skewness:       f64, // Mardia's b1,p
	skew_statistic: f64, // n b1,p / 6, small-sample corrected below 20 observations
	skew_df:        f64, // p (p + 1) (p + 2) / 6
	skew_p_value:   f64, // chi-squared upper tail
	kurtosis:       f64, // Mardia's b2,p; p (p + 2) under normality
	kurt_statistic: f64, // (b2,p - p (p + 2)) / sqrt(8 p (p + 2) / n)
	kurt_p_value:   f64, // two-sided normal
}

// Mardia's tests of multivariate skewness and kurtosis, as R's MVN::mvn
// (mvn_test = "mardia"): with the covariance S of divisor n and the
// centred rows x_i, d_ij = x_i' S⁻¹ x_j, b1,p = Σ_ij d_ij³ / n² and
// b2,p = Σ_i d_ii² / n. Below 20 observations the skewness statistic is
// multiplied by (p + 1)(n + 1)(n + 3) / (n ((n + 1)(p + 1) - 6)).
//
// Needs more observations than variables and a nonsingular covariance.
mardia :: proc(x: [][]f64) -> (res: Mardia_Result, ok: bool) {
	p := _mv_columns(x) or_return
	n := len(x)
	if n <= p {return {}, false}
	w.TEMP_GUARD()
	y := _mv_whiten(x, p) or_return
	fn, fp := f64(n), f64(p)
	s3, s4: _Sum
	for i in 0 ..< n {
		for j in 0 ..< n {
			d := 0.0
			for k in 0 ..< p {d += y[i * p + k] * y[j * p + k]}
			_sum_add(&s3, d * d * d)
			if i == j {_sum_add(&s4, d * d)}
		}
	}
	res.skewness = _sum(s3) / (fn * fn)
	res.kurtosis = _sum(s4) / fn
	res.skew_df = fp * (fp + 1) * (fp + 2) / 6
	res.skew_statistic = fn * res.skewness / 6
	if n < 20 {
		res.skew_statistic *= (fp + 1) * (fn + 1) * (fn + 3) / (fn * ((fn + 1) * (fp + 1) - 6))
	}
	res.skew_p_value = chi_squared_sf(Chi_Squared{res.skew_df}, res.skew_statistic)
	res.kurt_statistic = (res.kurtosis - fp * (fp + 2)) * math.sqrt(fn / (8 * fp * (fp + 2)))
	res.kurt_p_value = 2 * normal_sf(STANDARD_NORMAL, abs(res.kurt_statistic))
	return res, true
}

// Henze-Zirkler test of multivariate normality, as R's MVN::mvn
// (mvn_test = "hz"): a weighted distance between the empirical and the
// normal characteristic function of the standardised data (covariance of
// divisor n), with smoothing b = ((2p + 1) n / 4)^(1/(p + 4)) / sqrt(2),
// referred to a log-normal with Henze and Zirkler's mean and variance.
// Large values reject. The statistic is in res.statistic; df is 0.
//
// Needs more observations than variables and a nonsingular covariance.
henze_zirkler :: proc(x: [][]f64) -> (res: Test_Result, ok: bool) {
	p := _mv_columns(x) or_return
	n := len(x)
	if n <= p {return {}, false}
	w.TEMP_GUARD()
	y := _mv_whiten(x, p) or_return
	fn, fp := f64(n), f64(p)
	b := math.pow(fn * (2 * fp + 1) / 4, 1 / (fp + 4)) / math.SQRT_TWO
	b2 := b * b
	s1, s2: _Sum
	for i in 0 ..< n {
		dii := 0.0
		for k in 0 ..< p {dii += y[i * p + k] * y[i * p + k]}
		_sum_add(&s2, math.exp(-b2 / (2 * (1 + b2)) * dii))
		_sum_add(&s1, 1) // j = i
		for j in 0 ..< i {
			// squared distance between the standardised rows i and j
			djk := 0.0
			for k in 0 ..< p {
				e := y[i * p + k] - y[j * p + k]
				djk += e * e
			}
			_sum_add(&s1, 2 * math.exp(-b2 / 2 * djk))
		}
	}
	a := 1 + 2 * b2
	hz :=
		fn *
		(_sum(s1) / (fn * fn) -
				2 * math.pow(1 + b2, -fp / 2) * _sum(s2) / fn +
				math.pow(a, -fp / 2))
	b4 := b2 * b2
	b8 := b4 * b4
	wb := (1 + b2) * (1 + 3 * b2)
	mu := 1 - math.pow(a, -fp / 2) * (1 + fp * b2 / a + fp * (fp + 2) * b4 / (2 * a * a))
	si2 :=
		2 * math.pow(1 + 4 * b2, -fp / 2) +
		2 *
			math.pow(a, -fp) *
			(1 + 2 * fp * b4 / (a * a) + 3 * fp * (fp + 2) * b8 / (4 * a * a * a * a)) -
		4 *
			math.pow(wb, -fp / 2) *
			(1 + 3 * fp * b4 / (2 * wb) + fp * (fp + 2) * b8 / (2 * wb * wb))
	pmu := math.ln(math.sqrt(mu * mu * mu * mu / (si2 + mu * mu)))
	psi := math.sqrt(math.ln((si2 + mu * mu) / (mu * mu)))
	res.statistic = hz
	res.p_value = 1 if hz <= 0 else normal_sf(STANDARD_NORMAL, (math.ln(hz) - pmu) / psi)
	return res, true
}

// Royston's test of multivariate normality, as R's MVN::mvn
// (mvn_test = "royston"): each variable's Shapiro-Wilk W (Shapiro-Francia
// when its kurtosis n Σd⁴ / (Σd²)² exceeds 3) is transformed to a normal
// z by Royston's approximation, and H = e Σ Φ⁻¹(Φ(-z_j) / 2)² / p is
// referred to chi-squared on e degrees of freedom, e the equivalent number
// of independent variables from the correlations (e = 1 for one
// variable). res.df holds e.
//
// Needs 4 to 2000 observations, none of the variables constant.
royston :: proc(x: [][]f64) -> (res: Test_Result, ok: bool) {
	p := _mv_columns(x) or_return
	n := len(x)
	if n < 4 || n > 2000 {return {}, false}
	w.TEMP_GUARD()
	fn, fp := f64(n), f64(p)
	col := make([]f64, n, context.temp_allocator)
	z := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {
		for i in 0 ..< n {col[i] = x[i][j]}
		c := _center(col)
		s2, s4 := 0.0, 0.0
		for v in col {
			d := (v - c.c) - c.m
			s2 += d * d
			s4 += d * d * d * d
		}
		if !(s2 > 0) {return {}, false}
		wv: f64
		if fn * s4 / (s2 * s2) > 3 {
			wv = (shapiro_francia(col) or_return).statistic
		} else {
			wv = (shapiro_wilk(col) or_return).statistic
		}
		if n <= 11 {
			g := -2.273 + 0.459 * fn
			m := 0.544 - 0.39978 * fn + 0.025054 * fn * fn - 0.0006714 * fn * fn * fn
			s := math.exp(1.3822 - 0.77857 * fn + 0.062767 * fn * fn - 0.0020322 * fn * fn * fn)
			z[j] = (-math.ln(g - math.ln(1 - wv)) - m) / s
		} else {
			lx := math.ln(fn)
			m := -1.5861 - 0.31082 * lx - 0.083751 * lx * lx + 0.0038915 * lx * lx * lx
			s := math.exp(-0.4803 - 0.082676 * lx + 0.0030302 * lx * lx)
			z[j] = (math.ln(1 - wv) - m) / s
		}
	}
	edf := 1.0
	if p > 1 {
		r := _mv_correlation(x, p)
		ln := math.ln(fn)
		u := 0.715
		v := 0.21364 + 0.015124 * ln * ln - 0.0018034 * ln * ln * ln
		t := 0.0
		for i in 0 ..< p {
			for j in 0 ..< p {
				if i == j {continue}
				c := clamp(r[i * p + j], -1, 1)
				t += math.pow(c, 5) * (1 - u * math.pow(1 - c, u) / v)
			}
		}
		mc := t / (fp * fp - fp)
		edf = fp / (1 + (fp - 1) * mc)
	}
	h := 0.0
	for zj in z {
		q := _std_normal_ppf(normal_sf(STANDARD_NORMAL, zj) / 2)
		h += q * q
	}
	res.statistic = edf * h / fp
	res.df = edf
	res.p_value = chi_squared_sf(Chi_Squared{edf}, res.statistic)
	return res, true
}

// Shapiro-Francia test of normality, as R's nortest::sf.test: W is the
// squared correlation of the sorted values with the normal scores
// Φ⁻¹((i - 3/8) / (n + 1/4)), and log(1 - W) is referred to Royston's
// normal approximation (upper tail). Small W rejects normality. Suited to
// leptokurtic samples, where it has more power than Shapiro-Wilk.
//
// Needs 5 to 5000 values, not all equal.
shapiro_francia :: proc(x: []f64) -> (res: Test_Result, ok: bool) {
	n := len(x)
	if n < 5 || n > 5000 || !_all_finite(x) {return {}, false}
	w.TEMP_GUARD()
	s := _sorted(x)
	fn := f64(n)
	c := _center(s)
	sxy, sxx, syy := 0.0, 0.0, 0.0
	for v, i in s {
		// the scores are symmetric about 0, so their mean is 0
		m := _std_normal_ppf((f64(i + 1) - 0.375) / (fn + 0.25))
		d := (v - c.c) - c.m
		sxy += d * m
		sxx += d * d
		syy += m * m
	}
	if !(sxx > 0) {return {}, false}
	wv := sxy * sxy / (sxx * syy)
	u := math.ln(fn)
	v := math.ln(u)
	mu := -1.2725 + 1.0521 * (v - u)
	sig := 1.0308 - 0.26758 * (v + 2 / u)
	res.statistic = wv
	res.p_value = normal_sf(STANDARD_NORMAL, (math.ln(1 - wv) - mu) / sig)
	return res, true
}

// Bartlett's test of sphericity: are the variables uncorrelated (is the
// correlation matrix the identity)? -(n - 1 - (2p + 5) / 6) ln|R| is
// referred to chi-squared on p (p - 1) / 2 degrees of freedom (as
// statsmodels' test_cov_diagonal and R's psych::cortest.bartlett). Often
// used before a factor analysis, which needs correlated variables.
//
// Needs two variables, more observations than variables and a nonsingular
// correlation matrix.
bartlett_sphericity :: proc(x: [][]f64) -> (res: Test_Result, ok: bool) {
	p := _mv_columns(x) or_return
	n := len(x)
	if p < 2 || n <= p {return {}, false}
	w.TEMP_GUARD()
	r := _mv_correlation(x, p)
	if r == nil {return {}, false}
	ld := _logdet_spd(r, p) or_return
	fp := f64(p)
	res.statistic = -(f64(n) - 1 - (2 * fp + 5) / 6) * ld
	res.df = fp * (fp - 1) / 2
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, res.statistic)
	return res, true
}

// the centred rows standardised by the covariance of divisor n: y = e L⁻ᵀ
// with S = L Lᵀ, so y_i · y_j = e_i' S⁻¹ e_j; n x p row-major, temp
@(private = "file")
_mv_whiten :: proc(x: [][]f64, p: int) -> (y: []f64, ok: bool) {
	n := len(x)
	c := x[0]
	m, s := _mv_moments(x, c, p)
	for i in 0 ..< p * p {s[i] *= f64(n - 1) / f64(n)}
	l := _cholesky(s, p) or_return
	y = make([]f64, n * p, context.temp_allocator)
	for row, i in x {
		for j in 0 ..< p {
			v := (row[j] - c[j]) - m[j]
			for k in 0 ..< j {v -= l[j * p + k] * y[i * p + k]}
			y[i * p + j] = v / l[j * p + j]
		}
	}
	return y, true
}

// the correlation matrix of the columns, p x p row-major, temp; nil if a
// column is constant
@(private = "file")
_mv_correlation :: proc(x: [][]f64, p: int) -> []f64 {
	_, s := _mv_moments(x, x[0], p)
	for i in 0 ..< p {if !(s[i * p + i] > 0) {return nil}}
	r := make([]f64, p * p, context.temp_allocator)
	for i in 0 ..< p {
		for j in 0 ..< p {
			r[i * p + j] = 1 if i == j else s[i * p + j] / math.sqrt(s[i * p + i] * s[j * p + j])
		}
	}
	return r
}
