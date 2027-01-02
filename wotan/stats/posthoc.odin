package stats

import w "../core"
import "core:math"

// Post-hoc comparisons beyond Tukey's HSD: the Games-Howell test for groups
// with unequal variances, and Dunnett's test of several treatments against
// one control.

// ---------------------------------------------------------------------------
// Games-Howell

// One comparison of the Games-Howell test: group i against group j (i < j).
Games_Howell_Pair :: struct {
	i, j:      int,
	diff:      f64, // mean_i - mean_j
	std_error: f64, // sqrt((s_i²/n_i + s_j²/n_j) / 2), the scale of the studentized range
	df:        f64, // Welch-Satterthwaite degrees of freedom of the pair
	statistic: f64, // |diff| / std_error, studentized range
	p_value:   f64, // adjusted for all k (k - 1) / 2 comparisons
	ci_low:    f64,
	ci_high:   f64, // simultaneous confidence interval of the difference
}

Games_Howell_Result :: struct {
	pairs: []Games_Howell_Pair, // (0,1), (0,2), ..., (1,2), ...
}

// The Games-Howell test: Tukey's comparison of every pair of group means
// without assuming equal variances. Each pair has its own Welch standard
// error and degrees of freedom; p-values and simultaneous confidence
// intervals come from the studentized range for k groups at those degrees
// of freedom (R's rstatix games_howell_test, PMCMRplus gamesHowellTest).
// Needs two groups, two values in every group, and a confidence level in
// (0, 1). A pair of groups that are both constant gives NaN.
games_howell :: proc(
	samples: [][]f64,
	confidence := 0.95,
	allocator := context.allocator,
) -> (
	res: Games_Howell_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 || !_valid_confidence(confidence) {return {}, false}
	for s in samples {
		if len(s) < 2 || !_all_finite(s) {return {}, false}
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	// each mean relative to the group's first value, so that a difference
	// of two close means does not inherit the rounding of a distant shift
	means := make([]f64, k, context.temp_allocator)
	vn := make([]f64, k, context.temp_allocator) // s² / n
	for s, i in samples {
		means[i] = _shifted_mean(s, s[0])
		_, v := _mean_var(s)
		vn[i] = v / f64(len(s))
	}
	res.pairs = make([]Games_Howell_Pair, k * (k - 1) / 2, allocator)
	p := 0
	for i in 0 ..< k {
		for j in i + 1 ..< k {
			e := &res.pairs[p]
			p += 1
			e.i, e.j = i, j
			e.diff = (samples[i][0] - samples[j][0]) + (means[i] - means[j])
			a, b := vn[i], vn[j]
			e.std_error = math.sqrt(0.5 * (a + b))
			e.df =
				(a + b) *
				(a + b) /
				(a * a / f64(len(samples[i]) - 1) + b * b / f64(len(samples[j]) - 1))
			e.statistic = abs(e.diff) / e.std_error
			if !(e.std_error > 0) {
				e.df, e.statistic, e.p_value = math.nan_f64(), math.nan_f64(), math.nan_f64()
				e.ci_low, e.ci_high = math.nan_f64(), math.nan_f64()
				continue
			}
			dist := Studentized_Range{f64(k), e.df}
			e.p_value = studentized_range_sf(dist, e.statistic)
			q := studentized_range_isf(dist, 1 - confidence)
			e.ci_low = e.diff - q * e.std_error
			e.ci_high = e.diff + q * e.std_error
		}
	}
	return res, true
}

games_howell_destroy :: proc(r: ^Games_Howell_Result, allocator := context.allocator) {
	delete(r.pairs, allocator)
	r^ = {}
}

// ---------------------------------------------------------------------------
// Dunnett

// One comparison of Dunnett's test: a treatment group against the control.
Dunnett_Comparison :: struct {
	group:     int, // index of the treatment in samples
	diff:      f64, // mean of the treatment - mean of the control
	std_error: f64, // sqrt(MSE (1/n_i + 1/n_control))
	statistic: f64, // diff / std_error
	p_value:   f64, // adjusted for all comparisons with the control
	ci_low:    f64,
	ci_high:   f64, // simultaneous confidence interval of diff; one-sided alternatives leave one end infinite
}

Dunnett_Result :: struct {
	comparisons: []Dunnett_Comparison, // in the order of the treatment groups
	control:     int,
	df:          f64, // N - k
	mse:         f64, // pooled within-group variance
	critical:    f64, // the multivariate t quantile used for the intervals
}

// Dunnett's test: compares the mean of every group with the mean of the
// control group samples[control], with the pooled variance of all groups
// (as one-way ANOVA). The p-values and simultaneous confidence intervals hold
// for all comparisons together; they come from the multivariate t
// distribution of the statistics, computed by numerical integration to
// about 13 digits (scipy's dunnett and R's multcomp use randomized
// integration). alternative .Greater tests whether treatments have larger
// means than the control. Needs two groups, more values than groups, and a
// confidence level in (0, 1).
dunnett :: proc(
	samples: [][]f64,
	control := 0,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
	allocator := context.allocator,
) -> (
	res: Dunnett_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 || control < 0 || control >= k || !_valid_confidence(confidence) {return {}, false}
	ntot := 0
	for s in samples {
		if len(s) == 0 || !_all_finite(s) {return {}, false}
		ntot += len(s)
	}
	if ntot <= k {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	// each mean relative to the group's first value, as in games_howell
	means := make([]f64, k, context.temp_allocator)
	ssw: _Sum
	for s, i in samples {
		means[i] = _shifted_mean(s, s[0])
		for v in s {
			d := (v - s[0]) - means[i]
			_sum_add(&ssw, d * d)
		}
	}
	res.control = control
	res.df = f64(ntot - k)
	res.mse = _sum(ssw) / res.df
	m := k - 1
	d := _Dunnett {
		lambda = make([dynamic]f64, 0, m, context.temp_allocator),
		mu     = make([dynamic]f64, 0, m, context.temp_allocator),
		count  = make([dynamic]f64, 0, m, context.temp_allocator),
		sizes  = make([dynamic]int, 0, m, context.temp_allocator),
		m      = m,
		df     = res.df,
		two    = alternative == .Two_Sided,
	}
	n0 := f64(len(samples[control]))
	res.comparisons = make([]Dunnett_Comparison, m, allocator)
	p := 0
	for i in 0 ..< k {
		if i == control {continue}
		ni := f64(len(samples[i]))
		_dunnett_add(&d, len(samples[i]), ni, n0)
		e := &res.comparisons[p]
		e.group = i
		e.diff = (samples[i][0] - samples[control][0]) + (means[i] - means[control])
		e.std_error = math.sqrt(res.mse * (1 / ni + 1 / n0))
		e.statistic = e.diff / e.std_error
		p += 1
	}
	if !(res.mse > 0) {
		res.critical = math.nan_f64()
		for &e in res.comparisons {
			e.p_value, e.ci_low, e.ci_high = math.nan_f64(), math.nan_f64(), math.nan_f64()
		}
		return res, true
	}
	res.critical = _dunnett_solve(&d, 1 - confidence)
	for &e in res.comparisons {
		t := e.statistic
		switch alternative {
		case .Two_Sided:
			e.p_value = _dunnett_tail(&d, abs(t), true)
			e.ci_low = e.diff - res.critical * e.std_error
			e.ci_high = e.diff + res.critical * e.std_error
		case .Greater:
			e.p_value = _dunnett_p_one_sided(&d, t)
			e.ci_low = e.diff - res.critical * e.std_error
			e.ci_high = math.inf_f64(1)
		case .Less:
			e.p_value = _dunnett_p_one_sided(&d, -t)
			e.ci_low = math.inf_f64(-1)
			e.ci_high = e.diff + res.critical * e.std_error
		}
	}
	return res, true
}

dunnett_destroy :: proc(r: ^Dunnett_Result, allocator := context.allocator) {
	delete(r.comparisons, allocator)
	r^ = {}
}

// ---------------------------------------------------------------------------
// The multivariate t of Dunnett's statistics. T_i = X_i / s with
// X_i = λ_i Z + μ_i E_i (Z, E_i independent standard normal, λ² + μ² = 1, so
// corr(X_i, X_j) = λ_i λ_j) and s = sqrt(χ²_df / df). Given Z = z and s, the
// X_i are independent, so
//   P(max |T_i| <= t) = E_s ∫ φ(z) Π_i P(|λ_i z + μ_i E| <= t s) dz,
// and the upper tail is the same integral of 1 - Π, computed from logarithms
// so that neither tail cancels.

@(private)
_Dunnett :: struct {
	// the distinct correlations: λ, μ and how many treatments share them
	// (treatments of equal size have equal factors in the product)
	lambda, mu, count: [dynamic]f64,
	sizes:             [dynamic]int,
	m:                 int, // number of comparisons
	df:                f64,
	two:               bool, // max |T_i| (two-sided) or max T_i
}

@(private)
_dunnett_add :: proc(d: ^_Dunnett, size: int, ni, n0: f64) {
	for s, i in d.sizes {
		if s == size {d.count[i] += 1; return}
	}
	append(&d.sizes, size)
	append(&d.lambda, math.sqrt(ni / (ni + n0)))
	append(&d.mu, math.sqrt(n0 / (ni + n0)))
	append(&d.count, 1)
}

@(private)
_Dunnett_Inner :: struct {
	d:     ^_Dunnett,
	w:     f64,
	upper: bool,
}

// ln (Φ(c) - Φ(a)) for a <= c, without cancellation in either tail; width is
// c - a, given by a caller that knows it more exactly than its rounded ends
@(private)
_log_phi_interval :: proc(a, c: f64, width := math.QNAN_F64) -> f64 {
	h := width if !math.is_nan(width) else c - a
	if m := 0.5 * (a + c); h * max(1, abs(m)) < 0.05 {return _log_phi_short(m, h)}
	a, c := a, c
	if a > 0 {a, c = -c, -a} 	// same probability, now a <= 0
	lc := _log_phi(c)
	t := _log_phi(a) - lc
	if t < -0.6931471805599453 {return lc + math.log1p(-math.exp(t))}
	return lc + math.ln(-expm1(t))
}

// ln of the integral of φ over an interval of width h about m, from the Taylor
// series of φ: a difference of Φ would cancel. Relative error below 1e-17 for
// h max(1, |m|) < 0.05.
@(private)
_log_phi_short :: proc(m, h: f64) -> f64 {
	m2, h2 := m * m, h * h
	e := h2 / 24 * (m2 - 1) + h2 * h2 / 1920 * (m2 * (m2 - 6) + 3) + h2 * h2 * h2 / 322560 * (m2 * (m2 * (m2 - 15) + 45) - 15)
	return math.ln(h) - 0.5 * m2 - LOG_SQRT_2PI + math.log1p(e)
}

// Σ_i ln P(condition i holds | z, w), stopping once the sum is below floor
@(private)
_dunnett_log_inside :: proc(d: ^_Dunnett, z, w, floor: f64) -> f64 {
	s := 0.0
	for l, i in d.lambda {
		mu := d.mu[i]
		if d.two {
			a, c := (-w - l * z) / mu, (w - l * z) / mu
			// outside probability Φ(a) + Φ(-c); log1p(-out) loses no digits
			// while the inside probability is not small
			out := normal_cdf(STANDARD_NORMAL, a) + normal_sf(STANDARD_NORMAL, c)
			s += d.count[i] * (math.log1p(-out) if out < 0.875 else _log_phi_interval(a, c))
		} else {
			s += d.count[i] * _log_phi((w - l * z) / mu)
		}
		if s < floor {break}
	}
	return s
}

@(private)
_dunnett_integrand :: proc(data: rawptr, z: f64) -> f64 {
	r := (^_Dunnett_Inner)(data)
	lphi := -0.5 * z * z - 0.9189385332046728
	if r.upper {
		ls := _dunnett_log_inside(r.d, z, r.w, -50) // 1 - e^-50 is 1
		return -math.exp(lphi) * expm1(ls)
	}
	ls := _dunnett_log_inside(r.d, z, r.w, -800 - lphi) // underflows to 0
	return math.exp(lphi + ls)
}

// P(max |X_i| > w) (or max X_i > w) for the normal X_i (upper), or its complement
@(private)
_dunnett_normal_tail :: proc(d: ^_Dunnett, w: f64, upper: bool) -> f64 {
	if d.two && w <= 0 {return 1 if upper else 0}
	data := _Dunnett_Inner{d, w, upper}
	lmax := 0.0
	mmin := 1.0
	for l, i in d.lambda {
		lmax = max(lmax, l)
		mmin = min(mmin, d.mu[i])
	}
	// the integrand is concentrated within 9 of 0 and, in the upper tail, near
	// z = ±λ_i w; it changes on the scale μ_i. Two-sided, it is even in z.
	reach := lmax * abs(w) + 9
	lo := 0.0 if d.two else -reach
	hi := reach
	panels := int(math.ceil((hi - lo) / min(3, 8 * mmin)))
	v := _gk_adapt(_dunnett_integrand, &data, lo, hi, panels)
	return 2 * v if d.two else v
}

@(private)
_Dunnett_Outer :: struct {
	d:     ^_Dunnett,
	t, lc: f64,
	upper: bool,
}

// integrand of the outer integral over u = ln s, as in _sr_log_integrand
@(private)
_dunnett_log_integrand :: proc(o: ^_Dunnett_Outer, u: f64) -> f64 {
	s := math.exp(u)
	r := _dunnett_normal_tail(o.d, o.t * s, o.upper)
	if r <= 0 {return math.inf_f64(-1)}
	x := expm1(2 * u)
	v := log1pmx(x) if abs(x) <= 0.5 else 2 * u - x
	return o.lc + 0.5 * o.d.df * v + math.ln(r)
}

@(private)
_dunnett_outer_integrand :: proc(data: rawptr, u: f64) -> f64 {
	return math.exp(_dunnett_log_integrand((^_Dunnett_Outer)(data), u))
}

// P(max |T_i| > t) or P(max T_i > t) (upper), or the complement
@(private)
_dunnett_tail :: proc(d: ^_Dunnett, t: f64, upper: bool) -> f64 {
	if math.is_nan(t) {return math.nan_f64()}
	if math.is_inf(t) {
		if t > 0 {return 0 if upper else 1}
		return 1 if upper else 0
	}
	if d.two && t <= 0 {return 1 if upper else 0}
	nu := d.df
	if math.is_inf(nu) || nu > 1e15 {return _dunnett_normal_tail(d, t, upper)}
	o := _Dunnett_Outer {
		d     = d,
		t     = t,
		lc    = math.LN2 + 0.5 * math.ln(0.5 * nu) - LOG_SQRT_2PI - _stirlerr(0.5 * nu),
		upper = upper,
	}
	h := 1 / math.sqrt(2 * nu)
	u0 := 0.5 * math.ln(nu / (nu + t * t)) if upper && t > 0 else 0.0
	f0 := _dunnett_log_integrand(&o, u0)
	for dir in ([2]f64{1, -1}) {
		for _ in 0 ..< 400 {
			f1 := _dunnett_log_integrand(&o, u0 + dir * h)
			if !(f1 > f0) {break}
			u0, f0 = u0 + dir * h, f1
		}
	}
	if math.is_inf(f0) {return 0}
	lo, hi := u0, u0
	for _ in 0 ..< 2000 {
		lo -= h
		if _dunnett_log_integrand(&o, lo) < f0 - 40 {break}
	}
	for _ in 0 ..< 2000 {
		hi += h
		if _dunnett_log_integrand(&o, hi) < f0 - 40 {break}
	}
	return min(
		1,
		_gk_adapt(_dunnett_outer_integrand, &o, lo, hi, int(math.ceil((hi - lo) / (8 * h)))),
	)
}

// one-sided p-value P(max T_i >= t), also for t <= 0 where it exceeds 1/2
@(private)
_dunnett_p_one_sided :: proc(d: ^_Dunnett, t: f64) -> f64 {
	// for t < 0 the upper tail is large, and its complement is the accurate one
	if t < 0 {return 1 - _dunnett_tail(d, t, false)}
	return _dunnett_tail(d, t, true)
}

// critical value c with P(max |T_i| > c) = alpha (or max T_i): Illinois
// steps on the logarithm of the tail, as _sr_solve
@(private)
_dunnett_solve :: proc(d: ^_Dunnett, alpha: f64) -> f64 {
	upper := alpha <= 0.5
	p := alpha if upper else 1 - alpha
	lp := math.ln(p)
	g :: proc(d: ^_Dunnett, x, lp: f64, upper: bool) -> f64 {
		r := math.ln(_dunnett_tail(d, x, upper)) - lp
		return r if upper else -r // decreasing in x either way
	}
	// bracket: one comparison alone has the tail alpha at a; Bonferroni's
	// bound has at most alpha at b
	m := f64(d.m)
	tq := Student_T{d.df}
	a := student_t_isf(tq, 0.5 * alpha if d.two else alpha)
	b := student_t_isf(tq, 0.5 * alpha / m if d.two else alpha / m)
	if m == 1 || a == b {return a}
	ga := g(d, a, lp, upper)
	gb := g(d, b, lp, upper)
	if ga <= 0 {return a}
	if gb >= 0 {return b}
	side := 0
	for _ in 0 ..< 200 {
		x := b - gb * (b - a) / (gb - ga)
		if !(x > min(a, b) && x < max(a, b)) {x = 0.5 * (a + b)}
		gx := g(d, x, lp, upper)
		// the tail is accurate to about 1e-13; closer is noise
		if abs(gx) <= 1e-14 {return x}
		if (gx > 0) == (ga > 0) {
			a, ga = x, gx
			if side == -1 {gb *= 0.5}
			side = -1
		} else {
			b, gb = x, gx
			if side == 1 {ga *= 0.5}
			side = 1
		}
		if abs(b - a) <= 4e-16 * max(abs(x), 1e-300) {return x}
	}
	return 0.5 * (a + b)
}
