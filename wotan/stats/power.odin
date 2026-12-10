package stats

import "core:math"

// Power analysis, as statsmodels.stats.power: the power of a test (the
// probability that it rejects the null hypothesis at level alpha when the
// true effect has a given size), and the sample size, effect size or alpha
// that gives a wanted power.
//
// power_<test>(...) returns the power, NaN for invalid arguments.
// solve_power_<test>(...) takes the same quantities as named arguments and
// solves for the one left out: leave exactly one of effect_size, nobs (or
// nobs1, df_denom), alpha and power at NaN (the default of all but alpha) and
// it returns that one, with ok = false when the arguments are invalid or no
// value gives the wanted power. Sample sizes come out as real numbers; round
// them up.
//
//     n, ok := stats.solve_power_t_two_sample(effect_size = 0.5, power = 0.8) // 63.77 per group
//
// Effect sizes are Cohen's standardised ones: d (difference of means over
// the standard deviation) for t and z tests, h for two proportions (see
// cohen_h), f for ANOVA and F tests, w for chi-squared goodness of fit. For
// one-sided alternatives the sign of d matters: Greater needs d > 0, Less
// d < 0 to have power above alpha, and solving for d gives a value of that
// sign.

// ---------------------------------------------------------------------------
// Power

// one-sample or paired t test with nobs observations (pairs), d = (mean -
// mu0) / sd (of the differences for pairs); df = nobs - 1
power_t_one_sample :: proc(
	effect_size, nobs: f64,
	alpha := 0.05,
	alternative := Alternative.Two_Sided,
) -> f64 {
	return _power_eval(
		_Power_Spec{test = .T_One, alternative = alternative},
		effect_size,
		nobs,
		alpha,
	)
}

// two-sample t test with pooled variance: nobs1 in the first group and
// nobs2 = ratio · nobs1 in the second, d = (mean1 - mean2) / sd;
// df = nobs1 + nobs2 - 2
power_t_two_sample :: proc(
	effect_size, nobs1: f64,
	alpha := 0.05,
	ratio := 1.0,
	alternative := Alternative.Two_Sided,
) -> f64 {
	spec := _Power_Spec {
		test        = .T_Two,
		alternative = alternative,
		ratio       = ratio,
	}
	return _power_eval(spec, effect_size, nobs1, alpha)
}

// one-sample z test (known standard deviation) with nobs observations
power_z_one_sample :: proc(
	effect_size, nobs: f64,
	alpha := 0.05,
	alternative := Alternative.Two_Sided,
) -> f64 {
	return _power_eval(
		_Power_Spec{test = .Z_One, alternative = alternative},
		effect_size,
		nobs,
		alpha,
	)
}

// two-sample z test: nobs1 and nobs2 = ratio · nobs1 observations. With
// effect_size = cohen_h(p1, p2) this is the power of the test of two
// proportions (statsmodels' NormalIndPower)
power_z_two_sample :: proc(
	effect_size, nobs1: f64,
	alpha := 0.05,
	ratio := 1.0,
	alternative := Alternative.Two_Sided,
) -> f64 {
	spec := _Power_Spec {
		test        = .Z_Two,
		alternative = alternative,
		ratio       = ratio,
	}
	return _power_eval(spec, effect_size, nobs1, alpha)
}

// one-way ANOVA F test of k_groups equal-sized groups with nobs observations
// in total, Cohen's f = sd of the group means / sd within groups;
// noncentrality f² nobs
power_anova :: proc(effect_size, nobs: f64, alpha := 0.05, k_groups := 2.0) -> f64 {
	return _power_eval(_Power_Spec{test = .Anova, k = k_groups}, effect_size, nobs, alpha)
}

// chi-squared goodness-of-fit test over n_bins cells with nobs observations,
// Cohen's w (see cohen_w); df = n_bins - 1 - ddof, noncentrality w² nobs
power_chi2_gof :: proc(effect_size, nobs: f64, alpha := 0.05, n_bins := 2.0, ddof := 0.0) -> f64 {
	spec := _Power_Spec {
		test = .Chi2_Gof,
		k    = n_bins,
		ddof = ddof,
	}
	return _power_eval(spec, effect_size, nobs, alpha)
}

// F test of df_num restrictions with df_denom residual degrees of freedom
// (in regression: df_num tested coefficients, df_denom = n - number of
// coefficients), Cohen's f (f² = R² change / (1 - R²)); noncentrality
// f² (df_num + df_denom + ncc), with ncc = 1 as R's pwr.f2.test
power_f_test :: proc(effect_size, df_num, df_denom: f64, alpha := 0.05, ncc := 1.0) -> f64 {
	spec := _Power_Spec {
		test   = .F_Test,
		df_num = df_num,
		ncc    = ncc,
	}
	return _power_eval(spec, effect_size, df_denom, alpha)
}

// ---------------------------------------------------------------------------
// Solving for the quantity left at NaN

solve_power_t_one_sample :: proc(
	effect_size := math.QNAN_F64,
	nobs := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	alternative := Alternative.Two_Sided,
) -> (
	value: f64,
	ok: bool,
) {
	return _power_solve(
		_Power_Spec{test = .T_One, alternative = alternative},
		effect_size,
		nobs,
		alpha,
		power,
	)
}

solve_power_t_two_sample :: proc(
	effect_size := math.QNAN_F64,
	nobs1 := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	ratio := 1.0,
	alternative := Alternative.Two_Sided,
) -> (
	value: f64,
	ok: bool,
) {
	spec := _Power_Spec {
		test        = .T_Two,
		alternative = alternative,
		ratio       = ratio,
	}
	return _power_solve(spec, effect_size, nobs1, alpha, power)
}

solve_power_z_one_sample :: proc(
	effect_size := math.QNAN_F64,
	nobs := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	alternative := Alternative.Two_Sided,
) -> (
	value: f64,
	ok: bool,
) {
	return _power_solve(
		_Power_Spec{test = .Z_One, alternative = alternative},
		effect_size,
		nobs,
		alpha,
		power,
	)
}

solve_power_z_two_sample :: proc(
	effect_size := math.QNAN_F64,
	nobs1 := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	ratio := 1.0,
	alternative := Alternative.Two_Sided,
) -> (
	value: f64,
	ok: bool,
) {
	spec := _Power_Spec {
		test        = .Z_Two,
		alternative = alternative,
		ratio       = ratio,
	}
	return _power_solve(spec, effect_size, nobs1, alpha, power)
}

solve_power_anova :: proc(
	effect_size := math.QNAN_F64,
	nobs := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	k_groups := 2.0,
) -> (
	value: f64,
	ok: bool,
) {
	return _power_solve(_Power_Spec{test = .Anova, k = k_groups}, effect_size, nobs, alpha, power)
}

solve_power_chi2_gof :: proc(
	effect_size := math.QNAN_F64,
	nobs := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	n_bins := 2.0,
	ddof := 0.0,
) -> (
	value: f64,
	ok: bool,
) {
	spec := _Power_Spec {
		test = .Chi2_Gof,
		k    = n_bins,
		ddof = ddof,
	}
	return _power_solve(spec, effect_size, nobs, alpha, power)
}

// solves for effect_size, df_denom, alpha or power; df_num is given
solve_power_f_test :: proc(
	df_num: f64,
	effect_size := math.QNAN_F64,
	df_denom := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	ncc := 1.0,
) -> (
	value: f64,
	ok: bool,
) {
	spec := _Power_Spec {
		test   = .F_Test,
		df_num = df_num,
		ncc    = ncc,
	}
	return _power_solve(spec, effect_size, df_denom, alpha, power)
}

// ---------------------------------------------------------------------------
// The log-rank test

// The approximation behind the power of the log-rank test.
Logrank_Power_Method :: enum {
	// the log-rank statistic is normal with mean log(HR) √(d p (1 - p)):
	// d = (z_α + z_β)² / (p (1 - p) log² HR) events (gsDesign's nEvents)
	Schoenfeld,
	// mean √d √φ (HR - 1) / (1 + φ HR) with φ = p / (1 - p):
	// d = (z_α + z_β)² (1 + φ HR)² / (φ (HR - 1)²) (lifelines' power_under_cph)
	Freedman,
}

// Power of the log-rank test (two groups) with `events` events in total
// when the hazard ratio of group 1 against group 0 is hazard_ratio and a
// share `allocation` of the subjects is in group 1. Power depends on the
// number of events, not of subjects: a trial needs events / P(event)
// subjects. Greater is the alternative HR > 1, Less HR < 1. NaN for invalid
// arguments.
power_logrank :: proc(
	hazard_ratio, events: f64,
	alpha := 0.05,
	allocation := 0.5,
	method := Logrank_Power_Method.Schoenfeld,
	alternative := Alternative.Two_Sided,
) -> f64 {
	es := _logrank_effect(hazard_ratio, allocation, method)
	if math.is_nan(es) {return math.nan_f64()}
	return _power_eval(_Power_Spec{test = .Z_One, alternative = alternative}, es, events, alpha)
}

// Solves for the one of hazard_ratio, events, alpha and power left at NaN
// (see the head of this file). Solved for the hazard ratio, it returns the
// ratio below 1 for Two_Sided and Less, above 1 for Greater; with Schoenfeld's
// method and Two_Sided its reciprocal has the same power. ok = false when no
// hazard ratio reaches the power (Freedman's mean is bounded).
//
//     d, _ := stats.solve_power_logrank(hazard_ratio = 0.75, power = 0.8)   // 379.4 events
solve_power_logrank :: proc(
	hazard_ratio := math.QNAN_F64,
	events := math.QNAN_F64,
	alpha := 0.05,
	power := math.QNAN_F64,
	allocation := 0.5,
	method := Logrank_Power_Method.Schoenfeld,
	alternative := Alternative.Two_Sided,
) -> (
	value: f64,
	ok: bool,
) {
	if !(allocation > 0 && allocation < 1) {return}
	es := math.QNAN_F64
	if !math.is_nan(hazard_ratio) {
		es = _logrank_effect(hazard_ratio, allocation, method)
		if math.is_nan(es) {return}
	}
	spec := _Power_Spec {
		test        = .Z_One,
		alternative = alternative,
	}
	value = _power_solve(spec, es, events, alpha, power) or_return
	if !math.is_nan(hazard_ratio) {return value, true}
	// the effect found: two-sided power depends on |effect|, take the side below 1
	e := value
	if alternative == .Two_Sided {e = -abs(e)}
	p := allocation
	switch method {
	case .Schoenfeld:
		return math.exp(e / math.sqrt(p * (1 - p))), true
	case .Freedman:
		// e (1 + φ HR) = √φ (HR - 1)  =>  HR = (√φ + e) / (√φ - e φ)
		phi := p / (1 - p)
		sp := math.sqrt(phi)
		num, den := sp + e, sp - e * phi
		if !(num > 0 && den > 0) {return 0, false}
		return num / den, true
	}
	return 0, false
}

// the standardised mean of the log-rank statistic per √event; NaN for
// invalid arguments
@(private)
_logrank_effect :: proc(hr, p: f64, method: Logrank_Power_Method) -> f64 {
	if !(hr > 0) || math.is_inf(hr) || !(p > 0 && p < 1) {return math.nan_f64()}
	switch method {
	case .Schoenfeld:
		return math.ln(hr) * math.sqrt(p * (1 - p))
	case .Freedman:
		phi := p / (1 - p)
		return math.sqrt(phi) * (hr - 1) / (1 + phi * hr)
	}
	return math.nan_f64()
}

// ---------------------------------------------------------------------------
// Effect sizes

// Cohen's h for two proportions: 2 asin(sqrt(p1)) - 2 asin(sqrt(p2))
// (statsmodels' proportion_effectsize); NaN outside [0, 1]
cohen_h :: proc(p1, p2: f64) -> f64 {
	if !(p1 >= 0 && p1 <= 1 && p2 >= 0 && p2 <= 1) {return math.nan_f64()}
	return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))
}

// Cohen's d of two samples: the difference of the means over the pooled
// standard deviation. ok = false for fewer than 2 values in either sample
// with fewer than 3 in all, or a non-finite value
cohen_d :: proc(x, y: []f64) -> (d: f64, ok: bool) {
	nx, ny := len(x), len(y)
	if nx < 1 || ny < 1 || nx + ny < 3 || !_all_finite(x) || !_all_finite(y) {return}
	mx, vx := _mean_var(x)
	my, vy := _mean_var(y)
	ss := 0.0
	if nx > 1 {ss += f64(nx - 1) * vx}
	if ny > 1 {ss += f64(ny - 1) * vy}
	return _mean_diff(x, y) / math.sqrt(ss / f64(nx + ny - 2)), true
}

// Cohen's d of one sample (or of paired differences): (mean - mu) / sd
cohen_d_one_sample :: proc(x: []f64, mu := 0.0) -> (d: f64, ok: bool) {
	if len(x) < 2 || !_all_finite(x) || math.is_nan(mu) || math.is_inf(mu) {return}
	c := _center(x)
	_, v := _mean_var(x)
	return (c.m + (c.c - mu)) / math.sqrt(v), true
}

// Cohen's f from the proportion of variance explained, η² (or partial η²):
// sqrt(η² / (1 - η²)); NaN outside [0, 1]
cohen_f :: proc(eta_squared: f64) -> f64 {
	if !(eta_squared >= 0 && eta_squared <= 1) {return math.nan_f64()}
	return math.sqrt(eta_squared / (1 - eta_squared))
}

// Cohen's w of a goodness-of-fit test: sqrt(Σ (p1 - p0)² / p0) with the
// cell probabilities under the null (p0) and the alternative (p1), each
// normalised to add up to 1 (statsmodels' chisquare_effectsize). ok = false
// for different lengths, fewer than 2 cells, a negative or non-finite value,
// or a zero p0
cohen_w :: proc(p0, p1: []f64) -> (w: f64, ok: bool) {
	if len(p0) != len(p1) || len(p0) < 2 || !_all_finite(p0) || !_all_finite(p1) {return}
	s0, s1: _Sum
	for v, i in p0 {
		if !(v > 0) || p1[i] < 0 {return}
		_sum_add(&s0, v)
		_sum_add(&s1, p1[i])
	}
	t0, t1 := _sum(s0), _sum(s1)
	if !(t1 > 0) {return}
	acc: _Sum
	for v, i in p0 {
		a, b := v / t0, p1[i] / t1
		_sum_add(&acc, (b - a) * (b - a) / a)
	}
	return math.sqrt(_sum(acc)), true
}

// ---------------------------------------------------------------------------
// Internals

@(private)
_Power_Test :: enum {
	T_One,
	T_Two,
	Z_One,
	Z_Two,
	Anova,
	Chi2_Gof,
	F_Test,
}

@(private)
_Power_Spec :: struct {
	test:        _Power_Test,
	alternative: Alternative,
	ratio:       f64, // T_Two, Z_Two
	k:           f64, // groups (Anova) or bins (Chi2_Gof)
	ddof:        f64, // Chi2_Gof
	df_num, ncc: f64, // F_Test
}

// the smallest valid n (exclusive) of the test: df > 0 or nobs > 0
@(private)
_power_n_min :: proc(s: _Power_Spec) -> f64 {
	switch s.test {
	case .T_One:
		return 1
	case .T_Two:
		return 2 / (1 + s.ratio)
	case .Anova:
		return s.k
	case .Z_One, .Z_Two, .Chi2_Gof, .F_Test:
		return 0
	}
	return 0
}

@(private)
_power_spec_ok :: proc(s: _Power_Spec) -> bool {
	switch s.test {
	case .T_Two, .Z_Two:
		return s.ratio > 0 && !math.is_inf(s.ratio)
	case .Anova:
		return s.k > 1 && !math.is_inf(s.k)
	case .Chi2_Gof:
		return s.k - 1 - s.ddof > 0 && !math.is_inf(s.k) && !math.is_nan(s.ddof)
	case .F_Test:
		return s.df_num > 0 && !math.is_inf(s.df_num) && s.ncc >= 0 && !math.is_inf(s.ncc)
	case .T_One, .Z_One:
		return true
	}
	return false
}

// the power; NaN for invalid arguments
@(private)
_power_eval :: proc(s: _Power_Spec, es, n, alpha: f64) -> f64 {
	if !_power_spec_ok(s) ||
	   math.is_nan(es) ||
	   math.is_inf(es) ||
	   !(n > _power_n_min(s)) ||
	   math.is_inf(n) ||
	   !(alpha > 0 && alpha < 1) {
		return math.nan_f64()
	}
	switch s.test {
	case .T_One, .T_Two, .Z_One, .Z_Two:
		// the noncentrality d sqrt(n_eff), with 1 / n_eff = 1 / n1 + 1 / n2
		neff, df := n, n - 1
		if s.test == .T_Two || s.test == .Z_Two {
			n2 := s.ratio * n
			neff = n * n2 / (n + n2)
			df = n + n2 - 2
		}
		nc := es * math.sqrt(neff)
		z := s.test == .Z_One || s.test == .Z_Two
		a := 0.5 * alpha if s.alternative == .Two_Sided else alpha
		pw := 0.0
		if s.alternative != .Less {
			if z {
				pw = normal_sf(STANDARD_NORMAL, normal_isf(STANDARD_NORMAL, a) - nc)
			} else {
				pw = noncentral_t_sf(Noncentral_T{df, nc}, student_t_isf(Student_T{df}, a))
			}
		}
		if s.alternative != .Greater {
			if z {
				pw += normal_cdf(STANDARD_NORMAL, normal_ppf(STANDARD_NORMAL, a) - nc)
			} else {
				pw += noncentral_t_cdf(Noncentral_T{df, nc}, student_t_ppf(Student_T{df}, a))
			}
		}
		return pw
	case .Anova:
		d := Noncentral_F{s.k - 1, n - s.k, es * es * n}
		return noncentral_f_sf(d, fisher_f_isf(Fisher_F{d.d1, d.d2}, alpha))
	case .Chi2_Gof:
		df := s.k - 1 - s.ddof
		return noncentral_chi_squared_sf(
			Noncentral_Chi_Squared{df, es * es * n},
			chi_squared_isf(Chi_Squared{df}, alpha),
		)
	case .F_Test:
		d := Noncentral_F{s.df_num, n, es * es * (s.df_num + n + s.ncc)}
		return noncentral_f_sf(d, fisher_f_isf(Fisher_F{d.d1, d.d2}, alpha))
	}
	return math.nan_f64()
}

@(private)
_Power_Unknown :: enum {
	Effect,
	N,
	Alpha,
}

@(private)
_Power_Problem :: struct {
	spec:             _Power_Spec,
	es, n, alpha, pw: f64,
	unknown:          _Power_Unknown,
	sign:             f64, // Effect: the sign of the effect size
}

// power at x (in the variable of the unknown) minus the target
@(private)
_power_gap :: proc(p: ^_Power_Problem, x: f64) -> f64 {
	es, n, alpha := p.es, p.n, p.alpha
	switch p.unknown {
	case .Effect:
		es = p.sign * x
	case .N:
		n = x
	case .Alpha:
		alpha = math.exp(x) // solved in log(alpha), which spans many decades
	}
	return _power_eval(p.spec, es, n, alpha) - p.pw
}

@(private)
_power_solve :: proc(s: _Power_Spec, es, n, alpha, pw: f64) -> (value: f64, ok: bool) {
	unknown := 0
	for v in ([4]f64{es, n, alpha, pw}) {if math.is_nan(v) {unknown += 1}}
	if unknown != 1 || !_power_spec_ok(s) {return}
	if math.is_nan(pw) {
		value = _power_eval(s, es, n, alpha)
		return value, !math.is_nan(value)
	}
	if !(pw > 0 && pw < 1) {return}
	if !math.is_nan(es) && math.is_inf(es) {return}
	if !math.is_nan(n) && (!(n > _power_n_min(s)) || math.is_inf(n)) {return}
	if !math.is_nan(alpha) && !(alpha > 0 && alpha < 1) {return}
	p := _Power_Problem {
		spec  = s,
		es    = es,
		n     = n,
		alpha = alpha,
		pw    = pw,
	}
	lo, hi: f64
	switch {
	case math.is_nan(es):
		// power grows with |d| in the direction of the alternative
		p.unknown = .Effect
		p.sign = -1 if s.alternative == .Less else 1
		lo, hi = 0, 1
		if !(_power_gap(&p, lo) < 0) {return}
		for _power_gap(&p, hi) < 0 {
			lo = hi
			hi *= 2
			if hi > 1e12 {return}
		}
	case math.is_nan(n):
		p.unknown = .N
		nmin := _power_n_min(s)
		lo, hi = nmin, max(2 * nmin, nmin + 2)
		for _power_gap(&p, hi) < 0 {
			lo = hi
			hi *= 2
			if hi > 1e15 {return}
		}
		if lo == nmin {
			// move the lower end off the excluded minimum
			found := false
			for _ in 0 ..< 1100 {
				m := nmin + 0.5 * (hi - nmin)
				if !(m > nmin) {break}
				if _power_gap(&p, m) < 0 {lo = m; found = true; break}
				hi = m
			}
			if !found {return}
		}
	case:
		p.unknown = .Alpha
		lo, hi = math.ln(1e-300), math.log1p(-1e-16)
		if !(_power_gap(&p, lo) < 0) || !(_power_gap(&p, hi) > 0) {return}
	}
	x := _brent(&p, lo, hi)
	if math.is_nan(x) {return}
	switch p.unknown {
	case .Effect:
		return p.sign * x, true
	case .N:
		return x, true
	case .Alpha:
		return math.exp(x), true
	}
	return
}

// Brent's method for the root of the increasing _power_gap in [a, b],
// gap(a) < 0 < gap(b), to a relative width of 4e-16
@(private)
_brent :: proc(p: ^_Power_Problem, a_in, b_in: f64) -> f64 {
	a, b := a_in, b_in
	fa, fb := _power_gap(p, a), _power_gap(p, b)
	if math.is_nan(fa) || math.is_nan(fb) {return math.nan_f64()}
	c, fc := a, fa
	d := b - a
	e := d
	for _ in 0 ..< 300 {
		if (fb > 0) == (fc > 0) {
			c, fc = a, fa
			d = b - a
			e = d
		}
		if abs(fc) < abs(fb) {
			a, b, c = b, c, b
			fa, fb, fc = fb, fc, fb
		}
		tol := 2e-16 * abs(b) + 1e-300
		m := 0.5 * (c - b)
		if abs(m) <= tol || fb == 0 {return b}
		if abs(e) >= tol && abs(fa) > abs(fb) {
			// inverse quadratic interpolation, or secant
			s := fb / fa
			pp, q: f64
			if a == c {
				pp = 2 * m * s
				q = 1 - s
			} else {
				q = fa / fc
				r := fb / fc
				pp = s * (2 * m * q * (q - r) - (b - a) * (r - 1))
				q = (q - 1) * (r - 1) * (s - 1)
			}
			if pp > 0 {q = -q} else {pp = -pp}
			if 2 * pp < min(3 * m * q - abs(tol * q), abs(e * q)) {
				e = d
				d = pp / q
			} else {
				d = m
				e = m
			}
		} else {
			d = m
			e = m
		}
		a, fa = b, fb
		b += d if abs(d) > tol else (tol if m > 0 else -tol)
		fb = _power_gap(p, b)
		if math.is_nan(fb) {return math.nan_f64()}
	}
	return b
}
