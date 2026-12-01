package stats

import w "../core"
import "core:math"

// Effect sizes with confidence intervals: standardized mean differences
// (Cohen's d, Hedges' g, Glass's Δ), the proportion of variance explained
// from an F statistic (partial η², ω², ε²), Cramér's V, and the odds ratio,
// risk ratio and risk difference of a 2 x 2 table. The estimates and their
// intervals follow R's effectsize package; the 2 x 2 measures also R's
// fisher.test and statsmodels' Table2x2 and confint_proportions_2indep.
//
// Every procedure returns (Effect_Size, ok). ok is false when the input
// cannot be used: too few values, a non-finite value, a confidence level
// outside (0, 1). A one-sided alternative gives a one-sided interval: Greater
// bounds the effect from below, Less from above, the other end being the
// largest or smallest possible value.

Effect_Size :: struct {
	estimate: f64,
	ci_low:   f64,
	ci_high:  f64,
}

// ---------------------------------------------------------------------------
// standardized mean differences

// Which standardized mean difference smd_* computes.
Smd_Kind :: enum {
	Cohens_D, // the difference over the standard deviation
	Hedges_G, // Cohen's d times the exact small-sample correction J(df)
	Glass_Delta, // two samples: over the standard deviation of y, the control group
}

// Standardized difference of the means of two samples, (mean(x) - mean(y) -
// mu) / s. With pooled_sd, s is the pooled standard deviation (df = n1 + n2
// - 2); otherwise s = √((s1² + s2²) / 2) with Welch's degrees of freedom.
// Glass_Delta divides by the standard deviation of y and ignores pooled_sd.
// The interval inverts the noncentral t distribution of the t statistic
// (effectsize's cohens_d, hedges_g, glass_delta). Needs 2 values in each
// sample.
smd_two_sample :: proc(
	x, y: []f64,
	kind := Smd_Kind.Cohens_D,
	pooled_sd := true,
	mu := 0.0,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if len(x) < 2 ||
	   len(y) < 2 ||
	   !_all_finite(x) ||
	   !_all_finite(y) ||
	   !_es_finite(mu) ||
	   !_valid_confidence(confidence) {return}
	n1, n2 := f64(len(x)), f64(len(y))
	_, v1 := _mean_var(x)
	_, v2 := _mean_var(y)
	s, hn, df: f64
	switch {
	case kind == .Glass_Delta:
		s = math.sqrt(v2)
		hn = 1 / n2 + v1 / (n1 * v2)
		df = n2 - 1
	case pooled_sd:
		df = n1 + n2 - 2
		s = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df)
		hn = 1 / n1 + 1 / n2
	case:
		s = math.sqrt((v1 + v2) / 2)
		hn = 2 * (n2 * v1 + n1 * v2) / (n1 * n2 * (v1 + v2))
		a, b := v1 / n1, v2 / n2
		df = (a + b) * (a + b) / (a * a / (n1 - 1) + b * b / (n2 - 1))
	}
	return _smd(_mean_diff(x, y) - mu, s, hn, df, kind, alternative, confidence)
}

// Standardized difference of the mean of one sample from mu, (mean(x) - mu)
// / sd(x), with the noncentral t interval. Needs 2 values (3 for Hedges_G);
// Glass_Delta is not defined for one sample.
smd_one_sample :: proc(
	x: []f64,
	mu := 0.0,
	kind := Smd_Kind.Cohens_D,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if len(x) < 2 ||
	   kind == .Glass_Delta ||
	   !_all_finite(x) ||
	   !_es_finite(mu) ||
	   !_valid_confidence(confidence) {return}
	n := f64(len(x))
	_, v := _mean_var(x)
	return _smd(_shifted_mean(x, mu), math.sqrt(v), 1 / n, n - 1, kind, alternative, confidence)
}

// Standardized mean of the differences x[i] - y[i] (d_z): smd_one_sample of
// the differences.
smd_paired :: proc(
	x, y: []f64,
	mu := 0.0,
	kind := Smd_Kind.Cohens_D,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if len(x) != len(y) || len(x) < 2 {return}
	d := make([]f64, len(x))
	defer delete(d)
	for i in 0 ..< len(x) {d[i] = x[i] - y[i]}
	return smd_one_sample(d, mu, kind, alternative, confidence)
}

// estimate excess / s; t = excess / (s √hn) has a noncentral t distribution
// with df degrees of freedom and noncentrality δ / √hn
@(private)
_smd :: proc(
	excess, s, hn, df: f64,
	kind: Smd_Kind,
	alternative: Alternative,
	confidence: f64,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if kind == .Hedges_G && !(df > 1) {return}
	res.estimate = excess / s
	r := math.sqrt(hn)
	lo, hi := _nct_ncp_ci(excess / (s * r), df, alternative, confidence)
	res.ci_low, res.ci_high = lo * r, hi * r
	if kind == .Hedges_G {
		j := _hedges_j(df)
		res.estimate *= j
		res.ci_low *= j
		res.ci_high *= j
	}
	return res, true
}

// Hedges' exact correction J = Γ(df/2) / (√(df/2) Γ((df - 1)/2)), through
// Stirling's series for large df where the log-gammas would cancel
@(private)
_hedges_j :: proc(df: f64) -> f64 {
	m := 0.5 * df
	if m >= 10.5 {
		return math.exp(
			-(m - 1) * math.log1p(-0.5 / m) - 0.5 + _lgamma_corr(m) - _lgamma_corr(m - 0.5),
		)
	}
	return math.exp(log_gamma(m) - 0.5 * math.ln(m) - log_gamma(m - 0.5))
}

// ---------------------------------------------------------------------------
// proportion of variance explained

// Partial η² of an effect with F statistic f on df and df2 degrees of
// freedom: f df / (f df + df2). The interval inverts the noncentral F
// distribution of f (effectsize's F_to_eta2): the noncentralities λ whose
// tails at f are the error rates, converted to λ / (λ + df2). For an ANOVA
// table, pass the term's f and df and the residual df. Needs f >= 0, df >
// 0 and df2 > 0.
eta_squared_from_f :: proc(
	f, df, df2: f64,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	return _pve(f, df, df2, 0, alternative, confidence)
}

// Partial ω² from an F statistic: max(0, (f - 1) df / (f df + df2 + 1)), a
// less biased estimate than η². The interval is that of η² for the F
// statistic matching the estimate, as in effectsize's F_to_omega2.
omega_squared_from_f :: proc(
	f, df, df2: f64,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	return _pve(f, df, df2, 1, alternative, confidence)
}

// Partial ε² (adjusted η²) from an F statistic: max(0, (f - 1) df / (f df +
// df2)), with the interval of effectsize's F_to_epsilon2.
epsilon_squared_from_f :: proc(
	f, df, df2: f64,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	return _pve(f, df, df2, 2, alternative, confidence)
}

// which: 0 η², 1 ω², 2 ε²
@(private)
_pve :: proc(
	f, df, df2: f64,
	which: int,
	alternative: Alternative,
	confidence: f64,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if !(f >= 0) ||
	   math.is_inf(f) ||
	   !(df > 0) ||
	   !(df2 > 0) ||
	   math.is_inf(df) ||
	   math.is_inf(df2) ||
	   !_valid_confidence(confidence) {return}
	fq := f
	switch which {
	case 0:
		res.estimate = f * df / (f * df + df2)
	case 1:
		res.estimate = max(0, (f - 1) * df / (f * df + df2 + 1))
	case 2:
		res.estimate = max(0, (f - 1) * df / (f * df + df2))
	}
	if which != 0 {fq = res.estimate * df2 / (df * (1 - res.estimate))}
	to_r2 :: proc(l, df2: f64) -> f64 {return 1 if math.is_inf(l) else l / (l + df2)}
	switch alternative {
	case .Two_Sided:
		a := (1 - confidence) / 2
		res.ci_low = to_r2(_ncf_ncp(fq, df, df2, a, true), df2)
		res.ci_high = to_r2(_ncf_ncp(fq, df, df2, a, false), df2)
	case .Greater:
		res.ci_low = to_r2(_ncf_ncp(fq, df, df2, 1 - confidence, true), df2)
		res.ci_high = 1
	case .Less:
		res.ci_low = 0
		res.ci_high = to_r2(_ncf_ncp(fq, df, df2, 1 - confidence, false), df2)
	}
	return res, true
}

// ---------------------------------------------------------------------------
// contingency tables

// Cramér's V of an r x c table of counts (row-major, cols columns): √(χ² /
// (n (min(r, c) - 1))) with Pearson's χ² without continuity correction. For
// a 2 x 2 table it is |φ|. adjust applies Bergsma's bias correction, the
// default of effectsize's cramers_v. The interval inverts the noncentral χ²
// distribution of χ² and is capped at 1. Needs 2 rows and 2 columns, no
// empty row or column, and n >= 2.
cramers_v :: proc(
	observed: []f64,
	cols: int,
	adjust := true,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if cols < 2 ||
	   len(observed) < 4 ||
	   len(observed) % cols != 0 ||
	   !_valid_confidence(confidence) {
		return
	}
	rows := len(observed) / cols
	if rows < 2 {return}
	chi := chi_square_contingency(observed, cols, correction = false) or_return
	n := 0.0
	for v in observed {n += v}
	if !(n >= 2) {return}
	df := chi.df
	lo, hi: f64
	switch alternative {
	case .Two_Sided:
		a := (1 - confidence) / 2
		lo, hi = _ncx2_ncp(chi.statistic, df, a, true), _ncx2_ncp(chi.statistic, df, a, false)
	case .Greater:
		lo, hi = _ncx2_ncp(chi.statistic, df, 1 - confidence, true), 0
	case .Less:
		lo, hi = 0, _ncx2_ncp(chi.statistic, df, 1 - confidence, false)
	}
	// φ² = χ² / n for the estimate and each end
	k, l := f64(rows), f64(cols)
	e := 0.0
	if adjust {
		e = df / (n - 1)
		k -= (k - 1) * (k - 1) / (n - 1)
		l -= (l - 1) * (l - 1) / (n - 1)
	}
	to_v :: proc(chi2, n, e, k, l: f64) -> f64 {
		return math.sqrt(max(0, chi2 / n - e)) / math.sqrt(min(k - 1, l - 1))
	}
	res.estimate = to_v(chi.statistic, n, e, k, l)
	res.ci_low = to_v(lo, n, e, k, l)
	res.ci_high = min(1, to_v(hi, n, e, k, l))
	if alternative == .Greater {res.ci_high = 1}
	return res, true
}

// How odds_ratio estimates the odds ratio and its interval.
Odds_Ratio_Method :: enum {
	Wald, // the sample odds ratio a d / (b c) with the normal interval of its log
	Conditional, // R's fisher.test: conditional maximum likelihood and the exact interval
}

// Odds ratio of the 2 x 2 table {{a, b}, {c, d}}: the odds a / b in the
// first row over the odds c / d in the second. Wald gives the sample odds
// ratio with the interval exp(log OR ± z √(1/a + 1/b + 1/c + 1/d))
// (effectsize's oddsratio, statsmodels' Table2x2); with a zero count the
// interval is [0, +Inf]. Conditional gives the estimate and interval of R's
// fisher.test, from the noncentral hypergeometric distribution of a given
// the margins; it is finite where the data allow. Needs no empty row or
// column.
odds_ratio :: proc(
	table: [2][2]int,
	method := Odds_Ratio_Method.Wald,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	a, b, c, d := f64(table[0][0]), f64(table[0][1]), f64(table[1][0]), f64(table[1][1])
	if !_table_ok(table) || !_valid_confidence(confidence) {return}
	if method == .Conditional {return _or_conditional(table, alternative, confidence), true}
	res.estimate = a * d / (b * c)
	if a == 0 || b == 0 || c == 0 || d == 0 {
		res.ci_low, res.ci_high = 0, math.inf_f64(1)
	} else {
		se := math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
		lor := math.ln(a) + math.ln(d) - math.ln(b) - math.ln(c)
		res.ci_low, res.ci_high = _log_wald(lor, se, alternative, confidence)
	}
	return res, true
}

// Risk ratio of the 2 x 2 table {{a, b}, {c, d}} with the groups in the
// rows and the event in the first column: (a / (a + b)) / (c / (c + d)).
// The interval is exp(log RR ± z √(1/a - 1/(a + b) + 1/c - 1/(c + d)))
// (statsmodels' Table2x2.riskratio_confint); with no events in a row it is
// [0, +Inf]. Needs no empty row or column.
risk_ratio :: proc(
	table: [2][2]int,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	if !_table_ok(table) || !_valid_confidence(confidence) {return}
	a, b, c, d := f64(table[0][0]), f64(table[0][1]), f64(table[1][0]), f64(table[1][1])
	n1, n2 := a + b, c + d
	res.estimate = (a / n1) / (c / n2)
	if a == 0 || c == 0 {
		res.ci_low, res.ci_high = 0, math.inf_f64(1)
	} else {
		se := math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n2)
		res.ci_low, res.ci_high = _log_wald(
			math.ln(a) - math.ln(n1) - math.ln(c) + math.ln(n2),
			se,
			alternative,
			confidence,
		)
	}
	return res, true
}

// How risk_difference computes its interval.
Risk_Difference_Method :: enum {
	Newcombe, // Newcombe's hybrid score interval from the Wilson intervals of each row
	Wald, // p1 - p2 ± z √(p1 (1 - p1) / n1 + p2 (1 - p2) / n2)
}

// Risk difference a / (a + b) - c / (c + d) of the 2 x 2 table {{a, b},
// {c, d}} (groups in the rows, the event in the first column), with
// Newcombe's or Wald's interval (statsmodels' confint_proportions_2indep,
// compare = "diff", methods "newcomb" and "wald"). A one-sided interval is
// the matching end of the two-sided one at level 2 confidence - 1. Needs no
// empty row.
risk_difference :: proc(
	table: [2][2]int,
	method := Risk_Difference_Method.Newcombe,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Effect_Size,
	ok: bool,
) {
	a, b, c, d := table[0][0], table[0][1], table[1][0], table[1][1]
	if a < 0 ||
	   b < 0 ||
	   c < 0 ||
	   d < 0 ||
	   a + b == 0 ||
	   c + d == 0 ||
	   !_valid_confidence(confidence) {
		return
	}
	n1, n2 := f64(a + b), f64(c + d)
	p1, p2 := f64(a) / n1, f64(c) / n2
	res.estimate = p1 - p2
	level := confidence if alternative == .Two_Sided else 2 * confidence - 1
	switch method {
	case .Wald:
		z := normal_isf(STANDARD_NORMAL, (1 - level) / 2)
		h := z * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
		res.ci_low, res.ci_high = res.estimate - h, res.estimate + h
	case .Newcombe:
		l1, u1, _ := proportion_ci(a, a + b, level, .Wilson)
		l2, u2, _ := proportion_ci(c, c + d, level, .Wilson)
		res.ci_low = res.estimate - math.sqrt((p1 - l1) * (p1 - l1) + (u2 - p2) * (u2 - p2))
		res.ci_high = res.estimate + math.sqrt((u1 - p1) * (u1 - p1) + (p2 - l2) * (p2 - l2))
	}
	if alternative == .Greater {res.ci_high = 1}
	if alternative == .Less {res.ci_low = -1}
	return res, true
}

@(private)
_table_ok :: proc(t: [2][2]int) -> bool {
	a, b, c, d := t[0][0], t[0][1], t[1][0], t[1][1]
	return a >= 0 && b >= 0 && c >= 0 && d >= 0 && a + b > 0 && c + d > 0 && a + c > 0 && b + d > 0
}

// exp of the normal interval of a log ratio
@(private)
_log_wald :: proc(l, se: f64, alternative: Alternative, confidence: f64) -> (lo, hi: f64) {
	switch alternative {
	case .Two_Sided:
		z := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
		return math.exp(l - z * se), math.exp(l + z * se)
	case .Greater:
		return math.exp(l - normal_isf(STANDARD_NORMAL, 1 - confidence) * se), math.inf_f64(1)
	case .Less:
		return 0, math.exp(l + normal_isf(STANDARD_NORMAL, 1 - confidence) * se)
	}
	return math.nan_f64(), math.nan_f64()
}

// ---------------------------------------------------------------------------
// conditional odds ratio (R's fisher.test)

// The top-left count x of a 2 x 2 table given its margins has the noncentral
// hypergeometric distribution P(x) ∝ C(m, x) C(n, k - x) ψ^x on lo..hi.
@(private)
_Nhyper :: struct {
	logdc:  []f64, // log of the central probabilities, x = lo + i
	lo, hi: f64,
	x:      f64, // the observed count
	target: f64, // log of the tail probability sought
	upper:  bool, // tail P(X >= x) (else P(X <= x))
}

// log Σ_{i in [i0, i1)} exp(logdc[i] + θ (lo + i))
@(private)
_nhyper_lse :: proc(h: ^_Nhyper, theta: f64, i0, i1: int) -> f64 {
	m := math.inf_f64(-1)
	for i in i0 ..< i1 {m = max(m, h.logdc[i] + theta * f64(i))}
	if math.is_inf(m) {return m}
	s := 0.0
	for i in i0 ..< i1 {s += math.exp(h.logdc[i] + theta * f64(i) - m)}
	return m + math.ln(s)
}

// mean of X - lo minus the observed x - lo, increasing in θ = log ψ
@(private)
_nhyper_mean_gap :: proc(data: rawptr, theta: f64) -> f64 {
	h := (^_Nhyper)(data)
	m := math.inf_f64(-1)
	for v, i in h.logdc {m = max(m, v + theta * f64(i))}
	s, sx := 0.0, 0.0
	for v, i in h.logdc {
		e := math.exp(v + theta * f64(i) - m)
		s += e
		sx += e * f64(i)
	}
	return sx / s - (h.x - h.lo)
}

// log tail minus the target, made increasing in θ
@(private)
_nhyper_tail_gap :: proc(data: rawptr, theta: f64) -> f64 {
	h := (^_Nhyper)(data)
	n := len(h.logdc)
	ix := int(h.x - h.lo)
	all := _nhyper_lse(h, theta, 0, n)
	if h.upper {return _nhyper_lse(h, theta, ix, n) - all - h.target}
	return h.target - (_nhyper_lse(h, theta, 0, ix + 1) - all)
}

@(private)
_or_conditional :: proc(
	t: [2][2]int,
	alternative: Alternative,
	confidence: f64,
) -> (
	res: Effect_Size,
) {
	w.TEMP_GUARD()
	a, b, c, d := t[0][0], t[0][1], t[1][0], t[1][1]
	hy := _Hyper{f64(a + c), f64(b + d), f64(a + b)}
	lo := max(0, (a + b) - (b + d))
	hi := min(a + b, a + c)
	h := _Nhyper {
		logdc = make([]f64, hi - lo + 1, context.temp_allocator),
		lo    = f64(lo),
		hi    = f64(hi),
		x     = f64(a),
	}
	for &v, i in h.logdc {v = _hyper_logpmf(hy, f64(lo + i))}
	return _cond_or(&h, alternative, confidence)
}

// conditional maximum likelihood estimate of ψ and its exact interval from
// the central distribution in h (fisher.test and mantelhaen.test in R)
@(private)
_cond_or :: proc(h: ^_Nhyper, alternative: Alternative, confidence: f64) -> (res: Effect_Size) {
	// the estimate solves E[X] = x
	switch h.x {
	case h.lo:
		res.estimate = 0
	case h.hi:
		res.estimate = math.inf_f64(1)
	case:
		res.estimate = math.exp(_mono_root(_nhyper_mean_gap, h, 0, 1))
	}
	lower_end :: proc(h: ^_Nhyper, alpha: f64) -> f64 {
		if h.x == h.lo {return 0}
		h.upper = true
		h.target = math.ln(alpha)
		return math.exp(_mono_root(_nhyper_tail_gap, h, 0, 1))
	}
	upper_end :: proc(h: ^_Nhyper, alpha: f64) -> f64 {
		if h.x == h.hi {return math.inf_f64(1)}
		h.upper = false
		h.target = math.ln(alpha)
		return math.exp(_mono_root(_nhyper_tail_gap, h, 0, 1))
	}
	switch alternative {
	case .Two_Sided:
		alpha := (1 - confidence) / 2
		res.ci_low, res.ci_high = lower_end(h, alpha), upper_end(h, alpha)
	case .Greater:
		res.ci_low, res.ci_high = lower_end(h, 1 - confidence), math.inf_f64(1)
	case .Less:
		res.ci_low, res.ci_high = 0, upper_end(h, 1 - confidence)
	}
	return
}

// ---------------------------------------------------------------------------
// noncentrality intervals

// the interval of the noncentrality of a noncentral t statistic t
@(private)
_nct_ncp_ci :: proc(t, df: f64, alternative: Alternative, confidence: f64) -> (lo, hi: f64) {
	if math.is_nan(t) || math.is_inf(t) {return math.nan_f64(), math.nan_f64()}
	switch alternative {
	case .Two_Sided:
		a := (1 - confidence) / 2
		return _nct_ncp(t, df, a, true), _nct_ncp(t, df, a, false)
	case .Greater:
		return _nct_ncp(t, df, 1 - confidence, true), math.inf_f64(1)
	case .Less:
		return math.inf_f64(-1), _nct_ncp(t, df, 1 - confidence, false)
	}
	return math.nan_f64(), math.nan_f64()
}

@(private)
_Ncp_Data :: struct {
	x, df, df2, target: f64,
	lower:              bool,
}

// the noncentrality δ with P(T >= t; δ) = alpha (lower end) or P(T <= t; δ)
// = alpha (upper end)
@(private)
_nct_ncp :: proc(t, df, alpha: f64, lower: bool) -> f64 {
	gap :: proc(data: rawptr, nc: f64) -> f64 {
		p := (^_Ncp_Data)(data)
		d := Noncentral_T{p.df, nc}
		if p.lower {return math.ln(noncentral_t_sf(d, p.x)) - p.target}
		return p.target - math.ln(noncentral_t_cdf(d, p.x))
	}
	data := _Ncp_Data{t, df, 0, math.ln(alpha), lower}
	s := math.sqrt(1 + t * t / (2 * df))
	z := normal_isf(STANDARD_NORMAL, alpha)
	return _mono_root(gap, &data, t - z * s if lower else t + z * s, s)
}

// the noncentrality λ >= 0 of a noncentral F with P(F >= f; λ) = alpha
// (lower end) or P(F <= f; λ) = alpha (upper end); 0 when even λ = 0 gives
// a larger tail. Solved for log λ.
@(private)
_ncf_ncp :: proc(f, d1, d2, alpha: f64, lower: bool) -> f64 {
	if f == 0 {return 0}
	central := Fisher_F{d1, d2}
	if lower && fisher_f_sf(central, f) >= alpha {return 0}
	if !lower && fisher_f_cdf(central, f) <= alpha {return 0}
	gap :: proc(data: rawptr, u: f64) -> f64 {
		p := (^_Ncp_Data)(data)
		d := Noncentral_F{p.df, p.df2, math.exp(u)}
		if p.lower {return math.ln(noncentral_f_sf(d, p.x)) - p.target}
		return p.target - math.ln(noncentral_f_cdf(d, p.x))
	}
	data := _Ncp_Data{f, d1, d2, math.ln(alpha), lower}
	return math.exp(_mono_root(gap, &data, math.ln(max(1, f * d1)), 1))
}

// the same for a noncentral χ² statistic
@(private)
_ncx2_ncp :: proc(x, df, alpha: f64, lower: bool) -> f64 {
	if x == 0 {return 0}
	central := Chi_Squared{df}
	if lower && chi_squared_sf(central, x) >= alpha {return 0}
	if !lower && chi_squared_cdf(central, x) <= alpha {return 0}
	gap :: proc(data: rawptr, u: f64) -> f64 {
		p := (^_Ncp_Data)(data)
		d := Noncentral_Chi_Squared{p.df, math.exp(u)}
		if p.lower {return math.ln(noncentral_chi_squared_sf(d, p.x)) - p.target}
		return p.target - math.ln(noncentral_chi_squared_cdf(d, p.x))
	}
	data := _Ncp_Data{x, df, 0, math.ln(alpha), lower}
	return math.exp(_mono_root(gap, &data, math.ln(max(1, x)), 1))
}

// The root of an increasing function on the whole real line: a bracket found
// by doubling steps from x0, then Illinois steps with bisection whenever the
// bracket shrinks too slowly. Non-finite values only steer the bracket.
@(private)
_mono_root :: proc(fn: proc(data: rawptr, x: f64) -> f64, data: rawptr, x0, step0: f64) -> f64 {
	x := x0
	fx := fn(data, x)
	if fx == 0 {return x}
	if math.is_nan(fx) {return fx}
	a, b, fa, fb: f64
	step := step0
	found := false
	for _ in 0 ..< 1100 {
		nx := x - step if fx > 0 else x + step
		fn_x := fn(data, nx)
		if math.is_nan(fn_x) {return fn_x}
		if fn_x == 0 {return nx}
		if (fn_x > 0) != (fx > 0) {
			if nx < x {a, fa, b, fb = nx, fn_x, x, fx} else {a, fa, b, fb = x, fx, nx, fn_x}
			found = true
			break
		}
		x, fx = nx, fn_x
		step *= 2
		if math.is_inf(x) {return x}
	}
	if !found {return math.nan_f64()}
	return _bracket_root_from(fn, data, a, b, fa, fb, 1e-17 * step0)
}

// The root of an increasing function inside [a, b], where it changes sign.
@(private)
_bracket_root :: proc(fn: proc(data: rawptr, x: f64) -> f64, data: rawptr, a, b: f64) -> f64 {
	fa, fb := fn(data, a), fn(data, b)
	if fa == 0 {return a}
	if fb == 0 {return b}
	return _bracket_root_from(fn, data, a, b, fa, fb, 1e-17 * (b - a))
}

// Illinois steps on the bracket [a, b] with fa < 0 < fb, with bisection
// whenever the bracket shrinks too slowly; non-finite values only steer
// the bracket
@(private)
_bracket_root_from :: proc(
	fn: proc(data: rawptr, x: f64) -> f64,
	data: rawptr,
	a_in, b_in, fa_in, fb_in, abs_tol: f64,
) -> f64 {
	a, b, fa, fb := a_in, b_in, fa_in, fb_in
	side := 0
	width := b - a // the bracket three steps ago
	for it in 0 ..< 400 {
		if b - a <= 4e-16 * max(abs(a), abs(b)) || b - a <= abs_tol {break}
		m := 0.5 * (a + b)
		nx := m
		if !math.is_inf(fa) && !math.is_inf(fb) {
			nx = a - fa * (b - a) / (fb - fa)
			if !(nx > a && nx < b) {nx = m}
		}
		if it % 3 == 2 {
			if b - a > 0.5 * width {nx = m}
			width = b - a
		}
		f := fn(data, nx)
		if f == 0 || math.is_nan(f) {return nx}
		if f < 0 {
			a, fa = nx, f
			if side == -1 {fb *= 0.5}
			side = -1
		} else {
			b, fb = nx, f
			if side == 1 {fa *= 0.5}
			side = 1
		}
	}
	return 0.5 * (a + b)
}

@(private)
_es_finite :: #force_inline proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}
