package stats

import opt "../optimize"
import "core:math"

// Meta-analysis: pooling the estimates of k studies, yi with sampling
// variances vi (squared standard errors), as R's metafor does with rma().
//
// The fixed-effect model pools with weights 1/vi. The random-effects model
// adds a between-study variance τ² to every vi and pools with weights
// 1/(vi + τ²); τ² is estimated by one of the methods of Tau2_Method. τ² is
// solved to full precision; metafor stops its iterations at a tolerance of
// 1e-5 (Fisher scoring) or 1.2e-4 (uniroot), so its τ² agrees only to about
// that many digits.

// Estimator of the between-study variance τ². REML, the default, is
// metafor's default too.
Tau2_Method :: enum {
	REML, // restricted maximum likelihood
	DL, // DerSimonian-Laird (method of moments with weights 1/vi)
	ML, // maximum likelihood
	PM, // Paule-Mandel (generalized Q equal to k - 1; equals metafor's EB)
	HE, // Hedges (unweighted method of moments)
	SJ, // Sidik-Jonkman
	HS, // Hunter-Schmidt
	Fixed, // fixed-effect model: τ² = 0
}

// Options of meta_analysis; the zero value is the REML random-effects
// model with normal (z) tests at 95 %.
Meta_Options :: struct {
	method:        Tau2_Method,
	knapp_hartung: bool, // t tests with k - 1 df and the Knapp-Hartung variance
	confidence:    f64, // of every interval; 0 means 0.95
}

// Result of meta_analysis. I² is in percent, as in metafor.
Meta_Result :: struct {
	estimate:     f64, // pooled estimate
	std_error:    f64,
	statistic:    f64, // z, or t with df degrees of freedom (Knapp-Hartung)
	p_value:      f64, // two-sided, of estimate = 0
	df:           f64, // k - 1 with Knapp-Hartung, 0 for z
	ci_low:       f64,
	ci_high:      f64,
	pi_low:       f64, // prediction interval of the effect in a new study
	pi_high:      f64,
	tau2:         f64, // between-study variance (0 for the fixed-effect model)
	tau2_se:      f64, // NaN for the fixed-effect model
	tau2_ci_low:  f64, // Q-profile interval; NaN for the fixed-effect model
	tau2_ci_high: f64,
	i2:           f64, // share of the total variance due to heterogeneity, in %
	i2_ci_low:    f64,
	i2_ci_high:   f64,
	h2:           f64, // total over sampling variability
	h2_ci_low:    f64,
	h2_ci_high:   f64,
	q:            f64, // Cochran's Q (weights 1/vi)
	q_df:         f64, // k - 1
	q_p_value:    f64,
	k:            int, // number of studies
}

// Pools the estimates yi with sampling variances vi. ok is false for no
// studies, slices of different lengths, a non-finite value, a variance that
// is not positive or a confidence level outside (0, 1).
//
// With one study τ² is 0, Q is 0 with p = 1, I² is 0 and H² is 1, as in
// metafor; the τ² interval is NaN.
meta_analysis :: proc(yi, vi: []f64, options := Meta_Options{}) -> (res: Meta_Result, ok: bool) {
	k := len(yi)
	conf := options.confidence if options.confidence != 0 else 0.95
	if k == 0 ||
	   len(vi) != k ||
	   !_all_finite(yi) ||
	   !_all_finite(vi) ||
	   !_valid_confidence(conf) {return}
	for v in vi {if !(v > 0) {return}}
	res.k = k
	nan := math.nan_f64()
	kf := f64(k)

	// heterogeneity with the fixed-effect weights 1/vi
	fe := _meta_fit(yi, vi, 0)
	trp0 := _meta_tr_p(vi, 0)
	res.q_df = kf - 1
	if k > 1 {
		res.q = fe.q
		res.q_p_value = chi_squared_sf(Chi_Squared{kf - 1}, fe.q)
	} else {
		res.q, res.q_p_value = 0, 1
	}

	// τ² and its standard error
	tau2, tau2_se := 0.0, nan
	if k > 1 && options.method != .Fixed {
		switch options.method {
		case .DL:
			tau2 = max(0, (fe.q - (kf - 1)) / trp0)
			tau2_se = math.sqrt(
				(2 * (kf - 1) + 4 * tau2 * trp0 + 2 * tau2 * tau2 * _meta_p2(vi, 0, nil, nil)) /
				(trp0 * trp0),
			)
		case .HS:
			tau2 = max(0, (fe.q - kf) / fe.s)
			tau2_se = math.sqrt(
				(2 * (kf - 1) + 4 * tau2 * trp0 + 2 * tau2 * tau2 * _meta_p2(vi, 0, nil, nil)) /
				(fe.s * fe.s),
			)
		case .HE:
			rss, trpv := _meta_he(yi, vi)
			tau2 = max(0, (rss - trpv) / (kf - 1))
			pvpv := _meta_unweighted_pvpv(vi)
			tau2_se = math.sqrt(
				(2 * pvpv + 4 * tau2 * trpv + 2 * tau2 * tau2 * (kf - 1)) / ((kf - 1) * (kf - 1)),
			)
		case .SJ:
			cn := _center(yi)
			ss: _Sum
			for v in yi {d := _dev(cn, v); _sum_add(&ss, d * d)}
			t0 := _sum(ss) / kf
			if t0 > 0 {
				f0 := _meta_fit(yi, vi, t0)
				tau2 = max(0, t0 * f0.q / (kf - 1))
				pvpv := _meta_p2(vi, t0, vi, vi)
				pvp := _meta_p2(vi, t0, nil, vi)
				pp := _meta_p2(vi, t0, nil, nil)
				tau2_se = math.sqrt(
					t0 *
					t0 /
					((kf - 1) * (kf - 1)) *
					(2 * pvpv + 4 * tau2 * pvp + 2 * tau2 * tau2 * pp),
				)
			} else {
				tau2_se = 0
			}
		case .PM:
			tau2 = _meta_q_root(yi, vi, kf - 1)
			s := _meta_fit(yi, vi, tau2).s
			tau2_se = math.sqrt(2 * kf * kf / (kf - 1) / (s * s))
		case .ML, .REML:
			tau2 = _meta_likelihood_root(yi, vi, options.method == .REML)
			if options.method == .ML {
				s2 := 0.0
				for v in vi {w := 1 / (v + tau2); s2 += w * w}
				tau2_se = math.sqrt(2 / s2)
			} else {
				tau2_se = math.sqrt(2 / _meta_p2(vi, tau2, nil, nil))
			}
		case .Fixed:
		}
	}
	res.tau2, res.tau2_se = tau2, tau2_se

	// pooled estimate
	fit := _meta_fit(yi, vi, tau2)
	res.estimate = fit.c + fit.m
	vb := 1 / fit.s
	crit: f64
	if options.knapp_hartung {
		res.df = kf - 1
		s2w := fit.q / (kf - 1) if fit.q > 2.220446049250313e-16 else 0
		res.std_error = math.sqrt(s2w * vb)
		res.statistic = res.estimate / res.std_error
		if k > 1 {
			res.p_value = _p_t(res.statistic, res.df, .Two_Sided)
			crit = student_t_isf(Student_T{res.df}, (1 - conf) / 2)
		} else {
			res.p_value, crit = nan, nan
		}
	} else {
		res.std_error = math.sqrt(vb)
		res.statistic = res.estimate / res.std_error
		res.p_value = _p_normal(res.statistic, .Two_Sided)
		crit = normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	}
	res.ci_low = res.estimate - crit * res.std_error
	res.ci_high = res.estimate + crit * res.std_error
	hw := crit * math.sqrt(res.std_error * res.std_error + tau2)
	res.pi_low, res.pi_high = res.estimate - hw, res.estimate + hw

	// I², H² and the Q-profile interval of τ²
	if k == 1 {
		res.i2, res.h2 = 0, 1
		res.tau2_ci_low, res.tau2_ci_high = nan, nan
		res.i2_ci_low, res.i2_ci_high, res.h2_ci_low, res.h2_ci_high = nan, nan, nan, nan
		return res, true
	}
	vt := (kf - 1) / trp0
	if options.method == .Fixed {
		res.i2 = max(0, 100 * (fe.q - (kf - 1)) / fe.q)
		res.h2 = fe.q / (kf - 1)
		res.tau2_ci_low, res.tau2_ci_high = nan, nan
		res.i2_ci_low, res.i2_ci_high, res.h2_ci_low, res.h2_ci_high = nan, nan, nan, nan
		return res, true
	}
	res.i2 = 100 * tau2 / (vt + tau2)
	res.h2 = tau2 / vt + 1
	alpha := 1 - conf
	chi := Chi_Squared{kf - 1}
	res.tau2_ci_low = _meta_q_root(yi, vi, chi_squared_isf(chi, alpha / 2))
	res.tau2_ci_high = _meta_q_root(yi, vi, chi_squared_ppf(chi, alpha / 2))
	res.i2_ci_low = 100 * res.tau2_ci_low / (vt + res.tau2_ci_low)
	res.i2_ci_high = 100 * res.tau2_ci_high / (vt + res.tau2_ci_high)
	res.h2_ci_low = res.tau2_ci_low / vt + 1
	res.h2_ci_high = res.tau2_ci_high / vt + 1
	return res, true
}

// ---------------------------------------------------------------------------
// weighted fits

// Weighted mean c + m of yi with weights w = 1/(vi + τ²), offset-safe
// (c a value of yi); s = Σw, q = Σ w r² (the generalized Q), qw = Σ w² r²,
// s2 = Σ w², r the residuals.
@(private)
_Meta_Fit :: struct {
	c, m, s, s2, q, qw: f64,
}

@(private)
_meta_fit :: proc(yi, vi: []f64, tau2: f64) -> (f: _Meta_Fit) {
	f.c = yi[0]
	sw, sy: _Sum
	for y, i in yi {
		w := 1 / (vi[i] + tau2)
		_sum_add(&sw, w)
		_sum_add(&sy, w * (y - f.c))
	}
	f.s = _sum(sw)
	f.m = _sum(sy) / f.s
	sr: _Sum
	for y, i in yi {_sum_add(&sr, ((y - f.c) - f.m) / (vi[i] + tau2))}
	f.m += _sum(sr) / f.s
	q, qw, s2: _Sum
	for y, i in yi {
		w := 1 / (vi[i] + tau2)
		r := (y - f.c) - f.m
		_sum_add(&q, w * r * r)
		_sum_add(&qw, w * w * r * r)
		_sum_add(&s2, w * w)
	}
	f.q, f.qw, f.s2 = _sum(q), _sum(qw), _sum(s2)
	return
}

// Σ_ij P_ij² a_i b_j for P = W - w wᵀ/Σw, W = diag(w), w = 1/(vi + τ²);
// a nil slice stands for ones. The diagonal P_ii = w_i (Σ_{j≠i} w_j)/Σw and
// the sums over j ≠ i are formed from prefix and suffix sums, so nothing
// cancels when one study dominates.
@(private)
_meta_p2 :: proc(vi: []f64, tau2: f64, a, b: []f64) -> f64 {
	k := len(vi)
	s := 0.0
	for v in vi {s += 1 / (v + tau2)}
	// others(i) = Σ_{j≠i} x_j by prefix and suffix sums
	pre_w, pre_b := 0.0, 0.0
	suf_w := make([]f64, k + 1)
	defer delete(suf_w)
	suf_b := make([]f64, k + 1)
	defer delete(suf_b)
	for i := k - 1; i >= 0; i -= 1 {
		w := 1 / (vi[i] + tau2)
		bi := b[i] if b != nil else 1
		suf_w[i] = suf_w[i + 1] + w
		suf_b[i] = suf_b[i + 1] + w * w * bi
	}
	total: _Sum
	for i in 0 ..< k {
		w := 1 / (vi[i] + tau2)
		ai := a[i] if a != nil else 1
		bi := b[i] if b != nil else 1
		pii := w * (pre_w + suf_w[i + 1]) / s
		_sum_add(&total, pii * pii * ai * bi)
		_sum_add(&total, w * w * ai * (pre_b + suf_b[i + 1]) / (s * s))
		pre_w += w
		pre_b += w * w * bi
	}
	return _sum(total)
}

// tr P for the weights 1/(vi + τ²): Σ w_i (Σ_{j≠i} w_j) / Σw
@(private)
_meta_tr_p :: proc(vi: []f64, tau2: f64) -> f64 {
	k := len(vi)
	s := 0.0
	for v in vi {s += 1 / (v + tau2)}
	suf := make([]f64, k + 1)
	defer delete(suf)
	for i := k - 1; i >= 0; i -= 1 {suf[i] = suf[i + 1] + 1 / (vi[i] + tau2)}
	pre := 0.0
	t: _Sum
	for i in 0 ..< k {
		w := 1 / (vi[i] + tau2)
		_sum_add(&t, w * (pre + suf[i + 1]) / s)
		pre += w
	}
	return _sum(t)
}

// Hedges' estimator: the unweighted residual sum of squares and
// tr(P V) = (k - 1)/k Σ vi for P = I - J/k
@(private)
_meta_he :: proc(yi, vi: []f64) -> (rss, trpv: f64) {
	kf := f64(len(yi))
	cn := _center(yi)
	ss, sv: _Sum
	for y, i in yi {
		d := _dev(cn, y)
		_sum_add(&ss, d * d)
		_sum_add(&sv, vi[i])
	}
	return _sum(ss), _sum(sv) * (kf - 1) / kf
}

// Σ_ij P_ij² v_i v_j for P = I - J/k
@(private)
_meta_unweighted_pvpv :: proc(vi: []f64) -> f64 {
	k := len(vi)
	kf := f64(k)
	t: _Sum
	for v in vi {_sum_add(&t, (1 - 1 / kf) * (1 - 1 / kf) * v * v)}
	// Σ_{i≠j} v_i v_j / k², the sums over j ≠ i from prefix and suffix sums
	suf := make([]f64, k + 1)
	defer delete(suf)
	for i := k - 1; i >= 0; i -= 1 {suf[i] = suf[i + 1] + vi[i]}
	pre := 0.0
	for v, i in vi {
		_sum_add(&t, v * (pre + suf[i + 1]) / (kf * kf))
		pre += v
	}
	return _sum(t)
}

// ---------------------------------------------------------------------------
// roots in τ²

@(private)
_Meta_Root :: struct {
	yi, vi: []f64,
	target: f64,
	reml:   bool,
}

// target - Q(τ²), increasing in τ²
@(private)
_meta_q_gap :: proc(t: f64, data: rawptr) -> f64 {
	d := (^_Meta_Root)(data)
	return d.target - _meta_fit(d.yi, d.vi, t).q
}

// The τ² ≥ 0 at which the generalized Q equals target; 0 when Q(0) is
// already at or below it.
@(private)
_meta_q_root :: proc(yi, vi: []f64, target: f64) -> f64 {
	d := _Meta_Root{yi, vi, target, false}
	f0 := _meta_q_gap(0, &d)
	if f0 >= 0 {return 0}
	hi := 0.0
	for v in vi {hi += v}
	hi /= f64(len(vi))
	for _ in 0 ..< 2000 {
		if _meta_q_gap(hi, &d) > 0 {break}
		hi *= 2
	}
	r, _ := opt.find_root(_meta_q_gap, 0, hi, &d)
	return r
}

// minus the score of the (restricted) likelihood in τ²: increasing through
// a maximum. ML: Σ w² r² - Σ w; REML: Σ w² r² - tr P.
@(private)
_meta_neg_score :: proc(t: f64, data: rawptr) -> f64 {
	d := (^_Meta_Root)(data)
	f := _meta_fit(d.yi, d.vi, t)
	if d.reml {return (f.s - f.s2 / f.s) - f.qw}
	return f.s - f.qw
}

// log-likelihood (ML or REML) of the random-effects model at τ², without
// the constant
@(private)
_meta_loglik :: proc(yi, vi: []f64, t: f64, reml: bool) -> f64 {
	f := _meta_fit(yi, vi, t)
	sl := 0.0
	for v in vi {sl += math.ln(v + t)}
	ll := -0.5 * sl - 0.5 * f.q
	if reml {ll -= 0.5 * math.ln(f.s)}
	return ll
}

// ML or REML estimate of τ² as metafor finds it: Fisher scoring from the
// Hedges estimate (step halving keeps τ² ≥ 0), then the root of the score
// polished to full precision, and τ² = 0 when the likelihood is larger there.
@(private)
_meta_likelihood_root :: proc(yi, vi: []f64, reml: bool) -> f64 {
	kf := f64(len(yi))
	rss, trpv := _meta_he(yi, vi)
	t := max(0, (rss - trpv) / (kf - 1))
	vbar := 0.0
	for v in vi {vbar += v}
	vbar /= kf
	for _ in 0 ..< 10000 {
		f := _meta_fit(yi, vi, t)
		adj: f64
		if reml {
			adj = (f.qw - (f.s - f.s2 / f.s)) / _meta_p2(vi, t, nil, nil)
		} else {
			adj = (f.qw - f.s) / f.s2
		}
		if t == 0 && adj <= 0 || math.is_nan(adj) || math.is_inf(adj) {break}
		for t + adj < 0 {adj /= 2}
		t += adj
		if abs(adj) <= 1e-10 * (t + vbar) {break}
	}
	d := _Meta_Root{yi, vi, 0, reml}
	if _meta_neg_score(0, &d) >= 0 && t <= 1e-6 * vbar {
		t = 0
	} else {
		// polish: a bracket around t on which the score changes sign
		h := 1e-6 * (t + vbar)
		for _ in 0 ..< 60 {
			a, b := max(0, t - h), t + h
			fa, fb := _meta_neg_score(a, &d), _meta_neg_score(b, &d)
			if fa < 0 && fb > 0 {
				t, _ = opt.find_root_from(_meta_neg_score, a, b, fa, fb, &d)
				break
			}
			if a == 0 && fa >= 0 && fb > 0 {t = 0; break}
			h *= 4
		}
	}
	if t > 0 && _meta_loglik(yi, vi, 0, reml) > _meta_loglik(yi, vi, t, reml) {t = 0}
	return t
}
