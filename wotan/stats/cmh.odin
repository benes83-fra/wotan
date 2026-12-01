package stats

import w "../core"
import "core:math"

// Stratified 2 x 2 tables: the Cochran-Mantel-Haenszel test of conditional
// independence with the Mantel-Haenszel common odds ratio, and the
// Breslow-Day test of equal odds ratios across the strata.
//
// Each stratum k is a table {{a, b}, {c, d}}: rows are the groups (exposed,
// unexposed, say), columns the outcome. Every stratum needs at least 2
// observations, as in R's mantelhaen.test.

Cmh_Result :: struct {
	statistic:  f64, // Mantel-Haenszel chi-squared on 1 df; the sum of the top-left counts for the exact test
	p_value:    f64,
	odds_ratio: f64, // the Mantel-Haenszel common odds ratio; the conditional MLE for the exact test
	ci_low:     f64, // its confidence interval: Robins-Breslow-Greenland, or exact;
	ci_high:    f64, // one-sided for a one-sided alternative
}

// Cochran-Mantel-Haenszel test: are rows and columns independent within
// every stratum? Against the alternative of a common odds ratio other than
// 1 (Less: below 1, Greater: above 1). As R's mantelhaen.test:
//
// - asymptotic (exact = false): (|Σ (a - E[a])| - 1/2)² / Σ Var(a) on 1 df,
//   the continuity correction applied only when |Σ (a - E[a])| >= 1/2; a
//   one-sided alternative uses the signed square root as a z statistic. The
//   Mantel-Haenszel estimate Σ (a d / n) / Σ (b c / n) with the
//   Robins-Breslow-Greenland interval of its log.
// - exact: the conditional distribution of Σ a given all margins, the
//   two-sided p-value adding the tables no more likely than the observed
//   one, and the conditional maximum likelihood estimate with its exact
//   interval.
//
// statsmodels' StratifiedTable.test_null_odds gives the asymptotic test but
// always subtracts the correction. ok is false for no strata, a negative
// count, a stratum with fewer than 2 observations, or a confidence level
// outside (0, 1).
cmh_test :: proc(
	tables: [][2][2]int,
	correction := true,
	exact := false,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Cmh_Result,
	ok: bool,
) {
	if len(tables) == 0 || !_valid_confidence(confidence) {return}
	for t in tables {
		if t[0][0] < 0 || t[0][1] < 0 || t[1][0] < 0 || t[1][1] < 0 {return}
		if t[0][0] + t[0][1] + t[1][0] + t[1][1] < 2 {return}
	}
	if exact {return _cmh_exact(tables, alternative, confidence), true}
	delta: _Sum
	variance, s_diag, s_off: f64
	p_ad, p_mid, p_bc: f64 // the sums of the Robins-Breslow-Greenland variance
	for t in tables {
		a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
		n := a + b + c + d
		r1, c1 := a + b, a + c
		_sum_add(&delta, a - r1 * c1 / n)
		variance += r1 * c1 * (n - r1) * (n - c1) / (n * n * (n - 1))
		s_diag += a * d / n
		s_off += b * c / n
		p_ad += (a + d) * a * d / (n * n)
		p_mid += ((a + d) * b * c + (b + c) * a * d) / (n * n)
		p_bc += (b + c) * b * c / (n * n)
	}
	dl := _sum(delta)
	yates := 0.5 if correction && abs(dl) >= 0.5 else 0
	res.statistic = (abs(dl) - yates) * (abs(dl) - yates) / variance
	switch alternative {
	case .Two_Sided:
		res.p_value = chi_squared_sf(Chi_Squared{1}, res.statistic)
	case .Less, .Greater:
		z := math.sqrt(res.statistic)
		if dl < 0 {z = -z}
		res.p_value = _p_normal(z, alternative)
	}
	res.odds_ratio = s_diag / s_off
	sd := math.sqrt(
		p_ad / (2 * s_diag * s_diag) + p_mid / (2 * s_diag * s_off) + p_bc / (2 * s_off * s_off),
	)
	res.ci_low, res.ci_high = _log_wald(math.ln(res.odds_ratio), sd, alternative, confidence)
	return res, true
}

// the exact conditional test of R's mantelhaen.test(exact = TRUE)
@(private)
_cmh_exact :: proc(
	tables: [][2][2]int,
	alternative: Alternative,
	confidence: f64,
) -> (
	res: Cmh_Result,
) {
	w.TEMP_GUARD()
	// the distribution of Σ a: the convolution of the strata's hypergeometric
	// distributions, kept scaled to a largest value of 1
	dist := make([dynamic]f64, 1, context.temp_allocator)
	dist[0] = 1
	lo, s := 0, 0
	for t in tables {
		a, b, c, d := t[0][0], t[0][1], t[1][0], t[1][1]
		hy := _Hyper{f64(a + c), f64(b + d), f64(a + b)}
		klo := max(0, (a + b) - (b + d))
		khi := min(a + b, a + c)
		pk := make([]f64, khi - klo + 1, context.temp_allocator)
		for &v, i in pk {v = _hyper_pmf(hy, f64(klo + i))}
		next := make([dynamic]f64, len(dist) + len(pk) - 1, context.temp_allocator)
		for u, i in dist {
			if u == 0 {continue}
			for v, j in pk {next[i + j] += u * v}
		}
		m := 0.0
		for v in next {m = max(m, v)}
		for &v in next {v /= m}
		dist = next
		lo += klo
		s += a
	}
	h := _Nhyper {
		logdc = make([]f64, len(dist), context.temp_allocator),
		lo    = f64(lo),
		hi    = f64(lo + len(dist) - 1),
		x     = f64(s),
	}
	for v, i in dist {h.logdc[i] = math.ln(v)}
	res.statistic = f64(s)
	total := 0.0
	for v in dist {total += v}
	ix := s - lo
	switch alternative {
	case .Less:
		for v in dist[:ix + 1] {res.p_value += v}
		res.p_value /= total
	case .Greater:
		for v in dist[ix:] {res.p_value += v}
		res.p_value /= total
	case .Two_Sided:
		limit := dist[ix] * (1 + 1e-7)
		for v in dist {if v <= limit {res.p_value += v}}
		res.p_value = min(1, res.p_value / total)
	}
	e := _cond_or(&h, alternative, confidence)
	res.odds_ratio, res.ci_low, res.ci_high = e.estimate, e.ci_low, e.ci_high
	return
}

// Breslow-Day test: is the odds ratio the same in every stratum? Compares
// each top-left count with its expectation under the Mantel-Haenszel common
// odds ratio, on K - 1 degrees of freedom. tarone subtracts Tarone's
// correction (statsmodels' StratifiedTable.test_equal_odds with adjust;
// DescTools' BreslowDayTest with correct). A stratum with an empty row or
// column makes the statistic NaN. Needs 2 strata; ok is false otherwise and
// for the inputs cmh_test rejects.
breslow_day_test :: proc(tables: [][2][2]int, tarone := false) -> (res: Test_Result, ok: bool) {
	if len(tables) < 2 {return}
	mh := cmh_test(tables) or_return
	r := mh.odds_ratio
	stat, sum_dev, sum_v: f64
	for t in tables {
		a, b, c, d := f64(t[0][0]), f64(t[0][1]), f64(t[1][0]), f64(t[1][1])
		r1, c1 := a + b, a + c
		dma := d - a
		// E[a] under odds ratio r: the root in range of
		// (1 - r) e² + (d - a + r (r1 + c1)) e - r r1 c1 = 0
		qa := 1 - r
		qb := r * (r1 + c1) + dma
		qc := -r * r1 * c1
		dr := math.sqrt(qb * qb - 4 * qa * qc)
		e := 2 * qc / (-qb - dr) if qb >= 0 else (-qb + dr) / (2 * qa)
		v := 1 / (1 / e + 1 / (c1 - e) + 1 / (r1 - e) + 1 / (dma + e))
		stat += (a - e) * (a - e) / v
		sum_dev += a - e
		sum_v += v
	}
	if tarone {stat -= sum_dev * sum_dev / sum_v}
	res.statistic = stat
	res.df = f64(len(tables) - 1)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, stat)
	return res, true
}
