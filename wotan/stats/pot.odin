package stats

import w "../core"
import opt "../optimize"
import "core:math"
import "core:slice"

// Peaks over threshold: the extreme value analysis of every value above a
// high threshold, not only of block maxima (Coles 2001, ch. 4 and 5).
// Above a high enough threshold u the excesses x - u follow a generalized
// Pareto distribution (GPD). The workflow:
//
// - choose u: mean_residual_life (the mean excess is linear in u above a
//   valid threshold) and gpd_threshold_stability (the shape and the
//   modified scale stay constant), as R's ismev mrl.plot and gpd.fitrange
// - deal with clusters: extremes of daily series come in runs (a heat wave
//   is several hot days). decluster_runs keeps the peak of each cluster;
//   extremal_index estimates the clustering and a run length from the data
//   (Ferro and Segers 2003), as R's extRemes decluster and extremalindex
// - pot_fit: the GPD fit of the (cluster) peaks with the rate at which they
//   occur, and pot_return_level / pot_return_period, as ismev gpd.fit,
//   gpd.rl and gpd.prof

// One threshold of mean_residual_life.
Mean_Excess :: struct {
	threshold:   f64,
	mean_excess: f64, // mean of x - u over the values x > u (NaN when there are none)
	ci_low:      f64, // mean -+ z(1 - a/2) sd / sqrt(n), sd with divisor n - 1 (NaN for n < 2)
	ci_high:     f64,
	n_exceed:    int,
}

// The mean residual life (mean excess) of x at each threshold, with normal
// intervals (ismev's mrl.plot). Above a threshold where the GPD holds, the
// mean excess is linear in u, with slope ξ / (1 - ξ); choose the lowest u
// from which the curve is a straight line, within its intervals. ok is false
// for a non-finite value or threshold, or an invalid confidence.
mean_residual_life :: proc(
	x: []f64,
	thresholds: []f64,
	confidence := 0.95,
	allocator := context.allocator,
) -> (
	rows: []Mean_Excess,
	ok: bool,
) {
	if !_valid_confidence(confidence) ||
	   !_all_finite(x) ||
	   !_all_finite(thresholds) {return nil, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	c := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	y := make([dynamic]f64, 0, len(x), context.temp_allocator)
	rows = make([]Mean_Excess, len(thresholds), allocator)
	for u, i in thresholds {
		clear(&y)
		for v in x {if v > u {append(&y, v - u)}}
		r := Mean_Excess {
			threshold   = u,
			n_exceed    = len(y),
			mean_excess = math.nan_f64(),
			ci_low      = math.nan_f64(),
			ci_high     = math.nan_f64(),
		}
		if len(y) >= 1 {
			m, v := _mean_var(y[:])
			r.mean_excess = m
			if len(y) >= 2 {
				h := c * math.sqrt(v / f64(len(y)))
				r.ci_low, r.ci_high = m - h, m + h
			}
		}
		rows[i] = r
	}
	return rows, true
}

// One threshold of gpd_threshold_stability.
Threshold_Fit :: struct {
	threshold:         f64,
	n_exceed:          int,
	shape:             f64,
	shape_se:          f64,
	shape_ci_low:      f64,
	shape_ci_high:     f64,
	modified_scale:    f64, // σ - ξ u: constant in u above a valid threshold
	modified_scale_se: f64, // delta method: sqrt(var σ - 2 u cov(σ, ξ) + u² var ξ)
	scale_ci_low:      f64, // of the modified scale
	scale_ci_high:     f64,
	converged:         bool, // false: the fit failed (too few exceedances); the numbers are NaN
}

// The GPD fit of the excesses over each threshold, reduced to the two
// numbers that do not change with u where the GPD holds: the shape ξ and
// the modified scale σ - ξ u (ismev's gpd.fitrange, which uses 1.96 for the
// 95% intervals; here z(1 - a/2)). Choose the lowest threshold above which
// both stay constant, within their intervals.
gpd_threshold_stability :: proc(
	x: []f64,
	thresholds: []f64,
	confidence := 0.95,
	allocator := context.allocator,
) -> (
	rows: []Threshold_Fit,
	ok: bool,
) {
	if !_valid_confidence(confidence) ||
	   !_all_finite(x) ||
	   !_all_finite(thresholds) {return nil, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	c := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	y := make([dynamic]f64, 0, len(x), context.temp_allocator)
	rows = make([]Threshold_Fit, len(thresholds), allocator)
	for u, i in thresholds {
		clear(&y)
		for v in x {if v > u {append(&y, v)}}
		nan := math.nan_f64()
		r := Threshold_Fit{u, len(y), nan, nan, nan, nan, nan, nan, nan, nan, false}
		fit, fit_ok := fit_gen_pareto(y[:], u)
		if fit_ok && fit.converged {
			d := fit.dist
			vs, vx, cxs := fit.cov[2][2], fit.cov[0][0], fit.cov[0][2]
			r.shape, r.shape_se = d.shape, math.sqrt(vx)
			r.modified_scale = d.scale - d.shape * u
			r.modified_scale_se = math.sqrt(vs - 2 * u * cxs + u * u * vx)
			r.shape_ci_low, r.shape_ci_high = r.shape - c * r.shape_se, r.shape + c * r.shape_se
			r.scale_ci_low = r.modified_scale - c * r.modified_scale_se
			r.scale_ci_high = r.modified_scale + c * r.modified_scale_se
			r.converged = true
		}
		rows[i] = r
	}
	return rows, true
}

// A cluster of exceedances (decluster_runs).
Cluster :: struct {
	first, last: int, // indices into x of its first and last exceedance
	peak:        int, // index of its largest value (the first, when tied)
	value:       f64, // x[peak]
	size:        int, // number of exceedances
}

// Groups the values above `threshold` into clusters by the runs method:
// a cluster ends when more than run_length - 1 values in a row are at or
// below the threshold; the next exceedance starts a new one. Two
// exceedances i < j are in the same cluster when j - i <= run_length
// (extRemes' decluster(method = "runs", r = run_length)). run_length 0
// makes every exceedance its own cluster. ok is false for a non-finite
// value or threshold, or run_length < 0.
decluster_runs :: proc(
	x: []f64,
	threshold: f64,
	run_length: int,
	allocator := context.allocator,
) -> (
	clusters: []Cluster,
	ok: bool,
) {
	if run_length < 0 ||
	   !_all_finite(x) ||
	   math.is_nan(threshold) ||
	   math.is_inf(threshold) {return nil, false}
	out := make([dynamic]Cluster, allocator)
	cur: Cluster
	open := false
	for v, i in x {
		if !(v > threshold) {continue}
		if open && i - cur.last <= run_length {
			cur.last = i
			cur.size += 1
			if v > cur.value {cur.peak, cur.value = i, v}
			continue
		}
		if open {append(&out, cur)}
		cur = Cluster{i, i, i, v, 1}
		open = true
	}
	if open {append(&out, cur)}
	return out[:], true
}

// The extremal index and a run length chosen from the data.
Extremal_Index :: struct {
	theta:      f64, // in (0, 1]: 1 / mean cluster size in the limit; 1 = no clustering
	n_exceed:   int,
	run_length: int, // the run length of the intervals declustering (0 when theta = 1)
	n_clusters: int, // clusters of decluster_runs with that run length
	tilde:      bool, // the bias-corrected estimator θ̃ (some gap > 2) instead of θ̂
}

// Ferro and Segers' (2003) intervals estimator of the extremal index, from
// the gaps T_i between successive exceedances of the threshold:
// θ̂ = 2 (Σ T)² / ((N - 1) Σ T²) when every gap is 1 or 2, else
// θ̃ = 2 (Σ (T - 1))² / ((N - 1) Σ (T - 1)(T - 2)), capped at 1. The run
// length is the K-th largest gap, K = ceil(θ N), so that about θ N
// clusters remain; the declustering of extRemes' decluster(method =
// "intervals"), whose conventions (rounding of K, ties) this follows. ok is
// false with fewer than 2 exceedances.
extremal_index :: proc(x: []f64, threshold: f64) -> (res: Extremal_Index, ok: bool) {
	if !_all_finite(x) || math.is_nan(threshold) || math.is_inf(threshold) {return {}, false}
	w.TEMP_GUARD()
	gaps := make([dynamic]int, 0, 64, context.temp_allocator)
	last := -1
	for v, i in x {
		if !(v > threshold) {continue}
		if last >= 0 {append(&gaps, i - last)}
		last = i
		res.n_exceed += 1
	}
	nu := res.n_exceed
	if nu < 2 {return {}, false}
	s1, s2: f64
	for t in gaps {if t > 2 {res.tilde = true}}
	for t in gaps {
		a := f64(t - 1) if res.tilde else f64(t)
		s1 += a
		s2 += a * (f64(t - 2) if res.tilde else f64(t))
	}
	res.theta = min(1, 2 * s1 * s1 / (f64(nu - 1) * s2))
	if res.theta >= 1 {
		res.run_length = 0
		res.n_clusters = nu
		return res, true
	}
	tn := res.theta * f64(nu)
	// K = ceil(θ N), at most the number of gaps
	k := min(int(math.ceil(tn)), len(gaps))
	sorted := gaps[:]
	slice.reverse_sort(sorted)
	res.run_length = sorted[k - 1]
	res.n_clusters = 1
	for t in gaps {if t > res.run_length {res.n_clusters += 1}}
	return res, true
}

// Options of pot_fit. The zero value fits every exceedance, with years of
// 365.25 daily values.
Pot_Options :: struct {
	run_length: int, // decluster_runs before fitting: fit the cluster peaks (0 = every exceedance)
	block_size: f64, // observations per unit of return period (0 = 365.25: daily data, periods in years; ismev uses 365)
}

Pot_Result :: struct {
	threshold:      f64,
	fit:            Fit_Result(Gen_Pareto), // the GPD of the peaks, loc = threshold (k = 2)
	peaks:          []f64, // the values fitted: the exceedances, or the cluster peaks
	peak_index:     []int, // their indices in x
	n:              int, // observations
	n_exceed:       int, // values above the threshold
	n_peaks:        int, // values fitted (clusters when declustered)
	run_length:     int,
	rate:           f64, // n_peaks / n: peaks per observation (ζ_u, or ζ_u θ when declustered)
	rate_se:        f64, // sqrt(rate (1 - rate) / n)
	extremal_index: f64, // runs estimate n_peaks / n_exceed (1 without declustering)
	block_size:     f64,
}

// Fits the generalized Pareto distribution to the values of x above
// `threshold` (or, with options.run_length > 0, to the peaks of their
// clusters, as in Coles section 5.3.2), by maximum likelihood with
// standard errors from the observed information (fit_gen_pareto). The
// rate at which peaks occur turns the fit into return levels. ok is false
// for a non-finite value or threshold, fewer than 3 peaks, or a failed fit.
// Free with pot_destroy.
//
//     r, _ := stats.pot_fit(daily_rain, 30, {run_length = 1})
//     defer stats.pot_destroy(&r)
//     rl, _ := stats.pot_return_level(&r, 100)   // the 100-year daily rainfall
pot_fit :: proc(
	x: []f64,
	threshold: f64,
	options := Pot_Options{},
	allocator := context.allocator,
) -> (
	res: Pot_Result,
	ok: bool,
) {
	bs := options.block_size if options.block_size != 0 else 365.25
	if !(bs > 0) || math.is_inf(bs) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	clusters := decluster_runs(x, threshold, options.run_length, context.temp_allocator) or_return
	if len(clusters) < 3 {return {}, false}
	peaks := make([]f64, len(clusters), context.temp_allocator)
	for c, i in clusters {
		peaks[i] = c.value
		res.n_exceed += c.size
	}
	res.fit = fit_gen_pareto(peaks, threshold) or_return
	res.threshold = threshold
	res.n = len(x)
	res.n_peaks = len(clusters)
	res.run_length = options.run_length
	res.block_size = bs
	res.rate = f64(res.n_peaks) / f64(res.n)
	res.rate_se = math.sqrt(res.rate * (1 - res.rate) / f64(res.n))
	res.extremal_index = f64(res.n_peaks) / f64(res.n_exceed)
	res.peaks = make([]f64, res.n_peaks, allocator)
	res.peak_index = make([]int, res.n_peaks, allocator)
	for c, i in clusters {
		res.peaks[i] = c.value
		res.peak_index[i] = c.peak
	}
	return res, true
}

pot_destroy :: proc(r: ^Pot_Result, allocator := context.allocator) {
	delete(r.peaks, allocator)
	delete(r.peak_index, allocator)
	r^ = {}
}

// The level exceeded once in `period` blocks on average (with the default
// block size, the T-year level of daily data): with m = period block_size
// observations and rate ζ, x_m = u + σ ((m ζ)^ξ - 1) / ξ (Coles eq. 4.13).
// The interval:
// - .Profile (the default): the levels whose profile log-likelihood, with
//   the scale tied to the level and the shape refitted, is within
//   χ²₁(confidence) / 2 of the maximum, the rate held at its estimate
//   (ismev's gpd.prof)
// - .Delta: level -+ z(1 - a/2) se, the delta method over the rate (variance
//   ζ (1 - ζ) / n), the scale and the shape (ismev's gpd.rl)
// The standard error is the delta method's in both. ok is false when the
// period is too short for the level to exceed the threshold (m ζ <= 1).
pot_return_level :: proc(
	r: ^Pot_Result,
	period: f64,
	confidence := 0.95,
	method := Return_Level_Method.Profile,
) -> (
	res: Return_Level,
	ok: bool,
) {
	if !(period > 0) || math.is_inf(period) || !_valid_confidence(confidence) {return {}, false}
	d := r.fit.dist
	if !_gpd_ok(d) || !(r.rate > 0) {return {}, false}
	mz := period * r.block_size * r.rate
	if !(mz > 1) || math.is_inf(mz) {return {}, false}
	y := 1 / mz // q(ξ) = ((m ζ)^ξ - 1) / ξ = _gev_std_q(ξ, 1 / (m ζ))
	q := _gev_std_q(d.shape, y)
	// d level / d (ζ, σ, ξ)
	g_rate := d.scale * math.exp(d.shape * math.ln(mz)) / r.rate
	g_scale := q
	g_shape := d.scale * _gev_q_dxi(d.shape, y)
	v :=
		g_rate * g_rate * r.rate_se * r.rate_se +
		g_shape * g_shape * r.fit.cov[0][0] +
		2 * g_shape * g_scale * r.fit.cov[0][2] +
		g_scale * g_scale * r.fit.cov[2][2]
	if !(v >= 0) {return {}, false}
	res.period, res.method = period, method
	res.level = r.threshold + d.scale * q
	res.std_error = math.sqrt(v)
	if method == .Delta {
		c := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
		res.ci_low, res.ci_high = res.level - c * res.std_error, res.level + c * res.std_error
		return res, true
	}
	p := _Gpd_Profile {
		peaks  = r.peaks,
		u      = r.threshold,
		y      = y,
		ll_max = r.fit.log_likelihood,
		crit   = chi_squared_isf(Chi_Squared{1}, 1 - confidence),
		z_hat  = res.level,
		mle    = d.shape,
	}
	step := max(res.std_error, 1e-6 * max(1, abs(res.level)))
	for dir in ([2]f64{-1, 1}) {
		p.dir = dir
		p.start = p.mle
		bound := res.level + dir * _profile_distance(_gpd_profile_gap, &p, p.crit, step)
		if dir < 0 {res.ci_low = bound} else {res.ci_high = bound}
	}
	return res, true
}

// The return period (in blocks) of `level`: 1 / (block_size ζ P(X > level | X > u)).
// +Inf above the upper end of a fit with shape < 0; NaN for a level at or
// below the threshold, where the GPD says nothing.
pot_return_period :: proc(r: ^Pot_Result, level: f64) -> f64 {
	if !(level > r.threshold) || !(r.rate > 0) {return math.nan_f64()}
	return 1 / (r.block_size * r.rate * gen_pareto_sf(r.fit.dist, level))
}

@(private)
_Gpd_Profile :: struct {
	peaks:  []f64,
	u:      f64,
	y:      f64, // 1 / (m ζ)
	ll_max: f64,
	crit:   f64,
	z_hat:  f64,
	dir:    f64,
	z:      f64, // the level being profiled
	start:  f64, // the shape of the last maximum, the next start
	mle:    f64,
}

// deviance - crit at the level z_hat + dir * s; at or below the threshold
// no scale reaches the level, the deviance is infinite (a large number here)
@(private)
_gpd_profile_gap :: proc(s: f64, data: rawptr) -> f64 {
	p := (^_Gpd_Profile)(data)
	p.z = p.z_hat + p.dir * s
	if !(p.z > p.u) {return 1e300}
	eval :: proc(theta, grad, hess: []f64, data: rawptr) -> (f64, bool) {
		return _gpd_profile_eval((^_Gpd_Profile)(data), theta, grad, hess)
	}
	starts := [3]f64{p.start, p.mle, 0}
	for st in starts {
		theta := []f64{st}
		r := opt.newton_maximize(eval, theta, p, {max_iter = 200})
		if r.ok {
			p.start = theta[0]
			return 2 * (p.ll_max - r.f) - p.crit
		}
	}
	return math.nan_f64()
}

// the log-likelihood of the peaks in ξ with σ = (z - u) / q(ξ), its
// derivative, and (when hess != nil) the second derivative from central
// differences of the first with Richardson extrapolation
@(private)
_gpd_profile_eval :: proc(p: ^_Gpd_Profile, theta, grad, hess: []f64) -> (f64, bool) {
	grad_at :: proc(p: ^_Gpd_Profile, xi: f64) -> (llf, g: f64, ok: bool) {
		q := _gev_std_q(xi, p.y)
		dq := _gev_q_dxi(xi, p.y)
		sg := (p.z - p.u) / q
		if !(sg > 0) || math.is_inf(sg) {return 0, 0, false}
		ll, gs, gx: _Sum
		for v in p.peaks {
			z := (v - p.u) / sg
			L, wv := _log1p_xi_z(xi, v, p.u, sg)
			if xi != 0 && !(wv > 0) {return 0, 0, false}
			if xi == 0 {L, wv = 0, 1}
			lxi := z if xi == 0 else L / xi
			_sum_add(&ll, -L - lxi)
			_sum_add(&gs, z * (xi + 1) / wv)
			_sum_add(&gx, _xi_term(xi, z, L, wv) - z / wv)
		}
		n := f64(len(p.peaks))
		// dσ/dξ = -σ q'/q, and ∂ℓ/∂σ = (Σ z (ξ+1)/w - n) / σ
		g = _sum(gx) - (_sum(gs) - n) * dq / q
		return _sum(ll) - n * math.ln(sg), g, true
	}
	llf, g, ok := grad_at(p, theta[0])
	if !ok || math.is_nan(llf) || math.is_inf(llf) {return 0, false}
	if grad != nil {grad[0] = g}
	if hess != nil {
		gfun :: proc(x, g: []f64, data: rawptr) -> (f64, bool) {
			v, gg, ok := grad_at((^_Gpd_Profile)(data), x[0])
			g[0] = gg
			return v, ok
		}
		steps := [1]f64{1e-4}
		if !opt.hessian_from_gradient(gfun, theta[:1], steps[:], hess[:1], p) {return 0, false}
	}
	return llf, true
}
