package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:strings"

// Extreme value analysis beyond the fit of fit_gen_extreme: return levels
// with delta-method or profile-likelihood intervals (Coles 2001, ch. 3;
// R's extRemes ci(..., method = "proflik"), ismev gev.prof), and the
// non-stationary GEV regression, whose location (and log scale) depend on
// covariates such as the year (ismev's gev.fit with mul / sigl, extRemes'
// fevd with location.fun / scale.fun).

// How a return-level interval is computed.
Return_Level_Method :: enum {
	// profile likelihood: the levels z whose profile log-likelihood is within
	// chi2(1, confidence) / 2 of the maximum; skewed like the likelihood,
	// the interval Coles recommends for long return periods
	Profile,
	// delta method: level -+ z(1 - a/2) * se, symmetric
	Delta,
}

Return_Level :: struct {
	period:    f64, // the return period T in blocks (years for annual maxima)
	level:     f64, // the 1 - 1/T quantile: exceeded once in T blocks on average
	std_error: f64, // delta method
	ci_low:    f64,
	ci_high:   f64, // +Inf when the profile likelihood never falls far enough (no upper limit in the data)
	method:    Return_Level_Method,
}

// y_p = -log(1 - 1/T), the level is loc + scale q(ξ) with
// q(ξ) = (y_p^(-ξ) - 1) / ξ = _gev_std_q(ξ, y_p)
@(private)
_return_y :: #force_inline proc(period: f64) -> f64 {return -math.log1p(-1 / period)}

// dq/dξ for q(ξ) = expm1(-ξ L) / ξ with L = log y: (-ξ L e^(-ξL) - expm1(-ξL)) / ξ²,
// by its series Σ_{k>=2} (k-1) (-L)^k ξ^(k-2) / k! when ξ L is small
@(private)
_gev_q_dxi :: proc(xi, y: f64) -> f64 {
	l := math.ln(y)
	u := -xi * l
	if abs(u) < 0.2 {
		s := 0.0
		p := l * l / 2 // (-L)^k ξ^(k-2) / k! at k = 2
		for k in 2 ..= 40 {
			s += f64(k - 1) * p
			p *= -l * xi / f64(k + 1)
			if abs(p) < 1e-18 * abs(s) {break}
		}
		return s
	}
	return (u * math.exp(u) - expm1(u)) / (xi * xi)
}

// The T-block return level of a GEV fit to block maxima x (pass the data of
// fit_gen_extreme; the delta method alone needs none, x = nil), with its
// interval. The profile likelihood refits shape and scale for each trial
// level. ok is false for T <= 1, an invalid confidence or a fit without
// standard errors.
//
//     fit, _ := stats.fit_gen_extreme(annual_max)
//     rl, _ := stats.gev_return_level(fit, annual_max, 100)    // the 100-year level
gev_return_level :: proc(
	fit: Fit_Result(Gen_Extreme),
	x: []f64,
	period: f64,
	confidence := 0.95,
	method := Return_Level_Method.Profile,
) -> (
	res: Return_Level,
	ok: bool,
) {
	if !(period > 1) || math.is_inf(period) || !_valid_confidence(confidence) {return {}, false}
	d := fit.dist
	if !_gev_ok(d) {return {}, false}
	y := _return_y(period)
	q := _gev_std_q(d.shape, y)
	grad := [3]f64{d.scale * _gev_q_dxi(d.shape, y), 1, q} // shape, loc, scale
	v := 0.0
	for i in 0 ..< 3 {for j in 0 ..< 3 {v += grad[i] * fit.cov[i][j] * grad[j]}}
	if !(v >= 0) {return {}, false}
	res.period, res.method = period, method
	res.level = d.loc + d.scale * q
	res.std_error = math.sqrt(v)
	if method == .Delta {
		c := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
		res.ci_low, res.ci_high = res.level - c * res.std_error, res.level + c * res.std_error
		return res, true
	}
	if len(x) < 3 || !_all_finite(x) {return {}, false}
	w.TEMP_GUARD()
	p := _Gev_Profile {
		x      = x,
		y      = y,
		ll_max = fit.log_likelihood,
		crit   = chi_squared_isf(Chi_Squared{1}, 1 - confidence),
		start  = {d.shape, math.ln(d.scale)},
		mle    = {d.shape, math.ln(d.scale)},
		z_hat  = res.level,
	}
	step := max(res.std_error, 1e-6 * max(1, abs(res.level)))
	for dir in ([2]f64{-1, 1}) {
		p.dir = dir
		p.start = p.mle
		// bracket [0, s] with deviance - crit < 0 at 0 and > 0 at s
		a, fa := 0.0, -p.crit
		b := step
		fb := _gev_profile_gap(&p, b)
		for k := 0; !(fb > 0) && k < 60; k += 1 {
			if math.is_nan(fb) {break}
			a, fa = b, fb
			b *= 2
			fb = _gev_profile_gap(&p, b)
		}
		bound: f64
		if fb > 0 {
			s := _bracket_root_from(_gev_profile_gap, &p, a, b, fa, fb, 1e-14 * b)
			bound = res.level + dir * s
		} else {
			bound = math.inf_f64(1) * dir
		}
		if dir < 0 {res.ci_low = bound} else {res.ci_high = bound}
	}
	return res, true
}

@(private)
_Gev_Profile :: struct {
	x:      []f64,
	y:      f64, // -log(1 - 1/T)
	ll_max: f64,
	crit:   f64,
	z_hat:  f64,
	dir:    f64,
	z:      f64, // the level being profiled
	start:  [2]f64, // (shape, log scale): the last maximum, the next start
	mle:    [2]f64,
}

// deviance - crit at the level z_hat + dir * s (increasing in s >= 0)
@(private)
_gev_profile_gap :: proc(data: rawptr, s: f64) -> f64 {
	p := (^_Gev_Profile)(data)
	p.z = p.z_hat + p.dir * s
	ll, ok := _gev_profile_ll(p)
	if !ok {return math.nan_f64()}
	return 2 * (p.ll_max - ll) - p.crit
}

// the maximum over (shape, log scale) at the level p.z, from the last
// maximum, the fit, or the Gumbel shape 0 (whose support is the whole line)
@(private)
_gev_profile_ll :: proc(p: ^_Gev_Profile) -> (llf: f64, ok: bool) {
	eval :: proc(data: rawptr, theta, grad, hess: []f64) -> (f64, bool) {
		return _gev_profile_eval((^_Gev_Profile)(data), theta, grad, hess)
	}
	starts := [3][2]f64{p.start, p.mle, {0, p.mle[1]}}
	for st in starts {
		theta := []f64{st[0], st[1]}
		ll, _, _, nok := _ml_newton(p, eval, theta, 200)
		if nok {
			p.start = {theta[0], theta[1]}
			return ll, true
		}
	}
	return 0, false
}

// the log-likelihood in (ξ, φ = log σ) with loc = z - σ q(ξ), its gradient,
// and (when hess != nil) the Hessian from central differences of the
// gradient with Richardson extrapolation
@(private)
_gev_profile_eval :: proc(p: ^_Gev_Profile, theta, grad, hess: []f64) -> (f64, bool) {
	grad_at :: proc(p: ^_Gev_Profile, xi, phi: f64, g: ^[2]f64) -> (f64, bool) {
		sg := math.exp(phi)
		q := _gev_std_q(xi, p.y)
		mu := p.z - sg * q
		ll, gm, gp, gx: _Sum
		for v in p.x {
			l, dm, dp, dx, ok := _gev_obs(xi, mu, sg, v)
			if !ok {return 0, false}
			_sum_add(&ll, l)
			_sum_add(&gm, dm)
			_sum_add(&gp, dp)
			_sum_add(&gx, dx)
		}
		// mu depends on ξ and φ: dmu/dξ = -σ q'(ξ), dmu/dφ = -σ q
		if g != nil {
			g[0] = _sum(gx) - sg * _gev_q_dxi(xi, p.y) * _sum(gm)
			g[1] = _sum(gp) - sg * q * _sum(gm)
		}
		return _sum(ll), true
	}
	g: [2]f64
	llf, ok := grad_at(p, theta[0], theta[1], &g)
	if !ok || math.is_nan(llf) || math.is_inf(llf) {return 0, false}
	if grad != nil {grad[0], grad[1] = g[0], g[1]}
	if hess != nil {
		for j in 0 ..< 2 {
			h := 1e-4
			dd: [2][2]f64
			for r in 0 ..< 2 {
				hr := h if r == 0 else 0.5 * h
				tp := [2]f64{theta[0], theta[1]}
				tm := tp
				tp[j] += hr
				tm[j] -= hr
				gp, gm: [2]f64
				if _, okp := grad_at(p, tp[0], tp[1], &gp); !okp {return 0, false}
				if _, okm := grad_at(p, tm[0], tm[1], &gm); !okm {return 0, false}
				for i in 0 ..< 2 {dd[r][i] = (gp[i] - gm[i]) / (2 * hr)}
			}
			for i in 0 ..< 2 {hess[i * 2 + j] = (4 * dd[1][i] - dd[0][i]) / 3}
		}
		s := 0.5 * (hess[1] + hess[2])
		hess[1], hess[2] = s, s
	}
	return llf, true
}

// log density of y under GEV(ξ, μ, σ) and its derivatives in μ, φ = log σ
// and ξ; ok = false outside the support
@(private)
_gev_obs :: proc(xi, mu, sg, y: f64) -> (ll, d_mu, d_phi, d_xi: f64, ok: bool) {
	z := (y - mu) / sg
	l, wv := _log1p_xi_z(xi, y, mu, sg)
	if xi != 0 && !(wv > 0) {return math.inf_f64(-1), 0, 0, 0, false}
	if xi == 0 {l, wv = 0, 1}
	lxi := z if xi == 0 else l / xi
	t := math.exp(-lxi)
	dz := (t - xi - 1) / wv
	ll = -l - lxi - t - math.ln(sg)
	d_mu = -dz / sg
	d_phi = -1 - z * dz
	d_xi = (1 - t) * _xi_term(xi, z, l, wv) - z / wv
	return ll, d_mu, d_phi, d_xi, true
}

// ---------------------------------------------------------------------------
// Non-stationary GEV regression

// Options of gev_regression. The zero value gives 95% intervals.
Gev_Regression_Options :: struct {
	confidence: f64, // level of the intervals (0 = 0.95)
	max_iter:   int, // Newton iterations (0 = 200)
}

Gev_Regression_Result :: struct {
	// "Intercept", the location predictors, "scale_Intercept",
	// "scale_<z>"... (the scale coefficients are on the log scale), "shape"
	names:                     []string,
	n_location:                int, // coefficients of the location model (the first n_location params)
	n_scale:                   int, // then those of log scale; the shape is last
	params:                    []f64,
	std_errors:                []f64, // from the observed information
	statistics:                []f64, // params / std_errors, compared with the standard normal
	p_values:                  []f64, // two-sided
	ci_low:                    []f64,
	ci_high:                   []f64,
	cov:                       []f64, // square, row-major, in the order of params
	location:                  []f64, // fitted location of each observation
	scale:                     []f64, // fitted scale of each observation
	shape:                     f64,
	n:                         int,
	log_likelihood:            f64,
	aic:                       f64,
	bic:                       f64,
	// the stationary GEV (fit_gen_extreme) as the null model: the
	// likelihood-ratio test that all covariate coefficients are 0
	stationary_log_likelihood: f64,
	lr_statistic:              f64,
	lr_df:                     int,
	lr_p_value:                f64,
	iterations:                int,
	converged:                 bool,
}

@(private)
_Gev_Reg :: struct {
	y:      []f64,
	xc, zc: [][]f64, // centred designs, intercept first
	h:      []f64, // difference steps of the parameters
}

// GEV regression of block maxima y: the location is x beta and the log
// scale z gamma (each with an intercept; z = nil for a constant scale), the
// shape is constant. Maximum likelihood by Newton's method from the
// stationary fit, with standard errors from the observed information
// (central differences of the analytic gradient), as ismev and extRemes.
// Returns ok = false for invalid input: lengths that differ, non-finite
// values, collinear columns, fewer than 3 observations per parameter's worth
// (n <= parameters + 2), or a stationary fit that fails.
//
//     yr := [][]f64{years}
//     res, _ := stats.gev_regression(annual_max, yr, {"year"}, nil, nil)
//     defer stats.gev_regression_destroy(&res)
gev_regression :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	z: [][]f64,
	scale_names: []string,
	options := Gev_Regression_Options{},
	allocator := context.allocator,
) -> (
	res: Gev_Regression_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) ||
	   len(scale_names) != len(z) ||
	   n == 0 ||
	   !_all_finite(y) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	for c in z {if len(c) != n || !_all_finite(c) {return {}, false}}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	p, q := len(x) + 1, len(z) + 1
	d := p + q + 1
	if n <= d + 2 {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	m: _Gev_Reg
	m.y = y
	shx, shz: []f64
	m.xc, shx = _centred_design(x, nil, true, n)
	m.zc, shz = _centred_design(z, nil, true, n)
	ones := make([]f64, n, ta)
	for &v in ones {v = 1}
	_, _ = _wqr(m.xc, ones, nil) or_return
	_, _ = _wqr(m.zc, ones, nil) or_return
	st := fit_gen_extreme(y) or_return
	theta := make([]f64, d, ta)
	theta[0] = st.dist.loc
	theta[p] = math.ln(st.dist.scale)
	theta[d - 1] = st.dist.shape
	// steps: 1e-4 of a typical change of each coefficient
	m.h = make([]f64, d, ta)
	sd :: proc(c: []f64) -> f64 {
		s := 0.0
		for v in c {s += v * v}
		return math.sqrt(s / f64(len(c)))
	}
	for j in 0 ..< p {m.h[j] = 1e-4 * st.dist.scale / (1 if j == 0 else sd(m.xc[j]))}
	for j in 0 ..< q {m.h[p + j] = 1e-4 / (1 if j == 0 else sd(m.zc[j]))}
	m.h[d - 1] = 1e-4
	eval :: proc(data: rawptr, theta, grad, hess: []f64) -> (f64, bool) {
		return _gev_reg_eval((^_Gev_Reg)(data), theta, grad, hess)
	}
	max_iter := options.max_iter if options.max_iter > 0 else 200
	llf, iters, conv := _ml_newton(&m, eval, theta, max_iter) or_return
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_ = _gev_reg_eval(&m, theta, grad, hess) or_return
	for &v in hess {v = -v}
	res.params, res.cov = _ml_uncentre(theta, hess, {0, p, d - 1}, {shx, shz, {}}, allocator)
	res.std_errors, res.statistics, res.p_values, res.ci_low, res.ci_high = _ml_table(
		res.params,
		res.cov,
		conf,
		allocator,
	)
	res.n_location, res.n_scale, res.n = p, q, n
	res.shape = theta[d - 1]
	res.iterations, res.converged = iters, conv
	if !_all_finite(res.std_errors) {res.converged = false}
	res.log_likelihood = llf
	res.aic = -2 * llf + 2 * f64(d)
	res.bic = -2 * llf + f64(d) * math.ln(f64(n))
	res.stationary_log_likelihood = st.log_likelihood
	res.lr_df = d - 3
	res.lr_statistic, res.lr_p_value = math.nan_f64(), math.nan_f64()
	if res.lr_df > 0 {
		res.lr_statistic = max(0, 2 * (llf - st.log_likelihood))
		res.lr_p_value = chi_squared_sf(Chi_Squared{f64(res.lr_df)}, res.lr_statistic)
	}
	res.names = make([]string, d, allocator)
	res.names[0] = strings.clone("Intercept", allocator)
	for s, j in names {res.names[j + 1] = strings.clone(s, allocator)}
	res.names[p] = strings.clone("scale_Intercept", allocator)
	for s, j in scale_names {res.names[p + j + 1] = fmt.aprintf("scale_%s", s, allocator = allocator)}
	res.names[d - 1] = strings.clone("shape", allocator)
	res.location = make([]f64, n, allocator)
	res.scale = make([]f64, n, allocator)
	for i in 0 ..< n {
		mu, phi := 0.0, 0.0
		for c, j in m.xc {mu += theta[j] * c[i]}
		for c, j in m.zc {phi += theta[p + j] * c[i]}
		res.location[i], res.scale[i] = mu, math.exp(phi)
	}
	return res, true
}

gev_regression_destroy :: proc(r: ^Gev_Regression_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.location, allocator)
	delete(r.scale, allocator)
	r^ = {}
}

@(private)
_gev_reg_eval :: proc(m: ^_Gev_Reg, theta, grad, hess: []f64) -> (f64, bool) {
	p, q := len(m.xc), len(m.zc)
	d := p + q + 1
	grad_at :: proc(m: ^_Gev_Reg, theta: []f64, g: []f64) -> (f64, bool) {
		p, q := len(m.xc), len(m.zc)
		xi := theta[p + q]
		ll: _Sum
		gs := make([]_Sum, p + q + 1, context.temp_allocator)
		for v, i in m.y {
			mu, phi := 0.0, 0.0
			for c, j in m.xc {mu += theta[j] * c[i]}
			for c, j in m.zc {phi += theta[p + j] * c[i]}
			l, dm, dp, dx, ok := _gev_obs(xi, mu, math.exp(phi), v)
			if !ok {return 0, false}
			_sum_add(&ll, l)
			for c, j in m.xc {_sum_add(&gs[j], dm * c[i])}
			for c, j in m.zc {_sum_add(&gs[p + j], dp * c[i])}
			_sum_add(&gs[p + q], dx)
		}
		for j in 0 ..< len(g) {g[j] = _sum(gs[j])}
		return _sum(ll), true
	}
	ta := context.temp_allocator
	g := make([]f64, d, ta)
	llf, ok := grad_at(m, theta, g)
	if !ok || math.is_nan(llf) || math.is_inf(llf) {return 0, false}
	if grad != nil {copy(grad, g)}
	if hess != nil {
		tp := make([]f64, d, ta)
		gp := make([]f64, d, ta)
		gm := make([]f64, d, ta)
		dd := make([]f64, 2 * d, ta)
		for j in 0 ..< d {
			for r in 0 ..< 2 {
				hr := m.h[j] if r == 0 else 0.5 * m.h[j]
				copy(tp, theta)
				tp[j] += hr
				if _, okp := grad_at(m, tp, gp); !okp {return 0, false}
				tp[j] -= 2 * hr
				if _, okm := grad_at(m, tp, gm); !okm {return 0, false}
				for i in 0 ..< d {dd[r * d + i] = (gp[i] - gm[i]) / (2 * hr)}
			}
			for i in 0 ..< d {hess[i * d + j] = (4 * dd[d + i] - dd[i]) / 3}
		}
		for i in 0 ..< d {
			for j in i + 1 ..< d {
				s := 0.5 * (hess[i * d + j] + hess[j * d + i])
				hess[i * d + j], hess[j * d + i] = s, s
			}
		}
	}
	return llf, true
}

// The GEV distribution of an observation with location predictors x_row
// (in the order of the fit's x, without the intercept) and scale predictors
// z_row (nil for a constant scale).
gev_regression_distribution :: proc(
	r: ^Gev_Regression_Result,
	x_row: []f64,
	z_row: []f64 = nil,
) -> (
	d: Gen_Extreme,
	ok: bool,
) {
	if len(x_row) != r.n_location - 1 || len(z_row) != r.n_scale - 1 {return {}, false}
	mu := r.params[0]
	for v, j in x_row {mu += r.params[j + 1] * v}
	phi := r.params[r.n_location]
	for v, j in z_row {phi += r.params[r.n_location + j + 1] * v}
	return Gen_Extreme{r.shape, mu, math.exp(phi)}, true
}

// The T-block return level at the predictors x_row, z_row (as
// gev_regression_distribution) with its delta-method interval: the
// "effective" return level of that year's climate, say.
gev_regression_return_level :: proc(
	r: ^Gev_Regression_Result,
	period: f64,
	x_row: []f64,
	z_row: []f64 = nil,
	confidence := 0.95,
) -> (
	res: Return_Level,
	ok: bool,
) {
	if !(period > 1) || math.is_inf(period) || !_valid_confidence(confidence) {return {}, false}
	dist := gev_regression_distribution(r, x_row, z_row) or_return
	y := _return_y(period)
	q := _gev_std_q(dist.shape, y)
	d := len(r.params)
	w.TEMP_GUARD()
	g := make([]f64, d, context.temp_allocator)
	g[0] = 1
	for v, j in x_row {g[j + 1] = v}
	p := r.n_location
	g[p] = dist.scale * q
	for v, j in z_row {g[p + j + 1] = dist.scale * q * v}
	g[d - 1] = dist.scale * _gev_q_dxi(dist.shape, y)
	v := 0.0
	for i in 0 ..< d {for j in 0 ..< d {v += g[i] * r.cov[i * d + j] * g[j]}}
	if !(v >= 0) {return {}, false}
	res.period, res.method = period, .Delta
	res.level = dist.loc + dist.scale * q
	res.std_error = math.sqrt(v)
	c := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	res.ci_low, res.ci_high = res.level - c * res.std_error, res.level + c * res.std_error
	return res, true
}
