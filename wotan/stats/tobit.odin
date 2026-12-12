package stats

import w "../core"
import opt "../optimize"
import "core:math"
import "core:strings"

// Tobit regression, the censored normal linear model (R's AER::tobit, which
// is survival::survreg with a Gaussian distribution; Stata's tobit): the
// latent y* = x beta + offset + sigma e with standard normal e is observed
// as the lower limit when y* <= left, the upper limit when y* >= right, and
// as y* otherwise. Fitted by Newton's method in (beta, log sigma) with the
// analytic Hessian to the exact maximum; standard errors from the inverse
// observed information.

Tobit_Censoring :: enum {
	Left, // y <= left is censored (the zero value: AER's default, left = 0)
	Right, // y >= right is censored
	Both,
}

// Options of tobit and tobit_from_df. The zero value censors from below at
// 0, fits an intercept and gives 95% intervals.
Tobit_Options :: struct {
	censoring:    Tobit_Censoring,
	left:         f64, // lower limit (Left, Both)
	right:        f64, // upper limit (Right, Both)
	weights:      []f64, // frequency weights >= 0 (nil = 1)
	offset:       []f64, // added to x beta (nil = 0)
	no_intercept: bool,
	confidence:   f64, // level of the intervals (0 = 0.95)
	max_iter:     int, // Newton iterations (0 = 200)
}

Tobit_Result :: struct {
	names:               []string, // "Intercept", the predictors, "log(scale)"
	params:              []f64, // beta, then log(sigma)
	std_errors:          []f64,
	statistics:          []f64, // params / std_errors, compared with the standard normal
	p_values:            []f64, // two-sided
	ci_low:              []f64,
	ci_high:             []f64,
	cov:                 []f64, // square, row-major, in the order of params
	scale:               f64, // sigma
	fitted:              []f64, // latent mean x beta + offset of each observation
	n:                   int, // observations (rows)
	nobs:                f64, // sum of the weights
	n_left:              int, // rows censored from below
	n_right:             int, // rows censored from above
	n_uncensored:        int,
	df_resid:            f64, // nobs - len(params)
	log_likelihood:      f64,
	null_log_likelihood: f64, // intercept only (NaN without an intercept)
	lr_statistic:        f64, // 2 (llf - llf_null), chi-squared on the slopes' degrees of freedom
	lr_p_value:          f64,
	wald_statistic:      f64, // all slopes zero (as AER's summary), same degrees of freedom
	wald_p_value:        f64,
	aic:                 f64,
	bic:                 f64, // with log(nobs)
	iterations:          int,
	converged:           bool, // false when the maximum is at infinity (sigma collapsing to 0)
}

// Fits the responses y on the columns x[j] named names[j]. Returns ok =
// false for invalid input: lengths that differ, non-finite values, left >=
// right, neither an uncensored value nor values at both limits, negative weights, collinear columns,
// fewer observations than parameters.
//
//     res, _ := stats.tobit(hours, {age, educ}, {"age", "educ"})
//     defer stats.tobit_destroy(&res)
tobit :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	options := Tobit_Options{},
	allocator := context.allocator,
) -> (
	res: Tobit_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || n == 0 || !_all_finite(y) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	o := options
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	if o.offset != nil && (len(o.offset) != n || !_all_finite(o.offset)) {return {}, false}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	lo := o.left if o.censoring != .Right else math.inf_f64(-1)
	hi := o.right if o.censoring != .Left else math.inf_f64(1)
	if math.is_nan(lo) || math.is_nan(hi) || !(lo < hi) {return {}, false}
	icpt := !o.no_intercept
	k0 := 1 if icpt else 0
	p := len(x) + k0
	if p == 0 {return {}, false}
	d := p + 1
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	// with an intercept the responses and limits are shifted by their mean
	// (added back to the intercept), so that y - eta does not lose digits
	// for data far from 0
	ysh := 0.0
	if icpt {
		cn := _center(y)
		ysh = cn.c + cn.m
	}
	m := _Tobit {
		n      = n,
		y      = make([]f64, n, ta),
		wt     = o.weights,
		off    = o.offset,
		lo     = lo - ysh,
		hi     = hi - ysh,
		status = make([]i8, n, ta),
	}
	for v, i in y {m.y[i] = v - ysh}
	wq := make([]f64, n, ta)
	nobs, nunc, nlo, nhi := 0.0, 0.0, 0.0, 0.0
	for i in 0 ..< n {
		wq[i] = o.weights[i] if o.weights != nil else 1
		nobs += wq[i]
		if y[i] <= lo {
			m.status[i] = -1
			res.n_left += 1
			nlo += wq[i]
		} else if y[i] >= hi {
			m.status[i] = 1
			res.n_right += 1
			nhi += wq[i]
		} else {
			res.n_uncensored += 1
			nunc += wq[i]
		}
	}
	// sigma is identified by uncensored values, or by values at both limits
	if !(nunc > 0 || nlo > 0 && nhi > 0) || nobs <= f64(d) {return {}, false}
	shift: []f64
	m.cols, shift = _centred_design(x, nil, icpt, n)
	_, _ = _wqr(m.cols, wq, nil) or_return
	max_iter := o.max_iter if o.max_iter > 0 else 200
	theta, llf, iters, conv := _tobit_fit(&m, wq, max_iter) or_return
	if _scale_collapsed(math.exp(theta[p]), m.y, wq) {conv = false}

	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_tobit_eval(&m, theta, grad, hess)
	for &v in hess {v = -v}
	res.params, res.cov = _ml_uncentre(theta, hess, {0}, {shift}, allocator)
	if icpt {res.params[0] += ysh}
	res.std_errors, res.statistics, res.p_values, res.ci_low, res.ci_high = _ml_table(
		res.params,
		res.cov,
		conf,
		allocator,
	)
	res.scale = math.exp(theta[p])
	res.n, res.nobs = n, nobs
	res.df_resid = nobs - f64(d)
	res.iterations, res.converged = iters, conv
	// a singular information (flat in some direction, as where the
	// probabilities saturate) means the maximum is at infinity
	if !_all_finite(res.std_errors) {res.converged = false}
	res.log_likelihood = llf
	res.aic = -2 * llf + 2 * f64(d)
	res.bic = -2 * llf + f64(d) * math.ln(nobs)
	res.names = make([]string, d, allocator)
	if icpt {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + k0] = strings.clone(s, allocator)}
	res.names[p] = strings.clone("log(scale)", allocator)
	res.fitted = make([]f64, n, allocator)
	for i in 0 ..< n {
		e := 0.0
		for c, j in m.cols {e += theta[j] * c[i]}
		res.fitted[i] = e + ysh + (o.offset[i] if o.offset != nil else 0)
	}
	// tests of all slopes: likelihood ratio against the intercept-only model
	// and Wald
	nan := math.nan_f64()
	res.null_log_likelihood, res.lr_statistic, res.lr_p_value = nan, nan, nan
	res.wald_statistic, res.wald_p_value = nan, nan
	df := p - k0
	if icpt {
		m0 := m
		m0.cols = m.cols[:1]
		if _, l0, _, _, nok := _tobit_fit(&m0, wq, max_iter); nok {
			res.null_log_likelihood = l0
			if df > 0 {
				res.lr_statistic = 2 * (llf - l0)
				res.lr_p_value = chi_squared_sf(Chi_Squared{f64(df)}, res.lr_statistic)
			}
		}
	}
	if df > 0 {
		vs := make([]f64, df * df, ta)
		for a in 0 ..< df {for b in 0 ..< df {vs[a * df + b] = res.cov[(a + k0) * d + b + k0]}}
		vi := make([]f64, df * df, ta)
		if _spd_inverse(vs, vi, df) {
			s := 0.0
			for a in 0 ..< df {for b in 0 ..< df {s += res.params[a + k0] * vi[a * df + b] * res.params[b + k0]}}
			res.wald_statistic = s
			res.wald_p_value = chi_squared_sf(Chi_Squared{f64(df)}, s)
		}
	}
	return res, true
}

// tobit on DataFrame columns: response and predictors as in glm_from_df
// (String predictors become dummy columns name[T.label]); weights and offset
// name optional numeric columns, whose options are then ignored. Rows with
// a null in any used column are dropped.
tobit_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	options := Tobit_Options{},
	weights := "",
	offset := "",
	allocator := context.allocator,
) -> (
	res: Tobit_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	y, cols, nm, wv, ov := _regression_frame(df, response, predictors, weights, offset) or_return
	o := options
	o.weights, o.offset = wv, ov
	return tobit(y, cols, nm, o, allocator)
}

tobit_destroy :: proc(r: ^Tobit_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.fitted, allocator)
	r^ = {}
}

// Latent means x beta + offset for new observations: x[j] holds predictor
// j as in the fit (without the intercept column); offset is nil or one
// value per observation.
tobit_predict :: proc(
	r: ^Tobit_Result,
	x: [][]f64,
	offset: []f64 = nil,
	allocator := context.allocator,
) -> (
	pred: []f64,
	ok: bool,
) {
	p := len(r.params) - 1
	k0 := p - len(x)
	if k0 < 0 || k0 > 1 {return nil, false}
	n := len(x[0]) if len(x) > 0 else (len(offset) if offset != nil else 1)
	for c in x {if len(c) != n {return nil, false}}
	if offset != nil && len(offset) != n {return nil, false}
	pred = make([]f64, n, allocator)
	for i in 0 ..< n {
		e := r.params[0] if k0 == 1 else 0
		for c, j in x {e += r.params[j + k0] * c[i]}
		pred[i] = e + (offset[i] if offset != nil else 0)
	}
	return pred, true
}

// ---------------------------------------------------------------------------
// internals

@(private)
_Tobit :: struct {
	n:      int,
	y:      []f64,
	cols:   [][]f64, // centred design
	wt:     []f64,
	off:    []f64,
	lo, hi: f64,
	status: []i8, // -1 censored below, 1 above, 0 observed
}

// log Phi(u), the Mills ratio lambda = phi(u) / Phi(u) and u + lambda (which
// cancels for u -> -infinity: there from the asymptotic series)
@(private)
_mills :: proc(u: f64) -> (log_cdf, lambda, u_plus: f64) {
	if u > -30 {
		c := normal_cdf(STANDARD_NORMAL, u)
		lambda = normal_pdf(STANDARD_NORMAL, u) / c
		return math.ln(c), lambda, u + lambda
	}
	// Phi(u) = phi(u) / (-u) s, s = 1 - 1/u^2 + 3/u^4 - ...
	u2 := u * u
	t, s1 := 1.0, 0.0
	for k in 1 ..= 12 {
		t *= -f64(2 * k - 1) / u2
		s1 += t
	}
	s := 1 + s1
	return _log_ndtr(u), -u / s, u * s1 / s
}

// log-likelihood, gradient and Hessian at theta = (beta, log sigma)
@(private)
_tobit_eval :: proc(m: ^_Tobit, theta, grad, hess: []f64) -> (llf: f64, ok: bool) {
	p := len(m.cols)
	d := p + 1
	tau := theta[p]
	sigma := math.exp(tau)
	if sigma == 0 || math.is_inf(sigma) {return 0, false}
	xi := make([]f64, p, context.temp_allocator)
	if grad != nil {for &v in grad {v = 0}; for &v in hess {v = 0}}
	ll: _Sum
	half_log_2pi := 0.5 * math.ln(2 * math.PI)
	for i in 0 ..< m.n {
		wi := m.wt[i] if m.wt != nil else 1
		if wi == 0 {continue}
		eta := 0.0
		for c, j in m.cols {xi[j] = c[i]; eta += theta[j] * c[i]}
		if m.off != nil {eta += m.off[i]}
		l, le, lee, lt, let, ltt: f64
		if m.status[i] == 0 {
			z := (m.y[i] - eta) / sigma
			l = -tau - 0.5 * z * z - half_log_2pi
			le, lee = z / sigma, -1 / (sigma * sigma)
			lt, let, ltt = z * z - 1, -2 * z / sigma, -2 * z * z
		} else {
			// log Phi(u), u = s (eta - limit) / sigma
			s := f64(m.status[i])
			lim := m.lo if s < 0 else m.hi
			u := s * (eta - lim) / sigma
			lc, lam, upl := _mills(u)
			l = lc
			q := u * upl - 1
			le, lee = s * lam / sigma, -lam * upl / (sigma * sigma)
			lt, let, ltt = -lam * u, s * lam / sigma * q, -lam * u * q
		}
		if !(l > math.inf_f64(-1)) {return 0, false}
		_sum_add(&ll, wi * l)
		if grad == nil {continue}
		for a in 0 ..< p {
			grad[a] += wi * le * xi[a]
			c := wi * lee * xi[a]
			row := hess[a * d:]
			for b in a ..< p {row[b] += c * xi[b]}
			row[p] += wi * let * xi[a]
		}
		grad[p] += wi * lt
		hess[p * d + p] += wi * ltt
	}
	if hess != nil {for a in 0 ..< d {for b in 0 ..< a {hess[a * d + b] = hess[b * d + a]}}}
	return _sum(ll), true
}

// least squares start (all observations as observed), then Newton
@(private)
_tobit_fit :: proc(
	m: ^_Tobit,
	wq: []f64,
	max_iter: int,
) -> (
	theta: []f64,
	llf: f64,
	iters: int,
	conv: bool,
	ok: bool,
) {
	p := len(m.cols)
	ta := context.temp_allocator
	theta = make([]f64, p + 1, ta)
	z := make([]f64, m.n, ta)
	for i in 0 ..< m.n {z[i] = m.y[i] - (m.off[i] if m.off != nil else 0)}
	r, qz := _wqr(m.cols, wq, z) or_return
	for j := p - 1; j >= 0; j -= 1 {
		s := qz[j]
		for k in j + 1 ..< p {s -= r[j * p + k] * theta[k]}
		theta[j] = s / r[j * p + j]
	}
	ss, sw := 0.0, 0.0
	for i in 0 ..< m.n {
		e := z[i]
		for c, j in m.cols {e -= theta[j] * c[i]}
		ss += wq[i] * e * e
		sw += wq[i]
	}
	theta[p] = 0.5 * math.ln(ss / sw) if ss > 0 else 0
	eval :: proc(theta, grad, hess: []f64, data: rawptr) -> (f64, bool) {
		return _tobit_eval((^_Tobit)(data), theta, grad, hess)
	}
	nr := opt.newton_maximize(eval, theta, m, {max_iter = max_iter})
	if !nr.ok {return}
	llf, iters, conv = nr.f, nr.iterations, nr.converged
	return theta, llf, iters, conv, true
}
