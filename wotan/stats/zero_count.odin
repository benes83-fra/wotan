package stats

import w "../core"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Zero-inflated and hurdle count regression (R's pscl::zeroinfl and
// pscl::hurdle; statsmodels' ZeroInflatedPoisson and
// ZeroInflatedNegativeBinomialP). Both add a binary "zero part" with its
// own regressors z to a Poisson, negative binomial or geometric count model
// with mean mu = exp(x beta + offset):
//
//     zero-inflated:  P(Y = 0) = pi + (1 - pi) f(0),  P(Y = y) = (1 - pi) f(y),
//                     pi = F(z gamma) the probability of an excess zero;
//     hurdle:         P(Y = 0) = 1 - F(z gamma),  P(Y = y) = F(z gamma) f(y) / (1 - f(0)),
//                     F(z gamma) the probability of a positive count.
//
// F is the inverse link of the zero part (logit by default). The
// negative binomial has size theta and variance mu + mu^2 / theta; its
// log(theta) is estimated with the coefficients. Both models are fitted by
// Newton's method with the analytic Hessian to the exact maximum (pscl
// stops BFGS at a relative change of 1e-8), and the standard errors come
// from the inverse observed information.

Count_Dist :: enum {
	Poisson,
	Negative_Binomial, // NB2: variance mu + mu^2 / theta
	Geometric, // the negative binomial with theta = 1
}

// Options of zeroinfl and hurdle. The zero value fits a Poisson count part
// and a logit zero part, both with an intercept, and gives 95% intervals.
Zero_Count_Options :: struct {
	dist:              Count_Dist,
	link:              Ordinal_Link, // inverse link F of the zero part (zero value: logit)
	weights:           []f64, // frequency weights >= 0 (nil = 1)
	offset:            []f64, // added to x beta (nil = 0)
	zero_offset:       []f64, // added to z gamma (nil = 0)
	no_intercept:      bool, // count part without the constant
	zero_no_intercept: bool, // zero part without the constant
	confidence:        f64, // level of the intervals (0 = 0.95)
	max_iter:          int, // Newton iterations (0 = 500)
}

Zero_Count_Result :: struct {
	hurdle:         bool, // true for hurdle, false for zeroinfl
	dist:           Count_Dist,
	link:           Ordinal_Link,
	// "count_Intercept", "count_<x>"..., "zero_Intercept", "zero_<z>"...,
	// and "log(theta)" last for the negative binomial
	names:          []string,
	n_count:        int, // coefficients of the count part (the first n_count params)
	n_zero:         int, // coefficients of the zero part (the next n_zero)
	params:         []f64,
	std_errors:     []f64,
	statistics:     []f64, // params / std_errors, compared with the standard normal
	p_values:       []f64, // two-sided
	ci_low:         []f64,
	ci_high:        []f64,
	cov:            []f64, // square, row-major, in the order of params
	theta:          f64, // negative binomial size (1 for geometric, +Inf for Poisson)
	fitted:         []f64, // E(Y) of each observation
	zero_prob:      []f64, // P(Y = 0) of each observation
	count_mean:     []f64, // mu = exp(x beta + offset)
	n:              int, // observations (rows)
	nobs:           f64, // sum of the weights
	df_resid:       f64, // nobs - len(params)
	log_likelihood: f64,
	aic:            f64, // -2 llf + 2 len(params)
	bic:            f64, // with log(nobs)
	iterations:     int,
	converged:      bool, // false when the maximum is at infinity
}

// Zero-inflated count model of the counts y (non-negative integers, some
// of them 0) with count regressors x[j] named names[j] and zero-part
// regressors z[j] named zero_names[j] (pass the same columns twice to use
// the same regressors in both parts, nil for an intercept-only zero part).
// Returns ok = false for invalid input: lengths that differ, non-finite
// values, negative or fractional counts, no zero or no positive count,
// negative weights, collinear columns, fewer observations than parameters.
//
//     res, _ := stats.zeroinfl(visits, {age, chronic}, {"age", "chronic"}, {age}, {"age"}, {dist = .Negative_Binomial})
//     defer stats.zero_count_destroy(&res)
zeroinfl :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	z: [][]f64,
	zero_names: []string,
	options := Zero_Count_Options{},
	allocator := context.allocator,
) -> (
	res: Zero_Count_Result,
	ok: bool,
) {
	return _zero_count(y, x, names, z, zero_names, options, false, allocator)
}

// Hurdle model: a binary model of y > 0 and a zero-truncated count model of
// the positive counts. Arguments and ok as for zeroinfl.
hurdle :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	z: [][]f64,
	zero_names: []string,
	options := Zero_Count_Options{},
	allocator := context.allocator,
) -> (
	res: Zero_Count_Result,
	ok: bool,
) {
	return _zero_count(y, x, names, z, zero_names, options, true, allocator)
}

// zeroinfl on DataFrame columns: response is a numeric count column,
// predictors and zero_predictors name the columns of the two parts (String
// columns become dummy columns name[T.label] against their first label).
// weights, offset (count part) and zero_offset name optional numeric
// columns; the corresponding options are ignored. Rows with a null in any
// used column are dropped.
zeroinfl_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	zero_predictors: []string,
	options := Zero_Count_Options{},
	weights := "",
	offset := "",
	zero_offset := "",
	allocator := context.allocator,
) -> (
	res: Zero_Count_Result,
	ok: bool,
) {
	return _zero_count_df(
		df,
		response,
		predictors,
		zero_predictors,
		options,
		weights,
		offset,
		zero_offset,
		false,
		allocator,
	)
}

// hurdle on DataFrame columns, as zeroinfl_from_df.
hurdle_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	zero_predictors: []string,
	options := Zero_Count_Options{},
	weights := "",
	offset := "",
	zero_offset := "",
	allocator := context.allocator,
) -> (
	res: Zero_Count_Result,
	ok: bool,
) {
	return _zero_count_df(
		df,
		response,
		predictors,
		zero_predictors,
		options,
		weights,
		offset,
		zero_offset,
		true,
		allocator,
	)
}

zero_count_destroy :: proc(r: ^Zero_Count_Result, allocator := context.allocator) {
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
	delete(r.zero_prob, allocator)
	delete(r.count_mean, allocator)
	r^ = {}
}

// E(Y) and P(Y = 0) for new observations: x and z hold the regressors of
// the two parts as in the fit (without intercept columns), offset and
// zero_offset are nil or one value per observation.
zero_count_predict :: proc(
	r: ^Zero_Count_Result,
	x: [][]f64,
	z: [][]f64,
	offset: []f64 = nil,
	zero_offset: []f64 = nil,
	allocator := context.allocator,
) -> (
	mean: []f64,
	zero_prob: []f64,
	ok: bool,
) {
	p, q := r.n_count, r.n_zero
	kx := p - len(x)
	kz := q - len(z)
	if kx < 0 || kx > 1 || kz < 0 || kz > 1 {return nil, nil, false}
	n := -1
	for c in x {if n < 0 {n = len(c)}; if len(c) != n {return nil, nil, false}}
	for c in z {if n < 0 {n = len(c)}; if len(c) != n {return nil, nil, false}}
	if n <
	   0 {n = len(offset) if offset != nil else (len(zero_offset) if zero_offset != nil else 1)}
	if offset != nil && len(offset) != n ||
	   zero_offset != nil && len(zero_offset) != n {return nil, nil, false}
	theta := r.theta
	tau := math.ln(theta)
	mean = make([]f64, n, allocator)
	zero_prob = make([]f64, n, allocator)
	for i in 0 ..< n {
		eta := r.params[0] if kx == 1 else 0
		for c, j in x {eta += r.params[j + kx] * c[i]}
		if offset != nil {eta += offset[i]}
		ez := r.params[p] if kz == 1 else 0
		for c, j in z {ez += r.params[p + j + kz] * c[i]}
		if zero_offset != nil {ez += zero_offset[i]}
		mu := math.exp(eta)
		g, _ := _zc_count(r.dist, 0, eta, tau)
		F, S := _ord_cdf(r.link, ez)
		if r.hurdle {
			mean[i] = F * mu / -expm1(g)
			zero_prob[i] = S
		} else {
			mean[i] = S * mu
			zero_prob[i] = F + S * math.exp(g)
		}
	}
	return mean, zero_prob, true
}

// ---------------------------------------------------------------------------
// internals

// log f(y) of the count distribution with log mean eta and log size tau
// (negative binomial), and its derivatives
// d = (d/deta, d2/deta2, d/dtau, d2/deta dtau, d2/dtau2)
@(private)
_zc_count :: proc(dist: Count_Dist, y, eta, tau: f64) -> (lf: f64, d: [5]f64) {
	mu := math.exp(eta)
	if dist == .Poisson {
		lf = -mu if y == 0 else poisson_logpmf(Poisson{mu}, y)
		d[0], d[1] = y - mu, -mu
		return
	}
	theta := 1.0 if dist == .Geometric else math.exp(tau)
	r := mu / theta
	if y == 0 {
		lf = -theta * math.log1p(r)
	} else {
		lf = math.ln(theta / (theta + y)) + _log_dbinom(theta, theta + y, 1 / (1 + r), r / (1 + r))
	}
	d[0] = (y - mu) / (1 + r)
	d[1] = -(y + theta) * r / ((1 + r) * (1 + r))
	if dist == .Geometric {return}
	// d/dtau = theta k and d2/dtau2 = theta k + theta^2 k' with
	//     k   = psi(y + theta) - psi(theta) - log(1 + r) + (mu - y) / (theta + mu),
	//     k'  = psi'(y + theta) - psi'(theta) + mu / (theta (theta + mu)) - (mu - y) / (theta + mu)^2.
	// Their terms are O(1 / theta) but the sums O(1 / theta^2) and
	// O(1 / theta), so for y <= 200 both are written as sums of terms of
	// the final order (accurate as theta -> infinity):
	//     k           = -(1/theta) sum j / (theta + j) - log1pmx(r) - r^2 / (1 + r) + (y / theta) r / (1 + r),
	//     theta^2 k'  = sum j (2 theta + j) / (theta + j)^2 + mu r / (1 + r)^2 - y r (2 + r) / (1 + r)^2,
	// sums over j = 0 .. y - 1.
	q2 := (1 + r) * (1 + r)
	k, t2: f64
	if y <= 200 {
		sj, s2 := 0.0, 0.0
		for j in 1 ..< int(y) {
			fj := f64(j)
			sj += fj / (theta + fj)
			s2 += fj * (2 * theta + fj) / ((theta + fj) * (theta + fj))
		}
		k = -sj / theta - log1pmx(r) - r * r / (1 + r) + (y / theta) * r / (1 + r)
		t2 = s2 + mu * r / q2 - y * r * (2 + r) / q2
	} else {
		s1 := digamma(y + theta) - digamma(theta)
		k = s1 - math.log1p(r) + (r - y / theta) / (1 + r)
		t2 =
			theta * theta * (trigamma(y + theta) - trigamma(theta)) +
			theta * r / (1 + r) -
			(theta * r - y) / q2
	}
	d[2] = theta * k
	d[3] = r * (y - mu) / q2
	d[4] = d[2] + t2
	return
}

@(private)
_Zc_Mode :: enum {
	Full,
	Count_Start, // count regression (start_dist) of y on x
	Zero_Start, // binary regression of the zero indicator on z
}

@(private)
_Zc :: struct {
	n, p, q:    int,
	hurdle:     bool,
	dist:       Count_Dist,
	link:       Ordinal_Link,
	mode:       _Zc_Mode,
	start_dist: Count_Dist, // distribution of the Count_Start mode
	y:          []f64,
	xc, zc:     [][]f64, // centred designs of the two parts
	wt:         []f64,
	off:        []f64,
	zoff:       []f64,
}

// number of parameters of the current mode
@(private)
_zc_dim :: proc(m: ^_Zc) -> int {
	switch m.mode {
	case .Count_Start:
		return m.p + (1 if m.start_dist == .Negative_Binomial else 0)
	case .Zero_Start:
		return m.q
	case .Full:
	}
	return m.p + m.q + (1 if m.dist == .Negative_Binomial else 0)
}

// index of log(theta) in the parameters of the current mode (-1 = none)
@(private)
_zc_tau_index :: proc(m: ^_Zc) -> int {
	if m.mode == .Full && m.dist == .Negative_Binomial {return m.p + m.q}
	if m.mode == .Count_Start && m.start_dist == .Negative_Binomial {return m.p}
	return -1
}

// theta beyond 1e8 times the largest mean: the negative binomial is
// numerically Poisson, the maximum is the Poisson limit theta = infinity
@(private)
_zc_theta_infinite :: proc(m: ^_Zc, theta: []f64) -> bool {
	it := _zc_tau_index(m)
	if it < 0 || m.mode == .Zero_Start {return false}
	mx := 0.0
	for i in 0 ..< m.n {
		eta := 0.0
		for c, j in m.xc {eta += theta[j] * c[i]}
		if m.off != nil {eta += m.off[i]}
		mx = max(mx, eta)
	}
	return theta[it] > math.ln(f64(1e8)) + max(0, mx)
}

// log-likelihood, gradient and Hessian at theta (centred coordinates);
// ok = false when a probability is 0
@(private)
_zc_eval :: proc(m: ^_Zc, theta, grad, hess: []f64) -> (llf: f64, ok: bool) {
	n, p, q := m.n, m.p, m.q
	d := _zc_dim(m)
	ta := context.temp_allocator
	xi := make([]f64, p, ta)
	zi := make([]f64, q, ta)
	// index of the first count, zero and tau parameter (-1 = absent)
	ix := 0 if m.mode != .Zero_Start else -1
	iz := (p if m.mode == .Full else 0) if m.mode != .Count_Start else -1
	it := _zc_tau_index(m)
	tau := theta[it] if it >= 0 else 0
	if grad != nil {for &v in grad {v = 0}; for &v in hess {v = 0}}
	ll: _Sum
	for i in 0 ..< n {
		wi := m.wt[i] if m.wt != nil else 1
		if wi == 0 {continue}
		y := m.y[i]
		eta, ez := 0.0, 0.0
		if ix >= 0 {
			for c, j in m.xc {xi[j] = c[i]; eta += theta[ix + j] * c[i]}
			if m.off != nil {eta += m.off[i]}
		}
		if iz >= 0 {
			for c, j in m.zc {zi[j] = c[i]; ez += theta[iz + j] * c[i]}
			if m.zoff != nil {ez += m.zoff[i]}
		}
		// per-observation derivatives in eta (e), the zero predictor (z) and tau (t)
		l, le, lee, lz, lzz, lt, let, ltt, lez, lzt: f64
		switch m.mode {
		case .Count_Start:
			lf, cd := _zc_count(m.start_dist, y, eta, tau)
			l = lf
			le, lee, lt, let, ltt = cd[0], cd[1], cd[2], cd[3], cd[4]
		case .Zero_Start:
			F, S := _ord_cdf(m.link, ez)
			f, fp := _ord_density(m.link, ez)
			if (y > 0) == m.hurdle {
				l = math.ln(F)
				lz = f / F
				lzz = fp / F - lz * lz
			} else {
				l = math.ln(S)
				lz = -f / S
				lzz = -fp / S - lz * lz
			}
		case .Full:
			F, S := _ord_cdf(m.link, ez)
			f, fp := _ord_density(m.link, ez)
			if m.hurdle {
				if y > 0 {
					g, gd := _zc_count(m.dist, 0, eta, tau)
					l = math.ln(F)
					lz = f / F
					lzz = fp / F - lz * lz
					lf, cd := _zc_count(m.dist, y, eta, tau)
					om := -expm1(g)
					rho := math.exp(g) / om
					l += lf - math.ln(om)
					rr := rho * (1 + rho)
					le = cd[0] + rho * gd[0]
					lee = cd[1] + rho * gd[1] + rr * gd[0] * gd[0]
					lt = cd[2] + rho * gd[2]
					let = cd[3] + rho * gd[3] + rr * gd[0] * gd[2]
					ltt = cd[4] + rho * gd[4] + rr * gd[2] * gd[2]
				} else {
					l = math.ln(S)
					lz = -f / S
					lzz = -fp / S - lz * lz
				}
			} else if y > 0 {
				lf, cd := _zc_count(m.dist, y, eta, tau)
				l = math.ln(S) + lf
				lz = -f / S
				lzz = -fp / S - lz * lz
				le, lee, lt, let, ltt = cd[0], cd[1], cd[2], cd[3], cd[4]
			} else {
				g, gd := _zc_count(m.dist, 0, eta, tau)
				eg := math.exp(g)
				L := F + S * eg
				l = math.ln(L)
				A := S * eg / L // posterior probability of the count state
				B := F / L
				le = A * gd[0]
				lt = A * gd[2]
				lee = A * gd[1] + A * B * gd[0] * gd[0]
				let = A * gd[3] + A * B * gd[0] * gd[2]
				ltt = A * gd[4] + A * B * gd[2] * gd[2]
				om := -expm1(g)
				lz = f * om / L
				lzz = fp * om / L - lz * lz
				lez = -f * eg * gd[0] / L - lz * le
				lzt = -f * eg * gd[2] / L - lz * lt
			}
		}
		if !(l > math.inf_f64(-1)) || math.is_nan(l) {return 0, false}
		_sum_add(&ll, wi * l)
		if grad == nil {continue}
		if ix >= 0 {
			for a in 0 ..< p {
				grad[ix + a] += wi * le * xi[a]
				c := wi * lee * xi[a]
				row := hess[(ix + a) * d:]
				for b in a ..< p {row[ix + b] += c * xi[b]}
				if iz >= 0 {
					c2 := wi * lez * xi[a]
					for b in 0 ..< q {row[iz + b] += c2 * zi[b]}
				}
				if it >= 0 {row[it] += wi * let * xi[a]}
			}
		}
		if iz >= 0 {
			for a in 0 ..< q {
				grad[iz + a] += wi * lz * zi[a]
				c := wi * lzz * zi[a]
				row := hess[(iz + a) * d:]
				for b in a ..< q {row[iz + b] += c * zi[b]}
				if it >= 0 {row[it] += wi * lzt * zi[a]}
			}
		}
		if it >= 0 {
			grad[it] += wi * lt
			hess[it * d + it] += wi * ltt
		}
	}
	if hess != nil {
		for a in 0 ..< d {for b in 0 ..< a {hess[a * d + b] = hess[b * d + a]}}
	}
	return _sum(ll), true
}

// damped Newton to the maximum, stopping when theta runs to infinity
@(private)
_zc_newton :: proc(
	m: ^_Zc,
	theta: []f64,
	max_iter: int,
) -> (
	llf: f64,
	iters: int,
	converged: bool,
	ok: bool,
) {
	eval :: proc(theta, grad, hess: []f64, data: rawptr) -> (f64, bool) {
		return _zc_eval((^_Zc)(data), theta, grad, hess)
	}
	stop :: proc(theta: []f64, data: rawptr) -> bool {
		return _zc_theta_infinite((^_Zc)(data), theta)
	}
	r := opt.newton_maximize(eval, theta, m, {max_iter = max_iter, stop = stop})
	return r.f, r.iterations, r.converged, r.ok
}

@(private)
_zero_count :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	z: [][]f64,
	zero_names: []string,
	o: Zero_Count_Options,
	is_hurdle: bool,
	allocator := context.allocator,
) -> (
	res: Zero_Count_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || len(zero_names) != len(z) || n == 0 {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	for c in z {if len(c) != n || !_all_finite(c) {return {}, false}}
	for v in y {if !(v >= 0) || math.is_inf(v) || v != math.floor(v) {return {}, false}}
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	for off in ([2][]f64{o.offset, o.zero_offset}) {
		if off != nil && (len(off) != n || !_all_finite(off)) {return {}, false}
	}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	icx, icz := !o.no_intercept, !o.zero_no_intercept
	kx, kz := 1 if icx else 0, 1 if icz else 0
	p, q := len(x) + kx, len(z) + kz
	if p == 0 || q == 0 {return {}, false}
	nb := o.dist == .Negative_Binomial
	d := p + q + (1 if nb else 0)
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	wq := make([]f64, n, ta)
	nobs, n0, n1, sy := 0.0, 0.0, 0.0, 0.0
	for i in 0 ..< n {
		wq[i] = o.weights[i] if o.weights != nil else 1
		nobs += wq[i]
		if y[i] == 0 {n0 += wq[i]} else {n1 += wq[i]; sy += wq[i] * y[i]}
	}
	if !(n0 > 0) || !(n1 > 0) || nobs <= f64(d) {return {}, false}
	m := _Zc {
		n      = n,
		p      = p,
		q      = q,
		hurdle = is_hurdle,
		dist   = o.dist,
		link   = o.link,
		y      = y,
		wt     = o.weights,
		off    = o.offset,
		zoff   = o.zero_offset,
	}
	shx, shz: []f64
	m.xc, shx = _centred_design(x, nil, icx, n)
	m.zc, shz = _centred_design(z, nil, icz, n)
	_, _ = _wqr(m.xc, wq, nil) or_return
	_, _ = _wqr(m.zc, wq, nil) or_return

	// starting values (pscl's): a Poisson regression of y on x, a binary
	// regression of the zero indicator on z and theta = 1. The likelihood
	// can have several maxima (many structural zeros with little
	// overdispersion, or the reverse), so it is also maximised from the
	// plain count regression with little inflation and from a mix of the
	// two, keeping the highest maximum.
	max_iter := o.max_iter if o.max_iter > 0 else 500
	mean_of :: proc(v, wq: []f64, nobs: f64) -> f64 {
		if v == nil {return 0}
		s := 0.0
		for x, i in v {s += wq[i] * x}
		return s / nobs
	}
	bp := make([]f64, p, ta)
	m.mode, m.start_dist = .Count_Start, .Poisson
	if icx {bp[0] = math.ln(sy / nobs) - mean_of(o.offset, wq, nobs)}
	{
		b := slice.clone(bp, ta)
		if _, _, _, sok := _zc_newton(&m, b, 100); sok {copy(bp, b)}
	}
	// the model's own count distribution (theta for the negative binomial)
	bc := make([]f64, p + 1, ta)
	copy(bc, bp)
	if o.dist != .Poisson {
		m.start_dist = o.dist
		b := slice.clone(bc[:p + (1 if nb else 0)], ta)
		if _, _, _, sok := _zc_newton(&m, b, 100); sok {copy(bc, b)}
	}
	gz := make([]f64, q, ta)
	m.mode = .Zero_Start
	zmo := mean_of(o.zero_offset, wq, nobs)
	if icz {gz[0] = _ord_quantile(o.link, (n1 if is_hurdle else n0) / nobs) - zmo}
	{
		g := slice.clone(gz, ta)
		if _, _, _, sok := _zc_newton(&m, g, 100); sok {copy(gz, g)}
	}
	starts := make([dynamic][]f64, 0, ta)
	s1 := make([]f64, d, ta)
	copy(s1[:p], bp)
	copy(s1[p:][:q], gz)
	append(&starts, s1)
	if o.dist != .Poisson {
		s3 := slice.clone(s1, ta)
		copy(s3[:p], bc[:p])
		if nb {s3[d - 1] = bc[p]}
		append(&starts, s3)
	}
	if !is_hurdle {
		s2 := make([]f64, d, ta)
		copy(s2[:p], bc[:p])
		if nb {s2[d - 1] = bc[p]}
		if icz {s2[p] = _ord_quantile(o.link, 0.01) - zmo}
		append(&starts, s2)
	}
	m.mode = .Full
	theta: []f64
	llf: f64
	iters: int
	conv: bool
	for st in starts {
		v, it, c, sok := _zc_newton(&m, st, max_iter)
		if sok && (theta == nil || v > llf) {theta, llf, iters, conv = st, v, it, c}
	}
	if theta == nil {return {}, false}

	// covariance: inverse observed information, mapped back from the
	// centred designs
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_zc_eval(&m, theta, grad, hess)
	info := make([]f64, d * d, ta)
	for i in 0 ..< d * d {info[i] = -hess[i]}
	ct := make([]f64, d * d, ta)
	if !_spd_inverse(info, ct, d) {for &v in ct {v = math.nan_f64()}}
	// T theta~ = theta: intercepts minus the shifts times the slopes
	T := make([]f64, d * d, ta)
	for j in 0 ..< d {T[j * d + j] = 1}
	if icx {for j in 1 ..< p {T[j] = -shx[j]}}
	if icz {for j in 1 ..< q {T[p * d + p + j] = -shz[j]}}
	tc := make([]f64, d * d, ta)
	for i in 0 ..< d {for j in 0 ..< d {
			s := 0.0
			for k in 0 ..< d {if T[i * d + k] != 0 {s += T[i * d + k] * ct[k * d + j]}}
			tc[i * d + j] = s
		}}
	res.cov = make([]f64, d * d, allocator)
	for i in 0 ..< d {for j in 0 ..< d {
			s := 0.0
			for k in 0 ..< d {if T[j * d + k] != 0 {s += tc[i * d + k] * T[j * d + k]}}
			res.cov[i * d + j] = s
		}}

	res.hurdle, res.dist, res.link = is_hurdle, o.dist, o.link
	res.n_count, res.n_zero = p, q
	res.n, res.nobs = n, nobs
	res.df_resid = nobs - f64(d)
	res.iterations, res.converged = iters, conv
	res.log_likelihood = llf
	res.aic = -2 * llf + 2 * f64(d)
	res.bic = -2 * llf + f64(d) * math.ln(nobs)
	res.theta = math.exp(theta[d - 1]) if nb else (1 if o.dist == .Geometric else math.inf_f64(1))
	res.names = make([]string, d, allocator)
	if icx {res.names[0] = strings.clone("count_Intercept", allocator)}
	for s, j in names {res.names[j + kx] = fmt.aprintf("count_%s", s, allocator = allocator)}
	if icz {res.names[p] = strings.clone("zero_Intercept", allocator)}
	for s, j in zero_names {res.names[p + j + kz] = fmt.aprintf("zero_%s", s, allocator = allocator)}
	if nb {res.names[d - 1] = strings.clone("log(theta)", allocator)}
	res.params = make([]f64, d, allocator)
	copy(res.params, theta)
	for blk in 0 ..< 2 {
		start, size, sh, ic := 0, p, shx, icx
		if blk == 1 {start, size, sh, ic = p, q, shz, icz}
		if !ic {continue}
		s := _Sum{theta[start], 0}
		for j in 1 ..< size {_sum_add(&s, -sh[j] * theta[start + j])}
		res.params[start] = _sum(s)
	}
	res.std_errors = make([]f64, d, allocator)
	res.statistics = make([]f64, d, allocator)
	res.p_values = make([]f64, d, allocator)
	res.ci_low = make([]f64, d, allocator)
	res.ci_high = make([]f64, d, allocator)
	crit := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< d {
		se := math.sqrt(res.cov[j * d + j])
		res.std_errors[j] = se
		res.statistics[j] = res.params[j] / se
		res.p_values[j] = _p_normal(res.statistics[j], .Two_Sided)
		res.ci_low[j] = res.params[j] - crit * se
		res.ci_high[j] = res.params[j] + crit * se
	}
	// a singular information (flat in some direction, as where the
	// probabilities saturate) means the maximum is at infinity
	if !_all_finite(res.std_errors) {res.converged = false}
	// fitted values from the centred coordinates
	res.fitted = make([]f64, n, allocator)
	res.zero_prob = make([]f64, n, allocator)
	res.count_mean = make([]f64, n, allocator)
	tau := theta[d - 1] if nb else 0
	for i in 0 ..< n {
		eta, ez := 0.0, 0.0
		for c, j in m.xc {eta += theta[j] * c[i]}
		if o.offset != nil {eta += o.offset[i]}
		for c, j in m.zc {ez += theta[p + j] * c[i]}
		if o.zero_offset != nil {ez += o.zero_offset[i]}
		mu := math.exp(eta)
		g, _ := _zc_count(o.dist, 0, eta, tau)
		F, S := _ord_cdf(o.link, ez)
		res.count_mean[i] = mu
		if is_hurdle {
			res.fitted[i] = F * mu / -expm1(g)
			res.zero_prob[i] = S
		} else {
			res.fitted[i] = S * mu
			res.zero_prob[i] = F + S * math.exp(g)
		}
	}
	return res, true
}

@(private)
_zero_count_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	zero_predictors: []string,
	options: Zero_Count_Options,
	weights: string,
	offset: string,
	zero_offset: string,
	is_hurdle: bool,
	allocator := context.allocator,
) -> (
	res: Zero_Count_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	y, x, xn, z, zn, wv, ov, zo := _two_part_frame(
		df,
		response,
		predictors,
		zero_predictors,
		weights,
		offset,
		zero_offset,
	) or_return
	opts := options
	opts.weights, opts.offset, opts.zero_offset = wv, ov, zo
	return _zero_count(y, x, xn, z, zn, opts, is_hurdle, allocator)
}
