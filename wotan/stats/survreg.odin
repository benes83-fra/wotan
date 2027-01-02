package stats

import w "../core"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:strings"

// Parametric survival regression, the accelerated failure time model (R's
// survival::survreg): log T = x beta + offset + sigma W for the
// distributions on the log scale (Weibull and exponential: W extreme value;
// log-normal: W normal; log-logistic: W logistic), and T itself in place
// of log T for the Gaussian and logistic. Observations are exact, right-,
// left- or interval-censored; strata give each stratum its own scale.
// Fitted by Newton's method in (beta, log sigma) with the analytic Hessian
// to the exact maximum (survreg stops at a relative change of 1e-9 in the
// log-likelihood); standard errors from the inverse observed information.
// The log-likelihood is that of the times, as survreg's: for the log-scale
// distributions it includes -log t of each exact time.
//
// The Weibull fit gives the shape 1 / sigma and, per observation, the
// scale exp(x beta + offset) of R's dweibull; the exponential is the
// Weibull with sigma = 1, the rate exp(-(x beta + offset)).

Survreg_Dist :: enum {
	Weibull, // the zero value, survreg's default
	Exponential,
	Log_Normal,
	Log_Logistic,
	Gaussian, // T normal, not log T
	Logistic, // T logistic
}

// status codes, those of survival's Surv(type = "interval")
SURV_RIGHT_CENSORED :: 0
SURV_EVENT :: 1
SURV_LEFT_CENSORED :: 2
SURV_INTERVAL_CENSORED :: 3

// Options of survreg and survreg_from_df. The zero value fits a Weibull
// model with an intercept and one estimated scale, and gives 95% intervals.
Survreg_Options :: struct {
	dist:         Survreg_Dist,
	time2:        []f64, // upper ends of interval-censored observations (status 3)
	weights:      []f64, // frequency weights >= 0 (nil = 1)
	offset:       []f64, // added to x beta (nil = 0)
	strata:       []int, // stratum 0 .. S-1 of each observation, each with its own scale (nil = one)
	scale:        f64, // fixed sigma > 0 (0 = estimated; the exponential has sigma = 1)
	no_intercept: bool,
	confidence:   f64, // level of the intervals (0 = 0.95)
	max_iter:     int, // Newton iterations (0 = 200)
}

Survreg_Result :: struct {
	dist:                Survreg_Dist,
	// "Intercept", the predictors, then "log(scale)" (one stratum) or
	// "log(scale)[k]" per stratum when the scale is estimated
	names:               []string,
	params:              []f64,
	std_errors:          []f64,
	statistics:          []f64, // params / std_errors, compared with the standard normal
	p_values:            []f64, // two-sided
	ci_low:              []f64,
	ci_high:             []f64,
	cov:                 []f64, // square, row-major, in the order of params
	scale:               []f64, // sigma of each stratum
	linear_predictor:    []f64, // x beta + offset of each observation
	n:                   int, // observations (rows)
	nobs:                f64, // sum of the weights
	n_event:             int, // rows by status
	n_right:             int,
	n_left:              int,
	n_interval:          int,
	df_resid:            f64, // nobs - len(params)
	log_likelihood:      f64,
	null_log_likelihood: f64, // intercept only, same strata (NaN without an intercept)
	lr_statistic:        f64, // 2 (llf - llf_null), chi-squared on the slopes' degrees of freedom
	lr_p_value:          f64,
	aic:                 f64,
	bic:                 f64, // with log(nobs)
	iterations:          int,
	converged:           bool, // false when the maximum is at infinity (a scale collapsing to 0)
}

// Fits survival times time (with status 0 right-censored at time, 1 an
// event at time, 2 left-censored at time, 3 in the interval (time,
// options.time2)) on the columns x[j] named names[j]. Returns ok = false
// for invalid input: lengths that differ, non-finite values, times <= 0
// for the log-scale distributions, unknown status codes, time2 <= time for
// interval-censored rows, a stratum without observations, negative
// weights, collinear columns, fewer observations than parameters.
//
//     res, _ := stats.survreg(futime, fustat, {age, ecog}, {"age", "ecog"})
//     defer stats.survreg_destroy(&res)
survreg :: proc(
	time: []f64,
	status: []int,
	x: [][]f64,
	names: []string,
	options := Survreg_Options{},
	allocator := context.allocator,
) -> (
	res: Survreg_Result,
	ok: bool,
) {
	return _survreg(time, status, x, names, options, nil, allocator)
}

// survreg on DataFrame columns: time and status name numeric columns
// (status as in survreg; a Bool column is event / right-censored), time2
// optionally the upper ends of interval-censored rows (read only where
// status is 3, so it may be null elsewhere), strata optionally a column
// whose labels get their own scale. Predictors as in glm_from_df; weights
// and offset name optional numeric columns, whose options are then
// ignored. Rows with a null in any other used column are dropped.
survreg_from_df :: proc(
	df: ^w.DataFrame,
	time: string,
	status: string,
	predictors: []string,
	options := Survreg_Options{},
	time2 := "",
	weights := "",
	offset := "",
	strata := "",
	allocator := context.allocator,
) -> (
	res: Survreg_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	tc := _numeric_column(df, time) or_return
	nrow := tc.len
	yv := make([]f64, nrow, ta)
	for i in 0 ..< nrow {
		v, null := w.column_at_numeric(tc, i)
		yv[i] = math.nan_f64() if null else v
	}
	scodes: []int
	slabels: []string
	if strata != "" {
		scodes, slabels = _group_codes(df, strata, ta) or_return
		if len(scodes) != nrow {return {}, false}
		for c, i in scodes {if c < 0 {yv[i] = math.nan_f64()}}
	}
	rows: []int
	t, x, xn, _, _, wv, ov, sv := _two_part_frame(
		df,
		"",
		predictors,
		nil,
		weights,
		offset,
		status,
		yv,
		&rows,
	) or_return
	o := options
	o.weights, o.offset = wv, ov
	st := make([]int, len(t), ta)
	for v, i in sv {st[i] = int(v); if f64(st[i]) != v {return {}, false}}
	o.time2 = nil
	if time2 != "" {
		t2c := _numeric_column(df, time2) or_return
		o.time2 = make([]f64, len(t), ta)
		for r, i in rows {
			v, null := w.column_at_numeric(t2c, r)
			o.time2[i] = math.nan_f64() if null else v
		}
	}
	o.strata = nil
	if strata != "" {
		o.strata = make([]int, len(t), ta)
		for r, i in rows {o.strata[i] = scodes[r]}
		// keep only the labels of strata that remain, renumbered in order
		used := make([]int, len(slabels), ta)
		for &v in used {v = -1}
		for s in o.strata {used[s] = 0}
		labels := make([dynamic]string, 0, ta)
		for &u, k in used {if u == 0 {u = len(labels); append(&labels, slabels[k])}}
		for &s in o.strata {s = used[s]}
		return _survreg(t, st, x, xn, o, labels[:], allocator)
	}
	return _survreg(t, st, x, xn, o, nil, allocator)
}

survreg_destroy :: proc(r: ^Survreg_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.scale, allocator)
	delete(r.linear_predictor, allocator)
	r^ = {}
}

// The p-quantile of the survival time for new observations (p = 0.5: the
// median): x[j] holds predictor j as in the fit (without the intercept
// column), offset and strata are nil or one value per observation.
survreg_predict :: proc(
	r: ^Survreg_Result,
	x: [][]f64,
	p := 0.5,
	offset: []f64 = nil,
	strata: []int = nil,
	allocator := context.allocator,
) -> (
	pred: []f64,
	ok: bool,
) {
	if !(p > 0 && p < 1) {return nil, false}
	ns := len(r.scale)
	np :=
		len(r.params) -
		(ns if len(r.params) > 0 && strings.has_prefix(r.names[len(r.names) - 1], "log(scale)") else 0)
	k0 := np - len(x)
	if k0 < 0 || k0 > 1 {return nil, false}
	n :=
		len(x[0]) if len(x) > 0 else (len(offset) if offset != nil else (len(strata) if strata != nil else 1))
	for c in x {if len(c) != n {return nil, false}}
	if offset != nil && len(offset) != n || strata != nil && len(strata) != n {return nil, false}
	q := _sr_quantile(r.dist, p)
	pred = make([]f64, n, allocator)
	for i in 0 ..< n {
		s := strata[i] if strata != nil else 0
		if s < 0 || s >= ns {delete(pred, allocator); return nil, false}
		e := r.params[0] if k0 == 1 else 0
		for c, j in x {e += r.params[j + k0] * c[i]}
		if offset != nil {e += offset[i]}
		v := e + r.scale[s] * q
		pred[i] = math.exp(v) if _sr_log_scale(r.dist) else v
	}
	return pred, true
}

// ---------------------------------------------------------------------------
// internals

@(private)
_sr_log_scale :: proc(d: Survreg_Dist) -> bool {
	return d == .Weibull || d == .Exponential || d == .Log_Normal || d == .Log_Logistic
}

@(private)
_Sr_W :: enum {
	Extreme, // minimum extreme value: F(w) = 1 - exp(-e^w)
	Logistic,
	Normal,
}

@(private)
_sr_w :: proc(d: Survreg_Dist) -> _Sr_W {
	switch d {
	case .Weibull, .Exponential:
		return .Extreme
	case .Log_Logistic, .Logistic:
		return .Logistic
	case .Log_Normal, .Gaussian:
	}
	return .Normal
}

// the p-quantile of W
@(private)
_sr_quantile :: proc(d: Survreg_Dist, p: f64) -> f64 {
	switch _sr_w(d) {
	case .Extreme:
		return math.ln(-math.log1p(-p))
	case .Logistic:
		return math.ln(p / (1 - p))
	case .Normal:
	}
	return normal_ppf(STANDARD_NORMAL, p)
}

// F(w), S(w) = 1 - F(w), the density f(w) and f'(w)
@(private)
_sr_dist :: proc(k: _Sr_W, z: f64) -> (F, S, f, fp: f64) {
	switch k {
	case .Extreme:
		e := math.exp(z)
		S = math.exp(-e)
		F = -expm1(-e)
		f = 0 if math.is_inf(e) else e * S
		fp = f * (1 - e) if f != 0 else 0
	case .Logistic:
		F, S = _ord_cdf(.Logit, z)
		f = F * S
		fp = f * (S - F)
	case .Normal:
		F = normal_cdf(STANDARD_NORMAL, z)
		S = normal_sf(STANDARD_NORMAL, z)
		f = normal_pdf(STANDARD_NORMAL, z)
		fp = -z * f
	}
	return
}

// log of the density, survival or distribution function of W at z (by
// status: event, right- or left-censored) and its first two derivatives in z
@(private)
_sr_one :: proc(k: _Sr_W, status: i8, z: f64) -> (l, d1, d2: f64) {
	switch k {
	case .Extreme:
		e := math.exp(z)
		switch status {
		case SURV_EVENT:
			return z - e, 1 - e, -e
		case SURV_RIGHT_CENSORED:
			return -e, -e, -e
		}
		// log F = log(1 - exp(-e)), d/dz = e / expm1(e)
		k1 := e / expm1(e) if e > 0 else 1
		return math.ln(-expm1(-e)), k1, k1 * (1 - e - k1)
	case .Logistic:
		F, S := _ord_cdf(.Logit, z)
		a := math.log1p(math.exp(-abs(z)))
		switch status {
		case SURV_EVENT:
			return -abs(z) - 2 * a, S - F, -2 * F * S
		case SURV_RIGHT_CENSORED:
			return -(max(z, 0) + a), -F, -F * S
		}
		return -(max(-z, 0) + a), S, -F * S
	case .Normal:
		switch status {
		case SURV_EVENT:
			return -0.5 * z * z - 0.5 * math.ln(2 * math.PI), -z, -1
		case SURV_RIGHT_CENSORED:
			lc, lam, upl := _mills(-z)
			return lc, -lam, -lam * upl
		}
		lc, lam, upl := _mills(z)
		return lc, lam, -lam * upl
	}
	return
}

@(private)
_Sr :: struct {
	n:       int,
	k:       _Sr_W,
	y, y2:   []f64, // (shifted) transformed times and upper ends
	status:  []i8,
	strata:  []int,
	ns:      int, // strata
	est:     bool, // the scales are estimated
	tau_fix: f64, // log sigma when fixed
	cols:    [][]f64, // centred design
	wt:      []f64,
	off:     []f64,
}

// log-likelihood (without the Jacobian), gradient and Hessian at
// theta = (beta, log sigma per stratum)
@(private)
_sr_eval :: proc(m: ^_Sr, theta, grad, hess: []f64) -> (llf: f64, ok: bool) {
	p := len(m.cols)
	d := len(theta)
	xi := make([]f64, p, context.temp_allocator)
	if grad != nil {for &v in grad {v = 0}; for &v in hess {v = 0}}
	ll: _Sum
	for i in 0 ..< m.n {
		wi := m.wt[i] if m.wt != nil else 1
		if wi == 0 {continue}
		eta := 0.0
		for c, j in m.cols {xi[j] = c[i]; eta += theta[j] * c[i]}
		if m.off != nil {eta += m.off[i]}
		s := m.strata[i] if m.strata != nil else 0
		it := p + s if m.est else -1
		tau := theta[it] if m.est else m.tau_fix
		sigma := math.exp(tau)
		if sigma == 0 || math.is_inf(sigma) {return 0, false}
		z := (m.y[i] - eta) / sigma
		l, le, lee, lt, let, ltt: f64
		st := m.status[i]
		if st != SURV_INTERVAL_CENSORED {
			v, d1, d2 := _sr_one(m.k, st, z)
			l = v
			le, lee = -d1 / sigma, d2 / (sigma * sigma)
			lt, let, ltt = -d1 * z, (d2 * z + d1) / sigma, d2 * z * z + d1 * z
			if st == SURV_EVENT {l -= tau; lt -= 1}
		} else {
			// P = F(z2) - F(z1) from the tail where it does not cancel
			z2 := (m.y2[i] - eta) / sigma
			F1, S1, f1, fp1 := _sr_dist(m.k, z)
			F2, S2, f2, fp2 := _sr_dist(m.k, z2)
			P := S1 - S2 if z + z2 > 0 else F2 - F1
			if !(P > 0) {return 0, false}
			l = math.ln(P)
			pe := (f1 - f2) / sigma
			pee := (fp2 - fp1) / (sigma * sigma)
			pt := f1 * z - f2 * z2
			pet := ((fp2 * z2 + f2) - (fp1 * z + f1)) / sigma
			ptt := (fp2 * z2 + f2) * z2 - (fp1 * z + f1) * z
			le, lt = pe / P, pt / P
			lee = pee / P - le * le
			let = pet / P - le * lt
			ltt = ptt / P - lt * lt
		}
		if !(l > math.inf_f64(-1)) || math.is_nan(l) {return 0, false}
		_sum_add(&ll, wi * l)
		if grad == nil {continue}
		for a in 0 ..< p {
			grad[a] += wi * le * xi[a]
			c := wi * lee * xi[a]
			row := hess[a * d:]
			for b in a ..< p {row[b] += c * xi[b]}
			if it >= 0 {row[it] += wi * let * xi[a]}
		}
		if it >= 0 {
			grad[it] += wi * lt
			hess[it * d + it] += wi * ltt
		}
	}
	if hess != nil {for a in 0 ..< d {for b in 0 ..< a {hess[a * d + b] = hess[b * d + a]}}}
	return _sum(ll), true
}

// two starts, keeping the higher maximum: least squares of the transformed
// times (interval midpoints) on x, and a constant with zero slopes; the
// scale from the residuals in both
@(private)
_sr_fit :: proc(
	m: ^_Sr,
	wq: []f64,
	max_iter: int,
	icpt: bool,
) -> (
	theta: []f64,
	llf: f64,
	iters: int,
	conv: bool,
	ok: bool,
) {
	p := len(m.cols)
	d := p + (m.ns if m.est else 0)
	n := m.n
	ta := context.temp_allocator
	z := make([]f64, n, ta)
	for i in 0 ..< n {
		v := m.y[i]
		if m.status[i] == SURV_INTERVAL_CENSORED {v = 0.5 * (m.y[i] + m.y2[i])}
		z[i] = v - (m.off[i] if m.off != nil else 0)
	}
	s1 := make([]f64, d, ta)
	if r, qz, lok := _wqr(m.cols, wq, z); lok {
		for j := p - 1; j >= 0; j -= 1 {
			s := qz[j]
			for k in j + 1 ..< p {s -= r[j * p + k] * s1[k]}
			s1[j] = s / r[j * p + j]
		}
	}
	s2 := make([]f64, d, ta)
	if icpt {
		mz, sw := 0.0, 0.0
		for i in 0 ..< n {mz += wq[i] * z[i]; sw += wq[i]}
		s2[0] = mz / sw
	}
	eval :: proc(theta, grad, hess: []f64, data: rawptr) -> (f64, bool) {
		return _sr_eval((^_Sr)(data), theta, grad, hess)
	}
	for st in ([2][]f64{s1, s2}) {
		if m.est {
			ss, sw := 0.0, 0.0
			for i in 0 ..< n {
				e := z[i]
				for c, j in m.cols {e -= st[j] * c[i]}
				ss += wq[i] * e * e
				sw += wq[i]
			}
			t0 := 0.5 * math.ln(ss / sw) if ss > 0 else 0
			for k in 0 ..< m.ns {st[p + k] = t0}
		}
		r := opt.newton_maximize(eval, st, m, {max_iter = max_iter})
		v, it, c, sok := r.f, r.iterations, r.converged, r.ok
		if sok && (theta == nil || v > llf) {theta, llf, iters, conv = st, v, it, c}
	}
	return theta, llf, iters, conv, theta != nil
}

@(private)
_survreg :: proc(
	time: []f64,
	status: []int,
	x: [][]f64,
	names: []string,
	o: Survreg_Options,
	strata_names: []string,
	allocator := context.allocator,
) -> (
	res: Survreg_Result,
	ok: bool,
) {
	n := len(time)
	if len(names) != len(x) || n == 0 || len(status) != n || !_all_finite(time) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	if o.offset != nil && (len(o.offset) != n || !_all_finite(o.offset)) {return {}, false}
	if o.time2 != nil && len(o.time2) != n {return {}, false}
	if o.strata != nil && len(o.strata) != n {return {}, false}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	if !(o.scale >= 0) || math.is_inf(o.scale) {return {}, false}
	logt := _sr_log_scale(o.dist)
	icpt := !o.no_intercept
	k0 := 1 if icpt else 0
	p := len(x) + k0
	if p == 0 {return {}, false}
	ns := 1
	if o.strata != nil {for s in o.strata {if s < 0 || s >= n {return {}, false}; ns = max(ns, s + 1)}}
	if strata_names != nil && len(strata_names) != ns {return {}, false}
	est := o.dist != .Exponential && o.scale == 0
	d := p + (ns if est else 0)
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	m := _Sr {
		n       = n,
		k       = _sr_w(o.dist),
		y       = make([]f64, n, ta),
		y2      = make([]f64, n, ta),
		status  = make([]i8, n, ta),
		strata  = o.strata,
		ns      = ns,
		est     = est,
		tau_fix = math.ln(o.scale) if o.scale > 0 else 0,
		wt      = o.weights,
		off     = o.offset,
	}
	wq := make([]f64, n, ta)
	sw := make([]f64, ns, ta)
	nobs := 0.0
	jac: _Sum // sum of -log t over the exact times (log-scale distributions)
	for i in 0 ..< n {
		wq[i] = o.weights[i] if o.weights != nil else 1
		nobs += wq[i]
		sw[o.strata[i] if o.strata != nil else 0] += wq[i]
		t := time[i]
		if logt && !(t > 0) {return {}, false}
		m.y[i] = math.ln(t) if logt else t
		switch status[i] {
		case SURV_EVENT:
			res.n_event += 1
			if logt {_sum_add(&jac, -wq[i] * m.y[i])}
		case SURV_RIGHT_CENSORED:
			res.n_right += 1
		case SURV_LEFT_CENSORED:
			res.n_left += 1
		case SURV_INTERVAL_CENSORED:
			res.n_interval += 1
			if o.time2 == nil {return {}, false}
			t2 := o.time2[i]
			if math.is_nan(t2) || math.is_inf(t2) || !(t2 > t) {return {}, false}
			m.y2[i] = math.ln(t2) if logt else t2
		case:
			return {}, false
		}
		m.status[i] = i8(status[i])
	}
	for v in sw {if !(v > 0) {return {}, false}}
	if nobs <= f64(d) {return {}, false}
	// with an intercept the transformed times are shifted by their mean
	// (added back to the intercept)
	ysh := 0.0
	if icpt {
		cn := _center(m.y)
		ysh = cn.c + cn.m
		for i in 0 ..< n {m.y[i] -= ysh; if m.status[i] == SURV_INTERVAL_CENSORED {m.y2[i] -= ysh}}
	}
	shift: []f64
	m.cols, shift = _centred_design(x, nil, icpt, n)
	_, _ = _wqr(m.cols, wq, nil) or_return
	max_iter := o.max_iter if o.max_iter > 0 else 200
	theta, llf, iters, conv := _sr_fit(&m, wq, max_iter, icpt) or_return
	if est {for k in 0 ..< ns {if _scale_collapsed(math.exp(theta[p + k]), m.y, wq) {conv = false}}}

	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_sr_eval(&m, theta, grad, hess)
	for &v in hess {v = -v}
	res.params, res.cov = _ml_uncentre(theta, hess, {0}, {shift}, allocator)
	if icpt {res.params[0] += ysh}
	res.std_errors, res.statistics, res.p_values, res.ci_low, res.ci_high = _ml_table(
		res.params,
		res.cov,
		conf,
		allocator,
	)
	res.dist = o.dist
	res.n, res.nobs = n, nobs
	res.df_resid = nobs - f64(d)
	res.iterations, res.converged = iters, conv
	// a singular information (flat in some direction, as where the
	// probabilities saturate) means the maximum is at infinity
	if !_all_finite(res.std_errors) {res.converged = false}
	res.log_likelihood = llf + _sum(jac)
	res.aic = -2 * res.log_likelihood + 2 * f64(d)
	res.bic = -2 * res.log_likelihood + f64(d) * math.ln(nobs)
	res.scale = make([]f64, ns, allocator)
	for k in 0 ..< ns {res.scale[k] = math.exp(theta[p + k] if est else m.tau_fix)}
	res.names = make([]string, d, allocator)
	if icpt {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + k0] = strings.clone(s, allocator)}
	if est {
		for k in 0 ..< ns {
			if ns == 1 {
				res.names[p] = strings.clone("log(scale)", allocator)
			} else if strata_names != nil {
				res.names[p + k] = fmt.aprintf(
					"log(scale)[%s]",
					strata_names[k],
					allocator = allocator,
				)
			} else {
				res.names[p + k] = fmt.aprintf("log(scale)[%d]", k, allocator = allocator)
			}
		}
	}
	res.linear_predictor = make([]f64, n, allocator)
	for i in 0 ..< n {
		e := 0.0
		for c, j in m.cols {e += theta[j] * c[i]}
		res.linear_predictor[i] = e + ysh + (o.offset[i] if o.offset != nil else 0)
	}
	nan := math.nan_f64()
	res.null_log_likelihood, res.lr_statistic, res.lr_p_value = nan, nan, nan
	if icpt {
		m0 := m
		m0.cols = m.cols[:1]
		if _, l0, _, _, nok := _sr_fit(&m0, wq, max_iter, true); nok {
			res.null_log_likelihood = l0 + _sum(jac)
			if p > 1 {
				res.lr_statistic = 2 * (llf - l0)
				res.lr_p_value = chi_squared_sf(Chi_Squared{f64(p - 1)}, res.lr_statistic)
			}
		}
	}
	return res, true
}
