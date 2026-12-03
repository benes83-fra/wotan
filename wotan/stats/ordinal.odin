package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Ordinal regression: the cumulative link model of R's MASS::polr and
// statsmodels' OrderedModel,
//
//     P(Y <= k | x) = F(zeta_k - x beta - offset),   k = 0 .. K-2,
//
// with increasing thresholds zeta. Fitted by Newton's method with the
// analytic gradient and Hessian to the exact maximum of the likelihood
// (polr's BFGS stops at a relative change of 1e-8 and takes its standard
// errors from a numerical Hessian).

// The distribution F of the latent variable.
Ordinal_Link :: enum {
	Logit, // logistic (polr "logistic", ordered logit)
	Probit, // standard normal
	Cloglog, // F(x) = 1 - exp(-exp(x)) (polr "cloglog")
	Loglog, // F(x) = exp(-exp(-x)) (polr "loglog")
	Cauchit, // standard Cauchy
}

// Options of polr and polr_from_df. The zero value is the ordered logit.
Polr_Options :: struct {
	link:       Ordinal_Link,
	weights:    []f64, // frequency weights >= 0 (nil = 1), polr's weights
	offset:     []f64, // added to x beta (nil = none)
	confidence: f64, // level of the intervals (0 = 0.95)
	max_iter:   int, // Newton iterations (0 = 200)
}

Polr_Result :: struct {
	link:                Ordinal_Link,
	levels:              int, // K, the number of categories
	names:               []string, // the predictors, then the thresholds "a|b"
	params:              []f64, // beta (len(x) values), then the K - 1 thresholds zeta
	std_errors:          []f64,
	statistics:          []f64, // params / std_errors, compared with the standard normal
	p_values:            []f64, // two-sided
	ci_low:              []f64,
	ci_high:             []f64,
	cov:                 []f64, // (p + K - 1) square, row-major, inverse observed information
	fitted:              []f64, // n x K row-major: P(Y = k) of each observation
	linear_predictor:    []f64, // x beta + offset
	n:                   int, // observations (rows)
	nobs:                f64, // sum of the weights
	df_resid:            f64, // nobs - p - (K - 1)
	log_likelihood:      f64,
	deviance:            f64, // -2 log_likelihood
	aic:                 f64,
	bic:                 f64, // with log(nobs)
	null_log_likelihood: f64, // thresholds only (with the offset)
	lr_statistic:        f64, // 2 (llf - llf_null), chi-squared with p degrees of freedom
	lr_p_value:          f64,
	iterations:          int,
	converged:           bool, // false when the maximum is at infinity (separation)
}

// Fits the cumulative link model of the categories y (0 .. K-1, every
// category present; K >= 2) on the columns x[j] named names[j]. There is
// no intercept: the thresholds take its place. Returns ok = false for
// invalid input: lengths that differ, non-finite values, codes out of
// range or a category without observations, negative weights, a constant
// or collinear column.
//
//     res, _ := stats.polr(apply, {pared, public, gpa}, {"pared", "public", "gpa"})
//     defer stats.polr_destroy(&res)
polr :: proc(
	y: []int,
	x: [][]f64,
	names: []string,
	options := Polr_Options{},
	allocator := context.allocator,
) -> (
	res: Polr_Result,
	ok: bool,
) {
	return _polr(y, x, names, nil, options, allocator)
}

// polr on DataFrame columns. The response is a String, Int or Bool column
// whose categories are ordered by levels (labels of the response; nil =
// sorted labels); String predictors become dummy columns name[T.label]
// against their first label. Rows with a null in any used column, or a
// response label not in levels, are dropped. weights and offset name
// optional columns; the options' slices are ignored.
polr_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	options := Polr_Options{},
	levels: []string = nil,
	weights := "",
	offset := "",
	allocator := context.allocator,
) -> (
	res: Polr_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	codes, labels := _group_codes(df, response, ta) or_return
	order := labels if levels == nil else levels
	yv := make([]f64, len(codes), ta)
	for c, i in codes {
		yv[i] = math.nan_f64()
		if c < 0 {continue}
		if levels == nil {yv[i] = f64(c); continue}
		for v, j in levels {if v == labels[c] {yv[i] = f64(j)}}
	}
	y, cols, nm, wv, ov := _regression_frame(
		df,
		response,
		predictors,
		weights,
		offset,
		yv,
	) or_return
	opts := options
	opts.weights, opts.offset = wv, ov
	yi := make([]int, len(y), ta)
	for v, i in y {yi[i] = int(v)}
	if len(order) < 2 {return}
	thr := make([]string, len(order) - 1, ta)
	for i in 0 ..< len(order) - 1 {thr[i] = fmt.tprintf("%s|%s", order[i], order[i + 1])}
	return _polr(yi, cols, nm, thr, opts, allocator)
}

polr_destroy :: proc(r: ^Polr_Result, allocator := context.allocator) {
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
	delete(r.linear_predictor, allocator)
	r^ = {}
}

// Category probabilities for new observations: x[j] holds predictor j as in
// the fit; returns n x K row-major.
polr_predict :: proc(
	r: ^Polr_Result,
	x: [][]f64,
	offset: []f64 = nil,
	allocator := context.allocator,
) -> (
	probs: []f64,
	ok: bool,
) {
	K := r.levels
	p := len(r.params) - (K - 1)
	if len(x) != p || p == 0 && offset == nil {return nil, false}
	n := len(x[0]) if p > 0 else len(offset)
	for c in x {if len(c) != n {return nil, false}}
	if offset != nil && len(offset) != n {return nil, false}
	probs = make([]f64, n * K, allocator)
	zeta := r.params[p:]
	for i in 0 ..< n {
		eta := offset[i] if offset != nil else 0
		for c, j in x {eta += r.params[j] * c[i]}
		for k in 0 ..< K {
			hi := zeta[k] - eta if k < K - 1 else math.inf_f64(1)
			lo := zeta[k - 1] - eta if k > 0 else math.inf_f64(-1)
			probs[i * K + k] = _ord_prob(r.link, hi, lo)
		}
	}
	return probs, true
}

// ---------------------------------------------------------------------------
// internals

// F, its survival 1 - F, density f and f'
@(private)
_ord_cdf :: proc(l: Ordinal_Link, x: f64) -> (cdf, sf: f64) {
	if math.is_inf(x) {
		if x > 0 {return 1, 0}
		return 0, 1
	}
	switch l {
	case .Logit:
		if x >= 0 {e := math.exp(-x); return 1 / (1 + e), e / (1 + e)}
		e := math.exp(x)
		return e / (1 + e), 1 / (1 + e)
	case .Probit:
		return normal_cdf(STANDARD_NORMAL, x), normal_sf(STANDARD_NORMAL, x)
	case .Cloglog:
		e := math.exp(x)
		return -expm1(-e), math.exp(-e)
	case .Loglog:
		e := math.exp(-x)
		return math.exp(-e), -expm1(-e)
	case .Cauchit:
		if x > 0 {return 1 - math.atan(1 / x) / math.PI, math.atan(1 / x) / math.PI}
		if x < 0 {return math.atan(-1 / x) / math.PI, 1 - math.atan(-1 / x) / math.PI}
		return 0.5, 0.5
	}
	return
}

@(private)
_ord_density :: proc(l: Ordinal_Link, x: f64) -> (f, df: f64) {
	if math.is_inf(x) {return 0, 0}
	switch l {
	case .Logit:
		e := math.exp(-abs(x))
		f = e / ((1 + e) * (1 + e))
		// f' = f (1 - 2F) = -sign(x) f (1 - e) / (1 + e)
		df = -math.sign(x) * f * (1 - e) / (1 + e)
	case .Probit:
		f = normal_pdf(STANDARD_NORMAL, x)
		df = -x * f
	case .Cloglog:
		e := math.exp(x)
		f = 0 if math.is_inf(e) else e * math.exp(-e)
		df = f * (1 - e) if f != 0 else 0
	case .Loglog:
		e := math.exp(-x)
		f = 0 if math.is_inf(e) else e * math.exp(-e)
		df = f * (e - 1) if f != 0 else 0
	case .Cauchit:
		d := 1 + x * x
		f = 1 / (math.PI * d)
		df = -2 * x / (math.PI * d * d)
	}
	return
}

// F(hi) - F(lo) from the tail where it does not cancel
@(private)
_ord_prob :: proc(l: Ordinal_Link, hi, lo: f64) -> f64 {
	fh, sh := _ord_cdf(l, hi)
	fl, sl := _ord_cdf(l, lo)
	if math.is_inf(hi) {return sl}
	if math.is_inf(lo) {return fh}
	return sl - sh if hi + lo > 0 else fh - fl
}

@(private)
_Polr :: struct {
	n, p, K: int,
	link:    Ordinal_Link,
	y:       []int,
	cols:    [][]f64, // centred predictors
	wt:      []f64,
	offset:  []f64,
}

// log-likelihood, gradient and Hessian at theta = (beta, zeta) (centred
// coordinates); ok = false when a probability is 0 or zeta is not
// increasing
@(private)
_polr_eval :: proc(m: ^_Polr, theta: []f64, grad, hess: []f64) -> (llf: f64, ok: bool) {
	p, q := m.p, m.K - 1
	d := p + q
	zeta := theta[p:]
	for k in 1 ..< q {if !(zeta[k] > zeta[k - 1]) {return 0, false}}
	if grad != nil {for &v in grad {v = 0}; for &v in hess {v = 0}}
	ll: _Sum
	dp := make([]f64, d, context.temp_allocator)
	for i in 0 ..< m.n {
		wi := m.wt[i] if m.wt != nil else 1
		if wi == 0 {continue}
		eta := m.offset[i] if m.offset != nil else 0
		for c, j in m.cols {eta += theta[j] * c[i]}
		y := m.y[i]
		hi := zeta[y] - eta if y < q else math.inf_f64(1)
		lo := zeta[y - 1] - eta if y > 0 else math.inf_f64(-1)
		pr := _ord_prob(m.link, hi, lo)
		if !(pr > 0) {return 0, false}
		_sum_add(&ll, wi * math.ln(pr))
		if grad == nil {continue}
		fa, dfa := _ord_density(m.link, hi)
		fb, dfb := _ord_density(m.link, lo)
		for &v in dp {v = 0}
		for c, j in m.cols {dp[j] = -(fa - fb) * c[i]}
		if y < q {dp[p + y] = fa}
		if y > 0 {dp[p + y - 1] = -fb}
		for j in 0 ..< d {grad[j] += wi * dp[j] / pr}
		// second derivatives of P
		for j in 0 ..< d {
			for l in j ..< d {
				h := 0.0
				// beta-beta
				if j < p && l < p {
					h = (dfa - dfb) * m.cols[j][i] * m.cols[l][i]
				} else if j < p && l >= p {
					k := l - p
					if k == y && y < q {h = -dfa * m.cols[j][i]}
					if k == y - 1 {h = dfb * m.cols[j][i]}
				} else {
					k1, k2 := j - p, l - p
					if k1 == k2 {
						if k1 == y && y < q {h = dfa}
						if k1 == y - 1 {h = -dfb}
					}
				}
				hess[j * d + l] += wi * (h / pr - dp[j] * dp[l] / (pr * pr))
			}
		}
	}
	if hess != nil {for j in 0 ..< d {for l in 0 ..< j {hess[j * d + l] = hess[l * d + j]}}}
	return _sum(ll), true
}

// Newton's method with backtracking; returns the maximum (centred
// coordinates)
@(private)
_polr_newton :: proc(
	m: ^_Polr,
	theta: []f64,
	max_iter: int,
) -> (
	llf: f64,
	iters: int,
	converged: bool,
	ok: bool,
) {
	d := m.p + m.K - 1
	ta := context.temp_allocator
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	a := make([]f64, d * d, ta)
	step := make([]f64, d, ta)
	trial := make([]f64, d, ta)
	llf = _polr_eval(m, theta, grad, hess) or_return
	small := 0
	for iters < max_iter {
		iters += 1
		// solve (-H + lambda I) step = grad, lambda = 0 unless -H is not
		// positive definite (a non-log-concave link far from the maximum)
		lambda := 0.0
		diag := 0.0
		for j in 0 ..< d {diag = max(diag, abs(hess[j * d + j]))}
		// a Hessian that overflowed would never become positive definite
		if math.is_nan(diag) || math.is_inf(diag) {return llf, iters, false, true}
		for {
			for i in 0 ..< d * d {a[i] = -hess[i]}
			for j in 0 ..< d {a[j * d + j] += lambda; step[j] = grad[j]}
			if _chol_solve_in_place(a, step, d) {break}
			lambda = max(2 * lambda, 1e-8 * max(diag, 1))
			if lambda > 1e12 * max(diag, 1) {return llf, iters, false, true}
		}
		size := 0.0
		for j in 0 ..< d {size = max(size, abs(step[j]) / max(1, abs(theta[j])))}
		// backtrack until the likelihood does not fall and zeta stays ordered
		t := 1.0
		new_llf: f64
		accepted := false
		for _ in 0 ..< 60 {
			for j in 0 ..< d {trial[j] = theta[j] + t * step[j]}
			v, vok := _polr_eval(m, trial, nil, nil)
			if vok && v >= llf - 1e-12 * abs(llf) {new_llf = v; accepted = true; break}
			t /= 2
		}
		if !accepted {return llf, iters, size < 1e-10, true}
		copy(theta, trial)
		llf, _ = _polr_eval(m, theta, grad, hess)
		_ = new_llf
		if size * t < 1e-15 {converged = true; break}
		// rounding floor: steps below 1e-12 that stop shrinking
		if size * t < 1e-12 {small += 1; if small >= 3 {converged = true; break}}
	}
	return llf, iters, converged, true
}

// Cholesky solve of a symmetric positive definite system (a overwritten,
// b receives the solution); false if a is not positive definite
@(private)
_chol_solve_in_place :: proc(a, b: []f64, n: int) -> bool {
	for j in 0 ..< n {
		s := a[j * n + j]
		for k in 0 ..< j {s -= a[j * n + k] * a[j * n + k]}
		if !(s > 0) {return false}
		a[j * n + j] = math.sqrt(s)
		for i in j + 1 ..< n {
			t := a[i * n + j]
			for k in 0 ..< j {t -= a[i * n + k] * a[j * n + k]}
			a[i * n + j] = t / a[j * n + j]
		}
	}
	for i in 0 ..< n {
		s := b[i]
		for k in 0 ..< i {s -= a[i * n + k] * b[k]}
		b[i] = s / a[i * n + i]
	}
	for i := n - 1; i >= 0; i -= 1 {
		s := b[i]
		for k in i + 1 ..< n {s -= a[k * n + i] * b[k]}
		b[i] = s / a[i * n + i]
	}
	return true
}

// F^-1(u)
@(private)
_ord_quantile :: proc(l: Ordinal_Link, u: f64) -> f64 {
	switch l {
	case .Logit:
		return math.ln(u / (1 - u))
	case .Probit:
		return normal_ppf(STANDARD_NORMAL, u)
	case .Cloglog:
		return math.ln(-math.ln(1 - u))
	case .Loglog:
		return -math.ln(-math.ln(u))
	case .Cauchit:
		return math.tan(math.PI * (u - 0.5))
	}
	return math.nan_f64()
}

@(private)
_polr :: proc(
	y: []int,
	x: [][]f64,
	names: []string,
	thr_names: []string,
	o: Polr_Options,
	allocator := context.allocator,
) -> (
	res: Polr_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || n == 0 {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	if o.offset != nil && (len(o.offset) != n || !_all_finite(o.offset)) {return {}, false}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	K := 0
	for v in y {if v < 0 {return {}, false}; K = max(K, v + 1)}
	if K < 2 {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	counts := make([]f64, K, ta)
	nobs := 0.0
	for v, i in y {wi := o.weights[i] if o.weights != nil else 1; counts[v] += wi; nobs += wi}
	for c in counts {if !(c > 0) {return {}, false}}
	p, q := len(x), K - 1
	d := p + q
	if thr_names != nil && len(thr_names) != q {return {}, false}

	// centred predictors; a constant or collinear column is rejected
	m := _Polr {
		n      = n,
		p      = p,
		K      = K,
		link   = o.link,
		y      = y,
		wt     = o.weights,
		offset = o.offset,
	}
	cols, shift := _centred_design(x, nil, true, n)
	m.cols = cols[1:]
	if p > 0 {
		wq := make([]f64, n, ta)
		for i in 0 ..< n {wq[i] = o.weights[i] if o.weights != nil else 1}
		_, _ = _wqr(cols, wq, nil) or_return
	}

	// start: beta = 0, zeta at the quantiles of the cumulative proportions
	theta := make([]f64, d, ta)
	cum := 0.0
	for k in 0 ..< q {
		cum += counts[k]
		theta[p + k] = _ord_quantile(o.link, cum / nobs)
	}
	if o.offset != nil {
		mo, _ := _mean_var(o.offset)
		for k in 0 ..< q {theta[p + k] += mo}
	}
	max_iter := o.max_iter if o.max_iter > 0 else 200
	null := _Polr {
		n      = n,
		p      = 0,
		K      = K,
		link   = o.link,
		y      = y,
		wt     = o.weights,
		offset = o.offset,
	}
	theta0 := slice.clone(theta[p:], ta)
	llf0, _, _, nok := _polr_newton(&null, theta0, max_iter)
	if !nok {llf0 = math.nan_f64()}
	if p > 0 {copy(theta[p:], theta0)} 	// start from the thresholds-only fit
	llf, iters, conv := _polr_newton(&m, theta, max_iter) or_return

	// covariance: inverse of the observed information, mapped back from
	// the centred thresholds zeta~ = zeta - c beta
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_polr_eval(&m, theta, grad, hess)
	info := make([]f64, d * d, ta)
	for i in 0 ..< d * d {info[i] = -hess[i]}
	ct := make([]f64, d * d, ta)
	if !_spd_inverse(info, ct, d) {for &v in ct {v = math.nan_f64()}}
	cb := 0.0 // c beta
	for j in 0 ..< p {cb += shift[j + 1] * theta[j]}
	tm := make([]f64, d * d, ta) // T: zeta_k = zeta~_k + sum c_j beta_j
	for j in 0 ..< d {tm[j * d + j] = 1}
	for k in 0 ..< q {for j in 0 ..< p {tm[(p + k) * d + j] = shift[j + 1]}}
	cov := make([]f64, d * d, allocator)
	tmp := make([]f64, d * d, ta)
	for i in 0 ..< d {for j in 0 ..< d {
			s := 0.0
			for k in 0 ..< d {s += tm[i * d + k] * ct[k * d + j]}
			tmp[i * d + j] = s
		}}
	for i in 0 ..< d {for j in 0 ..< d {
			s := 0.0
			for k in 0 ..< d {s += tmp[i * d + k] * tm[j * d + k]}
			cov[i * d + j] = s
		}}

	res.link, res.levels, res.n, res.nobs = o.link, K, n, nobs
	res.df_resid = nobs - f64(d)
	res.iterations, res.converged = iters, conv
	res.log_likelihood = llf
	res.deviance = -2 * llf
	res.aic = res.deviance + 2 * f64(d)
	res.bic = res.deviance + f64(d) * math.ln(nobs)
	res.null_log_likelihood = llf0
	res.lr_statistic = 2 * (llf - llf0)
	res.lr_p_value =
		chi_squared_sf(Chi_Squared{f64(p)}, res.lr_statistic) if p > 0 else math.nan_f64()
	res.cov = cov
	res.names = make([]string, d, allocator)
	for s, j in names {res.names[j] = strings.clone(s, allocator)}
	for k in 0 ..< q {
		res.names[p + k] =
			strings.clone(thr_names[k], allocator) if thr_names != nil else fmt.aprintf("%d|%d", k, k + 1, allocator = allocator)
	}
	res.params = make([]f64, d, allocator)
	for j in 0 ..< p {res.params[j] = theta[j]}
	for k in 0 ..< q {res.params[p + k] = theta[p + k] + cb}
	res.std_errors = make([]f64, d, allocator)
	res.statistics = make([]f64, d, allocator)
	res.p_values = make([]f64, d, allocator)
	res.ci_low = make([]f64, d, allocator)
	res.ci_high = make([]f64, d, allocator)
	crit := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< d {
		se := math.sqrt(cov[j * d + j])
		res.std_errors[j] = se
		res.statistics[j] = res.params[j] / se
		res.p_values[j] = _p_normal(res.statistics[j], .Two_Sided)
		res.ci_low[j] = res.params[j] - crit * se
		res.ci_high[j] = res.params[j] + crit * se
	}
	res.linear_predictor = make([]f64, n, allocator)
	res.fitted = make([]f64, n * K, allocator)
	// probabilities from the centred coordinates, where zeta - eta does not
	// cancel for data far from 0
	zt := theta[p:]
	for i in 0 ..< n {
		eta := o.offset[i] if o.offset != nil else 0
		for c, j in x {eta += res.params[j] * c[i]}
		res.linear_predictor[i] = eta
		et := o.offset[i] if o.offset != nil else 0
		for c, j in m.cols {et += theta[j] * c[i]}
		for k in 0 ..< K {
			hi := zt[k] - et if k < q else math.inf_f64(1)
			lo := zt[k - 1] - et if k > 0 else math.inf_f64(-1)
			res.fitted[i * K + k] = _ord_prob(o.link, hi, lo)
		}
	}
	return res, true
}
