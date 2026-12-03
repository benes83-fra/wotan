package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:strings"

// Multinomial logistic regression (statsmodels' MNLogit, R's
// nnet::multinom, Stata's mlogit): with the first category as the
// baseline,
//
//     P(Y = k | x) = exp(x beta_k) / (1 + sum_{l >= 1} exp(x beta_l)),
//
// fitted by Newton's method with the analytic Hessian to the exact maximum
// (multinom stops BFGS at a relative change of 1e-8).

// Options of mnlogit and mnlogit_from_df. The zero value fits an intercept
// and gives 95% intervals.
Mnlogit_Options :: struct {
	weights:      []f64, // frequency weights >= 0 (nil = 1)
	no_intercept: bool, // leave out the constant column
	confidence:   f64, // level of the intervals (0 = 0.95)
	max_iter:     int, // Newton iterations (0 = 200)
}

Mnlogit_Result :: struct {
	levels:              int, // K, the number of categories
	categories:          []string, // their labels; categories[0] is the baseline
	names:               []string, // "Intercept" first, then the predictors (p names)
	params:              []f64, // (K - 1) x p row-major: row k - 1 holds beta_k of category k
	std_errors:          []f64, // same layout
	statistics:          []f64, // params / std_errors, compared with the standard normal
	p_values:            []f64, // two-sided
	ci_low:              []f64,
	ci_high:             []f64,
	cov:                 []f64, // ((K - 1) p) square, row-major, in the order of params
	fitted:              []f64, // n x K row-major: P(Y = k) of each observation
	n:                   int, // observations (rows)
	nobs:                f64, // sum of the weights
	df_model:            f64, // (K - 1) times the predictors besides the intercept
	df_resid:            f64, // nobs - (K - 1) p
	log_likelihood:      f64,
	null_log_likelihood: f64, // the intercept-only model (category proportions)
	lr_statistic:        f64, // 2 (llf - llf_null), chi-squared with df_model degrees of freedom
	lr_p_value:          f64,
	pseudo_r2:           f64, // McFadden's 1 - llf / llf_null
	aic:                 f64,
	bic:                 f64, // with log(nobs)
	iterations:          int,
	converged:           bool, // false when the maximum is at infinity (separation)
}

// Fits the categories y (0 .. K-1, every category present; K >= 2) on
// the columns x[j] named names[j]. Returns ok = false for invalid input:
// lengths that differ, non-finite values, codes out of range or a category
// without observations, negative weights, collinear columns, fewer
// observations than parameters per category.
//
//     res, _ := stats.mnlogit(party, {age, educ, income}, {"age", "educ", "income"})
//     defer stats.mnlogit_destroy(&res)
mnlogit :: proc(
	y: []int,
	x: [][]f64,
	names: []string,
	options := Mnlogit_Options{},
	allocator := context.allocator,
) -> (
	res: Mnlogit_Result,
	ok: bool,
) {
	return _mnlogit(y, x, names, nil, options, allocator)
}

// mnlogit on DataFrame columns. The response is a String, Int or Bool
// column; levels orders its labels (nil = sorted), the first being the
// baseline. String predictors become dummy columns name[T.label] against
// their first label. Rows with a null in any used column, or a response
// label not in levels, are dropped. weights names an optional weight
// column; options.weights is ignored.
mnlogit_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	options := Mnlogit_Options{},
	levels: []string = nil,
	weights := "",
	allocator := context.allocator,
) -> (
	res: Mnlogit_Result,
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
	y, cols, nm, wv, _ := _regression_frame(df, response, predictors, weights, "", yv) or_return
	opts := options
	opts.weights = wv
	yi := make([]int, len(y), ta)
	for v, i in y {yi[i] = int(v)}
	return _mnlogit(yi, cols, nm, order, opts, allocator)
}

mnlogit_destroy :: proc(r: ^Mnlogit_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	for s in r.categories {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.categories, allocator)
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

// Category probabilities for new observations: x[j] holds predictor j as in
// the fit (without the intercept column); returns n x K row-major.
mnlogit_predict :: proc(
	r: ^Mnlogit_Result,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	probs: []f64,
	ok: bool,
) {
	K := r.levels
	p := len(r.names)
	k0 := 1 if p > len(x) else 0
	if len(x) + k0 != p || len(x) == 0 && k0 == 0 {return nil, false}
	n := len(x[0]) if len(x) > 0 else 1
	for c in x {if len(c) != n {return nil, false}}
	probs = make([]f64, n * K, allocator)
	eta := make([]f64, K, context.temp_allocator)
	for i in 0 ..< n {
		for k in 1 ..< K {
			b := r.params[(k - 1) * p:][:p]
			e := b[0] if k0 == 1 else 0
			for c, j in x {e += b[j + k0] * c[i]}
			eta[k] = e
		}
		_softmax(eta, probs[i * K:][:K])
	}
	return probs, true
}

// ---------------------------------------------------------------------------
// internals

// probabilities exp(eta_k) / sum exp(eta_l) with eta_0 = 0; returns
// log sum exp
@(private)
_softmax :: proc(eta, pr: []f64) -> f64 {
	eta[0] = 0
	mx := 0.0
	for v in eta {mx = max(mx, v)}
	s := 0.0
	for v, k in eta {pr[k] = math.exp(v - mx); s += pr[k]}
	for &v in pr {v /= s}
	return mx + math.ln(s)
}

@(private)
_Mnl :: struct {
	n, p, K: int,
	y:       []int,
	cols:    [][]f64, // centred design (intercept first)
	wt:      []f64,
}

// log-likelihood, gradient and Hessian at theta ((K - 1) x p, centred)
@(private)
_mnl_eval :: proc(m: ^_Mnl, theta, grad, hess: []f64) -> f64 {
	n, p, K := m.n, m.p, m.K
	d := (K - 1) * p
	ta := context.temp_allocator
	eta := make([]f64, K, ta)
	pr := make([]f64, K, ta)
	xi := make([]f64, p, ta)
	if grad != nil {for &v in grad {v = 0}; for &v in hess {v = 0}}
	ll: _Sum
	for i in 0 ..< n {
		wi := m.wt[i] if m.wt != nil else 1
		if wi == 0 {continue}
		for c, j in m.cols {xi[j] = c[i]}
		for k in 1 ..< K {
			b := theta[(k - 1) * p:][:p]
			e := 0.0
			for v, j in xi {e += b[j] * v}
			eta[k] = e
		}
		lse := _softmax(eta, pr)
		_sum_add(&ll, wi * (eta[m.y[i]] - lse))
		if grad == nil {continue}
		for k in 1 ..< K {
			r := (1 if m.y[i] == k else 0) - pr[k]
			for j in 0 ..< p {grad[(k - 1) * p + j] += wi * r * xi[j]}
			for l in k ..< K {
				c := wi * pr[k] * ((1 if k == l else 0) - pr[l])
				if c == 0 {continue}
				for j in 0 ..< p {
					cj := c * xi[j]
					row := hess[((k - 1) * p + j) * d + (l - 1) * p:][:p]
					for mm in 0 ..< p {row[mm] -= cj * xi[mm]}
				}
			}
		}
	}
	if hess != nil {
		// fill the lower blocks from the upper ones
		for a in 0 ..< d {for b in 0 ..< a {
				if (a / p) > (b / p) {hess[a * d + b] = hess[b * d + a]}
			}}
	}
	return _sum(ll)
}

@(private)
_mnl_newton :: proc(
	m: ^_Mnl,
	theta: []f64,
	max_iter: int,
) -> (
	llf: f64,
	iters: int,
	converged: bool,
) {
	d := (m.K - 1) * m.p
	ta := context.temp_allocator
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	a := make([]f64, d * d, ta)
	step := make([]f64, d, ta)
	trial := make([]f64, d, ta)
	llf = _mnl_eval(m, theta, grad, hess)
	small := 0
	for iters < max_iter {
		iters += 1
		for i in 0 ..< d * d {a[i] = -hess[i]}
		copy(step, grad)
		if !_chol_solve_in_place(a, step, d) {
			// the information is singular only in the limit of separation
			return llf, iters, false
		}
		size := 0.0
		for j in 0 ..< d {size = max(size, abs(step[j]) / max(1, abs(theta[j])))}
		t := 1.0
		accepted := false
		for _ in 0 ..< 60 {
			for j in 0 ..< d {trial[j] = theta[j] + t * step[j]}
			v := _mnl_eval(m, trial, nil, nil)
			if v >= llf - 1e-12 * abs(llf) {accepted = true; break}
			t /= 2
		}
		if !accepted {return llf, iters, size < 1e-10}
		copy(theta, trial)
		llf = _mnl_eval(m, theta, grad, hess)
		if size * t < 1e-15 {converged = true; break}
		if size * t < 1e-12 {small += 1; if small >= 3 {converged = true; break}}
	}
	return llf, iters, converged
}

@(private)
_mnlogit :: proc(
	y: []int,
	x: [][]f64,
	names: []string,
	cat_names: []string,
	o: Mnlogit_Options,
	allocator := context.allocator,
) -> (
	res: Mnlogit_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || n == 0 {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	K := 0
	for v in y {if v < 0 {return {}, false}; K = max(K, v + 1)}
	if K < 2 || cat_names != nil && len(cat_names) != K {return {}, false}
	icpt := !o.no_intercept
	k0 := 1 if icpt else 0
	p := len(x) + k0
	if p == 0 {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	counts := make([]f64, K, ta)
	nobs := 0.0
	for v, i in y {wi := o.weights[i] if o.weights != nil else 1; counts[v] += wi; nobs += wi}
	for c in counts {if !(c > 0) {return {}, false}}
	if nobs <= f64(p) {return {}, false}
	m := _Mnl {
		n  = n,
		p  = p,
		K  = K,
		y  = y,
		wt = o.weights,
	}
	shift: []f64
	m.cols, shift = _centred_design(x, nil, icpt, n)
	{
		wq := make([]f64, n, ta)
		for i in 0 ..< n {wq[i] = o.weights[i] if o.weights != nil else 1}
		_, _ = _wqr(m.cols, wq, nil) or_return
	}
	d := (K - 1) * p
	theta := make([]f64, d, ta)
	if icpt {for k in 1 ..< K {theta[(k - 1) * p] = math.ln(counts[k] / counts[0])}}
	max_iter := o.max_iter if o.max_iter > 0 else 200
	llf, iters, conv := _mnl_newton(&m, theta, max_iter)

	// covariance: inverse information, each p x p block mapped back from
	// the centred design
	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_mnl_eval(&m, theta, grad, hess)
	info := make([]f64, d * d, ta)
	for i in 0 ..< d * d {info[i] = -hess[i]}
	ct := make([]f64, d * d, ta)
	if !_spd_inverse(info, ct, d) {for &v in ct {v = math.nan_f64()}}
	cov := make([]f64, d * d, allocator)
	blk := make([]f64, p * p, ta)
	for a in 0 ..< K - 1 {
		for b in 0 ..< K - 1 {
			for i in 0 ..< p {for j in 0 ..< p {blk[i * p + j] = ct[(a * p + i) * d + b * p + j]}}
			u := _uncentre_cov(blk, shift)
			for i in 0 ..< p {for j in 0 ..< p {cov[(a * p + i) * d + b * p + j] = u[i * p + j]}}
		}
	}

	res.levels, res.n, res.nobs = K, n, nobs
	res.df_model = f64((K - 1) * (p - k0))
	res.df_resid = nobs - f64(d)
	res.iterations, res.converged = iters, conv
	res.log_likelihood = llf
	ll0: _Sum
	for c in counts {_sum_add(&ll0, c * math.ln(c / nobs))}
	res.null_log_likelihood = _sum(ll0)
	res.lr_statistic = 2 * (llf - res.null_log_likelihood)
	res.lr_p_value =
		chi_squared_sf(Chi_Squared{res.df_model}, res.lr_statistic) if res.df_model > 0 else math.nan_f64()
	res.pseudo_r2 = 1 - llf / res.null_log_likelihood
	res.aic = -2 * llf + 2 * f64(d)
	res.bic = -2 * llf + f64(d) * math.ln(nobs)
	res.cov = cov
	res.names = make([]string, p, allocator)
	if icpt {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + k0] = strings.clone(s, allocator)}
	res.categories = make([]string, K, allocator)
	for k in 0 ..< K {
		res.categories[k] =
			strings.clone(cat_names[k], allocator) if cat_names != nil else fmt.aprint(k, allocator = allocator)
	}
	res.params = make([]f64, d, allocator)
	for k in 0 ..< K - 1 {
		b := theta[k * p:][:p]
		out := res.params[k * p:][:p]
		copy(out, b)
		if icpt {
			s := _Sum{b[0], 0}
			for j in 1 ..< p {_sum_add(&s, -shift[j] * b[j])}
			out[0] = _sum(s)
		}
	}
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
	// probabilities from the centred coordinates
	res.fitted = make([]f64, n * K, allocator)
	eta := make([]f64, K, ta)
	for i in 0 ..< n {
		for k in 1 ..< K {
			b := theta[(k - 1) * p:][:p]
			e := 0.0
			for c, j in m.cols {e += b[j] * c[i]}
			eta[k] = e
		}
		_softmax(eta, res.fitted[i * K:][:K])
	}
	return res, true
}
