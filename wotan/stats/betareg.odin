package stats

import w "../core"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Beta regression for responses in (0, 1) such as rates and proportions
// (R's betareg, statsmodels' BetaModel): y ~ Beta(mu phi, (1 - mu) phi) with
// mean mu = F(x beta + offset) and precision phi = exp(z gamma), so that
// Var(y) = mu (1 - mu) / (1 + phi). Fitted by Newton's method with the
// analytic Hessian to the exact maximum (betareg stops BFGS and Fisher
// scoring at a relative change of 1e-8). Standard errors come from the
// expected information as in betareg, or optionally from the observed
// information.

// Options of betareg and betareg_from_df. The zero value fits a logit
// mean model with an intercept and a constant precision, and gives 95%
// intervals with the expected information.
Betareg_Options :: struct {
	link:                   Ordinal_Link, // inverse link F of the mean (zero value: logit)
	weights:                []f64, // frequency weights >= 0 (nil = 1)
	offset:                 []f64, // added to x beta (nil = 0)
	no_intercept:           bool, // mean model without the constant
	precision_no_intercept: bool, // precision model without the constant
	observed_information:   bool, // covariance from the observed instead of the expected information
	confidence:             f64, // level of the intervals (0 = 0.95)
	max_iter:               int, // Newton iterations (0 = 200)
}

Betareg_Result :: struct {
	link:                Ordinal_Link,
	// "Intercept", the mean predictors, "precision_Intercept",
	// "precision_<z>"... (the precision coefficients are on the log scale)
	names:               []string,
	n_mean:              int, // coefficients of the mean model (the first n_mean params)
	n_precision:         int,
	params:              []f64,
	std_errors:          []f64,
	statistics:          []f64, // params / std_errors, compared with the standard normal
	p_values:            []f64, // two-sided
	ci_low:              []f64,
	ci_high:             []f64,
	cov:                 []f64, // square, row-major, in the order of params
	phi:                 f64, // the precision when it is constant (intercept only), else NaN
	phi_std_error:       f64, // its standard error (betareg's "(phi)" row)
	fitted:              []f64, // mu of each observation
	precision:           []f64, // phi of each observation
	n:                   int, // observations (rows)
	nobs:                f64, // sum of the weights
	df_resid:            f64, // nobs - len(params)
	log_likelihood:      f64,
	null_log_likelihood: f64, // constant mean and precision (with the offset); NaN without both intercepts
	lr_statistic:        f64, // 2 (llf - llf_null) on len(params) - 2 degrees of freedom
	lr_p_value:          f64,
	pseudo_r2:           f64, // squared (weighted) correlation of x beta + offset and F^-1(y), as betareg
	aic:                 f64,
	bic:                 f64, // with log(nobs)
	iterations:          int,
	converged:           bool,
}

// Fits y (all in (0, 1)) with mean regressors x[j] named names[j] and
// precision regressors z[j] named precision_names[j] (nil for a constant
// precision). Returns ok = false for invalid input: lengths that differ,
// non-finite values, y outside (0, 1), negative weights, collinear
// columns, fewer observations than parameters.
//
//     res, _ := stats.betareg(share, {income, persons}, {"income", "persons"}, nil, nil)
//     defer stats.betareg_destroy(&res)
betareg :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	z: [][]f64,
	precision_names: []string,
	options := Betareg_Options{},
	allocator := context.allocator,
) -> (
	res: Betareg_Result,
	ok: bool,
) {
	n := len(y)
	o := options
	if len(names) != len(x) || len(precision_names) != len(z) || n == 0 {return {}, false}
	for v in y {if !(v > 0 && v < 1) {return {}, false}}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	for c in z {if len(c) != n || !_all_finite(c) {return {}, false}}
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	if o.offset != nil && (len(o.offset) != n || !_all_finite(o.offset)) {return {}, false}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	icx, icz := !o.no_intercept, !o.precision_no_intercept
	kx, kz := 1 if icx else 0, 1 if icz else 0
	p, q := len(x) + kx, len(z) + kz
	if p == 0 || q == 0 {return {}, false}
	d := p + q
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	wq := make([]f64, n, ta)
	nobs := 0.0
	for i in 0 ..< n {wq[i] = o.weights[i] if o.weights != nil else 1; nobs += wq[i]}
	if nobs <= f64(d) {return {}, false}
	m := _Breg {
		n     = n,
		p     = p,
		link  = o.link,
		y     = y,
		wt    = o.weights,
		off   = o.offset,
		xicpt = icx,
		zicpt = icz,
	}
	shx, shz: []f64
	m.xc, shx = _centred_design(x, nil, icx, n)
	m.zc, shz = _centred_design(z, nil, icz, n)
	_, _ = _wqr(m.xc, wq, nil) or_return
	_, _ = _wqr(m.zc, wq, nil) or_return
	max_iter := o.max_iter if o.max_iter > 0 else 200
	theta, llf, iters, conv := _breg_fit(&m, wq, max_iter) or_return

	grad := make([]f64, d, ta)
	hess := make([]f64, d * d, ta)
	_breg_eval(&m, theta, grad, hess, expected = !o.observed_information)
	for &v in hess {v = -v}
	res.params, res.cov = _ml_uncentre(theta, hess, {0, p}, {shx, shz}, allocator)
	res.std_errors, res.statistics, res.p_values, res.ci_low, res.ci_high = _ml_table(
		res.params,
		res.cov,
		conf,
		allocator,
	)
	res.link = o.link
	res.n_mean, res.n_precision = p, q
	res.n, res.nobs = n, nobs
	res.df_resid = nobs - f64(d)
	res.iterations, res.converged = iters, conv
	// a singular information (flat in some direction, as where the
	// probabilities saturate) means the maximum is at infinity
	if !_all_finite(res.std_errors) {res.converged = false}
	res.log_likelihood = llf
	res.aic = -2 * llf + 2 * f64(d)
	res.bic = -2 * llf + f64(d) * math.ln(nobs)
	res.phi, res.phi_std_error = math.nan_f64(), math.nan_f64()
	if icz && q == 1 {
		res.phi = math.exp(res.params[p])
		res.phi_std_error = res.phi * res.std_errors[p]
	}
	res.names = make([]string, d, allocator)
	if icx {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + kx] = strings.clone(s, allocator)}
	if icz {res.names[p] = strings.clone("precision_Intercept", allocator)}
	for s, j in precision_names {res.names[p + j + kz] = fmt.aprintf("precision_%s", s, allocator = allocator)}
	// fitted means and precisions from the centred coordinates
	res.fitted = make([]f64, n, allocator)
	res.precision = make([]f64, n, allocator)
	eta := make([]f64, n, ta)
	ys := make([]f64, n, ta)
	for i in 0 ..< n {
		e, ez := 0.0, 0.0
		for c, j in m.xc {e += theta[j] * c[i]}
		if o.offset != nil {e += o.offset[i]}
		for c, j in m.zc {ez += theta[p + j] * c[i]}
		res.fitted[i], _ = _ord_cdf(o.link, e)
		res.precision[i] = math.exp(ez)
		eta[i] = e
		ys[i] = _ord_quantile(o.link, y[i])
	}
	// pseudo R^2: weighted correlation of eta and F^-1(y)
	{
		me, my := 0.0, 0.0
		for i in 0 ..< n {me += wq[i] * eta[i]; my += wq[i] * ys[i]}
		me /= nobs
		my /= nobs
		see, syy, sey := 0.0, 0.0, 0.0
		for i in 0 ..< n {
			a, b := eta[i] - me, ys[i] - my
			see += wq[i] * a * a
			syy += wq[i] * b * b
			sey += wq[i] * a * b
		}
		lo_e, hi_e := slice.min(eta), slice.max(eta)
		res.pseudo_r2 = sey * sey / (see * syy) if lo_e < hi_e && syy > 0 else math.nan_f64() // NaN for a constant eta
	}
	// null model: constant mean (with the offset) and precision, nested when
	// both models have an intercept
	res.null_log_likelihood, res.lr_statistic, res.lr_p_value =
		math.nan_f64(), math.nan_f64(), math.nan_f64()
	if icx && icz {
		m0 := m
		ones := make([]f64, n, ta)
		for &v in ones {v = 1}
		one := [][]f64{ones}
		m0.xc, m0.zc, m0.p, m0.xicpt, m0.zicpt = one, one, 1, true, true
		if _, l0, _, _, nok := _breg_fit(&m0, wq, max_iter); nok {
			res.null_log_likelihood = l0
			if d > 2 {
				res.lr_statistic = 2 * (llf - l0)
				res.lr_p_value = chi_squared_sf(Chi_Squared{f64(d - 2)}, res.lr_statistic)
			}
		}
	}
	return res, true
}

// betareg on DataFrame columns: response is a numeric column with values in
// (0, 1); predictors and precision_predictors name the columns of the two
// models (String columns become dummy columns name[T.label]); weights and
// offset name optional numeric columns, whose options are then ignored.
// Rows with a null in any used column are dropped.
betareg_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	precision_predictors: []string,
	options := Betareg_Options{},
	weights := "",
	offset := "",
	allocator := context.allocator,
) -> (
	res: Betareg_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	y, x, xn, z, zn, wv, ov, _ := _two_part_frame(
		df,
		response,
		predictors,
		precision_predictors,
		weights,
		offset,
		"",
	) or_return
	o := options
	o.weights, o.offset = wv, ov
	return betareg(y, x, xn, z, zn, o, allocator)
}

betareg_destroy :: proc(r: ^Betareg_Result, allocator := context.allocator) {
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
	delete(r.precision, allocator)
	r^ = {}
}

// Means and precisions for new observations: x and z hold the regressors
// of the two models as in the fit (without intercept columns); offset is
// nil or one value per observation.
betareg_predict :: proc(
	r: ^Betareg_Result,
	x: [][]f64,
	z: [][]f64,
	offset: []f64 = nil,
	allocator := context.allocator,
) -> (
	mean: []f64,
	precision: []f64,
	ok: bool,
) {
	p, q := r.n_mean, r.n_precision
	kx, kz := p - len(x), q - len(z)
	if kx < 0 || kx > 1 || kz < 0 || kz > 1 {return nil, nil, false}
	n := -1
	for c in x {if n < 0 {n = len(c)}; if len(c) != n {return nil, nil, false}}
	for c in z {if n < 0 {n = len(c)}; if len(c) != n {return nil, nil, false}}
	if n < 0 {n = len(offset) if offset != nil else 1}
	if offset != nil && len(offset) != n {return nil, nil, false}
	mean = make([]f64, n, allocator)
	precision = make([]f64, n, allocator)
	for i in 0 ..< n {
		e := r.params[0] if kx == 1 else 0
		for c, j in x {e += r.params[j + kx] * c[i]}
		if offset != nil {e += offset[i]}
		ez := r.params[p] if kz == 1 else 0
		for c, j in z {ez += r.params[p + j + kz] * c[i]}
		mean[i], _ = _ord_cdf(r.link, e)
		precision[i] = math.exp(ez)
	}
	return mean, precision, true
}

// ---------------------------------------------------------------------------
// internals

// psi(x) - log(x), accurate also where the two cancel (large x: from the
// asymptotic series; below 20 the difference loses only a few ulps of
// psi(x), as much as the other terms it is combined with)
@(private)
_digamma_m_log :: proc(x: f64) -> f64 {
	if x < 20 {return digamma(x) - math.ln(x)}
	s := 0.0
	r := 1 / (x * x)
	// -1/(2x) - sum B_2k / (2k x^2k)
	series :=
		-0.5 / x -
		r *
			(1.0 / 12 -
					r *
						(1.0 / 120 -
								r *
									(1.0 / 252 -
											r *
												(1.0 / 240 -
														r *
															(1.0 / 132 -
																	r *
																		(691.0 / 32760 -
																				r / 12))))))
	return s + series
}

// psi'(x) - 1/x (as _digamma_m_log)
@(private)
_trigamma_m_inv :: proc(x: f64) -> f64 {
	if x < 20 {return trigamma(x) - 1 / x}
	s := 0.0
	r := 1 / (x * x)
	// 1/(2x^2) + sum B_2k / x^(2k+1)
	series :=
		r *
		(0.5 +
				(1 / x) *
					(1.0 / 6 -
							r *
								(1.0 / 30 -
										r *
											(1.0 / 42 -
													r *
														(1.0 / 30 -
																r *
																	(5.0 / 66 -
																			r *
																				(691.0 / 2730 -
																						r *
																							7.0 /
																							6)))))))
	return s + series
}

@(private)
_Breg :: struct {
	n, p:   int,
	link:   Ordinal_Link,
	y:      []f64,
	xc, zc: [][]f64, // centred designs of the mean and precision models
	wt:     []f64,
	off:    []f64,
	xicpt:  bool, // the mean model has an intercept (first column)
	zicpt:  bool, // the precision model has an intercept (first column)
}

// log-likelihood, gradient and Hessian (or minus the expected information)
// at theta = (beta, gamma), centred coordinates
@(private)
_breg_eval :: proc(
	m: ^_Breg,
	theta, grad, hess: []f64,
	expected := false,
) -> (
	llf: f64,
	ok: bool,
) {
	p, q := m.p, len(m.zc)
	d := p + q
	ta := context.temp_allocator
	xi := make([]f64, p, ta)
	zi := make([]f64, q, ta)
	if grad != nil {for &v in grad {v = 0}; for &v in hess {v = 0}}
	ll: _Sum
	for i in 0 ..< m.n {
		wi := m.wt[i] if m.wt != nil else 1
		if wi == 0 {continue}
		y := m.y[i]
		eta, ez := 0.0, 0.0
		for c, j in m.xc {xi[j] = c[i]; eta += theta[j] * c[i]}
		if m.off != nil {eta += m.off[i]}
		for c, j in m.zc {zi[j] = c[i]; ez += theta[p + j] * c[i]}
		mu, mc := _ord_cdf(m.link, eta) // mu and 1 - mu
		phi := math.exp(ez)
		a, b := mu * phi, mc * phi
		if !(a > 0 && b > 0) || math.is_inf(phi) {return 0, false}
		l := beta_logpdf(Beta{a, b}, y)
		if !(l > math.inf_f64(-1)) || math.is_nan(l) {return 0, false}
		_sum_add(&ll, wi * l)
		if grad == nil {continue}
		f, fp := _ord_density(m.link, eta)
		da, db := _digamma_m_log(a), _digamma_m_log(b)
		ta_, tb := _trigamma_m_inv(a), _trigamma_m_inv(b)
		// y* - mu* = log(y / (1 - y)) - (psi(a) - psi(b))
		r := math.ln(y) - math.log1p(-y) - (math.ln(mu) - math.ln(mc)) - da + db
		lm := phi * r
		lp := mu * r + math.log1p(-y) - math.ln(mc) - db + _digamma_m_log(phi)
		s1 := 1 / a + 1 / b + ta_ + tb // psi'(a) + psi'(b)
		c2 := mu * ta_ - mc * tb // mu psi'(a) - (1 - mu) psi'(b)
		ipp := mu * mu * ta_ + mc * mc * tb - _trigamma_m_inv(phi) // -d2l/dphi2
		le := lm * f
		lz := lp * phi
		lee, lez, lzz: f64
		if expected {
			lee = -phi * phi * s1 * f * f
			lez = -phi * phi * c2 * f
			lzz = -ipp * phi * phi
		} else {
			lee = -phi * phi * s1 * f * f + lm * fp
			lez = (r - phi * c2) * f * phi
			lzz = -ipp * phi * phi + lz
		}
		for j in 0 ..< p {
			grad[j] += wi * le * xi[j]
			c := wi * lee * xi[j]
			row := hess[j * d:]
			for k in j ..< p {row[k] += c * xi[k]}
			c2z := wi * lez * xi[j]
			for k in 0 ..< q {row[p + k] += c2z * zi[k]}
		}
		for j in 0 ..< q {
			grad[p + j] += wi * lz * zi[j]
			c := wi * lzz * zi[j]
			row := hess[(p + j) * d:]
			for k in j ..< q {row[p + k] += c * zi[k]}
		}
	}
	if hess != nil {for a in 0 ..< d {for b in 0 ..< a {hess[a * d + b] = hess[b * d + a]}}}
	return _sum(ll), true
}

// two starts, keeping the higher maximum: betareg's (least squares of
// F^-1(y) on x) and a constant mean F^-1(mean y) with zero slopes (F^-1(y)
// is extreme for y near 0 or 1, and the cauchit likelihood is not
// log-concave); the precision from the moments in both. A start where the
// likelihood is not finite is skipped.
@(private)
_breg_fit :: proc(
	m: ^_Breg,
	wq: []f64,
	max_iter: int,
) -> (
	theta: []f64,
	llf: f64,
	iters: int,
	conv: bool,
	ok: bool,
) {
	p, q := m.p, len(m.zc)
	n := m.n
	ta := context.temp_allocator
	s1 := make([]f64, p + q, ta)
	g := make([]f64, n, ta)
	for i in 0 ..< n {g[i] = _ord_quantile(m.link, m.y[i]) - (m.off[i] if m.off != nil else 0)}
	if r, qz, lok := _wqr(m.xc, wq, g); lok {
		for j := p - 1; j >= 0; j -= 1 {
			s := qz[j]
			for k in j + 1 ..< p {s -= r[j * p + k] * s1[k]}
			s1[j] = s / r[j * p + j]
		}
	}
	s2 := make([]f64, p + q, ta)
	if m.xicpt {
		my, mo, sw := 0.0, 0.0, 0.0
		for i in 0 ..< n {
			my += wq[i] * m.y[i]
			mo += wq[i] * (m.off[i] if m.off != nil else 0)
			sw += wq[i]
		}
		s2[0] = _ord_quantile(m.link, my / sw) - mo / sw
	}
	eval :: proc(theta, grad, hess: []f64, data: rawptr) -> (f64, bool) {
		return _breg_eval((^_Breg)(data), theta, grad, hess)
	}
	for st in ([2][]f64{s1, s2}) {
		_breg_phi_start(m, st, wq)
		r := opt.newton_maximize(eval, st, m, {max_iter = max_iter})
		v, it, c, sok := r.f, r.iterations, r.converged, r.ok
		if sok && (theta == nil || v > llf) {theta, llf, iters, conv = st, v, it, c}
	}
	return theta, llf, iters, conv, theta != nil
}

// precision from the moments on the response scale:
// phi = mean(mu (1 - mu)) / var(y - mu) - 1 (betareg maps the residual
// variance of F^-1(y) by the delta method instead, which explodes where the
// density of the link is tiny)
@(private)
_breg_phi_start :: proc(m: ^_Breg, theta, wq: []f64) {
	if !m.zicpt {return}
	p := m.p
	sv, ss, sw := 0.0, 0.0, 0.0
	for i in 0 ..< m.n {
		eta := 0.0
		for c, j in m.xc {eta += theta[j] * c[i]}
		if m.off != nil {eta += m.off[i]}
		mu, mc := _ord_cdf(m.link, eta)
		e := m.y[i] - mu
		sv += wq[i] * mu * mc
		ss += wq[i] * e * e
		sw += wq[i]
	}
	phi0 := (sv / sw) / (ss / max(sw - f64(p), 1)) - 1
	theta[p] = math.ln(phi0) if phi0 > 0 && !math.is_inf(phi0) else 0
}
