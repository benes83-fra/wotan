package stats

import w "../core"
import la "../linalg"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Generalized linear mixed models with one grouping factor (R's
// lme4::glmer with a single (1 + slopes | group) term):
//
//     g(E[y | b]) = X beta + Z b + offset,   b_g ~ N(0, Psi) per group g,
//
// for binomial and Poisson responses. As in lme4, Psi = Lambda Lambdaᵀ
// with Lambda lower triangular (theta), b = Lambda u, and the likelihood
// integral over u is approximated per group around its mode û:
//
// - Laplace (n_agq <= 1, lme4's default): h(û) - ½ log det H, with
//   h(u) = log f(y | u) - ½ uᵀu and H = I + Λᵀ Zᵀ W Z Λ, W the Fisher weights
//   at the mode (the matrix of lme4's penalised IRLS);
// - adaptive Gauss-Hermite quadrature with n_agq nodes (one random effect
//   only, as lme4's nAGQ > 1), centred at û and scaled by H^(-1/2).
//
// The approximate deviance is minimised over (theta, beta) jointly, by
// L-BFGS and then Newton steps, with its exact gradient: the derivatives of
// the mode follow from the implicit function theorem. The fit stops at the
// minimum itself, where lme4 stops at the tolerance of its derivative-free
// optimiser, so lme4's estimates agree to about 3 or 4 digits.

// Options of glmm and glmm_from_df. The zero value is lme4's default: the
// canonical link, the Laplace approximation, a fixed intercept, a random
// intercept, 95% intervals.
Glmm_Options :: struct {
	link:                Link, // Binomial: Logit (default), Probit, Cloglog; Poisson: Log (default), Identity, Sqrt
	trials:              []f64, // Binomial: trials per observation, y then counts the successes (nil = y in [0, 1])
	offset:              []f64, // added to the linear predictor (nil = none)
	no_intercept:        bool, // leave out the fixed constant column
	no_random_intercept: bool, // random slopes only
	n_agq:               int, // 0 or 1: Laplace; 2 to 100: adaptive Gauss-Hermite with n_agq nodes (one random effect only)
	confidence:          f64, // level of the intervals (0 = 0.95)
	max_iter:            int, // Newton iterations, after at most 30 of L-BFGS (0 = 100)
}

Glmm_Result :: struct {
	family:           Family,
	link:             Link, // never .Default
	n_agq:            int, // 1 for Laplace
	intercept:        bool,
	random_intercept: bool,
	names:            []string, // fixed effects: "Intercept" first, then the predictors
	params:           []f64, // beta
	std_errors:       []f64,
	statistics:       []f64, // z = params / std_errors
	p_values:         []f64, // two-sided, normal
	ci_low:           []f64,
	ci_high:          []f64, // Wald intervals
	cov:              []f64, // covariance of beta, p x p row-major: the beta block of 2 H⁻¹, H the Hessian of the deviance in (theta, beta) (lme4's vcov)
	random_names:     []string, // the random effects: "Intercept" (unless left out), then the slope columns
	cov_random:       []f64, // Psi = Lambda Lambdaᵀ, q x q row-major
	theta:            []f64, // Lambda's lower triangle by columns, diagonal >= 0 (lme4's theta)
	group_ids:        []int, // the groups in sorted order (codes 0, 1, ... for glmm_from_df)
	group_names:      []string,
	random_effects:   []f64, // conditional modes b = Lambda û, one row of q values per group (lme4's ranef)
	fitted:           []f64, // mu of every observation with its group's random effects, in input order (proportions for Binomial)
	linear_predictor: []f64, // eta = X beta + Z b + offset
	n:                int,
	n_groups:         int,
	log_likelihood:   f64, // the approximate log-likelihood, with the binomial and Poisson constants (lme4's logLik)
	deviance:         f64, // -2 log_likelihood
	aic:              f64, // deviance + 2 k, k = p + q (q + 1) / 2
	bic:              f64, // deviance + k ln n
	iterations:       int, // L-BFGS and Newton iterations
	converged:        bool,
}

// Fits a GLMM of y on the fixed predictors x[j] (named names[j]) with
// observations grouped by groups[i] (any integers). Each group has a random
// intercept and random slopes on the columns z[k] (named z_names[k]); Psi is
// unstructured. family is Binomial or Poisson. Returns ok = false for
// invalid input: lengths that differ, non-finite values, y outside the
// family's support, another family or link, fewer than two groups,
// collinear fixed predictors, no random effect, n_agq > 100, n_agq > 1 with
// more than one random effect. A fit that does not converge returns ok = true with
// converged = false.
//
//     res, _ := stats.glmm(incidence, {p2, p3, p4}, {"period2", "period3", "period4"},
//                          herd, nil, nil, .Binomial, {trials = size})
//     defer stats.glmm_destroy(&res)
//     fmt.println(stats.glmm_summary(&res, context.temp_allocator))
glmm :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	groups: []int,
	z: [][]f64,
	z_names: []string,
	family: Family,
	options := Glmm_Options{},
	allocator := context.allocator,
) -> (
	res: Glmm_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || len(z_names) != len(z) || len(groups) != n || !_all_finite(y) {
		return {}, false
	}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	for c in z {if len(c) != n || !_all_finite(c) {return {}, false}}
	if options.offset != nil &&
	   (len(options.offset) != n || !_all_finite(options.offset)) {return {}, false}
	if options.trials != nil &&
	   (family != .Binomial || len(options.trials) != n) {return {}, false}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	link := options.link if options.link != .Default else _canonical_link(family)
	#partial switch family {
	case .Binomial:
		if link != .Logit && link != .Probit && link != .Cloglog {return {}, false}
	case .Poisson:
		if link != .Log && link != .Identity && link != .Sqrt {return {}, false}
	case:
		return {}, false
	}
	intercept := !options.no_intercept
	rint := !options.no_random_intercept
	p := len(x) + (1 if intercept else 0)
	q := len(z) + (1 if rint else 0)
	nagq := max(options.n_agq, 1)
	if p == 0 || q == 0 || n <= p || (nagq > 1 && q != 1) || nagq > 100 {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	// response on the family's scale, as glm
	ys := make([]f64, n, ta)
	yc := make([]f64, n, ta)
	prior := make([]f64, n, ta)
	lconst: _Sum
	for v, i in y {
		prior[i], ys[i], yc[i] = 1, v, 1 - v
		if options.trials != nil {
			t := options.trials[i]
			if !(t > 0) || math.is_inf(t) || v < 0 || v > t {return {}, false}
			prior[i], ys[i], yc[i] = t, v / t, (t - v) / t
			_sum_add(&lconst, log_gamma(t + 1) - log_gamma(v + 1) - log_gamma(t - v + 1))
		}
		if !_glm_y_ok(family, ys[i]) {return {}, false}
		if family == .Poisson {_sum_add(&lconst, -log_gamma(v + 1))}
	}

	// rows sorted by group
	Key :: struct {
		g, i: int,
	}
	keys := make([]Key, n, ta)
	for i in 0 ..< n {keys[i] = {groups[i], i}}
	slice.sort_by(keys, proc(a, b: Key) -> bool {return a.g < b.g || (a.g == b.g && a.i < b.i)})
	order := make([]int, n, ta)
	ids := make([dynamic]int, 0, ta)
	start := make([dynamic]int, 0, ta)
	longest := 0
	for k, r in keys {
		order[r] = k.i
		if r == 0 || k.g != keys[r - 1].g {
			if len(start) > 0 {longest = max(longest, r - start[len(start) - 1])}
			append(&ids, k.g)
			append(&start, r)
		}
	}
	longest = max(longest, n - start[len(start) - 1])
	append(&start, n)
	ng := len(ids)
	if ng < 2 {return {}, false}

	m := _Glmm {
		n      = n,
		p      = p,
		q      = q,
		ng     = ng,
		nt     = q * (q + 1) / 2,
		family = family,
		link   = link,
		start  = start[:],
		X      = make([]f64, n * p, ta),
		Z      = make([]f64, n * q, ta),
		y      = make([]f64, n, ta),
		yc     = make([]f64, n, ta),
		prior  = make([]f64, n, ta),
		offset = make([]f64, n, ta),
		lconst = _sum(lconst),
		u      = make([]f64, ng * q, ta),
		lam    = make([]f64, q * q, ta),
	}
	for i, r in order {
		m.y[r], m.yc[r], m.prior[r] = ys[i], yc[i], prior[i]
		if options.offset != nil {m.offset[r] = options.offset[i]}
		row := m.X[r * p:][:p]
		k := 0
		if intercept {row[0] = 1; k = 1}
		for c, j in x {row[j + k] = c[i]}
		zr := m.Z[r * q:][:q]
		k = 0
		if rint {zr[0] = 1; k = 1}
		for c, j in z {zr[j + k] = c[i]}
	}
	_glmm_work(&m, longest)

	// start: the GLM without random effects (theta = 0), theta = 1 on the
	// diagonal (lme4)
	npar := m.nt + p
	par := make([]f64, npar, ta)
	{
		fit := glm(
			y,
			x,
			names,
			family,
			{
				link = link,
				trials = options.trials,
				offset = options.offset,
				no_intercept = !intercept,
			},
			ta,
		) or_return
		copy(par[m.nt:], fit.params)
		k := 0
		for j in 0 ..< q {for i in j ..< q {par[k] = 1 if i == j else 0; k += 1}}
	}
	max_iter := options.max_iter if options.max_iter > 0 else 100

	// Laplace first; quadrature continues from its optimum
	m.nagq = 1
	dev, iters, conv := _glmm_minimize(&m, par, max_iter)
	if nagq > 1 {
		m.nagq = nagq
		m.gh_x = make([]f64, nagq, ta)
		m.gh_w = make([]f64, nagq, ta)
		_gauss_hermite(nagq, m.gh_x, m.gh_w)
		dev2, it2, conv2 := _glmm_minimize(&m, par, max_iter)
		dev, conv = dev2, conv2
		iters += it2
	}
	// The deviance is even in each column of Lambda, so a zero diagonal
	// element is a stationary point that may be a maximum along it: restart
	// from that element at 0.3 and keep the lower deviance.
	{
		trial := make([]f64, npar, ta)
		for j in 0 ..< q {
			kd := j * q - j * (j - 1) / 2
			if abs(par[kd]) > 1e-3 {continue}
			copy(trial, par)
			trial[kd] = 0.3
			d2, it2, c2 := _glmm_minimize(&m, trial, max_iter)
			iters += it2
			if d2 < dev - 1e-10 * abs(dev) {
				copy(par, trial)
				dev, conv = d2, c2
			}
		}
	}
	if math.is_inf(dev) || math.is_nan(dev) {return {}, false}
	res.iterations, res.converged = iters, conv

	// Lambda with a non-negative diagonal (the sign of a column of u is free)
	_glmm_lambda(&m, par[:m.nt])
	for j in 0 ..< q {
		if m.lam[j * q + j] < 0 {for i in j ..< q {m.lam[i * q + j] = -m.lam[i * q + j]}}
	}
	{
		k := 0
		for j in 0 ..< q {for i in j ..< q {par[k] = m.lam[i * q + j]; k += 1}}
	}
	for &v in m.u {v = 0} 	// fresh modes for the flipped columns
	grad := make([]f64, npar, ta)
	dev = _glmm_eval(&m, par, grad)
	if math.is_inf(dev) || math.is_nan(dev) {return {}, false}

	// cov(beta): the beta block of 2 H⁻¹ (lme4's vcov), H the Hessian of the
	// deviance; the beta block of H alone (conditional on theta) when H is
	// not positive definite, as at a variance of 0
	beta := par[m.nt:]
	cov := make([]f64, p * p, ta)
	{
		hess := make([]f64, npar * npar, ta)
		steps := make([]f64, npar, ta)
		_glmm_steps(&m, par, 1e-4, steps)
		hok := opt.hessian_from_gradient(_glmm_gradient_fn, par, steps, hess, &m)
		inv := make([]f64, npar * npar, ta)
		a := slice.clone(hess, ta)
		full := hok && la.chol_factor(a, npar)
		if full {
			la.chol_inverse(a, npar, inv)
			for i in 0 ..< p {for j in 0 ..< p {cov[i * p + j] = 2 * inv[(m.nt + i) * npar + m.nt + j]}}
		} else {
			bb := make([]f64, p * p, ta)
			for i in 0 ..< p {for j in 0 ..< p {bb[i * p + j] = 0.5 * hess[(m.nt + i) * npar + m.nt + j]}}
			if hok && la.chol_factor(bb, p) {
				la.chol_inverse(bb, p, cov)
			} else {
				for &v in cov {v = math.nan_f64()}
			}
		}
		dev = _glmm_eval(&m, par, nil) // modes at the estimate again
	}

	res.family, res.link, res.n_agq = family, link, nagq
	res.intercept, res.random_intercept = intercept, rint
	res.n, res.n_groups = n, ng
	res.deviance = dev
	res.log_likelihood = -dev / 2
	kpar := f64(p + m.nt)
	res.aic = dev + 2 * kpar
	res.bic = dev + kpar * math.ln(f64(n))

	res.names = make([]string, p, allocator)
	if intercept {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + (1 if intercept else 0)] = strings.clone(s, allocator)}
	res.random_names = make([]string, q, allocator)
	if rint {res.random_names[0] = strings.clone("Intercept", allocator)}
	for s, j in z_names {res.random_names[j + (1 if rint else 0)] = strings.clone(s, allocator)}

	res.params = slice.clone(beta, allocator)
	res.cov = slice.clone(cov, allocator)
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	crit := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< p {
		se := math.sqrt(cov[j * p + j])
		b := beta[j]
		res.std_errors[j] = se
		res.statistics[j] = b / se
		res.p_values[j] = _p_normal(res.statistics[j], .Two_Sided)
		res.ci_low[j], res.ci_high[j] = b - crit * se, b + crit * se
	}
	res.theta = slice.clone(par[:m.nt], allocator)
	res.cov_random = make([]f64, q * q, allocator)
	for a in 0 ..< q {
		for b in 0 ..< q {
			s := 0.0
			for c in 0 ..= min(a, b) {s += m.lam[a * q + c] * m.lam[b * q + c]}
			res.cov_random[a * q + b] = s
		}
	}
	res.group_ids = slice.clone(ids[:], allocator)
	res.group_names = make([]string, ng, allocator)
	for id, g in ids {res.group_names[g] = fmt.aprint(id, allocator = allocator)}
	res.random_effects = make([]f64, ng * q, allocator)
	for g in 0 ..< ng {
		for a in 0 ..< q {
			s := 0.0
			for c in 0 ..= a {s += m.lam[a * q + c] * m.u[g * q + c]}
			res.random_effects[g * q + a] = s
		}
	}
	res.fitted = make([]f64, n, allocator)
	res.linear_predictor = make([]f64, n, allocator)
	for g in 0 ..< ng {
		b := res.random_effects[g * q:][:q]
		for r in m.start[g] ..< m.start[g + 1] {
			f := m.offset[r]
			for j in 0 ..< p {f += m.X[r * p + j] * beta[j]}
			for a in 0 ..< q {f += m.Z[r * q + a] * b[a]}
			mu, _, _ := _linkinv(link, f)
			res.linear_predictor[order[r]] = f
			res.fitted[order[r]] = mu
		}
	}
	return res, true
}

// glmm on DataFrame columns, as mixed_from_df: Int, Float and Bool
// predictors enter as numbers, a String predictor with L labels as L - 1
// indicator columns "name[T.label]"; `group` names a String, Int or Bool
// column (group_ids are then the codes 0, 1, ... of its sorted labels and
// group_names the labels); `random_slopes` name numeric columns. `trials`
// and `offset` name optional columns for options.trials and options.offset
// (slices in options are ignored). Rows with a null in any column used are
// left out.
glmm_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	group: string,
	random_slopes: []string,
	family: Family,
	options := Glmm_Options{},
	trials := "",
	offset := "",
	allocator := context.allocator,
) -> (
	res: Glmm_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	extra := make([dynamic]string, 0, 2, context.temp_allocator)
	if trials != "" {append(&extra, trials)}
	if offset != "" {append(&extra, offset)}
	fr := _mixed_frame(df, response, predictors, group, random_slopes, extra[:]) or_return
	o := options
	o.trials, o.offset = nil, nil
	k := 0
	if trials != "" {o.trials = fr.extra[k]; k += 1}
	if offset != "" {o.offset = fr.extra[k]}
	res = glmm(
		fr.y,
		fr.x,
		fr.names,
		fr.groups,
		fr.z,
		random_slopes,
		family,
		o,
		allocator,
	) or_return
	for g in 0 ..< res.n_groups {
		delete(res.group_names[g], allocator)
		res.group_names[g] = strings.clone(fr.labels[res.group_ids[g]], allocator)
	}
	return res, true
}

glmm_destroy :: proc(r: ^Glmm_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	for s in r.random_names {delete(s, allocator)}
	for s in r.group_names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.random_names, allocator)
	delete(r.group_names, allocator)
	delete(r.params, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.cov_random, allocator)
	delete(r.theta, allocator)
	delete(r.group_ids, allocator)
	delete(r.random_effects, allocator)
	delete(r.fitted, allocator)
	delete(r.linear_predictor, allocator)
	r^ = {}
}

// Predictions for new observations: x[j] holds fixed predictor j as in the
// fit (without the intercept column). With groups (ids as in the fit) and
// the random-slope columns z, the conditional modes of each row's group are
// added; a group not in the fit gets b = 0, as without groups (the
// prediction for a typical group, b = 0). offset is added when given.
// response = true gives mu (proportions for Binomial), false eta.
glmm_predict :: proc(
	r: ^Glmm_Result,
	x: [][]f64,
	groups: []int = nil,
	z: [][]f64 = nil,
	offset: []f64 = nil,
	response := true,
	allocator := context.allocator,
) -> (
	pred: []f64,
	ok: bool,
) {
	k := 1 if r.intercept else 0
	if len(x) + k != len(r.params) {return nil, false}
	q := len(r.random_names)
	rint := r.random_intercept
	n := len(x[0]) if len(x) > 0 else (len(groups) if groups != nil else len(offset))
	for c in x {if len(c) != n {return nil, false}}
	if offset != nil && len(offset) != n {return nil, false}
	if groups != nil {
		if len(groups) != n || len(z) + (1 if rint else 0) != q {return nil, false}
		for c in z {if len(c) != n {return nil, false}}
	}
	pred = make([]f64, n, allocator)
	for i in 0 ..< n {
		f := r.params[0] if r.intercept else 0
		if offset != nil {f += offset[i]}
		for c, j in x {f += r.params[j + k] * c[i]}
		if groups != nil {
			if g, found := slice.binary_search(r.group_ids, groups[i]); found {
				b := r.random_effects[g * q:][:q]
				o := 0
				if rint {f += b[0]; o = 1}
				for c, a in z {f += b[a + o] * c[i]}
			}
		}
		if response {
			mu, _, _ := _linkinv(r.link, f)
			pred[i] = mu
		} else {
			pred[i] = f
		}
	}
	return pred, true
}

// Likelihood-ratio test of a GLMM against a larger one that contains it:
// 2 (llf_full - llf_restricted), chi-squared with the difference in the
// number of parameters (fixed effects and theta). Both fits need the same
// observations, family, link and approximation. For a variance tested at
// its boundary 0 the p-value is conservative.
glmm_lr_test :: proc(restricted, full: ^Glmm_Result) -> (res: Test_Result, ok: bool) {
	k :: proc(r: ^Glmm_Result) -> int {
		q := len(r.random_names)
		return len(r.params) + q * (q + 1) / 2
	}
	df := k(full) - k(restricted)
	if df <= 0 ||
	   full.n != restricted.n ||
	   full.family != restricted.family ||
	   full.link != restricted.link ||
	   full.n_agq != restricted.n_agq {return {}, false}
	res.statistic = 2 * (full.log_likelihood - restricted.log_likelihood)
	res.df = f64(df)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, max(res.statistic, 0))
	return res, true
}

// A summary table in the style of mixed_summary.
glmm_summary :: proc(r: ^Glmm_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	approx :=
		"Laplace approximation" if r.n_agq <= 1 else fmt.tprintf("adaptive Gauss-Hermite quadrature, %d nodes", r.n_agq)
	fmt.sbprintf(
		&b,
		"Generalized linear mixed model: %v, %v link (%s)\nObservations: %d    Groups: %d\n",
		r.family,
		r.link,
		approx,
		r.n,
		r.n_groups,
	)
	fmt.sbprintf(
		&b,
		"Log-likelihood: %.6g    Deviance: %.6g    AIC: %.6g    BIC: %.6g\n",
		r.log_likelihood,
		r.deviance,
		r.aic,
		r.bic,
	)
	fmt.sbprintf(&b, "Iterations: %d%s\n", r.iterations, "" if r.converged else " (NOT CONVERGED)")
	wn := 9
	for s in r.names {wn = max(wn, len(s))}
	for s, a in r.random_names {
		wn = max(wn, len(s) + 4)
		for t in r.random_names[:a] {wn = max(wn, len(s) + len(t) + 7)}
	}
	fmt.sbprintf(
		&b,
		"%*s %11s %11s %9s %9s %11s %11s\n",
		wn,
		"",
		"coef",
		"std err",
		"z",
		"P>|z|",
		"[lower",
		"upper]",
	)
	for s, j in r.names {
		fmt.sbprintf(
			&b,
			"%-*s %11.4g %11.4g %9.3f %9.3g %11.4g %11.4g\n",
			wn,
			s,
			r.params[j],
			r.std_errors[j],
			r.statistics[j],
			r.p_values[j],
			r.ci_low[j],
			r.ci_high[j],
		)
	}
	q := len(r.random_names)
	fmt.sbprintf(&b, "Random effects (variance / covariance):\n")
	for a in 0 ..< q {
		for c in 0 ..= a {
			label :=
				fmt.tprintf("%s Var", r.random_names[a]) if a == c else fmt.tprintf("%s x %s Cov", r.random_names[c], r.random_names[a])
			fmt.sbprintf(&b, "%-*s %11.4g\n", wn, label, r.cov_random[a * q + c])
		}
	}
	return strings.to_string(b)
}

// ---------------------------------------------------------------------------
// internals

@(private)
_Glmm :: struct {
	n, p, q, ng, nt: int,
	nagq:            int, // 1: Laplace
	family:          Family,
	link:            Link,
	start:           []int, // rows of group g: start[g] ..< start[g + 1]
	X, Z:            []f64, // n x p and n x q row-major, rows sorted by group
	y, yc:           []f64, // response on the family's scale and 1 - y
	prior:           []f64, // trials (Binomial with trials), else 1
	offset:          []f64,
	lconst:          f64, // the constants of the log-likelihood
	u:               []f64, // ng x q modes (warm starts between evaluations)
	lam:             []f64, // Lambda, q x q
	gh_x, gh_w:      []f64, // Gauss-Hermite rule (weight e^(-x²))
	// work for one group (rows up to the largest group)
	zl:              []f64, // rows of Z Lambda
	off:             []f64, // X beta + offset
	d1, o, wf, dwf:  []f64, // ℓ', -ℓ'', Fisher weight, its derivative at the mode
	sv, deta:        []f64,
	hz:              []f64, // rows of H⁻¹ zl
	gnode:           []f64, // AGQ: per node, the partial derivatives of h
	H, A, Hc, Ac:    []f64, // q x q
	vq, cq, dq:      []f64, // q
	ubar:            []f64, // q
}

@(private)
_glmm_work :: proc(m: ^_Glmm, longest: int) {
	ta := context.temp_allocator
	q := m.q
	npar := m.nt + m.p
	m.zl = make([]f64, longest * q, ta)
	m.off = make([]f64, longest, ta)
	m.d1 = make([]f64, longest, ta)
	m.o = make([]f64, longest, ta)
	m.wf = make([]f64, longest, ta)
	m.dwf = make([]f64, longest, ta)
	m.sv = make([]f64, longest, ta)
	m.deta = make([]f64, longest, ta)
	m.hz = make([]f64, longest * q, ta)
	m.gnode = make([]f64, npar, ta)
	m.H = make([]f64, q * q, ta)
	m.A = make([]f64, q * q, ta)
	m.Hc = make([]f64, q * q, ta)
	m.Ac = make([]f64, q * q, ta)
	m.vq = make([]f64, q, ta)
	m.cq = make([]f64, q, ta)
	m.dq = make([]f64, q, ta)
	m.ubar = make([]f64, q, ta)
}

@(private)
_glmm_lambda :: proc(m: ^_Glmm, theta: []f64) {
	q := m.q
	for &v in m.lam {v = 0}
	k := 0
	for j in 0 ..< q {for i in j ..< q {m.lam[i * q + j] = theta[k]; k += 1}}
}

// μ''/μ' of the link at eta (mu, muc as from _linkinv)
@(private)
_glmm_mu_ratio :: proc(l: Link, eta, mu, muc: f64) -> f64 {
	#partial switch l {
	case .Logit:
		return muc - mu
	case .Probit:
		return -eta
	case .Cloglog:
		return -expm1(eta)
	case .Log:
		return 1
	case .Sqrt:
		return 1 / eta
	}
	return 0 // identity
}

// Observation i at eta: the log-density without its constant, ℓ', ℓ''
// (observed), the Fisher weight μ'²/V (times the trials) and its derivative;
// ok = false outside the support
@(private)
_glmm_obs :: proc(m: ^_Glmm, i: int, eta: f64) -> (l, d1, d2, wf, dwf: f64, ok: bool) {
	mu, muc, dmu := _linkinv(m.link, eta)
	t := m.prior[i]
	y := m.y[i]
	v, dv, e: f64
	if m.family == .Binomial {
		if !(mu > 0 && muc > 0) || !(dmu > 0) {return}
		v, dv = mu * muc, muc - mu
		e = y - mu if mu <= 0.5 else muc - m.yc[i]
		if y > 0 {l += t * y * math.ln(mu)}
		if m.yc[i] > 0 {l += t * m.yc[i] * math.ln(muc)}
	} else {
		if !(mu > 0) || math.is_inf(mu) || dmu == 0 {return}
		v, dv, e = mu, 1, y - mu
		l = -mu
		if y > 0 {l += y * math.ln(mu)}
	}
	rho := _glmm_mu_ratio(m.link, eta, mu, muc)
	r := dmu / v
	d1 = t * e * r
	d2 = t * r * (e * (rho - r * dv) - dmu)
	wf = t * dmu * r
	dwf = t * r * dmu * (2 * rho - r * dv)
	ok = !math.is_nan(l) && !math.is_inf(l)
	return
}

// h(u) = Σ ℓ_i - ½ uᵀu over the rows of group g, given m.zl and m.off; with
// grad, H and A (all or none): ∂h/∂u, the Fisher matrix I + Σ W zl zlᵀ and
// the observed information I + Σ (-ℓ'') zl zlᵀ
@(private)
_glmm_h :: proc(m: ^_Glmm, r0, nr: int, u: []f64, grad, H, A: []f64) -> (h: f64, ok: bool) {
	q := m.q
	s: _Sum
	if grad != nil {
		for a in 0 ..< q {grad[a] = -u[a]}
		for &v in H {v = 0}
		for &v in A {v = 0}
		for a in 0 ..< q {H[a * q + a] = 1; A[a * q + a] = 1}
	}
	for r in 0 ..< nr {
		zl := m.zl[r * q:][:q]
		eta := m.off[r]
		for a in 0 ..< q {eta += zl[a] * u[a]}
		l, d1, d2, wf, _ := _glmm_obs(m, r0 + r, eta) or_return
		_sum_add(&s, l)
		if grad != nil {
			for a in 0 ..< q {
				grad[a] += d1 * zl[a]
				for b in 0 ..= a {
					H[a * q + b] += wf * zl[a] * zl[b]
					A[a * q + b] -= d2 * zl[a] * zl[b]
				}
			}
		}
	}
	if grad != nil {
		for a in 0 ..< q {for b in 0 ..< a {H[b * q + a] = H[a * q + b]; A[b * q + a] = A[a * q + b]}}
	}
	for a in 0 ..< q {_sum_add(&s, -0.5 * u[a] * u[a])}
	return _sum(s), true
}

// The approximate log-likelihood contribution of group g (without the
// constants), and with grad != nil its gradient in (theta, beta) added to grad
@(private)
_glmm_group :: proc(m: ^_Glmm, g: int, beta: []f64, grad: []f64) -> (lg: f64, ok: bool) {
	q, p, nt := m.q, m.p, m.nt
	r0, r1 := m.start[g], m.start[g + 1]
	nr := r1 - r0
	for r in 0 ..< nr {
		row := r0 + r
		f := m.offset[row]
		for j in 0 ..< p {f += m.X[row * p + j] * beta[j]}
		m.off[r] = f
		z := m.Z[row * q:][:q]
		for a in 0 ..< q {
			s := 0.0
			for c in a ..< q {s += z[c] * m.lam[c * q + a]}
			m.zl[r * q + a] = s
		}
	}

	// the mode by Newton's method on the observed information (quadratic
	// convergence), Fisher scoring where that is not positive definite, with
	// step halving, from the last mode
	u := m.u[g * q:][:q]
	gu, step := m.vq, m.cq
	hu, hok := _glmm_h(m, r0, nr, u, gu, m.H, m.A)
	if !hok {
		for &v in u {v = 0}
		hu = _glmm_h(m, r0, nr, u, gu, m.H, m.A) or_return
	}
	for _ in 0 ..< 200 {
		copy(m.Hc, m.A)
		copy(step, gu)
		if !la.chol_factor(m.Hc, q) {
			copy(m.Hc, m.H)
			if !la.chol_factor(m.Hc, q) {return}
		}
		la.chol_solve(m.Hc, q, step)
		size := 0.0
		for a in 0 ..< q {size = max(size, abs(step[a]) / max(1, abs(u[a])))}
		t := 1.0
		accepted := false
		for _ in 0 ..< 60 {
			for a in 0 ..< q {m.ubar[a] = u[a] + t * step[a]}
			hn, nok := _glmm_h(m, r0, nr, m.ubar, nil, nil, nil)
			if nok && hn >= hu - 1e-13 * abs(hu) {accepted = true; break}
			t /= 2
		}
		if !accepted {break}
		copy(u, m.ubar)
		hu = _glmm_h(m, r0, nr, u, gu, m.H, m.A) or_return
		if size * t <= 1e-14 {break}
	}

	// at the mode: ℓ', -ℓ'', W, W' per row; H (Fisher) and A (observed)
	for &v in m.A {v = 0}
	for a in 0 ..< q {m.A[a * q + a] = 1}
	for r in 0 ..< nr {
		zl := m.zl[r * q:][:q]
		eta := m.off[r]
		for a in 0 ..< q {eta += zl[a] * u[a]}
		_, d1, d2, wf, dwf := _glmm_obs(m, r0 + r, eta) or_return
		m.d1[r], m.o[r], m.wf[r], m.dwf[r] = d1, -d2, wf, dwf
		for a in 0 ..< q {for b in 0 ..< q {m.A[a * q + b] += -d2 * zl[a] * zl[b]}}
	}
	copy(m.Hc, m.H)
	if !la.chol_factor(m.Hc, q) {return}
	logdet := 0.0
	for a in 0 ..< q {logdet += 2 * math.ln(m.Hc[a * q + a])}
	lap := hu - 0.5 * logdet
	lg = lap

	// AGQ: one random effect, nodes û + √2 σ x_k, σ = H^(-1/2)
	sigma, lse := 0.0, 0.0
	if m.nagq > 1 {
		sigma = 1 / math.sqrt(m.H[0])
		big := math.inf_f64(-1)
		for xk, k in m.gh_x {
			m.ubar[0] = u[0] + math.SQRT_TWO * sigma * xk
			hk := _glmm_h(m, r0, nr, m.ubar[:1], nil, nil, nil) or_return
			big = max(big, hk + xk * xk + math.ln(m.gh_w[k]))
		}
		s: _Sum
		for xk, k in m.gh_x {
			m.ubar[0] = u[0] + math.SQRT_TWO * sigma * xk
			hk, _ := _glmm_h(m, r0, nr, m.ubar[:1], nil, nil, nil)
			_sum_add(&s, math.exp(hk + xk * xk + math.ln(m.gh_w[k]) - big))
		}
		lse = big + math.ln(_sum(s))
		lg = math.ln(sigma / math.sqrt(math.PI)) + lse
	}
	if grad == nil {return lg, true}

	// gradient. With s_i = zl_i H⁻¹ zl_iᵀ, for each parameter: the mode moves
	// by du = A⁻¹ c (c = ∂²h/∂u∂φ), eta by deta = ∂eta/∂φ + zl du, and
	// d log det H = [2 P_ba for theta_(a,b)] + Σ W'_i s_i deta_i,
	// P = H⁻¹ Lambdaᵀ Σ W z zᵀ.
	copy(m.Ac, m.A)
	a_chol := la.chol_factor(m.Ac, q)
	for r in 0 ..< nr {
		zl := m.zl[r * q:][:q]
		hz := m.hz[r * q:][:q]
		copy(hz, zl)
		la.chol_solve(m.Hc, q, hz)
		s := 0.0
		for a in 0 ..< q {s += zl[a] * hz[a]}
		m.sv[r] = s
	}
	solve_a :: proc(m: ^_Glmm, a_chol: bool, c: []f64) -> bool {
		if a_chol {la.chol_solve(m.Ac, m.q, c); return true}
		tmp := slice.clone(m.A, context.temp_allocator)
		return _solve_in_place(tmp, c, m.q)
	}
	k := 0
	for b in 0 ..< q {
		for a in b ..< q {
			// theta_k = Lambda[a][b]: eta_i depends on it through z_ia u_b
			c := m.cq
			for &v in c {v = 0}
			sz, hdir, pba := 0.0, 0.0, 0.0
			for r in 0 ..< nr {
				zia := m.Z[(r0 + r) * q + a]
				sz += zia * m.d1[r]
				hdir += m.d1[r] * zia * u[b]
				for e in 0 ..< q {c[e] -= m.o[r] * zia * u[b] * m.zl[r * q + e]}
			}
			c[b] += sz
			solve_a(m, a_chol, c) or_return
			dlog := 0.0
			for r in 0 ..< nr {
				zl := m.zl[r * q:][:q]
				zia := m.Z[(r0 + r) * q + a]
				de := zia * u[b]
				for e in 0 ..< q {de += zl[e] * c[e]}
				m.deta[r] = de
				dlog += m.dwf[r] * m.sv[r] * de
				// (H⁻¹ zl_i)_b W_i z_ia
				pba += m.wf[r] * m.hz[r * q + b] * zia
			}
			dlog += 2 * pba
			if m.nagq <= 1 {
				grad[k] += hdir - 0.5 * dlog
			} else {
				grad[k] += _glmm_agq_grad(
					m,
					r0,
					nr,
					u[0],
					sigma,
					lse,
					dlog,
					c[0],
					k,
					-1,
					b == 0 && a == 0,
				)
			}
			k += 1
		}
	}
	for j in 0 ..< p {
		c := m.cq
		for &v in c {v = 0}
		hdir := 0.0
		for r in 0 ..< nr {
			x := m.X[(r0 + r) * p + j]
			hdir += m.d1[r] * x
			for e in 0 ..< q {c[e] -= m.o[r] * x * m.zl[r * q + e]}
		}
		solve_a(m, a_chol, c) or_return
		dlog := 0.0
		for r in 0 ..< nr {
			de := m.X[(r0 + r) * p + j]
			for e in 0 ..< q {de += m.zl[r * q + e] * c[e]}
			dlog += m.dwf[r] * m.sv[r] * de
		}
		if m.nagq <= 1 {
			grad[nt + j] += hdir - 0.5 * dlog
		} else {
			grad[nt + j] += _glmm_agq_grad(m, r0, nr, u[0], sigma, lse, dlog, c[0], -1, j, false)
		}
	}
	return lg, true
}

// d/dφ of the AGQ term log(σ/√π) + log Σ w_k exp(h(u_k) + x_k²), u_k = û +
// √2 σ x_k, for one parameter: theta (j < 0, is_theta) or beta_j; dlog is
// d log det H, du the mode's derivative
@(private)
_glmm_agq_grad :: proc(
	m: ^_Glmm,
	r0, nr: int,
	uhat, sigma, lse, dlog, du: f64,
	k_theta, j: int,
	is_theta: bool,
) -> f64 {
	p, q := m.p, m.q
	_ = k_theta
	dls := -0.5 * dlog // d log σ (σ = H^(-1/2), H scalar: d log H = dlog)
	dsig := sigma * dls
	acc: _Sum
	for xk, k in m.gh_x {
		uk := uhat + math.SQRT_TWO * sigma * xk
		hu, dh_u, dh_phi := 0.0, -uk, 0.0
		for r in 0 ..< nr {
			zl := m.zl[r * q]
			eta := m.off[r] + zl * uk
			l, d1, _, _, _, _ := _glmm_obs(m, r0 + r, eta)
			hu += l
			dh_u += d1 * zl
			if is_theta {
				dh_phi += d1 * m.Z[(r0 + r) * q] * uk
			} else {
				dh_phi += d1 * m.X[(r0 + r) * p + j]
			}
		}
		hu -= 0.5 * uk * uk
		pik := math.exp(hu + xk * xk + math.ln(m.gh_w[k]) - lse)
		_sum_add(&acc, pik * (dh_phi + dh_u * (du + math.SQRT_TWO * xk * dsig)))
	}
	return dls + _sum(acc)
}

// The approximate deviance at par = (theta, beta), -2 (Σ_g l_g + constants),
// and with grad != nil its gradient; +Inf where it is not defined
@(private)
_glmm_eval :: proc(m: ^_Glmm, par: []f64, grad: []f64) -> f64 {
	_glmm_lambda(m, par[:m.nt])
	beta := par[m.nt:]
	if grad != nil {for &v in grad {v = 0}}
	s: _Sum
	for g in 0 ..< m.ng {
		lg, ok := _glmm_group(m, g, beta, grad)
		if !ok {return math.inf_f64(1)}
		_sum_add(&s, lg)
	}
	if grad != nil {for &v in grad {v *= -2}}
	return -2 * (_sum(s) + m.lconst)
}

@(private)
_glmm_fg :: proc(x, grad: []f64, data: rawptr) -> f64 {
	return _glmm_eval((^_Glmm)(data), x, grad)
}

@(private)
_glmm_gradient_fn :: proc(x, grad: []f64, data: rawptr) -> (f64, bool) {
	f := _glmm_eval((^_Glmm)(data), x, grad)
	return f, !math.is_inf(f)
}

@(private)
_glmm_newton_fn :: proc(x, grad, hess: []f64, data: rawptr) -> (f64, bool) {
	m := (^_Glmm)(data)
	g := grad
	if g == nil {g = make([]f64, len(x), context.temp_allocator)}
	f := _glmm_eval(m, x, g)
	if math.is_inf(f) || math.is_nan(f) {return f, false}
	if hess != nil {
		steps := make([]f64, len(x), context.temp_allocator)
		_glmm_steps(m, x, 1e-5, steps)
		// the Newton direction needs no more than plain differences
		ok := opt.hessian_from_gradient(_glmm_gradient_fn, x, steps, hess, m, richardson = false)
		f = _glmm_eval(m, x, g) // modes back at x
		if !ok {return f, false}
	}
	return f, true
}

// Difference steps of the parameters: h max(1, |theta|) for theta, and for
// beta_j h / rms(x_j), so that every step moves the linear predictor alike
@(private)
_glmm_steps :: proc(m: ^_Glmm, par: []f64, h: f64, steps: []f64) {
	for j in 0 ..< m.nt {steps[j] = h * max(1, abs(par[j]))}
	for j in 0 ..< m.p {
		s := 0.0
		for r in 0 ..< m.n {s += m.X[r * m.p + j] * m.X[r * m.p + j]}
		rms := math.sqrt(s / f64(m.n))
		steps[m.nt + j] = h / rms if rms > 0 else h
	}
}

// At most 30 L-BFGS iterations from par, then up to max_iter Newton steps on
// the Hessian from differences of the exact gradient; par receives the
// minimiser. Returns the deviance, the iterations and whether Newton
// converged.
@(private)
_glmm_minimize :: proc(
	m: ^_Glmm,
	par: []f64,
	max_iter: int,
) -> (
	dev: f64,
	iters: int,
	converged: bool,
) {
	// L-BFGS only brings par near the minimum (its steps are cheap, but it
	// crawls on badly scaled predictors); damped Newton finishes
	lb := opt.lbfgs_minimize(
		_glmm_fg,
		par,
		m,
		max_iter = 30,
		gtol = 1e-3,
		allocator = context.temp_allocator,
	)
	if math.is_inf(lb.f) || math.is_nan(lb.f) {return math.inf_f64(1), lb.n_iter, false}
	nr := opt.newton_minimize(_glmm_newton_fn, par, m, {max_iter = max_iter})
	if !nr.ok {return lb.f, lb.n_iter, false}
	return nr.f, lb.n_iter + nr.iterations, nr.converged
}

// Gauss-Hermite nodes and weights for the weight e^(-x²) on the real line
// (1 <= n <= 150; the starting values fail near 200), by Newton's method on the orthonormal Hermite recurrence
// (Numerical Recipes' gauher); x descending
@(private)
_gauss_hermite :: proc(n: int, x, wt: []f64) {
	PIM4 :: 0.7511255444649425 // π^(-1/4)
	z: f64
	for i in 0 ..< (n + 1) / 2 {
		switch i {
		case 0:
			z = math.sqrt(f64(2 * n + 1)) - 1.85575 * math.pow(f64(2 * n + 1), -0.16667)
		case 1:
			z -= 1.14 * math.pow(f64(n), 0.426) / z
		case 2:
			z = 1.86 * z - 0.86 * x[0]
		case 3:
			z = 1.91 * z - 0.91 * x[1]
		case:
			z = 2 * z - x[i - 2]
		}
		pp: f64
		for _ in 0 ..< 100 {
			p1, p2 := PIM4, 0.0
			for j in 1 ..= n {
				p3 := p2
				p2 = p1
				p1 = z * math.sqrt(2 / f64(j)) * p2 - math.sqrt(f64(j - 1) / f64(j)) * p3
			}
			pp = math.sqrt(2 * f64(n)) * p2
			z1 := z
			z = z1 - p1 / pp
			if abs(z - z1) <= 1e-15 * max(1, abs(z)) {break}
		}
		x[i], x[n - 1 - i] = z, -z
		wt[i] = 2 / (pp * pp)
		wt[n - 1 - i] = wt[i]
	}
	if n % 2 == 1 {x[n / 2] = 0}
}
