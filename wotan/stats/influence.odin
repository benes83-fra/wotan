package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:mem"
import "core:strings"

// Regression diagnostics for GLMs (and so for linear models: Gaussian with
// the identity link): residuals of every kind, leverages, standardized and
// studentized residuals, Cook's distance, DFFITS, DFBETA(S), covariance
// ratios, flags for influential observations (R's residuals.glm,
// influence.measures, rstandard, rstudent, cooks.distance), and variance
// inflation factors (R car's vif, statsmodels' variance_inflation_factor).
//
// The measures are computed at the converged fit from the QR factorization
// of √W X, W the working weights, as R's lm.influence does. For a linear
// model they are the exact leave-one-out quantities; for other GLMs they
// are the usual one-step approximations (Pregibon 1981, Williams 1987).

// The kinds of GLM residuals (R's residuals.glm).
Glm_Residual :: enum {
	Deviance, // sign(y - mu) √(unit deviance): R's default
	Pearson, // (y - mu) √prior / √V(mu)
	Working, // (y - mu) / (dmu/deta): the residual of the last IRLS step
	Response, // y - mu
}

// Residuals of a GLM fit, on the family's scale (proportions for Binomial
// with trials). Deviance residuals are 0 when the model has no residual
// degrees of freedom (as R).
glm_residuals :: proc(
	r: ^Glm_Result,
	kind := Glm_Residual.Deviance,
	allocator := context.allocator,
) -> (
	res: []f64,
	ok: bool,
) {
	if r.data.y == nil {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	m := _glm_model_of(r)
	n := r.n
	mu, muc, dmu := _glm_mu_of(r)
	res = make([]f64, n, allocator)
	for i in 0 ..< n {
		e := _resid(&m, mu, i)
		switch kind {
		case .Deviance:
			if r.df_resid <= 0 {res[i] = 0; continue}
			d := math.sqrt(max(_glm_unit_deviance(&m, mu, muc, i), 0))
			res[i] = d if e > 0 else -d
		case .Pearson:
			res[i] = e * math.sqrt(m.prior[i] / _variance(m.family, mu[i], muc[i], m.alpha))
		case .Working:
			res[i] = e / dmu[i]
		case .Response:
			res[i] = e
		}
	}
	return res, true
}

// Rules of thumb that mark an observation as influential (R's
// influence.measures), with p the parameters and n the observations:
Influence_Flag :: enum {
	Dfbetas, // some |dfbetas| > 1
	Dffits, // |dffits| > 3 √(p / (n - p))
	Covratio, // |1 - covratio| > 3 p / (n - p)
	Cooks, // the F(p, n - p) distribution function at Cook's distance > 0.5
	Hat, // leverage > 3 p / n
}

Influence_Flags :: bit_set[Influence_Flag]

// Influence measures of every observation (R's influence.measures and the
// functions around it). n x p matrices are row-major: row i is
// observation i, column j parameter j (in the order of the fit's names).
// A measure that divides by 1 - hat = 0 is NaN.
Glm_Influence :: struct {
	n, p:               int,
	hat:                []f64, // leverages: the diagonal of the hat matrix of √W X
	residuals_pearson:  []f64,
	residuals_deviance: []f64,
	std_pearson:        []f64, // Pearson residual / (σ √(1 - hat)), σ² the dispersion (R's rstandard)
	std_deviance:       []f64, // deviance residual / (σ √(1 - hat))
	student:            []f64, // studentized residuals (R's rstudent): std_pearson for Binomial and Poisson, else Pearson / (σ_(i) √(1 - hat))
	predictive:         []f64, // Pearson residual / (1 - hat); for a linear model the leave-one-out prediction error (PRESS residual)
	sigma:              []f64, // σ_(i): σ without observation i (R's lm.influence sigma)
	cooks_distance:     []f64, // (Pearson / (1 - hat))² hat / (dispersion p)
	dffits:             []f64,
	covratio:           []f64,
	dfbeta:             []f64, // n x p: change of the coefficients when observation i is left out (one-step for non-Gaussian)
	dfbetas:            []f64, // n x p: dfbeta scaled by its standard error
	flags:              []Influence_Flags, // which rules of thumb observation i breaks
	allocator:          mem.Allocator,
}

// Influence measures of a GLM fit. ok is false when the fit kept no data
// (a zero Glm_Result) or the working weights make √W X rank deficient.
//
//     infl, _ := stats.glm_influence(&fit)
//     defer stats.glm_influence_destroy(&infl)
//     for f, i in infl.flags {if f != {} {fmt.println(i, f, infl.cooks_distance[i])}}
glm_influence :: proc(
	r: ^Glm_Result,
	allocator := context.allocator,
) -> (
	infl: Glm_Influence,
	ok: bool,
) {
	if r.data.y == nil {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	m := _glm_model_of(r)
	n, p := r.n, len(r.params)
	mu, muc, _ := _glm_mu_of(r)
	pear := make([]f64, n, ta)
	for i in 0 ..< n {
		v := _variance(m.family, mu[i], muc[i], m.alpha)
		pear[i] = _resid(&m, mu, i) * math.sqrt(m.prior[i] / v)
	}
	dev := glm_residuals(r, .Deviance, ta) or_return

	// R's weighted residuals: working residual × √(working weight), which is
	// the Pearson residual; tiny ones set to 0
	e := make([]f64, n, ta)
	copy(e, pear)
	{
		abs_e := make([]f64, n, ta)
		for v, i in e {abs_e[i] = abs(v)}
		med := _median_sorted(_sorted(abs_e))
		for &v in e {if abs(v) < 100 * math.F64_EPSILON * med {v = 0}}
	}

	a, q, hat, _ := _glm_hat(r) or_return

	// leave-one-out σ
	sse: _Sum
	for v in e {_sum_add(&sse, v * v)}
	S := _sum(sse)
	denom := f64(n - p - 1)

	infl = Glm_Influence {
		n                  = n,
		p                  = p,
		hat                = make([]f64, n, allocator),
		residuals_pearson  = make([]f64, n, allocator),
		residuals_deviance = make([]f64, n, allocator),
		std_pearson        = make([]f64, n, allocator),
		std_deviance       = make([]f64, n, allocator),
		student            = make([]f64, n, allocator),
		predictive         = make([]f64, n, allocator),
		sigma              = make([]f64, n, allocator),
		cooks_distance     = make([]f64, n, allocator),
		dffits             = make([]f64, n, allocator),
		covratio           = make([]f64, n, allocator),
		dfbeta             = make([]f64, n * p, allocator),
		dfbetas            = make([]f64, n * p, allocator),
		flags              = make([]Influence_Flags, n, allocator),
		allocator          = allocator,
	}
	copy(infl.hat, hat)
	copy(infl.residuals_pearson, pear)
	copy(infl.residuals_deviance, dev)

	// (Rᵀ R)⁻¹ for the dfbetas scale
	xxi := make([]f64, p * p, ta)
	la.qr_r_inverse_cross(a, n, p, xxi)

	fixed := r.family == .Binomial || r.family == .Poisson // R's !estDisp
	dispersion := r.scale
	sigma_model := math.sqrt(dispersion)
	s := math.sqrt(S / r.df_resid)
	nf, pf := f64(n), f64(p)
	fin :: proc(v: f64) -> f64 {return math.nan_f64() if math.is_inf(v) else v}
	n_pos := 0
	for h in hat {if h > 0 {n_pos += 1}}
	kf, nnf := pf, f64(n_pos)
	u := make([]f64, p, ta)
	for i in 0 ..< n {
		h := hat[i]
		omh := 1 - h
		sig := math.sqrt(S / denom) if h >= 1 else math.sqrt((S - e[i] * e[i] / omh) / denom)
		infl.sigma[i] = sig
		si := sigma_model if fixed else sig
		infl.std_pearson[i] = fin(pear[i] / (sigma_model * math.sqrt(omh)))
		infl.std_deviance[i] = fin(dev[i] / (sigma_model * math.sqrt(omh)))
		infl.student[i] = infl.std_pearson[i] if fixed else fin(pear[i] / (sig * math.sqrt(omh)))
		infl.predictive[i] = fin(e[i] / omh)
		infl.dffits[i] = fin(e[i] * math.sqrt(h) / (si * omh))
		if fixed {
			es := fin(e[i] / (si * math.sqrt(omh)))
			infl.covratio[i] = fin(1 / (omh * math.pow(((nf - pf - 1) + es * es) / (nf - pf), pf)))
		} else {
			infl.covratio[i] = fin(math.pow(si / s, 2 * pf) / omh)
		}
		cd := pear[i] / omh
		infl.cooks_distance[i] = fin(cd * cd * h / (dispersion * pf))
		// dfbeta: R⁻¹ Q[i, :]ᵀ × e_i / (1 - h_i)
		copy(u, q[i * p:(i + 1) * p])
		la.qr_r_solve(a, n, p, u)
		f := 0.0 if h >= 1 else e[i] / omh
		big_dfb := false
		for j in 0 ..< p {
			db := u[j] * f
			infl.dfbeta[i * p + j] = db
			dbs := fin(db / (si * math.sqrt(xxi[j * p + j])))
			infl.dfbetas[i * p + j] = dbs
			if abs(dbs) > 1 {big_dfb = true}
		}
		// rules of thumb (NaN never flags)
		fl: Influence_Flags
		if big_dfb {fl += {.Dfbetas}}
		if abs(infl.dffits[i]) > 3 * math.sqrt(kf / (nnf - kf)) {fl += {.Dffits}}
		if abs(1 - infl.covratio[i]) > 3 * kf / (nnf - kf) {fl += {.Covratio}}
		cdv := infl.cooks_distance[i]
		if !math.is_nan(cdv) &&
		   nnf > kf &&
		   fisher_f_cdf(Fisher_F{kf, nnf - kf}, cdv) > 0.5 {fl += {.Cooks}}
		if h > 3 * kf / nnf {fl += {.Hat}}
		infl.flags[i] = fl
	}
	return infl, true
}

glm_influence_destroy :: proc(infl: ^Glm_Influence) {
	a := infl.allocator
	delete(infl.hat, a)
	delete(infl.residuals_pearson, a)
	delete(infl.residuals_deviance, a)
	delete(infl.std_pearson, a)
	delete(infl.std_deviance, a)
	delete(infl.student, a)
	delete(infl.predictive, a)
	delete(infl.sigma, a)
	delete(infl.cooks_distance, a)
	delete(infl.dffits, a)
	delete(infl.covratio, a)
	delete(infl.dfbeta, a)
	delete(infl.dfbetas, a)
	delete(infl.flags, a)
	infl^ = {}
}

// ---------------------------------------------------------------------------
// variance inflation factors

// Variance inflation factors of the columns x[j]: 1 / (1 - R²_j), R²_j of
// the regression of x[j] on the other columns and a constant (the
// diagonal of the inverse correlation matrix; R car's vif of an unweighted
// linear model). Needs 2 columns and more rows than columns; ok is false
// for a constant column or columns that are linearly dependent.
vif :: proc(x: [][]f64, allocator := context.allocator) -> (v: []f64, ok: bool) {
	p := len(x)
	if p < 2 {return}
	n := len(x[0])
	if n <= p {return}
	for c in x {if len(c) != n || !_all_finite(c) {return}}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	// centred columns (relative to a data value: exact for large offsets)
	a := make([]f64, n * p, ta)
	ss := make([]f64, p, ta)
	for c, j in x {
		cn := _center(c)
		col := a[j * n:(j + 1) * n]
		acc: _Sum
		for val, i in c {
			d := _dev(cn, val)
			col[i] = d
			_sum_add(&acc, d * d)
		}
		ss[j] = _sum(acc)
		if !(ss[j] > 0) {return}
	}
	qraux := make([]f64, p, ta)
	rank, fok := la.qr_factor(a, n, p, qraux, .Fail, 1e-24)
	if !fok || rank < p {return}
	inv := make([]f64, p * p, ta)
	la.qr_r_inverse_cross(a, n, p, inv)
	v = make([]f64, p, allocator)
	for j in 0 ..< p {v[j] = inv[j * p + j] * ss[j]}
	return v, true
}

// Generalized variance inflation factors of the terms of a GLM fit (R
// car's vif): from the correlation matrix R of the coefficients without
// the intercept, GVIF = det R₁₁ det R₂₂ / det R for the coefficients of a
// term (R₁₁) against the others (R₂₂). A term is one predictor, or all
// "name[T.label]" indicator columns of a String predictor of glm_from_df.
// For one-column terms GVIF is the usual VIF. gvif_adjusted =
// GVIF^(1 / (2 df)) is comparable across terms of different df.
Vif_Result :: struct {
	terms:         []string,
	gvif:          []f64,
	df:            []int,
	gvif_adjusted: []f64,
	allocator:     mem.Allocator,
}

// Needs 2 terms besides the intercept; ok is false for a fit without
// finite standard errors.
glm_vif :: proc(r: ^Glm_Result, allocator := context.allocator) -> (v: Vif_Result, ok: bool) {
	p := len(r.params)
	first := 1 if r.intercept else 0
	k := p - first
	if k < 2 || len(r.cov) != p * p {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	// term of every coefficient
	term_names := make([dynamic]string, 0, k, ta)
	term_of := make([]int, k, ta)
	for j in 0 ..< k {
		nm := r.names[first + j]
		base := nm
		if b := strings.index(nm, "[T."); b > 0 && strings.has_suffix(nm, "]") {base = nm[:b]}
		t := -1
		for tn, ti in term_names {if tn == base {t = ti}}
		if t < 0 {
			append(&term_names, base)
			t = len(term_names) - 1
		}
		term_of[j] = t
	}
	nt := len(term_names)
	if nt < 2 {return}
	// correlation matrix of the coefficients
	R := make([]f64, k * k, ta)
	for i in 0 ..< k {
		for j in 0 ..< k {
			cii := r.cov[(first + i) * p + first + i]
			cjj := r.cov[(first + j) * p + first + j]
			R[i * k + j] = r.cov[(first + i) * p + first + j] / math.sqrt(cii * cjj)
		}
		if !(R[i * k + i] > 0) || math.is_nan(R[i * k + i]) {return}
	}
	logdet :: proc(R: []f64, k: int, idx: []int) -> (ld: f64, ok: bool) {
		m := len(idx)
		if m == 0 {return 0, true}
		sub := make([]f64, m * m, context.temp_allocator)
		for a, i in idx {for b, j in idx {sub[i * m + j] = R[a * k + b]}}
		l := _cholesky(sub, m) or_return
		for i in 0 ..< m {ld += 2 * math.ln(l[i * m + i])}
		return ld, true
	}
	all := make([]int, k, ta)
	for j in 0 ..< k {all[j] = j}
	ld_all := logdet(R, k, all) or_return
	v = Vif_Result {
		terms         = make([]string, nt, allocator),
		gvif          = make([]f64, nt, allocator),
		df            = make([]int, nt, allocator),
		gvif_adjusted = make([]f64, nt, allocator),
		allocator     = allocator,
	}
	ok = true
	for t in 0 ..< nt {
		in_t := make([dynamic]int, 0, k, ta)
		out_t := make([dynamic]int, 0, k, ta)
		for j in 0 ..< k {if term_of[j] == t {append(&in_t, j)} else {append(&out_t, j)}}
		l1, ok1 := logdet(R, k, in_t[:])
		l2, ok2 := logdet(R, k, out_t[:])
		ok = ok && ok1 && ok2
		g := math.exp(l1 + l2 - ld_all)
		v.terms[t] = strings.clone(term_names[t], allocator)
		v.gvif[t] = g
		v.df[t] = len(in_t)
		v.gvif_adjusted[t] = math.pow(g, 1 / (2 * f64(len(in_t))))
	}
	if !ok {vif_result_destroy(&v)}
	return
}

vif_result_destroy :: proc(v: ^Vif_Result) {
	for s in v.terms {delete(s, v.allocator)}
	delete(v.terms, v.allocator)
	delete(v.gvif, v.allocator)
	delete(v.df, v.allocator)
	delete(v.gvif_adjusted, v.allocator)
	v^ = {}
}

// ---------------------------------------------------------------------------
// internals

// the IRLS model of a fit, over its kept data (temp allocator)
@(private)
_glm_model_of :: proc(r: ^Glm_Result) -> _Glm_Model {
	n, p := r.n, len(r.params)
	m := _Glm_Model {
		family    = r.family,
		link      = r.link,
		alpha     = r.alpha,
		y         = r.data.y,
		yc        = r.data.y_complement,
		counts    = r.data.counts,
		prior     = r.data.prior,
		offset    = r.data.offset,
		cols      = make([][]f64, p, context.temp_allocator),
		intercept = r.intercept,
		cur       = r.params,
	}
	for j in 0 ..< p {m.cols[j] = r.data.x[j * n:(j + 1) * n]}
	return m
}

// The QR of √W X at a fit (W the working weights), Q (n x p row-major,
// from Q e_j as R's lminfl), the leverages hat_i = Σ_j Q[i, j]² (those
// within 10 eps of 1 set to 1) and the working weights; temp allocator
@(private)
_glm_hat :: proc(r: ^Glm_Result) -> (a: []f64, q: []f64, hat: []f64, wt: []f64, ok: bool) {
	if r.data.y == nil {return}
	ta := context.temp_allocator
	m := _glm_model_of(r)
	n, p := r.n, len(r.params)
	mu, muc, dmu := _glm_mu_of(r)
	wt = make([]f64, n, ta)
	for i in 0 ..< n {wt[i] = m.prior[i] * dmu[i] * dmu[i] / _variance(m.family, mu[i], muc[i], m.alpha)}
	qraux: []f64
	a, qraux, _ = _wqr_factor(m.cols, wt, nil) or_return
	q = make([]f64, n * p, ta)
	hat = make([]f64, n, ta)
	col := make([]f64, n, ta)
	for j in 0 ..< p {
		for &v in col {v = 0}
		col[j] = 1
		la.qr_qy(a, n, qraux, p, col)
		for i in 0 ..< n {
			q[i * p + j] = col[i]
			hat[i] += col[i] * col[i]
		}
	}
	TOL :: 10 * math.F64_EPSILON
	for &h in hat {if h >= 1 - TOL {h = 1}}
	return a, q, hat, wt, true
}

// mu, 1 - mu and dmu/deta at the fit (temp allocator)
@(private)
_glm_mu_of :: proc(r: ^Glm_Result) -> (mu, muc, dmu: []f64) {
	n := r.n
	ta := context.temp_allocator
	mu = make([]f64, n, ta)
	muc = make([]f64, n, ta)
	dmu = make([]f64, n, ta)
	for i in 0 ..< n {mu[i], muc[i], dmu[i] = _linkinv(r.link, r.linear_predictor[i])}
	return
}
