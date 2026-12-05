package stats

import w "../core"
import la "../linalg"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Generalized additive models as in R's gam package (Hastie): each
// predictor enters linearly or through a cubic smoothing spline s(x, df);
// the model is fitted by backfitting inside local scoring (IRLS) iterations.
// A port of gam.fit, s.wam and the package's Fortran (bakfit, splsm), with
// the smoothing splines of smooth_spline.odin.

Gam_Options :: struct {
	link:         Link,
	weights:      []f64, // prior weights >= 0 (Binomial: trials, y then proportions); nil = all 1
	offset:       []f64, // added to the additive predictor (nil = none)
	no_intercept: bool,
	max_iter:     int, // local scoring iterations (0 = 30)
	bf_max_iter:  int, // backfitting iterations per local scoring step (0 = 30)
	epsilon:      f64, // local scoring: relative change of the deviance (0 = 1e-7)
	bf_epsilon:   f64, // backfitting: relative change of the fit (0 = 1e-7)
}

Gam_Result :: struct {
	family:              Family,
	link:                Link,
	intercept:           bool,
	names:               []string, // "Intercept" first, then the predictors
	coefficients:        []f64, // linear coefficients (smooth terms included: their linear part); NaN when aliased
	smooth_df:           []f64, // per predictor: the df asked for its smooth (0 for a linear term)
	nl_df:               []f64, // per predictor: nonlinear degrees of freedom of the smooth (0 for a linear term)
	smooth:              [][]f64, // per predictor: the nonlinear part of the smooth at each observation (nil for a linear term)
	smooth_var:          [][]f64, // per predictor: pointwise variance of that nonlinear part, without the dispersion
	nl_chisq:            []f64, // per predictor: the nonlinear chi-squared statistic of R's summary (0 for linear terms)
	additive_predictors: []f64, // eta, offset included
	fitted:              []f64, // mu
	residuals:           []f64, // working residuals of the last iteration
	weights:             []f64, // working weights of the last iteration
	n:                   int,
	rank:                int, // rank of the linear part
	df_residual:         f64, // n - rank - sum(nl_df) - (observations with weight 0)
	df_null:             f64,
	deviance:            f64,
	null_deviance:       f64,
	aic:                 f64,
	dispersion:          f64, // 1 for Binomial and Poisson, else sum w r² / df_residual (R's summary)
	iterations:          int, // local scoring iterations
	converged:           bool,
	_m:                  _Gam_Model,
}

// One row of the anova for parametric effects (R's anova of the linear part,
// terms added in order); the last row of Gam_Anova.parametric is the
// residual row with f and p_value NaN.
Gam_Anova_Row :: struct {
	term:    string,
	df:      f64,
	sum_sq:  f64,
	mean_sq: f64,
	f:       f64,
	p_value: f64,
}

// One row of the anova for nonparametric effects: the nonlinear part of a
// smooth term
Gam_Npar_Row :: struct {
	term:      string,
	npar_df:   f64,
	statistic: f64, // Npar F, or Npar Chisq for Binomial and Poisson
	p_value:   f64,
}

Gam_Anova :: struct {
	parametric:    []Gam_Anova_Row,
	nonparametric: []Gam_Npar_Row,
	chisq:         bool, // nonparametric tests are chi-squared (dispersion 1) rather than F
	dispersion:    f64,
}

// R's gam(y ~ ..., family): predictor j enters as s(x_j, df[j]) when
// df[j] > 0 (a cubic smoothing spline with df[j] degrees of freedom, R's
// s(x, df) whose nonlinear part has df[j] - 1), linearly when df[j] = 0.
// As R's gam, the smoothed predictors are rounded to 6 significant digits.
//
//     res, _ := stats.gam(y, {age, number}, {"age", "number"}, {4, 0}, .Binomial)
//     defer stats.gam_destroy(&res)
gam :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	df: []f64,
	family: Family,
	options := Gam_Options{},
	allocator := context.allocator,
) -> (
	res: Gam_Result,
	ok: bool,
) {
	n := len(y)
	nx := len(x)
	if n == 0 || len(names) != nx || len(df) != nx || !_all_finite(y) {return}
	for c in x {if len(c) != n || !_all_finite(c) {return}}
	if family == .Negative_Binomial {return}
	for d in df {if !(d >= 0) || math.is_inf(d) {return}}
	o := options
	if o.weights != nil {
		if len(o.weights) != n {return}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return}}
	}
	if o.offset != nil && (len(o.offset) != n || !_all_finite(o.offset)) {return}
	if o.max_iter < 0 || o.bf_max_iter < 0 || o.epsilon < 0 || o.bf_epsilon < 0 {return}
	link := o.link if o.link != .Default else _canonical_link(family)
	intercept := !o.no_intercept
	p := nx + (1 if intercept else 0)
	if p == 0 || n <= p {return}
	maxit := o.max_iter if o.max_iter > 0 else 30
	bf_maxit := o.bf_max_iter if o.bf_max_iter > 0 else 30
	eps := o.epsilon if o.epsilon > 0 else 1e-7
	bf_eps := o.bf_epsilon if o.bf_epsilon > 0 else 1e-7

	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	prior := make([]f64, n, ta)
	for i in 0 ..< n {prior[i] = o.weights[i] if o.weights != nil else 1}
	for v in y {if !_glm_y_ok(family, v) {return}}

	// design: intercept, then the predictors (smoothed ones rounded, as R)
	b := _Bakfit {
		n     = n,
		p     = p,
		X     = make([]f64, n * p, ta),
		terms = make([dynamic]_Gam_Smooth_Term, 0, nx, ta),
		tm    = make([dynamic]int, 0, nx, ta),
	}
	off := 1 if intercept else 0
	if intercept {for i in 0 ..< n {b.X[i] = 1}}
	for c, j in x {
		col := b.X[(j + off) * n:][:n]
		if df[j] > 0 {
			for v, i in c {col[i] = _signif6(v)}
		} else {
			copy(col, c)
		}
	}
	for d, j in df {
		if d == 0 {continue}
		t := _Gam_Smooth_Term {
			col    = j + off,
			target = d,
			spar   = 1,
			s      = make([]f64, n, ta),
			var_   = make([]f64, n, ta),
			x      = b.X[(j + off) * n:][:n],
		}
		t.group, t.nef = _gam_match(t.x)
		if t.nef <= 3 {return}
		append(&b.terms, t)
		append(&b.tm, j)
	}

	// local scoring (gam.fit)
	m := _Glm_Model {
		family = family,
		link   = link,
		prior  = prior,
		y      = y,
		yc     = make([]f64, n, ta),
		offset = o.offset,
	}
	for v, i in y {m.yc[i] = 1 - v}
	eta := make([]f64, n, ta)
	mu := make([]f64, n, ta)
	muc := make([]f64, n, ta)
	dmu := make([]f64, n, ta)
	for i in 0 ..< n {
		start: f64
		switch family {
		case .Binomial:
			start = (prior[i] * y[i] + 0.5) / (prior[i] + 1)
		case .Poisson:
			start = y[i] + 0.1
		case .Gaussian, .Gamma, .Inverse_Gaussian, .Negative_Binomial:
			start = y[i]
		}
		eta[i] = _link_fn(link, start)
		mu[i], muc[i], dmu[i] = _linkinv(link, eta[i])
		if !_mu_ok(family, mu[i], muc[i]) {return}
	}
	new_dev := _glm_deviance(&m, mu, muc)
	z := make([]f64, n, ta)
	wz := make([]f64, n, ta)
	iter := 0
	converged := false
	for iter < maxit {
		iter += 1
		for i in 0 ..< n {
			v := _variance(family, mu[i], muc[i], 0)
			if math.is_nan(v) || (prior[i] > 0 && v == 0) {return}
			offi := o.offset[i] if o.offset != nil else 0
			z[i] = eta[i] - offi
			wz[i] = 0
			if prior[i] > 0 && dmu[i] != 0 {
				z[i] += (y[i] - mu[i]) / dmu[i]
				wz[i] = prior[i] * (dmu[i] * dmu[i]) / v
			}
		}
		_gam_bakfit(&b, z, wz, bf_maxit, bf_eps) or_return
		for i in 0 ..< n {
			eta[i] = b.eta[i] + (o.offset[i] if o.offset != nil else 0)
			mu[i], muc[i], dmu[i] = _linkinv(link, eta[i])
		}
		old_dev := new_dev
		new_dev = _glm_deviance(&m, mu, muc)
		if math.is_nan(new_dev) {break}
		if !(abs(old_dev - new_dev) / (old_dev + 0.1) > eps) {converged = true; break}
	}

	// results
	res.family, res.link, res.intercept = family, link, intercept
	res.n = n
	res.rank = b.rank
	res.iterations, res.converged = iter, converged
	res.deviance = new_dev
	res.names = make([]string, p, allocator)
	if intercept {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + off] = strings.clone(s, allocator)}
	res.coefficients = make([]f64, p, allocator)
	for j in 0 ..< p {res.coefficients[j] = b.beta[j] if b.used[j] else math.nan_f64()}
	res.smooth_df = slice.clone(df, allocator)
	res.nl_df = make([]f64, nx, allocator)
	res.nl_chisq = make([]f64, nx, allocator)
	res.smooth = make([][]f64, nx, allocator)
	res.smooth_var = make([][]f64, nx, allocator)
	nl_sum := 0.0
	for &t, k in b.terms {
		j := b.tm[k]
		res.nl_df[j] = t.dof - 1
		nl_sum += t.dof - 1
		res.smooth[j] = slice.clone(t.s, allocator)
		res.smooth_var[j] = slice.clone(t.var_, allocator)
	}
	res.additive_predictors = slice.clone(eta, allocator)
	res.fitted = slice.clone(mu, allocator)
	res.residuals = make([]f64, n, allocator)
	for i in 0 ..< n {res.residuals[i] = z[i] - b.eta[i]}
	res.weights = slice.clone(wz, allocator)
	nzero, nzero_prior := 0, 0
	for i in 0 ..< n {
		if wz[i] == 0 {nzero += 1}
		if prior[i] == 0 {nzero_prior += 1}
	}
	res.df_residual = f64(n) - f64(b.rank) - nl_sum - f64(nzero)
	n_ok := n - nzero_prior
	res.df_null = f64(n_ok - (1 if intercept else 0))

	// null deviance: the weighted mean (or the offset alone without an intercept)
	{
		sw, swy := 0.0, 0.0
		for i in 0 ..< n {sw += prior[i]; swy += prior[i] * y[i]}
		for i in 0 ..< n {
			if intercept {
				mu[i], muc[i] = swy / sw, 1 - swy / sw
			} else {
				mu[i], muc[i], _ = _linkinv(link, o.offset[i] if o.offset != nil else 0)
			}
		}
		res.null_deviance = _glm_deviance(&m, mu, muc)
		for i in 0 ..< n {mu[i], muc[i], _ = _linkinv(link, eta[i])}
	}
	res.aic = _gam_aic(family, y, mu, muc, prior, res.deviance) + 2 * (f64(n_ok) - res.df_residual)

	// nonlinear chi-squared: |resid of sqrt(w) s on the linear part|² + 2 sum w s r
	{
		sw := make([]f64, n, ta)
		for i in 0 ..< n {sw[i] = math.sqrt(wz[i])}
		v := make([]f64, n, ta)
		for &t, k in b.terms {
			for i in 0 ..< n {v[i] = t.s[i] * sw[i]}
			la.qr_qty(b.qr, n, b.qraux, b.rank, v, b.cols)
			for i in 0 ..< b.rank {v[i] = 0}
			la.qr_qy(b.qr, n, b.qraux, b.rank, v, b.cols)
			c := 0.0
			for i in 0 ..< n {c += v[i] * v[i] + 2 * (t.s[i] * sw[i]) * (res.residuals[i] * sw[i])}
			res.nl_chisq[b.tm[k]] = c
		}
	}
	res.dispersion = 1
	if family != .Binomial && family != .Poisson {
		s := 0.0
		for i in 0 ..< n {r := math.sqrt(wz[i]) * res.residuals[i]; s += r * r}
		res.dispersion = s / res.df_residual
	}

	// what predictions and the parametric anova need
	mm := &res._m
	mm.effects = make([]f64, b.rank, allocator)
	copy(mm.effects, b.effects[:b.rank])
	mm.effect_term = make([]int, b.rank, allocator)
	for k in 0 ..< b.rank {mm.effect_term[k] = b.cols[k]}
	mm.col_mean = make([]f64, p, allocator)
	for j in 0 ..< p {
		s := 0.0
		if !intercept {break} 	// R centres the terms only with an intercept
		if j == 0 {s = f64(n)} else {for v in x[j - off] {s += v}}
		mm.col_mean[j] = s / f64(n)
	}
	mm.terms = make([]_Gam_Pred_Term, nx, allocator)
	zz := make([]f64, n, ta)
	for &t, k in b.terms {
		j := b.tm[k]
		for i in 0 ..< n {zz[i] = res.residuals[i] + t.s[i]}
		pt := &mm.terms[j]
		pt.present = true
		_gam_splsm_full(t.x, t.group, t.nef, zz, wz, t.target, pt, allocator) or_return
	}
	return res, true
}

// gam on DataFrame columns: df[j] belongs to predictors[j]. A String
// predictor enters linearly as indicator columns (as glm_from_df) and
// cannot be smoothed. Rows with a null in any column used are left out.
gam_from_df :: proc(
	data: ^w.DataFrame,
	response: string,
	predictors: []string,
	df: []f64,
	family: Family,
	options := Gam_Options{},
	weights := "",
	offset := "",
	allocator := context.allocator,
) -> (
	res: Gam_Result,
	ok: bool,
) {
	if len(df) != len(predictors) {return}
	y, cols, names, wv, ov := _regression_frame(
		data,
		response,
		predictors,
		weights,
		offset,
	) or_return
	cdf := make([]f64, len(cols), context.temp_allocator)
	for nm, c in names {
		for pname, j in predictors {
			if nm == pname {cdf[c] = df[j]; break}
			if strings.has_prefix(nm, pname) && len(nm) > len(pname) && nm[len(pname)] == '[' {
				if df[j] > 0 {return}
				break
			}
		}
	}
	o := options
	if weights != "" {o.weights = wv}
	if offset != "" {o.offset = ov}
	return gam(y, cols, names, cdf, family, o, allocator)
}

gam_destroy :: proc(r: ^Gam_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.coefficients, allocator)
	delete(r.smooth_df, allocator)
	delete(r.nl_df, allocator)
	delete(r.nl_chisq, allocator)
	for s in r.smooth {delete(s, allocator)}
	delete(r.smooth, allocator)
	for s in r.smooth_var {delete(s, allocator)}
	delete(r.smooth_var, allocator)
	delete(r.additive_predictors, allocator)
	delete(r.fitted, allocator)
	delete(r.residuals, allocator)
	delete(r.weights, allocator)
	m := &r._m
	delete(m.effects, allocator)
	delete(m.effect_term, allocator)
	delete(m.col_mean, allocator)
	for &t in m.terms {
		delete(t.knots, allocator)
		delete(t.coef, allocator)
	}
	delete(m.terms, allocator)
	r^ = {}
}

// Predictions at new points (columns in the order of the fit): the additive
// predictor, or the mean with response. As R's predict.Gam with newdata,
// each smooth is the smoothing spline refitted to its partial residuals,
// linear beyond the range of the data; offsets are not added.
gam_predict :: proc(
	r: ^Gam_Result,
	x: [][]f64,
	response := false,
	allocator := context.allocator,
) -> (
	out: []f64,
	ok: bool,
) {
	if len(x) != len(r.names) - (1 if r.intercept else 0) {return}
	m := len(x[0]) if len(x) > 0 else 0
	for c in x {if len(c) != m {return}}
	out = make([]f64, m, allocator)
	for i in 0 ..< m {
		s := 0.0
		if r.intercept {s = _gam_coef(r, 0)}
		off := 1 if r.intercept else 0
		for j in 0 ..< len(x) {
			s += x[j][i] * _gam_coef(r, j + off)
			if r._m.terms[j].present {s += _gam_eval_term(&r._m.terms[j], x[j][i])}
		}
		out[i] = s
		if response {out[i], _, _ = _linkinv(r.link, s)}
	}
	return out, true
}

// R's predict(type = "terms") at new points: per predictor, its linear
// part centred at the mean of the predictor in the data plus its smooth
gam_predict_terms :: proc(
	r: ^Gam_Result,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	out: [][]f64,
	ok: bool,
) {
	off := 1 if r.intercept else 0
	if len(x) != len(r.names) - off {return}
	m := len(x[0]) if len(x) > 0 else 0
	for c in x {if len(c) != m {return}}
	out = make([][]f64, len(x), allocator)
	for j in 0 ..< len(x) {
		out[j] = make([]f64, m, allocator)
		b := _gam_coef(r, j + off)
		for i in 0 ..< m {
			v := (x[j][i] - r._m.col_mean[j + off]) * b
			if r._m.terms[j].present {v += _gam_eval_term(&r._m.terms[j], x[j][i])}
			out[j][i] = v
		}
	}
	return out, true
}

// R's summary.Gam tables: the anova for parametric effects (sequential sums
// of squares of the linear part from the working fit) and the anova for
// nonparametric effects (Npar F with the estimated dispersion, or Npar
// Chisq for Binomial and Poisson).
gam_anova :: proc(r: ^Gam_Result, allocator := context.allocator) -> Gam_Anova {
	a: Gam_Anova
	off := 1 if r.intercept else 0
	np := len(r.names)
	ssr := 0.0
	for v, i in r.residuals {ssr += r.weights[i] * (v * v)}
	dfr := r.df_residual
	rows := make([dynamic]Gam_Anova_Row, 0, np + 1, allocator)
	for j in off ..< np {
		ss, d := 0.0, 0
		for k in 0 ..< len(r._m.effects) {
			if r._m.effect_term[k] == j {ss += r._m.effects[k] * r._m.effects[k]; d += 1}
		}
		if d == 0 {continue}
		ms := ss / f64(d)
		f := ms / (ssr / dfr)
		append(
			&rows,
			Gam_Anova_Row{r.names[j], f64(d), ss, ms, f, fisher_f_sf(Fisher_F{f64(d), dfr}, f)},
		)
	}
	append(&rows, Gam_Anova_Row{"Residuals", dfr, ssr, ssr / dfr, math.nan_f64(), math.nan_f64()})
	a.parametric = rows[:]
	a.chisq = r.family == .Binomial || r.family == .Poisson
	a.dispersion = r.dispersion
	npr := make([dynamic]Gam_Npar_Row, 0, np, allocator)
	for j in 0 ..< len(r.smooth_df) {
		if r.smooth_df[j] == 0 {continue}
		nl := r.nl_df[j]
		c := r.nl_chisq[j] / r.dispersion
		row := Gam_Npar_Row {
			term    = r.names[j + off],
			npar_df = nl,
		}
		if a.chisq {
			row.statistic = c
			row.p_value = chi_squared_sf(Chi_Squared{nl}, c)
		} else {
			row.statistic = c / nl
			row.p_value = fisher_f_sf(Fisher_F{nl, dfr}, c / nl) if dfr > 0 else math.nan_f64()
		}
		append(&npr, row)
	}
	a.nonparametric = npr[:]
	return a
}

gam_anova_destroy :: proc(a: ^Gam_Anova, allocator := context.allocator) {
	delete(a.parametric, allocator)
	delete(a.nonparametric, allocator)
	a^ = {}
}

// A text summary in the spirit of R's summary.Gam
gam_summary :: proc(r: ^Gam_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	fam := [Family]string {
		.Gaussian          = "gaussian",
		.Binomial          = "binomial",
		.Poisson           = "poisson",
		.Gamma             = "Gamma",
		.Inverse_Gaussian  = "inverse.gaussian",
		.Negative_Binomial = "",
	}
	fmt.sbprintf(&b, "Generalized additive model: %s family\n", fam[r.family])
	fmt.sbprintf(
		&b,
		"(Dispersion Parameter for %s family taken to be %.6g)\n",
		fam[r.family],
		r.dispersion,
	)
	fmt.sbprintf(
		&b,
		"    Null Deviance: %.6g on %.6g degrees of freedom\n",
		r.null_deviance,
		r.df_null,
	)
	fmt.sbprintf(
		&b,
		"Residual Deviance: %.6g on %.6g degrees of freedom\n",
		r.deviance,
		r.df_residual,
	)
	fmt.sbprintf(&b, "AIC: %.6g\n", r.aic)
	fmt.sbprintf(&b, "Number of Local Scoring Iterations: %d\n", r.iterations)
	a := gam_anova(r, context.temp_allocator)
	fmt.sbprintf(
		&b,
		"\nAnova for Parametric Effects\n%-16s %8s %12s %12s %10s %12s\n",
		"",
		"Df",
		"Sum Sq",
		"Mean Sq",
		"F value",
		"Pr(>F)",
	)
	for row in a.parametric {
		fmt.sbprintf(&b, "%-16s %8.6g %12.6g %12.6g", row.term, row.df, row.sum_sq, row.mean_sq)
		if !math.is_nan(row.f) {fmt.sbprintf(&b, " %10.4f %12.4g", row.f, row.p_value)}
		fmt.sbprintf(&b, "\n")
	}
	if len(a.nonparametric) > 0 {
		fmt.sbprintf(
			&b,
			"\nAnova for Nonparametric Effects\n%-16s %8s %10s %12s\n",
			"",
			"Npar Df",
			"Npar Chisq" if a.chisq else "Npar F",
			"P(Chi)" if a.chisq else "Pr(F)",
		)
		for row in a.nonparametric {
			fmt.sbprintf(
				&b,
				"%-16s %8.6g %10.4f %12.4g\n",
				row.term,
				row.npar_df,
				row.statistic,
				row.p_value,
			)
		}
	}
	return strings.to_string(b)
}

// ---------------------------------------------------------------------------
// internals
// ---------------------------------------------------------------------------

@(private)
_Gam_Pred_Term :: struct {
	present:         bool,
	knots, coef:     []f64,
	smallest, scale: f64,
}

@(private)
_Gam_Model :: struct {
	effects:     []f64, // Qᵀ sqrt(w) z of the linear part, first rank entries
	effect_term: []int, // column of each effect
	col_mean:    []f64, // mean of each design column (centring of predict terms)
	terms:       []_Gam_Pred_Term, // per predictor
}

@(private)
_gam_coef :: #force_inline proc(r: ^Gam_Result, j: int) -> f64 {
	b := r.coefficients[j]
	return 0 if math.is_nan(b) else b
}

@(private)
_Gam_Smooth_Term :: struct {
	col:       int, // design column
	x:         []f64, // the rounded predictor
	group:     []int, // index of each observation among the distinct values
	nef:       int,
	target:    f64, // df asked for
	spar, dof: f64,
	s, var_:   []f64,
}

@(private)
_Bakfit :: struct {
	n, p:      int,
	X:         []f64, // column-major n x p design
	terms:     [dynamic]_Gam_Smooth_Term,
	tm:        [dynamic]int, // predictor of each term
	// outputs of the last call
	qr, qraux: []f64,
	cols:      []int,
	used:      []bool,
	rank:      int,
	beta:      []f64,
	eta:       []f64,
	effects:   []f64,
}

// R's signif(x, 6) (fprec)
@(private)
_signif6 :: proc(v: f64) -> f64 {
	if v == 0 || !_finite(v) {return v}
	sgn := 1.0
	a := v
	if a < 0 {sgn = -1; a = -a}
	l10 := math.log10(a)
	e10 := int(5 - math.floor(l10))
	if abs(l10) >= 306 {return v}
	if e10 > 0 {
		p := _pow_di(10, e10)
		return sgn * (_round_even(a * p) / p)
	}
	p := _pow_di(10, -e10)
	return sgn * (_round_even(a / p) * p)
}

// gam.match: index of each value among the sorted distinct values
@(private)
_gam_match :: proc(x: []f64) -> (group: []int, nef: int) {
	n := len(x)
	ta := context.temp_allocator
	order := make([]int, n, ta)
	for i in 0 ..< n {order[i] = i}
	_lowess_order(x, order)
	group = make([]int, n, ta)
	for oi, k in order {
		if k == 0 || x[oi] != x[order[k - 1]] {nef += 1}
		group[oi] = nef - 1
	}
	return
}

// one call of R's bakfit (backf1): the weighted least squares of the linear
// part and backfitting of the smooths on the working response z
@(private)
_gam_bakfit :: proc(b: ^_Bakfit, z, wt: []f64, maxit_in: int, tol: f64) -> bool {
	n, p := b.n, b.p
	ta := context.temp_allocator
	q := len(b.terms)
	maxit := maxit_in if q > 0 else 1
	sqwt := make([]f64, n, ta)
	sqwti := make([]f64, n, ta)
	anyzwt := false
	for i in 0 ..< n {
		if wt[i] > 0 {
			sqwt[i] = math.sqrt(wt[i])
			sqwti[i] = 1 / sqwt[i]
		} else {
			anyzwt = true
		}
	}
	b.qr = make([]f64, n * p, ta)
	for j in 0 ..< p {for i in 0 ..< n {b.qr[j * n + i] = b.X[j * n + i] * sqwt[i]}}
	b.qraux = make([]f64, p, ta)
	b.cols = make([]int, p, ta)
	rank, _ := la.qr_factor(b.qr, n, p, b.qraux, .Skip, 1e-14, b.cols)
	b.rank = rank
	b.used = make([]bool, p, ta)
	for k in 0 ..< rank {b.used[b.cols[k]] = true}

	eta := make([]f64, n, ta)
	for &t in b.terms {for i in 0 ..< n {eta[i] += t.s[i]}}
	etal := make([]f64, n, ta)
	zz := make([]f64, n, ta)
	old := make([]f64, n, ta)
	bvec := make([]f64, p, ta)
	b.effects = make([]f64, n, ta)
	for &t in b.terms {t.dof = t.target}
	nit := 0
	ratio := 1.0
	for ratio > tol && nit < maxit {
		deltaf := 0.0
		nit += 1
		for i in 0 ..< n {b.effects[i] = (z[i] - eta[i]) * sqwt[i]}
		la.qr_qty(b.qr, n, b.qraux, rank, b.effects, b.cols)
		copy(bvec[:rank], b.effects[:rank])
		la.qr_r_solve(b.qr, n, rank, bvec, b.cols)
		copy(etal, b.effects)
		for i in rank ..< n {etal[i] = 0}
		la.qr_qy(b.qr, n, b.qraux, rank, etal, b.cols)
		for i in 0 ..< n {etal[i] *= sqwti[i]}
		for &t in b.terms {
			copy(old, t.s)
			for i in 0 ..< n {zz[i] = z[i] - etal[i] - eta[i] + old[i]}
			if nit > 1 {t.dof = 0}
			s0 := _gam_splsm(&t, zz, wt) or_return
			for i in 0 ..< n {
				eta[i] += t.s[i] - old[i]
				etal[i] += s0
			}
			deltaf += _dwrss(old, t.s, wt)
		}
		normf := 0.0
		for i in 0 ..< n {normf += wt[i] * eta[i] * eta[i]}
		ratio = math.sqrt(deltaf / normf) if normf > 0 else 0
	}
	b.beta = make([]f64, p, ta)
	for k in 0 ..< rank {b.beta[b.cols[k]] = bvec[k]}
	if anyzwt {
		for i in 0 ..< n {
			if wt[i] > 0 {continue}
			s := 0.0
			for j in 0 ..< p {s += b.beta[j] * b.X[j * n + i]}
			etal[i] = s
		}
	}
	b.eta = make([]f64, n, ta)
	for i in 0 ..< n {b.eta[i] = eta[i] + etal[i]}
	return true
}

// sum w (a - b)² / sum w
@(private)
_dwrss :: proc(a, b, wt: []f64) -> f64 {
	s, sw := 0.0, 0.0
	for i in 0 ..< len(a) {
		d := a[i] - b[i]
		s += wt[i] * d * d
		sw += wt[i]
	}
	return s / sw if sw > 0 else 0
}

// sum y w / sum w
@(private)
_wmean :: proc(y, wt: []f64) -> f64 {
	s, sw := 0.0, 0.0
	for i in 0 ..< len(y) {s += y[i] * wt[i]; sw += wt[i]}
	return s / sw if sw > 0 else 0
}

// gam's sknotl: the knot sequence for nef distinct scaled values
@(private)
_gam_knots :: proc(xin: []f64, allocator := context.temp_allocator) -> []f64 {
	n := len(xin)
	ndk := n
	if n >= 50 {
		a1, a2, a3, a4 :=
			math.ln(50.0) /
			math.ln(2.0),
			math.ln(100.0) /
			math.ln(2.0),
			math.ln(140.0) /
			math.ln(2.0),
			math.ln(200.0) /
			math.ln(2.0)
		fn := f64(f32(n))
		if n < 200 {
			ndk = int(math.pow(2.0, a1 + (a2 - a1) * (fn - 50) / 150))
		} else if n < 800 {
			ndk = int(math.pow(2.0, a2 + (a3 - a2) * (fn - 200) / 600))
		} else if n < 3200 {
			ndk = int(math.pow(2.0, a3 + (a4 - a3) * (fn - 800) / 2400))
		} else {
			// single precision in the Fortran
			ndk = int(f32(200) + math.pow(f32(n - 3200), f32(0.2)))
		}
	}
	knots := make([]f64, ndk + 6, allocator)
	for j in 0 ..< 3 {knots[j] = xin[0]; knots[ndk + 3 + j] = xin[n - 1]}
	for j in 1 ..= ndk {knots[j + 2] = xin[(j - 1) * (n - 1) / (ndk - 1)]}
	return knots
}

// sufficient statistics of a smoothing spline on grouped x: scaled distinct
// x, weighted mean y and summed weights per group
@(private)
_gam_suff :: proc(
	x: []f64,
	group: []int,
	nef: int,
	y, wt: []f64,
) -> (
	xin, yin, win: []f64,
	xmin, xrange: f64,
) {
	ta := context.temp_allocator
	xin = make([]f64, nef, ta)
	yin = make([]f64, nef, ta)
	win = make([]f64, nef, ta)
	for i in 0 ..< len(x) {
		g := group[i]
		win[g] += wt[i]
		xin[g] = x[i]
		yin[g] += y[i] * wt[i]
	}
	for g in 0 ..< nef {yin[g] = yin[g] / win[g] if win[g] > 0 else 0}
	xmin = xin[0]
	xrange = xin[nef - 1] - xin[0]
	for g in 0 ..< nef {xin[g] = (xin[g] - xmin) / xrange}
	return
}

// the smoothing spline of splsm2: df matching (dof > 0, target dof + 1
// for the trace) or the fixed spar (dof <= 0), on the grouped data
@(private)
_gam_sbart :: proc(xin, yin, win: []f64, spar, dof: ^f64) -> (sb: _Sbart, ok: bool) {
	nef := len(xin)
	ta := context.temp_allocator
	knots := _gam_knots(xin)
	nk := len(knots) - 4
	dofoff := 0.0
	search := false
	if dof^ > 0 {
		if dof^ < 1 {dof^ = 1}
		search = true
		dofoff = dof^ + 1
	}
	sb = _Sbart {
		penalt = 1,
		dofoff = dofoff,
		icrit  = 3,
		n      = nef,
		nk     = nk,
		x      = xin,
		y      = yin,
		knots  = knots,
		ws     = make([]f64, nef, ta),
		coef   = make([]f64, nk, ta),
		sz     = make([]f64, nef, ta),
		lev    = make([]f64, nef, ta),
	}
	for g in 0 ..< nef {sb.ws[g] = math.sqrt(win[g]) if win[g] > 0 else win[g]}
	_sbart_setup(&sb, false)
	if search {
		spar^, _ = _sbart_search(&sb, -1.5, 2.0, 1e-4, 2e-8, 200)
	} else {
		_sbart_eval(&sb, spar^)
	}
	return sb, sb.ier == 0
}

// splsm: the nonlinear part of the smooth of y on the term's x (constant and
// linear parts removed), its pointwise variance and dof = trace - 1 of the
// nonlinear part + 1; returns the weighted mean of y
@(private)
_gam_splsm :: proc(t: ^_Gam_Smooth_Term, y, wt: []f64) -> (s0: f64, ok: bool) {
	nef := t.nef
	ta := context.temp_allocator
	xin, yin, win, _, _ := _gam_suff(t.x, t.group, nef, y, wt)
	sumwin := 0.0
	for v in win {sumwin += v}
	s0 = _wmean(y, wt)
	sb := _gam_sbart(xin, yin, win, &t.spar, &t.dof) or_return
	w2 := make([]f64, nef, ta)
	for g in 0 ..< nef {w2[g] = sb.ws[g] * sb.ws[g]}
	sout := sb.sz
	sbar := _wmean(sout, w2)
	xbar := _wmean(xin, w2)
	lev := make([]f64, nef, ta)
	for g in 0 ..< nef {lev[g] = (xin[g] - xbar) * sout[g]}
	xsbar := _wmean(lev, w2)
	for g in 0 ..< nef {lev[g] = (xin[g] - xbar) * (xin[g] - xbar)}
	dsum := _wmean(lev, w2)
	for g in 0 ..< nef {
		lev[g] = sb.lev[g] / w2[g] - 1 / sumwin - lev[g] / (sumwin * dsum) if w2[g] > 0 else 0
	}
	dof := 0.0
	for g in 0 ..< nef {dof += lev[g] * w2[g]}
	t.dof = dof + 1
	for g in 0 ..< nef {sout[g] = sout[g] - sbar - (xin[g] - xbar) * xsbar / dsum}
	for i in 0 ..< len(t.x) {
		t.s[i] = sout[t.group[i]]
		t.var_[i] = lev[t.group[i]]
	}
	return s0, true
}

// gam.s with xeval: the full smoothing spline of y (target df) on the
// predictor, kept for evaluation at new points
@(private)
_gam_splsm_full :: proc(
	x: []f64,
	group: []int,
	nef: int,
	y, wt: []f64,
	target: f64,
	pt: ^_Gam_Pred_Term,
	allocator := context.allocator,
) -> bool {
	xin, yin, win, xmin, xrange := _gam_suff(x, group, nef, y, wt)
	spar, dof := 1.0, target
	sb := _gam_sbart(xin, yin, win, &spar, &dof) or_return
	pt.knots = slice.clone(sb.knots, allocator)
	pt.coef = slice.clone(sb.coef, allocator)
	pt.smallest, pt.scale = xmin, xrange
	return true
}

// gam.sp: the spline at x, linear beyond the data
@(private)
_gam_eval_term :: proc(t: ^_Gam_Pred_Term, x: f64) -> f64 {
	xs := (x - t.smallest) / t.scale
	if math.is_nan(xs) {return xs}
	if xs < 0 {
		return _ss_bvalue(t.knots, t.coef, 0, 0) + _ss_bvalue(t.knots, t.coef, 0, 1) * xs
	}
	if xs > 1 {
		return _ss_bvalue(t.knots, t.coef, 1, 0) + _ss_bvalue(t.knots, t.coef, 1, 1) * (xs - 1)
	}
	return _ss_bvalue(t.knots, t.coef, xs, 0)
}

// the family's AIC without the 2 x (degrees of freedom) term (R's family$aic)
@(private)
_gam_aic :: proc(f: Family, y, mu, muc, wt: []f64, dev: f64) -> f64 {
	n := len(y)
	s := 0.0
	switch f {
	case .Gaussian:
		for v in wt {s += math.ln(v)}
		return f64(n) * (math.ln(dev / f64(n) * 2 * math.PI) + 1) + 2 - s
	case .Binomial:
		for i in 0 ..< n {
			m := wt[i]
			if m > 0 {s += _log_dbinom(math.round(m * y[i]), math.round(m), mu[i], muc[i])}
		}
		return -2 * s
	case .Poisson:
		for i in 0 ..< n {s += poisson_logpmf(Poisson{mu[i]}, y[i]) * wt[i]}
		return -2 * s
	case .Gamma:
		sw := 0.0
		for v in wt {sw += v}
		disp := dev / sw
		for i in 0 ..< n {s += gamma_logpdf(Gamma{1 / disp, mu[i] * disp}, y[i]) * wt[i]}
		return -2 * s + 2
	case .Inverse_Gaussian:
		sw, sl := 0.0, 0.0
		for i in 0 ..< n {sw += wt[i]; sl += math.ln(y[i]) * wt[i]}
		disp := dev / sw
		return sw * (math.ln(disp * 2 * math.PI) + 1) + 3 * sl + 2
	case .Negative_Binomial:
	}
	return math.nan_f64()
}
