package stats

import w "../core"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Linear mixed models with one grouping factor (R's lme4::lmer with a
// single (1 + slopes | group) term, statsmodels' MixedLM):
//
//     y = X beta + Z b + e,   b_g ~ N(0, Psi) per group g,   e ~ N(0, sigma² I)
//
// The fixed effects beta and sigma² are profiled out; the relative covariance
// Psi / sigma² = Lambda Lambdaᵀ, with Lambda lower triangular (lme4's theta),
// is found by maximising the REML or ML likelihood with
// optimize.lbfgs_minimize and polished by Newton steps.

Mixed_Method :: enum {
	REML, // restricted maximum likelihood (the default, as lmer and MixedLM)
	ML, // maximum likelihood; needed to compare fixed effects by likelihood ratio
}

// Options of mixed_lm and mixed_from_df. The zero value is the usual model:
// REML, a fixed intercept, a random intercept, 95% intervals.
Mixed_Options :: struct {
	method:              Mixed_Method,
	no_intercept:        bool, // leave out the fixed constant column
	no_random_intercept: bool, // random slopes only
	confidence:          f64, // level of the intervals (0 = 0.95)
	max_iter:            int, // L-BFGS iterations (0 = 500)
}

Mixed_Result :: struct {
	method:           Mixed_Method,
	intercept:        bool,
	random_intercept: bool,
	names:            []string, // fixed effects: "Intercept" first, then the predictors
	params:           []f64, // beta
	std_errors:       []f64, // sqrt of the diagonal of cov
	statistics:       []f64, // z = params / std_errors
	p_values:         []f64, // two-sided, normal
	ci_low:           []f64,
	ci_high:          []f64,
	cov:              []f64, // sigma² (Xᵀ V⁻¹ X)⁻¹ at the estimated variances, p x p row-major (lme4's vcov)
	random_names:     []string, // the random effects: "Intercept" (unless left out), then the slope columns
	cov_random:       []f64, // Psi, the covariance of the random effects, q x q row-major
	scale:            f64, // sigma², the residual variance
	theta:            []f64, // Lambda's lower triangle by columns (lme4's theta), Psi = scale Lambda Lambdaᵀ
	group_ids:        []int, // the groups in sorted order (codes 0, 1, ... for mixed_from_df)
	group_names:      []string, // the groups as text (the labels of the group column for mixed_from_df)
	random_effects:   []f64, // the predicted random effects (BLUPs), one row of q values per group, in group_ids order
	fitted:           []f64, // X beta + Z b of every observation, in input order
	n:                int,
	n_groups:         int,
	log_likelihood:   f64, // the REML or ML log-likelihood at the estimate
	aic:              f64, // -2 llf + 2 k, k = p + q(q+1)/2 + 1 (as lme4, also for REML)
	bic:              f64, // -2 llf + k ln n
	iterations:       int,
	converged:        bool,
}

// Fits a linear mixed model of y on the fixed predictors x[j] (named
// names[j]) with observations grouped by groups[i] (any integers). Each group
// has a random intercept and random slopes on the columns z[k] (named
// z_names[k]); Psi is unstructured. Returns ok = false for invalid input:
// lengths that differ, non-finite values, fewer than two groups, collinear
// fixed predictors, no residual degrees of freedom, no random effect. A fit
// that does not converge returns ok = true with converged = false.
//
//     res, _ := stats.mixed_lm(weight, {time}, {"Time"}, pig, {time}, {"Time"})
//     defer stats.mixed_destroy(&res)
//     fmt.println(stats.mixed_summary(&res, context.temp_allocator))
mixed_lm :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	groups: []int,
	z: [][]f64 = nil,
	z_names: []string = nil,
	options := Mixed_Options{},
	allocator := context.allocator,
) -> (
	res: Mixed_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || len(z_names) != len(z) || len(groups) != n || !_all_finite(y) {
		return {}, false
	}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	for c in z {if len(c) != n || !_all_finite(c) {return {}, false}}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	intercept := !options.no_intercept
	rint := !options.no_random_intercept
	p := len(x) + (1 if intercept else 0)
	q := len(z) + (1 if rint else 0)
	if p == 0 || q == 0 || n <= p {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	// rows sorted by group
	order := make([]int, n, ta)
	_Key :: struct {
		g, i: int,
	}
	keys := make([]_Key, n, ta)
	for i in 0 ..< n {keys[i] = {groups[i], i}}
	slice.sort_by(keys, proc(a, b: _Key) -> bool {return a.g < b.g || (a.g == b.g && a.i < b.i)})
	ids := make([dynamic]int, 0, ta)
	start := make([dynamic]int, 0, ta)
	for k, r in keys {
		order[r] = k.i
		if r == 0 || k.g != keys[r - 1].g {append(&ids, k.g); append(&start, r)}
	}
	append(&start, n)
	ng := len(ids)
	if ng < 2 {return {}, false}

	m := _Mixed_Model {
		n     = n,
		p     = p,
		q     = q,
		ng    = ng,
		reml  = options.method == .REML,
		start = start[:],
		X     = make([]f64, n * p, ta),
		Z     = make([]f64, n * q, ta),
		y     = make([]f64, n, ta),
	}
	for i, r in order {
		m.y[r] = y[i]
		row := m.X[r * p:][:p]
		k := 0
		if intercept {row[0] = 1; k = 1}
		for c, j in x {row[j + k] = c[i]}
		zr := m.Z[r * q:][:q]
		k = 0
		if rint {zr[0] = 1; k = 1}
		for c, j in z {zr[j + k] = c[i]}
	}
	_mixed_prepare(&m)
	// the fixed effects alone must have full rank
	{
		a := slice.clone(m.xtx, ta)
		if !_mx_chol(a, p) {return {}, false}
	}

	nt := q * (q + 1) / 2
	theta := make([]f64, nt, ta)
	{
		k := 0
		for j in 0 ..< q {for i in j ..< q {theta[k] = 1 if i == j else 0; k += 1}}
	}
	max_iter := options.max_iter if options.max_iter > 0 else 500
	lb := opt.lbfgs_minimize(
		_mixed_fg,
		theta,
		&m,
		max_iter = max_iter,
		gtol = 1e-9,
		allocator = ta,
	)
	if math.is_inf(lb.f) || math.is_nan(lb.f) {return {}, false}
	g_norm, f := _mixed_newton(&m, theta)
	res.iterations = lb.n_iter
	// The deviance is even in each column of Lambda, so a zero diagonal
	// element is a stationary point that may be a maximum along it: restart
	// from that element at 0.3 and keep the lower deviance.
	{
		trial := make([]f64, nt, ta)
		for j in 0 ..< q {
			kd := j * q - j * (j - 1) / 2 // index of Lambda[j][j] in theta
			if abs(theta[kd]) > 1e-3 {continue}
			copy(trial, theta)
			trial[kd] = 0.3
			lb2 := opt.lbfgs_minimize(
				_mixed_fg,
				trial,
				&m,
				max_iter = max_iter,
				gtol = 1e-9,
				allocator = ta,
			)
			if math.is_inf(lb2.f) || math.is_nan(lb2.f) {continue}
			g2, f2 := _mixed_newton(&m, trial)
			if f2 < f - 1e-12 * abs(f) {
				copy(theta, trial)
				g_norm, f = g2, f2
				res.iterations += lb2.n_iter
			}
		}
	}
	res.converged = g_norm <= 1e-6 * max(1, f64(n) / 100)

	// estimates at theta, with the diagonal of Lambda made positive
	_mixed_lambda(&m, theta)
	for j in 0 ..< q {
		if m.lam[j * q + j] < 0 {for i in j ..< q {m.lam[i * q + j] = -m.lam[i * q + j]}}
	}
	{
		k := 0
		for j in 0 ..< q {for i in j ..< q {theta[k] = m.lam[i * q + j]; k += 1}}
	}
	dev := _mixed_eval(&m, theta, nil)
	if math.is_inf(dev) || math.is_nan(dev) {return {}, false}
	nn := f64(n - p) if m.reml else f64(n)
	sigma2 := m.r2 / nn

	res.method, res.intercept, res.random_intercept = options.method, intercept, rint
	res.n, res.n_groups = n, ng
	res.scale = sigma2
	res.log_likelihood = -dev / 2
	kpar := f64(p + nt + 1)
	res.aic = dev + 2 * kpar
	res.bic = dev + kpar * math.ln(f64(n))

	res.names = make([]string, p, allocator)
	if intercept {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + (1 if intercept else 0)] = strings.clone(s, allocator)}
	res.random_names = make([]string, q, allocator)
	if rint {res.random_names[0] = strings.clone("Intercept", allocator)}
	for s, j in z_names {res.random_names[j + (1 if rint else 0)] = strings.clone(s, allocator)}

	// cov(beta) = sigma² M⁻¹, M = Xᵀ V⁻¹ X = Lm Lmᵀ
	minv := _mx_chol_inverse(m.lm, p, ta)
	res.params = slice.clone(m.beta, allocator)
	res.cov = make([]f64, p * p, allocator)
	for v, i in minv {res.cov[i] = sigma2 * v}
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	crit := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< p {
		se := math.sqrt(res.cov[j * p + j])
		b := m.beta[j]
		res.std_errors[j] = se
		res.statistics[j] = b / se
		res.p_values[j] = _p_normal(res.statistics[j], .Two_Sided)
		res.ci_low[j], res.ci_high[j] = b - crit * se, b + crit * se
	}

	res.theta = slice.clone(theta, allocator)
	res.cov_random = make([]f64, q * q, allocator)
	for a in 0 ..< q {
		for b in 0 ..< q {
			s := 0.0
			for c in 0 ..= min(a, b) {s += m.lam[a * q + c] * m.lam[b * q + c]}
			res.cov_random[a * q + b] = sigma2 * s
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
	for g in 0 ..< ng {
		b := res.random_effects[g * q:][:q]
		for r in m.start[g] ..< m.start[g + 1] {
			f := 0.0
			for j in 0 ..< p {f += m.X[r * p + j] * m.beta[j]}
			for a in 0 ..< q {f += m.Z[r * q + a] * b[a]}
			res.fitted[order[r]] = f
		}
	}
	return res, true
}

// mixed_lm on DataFrame columns. Int, Float and Bool predictors enter as
// numbers; a String predictor with L labels enters as L - 1 indicator columns
// named "name[T.label]" against its first label in sorted order (patsy's
// treatment coding). `group` names a String, Int or Bool column; group_ids
// are then the codes 0, 1, ... of its sorted labels (of the rows used) and
// group_names the labels. `random_slopes` name numeric columns. Rows with a null in any
// column used are left out.
mixed_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	group: string,
	random_slopes: []string = nil,
	options := Mixed_Options{},
	allocator := context.allocator,
) -> (
	res: Mixed_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	yc := _numeric_column(df, response) or_return
	nrow := yc.len
	keep := make([]bool, nrow, ta)
	for i in 0 ..< nrow {_, null := w.column_at_numeric(yc, i); keep[i] = !null}
	gcodes, glabels := _group_codes(df, group, ta) or_return
	for i in 0 ..< nrow {if gcodes[i] < 0 {keep[i] = false}}
	slopes := make([]^w.Column, len(random_slopes), ta)
	for name, k in random_slopes {
		slopes[k] = _numeric_column(df, name) or_return
		for i in 0 ..< nrow {_, null := w.column_at_numeric(slopes[k], i); if null {keep[i] = false}}
	}
	Pred :: struct {
		num:    ^w.Column,
		codes:  []int,
		labels: []string,
	}
	preds := make([]Pred, len(predictors), ta)
	for name, j in predictors {
		idx, found := df.name_to_index[name]
		if !found {return {}, false}
		c := &df.columns[idx]
		if c.type == .String {
			codes, labels := _group_codes(df, name, ta) or_return
			preds[j] = {nil, codes, labels}
			for i in 0 ..< nrow {if codes[i] < 0 {keep[i] = false}}
		} else {
			num := _numeric_column(df, name) or_return
			preds[j] = {num, nil, nil}
			for i in 0 ..< nrow {_, null := w.column_at_numeric(num, i); if null {keep[i] = false}}
		}
	}
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	y := make([]f64, nr, ta)
	gr := make([]int, nr, ta)
	// codes 0, 1, ... of the labels that remain after leaving out rows
	remap := make([]int, len(glabels), ta)
	for r in rows {remap[gcodes[r]] = 1}
	used := make([dynamic]string, 0, ta)
	for &v, l in remap {
		if v == 1 {v = len(used); append(&used, glabels[l])} else {v = -1}
	}
	for r, i in rows {y[i], _ = w.column_at_numeric(yc, r); gr[i] = remap[gcodes[r]]}
	cols := make([dynamic][]f64, 0, ta)
	names := make([dynamic]string, 0, ta)
	for pr, j in preds {
		if pr.num != nil {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i], _ = w.column_at_numeric(pr.num, r)}
			append(&cols, c)
			append(&names, predictors[j])
			continue
		}
		for l in 1 ..< len(pr.labels) {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i] = 1 if pr.codes[r] == l else 0}
			append(&cols, c)
			append(&names, fmt.tprintf("%s[T.%s]", predictors[j], pr.labels[l]))
		}
	}
	zc := make([][]f64, len(slopes), ta)
	for s, k in slopes {
		zc[k] = make([]f64, nr, ta)
		for r, i in rows {zc[k][i], _ = w.column_at_numeric(s, r)}
	}
	res = mixed_lm(y, cols[:], names[:], gr, zc, random_slopes, options, allocator) or_return
	for g in 0 ..< res.n_groups {
		delete(res.group_names[g], allocator)
		res.group_names[g] = strings.clone(used[res.group_ids[g]], allocator)
	}
	return res, true
}

mixed_destroy :: proc(r: ^Mixed_Result, allocator := context.allocator) {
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
	r^ = {}
}

// Predictions for new observations: x[j] holds fixed predictor j as in the
// fit (without the intercept column). With groups (ids as in the fit) and the
// random-slope columns z, the predicted random effects of each row's group
// are added (X beta + Z b); a group not in the fit gets b = 0. Without groups
// the prediction is the population mean X beta.
mixed_predict :: proc(
	r: ^Mixed_Result,
	x: [][]f64,
	groups: []int = nil,
	z: [][]f64 = nil,
	allocator := context.allocator,
) -> (
	pred: []f64,
	ok: bool,
) {
	k := 1 if r.intercept else 0
	if len(x) + k != len(r.params) {return nil, false}
	q := len(r.random_names)
	rint := r.random_intercept
	n := len(x[0]) if len(x) > 0 else len(groups)
	for c in x {if len(c) != n {return nil, false}}
	if groups != nil {
		if len(groups) != n || len(z) + (1 if rint else 0) != q {return nil, false}
		for c in z {if len(c) != n {return nil, false}}
	}
	pred = make([]f64, n, allocator)
	for i in 0 ..< n {
		f := r.params[0] if r.intercept else 0
		for c, j in x {f += r.params[j + k] * c[i]}
		if groups != nil {
			if g, found := slice.binary_search(r.group_ids, groups[i]); found {
				b := r.random_effects[g * q:][:q]
				o := 0
				if rint {f += b[0]; o = 1}
				for c, a in z {f += b[a + o] * c[i]}
			}
		}
		pred[i] = f
	}
	return pred, true
}

// Likelihood-ratio test of a mixed model against a larger one that contains
// it: 2 (llf_full - llf_restricted), chi-squared with the difference in the
// number of parameters. Compare fixed effects with ML fits; REML fits are
// comparable only with the same fixed effects (testing random effects; the
// p-value is then conservative, since a variance on the boundary 0 makes the
// null distribution a mixture). Both fits need the same observations.
mixed_lr_test :: proc(restricted, full: ^Mixed_Result) -> (res: Test_Result, ok: bool) {
	k :: proc(r: ^Mixed_Result) -> int {q := len(r.random_names); return(
			len(r.params) +
			q * (q + 1) / 2 \
		)}
	df := k(full) - k(restricted)
	if df <= 0 || full.n != restricted.n || full.method != restricted.method {return {}, false}
	if full.method == .REML {
		if len(full.names) != len(restricted.names) {return {}, false}
		for s, j in full.names {if s != restricted.names[j] {return {}, false}}
	}
	res.statistic = 2 * (full.log_likelihood - restricted.log_likelihood)
	res.df = f64(df)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, max(res.statistic, 0))
	return res, true
}

// A summary table in the style of statsmodels' MixedLMResults.summary().
mixed_summary :: proc(r: ^Mixed_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	fmt.sbprintf(
		&b,
		"Linear mixed model (%s)\nObservations: %d    Groups: %d\n",
		"REML" if r.method == .REML else "ML",
		r.n,
		r.n_groups,
	)
	fmt.sbprintf(
		&b,
		"%s log-likelihood: %.6g    AIC: %.6g    BIC: %.6g    Scale: %.6g\n",
		"REML" if r.method == .REML else "ML",
		r.log_likelihood,
		r.aic,
		r.bic,
		r.scale,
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
	fmt.sbprintf(&b, "%-*s %11.4g\n", wn, "Residual", r.scale)
	return strings.to_string(b)
}

// ---------------------------------------------------------------------------

// Rows sorted by group, row-major blocks X (n x p) and Z (n x q), per-group
// cross products, and the work arrays of one evaluation. The per-group
// systems are q x q and the fixed-effect system p x p, both small and dense:
// a few lines of Cholesky here beat a general matrix type.
@(private)
_Mixed_Model :: struct {
	n, p, q, ng: int,
	reml:        bool,
	start:       []int, // rows of group g: start[g] ..< start[g + 1]
	X, Z, y:     []f64,
	ztz:         []f64, // ng blocks q x q
	ztx:         []f64, // ng blocks q x p
	xtx:         []f64, // p x p
	// work
	lam:         []f64, // Lambda, q x q lower
	L:           []f64, // ng blocks: Cholesky factor of I + Lambdaᵀ ZᵀZ Lambda
	C:           []f64, // ng blocks q x p: L⁻¹ Lambdaᵀ ZᵀX
	lm:          []f64, // Cholesky factor of M = Xᵀ V⁻¹ X (V = I + Z Psi Zᵀ relative)
	beta:        []f64,
	u:           []f64, // ng blocks q: spherical random effects, b = Lambda u
	s:           []f64, // ng blocks q: Zᵀ (conditional residual)
	r2:          f64, // penalised residual sum of squares
	tmp:         []f64,
}

@(private)
_mixed_prepare :: proc(m: ^_Mixed_Model) {
	n, p, q, ng := m.n, m.p, m.q, m.ng
	ta := context.temp_allocator
	m.ztz = make([]f64, ng * q * q, ta)
	m.ztx = make([]f64, ng * q * p, ta)
	m.xtx = make([]f64, p * p, ta)
	for g in 0 ..< ng {
		zz := m.ztz[g * q * q:][:q * q]
		zx := m.ztx[g * q * p:][:q * p]
		for r in m.start[g] ..< m.start[g + 1] {
			zr := m.Z[r * q:][:q]
			xr := m.X[r * p:][:p]
			for a in 0 ..< q {
				for c in 0 ..< q {zz[a * q + c] += zr[a] * zr[c]}
				for j in 0 ..< p {zx[a * p + j] += zr[a] * xr[j]}
			}
		}
	}
	for r in 0 ..< n {
		xr := m.X[r * p:][:p]
		for a in 0 ..< p {for c in 0 ..< p {m.xtx[a * p + c] += xr[a] * xr[c]}}
	}
	m.lam = make([]f64, q * q, ta)
	m.L = make([]f64, ng * q * q, ta)
	m.C = make([]f64, ng * q * p, ta)
	m.lm = make([]f64, p * p, ta)
	m.beta = make([]f64, p, ta)
	m.u = make([]f64, ng * q, ta)
	m.s = make([]f64, ng * q, ta)
	m.tmp = make([]f64, 4 * (p + q) * (p + q) + 4 * (p + q), ta)
}

@(private)
_mixed_lambda :: proc(m: ^_Mixed_Model, theta: []f64) {
	q := m.q
	k := 0
	for j in 0 ..< q {
		for i in 0 ..< q {
			if i >= j {m.lam[i * q + j] = theta[k]; k += 1} else {m.lam[i * q + j] = 0}
		}
	}
}

@(private)
_mixed_fg :: proc(theta, grad: []f64, data: rawptr) -> f64 {
	return _mixed_eval((^_Mixed_Model)(data), theta, grad)
}

// The profiled deviance -2 llf at theta (Inf when undefined) and, with grad,
// its gradient. Formulation of Bates et al. (2015), with beta from the
// factored normal equations refined by two steps on the exact residuals.
@(private)
_mixed_eval :: proc(m: ^_Mixed_Model, theta, grad: []f64) -> f64 {
	n, p, q, ng := m.n, m.p, m.q, m.ng
	_mixed_lambda(m, theta)
	lam := m.lam
	t1 := m.tmp[:q * q]
	t2 := m.tmp[q * q:][:q * max(p, q)]
	logdet := 0.0
	M := m.lm
	copy(M, m.xtx)
	for g in 0 ..< ng {
		zz := m.ztz[g * q * q:][:q * q]
		zx := m.ztx[g * q * p:][:q * p]
		L := m.L[g * q * q:][:q * q]
		C := m.C[g * q * p:][:q * p]
		// t1 = ZᵀZ Lambda; L = Lambdaᵀ t1 + I
		for a in 0 ..< q {
			for b in 0 ..< q {
				s := 0.0
				for c in b ..< q {s += zz[a * q + c] * lam[c * q + b]}
				t1[a * q + b] = s
			}
		}
		for a in 0 ..< q {
			for b in 0 ..< q {
				s := 1.0 if a == b else 0.0
				for c in a ..< q {s += lam[c * q + a] * t1[c * q + b]}
				L[a * q + b] = s
			}
		}
		if !_mx_chol(L, q) {return math.INF_F64}
		for a in 0 ..< q {logdet += 2 * math.ln(L[a * q + a])}
		// C = L⁻¹ Lambdaᵀ ZᵀX
		for a in 0 ..< q {
			for j in 0 ..< p {
				s := 0.0
				for c in a ..< q {s += lam[c * q + a] * zx[c * p + j]}
				C[a * p + j] = s
			}
		}
		_mx_lower_solve(L, q, C, p)
		for a in 0 ..< p {
			for b in 0 ..< p {
				s := 0.0
				for c in 0 ..< q {s += C[c * p + a] * C[c * p + b]}
				M[a * p + b] -= s
			}
		}
	}
	if !_mx_chol(M, p) {return math.INF_F64}
	logdet_m := 0.0
	for j in 0 ..< p {logdet_m += 2 * math.ln(M[j * p + j])}

	// beta: solve M beta = Xᵀ V⁻¹ y by refinement from 0 on exact residuals
	beta := m.beta
	for &b in beta {b = 0}
	rhs := t2[:p]
	for _ in 0 ..< 3 {
		_mixed_resid(m, rhs, nil)
		_mx_lower_solve(M, p, rhs, 1)
		_mx_upper_solve_t(M, p, rhs)
		for j in 0 ..< p {beta[j] += rhs[j]}
	}
	// conditional residuals, u, s = Zᵀ r, r2 = |r|² + |u|²
	m.r2 = _mixed_resid(m, rhs, m.s)
	nn := f64(n - p) if m.reml else f64(n)
	if !(m.r2 > 0) {return math.INF_F64}
	dev := logdet + nn * (1 + math.ln(2 * math.PI * m.r2 / nn))
	if m.reml {dev += logdet_m}
	if grad == nil {return dev}

	// dDev/dPsi = sum_g [ZᵀWZ - (nn/r2) s sᵀ - (REML) H M⁻¹ Hᵀ], H = ZᵀWX,
	// ZᵀWZ = ZᵀZ - BᵀB, B = L⁻¹ Lambdaᵀ ZᵀZ, H = ZᵀX - Bᵀ C
	G := make([]f64, q * q, context.temp_allocator)
	B := t1
	H := make([]f64, q * p, context.temp_allocator)
	Hs := make([]f64, q * p, context.temp_allocator)
	for g in 0 ..< ng {
		zz := m.ztz[g * q * q:][:q * q]
		zx := m.ztx[g * q * p:][:q * p]
		L := m.L[g * q * q:][:q * q]
		C := m.C[g * q * p:][:q * p]
		s := m.s[g * q:][:q]
		for a in 0 ..< q {
			for b in 0 ..< q {
				t := 0.0
				for c in a ..< q {t += lam[c * q + a] * zz[c * q + b]}
				B[a * q + b] = t
			}
		}
		_mx_lower_solve(L, q, B, q)
		for a in 0 ..< q {
			for b in 0 ..< q {
				t := zz[a * q + b] - nn / m.r2 * s[a] * s[b]
				for c in 0 ..< q {t -= B[c * q + a] * B[c * q + b]}
				G[a * q + b] += t
			}
		}
		if m.reml {
			for a in 0 ..< q {
				for j in 0 ..< p {
					t := zx[a * p + j]
					for c in 0 ..< q {t -= B[c * q + a] * C[c * p + j]}
					H[a * p + j] = t
				}
			}
			// Hs = M⁻¹ Hᵀ, stored transposed (q rows of p)
			copy(Hs, H)
			for a in 0 ..< q {
				row := Hs[a * p:][:p]
				_mx_lower_solve(M, p, row, 1)
				_mx_upper_solve_t(M, p, row)
			}
			for a in 0 ..< q {
				for b in 0 ..< q {
					t := 0.0
					for j in 0 ..< p {t += H[a * p + j] * Hs[b * p + j]}
					G[a * q + b] -= t
				}
			}
		}
	}
	// dDev/dLambda = 2 G Lambda, lower triangle by columns
	k := 0
	for j in 0 ..< q {
		for i in j ..< q {
			t := 0.0
			for c in 0 ..< q {t += G[i * q + c] * lam[c * q + j]}
			grad[k] = 2 * t
			k += 1
		}
	}
	return dev
}

// With e = y - X beta per group: u = (LLᵀ)⁻¹ Lambdaᵀ Zᵀ e, conditional
// residual r = e - Z Lambda u. Writes Xᵀ r (= Xᵀ V⁻¹ e) to xr, Zᵀ r per group
// to s (if not nil), and returns |r|² + |u|².
@(private)
_mixed_resid :: proc(m: ^_Mixed_Model, xr: []f64, s: []f64) -> f64 {
	p, q := m.p, m.q
	lam := m.lam
	for &v in xr {v = 0}
	ss: _Sum
	ze := make([]f64, q, context.temp_allocator)
	bb := make([]f64, q, context.temp_allocator)
	for g in 0 ..< m.ng {
		L := m.L[g * q * q:][:q * q]
		u := m.u[g * q:][:q]
		for &v in ze {v = 0}
		for r in m.start[g] ..< m.start[g + 1] {
			e := m.y[r]
			for j in 0 ..< p {e -= m.X[r * p + j] * m.beta[j]}
			for a in 0 ..< q {ze[a] += m.Z[r * q + a] * e}
		}
		for a in 0 ..< q {
			t := 0.0
			for c in a ..< q {t += lam[c * q + a] * ze[c]}
			u[a] = t
		}
		_mx_lower_solve(L, q, u, 1)
		_mx_upper_solve_t(L, q, u)
		for a in 0 ..< q {
			t := 0.0
			for c in 0 ..= a {t += lam[a * q + c] * u[c]}
			bb[a] = t
			_sum_add(&ss, u[a] * u[a])
		}
		sg := s[g * q:][:q] if s != nil else nil
		for &v in sg {v = 0}
		for r in m.start[g] ..< m.start[g + 1] {
			e := m.y[r]
			for j in 0 ..< p {e -= m.X[r * p + j] * m.beta[j]}
			for a in 0 ..< q {e -= m.Z[r * q + a] * bb[a]}
			_sum_add(&ss, e * e)
			for j in 0 ..< p {xr[j] += m.X[r * p + j] * e}
			for a in 0 ..< len(sg) {sg[a] += m.Z[r * q + a] * e}
		}
	}
	return _sum(ss)
}

// Newton steps on the analytic gradient with a central-difference Hessian,
// from the L-BFGS solution; a step is kept when it lowers the gradient.
// Returns the largest gradient component and the deviance at the final theta.
@(private)
_mixed_newton :: proc(m: ^_Mixed_Model, theta: []f64) -> (g_max, dev: f64) {
	nt := len(theta)
	ta := context.temp_allocator
	g := make([]f64, nt, ta)
	gp := make([]f64, nt, ta)
	gm := make([]f64, nt, ta)
	H := make([]f64, nt * nt, ta)
	trial := make([]f64, nt, ta)
	gt := make([]f64, nt, ta)
	maxabs :: proc(v: []f64) -> f64 {r := 0.0; for x in v {r = max(r, abs(x))}; return r}
	f := _mixed_eval(m, theta, g)
	if math.is_inf(f) {return math.INF_F64, f}
	for _ in 0 ..< 20 {
		gn := maxabs(g)
		if gn == 0 {break}
		for k in 0 ..< nt {
			h := 1e-5 * max(1, abs(theta[k]))
			copy(trial, theta)
			trial[k] = theta[k] + h
			if math.is_inf(_mixed_eval(m, trial, gp)) {return gn, f}
			trial[k] = theta[k] - h
			if math.is_inf(_mixed_eval(m, trial, gm)) {return gn, f}
			for i in 0 ..< nt {H[i * nt + k] = (gp[i] - gm[i]) / (2 * h)}
		}
		for i in 0 ..< nt {
			for k in 0 ..< i {
				a := (H[i * nt + k] + H[k * nt + i]) / 2
				H[i * nt + k], H[k * nt + i] = a, a
			}
		}
		if !_mx_chol(H, nt) {break}
		step := slice.clone(g, ta)
		_mx_lower_solve(H, nt, step, 1)
		_mx_upper_solve_t(H, nt, step)
		for k in 0 ..< nt {trial[k] = theta[k] - step[k]}
		ft := _mixed_eval(m, trial, gt)
		if math.is_inf(ft) || !(maxabs(gt) < gn) {break}
		copy(theta, trial)
		copy(g, gt)
		f = ft
		if maxabs(step) <= 1e-15 * max(1, maxabs(theta)) {break}
	}
	return maxabs(g), f
}

// In-place Cholesky A = L Lᵀ of a k x k row-major matrix; L in the lower
// triangle (the upper triangle is zeroed). False unless positive definite.
@(private)
_mx_chol :: proc(a: []f64, k: int) -> bool {
	for j in 0 ..< k {
		d := a[j * k + j]
		for c in 0 ..< j {d -= a[j * k + c] * a[j * k + c]}
		if !(d > 0) {return false}
		d = math.sqrt(d)
		a[j * k + j] = d
		for i in j + 1 ..< k {
			s := a[i * k + j]
			for c in 0 ..< j {s -= a[i * k + c] * a[j * k + c]}
			a[i * k + j] = s / d
			a[j * k + i] = 0
		}
	}
	return true
}

// Solves L X = B in place for B (k x ncol, row-major), L lower k x k.
@(private)
_mx_lower_solve :: proc(l: []f64, k: int, b: []f64, ncol: int) {
	for i in 0 ..< k {
		for c in 0 ..< ncol {
			s := b[i * ncol + c]
			for j in 0 ..< i {s -= l[i * k + j] * b[j * ncol + c]}
			b[i * ncol + c] = s / l[i * k + i]
		}
	}
}

// Solves Lᵀ x = b in place, L lower k x k.
@(private)
_mx_upper_solve_t :: proc(l: []f64, k: int, b: []f64) {
	for i := k - 1; i >= 0; i -= 1 {
		s := b[i]
		for j in i + 1 ..< k {s -= l[j * k + i] * b[j]}
		b[i] = s / l[i * k + i]
	}
}

// (L Lᵀ)⁻¹ from the Cholesky factor L.
@(private)
_mx_chol_inverse :: proc(l: []f64, k: int, allocator := context.allocator) -> []f64 {
	inv := make([]f64, k * k, allocator)
	col := make([]f64, k, context.temp_allocator)
	for c in 0 ..< k {
		for &v in col {v = 0}
		col[c] = 1
		_mx_lower_solve(l, k, col, 1)
		_mx_upper_solve_t(l, k, col)
		for r in 0 ..< k {inv[r * k + c] = col[r]}
	}
	return inv
}
