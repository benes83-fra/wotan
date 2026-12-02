package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:strings"

// Meta-regression (mixed-effects models with moderators, metafor's
// rma(yi, vi, mods = ...)) and subgroup analysis.
//
// The model is yi = xiᵀβ + ui + ei with ei ~ N(0, vi) and ui ~ N(0, τ²): τ²
// is now the residual heterogeneity, not explained by the moderators. The
// estimators of Tau2_Method carry over with k - p in place of k - 1.

// Result of meta_regression; the slices are owned by the result
// (meta_regression_destroy).
Meta_Regression_Result :: struct {
	names:         []string, // "Intercept" first (unless no_intercept), then the moderators
	coefficients:  []f64,
	std_errors:    []f64,
	statistics:    []f64, // z, or t with df degrees of freedom (Knapp-Hartung)
	p_values:      []f64, // two-sided
	ci_low:        []f64,
	ci_high:       []f64,
	cov:           []f64, // covariance of the coefficients, p x p row-major
	df:            f64, // k - p with Knapp-Hartung, 0 for z
	tau2:          f64, // residual heterogeneity (0 for the fixed-effect model)
	tau2_se:       f64,
	tau2_ci_low:   f64, // Q-profile interval; NaN for the fixed-effect model
	tau2_ci_high:  f64,
	i2:            f64, // residual heterogeneity over the total variability, in %
	h2:            f64,
	r2:            f64, // % of τ² explained by the moderators; NaN without intercept or moderators
	qe:            f64, // test of residual heterogeneity (weights 1/vi)
	qe_df:         f64, // k - p
	qe_p_value:    f64,
	qm:            f64, // omnibus test of the moderators: chi-squared, or F with Knapp-Hartung
	qm_df:         f64, // number of coefficients tested
	qm_df2:        f64, // k - p for the F test, 0 for chi-squared
	qm_p_value:    f64,
	k:             int,
	intercept:     bool,
	knapp_hartung: bool,
	confidence:    f64,
}

// A predicted effect for given moderator values: the interval of the mean
// effect and the prediction interval of the effect in a new study.
Meta_Prediction :: struct {
	estimate:  f64,
	std_error: f64,
	ci_low:    f64,
	ci_high:   f64,
	pi_low:    f64,
	pi_high:   f64,
}

// Fits the meta-regression of yi (sampling variances vi) on the moderator
// columns x (x[j] holds moderator j for every study). An intercept is added
// unless no_intercept. The omnibus test QM covers every coefficient but the
// intercept (all of them without intercept). ok is false for invalid input
// (as meta_analysis), columns of the wrong length, collinear columns or no
// more studies than coefficients.
//
// metafor estimates τ² from the centred yi even without intercept, which
// changes the model when the constant is not a combination of the columns;
// wotan uses yi itself, so models without intercept can differ from it.
meta_regression :: proc(
	yi, vi: []f64,
	x: [][]f64,
	names: []string,
	options := Meta_Options{},
	no_intercept := false,
	allocator := context.allocator,
) -> (
	res: Meta_Regression_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	k := len(yi)
	conf := options.confidence if options.confidence != 0 else 0.95
	if len(vi) != k ||
	   len(names) != len(x) ||
	   !_all_finite(yi) ||
	   !_all_finite(vi) ||
	   !_valid_confidence(conf) {return}
	for v in vi {if !(v > 0) {return}}
	for c in x {if len(c) != k || !_all_finite(c) {return}}
	cols := make([dynamic][]f64, 0, ta)
	if !no_intercept {
		one := make([]f64, k, ta)
		for &v in one {v = 1}
		append(&cols, one)
	}
	for c in x {append(&cols, c)}
	p := len(cols)
	if p == 0 || k <= p {return}
	d := _meta_design(yi, vi, cols[:], !no_intercept) or_return

	nan := math.nan_f64()
	kf, pf := f64(k), f64(p)
	tau2, tau2_se := _meta_reg_tau2(&d, options.method) or_return
	m := _meta_wls(&d, tau2) or_return
	m0 := _meta_wls(&d, 0) or_return

	// coefficients and their covariance
	beta, cov := _meta_beta(&d, &m)
	s2w := 1.0
	if options.knapp_hartung {
		s2w = m.rss / (kf - pf) if m.rss > 2.220446049250313e-16 else 0
	}
	res.names = make([]string, p, allocator)
	res.coefficients = make([]f64, p, allocator)
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	res.cov = make([]f64, p * p, allocator)
	off := 0
	if !no_intercept {
		res.names[0] = strings.clone("Intercept", allocator)
		off = 1
	}
	for n, j in names {res.names[j + off] = strings.clone(n, allocator)}
	for i in 0 ..< p * p {res.cov[i] = s2w * cov[i]}
	crit: f64
	if options.knapp_hartung {
		res.df = kf - pf
		crit = student_t_isf(Student_T{res.df}, (1 - conf) / 2)
	} else {
		crit = normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	}
	for j in 0 ..< p {
		res.coefficients[j] = beta[j]
		se := math.sqrt(res.cov[j * p + j])
		res.std_errors[j] = se
		res.statistics[j] = beta[j] / se
		res.p_values[j] =
			_p_t(res.statistics[j], res.df, .Two_Sided) if options.knapp_hartung else _p_normal(res.statistics[j], .Two_Sided)
		res.ci_low[j] = beta[j] - crit * se
		res.ci_high[j] = beta[j] + crit * se
	}

	// omnibus test of the moderators
	first := 1 if !no_intercept && p > 1 else 0
	mt := p - first
	sub := make([]f64, mt * mt, ta)
	bs := make([]f64, mt, ta)
	sol := make([]f64, mt, ta)
	for a in 0 ..< mt {
		bs[a] = beta[first + a]
		for b in 0 ..< mt {sub[a * mt + b] = res.cov[(first + a) * p + first + b]}
	}
	res.qm_df = f64(mt)
	if _spd_solve(sub, bs, sol, mt) {
		qm := 0.0
		for a in 0 ..< mt {qm += bs[a] * sol[a]}
		if options.knapp_hartung {
			res.qm = qm / f64(mt)
			res.qm_df2 = kf - pf
			res.qm_p_value = fisher_f_sf(Fisher_F{f64(mt), kf - pf}, res.qm)
		} else {
			res.qm = qm
			res.qm_p_value = chi_squared_sf(Chi_Squared{f64(mt)}, qm)
		}
	} else {
		res.qm, res.qm_p_value = nan, nan
		if options.knapp_hartung {res.qm_df2 = kf - pf}
	}

	// residual heterogeneity
	res.qe = max(0, m0.rss)
	res.qe_df = kf - pf
	res.qe_p_value = chi_squared_sf(Chi_Squared{kf - pf}, res.qe)
	vt := (kf - pf) / m0.trp
	res.tau2, res.tau2_se = tau2, tau2_se
	if options.method == .Fixed {
		res.i2 = max(0, 100 * (res.qe - (kf - pf)) / res.qe)
		res.h2 = res.qe / (kf - pf)
		res.tau2_ci_low, res.tau2_ci_high = nan, nan
	} else {
		res.i2 = 100 * tau2 / (vt + tau2)
		res.h2 = tau2 / vt + 1
		chi := Chi_Squared{kf - pf}
		alpha := 1 - conf
		res.tau2_ci_low = _meta_reg_q_root(&d, chi_squared_isf(chi, alpha / 2))
		res.tau2_ci_high = _meta_reg_q_root(&d, chi_squared_ppf(chi, alpha / 2))
	}

	// R²: τ² explained, against the model without moderators
	res.r2 = nan
	if !no_intercept && p > 1 {
		if options.method == .Fixed {
			// adjusted R² of the weighted least-squares fit, as metafor
			fe := _meta_fit(yi, vi, 0)
			if fe.q == 0 {
				res.r2 = 0
			} else {
				r2 := 1 - m0.rss / fe.q
				res.r2 = max(0, 100 * (1 - (1 - r2) * (kf - 1) / (kf - pf)))
			}
		} else {
			d1 := _meta_design(yi, vi, cols[:1], true) or_return
			t0, _ := _meta_reg_tau2(&d1, options.method) or_return
			res.r2 = 0 if t0 == 0 else max(0, 100 * (t0 - tau2) / t0)
		}
	}
	res.k = k
	res.intercept = !no_intercept
	res.knapp_hartung = options.knapp_hartung
	res.confidence = conf
	return res, true
}

// meta_regression on DataFrame columns: yi and vi name the estimate and
// variance columns. Int, Float and Bool moderators enter as numbers; a String
// moderator with L labels enters as L - 1 indicator columns named
// "name[T.label]" against its first label in sorted order. Rows with a null
// in any column used are left out.
meta_regression_from_df :: proc(
	df: ^w.DataFrame,
	yi, vi: string,
	moderators: []string,
	options := Meta_Options{},
	no_intercept := false,
	allocator := context.allocator,
) -> (
	res: Meta_Regression_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	yc := _numeric_column(df, yi) or_return
	vc := _numeric_column(df, vi) or_return
	nrow := yc.len
	keep := make([]bool, nrow, ta)
	for i in 0 ..< nrow {
		_, n1 := w.column_at_numeric(yc, i)
		_, n2 := w.column_at_numeric(vc, i)
		keep[i] = !n1 && !n2
	}
	Mod :: struct {
		num:    ^w.Column,
		codes:  []int,
		labels: []string,
	}
	mods := make([]Mod, len(moderators), ta)
	for name, j in moderators {
		idx, found := df.name_to_index[name]
		if !found {return {}, false}
		c := &df.columns[idx]
		if c.type == .String {
			codes, labels := _group_codes(df, name, ta) or_return
			mods[j] = {nil, codes, labels}
			for i in 0 ..< nrow {if codes[i] < 0 {keep[i] = false}}
		} else {
			num := _numeric_column(df, name) or_return
			mods[j] = {num, nil, nil}
			for i in 0 ..< nrow {_, null := w.column_at_numeric(num, i); if null {keep[i] = false}}
		}
	}
	rows := make([dynamic]int, 0, ta)
	for kp, i in keep {if kp {append(&rows, i)}}
	nr := len(rows)
	y := make([]f64, nr, ta)
	v := make([]f64, nr, ta)
	for r, i in rows {
		y[i], _ = w.column_at_numeric(yc, r)
		v[i], _ = w.column_at_numeric(vc, r)
	}
	cols := make([dynamic][]f64, 0, ta)
	names := make([dynamic]string, 0, ta)
	for md, j in mods {
		if md.num != nil {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i], _ = w.column_at_numeric(md.num, r)}
			append(&cols, c)
			append(&names, moderators[j])
			continue
		}
		for l in 1 ..< len(md.labels) {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i] = 1 if md.codes[r] == l else 0}
			append(&cols, c)
			append(&names, fmt.tprintf("%s[T.%s]", moderators[j], md.labels[l]))
		}
	}
	return meta_regression(y, v, cols[:], names[:], options, no_intercept, allocator)
}

meta_regression_destroy :: proc(r: ^Meta_Regression_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.coefficients, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	r^ = {}
}

// Predicted effects for new moderator values: x[j] holds moderator j as in
// the fit (without the intercept), one entry per prediction. The prediction
// interval adds τ² to the variance of the estimate (metafor's predict()).
meta_predict :: proc(
	r: ^Meta_Regression_Result,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	pred: []Meta_Prediction,
	ok: bool,
) {
	off := 1 if r.intercept else 0
	p := len(r.coefficients)
	if p == 0 || len(x) + off != p {return nil, false}
	n := len(x[0]) if len(x) > 0 else 1
	for c in x {if len(c) != n {return nil, false}}
	crit :=
		student_t_isf(Student_T{r.df}, (1 - r.confidence) / 2) if r.knapp_hartung else normal_isf(STANDARD_NORMAL, (1 - r.confidence) / 2)
	pred = make([]Meta_Prediction, n, allocator)
	xr := make([]f64, p, context.temp_allocator)
	defer delete(xr, context.temp_allocator)
	for i in 0 ..< n {
		if r.intercept {xr[0] = 1}
		for c, j in x {xr[j + off] = c[i]}
		est, v := 0.0, 0.0
		for a in 0 ..< p {
			est += xr[a] * r.coefficients[a]
			for b in 0 ..< p {v += xr[a] * r.cov[a * p + b] * xr[b]}
		}
		se := math.sqrt(max(0, v))
		hw := crit * math.sqrt(se * se + r.tau2)
		pred[i] = {est, se, est - crit * se, est + crit * se, est - hw, est + hw}
	}
	return pred, true
}

// ---------------------------------------------------------------------------
// subgroup analysis

// Separate meta-analyses within subgroups and the test for subgroup
// differences: Cochran's Q of the subgroup estimates with weights 1/SE²,
// on G - 1 degrees of freedom (each subgroup with its own τ²). For a common
// τ², use meta_regression with the subgroup as a String moderator.
Meta_Subgroup_Result :: struct {
	labels:            []string, // sorted
	results:           []Meta_Result, // one per label
	q_between:         f64,
	q_between_df:      f64,
	q_between_p_value: f64,
}

// Subgroups by label. ok is false for invalid input (as meta_analysis), a
// groups slice of a different length or fewer than two subgroups.
meta_subgroups :: proc(
	yi, vi: []f64,
	groups: []string,
	options := Meta_Options{},
	allocator := context.allocator,
) -> (
	res: Meta_Subgroup_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	k := len(yi)
	if len(vi) != k || len(groups) != k {return}
	uniq := make([dynamic]string, 0, ta)
	for g in groups {
		found := false
		for u in uniq {if u == g {found = true; break}}
		if !found {append(&uniq, g)}
	}
	if len(uniq) < 2 {return}
	for i in 1 ..< len(uniq) {
		for j := i;
		    j > 0 && uniq[j] < uniq[j - 1];
		    j -= 1 {uniq[j], uniq[j - 1] = uniq[j - 1], uniq[j]}
	}
	gn := len(uniq)
	results := make([]Meta_Result, gn, ta)
	est := make([]f64, gn, ta)
	vars := make([]f64, gn, ta)
	for u, g in uniq {
		ys := make([dynamic]f64, 0, ta)
		vs := make([dynamic]f64, 0, ta)
		for i in 0 ..< k {if groups[i] == u {append(&ys, yi[i]); append(&vs, vi[i])}}
		results[g] = meta_analysis(ys[:], vs[:], options) or_return
		est[g] = results[g].estimate
		vars[g] = results[g].std_error * results[g].std_error
	}
	res.q_between_df = f64(gn - 1)
	ok_var := true
	for v in vars {if !(v > 0) || math.is_inf(v) {ok_var = false}}
	if ok_var {
		res.q_between = _meta_fit(est, vars, 0).q
		res.q_between_p_value = chi_squared_sf(Chi_Squared{res.q_between_df}, res.q_between)
	} else {
		res.q_between, res.q_between_p_value = math.nan_f64(), math.nan_f64()
	}
	res.labels = make([]string, gn, allocator)
	res.results = make([]Meta_Result, gn, allocator)
	for u, g in uniq {res.labels[g] = strings.clone(u, allocator)}
	copy(res.results, results)
	return res, true
}

// meta_subgroups on DataFrame columns; group may be a String, Int or Bool
// column. Rows with a null in any column used are left out.
meta_subgroups_from_df :: proc(
	df: ^w.DataFrame,
	yi, vi, group: string,
	options := Meta_Options{},
	allocator := context.allocator,
) -> (
	res: Meta_Subgroup_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	yc := _numeric_column(df, yi) or_return
	vc := _numeric_column(df, vi) or_return
	codes, labels := _group_codes(df, group, ta) or_return
	y := make([dynamic]f64, 0, ta)
	v := make([dynamic]f64, 0, ta)
	g := make([dynamic]string, 0, ta)
	for i in 0 ..< yc.len {
		a, n1 := w.column_at_numeric(yc, i)
		b, n2 := w.column_at_numeric(vc, i)
		if n1 || n2 || codes[i] < 0 {continue}
		append(&y, a)
		append(&v, b)
		append(&g, labels[codes[i]])
	}
	return meta_subgroups(y[:], v[:], g[:], options, allocator)
}

meta_subgroups_destroy :: proc(r: ^Meta_Subgroup_Result, allocator := context.allocator) {
	for s in r.labels {delete(s, allocator)}
	delete(r.labels, allocator)
	delete(r.results, allocator)
	r^ = {}
}

// ---------------------------------------------------------------------------
// weighted least squares with an explicit thin Q

// The design: columns, the response used for τ² and residuals (yi - c when
// the constant lies in the span of the columns, which changes no residual
// and keeps values near 1e6 exact), and a with X a = 1 in that case.
@(private)
_Meta_Design :: struct {
	cols:      [][]f64,
	vi:        []f64,
	ys:        []f64,
	c:         f64,
	shifted:   bool,
	intercept: bool, // the first column is the constant: X e0 = 1 exactly
	k, p:      int,
}

@(private)
_meta_design :: proc(
	yi, vi: []f64,
	cols: [][]f64,
	intercept: bool,
) -> (
	d: _Meta_Design,
	ok: bool,
) {
	ta := context.temp_allocator
	k := len(yi)
	d = {cols, vi, nil, 0, false, intercept, k, len(cols)}
	// is the constant a combination of the columns? residual of 1 after
	// the unweighted projection
	one := make([]f64, k, ta)
	for &v in one {v = 1}
	q, _ := _meta_qr(cols, one) or_return
	e := _meta_resid(q, one, k, d.p)
	ee := 0.0
	for v in e {ee += v * v}
	d.ys = make([]f64, k, ta)
	if ee <= 1e-20 * f64(k) {
		d.shifted = true
		d.c = yi[0]
		for v, i in yi {d.ys[i] = v - d.c}
	} else {
		copy(d.ys, yi)
	}
	return d, true
}

// Householder QR of S X, S = diag(s): the thin Q (k x p, column-major
// q[j*k + i]) and R (p x p upper, row-major). ok is false for collinear
// columns.
@(private)
_meta_qr :: proc(cols: [][]f64, s: []f64) -> (q: []f64, r: []f64, ok: bool) {
	ta := context.temp_allocator
	k, p := len(s), len(cols)
	a := make([]f64, k * p, ta)
	for c, j in cols {for i in 0 ..< k {a[j * k + i] = s[i] * c[i]}}
	r = make([]f64, p * p, ta)
	vs := make([]f64, k * p, ta) // the reflectors
	vtv := make([]f64, p, ta)
	for j in 0 ..< p {
		col := a[j * k:(j + 1) * k]
		orig := 0.0
		for i in 0 ..< k {orig += cols[j][i] * cols[j][i] * s[i] * s[i]}
		nrm := 0.0
		for i in j ..< k {nrm += col[i] * col[i]}
		if !(nrm > 1e-24 * orig) {return nil, nil, false}
		alpha := -math.copy_sign(math.sqrt(nrm), col[j])
		v := vs[j * k:(j + 1) * k]
		for i in j ..< k {v[i] = col[i]}
		v[j] -= alpha
		t := 0.0
		for i in j ..< k {t += v[i] * v[i]}
		vtv[j] = t
		for l in j + 1 ..< p {
			b := a[l * k:(l + 1) * k]
			dd := 0.0
			for i in j ..< k {dd += v[i] * b[i]}
			f := 2 * dd / t
			for i in j ..< k {b[i] -= f * v[i]}
			r[j * p + l] = b[j]
		}
		r[j * p + j] = alpha
	}
	// Q = H_0 ... H_{p-1} applied to the first p unit vectors
	q = make([]f64, k * p, ta)
	for j in 0 ..< p {q[j * k + j] = 1}
	for j := p - 1; j >= 0; j -= 1 {
		v := vs[j * k:(j + 1) * k]
		for l in 0 ..< p {
			e := q[l * k:(l + 1) * k]
			dd := 0.0
			for i in j ..< k {dd += v[i] * e[i]}
			f := 2 * dd / vtv[j]
			for i in j ..< k {e[i] -= f * v[i]}
		}
	}
	return q, r, true
}

// z - Q Qᵀ z
@(private)
_meta_resid :: proc(q, z: []f64, k, p: int) -> []f64 {
	e := make([]f64, k, context.temp_allocator)
	copy(e, z)
	for l in 0 ..< p {
		ql := q[l * k:(l + 1) * k]
		dd := 0.0
		for i in 0 ..< k {dd += ql[i] * z[i]}
		for i in 0 ..< k {e[i] -= dd * ql[i]}
	}
	// a second pass removes what the first left in the span of Q
	for l in 0 ..< p {
		ql := q[l * k:(l + 1) * k]
		dd := 0.0
		for i in 0 ..< k {dd += ql[i] * e[i]}
		for i in 0 ..< k {e[i] -= dd * ql[i]}
	}
	return e
}

// The weighted fit at τ² (or unweighted): with w = 1/(vi + τ²), s = √w,
// e = (I - QQᵀ) S ys, rss = Σe² = ysᵀ P ys (the generalized Q),
// qw = Σ w e² = ysᵀ P P ys, h the leverages, trp = Σ w (1 - h) = tr P.
@(private)
_Meta_W :: struct {
	w, s, q, r, e, h:      []f64,
	sw, sw2, rss, qw, trp: f64,
	logdet:                f64, // log det(Xᵀ W X)
}

@(private)
_meta_wls :: proc(d: ^_Meta_Design, tau2: f64, unweighted := false) -> (m: _Meta_W, ok: bool) {
	ta := context.temp_allocator
	k, p := d.k, d.p
	m.w = make([]f64, k, ta)
	m.s = make([]f64, k, ta)
	for i in 0 ..< k {
		m.w[i] = 1 if unweighted else 1 / (d.vi[i] + tau2)
		m.s[i] = math.sqrt(m.w[i])
	}
	m.q, m.r = _meta_qr(d.cols, m.s) or_return
	sy := make([]f64, k, ta)
	for i in 0 ..< k {sy[i] = m.s[i] * d.ys[i]}
	m.e = _meta_resid(m.q, sy, k, p)
	m.h = make([]f64, k, ta)
	for l in 0 ..< p {for i in 0 ..< k {m.h[i] += m.q[l * k + i] * m.q[l * k + i]}}
	sw, sw2, rss, qw, trp: _Sum
	for i in 0 ..< k {
		_sum_add(&sw, m.w[i])
		_sum_add(&sw2, m.w[i] * m.w[i])
		_sum_add(&rss, m.e[i] * m.e[i])
		_sum_add(&qw, m.w[i] * m.e[i] * m.e[i])
		_sum_add(&trp, m.w[i] * (1 - m.h[i]))
	}
	m.sw, m.sw2, m.rss, m.qw, m.trp = _sum(sw), _sum(sw2), _sum(rss), _sum(qw), _sum(trp)
	for j in 0 ..< p {m.logdet += math.ln(m.r[j * p + j] * m.r[j * p + j])}
	return m, true
}

// Σ_ij P_ij² a_i b_j (nil = ones) for P = S (I - QQᵀ) S:
// Σ_i w_i² a_i b_i (1 - 2 h_i) + Σ_lm U_lm V_lm with U_lm = Σ_i w_i a_i Q_il Q_im
@(private)
_meta_reg_p2 :: proc(m: ^_Meta_W, a, b: []f64, k, p: int) -> f64 {
	t: _Sum
	for i in 0 ..< k {
		ai := a[i] if a != nil else 1
		bi := b[i] if b != nil else 1
		_sum_add(&t, m.w[i] * m.w[i] * ai * bi * (1 - 2 * m.h[i]))
	}
	for l in 0 ..< p {
		for mm in 0 ..< p {
			u, v := 0.0, 0.0
			for i in 0 ..< k {
				qq := m.w[i] * m.q[l * k + i] * m.q[mm * k + i]
				u += qq * (a[i] if a != nil else 1)
				v += qq * (b[i] if b != nil else 1)
			}
			_sum_add(&t, u * v)
		}
	}
	return _sum(t)
}

// coefficients (X'WX)⁻¹ X'W y and (X'WX)⁻¹, in temp memory
@(private)
_meta_beta :: proc(d: ^_Meta_Design, m: ^_Meta_W) -> (beta, cov: []f64) {
	ta := context.temp_allocator
	k, p := d.k, d.p
	qy := make([]f64, p, ta)
	qs := make([]f64, p, ta)
	for l in 0 ..< p {
		for i in 0 ..< k {
			qy[l] += m.q[l * k + i] * m.s[i] * d.ys[i]
			qs[l] += m.q[l * k + i] * m.s[i]
		}
	}
	beta = make([]f64, p, ta)
	a := make([]f64, p, ta)
	for j := p - 1; j >= 0; j -= 1 {
		s, t := qy[j], qs[j]
		for l in j + 1 ..< p {
			s -= m.r[j * p + l] * beta[l]
			t -= m.r[j * p + l] * a[l]
		}
		beta[j] = s / m.r[j * p + j]
		a[j] = t / m.r[j * p + j]
	}
	if d.shifted && d.intercept {
		beta[0] += d.c
	} else if d.shifted {
		for j in 0 ..< p {beta[j] += d.c * a[j]}
	}
	ri := make([]f64, p * p, ta) // R⁻¹, upper
	for j in 0 ..< p {
		ri[j * p + j] = 1 / m.r[j * p + j]
		for i := j - 1; i >= 0; i -= 1 {
			s := 0.0
			for l in i + 1 ..= j {s += m.r[i * p + l] * ri[l * p + j]}
			ri[i * p + j] = -s / m.r[i * p + i]
		}
	}
	cov = make([]f64, p * p, ta)
	for i in 0 ..< p {
		for j in 0 ..< p {
			s := 0.0
			for l in max(i, j) ..< p {s += ri[i * p + l] * ri[j * p + l]}
			cov[i * p + j] = s
		}
	}
	return
}

// ---------------------------------------------------------------------------
// τ² with moderators

@(private)
_Meta_Reg_Root :: struct {
	d:      ^_Meta_Design,
	target: f64,
	reml:   bool,
}

@(private)
_meta_reg_q_gap :: proc(data: rawptr, t: f64) -> f64 {
	r := (^_Meta_Reg_Root)(data)
	m, _ := _meta_wls(r.d, t)
	return r.target - m.rss
}

// τ² ≥ 0 with generalized Q = target; 0 when Q(0) is at or below it
@(private)
_meta_reg_q_root :: proc(d: ^_Meta_Design, target: f64) -> f64 {
	w.TEMP_GUARD()
	r := _Meta_Reg_Root{d, target, false}
	if _meta_reg_q_gap(&r, 0) >= 0 {return 0}
	hi := 0.0
	for v in d.vi {hi += v}
	hi /= f64(d.k)
	for _ in 0 ..< 2000 {
		if _meta_reg_q_gap(&r, hi) > 0 {break}
		hi *= 2
	}
	return _bracket_root(_meta_reg_q_gap, &r, 0, hi)
}

// minus the score: ML Σw - ysᵀPPys, REML tr P - ysᵀPPys
@(private)
_meta_reg_neg_score :: proc(data: rawptr, t: f64) -> f64 {
	r := (^_Meta_Reg_Root)(data)
	m, _ := _meta_wls(r.d, t)
	return (m.trp if r.reml else m.sw) - m.qw
}

@(private)
_meta_reg_loglik :: proc(d: ^_Meta_Design, t: f64, reml: bool) -> f64 {
	m, _ := _meta_wls(d, t)
	sl := 0.0
	for v in d.vi {sl += math.ln(v + t)}
	ll := -0.5 * sl - 0.5 * m.rss
	if reml {ll -= 0.5 * m.logdet}
	return ll
}

// τ² and its standard error by metafor's formulas, k > p
@(private)
_meta_reg_tau2 :: proc(d: ^_Meta_Design, method: Tau2_Method) -> (tau2, se: f64, ok: bool) {
	w.TEMP_GUARD()
	k, p := d.k, d.p
	kf, pf := f64(k), f64(p)
	switch method {
	case .Fixed:
		return 0, math.nan_f64(), true
	case .DL, .HS:
		m0 := _meta_wls(d, 0) or_return
		pp := _meta_reg_p2(&m0, nil, nil, k, p)
		if method == .DL {
			tau2 = max(0, (m0.rss - (kf - pf)) / m0.trp)
			se = math.sqrt(
				(2 * (kf - pf) + 4 * tau2 * m0.trp + 2 * tau2 * tau2 * pp) / (m0.trp * m0.trp),
			)
		} else {
			tau2 = max(0, (m0.rss - kf) / m0.sw)
			se = math.sqrt(
				(2 * (kf - pf) + 4 * tau2 * m0.trp + 2 * tau2 * tau2 * pp) / (m0.sw * m0.sw),
			)
		}
		return tau2, se, true
	case .HE:
		tau2, se = _meta_reg_he(d) or_return
		return tau2, se, true
	case .SJ:
		cn := _center(d.ys)
		ss: _Sum
		for v in d.ys {dv := _dev(cn, v); _sum_add(&ss, dv * dv)}
		t0 := _sum(ss) / kf
		if t0 == 0 {return 0, 0, true}
		m := _meta_wls(d, t0) or_return
		tau2 = max(0, t0 * m.rss / (kf - pf))
		pvpv := _meta_reg_p2(&m, d.vi, d.vi, k, p)
		pvp := _meta_reg_p2(&m, nil, d.vi, k, p)
		pp := _meta_reg_p2(&m, nil, nil, k, p)
		se = math.sqrt(
			t0 * t0 / ((kf - pf) * (kf - pf)) * (2 * pvpv + 4 * tau2 * pvp + 2 * tau2 * tau2 * pp),
		)
		return tau2, se, true
	case .PM:
		tau2 = _meta_reg_q_root(d, kf - pf)
		m := _meta_wls(d, tau2) or_return
		return tau2, math.sqrt(2 * kf * kf / (kf - pf) / (m.sw * m.sw)), true
	case .ML, .REML:
		reml := method == .REML
		he, _ := _meta_reg_he(d) or_return
		t := he
		vbar := 0.0
		for v in d.vi {vbar += v}
		vbar /= kf
		for _ in 0 ..< 10000 {
			w.TEMP_GUARD()
			m := _meta_wls(d, t) or_return
			adj: f64
			if reml {
				adj = (m.qw - m.trp) / _meta_reg_p2(&m, nil, nil, k, p)
			} else {
				adj = (m.qw - m.sw) / m.sw2
			}
			if t == 0 && adj <= 0 {break}
			for t + adj < 0 {adj /= 2}
			t += adj
			if abs(adj) <= 1e-10 * (t + vbar) {break}
		}
		r := _Meta_Reg_Root{d, 0, reml}
		if _meta_reg_neg_score(&r, 0) >= 0 && t <= 1e-6 * vbar {
			t = 0
		} else {
			h := 1e-6 * (t + vbar)
			for _ in 0 ..< 60 {
				a, b := max(0, t - h), t + h
				fa, fb := _meta_reg_neg_score(&r, a), _meta_reg_neg_score(&r, b)
				if fa < 0 && fb > 0 {
					t = _bracket_root_from(_meta_reg_neg_score, &r, a, b, fa, fb, 0)
					break
				}
				if a == 0 && fa >= 0 && fb > 0 {t = 0; break}
				h *= 4
			}
		}
		if t > 0 && _meta_reg_loglik(d, 0, reml) > _meta_reg_loglik(d, t, reml) {t = 0}
		m := _meta_wls(d, t) or_return
		if reml {
			se = math.sqrt(2 / _meta_reg_p2(&m, nil, nil, k, p))
		} else {
			se = math.sqrt(2 / m.sw2)
		}
		return t, se, true
	}
	return
}

// Hedges' estimator with moderators: the ordinary least-squares residuals
@(private)
_meta_reg_he :: proc(d: ^_Meta_Design) -> (tau2, se: f64, ok: bool) {
	k, p := d.k, d.p
	kf, pf := f64(k), f64(p)
	m := _meta_wls(d, 0, unweighted = true) or_return
	trpv: _Sum
	for i in 0 ..< k {_sum_add(&trpv, d.vi[i] * (1 - m.h[i]))}
	tpv := _sum(trpv)
	tau2 = max(0, (m.rss - tpv) / (kf - pf))
	pvpv := _meta_reg_p2(&m, d.vi, d.vi, k, p)
	se = math.sqrt(
		(2 * pvpv + 4 * tau2 * tpv + 2 * tau2 * tau2 * (kf - pf)) / ((kf - pf) * (kf - pf)),
	)
	return tau2, se, true
}
