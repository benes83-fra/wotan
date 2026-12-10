package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Cox proportional hazards regression (R's coxph, statsmodels' PHReg): the
// hazard of subject i is h0(t) exp(xᵢᵀβ) with an unspecified baseline
// hazard h0, fitted by maximising the partial likelihood with Newton's
// method.

// How events at the same time enter the partial likelihood.
Cox_Ties :: enum {
	Efron, // R's default; closer to the exact likelihood
	Breslow, // statsmodels' default, SAS, Stata
}

// Which covariance of β the standard errors, intervals and Wald test use.
Cox_Variance :: enum {
	Auto, // R's rule: Robust when a cluster is given or a weight is not a whole number, else Model
	Model, // the inverse information
	Robust, // the sandwich (Lin and Wei) from the dfbeta residuals summed per cluster
}

// Options of cox_ph. The zero value uses Efron's ties, one stratum, no
// delayed entry, equal weights and 95% intervals.
Cox_Options :: struct {
	ties:       Cox_Ties,
	strata:     []int, // stratum of each row: own baseline hazard per stratum, common β (nil = one stratum)
	// start of each row's interval (R's Surv(start, stop, event)): row i is
	// at risk on (entry[i], time[i]]. Gives delayed entry (left truncation)
	// and time-varying covariates, one row per interval in which a subject's
	// covariates are constant. nil = at risk from the start.
	entry:      []f64,
	weights:    []f64, // case weights, finite and > 0 (nil = all 1)
	// cluster (subject) of each row for the robust variance: rows of one
	// subject in (start, stop] data, or correlated subjects (nil = each row
	// its own cluster)
	cluster:    []int,
	variance:   Cox_Variance,
	confidence: f64, // level of the intervals (0 = 0.95)
	max_iter:   int, // Newton iterations (0 = 50)
}

// The data of a fit, kept for cox_residuals and cox_zph.
Cox_Data :: struct {
	time:    []f64,
	entry:   []f64, // nil without entry
	weights: []f64, // nil without weights
	event:   []bool,
	strata:  []int, // nil without strata
	x:       [][]f64, // one slice per covariate
	rows:    []int, // cox_ph_from_df: the data frame row of each fitted row (nil from cox_ph)
}

Cox_Result :: struct {
	ties:                Cox_Ties,
	names:               []string,
	params:              []f64, // β, the log hazard ratios
	hazard_ratios:       []f64, // exp(β)
	std_errors:          []f64, // robust when robust is true
	statistics:          []f64, // z = β / se
	p_values:            []f64, // two-sided
	ci_low:              []f64, // interval of β; exp() of it is the interval of the hazard ratio
	ci_high:             []f64,
	cov:                 []f64, // covariance of β, p x p row-major (inverse information, or the robust one)
	robust:              bool, // std_errors, cov, intervals and the Wald test use the robust variance
	model_std_errors:    []f64, // from the inverse information (= std_errors when not robust)
	robust_score_test:   Test_Result, // R's robust score test (NaN when not robust)
	n:                   int, // rows
	events:              int, // rows with an event, not weighted
	log_likelihood:      f64, // log partial likelihood at β
	null_log_likelihood: f64, // at β = 0
	aic:                 f64, // -2 llf + 2 p
	lr_test:             Test_Result, // likelihood ratio against β = 0, df = p
	wald_test:           Test_Result,
	score_test:          Test_Result, // the log-rank test for a single group indicator
	concordance:         f64, // Harrell's C as in R: share of comparable pairs ordered by the risk score
	iterations:          int,
	converged:           bool,
	// Breslow's estimate of the baseline cumulative hazard H0(t) at x = 0,
	// a step function per stratum: rows sorted by stratum, then time
	baseline_time:       []f64,
	baseline_cumhaz:     []f64,
	baseline_stratum:    []int, // stratum label of each row (0 without strata)
	strata:              []int, // the stratum labels in increasing order ({0} without strata)
	data:                Cox_Data,
}

// Fits a Cox model of the survival times on the columns x[j] (one slice per
// covariate, no intercept) named names[j]. Returns ok = false for invalid
// input: lengths that differ, non-finite values, an entry not below its
// time, a weight not above 0, no events, collinear columns. A fit whose
// coefficients run off to infinity (a covariate that
// separates events from non-events) returns ok = true with converged =
// false, the last iterate and NaN standard errors.
//
//     res, _ := stats.cox_ph(weeks, relapsed, {placebo, log_wbc}, {"placebo", "log_wbc"})
//     defer stats.cox_destroy(&res)
//     fmt.println(stats.cox_summary(&res, context.temp_allocator))
cox_ph :: proc(
	time: []f64,
	event: []bool,
	x: [][]f64,
	names: []string,
	options := Cox_Options{},
	allocator := context.allocator,
) -> (
	res: Cox_Result,
	ok: bool,
) {
	n := len(time)
	p := len(x)
	if n == 0 ||
	   p == 0 ||
	   len(event) != n ||
	   len(names) != p ||
	   !_all_finite(time) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	if options.strata != nil && len(options.strata) != n {return {}, false}
	if options.entry != nil {
		if len(options.entry) != n {return {}, false}
		for e, i in options.entry {if !(e < time[i]) || math.is_inf(e) {return {}, false}}
	}
	if options.weights != nil {
		if len(options.weights) != n {return {}, false}
		for v in options.weights {if !(v > 0) || math.is_inf(v) {return {}, false}}
	}
	if options.cluster != nil && len(options.cluster) != n {return {}, false}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	m := _cox_model(time, event, x, options)
	if m.events == 0 {return {}, false}
	beta := make([]f64, p, ta)
	ev := _cox_eval(&m, beta)
	llf0 := ev.llf
	// score test at β = 0
	score, rank0 := _quad_form_inv(ev.info, ev.score, p)
	if rank0 < p {return {}, false} 	// collinear or constant columns
	max_iter := options.max_iter if options.max_iter > 0 else 50
	converged := false
	small := false
	stall := 0
	it := 0
	step := make([]f64, p, ta)
	trial := make([]f64, p, ta)
	for it < max_iter {
		it += 1
		if !_spd_solve(ev.info, ev.score, step, p) {break}
		size := 0.0
		for j in 0 ..< p {size = max(size, abs(step[j]) / (1 + abs(beta[j])))}
		// halve the step while the likelihood does not increase
		nev: _Cox_Eval
		accepted := false
		for h in 0 ..< 30 {
			for j in 0 ..< p {trial[j] = beta[j] + step[j]}
			nev = _cox_eval(&m, trial)
			if nev.llf >= ev.llf - 1e-13 * abs(ev.llf) {accepted = true; break}
			for j in 0 ..< p {step[j] /= 2}
		}
		if !accepted {break}
		gain := nev.llf - ev.llf
		copy(beta, trial)
		ev = nev
		if small {converged = true; break} 	// one Newton step after a tiny one
		small = size <= 1e-8
		// a likelihood that no longer increases while β keeps moving: infinite β
		if gain <= 1e-15 * abs(ev.llf) && !small {
			stall += 1
			if stall >= 3 {break}
		} else {stall = 0}
	}

	res.ties = options.ties
	res.n = n
	res.events = m.events
	res.iterations = it
	res.converged = converged
	res.log_likelihood = ev.llf
	res.null_log_likelihood = llf0
	res.aic = -2 * ev.llf + 2 * f64(p)
	res.names = make([]string, p, allocator)
	for s, j in names {res.names[j] = strings.clone(s, allocator)}
	res.params = slice.clone(beta, allocator)
	res.hazard_ratios = make([]f64, p, allocator)
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	res.cov = make([]f64, p * p, allocator)
	res.model_std_errors = make([]f64, p, allocator)
	inv_ok := converged && _spd_inverse(ev.info, res.cov, p)
	if !inv_ok {for &v in res.cov {v = math.nan_f64()}}
	for j in 0 ..< p {res.model_std_errors[j] = math.sqrt(res.cov[j * p + j])}
	df := f64(p)
	switch options.variance {
	case .Auto:
		res.robust = options.cluster != nil
		for v in options.weights {if v != math.floor(v) {res.robust = true}}
	case .Model:
	case .Robust:
		res.robust = true
	}
	nan := math.nan_f64()
	res.robust_score_test = {
		statistic = nan,
		p_value   = nan,
	}
	if res.robust {
		if inv_ok {
			_cox_robust(&m, beta, options.cluster, res.cov, &res.robust_score_test)
		} else {for &v in res.cov {v = nan}}
		res.robust_score_test.df = df
	}
	zc := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< p {
		b := beta[j]
		se := math.sqrt(res.cov[j * p + j])
		res.hazard_ratios[j] = math.exp(b)
		res.std_errors[j] = se
		res.statistics[j] = b / se
		res.p_values[j] = _p_normal(b / se, .Two_Sided) if !math.is_nan(se) else math.nan_f64()
		res.ci_low[j] = b - zc * se
		res.ci_high[j] = b + zc * se
	}
	res.lr_test = {
		statistic = 2 * (ev.llf - llf0),
		df        = df,
	}
	res.lr_test.p_value = chi_squared_sf(Chi_Squared{df}, res.lr_test.statistic)
	wald := math.nan_f64()
	if inv_ok && !res.robust {
		wald = 0
		for j in 0 ..< p {for k in 0 ..< p {wald += beta[j] * ev.info[j * p + k] * beta[k]}}
	} else if inv_ok && !math.is_nan(res.cov[0]) {
		wald, _ = _quad_form_inv(res.cov, beta, p) // β' V⁻¹ β with the robust V
	}
	res.wald_test = {
		statistic = wald,
		df        = df,
		p_value   = chi_squared_sf(Chi_Squared{df}, wald),
	}
	res.score_test = {
		statistic = score,
		df        = df,
		p_value   = chi_squared_sf(Chi_Squared{df}, score),
	}
	res.concordance = _cox_concordance(&m, beta)
	_cox_baseline(&m, beta, &res, allocator)
	res.data = {
		time    = slice.clone(time, allocator),
		event   = slice.clone(event, allocator),
		x       = make([][]f64, p, allocator),
		entry   = slice.clone(options.entry, allocator) if options.entry != nil else nil,
		weights = slice.clone(options.weights, allocator) if options.weights != nil else nil,
		strata  = slice.clone(options.strata, allocator) if options.strata != nil else nil,
	}
	for c, j in x {res.data.x[j] = slice.clone(c, allocator)}
	return res, true
}

// the options a fit was made with, rebuilt from its data
@(private)
_cox_fit_options :: proc(r: ^Cox_Result) -> Cox_Options {
	return {ties = r.ties, strata = r.data.strata, entry = r.data.entry, weights = r.data.weights}
}

cox_destroy :: proc(r: ^Cox_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.hazard_ratios, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.baseline_time, allocator)
	delete(r.baseline_cumhaz, allocator)
	delete(r.baseline_stratum, allocator)
	delete(r.strata, allocator)
	delete(r.model_std_errors, allocator)
	d := &r.data
	delete(d.time, allocator)
	delete(d.entry, allocator)
	delete(d.weights, allocator)
	delete(d.event, allocator)
	delete(d.strata, allocator)
	for c in d.x {delete(c, allocator)}
	delete(d.x, allocator)
	delete(d.rows, allocator)
	r^ = {}
}

// cox_ph on DataFrame columns. time is numeric, event Bool or numeric
// (nonzero = event). Int, Float and Bool covariates enter as numbers; a
// String covariate with L labels enters as L - 1 indicator columns named
// "name[T.label]" against its first label in sorted order. strata names an
// optional Int, Bool or String column (its labels are numbered in sorted
// order); entry and weights name optional numeric columns; cluster an
// optional Int, Bool or String column of subject ids for the robust
// variance. The data frame columns take the place of options.strata,
// options.entry, options.weights and options.cluster, which are ignored. Rows with a null in any column used
// are left out.
//
//     // time-varying covariates: one row per (start, stop] interval
//     res, _ := stats.cox_ph_from_df(&df, "stop", "event", {"transplant", "age"}, entry = "start")
cox_ph_from_df :: proc(
	df: ^w.DataFrame,
	time, event: string,
	covariates: []string,
	options := Cox_Options{},
	strata := "",
	entry := "",
	weights := "",
	cluster := "",
	allocator := context.allocator,
) -> (
	res: Cox_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	t, ev, keep := _surv_columns(df, time, event) or_return
	nrow := len(t)
	scodes, ccodes: []int
	if strata != "" {
		scodes, _ = _group_codes(df, strata, ta) or_return
		for i in 0 ..< nrow {if scodes[i] < 0 {keep[i] = false}}
	}
	if cluster != "" {
		ccodes, _ = _group_codes(df, cluster, ta) or_return
		for i in 0 ..< nrow {if ccodes[i] < 0 {keep[i] = false}}
	}
	extra := [2]string{entry, weights}
	evals: [2][]f64
	for name, e in extra {
		if name == "" {continue}
		c := _numeric_column(df, name) or_return
		evals[e] = make([]f64, nrow, ta)
		for i in 0 ..< nrow {
			v, null := w.column_at_numeric(c, i)
			evals[e][i] = v
			if null {keep[i] = false}
		}
	}
	covs := _df_covariates(df, covariates, keep) or_return
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	tt := make([]f64, nr, ta)
	ee := make([]bool, nr, ta)
	for r, i in rows {tt[i], ee[i] = t[r], ev[r]}
	cols, names := _df_design(covs, covariates, rows[:])
	opts := options
	opts.strata, opts.entry, opts.weights, opts.cluster = nil, nil, nil, nil
	if scodes != nil {
		s := make([]int, nr, ta)
		for r, i in rows {s[i] = scodes[r]}
		opts.strata = s
	}
	if ccodes != nil {
		s := make([]int, nr, ta)
		for r, i in rows {s[i] = ccodes[r]}
		opts.cluster = s
	}
	for v, e in evals {
		if v == nil {continue}
		s := make([]f64, nr, ta)
		for r, i in rows {s[i] = v[r]}
		if e == 0 {opts.entry = s} else {opts.weights = s}
	}
	res = cox_ph(tt, ee, cols, names, opts, allocator) or_return
	res.data.rows = slice.clone(rows[:], allocator)
	return res, true
}

// Relative risks exp(xᵀβ) of new subjects, x[j] holding covariate j as in
// the fit; the hazard of a subject is h0(t) times its relative risk.
cox_predict :: proc(
	r: ^Cox_Result,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	risk: []f64,
	ok: bool,
) {
	p := len(r.params)
	if len(x) != p || p == 0 {return nil, false}
	n := len(x[0])
	for c in x {if len(c) != n {return nil, false}}
	risk = make([]f64, n, allocator)
	for i in 0 ..< n {
		eta := 0.0
		for c, j in x {eta += r.params[j] * c[i]}
		risk[i] = math.exp(eta)
	}
	return risk, true
}

// Survival probability S(t | x) = exp(-H0(t) exp(xᵀβ)) of a subject with
// covariates x (one value per covariate) in the given stratum, from
// Breslow's baseline. 1 before the first event time of the stratum; NaN for
// an unknown stratum or a wrong number of covariates.
cox_survival :: proc(r: ^Cox_Result, x: []f64, t: f64, stratum := 0) -> f64 {
	if len(x) != len(r.params) || math.is_nan(t) {return math.nan_f64()}
	eta := 0.0
	for v, j in x {eta += r.params[j] * v}
	h := 0.0
	found := false
	for s, i in r.baseline_stratum {
		if s != stratum {continue}
		found = true
		if r.baseline_time[i] > t {break}
		h = r.baseline_cumhaz[i]
	}
	if !found {
		if !slice.contains(r.strata, stratum) {return math.nan_f64()}
	}
	return math.exp(-h * math.exp(eta))
}

// A summary table in the style of R's summary.coxph.
cox_summary :: proc(r: ^Cox_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	fmt.sbprintf(
		&b,
		"Cox proportional hazards model (%s ties)\nObservations: %d    Events: %d\n",
		"Efron" if r.ties == .Efron else "Breslow",
		r.n,
		r.events,
	)
	fmt.sbprintf(
		&b,
		"Log partial likelihood: %.6g    Null: %.6g    AIC: %.6g    Concordance: %.4f\n",
		r.log_likelihood,
		r.null_log_likelihood,
		r.aic,
		r.concordance,
	)
	fmt.sbprintf(&b, "Iterations: %d%s\n", r.iterations, "" if r.converged else " (NOT CONVERGED)")
	wn := 9
	for s in r.names {wn = max(wn, len(s))}
	// with the robust variance, the model standard error is shown next to it (R)
	fmt.sbprintf(&b, "%*s %11s %11s %11s", wn, "", "coef", "exp(coef)", "std err")
	if r.robust {fmt.sbprintf(&b, " %11s", "robust se")}
	fmt.sbprintf(&b, " %9s %9s %11s %11s\n", "z", "P>|z|", "[lower", "upper]")
	for s, j in r.names {
		se := r.model_std_errors[j] if r.robust else r.std_errors[j]
		fmt.sbprintf(&b, "%-*s %11.4g %11.4g %11.4g", wn, s, r.params[j], r.hazard_ratios[j], se)
		if r.robust {fmt.sbprintf(&b, " %11.4g", r.std_errors[j])}
		fmt.sbprintf(
			&b,
			" %9.3f %9.3g %11.4g %11.4g\n",
			r.statistics[j],
			r.p_values[j],
			r.ci_low[j],
			r.ci_high[j],
		)
	}
	tests := [4]Test_Result{r.lr_test, r.wald_test, r.score_test, r.robust_score_test}
	tn := [4]string{"Likelihood ratio", "Wald", "Score (log-rank)", "Robust score"}
	for t, i in tests {
		if i == 3 && !r.robust {break}
		fmt.sbprintf(&b, "%-18s %10.4g on %v df, p = %.4g\n", tn[i], t.statistic, t.df, t.p_value)
	}
	return strings.to_string(b)
}

// Harrell's concordance index of any risk scores, e.g. the linear predictor
// of a Cox model on patients it was not fitted to (external validation): an
// event at time t is compared with every subject at risk at t that has a
// later time or is censored at t; the pair is concordant when the event has
// the higher score, and counts one half when the scores are equal. A higher
// score means a higher risk, as R's concordance(fit, newdata = ...) and
// Cox_Result.concordance. options.entry, options.strata and options.weights
// act as in cox_ph (pairs are formed within strata and weigh the product of
// the weights); the other fields are ignored. 0.5 is no better than chance.
// Returns ok = false for different lengths, non-finite values, an entry not
// below its time, a weight not above 0, or no comparable pair.
//
//     lp := ...                       // xᵀβ of the new patients
//     c, _ := stats.concordance_index(years, died, lp)
concordance_index :: proc(
	time: []f64,
	event: []bool,
	risk: []f64,
	options := Cox_Options{},
) -> (
	c: f64,
	ok: bool,
) {
	n := len(time)
	if n == 0 ||
	   len(event) != n ||
	   len(risk) != n ||
	   !_all_finite(time) ||
	   !_all_finite(risk) {return}
	if options.entry != nil {
		if len(options.entry) != n {return}
		for e, i in options.entry {if !(e < time[i]) || math.is_inf(e) {return}}
	}
	if options.strata != nil && len(options.strata) != n {return}
	if options.weights != nil {
		if len(options.weights) != n {return}
		for v in options.weights {if !(v > 0) || math.is_inf(v) {return}}
	}
	w.TEMP_GUARD()
	opts := Cox_Options {
		entry   = options.entry,
		strata  = options.strata,
		weights = options.weights,
	}
	m := _cox_model(time, event, {risk}, opts)
	m.xc[0] = risk // the scores themselves: centring could merge close values
	c = _cox_concordance(&m, {1})
	return c, !math.is_nan(c)
}

// ---------------------------------------------------------------------------

// rows sorted by stratum and time, covariates centred at their means
@(private)
_Cox_Model :: struct {
	n, p:      int,
	ord:       []int, // by stratum, then time decreasing
	ord_entry: []int, // by stratum, then entry decreasing (nil without entry)
	time:      []f64,
	entry:     []f64, // nil = at risk from the start
	wt:        []f64, // case weights (all 1 without weights)
	event:     []bool,
	stratum:   []int,
	xc:        [][]f64, // centred covariates
	mean:      []f64,
	events:    int,
	ties:      Cox_Ties,
}

@(private)
_cox_model :: proc(time: []f64, event: []bool, x: [][]f64, options: Cox_Options) -> _Cox_Model {
	ta := context.temp_allocator
	n, p := len(time), len(x)
	m := _Cox_Model {
		n       = n,
		p       = p,
		time    = time,
		entry   = options.entry,
		wt      = options.weights,
		event   = event,
		stratum = options.strata if options.strata != nil else make([]int, n, ta),
		xc      = make([][]f64, p, ta),
		mean    = make([]f64, p, ta),
		ord     = make([]int, n, ta),
		ties    = options.ties,
	}
	if m.wt == nil {
		m.wt = make([]f64, n, ta)
		slice.fill(m.wt, 1)
	}
	for j in 0 ..< p {
		cn := _center(x[j])
		m.mean[j] = cn.c + cn.m
		m.xc[j] = make([]f64, n, ta)
		for v, i in x[j] {m.xc[j][i] = _dev(cn, v)}
	}
	for e in event {if e {m.events += 1}}
	for i in 0 ..< n {m.ord[i] = i}
	context.user_ptr = &m
	slice.sort_by(m.ord, proc(a, b: int) -> bool {
		c := (^_Cox_Model)(context.user_ptr)
		if c.stratum[a] != c.stratum[b] {return c.stratum[a] < c.stratum[b]}
		if c.time[a] != c.time[b] {return c.time[a] > c.time[b]}
		return a < b
	})
	if m.entry != nil {
		m.ord_entry = make([]int, n, ta)
		for i in 0 ..< n {m.ord_entry[i] = i}
		slice.sort_by(m.ord_entry, proc(a, b: int) -> bool {
			c := (^_Cox_Model)(context.user_ptr)
			if c.stratum[a] != c.stratum[b] {return c.stratum[a] < c.stratum[b]}
			if c.entry[a] != c.entry[b] {return c.entry[a] > c.entry[b]}
			return a < b
		})
	}
	return m
}

// One distinct time of a stratum in the backward sweep over the risk sets.
// After adding the rows `add` and removing the rows `remove`, the risk set
// is the rows of the stratum with entry < time <= their time.
@(private)
_Cox_Step :: struct {
	stratum:     int,
	new_stratum: bool, // first time of a stratum: the risk set starts empty
	time:        f64,
	add:         []int, // rows whose time is this time
	remove:      []int, // rows entering at or after this time (all added before)
}

@(private)
_Cox_Sweep :: struct {
	m:       ^_Cox_Model,
	k, q:    int, // positions in ord and ord_entry
	st:      int,
	started: bool,
}

@(private)
_cox_next :: proc(s: ^_Cox_Sweep) -> (step: _Cox_Step, ok: bool) {
	m := s.m
	if s.k >= m.n {return {}, false}
	st := m.stratum[m.ord[s.k]]
	step.new_stratum = !s.started || st != s.st
	s.started, s.st = true, st
	if step.new_stratum && m.entry != nil {
		for s.q < m.n && m.stratum[m.ord_entry[s.q]] < st {s.q += 1}
	}
	t := m.time[m.ord[s.k]]
	e := s.k
	for e < m.n && m.stratum[m.ord[e]] == st && m.time[m.ord[e]] == t {e += 1}
	step.add = m.ord[s.k:e]
	s.k = e
	if m.entry != nil {
		q := s.q
		for q < m.n && m.stratum[m.ord_entry[q]] == st && m.entry[m.ord_entry[q]] >= t {q += 1}
		step.remove = m.ord_entry[s.q:q]
		s.q = q
	}
	step.stratum, step.time = st, t
	return step, true
}

@(private)
_Cox_Eval :: struct {
	llf:   f64,
	score: []f64,
	info:  []f64, // p x p
}

// adds (sign = 1) or removes (sign = -1) row i with weighted risk r to the
// risk-set sums Σ r, Σ r x and Σ r x xᵀ (lower triangle)
@(private)
_cox_risk_update :: proc(m: ^_Cox_Model, s0: ^_Sum, s1, s2: []_Sum, i: int, r: f64) {
	p := m.p
	_sum_add(s0, r)
	for j in 0 ..< p {
		rx := r * m.xc[j][i]
		_sum_add(&s1[j], rx)
		for l in 0 ..= j {_sum_add(&s2[j * p + l], rx * m.xc[l][i])}
	}
}

// log partial likelihood, score and information at β (centred covariates).
// Efron: the d tied events at a time enter d terms whose risk sets lose
// l/d of the events' risk, l = 0 .. d-1, each with the events' mean weight;
// Breslow: one term with the events' total weight (R's coxph).
@(private)
_cox_eval :: proc(m: ^_Cox_Model, beta: []f64) -> (ev: _Cox_Eval) {
	ta := context.temp_allocator
	n, p := m.n, m.p
	ev.score = make([]f64, p, ta)
	ev.info = make([]f64, p * p, ta)
	eta := make([]f64, n, ta)
	r := make([]f64, n, ta)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
		eta[i] = e
		r[i] = m.wt[i] * math.exp(e)
	}
	s0: _Sum
	s1 := make([]_Sum, p, ta)
	s2 := make([]_Sum, p * p, ta)
	b1 := make([]f64, p, ta)
	b2 := make([]f64, p * p, ta)
	t1 := make([]f64, p, ta)
	t2 := make([]f64, p * p, ta)
	mu := make([]f64, p, ta)
	llf: _Sum
	sc := make([]_Sum, p, ta)
	inf := make([]_Sum, p * p, ta)
	sw := _Cox_Sweep {
		m = m,
	}
	for step in _cox_next(&sw) {
		if step.new_stratum {
			s0 = {}
			slice.zero(s1)
			slice.zero(s2)
		}
		t0, dw := 0.0, 0.0
		slice.zero(t1)
		slice.zero(t2)
		d := 0
		for i in step.add {
			ri := r[i]
			_cox_risk_update(m, &s0, s1, s2, i, ri)
			if !m.event[i] {continue}
			wi := m.wt[i]
			d += 1
			dw += wi
			t0 += ri
			_sum_add(&llf, wi * eta[i])
			for j in 0 ..< p {
				xj := m.xc[j][i]
				t1[j] += ri * xj
				_sum_add(&sc[j], wi * xj)
				for l in 0 ..= j {t2[j * p + l] += ri * xj * m.xc[l][i]}
			}
		}
		for i in step.remove {_cox_risk_update(m, &s0, s1, s2, i, -r[i])}
		if d == 0 {continue}
		a0full := _sum(s0)
		for j in 0 ..< p {
			b1[j] = _sum(s1[j])
			for l in 0 ..= j {b2[j * p + l] = _sum(s2[j * p + l])}
		}
		nl := d if m.ties == .Efron else 1
		c := dw / f64(d) if m.ties == .Efron else dw
		for l in 0 ..< nl {
			a := f64(l) / f64(d) if m.ties == .Efron else 0
			a0 := a0full - a * t0
			_sum_add(&llf, -c * math.ln(a0))
			for j in 0 ..< p {
				mu[j] = (b1[j] - a * t1[j]) / a0
				_sum_add(&sc[j], -c * mu[j])
			}
			for j in 0 ..< p {
				for q in 0 ..= j {
					a2 := b2[j * p + q] - a * t2[j * p + q]
					_sum_add(&inf[j * p + q], c * (a2 / a0 - mu[j] * mu[q]))
				}
			}
		}
	}
	ev.llf = _sum(llf)
	for j in 0 ..< p {
		ev.score[j] = _sum(sc[j])
		for q in 0 ..= j {
			v := _sum(inf[j * p + q])
			ev.info[j * p + q] = v
			ev.info[q * p + j] = v
		}
	}
	return ev
}

// Harrell's C as R's concordance for coxph: an event at time t is compared
// with every row of its stratum at risk at t that has a later time or is
// censored at t (a censoring at t outlives an event at t); a pair counts
// as concordant when the event has the higher risk score, as tied (1/2)
// when the scores are equal; a pair carries the product of the weights.
// O(n log n) with a Fenwick tree of weights over the ranks of the scores.
@(private)
_cox_concordance :: proc(m: ^_Cox_Model, beta: []f64) -> f64 {
	ta := context.temp_allocator
	n, p := m.n, m.p
	score := make([]f64, n, ta)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
		score[i] = e
	}
	// ranks of the scores, equal scores sharing one
	srt := _sorted(score)
	uniq := slice.unique(srt)
	nr := len(uniq)
	rank := make([]int, n, ta)
	for i in 0 ..< n {rank[i], _ = slice.binary_search(uniq, score[i])}
	tree := make([]f64, nr + 1, ta)
	conc, disc, tied: f64
	sw := _Cox_Sweep {
		m = m,
	}
	for step in _cox_next(&sw) {
		if step.new_stratum {slice.zero(tree)}
		// censorings at this time join before the events are compared
		for i in step.add {if !m.event[i] {_fen_add(tree, rank[i], m.wt[i])}}
		for i in step.remove {_fen_add(tree, rank[i], -m.wt[i])}
		total := _fen_sum(tree, nr)
		for i in step.add {
			if !m.event[i] {continue}
			wi := m.wt[i]
			below := _fen_sum(tree, rank[i]) // at risk with a lower score
			upto := _fen_sum(tree, rank[i] + 1)
			conc += wi * below
			tied += wi * (upto - below)
			disc += wi * (total - upto)
		}
		for i in step.add {if m.event[i] {_fen_add(tree, rank[i], m.wt[i])}}
	}
	return (conc + tied / 2) / (conc + disc + tied)
}

// sum of the weights at the first r ranks
@(private)
_fen_sum :: proc(tree: []f64, r: int) -> f64 {
	s := 0.0
	for i := r; i > 0; i -= i & -i {s += tree[i]}
	return s
}

@(private)
_fen_add :: proc(tree: []f64, r: int, v: f64) {
	for i := r + 1; i < len(tree); i += i & -i {tree[i] += v}
}

// Breslow's baseline cumulative hazard at x = 0 per stratum:
// H0(t) = Σ over event times s <= t of (weight of the events at s) /
// Σ_{risk set at s} w exp(xᵀβ)
@(private)
_cox_baseline :: proc(
	m: ^_Cox_Model,
	beta: []f64,
	res: ^Cox_Result,
	allocator := context.allocator,
) {
	ta := context.temp_allocator
	n, p := m.n, m.p
	shift := 0.0 // x̄ᵀβ: exp(xᵀβ) = exp(xcᵀβ) exp(shift)
	for j in 0 ..< p {shift += m.mean[j] * beta[j]}
	r := make([]f64, n, ta)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
		r[i] = m.wt[i] * math.exp(e)
	}
	times := make([dynamic]f64, 0, ta)
	haz := make([dynamic]f64, 0, ta)
	strs := make([dynamic]int, 0, ta)
	labels := make([dynamic]int, 0, ta)
	// times decreasing within a stratum: reverse and accumulate at its end
	finish := proc(times, haz: []f64) {
		slice.reverse(times)
		slice.reverse(haz)
		acc: _Sum
		for &h in haz {
			_sum_add(&acc, h)
			h = _sum(acc)
		}
	}
	first := 0
	s0: _Sum
	sw := _Cox_Sweep {
		m = m,
	}
	for step in _cox_next(&sw) {
		if step.new_stratum {
			finish(times[first:], haz[first:])
			first = len(times)
			s0 = {}
			append(&labels, step.stratum)
		}
		dw := 0.0
		for i in step.add {
			_sum_add(&s0, r[i])
			if m.event[i] {dw += m.wt[i]}
		}
		for i in step.remove {_sum_add(&s0, -r[i])}
		if dw > 0 {
			append(&times, step.time)
			append(&haz, dw / _sum(s0) * math.exp(-shift))
			append(&strs, step.stratum)
		}
	}
	finish(times[first:], haz[first:])
	res.baseline_time = slice.clone(times[:], allocator)
	res.baseline_cumhaz = slice.clone(haz[:], allocator)
	res.baseline_stratum = slice.clone(strs[:], allocator)
	res.strata = slice.clone(labels[:], allocator)
}
