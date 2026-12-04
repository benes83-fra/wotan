package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Competing risks (R's cmprsk): each subject fails from one of several
// causes or is censored. The cumulative incidence F_k(t) = P(T <= t, cause
// k) replaces 1 - S(t); Gray's test compares it between groups, and the
// Fine-Gray model regresses its subdistribution hazard on covariates.
//
// Causes are integer codes per subject: 0 = censored, any other value = the
// cause of failure.

// Options of cumulative_incidence. The zero value gives one curve per
// cause and no test.
Cif_Options :: struct {
	group:  []int, // group of each subject: a curve per group and cause, and Gray's test per cause (nil = one group)
	strata: []int, // strata of Gray's test: the test sums the per-stratum comparisons (nil = one stratum)
	rho:    f64, // Gray's weight (1 - F(t-))^rho of the test (0 = cmprsk's default)
}

// The cumulative incidence of one cause in one group: a step function that
// jumps at the times of that cause.
Cif_Curve :: struct {
	group:     int,
	cause:     int,
	time:      []f64, // the times of this cause in the group, increasing
	estimate:  []f64, // F(t) at each time (Aalen-Johansen)
	variance:  []f64, // cmprsk's variance of F(t) (Gray's asymptotic variance)
	n:         int, // subjects in the group
	events:    int, // failures from this cause in the group
	last_time: f64, // the largest time in the group: the curve is unknown after it
}

Gray_Test :: struct {
	cause:      int,
	using test: Test_Result, // chi-squared with df = groups - 1
}

Cif_Result :: struct {
	causes: []int, // the causes in increasing order
	groups: []int, // the group labels in increasing order ({0} without groups)
	curves: []Cif_Curve, // by cause, then group
	tests:  []Gray_Test, // Gray's test per cause; nil with one group
}

// Cumulative incidence functions of every cause (R's cmprsk::cuminc), per
// group with options.group, and Gray's test of equal curves per cause when
// there are several groups. Returns ok = false when the lengths differ, a
// time is not finite, or no subject failed.
//
//     ci, _ := stats.cumulative_incidence(months, cause, {group = treatment})
//     defer stats.cif_destroy(&ci)
//     for t in ci.tests {fmt.println(t.cause, t.statistic, t.p_value)}
//     est, v := stats.cif_at(&ci.curves[0], 24)
cumulative_incidence :: proc(
	time: []f64,
	cause: []int,
	options := Cif_Options{},
	allocator := context.allocator,
) -> (
	res: Cif_Result,
	ok: bool,
) {
	n := len(time)
	if n == 0 || len(cause) != n || !_all_finite(time) {return {}, false}
	if options.group != nil && len(options.group) != n {return {}, false}
	if options.strata != nil && len(options.strata) != n {return {}, false}
	if math.is_nan(options.rho) || math.is_inf(options.rho) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	group := options.group if options.group != nil else make([]int, n, ta)
	causes := make([dynamic]int, 0, ta)
	for c in cause {if c != 0 {append(&causes, c)}}
	if len(causes) == 0 {return {}, false}
	slice.sort(causes[:])
	ucause := slice.unique(causes[:])
	groups := _int_labels(group, ta)
	ord := _order(time)
	res.causes = slice.clone(ucause, allocator)
	res.groups = slice.clone(groups, allocator)
	res.curves = make([]Cif_Curve, len(ucause) * len(groups), allocator)
	gt := make([]f64, n, ta)
	gc := make([]int, n, ta)
	for k, ki in ucause {
		for g, gi in groups {
			m := 0
			for i in ord {
				if group[i] != g {continue}
				gt[m] = time[i]
				gc[m] = 0 if cause[i] == 0 else (1 if cause[i] == k else 2)
				m += 1
			}
			res.curves[ki * len(groups) + gi] = _cif_curve(gt[:m], gc[:m], g, k, allocator)
		}
	}
	if len(groups) > 1 {
		strata := options.strata if options.strata != nil else make([]int, n, ta)
		res.tests = make([]Gray_Test, len(ucause), allocator)
		gcode := make([]int, n, ta)
		for i in 0 ..< n {gcode[i], _ = slice.binary_search(groups, group[i])}
		for k, ki in ucause {
			code := make([]int, n, ta)
			for i in 0 ..< n {code[i] = 0 if cause[i] == 0 else (1 if cause[i] == k else 2)}
			res.tests[ki] = {
				cause = k,
				test  = _gray_test(time, code, gcode, len(groups), strata, options.rho),
			}
		}
	}
	return res, true
}

cif_destroy :: proc(r: ^Cif_Result, allocator := context.allocator) {
	for &c in r.curves {
		delete(c.time, allocator)
		delete(c.estimate, allocator)
		delete(c.variance, allocator)
	}
	delete(r.curves, allocator)
	delete(r.tests, allocator)
	delete(r.causes, allocator)
	delete(r.groups, allocator)
	r^ = {}
}

// The estimate and variance of a curve at time t: 0 before its first time,
// the value of the last time <= t, NaN after the group's last time.
cif_at :: proc(c: ^Cif_Curve, t: f64) -> (estimate, variance: f64) {
	if math.is_nan(t) || t > c.last_time {return math.nan_f64(), math.nan_f64()}
	lo, hi := 0, len(c.time) // rows with time <= t
	for lo < hi {
		mid := (lo + hi) / 2
		if c.time[mid] <= t {lo = mid + 1} else {hi = mid}
	}
	if lo == 0 {return 0, 0}
	return c.estimate[lo - 1], c.variance[lo - 1]
}

// cumulative_incidence on DataFrame columns: time numeric, cause Int or
// Float with whole-number codes (0 = censored); group and strata name
// optional Int, Bool or String columns, numbered in sorted label order (the
// labels are in group_labels). Rows with a null in any column used are left
// out.
cumulative_incidence_from_df :: proc(
	df: ^w.DataFrame,
	time, cause: string,
	group := "",
	strata := "",
	rho := 0.0,
	allocator := context.allocator,
) -> (
	res: Cif_Result,
	group_labels: []string,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	t, c, keep := _cause_columns(df, time, cause) or_return
	nrow := len(t)
	gcodes, scodes: []int
	glabels: []string
	if group != "" {
		gcodes, glabels = _group_codes(df, group, ta) or_return
		for i in 0 ..< nrow {if gcodes[i] < 0 {keep[i] = false}}
	}
	if strata != "" {
		scodes, _ = _group_codes(df, strata, ta) or_return
		for i in 0 ..< nrow {if scodes[i] < 0 {keep[i] = false}}
	}
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	tt := make([]f64, nr, ta)
	cc := make([]int, nr, ta)
	for r, i in rows {tt[i], cc[i] = t[r], c[r]}
	opts := Cif_Options {
		rho = rho,
	}
	pick :: proc(codes: []int, rows: []int) -> []int {
		if codes == nil {return nil}
		s := make([]int, len(rows), context.temp_allocator)
		for r, i in rows {s[i] = codes[r]}
		return s
	}
	opts.group = pick(gcodes, rows[:])
	opts.strata = pick(scodes, rows[:])
	res = cumulative_incidence(tt, cc, opts, allocator) or_return
	if glabels != nil {
		group_labels = make([]string, len(res.groups), allocator)
		for g, i in res.groups {group_labels[i] = strings.clone(glabels[g], allocator)}
	}
	return res, group_labels, true
}

// ---------------------------------------------------------------------------
// Fine-Gray regression

// Options of fine_gray. The zero value models cause 1 with 95% intervals.
Fine_Gray_Options :: struct {
	cause:      int, // the cause of interest (0 = 1); every other nonzero code is a competing cause
	confidence: f64, // level of the intervals (0 = 0.95)
	max_iter:   int, // Newton iterations (0 = 50)
}

Fine_Gray_Result :: struct {
	cause:               int,
	names:               []string,
	params:              []f64, // β, the log subdistribution hazard ratios
	hazard_ratios:       []f64, // exp(β)
	std_errors:          []f64, // from the sandwich variance (cmprsk's)
	statistics:          []f64, // z = β / se
	p_values:            []f64, // two-sided
	ci_low:              []f64, // interval of β
	ci_high:             []f64,
	cov:                 []f64, // sandwich covariance of β, p x p row-major
	model_std_errors:    []f64, // from the inverse information alone (cmprsk's invinf)
	n:                   int,
	events:              int, // failures from the cause of interest
	competing:           int, // failures from other causes
	log_likelihood:      f64, // log pseudo partial likelihood at β
	null_log_likelihood: f64, // at β = 0
	wald_test:           Test_Result, // β' cov⁻¹ β, df = p
	iterations:          int,
	converged:           bool,
	// the cumulative subdistribution hazard at x = 0 (Breslow), at the
	// times of the cause of interest: F(t | x) = 1 - exp(-exp(xᵀβ) H0(t))
	baseline_time:       []f64,
	baseline_cumhaz:     []f64,
}

// Fits the Fine-Gray proportional subdistribution hazards model (R's
// cmprsk::crr with one censoring group): subjects that failed from a
// competing cause stay in the risk sets with weight G(t-)/G(T-), G the
// Kaplan-Meier estimate of the censoring distribution; ties by Breslow.
// The standard errors are cmprsk's sandwich, which includes the variation
// from estimating G. Returns ok = false for invalid input: lengths that
// differ, non-finite values, no failure from the cause, collinear columns.
//
//     fg, _ := stats.fine_gray(months, cause, {age, treated}, {"age", "treated"}, {cause = 1})
//     defer stats.fine_gray_destroy(&fg)
//     fmt.println(fg.hazard_ratios, fg.p_values)
//     fmt.println(stats.fine_gray_cif(&fg, {60, 1}, 24))
fine_gray :: proc(
	time: []f64,
	cause: []int,
	x: [][]f64,
	names: []string,
	options := Fine_Gray_Options{},
	allocator := context.allocator,
) -> (
	res: Fine_Gray_Result,
	ok: bool,
) {
	n, p := len(time), len(x)
	if n == 0 ||
	   p == 0 ||
	   len(cause) != n ||
	   len(names) != p ||
	   !_all_finite(time) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	k := options.cause if options.cause != 0 else 1
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	m := _fg_model(time, cause, x, k)
	if m.events == 0 {return {}, false}
	beta := make([]f64, p, ta)
	ev := _fg_eval(&m, beta)
	llf0 := ev.llf
	_, rank0 := _quad_form_inv(ev.info, ev.score, p)
	if rank0 < p {return {}, false}
	max_iter := options.max_iter if options.max_iter > 0 else 50
	converged, small := false, false
	stall, it := 0, 0
	step := make([]f64, p, ta)
	trial := make([]f64, p, ta)
	for it < max_iter {
		it += 1
		if !_spd_solve(ev.info, ev.score, step, p) {break}
		size := 0.0
		for j in 0 ..< p {size = max(size, abs(step[j]) / (1 + abs(beta[j])))}
		nev: _Fg_Eval
		accepted := false
		for _ in 0 ..< 30 {
			for j in 0 ..< p {trial[j] = beta[j] + step[j]}
			nev = _fg_eval(&m, trial)
			if nev.llf >= ev.llf - 1e-13 * abs(ev.llf) {accepted = true; break}
			for j in 0 ..< p {step[j] /= 2}
		}
		if !accepted {break}
		gain := nev.llf - ev.llf
		copy(beta, trial)
		ev = nev
		if small {converged = true; break}
		small = size <= 1e-8
		if gain <= 1e-15 * abs(ev.llf) && !small {
			stall += 1
			if stall >= 3 {break}
		} else {stall = 0}
	}

	res.cause = k
	res.n = n
	res.events = m.events
	res.competing = m.competing
	res.iterations = it
	res.converged = converged
	res.log_likelihood = ev.llf
	res.null_log_likelihood = llf0
	res.names = make([]string, p, allocator)
	for s, j in names {res.names[j] = strings.clone(s, allocator)}
	res.params = slice.clone(beta, allocator)
	res.hazard_ratios = make([]f64, p, allocator)
	res.std_errors = make([]f64, p, allocator)
	res.model_std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	res.cov = make([]f64, p * p, allocator)
	hinv := make([]f64, p * p, ta)
	nan := math.nan_f64()
	if converged && _spd_inverse(ev.info, hinv, p) {
		u := _fg_resid(&m, beta, ev)
		v2 := make([]f64, p * p, ta)
		for j in 0 ..< p {
			for l in 0 ..= j {
				s: _Sum
				for i in 0 ..< n {_sum_add(&s, u[i * p + j] * u[i * p + l])}
				v2[j * p + l], v2[l * p + j] = _sum(s), _sum(s)
			}
		}
		// H⁻¹ V H⁻¹
		t := make([]f64, p * p, ta)
		for a in 0 ..< p {for b in 0 ..< p {for c in 0 ..< p {t[a * p + b] += hinv[a * p + c] * v2[c * p + b]}}}
		for a in 0 ..< p {for b in 0 ..< p {for c in 0 ..< p {res.cov[a * p + b] += t[a * p + c] * hinv[c * p + b]}}}
		for a in 0 ..< p {for b in 0 ..< a {
				v := (res.cov[a * p + b] + res.cov[b * p + a]) / 2
				res.cov[a * p + b], res.cov[b * p + a] = v, v
			}}
	} else {
		for &v in hinv {v = nan}
		for &v in res.cov {v = nan}
	}
	zc := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< p {
		b := beta[j]
		se := math.sqrt(res.cov[j * p + j])
		res.hazard_ratios[j] = math.exp(b)
		res.std_errors[j] = se
		res.model_std_errors[j] = math.sqrt(hinv[j * p + j])
		res.statistics[j] = b / se
		res.p_values[j] = _p_normal(b / se, .Two_Sided) if !math.is_nan(se) else nan
		res.ci_low[j] = b - zc * se
		res.ci_high[j] = b + zc * se
	}
	wald := nan
	if !math.is_nan(res.cov[0]) {wald, _ = _quad_form_inv(res.cov, beta, p)}
	res.wald_test = {
		statistic = wald,
		df        = f64(p),
		p_value   = chi_squared_sf(Chi_Squared{f64(p)}, wald),
	}
	// baseline: jumps d / S0 at x = 0
	shift := 0.0
	for j in 0 ..< p {shift += m.mean[j] * beta[j]}
	nf := len(m.ft)
	res.baseline_time = slice.clone(m.ft, allocator)
	res.baseline_cumhaz = make([]f64, nf, allocator)
	acc: _Sum
	for q in 0 ..< nf {
		_sum_add(&acc, f64(m.fd[q]) / ev.s0[q])
		res.baseline_cumhaz[q] = _sum(acc) * math.exp(-shift)
	}
	return res, true
}

fine_gray_destroy :: proc(r: ^Fine_Gray_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.hazard_ratios, allocator)
	delete(r.std_errors, allocator)
	delete(r.model_std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.baseline_time, allocator)
	delete(r.baseline_cumhaz, allocator)
	r^ = {}
}

// The cumulative incidence F(t | x) = 1 - exp(-exp(xᵀβ) H0(t)) of the cause
// for a subject with covariates x (R's predict.crr). 0 before the first
// failure time; NaN for a wrong number of covariates.
fine_gray_cif :: proc(r: ^Fine_Gray_Result, x: []f64, t: f64) -> f64 {
	if len(x) != len(r.params) || math.is_nan(t) {return math.nan_f64()}
	eta := 0.0
	for v, j in x {eta += r.params[j] * v}
	h := 0.0
	for bt, i in r.baseline_time {
		if bt > t {break}
		h = r.baseline_cumhaz[i]
	}
	return -expm1(-h * math.exp(eta))
}

// fine_gray on DataFrame columns: time numeric, cause Int or Float with
// whole-number codes (0 = censored); covariates as in cox_ph_from_df (a
// String column enters as indicator columns "name[T.label]"). Rows with a
// null in any column used are left out.
fine_gray_from_df :: proc(
	df: ^w.DataFrame,
	time, cause: string,
	covariates: []string,
	options := Fine_Gray_Options{},
	allocator := context.allocator,
) -> (
	res: Fine_Gray_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	t, c, keep := _cause_columns(df, time, cause) or_return
	covs := _df_covariates(df, covariates, keep) or_return
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	tt := make([]f64, nr, ta)
	cc := make([]int, nr, ta)
	for r, i in rows {tt[i], cc[i] = t[r], c[r]}
	cols, names := _df_design(covs, covariates, rows[:])
	return fine_gray(tt, cc, cols, names, options, allocator)
}

// ---------------------------------------------------------------------------

// time and whole-number cause codes of a data frame; keep = no null
@(private)
_cause_columns :: proc(
	df: ^w.DataFrame,
	time, cause: string,
) -> (
	t: []f64,
	c: []int,
	keep: []bool,
	ok: bool,
) {
	ta := context.temp_allocator
	tc := _numeric_column(df, time) or_return
	cc := _numeric_column(df, cause) or_return
	n := tc.len
	t = make([]f64, n, ta)
	c = make([]int, n, ta)
	keep = make([]bool, n, ta)
	for i in 0 ..< n {
		v, null := w.column_at_numeric(tc, i)
		e, enull := w.column_at_numeric(cc, i)
		if !enull && e != math.trunc(e) {return nil, nil, nil, false}
		t[i], keep[i] = v, !null && !enull
		if keep[i] {c[i] = int(e)}
	}
	return t, c, keep, true
}

// covariates of a data frame: numeric columns, or String columns as
// indicators against their first label; clears keep where a value is null
@(private)
_Df_Cov :: struct {
	num:    ^w.Column,
	codes:  []int,
	labels: []string,
}

@(private)
_df_covariates :: proc(
	df: ^w.DataFrame,
	covariates: []string,
	keep: []bool,
) -> (
	covs: []_Df_Cov,
	ok: bool,
) {
	ta := context.temp_allocator
	covs = make([]_Df_Cov, len(covariates), ta)
	for name, j in covariates {
		idx, found := df.name_to_index[name]
		if !found {return nil, false}
		c := &df.columns[idx]
		if c.type == .String {
			codes, labels := _group_codes(df, name, ta) or_return
			covs[j] = {nil, codes, labels}
			for i in 0 ..< len(keep) {if codes[i] < 0 {keep[i] = false}}
		} else {
			num := _numeric_column(df, name) or_return
			covs[j] = {num, nil, nil}
			for i in 0 ..< len(keep) {_, null := w.column_at_numeric(num, i); if null {keep[i] = false}}
		}
	}
	return covs, true
}

// the design columns of the kept rows and their names
@(private)
_df_design :: proc(
	covs: []_Df_Cov,
	covariates: []string,
	rows: []int,
) -> (
	cols: [][]f64,
	names: []string,
) {
	ta := context.temp_allocator
	nr := len(rows)
	cl := make([dynamic][]f64, 0, ta)
	nm := make([dynamic]string, 0, ta)
	for cv, j in covs {
		if cv.num != nil {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i], _ = w.column_at_numeric(cv.num, r)}
			append(&cl, c)
			append(&nm, covariates[j])
			continue
		}
		for l in 1 ..< len(cv.labels) {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i] = 1 if cv.codes[r] == l else 0}
			append(&cl, c)
			append(&nm, fmt.tprintf("%s[T.%s]", covariates[j], cv.labels[l]))
		}
	}
	return cl[:], nm[:]
}

// One cumulative incidence curve (cmprsk's cinc) of rows sorted by time;
// code 1 = the cause, 2 = another cause, 0 = censored.
@(private)
_cif_curve :: proc(
	t: []f64,
	code: []int,
	group, cause: int,
	allocator := context.allocator,
) -> Cif_Curve {
	ta := context.temp_allocator
	n := len(t)
	times := make([dynamic]f64, 0, ta)
	est := make([dynamic]f64, 0, ta)
	vars := make([dynamic]f64, 0, ta)
	fk, f := 1.0, 0.0 // overall survival just before t; the incidence
	v1, v2, v3 := 0.0, 0.0, 0.0
	ev := 0
	i := 0
	for i < n {
		u := t[i]
		rs := f64(n - i)
		nd1, nd2 := 0, 0
		j := i
		for j < n && t[j] == u {
			if code[j] == 1 {nd1 += 1} else if code[j] == 2 {nd2 += 1}
			j += 1
		}
		i = j
		nd := nd1 + nd2
		if nd == 0 {continue}
		fkn := fk * (rs - f64(nd)) / rs
		if nd1 > 0 {f += fk * f64(nd1) / rs}
		if nd2 > 0 && fkn > 0 {
			t5 := 1.0
			if nd2 > 1 {t5 = 1 - f64(nd2 - 1) / (rs - 1)}
			t6 := fk * fk * t5 * f64(nd2) / (rs * rs)
			t3 := 1 / fkn
			t4 := f / fkn
			v1 += t4 * t4 * t6
			v2 += t3 * t4 * t6
			v3 += t3 * t3 * t6
		}
		if nd1 > 0 {
			t5 := 1.0
			if nd1 > 1 {t5 = 1 - f64(nd1 - 1) / (rs - 1)}
			t6 := fk * fk * t5 * f64(nd1) / (rs * rs)
			t3 := 1 / fkn if fkn > 0 else 0
			t4 := 1 + t3 * f
			v1 += t4 * t4 * t6
			v2 += t3 * t4 * t6
			v3 += t3 * t3 * t6
			append(&times, u)
			append(&est, f)
			append(&vars, v1 + f * f * v3 - 2 * f * v2)
			ev += nd1
		}
		fk = fkn
	}
	return {
		group = group,
		cause = cause,
		time = slice.clone(times[:], allocator),
		estimate = slice.clone(est[:], allocator),
		variance = slice.clone(vars[:], allocator),
		n = n,
		events = ev,
		last_time = t[n - 1] if n > 0 else math.nan_f64(),
	}
}

// Gray's test (cmprsk's crstm/crst): code 0 censored, 1 the cause, 2
// another cause; groups 0 .. ng-1; the scores and variances of the first
// ng - 1 groups are summed over the strata.
@(private)
_gray_test :: proc(
	time: []f64,
	code, group: []int,
	ng: int,
	strata: []int,
	rho: f64,
) -> Test_Result {
	ta := context.temp_allocator
	n := len(time)
	ng1 := ng - 1
	s := make([]f64, ng1, ta)
	v := make([]f64, ng1 * ng1, ta)
	labels := _int_labels(strata, ta)
	ord := _order(time)
	for st in labels {
		rows := make([dynamic]int, 0, ta)
		for i in ord {if strata[i] == st {append(&rows, i)}}
		_gray_stratum(time, code, group, rows[:], ng, rho, s, v)
	}
	stat, rank := _quad_form_inv(v, s, ng1)
	if rank < ng1 {stat = math.nan_f64()}
	df := f64(ng1)
	return {statistic = stat, df = df, p_value = chi_squared_sf(Chi_Squared{df}, stat)}
}

// one stratum of Gray's test, rows sorted by time; adds to s and v
// (ng1 x ng1)
@(private)
_gray_stratum :: proc(
	time: []f64,
	code, group: []int,
	rows: []int,
	ng: int,
	rho: f64,
	s, v: []f64,
) {
	ta := context.temp_allocator
	n := len(rows)
	ng1 := ng - 1
	rs := make([]int, ng, ta)
	for i in rows {rs[group[i]] += 1}
	f1m := make([]f64, ng, ta)
	f1 := make([]f64, ng, ta)
	skmm := make([]f64, ng, ta)
	skm := make([]f64, ng, ta)
	v3 := make([]f64, ng, ta)
	v2 := make([]f64, ng1 * ng, ta)
	c := make([]f64, ng * ng, ta)
	a := make([]f64, ng * ng, ta)
	d := make([]int, 3 * ng, ta)
	vl := make([]f64, ng1 * ng1, ta) // lower triangle used
	sl := make([]f64, ng1, ta)
	for i in 0 ..< ng {skmm[i], skm[i] = 1, 1}
	fm, f := 0.0, 0.0
	ll := 0
	for ll < n {
		lu := ll
		for lu + 1 < n && time[rows[lu + 1]] <= time[rows[ll]] {lu += 1}
		slice.zero(d)
		for q in ll ..= lu {
			i := rows[q]
			d[code[i] * ng + group[i]] += 1
		}
		nd1, nd2 := 0, 0
		for g in 0 ..< ng {nd1 += d[ng + g]; nd2 += d[2 * ng + g]}
		if nd1 != 0 || nd2 != 0 {
			tr, tq := 0.0, 0.0
			for g in 0 ..< ng {
				if rs[g] <= 0 {continue}
				td := f64(d[ng + g] + d[2 * ng + g])
				skm[g] = skmm[g] * (f64(rs[g]) - td) / f64(rs[g])
				f1[g] = f1m[g] + (skmm[g] * f64(d[ng + g])) / f64(rs[g])
				tr += f64(rs[g]) / skmm[g]
				tq += f64(rs[g]) * (1 - f1m[g]) / skmm[g]
			}
			f = fm + f64(nd1) / tr
			fb := math.pow(1 - fm, rho)
			for g in 0 ..< ng {
				for h in g ..< ng {a[g * ng + h] = 0}
				if rs[g] <= 0 {continue}
				t1 := f64(rs[g]) / skmm[g]
				a[g * ng + g] = fb * t1 * (1 - t1 / tr)
				if a[g * ng + g] != 0 {c[g * ng + g] += a[g * ng + g] * f64(nd1) / (tr * (1 - fm))}
				for h in g + 1 ..< ng {
					if rs[h] <= 0 {continue}
					a[g * ng + h] = -fb * t1 * f64(rs[h]) / (skmm[h] * tr)
					if a[g * ng + h] !=
					   0 {c[g * ng + h] += a[g * ng + h] * f64(nd1) / (tr * (1 - fm))}
				}
			}
			for g in 1 ..< ng {for h in 0 ..< g {
					a[g * ng + h] = a[h * ng + g]
					c[g * ng + h] = c[h * ng + g]
				}}
			for g in 0 ..< ng1 {
				if rs[g] <= 0 {continue}
				sl[g] +=
					fb * (f64(d[ng + g]) - f64(nd1) * f64(rs[g]) * (1 - f1m[g]) / (skmm[g] * tq))
			}
			if nd1 > 0 {
				for k in 0 ..< ng {
					if rs[k] <= 0 {continue}
					t4 := 1.0
					if skm[k] > 0 {t4 = 1 - (1 - f) / skm[k]}
					t5 := 1.0
					if nd1 > 1 {t5 = 1 - f64(nd1 - 1) / (tr * skmm[k] - 1)}
					t3 := t5 * skmm[k] * f64(nd1) / (tr * f64(rs[k]))
					v3[k] += t4 * t4 * t3
					for g in 0 ..< ng1 {
						t1 := a[g * ng + k] - t4 * c[g * ng + k]
						v2[g * ng + k] += t1 * t4 * t3
						for h in 0 ..= g {
							t2 := a[h * ng + k] - t4 * c[h * ng + k]
							vl[g * ng1 + h] += t1 * t2 * t3
						}
					}
				}
			}
			if nd2 > 0 {
				for k in 0 ..< ng {
					if skm[k] <= 0 || d[2 * ng + k] <= 0 {continue}
					t4 := (1 - f) / skm[k]
					t5 := 1.0
					if d[2 * ng + k] > 1 {t5 = 1 - f64(d[2 * ng + k] - 1) / (f64(rs[k]) - 1)}
					t6 := f64(rs[k])
					t3 := t5 * ((skmm[k] * skmm[k]) * f64(d[2 * ng + k])) / (t6 * t6)
					v3[k] += t4 * t4 * t3
					for g in 0 ..< ng1 {
						t1 := t4 * c[g * ng + k]
						v2[g * ng + k] -= t1 * t4 * t3
						for h in 0 ..= g {
							t2 := t4 * c[h * ng + k]
							vl[g * ng1 + h] += t1 * t2 * t3
						}
					}
				}
			}
		}
		if lu >= n - 1 {break}
		for q in ll ..= lu {rs[group[rows[q]]] -= 1}
		fm = f
		copy(f1m, f1)
		copy(skmm, skm)
		ll = lu + 1
	}
	for g in 0 ..< ng1 {
		for h in 0 ..= g {
			for k in 0 ..< ng {
				vl[g * ng1 + h] += c[g * ng + k] * c[h * ng + k] * v3[k]
				vl[g * ng1 + h] += c[g * ng + k] * v2[h * ng + k]
				vl[g * ng1 + h] += c[h * ng + k] * v2[g * ng + k]
			}
		}
	}
	for g in 0 ..< ng1 {
		s[g] += sl[g]
		for h in 0 ..= g {
			v[g * ng1 + h] += vl[g * ng1 + h]
			if h != g {v[h * ng1 + g] += vl[g * ng1 + h]}
		}
	}
}

// rows sorted by time, centred covariates, the censoring distribution and
// the distinct failure times of the cause
@(private)
_Fg_Model :: struct {
	n, p:      int,
	ord:       []int, // by time, increasing
	time:      []f64,
	code:      []int, // 1 the cause, 2 a competing cause, 0 censored
	xc:        [][]f64,
	mean:      []f64,
	gm:        []f64, // G(T_i-) of each row, Kaplan-Meier of the censoring
	ft:        []f64, // distinct failure times of the cause, increasing
	fd:        []int, // failures at each
	fg:        []f64, // G(t-) at each
	events:    int,
	competing: int,
}

@(private)
_fg_model :: proc(time: []f64, cause: []int, x: [][]f64, k: int) -> _Fg_Model {
	ta := context.temp_allocator
	n, p := len(time), len(x)
	m := _Fg_Model {
		n    = n,
		p    = p,
		time = time,
		ord  = _order(time),
		code = make([]int, n, ta),
		xc   = make([][]f64, p, ta),
		mean = make([]f64, p, ta),
		gm   = make([]f64, n, ta),
	}
	for c, i in cause {
		m.code[i] = 0 if c == 0 else (1 if c == k else 2)
		if m.code[i] == 1 {m.events += 1} else if m.code[i] == 2 {m.competing += 1}
	}
	for j in 0 ..< p {
		cn := _center(x[j])
		m.mean[j] = cn.c + cn.m
		m.xc[j] = make([]f64, n, ta)
		for v, i in x[j] {m.xc[j][i] = _dev(cn, v)}
	}
	ft := make([dynamic]f64, 0, ta)
	fd := make([dynamic]int, 0, ta)
	fg := make([dynamic]f64, 0, ta)
	g := 1.0 // G just before the current time
	q := 0
	for q < n {
		t := time[m.ord[q]]
		e := q
		nc, nf := 0, 0
		for e < n && time[m.ord[e]] == t {
			i := m.ord[e]
			m.gm[i] = g
			if m.code[i] == 0 {nc += 1} else if m.code[i] == 1 {nf += 1}
			e += 1
		}
		if nf > 0 {
			append(&ft, t)
			append(&fd, nf)
			append(&fg, g)
		}
		g *= 1 - f64(nc) / f64(n - q) // the failures at t are still at risk of censoring at t
		q = e
	}
	m.ft, m.fd, m.fg = ft[:], fd[:], fg[:]
	return m
}

@(private)
_Fg_Eval :: struct {
	llf:   f64,
	score: []f64,
	info:  []f64,
	s0:    []f64, // per failure time: weighted risk sum
	xbar:  []f64, // per failure time: weighted mean (p values)
}

// log pseudo partial likelihood, score and information at β. The risk set
// of failure time t: rows with T >= t (weight 1) and rows that failed from
// a competing cause before t (weight G(t-)/G(T-)); sums of the first come
// from a backward pass, of the second from a forward one.
@(private)
_fg_eval :: proc(m: ^_Fg_Model, beta: []f64) -> (ev: _Fg_Eval) {
	ta := context.temp_allocator
	n, p := m.n, m.p
	nf := len(m.ft)
	eta := make([]f64, n, ta)
	r := make([]f64, n, ta)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
		eta[i] = e
		r[i] = math.exp(e)
	}
	// suffix sums over rows with T >= ft[q]
	suf0 := make([]f64, nf, ta)
	suf1 := make([]f64, nf * p, ta)
	suf2 := make([]f64, nf * p * p, ta)
	s0: _Sum
	s1 := make([]_Sum, p, ta)
	s2 := make([]_Sum, p * p, ta)
	q := nf - 1
	for k := n - 1; k >= 0; k -= 1 {
		i := m.ord[k]
		_sum_add(&s0, r[i])
		for j in 0 ..< p {
			rx := r[i] * m.xc[j][i]
			_sum_add(&s1[j], rx)
			for l in 0 ..= j {_sum_add(&s2[j * p + l], rx * m.xc[l][i])}
		}
		// the first row of a block of equal times: record when it is a failure time
		if q >= 0 && (k == 0 || m.time[m.ord[k - 1]] != m.time[i]) && m.time[i] == m.ft[q] {
			suf0[q] = _sum(s0)
			for j in 0 ..< p {
				suf1[q * p + j] = _sum(s1[j])
				for l in 0 ..= j {suf2[(q * p + j) * p + l] = _sum(s2[j * p + l])}
			}
			q -= 1
		}
	}
	ev.s0 = make([]f64, nf, ta)
	ev.xbar = make([]f64, nf * p, ta)
	ev.score = make([]f64, p, ta)
	ev.info = make([]f64, p * p, ta)
	c0: _Sum
	c1 := make([]_Sum, p, ta)
	c2 := make([]_Sum, p * p, ta)
	llf: _Sum
	sc := make([]_Sum, p, ta)
	inf := make([]_Sum, p * p, ta)
	b2 := make([]f64, p * p, ta)
	q = 0
	k := 0
	for k < n {
		t := m.time[m.ord[k]]
		e := k
		for e < n && m.time[m.ord[e]] == t {e += 1}
		if q < nf && m.ft[q] == t {
			g := m.fg[q]
			d := f64(m.fd[q])
			a0 := suf0[q] + g * _sum(c0)
			ev.s0[q] = a0
			for j in 0 ..< p {
				ev.xbar[q * p + j] = (suf1[q * p + j] + g * _sum(c1[j])) / a0
				for l in 0 ..= j {b2[j * p + l] = (suf2[(q * p + j) * p + l] + g * _sum(c2[j * p + l])) / a0}
			}
			_sum_add(&llf, -d * math.ln(a0))
			for j in 0 ..< p {
				xb := ev.xbar[q * p + j]
				_sum_add(&sc[j], -d * xb)
				for l in 0 ..= j {_sum_add(&inf[j * p + l], d * (b2[j * p + l] - xb * ev.xbar[q * p + l]))}
			}
			q += 1
		}
		for z in k ..< e {
			i := m.ord[z]
			if m.code[i] == 1 {
				_sum_add(&llf, eta[i])
				for j in 0 ..< p {_sum_add(&sc[j], m.xc[j][i])}
			} else if m.code[i] == 2 {
				wr := r[i] / m.gm[i]
				_sum_add(&c0, wr)
				for j in 0 ..< p {
					rx := wr * m.xc[j][i]
					_sum_add(&c1[j], rx)
					for l in 0 ..= j {_sum_add(&c2[j * p + l], rx * m.xc[l][i])}
				}
			}
		}
		k = e
	}
	ev.llf = _sum(llf)
	for j in 0 ..< p {
		ev.score[j] = _sum(sc[j])
		for l in 0 ..= j {
			v := _sum(inf[j * p + l])
			ev.info[j * p + l], ev.info[l * p + j] = v, v
		}
	}
	return ev
}

// The per-row terms η_i + ψ_i of cmprsk's sandwich (n x p): η is the
// row's score contribution ∫ (x - x̄) w dM, ψ the correction for
// estimating the censoring distribution,
//     ψ_i = [censored] q(T_i)/Y(T_i) - Σ_{censorings u <= T_i} c(u) q(u)/Y(u)²,
//     q(u) = Σ_{failure times t >= u} d G(t-)/S0(t) Σ_{competing j, T_j < u} e^{η_j}/G(T_j-) (x_j - x̄(t)),
// evaluated with prefix and suffix sums instead of cmprsk's nested loops.
@(private)
_fg_resid :: proc(m: ^_Fg_Model, beta: []f64, ev: _Fg_Eval) -> []f64 {
	ta := context.temp_allocator
	n, p := m.n, m.p
	nf := len(m.ft)
	u := make([]f64, n * p, ta)
	r := make([]f64, n, ta)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
		r[i] = math.exp(e)
	}
	// prefix over failure times: A0 = Σ d/S0, A1 = Σ d x̄/S0 (t <= T);
	// suffix: B0 = Σ d G/S0, B1 = Σ d G x̄/S0 (t > T, or t >= u for D)
	a0 := make([]f64, nf + 1, ta)
	a1 := make([]f64, (nf + 1) * p, ta)
	b0 := make([]f64, nf + 1, ta)
	b1 := make([]f64, (nf + 1) * p, ta)
	{
		s: _Sum
		sx := make([]_Sum, p, ta)
		for q in 0 ..< nf {
			h := f64(m.fd[q]) / ev.s0[q]
			_sum_add(&s, h)
			a0[q + 1] = _sum(s)
			for j in 0 ..< p {
				_sum_add(&sx[j], h * ev.xbar[q * p + j])
				a1[(q + 1) * p + j] = _sum(sx[j])
			}
		}
		s = {}
		slice.zero(sx)
		for q := nf - 1; q >= 0; q -= 1 {
			h := f64(m.fd[q]) * m.fg[q] / ev.s0[q]
			_sum_add(&s, h)
			b0[q] = _sum(s)
			for j in 0 ..< p {
				_sum_add(&sx[j], h * ev.xbar[q * p + j])
				b1[q * p + j] = _sum(sx[j])
			}
		}
	}
	// η: index a = number of failure times <= T_i
	a := 0
	for k in 0 ..< n {
		i := m.ord[k]
		t := m.time[i]
		for a < nf && m.ft[a] <= t {a += 1}
		for j in 0 ..< p {
			x := m.xc[j][i]
			v := -r[i] * (x * a0[a] - a1[a * p + j])
			if m.code[i] == 1 {v += x - ev.xbar[(a - 1) * p + j]} 	// its own failure time is ft[a-1]
			if m.code[i] == 2 {v -= r[i] / m.gm[i] * (x * b0[a] - b1[a * p + j])}
			u[i * p + j] = v
		}
	}
	// ψ: forward over times, competing sums C over T_j < u
	c0: _Sum
	cx := make([]_Sum, p, ta)
	cum := make([]_Sum, p, ta) // Σ c(u) q(u)/Y(u)² over censorings so far
	qv := make([]f64, p, ta)
	fq := 0 // first failure time >= the current time
	k := 0
	for k < n {
		t := m.time[m.ord[k]]
		e := k
		nc := 0
		for e < n && m.time[m.ord[e]] == t {
			if m.code[m.ord[e]] == 0 {nc += 1}
			e += 1
		}
		for fq < nf && m.ft[fq] < t {fq += 1}
		if nc > 0 {
			y := f64(n - k)
			c0s := _sum(c0)
			for j in 0 ..< p {
				qv[j] = _sum(cx[j]) * b0[fq] - c0s * b1[fq * p + j]
				_sum_add(&cum[j], f64(nc) * qv[j] / (y * y))
			}
			for z in k ..< e {
				i := m.ord[z]
				for j in 0 ..< p {
					psi := -_sum(cum[j])
					if m.code[i] == 0 {psi += qv[j] / y}
					u[i * p + j] += psi
				}
			}
		} else {
			for z in k ..< e {
				i := m.ord[z]
				for j in 0 ..< p {u[i * p + j] -= _sum(cum[j])}
			}
		}
		for z in k ..< e {
			i := m.ord[z]
			if m.code[i] != 2 {continue}
			wr := r[i] / m.gm[i]
			_sum_add(&c0, wr)
			for j in 0 ..< p {_sum_add(&cx[j], wr * m.xc[j][i])}
		}
		k = e
	}
	return u
}
