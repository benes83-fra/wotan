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

// Options of cox_ph. The zero value uses Efron's ties, one stratum and 95%
// intervals.
Cox_Options :: struct {
	ties:       Cox_Ties,
	strata:     []int, // stratum of each subject: own baseline hazard per stratum, common β (nil = one stratum)
	confidence: f64, // level of the intervals (0 = 0.95)
	max_iter:   int, // Newton iterations (0 = 50)
}

Cox_Result :: struct {
	ties:                Cox_Ties,
	names:               []string,
	params:              []f64, // β, the log hazard ratios
	hazard_ratios:       []f64, // exp(β)
	std_errors:          []f64,
	statistics:          []f64, // z = β / se
	p_values:            []f64, // two-sided
	ci_low:              []f64, // interval of β; exp() of it is the interval of the hazard ratio
	ci_high:             []f64,
	cov:                 []f64, // covariance of β, p x p row-major (inverse information)
	n:                   int,
	events:              int,
	log_likelihood:      f64, // log partial likelihood at β
	null_log_likelihood: f64, // at β = 0
	aic:                 f64, // -2 llf + 2 p
	lr_test:             Test_Result, // likelihood ratio against β = 0, df = p
	wald_test:           Test_Result,
	score_test:          Test_Result, // the log-rank test for a single group indicator
	concordance:         f64, // Harrell's C: share of comparable pairs ordered by the risk score
	iterations:          int,
	converged:           bool,
	// Breslow's estimate of the baseline cumulative hazard H0(t) at x = 0,
	// a step function per stratum: rows sorted by stratum, then time
	baseline_time:       []f64,
	baseline_cumhaz:     []f64,
	baseline_stratum:    []int, // stratum label of each row (0 without strata)
	strata:              []int, // the stratum labels in increasing order ({0} without strata)
}

// Fits a Cox model of the survival times on the columns x[j] (one slice per
// covariate, no intercept) named names[j]. Returns ok = false for invalid
// input: lengths that differ, non-finite values, no events, collinear
// columns. A fit whose coefficients run off to infinity (a covariate that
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
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	m := _cox_model(time, event, x, options.strata, options.ties)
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
	inv_ok := converged && _spd_inverse(ev.info, res.cov, p)
	if !inv_ok {for &v in res.cov {v = math.nan_f64()}}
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
	df := f64(p)
	res.lr_test = {
		statistic = 2 * (ev.llf - llf0),
		df        = df,
	}
	res.lr_test.p_value = chi_squared_sf(Chi_Squared{df}, res.lr_test.statistic)
	wald := math.nan_f64()
	if inv_ok {
		wald = 0
		for j in 0 ..< p {for k in 0 ..< p {wald += beta[j] * ev.info[j * p + k] * beta[k]}}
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
	return res, true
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
	r^ = {}
}

// cox_ph on DataFrame columns. time is numeric, event Bool or numeric
// (nonzero = event). Int, Float and Bool covariates enter as numbers; a
// String covariate with L labels enters as L - 1 indicator columns named
// "name[T.label]" against its first label in sorted order. strata names an
// optional Int, Bool or String column (its labels are numbered in sorted
// order). Rows with a null in any column used are left out.
cox_ph_from_df :: proc(
	df: ^w.DataFrame,
	time, event: string,
	covariates: []string,
	options := Cox_Options{},
	strata := "",
	allocator := context.allocator,
) -> (
	res: Cox_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	t, ev, keep := _surv_columns(df, time, event) or_return
	nrow := len(t)
	scodes: []int
	if strata != "" {
		scodes, _ = _group_codes(df, strata, ta) or_return
		for i in 0 ..< nrow {if scodes[i] < 0 {keep[i] = false}}
	}
	Cov :: struct {
		num:    ^w.Column,
		codes:  []int,
		labels: []string,
	}
	covs := make([]Cov, len(covariates), ta)
	for name, j in covariates {
		idx, found := df.name_to_index[name]
		if !found {return {}, false}
		c := &df.columns[idx]
		if c.type == .String {
			codes, labels := _group_codes(df, name, ta) or_return
			covs[j] = {nil, codes, labels}
			for i in 0 ..< nrow {if codes[i] < 0 {keep[i] = false}}
		} else {
			num := _numeric_column(df, name) or_return
			covs[j] = {num, nil, nil}
			for i in 0 ..< nrow {_, null := w.column_at_numeric(num, i); if null {keep[i] = false}}
		}
	}
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	tt := make([]f64, nr, ta)
	ee := make([]bool, nr, ta)
	for r, i in rows {tt[i], ee[i] = t[r], ev[r]}
	cols := make([dynamic][]f64, 0, ta)
	names := make([dynamic]string, 0, ta)
	for cv, j in covs {
		if cv.num != nil {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i], _ = w.column_at_numeric(cv.num, r)}
			append(&cols, c)
			append(&names, covariates[j])
			continue
		}
		for l in 1 ..< len(cv.labels) {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i] = 1 if cv.codes[r] == l else 0}
			append(&cols, c)
			append(&names, fmt.tprintf("%s[T.%s]", covariates[j], cv.labels[l]))
		}
	}
	opts := options
	opts.strata = nil
	if scodes != nil {
		s := make([]int, nr, ta)
		for r, i in rows {s[i] = scodes[r]}
		opts.strata = s
	}
	return cox_ph(tt, ee, cols[:], names[:], opts, allocator)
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
	fmt.sbprintf(
		&b,
		"%*s %11s %11s %11s %9s %9s %11s %11s\n",
		wn,
		"",
		"coef",
		"exp(coef)",
		"std err",
		"z",
		"P>|z|",
		"[lower",
		"upper]",
	)
	for s, j in r.names {
		fmt.sbprintf(
			&b,
			"%-*s %11.4g %11.4g %11.4g %9.3f %9.3g %11.4g %11.4g\n",
			wn,
			s,
			r.params[j],
			r.hazard_ratios[j],
			r.std_errors[j],
			r.statistics[j],
			r.p_values[j],
			r.ci_low[j],
			r.ci_high[j],
		)
	}
	tests := [3]Test_Result{r.lr_test, r.wald_test, r.score_test}
	tn := [3]string{"Likelihood ratio", "Wald", "Score (log-rank)"}
	for t, i in tests {
		fmt.sbprintf(&b, "%-18s %10.4g on %v df, p = %.4g\n", tn[i], t.statistic, t.df, t.p_value)
	}
	return strings.to_string(b)
}

// ---------------------------------------------------------------------------

// subjects sorted by stratum and time, covariates centred at their means
@(private)
_Cox_Model :: struct {
	n, p:    int,
	ord:     []int, // by stratum, then time decreasing
	time:    []f64,
	event:   []bool,
	stratum: []int,
	xc:      [][]f64, // centred covariates
	mean:    []f64,
	events:  int,
	ties:    Cox_Ties,
}

@(private)
_cox_model :: proc(
	time: []f64,
	event: []bool,
	x: [][]f64,
	strata: []int,
	ties: Cox_Ties,
) -> _Cox_Model {
	ta := context.temp_allocator
	n, p := len(time), len(x)
	m := _Cox_Model {
		n       = n,
		p       = p,
		time    = time,
		event   = event,
		stratum = strata if strata != nil else make([]int, n, ta),
		xc      = make([][]f64, p, ta),
		mean    = make([]f64, p, ta),
		ord     = make([]int, n, ta),
		ties    = ties,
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
	return m
}

@(private)
_Cox_Eval :: struct {
	llf:   f64,
	score: []f64,
	info:  []f64, // p x p
}

// log partial likelihood, score and information at β (centred covariates)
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
		r[i] = math.exp(e)
	}
	s1 := make([]f64, p, ta)
	s2 := make([]f64, p * p, ta)
	t1 := make([]f64, p, ta)
	t2 := make([]f64, p * p, ta)
	a1 := make([]f64, p, ta)
	a2 := make([]f64, p * p, ta)
	mu := make([]f64, p, ta)
	llf: _Sum
	sc := make([]_Sum, p, ta)
	inf := make([]_Sum, p * p, ta)
	k := 0
	for k < n {
		// one stratum: risk sets grow as time decreases
		st := m.stratum[m.ord[k]]
		s0 := 0.0
		slice.zero(s1)
		slice.zero(s2)
		for k < n && m.stratum[m.ord[k]] == st {
			t := m.time[m.ord[k]]
			t0 := 0.0
			slice.zero(t1)
			slice.zero(t2)
			d := 0
			for k < n && m.stratum[m.ord[k]] == st && m.time[m.ord[k]] == t {
				i := m.ord[k]
				ri := r[i]
				s0 += ri
				for j in 0 ..< p {
					xj := m.xc[j][i]
					s1[j] += ri * xj
					for l in 0 ..= j {s2[j * p + l] += ri * xj * m.xc[l][i]}
				}
				if m.event[i] {
					d += 1
					t0 += ri
					_sum_add(&llf, eta[i])
					for j in 0 ..< p {
						xj := m.xc[j][i]
						t1[j] += ri * xj
						_sum_add(&sc[j], xj)
						for l in 0 ..= j {t2[j * p + l] += ri * xj * m.xc[l][i]}
					}
				}
				k += 1
			}
			if d == 0 {continue}
			nl := d if m.ties == .Efron else 1
			for l in 0 ..< nl {
				a := f64(l) / f64(d) if m.ties == .Efron else 0
				c := 1.0 if m.ties == .Efron else f64(d)
				a0 := s0 - a * t0
				for j in 0 ..< p {a1[j] = s1[j] - a * t1[j]}
				for j in 0 ..< p {for q in 0 ..= j {a2[j * p + q] = s2[j * p + q] - a * t2[j * p + q]}}
				_sum_add(&llf, -c * math.ln(a0))
				for j in 0 ..< p {
					mu[j] = a1[j] / a0
					_sum_add(&sc[j], -c * mu[j])
				}
				for j in 0 ..< p {
					for q in 0 ..= j {
						_sum_add(&inf[j * p + q], c * (a2[j * p + q] / a0 - mu[j] * mu[q]))
					}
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

// solves A x = b for a symmetric positive definite p x p A (Cholesky)
@(private)
_spd_solve :: proc(a, b, x: []f64, p: int) -> bool {
	l := _cholesky(a, p) or_return
	for j in 0 ..< p {
		s := b[j]
		for k in 0 ..< j {s -= l[j * p + k] * x[k]}
		x[j] = s / l[j * p + j]
	}
	for j := p - 1; j >= 0; j -= 1 {
		s := x[j]
		for k in j + 1 ..< p {s -= l[k * p + j] * x[k]}
		x[j] = s / l[j * p + j]
	}
	return true
}

@(private)
_spd_inverse :: proc(a, inv: []f64, p: int) -> bool {
	e := make([]f64, p, context.temp_allocator)
	col := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {
		slice.zero(e)
		e[j] = 1
		_spd_solve(a, e, col, p) or_return
		for i in 0 ..< p {inv[i * p + j] = col[i]}
	}
	for i in 0 ..< p {for j in 0 ..< i {
			v := (inv[i * p + j] + inv[j * p + i]) / 2
			inv[i * p + j], inv[j * p + i] = v, v
		}}
	return true
}

@(private)
_cholesky :: proc(a: []f64, p: int) -> (l: []f64, ok: bool) {
	l = make([]f64, p * p, context.temp_allocator)
	for j in 0 ..< p {
		d := a[j * p + j]
		for k in 0 ..< j {d -= l[j * p + k] * l[j * p + k]}
		if !(d > 1e-13 * abs(a[j * p + j])) || !(d > 0) {return nil, false}
		d = math.sqrt(d)
		l[j * p + j] = d
		for i in j + 1 ..< p {
			s := a[i * p + j]
			for k in 0 ..< j {s -= l[i * p + k] * l[j * p + k]}
			l[i * p + j] = s / d
		}
	}
	return l, true
}

// Harrell's C (R's concordance for coxph): over pairs in a stratum with
// different times where the shorter one is an event, the share where the
// shorter time has the higher risk score, ties in the score counting 1/2.
// O(n log n) with a Fenwick tree over the ranks of the scores.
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
	tree := make([]int, nr + 1, ta)
	conc, disc, tied: f64
	k := 0
	for k < n {
		st := m.stratum[m.ord[k]]
		slice.zero(tree)
		total := 0
		for k < n && m.stratum[m.ord[k]] == st {
			// a block of equal times (time decreasing): compare its events with
			// the later times already in the tree, then insert it
			t := m.time[m.ord[k]]
			e := k
			for e < n && m.stratum[m.ord[e]] == st && m.time[m.ord[e]] == t {e += 1}
			for q in k ..< e {
				i := m.ord[q]
				if !m.event[i] {continue}
				below := _fen_sum(tree, rank[i]) // later subjects with a lower score
				upto := _fen_sum(tree, rank[i] + 1)
				conc += f64(below)
				tied += f64(upto - below)
				disc += f64(total - upto)
			}
			for q in k ..< e {
				_fen_add(tree, rank[m.ord[q]])
				total += 1
			}
			k = e
		}
	}
	return (conc + tied / 2) / (conc + disc + tied)
}

// sum of the first r counts
@(private)
_fen_sum :: proc(tree: []int, r: int) -> int {
	s := 0
	for i := r; i > 0; i -= i & -i {s += tree[i]}
	return s
}

@(private)
_fen_add :: proc(tree: []int, r: int) {
	for i := r + 1; i < len(tree); i += i & -i {tree[i] += 1}
}

// Breslow's baseline cumulative hazard at x = 0 per stratum:
// H0(t) = Σ over event times s <= t of d(s) / Σ_{risk set at s} exp(xᵀβ)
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
	times := make([dynamic]f64, 0, ta)
	haz := make([dynamic]f64, 0, ta)
	strs := make([dynamic]int, 0, ta)
	labels := make([dynamic]int, 0, ta)
	k := 0
	for k < n {
		st := m.stratum[m.ord[k]]
		append(&labels, st)
		first := len(times)
		s0: _Sum
		for k < n && m.stratum[m.ord[k]] == st {
			t := m.time[m.ord[k]]
			d := 0
			for k < n && m.stratum[m.ord[k]] == st && m.time[m.ord[k]] == t {
				i := m.ord[k]
				e := 0.0
				for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
				_sum_add(&s0, math.exp(e))
				if m.event[i] {d += 1}
				k += 1
			}
			if d > 0 {
				append(&times, t)
				append(&haz, f64(d) / _sum(s0) * math.exp(-shift))
				append(&strs, st)
			}
		}
		// times decreasing: reverse and accumulate
		slice.reverse(times[first:])
		slice.reverse(haz[first:])
		acc: _Sum
		for i in first ..< len(haz) {
			_sum_add(&acc, haz[i])
			haz[i] = _sum(acc)
		}
	}
	res.baseline_time = slice.clone(times[:], allocator)
	res.baseline_cumhaz = slice.clone(haz[:], allocator)
	res.baseline_stratum = slice.clone(strs[:], allocator)
	res.strata = slice.clone(labels[:], allocator)
}
