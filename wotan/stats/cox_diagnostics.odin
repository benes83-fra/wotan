package stats

import w "../core"
import "core:math"
import "core:slice"
import "core:strings"

// Diagnostics of a Cox fit (R's residuals.coxph and cox.zph): residuals of
// every row, the robust variance used by cox_ph, and the test of
// proportional hazards.

// The kinds of Cox residuals, with R's definitions. Martingale, deviance,
// score and Schoenfeld residuals are not multiplied by the case weights;
// dfbeta and dfbetas are (R's defaults).
Cox_Residual_Type :: enum {
	Martingale, // event - expected number of events, exp(xᵀβ) times the cumulative hazard over the row's interval
	Deviance, // sign(m) √(-2 (m + δ log(δ - m))): the martingale residual m made more symmetric
	Score, // per covariate: the row's contribution to the score, ∫ (x - x̄(t)) dM(t)
	Schoenfeld, // per covariate and event: x - x̄(t), the covariate minus its risk-weighted mean at the event time
	Scaled_Schoenfeld, // Schoenfeld × V × events + β (V = inverse information): estimates of β(t)
	Dfbeta, // per covariate: weight × score × V, the approximate change in β when the row is left out
	Dfbetas, // dfbeta divided by the standard errors
}

Cox_Residuals :: struct {
	type:    Cox_Residual_Type,
	values:  []f64, // rows x columns, row-major
	rows:    int,
	columns: int, // 1 for martingale and deviance, else one per covariate
	// fitted row of each result row; with collapse the cluster label; for
	// the Schoenfeld kinds the row of each event
	row:     []int,
	time:    []f64, // Schoenfeld kinds: the event time of each row, by stratum then time (nil otherwise)
	stratum: []int, // Schoenfeld kinds: the stratum of each row (nil otherwise)
}

// Residuals of a Cox fit, one row per fitted row (cox_ph_from_df: see
// r.data.rows for the data frame rows). collapse sums the rows of each
// label, e.g. the rows of one subject in (start, stop] data; the result
// rows are then the labels in increasing order, and deviance residuals are
// formed from the summed martingale residuals and events as in R. The
// Schoenfeld kinds have one row per event, by stratum then time, and take
// no collapse. Returns ok = false for a collapse of the wrong length or
// with a Schoenfeld kind, or a result without its data.
//
//     mart, _ := stats.cox_residuals(&res, .Martingale)
//     defer stats.cox_residuals_destroy(&mart)
cox_residuals :: proc(
	r: ^Cox_Result,
	type: Cox_Residual_Type,
	collapse: []int = nil,
	allocator := context.allocator,
) -> (
	res: Cox_Residuals,
	ok: bool,
) {
	d := &r.data
	n, p := len(d.time), len(r.params)
	if n == 0 || p == 0 || len(d.x) != p {return {}, false}
	schoenfeld := type == .Schoenfeld || type == .Scaled_Schoenfeld
	if collapse != nil && (len(collapse) != n || schoenfeld) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	m := _cox_model(d.time, d.event, d.x, _cox_fit_options(r))
	rd := _cox_resid(&m, r.params)
	res.type = type
	if schoenfeld {
		ev := _cox_event_rows(&m)
		res.rows, res.columns = len(ev), p
		res.values = make([]f64, len(ev) * p, allocator)
		res.row = slice.clone(ev, allocator)
		res.time = make([]f64, len(ev), allocator)
		res.stratum = make([]int, len(ev), allocator)
		v: []f64
		if type == .Scaled_Schoenfeld {v = _cox_model_cov(&m, r.params)}
		for i, k in ev {
			res.time[k] = d.time[i]
			res.stratum[k] = m.stratum[i]
			row := res.values[k * p:][:p]
			copy(row, rd.schoen[i * p:][:p])
			if type == .Scaled_Schoenfeld {
				s := make([]f64, p, ta)
				for j in 0 ..< p {
					for l in 0 ..< p {s[j] += row[l] * v[l * p + j]}
					s[j] = s[j] * f64(m.events) + r.params[j]
				}
				copy(row, s)
			}
		}
		return res, true
	}

	// per-row values, then collapsed
	cols := 1 if type == .Martingale || type == .Deviance else p
	vals := make([]f64, n * cols, ta)
	status := make([]f64, n, ta)
	for i in 0 ..< n {status[i] = 1 if d.event[i] else 0}
	switch type {
	case .Martingale, .Deviance:
		copy(vals, rd.mart)
	case .Score:
		copy(vals, rd.score)
	case .Dfbeta, .Dfbetas:
		v := _cox_model_cov(&m, r.params)
		for i in 0 ..< n {
			for j in 0 ..< p {
				s := 0.0
				for l in 0 ..< p {s += rd.score[i * p + l] * v[l * p + j]}
				if type == .Dfbetas {s /= math.sqrt(v[j * p + j])}
				vals[i * p + j] = s * m.wt[i]
			}
		}
	case .Schoenfeld, .Scaled_Schoenfeld:
	}
	ids: []int
	nr := n
	if collapse != nil {
		labels := _int_labels(collapse, ta)
		nr = len(labels)
		ids = make([]int, nr, ta)
		copy(ids, labels)
		cv := make([]f64, nr * cols, ta)
		cs := make([]f64, nr, ta)
		for i in 0 ..< n {
			c, _ := slice.binary_search(labels, collapse[i])
			for j in 0 ..< cols {cv[c * cols + j] += vals[i * cols + j]}
			cs[c] += status[i]
		}
		vals, status = cv, cs
	} else {
		ids = make([]int, n, ta)
		for i in 0 ..< n {ids[i] = i}
	}
	if type == .Deviance {
		for i in 0 ..< nr {
			mr, st := vals[i], status[i]
			dv := mr + (st * math.ln(st - mr) if st != 0 else 0)
			vals[i] = math.sign(mr) * math.sqrt(-2 * dv)
		}
	}
	res.rows, res.columns = nr, cols
	res.values = slice.clone(vals, allocator)
	res.row = slice.clone(ids, allocator)
	return res, true
}

cox_residuals_destroy :: proc(r: ^Cox_Residuals, allocator := context.allocator) {
	delete(r.values, allocator)
	delete(r.row, allocator)
	delete(r.time, allocator)
	delete(r.stratum, allocator)
	r^ = {}
}

// The function of time the proportional hazards test correlates the scaled
// Schoenfeld residuals with (R's cox.zph transform).
Cox_Zph_Transform :: enum {
	Km, // 1 - the Kaplan-Meier estimate just before t (R's default)
	Rank, // the rank of t among all times
	Identity, // t
	Log, // log t
}

Cox_Zph_Result :: struct {
	names:     []string, // the covariates, then "GLOBAL"
	tests:     []Test_Result, // score test per covariate (df 1), then the global test (df = covariates)
	transform: Cox_Zph_Transform,
	// one row per event, by stratum then time: plot y[, j] against x to see
	// how the effect of covariate j changes with time
	time:      []f64,
	x:         []f64, // the transformed event times
	y:         []f64, // scaled Schoenfeld residuals + β, rows x covariates (NaN where a covariate is constant in the stratum)
	stratum:   []int,
	var:       []f64, // covariates x covariates: the variance R's plot.cox.zph uses for its bands
}

// Tests the proportional hazards assumption of a Cox fit (R's cox.zph with
// terms = FALSE): for each covariate, the score test of adding
// x · g(t) to the model, with g the transformed time centred at its mean over
// the events; the global test adds all of them at once. A small p-value
// means the covariate's effect changes with time. Returns ok = false for a
// result without its data, or log transform with a time not above 0.
//
//     zph, _ := stats.cox_zph(&res)
//     defer stats.cox_zph_destroy(&zph)
//     for t, j in zph.tests {fmt.println(zph.names[j], t.statistic, t.p_value)}
cox_zph :: proc(
	r: ^Cox_Result,
	transform := Cox_Zph_Transform.Km,
	allocator := context.allocator,
) -> (
	res: Cox_Zph_Result,
	ok: bool,
) {
	d := &r.data
	n, p := len(d.time), len(r.params)
	if n == 0 || p == 0 || len(d.x) != p {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	m := _cox_model(d.time, d.event, d.x, _cox_fit_options(r))

	// transformed times of every row, centred at their mean over the events
	tt := make([]f64, n, ta)
	switch transform {
	case .Identity:
		copy(tt, d.time)
	case .Log:
		for t, i in d.time {
			if !(t > 0) {return {}, false}
			tt[i] = math.ln(t)
		}
	case .Rank:
		_rank(d.time, tt)
	case .Km:
		km := kaplan_meier(d.time, d.event, {entry = d.entry}, ta) or_return
		for t, i in d.time {
			s := 1.0 // survival at the last table time before t
			lo, hi := 0, len(km.time)
			for lo < hi {
				mid := (lo + hi) / 2
				if km.time[mid] < t {lo = mid + 1} else {hi = mid}
			}
			if lo > 0 {s = km.survival[lo - 1]}
			tt[i] = 1 - s
		}
	}
	gm: _Sum
	for e, i in d.event {if e {_sum_add(&gm, tt[i])}}
	gmean := _sum(gm) / f64(m.events)
	g := make([]f64, n, ta)
	for i in 0 ..< n {g[i] = tt[i] - gmean}

	u, imat := _cox_zph_info(&m, r.params, g)
	q := 2 * p
	res.names = make([]string, p + 1, allocator)
	for s, j in r.names {res.names[j] = strings.clone(s, allocator)}
	res.names[p] = strings.clone("GLOBAL", allocator)
	res.tests = make([]Test_Result, p + 1, allocator)
	sub := make([]f64, (p + 1) * (p + 1), ta)
	su := make([]f64, p + 1, ta)
	kk := make([]int, p + 1, ta)
	for j in 0 ..< p {
		for a in 0 ..< p {kk[a] = a}
		kk[p] = p + j
		for a in 0 ..= p {for b in 0 ..= p {sub[a * (p + 1) + b] = imat[kk[a] * q + kk[b]]}}
		slice.zero(su)
		su[p] = u[p + j]
		st, _ := _quad_form_inv(sub, su, p + 1)
		res.tests[j] = {
			statistic = st,
			df        = 1,
			p_value   = chi_squared_sf(Chi_Squared{1}, st),
		}
	}
	gu := make([]f64, q, ta)
	copy(gu[p:], u[p:])
	gs, _ := _quad_form_inv(imat, gu, q)
	res.tests[p] = {
		statistic = gs,
		df        = f64(p),
		p_value   = chi_squared_sf(Chi_Squared{f64(p)}, gs),
	}

	// used[s][j]: events of stratum s if covariate j varies in it, else 0
	labels := _int_labels(m.stratum, ta)
	ns := len(labels)
	used := make([]f64, ns * p, ta)
	for s, si in labels {
		first := -1
		ne := 0
		vary := make([]bool, p, ta)
		for i in 0 ..< n {
			if m.stratum[i] != s {continue}
			if d.event[i] {ne += 1}
			if first < 0 {first = i; continue}
			for j in 0 ..< p {if d.x[j][i] != d.x[j][first] {vary[j] = true}}
		}
		for j in 0 ..< p {used[si * p + j] = f64(ne) if vary[j] else 0}
	}
	vmean := make([]f64, p * p, ta)
	for j in 0 ..< p {
		for k in 0 ..< p {
			wt := 0.0
			for si in 0 ..< ns {wt += min(used[si * p + j], used[si * p + k])}
			vmean[j * p + k] = imat[j * q + k] / (wt if wt != 0 else 1)
		}
	}
	res.var = make([]f64, p * p, allocator)
	if !_spd_inverse(vmean, res.var, p) {for &v in res.var {v = math.nan_f64()}}

	rd := _cox_resid(&m, r.params)
	ev := _cox_event_rows(&m)
	ne := len(ev)
	res.transform = transform
	res.time = make([]f64, ne, allocator)
	res.x = make([]f64, ne, allocator)
	res.stratum = make([]int, ne, allocator)
	res.y = make([]f64, ne * p, allocator)
	idx := make([]int, p, ta)
	sm := make([]f64, p * p, ta)
	si := make([]f64, p * p, ta)
	for i, k in ev {
		res.time[k] = d.time[i]
		res.x[k] = tt[i]
		res.stratum[k] = m.stratum[i]
		sp, _ := slice.binary_search(labels, m.stratum[i])
		// the covariates used in this stratum: solve vmean[kk, kk] z = schoen[kk]
		nk := 0
		for j in 0 ..< p {if used[sp * p + j] > 0 {idx[nk] = j; nk += 1}}
		row := res.y[k * p:][:p]
		for j in 0 ..< p {row[j] = math.nan_f64()}
		if nk == 0 {continue}
		for a in 0 ..< nk {for b in 0 ..< nk {sm[a * nk + b] = vmean[idx[a] * p + idx[b]]}}
		if !_spd_inverse(sm[:nk * nk], si[:nk * nk], nk) {continue}
		for a in 0 ..< nk {
			z := 0.0
			for b in 0 ..< nk {z += si[a * nk + b] * rd.schoen[i * p + idx[b]]}
			row[idx[a]] = z + r.params[idx[a]]
		}
	}
	return res, true
}

cox_zph_destroy :: proc(r: ^Cox_Zph_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.tests, allocator)
	delete(r.time, allocator)
	delete(r.x, allocator)
	delete(r.y, allocator)
	delete(r.stratum, allocator)
	delete(r.var, allocator)
	r^ = {}
}

// ---------------------------------------------------------------------------

// the event rows by stratum, then time, then row (R's order)
@(private)
_cox_event_rows :: proc(m: ^_Cox_Model) -> []int {
	ev := make([dynamic]int, 0, m.events, context.temp_allocator)
	for i in 0 ..< m.n {if m.event[i] {append(&ev, i)}}
	context.user_ptr = m
	slice.sort_by(ev[:], proc(a, b: int) -> bool {
		c := (^_Cox_Model)(context.user_ptr)
		if c.stratum[a] != c.stratum[b] {return c.stratum[a] < c.stratum[b]}
		if c.time[a] != c.time[b] {return c.time[a] < c.time[b]}
		return a < b
	})
	return ev[:]
}

// the inverse information at β (NaN when singular)
@(private)
_cox_model_cov :: proc(m: ^_Cox_Model, beta: []f64) -> []f64 {
	p := m.p
	ev := _cox_eval(m, beta)
	v := make([]f64, p * p, context.temp_allocator)
	if !_spd_inverse(ev.info, v, p) {for &x in v {x = math.nan_f64()}}
	return v
}

@(private)
_Cox_Resid :: struct {
	mart:   []f64, // n
	score:  []f64, // n x p
	schoen: []f64, // n x p, filled for event rows
}

// Martingale, score and Schoenfeld residuals of every row, unweighted (R's
// agmart3, agscore3 and coxscho). One backward sweep: the cumulative hazard
// C(t) and Σ x̄(t) dC(t) are kept as Neumaier sums, and a row's residual is
// formed from their values when it joins and leaves the risk set, so its
// integral over (entry, time] is a difference of two accurate sums.
@(private)
_cox_resid :: proc(m: ^_Cox_Model, beta: []f64) -> (rd: _Cox_Resid) {
	ta := context.temp_allocator
	n, p := m.n, m.p
	rd.mart = make([]f64, n, ta)
	rd.score = make([]f64, n * p, ta)
	rd.schoen = make([]f64, n * p, ta)
	sc := make([]f64, n, ta) // exp(xcᵀβ)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
		sc[i] = math.exp(e)
	}
	cum: _Sum
	xh := make([]_Sum, p, ta)
	snap := make([]_Sum, n, ta) // C when the row joined
	xsnap := make([]_Sum, n * p, ta)
	s0: _Sum
	s1 := make([]_Sum, p, ta)
	t1 := make([]f64, p, ta)
	mean := make([]f64, p, ta)
	mh2 := make([]f64, p, ta)
	mh3 := make([]f64, p, ta)
	b1 := make([]f64, p, ta)
	live := make([dynamic]int, 0, ta) // rows of the stratum joined so far
	gone := make([]bool, n, ta)
	diff :: #force_inline proc(a, b: _Sum) -> f64 {return (a.s - b.s) + (a.c - b.c)}
	leave :: proc(
		rd: ^_Cox_Resid,
		i, p: int,
		sc: f64,
		xc: [][]f64,
		cum: _Sum,
		xh, snap, xsnap: []_Sum,
	) {
		dc := diff(cum, snap[i])
		rd.mart[i] -= sc * dc
		for j in 0 ..< p {
			rd.score[i * p + j] -= sc * (xc[j][i] * dc - diff(xh[j], xsnap[i * p + j]))
		}
	}
	finish :: proc(
		rd: ^_Cox_Resid,
		live: []int,
		gone: []bool,
		p: int,
		sc: []f64,
		xc: [][]f64,
		cum: _Sum,
		xh, snap, xsnap: []_Sum,
	) {
		for i in live {if !gone[i] {leave(rd, i, p, sc[i], xc, cum, xh, snap, xsnap)}}
	}
	sw := _Cox_Sweep {
		m = m,
	}
	for step in _cox_next(&sw) {
		if step.new_stratum {
			finish(&rd, live[:], gone, p, sc, m.xc, cum, xh, snap, xsnap)
			clear(&live)
			cum = {}
			s0 = {}
			slice.zero(xh)
			slice.zero(s1)
		}
		for i in step.remove {
			gone[i] = true
			leave(&rd, i, p, sc[i], m.xc, cum, xh, snap, xsnap)
			r := sc[i] * m.wt[i]
			_sum_add(&s0, -r)
			for j in 0 ..< p {_sum_add(&s1[j], -r * m.xc[j][i])}
		}
		t0, dw := 0.0, 0.0
		slice.zero(t1)
		d := 0
		for i in step.add {
			append(&live, i)
			snap[i] = cum
			copy(xsnap[i * p:][:p], xh)
			r := sc[i] * m.wt[i]
			_sum_add(&s0, r)
			for j in 0 ..< p {_sum_add(&s1[j], r * m.xc[j][i])}
			if !m.event[i] {continue}
			rd.mart[i] = 1
			d += 1
			dw += m.wt[i]
			t0 += r
			for j in 0 ..< p {t1[j] += r * m.xc[j][i]}
		}
		if d == 0 {continue}
		a0 := _sum(s0)
		for j in 0 ..< p {b1[j] = _sum(s1[j])}
		mh1 := 0.0
		slice.zero(mh2)
		slice.zero(mh3)
		if m.ties == .Breslow || d == 1 {
			h := dw / a0
			_sum_add(&cum, h)
			for j in 0 ..< p {
				mh3[j] = b1[j] / a0
				_sum_add(&xh[j], mh3[j] * h)
			}
		} else {
			wave := dw / f64(d)
			for l in 0 ..< d {
				a := f64(l) / f64(d)
				d2 := a0 - a * t0
				h := wave / d2
				_sum_add(&cum, h)
				mh1 += h * a
				for j in 0 ..< p {
					mean[j] = (b1[j] - a * t1[j]) / d2
					_sum_add(&xh[j], mean[j] * h)
					mh2[j] += mean[j] * h * a
					mh3[j] += mean[j] / f64(d)
				}
			}
		}
		// the events: their own jump counts only in Efron's share
		for i in step.add {
			if !m.event[i] {continue}
			rd.mart[i] += sc[i] * mh1
			for j in 0 ..< p {
				x := m.xc[j][i]
				rd.score[i * p + j] += (x - mh3[j]) + sc[i] * (x * mh1 - mh2[j])
				rd.schoen[i * p + j] = x - mh3[j]
			}
		}
	}
	finish(&rd, live[:], gone, p, sc, m.xc, cum, xh, snap, xsnap)
	return rd
}

// Score u and information (2p x 2p) of the model extended by x · g(t) at
// (β, 0), as R's zph1/zph2: block (1, 1) is the information at β, the
// others weight each event time's variance by g and g².
@(private)
_cox_zph_info :: proc(m: ^_Cox_Model, beta: []f64, g: []f64) -> (u, imat: []f64) {
	ta := context.temp_allocator
	n, p := m.n, m.p
	q := 2 * p
	r := make([]f64, n, ta)
	for i in 0 ..< n {
		e := 0.0
		for j in 0 ..< p {e += beta[j] * m.xc[j][i]}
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
	us := make([]_Sum, q, ta)
	is := make([]_Sum, q * q, ta)
	sw := _Cox_Sweep {
		m = m,
	}
	for step in _cox_next(&sw) {
		if step.new_stratum {
			s0 = {}
			slice.zero(s1)
			slice.zero(s2)
		}
		gt := g[step.add[0]]
		t0, dw := 0.0, 0.0
		slice.zero(t1)
		slice.zero(t2)
		d := 0
		for i in step.add {
			ri := r[i]
			_cox_risk_update(m, &s0, s1, s2, i, ri)
			if !m.event[i] {continue}
			d += 1
			dw += m.wt[i]
			t0 += ri
			for j in 0 ..< p {
				xj := m.xc[j][i]
				t1[j] += ri * xj
				_sum_add(&us[p + j], gt * m.wt[i] * xj)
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
			for j in 0 ..< p {
				mu[j] = (b1[j] - a * t1[j]) / a0
				_sum_add(&us[p + j], -c * gt * mu[j])
			}
			for j in 0 ..< p {
				for k in 0 ..= j {
					v := c * ((b2[j * p + k] - a * t2[j * p + k]) / a0 - mu[j] * mu[k])
					_sum_add(&is[j * q + k], v)
					_sum_add(&is[j * q + p + k], v * gt)
					if k != j {_sum_add(&is[k * q + p + j], v * gt)}
					_sum_add(&is[(p + j) * q + p + k], v * gt * gt)
				}
			}
		}
	}
	u = make([]f64, q, ta)
	imat = make([]f64, q * q, ta)
	for j in 0 ..< q {u[j] = _sum(us[j])}
	for j in 0 ..< p {
		for k in 0 ..= j {
			a := _sum(is[j * q + k])
			imat[j * q + k], imat[k * q + j] = a, a
			c := _sum(is[(p + j) * q + p + k])
			imat[(p + j) * q + p + k], imat[(p + k) * q + p + j] = c, c
		}
		for k in 0 ..< p {
			b := _sum(is[j * q + p + k])
			imat[j * q + p + k] = b
			imat[(p + k) * q + j] = b
		}
	}
	return u, imat
}

// The robust (sandwich) covariance: D'D with D the weighted dfbeta
// residuals summed per cluster (each row its own cluster when cluster is
// nil). cov holds the model covariance on entry and the robust one on
// return. Also R's robust score test: the score residuals at β = 0 summed
// per cluster, u' (T'T)⁻¹ u with u their total.
@(private)
_cox_robust :: proc(
	m: ^_Cox_Model,
	beta: []f64,
	cluster: []int,
	cov: []f64,
	score_test: ^Test_Result,
) {
	ta := context.temp_allocator
	n, p := m.n, m.p
	code := make([]int, n, ta)
	nc := n
	if cluster != nil {
		labels := _int_labels(cluster, ta)
		nc = len(labels)
		for i in 0 ..< n {code[i], _ = slice.binary_search(labels, cluster[i])}
	} else {
		for i in 0 ..< n {code[i] = i}
	}
	v := slice.clone(cov, ta)
	rd := _cox_resid(m, beta)
	dd := make([]f64, nc * p, ta)
	for i in 0 ..< n {
		for j in 0 ..< p {
			s := 0.0
			for l in 0 ..< p {s += rd.score[i * p + l] * v[l * p + j]}
			dd[code[i] * p + j] += m.wt[i] * s
		}
	}
	cross :: proc(a: []f64, nc, p: int, out: []f64) {
		for j in 0 ..< p {
			for k in 0 ..= j {
				s: _Sum
				for c in 0 ..< nc {_sum_add(&s, a[c * p + j] * a[c * p + k])}
				out[j * p + k], out[k * p + j] = _sum(s), _sum(s)
			}
		}
	}
	cross(dd, nc, p, cov)
	zero := make([]f64, p, ta)
	r0 := _cox_resid(m, zero)
	t0 := make([]f64, nc * p, ta)
	u := make([]f64, p, ta)
	for i in 0 ..< n {
		for j in 0 ..< p {
			s := m.wt[i] * r0.score[i * p + j]
			t0[code[i] * p + j] += s
			u[j] += s
		}
	}
	tt := make([]f64, p * p, ta)
	cross(t0, nc, p, tt)
	st, _ := _quad_form_inv(tt, u, p)
	score_test.statistic = st
	score_test.p_value = chi_squared_sf(Chi_Squared{f64(p)}, st)
}
