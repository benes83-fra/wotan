package bayes

import w "../core"
import "../util"
import "core:math"
import "core:mem"

// ============================================================================
// Average predictions, comparisons and slopes of a fitted GLM
// ============================================================================
// As R's marginaleffects (avg_predictions, avg_comparisons, avg_slopes) on a
// brms fit: for every posterior draw, the model's prediction is computed for
// each row of the data with some predictors set to chosen values, and
// averaged over the rows. The draws of that average are the posterior of the
// effect, so its interval needs no delta method.
// - the response scale: the mean E[y] (lognormal: with σ; zero-inflated
//   and hurdle: with π); categorical: the probability of every category;
// - the link scale (options.link): the linear predictor η (categorical: η_1
//   .. η_{K-1}, the log odds against category 0);
// - each row keeps its group-level effects, smooth terms, offset and its
//   predictors of σ and π; with options.no_groups the group-level effects
//   are left out (the population level, brms's re_formula = NA).

// Sets column `column` (0 .. p-1) of every row to value, or with shift to
// its observed value plus value.
Glm_Set :: struct {
	column: int,
	value:  f64,
	shift:  bool,
}

Glm_Effect_Options :: struct {
	rows:      []int, // the rows to average over (nil = all)
	link:      bool, // on the scale of the linear predictor
	no_groups: bool, // without the group-level effects
	ratio:     bool, // comparisons: the ratio of the two averages instead of their difference (not with link)
	step:      f64, // slopes: the step h of the central difference (0 = 1e-4 sd of the column)
	prob:      f64, // the summaries' intervals (0 = 0.95)
}

// An effect: its draws and their summary, per output (one, or per category
// of a categorical fit)
Glm_Effect :: struct {
	outputs:   int, // 1; categorical: K (response scale) or K-1 (link)
	draws:     []f64, // S x outputs, row-major
	summary:   []Draws_Summary, // per output: mean, sd, median, intervals
	allocator: mem.Allocator,
}

bayes_glm_effect_destroy :: proc(e: ^Glm_Effect) {
	delete(e.draws, e.allocator)
	delete(e.summary, e.allocator)
	e^ = {}
}

// The average prediction over the rows with the predictors in set held at
// their values (set nil: the rows as observed, the mean fitted value).
// ok = false for a column out of range, a value not finite, a row out of
// range, or prob outside (0, 1).
bayes_glm_avg_prediction :: proc(
	fit: ^Bayes_Glm,
	set: []Glm_Set = nil,
	options := Glm_Effect_Options{},
	allocator := context.allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	_eff_check(fit, set, options) or_return
	return _eff_run(fit, {set, nil}, {}, .Prediction, -1, options, allocator)
}

// The average of the prediction with the predictors set as in to, minus
// (or with options.ratio, divided by) the average with them set as in
// from: for example from = {{j, 0, false}}, to = {{j, 1, false}} compares a
// treatment indicator's two values, to = {{j, 1, true}} alone the change of
// x_j by one unit from the observed values. ok = false as for
// bayes_glm_avg_prediction, or ratio on the link scale.
bayes_glm_avg_comparison :: proc(
	fit: ^Bayes_Glm,
	from: []Glm_Set,
	to: []Glm_Set,
	options := Glm_Effect_Options{},
	allocator := context.allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	_eff_check(fit, from, options) or_return
	_eff_check(fit, to, options) or_return
	if options.ratio && options.link {return}
	return _eff_run(
		fit,
		{from, to},
		{},
		.Ratio if options.ratio else .Difference,
		-1,
		options,
		allocator,
	)
}

// The average over the rows of the derivative of the prediction by
// predictor column (0 .. p-1), by central differences with step
// options.step (0: 1e-4 sd of the column). On the link scale, without
// varying slopes of the column, this is its coefficient. ok = false for a
// column out of range or a step not positive, else as
// bayes_glm_avg_prediction.
bayes_glm_avg_slope :: proc(
	fit: ^Bayes_Glm,
	column: int,
	options := Glm_Effect_Options{},
	allocator := context.allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	m := &fit.model
	if column < 0 || column >= m.p {return}
	_eff_check(fit, nil, options) or_return
	h := options.step
	if h == 0 {
		v := 0.0
		for i in 0 ..< m.n {v += m.x[i * m.p + column] * m.x[i * m.p + column]}
		h = 1e-4 * math.sqrt(v / f64(max(m.n - 1, 1)))
	}
	if !(h > 0) || !_finite1(h) {return}
	from := []Glm_Set{{column, -h / 2, true}}
	to := []Glm_Set{{column, h / 2, true}}
	return _eff_run(fit, {from, to}, {}, .Slope, h, options, allocator)
}

// bayes_glm_avg_prediction with the rows' predictors replaced by the rows of
// x: len(rows) x p row-major, for the rows of options.rows (nil: all n rows
// of the fit), such as a counterfactual design of stats.model_matrix_new
// with a variable set for every row (an interaction then changes with it).
// Each row keeps its group-level effects, smooth terms, offset and
// predictors of σ and π. ok = false for x of the wrong size or values not
// finite, else as bayes_glm_avg_prediction.
bayes_glm_avg_prediction_at :: proc(
	fit: ^Bayes_Glm,
	x: []f64,
	options := Glm_Effect_Options{},
	allocator := context.allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	_eff_check(fit, nil, options) or_return
	_eff_design_ok(fit, x, options) or_return
	return _eff_run(fit, {}, {x, nil}, .Prediction, -1, options, allocator)
}

// bayes_glm_avg_comparison between two designs: the average with x_to minus
// (ratio: over) the average with x_from, each len(rows) x p as in
// bayes_glm_avg_prediction_at
bayes_glm_avg_comparison_at :: proc(
	fit: ^Bayes_Glm,
	x_from: []f64,
	x_to: []f64,
	options := Glm_Effect_Options{},
	allocator := context.allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	_eff_check(fit, nil, options) or_return
	_eff_design_ok(fit, x_from, options) or_return
	_eff_design_ok(fit, x_to, options) or_return
	if options.ratio && options.link {return}
	return _eff_run(
		fit,
		{},
		{x_from, x_to},
		.Ratio if options.ratio else .Difference,
		-1,
		options,
		allocator,
	)
}

// bayes_glm_avg_slope between two designs that differ by a variable's step
// h (x_lo at its value - h/2, x_hi at + h/2, e.g. two model_matrix_new with
// shifts): (average at x_hi - average at x_lo) / h. ok = false for h not
// positive, else as bayes_glm_avg_comparison_at.
bayes_glm_avg_slope_at :: proc(
	fit: ^Bayes_Glm,
	x_lo: []f64,
	x_hi: []f64,
	h: f64,
	options := Glm_Effect_Options{},
	allocator := context.allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	if !(h > 0) || !_finite1(h) {return}
	_eff_check(fit, nil, options) or_return
	_eff_design_ok(fit, x_lo, options) or_return
	_eff_design_ok(fit, x_hi, options) or_return
	return _eff_run(fit, {}, {x_lo, x_hi}, .Slope, h, options, allocator)
}

@(private = "file")
_eff_design_ok :: proc(fit: ^Bayes_Glm, x: []f64, o: Glm_Effect_Options) -> bool {
	nrows := len(o.rows) if o.rows != nil else fit.model.n
	if len(x) != nrows * fit.model.p {return false}
	for v in x {if !_finite1(v) {return false}}
	return true
}

@(private = "file")
_Eff_Kind :: enum {
	Prediction,
	Difference,
	Ratio,
	Slope,
}

@(private = "file")
_eff_check :: proc(fit: ^Bayes_Glm, set: []Glm_Set, o: Glm_Effect_Options) -> bool {
	m := &fit.model
	for s in set {if s.column < 0 || s.column >= m.p || !_finite1(s.value) {return false}}
	for r in o.rows {if r < 0 || r >= m.n {return false}}
	prob := o.prob if o.prob != 0 else 0.95
	return prob > 0 && prob < 1 && fit.sample.chains * fit.sample.draws >= 2
}

@(private = "file")
_eff_run :: proc(
	fit: ^Bayes_Glm,
	sets: [2][]Glm_Set,
	designs: [2][]f64,
	kind: _Eff_Kind,
	h: f64,
	o: Glm_Effect_Options,
	allocator: mem.Allocator,
) -> (
	e: Glm_Effect,
	ok: bool,
) {
	m := &fit.model
	cat := m.family == .Categorical
	K := m.categories
	nout := 1
	if cat {nout = K - 1 if o.link else K}
	S := fit.sample.chains * fit.sample.draws
	e.outputs = nout
	e.allocator = allocator
	e.draws = make([]f64, S * nout, allocator)
	Job :: struct {
		fit:     ^Bayes_Glm,
		sets:    [2][]Glm_Set,
		designs: [2][]f64,
		kind:    _Eff_Kind,
		h:       f64,
		o:       Glm_Effect_Options,
		nout:    int,
		draws:   []f64,
	}
	jb := Job{fit, sets, designs, kind, h, o, nout, e.draws}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		fit := jb.fit
		m := &fit.model
		nout := jb.nout
		w.TEMP_GUARD()
		ta := context.temp_allocator
		sc := _eff_scratch(fit, ta)
		avg := [2][]f64{make([]f64, nout, ta), make([]f64, nout, ta)}
		val := make([]f64, max(nout, m.categories), ta)
		sides := 1 if jb.kind == .Prediction else 2
		nrows := len(jb.o.rows) if jb.o.rows != nil else m.n
		for s in begin ..< end {
			d0 := fit.draws[s * fit.q:(s + 1) * fit.q]
			for side in 0 ..< sides {
				for &v in avg[side] {v = 0}
				for r in 0 ..< nrows {
					i := jb.o.rows[r] if jb.o.rows != nil else r
					xd := jb.designs[side]
					_eff_row(
						fit,
						d0,
						i,
						jb.sets[side],
						xd[r * m.p:(r + 1) * m.p] if xd != nil else nil,
						jb.o,
						&sc,
						val,
					)
					for k in 0 ..< nout {avg[side][k] += val[k]}
				}
				for k in 0 ..< nout {avg[side][k] /= f64(nrows)}
			}
			out := jb.draws[s * nout:(s + 1) * nout]
			for k in 0 ..< nout {
				switch jb.kind {
				case .Prediction:
					out[k] = avg[0][k]
				case .Difference:
					out[k] = avg[1][k] - avg[0][k]
				case .Ratio:
					out[k] = avg[1][k] / avg[0][k]
				case .Slope:
					out[k] = (avg[1][k] - avg[0][k]) / jb.h
				}
			}
		}
	}
	util.parallel_for(S, &jb, body)

	prob := o.prob if o.prob != 0 else 0.95
	e.summary = make([]Draws_Summary, nout, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	col := make([]f64, S, context.temp_allocator)
	for k in 0 ..< nout {
		for s in 0 ..< S {col[s] = e.draws[s * nout + k]}
		sok: bool
		e.summary[k], sok = summarize_draws(col, prob)
		if !sok {
			bayes_glm_effect_destroy(&e)
			return {}, false
		}
	}
	return e, true
}

// per-thread scratch of _eff_row
@(private = "file")
_Eff_Scratch :: struct {
	xr, ar, zr, dr, etas: []f64,
}

@(private = "file")
_eff_scratch :: proc(fit: ^Bayes_Glm, a: mem.Allocator) -> _Eff_Scratch {
	m := &fit.model
	return {
		xr = make([]f64, m.p, a),
		ar = make([]f64, m.aux_p, a),
		zr = make([]f64, m.zi_p, a),
		dr = make([]f64, fit.q, a),
		etas = make([]f64, max(m.categories, 1), a),
	}
}

// the prediction of row i at draw d0 with the predictors set: nout values
// into out
@(private = "file")
_eff_row :: proc(
	fit: ^Bayes_Glm,
	d0: []f64,
	i: int,
	set: []Glm_Set,
	xd: []f64, // the row's predictors instead of the fit's (nil: the fit's)
	o: Glm_Effect_Options,
	sc: ^_Eff_Scratch,
	out: []f64,
) {
	m := &fit.model
	p := m.p
	xr := sc.xr
	if xd != nil {copy(xr, xd)} else {for j in 0 ..< p {xr[j] = m.x[i * p + j] + m.x_mean[j]}}
	for st in set {xr[st.column] = xr[st.column] + st.value if st.shift else st.value}
	for j in 0 ..< m.aux_p {sc.ar[j] = m.aux_x[i * m.aux_p + j] + m.aux_x_mean[j]}
	d := _glm_aux_draw(fit, d0, sc.ar, sc.dr)
	// the parts of η that do not depend on x: offset and smooth terms
	base := m.offset[i] if m.offset != nil else 0
	for &t, k in m.smooths {
		xv := t.xc[i] + t.center if t.kind == .Spline else 0
		base += _glm_smooth_value(&t, fit.smooths[k], d, t.basis[i * t.k:(i + 1) * t.k], xv)
	}
	group_part :: proc(t: ^Glm_Term_Index, d: []f64, xr: []f64, g: int) -> f64 {
		u := d[t.u + g * t.d:t.u + (g + 1) * t.d]
		v := 0.0
		for a in 0 ..< t.d {
			wv: f64
			if t.intercept {wv = 1 if a == 0 else xr[t.slopes[a - 1]]} else {wv = xr[t.slopes[a]]}
			v += wv * u[a]
		}
		return v
	}
	if m.family == .Categorical {
		K := m.categories
		etas := sc.etas
		etas[0] = 0
		for k in 1 ..< K {etas[k] = _glm_eta_natural(fit, d, xr, k - 1)}
		if !o.no_groups {
			for &t, ti in fit.terms {etas[t.category] += group_part(&t, d, xr, m.terms[ti].groups[i])}
		}
		if o.link {
			copy(out[:K - 1], etas[1:K])
		} else {
			_softmax_into(etas[:K], out[:K])
		}
		return
	}
	eta := _glm_eta_natural(fit, d, xr) + base
	if !o.no_groups {
		for &t, ti in fit.terms {eta += group_part(&t, d, xr, m.terms[ti].groups[i])}
	}
	if o.link {
		out[0] = eta
		return
	}
	zi := 0.0
	if fit.zi_index >= 0 {
		for j in 0 ..< m.zi_p {sc.zr[j] = m.zi_x[i * m.zi_p + j] + m.zi_x_mean[j]}
		zi = _glm_zi_natural(fit, d, sc.zr)
	}
	out[0] = _glm_mean_at(fit, d, eta, zi)
}
