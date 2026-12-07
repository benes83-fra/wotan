package stats

import w "../core"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

// Model selection: information criteria and Akaike weights for any fitted
// model, and for GLMs R's single-term deletions and additions (drop1,
// add1) and stepwise selection by AIC or BIC (step, MASS's stepAIC).
//
// Terms. A GLM's columns are grouped into terms by their names: the
// indicator columns "g[T.a]", "g[T.b]" of a String predictor form the term
// "g", and a column named "a:b" (built by the caller, e.g. the product of
// two predictors) is the interaction of the terms a and b. Selection
// respects marginality as R does: a term is not dropped while an
// interaction containing it is in the model, and an interaction is not
// added before its lower-order terms (those of the scope) are in.

// AIC = -2 llf + 2 k, AICc = AIC + 2 k (k + 1) / (n - k - 1) (Inf when
// n <= k + 1), BIC = -2 llf + k ln n, HQIC = -2 llf + 2 k ln ln n, for a
// log-likelihood with k estimated parameters from n observations.
information_criteria :: proc(log_likelihood, k, n: f64) -> (aic, aicc, bic, hqic: f64) {
	m2 := -2 * log_likelihood
	aic = m2 + 2 * k
	aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf_f64(1)
	bic = m2 + k * math.ln(n)
	hqic = m2 + 2 * k * math.ln(math.ln(n))
	return
}

// Akaike weights of competing models from their information criteria
// (AIC, BIC, ...): exp(-Δ_i / 2) / Σ exp(-Δ_j / 2), Δ_i = IC_i - min IC.
// NaN entries get weight 0; ok is false when all are NaN or Inf.
akaike_weights :: proc(
	criteria: []f64,
	allocator := context.allocator,
) -> (
	weights: []f64,
	ok: bool,
) {
	lo := math.inf_f64(1)
	for v in criteria {if !math.is_nan(v) && v < lo {lo = v}}
	if math.is_inf(lo) || len(criteria) == 0 {return}
	weights = make([]f64, len(criteria), allocator)
	s: _Sum
	for v, i in criteria {
		if math.is_nan(v) {continue}
		weights[i] = math.exp(-(v - lo) / 2)
		_sum_add(&s, weights[i])
	}
	t := _sum(s)
	for &v in weights {v /= t}
	return weights, true
}

// R's extractAIC of a GLM: (edf, AIC_k) with edf the number of
// coefficients and AIC_k = -2 llf + k edf (+ 2 for an estimated
// dispersion), the log-likelihood as R's family aic computes it (Gamma,
// inverse Gaussian and non-identity Gaussian with the dispersion
// deviance / n; for the negative binomial theta is not counted, as
// MASS's extractAIC.negbin). k = 2 gives AIC, k = ln n BIC. For Gaussian,
// binomial and Poisson fits AIC_2 is the fit's aic; for Gamma and inverse
// Gaussian fits it differs (the fit's log-likelihood uses the Pearson
// dispersion, as statsmodels).
glm_extract_aic :: proc(r: ^Glm_Result, k := 2.0) -> (edf, aic: f64) {
	p := f64(len(r.params))
	return p, _glm_family_aic(r) + k * p
}

// Which test glm_drop1 and glm_add1 add to their tables.
Term_Test :: enum {
	None,
	LRT, // likelihood ratio (deviance difference / dispersion), chi-squared (R's "Chisq")
	F, // F test of the deviance change against the residual deviance
}

// One row of a glm_drop1 / glm_add1 table: the model without (with) one
// term; the first row ("<none>") is the model itself.
Term_Row :: struct {
	term:      string,
	df:        f64, // coefficients removed (added); NaN for <none>
	deviance:  f64,
	aic:       f64, // R's approximation for the refit (see glm_drop1)
	statistic: f64, // LRT or F (NaN without a test and for <none>)
	p_value:   f64,
}

Term_Table :: struct {
	rows:      []Term_Row,
	allocator: mem.Allocator,
}

term_table_destroy :: proc(t: ^Term_Table) {
	for r in t.rows {delete(r.term, t.allocator)}
	delete(t.rows, t.allocator)
	t^ = {}
}

// Single-term deletions (R's drop1.glm): the fit refitted without each
// term that marginality allows to drop. As in R, the AIC of a refit is the
// fit's AIC plus the change of n ln(deviance / n) (Gaussian) or
// deviance / dispersion (the fit's dispersion) plus k times the change of
// coefficients; for a negative binomial alpha is held at the fit's value.
// A term whose refit has collinear columns (which glm refuses; R drops the
// aliased ones) gets a row of NaN, and glm_step passes over it.
glm_drop1 :: proc(
	r: ^Glm_Result,
	test := Term_Test.None,
	k := 2.0,
	allocator := context.allocator,
) -> (
	table: Term_Table,
	ok: bool,
) {
	if r.data.y == nil {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	pool := _pool_of(r, nil, nil)
	model := _model_terms(&pool, r)
	drop := _droppable(&pool, model[:], nil)
	return _glm_term_table(r, &pool, model[:], drop[:], true, test, k, allocator)
}

// Single-term additions (R's add1.glm): the fit refitted with each term of
// the candidate columns x (named by names, grouped into terms as above)
// that marginality allows to add. AIC as in glm_drop1.
glm_add1 :: proc(
	r: ^Glm_Result,
	x: [][]f64,
	names: []string,
	test := Term_Test.None,
	k := 2.0,
	allocator := context.allocator,
) -> (
	table: Term_Table,
	ok: bool,
) {
	if r.data.y == nil || len(x) != len(names) || len(x) == 0 {return}
	for c in x {if len(c) != r.n || !_all_finite(c) {return}}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	pool := _pool_of(r, x, names)
	model := _model_terms(&pool, r)
	add := _addable(&pool, model[:])
	return _glm_term_table(r, &pool, model[:], add[:], false, test, k, allocator)
}

Step_Direction :: enum {
	Default, // Both when candidate columns are given, else Backward (R's step)
	Both,
	Backward,
	Forward,
}

Step_Options :: struct {
	direction: Step_Direction,
	k:         Maybe(f64), // penalty per coefficient: nil = 2 (AIC); ln n gives BIC
	keep:      []string, // terms that stay in the model (R's lower scope)
	max_steps: int, // 0 = 1000
}

// One step of the path (R's step()$anova): the change, the change in
// residual df and deviance, and the model after it.
Step_Entry :: struct {
	change:            string, // "" for the start, "- term" or "+ term"
	df:                f64, // change of residual df (NaN at the start)
	deviance:          f64, // |change of deviance| (NaN at the start)
	residual_df:       f64,
	residual_deviance: f64,
	aic:               f64, // glm_extract_aic of the model, with k
}

Step_Result :: struct {
	fit:       Glm_Result, // the selected model
	path:      []Step_Entry,
	allocator: mem.Allocator,
}

step_result_destroy :: proc(s: ^Step_Result) {
	glm_destroy(&s.fit, s.allocator)
	for e in s.path {delete(e.change, s.allocator)}
	delete(s.path, s.allocator)
	s^ = {}
}

// Stepwise selection by AIC (R's step, MASS's stepAIC) from the fit r: at
// each step the deletion or addition with the lowest AIC (glm_drop1 /
// glm_add1) is made, until no change lowers it. The candidates for
// addition are the fit's own terms and the terms of the columns x (named
// by names); terms in options.keep are never dropped. Use options.k =
// ln n for BIC.
//
//     sel, _ := stats.glm_step(&full)
//     defer stats.step_result_destroy(&sel)
//     fmt.println(sel.fit.names)
glm_step :: proc(
	r: ^Glm_Result,
	x: [][]f64 = nil,
	names: []string = nil,
	options := Step_Options{},
	allocator := context.allocator,
) -> (
	res: Step_Result,
	ok: bool,
) {
	if r.data.y == nil || len(x) != len(names) {return}
	for c in x {if len(c) != r.n || !_all_finite(c) {return}}
	k := options.k.? or_else 2
	if !(k >= 0) || math.is_inf(k) {return}
	direction := options.direction
	if direction == .Default {direction = .Both if len(x) > 0 else .Backward}
	backward := direction == .Both || direction == .Backward
	forward := direction == .Both || direction == .Forward
	max_steps := options.max_steps if options.max_steps > 0 else 1000

	w.TEMP_GUARD(ignore = _is_temp(allocator))
	pool := _pool_of(r, x, names)
	model := _model_terms(&pool, r)
	for kn in options.keep {
		found := false
		for t in pool.terms {if t.name == kn {found = true}}
		if !found {return}
	}

	// the current fit, owned by allocator
	fit := _glm_refit(r, &pool, model[:], false, allocator) or_return
	path := make([dynamic]Step_Entry, 0, 8, allocator)
	edf, b_aic := glm_extract_aic(&fit, k)
	append(
		&path,
		Step_Entry {
			change = strings.clone("", allocator),
			df = math.nan_f64(),
			deviance = math.nan_f64(),
			residual_df = f64(fit.n) - edf,
			residual_deviance = fit.deviance,
			aic = b_aic,
		},
	)
	ok = true
	for _ in 0 ..< max_steps {
		aic := b_aic
		best_term := -1
		best_is_drop := false
		best_val := math.inf_f64(1)
		none_val := math.nan_f64()
		{
			w.TEMP_GUARD()
			if backward {
				drop := _droppable(&pool, model[:], options.keep)
				if len(drop) > 0 {
					tab, tok := _glm_term_table(
						&fit,
						&pool,
						model[:],
						drop[:],
						true,
						.None,
						k,
						context.temp_allocator,
					)
					if !tok {ok = false; break}
					none_val = tab.rows[0].aic
					for row, i in tab.rows[1:] {
						if row.aic <
						   best_val {best_val, best_term, best_is_drop = row.aic, drop[i], true} 	// NaN never wins
					}
				}
			}
			if forward {
				add := _addable(&pool, model[:])
				if len(add) > 0 {
					tab, tok := _glm_term_table(
						&fit,
						&pool,
						model[:],
						add[:],
						false,
						.None,
						k,
						context.temp_allocator,
					)
					if !tok {ok = false; break}
					none_val = tab.rows[0].aic
					for row, i in tab.rows[1:] {
						if row.aic <
						   best_val {best_val, best_term, best_is_drop = row.aic, add[i], false}
					}
				}
			}
		}
		// <none> comes first in R's ordering: a tie keeps the model
		if best_term < 0 || math.is_nan(none_val) || !(best_val < none_val) {break}
		if best_is_drop {
			for t, i in model {if t == best_term {ordered_remove(&model, i); break}}
		} else {
			append(&model, best_term)
		}
		new_fit, fok := _glm_refit(r, &pool, model[:], false, allocator)
		if !fok {ok = false; break}
		glm_destroy(&fit, allocator)
		fit = new_fit
		e2, a2 := glm_extract_aic(&fit, k)
		if a2 >= aic + 1e-7 {break} 	// R: kept, but not recorded in the path
		prev := path[len(path) - 1]
		append(
			&path,
			Step_Entry {
				change = strings.concatenate(
					{"- " if best_is_drop else "+ ", pool.terms[best_term].name},
					allocator,
				),
				df = (f64(fit.n) - e2) - prev.residual_df,
				deviance = abs(fit.deviance - prev.residual_deviance),
				residual_df = f64(fit.n) - e2,
				residual_deviance = fit.deviance,
				aic = a2,
			},
		)
		b_aic = a2
	}
	if !ok {
		glm_destroy(&fit, allocator)
		for e in path {delete(e.change, allocator)}
		delete(path)
		return {}, false
	}
	return Step_Result{fit = fit, path = path[:], allocator = allocator}, true
}

// ---------------------------------------------------------------------------
// internals

// A term: columns of the pool, its components (sorted, for marginality)
@(private = "file")
_Term :: struct {
	name:  string,
	comps: []string,
	cols:  [dynamic]int,
}

// all candidate columns (the fit's, without the intercept, then x) and
// their terms (temp allocator)
@(private = "file")
_Pool :: struct {
	cols:  [][]f64,
	names: []string,
	terms: [dynamic]_Term,
}

// the term name of a column name: components with their "[T.level]"
// removed, joined by ':'
@(private)
_term_name :: proc(
	col_name: string,
	allocator := context.temp_allocator,
) -> (
	name: string,
	comps: []string,
) {
	parts := strings.split(col_name, ":", context.temp_allocator)
	cs := make([]string, len(parts), allocator)
	for p, i in parts {
		c := p
		if b := strings.index(p, "[T."); b > 0 && strings.has_suffix(p, "]") {c = p[:b]}
		cs[i] = c
	}
	name = strings.join(cs, ":", allocator)
	slice.sort(cs)
	return name, cs
}

@(private = "file")
_pool_of :: proc(r: ^Glm_Result, x: [][]f64, names: []string) -> _Pool {
	ta := context.temp_allocator
	n := r.n
	first := 1 if r.intercept else 0
	p := len(r.params)
	nc := p - first + len(x)
	pool := _Pool {
		cols  = make([][]f64, nc, ta),
		names = make([]string, nc, ta),
		terms = make([dynamic]_Term, 0, nc, ta),
	}
	for j in first ..< p {
		pool.cols[j - first] = r.data.x[j * n:(j + 1) * n]
		pool.names[j - first] = r.names[j]
	}
	for c, i in x {
		pool.cols[p - first + i] = c
		pool.names[p - first + i] = names[i]
	}
	for nm, ci in pool.names {
		tn, comps := _term_name(nm)
		t := -1
		for &term, ti in pool.terms {if term.name == tn || slice.equal(term.comps, comps) {t = ti}}
		if t < 0 {
			append(
				&pool.terms,
				_Term{name = tn, comps = comps, cols = make([dynamic]int, 0, 2, ta)},
			)
			t = len(pool.terms) - 1
		}
		append(&pool.terms[t].cols, ci)
	}
	return pool
}

// the terms of the fit (in the pool order)
@(private = "file")
_model_terms :: proc(pool: ^_Pool, r: ^Glm_Result) -> [dynamic]int {
	first := 1 if r.intercept else 0
	nfit := len(r.params) - first
	m := make([dynamic]int, 0, len(pool.terms), context.temp_allocator)
	for t, ti in pool.terms {if t.cols[0] < nfit {append(&m, ti)}}
	return m
}

// a's components are a proper subset of b's
@(private = "file")
_contained :: proc(a, b: ^_Term) -> bool {
	if len(a.comps) >= len(b.comps) {return false}
	for c in a.comps {if !slice.contains(b.comps, c) {return false}}
	return true
}

// model terms that no other model term contains and that are not kept
@(private = "file")
_droppable :: proc(pool: ^_Pool, model: []int, keep: []string) -> [dynamic]int {
	out := make([dynamic]int, 0, len(model), context.temp_allocator)
	for t in model {
		if slice.contains(keep, pool.terms[t].name) {continue}
		inside := false
		for u in model {if u != t && _contained(&pool.terms[t], &pool.terms[u]) {inside = true}}
		if !inside {append(&out, t)}
	}
	return out
}

// pool terms not in the model whose lower-order pool terms are all in it
@(private = "file")
_addable :: proc(pool: ^_Pool, model: []int) -> [dynamic]int {
	out := make([dynamic]int, 0, len(pool.terms), context.temp_allocator)
	for &t, ti in pool.terms {
		if slice.contains(model, ti) {continue}
		ok := true
		for &u, ui in pool.terms {
			if _contained(&u, &t) && !slice.contains(model, ui) {ok = false}
		}
		if ok {append(&out, ti)}
	}
	return out
}

// the fit of r's data with the terms in model (in that order); with
// fixed_alpha a negative binomial keeps r's alpha
@(private = "file")
_glm_refit :: proc(
	r: ^Glm_Result,
	pool: ^_Pool,
	model: []int,
	fixed_alpha: bool,
	allocator: mem.Allocator,
) -> (
	res: Glm_Result,
	ok: bool,
) {
	ta := context.temp_allocator
	n := r.n
	cols := make([dynamic][]f64, 0, 8, ta)
	names := make([dynamic]string, 0, 8, ta)
	if r.intercept {append(&cols, r.data.x[:n])}
	for t in model {
		for c in pool.terms[t].cols {
			append(&cols, pool.cols[c])
			append(&names, pool.names[c])
		}
	}
	if len(cols) == 0 || n <= len(cols) {return}
	opts := r.data.options
	if fixed_alpha && r.family == .Negative_Binomial {opts.alpha = r.alpha}
	m := _Glm_Model {
		family    = r.family,
		link      = r.link,
		max_iter  = opts.max_iter if opts.max_iter > 0 else 100,
		offset    = r.data.offset,
		prior     = r.data.prior,
		y         = r.data.y,
		yc        = r.data.y_complement,
		counts    = r.data.counts,
		cols      = cols[:],
		intercept = r.intercept,
	}
	return _glm_fit_model(&m, names[:], r.family, opts, allocator)
}

// R's family aic (-2 llf + 2 for an estimated dispersion), with the
// dispersion deviance / n where R uses it
@(private)
_glm_family_aic :: proc(r: ^Glm_Result) -> f64 {
	nf := f64(r.n)
	dev := r.deviance
	#partial switch r.family {
	case .Gaussian:
		return nf * (math.ln(2 * math.PI * dev / nf) + 1) + 2
	case .Gamma:
		disp := dev / nf
		s: _Sum
		for i in 0 ..< r.n {
			y, mu := r.data.y[i], r.fitted[i]
			shape := 1 / disp
			// log density of Gamma(shape, scale = mu disp)
			l :=
				(shape - 1) * math.ln(y) -
				y / (mu * disp) -
				log_gamma(shape) -
				shape * math.ln(mu * disp)
			_sum_add(&s, l)
		}
		return -2 * _sum(s) + 2
	case .Inverse_Gaussian:
		disp := dev / nf
		sl: _Sum
		for y in r.data.y {_sum_add(&sl, math.ln(y))}
		return nf * (math.ln(disp * 2 * math.PI) + 1) + 3 * _sum(sl) + 2
	}
	// binomial, Poisson: the fit's log-likelihood; negative binomial without theta
	return -2 * r.log_likelihood
}

// the drop1 / add1 table over the terms cand (dropped from or added to model)
@(private = "file")
_glm_term_table :: proc(
	r: ^Glm_Result,
	pool: ^_Pool,
	model: []int,
	cand: []int,
	dropping: bool,
	test: Term_Test,
	k: f64,
	allocator: mem.Allocator,
) -> (
	table: Term_Table,
	ok: bool,
) {
	ta := context.temp_allocator
	ns := len(cand)
	dfs := make([]f64, ns + 1, ta)
	dev := make([]f64, ns + 1, ta)
	dfs[0], dev[0] = f64(len(r.params)), r.deviance
	for t, i in cand {
		sub := make([dynamic]int, 0, len(model) + 1, ta)
		for u in model {if !dropping || u != t {append(&sub, u)}}
		if !dropping {append(&sub, t)}
		z, zok := _glm_refit(r, pool, sub[:], true, ta)
		if !zok {
			// collinear columns (an empty interaction cell): glm refuses
			// them, R gives the term 0 df and step leaves it out
			dfs[i + 1], dev[i + 1] = math.nan_f64(), math.nan_f64()
			continue
		}
		dfs[i + 1] = f64(len(z.params))
		dev[i + 1] = z.deviance
	}
	nf := f64(r.n)
	gaussian := r.family == .Gaussian
	disp := r.scale
	loglik := make([]f64, ns + 1, ta)
	aic := make([]f64, ns + 1, ta)
	for i in 0 ..= ns {
		loglik[i] = nf * math.ln(dev[i] / nf) if gaussian else dev[i] / disp
		aic[i] = loglik[i] + k * dfs[i]
	}
	_, a0 := glm_extract_aic(r, k)
	shift := a0 - aic[0]
	rdf := r.df_resid
	table = Term_Table {
		rows      = make([]Term_Row, ns + 1, allocator),
		allocator = allocator,
	}
	nan := math.nan_f64()
	for i in 0 ..= ns {
		row := &table.rows[i]
		row.term = strings.clone("<none>" if i == 0 else pool.terms[cand[i - 1]].name, allocator)
		row.deviance = dev[i]
		row.aic = aic[i] + shift
		row.df = nan
		row.statistic = nan
		row.p_value = nan
		if i == 0 {continue}
		d := (dfs[0] - dfs[i]) if dropping else (dfs[i] - dfs[0])
		row.df = d
		switch test {
		case .None:
		case .LRT:
			s := max(0, loglik[i] - loglik[0]) if dropping else max(0, loglik[0] - loglik[i])
			row.statistic = s
			row.p_value = chi_squared_sf(Chi_Squared{d}, s)
		case .F:
			if dropping {
				rms := dev[0] / rdf
				f := (max(0, dev[i] - dev[0]) / d) / rms
				row.statistic = f
				row.p_value = fisher_f_sf(Fisher_F{d, rdf}, f)
			} else {
				f := max(0, (dev[0] - dev[i]) / d) / (dev[i] / (rdf - d))
				row.statistic = f
				row.p_value = fisher_f_sf(Fisher_F{d, rdf - d}, f)
			}
		}
	}
	return table, true
}
