package bayes

import w "../core"
import "core:math"

// The categorical family of bayes_glm (multinomial logit): categories y =
// 0 .. K-1 with
//
//     P(y = k) = e^{η_k} / Σ_l e^{η_l},   η_0 = 0,
//     η_k = α_k + Σ_j β_kj x_j + Σ_t z_t · u_t,k   (k = 1 .. K-1),
//
// as brms's categorical() and stats.mnlogit: every category but the
// baseline 0 has its own intercept, slopes and copy of every group-level
// term (its own τ, correlations and effects). The coefficients compare a
// category with the baseline on the log-odds scale.

// the linear predictors of row i into eta (K values, η_0 = 0); returns
// log P(y_i)
@(private)
_glm_cat_eta :: proc(m: ^Bayes_Glm_Model, s: ^_Glm_State, i: int, eta: []f64) -> f64 {
	p, K := m.p, m.categories
	row := m.x[i * p:(i + 1) * p]
	eta[0] = 0
	for k in 1 ..< K {
		e := s.cut[k - 1]
		b := s.beta[(k - 1) * p:][:p]
		for j in 0 ..< p {e += b[j] * row[j]}
		eta[k] = e
	}
	for &t, ti in m.terms {
		g := t.groups[i]
		v := 0.0
		for a in 0 ..< t.d {v += _term_weight(m, &t, i, a) * s.U[ti][g * t.d + a]}
		eta[t.block + 1] += v
	}
	return eta[int(m.y[i])] - _log_sum_exp_slice(eta)
}

// log Σ e^{v_k}
@(private)
_log_sum_exp_slice :: proc(v: []f64) -> f64 {
	mx := v[0]
	for x in v {mx = max(mx, x)}
	if math.is_inf(mx, 0) {return mx}
	s := 0.0
	for x in v {s += math.exp(x - mx)}
	return mx + math.ln(s)
}

// rows begin ..< end of the categorical likelihood into acc: dℓ/dη_k =
// 1[y = k] - P(y = k)
@(private)
_glm_cat_rows :: proc(
	m: ^Bayes_Glm_Model,
	s: ^_Glm_State,
	begin, end: int,
	acc: ^_Glm_Acc,
	with_grad: bool,
) {
	p, K := m.p, m.categories
	w.TEMP_GUARD()
	eta := make([]f64, K, context.temp_allocator)
	de := make([]f64, K, context.temp_allocator)
	for i in begin ..< end {
		l := _glm_cat_eta(m, s, i, eta)
		acc.ll += l
		if !with_grad {continue}
		y := int(m.y[i])
		lse := eta[y] - l
		row := m.x[i * p:(i + 1) * p]
		for k in 1 ..< K {
			dk := (1 if k == y else 0) - math.exp(eta[k] - lse)
			de[k] = dk
			acc.gcut[k - 1] += dk
			gb := acc.gbeta[(k - 1) * p:][:p]
			for j in 0 ..< p {gb[j] += dk * row[j]}
		}
		for &t, ti in m.terms {
			g := t.groups[i]
			dk := de[t.block + 1]
			for a in 0 ..< t.d {acc.sums[ti][g * t.d + a] += dk * _term_weight(m, &t, i, a)}
		}
	}
}

// Draws of the category probabilities of a categorical fit at the
// (uncentred) predictors x_new: S x K, row-major. group and more_groups
// as in bayes_glm_mean: a fitted group's effects, or -1 for a new group
// (its effects drawn from the fitted distribution, one draw per category's
// copy of the term).
bayes_glm_probs :: proc(
	fit: Bayes_Glm,
	x_new: []f64,
	group := -1,
	more_groups: []int = nil,
	allocator := context.allocator,
) -> []f64 {
	fit := fit
	m := &fit.model
	assert(m.family == .Categorical, "bayes_glm_probs: needs a categorical fit")
	assert(len(x_new) == m.p, "bayes_glm_probs: x_new needs one value per predictor")
	K := m.categories
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S * K, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	eta := make([]f64, K, context.temp_allocator)
	scratch: [64]f64
	for s in 0 ..< S {
		d := fit.draws[s * fit.q:(s + 1) * fit.q]
		_glm_cat_eta_natural(&fit, d, x_new, group, more_groups, eta, scratch[:])
		_softmax_into(eta, out[s * K:(s + 1) * K])
	}
	return out
}

// the linear predictors of a draw d of the natural parameters at the
// uncentred x_new, with the effects of fitted groups (or new ones, -1)
@(private)
_glm_cat_eta_natural :: proc(
	fit: ^Bayes_Glm,
	d: []f64,
	x_new: []f64,
	group: int,
	more_groups: []int,
	eta: []f64,
	scratch: []f64,
) {
	m := &fit.model
	eta[0] = 0
	for k in 1 ..< m.categories {eta[k] = _glm_eta_natural(fit, d, x_new, k - 1)}
	for &t, ti in fit.terms {
		ut := ti / m.blocks // the user's term
		g :=
			group if ut == 0 else (more_groups[ut - 1] if more_groups != nil && ut - 1 < len(more_groups) else -1)
		eta[t.category] += _glm_term_natural(&t, d, x_new, g, scratch)
	}
}

// probabilities e^{v_k} / Σ e^{v_l} into out
@(private)
_softmax_into :: proc(v: []f64, out: []f64) {
	lse := _log_sum_exp_slice(v)
	for x, k in v {out[k] = math.exp(x - lse)}
}
