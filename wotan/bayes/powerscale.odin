package bayes

import w "../core"
import "core:math"
import "core:mem"
import "core:slice"

// Prior and likelihood sensitivity by power-scaling (Kallioinen, Paananen,
// Bürkner and Vehtari 2023, "Detecting and diagnosing prior and likelihood
// sensitivity with power-scaling"; R's priorsense, ArviZ's psens).
//
// Raising the prior to a power α, p(θ)^α p(y | θ), makes it stronger
// (α > 1) or weaker (α < 1); raising the likelihood does the same to the
// data. How much the posterior moves for α near 1 measures how much it
// depends on each. No refitting is needed: the power-scaled posterior is
// the base posterior reweighted by p(θ)^(α-1) (or p(y | θ)^(α-1)), with
// Pareto-smoothed importance sampling (psis, loo.odin). All a model has to
// provide is, at every draw, the log prior and the log likelihood.
//
// The change is measured by the cumulative Jensen-Shannon distance between
// the empirical distribution functions of the base and the reweighted draws
// (cjs_distance), and the sensitivity is its derivative with respect to
// log₂ α, by finite differences at α = 0.99 and 1.01:
//
//     sensitivity = (CJS(α_upper) / log₂ α_upper + CJS(α_lower) / -log₂ α_lower) / 2
//
// Values above 0.05 count as sensitive. A posterior that is sensitive to
// both the prior and the likelihood points to a conflict between them; one
// sensitive to the prior but not the likelihood has a strong prior and a
// weak likelihood. A likelihood sensitivity of about 0.1 or more with a
// small prior sensitivity is the healthy case: the data dominate.

Powerscale_Options :: struct {
	lower_alpha: f64, // 0 = 0.99
	upper_alpha: f64, // 0 = 1.01
	threshold:   f64, // the sensitivity that counts as sensitive; 0 = 0.05
}

Powerscale_Diagnosis :: enum {
	None,
	Prior_Data_Conflict, // prior ≥ threshold and likelihood ≥ threshold
	Strong_Prior_Weak_Likelihood, // prior > threshold, likelihood < threshold
}

// Sensitivities per coordinate of the draws; NaN for a component that was
// not given or is constant over the draws. k_hat[c] = {lower, upper} are the
// Pareto k̂ of the importance weights for the prior (c = 0) and the
// likelihood (c = 1); above k_threshold the estimates are unreliable.
Powerscale_Sensitivity :: struct {
	dim:         int,
	prior:       []f64,
	likelihood:  []f64,
	diagnosis:   []Powerscale_Diagnosis,
	k_hat:       [2][2]f64,
	k_threshold: f64, // min(1 - 1/log₁₀ S, 0.7)
	matched:     [2][2]bool, // powerscale_sensitivity_model: the draws were moved by moment matching (k_hat is then after it)
	allocator:   mem.Allocator,
}

powerscale_sensitivity_destroy :: proc(r: ^Powerscale_Sensitivity) {
	delete(r.prior, r.allocator)
	delete(r.likelihood, r.allocator)
	delete(r.diagnosis, r.allocator)
	r^ = {}
}

// The cumulative Jensen-Shannon distance between the draws x with equal
// weights and the same draws with weights (≥ 0, any sum), in [0, 1], as
// priorsense's cjs_dist(x, x, NULL, weights) and ArviZ's _cjs_dist: the
// larger of the distances of x and of -x (the measure is not symmetric in
// the direction of the axis). 0 for weights proportional to equal ones or
// constant x; NaN for slices of different lengths, fewer than 2 draws or
// invalid weights.
cjs_distance :: proc(x: []f64, weights: []f64) -> f64 {
	n := len(x)
	if n < 2 || len(weights) != n {return math.nan_f64()}
	total := 0.0
	for v, i in weights {
		if !(v >= 0) ||
		   math.is_inf(v) ||
		   math.is_nan(x[i]) ||
		   math.is_inf(x[i]) {return math.nan_f64()}
		total += v
	}
	if !(total > 0) {return math.nan_f64()}
	w.TEMP_GUARD()
	order := make([]int, n, context.temp_allocator)
	for i in 0 ..< n {order[i] = i}
	Ctx :: struct {
		x: []f64,
	}
	ctx := Ctx{x}
	context.user_ptr = &ctx
	slice.sort_by(order, proc(a, b: int) -> bool {
		c := (^Ctx)(context.user_ptr)
		return c.x[a] < c.x[b] || (c.x[a] == c.x[b] && a < b)
	})
	xs := make([]f64, n, context.temp_allocator)
	ws := make([]f64, n, context.temp_allocator)
	for k, i in order {xs[i], ws[i] = x[k], weights[k] / total}
	d := _cjs_sorted(xs, ws)
	// -x: the reverse order
	slice.reverse(xs)
	slice.reverse(ws)
	for &v in xs {v = -v}
	return max(d, _cjs_sorted(xs, ws))
}

// the CJS distance of ascending xs with normalized weights ws against equal weights
@(private = "file")
_cjs_sorted :: proc(xs, ws: []f64) -> f64 {
	n := len(xs)
	LOG2E :: 1.4426950408889634
	pq, qp, p_int, q_int := 0.0, 0.0, 0.0, 0.0
	q := 0.0
	for i in 0 ..< n - 1 {
		bw := xs[i + 1] - xs[i]
		p := f64(i + 1) / f64(n)
		q += ws[i]
		q = min(q, 1)
		p_int += p * bw
		q_int += q * bw
		if bw == 0 {continue}
		m := 0.5 * (p + q)
		lm := math.log2(m) if m > 0 else 0
		pq += bw * p * (math.log2(p) - lm)
		if q > 0 {qp += bw * q * (math.log2(q) - lm)}
	}
	pq += 0.5 * LOG2E * (q_int - p_int)
	qp += 0.5 * LOG2E * (p_int - q_int)
	bound := p_int + q_int
	if !(bound > 0) {return 0}
	return math.sqrt((max(pq, 0) + max(qp, 0)) / bound)
}

// The normalized importance weights (Σ = 1) that power-scale a component by
// alpha: Pareto-smoothed exp((alpha - 1) log_component), with the Pareto k̂
// of the smoothing. log_component holds the log prior or the log likelihood
// at each draw. ok = false for fewer than 2 draws, alpha ≤ 0 or non-finite
// values. Delete the weights.
powerscale_weights :: proc(
	log_component: []f64,
	alpha: f64,
	allocator := context.allocator,
) -> (
	weights: []f64,
	k_hat: f64,
	ok: bool,
) {
	S := len(log_component)
	if S < 2 || !(alpha > 0) || math.is_inf(alpha) {return nil, 0, false}
	for v in log_component {if math.is_nan(v) || math.is_inf(v) {return nil, 0, false}}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	lr := make([]f64, S, context.temp_allocator)
	for v, i in log_component {lr[i] = (alpha - 1) * v}
	res, pok := psis(lr, 1, context.temp_allocator)
	if !pok {return nil, 0, false}
	weights = make([]f64, S, allocator)
	for v, i in res.log_weights {weights[i] = math.exp(v)}
	return weights, res.k_hat, true
}

// Prior and likelihood sensitivity of every coordinate of the draws (S x dim,
// row-major: Sample_Result.samples or Bayes_Glm.draws), given the log prior
// at each draw (S values) and the log likelihood (S values, or S x n
// pointwise values summed per draw). Either may be nil to skip it. The log
// prior is the density of the parameters as the model states it, without
// Jacobians of transformations (bayes_glm_log_prior for bayes_glm). ok =
// false for no draws, sizes that do not fit, non-finite values or alphas
// that do not satisfy 0 < lower < 1 < upper.
powerscale_sensitivity :: proc(
	draws: []f64,
	dim: int,
	log_prior: []f64,
	log_lik: []f64,
	options := Powerscale_Options{},
	allocator := context.allocator,
) -> (
	res: Powerscale_Sensitivity,
	ok: bool,
) {
	o := options
	if o.lower_alpha == 0 {o.lower_alpha = 0.99}
	if o.upper_alpha == 0 {o.upper_alpha = 1.01}
	if o.threshold == 0 {o.threshold = 0.05}
	if !(o.lower_alpha > 0 && o.lower_alpha < 1 && o.upper_alpha > 1) ||
	   math.is_inf(o.upper_alpha) {return {}, false}
	if !(o.threshold > 0) {return {}, false}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	S, comps, cok := _ps_inputs(draws, dim, log_prior, log_lik, ta)
	if !cok {return {}, false}
	res = Powerscale_Sensitivity {
		dim         = dim,
		prior       = make([]f64, dim, allocator),
		likelihood  = make([]f64, dim, allocator),
		diagnosis   = make([]Powerscale_Diagnosis, dim, allocator),
		k_threshold = pareto_k_threshold(S),
		allocator   = allocator,
	}
	col := make([]f64, S, ta)
	alphas := [2]f64{o.lower_alpha, o.upper_alpha}
	for c in 0 ..< 2 {
		out := res.prior if c == 0 else res.likelihood
		if comps[c] == nil || _ps_constant(comps[c]) {
			for &v in out {v = math.nan_f64()}
			res.k_hat[c] = {math.nan_f64(), math.nan_f64()}
			continue
		}
		wts: [2][]f64
		for a in 0 ..< 2 {
			wa, k, wok := powerscale_weights(comps[c], alphas[a], ta)
			if !wok {powerscale_sensitivity_destroy(&res); return {}, false}
			wts[a], res.k_hat[c][a] = wa, k
		}
		for j in 0 ..< dim {
			for s in 0 ..< S {col[s] = draws[s * dim + j]}
			dl := cjs_distance(col, wts[0])
			du := cjs_distance(col, wts[1])
			out[j] = 0.5 * (du / math.log2(o.upper_alpha) + dl / -math.log2(o.lower_alpha))
		}
	}
	t := o.threshold
	for j in 0 ..< dim {
		pr, lk := res.prior[j], res.likelihood[j]
		if pr >= t && lk >= t {
			res.diagnosis[j] = .Prior_Data_Conflict
		} else if pr > t && lk < t {
			res.diagnosis[j] = .Strong_Prior_Weak_Likelihood
		}
	}
	return res, true
}

// How the posterior moves as the prior or the likelihood is scaled by each
// of alphas (increasing; 1 in the middle, with steps values on each side):
// for every component c (0 prior, 1 likelihood), coordinate j and alpha a,
// at [c][j * len(alphas) + a], the weighted mean, standard deviation (with
// R's cov.wt correction 1 / (1 - Σ w²)), 5%, 50% and 95% quantiles (the
// smallest draw whose weighted distribution function reaches p) and the CJS
// distance from the base posterior. k_hat[c][a] is the Pareto k̂ of the
// weights (-Inf at alpha = 1). The arrays of a component that was not given
// or is constant are nil.
Powerscale_Sequence :: struct {
	dim:                        int,
	alphas:                     []f64,
	mean, sd, q05, median, q95: [2][]f64,
	cjs:                        [2][]f64,
	k_hat:                      [2][]f64,
	k_threshold:                f64,
	matched:                    [2][]bool, // powerscale_sequence_model: per alpha, moved by moment matching
	allocator:                  mem.Allocator,
}

powerscale_sequence_destroy :: proc(r: ^Powerscale_Sequence) {
	a := r.allocator
	delete(r.alphas, a)
	for c in 0 ..< 2 {
		delete(r.mean[c], a)
		delete(r.sd[c], a)
		delete(r.q05[c], a)
		delete(r.median[c], a)
		delete(r.q95[c], a)
		delete(r.cjs[c], a)
		delete(r.k_hat[c], a)
		delete(r.matched[c], a)
	}
	r^ = {}
}

// The power-scaled posteriors for alphas from lower_alpha (0 < lower < 1;
// 0 = 0.8, priorsense's default) to 1 / lower_alpha, as priorsense's
// powerscale_sequence: steps (0 = 4) values equally spaced from lower_alpha
// towards 1, 1 itself, and their reciprocals. Inputs as for
// powerscale_sensitivity. ok = false for invalid input. Free with
// powerscale_sequence_destroy.
powerscale_sequence :: proc(
	draws: []f64,
	dim: int,
	log_prior: []f64,
	log_lik: []f64,
	lower_alpha := 0.0,
	steps := 0,
	allocator := context.allocator,
) -> (
	res: Powerscale_Sequence,
	ok: bool,
) {
	lo := lower_alpha if lower_alpha != 0 else 0.8
	k := steps if steps > 0 else 4
	if !(lo > 0 && lo < 1) {return {}, false}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	S, comps, cok := _ps_inputs(draws, dim, log_prior, log_lik, ta)
	if !cok {return {}, false}
	A := 2 * k + 1
	res = Powerscale_Sequence {
		dim         = dim,
		alphas      = make([]f64, A, allocator),
		k_threshold = pareto_k_threshold(S),
		allocator   = allocator,
	}
	for i in 0 ..< k {
		a := lo + (1 - lo) * f64(i) / f64(k)
		res.alphas[i], res.alphas[A - 1 - i] = a, 1 / a
	}
	res.alphas[k] = 1
	col := make([]f64, S, ta)
	order := make([]int, S, ta)
	ones := make([]f64, S, ta)
	for &v in ones {v = 1 / f64(S)}
	for c in 0 ..< 2 {
		if comps[c] == nil || _ps_constant(comps[c]) {continue}
		for arr in ([6]^[2][]f64{&res.mean, &res.sd, &res.q05, &res.median, &res.q95, &res.cjs}) {
			arr[c] = make([]f64, dim * A, allocator)
		}
		res.k_hat[c] = make([]f64, A, allocator)
		for alpha, a in res.alphas {
			wts := ones
			if alpha != 1 {
				wa, kh, wok := powerscale_weights(comps[c], alpha, ta)
				if !wok {powerscale_sequence_destroy(&res); return {}, false}
				wts, res.k_hat[c][a] = wa, kh
			} else {
				res.k_hat[c][a] = math.inf_f64(-1)
			}
			for j in 0 ..< dim {
				for s in 0 ..< S {col[s] = draws[s * dim + j]}
				at := j * A + a
				m, sd, q05, q50, q95 := _ps_weighted_summary(col, wts, order)
				res.mean[c][at], res.sd[c][at] = m, sd
				res.q05[c][at], res.median[c][at], res.q95[c][at] = q05, q50, q95
				res.cjs[c][at] = 0 if alpha == 1 else cjs_distance(col, wts)
			}
		}
	}
	return res, true
}

// The log prior of every draw of a bayes_glm fit (bayes_glm_log_prior at
// each sampled draw), for powerscale_sensitivity with fit.draws, fit.q and
// fit.log_lik. Delete it.
bayes_glm_log_priors :: proc(fit: ^Bayes_Glm, allocator := context.allocator) -> []f64 {
	r := fit.sample
	S := r.chains * r.draws
	out := make([]f64, S, allocator)
	for s in 0 ..< S {out[s] = bayes_glm_log_prior(&fit.model, r.samples[s * r.dim:(s + 1) * r.dim])}
	return out
}

// powerscale_sensitivity of every natural parameter of a bayes_glm fit (in
// the order of fit.summary). With moment_match, weightings whose k̂ is above
// the threshold are moment matched (powerscale_sensitivity_model with
// bayes_glm_powerscale_model); the model's functions then run in parallel
// over the draws.
bayes_glm_powerscale :: proc(
	fit: ^Bayes_Glm,
	options := Powerscale_Options{},
	allocator := context.allocator,
	moment_match := false,
	mm := Powerscale_Mm_Options{},
) -> (
	res: Powerscale_Sensitivity,
	ok: bool,
) {
	if moment_match {
		return powerscale_sensitivity_model(
			bayes_glm_powerscale_model(fit),
			fit.sample.samples,
			fit.model.dim,
			options,
			mm,
			allocator,
		)
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	lp := bayes_glm_log_priors(fit, context.temp_allocator)
	return powerscale_sensitivity(fit.draws, fit.q, lp, fit.log_lik, options, allocator)
}

// The Powerscale_Model of a bayes_glm fit, for moment matching from
// fit.sample.samples: the model's log density (bayes_glm_log_density), log
// prior (bayes_glm_log_prior), log likelihood, and the natural parameters
// in the layout of fit.draws as the reported quantities. data is fit, which
// must outlive the model.
bayes_glm_powerscale_model :: proc(fit: ^Bayes_Glm) -> Powerscale_Model {
	ld :: proc(x, grad: []f64, data: rawptr) -> f64 {
		return bayes_glm_log_density(x, grad, &(^Bayes_Glm)(data).model)
	}
	lp :: proc(x: []f64, data: rawptr) -> f64 {
		return bayes_glm_log_prior(&(^Bayes_Glm)(data).model, x)
	}
	ll :: proc(x: []f64, data: rawptr) -> f64 {
		return _glm_log_lik(&(^Bayes_Glm)(data).model, x)
	}
	tr :: proc(x: []f64, out: []f64, data: rawptr) {
		w.TEMP_GUARD()
		_glm_natural((^Bayes_Glm)(data), x, out, context.temp_allocator)
	}
	return Powerscale_Model{ld, lp, ll, tr, fit.q, fit}
}

// checks the inputs and returns the number of draws and the components
// (the log likelihood summed per draw), nil where not given
@(private = "file")
_ps_inputs :: proc(
	draws: []f64,
	dim: int,
	log_prior, log_lik: []f64,
	allocator: mem.Allocator,
) -> (
	S: int,
	comps: [2][]f64,
	ok: bool,
) {
	if dim < 1 || len(draws) == 0 || len(draws) % dim != 0 {return}
	S = len(draws) / dim
	if S < 2 || (log_prior == nil && log_lik == nil) {return}
	for v in draws {if math.is_nan(v) || math.is_inf(v) {return}}
	if log_prior != nil {
		if len(log_prior) != S {return}
		comps[0] = log_prior
	}
	if log_lik != nil {
		if len(log_lik) % S != 0 {return}
		n := len(log_lik) / S
		sums := make([]f64, S, allocator)
		for s in 0 ..< S {for i in 0 ..< n {sums[s] += log_lik[s * n + i]}}
		comps[1] = sums
	}
	for c in comps {for v in c {if math.is_nan(v) || math.is_inf(v) {return}}}
	return S, comps, true
}

@(private)
_ps_constant :: proc(x: []f64) -> bool {
	for v in x {if v != x[0] {return false}}
	return true
}

// weighted mean, sd (cov.wt), and the 5%, 50%, 95% quantiles of x with
// normalized weights wts
@(private)
_ps_weighted_summary :: proc(x, wts: []f64, order: []int) -> (mean, sd, q05, q50, q95: f64) {
	n := len(x)
	sw2 := 0.0
	for v, i in x {mean += wts[i] * v; sw2 += wts[i] * wts[i]}
	ss := 0.0
	for v, i in x {ss += wts[i] * (v - mean) * (v - mean)}
	sd = math.sqrt(ss / (1 - sw2))
	for i in 0 ..< n {order[i] = i}
	Ctx :: struct {
		x: []f64,
	}
	ctx := Ctx{x}
	context.user_ptr = &ctx
	slice.sort_by(order, proc(a, b: int) -> bool {
		c := (^Ctx)(context.user_ptr)
		return c.x[a] < c.x[b] || (c.x[a] == c.x[b] && a < b)
	})
	ps := [3]f64{0.05, 0.5, 0.95}
	qs: [3]f64
	cum, at := 0.0, 0
	for k in order {
		cum += wts[k]
		for at < 3 && cum >= ps[at] * (1 - 1e-12) {qs[at] = x[k]; at += 1}
	}
	for at < 3 {qs[at] = x[order[n - 1]]; at += 1}
	return mean, sd, qs[0], qs[1], qs[2]
}
