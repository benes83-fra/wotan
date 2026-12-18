package bayes

import w "../core"
import la "../linalg"
import "../util"
import "core:math"
import "core:mem"
import "core:slice"

// Moment matching for power-scaling (importance weighted moment matching,
// Paananen, Piironen, Bürkner and Vehtari 2021, "Implicitly adaptive
// importance sampling"; R's iwmm, used by priorsense).
//
// When the power-scaled posterior is far from the base one, the importance
// weights p(θ)^(α-1) have a large Pareto k̂ and the reweighted draws are
// unreliable. Moment matching then moves the draws instead of only
// reweighting them: affine maps on the unconstrained scale that give the
// draws the weighted mean (1), the weighted mean and marginal variances (2)
// or the weighted mean and covariance (3). After a map the weights are those
// of the moved draws,
//
//     log w(u') = log p(u') + (α - 1) log c(u') - log p(u),
//
// with p the posterior density, c the scaled component (prior or
// likelihood) and u the draw before any map; the maps' constant Jacobian
// cancels in the normalized weights. A map is kept when it lowers k̂; the
// maps are tried in that order, again from the first after every success.
// Matching starts when the plain weights' k̂ is above the threshold and goes
// on until no map lowers k̂ or max_iter maps were kept. (iwmm stops as soon
// as k̂ is below the threshold, stop_at_threshold; the weights are then
// reliable but still far from equal, and going on makes the estimates
// considerably more accurate.) This needs the model itself, not only its
// values at the draws.

// A model for moment matching. The functions are evaluated at unconstrained
// parameters, in parallel over the draws: they must be safe to call from
// several threads at once (temp allocations are thread-local).
Powerscale_Model :: struct {
	log_density: Log_Density, // the posterior's log density on the unconstrained scale, with Jacobians (as for sample; called with grad = nil)
	log_prior:   proc(x: []f64, data: rawptr) -> f64, // the power-scaled prior, as in powerscale_sensitivity (nil: no prior sensitivity)
	log_lik:     proc(x: []f64, data: rawptr) -> f64, // the log likelihood (nil: no likelihood sensitivity)
	transform:   proc(x: []f64, out: []f64, data: rawptr), // the reported quantities (out_dim values) at x; nil = x itself
	out_dim:     int, // with transform
	data:        rawptr,
}

Powerscale_Mm_Options :: struct {
	max_iter:          int, // the most maps kept (0 = 10)
	no_cov:            bool, // skip map 3 (the covariance)
	k_threshold:       f64, // match when plain k̂ is above it (0 = pareto_k_threshold(S))
	stop_at_threshold: bool, // stop once k̂ is at or below k_threshold (iwmm's rule) instead of while maps lower it
}

// The power-scaled posterior after moment matching: the moved draws (on the
// unconstrained scale and as reported), their normalized weights, the
// Pareto k̂ before and after, and the number of maps kept.
Powerscale_Mm :: struct {
	dim, out_dim: int,
	upars:        []f64, // S x dim
	draws:        []f64, // S x out_dim
	weights:      []f64, // S, Σ = 1
	k_hat:        f64,
	k_hat_start:  f64, // of plain importance sampling
	steps:        int,
	allocator:    mem.Allocator,
}

powerscale_mm_destroy :: proc(r: ^Powerscale_Mm) {
	a := r.allocator
	delete(r.upars, a)
	delete(r.draws, a)
	delete(r.weights, a)
	r^ = {}
}

// evaluation of the model at many draws, in parallel
@(private = "file")
_Mm_Eval :: struct {
	model: ^Powerscale_Model,
	u:     []f64,
	dim:   int,
	ld:    []f64, // log density (nil: skip)
	comp:  [2][]f64, // log prior, log likelihood (nil: skip)
	out:   []f64, // transformed (nil: skip)
}

@(private = "file")
_mm_eval_body :: proc(data: rawptr, begin, end: int) {
	e := (^_Mm_Eval)(data)
	m := e.model
	d := e.dim
	for s in begin ..< end {
		w.TEMP_GUARD()
		x := e.u[s * d:][:d]
		if e.ld != nil {e.ld[s] = m.log_density(x, nil, m.data)}
		if e.comp[0] != nil {e.comp[0][s] = m.log_prior(x, m.data)}
		if e.comp[1] != nil {e.comp[1][s] = m.log_lik(x, m.data)}
		if e.out != nil {
			if m.transform == nil {
				copy(e.out[s * d:][:d], x)
			} else {
				m.transform(x, e.out[s * m.out_dim:][:m.out_dim], m.data)
			}
		}
	}
}

@(private = "file")
_mm_eval :: proc(e: ^_Mm_Eval, S: int) {util.parallel_for(S, e, _mm_eval_body)}

// the reported dimension of a model with dim unconstrained parameters
@(private = "file")
_mm_out_dim :: proc(m: Powerscale_Model, dim: int) -> int {
	return dim if m.transform == nil else m.out_dim
}

// PSIS of the log ratios: normalized log weights into lw and k̂; +Inf when
// the ratios cannot be smoothed (NaN, +Inf, all -Inf)
@(private)
_mm_psis :: proc(lr: []f64, lw: []f64, r_eff := 1.0) -> f64 {
	finite := false
	for v in lr {
		if math.is_nan(v) || math.is_inf(v, 1) {return math.INF_F64}
		if !math.is_inf(v) {finite = true}
	}
	if !finite {return math.INF_F64}
	res, ok := psis(lr, r_eff, context.temp_allocator)
	if !ok || math.is_nan(res.k_hat) {return math.INF_F64}
	copy(lw, res.log_weights)
	return res.k_hat
}

// the three maps of iwmm (shift, shift_and_scale, shift_and_cov) applied to
// the S x d draws u with normalized log weights lw, into out. With affine
// (d x d + d values, zeroed), the map as out = A u + c: A row-major, then c.
@(private)
_mm_map :: proc(kind: int, u: []f64, S, d: int, lw: []f64, out: []f64, affine: []f64 = nil) {
	ta := context.temp_allocator
	wt := make([]f64, S, ta)
	for v, s in lw {wt[s] = math.exp(v)}
	tot := 0.0
	for v in wt {tot += v}
	for &v in wt {v /= tot}
	mo := make([]f64, d, ta) // the plain mean
	mw := make([]f64, d, ta) // the weighted mean
	for s in 0 ..< S {
		for j in 0 ..< d {
			mo[j] += u[s * d + j]
			mw[j] += wt[s] * u[s * d + j]
		}
	}
	for &v in mo {v /= f64(S)}
	switch kind {
	case 0:
		for s in 0 ..< S {for j in 0 ..< d {out[s * d + j] = u[s * d + j] - mo[j] + mw[j]}}
		if affine != nil {
			for j in 0 ..< d {
				affine[j * d + j] = 1
				affine[d * d + j] = mw[j] - mo[j]
			}
		}
	case 1:
		// iwmm: the plain variances with divisor S - 1, the weighted ones as
		// E_w[x²] - E_w[x]²
		for j in 0 ..< d {
			vo, ew2 := 0.0, 0.0
			for s in 0 ..< S {
				x := u[s * d + j]
				vo += (x - mo[j]) * (x - mo[j])
				ew2 += wt[s] * x * x
			}
			vo /= f64(S - 1)
			sc := math.sqrt((ew2 - mw[j] * mw[j]) / vo)
			for s in 0 ..< S {out[s * d + j] = (u[s * d + j] - mo[j]) * sc + mw[j]}
			if affine != nil {
				affine[j * d + j] = sc
				affine[d * d + j] = mw[j] - sc * mo[j]
			}
		}
	case 2:
		// x' = L_w L⁻¹ (x - mean) + weighted mean, L L ᵀ the plain covariance
		// (divisor S - 1), L_w L_wᵀ the weighted one (R's cov.wt: divisor 1 - Σ w²)
		C := make([]f64, d * d, ta)
		Cw := make([]f64, d * d, ta)
		sw2 := 0.0
		for v in wt {sw2 += v * v}
		for s in 0 ..< S {
			x := u[s * d:][:d]
			for a in 0 ..< d {
				for b in 0 ..= a {
					C[a * d + b] += (x[a] - mo[a]) * (x[b] - mo[b])
					Cw[a * d + b] += wt[s] * (x[a] - mw[a]) * (x[b] - mw[b])
				}
			}
		}
		for a in 0 ..< d {
			for b in 0 ..= a {
				C[a * d + b] /= f64(S - 1)
				Cw[a * d + b] /= 1 - sw2
			}
		}
		M := make([]f64, d * d, ta) // the map L_w L⁻¹ (identity if a factor fails)
		okc := la.chol_factor(C, d)
		okw := la.chol_factor(Cw, d)
		if okc && okw {
			// columns of L⁻¹ by forward substitution, then L_w times them
			col := make([]f64, d, ta)
			for c in 0 ..< d {
				for &v in col {v = 0}
				col[c] = 1
				la.lower_solve(C, d, col)
				for a in 0 ..< d {
					acc := 0.0
					for b in 0 ..= a {acc += Cw[a * d + b] * col[b]}
					M[a * d + c] = acc
				}
			}
		} else {
			for a in 0 ..< d {M[a * d + a] = 1}
		}
		for s in 0 ..< S {
			x := u[s * d:][:d]
			for a in 0 ..< d {
				acc := mw[a]
				for b in 0 ..< d {acc += M[a * d + b] * (x[b] - mo[b])}
				out[s * d + a] = acc
			}
		}
		if affine != nil {
			copy(affine, M)
			for a in 0 ..< d {
				acc := mw[a]
				for b in 0 ..< d {acc -= M[a * d + b] * mo[b]}
				affine[d * d + a] = acc
			}
		}
	}
}

// The power-scaled posterior of component (0 prior, 1 likelihood) at
// alpha, by moment matching from the posterior draws upars (S x dim on the
// unconstrained scale: Sample_Result.samples). When plain importance
// sampling already has k̂ at or below the threshold, the draws are not
// moved. ok = false for invalid input (no draws, sizes, a model without the
// component or the log density, alpha ≤ 0, non-finite values at the draws).
// Free with powerscale_mm_destroy.
powerscale_moment_match :: proc(
	model: Powerscale_Model,
	upars: []f64,
	dim: int,
	component: int,
	alpha: f64,
	options := Powerscale_Mm_Options{},
	allocator := context.allocator,
) -> (
	res: Powerscale_Mm,
	ok: bool,
) {
	if dim < 1 || len(upars) == 0 || len(upars) % dim != 0 {return}
	S := len(upars) / dim
	if S < 2 || component < 0 || component > 1 || !(alpha > 0) || math.is_inf(alpha) {return}
	if model.log_density == nil {return}
	if component == 0 && model.log_prior == nil {return}
	if component == 1 && model.log_lik == nil {return}
	if model.transform != nil && model.out_dim < 1 {return}
	for v in upars {if !_finite1(v) {return}}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	mdl := model
	ld0 := make([]f64, S, ta)
	comp := make([]f64, S, ta)
	ev := _Mm_Eval {
		model = &mdl,
		u     = upars,
		dim   = dim,
		ld    = ld0,
	}
	ev.comp[component] = comp
	_mm_eval(&ev, S)
	for s in 0 ..< S {if !_finite1(ld0[s]) || !_finite1(comp[s]) {return}}
	mm, mok := _mm_run(&mdl, upars, dim, ld0, comp, component, alpha, options, allocator)
	return mm, mok
}

// moment matching from draws u with log density ld0 and component values
// comp at them (precomputed)
@(private = "file")
_mm_run :: proc(
	model: ^Powerscale_Model,
	upars: []f64,
	dim: int,
	ld0, comp: []f64,
	component: int,
	alpha: f64,
	options: Powerscale_Mm_Options,
	allocator: mem.Allocator,
) -> (
	res: Powerscale_Mm,
	ok: bool,
) {
	S := len(upars) / dim
	ta := context.temp_allocator
	max_iter := options.max_iter if options.max_iter > 0 else 10
	thr := options.k_threshold if options.k_threshold > 0 else pareto_k_threshold(S)
	u := make([]f64, S * dim, ta)
	copy(u, upars)
	lw := make([]f64, S, ta)
	lr := make([]f64, S, ta)
	for v, s in comp {lr[s] = (alpha - 1) * v}
	k := _mm_psis(lr, lw)
	k0 := k
	if math.is_inf(k) {return}
	un := make([]f64, S * dim, ta)
	lwn := make([]f64, S, ta)
	ld := make([]f64, S, ta)
	cn := make([]f64, S, ta)
	steps := 0
	for steps < max_iter && k > thr {
		improved := false
		for kind in 0 ..< 3 {
			if kind == 2 && options.no_cov {break}
			_mm_map(kind, u, S, dim, lw, un)
			ev := _Mm_Eval {
				model = model,
				u     = un,
				dim   = dim,
				ld    = ld,
			}
			ev.comp[component] = cn
			_mm_eval(&ev, S)
			for s in 0 ..< S {
				v := ld[s] + (alpha - 1) * cn[s] - ld0[s]
				lr[s] = v if !math.is_nan(v) else math.NEG_INF_F64
			}
			kn := _mm_psis(lr, lwn)
			if kn < k {
				u, un = un, u
				lw, lwn = lwn, lw
				k = kn
				improved = true
				break
			}
		}
		if !improved {break}
		steps += 1
		// iwmm stops below the threshold; otherwise go on while maps help
		if !options.stop_at_threshold {thr = math.inf_f64(-1)}
	}
	od := _mm_out_dim(model^, dim)
	res = Powerscale_Mm {
		dim         = dim,
		out_dim     = od,
		upars       = make([]f64, S * dim, allocator),
		draws       = make([]f64, S * od, allocator),
		weights     = make([]f64, S, allocator),
		k_hat       = k,
		k_hat_start = k0,
		steps       = steps,
		allocator   = allocator,
	}
	copy(res.upars, u)
	for v, s in lw {res.weights[s] = math.exp(v)}
	ev := _Mm_Eval {
		model = model,
		u     = res.upars,
		dim   = dim,
		out   = res.draws,
	}
	_mm_eval(&ev, S)
	return res, true
}

// The cumulative Jensen-Shannon distance between the draws x with equal
// weights and the draws y with weights y_weights (≥ 0, any sum; nil =
// equal), as priorsense's cjs_dist(x, y, NULL, y_weights): the empirical
// distribution functions on the merged grid of x and y, the larger of the
// distances of the draws and of their negatives. cjs_distance(x, w) is
// cjs_distance_between(x, x, w). NaN for fewer than 2 draws on either side,
// weights of the wrong length, invalid weights or non-finite draws.
cjs_distance_between :: proc(x, y: []f64, y_weights: []f64 = nil) -> f64 {
	nx, ny := len(x), len(y)
	if nx < 2 || ny < 2 || (y_weights != nil && len(y_weights) != ny) {return math.nan_f64()}
	for v in x {if !_finite1(v) {return math.nan_f64()}}
	total := 0.0
	for v, i in y {
		if !_finite1(v) {return math.nan_f64()}
		wv := 1.0 if y_weights == nil else y_weights[i]
		if !(wv >= 0) || math.is_inf(wv) {return math.nan_f64()}
		total += wv
	}
	if !(total > 0) {return math.nan_f64()}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	xs := make([]f64, nx, ta)
	copy(xs, x)
	slice.sort(xs)
	ord := make([]int, ny, ta)
	for i in 0 ..< ny {ord[i] = i}
	Ctx :: struct {
		y: []f64,
	}
	ctx := Ctx{y}
	context.user_ptr = &ctx
	slice.sort_by(ord, proc(a, b: int) -> bool {
		c := (^Ctx)(context.user_ptr)
		return c.y[a] < c.y[b] || (c.y[a] == c.y[b] && a < b)
	})
	ys := make([]f64, ny, ta)
	wq := make([]f64, ny, ta)
	for k, i in ord {
		ys[i] = y[k]
		wq[i] = (1.0 if y_weights == nil else y_weights[k]) / total
	}
	wp := make([]f64, nx, ta)
	for &v in wp {v = 1 / f64(nx)}
	d := _cjs_two(xs, wp, ys, wq)
	slice.reverse(xs)
	for &v in xs {v = -v}
	slice.reverse(ys)
	slice.reverse(wq)
	for &v in ys {v = -v}
	return max(d, _cjs_two(xs, wp, ys, wq))
}

// the CJS distance of ascending xs (weights wp) against ascending ys
// (weights wq), both normalized: the distribution functions P and Q at the
// merged grid z, without its last point, and the widths of its steps
@(private = "file")
_cjs_two :: proc(xs, wp, ys, wq: []f64) -> f64 {
	LOG2E :: 1.4426950408889634
	nx, ny := len(xs), len(ys)
	n := nx + ny
	pq, qp, p_int, q_int := 0.0, 0.0, 0.0, 0.0
	z := make([]f64, n, context.temp_allocator)
	copy(z, xs)
	copy(z[nx:], ys)
	slice.sort(z)
	ix, iy := 0, 0
	P, Q := 0.0, 0.0
	for k in 0 ..< n - 1 {
		for ix < nx && xs[ix] <= z[k] {P += wp[ix]; ix += 1}
		for iy < ny && ys[iy] <= z[k] {Q += wq[iy]; iy += 1}
		p, q := min(P, 1), min(Q, 1)
		bw := z[k + 1] - z[k]
		p_int += p * bw
		q_int += q * bw
		if bw == 0 {continue}
		m := 0.5 * (p + q)
		lm := math.log2(m) if m > 0 else 0
		if p > 0 {pq += bw * p * (math.log2(p) - lm)}
		if q > 0 {qp += bw * q * (math.log2(q) - lm)}
	}
	pq += 0.5 * LOG2E * (q_int - p_int)
	qp += 0.5 * LOG2E * (p_int - q_int)
	bound := p_int + q_int
	if !(bound > 0) {return 0}
	return math.sqrt((max(pq, 0) + max(qp, 0)) / bound)
}

// the model's values at the base draws: log density, components (nil where
// the model has none or the component is constant) and the reported draws
@(private = "file")
_mm_base :: proc(
	model: ^Powerscale_Model,
	upars: []f64,
	dim: int,
) -> (
	S: int,
	ld0: []f64,
	comps: [2][]f64,
	draws: []f64,
	ok: bool,
) {
	if dim < 1 || len(upars) == 0 || len(upars) % dim != 0 {return}
	S = len(upars) / dim
	if S < 2 ||
	   model.log_density == nil ||
	   (model.log_prior == nil && model.log_lik == nil) {return}
	if model.transform != nil && model.out_dim < 1 {return}
	for v in upars {if !_finite1(v) {return}}
	ta := context.temp_allocator
	od := _mm_out_dim(model^, dim)
	ev := _Mm_Eval {
		model = model,
		u     = upars,
		dim   = dim,
		ld    = make([]f64, S, ta),
		out   = make([]f64, S * od, ta),
	}
	if model.log_prior != nil {ev.comp[0] = make([]f64, S, ta)}
	if model.log_lik != nil {ev.comp[1] = make([]f64, S, ta)}
	_mm_eval(&ev, S)
	for v in ev.ld {if !_finite1(v) {return}}
	for c in ev.comp {for v in c {if !_finite1(v) {return}}}
	for v in ev.out {if !_finite1(v) {return}}
	for &c in ev.comp {if c != nil && _ps_constant(c) {c = nil}}
	return S, ev.ld, ev.comp, ev.out, true
}

// powerscale_sensitivity with moment matching: the draws are the posterior
// draws upars (S x dim, unconstrained: Sample_Result.samples), the
// sensitivities are those of the model's reported quantities (transform).
// For every component and alpha whose plain importance weights have k̂
// above the threshold, the draws are moved by moment matching
// (powerscale_moment_match) and the CJS distance compares the base draws
// with the moved, weighted ones (cjs_distance_between); res.matched marks
// those, and res.k_hat holds k̂ after matching. Otherwise the result is that
// of powerscale_sensitivity. ok = false for invalid input.
powerscale_sensitivity_model :: proc(
	model: Powerscale_Model,
	upars: []f64,
	dim: int,
	options := Powerscale_Options{},
	mm := Powerscale_Mm_Options{},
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
	   math.is_inf(o.upper_alpha) ||
	   !(o.threshold > 0) {return {}, false}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	mdl := model
	S, ld0, comps, base, bok := _mm_base(&mdl, upars, dim)
	if !bok {return {}, false}
	q := _mm_out_dim(model, dim)
	res = Powerscale_Sensitivity {
		dim         = q,
		prior       = make([]f64, q, allocator),
		likelihood  = make([]f64, q, allocator),
		diagnosis   = make([]Powerscale_Diagnosis, q, allocator),
		k_threshold = pareto_k_threshold(S),
		allocator   = allocator,
	}
	col := make([]f64, S, ta)
	mcol := make([]f64, S, ta)
	alphas := [2]f64{o.lower_alpha, o.upper_alpha}
	for c in 0 ..< 2 {
		out := res.prior if c == 0 else res.likelihood
		if comps[c] == nil {
			for &v in out {v = math.nan_f64()}
			res.k_hat[c] = {math.nan_f64(), math.nan_f64()}
			continue
		}
		dist: [2][]f64
		for a in 0 ..< 2 {
			r, rok := _mm_run(&mdl, upars, dim, ld0, comps[c], c, alphas[a], mm, ta)
			if !rok {powerscale_sensitivity_destroy(&res); return {}, false}
			res.k_hat[c][a] = r.k_hat
			res.matched[c][a] = r.steps > 0
			dist[a] = make([]f64, q, ta)
			for j in 0 ..< q {
				for s in 0 ..< S {col[s] = base[s * q + j]}
				if r.steps == 0 {
					dist[a][j] = cjs_distance(col, r.weights)
				} else {
					for s in 0 ..< S {mcol[s] = r.draws[s * q + j]}
					dist[a][j] = cjs_distance_between(col, mcol, r.weights)
				}
			}
		}
		for j in 0 ..< q {
			out[j] =
				0.5 *
				(dist[1][j] / math.log2(o.upper_alpha) + dist[0][j] / -math.log2(o.lower_alpha))
		}
	}
	t := o.threshold
	for j in 0 ..< q {
		pr, lk := res.prior[j], res.likelihood[j]
		if pr >= t && lk >= t {
			res.diagnosis[j] = .Prior_Data_Conflict
		} else if pr > t && lk < t {
			res.diagnosis[j] = .Strong_Prior_Weak_Likelihood
		}
	}
	return res, true
}

// powerscale_sequence with moment matching, as powerscale_sensitivity_model:
// the summaries at an alpha whose plain weights have k̂ above the threshold
// are those of the moved, weighted draws (res.matched[c][a]), with k̂ after
// matching. ok = false for invalid input. Free with
// powerscale_sequence_destroy.
powerscale_sequence_model :: proc(
	model: Powerscale_Model,
	upars: []f64,
	dim: int,
	lower_alpha := 0.0,
	steps := 0,
	mm := Powerscale_Mm_Options{},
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
	mdl := model
	S, ld0, comps, base, bok := _mm_base(&mdl, upars, dim)
	if !bok {return {}, false}
	q := _mm_out_dim(model, dim)
	A := 2 * k + 1
	res = Powerscale_Sequence {
		dim         = q,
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
	mcol := make([]f64, S, ta)
	order := make([]int, S, ta)
	ones := make([]f64, S, ta)
	for &v in ones {v = 1 / f64(S)}
	for c in 0 ..< 2 {
		if comps[c] == nil {continue}
		for arr in ([6]^[2][]f64{&res.mean, &res.sd, &res.q05, &res.median, &res.q95, &res.cjs}) {
			arr[c] = make([]f64, q * A, allocator)
		}
		res.k_hat[c] = make([]f64, A, allocator)
		res.matched[c] = make([]bool, A, allocator)
		for alpha, a in res.alphas {
			wts := ones
			moved: []f64
			if alpha != 1 {
				r, rok := _mm_run(&mdl, upars, dim, ld0, comps[c], c, alpha, mm, ta)
				if !rok {powerscale_sequence_destroy(&res); return {}, false}
				wts, res.k_hat[c][a] = r.weights, r.k_hat
				if r.steps > 0 {moved, res.matched[c][a] = r.draws, true}
			} else {
				res.k_hat[c][a] = math.inf_f64(-1)
			}
			for j in 0 ..< q {
				for s in 0 ..< S {col[s] = base[s * q + j]}
				x := col
				if moved != nil {
					for s in 0 ..< S {mcol[s] = moved[s * q + j]}
					x = mcol
				}
				at := j * A + a
				m, sd, q05, q50, q95 := _ps_weighted_summary(x, wts, order)
				res.mean[c][at], res.sd[c][at] = m, sd
				res.q05[c][at], res.median[c][at], res.q95[c][at] = q05, q50, q95
				if alpha == 1 {
					res.cjs[c][at] = 0
				} else if moved == nil {
					res.cjs[c][at] = cjs_distance(col, wts)
				} else {
					res.cjs[c][at] = cjs_distance_between(col, mcol, wts)
				}
			}
		}
	}
	return res, true
}
