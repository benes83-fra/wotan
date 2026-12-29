package bayes

import w "../core"
import st "../stats"
import "core:math"
import "core:math/rand"
import "core:mem"

// Checking a model by what it predicts:
//
// - bayes_glm_predict draws new data from the posterior predictive
//   distribution of a bayes_glm fit at new predictors; bayes_glm_replicate
//   draws replicated data sets at the observed predictors.
// - bayes_glm_prior draws the parameters from the priors alone, so that the
//   same procedures give the prior predictive distribution: what the model
//   expects before it sees the data.
// - ppc_stat compares a statistic of the data with its distribution over
//   replicated data sets: the posterior predictive p-value P(T(y_rep) ≥
//   T(y)). Values near 0 or 1 show what the model fails to reproduce.
// - loo_pit gives the leave-one-out probability integral transform of every
//   observation, uniform for a calibrated model.
// - sbc runs simulation-based calibration (Talts et al. 2018): parameters
//   from the prior, data from the model, a posterior from the data; the rank
//   of the true parameter among the posterior draws is uniform when the
//   posterior computation is correct.
//
// Draws are row-major matrices: y_rep[s * n + i] is draw s of observation
// i. Random numbers come from the context's generator.

// New data for bayes_glm_predict; nil fields take their defaults.
Glm_New_Data :: struct {
	groups:      []int, // the first group-level term's group per row: a group of the fit (0 .. G-1), a new group (≥ G; rows with the same index share it) or -1 (a new group of its own); nil = -1 for every row
	more_groups: [][]int, // the same for the further terms, one slice per term (nil = new groups)
	trials:      []f64, // binomial: trials per row (nil = 1)
	offset:      []f64, // added to η (nil = 0)
	zi_x:        []f64, // zero-inflated and hurdle families with predictors of π: m x zi_p, row-major (needed then)
	smooth_x:    []f64, // the covariates of the smooth terms: m x (number of smooth terms), row-major (needed with smooth terms)
	aux_x:       []f64, // with predictors of the auxiliary parameter: m x aux_p, row-major (needed then)
}

// Draws from the posterior predictive distribution at the m x p row-major
// predictors x_new: one new observation per row and posterior draw, S x m,
// row-major. ok = false for sizes that do not match (zi_x is needed for a
// model with predictors of π, aux_x for one with predictors of the
// auxiliary parameter, smooth_x for one with smooth terms), values
// not finite, trials below 1 or a Gp smooth term's covariate outside its
// domain. Allocated; delete y_rep.
bayes_glm_predict :: proc(
	fit: Bayes_Glm,
	x_new: []f64,
	new := Glm_New_Data{},
	allocator := context.allocator,
) -> (
	y_rep: []f64,
	ok: bool,
) {
	p := fit.model.p
	if p == 0 {
		if len(x_new) != 0 {return}
	} else if len(x_new) % p != 0 {return}
	ns := len(fit.smooths)
	m :=
		len(x_new) / p if p > 0 else max(len(new.groups), len(new.trials), len(new.offset), len(new.smooth_x) / max(ns, 1))
	if m < 1 {return}
	if len(new.smooth_x) != m * ns {return}
	if len(new.aux_x) != m * fit.model.aux_p {return}
	for v in new.aux_x {if !_finite1(v) {return}}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	{
		row := make([]f64, 64, context.temp_allocator)
		for i in 0 ..< m {
			for &t, k in fit.model.smooths {
				if len(row) < t.k {row = make([]f64, t.k, context.temp_allocator)}
				if !_glm_smooth_row(&t, new.smooth_x[i * ns + k], row[:t.k]) {return}
			}
		}
	}
	if new.groups != nil && len(new.groups) != m {return}
	for g in new.more_groups {if g != nil && len(g) != m {return}}
	if new.trials != nil && len(new.trials) != m {return}
	if new.offset != nil && len(new.offset) != m {return}
	if fit.model.family == .Categorical && new.offset != nil {return}
	for v in x_new {if !_finite1(v) {return}}
	for v in new.offset {if !_finite1(v) {return}}
	for v in new.trials {if !(v >= 1) || !_finite1(v) {return}}
	zp := fit.model.zi_p
	if len(new.zi_x) != m * zp {return}
	for v in new.zi_x {if !_finite1(v) {return}}
	return _glm_simulate(fit, x_new, m, new, false, allocator), true
}

// Replicated data sets at the observed predictors, groups, trials and
// offsets: S x n, row-major, for ppc_stat and loo_pit. Allocated; delete
// it.
bayes_glm_replicate :: proc(fit: Bayes_Glm, allocator := context.allocator) -> []f64 {
	m := fit.model
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	// categorical: every term has a copy per linear predictor
	nb := max(m.blocks, 1)
	more := make([][]int, max(len(m.terms) / nb - 1, 0), context.temp_allocator)
	for &g, t in more {g = m.terms[(t + 1) * nb].groups}
	new := Glm_New_Data {
		groups      = m.groups,
		more_groups = more,
		trials      = m.trials,
		offset      = m.offset,
		zi_x        = m.zi_x,
		aux_x       = m.aux_x,
	}
	return _glm_simulate(fit, m.x, m.n, new, true, allocator)
}

// one draw of y per posterior draw and row; centred: x (and new.zi_x) hold
// the model's centred predictors
@(private = "file")
_glm_simulate :: proc(
	fit: Bayes_Glm,
	x: []f64,
	m: int,
	new: Glm_New_Data,
	centred: bool,
	allocator: mem.Allocator,
) -> []f64 {
	fit := fit
	mod := fit.model
	p := mod.p
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S * m, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	// per term: the group of every row, new groups numbered from G on (-1
	// rows get their own)
	nt := len(fit.terms)
	slot := make([][]int, nt, ta)
	n_new := make([]int, nt, ta)
	u_new := make([][]f64, nt, ta)
	nb := max(mod.blocks, 1)
	K := mod.categories
	etas := make([]f64, K + 1, ta)
	for &t, ti in fit.terms {
		ut := ti / nb // the user's term (categorical: one copy per linear predictor)
		gs :=
			new.groups if ut == 0 else (new.more_groups[ut - 1] if ut - 1 < len(new.more_groups) else nil)
		slot[ti], n_new[ti] = _new_group_slots(gs, t.n_groups, m, ta)
		u_new[ti] = make([]f64, n_new[ti] * t.d, ta)
	}
	xr := make([]f64, p, ta)
	ap := mod.aux_p
	ar := make([]f64, ap, ta)
	dr := make([]f64, fit.q, ta)
	zp := mod.zi_p
	zr := make([]f64, zp, ta)
	// the smooth terms' basis rows: the model's at the observed rows, else
	// at smooth_x
	ns := len(mod.smooths)
	sm_rows := make([][]f64, ns, ta)
	for &t, k in mod.smooths {
		if centred {
			sm_rows[k] = t.basis
		} else {
			sm_rows[k] = make([]f64, m * t.k, ta)
			for i in 0 ..< m {_glm_smooth_row(&t, new.smooth_x[i * ns + k], sm_rows[k][i * t.k:(i + 1) * t.k])}
		}
	}
	for s in 0 ..< S {
		d0 := fit.draws[s * fit.q:(s + 1) * fit.q]
		for &t, ti in fit.terms {
			for g in 0 ..< n_new[ti] {_term_new_effect(&t, d0, u_new[ti][g * t.d:(g + 1) * t.d])}
		}
		for i in 0 ..< m {
			for j in 0 ..< p {xr[j] = x[i * p + j] + (mod.x_mean[j] if centred else 0)}
			// the draw with row i's σ or auxiliary parameter
			for j in 0 ..< ap {ar[j] = new.aux_x[i * ap + j] + (mod.aux_x_mean[j] if centred else 0)}
			d := _glm_aux_draw(&fit, d0, ar, dr)
			if mod.family == .Categorical {
				// a category from the softmax of the K linear predictors
				etas[0] = 0
				for k in 1 ..< K {etas[k] = _glm_eta_natural(&fit, d, xr, k - 1)}
				for &t, ti in fit.terms {
					g := slot[ti][i]
					u :=
						d[t.u + g * t.d:t.u + (g + 1) * t.d] if g < t.n_groups else u_new[ti][(g - t.n_groups) * t.d:(g - t.n_groups + 1) * t.d]
					for a in 0 ..< t.d {
						wv: f64
						if t.intercept {wv = 1 if a == 0 else xr[t.slopes[a - 1]]} else {wv = xr[t.slopes[a]]}
						etas[t.category] += wv * u[a]
					}
				}
				lse := _log_sum_exp_slice(etas[:K])
				r := rand.float64()
				k := 0
				for ; k < K - 1; k += 1 {
					r -= math.exp(etas[k] - lse)
					if r < 0 {break}
				}
				out[s * m + i] = f64(k)
				continue
			}
			eta := _glm_eta_natural(&fit, d, xr)
			if new.offset != nil {eta += new.offset[i]}
			for &t, k in mod.smooths {
				xv :=
					t.xc[i] + t.center if centred && t.kind == .Spline else (new.smooth_x[i * ns + k] if !centred else 0)
				eta += _glm_smooth_value(
					&t,
					fit.smooths[k],
					d,
					sm_rows[k][i * t.k:(i + 1) * t.k],
					xv,
				)
			}
			for &t, ti in fit.terms {
				g := slot[ti][i]
				u :=
					d[t.u + g * t.d:t.u + (g + 1) * t.d] if g < t.n_groups else u_new[ti][(g - t.n_groups) * t.d:(g - t.n_groups + 1) * t.d]
				for a in 0 ..< t.d {
					wv: f64
					if t.intercept {wv = 1 if a == 0 else xr[t.slopes[a - 1]]} else {wv = xr[t.slopes[a]]}
					eta += wv * u[a]
				}
			}
			y: f64
			switch mod.family {
			case .Gaussian:
				y = st.normal_random(st.Normal{eta, d[fit.sigma_index]})
			case .Student_T:
				y = eta + d[fit.sigma_index] * st.student_t_random(st.Student_T{d[fit.nu_index]})
			case .Binomial:
				t := new.trials[i] if new.trials != nil else 1
				y = f64(st.binomial_random(st.Binomial{int(t), _sigmoid(eta)}))
			case .Poisson:
				y = _poisson_f64(math.exp(eta))
			case .Negative_Binomial:
				phi := d[fit.aux_index]
				y = _count_draw(math.exp(eta), phi, true)
			case .Gamma:
				a := d[fit.aux_index]
				y = st.gamma_random(st.Gamma{a, math.exp(eta) / a})
			case .Ordinal:
				// the latent η + logistic noise against the cutpoints
				z := eta + st.logistic_random(st.Logistic{0, 1})
				k := 0
				for c in d[:mod.n_icpt] {if c < z {k += 1}}
				y = f64(k)
			case .Categorical:
			// above
			case .Beta:
				phi := d[fit.aux_index]
				y = st.beta_random(st.Beta{_sigmoid(eta) * phi, _sigmoid(-eta) * phi})
			case .Exponential:
				y = st.exponential_random(st.Exponential{math.exp(-eta)})
			case .Weibull:
				k := d[fit.aux_index]
				y = st.weibull_random(st.Weibull{k, math.exp(eta - st.log_gamma(1 + 1 / k))})
			case .Lognormal:
				y = math.exp(st.normal_random(st.Normal{eta, d[fit.sigma_index]}))
			case .Zero_Inflated_Poisson,
			     .Zero_Inflated_Negative_Binomial,
			     .Hurdle_Poisson,
			     .Hurdle_Negative_Binomial:
				nb :=
					mod.family == .Zero_Inflated_Negative_Binomial ||
					mod.family == .Hurdle_Negative_Binomial
				phi := d[fit.aux_index] if nb else 0
				for j in 0 ..< zp {zr[j] = new.zi_x[i * zp + j] + (mod.zi_x_mean[j] if centred else 0)}
				if rand.float64() < _glm_zi_natural(&fit, d, zr) {
					y = 0
				} else if mod.family == .Hurdle_Poisson ||
				   mod.family == .Hurdle_Negative_Binomial {
					y = _positive_count(math.exp(eta), phi, nb)
				} else {
					y = _count_draw(math.exp(eta), phi, nb)
				}
			}
			out[s * m + i] = y
		}
	}
	return out
}

// Draws of the model's parameters from their priors alone, as a Bayes_Glm
// with one chain of `draws` draws: bayes_glm_predict, bayes_glm_replicate
// and bayes_glm_mean then give the prior predictive distribution. The
// default priors are scaled by y as in bayes_glm, so y is needed; the draws
// do not depend on it otherwise. ok = false for invalid input as in
// bayes_glm_model, an improper prior (flat coefficients, an improper scale
// prior) or draws < 2. Free with bayes_glm_destroy.
bayes_glm_prior :: proc(
	x: []f64,
	y: []f64,
	p: int,
	family: Glm_Family,
	options := Bayes_Glm_Options{},
	draws := 4000,
	allocator := context.allocator,
) -> (
	fit: Bayes_Glm,
	ok: bool,
) {
	if draws < 2 {return}
	m := bayes_glm_model(x, y, p, family, options, allocator) or_return
	if !_glm_proper(&m) {
		bayes_glm_model_destroy(&m)
		return {}, false
	}
	fit.model = m
	fit.allocator = allocator
	dim := m.dim
	r := Sample_Result {
		dim       = dim,
		chains    = 1,
		draws     = draws,
		samples   = make([]f64, draws * dim, allocator),
		allocator = allocator,
	}
	for s in 0 ..< draws {_glm_prior_draw(&fit.model, r.samples[s * dim:(s + 1) * dim])}
	fit.sample = r
	_glm_finish(&fit)
	return fit, true
}

// one draw of the model's parameters (on the sampled scale) from the priors
@(private)
_glm_prior_draw :: proc(m: ^Bayes_Glm_Model, th: []f64) {
	p := m.p
	family := m.family
	aux_prior := m.prior_sigma if _glm_has_sigma(family) else m.prior_aux
	w.TEMP_GUARD()
	cuts := make([]f64, m.n_icpt, context.temp_allocator)
	if family == .Ordinal {
		// iid draws, ordered: the prior restricted to ordered cutpoints
		for &c in cuts {c = _coef_prior_random(m.prior_intercept, 0)}
		_sort_f64(cuts)
		th[0] = cuts[0]
		for k in 1 ..< len(cuts) {th[k] = math.ln(cuts[k] - cuts[k - 1])}
	} else if family == .Categorical {
		for k in 0 ..< m.n_icpt {th[k] = _coef_prior_random(m.prior_intercept, 0)}
	} else {
		th[0] = _coef_prior_random(m.prior_intercept, 0)
	}
	b := m.slope_first
	if m.prior.kind == .Horseshoe {
		h := m.prior
		for j in 0 ..< p {
			th[b + j] = st.normal_random(st.STANDARD_NORMAL)
			th[b + p + j] = math.ln(_scale_prior_random({kind = .Half_T, scale = 1, df = h.df}))
		}
		th[b + 2 * p] = math.ln(
			_scale_prior_random({kind = .Half_T, scale = h.scale, df = h.global_df}),
		)
		// c² ~ inverse gamma(ν/2, ν s²/2)
		ia, ib := 0.5 * h.slab_df, 0.5 * h.slab_df * h.slab_scale * h.slab_scale
		th[b + 2 * p + 1] = -math.ln(st.gamma_random(st.Gamma{ia, 1 / ib}))
	} else {
		for j in 0 ..< p * m.blocks {th[b + j] = _coef_prior_random(m.prior, m.slope_scale[j % max(p, 1)])}
	}
	if m.aux_first >= 0 {th[m.aux_first] = math.ln(_scale_prior_random(aux_prior))}
	if m.nu_first >= 0 {th[m.nu_first] = math.ln(_scale_prior_random(m.prior_df))}
	if m.zi_first >= 0 {
		pi := clamp(st.beta_random(m.prior_zi), 1e-300, 1 - 1e-16)
		th[m.zi_first] = math.ln(pi) - math.log1p(-pi)
		for j in 0 ..< m.zi_p {th[m.zi_first + 1 + j] = _coef_prior_random(m.prior_zi_coef, m.zi_scale[j])}
	}
	for t in m.terms {
		d := t.d
		for a in 0 ..< d {th[t.first + a] = math.ln(_scale_prior_random(m.prior_tau))}
		// the canonical partial correlations of LKJ(η) are independent:
		// (z + 1)/2 ~ beta(η + (d - 2 - j)/2) for the column j
		kk := t.first + d
		for i in 1 ..< d {
			for j in 0 ..< i {
				bb := m.lkj + f64(d - 2 - j) / 2
				z := 2 * st.beta_random(st.Beta{bb, bb}) - 1
				th[kk] = math.atanh(clamp(z, -1 + 1e-16, 1 - 1e-16))
				kk += 1
			}
		}
		for q in 0 ..< t.n_groups * d {th[kk + q] = st.normal_random(st.STANDARD_NORMAL)}
	}
	for &t in m.smooths {_glm_smooth_prior_draw(m, &t, th)}
	for j in 0 ..< m.aux_p {th[m.aux_first + 1 + j] = _coef_prior_random(m.prior_aux_coef, m.aux_scale[j])}
}

// a Poisson draw as f64: for rates beyond the range of the exact sampler the
// normal approximation (its quantiles are off by a few counts), an
// infinite or NaN rate itself
@(private = "file")
_poisson_f64 :: proc(lam: f64) -> f64 {
	if math.is_nan(lam) || math.is_inf(lam) {return lam}
	if lam > 1e10 {return math.round(lam + math.sqrt(lam) * st.normal_random(st.STANDARD_NORMAL))}
	return f64(st.poisson_random(st.Poisson{lam}))
}

// a Poisson (nb = false) or negative binomial (mean mu, dispersion phi) draw
@(private = "file")
_count_draw :: proc(mu, phi: f64, nb: bool) -> f64 {
	if math.is_inf(mu) {return mu}
	lam := st.gamma_random(st.Gamma{phi, mu / phi}) if nb else mu
	return _poisson_f64(lam)
}

// a draw of the count conditional on being positive: by rejection when zero
// is unlikely, else by inversion of the truncated distribution
@(private = "file")
_positive_count :: proc(mu, phi: f64, nb: bool) -> f64 {
	p0 := math.exp(-phi * math.log1p(mu / phi)) if nb else math.exp(-mu)
	if math.is_nan(p0) {return p0}
	if p0 < 0.5 {
		for {
			y := _count_draw(mu, phi, nb)
			if !(y <= 0) {return y}
		}
	}
	// P(Y = k), k ≥ 1, relative to P(Y > 0), summed until it passes u
	LAST :: 1_000_000
	u := rand.float64() * (1 - p0) // the mass above zero
	q := mu / (phi + mu) if nb else 0
	pk := p0
	cum := 0.0
	for k := 1; k < LAST; k += 1 {
		pk = pk * (f64(k - 1) + phi) / f64(k) * q if nb else pk * mu / f64(k)
		cum += pk
		if cum >= u {return f64(k)}
	}
	// beyond the sum: a heavy tail (a tiny dispersion), or u = 1 - p0 rounded
	for _ in 0 ..< 10_000 {
		y := _count_draw(mu, phi, nb)
		if !(y < LAST) {return y}
	}
	return 1
}

@(private = "file")
_sort_f64 :: proc(x: []f64) {
	for i in 1 ..< len(x) {
		v := x[i]
		j := i
		for j > 0 && x[j - 1] > v {
			x[j] = x[j - 1]
			j -= 1
		}
		x[j] = v
	}
}

// a draw from a proper coefficient prior; default_scale for .Default
@(private)
_coef_prior_random :: proc(c: Coef_Prior, default_scale: f64) -> f64 {
	#partial switch c.kind {
	case .Default:
		return default_scale * st.normal_random(st.STANDARD_NORMAL)
	case .Normal:
		return c.loc + c.scale * st.normal_random(st.STANDARD_NORMAL)
	case .Student_T:
		return c.loc + c.scale * st.student_t_random(st.Student_T{c.df})
	}
	return math.nan_f64()
}

// a draw from a proper scale prior
@(private)
_scale_prior_random :: proc(s: Scale_Prior) -> f64 {
	#partial switch s.kind {
	case .Half_Normal:
		return s.scale * abs(st.normal_random(st.STANDARD_NORMAL))
	case .Half_Cauchy:
		return s.scale * abs(st.cauchy_random(st.Cauchy{0, 1}))
	case .Half_T:
		return s.scale * abs(st.student_t_random(st.Student_T{s.df}))
	case .Exponential:
		return s.scale * st.exponential_random(st.Exponential{1})
	case .Uniform:
		return s.scale * rand.float64()
	case .Gamma:
		return st.gamma_random(st.Gamma{s.df, s.scale})
	case .Inverse_Gamma:
		return st.inverse_gamma_random(st.Inverse_Gamma{s.df, s.scale})
	}
	return math.nan_f64()
}

// A statistic of a data set, for ppc_stat; data is passed through.
Ppc_Stat :: #type proc(y: []f64, data: rawptr) -> f64

// The statistic of the data, its draws over the replicated data sets and
// the posterior predictive p-value P(T(y_rep) ≥ T(y)). Free with
// ppc_destroy.
Ppc_Result :: struct {
	observed:   f64,
	replicated: []f64,
	p_value:    f64,
	allocator:  mem.Allocator,
}

ppc_destroy :: proc(r: ^Ppc_Result) {
	delete(r.replicated, r.allocator)
	r^ = {}
}

// The posterior (or prior) predictive check of statistic stat: its value on
// the data y (n values) against its values on every replicated data set of
// y_rep (S x n, row-major). ok = false for sizes that do not match or a NaN
// statistic.
ppc_stat :: proc(
	y: []f64,
	y_rep: []f64,
	stat: Ppc_Stat,
	data: rawptr = nil,
	allocator := context.allocator,
) -> (
	res: Ppc_Result,
	ok: bool,
) {
	n := len(y)
	if n < 1 || len(y_rep) % n != 0 || len(y_rep) == 0 {return}
	S := len(y_rep) / n
	res.observed = stat(y, data)
	if math.is_nan(res.observed) {return {}, false}
	res.replicated = make([]f64, S, allocator)
	res.allocator = allocator
	above := 0
	for s in 0 ..< S {
		t := stat(y_rep[s * n:(s + 1) * n], data)
		if math.is_nan(t) {
			ppc_destroy(&res)
			return {}, false
		}
		res.replicated[s] = t
		if t >= res.observed {above += 1}
	}
	res.p_value = f64(above) / f64(S)
	return res, true
}

// Statistics for ppc_stat: the mean, the standard deviation (divisor n - 1),
// the minimum, the maximum and the share of zeros.
ppc_mean :: proc(y: []f64, _: rawptr) -> f64 {
	m, _, _ := _mean_ss(y)
	return m
}

ppc_sd :: proc(y: []f64, _: rawptr) -> f64 {
	if len(y) < 2 {return math.nan_f64()}
	_, ss, _ := _mean_ss(y)
	return math.sqrt(ss / f64(len(y) - 1))
}

ppc_min :: proc(y: []f64, _: rawptr) -> f64 {
	v := math.inf_f64(1)
	for x in y {v = min(v, x)}
	return v
}

ppc_max :: proc(y: []f64, _: rawptr) -> f64 {
	v := math.inf_f64(-1)
	for x in y {v = max(v, x)}
	return v
}

ppc_zeros :: proc(y: []f64, _: rawptr) -> f64 {
	z := 0
	for x in y {if x == 0 {z += 1}}
	return f64(z) / f64(len(y))
}

// The leave-one-out probability integral transform: for every observation,
// P(y_rep_i ≤ y_i) under its leave-one-out predictive distribution, from
// the replicated data y_rep and the pointwise log likelihood log_lik (both
// S x n, the same draws) with PSIS weights, as ArviZ's loo_pit. For
// discrete data (discrete = true) the transform is randomized, P(y_rep_i <
// y_i) + U P(y_rep_i = y_i) with U uniform on (0, 1), so that it is
// uniform for a calibrated model. r_eff as in loo. ok = false for sizes
// that do not match or a NaN or +Inf log likelihood. Allocated; delete it.
loo_pit :: proc(
	y: []f64,
	y_rep: []f64,
	log_lik: []f64,
	r_eff: []f64 = nil,
	discrete := false,
	allocator := context.allocator,
) -> (
	pit: []f64,
	ok: bool,
) {
	n := len(y)
	if n < 1 || len(y_rep) != len(log_lik) {return}
	S := _ll_dims(log_lik, n) or_return
	if r_eff != nil && len(r_eff) != n {return}
	for v in log_lik {if math.is_nan(v) || math.is_inf(v, 1) {return}}
	pit = make([]f64, n, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	neg := make([]f64, S, context.temp_allocator)
	lw := make([]f64, S, context.temp_allocator)
	for i in 0 ..< n {
		for s in 0 ..< S {neg[s] = -log_lik[s * n + i]}
		_psis_smooth(neg, r_eff[i] if r_eff != nil else 1, lw)
		below, equal := 0.0, 0.0
		for s in 0 ..< S {
			v := y_rep[s * n + i]
			wt := math.exp(lw[s])
			if v < y[i] {
				below += wt
			} else if v == y[i] {
				equal += wt
			}
		}
		if discrete {
			pit[i] = min(1, below + rand.float64() * equal)
		} else {
			pit[i] = min(1, below + equal)
		}
	}
	return pit, true
}

// A model for simulation-based calibration. prior fills theta (dim values)
// with a draw from the prior; simulate fills y (n values) with data drawn
// given theta; posterior returns draws (S x dim, row-major, allocated with
// allocator) of the posterior given y, or ok = false. All take data, and
// draw random numbers from the context's generator.
Sbc_Model :: struct {
	dim, n:    int,
	data:      rawptr,
	prior:     proc(theta: []f64, data: rawptr),
	simulate:  proc(theta: []f64, y: []f64, data: rawptr),
	posterior: proc(y: []f64, data: rawptr, allocator: mem.Allocator) -> (draws: []f64, ok: bool),
}

// The ranks of the true parameters among the (thinned) posterior draws,
// sims x dim, each in 0 .. max_rank, and per parameter a chi-squared test
// of their uniformity over `bins` equal groups of ranks. Free with
// sbc_destroy.
Sbc_Result :: struct {
	sims, dim:  int,
	max_rank:   int, // the number of thinned draws per simulation
	ranks:      []int, // [k * dim + j]
	bins:       int,
	chi_square: []f64, // per parameter
	p_value:    []f64, // per parameter: chi-squared with bins - 1 degrees of freedom
	failed:     int, // simulations whose posterior failed (skipped)
	allocator:  mem.Allocator,
}

sbc_destroy :: proc(r: ^Sbc_Result) {
	a := r.allocator
	delete(r.ranks, a)
	delete(r.chi_square, a)
	delete(r.p_value, a)
	r^ = {}
}

// Simulation-based calibration of model over sims simulations. Every
// posterior must return the same number S of draws; the rank of θ_j is the
// number of the draws 0, thin, 2 thin, ... below it. Autocorrelated MCMC
// draws make the ranks non-uniform even for a correct sampler: thin to
// roughly independent draws. bins = 0 picks min(20, max_rank + 1). ok =
// false for invalid sizes, sims < 2, posteriors of different sizes or when
// fewer than 2 simulations succeed.
sbc :: proc(
	model: Sbc_Model,
	sims: int,
	thin := 1,
	bins := 0,
	allocator := context.allocator,
) -> (
	res: Sbc_Result,
	ok: bool,
) {
	d, n := model.dim, model.n
	if d < 1 || n < 1 || sims < 2 || thin < 1 || bins < 0 {return}
	if model.prior == nil || model.simulate == nil || model.posterior == nil {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	theta := make([]f64, d, context.temp_allocator)
	y := make([]f64, n, context.temp_allocator)
	ranks := make([dynamic]int, 0, sims * d, context.temp_allocator)
	L := -1
	failed := 0
	for _ in 0 ..< sims {
		model.prior(theta, model.data)
		model.simulate(theta, y, model.data)
		draws, pok := model.posterior(y, model.data, context.allocator)
		if !pok || len(draws) == 0 || len(draws) % d != 0 {
			delete(draws)
			failed += 1
			continue
		}
		S := len(draws) / d
		l := (S + thin - 1) / thin
		if L < 0 {L = l}
		if l != L {
			delete(draws)
			return {}, false
		}
		for j in 0 ..< d {
			r := 0
			for s := 0; s < S; s += thin {if draws[s * d + j] < theta[j] {r += 1}}
			append(&ranks, r)
		}
		delete(draws)
	}
	done := len(ranks) / d
	if done < 2 {return {}, false}
	B := bins if bins > 0 else min(20, L + 1)
	B = min(B, L + 1)
	res = Sbc_Result {
		sims       = done,
		dim        = d,
		max_rank   = L,
		ranks      = make([]int, len(ranks), allocator),
		bins       = B,
		chi_square = make([]f64, d, allocator),
		p_value    = make([]f64, d, allocator),
		failed     = failed,
		allocator  = allocator,
	}
	copy(res.ranks, ranks[:])
	// rank r falls in bin floor(r B / (L + 1)); a bin's expected count is
	// its share of the L + 1 ranks
	count := make([]int, B, context.temp_allocator)
	width := make([]int, B, context.temp_allocator)
	for r in 0 ..= L {width[r * B / (L + 1)] += 1}
	for j in 0 ..< d {
		for &c in count {c = 0}
		for k in 0 ..< done {count[res.ranks[k * d + j] * B / (L + 1)] += 1}
		x2 := 0.0
		for b in 0 ..< B {
			e := f64(done) * f64(width[b]) / f64(L + 1)
			x2 += (f64(count[b]) - e) * (f64(count[b]) - e) / e
		}
		res.chi_square[j] = x2
		res.p_value[j] = st.chi_squared_sf(st.Chi_Squared{f64(B - 1)}, x2) if B > 1 else 1
	}
	return res, true
}

// Every new row's group slot for a term with G fitted groups: a fitted
// group keeps its index, new groups (≥ G) keep theirs, and each -1 row (or
// every row when gs is nil) gets a new slot of its own after them; n_new
// is the number of new slots (indices G .. G + n_new - 1)
@(private)
_new_group_slots :: proc(gs: []int, G, m: int, allocator: mem.Allocator) -> (slot: []int, n_new: int) {
	slot = make([]int, m, allocator)
	max_g := G - 1
	for i in 0 ..< m {max_g = max(max_g, gs[i] if gs != nil else -1)}
	n_new = max_g - G + 1
	for i in 0 ..< m {
		g := gs[i] if gs != nil else -1
		if g < 0 {
			slot[i] = G + n_new
			n_new += 1
		} else {
			slot[i] = g
		}
	}
	return
}
