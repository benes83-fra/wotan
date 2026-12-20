package bayes

import w "../core"
import st "../stats"
import "../util"
import "core:math"
import "core:mem"

// Bayesian generalized linear models, sampled by NUTS with the analytic
// gradient, in the spirit of R's rstanarm and brms:
//
//     η_i = α + Σ_j β_j x_ij + offset_i + Σ_t z_ti · u_t,g_t(i),   y_i ~ family(η_i)
//
// The families and their links:
// - Gaussian (identity, noise σ), Student_T (identity, scale σ and degrees
//   of freedom ν: regression robust to outliers);
// - Binomial (logit, with trials), Poisson (log, with an offset such as
//   log exposure), Negative_Binomial (log, NB2: variance μ + μ²/φ);
// - Gamma (log, shape a: variance μ²/a);
// - Ordinal (cumulative logit: P(y ≤ k) = logistic(c_k - η) for the
//   categories y = 0 .. K-1, with ordered cutpoints c_0 < ... < c_{K-2} in
//   place of the intercept);
// - Categorical (multinomial logit, as brms's categorical() and
//   stats.mnlogit: P(y = k) = e^{η_k} / Σ_l e^{η_l} for the categories y =
//   0 .. K-1, with η_0 = 0 for the baseline category 0 and for k ≥ 1 its own
//   intercept, slopes and group-level effects: K-1 linear predictors);
// - Beta (logit, precision φ: y in (0, 1) with mean μ and variance
//   μ(1 - μ)/(1 + φ), as betareg and brms);
// - survival times: Exponential (log of the mean), Weibull (log of the
//   mean, shape k: scale μ / Γ(1 + 1/k), as brms) and Lognormal (identity
//   on log y, σ the sd of log y);
// - zero-inflated counts, Zero_Inflated_Poisson and
//   Zero_Inflated_Negative_Binomial: a zero with probability π, otherwise a
//   Poisson or negative binomial count (which may be zero too);
// - hurdle counts, Hurdle_Poisson and Hurdle_Negative_Binomial: a zero with
//   probability π, otherwise a count from the zero-truncated distribution.
//   π is one probability for all rows with a beta prior, or depends on
//   predictors of its own (options.zi_x: logit π_i = ζ + Σ_j γ_j z_ij, as
//   brms's zi ~ ... and hu ~ ...): the beta prior is then on π at the
//   predictors' means, and the slopes γ_j have the slopes' default prior of
//   a logistic regression, N(0, (2.5 / sd(z_j))²).
//
// Distributional regression: the auxiliary parameter (σ, φ, a or k) can
// depend on predictors of its own (options.aux_x, as brms's sigma ~ ...,
// phi ~ ..., shape ~ ...): log σ_i = log σ̄ + Σ_j γ_j (w_ij - w̄_j), with
// the family's prior on σ̄, its value at the predictors' means, and the
// slopes γ_j N(0, (2.5 / sd(w_j))²) by default.
//
// Censored observations (Gaussian, Lognormal, Weibull, Exponential):
// options.censoring marks rows as right-censored (the value is only known
// to exceed y: survival times of subjects still alive), left-censored (at
// most y: values below a detection limit) or interval-censored (between y
// and y_upper). Their likelihood is P(Y > y), P(Y ≤ y) or P(y < Y ≤ y_upper).
//
// Group-level terms: each term t has its groups g_t(i) and varying
// coefficients, an intercept and/or slopes of some predictors (z_ti holds 1
// and those predictors' values, uncentred, as lme4). The d coefficients of
// a group, u_g = diag(τ) L z_g, have standard deviations τ and the
// correlation matrix L Lᵀ with an LKJ(η) prior on its Cholesky factor L
// (Stan's transformation); z_g ~ N(0, I) is sampled (non-centred), so that
// small τ do not trap the sampler. Several terms make crossed (plate and
// sample) or nested (batch and cask within batch) groupings.
//
// The priors are on the intercept at the centred predictors (its value at
// the predictors' means), on every slope, on σ, the dispersion (φ, a, ν)
// and every τ. The defaults are weakly informative and scaled to the data,
// as rstanarm's: an intercept N(ȳ, (2.5 s_y)²) (Gaussian, Student t) or
// N(0, 2.5²), slopes N(0, (2.5 s_y / sd(x_j))²), σ and τ exponential with
// mean s_y, where s_y = sd(y) for the identity link and 1 otherwise; φ and
// a exponential with mean 1, ν gamma(2, rate 0.1) and cutpoints Student
// t(3, 0, 2.5) (brms). The regularized horseshoe (Piironen and Vehtari
// 2017) shrinks most slopes to zero for many predictors. (rstanarm's own
// prior for group-level covariances differs.)

// The family of a GLM, with its canonical link
Glm_Family :: enum {
	Gaussian,
	Binomial,
	Poisson,
	Negative_Binomial,
	Gamma,
	Student_T,
	Ordinal,
	Beta,
	Exponential,
	Weibull,
	Lognormal,
	Zero_Inflated_Poisson,
	Zero_Inflated_Negative_Binomial,
	Hurdle_Poisson,
	Hurdle_Negative_Binomial,
	Categorical,
}

// How an observation is censored
Censoring :: enum u8 {
	None,
	Right, // the value exceeds y
	Left, // the value is at most y
	Interval, // the value lies in (y, y_upper]
}

// A prior on a coefficient
Coef_Prior_Kind :: enum {
	Default, // the weakly informative default above
	Normal, // N(loc, scale²)
	Student_T, // loc + scale t_df; df = 1 is the Cauchy (Gelman et al. 2008: Cauchy(0, 2.5) for logistic slopes)
	Flat, // improper uniform
	Horseshoe, // slopes only: the regularized horseshoe on the standardized slopes β_j sd(x_j) / s_y
}

// For .Horseshoe: β_j sd(x_j) / s_y = τ λ̃_j z_j with z_j ~ N(0, 1), local
// λ_j ~ half-t(df, 1), global τ ~ half-t(global_df, scale) and the slab
// λ̃_j = c λ_j / √(c² + τ² λ_j²), c² ~ inverse gamma(slab_df / 2, slab_df
// slab_scale² / 2). Zero fields take rstanarm's hs() defaults: scale 0.01,
// df 1, global_df 1, slab_df 4, slab_scale 2.5. Piironen and Vehtari
// suggest the global scale p₀ / (p - p₀) / √n for p₀ expected relevant
// predictors (times σ / s_y for the Gaussian family).
Coef_Prior :: struct {
	kind:                Coef_Prior_Kind,
	loc, scale, df:      f64,
	global_df:           f64,
	slab_df, slab_scale: f64,
}

// A group-level term: the group (0 .. G-1) of every row, with a varying
// intercept (unless no_intercept) and varying slopes of the predictor
// columns in slopes (0 .. p-1)
Glm_Group_Term :: struct {
	groups:       []int,
	no_intercept: bool,
	slopes:       []int,
}

// The model's options. A Scale_Prior with scale 0 (the zero value) is the
// family's default.
Bayes_Glm_Options :: struct {
	trials:            []f64, // binomial: trials per row (nil = 1, y in {0, 1}); y counts successes
	offset:            []f64, // added to η (nil = 0); log exposure for Poisson rates
	groups:            []int, // shorthand for a first term with a varying intercept: the group 0 .. G-1 of every row
	terms:             []Glm_Group_Term, // group-level terms (after the one of groups)
	prior:             Coef_Prior, // every slope
	prior_intercept:   Coef_Prior, // the intercept; ordinal: every cutpoint
	prior_sigma:       Scale_Prior, // Gaussian, Student t, Lognormal
	prior_aux:         Scale_Prior, // negative binomial φ, gamma shape (exponential with mean 1); beta φ, Weibull shape (gamma(0.01, rate 0.01), as brms)
	prior_zi:          st.Beta, // zero-inflated and hurdle families: π (zero value = beta(1, 1), uniform); with zi_x, π at the predictors' means
	zi_x:              []f64, // zero-inflated and hurdle families: n x zi_p row-major predictors of logit π (nil = one π for all rows)
	zi_p:              int, // the columns of zi_x
	prior_zi_coef:     Coef_Prior, // the slopes of logit π (Default: N(0, (2.5 / sd(z_j))²); not Horseshoe)
	aux_x:             []f64, // n x aux_p row-major predictors of log σ, log φ, log a or log k (nil = one value for all rows); not for the families without one
	aux_p:             int, // the columns of aux_x
	prior_aux_coef:    Coef_Prior, // the slopes of the log auxiliary parameter (Default: N(0, (2.5 / sd(w_j))²); not Horseshoe)
	censoring:         []Censoring, // per row (nil = none): Gaussian, Lognormal, Weibull, Exponential
	y_upper:           []f64, // per row, the upper bounds of the Interval rows (others ignored)
	prior_df:          Scale_Prior, // Student t ν (gamma(2, rate 0.1): {kind = .Gamma, df = 2, scale = 10})
	prior_tau:         Scale_Prior, // every group-level standard deviation
	lkj:               f64, // the LKJ shape η of the group-level correlations (0 = 1, uniform)
	smooths:           []Glm_Smooth, // smooth terms: penalized splines and approximate GPs of one covariate each (glm_smooth.odin)
	prior_smooth_sd:   Scale_Prior, // every smooth term's σ_s or σ_f (default: exponential with mean s_y)
	prior_lengthscale: Scale_Prior, // every Gp smooth term's length scale (default: inverse gamma(2, range of x / 10))
	categories:        int, // ordinal and categorical: K (0 = max(y) + 1)
	sample:            Sample_Options, // chains, warmup, draws, ...; has_gradient is set
}

// A resolved group-level term of the model
Glm_Term :: struct {
	groups:    []int,
	n_groups:  int,
	intercept: bool,
	slopes:    []int,
	d:         int, // coefficients per group
	first:     int, // its first parameter: d log τ, d(d-1)/2 correlation parameters, G d values z (group-major)
	block:     int, // categorical: the linear predictor it enters, η_{block+1} (0 otherwise)
}

// The model as a log density for sample, laplace, bridge_sampling and loo.
// The parameters, all unconstrained, in this order:
// - the intercept at the centred predictors (ordinal: the first cutpoint
//   and the logs of the K-2 gaps to the next ones; categorical: the K-1
//   intercepts of η_1 .. η_{K-1});
// - the p slopes (categorical: p slopes per linear predictor, η_1's
//   first; horseshoe: the p values z_j, the p values log λ_j, log τ
//   and log c²);
// - log σ (Gaussian, Student t, Lognormal), log φ (negative binomial and
//   its zero-inflated and hurdle forms, beta), log a (gamma) or log k
//   (Weibull), at the centred aux_x, followed by its aux_p slopes; then
//   log ν (Student t), then logit π (zero-inflated and
//   hurdle families; with zi_x, at the centred predictors, followed by the
//   zi_p slopes γ);
// - per group-level term: log τ (d), the correlations' Cholesky factor
//   (d(d-1)/2 values, as Stan) and the standardized effects z (G x d);
//   categorical: a copy of every term per linear predictor (terms holds
//   them term by term, η_1's copy first);
// - per smooth term: Spline its linear slope and log σ_s, Gp log σ_f and
//   log ℓ; then its k standardized coefficients z.
// Free with bayes_glm_model_destroy.
Bayes_Glm_Model :: struct {
	n, p, dim:              int,
	family:                 Glm_Family,
	x:                      []f64, // centred, n x p
	x_mean:                 []f64,
	y, trials, offset:      []f64,
	groups:                 []int, // the first term's groups (nil without terms)
	n_groups:               int, // the first term's
	terms:                  []Glm_Term,
	categories:             int, // ordinal and categorical: K
	blocks:                 int, // categorical: K-1 linear predictors; 1 otherwise
	prior, prior_intercept: Coef_Prior, // resolved: no Default
	slope_scale:            []f64, // per slope, for the default: 2.5 s_y / sd(x_j)
	prior_sigma, prior_aux: Scale_Prior,
	prior_df, prior_tau:    Scale_Prior,
	prior_zi:               st.Beta,
	zi_p:                   int, // predictors of logit π
	zi_x:                   []f64, // centred, n x zi_p
	zi_x_mean:              []f64,
	prior_zi_coef:          Coef_Prior, // Default: N(0, zi_scale²)
	zi_scale:               []f64, // per slope of logit π, for the default: 2.5 / sd(z_j)
	aux_p:                  int, // predictors of the log auxiliary parameter
	aux_x:                  []f64, // centred, n x aux_p
	aux_x_mean:             []f64,
	prior_aux_coef:         Coef_Prior, // Default: N(0, aux_scale²)
	aux_scale:              []f64, // per slope: 2.5 / sd(w_j)
	censoring:              []Censoring, // nil when no row is censored
	y_upper:                []f64, // with censoring: the upper bounds of Interval rows
	lkj:                    f64,
	smooths:                []Glm_Smooth_Term,
	prior_smooth_sd:        Scale_Prior,
	n_icpt:                 int, // 1, or K-1 cutpoints (ordinal) or intercepts (categorical)
	slope_first:            int, // the first slope parameter
	aux_first:              int, // log σ, log φ or log a; -1 for none
	nu_first:               int, // log ν; -1 for none
	zi_first:               int, // logit π (at the centred zi_x), then the zi_p slopes; -1 for none
	log_const:              f64, // the likelihood's constant: log binomial coefficients, -log y!, -n/2 log 2π
	allocator:              mem.Allocator,
}

bayes_glm_model_destroy :: proc(m: ^Bayes_Glm_Model) {
	a := m.allocator
	delete(m.x, a)
	delete(m.x_mean, a)
	delete(m.y, a)
	delete(m.trials, a)
	delete(m.offset, a)
	delete(m.censoring, a)
	delete(m.y_upper, a)
	delete(m.zi_x, a)
	delete(m.zi_x_mean, a)
	delete(m.zi_scale, a)
	delete(m.aux_x, a)
	delete(m.aux_x_mean, a)
	delete(m.aux_scale, a)
	for t in m.terms {
		delete(t.groups, a)
		delete(t.slopes, a)
	}
	delete(m.terms, a)
	for &t in m.smooths {_glm_smooth_destroy(&t, a)}
	delete(m.smooths, a)
	delete(m.slope_scale, a)
	m^ = {}
}

// Builds the model of y on the n x p row-major predictors x (without the
// intercept column; p may be 0). ok = false for sizes that do not match,
// values not finite, y outside the family's support (binomial: 0 ≤ y ≤
// trials; counts: y ≥ 0; gamma and the survival families: y > 0; beta: 0 <
// y < 1; ordinal: integers 0 .. K-1 with K ≥ 2), censoring for another
// family or with an interval's y_upper ≤ y, zi_x for another family or of
// the wrong size, a constant predictor (of x or zi_x), a term with group
// indices outside 0 .. G-1, a group without rows, no coefficients or a
// slope column outside 0 .. p-1, or a prior parameter out of range (the
// horseshoe needs p ≥ 1 and applies to the slopes only).
bayes_glm_model :: proc(
	x: []f64,
	y: []f64,
	p: int,
	family: Glm_Family,
	options := Bayes_Glm_Options{},
	allocator := context.allocator,
) -> (
	m: Bayes_Glm_Model,
	ok: bool,
) {
	o := options
	n := len(y)
	if n < 1 || p < 0 || len(x) != n * p {return}
	if o.trials != nil && (family != .Binomial || len(o.trials) != n) {return}
	if o.offset != nil && len(o.offset) != n {return}
	if o.groups != nil && len(o.groups) != n {return}
	for v in x {if !_finite1(v) {return}}
	for v in o.offset {if !_finite1(v) {return}}
	K := 0
	categorical := family == .Categorical
	if categorical &&
	   (o.offset != nil ||
			   len(o.smooths) > 0 ||
			   o.prior.kind == .Horseshoe ||
			   o.zi_x != nil ||
			   o.aux_x != nil) {return}
	if family == .Ordinal || categorical {
		K = o.categories
		if K == 0 {for v in y {K = max(K, int(v) + 1)}}
		if K < 2 {return}
	}
	for v, i in y {
		if !_finite1(v) {return}
		switch family {
		case .Binomial:
			t := o.trials[i] if o.trials != nil else 1
			if !(t > 0) || !_finite1(t) || !(v >= 0 && v <= t) {return}
		case .Poisson,
		     .Negative_Binomial,
		     .Zero_Inflated_Poisson,
		     .Zero_Inflated_Negative_Binomial,
		     .Hurdle_Poisson,
		     .Hurdle_Negative_Binomial:
			if !(v >= 0) {return}
			if family >= .Zero_Inflated_Poisson && v != math.floor(v) {return}
		case .Gamma, .Exponential, .Weibull, .Lognormal:
			if !(v > 0) {return}
		case .Beta:
			if !(v > 0 && v < 1) {return}
		case .Ordinal, .Categorical:
			if v != math.floor(v) || v < 0 || int(v) >= K {return}
		case .Gaussian, .Student_T:
		}
	}
	any_cens := false
	if o.censoring != nil {
		if len(o.censoring) != n {return}
		for c, i in o.censoring {
			if c == .None {continue}
			if c > .Interval {return}
			if family != .Gaussian &&
			   family != .Lognormal &&
			   family != .Weibull &&
			   family != .Exponential {return}
			any_cens = true
			if c == .Interval {
				if o.y_upper == nil || len(o.y_upper) != n {return}
				if !_finite1(o.y_upper[i]) || !(o.y_upper[i] > y[i]) {return}
			}
		}
	}
	zi_family := family >= .Zero_Inflated_Poisson && family <= .Hurdle_Negative_Binomial
	pz := o.prior_zi
	if pz == (st.Beta{}) {pz = {1, 1}}
	if !(pz.a > 0 && pz.b > 0) || !_finite1(pz.a) || !_finite1(pz.b) {return}
	if o.zi_p < 0 || (o.zi_p > 0) != (o.zi_x != nil) {return}
	if o.zi_p > 0 {
		if !zi_family || len(o.zi_x) != n * o.zi_p {return}
		for v in o.zi_x {if !_finite1(v) {return}}
	}
	if o.aux_p < 0 || (o.aux_p > 0) != (o.aux_x != nil) {return}
	if o.aux_p > 0 {
		#partial switch family {
		case .Binomial,
		     .Poisson,
		     .Ordinal,
		     .Exponential,
		     .Zero_Inflated_Poisson,
		     .Hurdle_Poisson,
		     .Categorical:
			return
		}
		if len(o.aux_x) != n * o.aux_p {return}
		for v in o.aux_x {if !_finite1(v) {return}}
	}
	// the terms: options.groups first
	n_terms := (1 if o.groups != nil else 0) + len(o.terms)
	term_spec := make([]Glm_Group_Term, n_terms, context.temp_allocator)
	defer delete(term_spec, context.temp_allocator)
	if o.groups != nil {term_spec[0] = {
			groups = o.groups,
		}}
	for t, i in o.terms {term_spec[i + (1 if o.groups != nil else 0)] = t}
	for t in term_spec {
		if len(t.groups) != n {return}
		if t.no_intercept && len(t.slopes) == 0 {return}
		for c, i in t.slopes {
			if c < 0 || c >= p {return}
			for c2 in t.slopes[:i] {if c2 == c {return}}
		}
		G := 0
		for g in t.groups {
			if g < 0 || g >= n {return}
			G = max(G, g + 1)
		}
		w.TEMP_GUARD()
		seen := make([]bool, G, context.temp_allocator)
		for g in t.groups {seen[g] = true}
		for s in seen {if !s {return}}
	}
	identity := family == .Gaussian || family == .Student_T
	ym, ss, _ := _mean_ss(y)
	sy := 1.0
	if identity {
		if n < 2 || !(ss > 0) {return}
		sy = math.sqrt(ss / f64(n - 1))
	}
	// lognormal: scaled as an identity link on log y; the survival
	// families: the intercept's prior centred at the log of the mean
	if family == .Lognormal {
		w.TEMP_GUARD()
		ly := make([]f64, n, context.temp_allocator)
		for v, i in y {ly[i] = math.ln(v)}
		lm, lss, _ := _mean_ss(ly)
		if n < 2 || !(lss > 0) {return}
		ym, sy = lm, math.sqrt(lss / f64(n - 1))
	}
	// priors
	coef_ok :: _coef_prior_ok
	if !coef_ok(o.prior, p > 0) || !coef_ok(o.prior_intercept, false) {return}
	if !coef_ok(o.prior_zi_coef, false) || !coef_ok(o.prior_aux_coef, false) {return}
	scale_prior :: _scale_prior_resolve
	ps, oks := scale_prior(o.prior_sigma, {kind = .Exponential, scale = sy})
	pt, okt := scale_prior(o.prior_tau, {kind = .Exponential, scale = sy})
	vague := family == .Beta || family == .Weibull
	pa, oka := scale_prior(
		o.prior_aux,
		Scale_Prior{kind = .Gamma, df = 0.01, scale = 100} if vague else Scale_Prior{kind = .Exponential, scale = 1},
	)
	pd, okd := scale_prior(o.prior_df, {kind = .Gamma, df = 2, scale = 10})
	psm, oksm := scale_prior(o.prior_smooth_sd, {kind = .Exponential, scale = sy})
	if !oks || !okt || !oka || !okd || !oksm {return}
	pls := o.prior_lengthscale
	if pls.kind == .Jeffreys {return}
	if (pls.scale != 0 || pls.kind == .Improper_Uniform) && !_scale_prior_ok(pls, false) {return}
	lkj := o.lkj if o.lkj != 0 else 1
	if !(lkj > 0) || !_finite1(lkj) {return}

	m.n, m.p, m.family, m.allocator = n, p, family, allocator
	m.categories = K
	m.blocks = K - 1 if categorical else 1
	m.prior_sigma, m.prior_tau, m.prior_aux, m.prior_df = ps, pt, pa, pd
	m.prior_zi = pz
	m.lkj = lkj
	m.prior_smooth_sd = psm
	m.prior, m.prior_intercept = o.prior, o.prior_intercept
	if m.prior.kind == .Horseshoe {
		hs := &m.prior
		if hs.scale == 0 {hs.scale = 0.01}
		if hs.df == 0 {hs.df = 1}
		if hs.global_df == 0 {hs.global_df = 1}
		if hs.slab_df == 0 {hs.slab_df = 4}
		if hs.slab_scale == 0 {hs.slab_scale = 2.5}
	}
	if m.prior_intercept.kind == .Default {
		if family == .Ordinal || categorical {
			m.prior_intercept = {
				kind  = .Student_T,
				df    = 3,
				scale = 2.5,
			}
		} else {
			loc := ym if identity || family == .Lognormal else 0
			if family == .Weibull || family == .Exponential {loc = math.ln(ym)}
			m.prior_intercept = {
				kind  = .Normal,
				loc   = loc,
				scale = 2.5 * sy,
			}
		}
	}
	m.x = make([]f64, n * p, allocator)
	m.x_mean = make([]f64, p, allocator)
	m.slope_scale = make([]f64, p, allocator)
	for j in 0 ..< p {
		s := 0.0
		for i in 0 ..< n {s += x[i * p + j]}
		m.x_mean[j] = s / f64(n)
		v := 0.0
		for i in 0 ..< n {
			d := x[i * p + j] - m.x_mean[j]
			m.x[i * p + j] = d
			v += d * d
		}
		if !(v > 0) {
			bayes_glm_model_destroy(&m)
			return {}, false
		}
		m.slope_scale[j] = 2.5 * sy / math.sqrt(v / f64(max(n - 1, 1)))
	}
	m.y = make([]f64, n, allocator)
	copy(m.y, y)
	if o.trials != nil {
		m.trials = make([]f64, n, allocator)
		copy(m.trials, o.trials)
	}
	if o.offset != nil {
		m.offset = make([]f64, n, allocator)
		copy(m.offset, o.offset)
	}
	if any_cens {
		m.censoring = make([]Censoring, n, allocator)
		copy(m.censoring, o.censoring)
		m.y_upper = make([]f64, n, allocator)
		for c, i in o.censoring {if c == .Interval {m.y_upper[i] = o.y_upper[i]}}
	}
	m.prior_zi_coef = o.prior_zi_coef
	m.prior_aux_coef = o.prior_aux_coef
	if o.aux_p > 0 {
		ap := o.aux_p
		m.aux_p = ap
		m.aux_x = make([]f64, n * ap, allocator)
		m.aux_x_mean = make([]f64, ap, allocator)
		m.aux_scale = make([]f64, ap, allocator)
		for j in 0 ..< ap {
			s := 0.0
			for i in 0 ..< n {s += o.aux_x[i * ap + j]}
			m.aux_x_mean[j] = s / f64(n)
			v := 0.0
			for i in 0 ..< n {
				d := o.aux_x[i * ap + j] - m.aux_x_mean[j]
				m.aux_x[i * ap + j] = d
				v += d * d
			}
			if !(v > 0) {
				bayes_glm_model_destroy(&m)
				return {}, false
			}
			m.aux_scale[j] = 2.5 / math.sqrt(v / f64(max(n - 1, 1)))
		}
	}
	if o.zi_p > 0 {
		zp := o.zi_p
		m.zi_p = zp
		m.zi_x = make([]f64, n * zp, allocator)
		m.zi_x_mean = make([]f64, zp, allocator)
		m.zi_scale = make([]f64, zp, allocator)
		for j in 0 ..< zp {
			s := 0.0
			for i in 0 ..< n {s += o.zi_x[i * zp + j]}
			m.zi_x_mean[j] = s / f64(n)
			v := 0.0
			for i in 0 ..< n {
				d := o.zi_x[i * zp + j] - m.zi_x_mean[j]
				m.zi_x[i * zp + j] = d
				v += d * d
			}
			if !(v > 0) {
				bayes_glm_model_destroy(&m)
				return {}, false
			}
			m.zi_scale[j] = 2.5 / math.sqrt(v / f64(max(n - 1, 1)))
		}
	}
	// the parameter layout
	m.n_icpt = K - 1 if family == .Ordinal || categorical else 1
	m.slope_first = m.n_icpt
	k := m.slope_first + (2 * p + 2 if m.prior.kind == .Horseshoe else p * m.blocks)
	m.aux_first, m.nu_first, m.zi_first = -1, -1, -1
	#partial switch family {
	case .Gaussian,
	     .Student_T,
	     .Negative_Binomial,
	     .Gamma,
	     .Beta,
	     .Weibull,
	     .Lognormal,
	     .Zero_Inflated_Negative_Binomial,
	     .Hurdle_Negative_Binomial:
		m.aux_first = k
		k += 1 + m.aux_p
	}
	if family == .Student_T {
		m.nu_first = k
		k += 1
	}
	if zi_family {
		m.zi_first = k
		k += 1 + m.zi_p
	}
	m.terms = make([]Glm_Term, n_terms * m.blocks, allocator)
	for t, i in term_spec {
		G := 0
		for g in t.groups {G = max(G, g + 1)}
		d := (0 if t.no_intercept else 1) + len(t.slopes)
		for b in 0 ..< m.blocks {
			ti := i * m.blocks + b
			m.terms[ti] = Glm_Term {
				groups    = make([]int, n, allocator),
				n_groups  = G,
				intercept = !t.no_intercept,
				slopes    = make([]int, len(t.slopes), allocator),
				d         = d,
				first     = k,
				block     = b,
			}
			copy(m.terms[ti].groups, t.groups)
			copy(m.terms[ti].slopes, t.slopes)
			k += d + d * (d - 1) / 2 + G * d
		}
	}
	m.smooths = make([]Glm_Smooth_Term, len(o.smooths), allocator)
	for sp, i in o.smooths {
		t, sok := _glm_smooth_build(sp, n, k, sy, pls, allocator)
		if !sok {
			bayes_glm_model_destroy(&m)
			return {}, false
		}
		m.smooths[i] = t
		k += 2 + t.k
	}
	m.dim = k
	if n_terms > 0 {
		m.groups = m.terms[0].groups
		m.n_groups = m.terms[0].n_groups
	}
	for i in 0 ..< n {m.log_const += _glm_log_const(&m, i)}
	return m, true
}

// the constant of observation i's log likelihood
@(private)
_glm_log_const :: proc(m: ^Bayes_Glm_Model, i: int) -> f64 {
	y := m.y[i]
	censored := m.censoring != nil && m.censoring[i] != .None
	switch m.family {
	case .Gaussian:
		return 0 if censored else -0.5 * math.ln(2 * math.PI)
	case .Binomial:
		t := m.trials[i] if m.trials != nil else 1
		return st.log_gamma(t + 1) - st.log_gamma(y + 1) - st.log_gamma(t - y + 1)
	case .Poisson,
	     .Negative_Binomial,
	     .Zero_Inflated_Poisson,
	     .Zero_Inflated_Negative_Binomial,
	     .Hurdle_Poisson,
	     .Hurdle_Negative_Binomial:
		return -st.log_gamma(y + 1)
	case .Gamma:
		return -math.ln(y)
	case .Exponential, .Weibull:
		return 0 if censored else -math.ln(y)
	case .Lognormal:
		return 0 if censored else -0.5 * math.ln(2 * math.PI) - math.ln(y)
	case .Student_T, .Ordinal, .Beta, .Categorical:
	}
	return 0
}

// whether a coefficient prior's parameters are valid (the horseshoe only
// where horseshoe_ok)
@(private)
_coef_prior_ok :: proc(c: Coef_Prior, horseshoe_ok: bool) -> bool {
	switch c.kind {
	case .Default, .Flat:
		return true
	case .Normal:
		return c.scale > 0 && _finite1(c.scale) && _finite1(c.loc)
	case .Student_T:
		return c.scale > 0 && _finite1(c.scale) && _finite1(c.loc) && c.df > 0 && _finite1(c.df)
	case .Horseshoe:
		for v in ([5]f64{c.scale, c.df, c.global_df, c.slab_df, c.slab_scale}) {
			if !(v >= 0) || !_finite1(v) {return false}
		}
		return horseshoe_ok
	}
	return false
}

// a scale prior with scale 0 (the zero value; not Improper_Uniform) as the
// default given, and whether it is valid (Jeffreys is not, outside
// bayes_meta)
@(private)
_scale_prior_resolve :: proc(s: Scale_Prior, default_: Scale_Prior) -> (Scale_Prior, bool) {
	if s.scale == 0 && s.kind != .Improper_Uniform && s.kind != .Jeffreys {return default_, true}
	if s.kind == .Jeffreys {return s, false}
	return s, _scale_prior_ok(s, false)
}

// log density and its derivative of a coefficient prior
@(private)
_coef_prior_log :: proc(c: Coef_Prior, scale: f64, b: f64) -> (lp, d: f64) {
	switch c.kind {
	case .Flat, .Horseshoe:
		return 0, 0
	case .Normal, .Default:
		s := scale if c.kind == .Default else c.scale
		z := (b - c.loc) / s
		return -0.5 * z * z - math.ln(s) - 0.5 * math.ln(2 * math.PI), -z / s
	case .Student_T:
		nu, s := c.df, c.scale
		z := (b - c.loc) / s
		lc :=
			st.log_gamma(0.5 * (nu + 1)) -
			st.log_gamma(0.5 * nu) -
			0.5 * math.ln(nu * math.PI) -
			math.ln(s)
		return lc - 0.5 * (nu + 1) * math.log1p(z * z / nu),
			-(nu + 1) * z / (s * nu * (1 + z * z / nu))
	}
	return math.nan_f64(), 0
}

// The Cholesky factor L (d x d, row-major) of a correlation matrix from its
// d(d-1)/2 unconstrained parameters y, as Stan: canonical partial
// correlations tanh(y) filled in row by row. Returns the log LKJ(eta)
// density of L plus the log Jacobian of y → L; with dL and dlp (not nil),
// their derivatives by y (dL: K blocks of d x d).
@(private)
_chol_corr :: proc(
	y: []f64,
	d: int,
	eta: f64,
	L: []f64,
	dL: []f64 = nil,
	dlp: []f64 = nil,
) -> f64 {
	K := d * (d - 1) / 2
	lp := _cholesky_corr_constrain(y, d, L, dL, dlp)
	w.TEMP_GUARD()
	dl := make([]f64, d * d, context.temp_allocator) if dlp != nil && dL != nil else nil
	lp += lkj_cholesky_log_density(L, d, eta, dl)
	if dl != nil {
		for q in 0 ..< K {
			for i in 1 ..< d {dlp[q] += dl[i * d + i] * dL[q * d * d + i * d + i]}
		}
	}
	return lp
}

// The log LKJ(eta) density of the Cholesky factor L (d x d, row-major) of
// a correlation matrix, with its normalizing constant (Lewandowski,
// Kurowicka and Joe 2009), as Stan's lkj_corr_cholesky: the density of the
// correlation matrix L Lᵀ, proportional to det(L Lᵀ)^(eta - 1), times the
// Jacobian of L → L Lᵀ. With dL (d x d, not nil) its derivatives by the
// entries of L (only the diagonal is nonzero).
lkj_cholesky_log_density :: proc(L: []f64, d: int, eta: f64, dL: []f64 = nil) -> f64 {
	if dL != nil {for &v in dL {v = 0}}
	lp := 0.0
	for k in 1 ..< d {
		dk := f64(d - k)
		b := eta + (dk - 1) / 2
		lp -= (2 * eta - 2 + dk) * dk * math.LN2 + dk * st.log_beta(b, b)
	}
	for i in 1 ..< d {
		coef := f64(d - i - 1) + 2 * eta - 2
		lii := L[i * d + i]
		lp += coef * math.ln(lii)
		if dL != nil {dL[i * d + i] = coef / lii}
	}
	return lp
}

// Stan's transformation of y (d(d-1)/2 values) to the Cholesky factor L of
// a correlation matrix: returns the log Jacobian of y → the free entries of
// L; dL (K blocks of d x d) and dlogj (K) get the derivatives when not nil
@(private)
_cholesky_corr_constrain :: proc(
	y: []f64,
	d: int,
	L: []f64,
	dL: []f64 = nil,
	dlogj: []f64 = nil,
) -> f64 {
	K := d * (d - 1) / 2
	for &v in L {v = 0}
	if dL != nil {for &v in dL {v = 0}}
	if dlogj != nil {for &v in dlogj {v = 0}}
	L[0] = 1
	lj := 0.0
	track := dL != nil || dlogj != nil
	w.TEMP_GUARD()
	dS := make([]f64, K, context.temp_allocator)
	dv := make([]f64, K, context.temp_allocator)
	kk := 0
	for i in 1 ..< d {
		S := 0.0
		for &v in dS {v = 0}
		for j in 0 ..< i {
			yk := y[kk]
			z := math.tanh(yk)
			// the Jacobian of tanh: log(1 - z²) = -2 log cosh y
			ay := abs(yk)
			lj += -2 * (ay + math.log1p(math.exp(-2 * ay)) - math.LN2)
			if dlogj != nil {dlogj[kk] += -2 * z}
			r := math.sqrt(1 - S)
			if j > 0 {
				lj += 0.5 * math.ln(1 - S)
				if dlogj != nil {for q in 0 ..< K {dlogj[q] -= 0.5 * dS[q] / (1 - S)}}
			}
			v := z * r
			L[i * d + j] = v
			if track {
				// dL = dz r + z dr, dr = -dS / (2 r)
				for q in 0 ..< K {
					dv[q] = -z * dS[q] / (2 * r)
					if q == kk {dv[q] += (1 - z * z) * r}
					if dL != nil {dL[q * d * d + i * d + j] = dv[q]}
				}
				for q in 0 ..< K {dS[q] += 2 * v * dv[q]}
			}
			S += v * v
			kk += 1
		}
		lii := math.sqrt(1 - S)
		L[i * d + i] = lii
		if dL != nil {for q in 0 ..< K {dL[q * d * d + i * d + i] = -dS[q] / (2 * lii)}}
	}
	return lj
}

// The model's parameters at x, ready for the likelihood
@(private)
_Glm_State :: struct {
	alpha:         f64,
	cut:           []f64, // ordinal: c_0 .. c_{K-2}
	beta:          []f64,
	sigma, aux:    f64, // σ (Gaussian, Student t, lognormal); φ, a or k
	nu:            f64,
	zi:            f64, // π of the zero-inflated and hurdle families (with predictors: at their means)
	lzi, lzi1:     f64, // log π, log(1 - π)
	zeta:          f64, // logit π (with predictors: at their means)
	zi_coef:       []f64, // the slopes of logit π (a view of x)
	aux_coef:      []f64, // the slopes of the log auxiliary parameter (a view of x)
	hs_tau, hs_c2: f64,
	lambda_t:      []f64, // horseshoe: the regularized λ̃_j
	tau, L, U:     [][]f64, // per term: d, d x d, G x d (U_g = diag(τ) L z_g)
	sm:            []_Glm_Smooth_State, // per smooth term
}

@(private)
_glm_state :: proc(m: ^Bayes_Glm_Model, x: []f64, allocator: mem.Allocator) -> (s: _Glm_State) {
	p := m.p
	if m.family == .Ordinal {
		s.cut = make([]f64, m.n_icpt, allocator)
		c := x[0]
		for k in 0 ..< m.n_icpt {
			if k > 0 {c += math.exp(x[k])}
			s.cut[k] = c
		}
	} else if m.family == .Categorical {
		s.cut = make([]f64, m.n_icpt, allocator)
		copy(s.cut, x[:m.n_icpt])
	} else {
		s.alpha = x[0]
	}
	s.beta = make([]f64, p * m.blocks, allocator)
	b := m.slope_first
	if m.prior.kind == .Horseshoe {
		s.lambda_t = make([]f64, p, allocator)
		s.hs_tau = math.exp(x[b + 2 * p])
		s.hs_c2 = math.exp(x[b + 2 * p + 1])
		for j in 0 ..< p {
			lam := math.exp(x[b + p + j])
			tl := s.hs_tau * lam
			s.lambda_t[j] = math.sqrt(s.hs_c2) * lam / math.sqrt(s.hs_c2 + tl * tl)
			s.beta[j] = m.slope_scale[j] / 2.5 * s.hs_tau * s.lambda_t[j] * x[b + j]
		}
	} else {
		copy(s.beta, x[b:b + p * m.blocks])
	}
	s.sigma, s.nu = 1, 0
	if m.aux_first >= 0 {
		v := math.exp(x[m.aux_first])
		if _glm_has_sigma(m.family) {s.sigma = v} else {s.aux = v}
	}
	if m.family == .Exponential {s.aux = 1}
	if m.aux_p > 0 {s.aux_coef = x[m.aux_first + 1:m.aux_first + 1 + m.aux_p]}
	if m.nu_first >= 0 {s.nu = math.exp(x[m.nu_first])}
	if m.zi_first >= 0 {
		z := x[m.zi_first]
		s.zi = _sigmoid(z)
		s.lzi, s.lzi1 = -st.log1pexp(-z), -st.log1pexp(z)
		s.zeta = z
		s.zi_coef = x[m.zi_first + 1:m.zi_first + 1 + m.zi_p]
	}
	nt := len(m.terms)
	s.tau = make([][]f64, nt, allocator)
	s.L = make([][]f64, nt, allocator)
	s.U = make([][]f64, nt, allocator)
	for t, ti in m.terms {
		d := t.d
		s.tau[ti] = make([]f64, d, allocator)
		s.L[ti] = make([]f64, d * d, allocator)
		s.U[ti] = make([]f64, t.n_groups * d, allocator)
		for a in 0 ..< d {s.tau[ti][a] = math.exp(x[t.first + a])}
		K := d * (d - 1) / 2
		_chol_corr(x[t.first + d:t.first + d + K], d, m.lkj, s.L[ti])
		z0 := t.first + d + K
		for g in 0 ..< t.n_groups {
			for a in 0 ..< d {
				v := 0.0
				for bb in 0 ..= a {v += s.L[ti][a * d + bb] * x[z0 + g * d + bb]}
				s.U[ti][g * d + a] = s.tau[ti][a] * v
			}
		}
	}
	s.sm = make([]_Glm_Smooth_State, len(m.smooths), allocator)
	for &t, k in m.smooths {s.sm[k] = _glm_smooth_state(&t, x, allocator)}
	return s
}

// the value of a term's coefficient a in row i: 1 for the intercept, else
// the (uncentred) predictor
@(private)
_term_weight :: proc(m: ^Bayes_Glm_Model, t: ^Glm_Term, i, a: int) -> f64 {
	if t.intercept {
		if a == 0 {return 1}
		c := t.slopes[a - 1]
		return m.x[i * m.p + c] + m.x_mean[c]
	}
	c := t.slopes[a]
	return m.x[i * m.p + c] + m.x_mean[c]
}

// the linear predictor of row i
@(private)
_glm_eta :: proc(m: ^Bayes_Glm_Model, s: ^_Glm_State, i: int) -> f64 {
	p := m.p
	eta := s.alpha if m.family != .Ordinal else 0
	row := m.x[i * p:(i + 1) * p]
	for j in 0 ..< p {eta += s.beta[j] * row[j]}
	if m.offset != nil {eta += m.offset[i]}
	for &t, ti in m.terms {
		g := t.groups[i]
		for a in 0 ..< t.d {eta += _term_weight(m, &t, i, a) * s.U[ti][g * t.d + a]}
	}
	for &t, k in m.smooths {eta += _glm_smooth_eta(&t, &s.sm[k], i)}
	return eta
}

// log(1 + e^x) - log 2 = log cosh(x/2) + x/2 - ... : log cosh x
@(private = "file")
_log_cosh :: proc(x: f64) -> f64 {
	a := abs(x)
	return a + math.log1p(math.exp(-2 * a)) - math.LN2
}

// whether the family's dispersion is σ (prior_sigma)
@(private)
_glm_has_sigma :: proc(f: Glm_Family) -> bool {
	return f == .Gaussian || f == .Student_T || f == .Lognormal
}

// π, log π and log(1 - π) of row i
@(private = "file")
_glm_zi_row :: proc(m: ^Bayes_Glm_Model, s: ^_Glm_State, i: int) -> (zi, lzi, lzi1: f64) {
	if m.zi_p == 0 {return s.zi, s.lzi, s.lzi1}
	z := s.zeta // logit π at the centred predictors
	row := m.zi_x[i * m.zi_p:(i + 1) * m.zi_p]
	for j in 0 ..< m.zi_p {z += s.zi_coef[j] * row[j]}
	return _sigmoid(z), -st.log1pexp(-z), -st.log1pexp(z)
}

// The log likelihood of row i at η without its constant, and its
// derivatives: by η, by the log of σ / φ / a / k, by log ν, (ordinal) by
// the cutpoints below and above y, and by row i's logit π
@(private)
_glm_row :: proc(
	m: ^Bayes_Glm_Model,
	s_in: ^_Glm_State,
	i: int,
	eta: f64,
	values_only := false, // skip the derivatives' special functions (they are not 0 then)
) -> (
	ll, de, daux, dnu, dlo, dhi, dzi: f64,
) {
	// with predictors of the auxiliary parameter: row i's value
	s := s_in
	sr: _Glm_State
	if m.aux_p > 0 {
		sr = s_in^
		row := m.aux_x[i * m.aux_p:(i + 1) * m.aux_p]
		e := 0.0
		for j in 0 ..< m.aux_p {e += s_in.aux_coef[j] * row[j]}
		if _glm_has_sigma(m.family) {sr.sigma *= math.exp(e)} else {sr.aux *= math.exp(e)}
		s = &sr
	}
	y := m.y[i]
	cens := m.censoring[i] if m.censoring != nil else .None
	zi, lzi, lzi1: f64
	if m.zi_first >= 0 {zi, lzi, lzi1 = _glm_zi_row(m, s, i)}
	switch m.family {
	case .Categorical:
	// _glm_cat_rows
	case .Gaussian, .Lognormal:
		sg := s.sigma
		v := y if m.family == .Gaussian else math.ln(y)
		if cens != .None {
			u :=
				m.y_upper[i] if m.family == .Gaussian else (math.ln(m.y_upper[i]) if cens == .Interval else 0)
			ll, de, daux = _normal_censored(cens, (v - eta) / sg, (u - eta) / sg, sg)
			return
		}
		r := v - eta
		inv2 := 1 / (sg * sg)
		ll = -math.ln(sg) - 0.5 * r * r * inv2
		de = r * inv2
		daux = -1 + r * r * inv2
	case .Exponential, .Weibull:
		ll, de, daux = _weibull_row(
			cens,
			y,
			m.y_upper[i] if cens == .Interval else 0,
			eta,
			s.aux,
			values_only,
		)
		if m.family == .Exponential {daux = 0}
	case .Beta:
		phi := s.aux
		// 1 - μ as σ(-η): no cancellation for μ near 1
		mu, mu1 := _sigmoid(eta), _sigmoid(-eta)
		a, b := mu * phi, mu1 * phi
		ly, l1y := math.ln(y), math.log1p(-y)
		ll = st.log_gamma(phi) - st.log_gamma(a) - st.log_gamma(b) + (a - 1) * ly + (b - 1) * l1y
		if values_only {return}
		pa, pb := st.digamma(a), st.digamma(b)
		de = mu * mu1 * phi * (pb - pa + ly - l1y)
		daux = phi * (st.digamma(phi) - mu * pa - mu1 * pb + mu * ly + mu1 * l1y)
	case .Zero_Inflated_Poisson, .Hurdle_Poisson:
		mu := math.exp(eta)
		if y == 0 {
			if m.family == .Hurdle_Poisson {
				ll, dzi = lzi, 1 - zi
				return
			}
			// log(π + (1 - π) e^{-μ})
			ll = _logaddexp(lzi, lzi1 - mu)
			de = -mu * math.exp(lzi1 - mu - ll)
			dzi = math.exp(lzi + lzi1 + math.ln(-st.expm1(-mu)) - ll)
			return
		}
		ll = lzi1 + y * eta - mu
		de = y - mu
		dzi = -zi
		if m.family == .Hurdle_Poisson {
			// truncated at zero: - log(1 - e^{-μ}) (≈ log μ = η where μ underflows)
			if mu > 0 {
				ll -= math.ln(-st.expm1(-mu))
				de -= mu / st.expm1(mu)
			} else {
				ll -= eta
				de -= 1
			}
		}
	case .Zero_Inflated_Negative_Binomial, .Hurdle_Negative_Binomial:
		phi := s.aux
		lphi := math.ln(phi)
		lpm :=
			eta + math.log1p(phi * math.exp(-eta)) if eta > lphi else lphi + math.log1p(math.exp(eta) / phi)
		q := math.exp(eta - lpm) // μ / (φ + μ)
		// log(1 + μ/φ) directly: lpm - lphi cancels to 0 for μ/φ below 1e-16
		L :=
			eta - lphi + math.log1p(phi * math.exp(-eta)) if eta > lphi else math.log1p(math.exp(eta - lphi))
		lp0 := -phi * L // log P(0)
		dp0_eta := -phi * q
		dp0_aux := phi * (q - L)
		if y == 0 {
			if m.family == .Hurdle_Negative_Binomial {
				ll, dzi = lzi, 1 - zi
				return
			}
			ll = _logaddexp(lzi, lzi1 + lp0)
			wt := math.exp(lzi1 + lp0 - ll)
			de, daux = wt * dp0_eta, wt * dp0_aux
			dzi = math.exp(lzi + lzi1 + math.ln(-st.expm1(lp0)) - ll)
			return
		}
		ll =
			lzi1 +
			st.log_gamma(y + phi) -
			st.log_gamma(phi) +
			phi * lphi -
			(phi + y) * lpm +
			y * eta
		de = y - (phi + y) * q
		if !values_only {daux = phi * (st.digamma(y + phi) - st.digamma(phi) + lphi + 1 - lpm - (phi + y) / (phi + math.exp(eta)))}
		dzi = -zi
		if m.family == .Hurdle_Negative_Binomial {
			// truncated at zero: - log(1 - P(0)), 1 - P(0) = 1 - e^{-x}
			x := -lp0
			if x > 0 {
				r := 1 / st.expm1(x) // P(0) / (1 - P(0))
				ll -= math.ln(-st.expm1(-x))
				de += dp0_eta * r
				daux += dp0_aux * r
			} else {
				// x underflows: 1 - P(0) ≈ x = φ L, L ≈ μ/φ; the derivatives' limits
				ll -= lphi + (math.ln(L) if L > 0 else eta - lphi)
				de -= 1
			}
		}
	case .Binomial:
		t := m.trials[i] if m.trials != nil else 1
		ll = y * eta - t * st.log1pexp(eta)
		de = y - t * _sigmoid(eta)
	case .Poisson:
		mu := math.exp(eta)
		ll = y * eta - mu
		de = y - mu
	case .Negative_Binomial:
		phi := s.aux
		lphi := math.ln(phi)
		// log(φ + μ), stably
		lpm :=
			eta + math.log1p(phi * math.exp(-eta)) if eta > lphi else lphi + math.log1p(math.exp(eta) / phi)
		ll = st.log_gamma(y + phi) - st.log_gamma(phi) + phi * lphi - (phi + y) * lpm + y * eta
		q := math.exp(eta - lpm) // μ / (φ + μ)
		de = y - (phi + y) * q
		if !values_only {daux = phi * (st.digamma(y + phi) - st.digamma(phi) + lphi + 1 - lpm - (phi + y) / (phi + math.exp(eta)))}
	case .Gamma:
		a := s.aux
		la := math.ln(a)
		ly := math.ln(y)
		ye := y * math.exp(-eta)
		ll = a * la - st.log_gamma(a) - a * eta + a * ly - a * ye
		de = -a + a * ye
		if !values_only {daux = a * (la + 1 - st.digamma(a) - eta + ly - ye)}
	case .Student_T:
		sg, nu := s.sigma, s.nu
		r := y - eta
		v := nu * sg * sg
		ll =
			st.log_gamma(0.5 * (nu + 1)) -
			st.log_gamma(0.5 * nu) -
			0.5 * math.ln(nu * math.PI) -
			math.ln(sg) -
			0.5 * (nu + 1) * math.log1p(r * r / v)
		de = (nu + 1) * r / (v + r * r)
		daux = -1 + (nu + 1) * r * r / (v + r * r)
		if values_only {return}
		dnu =
			nu *
			(0.5 * st.digamma(0.5 * (nu + 1)) -
					0.5 * st.digamma(0.5 * nu) -
					0.5 / nu -
					0.5 * math.log1p(r * r / v) +
					0.5 * (nu + 1) * r * r / (nu * (v + r * r)))
	case .Ordinal:
		k := int(y)
		K1 := m.n_icpt
		if k == 0 {
			a := s.cut[0] - eta
			ll = -st.log1pexp(-a)
			dhi = _sigmoid(-a)
		} else if k == K1 {
			b := s.cut[K1 - 1] - eta
			ll = -st.log1pexp(b)
			dlo = -_sigmoid(b)
		} else {
			a, b := s.cut[k] - eta, s.cut[k - 1] - eta
			// F(a) - F(b) = sinh((a - b)/2) / (2 cosh(a/2) cosh(b/2))
			h := 0.5 * (a - b)
			lsinh := h + math.ln(-st.expm1(-2 * h)) - math.LN2
			ll = lsinh - math.LN2 - _log_cosh(0.5 * a) - _log_cosh(0.5 * b)
			coth := 1 / math.tanh(h)
			dhi = 0.5 * coth - 0.5 * math.tanh(0.5 * a)
			dlo = -0.5 * coth - 0.5 * math.tanh(0.5 * b)
		}
		de = -(dhi + dlo)
	}
	return
}

@(private = "file")
_logaddexp :: proc(a, b: f64) -> f64 {
	m := max(a, b)
	if math.is_inf(m, -1) {return m}
	return m + math.log1p(math.exp(-abs(a - b)))
}

// log φ(z)
@(private = "file")
_log_npdf :: proc(z: f64) -> f64 {return -0.5 * z * z - 0.5 * math.ln(2 * math.PI)}

// a censored normal observation with standardized bound zl (and zu for an
// interval) and scale sg: the log probability and its derivatives by the
// mean and by log sg
@(private = "file")
_normal_censored :: proc(c: Censoring, zl, zu, sg: f64) -> (ll, de, dls: f64) {
	#partial switch c {
	case .Right:
		// log Φ(-z): d/dμ = φ(z)/Φ(-z)/σ, d/dlog σ = z φ(z)/Φ(-z)
		ll = st.normal_logcdf(st.STANDARD_NORMAL, -zl)
		h := math.exp(_log_npdf(zl) - ll)
		return ll, h / sg, zl * h
	case .Left:
		ll = st.normal_logcdf(st.STANDARD_NORMAL, zl)
		h := math.exp(_log_npdf(zl) - ll)
		return ll, -h / sg, -zl * h
	case .Interval:
		// log(Φ(zu) - Φ(zl)), from the tail where both are small
		if zl > 0 {
			a, b :=
				st.normal_logcdf(st.STANDARD_NORMAL, -zl),
				st.normal_logcdf(st.STANDARD_NORMAL, -zu)
			ll = a + math.log1p(-math.exp(b - a))
		} else {
			a, b :=
				st.normal_logcdf(st.STANDARD_NORMAL, zu), st.normal_logcdf(st.STANDARD_NORMAL, zl)
			ll = a + math.log1p(-math.exp(b - a))
		}
		pu, pl := math.exp(_log_npdf(zu) - ll), math.exp(_log_npdf(zl) - ll)
		return ll, -(pu - pl) / sg, -(zu * pu - zl * pl)
	}
	return
}

// a Weibull observation with the mean e^eta and shape k (an exponential at
// k = 1), possibly censored: the log density without -log y (or the log
// probability) and its derivatives by eta and log k. With L = k (log v -
// log λ), λ = e^eta / Γ(1 + 1/k), t = e^L: log f = log k + L - t - log y,
// log S = -t; dL/deta = -k, dL/dlog k = L - ψ(1 + 1/k).
@(private = "file")
_weibull_row :: proc(
	c: Censoring,
	y, upper, eta, k: f64,
	values_only := false,
) -> (
	ll, de, daux: f64,
) {
	g := st.log_gamma(1 + 1 / k)
	psi := 0.0 if values_only else st.digamma(1 + 1 / k)
	L := k * (math.ln(y) - eta + g)
	t := math.exp(L)
	switch c {
	case .None:
		ll = math.ln(k) + L - t
		de = -k + k * t
		daux = 1 + (1 - t) * (L - psi)
	case .Right:
		ll = -t
		de = k * t
		daux = -t * (L - psi)
	case .Left:
		// log(1 - e^{-t})
		ll = math.ln(-st.expm1(-t))
		r := 1 / st.expm1(t)
		de = -k * t * r
		daux = t * (L - psi) * r
	case .Interval:
		Lu := k * (math.ln(upper) - eta + g)
		tu := math.exp(Lu)
		dt := tu - t
		ll = -t + math.ln(-st.expm1(-dt))
		e := math.exp(-dt)
		den := -st.expm1(-dt)
		de = (k * t - e * k * tu) / den
		daux = (-t * (L - psi) + e * tu * (Lu - psi)) / den
	}
	return
}

// The log prior density of the model's top-level parameters at x (the
// sampled, unconstrained parameters), as brms's lprior, for power-scaling
// (powerscale.odin): the intercept at the centred predictors or the
// cutpoints, the slopes (with the horseshoe: its global scale τ and its
// slab c²), σ, φ, a, k, ν, π and the slopes of logit π, and the
// group-level standard deviations and correlations (LKJ, as the density of
// their Cholesky factor). Each is the density of the parameter itself,
// without the Jacobian of the transformation to x. Not included, as in
// brms: the group-level effects and the horseshoe's local scales, which are
// part of the model's hierarchy. Improper flat priors contribute 0.
bayes_glm_log_prior :: proc(m: ^Bayes_Glm_Model, x: []f64) -> f64 {
	p := m.p
	cp :: proc(c: Coef_Prior, scale, b: f64) -> f64 {
		l, _ := _coef_prior_log(c, scale, b)
		return l
	}
	sp :: proc(c: Scale_Prior, v: f64) -> f64 {
		l, _ := _scale_prior_log(c, v)
		return l
	}
	w.TEMP_GUARD()
	s := _glm_state(m, x, context.temp_allocator)
	lp := 0.0
	if m.family == .Ordinal {
		// (K-1)! Π f(c_k): iid priors restricted to ordered values
		lp += st.log_gamma(f64(m.n_icpt + 1))
		for c in s.cut {lp += cp(m.prior_intercept, 0, c)}
	} else if m.family == .Categorical {
		for c in s.cut {lp += cp(m.prior_intercept, 0, c)}
	} else {
		lp += cp(m.prior_intercept, 0, s.alpha)
	}
	if m.prior.kind == .Horseshoe {
		h := m.prior
		lp += sp({kind = .Half_T, scale = h.scale, df = h.global_df}, s.hs_tau)
		// c² ~ inverse gamma(ν/2, ν s²/2)
		ia, ib := 0.5 * h.slab_df, 0.5 * h.slab_df * h.slab_scale * h.slab_scale
		lp += ia * math.ln(ib) - st.log_gamma(ia) - (ia + 1) * math.ln(s.hs_c2) - ib / s.hs_c2
	} else {
		for j in 0 ..< p * m.blocks {lp += cp(m.prior, m.slope_scale[j % max(p, 1)], s.beta[j])}
	}
	if m.aux_first >= 0 {
		gs := _glm_has_sigma(m.family)
		lp += sp(m.prior_sigma if gs else m.prior_aux, s.sigma if gs else s.aux)
	}
	for j in 0 ..< m.aux_p {lp += cp(m.prior_aux_coef, m.aux_scale[j], s.aux_coef[j])}
	if m.nu_first >= 0 {lp += sp(m.prior_df, s.nu)}
	if m.zi_first >= 0 {
		bz := m.prior_zi
		lp += (bz.a - 1) * s.lzi + (bz.b - 1) * s.lzi1 - st.log_beta(bz.a, bz.b)
		for j in 0 ..< m.zi_p {lp += cp(m.prior_zi_coef, m.zi_scale[j], s.zi_coef[j])}
	}
	for t, ti in m.terms {
		for a in 0 ..< t.d {lp += sp(m.prior_tau, s.tau[ti][a])}
		if t.d > 1 {lp += lkj_cholesky_log_density(s.L[ti], t.d, m.lkj)}
	}
	for &t, k in m.smooths {lp += _glm_smooth_natural_prior(m, &t, &s.sm[k])}
	return lp
}

// The log posterior density of the model's parameters (with every
// constant, so that its integral is the evidence when the priors are
// proper), with its gradient when grad is not nil. data: ^Bayes_Glm_Model.
bayes_glm_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	lp, ll := _glm_log_density((^Bayes_Glm_Model)(data), x, grad)
	return lp + ll
}

// the log prior density (with the Jacobians of the sampled scale) and the
// log likelihood, with the gradient of their sum when grad is not nil;
// prior_only: without the likelihood (0)
@(private)
_glm_log_density :: proc(
	m: ^Bayes_Glm_Model,
	x: []f64,
	grad: []f64,
	prior_only := false,
) -> (
	f64,
	f64,
) {
	p := m.p
	if grad != nil {for &v in grad {v = 0}}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	s := _glm_state(m, x, ta)
	lp := 0.0

	// the intercept or the cutpoints
	gcut: []f64
	if m.family == .Ordinal {
		K1 := m.n_icpt
		gcut = make([]f64, K1, ta)
		// (K-1)! Π f(c_k): iid priors restricted to ordered values, and the
		// Jacobian of the gaps' logs
		lp += st.log_gamma(f64(K1 + 1))
		for k in 0 ..< K1 {
			l, dl := _coef_prior_log(m.prior_intercept, 0, s.cut[k])
			lp += l
			gcut[k] += dl
			if k > 0 {lp += x[k]}
		}
	} else if m.family == .Categorical {
		gcut = make([]f64, m.n_icpt, ta)
		for k in 0 ..< m.n_icpt {
			l, dl := _coef_prior_log(m.prior_intercept, 0, s.cut[k])
			lp += l
			gcut[k] += dl
		}
	} else {
		l, dl := _coef_prior_log(m.prior_intercept, 0, s.alpha)
		lp += l
		if grad != nil {grad[0] += dl}
	}
	// the slopes
	b := m.slope_first
	gbeta := make([]f64, p * m.blocks, ta)
	hs := m.prior.kind == .Horseshoe
	if hs {
		h := m.prior
		for j in 0 ..< p {
			z := x[b + j]
			lp -= 0.5 * z * z + 0.5 * math.ln(2 * math.PI)
			lam := math.exp(x[b + p + j])
			l, dl := _scale_prior_log({kind = .Half_T, scale = 1, df = h.df}, lam)
			lp += l + x[b + p + j]
			if grad != nil {
				grad[b + j] -= z
				grad[b + p + j] += dl * lam + 1
			}
		}
		l, dl := _scale_prior_log({kind = .Half_T, scale = h.scale, df = h.global_df}, s.hs_tau)
		lp += l + x[b + 2 * p]
		if grad != nil {grad[b + 2 * p] += dl * s.hs_tau + 1}
		// c² ~ inverse gamma(ν/2, ν s²/2) on the log scale
		ia, ib := 0.5 * h.slab_df, 0.5 * h.slab_df * h.slab_scale * h.slab_scale
		c2 := s.hs_c2
		lp += ia * math.ln(ib) - st.log_gamma(ia) - ia * math.ln(c2) - ib / c2
		if grad != nil {grad[b + 2 * p + 1] += -ia + ib / c2}
	} else {
		for j in 0 ..< p * m.blocks {
			l, dj := _coef_prior_log(m.prior, m.slope_scale[j % max(p, 1)], s.beta[j])
			lp += l
			gbeta[j] += dj
		}
	}
	// σ, φ, a, ν
	if m.aux_first >= 0 {
		gs := _glm_has_sigma(m.family)
		pr := m.prior_sigma if gs else m.prior_aux
		v := s.sigma if gs else s.aux
		l, dl := _scale_prior_log(pr, v)
		lp += l + x[m.aux_first] // the Jacobian of v = e^x
		if grad != nil {grad[m.aux_first] += dl * v + 1}
		for j in 0 ..< m.aux_p {
			la, dla := _coef_prior_log(m.prior_aux_coef, m.aux_scale[j], s.aux_coef[j])
			lp += la
			if grad != nil {grad[m.aux_first + 1 + j] += dla}
		}
	}
	if m.nu_first >= 0 {
		l, dl := _scale_prior_log(m.prior_df, s.nu)
		lp += l + x[m.nu_first]
		if grad != nil {grad[m.nu_first] += dl * s.nu + 1}
	}
	if m.zi_first >= 0 {
		// π ~ beta(a, b) with the Jacobian π (1 - π) of the logit
		bz := m.prior_zi
		lp += bz.a * s.lzi + bz.b * s.lzi1 - st.log_beta(bz.a, bz.b)
		if grad != nil {grad[m.zi_first] += bz.a * (1 - s.zi) - bz.b * s.zi}
		for j in 0 ..< m.zi_p {
			l, dl := _coef_prior_log(m.prior_zi_coef, m.zi_scale[j], s.zi_coef[j])
			lp += l
			if grad != nil {grad[m.zi_first + 1 + j] += dl}
		}
	}
	// the group-level terms
	dLs := make([][]f64, len(m.terms), ta)
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		for a in 0 ..< d {
			tau := s.tau[ti][a]
			l, dl := _scale_prior_log(m.prior_tau, tau)
			lp += l + x[t.first + a]
			if grad != nil {grad[t.first + a] += dl * tau + 1}
		}
		if K > 0 {
			Lw := make([]f64, d * d, ta)
			dLs[ti] = make([]f64, K * d * d, ta)
			dlp := make([]f64, K, ta)
			lp += _chol_corr(
				x[t.first + d:t.first + d + K],
				d,
				m.lkj,
				Lw,
				dLs[ti] if grad != nil else nil,
				dlp,
			)
			if grad != nil {for q in 0 ..< K {grad[t.first + d + q] += dlp[q]}}
		}
		z0 := t.first + d + K
		for q in 0 ..< t.n_groups * d {
			z := x[z0 + q]
			lp -= 0.5 * z * z + 0.5 * math.ln(2 * math.PI)
			if grad != nil {grad[z0 + q] -= z}
		}
	}
	for &t, k in m.smooths {lp += _glm_smooth_log_prior(m, &t, &s.sm[k], x, grad)}
	if math.is_inf(lp, -1) || math.is_nan(lp) || prior_only {return lp, 0}

	// the likelihood
	ll := m.log_const
	acc := _Glm_Acc {
		grad  = grad,
		gbeta = gbeta,
		gcut  = gcut,
		sums  = make([][]f64, len(m.terms), ta), // per term and group: Σ_i dℓ/dη_i z_ia
		sg    = make([][]f64, len(m.smooths), ta), // per smooth term: Σ_i dℓ/dη_i basis_ij
		sglin = make([]f64, len(m.smooths), ta), // and Σ_i dℓ/dη_i (x_i - x̄)
	}
	for t, ti in m.terms {acc.sums[ti] = make([]f64, t.n_groups * t.d, ta)}
	for t, k in m.smooths {acc.sg[k] = make([]f64, t.k, ta)}
	if m.n >= glm_parallel_min {
		ll += _glm_rows_chunked(m, &s, &acc, grad != nil)
	} else {
		acc.ll = ll
		_glm_rows(m, &s, 0, m.n, &acc, grad != nil)
		ll = acc.ll
	}
	sums, sg, sglin := acc.sums, acc.sg, acc.sglin
	if grad == nil {return lp, ll}

	// the chain rule into the parameters
	if m.family == .Ordinal {
		// c_k = x_0 + Σ_{j=1..k} e^{x_j}
		acc := 0.0
		for k := m.n_icpt - 1; k >= 0; k -= 1 {
			acc += gcut[k]
			if k > 0 {grad[k] += math.exp(x[k]) * acc + 1} else {grad[0] += acc}
		}
	} else if m.family == .Categorical {
		for k in 0 ..< m.n_icpt {grad[k] += gcut[k]}
	}
	if hs {
		// β_j = u_j τ λ̃_j z_j with λ̃_j = c λ_j / √(c² + τ² λ_j²)
		c2, tau := s.hs_c2, s.hs_tau
		for j in 0 ..< p {
			lam := math.exp(x[b + p + j])
			tl2 := tau * tau * lam * lam
			D := c2 + tl2
			gb := gbeta[j]
			bj := s.beta[j]
			grad[b + j] += gb * m.slope_scale[j] / 2.5 * tau * s.lambda_t[j]
			grad[b + p + j] += gb * bj * c2 / D
			grad[b + 2 * p] += gb * bj * c2 / D
			grad[b + 2 * p + 1] += gb * bj * 0.5 * tl2 / D
		}
	} else {
		for j in 0 ..< p * m.blocks {grad[b + j] += gbeta[j]}
	}
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		z0 := t.first + d + K
		L := s.L[ti]
		tau := s.tau[ti]
		dL := make([]f64, d * d, ta)
		for g in 0 ..< t.n_groups {
			sg := sums[ti][g * d:(g + 1) * d]
			zg := x[z0 + g * d:z0 + (g + 1) * d]
			for a in 0 ..< d {
				// log τ_a
				grad[t.first + a] += sg[a] * s.U[ti][g * d + a]
				for bb in 0 ..= a {
					grad[z0 + g * d + bb] += sg[a] * tau[a] * L[a * d + bb]
					dL[a * d + bb] += sg[a] * tau[a] * zg[bb]
				}
			}
		}
		for q in 0 ..< K {
			v := 0.0
			for e in 0 ..< d * d {v += dL[e] * dLs[ti][q * d * d + e]}
			grad[t.first + d + q] += v
		}
	}
	for &t, k in m.smooths {_glm_smooth_grad(&t, &s.sm[k], sg[k], sglin[k], grad)}
	return lp, ll
}

// sums over rows of the log likelihood (without its constant) and of its
// derivatives, as _glm_log_density adds them
@(private)
_Glm_Acc :: struct {
	ll:          f64,
	grad:        []f64, // the parameters' gradient (the row-level slots)
	gbeta, gcut: []f64, // by the slopes, by the cutpoints (ordinal)
	sums, sg:    [][]f64, // per term: by its group effects; per smooth term: by its basis coefficients
	sglin:       []f64, // per smooth term: by its linear slope
}

// rows begin ..< end of the likelihood into acc; with_grad: also the
// derivatives
@(private = "file")
_glm_rows :: proc(
	m: ^Bayes_Glm_Model,
	s: ^_Glm_State,
	begin, end: int,
	acc: ^_Glm_Acc,
	with_grad: bool,
) {
	if m.family == .Categorical {
		_glm_cat_rows(m, s, begin, end, acc, with_grad)
		return
	}
	p := m.p
	grad, gbeta, gcut := acc.grad, acc.gbeta, acc.gcut
	sums, sg, sglin := acc.sums, acc.sg, acc.sglin
	for i in begin ..< end {
		eta := _glm_eta(m, s, i)
		l, de, daux, dnu, dlo, dhi, dzi := _glm_row(m, s, i, eta, !with_grad)
		acc.ll += l
		if !with_grad {continue}
		if m.zi_first >= 0 {
			grad[m.zi_first] += dzi
			if m.zi_p > 0 {
				zrow := m.zi_x[i * m.zi_p:(i + 1) * m.zi_p]
				for j in 0 ..< m.zi_p {grad[m.zi_first + 1 + j] += dzi * zrow[j]}
			}
		}
		if m.family == .Ordinal {
			k := int(m.y[i])
			if k < m.n_icpt {gcut[k] += dhi}
			if k > 0 {gcut[k - 1] += dlo}
		} else {
			grad[0] += de
		}
		row := m.x[i * p:(i + 1) * p]
		for j in 0 ..< p {gbeta[j] += de * row[j]}
		if m.aux_first >= 0 {
			grad[m.aux_first] += daux
			if m.aux_p > 0 {
				arow := m.aux_x[i * m.aux_p:(i + 1) * m.aux_p]
				for j in 0 ..< m.aux_p {grad[m.aux_first + 1 + j] += daux * arow[j]}
			}
		}
		if m.nu_first >= 0 {grad[m.nu_first] += dnu}
		for &t, ti in m.terms {
			g := t.groups[i]
			for a in 0 ..< t.d {sums[ti][g * t.d + a] += de * _term_weight(m, &t, i, a)}
		}
		for t, k in m.smooths {
			row := t.basis[i * t.k:(i + 1) * t.k]
			for j in 0 ..< t.k {sg[k][j] += de * row[j]}
			if t.kind == .Spline {sglin[k] += de * t.xc[i]}
		}
	}
}

// From this many rows bayes_glm's likelihood runs in GLM_CHUNKS fixed chunks
// of rows on the threads (inside parallel chains, on each chain's share of
// them), added in chunk order: the result does not depend on the number of
// threads. Below it, the rows are added in order on one thread.
glm_parallel_min := 1024
@(private = "file")
GLM_CHUNKS :: 64

// the likelihood's rows in chunks: returns the log likelihood without its
// constant and adds the derivatives to acc
@(private = "file")
_glm_rows_chunked :: proc(
	m: ^Bayes_Glm_Model,
	s: ^_Glm_State,
	acc: ^_Glm_Acc,
	with_grad: bool,
) -> f64 {
	Job :: struct {
		m:         ^Bayes_Glm_Model,
		s:         ^_Glm_State,
		parts:     []_Glm_Acc,
		with_grad: bool,
	}
	ta := context.temp_allocator
	jb := Job{m, s, make([]_Glm_Acc, GLM_CHUNKS, ta), with_grad}
	if with_grad {
		for &a in jb.parts {
			a.grad = make([]f64, len(acc.grad), ta)
			a.gbeta = make([]f64, len(acc.gbeta), ta)
			if acc.gcut != nil {a.gcut = make([]f64, len(acc.gcut), ta)}
			a.sums = make([][]f64, len(acc.sums), ta)
			for v, k in acc.sums {a.sums[k] = make([]f64, len(v), ta)}
			a.sg = make([][]f64, len(acc.sg), ta)
			for v, k in acc.sg {a.sg[k] = make([]f64, len(v), ta)}
			a.sglin = make([]f64, len(acc.sglin), ta)
		}
	}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		n := jb.m.n
		for c in begin ..< end {
			_glm_rows(
				jb.m,
				jb.s,
				c * n / GLM_CHUNKS,
				(c + 1) * n / GLM_CHUNKS,
				&jb.parts[c],
				jb.with_grad,
			)
		}
	}
	util.parallel_for(GLM_CHUNKS, &jb, body)
	ll := 0.0
	for &a in jb.parts {
		ll += a.ll
		if !with_grad {continue}
		add :: proc(to, from: []f64) {for v, k in from {to[k] += v}}
		add(acc.grad, a.grad)
		add(acc.gbeta, a.gbeta)
		if acc.gcut != nil {add(acc.gcut, a.gcut)}
		for v, k in a.sums {add(acc.sums[k], v)}
		for v, k in a.sg {add(acc.sg[k], v)}
		add(acc.sglin, a.sglin)
	}
	return ll
}

// the log likelihood alone, with its constants
@(private)
_glm_log_lik :: proc(m: ^Bayes_Glm_Model, x: []f64) -> f64 {
	w.TEMP_GUARD()
	s := _glm_state(m, x, context.temp_allocator)
	if m.n >= glm_parallel_min {
		acc: _Glm_Acc
		return m.log_const + _glm_rows_chunked(m, &s, &acc, false)
	}
	ll := m.log_const
	for i in 0 ..< m.n {ll += _glm_row_value(m, &s, i)}
	return ll
}

// row i's log likelihood without its constant
@(private)
_glm_row_value :: proc(m: ^Bayes_Glm_Model, s: ^_Glm_State, i: int) -> f64 {
	if m.family == .Categorical {
		w.TEMP_GUARD()
		eta := make([]f64, m.categories, context.temp_allocator)
		return _glm_cat_eta(m, s, i, eta)
	}
	l, _, _, _, _, _, _ := _glm_row(m, s, i, _glm_eta(m, s, i), true)
	return l
}

// whether every prior is proper: no flat coefficients and no improper scale
// prior
@(private)
_glm_proper :: proc(m: ^Bayes_Glm_Model) -> bool {
	improper :: proc(s: Scale_Prior) -> bool {return(
			s.kind == .Improper_Uniform ||
			s.kind == .Jeffreys \
		)}
	if m.prior.kind == .Flat && m.p > 0 {return false}
	if m.prior_intercept.kind == .Flat {return false}
	if m.prior_zi_coef.kind == .Flat && m.zi_p > 0 {return false}
	aux_prior := m.prior_sigma if _glm_has_sigma(m.family) else m.prior_aux
	if (m.aux_first >= 0 && improper(aux_prior)) ||
	   (m.nu_first >= 0 && improper(m.prior_df)) ||
	   (len(m.terms) > 0 && improper(m.prior_tau)) {return false}
	if len(m.smooths) > 0 && improper(m.prior_smooth_sd) {return false}
	if m.aux_p > 0 && m.prior_aux_coef.kind == .Flat {return false}
	for t in m.smooths {if t.kind == .Gp && improper(t.ls_prior) {return false}}
	if len(m.smooths) > 0 &&
	   _glm_smooth_lin_prior(m).kind ==
		   .Flat {for t in m.smooths {if t.kind == .Spline {return false}}}
	return true
}

// The model for smc (sequential Monte Carlo): its log prior density on the
// sampled scale (with the Jacobians), its log likelihood and draws from the
// prior, all with every constant, so that smc's evidence is the model's.
// data: m. ok = false for an improper prior (flat coefficients, an improper
// scale prior), whose evidence is not defined.
bayes_glm_smc_model :: proc(m: ^Bayes_Glm_Model) -> (model: Smc_Model, ok: bool) {
	if !_glm_proper(m) {return}
	prior :: proc(x, grad: []f64, data: rawptr) -> f64 {
		lp, _ := _glm_log_density((^Bayes_Glm_Model)(data), x, nil, true)
		return lp
	}
	lik :: proc(x, grad: []f64, data: rawptr) -> f64 {
		return _glm_log_lik((^Bayes_Glm_Model)(data), x)
	}
	draw :: proc(x: []f64, data: rawptr) {_glm_prior_draw((^Bayes_Glm_Model)(data), x)}
	return Smc_Model{prior, lik, draw, m}, true
}

@(private)
_sigmoid :: proc(x: f64) -> f64 {
	if x >= 0 {return 1 / (1 + math.exp(-x))}
	e := math.exp(x)
	return e / (1 + e)
}

// Where a term's natural parameters are in a draw
Glm_Term_Index :: struct {
	tau:       int, // d standard deviations
	cor:       int, // d(d-1)/2 correlations, (1,0), (2,0), (2,1), ...; -1 for d = 1
	u:         int, // G x d effects, group-major: u[g * d + a]
	d:         int,
	n_groups:  int,
	intercept: bool,
	slopes:    []int, // a view of the model's term
	category:  int, // categorical: the category k whose η_k the copy enters (1 .. K-1); 0 otherwise
}

// A fitted Bayesian GLM. draws holds the parameters on their natural
// scale, draw by draw:
// - the intercept for the uncentred predictors (ordinal: the K-1
//   cutpoints instead), then the p slopes from slope_index;
// - σ (sigma_index: Gaussian, Student t, lognormal), φ, a or k
//   (aux_index: negative binomial, gamma, beta, Weibull), with aux_x at
//   the predictors' means and followed by the aux_p slopes of its log
//   (aux_slope_index); ν (nu_index:
//   Student t), π (zi_index: zero-inflated and hurdle families; with
//   predictors of π instead the intercept of logit π for the uncentred
//   zi_x, and its zi_p slopes from zi_slope_index);
// - horseshoe: the global τ and the slab c (hs_index, hs_index + 1);
// - per group-level term (terms): its τ, correlations and effects u_g =
//   diag(τ) L z_g, for the uncentred predictors. tau_index and u_index are
//   the first term's;
// - per smooth term (smooths): Spline its linear slope, σ_s and the
//   coefficients b; Gp σ_f, ℓ and the coefficients √S(√λ_j) z_j.
// An index is -1 when absent. Free with bayes_glm_destroy.
Bayes_Glm :: struct {
	model:           Bayes_Glm_Model,
	sample:          Sample_Result, // the sampler's draws of the model's parameters, with its statistics
	q:               int, // natural parameters per draw
	draws:           []f64, // [(c * n_draws + i) * q + j]
	summary:         []Chain_Summary, // per natural parameter: mean, sd, interval, MCSE, ESS, R-hat
	log_lik:         []f64, // S x n pointwise log likelihood (given the group effects), for loo and waic
	log_evidence:    f64, // SMC (options.sample.sampler = .SMC): log p(y); NaN otherwise
	log_evidence_se: f64, // its standard error from the spread of the runs
	slope_index:     int,
	sigma_index:     int,
	aux_index:       int,
	aux_slope_index: int, // the slopes of the log auxiliary parameter (with aux_x); -1 otherwise
	nu_index:        int,
	zi_index:        int,
	zi_slope_index:  int,
	hs_index:        int,
	terms:           []Glm_Term_Index,
	tau_index:       int,
	u_index:         int,
	smooths:         []Glm_Smooth_Index, // per smooth term
	allocator:       mem.Allocator,
}

bayes_glm_destroy :: proc(f: ^Bayes_Glm) {
	a := f.allocator
	bayes_glm_model_destroy(&f.model)
	sample_result_destroy(&f.sample)
	delete(f.draws, a)
	delete(f.summary, a)
	delete(f.log_lik, a)
	delete(f.terms, a)
	delete(f.smooths, a)
	f^ = {}
}

// Fits the model of bayes_glm_model by NUTS (options.sample; has_gradient is
// set, and chains start near the prior's centre with the intercept at the
// data's link-scale mean), or another sampler of options.sample. With .SMC
// (sequential Monte Carlo, options.sample.smc: runs default to chains,
// particles to draws), the fit also has the log evidence; the priors must
// be proper. ok = false for invalid input or when sampling fails.
bayes_glm :: proc(
	x: []f64,
	y: []f64,
	p: int,
	family: Glm_Family,
	options := Bayes_Glm_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Glm,
	ok: bool,
) {
	m := bayes_glm_model(x, y, p, family, options, allocator) or_return
	fit.model = m
	fit.allocator = allocator
	so := options.sample
	so.has_gradient = true
	if so.sampler == .SMC {
		sm, pok := bayes_glm_smc_model(&fit.model)
		o := so.smc
		if o.runs <= 0 {o.runs = so.chains}
		if o.particles <= 0 {o.particles = so.draws}
		o.serial = o.serial || so.serial
		r: Smc_Result
		rok := false
		if pok {r, rok = smc(sm, m.dim, o, allocator)}
		if !rok {
			bayes_glm_model_destroy(&fit.model)
			return {}, false
		}
		fit.sample = r.draws
		r.draws = {}
		_glm_finish(&fit)
		fit.log_evidence, fit.log_evidence_se = r.log_evidence, r.log_evidence_se
		smc_destroy(&r)
		return fit, true
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	if so.init == nil {so.init = _glm_init(&fit.model, context.temp_allocator)}
	sres, sok := sample(bayes_glm_log_density, &fit.model, m.dim, so, allocator)
	if !sok {
		bayes_glm_model_destroy(&fit.model)
		return {}, false
	}
	fit.sample = sres
	_glm_finish(&fit)
	return fit, true
}

// a start near the data: the intercept at the link-scale mean of y, the
// dispersion at a moment estimate, the rest at zero
@(private = "file")
_glm_init :: proc(m: ^Bayes_Glm_Model, allocator: mem.Allocator) -> []f64 {
	init := make([]f64, m.dim, allocator)
	n := m.n
	ym, ss, _ := _mean_ss(m.y)
	vy := ss / f64(max(n - 1, 1))
	exposure := 0.0
	for i in 0 ..< n {exposure += math.exp(m.offset[i]) if m.offset != nil else 1}
	switch m.family {
	case .Gaussian, .Student_T:
		init[0] = ym
		init[m.aux_first] = 0.5 * math.ln(max(vy, 1e-300))
		if m.nu_first >= 0 {init[m.nu_first] = math.ln(10.0)}
	case .Lognormal:
		w.TEMP_GUARD()
		ly := make([]f64, n, context.temp_allocator)
		for v, i in m.y {ly[i] = math.ln(v)}
		lm, lss, _ := _mean_ss(ly)
		init[0] = lm
		init[m.aux_first] = 0.5 * math.ln(max(lss / f64(max(n - 1, 1)), 1e-300))
	case .Exponential, .Weibull:
		init[0] = math.ln(ym)
	case .Beta:
		q := clamp(ym, 0.01, 0.99)
		init[0] = math.ln(q / (1 - q))
		// φ from var = μ(1 - μ)/(1 + φ)
		init[m.aux_first] = math.ln(clamp(ym * (1 - ym) / max(vy, 1e-12) - 1, 0.5, 1e4))
	case .Zero_Inflated_Poisson,
	     .Zero_Inflated_Negative_Binomial,
	     .Hurdle_Poisson,
	     .Hurdle_Negative_Binomial:
		// the share of zeros, and the mean of the positive counts
		zeros, pos := 0.0, 0.0
		for v in m.y {if v == 0 {zeros += 1} else {pos += v}}
		pz := clamp(zeros / f64(n), 0.05, 0.95)
		init[m.zi_first] = math.ln(pz / (1 - pz))
		mp := pos / max(f64(n) - zeros, 1)
		init[0] = math.ln(max(mp, 0.5) * f64(n) / exposure)
		if m.aux_first >= 0 {init[m.aux_first] = 0}
	case .Binomial:
		ts := 0.0
		for i in 0 ..< n {ts += m.trials[i] if m.trials != nil else 1}
		q := clamp(ym * f64(n) / ts, 0.01, 0.99)
		init[0] = math.ln(q / (1 - q))
	case .Poisson, .Negative_Binomial:
		init[0] = math.ln(max(ym * f64(n), 0.5) / exposure)
		if m.family == .Negative_Binomial {
			// φ from var = μ + μ²/φ
			init[m.aux_first] = math.ln(
				clamp(ym * ym / max(vy - ym, 1e-3 * ym * ym + 1e-12), 0.1, 100),
			)
		}
	case .Gamma:
		init[0] = math.ln(ym)
		init[m.aux_first] = math.ln(clamp(ym * ym / max(vy, 1e-300), 0.1, 100))
	case .Ordinal:
		// cutpoints at the logits of the cumulative proportions
		K1 := m.n_icpt
		prev := 0.0
		cum := 0.0
		for k in 0 ..< K1 {
			c := 0
			for v in m.y {if int(v) == k {c += 1}}
			cum += f64(c)
			pk := clamp((cum + 0.5) / (f64(n) + 1), 1e-3, 1 - 1e-3)
			cut := math.ln(pk / (1 - pk))
			if k == 0 {
				init[0] = cut
			} else {
				init[k] = math.ln(max(cut - prev, 0.1))
				cut = max(cut, prev + 0.1)
			}
			prev = cut
		}
	case .Categorical:
		// intercepts at the log odds of the categories against the baseline
		w.TEMP_GUARD()
		counts := make([]f64, m.categories, context.temp_allocator)
		for v in m.y {counts[int(v)] += 1}
		for k in 1 ..< m.categories {init[k - 1] = math.ln((counts[k] + 0.5) / (counts[0] + 0.5))}
	}
	if m.prior.kind == .Horseshoe {
		b := m.slope_first
		p := m.p
		init[b + 2 * p] = math.ln(m.prior.scale)
		init[b + 2 * p + 1] = 2 * math.ln(m.prior.slab_scale)
	}
	// smooth terms: σ at the prior's scale, ℓ at a quarter of the range
	for t in m.smooths {
		sd := m.prior_smooth_sd.scale
		if t.kind == .Spline {
			init[t.first + 1] = math.ln(sd) if sd > 0 else 0
		} else {
			init[t.first] = math.ln(sd) if sd > 0 else 0
			init[t.first + 1] = math.ln((t.hi - t.lo) / 4)
		}
	}
	return init
}

// the layout of the natural parameters: fit's indices, q and terms
@(private)
_glm_layout :: proc(fit: ^Bayes_Glm, allocator: mem.Allocator) {
	m := &fit.model
	q := m.n_icpt + m.p * m.blocks
	fit.slope_index = m.n_icpt
	fit.sigma_index, fit.aux_index, fit.nu_index, fit.hs_index, fit.zi_index = -1, -1, -1, -1, -1
	fit.zi_slope_index, fit.aux_slope_index = -1, -1
	if _glm_has_sigma(m.family) {
		fit.sigma_index = q
		q += 1
	} else if m.aux_first >= 0 {
		fit.aux_index = q
		q += 1
	}
	if m.aux_p > 0 {
		fit.aux_slope_index = q
		q += m.aux_p
	}
	if m.nu_first >= 0 {
		fit.nu_index = q
		q += 1
	}
	if m.zi_first >= 0 {
		fit.zi_index = q
		q += 1
		if m.zi_p > 0 {
			fit.zi_slope_index = q
			q += m.zi_p
		}
	}
	if m.prior.kind == .Horseshoe {
		fit.hs_index = q
		q += 2
	}
	fit.terms = make([]Glm_Term_Index, len(m.terms), allocator)
	for t, ti in m.terms {
		d := t.d
		K := d * (d - 1) / 2
		fit.terms[ti] = {
			tau       = q,
			cor       = q + d if K > 0 else -1,
			u         = q + d + K,
			d         = d,
			n_groups  = t.n_groups,
			intercept = t.intercept,
			slopes    = t.slopes,
			category  = t.block + 1 if m.family == .Categorical else 0,
		}
		q += d + K + t.n_groups * d
	}
	fit.tau_index, fit.u_index = -1, -1
	if len(fit.terms) > 0 {fit.tau_index, fit.u_index = fit.terms[0].tau, fit.terms[0].u}
	fit.smooths = make([]Glm_Smooth_Index, len(m.smooths), allocator)
	for t, k in m.smooths {
		ix := Glm_Smooth_Index {
			kind = t.kind,
			k    = t.k,
		}
		if t.kind == .Spline {
			ix.lin, ix.sd, ix.ls = q, q + 1, -1
		} else {
			ix.lin, ix.sd, ix.ls = -1, q, q + 1
		}
		ix.coef = q + 2
		fit.smooths[k] = ix
		q += 2 + t.k
	}
	fit.q = q
}

// the natural parameters at the internal ones th into out (fit.q values),
// and the parameters' state
@(private)
_glm_natural :: proc(
	fit: ^Bayes_Glm,
	th: []f64,
	out: []f64,
	allocator: mem.Allocator,
) -> _Glm_State {
	m := &fit.model
	p := m.p
	s := _glm_state(m, th, allocator)
	shift := 0.0 // Σ β_j x̄_j: from the centred to the uncentred predictors
	for j in 0 ..< p {
		out[fit.slope_index + j] = s.beta[j]
		shift += s.beta[j] * m.x_mean[j]
	}
	if m.family == .Categorical {
		for k in 0 ..< m.n_icpt {
			sk := 0.0
			for j in 0 ..< p {
				out[fit.slope_index + k * p + j] = s.beta[k * p + j]
				sk += s.beta[k * p + j] * m.x_mean[j]
			}
			out[k] = s.cut[k] - sk
		}
	} else if m.family == .Ordinal {
		for k in 0 ..< m.n_icpt {out[k] = s.cut[k] + shift}
	} else {
		out[0] = s.alpha - shift
	}
	if fit.sigma_index >= 0 {out[fit.sigma_index] = s.sigma}
	if fit.aux_index >= 0 {out[fit.aux_index] = s.aux}
	for j in 0 ..< m.aux_p {out[fit.aux_slope_index + j] = s.aux_coef[j]}
	if fit.nu_index >= 0 {out[fit.nu_index] = s.nu}
	if fit.zi_index >= 0 {
		if m.zi_p == 0 {
			out[fit.zi_index] = s.zi
		} else {
			// logit π for the uncentred zi_x
			z := s.zeta
			for j in 0 ..< m.zi_p {
				out[fit.zi_slope_index + j] = s.zi_coef[j]
				z -= s.zi_coef[j] * m.zi_x_mean[j]
			}
			out[fit.zi_index] = z
		}
	}
	if fit.hs_index >= 0 {
		out[fit.hs_index] = s.hs_tau
		out[fit.hs_index + 1] = math.sqrt(s.hs_c2)
	}
	for t, ti in fit.terms {
		d := t.d
		L := s.L[ti]
		for a in 0 ..< d {out[t.tau + a] = s.tau[ti][a]}
		if t.cor >= 0 {_chol_cor_out(L, d, out[t.cor:])}
		copy(out[t.u:t.u + t.n_groups * d], s.U[ti])
	}
	for ix, k in fit.smooths {
		ss := s.sm[k]
		if ix.lin >= 0 {out[ix.lin] = ss.lin}
		out[ix.sd] = ss.sd
		if ix.ls >= 0 {out[ix.ls] = ss.ls}
		copy(out[ix.coef:ix.coef + ix.k], ss.coef)
	}
	return s
}

// The natural parameters, in the layout of Bayes_Glm.draws, at the model's
// internal parameters x (for example the mode from laplace). Allocated;
// delete it.
bayes_glm_natural :: proc(m: ^Bayes_Glm_Model, x: []f64, allocator := context.allocator) -> []f64 {
	assert(len(x) == m.dim, "bayes_glm_natural: x needs the model's dim values")
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	fit := Bayes_Glm {
		model = m^,
	}
	_glm_layout(&fit, context.temp_allocator)
	out := make([]f64, fit.q, allocator)
	_glm_natural(&fit, x, out, context.temp_allocator)
	return out
}

// the natural parameters, their summary and the pointwise log likelihood
// from fit.sample
@(private)
_glm_finish :: proc(fit: ^Bayes_Glm) {
	m := &fit.model
	sres := fit.sample
	allocator := fit.allocator
	_glm_layout(fit, allocator)
	fit.log_evidence, fit.log_evidence_se = math.nan_f64(), math.nan_f64()
	q := fit.q
	S := sres.chains * sres.draws
	fit.draws = make([]f64, S * q, allocator)
	fit.log_lik = make([]f64, S * m.n, allocator)
	// each draw on its own: the same values with any number of threads
	body :: proc(data: rawptr, begin, end: int) {
		fit := (^Bayes_Glm)(data)
		m := &fit.model
		q := fit.q
		for sd in begin ..< end {
			w.TEMP_GUARD()
			th := fit.sample.samples[sd * m.dim:(sd + 1) * m.dim]
			s := _glm_natural(fit, th, fit.draws[sd * q:(sd + 1) * q], context.temp_allocator)
			ll := fit.log_lik[sd * m.n:(sd + 1) * m.n]
			for i in 0 ..< m.n {ll[i] = _glm_row_value(m, &s, i) + _glm_log_const(m, i)}
		}
	}
	util.parallel_for(S, fit, body)
	view := Sample_Result {
		dim     = q,
		chains  = sres.chains,
		draws   = sres.draws,
		samples = fit.draws,
	}
	fit.summary = sample_summary(view, 0.95, allocator)
}

// the linear predictor of a draw d of the natural parameters at the
// uncentred predictors x_new, without group-level terms; ordinal: without
// the cutpoints
@(private)
_glm_eta_natural :: proc(fit: ^Bayes_Glm, d: []f64, x_new: []f64, block := 0) -> f64 {
	p := fit.model.p
	eta := d[block] if fit.model.family != .Ordinal else 0
	for j in 0 ..< p {eta += d[fit.slope_index + block * p + j] * x_new[j]}
	return eta
}

// a group-level term's contribution at a draw: a fitted group g, or new
// effects drawn from N(0, Σ) into scratch (d values) when g is outside
// 0 .. G-1
@(private)
_glm_term_natural :: proc(
	t: ^Glm_Term_Index,
	d: []f64,
	x_new: []f64,
	g: int,
	scratch: []f64,
) -> f64 {
	D := t.d
	u: []f64
	if g >= 0 && g < t.n_groups {
		u = d[t.u + g * D:t.u + (g + 1) * D]
	} else {
		u = scratch[:D]
		_term_new_effect(t, d, u)
	}
	v := 0.0
	for a in 0 ..< D {
		wv: f64
		if t.intercept {
			wv = 1 if a == 0 else x_new[t.slopes[a - 1]]
		} else {
			wv = x_new[t.slopes[a]]
		}
		v += wv * u[a]
	}
	return v
}

// a new group's effects ~ N(0, Σ), Σ from the draw's τ and correlations
@(private)
_term_new_effect :: proc(t: ^Glm_Term_Index, d: []f64, u: []f64) {
	D := t.d
	w.TEMP_GUARD()
	R := make([]f64, D * D, context.temp_allocator)
	for a in 0 ..< D {R[a * D + a] = 1}
	kk := 0
	for a in 1 ..< D {
		for b in 0 ..< a {
			R[a * D + b] = d[t.cor + kk]
			R[b * D + a] = d[t.cor + kk]
			kk += 1
		}
	}
	// the Cholesky factor of R, then u = diag(τ) L z
	L := make([]f64, D * D, context.temp_allocator)
	for a in 0 ..< D {
		for b in 0 ..= a {
			s := R[a * D + b]
			for c in 0 ..< b {s -= L[a * D + c] * L[b * D + c]}
			L[a * D + b] = math.sqrt(max(s, 0)) if a == b else s / L[b * D + b]
		}
	}
	z := make([]f64, D, context.temp_allocator)
	for &v in z {v = st.normal_random(st.STANDARD_NORMAL)}
	for a in 0 ..< D {
		v := 0.0
		for b in 0 ..= a {v += L[a * D + b] * z[b]}
		u[a] = d[t.tau + a] * v
	}
}

// a draw d of the natural parameters with σ or the auxiliary parameter at
// the uncentred predictors w_new (aux_p values), in dr (q values); d itself
// without aux_x
@(private)
_glm_aux_draw :: proc(fit: ^Bayes_Glm, d: []f64, w_new: []f64, dr: []f64) -> []f64 {
	m := &fit.model
	if m.aux_p == 0 {return d}
	copy(dr, d)
	e := 0.0
	for j in 0 ..< m.aux_p {e += d[fit.aux_slope_index + j] * (w_new[j] - m.aux_x_mean[j])}
	idx := fit.sigma_index if fit.sigma_index >= 0 else fit.aux_index
	dr[idx] = d[idx] * math.exp(e)
	return dr
}

// π of a draw d of the natural parameters at the uncentred predictors of π
// z_new (zi_p values; nil without them)
@(private)
_glm_zi_natural :: proc(fit: ^Bayes_Glm, d: []f64, z_new: []f64) -> f64 {
	if fit.model.zi_p == 0 {return d[fit.zi_index]}
	z := d[fit.zi_index]
	for j in 0 ..< fit.model.zi_p {z += d[fit.zi_slope_index + j] * z_new[j]}
	return _sigmoid(z)
}

// the mean response at linear predictor eta for a draw d; zi: π (the
// zero-inflated and hurdle families)
@(private)
_glm_mean_at :: proc(fit: ^Bayes_Glm, d: []f64, eta: f64, zi: f64 = 0) -> f64 {
	switch fit.model.family {
	case .Binomial, .Beta:
		return _sigmoid(eta)
	case .Poisson, .Negative_Binomial, .Gamma, .Exponential, .Weibull:
		return math.exp(eta)
	case .Gaussian, .Student_T:
		return eta
	case .Lognormal:
		sg := d[fit.sigma_index]
		return math.exp(eta + 0.5 * sg * sg)
	case .Zero_Inflated_Poisson, .Zero_Inflated_Negative_Binomial:
		return (1 - zi) * math.exp(eta)
	case .Hurdle_Poisson, .Hurdle_Negative_Binomial:
		// (1 - π) E[Y | Y > 0] = (1 - π) μ / (1 - P(0))
		mu := math.exp(eta)
		lp0 := -mu
		if fit.model.family == .Hurdle_Negative_Binomial {
			phi := d[fit.aux_index]
			lp0 = phi * (math.ln(phi) - math.ln(phi + mu))
		}
		return (1 - zi) * mu / -st.expm1(lp0)
	case .Ordinal:
		// E[y] = Σ_k P(y > k) over the cutpoints
		e := 0.0
		for k in 0 ..< fit.model.n_icpt {e += _sigmoid(eta - d[k])}
		return e
	case .Categorical:
	}
	return eta
}

// Draws of the mean response at the uncentred predictors x_new (p values):
// the probability (binomial; times trials for the expected count), the
// rate per unit of exposure (Poisson, negative binomial; offset 0), the
// mean (Gaussian, gamma, beta, the survival families; lognormal
// e^(η + σ²/2); zero-inflated and hurdle counts including their zeros), the
// location (Student t) or the expected category E[y] (ordinal). group is the first group-level term's group
// (0 .. G-1) or a new group (-1: its effects drawn from N(0, Σ) with the
// context's generator); more_groups gives the groups of the further terms
// (nil: new groups); zi_new the uncentred predictors of π (zi_p values,
// with zi_x); smooth_new the covariate of every smooth term (one value
// each; needed with smooth terms; a Gp term outside its domain gives NaN);
// aux_new the uncentred predictors of the auxiliary parameter (aux_p
// values, with aux_x; they matter for the lognormal and hurdle negative
// binomial means). Allocated; delete it.
bayes_glm_mean :: proc(
	fit: Bayes_Glm,
	x_new: []f64,
	group := -1,
	more_groups: []int = nil,
	zi_new: []f64 = nil,
	smooth_new: []f64 = nil,
	aux_new: []f64 = nil,
	allocator := context.allocator,
) -> []f64 {
	fit := fit
	p := fit.model.p
	assert(
		fit.model.family != .Categorical,
		"bayes_glm_mean: categorical fits have bayes_glm_probs",
	)
	assert(len(x_new) == p, "bayes_glm_mean: x_new needs one value per predictor")
	assert(
		len(zi_new) == fit.model.zi_p,
		"bayes_glm_mean: zi_new needs one value per predictor of π",
	)
	assert(
		len(aux_new) == fit.model.aux_p,
		"bayes_glm_mean: aux_new needs one value per predictor of the auxiliary parameter",
	)
	assert(
		len(smooth_new) == len(fit.smooths),
		"bayes_glm_mean: smooth_new needs one value per smooth term",
	)
	S := fit.sample.chains * fit.sample.draws
	out := make([]f64, S, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	rows := make([][]f64, len(fit.smooths), context.temp_allocator)
	defined := true
	for &t, k in fit.model.smooths {
		rows[k] = make([]f64, t.k, context.temp_allocator)
		if !_glm_smooth_row(&t, smooth_new[k], rows[k]) {defined = false}
	}
	scratch: [64]f64
	dr := make([]f64, fit.q, context.temp_allocator)
	for s in 0 ..< S {
		d := fit.draws[s * fit.q:(s + 1) * fit.q]
		eta := _glm_eta_natural(&fit, d, x_new)
		for &t, ti in fit.terms {
			g :=
				group if ti == 0 else (more_groups[ti - 1] if more_groups != nil && ti - 1 < len(more_groups) else -1)
			eta += _glm_term_natural(&t, d, x_new, g, scratch[:])
		}
		if !defined {out[s] = math.nan_f64(); continue}
		for &t, k in fit.model.smooths {eta += _glm_smooth_value(&t, fit.smooths[k], d, rows[k], smooth_new[k])}
		zi := _glm_zi_natural(&fit, d, zi_new) if fit.zi_index >= 0 else 0
		out[s] = _glm_mean_at(&fit, _glm_aux_draw(&fit, d, aux_new, dr), eta, zi)
	}
	return out
}
