package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:mem"
import "core:slice"

// Sandwich covariances of estimated parameters (R's sandwich package:
// vcovHC, NeweyWest, vcovCL; statsmodels' cov_type): with the bread B,
// the model-based covariance without its scale, and the score
// contributions u_i = r_i x_i of the observations,
//
//     V = c · B M B,   M = Σ u_i u_iᵀ                          (HC0)
//
// HC1 multiplies by c = n / (n - p); HC2 and HC3 divide r_i by √(1 - h_i)
// and 1 - h_i (h the leverages). HAC (Newey-West, Bartlett kernel) adds
// Σ_{j=1..L} (1 - j/(L+1)) (Γ_j + Γ_jᵀ), Γ_j = Σ_t u_t u_{t-j}ᵀ, with the
// observations in time order. Cluster sums the scores per group:
// M = Σ_g (Σ_{i∈g} u_i)(Σ_{i∈g} u_i)ᵀ, with c set by Cluster_Adjust.
//
// glm_robust_cov / glm_set_robust_cov and nls_robust_cov /
// nls_set_robust_cov apply it to fitted models; sandwich_cov is the kernel
// for other estimators (analytics' OLS uses it).

Cov_Type :: enum {
	Model, // the model-based covariance of the fit
	HC0, // White
	HC1, // HC0 · n / (n - p)
	HC2, // leverage-adjusted: r_i / √(1 - h_i)
	HC3, // r_i / (1 - h_i), close to the jackknife
	HAC, // Newey-West
	Cluster, // scores summed per group
}

// The small-sample factor c of a Cluster covariance with G groups
Cluster_Adjust :: enum {
	Default, // Full for least squares (Gaussian identity GLM, nls, OLS), Groups for other GLMs
	Full, // G/(G-1) · (n-1)/(n-p): Stata's regress, R's vcovCL on lm, statsmodels
	Groups, // G/(G-1): Stata's maximum-likelihood estimators, R's vcovCL on glm
	None, // 1
}

Robust_Cov_Options :: struct {
	type:           Cov_Type,
	maxlags:        Maybe(int), // HAC: lags L >= 0 (nil = ⌊4 (n/100)^(2/9)⌋)
	hac_correction: bool, // HAC: multiply by n / (n - p) (statsmodels' use_correction, default off as there)
	groups:         []int, // Cluster: group label of every observation
	cluster_adjust: Cluster_Adjust,
}

// The sandwich c · B M B for n observations and p parameters: bread is
// p x p row-major, x the n x p regressor rows (row-major) and resid the n
// factors r_i of the scores u_i = r_i x_i; hat (the leverages) is needed
// for HC2 and HC3 only. Returns the covariance (p x p row-major) and, for
// Cluster, the number of groups (statsmodels and R base t tests on
// G - 1 degrees of freedom). cluster_adjust Default means Full here.
// ok is false for .Model, sizes that do not fit, fewer than 2 groups,
// n <= p for HC1, a HAC correction or Full, or negative lags.
sandwich_cov :: proc(
	bread: []f64,
	x: []f64,
	resid: []f64,
	hat: []f64,
	options: Robust_Cov_Options,
	allocator := context.allocator,
) -> (
	cov: []f64,
	clusters: int,
	ok: bool,
) {
	n := len(resid)
	if n == 0 || len(x) % n != 0 {return}
	k := len(x) / n
	if k == 0 || len(bread) != k * k || options.type == .Model {return}
	if (options.type == .HC2 || options.type == .HC3) && len(hat) != n {return}
	needs_dof :=
		options.type == .HC1 ||
		(options.type == .HAC && options.hac_correction) ||
		(options.type == .Cluster &&
				(options.cluster_adjust == .Default || options.cluster_adjust == .Full))
	if needs_dof && n <= k {return}
	if options.type == .Cluster && len(options.groups) != n {return}
	L := 0
	if options.type == .HAC {
		if lags, has := options.maxlags.?; has {
			if lags < 0 {return}
			L = lags
		} else {
			L = int(math.floor(4 * math.pow(f64(n) / 100, 2.0 / 9.0)))
		}
	}
	ta := context.temp_allocator
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	// u_i = x_i r_i (scaled for HC2 / HC3)
	xu := make([]f64, n * k, ta)
	for i in 0 ..< n {
		wi := resid[i]
		if options.type == .HC2 {
			wi = resid[i] / math.sqrt(1 - hat[i])
		} else if options.type == .HC3 {
			wi = resid[i] / (1 - hat[i])
		}
		for a in 0 ..< k {xu[i * k + a] = x[i * k + a] * wi}
	}

	// meat
	M := make([]f64, k * k, ta)
	add_outer :: proc(M: []f64, k: int, u, v: []f64, wgt: f64) {
		for a in 0 ..< k {
			for b in 0 ..< k {M[a * k + b] += wgt * u[a] * v[b]}
		}
	}
	row :: proc(xu: []f64, k, i: int) -> []f64 {return xu[i * k:(i + 1) * k]}
	scale := 1.0
	switch options.type {
	case .Model:
	case .HC0, .HC1, .HC2, .HC3:
		for i in 0 ..< n {add_outer(M, k, row(xu, k, i), row(xu, k, i), 1)}
		if options.type == .HC1 {scale = f64(n) / f64(n - k)}
	case .HAC:
		for i in 0 ..< n {add_outer(M, k, row(xu, k, i), row(xu, k, i), 1)}
		for j in 1 ..= min(L, n - 1) {
			wj := 1 - f64(j) / (f64(L) + 1)
			for t in j ..< n {
				add_outer(M, k, row(xu, k, t), row(xu, k, t - j), wj)
				add_outer(M, k, row(xu, k, t - j), row(xu, k, t), wj)
			}
		}
		if options.hac_correction {scale = f64(n) / f64(n - k)}
	case .Cluster:
		labels := slice.clone(options.groups, ta)
		slice.sort(labels)
		uniq := slice.unique(labels)
		G := len(uniq)
		if G < 2 {return}
		sums := make([]f64, G * k, ta)
		for i in 0 ..< n {
			g, _ := slice.binary_search(uniq, options.groups[i])
			for a in 0 ..< k {sums[g * k + a] += xu[i * k + a]}
		}
		for g in 0 ..< G {add_outer(M, k, row(sums, k, g), row(sums, k, g), 1)}
		switch options.cluster_adjust {
		case .Default, .Full:
			scale = f64(G) / f64(G - 1) * f64(n - 1) / f64(n - k)
		case .Groups:
			scale = f64(G) / f64(G - 1)
		case .None:
		}
		clusters = G
	}

	// c · B M B
	tmp := make([]f64, k * k, ta)
	for a in 0 ..< k {
		for b in 0 ..< k {
			s := 0.0
			for c in 0 ..< k {s += bread[a * k + c] * M[c * k + b]}
			tmp[a * k + b] = s
		}
	}
	cov = make([]f64, k * k, allocator)
	for a in 0 ..< k {
		for b in 0 ..< k {
			s := 0.0
			for c in 0 ..< k {s += tmp[a * k + c] * bread[c * k + b]}
			cov[a * k + b] = scale * s
		}
	}
	return cov, clusters, true
}

// The sandwich covariance of a GLM's coefficients (R's sandwich::vcovHC,
// NeweyWest(prewhite = FALSE), vcovCL; statsmodels' GLM cov_type): bread
// (Xᵀ W X)⁻¹ with the working weights, scores x_i w_i (y_i - μ_i) / μ'_i,
// leverages the diagonal of the weighted hat matrix (glm_influence's
// hat). The dispersion cancels. .Model gives the fit's model-based
// covariance. groups are in the order of the observations of the fit;
// cluster_adjust Default is Full for the Gaussian family with identity
// link (as R's vcovCL on lm) and Groups otherwise (as vcovCL on glm and
// Stata's maximum-likelihood estimators; statsmodels uses Full).
glm_robust_cov :: proc(
	r: ^Glm_Result,
	options: Robust_Cov_Options,
	allocator := context.allocator,
) -> (
	cov: []f64,
	ok: bool,
) {
	cov, _, ok = _glm_robust_cov(r, options, allocator)
	return
}

// Replaces the covariance of a fit by a sandwich (or, with .Model, the
// model-based one again) and recomputes std_errors, statistics, p_values
// and the intervals: z statistics, or t with use_t on df_resid
// (clusters - 1 for Cluster, as statsmodels). Sets cov_type and
// clusters; glm_prediction uses the new covariance.
// Leaves the fit unchanged when ok is false.
glm_set_robust_cov :: proc(r: ^Glm_Result, options: Robust_Cov_Options) -> (ok: bool) {
	w.TEMP_GUARD()
	cov, G := _glm_robust_cov(r, options, context.temp_allocator) or_return
	if len(r.cov) != len(cov) {return}
	copy(r.cov, cov)
	r.cov_type = options.type
	r.clusters = G
	_glm_wald_table(r)
	return true
}

// t degrees of freedom of the Wald statistics of a fit
@(private)
_glm_wald_df :: proc(r: ^Glm_Result) -> f64 {
	return f64(r.clusters - 1) if r.cov_type == .Cluster else r.df_resid
}

// std_errors, statistics, p_values and intervals from r.cov
@(private)
_glm_wald_table :: proc(r: ^Glm_Result) {
	p := len(r.params)
	conf := r.data.options.confidence if r.data.options.confidence != 0 else 0.95
	df := _glm_wald_df(r)
	crit :=
		student_t_isf(Student_T{df}, (1 - conf) / 2) if r.use_t else normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< p {
		se := math.sqrt(r.cov[j * p + j])
		b := r.params[j]
		r.std_errors[j] = se
		r.statistics[j] = b / se
		r.p_values[j] =
			_p_t(r.statistics[j], df, .Two_Sided) if r.use_t else _p_normal(r.statistics[j], .Two_Sided)
		r.ci_low[j], r.ci_high[j] = b - crit * se, b + crit * se
	}
}

@(private = "file")
_glm_robust_cov :: proc(
	r: ^Glm_Result,
	options: Robust_Cov_Options,
	allocator: mem.Allocator,
) -> (
	cov: []f64,
	clusters: int,
	ok: bool,
) {
	if r.data.y == nil {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	n, p := r.n, len(r.params)
	a, _, hat, wt := _glm_hat(r) or_return
	bread := make([]f64, p * p, ta)
	la.qr_r_inverse_cross(a, n, p, bread)
	if options.type == .Model {
		cov = make([]f64, p * p, allocator)
		for v, i in bread {cov[i] = v * r.scale}
		return cov, 0, true
	}
	m := _glm_model_of(r)
	mu, _, dmu := _glm_mu_of(r)
	x := make([]f64, n * p, ta)
	res := make([]f64, n, ta)
	for i in 0 ..< n {
		for j in 0 ..< p {x[i * p + j] = r.data.x[j * n + i]}
		// w (y - μ) / μ' with w = prior μ'² / V
		res[i] = wt[i] * _resid(&m, mu, i) / dmu[i]
	}
	opts := options
	if opts.cluster_adjust == .Default {
		opts.cluster_adjust = .Full if r.family == .Gaussian && r.link == .Identity else .Groups
	}
	return sandwich_cov(bread, x, res, hat, opts, allocator)
}
