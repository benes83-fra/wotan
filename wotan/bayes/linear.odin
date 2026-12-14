package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "base:runtime"
import "core:math"

// Bayesian linear regression with the conjugate normal-inverse-gamma prior:
// y = Xβ + ε with ε ~ N(0, σ² I), σ² ~ Inverse_Gamma{alpha, beta} and
// β | σ² ~ N(m0, σ² Λ0⁻¹). The posterior has the same form, so everything
// is exact: β follows a multivariate t, σ² an inverse gamma, and a new
// observation a t distribution.
//
// x is the full n x k design matrix, row-major: include a column of ones
// for an intercept. The prior may be improper: a zero precision (nil) is
// flat, and alpha = beta = 0 gives p(σ²) ∝ 1/σ². The zero value
// Linear_Prior{} is the reference prior p(β, σ²) ∝ 1/σ², whose posterior
// reproduces least squares: the mean is the least-squares estimate and the
// equal-tailed intervals are the classical t confidence intervals.

// The prior β | σ² ~ N(mean, σ² precision⁻¹), σ² ~ Inverse_Gamma{alpha,
// beta}. mean has k values (nil = zero); precision is k x k, row-major,
// symmetric and positive semi-definite (nil = zero). Directions without
// precision are flat and carry no σ factor, so with a flat β the posterior
// of σ² is Inverse_Gamma{alpha + (n - k)/2, beta + RSS/2}.
Linear_Prior :: struct {
	mean:      []f64,
	precision: []f64,
	alpha:     f64,
	beta:      f64,
}

// The posterior of the linear model. mean, precision, factor, scale and
// coefficients.scale are owned (coefficients.loc views mean); free with
// linear_posterior_destroy. It has the form of the prior:
// Linear_Prior{mean, precision, alpha, beta} is the prior for more data.
Linear_Posterior :: struct {
	k:            int, // coefficients
	mean:         []f64, // mn = Λn⁻¹ (Λ0 m0 + Xᵀy)
	precision:    []f64, // Λn = Λ0 + XᵀX, k x k
	factor:       []f64, // L with Λn = L Lᵀ, lower triangular, k x k (from the QR factorization)
	scale:        []f64, // Λn⁻¹, k x k
	alpha:        f64, // αn = α0 + (n - k + rank Λ0)/2
	beta:         f64, // βn = β0 + (|y - X mn|² + (mn - m0)ᵀ Λ0 (mn - m0))/2
	coefficients: st.Mv_T, // β: Mv_T{2αn, mn, βn/αn Λn⁻¹}
	variance:     st.Inverse_Gamma, // σ²: Inverse_Gamma{αn, βn}
}

linear_posterior_destroy :: proc(p: ^Linear_Posterior, allocator := context.allocator) {
	delete(p.mean, allocator)
	delete(p.precision, allocator)
	delete(p.factor, allocator)
	delete(p.scale, allocator)
	delete(p.coefficients.scale, allocator)
	p^ = {}
}

// The factor of the prior precision: Λ0 = L Lᵀ with L lower triangular
// (rank columns nonzero), log |Λ0| when it has full rank. Zero rank for
// nil. ok = false for a precision that is not symmetric positive
// semi-definite or not finite.
@(private = "file")
_precision_factor :: proc(prec: []f64, k: int, l: []f64) -> (rank: int, log_det: f64, ok: bool) {
	if prec == nil {return 0, 0, true}
	if len(prec) != k * k {return}
	big := 0.0
	for v in prec {
		if math.is_nan(v) || math.is_inf(v) {return}
		big = max(big, abs(v))
	}
	for i in 0 ..< k {
		for j in 0 ..< i {
			if abs(prec[i * k + j] - prec[j * k + i]) > 1e-12 * big {return}
		}
	}
	if big == 0 {return 0, 0, true}
	copy(l, prec)
	if la.chol_factor(l, k) {
		for i in 0 ..< k {log_det += 2 * math.ln(l[i * k + i])}
		return k, log_det, true
	}
	// semi-definite: skip the singular pivots, then check L Lᵀ = Λ0 so that
	// an indefinite matrix is refused
	copy(l, prec)
	skip := make([]bool, k, context.temp_allocator)
	rank = la.chol_factor_semidefinite(l, k, 1e-12, skip)
	for i in 0 ..< k {
		for j in 0 ..< k {
			if j > i || skip[j] {l[i * k + j] = 0}
		}
	}
	for i in 0 ..< k {
		for j in 0 ..= i {
			s := 0.0
			for c in 0 ..= j {s += l[i * k + c] * l[j * k + c]}
			if abs(s - prec[i * k + j]) > 1e-9 * big {return}
		}
	}
	return rank, math.NEG_INF_F64, true
}

// The posterior from the n x k design x (row-major) and y (n = len(y)). The
// mean and scale come from a QR factorization of x stacked on the prior's
// Cholesky factor, so the reference prior is as accurate as least squares.
// ok = false (nothing allocated) for sizes that do not match, values that
// are not finite, an invalid prior (precision not symmetric positive
// semi-definite, alpha or beta not finite, beta < 0), a posterior precision
// that is singular (collinear columns not tied down by the prior) or
// αn, βn not positive.
linear_posterior :: proc(
	x: []f64,
	y: []f64,
	k: int,
	prior := Linear_Prior{},
	allocator := context.allocator,
) -> (
	post: Linear_Posterior,
	ok: bool,
) {
	post, _, ok = _linear_fit(x, y, k, prior, allocator)
	return
}

// the posterior and log |Λn| from the diagonal of R
@(private = "file")
_linear_fit :: proc(
	x: []f64,
	y: []f64,
	k: int,
	prior: Linear_Prior,
	allocator: runtime.Allocator,
) -> (
	post: Linear_Posterior,
	log_det: f64,
	ok: bool,
) {
	n := len(y)
	if k < 1 || len(x) != n * k {return}
	if prior.mean != nil && len(prior.mean) != k {return}
	if math.is_nan(prior.alpha) || math.is_inf(prior.alpha) {return}
	if !(prior.beta >= 0) || math.is_inf(prior.beta) {return}
	for v in x {if math.is_nan(v) || math.is_inf(v) {return}}
	for v in y {if math.is_nan(v) || math.is_inf(v) {return}}
	for v in prior.mean {if math.is_nan(v) || math.is_inf(v) {return}}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	l := make([]f64, k * k, context.temp_allocator)
	rank, _ := _precision_factor(prior.precision, k, l) or_return
	// [x; Lᵀ] b = [y; Lᵀ m0] by least squares, column-major
	m := n + k
	a := make([]f64, m * k, context.temp_allocator)
	b := make([]f64, m, context.temp_allocator)
	for j in 0 ..< k {
		for i in 0 ..< n {a[j * m + i] = x[i * k + j]}
		for r in 0 ..< k {a[j * m + n + r] = l[j * k + r]}
	}
	copy(b, y)
	if prior.mean != nil {
		for r in 0 ..< k {
			s := 0.0
			for j in 0 ..< k {s += l[j * k + r] * prior.mean[j]}
			b[n + r] = s
		}
	}
	qraux := make([]f64, k, context.temp_allocator)
	qrank, qok := la.qr_factor(a, m, k, qraux, .Fail, 1e-14)
	if !qok || qrank < k {return}
	la.qr_qty(a, m, qraux, k, b)
	rss := 0.0
	for i in k ..< m {rss += b[i] * b[i]}
	alpha := prior.alpha + 0.5 * f64(n - k + rank)
	beta := prior.beta + 0.5 * rss
	if !(alpha > 0) || !(beta > 0) {return}
	la.qr_r_solve(a, m, k, b)
	for j in 0 ..< k {log_det += 2 * math.ln(abs(a[j * m + j]))}

	mean := make([]f64, k, allocator)
	precision := make([]f64, k * k, allocator)
	factor := make([]f64, k * k, allocator)
	scale := make([]f64, k * k, allocator)
	tscale := make([]f64, k * k, allocator)
	copy(mean, b[:k])
	// Λn = RᵀR, R[l][j] = a[j m + l] for l <= j
	for i in 0 ..< k {
		for j in 0 ..< k {
			s := 0.0
			for r in 0 ..= min(i, j) {s += a[i * m + r] * a[j * m + r]}
			precision[i * k + j] = s
		}
	}
	// L = Rᵀ with a positive diagonal
	for r in 0 ..< k {
		sg := 1.0 if a[r * m + r] > 0 else -1.0
		for j in r ..< k {factor[j * k + r] = sg * a[j * m + r]}
	}
	la.qr_r_inverse_cross(a, m, k, scale)
	for v, i in scale {tscale[i] = beta / alpha * v}
	return Linear_Posterior {
			k = k,
			mean = mean,
			precision = precision,
			factor = factor,
			scale = scale,
			alpha = alpha,
			beta = beta,
			coefficients = st.Mv_T{2 * alpha, mean, tscale},
			variance = st.Inverse_Gamma{alpha, beta},
		},
		log_det,
		true
}

// The marginal posterior of coefficient j: Scaled_T{2αn, mn_j,
// sqrt(βn/αn (Λn⁻¹)_jj)}. Its equal-tailed interval under the reference
// prior is the classical t confidence interval.
linear_coefficient :: proc(post: Linear_Posterior, j: int) -> st.Scaled_T {
	k := post.k
	return st.Scaled_T {
		2 * post.alpha,
		post.mean[j],
		math.sqrt(post.beta / post.alpha * post.scale[j * k + j]),
	}
}

// The posterior predictive distribution of a new observation with
// predictors x_new (k values, the same columns as x): Scaled_T{2αn,
// x_newᵀ mn, sqrt(βn/αn (1 + x_newᵀ Λn⁻¹ x_new))}. Under the reference prior
// its equal-tailed interval is the classical prediction interval. Without
// the 1 (the mean response x_newᵀ β), use linear_mean_response.
linear_predictive :: proc(post: Linear_Posterior, x_new: []f64) -> st.Scaled_T {
	loc, q := _linear_quad(post, x_new)
	return st.Scaled_T{2 * post.alpha, loc, math.sqrt(post.beta / post.alpha * (1 + q))}
}

// The posterior of the mean response x_newᵀ β: Scaled_T{2αn, x_newᵀ mn,
// sqrt(βn/αn x_newᵀ Λn⁻¹ x_new)}
linear_mean_response :: proc(post: Linear_Posterior, x_new: []f64) -> st.Scaled_T {
	loc, q := _linear_quad(post, x_new)
	return st.Scaled_T{2 * post.alpha, loc, math.sqrt(post.beta / post.alpha * q)}
}

@(private = "file")
_linear_quad :: proc(post: Linear_Posterior, x_new: []f64) -> (loc, q: f64) {
	// q = x_newᵀ Λn⁻¹ x_new = |L⁻¹ x_new|², accurate for ill-conditioned x
	k := post.k
	assert(len(x_new) == k, "linear_predictive: x_new needs one value per coefficient")
	for i in 0 ..< k {
		loc += x_new[i] * post.mean[i]
	}
	z := make([]f64, k, context.temp_allocator)
	defer delete(z, context.temp_allocator)
	copy(z, x_new)
	la.lower_solve(post.factor, k, z)
	for v in z {q += v * v}
	return loc, q
}

// The log marginal likelihood log p(y) = -n/2 log 2π + 1/2 log |Λ0| - 1/2
// log |Λn| + α0 log β0 - αn log βn + log Γ(αn) - log Γ(α0). NaN unless the
// prior is proper: precision positive definite, alpha > 0 and beta > 0 (the
// evidence of an improper prior is not defined). Bayes factors between
// models with different predictors need priors that are comparable across
// them; the g-priors of regression_bf and regression_bma handle that.
linear_log_evidence :: proc(x: []f64, y: []f64, k: int, prior: Linear_Prior) -> f64 {
	if !(prior.alpha > 0) || !(prior.beta > 0) || prior.precision == nil {return math.nan_f64()}
	w.TEMP_GUARD()
	l := make([]f64, k * k, context.temp_allocator)
	rank, ld0, pok := _precision_factor(prior.precision, k, l)
	if !pok || rank < k {return math.nan_f64()}
	post, ldn, ok := _linear_fit(x, y, k, prior, context.temp_allocator)
	if !ok {return math.nan_f64()}
	n := f64(len(y))
	return(
		-0.5 * n * math.ln(2 * math.PI) +
		0.5 * ld0 -
		0.5 * ldn +
		prior.alpha * math.ln(prior.beta) -
		post.alpha * math.ln(post.beta) +
		st.log_gamma(post.alpha) -
		st.log_gamma(prior.alpha) \
	)
}
