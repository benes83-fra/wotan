package stats

import "../util"
import "core:math"
import "core:slice"

// Probabilities of rectangles under the multivariate normal and
// multivariate t distributions: P(lower <= X <= upper), the integrals behind
// R's mvtnorm::pmvnorm and pmvt and scipy's multivariate_normal.cdf.
//
// Two methods:
//
// - Quadrature, deterministic and accurate to about 1e-13 relative, also far
//   in the tails (1e-11 for a nearly singular matrix). Used when the correlation matrix has a one-factor form,
//   R_ij = λ_i λ_j with |λ_i| < 1 (every 2 x 2 correlation matrix, equal
//   correlations ρ >= 0, Dunnett's many-to-one comparisons): X_i =
//   λ_i Z + sqrt(1 - λ_i²) Y_i with independent Z, Y_i, so the probability
//   is a single integral over Z of a product of normal probabilities. Three
//   variables of any correlation are one more integral over X_1 of the
//   two-variable case. The t distribution adds an integral over its
//   chi-distributed scale.
// - Genz's lattice rule (Genz 1992, Genz and Bretz 2002, as in mvtnorm's
//   GenzBretz): the variables are ordered by the Gibson-Glasbey-Elston rule,
//   the integral is transformed into one over the unit cube and averaged
//   over a randomly shifted rank-1 lattice (the embedded lattice of Cools,
//   Kuo and Nuyens; Richtmyer's beyond 1024 dimensions) with antithetic
//   points, in batches of doubling size. Its error is a statistical
//   estimate: 3.5 standard errors of the mean over 12 independent random
//   shifts per batch, the batches combined with weights fixed in advance.
//   The shifts come from a fixed seed, so the result is the same in every
//   run.

Mvn_Method :: enum {
	Auto, // quadrature for one-factor correlations and d <= 3 (normal), the lattice rule otherwise
	Quadrature,
	Lattice,
}

// The zero value is the default.
Mvn_Options :: struct {
	method:          Mvn_Method,
	abs_tol:         f64, // lattice rule: target absolute error (0 = 1e-5)
	rel_tol:         f64, // lattice rule: target error relative to the probability (0 = none)
	max_evaluations: int, // lattice rule: most integrand evaluations (0 = 1_000_000)
	seed:            u64, // lattice rule: seed of the random shifts
}

Mvn_Result :: struct {
	probability: f64,
	// estimated absolute error: 3.5 standard errors for the lattice rule;
	// for quadrature 1e-13 of the probability
	error:       f64,
	evaluations: int, // integrand evaluations of the lattice rule (0 for quadrature)
	method:      Mvn_Method, // the method used, .Quadrature or .Lattice
}

// P(lower <= X <= upper) for X ~ N(mean, cov). lower = nil means -Inf in
// every coordinate, mean = nil means 0; cov is the d x d covariance matrix,
// row-major, symmetric and positive definite. Infinite bounds are allowed;
// coordinates with both bounds infinite are integrated out exactly.
// ok = false for NaN or lower > upper, mismatched lengths, or a covariance
// matrix that is not symmetric or not positive definite.
mvn_probability :: proc(
	lower, upper: []f64,
	mean: []f64,
	cov: []f64,
	options := Mvn_Options{},
) -> (
	Mvn_Result,
	bool,
) {
	return _mv_probability(lower, upper, mean, cov, math.inf_f64(1), options)
}

// P(X <= x) for X ~ N(mean, cov).
mvn_cdf :: proc(
	x: []f64,
	mean: []f64,
	cov: []f64,
	options := Mvn_Options{},
) -> (
	Mvn_Result,
	bool,
) {
	return _mv_probability(nil, x, mean, cov, math.inf_f64(1), options)
}

// P(lower <= T <= upper) for the multivariate t distribution with location
// loc, scale matrix scale and df degrees of freedom: T = loc + Z / sqrt(W / df)
// with Z ~ N(0, scale) and W ~ chi²(df) independent (mvtnorm's pmvt with
// delta = loc and type "shifted", scipy's multivariate_t). df = Inf is the
// normal distribution.
mvt_probability :: proc(
	lower, upper: []f64,
	loc: []f64,
	scale: []f64,
	df: f64,
	options := Mvn_Options{},
) -> (
	Mvn_Result,
	bool,
) {
	return _mv_probability(lower, upper, loc, scale, df, options)
}

// P(T <= x) for the multivariate t distribution.
mvt_cdf :: proc(
	x: []f64,
	loc: []f64,
	scale: []f64,
	df: f64,
	options := Mvn_Options{},
) -> (
	Mvn_Result,
	bool,
) {
	return _mv_probability(nil, x, loc, scale, df, options)
}

@(private = "file")
_mv_probability :: proc(
	lower, upper, mean, cov: []f64,
	df: f64,
	options: Mvn_Options,
) -> (
	res: Mvn_Result,
	ok: bool,
) {
	d := len(upper)
	if d == 0 ||
	   len(cov) != d * d ||
	   (lower != nil && len(lower) != d) ||
	   (mean != nil && len(mean) != d) {
		return {}, false
	}
	if math.is_nan(df) || df <= 0 {return {}, false}
	empty := false
	keep := make([dynamic]int, 0, d)
	defer delete(keep)
	for i in 0 ..< d {
		lo := lower[i] if lower != nil else math.inf_f64(-1)
		hi := upper[i]
		mu := mean[i] if mean != nil else 0
		s := cov[i * d + i]
		if math.is_nan(lo) ||
		   math.is_nan(hi) ||
		   lo > hi ||
		   !_finite(mu) ||
		   !_finite(s) ||
		   s <= 0 {return {}, false}
		for j in 0 ..< i {
			a, b := cov[i * d + j], cov[j * d + i]
			if !_finite(a) || abs(a - b) > 1e-12 * math.sqrt(s * cov[j * d + j]) {return {}, false}
		}
		if lo == hi {empty = true}
		if !(math.is_inf(lo) && math.is_inf(hi)) {append(&keep, i)}
	}
	k := len(keep)
	a := make([]f64, k)
	b := make([]f64, k)
	r := make([]f64, k * k)
	defer {delete(a); delete(b); delete(r)}
	for i, ii in keep {
		s := math.sqrt(cov[i * d + i])
		mu := mean[i] if mean != nil else 0
		a[ii] = ((lower[i] if lower != nil else math.inf_f64(-1)) - mu) / s
		b[ii] = (upper[i] - mu) / s
		for j, jj in keep {
			r[ii * k + jj] =
				1 if i == j else 0.5 * (cov[i * d + j] + cov[j * d + i]) / (s * math.sqrt(cov[j * d + j]))
		}
	}
	// a correlation of ±1 makes two variables one: intersect their bounds
	alive := make([]bool, k)
	defer delete(alive)
	for i in 0 ..< k {alive[i] = true}
	for i in 0 ..< k {
		if !alive[i] {continue}
		for j in i + 1 ..< k {
			// |r| > 1 is not a correlation: left to the check for an indefinite matrix
			if !alive[j] || abs(abs(r[i * k + j]) - 1) > 1e-15 {continue}
			alive[j] = false
			if r[i * k + j] > 0 {
				a[i], b[i] = max(a[i], a[j]), min(b[i], b[j])
			} else {
				a[i], b[i] = max(a[i], -b[j]), min(b[i], -a[j])
			}
			if !(a[i] < b[i]) {empty = true}
		}
	}
	{
		n := 0
		for i in 0 ..< k {
			if !alive[i] {continue}
			a[n], b[n] = a[i], b[i]
			m := 0
			for j in 0 ..< k {
				if !alive[j] {continue}
				r[n * k + m] = r[i * k + j]
				m += 1
			}
			n += 1
		}
		for i in 0 ..< n {for j in 0 ..< n {r[i * n + j] = r[i * k + j]}}
		k = n
	}
	// positive semidefinite: a Cholesky factor whose zero pivots have zero
	// columns below them
	{
		l := make([]f64, k * k)
		defer delete(l)
		for j in 0 ..< k {
			s := r[j * k + j]
			for m in 0 ..< j {s -= l[j * k + m] * l[j * k + m]}
			if s < -1e-10 {return {}, false}
			for i in j + 1 ..< k {
				v := r[i * k + j]
				for m in 0 ..< j {v -= l[i * k + m] * l[j * k + m]}
				if s <= 1e-12 {
					if abs(v) > 1e-5 {return {}, false}
				} else {
					l[i * k + j] = v / math.sqrt(s)
				}
			}
			if s > 1e-12 {l[j * k + j] = math.sqrt(s)}
		}
	}
	nu := df if df <= 1e15 else math.inf_f64(1)
	// a variable whose own interval has probability 0 (below the smallest f64)
	// leaves nothing to integrate
	for i in 0 ..< k {
		tail := min(b[i], -a[i]) // the interval lies beyond it if it is negative
		if tail < 0 && (normal_cdf(STANDARD_NORMAL, tail) if math.is_inf(nu) else student_t_cdf(Student_T{nu}, tail)) == 0 {empty = true}
	}
	if empty {
		return {0, 0, 0, .Lattice if options.method == .Lattice else .Quadrature}, true
	}
	if k == 0 {
		return {1, 0, 0, .Lattice if options.method == .Lattice else .Quadrature}, true
	}

	q: _Mvq
	defer _mvq_destroy(&q)
	quad := _mvq_init(&q, r, k, nu)
	method := options.method
	if method == .Auto {method = .Quadrature if quad else .Lattice}
	switch method {
	case .Auto:
	case .Quadrature:
		if !quad {return {}, false}
		p := math.exp(_mvq_log_t(&q, a, b))
		return {p, 1e-13 * p, 0, .Quadrature}, true
	case .Lattice:
		p, err, n := _mv_lattice(a, b, r, k, nu, options)
		return {p, err, n, .Lattice}, true
	}
	return {}, false
}

@(private = "file")
_finite :: #force_inline proc(x: f64) -> bool {return !math.is_nan(x) && !math.is_inf(x)}

// ---------------------------------------------------------------------------
// Quadrature

@(private = "file")
_Mvq_Kind :: enum {
	One, // one variable
	Factor, // R_ij = λ_i λ_j
	Nested, // three variables: X_1, then the other two given X_1 (a factor pair)
}

@(private = "file")
_Mvq :: struct {
	kind:   _Mvq_Kind,
	k:      int,
	nu:     f64, // Inf: normal
	lam, c: []f64, // factor loadings λ_i and sqrt(1 - λ_i²); c_i = 0: X_i = ±Z
	// nested: X_j = r_j X_1 + s_j Y_j (j = 1, 2), Y a factor pair
	r1, s1: [2]f64,
	rho:    f64, // correlation of Y_1 and Y_2
	inner:  ^_Mvq,
	sa, sb: []f64, // scratch bounds for the t integral
	sw:     []f64, // and widths
	lc:     f64, // ln of the constant of the chi density
	h_t:    f64,
}

@(private = "file")
_mvq_destroy :: proc(q: ^_Mvq) {
	delete(q.lam)
	delete(q.c)
	delete(q.sa)
	delete(q.sb)
	delete(q.sw)
	if q.inner != nil {
		_mvq_destroy(q.inner)
		free(q.inner)
	}
}

// the one-factor form of a correlation matrix, if it has one
@(private = "file")
_one_factor :: proc(r: []f64, k: int, lam: []f64) -> bool {
	if k == 2 {
		l := math.sqrt(abs(r[1]))
		lam[0], lam[1] = l, l if r[1] >= 0 else -l
	} else {
		for i in 0 ..< k {
			// λ_i² = R_ij R_im / R_jm from the largest other correlation
			best, bj, bm := 0.0, -1, -1
			for j in 0 ..< k {
				if j == i {continue}
				for m in j + 1 ..< k {
					if m == i {continue}
					if v := abs(r[j * k + m]); v > best {best, bj, bm = v, j, m}
				}
			}
			if best == 0 {
				for j in 0 ..< k {if j != i && r[i * k + j] != 0 {return false}}
				lam[i] = 0
				continue
			}
			l2 := r[i * k + bj] * r[i * k + bm] / r[bj * k + bm]
			if l2 < 0 {
				if l2 < -1e-14 {return false}
				l2 = 0
			}
			lam[i] = math.sqrt(l2)
		}
		p := -1
		for l, i in lam {if l > 0 {p = i; break}}
		if p >= 0 {
			for j in 0 ..< k {if j != p && r[p * k + j] < 0 {lam[j] = -lam[j]}}
		}
	}
	for i in 0 ..< k {
		// a loading of ±1 (a singular matrix): X_i = ±Z
		if abs(lam[i]) > 1 - 1e-14 && abs(lam[i]) < 1 + 1e-14 {lam[i] = math.sign(lam[i])}
		if !(abs(lam[i]) <= 1) {return false}
		for j in 0 ..< i {
			if abs(r[i * k + j] - lam[i] * lam[j]) > 1e-14 {return false}
		}
	}
	return true
}

@(private = "file")
_mvq_init :: proc(q: ^_Mvq, r: []f64, k: int, nu: f64) -> bool {
	q.k = k
	q.nu = nu
	if !math.is_inf(nu) {
		q.sa = make([]f64, k)
		q.sb = make([]f64, k)
		q.sw = make([]f64, k)
		q.lc = math.LN2 + 0.5 * math.ln(0.5 * nu) - LOG_SQRT_2PI - _stirlerr(0.5 * nu)
		q.h_t = min(0.5, 1 / math.sqrt(2 * nu))
	}
	if k == 1 {
		q.kind = .One
		return true
	}
	q.lam = make([]f64, k)
	q.c = make([]f64, k)
	if _one_factor(r, k, q.lam) {
		q.kind = .Factor
		for l, i in q.lam {q.c[i] = math.sqrt((1 - l) * (1 + l))}
		if k == 2 && q.c[0] > 0 { 	// λ² = |r|, without the rounding of λ
			q.c[0] = math.sqrt(1 - abs(r[1]))
			q.c[1] = q.c[0]
		}
		return true
	}
	// three variables of the t distribution would need three nested
	// integrals: the lattice rule is much faster
	if k != 3 || !math.is_inf(nu) {return false}
	q.kind = .Nested
	for j in 0 ..< 2 {
		q.r1[j] = r[j + 1]
		q.s1[j] = math.sqrt((1 - q.r1[j]) * (1 + q.r1[j]))
	}
	rho := clamp((r[1 * 3 + 2] - q.r1[0] * q.r1[1]) / (q.s1[0] * q.s1[1]), -1, 1)
	q.rho = rho
	q.inner = new(_Mvq)
	inner := [4]f64{1, rho, rho, 1}
	return _mvq_init(q.inner, inner[:], 2, math.inf_f64(1))
}

// ln P(a <= X <= b) for X ~ N(0, R)
@(private = "file")
_mvq_log :: proc(q: ^_Mvq, a, b, h: []f64) -> f64 {
	switch q.kind {
	case .One:
		return _log_interval(a[0], b[0], h[0])
	case .Factor:
		data := _Factor_Data{q, a, b, h}
		all_zero := true
		step := 1.0
		zlo, zhi := math.inf_f64(-1), math.inf_f64(1)
		for l, i in q.lam {
			if l == 0 {continue}
			all_zero = false
			if q.c[i] == 0 {
				// X_i = ±Z bounds Z
				lo, hi := a[i], b[i]
				if l < 0 {lo, hi = -b[i], -a[i]}
				zlo, zhi = max(zlo, lo), min(zhi, hi)
			} else {
				step = min(step, q.c[i] / abs(l))
			}
		}
		if all_zero {
			s := 0.0
			for i in 0 ..< q.k {s += _log_interval(a[i], b[i], h[i])}
			return s
		}
		if !(zlo < zhi) {return math.inf_f64(-1)}
		return log_integrate(_factor_log_integrand, &data, zlo, zhi, clamp(0, zlo, zhi), 0.5 * step)
	case .Nested:
		data := _Nested_Data{q, a, b, h}
		breaks: [INTEGRATION_BREAKS + 20]f64
		guess, step := clamp(0, a[0], b[0]), 0.5 * min(1, q.s1[0], q.s1[1])
		nb, gm := log_integrate_breaks(_nested_log_integrand, &data, a[0], b[0], guess, step, breaks[:])
		if math.is_inf(gm) || nb < 2 {return gm if math.is_inf(gm) else math.NEG_INF_F64}
		// For |rho| near 1 the inner probability has a kink at every x where
		// the limits of Y_1 and ±Y_2 meet, rounded over the width
		// c = sqrt(1 - rho²): the rule would miss it beside a panel's end
		if abs(q.rho) > 0.9 {
			c := math.sqrt((1 - q.rho) * (1 + q.rho))
			sg := math.sign(q.rho)
			slope := q.r1[0] / q.s1[0] - sg * q.r1[1] / q.s1[1]
			first, last := breaks[0], breaks[nb - 1]
			for u in ([2]f64{a[1], b[1]}) {
				for v in ([2]f64{a[2], b[2]}) {
					x := (u / q.s1[0] - sg * v / q.s1[1]) / slope
					w := c / abs(slope)
					if !_finite(x) || !_finite(w) {continue}
					for y in ([5]f64{x - 9 * w, x - 3 * w, x, x + 3 * w, x + 9 * w}) {
						if y > first && y < last {breaks[nb] = y; nb += 1}
					}
				}
			}
			slice.sort(breaks[:nb])
		}
		e := _Exp_Data{_nested_log_integrand, &data, gm}
		return gm + math.ln(integrate_panels(_exp_shifted, &e, breaks[:nb]))
	}
	return math.nan_f64()
}

// ln P(a <= T <= b): the normal probability, or its mixture over the scale
// s = sqrt(W / ν), P(s a <= Z <= s b), integrated over u = ln s
@(private = "file")
_mvq_log_t :: proc(q: ^_Mvq, a, b: []f64) -> f64 {
	// the widths b - a, which the changes of variable below only scale: the
	// differences of their rounded ends would make the integrand noisy for a
	// narrow interval
	h := make([]f64, q.k)
	defer delete(h)
	for i in 0 ..< q.k {h[i] = b[i] - a[i]}
	if math.is_inf(q.nu) {return _mvq_log(q, a, b, h)}
	if q.k == 1 {return _log_t_interval(a[0], b[0], q.nu)}
	data := _T_Data{q, a, b, h}
	return log_integrate(_t_log_integrand, &data, math.inf_f64(-1), math.inf_f64(1), 0, q.h_t)
}

// ln (Φ(b) - Φ(a)) for an interval of width h = b - a > 0
@(private = "file")
_log_interval :: proc(a, b, h: f64) -> f64 {
	if !(h > 0) {return math.inf_f64(-1)}
	return _log_phi_interval(a, b, h)
}

// ln (F(b) - F(a)) for the t distribution, from the smaller tail
@(private = "file")
_log_t_interval :: proc(a, b, nu: f64) -> f64 {
	if !(a < b) {return math.inf_f64(-1)}
	t := Student_T{nu}
	// a short interval: the density at its middle and the second-order term,
	// since the difference would cancel
	m, h := 0.5 * (a + b), b - a
	if g := nu + m * m; h * max(1, 1 / math.sqrt(nu), (nu + 1) * abs(m) / g) < 5e-4 {
		return student_t_logpdf(t, m) + math.ln(h) + math.log1p(h * h / 24 * (nu + 1) * ((nu + 2) * m * m - nu) / (g * g))
	}
	if a > 0 {return math.ln(student_t_sf(t, a) - student_t_sf(t, b))}
	if b < 0 {return math.ln(student_t_cdf(t, b) - student_t_cdf(t, a))}
	return math.ln(1 - student_t_cdf(t, a) - student_t_sf(t, b))
}

@(private = "file")
_Factor_Data :: struct {
	q:    ^_Mvq,
	a, b: []f64,
	h:    []f64, // b - a
}

// ln φ(z) + Σ ln P(a_i <= λ_i z + c_i Y <= b_i)
@(private = "file")
_factor_log_integrand :: proc(data: rawptr, z: f64) -> f64 {
	f := (^_Factor_Data)(data)
	s := -0.5 * z * z - LOG_SQRT_2PI
	for l, i in f.q.lam {
		c := f.q.c[i]
		if c == 0 {continue} 	// z is within the limits of X_i
		s += _log_interval((f.a[i] - l * z) / c, (f.b[i] - l * z) / c, f.h[i] / c)
		if math.is_inf(s) {break}
	}
	return s
}

@(private = "file")
_Nested_Data :: struct {
	q:    ^_Mvq,
	a, b: []f64,
	h:    []f64, // b - a
}

// ln φ(x) + ln P(a_j <= r_j x + s_j Y_j <= b_j, j = 1, 2)
@(private = "file")
_nested_log_integrand :: proc(data: rawptr, x: f64) -> f64 {
	n := (^_Nested_Data)(data)
	q := n.q
	ia, ib, ih: [2]f64
	for j in 0 ..< 2 {
		ia[j] = (n.a[j + 1] - q.r1[j] * x) / q.s1[j]
		ib[j] = (n.b[j + 1] - q.r1[j] * x) / q.s1[j]
		ih[j] = n.h[j + 1] / q.s1[j]
	}
	return -0.5 * x * x - LOG_SQRT_2PI + _mvq_log(q.inner, ia[:], ib[:], ih[:])
}

@(private = "file")
_T_Data :: struct {
	q:    ^_Mvq,
	a, b: []f64,
	h:    []f64, // b - a
}

// density of u = ln s (s = sqrt(W / ν)) times P(s a <= Z <= s b), as logarithms
@(private = "file")
_t_log_integrand :: proc(data: rawptr, u: f64) -> f64 {
	t := (^_T_Data)(data)
	q := t.q
	s := math.exp(u)
	for i in 0 ..< q.k {
		q.sa[i] = t.a[i] * s if _finite(t.a[i]) else t.a[i]
		q.sb[i] = t.b[i] * s if _finite(t.b[i]) else t.b[i]
		q.sw[i] = t.h[i] * s if _finite(t.h[i]) else t.h[i]
	}
	x := expm1(2 * u)
	v := log1pmx(x) if abs(x) <= 0.5 else 2 * u - x
	if math.is_inf(v) {return math.inf_f64(-1)}
	return q.lc + 0.5 * q.nu * v + _mvq_log(q, q.sa, q.sb, q.sw)
}

// the log of an integrand for log_integrate, with a pointer to its data
Log_Integrand :: #type proc(data: rawptr, x: f64) -> f64

@(private = "file")
_Exp_Data :: struct {
	g:    Log_Integrand,
	data: rawptr,
	gm:   f64,
}

@(private = "file")
_exp_shifted :: proc(data: rawptr, x: f64) -> f64 {
	e := (^_Exp_Data)(data)
	return math.exp(e.g(e.data, x) - e.gm)
}

// ln ∫ e^g(x) dx over [lo, hi] (either may be infinite) for a unimodal
// g that changes on the scale h or faster, to about 1e-13 relative error:
// the mode is bracketed by doubling steps from the guess and located by
// golden sections; the panels then grow geometrically away from it, from
// the distance at which g has dropped by 1, until g has dropped by 45, so
// that a narrow peak is never missed. Adaptive Gauss-Kronrod on the panels.
// Working on the log scale keeps integrands far below or above the double
// range (likelihoods of large samples) exact. A second mode is only
// integrated if it lies within the 45-unit fall from the first.
log_integrate :: proc(g: Log_Integrand, data: rawptr, lo, hi, guess, h: f64) -> f64 {
	breaks: [INTEGRATION_BREAKS]f64
	nb, gm := log_integrate_breaks(g, data, lo, hi, guess, h, breaks[:])
	if math.is_inf(gm) || nb < 2 {return gm if math.is_inf(gm) else math.NEG_INF_F64}
	e := _Exp_Data{g, data, gm}
	return gm + math.ln(integrate_panels(_exp_shifted, &e, breaks[:nb]))
}

// the most breaks log_integrate_breaks returns
INTEGRATION_BREAKS :: 128

// The panels of log_integrate: fills breaks (at least INTEGRATION_BREAKS
// long) with the n panel boundaries around the mode of g, and returns the
// peak value of g. Other integrands concentrated where e^g is, such as e^g
// times a bounded function, can then be integrated over the same panels
// with integrate_panels, shifted by the peak:
// ∫ f(x) e^(g(x) - peak) dx.
log_integrate_breaks :: proc(
	g: Log_Integrand,
	data: rawptr,
	lo, hi, guess, h: f64,
	breaks: []f64,
) -> (
	n: int,
	peak: f64,
) {
	assert(len(breaks) >= INTEGRATION_BREAKS, "log_integrate_breaks: breaks too short")
	x := clamp(guess, lo, hi)
	gx := g(data, x)
	blo, bhi := max(x - h, lo), min(x + h, hi)
	for dir in ([2]f64{1, -1}) {
		prev, cur, gcur := x, x, gx
		end := x
		step := h
		climbed := false
		for _ in 0 ..< 300 {
			nxt := clamp(cur + dir * step, lo, hi)
			if nxt == cur {end = cur; break}
			gn := g(data, nxt)
			end = nxt
			if !(gn > gcur) {break}
			prev, cur, gcur = cur, nxt, gn
			climbed = true
			step *= 2
		}
		if climbed {
			blo, bhi = min(prev, end), max(prev, end)
			break
		}
	}
	// golden sections
	GR :: 0.6180339887498949
	p1 := bhi - GR * (bhi - blo)
	p2 := blo + GR * (bhi - blo)
	g1, g2 := g(data, p1), g(data, p2)
	for _ in 0 ..< 32 {
		if g1 >= g2 {
			bhi, p2, g2 = p2, p1, g1
			p1 = bhi - GR * (bhi - blo)
			g1 = g(data, p1)
		} else {
			blo, p1, g1 = p1, p2, g2
			p2 = blo + GR * (bhi - blo)
			g2 = g(data, p2)
		}
	}
	m, gm := p1, g1
	if g2 > g1 {m, gm = p2, g2}
	if gx > gm {m, gm = x, gx}
	if math.is_inf(gm) {return 0, gm}

	nb := 0
	left: [60]f64
	nl := 0
	// the distances on the two sides at which g has dropped by 1
	drop := [2]f64{}
	for dir, side in ([2]f64{-1, 1}) {
		limit := lo if dir < 0 else hi
		t := max(bhi - blo, 1e-12 * max(1, abs(m)), 1e-3 * h)
		for _ in 0 ..< 200 {
			y := m + dir * t
			if (dir > 0 && y >= limit) || (dir < 0 && y <= limit) {break}
			if g(data, y) < gm - 1 {break}
			t *= 2
		}
		drop[side] = t
	}
	for dir, side in ([2]f64{-1, 1}) {
		limit := lo if dir < 0 else hi
		if m == limit {continue}
		t := drop[side]
		// boundaries m + t, m + 2t, m + 4t, ... until g has dropped by 45
		pts: [60]f64
		np := 0
		prev, gprev := m, gm
		// beside a much steeper side, its rounding reaches past the mode
		if o := drop[1 - side]; o < 0.05 * t {
			for e in ([2]f64{o, 4 * o}) {
				if y := m + dir * e; dir * (limit - y) > 0 {pts[np] = y; np += 1}
			}
		}
		for np < 50 {
			y := m + dir * t
			last := (dir > 0 && y >= limit) || (dir < 0 && y <= limit)
			if last {y = limit}
			gy := g(data, y)
			if gprev - gy > 0.5 {
				// the fall may be a narrow edge, which the rule does not see if
				// it is beside an end of its panel
				for e in _narrow_edge(g, data, prev, y, gprev, max(gy, gm - 45)) {
					if dir * (e - prev) > 0 && dir * (y - e) > 0 {pts[np] = e; np += 1; prev = e}
				}
			}
			pts[np] = y
			np += 1
			if last || gy < gm - 45 {break}
			prev, gprev = y, gy
			t *= 2
		}
		if dir < 0 {
			nl = np
			for i in 0 ..< np {left[i] = pts[np - 1 - i]}
		} else {
			for i in 0 ..< nl {breaks[nb] = left[i]; nb += 1}
			breaks[nb] = m
			nb += 1
			for i in 0 ..< np {breaks[nb] = pts[i]; nb += 1}
		}
	}
	if nb == 0 { 	// mode at hi: only the left side
		for i in 0 ..< nl {breaks[nb] = left[i]; nb += 1}
		breaks[nb] = m
		nb += 1
	}
	return nb, gm
}

// Boundaries for a narrow edge of g between x0 and x1, where g falls from g0
// to g1 or lower: the interval with most of the fall, found by bisection, and
// two points before it where the fall begins. They coincide with x0 for a
// gradual fall.
@(private = "file")
_narrow_edge :: proc(g: Log_Integrand, data: rawptr, x0, x1, g0, g1: f64) -> [4]f64 {
	a, b, ga, gb := x0, x1, g0, g1
	for _ in 0 ..< 60 {
		mid := 0.5 * (a + b)
		gm := g(data, mid)
		if mid == a || mid == b || math.is_nan(gm) {break}
		gm = max(gm, g1)
		if ga - gm > 0.8 * (ga - gb) {
			b, gb = mid, gm
		} else if gm - gb > 0.8 * (ga - gb) {
			a, ga = mid, gm
		} else {
			// gradual, or an edge with mid in it: then the fall is between the
			// quarter points
			p, q := 0.5 * (a + mid), 0.5 * (mid + b)
			gp, gq := max(g(data, p), g1), max(g(data, q), g1)
			if !(gp - gm > 0.8 * (ga - gm) && gm - gq > 0.8 * (gm - gb)) {break}
			a, b, ga, gb = p, q, gp, gq
		}
	}
	w := b - a
	if abs(w) > 0.1 * abs(x1 - x0) {return x0}
	return {a - 3 * w, a - w, a, b}
}

// ∫ f over [breaks[0], breaks[n-1]] by adaptive Gauss-Kronrod (21 points)
// on the panels between the breaks, bisecting the panel with the largest
// error estimate until the summed estimates fall below tol times |total|,
// or abs_tol, or 500 panels are reached, or ten bisections did not lower an
// estimate: what is left is the rounding noise of f. f must be finite on the
// open panels.
integrate_panels :: proc(
	f: Log_Integrand,
	data: rawptr,
	breaks: []f64,
	tol := 1e-13,
	abs_tol := 0.0,
) -> f64 {
	Piece :: struct {
		a, b, k, err: f64,
	}
	MAX :: 500
	pieces: [MAX]Piece
	n, stalled := 0, 0
	for i in 0 ..< len(breaks) - 1 {
		if !(breaks[i + 1] > breaks[i]) {continue}
		k, e := _gk21(f, data, breaks[i], breaks[i + 1])
		pieces[n] = {breaks[i], breaks[i + 1], k, e}
		n += 1
	}
	for {
		total, err: _Sum
		worst := 0
		for i in 0 ..< n {
			_sum_add(&total, pieces[i].k)
			_sum_add(&err, pieces[i].err)
			if pieces[i].err > pieces[worst].err {worst = i}
		}
		if n == 0 || _sum(err) <= max(tol * abs(_sum(total)), abs_tol) || n == MAX || stalled == 10 {
			return _sum(total)
		}
		p := pieces[worst]
		mid := 0.5 * (p.a + p.b)
		k1, e1 := _gk21(f, data, p.a, mid)
		k2, e2 := _gk21(f, data, mid, p.b)
		if e1 + e2 >= 0.99 * p.err && abs(k1 + k2 - p.k) <= 1e-5 * abs(p.k) {stalled += 1}
		pieces[worst] = {p.a, mid, k1, e1}
		pieces[n] = {mid, p.b, k2, e2}
		n += 1
	}
}

// ---------------------------------------------------------------------------
// Genz's lattice rule

@(private = "file")
_splitmix :: proc(s: ^u64) -> f64 {
	s^ += 0x9e3779b97f4a7c15
	z := s^
	z = (z ~ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ~ (z >> 27)) * 0x94d049bb133111eb
	z = z ~ (z >> 31)
	return f64(z >> 11) * (1.0 / 9007199254740992.0)
}

// Φ(b) - Φ(a) from the smaller tail
@(private = "file")
_phi_interval :: proc(a, b: f64) -> f64 {
	if !(a < b) {return 0}
	if m := 0.5 * (a + b); (b - a) * max(1, abs(m)) < 1e-3 {return math.exp(_log_phi_short(m, b - a))}
	if a > 0 {return normal_sf(STANDARD_NORMAL, a) - normal_sf(STANDARD_NORMAL, b)}
	return normal_cdf(STANDARD_NORMAL, b) - normal_cdf(STANDARD_NORMAL, a)
}

@(private = "file")
_Lattice :: struct {
	k, ncol: int, // variables, and columns of the Cholesky factor (the rank)
	nu:      f64,
	a, b:    []f64,
	l:       []f64, // Cholesky factor, k x k, row = variable
	y:       []f64,
	// the variables of column p: rows[start[p]:start[p + 1]], the first one
	// with the pivot, the others linear in the columns up to p
	rows:    []int,
	start:   []int,
	lga:     f64, // ln Γ(ν/2)
}

@(private = "file")
_chi_scale :: proc(t: ^_Lattice, w: f64) -> f64 {
	nu := t.nu
	a := 0.5 * nu
	upper := w > 0.5
	p := 1 - w if upper else w
	c := 2 / (9 * nu)
	x := nu * math.pow(1 - c + _std_normal_ppf(w) * math.sqrt(c), 3)
	if !(x > 0) {
		// P(a, y) ≈ y^a / Γ(a + 1) for small y
		x = 2 * math.exp((math.ln(p) + t.lga + math.ln(a)) / a)
	}
	for _ in 0 ..< 40 {
		tail := gamma_q(a, 0.5 * x) if upper else gamma_p(a, 0.5 * x)
		// Newton on ln tail - ln p, nearly linear far in the tails
		ldens := (a - 1) * math.ln(0.5 * x) - 0.5 * x - t.lga - math.LN2 // ln d/dx P(a, x/2)
		step := (math.ln(tail) - math.ln(p)) / math.exp(ldens - math.ln(tail))
		if upper {step = -step}
		xn := x - step
		if !(xn > 0) {xn = 0.5 * x}
		if math.is_inf(xn) {break}
		done := abs(xn - x) <= 1e-13 * x
		x = xn
		if done {break}
	}
	return math.sqrt(x / nu)
}

// the integrand at w in the unit cube: Π_p P(column p in its bounds | the
// earlier ones), the earlier ones drawn by inversion from w
@(private = "file")
_lattice_f :: proc(t: ^_Lattice, w: []f64) -> f64 {
	k := t.k
	s := 1.0
	wi := 0
	if !math.is_inf(t.nu) {
		s = max(_chi_scale(t, clamp(w[0], 1e-300, 1 - 1e-16)), 1e-300)
		wi = 1
	}
	f := 1.0
	for p in 0 ..< t.ncol {
		lo, hi := math.inf_f64(-1), math.inf_f64(1)
		for idx in t.start[p] ..< t.start[p + 1] {
			j := t.rows[idx]
			c := 0.0
			for m in 0 ..< p {c += t.l[j * k + m] * t.y[m]}
			g := t.l[j * k + p]
			u1, u2 := (t.a[j] * s - c) / g, (t.b[j] * s - c) / g
			if g < 0 {u1, u2 = u2, u1}
			lo, hi = max(lo, u1), min(hi, u2)
		}
		e := _phi_interval(lo, hi)
		f *= e
		if f == 0 {return 0}
		if p == t.ncol - 1 {break}
		v := w[wi]
		wi += 1
		y: f64
		if lo > 0 {
			y = -_std_normal_ppf(normal_sf(STANDARD_NORMAL, lo) - v * e)
		} else {
			y = _std_normal_ppf(normal_cdf(STANDARD_NORMAL, lo) + v * e)
		}
		t.y[p] = clamp(y, max(lo, -40), min(hi, 40))
	}
	return f
}

@(private = "file")
_mv_lattice :: proc(
	a0, b0, r: []f64,
	k: int,
	nu: f64,
	options: Mvn_Options,
) -> (
	p, err: f64,
	evals: int,
) {
	t := _Lattice {
		k     = k,
		nu    = nu,
		a     = a0,
		b     = b0,
		l     = make([]f64, k * k),
		y     = make([]f64, k),
		rows  = make([]int, k),
		start = make([]int, k + 1),
		lga   = log_gamma(0.5 * nu) if !math.is_inf(nu) else 0,
	}
	col_of := make([]int, k)
	main_row := make([]int, k)
	left := make([dynamic]int, 0, k)
	defer {
		delete(t.l)
		delete(t.y)
		delete(t.rows)
		delete(t.start)
		delete(col_of)
		delete(main_row)
		delete(left)
	}
	for i in 0 ..< k {append(&left, i)}
	// Gibson-Glasbey-Elston ordering: next the variable least likely to lie
	// in its bounds given the expected values of the earlier ones. Variables
	// without variance left are linear in the earlier columns and join the
	// last column they depend on.
	ncol := 0
	for len(left) > 0 {
		col := ncol
		best, bestp := -1, math.inf_f64(1)
		for i := 0; i < len(left); {
			j := left[i]
			c, s2 := 0.0, r[j * k + j]
			for m in 0 ..< col {
				c += t.l[j * k + m] * t.y[m]
				s2 -= t.l[j * k + m] * t.l[j * k + m]
			}
			if s2 <= 1e-12 {
				q := col - 1
				for q > 0 && abs(t.l[j * k + q]) <= 1e-6 {q -= 1}
				col_of[j] = q
				unordered_remove(&left, i)
				continue
			}
			sd := math.sqrt(s2)
			pj := _phi_interval((t.a[j] - c) / sd, (t.b[j] - c) / sd)
			if best < 0 || pj < bestp {best, bestp = j, pj}
			i += 1
		}
		if best < 0 {break}
		for v, i in left {if v == best {unordered_remove(&left, i); break}}
		col_of[best] = col
		main_row[col] = best
		s2, c := r[best * k + best], 0.0
		for m in 0 ..< col {
			s2 -= t.l[best * k + m] * t.l[best * k + m]
			c += t.l[best * k + m] * t.y[m]
		}
		d := math.sqrt(s2)
		t.l[best * k + col] = d
		for j in left {
			v := r[j * k + best]
			for m in 0 ..< col {v -= t.l[j * k + m] * t.l[best * k + m]}
			t.l[j * k + col] = v / d
		}
		// expected value of the truncated standard normal
		lo, hi := (t.a[best] - c) / d, (t.b[best] - c) / d
		pi := _phi_interval(lo, hi)
		pdf :: proc(x: f64) -> f64 {return(
				0 if math.is_inf(x) else math.exp(-0.5 * x * x - LOG_SQRT_2PI) \
			)}
		y := (pdf(lo) - pdf(hi)) / pi if pi > 1e-300 else (lo if lo > 0 else (hi if hi < 0 else 0))
		t.y[col] = clamp(y, max(lo, -40), min(hi, 40))
		ncol += 1
	}
	t.ncol = ncol
	{
		n := 0
		for p in 0 ..< ncol {
			t.start[p] = n
			t.rows[n] = main_row[p]
			n += 1
			for j in 0 ..< k {
				if col_of[j] == p && j != main_row[p] {t.rows[n] = j; n += 1}
			}
		}
		t.start[ncol] = n
	}

	nw := ncol - 1 + (0 if math.is_inf(nu) else 1)
	if nw == 0 {
		return _lattice_f(&t, nil), 0, 1
	}
	abs_tol := options.abs_tol if options.abs_tol > 0 else 1e-5
	max_eval := options.max_evaluations if options.max_evaluations > 0 else 1_000_000
	// generators: Cools-Kuo-Nuyens (_LATTICE_Z) up to 1024 dimensions, else
	// Richtmyer's fractional parts of square roots of primes
	embedded := nw <= len(_LATTICE_Z)
	alpha := make([]f64, nw)
	defer delete(alpha)
	if !embedded {
		n, cand := 0, 2
		for n < nw {
			prime := true
			for q := 2; q * q <= cand; q += 1 {if cand % q == 0 {prime = false; break}}
			if prime {
				s := math.sqrt(f64(cand))
				alpha[n] = s - math.floor(s)
				n += 1
			}
			cand += 1
		}
	}
	SHIFTS :: 12
	seed := options.seed ~ 0x2545f4914f6cdd1d
	est, wsum, wvar := 0.0, 0.0, 0.0
	npts, batches := 128, 0
	// the shifts of a batch run in parallel, each with its own copy of the
	// integrand's work vector y and its own points; the shifts are drawn in
	// order beforehand, so the result does not depend on the threads
	Shifts :: struct {
		t:        [SHIFTS]_Lattice,
		delta:    []f64, // SHIFTS x nw
		w, wa:    []f64, // SHIFTS x nw
		alpha:    []f64,
		vals:     [SHIFTS]f64,
		nw, npts: int,
		embedded: bool,
	}
	job := Shifts {
		delta    = make([]f64, SHIFTS * nw),
		w        = make([]f64, SHIFTS * nw),
		wa       = make([]f64, SHIFTS * nw),
		alpha    = alpha,
		nw       = nw,
		embedded = embedded,
	}
	for sh in 0 ..< SHIFTS {
		job.t[sh] = t
		job.t[sh].y = make([]f64, k)
	}
	defer {
		delete(job.delta)
		delete(job.w)
		delete(job.wa)
		for sh in 0 ..< SHIFTS {delete(job.t[sh].y)}
	}
	shift_sums :: proc(data: rawptr, begin, end: int) {
		s := (^Shifts)(data)
		nw, npts := s.nw, s.npts
		for sh in begin ..< end {
			delta := s.delta[sh * nw:][:nw]
			w, wa := s.w[sh * nw:][:nw], s.wa[sh * nw:][:nw]
			acc: _Sum
			for i in 1 ..= npts {
				for j in 0 ..< nw {
					x: f64
					if s.embedded {
						// i z / n mod 1 exactly: n = npts is a power of 2
						x =
							f64((u64(i - 1) * u64(_LATTICE_Z[j])) & u64(npts - 1)) / f64(npts) +
							delta[j]
					} else {
						x = f64(i) * s.alpha[j] + delta[j]
					}
					x -= math.floor(x)
					w[j] = abs(2 * x - 1)
					wa[j] = 1 - w[j]
				}
				_sum_add(&acc, 0.5 * (_lattice_f(&s.t[sh], w) + _lattice_f(&s.t[sh], wa)))
			}
			s.vals[sh] = _sum(acc) / f64(npts)
		}
	}
	for {
		for &v in job.delta {v = _splitmix(&seed)}
		job.npts = npts
		// about k² + 40 k operations per evaluation, two evaluations per point
		cost := 2 * f64(npts) * f64(k * k + 40 * k)
		util.parallel_for(SHIFTS, &job, shift_sums, _par_tasks(SHIFTS, cost))
		vals := job.vals
		evals += 2 * SHIFTS * npts
		mean := 0.0
		for v in vals {mean += v}
		mean /= SHIFTS
		vk := 0.0
		for v in vals {vk += (v - mean) * (v - mean)}
		vk /= SHIFTS * (SHIFTS - 1)
		// combine with the earlier batches by weights fixed in advance, n²
		// (the variance of a lattice rule falls about as 1/n²). Weights from
		// the estimated variances would favour a batch whose shifts all missed
		// a narrow region of the integrand: its mean and its variance are both
		// off in the same direction.
		wb := f64(npts) * f64(npts)
		wsum += wb
		est += (wb / wsum) * (mean - est)
		wvar += wb * wb * vk
		err = 3.5 * math.sqrt(wvar) / wsum
		batches += 1
		// the embedded lattice extends to 2^20 points; beyond, further
		// batches of that size with new shifts
		next := npts * 2 if npts < 1 << 20 else npts
		// a single batch's variance estimate is too unreliable to stop on
		if (batches >= 2 && err <= max(abs_tol, options.rel_tol * abs(est))) ||
		   evals + 2 * SHIFTS * next > max_eval {break}
		npts = next
	}
	return clamp(est, 0, 1), err, evals
}
