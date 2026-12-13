package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:math/rand"

// Multivariate distributions: Dirichlet (on the probability simplex),
// Mv_Normal and Mv_T (vectors), Wishart and Inverse_Wishart (covariance
// matrices). They are the priors and posteriors of the multinomial and
// multivariate normal models in wotan/bayes, and match scipy.stats'
// dirichlet, multivariate_normal, multivariate_t, wishart and invwishart.
//
// The structs hold slices they do not own: views of the caller's vectors
// and of d x d matrices stored row-major. Matrices must be symmetric (to
// 1e-12 relative) and positive definite.
//
// Procedures: <name>_logpdf(d, x) and <name>_pdf(d, x), with NaN for
// invalid parameters and -Inf outside the support; <name>_random(d, out)
// fills out with one draw; <name>_sample(d, n, allocator) gives n draws in
// one row-major block (n x d for vectors, n x d x d for matrices). Both
// return ok = false for invalid parameters. Draws come from
// context.random_generator, so a seeded generator repeats them.

// log of the multivariate gamma function Γ_p(a) = π^(p(p-1)/4) Π_j
// Γ(a - j/2), j = 0 .. p-1 (scipy's multigammaln); a > (p - 1) / 2
log_multigamma :: proc(a: f64, p: int) -> f64 {
	if p < 1 || math.is_nan(a) || a <= 0.5 * f64(p - 1) {return math.nan_f64()}
	s := 0.25 * f64(p * (p - 1)) * math.ln(math.PI)
	for j in 0 ..< p {s += log_gamma(a - 0.5 * f64(j))}
	return s
}

// the side of a square row-major matrix stored in a slice of length m
@(private = "file")
_side :: proc(m: int) -> int {
	p := int(math.sqrt(f64(m)) + 0.5)
	return p if p * p == m && p > 0 else 0
}

// the Cholesky factor of a symmetric positive definite p x p matrix into l
// (lower triangle); false if a is not finite, not symmetric or not positive
// definite
@(private = "file")
_spd_factor :: proc(a: []f64, p: int, l: []f64) -> bool {
	for i in 0 ..< p {
		s := a[i * p + i]
		if !_finite(s) || s <= 0 {return false}
		for j in 0 ..< i {
			x, y := a[i * p + j], a[j * p + i]
			if !_finite(x) || abs(x - y) > 1e-12 * math.sqrt(s * a[j * p + j]) {return false}
		}
	}
	for i in 0 ..< p {for j in 0 ..< p {l[i * p + j] = 0.5 * (a[i * p + j] + a[j * p + i])}}
	return la.chol_factor(l, p)
}

// log det from a Cholesky factor
@(private = "file")
_chol_logdet :: proc(l: []f64, p: int) -> f64 {
	s := 0.0
	for i in 0 ..< p {s += math.ln(l[i * p + i])}
	return 2 * s
}

// tr(A⁻¹ B) from the Cholesky factor of A
@(private = "file")
_trace_solve :: proc(l: []f64, p: int, b: []f64) -> f64 {
	col := make([]f64, p, context.temp_allocator)
	t := 0.0
	for j in 0 ..< p {
		for i in 0 ..< p {col[i] = b[i * p + j]}
		la.chol_solve(l, p, col)
		t += col[j]
	}
	return t
}

// a standard gamma draw on the log scale, so that shapes far below 1 do not
// underflow to 0 (the same draws as _std_gamma)
@(private = "file")
_std_log_gamma :: proc(k: f64) -> f64 {
	if k >= 1 {return math.ln(_std_gamma(k))}
	return math.ln(_std_gamma(k + 1)) + math.ln(_u01()) / k
}

// ---------------------------------------------------------------------------
// Dirichlet

// The Dirichlet distribution of probabilities x_1 .. x_k (x_i >= 0, sum 1)
// with concentrations alpha_i > 0, k >= 2: density
// Γ(Σα) / ΠΓ(α_i) Π x_i^(α_i - 1). The conjugate prior of multinomial
// probabilities.
Dirichlet :: struct {
	alpha: []f64,
}

@(private = "file")
_dirichlet_ok :: proc(d: Dirichlet) -> bool {
	if len(d.alpha) < 2 {return false}
	for a in d.alpha {if !(a > 0) || math.is_inf(a) {return false}}
	return true
}

dirichlet_pdf :: proc(d: Dirichlet, x: []f64) -> f64 {
	return math.exp(dirichlet_logpdf(d, x))
}

// -Inf off the simplex (a negative x_i, or a sum more than 1e-9 from 1, as
// scipy); a zero x_i gives -Inf for α_i > 1 and +Inf for α_i < 1
dirichlet_logpdf :: proc(d: Dirichlet, x: []f64) -> f64 {
	if !_dirichlet_ok(d) || len(x) != len(d.alpha) {return math.nan_f64()}
	s := 0.0
	for v in x {
		if math.is_nan(v) {return math.nan_f64()}
		if v < 0 || v > 1 {return math.inf_f64(-1)}
		s += v
	}
	if abs(s - 1) > 1e-9 {return math.inf_f64(-1)}
	sa, lp := 0.0, 0.0
	pole := false
	for a, i in d.alpha {
		sa += a
		lp -= log_gamma(a)
		if a == 1 {continue}
		if x[i] == 0 {
			if a > 1 {return math.inf_f64(-1)}
			pole = true
			continue
		}
		lp += (a - 1) * math.ln(x[i])
	}
	if pole {return math.inf_f64(1)}
	return lp + log_gamma(sa)
}

// α / Σα; nil for invalid parameters
dirichlet_mean :: proc(d: Dirichlet, allocator := context.allocator) -> []f64 {
	if !_dirichlet_ok(d) {return nil}
	s := 0.0
	for a in d.alpha {s += a}
	m := make([]f64, len(d.alpha), allocator)
	for a, i in d.alpha {m[i] = a / s}
	return m
}

// the k x k covariance matrix (δ_ij m_i - m_i m_j) / (Σα + 1), m = α / Σα;
// nil for invalid parameters
dirichlet_covariance :: proc(d: Dirichlet, allocator := context.allocator) -> []f64 {
	if !_dirichlet_ok(d) {return nil}
	k := len(d.alpha)
	s := 0.0
	for a in d.alpha {s += a}
	c := make([]f64, k * k, allocator)
	for i in 0 ..< k {
		mi := d.alpha[i] / s
		for j in 0 ..< k {
			mj := d.alpha[j] / s
			c[i * k + j] = ((mi if i == j else 0) - mi * mj) / (s + 1)
		}
	}
	return c
}

// normalized gamma draws, on the log scale against underflow
dirichlet_random :: proc(d: Dirichlet, out: []f64) -> bool {
	if !_dirichlet_ok(d) || len(out) != len(d.alpha) {return false}
	mx := math.inf_f64(-1)
	for a, i in d.alpha {
		out[i] = _std_log_gamma(a)
		mx = max(mx, out[i])
	}
	s := 0.0
	for &v in out {
		v = math.exp(v - mx)
		s += v
	}
	for &v in out {v /= s}
	return true
}

dirichlet_sample :: proc(
	d: Dirichlet,
	n: int,
	allocator := context.allocator,
) -> (
	draws: []f64,
	ok: bool,
) {
	if !_dirichlet_ok(d) || n < 0 {return nil, false}
	k := len(d.alpha)
	draws = make([]f64, n * k, allocator)
	for i in 0 ..< n {dirichlet_random(d, draws[i * k:(i + 1) * k])}
	return draws, true
}

// ---------------------------------------------------------------------------
// Multivariate normal

// The multivariate normal distribution N(mean, cov) of a d-vector, cov the
// d x d covariance matrix (row-major, symmetric positive definite)
Mv_Normal :: struct {
	mean: []f64,
	cov:  []f64,
}

@(private = "file")
_mv_dim :: proc(loc, scale: []f64) -> int {
	p := len(loc)
	if p == 0 || len(scale) != p * p {return 0}
	for v in loc {if !_finite(v) {return 0}}
	return p
}

mv_normal_pdf :: proc(d: Mv_Normal, x: []f64) -> f64 {
	return math.exp(mv_normal_logpdf(d, x))
}

mv_normal_logpdf :: proc(d: Mv_Normal, x: []f64) -> f64 {
	return _mv_logpdf(d.mean, d.cov, math.inf_f64(1), x)
}

// log density of the normal (df = +Inf) or t distribution
@(private = "file")
_mv_logpdf :: proc(loc, scale: []f64, df: f64, x: []f64) -> f64 {
	p := _mv_dim(loc, scale)
	if p == 0 || len(x) != p || math.is_nan(df) || df <= 0 {return math.nan_f64()}
	w.TEMP_GUARD()
	l := make([]f64, p * p, context.temp_allocator)
	if !_spd_factor(scale, p, l) {return math.nan_f64()}
	z := make([]f64, p, context.temp_allocator)
	for i in 0 ..< p {
		if math.is_nan(x[i]) {return math.nan_f64()}
		z[i] = x[i] - loc[i]
	}
	la.lower_solve(l, p, z)
	q := 0.0
	for v in z {q += v * v}
	fp := f64(p)
	ld := _chol_logdet(l, p)
	if math.is_inf(df) {return -0.5 * (fp * 2 * LOG_SQRT_2PI + ld + q)}
	return(
		log_gamma(0.5 * (df + fp)) -
		log_gamma(0.5 * df) -
		0.5 * fp * math.ln(df * math.PI) -
		0.5 * ld -
		0.5 * (df + fp) * math.log1p(q / df) \
	)
}

// draws loc + L z / sqrt(W / df) (W = df for the normal) into out[i*p:]
@(private = "file")
_mv_draws :: proc(loc, scale: []f64, df: f64, out: []f64, n: int) -> bool {
	p := _mv_dim(loc, scale)
	if p == 0 || len(out) != n * p || math.is_nan(df) || df <= 0 {return false}
	w.TEMP_GUARD()
	l := make([]f64, p * p, context.temp_allocator)
	if !_spd_factor(scale, p, l) {return false}
	z := make([]f64, p, context.temp_allocator)
	for r in 0 ..< n {
		for &v in z {v = rand.norm_float64()}
		f := 1.0 if math.is_inf(df) else 1 / math.sqrt(2 * _std_gamma(0.5 * df) / df)
		o := out[r * p:(r + 1) * p]
		for i in 0 ..< p {
			s := 0.0
			for k in 0 ..= i {s += l[i * p + k] * z[k]}
			o[i] = loc[i] + f * s
		}
	}
	return true
}

mv_normal_random :: proc(d: Mv_Normal, out: []f64) -> bool {
	return _mv_draws(d.mean, d.cov, math.inf_f64(1), out, 1)
}

mv_normal_sample :: proc(
	d: Mv_Normal,
	n: int,
	allocator := context.allocator,
) -> (
	draws: []f64,
	ok: bool,
) {
	p := _mv_dim(d.mean, d.cov)
	if p == 0 || n < 0 {return nil, false}
	draws = make([]f64, n * p, allocator)
	if !_mv_draws(d.mean, d.cov, math.inf_f64(1), draws, n) {
		delete(draws, allocator)
		return nil, false
	}
	return draws, true
}

// ---------------------------------------------------------------------------
// Multivariate t

// The multivariate t distribution with `df` > 0 degrees of freedom,
// location `loc` and d x d scale matrix `scale`: loc + Z / sqrt(W / df) for
// Z ~ N(0, scale) and W ~ χ²(df) (scipy's multivariate_t, the same as
// mvt_probability). Its covariance is scale df / (df - 2) for df > 2.
// df = +Inf is Mv_Normal{loc, scale}.
Mv_T :: struct {
	df:    f64,
	loc:   []f64,
	scale: []f64,
}

mv_t_pdf :: proc(d: Mv_T, x: []f64) -> f64 {
	return math.exp(mv_t_logpdf(d, x))
}

mv_t_logpdf :: proc(d: Mv_T, x: []f64) -> f64 {
	return _mv_logpdf(d.loc, d.scale, d.df, x)
}

mv_t_random :: proc(d: Mv_T, out: []f64) -> bool {
	return _mv_draws(d.loc, d.scale, d.df, out, 1)
}

mv_t_sample :: proc(d: Mv_T, n: int, allocator := context.allocator) -> (draws: []f64, ok: bool) {
	p := _mv_dim(d.loc, d.scale)
	if p == 0 || n < 0 {return nil, false}
	draws = make([]f64, n * p, allocator)
	if !_mv_draws(d.loc, d.scale, d.df, draws, n) {
		delete(draws, allocator)
		return nil, false
	}
	return draws, true
}

// ---------------------------------------------------------------------------
// Wishart and inverse Wishart

// The Wishart distribution of p x p positive definite matrices with `df`
// degrees of freedom (df > p - 1) and p x p scale matrix S: the
// distribution of Σ_i z_i z_iᵀ for df independent z_i ~ N(0, S) when df is
// an integer. Mean df S. The conjugate prior of a normal precision matrix.
Wishart :: struct {
	df:    f64,
	scale: []f64,
}

// The inverse Wishart distribution: X⁻¹ ~ Wishart{df, Ψ⁻¹} for the scale
// matrix Ψ (df > p - 1). Mean Ψ / (df - p - 1) for df > p + 1. The
// conjugate prior of a normal covariance matrix.
Inverse_Wishart :: struct {
	df:    f64,
	scale: []f64,
}

@(private = "file")
_wishart_dim :: proc(df: f64, scale: []f64) -> int {
	p := _side(len(scale))
	if p == 0 || math.is_nan(df) || math.is_inf(df) || df <= f64(p - 1) {return 0}
	return p
}

wishart_pdf :: proc(d: Wishart, x: []f64) -> f64 {
	return math.exp(wishart_logpdf(d, x))
}

// (df - p - 1)/2 log|X| - tr(S⁻¹X)/2 - df p/2 log 2 - df/2 log|S| - log Γ_p(df/2);
// -Inf when X is not symmetric positive definite
wishart_logpdf :: proc(d: Wishart, x: []f64) -> f64 {
	return _wishart_logpdf(d.df, d.scale, x, false)
}

inverse_wishart_pdf :: proc(d: Inverse_Wishart, x: []f64) -> f64 {
	return math.exp(inverse_wishart_logpdf(d, x))
}

// df/2 log|Ψ| - (df + p + 1)/2 log|X| - tr(Ψ X⁻¹)/2 - df p/2 log 2 - log Γ_p(df/2);
// -Inf when X is not symmetric positive definite
inverse_wishart_logpdf :: proc(d: Inverse_Wishart, x: []f64) -> f64 {
	return _wishart_logpdf(d.df, d.scale, x, true)
}

@(private = "file")
_wishart_logpdf :: proc(df: f64, scale, x: []f64, inverse: bool) -> f64 {
	p := _wishart_dim(df, scale)
	if p == 0 || len(x) != p * p {return math.nan_f64()}
	for v in x {if math.is_nan(v) {return math.nan_f64()}}
	w.TEMP_GUARD()
	ls := make([]f64, p * p, context.temp_allocator)
	if !_spd_factor(scale, p, ls) {return math.nan_f64()}
	lx := make([]f64, p * p, context.temp_allocator)
	if !_spd_factor(x, p, lx) {return math.inf_f64(-1)}
	fp := f64(p)
	lds, ldx := _chol_logdet(ls, p), _chol_logdet(lx, p)
	c := -0.5 * df * fp * math.LN2 - log_multigamma(0.5 * df, p)
	if inverse {
		return c + 0.5 * df * lds - 0.5 * (df + fp + 1) * ldx - 0.5 * _trace_solve(lx, p, scale)
	}
	return c - 0.5 * df * lds + 0.5 * (df - fp - 1) * ldx - 0.5 * _trace_solve(ls, p, x)
}

// df S; nil for invalid parameters
wishart_mean :: proc(d: Wishart, allocator := context.allocator) -> []f64 {
	p := _wishart_dim(d.df, d.scale)
	if p == 0 {return nil}
	m := make([]f64, p * p, allocator)
	for v, i in d.scale {m[i] = d.df * v}
	return m
}

// Ψ / (df - p - 1), +Inf entries for df <= p + 1; nil for invalid parameters
inverse_wishart_mean :: proc(d: Inverse_Wishart, allocator := context.allocator) -> []f64 {
	p := _wishart_dim(d.df, d.scale)
	if p == 0 {return nil}
	m := make([]f64, p * p, allocator)
	den := d.df - f64(p) - 1
	for v, i in d.scale {m[i] = v / den if den > 0 else math.inf_f64(1)}
	return m
}

// Bartlett's decomposition: X = L A Aᵀ Lᵀ with L the Cholesky factor of the
// scale, A lower triangular, A_ii² ~ χ²(df - i) (i = 0 .. p-1) and
// A_ij ~ N(0, 1) below the diagonal, drawn row by row. The inverse Wishart
// draws a Wishart with scale Ψ⁻¹ and inverts it.
@(private = "file")
_wishart_draws :: proc(df: f64, scale: []f64, inverse: bool, out: []f64, n: int) -> bool {
	p := _wishart_dim(df, scale)
	if p == 0 || len(out) != n * p * p {return false}
	w.TEMP_GUARD()
	l := make([]f64, p * p, context.temp_allocator)
	if !_spd_factor(scale, p, l) {return false}
	if inverse {
		inv := make([]f64, p * p, context.temp_allocator)
		la.chol_inverse(l, p, inv)
		if !_spd_factor(inv, p, l) {return false}
	}
	a := make([]f64, p * p, context.temp_allocator)
	b := make([]f64, p * p, context.temp_allocator)
	for r in 0 ..< n {
		for i in 0 ..< p {
			for j in 0 ..< i {a[i * p + j] = rand.norm_float64()}
			a[i * p + i] = math.sqrt(2 * _std_gamma(0.5 * (df - f64(i))))
		}
		// B = L A, lower triangular
		for i in 0 ..< p {
			for j in 0 ..< p {
				s := 0.0
				if j <= i {for k in j ..= i {s += l[i * p + k] * a[k * p + j]}}
				b[i * p + j] = s
			}
		}
		o := out[r * p * p:(r + 1) * p * p]
		for i in 0 ..< p {
			for j in 0 ..= i {
				s := 0.0
				for k in 0 ..= j {s += b[i * p + k] * b[j * p + k]}
				o[i * p + j], o[j * p + i] = s, s
			}
		}
		if inverse {
			// X⁻¹ = B⁻ᵀ B⁻¹: B is a Cholesky factor of X
			la.chol_inverse(b, p, o)
		}
	}
	return true
}

wishart_random :: proc(d: Wishart, out: []f64) -> bool {
	return _wishart_draws(d.df, d.scale, false, out, 1)
}

inverse_wishart_random :: proc(d: Inverse_Wishart, out: []f64) -> bool {
	return _wishart_draws(d.df, d.scale, true, out, 1)
}

wishart_sample :: proc(
	d: Wishart,
	n: int,
	allocator := context.allocator,
) -> (
	draws: []f64,
	ok: bool,
) {
	return _wishart_sample(d.df, d.scale, false, n, allocator)
}

inverse_wishart_sample :: proc(
	d: Inverse_Wishart,
	n: int,
	allocator := context.allocator,
) -> (
	draws: []f64,
	ok: bool,
) {
	return _wishart_sample(d.df, d.scale, true, n, allocator)
}

@(private = "file")
_wishart_sample :: proc(
	df: f64,
	scale: []f64,
	inverse: bool,
	n: int,
	allocator := context.allocator,
) -> (
	[]f64,
	bool,
) {
	p := _wishart_dim(df, scale)
	if p == 0 || n < 0 {return nil, false}
	draws := make([]f64, n * p * p, allocator)
	if !_wishart_draws(df, scale, inverse, draws, n) {
		delete(draws, allocator)
		return nil, false
	}
	return draws, true
}
