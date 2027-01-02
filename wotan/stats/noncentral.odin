package stats

import "core:math"
import "core:math/rand"

// Noncentral distributions: the distributions of the t, chi-squared and F
// statistics when the null hypothesis is false, behind the power
// calculations in power.odin. The procedures follow the other continuous
// distributions (<name>_pdf, _logpdf, _cdf, _sf, _ppf, _isf, _mean,
// _variance, _random, _sample, and the groups in stats.odin).
//
// Every probability is a sum or an integral of positive terms, so cdf and
// sf each keep their relative precision far into their tail:
// - the noncentral chi-squared and F are Poisson mixtures of central
//   chi-squared and beta distributions, summed from the largest term outwards;
// - the noncentral t is one integral over the scale s = sqrt(χ²_df / df) of
//   T = (Z + nc) / s, taken in u = ln s.

// ---------------------------------------------------------------------------
// Poisson mixtures

// Largest noncentrality of the chi-squared and F, and largest df of the
// noncentral chi-squared: above them a tail does not resolve the term number
// j. NaN above them.
@(private)
_MAX_MIX :: 1e15

@(private)
_Mix_Kind :: enum {
	Pdf,
	Cdf,
	Sf,
}

// log of term j of a Poisson mixture: the Poisson(mu) weight of j times a
// density or tail with parameter shifted by j
@(private)
_Mix_Term :: #type proc(data: rawptr, j: f64) -> f64

// The j where the log-concave term(j) peaks, or for a large j one within about
// sqrt(j) / 16 of it, a small part of the width of the peak: searched from j0 in
// both directions with steps that double after a gain and shrink otherwise
@(private)
_mix_peak :: proc(term: _Mix_Term, data: rawptr, j0: f64) -> (j, lj: f64) {
	j = j0
	lj = term(data, j)
	dir := 1.0
	step := max(1, math.floor(math.sqrt(j)))
	search: for _ in 0 ..< 10000 {
		for d in ([2]f64{dir, -dir}) {
			nj := max(0, j + d * step)
			if nj == j {continue}
			if ln := term(data, nj); ln > lj {
				j, lj, dir = nj, ln, d
				step *= 2
				continue search
			}
		}
		if step <= max(1, math.sqrt(j) / 16) {break}
		step = max(1, math.floor(step / 4))
	}
	return
}

// log Σ_j term(j). The terms are log-concave in j (a Poisson weight times a
// gamma or beta tail or density), so they rise to one peak and then fall:
// climb to the peak, then add terms on both sides until they drop below
// 1e-17 of the sum. A tail can underflow far from its peak, so the climb
// starts at the peak of the density terms, which are logarithms throughout.
//
// Around a peak at a large j the terms follow a smooth curve whose width is
// between sqrt(j / 2) and sqrt(j), so the sum is h times the sum of every
// h-th term, as in the trapezoidal rule: with h = sqrt(j) / 2.5 the error is
// about exp(-2.5² π²) = 1e-27 of the sum.
@(private)
_mix_log_sum :: proc(term: _Mix_Term, data: rawptr, kind: ^_Mix_Kind, mu: f64) -> f64 {
	want := kind^
	kind^ = .Pdf
	j, lj := _mix_peak(term, data, math.floor(mu))
	kind^ = want
	if want != .Pdf {j, lj = _mix_peak(term, data, j)}
	// far outside any probability the log of the largest term is rounded by
	// more than the other terms add to it
	if !(lj > -1e15) || j > 1e15 {return lj}
	h := math.floor(math.sqrt(j) / 2.5) if j >= 200 else 1
	s: _Sum
	_sum_add(&s, 1)
	for dir in ([2]f64{h, -h}) {
		below := 0
		for k := j + dir; k >= 0; k += dir {
			r := math.exp(term(data, k) - lj)
			_sum_add(&s, r)
			below = 0 if r >= 1e-17 * _sum(s) else below + 1 // a NaN ends the sum too
			if below >= 2 {break}
		}
	}
	return lj + math.ln(h * _sum(s))
}

// ---------------------------------------------------------------------------
// Noncentral chi-squared

// The noncentral chi-squared distribution with `df` > 0 degrees of freedom
// and noncentrality `nc` >= 0: the sum of df squared normals with unit
// variance whose squared means add up to nc (scipy's ncx2). NaN for nc or df
// above 1e15
Noncentral_Chi_Squared :: struct {
	df, nc: f64,
}

@(private)
_ncx2_ok :: #force_inline proc(d: Noncentral_Chi_Squared) -> bool {
	return d.df > 0 && d.nc >= 0 && d.df <= _MAX_MIX && d.nc <= _MAX_MIX
}

@(private)
_Ncx2_Data :: struct {
	a, x, mu: f64,
	kind:     _Mix_Kind,
}

@(private)
_ncx2_term :: proc(data: rawptr, j: f64) -> f64 {
	d := (^_Ncx2_Data)(data)
	lw := poisson_logpmf(Poisson{d.mu}, j)
	switch d.kind {
	case .Pdf:
		return lw + gamma_logpdf(Gamma{d.a + j, 2}, 2 * d.x)
	case .Cdf:
		return lw + math.ln(gamma_p(d.a + j, d.x))
	case .Sf:
		return lw + math.ln(gamma_q(d.a + j, d.x))
	}
	return math.nan_f64()
}

// log of the pdf, cdf or sf at x > 0 (finite)
@(private)
_ncx2_log :: proc(d: Noncentral_Chi_Squared, x: f64, kind: _Mix_Kind) -> f64 {
	data := _Ncx2_Data{0.5 * d.df, 0.5 * x, 0.5 * d.nc, kind}
	return _mix_log_sum(_ncx2_term, &data, &data.kind, data.mu)
}

noncentral_chi_squared_pdf :: proc(d: Noncentral_Chi_Squared, x: f64) -> f64 {
	if !_ncx2_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < 0 || math.is_inf(x) {return 0}
	if x == 0 {
		if d.df < 2 {return math.inf_f64(1)}
		return 0.5 * math.exp(-0.5 * d.nc) if d.df == 2 else 0
	}
	return math.exp(_ncx2_log(d, x, .Pdf))
}

noncentral_chi_squared_logpdf :: proc(d: Noncentral_Chi_Squared, x: f64) -> f64 {
	if !_ncx2_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 || math.is_inf(x) {return math.ln(noncentral_chi_squared_pdf(d, x))}
	return _ncx2_log(d, x, .Pdf)
}

noncentral_chi_squared_cdf :: proc(d: Noncentral_Chi_Squared, x: f64) -> f64 {
	if !_ncx2_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 0}
	if math.is_inf(x) {return 1}
	return min(1, math.exp(_ncx2_log(d, x, .Cdf)))
}

noncentral_chi_squared_sf :: proc(d: Noncentral_Chi_Squared, x: f64) -> f64 {
	if !_ncx2_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 1}
	if math.is_inf(x) {return 0}
	return min(1, math.exp(_ncx2_log(d, x, .Sf)))
}

noncentral_chi_squared_ppf :: proc(d: Noncentral_Chi_Squared, p: f64) -> f64 {
	if !_ncx2_ok(d) {return math.nan_f64()}
	return _ncx2_inv(d, p, 1 - p)
}

noncentral_chi_squared_isf :: proc(d: Noncentral_Chi_Squared, q: f64) -> f64 {
	if !_ncx2_ok(d) {return math.nan_f64()}
	return _ncx2_inv(d, 1 - q, q)
}

noncentral_chi_squared_mean :: proc(d: Noncentral_Chi_Squared) -> f64 {
	if !_ncx2_ok(d) {return math.nan_f64()}
	return d.df + d.nc
}

noncentral_chi_squared_variance :: proc(d: Noncentral_Chi_Squared) -> f64 {
	if !_ncx2_ok(d) {return math.nan_f64()}
	return 2 * (d.df + 2 * d.nc)
}

// ---------------------------------------------------------------------------
// Noncentral F

// The noncentral F distribution with `d1` > 0 and `d2` > 0 degrees of
// freedom and noncentrality `nc` >= 0: (χ²'(d1, nc) / d1) / (χ²(d2) / d2)
// with a noncentral chi-squared numerator (scipy's ncf with dfn = d1,
// dfd = d2). NaN for nc > 1e15
Noncentral_F :: struct {
	d1, d2, nc: f64,
}

@(private)
_ncf_ok :: #force_inline proc(d: Noncentral_F) -> bool {
	return _f_ok(Fisher_F{d.d1, d.d2}) && d.nc >= 0 && d.nc <= _MAX_MIX
}

@(private)
_Ncf_Data :: struct {
	a, b, x, y, lt, mu: f64,
	kind:               _Mix_Kind,
}

@(private)
_ncf_term :: proc(data: rawptr, j: f64) -> f64 {
	d := (^_Ncf_Data)(data)
	lw := poisson_logpmf(Poisson{d.mu}, j)
	switch d.kind {
	case .Pdf:
		// the beta(a + j, b) density of x = d1 t / (d1 t + d2), times dx/dt = x y / t
		return lw + _beta_log_prefix(d.a + j, d.b, d.x, d.y) - d.lt
	case .Cdf:
		i, _ := beta_inc_pair(d.a + j, d.b, d.x, d.y)
		return lw + math.ln(i)
	case .Sf:
		_, ic := beta_inc_pair(d.a + j, d.b, d.x, d.y)
		return lw + math.ln(ic)
	}
	return math.nan_f64()
}

@(private)
_ncf_log :: proc(d: Noncentral_F, t: f64, kind: _Mix_Kind) -> f64 {
	x, y := _f_xy(Fisher_F{d.d1, d.d2}, t)
	data := _Ncf_Data{0.5 * d.d1, 0.5 * d.d2, x, y, math.ln(t), 0.5 * d.nc, kind}
	return _mix_log_sum(_ncf_term, &data, &data.kind, data.mu)
}

noncentral_f_pdf :: proc(d: Noncentral_F, x: f64) -> f64 {
	if !_ncf_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < 0 || math.is_inf(x) {return 0}
	if x == 0 {
		if d.d1 < 2 {return math.inf_f64(1)}
		return math.exp(-0.5 * d.nc) if d.d1 == 2 else 0
	}
	return math.exp(_ncf_log(d, x, .Pdf))
}

noncentral_f_logpdf :: proc(d: Noncentral_F, x: f64) -> f64 {
	if !_ncf_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 || math.is_inf(x) {return math.ln(noncentral_f_pdf(d, x))}
	return _ncf_log(d, x, .Pdf)
}

noncentral_f_cdf :: proc(d: Noncentral_F, x: f64) -> f64 {
	if !_ncf_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 0}
	if math.is_inf(x) {return 1}
	return min(1, math.exp(_ncf_log(d, x, .Cdf)))
}

noncentral_f_sf :: proc(d: Noncentral_F, x: f64) -> f64 {
	if !_ncf_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 1}
	if math.is_inf(x) {return 0}
	return min(1, math.exp(_ncf_log(d, x, .Sf)))
}

noncentral_f_ppf :: proc(d: Noncentral_F, p: f64) -> f64 {
	if !_ncf_ok(d) {return math.nan_f64()}
	return _ncf_inv(d, p, 1 - p)
}

noncentral_f_isf :: proc(d: Noncentral_F, q: f64) -> f64 {
	if !_ncf_ok(d) {return math.nan_f64()}
	return _ncf_inv(d, 1 - q, q)
}

// NaN for d2 <= 2, as scipy
noncentral_f_mean :: proc(d: Noncentral_F) -> f64 {
	if !_ncf_ok(d) || d.d2 <= 2 {return math.nan_f64()}
	return d.d2 * (d.d1 + d.nc) / (d.d1 * (d.d2 - 2))
}

// NaN for d2 <= 4, as scipy
noncentral_f_variance :: proc(d: Noncentral_F) -> f64 {
	if !_ncf_ok(d) || d.d2 <= 4 {return math.nan_f64()}
	r := d.d2 / d.d1
	m := d.d2 - 2
	a := d.d1 + d.nc
	return 2 * r * r * (a * a + (d.d1 + 2 * d.nc) * m) / (m * m * (d.d2 - 4))
}

// ---------------------------------------------------------------------------
// Inverses of the mixtures

@(private)
_Mix_Inv :: struct {
	chi:    Noncentral_Chi_Squared,
	f:      Noncentral_F,
	is_f:   bool,
	target: f64,
	upper:  bool,
}

// log(cdf) - log(p), or log(q) - log(sf), with the density over the tail as
// derivative (see _gamma_inv_fn)
@(private)
_mix_inv_fn :: proc(data: rawptr, x: f64) -> (f, df: f64) {
	g := (^_Mix_Inv)(data)
	kind := _Mix_Kind.Sf if g.upper else .Cdf
	lt, ld: f64
	if g.is_f {
		lt, ld = _ncf_log(g.f, x, kind), _ncf_log(g.f, x, .Pdf)
	} else {
		lt, ld = _ncx2_log(g.chi, x, kind), _ncx2_log(g.chi, x, .Pdf)
	}
	if g.upper {return math.ln(g.target) - lt, math.exp(ld - lt)}
	return lt - math.ln(g.target), math.exp(ld - lt)
}

@(private)
_mix_inv :: proc(g: ^_Mix_Inv, p, q, x0: f64) -> f64 {
	if math.is_nan(p) || math.is_nan(q) || p < 0 || p > 1 || q < 0 || q > 1 {
		return math.nan_f64()
	}
	if p == 0 {return 0}
	if q == 0 {return math.inf_f64(1)}
	g.upper = q < p
	g.target = q if g.upper else p
	// a heavy upper tail (small d2) can put an F quantile beyond the largest f64
	if g.is_f && g.upper {
		if f, _ := _mix_inv_fn(g, math.F64_MAX); f < 0 {return math.inf_f64(1)}
	}
	return _solve(_mix_inv_fn, g, x0, 0, math.inf_f64(1))
}

// Patnaik's approximation: χ²'(k, λ) is about c χ²(m) with c = (k + 2λ) /
// (k + λ), m = (k + λ)² / (k + 2λ)
@(private)
_patnaik :: proc(k, lam: f64) -> (c, m: f64) {
	return (k + 2 * lam) / (k + lam), (k + lam) * (k + lam) / (k + 2 * lam)
}

@(private)
_ncx2_inv :: proc(d: Noncentral_Chi_Squared, p, q: f64) -> f64 {
	c, m := _patnaik(d.df, d.nc)
	x0 :=
		c * (chi_squared_ppf(Chi_Squared{m}, p) if p <= q else chi_squared_isf(Chi_Squared{m}, q))
	g := _Mix_Inv {
		chi = d,
	}
	return _mix_inv(&g, p, q, x0)
}

@(private)
_ncf_inv :: proc(d: Noncentral_F, p, q: f64) -> f64 {
	_, m := _patnaik(d.d1, d.nc)
	fm := Fisher_F{m, d.d2}
	x0 := (d.d1 + d.nc) / d.d1 * (fisher_f_ppf(fm, p) if p <= q else fisher_f_isf(fm, q))
	g := _Mix_Inv {
		f    = d,
		is_f = true,
	}
	return _mix_inv(&g, p, q, x0)
}

// ---------------------------------------------------------------------------
// Noncentral t

// The noncentral t distribution with `df` > 0 degrees of freedom (df = +Inf
// is the normal with mean nc) and noncentrality `nc`: (Z + nc) / sqrt(χ²_df
// / df) (scipy's nct)
Noncentral_T :: struct {
	df, nc: f64,
}

@(private)
_nct_ok :: #force_inline proc(d: Noncentral_T) -> bool {
	return d.df > 0 && !math.is_nan(d.nc) && !math.is_inf(d.nc)
}

@(private)
_Nct_Data :: struct {
	t, nc, df, lc: f64,
	kind:          _Mix_Kind,
}

// log of the integrand over u = ln s: the density of u (from the chi
// distribution of s) times Φ(t s - nc) (cdf), Φ(nc - t s) (sf) or
// s φ(t s - nc) (pdf)
@(private)
_nct_log_integrand :: proc(d: ^_Nct_Data, u: f64) -> f64 {
	s := math.exp(u)
	x := expm1(2 * u)
	v := log1pmx(x) if abs(x) <= 0.5 else 2 * u - x // see _sr_log_integrand
	lf := d.lc + 0.5 * d.df * v
	z := d.t * s - d.nc
	switch d.kind {
	case .Cdf:
		return lf + _log_phi(z)
	case .Sf:
		return lf + _log_phi(-z)
	case .Pdf:
		return lf + u - 0.5 * z * z - LOG_SQRT_2PI
	}
	return math.nan_f64()
}

@(private)
_nct_log_fn :: proc(data: rawptr, u: f64) -> f64 {
	return _nct_log_integrand((^_Nct_Data)(data), u)
}

// log of the pdf, cdf or sf at a finite t, for finite df
@(private)
_nct_log :: proc(d: Noncentral_T, t: f64, kind: _Mix_Kind) -> f64 {
	nu := d.df
	data := _Nct_Data {
		t    = t,
		nc   = d.nc,
		df   = nu,
		lc   = math.LN2 + 0.5 * math.ln(0.5 * nu) - LOG_SQRT_2PI - _stirlerr(0.5 * nu),
		kind = kind,
	}
	// start from the best of the chi peak s = 1, s = 1/|t| (where t s does
	// not overflow for a far t) and the centre s = nc/t of the normal factor
	u0 := 0.0
	f0 := _nct_log_integrand(&data, u0)
	cand: [2]f64 = {math.nan_f64(), math.nan_f64()}
	if abs(t) > 1 {cand[0] = -math.ln(abs(t))}
	if t != 0 && d.nc / t > 0 {cand[1] = math.ln(d.nc / t)}
	for u1 in cand {
		if math.is_nan(u1) {continue}
		if f1 := _nct_log_integrand(&data, u1); f1 > f0 || math.is_inf(f0) {u0, f0 = u1, f1}
	}
	// the integrand's width in u: 1/√(2ν) from the chi factor, 1/(|t| s)
	// from the normal factor, which is narrow when the noncentrality is
	// large
	s0 := math.exp(u0)
	h := 1 / math.sqrt(2 * nu + t * t * s0 * s0)
	return log_integrate(_nct_log_fn, &data, math.inf_f64(-1), math.inf_f64(1), u0, h)
}

// the normal limit: df = +Inf (or beyond 1e15, where the chi width vanishes)
@(private)
_nct_normal :: #force_inline proc(d: Noncentral_T) -> bool {
	return d.df > 1e15
}

noncentral_t_pdf :: proc(d: Noncentral_T, x: f64) -> f64 {
	return math.exp(noncentral_t_logpdf(d, x))
}

noncentral_t_logpdf :: proc(d: Noncentral_T, x: f64) -> f64 {
	if !_nct_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if d.nc == 0 {return student_t_logpdf(Student_T{d.df}, x)}
	if _nct_normal(d) {return normal_logpdf(Normal{d.nc, 1}, x)}
	if math.is_inf(x) {return math.inf_f64(-1)}
	return _nct_log(d, x, .Pdf)
}

noncentral_t_cdf :: proc(d: Noncentral_T, x: f64) -> f64 {
	if !_nct_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if d.nc == 0 {return student_t_cdf(Student_T{d.df}, x)}
	if _nct_normal(d) {return normal_cdf(Normal{d.nc, 1}, x)}
	if math.is_inf(x) {return 1 if x > 0 else 0}
	if x == 0 {return normal_cdf(STANDARD_NORMAL, -d.nc)}
	return min(1, math.exp(_nct_log(d, x, .Cdf)))
}

noncentral_t_sf :: proc(d: Noncentral_T, x: f64) -> f64 {
	if !_nct_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if d.nc == 0 {return student_t_sf(Student_T{d.df}, x)}
	if _nct_normal(d) {return normal_sf(Normal{d.nc, 1}, x)}
	if math.is_inf(x) {return 0 if x > 0 else 1}
	if x == 0 {return normal_sf(STANDARD_NORMAL, -d.nc)}
	return min(1, math.exp(_nct_log(d, x, .Sf)))
}

noncentral_t_ppf :: proc(d: Noncentral_T, p: f64) -> f64 {
	if !_nct_ok(d) || math.is_nan(p) || p < 0 || p > 1 {return math.nan_f64()}
	if d.nc == 0 {return student_t_ppf(Student_T{d.df}, p)}
	if _nct_normal(d) {return normal_ppf(Normal{d.nc, 1}, p)}
	if p == 0 {return math.inf_f64(-1)}
	if p == 1 {return math.inf_f64(1)}
	if p <= 0.5 {return _nct_solve(d, p, false)}
	return _nct_solve(d, 1 - p, true)
}

noncentral_t_isf :: proc(d: Noncentral_T, q: f64) -> f64 {
	if !_nct_ok(d) || math.is_nan(q) || q < 0 || q > 1 {return math.nan_f64()}
	if d.nc == 0 {return student_t_isf(Student_T{d.df}, q)}
	if _nct_normal(d) {return normal_isf(Normal{d.nc, 1}, q)}
	if q == 0 {return math.inf_f64(1)}
	if q == 1 {return math.inf_f64(-1)}
	if q <= 0.5 {return _nct_solve(d, q, true)}
	return _nct_solve(d, 1 - q, false)
}

// the t with sf(t) = p (upper) or cdf(t) = p: Newton steps on the logarithm
// of the tail, increasing in t either way, inside a bracket found by
// doubling steps
@(private)
_nct_solve :: proc(d: Noncentral_T, p: f64, upper: bool) -> f64 {
	lp := math.ln(p)
	g :: proc(d: Noncentral_T, t, lp: f64, upper: bool) -> (f, df: f64) {
		kind := _Mix_Kind.Sf if upper else .Cdf
		lt := _nct_log(d, t, kind)
		ld := _nct_log(d, t, .Pdf)
		if upper {return lp - lt, math.exp(ld - lt)}
		return lt - lp, math.exp(ld - lt)
	}
	z := _std_normal_ppf(p)
	if upper {z = -z}
	x := d.nc + z * math.sqrt(1 + d.nc * d.nc / (2 * d.df))
	f, df := g(d, x, lp, upper)
	if f == 0 {return x}
	// bracket
	lo, hi := math.inf_f64(-1), math.inf_f64(1)
	step := max(1, abs(x))
	for _ in 0 ..< 2100 {
		if f < 0 {lo = x} else {hi = x}
		if !math.is_inf(lo) && !math.is_inf(hi) {break}
		nx := x - f / df
		if !(df > 0) || math.is_nan(nx) {nx = x + (step if f < 0 else -step)}
		// keep the step from overshooting too far
		if abs(nx - x) > step {nx = x + (step if nx > x else -step)}
		step *= 2
		if abs(nx) > math.F64_MAX {return nx} 	// beyond the largest f64
		x = nx
		f, df = g(d, x, lp, upper)
		if f == 0 {return x}
		if math.is_nan(f) {return f}
	}
	if math.is_inf(lo) || math.is_inf(hi) {return lo if math.is_inf(hi) else hi}
	for _ in 0 ..< 200 {
		nx := x - f / df
		if !(df > 0) || !(nx > lo && nx < hi) {nx = 0.5 * (lo + hi)}
		if abs(nx - x) <= 2e-16 * abs(x) {return nx}
		x = nx
		f, df = g(d, x, lp, upper)
		if f == 0 || math.is_nan(f) {return x}
		if f < 0 {lo = x} else {hi = x}
		if hi - lo <= 4e-16 * max(abs(lo), abs(hi)) {return 0.5 * (lo + hi)}
	}
	return x
}

// Γ((df - 1) / 2) / Γ(df / 2) sqrt(df / 2), from Stirling's formula so it
// does not cancel for large df
@(private)
_nct_mean_factor :: proc(df: f64) -> f64 {
	a := 0.5 * df
	if a < 15 {return math.exp(log_gamma(a - 0.5) - log_gamma(a)) * math.sqrt(a)}
	return math.exp((a - 1) * math.log1p(-0.5 / a) + 0.5 + _stirlerr(a - 0.5) - _stirlerr(a))
}

// NaN for df <= 1, as scipy
noncentral_t_mean :: proc(d: Noncentral_T) -> f64 {
	if !_nct_ok(d) || d.df <= 1 {return math.nan_f64()}
	if math.is_inf(d.df) {return d.nc}
	return d.nc * _nct_mean_factor(d.df)
}

// NaN for df <= 2, as scipy
noncentral_t_variance :: proc(d: Noncentral_T) -> f64 {
	if !_nct_ok(d) || d.df <= 2 {return math.nan_f64()}
	if math.is_inf(d.df) {return 1}
	m := d.nc * _nct_mean_factor(d.df)
	return d.df * (1 + d.nc * d.nc) / (d.df - 2) - m * m
}

// ---------------------------------------------------------------------------
// Random draws (from normals and gammas, see random.odin)

noncentral_chi_squared_random :: proc(d: Noncentral_Chi_Squared) -> f64 {
	if !_ncx2_ok(d) {return math.nan_f64()}
	j := _poisson_draw(0.5 * d.nc) if d.nc > 0 else 0
	return 2 * _std_gamma(0.5 * d.df + f64(j))
}

noncentral_f_random :: proc(d: Noncentral_F) -> f64 {
	if !_ncf_ok(d) {return math.nan_f64()}
	num := noncentral_chi_squared_random(Noncentral_Chi_Squared{d.d1, d.nc})
	return (num / d.d1) / (2 * _std_gamma(0.5 * d.d2) / d.d2)
}

noncentral_t_random :: proc(d: Noncentral_T) -> f64 {
	if !_nct_ok(d) {return math.nan_f64()}
	z := rand.norm_float64() + d.nc
	if math.is_inf(d.df) {return z}
	return z / math.sqrt(2 * _std_gamma(0.5 * d.df) / d.df)
}

noncentral_chi_squared_sample :: proc(
	d: Noncentral_Chi_Squared,
	n: int,
	allocator := context.allocator,
) -> []f64 {
	return _sample_f(n, d, noncentral_chi_squared_random, allocator)
}
noncentral_f_sample :: proc(d: Noncentral_F, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, noncentral_f_random, allocator)
}
noncentral_t_sample :: proc(d: Noncentral_T, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, noncentral_t_random, allocator)
}
