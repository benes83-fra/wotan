package stats

import "base:intrinsics"
import "core:math"

// Distributions of extremes and of heavy tails: Weibull, the generalized
// extreme value distribution (Gen_Extreme), Pareto and the generalized Pareto
// distribution (Gen_Pareto). The procedures follow the other continuous
// distributions (<name>_pdf, _logpdf, _cdf, _sf, _ppf, _isf, _mean,
// _variance, _random, _sample, and the groups in stats.odin).
//
// All four have closed forms in powers of the data. They are evaluated as
// log1p / expm1 of the exponent, so both tails keep their relative
// precision, and a shape near 0 (where (1 + ξz)^(-1/ξ) tends to exp(-z))
// loses nothing. Means and variances use Γ(1 + t) through the series of
// log Γ(1 + t) for small t, so a Weibull with a large shape or a GEV with a
// shape near 0 has an accurate variance (the textbook Γ(1 + 2t) - Γ(1 + t)²
// cancels).

// ---------------------------------------------------------------------------
// Γ(1 + t) for small t

// ζ(s) for integer s >= 2 by Borwein's alternating-series algorithm
// (error below 1e-18)
@(private)
_zeta_int :: proc(s: int) -> f64 {
	N :: 26
	e: [N + 1]f64
	e[0] = 1
	for i in 1 ..= N {
		fi := f64(i)
		e[i] = e[i - 1] * (f64(N) + fi - 1) * (f64(N) - fi + 1) * 4 / ((2 * fi - 1) * (2 * fi))
	}
	// d_n - d_k = e[k+1] + ... + e[N], summed from the small end
	tail: [N + 1]f64
	for k := N - 1; k >= 0; k -= 1 {tail[k] = tail[k + 1] + e[k + 1]}
	d_n := tail[0] + e[0]
	eta := 0.0
	for k := N - 1; k >= 0; k -= 1 {
		t := tail[k] / math.pow(f64(k + 1), f64(s))
		eta += t if k % 2 == 0 else -t
	}
	eta /= d_n
	return eta / (1 - math.pow(2, f64(1 - s)))
}

// log Γ(1 + x), x > -1: the series -γx + Σ (-1)^n ζ(n) x^n / n for
// |x| <= 1/2, so the value keeps its relative precision near x = 0
@(private)
_lgamma1p :: proc(x: f64) -> f64 {
	if abs(x) > 0.5 {return log_gamma(1 + x)}
	sum := 0.0
	xn := x
	for n in 2 ..= 80 {
		xn *= x
		t := _zeta_int(n) * xn / f64(n)
		if n % 2 == 1 {t = -t}
		sum += t
		if abs(t) <= 1e-17 * abs(sum) {break}
	}
	return sum - EULER_GAMMA * x
}

// log Γ(1 + 2t) - 2 log Γ(1 + t), whose linear terms cancel: the series
// Σ (-1)^n ζ(n) (2^n - 2) t^n / n for |2t| <= 1/2
@(private)
_lgamma1p_2diff :: proc(t: f64) -> f64 {
	if abs(2 * t) > 0.5 {return _lgamma1p(2 * t) - 2 * _lgamma1p(t)}
	sum := 0.0
	tn := t
	for n in 2 ..= 80 {
		tn *= t
		c := math.pow(2, f64(n)) - 2
		term := _zeta_int(n) * c * tn / f64(n)
		if n % 2 == 1 {term = -term}
		sum += term
		if abs(term) <= 1e-17 * abs(sum) {break}
	}
	return sum
}

// Γ(1 + 2t) - Γ(1 + t)², the variance of the standardized Weibull (t = 1/k)
// and the GEV (t = -ξ)
@(private)
_gamma_var :: proc(t: f64) -> f64 {
	return math.exp(2 * _lgamma1p(t)) * expm1(_lgamma1p_2diff(t))
}

// ---------------------------------------------------------------------------
// Weibull

// The Weibull distribution with `shape` k > 0 and `scale` λ > 0:
// cdf 1 - exp(-(x/λ)^k) for x >= 0 (scipy's weibull_min with c = shape,
// R's weibull(shape, scale)). Shape 1 is the exponential distribution.
Weibull :: struct {
	shape, scale: f64,
}

@(private)
_weibull_ok :: #force_inline proc(d: Weibull) -> bool {
	return d.shape > 0 && d.scale > 0 && !math.is_inf(d.shape) && !math.is_inf(d.scale)
}

// log(x / scale) with the rounding of the division corrected (an fma
// residual), so a large power of x / scale keeps its precision
@(private)
_log_ratio :: proc(x, scale: f64) -> f64 {
	z := x / scale
	if math.is_inf(z) || z == 0 {return math.ln(z)}
	r := intrinsics.fused_mul_add(-z, scale, x)
	return math.ln(z) + r / x
}

// (x / scale)^k and log(x / scale), for x > 0
@(private)
_weibull_y :: proc(d: Weibull, x: f64) -> (y, lz: f64) {
	z := x / d.scale
	y = math.pow(z, d.shape)
	if math.is_inf(z) || z == 0 {return y, math.ln(z)}
	delta := intrinsics.fused_mul_add(-z, d.scale, x) / x
	if !math.is_inf(y) {y += y * d.shape * delta}
	return y, math.ln(z) + delta
}

weibull_pdf :: proc(d: Weibull, x: f64) -> f64 {
	if !_weibull_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < 0 {return 0}
	if x == 0 {
		if d.shape < 1 {return math.inf_f64(1)}
		return 1 / d.scale if d.shape == 1 else 0
	}
	return math.exp(weibull_logpdf(d, x))
}

weibull_logpdf :: proc(d: Weibull, x: f64) -> f64 {
	if !_weibull_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return math.ln(weibull_pdf(d, x))}
	y, lz := _weibull_y(d, x)
	return math.ln(d.shape / d.scale) + (d.shape - 1) * lz - y
}

weibull_cdf :: proc(d: Weibull, x: f64) -> f64 {
	if !_weibull_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 0}
	y, _ := _weibull_y(d, x)
	return -expm1(-y)
}

weibull_sf :: proc(d: Weibull, x: f64) -> f64 {
	if !_weibull_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= 0 {return 1}
	y, _ := _weibull_y(d, x)
	return math.exp(-y)
}

weibull_ppf :: proc(d: Weibull, p: f64) -> f64 {
	if !_weibull_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.scale * math.pow(-math.log1p(-p), 1 / d.shape)
}

weibull_isf :: proc(d: Weibull, q: f64) -> f64 {
	if !_weibull_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.scale * math.pow(-math.ln(q), 1 / d.shape)
}

weibull_mean :: proc(d: Weibull) -> f64 {
	if !_weibull_ok(d) {return math.nan_f64()}
	return d.scale * math.exp(_lgamma1p(1 / d.shape))
}

weibull_variance :: proc(d: Weibull) -> f64 {
	if !_weibull_ok(d) {return math.nan_f64()}
	return d.scale * d.scale * _gamma_var(1 / d.shape)
}

weibull_random :: proc(d: Weibull) -> f64 {
	if !_weibull_ok(d) {return math.nan_f64()}
	return d.scale * math.pow(-math.ln(_u_open()), 1 / d.shape)
}

weibull_sample :: proc(d: Weibull, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, weibull_random, allocator)
}

// ---------------------------------------------------------------------------
// Generalized extreme value

// The generalized extreme value distribution of maxima with `shape` ξ,
// location `loc` and scale `scale` > 0: cdf exp(-(1 + ξz)^(-1/ξ)),
// z = (x - loc) / scale, on 1 + ξz > 0; shape 0 is the Gumbel distribution,
// ξ > 0 the heavy-tailed Fréchet type (bounded below at loc - scale/ξ), ξ < 0
// the Weibull type (bounded above at loc - scale/ξ). The sign convention is
// R's (evd, extRemes) and the usual one in extreme value theory; scipy's
// genextreme uses c = -ξ.
Gen_Extreme :: struct {
	shape, loc, scale: f64,
}

@(private)
_gev_ok :: #force_inline proc(d: Gen_Extreme) -> bool {
	return _ls_ok(d.loc, d.scale) && !math.is_nan(d.shape) && !math.is_inf(d.shape)
}

// log(1 + ξz) for the standardized z = (x - loc) / scale, with the rounding
// of z corrected, so it keeps its precision when 1 + ξz is tiny (next to the
// finite end of the support) as well as when ξz is. w = 1 + ξz; w <= 0 is
// outside the support.
@(private)
_log1p_xi_z :: proc(shape, x, loc, scale: f64) -> (l, w: f64) {
	z, dz := _std_z(x, loc, scale)
	w = intrinsics.fused_mul_add(shape, z, 1) + shape * dz
	if w <= 0 || math.is_inf(w) {return math.ln(max(w, 0)), w}
	if w < 0.5 {return math.ln(w), w}
	return math.log1p(intrinsics.fused_mul_add(shape, z, shape * dz)), w
}

// Where x lies: -1 below the support, +1 above it, 0 inside, with
// log t = -log(1 + ξz)/ξ (-z for ξ = 0), where the cdf is exp(-t). `edge` is set
// on the finite end of the support itself.
@(private)
_gev_log_t :: proc(d: Gen_Extreme, x: f64) -> (log_t: f64, side: int, edge: bool) {
	if d.shape == 0 {
		z, dz := _std_z(x, d.loc, d.scale)
		return -(z + dz), 0, false
	}
	l, w := _log1p_xi_z(d.shape, x, d.loc, d.scale)
	if w < 0 {return 0, -1 if d.shape > 0 else 1, false}
	if w == 0 {return 0, -1 if d.shape > 0 else 1, true}
	return -l / d.shape, 0, false
}

gen_extreme_pdf :: proc(d: Gen_Extreme, x: f64) -> f64 {
	if !_gev_ok(d) || math.is_nan(x) {return math.nan_f64()}
	return math.exp(gen_extreme_logpdf(d, x))
}

gen_extreme_logpdf :: proc(d: Gen_Extreme, x: f64) -> f64 {
	if !_gev_ok(d) || math.is_nan(x) {return math.nan_f64()}
	lt, side, edge := _gev_log_t(d, x)
	if edge && d.shape < 0 {
		// t = 0 at the upper end: density t^(ξ+1) e^(-t) / scale
		a := d.shape + 1
		if a < 0 {return math.inf_f64(1)}
		if a == 0 {return -math.ln(d.scale)}
		return math.inf_f64(-1)
	}
	if side != 0 || edge {return math.inf_f64(-1)}
	return (d.shape + 1) * lt - math.exp(lt) - math.ln(d.scale)
}

gen_extreme_cdf :: proc(d: Gen_Extreme, x: f64) -> f64 {
	if !_gev_ok(d) || math.is_nan(x) {return math.nan_f64()}
	lt, side, edge := _gev_log_t(d, x)
	if edge || side != 0 {return 0 if (side < 0) else 1}
	return math.exp(-math.exp(lt))
}

gen_extreme_sf :: proc(d: Gen_Extreme, x: f64) -> f64 {
	if !_gev_ok(d) || math.is_nan(x) {return math.nan_f64()}
	lt, side, edge := _gev_log_t(d, x)
	if edge || side != 0 {return 1 if (side < 0) else 0}
	return -expm1(-math.exp(lt))
}

// the standardized quantile at y = -log p: (y^(-ξ) - 1) / ξ
@(private)
_gev_std_q :: proc(shape, y: f64) -> f64 {
	if shape == 0 {return -math.ln(y)}
	return expm1(-shape * math.ln(y)) / shape
}

gen_extreme_ppf :: proc(d: Gen_Extreme, p: f64) -> f64 {
	if !_gev_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.loc + d.scale * _gev_std_q(d.shape, -math.ln(p))
}

gen_extreme_isf :: proc(d: Gen_Extreme, q: f64) -> f64 {
	if !_gev_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.loc + d.scale * _gev_std_q(d.shape, -math.log1p(-q))
}

// loc + scale (Γ(1 - ξ) - 1) / ξ; infinite for ξ >= 1
gen_extreme_mean :: proc(d: Gen_Extreme) -> f64 {
	if !_gev_ok(d) {return math.nan_f64()}
	if d.shape >= 1 {return math.inf_f64(1)}
	if abs(d.shape) < 1e-150 {return d.loc + d.scale * EULER_GAMMA}
	return d.loc + d.scale * expm1(_lgamma1p(-d.shape)) / d.shape
}

// scale² (Γ(1 - 2ξ) - Γ(1 - ξ)²) / ξ²; infinite for ξ >= 1/2
gen_extreme_variance :: proc(d: Gen_Extreme) -> f64 {
	if !_gev_ok(d) {return math.nan_f64()}
	if d.shape >= 0.5 {return math.inf_f64(1)}
	s2 := d.scale * d.scale
	if abs(d.shape) < 1e-150 {return s2 * math.PI * math.PI / 6}
	return s2 * _gamma_var(-d.shape) / (d.shape * d.shape)
}

gen_extreme_random :: proc(d: Gen_Extreme) -> f64 {
	if !_gev_ok(d) {return math.nan_f64()}
	return d.loc + d.scale * _gev_std_q(d.shape, -math.ln(_u_open()))
}

gen_extreme_sample :: proc(d: Gen_Extreme, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, gen_extreme_random, allocator)
}

// ---------------------------------------------------------------------------
// Pareto

// The Pareto distribution with `shape` α > 0 and `scale` x_m > 0:
// sf (x_m / x)^α for x >= x_m (scipy's pareto with b = shape,
// scale = scale)
Pareto :: struct {
	shape, scale: f64,
}

@(private)
_pareto_ok :: #force_inline proc(d: Pareto) -> bool {
	return d.shape > 0 && d.scale > 0 && !math.is_inf(d.shape) && !math.is_inf(d.scale)
}

pareto_pdf :: proc(d: Pareto, x: f64) -> f64 {
	if !_pareto_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < d.scale {return 0}
	return math.exp(pareto_logpdf(d, x))
}

pareto_logpdf :: proc(d: Pareto, x: f64) -> f64 {
	if !_pareto_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < d.scale {return math.inf_f64(-1)}
	return math.ln(d.shape / d.scale) - (d.shape + 1) * _log_ratio(x, d.scale)
}

pareto_cdf :: proc(d: Pareto, x: f64) -> f64 {
	if !_pareto_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= d.scale {return 0}
	return -expm1(-d.shape * _log_ratio(x, d.scale))
}

pareto_sf :: proc(d: Pareto, x: f64) -> f64 {
	if !_pareto_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= d.scale {return 1}
	return math.exp(-d.shape * _log_ratio(x, d.scale))
}

pareto_ppf :: proc(d: Pareto, p: f64) -> f64 {
	if !_pareto_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.scale * math.exp(-math.log1p(-p) / d.shape)
}

pareto_isf :: proc(d: Pareto, q: f64) -> f64 {
	if !_pareto_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.scale * math.exp(-math.ln(q) / d.shape)
}

// α x_m / (α - 1); infinite for α <= 1
pareto_mean :: proc(d: Pareto) -> f64 {
	if !_pareto_ok(d) {return math.nan_f64()}
	if d.shape <= 1 {return math.inf_f64(1)}
	return d.shape * d.scale / (d.shape - 1)
}

// α x_m² / ((α - 1)² (α - 2)); infinite for α <= 2
pareto_variance :: proc(d: Pareto) -> f64 {
	if !_pareto_ok(d) {return math.nan_f64()}
	if d.shape <= 2 {return math.inf_f64(1)}
	a1 := d.shape - 1
	return d.shape * d.scale * d.scale / (a1 * a1 * (d.shape - 2))
}

pareto_random :: proc(d: Pareto) -> f64 {
	if !_pareto_ok(d) {return math.nan_f64()}
	return d.scale * math.exp(-math.ln(_u_open()) / d.shape)
}

pareto_sample :: proc(d: Pareto, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, pareto_random, allocator)
}

// ---------------------------------------------------------------------------
// Generalized Pareto

// The generalized Pareto distribution with `shape` ξ, location `loc` and
// scale `scale` > 0: sf (1 + ξz)^(-1/ξ), z = (x - loc) / scale >= 0 (and
// z <= -1/ξ when ξ < 0); shape 0 is the exponential distribution. The
// distribution of exceedances over a high threshold (peaks over threshold).
// Same convention as scipy's genpareto (c = ξ) and R's evd.
Gen_Pareto :: struct {
	shape, loc, scale: f64,
}

@(private)
_gpd_ok :: #force_inline proc(d: Gen_Pareto) -> bool {
	return _ls_ok(d.loc, d.scale) && !math.is_nan(d.shape) && !math.is_inf(d.shape)
}

// log sf = -log(1 + ξz)/ξ and log(1 + ξz); side -1 below loc, +1 above the
// upper end (ξ < 0), `edge` on the upper end itself
@(private)
_gpd_log_sf :: proc(d: Gen_Pareto, x: f64) -> (log_sf, l: f64, side: int, edge: bool) {
	if x < d.loc {return 0, 0, -1, false}
	if d.shape == 0 {
		z, dz := _std_z(x, d.loc, d.scale)
		return -(z + dz), 0, 0, false
	}
	w: f64
	l, w = _log1p_xi_z(d.shape, x, d.loc, d.scale)
	if w < 0 {return 0, 0, 1, false}
	if w == 0 {return 0, 0, 1, true}
	return -l / d.shape, l, 0, false
}

gen_pareto_pdf :: proc(d: Gen_Pareto, x: f64) -> f64 {
	if !_gpd_ok(d) || math.is_nan(x) {return math.nan_f64()}
	return math.exp(gen_pareto_logpdf(d, x))
}

gen_pareto_logpdf :: proc(d: Gen_Pareto, x: f64) -> f64 {
	if !_gpd_ok(d) || math.is_nan(x) {return math.nan_f64()}
	ls, l, side, edge := _gpd_log_sf(d, x)
	if edge {
		// (1 + ξz)^(-1/ξ - 1) at 1 + ξz = 0
		c := -1 / d.shape - 1
		if c < 0 {return math.inf_f64(1)}
		if c == 0 {return -math.ln(d.scale)}
		return math.inf_f64(-1)
	}
	if side != 0 {return math.inf_f64(-1)}
	// (1 + ξz)^(-1/ξ - 1) = sf · (1 + ξz)^-1
	return ls - l - math.ln(d.scale)
}

gen_pareto_cdf :: proc(d: Gen_Pareto, x: f64) -> f64 {
	if !_gpd_ok(d) || math.is_nan(x) {return math.nan_f64()}
	ls, _, side, edge := _gpd_log_sf(d, x)
	if edge || side > 0 {return 1}
	if side < 0 {return 0}
	return -expm1(ls)
}

gen_pareto_sf :: proc(d: Gen_Pareto, x: f64) -> f64 {
	if !_gpd_ok(d) || math.is_nan(x) {return math.nan_f64()}
	ls, _, side, edge := _gpd_log_sf(d, x)
	if edge || side > 0 {return 0}
	if side < 0 {return 1}
	return math.exp(ls)
}

// the standardized quantile at log q = log sf: (q^(-ξ) - 1) / ξ
@(private)
_gpd_std_q :: proc(shape, log_q: f64) -> f64 {
	if shape == 0 {return -log_q}
	return expm1(-shape * log_q) / shape
}

gen_pareto_ppf :: proc(d: Gen_Pareto, p: f64) -> f64 {
	if !_gpd_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.loc + d.scale * _gpd_std_q(d.shape, math.log1p(-p))
}

gen_pareto_isf :: proc(d: Gen_Pareto, q: f64) -> f64 {
	if !_gpd_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.loc + d.scale * _gpd_std_q(d.shape, math.ln(q))
}

// loc + scale / (1 - ξ); infinite for ξ >= 1
gen_pareto_mean :: proc(d: Gen_Pareto) -> f64 {
	if !_gpd_ok(d) {return math.nan_f64()}
	if d.shape >= 1 {return math.inf_f64(1)}
	return d.loc + d.scale / (1 - d.shape)
}

// scale² / ((1 - ξ)² (1 - 2ξ)); infinite for ξ >= 1/2
gen_pareto_variance :: proc(d: Gen_Pareto) -> f64 {
	if !_gpd_ok(d) {return math.nan_f64()}
	if d.shape >= 0.5 {return math.inf_f64(1)}
	a := 1 - d.shape
	return d.scale * d.scale / (a * a * (1 - 2 * d.shape))
}

gen_pareto_random :: proc(d: Gen_Pareto) -> f64 {
	if !_gpd_ok(d) {return math.nan_f64()}
	return d.loc + d.scale * _gpd_std_q(d.shape, math.ln(_u_open()))
}

gen_pareto_sample :: proc(d: Gen_Pareto, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, gen_pareto_random, allocator)
}
