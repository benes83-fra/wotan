package stats

import "base:intrinsics"
import "core:math"
import "core:math/rand"

// Location-scale distributions with closed forms: Uniform, Cauchy, Laplace,
// Logistic and Gumbel. The procedures follow the other continuous
// distributions (<name>_pdf, _logpdf, _cdf, _sf, _ppf, _isf, _mean,
// _variance, _random, _sample, and the groups in stats.odin). Each tail is
// computed from its own formula (log1p, expm1, atan2), so sf and isf keep
// their relative precision in the upper tail and cdf and ppf in the lower.

@(private)
_ls_ok :: #force_inline proc(loc, scale: f64) -> bool {
	return scale > 0 && !math.is_inf(scale) && !math.is_nan(loc) && !math.is_inf(loc)
}

@(private)
_p_bad :: #force_inline proc(p: f64) -> bool {
	return math.is_nan(p) || p < 0 || p > 1
}

// z = (x - loc) / scale as z + dz, dz the rounding error of the subtraction
// and the division (two-sum and an fma residual), for the distributions whose
// tails amplify it (exp(-z), (1 + ξz)^(-1/ξ) and (x / scale)^k)
@(private)
_std_z :: proc(x, loc, scale: f64) -> (z, dz: f64) {
	s := x - loc
	bb := s - x
	e := (x - (s - bb)) + (-loc - bb)
	z = s / scale
	if math.is_inf(s) || math.is_inf(z) || math.is_nan(e) {return z, 0}
	r := intrinsics.fused_mul_add(-z, scale, s)
	return z, (r + e) / scale
}

// a uniform draw in the open interval (0, 1)
@(private)
_u_open :: proc() -> f64 {
	for {
		u := rand.float64()
		if u > 0 {return u}
	}
}

// ---------------------------------------------------------------------------
// Uniform

// The continuous uniform distribution on [low, high], low < high (scipy's
// uniform with loc = low, scale = high - low; R's unif(min, max))
Uniform :: struct {
	low, high: f64,
}

@(private)
_unif_ok :: #force_inline proc(d: Uniform) -> bool {
	return(
		d.low < d.high &&
		!math.is_inf(d.low) &&
		!math.is_inf(d.high) &&
		!math.is_inf(d.high - d.low) \
	)
}

uniform_pdf :: proc(d: Uniform, x: f64) -> f64 {
	if !_unif_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < d.low || x > d.high {return 0}
	return 1 / (d.high - d.low)
}

uniform_logpdf :: proc(d: Uniform, x: f64) -> f64 {
	if !_unif_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x < d.low || x > d.high {return math.inf_f64(-1)}
	return -math.ln(d.high - d.low)
}

uniform_cdf :: proc(d: Uniform, x: f64) -> f64 {
	if !_unif_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= d.low {return 0}
	if x >= d.high {return 1}
	return (x - d.low) / (d.high - d.low)
}

uniform_sf :: proc(d: Uniform, x: f64) -> f64 {
	if !_unif_ok(d) || math.is_nan(x) {return math.nan_f64()}
	if x <= d.low {return 1}
	if x >= d.high {return 0}
	return (d.high - x) / (d.high - d.low)
}

uniform_ppf :: proc(d: Uniform, p: f64) -> f64 {
	if !_unif_ok(d) || _p_bad(p) {return math.nan_f64()}
	return d.low + p * (d.high - d.low)
}

uniform_isf :: proc(d: Uniform, q: f64) -> f64 {
	if !_unif_ok(d) || _p_bad(q) {return math.nan_f64()}
	return d.high - q * (d.high - d.low)
}

uniform_mean :: proc(d: Uniform) -> f64 {
	return 0.5 * d.low + 0.5 * d.high if _unif_ok(d) else math.nan_f64()
}

uniform_variance :: proc(d: Uniform) -> f64 {
	w := d.high - d.low
	return w * w / 12 if _unif_ok(d) else math.nan_f64()
}

uniform_random :: proc(d: Uniform) -> f64 {
	if !_unif_ok(d) {return math.nan_f64()}
	return d.low + rand.float64() * (d.high - d.low)
}

uniform_sample :: proc(d: Uniform, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, uniform_random, allocator)
}

// ---------------------------------------------------------------------------
// Cauchy

// The Cauchy distribution with location `loc` and scale `scale` > 0 (the
// t distribution with one degree of freedom when loc = 0, scale = 1). Its
// mean and variance do not exist: both give NaN, as in scipy.
Cauchy :: struct {
	loc, scale: f64,
}

cauchy_pdf :: proc(d: Cauchy, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	z := (x - d.loc) / d.scale
	return 1 / (math.PI * d.scale * (1 + z * z))
}

cauchy_logpdf :: proc(d: Cauchy, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	z := abs((x - d.loc) / d.scale)
	// log(1 + z²) without overflowing z²
	l := math.log1p(z * z) if z < 1e150 else 2 * math.ln(z)
	return -math.ln(math.PI * d.scale) - l
}

// atan2(1, -z) / π is the lower tail without the cancellation of
// 1/2 + atan(z)/π for large negative z
cauchy_cdf :: proc(d: Cauchy, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return math.atan2(1, -(x - d.loc) / d.scale) / math.PI
}

cauchy_sf :: proc(d: Cauchy, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return math.atan2(1, (x - d.loc) / d.scale) / math.PI
}

// the standard Cauchy quantile: -cot(πp) in the tails, tan(π(p - 1/2)) in
// the middle (p - 1/2 is exact there)
@(private)
_cauchy_std_ppf :: proc(p: f64) -> f64 {
	if p == 0 {return math.inf_f64(-1)}
	if p == 1 {return math.inf_f64(1)}
	if p < 0.25 {return -1 / math.tan(math.PI * p)}
	if p > 0.75 {return 1 / math.tan(math.PI * (1 - p))}
	return math.tan(math.PI * (p - 0.5))
}

cauchy_ppf :: proc(d: Cauchy, p: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(p) {return math.nan_f64()}
	return d.loc + d.scale * _cauchy_std_ppf(p)
}

cauchy_isf :: proc(d: Cauchy, q: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(q) {return math.nan_f64()}
	return d.loc - d.scale * _cauchy_std_ppf(q)
}

cauchy_mean :: proc(d: Cauchy) -> f64 {return math.nan_f64()}
cauchy_variance :: proc(d: Cauchy) -> f64 {return math.nan_f64()}

cauchy_random :: proc(d: Cauchy) -> f64 {
	if !_ls_ok(d.loc, d.scale) {return math.nan_f64()}
	return d.loc + d.scale * _cauchy_std_ppf(_u_open())
}

cauchy_sample :: proc(d: Cauchy, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, cauchy_random, allocator)
}

// ---------------------------------------------------------------------------
// Laplace

// The Laplace (double exponential) distribution with location `loc` and
// scale `scale` > 0: density exp(-|x - loc| / scale) / (2 scale)
Laplace :: struct {
	loc, scale: f64,
}

laplace_pdf :: proc(d: Laplace, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return math.exp(-abs(x - d.loc) / d.scale) / (2 * d.scale)
}

laplace_logpdf :: proc(d: Laplace, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return -abs(x - d.loc) / d.scale - math.ln(2 * d.scale)
}

laplace_cdf :: proc(d: Laplace, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	z := (x - d.loc) / d.scale
	if z <= 0 {return 0.5 * math.exp(z)}
	return 1 - 0.5 * math.exp(-z)
}

laplace_sf :: proc(d: Laplace, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	z := (x - d.loc) / d.scale
	if z >= 0 {return 0.5 * math.exp(-z)}
	return 1 - 0.5 * math.exp(z)
}

// the standard Laplace quantile; 1 - p is exact for p >= 1/2
@(private)
_laplace_std_ppf :: proc(p: f64) -> f64 {
	if p <= 0.5 {return math.ln(2 * p)}
	return -math.ln(2 * (1 - p))
}

laplace_ppf :: proc(d: Laplace, p: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(p) {return math.nan_f64()}
	return d.loc + d.scale * _laplace_std_ppf(p)
}

laplace_isf :: proc(d: Laplace, q: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(q) {return math.nan_f64()}
	return d.loc - d.scale * _laplace_std_ppf(q)
}

laplace_mean :: proc(d: Laplace) -> f64 {
	return d.loc if _ls_ok(d.loc, d.scale) else math.nan_f64()
}

laplace_variance :: proc(d: Laplace) -> f64 {
	return 2 * d.scale * d.scale if _ls_ok(d.loc, d.scale) else math.nan_f64()
}

laplace_random :: proc(d: Laplace) -> f64 {
	if !_ls_ok(d.loc, d.scale) {return math.nan_f64()}
	return d.loc + d.scale * _laplace_std_ppf(_u_open())
}

laplace_sample :: proc(d: Laplace, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, laplace_random, allocator)
}

// ---------------------------------------------------------------------------
// Logistic

// The logistic distribution with location `loc` and scale `scale` > 0:
// cdf 1 / (1 + exp(-(x - loc) / scale))
Logistic :: struct {
	loc, scale: f64,
}

logistic_pdf :: proc(d: Logistic, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	e := math.exp(-abs(x - d.loc) / d.scale)
	return e / (d.scale * (1 + e) * (1 + e))
}

logistic_logpdf :: proc(d: Logistic, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	a := abs(x - d.loc) / d.scale
	return -a - 2 * math.log1p(math.exp(-a)) - math.ln(d.scale)
}

logistic_cdf :: proc(d: Logistic, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return 1 / (1 + math.exp(-(x - d.loc) / d.scale))
}

logistic_sf :: proc(d: Logistic, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return 1 / (1 + math.exp((x - d.loc) / d.scale))
}

// the standard logistic quantile log(p / (1 - p)): log p - log1p(-p) in the
// tails; near p = 1/2, where those two cancel, log1p of the exact ratio
// (2p - 1) / (1 - p) or (1 - 2p) / p
@(private)
_logistic_std_ppf :: proc(p: f64) -> f64 {
	if p == 0 {return math.inf_f64(-1)}
	if p == 1 {return math.inf_f64(1)}
	if p < 0.25 || p > 0.75 {return math.ln(p) - math.log1p(-p)}
	if p >= 0.5 {return math.log1p((2 * p - 1) / (1 - p))}
	return -math.log1p((1 - 2 * p) / p)
}

logistic_ppf :: proc(d: Logistic, p: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(p) {return math.nan_f64()}
	return d.loc + d.scale * _logistic_std_ppf(p)
}

logistic_isf :: proc(d: Logistic, q: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(q) {return math.nan_f64()}
	return d.loc - d.scale * _logistic_std_ppf(q)
}

logistic_mean :: proc(d: Logistic) -> f64 {
	return d.loc if _ls_ok(d.loc, d.scale) else math.nan_f64()
}

logistic_variance :: proc(d: Logistic) -> f64 {
	if !_ls_ok(d.loc, d.scale) {return math.nan_f64()}
	return math.PI * math.PI / 3 * d.scale * d.scale
}

logistic_random :: proc(d: Logistic) -> f64 {
	if !_ls_ok(d.loc, d.scale) {return math.nan_f64()}
	return d.loc + d.scale * _logistic_std_ppf(_u_open())
}

logistic_sample :: proc(d: Logistic, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, logistic_random, allocator)
}

// ---------------------------------------------------------------------------
// Gumbel

@(private)
EULER_GAMMA :: 0.57721566490153286060651209008240243

// The Gumbel (type I extreme value) distribution of maxima with location
// `loc` and scale `scale` > 0: cdf exp(-exp(-(x - loc) / scale)) (scipy's
// gumbel_r). For minima negate the data. It is the generalized extreme
// value distribution with shape 0.
Gumbel :: struct {
	loc, scale: f64,
}

gumbel_pdf :: proc(d: Gumbel, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	return math.exp(gumbel_logpdf(d, x))
}

// exp(-z) with the rounding of z corrected
@(private)
_gumbel_t :: proc(d: Gumbel, x: f64) -> (t, z: f64) {
	dz: f64
	z, dz = _std_z(x, d.loc, d.scale)
	e := math.exp(-z)
	if dz == 0 || math.is_inf(e) {return e, z}
	return e - e * dz, z + dz
}

gumbel_logpdf :: proc(d: Gumbel, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	t, z := _gumbel_t(d, x)
	return -z - t - math.ln(d.scale)
}

gumbel_cdf :: proc(d: Gumbel, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	t, _ := _gumbel_t(d, x)
	return math.exp(-t)
}

gumbel_sf :: proc(d: Gumbel, x: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || math.is_nan(x) {return math.nan_f64()}
	t, _ := _gumbel_t(d, x)
	return -expm1(-t)
}

gumbel_ppf :: proc(d: Gumbel, p: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(p) {return math.nan_f64()}
	return d.loc - d.scale * math.ln(-math.ln(p))
}

gumbel_isf :: proc(d: Gumbel, q: f64) -> f64 {
	if !_ls_ok(d.loc, d.scale) || _p_bad(q) {return math.nan_f64()}
	return d.loc - d.scale * math.ln(-math.log1p(-q))
}

gumbel_mean :: proc(d: Gumbel) -> f64 {
	return d.loc + EULER_GAMMA * d.scale if _ls_ok(d.loc, d.scale) else math.nan_f64()
}

gumbel_variance :: proc(d: Gumbel) -> f64 {
	if !_ls_ok(d.loc, d.scale) {return math.nan_f64()}
	return math.PI * math.PI / 6 * d.scale * d.scale
}

gumbel_random :: proc(d: Gumbel) -> f64 {
	if !_ls_ok(d.loc, d.scale) {return math.nan_f64()}
	return d.loc - d.scale * math.ln(-math.ln(_u_open()))
}

gumbel_sample :: proc(d: Gumbel, n: int, allocator := context.allocator) -> []f64 {
	return _sample_f(n, d, gumbel_random, allocator)
}
