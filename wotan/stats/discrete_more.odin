package stats

import "core:math"

// More discrete distributions: Geometric, Hypergeometric and Beta_Binomial,
// with the procedures of the other discrete ones (<name>_pmf, _logpmf, _cdf,
// _sf, _ppf, _isf, _mean, _variance, _random, _sample, and the groups in
// stats.odin). As there, cdf and sf take any real k (rounded down), ppf(p)
// is the smallest k with cdf(k) >= p and isf(q) the smallest k with
// sf(k) <= q; ppf(0) is one below the smallest value.

// ---------------------------------------------------------------------------
// Geometric

// The number of trials up to and including the first success, each trial a
// success with probability `p` (0 < p <= 1), so the values are 1, 2, ...
// (scipy's geom). For the number of failures before the first success use
// Negative_Binomial{1, p} or subtract 1.
Geometric :: struct {
	p: f64,
}

@(private)
_geom_ok :: #force_inline proc(d: Geometric) -> bool {
	return d.p > 0 && d.p <= 1
}

geometric_pmf :: proc(d: Geometric, k: f64) -> f64 {
	return math.exp(geometric_logpmf(d, k))
}

geometric_logpmf :: proc(d: Geometric, k: f64) -> f64 {
	if !_geom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	if k != math.floor(k) || k < 1 || math.is_inf(k) {return math.inf_f64(-1)}
	if d.p == 1 {return 0 if k == 1 else math.inf_f64(-1)}
	return (k - 1) * math.log1p(-d.p) + math.ln(d.p)
}

// P(X <= k) = 1 - (1 - p)^k
geometric_cdf :: proc(d: Geometric, k: f64) -> f64 {
	if !_geom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	k := math.floor(k)
	if k < 1 {return 0}
	if d.p == 1 || math.is_inf(k) {return 1}
	return -expm1(k * math.log1p(-d.p))
}

// P(X > k) = (1 - p)^k
geometric_sf :: proc(d: Geometric, k: f64) -> f64 {
	if !_geom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	k := math.floor(k)
	if k < 1 {return 1}
	if d.p == 1 || math.is_inf(k) {return 0}
	return math.exp(k * math.log1p(-d.p))
}

geometric_ppf :: proc(d: Geometric, p: f64) -> f64 {
	if !_geom_ok(d) || _p_bad(p) {return math.nan_f64()}
	if p == 0 {return 0}
	if d.p == 1 {return 1}
	if p == 1 {return math.inf_f64(1)}
	// the closed form, then a step either way against the rounding (above 2^53
	// steps of 1 no longer change k)
	k := max(1, math.ceil(math.log1p(-p) / math.log1p(-d.p)))
	if k >= 1 << 53 {return k}
	for k > 1 && geometric_cdf(d, k - 1) >= p {k -= 1}
	for geometric_cdf(d, k) < p {k += 1}
	return k
}

geometric_isf :: proc(d: Geometric, q: f64) -> f64 {
	if !_geom_ok(d) || _p_bad(q) {return math.nan_f64()}
	if q == 1 {return 0}
	if d.p == 1 {return 1}
	if q == 0 {return math.inf_f64(1)}
	k := max(1, math.ceil(math.ln(q) / math.log1p(-d.p)))
	if k >= 1 << 53 {return k}
	for k > 1 && geometric_sf(d, k - 1) <= q {k -= 1}
	for geometric_sf(d, k) > q {k += 1}
	return k
}

geometric_mean :: proc(d: Geometric) -> f64 {
	return 1 / d.p if _geom_ok(d) else math.nan_f64()
}

geometric_variance :: proc(d: Geometric) -> f64 {
	return (1 - d.p) / (d.p * d.p) if _geom_ok(d) else math.nan_f64()
}

geometric_random :: proc(d: Geometric) -> int {
	if !_geom_ok(d) {return -1}
	if d.p == 1 {return 1}
	return int(max(1, math.ceil(math.ln(_u_open()) / math.log1p(-d.p))))
}

geometric_sample :: proc(d: Geometric, n: int, allocator := context.allocator) -> []int {
	return _sample_i(n, d, geometric_random, allocator)
}

// ---------------------------------------------------------------------------
// Hypergeometric

// The number of successes in `draws` draws without replacement from a
// population of `population` items of which `successes` are successes
// (scipy's hypergeom(M = population, n = successes, N = draws); R's
// dhyper(x, m = successes, n = population - successes, k = draws)). The
// values run from max(0, draws - (population - successes)) to
// min(draws, successes). Probabilities as R computes them: the pmf from
// Loader's binomial terms, each tail summed directly from its own end.
Hypergeometric :: struct {
	population, successes, draws: int,
}

@(private)
_hypergeom_ok :: #force_inline proc(d: Hypergeometric) -> bool {
	return(
		d.population >= 0 &&
		d.successes >= 0 &&
		d.successes <= d.population &&
		d.draws >= 0 &&
		d.draws <= d.population \
	)
}

@(private)
_hypergeom_h :: #force_inline proc(d: Hypergeometric) -> _Hyper {
	return _Hyper{f64(d.successes), f64(d.population - d.successes), f64(d.draws)}
}

// the smallest and largest possible values
@(private)
_hypergeom_range :: proc(d: Hypergeometric) -> (lo, hi: f64) {
	return f64(max(0, d.draws - (d.population - d.successes))), f64(min(d.draws, d.successes))
}

hypergeometric_pmf :: proc(d: Hypergeometric, k: f64) -> f64 {
	return math.exp(hypergeometric_logpmf(d, k))
}

hypergeometric_logpmf :: proc(d: Hypergeometric, k: f64) -> f64 {
	if !_hypergeom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	lo, hi := _hypergeom_range(d)
	if k != math.floor(k) || k < lo || k > hi {return math.inf_f64(-1)}
	if lo == hi {return 0}
	return _hyper_logpmf(_hypergeom_h(d), k)
}

hypergeometric_cdf :: proc(d: Hypergeometric, k: f64) -> f64 {
	if !_hypergeom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	lo, hi := _hypergeom_range(d)
	k := math.floor(k)
	if k < lo {return 0}
	if k >= hi {return 1}
	return _hyper_cdf(_hypergeom_h(d), k)
}

hypergeometric_sf :: proc(d: Hypergeometric, k: f64) -> f64 {
	if !_hypergeom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	lo, hi := _hypergeom_range(d)
	k := math.floor(k)
	if k < lo {return 1}
	if k >= hi {return 0}
	return _hyper_sf(_hypergeom_h(d), k)
}

hypergeometric_ppf :: proc(d: Hypergeometric, p: f64) -> f64 {
	if !_hypergeom_ok(d) || _p_bad(p) {return math.nan_f64()}
	lo, hi := _hypergeom_range(d)
	if p == 0 {return lo - 1}
	if p == 1 {return hi}
	dd := d
	t := Disc_Target{&dd, p}
	fn :: proc(data: rawptr, k: f64) -> bool {
		t := (^Disc_Target)(data)
		return hypergeometric_cdf((^Hypergeometric)(t.d)^, k) >= t.target
	}
	g := clamp(_cf_guess(hypergeometric_mean(d), hypergeometric_variance(d), p), lo, hi)
	return _discrete_search(fn, &t, g, lo, hi)
}

hypergeometric_isf :: proc(d: Hypergeometric, q: f64) -> f64 {
	if !_hypergeom_ok(d) || _p_bad(q) {return math.nan_f64()}
	lo, hi := _hypergeom_range(d)
	if q == 1 {return lo - 1}
	if q == 0 {return hi}
	dd := d
	t := Disc_Target{&dd, q}
	fn :: proc(data: rawptr, k: f64) -> bool {
		t := (^Disc_Target)(data)
		return hypergeometric_sf((^Hypergeometric)(t.d)^, k) <= t.target
	}
	g := clamp(_cf_guess(hypergeometric_mean(d), hypergeometric_variance(d), 1 - q), lo, hi)
	return _discrete_search(fn, &t, g, lo, hi)
}

hypergeometric_mean :: proc(d: Hypergeometric) -> f64 {
	if !_hypergeom_ok(d) {return math.nan_f64()}
	if d.population == 0 {return 0}
	return f64(d.draws) * f64(d.successes) / f64(d.population)
}

// n (K/N) (1 - K/N) (N - n) / (N - 1)
hypergeometric_variance :: proc(d: Hypergeometric) -> f64 {
	if !_hypergeom_ok(d) {return math.nan_f64()}
	if d.population <= 1 {return 0}
	N := f64(d.population)
	return(
		f64(d.draws) *
		(f64(d.successes) / N) *
		(f64(d.population - d.successes) / N) *
		(f64(d.population - d.draws) / (N - 1)) \
	)
}

// by inversion: the quantile of a uniform draw
hypergeometric_random :: proc(d: Hypergeometric) -> int {
	if !_hypergeom_ok(d) {return -1}
	return int(hypergeometric_ppf(d, _u_open()))
}

hypergeometric_sample :: proc(d: Hypergeometric, n: int, allocator := context.allocator) -> []int {
	return _sample_i(n, d, hypergeometric_random, allocator)
}

// ---------------------------------------------------------------------------
// Beta-binomial

// The number of successes in `n` trials whose success probability is itself
// drawn from Beta{a, b} (a, b > 0): the posterior predictive of a binomial
// count under a beta prior (scipy's betabinom(n, a, b)). Probabilities
// from log B terms as scipy, each tail summed directly from its own end.
Beta_Binomial :: struct {
	n:    int,
	a, b: f64,
}

@(private)
_betabinom_ok :: #force_inline proc(d: Beta_Binomial) -> bool {
	return d.n >= 0 && d.a > 0 && d.b > 0 && !math.is_inf(d.a) && !math.is_inf(d.b)
}

beta_binomial_pmf :: proc(d: Beta_Binomial, k: f64) -> f64 {
	return math.exp(beta_binomial_logpmf(d, k))
}

// log C(n, k) + log B(k + a, n - k + b) - log B(a, b), with
// log C(n, k) = -log(n + 1) - log B(n - k + 1, k + 1)
beta_binomial_logpmf :: proc(d: Beta_Binomial, k: f64) -> f64 {
	if !_betabinom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	n := f64(d.n)
	if k != math.floor(k) || k < 0 || k > n {return math.inf_f64(-1)}
	return(
		-math.ln(n + 1) -
		log_beta(n - k + 1, k + 1) +
		log_beta(k + d.a, n - k + d.b) -
		log_beta(d.a, d.b) \
	)
}

beta_binomial_cdf :: proc(d: Beta_Binomial, k: f64) -> f64 {
	if !_betabinom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	k := math.floor(k)
	if k < 0 {return 0}
	if k >= f64(d.n) {return 1}
	s := 0.0
	for j in 0 ..= int(k) {s += beta_binomial_pmf(d, f64(j))}
	return min(s, 1)
}

beta_binomial_sf :: proc(d: Beta_Binomial, k: f64) -> f64 {
	if !_betabinom_ok(d) || math.is_nan(k) {return math.nan_f64()}
	k := math.floor(k)
	if k < 0 {return 1}
	if k >= f64(d.n) {return 0}
	s := 0.0
	for j := d.n; j > int(k); j -= 1 {s += beta_binomial_pmf(d, f64(j))}
	return min(s, 1)
}

beta_binomial_ppf :: proc(d: Beta_Binomial, p: f64) -> f64 {
	if !_betabinom_ok(d) || _p_bad(p) {return math.nan_f64()}
	if p == 0 {return -1}
	if p == 1 {return f64(d.n)}
	dd := d
	t := Disc_Target{&dd, p}
	fn :: proc(data: rawptr, k: f64) -> bool {
		t := (^Disc_Target)(data)
		return beta_binomial_cdf((^Beta_Binomial)(t.d)^, k) >= t.target
	}
	g := clamp(_cf_guess(beta_binomial_mean(d), beta_binomial_variance(d), p), 0, f64(d.n))
	return _discrete_search(fn, &t, g, 0, f64(d.n))
}

beta_binomial_isf :: proc(d: Beta_Binomial, q: f64) -> f64 {
	if !_betabinom_ok(d) || _p_bad(q) {return math.nan_f64()}
	if q == 1 {return -1}
	if q == 0 {return f64(d.n)}
	dd := d
	t := Disc_Target{&dd, q}
	fn :: proc(data: rawptr, k: f64) -> bool {
		t := (^Disc_Target)(data)
		return beta_binomial_sf((^Beta_Binomial)(t.d)^, k) <= t.target
	}
	g := clamp(_cf_guess(beta_binomial_mean(d), beta_binomial_variance(d), 1 - q), 0, f64(d.n))
	return _discrete_search(fn, &t, g, 0, f64(d.n))
}

beta_binomial_mean :: proc(d: Beta_Binomial) -> f64 {
	return f64(d.n) * d.a / (d.a + d.b) if _betabinom_ok(d) else math.nan_f64()
}

// n a b (a + b + n) / ((a + b)² (a + b + 1))
beta_binomial_variance :: proc(d: Beta_Binomial) -> f64 {
	if !_betabinom_ok(d) {return math.nan_f64()}
	s := d.a + d.b
	n := f64(d.n)
	return n * d.a * d.b * (s + n) / (s * s * (s + 1))
}

// a binomial count with a beta-distributed success probability
beta_binomial_random :: proc(d: Beta_Binomial) -> int {
	if !_betabinom_ok(d) {return -1}
	return binomial_random(Binomial{d.n, beta_random(Beta{d.a, d.b})})
}

beta_binomial_sample :: proc(d: Beta_Binomial, n: int, allocator := context.allocator) -> []int {
	return _sample_i(n, d, beta_binomial_random, allocator)
}
