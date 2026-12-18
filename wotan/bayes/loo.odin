package bayes

import w "../core"
import st "../stats"
import "core:math"
import "core:mem"
import "core:slice"

// Pareto-smoothed importance sampling, leave-one-out cross-validation and
// WAIC (Vehtari, Gelman and Gabry 2017; Vehtari, Simpson, Gelman, Yao and
// Gabry 2024), as in R's loo package.
//
// - psis smooths the largest importance ratios by a generalized Pareto fit
//   (Zhang and Stephens' estimate with a weakly informative prior) and
//   reports the fitted shape k̂: below the threshold min(1 - 1/log10(S),
//   0.7) the importance-sampling estimate is reliable.
// - loo estimates the expected log predictive density of each observation
//   left out of the fit from one posterior sample: elpd_loo = Σ log Σ_s
//   w_is p(y_i | θ_s), with w_i the smoothed weights 1/p(y_i | θ_s).
// - waic is the widely applicable information criterion: the log pointwise
//   predictive density minus the posterior variances of the log likelihood.
//
// The log likelihood is a matrix of draws by observations, row-major:
// log_lik[s * n_obs + i] = log p(y_i | θ_s). From a Sample_Result, the
// draws come chain by chain, which loo_relative_eff uses.

Psis_Result :: struct {
	log_weights: []f64, // normalized: Σ exp = 1
	k_hat:       f64, // the Pareto shape; +Inf when the tail could not be fitted
	ess:         f64, // r_eff / Σ w², the effective sample size of the weights
	tail_length: int,
}

// Pareto-smoothed importance sampling of log importance ratios (the log
// target minus the log proposal density at each draw). r_eff is the
// relative efficiency of the draws (ESS / S; 1 for independent draws). The
// tail is the M = ceil(min(S/5, 3 sqrt(S / r_eff))) largest ratios; with
// fewer than 5 no fit is made (k̂ = +Inf). Free log_weights with delete.
psis :: proc(
	log_ratios: []f64,
	r_eff := 1.0,
	allocator := context.allocator,
) -> (
	res: Psis_Result,
	ok: bool,
) {
	s := len(log_ratios)
	if s < 2 || !(r_eff > 0) {return {}, false}
	for v in log_ratios {if math.is_nan(v) || math.is_inf(v, 1) {return {}, false}}
	res.log_weights = make([]f64, s, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	res.k_hat, res.tail_length = _psis_smooth(log_ratios, r_eff, res.log_weights)
	sq := 0.0
	for v in res.log_weights {sq += math.exp(2 * v)}
	res.ess = r_eff / sq
	return res, true
}

// the threshold of k̂ above which importance sampling is unreliable for S
// draws: min(1 - 1/log10(S), 0.7)
pareto_k_threshold :: proc(s: int) -> f64 {
	return min(1 - 1 / math.log10(f64(s)), 0.7)
}

Loo_Result :: struct {
	elpd:        f64, // Σ elpd_i
	se:          f64, // sqrt(n var(elpd_i))
	p:           f64, // the effective number of parameters: lpd - elpd
	ic:          f64, // -2 elpd (LOOIC or WAIC on the deviance scale)
	pointwise:   []f64, // elpd_i
	k_hat:       []f64, // loo: the Pareto shape per observation (nil for waic)
	n_obs:       int,
	n_draws:     int,
	k_threshold: f64, // loo: min(1 - 1/log10(S), 0.7)
	n_flagged:   int, // loo: observations with k̂ above the threshold; waic: with a log likelihood variance above 0.4
	mm_steps:    []int, // loo_moment_match: the maps kept per observation (0: not moved); nil otherwise
	allocator:   mem.Allocator,
}

loo_destroy :: proc(r: ^Loo_Result) {
	delete(r.pointwise, r.allocator)
	delete(r.k_hat, r.allocator)
	delete(r.mm_steps, r.allocator)
	r^ = {}
}

// PSIS leave-one-out cross-validation. r_eff: one relative efficiency per
// observation (nil = 1 each; see loo_relative_eff). ok = false for
// mismatched sizes, fewer than 2 draws, or a NaN or +Inf log likelihood.
loo :: proc(
	log_lik: []f64,
	n_obs: int,
	r_eff: []f64 = nil,
	allocator := context.allocator,
) -> (
	res: Loo_Result,
	ok: bool,
) {
	s := _ll_dims(log_lik, n_obs) or_return
	if r_eff != nil && len(r_eff) != n_obs {return {}, false}
	res = Loo_Result {
		pointwise   = make([]f64, n_obs, allocator),
		k_hat       = make([]f64, n_obs, allocator),
		n_obs       = n_obs,
		n_draws     = s,
		k_threshold = pareto_k_threshold(s),
		allocator   = allocator,
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	col := make([]f64, s, context.temp_allocator)
	neg := make([]f64, s, context.temp_allocator)
	lw := make([]f64, s, context.temp_allocator)
	lpd := 0.0
	for i in 0 ..< n_obs {
		for k in 0 ..< s {
			col[k] = log_lik[k * n_obs + i]
			neg[k] = -col[k]
		}
		k, _ := _psis_smooth(neg, r_eff[i] if r_eff != nil else 1, lw)
		res.k_hat[i] = k
		if !(k <= res.k_threshold) {res.n_flagged += 1}
		for &v, kk in lw {v += col[kk]}
		res.pointwise[i] = _lse(lw)
		lpd += _lse(col) - math.ln(f64(s))
	}
	_ic_totals(&res, lpd)
	return res, true
}

// WAIC: elpd_i = log mean_s p(y_i | θ_s) - var_s log p(y_i | θ_s) (the
// variance with divisor S - 1). ok as for loo.
waic :: proc(
	log_lik: []f64,
	n_obs: int,
	allocator := context.allocator,
) -> (
	res: Loo_Result,
	ok: bool,
) {
	s := _ll_dims(log_lik, n_obs) or_return
	res = Loo_Result {
		pointwise = make([]f64, n_obs, allocator),
		n_obs     = n_obs,
		n_draws   = s,
		allocator = allocator,
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	col := make([]f64, s, context.temp_allocator)
	lpd := 0.0
	for i in 0 ..< n_obs {
		for k in 0 ..< s {col[k] = log_lik[k * n_obs + i]}
		lpd_i := _lse(col) - math.ln(f64(s))
		mu := 0.0
		for v in col {mu += v}
		mu /= f64(s)
		vs := 0.0
		for v in col {vs += (v - mu) * (v - mu)}
		vs /= f64(s - 1)
		if vs > 0.4 {res.n_flagged += 1}
		res.pointwise[i] = lpd_i - vs
		lpd += lpd_i
	}
	_ic_totals(&res, lpd)
	return res, true
}

// The difference of two models' elpd (a - b) and its standard error
// sqrt(n var(elpd_a,i - elpd_b,i)), from their pointwise values; ok = false
// unless both cover the same observations
loo_compare :: proc(a, b: Loo_Result) -> (diff, se: f64, ok: bool) {
	n := len(a.pointwise)
	if n < 2 || len(b.pointwise) != n {return 0, 0, false}
	d := make([]f64, n, context.temp_allocator)
	defer delete(d, context.temp_allocator)
	for v, i in a.pointwise {
		d[i] = v - b.pointwise[i]
		diff += d[i]
	}
	return diff, math.sqrt(f64(n) * _var_n1(d)), true
}

// The relative efficiency of each observation's likelihood draws, for loo:
// ess_mean of exp(log p(y_i | θ_s)) over the chains, divided by S. The
// draws are chains consecutive blocks of S / chains draws each (as in a
// Sample_Result). Delete the result; nil when the sizes do not fit.
loo_relative_eff :: proc(
	log_lik: []f64,
	n_obs: int,
	chains: int,
	allocator := context.allocator,
) -> []f64 {
	s, ok := _ll_dims(log_lik, n_obs)
	if !ok || chains < 1 || s % chains != 0 || s / chains < 4 {return nil}
	out := make([]f64, n_obs, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	m := s / chains
	ch := make([][]f64, chains, context.temp_allocator)
	for c in 0 ..< chains {ch[c] = make([]f64, m, context.temp_allocator)}
	for i in 0 ..< n_obs {
		mx := math.inf_f64(-1)
		for k in 0 ..< s {mx = max(mx, log_lik[k * n_obs + i])}
		for c in 0 ..< chains {for j in 0 ..< m {ch[c][j] = math.exp(log_lik[(c * m + j) * n_obs + i] - mx)}}
		out[i] = ess_mean(ch) / f64(s)
	}
	return out
}

// ---------------------------------------------------------------------------
// internals

@(private)
_ll_dims :: proc(log_lik: []f64, n_obs: int) -> (s: int, ok: bool) {
	if n_obs < 1 || len(log_lik) % n_obs != 0 {return 0, false}
	s = len(log_lik) / n_obs
	if s < 2 {return 0, false}
	for v in log_lik {if math.is_nan(v) || math.is_inf(v, 1) {return 0, false}}
	return s, true
}

@(private)
_ic_totals :: proc(r: ^Loo_Result, lpd: f64) {
	r.elpd = 0
	for v in r.pointwise {r.elpd += v}
	r.se = math.sqrt(f64(r.n_obs) * _var_n1(r.pointwise)) if r.n_obs > 1 else math.nan_f64()
	r.p = lpd - r.elpd
	r.ic = -2 * r.elpd
}

@(private = "file")
_var_n1 :: proc(x: []f64) -> f64 {
	mu := 0.0
	for v in x {mu += v}
	mu /= f64(len(x))
	s := 0.0
	for v in x {s += (v - mu) * (v - mu)}
	return s / f64(len(x) - 1)
}

@(private)
_lse :: proc(x: []f64) -> f64 {
	mx := slice.max(x)
	if math.is_inf(mx, -1) {return mx}
	s := 0.0
	for v in x {s += math.exp(v - mx)}
	return mx + math.ln(s)
}

// R loo's do_psis_i: the normalized smoothed log weights into lw; returns
// k̂ and the tail length
@(private)
_psis_smooth :: proc(lr: []f64, r_eff: f64, lw: []f64) -> (k: f64, tail_len: int) {
	s := len(lr)
	mx := slice.max(lr)
	for v, i in lr {lw[i] = v - mx}
	k = math.inf_f64(1)
	tail_len = int(math.ceil(min(0.2 * f64(s), 3 * math.sqrt(f64(s) / r_eff))))
	tail_len = min(tail_len, s - 1)
	if tail_len >= 5 {
		order := make([]int, s, context.temp_allocator)
		defer delete(order, context.temp_allocator)
		for &v, i in order {v = i}
		Ctx :: struct {
			x: []f64,
		}
		c := Ctx{lw}
		context.user_ptr = &c
		slice.sort_by(order, proc(a, b: int) -> bool {
			c := (^Ctx)(context.user_ptr)
			return c.x[a] < c.x[b]
		})
		tail := order[s - tail_len:]
		lo, hi := lw[tail[0]], lw[tail[tail_len - 1]]
		if abs(hi - lo) >= 2.220446049250313e-16 / 100 {
			cutoff := lw[order[s - tail_len - 1]]
			ec := math.exp(cutoff)
			x := make([]f64, tail_len, context.temp_allocator)
			defer delete(x, context.temp_allocator)
			for idx, j in tail {x[j] = math.exp(lw[idx]) - ec}
			sigma: f64
			k, sigma = _gpdfit(x)
			if !math.is_inf(k) {
				for idx, j in tail {
					p := (f64(j) + 0.5) / f64(tail_len)
					lw[idx] = math.ln(_qgpd(p, k, sigma) + ec)
				}
			}
		}
	}
	for &v in lw {if v > 0 {v = 0}}
	t := _lse(lw)
	for &v in lw {v -= t}
	return k, tail_len
}

// Zhang and Stephens' (2009) estimate of a generalized Pareto distribution
// for sorted exceedances x, with loo's weakly informative prior on k
// (k n / (n + 10) + 10 · 0.5 / (n + 10)); k = +Inf when it fails
@(private = "file")
_gpdfit :: proc(x: []f64) -> (k, sigma: f64) {
	n := len(x)
	prior := 3.0
	m := 30 + int(math.floor(math.sqrt(f64(n))))
	xstar := x[int(math.floor(f64(n) / 4 + 0.5)) - 1]
	theta := make([]f64, m, context.temp_allocator)
	lth := make([]f64, m, context.temp_allocator)
	defer delete(theta, context.temp_allocator)
	defer delete(lth, context.temp_allocator)
	for j in 0 ..< m {
		theta[j] = 1 / x[n - 1] + (1 - math.sqrt(f64(m) / (f64(j + 1) - 0.5))) / prior / xstar
		a := -theta[j]
		kk := 0.0
		for v in x {kk += math.log1p(a * v)}
		kk /= f64(n)
		lth[j] = f64(n) * (math.ln(a / kk) - kk - 1)
	}
	t := _lse(lth)
	th := 0.0
	for j in 0 ..< m {th += theta[j] * math.exp(lth[j] - t)}
	k = 0
	for v in x {k += math.log1p(-th * v)}
	k /= f64(n)
	sigma = -k / th
	k = k * f64(n) / f64(n + 10) + 10 * 0.5 / f64(n + 10)
	if math.is_nan(k) {k = math.inf_f64(1)}
	return k, sigma
}

// the generalized Pareto quantile sigma ((1 - p)^-k - 1) / k
@(private = "file")
_qgpd :: proc(p, k, sigma: f64) -> f64 {
	if abs(k) < 2.220446049250313e-16 {return -sigma * math.log1p(-p)}
	return sigma * st.expm1(-k * math.log1p(-p)) / k
}
