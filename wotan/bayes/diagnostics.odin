package bayes

import w "../core"
import ft "../fft"
import st "../stats"
import "core:math"
import "core:slice"

// Convergence diagnostics for Markov chain Monte Carlo: did the chains
// mix, and how precise are the estimates from their draws? The methods of
// Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021), as in R's
// posterior package and ArviZ:
//
// - rhat: the rank-normalized split R-hat, the larger of the R-hats of the
//   rank-normalized draws (the bulk) and of their distances from the
//   median (the tails). Near 1 when the chains agree; above 1.01 is a
//   warning sign.
// - ess_bulk, ess_tail: effective sample sizes of the rank-normalized
//   draws and of the 5% and 95% quantiles. Aim for at least 100 per chain.
// - ess_mean, ess_sd, ess_quantile and the Monte Carlo standard errors
//   mcse_mean, mcse_sd, mcse_quantile of those estimates.
//
// The draws are chains[c][i]: chain c, iteration i, all chains of the same
// length (at least 4). Every chain is split in half first (the middle draw
// of an odd length is left out), so a trend within a chain shows up as
// disagreement between its halves. Effective sample sizes use Geyer's
// initial monotone sequence on autocovariances computed by FFT. Results are
// NaN for invalid input: a NaN or infinite draw, chains of unequal length,
// fewer than 4 draws, and for rhat fewer than 2 chains.
//
// Conventions follow ArviZ 0.14, with two choices of R's posterior package:
// the tails' R-hat folds around the median of all draws (ArviZ's rhat uses
// the median of the split chains, which differs only for odd lengths), and
// ess_sd is the smaller of the effective sample sizes of x and of
// (x - mean)² (ArviZ squares x without centring, which for a parameter far
// from 0 just repeats ess_mean).

// The diagnostics of one parameter's chains
Chain_Summary :: struct {
	draws:     Draws_Summary, // mean, sd, median, intervals of all draws together
	mcse_mean: f64,
	mcse_sd:   f64,
	ess_bulk:  f64,
	ess_tail:  f64,
	rhat:      f64, // NaN for a single chain
}

// The summary of draws and the diagnostics, as R's
// posterior::summarise_draws and ArviZ's summary; ok = false for invalid
// chains (a single chain is valid; its rhat is NaN) or prob outside (0, 1)
summarize_chains :: proc(chains: [][]f64, prob := 0.95) -> (s: Chain_Summary, ok: bool) {
	m, _ := _chain_dims(chains)
	if m == 0 {return {}, false}
	w.TEMP_GUARD()
	all := _pooled(chains, context.temp_allocator)
	s.draws = summarize_draws(all, prob) or_return
	s.mcse_mean = mcse_mean(chains)
	s.mcse_sd = mcse_sd(chains)
	s.ess_bulk = ess_bulk(chains)
	s.ess_tail = ess_tail(chains)
	s.rhat = rhat(chains) if m > 1 else math.nan_f64()
	return s, true
}

// The rank-normalized split R-hat: max(bulk, tail)
rhat :: proc(chains: [][]f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m < 2 {return math.nan_f64()}
	w.TEMP_GUARD()
	sp, rows := _split(chains, context.temp_allocator)
	z := _z_scale(sp, context.temp_allocator)
	bulk := _rhat_rows(z, rows)
	all := _pooled(chains, context.temp_allocator)
	slice.sort(all)
	med := st.quantile_sorted(all, 0.5)
	folded := make([]f64, len(sp), context.temp_allocator)
	for v, i in sp {folded[i] = abs(v - med)}
	tail := _rhat_rows(_z_scale(folded, context.temp_allocator), rows)
	return max(bulk, tail)
}

// The classical potential scale reduction factor of Gelman and Rubin, on
// split chains by default (the R-hat of Gelman et al.'s Bayesian Data
// Analysis, 3rd ed.), without rank normalization
rhat_basic :: proc(chains: [][]f64, split := true) -> f64 {
	m, _ := _chain_dims(chains)
	if m < 2 {return math.nan_f64()}
	w.TEMP_GUARD()
	if split {
		sp, rows := _split(chains, context.temp_allocator)
		return _rhat_rows(sp, rows)
	}
	all := _pooled(chains, context.temp_allocator)
	return _rhat_rows(all, m)
}

// The effective sample size of the rank-normalized split chains
ess_bulk :: proc(chains: [][]f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 {return math.nan_f64()}
	w.TEMP_GUARD()
	sp, rows := _split(chains, context.temp_allocator)
	return _ess_rows(_z_scale(sp, context.temp_allocator), rows)
}

// The smaller effective sample size of the prob and 1 - prob quantiles
ess_tail :: proc(chains: [][]f64, prob := 0.05) -> f64 {
	return min(ess_quantile(chains, prob), ess_quantile(chains, 1 - prob))
}

// The effective sample size of the prob quantile: of the indicator
// x <= q, q the quantile of all draws (R's type 7)
ess_quantile :: proc(chains: [][]f64, prob: f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 || !(prob >= 0 && prob <= 1) {return math.nan_f64()}
	w.TEMP_GUARD()
	all := _pooled(chains, context.temp_allocator)
	slice.sort(all)
	q := st.quantile_sorted(all, prob)
	sp, rows := _split(chains, context.temp_allocator)
	for &v in sp {v = 1 if v <= q else 0}
	return _ess_rows(sp, rows)
}

// The effective sample size of the mean: of the split chains
ess_mean :: proc(chains: [][]f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 {return math.nan_f64()}
	w.TEMP_GUARD()
	sp, rows := _split(chains, context.temp_allocator)
	return _ess_rows(sp, rows)
}

// The effective sample size of the standard deviation: the smaller of
// ess_mean and the effective sample size of (x - mean)²
ess_sd :: proc(chains: [][]f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 {return math.nan_f64()}
	w.TEMP_GUARD()
	sp, rows := _split(chains, context.temp_allocator)
	e1 := _ess_rows(sp, rows)
	mean := _mean_all(chains)
	sp2, _ := _split(chains, context.temp_allocator)
	for &v in sp2 {v = (v - mean) * (v - mean)}
	return min(e1, _ess_rows(sp2, rows))
}

// The Monte Carlo standard error of the mean: sd / sqrt(ess_mean)
mcse_mean :: proc(chains: [][]f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 {return math.nan_f64()}
	return _sd_all(chains) / math.sqrt(ess_mean(chains))
}

// The Monte Carlo standard error of the standard deviation:
// sd sqrt(e (1 - 1/E)^(E - 1) - 1), E = ess_sd
mcse_sd :: proc(chains: [][]f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 {return math.nan_f64()}
	e := ess_sd(chains)
	// e (1 - 1/E)^(E-1) - 1 without the cancellation of its two terms
	return _sd_all(chains) * math.sqrt(st.expm1(1 + (e - 1) * math.log1p(-1 / e)))
}

// The Monte Carlo standard error of the prob quantile: half the distance
// between the sorted draws at the 15.9% and 84.1% points of a
// Beta(E prob + 1, E (1 - prob) + 1), E = ess_quantile
mcse_quantile :: proc(chains: [][]f64, prob: f64) -> f64 {
	m, _ := _chain_dims(chains)
	if m == 0 || !(prob >= 0 && prob <= 1) {return math.nan_f64()}
	e := ess_quantile(chains, prob)
	if math.is_nan(e) {return math.nan_f64()}
	b := st.Beta{e * prob + 1, e * (1 - prob) + 1}
	w.TEMP_GUARD()
	all := _pooled(chains, context.temp_allocator)
	slice.sort(all)
	size := f64(len(all))
	lo := st.ppf(b, 0.1586553) * size - 1
	hi := st.ppf(b, 0.8413447) * size - 1
	th1 := all[int(math.floor(max(lo, 0)))]
	th2 := all[int(math.ceil(min(hi, size - 1)))]
	return (th2 - th1) / 2
}

// The autocovariances of x at lags 0 .. n-1, Σ (x_i - x̄)(x_{i+k} - x̄) / n
// (the biased estimate Geyer recommends), by FFT; nil for fewer than 1
// value
autocovariance :: proc(x: []f64, allocator := context.allocator) -> []f64 {
	n := len(x)
	if n == 0 {return nil}
	out := make([]f64, n, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	_autocov(x, out)
	return out
}

// ---------------------------------------------------------------------------
// internals

// the number of chains and their common length; (0, 0) when invalid
@(private = "file")
_chain_dims :: proc(chains: [][]f64) -> (m, n: int) {
	if len(chains) == 0 {return 0, 0}
	n = len(chains[0])
	if n < 4 {return 0, 0}
	for c in chains {
		if len(c) != n {return 0, 0}
		for v in c {if math.is_nan(v) || math.is_inf(v) {return 0, 0}}
	}
	return len(chains), n
}

@(private = "file")
_pooled :: proc(chains: [][]f64, allocator := context.allocator) -> []f64 {
	n := len(chains[0])
	all := make([]f64, len(chains) * n, allocator)
	for c, i in chains {copy(all[i * n:], c)}
	return all
}

@(private = "file")
_mean_all :: proc(chains: [][]f64) -> f64 {
	s, k := 0.0, 0
	for c in chains {for v in c {s += v; k += 1}}
	return s / f64(k)
}

@(private = "file")
_sd_all :: proc(chains: [][]f64) -> f64 {
	mean := _mean_all(chains)
	s, k := 0.0, 0
	for c in chains {for v in c {s += (v - mean) * (v - mean); k += 1}}
	return math.sqrt(s / f64(k - 1))
}

// the split chains as rows of one block: each chain's first and last
// floor(n/2) draws
@(private = "file")
_split :: proc(chains: [][]f64, allocator := context.allocator) -> (block: []f64, rows: int) {
	n := len(chains[0])
	h := n / 2
	rows = 2 * len(chains)
	block = make([]f64, rows * h, allocator)
	for c, i in chains {
		copy(block[2 * i * h:], c[:h])
		copy(block[(2 * i + 1) * h:], c[n - h:])
	}
	return block, rows
}

// normal quantiles of the average ranks of all values, Blom's offset:
// Φ⁻¹((r - 3/8) / (S + 1/4))
@(private = "file")
_z_scale :: proc(x: []f64, allocator := context.allocator) -> []f64 {
	s := len(x)
	idx := make([]int, s, context.temp_allocator)
	for &v, i in idx {v = i}
	_sort_index(x, idx)
	z := make([]f64, s, allocator)
	i := 0
	for i < s {
		j := i
		for j + 1 < s && x[idx[j + 1]] == x[idx[i]] {j += 1}
		r := 0.5 * f64(i + j) + 1 // average rank of positions i..j (1-based)
		v := st.normal_ppf(st.STANDARD_NORMAL, (r - 0.375) / (f64(s) + 0.25))
		for k in i ..= j {z[idx[k]] = v}
		i = j + 1
	}
	return z
}

@(private = "file")
_sort_index :: proc(x: []f64, idx: []int) {
	Ctx :: struct {
		x: []f64,
	}
	c := Ctx{x}
	context.user_ptr = &c
	slice.sort_by(idx, proc(a, b: int) -> bool {
		c := (^Ctx)(context.user_ptr)
		return c.x[a] < c.x[b]
	})
}

// the R-hat of rows of equal length (ArviZ's _rhat): sqrt((B/W + n - 1) / n)
@(private = "file")
_rhat_rows :: proc(x: []f64, rows: int) -> f64 {
	n := len(x) / rows
	means := make([]f64, rows, context.temp_allocator)
	within := 0.0
	for r in 0 ..< rows {
		row := x[r * n:(r + 1) * n]
		mu := 0.0
		for v in row {mu += v}
		mu /= f64(n)
		ss := 0.0
		for v in row {ss += (v - mu) * (v - mu)}
		means[r] = mu
		within += ss / f64(n - 1)
	}
	within /= f64(rows)
	between := f64(n) * _var1(means)
	return math.sqrt((between / within + f64(n) - 1) / f64(n))
}

// the variance with divisor k - 1
@(private = "file")
_var1 :: proc(x: []f64) -> f64 {
	mu := 0.0
	for v in x {mu += v}
	mu /= f64(len(x))
	s := 0.0
	for v in x {s += (v - mu) * (v - mu)}
	return s / f64(len(x) - 1)
}

// the biased autocovariances of x into out (len(x) values), by FFT on a
// buffer of at least twice the length
@(private = "file")
_autocov :: proc(x: []f64, out: []f64) {
	n := len(x)
	mu := 0.0
	for v in x {mu += v}
	mu /= f64(n)
	size := ft.next_fast_len(2 * n)
	buf := make([]f64, size, context.temp_allocator)
	for v, i in x {buf[i] = v - mu}
	f := ft.rfft(buf, context.temp_allocator)
	for &c in f {c = complex(real(c) * real(c) + imag(c) * imag(c), 0)}
	ac := ft.irfft(f, size, context.temp_allocator)
	for i in 0 ..< n {out[i] = ac[i] / f64(n)}
}

// the effective sample size of rows of equal length (ArviZ's _ess):
// Geyer's initial positive and monotone sequences on the averaged
// autocorrelations, the improved estimate of the last pair, and a floor of
// 1 / log10(S) on the autocorrelation time
@(private = "file")
_ess_rows :: proc(x: []f64, rows: int) -> f64 {
	n := len(x) / rows // at least 2: the chains have at least 4 draws
	lo, hi := slice.min(x), slice.max(x)
	if hi - lo < 1e-15 {return f64(len(x))} 	// constant draws
	acov := make([]f64, rows * n, context.temp_allocator)
	means := make([]f64, rows, context.temp_allocator)
	for r in 0 ..< rows {
		row := x[r * n:(r + 1) * n]
		_autocov(row, acov[r * n:(r + 1) * n])
		mu := 0.0
		for v in row {mu += v}
		means[r] = mu / f64(n)
	}
	mean_acov :: proc(acov: []f64, rows, n, t: int) -> f64 {
		s := 0.0
		for r in 0 ..< rows {s += acov[r * n + t]}
		return s / f64(rows)
	}
	fn := f64(n)
	mean_var := mean_acov(acov, rows, n, 0) * fn / (fn - 1)
	var_plus := mean_var * (fn - 1) / fn
	if rows > 1 {var_plus += _var1(means)}
	rho := make([]f64, n, context.temp_allocator)
	rho_even := 1.0
	rho[0] = rho_even
	rho_odd := 1 - (mean_var - mean_acov(acov, rows, n, 1)) / var_plus
	rho[1] = rho_odd
	// Geyer's initial positive sequence
	t := 1
	for t < n - 3 && rho_even + rho_odd > 0 {
		rho_even = 1 - (mean_var - mean_acov(acov, rows, n, t + 1)) / var_plus
		rho_odd = 1 - (mean_var - mean_acov(acov, rows, n, t + 2)) / var_plus
		if rho_even + rho_odd >= 0 {
			rho[t + 1] = rho_even
			rho[t + 2] = rho_odd
		}
		t += 2
	}
	max_t := t - 2
	if rho_even > 0 {rho[max_t + 1] = rho_even} 	// the improved estimate
	// Geyer's initial monotone sequence
	t = 1
	for t <= max_t - 2 {
		if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t] {
			rho[t + 1] = (rho[t - 1] + rho[t]) / 2
			rho[t + 2] = rho[t + 1]
		}
		t += 2
	}
	for v in rho {if math.is_nan(v) {return math.nan_f64()}}
	total := f64(rows * n)
	tau := -1.0
	for i in 0 ..= max_t {tau += 2 * rho[i]}
	if max_t + 1 < n {tau += rho[max_t + 1]}
	tau = max(tau, 1 / math.log10(total))
	return total / tau
}
