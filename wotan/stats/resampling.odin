package stats

import w "../core"
import "../util"
import "core:math"
import "core:math/rand"
import "core:slice"

// Resampling: permutation tests and bootstrap confidence intervals for any
// statistic, after scipy.stats.permutation_test and scipy.stats.bootstrap.
//
// The statistic is a procedure of the samples (and an optional pointer to
// data of the caller's own). Random permutations and resamples are drawn in
// blocks of 256, each from its own generator seeded from
// context.random_generator, so a seeded generator gives the same result on
// every run, with or without `parallel`. Scratch memory comes from
// context.temp_allocator and is released before the procedures return; a
// statistic may use the temp allocator too.
//
// parallel = true evaluates the blocks on several threads. The statistic is
// then called from several threads at once, each with that thread's context
// (allocator, temp allocator): it must not change shared state, user_data
// included. The prebuilt tests (permutation_test_means, ..._paired,
// ..._correlation) always run in parallel.

// A statistic of one or more samples. user_data is passed through unchanged.
Statistic_Proc :: #type proc(samples: [][]f64, user_data: rawptr) -> f64

// What is exchangeable under the null hypothesis.
//   Independent: the observations between the samples (the samples come from
//                one distribution); scipy's "independent".
//   Paired:      the values within each observation across the samples, which
//                must have equal lengths (for one sample: the signs of the
//                values); scipy's "samples".
//   Pairings:    which observations of the samples belong together (no
//                association); scipy's "pairings".
Permutation_Type :: enum {
	Independent,
	Paired,
	Pairings,
}

Permutation_Result :: struct {
	statistic:         f64, // on the observed data
	p_value:           f64,
	exact:             bool, // true when every distinct permutation was evaluated
	n_resamples:       int, // permutations evaluated
	null_distribution: []f64, // only with keep_null; free with delete
}

// Exact when the number of distinct permutations is at most n_resamples.
// Pass max(int) to always enumerate them (scipy's n_resamples = np.inf).
PERMUTATION_ALL :: max(int)

// Permutation test of `statistic` on the samples.
//
// The null distribution is the statistic over every distinct permutation
// when there are at most n_resamples of them (an exact test), otherwise over
// n_resamples random permutations; the p-value is then (b + 1) / (R + 1),
// counting the observed arrangement. Greater is the share of the null
// distribution at or above the observed value, Less at or below, and
// Two_Sided twice the smaller of the two, capped at 1. Values within a
// relative 1e-14 (absolute 1e-14 near 0) of the observed one count as equal,
// as in scipy, so arrangements that give the same statistic up to rounding
// are not lost.
//
// Distinct permutations: Independent N! / (n_1! ... n_k!); Paired (k!)^n,
// 2^n for one sample; Pairings (n!)^(k - 1), keeping the first sample fixed
// (n! for one sample). scipy counts (n!)^k for Pairings: the same p-value
// but fewer exact tests.
//
// parallel = true evaluates random permutations on several threads (see
// the top of the file); exact enumerations run on the calling thread.
//
// ok = false: no sample, a sample with fewer than 2 values, a non-finite
// value, fewer than 2 samples for Independent, unequal lengths for Paired or
// Pairings, n_resamples < 1, or a nil statistic. A NaN observed statistic
// gives a NaN p-value.
permutation_test :: proc(
	samples: [][]f64,
	statistic: Statistic_Proc,
	user_data: rawptr = nil,
	type := Permutation_Type.Independent,
	alternative := Alternative.Two_Sided,
	n_resamples := 9999,
	keep_null := false,
	parallel := false,
	allocator := context.allocator,
) -> (
	res: Permutation_Result,
	ok: bool,
) {
	k := len(samples)
	if k == 0 || statistic == nil || n_resamples < 1 {return {}, false}
	if type == .Independent && k < 2 {return {}, false}
	for s in samples {
		if len(s) < 2 || !_all_finite(s) {return {}, false}
		if type != .Independent && len(s) != len(samples[0]) {return {}, false}
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	st := _Perm_State {
		samples   = samples,
		statistic = statistic,
		user_data = user_data,
	}
	st.work = make([][]f64, k, context.temp_allocator)
	for s, j in samples {st.work[j] = make([]f64, len(s), context.temp_allocator)}

	res.statistic = statistic(samples, user_data)
	st.observed = res.statistic
	st.tol = max(1e-14, abs(1e-14 * res.statistic))

	n_max := _perm_count(samples, type)
	res.exact = n_max <= f64(n_resamples)
	count := int(n_max) if res.exact else n_resamples
	if keep_null {
		st.keep = true
		st.null = make([dynamic]f64, 0, count, context.temp_allocator)
	}

	if res.exact {
		switch type {
		case .Independent:
			_perm_exact_independent(&st)
		case .Paired:
			_perm_exact_paired(&st)
		case .Pairings:
			_perm_exact_pairings(&st)
		}
	} else {
		_perm_random(&st, type, n_resamples, parallel)
	}
	res.n_resamples = st.n

	adj := 0.0 if res.exact else 1.0
	denom := f64(st.n) + adj
	p_less := (f64(st.n_less) + adj) / denom
	p_greater := (f64(st.n_greater) + adj) / denom
	switch alternative {
	case .Less:
		res.p_value = p_less
	case .Greater:
		res.p_value = p_greater
	case .Two_Sided:
		res.p_value = min(1, 2 * min(p_less, p_greater))
	}
	if math.is_nan(res.statistic) {res.p_value = math.nan_f64()}
	if keep_null {res.null_distribution = slice.clone(st.null[:], allocator)}
	return res, true
}

// Permutation test of mean(x) - mean(y) for two independent samples.
permutation_test_means :: proc(
	x, y: []f64,
	alternative := Alternative.Two_Sided,
	n_resamples := 9999,
) -> (
	res: Permutation_Result,
	ok: bool,
) {
	s := [2][]f64{x, y}
	return permutation_test(
		s[:],
		_stat_mean_difference,
		nil,
		.Independent,
		alternative,
		n_resamples,
		parallel = true,
	)
}

// Paired permutation test of the mean of x[i] - y[i]: the signs of the
// differences are exchangeable under the null.
permutation_test_paired :: proc(
	x, y: []f64,
	alternative := Alternative.Two_Sided,
	n_resamples := 9999,
) -> (
	res: Permutation_Result,
	ok: bool,
) {
	if len(x) != len(y) {return {}, false}
	w.TEMP_GUARD()
	d := make([]f64, len(x), context.temp_allocator)
	for i in 0 ..< len(x) {d[i] = x[i] - y[i]}
	s := [1][]f64{d}
	return permutation_test(
		s[:],
		_stat_mean,
		nil,
		.Paired,
		alternative,
		n_resamples,
		parallel = true,
	)
}

// Permutation test of Pearson's correlation of x and y: the pairings are
// exchangeable under the null.
permutation_test_correlation :: proc(
	x, y: []f64,
	alternative := Alternative.Two_Sided,
	n_resamples := 9999,
) -> (
	res: Permutation_Result,
	ok: bool,
) {
	s := [2][]f64{x, y}
	return permutation_test(
		s[:],
		_stat_pearson_r,
		nil,
		.Pairings,
		alternative,
		n_resamples,
		parallel = true,
	)
}

// ---------------------------------------------------------------------------
// Bootstrap

Bootstrap_Method :: enum {
	BCa, // bias-corrected and accelerated (Efron); the default, as in scipy
	Percentile,
	Basic, // reverse percentile: 2 θ̂ - the percentile interval
}

// How a resample is drawn from a sample of n values.
Bootstrap_Resample :: enum {
	IID, // n values with replacement (the default)
	Moving_Block, // Künsch's moving blocks: blocks of block_size consecutive values, each starting anywhere, until n are drawn
	Stationary, // Politis and Romano's stationary bootstrap: blocks of geometric length (mean block_size), wrapping around the end
}

Bootstrap_Result :: struct {
	statistic:              f64, // on the observed data
	ci_low, ci_high:        f64,
	standard_error:         f64, // standard deviation of the bootstrap distribution (n - 1)
	bootstrap_distribution: []f64, // only with keep_distribution; free with delete
}

// Bootstrap confidence interval of `statistic` (two-sided, at level
// `confidence`) from n_resamples resamples drawn with replacement, each
// sample on its own, or, with `paired`, the same observations of every
// sample (the samples must then have equal lengths).
//
// The percentile interval takes the alpha / 2 and 1 - alpha / 2 quantiles of
// the bootstrap distribution (linear interpolation, as numpy's percentile).
// BCa moves these levels by the bias correction z0 (the share of the
// distribution below the observed statistic, ties counting one half) and the
// acceleration a from the jackknife, summed over the samples. Resample
// statistics within a relative 1e-14 (absolute 1e-14 near 0) of the observed
// one count as ties, as in the permutation tests: a resample with the same
// values in another order may differ from it in the last bit. scipy counts
// only exact ties, so for small samples its bias correction can jump. The
// BCa interval is NaN when the whole distribution lies on one side of the
// observed statistic or the jackknife values are all equal (as in scipy).
//
// For dependent data, such as a time series, `resample` draws blocks of
// consecutive values instead (Moving_Block, Stationary), which keep the
// dependence within a block; block_size should exceed the range of the
// dependence. With `paired`, every sample takes the same blocks. BCa
// assumes independent observations, so blocks need Percentile or Basic.
//
// parallel = true draws and evaluates the resamples on several threads (see
// the top of the file).
//
// ok = false: no sample, a sample with fewer than 2 values, a non-finite
// value, unequal lengths with `paired`, n_resamples < 2, a confidence level
// outside (0, 1), a nil statistic, BCa with blocks, or a block_size below 1
// or (Moving_Block) above a sample's length.
bootstrap :: proc(
	samples: [][]f64,
	statistic: Statistic_Proc,
	user_data: rawptr = nil,
	confidence := 0.95,
	method := Bootstrap_Method.BCa,
	n_resamples := 9999,
	paired := false,
	keep_distribution := false,
	parallel := false,
	resample := Bootstrap_Resample.IID,
	block_size := 1,
	allocator := context.allocator,
) -> (
	res: Bootstrap_Result,
	ok: bool,
) {
	if !_bootstrap_valid(samples, statistic, confidence, paired) ||
	   n_resamples < 2 {return {}, false}
	if resample != .IID {
		if method == .BCa || block_size < 1 {return {}, false}
		for s in samples {if resample == .Moving_Block && block_size > len(s) {return {}, false}}
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	Job :: struct {
		samples:   [][]f64,
		statistic: Statistic_Proc,
		user_data: rawptr,
		paired:    bool,
		resample:  Bootstrap_Resample,
		block:     int,
		dist:      []f64,
		seeds:     []u64,
	}
	job := Job {
		samples   = samples,
		statistic = statistic,
		user_data = user_data,
		paired    = paired,
		resample  = resample,
		block     = block_size,
		dist      = make([]f64, n_resamples, context.temp_allocator),
		seeds     = _block_seeds(n_resamples),
	}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		w.TEMP_GUARD()
		samples := jb.samples
		k, n := len(samples), len(samples[0])
		work := make([][]f64, k, context.temp_allocator)
		longest := 0
		for s, j in samples {
			work[j] = make([]f64, len(s), context.temp_allocator)
			longest = max(longest, len(s))
		}
		idx := make([]int, longest, context.temp_allocator)
		for blk in begin ..< end {
			w.TEMP_GUARD()
			state := rand.create(jb.seeds[blk])
			context.random_generator = rand.default_random_generator(&state)
			for b in blk * _RNG_BLOCK ..< min(len(jb.dist), (blk + 1) * _RNG_BLOCK) {
				if jb.paired {
					_resample_indices(idx[:n], jb.resample, jb.block)
					for j in 0 ..< k {for i in 0 ..< n {work[j][i] = samples[j][idx[i]]}}
				} else {
					for s, j in samples {
						m := len(s)
						_resample_indices(idx[:m], jb.resample, jb.block)
						for i in 0 ..< m {work[j][i] = s[idx[i]]}
					}
				}
				jb.dist[b] = jb.statistic(work, jb.user_data)
			}
		}
	}
	tasks := 1
	if parallel {
		total := 0
		for s in samples {total += len(s)}
		tasks = _par_tasks(len(job.seeds), f64(_RNG_BLOCK) * 20 * f64(total))
	}
	util.parallel_for(len(job.seeds), &job, body, tasks)
	dist := job.dist
	res, _ = bootstrap_interval(samples, statistic, dist, user_data, confidence, method, paired)
	if keep_distribution {res.bootstrap_distribution = slice.clone(dist, allocator)}
	return res, true
}

// The bootstrap interval and standard error from a given bootstrap
// distribution of `statistic` (from an earlier run, or resamples drawn
// another way). The samples and statistic are needed for the observed value
// and, with BCa, the jackknife. ok = false as for `bootstrap`, or for fewer
// than 2 values in `distribution`.
bootstrap_interval :: proc(
	samples: [][]f64,
	statistic: Statistic_Proc,
	distribution: []f64,
	user_data: rawptr = nil,
	confidence := 0.95,
	method := Bootstrap_Method.BCa,
	paired := false,
) -> (
	res: Bootstrap_Result,
	ok: bool,
) {
	if !_bootstrap_valid(samples, statistic, confidence, paired) ||
	   len(distribution) < 2 {return {}, false}
	w.TEMP_GUARD()
	res.statistic = statistic(samples, user_data)
	alpha := (1 - confidence) / 2
	a1, a2 := alpha, 1 - alpha
	if method == .BCa {
		a1, a2 = _bca_levels(
			samples,
			statistic,
			user_data,
			distribution,
			res.statistic,
			alpha,
			paired,
		)
	}
	sorted := slice.clone(distribution, context.temp_allocator)
	has_nan := false
	for v in sorted {if math.is_nan(v) {has_nan = true}}
	if !has_nan {slice.sort(sorted)}
	res.ci_low = _np_percentile(sorted, a1, has_nan)
	res.ci_high = _np_percentile(sorted, a2, has_nan)
	if method == .Basic {
		res.ci_low, res.ci_high = 2 * res.statistic - res.ci_high, 2 * res.statistic - res.ci_low
	}
	_, v := _mean_var(distribution)
	res.standard_error = math.sqrt(v)
	return res, true
}

// ---------------------------------------------------------------------------
// internals: permutations

@(private)
_Perm_State :: struct {
	samples:              [][]f64,
	work:                 [][]f64,
	statistic:            Statistic_Proc,
	user_data:            rawptr,
	observed, tol:        f64,
	n, n_less, n_greater: int,
	keep:                 bool,
	null:                 [dynamic]f64,
	slots:                []f64, // random permutations: this block's part of the null distribution
}

// statistic of the current arrangement in st.work
@(private)
_perm_eval :: proc(st: ^_Perm_State) {
	v := st.statistic(st.work, st.user_data)
	st.n += 1
	if v <= st.observed + st.tol {st.n_less += 1}
	if v >= st.observed - st.tol {st.n_greater += 1}
	if st.keep {
		if st.slots != nil {st.slots[st.n - 1] = v} else {append(&st.null, v)}
	}
}

// r random permutations in blocks of _RNG_BLOCK, each block from its own
// generator (see the top of the file); with keep, the null distribution in
// st.null
@(private)
_perm_random :: proc(st: ^_Perm_State, type: Permutation_Type, r: int, parallel: bool) {
	Job :: struct {
		st:     ^_Perm_State,
		type:   Permutation_Type,
		seeds:  []u64,
		counts: [][3]int, // per block: evaluated, at or below, at or above
		null:   []f64,
		r:      int,
	}
	job := Job {
		st    = st,
		type  = type,
		seeds = _block_seeds(r),
		r     = r,
	}
	job.counts = make([][3]int, len(job.seeds), context.temp_allocator)
	if st.keep {job.null = make([]f64, r, context.temp_allocator)}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		w.TEMP_GUARD()
		local := jb.st^
		local.null = nil
		local.work = make([][]f64, len(local.samples), context.temp_allocator)
		for s, j in local.samples {local.work[j] = make([]f64, len(s), context.temp_allocator)}
		for blk in begin ..< end {
			w.TEMP_GUARD()
			lo := blk * _RNG_BLOCK
			cnt := min(jb.r, lo + _RNG_BLOCK) - lo
			state := rand.create(jb.seeds[blk])
			context.random_generator = rand.default_random_generator(&state)
			local.n, local.n_less, local.n_greater = 0, 0, 0
			if local.keep {local.slots = jb.null[lo:][:cnt]}
			switch jb.type {
			case .Independent:
				_perm_random_independent(&local, cnt)
			case .Paired:
				_perm_random_paired(&local, cnt)
			case .Pairings:
				_perm_random_pairings(&local, cnt)
			}
			jb.counts[blk] = {local.n, local.n_less, local.n_greater}
		}
	}
	tasks := 1
	if parallel {
		total := 0
		for s in st.samples {total += len(s)}
		tasks = _par_tasks(len(job.seeds), f64(_RNG_BLOCK) * 20 * f64(total))
	}
	util.parallel_for(len(job.seeds), &job, body, tasks)
	for c in job.counts {
		st.n += c[0]
		st.n_less += c[1]
		st.n_greater += c[2]
	}
	if st.keep {for v in job.null {append(&st.null, v)}}
}

// number of distinct permutations, as f64 (may be huge)
@(private)
_perm_count :: proc(samples: [][]f64, type: Permutation_Type) -> f64 {
	k := len(samples)
	n := len(samples[0])
	switch type {
	case .Independent:
		// N! / Π n_j! as a product of binomials, in floating point
		total, c := 0, 1.0
		for s in samples {
			for i in 1 ..= len(s) {
				total += 1
				c = c * f64(total) / f64(i)
			}
		}
		return math.round(c) if c < 1 << 53 else c
	case .Paired:
		base := 2.0 if k == 1 else _factorial_f64(k)
		return math.pow(base, f64(n))
	case .Pairings:
		return math.pow(_factorial_f64(n), f64(max(k - 1, 1)))
	}
	return math.inf_f64(1)
}

@(private)
_factorial_f64 :: proc(n: int) -> f64 {
	f := 1.0
	for i in 2 ..= n {f *= f64(i)}
	return f
}

// Independent, exact: every split of the pooled observations into groups of
// the sample sizes, by choosing the members of each sample in turn
@(private)
_perm_exact_independent :: proc(st: ^_Perm_State) {
	total := 0
	for s in st.samples {total += len(s)}
	pooled := make([]f64, total, context.temp_allocator)
	pool := make([]int, total, context.temp_allocator)
	at := 0
	for s in st.samples {
		copy(pooled[at:], s)
		at += len(s)
	}
	for i in 0 ..< total {pool[i] = i}
	_perm_split(st, pooled, pool, 0)
}

@(private)
_perm_split :: proc(st: ^_Perm_State, pooled: []f64, pool: []int, j: int) {
	k := len(st.samples)
	if j == k - 1 {
		for p, i in pool {st.work[j][i] = pooled[p]}
		_perm_eval(st)
		return
	}
	m := len(st.samples[j])
	n := len(pool)
	choice := make([]int, m, context.temp_allocator)
	rest := make([]int, n - m, context.temp_allocator)
	for i in 0 ..< m {choice[i] = i}
	for {
		for c, i in choice {st.work[j][i] = pooled[pool[c]]}
		// the rest of the pool, in order
		r, c := 0, 0
		for i in 0 ..< n {
			if c < m && choice[c] == i {c += 1} else {rest[r] = pool[i]; r += 1}
		}
		_perm_split(st, pooled, rest, j + 1)
		// next combination of m out of n
		i := m - 1
		for i >= 0 && choice[i] == n - m + i {i -= 1}
		if i < 0 {break}
		choice[i] += 1
		for l in i + 1 ..< m {choice[l] = choice[l - 1] + 1}
	}
}

// Paired, exact: every assignment of a permutation of the k values to each
// observation (a sign to each value for one sample)
@(private)
_perm_exact_paired :: proc(st: ^_Perm_State) {
	k := len(st.samples)
	n := len(st.samples[0])
	if k == 1 {
		x := st.samples[0]
		copy(st.work[0], x)
		// Gray code: flip one sign per step
		_perm_eval(st)
		total := 1 << uint(n)
		for g in 1 ..< total {
			bit := 0
			for (g >> uint(bit)) & 1 == 0 {bit += 1}
			st.work[0][bit] = -st.work[0][bit]
			_perm_eval(st)
		}
		return
	}
	perms := _all_permutations(k)
	nperm := len(perms) / k
	digit := make([]int, n, context.temp_allocator)
	for i in 0 ..< n {for j in 0 ..< k {st.work[j][i] = st.samples[j][i]}}
	for {
		_perm_eval(st)
		i := 0
		for i < n {
			digit[i] += 1
			if digit[i] < nperm {break}
			digit[i] = 0
			i += 1
		}
		if i == n {break}
		for l in 0 ..= i {
			p := perms[digit[l] * k:][:k]
			for j in 0 ..< k {st.work[j][l] = st.samples[p[j]][l]}
		}
	}
}

// the k! permutations of 0 ..< k, flattened, the identity first
@(private)
_all_permutations :: proc(k: int) -> []int {
	nperm := int(_factorial_f64(k))
	out := make([]int, nperm * k, context.temp_allocator)
	p := make([]int, k, context.temp_allocator)
	for i in 0 ..< k {p[i] = i}
	for r in 0 ..< nperm {
		copy(out[r * k:], p)
		_next_permutation(p)
	}
	return out
}

// lexicographically next permutation; false (and the first one) after the last
@(private)
_next_permutation :: proc(p: []int) -> bool {
	n := len(p)
	i := n - 2
	for i >= 0 && p[i] >= p[i + 1] {i -= 1}
	if i < 0 {
		slice.reverse(p)
		return false
	}
	j := n - 1
	for p[j] <= p[i] {j -= 1}
	p[i], p[j] = p[j], p[i]
	slice.reverse(p[i + 1:])
	return true
}

// Pairings, exact: every ordering of each sample but the first (of the one
// sample if there is only one)
@(private)
_perm_exact_pairings :: proc(st: ^_Perm_State) {
	k := len(st.samples)
	n := len(st.samples[0])
	first := 0 if k == 1 else 1
	idx := make([][]int, k, context.temp_allocator)
	for j in 0 ..< k {
		copy(st.work[j], st.samples[j])
		idx[j] = make([]int, n, context.temp_allocator)
		for i in 0 ..< n {idx[j][i] = i}
	}
	for {
		_perm_eval(st)
		j := first
		for j < k {
			more := _next_permutation(idx[j])
			for i in 0 ..< n {st.work[j][i] = st.samples[j][idx[j][i]]}
			if more {break}
			j += 1
		}
		if j == k {break}
	}
}

@(private)
_shuffle_int :: proc(p: []int) {
	for i := len(p) - 1; i > 0; i -= 1 {
		j := rand.int_max(i + 1)
		p[i], p[j] = p[j], p[i]
	}
}

@(private)
_perm_random_independent :: proc(st: ^_Perm_State, r: int) {
	total := 0
	for s in st.samples {total += len(s)}
	pooled := make([]f64, total, context.temp_allocator)
	at := 0
	for s in st.samples {
		copy(pooled[at:], s)
		at += len(s)
	}
	idx := make([]int, total, context.temp_allocator)
	for i in 0 ..< total {idx[i] = i}
	for _ in 0 ..< r {
		_shuffle_int(idx)
		at = 0
		for s, j in st.samples {
			for i in 0 ..< len(s) {st.work[j][i] = pooled[idx[at + i]]}
			at += len(s)
		}
		_perm_eval(st)
	}
}

@(private)
_perm_random_paired :: proc(st: ^_Perm_State, r: int) {
	k := len(st.samples)
	n := len(st.samples[0])
	p := make([]int, k, context.temp_allocator)
	for _ in 0 ..< r {
		if k == 1 {
			x := st.samples[0]
			for i in 0 ..< n {st.work[0][i] = -x[i] if rand.int_max(2) == 1 else x[i]}
		} else {
			for i in 0 ..< n {
				for j in 0 ..< k {p[j] = j}
				_shuffle_int(p)
				for j in 0 ..< k {st.work[j][i] = st.samples[p[j]][i]}
			}
		}
		_perm_eval(st)
	}
}

@(private)
_perm_random_pairings :: proc(st: ^_Perm_State, r: int) {
	k := len(st.samples)
	n := len(st.samples[0])
	first := 0 if k == 1 else 1
	idx := make([]int, n, context.temp_allocator)
	for j in 0 ..< first {copy(st.work[j], st.samples[j])}
	for _ in 0 ..< r {
		for j in first ..< k {
			for i in 0 ..< n {idx[i] = i}
			_shuffle_int(idx)
			for i in 0 ..< n {st.work[j][i] = st.samples[j][idx[i]]}
		}
		_perm_eval(st)
	}
}

@(private)
_stat_mean :: proc(s: [][]f64, _: rawptr) -> f64 {
	m := _Sum{}
	for v in s[0] {_sum_add(&m, v)}
	return _sum(m) / f64(len(s[0]))
}

// mean(x) - mean(y) from the deviations from one value c: values sharing a
// large offset lose nothing to the rounding of the means
@(private)
_stat_mean_difference :: proc(s: [][]f64, _: rawptr) -> f64 {
	c := s[0][0]
	a, b: _Sum
	for v in s[0] {_sum_add(&a, v - c)}
	for v in s[1] {_sum_add(&b, v - c)}
	return _sum(a) / f64(len(s[0])) - _sum(b) / f64(len(s[1]))
}

@(private)
_stat_pearson_r :: proc(s: [][]f64, _: rawptr) -> f64 {
	x, y := s[0], s[1]
	cx, cy := _center(x), _center(y)
	sxx, syy, sxy: _Sum
	for i in 0 ..< len(x) {
		dx, dy := _dev(cx, x[i]), _dev(cy, y[i])
		_sum_add(&sxx, dx * dx)
		_sum_add(&syy, dy * dy)
		_sum_add(&sxy, dx * dy)
	}
	r := _sum(sxy) / math.sqrt(_sum(sxx) * _sum(syy))
	return max(-1, min(1, r)) if !math.is_nan(r) else r
}

// ---------------------------------------------------------------------------
// internals: bootstrap

// the observations of one resample of len(idx) values, from
// context.random_generator
@(private)
_resample_indices :: proc(idx: []int, scheme: Bootstrap_Resample, block: int) {
	n := len(idx)
	switch scheme {
	case .IID:
		for i in 0 ..< n {idx[i] = rand.int_max(n)}
	case .Moving_Block:
		for i := 0; i < n; {
			start := rand.int_max(n - block + 1)
			for j in 0 ..< min(block, n - i) {idx[i] = start + j; i += 1}
		}
	case .Stationary:
		// a new block with probability 1 / block, else the next value (circular)
		p := 1 / f64(block)
		pos := rand.int_max(n)
		for i in 0 ..< n {
			if i > 0 {pos = rand.int_max(n) if rand.float64() < p else (pos + 1) % n}
			idx[i] = pos
		}
	}
}

@(private)
_bootstrap_valid :: proc(
	samples: [][]f64,
	statistic: Statistic_Proc,
	confidence: f64,
	paired: bool,
) -> bool {
	if len(samples) == 0 || statistic == nil || !_valid_confidence(confidence) {return false}
	for s in samples {
		if len(s) < 2 || !_all_finite(s) {return false}
		if paired && len(s) != len(samples[0]) {return false}
	}
	return true
}

// BCa levels (Efron & Tibshirani 14.3, 15.36), as scipy's _bca_interval
@(private)
_bca_levels :: proc(
	samples: [][]f64,
	statistic: Statistic_Proc,
	user_data: rawptr,
	dist: []f64,
	theta_hat, alpha: f64,
	paired: bool,
) -> (
	a1, a2: f64,
) {
	// z0: share of the distribution below theta_hat, ties counting 1/2;
	// values within the tolerance of the permutation tests count as ties
	tol := max(1e-14, abs(1e-14 * theta_hat))
	below, at_or_below := 0, 0
	for v in dist {
		if v < theta_hat - tol {below += 1}
		if v <= theta_hat + tol {at_or_below += 1}
	}
	z0 := normal_ppf(STANDARD_NORMAL, f64(below + at_or_below) / f64(2 * len(dist)))

	// a: jackknife, leaving out one observation of one sample at a time
	// (one observation of every sample when paired)
	k := len(samples)
	work := make([][]f64, k, context.temp_allocator)
	num, den: _Sum
	if paired {
		n := len(samples[0])
		for j in 0 ..< k {work[j] = make([]f64, n - 1, context.temp_allocator)}
		th := make([]f64, n, context.temp_allocator)
		for i in 0 ..< n {
			for j in 0 ..< k {
				copy(work[j], samples[j][:i])
				copy(work[j][i:], samples[j][i + 1:])
			}
			th[i] = statistic(work, user_data)
		}
		_jackknife_terms(th, &num, &den)
	} else {
		for s, j in samples {work[j] = s}
		for s, j in samples {
			n := len(s)
			loo := make([]f64, n - 1, context.temp_allocator)
			th := make([]f64, n, context.temp_allocator)
			work[j] = loo
			for i in 0 ..< n {
				copy(loo, s[:i])
				copy(loo[i:], s[i + 1:])
				th[i] = statistic(work, user_data)
			}
			work[j] = s
			_jackknife_terms(th, &num, &den)
		}
	}
	a := _sum(num) / (6 * math.pow(_sum(den), 1.5))

	z_alpha := normal_ppf(STANDARD_NORMAL, alpha)
	n1 := z0 + z_alpha
	a1 = normal_cdf(STANDARD_NORMAL, z0 + n1 / (1 - a * n1))
	n2 := z0 - z_alpha
	a2 = normal_cdf(STANDARD_NORMAL, z0 + n2 / (1 - a * n2))
	return
}

// adds Σ U³ / n³ and Σ U² / n² with U_i = (n - 1)(mean θ - θ_i)
@(private)
_jackknife_terms :: proc(th: []f64, num, den: ^_Sum) {
	n := f64(len(th))
	m := _Sum{}
	for v in th {_sum_add(&m, v)}
	mean := _sum(m) / n
	for v in th {
		u := (n - 1) * (mean - v)
		_sum_add(num, u * u * u / (n * n * n))
		_sum_add(den, u * u / (n * n))
	}
}

// numpy's percentile (linear) of sorted values at level q in [0, 1]
@(private)
_np_percentile :: proc(sorted: []f64, q: f64, has_nan: bool) -> f64 {
	if has_nan || math.is_nan(q) {return math.nan_f64()}
	n := len(sorted)
	vi := f64(n - 1) * ((q * 100) / 100)
	if vi <= 0 {return sorted[0]}
	if vi >= f64(n - 1) {return sorted[n - 1]}
	lo := int(math.floor(vi))
	t := vi - f64(lo)
	a, b := sorted[lo], sorted[lo + 1]
	d := b - a
	return b - d * (1 - t) if t >= 0.5 else a + d * t
}
