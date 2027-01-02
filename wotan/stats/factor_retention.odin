package stats

import w "../core"
import la "../linalg"
import "../util"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"

// How many factors to keep, and whether two factor solutions agree.
//
// parallel_analysis is Horn's (1965) test as R psych's fa.parallel runs
// it with sim = TRUE: the eigenvalues of the observed correlation matrix
// are compared with those of correlation matrices of the same size from
// uncorrelated normal data, and the leading eigenvalues above the
// simulated ones count. It does this for principal components (the
// eigenvalues of R) and for principal axes (R with the squared multiple
// correlations on its diagonal, psych's SMC = TRUE). With many
// observations the simulated eigenvalues sit close to 1 (components) or 0
// (principal axes), so small, uninteresting factors pass the test.
//
// map_test is Velicer's (1976) minimum average partial: after removing m
// principal components, the average squared (and, Velicer, Eaton and Fava
// 2000, fourth power) partial correlation of the variables; the m that
// minimises it is the number to keep. m = 0 is the average squared
// correlation itself; psych's VSS reports m >= 1.
//
// factor_congruence is Tucker's coefficient of congruence (psych's
// factor.congruence): the cosine between two columns of loadings.

Parallel_Options :: struct {
	iterations: int, // simulated data sets (0 = 20, as psych)
	quantile:   f64, // compare with this quantile of the simulated eigenvalues (0 = 0.95, as psych; R's type 7)
	use_mean:   bool, // compare with their mean instead (Horn's original)
}

Parallel_Result :: struct {
	observed_pc: []f64, // eigenvalues of R, descending
	observed_fa: []f64, // eigenvalues of R with the squared multiple correlations on the diagonal, descending
	pc_mean:     []f64, // mean of the simulated eigenvalues, position by position
	pc_quantile: []f64, // their quantile (options.quantile)
	fa_mean:     []f64,
	fa_quantile: []f64,
	retain_pc:   int, // leading observed eigenvalues above the threshold (quantile, or mean with use_mean)
	retain_fa:   int,
	iterations:  int,
	n_obs:       int,
	n_vars:      int,
}

parallel_destroy :: proc(r: ^Parallel_Result, allocator := context.allocator) {
	delete(r.observed_pc, allocator)
	delete(r.observed_fa, allocator)
	delete(r.pc_mean, allocator)
	delete(r.pc_quantile, allocator)
	delete(r.fa_mean, allocator)
	delete(r.fa_quantile, allocator)
	r^ = {}
}

// Parallel analysis of the rows of x (n observations of p variables).
// The simulated data sets are generated on several threads, each from its
// own generator seeded from context.random_generator: seed it for the same
// result every run, with any number of threads. ok is false for ragged or non-finite rows, a
// constant column, n < 3, p < 2, iterations < 0 or a quantile outside
// (0, 1).
parallel_analysis :: proc(
	x: [][]f64,
	options := Parallel_Options{},
	allocator := context.allocator,
) -> (
	res: Parallel_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	r := _correlation_of_rows(x, p) or_return
	return _parallel(r, p, len(x), options, allocator)
}

// Parallel analysis from a p x p correlation matrix of n_obs observations
// (psych's fa.parallel(r, n.obs = )). ok is false besides for a matrix
// that is not a symmetric correlation matrix.
parallel_analysis_from_cor :: proc(
	r: [][]f64,
	n_obs: int,
	options := Parallel_Options{},
	allocator := context.allocator,
) -> (
	res: Parallel_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	p := len(r)
	flat := _flat_correlation(r) or_return
	return _parallel(flat, p, n_obs, options, allocator)
}

Map_Result :: struct {
	squared:       []f64, // average squared partial correlation after m = 0 .. p-2 components
	fourth:        []f64, // average fourth power (Velicer et al. 2000)
	retain:        int, // the m minimising squared
	retain_fourth: int, // the m minimising fourth
}

map_destroy :: proc(r: ^Map_Result, allocator := context.allocator) {
	delete(r.squared, allocator)
	delete(r.fourth, allocator)
	r^ = {}
}

// Velicer's MAP test on the rows of x. ok is false for ragged or
// non-finite rows, a constant column, n < 3 or p < 3.
map_test :: proc(x: [][]f64, allocator := context.allocator) -> (res: Map_Result, ok: bool) {
	p := _mv_columns(x) or_return
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	r := _correlation_of_rows(x, p) or_return
	return _map(r, p, allocator)
}

// Velicer's MAP test on a p x p correlation matrix.
map_test_from_cor :: proc(
	r: [][]f64,
	allocator := context.allocator,
) -> (
	res: Map_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	flat := _flat_correlation(r) or_return
	return _map(flat, len(r), allocator)
}

// Tucker's congruence between the columns of two loading matrices a (p x
// ka) and b (p x kb), row-major: the ka x kb matrix of Σ a_i b_i /
// sqrt(Σ a_i² Σ b_i²). A column of zeros gives NaN. ok is false for p < 1
// or lengths that are not positive multiples of p.
factor_congruence :: proc(
	a, b: []f64,
	p: int,
	allocator := context.allocator,
) -> (
	phi: []f64,
	ok: bool,
) {
	if p < 1 || len(a) == 0 || len(b) == 0 || len(a) % p != 0 || len(b) % p != 0 {return}
	ka, kb := len(a) / p, len(b) / p
	phi = make([]f64, ka * kb, allocator)
	for i in 0 ..< ka {
		for j in 0 ..< kb {
			ab, aa, bb := 0.0, 0.0, 0.0
			for v in 0 ..< p {
				x, y := a[v * ka + i], b[v * kb + j]
				ab += x * y
				aa += x * x
				bb += y * y
			}
			phi[i * kb + j] = ab / math.sqrt(aa * bb)
		}
	}
	return phi, true
}

// ---------------------------------------------------------------------------

// the correlation matrix (p x p row-major, temp) of the rows of x; false
// for a constant column or fewer than 3 rows
@(private)
_correlation_of_rows :: proc(x: [][]f64, p: int) -> (r: []f64, ok: bool) {
	if len(x) < 3 {return}
	c := make([]f64, p, context.temp_allocator)
	for row in x {for j in 0 ..< p {c[j] += row[j]}}
	for j in 0 ..< p {c[j] /= f64(len(x))}
	_, s := _mv_moments(x, c, p)
	for j in 0 ..< p {if !(s[j * p + j] > 0) {return}}
	r = make([]f64, p * p, context.temp_allocator)
	for i in 0 ..< p {
		for j in 0 ..< p {r[i * p + j] = s[i * p + j] / math.sqrt(s[i * p + i] * s[j * p + j])}
		r[i * p + i] = 1
	}
	return r, true
}

// a square, symmetric matrix with unit diagonal and entries in [-1, 1],
// flattened (temp)
@(private = "file")
_flat_correlation :: proc(r: [][]f64) -> (flat: []f64, ok: bool) {
	p := len(r)
	if p == 0 {return}
	for row in r {if len(row) != p {return}}
	flat = make([]f64, p * p, context.temp_allocator)
	for i in 0 ..< p {
		if !(abs(r[i][i] - 1) <= 1e-10) {return}
		for j in 0 ..< p {
			v := r[i][j]
			if !(abs(v) <= 1 + 1e-10) || abs(v - r[j][i]) > 1e-10 {return}
			flat[i * p + j] = v if i != j else 1
		}
	}
	return flat, true
}

// eigenvalues of the p x p matrix a, descending (temp)
@(private = "file")
_eigenvalues :: proc(a: []f64, p: int) -> (ev: []f64, ok: bool) {
	m := la.matrix_new(f64, p, p, context.temp_allocator)
	copy(m.data, a)
	ev, _ = la.eigh(&m, .Descending, context.temp_allocator) or_return
	return ev, true
}

// eigenvalues of R and of R with the SMCs on the diagonal, into pc and fa
@(private = "file")
_pc_fa_eigen :: proc(r: []f64, p: int, pc, fa: []f64) -> bool {
	ev := _eigenvalues(r, p) or_return
	copy(pc, ev)
	reduced := make([]f64, p * p, context.temp_allocator)
	copy(reduced, r)
	smc := _smc(r, p)
	for i in 0 ..< p {reduced[i * p + i] = smc[i]}
	ev = _eigenvalues(reduced, p) or_return
	copy(fa, ev)
	return true
}

@(private = "file")
_parallel :: proc(
	r: []f64,
	p, n: int,
	options: Parallel_Options,
	allocator: mem.Allocator,
) -> (
	res: Parallel_Result,
	ok: bool,
) {
	iters := options.iterations if options.iterations != 0 else 20
	q := options.quantile if options.quantile != 0 else 0.95
	if p < 2 || n < 3 || iters < 1 || !(q > 0 && q < 1) {return}
	obs_pc := make([]f64, p, context.temp_allocator)
	obs_fa := make([]f64, p, context.temp_allocator)
	_pc_fa_eigen(r, p, obs_pc, obs_fa) or_return

	// the simulated eigenvalues, iteration by iteration (iters x p each)
	Job :: struct {
		n, p:           int,
		sim_pc, sim_fa: []f64,
		ok:             []bool,
		seeds:          []u64,
	}
	job := Job {
		n      = n,
		p      = p,
		sim_pc = make([]f64, iters * p, context.temp_allocator),
		sim_fa = make([]f64, iters * p, context.temp_allocator),
		ok     = make([]bool, iters, context.temp_allocator),
		seeds  = _block_seeds(iters, 1),
	}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		n, p := jb.n, jb.p
		for it in begin ..< end {
			state := rand.create(jb.seeds[it])
			context.random_generator = rand.default_random_generator(&state)
			{
				w.TEMP_GUARD()
				z := la.matrix_new(f64, n, p, context.temp_allocator)
				for &v in z.data {v = rand.norm_float64()}
				for j in 0 ..< p {
					m := 0.0
					for i in 0 ..< n {m += z.data[i * p + j]}
					m /= f64(n)
					for i in 0 ..< n {z.data[i * p + j] -= m}
				}
				g := la.matrix_new(f64, p, p, context.temp_allocator)
				la.matmul_tn_acc_simd(&z, &z, &g)
				c := make([]f64, p * p, context.temp_allocator)
				for i in 0 ..< p {
					for j in 0 ..< p {
						c[i * p + j] =
							0.5 *
							(g.data[i * p + j] + g.data[j * p + i]) /
							math.sqrt(g.data[i * p + i] * g.data[j * p + j])
					}
					c[i * p + i] = 1
				}
				jb.ok[it] = _pc_fa_eigen(c, p, jb.sim_pc[it * p:][:p], jb.sim_fa[it * p:][:p])
			}
		}
	}
	// a data set costs about n p (p + 20) operations
	util.parallel_for(iters, &job, body, _par_tasks(iters, f64(n * p) * f64(p + 20)))
	for v in job.ok {if !v {return}}
	sim_pc, sim_fa := job.sim_pc, job.sim_fa

	res.observed_pc = slice.clone(obs_pc, allocator)
	res.observed_fa = slice.clone(obs_fa, allocator)
	res.pc_mean = make([]f64, p, allocator)
	res.pc_quantile = make([]f64, p, allocator)
	res.fa_mean = make([]f64, p, allocator)
	res.fa_quantile = make([]f64, p, allocator)
	col := make([]f64, iters, context.temp_allocator)
	for j in 0 ..< p {
		for it in 0 ..< iters {col[it] = sim_pc[it * p + j]}
		res.pc_mean[j] = _mean_of(col)
		slice.sort(col)
		res.pc_quantile[j] = quantile_sorted(col, q)
		for it in 0 ..< iters {col[it] = sim_fa[it * p + j]}
		res.fa_mean[j] = _mean_of(col)
		slice.sort(col)
		res.fa_quantile[j] = quantile_sorted(col, q)
	}
	pc_ref := res.pc_mean if options.use_mean else res.pc_quantile
	fa_ref := res.fa_mean if options.use_mean else res.fa_quantile
	for res.retain_pc < p && obs_pc[res.retain_pc] > pc_ref[res.retain_pc] {res.retain_pc += 1}
	for res.retain_fa < p && obs_fa[res.retain_fa] > fa_ref[res.retain_fa] {res.retain_fa += 1}
	res.iterations, res.n_obs, res.n_vars = iters, n, p
	return res, true
}

@(private = "file")
_mean_of :: proc(x: []f64) -> f64 {
	s := 0.0
	for v in x {s += v}
	return s / f64(len(x))
}

@(private = "file")
_map :: proc(r: []f64, p: int, allocator: mem.Allocator) -> (res: Map_Result, ok: bool) {
	if p < 3 {return}
	m := la.matrix_new(f64, p, p, context.temp_allocator)
	copy(m.data, r)
	ev, vec := la.eigh(&m, .Descending, context.temp_allocator) or_return
	res.squared = make([]f64, p - 1, allocator)
	res.fourth = make([]f64, p - 1, allocator)
	// R less its first k components is the sum of the others, Σ_{l>=k} e_l v_l v_lᵀ:
	// accumulated from the last component up, it does not cancel
	c := make([]f64, p * p, context.temp_allocator)
	add := proc(c: []f64, e: f64, vec: la.Matrix(f64), l, p: int) {
		for i in 0 ..< p {for j in 0 ..< p {c[i * p + j] += e * vec.data[i * p + l] * vec.data[j * p + l]}}
	}
	add(c, max(ev[p - 1], 0), vec, p - 1, p)
	denom := f64(p * (p - 1))
	for k := p - 2; k >= 0; k -= 1 {
		if k > 0 {add(c, max(ev[k], 0), vec, k, p)} else {copy(c, r)} 	// m = 0: R itself
		s2, s4 := 0.0, 0.0
		for i in 0 ..< p {
			for j in 0 ..< p {
				if i == j {continue}
				v := c[i * p + j] / math.sqrt(c[i * p + i] * c[j * p + j])
				s2 += v * v
				s4 += v * v * v * v
			}
		}
		res.squared[k], res.fourth[k] = s2 / denom, s4 / denom
	}
	for k in 1 ..< p - 1 {
		if res.squared[k] < res.squared[res.retain] {res.retain = k}
		if res.fourth[k] < res.fourth[res.retain_fourth] {res.retain_fourth = k}
	}
	return res, true
}
