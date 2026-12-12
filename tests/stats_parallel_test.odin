package tests

import st "../wotan/stats"
import "../wotan/util"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// The multi-threaded loops of wotan/stats give the same bits on one thread
// and on all of them:
//
// - mvn_cdf and mvt_cdf by the lattice rule (8 and 12 variables):
//   probability, error and evaluations
// - kde_evaluate (Gaussian and Epanechnikov kernels) and
//   gaussian_kde_evaluate
// - distances for every metric, also against a direct double loop
// - bootstrap and permutation_test (random permutations of each type): the
//   bootstrap distribution, the null distribution and the p-value equal with
//   parallel = false and true and with 1 or all threads; a different seed
//   gives a different distribution
// - parallel_analysis: the simulated eigenvalues

@(private = "file")
_Same :: struct {
	ok:   bool,
	diff: int,
}

@(private = "file")
_same :: proc(s: ^_Same, a, b: []f64) {
	if len(a) != len(b) {s.ok = false; return}
	for v, i in a {
		if transmute(u64)v != transmute(u64)b[i] {s.ok = false; s.diff += 1}
	}
}

@(private = "file")
_trimmed :: proc(s: [][]f64, _: rawptr) -> f64 {
	x := s[0]
	lo, hi, sum := x[0], x[0], 0.0
	for v in x {lo = min(lo, v); hi = max(hi, v); sum += v}
	return (sum - lo - hi) / f64(len(x) - 2)
}

@(private = "file")
_diff_means :: proc(s: [][]f64, _: rawptr) -> f64 {
	a, b := 0.0, 0.0
	for v in s[0] {a += v}
	for v in s[1] {b += v}
	return a / f64(len(s[0])) - b / f64(len(s[1]))
}

stats_parallel_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== stats: the same results on one thread and on all ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	saved := util.parallel_max_threads
	defer util.parallel_max_threads = saved
	threads := util.parallel_thread_count()
	normals :: proc(n: int) -> []f64 {
		x := make([]f64, n)
		for &v in x {v = rand.norm_float64()}
		return x
	}

	// mvn and mvt by the lattice rule
	{
		s := _Same {
			ok = true,
		}
		for d in ([]int{8, 12}) {
			cov := make([]f64, d * d)
			defer delete(cov)
			for i in 0 ..< d {for j in 0 ..< d {cov[i * d + j] = 1 if i == j else 0.2 + 0.05 * f64((i + j) % 5)}}
			x := make([]f64, d)
			defer delete(x)
			for &v, i in x {v = 0.3 + 0.1 * f64(i % 4)}
			mean := make([]f64, d)
			defer delete(mean)
			res: [2][2]st.Mvn_Result
			for t in 0 ..< 2 {
				util.parallel_max_threads = 1 if t == 0 else 0
				res[t][0], _ = st.mvn_cdf(x, mean, cov, {method = .Lattice})
				res[t][1], _ = st.mvt_cdf(x, mean, cov, 5, {method = .Lattice})
			}
			for m in 0 ..< 2 {
				a, b := res[0][m], res[1][m]
				_same(&s, {a.probability, a.error}, {b.probability, b.error})
				if a.evaluations != b.evaluations || !(a.probability > 0) {s.ok = false}
			}
		}
		expect(
			&passed,
			&total,
			s.ok,
			fmt.tprintf(
				"mvn_cdf, mvt_cdf (lattice, 8 and 12 variables): 1 thread = %d threads",
				threads,
			),
		)
	}

	// kernel densities
	{
		util.parallel_max_threads = 0
		x := normals(20000)
		defer delete(x)
		pts := make([]f64, 3000)
		defer delete(pts)
		for &v, i in pts {v = -4 + 8 * f64(i) / 2999}
		s := _Same {
			ok = true,
		}
		for kern in ([]st.Kernel{.Gaussian, .Epanechnikov}) {
			k, _ := st.kde(x, {kernel = kern})
			defer st.kde_destroy(&k)
			util.parallel_max_threads = 1
			a := st.kde_evaluate(&k, pts)
			defer delete(a)
			util.parallel_max_threads = 0
			b := st.kde_evaluate(&k, pts)
			defer delete(b)
			_same(&s, a, b)
		}
		rows := make([][]f64, 3000)
		defer {for r in rows {delete(r)}; delete(rows)}
		for &r in rows {r = normals(3)}
		g, _ := st.gaussian_kde(rows)
		defer st.gaussian_kde_destroy(&g)
		util.parallel_max_threads = 1
		a := st.gaussian_kde_evaluate(&g, rows[:2000])
		defer delete(a)
		util.parallel_max_threads = 0
		b := st.gaussian_kde_evaluate(&g, rows[:2000])
		defer delete(b)
		_same(&s, a, b)
		expect(
			&passed,
			&total,
			s.ok,
			"kde_evaluate (Gaussian, Epanechnikov; 20000 values, 3000 points), gaussian_kde_evaluate (3000 x 2000, d = 3): 1 thread = all",
		)
	}

	// distances
	{
		rows := make([][]f64, 701)
		defer {for r in rows {delete(r)}; delete(rows)}
		for &r in rows {
			r = normals(6)
			r[5] = 0 if r[5] < 0 else r[5] // zeros for Canberra and Binary
		}
		s := _Same {
			ok = true,
		}
		for metric in st.Distance_Metric {
			util.parallel_max_threads = 1
			a, _ := st.distances(rows, metric, 3)
			defer delete(a)
			util.parallel_max_threads = 0
			b, _ := st.distances(rows, metric, 3)
			defer delete(b)
			_same(&s, a, b)
			if metric == .Euclidean {
				// the direct double loop
				n := len(rows)
				want := make([]f64, n * (n - 1) / 2)
				defer delete(want)
				idx := 0
				for i in 0 ..< n {
					for j in i + 1 ..< n {
						v := 0.0
						for c in 0 ..< 6 {v += (rows[i][c] - rows[j][c]) * (rows[i][c] - rows[j][c])}
						want[idx] = math.sqrt(v)
						idx += 1
					}
				}
				_same(&s, b, want)
			}
		}
		expect(
			&passed,
			&total,
			s.ok,
			"distances (701 rows, every metric): 1 thread = all = the direct double loop",
		)
	}

	// bootstrap and permutation tests: parallel and thread count change nothing
	{
		x := normals(200)
		defer delete(x)
		y := normals(150)
		defer delete(y)
		for &v in y {v += 0.2}
		one := [1][]f64{x}
		two := [2][]f64{x, y}
		run_boot :: proc(s: [][]f64, seed: u64, parallel: bool) -> st.Bootstrap_Result {
			g := rand.create(seed)
			context.random_generator = rand.default_random_generator(&g)
			r, _ := st.bootstrap(
				s,
				_trimmed,
				n_resamples = 3000,
				keep_distribution = true,
				parallel = parallel,
			)
			return r
		}
		run_perm :: proc(
			s: [][]f64,
			type: st.Permutation_Type,
			parallel: bool,
		) -> st.Permutation_Result {
			g := rand.create(5)
			context.random_generator = rand.default_random_generator(&g)
			stat := _diff_means if type == .Independent else _trimmed
			if type == .Pairings {stat = _diff_means}
			r, _ := st.permutation_test(
				s,
				stat,
				type = type,
				n_resamples = 2000,
				keep_null = true,
				parallel = parallel,
			)
			return r
		}
		s := _Same {
			ok = true,
		}
		util.parallel_max_threads = 1
		b1 := run_boot(one[:], 3, false)
		defer delete(b1.bootstrap_distribution)
		util.parallel_max_threads = 0
		b2 := run_boot(one[:], 3, true)
		defer delete(b2.bootstrap_distribution)
		b3 := run_boot(one[:], 4, true)
		defer delete(b3.bootstrap_distribution)
		_same(&s, b1.bootstrap_distribution, b2.bootstrap_distribution)
		_same(
			&s,
			{b1.ci_low, b1.ci_high, b1.standard_error},
			{b2.ci_low, b2.ci_high, b2.standard_error},
		)
		other := b3.bootstrap_distribution[0] != b1.bootstrap_distribution[0]
		xs := x[:150]
		paired := [2][]f64{xs, y}
		ones := [1][]f64{x}
		for c in ([]struct {
				s: [][]f64,
				t: st.Permutation_Type,
			}{{two[:], .Independent}, {ones[:], .Paired}, {paired[:], .Pairings}}) {
			util.parallel_max_threads = 1
			p1 := run_perm(c.s, c.t, false)
			defer delete(p1.null_distribution)
			util.parallel_max_threads = 0
			p2 := run_perm(c.s, c.t, true)
			defer delete(p2.null_distribution)
			_same(&s, p1.null_distribution, p2.null_distribution)
			_same(&s, {p1.p_value}, {p2.p_value})
			if p1.exact ||
			   p1.n_resamples != 2000 ||
			   len(p1.null_distribution) != 2000 {s.ok = false}
		}
		expect(
			&passed,
			&total,
			s.ok && other,
			"bootstrap (3000 resamples) and permutation_test (2000 random permutations, each type): parallel = false on 1 thread = parallel = true on all; another seed differs",
		)
	}

	// parallel analysis
	{
		rows := make([][]f64, 400)
		defer {for r in rows {delete(r)}; delete(rows)}
		for &r in rows {r = normals(12)}
		res: [2]st.Parallel_Result
		for t in 0 ..< 2 {
			util.parallel_max_threads = 1 if t == 0 else 0
			g := rand.create(9)
			context.random_generator = rand.default_random_generator(&g)
			res[t], _ = st.parallel_analysis(rows, {iterations = 40})
		}
		defer {st.parallel_destroy(&res[0]); st.parallel_destroy(&res[1])}
		s := _Same {
			ok = true,
		}
		_same(&s, res[0].pc_quantile, res[1].pc_quantile)
		_same(&s, res[0].fa_mean, res[1].fa_mean)
		expect(
			&passed,
			&total,
			s.ok && len(res[0].pc_quantile) == 12,
			"parallel_analysis (400 x 12, 40 data sets): 1 thread = all",
		)
	}

	fmt.printf("stats parallel: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
