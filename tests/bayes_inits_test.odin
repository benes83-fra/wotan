package tests

import by "../wotan/bayes"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Where the chains of bayes.sample start: one init for all chains, one per
// chain (inits), jittered around init (init_jitter) or uniform in
// (-init_radius, init_radius), and one start per Pathfinder path:
//
// - inits with every row equal to init give the same draws as init (NUTS,
//   Metropolis, slice);
// - every chain's (and path's) first evaluation of the log density is its
//   own row of inits, in chain order;
// - jittered and random starts lie in their boxes;
// - on a posterior with two separated modes, chains stay in the mode they
//   start in: starts in both modes let R-hat see what a common start hides;
// - ok = false for invalid input.
bayes_inits_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: starting points of the chains ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// 1. inits of identical rows = init
	{
		same := true
		a := []f64{0.3, -0.7}
		rows := make([]f64, 8)
		defer delete(rows)
		for c in 0 ..< 4 {copy(rows[2 * c:], a)}
		for s in ([3]by.Sampler{.NUTS, .Metropolis, .Slice}) {
			rand.reset(5)
			r1, ok1 := by.sample(
				_bi_corr,
				nil,
				2,
				{sampler = s, warmup = 200, draws = 200, init = a},
			)
			rand.reset(5)
			r2, ok2 := by.sample(
				_bi_corr,
				nil,
				2,
				{sampler = s, warmup = 200, draws = 200, inits = rows},
			)
			same = same && ok1 && ok2
			if ok1 && ok2 {for v, i in r1.samples {if v != r2.samples[i] {same = false}}}
			by.sample_result_destroy(&r1)
			by.sample_result_destroy(&r2)
		}
		expect(
			&passed,
			&total,
			same,
			"inits with every row equal to init: the same draws as init (NUTS, Metropolis, slice)",
		)
	}

	// 2. every chain and path starts at its own row
	{
		rows := []f64{1, 2, -3, 0.5, 0.25, -1, 4, 4}
		found := true
		for s in ([4]by.Sampler{.NUTS, .Metropolis, .Slice, .Variational}) {
			rec := _Bi_Record {
				rows = rows,
			}
			o := by.Sample_Options {
				sampler = s,
				warmup  = 20,
				draws   = 10,
				inits   = rows,
				serial  = true,
			}
			if s == .Variational {o.vi = {
					serial     = true,
					path_draws = 10,
					draws      = 10,
				}}
			r, ok := by.sample(_bi_recorded, &rec, 2, o)
			found = found && ok
			// the rows in order among the evaluated points; the first is chain 0's
			k := 0
			for q in rec.hits[:rec.n_hits] {if k < 4 && q == k {k += 1}}
			found = found && k == 4 && rec.first == {rows[0], rows[1]}
			if ok {by.sample_result_destroy(&r)}
		}
		expect(
			&passed,
			&total,
			found,
			"one start per chain (NUTS, Metropolis, slice) and per Pathfinder path: each is evaluated first, in order",
		)
	}

	// 3. jittered and random starts
	{
		in_box := true
		for trial in 0 ..< 20 {
			rec: _Bi_Record
			r, ok := by.sample(
				_bi_recorded,
				&rec,
				2,
				{warmup = -1, draws = 1, chains = 1, init = {3, -2}, init_jitter = 0.5},
			)
			p := rec.first
			in_box = in_box && ok && abs(p[0] - 3) <= 0.5 && abs(p[1] + 2) <= 0.5 && p != {3, -2}
			if ok {by.sample_result_destroy(&r)}
			rec = {}
			r, ok = by.sample(
				_bi_recorded,
				&rec,
				2,
				{warmup = -1, draws = 1, chains = 1, init_radius = 0.1},
			)
			p = rec.first
			in_box = in_box && ok && abs(p[0]) < 0.1 && abs(p[1]) < 0.1
			if ok {by.sample_result_destroy(&r)}
		}
		expect(
			&passed,
			&total,
			in_box,
			"init_jitter 0.5 around (3, -2) and init_radius 0.1: 20 first evaluations each inside their boxes (and jittered)",
		)
	}

	// 4. two modes
	{
		rand.reset(9)
		r1, ok1 := by.sample(_bi_two_modes, nil, 1, {init = {-4}, has_gradient = true})
		rand.reset(9)
		r2, ok2 := by.sample(_bi_two_modes, nil, 1, {inits = {-4, 4, -4, 4}, has_gradient = true})
		rh1, rh2 := 0.0, 0.0
		means_ok := ok1 && ok2
		if ok1 && ok2 {
			c1 := by.sample_chains(r1, 0)
			c2 := by.sample_chains(r2, 0)
			rh1, rh2 = by.rhat(c1), by.rhat(c2)
			for c in 0 ..< 4 {
				m1, m2 := 0.0, 0.0
				for v in c1[c] {m1 += v / f64(len(c1[c]))}
				for v in c2[c] {m2 += v / f64(len(c2[c]))}
				means_ok =
					means_ok && abs(m1 + 4) < 0.1 && abs(m2 - (4 if c % 2 == 1 else -4)) < 0.1
			}
			by.chains_destroy(c1)
			by.chains_destroy(c2)
			by.sample_result_destroy(&r1)
			by.sample_result_destroy(&r2)
		}
		expect(
			&passed,
			&total,
			means_ok && rh1 < 1.01 && rh2 > 1.5,
			fmt.tprintf(
				"two modes at ±4 (sd 0.4): chains stay where they start; all at -4 R-hat %.3f (the second mode unseen), starts in both modes R-hat %.2f (rank-normalized R-hat saturates near 1.7 for chains that never mix)",
				rh1,
				rh2,
			),
		)
	}

	// 5. invalid input
	{
		bad :: proc(o: by.Sample_Options) -> bool {
			r, ok := by.sample(_bi_corr, nil, 2, o)
			if ok {by.sample_result_destroy(&r)}
			return !ok
		}
		ok :=
			bad({inits = {1, 2, 3}}) &&
			bad({inits = {0, 0, 0, 0, 0, 0, 0, math.nan_f64()}}) &&
			bad({init_radius = -1}) &&
			bad({init = {0, 0}, init_jitter = -0.5}) &&
			bad({chains = 2, inits = {0, 0, 1, 1}, sampler = .Variational, vi = {paths = 3}})
		expect(
			&passed,
			&total,
			ok,
			"ok = false for inits of the wrong length or not finite, a negative init_radius or init_jitter, and inits for a different number of Pathfinder paths",
		)
	}

	fmt.printf("bayes_inits_test: %d/%d passed\n", passed, total)
}

// a correlated normal (ρ = 0.8), without gradient
@(private = "file")
_bi_corr :: proc(x, grad: []f64, data: rawptr) -> f64 {
	a, b := x[0], x[1]
	return -0.5 * (a * a - 1.6 * a * b + b * b) / 0.36
}

// the first point evaluated, and which of rows (pairs) were evaluated, in
// order (no allocation: the samplers free their temporary memory)
@(private = "file")
_Bi_Record :: struct {
	rows:   []f64,
	first:  [2]f64,
	n_eval: int,
	hits:   [64]int,
	n_hits: int,
}

// a normal (0, 2²) per coordinate that records where it is evaluated
@(private = "file")
_bi_recorded :: proc(x, grad: []f64, data: rawptr) -> f64 {
	rec := (^_Bi_Record)(data)
	if rec.n_eval == 0 {rec.first = {x[0], x[1]}}
	rec.n_eval += 1
	for k in 0 ..< len(rec.rows) / 2 {
		if x[0] == rec.rows[2 * k] && x[1] == rec.rows[2 * k + 1] && rec.n_hits < len(rec.hits) {
			rec.hits[rec.n_hits] = k
			rec.n_hits += 1
		}
	}
	return -0.125 * (x[0] * x[0] + x[1] * x[1])
}

// equal normal modes at ±4 with sd 0.4: log(e^{-(x-4)²/(2s²)} + e^{-(x+4)²/(2s²)})
@(private = "file")
_bi_two_modes :: proc(x, grad: []f64, data: rawptr) -> f64 {
	s2 := 0.16
	a, b := -(x[0] - 4) * (x[0] - 4) / (2 * s2), -(x[0] + 4) * (x[0] + 4) / (2 * s2)
	m := max(a, b)
	lse := m + math.ln(math.exp(a - m) + math.exp(b - m))
	if grad != nil {
		wa := math.exp(a - lse)
		grad[0] = wa * (-(x[0] - 4) / s2) + (1 - wa) * (-(x[0] + 4) / s2)
	}
	return lse
}
