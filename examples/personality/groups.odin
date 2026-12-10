package main

// Stage 5: who differs from whom?
//
// Women and men (the 99 who answered "other" are too few for a group of
// their own, and 24 did not answer):
// - per trait Welch's t-test, Cohen's d with its interval, p-values
//   adjusted for five tests (Holm)
// - all five traits at once: MANOVA, and Box's M on the covariances
// - how far apart are the groups in all five dimensions together?
//   Mahalanobis' D from a linear discriminant analysis, and how well the
//   five scores tell the groups apart: trained on 70% of the people,
//   tested on the other 30%, against always guessing the larger group
//
// Age: each trait's mean as a smooth function of age (loess), 15 to 65.

import st "../../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"

AGE_FROM :: 15
AGE_TO :: 65

Gender_Trait :: struct {
	mean_m, mean_f: f64,
	t:              st.Mean_Test_Result,
	d:              st.Effect_Size,
	p_holm:         f64,
}

Groups :: struct {
	n_m, n_f:    int,
	traits:      [5]Gender_Trait,
	manova:      st.Manova_Result,
	box:         st.Box_M_Result,
	mahalanobis: f64,
	accuracy:    f64, // on the held-out 30%
	baseline:    f64, // always the larger group, on the same people
	n_test:      int,
	// age
	ages:        []f64, // AGE_FROM .. AGE_TO
	curve:       [5][]f64, // loess fit per trait
	curve_lo:    [5][]f64, // 95% pointwise interval
	curve_hi:    [5][]f64,
	n_age:       int,
}

compare_groups :: proc(s: ^Survey, sc: ^Scores) -> (res: Groups) {
	ta := context.temp_allocator
	men := make([dynamic][]f64, ta)
	women := make([dynamic][]f64, ta)
	for g, i in s.gender {
		if g == 1 {append(&men, sc.score[i][:])}
		if g == 2 {append(&women, sc.score[i][:])}
	}
	res.n_m, res.n_f = len(men), len(women)
	p := make([]f64, 5, ta)
	for t in 0 ..< 5 {
		xm := make([]f64, len(men), ta)
		xf := make([]f64, len(women), ta)
		for r, i in men {xm[i] = r[t]}
		for r, i in women {xf[i] = r[t]}
		gt := &res.traits[t]
		gt.mean_m, gt.mean_f = mean(xm), mean(xf)
		gt.t, _ = st.t_test_two_sample(xf, xm) // women minus men
		gt.d, _ = st.smd_two_sample(xf, xm)
		p[t] = gt.t.p_value
	}
	adj, _ := st.p_adjust(p, .Holm, ta)
	for t in 0 ..< 5 {res.traits[t].p_holm = adj[t]}

	groups := [][][]f64{men[:], women[:]}
	res.manova, _ = st.manova_oneway(groups)
	res.box, _ = st.box_m(groups)

	// discriminant analysis: Mahalanobis' D on everyone, accuracy on a hold-out
	all_x := make([][]f64, len(men) + len(women), ta)
	all_g := make([]int, len(all_x), ta)
	copy(all_x, men[:])
	copy(all_x[len(men):], women[:])
	for i in len(men) ..< len(all_x) {all_g[i] = 1}
	full, _ := st.lda(all_x, all_g, {}, ta)
	// the discriminant has unit within-group variance: D is the distance of
	// the group means along it
	ds := 0.0
	for j in 0 ..< 5 {ds += (full.means[5 + j] - full.means[j]) * full.scaling[j]}
	res.mahalanobis = abs(ds)

	state := rand.create(SEED + 2)
	context.random_generator = rand.default_random_generator(&state)
	idx := make([]int, len(all_x), ta)
	for i in 0 ..< len(idx) {idx[i] = i}
	rand.shuffle(idx)
	n_train := len(idx) * 7 / 10
	tx := make([][]f64, n_train, ta)
	tg := make([]int, n_train, ta)
	for i in 0 ..< n_train {tx[i], tg[i] = all_x[idx[i]], all_g[idx[i]]}
	vx := make([][]f64, len(idx) - n_train, ta)
	vg := make([]int, len(vx), ta)
	for i in n_train ..< len(idx) {vx[i - n_train], vg[i - n_train] = all_x[idx[i]], all_g[idx[i]]}
	fit, _ := st.lda(tx, tg, {}, ta)
	pred, _ := st.lda_predict(&fit, vx, nil, 0, ta)
	hits, women_test := 0, 0
	for c, i in pred.class {
		if fit.levels[c] == vg[i] {hits += 1}
		if vg[i] == 1 {women_test += 1}
	}
	res.n_test = len(vx)
	res.accuracy = f64(hits) / f64(len(vx))
	res.baseline = f64(max(women_test, len(vx) - women_test)) / f64(len(vx))

	// age curves
	ages := make([dynamic]f64, ta)
	rows := make([dynamic]int, ta)
	for a, i in s.age {
		if !math.is_nan(a) && a >= AGE_FROM && a <= AGE_TO {append(&ages, a); append(&rows, i)}
	}
	res.n_age = len(ages)
	grid := make([]f64, AGE_TO - AGE_FROM + 1)
	for i in 0 ..< len(grid) {grid[i] = f64(AGE_FROM + i)}
	res.ages = grid
	for t in 0 ..< 5 {
		y := make([]f64, len(rows), ta)
		for r, i in rows {y[i] = sc.score[r][t]}
		lo, ok := st.loess(y, {ages[:]}, nil, {}, ta)
		if !ok {continue}
		pr, _ := st.loess_predict(&lo, {grid}, true, 0.95, ta)
		res.curve[t] = clone(pr.fit)
		res.curve_lo[t] = clone(pr.ci_low)
		res.curve_hi[t] = clone(pr.ci_high)
	}
	return
}

// a p-value for print: below the smallest double it is 0, shown as a bound
p_text :: proc(p: f64) -> string {
	return "< 1e-300" if p < 1e-300 else fmt.tprintf("= %.1e", p)
}

mean :: proc(x: []f64) -> f64 {
	s := 0.0
	for v in x {s += v}
	return s / f64(len(x))
}

clone :: proc(x: []f64) -> []f64 {
	out := make([]f64, len(x))
	copy(out, x)
	return out
}

print_groups :: proc(g: ^Groups) {
	traits := TRAITS
	fmt.printfln("  women (%d) and men (%d), scale means 1..5:", g.n_f, g.n_m)
	fmt.println(
		"    trait              women  men    difference [95% CI]      t       Holm p     Cohen's d [95% CI]",
	)
	for gt, t in g.traits {
		fmt.printfln(
			"    %-17s  %.2f   %.2f   %+.3f [%+.3f, %+.3f]   %6.1f   %.1e    %+.2f [%+.2f, %+.2f]",
			traits[t],
			gt.mean_f,
			gt.mean_m,
			gt.t.estimate,
			gt.t.ci_low,
			gt.t.ci_high,
			gt.t.statistic,
			gt.p_holm,
			gt.d.estimate,
			gt.d.ci_low,
			gt.d.ci_high,
		)
	}
	pil := g.manova.tests[.Pillai]
	fmt.printfln(
		"  MANOVA, all five traits: Pillai %.3f, F(%.0f, %.0f) = %.1f, p %s; Box's M %.0f, p = %.1e",
		pil.value,
		pil.df1,
		pil.df2,
		pil.statistic,
		p_text(pil.p_value),
		g.box.m,
		g.box.p_value,
	)
	fmt.printfln(
		"  Mahalanobis D over all five traits: %.2f; discriminant analysis on %d held-out people: %.1f%% right, always guessing the larger group: %.1f%%",
		g.mahalanobis,
		g.n_test,
		100 * g.accuracy,
		100 * g.baseline,
	)
	fmt.printfln(
		"  age (loess, %d people aged %d..%d), fitted scale means:",
		g.n_age,
		AGE_FROM,
		AGE_TO,
	)
	fmt.println("    trait              age 18   age 30   age 45   age 60   change 18 -> 60")
	for t in 0 ..< 5 {
		c := g.curve[t]
		if c == nil {continue}
		at :: proc(c: []f64, age: int) -> f64 {return c[age - AGE_FROM]}
		fmt.printfln(
			"    %-17s  %.2f     %.2f     %.2f     %.2f     %+.2f",
			traits[t],
			at(c, 18),
			at(c, 30),
			at(c, 45),
			at(c, 60),
			at(c, 60) - at(c, 18),
		)
	}
}
