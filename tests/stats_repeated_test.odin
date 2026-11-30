package tests

import w "../wotan/core"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:strings"

// Repeated-measures tests in wotan/stats: Friedman (with Kendall's W),
// Page's trend test, repeated-measures ANOVA with sphericity corrections.
//
// - Published data from Howell's "Repeated Measures Analysis of Variance
//   Using R": Nolen-Hoeksema & Morrow (25 subjects, 5 sessions) and Bouton &
//   Swartzentruber group 2 (8 subjects, cycle x phase). The library must
//   reproduce the printed R output (F 2.726, p .0337, Greenhouse-Geisser
//   .617, Huynh-Feldt .693; the sums of squares of both tables).
// - Every number against exact rational computations (Fractions: sums of
//   squares, F, epsilons and Mauchly's W from the rational covariance of
//   the cells with unnormalised contrasts) and 40-digit mpmath tails (F,
//   chi-squared with R's second-order Mauchly term, normal); tolerance
//   1e-12. A 2 x 3 x 2 design with values near 1e6 checks that the offset
//   costs no digits. F, degrees of freedom and p agree with statsmodels'
//   AnovaRM; Friedman with scipy's friedmanchisquare.
// - Page's exact p-values against exact integer enumerations of the
//   permutation distribution (ties as observed), the normal approximation
//   against scipy's page_trend_test.
// - DataFrame input, averaging of replicates, ok = false for unbalanced
//   designs and invalid input, NaN where a statistic is undefined.
@(private = "file")
_RNAN :: math.QNAN_F64

// Nolen-Hoeksema & Morrow: depression scores, 25 subjects x 5 sessions
@(private = "file")
NOLEN := [25][5]f64 {
	{7, 10, 8, 14, 16},
	{3, 4, 8, 5, 6},
	{3, 4, 8, 15, 16},
	{5, 5, 8, 10, 7},
	{5, 7, 9, 7, 12},
	{6, 7, 9, 7, 7},
	{3, 9, 11, 8, 8},
	{7, 9, 11, 8, 8},
	{14, 10, 11, 8, 9},
	{8, 3, 11, 8, 11},
	{8, 12, 8, 8, 21},
	{8, 10, 11, 9, 11},
	{10, 10, 13, 10, 11},
	{10, 11, 12, 6, 12},
	{12, 11, 12, 19, 7},
	{12, 12, 12, 12, 19},
	{13, 12, 12, 13, 14},
	{13, 12, 13, 13, 15},
	{8, 12, 13, 13, 15},
	{14, 10, 13, 14, 15},
	{14, 14, 11, 15, 16},
	{14, 14, 14, 7, 6},
	{14, 14, 15, 11, 18},
	{15, 14, 15, 10, 4},
	{16, 17, 16, 21, 19},
}

// Bouton & Swartzentruber, group 2: 8 subjects, cycle 1-2 x phase 1-4;
// BOUTON[s][cycle - 1][phase - 1]
@(private = "file")
BOUTON := [8][2][4]f64 {
	{{1, 16, 9, 11}, {6, 8, 14, 33}},
	{{37, 28, 34, 26}, {59, 36, 32, 37}},
	{{18, 38, 39, 29}, {43, 50, 15, 18}},
	{{1, 9, 6, 5}, {2, 8, 5, 15}},
	{{44, 28, 47, 33}, {25, 42, 46, 35}},
	{{15, 22, 16, 32}, {14, 32, 23, 26}},
	{{0, 7, 6, 10}, {3, 17, 9, 15}},
	{{26, 31, 28, 16}, {15, 32, 22, 15}},
}

// per term: df, df2, sum_sq, sum_sq_error, f, p_value, gg_epsilon,
// hf_epsilon, p_gg, p_hf, mauchly_w, mauchly_p, partial and generalized
// eta squared
W_NH := [][14]f64 {
	{
		4.0,
		96.0,
		94.288,
		830.112,
		2.7260321498785705,
		0.03371620338834283,
		0.6168248241043832,
		0.692928435127842,
		0.06251290032416237,
		0.055233408637121034,
		0.27362503120080856,
		0.0006565647285228408,
		0.10199913457377759,
		0.050203181039843926,
	}, // f0
}
W_BOUTON := [][14]f64 {
	{
		1.0,
		7.0,
		110.25,
		268.25,
		2.8769804287045666,
		0.1336716433914993,
		1.0,
		1.0,
		0.1336716433914993,
		0.1336716433914993,
		_RNAN,
		_RNAN,
		0.2912813738441215,
		0.009083980472531773,
	}, // f0
	{
		3.0,
		21.0,
		283.375,
		1928.125,
		1.0287844408427878,
		0.4000207982752942,
		0.8289605890357653,
		1.321706575765056,
		0.39263085309856943,
		0.4000207982752942,
		0.7166859845435329,
		0.8638049360695644,
		0.12813701107845354,
		0.023020136272707888,
	}, // f1
	{
		3.0,
		21.0,
		147.625,
		1418.875,
		0.7283058761342613,
		0.5465314386542951,
		0.6669099775317243,
		0.9338589615364895,
		0.5001867053023433,
		0.5386382880093659,
		0.2823376058591222,
		0.2093618785272276,
		0.09423874880306415,
		0.01212612816116148,
	}, // f0:f1
}
Y_3WAY := []f64 {
	999999.26,
	999999.17,
	999998.96,
	1000000.44,
	1000001.4,
	1000002.25,
	1000000.53,
	999999.74,
	1000000.28,
	1000000.84,
	999998.62,
	1000002.68,
	999999.32,
	999999.27,
	1000000.52,
	1000001.69,
	1000002.12,
	1000003.26,
	1000001.53,
	1000000.37,
	1000001.72,
	1000002.56,
	1000001.15,
	1000005.03,
	1000000.49,
	1000000.37,
	1000001.17,
	1000003.2,
	1000002.55,
	1000005.75,
	1000000.67,
	1000000.16,
	1000000.99,
	1000004.53,
	1000001.11,
	1000005.75,
	1000000.9,
	1000002.16,
	999999.24,
	999998.7,
	1000001.55,
	999996.37,
	1000001.35,
	1000000.79,
	999999.79,
	999999.85,
	1000002.32,
	999998.13,
	1000003.0,
	1000001.58,
	1000003.9,
	1000003.21,
	1000003.23,
	1000003.5,
	1000001.91,
	1000002.35,
	1000004.57,
	1000001.79,
	1000002.22,
	1000005.01,
	1000000.99,
	1000000.37,
	1000003.64,
	1000003.42,
	1000002.57,
	1000006.4,
	1000003.99,
	1000003.04,
	1000003.53,
	1000004.59,
	1000005.28,
	1000006.04,
	999999.47,
	1000002.32,
	1000002.39,
	1000002.79,
	999999.86,
	1000002.85,
	1000001.88,
	999999.23,
	1000001.25,
	1000003.28,
	1000000.53,
	1000005.09,
}
W_3WAY := [][14]f64 {
	{
		1.0,
		6.0,
		4.988344047832385,
		6.343547619114291,
		4.718190212178662,
		0.07284666445301687,
		1.0,
		1.0,
		0.07284666445301687,
		0.07284666445301687,
		_RNAN,
		_RNAN,
		0.44020400074795896,
		0.018617209408778066,
	}, // f0
	{
		2.0,
		12.0,
		38.74158809527124,
		41.885395238777086,
		5.549655846542614,
		0.019655913926666765,
		0.6063448407321022,
		0.6777112134475173,
		0.04504857584872273,
		0.038684315886803544,
		0.35077346614741906,
		0.07287303135574982,
		0.4805040011823298,
		0.12841272108229568,
	}, // f1
	{
		1.0,
		6.0,
		9.447010714235741,
		27.072347618914595,
		2.093725490057334,
		0.1980539400600141,
		1.0,
		1.0,
		0.1980539400600141,
		0.1980539400600141,
		_RNAN,
		_RNAN,
		0.25868501379610076,
		0.03468049101848406,
	}, // f2
	{
		2.0,
		12.0,
		0.24225952383172145,
		11.012023809662095,
		0.13199727571556452,
		0.8775983193738968,
		0.8616592771043969,
		1.1765231999410484,
		0.8493039322893295,
		0.8775983193738968,
		0.8394484611591526,
		0.6456320679993534,
		0.0215259840767234,
		0.000920451002166217,
	}, // f0:f1
	{
		1.0,
		6.0,
		0.11366785716615352,
		2.040757143019622,
		0.3341931916444423,
		0.5842290060824673,
		1.0,
		1.0,
		0.5842290060824673,
		0.5842290060824673,
		_RNAN,
		_RNAN,
		0.05276018295199506,
		0.00043208553388086386,
	}, // f0:f2
	{
		2.0,
		12.0,
		13.980864285809776,
		37.17585238084922,
		2.256442834329504,
		0.14728198628255226,
		0.6432591482482393,
		0.7431479017164828,
		0.1732249148832846,
		0.165745203592753,
		0.4454165903069421,
		0.1324085326096643,
		0.2732947928794988,
		0.050484253392072076,
	}, // f1:f2
	{
		2.0,
		12.0,
		5.422850000165712,
		15.015099999832797,
		2.166958595104701,
		0.1572336077419244,
		0.9905143999375047,
		1.4763979396961087,
		0.1578612026186873,
		0.1572336077419244,
		0.9904235616735165,
		0.9762305822257135,
		0.26533238412688687,
		0.020206080468502113,
	}, // f0:f1:f2
}

@(private = "file")
_rel :: proc(got, want: f64) -> f64 {
	if got == want {return 0}
	if math.is_nan(got) && math.is_nan(want) {return 0}
	if math.is_nan(got) || math.is_nan(want) {return math.inf_f64(1)}
	return abs(got - want) / abs(want)
}

// worst relative error of the terms against [][14]f64 references
@(private = "file")
_rm_err :: proc(r: st.Rm_Anova_Result, ok: bool, want: [][14]f64, names: []string) -> f64 {
	if !ok || len(r.terms) != len(want) {return math.inf_f64(1)}
	e := 0.0
	for t, i in r.terms {
		if t.name != names[i] {return math.inf_f64(1)}
		got := [14]f64 {
			t.df,
			t.df2,
			t.sum_sq,
			t.sum_sq_error,
			t.f,
			t.p_value,
			t.gg_epsilon,
			t.hf_epsilon,
			t.p_gg,
			t.p_hf,
			t.mauchly_w,
			t.mauchly_p,
			t.partial_eta_squared,
			t.generalized_eta_squared,
		}
		for v, j in got {e = max(e, _rel(v, want[i][j]))}
	}
	return e
}

// the Bouton data in long format: y, subject, cycle, phase
@(private = "file")
_bouton_long :: proc() -> (y: []f64, subj, cycle, phase: []int) {
	y = make([]f64, 64, context.temp_allocator)
	subj = make([]int, 64, context.temp_allocator)
	cycle = make([]int, 64, context.temp_allocator)
	phase = make([]int, 64, context.temp_allocator)
	i := 0
	// phase-major order, as the published file, to show the order is free
	for p in 0 ..< 4 {
		for s in 0 ..< 8 {
			for c in 0 ..< 2 {
				y[i], subj[i], cycle[i], phase[i] = BOUTON[s][c][p], 101 + s, c + 1, p + 1
				i += 1
			}
		}
	}
	return
}

stats_repeated_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Repeated measures ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	TOL :: 1e-12

	// 1. one within factor: Nolen-Hoeksema
	{
		y := make([]f64, 125, context.temp_allocator)
		subj := make([]int, 125, context.temp_allocator)
		tm := make([]int, 125, context.temp_allocator)
		for row, s in NOLEN {
			for v, j in row {
				y[s * 5 + j], subj[s * 5 + j], tm[s * 5 + j] = v, s, j
			}
		}
		r, ok := st.anova_rm(y, subj, {tm}, {"time"})
		defer st.anova_rm_destroy(&r)
		e := _rm_err(r, ok, W_NH, {"time"})
		t := r.terms[0] if ok else {}
		// R's printed output, to its digits
		printed :=
			abs(t.f - 2.726) < 5e-4 &&
			abs(t.p_value - 0.0337) < 5e-5 &&
			abs(t.gg_epsilon - 0.617) < 5e-4 &&
			abs(t.hf_epsilon - 0.693) < 5e-4 &&
			abs(t.sum_sq - 94.3) < 0.05 &&
			abs(t.sum_sq_error - 830.1) < 0.05 &&
			abs(r.ss_subjects - 953.7) < 0.05
		expect(
			&passed,
			&total,
			e <= TOL && _rel(r.ss_subjects, 953.728) <= TOL && r.n_subjects == 25 && printed,
			fmt.tprintf(
				"anova_rm, one factor (Nolen-Hoeksema): F, p, epsilons, corrected p, Mauchly, eta squared against exact references (worst %.1e); R's printed F 2.726, p .0337, GG .617, HF .693",
				e,
			),
		)
	}

	// 2. two within factors: Bouton & Swartzentruber
	{
		y, subj, cycle, phase := _bouton_long()
		r, ok := st.anova_rm(y, subj, {cycle, phase}, {"cycle", "phase"})
		defer st.anova_rm_destroy(&r)
		e := _rm_err(r, ok, W_BOUTON, {"cycle", "phase", "cycle:phase"})
		printed :=
			ok &&
			_rel(r.terms[0].sum_sq, 110.25) <= TOL &&
			_rel(r.terms[0].sum_sq_error, 268.25) <= TOL &&
			_rel(r.terms[1].sum_sq, 283.375) <= TOL &&
			_rel(r.terms[1].sum_sq_error, 1928.125) <= TOL &&
			_rel(r.terms[2].sum_sq, 147.625) <= TOL &&
			_rel(r.terms[2].sum_sq_error, 1418.875) <= TOL &&
			_rel(r.ss_subjects, 8411.25) <= TOL &&
			abs(r.terms[0].p_value - 0.134) < 5e-4 &&
			abs(r.terms[1].p_value - 0.4) < 5e-4 &&
			abs(r.terms[2].p_value - 0.547) < 5e-4
		// a 1-df term is spherical
		one_df :=
			ok &&
			r.terms[0].gg_epsilon == 1 &&
			r.terms[0].p_gg == r.terms[0].p_value &&
			math.is_nan(r.terms[0].mauchly_w)
		expect(
			&passed,
			&total,
			e <= TOL && printed && one_df,
			fmt.tprintf(
				"anova_rm, cycle x phase (Bouton & Swartzentruber): all terms against exact references (worst %.1e); R's printed sums of squares and p-values; 1-df terms spherical",
				e,
			),
		)
	}

	// 3. three factors, values near 1e6
	{
		n := len(Y_3WAY)
		subj := make([]int, n, context.temp_allocator)
		f := [3][]int{}
		for &c in f {c = make([]int, n, context.temp_allocator)}
		for i in 0 ..< n {
			cell := i % 12
			subj[i] = i / 12
			f[0][i], f[1][i], f[2][i] = cell / 6, (cell / 2) % 3, cell % 2
		}
		r, ok := st.anova_rm(Y_3WAY, subj, f[:], {"a", "b", "c"})
		defer st.anova_rm_destroy(&r)
		e := _rm_err(r, ok, W_3WAY, {"a", "b", "c", "a:b", "a:c", "b:c", "a:b:c"})
		expect(
			&passed,
			&total,
			e <= TOL && _rel(r.ss_subjects, 122.4092619047789) <= TOL,
			fmt.tprintf(
				"anova_rm, 2 x 3 x 2 design with values near 1e6: every term against exact references (worst %.1e)",
				e,
			),
		)
	}

	// 4. DataFrame input and replicates
	{
		y, subj, cycle, phase := _bouton_long()
		df := w.dataframe_new()
		defer w.destroy_dataframe(&df)
		yc := w.column_new("score", .Float, 2 * len(y) + 1)
		ids := make([]string, 2 * len(y) + 1, context.temp_allocator)
		cyc := make([]string, 2 * len(y) + 1, context.temp_allocator)
		ph := make([]int, 2 * len(y) + 1, context.temp_allocator)
		// every value twice, as v - 1 and v + 1: the cell means are the data
		for k in 0 ..< 2 {
			for v, i in y {
				j := k * len(y) + i
				w.append_float(&yc, v - 1 if k == 0 else v + 1)
				ids[j] = fmt.tprintf("s%d", subj[i])
				cyc[j] = "first" if cycle[i] == 1 else "second"
				ph[j] = phase[i] * 10
			}
		}
		w.append_null(&yc) // a row with a null response is left out
		ids[2 * len(y)], cyc[2 * len(y)], ph[2 * len(y)] = "s101", "first", 10
		w.add_column(&df, yc)
		w.add_column(&df, w.column_from_strings("subject", ids))
		w.add_column(&df, w.column_from_strings("cycle", cyc))
		w.add_column(&df, w.column_from_ints("phase", ph))
		r, ok := st.anova_rm_from_df(&df, "score", "subject", {"cycle", "phase"}, aggregate = true)
		defer st.anova_rm_destroy(&r)
		e := _rm_err(r, ok, W_BOUTON, {"cycle", "phase", "cycle:phase"})
		_, dup := st.anova_rm_from_df(
			&df,
			"score",
			"subject",
			{"cycle", "phase"},
			allocator = context.temp_allocator,
		)
		_, bad1 := st.anova_rm_from_df(
			&df,
			"subject",
			"subject",
			{"cycle"},
			allocator = context.temp_allocator,
		)
		_, bad2 := st.anova_rm_from_df(
			&df,
			"score",
			"subject",
			{"nope"},
			allocator = context.temp_allocator,
		)
		s := st.anova_rm_summary(&r, context.temp_allocator)
		expect(
			&passed,
			&total,
			e <= 1e-12 &&
			!dup &&
			!bad1 &&
			!bad2 &&
			strings.contains(s, "cycle:phase") &&
			strings.contains(s, "Mauchly"),
			fmt.tprintf(
				"anova_rm_from_df: String and Int columns, replicates averaged with aggregate (worst %.1e), ok = false for replicates without it, a non-numeric response or a missing column; summary table",
				e,
			),
		)
	}

	// 5. anova_rm: invalid input and edge cases
	{
		ty := []f64{1, 2, 3, 4, 5, 6}
		_, m1 := st.anova_rm(
			ty,
			{1, 1, 2, 2, 3, 3},
			{{0, 1, 0, 0, 0, 1}},
			{"a"},
			allocator = context.temp_allocator,
		) // missing cell
		_, m2 := st.anova_rm(
			ty[:4],
			{1, 1, 2, 2},
			{{0, 0, 0, 0}},
			{"a"},
			allocator = context.temp_allocator,
		) // one level
		_, m3 := st.anova_rm(ty[:2], {1, 1}, {{0, 1}}, {"a"}, allocator = context.temp_allocator) // one subject
		_, m4 := st.anova_rm(
			ty,
			{1, 1, 2, 2, 3, 3},
			{{0, 1, 0, 1, 0, 1}},
			{"a", "b"},
			allocator = context.temp_allocator,
		)
		_, m5 := st.anova_rm(
			{1, 2, math.nan_f64(), 4},
			{1, 1, 2, 2},
			{{0, 1, 0, 1}},
			{"a"},
			allocator = context.temp_allocator,
		)
		_, m6 := st.anova_rm(
			ty,
			{1, 1, 2, 2, 3, 3},
			{{0, -1, 0, -1, 0, -1}},
			{"a"},
			allocator = context.temp_allocator,
		)
		// 3 subjects, 4 levels: Mauchly needs subjects - 1 >= df
		r, ok := st.anova_rm(
			{1, 3, 2, 5, 2, 2, 4, 7, 0, 3, 3, 4},
			{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3},
			{{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}},
			{"a"},
			allocator = context.temp_allocator,
		)
		few :=
			ok &&
			math.is_nan(r.terms[0].mauchly_w) &&
			r.terms[0].gg_epsilon >= 1.0 / 3 &&
			r.terms[0].gg_epsilon <= 1
		expect(
			&passed,
			&total,
			!m1 && !m2 && !m3 && !m4 && !m5 && !m6 && few,
			"anova_rm: ok = false for a missing cell, a single level, one subject, mismatched names, NaN, negative labels; Mauchly NaN when subjects - 1 < df",
		)
	}

	// 6. Friedman and Kendall's W
	{
		x := make([][]f64, 25, context.temp_allocator)
		for &row, i in x {row = NOLEN[i][:]}
		r1, ok1 := st.friedman(x)
		e1 := max(
			_rel(r1.statistic, 21.147902869757175),
			_rel(r1.p_value, 0.0002959871763297224),
			_rel(r1.kendall_w, 0.21147902869757174),
		)
		tied := [][]f64 {
			{2, 2, 1, 2},
			{2, 2, 2, 1},
			{4, 2, 3, 3},
			{1, 2, 4, 3},
			{3, 2, 1, 4},
			{4, 4, 4, 4},
			{1, 4, 4, 1},
			{2, 1, 2, 4},
			{2, 1, 3, 1},
			{1, 1, 2, 1},
			{3, 1, 1, 2},
			{4, 2, 3, 3},
		}
		r2, ok2 := st.friedman(tied)
		e2 := max(
			_rel(r2.statistic, 3.4615384615384617),
			_rel(r2.p_value, 0.32578482027520733),
			_rel(r2.kendall_w, 0.09615384615384616),
		)
		two := [][]f64 {
			{-0.91, -0.18},
			{0.87, 1.27},
			{1.13, 0.34},
			{-0.21, 1.02},
			{0, -1.14},
			{-1.52, 0.71},
			{-0.67, 0.43},
			{0.9, 0.22},
			{-0.81, -1.56},
		}
		r3, ok3 := st.friedman(two)
		e3 := max(_rel(r3.statistic, 0.1111111111111111), _rel(r3.p_value, 0.7388826803635272))
		r4, ok4 := st.friedman({{1, 1, 1}, {2, 2, 2}})
		_, b1 := st.friedman({{1, 2, 3}})
		_, b2 := st.friedman({{1, 2, 3}, {1, 2}})
		_, b3 := st.friedman({{1, 2, 3}, {1, 2, math.inf_f64(1)}})
		e := max(e1, e2, e3)
		expect(
			&passed,
			&total,
			ok1 &&
			ok2 &&
			ok3 &&
			r1.df == 4 &&
			r3.df == 1 &&
			e <= TOL &&
			ok4 &&
			math.is_nan(r4.statistic) &&
			!b1 &&
			!b2 &&
			!b3,
			fmt.tprintf(
				"friedman: statistic, p and Kendall's W with and without ties, two conditions, against exact references (worst %.1e); all tied gives NaN; ok = false for one subject, ragged rows, Inf",
				e,
			),
		)
	}

	// 7. Page's trend test
	{
		table := [][]f64 {
			{3, 4, 3},
			{2, 2, 4},
			{3, 3, 5},
			{1, 3, 2},
			{2, 3, 2},
			{2, 4, 5},
			{1, 2, 4},
			{3, 4, 4},
			{2, 4, 5},
			{1, 3, 4},
		}
		p1, ok1 := st.page_trend_test(table) // exact, ties as observed
		p2, _ := st.page_trend_test(table, method = .Asymptotic)
		x := make([][]f64, 25, context.temp_allocator)
		for &row, i in x {row = NOLEN[i][:]}
		p3, _ := st.page_trend_test(x) // 25 subjects: normal approximation
		p4, _ := st.page_trend_test(x, method = .Exact)
		ten := [][]f64 {
			{0.04, -0.64, 0.13, 0.26, 1.48, 0.0, 1.99, 0.89, 1.81, 3.03},
			{-1.42, 0.18, -0.93, -0.55, 0.83, 0.34, 1.27, 2.41, 1.82, 1.17},
			{-1.62, 0.27, 2.16, 0.48, 0.15, 1.11, 0.47, 0.84, 2.18, 0.3},
			{-1.59, 2.4, 0.81, 0.83, -0.09, 1.17, -1.69, 1.72, 1.55, 1.76},
		}
		pred := []int{3, 5, 1, 7, 8, 10, 4, 9, 2, 6}
		p5, ok5 := st.page_trend_test(ten, pred, .Exact)
		p6, _ := st.page_trend_test(ten, pred) // 10 conditions: normal approximation
		e := max(
			_rel(p1.p_value, 0.00038421480465376215),
			_rel(p2.p_value, 0.0012693433690751774),
			_rel(p3.p_value, 0.00011661697681536823),
			_rel(p4.p_value, 4.1499900665194156e-05),
			_rel(p5.p_value, 0.3237404652691866),
			_rel(p6.p_value, 0.31820388324170756),
		)
		_, b1 := st.page_trend_test({{1, 2, 3}})
		_, b2 := st.page_trend_test({{1, 2}, {2, 1}})
		_, b3 := st.page_trend_test(ten, {1, 2, 3, 4, 5, 6, 7, 8, 9, 9})
		eleven := [][]f64{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}}
		_, b4 := st.page_trend_test(eleven, method = .Exact)
		expect(
			&passed,
			&total,
			ok1 &&
			ok5 &&
			p1.statistic == 133.5 &&
			p3.statistic == 1217 &&
			p5.statistic == 1236 &&
			e <= TOL &&
			!b1 &&
			!b2 &&
			!b3 &&
			!b4,
			fmt.tprintf(
				"page_trend_test: L, exact p-values (ties as observed, predicted ranks, 10 conditions) against integer enumerations, normal approximation as scipy (worst %.1e); ok = false for one subject, two conditions, bad predicted ranks, Exact beyond 10 conditions",
				e,
			),
		)
	}

	fmt.printf("Repeated measures: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
