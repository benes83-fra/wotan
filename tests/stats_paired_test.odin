package tests

import w "../wotan/core"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"

// Paired tests of wotan/stats: sign test, McNemar, Bowker, marginal
// homogeneity (Stuart-Maxwell, Bhapkar) and Cochran's Q.
//
// - Published data: Student's sleep data (sign test), Agresti's presidential
//   approval table (McNemar), Stuart's unaided distance vision of 7477 women
//   (Bowker 19.11, Stuart-Maxwell 11.96), against exact rational statistics
//   and 50-digit mpmath chi-squared tails to 1e-12. statsmodels 0.13.5
//   agrees on these, but its marginal homogeneity p-value is 1 - cdf (0 below
//   about 1e-16) and it gives finite statistics for singular covariances.
// - Far tails: McNemar with 2 million discordant pairs (p = 4.5e-20), exact
//   binomial and chi-squared; Cochran's Q with p = 7.7e-26.
// - For 2 x 2 tables, Bowker, Stuart-Maxwell and Cochran's Q equal McNemar
//   without continuity correction.
// - Invalid input gives ok = false; undefined statistics give NaN.
// - paired_table (union of the categories of both columns, nulls dropped)
//   and cochran_q_from_df.

@(private = "file")
P_SLEEP1 := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
@(private = "file")
P_SLEEP2 := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}
@(private = "file")
APPROVAL := []f64{794, 150, 86, 570}
@(private = "file")
VISION := []f64{1520, 266, 124, 66, 234, 1512, 432, 78, 117, 362, 1772, 205, 36, 82, 179, 492}
@(private = "file")
Q12 := [][]f64 {
	{1, 1, 0},
	{1, 0, 0},
	{1, 1, 1},
	{0, 0, 0},
	{1, 0, 1},
	{1, 1, 0},
	{1, 0, 0},
	{1, 1, 0},
	{0, 1, 0},
	{1, 0, 0},
	{1, 1, 1},
	{1, 0, 0},
}

@(private = "file")
_perr :: proc(got, want: []f64) -> f64 {
	worst := 0.0
	for g, i in got {
		e := want[i]
		err: f64
		switch {
		case math.is_nan(e) || math.is_nan(g):
			err = 0 if math.is_nan(e) && math.is_nan(g) else math.inf_f64(1)
		case:
			err = abs(g - e) / max(abs(e), 1e-300)
		}
		worst = max(worst, err)
	}
	return worst
}

@(private = "file")
_terr :: proc(r: st.Test_Result, ok: bool, want: [3]f64) -> f64 {
	if !ok {return math.inf_f64(1)}
	got := [3]f64{r.statistic, r.p_value, r.df}
	w := want
	return _perr(got[:], w[:])
}

@(private = "file")
_serr :: proc(r: st.Sign_Test_Result, ok: bool, want: [2]f64, npos, nneg, nzero: int) -> f64 {
	if !ok || r.n_pos != npos || r.n_neg != nneg || r.n_zero != nzero {return math.inf_f64(1)}
	got := [2]f64{r.statistic, r.p_value}
	w := want
	return _perr(got[:], w[:])
}

stats_paired_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Paired tests ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	check :: proc(passed, total: ^int, worst: f64, what: string) {
		expect(passed, total, worst <= 1e-12, fmt.tprintf("%s (worst %.1e)", what, worst))
	}

	// 1. sign test
	{
		e := 0.0
		e = max(e, _serr(st.sign_test_paired(P_SLEEP2, P_SLEEP1), {4.5, 0.00390625}, 9, 0, 1))
		e = max(
			e,
			_serr(
				st.sign_test_paired(P_SLEEP2, P_SLEEP1, alternative = .Greater),
				{4.5, 0.001953125},
				9,
				0,
				1,
			),
		)
		e = max(
			e,
			_serr(st.sign_test_paired(P_SLEEP2, P_SLEEP1, alternative = .Less), {4.5, 1}, 9, 0, 1),
		)
		x := make([]f64, 1000)
		defer delete(x)
		for i in 1 ..= 1000 {x[i - 1] = f64((i * 7919) % 1009) / 1009}
		e = max(e, _serr(st.sign_test(x, 0.47), {31, 0.053677849645010205}, 531, 469, 0))
		e = max(e, _serr(st.sign_test(x, 0.47, .Less), {31, 0.9768544013197509}, 531, 469, 0))
		e = max(e, _serr(st.sign_test(x, 0.47, .Greater), {31, 0.026838924822505102}, 531, 469, 0))
		check(
			&passed,
			&total,
			e,
			"sign test: sleep data (paired, three alternatives, a zero difference dropped) and n = 1000 against exact binomial tails",
		)
	}

	// 2. McNemar
	{
		e := 0.0
		e = max(e, _terr(st.mcnemar(APPROVAL), {86, 3.715936139571442e-05, 0}))
		e = max(
			e,
			_terr(
				st.mcnemar(APPROVAL, exact = false),
				{16.81779661016949, 4.114562281345945e-05, 1},
			),
		)
		e = max(
			e,
			_terr(
				st.mcnemar(APPROVAL, exact = false, correction = false),
				{17.35593220338983, 3.099293441045216e-05, 1},
			),
		)
		big := []f64{5, 1010000, 997000, 7}
		e = max(e, _terr(st.mcnemar(big), {997000, 4.487773837090558e-20, 0}))
		e = max(
			e,
			_terr(st.mcnemar(big, exact = false), {84.19232735426009, 4.4890943503963894e-20, 1}),
		)
		small := []f64{3, 30, 2, 9}
		e = max(e, _terr(st.mcnemar(small), {2, 2.4633482098579407e-07, 0}))
		e = max(
			e,
			_terr(
				st.mcnemar(small, exact = false, correction = false),
				{24.5, 7.430983723414128e-07, 1},
			),
		)
		check(
			&passed,
			&total,
			e,
			"McNemar: approval table and 2 million discordant pairs (p = 4.5e-20), exact and chi-squared with and without correction",
		)
	}

	// 3. Bowker and marginal homogeneity
	{
		e := 0.0
		e = max(e, _terr(st.bowker(VISION), {19.10655021526677, 0.003987419840428578, 6}))
		e = max(
			e,
			_terr(st.marginal_homogeneity(VISION), {11.956569622982556, 0.007533425054800539, 3}),
		)
		e = max(
			e,
			_terr(
				st.marginal_homogeneity(VISION, .Bhapkar),
				{11.975720155525675, 0.007466797469723956, 3},
			),
		)
		uncorr := [3]f64{17.35593220338983, 3.099293441045216e-05, 1}
		e = max(e, _terr(st.bowker(APPROVAL), uncorr))
		e = max(e, _terr(st.marginal_homogeneity(APPROVAL), uncorr))
		e = max(
			e,
			_terr(
				st.cochran_q({{1, 1}, {1, 0}, {0, 1}, {0, 0}, {1, 0}}),
				{1.0 / 3, 0.563702861650773, 1},
			),
		)
		check(
			&passed,
			&total,
			e,
			"Bowker, Stuart-Maxwell and Bhapkar on Stuart's vision data; 2 x 2 tables give McNemar without correction",
		)
	}

	// 4. Cochran's Q
	{
		e := 0.0
		e = max(e, _terr(st.cochran_q(Q12), {8.222222222222221, 0.016389553790213597, 2}))
		g := make([][]f64, 200)
		defer {
			for r in g {delete(r)}
			delete(g)
		}
		for s in 0 ..< 200 {
			g[s] = make([]f64, 4)
			for t in 0 ..< 4 {g[s][t] = 1 if (s * 7 + t * 3) % 5 < t + 1 else 0}
		}
		e = max(e, _terr(st.cochran_q(g), {120, 7.716790355634159e-26, 3}))
		check(&passed, &total, e, "Cochran's Q: 12 x 3 table and 200 x 4 (p = 7.7e-26)")
	}

	// 5. undefined statistics and invalid input
	{
		z, zok := st.sign_test([]f64{1, 1, 1}, 1)
		und := zok && z.n_zero == 3 && math.is_nan(z.p_value)
		m0, m0ok := st.mcnemar([]f64{4, 0, 0, 5})
		und = und && m0ok && m0.statistic == 0 && m0.p_value == 1
		m1, m1ok := st.mcnemar([]f64{4, 0, 0, 5}, exact = false)
		und = und && m1ok && math.is_nan(m1.statistic) && math.is_nan(m1.p_value)
		// a category that never occurs: singular covariance
		h, hok := st.marginal_homogeneity([]f64{5, 2, 0, 1, 6, 0, 0, 0, 0})
		und = und && hok && math.is_nan(h.statistic) && math.is_nan(h.p_value)
		b, bok := st.bowker([]f64{5, 0, 0, 7})
		und = und && bok && b.statistic == 0 && b.p_value == 1 && b.df == 1
		q, qok := st.cochran_q({{1, 1, 1}, {0, 0, 0}})
		und = und && qok && math.is_nan(q.statistic)

		_, i1 := st.sign_test([]f64{1, math.nan_f64()})
		_, i2 := st.sign_test_paired([]f64{1, 2}, []f64{1})
		_, i3 := st.mcnemar([]f64{1, 2, 3})
		_, i4 := st.mcnemar([]f64{1, -2, 3, 4})
		_, i5 := st.mcnemar([]f64{1, 2.5, 3, 4})
		_, i6 := st.bowker([]f64{1, 2, 3, 4, 5, 6})
		_, i7 := st.bowker([]f64{4})
		_, i8 := st.marginal_homogeneity([]f64{0, 0, 0, 0})
		_, i9 := st.cochran_q({{1, 0}, {1}})
		_, i10 := st.cochran_q({{1, 2}, {0, 1}})
		_, i11 := st.cochran_q({{1}, {0}})
		_, i12 := st.sign_test(nil)
		inv := !(i1 || i2 || i3 || i4 || i5 || i6 || i7 || i8 || i9 || i10 || i11 || i12)
		expect(
			&passed,
			&total,
			und && inv,
			"undefined statistics give NaN (no informative pair, no discordant pair, singular covariance, constant rows); invalid input gives ok = false (12 cases)",
		)
	}

	// 6. DataFrame helpers
	{
		df := w.dataframe_new()
		defer w.destroy_dataframe(&df)
		before := w.column_new("before", .String, 8)
		after := w.column_new("after", .String, 8)
		bv := [8]string{"low", "mid", "mid", "low", "", "high", "low", "mid"}
		av := [8]string{"low", "top", "high", "mid", "low", "high", "", "mid"}
		for i in 0 ..< 8 {
			if bv[i] == "" {w.append_null(&before)} else {w.append_string(&before, bv[i])}
			if av[i] == "" {w.append_null(&after)} else {w.append_string(&after, av[i])}
		}
		w.add_column(&df, before)
		w.add_column(&df, after)
		w.add_column(&df, w.column_from_ints("n1", []int{1, 2, 2, 1, 3, 3, 1, 2}))
		w.add_column(&df, w.column_from_ints("n2", []int{1, 2, 4, 2, 1, 3, 1, 2}))
		a := w.column_new("a", .Bool, 8)
		for v, i in ([8]bool{true, true, false, true, false, true, true, false}) {
			if i == 2 {w.append_null(&a)} else {w.append_bool(&a, v)}
		}
		w.add_column(&df, a)
		w.add_column(
			&df,
			w.column_from_bools("b", []bool{true, false, true, false, false, true, true, true}),
		)
		w.add_column(&df, w.column_from_ints("c", []int{0, 0, 1, 0, 0, 1, 1, 1}))

		t, tok := st.paired_table(&df, "before", "after")
		defer st.table_destroy(&t)
		tab_ok :=
			tok &&
			t.rows == 4 &&
			t.cols == 4 &&
			slice.equal(t.row_labels, []string{"high", "low", "mid", "top"}) &&
			slice.equal(t.col_labels, t.row_labels) &&
			slice.equal(t.counts, []f64{1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0})
		ti, iok := st.paired_table(&df, "n1", "n2")
		defer st.table_destroy(&ti)
		tab_ok =
			tab_ok &&
			iok &&
			slice.equal(ti.row_labels, []string{"1", "2", "3", "4"}) &&
			slice.equal(ti.counts, []f64{2, 1, 0, 0, 0, 2, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0})
		q, qok := st.cochran_q_from_df(&df, []string{"a", "b", "c"})
		qd, _ := st.cochran_q(
			{{1, 1, 0}, {1, 0, 0}, {1, 0, 0}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
		)
		q_ok := qok && q == qd
		_, m1 := st.paired_table(&df, "before", "n1")
		_, m2 := st.paired_table(&df, "before", "nope")
		_, m3 := st.cochran_q_from_df(&df, []string{"a", "before"})
		_, m4 := st.cochran_q_from_df(&df, []string{"a"})
		expect(
			&passed,
			&total,
			tab_ok && q_ok && !m1 && !m2 && !m3 && !m4,
			"paired_table (categories of both columns, nulls dropped, String and Int) and cochran_q_from_df; mixed or missing columns give ok = false",
		)
	}

	fmt.printf("Paired tests: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
