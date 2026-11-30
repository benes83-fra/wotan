package tests

import w "../wotan/core"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Agreement between raters and Dunn's test in wotan/stats.
//
// - Cohen's kappa: the SAS PROC FREQ example of statsmodels' tests
//   (unweighted and Cicchetti-Allison weights: kappa, ASE, confidence
//   limits, ASE under H0, z, p) and R's irr::kappa2 on the anxiety data
//   (unweighted, "equal" and "squared" weights) through DataFrame columns.
//   References are exact rational values with 50-digit mpmath tails; the
//   tolerance is 1e-12. A 4 x 4 table with p = 6.5e-152 and one of 2.3
//   million subjects whose kappa (0.045) comes from heavily cancelling
//   agreement terms.
// - Fleiss' kappa: Wikipedia's example (0.210) and R's irr::kappam.fleiss
//   on Fleiss' diagnoses data (0.4302445, z = 17.65183) through DataFrame
//   columns; Randolph's free-marginal kappa against the values of
//   Randolph's online calculator quoted in statsmodels' tests.
// - Krippendorff's alpha: Wikipedia's example (nominal 0.691358, interval
//   0.810845) and Krippendorff's (2011) four-coder example (nominal 0.743,
//   ordinal 0.815, interval 0.849, ratio 0.797), with missing values;
//   DataFrame input with nulls and String columns.
// - Dunn's test: the Pooh / Piglet / Tigger Likert data of the R Companion
//   (FSA::dunnTest z -3.7702412, p 1.630898e-4, Benjamini-Hochberg
//   0.0004892695, 0.0015085149; PMCMRplus with Holm 0.00049, 0.00201).
// - Conventions: NaN where a statistic is undefined, ok = false for
//   invalid input.

@(private = "file")
T10 := []f64{0, 4, 1, 0, 8, 0, 0, 1, 5}
@(private = "file")
ANX2 := []int{3, 6, 4, 6, 2, 4, 2, 4, 3, 3, 2, 3, 3, 3, 2, 2, 1, 3, 3, 4}
@(private = "file")
ANX3 := []int{2, 1, 4, 4, 3, 2, 1, 6, 1, 1, 1, 2, 3, 3, 1, 1, 3, 3, 2, 2}
@(private = "file")
WIKI_FLEISS := [][]f64 {
	{0, 0, 0, 0, 14},
	{0, 2, 6, 4, 2},
	{0, 0, 3, 5, 6},
	{0, 3, 9, 2, 0},
	{2, 2, 8, 1, 1},
	{7, 7, 0, 0, 0},
	{3, 2, 6, 3, 0},
	{2, 5, 3, 2, 2},
	{6, 5, 2, 1, 0},
	{0, 2, 2, 3, 7},
}
@(private = "file")
DIAGNOSES := [30][6]int {
	{4, 4, 4, 4, 4, 4},
	{2, 2, 2, 5, 5, 5},
	{2, 3, 3, 3, 3, 5},
	{5, 5, 5, 5, 5, 5},
	{2, 2, 2, 4, 4, 4},
	{1, 1, 3, 3, 3, 3},
	{3, 3, 3, 3, 5, 5},
	{1, 1, 3, 3, 3, 4},
	{1, 1, 4, 4, 4, 4},
	{5, 5, 5, 5, 5, 5},
	{1, 4, 4, 4, 4, 4},
	{1, 2, 4, 4, 4, 4},
	{2, 2, 2, 3, 3, 3},
	{1, 4, 4, 4, 4, 4},
	{2, 2, 4, 4, 4, 5},
	{3, 3, 3, 3, 3, 5},
	{1, 1, 1, 4, 5, 5},
	{1, 1, 1, 1, 1, 2},
	{2, 2, 4, 4, 4, 4},
	{1, 3, 3, 5, 5, 5},
	{5, 5, 5, 5, 5, 5},
	{2, 4, 4, 4, 4, 4},
	{2, 2, 4, 5, 5, 5},
	{1, 1, 4, 4, 4, 4},
	{1, 4, 4, 4, 4, 5},
	{2, 2, 2, 2, 2, 4},
	{1, 1, 1, 1, 5, 5},
	{2, 2, 4, 4, 4, 4},
	{1, 3, 3, 3, 3, 3},
	{5, 5, 5, 5, 5, 5},
}
@(private = "file")
NA :: 0h7FF8000000000000
// Wikipedia's reliability data, one row per unit (coders A, B, C)
@(private = "file")
WIKI_ALPHA := [][]f64 {
	{NA, 1, NA},
	{NA, NA, NA},
	{NA, 2, 2},
	{NA, 1, 1},
	{NA, 3, 3},
	{3, 3, 4},
	{4, 4, 4},
	{1, 3, NA},
	{2, NA, 2},
	{1, NA, 1},
	{1, NA, 1},
	{3, NA, 3},
	{3, NA, 3},
	{NA, NA, NA},
	{3, NA, 4},
}
// Krippendorff (2011), four coders, twelve units
@(private = "file")
KRIPP_2011 := [][]f64 {
	{1, 1, NA, 1},
	{2, 2, 3, 2},
	{3, 3, 3, 3},
	{3, 3, 3, 3},
	{2, 2, 2, 2},
	{1, 2, 3, 4},
	{4, 4, 4, 4},
	{1, 1, 2, 1},
	{2, 2, 2, 2},
	{NA, 5, 5, 5},
	{NA, NA, 1, 1},
	{NA, 3, NA, NA},
}
@(private = "file")
POOH := []f64{3, 5, 4, 4, 4, 4, 4, 4, 5, 5}
@(private = "file")
PIGLET := []f64{2, 4, 2, 2, 1, 2, 3, 2, 2, 3}
@(private = "file")
TIGGER := []f64{4, 4, 4, 4, 5, 3, 5, 4, 4, 3}

@(private = "file")
_aerr :: proc(got, want: []f64) -> f64 {
	worst := 0.0
	for g, i in got {
		e := want[i]
		err: f64
		switch {
		case math.is_nan(e) || math.is_nan(g):
			err = 0 if math.is_nan(e) && math.is_nan(g) else math.inf_f64(1)
		case math.is_inf(e) || e == 0:
			err = 0 if g == e else math.inf_f64(1)
		case:
			err = abs(g - e) / abs(e)
		}
		worst = max(worst, err)
	}
	return worst
}

@(private = "file")
_kerr :: proc(r: st.Kappa_Result, ok: bool, want: [8]f64) -> f64 {
	if !ok {return math.inf_f64(1)}
	got := [8]f64 {
		r.kappa,
		r.std_error,
		r.std_error0,
		r.statistic,
		r.p_value,
		r.ci_low,
		r.ci_high,
		r.kappa_max,
	}
	w := want
	return _aerr(got[:], w[:])
}

@(private = "file")
_ferr :: proc(r: st.Fleiss_Result, ok: bool, want: [4]f64) -> f64 {
	if !ok {return math.inf_f64(1)}
	got := [4]f64{r.kappa, r.std_error, r.statistic, r.p_value}
	w := want
	return _aerr(got[:], w[:])
}

@(private = "file")
_derr :: proc(r: st.Dunn_Result, ok: bool, want: []f64) -> f64 {
	if !ok {return math.inf_f64(1)}
	got := make([dynamic]f64, context.temp_allocator)
	for v in r.mean_ranks {append(&got, v)}
	for e in r.pairs {append(&got, e.diff, e.std_error, e.statistic, e.p_value, e.p_adjusted)}
	if len(got) != len(want) {return math.inf_f64(1)}
	return _aerr(got[:], want)
}

// rounds v to d decimals, for printed published values
@(private = "file")
_rd :: proc(v: f64, d: int) -> f64 {
	s := math.pow(10, f64(d))
	return math.round(v * s) / s
}

stats_agreement_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Agreement and Dunn's test ===")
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

	// 1. Cohen's kappa on tables
	{
		e := 0.0
		r, ok := st.cohen_kappa(T10)
		e = max(
			e,
			_kerr(
				r,
				ok,
				{
					0.4841628959276018,
					0.1380135783058146,
					0.1483982818901329,
					3.2625909799013253,
					0.0011039873017298172,
					0.21366125307070669,
					0.7546645387844969,
					0.5701357466063348,
				},
			),
		)
		// SAS prints 0.4842, 0.1380, 0.2137, 0.7547; 0.1484, 3.2626, 0.0006, 0.0011
		sas :=
			_rd(r.kappa, 4) == 0.4842 &&
			_rd(r.std_error, 4) == 0.1380 &&
			_rd(r.ci_low, 4) == 0.2137 &&
			_rd(r.ci_high, 4) == 0.7547 &&
			_rd(r.std_error0, 4) == 0.1484 &&
			_rd(r.statistic, 4) == 3.2626 &&
			_rd(r.p_value, 4) == 0.0011
		rg, okg := st.cohen_kappa(T10, alternative = .Greater)
		sas = sas && okg && _rd(rg.p_value, 4) == 0.0006
		e = max(e, _aerr([]f64{rg.p_value}, []f64{0.0005519936508649086}))
		rl, okl := st.cohen_kappa(T10, .Linear)
		e = max(
			e,
			_kerr(
				rl,
				okl,
				{
					0.4701195219123506,
					0.1457460451419257,
					0.1425850776247316,
					3.2971158675499965,
					0.000976831939947516,
					0.18446252254502735,
					0.7557765212796739,
					0.5701357466063348,
				},
			),
		)
		// SAS: 0.4701, 0.1457, 0.1845, 0.7558; 0.1426, 3.2971, 0.0010
		sas =
			sas &&
			_rd(rl.kappa, 4) == 0.4701 &&
			_rd(rl.std_error, 4) == 0.1457 &&
			_rd(rl.ci_low, 4) == 0.1845 &&
			_rd(rl.ci_high, 4) == 0.7558 &&
			_rd(rl.std_error0, 4) == 0.1426 &&
			_rd(rl.statistic, 4) == 3.2971 &&
			_rd(rl.p_value, 4) == 0.0010
		check(
			&passed,
			&total,
			e if sas else math.inf_f64(1),
			"cohen_kappa: SAS example, unweighted and linear weights, against exact references and SAS's printed values",
		)
	}
	{
		e := 0.0
		far := make([]f64, 16, context.temp_allocator)
		near0 := make([]f64, 16, context.temp_allocator)
		for i in 0 ..< 4 {
			for j in 0 ..< 4 {
				far[i * 4 + j] = 200 if i == j else f64(10 * (1 + i + 2 * j))
				near0[i * 4 + j] = f64((i * 4 + j) * 37 % 101 * 1000 + 17 * i + 3 * j)
			}
		}
		want_far := [3][8]f64 {
			{
				0.3963162510963538,
				0.017471002148767175,
				0.01509575599366768,
				26.253488150086643,
				6.521329463689363e-152,
				0.3620737161109483,
				0.4305587860817594,
				0.9268262122541034,
			},
			{
				0.3953313253012048,
				0.020099430675562885,
				0.018740898843806527,
				21.094576551319122,
				8.920055280027097e-99,
				0.355937165067342,
				0.4347254855350676,
				0.9268262122541034,
			},
			{
				0.39441930618401205,
				0.025798450333678388,
				0.025972139332172704,
				15.186246351890983,
				4.3619277778025354e-52,
				0.3438552726730571,
				0.44498333969496706,
				0.9268262122541034,
			},
		}
		want_near0 := [3][8]f64 {
			{
				0.04497117221978778,
				0.0006952662499446489,
				0.0006820496832083424,
				65.93533187823598,
				0,
				0.043608475410230045,
				0.04633386902934552,
				0.8477003156080731,
			},
			{
				-0.08458167226743361,
				0.0008222706766146234,
				0.0008099948983325293,
				-104.4224753039248,
				0,
				-0.08619329317914166,
				-0.08297005135572558,
				0.8477003156080731,
			},
			{
				-0.1419859605485862,
				0.001067939051959675,
				0.0011493305880928846,
				-123.53796376740252,
				0,
				-0.14407908262811103,
				-0.1398928384690614,
				0.8477003156080731,
			},
		}
		for wt in st.Kappa_Weights {
			r, ok := st.cohen_kappa(far, wt)
			e = max(e, _kerr(r, ok, want_far[int(wt)]))
			r, ok = st.cohen_kappa(near0, wt)
			e = max(e, _kerr(r, ok, want_near0[int(wt)]))
		}
		r, ok := st.cohen_kappa(far, .Quadratic, []f64{0, 1, 1, 4}, .Greater, 0.9)
		e = max(
			e,
			_kerr(
				r,
				ok,
				{
					0.3222638814497411,
					0.026538571300659626,
					0.026012647270339202,
					12.38873837409086,
					1.5036868649579654e-35,
					0.28825333385206375,
					math.inf_f64(1),
					0.9268262122541034,
				},
			),
		)
		check(
			&passed,
			&total,
			e,
			"cohen_kappa: far tail (p = 6.5e-152), 2.3 million subjects with cancelling terms, three weightings, scores, one-sided",
		)
	}

	// 2. Cohen's kappa from DataFrame columns: irr::kappa2 on the anxiety data
	{
		df := w.dataframe_new()
		defer w.destroy_dataframe(&df)
		r2 := w.column_new("rater2", .Int, 21)
		r3 := w.column_new("rater3", .Int, 21)
		for i in 0 ..< 20 {
			w.append_int(&r2, ANX2[i])
			w.append_int(&r3, ANX3[i])
		}
		w.append_int(&r2, 5) // a row with a null is left out
		w.append_null(&r3)
		w.add_column(&df, r2)
		w.add_column(&df, r3)
		want := [3][8]f64 {
			{
				-0.006289308176100629,
				0.10157283828529293,
				0.10411607291563317,
				-0.06040669802439582,
				0.9518317241493333,
				-0.20536841302278588,
				0.19278979667058463,
				0.6226415094339622,
			},
			{
				0.14590747330960854,
				0.116414142536501,
				0.11377052217361533,
				1.2824716853013278,
				0.19967723141926466,
				-0.08226005335304573,
				0.3740749999722628,
				0.6226415094339622,
			},
			{
				0.25203252032520324,
				0.18705199631621866,
				0.17533288924319604,
				1.437451475379618,
				0.15058975135652186,
				-0.11458265569090413,
				0.6186476963413107,
				0.6226415094339622,
			},
		}
		// irr prints kappa, z and p to 7 significant digits
		irr := [3][3]f64 {
			{-0.006289308, -0.0604067, 0.9518317},
			{0.1459075, 1.282472, 0.1996772},
			{0.2520325, 1.437451, 0.1505898},
		}
		e := 0.0
		irr_ok := true
		for wt in st.Kappa_Weights {
			r, ok := st.cohen_kappa_from_df(&df, "rater2", "rater3", wt)
			e = max(e, _kerr(r, ok, want[int(wt)]))
			got := [3]f64{r.kappa, r.statistic, r.p_value}
			for v, i in got {
				irr_ok =
					irr_ok && abs(v - irr[int(wt)][i]) <= 6e-7 * max(abs(irr[int(wt)][i]), 0.1)
			}
		}
		_, m1 := st.cohen_kappa_from_df(&df, "rater2", "nope")
		check(
			&passed,
			&total,
			e if irr_ok && !m1 else math.inf_f64(1),
			"cohen_kappa_from_df: irr::kappa2 on the anxiety data (unweighted, equal, squared), nulls left out",
		)
	}

	// 3. Fleiss' kappa
	{
		e := 0.0
		r, ok := st.fleiss_kappa(WIKI_FLEISS)
		e = max(
			e,
			_ferr(
				r,
				ok,
				{
					0.20993070442195524,
					0.01696506922439313,
					12.374291059190467,
					3.60059432346653e-35,
				},
			),
		)
		pub := ok && _rd(r.kappa, 3) == 0.210
		rr, okr := st.fleiss_kappa(WIKI_FLEISS, .Randolph)
		e = max(
			e,
			_ferr(rr, okr, {0.22252747252747251, math.nan_f64(), math.nan_f64(), math.nan_f64()}),
		)
		// Randolph's calculator: fixed- and free-marginal kappa
		rand_tables := [3][][]f64 {
			{{7, 1}, {3, 5}},
			{{6, 1, 0}, {0, 7, 0}},
			{{6.99, 0.01}, {6.99, 0.01}},
		}
		rand_want := [3][2]f64 {
			{0.1619047619047619, 0.21428571428571427},
			{0.7083333333333334, 0.7857142857142857},
			{-0.16666666666666666, 0.9933428571428572},
		}
		rand_pub := [3][2]f64{{0.161905, 0.214286}, {0.708333, 0.785714}, {-0.166667, 0.993343}}
		for t, i in rand_tables {
			a, _ := st.fleiss_kappa(t)
			b, _ := st.fleiss_kappa(t, .Randolph)
			e = max(e, _aerr([]f64{a.kappa, b.kappa}, rand_want[i][:]))
			pub = pub && _rd(a.kappa, 6) == rand_pub[i][0] && _rd(b.kappa, 6) == rand_pub[i][1]
		}
		// 30 subjects, 10 raters, 4 categories
		pats := [3][4]f64{{4, 3, 2, 1}, {7, 1, 1, 1}, {10, 0, 0, 0}}
		rows := make([][]f64, 30, context.temp_allocator)
		for i in 0 ..< 30 {
			rows[i] = make([]f64, 4, context.temp_allocator)
			p := pats[i % 3]
			s := (i * i) % 4
			for j in 0 ..< 4 {rows[i][j] = p[(j + s) % 4]}
		}
		r, ok = st.fleiss_kappa(rows)
		e = max(
			e,
			_ferr(
				r,
				ok,
				{
					0.3367060146149522,
					0.018277998810368144,
					18.42138289362163,
					8.851299831521477e-76,
				},
			),
		)
		rr, okr = st.fleiss_kappa(rows, .Randolph)
		e = max(e, _aerr([]f64{rr.kappa}, []f64{0.41728395061728396}))
		check(
			&passed,
			&total,
			e if pub else math.inf_f64(1),
			"fleiss_kappa: Wikipedia's example (0.210), Randolph's calculator, 30 x 10 raters (p = 8.9e-76), against exact references",
		)
	}
	{
		// irr::kappam.fleiss(diagnoses): Kappa = 0.4302445, z = 17.65183
		df := w.dataframe_new()
		defer w.destroy_dataframe(&df)
		names := [6]string{"r1", "r2", "r3", "r4", "r5", "r6"}
		for j in 0 ..< 6 {
			c := w.column_new(names[j], .Int, 31)
			for i in 0 ..< 30 {w.append_int(&c, DIAGNOSES[i][j])}
			if j == 2 {w.append_null(&c)} else {w.append_int(&c, 1)} 	// left out
			w.add_column(&df, c)
		}
		r, ok := st.fleiss_kappa_from_df(&df, names[:])
		e := _ferr(
			r,
			ok,
			{0.43024452006014086, 0.024373932099411157, 17.651830582991366, 9.851070940926511e-70},
		)
		irr_ok := _rd(r.kappa, 7) == 0.4302445 && _rd(r.statistic, 5) == 17.65183
		rr, _ := st.fleiss_kappa_from_df(&df, names[:], .Randolph)
		e = max(e, _aerr([]f64{rr.kappa}, []f64{0.4444444444444444}))
		_, m1 := st.fleiss_kappa_from_df(&df, []string{"r1"})
		check(
			&passed,
			&total,
			e if irr_ok && !m1 else math.inf_f64(1),
			"fleiss_kappa_from_df: irr::kappam.fleiss on Fleiss' diagnoses data (0.4302445, z = 17.65183), rows with a null left out",
		)
	}

	// 4. Krippendorff's alpha
	{
		e := 0.0
		pub := true
		wiki := [4]f64 {
			0.691358024691358,
			0.8067214199413152,
			0.8108448928121059,
			0.8089436707842471,
		}
		k2011 := [4]f64 {
			0.743421052631579,
			0.8153875037548813,
			0.8491071428571428,
			0.797402774711612,
		}
		k2011_pub := [4]f64{0.743, 0.815, 0.849, 0.797}
		for m in st.Alpha_Metric {
			a, ok := st.krippendorff_alpha(WIKI_ALPHA, m)
			e = max(e, _aerr([]f64{a}, []f64{wiki[int(m)]}) if ok else math.inf_f64(1))
			b, okb := st.krippendorff_alpha(KRIPP_2011, m)
			e = max(e, _aerr([]f64{b}, []f64{k2011[int(m)]}) if okb else math.inf_f64(1))
			pub = pub && _rd(b, 3) == k2011_pub[int(m)]
		}
		pub = pub && _rd(wiki[0], 6) == 0.691358 && _rd(wiki[2], 6) == 0.810845
		// 500 units, 5 coders, missing values
		units := make([][]f64, 500, context.temp_allocator)
		for u in 0 ..< 500 {
			units[u] = make([]f64, 5, context.temp_allocator)
			for c in 0 ..< 5 {
				units[u][c] =
					math.nan_f64() if (u + c) % 6 == 0 else f64((u * 3 + (c if u % 4 == 0 else 0)) % 7)
			}
		}
		big := [4]f64 {
			0.7202215233058292,
			0.7362633161904456,
			0.7362670892784161,
			0.730015204828767,
		}
		for m in st.Alpha_Metric {
			a, ok := st.krippendorff_alpha(units, m)
			e = max(e, _aerr([]f64{a}, []f64{big[int(m)]}) if ok else math.inf_f64(1))
		}
		check(
			&passed,
			&total,
			e if pub else math.inf_f64(1),
			"krippendorff_alpha: Wikipedia's and Krippendorff's (2011) examples, four metrics, 500 units with missing values",
		)
	}
	{
		// DataFrame input: one column per coder, nulls missing; String columns nominal only
		df := w.dataframe_new()
		defer w.destroy_dataframe(&df)
		labels := [5]string{"a", "b", "c", "d", "e"}
		for c in 0 ..< 4 {
			num := w.column_new(fmt.tprintf("n%d", c), .Float, 12)
			str := w.column_new(fmt.tprintf("s%d", c), .String, 12)
			for u in 0 ..< 12 {
				v := KRIPP_2011[u][c]
				if math.is_nan(v) {
					w.append_null(&num)
					w.append_null(&str)
				} else {
					w.append_float(&num, v)
					w.append_string(&str, labels[int(v) - 1])
				}
			}
			w.add_column(&df, num)
			w.add_column(&df, str)
		}
		ns := []string{"n0", "n1", "n2", "n3"}
		ss := []string{"s0", "s1", "s2", "s3"}
		e := 0.0
		k2011 := [4]f64 {
			0.743421052631579,
			0.8153875037548813,
			0.8491071428571428,
			0.797402774711612,
		}
		for m in st.Alpha_Metric {
			a, ok := st.krippendorff_alpha_from_df(&df, ns, m)
			e = max(e, _aerr([]f64{a}, []f64{k2011[int(m)]}) if ok else math.inf_f64(1))
		}
		a, ok := st.krippendorff_alpha_from_df(&df, ss)
		e = max(e, _aerr([]f64{a}, []f64{k2011[0]}) if ok else math.inf_f64(1))
		_, m1 := st.krippendorff_alpha_from_df(&df, ss, .Interval)
		_, m2 := st.krippendorff_alpha_from_df(&df, []string{"n0", "s1"})
		_, m3 := st.krippendorff_alpha_from_df(&df, []string{"n0"})
		check(
			&passed,
			&total,
			e if !m1 && !m2 && !m3 else math.inf_f64(1),
			"krippendorff_alpha_from_df: numeric columns with nulls (four metrics) and String columns (nominal)",
		)
	}

	// 5. Dunn's test
	{
		e := 0.0
		samples := [][]f64{POOH, PIGLET, TIGGER}
		r, ok := st.dunn_test(samples)
		defer st.dunn_destroy(&r)
		want := []f64 {
			20.8,
			6.7,
			19.0,
			14.1,
			3.7398137515859964,
			3.7702412303341073,
			0.00016308982895998605,
			0.0004892694868799581,
			1.8,
			3.7398137515859964,
			0.4813073911064818,
			0.630298044801257,
			0.630298044801257,
			-12.3,
			3.7398137515859964,
			-3.2889338392276253,
			0.0010056766069568236,
			0.0020113532139136472,
		}
		e = max(e, _derr(r, ok, want))
		rb, okb := st.dunn_test(samples, .BH)
		defer st.dunn_destroy(&rb)
		want[7] = 0.0004892694868799582
		want[17] = 0.0015085149104352355
		e = max(e, _derr(rb, okb, want))
		// FSA: Piglet - Pooh z = -3.7702412, P.unadj 0.0001630898, P.adj (BH)
		// 0.0004892695; Piglet - Tigger -3.2889338, 0.0010056766, 0.0015085149;
		// Pooh - Tigger 0.4813074, 0.6302980448. PMCMRplus (Holm): 0.00049, 0.00201
		pub :=
			_rd(-r.pairs[0].statistic, 7) == -3.7702412 &&
			_rd(r.pairs[0].p_value, 10) == 0.0001630898 &&
			_rd(rb.pairs[0].p_adjusted, 10) == 0.0004892695 &&
			_rd(-rb.pairs[2].statistic, 7) == 3.2889338 &&
			_rd(rb.pairs[2].p_adjusted, 10) == 0.0015085149 &&
			_rd(r.pairs[1].statistic, 7) == 0.4813074 &&
			_rd(r.pairs[0].p_adjusted, 5) == 0.00049 &&
			_rd(r.pairs[2].p_adjusted, 5) == 0.00201
		// 4 groups of 60 to 120 values with ties
		g := make([][]f64, 4, context.temp_allocator)
		for gi in 0 ..< 4 {
			g[gi] = make([]f64, 60 + 20 * gi, context.temp_allocator)
			for i in 0 ..< len(g[gi]) {g[gi][i] = f64((i * 7 + 3 * gi) % 23 + gi * 2 / 3)}
		}
		rg, okg := st.dunn_test(g)
		defer st.dunn_destroy(&rg)
		e = max(
			e,
			_derr(
				rg,
				okg,
				{
					167.00833333333333,
					166.50625,
					181.26,
					195.94166666666666,
					0.5020833333333333,
					17.757018143854797,
					0.028275205288737636,
					0.9774426560047202,
					1.0,
					-14.251666666666667,
					16.978956881604134,
					-0.8393723340040783,
					0.40126040384280365,
					1.0,
					-28.933333333333334,
					16.439804309606654,
					-1.7599560668995338,
					0.0784152558397532,
					0.392076279198766,
					-14.75375,
					15.596167771742692,
					-0.945985591840773,
					0.3441559351379973,
					1.0,
					-29.435416666666665,
					15.007419435570348,
					-1.96139095019223,
					0.04983343487561644,
					0.29900060925369865,
					-14.681666666666667,
					14.07820732697592,
					-1.0428647856701492,
					0.29701092096923126,
					1.0,
				},
			),
		)
		check(
			&passed,
			&total,
			e if pub else math.inf_f64(1),
			"dunn_test: R Companion Likert data against FSA::dunnTest and PMCMRplus (Holm, BH); 4 tied groups of 60 to 120",
		)
	}

	// 6. conventions
	{
		nan_ok := true
		// both raters use one category: kappa undefined
		r, ok := st.cohen_kappa([]f64{9, 0, 0, 0})
		nan_ok = nan_ok && ok && math.is_nan(r.kappa)
		// one rater uses one category: kappa 0, both variances 0, z undefined
		r, ok = st.cohen_kappa([]f64{89, 0, 0, 2, 0, 0, 0, 0, 0})
		nan_ok =
			nan_ok &&
			ok &&
			r.kappa == 0 &&
			r.std_error == 0 &&
			r.std_error0 == 0 &&
			math.is_nan(r.statistic)
		r, ok = st.cohen_kappa([]f64{0, 1, 0, 4}, .Linear)
		nan_ok = nan_ok && ok && r.kappa == 0 && math.is_nan(r.p_value)
		// perfect agreement: kappa 1 with standard error 0
		r, ok = st.cohen_kappa([]f64{5, 0, 0, 0, 3, 0, 0, 0, 7})
		nan_ok =
			nan_ok && ok && r.kappa == 1 && r.std_error == 0 && r.ci_low == 1 && r.std_error0 > 0
		f, okf := st.fleiss_kappa({{3, 0}, {3, 0}})
		nan_ok = nan_ok && okf && math.is_nan(f.kappa)
		a, oka := st.krippendorff_alpha({{2, 2}, {2, NA}, {2, 2, 2}})
		nan_ok = nan_ok && oka && math.is_nan(a)
		a, oka = st.krippendorff_alpha({{1, NA}, {NA, 2}}, .Interval)
		nan_ok = nan_ok && oka && math.is_nan(a)
		a, oka = st.krippendorff_alpha({{0, 0}, {1, 1}, {2, 2}}, .Ratio)
		nan_ok = nan_ok && oka && a == 1
		d, okd := st.dunn_test({{1, 1}, {1}, {1, 1, 1}})
		defer st.dunn_destroy(&d)
		nan_ok =
			nan_ok &&
			okd &&
			math.is_nan(d.pairs[0].statistic) &&
			math.is_nan(d.pairs[0].p_value) &&
			math.is_nan(d.pairs[2].p_adjusted)

		bad := 0
		if _, o := st.cohen_kappa([]f64{1, 2, 3}); o {bad += 1} 	// not square
		if _, o := st.cohen_kappa([]f64{4}); o {bad += 1} 	// k = 1
		if _, o := st.cohen_kappa([]f64{0, 0, 0, 0}); o {bad += 1} 	// no subjects
		if _, o := st.cohen_kappa([]f64{1, -1, 2, 3}); o {bad += 1}
		if _, o := st.cohen_kappa([]f64{1, 2, 3, math.inf_f64(1)}); o {bad += 1}
		if _, o := st.cohen_kappa([]f64{1, 2, 3, 4}, .Linear, []f64{1, 1}); o {bad += 1} 	// flat scores
		if _, o := st.cohen_kappa([]f64{1, 2, 3, 4}, .Linear, []f64{2, 1}); o {bad += 1}
		if _, o := st.cohen_kappa([]f64{1, 2, 3, 4}, .Linear, []f64{0, 1, 2}); o {bad += 1}
		if _, o := st.cohen_kappa([]f64{1, 2, 3, 4}, confidence = 1); o {bad += 1}
		if _, o := st.fleiss_kappa({}); o {bad += 1}
		if _, o := st.fleiss_kappa({{1, 2}, {2, 2}}); o {bad += 1} 	// unequal raters
		if _, o := st.fleiss_kappa({{1, 0}, {0, 1}}); o {bad += 1} 	// one rater
		if _, o := st.fleiss_kappa({{3}, {3}}); o {bad += 1} 	// one category
		if _, o := st.fleiss_kappa({{1, 2}, {3}}); o {bad += 1} 	// ragged
		if _, o := st.krippendorff_alpha({}); o {bad += 1}
		if _, o := st.krippendorff_alpha({{1, math.inf_f64(1)}}); o {bad += 1}
		if _, o := st.krippendorff_alpha({{1, -1}}, .Ratio); o {bad += 1}
		if _, o := st.dunn_test({{1, 2}}); o {bad += 1}
		if _, o := st.dunn_test({{1, 2}, {}}); o {bad += 1}
		if _, o := st.dunn_test({{1, 2}, {math.nan_f64()}}); o {bad += 1}
		expect(
			&passed,
			&total,
			nan_ok && bad == 0,
			fmt.tprintf(
				"undefined statistics give NaN (one category, all values equal), perfect agreement has standard error 0; invalid input gives ok = false (%d cases)",
				20,
			),
		)
	}

	fmt.printf("Agreement and Dunn's test: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
