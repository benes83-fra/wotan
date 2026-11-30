package tests

import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Post-hoc tests in wotan/stats: Games-Howell and Dunnett.
//
// - Games-Howell on R's ToothGrowth (all, OJ, VC by dose) against
//   rstatix::games_howell_test's printed output, and every number against
//   exact rational statistics (difference, standard error, Welch df,
//   studentized range) with p-values and interval quantiles from 30-digit
//   double integrals of the studentized range at the pair's exact df;
//   tolerance 1e-12. A design near 1e6 checks that the offset costs no digits.
// - Dunnett on scipy's documented examples, Dunnett's 1955 blood counts and
//   a published DescTools example, far tails (p down to 1e-15) two-sided and
//   one-sided, and an unbalanced design with a control of 2 values near 1e6:
//   statistics against exact rational values, p-values and critical values
//   against 30-digit double integrals of the multivariate t (Gauss-Legendre
//   in s and z); the three p-values below 1e-15 against an independent
//   adaptive double integral (relative accuracy 1e-14). The randomized p-values of scipy and DescTools agree to
//   their accuracy (1e-4).
// - One treatment: Dunnett equals the pooled two-sample t-test.
// - ok = false for invalid input, NaN where a statistic is undefined.
@(private = "file")
_prel :: proc(got, want: f64) -> f64 {
	if got == want {return 0}
	if math.is_nan(got) && math.is_nan(want) {return 0}
	if math.is_nan(got) || math.is_nan(want) {return math.inf_f64(1)}
	return abs(got - want) / abs(want)
}

// per pair: diff, std_error, df, statistic, p_value, q_crit
@(private = "file")
_gh_err :: proc(r: st.Games_Howell_Result, want: [][6]f64) -> f64 {
	if len(r.pairs) != len(want) {return math.inf_f64(1)}
	e := 0.0
	for p, i in r.pairs {
		w := want[i]
		e = max(e, _prel(p.diff, w[0]), _prel(p.std_error, w[1]), _prel(p.df, w[2]))
		e = max(e, _prel(p.statistic, w[3]), _prel(p.p_value, w[4]))
		e = max(e, _prel(p.ci_low, w[0] - w[5] * w[1]), _prel(p.ci_high, w[0] + w[5] * w[1]))
	}
	return e
}

// critical value, then per comparison: diff, std_error, statistic, p_value
@(private = "file")
_dn_err :: proc(r: st.Dunnett_Result, crit: f64, want: [][4]f64, alt: st.Alternative) -> f64 {
	if len(r.comparisons) != len(want) {return math.inf_f64(1)}
	e := _prel(r.critical, crit)
	for c, i in r.comparisons {
		w := want[i]
		e = max(
			e,
			_prel(c.diff, w[0]),
			_prel(c.std_error, w[1]),
			_prel(c.statistic, w[2]),
			_prel(c.p_value, w[3]),
		)
		lo := w[0] - crit * w[1] if alt != .Less else math.inf_f64(-1)
		hi := w[0] + crit * w[1] if alt != .Greater else math.inf_f64(1)
		e = max(e, _prel(c.ci_low, lo), _prel(c.ci_high, hi))
	}
	return e
}

@(private = "file")
PH_TG_ALL := [][]f64 {
	{
		4.2,
		11.5,
		7.3,
		5.8,
		6.4,
		10,
		11.2,
		11.2,
		5.2,
		7,
		15.2,
		21.5,
		17.6,
		9.7,
		14.5,
		10,
		8.2,
		9.4,
		16.5,
		9.7,
	},
	{
		16.5,
		16.5,
		15.2,
		17.3,
		22.5,
		17.3,
		13.6,
		14.5,
		18.8,
		15.5,
		19.7,
		23.3,
		23.6,
		26.4,
		20,
		25.2,
		25.8,
		21.2,
		14.5,
		27.3,
	},
	{
		23.6,
		18.5,
		33.9,
		25.5,
		26.4,
		32.5,
		26.7,
		21.5,
		23.3,
		29.5,
		25.5,
		26.4,
		22.4,
		24.5,
		24.8,
		30.9,
		26.4,
		27.3,
		29.4,
		23,
	},
}

@(private = "file")
PH_TG_OJ := [][]f64 {
	{15.2, 21.5, 17.6, 9.7, 14.5, 10, 8.2, 9.4, 16.5, 9.7},
	{19.7, 23.3, 23.6, 26.4, 20, 25.2, 25.8, 21.2, 14.5, 27.3},
	{25.5, 26.4, 22.4, 24.5, 24.8, 30.9, 26.4, 27.3, 29.4, 23},
}

@(private = "file")
PH_TG_VC := [][]f64 {
	{4.2, 11.5, 7.3, 5.8, 6.4, 10, 11.2, 11.2, 5.2, 7},
	{16.5, 16.5, 15.2, 17.3, 22.5, 17.3, 13.6, 14.5, 18.8, 15.5},
	{23.6, 18.5, 33.9, 25.5, 26.4, 32.5, 26.7, 21.5, 23.3, 29.5},
}

@(private = "file")
PH_GH_1E6 := [][]f64 {
	{1000000.12, 1000000.35, 1000000.2},
	{1000005.1, 1000009.7, 1000002.2, 1000014.0},
	{1000000.9, 1000001.1, 1000001.0, 1000000.95, 1000001.05},
}

@(private = "file")
PH_SCIPY_TWO := [][]f64{{3.8, 2.7, 4.0, 2.4}, {2.8, 3.4, 3.7, 2.2, 2.0}, {2.9, 3.0, 2.5, 2.6, 3.2}}

@(private = "file")
PH_SCIPY_GREATER := [][]f64 {
	{3.8, 2.7, 4.0, 2.4},
	{2.8, 3.4, 3.7, 2.2, 2.0},
	{2.9, 3.0, 2.5, 2.6, 3.2},
}

@(private = "file")
PH_DUNNETT1955 := [][]f64 {
	{7.40, 8.50, 7.20, 8.24, 9.84, 8.32},
	{9.76, 8.80, 7.68, 9.36},
	{12.80, 9.68, 12.16, 9.20, 10.55},
}

@(private = "file")
PH_STATOLOGY := [][]f64 {
	{76, 77, 77, 81, 82, 82, 83, 84, 85, 89},
	{81, 82, 83, 83, 83, 84, 87, 90, 92, 93},
	{77, 78, 79, 88, 89, 90, 91, 95, 95, 98},
}

@(private = "file")
PH_FAR_TWO := [][]f64 {
	{0.1, -0.2, 0.05, 0.3, -0.1, 0.0},
	{3.1, 2.9, 3.3, 3.0, 2.8},
	{0.2, 0.0, -0.1, 0.15},
	{-2.9, -3.2, -3.0, -3.1, -2.95, -3.05},
}

@(private = "file")
PH_FAR_LESS := [][]f64 {
	{0.1, -0.2, 0.05, 0.3, -0.1, 0.0},
	{3.1, 2.9, 3.3, 3.0, 2.8},
	{0.2, 0.0, -0.1, 0.15},
	{-2.9, -3.2, -3.0, -3.1, -2.95, -3.05},
}

@(private = "file")
PH_SMALL_CONTROL := [][]f64 {
	{1000004.86, 1000004.83},
	{
		1000005.29,
		1000006.10,
		1000005.27,
		1000003.90,
		1000005.73,
		1000005.13,
		1000005.18,
		1000005.52,
		1000005.63,
		1000006.56,
		1000006.06,
		1000005.51,
		1000004.66,
		1000004.39,
		1000005.65,
		1000006.71,
		1000005.44,
		1000005.29,
		1000005.93,
		1000003.95,
		1000005.09,
		1000005.89,
		1000006.27,
		1000005.16,
		1000005.78,
		1000005.65,
		1000006.18,
		1000004.29,
		1000005.97,
		1000003.89,
	},
	{
		1000000.88,
		1000002.89,
		1000002.58,
		1000004.38,
		1000004.16,
		1000002.28,
		1000004.35,
		1000002.50,
		1000003.41,
		1000003.21,
		1000003.61,
		1000004.32,
	},
	{1000008.14, 1000007.85, 1000008.15},
}

@(private = "file")
W_TG_ALL := [][6]f64 {
	{
		-9.1299999999999990052,
		0.99679420353979097946,
		37.986408145610070619,
		9.1593630536551753352,
		3.7625332042285562243e-7,
		3.4490706424445974,
	},
	{
		-15.494999999999999218,
		0.92860216114556315414,
		36.882585034992906969,
		16.686370814477438529,
		1.3153900226909830514e-13,
		3.453236771371267,
	},
	{
		-6.3650000000000002132,
		0.91842650051166607739,
		37.101088944386042101,
		6.9303313835717768043,
		0.000055686346724625057257,
		3.452391732831452,
	},
}

@(private = "file")
W_TG_OJ := [][6]f64 {
	{
		-9.4700000000000006395,
		1.3263588420098755272,
		17.698348465370631999,
		7.1398476038730178672,
		0.00024702236680730371076,
		3.6146943972564256,
	},
	{
		-12.829999999999998295,
		1.1605673899721060671,
		14.667800171441960799,
		11.054937533880185185,
		3.7558635420045583307e-6,
		3.682224311112347,
	},
	{
		-3.3599999999999994316,
		1.0569978450519397217,
		15.84238377594579994,
		3.1788144277956336126,
		0.093518362760743656042,
		3.6527400230631684,
	},
}

@(private = "file")
W_TG_VC := [][6]f64 {
	{
		-8.7900000000000009237,
		0.83278982275775248478,
		17.862444170134182286,
		10.554884029312754379,
		1.963123883875596428e-6,
		3.611737799062891,
	},
	{
		-18.160000000000000142,
		1.2361679138009977752,
		14.327120273138806539,
		14.690560883562501004,
		1.3359735610943501357e-7,
		3.6917605718369493,
	},
	{
		-9.3700000000000009948,
		1.2113009535206351597,
		13.599955243977731811,
		7.7354847057340965222,
		0.00025257978016109289027,
		3.7138627240813133,
	},
}

@(private = "file")
W_GH_1E6 := [][6]f64 {
	{
		-7.5266666666623978088,
		1.8342179683926436162,
		3.0040543374930468445,
		4.1034745032282851085,
		0.12148159967197299696,
		10.602676633565297,
	},
	{
		-0.77666666669150197233,
		0.053825850871045022306,
		3.1330409621024326583,
		14.429250148822088562,
		0.0034489425983141271694,
		10.13295738518957,
	},
	{
		6.7499999999708961695,
		1.8337688876607227684,
		3.0011154057380591276,
		3.6809436812845288678,
		0.15440037329695862649,
		10.614168554468844,
	},
}

@(private = "file")
C_SCIPY_TWO :: 2.5367648782224093
@(private = "file")
W_SCIPY_TWO := [][4]f64 {
	{
		0.38499999999999994227,
		0.42366099226107228892,
		0.90874545221938130903,
		0.58317243329711030487,
	},
	{
		-0.020000000000000017764,
		0.39943141406936753246,
		-0.050071174413254096102,
		0.99819250654522621291,
	},
}

@(private = "file")
C_SCIPY_GREATER :: 2.132686875145289
@(private = "file")
W_SCIPY_GREATER := [][4]f64 {
	{
		0.38499999999999994227,
		0.42366099226107229207,
		0.90874545221938130228,
		0.30224843766628425805,
	},
	{
		-0.020000000000000017764,
		0.39943141406936753246,
		-0.050071174413254096102,
		0.69115298005667588252,
	},
}

@(private = "file")
C_DUNNETT1955 :: 2.5134829035964725
@(private = "file")
W_DUNNETT1955 := [][4]f64 {
	{
		0.64999999999999976315,
		0.75843131235172225923,
		0.85703212593438189639,
		0.62010198001845473257,
	},
	{
		2.6279999999999999657,
		0.71147163603961683864,
		3.6937523112357288357,
		0.0058253608479469015678,
	},
}

@(private = "file")
C_STATOLOGY :: 2.333411546928462
@(private = "file")
W_STATOLOGY := [][4]f64 {
	{4.2, 2.4884920318523410117, 1.6877691172969824805, 0.17871501379684052219},
	{6.4, 2.4884920318523410117, 2.5718386549287352083, 0.029570363435209516088},
}

@(private = "file")
C_FAR_TWO :: 3.3677999485967813
@(private = "file")
W_FAR_TWO := [][4]f64 {
	{2.9949999999999999322, 0.09426227143981554695, 31.773051447335890429, 4.121771994251599e-16},
	{
		0.037500000000000003238,
		0.10048391898137836401,
		0.37319404318764166497,
		0.96741339985925141409,
	},
	{
		-3.0583333333333333597,
		0.08987554939517737858,
		-34.028535613017794854,
		1.3068376852218658e-16,
	},
}

@(private = "file")
C_FAR_LESS :: 2.2300900569896314
@(private = "file")
W_FAR_LESS := [][4]f64 {
	{2.9949999999999999322, 0.09426227143981554695, 31.773051447335890429, 0.99999999999999990643},
	{
		0.037500000000000003238,
		0.10048391898137836401,
		0.37319404318764166497,
		0.87378312246758849489,
	},
	{
		-3.0583333333333333597,
		0.08987554939517737858,
		-34.028535613017794854,
		6.534202855934585e-17,
	},
}

@(private = "file")
C_SMALL_CONTROL :: 2.9920344221209225
@(private = "file")
W_SMALL_CONTROL := [][4]f64 {
	{
		0.55733333337508762876,
		0.59730396868548576181,
		0.93308158424200103114,
		0.56456233892888055235,
	},
	{
		-1.6308333333096622179,
		0.6246754428616339346,
		-2.610689041718729751,
		0.025950684144331588042,
	},
	{
		3.2016666666992629568,
		0.74662996085685720226,
		4.2881572325666178031,
		0.00024179554400329816731,
	},
}

stats_posthoc_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Post-hoc tests ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	TOL :: 1e-12

	// 1. Games-Howell on ToothGrowth against rstatix and exact references
	{
		all, ok1 := st.games_howell(PH_TG_ALL)
		defer st.games_howell_destroy(&all)
		oj, ok2 := st.games_howell(PH_TG_OJ)
		defer st.games_howell_destroy(&oj)
		vc, ok3 := st.games_howell(PH_TG_VC)
		defer st.games_howell_destroy(&vc)
		e := max(_gh_err(all, W_TG_ALL[:]), _gh_err(oj, W_TG_OJ[:]), _gh_err(vc, W_TG_VC[:]))
		// rstatix prints estimate = mean_j - mean_i, conf.low, conf.high, p.adj
		PRINTED := [9][4]f64 {
			{9.13, 5.69, 12.6, 0.000000376},
			{15.5, 12.3, 18.7, 0},
			{6.37, 3.19, 9.54, 0.0000557},
			{9.47, 4.68, 14.3, 0.000247},
			{12.8, 8.56, 17.1, 0.00000376},
			{3.36, -0.501, 7.22, 0.0935},
			{8.79, 5.78, 11.8, 0.00000196},
			{18.2, 13.6, 22.7, 0.000000134},
			{9.37, 4.87, 13.9, 0.000253},
		}
		// three significant digits; R prints 0 for the p-value of 1.3e-13
		d3 :: proc(got, want: f64) -> bool {return abs(got - want) <= 0.0051 * abs(want)}
		printed := ok1 && ok2 && ok3
		results := [3]st.Games_Howell_Result{all, oj, vc}
		for r, s in results {
			if !printed {break}
			for p, i in r.pairs {
				w := PRINTED[3 * s + i]
				printed =
					printed && d3(-p.diff, w[0]) && d3(-p.ci_high, w[1]) && d3(-p.ci_low, w[2])
				printed = printed && (d3(p.p_value, w[3]) if w[3] > 0 else p.p_value < 1e-12)
			}
		}
		expect(
			&passed,
			&total,
			printed && e <= TOL,
			fmt.tprintf(
				"games_howell on ToothGrowth (all, OJ, VC): rstatix's printed estimates, intervals and p-values; differences, standard errors, Welch df, statistics, p-values and intervals against exact references (worst %.1e)",
				e,
			),
		)
	}

	// 2. Games-Howell near 1e6 with unequal variances, 99% intervals
	{
		r, ok := st.games_howell(PH_GH_1E6, confidence = 0.99)
		defer st.games_howell_destroy(&r)
		e := _gh_err(r, W_GH_1E6[:])
		expect(
			&passed,
			&total,
			ok && e <= TOL,
			fmt.tprintf(
				"games_howell near 1e6, variances 0.006 to 25, df down to %.2f, 99%% intervals (worst %.1e)",
				W_GH_1E6[0][2],
				e,
			),
		)
	}

	// 3. Dunnett: scipy's documented examples, Dunnett 1955, DescTools
	{
		two, ok1 := st.dunnett(PH_SCIPY_TWO, control = 2)
		defer st.dunnett_destroy(&two)
		gt, ok2 := st.dunnett(PH_SCIPY_GREATER, control = 2, alternative = .Greater)
		defer st.dunnett_destroy(&gt)
		d55, ok3 := st.dunnett(PH_DUNNETT1955)
		defer st.dunnett_destroy(&d55)
		sty, ok4 := st.dunnett(PH_STATOLOGY)
		defer st.dunnett_destroy(&sty)
		e := max(
			_dn_err(two, C_SCIPY_TWO, W_SCIPY_TWO[:], .Two_Sided),
			_dn_err(gt, C_SCIPY_GREATER, W_SCIPY_GREATER[:], .Greater),
			_dn_err(d55, C_DUNNETT1955, W_DUNNETT1955[:], .Two_Sided),
			_dn_err(sty, C_STATOLOGY, W_STATOLOGY[:], .Two_Sided),
		)
		ok := ok1 && ok2 && ok3 && ok4
		// scipy's printed statistics (exact) and randomized p-values (about
		// 1e-4); DescTools' printed p-values and interval ends
		printed :=
			ok &&
			abs(two.comparisons[0].statistic - 0.90874545) < 1e-8 &&
			abs(two.comparisons[1].statistic + 0.05007117) < 1e-8 &&
			abs(two.comparisons[0].p_value - 0.58325114) < 2e-4 &&
			abs(two.comparisons[1].p_value - 0.99819341) < 2e-4 &&
			abs(gt.comparisons[0].p_value - 0.30230596) < 2e-4 &&
			abs(gt.comparisons[1].p_value - 0.69115597) < 2e-4 &&
			abs(d55.comparisons[0].p_value - 0.62014638) < 2e-4 &&
			abs(d55.comparisons[1].p_value - 0.00593493) < 2e-4 &&
			abs(sty.comparisons[0].p_value - 0.1787) < 5e-5 &&
			abs(sty.comparisons[1].p_value - 0.0296) < 5e-5 &&
			abs(sty.comparisons[0].ci_low + 1.6071876) < 1e-3 &&
			abs(sty.comparisons[1].ci_high - 12.20719) < 1e-3
		expect(
			&passed,
			&total,
			printed && e <= TOL,
			fmt.tprintf(
				"dunnett on scipy's examples (two-sided, greater), Dunnett's 1955 blood counts and a DescTools example: statistics, p-values, critical values and intervals against exact references (worst %.1e); scipy's and DescTools' randomized p-values and intervals to their accuracy",
				e,
			),
		)
	}

	// 4. far tails, two-sided and less; small control near 1e6
	{
		two, ok1 := st.dunnett(PH_FAR_TWO, confidence = 0.99)
		defer st.dunnett_destroy(&two)
		less, ok2 := st.dunnett(PH_FAR_LESS, alternative = .Less)
		defer st.dunnett_destroy(&less)
		sc, ok3 := st.dunnett(PH_SMALL_CONTROL, confidence = 0.99)
		defer st.dunnett_destroy(&sc)
		e := max(
			_dn_err(two, C_FAR_TWO, W_FAR_TWO[:], .Two_Sided),
			_dn_err(less, C_FAR_LESS, W_FAR_LESS[:], .Less),
			_dn_err(sc, C_SMALL_CONTROL, W_SMALL_CONTROL[:], .Two_Sided),
		)
		expect(
			&passed,
			&total,
			ok1 && ok2 && ok3 && e <= TOL,
			fmt.tprintf(
				"dunnett far tails (p = %.1e two-sided, %.1e one-sided), alternative Less, a control of 2 values against 30, 12 and 3 near 1e6 at 99%% (worst %.1e)",
				W_FAR_TWO[0][3],
				W_FAR_LESS[2][3],
				e,
			),
		)
	}

	// 5. one treatment: the pooled two-sample t-test
	{
		x := []f64{4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14}
		y := []f64{4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69, 5.2}
		r, ok := st.dunnett({x, y})
		defer st.dunnett_destroy(&r)
		g, okg := st.dunnett({x, y}, alternative = .Greater, confidence = 0.9)
		defer st.dunnett_destroy(&g)
		t, okt := st.t_test_two_sample(y, x, equal_var = true)
		tg, _ := st.t_test_two_sample(y, x, equal_var = true, alternative = .Greater)
		e := math.inf_f64(1)
		if ok && okg && okt {
			e = max(
				_prel(r.comparisons[0].statistic, t.statistic),
				_prel(r.comparisons[0].p_value, t.p_value),
				_prel(r.critical, st.student_t_isf(st.Student_T{19}, 0.025)),
				_prel(g.comparisons[0].p_value, tg.p_value),
				_prel(g.critical, st.student_t_isf(st.Student_T{19}, 0.1)),
			)
		}
		expect(
			&passed,
			&total,
			e <= TOL,
			fmt.tprintf(
				"dunnett with one treatment equals the pooled t-test: statistic, p-values (two-sided, greater) and t quantiles (worst %.1e)",
				e,
			),
		)
	}

	// 6. conventions
	{
		_, b1 := st.games_howell({{1, 2, 3}}, allocator = context.temp_allocator)
		_, b2 := st.games_howell({{1, 2, 3}, {4}}, allocator = context.temp_allocator)
		_, b3 := st.games_howell(
			{{1, 2}, {3, 4}},
			confidence = 1,
			allocator = context.temp_allocator,
		)
		_, b4 := st.games_howell({{1, math.nan_f64()}, {3, 4}}, allocator = context.temp_allocator)
		_, b5 := st.dunnett({{1, 2, 3}}, allocator = context.temp_allocator)
		_, b6 := st.dunnett({{1, 2}, {3, 4}}, control = 2, allocator = context.temp_allocator)
		_, b7 := st.dunnett({{1}, {3}}, allocator = context.temp_allocator)
		_, b8 := st.dunnett({{1, 2}, {}}, allocator = context.temp_allocator)
		_, b9 := st.dunnett({{1, 2}, {3, math.inf_f64(1)}}, allocator = context.temp_allocator)
		_, b10 := st.dunnett({{1, 2}, {3, 4}}, confidence = 0, allocator = context.temp_allocator)
		// two constant groups: no standard error
		c, okc := st.games_howell({{1, 1, 1}, {2, 2}, {0, 4}})
		defer st.games_howell_destroy(&c)
		d, okd := st.dunnett({{1, 1}, {2, 2}, {5, 5, 5}})
		defer st.dunnett_destroy(&d)
		nan :=
			okc &&
			math.is_nan(c.pairs[0].p_value) &&
			math.is_nan(c.pairs[0].ci_low) &&
			!math.is_nan(c.pairs[1].p_value) &&
			okd &&
			math.is_nan(d.critical) &&
			math.is_nan(d.comparisons[1].p_value) &&
			d.comparisons[1].diff == 4
		expect(
			&passed,
			&total,
			!b1 && !b2 && !b3 && !b4 && !b5 && !b6 && !b7 && !b8 && !b9 && !b10 && nan,
			"ok = false for one group, a group of one value (Games-Howell), an empty group, a control out of range, no residual df, NaN or Inf, a confidence outside (0, 1); NaN for constant groups",
		)
	}

	fmt.printf("Post-hoc tests: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
