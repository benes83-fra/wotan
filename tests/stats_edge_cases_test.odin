package tests

import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Edge cases of stats, where a formula cancels, an iteration runs off or an
// input asks for the impossible:
// - probabilities of short intervals and of very large parameters (studentized
//   range, multivariate normal and t, noncentral chi-squared and F, incomplete
//   beta) against 40-60 digit mpmath sums and scipy
// - exact two-sample Cramér-von Mises and beta-binomial quantiles against scipy
// - fits whose dispersion or heterogeneity runs to infinity: they end
// - codes, factors, spans and padding beyond the data: ok = false

stats_edge_cases_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== stats edge cases ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	close :: proc(got, want, tol: f64) -> bool {
		if abs(got - want) <= tol * abs(want) {return true}
		fmt.printf("     got %.17g, want %.17g\n", got, want)
		return false
	}
	INF := math.inf_f64(1)

	// studentized range (mpmath)
	{
		ok := close(st.studentized_range_cdf({3, INF}, 1e-5), 2.75664447707067e-11, 1e-13)
		ok &= close(st.studentized_range_cdf({9, INF}, 0.003), 1.262903673838e-23, 1e-12)
		expect(&passed, &total, ok, "studentized range: a range near 0")
		ok = st.studentized_range_sf({3, INF}, 1e10) == 0 && st.studentized_range_cdf({3, INF}, 1e10) == 1
		for p in ([?]f64{1e-12, 1e-3, 0.5, 0.999}) {
			ok &= close(st.studentized_range_cdf({4, 7}, st.studentized_range_ppf({4, 7}, p)), p, 1e-10)
		}
		expect(&passed, &total, ok, "studentized range: far tail, quantiles invert")
	}

	// noncentral chi-squared and F with a large noncentrality (mpmath)
	{
		C :: st.Noncentral_Chi_Squared
		F :: st.Noncentral_F
		ok := close(st.noncentral_chi_squared_sf(C{4.5, 2000}, 1700), 0.999793043028795005, 1e-14)
		ok &= close(st.noncentral_chi_squared_cdf(C{4.5, 2000}, 1700), 0.000206956971204994764, 1e-12)
		ok &= close(st.noncentral_chi_squared_sf(C{4.5, 2000}, 2900), 4.74337907031589613e-20, 1e-12)
		ok &= close(st.noncentral_chi_squared_sf(C{0.5, 50000}, 49000), 0.987655611288684372, 1e-12)
		ok &= close(st.noncentral_chi_squared_sf(C{300, 20000}, 21000), 0.00717999071575731683, 1e-12)
		expect(&passed, &total, ok, "noncentral chi-squared: large nc")
		ok = close(st.noncentral_f_sf(F{3, 20, 4000}, 1500), 0.398894096973248074, 1e-12)
		ok &= close(st.noncentral_f_cdf(F{3, 20, 4000}, 200), 4.40049051643951017e-18, 1e-12)
		ok &= close(st.noncentral_f_sf(F{5, 400, 20000}, 4300), 0.166994447554518084, 1e-12)
		expect(&passed, &total, ok, "noncentral F: large nc")
		// far below and above the bulk
		ok = st.noncentral_chi_squared_sf(C{3, 1e8}, 1.5) == 1 && st.noncentral_chi_squared_cdf(C{3, 1e8}, 1.5) == 0
		ok &= st.noncentral_chi_squared_pdf(C{42.7, 1.1}, 1e300) == 0 && st.noncentral_chi_squared_sf(C{42.7, 1.1}, 1e300) == 0
		expect(&passed, &total, ok, "noncentral chi-squared: x far outside")
		// nc = 1e15: normal, N(nc + df, 4 nc)
		ok = close(st.noncentral_chi_squared_cdf(C{9, 1e15}, 1e15 + 2e6), 0.5126135, 1e-7)
		ok &= math.is_nan(st.noncentral_chi_squared_cdf(C{9, 1.1e15}, 1e15))
		expect(&passed, &total, ok, "noncentral chi-squared: the largest nc")
	}

	// a second df of 1e300 is the chi-squared limit
	{
		Z :: 1e300
		ok := close(st.fisher_f_sf({30, Z}, 1.1), st.chi_squared_sf({30}, 33), 1e-13)
		ok &= close(st.fisher_f_cdf({Z, 3}, 0.8), st.chi_squared_sf({3}, 3.75), 1e-13)
		ok &= close(st.student_t_cdf({Z}, -1.3), st.normal_cdf({0, 1}, -1.3), 1e-13)
		ok &= close(st.noncentral_f_cdf({1, Z, 100}, 100), st.noncentral_chi_squared_cdf({1, 100}, 100), 1e-12)
		ok &= close(st.noncentral_f_sf({1, Z, 100}, 100), st.noncentral_chi_squared_sf({1, 100}, 100), 1e-12)
		expect(&passed, &total, ok, "F, t and noncentral F: infinite-df limit")
	}

	// short intervals: P(X1 in [0.3, 0.3 + w], |X2| <= 1) / w tends to the
	// density at 0.3 times a conditional probability (scipy)
	{
		W :: 1.0 / (1 << 30)
		r := []f64{1, 0.5, 0.5, 1}
		p, o1 := st.mvn_probability({0.25, -1}, {0.25 + W, 1}, nil, r)
		q, o2 := st.mvt_probability({0.25, -1}, {0.25 + W, 1}, nil, r, 4)
		c := math.sqrt(f64(0.75))
		m := 0.25 + W / 2
		want_n := st.normal_pdf({0, 1}, m) * (st.normal_cdf({0, 1}, (1 - m / 2) / c) - st.normal_cdf({0, 1}, (-1 - m / 2) / c))
		s := c * math.sqrt((4 + m * m) / 5)
		want_t := st.student_t_pdf({4}, m) * (st.student_t_cdf({5}, (1 - m / 2) / s) - st.student_t_cdf({5}, (-1 - m / 2) / s))
		ok := o1 && o2 && close(p.probability / W, want_n, 1e-12) && close(q.probability / W, want_t, 1e-12)
		one, _ := st.mvt_probability({0.25}, {0.25 + W}, nil, {1}, 4)
		ok &= close(one.probability / W, st.student_t_pdf({4}, m), 1e-12)
		expect(&passed, &total, ok, "multivariate normal and t: a short interval")
		// three variables, the last with a scale of 1e18
		cov := []f64{0.653, -0.273, 0.293, -0.273, 0.596, -0.232, 0.293, -0.232, 1e18}
		lo, hi, mu := []f64{-1.54, 0.445, -0.579}, []f64{0.0599, 1.451, -0.388}, []f64{0.395, -0.192, 0.703}
		a, oa := st.mvt_probability(lo, hi, mu, cov, 2.32)
		cov[8] = 1e12
		b, ob := st.mvt_probability(lo, hi, mu, cov, 2.32)
		expect(&passed, &total, oa && ob && close(a.probability * 1e3, b.probability, 1e-6), "multivariate t: a very wide variable")
		z, oz := st.mvn_probability({-1, -1, 50}, {1, 1, 60}, nil, {1, 0.2, 0.1, 0.2, 1, 0.3, 0.1, 0.3, 1})
		expect(&passed, &total, oz && z.probability == 0, "multivariate normal: an interval of probability 0")
	}

	// correlations near ±1, whose integrands have narrow edges and kinks
	{
		// X3 = X2 - X1 but for a variance e: P = P(0) - 0.2550368016571816 e (mpmath)
		ok := true
		for e in ([?]f64{1e-6, 1e-7, 1e-9, 1e-11}) {
			p, o := st.mvn_probability({-2, -2, -2}, {2, 2, 2}, nil, {2 + e, 1, -1, 1, 2 + e, 1, -1, 1, 2 + e})
			ok &= o && p.method == .Quadrature && close(p.probability, 0.6665006749598499669 - 0.2550368016571816 * e, 1e-12)
		}
		expect(&passed, &total, ok, "trivariate normal: nearly singular")
		// as rho goes to ±1, the probability of the intersection of the two intervals
		worst := 0.0
		for i in 0 ..< 2000 {
			e := math.pow(f64(10), -6 - 8 * rand.float64())
			sg := 1.0 if i % 2 == 0 else -1.0
			rho := sg * (1 - e)
			a, c := 4 * rand.float64() - 3, 4 * rand.float64() - 3
			b, d := a + 3 * rand.float64(), c + 3 * rand.float64()
			gap := 20 * math.sqrt(e) // edges this far apart do not interact
			if abs(a - c) < gap || abs(b - d) < gap || abs(a - d) < gap || abs(b - c) < gap || b - a < gap || d - c < gap {continue}
			lo2, hi2 := c, d
			if sg < 0 {lo2, hi2 = -d, -c}
			p, _ := st.mvn_probability({a, lo2}, {b, hi2}, nil, {1, rho, rho, 1})
			u, v := max(a, c), min(b, d)
			want := st.normal_cdf({0, 1}, v) - st.normal_cdf({0, 1}, u) if v > u else 0
			worst = max(worst, abs(p.probability - want) - e)
		}
		// edges that meet beside the peak (mpmath)
		p, _ := st.mvn_probability({-1.9977172561191072, -2.0010101533146196}, {-0.89984615871537232, -0.90296373249644446}, nil, {1, 0.99999941780608059, 0.99999941780608059, 1})
		ok = close(p.probability, 0.160398730847844520519768, 1e-12)
		expect(&passed, &total, ok && worst < 1e-13, "bivariate normal: correlations near 1 and -1")
	}

	// single-step contrasts with few degrees of freedom: one contrast is the t test
	{
		r, ok := st.linear_contrasts({1, 2, 0.5}, {1, 0.3, 0.1, 0.3, 1, 0.2, 0.1, 0.2, 1}, {0, 1, 0, 0, 0, 1}, nil, 1)
		defer st.contrast_result_destroy(&r)
		good := ok
		if ok {
			for i in 0 ..< 2 {
				single := 2 * st.student_t_sf({1}, abs(r.statistic[i]))
				good &= r.p_value[i] > single && r.p_value[i] < 2 * single
			}
		}
		expect(&passed, &total, good, "single-step contrasts: 1 degree of freedom")
		few, ok2 := st.linear_contrasts({1, 2, 0.5}, {1, 0.3, 0.1, 0.3, 1, 0.2, 0.1, 0.2, 1}, {0, 1, 0, 0, 0, 1}, nil, 0.0055)
		defer st.contrast_result_destroy(&few)
		expect(&passed, &total, ok2 && few.critical == INF, "single-step contrasts: a critical value beyond the f64 range")
	}

	// exact two-sample Cramér-von Mises (scipy)
	{
		x := []f64{1.1, 2.3, 0.7, 4.4, 3.2, 5.6, 2.9}
		y := []f64{2.1, 3.3, 6.1, 7.2, 4.9, 8.8}
		r, ok := st.cramer_von_mises_two_sample(x, y, .Exact)
		ok &= close(r.statistic, 0.3937728937728937, 1e-13) && close(r.p_value, 0.08391608391608392, 1e-13)
		expect(&passed, &total, ok, "Cramér-von Mises two-sample: exact")
		big := make([]f64, 9001)
		defer delete(big)
		for &v, i in big {v = f64(i)}
		_, ok = st.cramer_von_mises_two_sample(big, big[:9000], .Exact)
		expect(&passed, &total, !ok, "Cramér-von Mises two-sample: too large for the exact method")
	}

	// beta-binomial quantiles (scipy)
	{
		d := st.Beta_Binomial{1000, 2.5, 3.5}
		ok := true
		for c in ([?][3]f64{{1e-6, 0, 991}, {0.1, 174, 674}, {0.5, 407, 407}, {0.975, 792, 93}}) {
			ok &= st.beta_binomial_ppf(d, c[0]) == c[1] && st.beta_binomial_isf(d, c[0]) == c[2]
		}
		expect(&passed, &total, ok, "beta-binomial quantiles")
	}

	// negative binomial regressions of a few small counts, whose dispersion
	// often runs to 0 or infinity
	{
		ended := 0
		for _ in 0 ..< 300 {
			n := 5 + rand.int_max(6)
			y, x: [10]f64
			for i in 0 ..< n {y[i], x[i] = f64(rand.int_max(4)), rand.float64()}
			r, ok := st.glm(y[:n], {x[:n]}, {"x"}, .Negative_Binomial)
			if ok {st.glm_destroy(&r)}
			ended += 1
		}
		expect(&passed, &total, ended == 300, "negative binomial regression of a few counts ends")
	}

	// heterogeneity with variances of any size
	{
		ended := 0
		for method in st.Tau2_Method {
			for v in ([?]f64{1e-300, 1e-160, 1e-20, 1e20, 1e160, 1e300}) {
				_, _ = st.meta_analysis({0.1, 0.5, -0.3, 0.2}, {v, 1, 0.5, 1 / v}, {method = method})
				_, _ = st.egger_test({0.1, 0.5, -0.3, 0.2}, {v, 1, 0.5, 1 / v}, {method = method})
				ended += 1
			}
		}
		_, _ = st.meta_analysis({0.97, 1.11, -1.58, -1.16e160, -1.09}, {0.44, 9.3e159, 0.69, 8.3e8, 0.32}, {method = .ML})
		_, _ = st.egger_test(
			{-1.6695654320647324, -0.43996481158938017, -0.4242744498150981},
			{7.932279520752563e+299, 6.3521145044762426e-21, 0.556646030756019},
			{method = .ML},
		)
		expect(&passed, &total, ended == 6 * len(st.Tau2_Method), "meta-analysis with extreme variances ends")
	}

	// codes, factors, spans and padding beyond the data
	{
		x := []f64{1, 2, 3, 4, 5, 6, 7, 8}
		y := []int{0, 1, 2, 0, 1, 2, 0, max(int)}
		one := []int{1, 1, 0, 1, 1, 0, 1, 1}
		_, a := st.polr(y, {x}, {"x"})
		_, b := st.mnlogit(y, {x}, {"x"})
		_, c := st.survreg(x, one, {x}, {"x"}, {strata = y})
		expect(&passed, &total, !a && !b && !c, "a category or stratum above the number of rows")

		rows := [][]f64{{1}, {2}, {4}, {3}, {5}}
		_, a = st.factanal(rows, 1)
		_, b = st.factanal(rows, 2)
		_, c = st.factanal(rows, 4)
		expect(&passed, &total, !a && !b && !c, "factor analysis: as many factors as variables")

		_, a = st.spec_pgram(x, {pad = max(int)})
		_, b = st.spec_pgram(x, {spans = {max(int)}})
		_, c = st.spec_pgram(x, {spans = {1001}})
		expect(&passed, &total, !a && !b && !c, "periodogram: pad or spans beyond the data")

		z := []f64{1, 3, 2, 5, 4, 6, 8, 7}
		_, a = st.smooth_spline(x, z, {nknots = 1, lambda = 0.01})
		_, b = st.smooth_spline(x, z, {nknots = 3, spar = 0.5})
		s, o := st.smooth_spline(x, z, {nknots = 2, lambda = 0.01})
		if o {st.smooth_spline_destroy(&s)}
		s, c = st.smooth_spline(x, z, {nknots = 4})
		if c {st.smooth_spline_destroy(&s)}
		expect(&passed, &total, !a && !b && o && c, "smoothing spline: at least 4 knots, or 2 with lambda")

		bin := []f64{0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1}
		gx := []f64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
		grp := []int{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2}
		_, a = st.glmm(bin, {gx}, {"x"}, grp, nil, nil, .Binomial, {n_agq = max(int)})
		_, b = st.glmm(bin, {gx}, {"x"}, grp, nil, nil, .Binomial, {n_agq = 101})
		g, g_ok := st.glmm(bin, {gx}, {"x"}, grp, nil, nil, .Binomial, {n_agq = 100})
		if g_ok {st.glmm_destroy(&g)}
		expect(&passed, &total, !a && !b && g_ok, "GLMM: at most 100 quadrature nodes")

		far, half := make([]f64, 6, context.temp_allocator), make([]f64, 6, context.temp_allocator)
		for i in 0 ..< 6 {far[i] = 1e301 * f64(i + 1); half[i] = 1e200 * f64(i + 1)}
		_, a = st.hclust(half, .Ward_D2) // the squares overflow
		_, b = st.hclust({1, math.inf_f64(1), math.inf_f64(1)}, .Single)
		hc, h_ok := st.hclust(far, .Complete)
		// the same tree as for distances of ordinary size
		near, n_ok := st.hclust({1, 2, 3, 4, 5, 6}, .Complete)
		c = h_ok && n_ok
		if c {
			for v, i in near.merge {c &&= v == hc.merge[i]}
			for v, i in near.height {c &&= abs(hc.height[i] / 1e301 - v) < 1e-12}
		}
		if h_ok {st.hclust_destroy(&hc)}
		if n_ok {st.hclust_destroy(&near)}
		expect(&passed, &total, !a && !b && c, "clustering: distances above 1e300, infinite ones refused")

		huge := []f64{1e200, -1e200, 1e200, -1e200, 1, 2, 3, 4, -1e200, 1e200, 1, 2}
		_, a = st.breakpoints(huge, nil)
		_, b = st.breakpoints(huge, nil, {h = 3, breaks = 2})
		for &v in huge {v *= 1e-46} // squares of 1e308
		_, c = st.breakpoints(huge, nil, {h = 2, breaks = 2})
		expect(&passed, &total, !a && !b && !c, "breakpoints: sums of squares that overflow")
	}

	fmt.printf("stats edge cases: %d/%d passed\n", passed, total)
}
