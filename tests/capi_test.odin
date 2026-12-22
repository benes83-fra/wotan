package tests

import gen "../tools/capi_gen"
import an "../wotan/analytics"
import by "../wotan/bayes"
import c "../wotan/capi"
import fin "../wotan/finance"
import st "../wotan/stats"
import "core:fmt"
import "core:math/rand"
import "core:mem"
import "core:mem/virtual"
import "core:strings"

// The C interface (wotan/capi), called from Odin through its exported "c"
// procedures:
//
// - the generated files (wotan/capi/gen_stats.odin, wotan/capi/wotan.h) are
//   what tools/capi_gen writes from the current sources;
// - generated wrappers give the bits of the wrapped procedure: Welch's
//   t-test (R's sleep data), the normal cdf (a struct parameter flattened),
//   one-way ANOVA ([][]f64, R's PlantGrowth), the chi-squared test of
//   independence with its expected counts written to an output array (the
//   party table), the extremal index (a result type renamed for a name
//   clash, Challenger temperatures);
// - invalid input gives a status and a message, not a crash: NULL arrays,
//   negative lengths, enum values out of range, NULL outputs, input wotan
//   rejects; the message is cleared by the next successful call;
// - Black-Scholes equals compute_greeks;
// - bayes_glm with a seed gives the draws of bayes_glm with that seed;
//   sampling a log density written as a "c" procedure gives the draws of
//   sampling the same density in Odin; options structs from an older caller
//   (a shorter struct_size) get the defaults, a struct_size of 0 is refused.
capi_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== C interface (wotan/capi) ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	last_error :: proc() -> string {return string(c.wotan_last_error())}

	// 1. the generated files are current
	{
		arena: virtual.Arena
		_ = virtual.arena_init_growing(&arena)
		defer virtual.arena_destroy(&arena)
		r, ok := 0, false
		{
			context.allocator = virtual.arena_allocator(&arena)
			rep, gok := gen.generate(".", write = false)
			ok = gok && rep.up_to_date
			r = rep.wrapped["stats"]
		}
		expect(
			&passed,
			&total,
			ok,
			fmt.tprintf("gen_stats.odin and wotan.h are what tools/capi_gen writes (%d stats procedures wrapped)", r),
		)
	}

	sleep1 := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
	sleep2 := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}

	// 2. generated wrappers against the wrapped procedures, bit for bit
	{
		want, _ := st.t_test_two_sample(sleep1, sleep2)
		got: c.Stats_Mean_Test_Result
		s := c.wotan_stats_t_test_two_sample(&sleep1[0], 10, &sleep2[0], 10, 0, 0, .Two_Sided, 0.95, &got)
		same :=
			s == .Ok &&
			got.statistic == want.statistic &&
			got.p_value == want.p_value &&
			got.df == want.df &&
			got.ci_low == want.ci_low &&
			got.ci_high == want.ci_high &&
			last_error() == ""
		expect(&passed, &total, same, fmt.tprintf("t-test (sleep): t = %.4f, df = %.3f, p = %.5f, as st.t_test_two_sample", got.statistic, got.df, got.p_value))

		ncdf: f64
		s = c.wotan_stats_normal_cdf(1, 2, 3.5, &ncdf)
		expect(&passed, &total, s == .Ok && ncdf == st.normal_cdf({1, 2}, 3.5), "normal cdf: the Normal struct as two arguments")

		ctrl := []f64{4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14}
		trt1 := []f64{4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69}
		trt2 := []f64{6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26}
		groups := [][]f64{ctrl, trt1, trt2}
		ptrs := [3][^]f64{&ctrl[0], &trt1[0], &trt2[0]}
		lens := [3]i64{10, 10, 10}
		wa, _ := st.anova_oneway(groups)
		ga: c.Stats_Oneway_Result
		s = c.wotan_stats_anova_oneway(&ptrs[0], &lens[0], 3, .Equal, &ga)
		expect(
			&passed,
			&total,
			s == .Ok && ga.statistic == wa.statistic && ga.p_value == wa.p_value && ga.df == wa.df && ga.df2 == wa.df2,
			fmt.tprintf("one-way ANOVA (PlantGrowth): F = %.3f, p = %.5f from three arrays", ga.statistic, ga.p_value),
		)

		party := []f64{762, 327, 468, 484, 239, 477}
		we: [6]f64
		wc, _ := st.chi_square_contingency(party, 3, expected = we[:])
		ge: [6]f64
		gc: c.Stats_Test_Result
		s = c.wotan_stats_chi_square_contingency(&party[0], 6, 3, 1, .Pearson, &ge[0], 6, &gc)
		expect(&passed, &total, s == .Ok && gc.statistic == wc.statistic && ge == we, "chi-squared contingency (party): the expected counts written to out_expected")

		temp := []f64{66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78, 67, 53, 67, 75, 70, 81, 76, 79, 75, 58, 76}
		wx, _ := st.extremal_index(temp, 70)
		gx: c.Stats_Extremal_Index_Result
		s = c.wotan_stats_extremal_index(&temp[0], 23, 70, &gx)
		expect(&passed, &total, s == .Ok && gx.theta == wx.theta && gx.n_clusters == i64(wx.n_clusters), "extremal index: the result type renamed for the procedure of the same name")
	}

	// 3. invalid input: a status and a message
	{
		r: c.Stats_Mean_Test_Result
		s1 := c.wotan_stats_t_test_two_sample(nil, 10, &sleep2[0], 10, 0, 0, .Two_Sided, 0.95, &r)
		m1 := strings.clone(last_error(), context.temp_allocator)
		s2 := c.wotan_stats_t_test_two_sample(&sleep1[0], -1, &sleep2[0], 10, 0, 0, .Two_Sided, 0.95, &r)
		s3 := c.wotan_stats_t_test_two_sample(&sleep1[0], 10, &sleep2[0], 10, 0, 0, c.Stats_Alternative(7), 0.95, &r)
		m3 := strings.clone(last_error(), context.temp_allocator)
		s4 := c.wotan_stats_t_test_two_sample(&sleep1[0], 10, &sleep2[0], 10, 0, 0, .Two_Sided, 0.95, nil)
		s5 := c.wotan_stats_t_test_two_sample(&sleep1[0], 1, &sleep2[0], 10, 0, 0, .Two_Sided, 0.95, &r)
		m5 := strings.clone(last_error(), context.temp_allocator)
		s6 := c.wotan_stats_t_test_two_sample(&sleep1[0], 10, &sleep2[0], 10, 0, 0, .Two_Sided, 0.95, &r)
		expect(
			&passed,
			&total,
			s1 == .Invalid_Argument &&
			strings.contains(m1, "x is NULL") &&
			s2 == .Invalid_Argument &&
			s3 == .Invalid_Argument &&
			strings.contains(m3, "alternative") &&
			s4 == .Invalid_Argument &&
			s5 == .Failed &&
			strings.contains(m5, "not valid for stats.t_test_two_sample") &&
			s6 == .Ok &&
			last_error() == "",
			"NULL array, negative length, enum out of range, NULL output: Invalid_Argument; one value: Failed; the next success clears the message",
		)
		g: c.Finance_Greeks
		sb := c.wotan_finance_compute_greeks(100, 95, 0.5, 0.03, 0.25, c.Finance_OptionType(2), 0, &g)
		fit: ^c.Bayes_Bayes_Glm
		y := []f64{0, 1}
		sf := c.wotan_bayes_glm(&y[0], &y[0], 2, 1, c.Bayes_Glm_Family(99), nil, &fit)
		expect(&passed, &total, sb == .Invalid_Argument && sf == .Invalid_Argument && fit == nil, "option type and family out of range")
	}

	// 4. Black-Scholes
	{
		ok := true
		for t in c.Finance_OptionType {
			g: c.Finance_Greeks
			s := c.wotan_finance_compute_greeks(100, 95, 0.5, 0.03, 0.25, t, 0.01, &g)
			w := fin.compute_greeks(100, 95, 0.5, 0.03, 0.25, fin.OptionType(t), q = 0.01)
			ok &&= s == .Ok && g.price == w.price && g.delta == w.delta && g.gamma == w.gamma && g.vega == w.vega && g.theta == w.theta && g.rho == w.rho
		}
		expect(&passed, &total, ok, "Black-Scholes call and put with a dividend yield: price and Greeks of compute_greeks")
	}

	// 5. handles: a Bayesian GLM and sampling a "c" log density, with seeds
	temp := []f64{66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78, 67, 53, 67, 75, 70, 81, 76, 79, 75, 58, 76}
	fail := []f64{0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0}
	{
		o: c.Bayes_Glm_Options
		c.wotan_bayes_glm_options_init(&o)
		so: c.Bayes_Sample_Options
		c.wotan_bayes_sample_options_init(&so)
		so.draws = 300
		so.warmup = 300
		o.sample = &so
		fit: ^c.Bayes_Bayes_Glm
		c.wotan_set_seed(42)
		s := c.wotan_bayes_glm(&temp[0], &fail[0], 23, 1, .Binomial, &o, &fit)
		c.wotan_set_seed(0)
		state := rand.create(42)
		ref: by.Bayes_Glm
		ok: bool
		{
			context.random_generator = rand.default_random_generator(&state)
			opts: by.Bayes_Glm_Options
			opts.sample.draws = 300
			opts.sample.warmup = 300
			ref, ok = by.bayes_glm(temp, fail, 1, .Binomial, opts)
		}
		defer by.bayes_glm_destroy(&ref)
		same := s == .Ok && ok
		S, q, si: i64
		if same {
			n: i64
			d := c.wotan_bayes_bayes_glm_get_draws(fit, &n)
			q = c.wotan_bayes_bayes_glm_get_q(fit)
			si = c.wotan_bayes_bayes_glm_get_slope_index(fit)
			S = n / max(q, 1)
			same = int(n) == len(ref.draws) && int(q) == ref.q && int(si) == ref.slope_index
			for i in 0 ..< len(ref.draws) {if !same {break}; same = d[i] == ref.draws[i]}
			x31 := 31.0
			arr: ^c.Array_F64
			same &&= c.wotan_bayes_bayes_glm_mean(fit, &x31, 1, -1, nil, 0, nil, 0, nil, 0, nil, 0, &arr) == .Ok
			want := by.bayes_glm_mean(ref, []f64{31})
			defer delete(want)
			m: i64
			p31 := c.wotan_array_f64_data(arr, &m)
			same &&= int(m) == len(want)
			for v, i in want {if !same {break}; same = p31[i] == v}
			c.wotan_array_f64_free(arr)
			sm: c.Bayes_Chain_Summary
			same &&= c.wotan_bayes_bayes_glm_get_summary(fit, si, &sm) == .Ok && sm.draws.mean == ref.summary[si].draws.mean && sm.rhat == ref.summary[si].rhat
			// the asserts of bayes_glm_mean and bayes_glm_probs are input checks here
			two := [2]f64{31, 40}
			bad: ^c.Array_F64
			same &&= c.wotan_bayes_bayes_glm_mean(fit, &two[0], 2, -1, nil, 0, nil, 0, nil, 0, nil, 0, &bad) == .Invalid_Argument && bad == nil
			same &&= c.wotan_bayes_bayes_glm_probs(fit, &x31, 1, -1, nil, 0, &bad) == .Invalid_Argument && strings.contains(last_error(), "categorical")
		}
		c.wotan_bayes_bayes_glm_free(fit)
		expect(&passed, &total, same, fmt.tprintf("bayes_glm (Challenger), seed 42: the %d draws, P(failure at 31 °F) and summaries of the direct call; two predictors or probs refused", S * q))
	}
	{
		logp_c :: proc "c" (x: [^]f64, grad: [^]f64, dim: i64, user: rawptr) -> f64 {
			rho := (^f64)(user)^
			d := 1 - rho * rho
			if grad != nil {
				grad[0] = -(x[0] - rho * x[1]) / d
				grad[1] = -(x[1] - rho * x[0]) / d
			}
			return -0.5 * ((x[0] * x[0] - 2 * rho * x[0] * x[1] + x[1] * x[1]) / d)
		}
		logp :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
			return logp_c(raw_data(x), raw_data(grad), i64(len(x)), data)
		}
		rho := 0.9
		o: c.Bayes_Sample_Options
		c.wotan_bayes_sample_options_init(&o)
		o.has_gradient = 1
		o.draws = 500
		h: ^c.Bayes_Sample_Result
		c.wotan_set_seed(7)
		s := c.wotan_bayes_sample(logp_c, &rho, 2, &o, &h)
		c.wotan_set_seed(0)
		state := rand.create(7)
		ref: by.Sample_Result
		ok: bool
		{
			context.random_generator = rand.default_random_generator(&state)
			ref, ok = by.sample(logp, &rho, 2, {has_gradient = true, draws = 500})
		}
		defer by.sample_result_destroy(&ref)
		same := s == .Ok && ok
		if same {
			n: i64
			d := c.wotan_bayes_sample_result_get_samples(h, &n)
			ch, nd, dim := c.wotan_bayes_sample_result_get_chains(h), c.wotan_bayes_sample_result_get_draws(h), c.wotan_bayes_sample_result_get_dim(h)
			same = int(ch * nd * dim) == len(ref.samples) && int(n) == len(ref.samples)
			for v, i in ref.samples {if !same {break}; same = d[i] == v}
			sm: c.Bayes_Chain_Summary
			rs, rok := by.summarize_chains(by.sample_chains(ref, 1, context.temp_allocator))
			same &&= rok && c.wotan_bayes_sample_summary(h, 1, 0, &sm) == .Ok && sm.draws.mean == rs.draws.mean && sm.ess_bulk == rs.ess_bulk
		}
		c.wotan_bayes_sample_result_free(h)
		expect(&passed, &total, same, "sample of a \"c\" log density, seed 7: the draws and a summary of by.sample on the same density")

		old := c.Bayes_Sample_Options{struct_size = 8} // a caller that knows only struct_size
		s2 := c.wotan_bayes_sample(logp_c, &rho, 2, &old, &h)
		ch, nd: i64
		if s2 == .Ok {ch, nd = c.wotan_bayes_sample_result_get_chains(h), c.wotan_bayes_sample_result_get_draws(h)}
		c.wotan_bayes_sample_result_free(h)
		bad := c.Bayes_Sample_Options{}
		s3 := c.wotan_bayes_sample(logp_c, &rho, 2, &bad, &h)
		expect(&passed, &total, s2 == .Ok && ch == 4 && nd == 1000 && s3 == .Invalid_Argument && h == nil, "options of an older caller (struct_size 8) get the defaults (4 chains x 1000 draws); struct_size 0 is refused")
	}

	// 6. nested options: a dynamic linear model whose options hold the sampler's options
	{
		spec: c.Bayes_Dlm_Spec
		c.wotan_bayes_dlm_spec_init(&spec) // a local level model, default priors
		so: c.Bayes_Sample_Options
		c.wotan_bayes_sample_options_init(&so)
		so.chains = 2
		so.draws = 200
		so.warmup = 200
		o: c.Bayes_Dlm_Options
		c.wotan_bayes_dlm_options_init(&o)
		o.sample = &so
		fit: ^c.Bayes_Dlm_Fit
		c.wotan_set_seed(11)
		s := c.wotan_bayes_dlm(&temp[0], 23, &spec, &o, &fit)
		c.wotan_set_seed(0)
		state := rand.create(11)
		ref: by.Dlm_Fit
		ok: bool
		{
			context.random_generator = rand.default_random_generator(&state)
			opts: by.Dlm_Options
			opts.sample.chains = 2
			opts.sample.draws = 200
			opts.sample.warmup = 200
			ref, ok = by.dlm(temp, {}, opts)
		}
		defer by.dlm_destroy(&ref)
		same := s == .Ok && ok
		if same {
			n, m: i64
			sd := c.wotan_bayes_dlm_fit_get_sd(fit, &n)
			lv := c.wotan_bayes_dlm_fit_get_level(fit, &m)
			same = int(n) == len(ref.sd) && int(m) == len(ref.level)
			for v, i in ref.sd {if !same {break}; same = sd[i] == v}
			for v, i in ref.level {if !same {break}; same = lv[i] == v}
		}
		c.wotan_bayes_dlm_fit_free(fit)
		so.metric = c.Bayes_Metric(9)
		fit = nil
		s2 := c.wotan_bayes_dlm(&temp[0], 23, &spec, &o, &fit)
		m2 := last_error()
		expect(
			&passed,
			&total,
			same && s2 == .Invalid_Argument && fit == nil && strings.contains(m2, "options.sample.metric is out of range"),
			"dlm (local level, Challenger temperatures) with sample options nested in its options, seed 11: sd and level draws of by.dlm; a bad nested field names its path",
		)
	}

	// 7. finance and analytics: generated wrappers give the direct calls' results; input checks
	{
		g: c.Finance_Greeks
		_ = c.wotan_finance_compute_greeks(100, 95, 0.5, 0.03, 0.25, .Put, 0.01, &g)
		sig: f64
		conv: i32
		it: i64
		si := c.wotan_finance_implied_volatility(g.price, 100, 95, 0.5, 0.03, .Put, 50, 1e-8, 0.01, &sig, &conv, &it)
		ws, wc, wi := fin.implied_volatility(g.price, 100, 95, 0.5, 0.03, .Put, 50, 1e-8, 0.01)
		expect(&passed, &total, si == .Ok && sig == ws && (conv != 0) == wc && int(it) == wi && abs(sig - 0.25) < 1e-8, "implied_volatility of a put priced by compute_greeks: sigma 0.25 back, as the direct call")

		cyc, trd: ^c.Array_F64
		sh := c.wotan_analytics_hp_filter(&temp[0], i64(len(temp)), 1600, &cyc, &trd)
		wcyc, wtrd := an.hp_filter(temp, 1600)
		n1, n2: i64
		pc := c.wotan_array_f64_data(cyc, &n1)
		pt := c.wotan_array_f64_data(trd, &n2)
		hp_ok := sh == .Ok && int(n1) == len(temp) && int(n2) == len(temp)
		for i in 0 ..< len(temp) {hp_ok &&= pc[i] == wcyc[i] && pt[i] == wtrd[i]}
		c.wotan_array_f64_free(cyc)
		c.wotan_array_f64_free(trd)
		delete(wcyc)
		delete(wtrd)
		stat, pv, c1, c5, c10: f64
		lags, nobs: i64
		sa := c.wotan_analytics_adf_test(&temp[0], i64(len(temp)), 2, .Constant, .Fixed, &stat, &pv, &lags, &nobs, &c1, &c5, &c10)
		a1, a2, a3, a4, a5, a6, a7 := an.adf_test(temp, 2)
		expect(&passed, &total, hp_ok && sa == .Ok && stat == a1 && pv == a2 && int(lags) == a3 && int(nobs) == a4 && c1 == a5 && c5 == a6 && c10 == a7, "hp_filter (two arrays) and adf_test (seven results) on the Challenger temperatures: the direct calls' values")

		short := []f64{1, 2}
		b1 := c.wotan_analytics_hp_filter(&short[0], 2, 1600, &cyc, &trd)
		b2 := c.wotan_analytics_mackinnon_pvalue(-3, c.Analytics_CointTrend(1), 7, &pv)
		wts := []f64{0.5, 0.5}
		er := []f64{0.1, 0.2, 0.3}
		b3 := c.wotan_finance_portfolio_return(&wts[0], 2, &er[0], 3, &pv)
		expect(&passed, &total, b1 == .Invalid_Argument && cyc == nil && b2 == .Invalid_Argument && b3 == .Invalid_Argument && strings.contains(last_error(), "differ in length"), "input the Odin procedures panic on (2 points for hp_filter, n_vars 7, unequal lengths) is refused with Invalid_Argument")
	}

	fmt.printf("capi: %d/%d passed\n", passed, total)
}
