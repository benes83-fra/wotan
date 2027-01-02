package tests

import "base:intrinsics"
import "base:runtime"
import gen "../tools/capi_gen"
import an "../wotan/analytics"
import bf "../wotan/behavioral_finance"
import by "../wotan/bayes"
import c "../capi"
import fin "../wotan/finance"
import wc "../wotan/core"
import la "../wotan/linalg"
import ml "../wotan/analytics/ML"
import mlf "../wotan/ml_finance"
import nn "../wotan/nn"
import tk "../wotan/nn/tokenizers"
import opt "../wotan/optimize"
import pl "../wotan/plot"
import wt "../wotan/tensor"
import st "../wotan/stats"
import "core:compress/deflate"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:mem/virtual"
import "core:os"
import "core:slice"
import "core:strings"

// The C interface (capi), called from Odin through its exported "c"
// procedures:
//
// - the generated files (capi/gen_stats.odin, capi/wotan.h) are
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
	fmt.println("\n=== C interface (capi) ===")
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
		logp_c :: proc "c" (x: [^]f64, x_len: i64, grad: [^]f64, grad_len: i64, user: rawptr) -> f64 {
			rho := (^f64)(user)^
			d := 1 - rho * rho
			if grad != nil {
				grad[0] = -(x[0] - rho * x[1]) / d
				grad[1] = -(x[1] - rho * x[0]) / d
			}
			return -0.5 * ((x[0] * x[0] - 2 * rho * x[0] * x[1] + x[1] * x[1]) / d)
		}
		logp :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
			return logp_c(raw_data(x), i64(len(x)), raw_data(grad), i64(len(grad)), data)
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

	// 8. optimize: C callbacks through the generated trampolines give the bits of
	// the direct calls with the same callbacks
	{
		rosen_c :: proc "c" (x: [^]f64, x_len: i64, grad: [^]f64, grad_len: i64, user: rawptr) -> f64 {
			a := (^f64)(user)^
			if grad_len > 0 {
				grad[0] = -2 * (a - x[0]) - 400 * x[0] * (x[1] - x[0] * x[0])
				grad[1] = 200 * (x[1] - x[0] * x[0])
			}
			return (a - x[0]) * (a - x[0]) + 100 * (x[1] - x[0] * x[0]) * (x[1] - x[0] * x[0])
		}
		rosen :: proc(x, grad: []f64, user: rawptr) -> f64 {
			return rosen_c(raw_data(x), i64(len(x)), raw_data(grad), i64(len(grad)), user)
		}
		value_c :: proc "c" (x: [^]f64, x_len: i64, user: rawptr) -> f64 {return rosen_c(x, x_len, nil, 0, user)}
		value :: proc(x: []f64, user: rawptr) -> f64 {return value_c(raw_data(x), i64(len(x)), user)}
		a := 1.0
		xc := [2]f64{-1.2, 1}
		xo := [2]f64{-1.2, 1}
		lr: c.Optimize_LBFGS_Result
		sl := c.wotan_optimize_lbfgs_minimize(rosen_c, &xc[0], 2, &a, 1000, 1e-6, 10, &lr)
		wr := opt.lbfgs_minimize(rosen, xo[:], &a)
		lbfgs_ok := sl == .Ok && xc == xo && lr.f == wr.f && int(lr.n_iter) == wr.n_iter && int(lr.n_eval) == wr.n_eval && (lr.converged != 0) == wr.converged && wr.converged && abs(xc[0] - 1) < 1e-5

		x0 := []f64{-1.2, 1}
		bx: ^c.Array_F64
		bf: f64
		bc: i32
		sn := c.wotan_optimize_nelder_mead(value_c, &x0[0], 2, &a, 1000, 1e-8, 0, &bx, &bf, &bc)
		wx, wf, wc := opt.nelder_mead(value, x0, &a)
		nb: i64
		pb := c.wotan_array_f64_data(bx, &nb)
		nm_ok := sn == .Ok && nb == 2 && pb[0] == wx[0] && pb[1] == wx[1] && bf == wf && (bc != 0) == wc
		c.wotan_array_f64_free(bx)
		delete(wx)

		cube_c :: proc "c" (x: f64, user: rawptr) -> f64 {return x * x * x - (^f64)(user)^}
		cube :: proc(x: f64, user: rawptr) -> f64 {return cube_c(x, user)}
		two := 2.0
		rx: f64
		sr := c.wotan_optimize_find_root(cube_c, 0, 2, &two, 0, &rx)
		wrx, wok := opt.find_root(cube, 0, 2, &two)
		root_ok := sr == .Ok && wok && rx == wrx && abs(rx * rx * rx - 2) < 1e-12

		// y = p0 / (1 + p1 t), slightly perturbed: a residual callback with data
		Curve :: struct {
			t, y: [^]f64,
		}
		resid_c :: proc "c" (x: [^]f64, x_len: i64, r: [^]f64, r_len: i64, user: rawptr) {
			d := (^Curve)(user)
			for i in 0 ..< r_len {r[i] = x[0] / (1 + x[1] * d.t[i]) - d.y[i]}
		}
		resid :: proc(x, r: []f64, user: rawptr) {resid_c(raw_data(x), i64(len(x)), raw_data(r), i64(len(r)), user)}
		ts := []f64{0, 1, 2, 3, 4, 5, 6, 7}
		ys := []f64{3.02, 1.98, 1.51, 1.19, 1.01, 0.85, 0.76, 0.66}
		curve := Curve{raw_data(ts), raw_data(ys)}
		cps: [2]c.Optimize_Calibration_Param
		for &p in cps {
			c.wotan_optimize_calibration_param_init(&p)
			p.init, p.lower, p.upper = 1, 0.01, 10
		}
		wps := []opt.Calibration_Param{{name = "", init = 1, lower = 0.01, upper = 10}, {name = "", init = 1, lower = 0.01, upper = 10}}
		lsh: ^c.Optimize_Least_Squares_Result
		sls := c.wotan_optimize_least_squares(&cps[0], 2, resid_c, 8, &curve, nil, &lsh)
		wls := opt.least_squares(wps, resid, 8, &curve)
		defer opt.least_squares_result_free(&wls)
		nx: i64
		px := c.wotan_optimize_least_squares_result_get_x(lsh, &nx)
		ls_ok :=
			sls == .Ok &&
			nx == 2 &&
			px[0] == wls.x[0] &&
			px[1] == wls.x[1] &&
			c.wotan_optimize_least_squares_result_get_cost(lsh) == wls.cost &&
			int(c.wotan_optimize_least_squares_result_get_evaluations(lsh)) == wls.evaluations &&
			abs(px[0] - 3) < 0.05 &&
			abs(px[1] - 0.5) < 0.05
		fit0, fit1: f64
		if nx == 2 {fit0, fit1 = px[0], px[1]}
		c.wotan_optimize_least_squares_result_free(lsh)

		// out_ok = 0: f is not defined at the start; a NULL callback is refused
		undefined_c :: proc "c" (x: [^]f64, x_len: i64, g: [^]f64, g_len: i64, h: [^]f64, h_len: i64, ok: ^i32, user: rawptr) -> f64 {
			ok^ = 0
			return 0
		}
		nr: c.Optimize_Newton_Result
		xs := []f64{1}
		snw := c.wotan_optimize_newton_minimize(undefined_c, &xs[0], 1, nil, nil, &nr)
		sbad := c.wotan_optimize_lbfgs_minimize(nil, &xc[0], 2, nil, 1000, 1e-6, 10, &lr)
		bad_ok := snw == .Ok && nr.ok == 0 && sbad == .Invalid_Argument && strings.contains(last_error(), "fg is NULL")
		expect(&passed, &total, lbfgs_ok && nm_ok && root_ok && ls_ok && bad_ok, fmt.tprintf("optimize callbacks: lbfgs and Nelder-Mead on Rosenbrock (minimum %.6f, %.6f), find_root of x^3 - 2, least_squares of a curve with data (%.4f, %.4f): the direct calls' bits; out_ok = 0 and a NULL callback", xc[0], xc[1], fit0, fit1))
	}

	// 9. linalg: matrices in as row-major arrays, out as wotan_matrix_f64
	// handles; in-place factorizations write the caller's arrays
	{
		A := [9]f64{4, 1, 2, 1, 3, 0, 2, 0, 5} // symmetric positive definite
		wA := la.matrix_from_flat(A[:], 3, 3)
		defer la.matrix_free(&wA)
		mat_eq :: proc(h: ^c.Matrix_F64, w: la.Matrix(f64)) -> bool {
			r, k: i64
			p := c.wotan_matrix_f64_data(h, &r, &k)
			if int(r) != w.rows || int(k) != w.cols {return false}
			for v, i in w.data {if p[i] != v {return false}}
			return true
		}
		arr_eq :: proc(h: ^c.Array_F64, w: []f64) -> bool {
			n: i64
			p := c.wotan_array_f64_data(h, &n)
			if int(n) != len(w) {return false}
			for v, i in w {if p[i] != v {return false}}
			return true
		}
		inv: ^c.Matrix_F64
		si := c.wotan_linalg_matrix_inverse(&A[0], 3, 3, &inv)
		winv, wok := la.matrix_inverse(&wA)
		inv_ok := si == .Ok && wok && mat_eq(inv, winv)
		r, k: i64
		pi := c.wotan_matrix_f64_data(inv, &r, &k)
		// A A⁻¹ = I
		for i in 0 ..< 3 {
			for j in 0 ..< 3 {
				e := 0.0
				for l in 0 ..< 3 {e += A[i * 3 + l] * pi[l * 3 + j]}
				inv_ok &&= abs(e - (1 if i == j else 0)) < 1e-14
			}
		}
		c.wotan_matrix_f64_free(inv)
		la.matrix_free(&winv)

		W: ^c.Array_F64
		V: ^c.Matrix_F64
		se := c.wotan_linalg_eigh(&A[0], 3, 3, .Ascending, &W, &V)
		wW, wV, eok := la.eigh(&wA)
		eig_ok := se == .Ok && eok && arr_eq(W, wW) && mat_eq(V, wV)
		nW: i64
		pW := c.wotan_array_f64_data(W, &nW)
		// numpy.linalg.eigvalsh([[4,1,2],[1,3,0],[2,0,5]])
		ref := [3]f64{1.854897308799577, 3.4760236029181337, 6.669079088282288}
		for i in 0 ..< 3 {eig_ok &&= abs(pW[i] - ref[i]) < 1e-12}
		c.wotan_array_f64_free(W)
		c.wotan_matrix_f64_free(V)
		delete(wW)
		la.matrix_free(&wV)

		b := []f64{1, 2, 3}
		x: ^c.Array_F64
		ss := c.wotan_linalg_solve_spd_cholesky(&A[0], 3, 3, &b[0], 3, .Blocked, &x)
		wx := la.solve_spd_cholesky(&wA, b)
		solve_ok := ss == .Ok && arr_eq(x, wx)
		c.wotan_array_f64_free(x)
		delete(wx)

		// lu_factor overwrites out_a and out_piv; the direct call on a copy
		a := A
		wa := A
		piv: [3]i64
		wpiv: [3]int
		fr: i32
		sf := c.wotan_linalg_lu_factor(&a[0], 9, 3, &piv[0], 3, 0, &fr)
		wf := la.lu_factor(wa[:], 3, wpiv[:])
		lu_ok := sf == .Ok && fr == 1 && wf && a == wa && piv[0] == i64(wpiv[0]) && piv[1] == i64(wpiv[1]) && piv[2] == i64(wpiv[2])

		// refused: a non-square matrix, a matrix that is not positive definite
		N := [6]f64{1, 2, 3, 4, 5, 6}
		I := [4]f64{1, 2, 2, 1} // eigenvalues 3 and -1
		bad: ^c.Matrix_F64
		s1 := c.wotan_linalg_matrix_inverse(&N[0], 2, 3, &bad)
		m1 := strings.clone(last_error(), context.temp_allocator)
		s2 := c.wotan_linalg_spd_inverse(&I[0], 2, 2, .Blocked, &bad)
		bad_ok := s1 == .Invalid_Argument && strings.contains(m1, "square") && s2 == .Invalid_Argument && strings.contains(last_error(), "positive definite") && bad == nil
		expect(&passed, &total, inv_ok && eig_ok && solve_ok && lu_ok && bad_ok, "linalg on a 3 x 3 SPD matrix: matrix_inverse (A A^-1 = I), eigh (numpy's eigenvalues), solve_spd_cholesky and lu_factor in place give the direct calls' bits; a 2 x 3 inverse and a non-SPD spd_inverse are refused")
	}

	// 10. finance on matrices: a covariance in, weights out; an omitted (NULL)
	// matrix keeps the Odin default nil
	{
		S := [9]f64{4, 1, 2, 1, 3, 0, 2, 0, 5}
		wS := la.Matrix(f64){rows = 3, cols = 3, data = S[:]}
		same :: proc(h: ^c.Array_F64, w: []f64) -> bool {
			n: i64
			p := c.wotan_array_f64_data(h, &n)
			if int(n) != len(w) {return false}
			for v, i in w {if p[i] != v {return false}}
			return true
		}
		mv: ^c.Array_F64
		sm := c.wotan_finance_min_variance_portfolio(&S[0], 3, 3, &mv)
		wmv := fin.min_variance_portfolio(&wS)
		mv_ok := sm == .Ok && same(mv, wmv)
		// numpy: x = solve(S, 1), x / sum(x) = (1/6, 13/24, 7/24)
		ref := [3]f64{1.0 / 6, 13.0 / 24, 7.0 / 24}
		for v, i in wmv {mv_ok &&= abs(v - ref[i]) < 1e-15}
		c.wotan_array_f64_free(mv)
		delete(wmv)

		// one relative view: asset 1 beats asset 2 by 2 %; omega NULL = the
		// default P tau S P^T (an empty omega would be a certain view)
		prior := [3]f64{0.05, 0.06, 0.07}
		P := [3]f64{1, -1, 0}
		Q := [1]f64{0.02}
		wP := la.Matrix(f64){rows = 1, cols = 3, data = P[:]}
		bl: ^c.Finance_BlackLittermanResult
		sb := c.wotan_finance_black_litterman(&S[0], 3, 3, &prior[0], 3, &P[0], 1, 3, &Q[0], 1, 0.05, nil, 0, 0, nil, 0, &bl)
		wbl := fin.black_litterman(&wS, prior[:], &wP, Q[:], 0.05)
		nb: i64
		pb: [^]f64
		if sb == .Ok {pb = c.wotan_finance_blacklittermanresult_get_posterior_returns(bl, &nb)}
		bl_ok := sb == .Ok && nb == 3
		for i in 0 ..< 3 {bl_ok &&= pb[i] == wbl.posterior_returns[i]}
		c.wotan_finance_blacklittermanresult_free(bl)
		fin.black_litterman_result_free(&wbl)

		// refused: a covariance that is not positive definite, weights of the wrong length
		I := [4]f64{1, 2, 2, 1}
		mu := [2]f64{0.05, 0.06}
		w2 := [2]f64{0.5, 0.5}
		bad: ^c.Array_F64
		s1 := c.wotan_finance_max_sharpe_portfolio(&mu[0], 2, &I[0], 2, 2, 0, &bad)
		m1 := strings.clone(last_error(), context.temp_allocator)
		s2 := c.wotan_finance_risk_contributions(&w2[0], 2, &S[0], 3, 3, &bad)
		bad_ok := s1 == .Invalid_Argument && strings.contains(m1, "positive definite") && s2 == .Invalid_Argument && strings.contains(last_error(), "n x n") && bad == nil
		expect(&passed, &total, mv_ok && bl_ok && bad_ok, "finance on a 3 x 3 covariance: min_variance_portfolio (numpy's weights) and black_litterman with omega NULL give the direct calls' bits; a covariance that is not positive definite and weights of the wrong length are refused")
	}

	// 11. model results as handles: an ARIMA fit, its forecast, the fit inside
	// an auto-ARIMA result (borrowed), and a CDS curve passed back in
	{
		y := make([]f64, 200, context.temp_allocator)
		for t in 1 ..< len(y) {y[t] = 0.6 * y[t - 1] + 0.5 * math.sin(f64(t) * 1.7) + math.sin(f64(t) * 0.37)}
		vals :: proc(p: [^]f64, n: i64, w: []f64) -> bool {
			if int(n) != len(w) {return false}
			for v, i in w {if p[i] != v {return false}}
			return true
		}
		n: i64
		fit: ^c.Analytics_ArimaFitResult
		sf := c.wotan_analytics_arima_fit(&y[0], 200, 1, 0, 1, &fit)
		wfit := an.arima_fit(y, 1, 0, 1)
		ok := sf == .Ok && c.wotan_analytics_arimafitresult_get_sigma2(fit) == wfit.sigma2
		ok &&= vals(c.wotan_analytics_arimafitresult_get_phi(fit, &n), n, wfit.phi)
		ok &&= vals(c.wotan_analytics_arimafitresult_get_theta(fit, &n), n, wfit.theta)
		fc: ^c.Analytics_ArimaForecastResult
		sc := c.wotan_analytics_arima_forecast(&y[0], 200, fit, 1, 0, 1, 5, 0.05, &fc)
		wfc := an.arima_forecast(y, wfit, 1, 0, 1, 5, 0.05)
		ok &&= sc == .Ok && vals(c.wotan_analytics_arimaforecastresult_get_mean(fc, &n), n, wfc.mean)
		ok &&= vals(c.wotan_analytics_arimaforecastresult_get_upper(fc, &n), n, wfc.upper)
		c.wotan_analytics_arimaforecastresult_free(fc)
		c.wotan_analytics_arimafitresult_free(fit)
		an.arima_forecast_free(&wfc)
		an.arima_free(&wfit)

		auto: ^c.Analytics_ArimaAutoResult
		sa := c.wotan_analytics_arima_auto(&y[0], 200, 2, 1, 2, "aic", &auto)
		wauto := an.arima_auto(y, 2, 1, 2, "aic")
		inner := c.wotan_analytics_arimaautoresult_get_fit(auto)
		ok &&= sa == .Ok && c.wotan_analytics_arimaautoresult_get_p(auto) == i64(wauto.p) && c.wotan_analytics_arimaautoresult_get_q(auto) == i64(wauto.q)
		ok &&= vals(c.wotan_analytics_arimafitresult_get_phi(inner, &n), n, wauto.fit.phi) && c.wotan_analytics_arimafitresult_get_aic(inner) == wauto.fit.aic
		c.wotan_analytics_arimaautoresult_free(auto) // frees the borrowed fit too
		an.arima_auto_free(&wauto)

		tenors := [3]f64{1, 3, 5}
		spreads := [3]f64{0.01, 0.012, 0.014}
		curve: ^c.Finance_CDS_Curve
		sb := c.wotan_finance_bootstrap_cds_curve(&tenors[0], 3, &spreads[0], 3, 0.4, 0.03, 0.25, &curve)
		wcurve := fin.bootstrap_cds_curve(tenors[:], spreads[:], 0.4, 0.03, 0.25)
		surv: f64
		ss := c.wotan_finance_get_survival_prob(4, curve, &surv)
		ok &&= sb == .Ok && ss == .Ok && surv == fin.get_survival_prob(4, wcurve)
		ok &&= vals(c.wotan_finance_cds_curve_get_hazards(curve, &n), n, wcurve.hazards)
		c.wotan_finance_cds_curve_free(curve)
		fin.cds_curve_free(&wcurve)
		expect(&passed, &total, ok, "model results as handles: arima_fit and arima_forecast, the fit inside arima_auto (borrowed through _get_fit), and a bootstrapped CDS curve passed to get_survival_prob give the direct calls' bits")
	}

	// 12. machine learning (analytics/ML): a regression tree and a scaler +
	// ridge pipeline through C give the direct calls' bits; an X with too few
	// columns, sample weights for ridge and a NaN score are refused
	{
		same :: proc(a: ^c.Array_F64, w: []f64) -> bool {
			n: i64
			p := c.wotan_array_f64_data(a, &n)
			if int(n) != len(w) {return false}
			for v, i in w {if p[i] != v {return false}}
			return true
		}
		ok := true
		X := la.matrix_new(f64, 40, 3)
		defer la.matrix_free(&X)
		y := make([]f64, 40)
		defer delete(y)
		for i in 0 ..< 40 {
			for j in 0 ..< 3 {X.data[i * 3 + j] = math.sin(f64(i * (j + 2)) * 0.37)}
			y[i] = 2 * X.data[i * 3] - X.data[i * 3 + 2] + 0.1 * math.cos(f64(i))
		}

		tree: ^c.Ml_DecisionTree
		st1 := c.wotan_ml_dt_fit(&X.data[0], 40, 3, &y[0], 40, 4, 2, 0, .MSE, .None, nil, 0, &tree)
		wtree := ml.dt_fit(&X, y, ml.TreeParams{max_depth = 4, min_samples = 2})
		pred: ^c.Array_F64
		sp := c.wotan_ml_dt_predict(tree, &X.data[0], 40, 3, &pred)
		wpred := ml.dt_predict(&wtree, &X)
		ok &&= st1 == .Ok && sp == .Ok && same(pred, wpred)
		c.wotan_array_f64_free(pred)
		narrow: ^c.Array_F64
		ok &&= c.wotan_ml_dt_predict(tree, &X.data[0], 40, 1, &narrow) == .Invalid_Argument && narrow == nil
		c.wotan_ml_decisiontree_free(tree)
		delete(wpred)
		ml.dt_free(&wtree)

		pipe: ^c.Ml_Pipeline
		ok &&= c.wotan_ml_pipeline_new(&pipe) == .Ok
		ok &&= c.wotan_ml_pipeline_add_standard_scaler(pipe) == .Ok && c.wotan_ml_pipeline_set_ridge(pipe, 0.5, .Cholesky) == .Ok
		w1 := [40]f64{0 ..< 40 = 1}
		ok &&= c.wotan_ml_pipeline_fit(pipe, &X.data[0], 40, 3, &y[0], 40, &w1[0], 40) == .Invalid_Argument // ridge takes no weights
		ok &&= c.wotan_ml_pipeline_fit(pipe, &X.data[0], 40, 3, &y[0], 40, nil, 0) == .Ok
		wpipe := ml.pipeline_new()
		ml.pipeline_add_standard_scaler(&wpipe)
		ml.pipeline_set_ridge(&wpipe, ml.RidgeParams{lambda = 0.5, method = .Cholesky})
		ml.pipeline_fit(&wpipe, &X, y)
		pp: ^c.Array_F64
		ok &&= c.wotan_ml_pipeline_predict(pipe, &X.data[0], 40, 3, &pp) == .Ok
		wpp := ml.pipeline_predict(&wpipe, &X)
		ok &&= same(pp, wpp)
		c.wotan_array_f64_free(pp)
		ok &&= c.wotan_ml_pipeline_predict(pipe, &X.data[0], 60, 2, &pp) == .Invalid_Argument
		c.wotan_ml_pipeline_free(pipe)
		delete(wpp)
		ml.pipeline_free(&wpipe)

		// logistic regression: its options hold optimize's OptimizerType
		yb := make([]f64, 40)
		defer delete(yb)
		for v, i in y {yb[i] = 1 if v > 0 else 0}
		lr: ^c.Ml_LogisticRegression
		sl := c.wotan_ml_logistic_fit(&X.data[0], 40, 3, &yb[0], 40, 1, 200, 1e-8, 0.1, 1, .LBFGS, .None, nil, 0, &lr)
		wlr := ml.logistic_fit(&X, yb, ml.LogisticParams{C = 1, max_iter = 200, tol = 1e-8, learning_rate = 0.1, fit_intercept = true, optimizer_type = .LBFGS})
		lp: ^c.Array_F64
		ok &&= sl == .Ok && c.wotan_ml_logistic_predict_proba(lr, &X.data[0], 40, 3, &lp) == .Ok
		wlp := ml.logistic_predict_proba(&wlr, &X)
		ok &&= same(lp, wlp) && c.wotan_ml_logisticregression_get_bias(lr) == wlr.bias
		c.wotan_array_f64_free(lp)
		c.wotan_ml_logisticregression_free(lr)
		delete(wlp)
		ml.logistic_free(&wlr)
		ok &&= c.wotan_ml_logistic_fit(&X.data[0], 40, 3, &y[0], 40, 1, 200, 1e-8, 0.1, 1, .LBFGS, .None, nil, 0, &lr) == .Invalid_Argument // labels not 0/1
		bad_opt := transmute(c.Optimize_OptimizerType)i32(9)
		ok &&= c.wotan_ml_logistic_fit(&X.data[0], 40, 3, &yb[0], 40, 1, 200, 1e-8, 0.1, 1, bad_opt, .None, nil, 0, &lr) == .Invalid_Argument

		labels := [4]f64{0, 1, 0, 1}
		scores := [4]f64{0.1, math.nan_f64(), 0.3, 0.8}
		auc: f64
		ok &&= c.wotan_ml_metrics_roc_auc(&labels[0], 4, &scores[0], 4, 1, &auc) == .Invalid_Argument
		expect(&passed, &total, ok, "machine learning: dt_fit/dt_predict, a standard-scaler + ridge pipeline and logistic_fit (L-BFGS, an enum of optimize) give the direct calls' bits; too few columns, weights for ridge, labels other than 0/1, an optimizer out of range and a NaN score are refused")
	}

	// 13. stats leftovers: distribution fits (the generic Fit_Result(D) as one
	// C struct) and options with a u64 seed, a fixed array and []bool
	{
		eq :: proc(p: [^]f64, n: i64, w: []f64) -> bool {
			if int(n) != len(w) {return false}
			for v, i in w {if p[i] != v {return false}}
			return true
		}
		ok := true
		x := make([]f64, 30)
		defer delete(x)
		for i in 0 ..< 30 {x[i] = 1 + 0.9 * math.sin(f64(i) * 1.3) + f64(i) * 0.05}
		fg: c.Stats_Distribution_Fit
		sg := c.wotan_stats_fit_gamma(&x[0], 30, &fg)
		wg, wok := st.fit_gamma(x)
		ok &&= sg == .Ok && wok && fg.n_params == 2 && fg.params[0] == wg.dist.shape && fg.params[1] == wg.dist.scale
		ok &&= fg.se[1] == wg.se[1] && fg.cov[1] == wg.cov[0][1] && fg.aic == wg.aic && fg.n == 30 && fg.k == 2 && (fg.converged == 1) == wg.converged
		counts := [6]f64{3, 5, 2, 7, 4, 6}
		fb: c.Stats_Distribution_Fit
		wb, _ := st.fit_binomial(counts[:], 10)
		ok &&= c.wotan_stats_fit_binomial(&counts[0], 6, 10, &fb) == .Ok && fb.params[0] == 10 && fb.params[1] == wb.dist.p && math.is_nan(fb.se[0]) && fb.k == 1
		x[3] = -1
		ok &&= c.wotan_stats_fit_gamma(&x[0], 30, &fg) == .Failed && fg.n_params == 0 // outside the support
		x[3] = 1

		// MVN probability by the lattice rule with a seed (u64)
		lim := [3]f64{0.5, 1, 0.2}
		mu := [3]f64{0, 0, 0}
		cv := [9]f64{1, 0.5, 0.3, 0.5, 1, 0.4, 0.3, 0.4, 1}
		mo: c.Stats_Mvn_Options
		c.wotan_stats_mvn_options_init(&mo)
		mo.method = .Lattice
		mo.seed = 12345
		mr: c.Stats_Mvn_Result
		mok: i32
		wm, _ := st.mvn_cdf(lim[:], mu[:], cv[:], st.Mvn_Options{method = .Lattice, seed = 12345})
		ok &&= c.wotan_stats_mvn_cdf(&lim[0], 3, &mu[0], 3, &cv[0], 9, &mo, &mr, &mok) == .Ok && mok == 1 && mr.probability == wm.probability && mr.error == wm.error

		// rlm with Huber's k = 1.5 in the fixed array tuning
		y := make([]f64, 30)
		defer delete(y)
		for i in 0 ..< 30 {y[i] = 2 + 3 * x[i] + 0.2 * math.cos(f64(i) * 2.1)}
		y[7] += 4 // an outlier
		xs := [][]f64{x}
		xp := [1][^]f64{&x[0]}
		xl := [1]i64{30}
		names := []string{"x"}
		cn := []cstring{"x"}
		ro: c.Stats_Rlm_Options
		c.wotan_stats_rlm_options_init(&ro)
		ro.tuning = {1.5, 0, 0}
		rh: ^c.Stats_Rlm_Result
		wr, _ := st.rlm(y, xs, names, st.Rlm_Options{tuning = {1.5, 0, 0}})
		n: i64
		ok &&= c.wotan_stats_rlm(&y[0], 30, &xp[0], &xl[0], 1, &cn[0], 1, &ro, &rh) == .Ok
		ok &&= eq(c.wotan_stats_rlm_result_get_params(rh, &n), n, wr.params)
		c.wotan_stats_rlm_result_free(rh)
		st.rlm_destroy(&wr)

		// loess on two predictors, the second conditionally parametric ([]bool)
		z := make([]f64, 30)
		defer delete(z)
		for i in 0 ..< 30 {z[i] = math.cos(f64(i) * 0.7)}
		x2 := [][]f64{x, z}
		xp2 := [2][^]f64{&x[0], &z[0]}
		xl2 := [2]i64{30, 30}
		names2 := []string{"x", "z"}
		cn2 := []cstring{"x", "z"}
		par := [2]i32{0, 1}
		lo: c.Stats_Loess_Options
		c.wotan_stats_loess_options_init(&lo)
		lo.span = 0.9
		lo.parametric = &par[0]
		lo.parametric_len = 2
		lh: ^c.Stats_Loess_Result
		wl, _ := st.loess(y, x2, names2, st.Loess_Options{span = 0.9, parametric = []bool{false, true}})
		ok &&= c.wotan_stats_loess(&y[0], 30, &xp2[0], &xl2[0], 2, &cn2[0], 2, &lo, &lh) == .Ok
		ok &&= eq(c.wotan_stats_loess_result_get_fitted(lh, &n), n, wl.fitted)
		lo.parametric_len = 1 // one flag for two predictors
		lbad: ^c.Stats_Loess_Result
		ok &&= c.wotan_stats_loess(&y[0], 30, &xp2[0], &xl2[0], 2, &cn2[0], 2, &lo, &lbad) != .Ok && lbad == nil
		c.wotan_stats_loess_result_free(lh)
		st.loess_destroy(&wl)
		expect(&passed, &total, ok, "stats leftovers: fit_gamma and fit_binomial (one C struct for Fit_Result(D)) and a fit outside the support refused; mvn_cdf by the lattice rule with a u64 seed, rlm with a fixed-array tuning and loess with a []bool option give the direct calls' bits; a parametric flag missing is refused")
	}

	// 14. in-place procedures: the C arrays are written (solves, accumulating
	// products, optimizer steps, pricers into out) with the direct calls' bits
	{
		ok := true
		// lu_factor then lu_solve_factored, both from C, against the direct pair
		a := [9]f64{4, 1, 2, 1, 5, 3, 2, 3, 6}
		piv: [3]i64
		res: i32
		ok &&= c.wotan_linalg_lu_factor(&a[0], 9, 3, &piv[0], 3, 0, &res) == .Ok && res == 1
		b := [3]f64{1, 2, 3}
		ok &&= c.wotan_linalg_lu_solve_factored(&a[0], 9, 3, &piv[0], 3, &b[0], 3) == .Ok
		wa := [9]f64{4, 1, 2, 1, 5, 3, 2, 3, 6}
		wp: [3]int
		wb := [3]f64{1, 2, 3}
		la.lu_factor(wa[:], 3, wp[:])
		la.lu_solve_factored(wa[:], 3, wp[:], wb[:])
		ok &&= b == wb
		bad := [3]i64{0, 7, 2} // a pivot out of range
		ok &&= c.wotan_linalg_lu_solve_factored(&a[0], 9, 3, &bad[0], 3, &b[0], 3) == .Invalid_Argument

		// out += a b accumulates into the caller's matrix
		m1 := [6]f64{1, 2, 3, 4, 5, 6} // 2 x 3
		m2 := [6]f64{1, 0, 0, 1, 1, 1} // 3 x 2
		acc := [6]f64{10, 10, 10, 10, 0, 0}
		ok &&= c.wotan_linalg_matmul_nn_acc_simd(&m1[0], 2, 3, &m2[0], 3, 2, &acc[0], 2, 2) == .Ok
		ok &&= acc == [6]f64{14, 15, 20, 21, 0, 0}
		ok &&= c.wotan_linalg_matmul_nn_acc_simd(&m1[0], 2, 3, &m2[0], 3, 2, &acc[0], 2, 3) == .Invalid_Argument

		// two Adam steps on w, m and v
		w := [3]f64{0.5, -1, 2}
		g := [3]f64{0.1, -0.2, 0.3}
		mm, vv: [3]f64
		ww, wm, wv := w, mm, vv
		for t in 1 ..= 2 {
			ok &&= c.wotan_optimize_adam_update(&w[0], 3, &g[0], 3, &mm[0], 3, &vv[0], 3, 0.01, 0.9, 0.999, 1e-8, 0.01, i64(t)) == .Ok
			opt.adam_update(ww[:], g[:], wm[:], wv[:], 0.01, 0.9, 0.999, 1e-8, 0.01, t)
		}
		ok &&= w == ww && mm == wm && vv == wv
		ok &&= c.wotan_optimize_adam_update(&w[0], 3, &g[0], 2, &mm[0], 3, &vv[0], 3, 0.01, 0.9, 0.999, 1e-8, 0, 1) == .Invalid_Argument

		// Heston prices by COS into out, one per strike
		k := [3]f64{90, 100, 110}
		out: [3]f64
		hp := fin.Heston_Params{v0 = 0.04, kappa = 1.5, theta = 0.04, sigma = 0.5, rho = -0.7}
		ok &&= c.wotan_finance_heston_prices_cos(100, &k[0], 3, 1, 0.02, 0.04, 1.5, 0.04, 0.5, -0.7, .Call, &out[0], 3, 64, 0) == .Ok
		wo: [3]f64
		fin.heston_prices_cos(100, k[:], 1, 0.02, hp, .Call, wo[:])
		ok &&= out == wo && out[1] > 0
		ok &&= c.wotan_finance_heston_prices_cos(100, &k[0], 3, 1, 0.02, 0.04, 1.5, 0.04, 0.5, -0.7, .Call, &out[0], 2, 64, 0) == .Invalid_Argument
		expect(&passed, &total, ok, "in-place procedures: lu_factor + lu_solve_factored, an accumulating matmul, two Adam steps and Heston COS prices write the caller's arrays with the direct calls' bits; a pivot out of range, a wrong output shape and short arrays are refused")
	}
	// 15. behavioral_finance: a struct constant as default (BSV_1998), finance's
	// Heston_Params as fields, an array of structs ([]Trade), a [][]f64 result
	// (wotan_array_array_f64), a []bool result as 0/1, arrays written in place,
	// and the hand-written calibration, mental account and signal
	{
		// bits, so that NaN equals NaN
		eq :: proc(p: [^]f64, n: i64, w: []f64) -> bool {
			if int(n) != len(w) {return false}
			for v, i in w {if transmute(u64)p[i] != transmute(u64)v {return false}}
			return true
		}
		ok := true
		shocks := [6]f64{1, 1, -1, 1, 1, 1}
		ba: ^c.Array_F64
		p := bf.BSV_1998
		ok &&= c.wotan_behavioral_finance_bsv_beliefs(&shocks[0], 6, 0.5, p.pi_L, p.pi_H, p.lambda1, p.lambda2, p.delta, &ba) == .Ok
		wb := bf.bsv_beliefs(shocks[:])
		n: i64
		ok &&= eq(c.wotan_array_f64_data(ba, &n), n, wb)
		c.wotan_array_f64_free(ba)
		delete(wb)

		// past returns of 2 assets over 8 periods: one row per asset
		r1 := [8]f64{0.01, -0.02, 0.03, 0.01, 0.00, 0.02, -0.01, 0.04}
		r2 := [8]f64{-0.01, 0.02, 0.01, -0.03, 0.02, 0.01, 0.00, -0.02}
		rp := [2][^]f64{&r1[0], &r2[0]}
		rl := [2]i64{8, 8}
		ph: ^c.Array_Array_F64
		ok &&= c.wotan_behavioral_finance_past_return(&rp[0], &rl[0], 2, 3, 1, nil, 0, .Compound, &ph) == .Ok
		wp := bf.past_return([][]f64{r1[:], r2[:]}, 3, 1)
		ok &&= c.wotan_array_array_f64_count(ph) == 2
		for i in 0 ..< 2 {
			row := c.wotan_array_array_f64_row(ph, i64(i), &n)
			ok &&= eq(row, n, wp[i])
		}
		ok &&= c.wotan_array_array_f64_row(ph, 2, &n) == nil && n == 0
		c.wotan_array_array_f64_free(ph)
		bf.signal_panel_free(wp)
		ok &&= c.wotan_behavioral_finance_past_return(&rp[0], &rl[0], 2, 0, 1, nil, 0, .Compound, &ph) == .Invalid_Argument && ph == nil

		// Odean's disposition counts from trades as C structs
		pa := [4]f64{10, 11, 12, 9}
		pb := [4]f64{20, 18, 21, 22}
		pp := [2][^]f64{&pa[0], &pb[0]}
		pl := [2]i64{4, 4}
		trades := [4]c.Behavioral_Finance_Trade{{0, 0, 0, 10, 10}, {0, 1, 0, 5, 20}, {0, 0, 2, -10, 12}, {1, 1, 1, 3, 18}}
		wt := []bf.Trade{{0, 0, 0, 10, 10}, {0, 1, 0, 5, 20}, {0, 0, 2, -10, 12}, {1, 1, 1, 3, 18}}
		dc: c.Behavioral_Finance_Disposition_Counts
		ok &&= c.wotan_behavioral_finance_odean_disposition(&trades[0], 4, &pp[0], &pl[0], 2, 1, &dc) == .Ok
		wd := bf.odean_disposition(wt, [][]f64{pa[:], pb[:]})
		ok &&= dc.realized_gains == i64(wd.realized_gains) && dc.paper_losses == i64(wd.paper_losses) && dc.pgr == wd.pgr && dc.realized_gains == 1
		trades[2].quantity = -11 // a sale larger than the position
		ok &&= c.wotan_behavioral_finance_odean_disposition(&trades[0], 4, &pp[0], &pl[0], 2, 1, &dc) == .Invalid_Argument

		// double_sort writes the two groups into the caller's arrays
		f1 := [6]f64{0.3, -0.1, 0.5, 0.2, -0.4, 0.1}
		f2 := [6]f64{1, 3, 2, 6, 5, 4}
		g1, g2: [6]i64
		ok &&= c.wotan_behavioral_finance_double_sort(&f1[0], 6, &f2[0], 6, 2, 3, &g1[0], 6, &g2[0], 6, .Sequential) == .Ok
		wg1, wg2: [6]int
		bf.double_sort(f1[:], f2[:], 2, 3, wg1[:], wg2[:])
		for i in 0 ..< 6 {ok &&= g1[i] == i64(wg1[i]) && g2[i] == i64(wg2[i])}

		// sentiment_select_lags: a []bool as 0 and 1
		cur, lag: [2][20]f64
		for t in 0 ..< 20 {
			cur[0][t], lag[0][t] = math.sin(f64(t)), math.sin(f64(t) - 1)
			cur[1][t], lag[1][t] = math.cos(f64(t) * 0.7), math.cos(f64(t) * 0.7 - 0.5)
		}
		cp := [2][^]f64{&cur[0][0], &cur[1][0]}
		lp := [2][^]f64{&lag[0][0], &lag[1][0]}
		ll := [2]i64{20, 20}
		sh: ^c.Array_I64
		ok &&= c.wotan_behavioral_finance_sentiment_select_lags(&cp[0], &ll[0], 2, &lp[0], &ll[0], 2, nil, 0, &sh) == .Ok
		ws := bf.sentiment_select_lags([][]f64{cur[0][:], cur[1][:]}, [][]f64{lag[0][:], lag[1][:]})
		sd := c.wotan_array_i64_data(sh, &n)
		ok &&= n == 2 && sd[0] == (1 if ws[0] else 0) && sd[1] == (1 if ws[1] else 0)
		c.wotan_array_i64_free(sh)
		delete(ws)

		// a behavioral Heston price: finance's Heston_Params as fields
		hp := fin.Heston_Params{0.04, 1.5, 0.04, 0.5, -0.7}
		tk := bf.TK92_PARAMS
		hv: f64
		ok &&= c.wotan_behavioral_finance_behavioral_heston_price(100, 100, 0.5, 0.02, hp.v0, hp.kappa, hp.theta, hp.sigma, hp.rho, tk.alpha, tk.beta, tk.lambda, tk.gamma, tk.gamma_minus, .Tversky_Kahneman, .Call, .Writer, .Aggregated, 400, 200, &hv) == .Ok
		ok &&= hv == bf.behavioral_heston_price(100, 100, 0.5, 0.02, hp, tk, .Call, .Writer, .Aggregated, 400, 200) && hv > 0

		// calibration of prospect theory to three call prices, lambda held
		pts := [3]c.Finance_VolSurfacePoint{{95, 0.5, 0.2, 8.6}, {100, 0.5, 0.2, 5.9}, {105, 0.5, 0.2, 3.9}}
		wpts := []fin.VolSurfacePoint{{95, 0.5, 0.2, 8.6}, {100, 0.5, 0.2, 5.9}, {105, 0.5, 0.2, 3.9}}
		su: c.Behavioral_Finance_Prospect_Calibration_Setup
		c.wotan_behavioral_finance_prospect_calibration_setup_init(&su)
		su.fixed = 1 << u32(c.Behavioral_Finance_Prospect_Param.Lambda)
		su.max_iter = 30
		su.n_points = 200
		cal: c.Behavioral_Finance_Prospect_Calibration
		ok &&= c.wotan_behavioral_finance_calibrate_prospect_theory(&pts[0], 3, 100, 0.02, 0.05, 0.2, &su, nil, 0, &cal) == .Ok
		wc := bf.calibrate_prospect_theory(wpts, 100, 0.02, 0.05, 0.2, {fixed = {.Lambda}, max_iter = 30, n_points = 200})
		ok &&= cal.params.alpha == wc.params.alpha && cal.params.lambda == 2.25 && cal.rmse == wc.rmse && cal.iterations == i64(wc.iterations)
		pts[1].expiry = 0
		ok &&= c.wotan_behavioral_finance_calibrate_prospect_theory(&pts[0], 3, 100, 0.02, 0.05, 0.2, &su, nil, 0, &cal) == .Invalid_Argument

		// one mental account on two assets
		mu := [2]f64{0.05, 0.10}
		cv := [4]f64{0.04, 0.01, 0.01, 0.09}
		acc: c.Behavioral_Finance_Mental_Account
		acc.struct_size = size_of(acc)
		acc.threshold = -0.10
		acc.probability = 0.05
		mw: ^c.Array_F64
		mr: c.Behavioral_Finance_Mental_Account_Result
		ok &&= c.wotan_behavioral_finance_mental_account_portfolio(&mu[0], 2, &cv[0], 2, 2, &acc, 1, &mw, &mr) == .Ok
		wcv := la.Matrix(f64){rows = 2, cols = 2, data = cv[:]}
		wm := bf.mental_account_portfolio(mu[:], &wcv, {threshold = -0.10, probability = 0.05}, true)
		ok &&= eq(c.wotan_array_f64_data(mw, &n), n, wm.weights) && mr.gamma == wm.gamma && i32(mr.status) == i32(wm.status)
		c.wotan_array_f64_free(mw)
		delete(wm.weights)
		acc.probability = 1
		ok &&= c.wotan_behavioral_finance_mental_account_portfolio(&mu[0], 2, &cv[0], 2, 2, &acc, 1, &mw, &mr) == .Invalid_Argument && mw == nil

		// the behavioral signal's texts
		sig: c.Behavioral_Finance_Behavioral_Signal
		vals := c.Behavioral_Finance_Prospect_Values{tk.alpha, tk.beta, tk.lambda, tk.gamma, tk.gamma_minus, .Tversky_Kahneman}
		rb, ab: [128]u8
		ok &&= c.wotan_behavioral_finance_generate_behavioral_signal(&vals, 0.15, 0.25, &rb[0], 128, &ab[0], 128, &sig) == .Ok
		wsg := bf.generate_behavioral_signal(tk, 0.15, 0.25)
		ok &&= string(cstring(&rb[0])) == wsg.regime && string(cstring(&ab[0])) == wsg.action && sig.regime_len == i64(len(wsg.regime)) && sig.conviction == wsg.conviction
		expect(&passed, &total, ok, "behavioral_finance: BSV beliefs with the struct constant's values, past returns as a wotan_array_array_f64, Odean's counts from C trades, double_sort into the caller's arrays, sentiment lags as 0/1, a behavioral Heston price, a prospect-theory calibration with lambda held, a mental account and the signal's texts give the direct calls' bits; lookback 0, a sale larger than the position, an expiry of 0 and a probability of 1 are refused")
	}
	// 16. ml_finance: an enum with a backing type (HRP's linkage), an array of
	// structs as a result (triple-barrier labels), a callback left out at its nil
	// default (backtest_overfitting's metric), weights written in place, and the
	// hand-written event study and VRP signal
	{
		ok := true
		cv := [9]f64{0.04, 0.006, 0.002, 0.006, 0.09, 0.01, 0.002, 0.01, 0.0625}
		hh: ^c.Ml_Finance_HRPResult
		ok &&= c.wotan_ml_finance_hrp_allocate_cov(&cv[0], 3, 3, .Correlation_Distance, &hh) == .Ok
		wcv := la.Matrix(f64){rows = 3, cols = 3, data = cv[:]}
		wh := mlf.hrp_allocate_cov(&wcv, linkage = .Correlation_Distance)
		n: i64
		hw := c.wotan_ml_finance_hrpresult_get_weights(hh, &n)
		ok &&= n == 3
		for i in 0 ..< 3 {ok &&= hw[i] == wh.weights[i]}
		c.wotan_ml_finance_hrpresult_free(hh)
		mlf.hrp_result_free(&wh)
		cv[4] = 0 // an asset without variance
		ok &&= c.wotan_ml_finance_hrp_allocate_cov(&cv[0], 3, 3, .Correlation_Distance, &hh) == .Invalid_Argument && hh == nil

		// triple-barrier labels: an array of C structs
		cl := [10]f64{100, 101, 103, 102, 99, 97, 98, 104, 105, 103}
		tg := [10]f64{0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02}
		ev := [3]i64{0, 3, 5}
		tb: ^c.Ml_Finance_TripleBarrierLabel_Array
		ok &&= c.wotan_ml_finance_triple_barrier_labels(&cl[0], 10, &ev[0], 3, &tg[0], 10, 1, 1, 4, 0, 0, nil, 0, &tb) == .Ok
		wl := mlf.triple_barrier_labels(cl[:], []int{0, 3, 5}, tg[:], {profit_taking = 1, stop_loss = 1, max_holding = 4})
		ok &&= c.wotan_ml_finance_triplebarrierlabel_array_count(tb) == i64(len(wl)) && len(wl) == 3
		for l, i in wl {
			cl_: c.Ml_Finance_TripleBarrierLabel
			ok &&= c.wotan_ml_finance_triplebarrierlabel_array_get(tb, i64(i), &cl_) == .Ok
			ok &&= cl_.end == i64(l.end) && cl_.ret == l.ret && cl_.label == i64(l.label) && i32(cl_.barrier) == i32(l.barrier)
		}
		ok &&= c.wotan_ml_finance_triplebarrierlabel_array_get(tb, 3, &{}) == .Invalid_Argument
		c.wotan_ml_finance_triplebarrierlabel_array_free(tb)
		delete(wl)
		ev[2] = 10 // an event outside the targets
		ok &&= c.wotan_ml_finance_triple_barrier_labels(&cl[0], 10, &ev[0], 3, &tg[0], 10, 1, 1, 4, 0, 0, nil, 0, &tb) == .Invalid_Argument

		// the probability of backtest overfitting of 4 strategies over 40 periods
		R := make([]f64, 160)
		defer delete(R)
		for v, i in R {_ = v; R[i] = 0.01 * math.sin(f64(i) * 1.7) + 0.002 * f64(i % 4)}
		pb: ^c.Ml_Finance_PBOResult
		ok &&= c.wotan_ml_finance_backtest_overfitting(&R[0], 40, 4, 8, &pb) == .Ok
		wR := la.Matrix(f64){rows = 40, cols = 4, data = R}
		wpb := mlf.backtest_overfitting(&wR, 8)
		ok &&= c.wotan_ml_finance_pboresult_get_pbo(pb) == wpb.pbo
		c.wotan_ml_finance_pboresult_free(pb)
		mlf.pbo_result_free(&wpb)
		ok &&= c.wotan_ml_finance_backtest_overfitting(&R[0], 40, 4, 7, &pb) == .Invalid_Argument

		// time-decay weights in place
		tw := [4]f64{1, 1, 1, 1}
		un := [4]f64{0.5, 0.8, 0.3, 0.6}
		ok &&= c.wotan_ml_finance_time_decay_weights(&tw[0], 4, &un[0], 4, 0.5) == .Ok
		ww := [4]f64{1, 1, 1, 1}
		mlf.time_decay_weights(ww[:], un[:], 0.5)
		ok &&= tw == ww

		// an event study: CARs and the matched dates (copied from the input)
		dates := [8]cstring{"d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"}
		rets := [8]f64{0.01, -0.01, 0.02, 0.0, 0.03, -0.02, 0.01, 0.0}
		evd := [2]cstring{"d6", "zz"}
		es: c.Ml_Finance_Event_Study
		ca: ^c.Array_F64
		ds: ^c.String_List
		ok &&= c.wotan_ml_finance_compute_car(&dates[0], 8, &rets[0], 8, &evd[0], 2, -5, -1, 0, 1, &es, &ca, &ds) == .Ok
		wd := []string{"d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"}
		we := mlf.compute_car(wd, rets[:], []string{"d6", "zz"}, -5, -1, 0, 1, context.allocator)
		ok &&= es.num_events == 1 && es.mean_car == we.mean_car && c.wotan_array_f64_data(ca, &n)[0] == we.car_values[0]
		db: [8]u8
		ok &&= c.wotan_string_list_count(ds) == 1 && c.wotan_string_list_get(ds, 0, &db[0], 8) == 2 && string(cstring(&db[0])) == "d6"
		c.wotan_array_f64_free(ca)
		c.wotan_string_list_free(ds)
		mlf.event_study_result_free(&we, context.allocator)

		// the VRP signal's recommendation
		vs: c.Ml_Finance_VRP_Signal
		rb: [96]u8
		ok &&= c.wotan_ml_finance_compute_vrp(25, 0.009, 2, 3, &rb[0], 96, &vs) == .Ok
		wv := mlf.compute_vrp(25, 0.009, 2, 3)
		ok &&= vs.z_score == wv.z_score && string(cstring(&rb[0])) == wv.recommendation && vs.recommendation_len == i64(len(wv.recommendation))
		expect(&passed, &total, ok, "ml_finance: HRP weights with a backed enum, triple-barrier labels as an array of C structs, the probability of backtest overfitting (metric left at nil), time-decay weights in place, an event study (CARs and copied dates) and the VRP signal's text give the direct calls' bits; an asset without variance, an event outside the targets, an odd n_blocks and an index past the labels are refused")
	}
	// 17. plot: PNG files from C equal the files of the direct calls, byte for
	// byte: the default config (NULL: DEFAULT_PLOT_CONFIG), a config with texts
	// and u8 colours, a forest plot with an optional summary (a pointer to an
	// options struct), and lines drawn on an image of the raster API (also past
	// its edges); an image too large and a negative size are refused
	{
		ok := true
		same :: proc(a, b: string) -> bool {
			x, xerr := os.read_entire_file(a, context.allocator)
			y, yerr := os.read_entire_file(b, context.allocator)
			defer {delete(x); delete(y)}
			return xerr == nil && yerr == nil && len(x) > 100 && string(x) == string(y)
		}
		xs := [5]f64{1, 2, 3, 4, 5}
		ys := [5]f64{2, 1, 4, 3, 5}
		res: i32
		ok &&= c.wotan_plot_line_png(&xs[0], 5, &ys[0], 5, "demo_files/capi_plot_line.png", nil, &res) == .Ok && res == 1
		pl.line_png(xs[:], ys[:], "demo_files/capi_plot_line_odin.png")
		ok &&= same("demo_files/capi_plot_line.png", "demo_files/capi_plot_line_odin.png")

		cfg: c.Plot_PlotConfig
		c.wotan_plot_plotconfig_init(&cfg)
		cfg.width, cfg.height = 400, 300
		cfg.title, cfg.x_label = "Returns", "day"
		cfg.point_color = {20, 120, 60, 255}
		cfg.show_grid = 1
		cfg.line_style = .Dashed
		ok &&= c.wotan_plot_line_png(&xs[0], 5, &ys[0], 5, "demo_files/capi_plot_cfg.png", &cfg, &res) == .Ok && res == 1
		pl.line_png(xs[:], ys[:], "demo_files/capi_plot_cfg_odin.png", {width = 400, height = 300, title = "Returns", x_label = "day", point_color = {20, 120, 60, 255}, show_grid = true, line_style = .Dashed})
		ok &&= same("demo_files/capi_plot_cfg.png", "demo_files/capi_plot_cfg_odin.png")
		cfg.width = 20000
		ok &&= c.wotan_plot_line_png(&xs[0], 5, &ys[0], 5, "demo_files/capi_plot_big.png", &cfg, &res) == .Invalid_Argument

		// a forest plot with its summary diamond
		labs := [3]cstring{"A", "B", "C"}
		est := [3]f64{0.2, 0.5, 0.35}
		lo := [3]f64{0.0, 0.2, 0.1}
		hi := [3]f64{0.4, 0.8, 0.6}
		sm := c.Plot_Forest_Summary{struct_size = size_of(c.Plot_Forest_Summary), label = "Pooled", estimate = 0.36, ci_low = 0.2, ci_high = 0.5}
		ok &&= c.wotan_plot_forest_png(&labs[0], 3, &est[0], 3, &lo[0], 3, &hi[0], 3, "demo_files/capi_plot_forest.png", nil, 0, &sm, 0, nil, &res) == .Ok && res == 1
		ws := pl.Forest_Summary{label = "Pooled", estimate = 0.36, ci_low = 0.2, ci_high = 0.5}
		pl.forest_png([]string{"A", "B", "C"}, est[:], lo[:], hi[:], "demo_files/capi_plot_forest_odin.png", summary = &ws)
		ok &&= same("demo_files/capi_plot_forest.png", "demo_files/capi_plot_forest_odin.png")

		// the raster API: lines on a 60 x 40 image, one running past the edges
		im: ^c.Plot_Image
		ok &&= c.wotan_plot_image_new(60, 40, &im) == .Ok
		ok &&= c.wotan_plot_draw_line(im, 0, 0, 59, 39, 200, 30, 30, 255) == .Ok
		ok &&= c.wotan_plot_draw_line(im, -20, 50, 90, -10, 30, 30, 200, 255) == .Ok
		ok &&= c.wotan_plot_image_save_png(im, "demo_files/capi_plot_image.png", &res) == .Ok && res == 1
		c.wotan_plot_image_free(im)
		wi := pl.image_new(60, 40)
		pl.draw_line(&wi, 0, 0, 59, 39, {200, 30, 30, 255})
		pl.draw_line(&wi, -20, 50, 90, -10, {30, 30, 200, 255})
		pl.image_save_png(&wi, "demo_files/capi_plot_image_odin.png")
		pl.image_free(&wi)
		ok &&= same("demo_files/capi_plot_image.png", "demo_files/capi_plot_image_odin.png")
		ok &&= c.wotan_plot_image_new(-1, 40, &im) == .Invalid_Argument && im == nil
		expect(&passed, &total, ok, "plot: a line chart with the default config (NULL) and with texts, u8 colours, a grid and a dashed line, a forest plot with its summary and lines drawn on an image (also past its edges) write the same PNG bytes as the direct calls; an image of 20000 pixels and a negative size are refused")
	}
	// 18. tensor: a wotan_tensor is the graph node itself. Gradients of
	// sum(x @ w) match the closed form; a dense layer with tanh and an MSE loss,
	// a classifier (softmax, cross-entropy) and a Cholesky solve give the same
	// values and gradients as the direct calls, bit for bit; a graph scope
	// releases its op results; wrong shapes, targets and scope misuse are refused
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		bits_eq :: proc(a, b: []f64) -> bool {
			if len(a) != len(b) {return false}
			for v, i in a {if transmute(u64)v != transmute(u64)b[i] {return false}}
			return true
		}
		vals :: proc(t: ^c.Tensor, grad := false) -> []f64 {
			n := c.wotan_tensor_grad(t, nil, 0) if grad else c.wotan_tensor_values(t, nil, 0)
			out := make([]f64, n, context.temp_allocator)
			if grad {c.wotan_tensor_grad(t, raw_data(out), n)} else {c.wotan_tensor_values(t, raw_data(out), n)}
			return out
		}
		xd := [6]f64{0.5, -1, 2, 0.25, -0.75, 1.5}
		wd := [4]f64{0.3, -0.2, 0.8, 0.1}
		bd := [2]f64{0.05, -0.1}
		td := [6]f64{0.2, -0.4, 0.9, 0.1, -0.3, 0.6}
		x, w, b, tg, h, y, loss: ^c.Tensor
		ok &&= c.wotan_tensor_new(&xd[0], 6, 3, 2, 0, &x) == .Ok
		ok &&= c.wotan_tensor_new(&wd[0], 4, 2, 2, 1, &w) == .Ok
		ok &&= c.wotan_tensor_new(&bd[0], 2, 1, 2, 1, &b) == .Ok
		ok &&= c.wotan_tensor_new(&td[0], 6, 3, 2, 0, &tg) == .Ok
		// d sum(x @ w) / d w[i][j] = Σ_r x[r][i]
		s: ^c.Tensor
		ok &&= c.wotan_tensor_matmul(x, w, &h) == .Ok && c.wotan_tensor_sum(h, &s) == .Ok
		ok &&= c.wotan_tensor_backward(s) == .Ok
		g := vals(w, true)
		col0, col1 := xd[0] + xd[2] + xd[4], xd[1] + xd[3] + xd[5]
		ok &&= len(g) == 4 && g[0] == col0 && g[1] == col0 && g[2] == col1 && g[3] == col1
		roots := [2]^c.Tensor{s, nil}
		ok &&= c.wotan_tensor_free_graph(&roots[0], 2) == .Ok
		ok &&= c.wotan_tensor_zero_grad(w) == .Ok
		// a dense layer: tanh(x @ w + b), MSE against the target
		ok &&= c.wotan_tensor_linear(x, w, b, &h) == .Ok && c.wotan_tensor_tanh(h, &y) == .Ok
		ok &&= c.wotan_tensor_mse_loss(y, tg, &loss) == .Ok && c.wotan_tensor_backward(loss) == .Ok
		lv: f64
		ok &&= c.wotan_tensor_item(loss, &lv) == .Ok
		{
			ox := wt.tensor_new(la.matrix_from_flat(xd[:], 3, 2))
			ow := wt.tensor_new(la.matrix_from_flat(wd[:], 2, 2), true)
			ob := wt.tensor_new(la.matrix_from_flat(bd[:], 1, 2), true)
			ot := wt.tensor_new(la.matrix_from_flat(td[:], 3, 2))
			ol := wt.tensor_mse_loss(wt.tensor_tanh(wt.tensor_linear(ox, ow, ob)), ot)
			wt.tensor_backward(ol)
			ok &&= transmute(u64)lv == transmute(u64)wt.tensor_item(ol)
			ok &&= bits_eq(vals(w, true), ow.grad.data) && bits_eq(vals(b, true), ob.grad.data)
			wt.tensor_free_graph(ol)
			for t in ([]^wt.Tensor{ox, ow, ob, ot}) {wt.tensor_free(t)}
		}
		ok &&= c.wotan_tensor_free_graph(&loss, 1) == .Ok
		// a classifier: softmax probabilities and the cross-entropy of the logits
		targets := [3]i64{1, 0, 1}
		p, ce: ^c.Tensor
		ok &&= c.wotan_tensor_softmax(x, &p) == .Ok && c.wotan_tensor_cross_entropy_loss(x, &targets[0], 3, &ce) == .Ok
		{
			ox := wt.tensor_new(la.matrix_from_flat(xd[:], 3, 2))
			op := wt.tensor_softmax(ox)
			oc := wt.tensor_cross_entropy_loss(ox, []int{1, 0, 1})
			ok &&= bits_eq(vals(p), op.data.data) && bits_eq(vals(ce), oc.data.data)
			for t in ([]^wt.Tensor{op, oc, ox}) {wt.tensor_free(t)}
		}
		// x requires no gradient: p and ce record no graph and are freed one by one
		c.wotan_tensor_free(p)
		c.wotan_tensor_free(ce)
		// a Cholesky solve L⁻¹ B through a graph scope: op results go with the scope
		ad := [4]f64{4, 2, 2, 3}
		a, l, z: ^c.Tensor
		ok &&= c.wotan_tensor_new(&ad[0], 4, 2, 2, 1, &a) == .Ok
		scope := c.wotan_tensor_scope_new()
		ok &&= c.wotan_tensor_scope_begin(scope, 0) == .Ok
		ok &&= c.wotan_tensor_scope_begin(scope, 0) == .Invalid_Argument
		ok &&= c.wotan_tensor_scope_free(scope) == .Invalid_Argument
		ok &&= c.wotan_tensor_cholesky(a, &l) == .Ok && c.wotan_tensor_triangular_solve(l, tg, 0, &z) == .Invalid_Argument
		ok &&= c.wotan_tensor_triangular_solve(l, w, 0, &z) == .Ok && c.wotan_tensor_sum(z, &s) == .Ok
		ok &&= c.wotan_tensor_zero_grad(w) == .Ok && c.wotan_tensor_backward(s) == .Ok
		zv := slice.clone(vals(z), context.temp_allocator)
		ok &&= c.wotan_tensor_scope_end(scope) == .Ok && c.wotan_tensor_scope_end(scope) == .Invalid_Argument
		{
			oa := wt.tensor_new(la.matrix_from_flat(ad[:], 2, 2), true)
			ow := wt.tensor_new(la.matrix_from_flat(wd[:], 2, 2), true)
			oz := wt.tensor_triangular_solve(wt.tensor_cholesky(oa), ow)
			os_ := wt.tensor_sum(oz)
			wt.tensor_backward(os_)
			ok &&= bits_eq(zv, oz.data.data) && bits_eq(vals(a, true), oa.grad.data) && bits_eq(vals(w, true), ow.grad.data)
			wt.tensor_free_graph(os_)
			wt.tensor_free(oa)
			wt.tensor_free(ow)
		}
		ok &&= c.wotan_tensor_scope_free(scope) == .Ok
		// refusals
		bad: ^c.Tensor
		ok &&= c.wotan_tensor_add(x, w, &bad) == .Invalid_Argument && bad == nil
		ok &&= c.wotan_tensor_matmul(w, x, &bad) == .Invalid_Argument
		targets[2] = 2
		ok &&= c.wotan_tensor_cross_entropy_loss(x, &targets[0], 3, &bad) == .Invalid_Argument
		ok &&= c.wotan_tensor_cross_entropy_loss(x, &targets[0], 2, &bad) == .Invalid_Argument
		ok &&= c.wotan_tensor_reshape(x, 2, 2, 1, 1, &bad) == .Invalid_Argument
		ok &&= c.wotan_tensor_item(x, &lv) == .Invalid_Argument
		ok &&= c.wotan_tensor_slice_cols(x, 1, 2, &bad) == .Invalid_Argument
		ok &&= c.wotan_tensor_top_k_mask(x, 0, &bad) == .Invalid_Argument
		zero := [3]f64{}
		ok &&= c.wotan_tensor_masked_mean(x, &zero[0], 3, &bad) == .Invalid_Argument
		ok &&= c.wotan_tensor_linear(x, w, tg, &bad) == .Invalid_Argument
		cat := [2]^c.Tensor{x, w}
		ok &&= c.wotan_tensor_concat(&cat[0], 2, 1, &bad) == .Invalid_Argument
		shape: [4]i64
		ok &&= c.wotan_tensor_concat(&cat[0], 2, 0, &bad) == .Ok && c.wotan_tensor_shape(bad, &shape[0]) == .Ok && shape == {5, 2, 1, 1}
		c.wotan_tensor_free(bad)
		ok &&= c.wotan_tensor_new(&xd[0], 6, 2, 2, 0, &bad) == .Invalid_Argument && bad == nil
		for t in ([]^c.Tensor{x, w, b, tg, a}) {c.wotan_tensor_free(t)}
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "tensor: gradients of sum(x @ w) match the closed form; a dense layer with tanh and MSE, softmax/cross-entropy and a Cholesky solve in a graph scope give the direct calls' values and gradients bit for bit; wrong shapes, targets, scope misuse are refused; every node is freed")
	}
	// 19. tensor layers: each layer from C and from Odin on the same inputs,
	// then sum + backward: the outputs and the gradients of every input agree
	// bit for bit (convolutions, pooling, normalisations, embeddings, recurrent
	// cells, the SSM, attention, sequence ops, CTC, prospect theory); wrong
	// shapes, indices, labels and sizes are refused, and every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		Input :: struct {
			shape: [4]int,
			grad:  bool,
			ints:  []f64, // fixed values (indices, log-probabilities), else generated
		}
		C_Op :: proc(x: []^c.Tensor, out: ^^c.Tensor) -> c.Status
		O_Op :: proc(x: []^wt.Tensor) -> ^wt.Tensor
		agree :: proc(name: string, ins: []Input, cf: C_Op, of: O_Op) -> bool {
			cx := make([]^c.Tensor, len(ins), context.temp_allocator)
			ox := make([]^wt.Tensor, len(ins), context.temp_allocator)
			for in_, i in ins {
				s := in_.shape
				n := s[0] * s[1] * s[2] * s[3]
				d := make([]f64, n, context.temp_allocator)
				for &v, j in d {v = 0.5 * math.sin(f64(j) * 0.37 + f64(i) * 1.3) + 0.1}
				if in_.ints != nil {copy(d, in_.ints)}
				c.wotan_tensor_new_4d(raw_data(d), i64(n), i64(s[0]), i64(s[1]), i64(s[2]), i64(s[3]), 1 if in_.grad else 0, &cx[i])
				ox[i] = wt.tensor_new_4d(s[0], s[1], s[2], s[3], in_.grad)
				copy(ox[i].data.data, d)
			}
			good := true
			cy, cs: ^c.Tensor
			if cf(cx, &cy) != .Ok {
				fmt.println("  refused:", name, string(c.wotan_last_error()))
				good = false
			} else {
				oy := of(ox)
				good &&= c.wotan_tensor_sum(cy, &cs) == .Ok && c.wotan_tensor_backward(cs) == .Ok
				os_ := wt.tensor_sum(oy)
				wt.tensor_backward(os_)
				vals := make([]f64, c.wotan_tensor_numel(cy), context.temp_allocator)
				c.wotan_tensor_values(cy, raw_data(vals), i64(len(vals)))
				good &&= _bits_equal(vals, wt.tensor_values(oy))
				for in_, i in ins {
					if !in_.grad {continue}
					g := make([]f64, c.wotan_tensor_numel(cx[i]), context.temp_allocator)
					good &&= c.wotan_tensor_grad(cx[i], raw_data(g), i64(len(g))) == i64(len(g))
					good &&= _bits_equal(g, ox[i].grad.data)
				}
				if !good {fmt.println("  differs:", name)}
				c.wotan_tensor_free_graph(&cs, 1)
				wt.tensor_free_graph(os_)
			}
			for t in cx {c.wotan_tensor_free(t)}
			for t in ox {wt.tensor_free(t)}
			return good
		}
		// convolutions and pooling
		ok &&= agree("conv2d", {{{2, 3, 6, 5}, true, nil}, {{4, 3, 3, 2}, true, nil}, {{1, 4, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_conv2d(x[0], x[1], x[2], 2, 1, 1, 0, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_conv2d(x[0], x[1], x[2], 2, 1, stride_w = 1, pad_w = 0)})
		ok &&= agree("conv1d", {{{2, 9, 4, 1}, true, nil}, {{6, 2, 3, 1}, true, nil}, {{1, 6, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_conv1d(x[0], x[1], x[2], 2, 4, 0, 1, 2, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_conv1d(x[0], x[1], x[2], 2, 4, 0, 1, 2)})
		ok &&= agree("max_pool2d", {{{2, 2, 5, 6}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_max_pool2d(x[0], 2, 3, 2, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_max_pool2d(x[0], 2, 3, 2)})
		ok &&= agree("avg_pool2d", {{{2, 2, 5, 6}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_avg_pool2d(x[0], 3, 2, 1, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_avg_pool2d(x[0], 3, 2, 1)})
		// normalisations and embeddings
		ok &&= agree("batch_norm_2d", {{{3, 2, 2, 3}, true, nil}, {{1, 2, 1, 1}, true, nil}, {{1, 2, 1, 1}, true, nil}, {{1, 2, 1, 1}, false, nil}, {{1, 2, 1, 1}, false, {1, 1}}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_batch_norm_2d(x[0], x[1], x[2], x[3], x[4], 1, 0.1, 1e-5, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_batch_norm_2d(x[0], x[1], x[2], x[3], x[4], true, 0.1, 1e-5)})
		ok &&= agree("layer_norm", {{{2, 3, 4, 1}, true, nil}, {{1, 4, 1, 1}, true, nil}, {{1, 4, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_layer_norm(x[0], x[1], x[2], 1e-5, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_layer_norm(x[0], x[1], x[2], 1e-5)})
		ok &&= agree("rms_norm", {{{2, 3, 4, 1}, true, nil}, {{1, 4, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_rms_norm(x[0], x[1], 1e-6, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_rms_norm(x[0], x[1], 1e-6)})
		ok &&= agree("embedding", {{{2, 3, 1, 1}, false, {0, 4, 2, 2, 1, 3}}, {{5, 3, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_embedding(x[0], x[1], o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_embedding(x[0], x[1])})
		// recurrent cells (batch 2, 4 steps, 3 inputs, H = 2) and the SSM
		ok &&= agree("rnn", {{{2, 4, 3, 1}, true, nil}, {{2, 2, 1, 1}, true, nil}, {{3, 2, 1, 1}, true, nil}, {{2, 2, 1, 1}, true, nil}, {{1, 2, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_rnn(x[0], x[1], x[2], x[3], x[4], o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_rnn(x[0], x[1], x[2], x[3], x[4])})
		ok &&= agree("gru", {{{2, 4, 3, 1}, true, nil}, {{2, 2, 1, 1}, true, nil}, {{3, 6, 1, 1}, true, nil}, {{2, 6, 1, 1}, true, nil}, {{1, 6, 1, 1}, true, nil}, {{1, 2, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_gru(x[0], x[1], x[2], x[3], x[4], x[5], o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_gru(x[0], x[1], x[2], x[3], x[4], x[5])})
		ok &&= agree("lstm", {{{2, 4, 3, 1}, true, nil}, {{2, 2, 1, 1}, true, nil}, {{2, 2, 1, 1}, true, nil}, {{3, 8, 1, 1}, true, nil}, {{2, 8, 1, 1}, true, nil}, {{1, 8, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_lstm(x[0], x[1], x[2], x[3], x[4], x[5], o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_lstm(x[0], x[1], x[2], x[3], x[4], x[5])})
		ok &&= agree("ssm", {{{2, 3, 2, 1}, true, nil}, {{2, 2, 3, 1}, true, nil}, {{2, 3, 1, 1}, true, nil}, {{2, 3, 3, 1}, true, nil}, {{2, 3, 3, 1}, true, nil}, {{2, 3, 2, 1}, true, nil}, {{1, 2, 1, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_ssm(x[0], x[1], x[2], x[3], x[4], x[5], x[6], o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_ssm(x[0], x[1], x[2], x[3], x[4], x[5], x[6])})
		// attention: batch 2, 3 queries, 4 keys, 2 heads of 2
		qkv := []Input{{{2, 3, 4, 1}, true, nil}, {{2, 4, 4, 1}, true, nil}, {{2, 4, 4, 1}, true, nil}}
		ok &&= agree("scaled_dot_product_attention", qkv,
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_scaled_dot_product_attention(x[0], x[1], x[2], o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_scaled_dot_product_attention(x[0], x[1], x[2])})
		ok &&= agree("flash_attention", qkv,
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_flash_attention(x[0], x[1], x[2], 1, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_flash_attention(x[0], x[1], x[2], true)})
		ok &&= agree("masked attention", qkv,
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {
				m := [12]f64{0, -1e9, 0, 0, 0, 0, -1e9, 0, 0, 0, 0, -1e9}
				return c.wotan_tensor_masked_scaled_dot_product_attention(x[0], x[1], x[2], &m[0], 12, o)
			},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {
				m := [12]f64{0, -1e9, 0, 0, 0, 0, -1e9, 0, 0, 0, 0, -1e9}
				return wt.tensor_masked_scaled_dot_product_attention(x[0], x[1], x[2], m[:])
			})
		ok &&= agree("multi_head_attention", qkv,
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {
				kp := [8]f64{1, 1, 1, 0, 1, 1, 0, 0}
				return c.wotan_tensor_multi_head_attention(x[0], x[1], x[2], 2, 3, 4, 2, 2, nil, 0, 0, 1, &kp[0], 8, o)
			},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {
				kp := [8]f64{1, 1, 1, 0, 1, 1, 0, 0}
				return wt.tensor_multi_head_attention(x[0], x[1], x[2], 2, 3, 4, 2, 2, causal = true, key_padding = kp[:])
			})
		ok &&= agree("permute_mha", {{{2, 3, 4, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_permute_mha(x[0], 2, 3, 2, 2, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_permute_mha(x[0], 2, 3, 2, 2)})
		// sequences, CTC, prospect theory
		ok &&= agree("pad_time", {{{2, 4, 3, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_pad_time(x[0], 2, 3, .Reflect, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_pad_time(x[0], 2, 3, .Reflect)})
		ok &&= agree("index_select_time", {{{2, 4, 3, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {i := [5]i64{3, -1, 0, 0, 2}; return c.wotan_tensor_index_select_time(x[0], &i[0], 5, 0, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_index_select_time(x[0], {3, -1, 0, 0, 2})})
		ok &&= agree("length_regulate", {{{2, 3, 2, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {
				d := [6]i64{2, 0, 3, 1, 1, 1}
				lens: ^c.Array_I64
				s := c.wotan_tensor_length_regulate(x[0], &d[0], 6, -1, o, &lens)
				n: i64
				p := c.wotan_array_i64_data(lens, &n)
				if s == .Ok && (n != 2 || p[0] != 5 || p[1] != 3) {s = .Failed}
				c.wotan_array_i64_free(lens)
				return s
			},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {
				y, lens := wt.tensor_length_regulate(x[0], {2, 0, 3, 1, 1, 1})
				delete(lens)
				return y
			})
		ok &&= agree("overlap_add", {{{2, 5, 4, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {w := [4]f64{0.25, 0.75, 0.75, 0.25}; return c.wotan_tensor_overlap_add(x[0], 2, &w[0], 4, 1, -1, -1, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_overlap_add(x[0], 2, {0.25, 0.75, 0.75, 0.25}, center = true)})
		ok &&= agree("ctc_loss", {{{2, 5, 4, 1}, true, nil}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {
				lp: ^c.Tensor
				if s := c.wotan_tensor_log_softmax(x[0], &lp); s != .Ok {return s}
				tg := [5]i64{1, 2, 2, 3, 1}
				il := [2]i64{5, 4}
				tl := [2]i64{3, 2}
				return c.wotan_tensor_ctc_loss(lp, &tg[0], 5, &il[0], 2, &tl[0], 2, 0, .Mean, 0, o)
			},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_ctc_loss(wt.tensor_log_softmax(x[0]), {1, 2, 2, 3, 1}, {5, 4}, {3, 2})})
		ok &&= agree("prospect_utility", {{{1, 8, 1, 1}, true, {0.1, -0.05, 0.2, -0.3, 0.02, 0.07, -0.01, 0.15}}},
			proc(x: []^c.Tensor, o: ^^c.Tensor) -> c.Status {return c.wotan_tensor_prospect_utility(x[0], 0.88, 0.88, 2.25, o)},
			proc(x: []^wt.Tensor) -> ^wt.Tensor {return wt.tensor_prospect_utility(x[0])})
		// refusals
		{
			d := [64]f64{}
			x, w, bad: ^c.Tensor
			c.wotan_tensor_new_4d(&d[0], 24, 2, 3, 2, 2, 1, &x)
			c.wotan_tensor_new_4d(&d[0], 16, 2, 2, 2, 2, 1, &w)
			ok &&= c.wotan_tensor_conv2d(x, w, nil, 1, 1, 0, 0, &bad) == .Invalid_Argument && bad == nil
			ok &&= c.wotan_tensor_max_pool2d(x, 3, 1, 1, &bad) == .Invalid_Argument
			ok &&= c.wotan_tensor_lstm(x, w, w, w, w, w, &bad) == .Invalid_Argument
			ok &&= c.wotan_tensor_pad_time(x, 3, 0, .Reflect, &bad) == .Invalid_Argument
			ok &&= c.wotan_tensor_pad_time(x, 1 << 30, 0, .Zero, &bad) == .Invalid_Argument
			ok &&= c.wotan_tensor_pad_time(x, 1, 0, c.Tensor_Time_Pad(7), &bad) == .Invalid_Argument
			ok &&= c.wotan_tensor_multi_head_attention(x, x, x, 2, 3, 3, 2, 2, nil, 0, 0, 1, nil, 0, &bad) == .Invalid_Argument
			ok &&= c.wotan_tensor_as_matrix(x, 5, 5, &bad) == .Invalid_Argument
			idx := [2]f64{0, 9}
			e, vocab: ^c.Tensor
			c.wotan_tensor_new(&idx[0], 2, 1, 2, 0, &e)
			c.wotan_tensor_new(&d[0], 6, 3, 2, 1, &vocab)
			ok &&= c.wotan_tensor_embedding(e, vocab, &bad) == .Invalid_Argument
			win := [2]f64{1, 0}
			ok &&= c.wotan_tensor_overlap_add(x, 2, &win[0], 2, 0, -1, -1, &bad) == .Invalid_Argument
			tg := [2]i64{0, 1}
			il := [2]i64{3, 3}
			tl := [2]i64{1, 1}
			ok &&= c.wotan_tensor_ctc_loss(x, &tg[0], 2, &il[0], 2, &tl[0], 2, 0, .Mean, 0, &bad) == .Invalid_Argument
			for t in ([]^c.Tensor{x, w, e, vocab}) {c.wotan_tensor_free(t)}
		}
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "tensor layers: conv2d, conv1d, pooling, batch/layer/RMS norm, embedding, RNN, GRU, LSTM, SSM, attention (plain, flash, masked, multi-head with key padding), permutes, padding, index selection, length regulation, overlap-add, CTC and prospect utility give the direct calls' outputs and gradients bit for bit; bad shapes, indices, labels and sizes are refused; every node is freed")
	}
	// 20. nn: Sequential models built from C (a CNN with batch norm, a text
	// model with embeddings and Transformer encoders, a recurrent stack with
	// LSTM, GRU, RNN, Mamba, mixture of experts and attention, and a temporal
	// model with conv1d, a TCN block and graph attention) give the outputs and
	// gradients of the library's own forward bit for bit; Adam fits a
	// regression, an SGD step is p - lr g, parameter files round-trip, frozen
	// layers drop out of the parameters, the losses match; bad inputs and
	// settings are refused (the message names the layer); every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		tt :: proc(x: ^c.Tensor) -> ^wt.Tensor {return (^wt.Tensor)(rawptr(x))}
		grads :: proc(ps: ^c.Tensor_List) -> []f64 {
			out := make([dynamic]f64, context.temp_allocator)
			for i in 0 ..< c.wotan_tensor_list_count(ps) {
				p := tt(c.wotan_tensor_list_get(ps, i))
				append(&out, ..wt.tensor_grad_values(p))
			}
			return out[:]
		}
		zero :: proc(ps: ^c.Tensor_List) {for i in 0 ..< c.wotan_tensor_list_count(ps) {c.wotan_tensor_zero_grad(c.wotan_tensor_list_get(ps, i))}}
		as_library :: proc(name: string, m: ^c.Nn_Sequential, x: ^c.Tensor) -> bool {
			ps: ^c.Tensor_List
			c.wotan_nn_sequential_parameters(m, 0, &ps)
			defer c.wotan_tensor_list_free(ps)
			zero(ps)
			y, s: ^c.Tensor
			if c.wotan_nn_sequential_forward(m, x, &y) != .Ok {
				fmt.println("  refused:", name, string(c.wotan_last_error()))
				return false
			}
			c.wotan_tensor_sum(y, &s)
			c.wotan_tensor_backward(s)
			cv := slice.clone(wt.tensor_values(tt(y)), context.temp_allocator)
			cg := grads(ps)
			c.wotan_tensor_free_graph(&s, 1)
			zero(ps)
			oy := nn.sequential_forward(m.seq, tt(x))
			os_ := wt.tensor_sum(oy)
			wt.tensor_backward(os_)
			good := len(cg) > 0 && _bits_equal(cv, wt.tensor_values(oy)) && _bits_equal(cg, grads(ps))
			wt.tensor_free_graph(os_)
			if !good {fmt.println("  differs:", name)}
			return good
		}
		data :: proc(n: int, k: f64 = 0) -> []f64 {
			d := make([]f64, n, context.temp_allocator)
			for &v, i in d {v = 0.5 * math.sin(f64(i) * 0.41 + k) + 0.05 * f64(i % 3)}
			return d
		}
		// a CNN: [2, 1, 6, 6] → conv2d 3x3 (pad 1) → batch norm → ReLU → max pool → flatten → linear
		cnn := c.wotan_nn_sequential_new()
		ok &&= c.wotan_nn_sequential_add_conv2d(cnn, 1, 3, 3, 3, 1, 1, 1, 1, 1) == .Ok
		ok &&= c.wotan_nn_sequential_add_batch_norm_2d(cnn, 3, 1e-5, 0.1) == .Ok
		ok &&= c.wotan_nn_sequential_add_activation(cnn, .ReLU) == .Ok
		ok &&= c.wotan_nn_sequential_add_max_pool2d(cnn, 2, 2) == .Ok
		ok &&= c.wotan_nn_sequential_add_flatten(cnn) == .Ok
		ok &&= c.wotan_nn_sequential_add_linear(cnn, 27, 4) == .Ok
		img: ^c.Tensor
		c.wotan_tensor_new_4d(raw_data(data(72)), 72, 2, 1, 6, 6, 0, &img)
		ok &&= as_library("cnn", cnn, img)
		// a text model: token ids [2, 5] → embedding → 2 encoder blocks → RMS norm → FFN → linear
		txt := c.wotan_nn_sequential_new()
		ok &&= c.wotan_nn_sequential_add_embedding(txt, 10, 8) == .Ok
		ok &&= c.wotan_nn_sequential_add_transformer_encoder(txt, 2, 8, 2, 16) == .Ok
		ok &&= c.wotan_nn_sequential_add_layer_norm(txt, 8, 1e-5, 1) == .Ok
		ok &&= c.wotan_nn_sequential_add_ffn(txt, 8, 16, 1) == .Ok
		ok &&= c.wotan_nn_sequential_add_linear(txt, 8, 3) == .Ok
		ids := [10]f64{1, 4, 9, 0, 2, 3, 3, 7, 5, 8}
		tok: ^c.Tensor
		c.wotan_tensor_new(&ids[0], 10, 2, 5, 0, &tok)
		ok &&= as_library("text", txt, tok)
		// a recurrent stack over [2, 5, 3]
		rec := c.wotan_nn_sequential_new()
		ok &&= c.wotan_nn_sequential_add_recurrent(rec, 2, 3, 4) == .Ok
		ok &&= c.wotan_nn_sequential_add_recurrent(rec, 1, 4, 4) == .Ok
		ok &&= c.wotan_nn_sequential_add_recurrent(rec, 0, 4, 4) == .Ok
		ok &&= c.wotan_nn_sequential_add_mamba(rec, 4, 3) == .Ok
		ok &&= c.wotan_nn_sequential_add_moe(rec, 4, 8, 3, 2) == .Ok
		ok &&= c.wotan_nn_sequential_add_multi_head_attention(rec, 4, 2, 0, 1) == .Ok
		ok &&= c.wotan_nn_sequential_add_linear(rec, 4, 1) == .Ok
		seq: ^c.Tensor
		c.wotan_tensor_new_4d(raw_data(data(30, 1)), 30, 2, 5, 3, 1, 0, &seq)
		ok &&= as_library("recurrent", rec, seq)
		// a temporal model over 4 nodes / steps: conv1d → TCN block → graph attention → linear
		adj_d := [16]f64{1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1}
		adj: ^c.Tensor
		c.wotan_tensor_new(&adj_d[0], 16, 4, 4, 0, &adj)
		tmp := c.wotan_nn_sequential_new()
		ok &&= c.wotan_nn_sequential_add_conv1d(tmp, 3, 4, 2, 1, 0, 1, 1, 1, 1) == .Ok
		ok &&= c.wotan_nn_sequential_add_tcn_block(tmp, 4, 4, 2, 2, 0) == .Ok
		ok &&= c.wotan_nn_sequential_add_gat(tmp, 4, 4, 2, adj) == .Ok
		ok &&= c.wotan_nn_sequential_add_linear(tmp, 4, 2) == .Ok
		c.wotan_tensor_free(adj) // the model keeps its own copy
		tsx: ^c.Tensor
		c.wotan_tensor_new_4d(raw_data(data(24, 2)), 24, 2, 4, 3, 1, 0, &tsx)
		ok &&= as_library("temporal", tmp, tsx)
		// a refusal names the layer: the CNN on 2 channels
		bad: ^c.Tensor
		img2: ^c.Tensor
		c.wotan_tensor_new_4d(raw_data(data(144)), 144, 2, 2, 6, 6, 0, &img2)
		ok &&= c.wotan_nn_sequential_forward(cnn, img2, &bad) == .Invalid_Argument && bad == nil && strings.contains(last_error(), "layer 0")
		ok &&= c.wotan_nn_sequential_forward(rec, img, &bad) == .Invalid_Argument
		// frozen layers: the CNN without its conv2d and batch norm
		all_ps, train_ps: ^c.Tensor_List
		ok &&= c.wotan_nn_sequential_set_frozen(cnn, 0, 2, 1) == .Ok
		c.wotan_nn_sequential_parameters(cnn, 1, &all_ps)
		c.wotan_nn_sequential_parameters(cnn, 0, &train_ps)
		ok &&= c.wotan_tensor_list_count(all_ps) == 6 && c.wotan_tensor_list_count(train_ps) == 2
		ok &&= c.wotan_nn_sequential_set_frozen(cnn, 0, 2, 0) == .Ok && c.wotan_nn_sequential_set_frozen(cnn, 2, 9, 1) == .Invalid_Argument
		// a parameter file round-trips; a model of other shapes is refused
		saved := make([dynamic]f64, context.temp_allocator)
		for i in 0 ..< c.wotan_tensor_list_count(all_ps) {append(&saved, ..wt.tensor_values(tt(c.wotan_tensor_list_get(all_ps, i))))}
		fok: i32
		ok &&= c.wotan_nn_save_parameters("demo_files/capi_nn_params.bin", raw_data(all_ps.items), 6, nil, &fok) == .Ok && fok == 1
		w0 := c.wotan_tensor_list_get(all_ps, 0)
		ok &&= c.wotan_tensor_set_values(w0, raw_data(data(27, 5)), 27) == .Ok
		ok &&= c.wotan_nn_load_parameters("demo_files/capi_nn_params.bin", raw_data(all_ps.items), 6, nil, &fok) == .Ok && fok == 1
		loaded := make([dynamic]f64, context.temp_allocator)
		for i in 0 ..< c.wotan_tensor_list_count(all_ps) {append(&loaded, ..wt.tensor_values(tt(c.wotan_tensor_list_get(all_ps, i))))}
		ok &&= _bits_equal(saved[:], loaded[:])
		ok &&= c.wotan_nn_load_parameters("demo_files/capi_nn_params.bin", raw_data(all_ps.items), 5, nil, &fok) == .Ok && fok == 0
		c.wotan_tensor_list_free(all_ps)
		c.wotan_tensor_list_free(train_ps)
		// Adam fits y = x1 - 2 x2 + 0.5 x3 with linear → tanh → linear
		{
			reg := c.wotan_nn_sequential_new()
			c.wotan_nn_sequential_add_linear(reg, 3, 8)
			c.wotan_nn_sequential_add_activation(reg, .Tanh)
			c.wotan_nn_sequential_add_linear(reg, 8, 1)
			opt: ^c.Nn_Adam
			ok &&= c.wotan_nn_adam_new(0.02, 0.9, 0.999, 1e-8, 0, &opt) == .Ok
			ok &&= c.wotan_nn_sequential_add_to_adam(reg, opt) == .Ok
			xd := data(48, 3)
			yd := make([]f64, 16, context.temp_allocator)
			for i in 0 ..< 16 {yd[i] = xd[3 * i] - 2 * xd[3 * i + 1] + 0.5 * xd[3 * i + 2]}
			x, y: ^c.Tensor
			c.wotan_tensor_new(raw_data(xd), 48, 16, 3, 0, &x)
			c.wotan_tensor_new(raw_data(yd), 16, 16, 1, 0, &y)
			scope := c.wotan_tensor_scope_new()
			first, last: f64
			for step in 0 ..< 300 {
				c.wotan_tensor_scope_begin(scope, 0)
				p, l: ^c.Tensor
				c.wotan_nn_adam_zero_grad(opt)
				c.wotan_nn_sequential_forward(reg, x, &p)
				c.wotan_tensor_mse_loss(p, y, &l)
				c.wotan_tensor_backward(l)
				c.wotan_tensor_item(l, &last)
				if step == 0 {first = last}
				c.wotan_tensor_scope_end(scope)
				c.wotan_nn_adam_step(opt)
			}
			ok &&= last < first / 20
			norm: f64
			ok &&= c.wotan_nn_adam_clip_grad_norm(opt, 1, &norm) == .Ok && norm > 0
			ok &&= c.wotan_nn_adam_set_learning_rate(opt, 0) == .Invalid_Argument
			c.wotan_tensor_scope_free(scope)
			c.wotan_nn_adam_free(opt)
			c.wotan_tensor_free(x)
			c.wotan_tensor_free(y)
			c.wotan_nn_sequential_free(reg)
		}
		// an SGD step: p - lr · g with g = 2 p for sum(p²)
		{
			pd := [2]f64{1, -3}
			p, sq, s: ^c.Tensor
			c.wotan_tensor_new(&pd[0], 2, 1, 2, 1, &p)
			opt: ^c.Nn_SGD
			ok &&= c.wotan_nn_sgd_new(0.1, 0, 0, 0, &opt) == .Ok && c.wotan_nn_sgd_add_param(opt, p) == .Ok
			c.wotan_tensor_mul(p, p, &sq)
			c.wotan_tensor_sum(sq, &s)
			c.wotan_tensor_backward(s)
			c.wotan_tensor_free_graph(&s, 1)
			ok &&= c.wotan_nn_sgd_step(opt) == .Ok
			v: [2]f64
			c.wotan_tensor_values(p, &v[0], 2)
			ok &&= v[0] == 1 - 0.1 * 2 && v[1] == -3 - 0.1 * -6
			ok &&= c.wotan_nn_sgd_new(0.1, 1, 0, 0, &opt) == .Invalid_Argument && opt == nil
			c.wotan_tensor_free(p)
		}
		// the losses against the direct calls
		{
			mu, va, tg, l1, q: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(6)), 6, 3, 2, 1, &mu)
			vd := data(6, 1)
			for &v in vd {v = v * v + 0.1}
			c.wotan_tensor_new(raw_data(vd), 6, 3, 2, 0, &va)
			c.wotan_tensor_new(raw_data(data(6, 2)), 6, 3, 2, 0, &tg)
			ok &&= c.wotan_nn_gaussian_nll_loss(mu, va, tg, 1e-6, &l1) == .Ok
			o1 := nn.gaussian_nll_loss(tt(mu), tt(va), tt(tg))
			ok &&= _bits_equal(wt.tensor_values(tt(l1)), wt.tensor_values(o1))
			levels := [2]f64{0.1, 0.9}
			ok &&= c.wotan_nn_quantile_loss(mu, raw_data(data(3, 4)), 3, &levels[0], 2, &q) == .Ok
			oq := nn.quantile_loss(tt(mu), data(3, 4), levels[:])
			ok &&= _bits_equal(wt.tensor_values(tt(q)), wt.tensor_values(oq))
			levels[1] = 1
			ok &&= c.wotan_nn_quantile_loss(mu, raw_data(data(3, 4)), 3, &levels[0], 2, &bad) == .Invalid_Argument
			ok &&= c.wotan_nn_gaussian_nll_loss(mu, va, img, 1e-6, &bad) == .Invalid_Argument
			pair := [4]^c.Tensor{l1, q, nil, nil}
			c.wotan_tensor_free_graph(&pair[0], 2)
			wt.tensor_free_graph(o1, oq)
			for t in ([]^c.Tensor{mu, va, tg}) {c.wotan_tensor_free(t)}
		}
		// settings that are refused
		ok &&= c.wotan_nn_sequential_add_multi_head_attention(rec, 6, 4, 0, 0) == .Invalid_Argument
		ok &&= c.wotan_nn_sequential_add_dropout(rec, 1) == .Invalid_Argument
		ok &&= c.wotan_nn_sequential_add_activation(rec, c.Nn_Activation(42)) == .Invalid_Argument
		ok &&= c.wotan_nn_sequential_add_moe(rec, 4, 8, 3, 4) == .Invalid_Argument
		ok &&= c.wotan_nn_sequential_add_linear(rec, 1 << 20, 1 << 20) == .Invalid_Argument
		ok &&= c.wotan_nn_sequential_len(rec) == 7
		for t in ([]^c.Tensor{img, img2, tok, seq, tsx}) {c.wotan_tensor_free(t)}
		for m in ([]^c.Nn_Sequential{cnn, txt, rec, tmp}) {c.wotan_nn_sequential_free(m)}
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "nn: a CNN, a text model with Transformer encoders, a recurrent stack (LSTM, GRU, RNN, Mamba, MoE, attention) and a temporal model (conv1d, TCN, GAT) built from C give the library forward's outputs and gradients bit for bit; Adam fits a regression, an SGD step is p - lr g, parameter files round-trip, freezing and the losses work; bad inputs and settings are refused; every node is freed")
	}
	// 21. GPT: a model made in C gives the library forward's logits and
	// gradients bit for bit (ids stored as one row or one row per sequence);
	// cached generation equals the library's cached forward and the full
	// forward; the MoE load-balancing loss joins the graph; sampling is greedy
	// at temperature 0, honours the penalty and repeats under a seed; a saved
	// model loads with the same logits; freezing, a new output head and Adam
	// training work; bad ids, masks, caches and settings are refused; every
	// node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		tt :: proc(x: ^c.Tensor) -> ^wt.Tensor {return (^wt.Tensor)(rawptr(x))}
		count :: proc(g: ^c.Nn_GPT, all: i32) -> i64 {
			ps: ^c.Tensor_List
			c.wotan_nn_gpt_parameters(g, all, &ps)
			defer c.wotan_tensor_list_free(ps)
			return c.wotan_tensor_list_count(ps)
		}
		V, L :: 11, 6
		ids_d := [2 * L]f64{1, 4, 2, 9, 0, 7, 3, 3, 10, 5, 8, 6}
		g: ^c.Nn_GPT
		ok &&= c.wotan_nn_gpt_new(V, 8, 2, 16, 2, 8, 0, 0, 0, 0, 0.1, 0, 0, 0, &g) == .Ok
		ids_row, ids_mat: ^c.Tensor
		c.wotan_tensor_new_4d(&ids_d[0], 2 * L, 2, L, 1, 1, 0, &ids_row)
		c.wotan_tensor_new(&ids_d[0], 2 * L, 2, L, 0, &ids_mat)
		mask := nn.create_causal_mask(L, context.temp_allocator)
		// C forward (both layouts) against the library's, outputs and parameter gradients
		{
			ps: ^c.Tensor_List
			c.wotan_nn_gpt_parameters(g, 0, &ps)
			grads :: proc(ps: ^c.Tensor_List) -> []f64 {
				out := make([dynamic]f64, context.temp_allocator)
				for i in 0 ..< c.wotan_tensor_list_count(ps) {
					p := c.wotan_tensor_list_get(ps, i)
					append(&out, ..wt.tensor_grad_values((^wt.Tensor)(rawptr(p))))
					c.wotan_tensor_zero_grad(p)
				}
				return out[:]
			}
			run :: proc(g: ^c.Nn_GPT, ids: ^c.Tensor, mask: []f64) -> (v: []f64, ok: bool) {
				y, s: ^c.Tensor
				if c.wotan_nn_gpt_forward(g, ids, raw_data(mask), i64(len(mask)), 0, &y) != .Ok {return nil, false}
				c.wotan_tensor_sum(y, &s)
				c.wotan_tensor_backward(s)
				v = slice.clone((^wt.Tensor)(rawptr(y)).data.data, context.temp_allocator)
				c.wotan_tensor_free_graph(&s, 1)
				return v, true
			}
			grads(ps)
			cv, cok := run(g, ids_row, mask)
			cg := grads(ps)
			mv, mok := run(g, ids_mat, nil)
			mg := grads(ps)
			oy := nn.gpt_model_forward(g.model, tt(ids_row), mask, false)
			os_ := wt.tensor_sum(oy)
			wt.tensor_backward(os_)
			ok &&= cok && mok && len(cv) == 2 * L * V && _bits_equal(cv, oy.data.data) && _bits_equal(cg, grads(ps))
			ok &&= _bits_equal(mv, cv) && _bits_equal(mg, cg)
			wt.tensor_free_graph(os_)
			c.wotan_tensor_list_free(ps)
		}
		// cached generation: 3 positions, then one at a time, against the
		// library's cache (bits) and the full forward
		{
			cache: ^c.Nn_GPT_Cache
			ok &&= c.wotan_nn_gpt_cache_new(g, 2, &cache) == .Ok
			lib := nn.gpt_kv_cache_new(g.model, 2)
			scope: wt.Graph_Scope
			full := nn.gpt_model_forward(g.model, tt(ids_row), mask, false)
			worst := 0.0
			for start := 0; start < L; {
				n := 3 if start == 0 else 1
				piece := make([]f64, 2 * n, context.temp_allocator)
				for b in 0 ..< 2 {copy(piece[b * n:][:n], ids_d[b * L + start:][:n])}
				x, y: ^c.Tensor
				c.wotan_tensor_new_4d(raw_data(piece), i64(2 * n), 2, i64(n), 1, 1, 0, &x)
				if c.wotan_nn_gpt_forward_cached(g, cache, x, &y) != .Ok {
					ok = false
					c.wotan_tensor_free(x)
					break
				}
				wt.graph_begin(&scope, no_grad = true)
				oy := nn.gpt_model_forward_cached(g.model, &lib, tt(x))
				ok &&= _bits_equal(tt(y).data.data, oy.data.data) && tt(y).shape == [4]int{2, n, V, 1}
				wt.graph_end(&scope)
				for b in 0 ..< 2 {
					for i in 0 ..< n * V {worst = max(worst, abs(tt(y).data.data[b * n * V + i] - full.data.data[(b * L + start) * V + i]))}
				}
				c.wotan_tensor_free(x)
				c.wotan_tensor_free(y)
				start += n
			}
			ok &&= worst < 1e-10 && c.wotan_nn_gpt_cache_length(cache) == L
			wt.graph_scope_destroy(&scope)
			nn.gpt_kv_cache_free(&lib)
			wt.tensor_free_graph(full)
			// refused: past max_seq_len (8), another batch, another model's cache
			bad, y: ^c.Tensor
			c.wotan_tensor_new_4d(&ids_d[0], 6, 2, 3, 1, 1, 0, &bad)
			ok &&= c.wotan_nn_gpt_forward_cached(g, cache, bad, &y) == .Invalid_Argument && y == nil
			c.wotan_nn_gpt_cache_reset(cache)
			ok &&= c.wotan_nn_gpt_forward_cached(g, cache, bad, &y) == .Ok
			c.wotan_tensor_free(y)
			one: ^c.Tensor
			c.wotan_tensor_new_4d(&ids_d[0], 3, 1, 3, 1, 1, 0, &one)
			ok &&= c.wotan_nn_gpt_forward_cached(g, cache, one, &y) == .Invalid_Argument
			g2: ^c.Nn_GPT
			c.wotan_nn_gpt_new(V, 8, 2, 16, 1, 8, 0, 0, 0, 0, 0, 0, 0, 0, &g2)
			ok &&= c.wotan_nn_gpt_forward_cached(g2, cache, bad, &y) == .Invalid_Argument
			c.wotan_nn_gpt_free(g2)
			c.wotan_tensor_free(bad)
			c.wotan_tensor_free(one)
			c.wotan_nn_gpt_cache_free(cache)
		}
		// MoE: the load-balancing loss joins the graph; none for a dense model
		{
			moe: ^c.Nn_GPT
			ok &&= c.wotan_nn_gpt_new(V, 8, 2, 16, 2, 8, 1, 1, 4, 2, 0, 1, 1, 1, &moe) == .Ok
			y, aux, s, w, l: ^c.Tensor
			ok &&= c.wotan_nn_gpt_forward_aux(moe, ids_row, nil, 0, 1, &y, &aux) == .Ok && aux != nil
			v: f64
			c.wotan_tensor_item(aux, &v)
			ok &&= v > 0 && v == c.wotan_nn_gpt_aux_loss_value(moe)
			c.wotan_tensor_mean(y, &s)
			c.wotan_tensor_scale(aux, 0.01, &w)
			c.wotan_tensor_add(s, w, &l)
			c.wotan_tensor_backward(l)
			c.wotan_tensor_free_graph(&l, 1)
			ok &&= c.wotan_nn_gpt_forward_aux(g, ids_row, nil, 0, 0, &y, &aux) == .Ok && aux == nil
			c.wotan_tensor_free_graph(&y, 1)
			c.wotan_nn_gpt_free(moe)
		}
		// sampling
		{
			lg := [4]f64{0.5, 2, 1.9, -1}
			recent := [1]i64{1}
			tok: i64
			ok &&= c.wotan_nn_gpt_sample_temperature(&lg[0], 4, 0, nil, 0, 1, &tok) == .Ok && tok == 1
			ok &&= c.wotan_nn_gpt_sample_temperature(&lg[0], 4, 0, &recent[0], 1, 2, &tok) == .Ok && tok == 2
			ok &&= c.wotan_nn_gpt_sample_top_k(&lg[0], 4, 1, 1, nil, 0, 1, &tok) == .Ok && tok == 1
			ok &&= c.wotan_nn_gpt_sample_top_p(&lg[0], 4, 1e-9, 1, nil, 0, 1, &tok) == .Ok && tok == 1
			draws :: proc(lg: []f64) -> (out: [20]i64) {
				c.wotan_set_seed(7)
				for &t in out {c.wotan_nn_gpt_sample_top_p(raw_data(lg), 4, 0.95, 1.5, nil, 0, 1, &t)}
				return
			}
			a, b := draws(lg[:]), draws(lg[:])
			c.wotan_set_seed(0)
			ok &&= a == b && slice.contains(a[:], 2) && !slice.contains(a[:], 3)
			ok &&= c.wotan_nn_gpt_sample_top_k(&lg[0], 0, 1, 1, nil, 0, 1, &tok) == .Invalid_Argument && tok == -1
		}
		// a saved model loads with the same logits; a missing file fails
		{
			path :: "demo_files/capi_gpt.bin"
			saved: i32
			ok &&= c.wotan_nn_gpt_save(g, path, &saved) == .Ok && saved == 1
			g2: ^c.Nn_GPT
			ok &&= c.wotan_nn_gpt_load(path, 0, &g2) == .Ok
			y1, y2: ^c.Tensor
			c.wotan_nn_gpt_forward(g, ids_row, nil, 0, 0, &y1)
			c.wotan_nn_gpt_forward(g2, ids_row, nil, 0, 0, &y2)
			ok &&= y1 != nil && y2 != nil && _bits_equal(tt(y1).data.data, tt(y2).data.data)
			c.wotan_tensor_free_graph(&y1, 1)
			c.wotan_tensor_free_graph(&y2, 1)
			c.wotan_nn_gpt_free(g2)
			ok &&= c.wotan_nn_gpt_load("demo_files/no_such_gpt.bin", 0, &g2) == .Failed && g2 == nil
		}
		// freezing and a new output head
		{
			n_all := count(g, 1)
			ok &&= c.wotan_nn_gpt_set_frozen_blocks(g, 0, 1, 1) == .Ok
			n_frozen := count(g, 0)
			ok &&= n_frozen < n_all && count(g, 1) == n_all
			ok &&= c.wotan_nn_gpt_set_frozen_blocks(g, 0, 1, 0) == .Ok && count(g, 0) == n_all
			ok &&= c.wotan_nn_gpt_set_frozen_all(g, 1) == .Ok && count(g, 0) == 0
			ok &&= c.wotan_nn_gpt_set_frozen_all(g, 0) == .Ok && count(g, 0) == n_all
			ok &&= c.wotan_nn_gpt_set_frozen_blocks(g, 1, 3, 1) == .Invalid_Argument
		}
		// Adam learns the next token of the two sequences
		{
			opt: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt)
			ok &&= c.wotan_nn_gpt_add_to_adam(g, opt) == .Ok
			x, tgt: ^c.Tensor
			xd: [2 * (L - 1)]f64
			ti: [2 * (L - 1)]i64
			for b in 0 ..< 2 {
				for i in 0 ..< L - 1 {
					xd[b * (L - 1) + i] = ids_d[b * L + i]
					ti[b * (L - 1) + i] = i64(ids_d[b * L + i + 1])
				}
			}
			c.wotan_tensor_new_4d(&xd[0], len(xd), 2, L - 1, 1, 1, 0, &x)
			first, last: f64
			scope := c.wotan_tensor_scope_new()
			for step in 0 ..< 60 {
				c.wotan_tensor_scope_begin(scope, 0)
				y, l: ^c.Tensor
				c.wotan_nn_adam_zero_grad(opt)
				c.wotan_nn_gpt_forward(g, x, nil, 0, 0, &y)
				c.wotan_tensor_cross_entropy_loss(y, &ti[0], len(ti), &l)
				c.wotan_tensor_backward(l)
				c.wotan_tensor_item(l, &last)
				if step == 0 {first = last}
				c.wotan_tensor_scope_end(scope)
				c.wotan_nn_adam_step(opt)
			}
			ok &&= last < first / 4
			c.wotan_tensor_scope_free(scope)
			c.wotan_nn_adam_free(opt)
			c.wotan_tensor_free(x)
			ok &&= c.wotan_nn_gpt_replace_output_head(g, 5) == .Ok
			vs: i64
			c.wotan_nn_gpt_config(g, &vs, nil, nil, nil, nil, nil)
			y: ^c.Tensor
			ok &&= vs == 5 && c.wotan_nn_gpt_forward(g, ids_row, nil, 0, 0, &y) == .Ok && c.wotan_tensor_numel(y) == 2 * L * 5
			c.wotan_tensor_free_graph(&y, 1)
		}
		// refused
		{
			y, bad: ^c.Tensor
			short := [2]f64{1, 2}
			ok &&= c.wotan_nn_gpt_forward(g, ids_row, &short[0], 2, 0, &y) == .Invalid_Argument && y == nil
			c.wotan_nn_gpt_forward(g, ids_row, nil, 0, 0, &y)
			c.wotan_tensor_free_graph(&y, 1)
			for v in ([]f64{-1, 11, 2.5, math.nan_f64()}) {
				d := [2]f64{1, v}
				c.wotan_tensor_new(&d[0], 2, 1, 2, 0, &bad)
				ok &&= c.wotan_nn_gpt_forward(g, bad, nil, 0, 0, &y) == .Invalid_Argument
				c.wotan_tensor_free(bad)
			}
			long: [9]f64
			c.wotan_tensor_new(&long[0], 9, 1, 9, 0, &bad)
			ok &&= c.wotan_nn_gpt_forward(g, bad, nil, 0, 0, &y) == .Invalid_Argument
			ok &&= strings.contains(string(c.wotan_last_error()), "max_seq_len (8)")
			c.wotan_tensor_free(bad)
			g2: ^c.Nn_GPT
			ok &&= c.wotan_nn_gpt_new(V, 9, 2, 16, 1, 8, 0, 0, 0, 0, 0, 0, 0, 0, &g2) == .Invalid_Argument && g2 == nil
			ok &&= c.wotan_nn_gpt_new(V, 8, 2, 16, 1, 8, 0, 1, 2, 3, 0, 0, 0, 0, &g2) == .Invalid_Argument
			ok &&= c.wotan_nn_gpt_new(V, 8, 2, 16, 1, 8, 0, 0, 0, 0, 1, 0, 0, 0, &g2) == .Invalid_Argument
			ok &&= c.wotan_nn_gpt_new(1 << 20, 1 << 10, 2, 16, 1, 8, 0, 0, 0, 0, 0, 0, 0, 0, &g2) == .Invalid_Argument
			ok &&= c.wotan_nn_gpt_forward_aux(g, ids_row, nil, 0, 0, &y, nil) == .Invalid_Argument
		}
		c.wotan_tensor_free(ids_row)
		c.wotan_tensor_free(ids_mat)
		c.wotan_nn_gpt_free(g)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "gpt: a model made in C gives the library forward's logits and gradients bit for bit; cached generation equals the library's cache and the full forward; the MoE loss joins the graph; sampling is greedy at temperature 0, honours the penalty and repeats under a seed; save/load, freezing, a new head and Adam training work; bad ids, masks, caches and settings are refused; every node is freed")
	}
	// 22. GPT-2 tokenizer: one trained from C encodes, decodes and batches as
	// the library's (special tokens kept whole, text round-trips byte for
	// byte); saved files load back to the same ids; token / id lookups; its
	// batch feeds a GPT model; GPT-2's own vocabulary (when downloaded) gives
	// "Hello world" = 15496 995; bad arguments are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		corpus := []cstring{"the cat sat on the mat", "the dog sat on the log", "a cat and a dog, über naïve"}
		specials := []cstring{"<|endoftext|>"}
		b: ^c.Nn_BPE
		ok &&= c.wotan_nn_bpe_train(raw_data(corpus), 3, 300, raw_data(specials), 1, 0, 16, &b) == .Ok
		lib := tk.bpe_train([]string{"the cat sat on the mat", "the dog sat on the log", "a cat and a dog, über naïve"}, 300, {"<|endoftext|>"}, 0, 16)
		vs, ml, pad, unk: i64
		ok &&= c.wotan_nn_bpe_info(b, &vs, &ml, &pad, &unk) == .Ok && vs == i64(len(lib.ids_to_tokens)) && vs > 257 && ml == 16 && unk == 0
		text :: "the cat<|endoftext|>a dog sat, naïve 🐈"
		arr: ^c.Array_I64
		ok &&= c.wotan_nn_bpe_encode(b, text, &arr) == .Ok
		n: i64
		got := c.wotan_array_i64_data(arr, &n)[:n]
		want := tk.bpe_encode(&lib, text, context.temp_allocator)
		ok &&= len(got) == len(want) && slice.contains(got, 0)
		for id, i in want {ok &&= i < len(got) && got[i] == i64(id)}
		// decode: the bytes back; a short buffer gets the cut text and the full length
		buf: [128]u8
		dl: i64
		ok &&= c.wotan_nn_bpe_decode(b, raw_data(got), n, &buf[0], len(buf), &dl) == .Ok && string(buf[:dl]) == text
		small: [4]u8
		ok &&= c.wotan_nn_bpe_decode(b, raw_data(got), n, &small[0], 4, &dl) == .Ok && dl == i64(len(text)) && string(cstring(&small[0])) == "the"
		ok &&= c.wotan_nn_bpe_decode(b, raw_data(got), n, nil, 0, &dl) == .Ok && dl == i64(len(text))
		// lookups
		id: i64
		ok &&= c.wotan_nn_bpe_token_to_id(b, "<|endoftext|>", &id) == .Ok && id == 0
		ok &&= c.wotan_nn_bpe_token_to_id(b, "no such token", &id) == .Ok && id == -1
		ok &&= c.wotan_nn_bpe_token_to_id(b, "Ġcat", &id) == .Ok && id > 256
		ok &&= c.wotan_nn_bpe_id_to_token(b, id, &buf[0], len(buf), &dl) == .Ok && string(buf[:dl]) == "Ġcat"
		ok &&= c.wotan_nn_bpe_id_to_token(b, vs, &buf[0], len(buf), &dl) == .Invalid_Argument
		// save and load: the same ids
		saved: i32
		ok &&= c.wotan_nn_bpe_save(b, "demo_files/capi_bpe_vocab.json", "demo_files/capi_bpe_merges.txt", &saved) == .Ok && saved == 1
		b2: ^c.Nn_BPE
		ok &&= c.wotan_nn_bpe_load("demo_files/capi_bpe_vocab.json", "demo_files/capi_bpe_merges.txt", 16, &b2) == .Ok
		arr2: ^c.Array_I64
		c.wotan_nn_bpe_encode(b2, text, &arr2)
		n2: i64
		got2 := c.wotan_array_i64_data(arr2, &n2)[:n2]
		ok &&= slice.equal(got, got2)
		c.wotan_array_i64_free(arr2)
		c.wotan_nn_bpe_free(b2)
		ok &&= c.wotan_nn_bpe_load("demo_files/no_such_vocab.json", "demo_files/capi_bpe_merges.txt", 16, &b2) == .Failed && b2 == nil
		// an id that would make the library allocate a table of 2^40 tokens
		_ = os.write_entire_file("demo_files/capi_bpe_huge.json", transmute([]u8)string(`{"a": 1000000000000}`))
		ok &&= c.wotan_nn_bpe_load("demo_files/capi_bpe_huge.json", "demo_files/capi_bpe_merges.txt", 16, &b2) == .Failed && b2 == nil
		// a batch: as the library's, and into a GPT model of the tokenizer's vocabulary
		ids, mask: ^c.Tensor
		ok &&= c.wotan_nn_bpe_tokenize_batch(b, raw_data(corpus), 3, 0, 1, &ids, &mask) == .Ok
		oi, om := tk.bpe_tokenize_batch_to_tensors(&lib, []string{"the cat sat on the mat", "the dog sat on the log", "a cat and a dog, über naïve"})
		ok &&= _bits_equal(tt_(ids).data.data, oi.data.data) && _bits_equal(tt_(mask).data.data, om.data.data) && tt_(ids).shape == oi.shape
		wt.tensor_free(oi)
		wt.tensor_free(om)
		g: ^c.Nn_GPT
		c.wotan_nn_gpt_new(vs, 8, 2, 16, 1, 16, 0, 0, 0, 0, 0, 0, 0, 0, &g)
		y: ^c.Tensor
		ok &&= c.wotan_nn_gpt_forward(g, ids, nil, 0, 0, &y) == .Ok && c.wotan_tensor_numel(y) == c.wotan_tensor_numel(ids) * vs
		c.wotan_tensor_free_graph(&y, 1)
		c.wotan_nn_gpt_free(g)
		c.wotan_tensor_free(ids)
		c.wotan_tensor_free(mask)
		ok &&= c.wotan_nn_bpe_tokenize_batch(b, raw_data(corpus), 3, 0, 0, &ids, &mask) == .Ok && c.wotan_tensor_numel(ids) == 3 * 16
		c.wotan_tensor_free(ids)
		c.wotan_tensor_free(mask)
		// GPT-2's vocabulary, when gpt_completion_test has downloaded it
		if os.exists("model_checkpoints/vocab.json") && os.exists("model_checkpoints/merges.txt") {
			g2: ^c.Nn_BPE
			ok &&= c.wotan_nn_bpe_load("model_checkpoints/vocab.json", "model_checkpoints/merges.txt", 1024, &g2) == .Ok
			hw: ^c.Array_I64
			c.wotan_nn_bpe_encode(g2, "Hello world", &hw)
			hn: i64
			h := c.wotan_array_i64_data(hw, &hn)[:hn]
			ok &&= slice.equal(h, []i64{15496, 995})
			c.wotan_nn_bpe_info(g2, &vs, nil, nil, &unk)
			ok &&= vs == 50257 && unk == 50256
			c.wotan_array_i64_free(hw)
			c.wotan_nn_bpe_free(g2)
		} else {
			fmt.println("  (GPT-2's vocabulary not downloaded: its check skipped)")
		}
		// refused
		ok &&= c.wotan_nn_bpe_train(raw_data(corpus), 3, 0, nil, 0, 0, 16, &b2) == .Invalid_Argument && b2 == nil
		empty := []cstring{""}
		ok &&= c.wotan_nn_bpe_train(raw_data(corpus), 3, 300, raw_data(empty), 1, 0, 16, &b2) == .Invalid_Argument
		ok &&= c.wotan_nn_bpe_train(raw_data(corpus), 3, 300, nil, 0, 0, 0, &b2) == .Invalid_Argument
		ok &&= c.wotan_nn_bpe_tokenize_batch(b, nil, 0, 0, 1, &ids, &mask) == .Invalid_Argument && ids == nil
		ok &&= c.wotan_nn_bpe_decode(b, nil, 2, &buf[0], len(buf), &dl) == .Invalid_Argument
		ok &&= c.wotan_nn_bpe_encode(b, nil, &arr2) == .Invalid_Argument && arr2 == nil
		c.wotan_array_i64_free(arr)
		c.wotan_nn_bpe_free(b)
		tk.bpe_tokenizer_free(&lib)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "GPT-2 tokenizer: one trained from C encodes, decodes and batches as the library's (special tokens whole, text back byte for byte, a short buffer gets the cut text and the full length); saved files load to the same ids; lookups; its batch feeds a GPT model; GPT-2's vocabulary (when downloaded) gives Hello world = 15496 995; bad arguments are refused; every node is freed")
	}
	// 23. BERT and WordPiece: the tokenizer encodes, decodes and batches
	// (single texts and pairs) as the library's; a BERT model made in C gives
	// the library forward's MLM and classifier logits and the parameter
	// gradients bit for bit, skips the MLM head on request, fine-tunes a new
	// classifier with Adam, loads back from its file with the same logits,
	// freezes blocks; bert-base-uncased's vocabulary (when downloaded) gives
	// [CLS] hello world [SEP] = 101 7592 2088 102; bad ids, segments and
	// settings are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		// setup calls run whatever ok is (ok &&= would skip them after a failure)
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		vocab_path :: "demo_files/capi_wordpiece_vocab.txt"
		_ = os.write_entire_file(vocab_path, transmute([]u8)string("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\ncat\nsat\non\nmat\ndog\nis\nrun\n##ning\n,\n.\n!\n'\nt\ndon\na\ngood\nbad\n"))
		w: ^c.Nn_WordPiece
		ok &&= c.wotan_nn_wordpiece_load(vocab_path, 12, 1, &w) == .Ok // first: nothing to skip
		lib, lok := tk.wordpiece_tokenizer_new(vocab_path, 12)
		ok &&= lok
		vs, pad, cls, sep: i64
		c.wotan_nn_wordpiece_info(w, &vs, nil, &pad, nil, &cls, &sep)
		ok &&= vs == 23 && pad == 0 && cls == 2 && sep == 3
		text :: "The cat is RUNNING, don't zebra!"
		arr: ^c.Array_I64
		check(&ok, c.wotan_nn_wordpiece_encode(w, text, &arr), "encode")
		n: i64
		got := c.wotan_array_i64_data(arr, &n)[:n]
		want := tk.wordpiece_encode(&lib, text, context.temp_allocator)
		ok &&= len(got) == len(want) && slice.contains(got, 1) // zebra: [UNK]
		for id, i in want {ok &&= i < len(got) && got[i] == i64(id)}
		buf: [128]u8
		dl: i64
		ok &&= c.wotan_nn_wordpiece_decode(w, raw_data(got), n, 1, &buf[0], len(buf), &dl) == .Ok && string(buf[:dl]) == "the cat is running, don't!"
		ok &&= c.wotan_nn_wordpiece_decode(w, raw_data(got), n, 0, &buf[0], len(buf), &dl) == .Ok && string(buf[:dl]) == "the cat is running, don't [UNK]!"
		id: i64
		ok &&= c.wotan_nn_wordpiece_token_to_id(w, "##ning", &id) == .Ok && id == 13
		ok &&= c.wotan_nn_wordpiece_id_to_token(w, 13, &buf[0], len(buf), &dl) == .Ok && string(buf[:dl]) == "##ning"
		// batches of pairs, as the library's
		texts := []cstring{"the cat sat", "a dog is running", "the mat is good", "the dog is bad"}
		pairs := []cstring{"on the mat", "the cat sat", "a dog", "the cat"}
		ids, segs, mask: ^c.Tensor
		check(&ok, c.wotan_nn_wordpiece_tokenize_batch(w, raw_data(texts), raw_data(pairs), 4, 1, &ids, &segs, &mask), "batch")
		ts := []string{"the cat sat", "a dog is running", "the mat is good", "the dog is bad"}
		ps := []string{"on the mat", "the cat sat", "a dog", "the cat"}
		oi, os_, om := tk.tokenize_batch_to_tensors(&lib, ts, context.allocator, ps)
		ok &&= _bits_equal(tt_(ids).data.data, oi.data.data) && _bits_equal(tt_(segs).data.data, os_.data.data) && _bits_equal(tt_(mask).data.data, om.data.data) && tt_(ids).shape == oi.shape
		for x in ([]^wt.Tensor{oi, os_, om}) {wt.tensor_free(x)}
		// BERT: the library forward's logits and gradients
		b: ^c.Nn_BERT
		check(&ok, c.wotan_nn_bert_new(vs, 8, 2, 16, 2, 12, 0, 0.1, &b), "bert_new")
		ps_list: ^c.Tensor_List
		c.wotan_nn_bert_parameters(b, 0, &ps_list)
		grads :: proc(ps: ^c.Tensor_List) -> []f64 {
			out := make([dynamic]f64, context.temp_allocator)
			for i in 0 ..< c.wotan_tensor_list_count(ps) {
				p := c.wotan_tensor_list_get(ps, i)
				append(&out, ..wt.tensor_grad_values(tt_(p)))
				c.wotan_tensor_zero_grad(p)
			}
			return out[:]
		}
		grads(ps_list)
		mlm, nsp, s1, s2, l: ^c.Tensor
		if c.wotan_nn_bert_forward(b, ids, segs, 0, &mlm, &nsp) != .Ok {
			ok = false
		} else {
			cm := slice.clone(tt_(mlm).data.data, context.temp_allocator)
			cn := slice.clone(tt_(nsp).data.data, context.temp_allocator)
			ok &&= len(cn) == 4 * 2
			c.wotan_tensor_sum(mlm, &s1)
			c.wotan_tensor_sum(nsp, &s2)
			c.wotan_tensor_add(s1, s2, &l)
			c.wotan_tensor_backward(l)
			c.wotan_tensor_free_graph(&l, 1)
			cg := grads(ps_list)
			om_, on := nn.bert_model_forward(b.model, tt_(ids), tt_(segs), false)
			ol := wt.tensor_add(wt.tensor_sum(om_), wt.tensor_sum(on))
			wt.tensor_backward(ol)
			ok &&= len(cg) > 0 && _bits_equal(cm, om_.data.data) && _bits_equal(cn, on.data.data) && _bits_equal(cg, grads(ps_list))
			wt.tensor_free_graph(ol)
			// without the MLM head: the same classifier logits
			nsp2: ^c.Tensor
			ok &&= c.wotan_nn_bert_forward(b, ids, segs, 0, nil, &nsp2) == .Ok && _bits_equal(tt_(nsp2).data.data, cn)
			c.wotan_tensor_free_graph(&nsp2, 1)
			grads(ps_list)
		}
		c.wotan_tensor_list_free(ps_list)
		// a new classifier for 3 classes, fine-tuned with Adam
		{
			ok &&= c.wotan_nn_bert_replace_head(b, 0, 3) == .Ok
			nc: i64
			c.wotan_nn_bert_config(b, nil, nil, nil, nil, nil, nil, &nc)
			ok &&= nc == 3
			opt: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt)
			ok &&= c.wotan_nn_bert_add_to_adam(b, opt) == .Ok
			labels := [4]i64{0, 1, 2, 1}
			scope := c.wotan_tensor_scope_new()
			first, last: f64
			for step in 0 ..< 40 {
				c.wotan_tensor_scope_begin(scope, 0)
				lg, loss: ^c.Tensor
				c.wotan_nn_adam_zero_grad(opt)
				c.wotan_nn_bert_forward(b, ids, segs, 0, nil, &lg)
				c.wotan_tensor_cross_entropy_loss(lg, &labels[0], 4, &loss)
				c.wotan_tensor_backward(loss)
				c.wotan_tensor_item(loss, &last)
				if step == 0 {first = last}
				c.wotan_tensor_scope_end(scope)
				c.wotan_nn_adam_step(opt)
			}
			ok &&= last < first / 4
			c.wotan_tensor_scope_free(scope)
			c.wotan_nn_adam_free(opt)
		}
		// save and load: the same logits; freezing
		{
			saved: i32
			ok &&= c.wotan_nn_bert_save(b, "demo_files/capi_bert.bin", &saved) == .Ok && saved == 1
			b2: ^c.Nn_BERT
			ok &&= c.wotan_nn_bert_load("demo_files/capi_bert.bin", 0, &b2) == .Ok
			y1, y2: ^c.Tensor
			c.wotan_nn_bert_forward(b, ids, segs, 0, nil, &y1)
			c.wotan_nn_bert_forward(b2, ids, segs, 0, nil, &y2)
			ok &&= y1 != nil && y2 != nil && _bits_equal(tt_(y1).data.data, tt_(y2).data.data)
			c.wotan_tensor_free_graph(&y1, 1)
			c.wotan_tensor_free_graph(&y2, 1)
			c.wotan_nn_bert_free(b2)
			ok &&= c.wotan_nn_bert_load("demo_files/no_such_bert.bin", 0, &b2) == .Failed && b2 == nil
			count :: proc(b: ^c.Nn_BERT, all: i32) -> i64 {
				l: ^c.Tensor_List
				c.wotan_nn_bert_parameters(b, all, &l)
				defer c.wotan_tensor_list_free(l)
				return c.wotan_tensor_list_count(l)
			}
			n_all := count(b, 1)
			ok &&= c.wotan_nn_bert_set_frozen_blocks(b, 0, 2, 1) == .Ok && count(b, 0) < n_all
			ok &&= c.wotan_nn_bert_set_frozen_blocks(b, 0, 2, 0) == .Ok && count(b, 0) == n_all
			ok &&= c.wotan_nn_bert_set_frozen_all(b, 1) == .Ok && count(b, 0) == 0
			ok &&= c.wotan_nn_bert_set_frozen_all(b, 0) == .Ok && count(b, 0) == n_all
		}
		// bert-base-uncased's vocabulary, when downloaded
		if os.exists("model_checkpoints/bert_vocab.txt") {
			wb: ^c.Nn_WordPiece
			ok &&= c.wotan_nn_wordpiece_load("model_checkpoints/bert_vocab.txt", 512, 1, &wb) == .Ok
			one := []cstring{"Hello world"}
			hi, hs, hm: ^c.Tensor
			ok &&= c.wotan_nn_wordpiece_tokenize_batch(wb, raw_data(one), nil, 1, 1, &hi, &hs, &hm) == .Ok
			ok &&= hi != nil && _bits_equal(tt_(hi).data.data, []f64{101, 7592, 2088, 102})
			for x in ([]^c.Tensor{hi, hs, hm}) {c.wotan_tensor_free(x)}
			c.wotan_nn_wordpiece_free(wb)
		} else {
			fmt.println("  (bert-base-uncased's vocabulary not downloaded: its check skipped)")
		}
		// refused
		{
			y, z, bad: ^c.Tensor
			sd := make([]f64, c.wotan_tensor_numel(segs), context.temp_allocator)
			c.wotan_tensor_values(segs, raw_data(sd), i64(len(sd)))
			sd[3] = 2
			c.wotan_tensor_new(raw_data(sd), i64(len(sd)), 4, i64(len(sd) / 4), 0, &bad)
			ok &&= c.wotan_nn_bert_forward(b, ids, bad, 0, &y, &z) == .Invalid_Argument && y == nil && z == nil
			ok &&= strings.contains(string(c.wotan_last_error()), "segment id")
			c.wotan_tensor_free(bad)
			c.wotan_tensor_new(raw_data(sd), 4, 1, 4, 0, &bad)
			ok &&= c.wotan_nn_bert_forward(b, ids, bad, 0, &y, &z) == .Invalid_Argument
			c.wotan_tensor_free(bad)
			big := [2]f64{1, 23}
			zero := [2]f64{0, 0}
			bz: ^c.Tensor
			c.wotan_tensor_new(&big[0], 2, 1, 2, 0, &bad)
			c.wotan_tensor_new(&zero[0], 2, 1, 2, 0, &bz)
			ok &&= c.wotan_nn_bert_forward(b, bad, bz, 0, &y, &z) == .Invalid_Argument
			c.wotan_tensor_free(bad)
			c.wotan_tensor_free(bz)
			long: [13]f64
			c.wotan_tensor_new(&long[0], 13, 1, 13, 0, &bad)
			c.wotan_tensor_new(&long[0], 13, 1, 13, 0, &bz)
			ok &&= c.wotan_nn_bert_forward(b, bad, bz, 0, &y, &z) == .Invalid_Argument
			c.wotan_tensor_free(bad)
			c.wotan_tensor_free(bz)
			b2: ^c.Nn_BERT
			ok &&= c.wotan_nn_bert_new(vs, 9, 2, 16, 1, 12, 0, 0, &b2) == .Invalid_Argument && b2 == nil
			ok &&= c.wotan_nn_bert_set_layer_norm_eps(b, 0) == .Invalid_Argument && c.wotan_nn_bert_set_layer_norm_eps(b, 1e-12) == .Ok
			ok &&= c.wotan_nn_bert_set_frozen_blocks(b, 1, 3, 1) == .Invalid_Argument
			w2: ^c.Nn_WordPiece
			ok &&= c.wotan_nn_wordpiece_load(vocab_path, 2, 1, &w2) == .Invalid_Argument && w2 == nil
			ok &&= c.wotan_nn_wordpiece_load("demo_files/no_such_vocab.txt", 12, 1, &w2) == .Failed
			ok &&= c.wotan_nn_wordpiece_tokenize_batch(w, nil, nil, 0, 1, &y, &z, &bad) == .Invalid_Argument
		}
		for x in ([]^c.Tensor{ids, segs, mask}) {c.wotan_tensor_free(x)}
		c.wotan_nn_bert_free(b)
		c.wotan_array_i64_free(arr)
		c.wotan_nn_wordpiece_free(w)
		tk.wordpiece_tokenizer_free(&lib)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "BERT and WordPiece: the tokenizer encodes, decodes and batches pairs as the library's; a BERT made in C gives the library forward's MLM and classifier logits and gradients bit for bit, skips the MLM head, fine-tunes a new 3-class head with Adam, loads back with the same logits, freezes blocks; bert-base-uncased's vocabulary (when downloaded) gives 101 7592 2088 102; bad ids, segments and settings are refused; every node is freed")
	}
	// 24. VAE, GAN and MLP: made in C they give the library forwards' outputs
	// (and the MLP and decoder their gradients) bit for bit; the
	// reparameterized draw repeats under a seed and back-propagates; an MLP
	// and a VAE train with Adam; saved models load with the same outputs;
	// bad inputs, sizes and files are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		grads :: proc(ps: ^c.Tensor_List) -> []f64 {
			out := make([dynamic]f64, context.temp_allocator)
			for i in 0 ..< c.wotan_tensor_list_count(ps) {
				p := c.wotan_tensor_list_get(ps, i)
				append(&out, ..wt.tensor_grad_values(tt_(p)))
				c.wotan_tensor_zero_grad(p)
			}
			return out[:]
		}
		data :: proc(n: int, k: f64 = 0) -> []f64 {
			d := make([]f64, n, context.temp_allocator)
			for &v, i in d {v = 0.8 * math.sin(f64(i) * 0.37 + k)}
			return d
		}
		x: ^c.Tensor
		check(&ok, c.wotan_tensor_new(raw_data(data(24)), 24, 6, 4, 0, &x), "x")
		// MLP: outputs and gradients as the library's
		{
			sizes := [4]i64{4, 8, 8, 2}
			m: ^c.Nn_MLP
			check(&ok, c.wotan_nn_mlp_new(&sizes[0], 4, .Tanh, &m), "mlp_new")
			ps: ^c.Tensor_List
			check(&ok, c.wotan_nn_mlp_parameters(m, &ps), "mlp_parameters")
			ok &&= c.wotan_tensor_list_count(ps) == 6
			grads(ps)
			y, s: ^c.Tensor
			check(&ok, c.wotan_nn_mlp_forward(m, x, 0, 0, &y), "mlp_forward")
			if y != nil {
				cy := slice.clone(tt_(y).data.data, context.temp_allocator)
				c.wotan_tensor_sum(y, &s)
				c.wotan_tensor_backward(s)
				c.wotan_tensor_free_graph(&s, 1)
				cg := grads(ps)
				oy := nn.mlp_forward(&m.value, tt_(x), 0, false)
				os_ := wt.tensor_sum(oy)
				wt.tensor_backward(os_)
				ok &&= len(cy) == 12 && _bits_equal(cy, oy.data.data) && _bits_equal(cg, grads(ps))
				wt.tensor_free_graph(os_)
			}
			// dropout repeats under a seed
			draw :: proc(m: ^c.Nn_MLP, x: ^c.Tensor) -> []f64 {
				c.wotan_set_seed(11)
				y: ^c.Tensor
				if c.wotan_nn_mlp_forward(m, x, 0.5, 1, &y) != .Ok {return nil}
				v := slice.clone(tt_(y).data.data, context.temp_allocator)
				c.wotan_tensor_free_graph(&y, 1)
				return v
			}
			d1, d2 := draw(m, x), draw(m, x)
			c.wotan_set_seed(0)
			ok &&= d1 != nil && _bits_equal(d1, d2)
			grads(ps)
			// Adam fits y = (x0 - x1, x2 * x3)
			opt: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt)
			for i in 0 ..< c.wotan_tensor_list_count(ps) {c.wotan_nn_adam_add_param(opt, c.wotan_tensor_list_get(ps, i), 0)}
			xd := data(24)
			td: [12]f64
			for r in 0 ..< 6 {td[2 * r], td[2 * r + 1] = xd[4 * r] - xd[4 * r + 1], xd[4 * r + 2] * xd[4 * r + 3]}
			tgt: ^c.Tensor
			c.wotan_tensor_new(&td[0], 12, 6, 2, 0, &tgt)
			scope := c.wotan_tensor_scope_new()
			first, last: f64
			for step in 0 ..< 300 {
				c.wotan_tensor_scope_begin(scope, 0)
				p, l: ^c.Tensor
				c.wotan_nn_adam_zero_grad(opt)
				c.wotan_nn_mlp_forward(m, x, 0, 1, &p)
				c.wotan_tensor_mse_loss(p, tgt, &l)
				c.wotan_tensor_backward(l)
				c.wotan_tensor_item(l, &last)
				if step == 0 {first = last}
				c.wotan_tensor_scope_end(scope)
				c.wotan_nn_adam_step(opt)
			}
			ok &&= last < first / 20
			c.wotan_tensor_scope_free(scope)
			c.wotan_nn_adam_free(opt)
			c.wotan_tensor_free(tgt)
			// refused
			bad: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(6)), 6, 2, 3, 0, &bad)
			ok &&= c.wotan_nn_mlp_forward(m, bad, 0, 0, &y) == .Invalid_Argument && y == nil
			ok &&= strings.contains(string(c.wotan_last_error()), "in_features (4)")
			ok &&= c.wotan_nn_mlp_forward(m, x, 1, 1, &y) == .Invalid_Argument
			c.wotan_tensor_free(bad)
			m2: ^c.Nn_MLP
			ok &&= c.wotan_nn_mlp_new(&sizes[0], 1, .ReLU, &m2) == .Invalid_Argument && m2 == nil
			ok &&= c.wotan_nn_mlp_new(&sizes[0], 4, c.Nn_Activation(42), &m2) == .Invalid_Argument
			zs := [2]i64{4, 0}
			ok &&= c.wotan_nn_mlp_new(&zs[0], 2, .ReLU, &m2) == .Invalid_Argument
			c.wotan_tensor_list_free(ps)
			c.wotan_nn_mlp_free(m)
		}
		// VAE: encoder and decoder as the library's, the draw, training, files
		{
			v: ^c.Nn_VAE
			check(&ok, c.wotan_nn_vae_new(4, 16, 2, &v), "vae_new")
			mu, lv, z, z2, r: ^c.Tensor
			check(&ok, c.wotan_nn_vae_encode(v, x, &mu, &lv), "encode")
			if mu != nil {
				omu, olv := nn.vae_encoder_forward(&v.enc, tt_(x))
				ok &&= _bits_equal(tt_(mu).data.data, omu.data.data) && _bits_equal(tt_(lv).data.data, olv.data.data)
				wt.tensor_free_graph(omu, olv)
				c.wotan_set_seed(4)
				check(&ok, c.wotan_nn_vae_reparameterize(mu, lv, &z), "reparameterize")
				c.wotan_set_seed(4)
				check(&ok, c.wotan_nn_vae_reparameterize(mu, lv, &z2), "reparameterize 2")
				c.wotan_set_seed(0)
				ok &&= z != nil && z2 != nil && _bits_equal(tt_(z).data.data, tt_(z2).data.data)
				// decoder on z: output and decoder gradients as the library's
				ps: ^c.Tensor_List
				c.wotan_nn_vae_parameters(v, &ps)
				ok &&= c.wotan_tensor_list_count(ps) == 12
				grads(ps)
				check(&ok, c.wotan_nn_vae_decode(v, z, &r), "decode")
				if r != nil {
					cr := slice.clone(tt_(r).data.data, context.temp_allocator)
					s, kl, l: ^c.Tensor
					c.wotan_tensor_sum(r, &s)
					c.wotan_tensor_kl_divergence(mu, lv, &kl)
					c.wotan_tensor_add(s, kl, &l)
					c.wotan_tensor_backward(l)
					cg := grads(ps)
					ok &&= cg[0] != 0 // the gradient reached the encoder through z
					zc := wt.tensor_detach(tt_(z))
					both := [2]^c.Tensor{l, z2} // z2 shares mu and log_var with l's graph
					c.wotan_tensor_free_graph(&both[0], 2)
					c.wotan_nn_vae_decode(v, _th_(zc), &r)
					rs: ^c.Tensor
					c.wotan_tensor_sum(r, &rs)
					c.wotan_tensor_backward(rs)
					dg := grads(ps)
					c.wotan_tensor_free_graph(&rs, 1)
					or_ := nn.vae_decoder_forward(&v.dec, zc)
					ors := wt.tensor_sum(or_)
					wt.tensor_backward(ors)
					ok &&= _bits_equal(cr, or_.data.data) && _bits_equal(dg, grads(ps))
					wt.tensor_free_graph(ors)
					wt.tensor_free(zc)
				}
				// training: reconstruction + KL falls
				opt: ^c.Nn_Adam
				c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt)
				for i in 0 ..< c.wotan_tensor_list_count(ps) {c.wotan_nn_adam_add_param(opt, c.wotan_tensor_list_get(ps, i), 0)}
				scope := c.wotan_tensor_scope_new()
				c.wotan_set_seed(2)
				first, last: f64
				for step in 0 ..< 200 {
					c.wotan_tensor_scope_begin(scope, 0)
					m_, l_, z_, r_, rec, kl, kw, loss: ^c.Tensor
					c.wotan_nn_adam_zero_grad(opt)
					c.wotan_nn_vae_encode(v, x, &m_, &l_)
					c.wotan_nn_vae_reparameterize(m_, l_, &z_)
					c.wotan_nn_vae_decode(v, z_, &r_)
					c.wotan_tensor_mse_loss(r_, x, &rec)
					c.wotan_tensor_kl_divergence(m_, l_, &kl)
					c.wotan_tensor_scale(kl, 0.01, &kw)
					c.wotan_tensor_add(rec, kw, &loss)
					c.wotan_tensor_backward(loss)
					c.wotan_tensor_item(loss, &last)
					if step == 0 {first = last}
					c.wotan_tensor_scope_end(scope)
					c.wotan_nn_adam_step(opt)
				}
				c.wotan_set_seed(0)
				ok &&= last < first / 2
				c.wotan_tensor_scope_free(scope)
				c.wotan_nn_adam_free(opt)
				c.wotan_tensor_list_free(ps)
			}
			// files: the same mu; refused
			saved: i32
			ok &&= c.wotan_nn_vae_save(v, "demo_files/capi_vae_enc.bin", "demo_files/capi_vae_dec.bin", &saved) == .Ok && saved == 1
			v2: ^c.Nn_VAE
			check(&ok, c.wotan_nn_vae_load("demo_files/capi_vae_enc.bin", "demo_files/capi_vae_dec.bin", &v2), "vae_load")
			a1, b1, a2, b2: ^c.Tensor
			c.wotan_nn_vae_encode(v, x, &a1, &b1)
			c.wotan_nn_vae_encode(v2, x, &a2, &b2)
			ok &&= a1 != nil && a2 != nil && _bits_equal(tt_(a1).data.data, tt_(a2).data.data)
			for pair in ([][2]^c.Tensor{{a1, b1}, {a2, b2}}) {
				p := pair
				c.wotan_tensor_free_graph(&p[0], 2)
			}
			c.wotan_nn_vae_free(v2)
			// encoder and decoder swapped: refused
			ok &&= c.wotan_nn_vae_load("demo_files/capi_vae_dec.bin", "demo_files/capi_vae_enc.bin", &v2) == .Failed && v2 == nil
			bad: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(6)), 6, 2, 3, 0, &bad)
			ok &&= c.wotan_nn_vae_decode(v, bad, &r) == .Invalid_Argument && r == nil
			ok &&= c.wotan_nn_vae_encode(v, bad, &mu, &lv) == .Invalid_Argument && mu == nil && lv == nil
			ok &&= c.wotan_nn_vae_reparameterize(x, bad, &z) == .Invalid_Argument
			c.wotan_tensor_free(bad)
			ok &&= c.wotan_nn_vae_new(4, 0, 2, &v2) == .Invalid_Argument
			c.wotan_nn_vae_free(v)
		}
		// GAN: generator and discriminator as the library's, files
		{
			g: ^c.Nn_Generator
			d: ^c.Nn_Discriminator
			check(&ok, c.wotan_nn_generator_new(3, 8, 4, &g), "generator_new")
			check(&ok, c.wotan_nn_discriminator_new(4, 8, &d), "discriminator_new")
			noise: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(15, 1)), 15, 5, 3, 0, &noise)
			fake, p, raw: ^c.Tensor
			check(&ok, c.wotan_nn_generator_forward(g, noise, &fake), "generator_forward")
			check(&ok, c.wotan_nn_discriminator_forward(d, fake, 1, &p), "discriminator_forward")
			check(&ok, c.wotan_nn_discriminator_forward(d, fake, 0, &raw), "critic")
			fake_v := slice.clone(tt_(fake).data.data, context.temp_allocator) if fake != nil else nil
			if fake != nil && p != nil && raw != nil {
				of := nn.generator_forward(&g.value, tt_(noise))
				op := nn.discriminator_forward(&d.value, of)
				or_ := nn.discriminator_forward_no_sigmoid(&d.value, of)
				ok &&= _bits_equal(tt_(fake).data.data, of.data.data) && _bits_equal(tt_(p).data.data, op.data.data) && _bits_equal(tt_(raw).data.data, or_.data.data)
				ok &&= c.wotan_tensor_numel(p) == 5
				wt.tensor_free_graph(op, or_)
				roots := [2]^c.Tensor{p, raw} // fake is part of their graph
				c.wotan_tensor_free_graph(&roots[0], 2)
			}
			gp, dp: ^c.Tensor_List
			c.wotan_nn_generator_parameters(g, &gp)
			c.wotan_nn_discriminator_parameters(d, &dp)
			ok &&= c.wotan_tensor_list_count(gp) == 6 && c.wotan_tensor_list_count(dp) == 6
			c.wotan_tensor_list_free(gp)
			c.wotan_tensor_list_free(dp)
			// files
			s1, s2: i32
			ok &&= c.wotan_nn_generator_save(g, "demo_files/capi_gen.bin", &s1) == .Ok && s1 == 1
			ok &&= c.wotan_nn_discriminator_save(d, "demo_files/capi_disc.bin", &s2) == .Ok && s2 == 1
			g2: ^c.Nn_Generator
			d2: ^c.Nn_Discriminator
			check(&ok, c.wotan_nn_generator_load("demo_files/capi_gen.bin", &g2), "generator_load")
			check(&ok, c.wotan_nn_discriminator_load("demo_files/capi_disc.bin", &d2), "discriminator_load")
			f2, q1, q2: ^c.Tensor
			c.wotan_nn_generator_forward(g2, noise, &f2)
			ok &&= f2 != nil && fake_v != nil && _bits_equal(tt_(f2).data.data, fake_v)
			c.wotan_nn_discriminator_forward(d, x, 1, &q1)
			c.wotan_nn_discriminator_forward(d2, x, 1, &q2)
			ok &&= q1 != nil && q2 != nil && _bits_equal(tt_(q1).data.data, tt_(q2).data.data)
			for t in ([]^c.Tensor{f2, q1, q2}) {
				t := t
				c.wotan_tensor_free_graph(&t, 1)
			}
			c.wotan_nn_generator_free(g2)
			c.wotan_nn_discriminator_free(d2)
			// a generator file is not a discriminator; a truncated file fails
			ok &&= c.wotan_nn_discriminator_load("demo_files/capi_gen.bin", &d2) == .Failed && d2 == nil
			whole, _ := os.read_entire_file("demo_files/capi_gen.bin", context.temp_allocator)
			_ = os.write_entire_file("demo_files/capi_gen_cut.bin", whole[:len(whole) / 2])
			ok &&= c.wotan_nn_generator_load("demo_files/capi_gen_cut.bin", &g2) == .Failed && g2 == nil
			bad: ^c.Tensor
			ok &&= c.wotan_nn_generator_forward(g, x, &bad) == .Invalid_Argument && bad == nil
			ok &&= c.wotan_nn_discriminator_forward(d, noise, 1, &bad) == .Invalid_Argument
			ok &&= c.wotan_nn_generator_new(3, 8, 0, &g2) == .Invalid_Argument && c.wotan_nn_discriminator_new(0, 8, &d2) == .Invalid_Argument
			c.wotan_tensor_free(noise)
			c.wotan_nn_generator_free(g)
			c.wotan_nn_discriminator_free(d)
		}
		c.wotan_tensor_free(x)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "VAE, GAN and MLP: made in C they give the library forwards' outputs (MLP and decoder also gradients) bit for bit; the reparameterized draw repeats under a seed and reaches the encoder; an MLP and a VAE train with Adam; saved models load with the same outputs; bad inputs, sizes and files are refused; every node is freed")
	}
	// 25. Time-series tokenizer and token forecaster: the tokenizer scales,
	// encodes (NaN: pad, EOS), decodes and batches as the library's; a token
	// forecaster made in C gives the library loss bit for bit, trains with
	// Adam and samples paths that repeat under a seed; the nine ml_finance
	// models whose constructors return their own pointer are made and freed
	// (no double free, no leak); bad settings and inputs are refused
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		ints :: proc(a: ^c.Array_I64) -> []i64 {
			n: i64
			p := c.wotan_array_i64_data(a, &n)
			return p[:n] if p != nil else nil
		}
		same_ints :: proc(a: []i64, b: []int) -> bool {
			if len(a) != len(b) {return false}
			for v, i in b {if a[i] != i64(v) {return false}}
			return true
		}
		tok: ^c.Nn_TS_Tokenizer
		check(&ok, c.wotan_nn_ts_tokenizer_new(64, -15, 15, 8, 0, 2, 0, 1, &tok), "ts_tokenizer_new")
		lib := tk.ts_tokenizer_new(64, -15, 15, 8)
		vals := []f64{3, -1.5, 0.2, math.nan_f64(), 7, 2.5, -4, 1, 0.5, 9, -2}
		sc: f64
		check(&ok, c.wotan_nn_ts_scale(raw_data(vals), i64(len(vals)), &sc), "scale")
		ok &&= sc == tk.ts_scale(vals)
		ids, mask: ^c.Array_I64
		check(&ok, c.wotan_nn_ts_encode(tok, raw_data(vals), i64(len(vals)), 2, &ids, &mask), "encode")
		li, lm := tk.ts_encode(&lib, vals, 2, context.temp_allocator)
		ok &&= same_ints(ints(ids), li) && same_ints(ints(mask), lm) && ints(ids)[3] == 0 && ints(mask)[3] == 0
		c.wotan_array_i64_free(ids)
		c.wotan_array_i64_free(mask)
		cs: f64
		check(&ok, c.wotan_nn_ts_encode_context(tok, raw_data(vals), i64(len(vals)), &ids, &mask, &cs), "encode_context")
		ci, cm, csc := tk.ts_encode_context(&lib, vals, context.temp_allocator)
		ok &&= same_ints(ints(ids), ci) && same_ints(ints(mask), cm) && cs == csc && len(ci) == 8
		dec: ^c.Array_F64
		check(&ok, c.wotan_nn_ts_decode(tok, raw_data(ints(ids)), i64(len(ci)), cs, &dec), "decode")
		dn: i64
		dp := c.wotan_array_f64_data(dec, &dn)
		ok &&= dp != nil && _bits_equal(dp[:dn], tk.ts_decode(&lib, ci, csc, context.temp_allocator))
		c.wotan_array_f64_free(dec)
		c.wotan_array_i64_free(ids)
		c.wotan_array_i64_free(mask)
		// a batch of 3 contexts as the library's
		s1, s2, s3 := vals[:5], vals[2:], vals[:1]
		ptrs := [3][^]f64{raw_data(s1), raw_data(s2), raw_data(s3)}
		lens := [3]i64{5, i64(len(s2)), 1}
		bi, bm: ^c.Tensor
		scales: ^c.Array_F64
		check(&ok, c.wotan_nn_ts_encode_batch(tok, &ptrs[0], &lens[0], 3, &bi, &bm, &scales), "encode_batch")
		oi, om, os_ := tk.ts_encode_batch_to_tensors(&lib, [][]f64{s1, s2, s3}, context.temp_allocator)
		ok &&= bi != nil && _bits_equal(tt_(bi).data.data, oi.data.data) && _bits_equal(tt_(bm).data.data, om.data.data) && tt_(bi).shape == oi.shape
		sn: i64
		sp := c.wotan_array_f64_data(scales, &sn)
		ok &&= sp != nil && _bits_equal(sp[:sn], os_)
		wt.tensor_free(oi)
		wt.tensor_free(om)
		c.wotan_tensor_free(bi)
		c.wotan_tensor_free(bm)
		c.wotan_array_f64_free(scales)
		// with EOS
		te: ^c.Nn_TS_Tokenizer
		check(&ok, c.wotan_nn_ts_tokenizer_new(64, -15, 15, 8, 1, 2, 0, 1, &te), "eos tokenizer")
		check(&ok, c.wotan_nn_ts_encode(te, raw_data(vals), 3, 1, &ids, &mask), "eos encode")
		ok &&= len(ints(ids)) == 4 && ints(ids)[3] == 1
		c.wotan_array_i64_free(ids)
		c.wotan_array_i64_free(mask)
		c.wotan_nn_ts_tokenizer_free(te)
		// refused
		bad: ^c.Nn_TS_Tokenizer
		ok &&= c.wotan_nn_ts_tokenizer_new(4, -15, 15, 8, 0, 2, 0, 1, &bad) == .Invalid_Argument && bad == nil
		ok &&= c.wotan_nn_ts_tokenizer_new(64, 1, 1, 8, 0, 2, 0, 1, &bad) == .Invalid_Argument
		ok &&= c.wotan_nn_ts_tokenizer_new(64, -15, 15, 0, 0, 2, 0, 1, &bad) == .Invalid_Argument
		ok &&= c.wotan_nn_ts_tokenizer_new(64, -15, 15, 8, 0, 2, 0, 2, &bad) == .Invalid_Argument
		zero := [1]i64{0}
		ok &&= c.wotan_nn_ts_encode_batch(tok, &ptrs[0], &zero[0], 1, &bi, &bm, &scales) == .Invalid_Argument && bi == nil
		c.wotan_nn_ts_tokenizer_free(tok)
		tk.ts_tokenizer_free(&lib)
		// the token forecaster: loss as the library's, training, sampling
		{
			f: ^c.Ml_Finance_TokenForecaster
			check(&ok, c.wotan_ml_finance_token_forecaster_new(8, 3, 64, 0, 0, 8, 2, 16, 1, 0, &f), "forecaster new")
			// sine windows of 11 values
			W :: 11
			win := make([]f64, 6 * W, context.temp_allocator)
			for b in 0 ..< 6 {for i in 0 ..< W {win[b * W + i] = 1 + math.sin(f64(i + 2 * b) * 0.7)}}
			scope := c.wotan_tensor_scope_new()
			if f != nil {
				l: ^c.Tensor
				ok &&= c.wotan_ml_finance_token_forecaster_loss(f, raw_data(win), i64(len(win)), 6, 0, &l) == .Invalid_Argument && l == nil // no scope
				c.wotan_tensor_scope_begin(scope, 0)
				check(&ok, c.wotan_ml_finance_token_forecaster_loss(f, raw_data(win), i64(len(win)), 6, 0, &l), "loss")
				ol := mlf.token_forecaster_loss(&f.value, win, 6, false)
				ok &&= l != nil && tt_(l).data.data[0] == ol.data.data[0]
				ok &&= c.wotan_ml_finance_token_forecaster_loss(f, raw_data(win), 5, 6, 0, &l) == .Invalid_Argument
				c.wotan_tensor_scope_end(scope)
				opt: ^c.Nn_Adam
				c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt)
				check(&ok, c.wotan_ml_finance_token_forecaster_add_to_adam(f, opt), "add_to_adam")
				first, last: f64
				for step in 0 ..< 60 {
					c.wotan_tensor_scope_begin(scope, 0)
					c.wotan_nn_adam_zero_grad(opt)
					c.wotan_ml_finance_token_forecaster_loss(f, raw_data(win), i64(len(win)), 6, 1, &l)
					c.wotan_tensor_backward(l)
					c.wotan_tensor_item(l, &last)
					if step == 0 {first = last}
					c.wotan_tensor_scope_end(scope)
					c.wotan_nn_adam_step(opt)
				}
				ok &&= last < first / 2
				c.wotan_nn_adam_free(opt)
				draw :: proc(f: ^c.Ml_Finance_TokenForecaster, ctx: []f64) -> []f64 {
					c.wotan_set_seed(21)
					a: ^c.Array_F64
					if c.wotan_ml_finance_token_forecaster_sample(f, raw_data(ctx), i64(len(ctx)), 4, 1, 0, &a) != .Ok {return nil}
					n: i64
					p := c.wotan_array_f64_data(a, &n)
					v := slice.clone(p[:n], context.temp_allocator)
					c.wotan_array_f64_free(a)
					return v
				}
				ctx := win[:8]
				p1, p2 := draw(f, ctx), draw(f, ctx)
				c.wotan_set_seed(0)
				ok &&= len(p1) == 4 * 3 && _bits_equal(p1, p2)
				nan_ctx := []f64{1, math.nan_f64()}
				a: ^c.Array_F64
				ok &&= c.wotan_ml_finance_token_forecaster_sample(f, raw_data(nan_ctx), 2, 4, 1, 0, &a) == .Invalid_Argument && a == nil
				ok &&= c.wotan_ml_finance_token_forecaster_sample(f, raw_data(ctx), 8, 0, 1, 0, &a) == .Invalid_Argument
			}
			c.wotan_tensor_scope_free(scope)
			c.wotan_ml_finance_tokenforecaster_free(f)
			ok &&= c.wotan_ml_finance_token_forecaster_new(0, 3, 64, 0, 0, 8, 2, 16, 1, 0, &f) == .Invalid_Argument && f == nil
			ok &&= c.wotan_ml_finance_token_forecaster_new(8, 3, 64, 0, 0, 9, 2, 16, 1, 0, &f) == .Invalid_Argument
		}
		// the models whose constructors return their own pointer: made and freed
		{
			nb: ^c.Ml_Finance_NBeats
			check(&ok, c.wotan_ml_finance_nbeats_new(8, 2, 0, 2, 2, 8, 0, 0, 0, 0, &nb), "nbeats")
			c.wotan_ml_finance_nbeats_free(nb)
			pt: ^c.Ml_Finance_PatchTST
			check(&ok, c.wotan_ml_finance_patchtst_new(8, 2, 4, 2, 8, 2, 16, 1, 1, 1, &pt), "patchtst")
			c.wotan_ml_finance_patchtst_free(pt)
			sdf: ^c.Ml_Finance_NeuralSDF
			check(&ok, c.wotan_ml_finance_neural_sdf_new(3, 8, 2, 2, 0.01, 0.1, &sdf), "neural_sdf")
			c.wotan_ml_finance_neuralsdf_free(sdf)
			dh: ^c.Ml_Finance_DeepHedger
			check(&ok, c.wotan_ml_finance_deep_hedger_new(3, 8, 2, c.Ml_Finance_RiskMeasure(0), 0.05, 0.001, 1, &dh), "deep_hedger")
			c.wotan_ml_finance_deephedger_free(dh)
			pa: ^c.Ml_Finance_PPOAgent
			check(&ok, c.wotan_ml_finance_new_ppo_agent(4, 3, 8, 0.99, 0.95, 0.2, 0.5, 0.01, 3e-4, &pa), "ppo")
			c.wotan_ml_finance_ppoagent_free(pa)
			rb: ^c.Ml_Finance_RolloutBuffer
			check(&ok, c.wotan_ml_finance_new_rollout_buffer(16, &rb), "rollout")
			c.wotan_ml_finance_rolloutbuffer_free(rb)
			tg: ^c.Ml_Finance_TimeGAN
			check(&ok, c.wotan_ml_finance_new_timegan(4, 2, 3, 8, 1e-3, &tg), "timegan")
			c.wotan_ml_finance_timegan_free(tg)
			prices := []f64{10, 20, 10.5, 19, 11, 21, 10.8, 22}
			vols := []f64{1, 2, 1, 2, 1, 2, 1, 2}
			w := []f64{0.5, 0.5}
			act := c.Ml_Finance_ActionDef{size_of(c.Ml_Finance_ActionDef), raw_data(w), 2}
			env: ^c.Ml_Finance_MultiAssetEnv
			check(&ok, c.wotan_ml_finance_new_multi_asset_env(raw_data(prices), 8, raw_data(vols), 8, nil, 0, 2, 0, 2, &act, 1, 0.001, 2, 0.1, &env), "env")
			obs: ^c.Array_F64
			ok &&= c.wotan_ml_finance_build_multi_asset_obs(env, 9, raw_data(prices), 2, 100, &obs) == .Invalid_Argument
			check(&ok, c.wotan_ml_finance_build_multi_asset_obs(env, 3, raw_data(prices), 2, 100, &obs), "obs")
			c.wotan_array_f64_free(obs)
			c.wotan_ml_finance_multiassetenv_free(env)
			cfg: c.Ml_Finance_CAConfig
			c.wotan_ml_finance_caconfig_init(&cfg)
			cfg.n_chars, cfg.n_factors = 2, 1
			ca: ^c.Ml_Finance_ConditionalAutoencoder
			check(&ok, c.wotan_ml_finance_ca_new(&cfg, &ca), "ca")
			c.wotan_ml_finance_conditionalautoencoder_free(ca)
			cfg.n_chars = 0
			ok &&= c.wotan_ml_finance_ca_new(&cfg, &ca) == .Invalid_Argument && ca == nil
		}
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "time-series tokenizer and token forecaster: the tokenizer scales, encodes (NaN: pad, EOS), decodes and batches as the library's; a token forecaster made in C gives the library loss, trains with Adam, samples paths that repeat under a seed; the nine ml_finance models made through their own pointer are made and freed; bad settings and inputs are refused; every node is freed")
	}
	// 26. Layers on their own: layer kinds and parameters of a Sequential;
	// running a model layer by layer gives its forward bit for bit; recurrent
	// and Mamba layers from given states, attention with key padding or an
	// additive mask, graph attention with another adjacency and a mixture of
	// experts with its load-balancing loss give the library calls' outputs;
	// the last layer is replaced; positional encodings, cross-attention and
	// decoder blocks match the library; bad inputs are refused; every node is
	// freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		data :: proc(n: int, k: f64 = 0) -> []f64 {
			d := make([]f64, n, context.temp_allocator)
			for &v, i in d {v = 0.6 * math.sin(f64(i) * 0.53 + k) + 0.03 * f64(i % 5)}
			return d
		}
		vals :: proc(x: ^c.Tensor) -> []f64 {return slice.clone(tt_(x).data.data, context.temp_allocator) if x != nil else nil}
		free_all :: proc(xs: ..^c.Tensor) {
			for x in xs {
				x := x
				if x != nil {c.wotan_tensor_free_graph(&x, 1)}
			}
		}
		// a model: linear 4 → 6, LSTM 6 → 6, attention (6, 2 heads), MoE, GRU 6 → 3
		m := c.wotan_nn_sequential_new()
		check(&ok, c.wotan_nn_sequential_add_linear(m, 4, 6), "linear")
		check(&ok, c.wotan_nn_sequential_add_recurrent(m, 2, 6, 6), "lstm")
		check(&ok, c.wotan_nn_sequential_add_multi_head_attention(m, 6, 2, 0, 0), "mha")
		check(&ok, c.wotan_nn_sequential_add_moe(m, 6, 8, 3, 2), "moe")
		check(&ok, c.wotan_nn_sequential_add_recurrent(m, 1, 6, 3), "gru")
		kinds := [5]c.Nn_Layer_Kind{.Linear, .LSTM, .Multi_Head_Attention, .MoE, .GRU}
		all: [dynamic]^c.Tensor
		defer delete(all)
		for k, i in kinds {
			kk: c.Nn_Layer_Kind
			ok &&= c.wotan_nn_sequential_layer_kind(m, i64(i), &kk) == .Ok && kk == k
			lp: ^c.Tensor_List
			c.wotan_nn_sequential_layer_parameters(m, i64(i), 1, &lp)
			for j in 0 ..< c.wotan_tensor_list_count(lp) {append(&all, c.wotan_tensor_list_get(lp, j))}
			c.wotan_tensor_list_free(lp)
		}
		sp: ^c.Tensor_List
		c.wotan_nn_sequential_parameters(m, 1, &sp)
		ok &&= i64(len(all)) == c.wotan_tensor_list_count(sp)
		for p, j in all {ok &&= j < len(sp.items) && sp.items[j] == p}
		c.wotan_tensor_list_free(sp)
		// layer by layer = the whole forward
		x: ^c.Tensor
		c.wotan_tensor_new_4d(raw_data(data(24)), 24, 2, 3, 4, 1, 0, &x)
		whole, cur: ^c.Tensor
		check(&ok, c.wotan_nn_sequential_forward(m, x, &whole), "forward")
		cur = x
		steps: [5]^c.Tensor
		for i in 0 ..< 5 {
			check(&ok, c.wotan_nn_sequential_layer_forward(m, i64(i), cur, &steps[i]), "layer_forward")
			cur = steps[i]
		}
		ok &&= whole != nil && cur != nil && _bits_equal(vals(whole), vals(cur))
		free_all(whole, cur)
		// LSTM (layer 1) from given states, against the tensor op on its parameters
		{
			x1: ^c.Tensor
			c.wotan_tensor_new_4d(raw_data(data(36, 1)), 36, 2, 3, 6, 1, 0, &x1)
			h0, c0, y: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(12, 2)), 12, 2, 6, 1, &h0)
			c.wotan_tensor_new(raw_data(data(12, 3)), 12, 2, 6, 0, &c0)
			check(&ok, c.wotan_nn_sequential_layer_forward_state(m, 1, x1, h0, c0, &y), "lstm state")
			lp: ^c.Tensor_List
			c.wotan_nn_sequential_layer_parameters(m, 1, 1, &lp)
			ref: ^c.Tensor
			c.wotan_tensor_lstm(x1, h0, c0, lp.items[0], lp.items[1], lp.items[2], &ref)
			ok &&= y != nil && ref != nil && _bits_equal(vals(y), vals(ref))
			if y != nil {
				s: ^c.Tensor
				c.wotan_tensor_sum(y, &s)
				c.wotan_tensor_backward(s)
				g := wt.tensor_grad_values(tt_(h0))
				nz := false
				for v in g {if v != 0 {nz = true}}
				ok &&= nz // the gradient reached h_0
				roots := [2]^c.Tensor{s, ref}
				c.wotan_tensor_free_graph(&roots[0], 2)
			}
			ok &&= c.wotan_nn_sequential_layer_forward_state(m, 1, x1, h0, nil, &y) == .Invalid_Argument && y == nil
			ok &&= c.wotan_nn_sequential_layer_forward_state(m, 4, x1, h0, nil, &y) == .Invalid_Argument // GRU: hidden 3
			ok &&= c.wotan_nn_sequential_layer_forward_state(m, 0, x1, h0, nil, &y) == .Invalid_Argument // linear
			// GRU (layer 4) from a state of [2, 3]
			g0: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(6, 4)), 6, 2, 3, 0, &g0)
			check(&ok, c.wotan_nn_sequential_layer_forward_state(m, 4, x1, g0, nil, &y), "gru state")
			gp: ^c.Tensor_List
			c.wotan_nn_sequential_layer_parameters(m, 4, 1, &gp)
			c.wotan_tensor_gru(x1, g0, gp.items[0], gp.items[1], gp.items[2], gp.items[3], &ref)
			ok &&= y != nil && ref != nil && _bits_equal(vals(y), vals(ref))
			free_all(y, ref)
			c.wotan_tensor_list_free(lp)
			c.wotan_tensor_list_free(gp)
			for t in ([]^c.Tensor{x1, h0, c0, g0}) {c.wotan_tensor_free(t)}
		}
		// attention (layer 2): key padding and an additive mask, as the library's
		{
			x2: ^c.Tensor
			c.wotan_tensor_new_4d(raw_data(data(36, 5)), 36, 2, 3, 6, 1, 0, &x2)
			pad := [6]f64{1, 1, 0, 1, 1, 1}
			y, y2, plain: ^c.Tensor
			check(&ok, c.wotan_nn_sequential_layer_forward_masked(m, 2, x2, &pad[0], 6, nil, 0, &y), "key padding")
			mha := &m.seq.layers[2].(nn.MultiHeadAttentionLayer)
			pt := wt.tensor_new(la.matrix_from_flat(pad[:], 1, 6), false)
			pt.shape = {2, 3, 1, 1}
			oy := nn.multi_head_attention_layer_forward(mha, tt_(x2), pt)
			ok &&= y != nil && _bits_equal(vals(y), oy.data.data)
			wt.tensor_free_graph(oy)
			wt.tensor_free(pt)
			free_all(y)
			y = nil
			causal: [9]f64
			check(&ok, c.wotan_nn_causal_mask(3, &causal[0], 9), "causal mask")
			ok &&= causal == [9]f64{0, -1e9, -1e9, 0, 0, -1e9, 0, 0, 0}
			check(&ok, c.wotan_nn_sequential_layer_forward_masked(m, 2, x2, nil, 0, &causal[0], 9, &y2), "additive mask")
			om := nn.masked_multi_head_attention_layer_forward(mha, tt_(x2), causal[:])
			ok &&= y2 != nil && _bits_equal(vals(y2), om.data.data)
			wt.tensor_free_graph(om)
			// all keys kept: the plain forward
			ones := [6]f64{1, 1, 1, 1, 1, 1}
			c.wotan_nn_sequential_layer_forward(m, 2, x2, &plain)
			c.wotan_nn_sequential_layer_forward_masked(m, 2, x2, &ones[0], 6, nil, 0, &y)
			ok &&= plain != nil && y != nil && _bits_equal(vals(plain), vals(y))
			free_all(y, y2, plain)
			ok &&= c.wotan_nn_sequential_layer_forward_masked(m, 2, x2, &pad[0], 6, &causal[0], 9, &y) == .Invalid_Argument && y == nil
			ok &&= c.wotan_nn_sequential_layer_forward_masked(m, 2, x2, &pad[0], 5, nil, 0, &y) == .Invalid_Argument
			ok &&= c.wotan_nn_sequential_layer_forward_masked(m, 1, x2, &pad[0], 6, nil, 0, &y) == .Invalid_Argument
			// MoE (layer 3) with its load-balancing loss, as the library's
			aux, s, l: ^c.Tensor
			check(&ok, c.wotan_nn_sequential_layer_forward_moe(m, 3, x2, &y, &aux), "moe")
			moe := &m.seq.layers[3].(nn.MoELayer)
			if y != nil && aux != nil {
				cy, ca := vals(y), vals(aux)
				c.wotan_tensor_sum(y, &s)
				c.wotan_tensor_add(s, aux, &l)
				c.wotan_tensor_backward(l)
				c.wotan_tensor_free_graph(&l, 1)
				oy2 := nn.moe_layer_forward(moe, tt_(x2), context.allocator, aux_loss = true)
				ok &&= _bits_equal(cy, oy2.data.data) && _bits_equal(ca, moe.aux_loss.data.data) && ca[0] > 0
				wt.tensor_free_graph(oy2, moe.aux_loss)
			} else {ok = false}
			c.wotan_tensor_free(x2)
		}
		// replacing the last layer: GRU → linear 3 → 1 ... first remove
		ok &&= c.wotan_nn_sequential_remove_last(m) == .Ok && c.wotan_nn_sequential_len(m) == 4
		check(&ok, c.wotan_nn_sequential_add_linear(m, 6, 1), "new head")
		check(&ok, c.wotan_nn_sequential_forward(m, x, &whole), "forward after replace")
		ok &&= whole != nil && c.wotan_tensor_numel(whole) == 2 * 3
		free_all(whole)
		e := c.wotan_nn_sequential_new()
		ok &&= c.wotan_nn_sequential_remove_last(e) == .Invalid_Argument
		k: c.Nn_Layer_Kind
		ok &&= c.wotan_nn_sequential_layer_kind(m, 9, &k) == .Invalid_Argument
		c.wotan_nn_sequential_free(e)
		c.wotan_nn_sequential_free(m)
		c.wotan_tensor_free(x)
		// graph attention with another adjacency; Mamba from a state
		{
			adj := [9]f64{1, 1, 0, 1, 1, 1, 0, 1, 1}
			adj2 := [9]f64{1, 0, 0, 0, 1, 0, 1, 1, 1}
			a1, a2, xg, y, y2, own: ^c.Tensor
			c.wotan_tensor_new(&adj[0], 9, 3, 3, 0, &a1)
			c.wotan_tensor_new(&adj2[0], 9, 3, 3, 0, &a2)
			g := c.wotan_nn_sequential_new()
			check(&ok, c.wotan_nn_sequential_add_gat(g, 4, 4, 2, a1), "gat")
			check(&ok, c.wotan_nn_sequential_add_mamba(g, 4, 3), "mamba")
			c.wotan_tensor_new_4d(raw_data(data(24, 6)), 24, 2, 3, 4, 1, 0, &xg)
			check(&ok, c.wotan_nn_sequential_layer_forward(g, 0, xg, &own), "gat own")
			check(&ok, c.wotan_nn_sequential_layer_forward_graph(g, 0, xg, a1, &y), "gat same adjacency")
			ok &&= own != nil && y != nil && _bits_equal(vals(own), vals(y))
			check(&ok, c.wotan_nn_sequential_layer_forward_graph(g, 0, xg, a2, &y2), "gat other adjacency")
			gl := &g.seq.layers[0].(nn.GATLayer)
			oy := nn.gat_layer_forward(gl, tt_(xg), tt_(a2))
			ok &&= y2 != nil && _bits_equal(vals(y2), oy.data.data) && !_bits_equal(vals(y2), vals(y))
			wt.tensor_free_graph(oy)
			free_all(own, y, y2)
			bad: ^c.Tensor
			c.wotan_tensor_new(&adj[0], 4, 2, 2, 0, &bad)
			ok &&= c.wotan_nn_sequential_layer_forward_graph(g, 0, xg, bad, &y) == .Invalid_Argument && y == nil
			ok &&= c.wotan_nn_sequential_layer_forward_graph(g, 1, xg, a1, &y) == .Invalid_Argument
			c.wotan_tensor_free(bad)
			// Mamba: a zero state gives the plain forward
			zs: ^c.Tensor
			zero := make([]f64, 2 * 4 * 3, context.temp_allocator)
			c.wotan_tensor_new(raw_data(zero), 24, 1, 24, 0, &zs)
			check(&ok, c.wotan_nn_sequential_layer_forward(g, 1, xg, &own), "mamba plain")
			check(&ok, c.wotan_nn_sequential_layer_forward_state(g, 1, xg, zs, nil, &y), "mamba state")
			ok &&= own != nil && y != nil && _bits_equal(vals(own), vals(y))
			free_all(own, y)
			c.wotan_tensor_free(zs)
			c.wotan_tensor_new(raw_data(zero), 23, 1, 23, 0, &zs)
			ok &&= c.wotan_nn_sequential_layer_forward_state(g, 1, xg, zs, nil, &y) == .Invalid_Argument
			c.wotan_tensor_free(zs)
			// a single position: refused by Mamba (the library fails on it) and GAT
			one: ^c.Tensor
			c.wotan_tensor_new_4d(raw_data(data(4)), 4, 1, 1, 4, 1, 0, &one)
			ok &&= c.wotan_nn_sequential_layer_forward(g, 1, one, &y) == .Invalid_Argument && y == nil
			ok &&= c.wotan_nn_sequential_layer_forward(g, 0, one, &y) == .Invalid_Argument
			ok &&= c.wotan_nn_sequential_forward(g, one, &y) == .Invalid_Argument
			c.wotan_tensor_free(one)
			for t in ([]^c.Tensor{a1, a2, xg}) {c.wotan_tensor_free(t)}
			c.wotan_nn_sequential_free(g)
		}
		// positional encoding, cross-attention and a decoder block, as the library's
		{
			pe: ^c.Nn_Positional_Encoding
			check(&ok, c.wotan_nn_positional_encoding_new(5, 8, &pe), "pe")
			dec, enc, y, z, w: ^c.Tensor
			c.wotan_tensor_new_4d(raw_data(data(32, 7)), 32, 2, 2, 8, 1, 1, &dec)
			c.wotan_tensor_new_4d(raw_data(data(48, 8)), 48, 2, 3, 8, 1, 0, &enc)
			check(&ok, c.wotan_nn_positional_encoding_forward(pe, dec, &y), "pe forward")
			if pe != nil && y != nil {
				oy := nn.positional_encoding_forward(&pe.value, tt_(dec))
				ok &&= _bits_equal(vals(y), oy.data.data) && vals(y)[1] != data(32, 7)[1] // cos(0) = 1 added
				wt.tensor_free_graph(oy)
			}
			free_all(y)
			long: ^c.Tensor
			c.wotan_tensor_new_4d(raw_data(data(48)), 48, 1, 6, 8, 1, 0, &long)
			ok &&= c.wotan_nn_positional_encoding_forward(pe, long, &y) == .Invalid_Argument && y == nil
			c.wotan_tensor_free(long)
			c.wotan_nn_positional_encoding_free(pe)
			ca: ^c.Nn_Cross_Attention
			check(&ok, c.wotan_nn_cross_attention_new(8, 2, 0, &ca), "cross new")
			check(&ok, c.wotan_nn_cross_attention_forward(ca, dec, enc, &z), "cross forward")
			if ca != nil && z != nil {
				oz := nn.cross_attention_layer_forward(&ca.value, tt_(dec), tt_(enc))
				ok &&= _bits_equal(vals(z), oz.data.data) && c.wotan_tensor_numel(z) == 32
				wt.tensor_free_graph(oz)
			}
			free_all(z)
			cp: ^c.Tensor_List
			c.wotan_nn_cross_attention_parameters(ca, &cp)
			ok &&= c.wotan_tensor_list_count(cp) == 8
			c.wotan_tensor_list_free(cp)
			z = nil
			check(&ok, c.wotan_nn_cross_attention_forward(ca, dec, dec, &z), "self-attention as cross")
			free_all(z)
			c.wotan_nn_cross_attention_free(ca)
			db: ^c.Nn_Decoder_Block
			check(&ok, c.wotan_nn_decoder_block_new(8, 2, 16, 0, &db), "decoder new")
			mask: [4]f64
			c.wotan_nn_causal_mask(2, &mask[0], 4)
			for mk in ([][]f64{nil, mask[:]}) {
				check(&ok, c.wotan_nn_decoder_block_forward(db, dec, enc, raw_data(mk), i64(len(mk)), &w), "decoder forward")
				if db != nil && w != nil {
					ow := nn.transformer_decoder_block_forward(&db.value, tt_(dec), tt_(enc), mk)
					ok &&= _bits_equal(vals(w), ow.data.data)
					wt.tensor_free_graph(ow)
				}
				free_all(w)
			}
			dp: ^c.Tensor_List
			c.wotan_nn_decoder_block_parameters(db, &dp)
			ok &&= c.wotan_tensor_list_count(dp) == 26
			c.wotan_tensor_list_free(dp)
			// the decoder input stored as rows: refused (the block adds it to a one-row result)
			rows: ^c.Tensor
			c.wotan_tensor_new(raw_data(data(16)), 16, 2, 8, 0, &rows)
			ok &&= c.wotan_nn_decoder_block_forward(db, rows, enc, nil, 0, &w) == .Invalid_Argument && w == nil
			ok &&= c.wotan_nn_decoder_block_forward(db, dec, enc, &mask[0], 3, &w) == .Invalid_Argument
			c.wotan_tensor_free(rows)
			c.wotan_nn_decoder_block_free(db)
			ok &&= c.wotan_nn_decoder_block_new(9, 2, 16, 0, &db) == .Invalid_Argument && db == nil
			c.wotan_tensor_free(dec)
			c.wotan_tensor_free(enc)
		}
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "layers on their own: kinds and parameters of a Sequential's layers; running a model layer by layer gives its forward; LSTM, GRU and Mamba from given states, attention with key padding or an additive mask, graph attention with another adjacency and a mixture of experts with its loss give the library calls' outputs; the last layer is replaced; positional encodings, cross-attention and decoder blocks match the library; bad inputs are refused; every node is freed")
	}
	// 27. Checkpoints and learning-rate schedules: a checkpoint saved from C
	// loads with the same outputs and epoch, and training resumed from it
	// takes the same steps as the original; a partial load fills the layers
	// that match; damaged files are refused; Adam's scheduled step equals the
	// library's (per-parameter rates under a cosine with warmup); bad
	// settings are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		xd := [12]f64{0.1, -0.4, 0.8, 1, 0.3, -0.2, -0.7, 0.5, 0.9, 0.2, -1, 0.4}
		yd := [4]f64{0.5, -0.3, 0.8, -0.6}
		x, y: ^c.Tensor
		c.wotan_tensor_new(&xd[0], 12, 4, 3, 0, &x)
		c.wotan_tensor_new(&yd[0], 4, 4, 1, 0, &y)
		step :: proc(m: ^c.Nn_Sequential, adam: ^c.Nn_Adam, x, y: ^c.Tensor) {
			p, l: ^c.Tensor
			c.wotan_nn_adam_zero_grad(adam)
			c.wotan_nn_sequential_forward(m, x, &p)
			c.wotan_tensor_mse_loss(p, y, &l)
			c.wotan_tensor_backward(l)
			c.wotan_tensor_free_graph(&l, 1)
			c.wotan_nn_adam_step(adam)
		}
		weights :: proc(m: ^c.Nn_Sequential) -> []f64 {
			ps: ^c.Tensor_List
			c.wotan_nn_sequential_parameters(m, 1, &ps)
			defer c.wotan_tensor_list_free(ps)
			out := make([dynamic]f64, context.temp_allocator)
			for i in 0 ..< c.wotan_tensor_list_count(ps) {append(&out, ..tt_(c.wotan_tensor_list_get(ps, i)).data.data)}
			return out[:]
		}
		m := c.wotan_nn_sequential_new()
		c.wotan_nn_sequential_add_linear(m, 3, 8)
		c.wotan_nn_sequential_add_activation(m, .Tanh)
		c.wotan_nn_sequential_add_linear(m, 8, 1)
		adam: ^c.Nn_Adam
		c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0.01, &adam)
		c.wotan_nn_sequential_add_to_adam(m, adam)
		for _ in 0 ..< 5 {step(m, adam, x, y)}
		path :: "demo_files/capi_checkpoint.bin"
		saved: i32
		check(&ok, c.wotan_nn_save_checkpoint(m, adam, path, 7, &saved), "save")
		ok &&= saved == 1
		m2: ^c.Nn_Sequential
		o2: ^c.Nn_Adam
		epoch: i64
		check(&ok, c.wotan_nn_load_checkpoint(path, &m2, &o2, &epoch), "load")
		if m2 != nil {
			ok &&= epoch == 7 && _bits_equal(weights(m), weights(m2))
			// resumed training: the same steps (the moments were restored)
			c.wotan_nn_sequential_set_training(m2, 1)
			for _ in 0 ..< 3 {
				step(m, adam, x, y)
				step(m2, o2, x, y)
			}
			ok &&= _bits_equal(weights(m), weights(m2))
		}
		c.wotan_nn_sequential_free(m2)
		c.wotan_nn_adam_free(o2)
		// without an optimizer
		check(&ok, c.wotan_nn_save_checkpoint(m, nil, path, 0, &saved), "save without adam")
		check(&ok, c.wotan_nn_load_checkpoint(path, &m2, &o2, &epoch), "load without adam")
		ok &&= m2 != nil && epoch == 0 && _bits_equal(weights(m), weights(m2))
		c.wotan_nn_sequential_free(m2)
		c.wotan_nn_adam_free(o2)
		// a partial load: the first two layers match, the new head does not
		c.wotan_nn_save_checkpoint(m, adam, path, 1, &saved)
		f := c.wotan_nn_sequential_new()
		c.wotan_nn_sequential_add_linear(f, 3, 8)
		c.wotan_nn_sequential_add_activation(f, .Tanh)
		c.wotan_nn_sequential_add_linear(f, 8, 2)
		loaded, skipped: i64
		check(&ok, c.wotan_nn_sequential_load_partial(f, path, &loaded, &skipped), "load_partial")
		ok &&= loaded == 2 && skipped == 1 && _bits_equal(weights(f)[:32], weights(m)[:32])
		c.wotan_nn_sequential_free(f)
		// damaged files
		whole, _ := os.read_entire_file(path, context.temp_allocator)
		_ = os.write_entire_file("demo_files/capi_checkpoint_cut.bin", whole[:len(whole) / 2])
		ok &&= c.wotan_nn_load_checkpoint("demo_files/capi_checkpoint_cut.bin", &m2, &o2, &epoch) == .Failed && m2 == nil && o2 == nil
		ok &&= c.wotan_nn_load_checkpoint("demo_files/no_such_checkpoint.bin", &m2, &o2, &epoch) == .Failed
		ok &&= c.wotan_nn_sequential_load_partial(m, "demo_files/no_such_checkpoint.bin", &loaded, nil) == .Failed
		ok &&= c.wotan_nn_save_checkpoint(m, adam, path, -1, &saved) == .Invalid_Argument
		c.wotan_nn_adam_free(adam)
		c.wotan_nn_sequential_free(m)
		// Adam on a cosine with warmup, two parameters with their own rates, as the library's
		{
			sched: c.Optimize_LR_Schedule
			check(&ok, c.wotan_optimize_lr_cosine(0.1, 20, 0.001, 3, 0.2, &sched), "lr_cosine")
			pd := [2]f64{1, -2}
			qd := [3]f64{0.5, 0.25, -1}
			p, q: ^c.Tensor
			c.wotan_tensor_new(&pd[0], 2, 1, 2, 1, &p)
			c.wotan_tensor_new(&qd[0], 3, 1, 3, 1, &q)
			co: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.1, 0.9, 0.999, 1e-8, 0, &co)
			c.wotan_nn_adam_add_param(co, p, 0)
			c.wotan_nn_adam_add_param(co, q, 0.02)
			op := wt.tensor_new(la.matrix_from_flat(pd[:], 1, 2), true)
			oq := wt.tensor_new(la.matrix_from_flat(qd[:], 1, 3), true)
			lo := nn.adam_new(0.1)
			nn.adam_add_param(&lo, op)
			nn.adam_add_param_with_lr(&lo, oq, 0.02)
			ls := opt.lr_cosine(0.1, 20, 0.001, 3, 0.2)
			for k in 0 ..< 8 {
				// the same gradient on both: d/dv sum(v^3)
				for pair in ([][2]^wt.Tensor{{tt_(p), op}, {tt_(q), oq}}) {
					for v, j in pair[0].data.data {
						pair[0].grad.data[j] = 3 * v * v
						pair[1].grad.data[j] = 3 * pair[1].data.data[j] * pair[1].data.data[j]
					}
				}
				check(&ok, c.wotan_nn_adam_step_scheduled(co, &sched, i64(k)), "scheduled step")
				nn.adam_step_scheduled(&lo, ls, k)
			}
			ok &&= _bits_equal(tt_(p).data.data, op.data.data) && _bits_equal(tt_(q).data.data, oq.data.data)
			lr_now: f64
			c.wotan_optimize_lr_schedule_at(sched.decay, sched.base_lr, sched.final_lr, sched.total_steps, sched.step_size, sched.gamma, sched.warmup_steps, sched.warmup_start, 7, 0, &lr_now)
			ok &&= co.value.learning_rate == lr_now
			// refused
			bad := sched
			bad.total_steps = 3
			ok &&= c.wotan_nn_adam_step_scheduled(co, &bad, 0) == .Invalid_Argument
			bad = sched
			bad.decay = c.Optimize_LR_Decay(9)
			ok &&= c.wotan_nn_adam_step_scheduled(co, &bad, 0) == .Invalid_Argument
			bad = sched
			bad.decay, bad.step_size = .Step, 0
			ok &&= c.wotan_nn_adam_step_scheduled(co, &bad, 0) == .Invalid_Argument
			ok &&= c.wotan_nn_adam_step_scheduled(co, &sched, -1) == .Invalid_Argument
			c.wotan_nn_adam_free(co)
			nn.adam_free(&lo)
			for t in ([]^wt.Tensor{tt_(p), tt_(q), op, oq}) {wt.tensor_free(t)}
		}
		c.wotan_tensor_free(x)
		c.wotan_tensor_free(y)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "checkpoints and schedules: a checkpoint saved from C loads with the same weights and epoch, resumed training takes the same steps, a partial load fills the matching layers, damaged files are refused; Adam's scheduled step equals the library's (own rates, cosine with warmup); bad settings are refused; every node is freed")
	}
	// 28. Image augmentation: one image transformed from C equals the
	// library's bit for bit (a pure shift moves every pixel); a batch
	// augmented after wotan_set_seed equals the library's augment_batch under
	// the same seed, as a new leaf (the batch unchanged); bad settings and
	// overlapping buffers are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		W, H :: 7, 5
		img: [W * H]f64
		for &v, i in img {v = math.sin(f64(i) * 0.7) + f64(i % 3)}
		got, want: [W * H]f64
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, W, H, 23, 1, -2, 0.9, &got[0], W * H) == .Ok
		nn.affine_transform_image(img[:], want[:], W, H, 23, 1, -2, 0.9)
		ok &&= _bits_equal(got[:], want[:])
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, W, H, 0, 1, 0, 1, &got[0], W * H) == .Ok
		for y in 0 ..< H {
			for x in 0 ..< W {ok &&= got[y * W + x] == (x == 0 ? 0 : img[y * W + x - 1])}
		}
		// refusals: scale 0, NaN angle, wrong out_len, width 0, out = input
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, W, H, 0, 0, 0, 0, &got[0], W * H) == .Invalid_Argument
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, W, H, math.nan_f64(), 0, 0, 1, &got[0], W * H) == .Invalid_Argument
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, W, H, 0, 0, 0, 1, &got[0], W * H - 1) == .Invalid_Argument
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, 0, H, 0, 0, 0, 1, &got[0], W * H) == .Invalid_Argument
		ok &&= c.wotan_nn_affine_transform_image(&img[0], W * H, W, H, 0, 0, 0, 1, &img[1], W * H) == .Invalid_Argument

		N, C :: 2, 3
		bd: [N * C * H * W]f64
		for &v, i in bd {v = math.cos(f64(i) * 0.31)}
		batch, aug, aug2: ^c.Tensor
		c.wotan_tensor_new_4d(&bd[0], len(bd), N, C, H, W, 1, &batch)
		c.wotan_set_seed(11)
		ok &&= c.wotan_nn_augment_batch(batch, 20, 2, 0.15, &aug) == .Ok
		ok &&= c.wotan_nn_augment_batch(batch, 20, 2, 0.15, &aug2) == .Ok
		c.wotan_set_seed(0)
		state := rand.create(11)
		{
			context.random_generator = rand.default_random_generator(&state)
			ref := nn.augment_batch(tt_(batch), {rotation_range = 20, translation_range = 2, scale_range = 0.15, apply = true}, context.allocator)
			ok &&= aug != nil && _bits_equal(tt_(aug).data.data, ref.data.data)
			ok &&= aug != nil && tt_(aug).shape == [4]int{N, C, H, W} && !tt_(aug).requires_grad && aug != batch
			wt.tensor_free(ref)
		}
		ok &&= aug2 != nil && !_bits_equal(tt_(aug2).data.data, tt_(aug).data.data) // the draws go on
		ok &&= _bits_equal(tt_(batch).data.data, bd[:])
		// refusals: NULL batch, negative or NaN rotation, translation -1, scale_range 1
		bad: ^c.Tensor
		ok &&= c.wotan_nn_augment_batch(nil, 0, 0, 0, &bad) == .Invalid_Argument
		ok &&= c.wotan_nn_augment_batch(batch, -1, 0, 0, &bad) == .Invalid_Argument
		ok &&= c.wotan_nn_augment_batch(batch, math.nan_f64(), 0, 0, &bad) == .Invalid_Argument
		ok &&= c.wotan_nn_augment_batch(batch, 0, -1, 0, &bad) == .Invalid_Argument
		ok &&= c.wotan_nn_augment_batch(batch, 0, 0, 1, &bad) == .Invalid_Argument
		ok &&= bad == nil
		c.wotan_tensor_free(aug)
		c.wotan_tensor_free(aug2)
		c.wotan_tensor_free(batch)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "image augmentation: one image transformed from C equals the library's bit for bit (a shift moves every pixel); a seeded batch equals the library's augment_batch under the same seed as a new leaf, the batch unchanged; bad settings and overlapping buffers are refused; every node is freed")
	}
	// 29. ml_finance models from C: DeepLOB (made from C, LOBSTER windows,
	// normalisation, inception block, forward and a training step with
	// dropout), N-BEATS and PatchTST (forwards, losses, training steps,
	// predictions) and a PPO agent on the trading environment (episode,
	// minibatch loss, update) give the library's bits under the same seeds;
	// GAE and categorical draws match; the multi-asset environment made from C
	// keeps its own copies; bad shapes and settings are refused; every node is
	// freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		lib_seed :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		state: rand.Default_Random_State
		// --- DeepLOB: LOBSTER windows, normalisation, model
		R, L, T, Hz :: 20, 4, 8, 2
		book: [R * 4 * L]f64
		for r in 0 ..< R {
			for lv in 0 ..< L {
				s := 0.05 * math.sin(f64(r) * 0.7)
				book[r * 4 * L + 4 * lv + 0] = 100 + 0.01 * f64(lv + 1) + s
				book[r * 4 * L + 4 * lv + 1] = f64(10 + lv + r % 3)
				book[r * 4 * L + 4 * lv + 2] = 100 - 0.01 * f64(lv + 1) + s
				book[r * 4 * L + 4 * lv + 3] = f64(12 - lv + r % 2)
			}
		}
		x: ^c.Tensor
		labels: ^c.Array_I64
		fut, mean, sd: ^c.Array_F64
		check(&ok, c.wotan_ml_finance_deeplob_lobster_windows(&book[0], len(book), R, L, T, Hz, 1e-5, &x, &labels, &fut), "lobster windows")
		lx, llab, lfut := mlf.deeplob_lobster_windows(book[:], R, L, T, Hz, 1e-5)
		ok &&= x != nil && _bits_equal(tt_(x).data.data, lx.data.data) && tt_(x).shape == lx.shape
		ok &&= labels != nil && len(labels.data) == len(llab) && fut != nil && _bits_equal(fut.data, lfut)
		for v, i in llab {ok &&= labels.data[i] == i64(v)}
		check(&ok, c.wotan_ml_finance_deeplob_norm_fit(x, &mean, &sd), "norm fit")
		lnorm := mlf.deeplob_norm_fit(lx)
		ok &&= _bits_equal(mean.data, lnorm.mean) && _bits_equal(sd.data, lnorm.std)
		check(&ok, c.wotan_ml_finance_deeplob_norm_apply(x, raw_data(mean.data), i64(len(mean.data)), raw_data(sd.data), i64(len(sd.data))), "norm apply")
		mlf.deeplob_norm_apply(lx, lnorm)
		ok &&= _bits_equal(tt_(x).data.data, lx.data.data)
		ok &&= c.wotan_ml_finance_deeplob_norm_apply(x, raw_data(mean.data), 3, raw_data(sd.data), 3) == .Invalid_Argument
		bad_x: ^c.Tensor
		bad_l: ^c.Array_I64
		bad_f: ^c.Array_F64
		ok &&= c.wotan_ml_finance_deeplob_lobster_windows(&book[0], len(book), R, L, 18, 3, 1e-5, &bad_x, &bad_l, &bad_f) == .Failed
		ok &&= c.wotan_ml_finance_deeplob_lobster_windows(&book[0], len(book) - 1, R, L, T, Hz, 1e-5, &bad_x, &bad_l, &bad_f) == .Invalid_Argument
		dl: ^c.Ml_Finance_DeepLOB
		c.wotan_set_seed(5)
		check(&ok, c.wotan_ml_finance_deeplob_new(T, L, 3, 6, 0, .LSTM, &dl), "deeplob")
		ldl: ^mlf.DeepLOB
		{
			context.random_generator = lib_seed(&state, 5)
			ldl = mlf.deeplob_new({time_steps = T, price_levels = L, num_classes = 3, hidden_dim = 6, seq_backend = .LSTM})
		}
		c.wotan_ml_finance_deeplob_eval(dl)
		mlf.deeplob_eval(ldl)
		logits, lg2: ^c.Tensor
		check(&ok, c.wotan_ml_finance_deeplob_forward(dl, x, &logits), "deeplob forward")
		ll := mlf.deeplob_forward(ldl, lx)
		ok &&= logits != nil && _bits_equal(tt_(logits).data.data, ll.data.data) && tt_(logits).data.rows == 11 && tt_(logits).data.cols == 3
		c.wotan_tensor_free_graph(&logits, 1)
		wt.tensor_free_graph(ll)
		// one training step in training mode (dropout draws from the seed)
		{
			adam: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
			check(&ok, c.wotan_ml_finance_deeplob_add_to_adam(dl, adam), "deeplob adam")
			ladam := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
			mlf.deeplob_add_to_adam(ldl, &ladam)
			c.wotan_ml_finance_deeplob_train(dl)
			mlf.deeplob_train(ldl)
			zd: [11 * 3]f64
			z: ^c.Tensor
			c.wotan_tensor_new(&zd[0], len(zd), 11, 3, 0, &z)
			c.wotan_set_seed(9)
			loss: ^c.Tensor
			check(&ok, c.wotan_ml_finance_deeplob_forward(dl, x, &logits), "deeplob train forward")
			c.wotan_tensor_mse_loss(logits, z, &loss)
			c.wotan_nn_adam_zero_grad(adam)
			c.wotan_tensor_backward(loss)
			c.wotan_nn_adam_step(adam)
			c.wotan_set_seed(0)
			cl := tt_(loss).data.data[0]
			c.wotan_tensor_free_graph(&loss, 1)
			{
				context.random_generator = lib_seed(&state, 9)
				lo := mlf.deeplob_forward(ldl, lx)
				lloss := wt.tensor_mse_loss(lo, tt_(z))
				nn.adam_zero_grad(&ladam)
				wt.tensor_backward(lloss)
				nn.adam_step(&ladam)
				ok &&= cl == lloss.data.data[0]
				wt.tensor_free_graph(lloss)
			}
			c.wotan_ml_finance_deeplob_eval(dl)
			mlf.deeplob_eval(ldl)
			check(&ok, c.wotan_ml_finance_deeplob_forward(dl, x, &logits), "deeplob forward after the step")
			ll = mlf.deeplob_forward(ldl, lx)
			ok &&= logits != nil && _bits_equal(tt_(logits).data.data, ll.data.data)
			c.wotan_tensor_free_graph(&logits, 1)
			wt.tensor_free_graph(ll)
			c.wotan_tensor_free(z)
			c.wotan_nn_adam_free(adam)
			nn.adam_free(&ladam)
		}
		// the inception block on its own
		{
			xd: [2 * 32 * 3 * 2]f64
			for &v, i in xd {v = math.sin(f64(i) * 0.37)}
			xi, yi: ^c.Tensor
			c.wotan_tensor_new_4d(&xd[0], len(xd), 2, 32, 3, 2, 0, &xi)
			check(&ok, c.wotan_ml_finance_inception_block_forward(c.wotan_ml_finance_deeplob_get_inception(dl), xi, &yi), "inception")
			ly := mlf.inception_block_forward(&ldl.inception, tt_(xi))
			ok &&= yi != nil && _bits_equal(tt_(yi).data.data, ly.data.data) && tt_(yi).shape == [4]int{2, 32, 3, 2}
			c.wotan_tensor_free_graph(&yi, 1)
			wt.tensor_free_graph(ly)
			ok &&= c.wotan_ml_finance_inception_block_forward(c.wotan_ml_finance_deeplob_get_inception(dl), x, &yi) == .Invalid_Argument
			c.wotan_tensor_free(xi)
		}
		// refusals: 1 time step, dropout 1, a backend out of range, the wrong
		// number of levels, Mamba with batch * (T / 2) = 1
		bad_dl, mamba: ^c.Ml_Finance_DeepLOB
		ok &&= c.wotan_ml_finance_deeplob_new(1, L, 3, 6, 0, .LSTM, &bad_dl) == .Invalid_Argument
		ok &&= c.wotan_ml_finance_deeplob_new(T, L, 3, 6, 1, .LSTM, &bad_dl) == .Invalid_Argument
		ok &&= c.wotan_ml_finance_deeplob_new(T, L, 3, 6, 0, c.Nn_Seq_Backend(7), &bad_dl) == .Invalid_Argument
		{
			wd: [2 * 3 * 4 * 6]f64
			w6, w1: ^c.Tensor
			c.wotan_tensor_new_4d(&wd[0], len(wd), 2, 3, 4, 6, 0, &w6)
			c.wotan_tensor_new_4d(&wd[0], 3 * 3 * 4, 1, 3, 3, 4, 0, &w1)
			y: ^c.Tensor
			ok &&= c.wotan_ml_finance_deeplob_forward(dl, w6, &y) == .Invalid_Argument
			check(&ok, c.wotan_ml_finance_deeplob_new(T, L, 3, 6, 0, .Mamba, &mamba), "mamba deeplob")
			ok &&= c.wotan_ml_finance_deeplob_forward(mamba, w1, &y) == .Invalid_Argument
			c.wotan_tensor_free(w6)
			c.wotan_tensor_free(w1)
			c.wotan_ml_finance_deeplob_free(mamba)
		}
		c.wotan_ml_finance_deeplob_free(dl)
		mlf.deeplob_free(ldl)
		c.wotan_tensor_free(x)
		c.wotan_array_i64_free(labels)
		c.wotan_array_f64_free(fut)
		c.wotan_array_f64_free(mean)
		c.wotan_array_f64_free(sd)
		wt.tensor_free(lx)
		delete(llab)
		delete(lfut)
		mlf.deeplob_norm_free(&lnorm)

		// --- N-BEATS and PatchTST: forwards, training steps and predictions
		series: [40]f64
		for &v, i in series {v = 10 + math.sin(f64(i) * 0.5) + 0.05 * f64(i)}
		{
			IN, H, B :: 6, 2, 5
			xd: [B * IN]f64
			yd: [B * H]f64
			for b in 0 ..< B {
				copy(xd[b * IN:][:IN], series[b * 3:][:IN])
				copy(yd[b * H:][:H], series[b * 3 + IN:][:H])
			}
			xb, yb, ybad, f: ^c.Tensor
			c.wotan_tensor_new(&xd[0], len(xd), B, IN, 0, &xb)
			c.wotan_tensor_new(&yd[0], len(yd), B, H, 0, &yb)
			c.wotan_tensor_new(&yd[0], len(yd) - H, B - 1, H, 0, &ybad)
			for interp in 0 ..= 1 {
				nb: ^c.Ml_Finance_NBeats
				c.wotan_set_seed(11)
				check(&ok, c.wotan_ml_finance_nbeats_new(IN, H, i32(interp), 2, 2, 8, 8, 2, 1, 1, &nb), "nbeats")
				lnb: ^mlf.NBeats
				{
					context.random_generator = lib_seed(&state, 11)
					lnb = mlf.nbeats_new({input_size = IN, horizon = H, interpretable = interp == 1, blocks = 2, layers = 2, layer_size = 8, seasonality_layer_size = 8, degree = 2, harmonics = 1, relative = true})
				}
				check(&ok, c.wotan_ml_finance_nbeats_forward(nb, xb, &f), "nbeats forward")
				lf := mlf.nbeats_forward(lnb, tt_(xb), context.allocator)
				ok &&= f != nil && _bits_equal(tt_(f).data.data, lf.data.data)
				c.wotan_tensor_free_graph(&f, 1)
				wt.tensor_free_graph(lf)
				ps: ^c.Tensor_List
				check(&ok, c.wotan_ml_finance_nbeats_parameters(nb, &ps), "nbeats parameters")
				lps := mlf.nbeats_parameters(lnb)
				ok &&= c.wotan_tensor_list_count(ps) == i64(len(lps))
				adam: ^c.Nn_Adam
				c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
				for i in 0 ..< c.wotan_tensor_list_count(ps) {c.wotan_nn_adam_add_param(adam, c.wotan_tensor_list_get(ps, i), 0)}
				ladam := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
				for p in lps {nn.adam_add_param(&ladam, p)}
				for _ in 0 ..< 3 {
					cl: f64
					check(&ok, c.wotan_ml_finance_nbeats_train_step(nb, xb, yb, adam, &cl), "nbeats step")
					ok &&= cl == mlf.nbeats_train_step(lnb, tt_(xb), tt_(yb), &ladam)
				}
				pr: ^c.Array_F64
				check(&ok, c.wotan_ml_finance_nbeats_predict(nb, xb, &pr), "nbeats predict")
				lpr := mlf.nbeats_predict(lnb, tt_(xb))
				ok &&= pr != nil && _bits_equal(pr.data, lpr)
				cl: f64
				ok &&= c.wotan_ml_finance_nbeats_train_step(nb, xb, ybad, adam, &cl) == .Invalid_Argument
				ok &&= c.wotan_ml_finance_nbeats_forward(nb, yb, &f) == .Invalid_Argument
				c.wotan_array_f64_free(pr)
				delete(lpr)
				c.wotan_tensor_list_free(ps)
				delete(lps)
				c.wotan_nn_adam_free(adam)
				nn.adam_free(&ladam)
				c.wotan_ml_finance_nbeats_free(nb)
				mlf.nbeats_free(lnb)
			}
			c.wotan_tensor_free(xb)
			c.wotan_tensor_free(yb)
			c.wotan_tensor_free(ybad)
		}
		{
			IN, H, RW :: 12, 3, 3
			xd: [RW * IN]f64
			yd: [RW * H]f64
			for r in 0 ..< RW {
				copy(xd[r * IN:][:IN], series[r * 5:][:IN])
				copy(yd[r * H:][:H], series[r * 5 + IN:][:H])
			}
			ch := [RW]i64{0, 1, 1}
			lch := []int{0, 1, 1}
			xb, yb, f, loss: ^c.Tensor
			c.wotan_tensor_new(&xd[0], len(xd), RW, IN, 0, &xb)
			c.wotan_tensor_new(&yd[0], len(yd), RW, H, 0, &yb)
			pt: ^c.Ml_Finance_PatchTST
			c.wotan_set_seed(13)
			check(&ok, c.wotan_ml_finance_patchtst_new(IN, H, 4, 2, 8, 2, 16, 1, 2, 1, &pt), "patchtst")
			lpt: ^mlf.PatchTST
			{
				context.random_generator = lib_seed(&state, 13)
				lpt = mlf.patchtst_new({input_size = IN, horizon = H, patch_len = 4, stride = 2, d_model = 8, n_heads = 2, d_ff = 16, n_layers = 1, channels = 2, revin = true})
			}
			check(&ok, c.wotan_ml_finance_patchtst_forward(pt, xb, &ch[0], RW, &f), "patchtst forward")
			lf := mlf.patchtst_forward(lpt, tt_(xb), lch, context.allocator)
			ok &&= f != nil && _bits_equal(tt_(f).data.data, lf.data.data) && tt_(f).shape == [4]int{RW, H, 1, 1}
			c.wotan_tensor_free_graph(&f, 1)
			wt.tensor_free_graph(lf)
			check(&ok, c.wotan_ml_finance_patchtst_loss(pt, xb, yb, nil, 0, &loss), "patchtst loss")
			lloss := mlf.patchtst_loss(lpt, tt_(xb), tt_(yb), nil, context.allocator)
			ok &&= loss != nil && tt_(loss).data.data[0] == lloss.data.data[0]
			c.wotan_tensor_free_graph(&loss, 1)
			wt.tensor_free_graph(lloss)
			ps: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_patchtst_parameters(pt, &ps), "patchtst parameters")
			lps := mlf.patchtst_parameters(lpt)
			ok &&= c.wotan_tensor_list_count(ps) == i64(len(lps))
			adam: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
			for i in 0 ..< c.wotan_tensor_list_count(ps) {c.wotan_nn_adam_add_param(adam, c.wotan_tensor_list_get(ps, i), 0)}
			ladam := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
			for p in lps {nn.adam_add_param(&ladam, p)}
			for _ in 0 ..< 3 {
				cl: f64
				check(&ok, c.wotan_ml_finance_patchtst_train_step(pt, xb, yb, &ch[0], RW, adam, &cl), "patchtst step")
				ok &&= cl == mlf.patchtst_train_step(lpt, tt_(xb), tt_(yb), lch, &ladam)
			}
			// after training the channels' RevIN parameters differ
			check(&ok, c.wotan_ml_finance_patchtst_forward(pt, xb, &ch[0], RW, &f), "patchtst forward after training")
			lf = mlf.patchtst_forward(lpt, tt_(xb), lch, context.allocator)
			ok &&= f != nil && _bits_equal(tt_(f).data.data, lf.data.data)
			c.wotan_tensor_free_graph(&f, 1)
			wt.tensor_free_graph(lf)
			pr: ^c.Array_F64
			check(&ok, c.wotan_ml_finance_patchtst_predict(pt, xb, &ch[0], RW, &pr), "patchtst predict")
			lpr := mlf.patchtst_predict(lpt, tt_(xb), lch)
			ok &&= pr != nil && _bits_equal(pr.data, lpr)
			// refusals: channel 2 of 2, two channels for three rows, y of the wrong size
			bad := [RW]i64{0, 2, 1}
			ok &&= c.wotan_ml_finance_patchtst_forward(pt, xb, &bad[0], RW, &f) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_patchtst_forward(pt, xb, &ch[0], 2, &f) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_patchtst_loss(pt, xb, xb, nil, 0, &loss) == .Invalid_Argument
			c.wotan_array_f64_free(pr)
			delete(lpr)
			c.wotan_tensor_list_free(ps)
			delete(lps)
			c.wotan_nn_adam_free(adam)
			nn.adam_free(&ladam)
			c.wotan_ml_finance_patchtst_free(pt)
			mlf.patchtst_free(lpt)
			c.wotan_tensor_free(xb)
			c.wotan_tensor_free(yb)
		}

		// --- PPO on the trading environment: one episode, a minibatch loss and an update
		{
			prices: [30]f64
			vols: [30]f64
			for i in 0 ..< 30 {
				prices[i] = 100 + 5 * math.sin(f64(i) * 0.4) + 0.3 * f64(i)
				vols[i] = 1000 + 50 * f64(i % 4)
			}
			W :: 4
			OD :: 2 * W
			te: ^c.Ml_Finance_Trading_Env
			check(&ok, c.wotan_ml_finance_trading_env_new(&prices[0], 30, &vols[0], 30, nil, 0, 0, W, 0.001, 10, &te), "trading env")
			ok &&= c.wotan_ml_finance_trading_env_get_obs_dim(te) == OD
			lte := mlf.new_trading_env(prices[:], vols[:], nil, 0, W, 0.001, 10)
			c.wotan_set_seed(21)
			pa: ^c.Ml_Finance_PPOAgent
			check(&ok, c.wotan_ml_finance_new_ppo_agent(OD, 3, 8, 0.99, 0.95, 0.2, 0.5, 0.01, 1e-3, &pa), "ppo agent")
			buf := c.wotan_ml_finance_ppoagent_get_buffer(pa)
			obs, lobs: [OD]f64
			check(&ok, c.wotan_ml_finance_trading_env_reset(te, &obs[0], OD), "reset")
			cact := make([dynamic]i64, context.temp_allocator)
			crew := make([dynamic]f64, context.temp_allocator)
			for _ in 0 ..< 12 { 	// stops inside the episode: the update bootstraps
				st: ^c.Tensor
				c.wotan_tensor_new(&obs[0], OD, 1, OD, 0, &st)
				a: i64
				lp, v, r: f64
				done: i32
				check(&ok, c.wotan_ml_finance_ppo_agent_select_action(pa, st, &a, &lp, &v), "select")
				check(&ok, c.wotan_ml_finance_trading_env_step(te, a, &obs[0], OD, &r, &done), "step")
				check(&ok, c.wotan_ml_finance_rollout_buffer_add(buf, st, a, lp, r, v, done), "add")
				c.wotan_tensor_free(st)
				append(&cact, a)
				append(&crew, r)
				if done != 0 {break}
			}
			cvals := slice.clone(buf.value.values[:buf.value.size], context.temp_allocator)
			// a minibatch loss inside a graph scope, then the update
			adv := make([]f64, len(cact), context.temp_allocator)
			ret := make([]f64, len(cact), context.temp_allocator)
			for i in 0 ..< len(adv) {adv[i], ret[i] = math.sin(f64(i)), 0.1 * f64(i)}
			rows := [3]i64{0, 2, 3}
			scope := c.wotan_tensor_scope_new()
			mloss: ^c.Tensor
			cobj: f64
			cst: c.Ml_Finance_PPO_Update_Stats
			ok &&= c.wotan_ml_finance_ppo_minibatch_loss(pa, &rows[0], 3, raw_data(adv), i64(len(adv)), raw_data(ret), i64(len(ret)), &mloss, &cobj, &cst) == .Invalid_Argument // no scope
			c.wotan_tensor_scope_begin(scope, 0)
			check(&ok, c.wotan_ml_finance_ppo_minibatch_loss(pa, &rows[0], 3, raw_data(adv), i64(len(adv)), raw_data(ret), i64(len(ret)), &mloss, &cobj, &cst), "minibatch loss")
			badrows := [1]i64{999}
			ok &&= c.wotan_ml_finance_ppo_minibatch_loss(pa, &badrows[0], 1, raw_data(adv), i64(len(adv)), raw_data(ret), i64(len(ret)), &mloss, &cobj, &cst) == .Invalid_Argument
			c.wotan_tensor_scope_end(scope)
			c.wotan_tensor_scope_free(scope)
			lastv: f64
			stl: ^c.Tensor
			c.wotan_tensor_new(&obs[0], OD, 1, OD, 0, &stl)
			check(&ok, c.wotan_ml_finance_ppo_agent_value(pa, stl, &lastv), "value")
			c.wotan_tensor_free(stl)
			cstats: c.Ml_Finance_PPO_Update_Stats
			check(&ok, c.wotan_ml_finance_ppo_agent_update(pa, 2, 8, lastv, 1, &cstats), "update")
			c.wotan_set_seed(0)
			// the library under the same seed
			{
				context.random_generator = lib_seed(&state, 21)
				la_ := mlf.new_ppo_agent(OD, 3, 8, 0.99, 0.95, 0.2, 0.5, 0.01, 1e-3)
				o := mlf.env_reset(&lte.env)
				copy(lobs[:], o.data)
				delete(o.data)
				same := true
				for i in 0 ..< len(cact) {
					stt := wt.tensor_new(la.matrix_from_flat(lobs[:], 1, OD), false)
					a, lp, v := mlf.ppo_agent_select_action(la_, stt)
					s := mlf.env_step(&lte.env, a)
					copy(lobs[:], s.observation.data)
					delete(s.observation.data)
					mlf.rollout_buffer_add(la_.buffer, stt, a, lp, s.reward, v, s.done)
					same &&= i64(a) == cact[i] && s.reward == crew[i]
				}
				same &&= _bits_equal(la_.buffer.values[:la_.buffer.size], cvals)
				lrows := []int{0, 2, 3}
				sc: wt.Graph_Scope
				wt.graph_begin(&sc)
				_, lobj, lst := mlf.ppo_minibatch_loss(la_, lrows, adv, ret)
				wt.graph_end(&sc)
				wt.graph_scope_destroy(&sc)
				same &&= lobj == cobj && lst.total_loss == cst.total_loss && i64(lst.n_updates) == cst.n_updates
				ls := wt.tensor_new(la.matrix_from_flat(lobs[:], 1, OD), false)
				llast := mlf.ppo_agent_value(la_, ls)
				wt.tensor_free(ls)
				lstats := mlf.ppo_agent_update(la_, 2, 8, llast)
				same &&= llast == lastv && lstats.policy_loss == cstats.policy_loss && lstats.value_loss == cstats.value_loss && lstats.entropy == cstats.entropy && lstats.total_loss == cstats.total_loss && i64(lstats.n_updates) == cstats.n_updates
				ok &&= same && len(cact) == 12 && c.wotan_ml_finance_rolloutbuffer_get_size(buf) == 0
				ok &&= c.wotan_ml_finance_trading_env_get_cash(te) == lte.cash && c.wotan_ml_finance_trading_env_get_inventory(te) == i64(lte.inventory)
				mlf.ppo_agent_free(la_)
			}
			// refusals: a state of the wrong size, action 3, a stored action the agent
			// does not have (the update refuses it)
			st5: ^c.Tensor
			c.wotan_tensor_new(&obs[0], 5, 1, 5, 0, &st5)
			a: i64
			lp, v, r: f64
			done: i32
			ok &&= c.wotan_ml_finance_ppo_agent_select_action(pa, st5, &a, &lp, &v) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_trading_env_step(te, 3, &obs[0], OD, &r, &done) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_trading_env_step(te, 0, &obs[0], OD - 1, &r, &done) == .Invalid_Argument
			check(&ok, c.wotan_ml_finance_rollout_buffer_add(buf, st5, 1, 0, 0, 0, 0), "add a bad state")
			ok &&= c.wotan_ml_finance_ppo_agent_update(pa, 1, 4, 0, 0, nil) == .Invalid_Argument
			c.wotan_ml_finance_rollout_buffer_clear(buf)
			c.wotan_tensor_free(st5)
			c.wotan_ml_finance_ppoagent_free(pa)
			c.wotan_ml_finance_trading_env_free(te)
			mlf.trading_env_free(lte)
		}
		// GAE and categorical draws
		{
			r := []f64{0.5, -0.2, 1.0, 0.3, 0.0, -1.0, 0.7}
			v := []f64{0.1, 0.4, -0.3, 0.2, 0.5, 0.0, -0.2}
			d := []u8{0, 0, 1, 0, 0, 1, 0}
			db := []bool{false, false, true, false, false, true, false}
			g, g2: ^c.Array_F64
			check(&ok, c.wotan_ml_finance_compute_gae(raw_data(r), 7, raw_data(v), 7, raw_data(d), 7, 0.97, 0.9, 0.9, 1, &g), "gae")
			check(&ok, c.wotan_ml_finance_compute_gae(raw_data(r), 7, raw_data(v), 7, raw_data(d), 7, 0.97, 0.9, 0, 0, &g2), "gae without bootstrap")
			lg := mlf.compute_gae(r, v, db, 0.97, 0.9, context.allocator, 0.9)
			lg2 := mlf.compute_gae(r, v, db, 0.97, 0.9, context.allocator)
			ok &&= _bits_equal(g.data, lg) && _bits_equal(g2.data, lg2)
			ok &&= c.wotan_ml_finance_compute_gae(raw_data(r), 7, raw_data(v), 6, raw_data(d), 7, 0.97, 0.9, 0, 0, &g2) == .Invalid_Argument
			c.wotan_array_f64_free(g)
			delete(lg)
			delete(lg2)
			pd := [4]f64{0.1, 0.2, 0.3, 0.4}
			probs: ^c.Tensor
			c.wotan_tensor_new(&pd[0], 4, 1, 4, 0, &probs)
			c.wotan_set_seed(3)
			idx: [20]i64
			for &k in idx {check(&ok, c.wotan_ml_finance_tensor_categorical_sample(probs, &k), "sample")}
			c.wotan_set_seed(0)
			{
				context.random_generator = lib_seed(&state, 3)
				for k in idx {ok &&= k == i64(mlf.tensor_categorical_sample(tt_(probs)))}
			}
			ok &&= c.wotan_ml_finance_tensor_categorical_log_prob(probs, 2) == math.ln(f64(0.3))
			ok &&= c.wotan_ml_finance_tensor_categorical_log_prob(probs, 4) == -math.F64_MAX
			c.wotan_tensor_free(probs)
		}
		// the multi-asset environment made from C keeps copies of its prices and actions
		{
			prices := []f64{10, 20, 10.5, 19, 11, 21, 10.8, 22, 11.2, 21.5, 11.5, 23}
			vols := []f64{1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2}
			w0 := []f64{0.5, 0.5}
			w1 := []f64{1, 0}
			acts := [2]c.Ml_Finance_ActionDef{{size_of(c.Ml_Finance_ActionDef), raw_data(w0), 2}, {size_of(c.Ml_Finance_ActionDef), raw_data(w1), 2}}
			lacts := []mlf.ActionDef{{slice.clone(w0, context.temp_allocator)}, {slice.clone(w1, context.temp_allocator)}}
			lprices := slice.clone(prices, context.temp_allocator)
			env: ^c.Ml_Finance_MultiAssetEnv
			check(&ok, c.wotan_ml_finance_new_multi_asset_env(raw_data(prices), 12, raw_data(vols), 12, nil, 0, 2, 0, 2, &acts[0], 2, 0.001, 2, 0.1, &env), "multi-asset env")
			lenv := mlf.new_multi_asset_env(lprices, vols, nil, 2, 0, 2, lacts, 0.001)
			for &p in prices {p = 1e6}
			w0[0], w1[0] = 0, 0
			od := c.wotan_ml_finance_multiassetenv_get_obs_dim(env)
			ok &&= od == i64(lenv.env.obs_dim) && c.wotan_ml_finance_multiassetenv_get_action_space(env) == 2
			ob := make([]f64, od, context.temp_allocator)
			check(&ok, c.wotan_ml_finance_multi_asset_env_reset(env, raw_data(ob), od), "multi-asset reset")
			lo := mlf.env_reset(&lenv.env)
			ok &&= _bits_equal(ob, lo.data)
			delete(lo.data)
			for a in ([]i64{1, 0, 1, 0}) {
				r: f64
				done: i32
				check(&ok, c.wotan_ml_finance_multi_asset_env_step(env, a, raw_data(ob), od, &r, &done), "multi-asset step")
				s := mlf.env_step(&lenv.env, int(a))
				ok &&= r == s.reward && _bits_equal(ob, s.observation.data) && (done != 0) == s.done
				delete(s.observation.data)
			}
			ok &&= c.wotan_ml_finance_multi_asset_env_step(env, 2, nil, 0, nil, nil) == .Invalid_Argument
			c.wotan_ml_finance_multiassetenv_free(env)
			mlf.multi_asset_env_free(lenv)
		}
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "ml_finance models from C: DeepLOB (LOBSTER windows, normalisation, inception block, forward, a training step with dropout), N-BEATS (generic and interpretable) and PatchTST (forwards, losses, training steps, predictions) and PPO on the trading environment (episode, minibatch loss, update) give the library's bits under the same seeds; GAE and categorical draws match; the multi-asset environment keeps its own copies; bad shapes and settings are refused; every node is freed")
	}
	// 30. ml_finance training from C: a deep hedger, a neural SDF, a
	// conditional autoencoder and TimeGAN's losses give the library's bits
	// under the same seeds (training steps, evaluations, graph losses inside a
	// scope); the TimeGAN scaler, the Sharpe loss and the rank IC match; bad
	// shapes, settings and losses outside a scope are refused; every node is
	// freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		lib_seed :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		state: rand.Default_Random_State
		sc := c.wotan_tensor_scope_new()
		lsc: wt.Graph_Scope
		// --- deep hedging: paths [16, 5, 2] (spot, time), a call payoff
		{
			B, S, F :: 16, 5, 2
			pd: [B * S * F]f64
			pay: [B]f64
			for b in 0 ..< B {
				spot := 100.0
				for k in 0 ..< S {
					if k > 0 {spot *= 1 + 0.03 * math.sin(f64(b * 7 + k * 3))}
					pd[b * S * F + k * F] = spot
					pd[b * S * F + k * F + 1] = f64(k) / f64(S - 1)
				}
				pay[b] = max(spot - 100, 0)
			}
			paths, payoffs, bad: ^c.Tensor
			c.wotan_tensor_new_4d(&pd[0], len(pd), B, S, F, 1, 0, &paths)
			c.wotan_tensor_new(&pay[0], B, B, 1, 0, &payoffs)
			c.wotan_tensor_new_4d(&pd[0], len(pd), B, S * F, 1, 1, 0, &bad)
			for risk in ([]c.Ml_Finance_RiskMeasure{.Variance, .CVaR}) {
				h: ^c.Ml_Finance_DeepHedger
				c.wotan_set_seed(17)
				check(&ok, c.wotan_ml_finance_deep_hedger_new(F, 8, 2, risk, 0.5, 0.001, 1, &h), "hedger")
				lh: ^mlf.DeepHedger
				{
					context.random_generator = lib_seed(&state, 17)
					lh = mlf.deep_hedger_new({state_size = F, hidden_size = 8, num_layers = 2, risk_measure = mlf.RiskMeasure(risk), cvar_alpha = 0.5, transaction_cost = 0.001, num_assets = 1})
				}
				ps: ^c.Tensor_List
				check(&ok, c.wotan_ml_finance_deep_hedger_parameters(h, &ps), "hedger parameters")
				ok &&= c.wotan_tensor_list_count(ps) == 6
				c.wotan_tensor_list_free(ps)
				adam: ^c.Nn_Adam
				c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
				check(&ok, c.wotan_ml_finance_deep_hedger_add_to_adam(h, adam), "hedger adam")
				ladam := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
				nn.sequential_add_to_adam(lh.network, &ladam)
				for i in 0 ..< 3 {
					cl: f64
					step := c.wotan_ml_finance_deep_hedger_train_step if i != 1 else c.wotan_ml_finance_deep_hedger_train_step_multi
					check(&ok, step(h, paths, payoffs, adam, &cl), "hedger step")
					ok &&= cl == mlf.deep_hedger_train_step(lh, tt_(paths), tt_(payoffs), &ladam)
				}
				pnl, spot: ^c.Array_F64
				check(&ok, c.wotan_ml_finance_deep_hedging_evaluate(h, paths, payoffs, &pnl, &spot), "hedging evaluate")
				lp, ls := mlf.deep_hedging_evaluate(lh, tt_(paths), tt_(payoffs), context.allocator)
				ok &&= pnl != nil && _bits_equal(pnl.data, lp) && spot != nil && _bits_equal(spot.data, ls)
				// the risk of the evaluated P&L as a graph loss, inside a scope
				pt: ^c.Tensor
				c.wotan_tensor_new(raw_data(pnl.data), B, B, 1, 1, &pt)
				loss: ^c.Tensor
				ok &&= c.wotan_ml_finance_compute_hedging_loss(pt, risk, 0.5, &loss) == .Invalid_Argument // no scope
				c.wotan_tensor_scope_begin(sc, 0)
				check(&ok, c.wotan_ml_finance_compute_hedging_loss(pt, risk, 0.5, &loss), "hedging loss")
				wt.graph_begin(&lsc)
				lpt := wt.tensor_new(la.matrix_from_flat(lp, B, 1, wt.graph_allocator(&lsc)), true, wt.graph_allocator(&lsc))
				lloss := mlf.compute_hedging_loss(lpt, mlf.RiskMeasure(risk), 0.5, wt.graph_allocator(&lsc))
				ok &&= loss != nil && tt_(loss).data.data[0] == lloss.data.data[0]
				c.wotan_tensor_backward(loss)
				wt.tensor_backward(lloss)
				ok &&= _bits_equal(tt_(pt).grad.data, lpt.grad.data)
				wt.graph_end(&lsc)
				c.wotan_tensor_scope_end(sc)
				ok &&= c.wotan_ml_finance_compute_hedging_loss(pt, .CVaR, 0, &loss) == .Invalid_Argument
				c.wotan_tensor_free(pt)
				// refusals: a state of another width, payoffs of another count
				cl: f64
				ok &&= c.wotan_ml_finance_deep_hedger_train_step(h, bad, payoffs, adam, &cl) == .Invalid_Argument
				ok &&= c.wotan_ml_finance_deep_hedger_train_step(h, paths, paths, adam, &cl) == .Invalid_Argument
				ok &&= c.wotan_ml_finance_deep_hedging_evaluate(h, bad, payoffs, &pnl, &spot) == .Invalid_Argument && pnl == nil
				c.wotan_array_f64_free(pnl)
				c.wotan_array_f64_free(spot)
				delete(lp)
				delete(ls)
				if risk == .CVaR {
					// a checkpoint loaded with another num_assets than its network gives
					saved: i32
					check(&ok, c.wotan_ml_finance_deep_hedger_save(h, "demo_files/capi_hedger.bin", &saved), "hedger save")
					h2: ^c.Ml_Finance_DeepHedger
					loaded: i32
					check(&ok, c.wotan_ml_finance_deep_hedger_load("demo_files/capi_hedger.bin", F, 8, 2, .CVaR, 0.5, 0.001, 2, &h2, &loaded), "hedger load")
					ok &&= saved == 1 && loaded == 1 && c.wotan_ml_finance_deep_hedger_train_step(h2, paths, payoffs, adam, &cl) == .Invalid_Argument
					c.wotan_ml_finance_deephedger_free(h2)
					// CVaR with cvar_alpha 0 is refused at the step
					h3: ^c.Ml_Finance_DeepHedger
					check(&ok, c.wotan_ml_finance_deep_hedger_new(F, 4, 1, .CVaR, 0, 0, 1, &h3), "hedger alpha 0")
					ok &&= c.wotan_ml_finance_deep_hedger_train_step(h3, paths, payoffs, adam, &cl) == .Invalid_Argument
					c.wotan_ml_finance_deephedger_free(h3)
				}
				c.wotan_nn_adam_free(adam)
				nn.adam_free(&ladam)
				c.wotan_ml_finance_deephedger_free(h)
				mlf.deep_hedger_free(lh)
			}
			c.wotan_tensor_free(paths)
			c.wotan_tensor_free(payoffs)
			c.wotan_tensor_free(bad)
		}
		// --- neural SDF: states z [12, 2], returns r [12, 3]
		{
			T, IN, N :: 12, 2, 3
			zd: [T * IN]f64
			rd: [T * N]f64
			for t in 0 ..< T {
				zd[t * IN] = math.sin(f64(t))
				zd[t * IN + 1] = math.cos(f64(t) * 0.5)
				for i in 0 ..< N {rd[t * N + i] = 1.01 + 0.04 * math.sin(f64(t * (i + 2)))}
			}
			z, r, r2, m, loss: ^c.Tensor
			c.wotan_tensor_new(&zd[0], len(zd), T, IN, 0, &z)
			c.wotan_tensor_new(&rd[0], len(rd), T, N, 0, &r)
			c.wotan_tensor_new(&rd[0], 2 * T, T, 2, 0, &r2)
			sdf: ^c.Ml_Finance_NeuralSDF
			c.wotan_set_seed(19)
			check(&ok, c.wotan_ml_finance_neural_sdf_new(IN, 6, 1, N, 0.01, 0.1, &sdf), "sdf")
			lsdf: ^mlf.NeuralSDF
			{
				context.random_generator = lib_seed(&state, 19)
				lsdf = mlf.neural_sdf_new({input_size = IN, hidden_size = 6, num_layers = 1, num_assets = N, epsilon = 0.01, variance_penalty = 0.1})
			}
			adam: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
			check(&ok, c.wotan_ml_finance_neural_sdf_add_to_adam(sdf, adam), "sdf adam")
			ladam := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
			nn.sequential_add_to_adam(lsdf.network, &ladam)
			for _ in 0 ..< 3 {
				cl: f64
				check(&ok, c.wotan_ml_finance_neural_sdf_train_step(sdf, z, r, adam, &cl), "sdf step")
				ok &&= cl == mlf.neural_sdf_train_step(lsdf, tt_(z), tt_(r), &ladam)
			}
			ser, ev: ^c.Array_F64
			check(&ok, c.wotan_ml_finance_neural_sdf_series(sdf, z, &ser), "sdf series")
			check(&ok, c.wotan_ml_finance_neural_sdf_evaluate(sdf, z, r, &ev), "sdf evaluate")
			lser := mlf.neural_sdf_series(lsdf, tt_(z), context.allocator)
			lev := mlf.neural_sdf_evaluate(lsdf, tt_(z), tt_(r), context.allocator)
			ok &&= ser != nil && _bits_equal(ser.data, lser) && ev != nil && _bits_equal(ev.data, lev)
			// the values outside a scope, the loss inside one
			check(&ok, c.wotan_ml_finance_neural_sdf_values(sdf, z, &m), "sdf values")
			lm := mlf.neural_sdf_values(lsdf, tt_(z), context.allocator)
			ok &&= m != nil && _bits_equal(tt_(m).data.data, lm.data.data) && _bits_equal(tt_(m).data.data, ser.data)
			c.wotan_tensor_free_graph(&m, 1)
			wt.tensor_free_graph(lm)
			ok &&= c.wotan_ml_finance_neural_sdf_loss(z, r, 0.1, &loss) == .Invalid_Argument
			c.wotan_tensor_scope_begin(sc, 0)
			ok &&= c.wotan_ml_finance_neural_sdf_values(sdf, z, &m) == .Ok
			check(&ok, c.wotan_ml_finance_neural_sdf_loss(m, r, 0.1, &loss), "sdf loss")
			wt.graph_begin(&lsc)
			lloss := mlf.neural_sdf_loss(mlf.neural_sdf_values(lsdf, tt_(z), wt.graph_allocator(&lsc)), tt_(r), 0.1, wt.graph_allocator(&lsc))
			ok &&= loss != nil && tt_(loss).data.data[0] == lloss.data.data[0]
			rs: ^c.Tensor
			c.wotan_tensor_new(&rd[0], 6 * N, 6, N, 0, &rs)
			ok &&= c.wotan_ml_finance_neural_sdf_loss(m, rs, 0.1, &loss) == .Invalid_Argument // r of other rows
			c.wotan_tensor_free(rs)
			ok &&= c.wotan_ml_finance_neural_sdf_loss(r, r, 0.1, &loss) == .Invalid_Argument // m of 3 columns
			wt.graph_end(&lsc)
			c.wotan_tensor_scope_end(sc)
			cl: f64
			ok &&= c.wotan_ml_finance_neural_sdf_train_step(sdf, z, r2, adam, &cl) == .Invalid_Argument // not num_assets
			ok &&= c.wotan_ml_finance_neural_sdf_series(sdf, r, &ser) == .Invalid_Argument && ser == nil
			ps: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_neural_sdf_parameters(sdf, &ps), "sdf parameters")
			ok &&= c.wotan_tensor_list_count(ps) == 4
			c.wotan_tensor_list_free(ps)
			c.wotan_array_f64_free(ev)
			delete(lser)
			delete(lev)
			c.wotan_nn_adam_free(adam)
			nn.adam_free(&ladam)
			c.wotan_ml_finance_neuralsdf_free(sdf)
			mlf.neural_sdf_free(lsdf)
			c.wotan_tensor_free(z)
			c.wotan_tensor_free(r)
			c.wotan_tensor_free(r2)
		}
		// --- conditional autoencoder: 4 dates x 6 stocks, 3 characteristics
		{
			n, L :: 24, 3
			X: [n * L]f64
			y: [n]f64
			times: [n]i64
			ltimes: [n]int
			for i in 0 ..< n {
				times[i], ltimes[i] = i64(i / 6), i / 6
				for k in 0 ..< L {X[i * L + k] = math.sin(f64(i * (k + 1)) * 0.9 + f64(k))}
				y[i] = 0.02 * X[i * L] - 0.01 * X[i * L + 2] + 0.005 * math.cos(f64(i))
			}
			hidden := [1]i64{4}
			cfg := c.Ml_Finance_CAConfig{size_of(c.Ml_Finance_CAConfig), L, 2, &hidden[0], 1, 0.001}
			m: ^c.Ml_Finance_ConditionalAutoencoder
			c.wotan_set_seed(23)
			check(&ok, c.wotan_ml_finance_ca_new(&cfg, &m), "ca")
			lm: ^mlf.ConditionalAutoencoder
			{
				context.random_generator = lib_seed(&state, 23)
				lm = mlf.ca_new({n_chars = L, n_factors = 2, hidden = []int{4}, l1 = 0.001})
			}
			p: ^c.Ml_Finance_CAPanel
			check(&ok, c.wotan_ml_finance_ca_panel_new(&X[0], n, L, &y[0], n, &times[0], n, &p), "ca panel")
			lX := la.matrix_from_flat(X[:], n, L)
			lp := mlf.ca_panel_new(&lX, y[:], ltimes[:])
			la.matrix_free(&lX)
			adam: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
			check(&ok, c.wotan_ml_finance_ca_add_to_adam(m, adam), "ca adam")
			ladam := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
			lps := mlf.ca_parameters(lm)
			for q in lps {nn.adam_add_param(&ladam, q)}
			ps: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_ca_parameters(m, &ps), "ca parameters")
			ok &&= c.wotan_tensor_list_count(ps) == i64(len(lps)) && len(lps) == 6
			for q, i in lps {ok &&= tt_(c.wotan_tensor_list_get(ps, i64(i))).data.rows == q.data.rows}
			c.wotan_tensor_list_free(ps)
			delete(lps)
			for _ in 0 ..< 3 {
				cl: f64
				check(&ok, c.wotan_ml_finance_ca_train_step(m, p, adam, &cl), "ca step")
				ok &&= cl == mlf.ca_train_step(lm, &lp, &ladam)
			}
			lam := [2]f64{0.01, -0.02}
			for with_lambda in 0 ..= 1 {
				f: ^c.Tensor
				check(&ok, c.wotan_ml_finance_ca_fitted(m, p, &lam[0] if with_lambda == 1 else nil, i64(2 * with_lambda), &f), "ca fitted")
				lf := mlf.ca_fitted(lm, &lp, context.allocator, lam[:] if with_lambda == 1 else nil)
				ok &&= f != nil && _bits_equal(tt_(f).data.data, lf.data.data) && tt_(f).data.rows == n
				c.wotan_tensor_free_graph(&f, 1)
				wt.tensor_free_graph(lf)
			}
			f: ^c.Tensor
			ok &&= c.wotan_ml_finance_ca_fitted(m, p, &lam[0], 1, &f) == .Invalid_Argument && f == nil
			ok &&= c.wotan_ml_finance_ca_fitted(m, p, nil, 2, &f) == .Invalid_Argument
			c.wotan_nn_adam_free(adam)
			nn.adam_free(&ladam)
			c.wotan_ml_finance_capanel_free(p)
			mlf.ca_panel_free(&lp)
			c.wotan_ml_finance_conditionalautoencoder_free(m)
			mlf.ca_free(lm)
		}
		// --- TimeGAN: losses of x [3, 4, 2] and noise z [3, 4, 3] inside a scope
		{
			B, T, F, LAT :: 3, 4, 2, 3
			xd: [B * T * F]f64
			zd: [B * T * LAT]f64
			for &v, i in xd {v = 0.5 + 0.4 * math.sin(f64(i) * 1.3)}
			for &v, i in zd {v = 0.5 + 0.5 * math.cos(f64(i) * 0.7)}
			x, z, zbad, g, ls, d, sl, ml: ^c.Tensor
			c.wotan_tensor_new_4d(&xd[0], len(xd), B, T, F, 1, 0, &x)
			c.wotan_tensor_new_4d(&zd[0], len(zd), B, T, LAT, 1, 0, &z)
			c.wotan_tensor_new_4d(&zd[0], B * T * F, B, T, F, 1, 0, &zbad)
			tg: ^c.Ml_Finance_TimeGAN
			c.wotan_set_seed(29)
			check(&ok, c.wotan_ml_finance_new_timegan(T, F, LAT, 5, 1e-3, &tg), "timegan")
			ltg: ^mlf.TimeGAN
			{
				context.random_generator = lib_seed(&state, 29)
				ltg = mlf.new_timegan(T, F, LAT, 5, 1e-3)
			}
			ok &&= c.wotan_ml_finance_timegan_discriminator_loss(tg, x, z, &d) == .Invalid_Argument // no scope
			c.wotan_tensor_scope_begin(sc, 0)
			check(&ok, c.wotan_ml_finance_timegan_generator_loss(tg, x, z, &g, &ls), "generator loss")
			check(&ok, c.wotan_ml_finance_timegan_discriminator_loss(tg, x, z, &d), "discriminator loss")
			ok &&= c.wotan_ml_finance_timegan_supervised_loss(z, x, B, &sl) == .Invalid_Argument && sl == nil // x of another size
			check(&ok, c.wotan_ml_finance_timegan_supervised_loss(z, z, B, &sl), "supervised loss")
			check(&ok, c.wotan_ml_finance_timegan_moment_loss(zbad, x, B, &ml), "moment loss")
			wt.graph_begin(&lsc)
			lal := wt.graph_allocator(&lsc)
			lg, lls := mlf.timegan_generator_loss(ltg, tt_(x), tt_(z), lal)
			ld := mlf.timegan_discriminator_loss(ltg, tt_(x), tt_(z), lal)
			lsl := mlf.timegan_supervised_loss(tt_(z), tt_(z), B)
			lml := mlf.timegan_moment_loss(tt_(zbad), tt_(x), B, lal)
			ok &&= g != nil && tt_(g).data.data[0] == lg.data.data[0] && tt_(ls).data.data[0] == lls.data.data[0]
			ok &&= d != nil && tt_(d).data.data[0] == ld.data.data[0]
			ok &&= sl != nil && tt_(sl).data.data[0] == lsl.data.data[0] && ml != nil && tt_(ml).data.data[0] == lml.data.data[0]
			ok &&= c.wotan_ml_finance_timegan_generator_loss(tg, x, zbad, &g, &ls) == .Invalid_Argument && g == nil && ls == nil
			ok &&= c.wotan_ml_finance_timegan_discriminator_loss(tg, z, z, &d) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_timegan_supervised_loss(z, z, 5, &sl) == .Invalid_Argument // 36 values are not 5 * T * 3
			ok &&= c.wotan_ml_finance_timegan_moment_loss(z, x, B, &ml) == .Invalid_Argument
			wt.graph_end(&lsc)
			c.wotan_tensor_scope_end(sc)
			emb: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_timegan_parameters(tg, .Discriminator, &emb), "timegan parameters")
			lps := nn.sequential_parameters(ltg.discriminator)
			ok &&= c.wotan_tensor_list_count(emb) == i64(len(lps)) && len(lps) > 2
			for q, i in lps {ok &&= c.wotan_tensor_list_count(emb) == i64(len(lps)) && tt_(c.wotan_tensor_list_get(emb, i64(i))).data.cols == q.data.cols && _bits_equal(tt_(c.wotan_tensor_list_get(emb, i64(i))).data.data, q.data.data)}
			c.wotan_tensor_list_free(emb)
			ok &&= c.wotan_ml_finance_timegan_parameters(tg, c.Ml_Finance_TimeGAN_Network(7), &emb) == .Invalid_Argument && emb == nil
			delete(lps)
			c.wotan_ml_finance_timegan_free(tg)
			mlf.timegan_free(ltg)
			c.wotan_tensor_free(x)
			c.wotan_tensor_free(z)
			c.wotan_tensor_free(zbad)
			// the scaler: fit, scale and back
			data := []f64{1, 10, 3, 30, 2, 20, 5, 15}
			ldata := slice.clone(data, context.temp_allocator)
			lo, span: ^c.Array_F64
			check(&ok, c.wotan_ml_finance_timegan_scaler_fit(raw_data(data), 8, 2, &lo, &span), "scaler fit")
			lsc2 := mlf.timegan_scaler_fit(ldata, 2, context.allocator)
			ok &&= _bits_equal(lo.data, lsc2.lo) && _bits_equal(span.data, lsc2.span)
			check(&ok, c.wotan_ml_finance_timegan_scale(raw_data(data), 8, raw_data(lo.data), 2, raw_data(span.data), 2), "scale")
			mlf.timegan_scale(ldata, lsc2)
			ok &&= _bits_equal(data, ldata)
			check(&ok, c.wotan_ml_finance_timegan_unscale(raw_data(data), 8, raw_data(lo.data), 2, raw_data(span.data), 2), "unscale")
			mlf.timegan_unscale(ldata, lsc2)
			ok &&= _bits_equal(data, ldata) && math.abs(data[3] - 30) < 1e-12
			ok &&= c.wotan_ml_finance_timegan_scale(raw_data(data), 7, raw_data(lo.data), 2, raw_data(span.data), 2) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_timegan_scaler_fit(raw_data(data), 7, 2, &lo, &span) == .Invalid_Argument && lo == nil
			mlf.timegan_scaler_free(&lsc2, context.allocator)
		}
		// --- Sharpe loss and the cross-sectional rank IC
		{
			rv := []f64{0.01, -0.02, 0.03, 0.015, -0.005, 0.02}
			rt, sl: ^c.Tensor
			c.wotan_tensor_new(raw_data(rv), 6, 6, 1, 1, &rt)
			check(&ok, c.wotan_ml_finance_sharpe_loss(rt, 0.001, &sl), "sharpe loss")
			lrt := wt.tensor_new(la.matrix_from_flat(rv, 6, 1), true)
			lsl := wt.tensor_sharpe_loss(lrt, 0.001)
			ok &&= sl != nil && tt_(sl).data.data[0] == lsl.data.data[0]
			c.wotan_tensor_free_graph(&sl, 1)
			wt.tensor_free_graph(lsl)
			wt.tensor_free(lrt)
			c.wotan_tensor_free(rt)
			P, A :: 5, 4
			pd, td: [P * A]f64
			for i in 0 ..< P * A {
				pd[i] = math.sin(f64(i) * 1.7)
				td[i] = pd[i] + 0.8 * math.cos(f64(i) * 2.3)
			}
			pr, tr: ^c.Tensor
			c.wotan_tensor_new_4d(&pd[0], P * A, P, A, 1, 1, 0, &pr)
			c.wotan_tensor_new_4d(&td[0], P * A, P, A, 1, 1, 0, &tr)
			ic: c.Ml_Finance_RankICResult
			check(&ok, c.wotan_ml_finance_cross_sectional_rank_ic(pr, tr, &ic), "rank ic")
			lic := mlf.cross_sectional_rank_ic(tt_(pr), tt_(tr), context.allocator)
			ok &&= ic.mean_ic == lic.mean_ic && ic.std_ic == lic.std_ic && ic.icir == lic.icir && ic.positive_ic_ratio == lic.positive_ic_ratio && ic.num_periods == i64(lic.num_periods) && ic.num_periods == P
			flat: ^c.Tensor
			c.wotan_tensor_new(&pd[0], P * A, A, P, 0, &flat)
			ok &&= c.wotan_ml_finance_cross_sectional_rank_ic(pr, flat, &ic) == .Invalid_Argument
			c.wotan_tensor_free(pr)
			c.wotan_tensor_free(tr)
			c.wotan_tensor_free(flat)
		}
		c.wotan_tensor_scope_free(sc)
		wt.graph_scope_destroy(&lsc)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "ml_finance training from C: a deep hedger (variance and CVaR), a neural SDF, a conditional autoencoder and TimeGAN's losses give the library's bits under the same seeds (training steps, evaluations, graph losses and their gradients inside a scope); the TimeGAN scaler, the Sharpe loss and the rank IC match; bad shapes, settings, a mismatched checkpoint and losses outside a scope are refused; every node is freed")
	}
	// 31. the remaining ml_finance models from C: CQL (forward, datasets,
	// loss), deep BSDE (forward and loss), the deep Heston calibrator (its
	// dataset and forward), the three volatility forecasters, the
	// probabilistic forecaster (Gaussian, Student-t, quantiles) and the
	// sentiment analyzer give the library's bits under the same seeds; bad
	// shapes and settings are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		lib_seed :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		vals :: proc(x: ^c.Tensor) -> []f64 {return tt_(x).data.data if x != nil else nil}
		state: rand.Default_Random_State
		sc := c.wotan_tensor_scope_new()
		lsc: wt.Graph_Scope
		// --- CQL: a generated dataset, the network and its loss
		{
			c.wotan_set_seed(41)
			st, rw, ns, dn: ^c.Tensor
			acts: ^c.Array_I64
			closes: ^c.Array_F64
			check(&ok, c.wotan_ml_finance_generate_trading_dataset(30, 0.3, &st, &acts, &rw, &ns, &dn, &closes), "trading dataset")
			lst, lrw, lns, ldn: ^wt.Tensor
			lacts: []int
			lcl: []f64
			{
				context.random_generator = lib_seed(&state, 41)
				lst, lacts, lrw, lns, ldn, lcl = mlf.generate_trading_dataset(30, context.allocator, 0.3)
			}
			ok &&= _bits_equal(closes.data, lcl) && _bits_equal(vals(st), lst.data.data) && _bits_equal(vals(rw), lrw.data.data) && _bits_equal(vals(ns), lns.data.data) && _bits_equal(vals(dn), ldn.data.data)
			for a, i in lacts {ok &&= acts.data[i] == i64(a)}
			// the dataset again from the closes and actions
			s2, r2, n2, d2: ^c.Tensor
			check(&ok, c.wotan_ml_finance_cql_trading_dataset(raw_data(closes.data), i64(len(closes.data)), raw_data(acts.data), i64(len(acts.data)), 0.001, &s2, &r2, &n2, &d2), "cql dataset")
			ok &&= _bits_equal(vals(s2), vals(st)) && _bits_equal(vals(r2), vals(rw))
			b1, b2, b3, b4: ^c.Tensor
			ok &&= c.wotan_ml_finance_cql_trading_dataset(raw_data(closes.data), i64(len(closes.data)) - 1, raw_data(acts.data), i64(len(acts.data)), 0.001, &b1, &b2, &b3, &b4) == .Invalid_Argument && b1 == nil
			sv: [4]f64
			check(&ok, c.wotan_ml_finance_cql_trading_state(raw_data(closes.data), i64(len(closes.data)), 5, 1, &sv[0], 4), "cql state")
			ls := mlf.cql_trading_state(lcl, 5, 1)
			ok &&= _bits_equal(sv[:], ls[:]) && c.wotan_ml_finance_cql_trading_state(raw_data(closes.data), i64(len(closes.data)), 2, 1, &sv[0], 4) == .Invalid_Argument
			net, tgt: ^c.Ml_Finance_CQLNetwork
			c.wotan_set_seed(43)
			check(&ok, c.wotan_ml_finance_cql_network_new(4, 3, 8, 0.99, 0.5, 0.01, &net), "cql net")
			check(&ok, c.wotan_ml_finance_cql_network_new(4, 3, 8, 0.99, 0.5, 0.01, &tgt), "cql target")
			lcfg := mlf.CQLConfig{state_dim = 4, num_actions = 3, hidden_dim = 8, gamma = 0.99, alpha = 0.5, tau = 0.01}
			lnet, ltgt: mlf.CQLNetwork
			{
				context.random_generator = lib_seed(&state, 43)
				lnet = mlf.cql_network_new(lcfg)
				ltgt = mlf.cql_network_new(lcfg)
			}
			q: ^c.Tensor
			ok &&= c.wotan_ml_finance_cql_network_forward(net, rw, &q) == .Invalid_Argument // [30, 1] states
			check(&ok, c.wotan_ml_finance_cql_network_forward(net, st, &q), "cql forward")
			lq := mlf.cql_network_forward(&lnet, lst)
			ok &&= q != nil && _bits_equal(vals(q), lq.data.data)
			c.wotan_tensor_free_graph(&q, 1)
			wt.tensor_free_graph(lq)
			loss: ^c.Tensor
			td, reg: f64
			ok &&= c.wotan_ml_finance_cql_loss(st, raw_data(acts.data), 30, rw, st, dn, 0.99, 0.5, &loss, &td, &reg) == .Invalid_Argument // 4 columns, no scope
			c.wotan_tensor_scope_begin(sc, 0)
			nq: ^c.Tensor
			check(&ok, c.wotan_ml_finance_cql_network_forward(net, st, &q), "cql forward")
			check(&ok, c.wotan_ml_finance_cql_network_forward(tgt, ns, &nq), "cql target forward")
			ok &&= c.wotan_ml_finance_cql_loss(q, raw_data(acts.data), 30, rw, nq, dn, 0.99, 0.5, &loss, &td, &reg) == .Ok
			c.wotan_tensor_backward(loss)
			wt.graph_begin(&lsc)
			lloss, ltd, lreg := mlf.cql_loss(mlf.cql_network_forward(&lnet, lst), lacts, lrw, mlf.cql_network_forward(&ltgt, lns), ldn, lcfg, context.allocator)
			wt.tensor_backward(lloss)
			ok &&= loss != nil && vals(loss)[0] == lloss.data.data[0] && td == ltd && reg == lreg
			ok &&= _bits_equal(lnet.fc1.weights.grad.data, net.value.fc1.weights.grad.data)
			bad_acts := slice.clone(acts.data, context.temp_allocator)
			bad_acts[3] = 3
			ok &&= c.wotan_ml_finance_cql_loss(q, raw_data(bad_acts), 30, rw, nq, dn, 0.99, 0.5, &loss, nil, nil) == .Invalid_Argument
			wt.graph_end(&lsc)
			c.wotan_tensor_scope_end(sc)
			for x in ([]^c.Tensor{st, rw, ns, dn, s2, r2, n2, d2}) {c.wotan_tensor_free(x)}
			for x in ([]^wt.Tensor{lst, lrw, lns, ldn}) {wt.tensor_free(x)}
			c.wotan_array_i64_free(acts)
			c.wotan_array_f64_free(closes)
			delete(lacts)
			delete(lcl)
			c.wotan_ml_finance_cqlnetwork_free(net)
			c.wotan_ml_finance_cqlnetwork_free(tgt)
			mlf.cql_network_free(&lnet)
			mlf.cql_network_free(&ltgt)
		}
		// --- deep BSDE: a call on the maximum of two assets
		{
			m: ^c.Ml_Finance_DeepBSDEModel
			c.wotan_set_seed(47)
			check(&ok, c.wotan_ml_finance_deep_bsde_model_new(10, 2, 0.5, 4, 6, 2, &m), "bsde")
			lm: mlf.DeepBSDEModel
			{
				context.random_generator = lib_seed(&state, 47)
				lm = mlf.deep_bsde_model_new(10, 2, 0.5, 4, 6, 2)
			}
			ps: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_deep_bsde_parameters(m, &ps), "bsde parameters")
			ok &&= c.wotan_tensor_list_count(ps) == 7 && tt_(c.wotan_tensor_list_get(ps, 0)) == m.value.y0
			c.wotan_tensor_list_free(ps)
			s0 := []f64{100, 95}
			sg := []f64{0.2, 0.3}
			loss, y, x: ^c.Tensor
			ok &&= c.wotan_ml_finance_deep_bsde_bs_loss(m, raw_data(s0), 2, 100, 0.03, raw_data(sg), 2, 16, 4, &loss) == .Invalid_Argument // no scope
			c.wotan_tensor_scope_begin(sc, 0)
			c.wotan_set_seed(53)
			check(&ok, c.wotan_ml_finance_deep_bsde_bs_loss(m, raw_data(s0), 2, 100, 0.03, raw_data(sg), 2, 16, 4, &loss), "bsde loss")
			c.wotan_tensor_backward(loss)
			c.wotan_set_seed(59)
			check(&ok, c.wotan_ml_finance_deep_bsde_bs_forward(m, raw_data(s0), 2, 100, 0.03, raw_data(sg), 2, 16, 4, &y, &x), "bsde forward")
			c.wotan_set_seed(0)
			wt.graph_begin(&lsc)
			{
				context.random_generator = lib_seed(&state, 53)
				ll := mlf.deep_bsde_bs_loss(&lm, s0, 100, 0.03, sg, 16, 4)
				wt.tensor_backward(ll)
				ok &&= loss != nil && vals(loss)[0] == ll.data.data[0] && m.value.y0.grad.data[0] == lm.y0.grad.data[0]
				context.random_generator = lib_seed(&state, 59)
				ly, lx := mlf.deep_bsde_bs_forward(&lm, s0, 100, 0.03, sg, 16, 4)
				ok &&= y != nil && _bits_equal(vals(y), ly.data.data) && x != nil && _bits_equal(vals(x), lx.data.data) && tt_(x).data.cols == 2
			}
			ok &&= c.wotan_ml_finance_deep_bsde_bs_forward(m, raw_data(s0), 1, 100, 0.03, raw_data(sg), 2, 16, 4, &y, &x) == .Invalid_Argument && y == nil && x == nil
			ok &&= c.wotan_ml_finance_deep_bsde_bs_loss(m, raw_data(s0), 2, 100, 0.03, raw_data(sg), 2, 0, 4, &loss) == .Invalid_Argument
			wt.graph_end(&lsc)
			c.wotan_tensor_scope_end(sc)
			c.wotan_ml_finance_deepbsdemodel_free(m)
			mlf.deep_bsde_model_free(&lm)
		}
		// --- deep Heston calibration: a dataset and the network on it
		{
			xi, yt: ^c.Tensor
			c.wotan_set_seed(61)
			check(&ok, c.wotan_ml_finance_generate_heston_calibration_dataset(4, &xi, &yt), "heston dataset")
			lxi, lyt: ^wt.Tensor
			{
				context.random_generator = lib_seed(&state, 61)
				lxi, lyt = mlf.generate_heston_calibration_dataset(4, context.allocator)
			}
			ok &&= _bits_equal(vals(xi), lxi.data.data) && _bits_equal(vals(yt), lyt.data.data) && tt_(xi).data.cols == 20
			m: ^c.Ml_Finance_DeepHestonCalibrator
			c.wotan_set_seed(67)
			check(&ok, c.wotan_ml_finance_deep_heston_calibrator_new(12, &m), "heston calibrator")
			lm: mlf.DeepHestonCalibrator
			{
				context.random_generator = lib_seed(&state, 67)
				lm = mlf.deep_heston_calibrator_new(12)
			}
			f: ^c.Tensor
			check(&ok, c.wotan_ml_finance_deep_heston_calibrator_forward(m, xi, &f), "heston forward")
			lf := mlf.deep_heston_calibrator_forward(&lm, lxi)
			ok &&= f != nil && _bits_equal(vals(f), lf.data.data) && tt_(f).data.cols == 5
			c.wotan_tensor_free_graph(&f, 1)
			wt.tensor_free_graph(lf)
			ok &&= c.wotan_ml_finance_deep_heston_calibrator_forward(m, yt, &f) == .Invalid_Argument
			ps: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_deep_heston_calibrator_parameters(m, &ps), "heston parameters")
			ok &&= c.wotan_tensor_list_count(ps) == 6
			c.wotan_tensor_list_free(ps)
			c.wotan_tensor_free(xi)
			c.wotan_tensor_free(yt)
			wt.tensor_free(lxi)
			wt.tensor_free(lyt)
			c.wotan_ml_finance_deephestoncalibrator_free(m)
			mlf.deep_heston_calibrator_free(&lm)
		}
		// --- volatility forecasters: windows [2, 5, 3, 1]
		{
			B, T, F, Hd :: 2, 5, 3, 4
			xd: [B * T * F]f64
			for &v, i in xd {v = 0.01 * math.sin(f64(i) * 0.9)}
			x, x6, xm, f: ^c.Tensor
			c.wotan_tensor_new_4d(&xd[0], len(xd), B, T, F, 1, 0, &x)
			c.wotan_tensor_new_4d(&xd[0], B * 4 * F, B, 4, F, 1, 0, &x6)
			c.wotan_tensor_new(&xd[0], len(xd), B, T * F, 0, &xm)
			lx := wt.tensor_new_4d(B, T, F, 1)
			copy(lx.data.data, xd[:])
			// the feed-forward forecaster on flattened windows
			vf: ^c.Ml_Finance_VolatilityForecaster
			c.wotan_set_seed(71)
			check(&ok, c.wotan_ml_finance_volatility_forecaster_new(T * F, Hd, &vf), "volatility forecaster")
			lvf: mlf.VolatilityForecaster
			{
				context.random_generator = lib_seed(&state, 71)
				lvf = mlf.volatility_forecaster_new(T * F, Hd)
			}
			check(&ok, c.wotan_ml_finance_volatility_forecaster_forward(vf, xm, &f), "volatility forward")
			lf := mlf.volatility_forecaster_forward(&lvf, tt_(xm))
			ok &&= f != nil && _bits_equal(vals(f), lf.data.data) && tt_(f).data.rows == B
			c.wotan_tensor_free_graph(&f, 1)
			wt.tensor_free_graph(lf)
			ok &&= c.wotan_ml_finance_volatility_forecaster_forward(vf, x, &f) == .Invalid_Argument // one row of 30
			ps: ^c.Tensor_List
			check(&ok, c.wotan_ml_finance_volatility_forecaster_parameters(vf, &ps), "volatility parameters")
			ok &&= c.wotan_tensor_list_count(ps) == 6
			c.wotan_tensor_list_free(ps)
			c.wotan_ml_finance_volatilityforecaster_free(vf)
			mlf.volatility_forecaster_free(&lvf)
			// the recurrent forecaster with every sequence layer
			for be in c.Nn_Seq_Backend {
				lv: ^c.Ml_Finance_LSTMVolatilityForecaster
				c.wotan_set_seed(73)
				check(&ok, c.wotan_ml_finance_lstm_volatility_forecaster_new(F, Hd, T, be, &lv), "lstm volatility")
				llv: mlf.LSTMVolatilityForecaster
				{
					context.random_generator = lib_seed(&state, 73)
					llv = mlf.lstm_volatility_forecaster_new({input_size = F, hidden_size = Hd, seq_len = T, seq_backend = nn.SeqBackend(be)})
				}
				check(&ok, c.wotan_ml_finance_lstm_volatility_forecaster_forward(lv, x, &f), "lstm volatility forward")
				lf2 := mlf.lstm_volatility_forecaster_forward(&llv, lx)
				ok &&= f != nil && _bits_equal(vals(f), lf2.data.data) && tt_(f).data.rows == B
				c.wotan_tensor_free_graph(&f, 1)
				wt.tensor_free_graph(lf2)
				ok &&= c.wotan_ml_finance_lstm_volatility_forecaster_forward(lv, x6, &f) == .Invalid_Argument // 4 steps
				ok &&= c.wotan_ml_finance_lstm_volatility_forecaster_forward(lv, xm, &f) == .Invalid_Argument
				check(&ok, c.wotan_ml_finance_lstm_volatility_parameters(lv, &ps), "lstm volatility parameters")
				ladam := nn.adam_new(0.01)
				mlf.lstm_volatility_add_to_optimizer(&llv, &ladam)
				ok &&= c.wotan_tensor_list_count(ps) == i64(len(ladam.parameters))
				for p, i in ladam.parameters {ok &&= _bits_equal(vals(c.wotan_tensor_list_get(ps, i64(i))), p.data.data)}
				c.wotan_tensor_list_free(ps)
				nn.adam_free(&ladam)
				c.wotan_ml_finance_lstmvolatilityforecaster_free(lv)
				mlf.lstm_volatility_forecaster_free(&llv)
			}
			ok &&= c.wotan_ml_finance_lstm_volatility_forecaster_new(F, Hd, T, c.Nn_Seq_Backend(4), nil) == .Invalid_Argument
			// the ensemble: its recurrent part, the GARCH weight
			e: ^c.Ml_Finance_EnsembleVolatilityForecaster
			c.wotan_set_seed(79)
			check(&ok, c.wotan_ml_finance_ensemble_volatility_new(F, Hd, T, .GRU, &e), "ensemble")
			le: mlf.EnsembleVolatilityForecaster
			{
				context.random_generator = lib_seed(&state, 79)
				le = mlf.ensemble_volatility_new(F, Hd, T, seq_backend = .GRU)
			}
			check(&ok, c.wotan_ml_finance_lstm_volatility_forecaster_forward(c.wotan_ml_finance_ensemblevolatilityforecaster_get_lstm(e), x, &f), "ensemble forward")
			lf3 := mlf.lstm_volatility_forecaster_forward(&le.lstm, lx)
			ok &&= f != nil && _bits_equal(vals(f), lf3.data.data)
			c.wotan_tensor_free_graph(&f, 1)
			wt.tensor_free_graph(lf3)
			check(&ok, c.wotan_ml_finance_ensemblevolatilityforecaster_set_ensemble_weight(e, 0.3), "ensemble weight")
			check(&ok, c.wotan_ml_finance_ensemblevolatilityforecaster_set_garch(e, 1e-6, 0.08, 0.9), "ensemble garch")
			le.ensemble_weight = 0.3
			pred: f64
			check(&ok, c.wotan_ml_finance_ensemble_predict(e, 0.02, 0.03, &pred), "ensemble predict")
			ok &&= pred == mlf.ensemble_predict(&le, 0.02, 0.03) && c.wotan_ml_finance_ensemblevolatilityforecaster_get_garch_alpha(e) == 0.08
			adam: ^c.Nn_Adam
			c.wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam)
			check(&ok, c.wotan_ml_finance_ensemble_add_to_optimizer(e, adam), "ensemble adam")
			ok &&= len(adam.value.parameters) == 8
			c.wotan_nn_adam_free(adam)
			c.wotan_ml_finance_ensemblevolatilityforecaster_free(e)
			mlf.ensemble_volatility_free(&le)
			c.wotan_tensor_free(x)
			c.wotan_tensor_free(x6)
			c.wotan_tensor_free(xm)
			wt.tensor_free(lx)
		}
		// --- the probabilistic forecaster: Gaussian, quantiles, Student-t over 2 steps
		{
			B, T, F, Hd, H :: 3, 4, 2, 5, 2
			xd: [B * T * F]f64
			for &v, i in xd {v = math.sin(f64(i) * 0.6)}
			yd: [B * H]f64
			for &v, i in yd {v = 0.5 * math.cos(f64(i))}
			x, mu, sd, nu, qs, loss: ^c.Tensor
			c.wotan_tensor_new_4d(&xd[0], len(xd), B, T, F, 1, 0, &x)
			lx := wt.tensor_new_4d(B, T, F, 1)
			copy(lx.data.data, xd[:])
			levels := []f64{0.1, 0.5, 0.9}
			for out in c.Ml_Finance_Prob_Output {
				pf: ^c.Ml_Finance_ProbForecaster
				c.wotan_set_seed(83)
				check(&ok, c.wotan_ml_finance_prob_forecaster_new(F, Hd, .LSTM, out, raw_data(levels), 3, 0, H, &pf), "prob forecaster")
				lpf: ^mlf.ProbForecaster
				{
					context.random_generator = lib_seed(&state, 83)
					lpf = mlf.prob_forecaster_new({input_size = F, hidden_size = Hd, seq_backend = .LSTM, output = mlf.Prob_Output(out), quantiles = levels, horizon = H})
				}
				check(&ok, c.wotan_ml_finance_prob_forecaster_forward(pf, x, &mu, &sd, &nu, &qs), "prob forward")
				lfc := mlf.prob_forecaster_forward(lpf, lx)
				ok &&= _bits_equal(vals(mu), vals(_th_(lfc.mu))) && _bits_equal(vals(sd), vals(_th_(lfc.sigma))) && _bits_equal(vals(nu), vals(_th_(lfc.nu))) && _bits_equal(vals(qs), vals(_th_(lfc.quantiles)))
				ok &&= (mu != nil) == (out != .Quantile) && (nu != nil) == (out == .StudentT) && (qs != nil) == (out == .Quantile)
				roots := make([dynamic]^c.Tensor, context.temp_allocator)
				for t in ([]^c.Tensor{mu, sd, nu, qs}) {if t != nil {append(&roots, t)}}
				c.wotan_tensor_free_graph(raw_data(roots), i64(len(roots)))
				lroots := make([dynamic]^wt.Tensor, context.temp_allocator)
				for t in ([]^wt.Tensor{lfc.mu, lfc.sigma, lfc.nu, lfc.quantiles}) {if t != nil {append(&lroots, t)}}
				wt.tensor_free_graph(..lroots[:])
				check(&ok, c.wotan_ml_finance_prob_forecaster_loss(pf, x, &yd[0], B * H, &loss), "prob loss")
				ll := mlf.prob_forecaster_loss(lpf, lx, yd[:])
				ok &&= loss != nil && vals(loss)[0] == ll.data.data[0]
				c.wotan_tensor_free_graph(&loss, 1)
				wt.tensor_free_graph(ll)
				ok &&= c.wotan_ml_finance_prob_forecaster_loss(pf, x, &yd[0], B * H - 1, &loss) == .Invalid_Argument
				ps: ^c.Tensor_List
				check(&ok, c.wotan_ml_finance_prob_forecaster_parameters(pf, &ps), "prob parameters")
				lps := mlf.prob_forecaster_parameters(lpf)
				ok &&= c.wotan_tensor_list_count(ps) == i64(len(lps))
				c.wotan_tensor_list_free(ps)
				delete(lps)
				c.wotan_ml_finance_probforecaster_free(pf)
				mlf.prob_forecaster_free(lpf)
			}
			pf: ^c.Ml_Finance_ProbForecaster
			bad_levels := []f64{0.5, 0.2}
			ok &&= c.wotan_ml_finance_prob_forecaster_new(F, Hd, .LSTM, .Quantile, raw_data(bad_levels), 2, 0, H, &pf) == .Invalid_Argument && pf == nil
			ok &&= c.wotan_ml_finance_prob_forecaster_new(F, Hd, .LSTM, .Quantile, nil, 0, 0, H, &pf) == .Invalid_Argument
			c.wotan_tensor_free(x)
			wt.tensor_free(lx)
		}
		// --- the sentiment analyzer: logits, probabilities, the BERT model inside
		{
			an: ^c.Ml_Finance_SentimentAnalyzer
			c.wotan_set_seed(89)
			check(&ok, c.wotan_ml_finance_sentiment_analyzer_new(20, 8, 2, 16, 1, 8, &an), "sentiment")
			lan: mlf.SentimentAnalyzer
			{
				context.random_generator = lib_seed(&state, 89)
				lan = mlf.sentiment_analyzer_new(20, 8, 2, 16, 1, 8)
			}
			idd := [10]f64{2, 5, 7, 1, 0, 3, 3, 9, 19, 4}
			sgd := [10]f64{0, 0, 0, 1, 1, 0, 0, 0, 1, 1}
			bad := [10]f64{2, 5, 7, 1, 0, 3, 3, 9, 20, 4}
			ids, segs, badids, lg: ^c.Tensor
			c.wotan_tensor_new_4d(&idd[0], 10, 2, 5, 1, 1, 0, &ids)
			c.wotan_tensor_new_4d(&sgd[0], 10, 2, 5, 1, 1, 0, &segs)
			c.wotan_tensor_new_4d(&bad[0], 10, 2, 5, 1, 1, 0, &badids)
			check(&ok, c.wotan_ml_finance_analyze_text(an, ids, segs, 0, &lg), "analyze text")
			llg := mlf.analyze_text(&lan, tt_(ids), tt_(segs), false)
			ok &&= lg != nil && _bits_equal(vals(lg), llg.data.data) && len(vals(lg)) == 6
			for row in 0 ..< 2 {
				pr: [3]f64
				check(&ok, c.wotan_ml_finance_sentiment_probabilities(an, lg, i64(row), &pr[0], 3), "probabilities")
				lp := mlf.sentiment_probabilities(&lan, llg, row)
				ok &&= pr[0] == lp[.Negative] && pr[1] == lp[.Neutral] && pr[2] == lp[.Positive]
				lab: c.Ml_Finance_Sentiment_Label
				p: f64
				check(&ok, c.wotan_ml_finance_sentiment_predict(an, lg, i64(row), &lab, &p), "predict")
				llab, lpp := mlf.sentiment_predict(&lan, llg, row)
				ok &&= int(lab) == int(llab) && p == lpp
			}
			lab: c.Ml_Finance_Sentiment_Label
			p: f64
			ok &&= c.wotan_ml_finance_sentiment_predict(an, lg, 2, &lab, &p) == .Invalid_Argument
			c.wotan_tensor_free_graph(&lg, 1)
			wt.tensor_free_graph(llg)
			ok &&= c.wotan_ml_finance_analyze_text(an, badids, segs, 0, &lg) == .Invalid_Argument && lg == nil // id 20 of 20
			b := c.wotan_ml_finance_sentiment_analyzer_get_bert(an)
			ps: ^c.Tensor_List
			check(&ok, c.wotan_nn_bert_parameters(b, 0, &ps), "sentiment bert parameters")
			lps := nn.bert_model_parameters(lan.bert)
			ok &&= b != nil && c.wotan_tensor_list_count(ps) == i64(len(lps))
			c.wotan_tensor_list_free(ps)
			delete(lps)
			c.wotan_tensor_free(ids)
			c.wotan_tensor_free(segs)
			c.wotan_tensor_free(badids)
			c.wotan_ml_finance_sentimentanalyzer_free(an)
			mlf.sentiment_analyzer_free(&lan)
		}
		c.wotan_tensor_scope_free(sc)
		wt.graph_scope_destroy(&lsc)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "remaining ml_finance models from C: CQL (generated and rebuilt datasets, trading states, forward, loss and its gradient in a scope), deep BSDE (forward and loss with seeded paths), the deep Heston calibrator (dataset and forward), the feed-forward, recurrent (every sequence layer) and ensemble volatility forecasters, the probabilistic forecaster (Gaussian, quantiles, Student-t: forward, loss) and the sentiment analyzer (logits, probabilities, prediction, its BERT model) give the library's bits under the same seeds; bad shapes, actions, levels, ids and settings are refused; every node is freed")
	}
	// 32. feature importances and the orchestrator from C: MDA, SFI and MDI
	// with random forests and decision trees under KFold, stratified, time
	// series and purged splitters give the library's bits under the same
	// seeds; a classifier of C callbacks gives the library model's results and
	// a failing callback gives Failed; splitters the library would stop on are
	// refused; three orchestrator days give the library's decisions and state
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		lib_seed :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		same :: proc(h: ^c.Ml_Finance_ImportanceResult, r: mlf.ImportanceResult) -> bool {
			if h == nil {return false}
			n1, n2: i64
			m := c.wotan_ml_finance_importanceresult_get_mean(h, &n1)
			s := c.wotan_ml_finance_importanceresult_get_std_err(h, &n2)
			return _bits_equal(m[:n1], r.mean) && _bits_equal(s[:n2], r.std_err)
		}
		state: rand.Default_Random_State
		// 60 samples, 4 features: feature 0 decides the label, 2 follows it, 1 and 3 are noise
		N, F :: 60, 4
		X: [N * F]f64
		y: [N]f64
		for i in 0 ..< N {
			X[i * F] = math.sin(f64(i) * 1.3)
			X[i * F + 1] = math.cos(f64(i) * 2.9)
			X[i * F + 2] = X[i * F] + 0.3 * math.sin(f64(i) * 7.1)
			X[i * F + 3] = math.sin(f64(i * i) * 0.37)
			y[i] = 1 if X[i * F] + 0.2 * math.cos(f64(i) * 5.3) > 0 else 0
		}
		lX := la.matrix_from_flat(X[:], N, F, context.temp_allocator)
		rfp := ml.RFParams{n_trees = 12, max_features = 2, min_samples = 2, max_depth = 4, bootstrap = true, criterion = .Gini}
		dtp := ml.TreeParams{max_depth = 3, min_samples = 2, criterion = .Entropy}
		rf, dt: ^c.Ml_Finance_Importance_Model
		check(&ok, c.wotan_ml_finance_rf_importance_model(12, 2, 2, 4, 1, 0, .Gini, .None, &rf), "rf model")
		check(&ok, c.wotan_ml_finance_dt_importance_model(3, 2, 0, .Entropy, .None, &dt), "dt model")
		ok &&= c.wotan_ml_finance_rf_importance_model(12, 2, 2, 4, 1, 0, .MSE, .None, &rf) == .Invalid_Argument && rf == nil
		check(&ok, c.wotan_ml_finance_rf_importance_model(12, 2, 2, 4, 1, 0, .Gini, .None, &rf), "rf model")
		groups_a := [2]i64{0, 2}
		groups_b := [2]i64{1, 3}
		gptr := [2][^]i64{&groups_a[0], &groups_b[0]}
		glen := [2]i64{2, 2}
		lgroups := [][]int{{0, 2}, {1, 3}}
		// MDA with a forest, KFold, the permutations of seed 7, with and without groups
		kf := c.Ml_CV_Splitter{kind = .KFold, n_splits = 4}
		lkf := ml.CVSplitter{kind = .KFold, n_splits = 4}
		for grouped in 0 ..= 1 {
			res: ^c.Ml_Finance_ImportanceResult
			oos: f64
			c.wotan_set_seed(101)
			check(&ok, c.wotan_ml_finance_mda_importance(rf, &X[0], N, F, &y[0], N, &kf, nil, 0, .Neg_Log_Loss, &gptr[0] if grouped == 1 else nil, &glen[0] if grouped == 1 else nil, i64(2 * grouped), 7, &res, &oos), "mda rf")
			lr: mlf.ImportanceResult
			loos: f64
			{
				context.random_generator = lib_seed(&state, 101)
				lr, loos = mlf.mda_importance(mlf.rf_importance_model(&rfp), &lX, y[:], lkf, nil, .Neg_Log_Loss, lgroups if grouped == 1 else nil, 7)
			}
			ok &&= same(res, lr) && oos == loos && len(lr.mean) == (2 if grouped == 1 else F)
			c.wotan_ml_finance_importanceresult_free(res)
			mlf.importance_result_free(&lr)
		}
		// SFI with a tree, accuracy, stratified folds and sample weights
		wts: [N]f64
		for &v, i in wts {v = 1 + f64(i % 3)}
		sk := c.Ml_CV_Splitter{kind = .Stratified_KFold, n_splits = 3, shuffle = 1, random_state = 5}
		lsk := ml.CVSplitter{kind = .Stratified_KFold, n_splits = 3, shuffle = true, random_state = 5}
		{
			res: ^c.Ml_Finance_ImportanceResult
			check(&ok, c.wotan_ml_finance_sfi_importance(dt, &X[0], N, F, &y[0], N, &sk, &wts[0], N, .Accuracy, &res), "sfi dt")
			lr := mlf.sfi_importance(mlf.dt_importance_model(&dtp), &lX, y[:], lsk, wts[:], .Accuracy)
			ok &&= same(res, lr)
			c.wotan_ml_finance_importanceresult_free(res)
			mlf.importance_result_free(&lr)
		}
		// MDA with a tree under purged KFold (labels over 3 days, embargo 2) and time-series folds
		pk := c.Ml_CV_Splitter{kind = .Purged_KFold, n_splits = 4, label_horizon = 3, embargo = 2}
		lpk := ml.CVSplitter{kind = .Purged_KFold, n_splits = 4, label_horizon = 3, embargo = 2}
		tsk := c.Ml_CV_Splitter{kind = .Time_Series, n_splits = 3, gap = 2}
		ltsk := ml.CVSplitter{kind = .Time_Series, n_splits = 3, gap = 2}
		for k in 0 ..= 1 {
			res: ^c.Ml_Finance_ImportanceResult
			oos: f64
			check(&ok, c.wotan_ml_finance_mda_importance(dt, &X[0], N, F, &y[0], N, &pk if k == 0 else &tsk, nil, 0, .Neg_Log_Loss, nil, nil, 0, 3, &res, &oos), "mda purged")
			lr, loos := mlf.mda_importance(mlf.dt_importance_model(&dtp), &lX, y[:], lpk if k == 0 else ltsk, nil, .Neg_Log_Loss, nil, 3)
			ok &&= same(res, lr) && oos == loos
			c.wotan_ml_finance_importanceresult_free(res)
			mlf.importance_result_free(&lr)
		}
		// a classifier of C callbacks: the same tree, fitted and applied through C
		Cb :: struct {
			fits, frees: int,
			fail:        bool,
		}
		cb_fit :: proc "c" (X: [^]f64, rows, cols: i64, y: [^]f64, w: [^]f64, user: rawptr) -> rawptr {
			context = runtime.default_context()
			u := (^Cb)(user)
			if u.fail {return nil}
			u.fits += 1
			Xm := la.matrix_from_flat(X[:rows * cols], int(rows), int(cols))
			defer la.matrix_free(&Xm)
			t := new(ml.DecisionTree)
			t^ = ml.dt_fit(&Xm, y[:rows], {max_depth = 3, min_samples = 2, criterion = .Entropy}, sample_weight = w[:rows] if w != nil else nil)
			return t
		}
		cb_predict :: proc "c" (model: rawptr, X: [^]f64, rows, cols: i64, classes: [^]f64, n_classes: i64, out: [^]f64, user: rawptr) -> i32 {
			context = runtime.default_context()
			t := (^ml.DecisionTree)(model)
			Xm := la.matrix_from_flat(X[:rows * cols], int(rows), int(cols))
			defer la.matrix_free(&Xm)
			p := ml.dt_predict_proba(t, &Xm)
			defer la.matrix_free(&p)
			for i in 0 ..< rows * n_classes {out[i] = 0}
			for cl, k in t.classes {
				for g in 0 ..< n_classes {
					if classes[g] == cl {for i in 0 ..< int(rows) {out[i64(i) * n_classes + g] = p.data[i * len(t.classes) + k]}}
				}
			}
			return 1
		}
		cb_free :: proc "c" (model: rawptr, user: rawptr) {
			context = runtime.default_context()
			(^Cb)(user).frees += 1
			t := (^ml.DecisionTree)(model)
			ml.dt_free(t)
			free(t)
		}
		u: Cb
		cm: ^c.Ml_Finance_Importance_Model
		check(&ok, c.wotan_ml_finance_importance_model_new(cb_fit, cb_predict, cb_free, &u, &cm), "callback model")
		{
			res: ^c.Ml_Finance_ImportanceResult
			oos: f64
			check(&ok, c.wotan_ml_finance_mda_importance(cm, &X[0], N, F, &y[0], N, &kf, nil, 0, .Neg_Log_Loss, nil, nil, 0, 7, &res, &oos), "mda callbacks")
			lr, loos := mlf.mda_importance(mlf.dt_importance_model(&dtp), &lX, y[:], lkf, nil, .Neg_Log_Loss, nil, 7)
			ok &&= same(res, lr) && oos == loos && u.fits == 4 && u.frees == 4
			c.wotan_ml_finance_importanceresult_free(res)
			mlf.importance_result_free(&lr)
			check(&ok, c.wotan_ml_finance_sfi_importance(cm, &X[0], N, F, &y[0], N, &sk, &wts[0], N, .Accuracy, &res), "sfi callbacks")
			lr2 := mlf.sfi_importance(mlf.dt_importance_model(&dtp), &lX, y[:], lsk, wts[:], .Accuracy)
			ok &&= same(res, lr2) && u.fits == 4 + 3 * F && u.frees == u.fits
			c.wotan_ml_finance_importanceresult_free(res)
			mlf.importance_result_free(&lr2)
			u.fail = true
			ok &&= c.wotan_ml_finance_sfi_importance(cm, &X[0], N, F, &y[0], N, &kf, nil, 0, .Accuracy, &res) == .Failed && res == nil
			ok &&= c.wotan_ml_finance_importance_model_new(nil, cb_predict, nil, nil, &cm) == .Invalid_Argument
		}
		// splitters the library would stop the process on, and bad groups
		{
			res: ^c.Ml_Finance_ImportanceResult
			oos: f64
			bad_cvs := []c.Ml_CV_Splitter {
				{kind = .KFold, n_splits = 1},
				{kind = .KFold, n_splits = N + 1},
				{kind = .Stratified_KFold, n_splits = 40}, // more than either class has
				{kind = .Time_Series, n_splits = 3, test_size = 20, gap = 1},
				{kind = .Purged_KFold, n_splits = 4, shuffle = 1},
				{kind = .Purged_KFold, n_splits = 4, embargo = -1},
				{kind = .Combinatorial_Purged, n_splits = 4, n_test_groups = 4},
				{kind = .Combinatorial_Purged, n_splits = 30, n_test_groups = 10}, // C(30, 10) splits
				{kind = .Purged_KFold, n_splits = 2, label_horizon = 40}, // purging empties a training split
				{kind = c.Ml_CV_Kind(9), n_splits = 3},
			}
			for &b in bad_cvs {ok &&= c.wotan_ml_finance_mda_importance(rf, &X[0], N, F, &y[0], N, &b, nil, 0, .Neg_Log_Loss, nil, nil, 0, 7, &res, &oos) == .Invalid_Argument && res == nil}
			le := make([]i64, N, context.temp_allocator)
			le[5] = 4 // before its own sample
			bad_le := c.Ml_CV_Splitter{kind = .Purged_KFold, n_splits = 3, label_end = raw_data(le), label_end_len = N}
			ok &&= c.wotan_ml_finance_sfi_importance(dt, &X[0], N, F, &y[0], N, &bad_le, nil, 0, .Accuracy, &res) == .Invalid_Argument
			bad_g := [1]i64{F}
			bptr := [1][^]i64{&bad_g[0]}
			blen := [1]i64{1}
			ok &&= c.wotan_ml_finance_mda_importance(rf, &X[0], N, F, &y[0], N, &kf, nil, 0, .Neg_Log_Loss, &bptr[0], &blen[0], 1, 7, &res, &oos) == .Invalid_Argument
			ny := y
			ny[3] = math.nan_f64()
			ok &&= c.wotan_ml_finance_sfi_importance(dt, &X[0], N, F, &ny[0], N, &kf, nil, 0, .Accuracy, &res) == .Invalid_Argument
		}
		// MDI of a forest fitted from C
		{
			forest: ^c.Ml_RandomForest
			c.wotan_set_seed(103)
			check(&ok, c.wotan_ml_rf_fit(&X[0], N, F, &y[0], N, 12, 2, 2, 4, 1, 0, .Gini, .None, nil, 0, &forest), "rf fit")
			lforest: ml.RandomForest
			{
				context.random_generator = lib_seed(&state, 103)
				lforest = ml.rf_fit(&lX, y[:], rfp)
			}
			for grouped in 0 ..= 1 {
				res: ^c.Ml_Finance_ImportanceResult
				check(&ok, c.wotan_ml_finance_mdi_importance(forest, F, &gptr[0] if grouped == 1 else nil, &glen[0] if grouped == 1 else nil, i64(2 * grouped), &res), "mdi")
				lr := mlf.mdi_importance(&lforest, F, lgroups if grouped == 1 else nil)
				ok &&= same(res, lr)
				c.wotan_ml_finance_importanceresult_free(res)
				mlf.importance_result_free(&lr)
			}
			res: ^c.Ml_Finance_ImportanceResult
			ok &&= c.wotan_ml_finance_mdi_importance(forest, 0, nil, nil, 0, &res) == .Invalid_Argument
			c.wotan_ml_randomforest_free(forest)
			ml.rf_free(&lforest)
		}
		c.wotan_ml_finance_importance_model_free(rf)
		c.wotan_ml_finance_importance_model_free(dt)
		c.wotan_ml_finance_importance_model_free(cm)
		// --- the orchestrator: three days of 3 assets (two equities and a bond)
		{
			st: ^c.Ml_Finance_OrchestratorState
			check(&ok, c.wotan_ml_finance_orchestrator_init(3, &st), "orchestrator")
			lst := mlf.orchestrator_init(3)
			hrp := []f64{0.3, 0.5, 0.2}
			prices := []f64{100, 50, 95}
			asp := mlf.AvellanedaStoikovParams{sigma = 0.02, gamma = 0.1, k = 1.5, T = 1}
			days := [3][4]f64{{1, 0.12, 0.12, 0.14}, {0, -0.1, 0.35, 0.3}, {2, 0.05, 0.27, 0.2}}
			for dd in days {
				dec: c.Ml_Finance_Orchestrator_Decision
				tw, tr, bq, aq: [3]f64
				check(&ok, c.wotan_ml_finance_orchestrator_step(st, i64(dd[0]), dd[1], dd[2], dd[3], dd[3] * 0.8, dd[3] * 1.2, 0.4, raw_data(hrp), 3, raw_data(prices), 3, 1e6, asp.sigma, asp.gamma, asp.k, asp.T, 1, &dec, &tw[0], &tr[0], &bq[0], &aq[0], 3), "orchestrator step")
				ld := mlf.orchestrator_step(&lst, int(dd[0]), dd[1], dd[2], dd[3], dd[3] * 0.8, dd[3] * 1.2, 0.4, hrp, prices, 1e6, asp, 1)
				ok &&= int(dec.action) == int(ld.action) && dec.regime == i64(ld.regime) && dec.position_mult == ld.position_mult && dec.exposure == ld.exposure
				ok &&= _bits_equal(tw[:], ld.target_weights) && _bits_equal(tr[:], ld.trades) && _bits_equal(bq[:], ld.bid_quotes) && _bits_equal(aq[:], ld.ask_quotes)
				mlf.decision_free(&ld, context.allocator)
				rp: f64
				rets := []f64{0.01, -0.02, 0.001}
				check(&ok, c.wotan_ml_finance_orchestrator_mark_to_market(st, raw_data(rets), 3, 1e6, &rp), "mark to market")
				ok &&= rp == mlf.orchestrator_mark_to_market(&lst, rets, 1e6)
			}
			ok &&= c.wotan_ml_finance_orchestratorstate_get_day(st) == 3 && c.wotan_ml_finance_orchestratorstate_get_cumulative_pnl(st) == lst.cumulative_pnl
			hn: i64
			hist := c.wotan_ml_finance_orchestratorstate_get_regime_history(st, &hn)
			ok &&= hn == 3 && hist[0] == 1 && hist[1] == 0 && hist[2] == 2
			dec: c.Ml_Finance_Orchestrator_Decision
			tw: [3]f64
			ok &&= c.wotan_ml_finance_orchestrator_step(st, 1, 0, 0, 0, 0, 0, 0, raw_data(hrp), 2, raw_data(prices), 3, 1e6, 0.02, 0.1, 1.5, 1, 1, &dec, nil, nil, nil, nil, 0) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_orchestrator_step(st, 1, 0, 0, 0, 0, 0, 0, raw_data(hrp), 3, raw_data(prices), 3, 1e6, 0.02, 0.1, 1.5, 1, 1, &dec, &tw[0], nil, nil, nil, 2) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_orchestratorstate_get_day(st) == 3 // refused steps leave the state
			rp: f64
			ok &&= c.wotan_ml_finance_orchestrator_mark_to_market(st, raw_data(hrp), 2, 1e6, &rp) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_generate_quotes(st, raw_data(prices), 2, 0.02, 0.1, 1.5, 1, 1e6, 0.5) == .Invalid_Argument
			ok &&= c.wotan_ml_finance_compute_rebalance_trades(st, raw_data(hrp), 3, 1e6, raw_data(prices), 2) == .Invalid_Argument
			one: ^c.Ml_Finance_OrchestratorState
			check(&ok, c.wotan_ml_finance_orchestrator_init(1, &one), "orchestrator of one asset")
			ok &&= c.wotan_ml_finance_orchestrator_step(one, 1, 0, 0, 0, 0, 0, 0, raw_data(hrp), 1, raw_data(prices), 1, 1e6, 0.02, 0.1, 1.5, 1, 1, &dec, nil, nil, nil, nil, 0) == .Invalid_Argument
			c.wotan_ml_finance_orchestratorstate_free(one)
			c.wotan_ml_finance_orchestratorstate_free(st)
			mlf.orchestrator_free(&lst)
		}
		expect(&passed, &total, ok, "feature importances and the orchestrator from C: MDA (with and without groups), SFI and MDI with random forests and decision trees under KFold, stratified, time-series and purged splitters give the library's bits under the same seeds; a classifier of C callbacks gives the library tree's results, each fit freed, and a failing callback gives Failed; splitters the library would stop on, bad groups and NaN labels are refused; three orchestrator days give the library's decisions, quotes and state, bad steps leave the state, and arrays shorter than the state's assets are refused")
	}
	// 33. asset graphs from C: the correlation adjacency equals the library's,
	// and a cross-validated graph-attention forecaster gives the library's
	// fold results under the same seed (with the default and a given
	// embargo); bad shapes and settings are refused; every node is freed
	{
		ok := true
		live := wt.global_tensors_created - wt.global_tensors_freed
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		state: rand.Default_Random_State
		B, A, T :: 12, 3, 4
		fd: [B * A * T]f64
		td: [B * A]f64
		for b in 0 ..< B {
			for a in 0 ..< A {
				for s in 0 ..< T {fd[(b * A + a) * T + s] = math.sin(f64(b + s) * 0.7 + f64(a)) + 0.1 * math.cos(f64(b * a + s))}
				td[b * A + a] = math.sin(f64(b + T) * 0.7 + f64(a))
			}
		}
		feat, targ, flat, adj: ^c.Tensor
		c.wotan_tensor_new_4d(&fd[0], len(fd), B, A, T, 1, 0, &feat)
		c.wotan_tensor_new_4d(&td[0], len(td), B, A, 1, 1, 0, &targ)
		c.wotan_tensor_new(&td[0], len(td), A, B, 0, &flat)
		check(&ok, c.wotan_ml_finance_compute_correlation_adjacency(feat, A, T, &adj), "adjacency")
		ladj := mlf.compute_correlation_adjacency(tt_(feat), A, T, context.allocator)
		ok &&= adj != nil && _bits_equal(tt_(adj).data.data, ladj.data.data) && tt_(adj).shape == [4]int{A, A, 1, 1}
		c.wotan_tensor_free(adj)
		wt.tensor_free(ladj)
		ok &&= c.wotan_ml_finance_compute_correlation_adjacency(feat, A + 1, T, &adj) == .Invalid_Argument && adj == nil
		ok &&= c.wotan_ml_finance_compute_correlation_adjacency(feat, A, T - 1, &adj) == .Invalid_Argument
		for embargo in ([]i64{-1, 1}) {
			res: [3]c.Ml_Finance_GAT_Fold_Result
			c.wotan_set_seed(107)
			check(&ok, c.wotan_ml_finance_gat_cross_val_score(feat, targ, 3, 4, 2, 15, 0.01, embargo, 0, &res[0], 3), "gat cv")
			lres: []mlf.GATFoldResult
			{
				context.random_generator = rand.default_random_generator(&state)
				state = rand.create(107)
				lres = mlf.gat_cross_val_score(tt_(feat), tt_(targ), 3, 4, 2, 15, 0.01, context.allocator, int(embargo))
			}
			for r, i in lres {
				ok &&= _bits_equal([]f64{res[i].mean_ic, res[i].val_loss}, []f64{r.mean_ic, r.val_loss}) && res[i].early_stop_epoch == i64(r.early_stop_epoch)
			}
			// the default embargo (4 windows) purges every training window around the middle block
			ok &&= embargo == -1 ? math.is_nan(res[1].mean_ic) && res[1].early_stop_epoch == 0 : !math.is_nan(res[1].mean_ic) && res[1].early_stop_epoch >= 1
			delete(lres)
		}
		res: [3]c.Ml_Finance_GAT_Fold_Result
		ok &&= c.wotan_ml_finance_gat_cross_val_score(feat, targ, 3, 4, 2, 5, 0.01, 1, 0, &res[0], 2) == .Invalid_Argument // out_len
		ok &&= c.wotan_ml_finance_gat_cross_val_score(feat, targ, 1, 4, 2, 5, 0.01, 1, 0, &res[0], 1) == .Invalid_Argument
		ok &&= c.wotan_ml_finance_gat_cross_val_score(feat, targ, 3, 5, 2, 5, 0.01, 1, 0, &res[0], 3) == .Invalid_Argument // heads
		ok &&= c.wotan_ml_finance_gat_cross_val_score(feat, flat, 3, 4, 2, 5, 0.01, 1, 0, &res[0], 3) == .Invalid_Argument // targets [3, 12]
		one, one_t: ^c.Tensor // one asset, one window per fold: attention over a single node
		c.wotan_tensor_new_4d(&fd[0], 3 * T, 3, 1, T, 1, 0, &one)
		c.wotan_tensor_new_4d(&td[0], 3, 3, 1, 1, 1, 0, &one_t)
		ok &&= c.wotan_ml_finance_gat_cross_val_score(one, one_t, 3, 4, 2, 5, 0.01, 0, 0, &res[0], 3) == .Invalid_Argument
		c.wotan_tensor_free(one)
		c.wotan_tensor_free(one_t)
		c.wotan_tensor_free(feat)
		c.wotan_tensor_free(targ)
		c.wotan_tensor_free(flat)
		ok &&= wt.global_tensors_created - wt.global_tensors_freed == live // every node freed
		expect(&passed, &total, ok, "asset graphs from C: the correlation adjacency equals the library's; a cross-validated graph-attention forecaster gives the library's fold results under the same seed, with the default and a given embargo; bad shapes, splits, heads and output lengths are refused; every node is freed")
	}
	// 34. dates, calendars and the other new kinds of the generator from C:
	// business days, adjustments, day counts, IMM and Easter dates, schedules
	// (their dates read back), swap conventions passed as a struct holding
	// periods, a dated curve bootstrap, complex functions, Sobol sequences
	// with u64 seeds, a rolling volatility as an array, and the rate curves of
	// the Hull-White pricers (flat, a yield curve, a C discount function) give
	// the library's results; invalid dates, calendar bits, curve kinds and
	// short arrays are refused
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		cd :: proc(y, m, d: i32) -> c.Core_Date {return {y, m, d}}
		ld :: proc(d: c.Core_Date) -> wc.Date {return {d.year, d.month, d.day}}
		same_date :: proc(a: c.Core_Date, b: wc.Date) -> bool {return a.year == b.year && a.month == b.month && a.day == b.day}
		TARGET := u32(1) << u32(fin.CalendarMarket.TARGET)
		US := u32(1) << u32(fin.CalendarMarket.US_Settlement)
		lt := fin.Calendar{.TARGET}
		lboth := fin.Calendar{.TARGET, .US_Settlement}
		// business days and adjustments
		for dd in ([]c.Core_Date{cd(2024, 12, 25), cd(2024, 12, 27), cd(2025, 7, 4), cd(2025, 4, 18), cd(2025, 3, 29)}) {
			bd: i32
			check(&ok, c.wotan_finance_is_business_day(TARGET | US, dd, &bd), "is_business_day")
			ok &&= (bd != 0) == fin.is_business_day(lboth, ld(dd))
			for bdc in ([]c.Finance_BusinessDayConvention{.Following, .ModifiedFollowing, .Preceding}) {
				adj: c.Core_Date
				check(&ok, c.wotan_finance_calendar_adjust(TARGET, dd, bdc, &adj), "adjust")
				ok &&= same_date(adj, fin.calendar_adjust(lt, ld(dd), fin.BusinessDayConvention(bdc)))
			}
			adv: c.Core_Date
			check(&ok, c.wotan_finance_calendar_advance(TARGET | US, dd, 5, .Days, .Following, 0, &adv), "advance")
			ok &&= same_date(adv, fin.calendar_advance(lboth, ld(dd), 5, .Days, .Following))
			imm: c.Core_Date
			check(&ok, c.wotan_finance_imm_next_date(dd, 1, &imm), "imm")
			ok &&= same_date(imm, fin.imm_next_date(ld(dd)))
		}
		bd: i32
		ok &&= c.wotan_finance_is_business_day(TARGET, cd(2024, 12, 25), &bd) == .Ok && bd == 0 // Christmas
		ok &&= c.wotan_finance_is_business_day(US, cd(2025, 7, 4), &bd) == .Ok && bd == 0 // Independence Day
		ok &&= c.wotan_finance_is_business_day(TARGET, cd(2023, 2, 29), &bd) == .Invalid_Argument // no such day
		ok &&= c.wotan_finance_is_business_day(1 << 10, cd(2024, 1, 2), &bd) == .Invalid_Argument // no such market
		easter: c.Core_Date
		check(&ok, c.wotan_finance_easter_sunday(2025, &easter), "easter")
		ok &&= easter == cd(2025, 4, 20)
		yf: f64
		for dc in ([]c.Finance_DayCountConvention{.ACT_360, .ACT_365, .ACT_ACT, .THIRTY_360}) {
			check(&ok, c.wotan_finance_year_fraction(dc, cd(2024, 1, 31), cd(2025, 3, 31), {}, {}, {}, &yf), "year fraction")
			ok &&= yf == fin.year_fraction(fin.DayCountConvention(dc), {2024, 1, 31}, {2025, 3, 31})
		}
		n: i64
		check(&ok, c.wotan_finance_business_days_between(TARGET, cd(2024, 12, 20), cd(2025, 1, 10), 1, 0, &n), "business days")
		ok &&= n == i64(fin.business_days_between(lt, {2024, 12, 20}, {2025, 1, 10}))
		added: c.Core_Date
		check(&ok, c.wotan_finance_date_add_period(cd(2024, 1, 31), 1, .Months, &added), "add period")
		ok &&= same_date(added, fin.date_add_period({2024, 1, 31}, {1, .Months}))
		// a schedule: its dates read back from the handle
		sch: ^c.Finance_Schedule
		check(&ok, c.wotan_finance_make_schedule(cd(2024, 3, 15), cd(2026, 3, 15), 6, .Months, TARGET, .ModifiedFollowing, .ModifiedFollowing, .Backward, 0, {}, {}, &sch), "schedule")
		lsch := fin.make_schedule({2024, 3, 15}, {2026, 3, 15}, {6, .Months}, lt)
		sn: i64
		sd := c.wotan_finance_schedule_get_dates(sch, &sn)
		ok &&= sn == i64(len(lsch.dates)) && sn == 5
		for d, i in lsch.dates {ok &&= same_date(sd[i], d)}
		ok &&= c.wotan_finance_schedule_get_calendar(sch) == TARGET
		rs, re: c.Core_Date
		check(&ok, c.wotan_finance_schedule_reference_period(sch, 1, &rs, &re), "reference period")
		lrs, lre := fin.schedule_reference_period(lsch, 1)
		ok &&= same_date(rs, lrs) && same_date(re, lre)
		c.wotan_finance_schedule_free(sch)
		fin.free_schedule(&lsch)
		// swap conventions: a struct holding periods, by pointer
		conv := c.Finance_SwapConventions{calendar = TARGET, settlement_days = 2, fixed_tenor = {1, .Years}, fixed_convention = .ModifiedFollowing, fixed_day_count = .THIRTY_360, float_tenor = {6, .Months}, float_convention = .ModifiedFollowing, float_day_count = .ACT_360, fixing_days = 2, indexed_coupons = 1}
		lconv := fin.SwapConventions{calendar = lt, settlement_days = 2, fixed_tenor = {1, .Years}, fixed_convention = .ModifiedFollowing, fixed_day_count = .THIRTY_360, float_tenor = {6, .Months}, float_convention = .ModifiedFollowing, float_day_count = .ACT_360, fixing_days = 2, indexed_coupons = true}
		spot: c.Core_Date
		check(&ok, c.wotan_finance_swap_spot_date(&conv, cd(2024, 12, 23), &spot), "spot date")
		ok &&= same_date(spot, fin.swap_spot_date(lconv, {2024, 12, 23}))
		ok &&= c.wotan_finance_swap_spot_date(nil, cd(2024, 12, 23), &spot) == .Invalid_Argument
		bad_conv := conv
		bad_conv.fixed_tenor.unit = c.Finance_TimeUnit(9)
		ok &&= c.wotan_finance_swap_spot_date(&bad_conv, cd(2024, 12, 23), &spot) == .Invalid_Argument
		swap: ^c.Finance_DatedSwap
		check(&ok, c.wotan_finance_make_dated_swap(&conv, cd(2025, 1, 6), 5, .Years, 0.025, 1e6, .Payer, 0, &swap), "dated swap")
		lswap := fin.make_dated_swap(lconv, {2025, 1, 6}, {5, .Years}, 0.025, 1e6, .Payer, 0)
		last: c.Core_Date
		check(&ok, c.wotan_finance_dated_swap_last_relevant_date(swap, &last), "last date")
		ok &&= same_date(last, fin.dated_swap_last_relevant_date(lswap))
		c.wotan_finance_datedswap_free(swap)
		fin.free_dated_swap(&lswap)
		// a curve bootstrapped on dates from deposits and swaps (quotes hold periods)
		quotes := []c.Finance_CurveQuote{{.Deposit, {6, .Months}, 0.030}, {.Swap, {2, .Years}, 0.028}, {.Swap, {5, .Years}, 0.027}}
		lquotes := []fin.CurveQuote{{.Deposit, {6, .Months}, 0.030}, {.Swap, {2, .Years}, 0.028}, {.Swap, {5, .Years}, 0.027}}
		curve: ^c.Finance_YieldCurve
		check(&ok, c.wotan_finance_bootstrap_yield_curve_dated(cd(2024, 12, 23), raw_data(quotes), 3, &conv, nil, .LinearZero, &curve), "dated bootstrap")
		lcurve := fin.bootstrap_yield_curve_dated({2024, 12, 23}, lquotes, lconv)
		df: f64
		check(&ok, c.wotan_finance_yield_curve_discount_factor_date(curve, cd(2027, 6, 30), &df), "discount on a date")
		ok &&= df == fin.yield_curve_discount_factor_date(&lcurve, {2027, 6, 30}) && df > 0.9 && df < 1
		// complex functions
		z: c.Complex
		check(&ok, c.wotan_finance_cmath_exp({0.3, 1.2}, &z), "cmath exp")
		lz := fin.cmath_exp(complex(0.3, 1.2))
		ok &&= z.re == real(lz) && z.im == imag(lz)
		// Sobol points with u64 seeds
		sob: ^c.Finance_SobolSequence
		check(&ok, c.wotan_finance_make_sobol(3, 5, 123456789, &sob), "sobol")
		lsob := fin.make_sobol(3, 5, 123456789)
		pt, lpt: [3]f64
		for _ in 0 ..< 4 {
			check(&ok, c.wotan_finance_sobol_next(sob, &pt[0], 3), "sobol next")
			fin.sobol_next(&lsob, lpt[:])
			ok &&= _bits_equal(pt[:], lpt[:])
		}
		ok &&= c.wotan_finance_sobol_next(sob, &pt[0], 2) == .Invalid_Argument // room for 2 of 3
		check(&ok, c.wotan_finance_sobol_skip_to(sob, (1 << 32) - 1), "sobol skip")
		ok &&= c.wotan_finance_sobol_next(sob, &pt[0], 3) == .Invalid_Argument // past the sequence's end
		ok &&= c.wotan_finance_make_sobol(0, 0, 0, &sob) == .Invalid_Argument
		c.wotan_finance_sobolsequence_free(sob)
		fin.free_sobol(&lsob)
		// a rolling volatility: the column as an array
		prices: [40]f64
		for &v, i in prices {v = 100 * math.exp(0.01 * math.sin(f64(i)) + 0.001 * f64(i))}
		frame: ^c.Core_Dataframe
		c.wotan_core_dataframe_new(&frame)
		c.wotan_core_dataframe_add_f64(frame, "close", &prices[0], 40)
		rv: ^c.Array_F64
		check(&ok, c.wotan_finance_rolling_volatility(frame, "close", 10, 5, 252, &rv), "rolling volatility")
		lcol := fin.rolling_volatility(&frame.df, "close", 10, 5, 252)
		lvals := ([^]f64)(lcol.data)[:lcol.len]
		ok &&= rv != nil && len(rv.data) == 40
		for v, i in lvals {
			if i < len(lcol.nulls) && lcol.nulls[i] {ok &&= math.is_nan(rv.data[i])} else {ok &&= rv.data[i] == v}
		}
		wc.destroy_column(&lcol)
		c.wotan_array_f64_free(rv)
		c.wotan_core_dataframe_free(frame)
		// rate curves: flat, a yield curve, a C discount function
		disc :: proc "c" (t: f64, user: rawptr) -> f64 {return math.exp(-(^f64)(user)^ * t)}
		r0 := 0.031
		kinds := []c.Finance_Rate_Curve{{kind = .Flat, rate = 0.031}, {kind = .Yield_Curve, curve = curve}, {kind = .Discount_Fn, fn = disc, user_data = &r0}}
		lkinds := []fin.Rate_Curve{0.031, &lcurve, fin.Discount_Curve{proc(t: f64, user: rawptr) -> f64 {return math.exp(-(^f64)(user)^ * t)}, &r0}}
		for &k, i in kinds {
			p, fw: f64
			check(&ok, c.wotan_finance_rate_curve_discount(&k, 2.5, &p), "rate curve discount")
			check(&ok, c.wotan_finance_rate_curve_forward(&k, 2.5, &fw), "rate curve forward")
			ok &&= p == fin.rate_curve_discount(lkinds[i], 2.5) && fw == fin.rate_curve_forward(lkinds[i], 2.5)
		}
		ok &&= c.wotan_finance_rate_curve_discount(&kinds[2], 1, nil) == .Invalid_Argument
		bad_kinds := []c.Finance_Rate_Curve{{kind = .Yield_Curve}, {kind = .Discount_Fn}, {kind = c.Finance_Rate_Curve_Kind(5)}}
		for &k in bad_kinds {
			p: f64
			ok &&= c.wotan_finance_rate_curve_discount(&k, 1, &p) == .Invalid_Argument
		}
		p: f64
		ok &&= c.wotan_finance_rate_curve_discount(nil, 1, &p) == .Invalid_Argument
		c.wotan_finance_yieldcurve_free(curve)
		fin.free_yield_curve(&lcurve)
		expect(&passed, &total, ok, "dates and the new generator kinds from C: business days (TARGET, US, joint), adjustments, advances, IMM and Easter dates, day counts, a schedule read back, swap conventions as a struct of periods (spot date, dated swap), a dated curve bootstrap, complex exp, Sobol points with u64 seeds, a rolling volatility as an array and rate curves (flat, yield curve, C discount function) give the library's results; invalid dates, calendar bits, curve kinds, enums inside structs and short arrays are refused")
	}
	// 35. dated and inflation-linked bonds and backtests from C: a dated bond
	// holding a schedule handle (prices, yield, cashflows, a curve price), a
	// CPI index built from C with a bootstrapped zero inflation curve (fixings,
	// swap rates, an inflation-linked bond), and backtests run with C
	// strategies (the library's SMA crossover with a limit order, an
	// inverse-volatility portfolio) give the library's results; contexts
	// outside a run, unknown symbols, bad periods and a failing strategy are
	// refused
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		TARGET := u32(1) << u32(fin.CalendarMarket.TARGET)
		lt := fin.Calendar{.TARGET}
		// --- a dated bond: 4% annual coupons, 2024-03-15 to 2034-03-15
		sch: ^c.Finance_Schedule
		check(&ok, c.wotan_finance_make_schedule({2024, 3, 15}, {2034, 3, 15}, 1, .Years, TARGET, .Unadjusted, .Unadjusted, .Backward, 0, {}, {}, &sch), "bond schedule")
		lsch := fin.make_schedule({2024, 3, 15}, {2034, 3, 15}, {1, .Years}, lt, .Unadjusted, .Unadjusted)
		bond := c.Finance_DatedBond{100, 0.04, sch, .ACT_ACT_ICMA, .Following, 2}
		lbond := fin.DatedBond{100, 0.04, lsch, .ACT_ACT_ICMA, .Following, 2}
		settle := wc.Date{2025, 7, 1}
		clean, y: f64
		check(&ok, c.wotan_finance_dated_bond_clean_price(&bond, 0.035, {2025, 7, 1}, &clean), "bond clean price")
		ok &&= clean == fin.dated_bond_clean_price(lbond, 0.035, settle) && clean > 100
		check(&ok, c.wotan_finance_dated_bond_yield(&bond, clean, {2025, 7, 1}, &y), "bond yield")
		ok &&= y == fin.dated_bond_yield(lbond, clean, settle) && math.abs(y - 0.035) < 1e-9
		cfs: ^c.Finance_DatedCashFlow_Array
		check(&ok, c.wotan_finance_dated_bond_cashflows(&bond, &cfs), "bond cashflows")
		lcfs := fin.dated_bond_cashflows(lbond)
		ok &&= c.wotan_finance_datedcashflow_array_count(cfs) == i64(len(lcfs))
		for lc, i in lcfs {
			cf: c.Finance_DatedCashFlow
			c.wotan_finance_datedcashflow_array_get(cfs, i64(i), &cf)
			ok &&= cf.amount == lc.amount && cf.payment_date == c.Core_Date{lc.payment_date.year, lc.payment_date.month, lc.payment_date.day}
		}
		c.wotan_finance_datedcashflow_array_free(cfs)
		delete(lcfs)
		curve: ^c.Finance_YieldCurve
		conv := c.Finance_SwapConventions{calendar = TARGET, settlement_days = 2, fixed_tenor = {1, .Years}, fixed_convention = .ModifiedFollowing, fixed_day_count = .THIRTY_360, float_tenor = {6, .Months}, float_convention = .ModifiedFollowing, float_day_count = .ACT_360}
		quotes := []c.Finance_CurveQuote{{.Deposit, {6, .Months}, 0.030}, {.Swap, {3, .Years}, 0.032}, {.Swap, {10, .Years}, 0.036}}
		check(&ok, c.wotan_finance_bootstrap_yield_curve_dated({2025, 7, 1}, raw_data(quotes), 3, &conv, nil, .LinearZero, &curve), "curve")
		pr: c.Finance_BondPriceResult
		check(&ok, c.wotan_finance_price_dated_bond(&bond, curve, {2025, 7, 1}, &pr), "bond on a curve")
		lpr := fin.price_dated_bond(lbond, &curve.value, settle)
		ok &&= pr.clean_price == lpr.clean_price && pr.yield_to_maturity == lpr.yield_to_maturity
		no_sch := bond
		no_sch.schedule = nil
		ok &&= c.wotan_finance_dated_bond_clean_price(&no_sch, 0.035, {2025, 7, 1}, &clean) == .Invalid_Argument
		// --- inflation: fixings Jan 2024 - Jun 2025, a curve from zero-coupon swaps
		months: [18]c.Core_Date
		lmonths: [18]wc.Date
		values: [18]f64
		for i in 0 ..< 18 {
			months[i] = {2024 + i32(i / 12), i32(i % 12) + 1, 1}
			lmonths[i] = {months[i].year, months[i].month, 1}
			values[i] = 120 * math.pow(1.002, f64(i))
		}
		idx: ^c.Finance_CPIIndex
		check(&ok, c.wotan_finance_cpi_index_new(&months[0], 18, &values[0], 18, &idx), "cpi index")
		lidx := fin.CPIIndex{lmonths[:], values[:], nil}
		zq := []c.Finance_ZCISQuote{{{2, .Years}, 0.024}, {{5, .Years}, 0.023}, {{10, .Years}, 0.022}}
		lzq := []fin.ZCISQuote{{{2, .Years}, 0.024}, {{5, .Years}, 0.023}, {{10, .Years}, 0.022}}
		zc: ^c.Finance_ZeroInflationCurve
		check(&ok, c.wotan_finance_bootstrap_zero_inflation_curve(idx, {2025, 9, 1}, {2025, 6, 1}, raw_data(zq), 3, 3, .Linear, TARGET, .ModifiedFollowing, .ACT_365, &zc), "inflation curve")
		lzc := fin.bootstrap_zero_inflation_curve(&lidx, {2025, 9, 1}, {2025, 6, 1}, lzq, 3, .Linear, lt)
		check(&ok, c.wotan_finance_cpi_index_set_curve(idx, zc), "set curve")
		lidx.curve = &lzc
		for d in ([]wc.Date{{2025, 3, 15}, {2027, 6, 1}, {2031, 11, 20}}) {
			f: f64
			check(&ok, c.wotan_finance_cpi_fixing(idx, {d.year, d.month, d.day}, &f), "cpi fixing")
			ok &&= f == fin.cpi_fixing(&lidx, d) && f > 100
		}
		fr: f64
		check(&ok, c.wotan_finance_zcis_fair_rate(1e6, 0.02, {2025, 9, 1}, {2030, 9, 2}, 3, .Linear, TARGET, .ModifiedFollowing, .ACT_365, idx, &fr), "zcis fair rate")
		lswap := fin.ZeroCouponInflationSwap{1e6, 0.02, {2025, 9, 1}, {2030, 9, 2}, 3, .Linear, lt, .ModifiedFollowing, .ACT_365}
		ok &&= fr == fin.zcis_fair_rate(lswap, &lidx)
		ilb := c.Finance_InflationLinkedBond{100, 0.01, 120, sch, .ACT_ACT_ICMA, .Following, 3, .Linear}
		lilb := fin.InflationLinkedBond{100, 0.01, 120, lsch, .ACT_ACT_ICMA, .Following, 3, .Linear}
		ip: f64
		check(&ok, c.wotan_finance_inflation_linked_bond_clean_price(&ilb, idx, curve, {2025, 7, 1}, &ip), "linker price")
		ok &&= ip == fin.inflation_linked_bond_clean_price(lilb, &lidx, &curve.value, settle)
		bad_months := months
		bad_months[5].day = 2
		bad_idx: ^c.Finance_CPIIndex
		ok &&= c.wotan_finance_cpi_index_new(&bad_months[0], 18, &values[0], 18, &bad_idx) == .Invalid_Argument && bad_idx == nil
		bad_months = months
		bad_months[7] = bad_months[8] // a gap
		ok &&= c.wotan_finance_cpi_index_new(&bad_months[0], 18, &values[0], 18, &bad_idx) == .Invalid_Argument
		c.wotan_finance_cpi_index_free(idx)
		c.wotan_finance_zeroinflationcurve_free(zc)
		fin.free_zero_inflation_curve(&lzc)
		c.wotan_finance_yieldcurve_free(curve)
		c.wotan_finance_schedule_free(sch)
		fin.free_schedule(&lsch)
		// --- backtests: two price series
		NB :: 120
		pa, pb: [NB]f64
		for i in 0 ..< NB {
			pa[i] = 100 + 8 * math.sin(f64(i) * 0.11) + 0.05 * f64(i)
			pb[i] = 50 + 3 * math.sin(f64(i) * 0.23 + 1) + 0.02 * f64(i)
		}
		frame: ^c.Core_Dataframe
		c.wotan_core_dataframe_new(&frame)
		c.wotan_core_dataframe_add_f64(frame, "A", &pa[0], NB)
		c.wotan_core_dataframe_add_f64(frame, "B", &pb[0], NB)
		syms := []cstring{"A", "B"}
		lsyms := []string{"A", "B"}
		// a strategy: the SMA crossover on A, and a limit order for B on bar 30
		Run :: struct {
			status:  c.Status,
			id:      i64,
			ost:     c.Finance_Order_Status,
			ctx:     ^c.Finance_Strategy_Context,
			bad_sma: c.Status,
		}
		strat :: proc "c" (ctx: ^c.Finance_Strategy_Context, user: rawptr) {
			r := (^Run)(user)
			r.ctx = ctx
			if s := c.wotan_finance_sma_crossover_strategy(ctx, "A", 5, 20, 0.5); s != .Ok {r.status = s}
			if c.wotan_finance_context_current_bar(ctx) == 30 {
				c.wotan_finance_context_submit_order(ctx, "B", .Buy, 100, .Limit, 49, 0, &r.id, &r.ost)
				r.bad_sma = c.wotan_finance_sma_crossover_strategy(ctx, "A", 20, 5, 0.5) // fast > slow
			}
		}
		lstrat :: proc(ctx: ^fin.StrategyContext) {
			fin.sma_crossover_strategy(ctx, "A", 5, 20, 0.5)
			if ctx.current_bar == 30 {fin.context_submit_order(ctx, {symbol = "B", side = .Buy, quantity = 100, order_type = .Limit, limit_price = 49})}
		}
		cfg := fin.BacktestConfig{100000, 0.001, 0.0005, 0.02, false}
		run: Run
		res: ^c.Finance_Backtest_Result
		check(&ok, c.wotan_finance_backtest_run(frame, raw_data(syms), 2, strat, &run, 100000, 0.001, 0.0005, 0.02, 0, &res), "backtest")
		lres := fin.backtest_run(&frame.df, lsyms, lstrat, cfg)
		ok &&= run.status == .Ok && run.bad_sma == .Invalid_Argument && run.ost == .Pending && run.id > 0
		en: i64
		eq := c.wotan_finance_backtest_result_get_equity_curve(res, &en)
		ok &&= en == NB && _bits_equal(eq[:en], lres.equity_curve)
		sm: c.Finance_Backtest_Summary
		check(&ok, c.wotan_finance_backtest_result_get_summary(res, &sm), "summary")
		ok &&= sm.total_return == lres.total_return && sm.sharpe_ratio == lres.sharpe_ratio && sm.total_trades == i64(lres.total_trades) && sm.total_trades >= 2
		ok &&= c.wotan_finance_backtest_result_count_fills(res) == i64(len(lres.trades))
		buf: [8]u8
		for t, i in lres.trades {
			fl: c.Finance_Backtest_Fill
			check(&ok, c.wotan_finance_backtest_result_get_fill(res, i64(i), &fl), "fill")
			ok &&= fl.fill_price == t.fill_price && fl.quantity == t.order.quantity && fl.fill_bar == i64(t.fill_time) && fl.order_id == i64(t.order_id)
			ok &&= c.wotan_finance_backtest_result_get_fill_symbol(res, i64(i), &buf[0], 8) == 1 && buf[0] == t.order.symbol[0]
		}
		// the context is only valid during the strategy's call
		ok &&= c.wotan_finance_context_current_bar(run.ctx) == -1
		cash: f64
		ok &&= c.wotan_finance_context_cash(run.ctx, &cash) == .Invalid_Argument
		plotted: i32
		check(&ok, c.wotan_finance_plot_equity_curve(res, "demo_files/capi_backtest_equity.png", &plotted), "equity plot")
		ok &&= plotted == 1
		c.wotan_finance_backtest_result_free(res)
		delete(lres.equity_curve)
		delete(lres.trades)
		// a portfolio strategy: inverse-volatility weights every 10 bars
		pstrat :: proc "c" (ctx: ^c.Finance_Strategy_Context, out: [^]f64, n: i64, user: rawptr) -> i32 {
			if c.wotan_finance_context_current_bar(ctx) < 25 {return 1} // no weights yet: stay in cash
			return 1 if c.wotan_finance_portfolio_inverse_volatility(ctx, 20, out, n) == .Ok else 0
		}
		lpstrat :: proc(ctx: ^fin.StrategyContext, alloc: runtime.Allocator) -> map[string]f64 {
			if ctx.current_bar < 25 {return make(map[string]f64, alloc)}
			return fin.portfolio_inverse_volatility(ctx, alloc, 20)
		}
		check(&ok, c.wotan_finance_backtest_portfolio_run(frame, raw_data(syms), 2, pstrat, nil, 10, 100000, 0.001, 0.0005, 0.02, 0, &res), "portfolio backtest")
		lres = fin.backtest_portfolio_run(&frame.df, lsyms, lpstrat, 10, cfg)
		eq = c.wotan_finance_backtest_result_get_equity_curve(res, &en)
		ok &&= en == NB && _bits_equal(eq[:en], lres.equity_curve) && c.wotan_finance_backtest_result_count_fills(res) == i64(len(lres.trades)) && len(lres.trades) > 2
		c.wotan_finance_backtest_result_free(res)
		delete(lres.equity_curve)
		delete(lres.trades)
		// refusals: a failing portfolio strategy, an unknown symbol, no strategy, a zero rebalance period
		fail :: proc "c" (ctx: ^c.Finance_Strategy_Context, out: [^]f64, n: i64, user: rawptr) -> i32 {return 0}
		ok &&= c.wotan_finance_backtest_portfolio_run(frame, raw_data(syms), 2, fail, nil, 10, 100000, 0, 0, 0, 0, &res) == .Failed && res == nil
		unknown := []cstring{"A", "C"}
		ok &&= c.wotan_finance_backtest_run(frame, raw_data(unknown), 2, strat, &run, 100000, 0, 0, 0, 0, &res) == .Invalid_Argument
		ok &&= c.wotan_finance_backtest_run(frame, raw_data(syms), 2, strat, &run, 100000, 0, 0, 0, 1, &res) == .Invalid_Argument // intrabar without OHLC columns
		ok &&= c.wotan_finance_backtest_run(frame, raw_data(syms), 2, nil, nil, 100000, 0, 0, 0, 0, &res) == .Invalid_Argument
		ok &&= c.wotan_finance_backtest_portfolio_run(frame, raw_data(syms), 2, pstrat, nil, 0, 100000, 0, 0, 0, 0, &res) == .Invalid_Argument
		c.wotan_core_dataframe_free(frame)
		expect(&passed, &total, ok, "dated and inflation-linked bonds and backtests from C: a dated bond holding a schedule handle (clean price, yield, cashflows, a curve price), a CPI index made from C with a bootstrapped zero inflation curve (fixings, a swap's fair rate, a linker's price) and backtests with C strategies (the library's SMA crossover plus a limit order; inverse-volatility weights every 10 bars) give the library's results; a bond without a schedule, months that are not consecutive firsts, stale contexts, unknown symbols, intrabar without OHLC columns, fast > slow, a zero rebalance period and a failing strategy are refused")
	}
	// 36. bayes models from C: conjugate updates with stats distributions;
	// SMC, LOO moment matching, power-scaling sensitivity and sequences,
	// simulation-based calibration and k-fold cross-validation of models
	// written as C callbacks give the library's results bit for bit (the same
	// callbacks reached through Odin procedures); SMC's log evidence matches
	// the closed form; a GLM's own SMC model runs; bad dimensions, draws,
	// folds and missing callbacks are refused
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		lib_seed :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		state: rand.Default_Random_State
		// conjugate updates: a Beta prior on a success rate, a normal mean
		post: c.Bayes_Stats_Beta
		check(&ok, c.wotan_bayes_binomial_posterior(2, 3, 7, 20, &post), "binomial posterior")
		lpost, _ := by.binomial_posterior({2, 3}, 7, 20)
		ok &&= post.a == lpost.a && post.b == lpost.b && post.a == 9 && post.b == 16
		lo, hi: f64
		check(&ok, c.wotan_bayes_hdi_beta(9, 16, 0.9, &lo, &hi), "hdi beta")
		llo, lhi, _ := by.hdi_beta({9, 16}, 0.9)
		ok &&= lo == llo && hi == lhi && lo < 0.36 && hi > 0.36
		// the model: y_i ~ N(mu, 1), mu ~ N(0, 3^2)
		Y :: [8]f64{0.8, 1.9, 1.2, 0.4, 1.6, 2.2, 0.9, 1.3}
		Model :: struct {
			y:   [8]f64,
			lcg: u64,
		}
		unif :: proc "contextless" (m: ^Model) -> f64 {
			m.lcg = m.lcg * 6364136223846793005 + 1442695040888963407
			return (f64(m.lcg >> 11) + 0.5) / 9007199254740992.0
		}
		gauss :: proc "contextless" (m: ^Model) -> f64 {
			u, v := unif(m), unif(m)
			return math.sqrt(-2 * math.ln(u)) * math.cos(2 * math.PI * v)
		}
		lprior :: proc "c" (x: [^]f64, n: i64, g: [^]f64, gn: i64, d: rawptr) -> f64 {
			if gn > 0 {g[0] = -x[0] / 9}
			return -0.5 * math.ln(2 * math.PI * 9) - x[0] * x[0] / 18
		}
		llik :: proc "c" (x: [^]f64, n: i64, g: [^]f64, gn: i64, d: rawptr) -> f64 {
			m := (^Model)(d)
			s, gs := 0.0, 0.0
			for v in m.y {s += -0.5 * math.ln(2 * math.PI) - 0.5 * (v - x[0]) * (v - x[0]); gs += v - x[0]}
			if gn > 0 {g[0] = gs}
			return s
		}
		lpost_c :: proc "c" (x: [^]f64, n: i64, g: [^]f64, gn: i64, d: rawptr) -> f64 {
			g1, g2: f64
			a := lprior(x, n, &g1, gn, d)
			b := llik(x, n, &g2, gn, d)
			if gn > 0 {g[0] = g1 + g2}
			return a + b
		}
		draw :: proc "c" (x: [^]f64, n: i64, d: rawptr) {x[0] = 3 * gauss((^Model)(d))}
		llik_i :: proc "c" (x: [^]f64, n: i64, i: i64, d: rawptr) -> f64 {
			v := (^Model)(d).y[i]
			return -0.5 * math.ln(2 * math.PI) - 0.5 * (v - x[0]) * (v - x[0])
		}
		lprior_v :: proc "c" (x: [^]f64, n: i64, d: rawptr) -> f64 {return lprior(x, n, nil, 0, d)}
		llik_v :: proc "c" (x: [^]f64, n: i64, d: rawptr) -> f64 {return llik(x, n, nil, 0, d)}
		// the same callbacks for the library, through Odin procedures
		o_prior :: proc(x, g: []f64, d: rawptr) -> f64 {return lprior(raw_data(x), i64(len(x)), raw_data(g), i64(len(g)), d)}
		o_lik :: proc(x, g: []f64, d: rawptr) -> f64 {return llik(raw_data(x), i64(len(x)), raw_data(g), i64(len(g)), d)}
		o_post :: proc(x, g: []f64, d: rawptr) -> f64 {return lpost_c(raw_data(x), i64(len(x)), raw_data(g), i64(len(g)), d)}
		o_draw :: proc(x: []f64, d: rawptr) {draw(raw_data(x), i64(len(x)), d)}
		o_llik_i :: proc(x: []f64, i: int, d: rawptr) -> f64 {return llik_i(raw_data(x), i64(len(x)), i64(i), d)}
		o_prior_v :: proc(x: []f64, d: rawptr) -> f64 {return lprior_v(raw_data(x), i64(len(x)), d)}
		o_lik_v :: proc(x: []f64, d: rawptr) -> f64 {return llik_v(raw_data(x), i64(len(x)), d)}
		// SMC: C callbacks against the library with the same callbacks; the log evidence in closed form
		{
			cm, lm := Model{Y, 99}, Model{Y, 99}
			cbs := c.Bayes_Smc_Callbacks{lprior, llik, draw, &cm}
			smodel: ^c.Bayes_Smc_Model
			check(&ok, c.wotan_bayes_smc_model_new(&cbs, &smodel), "smc model")
			so: c.Bayes_Smc_Options
			c.wotan_bayes_smc_options_init(&so)
			so.particles = 400
			so.runs = 3
			so.serial = 1
			res: ^c.Bayes_Smc_Result
			c.wotan_set_seed(7)
			check(&ok, c.wotan_bayes_smc(smodel, 1, &so, &res), "smc")
			lres: by.Smc_Result
			lok: bool
			{
				context.random_generator = lib_seed(&state, 7)
				lres, lok = by.smc({o_prior, o_lik, o_draw, &lm}, 1, {particles = 400, runs = 3, serial = true})
			}
			ok &&= lok && res != nil && res.value.log_evidence == lres.log_evidence && _bits_equal(res.value.run_log_evidence, lres.run_log_evidence)
			// log p(y) of y ~ N(0, I + 9 11'): det = 1 + 9n, y'S^-1 y = y'y - 9 (sum y)^2 / (1 + 9n)
			yy, sy := 0.0, 0.0
			for v in Y {yy += v * v; sy += v}
			exact := -4 * math.ln(2 * math.PI) - 0.5 * math.ln(1 + 72.0) - 0.5 * (yy - 9 * sy * sy / 73)
			ok &&= math.abs(res.value.log_evidence - exact) < 0.1
			ok &&= c.wotan_bayes_smc(smodel, 2, &so, &res) == .Ok // a C model takes any dim
			c.wotan_bayes_smc_result_free(res)
			by.smc_destroy(&lres)
			bad := c.Bayes_Smc_Callbacks{lprior, nil, draw, nil}
			bm: ^c.Bayes_Smc_Model
			ok &&= c.wotan_bayes_smc_model_new(&bad, &bm) == .Invalid_Argument && bm == nil
			c.wotan_bayes_smc_model_free(smodel)
		}
		// posterior draws on the unconstrained scale: 200 quantiles of the exact N(m, s^2)
		S :: 200
		prec := 1.0 / 9 + 8
		pm := 0.0
		for v in Y {pm += v}
		pm /= prec
		ps := math.sqrt(1 / prec)
		upars: [S]f64
		for &u, i in upars {u = pm + ps * st.normal_ppf(st.Normal{0, 1}, (f64(i) + 0.5) / S)}
		// LOO moment matching
		{
			cm, lm := Model{Y, 0}, Model{Y, 0}
			lcb := c.Bayes_Loo_Callbacks{lpost_c, llik_i, &cm}
			lmod: ^c.Bayes_Loo_Model
			check(&ok, c.wotan_bayes_loo_model_new(&lcb, &lmod), "loo model")
			res: ^c.Bayes_Loo_Result
			check(&ok, c.wotan_bayes_loo_moment_match(lmod, &upars[0], S, 1, 8, nil, 0, nil, 0, nil, &res), "loo mm")
			lres, lok := by.loo_moment_match({o_post, o_llik_i, &lm}, upars[:], 1, 8)
			ok &&= lok && res != nil && res.value.elpd == lres.elpd && _bits_equal(res.value.pointwise, lres.pointwise)
			ok &&= c.wotan_bayes_loo_moment_match(lmod, &upars[0], S - 1, 2, 8, nil, 0, nil, 0, nil, &res) == .Invalid_Argument // 199 values for dim 2
			ok &&= c.wotan_bayes_loo_moment_match(lmod, &upars[0], S, 1, 8, &upars[0], 7, nil, 0, nil, &res) == .Invalid_Argument // log_lik of another size
			by.loo_destroy(&lres)
			c.wotan_bayes_loo_model_free(lmod)
		}
		// power-scaling sensitivity and a sequence
		{
			cm, lm := Model{Y, 0}, Model{Y, 0}
			pcb := c.Bayes_Powerscale_Callbacks{lpost_c, lprior_v, llik_v, nil, 0, &cm}
			pmod: ^c.Bayes_Powerscale_Model
			check(&ok, c.wotan_bayes_powerscale_model_new(&pcb, &pmod), "powerscale model")
			lmodel := by.Powerscale_Model{log_density = o_post, log_prior = o_prior_v, log_lik = o_lik_v, data = &lm}
			sens: ^c.Bayes_Powerscale_Sensitivity_Result
			check(&ok, c.wotan_bayes_powerscale_sensitivity_model(pmod, &upars[0], S, 1, nil, nil, &sens), "sensitivity")
			lsens, lok := by.powerscale_sensitivity_model(lmodel, upars[:], 1)
			ok &&= lok && _bits_equal(sens.value.prior, lsens.prior) && _bits_equal(sens.value.likelihood, lsens.likelihood)
			ok &&= c.wotan_bayes_powerscale_sensitivity_result_get_k_hat(sens, 0, 1) == lsens.k_hat[0][1] && int(c.wotan_bayes_powerscale_sensitivity_result_get_diagnosis(sens, 0)) == int(lsens.diagnosis[0])
			ok &&= math.is_nan(c.wotan_bayes_powerscale_sensitivity_result_get_k_hat(sens, 2, 0))
			seq: ^c.Bayes_Powerscale_Sequence_Result
			check(&ok, c.wotan_bayes_powerscale_sequence_model(pmod, &upars[0], S, 1, 0, 0, nil, &seq), "sequence")
			lseq, sok := by.powerscale_sequence_model(lmodel, upars[:], 1)
			ok &&= sok
			for comp in 0 ..= 1 {
				n: i64
				m := c.wotan_bayes_powerscale_sequence_result_get_stat(seq, .Mean, i64(comp), &n)
				ok &&= n == i64(len(lseq.mean[comp])) && n > 0 && _bits_equal(m[:n], lseq.mean[comp])
				k := c.wotan_bayes_powerscale_sequence_result_get_stat(seq, .K_Hat, i64(comp), &n)
				ok &&= _bits_equal(k[:n], lseq.k_hat[comp])
			}
			mm: ^c.Bayes_Powerscale_Mm
			check(&ok, c.wotan_bayes_powerscale_moment_match(pmod, &upars[0], S, 1, 0, 0.5, nil, &mm), "powerscale mm")
			lmm, mok := by.powerscale_moment_match(lmodel, upars[:], 1, 0, 0.5)
			ok &&= mok && _bits_equal(mm.value.weights, lmm.weights) && mm.value.k_hat == lmm.k_hat
			ok &&= c.wotan_bayes_powerscale_moment_match(pmod, &upars[0], S, 1, 2, 0.5, nil, &mm) == .Invalid_Argument
			c.wotan_bayes_powerscale_sensitivity_result_free(sens)
			c.wotan_bayes_powerscale_sequence_result_free(seq)
			c.wotan_bayes_powerscale_mm_free(mm)
			by.powerscale_sensitivity_destroy(&lsens)
			by.powerscale_sequence_destroy(&lseq)
			by.powerscale_mm_destroy(&lmm)
			c.wotan_bayes_powerscale_model_free(pmod)
		}
		// simulation-based calibration of the conjugate model with exact posterior draws
		{
			Sim :: struct {
				m: Model,
				y: [5]f64,
				buf: [100]f64,
			}
			s_prior :: proc "c" (th: [^]f64, n: i64, d: rawptr) {th[0] = 3 * gauss(&(^Sim)(d).m)}
			s_sim :: proc "c" (th: [^]f64, n: i64, y: [^]f64, yn: i64, d: rawptr) {for i in 0 ..< yn {y[i] = th[0] + gauss(&(^Sim)(d).m)}}
			s_post :: proc "c" (y: [^]f64, yn: i64, d: rawptr, out_n: ^i64) -> [^]f64 {
				s := (^Sim)(d)
				p := 1.0 / 9 + f64(yn)
				mu := 0.0
				for i in 0 ..< yn {mu += y[i]}
				mu /= p
				for &v in s.buf {v = mu + math.sqrt(1 / p) * gauss(&s.m)}
				out_n^ = 100
				return &s.buf[0]
			}
			o_sprior :: proc(th: []f64, d: rawptr) {s_prior(raw_data(th), i64(len(th)), d)}
			o_ssim :: proc(th, y: []f64, d: rawptr) {s_sim(raw_data(th), i64(len(th)), raw_data(y), i64(len(y)), d)}
			o_spost :: proc(y: []f64, d: rawptr, a: runtime.Allocator) -> ([]f64, bool) {
				n: i64
				p := s_post(raw_data(y), i64(len(y)), d, &n)
				out := make([]f64, n, a)
				copy(out, p[:n])
				return out, true
			}
			cs, ls := Sim{m = {lcg = 5}}, Sim{m = {lcg = 5}}
			scb := c.Bayes_Sbc_Callbacks{1, 5, s_prior, s_sim, s_post, &cs}
			res: ^c.Bayes_Sbc_Result
			check(&ok, c.wotan_bayes_sbc(&scb, 40, 1, 5, &res), "sbc")
			lres, lok := by.sbc({dim = 1, n = 5, data = &ls, prior = o_sprior, simulate = o_ssim, posterior = o_spost}, 40, 1, 5)
			ok &&= lok && res != nil && len(res.value.ranks) == 40 && slice.equal(res.value.ranks, lres.ranks) && _bits_equal(res.value.p_value, lres.p_value)
			ok &&= c.wotan_bayes_sbc(&scb, 0, 1, 5, &res) == .Invalid_Argument
			by.sbc_destroy(&lres)
		}
		// k-fold cross-validation with the exact posterior of the training rows
		{
			K_Ctx :: struct {y: [8]f64, buf: [8 * 100]f64}
			k_fit :: proc "c" (train: [^]i64, ntr: i64, test: [^]i64, nte: i64, d: rawptr, out_n: ^i64) -> [^]f64 {
				k := (^K_Ctx)(d)
				p := 1.0 / 9 + f64(ntr)
				mu := 0.0
				for i in 0 ..< ntr {mu += k.y[train[i]]}
				mu /= p
				for s in 0 ..< 100 {
					th := mu + math.sqrt(1 / p) * (f64(s) - 49.5) / 30
					for t in 0 ..< nte {
						v := k.y[test[t]]
						k.buf[i64(s) * nte + t] = -0.5 * math.ln(2 * math.PI) - 0.5 * (v - th) * (v - th)
					}
				}
				out_n^ = 100
				return &k.buf[0]
			}
			o_kfit :: proc(train, test: []int, d: rawptr, a: runtime.Allocator) -> ([]f64, bool) {
				n: i64
				p := k_fit(raw_data(transmute([]i64)train), i64(len(train)), raw_data(transmute([]i64)test), i64(len(test)), d, &n)
				out := make([]f64, n * i64(len(test)), a)
				copy(out, p[:len(out)])
				return out, true
			}
			kc, lk := K_Ctx{y = Y}, K_Ctx{y = Y}
			folds := [8]i64{0, 1, 2, 3, 0, 1, 2, 3}
			lfolds := []int{0, 1, 2, 3, 0, 1, 2, 3}
			res: ^c.Bayes_Loo_Result
			check(&ok, c.wotan_bayes_kfold(&folds[0], 8, k_fit, &kc, &res), "kfold")
			lres, lok := by.kfold(lfolds, o_kfit, &lk)
			ok &&= lok && res != nil && res.value.elpd == lres.elpd && _bits_equal(res.value.pointwise, lres.pointwise)
			c.wotan_bayes_loo_result_free(res)
			by.loo_destroy(&lres)
			bad := [8]i64{0, 1, 2, 3, 0, 1, 2, 9}
			ok &&= c.wotan_bayes_kfold(&bad[0], 8, k_fit, &kc, &res) == .Invalid_Argument
		}
		expect(&passed, &total, ok, "bayes models from C: conjugate updates with stats distributions (Beta posterior and HDI); SMC, LOO moment matching, power-scaling sensitivity, sequences and moment matching, SBC and k-fold cross-validation of models written as C callbacks give the library's results bit for bit, and SMC's log evidence matches the closed form; missing callbacks, draws and log likelihoods of the wrong size, a third power-scaling component, zero simulations and out-of-range folds are refused")
	}
	// 37. analytics windows and fitted parameters from C: rolling and EWM
	// aggregations over a DataFrame (one, several, every column type), the
	// EWM column statistics, rolling and EWM PCAs, the covariance and PCA
	// transforms of nested arrays, VAR impulse responses, GARCH error
	// quantiles and the fitted parameters of GARCH and Holt-Winters fits,
	// each against the library on the same data
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		X := [12]f64{1.5, 2.25, math.nan_f64(), 3.0, 2.0, 4.5, 3.75, 5.0, 4.25, 6.0, 5.5, 7.25}
		Y := [12]f64{0.5, 1.0, 1.75, 1.25, 2.5, 2.0, 3.25, 2.75, 4.0, 3.5, 4.75, 5.0}
		N := [12]i64{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8}
		B := [12]i32{1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0}
		S := [12]cstring{"b", "a", "d", "c", "f", "e", "h", "g", "j", "i", "l", "k"}
		df: ^c.Core_Dataframe
		check(&ok, c.wotan_core_dataframe_new(&df), "frame")
		check(&ok, c.wotan_core_dataframe_add_f64(df, "x", &X[0], 12), "x")
		check(&ok, c.wotan_core_dataframe_add_f64(df, "y", &Y[0], 12), "y")
		check(&ok, c.wotan_core_dataframe_add_i64(df, "n", &N[0], 12), "n")
		check(&ok, c.wotan_core_dataframe_add_bool(df, "b", &B[0], 12), "b")
		check(&ok, c.wotan_core_dataframe_add_string(df, "s", &S[0], 12), "s")
		lw :: proc(df: ^c.Core_Dataframe, col: string, window, minp: int, centered := false) -> an.RollingWindow {
			return {df = &df.df, column = col, window = window, min_periods = minp, centered = centered}
		}
		// one aggregation per column type, against the library's column
		Case :: struct {col: cstring, kind: c.Core_Aggregation_Kind, other: cstring, q, alpha: f64, centered: i32}
		cases := []Case {
			{"x", .Mean, nil, 0, 0, 0}, {"x", .Median, nil, 0, 0, 1}, {"x", .Quantile, nil, 0.25, 0, 0}, {"x", .Var, nil, 0, 0, 0},
			{"x", .Cov, "y", 0, 0, 0}, {"x", .Corr, "y", 0, 0, 1}, {"x", .EWM_Std, nil, 0, 0.3, 0}, {"x", .EWM_Corr, "y", 0, 0.4, 0},
			{"n", .Sum, nil, 0, 0, 0}, {"n", .Max, nil, 0, 0, 1}, {"n", .Mean, nil, 0, 0, 0}, {"n", .Cov, "x", 0, 0, 0}, {"x", .EWM_Cov, "n", 0, 0.3, 0},
			{"b", .Sum, nil, 0, 0, 0}, {"b", .Mean, nil, 0, 0, 0}, {"s", .Min, nil, 0, 0, 0}, {"s", .Count, nil, 0, 0, 0}, {"s", .Mean, nil, 0, 0, 0},
		}
		for k in cases {
			win := c.Analytics_Rolling_Window{df, k.col, 3, 2, k.centered}
			agg := c.Core_Aggregator{name = "out", kind = k.kind, other = k.other, quantile = k.q, alpha = k.alpha}
			res: ^c.Core_Dataframe
			if c.wotan_analytics_rolling_apply(&win, &agg, &res) != .Ok || res == nil || len(res.df.columns) != 1 {
				ok = false
				fmt.println("rolling_apply", k)
				continue
			}
			lagg := wc.Aggregator{name = "out", kind = wc.AggregationKind(k.kind), other = string(k.other), quantile = k.q, alpha = k.alpha}
			lcol := an.rolling_apply(lw(df, string(k.col), 3, 2, k.centered != 0), lagg)
			ok &&= _same_column(&res.df.columns[0], &lcol) && res.df.columns[0].name == "out" && res.df.rows == 12
			wc.destroy_column(&lcol)
			c.wotan_core_dataframe_free(res)
		}
		// several at once, and a window longer than the frame (the reservation
		// is capped at the rows: no 2^62-value allocation)
		{
			win := c.Analytics_Rolling_Window{df, "x", 1 << 62, 1, 1}
			aggs := [3]c.Core_Aggregator{{name = "m", kind = .Mean}, {name = "v", kind = .Var}, {name = "c", kind = .Count}}
			res: ^c.Core_Dataframe
			check(&ok, c.wotan_analytics_rolling_apply_many(&win, &aggs[0], 3, &res), "rolling_apply_many")
			if res != nil {
				ok &&= len(res.df.columns) == 3 && res.df.columns[1].name == "v"
				for a, i in aggs {
					l := an.rolling_apply(lw(df, "x", 30, 1, true), wc.Aggregator{name = string(a.name), kind = wc.AggregationKind(a.kind)})
					ok &&= _same_column(&res.df.columns[i], &l)
					wc.destroy_column(&l)
				}
				c.wotan_core_dataframe_free(res)
			}
			s, e: i64
			win.window = 4
			check(&ok, c.wotan_analytics_rolling_bounds(&win, 0, &s, &e), "bounds")
			ls, le := an.rolling_bounds(lw(df, "x", 4, 1, true), 0)
			ok &&= s == i64(ls) && e == i64(le) && s == 0 && e == 2
			ok &&= c.wotan_analytics_rolling_bounds(&win, 12, &s, &e) == .Invalid_Argument
		}
		// refusals
		{
			res: ^c.Core_Dataframe
			win := c.Analytics_Rolling_Window{df, "x", 3, 1, 0}
			dup := [2]c.Core_Aggregator{{name = "m", kind = .Mean}, {name = "m", kind = .Sum}}
			ok &&= c.wotan_analytics_rolling_apply_many(&win, &dup[0], 2, &res) == .Invalid_Argument
			bad := []c.Core_Aggregator{{name = "z", kind = .Cov, other = "nope"}, {name = "z", kind = .Cov, other = "s"}, {name = "z", kind = .EWM_Mean, alpha = 0}, {name = "z", kind = c.Core_Aggregation_Kind(99)}}
			for &a in bad {ok &&= c.wotan_analytics_rolling_apply(&win, &a, &res) == .Invalid_Argument}
			agg := c.Core_Aggregator{name = "z", kind = .Sum}
			win.window = -1
			ok &&= c.wotan_analytics_rolling_apply(&win, &agg, &res) == .Invalid_Argument
			win.window, win.column = 3, "missing"
			ok &&= c.wotan_analytics_rolling_apply(&win, &agg, &res) == .Invalid_Argument
			ok &&= res == nil
		}
		// the EWM column statistics with adjust (pandas' default)
		{
			win := c.Analytics_Rolling_Window{df, "x", 0, 2, 0}
			r := lw(df, "x", 0, 2)
			yc := wc.column(&df.df, "y")
			outs: [5]^c.Array_F64
			check(&ok, c.wotan_analytics_ewm_mean_column(&win, 0.3, 1, 0, &outs[0]), "ewm mean")
			check(&ok, c.wotan_analytics_ewm_var_column(&win, 0.3, 1, 0, 1, &outs[1]), "ewm var")
			check(&ok, c.wotan_analytics_ewm_std_column(&win, 0.3, 1, 1, 0, &outs[2]), "ewm std")
			check(&ok, c.wotan_analytics_ewm_cov_column(&win, "y", 0.3, 1, 0, 0, &outs[3]), "ewm cov")
			check(&ok, c.wotan_analytics_ewm_corr_column(&win, "y", 0.3, 1, 0, &outs[4]), "ewm corr")
			lc := [5]wc.Column {
				an.ewm_mean_column(r, 0.3, true, false),
				an.ewm_var_column(r, 0.3, true, false, true),
				an.ewm_std_column(r, 0.3, true, true, false),
				an.ewm_cov_column(r, yc, 0.3, true, false, false),
				an.ewm_corr_column(r, yc, 0.3, true, false),
			}
			for &l, i in lc {
				ok &&= outs[i] != nil && _same_nan(outs[i].data, _column_vals(&l))
				wc.destroy_column(&l)
				c.wotan_array_f64_free(outs[i])
			}
			e: ^c.Array_F64
			ok &&= c.wotan_analytics_ewm_mean_column(&win, 1.5, 1, 0, &e) == .Invalid_Argument
			ok &&= c.wotan_analytics_ewm_cov_column(&win, "nope", 0.3, 1, 0, 0, &e) == .Invalid_Argument
		}
		// rolling and EWM PCAs of x, y and n: one per row, as the library's
		{
			cols := [3]cstring{"x", "y", "n"}
			lcols := []string{"x", "y", "n"}
			for which in 0 ..< 2 {
				list: ^c.Analytics_Pca_List
				lres: []an.PCAResult
				if which == 0 {
					check(&ok, c.wotan_analytics_rolling_pca(df, &cols[0], 3, 5, 4, &list), "rolling_pca")
					lres = an.rolling_pca(&df.df, lcols, 5, 4)
				} else {
					check(&ok, c.wotan_analytics_ewm_pca(df, &cols[0], 3, 0.2, 4, 0, 1, &list), "ewm_pca")
					lres = an.ewm_pca(&df.df, lcols, 0.2, 4, false, true)
				}
				ok &&= c.wotan_analytics_pca_list_count(list) == 12 && c.wotan_analytics_pca_list_get(list, 12) == nil
				filled := 0
				for l, i in lres {
					h := c.wotan_analytics_pca_list_get(list, i64(i))
					n: i64
					ev := c.wotan_analytics_pcaresult_get_eigenvalues(h, &n)
					ok &&= h != nil && _bits_equal(ev[:n], l.eigenvalues)
					if n > 0 {filled += 1}
					an.destroy_pca_result(l)
				}
				delete(lres)
				ok &&= filled >= 6
				c.wotan_analytics_pca_list_free(list)
			}
			e: ^c.Analytics_Pca_List
			bad := [1]cstring{"s"}
			ok &&= c.wotan_analytics_rolling_pca(df, &bad[0], 1, 5, 4, &e) == .Invalid_Argument
			missing := [2]cstring{"x", "nope"}
			p1: ^c.Analytics_PCAResult
			ok &&= c.wotan_analytics_pca_dataframe(df, &missing[0], 2, &p1) == .Invalid_Argument
			ok &&= c.wotan_analytics_ewm_pca_last(df, &missing[0], 2, 0.3, 1, 0, 1, &p1) == .Invalid_Argument
			ok &&= c.wotan_analytics_ewm_pca_last(df, &cols[0], 3, 1.5, 1, 0, 1, &p1) == .Invalid_Argument && p1 == nil
			ok &&= c.wotan_analytics_ewm_pca(df, &cols[0], 3, 0, 4, 0, 1, &e) == .Invalid_Argument
		}
		// covariance, PCA transform and its inverse of nested arrays
		{
			rows := [5][3]f64{{1, 2, 0.5}, {2, 1, 1.5}, {3, 4, 1}, {4, 3, 2.5}, {5, 6, 2}}
			ptrs: [5][^]f64
			lens := [5]i64{3, 3, 3, 3, 3}
			ldata := make([][]f64, 5, context.temp_allocator)
			for i in 0 ..< 5 {ptrs[i] = &rows[i][0]; ldata[i] = rows[i][:]}
			cov: ^c.Array_Array_F64
			check(&ok, c.wotan_analytics_covariance_matrix(&ptrs[0], &lens[0], 5, &cov), "covariance_matrix")
			lcov := an.covariance_matrix(ldata, context.temp_allocator)
			ok &&= cov != nil && len(cov.rows) == 3
			for r, i in lcov {ok &&= _bits_equal(cov.rows[i], r)}
			c.wotan_array_array_f64_free(cov)
			// the PCA of the rows themselves (as a frame), so the inverse recovers them
			names := [3]cstring{"x", "y", "n"}
			abc := [3]cstring{"a", "b", "c"}
			rdf: ^c.Core_Dataframe
			check(&ok, c.wotan_core_dataframe_new(&rdf), "rows frame")
			for j in 0 ..< 3 {
				colv: [5]f64
				for i in 0 ..< 5 {colv[i] = rows[i][j]}
				check(&ok, c.wotan_core_dataframe_add_f64(rdf, abc[j], &colv[0], 5), "rows column")
			}
			pca: ^c.Analytics_PCAResult
			check(&ok, c.wotan_analytics_pca_dataframe(rdf, &abc[0], 3, &pca), "pca_dataframe")
			c.wotan_core_dataframe_free(rdf)
			sc, back: ^c.Array_Array_F64
			check(&ok, c.wotan_analytics_pca_transform(&ptrs[0], &lens[0], 5, pca, &sc), "pca_transform")
			lsc := an.pca_transform(ldata, pca.value)
			ok &&= sc != nil && len(sc.rows) == 5
			for r, i in lsc {ok &&= _bits_equal(sc.rows[i], r)}
			sp: [5][^]f64
			for i in 0 ..< 5 {sp[i] = raw_data(sc.rows[i])}
			check(&ok, c.wotan_analytics_pca_inverse_transform(&sp[0], &lens[0], 5, pca, &back), "pca_inverse_transform")
			for i in 0 ..< 5 {for j in 0 ..< 3 {ok &&= abs(back.rows[i][j] - rows[i][j]) < 1e-12}}
			for r in lsc {delete(r)}
			delete(lsc)
			c.wotan_array_array_f64_free(sc)
			c.wotan_array_array_f64_free(back)
			uneven := [5]i64{3, 3, 2, 3, 3}
			e: ^c.Array_Array_F64
			ok &&= c.wotan_analytics_covariance_matrix(&ptrs[0], &uneven[0], 5, &e) == .Invalid_Argument
			ok &&= c.wotan_analytics_pca_transform(&ptrs[0], &uneven[0], 5, pca, &e) == .Invalid_Argument
			two := [5]i64{2, 2, 2, 2, 2}
			ok &&= c.wotan_analytics_pca_transform(&ptrs[0], &two[0], 5, pca, &e) == .Invalid_Argument
			c.wotan_analytics_pcaresult_free(pca)
			// the numeric matrix of columns, and a row of a long covariance frame
			nm: ^c.Array_Array_F64
			mixed := [3]cstring{"x", "n", "b"}
			check(&ok, c.wotan_analytics_extract_numeric_matrix(df, &mixed[0], 3, &nm), "extract_numeric_matrix")
			lnm := an.extract_numeric_matrix(&df.df, {"x", "n", "b"}, context.temp_allocator)
			ok &&= nm != nil && len(nm.rows) == 12
			for r, i in lnm {ok &&= _same_nan(nm.rows[i], r)}
			c.wotan_array_array_f64_free(nm)
			strs := [1]cstring{"s"}
			ok &&= c.wotan_analytics_extract_numeric_matrix(df, &strs[0], 1, &e) == .Invalid_Argument
			cdf: ^c.Core_Dataframe
			check(&ok, c.wotan_analytics_rolling_cov_matrix(df, &names[0], 2, 4, 3, &cdf), "rolling_cov_matrix")
			row: ^c.Array_Array_F64
			check(&ok, c.wotan_analytics_extract_cov_matrix_row(cdf, &names[0], 2, 7, &row), "extract_cov_matrix_row")
			lrow := an.extract_cov_matrix_row(&cdf.df, {"x", "y"}, 7, context.temp_allocator)
			ok &&= row != nil && len(row.rows) == 2 && _bits_equal(row.rows[0], lrow[0]) && _bits_equal(row.rows[1], lrow[1])
			c.wotan_array_array_f64_free(row)
			ok &&= c.wotan_analytics_extract_cov_matrix_row(cdf, &names[0], 1, 7, &e) == .Invalid_Argument // y names no entry of cols
			ok &&= c.wotan_analytics_extract_cov_matrix_row(df, &names[0], 2, 7, &e) == .Invalid_Argument // not a long covariance frame
			c.wotan_core_dataframe_free(cdf)
		}
		c.wotan_core_dataframe_free(df)
		// VAR impulse responses, plain and orthogonalised
		{
			Yv := make([]f64, 2 * 60, context.temp_allocator)
			a, b := 0.0, 0.0
			for t in 0 ..< 60 {
				e1, e2 := math.sin(f64(t) * 1.7), math.cos(f64(t) * 2.3)
				a, b = 0.5 * a + 0.2 * b + e1, 0.1 * a + 0.4 * b + e2 + 0.3 * e1
				Yv[2 * t], Yv[2 * t + 1] = a, b
			}
			vr: ^c.Analytics_VARResult
			check(&ok, c.wotan_analytics_var_fit(raw_data(Yv), 60, 2, 2, &vr), "var_fit")
			for orth in 0 ..< 2 {
				irf: ^c.Array_F64
				check(&ok, c.wotan_analytics_var_irf(vr, 6, i32(orth), &irf), "var_irf")
				phi := an.var_irf(&vr.value, 6, orth == 1)
				ok &&= irf != nil && len(irf.data) == 7 * 4
				for m, h in phi {ok &&= _bits_equal(irf.data[h * 4:h * 4 + 4], m.data)}
				if orth == 0 {ok &&= irf.data[0] == 1 && irf.data[1] == 0 && irf.data[2] == 0 && irf.data[3] == 1}
				an.var_irf_free(phi)
				c.wotan_array_f64_free(irf)
			}
			e: ^c.Array_F64
			ok &&= c.wotan_analytics_var_irf(vr, -1, 0, &e) == .Invalid_Argument && e == nil
			ok &&= c.wotan_analytics_var_irf(vr, 1 << 62, 0, &e) == .Invalid_Argument && e == nil // (periods + 1) k² would overflow
			c.wotan_analytics_varresult_free(vr)
		}
		// GARCH error quantiles
		{
			q: f64
			check(&ok, c.wotan_analytics_garch_std_quantile(.Normal, 0, 0, 0.975, &q), "quantile")
			ok &&= abs(q - 1.959963984540054) < 1e-9
			p := an.GARCH_Params{dist = .StudentT, nu = 5}
			check(&ok, c.wotan_analytics_garch_std_quantile(.StudentT, 5, 0, 0.01, &q), "quantile t")
			ok &&= q == an.garch_std_quantile(&p, 0.01) && q < -2.33
			check(&ok, c.wotan_analytics_garch_std_quantile(.GED, 0, 1.5, 0, &q), "quantile 0")
			ok &&= math.is_inf(q, -1)
			ok &&= c.wotan_analytics_garch_std_quantile(.Normal, 0, 0, math.nan_f64(), &q) == .Invalid_Argument
			ok &&= c.wotan_analytics_garch_std_quantile(c.Analytics_GARCH_Dist(7), 0, 0, 0.5, &q) == .Invalid_Argument
		}
		// the fitted parameters of GARCH and Holt-Winters fits
		{
			r := make([]f64, 400, context.temp_allocator)
			v := 1.0
			for i in 0 ..< 400 {
				z := math.sin(f64(i) * 12.9898) * 43758.5453
				z = (z - math.floor(z)) * 2 - 1
				r[i] = math.sqrt(v) * z * 1.7
				v = 0.1 + 0.15 * r[i] * r[i] + 0.75 * v
			}
			g: ^c.Analytics_GARCH_Result
			check(&ok, c.wotan_analytics_garch_fit(raw_data(r), 400, .GARCH, 1, 1, 2000, 1e-6, 0, &g), "garch_fit")
			lg := an.garch_fit(r, .GARCH, 1, 1, 2000, 1e-6)
			na, nb: i64
			al := c.wotan_analytics_garch_result_get_params_alpha(g, &na)
			be := c.wotan_analytics_garch_result_get_params_beta(g, &nb)
			ok &&= na == 1 && nb == 1 && _bits_equal(al[:1], lg.params.alpha) && _bits_equal(be[:1], lg.params.beta)
			ok &&= c.wotan_analytics_garch_result_get_params_omega(g) == lg.params.omega && c.wotan_analytics_garch_result_get_params_p(g) == 1 && c.wotan_analytics_garch_result_get_params_q(g) == 1
			ok &&= c.wotan_analytics_garch_result_get_params_dist(g) == .Normal && c.wotan_analytics_garch_result_get_params_variance(g) == .GARCH
			ok &&= abs(al[0] + be[0] - c.wotan_analytics_garch_result_get_persistence(g)) < 1e-15
			an.garch_result_free(&lg)
			c.wotan_analytics_garch_result_free(g)
			yv := make([]f64, 48, context.temp_allocator)
			for i in 0 ..< 48 {yv[i] = 10 + 0.2 * f64(i) + 3 * math.sin(2 * math.PI * f64(i) / 12) + 0.3 * math.cos(f64(i) * 7.1)}
			hw: ^c.Analytics_HoltWintersResult
			check(&ok, c.wotan_analytics_holt_winters_fit(raw_data(yv), 48, .Additive, 0, .Additive, 12, &hw), "holt_winters_fit")
			lhw := an.holt_winters_fit(yv, {trend = .Additive, seasonal = .Additive, period = 12})
			ns: i64
			s0 := c.wotan_analytics_holtwintersresult_get_params_season0(hw, &ns)
			ok &&= ns == 12 && _bits_equal(s0[:12], lhw.params.season0)
			ok &&= c.wotan_analytics_holtwintersresult_get_params_alpha(hw) == lhw.params.alpha && c.wotan_analytics_holtwintersresult_get_params_beta(hw) == lhw.params.beta
			ok &&= c.wotan_analytics_holtwintersresult_get_params_gamma(hw) == lhw.params.gamma && c.wotan_analytics_holtwintersresult_get_params_level0(hw) == lhw.params.level0
			ok &&= c.wotan_analytics_holtwintersresult_get_params_trend0(hw) == lhw.params.trend0 && c.wotan_analytics_holtwintersresult_get_params_phi(hw) == lhw.params.phi
			an.holt_winters_free(&lhw)
			c.wotan_analytics_holtwintersresult_free(hw)
		}
		expect(&passed, &total, ok, "analytics windows and fitted parameters from C: rolling aggregations of Float, Int, Bool and String columns (with Cov / Corr against another column, quantiles, centred windows and EWM kinds), several at once and over a window longer than the frame, the EWM mean, variance, standard deviation, covariance and correlation columns, rolling and EWM PCAs per row, the covariance matrix, PCA transform and inverse of nested arrays, the numeric matrix of columns and a row of a long covariance frame, VAR impulse responses (plain and orthogonalised) and GARCH error quantiles give the library's results bit for bit; the fitted GARCH and Holt-Winters parameters read back; duplicate names, missing or mistyped columns, alpha outside (0, 1], negative windows, uneven rows and frames of the wrong layout are refused, also by pca_dataframe and ewm_pca_last, and horizons whose size would overflow")
	}
	// 38. model selection and the rest of ml from C: splitter folds, the
	// built-in evaluators of one fold, cross-validation, grid and random search
	// with C evaluators and samplers, the random searches of the built-in
	// models, the train/test split, Fama-MacBeth, log loss, the classification
	// report, tree, forest and k-means statistics and GMM selection, each
	// against the library on the same data and seeds
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		seeded :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		state: rand.Default_Random_State
		N :: 40
		X: [N * 3]f64
		yr, yc, ym: [N]f64
		for i in 0 ..< N {
			a, b, d := math.sin(f64(i) * 0.7), math.cos(f64(i) * 1.3), f64(i % 5) - 2
			X[i * 3], X[i * 3 + 1], X[i * 3 + 2] = a, b, d
			yr[i] = 1.5 * a - 0.8 * b + 0.3 * d + 0.2 * math.sin(f64(i) * 5.1)
			yc[i] = 1 if a + 0.5 * b > 0 else 0
			ym[i] = f64(i % 3) if (i % 7) != 0 else f64((i + 1) % 3)
		}
		lX := la.Matrix(f64){rows = N, cols = 3, data = X[:], allocator = context.temp_allocator}
		// folds of a stratified splitter
		{
			cv := c.Ml_CV_Splitter{kind = .Stratified_KFold, n_splits = 4, shuffle = 1, random_state = 3}
			fs: ^c.Ml_CV_Fold_Set
			check(&ok, c.wotan_ml_cv_make_folds(&cv, N, &ym[0], N, &fs), "cv_make_folds")
			lf := ml.cv_make_folds({kind = .Stratified_KFold, n_splits = 4, shuffle = true, random_state = 3}, N, ym[:], context.temp_allocator)
			ok &&= c.wotan_ml_cv_fold_set_count(fs) == 4
			for f, i in lf {
				nt, ns: i64
				tr := c.wotan_ml_cv_fold_set_get_train(fs, i64(i), &nt)
				te := c.wotan_ml_cv_fold_set_get_test(fs, i64(i), &ns)
				ok &&= slice.equal(tr[:nt], transmute([]i64)f.train) && slice.equal(te[:ns], transmute([]i64)f.test)
			}
			ok &&= c.wotan_ml_cv_fold_set_get_train(fs, 4, nil) == nil
			c.wotan_ml_cv_fold_set_free(fs)
			cv.kind = .Stratified_KFold
			ok &&= c.wotan_ml_cv_make_folds(&cv, N, nil, 0, &fs) == .Invalid_Argument && fs == nil
		}
		// every built-in evaluator on one fold, as the library's
		{
			train := [30]i64{}
			val := [10]i64{}
			for i in 0 ..< 30 {train[i] = i64(i)}
			for i in 0 ..< 10 {val[i] = i64(30 + i)}
			ltr := transmute([]int)train[:]
			lva := transmute([]int)val[:]
			s, l: f64
			lg := c.Ml_LogisticParams{C = 1, max_iter = 200, tol = 1e-6, learning_rate = 0.1, fit_intercept = 1, optimizer_type = .LBFGS}
			llg := ml.LogisticParams{C = 1, max_iter = 200, tol = 1e-6, learning_rate = 0.1, fit_intercept = true, optimizer_type = .LBFGS}
			c.wotan_set_seed(4); check(&ok, c.wotan_ml_logistic_cv_evaluator(&X[0], N, 3, &yc[0], N, &train[0], 30, &val[0], 10, &lg, &s), "logistic")
			{context.random_generator = seeded(&state, 4); l = ml.logistic_cv_evaluator(&lX, yc[:], ltr, lva, &llg, context.allocator)}
			ok &&= s == l && s > 0.7
			sv := c.Ml_SVRParams{C = 1, epsilon = 0.1, kernel_type = .RBF, gamma = 0.5, max_iter = 200, tol = 1e-4, learning_rate = 0.01, optimizer_type = .Adam}
			lsv := ml.SVRParams{C = 1, epsilon = 0.1, kernel_type = .RBF, gamma = 0.5, max_iter = 200, tol = 1e-4, learning_rate = 0.01, optimizer_type = .Adam}
			c.wotan_set_seed(4); check(&ok, c.wotan_ml_svr_cv_evaluator(&X[0], N, 3, &yr[0], N, &train[0], 30, &val[0], 10, &sv, &s), "svr")
			{context.random_generator = seeded(&state, 4); l = ml.svr_cv_evaluator(&lX, yr[:], ltr, lva, &lsv, context.allocator)}
			ok &&= _bits_equal({s}, {l})
			kn := c.Ml_KNNParams{k = 3, weights = .Distance}
			lkn := ml.KNNParams{k = 3, weights = .Distance}
			check(&ok, c.wotan_ml_knn_cv_evaluator(&X[0], N, 3, &ym[0], N, &train[0], 30, &val[0], 10, &kn, &s), "knn")
			ok &&= s == ml.knn_cv_evaluator(&lX, ym[:], ltr, lva, &lkn, context.allocator)
			rf := c.Ml_RFParams{n_trees = 5, min_samples = 2, max_depth = 4, bootstrap = 1, criterion = .Gini}
			lrf := ml.RFParams{n_trees = 5, min_samples = 2, max_depth = 4, bootstrap = true, criterion = .Gini}
			c.wotan_set_seed(8); check(&ok, c.wotan_ml_rf_cv_evaluator(&X[0], N, 3, &ym[0], N, &train[0], 30, &val[0], 10, &rf, &s), "rf")
			{context.random_generator = seeded(&state, 8); l = ml.rf_cv_evaluator(&lX, ym[:], ltr, lva, &lrf, context.allocator)}
			ok &&= s == l
			rd := c.Ml_RidgeParams{lambda = 0.3}
			lrd := ml.RidgeParams{lambda = 0.3}
			check(&ok, c.wotan_ml_ridge_cv_evaluator(&X[0], N, 3, &yr[0], N, &train[0], 30, &val[0], 10, &rd, &s), "ridge")
			ok &&= _bits_equal({s}, {ml.ridge_cv_evaluator(&lX, yr[:], ltr, lva, &lrd, context.allocator)}) && s > 0.8
			ls := c.Ml_LassoParams{lambda = 0.01}
			lls := ml.LassoParams{lambda = 0.01}
			check(&ok, c.wotan_ml_lasso_cv_evaluator(&X[0], N, 3, &yr[0], N, &train[0], 30, &val[0], 10, &ls, &s), "lasso")
			ok &&= _bits_equal({s}, {ml.lasso_cv_evaluator(&lX, yr[:], ltr, lva, &lls, context.allocator)})
			en := c.Ml_ElasticNetParams{lambda = 0.01, l1_ratio = 0.5}
			len_ := ml.ElasticNetParams{lambda = 0.01, l1_ratio = 0.5}
			check(&ok, c.wotan_ml_elastic_net_cv_evaluator(&X[0], N, 3, &yr[0], N, &train[0], 30, &val[0], 10, &en, &s), "elastic net")
			ok &&= _bits_equal({s}, {ml.elastic_net_cv_evaluator(&lX, yr[:], ltr, lva, &len_, context.allocator)})
			sm := c.Ml_SVMParams{C = 1, max_iter = 100, tol = 1e-4, learning_rate = 0.01, fit_intercept = 1, optimizer_type = .SGD}
			lsm := ml.SVMParams{C = 1, max_iter = 100, tol = 1e-4, learning_rate = 0.01, fit_intercept = true, optimizer_type = .SGD}
			c.wotan_set_seed(2); check(&ok, c.wotan_ml_linear_svm_cv_evaluator(&X[0], N, 3, &ym[0], N, &train[0], 30, &val[0], 10, &sm, &s), "linear svm")
			{context.random_generator = seeded(&state, 2); l = ml.linear_svm_cv_evaluator(&lX, ym[:], ltr, lva, &lsm, context.allocator)}
			ok &&= s == l
			ks := c.Ml_KernelSVMParams{C = 1, kernel_type = .RBF, gamma = 0.5, max_iter = 50, tol = 1e-4, learning_rate = 0.01, optimizer_type = .SGD}
			lks := ml.KernelSVMParams{C = 1, kernel_type = .RBF, gamma = 0.5, max_iter = 50, tol = 1e-4, learning_rate = 0.01, optimizer_type = .SGD}
			c.wotan_set_seed(2); check(&ok, c.wotan_ml_kernel_svm_cv_evaluator(&X[0], N, 3, &ym[0], N, &train[0], 30, &val[0], 10, &ks, &s), "kernel svm")
			{context.random_generator = seeded(&state, 2); l = ml.kernel_svm_cv_evaluator(&lX, ym[:], ltr, lva, &lks, context.allocator)}
			ok &&= s == l
			gb := c.Ml_GBParams{n_estimators = 10, learning_rate = 0.1, max_depth = 2, min_samples = 2, subsample = 1, loss = .Log_Loss, n_iter_no_change = 3, random_state = 1}
			lgb := ml.GBParams{n_estimators = 10, learning_rate = 0.1, max_depth = 2, min_samples = 2, subsample = 1, loss = .Log_Loss, n_iter_no_change = 3, random_state = 1}
			c.wotan_set_seed(6); check(&ok, c.wotan_ml_gb_cv_evaluator(&X[0], N, 3, &yc[0], N, &train[0], 30, &val[0], 10, &gb, &s), "gb")
			{context.random_generator = seeded(&state, 6); l = ml.gb_cv_evaluator(&lX, yc[:], ltr, lva, &lgb, context.allocator)}
			ok &&= s == l
			dt := c.Ml_TreeParams{max_depth = 3, min_samples = 2, criterion = .MSE}
			ldt := ml.TreeParams{max_depth = 3, min_samples = 2, criterion = .MSE}
			c.wotan_set_seed(6); check(&ok, c.wotan_ml_dt_cv_evaluator(&X[0], N, 3, &yr[0], N, &train[0], 30, &val[0], 10, &dt, &s), "dt")
			{context.random_generator = seeded(&state, 6); l = ml.dt_cv_evaluator(&lX, yr[:], ltr, lva, &ldt, context.allocator)}
			ok &&= _bits_equal({s}, {l})
			// refusals: labels other than 0/1, an index past the rows, an enum out of range, lambda < 0
			ok &&= c.wotan_ml_logistic_cv_evaluator(&X[0], N, 3, &ym[0], N, &train[0], 30, &val[0], 10, &lg, &s) == .Invalid_Argument
			bad := [1]i64{N}
			ok &&= c.wotan_ml_ridge_cv_evaluator(&X[0], N, 3, &yr[0], N, &bad[0], 1, &val[0], 10, &rd, &s) == .Invalid_Argument
			kn.weights = c.Ml_KNNWeights(9)
			ok &&= c.wotan_ml_knn_cv_evaluator(&X[0], N, 3, &ym[0], N, &train[0], 30, &val[0], 10, &kn, &s) == .Invalid_Argument
			rd.lambda = -1
			ok &&= c.wotan_ml_ridge_cv_evaluator(&X[0], N, 3, &yr[0], N, &train[0], 30, &val[0], 10, &rd, &s) == .Invalid_Argument
			// NaN labels: k-NN would stop the process when it collects its classes
			yn := ym
			yn[5] = math.nan_f64()
			kn.weights = .Uniform
			ok &&= c.wotan_ml_knn_cv_evaluator(&X[0], N, 3, &yn[0], N, &train[0], 30, &val[0], 10, &kn, &s) == .Invalid_Argument
			knm: ^c.Ml_KNN
			ok &&= c.wotan_ml_knn_fit(&X[0], N, 3, &yn[0], N, 3, .Uniform, &knm) == .Invalid_Argument && knm == nil
			// gradient boosting whose early-stopping holdout would leave a validation
			// label out of the training rows (the stratified holdout of 0.5 gives
			// the single 1 a validation row): the library would stop the process
			y12 := [12]f64{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2}
			all12 := [12]i64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
			_, va12 := ml.holdout_split(12, y12[:], 0.5, true, 1, context.temp_allocator)
			ok &&= slice.contains(va12, 10)
			gb.random_state, gb.validation_fraction = 1, 0.5
			ok &&= c.wotan_ml_gb_cv_evaluator(&X[0], 12, 3, &y12[0], 12, &all12[0], 12, &all12[0], 1, &gb, &s) == .Invalid_Argument
			gm: ^c.Ml_GradientBoosting
			ok &&= c.wotan_ml_gb_fit(&X[0], 12, 3, &y12[0], 12, 10, 0.1, 2, 2, 1, .Log_Loss, 3, 0.5, 0, 1, nil, 0, &gm) == .Invalid_Argument && gm == nil
			// with 0.1 both single labels stay in training: valid
			gb.validation_fraction = 0.1
			check(&ok, c.wotan_ml_gb_cv_evaluator(&X[0], 12, 3, &y12[0], 12, &all12[0], 12, &all12[0], 1, &gb, &s), "gb with the labels kept in training")
		}
		// cross-validation and searches with a C evaluator (the ridge evaluator through C)
		ridge_ev :: proc "c" (X: [^]f64, rows, cols: i64, y: [^]f64, tr: [^]i64, ntr: i64, va: [^]i64, nva: i64, d: rawptr) -> f64 {
			s: f64
			c.wotan_ml_ridge_cv_evaluator(X, rows, cols, y, rows, tr, ntr, va, nva, (^c.Ml_RidgeParams)(d), &s)
			return s
		}
		{
			rd := c.Ml_RidgeParams{lambda = 0.5}
			lrd := ml.RidgeParams{lambda = 0.5}
			sc: ^c.Array_F64
			check(&ok, c.wotan_ml_cross_val_score(&X[0], N, 3, &yr[0], N, 5, ridge_ev, &rd, 1, 11, &sc), "cross_val_score")
			lsc := ml.cross_val_score(&lX, yr[:], 5, ml.ridge_cv_evaluator, &lrd, true, 11)
			ok &&= sc != nil && _bits_equal(sc.data, lsc)
			c.wotan_array_f64_free(sc)
			delete(lsc)
			cv := c.Ml_CV_Splitter{kind = .Time_Series, n_splits = 3}
			check(&ok, c.wotan_ml_cross_val_score_cv(&X[0], N, 3, &yr[0], N, &cv, ridge_ev, &rd, &sc), "cross_val_score_cv")
			lsc = ml.cross_val_score_cv(&lX, yr[:], {kind = .Time_Series, n_splits = 3}, ml.ridge_cv_evaluator, &lrd)
			ok &&= sc != nil && _bits_equal(sc.data, lsc)
			c.wotan_array_f64_free(sc)
			delete(lsc)
			// a grid of three: the C search, the generated grid_search_ridge and the library agree
			grid := [3]c.Ml_RidgeParams{{lambda = 30}, {lambda = 0.1}, {lambda = 3}}
			lgrid := []ml.RidgeParams{{lambda = 30}, {lambda = 0.1}, {lambda = 3}}
			cands := [3]rawptr{&grid[0], &grid[1], &grid[2]}
			bi: i64
			bs, gs: f64
			check(&ok, c.wotan_ml_grid_search(&X[0], N, 3, &yr[0], N, 4, ridge_ev, &cands[0], 3, &bi, &bs), "grid_search")
			gp: c.Ml_RidgeParams
			check(&ok, c.wotan_ml_grid_search_ridge(&X[0], N, 3, &yr[0], N, 4, &grid[0], 3, &gp, &gs), "grid_search_ridge")
			lbest, lscore := ml.grid_search_ridge(&lX, yr[:], 4, lgrid)
			ok &&= bi == 1 && bs == lscore && gs == lscore && gp.lambda == lbest.lambda && lbest.lambda == 0.1
			cv = {kind = .KFold, n_splits = 4}
			check(&ok, c.wotan_ml_grid_search_cv(&X[0], N, 3, &yr[0], N, &cv, ridge_ev, &cands[0], 3, &bi, &bs), "grid_search_cv")
			_, lscore = ml.grid_search_cv(&lX, yr[:], {kind = .KFold, n_splits = 4}, ml.ridge_cv_evaluator, lgrid)
			ok &&= bi == 1 && bs == lscore
			check(&ok, c.wotan_ml_grid_search(&X[0], N, 3, &yr[0], N, 4, ridge_ev, nil, 0, &bi, &bs), "empty grid")
			ok &&= bi == -1 && bs == -math.F64_MAX
			// random search: a C sampler picking from the grid by seed
			pick :: proc "c" (seed: u64, d: rawptr) -> rawptr {return &([^]c.Ml_RidgeParams)(d)[seed % 3]}
			best: rawptr
			check(&ok, c.wotan_ml_random_search(&X[0], N, 3, &yr[0], N, 4, ridge_ev, 5, pick, &grid[0], 20, &best, &bs), "random_search")
			lpick :: proc(seed: u64) -> ml.RidgeParams {
				g := [3]ml.RidgeParams{{lambda = 30}, {lambda = 0.1}, {lambda = 3}}
				return g[seed % 3]
			}
			lrb, lrs := ml.random_search_ridge(&lX, yr[:], 4, 5, lpick, 20)
			ok &&= best == &grid[1] && bs == lrs && lrb.lambda == 0.1
			check(&ok, c.wotan_ml_random_search_cv(&X[0], N, 3, &yr[0], N, &cv, ridge_ev, 5, pick, &grid[0], 20, &best, &bs), "random_search_cv")
			ok &&= best == &grid[1]
			// the random searches of the built-in models with C samplers
			rsamp :: proc "c" (seed: u64, out: rawptr, d: rawptr) {(^c.Ml_RidgeParams)(out)^ = {lambda = f64(seed % 5) * 0.7}}
			lrsamp :: proc(seed: u64) -> ml.RidgeParams {return {lambda = f64(seed % 5) * 0.7}}
			rb: c.Ml_RidgeParams
			check(&ok, c.wotan_ml_random_search_ridge(&X[0], N, 3, &yr[0], N, 4, 6, rsamp, nil, 9, &rb, &bs), "random_search_ridge")
			lrb, lrs = ml.random_search_ridge(&lX, yr[:], 4, 6, lrsamp, 9)
			ok &&= rb.lambda == lrb.lambda && bs == lrs
			tsamp :: proc "c" (seed: u64, out: rawptr, d: rawptr) {(^c.Ml_TreeParams)(out)^ = {max_depth = i64(1 + seed % 4), min_samples = 2, criterion = .Gini}}
			ltsamp :: proc(seed: u64) -> ml.TreeParams {return {max_depth = int(1 + seed % 4), min_samples = 2, criterion = .Gini}}
			tb: c.Ml_TreeParams
			c.wotan_set_seed(3)
			check(&ok, c.wotan_ml_random_search_decision_tree(&X[0], N, 3, &ym[0], N, 4, 4, tsamp, nil, 2, &tb, &bs), "random_search_decision_tree")
			ltb: ml.TreeParams
			{context.random_generator = seeded(&state, 3); ltb, lrs = ml.random_search_decision_tree(&lX, ym[:], 4, 4, ltsamp, 2)}
			ok &&= tb.max_depth == i64(ltb.max_depth) && bs == lrs
			// a sampler drawing C = 0 for logistic regression is refused before the search
			lsamp :: proc "c" (seed: u64, out: rawptr, d: rawptr) {(^c.Ml_LogisticParams)(out)^ = {C = f64(seed % 2), max_iter = 10}}
			lb: c.Ml_LogisticParams
			ok &&= c.wotan_ml_random_search_logistic(&X[0], N, 3, &yc[0], N, 4, 3, lsamp, nil, 0, &lb, &bs) == .Invalid_Argument
			check(&ok, c.wotan_ml_random_search_ridge(&X[0], N, 3, &yr[0], N, 4, 0, rsamp, nil, 9, &rb, &bs), "no iterations")
			ok &&= bs == -math.F64_MAX
			// the generated grid search refuses labels a fold cannot be fitted on
			lgr := [1]c.Ml_LogisticParams{{C = 1, max_iter = 10}}
			lgp: c.Ml_LogisticParams
			ok &&= c.wotan_ml_grid_search_logistic(&X[0], N, 3, &ym[0], N, 4, &lgr[0], 1, &lgp, &bs) == .Invalid_Argument
		}
		// train/test split, Fama-MacBeth, log loss, the classification report
		{
			xtr, xte: ^c.Matrix_F64
			ytr, yte: ^c.Array_F64
			check(&ok, c.wotan_ml_train_test_split(&X[0], N, 3, &yr[0], N, 0.25, 1, 5, &xtr, &xte, &ytr, &yte), "train_test_split")
			ls := ml.train_test_split(&lX, yr[:], 0.25, true, 5, context.temp_allocator)
			ok &&= xte.value.rows == 10 && _bits_equal(xtr.value.data, ls.X_train.data) && _bits_equal(xte.value.data, ls.X_test.data) && _bits_equal(ytr.data, ls.y_train) && _bits_equal(yte.data, ls.y_test)
			c.wotan_matrix_f64_free(xtr); c.wotan_matrix_f64_free(xte); c.wotan_array_f64_free(ytr); c.wotan_array_f64_free(yte)
			ok &&= c.wotan_ml_train_test_split(&X[0], N, 3, &yr[0], N, 1, 1, 5, &xtr, &xte, &ytr, &yte) == .Invalid_Argument
			// eight periods of five rows: two columns (a constant and X's first)
			rows := [8]i64{5, 5, 5, 5, 5, 5, 5, 5}
			D: [80]f64
			for i in 0 ..< 40 {D[2 * i], D[2 * i + 1] = 1, X[3 * i]}
			fm: ^c.Ml_Fama_MacBeth_Result
			check(&ok, c.wotan_ml_fama_macbeth(&D[0], 80, 2, &rows[0], 8, &yr[0], N, 2, &fm), "fama_macbeth")
			Xs := make([]la.Matrix(f64), 8, context.temp_allocator)
			Ys := make([][]f64, 8, context.temp_allocator)
			for t in 0 ..< 8 {
				Xs[t] = {rows = 5, cols = 2, data = D[t * 10:t * 10 + 10], allocator = context.temp_allocator}
				Ys[t] = yr[t * 5:t * 5 + 5]
			}
			lfm := ml.fama_macbeth(Xs, Ys, 2)
			ok &&= fm != nil && _bits_equal(fm.value.coef, lfm.coef) && _bits_equal(fm.value.std_err, lfm.std_err) && fm.value.n_periods == 8
			ml.fama_macbeth_result_free(&lfm)
			c.wotan_ml_fama_macbeth_result_free(fm)
			ok &&= c.wotan_ml_fama_macbeth(&D[0], 80, 0, &rows[0], 8, &yr[0], N, 2, &fm) == .Invalid_Argument
			rows[0] = 6
			ok &&= c.wotan_ml_fama_macbeth(&D[0], 80, 2, &rows[0], 8, &yr[0], N, 2, &fm) == .Invalid_Argument
			// log loss of three-class probabilities, and a report of predictions
			P: [N * 3]f64
			for i in 0 ..< N {for k in 0 ..< 3 {P[i * 3 + k] = 0.2 + (0.6 if f64(k) == ym[i] else 0) + 0.01 * f64(k)}}
			classes := [3]f64{0, 1, 2}
			lp := la.Matrix(f64){rows = N, cols = 3, data = P[:], allocator = context.temp_allocator}
			v: f64
			check(&ok, c.wotan_ml_metrics_log_loss(&ym[0], N, &P[0], N, 3, &classes[0], 3, 1e-15, nil, 0, &v), "log_loss")
			ok &&= v == ml.metrics_log_loss(ym[:], &lp, classes[:], 1e-15)
			ok &&= c.wotan_ml_metrics_log_loss(&ym[0], N, &P[0], N, 3, &classes[0], 2, 1e-15, nil, 0, &v) == .Invalid_Argument
			pred := ym
			pred[3], pred[8] = 2, 0
			rep: ^c.Ml_ClassificationReport
			check(&ok, c.wotan_ml_metrics_classification_report(&ym[0], N, &pred[0], N, &classes[0], 3, &rep), "report")
			lrep := ml.metrics_classification_report(ym[:], pred[:], classes[:])
			ok &&= rep.value.macro_f1 == lrep.macro_f1 && _bits_equal(rep.value.recall, lrep.recall)
			ml.metrics_free_classification_report(&lrep)
			c.wotan_ml_classificationreport_free(rep)
		}
		// tree, forest and k-means statistics; GMM selection by BIC
		{
			tree: ^c.Ml_DecisionTree
			check(&ok, c.wotan_ml_dt_fit(&X[0], N, 3, &yr[0], N, 3, 2, 0, .MSE, .None, nil, 0, &tree), "dt_fit")
			ts: ^c.Ml_TreeStats
			check(&ok, c.wotan_ml_dt_compute_stats(tree, &X[0], N, 3, &yr[0], N, &ts), "dt stats")
			lts := ml.dt_compute_stats(&tree.value, &lX, yr[:])
			ok &&= ts.value.r2 == lts.r2 && _bits_equal(ts.value.feature_importance, lts.feature_importance) && ts.value.n_leaves == lts.n_leaves
			ml.tree_stats_free(&lts)
			c.wotan_ml_treestats_free(ts)
			ok &&= c.wotan_ml_dt_compute_stats(tree, &X[0], N, 3, &yr[0], N - 1, &ts) == .Invalid_Argument
			c.wotan_ml_decisiontree_free(tree)
			kp: c.Ml_KMParams
			c.wotan_ml_kmparams_init(&kp)
			kp.n_clusters = 3
			km: ^c.Ml_KMeans
			c.wotan_set_seed(5)
			check(&ok, c.wotan_ml_km_fit(&X[0], N, 3, &kp, &km), "km_fit")
			kst: ^c.Ml_KMStats
			check(&ok, c.wotan_ml_km_compute_stats(km, &X[0], N, 3, &kst), "km stats")
			lks := ml.km_compute_stats(&km.value, &lX)
			ok &&= kst.value.inertia == lks.inertia && _bits_equal(kst.value.cluster_inertia, lks.cluster_inertia)
			ml.km_stats_free(&lks)
			c.wotan_ml_kmstats_free(kst)
			ok &&= c.wotan_ml_km_compute_stats(km, &X[0], N - 1, 3, &kst) == .Invalid_Argument
			c.wotan_ml_kmeans_free(km)
			comps := [2]i64{1, 2}
			covs := [2]c.Ml_Gmm_Covariance{.Full, .Diag}
			sel: ^c.Ml_Gmm_Selection
			c.wotan_set_seed(12)
			check(&ok, c.wotan_ml_gmm_select(&X[0], N, 3, &comps[0], 2, &covs[0], 2, nil, &sel), "gmm_select")
			lsel: ml.Gmm_Selection
			lok: bool
			{context.random_generator = seeded(&state, 12); lsel, lok = ml.gmm_select(&lX, {1, 2}, {.Full, .Diag})}
			nb: i64
			bic := c.wotan_ml_gmm_selection_get_bic(sel, &nb)
			ok &&= lok && nb == 4 && _bits_equal(bic[:4], lsel.bic) && c.wotan_ml_gmm_selection_get_best(sel) != nil
			ml.gmm_selection_free(&lsel)
			c.wotan_ml_gmm_selection_free(sel)
			badc := [1]c.Ml_Gmm_Covariance{c.Ml_Gmm_Covariance(9)}
			ok &&= c.wotan_ml_gmm_select(&X[0], N, 3, &comps[0], 2, &badc[0], 1, nil, &sel) == .Invalid_Argument
		}
		expect(&passed, &total, ok, "model selection and the rest of ml from C: stratified folds, the eleven built-in evaluators of one fold, cross-validation (KFold and time-series), grid search (C evaluator, generated grid_search_ridge, cv splitter) and random search (C sampler of candidates, the built-in ridge and tree searches with C samplers) give the library's results bit for bit, as do the train/test split, Fama-MacBeth, log loss, the classification report, tree and k-means statistics and GMM selection; labels a fold cannot be fitted on (logistic labels, gradient boosting whose holdout would hide a label, also in gb_fit), NaN labels for k-NN (also in knn_fit), bad indices, enums out of range, samplers drawing invalid parameters, a test_size of 1, periods that do not add up and statistics on data of the wrong size are refused")
	}
	// 39. the rest of bayes from C: GLMs with every kind of option, from
	// DataFrame columns, their prior, saved fits, predictions and names;
	// multivariate regression; the models' log densities as callbacks; tensor
	// models; the lp_ functions; PSIS, model weights and the conjugate and
	// averaging results without a generated form
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		seeded :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		names_equal :: proc(l: ^c.String_List, want: []string) -> bool {
			return l != nil && slice.equal(l.items, want)
		}
		state: rand.Default_Random_State
		N :: 48
		x, z, yg, yc, yp, up: [N]f64
		g, h, cat: [N]i64
		cens: [N]c.Bayes_Censoring
		lcens: [N]by.Censoring
		for i in 0 ..< N {
			t := f64(i)
			x[i] = math.sin(t * 0.9) + 0.02 * t
			z[i] = math.cos(t * 2.3)
			g[i], h[i] = i64(i % 4), i64(i % 3)
			yg[i] = 1 + 0.8 * x[i] - 0.4 * z[i] + 0.3 * f64(g[i]) + 0.4 * math.sin(t * 5.1)
			yc[i] = math.floor(math.exp(0.6 + 0.3 * x[i] + 0.2 * f64(h[i])) + math.cos(t * 7.7) + 0.5)
			if i % 5 == 0 {yc[i] = 0}
			yp[i] = math.exp(0.5 * yg[i])
			up[i] = yp[i] + 0.5
			cat[i] = i64(i * 7 % 3)
			cens[i] = c.Bayes_Censoring(i % 6 if i % 6 < 4 else 0)
			lcens[i] = by.Censoring(int(cens[i]))
		}
		lg, lh := transmute([]int)g[:], transmute([]int)h[:]
		so: c.Bayes_Sample_Options
		c.wotan_bayes_sample_options_init(&so)
		so.chains, so.warmup, so.draws = 2, 60, 40
		ls := by.Sample_Options{chains = 2, warmup = 60, draws = 40}

		// the options, each fit against bayes_glm under the same seed
		{
			Case :: struct {
				what:   string,
				y:      [^]f64,
				family: by.Glm_Family,
				o:      c.Bayes_Glm_Options,
				l:      by.Bayes_Glm_Options,
			}
			o0: c.Bayes_Glm_Options
			c.wotan_bayes_glm_options_init(&o0)
			o0.sample = &so
			slopes := [1]i64{0}
			tm: [1]c.Bayes_Glm_Group_Term
			c.wotan_bayes_glm_group_term_init(&tm[0])
			tm[0].groups, tm[0].groups_len = &h[0], N
			tm[0].slopes, tm[0].slopes_len = &slopes[0], 1
			sm: [2]c.Bayes_Glm_Smooth
			for &s in sm {c.wotan_bayes_glm_smooth_init(&s)}
			sm[0].kind, sm[0].x, sm[0].x_len, sm[0].k = .Spline, &z[0], N, 6
			sm[1].kind, sm[1].x, sm[1].x_len, sm[1].k, sm[1].c, sm[1].kernel = .Gp, &z[0], N, 5, 1.4, .Matern32
			grp := Case{"varying slopes, offset, priors", &yc[0], .Poisson, o0, {
				sample = ls, offset = z[:], groups = lg, terms = {{groups = lh, slopes = {0}}}, lkj = 2,
				prior = {kind = .Student_T, loc = 0.1, scale = 1.5, df = 4}, prior_intercept = {kind = .Normal, scale = 3},
				prior_tau = {kind = .Half_T, scale = 0.7, df = 3},
			}}
			grp.o.offset, grp.o.groups, grp.o.terms, grp.o.terms_len, grp.o.lkj = &z[0], &g[0], &tm[0], 1, 2
			grp.o.prior = {kind = .Student_T, loc = 0.1, scale = 1.5, df = 4}
			grp.o.prior_intercept = {kind = .Normal, scale = 3}
			grp.o.prior_tau = {kind = .Half_T, scale = 0.7, df = 3}
			aux := Case{"smooth terms and a modelled sigma", &yg[0], .Gaussian, o0, {
				sample = ls, aux_x = z[:], aux_p = 1, prior_aux_coef = {kind = .Normal, scale = 0.5},
				smooths = {{kind = .Spline, x = z[:], k = 6}, {kind = .Gp, x = z[:], k = 5, c = 1.4, kernel = .Matern32}},
				prior_smooth_sd = {kind = .Exponential, scale = 0.4}, prior_lengthscale = {kind = .Inverse_Gamma, df = 3, scale = 2},
			}}
			aux.o.aux_x, aux.o.aux_p, aux.o.prior_aux_coef = &z[0], 1, {kind = .Normal, scale = 0.5}
			aux.o.smooths, aux.o.smooths_len = &sm[0], 2
			aux.o.prior_smooth_sd = {kind = .Exponential, scale = 0.4}
			aux.o.prior_lengthscale = {kind = .Inverse_Gamma, df = 3, scale = 2}
			zi := Case{"zero inflation with predictors", &yc[0], .Zero_Inflated_Negative_Binomial, o0, {
				sample = ls, zi_x = z[:], zi_p = 1, prior_zi_coef = {kind = .Normal, scale = 0.8}, prior_aux = {kind = .Gamma, df = 2, scale = 3},
			}}
			zi.o.zi_x, zi.o.zi_p, zi.o.prior_zi_coef, zi.o.prior_aux = &z[0], 1, {kind = .Normal, scale = 0.8}, {kind = .Gamma, df = 2, scale = 3}
			hu := Case{"a prior of the zero probability", &yc[0], .Hurdle_Poisson, o0, {sample = ls, prior_zi = {2, 5}}}
			hu.o.prior_zi = {2, 5}
			ce := Case{"censoring", &yp[0], .Lognormal, o0, {sample = ls, censoring = lcens[:], y_upper = up[:], prior_sigma = {kind = .Half_Normal, scale = 0.6}}}
			ce.o.censoring, ce.o.y_upper, ce.o.prior_sigma = &cens[0], &up[0], {kind = .Half_Normal, scale = 0.6}
			st_ := Case{"Student t errors", &yg[0], .Student_T, o0, {sample = ls, prior_df = {kind = .Gamma, df = 3, scale = 5}}}
			st_.o.prior_df = {kind = .Gamma, df = 3, scale = 5}
			yo: [N]f64
			for v, i in cat {yo[i] = f64(v)}
			od := Case{"ordinal with an empty top category", &yo[0], .Ordinal, o0, {sample = ls, categories = 4}}
			od.o.categories = 4
			for &cs in ([]Case{grp, aux, zi, hu, ce, st_, od}) {
				fit: ^c.Bayes_Bayes_Glm
				c.wotan_set_seed(17)
				s := c.wotan_bayes_glm(&x[0], cs.y, N, 1, c.Bayes_Glm_Family(int(cs.family)), &cs.o, &fit)
				ref: by.Bayes_Glm
				rok: bool
				{context.random_generator = seeded(&state, 17); ref, rok = by.bayes_glm(x[:], cs.y[:N], 1, cs.family, cs.l)}
				check(&ok, s, cs.what)
				step(&ok, rok && fit != nil && _bits_equal(fit.value.draws, ref.draws) && _bits_equal(fit.value.log_lik, ref.log_lik), cs.what)
				// the model alone, and its log density as a callback
				m: ^c.Bayes_Bayes_Glm_Model
				check(&ok, c.wotan_bayes_glm_model_new(&x[0], cs.y, N, 1, c.Bayes_Glm_Family(int(cs.family)), &cs.o, &m), cs.what)
				if m != nil && rok {
					d := m.value.dim
					q, g1, g2 := make([]f64, d, context.temp_allocator), make([]f64, d, context.temp_allocator), make([]f64, d, context.temp_allocator)
					for &v, i in q {v = 0.1 * math.sin(f64(i) + 1)}
					a := c.wotan_bayes_glm_log_density(raw_data(q), i64(d), raw_data(g1), i64(d), m)
					b := by.bayes_glm_log_density(q, g2, &ref.model)
					step(&ok, a == b && _bits_equal(g1, g2) && a == c.wotan_bayes_glm_log_density(raw_data(q), i64(d), nil, 0, m), "bayes_glm_log_density")
					step(&ok, math.is_nan(c.wotan_bayes_glm_log_density(raw_data(q), i64(d) - 1, nil, 0, m)) && math.is_nan(c.wotan_bayes_glm_log_density(raw_data(q), i64(d), raw_data(g1), 1, m)) && math.is_nan(c.wotan_bayes_glm_log_density(raw_data(q), i64(d), nil, 0, nil)), "log density of wrong sizes")
					lp: f64
					step(&ok, c.wotan_bayes_bayes_glm_log_prior(m, raw_data(q), i64(d) - 1, &lp) == .Invalid_Argument, "log prior of a short x")
					nat: ^c.Array_F64
					step(&ok, c.wotan_bayes_bayes_glm_natural(m, raw_data(q), i64(d) + 1, &nat) == .Invalid_Argument, "natural of a long x")
				}
				c.wotan_bayes_bayes_glm_model_free(m)
				nl: ^c.String_List
				check(&ok, c.wotan_bayes_glm_param_names(fit, nil, &nl), "names")
				lnames := by.bayes_glm_param_names(&ref, context.temp_allocator)
				step(&ok, names_equal(nl, lnames), "names")
				c.wotan_string_list_free(nl)
				c.wotan_bayes_bayes_glm_free(fit)
				by.bayes_glm_destroy(&ref)
			}
			// prior draws, a saved fit, predictions with new rows
			pr: ^c.Bayes_Bayes_Glm
			c.wotan_set_seed(23)
			check(&ok, c.wotan_bayes_glm_prior(&x[0], &yc[0], N, 1, .Poisson, &grp.o, 50, &pr), "prior")
			lp: by.Bayes_Glm
			{context.random_generator = seeded(&state, 23); lp, _ = by.bayes_glm_prior(x[:], yc[:], 1, .Poisson, grp.l, 50)}
			step(&ok, pr != nil && _bits_equal(pr.value.draws, lp.draws), "prior draws")
			path := strings.clone_to_cstring(fmt.tprintf("%s/capi_glm_fit.parquet", os.get_env("TEMP", context.temp_allocator)), context.temp_allocator)
			saved: i32
			check(&ok, c.wotan_bayes_bayes_glm_save(pr, path, &saved), "save")
			back: ^c.Bayes_Bayes_Glm
			check(&ok, c.wotan_bayes_glm_load(path, &x[0], &yc[0], N, 1, .Poisson, &grp.o, &back), "load")
			step(&ok, saved != 0 && back != nil && _bits_equal(back.value.draws, lp.draws), "a saved fit")
			none: ^c.Bayes_Bayes_Glm
			step(&ok, c.wotan_bayes_glm_load(path, &x[0], &yc[0], N, 1, .Gaussian, &o0, &none) == .Failed && none == nil, "a fit loaded into another model")
			os.remove(string(path))
			xn := [3]f64{0.1, 0.5, -0.4}
			g0, g1, off := [3]i64{0, 9, -1}, [3]i64{2, 2, 7}, [3]f64{0.2, 0, -0.1}
			gp := [2][^]i64{&g0[0], &g1[0]}
			nr: c.Bayes_Glm_New_Rows
			c.wotan_bayes_glm_new_rows_init(&nr)
			nr.groups, nr.terms, nr.offset = &gp[0], 2, &off[0]
			nd: ^c.Bayes_Glm_New_Data
			check(&ok, c.wotan_bayes_glm_new_data_new(3, &nr, &nd), "new data")
			arr, arr0: ^c.Array_F64
			c.wotan_set_seed(5)
			check(&ok, c.wotan_bayes_bayes_glm_predict(back, &xn[0], 3, nd, &arr), "predict")
			c.wotan_set_seed(5)
			check(&ok, c.wotan_bayes_bayes_glm_predict(back, &xn[0], 3, nil, &arr0), "predict without new data")
			la1, la0: []f64
			{context.random_generator = seeded(&state, 5); la1, _ = by.bayes_glm_predict(lp, xn[:], {groups = transmute([]int)g0[:], more_groups = {transmute([]int)g1[:]}, offset = off[:]})}
			{context.random_generator = seeded(&state, 5); la0, _ = by.bayes_glm_predict(lp, xn[:])}
			step(&ok, arr != nil && arr0 != nil && _bits_equal(arr.data, la1) && _bits_equal(arr0.data, la0) && !_bits_equal(la1, la0), "predictions")
			delete(la1); delete(la0)
			c.wotan_array_f64_free(arr)
			c.wotan_array_f64_free(arr0)
			c.wotan_bayes_glm_new_data_free(nd)
			c.wotan_bayes_bayes_glm_free(back)
			c.wotan_bayes_bayes_glm_free(pr)
			by.bayes_glm_destroy(&lp)
			// refused
			bad := grp.o
			tm[0].struct_size = 0
			step(&ok, c.wotan_bayes_glm(&x[0], &yc[0], N, 1, .Poisson, &bad, &none) == .Invalid_Argument && none == nil, "a term without struct_size")
			tm[0].struct_size = size_of(c.Bayes_Glm_Group_Term)
			tm[0].groups_len = N - 1
			step(&ok, c.wotan_bayes_glm(&x[0], &yc[0], N, 1, .Poisson, &bad, &none) != .Ok, "a short group array")
			tm[0].groups_len = N
			ce.o.censoring[3] = c.Bayes_Censoring(9)
			step(&ok, c.wotan_bayes_glm(&x[0], &yp[0], N, 1, .Lognormal, &ce.o, &none) == .Invalid_Argument, "a censoring out of range")
			yo[5] = 1e12
			step(&ok, c.wotan_bayes_glm(&x[0], &yo[0], N, 1, .Ordinal, nil, &none) != .Ok, "a wild category")
			step(&ok, c.wotan_bayes_glm(&x[0], &yo[0], N, 1, .Categorical, nil, &none) != .Ok && none == nil, "a wild category")
			bad = o0
			bad.prior.kind = c.Bayes_Coef_Prior_Kind(44)
			step(&ok, c.wotan_bayes_glm(&x[0], &yg[0], N, 1, .Gaussian, &bad, &none) == .Invalid_Argument, "a prior out of range")
		}
		expect(&passed, &total, ok, "GLMs from C with varying slopes, offsets, priors, smooth terms, a modelled sigma, zero inflation, censoring and an empty category: the library's draws, log likelihoods, names and log densities (with gradients) bit for bit; prior draws, a saved fit and predictions for new groups too; bad sizes, enums, terms and categories are refused")

		// DataFrames
		ok = true
		{
			df: ^c.Core_Dataframe
			check(&ok, c.wotan_core_dataframe_new(&df), "dataframe")
			sites, arms: [N]cstring
			SITE := [4]cstring{"north", "south", "east", "west"}
			ARM := [3]cstring{"a", "b", "c"}
			for i in 0 ..< N {sites[i], arms[i] = SITE[g[i]], ARM[h[i]]}
			c.wotan_core_dataframe_add_f64(df, "x", &x[0], N)
			c.wotan_core_dataframe_add_f64(df, "z", &z[0], N)
			c.wotan_core_dataframe_add_f64(df, "y", &yg[0], N)
			c.wotan_core_dataframe_add_f64(df, "y2", &yp[0], N)
			c.wotan_core_dataframe_add_string(df, "site", &sites[0], N)
			c.wotan_core_dataframe_add_string(df, "arm", &arms[0], N)
			preds := [2]cstring{"x", "arm"}
			aux := [1]cstring{"z"}
			sl := [1]cstring{"x"}
			o: c.Bayes_Glm_Options
			c.wotan_bayes_glm_options_init(&o)
			o.sample = &so
			o.prior = {kind = .Normal, scale = 2}
			d: c.Bayes_Glm_Df_Options
			c.wotan_bayes_glm_df_options_init(&d)
			t: c.Bayes_Glm_Df_Term
			c.wotan_bayes_glm_df_term_init(&t)
			t.groups, t.slopes, t.slopes_len = "site", &sl[0], 1
			s: c.Bayes_Glm_Smooth
			c.wotan_bayes_glm_smooth_init(&s)
			s.k = 6
			sc := [1]cstring{"z"}
			d.terms, d.terms_len, d.aux, d.aux_len = &t, 1, &aux[0], 1
			d.smooths, d.smooth_columns, d.smooths_len = &s, &sc[0], 1
			fit: ^c.Bayes_Bayes_Glm
			dz: ^c.Bayes_Glm_Design
			c.wotan_set_seed(31)
			check(&ok, c.wotan_bayes_glm_from_df(df, "y", &preds[0], 2, .Gaussian, &d, &o, &fit, &dz), "glm_from_df")
			lf: by.Bayes_Glm
			ld: by.Glm_Design
			{
				context.random_generator = seeded(&state, 31)
				lf, ld, _ = by.bayes_glm_from_df(&df.df, "y", {"x", "arm"}, .Gaussian, {
					terms = {{groups = "site", slopes = {"x"}}}, aux = {"z"}, smooths = {{column = "z", smooth = {k = 6}}},
				}, {sample = ls, prior = {kind = .Normal, scale = 2}})
			}
			step(&ok, fit != nil && len(lf.draws) > 0 && _bits_equal(fit.value.draws, lf.draws), "a GLM of columns")
			nl: ^c.String_List
			check(&ok, c.wotan_bayes_glm_param_names(fit, dz, &nl), "names")
			ln := by.bayes_glm_param_names(&lf, context.temp_allocator, &ld)
			step(&ok, names_equal(nl, ln) && slice.contains(ln, "b_arm[T.b]"), "names of columns")
			c.wotan_string_list_free(nl)
			fr: ^c.Core_Dataframe
			check(&ok, c.wotan_bayes_bayes_glm_draws_frame(fit, dz, &fr), "draws frame")
			step(&ok, c.wotan_core_dataframe_rows(fr) == 80, "draws frame")
			c.wotan_core_dataframe_free(fr)
			buf: [16]byte
			k := c.wotan_bayes_glm_design_get_group_labels(dz, 0, 1, &buf[0], 16)
			step(&ok, c.wotan_bayes_glm_design_count_group_labels(dz, 0) == 4 && k > 0 && string(buf[:k]) == ld.group_labels[0][1] && c.wotan_bayes_glm_design_get_group_labels(dz, 0, 4, &buf[0], 16) == -1, "group labels")
			step(&ok, c.wotan_bayes_glm_design_get_x(dz) != nil && c.wotan_bayes_glm_design_get_aux(dz) != nil && c.wotan_bayes_glm_design_get_zi(dz) == nil, "the designs")
			// new rows with x shifted by 1
			set: c.Stats_Model_Set
			c.wotan_stats_model_set_init(&set)
			set.name, set.value, set.shift = "x", 1, 1
			ax, ay: ^c.Array_F64
			nd: ^c.Bayes_Glm_New_Data
			rows: ^c.Array_I64
			check(&ok, c.wotan_bayes_glm_design_new(dz, df, &set, 1, 0, &ax, &nd, &rows), "design new")
			c.wotan_set_seed(8)
			check(&ok, c.wotan_bayes_bayes_glm_predict(fit, raw_data(ax.data), i64(len(ax.data)), nd, &ay), "predict")
			lx, lnew, lrows, lok := by.glm_design_new(&ld, &df.df, {{name = "x", value = 1, shift = true}}, allocator = context.temp_allocator)
			ly: []f64
			{context.random_generator = seeded(&state, 8); ly, _ = by.bayes_glm_predict(lf, lx, lnew)}
			step(&ok, lok && _bits_equal(ax.data, lx) && slice.equal(rows.data, transmute([]i64)lrows) && _bits_equal(ay.data, ly), "predictions of shifted rows")
			delete(ly)
			c.wotan_array_f64_free(ax)
			c.wotan_array_f64_free(ay)
			c.wotan_array_i64_free(rows)
			c.wotan_bayes_glm_new_data_free(nd)
			// refused: a missing column, and the design of another fit
			none: ^c.Bayes_Bayes_Glm
			step(&ok, c.wotan_bayes_glm_from_df(df, "nope", &preds[0], 2, .Gaussian, nil, &o, &none, nil) == .Failed && none == nil, "a missing column")
			other: ^c.Bayes_Bayes_Glm
			check(&ok, c.wotan_bayes_glm_from_df(df, "y", &preds[0], 1, .Gaussian, nil, &o, &other, nil), "glm_from_df")
			step(&ok, c.wotan_bayes_glm_param_names(other, dz, &nl) == .Invalid_Argument && c.wotan_bayes_bayes_glm_draws_frame(other, dz, &fr) == .Invalid_Argument, "another fit's design")
			// designs that differ in the number of predictors alone
			d2: ^c.Bayes_Glm_Design
			more: ^c.Bayes_Bayes_Glm
			check(&ok, c.wotan_bayes_glm_from_df(df, "y", &preds[0], 2, .Gaussian, nil, &o, &more, &d2), "glm_from_df")
			step(&ok, c.wotan_bayes_glm_param_names(other, d2, &nl) == .Invalid_Argument && nl == nil, "a design with more predictors")
			c.wotan_bayes_bayes_glm_free(other)
			c.wotan_bayes_bayes_glm_free(more)
			c.wotan_bayes_glm_design_free(d2)
			c.wotan_bayes_glm_design_free(dz)
			c.wotan_bayes_bayes_glm_free(fit)
			by.bayes_glm_destroy(&lf)
			by.glm_design_destroy(&ld)

			// multivariate regression, predictors per response
			resp := [2]cstring{"y", "y2"}
			p1, p2 := [1]cstring{"x"}, [2]cstring{"x", "arm"}
			pp := [2][^]cstring{&p1[0], &p2[0]}
			pl := [2]i64{1, 2}
			md: c.Bayes_Mvreg_Df_Options
			c.wotan_bayes_mvreg_df_options_init(&md)
			md.predictors, md.predictors_lens, md.predictors_count, md.groups = &pp[0], &pl[0], 2, "site"
			mo: c.Bayes_Bayes_Mvreg_Options
			c.wotan_bayes_bayes_mvreg_options_init(&mo)
			mo.sample, mo.lkj_rescor = &so, 2
			mf: ^c.Bayes_Bayes_Mvreg_Result
			mz: ^c.Bayes_Mvreg_Design
			c.wotan_set_seed(41)
			check(&ok, c.wotan_bayes_mvreg_from_df(df, &resp[0], 2, nil, 0, &md, &mo, &mf, &mz), "mvreg_from_df")
			lm: by.Bayes_Mvreg
			lz: by.Mvreg_Design
			{
				context.random_generator = seeded(&state, 41)
				lm, lz, _ = by.bayes_mvreg_from_df(&df.df, {"y", "y2"}, nil, {predictors = {{"x"}, {"x", "arm"}}, groups = "site"}, {sample = ls, lkj_rescor = 2})
			}
			step(&ok, mf != nil && len(lm.draws) > 0 && _bits_equal(mf.value.draws, lm.draws), "a multivariate regression of columns")
			check(&ok, c.wotan_bayes_mvreg_param_names(mf, mz, &nl), "names")
			step(&ok, names_equal(nl, by.bayes_mvreg_param_names(&lm, context.temp_allocator, &lz)), "mvreg names")
			c.wotan_string_list_free(nl)
			for mean in 0 ..< 2 {
				c.wotan_set_seed(9)
				check(&ok, c.wotan_bayes_mvreg_predict_df(mf, mz, df, &set, 1, i32(mean), &ay, &rows), "mvreg_predict_df")
				xs, new, lr, _ := by.mvreg_design_new(&lz, &df.df, {{name = "x", value = 1, shift = true}})
				{
					context.random_generator = seeded(&state, 9)
					if mean == 1 {ly, _ = by.bayes_mvreg_mean(&lm, xs, new)} else {ly, _ = by.bayes_mvreg_predict(&lm, xs, new)}
				}
				step(&ok, _bits_equal(ay.data, ly) && len(ly) == 80 * N * 2 && slice.equal(rows.data, transmute([]i64)lr), "mvreg predictions of columns")
				c.wotan_array_f64_free(ay)
				c.wotan_array_i64_free(rows)
				// the same rows as arrays
				cx: [2]c.Bayes_Mvreg_X
				for &e, i in cx {
					c.wotan_bayes_mvreg_x_init(&e)
					e.x, e.x_len, e.p = raw_data(xs[i].x), i64(len(xs[i].x)), i64(xs[i].p)
				}
				gr := [1][^]i64{(cast([^]i64)raw_data(new.groups[0]))}
				f := c.wotan_bayes_mvreg_mean if mean == 1 else c.wotan_bayes_mvreg_predict
				c.wotan_set_seed(9)
				check(&ok, f(mf, &cx[0], 2, &gr[0], 1, N, &ay), "mvreg_predict")
				step(&ok, _bits_equal(ay.data, ly), "mvreg predictions of arrays")
				c.wotan_array_f64_free(ay)
				delete(ly)
				// new groups: no arrays, or a NULL one
				gr[0] = nil
				a2: ^c.Array_F64
				c.wotan_set_seed(9)
				check(&ok, f(mf, &cx[0], 2, &gr[0], 1, N, &ay), "mvreg new groups")
				c.wotan_set_seed(9)
				check(&ok, f(mf, &cx[0], 2, nil, 0, N, &a2), "mvreg new groups")
				{
					context.random_generator = seeded(&state, 9)
					if mean == 1 {ly, _ = by.bayes_mvreg_mean(&lm, xs)} else {ly, _ = by.bayes_mvreg_predict(&lm, xs)}
				}
				step(&ok, _bits_equal(ay.data, ly) && _bits_equal(a2.data, ly), "mvreg predictions of new groups")
				delete(ly)
				c.wotan_array_f64_free(ay)
				c.wotan_array_f64_free(a2)
				step(&ok, f(mf, &cx[0], 2, nil, 0, N - 1, &ay) == .Invalid_Argument && ay == nil && f(mf, &cx[0], 1, nil, 0, N, &ay) != .Ok, "mvreg sizes")
				by.mvreg_new_destroy(xs, &new)
				delete(lr)
			}
			step(&ok, c.wotan_bayes_mvreg_design_count_x(mz) == 2 && c.wotan_bayes_mvreg_design_get_x(mz, 2) == nil && c.wotan_bayes_mvreg_design_get_x(mz, 1) != nil && c.wotan_bayes_mvreg_design_count_group_labels(mz, 0) == 4, "mvreg design")
			small: ^c.Bayes_Bayes_Mvreg_Result
			mo2 := mo
			check(&ok, c.wotan_bayes_mvreg_from_df(df, &resp[0], 2, &p1[0], 1, nil, &mo2, &small, nil), "mvreg_from_df")
			step(&ok, c.wotan_bayes_mvreg_param_names(small, mz, &nl) == .Invalid_Argument && c.wotan_bayes_bayes_mvreg_draws_frame(small, mz, &fr) == .Invalid_Argument && c.wotan_bayes_mvreg_predict_df(small, mz, df, nil, 0, 0, &ay, &rows) == .Invalid_Argument, "another multivariate fit's design")
			c.wotan_bayes_bayes_mvreg_result_free(small)
			// its log density
			mm := c.wotan_bayes_bayes_mvreg_result_get_model(mf)
			dim := lm.model.dim
			q, g1, g2 := make([]f64, dim, context.temp_allocator), make([]f64, dim, context.temp_allocator), make([]f64, dim, context.temp_allocator)
			for &v, i in q {v = 0.2 * math.cos(f64(i))}
			step(&ok, c.wotan_bayes_mvreg_log_density(raw_data(q), i64(dim), raw_data(g1), i64(dim), mm) == by.bayes_mvreg_log_density(q, g2, &lm.model) && _bits_equal(g1, g2), "mvreg log density")
			v: f64
			step(&ok, c.wotan_bayes_bayes_mvreg_log_likelihood(mm, raw_data(q), i64(dim) - 1, &v) == .Invalid_Argument, "mvreg log likelihood of a short x")
			c.wotan_bayes_mvreg_design_free(mz)
			c.wotan_bayes_bayes_mvreg_result_free(mf)
			by.bayes_mvreg_destroy(&lm)
			by.mvreg_design_destroy(&lz)
			c.wotan_core_dataframe_free(df)
		}
		expect(&passed, &total, ok, "GLMs and multivariate regressions of DataFrame columns from C (contrasts, varying slopes, a smooth term, a modelled sigma, predictors per response): the library's draws, column names, group labels and predictions of shifted rows bit for bit; a missing column, another fit's design and sizes that do not match are refused")

		// the other models' log densities, and the samplers on them
		ok = true
		{
			density :: proc(ok: ^bool, what: string, cf: c.Bayes_Log_Density, cm: rawptr, lf: by.Log_Density, lm: rawptr, dim: int) {
				q, g1, g2 := make([]f64, dim, context.temp_allocator), make([]f64, dim, context.temp_allocator), make([]f64, dim, context.temp_allocator)
				for &v, i in q {v = -0.3 + 0.1 * f64(i)}
				a := cf(raw_data(q), i64(dim), raw_data(g1), i64(dim), cm)
				b := lf(q, g2, lm)
				step(ok, a == b && !math.is_nan(a) && _bits_equal(g1, g2) && math.is_nan(cf(raw_data(q), i64(dim) + 1, nil, 0, cm)) && math.is_nan(cf(nil, i64(dim), nil, 0, cm)) && math.is_nan(cf(raw_data(q), i64(dim), nil, 0, nil)), what)
			}
			am: ^c.Bayes_Bayes_Arma_Model_Result
			check(&ok, c.wotan_bayes_bayes_arma_model(&yg[0], N, 1, 1, nil, &am), "arma model")
			la1, _ := by.bayes_arma_model(yg[:], 1, 1)
			density(&ok, "arma", c.wotan_bayes_arma_log_density, am, by.bayes_arma_log_density, &la1, la1.dim)
			gm: ^c.Bayes_Bayes_Garch_Model_Result
			check(&ok, c.wotan_bayes_bayes_garch_model(&z[0], N, 1, 1, nil, &gm), "garch model")
			lg1, _ := by.bayes_garch_model(z[:], 1, 1)
			density(&ok, "garch", c.wotan_bayes_garch_log_density, gm, by.bayes_garch_log_density, &lg1, lg1.dim)
			sp: c.Bayes_Dlm_Spec
			c.wotan_bayes_dlm_spec_init(&sp)
			dm: ^c.Bayes_Dlm_Model_Result
			check(&ok, c.wotan_bayes_dlm_model(&yg[0], N, &sp, &dm), "dlm model")
			ld1, _ := by.dlm_model(yg[:], {})
			density(&ok, "dlm", c.wotan_bayes_dlm_log_density, dm, by.dlm_log_density, &ld1, len(ld1.components))
			gt: c.Bayes_Gp_Term
			c.wotan_bayes_gp_term_init(&gt)
			pm: ^c.Bayes_Gp_Model_Result
			check(&ok, c.wotan_bayes_gp_model(&x[0], N, &yg[0], N, 1, &gt, 1, nil, 0, &pm), "gp model")
			lp1, _ := by.gp_model(x[:], yg[:], 1, {{}})
			density(&ok, "gp", c.wotan_bayes_gp_log_density, pm, by.gp_log_density, &lp1, lp1.dim)
			nl: ^c.String_List
			check(&ok, c.wotan_bayes_gp_param_names(pm, &nl), "gp names")
			step(&ok, names_equal(nl, by.gp_param_names(&lp1)), "gp names")
			c.wotan_string_list_free(nl)
			// NUTS on the ARMA model's own density, per chain
			o := so
			o.has_gradient = 1
			sr: ^c.Bayes_Sample_Result
			c.wotan_set_seed(3)
			check(&ok, c.wotan_bayes_sample(c.wotan_bayes_arma_log_density, am, i64(la1.dim), &o, &sr), "sample")
			lo := ls
			lo.has_gradient = true
			lr: by.Sample_Result
			{context.random_generator = seeded(&state, 3); lr, _ = by.sample(by.bayes_arma_log_density, &la1, la1.dim, lo)}
			step(&ok, _bits_equal(sr.value.samples, lr.samples), "NUTS on a model's log density")
			ch: ^c.Array_Array_F64
			check(&ok, c.wotan_bayes_sample_chains(sr, 1, &ch), "sample_chains")
			lch := by.sample_chains(lr, 1, context.temp_allocator)
			step(&ok, len(ch.rows) == 2 && _bits_equal(ch.rows[0], lch[0]) && _bits_equal(ch.rows[1], lch[1]), "sample_chains")
			c.wotan_array_array_f64_free(ch)
			step(&ok, c.wotan_bayes_sample_chains(sr, i64(la1.dim), &ch) == .Invalid_Argument && ch == nil, "a coordinate out of range")
			c.wotan_bayes_sample_result_free(sr)
			by.sample_result_destroy(&lr)
			v: f64
			q: [32]f64
			step(&ok, c.wotan_bayes_bayes_arma_log_likelihood(am, &q[0], i64(la1.dim) + 1, &v) == .Invalid_Argument && c.wotan_bayes_bayes_garch_log_likelihood(gm, &q[0], 1, &v) == .Invalid_Argument, "log likelihoods of a wrong size")
			c.wotan_bayes_bayes_arma_model_result_free(am)
			c.wotan_bayes_bayes_garch_model_result_free(gm)
			c.wotan_bayes_dlm_model_result_free(dm)
			c.wotan_bayes_gp_model_result_free(pm)
			by.bayes_arma_model_destroy(&la1)
			by.bayes_garch_model_destroy(&lg1)
			by.dlm_model_destroy(&ld1)
			by.gp_model_destroy(&lp1)

			// predictive statistics
			ypr: [N * 3]f64
			for &e, i in ypr {e = yc[(i * 5) % N]}
			Stat :: struct {
				cf: c.Bayes_Ppc_Stat_Result,
				lf: by.Ppc_Stat,
			}
			for f in ([]Stat{{c.wotan_bayes_ppc_mean, by.ppc_mean}, {c.wotan_bayes_ppc_sd, by.ppc_sd}, {c.wotan_bayes_ppc_min, by.ppc_min}, {c.wotan_bayes_ppc_max, by.ppc_max}, {c.wotan_bayes_ppc_zeros, by.ppc_zeros}}) {
				r: ^c.Bayes_Ppc_Result
				check(&ok, c.wotan_bayes_ppc_stat(&yc[0], N, &ypr[0], N * 3, f.cf, nil, &r), "ppc_stat")
				l, _ := by.ppc_stat(yc[:], ypr[:], f.lf)
				step(&ok, r.value.observed == l.observed && _bits_equal(r.value.replicated, l.replicated) && r.value.p_value == l.p_value && math.is_nan(f.cf(nil, 0, nil)), "ppc statistics")
				c.wotan_bayes_ppc_result_free(r)
				by.ppc_destroy(&l)
			}
			// importance sampling and model weights
			ra: [200]f64
			for &e, i in ra {e = 0.8 * math.tan(1.4 * math.sin(f64(i) * 1.7))}
			lw: ^c.Array_F64
			kh, es: f64
			tl: i64
			check(&ok, c.wotan_bayes_psis(&ra[0], 200, 0.9, &lw, &kh, &es, &tl), "psis")
			lps, _ := by.psis(ra[:], 0.9)
			step(&ok, _bits_equal(lw.data, lps.log_weights) && kh == lps.k_hat && es == lps.ess && tl == i64(lps.tail_length), "psis")
			c.wotan_array_f64_free(lw)
			delete(lps.log_weights)
			ra[7] = math.nan_f64()
			step(&ok, c.wotan_bayes_psis(&ra[0], 200, 1, &lw, nil, nil, nil) == .Failed && lw == nil && c.wotan_bayes_psis(&ra[8], 100, 0, &lw, nil, nil, nil) == .Failed, "psis refusals")
			ll: [2][100 * 10]f64
			for &m, k in ll {for &e, i in m {e = -1 - 0.3 * math.sin(f64(i * (k + 3))) - 0.1 * f64((i + 3 * k) % 5)}}
			lr2: [2]by.Loo_Result
			hs: [2]^c.Bayes_Loo_Result
			for k in 0 ..< 2 {
				check(&ok, c.wotan_bayes_loo(&ll[k][0], 1000, 10, nil, 0, &hs[k]), "loo")
				lr2[k], _ = by.loo(ll[k][:], 10)
			}
			for m in by.Model_Weight_Method {
				c.wotan_set_seed(77)
				check(&ok, c.wotan_bayes_loo_model_weights(&hs[0], 2, c.Bayes_Model_Weight_Method(int(m)), 0, &lw), "weights")
				lwt: []f64
				{context.random_generator = seeded(&state, 77); lwt, _ = by.loo_model_weights(lr2[:], m)}
				step(&ok, len(lwt) == 2 && _bits_equal(lw.data, lwt), "model weights")
				delete(lwt)
				c.wotan_array_f64_free(lw)
			}
			hs2 := [2]^c.Bayes_Loo_Result{hs[0], nil}
			step(&ok, c.wotan_bayes_loo_model_weights(&hs2[0], 2, .Stacking, 0, &lw) == .Invalid_Argument && c.wotan_bayes_loo_model_weights(&hs[0], 2, c.Bayes_Model_Weight_Method(7), 0, &lw) == .Invalid_Argument, "weights refusals")
			for k in 0 ..< 2 {
				c.wotan_bayes_loo_result_free(hs[k])
				by.loo_destroy(&lr2[k])
			}
			// multinomial counts, model averaging, multivariate t posteriors
			al, cn, oa := [3]f64{1, 0.5, 2}, [3]i64{4, 0, 7}, [3]f64{}
			check(&ok, c.wotan_bayes_multinomial_posterior(&al[0], &cn[0], 3, &oa[0]), "multinomial")
			check(&ok, c.wotan_bayes_multinomial_log_evidence(&al[0], &cn[0], 3, &v), "multinomial evidence")
			step(&ok, oa == {5, 0.5, 9} && v == by.multinomial_log_evidence({al[:]}, {4, 0, 7}), "multinomial")
			cn[1] = -1
			step(&ok, c.wotan_bayes_multinomial_posterior(&al[0], &cn[0], 3, &oa[0]) == .Failed, "a negative count")
			X: [N * 3]f64
			for i in 0 ..< N {X[i * 3], X[i * 3 + 1], X[i * 3 + 2] = x[i], z[i], math.sin(f64(i) * 3.3)}
			bm: ^c.Bayes_Bma_Result
			zs, bb := by.ZELLNER_SIOW, by.BETA_BINOMIAL
			check(&ok, c.wotan_bayes_regression_bma(&X[0], N * 3, &yg[0], N, 3, c.Bayes_G_Prior_Kind(int(zs.kind)), zs.r, zs.a, zs.g, c.Bayes_Model_Prior_Kind(int(bb.kind)), bb.a, bb.b, bb.p, nil, &bm), "bma")
			lbm, _ := by.regression_bma(X[:], yg[:], 3)
			step(&ok, c.wotan_bayes_bma_median_model(bm) == by.bma_median_model(lbm) && c.wotan_bayes_bma_median_model(bm) & 3 == 3, "median model")
			for m, i in lbm.models {step(&ok, c.wotan_bayes_bma_result_get_models_include(bm, i64(i)) == m.include, "included predictors")}
			step(&ok, c.wotan_bayes_bma_result_get_models_include(bm, -1) == 0 && c.wotan_bayes_bma_predict(bm, &X[0], 2, &v, &kh) == .Invalid_Argument, "bma refusals")
			c.wotan_bayes_bma_result_free(bm)
			by.bma_destroy(&lbm)
			lpr: ^c.Bayes_Linear_Posterior_Result
			check(&ok, c.wotan_bayes_linear_posterior(&X[0], N * 3, &yg[0], N, 3, nil, &lpr), "linear posterior")
			llp, _ := by.linear_posterior(X[:], yg[:], 3)
			mt: c.Bayes_Mv_T
			check(&ok, c.wotan_bayes_linear_posterior_result_get_coefficients(lpr, &mt), "coefficients")
			step(&ok, mt.dim == 3 && mt.df == llp.coefficients.df && _bits_equal(mt.loc[:3], llp.coefficients.loc) && _bits_equal(mt.scale[:9], llp.coefficients.scale), "coefficients")
			sct: c.Bayes_Stats_Scaled_T
			step(&ok, c.wotan_bayes_linear_predictive(lpr, &X[0], 2, &sct) == .Invalid_Argument, "a short row")
			c.wotan_bayes_linear_posterior_result_free(lpr)
			by.linear_posterior_destroy(&llp)
		}
		expect(&passed, &total, ok, "the log densities of ARMA, GARCH, dynamic linear and Gaussian process models as C callbacks (values, gradients and a NUTS run), predictive statistics, PSIS, model weights, multinomial counts, the median probability model and multivariate t posteriors: the library's results bit for bit; wrong sizes give NaN or are refused")

		// tensor models
		ok = true
		{
			// y ~ N(alpha + b[group] + w' beta, sigma), b ~ N(0, tau); a
			// correlation matrix with an LKJ prior beside it
			Data :: struct {
				y, X:   []f64, // X: p x n, transposed
				g:      []i64,
				layout: ^c.Bayes_Param_Layout_Result,
				lib:    ^by.Param_Layout,
			}
			model_c :: proc "c" (p: ^c.Tensor, data: rawptr) -> ^c.Tensor {
				d := (^Data)(data)
				n := i64(len(d.y))
				a, b, beta, s, tau, L, bg, xt, xb, mu, y, e, e2, zero, one, t0, t1, t2, t3, t4, t5: ^c.Tensor
				if c.wotan_bayes_tensor_param(d.layout, p, "alpha", &a) != .Ok ||
				   c.wotan_bayes_tensor_param(d.layout, p, "b", &b) != .Ok ||
				   c.wotan_bayes_tensor_param(d.layout, p, "beta", &beta) != .Ok ||
				   c.wotan_bayes_tensor_param(d.layout, p, "sigma", &s) != .Ok ||
				   c.wotan_bayes_tensor_param(d.layout, p, "tau", &tau) != .Ok ||
				   c.wotan_bayes_tensor_param(d.layout, p, "L", &L) != .Ok ||
				   c.wotan_bayes_gather(b, raw_data(d.g), n, &bg) != .Ok ||
				   c.wotan_bayes_const_matrix(raw_data(d.X), 2 * n, 2, n, &xt) != .Ok ||
				   c.wotan_tensor_matmul(beta, xt, &xb) != .Ok ||
				   c.wotan_tensor_add(bg, xb, &e) != .Ok ||
				   c.wotan_bayes_broadcast(a, n, &e2) != .Ok ||
				   c.wotan_tensor_add(e, e2, &mu) != .Ok ||
				   c.wotan_bayes_const_row(raw_data(d.y), n, &y) != .Ok ||
				   c.wotan_bayes_const_fill(0, 1, &zero) != .Ok ||
				   c.wotan_bayes_const_fill(1, 1, &one) != .Ok ||
				   c.wotan_bayes_lp_normal(y, mu, s, &t0) != .Ok ||
				   c.wotan_bayes_lp_normal(b, zero, tau, &t1) != .Ok ||
				   c.wotan_bayes_lp_exponential(tau, one, &t2) != .Ok ||
				   c.wotan_bayes_lp_student_t(beta, one, zero, one, &t3) != .Ok ||
				   c.wotan_bayes_lp_lkj_cholesky(L, 3, 2, &t4) != .Ok ||
				   c.wotan_tensor_add(t0, t1, &t5) != .Ok ||
				   c.wotan_tensor_add(t5, t2, &t5) != .Ok ||
				   c.wotan_tensor_add(t5, t3, &t5) != .Ok ||
				   c.wotan_tensor_add(t5, t4, &t5) != .Ok {
					return nil
				}
				return t5
			}
			model_o :: proc(p: ^wt.Tensor, data: rawptr) -> ^wt.Tensor {
				d := (^Data)(data)
				n := len(d.y)
				at :: proc(d: ^Data, p: ^wt.Tensor, s: string) -> ^wt.Tensor {return by.tensor_param(d.lib^, p, s)}
				b, beta, tau := at(d, p, "b"), at(d, p, "beta"), at(d, p, "tau")
				mu := wt.tensor_add(wt.tensor_add(by.gather(b, transmute([]int)d.g), wt.tensor_matmul(beta, by.const_matrix(p, d.X, 2, n))), by.broadcast(at(d, p, "alpha"), n))
				zero, one := by.const_fill(p, 0, 1), by.const_fill(p, 1, 1)
				t := wt.tensor_add(by.lp_normal(by.const_row(p, d.y), mu, at(d, p, "sigma")), by.lp_normal(b, zero, tau))
				t = wt.tensor_add(t, by.lp_exponential(tau, one))
				t = wt.tensor_add(t, by.lp_student_t(beta, one, zero, one))
				return wt.tensor_add(t, by.lp_lkj_cholesky(at(d, p, "L"), 3, 2))
			}
			nm := [6][8]byte{}
			PN := [6]string{"alpha", "b", "beta", "sigma", "tau", "L"}
			PC := [6]c.Bayes_Constraint{.Real, .Real, .Real, .Positive, .Positive, .Cholesky_Corr}
			PS := [6]i64{0, 4, 2, 0, 0, 3}
			pars: [6]c.Bayes_Param
			for &p, i in pars {
				c.wotan_bayes_param_init(&p)
				copy(nm[i][:], PN[i])
				p.name, p.constraint, p.size = cstring(&nm[i][0]), PC[i], PS[i]
			}
			lay: ^c.Bayes_Param_Layout_Result
			check(&ok, c.wotan_bayes_param_layout(&pars[0], 6, &lay), "layout")
			// the layout keeps its own names
			for &b in nm {b = 'q'}
			ll, _ := by.param_layout({{name = "alpha"}, {name = "b", size = 4}, {name = "beta", size = 2}, {name = "sigma", constraint = .Positive}, {name = "tau", constraint = .Positive}, {name = "L", constraint = .Cholesky_Corr, size = 3}})
			XT: [2 * N]f64
			for i in 0 ..< N {XT[i], XT[N + i] = x[i], z[i]}
			data := Data{yg[:], XT[:], g[:], lay, &ll}
			prob: ^c.Bayes_Tensor_Problem
			check(&ok, c.wotan_bayes_tensor_problem_new(model_c, &data, lay, &prob), "problem")
			lprob := by.Tensor_Problem{model_o, &data, &ll}
			dim := ll.dim
			q, g1, g2 := make([]f64, dim, context.temp_allocator), make([]f64, dim, context.temp_allocator), make([]f64, dim, context.temp_allocator)
			for r in 0 ..< 3 {
				for &v, i in q {v = 0.4 * math.sin(f64(i * 3 + r))}
				a := c.wotan_bayes_tensor_log_density(raw_data(q), i64(dim), raw_data(g1), i64(dim), prob)
				b := by.tensor_log_density(q, g2, &lprob)
				step(&ok, a == b && !math.is_nan(a) && _bits_equal(g1, g2) && a == c.wotan_bayes_tensor_log_density(raw_data(q), i64(dim), nil, 0, prob), "a tensor model")
			}
			// chains in parallel
			o := so
			o.has_gradient, o.chains = 1, 4
			lo := ls
			lo.has_gradient, lo.chains = true, 4
			sr: ^c.Bayes_Sample_Result
			c.wotan_set_seed(13)
			check(&ok, c.wotan_bayes_sample(c.wotan_bayes_tensor_log_density, prob, i64(dim), &o, &sr), "sample")
			lr: by.Sample_Result
			{context.random_generator = seeded(&state, 13); lr, _ = by.sample(by.tensor_log_density, &lprob, dim, lo)}
			step(&ok, sr != nil && _bits_equal(sr.value.samples, lr.samples), "NUTS on a tensor model")
			dr: ^c.Bayes_Sample_Result
			check(&ok, c.wotan_bayes_params_draws(lay, sr, &dr), "params_draws")
			step(&ok, c.wotan_bayes_sample_result_get_dim(dr) == i64(ll.n_values), "params_draws")
			c.wotan_bayes_sample_result_free(dr)
			c.wotan_bayes_sample_result_free(sr)
			by.sample_result_destroy(&lr)
			// params_constrain writes its output and checks both lengths
			vals, lvals := make([]f64, ll.n_values, context.temp_allocator), make([]f64, ll.n_values, context.temp_allocator)
			lj: f64
			check(&ok, c.wotan_bayes_params_constrain(lay, raw_data(q), i64(dim), raw_data(vals), i64(len(vals)), &lj), "constrain")
			step(&ok, lj == by.params_constrain(ll, q, lvals) && _bits_equal(vals, lvals) && c.wotan_bayes_params_constrain(lay, raw_data(q), i64(dim), raw_data(vals), i64(len(vals)) - 1, &lj) == .Invalid_Argument && c.wotan_bayes_params_constrain(lay, raw_data(q), i64(dim) - 1, raw_data(vals), i64(len(vals)), &lj) == .Invalid_Argument, "constrain")
			// models that fail: NULL, not 1 x 1, a scope left open
			m_null :: proc "c" (p: ^c.Tensor, data: rawptr) -> ^c.Tensor {return nil}
			m_row :: proc "c" (p: ^c.Tensor, data: rawptr) -> ^c.Tensor {return p}
			m_open :: proc "c" (p: ^c.Tensor, data: rawptr) -> ^c.Tensor {
				out: ^c.Tensor
				c.wotan_tensor_scope_begin((^c.Tensor_Scope)(data), 0)
				c.wotan_tensor_sum(p, &out)
				return out
			}
			// a 1 x 1 constant is a density without a gradient
			m_const :: proc "c" (p: ^c.Tensor, data: rawptr) -> ^c.Tensor {
				out: ^c.Tensor
				c.wotan_bayes_const_fill(-3, 1, &out)
				return out
			}
			sc := c.wotan_tensor_scope_new()
			for f, i in ([]c.Bayes_Tensor_Model_Fn{m_null, m_row, m_open, m_const}) {
				pb: ^c.Bayes_Tensor_Problem
				check(&ok, c.wotan_bayes_tensor_problem_new(f, sc, nil, &pb), "problem")
				g1[0] = 5
				v := c.wotan_bayes_tensor_log_density(raw_data(q), 4, raw_data(g1), 4, pb)
				step(&ok, wt.graph_active_scope() == nil && (v == -3 && g1[0] == 0 if i == 3 else math.is_nan(v)), "a model that fails")
				c.wotan_bayes_tensor_problem_free(pb)
			}
			check(&ok, c.wotan_tensor_scope_free(sc), "scope free")
			none: ^c.Bayes_Tensor_Problem
			step(&ok, c.wotan_bayes_tensor_problem_new(nil, nil, nil, &none) == .Invalid_Argument && none == nil && math.is_nan(c.wotan_bayes_tensor_log_density(raw_data(q), i64(dim) - 1, nil, 0, prob)) && math.is_nan(c.wotan_bayes_tensor_log_density(raw_data(q), i64(dim), nil, 0, nil)), "problem refusals")
			c.wotan_bayes_tensor_problem_free(prob)

			// every lp_ function, its value and gradient
			scope := c.wotan_tensor_scope_new()
			th :: proc(t: ^wt.Tensor) -> ^c.Tensor {return (^c.Tensor)(rawptr(t))}
			leaf :: proc(v: []f64) -> ^wt.Tensor {
				m := la.matrix_new(f64, 1, len(v), context.allocator)
				copy(m.data, v)
				return wt.tensor_new(m, true, context.allocator)
			}
			// sums, differentiates and compares the gradients of ins
			same :: proc(ok: ^bool, what: string, s: c.Status, a: ^c.Tensor, b: ^wt.Tensor, ins: []^wt.Tensor) {
				check(ok, s, what)
				if a == nil {return}
				ta := (^wt.Tensor)(rawptr(a))
				step(ok, ta.data.rows == b.data.rows && _bits_equal(ta.data.data, b.data.data) && !math.is_nan(b.data.data[0]) && !math.is_inf(b.data.data[0]), what)
				grads: [2][dynamic]f64
				for t, k in ([]^wt.Tensor{ta, b}) {
					grads[k] = make([dynamic]f64, context.temp_allocator)
					for x in ins {wt.tensor_zero_grad(x)}
					wt.tensor_backward(t if t.data.cols == 1 else wt.tensor_sum(t))
					for x in ins {append(&grads[k], ..x.grad.data)}
				}
				step(ok, len(grads[0]) > 0 && _bits_equal(grads[0][:], grads[1][:]), what)
			}
			check(&ok, c.wotan_tensor_scope_begin(scope, 0), "scope")
			row := leaf({0.3, 0.7, 0.45, 0.2, 0.9})
			p1, p2, p3 := leaf({1.4}), leaf({0.6, 0.8, 1.1, 0.9, 1.3}), leaf({0.5})
			F2 :: struct {
				what: string,
				cf:   proc "c" (a, b: ^c.Tensor, out: ^^c.Tensor) -> c.Status,
				lf:   proc(a, b: ^wt.Tensor) -> ^wt.Tensor,
			}
			F3 :: struct {
				what: string,
				cf:   proc "c" (a, b, d: ^c.Tensor, out: ^^c.Tensor) -> c.Status,
				lf:   proc(a, b, d: ^wt.Tensor) -> ^wt.Tensor,
			}
			F4 :: struct {
				what: string,
				cf:   proc "c" (a, b, d, e: ^c.Tensor, out: ^^c.Tensor) -> c.Status,
				lf:   proc(a, b, d, e: ^wt.Tensor) -> ^wt.Tensor,
			}
			out: ^c.Tensor
			for f in ([]F2{
				{"exponential", c.wotan_bayes_lp_exponential, by.lp_exponential},
				{"exponential_pointwise", c.wotan_bayes_lp_exponential_pointwise, by.lp_exponential_pointwise},
				{"exponential_lccdf", c.wotan_bayes_lp_exponential_lccdf, by.lp_exponential_lccdf},
				{"exponential_lccdf_pointwise", c.wotan_bayes_lp_exponential_lccdf_pointwise, by.lp_exponential_lccdf_pointwise},
			}) {
				same(&ok, f.what, f.cf(th(row), th(p1), &out), out, f.lf(row, p1), {row, p1})
				step(&ok, f.cf(nil, th(p1), &out) == .Invalid_Argument && out == nil, f.what)
			}
			for f in ([]F3{
				{"normal", c.wotan_bayes_lp_normal, by.lp_normal},
				{"normal_pointwise", c.wotan_bayes_lp_normal_pointwise, by.lp_normal_pointwise},
				{"lognormal", c.wotan_bayes_lp_lognormal, by.lp_lognormal},
				{"lognormal_pointwise", c.wotan_bayes_lp_lognormal_pointwise, by.lp_lognormal_pointwise},
				{"cauchy", c.wotan_bayes_lp_cauchy, by.lp_cauchy},
				{"cauchy_pointwise", c.wotan_bayes_lp_cauchy_pointwise, by.lp_cauchy_pointwise},
				{"gamma", c.wotan_bayes_lp_gamma, by.lp_gamma},
				{"gamma_pointwise", c.wotan_bayes_lp_gamma_pointwise, by.lp_gamma_pointwise},
				{"inv_gamma", c.wotan_bayes_lp_inv_gamma, by.lp_inv_gamma},
				{"inv_gamma_pointwise", c.wotan_bayes_lp_inv_gamma_pointwise, by.lp_inv_gamma_pointwise},
				{"beta", c.wotan_bayes_lp_beta, by.lp_beta},
				{"beta_pointwise", c.wotan_bayes_lp_beta_pointwise, by.lp_beta_pointwise},
				{"weibull", c.wotan_bayes_lp_weibull, by.lp_weibull},
				{"weibull_pointwise", c.wotan_bayes_lp_weibull_pointwise, by.lp_weibull_pointwise},
				{"weibull_lccdf", c.wotan_bayes_lp_weibull_lccdf, by.lp_weibull_lccdf},
				{"weibull_lccdf_pointwise", c.wotan_bayes_lp_weibull_lccdf_pointwise, by.lp_weibull_lccdf_pointwise},
				{"normal_lcdf", c.wotan_bayes_lp_normal_lcdf, by.lp_normal_lcdf},
				{"normal_lcdf_pointwise", c.wotan_bayes_lp_normal_lcdf_pointwise, by.lp_normal_lcdf_pointwise},
				{"normal_lccdf", c.wotan_bayes_lp_normal_lccdf, by.lp_normal_lccdf},
				{"normal_lccdf_pointwise", c.wotan_bayes_lp_normal_lccdf_pointwise, by.lp_normal_lccdf_pointwise},
				{"lognormal_lccdf", c.wotan_bayes_lp_lognormal_lccdf, by.lp_lognormal_lccdf},
				{"lognormal_lccdf_pointwise", c.wotan_bayes_lp_lognormal_lccdf_pointwise, by.lp_lognormal_lccdf_pointwise},
			}) {
				same(&ok, f.what, f.cf(th(row), th(p1), th(p2), &out), out, f.lf(row, p1, p2), {row, p1, p2})
			}
			for f in ([]F4{
				{"student_t", c.wotan_bayes_lp_student_t, by.lp_student_t},
				{"student_t_pointwise", c.wotan_bayes_lp_student_t_pointwise, by.lp_student_t_pointwise},
			}) {
				same(&ok, f.what, f.cf(th(row), th(p1), th(p3), th(p2), &out), out, f.lf(row, p1, p3, p2), {row, p1, p2, p3})
			}
			ks, tr := [5]f64{2, 0, 3, 1, 1}, [5]f64{4, 2, 3, 5, 1}
			ki := [5]i64{2, 0, 1, 2, 1}
			li := transmute([]int)ki[:]
			same(&ok, "poisson", c.wotan_bayes_lp_poisson_log(&ks[0], 5, th(row), &out), out, by.lp_poisson_log(ks[:], row), {row})
			same(&ok, "poisson", c.wotan_bayes_lp_poisson_log_pointwise(&ks[0], 5, th(p3), &out), out, by.lp_poisson_log_pointwise(ks[:], p3), {p3})
			same(&ok, "binomial", c.wotan_bayes_lp_binomial_logit(&ks[0], &tr[0], 5, th(row), &out), out, by.lp_binomial_logit(ks[:], tr[:], row), {row})
			same(&ok, "binomial", c.wotan_bayes_lp_binomial_logit_pointwise(&ks[0], &tr[0], 5, th(row), &out), out, by.lp_binomial_logit_pointwise(ks[:], tr[:], row), {row})
			same(&ok, "neg binomial", c.wotan_bayes_lp_neg_binomial_2_log(&ks[0], 5, th(row), th(p1), &out), out, by.lp_neg_binomial_2_log(ks[:], row, p1), {row, p1})
			same(&ok, "neg binomial", c.wotan_bayes_lp_neg_binomial_2_log_pointwise(&ks[0], 5, th(row), th(p2), &out), out, by.lp_neg_binomial_2_log_pointwise(ks[:], row, p2), {row, p2})
			mu2, L2 := leaf({0.2, -0.1}), leaf({1.1, 0, 0.4, 0.8})
			same(&ok, "multi normal", c.wotan_bayes_lp_multi_normal_cholesky(&yg[0], 3, 2, th(mu2), th(L2), &out), out, by.lp_multi_normal_cholesky(yg[:6], 2, mu2, L2), {mu2, L2})
			same(&ok, "multi normal", c.wotan_bayes_lp_multi_normal_cholesky_pointwise(&yg[0], 3, 2, th(mu2), th(L2), &out), out, by.lp_multi_normal_cholesky_pointwise(yg[:6], 2, mu2, L2), {mu2, L2})
			et := [3]^wt.Tensor{row, p2, p3}
			ce := transmute([3]^c.Tensor)et
			same(&ok, "categorical", c.wotan_bayes_lp_categorical_logit(&ki[0], 5, &ce[0], 3, &out), out, by.lp_categorical_logit(li, et[:]), {row, p2, p3})
			same(&ok, "categorical", c.wotan_bayes_lp_categorical_logit_pointwise(&ki[0], 5, &ce[0], 3, &out), out, by.lp_categorical_logit_pointwise(li, et[:]), {row, p2, p3})
			cut := leaf({-0.2, 0.9})
			same(&ok, "ordered", c.wotan_bayes_lp_ordered_logistic(&ki[0], 5, th(row), th(cut), &out), out, by.lp_ordered_logistic(li, row, cut), {row, cut})
			same(&ok, "ordered", c.wotan_bayes_lp_ordered_logistic_pointwise(&ki[0], 5, th(row), th(cut), &out), out, by.lp_ordered_logistic_pointwise(li, row, cut), {row, cut})
			wts := leaf({-0.4, -1.1})
			comps := [2]^wt.Tensor{by.lp_normal_pointwise(row, p1, p3), by.lp_cauchy_pointwise(row, p3, p2)}
			cc := transmute([2]^c.Tensor)comps
			same(&ok, "mixture", c.wotan_bayes_lp_mixture(th(wts), &cc[0], 2, &out), out, by.lp_mixture(wts, comps[:]), {wts})
			same(&ok, "mixture", c.wotan_bayes_lp_mixture_pointwise(th(wts), &cc[0], 2, &out), out, by.lp_mixture_pointwise(wts, comps[:]), {wts})
			si, al := leaf({0.2, 0.5, 0.3}), leaf({1.5, 0.7, 2})
			same(&ok, "dirichlet", c.wotan_bayes_lp_dirichlet(th(si), th(al), &out), out, by.lp_dirichlet(si, al), {si, al})
			LC := leaf({1, 0, 0, 0.6, 0.8, 0, 0.3, 0.4, math.sqrt(f64(0.75))})
			same(&ok, "lkj", c.wotan_bayes_lp_lkj_cholesky(th(LC), 3, 1.7, &out), out, by.lp_lkj_cholesky(LC, 3, 1.7), {LC})
			dist: [9]f64
			for i in 0 ..< 3 {for j in 0 ..< 3 {dist[i * 3 + j] = abs(f64(i - j)) * 0.7}}
			for kn in ([]by.Gp_Kernel{.Squared_Exponential, .Matern12, .Matern32, .Matern52}) {
				same(&ok, "gp cov", c.wotan_bayes_tensor_gp_cov(c.Bayes_Gp_Kernel(int(kn)), &dist[0], 9, 3, th(p1), th(p3), 1e-8, &out), out, by.tensor_gp_cov(kn, dist[:], 3, p1, p3, 1e-8), {p1, p3})
			}
			bx := leaf(q)
			lv, ljt := by.tensor_constrain(ll, bx)
			cj: ^c.Tensor
			check(&ok, c.wotan_bayes_tensor_constrain(lay, th(bx), &out, &cj), "tensor_constrain")
			same(&ok, "tensor_constrain", .Ok, out, lv, {bx})
			same(&ok, "log jacobian", .Ok, cj, ljt, {bx})
			// refused inside a scope
			I :: c.Status.Invalid_Argument
			step(&ok, c.wotan_bayes_lp_normal(th(row), th(mu2), th(p1), &out) == I && out == nil, "rows of different lengths")
			ki[2] = 3
			step(&ok, c.wotan_bayes_lp_categorical_logit(&ki[0], 5, &ce[0], 3, &out) == I && c.wotan_bayes_lp_ordered_logistic(&ki[0], 5, th(row), th(cut), &out) == I, "categories out of range")
			step(&ok, c.wotan_bayes_lp_categorical_logit(&ki[0], 2, &ce[0], 1, &out) == I, "one category")
			step(&ok, c.wotan_bayes_gather(th(row), &ki[0], 5, &out) == .Ok && c.wotan_bayes_gather(th(mu2), &ki[0], 5, &out) == I && out == nil, "gather")
			step(&ok, c.wotan_bayes_lp_multi_normal_cholesky(&yg[0], 3, 2, th(mu2), th(mu2), &out) == I && c.wotan_bayes_lp_lkj_cholesky(th(L2), 3, 1, &out) == I && c.wotan_bayes_lp_lkj_cholesky(th(L2), 2, 0, &out) == I, "Cholesky factors of a wrong size")
			step(&ok, c.wotan_bayes_lp_mixture(th(wts), &ce[0], 3, &out) == I && c.wotan_bayes_lp_mixture(th(si), &ce[0], 3, &out) == I && c.wotan_bayes_lp_dirichlet(th(si), th(wts), &out) == I, "mixtures and simplexes of a wrong size")
			step(&ok, c.wotan_bayes_tensor_gp_cov(.Periodic, &dist[0], 9, 3, th(p1), th(p3), 0, &out) == I && c.wotan_bayes_tensor_gp_cov(.Matern12, &dist[0], 8, 3, th(p1), th(p3), 0, &out) == I, "gp covariances")
			step(&ok, c.wotan_bayes_tensor_param(lay, out if out != nil else th(row), "alpha", &out) == I && c.wotan_bayes_tensor_constrain(lay, th(row), &out, &cj) == I, "parameters of another layout")
			step(&ok, c.wotan_bayes_const_matrix(&x[0], 5, 2, 3, &out) == I && c.wotan_bayes_const_row(nil, 3, &out) == I && c.wotan_bayes_const_fill(1, 0, &out) == I && c.wotan_bayes_broadcast(th(row), 4, &out) == I, "constants")
			check(&ok, c.wotan_tensor_scope_end(scope), "scope end")
			step(&ok, c.wotan_bayes_lp_normal(th(row), th(p1), th(p1), &out) == I && strings.contains(last_error(), "graph scope") && c.wotan_bayes_const_fill(1, 1, &out) == I, "without a graph scope")
			c.wotan_tensor_scope_free(scope)
			for t in ([]^wt.Tensor{row, p1, p2, p3, mu2, L2, cut, wts, si, al, LC, bx}) {c.wotan_tensor_free(th(t))}
			c.wotan_bayes_param_layout_result_free(lay)
			by.param_layout_destroy(&ll)

			// a 1 x 1 correlation matrix has a value and no free parameter
			c1: [2]c.Bayes_Param
			for &p in c1 {c.wotan_bayes_param_init(&p)}
			c1[0].name, c1[1].name = "L", "m"
			c1[0].constraint, c1[0].size = .Cholesky_Corr, 1
			check(&ok, c.wotan_bayes_param_layout(&c1[0], 2, &lay), "layout")
			m_sum :: proc "c" (p: ^c.Tensor, data: rawptr) -> ^c.Tensor {
				o: ^c.Tensor
				c.wotan_tensor_sum(p, &o)
				return o
			}
			check(&ok, c.wotan_bayes_tensor_problem_new(m_sum, nil, lay, &prob), "problem")
			one := [1]f64{0.25}
			step(&ok, c.wotan_bayes_tensor_log_density(&one[0], 1, raw_data(g1), 1, prob) == 1.25 && g1[0] == 1, "a 1 x 1 correlation matrix")
			c.wotan_bayes_tensor_problem_free(prob)
			c.wotan_bayes_param_layout_result_free(lay)
			check(&ok, c.wotan_bayes_param_layout(&c1[0], 1, &lay), "layout")
			step(&ok, c.wotan_bayes_tensor_problem_new(m_sum, nil, lay, &prob) == .Invalid_Argument, "a layout without free parameters")
			c.wotan_bayes_param_layout_result_free(lay)
		}
		expect(&passed, &total, ok, "tensor models from C: a hierarchical regression written with C tensor operations gives the values, gradients and NUTS draws (four chains in parallel) of the same model in Odin bit for bit, as do all lp_ functions, Gaussian process covariances and constrained parameters with their gradients; a layout keeps its own names; failing models give NaN; wrong sizes, categories and calls outside a graph scope are refused")
	}

	// 40. the rest of stats from C: tests and plots that take a distribution,
	// permutation tests and bootstraps of a C statistic, 2 x 2 tables, tests
	// on matrices of groups, spline bases, lowess, nonlinear least squares
	// with a callback the fit keeps, summaries as text and nested fields
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		seeded :: proc(state: ^rand.Default_Random_State, seed: u64) -> runtime.Random_Generator {
			state^ = rand.create(seed)
			return rand.default_random_generator(state)
		}
		test_is :: proc(a: c.Stats_Test_Result, b: st.Test_Result) -> bool {
			return _bits_equal({a.statistic, a.p_value, a.df, a.df2}, {b.statistic, b.p_value, b.df, b.df2})
		}
		array_is :: proc(a: ^^c.Array_F64, want: []f64) -> bool { // and frees it
			same := a^ != nil && _bits_equal(a^.data, want)
			c.wotan_array_f64_free(a^)
			a^ = nil
			return same
		}
		rows_are :: proc(a: ^^c.Array_Array_F64, want: [][]f64) -> bool {
			same := a^ != nil && len(a^.rows) == len(want)
			if same {for r, i in a^.rows {same &&= _bits_equal(r, want[i])}}
			c.wotan_array_array_f64_free(a^)
			a^ = nil
			return same
		}
		labels_are :: proc(l: ^^c.String_List, want: []string) -> bool {
			same := l^ != nil && slice.equal(l^.items, want)
			c.wotan_string_list_free(l^)
			l^ = nil
			return same
		}
		ta := context.temp_allocator
		state: rand.Default_Random_State
		N :: 24
		x, y, u: [N]f64
		for i in 0 ..< N {
			t := f64(i)
			x[i] = 0.4 * t + math.sin(t * 1.7)
			y[i] = 1 + 0.5 * x[i] + math.cos(t * 2.9)
			u[i] = 0.02 + 0.96 * (0.5 + 0.5 * math.sin(t * 3.3))
		}
		xp, yp, up := raw_data(x[:]), raw_data(y[:]), raw_data(u[:])

		// every distribution: KS, Cramer-von Mises and the probability plot
		dist_case :: proc(ok: ^bool, kind: c.Stats_Distribution, params: []f64, d: $D, x: []f64) {
			name := fmt.tprint(kind)
			r: c.Stats_Test_Result
			for alt in c.Stats_Alternative {
				check(ok, c.wotan_stats_ks_test_one_sample(raw_data(x), i64(len(x)), kind, raw_data(params), i64(len(params)), alt, .Auto, &r), name)
				want, wok := st.ks_test_one_sample(x, d, st.Alternative(alt))
				step(ok, wok && test_is(r, want), name)
			}
			check(ok, c.wotan_stats_cramer_von_mises(raw_data(x), i64(len(x)), kind, raw_data(params), i64(len(params)), &r), name)
			want, wok := st.cramer_von_mises(x, d)
			step(ok, wok && test_is(r, want), name)
			line: c.Stats_Prob_Plot_Line
			th, od: ^c.Array_F64
			check(ok, c.wotan_stats_prob_plot(raw_data(x), i64(len(x)), kind, raw_data(params), i64(len(params)), .R_Ppoints, &line, &th, &od), name)
			p, pok := st.prob_plot(x, d, .R_Ppoints, context.temp_allocator)
			step(ok, pok && _bits_equal({line.slope, line.intercept, line.r}, {p.slope, p.intercept, p.r}) && !math.is_nan(p.theoretical[1]), name)
			step(ok, array_is(&th, p.theoretical) && array_is(&od, p.ordered), name)
			step(ok, c.wotan_stats_cramer_von_mises(raw_data(x), i64(len(x)), kind, raw_data(params), i64(len(params)) + 1, &r) == .Invalid_Argument, name)
		}
		dist_case(&ok, .Normal, {4, 3}, st.Normal{4, 3}, x[:])
		dist_case(&ok, .Log_Normal, {1, 0.7}, st.Log_Normal{1, 0.7}, x[:])
		dist_case(&ok, .Student_T, {5}, st.Student_T{5}, x[:])
		dist_case(&ok, .Chi_Squared, {4}, st.Chi_Squared{4}, x[:])
		dist_case(&ok, .Fisher_F, {5, 9}, st.Fisher_F{5, 9}, x[:])
		dist_case(&ok, .Noncentral_T, {6, 1.5}, st.Noncentral_T{6, 1.5}, x[:])
		dist_case(&ok, .Noncentral_Chi_Squared, {3, 2}, st.Noncentral_Chi_Squared{3, 2}, x[:])
		dist_case(&ok, .Noncentral_F, {4, 11, 1.5}, st.Noncentral_F{4, 11, 1.5}, x[:])
		dist_case(&ok, .Studentized_Range, {4, 12}, st.Studentized_Range{4, 12}, x[1:4])
		dist_case(&ok, .Gamma, {2, 1.5}, st.Gamma{2, 1.5}, x[:])
		dist_case(&ok, .Beta, {1.2, 0.8}, st.Beta{1.2, 0.8}, u[:])
		dist_case(&ok, .Exponential, {0.3}, st.Exponential{0.3}, x[:])
		dist_case(&ok, .Uniform, {-1, 11}, st.Uniform{-1, 11}, x[:])
		dist_case(&ok, .Cauchy, {4, 2}, st.Cauchy{4, 2}, x[:])
		dist_case(&ok, .Laplace, {4, 2.5}, st.Laplace{4, 2.5}, x[:])
		dist_case(&ok, .Logistic, {4, 1.7}, st.Logistic{4, 1.7}, x[:])
		dist_case(&ok, .Gumbel, {3, 2}, st.Gumbel{3, 2}, x[:])
		dist_case(&ok, .Weibull, {1.4, 5}, st.Weibull{1.4, 5}, x[:])
		dist_case(&ok, .Gen_Extreme, {0.1, 3, 2}, st.Gen_Extreme{0.1, 3, 2}, x[:])
		dist_case(&ok, .Pareto, {1.5, 0.4}, st.Pareto{1.5, 0.4}, x[:])
		dist_case(&ok, .Gen_Pareto, {0.1, -0.5, 4}, st.Gen_Pareto{0.1, -0.5, 4}, x[:])
		dist_case(&ok, .Binomial, {12, 0.4}, st.Binomial{12, 0.4}, x[:])
		dist_case(&ok, .Poisson, {4.5}, st.Poisson{4.5}, x[:])
		dist_case(&ok, .Negative_Binomial, {3, 0.4}, st.Negative_Binomial{3, 0.4}, x[:])
		dist_case(&ok, .Geometric, {0.2}, st.Geometric{0.2}, x[:])
		dist_case(&ok, .Hypergeometric, {40, 15, 12}, st.Hypergeometric{40, 15, 12}, x[:])
		dist_case(&ok, .Inverse_Gamma, {3, 6}, st.Inverse_Gamma{3, 6}, x[:])
		dist_case(&ok, .Scaled_T, {5, 4, 2}, st.Scaled_T{5, 4, 2}, x[:])
		dist_case(&ok, .Beta_Binomial, {12, 2, 3}, st.Beta_Binomial{12, 2, 3}, x[:])

		// a distribution function in C, which may itself run such a test
		Cdf :: struct {
			d:     st.Normal,
			inner: c.Stats_Test_Result,
		}
		cd := Cdf{d = {4, 3}}
		plain :: proc "c" (x: f64, data: rawptr) -> f64 {
			context = runtime.default_context()
			return st.cdf((^Cdf)(data).d, x + 1)
		}
		cdf_fn :: proc "c" (x: f64, data: rawptr) -> f64 {
			context = runtime.default_context()
			d := (^Cdf)(data)
			v := [4]f64{1, 3, 4, x}
			c.wotan_stats_cramer_von_mises_fn(&v[0], 4, plain, data, &d.inner)
			return st.cdf(d.d, x)
		}
		tr: c.Stats_Test_Result
		check(&ok, c.wotan_stats_ks_test_one_sample_fn(xp, N, cdf_fn, &cd, .Greater, .Exact, &tr), "ks fn")
		{
			w1, _ := st.ks_test_one_sample(x[:], cd.d, .Greater, .Exact)
			step(&ok, test_is(tr, w1), "ks fn")
			check(&ok, c.wotan_stats_cramer_von_mises_fn(xp, N, cdf_fn, &cd, &tr), "cvm fn")
			w2, _ := st.cramer_von_mises(x[:], cd.d)
			step(&ok, test_is(tr, w2), "cvm fn")
			step(&ok, c.wotan_stats_cramer_von_mises_fn(xp, N, nil, nil, &tr) == .Invalid_Argument, "no cdf")
		}
		{
			np := [2]f64{4, 3}
			hp := [3]f64{40.5, 15, 12}
			step(&ok, c.wotan_stats_ks_test_one_sample(xp, N, c.Stats_Distribution(29), &np[0], 2, .Less, .Auto, &tr) == .Invalid_Argument, "unknown distribution")
			step(&ok, c.wotan_stats_ks_test_one_sample(xp, N, .Hypergeometric, &hp[0], 3, .Less, .Auto, &tr) == .Invalid_Argument, "a count that is not whole")
			step(&ok, c.wotan_stats_cramer_von_mises(xp, 1, .Normal, &np[0], 2, &tr) == .Failed, "one value")
		}
		// the fit by kind, and return levels of a GEV fit
		fit, fit2: c.Stats_Distribution_Fit
		for k in ([]c.Stats_Distribution{.Normal, .Exponential, .Uniform, .Laplace, .Gamma, .Weibull, .Gumbel, .Logistic, .Cauchy, .Gen_Extreme}) {
			check(&ok, c.wotan_stats_fit(xp[1:], N - 1, k, &fit), fmt.tprint(k))
			s := c.Status.Ok
			#partial switch k {
			case .Normal: s = c.wotan_stats_fit_normal(xp[1:], N - 1, &fit2)
			case .Exponential: s = c.wotan_stats_fit_exponential(xp[1:], N - 1, &fit2)
			case .Uniform: s = c.wotan_stats_fit_uniform(xp[1:], N - 1, &fit2)
			case .Laplace: s = c.wotan_stats_fit_laplace(xp[1:], N - 1, &fit2)
			case .Gamma: s = c.wotan_stats_fit_gamma(xp[1:], N - 1, &fit2)
			case .Weibull: s = c.wotan_stats_fit_weibull(xp[1:], N - 1, &fit2)
			case .Gumbel: s = c.wotan_stats_fit_gumbel(xp[1:], N - 1, &fit2)
			case .Logistic: s = c.wotan_stats_fit_logistic(xp[1:], N - 1, &fit2)
			case .Cauchy: s = c.wotan_stats_fit_cauchy(xp[1:], N - 1, &fit2)
			case .Gen_Extreme: s = c.wotan_stats_fit_gen_extreme(xp[1:], N - 1, &fit2)
			}
			step(&ok, s == .Ok && fit.params == fit2.params && fit.log_likelihood == fit2.log_likelihood, fmt.tprint(k))
		}
		step(&ok, c.wotan_stats_fit(up, N, .Beta, &fit2) == .Ok && fit2.n_params == 2, "beta fit")
		step(&ok, c.wotan_stats_fit(up, N, .Student_T, &fit2) == .Invalid_Argument && fit2.n_params == 0, "no fit of Student's t")
		{
			lf, lok := st.fit_gen_extreme(x[1:])
			rl: c.Stats_Return_Level
			for m in c.Stats_Return_Level_Method {
				check(&ok, c.wotan_stats_gev_return_level(&fit, xp[1:], N - 1, 50, 0.9, m, &rl), "return level")
				want, wok := st.gev_return_level(lf, x[1:], 50, 0.9, st.Return_Level_Method(m))
				step(&ok, lok && wok && _bits_equal({rl.level, rl.std_error, rl.ci_low, rl.ci_high}, {want.level, want.std_error, want.ci_low, want.ci_high}) && rl.method == m, "return level")
			}
			step(&ok, c.wotan_stats_gev_return_level(&fit2, xp, N, 50, 0.9, .Delta, &rl) == .Invalid_Argument, "not a GEV fit")
		}
		expect(&passed, &total, ok, "tests against a distribution from C: Kolmogorov-Smirnov, Cramer-von Mises and probability plots for all 29 distributions, a distribution function written in C (also one that runs a test itself), the fit by kind and GEV return levels give the library's results bit for bit; unknown distributions, a wrong number of parameters and fractional counts are refused")

		// permutation tests and bootstraps of a statistic written in C
		ok = true
		stat :: proc(s: [][]f64, data: rawptr) -> f64 { // a weighted difference of sums of squares
			v := 0.0
			for g, j in s {for e in g {v += e * e * (1 if j == 0 else -(^f64)(data)^) / f64(len(g))}}
			return v
		}
		cstat :: proc "c" (s: [^][^]f64, lens: [^]i64, count: i64, data: rawptr) -> f64 {
			context = runtime.default_context()
			rows: [12][]f64
			for j in 0 ..< count {rows[j] = s[j][:lens[j]]}
			return stat(rows[:count], data)
		}
		w8 := 0.7
		many: [10][^]f64
		many_l: [10]i64
		lmany: [10][]f64
		for j in 0 ..< 10 {
			many[j], many_l[j] = xp[2 * j:], 2
			lmany[j] = x[2 * j:][:2]
		}
		three := [3][^]f64{xp, yp[3:], up}
		three_l := [3]i64{4, 3, 2}
		equal_l := [3]i64{9, 9, 9}
		lthree := [][]f64{x[:4], y[3:6], u[:2]}
		lequal := [][]f64{x[:9], y[3:12], u[:9]}
		pr: c.Stats_Permutation_Result
		perm_is :: proc(a: c.Stats_Permutation_Result, b: st.Permutation_Result) -> bool {
			return a.statistic == b.statistic && a.p_value == b.p_value && int(a.n_resamples) == b.n_resamples && (a.exact == 1) == b.exact
		}
		for type in c.Stats_Permutation_Type {
			for alt, k in c.Stats_Alternative {
				par := k == 1
				null: ^c.Array_F64
				c.wotan_set_seed(21)
				check(&ok, c.wotan_stats_permutation_test(&three[0], &equal_l[0], 3, cstat, &w8, type, alt, 700, 1 if par else 0, &pr, &null), "permutation test")
				want: st.Permutation_Result
				wok: bool
				{
					context.random_generator = seeded(&state, 21)
					want, wok = st.permutation_test(lequal, stat, &w8, st.Permutation_Type(type), st.Alternative(alt), 700, true, par, ta)
				}
				step(&ok, wok && perm_is(pr, want) && !want.exact && array_is(&null, want.null_distribution), "permutation test")
			}
		}
		check(&ok, c.wotan_stats_permutation_test(&three[0], &three_l[0], 3, cstat, &w8, .Independent, .Two_Sided, 5000, 0, &pr, nil), "exact permutation test")
		{
			want, _ := st.permutation_test(lthree, stat, &w8, n_resamples = 5000)
			step(&ok, perm_is(pr, want) && pr.exact == 1 && pr.n_resamples == 1260, "exact permutation test: 9! / (4! 3! 2!) permutations")
		}
		// more samples than the callback's small buffer
		c.wotan_set_seed(4)
		check(&ok, c.wotan_stats_permutation_test(&many[0], &many_l[0], 10, cstat, &w8, .Independent, .Less, 300, 1, &pr, nil), "ten samples")
		{
			context.random_generator = seeded(&state, 4)
			want, _ := st.permutation_test(lmany[:], stat, &w8, .Independent, .Less, 300, parallel = true)
			step(&ok, perm_is(pr, want), "ten samples")
		}
		shortcut :: #type proc "c" (x: [^]f64, x_len: i64, y: [^]f64, y_len: i64, alternative: c.Stats_Alternative, n: i64, out: ^c.Stats_Permutation_Result) -> c.Status
		for f, i in ([]shortcut{c.wotan_stats_permutation_test_means, c.wotan_stats_permutation_test_paired, c.wotan_stats_permutation_test_correlation}) {
			c.wotan_set_seed(6)
			check(&ok, f(xp, 12, yp, 12, .Greater, 900, &pr), "shortcut")
			context.random_generator = seeded(&state, 6)
			want: st.Permutation_Result
			switch i {
			case 0: want, _ = st.permutation_test_means(x[:12], y[:12], .Greater, 900)
			case 1: want, _ = st.permutation_test_paired(x[:12], y[:12], .Greater, 900)
			case 2: want, _ = st.permutation_test_correlation(x[:12], y[:12], .Greater, 900)
			}
			step(&ok, perm_is(pr, want) && want.p_value > 0, "shortcut")
			step(&ok, f(xp, 12, yp, 12, .Greater, 0, &pr) == .Invalid_Argument, "no resamples")
		}
		step(&ok, c.wotan_stats_permutation_test(&three[0], &three_l[0], 3, nil, nil, .Independent, .Less, 10, 0, &pr, nil) == .Invalid_Argument, "no statistic")
		step(&ok, c.wotan_stats_permutation_test(&three[0], &three_l[0], 3, cstat, &w8, .Independent, .Less, max(i64), 0, &pr, nil) == .Invalid_Argument, "too many resamples")
		step(&ok, c.wotan_stats_permutation_test(&three[0], &three_l[0], 3, cstat, &w8, .Paired, .Less, 10, 0, &pr, nil) == .Failed, "paired samples of different lengths")

		br: c.Stats_Bootstrap_Result
		boot_is :: proc(a: c.Stats_Bootstrap_Result, b: st.Bootstrap_Result) -> bool {
			return _bits_equal({a.statistic, a.ci_low, a.ci_high, a.standard_error}, {b.statistic, b.ci_low, b.ci_high, b.standard_error})
		}
		Boot :: struct {
			conf:     f64,
			method:   c.Stats_Bootstrap_Method,
			paired:   bool,
			n:        int,
			resample: c.Stats_Bootstrap_Resample,
			parallel: bool,
			block:    int,
		}
		for b in ([]Boot{{0.95, .BCa, false, 9999, .IID, false, 1}, {0.8, .Percentile, true, 400, .IID, true, 1}, {0.9, .Basic, false, 300, .Moving_Block, false, 3}, {0.9, .Percentile, true, 300, .Stationary, true, 4}}) {
			o: c.Stats_Bootstrap_Options
			c.wotan_stats_bootstrap_options_init(&o)
			defaults := b.n == 9999
			if !defaults {
				o.confidence, o.method, o.paired, o.n_resamples = b.conf, b.method, 1 if b.paired else 0, i64(b.n)
				o.resample, o.parallel, o.block_size = b.resample, 1 if b.parallel else 0, i64(b.block)
			}
			dist: ^c.Array_F64
			c.wotan_set_seed(8)
			check(&ok, c.wotan_stats_bootstrap(&three[0], &equal_l[0], 3, cstat, &w8, nil if defaults else &o, &br, &dist), "bootstrap")
			want: st.Bootstrap_Result
			wok: bool
			{
				context.random_generator = seeded(&state, 8)
				want, wok = st.bootstrap(lequal, stat, &w8, b.conf, st.Bootstrap_Method(b.method), b.n, b.paired, true, b.parallel, st.Bootstrap_Resample(b.resample), b.block, ta)
			}
			step(&ok, wok && boot_is(br, want) && want.ci_low < want.ci_high && array_is(&dist, want.bootstrap_distribution), "bootstrap")
			again: c.Stats_Bootstrap_Result
			check(&ok, c.wotan_stats_bootstrap_interval(&three[0], &equal_l[0], 3, cstat, &w8, raw_data(want.bootstrap_distribution), i64(b.n), b.conf, b.method, 1 if b.paired else 0, &again), "bootstrap interval")
			step(&ok, again == br, "bootstrap interval")
			o.resample, o.method = .Stationary, .BCa
			step(&ok, c.wotan_stats_bootstrap(&three[0], &equal_l[0], 3, cstat, &w8, &o, &br, nil) == .Failed, "BCa with blocks")
			o.struct_size = 0
			step(&ok, c.wotan_stats_bootstrap(&three[0], &equal_l[0], 3, cstat, &w8, &o, &br, nil) == .Invalid_Argument, "no struct_size")
		}

		// 2 x 2 tables (the strata of R's UCBAdmissions, as int64 values)
		tab := []i64{512, 89, 313, 19, 353, 17, 207, 8, 120, 202, 205, 391, 138, 131, 279, 244, 53, 94, 138, 299, 22, 24, 351, 317}
		ltab := ([^][2][2]int)(raw_data(tab))[:6]
		holes := slice.clone(tab, ta) // tables with an empty cell, where add counts
		holes[0], holes[7] = 0, 0
		cr: c.Stats_Cmh_Result
		cmh_is :: proc(a: c.Stats_Cmh_Result, b: st.Cmh_Result) -> bool {
			return _bits_equal({a.statistic, a.p_value, a.odds_ratio, a.ci_low, a.ci_high}, {b.statistic, b.p_value, b.odds_ratio, b.ci_low, b.ci_high})
		}
		for k in 0 ..< 4 {
			corr, exact := k & 1 != 0, k & 2 != 0
			alt := c.Stats_Alternative(k % 3)
			check(&ok, c.wotan_stats_cmh_test(&tab[0], 6, 1 if corr else 0, 1 if exact else 0, alt, 0.9, &cr), "CMH")
			want, wok := st.cmh_test(ltab, corr, exact, st.Alternative(alt), 0.9)
			step(&ok, wok && cmh_is(cr, want), "CMH")
			check(&ok, c.wotan_stats_breslow_day_test(&tab[0], 6, i32(k & 1), &tr), "Breslow-Day")
			bd, _ := st.breslow_day_test(ltab, corr)
			step(&ok, test_is(tr, bd), "Breslow-Day")
			yi, vi: [6]f64
			check(&ok, c.wotan_stats_effect_sizes_binary(&holes[0], 6, c.Stats_Binary_Measure(k), 0.25, &yi[0], &vi[0]), "effect sizes")
			ly, lv, _ := st.effect_sizes_binary(([^][2][2]int)(raw_data(holes))[:6], st.Binary_Measure(k), 0.25, ta)
			step(&ok, _bits_equal(yi[:], ly) && _bits_equal(vi[:], lv), "effect sizes")
			mh: c.Stats_Meta_Mh_Result
			want_mh: st.Meta_Mh_Result
			if k < 3 {
				check(&ok, c.wotan_stats_meta_mantel_haenszel(&tab[0], 6, c.Stats_Mh_Measure(k), 1 if k == 0 else 0, 0.9, &mh), "Mantel-Haenszel")
				want_mh, _ = st.meta_mantel_haenszel(ltab, st.Mh_Measure(k), k == 0, 0.9)
			} else {
				check(&ok, c.wotan_stats_meta_peto(&tab[0], 6, 0.9, &mh), "Peto")
				want_mh, _ = st.meta_peto(ltab, 0.9)
			}
			step(&ok, _bits_equal({mh.estimate, mh.std_error, mh.p_value, mh.ci_low, mh.q, mh.cmh, mh.cmh_p_value, mh.tarone_p_value}, {want_mh.estimate, want_mh.std_error, want_mh.p_value, want_mh.ci_low, want_mh.q, want_mh.cmh, want_mh.cmh_p_value, want_mh.tarone_p_value}) && mh.k == 6, "meta-analysis of tables")
		}
		neg := []i64{1, 2, -3, 4}
		big := []i64{60_000, 2, 50_000, 4}
		step(&ok, c.wotan_stats_cmh_test(&neg[0], 1, 1, 0, .Less, 0.9, &cr) == .Invalid_Argument, "a negative count")
		step(&ok, c.wotan_stats_cmh_test(&big[0], 1, 1, 1, .Less, 0.9, &cr) == .Invalid_Argument, "an exact test of too many observations")

		// matrices of groups and raters
		gm := [3][^]f64{xp, yp, xp[12:]}
		gn := [3]i64{5, 7, 6}
		lg: [3][][]f64
		for g in 0 ..< 3 {
			lg[g] = make([][]f64, gn[g], ta)
			for i in 0 ..< gn[g] {lg[g][i] = gm[g][2 * i:][:2]}
		}
		mr: c.Stats_Manova_Result
		check(&ok, c.wotan_stats_manova_oneway(&gm[0], &gn[0], 3, 2, &mr), "MANOVA")
		{
			want, wok := st.manova_oneway(lg[:])
			step(&ok, wok && mr.df_hypothesis == want.df_hypothesis && mr.df_error == want.df_error, "MANOVA")
			for t, i in ([4]c.Stats_Manova_Test{mr.pillai, mr.wilks, mr.hotelling_lawley, mr.roy}) {
				wt4 := want.tests[st.Manova_Statistic(i)]
				step(&ok, _bits_equal({t.value, t.statistic, t.df1, t.df2, t.p_value}, {wt4.value, wt4.statistic, wt4.df1, wt4.df2, wt4.p_value}), "MANOVA")
			}
			bm: c.Stats_Box_M_Result
			check(&ok, c.wotan_stats_box_m(&gm[0], &gn[0], 3, 2, &bm), "Box's M")
			wb, _ := st.box_m(lg[:])
			step(&ok, _bits_equal({bm.m, bm.chi2, bm.df_chi2, bm.p_chi2, bm.statistic, bm.df1, bm.df2, bm.p_value}, {wb.m, wb.chi2, wb.df_chi2, wb.p_chi2, wb.statistic, wb.df1, wb.df2, wb.p_value}), "Box's M")
			step(&ok, c.wotan_stats_box_m(&gm[0], &gn[0], 3, 0, &bm) == .Invalid_Argument && c.wotan_stats_manova_oneway(&gm[0], &gn[0], 1, 2, &mr) == .Failed, "no columns, one group")
		}
		icc_is :: proc(a: c.Stats_Icc_Result, b: st.Icc_Result) -> bool {
			same := _bits_equal({a.ms_subjects, a.ms_raters, a.ms_error, a.ms_within}, {b.ms_subjects, b.ms_raters, b.ms_error, b.ms_within}) && int(a.n_subjects) == b.n_subjects && int(a.n_raters) == b.n_raters
			for r, i in ([6]c.Stats_Icc_Row{a.icc1, a.icc2, a.icc3, a.icc1k, a.icc2k, a.icc3k}) {
				w := b.rows[st.Icc_Type(i)]
				same &&= _bits_equal({r.icc, r.f, r.df1, r.df2, r.p_value, r.lower, r.upper}, {w.icc, w.f, w.df1, w.df2, w.p_value, w.lower, w.upper})
			}
			return same
		}
		{
			ptr: [6][^]f64
			ln: [6]i64
			lx: [6][]f64
			for i in 0 ..< 6 {ptr[i], ln[i], lx[i] = yp[4 * i:], 4, y[4 * i:][:4]}
			ic: c.Stats_Icc_Result
			check(&ok, c.wotan_stats_icc(&ptr[0], &ln[0], 6, 0.9, &ic), "ICC")
			want, wok := st.icc(lx[:], 0.9)
			step(&ok, wok && icc_is(ic, want), "ICC")
		}
		expect(&passed, &total, ok, "resampling, tables and groups from C: permutation tests (every type and alternative, exact and random, on several threads, ten samples) and bootstraps (BCa, percentile, basic, blocks, paired) of a C statistic, Cochran-Mantel-Haenszel, Breslow-Day, effect sizes and Mantel-Haenszel / Peto pooling of 2 x 2 tables, MANOVA, Box's M and the ICC give the library's results bit for bit; bad sizes, negative counts and too many resamples are refused")

		// frames
		ok = true
		frame: ^c.Core_Dataframe
		check(&ok, c.wotan_core_dataframe_new(&frame), "frame")
		defer c.wotan_core_dataframe_free(frame)
		names_s := [3]cstring{"low", "mid", "high"}
		site_s := [2]cstring{"b", "a"}
		arm, site: [N]cstring
		ev, cause: [N]i64
		tm: [N]f64
		for i in 0 ..< N {
			arm[i], site[i] = names_s[i % 3], site_s[(i / 3) % 2]
			ev[i], cause[i] = 1 if i % 4 != 0 else 0, i64((i * 5) % 3)
			tm[i] = 1 + abs(x[i]) + 0.3 * f64(i % 3)
		}
		check(&ok, c.wotan_core_dataframe_add_f64(frame, "x", xp, N), "x")
		check(&ok, c.wotan_core_dataframe_add_f64(frame, "y", yp, N), "y")
		check(&ok, c.wotan_core_dataframe_add_f64(frame, "u", up, N), "u")
		yo := y
		yo[N - 1] += 25 // an outlier for the influence flags
		check(&ok, c.wotan_core_dataframe_add_f64(frame, "yo", &yo[0], N), "yo")
		check(&ok, c.wotan_core_dataframe_add_f64(frame, "t", &tm[0], N), "t")
		check(&ok, c.wotan_core_dataframe_add_i64(frame, "event", &ev[0], N), "event")
		check(&ok, c.wotan_core_dataframe_add_i64(frame, "cause", &cause[0], N), "cause")
		check(&ok, c.wotan_core_dataframe_add_string(frame, "arm", &arm[0], N), "arm")
		check(&ok, c.wotan_core_dataframe_add_string(frame, "site", &site[0], N), "site")
		{
			raters := [3]cstring{"x", "y", "u"}
			ic: c.Stats_Icc_Result
			check(&ok, c.wotan_stats_icc_from_df(frame, &raters[0], 3, 0, &ic), "ICC of columns")
			want, _ := st.icc_from_df(&frame.df, {"x", "y", "u"})
			step(&ok, icc_is(ic, want) && ic.n_raters == 3, "ICC of columns")
			check(&ok, c.wotan_stats_icc_from_df(frame, nil, 0, 0, &ic), "ICC of all columns")
			step(&ok, ic.n_raters == 7, "ICC of all columns")

			lo: c.Stats_Logrank_Options
			c.wotan_stats_logrank_options_init(&lo)
			lo.weight = .Fleming_Harrington
			lo.p = 1
			lr: ^c.Stats_Logrank_Result
			lb: ^c.String_List
			check(&ok, c.wotan_stats_logrank_test_from_df(frame, "t", "event", "arm", &lo, "site", &lr, &lb), "log-rank")
			wl, wlab, wok := st.logrank_test_from_df(&frame.df, "t", "event", "arm", {weight = .Fleming_Harrington, p = 1}, "site", ta)
			step(&ok, wok && lr.value.test == wl.test && _bits_equal(lr.value.expected, wl.expected) && labels_are(&lb, wlab) && slice.equal(wlab, []string{"high", "low", "mid"}), "log-rank")
			c.wotan_stats_logrank_result_free(lr)
			check(&ok, c.wotan_stats_logrank_test_from_df(frame, "t", "event", "arm", nil, nil, &lr, nil), "log-rank without strata")
			wl, _, _ = st.logrank_test_from_df(&frame.df, "t", "event", "arm", allocator = ta)
			step(&ok, lr.value.test == wl.test, "log-rank without strata")
			c.wotan_stats_logrank_result_free(lr)
			step(&ok, c.wotan_stats_logrank_test_from_df(frame, "t", "nope", "arm", nil, nil, &lr, &lb) == .Failed && lr == nil && lb == nil, "a missing column")

			cf: ^c.Stats_Cif_Result
			check(&ok, c.wotan_stats_cumulative_incidence_from_df(frame, "t", "cause", "arm", "site", 0.5, &cf, &lb), "cumulative incidence")
			wc4, wclab, cok := st.cumulative_incidence_from_df(&frame.df, "t", "cause", "arm", "site", 0.5, ta)
			step(&ok, cok && labels_are(&lb, wclab) && c.wotan_stats_cif_result_count_tests(cf) == 2, "cumulative incidence")
			for t, i in wc4.tests {
				k: i64
				check(&ok, c.wotan_stats_cif_result_get_tests(cf, i64(i), &k, &tr), "Gray's test")
				step(&ok, int(k) == t.cause && test_is(tr, t.test), "Gray's test")
			}
			for &cv, i in wc4.curves {
				for at in ([]f64{0.5, 4, 7.3, 100}) {
					e, v: f64
					check(&ok, c.wotan_stats_cif_at(cf, i64(i), at, &e, &v), "cif at")
					we, wv := st.cif_at(&cv, at)
					step(&ok, _bits_equal({e, v}, {we, wv}), "cif at")
				}
			}
			e: f64
			step(&ok, c.wotan_stats_cif_at(cf, 6, 1, &e, nil) == .Invalid_Argument && c.wotan_stats_cif_result_get_tests(cf, 2, nil, &tr) == .Invalid_Argument, "indices out of range")
			c.wotan_stats_cif_result_free(cf)
			check(&ok, c.wotan_stats_cumulative_incidence_from_df(frame, "t", "cause", nil, nil, 0, &cf, &lb), "one group")
			step(&ok, labels_are(&lb, {}) && c.wotan_stats_cif_result_count_tests(cf) == 0, "one group")
			c.wotan_stats_cif_result_free(cf)

			codes: ^c.Array_I64
			check(&ok, c.wotan_stats_factor_codes(frame, "arm", &codes, &lb), "codes")
			step(&ok, codes.data[0] == 1 && codes.data[1] == 2 && codes.data[2] == 0 && len(codes.data) == N && labels_are(&lb, {"high", "low", "mid"}), "codes")
			c.wotan_array_i64_free(codes)
			step(&ok, c.wotan_stats_factor_codes(frame, "x", &codes, nil) == .Failed && codes == nil, "codes of numbers")

			mt := [2]cstring{"x", "arm"}
			mm: ^c.Stats_Model_Matrix_Result
			check(&ok, c.wotan_stats_model_matrix(frame, &mt[0], 2, nil, &mm), "design")
			cols: ^c.Array_Array_F64
			check(&ok, c.wotan_stats_model_matrix_columns(mm, &cols), "columns")
			step(&ok, rows_are(&cols, st.model_matrix_columns(&mm.value, ta)), "columns")
			buf: [32]u8
			step(&ok, c.wotan_stats_model_matrix_result_count_factors_levels(mm, 0) == 3 && c.wotan_stats_model_matrix_result_get_factors_levels(mm, 0, 1, &buf[0], 32) == 3 && string(cstring(&buf[0])) == "low", "levels")
			step(&ok, c.wotan_stats_model_matrix_result_get_factors_levels(mm, 0, 3, &buf[0], 32) == -1 && c.wotan_stats_model_matrix_result_count_factors_levels(mm, 1) == 0, "levels out of range")
			c.wotan_stats_model_matrix_result_free(mm)

			// models whose summaries and nested fields are read
			text_is :: proc(ok: ^bool, f: proc "c" (r: ^$T, buf: [^]u8, n: i64) -> i64, h: ^T, want: string) {
				b := make([]u8, len(want) + 1, context.temp_allocator)
				n := f(h, raw_data(b), i64(len(b)))
				step(ok, int(n) == len(want) && string(b[:len(want)]) == want && len(want) > 40 && f(h, nil, 0) == n && f(nil, nil, 0) == -1, want)
				short: [5]u8
				step(ok, f(h, &short[0], 5) == n && string(short[:4]) == want[:4] && short[4] == 0, "a short buffer")
			}
			g: ^c.Stats_Glm_Result
			check(&ok, c.wotan_stats_glm_from_df(frame, "yo", &mt[0], 2, .Gaussian, nil, nil, nil, &g), "glm")
			text_is(&ok, c.wotan_stats_glm_summary, g, st.glm_summary(&g.value, ta))
			step(&ok, c.wotan_stats_glm_result_count_factors(g) == 1 && c.wotan_stats_glm_result_get_factors_name(g, 0, &buf[0], 32) == 3 && string(cstring(&buf[0])) == "arm", "factors of a glm")
			step(&ok, c.wotan_stats_glm_result_count_factors_levels(g, 0) == 3 && c.wotan_stats_glm_result_get_factors_levels(g, 0, 0, &buf[0], 32) == 4 && string(cstring(&buf[0])) == "high", "levels of a glm")
			inf: ^c.Stats_Glm_Influence_Result
			check(&ok, c.wotan_stats_glm_influence(g, &inf), "influence")
			flagged := 0
			for f, i in inf.value.flags {
				bits := c.wotan_stats_glm_influence_result_get_flags(inf, i64(i))
				for fl in st.Influence_Flag {step(&ok, (bits >> u32(fl)) & 1 == (1 if fl in f else 0), "flags")}
				if bits != 0 {flagged += 1}
			}
			step(&ok, flagged > 0 && c.wotan_stats_glm_influence_result_get_flags(inf, N) == 0, "some observation is flagged")
			c.wotan_stats_glm_influence_result_free(inf)
			c.wotan_stats_glm_result_free(g)
			cx: ^c.Stats_Cox_Result
			check(&ok, c.wotan_stats_cox_ph_from_df(frame, "t", "event", &mt[0], 1, nil, nil, nil, nil, nil, &cx), "cox")
			text_is(&ok, c.wotan_stats_cox_summary, cx, st.cox_summary(&cx.value, ta))
			cxn: i64
			cxx := c.wotan_stats_cox_result_get_x(cx, 0, &cxn)
			step(&ok, cxn == N && _bits_equal(cxx[:N], cx.value.data.x[0]) && c.wotan_stats_cox_result_get_x(cx, 1, &cxn) == nil && cxn == 0, "covariates of cox")
			c.wotan_stats_cox_result_free(cx)
		}
		// smooths
		{
			o: c.Stats_Spline_Options
			c.wotan_stats_spline_options_init(&o)
			kn := [2]f64{3, 6}
			bd := [2]f64{-1, 12}
			xn := []f64{-3, 0.5, 4, 9, 15, math.nan_f64()}
			for k in 0 ..< 4 {
				kind := c.Stats_Spline_Kind(k & 1)
				lo := st.Spline_Options{df = 6}
				o.df = 6
				if k >= 2 {
					o.df, o.degree, o.intercept = 0, 2, 1
					o.knots, o.knots_len, o.boundary, o.boundary_len = &kn[0], 2, &bd[0], 2
					lo = {0, kn[:], 2, true, bd[:]}
				}
				h: ^c.Stats_Spline_Basis
				dz: ^c.Array_Array_F64
				check(&ok, c.wotan_stats_spline_basis_new(kind, xp, N, &o, &h, &dz), "spline basis")
				lb2: st.Spline_Basis
				ld: [][]f64
				lok: bool
				if kind == .B_Spline {lb2, ld, lok = st.bs_basis(x[:], lo, ta)} else {lb2, ld, lok = st.ns_basis(x[:], lo, ta)}
				kl, bl: i64
				kp := c.wotan_stats_spline_basis_get_knots(h, &kl)
				bp := c.wotan_stats_spline_basis_get_boundary(h, &bl)
				step(&ok, lok && rows_are(&dz, ld) && c.wotan_stats_spline_basis_get_columns(h) == i64(lb2.columns) && c.wotan_stats_spline_basis_get_degree(h) == i64(lb2.degree) && _bits_equal(kp[:kl], lb2.knots) && bl == 2 && _bits_equal(bp[:2], lb2.boundary[:]), "spline basis")
				check(&ok, c.wotan_stats_spline_basis_predict(h, raw_data(xn), 6, &dz), "spline predict")
				pd, _ := st.spline_basis_predict(&lb2, xn, ta)
				step(&ok, rows_are(&dz, pd) && len(pd) > 3 && math.is_nan(pd[0][5]), "spline predict")
				l: ^c.String_List
				check(&ok, c.wotan_stats_spline_basis_names(h, "s", &l), "spline names")
				step(&ok, labels_are(&l, st.spline_basis_names(&lb2, "s", ta)), "spline names")
				c.wotan_stats_spline_basis_free(h)
			}
			o.degree = 32
			h: ^c.Stats_Spline_Basis
			step(&ok, c.wotan_stats_spline_basis_new(.B_Spline, xp, N, &o, &h, nil) == .Failed && h == nil, "a degree above 31")
			o.degree = 31
			check(&ok, c.wotan_stats_spline_basis_new(.B_Spline, xp, N, &o, &h, nil), "degree 31")
			c.wotan_stats_spline_basis_free(h)
			ks := []f64{0, 0, 0, 1, 2, 3, 5, 5, 5}
			dv := []i64{0, 1}
			xd := []f64{0.5, 2.5, 4.9}
			sd: ^c.Array_Array_F64
			check(&ok, c.wotan_stats_spline_design(raw_data(ks), 9, raw_data(xd), 3, 3, raw_data(dv), 2, 0, &sd), "spline design")
			wd, _ := st.spline_design(ks, xd, 3, {0, 1}, allocator = ta)
			step(&ok, rows_are(&sd, wd) && len(wd) == 6, "spline design")
			xd[0] = -1
			step(&ok, c.wotan_stats_spline_design(raw_data(ks), 9, raw_data(xd), 3, 3, nil, 0, 0, &sd) == .Failed, "x outside the knots")
			check(&ok, c.wotan_stats_spline_design(raw_data(ks), 9, raw_data(xd), 3, 3, nil, 0, 1, &sd), "x outside allowed")
			c.wotan_array_array_f64_free(sd)

			fv, xo: ^c.Array_F64
			ord: ^c.Array_I64
			check(&ok, c.wotan_stats_lowess(xp, N, yp, N, 0.5, 2, 0.1, &fv, &xo, &ord), "lowess")
			lw, _ := st.lowess(x[:], y[:], 0.5, 2, 0.1, ta)
			step(&ok, array_is(&fv, lw.fitted) && array_is(&xo, lw.x) && slice.equal(transmute([]int)ord.data, lw.order), "lowess")
			c.wotan_array_i64_free(ord)
			check(&ok, c.wotan_stats_lowess(xp, N, yp, N, 0.5, 2, 0.1, &fv, nil, nil), "lowess, fitted only")
			c.wotan_array_f64_free(fv)
			check(&ok, c.wotan_stats_loess_smooth(xp, N, yp, N, 0.7, .Quadratic, .Symmetric, 11, &fv, &xo), "loess smooth")
			sg, ss, _ := st.loess_smooth(x[:], y[:], 0.7, .Quadratic, .Symmetric, 11, ta)
			step(&ok, array_is(&fv, ss) && array_is(&xo, sg), "loess smooth")
			step(&ok, c.wotan_stats_loess_smooth(xp, N, yp, N, 0.7, .Quadratic, .Gaussian, 0, &fv, nil) == .Invalid_Argument, "no evaluation points")

			xc := [2][^]f64{xp, up}
			xl := [2]i64{N, N}
			nl := [2]cstring{"x", "u"}
			lf: ^c.Stats_Loess_Result
			check(&ok, c.wotan_stats_loess(yp, N, &xc[0], &xl[0], 1, &nl[0], 1, nil, &lf), "loess")
			b := make([]u8, 4000, ta)
			n := c.wotan_stats_loess_summary(lf, raw_data(b), 4000)
			step(&ok, string(b[:n]) == st.loess_summary(&lf.value, ta) && n > 40, "loess summary")
			c.wotan_stats_loess_result_free(lf)

			pt: c.Stats_Pot_Options
			c.wotan_stats_pot_options_init(&pt)
			po: ^c.Stats_Pot_Result
			ex: [N]f64
			for i in 0 ..< N {ex[(i * 7) % N] = -math.ln(1 - (f64(i) + 0.5) / N)}
			check(&ok, c.wotan_stats_pot_fit(&ex[0], N, 0.4, &pt, &po), "pot")
			pf: c.Stats_Distribution_Fit
			check(&ok, c.wotan_stats_pot_result_get_fit(po, &pf), "pot fit")
			wf := po.value.fit
			step(&ok, pf.params == [3]f64{wf.dist.shape, wf.dist.loc, wf.dist.scale} && pf.params[1] == 0.4 && !math.is_nan(pf.cov[2]) && pf.log_likelihood == wf.log_likelihood && pf.cov[2] == wf.cov[0][2], "pot fit")
			c.wotan_stats_pot_result_free(po)
		}
		// nonlinear least squares: the fit calls the model again after nls returned
		Grow :: struct {
			x:     []f64,
			calls: int,
		}
		model :: proc(b: []f64, f: []f64, data: rawptr) {
			for v, i in (^Grow)(data).x[:len(f)] {f[i] = b[0] * (1 - math.exp(-b[1] * v))}
		}
		jac :: proc(b: []f64, j: []f64, data: rawptr) {
			for v, i in (^Grow)(data).x[:len(j) / 2] {
				e := math.exp(-b[1] * v)
				j[2 * i], j[2 * i + 1] = 1 - e, b[0] * v * e
			}
		}
		cmodel :: proc "c" (b: [^]f64, bn: i64, f: [^]f64, fn: i64, data: rawptr) {
			context = runtime.default_context()
			(^Grow)(data).calls += 1
			model(b[:bn], f[:fn], data)
		}
		cjac :: proc "c" (b: [^]f64, bn: i64, f: [^]f64, fn: i64, data: rawptr) {
			context = runtime.default_context()
			jac(b[:bn], f[:fn], data)
		}
		fit_c :: proc(y: [^]f64, d: ^Grow, o: ^c.Stats_Nls_Options, out: ^^c.Stats_Nls_Result) -> c.Status {
			start := [2]f64{5, 0.4}
			nm := [2]cstring{"top", "rate"}
			return c.wotan_stats_nls(y, N, cmodel, &start[0], 2, &nm[0], 2, d, o, out)
		}
		overwrite_stack :: proc() -> int { // where a dangling context of the call would lie
			junk: [4096]int
			for &v in junk {intrinsics.volatile_store(&v, 0x5a5a)}
			return junk[17]
		}
		for with_jac in ([]bool{false, true}) {
			d := Grow{x = tm[:]}
			yn: [N]f64
			for i in 0 ..< N {yn[i] = 6 * (1 - math.exp(-0.35 * tm[i])) + 0.2 * math.sin(f64(i) * 1.3)}
			o: c.Stats_Nls_Options
			c.wotan_stats_nls_options_init(&o)
			lo: st.Nls_Options
			if with_jac {o.jacobian, lo.jacobian = cjac, jac}
			o.confidence, lo.confidence = 0.9, 0.9
			h: ^c.Stats_Nls_Result
			check(&ok, fit_c(&yn[0], &d, &o, &h), "nls")
			step(&ok, overwrite_stack() == 0x5a5a, "stack")
			w4, wok := st.nls(yn[:], model, {5, 0.4}, {"top", "rate"}, &d, lo, ta)
			step(&ok, wok && _bits_equal(h.value.params, w4.params) && _bits_equal(h.value.cov, w4.cov) && _bits_equal(h.value.ci_low, w4.ci_low), "nls")
			calls := d.calls
			lo_, hi_: ^c.Array_F64
			check(&ok, c.wotan_stats_nls_profile_intervals(h, 0.95, &lo_, &hi_), "profile intervals")
			wlo, whi, _ := st.nls_profile_intervals(&w4, 0.95, ta)
			step(&ok, array_is(&lo_, wlo) && array_is(&hi_, whi) && d.calls > calls && !math.is_nan(wlo[0]), "profile intervals")
			ro: c.Stats_Robust_Cov_Options
			c.wotan_stats_robust_cov_options_init(&ro)
			ro.type = .HC1
			cv: ^c.Array_F64
			check(&ok, c.wotan_stats_nls_robust_cov(h, &ro, &cv), "robust covariance")
			wcv, _ := st.nls_robust_cov(&w4, {type = .HC1}, ta)
			step(&ok, array_is(&cv, wcv), "robust covariance")
			po: c.Stats_Predict_Options
			c.wotan_stats_predict_options_init(&po)
			po.interval = .Prediction
			nd := Grow{x = {0.5, 3, 20}}
			pr4: ^c.Stats_Model_Prediction
			check(&ok, c.wotan_stats_nls_prediction(h, &nd, 3, &po, &pr4), "prediction")
			wp, _ := st.nls_prediction(&w4, &nd, 3, {interval = .Prediction}, ta)
			step(&ok, _bits_equal(pr4.value.fit, wp.fit) && _bits_equal(pr4.value.se_fit, wp.se_fit) && _bits_equal(pr4.value.high, wp.high) && len(wp.fit) == 3, "prediction")
			c.wotan_stats_model_prediction_free(pr4)
			step(&ok, c.wotan_stats_nls_prediction(h, &nd, 0, nil, &pr4) == .Invalid_Argument && pr4 == nil, "no new points")
			b := make([]u8, 4000, ta)
			n := c.wotan_stats_nls_summary(h, raw_data(b), 4000)
			step(&ok, string(b[:n]) == st.nls_summary(&w4, ta) && n > 40, "nls summary")
			c.wotan_stats_nls_result_free(h)
			bad := [2]f64{math.nan_f64(), 1}
			step(&ok, c.wotan_stats_nls(&yn[0], N, cmodel, &bad[0], 2, nil, 0, &d, nil, &h) == .Failed && h == nil, "a start that is not finite")
			step(&ok, c.wotan_stats_nls(&yn[0], N, nil, &bad[0], 2, nil, 0, &d, nil, &h) == .Invalid_Argument, "no model")
		}
		// the other summaries, from small fits
		{
			b := make([]u8, 8000, ta)
			sub, cond: [N]i64
			for i in 0 ..< N {sub[i], cond[i] = i64(i / 3), i64(i % 3)}
			wi := [1][^]i64{&cond[0]}
			wl := [1]i64{N}
			wn := [1]cstring{"dose"}
			ra: ^c.Stats_Rm_Anova_Result
			check(&ok, c.wotan_stats_anova_rm(yp, N, &sub[0], N, &wi[0], &wl[0], 1, &wn[0], 1, 0, &ra), "repeated measures")
			n := c.wotan_stats_anova_rm_summary(ra, raw_data(b), 8000)
			step(&ok, n > 40 && string(b[:n]) == st.anova_rm_summary(&ra.value, ta), "repeated measures")
			c.wotan_stats_rm_anova_result_free(ra)

			gd: ^c.Core_Dataframe
			check(&ok, c.wotan_core_dataframe_new(&gd), "frame")
			defer c.wotan_core_dataframe_free(gd)
			grp: [N]i64
			hit: [N]f64
			for i in 0 ..< N {grp[i], hit[i] = i64(i % 6), math.floor(2 + math.sin(f64(i)) + 0.2 * x[i])}
			check(&ok, c.wotan_core_dataframe_add_f64(gd, "x", xp, N), "x")
			check(&ok, c.wotan_core_dataframe_add_f64(gd, "y", yp, N), "y")
			check(&ok, c.wotan_core_dataframe_add_f64(gd, "k", &hit[0], N), "k")
			check(&ok, c.wotan_core_dataframe_add_i64(gd, "g", &grp[0], N), "g")
			px := [1]cstring{"x"}
			mx: ^c.Stats_Mixed_Result
			check(&ok, c.wotan_stats_mixed_from_df(gd, "y", &px[0], 1, "g", nil, 0, nil, &mx), "mixed model")
			n = c.wotan_stats_mixed_summary(mx, raw_data(b), 8000)
			step(&ok, n > 40 && string(b[:n]) == st.mixed_summary(&mx.value, ta), "mixed model")
			c.wotan_stats_mixed_result_free(mx)
			gx: ^c.Stats_Glmm_Result
			check(&ok, c.wotan_stats_glmm_from_df(gd, "k", &px[0], 1, "g", nil, 0, .Poisson, nil, nil, nil, &gx), "glmm")
			n = c.wotan_stats_glmm_summary(gx, raw_data(b), 8000)
			step(&ok, n > 40 && string(b[:n]) == st.glmm_summary(&gx.value, ta), "glmm")
			c.wotan_stats_glmm_result_free(gx)

			lx := [][]f64{x[:], u[:]}
			lgam, gok := st.gam(y[:], lx, {"x", "u"}, {4, 1}, .Gaussian)
			gh := new_clone(c.Stats_Gam_Result{lgam})
			n = c.wotan_stats_gam_summary(gh, raw_data(b), 8000)
			step(&ok, gok && n > 40 && string(b[:n]) == st.gam_summary(&gh.value, ta), "gam")
			xc := [2][^]f64{xp, up}
			xl := [2]i64{N, N}
			terms: ^c.Array_Array_F64
			check(&ok, c.wotan_stats_gam_predict_terms(gh, &xc[0], &xl[0], 2, &terms), "gam terms")
			wt2, _ := st.gam_predict_terms(&gh.value, lx, ta)
			step(&ok, rows_are(&terms, wt2) && len(wt2) == 2, "gam terms")
			step(&ok, c.wotan_stats_gam_predict_terms(gh, &xc[0], &xl[0], 1, &terms) == .Failed, "gam terms of one predictor")
			ga: ^c.Stats_Gam_Anova_Result
			check(&ok, c.wotan_stats_gam_anova(gh, &ga), "gam anova")
			for r, i in ga.value.parametric {
				m := c.wotan_stats_gam_anova_result_get_parametric_term(ga, i64(i), raw_data(b), 100)
				step(&ok, string(b[:max(m, 0)]) == r.term && m > 0, "terms")
			}
			for r, i in ga.value.nonparametric {
				m := c.wotan_stats_gam_anova_result_get_nonparametric_term(ga, i64(i), raw_data(b), 100)
				step(&ok, string(b[:max(m, 0)]) == r.term && m > 0, "terms")
			}
			step(&ok, len(ga.value.parametric) > 0 && len(ga.value.nonparametric) > 0 && c.wotan_stats_gam_anova_result_get_parametric_term(ga, 99, nil, 0) == -1, "terms")
			c.wotan_stats_gam_anova_result_free(ga)
			st.gam_destroy(&gh.value) // allocated here, not by the library's context
			free(gh)
		}
		expect(&passed, &total, ok, "models and smoothers of stats from C: nonlinear least squares with a C model and Jacobian, whose profile intervals, robust covariance and predictions call the model again after the fit returned; log-rank tests and cumulative incidence of DataFrame columns with group labels, Gray's tests, factor codes, designs as columns, spline bases (bs, ns, splineDesign), lowess, loess.smooth and GAM terms give the library's results bit for bit; summaries as text, influence flags, factor levels, covariates and the generalized Pareto fit are read; missing columns, indices out of range and a spline degree above 31 are refused")
	}

	// 41. the drawing layer of plot from C: images as pixels and PNG bytes,
	// axes, coverage buffers, legends, text, tick labels and the encoder's
	// parts, against the same calls in Odin
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		labels_are :: proc(l: ^^c.String_List, want: []string) -> bool { // and frees them
			defer {c.wotan_string_list_free(l^); l^ = nil}
			if l^ == nil || len(l^.items) != len(want) {return false}
			buf: [64]u8
			for s, i in want {
				n := c.wotan_string_list_get(l^, i64(i), &buf[0], 64)
				if n != i64(len(s)) || string(buf[:n]) != s {return false}
			}
			return true
		}
		pixels_are :: proc(im: ^c.Plot_Image, img: ^pl.Image) -> bool {
			n: i64
			p := c.wotan_plot_image_get_pixels(im, &n)
			return n == i64(len(img.pixels)) && slice.equal(p[:n], img.pixels)
		}

		// a chart of volume bars and a price line, step by step in both
		N :: 40
		xs, price, volume: [N]f64
		for i in 0 ..< N {
			xs[i] = f64(i)
			price[i] = 50 + 4 * math.sin(f64(i) / 5) + 0.1 * f64(i)
			volume[i] = 30 + f64(i * 7 % 20)
		}
		price[17] = math.nan_f64() // a gap in the line
		title := [?]u8{'P', 'r', 'i', 'c', 'e', 0}
		cfg: c.Plot_PlotConfig
		c.wotan_plot_plotconfig_init(&cfg)
		cfg.width, cfg.title, cfg.x_label, cfg.show_grid = 500, cstring(&title[0]), "day", 1
		full: c.Plot_PlotConfig
		check(&ok, c.wotan_plot_config_resolve(&cfg, &full), "config_resolve")
		wfull := pl.config_resolve({width = 500, title = "Price", x_label = "day", show_grid = true})
		step(&ok, full.width == 500 && full.height == i64(wfull.height) && full.margin_left == i64(wfull.margin_left) && full.margin_right == i64(wfull.margin_right) && full.margin_top == i64(wfull.margin_top) && full.margin_bottom == i64(wfull.margin_bottom) && full.font_scale == i64(wfull.font_scale) && full.line_width == wfull.line_width && transmute(pl.Color)full.point_color == wfull.point_color && transmute(pl.Color)full.bar_color == wfull.bar_color && transmute(pl.Color)full.axis_color == wfull.axis_color && transmute(pl.Color)full.bg_color == wfull.bg_color && full.show_grid == 1 && full.title == cfg.title && full.x_label == cfg.x_label && full.y_label == nil && full.struct_size == size_of(full), "the resolved config")

		im: ^c.Plot_Image
		check(&ok, c.wotan_plot_image_new(full.width, full.height, &im), "image")
		check(&ok, c.wotan_plot_image_clear(im, 250, 251, 252, 255), "clear")
		opts: c.Plot_Axes_Options
		c.wotan_plot_axes_options_init(&opts)
		opts.y_from_zero = 1
		ax: ^c.Plot_Axes
		check(&ok, c.wotan_plot_axes_setup(im, &cfg, 0, N - 1, 0, 60, &opts, &ax), "axes")
		title = '#' // the axes keep their own texts
		check(&ok, c.wotan_plot_axes_draw_grid(ax, im), "grid")
		for v, i in volume {
			x := c.wotan_plot_axes_px(ax, f64(i))
			check(&ok, c.wotan_plot_fill_rect_clipped(ax, im, x - 3, c.wotan_plot_axes_py(ax, v / 4), x + 3, c.wotan_plot_axes_py(ax, 0), 31, 119, 180, 90), "bar")
		}
		cv: ^c.Plot_Coverage
		check(&ok, c.wotan_plot_coverage_new(ax, 0, 0, &cv), "coverage")
		px, py := xs, price
		check(&ok, c.wotan_plot_axes_to_pixels(ax, &px[0], &py[0], N, &px[0], &py[0]), "to_pixels in place")
		check(&ok, c.wotan_plot_cov_polyline(cv, &px[0], &py[0], N, 1, .Dashed), "polyline")
		check(&ok, c.wotan_plot_cov_disc(cv, px[3], py[3], 5), "disc")
		check(&ok, c.wotan_plot_cov_segment(cv, 100, 90, 160, 130, 2.5), "segment")

		img := pl.image_new(wfull.width, wfull.height)
		defer pl.image_free(&img)
		pl.image_clear(&img, 250, 251, 252, 255)
		wax := pl.axes_setup(&img, wfull, 0, N - 1, 0, 60, {y_from_zero = true})
		pl.axes_draw_grid(&wax)
		for v, i in volume {
			x := pl.axes_px(&wax, f64(i))
			pl.fill_rect_clipped(&wax, x - 3, pl.axes_py(&wax, v / 4), x + 3, pl.axes_py(&wax, 0), {31, 119, 180, 90})
		}
		wcv := pl.coverage_new(&wax, context.temp_allocator)
		wx, wy: [N]f64
		for i in 0 ..< N {wx[i], wy[i] = pl.axes_px(&wax, xs[i]), pl.axes_py(&wax, price[i])}
		step(&ok, _bits_equal(px[:], wx[:]) && _bits_equal(py[:], wy[:]), "the points in pixels")
		pl.cov_polyline(&wcv, wx[:], wy[:], 1, .Dashed)
		pl.cov_disc(&wcv, wx[3], wy[3], 5)
		pl.cov_segment(&wcv, 100, 90, 160, 130, 2.5)
		x0, y0, cw, ch: i64
		cov := c.wotan_plot_coverage_get_values(cv, &x0, &y0, &cw, &ch)
		step(&ok, int(x0) == wcv.x0 && int(y0) == wcv.y0 && int(cw) == wcv.w && int(ch) == wcv.h && slice.equal(cov[:cw * ch], wcv.a), "the coverage")

		check(&ok, c.wotan_plot_cov_flush(im, cv, 214, 39, 40, 255), "flush")
		pl.cov_flush(&img, &wcv, pl.RED)
		step(&ok, slice.all_of(cov[:cw * ch], 0), "an empty buffer after the flush")
		check(&ok, c.wotan_plot_axes_draw_frame(ax, im), "frame")
		pl.axes_draw_frame(&wax)
		entries := [2]c.Plot_Legend_Entry{{"price", {214, 39, 40, 255}, .Dashed, 0}, {"volume", {31, 119, 180, 255}, .Solid, 1}}
		sx, sy, sl := [1][^]f64{&xs[0]}, [1][^]f64{&price[0]}, [1]i64{N}
		check(&ok, c.wotan_plot_axes_draw_legend(ax, im, &entries[0], 2, &sx[0], &sy[0], &sl[0], 1), "legend")
		pl.axes_draw_legend(&wax, {{"price", pl.RED, .Dashed, false}, {"volume", pl.BLUE, .Solid, true}}, {xs[:]}, {price[:]}, context.temp_allocator)
		step(&ok, pixels_are(im, &img), "the chart")

		// its layout, ticks and labels
		lay: c.Plot_Axes_Layout
		c.wotan_plot_axes_get_layout(ax, &lay)
		step(&ok, lay == {i64(img.width), i64(img.height), i64(wax.left), i64(wax.top), i64(wax.right), i64(wax.bottom), wax.xmin, wax.xmax, wax.ymin, wax.ymax, i64(wax.font.size), i64(wax.pad), i64(wax.tick_len), 0}, "the layout")
		n: i64
		t := c.wotan_plot_axes_get_xticks(ax, &n)
		step(&ok, n > 2 && slice.equal(t[:n], wax.xticks), "the x ticks")
		t = c.wotan_plot_axes_get_yticks(ax, &n)
		step(&ok, n > 2 && slice.equal(t[:n], wax.yticks), "the y ticks")
		buf: [64]u8
		for s, i in wax.xlabels {k := c.wotan_plot_axes_get_xlabels(ax, i64(i), &buf[0], 64); step(&ok, string(buf[:max(k, 0)]) == s, "an x label")}
		for s, i in wax.ylabels {k := c.wotan_plot_axes_get_ylabels(ax, i64(i), &buf[0], 64); step(&ok, string(buf[:max(k, 0)]) == s, "a y label")}
		step(&ok, c.wotan_plot_axes_get_xlabels(ax, i64(len(wax.xlabels)), &buf[0], 64) == -1 && c.wotan_plot_axes_get_xoffset(ax, &buf[0], 64) == 0, "no more labels, no offset")

		// PNG bytes: the direct call's; core:compress reads the pixels back
		png: ^c.Array_U8
		check(&ok, c.wotan_plot_image_encode_png(im, &png), "PNG")
		nb: i64
		pb := c.wotan_array_u8_data(png, &nb)
		want := pl.image_encode_png(&img, context.temp_allocator)
		step(&ok, slice.equal(pb[:nb], want), "the PNG bytes")
		c.wotan_array_u8_free(png)
		filt, z: ^c.Array_U8
		nf, nz: i64
		check(&ok, c.wotan_plot_png_filter_rows(raw_data(img.pixels), i64(len(img.pixels)), lay.width, lay.height, 4, &filt), "filter")
		fb := c.wotan_array_u8_data(filt, &nf)
		step(&ok, slice.equal(fb[:nf], pl.png_filter_rows(img.pixels, img.width, img.height, 4, context.temp_allocator)), "the filtered rows")
		check(&ok, c.wotan_plot_zlib_compress(fb, nf, &z), "compress")
		zb := c.wotan_array_u8_data(z, &nz)
		raw := make([dynamic]u8, context.temp_allocator)
		zerr := deflate.decompress_zlib_from_bytes(&raw, zb[:nz])
		step(&ok, zerr == nil && nz < nf && slice.equal(raw[:], fb[:nf]), "inflated")
		c.wotan_array_u8_free(filt)
		c.wotan_array_u8_free(z)
		// the check value of CRC-32, whole and in two parts
		digits := [9]u8{'1', '2', '3', '4', '5', '6', '7', '8', '9'}
		crc, part: u32
		check(&ok, c.wotan_plot_crc32_checksum(&digits[0], 9, &crc), "crc")
		check(&ok, c.wotan_plot_crc32_update(0, &digits[0], 4, &part), "crc part")
		check(&ok, c.wotan_plot_crc32_update(part, &digits[4], 5, &part), "crc part")
		step(&ok, crc == 0xCBF43926 && part == crc, "the CRC")
		// pixels copied into a second image
		im2: ^c.Plot_Image
		check(&ok, c.wotan_plot_image_new(full.width, full.height, &im2), "image")
		check(&ok, c.wotan_plot_image_set_pixels(im2, raw_data(img.pixels), i64(len(img.pixels))), "set_pixels")
		step(&ok, pixels_are(im2, &img) && c.wotan_plot_image_set_pixels(im2, raw_data(img.pixels), i64(len(img.pixels)) - 4) == .Invalid_Argument, "the copied pixels")
		// the axes draw on it too: they do not need the first image
		c.wotan_plot_image_free(im)
		check(&ok, c.wotan_plot_axes_draw_frame(ax, im2), "frame on another image")
		pl.axes_draw_frame(&wax)
		step(&ok, pixels_are(im2, &img), "the frame on another image")

		// refused: another size, options, enums, series, NULL
		small: ^c.Plot_Image
		check(&ok, c.wotan_plot_image_new(80, 60, &small), "image")
		bad_ax := ax
		nopts := opts
		nopts.x_categories_len = 3
		step(&ok, c.wotan_plot_axes_draw_frame(ax, small) == .Invalid_Argument && c.wotan_plot_axes_setup(small, nil, 0, 1, 0, 1, &nopts, &bad_ax) == .Invalid_Argument && bad_ax == nil, "another image size, categories without names")
		nopts = opts
		nopts.pad_frac = -1
		step(&ok, c.wotan_plot_axes_setup(small, nil, 0, 1, 0, 1, &nopts, &bad_ax) == .Invalid_Argument, "a negative padding")
		entries[1].style = c.Plot_LineStyle(7)
		step(&ok, c.wotan_plot_axes_draw_legend(ax, im2, &entries[0], 2, &sx[0], &sy[0], &sl[0], 1) == .Invalid_Argument && c.wotan_plot_axes_draw_legend(ax, im2, &entries[0], 1, &sx[0], nil, &sl[0], 1) == .Invalid_Argument, "a style out of range, a series without y")
		step(&ok, c.wotan_plot_cov_polyline(cv, &px[0], &py[0], N, 1, c.Plot_LineStyle(-1)) == .Invalid_Argument && math.is_nan(c.wotan_plot_axes_px(nil, 1)) && c.wotan_plot_axes_get_xoffset(nil, nil, 0) == -1, "a style and NULL axes")
		c.wotan_plot_coverage_free(cv)
		c.wotan_plot_axes_free(ax)
		c.wotan_plot_image_free(im2)

		// a buffer over a whole image, and text in both directions
		check(&ok, c.wotan_plot_coverage_new(nil, 80, 60, &cv), "coverage of an image")
		check(&ok, c.wotan_plot_cov_segment(cv, -10, -10, 90, 70, 1), "segment")
		check(&ok, c.wotan_plot_cov_flush(small, cv, 0, 90, 0, 200), "flush")
		wide: f64
		check(&ok, c.wotan_plot_draw_string(small, 14, 1, 40.3, 20.7, "Äg−?€", 9, 9, 90, 255, .Center, .Middle, &wide), "draw_string")
		check(&ok, c.wotan_plot_draw_string_vertical(small, 11, 0, 9.5, 30, "up 1", 200, 9, 9, 255), "vertical")
		check(&ok, c.wotan_plot_draw_char(small, 60, 40, 'k', 3, 1, 2, 3, 255), "char")
		check(&ok, c.wotan_plot_blend_pixel(small, 70, 5, 200, 100, 50, 255, 0.4), "blend")
		check(&ok, c.wotan_plot_blend_pixel(small, 80, 5, 200, 100, 50, 255, 1), "blend outside")
		si := pl.image_new(80, 60)
		defer pl.image_free(&si)
		whole := pl.Axes{left = -1, top = -1, right = 80, bottom = 60}
		scv := pl.coverage_new(&whole, context.temp_allocator)
		pl.cov_segment(&scv, -10, -10, 90, 70, 1)
		pl.cov_flush(&si, &scv, {0, 90, 0, 200})
		f := pl.font_get(14, true)
		wwide := pl.draw_string(&si, f, 40.3, 20.7, "Äg−?€", {9, 9, 90, 255}, .Center, .Middle)
		pl.draw_string_vertical(&si, pl.font_get(11), 9.5, 30, "up 1", {200, 9, 9, 255})
		pl.draw_char(&si, 60, 40, 'k', 3, {1, 2, 3, 255})
		pl.blend_pixel(&si, 70, 5, {200, 100, 50, 255}, 0.4)
		step(&ok, pixels_are(small, &si) && wide == wwide && wide > 20, "shapes and text on an image")
		tw: f64
		check(&ok, c.wotan_plot_text_width(14, 1, "Äg−?€", &tw), "text_width")
		fm: c.Plot_Font_Metrics
		check(&ok, c.wotan_plot_font_get(14, 1, &fm), "font_get")
		step(&ok, tw == wide && fm == {i64(f.size), 1, i64(f.ascent), i64(f.descent), i64(f.cap_top), i64(f.cap_bot), i64(f.ascent + f.descent), i64(f.n)}, "the font")
		gl: c.Plot_Glyph
		gp: [^]u8
		check(&ok, c.wotan_plot_font_glyph(14, 1, 'g', &gl, &gp), "glyph")
		wg, _ := pl.font_glyph(f, 'g')
		step(&ok, gl == {wg.advance, i64(wg.x_off), i64(wg.y_off), i64(wg.w), i64(wg.h)} && len(wg.pixels) > 0 && slice.equal(gp[:gl.w * gl.h], wg.pixels), "the glyph")
		step(&ok, c.wotan_plot_font_glyph(14, 1, 0x4E2D, &gl, &gp) == .Failed && gp == nil && c.wotan_plot_font_glyph(14, 1, -5, &gl, nil) == .Failed, "a character the font lacks")
		step(&ok, c.wotan_plot_draw_string(small, 14, 0, math.nan_f64(), 0, "x", 0, 0, 0, 255, .Left, .Top, nil) == .Invalid_Argument && c.wotan_plot_draw_string(small, 14, 0, 0, 0, "x", 0, 0, 0, 255, c.Plot_H_Align(3), .Top, nil) == .Invalid_Argument && c.wotan_plot_draw_string(small, 14, 0, 0, 0, "x", 0, 0, 0, 255, .Left, c.Plot_V_Align(3), nil) == .Invalid_Argument, "a NaN position and alignments out of range")
		c.wotan_plot_coverage_free(cv)

		// far coordinates and huge sizes return at once: lines and rectangles
		// that cross the image are drawn
		far :: 1 << 62
		check(&ok, c.wotan_plot_image_clear(small, 0, 0, 0, 0), "clear")
		check(&ok, c.wotan_plot_draw_line(small, -far, -far, far, far, 5, 5, 5, 255), "a far line")
		check(&ok, c.wotan_plot_draw_rect(small, 70, -far, max(i64), max(i64), 7, 7, 7, 255), "a huge rectangle")
		pn: i64
		pix := c.wotan_plot_image_get_pixels(small, &pn)
		same := true
		for y in 0 ..< 60 {for x in 0 ..< 80 {
			v: u8 = 7 if x >= 70 else (5 if x == y else 0)
			same &&= pix[(y * 80 + x) * 4] == v
		}}
		step(&ok, same, "the pixels of a far line and a huge rectangle")
		check(&ok, c.wotan_plot_draw_line_segment(small, -far, 30, far, 31, 9, 9, 9, 255, .Dashed), "a far dashed line")
		cfg.title, cfg.font_size, cfg.margin_left, cfg.margin_right = nil, max(i64), max(i64), max(i64)
		check(&ok, c.wotan_plot_axes_setup(small, &cfg, -1e308, 1e308, 0, 1, nil, &ax), "a huge font and margins")
		check(&ok, c.wotan_plot_axes_draw_frame(ax, small), "their frame")
		c.wotan_plot_axes_get_layout(ax, &lay)
		step(&ok, lay.pad == 500 && lay.right < lay.left, "a capped font size and no plot box")
		c.wotan_plot_axes_free(ax)

		// categories, and ticks with an offset
		names := [3]cstring{"alpha", "beta", "gamma"}
		opts = {struct_size = size_of(opts), x_categories = &names[0], x_categories_len = 3}
		check(&ok, c.wotan_plot_axes_setup(small, nil, 0, 1, 1000000.1, 1000000.4, &opts, &ax), "categories")
		wax = pl.axes_setup(&si, {}, 0, 1, 1000000.1, 1000000.4, {x_categories = {"alpha", "beta", "gamma"}})
		k := c.wotan_plot_axes_get_yoffset(ax, &buf[0], 64)
		c.wotan_plot_axes_get_layout(ax, &lay)
		step(&ok, wax.yoffset != "" && string(buf[:k]) == wax.yoffset && lay.vertical_cat == i32(wax.vertical_cat) && lay.left == i64(wax.left), "an offset and names")
		check(&ok, c.wotan_plot_image_clear(small, 255, 255, 255, 255), "clear")
		pl.image_clear(&si, 255, 255, 255, 255)
		check(&ok, c.wotan_plot_axes_draw_frame(ax, small), "frame")
		pl.axes_draw_frame(&wax)
		step(&ok, pixels_are(small, &si), "the frame with names")
		c.wotan_plot_axes_free(ax)
		c.wotan_plot_image_free(small)

		// ticks and labels; the arrays stay valid through later calls
		ticks, dd: ^c.Array_F64
		tstep: f64
		check(&ok, c.wotan_plot_nice_ticks(1000.012, 1000.034, 6, &ticks, &tstep), "nice_ticks")
		rets := [4]f64{0.1, -0.2, 0.05, -0.1}
		check(&ok, c.wotan_finance_drawdown_series(&rets[0], 4, &dd), "drawdown_series")
		wt_, wstep := pl.nice_ticks(1000.012, 1000.034, 6)
		wdd := fin.drawdown_series(rets[:])
		list: ^c.String_List
		check(&ok, c.wotan_plot_format_ticks(raw_data(wt_), i64(len(wt_)), wstep, &list), "format_ticks")
		step(&ok, labels_are(&list, pl.format_ticks(wt_, wstep)), "the tick labels")
		off: f64
		check(&ok, c.wotan_plot_format_ticks_offset(raw_data(wt_), i64(len(wt_)), wstep, &list, &off, &buf[0], 64), "format_ticks_offset")
		wl, woff, wtext := pl.format_ticks_offset(wt_, wstep)
		step(&ok, labels_are(&list, wl) && off == woff && off == 1000 && string(cstring(&buf[0])) == wtext, "the labels with an offset")
		step(&ok, slice.equal(ticks.data, wt_) && tstep == wstep && slice.equal(dd.data, wdd), "ticks and drawdowns after later calls")
		c.wotan_array_f64_free(ticks)
		c.wotan_array_f64_free(dd)
		step(&ok, c.wotan_plot_nice_ticks(0, 1, 1 << 40, &ticks, &tstep) == .Invalid_Argument && c.wotan_plot_format_ticks(raw_data(wt_), 2, 0, &list) == .Invalid_Argument && c.wotan_plot_zlib_compress(nil, -1, &z) == .Invalid_Argument && c.wotan_plot_png_filter_rows(&digits[0], 9, 3, 2, 1, &filt) == .Invalid_Argument, "too many ticks, a step of 0, a negative length, a size that does not fit")
		expect(&passed, &total, ok, "the drawing layer from C: a chart of bars, a dashed line with a gap, a disc and a legend built step by step gives the pixels, layout, ticks, labels and PNG bytes of the same calls in Odin; text, glyphs, categories, offsets, coverage and CRC-32's check value agree; PNG rows inflate back; axes outlive their image and keep their texts; tick arrays stay valid; far coordinates and huge sizes return at once; wrong sizes, styles and NULL are refused")
	}

	// 42. the rest of finance from C: calibrated stochastic discount factors
	// and their charts, prices from callbacks, differentiable prices, portfolio
	// summaries, factor models, seasoned swaps, a CDS index, convertible bonds
	// and the fits of a rolling GARCH model, against the same calls in Odin
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		refused :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Invalid_Argument {
				fmt.println("  accepted:", what)
				ok^ = false
			}
		}
		arr :: proc(p: [^]f64, n: i64) -> []f64 {return p[:n]}
		rows_are :: proc(h: ^c.Array_Array_F64, want: [][]f64) -> bool {
			if h == nil || len(h.rows) != len(want) {return false}
			for r, i in want {if !slice.equal(h.rows[i], r) {return false}}
			return true
		}
		ptrs :: proc(rows: [][]f64) -> ([dynamic][^]f64, [dynamic]i64) {
			p := make([dynamic][^]f64, context.temp_allocator)
			n := make([dynamic]i64, context.temp_allocator)
			for r in rows {append(&p, raw_data(r)); append(&n, i64(len(r)))}
			return p, n
		}

		// option prices under a known two-factor discount factor
		N :: 150
		rets, vol, mom, mac: [N]f64
		for i in 0 ..< N {
			z := math.sin(f64(i) * 1.7) * 1.3
			rets[i] = 0.01 + 0.05 * z
			vol[i] = z * z - 0.8
			mom[i] = 0.3 * math.cos(f64(i) * 0.9)
			mac[i] = 0.2 * math.sin(f64(i) * 0.31)
		}
		M :: 6
		strikes, expiries, ivs, prices: [M]f64
		types: [M]c.Finance_OptionType
		for k in 0 ..< M {
			strikes[k] = 94 + 3 * f64(k)
			expiries[k] = 0.5 if k < 3 else 1
			ivs[k] = 0.2
			types[k] = .Call if k % 2 == 0 else .Put
			for i in 0 ..< N {
				ST := 100 * (1 + rets[i])
				prices[k] += 0.97 * math.exp(0.8 * rets[i] - 0.1 * vol[i]) * max(ST - strikes[k] if k % 2 == 0 else strikes[k] - ST, 0) / N
			}
		}
		prices[5] += 0.4 // an option no model fits
		chain: ^c.Finance_OptionChain
		check(&ok, c.wotan_finance_optionchain_new(&strikes[0], &expiries[0], &ivs[0], &prices[0], &types[0], M, &chain), "chain")
		names := [M]string{"call", "put", "call", "put", "call", "put"}
		own := fin.OptionChain{strikes[:], expiries[:], ivs[:], prices[:], names[:], M}
		step(&ok, slice.equal(chain.value.strikes, strikes[:]) && slice.equal(chain.value.expiries, expiries[:]) && slice.equal(chain.value.implied_vols, ivs[:]) && slice.equal(chain.value.market_prices, prices[:]) && slice.equal(chain.value.option_types, names[:]), "the chain")
		same_fit :: proc(h: ^^c.Finance_StochasticDiscountFactor, got: c.Finance_Sdf_Calibration, want: fin.CalibrationResult) -> bool { // and frees both
			want := want
			defer {
				c.wotan_finance_stochasticdiscountfactor_free(h^)
				h^ = nil
				fin.free_stochastic_discount_factor(&want.sdf)
			}
			if h^ == nil {return false}
			a, b := h^.value, want.sdf
			return slice.equal(a.values, b.values) && slice.equal(a.parameters, b.parameters) && a.model_type == b.model_type && a.risk_aversion == b.risk_aversion && a.discount_factor == b.discount_factor && a.mean == b.mean && a.variance == b.variance && got == {want.rmse, want.max_error, i64(want.n_iterations), 1 if want.converged else 0} && got.rmse > 0 && got.max_error >= got.rmse && got.max_error <= got.rmse * math.sqrt(f64(M)) * (1 + 1e-12)
		}
		sdf: ^c.Finance_StochasticDiscountFactor
		cal: c.Finance_Sdf_Calibration
		R := &rets[0]
		for period in ([]f64{0, 1.0 / 12}) {
			rf := 0.03
			check(&ok, c.wotan_finance_calibrate_sdf_linear(R, N, rf, chain, 100, 1e-6, period, &sdf, &cal), "linear")
			step(&ok, same_fit(&sdf, cal, fin.calibrate_sdf_linear(rets[:], rf, &own, 100, returns_period = period, verbose = false)), "linear")
			check(&ok, c.wotan_finance_calibrate_sdf_power_utility(R, N, rf, chain, 100, period, &sdf, &cal), "power utility")
			step(&ok, same_fit(&sdf, cal, fin.calibrate_sdf_power_utility(rets[:], rf, &own, 100, returns_period = period, verbose = false)), "power utility")
			check(&ok, c.wotan_finance_calibrate_sdf_quadratic(R, N, rf, chain, 100, period, &sdf, &cal), "quadratic")
			step(&ok, same_fit(&sdf, cal, fin.calibrate_sdf_quadratic(rets[:], rf, &own, 100, returns_period = period, verbose = false)), "quadratic")
			check(&ok, c.wotan_finance_calibrate_sdf_exponential(R, N, rf, chain, 100, period, &sdf, &cal), "exponential")
			step(&ok, same_fit(&sdf, cal, fin.calibrate_sdf_exponential(rets[:], rf, &own, 100, returns_period = period, verbose = false)), "exponential")
			check(&ok, c.wotan_finance_calibrate_sdf_multifactor_2d(R, &vol[0], N, rf, chain, 100, period, &sdf, &cal), "two factors")
			step(&ok, same_fit(&sdf, cal, fin.calibrate_sdf_multifactor_2d(rets[:], vol[:], rf, &own, 100, returns_period = period, verbose = false)), "two factors")
		}
		check(&ok, c.wotan_finance_calibrate_sdf_linear(R, N, 0.03, chain, 100, 1e9, 0, &sdf, &cal), "tolerance")
		step(&ok, cal.converged == 1, "the tolerance")
		c.wotan_finance_stochasticdiscountfactor_free(sdf)
		// four factors on few states: 20000 grid points
		check(&ok, c.wotan_finance_calibrate_sdf_multifactor_4d(R, &vol[0], &mom[0], &mac[0], 30, 0.03, chain, 100, 0, &sdf, &cal), "four factors")
		step(&ok, same_fit(&sdf, cal, fin.calibrate_sdf_multifactor_4d(rets[:30], vol[:30], mom[:30], mac[:30], 0.03, &own, 100, verbose = false)), "four factors")
		// refusals
		refused(&ok, c.wotan_finance_calibrate_sdf_linear(R, 1, 0.03, chain, 100, 1e-6, 0, &sdf, &cal), "one return")
		refused(&ok, c.wotan_finance_calibrate_sdf_exponential(R, N, 0.03, nil, 100, 0, &sdf, &cal), "no chain")
		refused(&ok, c.wotan_finance_calibrate_sdf_exponential(R, N, 0.03, chain, 0, 0, &sdf, &cal), "no spot")
		rets[3], rets[4] = -1, rets[3]
		refused(&ok, c.wotan_finance_calibrate_sdf_power_utility(R, N, 0.03, chain, 100, 0, &sdf, &cal), "a return of -1")
		rets[3] = rets[4]
		chain.value.option_types[1] = ""
		refused(&ok, c.wotan_finance_calibrate_sdf_quadratic(R, N, 0.03, chain, 100, 0, &sdf, &cal), "an option of no type")
		chain.value.option_types[1] = "put"
		step(&ok, sdf == nil, "a refusal leaves out_sdf NULL")
		// charts
		check(&ok, c.wotan_finance_calibrate_sdf_multifactor_2d(R, &vol[0], N, 0.03, chain, 100, 0, &sdf, &cal), "two factors")
		two := fin.CalibrationResult{sdf = sdf.value}
		same_file :: proc(a, b: string) -> bool {
			x, e1 := os.read_entire_file(a, context.temp_allocator)
			y, e2 := os.read_entire_file(b, context.temp_allocator)
			return e1 == nil && e2 == nil && len(x) > 1000 && slice.equal(x, y)
		}
		check(&ok, c.wotan_finance_plot_sdf_surface_2d(sdf, R, &vol[0], N, "demo_files/capi_sdf.png"), "surface chart")
		step(&ok, fin.plot_sdf_surface_2d(&two, rets[:], vol[:], "demo_files/capi_sdf_odin.png", verbose = false) && same_file("demo_files/capi_sdf.png", "demo_files/capi_sdf_odin.png"), "surface chart")
		check(&ok, c.wotan_finance_plot_sdf_vs_returns(sdf, R, &vol[0], N, "demo_files/capi_sdf.png"), "chart against the returns")
		step(&ok, fin.plot_sdf_vs_returns(&two, rets[:], vol[:], "demo_files/capi_sdf_odin.png", verbose = false) && same_file("demo_files/capi_sdf.png", "demo_files/capi_sdf_odin.png"), "chart against the returns")
		step(&ok, c.wotan_finance_plot_sdf_vs_returns(sdf, R, &vol[0], N, "demo_files/no/such/dir.png") == .Failed, "an unwritable file")
		c.wotan_finance_stochasticdiscountfactor_free(sdf)
		check(&ok, c.wotan_finance_sdf_power_utility(R, N, 2, 0.99, &sdf), "another sdf")
		refused(&ok, c.wotan_finance_plot_sdf_surface_2d(sdf, R, &vol[0], N, "demo_files/capi_sdf.png"), "a chart of another model")
		c.wotan_finance_optionchain_free(chain)

		// callbacks
		gross: [N]f64
		for r, i in rets {gross[i] = 1 + r}
		c.wotan_finance_stochasticdiscountfactor_free(sdf)
		check(&ok, c.wotan_finance_sdf_power_utility(&gross[0], N, 2, 0.99, &sdf), "sdf")
		spd: ^c.Finance_StatePriceDensity
		check(&ok, c.wotan_finance_estimate_state_price_density(sdf, R, N, 0.01, 60, &spd), "state prices")
		pd: ^c.Finance_PDPMResult
		strike := 0.98
		check(&ok, c.wotan_finance_price_payoff_continuous(proc "c" (x: f64, user: rawptr) -> f64 {return max(1 + x - (^f64)(user)^, 0)}, &strike, spd, &pd), "payoff")
		wpd := fin.price_payoff_continuous(proc(x: f64) -> f64 {return max(1 + x - 0.98, 0)}, &spd.value)
		step(&ok, pd.value.price == wpd.price && pd.value.price > 0 && pd.value.expected_payoff == wpd.expected_payoff && pd.value.risk_premium == wpd.risk_premium && pd.value.certainty_equivalent == wpd.certainty_equivalent && slice.equal(pd.value.state_prices, wpd.state_prices), "payoff")
		fin.free_pdpm_result(&wpd)
		c.wotan_finance_pdpmresult_free(pd)
		c.wotan_finance_statepricedensity_free(spd)
		c.wotan_finance_stochasticdiscountfactor_free(sdf)
		dl, gm, vg: f64
		k3 := 3.0
		check(&ok, c.wotan_finance_mc_compute_crn_delta_gamma(50, proc "c" (x: f64, user: rawptr) -> f64 {return (^f64)(user)^ * x * x}, &k3, &dl, &gm), "crn")
		check(&ok, c.wotan_finance_mc_compute_crn_vega(50, 0.2, proc "c" (S, v: f64, user: rawptr) -> f64 {return (^f64)(user)^ * S * v}, &k3, &vg), "crn vega")
		step(&ok, abs(dl - 300) < 1e-9 && abs(gm - 6) < 1e-8 && abs(vg - 150) < 1e-9, "crn greeks of 3 S^2 and 3 S v")
		Heston_Cf :: struct {
			p: fin.Heston_Params,
			n: int, // calls
		}
		hp := Heston_Cf{p = {0.04, 1.5, 0.05, 0.5, -0.6}}
		ks := [3]f64{80, 100, 125}
		got, want: [3]f64
		cf :: proc "c" (u: c.Complex, user: rawptr, out: ^c.Complex) {
			context = runtime.default_context()
			h := (^Heston_Cf)(user)
			h.n += 1
			z := fin.heston_char_func(complex(u.re, u.im), 100, 0.02, 0.75, h.p)
			out^ = {real(z), imag(z)}
		}
		for side in c.Finance_OptionType {
			check(&ok, c.wotan_finance_cos_option_prices(cf, &hp, &ks[0], 3, math.exp(-0.015), side, 20, 64, 65536, &got[0]), "cos")
			fin.heston_prices_cos(100, ks[:], 0.75, 0.02, hp.p, fin.OptionType(side), want[:])
			for i in 0 ..< 3 {step(&ok, abs(got[i] - want[i]) < 1e-9 && got[i] > 0.1, "Heston by its characteristic function")}
		}
		step(&ok, hp.n > 128, "the characteristic function is called")
		refused(&ok, c.wotan_finance_cos_option_prices(cf, &hp, &ks[0], 3, 1, .Call, 20, 64, 1 << 40, &got[0]), "2^40 terms")
		refused(&ok, c.wotan_finance_cos_option_prices(cf, &hp, &ks[0], 3, 1, c.Finance_OptionType(7), 20, 64, 1024, &got[0]), "option type 7")
		target := [3]f64{0.7, 0.5, -0.3}
		dist_f :: proc "c" (x: [^]f64, n: i64, user: rawptr) -> f64 {
			t := (^[3]f64)(user)
			s := 0.0
			for i in 0 ..< n {s += (x[i] - t[i]) * (x[i] - t[i])}
			return s
		}
		dist_g :: proc "c" (x: [^]f64, n: i64, g: [^]f64, user: rawptr) {
			t := (^[3]f64)(user)
			for i in 0 ..< n {g[i] = 2 * (x[i] - t[i])}
		}
		lim: c.Finance_PortfolioConstraints
		c.wotan_finance_portfolioconstraints_init(&lim)
		lim.no_short_selling = 1
		wts: ^c.Array_F64
		check(&ok, c.wotan_finance_constrained_minimize(3, dist_f, dist_g, &target, &lim, nil, 10000, 1e-12, &wts), "minimize")
		step(&ok, abs(wts.data[0] - 0.6) < 1e-9 && abs(wts.data[1] - 0.4) < 1e-9 && wts.data[2] == 0, "the nearest long-only portfolio")
		c.wotan_array_f64_free(wts)
		start := [3]f64{1, 0, 0}
		check(&ok, c.wotan_finance_constrained_minimize(3, dist_f, dist_g, &target, nil, &start[0], 0, 1e-12, &wts), "minimize")
		step(&ok, slice.equal(wts.data, start[:]), "no iterations: the start")
		c.wotan_array_f64_free(wts)
		wts = nil
		lim.max_weight = 0.3
		refused(&ok, c.wotan_finance_constrained_minimize(3, dist_f, dist_g, &target, &lim, nil, 100, 1e-12, &wts), "three caps of 30% for an objective")
		refused(&ok, c.wotan_finance_constrained_minimize(0, dist_f, dist_g, &target, nil, nil, 100, 1e-12, &wts), "no weights")
		start[1] = math.nan_f64()
		refused(&ok, c.wotan_finance_constrained_minimize(3, dist_f, dist_g, &target, nil, &start[0], 100, 1e-12, &wts), "a NaN start")
		flat := c.Finance_BondPriceResult{}
		rate := 0.04
		check(&ok, c.wotan_finance_price_bond_from_curve(100, 0.05, 5, 0, 0.3, .Fixed, .SemiAnnual, .ACT_365, proc "c" (t: f64, user: rawptr) -> f64 {return math.exp(-(^f64)(user)^ * t)}, &rate, &flat), "bond from a curve")
		wflat := fin.price_bond_from_curve(fin.Bond{100, 0.05, 5, 0, 0.3, .Fixed, .SemiAnnual, .ACT_365}, proc(t: f64, user: rawptr) -> f64 {return math.exp(-(^f64)(user)^ * t)}, &rate)
		step(&ok, flat.dirty_price == wflat.dirty_price && flat.clean_price == wflat.clean_price && flat.yield_to_maturity == wflat.yield_to_maturity && flat.dirty_price > 50, "bond from a curve")

		// differentiable prices: the same values and gradients as in Odin
		leaf :: proc(v: ^[3]f64, grad: i32) -> ^c.Tensor {
			h: ^c.Tensor
			c.wotan_tensor_new(&v[0], 3, 3, 1, grad, &h)
			return h
		}
		graph :: proc(ok: ^bool, in_: ^[5][3]f64, what: string, f: proc(t: [5]^c.Tensor, odin_: bool) -> ^c.Tensor) {
			vals, grads: [2][5][3]f64
			for side in 0 ..< 2 {
				t: [5]^c.Tensor
				for i in 0 ..< 5 {t[i] = leaf(&in_[i], 1)}
				out := f(t, side == 1)
				if out == nil {step(ok, false, what); return}
				copy(vals[side][0][:], out.value.data.data)
				c.wotan_tensor_backward(out)
				for i in 0 ..< 5 {if g := t[i].value.grad.data; len(g) == 3 {copy(grads[side][i][:], g)}}
				c.wotan_tensor_free_graph(&out, 1)
				for h in t {c.wotan_tensor_free(h)}
			}
			step(ok, vals[0] == vals[1] && grads[0] == grads[1] && vals[0][0][0] > 0 && grads[0][0] != {}, what)
		}
		tt :: proc(h: ^c.Tensor) -> ^wt.Tensor {return (^wt.Tensor)(h)}
		bs_in := [5][3]f64{{100, 100, 90}, {95, 105, 100}, {0.5, 1, 2}, {0.03, 0.02, 0.01}, {0.2, 0.3, 0.25}}
		graph(&ok, &bs_in, "Black-Scholes calls", proc(t: [5]^c.Tensor, odin_: bool) -> (out: ^c.Tensor) {
			if odin_ {return (^c.Tensor)(fin.black_scholes_price(tt(t[0]), tt(t[1]), tt(t[2]), tt(t[3]), tt(t[4]), .Call, runtime.heap_allocator()))}
			c.wotan_finance_black_scholes_price(t[0], t[1], t[2], t[3], t[4], .Call, &out)
			return
		})
		graph(&ok, &bs_in, "Black-Scholes puts", proc(t: [5]^c.Tensor, odin_: bool) -> (out: ^c.Tensor) {
			if odin_ {return (^c.Tensor)(fin.black_scholes_price(tt(t[0]), tt(t[1]), tt(t[2]), tt(t[3]), tt(t[4]), .Put, runtime.heap_allocator()))}
			c.wotan_finance_black_scholes_price(t[0], t[1], t[2], t[3], t[4], .Put, &out)
			return
		})
		graph(&ok, &bs_in, "smooth maximum", proc(t: [5]^c.Tensor, odin_: bool) -> (out: ^c.Tensor) {
			if odin_ {return (^c.Tensor)(fin.tensor_smooth_max(tt(t[0]), tt(t[1]), runtime.heap_allocator()))}
			c.wotan_finance_tensor_smooth_max(t[0], t[1], &out)
			return
		})
		hw_in := [5][3]f64{{0.5, 1, 2}, {1, 1.5, 2.5}, {0.03, 0.035, 0.04}, {0.03, 0.03, 0.045}, {0.97, 0.95, 0.9}}
		graph(&ok, &hw_in, "Hull-White caplets", proc(t: [5]^c.Tensor, odin_: bool) -> (out: ^c.Tensor) {
			if odin_ {return (^c.Tensor)(fin.hull_white_caplet_price_tensor(0.1, 0.01, tt(t[0]), tt(t[1]), tt(t[2]), tt(t[3]), tt(t[4]), runtime.heap_allocator()))}
			c.wotan_finance_hull_white_caplet_price_tensor(0.1, 0.01, t[0], t[1], t[2], t[3], t[4], &out)
			return
		})
		graph(&ok, &hw_in, "Hull-White floorlets", proc(t: [5]^c.Tensor, odin_: bool) -> (out: ^c.Tensor) {
			if odin_ {return (^c.Tensor)(fin.hull_white_floorlet_price_tensor(0.1, 0.01, tt(t[0]), tt(t[1]), tt(t[2]), tt(t[3]), tt(t[4]), runtime.heap_allocator()))}
			c.wotan_finance_hull_white_floorlet_price_tensor(0.1, 0.01, t[0], t[1], t[2], t[3], t[4], &out)
			return
		})
		graph(&ok, &hw_in, "two-factor caplets", proc(t: [5]^c.Tensor, odin_: bool) -> (out: ^c.Tensor) {
			p := c.Finance_HW2_Params{0.1, 0.3, 0.01, 0.008, -0.5}
			if odin_ {return (^c.Tensor)(fin.hull_white_2f_caplet_price_tensor({p.a, p.b, p.sigma, p.eta, p.rho}, tt(t[0]), tt(t[1]), tt(t[2]), tt(t[3]), tt(t[4]), runtime.heap_allocator()))}
			c.wotan_finance_hull_white_2f_caplet_price_tensor(&p, t[0], t[1], t[2], t[3], t[4], &out)
			return
		})
		{
			a, b, row, out: ^c.Tensor
			a, b = leaf(&bs_in[0], 0), leaf(&bs_in[1], 0)
			no_mr := c.Finance_HW2_Params{0, 0.3, 0.01, 0.008, -0.5}
			refused(&ok, c.wotan_finance_hull_white_2f_caplet_price_tensor(&no_mr, a, a, a, b, b, &out), "no mean reversion")
			c.wotan_tensor_new(&bs_in[0][0], 3, 1, 3, 0, &row)
			refused(&ok, c.wotan_finance_tensor_smooth_max(a, row, &out), "tensors of different shapes")
			refused(&ok, c.wotan_finance_hull_white_caplet_price_tensor(0.1, 0.01, row, row, row, row, row, &out), "rows instead of columns")
			check(&ok, c.wotan_finance_tensor_smooth_max(a, b, &out), "without gradients")
			c.wotan_tensor_free_graph(&out, 1)
			for h in ([]^c.Tensor{a, b, row}) {c.wotan_tensor_free(h)}
		}

		// portfolios
		mu := [3]f64{0.08, 0.05, 0.11}
		cov := [9]f64{0.04, 0.006, 0.01, 0.006, 0.02, 0.004, 0.01, 0.004, 0.09}
		cm := la.Matrix(f64){data = cov[:], rows = 3, cols = 3}
		ws := [3]f64{0.5, 0.3, 0.2}
		hist: [60]f64
		for &x, i in hist {x = 0.02 * math.sin(f64(i) * 2.3) - 0.003 * f64(i % 3)}
		hm := la.Matrix(f64){data = hist[:], rows = 20, cols = 3}
		pm: c.Finance_Portfolio_Summary
		pc: c.Finance_Portfolio_Cvar_Summary
		check(&ok, c.wotan_finance_portfolio_metrics(&ws[0], &mu[0], 3, &cov[0], 0.02, &pm), "metrics")
		check(&ok, c.wotan_finance_portfolio_metrics_with_cvar(&ws[0], &mu[0], 3, &hist[0], 20, &cov[0], 0.02, &pc), "metrics with cvar")
		wm := fin.portfolio_metrics(ws[:], mu[:], &cm, 0.02)
		wv := fin.portfolio_metrics_with_cvar(ws[:], mu[:], &hm, &cm, 0.02)
		step(&ok, pm == {wm.expected_return, wm.volatility, wm.sharpe_ratio} && pc == {wv.expected_return, wv.volatility, wv.sharpe_ratio, wv.cvar_95, wv.cvar_99} && pc.cvar_99 > 0 && pm.sharpe_ratio > 0, "portfolio metrics")
		fr: ^c.Finance_Frontier
		check(&ok, c.wotan_finance_efficient_frontier(&mu[0], 3, &cov[0], 0.02, 7, &fr), "frontier")
		wfr := fin.efficient_frontier(mu[:], &cm, 0.02, 7)
		step(&ok, c.wotan_finance_efficient_frontier_count(fr) == 7, "frontier points")
		for p, i in wfr {
			n: i64
			check(&ok, c.wotan_finance_efficient_frontier_get(fr, i64(i), &pm), "frontier point")
			g := c.wotan_finance_efficient_frontier_get_weights(fr, i64(i), &n)
			step(&ok, pm == {p.expected_return, p.volatility, p.sharpe_ratio} && slice.equal(arr(g, n), p.weights), "frontier")
		}
		refused(&ok, c.wotan_finance_efficient_frontier_get(fr, 7, &pm), "point 7 of 7")
		fin.efficient_frontier_free(wfr)
		c.wotan_finance_efficient_frontier_free(fr)
		cov[8] = -1
		refused(&ok, c.wotan_finance_efficient_frontier(&mu[0], 3, &cov[0], 0.02, 0, &fr), "a frontier of no points")
		refused(&ok, c.wotan_finance_efficient_frontier(&mu[0], 3, &cov[0], 0.02, 7, &fr), "an indefinite covariance matrix")

		// factor analysis, rotation, scores and the covariance of a factor model
		OBS, VARS :: 40, 5
		data := make([][]f64, OBS, context.temp_allocator)
		facs := make([][]f64, OBS, context.temp_allocator)
		for i in 0 ..< OBS {
			data[i] = make([]f64, VARS, context.temp_allocator)
			facs[i] = make([]f64, 2, context.temp_allocator)
			facs[i][0], facs[i][1] = math.sin(f64(i) * 1.1), math.cos(f64(i) * 2.3)
			for j in 0 ..< VARS {data[i][j] = facs[i][0] * (1 - 0.2 * f64(j)) + facs[i][1] * 0.25 * f64(j) + 0.3 * math.sin(f64(i * (j + 3)) * 0.77)}
		}
		dp, dn := ptrs(data)
		fp, fnn := ptrs(facs)
		fa: ^c.Finance_FactorAnalysisResult
		rot, scores: ^c.Array_Array_F64
		check(&ok, c.wotan_finance_factor_analysis(&dp[0], &dn[0], OBS, 2, 1000, 1e-9, &fa), "factor analysis")
		lp, ln := ptrs(fa.value.loadings)
		check(&ok, c.wotan_finance_varimax_rotation(&lp[0], &ln[0], 2, 1000, 1e-14, 1, &rot), "varimax")
		wrot := fin.varimax_rotation(fa.value.loadings, allocator = context.temp_allocator)
		step(&ok, rows_are(rot, wrot) && !slice.equal(wrot[0], fa.value.loadings[0]), "varimax")
		check(&ok, c.wotan_finance_compute_factor_scores(&dp[0], &dn[0], OBS, fa, &scores), "scores")
		step(&ok, rows_are(scores, fin.compute_factor_scores(data, &fa.value, context.temp_allocator)), "scores")
		first := scores.rows[0][0]
		c.wotan_array_array_f64_free(scores)
		rp, rn := ptrs(rot.rows)
		check(&ok, c.wotan_finance_factoranalysisresult_set_loadings(fa, &rp[0], &rn[0], 2), "set loadings")
		refused(&ok, c.wotan_finance_factoranalysisresult_set_loadings(fa, &rp[0], &rn[0], 1), "one row of loadings")
		check(&ok, c.wotan_finance_compute_factor_scores(&dp[0], &dn[0], OBS, fa, &scores), "rotated scores")
		step(&ok, rows_are(scores, fin.compute_factor_scores(data, &fa.value, context.temp_allocator)) && scores.rows[0][0] != first, "rotated scores")
		c.wotan_array_array_f64_free(scores)
		c.wotan_array_array_f64_free(rot)
		for row in data {row[4] = row[0] + row[1]}
		refused(&ok, c.wotan_finance_compute_factor_scores(&dp[0], &dn[0], OBS, fa, &scores), "a singular correlation matrix")
		df: ^c.Core_Dataframe
		c.wotan_core_dataframe_new(&df)
		cols := [3]cstring{"a", "b", "c"}
		texts := [1]cstring{"t"}
		{
			buf: [3][OBS]f64
			words: [OBS]cstring
			for i in 0 ..< OBS {
				words[i] = "w"
				for j in 0 ..< 3 {buf[j][i] = data[i][j]}
			}
			for j in 0 ..< 3 {c.wotan_core_dataframe_add_f64(df, cols[j], &buf[j][0], OBS)}
			c.wotan_core_dataframe_add_string(df, "t", &words[0], OBS)
		}
		fd: ^c.Finance_FactorAnalysisResult
		check(&ok, c.wotan_finance_factor_analysis_df(df, &cols[0], 3, 1, &fd), "factor analysis of columns")
		check(&ok, c.wotan_finance_compute_factor_scores_df(df, &cols[0], 3, fd, &scores), "scores of columns")
		names3 := [3]string{"a", "b", "c"}
		step(&ok, rows_are(scores, fin.compute_factor_scores_df(&df.df, names3[:], &fd.value, context.temp_allocator)), "scores of columns")
		c.wotan_array_array_f64_free(scores)
		refused(&ok, c.wotan_finance_compute_factor_scores_df(df, &cols[0], 2, fd, &scores), "scores of too few columns")
		c.wotan_finance_factoranalysisresult_free(fd)
		refused(&ok, c.wotan_finance_factor_analysis_df(df, &texts[0], 1, 1, &fd), "a text column")
		texts[0] = "missing"
		refused(&ok, c.wotan_finance_factor_analysis_df(df, &texts[0], 1, 1, &fd), "a missing column")
		c.wotan_core_dataframe_free(df)
		c.wotan_finance_factoranalysisresult_free(fa)
		fmc: ^c.Finance_FactorModelCovariance
		check(&ok, c.wotan_finance_factor_model_covariance(&dp[0], &dn[0], OBS, &fp[0], &fnn[0], OBS, &fmc), "factor model")
		wfm := fin.factor_model_covariance(data, facs, context.temp_allocator)
		step(&ok, slice.equal(fmc.value.idiosyncratic_var, wfm.idiosyncratic_var) && c.wotan_finance_factormodelcovariance_count_betas(fmc) == VARS, "factor model")
		for i in 0 ..< VARS {
			n: i64
			g := c.wotan_finance_factormodelcovariance_get_reconstructed_cov(fmc, i64(i), &n)
			step(&ok, slice.equal(arr(g, n), wfm.reconstructed_cov[i]), "reconstructed covariance")
			g = c.wotan_finance_factormodelcovariance_get_betas(fmc, i64(i), &n)
			step(&ok, slice.equal(arr(g, n), wfm.betas[i]), "betas")
		}
		c.wotan_finance_factormodelcovariance_free(fmc)
		refused(&ok, c.wotan_finance_factor_model_covariance(&dp[0], &dn[0], OBS, &fp[0], &fnn[0], OBS - 1, &fmc), "fewer rows of factors")

		// rates: swaps, a cap strip, seasoned overnight swaps
		today := wc.Date{2026, 11, 11}
		tenors := [5]f64{0.5, 1, 2, 3, 5}
		zeros := [5]f64{0.0195, 0.021, 0.0225, 0.0235, 0.025}
		yc := c.Finance_YieldCurve{value = {reference_date = today, tenors = tenors[:], zero_rates = zeros[:], interpolation = .LinearZero}}
		irs: c.Finance_InterestRateSwap
		sv: c.Finance_SwapValuationResult
		for payer in ([]bool{true, false}) {
			s := fin.create_payer_swap(1e6, 0.03, 4, 0.5, .ACT_365) if payer else fin.create_receiver_swap(1e6, 0.03, 4, 0.5, .ACT_365)
			check(&ok, c.wotan_finance_create_payer_swap(1e6, 0.03, 4, 0.5, .ACT_365, &irs) if payer else c.wotan_finance_create_receiver_swap(1e6, 0.03, 4, 0.5, .ACT_365, &irs), "create swap")
			check(&ok, c.wotan_finance_price_swap(&irs, &yc, &sv), "price swap")
			v := fin.price_swap(s, &yc.value)
			step(&ok, sv.npv == v.npv && sv.pv_fixed_leg == v.pv_fixed_leg && (sv.npv < 0) == payer && irs.direction == (.Payer if payer else .Receiver), "swap")
		}
		refused(&ok, c.wotan_finance_create_payer_swap(1e6, 0.03, 4, 0.5, c.Finance_DayCountConvention(99), &irs), "day count 99")
		rc := c.Finance_Rate_Curve{kind = .Yield_Curve, curve = &yc}
		Ts, Te, dd := [3]f64{0.5, 1, 1.5}, [3]f64{1, 1.5, 2}, [3]f64{0.5, 0.5, 0.5}
		strip: ^c.Finance_CapFloorStripResult
		check(&ok, c.wotan_finance_hw_price_cap_floor_strip(&rc, 0.022, &Ts[0], 3, &Te[0], 3, &dd[0], 3, 0.1, 0.01, 1, &strip), "cap strip")
		wstrip := fin.hw_price_cap_floor_strip(&yc.value, 0.022, Ts[:], Te[:], dd[:], {0.1, 0.01}, true)
		step(&ok, strip.value.total_price == wstrip.total_price && slice.equal(strip.value.leg_prices, wstrip.leg_prices) && wstrip.total_price > 0, "cap strip")
		fin.cap_floor_strip_free(&wstrip)
		c.wotan_finance_capfloorstripresult_free(strip)
		refused(&ok, c.wotan_finance_hw_price_cap_floor_strip(&rc, 0.022, &Ts[0], 3, &Te[0], 2, &dd[0], 3, 0.1, 0.01, 1, &strip), "two ends of three")
		conv := c.Finance_SwapConventions {
			calendar = 1 << u32(c.Finance_CalendarMarket.TARGET), settlement_days = 2,
			fixed_tenor = {1, .Years}, fixed_convention = .ModifiedFollowing, fixed_day_count = .ACT_360,
			float_tenor = {1, .Years}, float_convention = .ModifiedFollowing, float_day_count = .ACT_360, payment_lag = 1,
		}
		wconv := fin.SwapConventions {
			calendar = {.TARGET}, settlement_days = 2,
			fixed_tenor = {1, .Years}, fixed_convention = .ModifiedFollowing, fixed_day_count = .ACT_360,
			float_tenor = {1, .Years}, float_convention = .ModifiedFollowing, float_day_count = .ACT_360, payment_lag = 1,
		}
		sw: ^c.Finance_DatedSwap
		check(&ok, c.wotan_finance_make_dated_swap(&conv, {2026, 3, 2}, 3, .Years, 0.02, 1e7, .Payer, 0.001, &sw), "dated swap")
		wsw := fin.make_dated_swap(wconv, {2026, 3, 2}, {3, .Years}, 0.02, 1e7, .Payer, 0.001)
		check(&ok, c.wotan_finance_price_dated_swap(sw, &yc, nil, &sv), "no fixing")
		step(&ok, math.is_nan(sv.npv), "a seasoned swap without a fixing is NaN")
		check(&ok, c.wotan_finance_datedswap_set_current_fixing(sw, 1, 0.0191), "current fixing")
		check(&ok, c.wotan_finance_price_dated_swap(sw, &yc, nil, &sv), "with a fixing")
		wsw.current_fixing = 0.0191
		one := sv.npv
		step(&ok, one == fin.price_dated_swap(wsw, &yc.value).npv, "a seasoned swap with its fixing")
		cfix := make([dynamic]c.Finance_Overnight_Fixing, context.temp_allocator)
		ofix := make([dynamic]fin.Overnight_Fixing, context.temp_allocator)
		for d := (wc.Date{2026, 2, 27}); wc.date_less(d, today); d = fin.calendar_advance({.TARGET}, d, 1, .Days) {
			r := 0.019 + 0.001 * math.sin(f64(len(cfix)))
			append(&cfix, c.Finance_Overnight_Fixing{{d.year, d.month, d.day}, r})
			append(&ofix, fin.Overnight_Fixing{d, r})
		}
		for _ in 0 ..< 2 { // replacing them frees the first ones
			check(&ok, c.wotan_finance_datedswap_set_overnight_fixings(sw, &cfix[0], i64(len(cfix))), "fixings")
		}
		cfix[0].rate = 9 // copied
		check(&ok, c.wotan_finance_price_dated_swap(sw, &yc, nil, &sv), "with daily fixings")
		wsw.overnight_fixings = ofix[:]
		step(&ok, sv.npv == fin.price_dated_swap(wsw, &yc.value).npv && sv.npv != one, "a seasoned swap with daily fixings")
		cfix[0].date = {2026, 2, 30}
		refused(&ok, c.wotan_finance_datedswap_set_overnight_fixings(sw, &cfix[0], 3), "February 30")
		check(&ok, c.wotan_finance_datedswap_set_overnight_fixings(sw, nil, 0), "no fixings")
		check(&ok, c.wotan_finance_price_dated_swap(sw, &yc, nil, &sv), "back to the fixing")
		step(&ok, sv.npv == one, "back to the fixing")
		check(&ok, c.wotan_finance_datedswap_set_overnight_fixings(sw, &cfix[1], 5), "fixings freed with the swap")
		c.wotan_finance_datedswap_free(sw)
		fin.free_dated_swap(&wsw)

		// a CDS index
		per := [2]c.Finance_Period{{3, .Years}, {5, .Years}}
		names2: [3]^c.Finance_CDS_Curve
		olds: [3]^fin.CDS_Curve
		for &h, i in names2 {
			sp := [2]f64{0.008 + 0.004 * f64(i), 0.01 + 0.005 * f64(i)}
			check(&ok, c.wotan_finance_bootstrap_cds_curve_dated(&per[0], 2, &sp[0], 2, 0.4, &yc, .CDS2015, &h), "hazard curve")
			olds[i] = &h.value
		}
		idx: ^c.Finance_DatedCDS
		check(&ok, c.wotan_finance_make_standard_cds({2026, 11, 11}, 5, .Years, 0.01, 1e7, .Buyer, 0.01, .CDS2015, 3, &idx), "index")
		w3 := [3]f64{0.3, 0.3, 0.3}
		ir: c.Finance_DatedCDSResult
		check(&ok, c.wotan_finance_price_cds_index_intrinsic(idx, &names2[0], &w3[0], 3, &yc, &ir), "index")
		wir := fin.price_cds_index_intrinsic(idx.value, olds[:], w3[:], &yc.value)
		step(&ok, ir.npv == wir.npv && ir.fair_spread == wir.fair_spread && ir.fair_upfront == wir.fair_upfront && ir.risky_annuity == wir.risky_annuity && ir.npv != 0, "index")
		keep := names2[1]
		names2[1] = nil
		refused(&ok, c.wotan_finance_price_cds_index_intrinsic(idx, &names2[0], &w3[0], 3, &yc, &ir), "a NULL constituent")
		names2[1] = keep
		for h in names2 {c.wotan_finance_cds_curve_free(h)}
		c.wotan_finance_datedcds_free(idx)

		// a convertible bond with a soft call, a put and a dividend
		sch: ^c.Finance_Schedule
		check(&ok, c.wotan_finance_make_schedule({2025, 3, 15}, {2030, 3, 15}, 6, .Months, 1 << u32(c.Finance_CalendarMarket.TARGET), .Following, .Following, .Backward, 0, {}, {}, &sch), "schedule")
		calls := [2]c.Finance_Convertible_Callability{{{2028, 3, 15}, .Call, 102, 1, 1.3}, {{2028, 9, 15}, .Put, 99, 0, 0}}
		divs := [1]c.Finance_Cash_Dividend{{{2027, 5, 3}, 0.7}}
		cb := c.Finance_Convertible_Bond{{100, 0.025, sch, .ACT_ACT_ICMA, .Following, 0}, 3.5, {2026, 11, 20}, {2030, 3, 15}, &calls[0], 2}
		mk := c.Finance_Convertible_Market{27, 0.03, 0.01, 0.3, 0.02, &divs[0], 1}
		value: f64
		check(&ok, c.wotan_finance_price_convertible_bond(&cb, {2026, 11, 11}, &mk, 301, &value), "convertible")
		ocb := fin.ConvertibleBond{{100, 0.025, sch.value, .ACT_ACT_ICMA, .Following, 0}, 3.5, {2026, 11, 20}, {2030, 3, 15}, {{{2028, 3, 15}, .Call, 102, true, 1.3}, {{2028, 9, 15}, .Put, 99, false, 0}}}
		omk := fin.ConvertibleMarket{27, 0.03, 0.01, 0.3, 0.02, {{{2027, 5, 3}, 0.7}}}
		step(&ok, value == fin.price_convertible_bond(ocb, {2026, 11, 11}, omk, 301) && value > 94.5, "convertible")
		for k in 0 ..< 3 { // every part changes the value
			other: f64
			cb.callability_len, mk.dividends_len = 2, 1
			switch k {
			case 0: cb.callability_len = 1
			case 1: cb.callability_len = 0
			case 2: mk.dividends_len = 0
			}
			check(&ok, c.wotan_finance_price_convertible_bond(&cb, {2026, 11, 11}, &mk, 301, &other), "convertible")
			step(&ok, other != value, "the calls and dividends count")
		}
		refused(&ok, c.wotan_finance_price_convertible_bond(&cb, {2030, 3, 15}, &mk, 301, &value), "a matured convertible")
		refused(&ok, c.wotan_finance_price_convertible_bond(&cb, {2026, 11, 11}, &mk, 0, &value), "no steps")
		refused(&ok, c.wotan_finance_price_convertible_bond(&cb, {2026, 2, 30}, &mk, 301, &value), "February 30")
		c.wotan_finance_schedule_free(sch)

		// risk: EVT levels and the fits of a rolling GARCH model
		ret: [400]f64
		for &x, i in ret {x = 0.01 * math.sin(f64(i) * f64(i) * 0.37) * (1 + 0.6 * math.sin(f64(i) / 15)) - 0.02 * (1 if i % 37 == 0 else 0) * math.cos(f64(i))}
		ev: c.Finance_EVT_Result
		check(&ok, c.wotan_finance_evt_fit(&ret[0], 400, 0.9, &ev), "evt")
		v1, e1: f64
		check(&ok, c.wotan_finance_evt_var_es(&ev, 0.995, &v1, &e1), "evt level")
		oev := fin.evt_fit(ret[:], 0.9)
		v2, e2 := fin.evt_var_es(&oev, 0.995)
		step(&ok, v1 == v2 && e1 == e2 && e1 > v1 && v1 > 0, "evt level")
		refused(&ok, c.wotan_finance_evt_var_es(&ev, 1, &v1, &e1), "confidence 1")
		go: ^c.Finance_GARCH_OutOfSample
		check(&ok, c.wotan_finance_garch_out_of_sample(&ret[0], 400, 250, .GARCH, 1, 1, 60, &go), "garch")
		step(&ok, c.wotan_finance_garch_outofsample_count_segments(go) == 3 && c.wotan_finance_garch_out_of_sample_segment(go, 249) == 0 && c.wotan_finance_garch_out_of_sample_segment(go, 310) == 1 && c.wotan_finance_garch_out_of_sample_segment(go, 399) == 2 && c.wotan_finance_garch_out_of_sample_segment(go, 400) == -1, "segments")
		for seg, i in go.value.segments {
			at: i64
			m: f64
			check(&ok, c.wotan_finance_garch_outofsample_get_segment(go, i64(i), &at, &m), "segment")
			n: i64
			fit := c.wotan_finance_garch_outofsample_get_segment_fit(go, i64(i))
			cv := c.wotan_analytics_garch_result_get_conditional_var(fit, &n)
			step(&ok, at == i64(250 + 60 * i) && m == seg.mu && n == at && raw_data(seg.fit.conditional_var) == cv && c.wotan_analytics_garch_result_get_log_likelihood(fit) == seg.fit.log_likelihood, "segment")
		}
		step(&ok, c.wotan_finance_garch_outofsample_get_segment_fit(go, 3) == nil, "no fourth segment")
		c.wotan_finance_garch_outofsample_free(go)

		// the calibrations' objectives
		pts: [4]c.Finance_VolSurfacePoint
		ops: [4]fin.VolSurfacePoint
		for i in 0 ..< 4 {
			pts[i] = {90 + 7 * f64(i), 0.5 + 0.5 * f64(i / 2), 0.25 - 0.01 * f64(i), 0}
			ops[i] = {pts[i].strike, pts[i].expiry, pts[i].implied_vol, 0}
		}
		sb := c.Finance_SABR_Params{1.2, 0.7, -0.3, 0.4}
		hs := c.Finance_Heston_Params{0.05, 1, 0.05, 0.6, -0.5}
		o1, o2, o3: f64
		check(&ok, c.wotan_finance_sabr_objective_fn(&sb, &pts[0], 4, 100, 0.02, &o1), "sabr objective")
		check(&ok, c.wotan_finance_heston_objective_fn(&hs, &pts[0], 4, 100, 0.02, 0, &o2), "heston objective")
		check(&ok, c.wotan_finance_heston_objective_fn(&hs, &pts[0], 4, 100, 0.02, 10, &o3), "feller penalty")
		sctx := fin.SABR_CalibrationContext{market_data = ops[:], S = 100, r = 0.02}
		hctx := fin.Heston_CalibrationContext{market_data = ops[:], S = 100, r = 0.02}
		step(&ok, o1 == fin.sabr_objective_fn({1.2, 0.7, -0.3, 0.4}, &sctx) && o2 == fin.heston_objective_fn({0.05, 1, 0.05, 0.6, -0.5}, &hctx) && abs(o3 - o2 - 2.6) < 1e-12 && o1 > 0, "objectives")

		// the portfolio's value inside a backtest
		{
			bt: ^c.Core_Dataframe
			c.wotan_core_dataframe_new(&bt)
			px: [30]f64
			for &x, i in px {x = 100 + f64(i)}
			c.wotan_core_dataframe_add_f64(bt, "A", &px[0], 30)
			sym := [1]cstring{"A"}
			res: ^c.Finance_Backtest_Result
			State :: struct {
				value: [30]f64,
				n:     int,
				fine:  bool,
			}
			state := State{fine = true}
			check(&ok, c.wotan_finance_backtest_run(bt, &sym[0], 1, proc "c" (ctx: ^c.Finance_Strategy_Context, user: rawptr) {
				s := (^State)(user)
				id: i64
				os_: c.Finance_Order_Status
				if s.n == 2 {c.wotan_finance_context_submit_order(ctx, "A", .Buy, 10, .Market, 0, 0, &id, &os_)}
				v, cash, q, a: f64
				if c.wotan_finance_context_total_value(ctx, &v) != .Ok {s.fine = false}
				c.wotan_finance_context_cash(ctx, &cash)
				c.wotan_finance_context_position(ctx, "A", &q, &a)
				if abs(v - (cash + q * (100 + f64(s.n)))) > 1e-9 {s.fine = false}
				s.value[s.n] = v
				s.n += 1
			}, &state, 1e5, 0.001, 0.0005, 0.02, 0, &res), "backtest")
			n: i64
			eq := c.wotan_finance_backtest_result_get_equity_curve(res, &n)
			step(&ok, state.fine && state.n == 30 && slice.equal(arr(eq, n), state.value[:]) && state.value[29] > state.value[3], "the value is the equity curve")
			c.wotan_finance_backtest_result_free(res)
			c.wotan_core_dataframe_free(bt)
			v: f64
			refused(&ok, c.wotan_finance_context_total_value(nil, &v), "no context")
		}
		// inputs the library would read past, or never finish on
		{
			sdf: ^c.Finance_StochasticDiscountFactor
			cal: c.Finance_Sdf_Calibration
			ch: ^c.Finance_OptionChain
			check(&ok, c.wotan_finance_optionchain_new(&strikes[0], &expiries[0], &ivs[0], &prices[0], &types[0], M, &ch), "chain")
			bad_p := prices
			bad_p[2] = math.nan_f64()
			none: ^c.Finance_OptionChain
			refused(&ok, c.wotan_finance_optionchain_new(&strikes[0], &expiries[0], &ivs[0], &prices[0], &types[0], 0, &none), "an empty chain")
			refused(&ok, c.wotan_finance_optionchain_new(&strikes[0], &expiries[0], &ivs[0], nil, &types[0], M, &none), "no prices in a chain")
			check(&ok, c.wotan_finance_optionchain_new(&strikes[0], &expiries[0], &ivs[0], &bad_p[0], &types[0], M, &none), "a NaN price")
			refused(&ok, c.wotan_finance_calibrate_sdf_exponential(&rets[0], N, 0.03, none, 100, 0, &sdf, &cal), "a NaN price in a calibration")
			c.wotan_finance_optionchain_free(none)
			check(&ok, c.wotan_finance_calibrate_sdf_exponential(&rets[0], N, 0.03, ch, 100, 0, &sdf, &cal), "an SDF of N states")
			pr: ^c.Finance_PDPMResult
			half: [N]f64
			for &x in half {x = 1.0 / N}
			check(&ok, c.wotan_finance_price_payoff(&rets[0], N, sdf, &half[0], N, &pr), "N states")
			c.wotan_finance_pdpmresult_free(pr)
			pr = nil
			refused(&ok, c.wotan_finance_price_payoff(&rets[0], N - 1, sdf, nil, 0, &pr), "fewer payoffs than states")
			refused(&ok, c.wotan_finance_price_payoff(&rets[0], N, sdf, &half[0], 3, &pr), "3 probabilities")
			refused(&ok, c.wotan_finance_price_european_call(100, sdf, &rets[0], 0, &pr), "no prices")
			refused(&ok, c.wotan_finance_price_bull_spread(95, 105, sdf, &rets[0], 7, &pr), "7 prices")
			refused(&ok, c.wotan_finance_dybvig_distributional_price(&rets[0], 9, sdf, 10, &pr), "9 payoffs")
			step(&ok, pr == nil, "no result of a refused call")
			spd: ^c.Finance_StatePriceDensity
			refused(&ok, c.wotan_finance_estimate_state_price_density(sdf, &rets[0], N, 0.01, 1, &spd), "one point")
			refused(&ok, c.wotan_finance_estimate_state_price_density(sdf, &rets[0], N, 0, 50, &spd), "no bandwidth")
			b32: i32
			refused(&ok, c.wotan_finance_plot_pdpm_analysis(&rets[0], N, sdf, &rets[0], 5, "t", "demo_files/never", &b32), "5 returns")
			w: ^c.Array_F64
			rm: f64
			fp, fl := ptrs([][]f64{rets[:], vol[:]})
			refused(&ok, c.wotan_finance_pdpm_grid_search_multifactor_2d(&fp[0], &fl[0], 1, 0.97, ch, 100, 5, 5, 5, 0, 0, &w, &rm), "one factor")
			c.wotan_finance_stochasticdiscountfactor_free(sdf)
			c.wotan_finance_optionchain_free(ch)

			// the distribution has its own copies: the caller's arrays stay usable
			pay := [3]f64{1, 2, 4}
			pd: ^c.Finance_PayoffDistribution
			check(&ok, c.wotan_finance_analyze_payoff_distribution(&pay[0], 3, nil, 0, &pd), "payoffs")
			pay[0] = 9
			pn: i64
			own := c.wotan_finance_payoffdistribution_get_payoffs(pd, &pn)
			step(&ok, pn == 3 && own[0] == 1, "own copies of the payoffs")
			c.wotan_finance_payoffdistribution_free(pd)
			step(&ok, pay == {9, 2, 4}, "the caller's payoffs")
			pd = nil
			refused(&ok, c.wotan_finance_analyze_payoff_distribution(&pay[0], 3, &pay[0], 2, &pd), "2 probabilities")

			// frames
			f: ^c.Core_Dataframe
			check(&ok, c.wotan_core_dataframe_new(&f), "frame")
			txt := [4]cstring{"a", "b", "c", "d"}
			check(&ok, c.wotan_core_dataframe_add_f64(f, "x", &rets[0], 4), "x")
			check(&ok, c.wotan_core_dataframe_add_string(f, "t", &txt[0], 4), "t")
			col: ^c.Core_Dataframe
			cn := [2]cstring{"x", "t"}
			refused(&ok, c.wotan_finance_rolling_corr_matrix(f, &cn[0], 2, 3, 1, &col), "a text column")
			refused(&ok, c.wotan_finance_ewm_cov_matrix(f, &cn[0], 1, 1.5, 1, 0, 1, &col), "alpha 1.5")
			refused(&ok, c.wotan_finance_rolling_risk_metrics_df(f, "nope", "", 3, 1, 0, &col), "a missing column")
			refused(&ok, c.wotan_finance_plot_drawdown(f, "t", "demo_files/never.png", &b32), "a chart of text")
			c.wotan_core_dataframe_free(f)

			// curves, bonds and credit
			t3, r3 := [3]f64{1, 2, 3}, [3]f64{0.03, 0.03, 0.03}
			down := [3]f64{2, 1, 3}
			yc: ^c.Finance_YieldCurve
			refused(&ok, c.wotan_finance_bootstrap_yield_curve_from_swaps(&down[0], 3, &r3[0], 3, 0.25, .ACT_360, &yc), "tenors that fall")
			refused(&ok, c.wotan_finance_bootstrap_yield_curve_from_swaps(&t3[0], 3, &r3[0], 3, 1e-9, .ACT_360, &yc), "payments every 30 ms")
			check(&ok, c.wotan_finance_bootstrap_yield_curve_from_swaps(&t3[0], 3, &r3[0], 3, 0.25, .ACT_360, &yc), "curve")
			v: f64
			refused(&ok, c.wotan_finance_compute_par_swap_rate(1e9, yc, 0.25, .ACT_360, &v), "a billion years")
			c.wotan_finance_yieldcurve_free(yc)
			cc: ^c.Finance_CDS_Curve
			refused(&ok, c.wotan_finance_bootstrap_cds_curve(&t3[0], 3, &r3[0], 2, 0.4, 0.02, 0.25, &cc), "2 spreads for 3 tenors")
			d: c.Core_Date
			today := c.Core_Date{year = 2026, month = 3, day = 2}
			refused(&ok, c.wotan_finance_calendar_advance(1, today, min(i64), .Days, .Following, 0, &d), "a step of min(i64)")
			refused(&ok, c.wotan_finance_heston_fair_volatility(1, 0, 1, 0, 0.3, -0.5, &v), "no variance")

			// Monte Carlo, trees and grids
			paths: ^c.Array_F64
			refused(&ok, c.wotan_finance_mc_generate_gbm_paths(100, 0.02, 0.2, 1, 10, 20, &rets[0], N, &paths), "too few draws")
			refused(&ok, c.wotan_finance_mc_generate_gbm_paths(100, 0.02, 0.2, 1, 1 << 40, 1 << 40, &rets[0], N, &paths), "paths that overflow")
			lsm: c.Finance_LSM_Result
			refused(&ok, c.wotan_finance_lsm_american_call(100, 100, 1, 0.02, 0.2, 100, 10, 5, -1, 0, &lsm), "degree -1")
			fd: c.Finance_FiniteDifferenceResult
			refused(&ok, c.wotan_finance_fd_american_put(100, 100, 1, 0.02, 0.2, min(i64), 10, 0, &fd), "a grid of min(i64)")

			// portfolios
			cov := [9]f64{0.04, 0.01, 0, 0.01, 0.09, 0.02, 0, 0.02, 0.06}
			nan := cov
			nan[4] = math.nan_f64()
			i01 := [3]i64{0, 1, 2}
			g := [2]c.Finance_GroupLimit{{struct_size = size_of(c.Finance_GroupLimit), asset_indices = &i01[0], asset_indices_len = 2, max_weight = 0.3}, {struct_size = size_of(c.Finance_GroupLimit), asset_indices = &i01[2], asset_indices_len = 1, max_weight = 0.3}}
			k: c.Finance_PortfolioConstraints
			c.wotan_finance_portfolioconstraints_init(&k)
			k.no_short_selling, k.group_limits, k.group_limits_len = 1, &g[0], 2
			check(&ok, c.wotan_finance_constrained_min_variance_portfolio(&cov[0], 3, 3, &k, 1000, 1e-10, &w), "limits that contradict each other end")
			c.wotan_array_f64_free(w)
			w = nil
			k.group_limits_len = 1
			k.max_weight = 0.4
			refused(&ok, c.wotan_finance_constrained_min_variance_portfolio(&cov[0], 3, 3, &k, 1000, 1e-10, &w), "a group limit the cap rules out")
			refused(&ok, c.wotan_finance_enforce_constraints(&t3[0], 3, &k, &w), "the same for a projection")
			k.group_limits_len = 0
			k.max_weight = 0.3
			refused(&ok, c.wotan_finance_constrained_min_variance_portfolio(&cov[0], 3, 3, &k, 1000, 1e-10, &w), "three caps of 30%")
			k.max_weight, k.min_weight, k.min_weight_if_held = 0.45, 0.4, 1
			refused(&ok, c.wotan_finance_enforce_constraints(&t3[0], 3, &k, &w), "two holdings of at most 45%")
			k.min_weight = 0.3
			check(&ok, c.wotan_finance_enforce_constraints(&t3[0], 3, &k, &w), "holdings of 30% to 45%")
			c.wotan_array_f64_free(w)
			k.max_weight, k.min_weight, k.min_weight_if_held = 1.0 / 3.0, 0, 0
			check(&ok, c.wotan_finance_enforce_constraints(&t3[0], 3, &k, &w), "three caps of a third")
			step(&ok, abs(arr(c.wotan_array_f64_data(w, nil), 3)[1] - 1.0 / 3.0) < 1e-12, "caps of a third leave one portfolio")
			c.wotan_array_f64_free(w)
			w = nil
			refused(&ok, c.wotan_finance_constrained_min_variance_portfolio(&nan[0], 3, 3, nil, 1000, 1e-10, &w), "a NaN")
			refused(&ok, c.wotan_finance_risk_parity_portfolio(&cov[0], 3, 3, nil, 100, 1e-10, &t3[0], 2, &w), "2 budgets")
			refused(&ok, c.wotan_finance_bl_implied_returns(&cov[0], 3, 3, &t3[0], 2, 2, &w), "2 market weights")

			// behavioral finance
			refused(&ok, c.wotan_behavioral_finance_hong_stein_impulse(0.1, 3, 2, 1, 1, -1, &w), "n = -1")
			refused(&ok, c.wotan_behavioral_finance_prospect_theory_price(100, 90, 1, 0.01, 0.05, 0.2, 0, 0.88, 2.25, 0.61, 0.69, .Tversky_Kahneman, .Call, .Writer, .Aggregated, 500, &v), "alpha = 0")
			grid: ^c.Behavioral_Finance_Prospect_Precomputed
			check(&ok, c.wotan_behavioral_finance_prospect_lognormal_grid(100, 90, 1, 0.05, 0.2, 500, &grid), "a grid of outcomes")
			refused(&ok, c.wotan_behavioral_finance_prospect_price_precomputed(grid, 90, 1, 0.01, 0.88, 0.88, -2.25, 0.61, 0.69, .Tversky_Kahneman, .Call, .Holder, .Aggregated, &v), "lambda < 0")
			check(&ok, c.wotan_behavioral_finance_prospect_price_precomputed(grid, 90, 1, 0.01, 0.88, 0.88, 2.25, 0.61, 0.69, .Tversky_Kahneman, .Call, .Holder, .Aggregated, &v), "a holder's price")
			c.wotan_behavioral_finance_prospect_precomputed_free(grid)
			refused(&ok, c.wotan_behavioral_finance_hong_stein_equilibrium(3, 2, 1, 1, 0, &v), "step 0")
			out3: [3]f64
			inf := [3]f64{1, math.inf_f64(1), 2}
			refused(&ok, c.wotan_behavioral_finance_salience_weights(&inf[0], 3, &t3[0], 3, &out3[0], 3, 0.1, 0.7), "an infinite return")
			check(&ok, c.wotan_behavioral_finance_lag_series(&t3[0], 3, min(i64), &w), "a lag of min(i64)")
			step(&ok, w != nil && math.is_nan(w.data[0]) && math.is_nan(w.data[2]), "values out of range are NaN")
			c.wotan_array_f64_free(w)
		}
		expect(&passed, &total, ok, "the rest of finance from C: the six calibrations of a stochastic discount factor (one period and by expiry) and the charts of the two-factor one are the library's, as are payoffs, bonds and COS prices from C callbacks, constrained portfolios for a C objective, differentiable Black-Scholes and Hull-White prices with their gradients, portfolio metrics, the efficient frontier, factor rotation, scores and covariances, swaps with fixings, a CDS index, a convertible with calls and dividends, EVT levels, the segments of a rolling GARCH fit and a portfolio's value inside a backtest; missing columns, singular matrices and mismatched sizes are refused")
	}

	// 43. analytics with arguments no series supports, found by calling every
	// function with random arguments: sizes that would exhaust the memory or
	// overflow, missing columns and dimensions that do not match are refused,
	// the nearest sensible calls work, and series without noise are answered
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		refused :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Invalid_Argument {
				fmt.println("  accepted:", what)
				ok^ = false
			}
		}
		BIG :: i64(1) << 62
		N :: 48
		y, flat, x2: [N]f64
		for i in 0 ..< N {
			y[i] = 10 + 0.2 * f64(i) + 3 * math.sin(f64(i) * math.PI / 2) + math.cos(f64(i) * 7.1)
			flat[i] = 5
			x2[i] = math.sin(f64(i))
		}
		a1 := [1]f64{0.5}
		arr, arr2: ^c.Array_F64

		// lags, steps and differences: huge ones are refused, those past the end are not
		refused(&ok, c.wotan_analytics_acf(&y[0], N, BIG, &arr), "acf lag")
		refused(&ok, c.wotan_analytics_pacf(&y[0], N, 1 << 15, &arr), "pacf lag")
		check(&ok, c.wotan_analytics_acf(&y[0], N, 5, &arr), "acf")
		step(&ok, arr != nil && len(arr.data) == 6, "acf length")
		c.wotan_array_f64_free(arr)
		refused(&ok, c.wotan_analytics_inverse_difference(&y[0], N, &y[0], 1, BIG, &arr), "inverse_difference")
		refused(&ok, c.wotan_analytics_seasonal_difference_with_history(&y[0], N, 1 << 40, 1 << 40, &arr, &arr2), "seasonal difference")
		refused(&ok, c.wotan_analytics_seasonal_difference_with_history(&y[0], N, -1, 4, &arr, &arr2), "negative D")
		check(&ok, c.wotan_analytics_seasonal_difference_with_history(&y[0], N, 1, 4, &arr, &arr2), "seasonal difference")
		step(&ok, arr.data[0] == y[4] - y[0] && len(arr.data) == N - 4, "seasonal difference")
		c.wotan_array_f64_free(arr)
		c.wotan_array_f64_free(arr2)
		refused(&ok, c.wotan_analytics_simulate_arima_pdq(&a1[0], 1, 0, &a1[0], 1, 1, BIG, &arr), "simulated length")
		refused(&ok, c.wotan_analytics_simulate_arima_pdq(&a1[0], 1, -1, &a1[0], 1, 1, 10, &arr), "negative d")
		check(&ok, c.wotan_analytics_simulate_arima_pdq(&a1[0], 1, 1, &a1[0], 1, 1, 10, &arr), "simulate")
		c.wotan_array_f64_free(arr)
		pp: c.Analytics_PPResult
		check(&ok, c.wotan_analytics_phillips_perron_test(&y[0], N, 1 << 40, .Constant, .Tau, &pp), "many lags")
		kp: [6]f64
		check(&ok, c.wotan_analytics_kpss_test(&y[0], N, .Level, BIG, &kp[0], &kp[1], &kp[2], &kp[3], &kp[4], &kp[5]), "kpss with many lags")

		// ARIMA family
		fit: ^c.Analytics_ArimaFitResult
		refused(&ok, c.wotan_analytics_arima_fit(&y[0], N, 2001, 0, 0, &fit), "arima p")
		refused(&ok, c.wotan_analytics_arima_fit(&y[0], N, -1, 0, 0, &fit), "arima p < 0")
		auto: ^c.Analytics_ArimaAutoResult
		refused(&ok, c.wotan_analytics_arima_auto(&y[0], N, 1, BIG, 1, "aic", &auto), "arima_auto d")
		sfit: ^c.Analytics_SarimaFitResult
		refused(&ok, c.wotan_analytics_sarima_fit(&y[0], N, 1, 0, 0, 1, 0, 0, BIG, &sfit), "season")
		sfc: ^c.Analytics_SarimaForecastResult
		refused(&ok, c.wotan_analytics_sarima_forecast(&y[0], N, &a1[0], 1, nil, 0, nil, 0, nil, 0, 0, 0, 4, BIG, 1, 0.05, &sfc), "forecast steps")
		refused(&ok, c.wotan_analytics_sarima_forecast(&y[0], N, &a1[0], 1, nil, 0, &a1[0], 1, nil, 0, 0, 0, 2000, 3, 1, 0.05, &sfc), "2001 states")
		check(&ok, c.wotan_analytics_sarima_forecast(&y[0], N, &a1[0], 1, nil, 0, &a1[0], 1, nil, 0, 0, 1, 4, 3, 1, 0.05, &sfc), "sarima_forecast")
		c.wotan_analytics_sarimaforecastresult_free(sfc)
		check(&ok, c.wotan_analytics_arima_fit(&flat[0], N, 1, 0, 1, &fit), "constant series")
		step(&ok, c.wotan_analytics_arimafitresult_get_converged(fit) == 0 && math.is_nan(c.wotan_analytics_arimafitresult_get_loglik(fit)), "constant arima")
		df: ^c.Core_Dataframe
		refused(&ok, c.wotan_analytics_df_residuals(&y[0], N, fit, 1, -1, 1, &df), "residuals with d < 0")
		c.wotan_analytics_arimafitresult_free(fit)
		check(&ok, c.wotan_analytics_sarima_fit(&flat[0], N, 1, 0, 0, 1, 1, 0, 4, &sfit), "constant sarima")
		step(&ok, c.wotan_analytics_sarimafitresult_get_converged(sfit) == 0 && math.is_nan(c.wotan_analytics_sarimafitresult_get_loglik(sfit)), "constant sarima")
		c.wotan_analytics_sarimafitresult_free(sfit)
		xfit: ^c.Analytics_ArimaxFitResult
		fc: ^c.Analytics_ArimaForecastResult
		refused(&ok, c.wotan_analytics_arimax_fit(&y[0], N, &x2[0], N, 1, BIG, 0, 0, &xfit), "arimax p")
		check(&ok, c.wotan_analytics_arimax_fit(&x2[0], N, &x2[0], N, 1, 1, 0, 0, &xfit), "explained series")
		nb: i64
		step(&ok, c.wotan_analytics_arimaxfitresult_get_converged(xfit) == 0 && abs(c.wotan_analytics_arimaxfitresult_get_beta(xfit, &nb)[0] - 1) < 1e-12, "explained series")
		refused(&ok, c.wotan_analytics_arimax_forecast(&x2[0], N, &x2[0], N, 1, xfit, 0, &x2[0], 2, 2, 0.05, &fc), "columns of X_future")
		refused(&ok, c.wotan_analytics_arimax_forecast(&x2[0], N, &x2[0], N - 1, 1, xfit, 0, &x2[0], 2, 1, 0.05, &fc), "rows of X")
		refused(&ok, c.wotan_analytics_arimax_forecast(&x2[0], N, &x2[0], N, 1, xfit, -1, &x2[0], 2, 1, 0.05, &fc), "d of the forecast")
		check(&ok, c.wotan_analytics_arimax_forecast(&x2[0], N, &x2[0], N, 1, xfit, 0, &x2[0], 2, 1, 0.05, &fc), "arimax_forecast")
		c.wotan_analytics_arimaforecastresult_free(fc)
		c.wotan_analytics_arimaxfitresult_free(xfit)

		// Holt-Winters and the decompositions
		hw: ^c.Analytics_HoltWintersResult
		par: c.Analytics_HoltWintersParams
		c.wotan_analytics_holtwintersparams_init(&par)
		par.alpha, par.gamma, par.level0 = 0.3, 0.1, 10
		s0 := [4]f64{0, 3, 0, -3}
		par.season0, par.season0_len = &s0[0], 3
		refused(&ok, c.wotan_analytics_holt_winters_filter(&y[0], N, .None, 0, .Additive, 4, &par, &hw), "short season0")
		par.season0_len = 4
		check(&ok, c.wotan_analytics_holt_winters_filter(&y[0], N, .None, 0, .Additive, 4, &par, &hw), "filter")
		refused(&ok, c.wotan_analytics_holt_winters_forecast(hw, BIG, &arr), "horizon")
		check(&ok, c.wotan_analytics_holt_winters_forecast(hw, 3, &arr), "forecast")
		c.wotan_array_f64_free(arr)
		c.wotan_analytics_holtwintersresult_free(hw)
		refused(&ok, c.wotan_analytics_holt_winters_fit(&y[0], N, .None, 0, .Additive, BIG, &hw), "period * 2 overflows")
		check(&ok, c.wotan_analytics_holt_winters_fit(&flat[0], N, .Additive, 0, .Multiplicative, 4, &hw), "constant Holt-Winters")
		step(&ok, c.wotan_analytics_holtwintersresult_get_sse(hw) < 1e-20, "constant Holt-Winters")
		c.wotan_analytics_holtwintersresult_free(hw)
		dec: ^c.Analytics_DecomposeResult
		refused(&ok, c.wotan_analytics_stl_decompose(&y[0], N, BIG, 7, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, &dec), "STL period")
		refused(&ok, c.wotan_analytics_stl_decompose(&y[0], N, 4, 7, 0, 0, 1, 1, 1, 0, 0, 0, 0, BIG, 0, 0, &dec), "STL iterations")
		check(&ok, c.wotan_analytics_stl_decompose(&y[0], N, 4, 7, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, &dec), "STL")
		c.wotan_analytics_decomposeresult_free(dec)
		refused(&ok, c.wotan_analytics_hp_filter(&y[0], N, math.nan_f64(), &arr, &arr2), "hp_filter lambda")

		// matrices, VAR, cointegration, GARCH
		refused(&ok, c.wotan_analytics_matrix_inverse(&y[0], 4, 1 << 32, &arr), "k * k overflows")
		refused(&ok, c.wotan_analytics_matrix_inverse(&y[0], 4, 3, &arr), "k * k values")
		check(&ok, c.wotan_analytics_matrix_inverse(&a1[0], 1, 1, &arr), "inverse")
		step(&ok, arr.data[0] == 2, "inverse")
		c.wotan_array_f64_free(arr)
		r1, r2 := [2]f64{1, 0.5}, [2]f64{0.5, 1}
		rows := [2][^]f64{&r1[0], &r2[0]}
		lens := [2]i64{2, 1}
		pca: ^c.Analytics_PCAResult
		refused(&ok, c.wotan_analytics_pca_from_cov(&rows[0], &lens[0], 2, &pca), "uneven covariance")
		lens[1] = 2
		check(&ok, c.wotan_analytics_pca_from_cov(&rows[0], &lens[0], 2, &pca), "pca_from_cov")
		c.wotan_analytics_pcaresult_free(pca)
		Y: [2 * N]f64
		for i in 0 ..< N {Y[2 * i], Y[2 * i + 1] = y[i], x2[i] + math.cos(f64(i) * 2.9)}
		vr: ^c.Analytics_VARResult
		vf: ^c.Matrix_F64
		vc: c.Analytics_VARCausalityResult
		check(&ok, c.wotan_analytics_var_fit(&Y[0], N, 2, 1, &vr), "var_fit")
		refused(&ok, c.wotan_analytics_var_forecast(vr, BIG, &vf), "VAR steps")
		check(&ok, c.wotan_analytics_var_forecast(vr, 3, &vf), "var_forecast")
		c.wotan_matrix_f64_free(vf)
		id := [3]i64{0, 1, 2}
		twice := [2]i64{1, 1}
		refused(&ok, c.wotan_analytics_var_test_causality(vr, &id[0], 1, &id[2], 1, .F, &vc), "variable 2 of 2")
		refused(&ok, c.wotan_analytics_var_test_causality(vr, &id[0], 0, &id[1], 1, .F, &vc), "no variable")
		refused(&ok, c.wotan_analytics_var_test_causality(vr, &id[0], 1, &twice[0], 2, .F, &vc), "a variable twice")
		check(&ok, c.wotan_analytics_var_test_causality(vr, &id[0], 1, &id[1], 1, .F, &vc), "causality")
		c.wotan_analytics_varresult_free(vr)
		many: [12][^]f64
		manyn: [12]i64
		for i in 0 ..< 12 {many[i], manyn[i] = &x2[0], N}
		eg: ^c.Analytics_EngleGrangerResult
		refused(&ok, c.wotan_analytics_engle_granger(&y[0], N, &many[0], &manyn[0], 12, .Constant, 1, &eg), "13 series")
		check(&ok, c.wotan_analytics_engle_granger(&y[0], N, &many[0], &manyn[0], 1, .Constant, 1, &eg), "engle_granger")
		c.wotan_analytics_englegrangerresult_free(eg)
		g: ^c.Analytics_GARCH_Result
		gf: c.Analytics_GARCH_Forecast_Result
		refused(&ok, c.wotan_analytics_garch_fit(&x2[0], N, .GARCH, 1, 1, BIG, 1e-6, 0, &g), "max_iter")
		check(&ok, c.wotan_analytics_garch_fit(&x2[0], N, .GARCH, 1, 1, 200, 1e-6, 0, &g), "garch_fit")
		refused(&ok, c.wotan_analytics_garch_forecast(g, &Y[0], 2 * N, 3, &gf), "more residuals than the fit had")
		refused(&ok, c.wotan_analytics_garch_forecast(g, &x2[0], N, BIG, &gf), "garch horizon")
		c.wotan_analytics_garch_result_free(g)

		// columns
		check(&ok, c.wotan_core_dataframe_new(&df), "frame")
		check(&ok, c.wotan_core_dataframe_add_f64(df, "y", &y[0], N), "column")
		vol: ^c.Analytics_VolatilityModel
		refused(&ok, c.wotan_analytics_df_acf(df, "z", 3, &arr), "df_acf column")
		refused(&ok, c.wotan_analytics_create_ewma_volatility(df, "z", 0.1, 1, &vol), "ewma column")
		refused(&ok, c.wotan_analytics_create_ewma_volatility(df, "y", 1.5, 1, &vol), "ewma alpha")
		check(&ok, c.wotan_analytics_create_ewma_volatility(df, "y", 0.1, 1, &vol), "ewma")
		c.wotan_analytics_volatilitymodel_free(vol)
		check(&ok, c.wotan_analytics_df_acf(df, "y", 3, &arr), "df_acf")
		c.wotan_array_f64_free(arr)
		c.wotan_core_dataframe_free(df)
		expect(&passed, &total, ok, "analytics with arguments no series supports: lags, steps, orders, seasons, horizons and iteration counts that would exhaust the memory or overflow, missing columns, uneven or mismatched dimensions, a causality test on a variable twice and 13 cointegrated series are refused, the nearest sensible calls work; ARIMA, SARIMA, ARIMAX and Holt-Winters fits of series without noise return at once")
	}

	// 44. machine learning with arguments no data supports, found by calling
	// every function with random arguments: counts that would never finish or
	// overflow, labels and weights a fit cannot use, missing columns are
	// refused, the nearest sensible calls work, and a pipeline may be changed
	// after a fit or a failed load
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		refused :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Invalid_Argument {
				fmt.println("  accepted:", what)
				ok^ = false
			}
		}
		BIG :: i64(1) << 62
		N :: 24
		X: [2 * N]f64
		y01, y11, yr, wt, ynan: [N]f64
		for i in 0 ..< N {
			X[2 * i], X[2 * i + 1] = math.sin(f64(i) * 1.3), math.cos(f64(i) * 0.7)
			y01[i] = 1 if X[2 * i] > 0 else 0
			y11[i] = 2 * y01[i] - 1
			yr[i] = X[2 * i] + 0.5 * X[2 * i + 1] + 0.1 * math.cos(f64(i) * 5)
			wt[i], ynan[i] = 1, y01[i]
		}
		ynan[3] = math.nan_f64()
		ia, ib: ^c.Array_I64
		arr: ^c.Array_F64
		mat: ^c.Matrix_F64
		cnt: i64
		f: f64

		// counting and splitting
		check(&ok, c.wotan_ml_binomial(BIG, BIG / 2, &cnt), "binomial")
		step(&ok, cnt == max(i64), "binomial beyond i64")
		check(&ok, c.wotan_ml_binomial(6, 2, &cnt), "binomial")
		step(&ok, cnt == 15, "binomial")
		refused(&ok, c.wotan_ml_cv_block_starts(BIG, BIG, &ia), "2^62 blocks")
		check(&ok, c.wotan_ml_cv_block_starts(BIG, 2, &ia), "two blocks")
		step(&ok, ia.data[1] == BIG / 2, "two blocks")
		c.wotan_array_i64_free(ia)
		refused(&ok, c.wotan_ml_cv_cpcv_paths(60, 30, &ia, &cnt), "C(60, 30) splits")
		refused(&ok, c.wotan_ml_cv_cpcv_paths(1 << 20, 1 << 20 - 1, &ia, &cnt), "2^40 values")
		check(&ok, c.wotan_ml_cv_cpcv_paths(4, 2, &ia, &cnt), "cpcv_paths")
		sp := [2][^]f64{&yr[0], &y01[0]}
		spn := [2]i64{N, N}
		paths := [4]i64{0, 1, 1, 0}
		refused(&ok, c.wotan_ml_cv_cpcv_path(&sp[0], &spn[0], 2, &paths[0], 4, 2, max(i64) / 2, &arr), "path overflows")
		refused(&ok, c.wotan_ml_cv_cpcv_path(&sp[0], &spn[0], 2, &paths[0], 4, 2, 2, &arr), "path 2 of 2")
		check(&ok, c.wotan_ml_cv_cpcv_path(&sp[0], &spn[0], 2, &paths[0], 4, 2, 1, &arr), "path 1")
		step(&ok, arr.data[0] == y01[0] && arr.data[N - 1] == yr[N - 1], "path 1")
		c.wotan_array_f64_free(arr)
		c.wotan_array_i64_free(ia)
		refused(&ok, c.wotan_ml_holdout_split(N, &ynan[0], N, 0.25, 1, 1, &ia, &ib), "NaN class")
		check(&ok, c.wotan_ml_holdout_split(N, &ynan[0], N, 0.25, 0, 1, &ia, &ib), "holdout")
		step(&ok, len(ia.data) == 18 && len(ib.data) == 6, "holdout")
		c.wotan_array_i64_free(ia)
		c.wotan_array_i64_free(ib)
		cv := c.Ml_CV_Splitter{kind = .Time_Series, n_splits = 3, gap = max(i64) - 10, test_size = N}
		fs: ^c.Ml_CV_Fold_Set
		refused(&ok, c.wotan_ml_cv_make_folds(&cv, N, nil, 0, &fs), "gap")
		cv.gap, cv.test_size = 1, 4
		check(&ok, c.wotan_ml_cv_make_folds(&cv, N, nil, 0, &fs), "time series folds")
		c.wotan_ml_cv_fold_set_free(fs)

		// iteration, tree and start counts
		ols: ^c.Ml_OLSResult
		refused(&ok, c.wotan_ml_lasso_fit(&X[0], N, 2, &yr[0], N, 0.1, BIG, 0, &ols), "lasso max_iter")
		refused(&ok, c.wotan_ml_elastic_net_fit(&X[0], N, 2, &yr[0], N, 0.1, 0.5, BIG, 0, &ols), "elastic net max_iter")
		check(&ok, c.wotan_ml_lasso_fit(&X[0], N, 2, &yr[0], N, 0.01, 1 << 24, 1e-6, &ols), "lasso")
		c.wotan_ml_olsresult_free(ols)
		lam := [2]f64{0.1, -1}
		refused(&ok, c.wotan_ml_lasso_cv(&X[0], N, 2, &yr[0], N, &lam[0], 2, 3, 1, 100, 1e-6, &f, &ols, &arr), "lasso_cv lambda < 0")
		refused(&ok, c.wotan_ml_lasso_cv(&X[0], N, 2, &yr[0], N, &lam[0], 1, 3, 1, BIG, 1e-6, &f, &ols, &arr), "lasso_cv max_iter")
		refused(&ok, c.wotan_ml_ridge_cv(&X[0], N, 2, &yr[0], N, &lam[0], 2, 3, 1, .Cholesky, &f, &ols, &arr), "ridge_cv lambda < 0")
		check(&ok, c.wotan_ml_ridge_cv(&X[0], N, 2, &yr[0], N, &lam[0], 1, 3, 1, .Cholesky, &f, &ols, &arr), "ridge_cv")
		c.wotan_ml_olsresult_free(ols)
		c.wotan_array_f64_free(arr)
		lr: ^c.Ml_LogisticRegression
		refused(&ok, c.wotan_ml_logistic_fit(&X[0], N, 2, &y01[0], N, 1, BIG, 1e-6, 0.1, 1, .LBFGS, .None, nil, 0, &lr), "logistic max_iter")
		ls: ^c.Ml_LinearSVM
		refused(&ok, c.wotan_ml_svm_fit_linear(&X[0], N, 2, &y11[0], N, 1, BIG, 1e-3, 0.1, 1, .SGD, .None, nil, 0, &ls), "svm max_iter")
		check(&ok, c.wotan_ml_svm_fit_linear(&X[0], N, 2, &y11[0], N, 1, min(i64), 1e-3, 0.1, 1, .SGD, .None, nil, 0, &ls), "svm without a limit")
		c.wotan_ml_linearsvm_free(ls)
		ks: ^c.Ml_KernelSVM
		refused(&ok, c.wotan_ml_kernel_svm_fit(&X[0], N, 2, &y11[0], N, 1, .RBF, 0.5, 3, 0, BIG, 1e-3, 0.1, .SGD, .None, nil, 0, &ks), "kernel svm max_iter")
		sv: ^c.Ml_SupportVectorRegression
		refused(&ok, c.wotan_ml_svr_fit(&X[0], N, 2, &yr[0], N, 1, 0.1, .RBF, 0.5, 3, 0, BIG, 1e-3, 0.1, .SGD, nil, 0, &sv), "svr max_iter")
		ov: ^c.Ml_OvRClassifier
		refused(&ok, c.wotan_ml_ovr_logistic_fit(&X[0], N, 2, &y01[0], N, 1, BIG, 1e-6, 0.1, 1, .LBFGS, .None, &ov), "ovr logistic max_iter")
		refused(&ok, c.wotan_ml_ovr_linear_svm_fit(&X[0], N, 2, &y01[0], N, 1, BIG, 1e-3, 0.1, 1, .SGD, .None, &ov), "ovr svm max_iter")
		refused(&ok, c.wotan_ml_ovr_kernel_svm_fit(&X[0], N, 2, &y01[0], N, 1, .RBF, 0.5, 3, 0, BIG, 1e-3, 0.1, .SGD, .None, &ov), "ovr kernel svm max_iter")
		rf: ^c.Ml_RandomForest
		refused(&ok, c.wotan_ml_rf_fit(&X[0], N, 2, &y01[0], N, BIG, 0, 2, 3, 1, 0, .Gini, .None, nil, 0, &rf), "trees")
		gb: ^c.Ml_GradientBoosting
		refused(&ok, c.wotan_ml_gb_fit(&X[0], N, 2, &yr[0], N, BIG, 0.1, 2, 2, 1, .Squared_Error, 0, 0, 0, 0, nil, 0, &gb), "estimators")
		refused(&ok, c.wotan_ml_gb_fit(&X[0], N, 2, &yr[0], N, 5, 0.1, 2, 2, 1, .Squared_Error, BIG, 0, 0, 0, nil, 0, &gb), "n_iter_no_change")
		for &v, i in wt {v = 1 if i == 0 else 0}
		some_refused := false // the one weighted row lands in the validation rows for some split
		for seed in 1 ..= i64(20) {
			s := c.wotan_ml_gb_fit(&X[0], N, 2, &yr[0], N, 5, 0.1, 2, 2, 0.1, .Squared_Error, 2, 0.4, 0, seed, &wt[0], N, &gb)
			if s == .Ok {c.wotan_ml_gradientboosting_free(gb)} else {some_refused = true; step(&ok, s == .Invalid_Argument, "training rows without weight")}
		}
		step(&ok, some_refused, "training rows without weight")
		km: c.Ml_KMParams
		c.wotan_ml_kmparams_init(&km)
		km.n_clusters, km.n_init = 2, BIG
		kh: ^c.Ml_KMeans
		refused(&ok, c.wotan_ml_km_fit(&X[0], N, 2, &km, &kh), "k-means starts")
		gp: c.Ml_Gmm_Params
		c.wotan_ml_gmm_params_init(&gp)
		gp.n_components, gp.max_iter = 1, BIG
		g: ^c.Ml_Gmm
		refused(&ok, c.wotan_ml_gmm_fit(&X[0], N, 2, &gp, &g), "EM steps")
		gp.max_iter = 10
		check(&ok, c.wotan_ml_gmm_fit(&X[0], N, 2, &gp, &g), "gmm_fit")
		refused(&ok, c.wotan_ml_gmm_sample(g, BIG, &mat, &ia), "samples")
		c.wotan_ml_gmm_free(g)
		mp: c.Ml_MLPParams
		c.wotan_ml_mlpparams_init(&mp)
		layers := [2]i64{4, 1 << 23}
		mp.hidden_layers, mp.hidden_layers_len, mp.max_iter = &layers[0], 2, 2
		net: ^c.Ml_MLP
		refused(&ok, c.wotan_ml_mlp_fit(&X[0], N, 2, &yr[0], N, &mp, &net), "2^25 weights")
		layers[1], mp.max_iter = 3, BIG
		refused(&ok, c.wotan_ml_mlp_fit(&X[0], N, 2, &yr[0], N, &mp, &net), "epochs")
		mp.max_iter, mp.early_stopping, mp.task = 2, 1, .BinaryClassification
		refused(&ok, c.wotan_ml_mlp_fit(&X[0], N, 2, &ynan[0], N, &mp, &net), "NaN class of a network")
		grid := [1]c.Ml_RFParams{{n_trees = BIG, min_samples = 2, max_depth = 2}}
		best: c.Ml_RFParams
		refused(&ok, c.wotan_ml_grid_search_random_forest(&X[0], N, 2, &yr[0], N, 3, &grid[0], 1, &best, &f), "grid of 2^62 trees")
		grid[0].n_trees = 2
		check(&ok, c.wotan_ml_grid_search_random_forest(&X[0], N, 2, &yr[0], N, 3, &grid[0], 1, &best, &f), "grid search")
		ev :: proc "c" (X: [^]f64, rows, cols: i64, y: [^]f64, train: [^]i64, n_train: i64, val: [^]i64, n_val: i64, data: rawptr) -> f64 {return 1}
		sm :: proc "c" (seed: u64, data: rawptr) -> rawptr {return data}
		cand: [1]rawptr
		pick: rawptr
		refused(&ok, c.wotan_ml_grid_search(&X[0], N, 2, &yr[0], N, 3, ev, &cand[0], BIG >> 4, &cnt, &f), "candidates")
		refused(&ok, c.wotan_ml_random_search(&X[0], N, 2, &yr[0], N, 3, ev, BIG, sm, nil, 1, &pick, &f), "draws")

		// columns
		pc: ^c.Ml_PCRegression
		refused(&ok, c.wotan_ml_pcr_fit(&X[0], N, 0, &yr[0], N, 1, 0, &pc), "no column")
		spec: c.Ml_RobustCovSpec
		c.wotan_ml_robustcovspec_init(&spec)
		spec.type = .HC1
		refused(&ok, c.wotan_ml_ols_fit_robust(&X[0], N, 0, &yr[0], N, &spec, .Cholesky, &ols), "no regressor")
		tree: ^c.Ml_DecisionTree
		check(&ok, c.wotan_ml_dt_fit(&X[0], N, 2, &yr[0], N, 2, 2, 0, .MSE, .None, nil, 0, &tree), "dt_fit")
		refused(&ok, c.wotan_ml_tree_feature_importance(tree, -1, &arr), "n_features < 0")
		c.wotan_ml_decisiontree_free(tree)
		df, other: ^c.Core_Dataframe
		c.wotan_core_dataframe_new(&df)
		c.wotan_core_dataframe_new(&other)
		words: [N]cstring
		for &v, i in words {v = "a" if i % 2 == 0 else "b"}
		nums: [N]i64
		c.wotan_core_dataframe_add_f64(df, "y", &yr[0], N)
		c.wotan_core_dataframe_add_f64(df, "x", &y01[0], N)
		c.wotan_core_dataframe_add_string(df, "s", &words[0], N)
		c.wotan_core_dataframe_add_f64(other, "x", &y01[0], N)
		c.wotan_core_dataframe_add_i64(other, "s", &nums[0], N)
		names := [2]cstring{"x", "s"}
		refused(&ok, c.wotan_ml_ols_from_df(df, "y", &names[0], 2, 1, .Cholesky, &ols), "text regressor")
		refused(&ok, c.wotan_ml_ols_from_df(df, "z", &names[0], 1, 1, .Cholesky, &ols), "no such column")
		check(&ok, c.wotan_ml_ols_from_df(df, "y", &names[0], 1, 1, .Cholesky, &ols), "ols_from_df")
		c.wotan_ml_olsresult_free(ols)
		ds: ^c.Ml_MLDataset
		good: i32
		check(&ok, c.wotan_ml_prepare_dataset(df, "y", &ds, &good), "prepare_dataset")
		check(&ok, c.wotan_ml_transform_dataset(other, ds, "", &mat, &arr, &good), "transform_dataset")
		step(&ok, good == 0, "a text feature that became numbers")
		c.wotan_matrix_f64_free(mat)
		c.wotan_array_f64_free(arr)
		c.wotan_ml_mldataset_free(ds)
		c.wotan_core_dataframe_free(df)
		c.wotan_core_dataframe_free(other)

		// pipelines
		pipe: ^c.Ml_Pipeline
		check(&ok, c.wotan_ml_pipeline_load("demo_files/no_such_pipeline.bin", &pipe, &good), "pipeline_load")
		step(&ok, good == 0, "no such file")
		c.wotan_ml_pipeline_add_minmax_scaler(pipe)
		c.wotan_ml_pipeline_set_logistic(pipe, 1, BIG, 1e-6, 0.1, 1, .LBFGS, .None)
		refused(&ok, c.wotan_ml_pipeline_fit(pipe, &X[0], N, 2, &y01[0], N, nil, 0), "pipeline max_iter")
		c.wotan_ml_pipeline_set_logistic(pipe, 1, 50, 1e-6, 0.1, 1, .LBFGS, .None)
		check(&ok, c.wotan_ml_pipeline_fit(pipe, &X[0], N, 2, &y01[0], N, nil, 0), "fit after a failed load")
		c.wotan_ml_pipeline_add_standard_scaler(pipe)
		refused(&ok, c.wotan_ml_pipeline_predict(pipe, &X[0], N, 2, &arr), "a scaler added after the fit")
		check(&ok, c.wotan_ml_pipeline_fit(pipe, &X[0], N, 2, &y01[0], N, nil, 0), "fit again")
		mp.early_stopping, mp.task = 0, .Regression
		layers = {4, 3}
		check(&ok, c.wotan_ml_pipeline_set_mlp(pipe, &mp), "set_mlp")
		refused(&ok, c.wotan_ml_pipeline_predict(pipe, &X[0], N, 2, &arr), "a model set after the fit")
		layers = {-1, -1} // the pipeline has its own copy
		check(&ok, c.wotan_ml_pipeline_fit(pipe, &X[0], N, 2, &yr[0], N, nil, 0), "fit the network")
		check(&ok, c.wotan_ml_pipeline_predict(pipe, &X[0], N, 2, &arr), "predict")
		c.wotan_array_f64_free(arr)
		c.wotan_ml_pipeline_free(pipe)
		expect(&passed, &total, ok, "machine learning with arguments no data supports: split, tree, start, sample and iteration counts that would never finish or overflow, negative penalties, NaN classes of a stratified split, training rows without weight, missing or text columns are refused, the nearest sensible calls work; a pipeline may change after a fit or a failed load, and owns its hidden layers")
	}

	// 45. financial machine learning with arguments no model supports, found by
	// calling every function with random arguments: networks too large to
	// allocate, label spans outside the bars, data a fit cannot use, missing
	// columns and counts that would never finish are refused, and the nearest
	// sensible calls work
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		refused :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Invalid_Argument {
				fmt.println("  accepted:", what)
				ok^ = false
			}
		}
		BIG :: i64(1) << 50
		HALF :: i64(1) << 27 // two of them exceed 2^28 in a pair, not alone
		N :: 40
		X: [3 * N]f64
		y, px, vol: [N]f64
		times: [N]i64
		for i in 0 ..< N {
			for j in 0 ..< 3 {X[3 * i + j] = math.sin(f64(i) * (1.3 + 0.9 * f64(j)) + f64(j))}
			times[i] = i64(i / 8) // 5 dates of 8 rows
			y[i] = 0.02 * (X[3 * i] * (1 + 0.5 * math.cos(f64(times[i]))) + 0.3 * X[3 * i + 1] * math.sin(f64(times[i]) * 2)) + 0.001 * math.cos(f64(i) * 7)
			px[i], vol[i] = 100 + 3 * math.sin(f64(i) * 0.7), 1000
		}
		arr, arr2: ^c.Array_F64
		f, f2: f64
		flag: i32

		// the sizes of networks
		{
			net: ^c.Ml_Finance_CQLNetwork
			refused(&ok, c.wotan_ml_finance_cql_network_new(4, 3, BIG, 0.9, 1, 0.1, &net), "cql hidden_dim")
			refused(&ok, c.wotan_ml_finance_cql_network_new(0, 3, 4, 0.9, 1, 0.1, &net), "cql state_dim")
			bsde: ^c.Ml_Finance_DeepBSDEModel
			refused(&ok, c.wotan_ml_finance_deep_bsde_model_new(1, BIG, 1, 10, 4, 1, &bsde), "bsde d")
			refused(&ok, c.wotan_ml_finance_deep_bsde_model_new(1, 2, 1, 10, 4, BIG, &bsde), "bsde num_layers")
			refused(&ok, c.wotan_ml_finance_deep_bsde_model_new(1, 2, 1, 10, 0, 1, &bsde), "bsde hidden_size")
			hedger: ^c.Ml_Finance_DeepHedger
			refused(&ok, c.wotan_ml_finance_deep_hedger_new(BIG, 4, 1, .Variance, 0.1, 0, 1, &hedger), "hedger state_size")
			refused(&ok, c.wotan_ml_finance_deep_hedger_new(2, 4, 1025, .Variance, 0.1, 0, 1, &hedger), "hedger layers")
			cal: ^c.Ml_Finance_DeepHestonCalibrator
			refused(&ok, c.wotan_ml_finance_deep_heston_calibrator_new(BIG, &cal), "heston hidden_dim")
			refused(&ok, c.wotan_ml_finance_deep_heston_calibrator_new(0, &cal), "heston hidden_dim 0")
			inc: ^c.Ml_Finance_InceptionBlock
			refused(&ok, c.wotan_ml_finance_inception_block_new(BIG, 4, &inc), "inception channels")
			refused(&ok, c.wotan_ml_finance_inception_block_new(2, 0, &inc), "inception out_channels")
			nb: ^c.Ml_Finance_NBeats
			refused(&ok, c.wotan_ml_finance_nbeats_new(BIG, 2, 0, 1, 1, 4, 4, 2, 1, 0, &nb), "nbeats input_size")
			refused(&ok, c.wotan_ml_finance_nbeats_new(4, 2, 0, BIG, 1, 4, 4, 2, 1, 0, &nb), "nbeats blocks")
			refused(&ok, c.wotan_ml_finance_nbeats_new(4, 2, 1, 1, 1, 4, 4, BIG, 1, 0, &nb), "nbeats degree")
			refused(&ok, c.wotan_ml_finance_nbeats_new(4, 2, 1, 1, 1, 4, 4, 2, BIG, 0, &nb), "nbeats harmonics")
			refused(&ok, c.wotan_ml_finance_nbeats_new(4, 2, 0, 1 << 62, 4, 4, 4, 2, 1, 0, &nb), "nbeats blocks * layers overflows")
			refused(&ok, c.wotan_ml_finance_nbeats_new(4, 4, 1, 1, 1, 4, 4, 2, 1 << 62, 0, &nb), "nbeats harmonics * horizon overflows")
			sdf: ^c.Ml_Finance_NeuralSDF
			refused(&ok, c.wotan_ml_finance_neural_sdf_new(2, BIG, 1, 1, 0.01, 1, &sdf), "sdf hidden_size")
			ppo: ^c.Ml_Finance_PPOAgent
			refused(&ok, c.wotan_ml_finance_new_ppo_agent(HALF, 2, 4, 0.99, 0.95, 0.2, 0.5, 0.01, 1e-3, &ppo), "ppo obs_dim")
			tg: ^c.Ml_Finance_TimeGAN
			refused(&ok, c.wotan_ml_finance_new_timegan(4, 2, 2, BIG, 1e-3, &tg), "timegan hidden_dim")
			pt: ^c.Ml_Finance_PatchTST
			refused(&ok, c.wotan_ml_finance_patchtst_new(HALF, 2, 2, 1, 4, 2, 4, 1, 1, 0, &pt), "patchtst input_size")
			refused(&ok, c.wotan_ml_finance_patchtst_new(8, 2, 2, 1, 4, 2, 4, BIG, 1, 0, &pt), "patchtst layers")
			sa: ^c.Ml_Finance_SentimentAnalyzer
			refused(&ok, c.wotan_ml_finance_sentiment_analyzer_new(20, 4, 3, 4, 1, 5, &sa), "sentiment heads")
			refused(&ok, c.wotan_ml_finance_sentiment_analyzer_new(20, 4, 2, 4, BIG, 5, &sa), "sentiment layers")
			tf: ^c.Ml_Finance_TokenForecaster
			refused(&ok, c.wotan_ml_finance_token_forecaster_new(4, 2, 16, -1, 1, 4, 2, 4, BIG, 0, &tf), "token forecaster layers")
			vf: ^c.Ml_Finance_VolatilityForecaster
			refused(&ok, c.wotan_ml_finance_volatility_forecaster_new(4, BIG, &vf), "volatility hidden_size")
			hm: ^c.Ml_Finance_HMM
			refused(&ok, c.wotan_ml_finance_hmm_new(-1, &hm), "hmm states")
			refused(&ok, c.wotan_ml_finance_hmm_new(BIG, &hm), "hmm states")
			check(&ok, c.wotan_ml_finance_hmm_new(2, &hm), "hmm")
			check(&ok, c.wotan_ml_finance_hmm_init_simple(hm, &y[0], N), "hmm init")
			refused(&ok, c.wotan_ml_finance_hmm_fit(hm, &y[0], N, BIG, 0, &f, &flag), "hmm max_iter")
			check(&ok, c.wotan_ml_finance_hmm_fit(hm, &y[0], N, 5, 1e-4, &f, &flag), "hmm fit")
			c.wotan_ml_finance_hmm_free(hm)
			os_: ^c.Ml_Finance_OrchestratorState
			refused(&ok, c.wotan_ml_finance_orchestrator_init(-1, &os_), "orchestrator assets")
			buf: ^c.Ml_Finance_RolloutBuffer
			refused(&ok, c.wotan_ml_finance_new_rollout_buffer(BIG, &buf), "buffer capacity")
			env: ^c.Ml_Finance_MultiAssetEnv
			wts := [1]f64{1}
			act := c.Ml_Finance_ActionDef{struct_size = size_of(c.Ml_Finance_ActionDef), weights = &wts[0], weights_len = 1}
			refused(&ok, c.wotan_ml_finance_new_multi_asset_env(&px[0], N, &vol[0], N, nil, 0, 1, BIG, 4, &act, 1, 0.001, 2, 0.1, &env), "env indicators")
			rf: ^c.Ml_Finance_Importance_Model
			refused(&ok, c.wotan_ml_finance_rf_importance_model(BIG, 2, 2, 4, 1, 0, .Gini, .None, &rf), "rf trees")
			traj: ^c.Ml_Finance_AlmgrenChrissTrajectory
			refused(&ok, c.wotan_ml_finance_almgren_chriss_solve(1000, max(i64), 1, 0.3, 0.1, 0.01, 1e-3, &traj), "execution steps")
			refused(&ok, c.wotan_ml_finance_compute_lob_microstructure(&px[0], N, BIG, 0, 2, &arr), "lob windows")
		}

		// CQL networks of other sizes
		{
			a, b: ^c.Ml_Finance_CQLNetwork
			check(&ok, c.wotan_ml_finance_cql_network_new(4, 3, 5, 0.9, 1, 0.1, &a), "cql")
			check(&ok, c.wotan_ml_finance_cql_network_new(2, 3, 5, 0.9, 1, 0.1, &b), "cql")
			defer {c.wotan_ml_finance_cqlnetwork_free(a); c.wotan_ml_finance_cqlnetwork_free(b)}
			counts: [3]i64
			action: i64
			refused(&ok, c.wotan_ml_finance_cql_network_copy(a, b), "copy to another size")
			refused(&ok, c.wotan_ml_finance_cql_soft_update(a, b, 0.5), "soft update of another size")
			check(&ok, c.wotan_ml_finance_cql_soft_update(a, a, 0.5), "soft update")
			refused(&ok, c.wotan_ml_finance_cql_backtest(b, &px[0], N, 0, &f, &counts[0]), "backtest of 2 states")
			check(&ok, c.wotan_ml_finance_cql_backtest(a, &px[0], N, 0, &f, &counts[0]), "backtest")
			step(&ok, counts[0] + counts[1] + counts[2] == N - 4, "backtest")
			refused(&ok, c.wotan_ml_finance_cql_greedy_action(a, &px[0], 3, &action), "3 of 4 states")
			check(&ok, c.wotan_ml_finance_cql_greedy_action(a, &px[0], 4, &action), "greedy action")
			refused(&ok, c.wotan_ml_finance_generate_ar1_closes(BIG, 0.1, &arr), "ar1 closes")
		}

		// labels and fractional differencing
		{
			lab := [2]c.Ml_Finance_TripleBarrierLabel{{start = 2, end = 5}, {start = 4, end = N - 1}}
			conc: [N]i64
			for &v in conc {v = 1}
			refused(&ok, c.wotan_ml_finance_average_uniqueness(&lab[0], 2, &conc[0], N - 1, &arr), "concurrency")
			check(&ok, c.wotan_ml_finance_average_uniqueness(&lab[0], 2, &conc[0], N, &arr), "uniqueness")
			step(&ok, arr.data[0] == 1, "uniqueness")
			c.wotan_array_f64_free(arr)
			refused(&ok, c.wotan_ml_finance_return_attribution_weights(&px[0], N - 1, &lab[0], 2, &conc[0], N, &arr), "close")
			check(&ok, c.wotan_ml_finance_return_attribution_weights(&px[0], N, &lab[0], 2, &conc[0], N, &arr), "attribution")
			c.wotan_array_f64_free(arr)
			refused(&ok, c.wotan_ml_finance_sequential_bootstrap_probabilities(&lab[0], 2, &conc[0], N - 1, &arr), "drawn_count")
			check(&ok, c.wotan_ml_finance_sequential_bootstrap_probabilities(&lab[0], 2, &conc[0], N, &arr), "probabilities")
			c.wotan_array_f64_free(arr)
			ev := [1]i64{3}
			labels: ^c.Ml_Finance_TripleBarrierLabel_Array
			check(&ok, c.wotan_ml_finance_triple_barrier_labels(&px[0], N, &ev[0], 1, &vol[0], N, 1, 1, max(i64), 0, 0, nil, 0, &labels), "max_holding")
			one: c.Ml_Finance_TripleBarrierLabel
			check(&ok, c.wotan_ml_finance_triplebarrierlabel_array_get(labels, 0, &one), "label")
			step(&ok, one.end == N - 1, "max_holding beyond the data")
			c.wotan_ml_finance_triplebarrierlabel_array_free(labels)
			fd: c.Ml_Finance_FracDiffResult
			refused(&ok, c.wotan_ml_finance_frac_diff_min_d(&px[0], N, 0.1, 1, 0, 0.05, 1, &fd), "threshold 0")
			refused(&ok, c.wotan_ml_finance_frac_diff_min_d(&px[0], N, 0, 1, 0.01, 0.05, 1, &fd), "step 0")
			refused(&ok, c.wotan_ml_finance_frac_diff_min_d(&px[0], N, 1e-9, 1, 0.01, 0.05, 1, &fd), "10^9 steps")
			check(&ok, c.wotan_ml_finance_frac_diff_min_d(&px[0], N, 0.5, 1, 0.01, 0.05, 1, &fd), "min_d")
			mx, my: ^c.Matrix_F64
			refused(&ok, c.wotan_ml_finance_forecast_windows(&px[0], N, max(i64) - 2, max(i64) - 2, &mx, &my), "windows")
			check(&ok, c.wotan_ml_finance_forecast_windows(&px[0], N, 4, 2, &mx, &my), "windows")
			step(&ok, mx.value.rows == N - 5, "windows")
			c.wotan_matrix_f64_free(mx)
			c.wotan_matrix_f64_free(my)
		}

		// IPCA and the conditional autoencoder
		{
			m, m2: ^c.Ml_Finance_IPCA
			p, p0: ^c.Ml_Finance_IPCAPortfolios
			refused(&ok, c.wotan_ml_finance_ipca_fit(&X[0], N, 3, nil, 0, &times[0], N, 1, 0, 100, 1e-6, &m), "ipca without y")
			refused(&ok, c.wotan_ml_finance_ipca_fit(&X[0], N, 3, &y[0], N, &times[0], N, max(i64), 1, 100, 1e-6, &m), "ipca factors")
			refused(&ok, c.wotan_ml_finance_ipca_fit(&X[0], N, 3, &y[0], N, &times[0], N, 1, 0, BIG, 1e-6, &m), "ipca max_iter")
			check(&ok, c.wotan_ml_finance_ipca_fit(&X[0], N, 3, &y[0], N, &times[0], N, 1, 0, 500, 1e-6, &m), "ipca")
			step(&ok, c.wotan_ml_finance_ipca_get_converged(m) == 1, "ipca converged")
			check(&ok, c.wotan_ml_finance_ipca_portfolios(&X[0], N, 3, nil, 0, &times[0], N, &p0), "portfolios without y")
			refused(&ok, c.wotan_ml_finance_ipca_portfolios(&X[0], 0, 3, nil, 0, nil, 0, &p), "no rows")
			refused(&ok, c.wotan_ml_finance_ipca_fit_portfolios(p0, 1, 0, 100, 1e-6, &m2), "fit without returns")
			check(&ok, c.wotan_ml_finance_ipca_portfolios(&X[0], N, 3, &y[0], N, &times[0], N, &p), "portfolios")
			refused(&ok, c.wotan_ml_finance_ipca_fit_portfolios(p, max(i64), 1, 100, 1e-6, &m2), "factors")
			refused(&ok, c.wotan_ml_finance_ipca_fit_portfolios(p, 1, 0, BIG, 1e-6, &m2), "max_iter")
			c.wotan_ml_finance_ipcaportfolios_free(p0)
			c.wotan_ml_finance_ipcaportfolios_free(p)
			late := times
			late[N - 1] = 5 // the fit has dates 0 ..< 5
			refused(&ok, c.wotan_ml_finance_ipca_predict(m, &X[0], N, 3, &late[0], N, 0, &arr), "a date after the fit")
			check(&ok, c.wotan_ml_finance_ipca_predict(m, &X[0], N, 3, &late[0], N, 1, &arr), "mean factor")
			c.wotan_array_f64_free(arr)
			refused(&ok, c.wotan_ml_finance_ipca_predict(m, &X[0], N, 2, &times[0], N, 0, &arr), "2 of 3 characteristics")
			refused(&ok, c.wotan_ml_finance_ipca_r2(m, &X[0], N, 3, &y[0], N, &late[0], N, &f, &f2), "a date after the fit")
			check(&ok, c.wotan_ml_finance_ipca_r2(m, &X[0], N, 3, &y[0], N, &times[0], N, &f, &f2), "r2")
			step(&ok, f > 0.5 && f <= 1, "r2")
			refused(&ok, c.wotan_ml_finance_ipca_r2_out_of_sample(m, &X[0], N, 2, &y[0], N, &times[0], N, &f, &f2), "2 of 3 characteristics")
			check(&ok, c.wotan_ml_finance_ipca_r2_out_of_sample(m, &X[0], N, 3, &y[0], N, &late[0], N, &f, &f2), "r2 out of sample")
			fac: [2]f64
			refused(&ok, c.wotan_ml_finance_ipca_factor_at(m, &X[0], 8, 3, &y[0], 8, &fac[0], 2), "room for 2 factors")
			check(&ok, c.wotan_ml_finance_ipca_factor_at(m, &X[0], 8, 3, &y[0], 8, &fac[0], 1), "factor")
			c.wotan_ml_finance_ipca_free(m)

			pan: ^c.Ml_Finance_CAPanel
			refused(&ok, c.wotan_ml_finance_ca_panel_new(&X[0], N, 3, nil, 0, &times[0], N, &pan), "panel without y")
			refused(&ok, c.wotan_ml_finance_ca_panel_new(&X[0], N, 0, &y[0], N, &times[0], N, &pan), "panel without columns")
			check(&ok, c.wotan_ml_finance_ca_panel_new(&X[0], N, 3, &y[0], N, &times[0], N, &pan), "panel")
			hidden := [2]i64{4, BIG}
			conf := c.Ml_Finance_CAConfig{struct_size = size_of(c.Ml_Finance_CAConfig), n_chars = 3, n_factors = 1, hidden = &hidden[0], hidden_len = 2}
			ca: ^c.Ml_Finance_ConditionalAutoencoder
			refused(&ok, c.wotan_ml_finance_ca_new(&conf, &ca), "ca hidden")
			hidden = {1 << 62, 4}
			refused(&ok, c.wotan_ml_finance_ca_new(&conf, &ca), "ca hidden overflows")
			hidden[0] = 4
			conf.hidden_len = 1
			check(&ok, c.wotan_ml_finance_ca_new(&conf, &ca), "ca")
			res: c.Ml_Finance_CAFitResult
			refused(&ok, c.wotan_ml_finance_ca_fit(ca, pan, pan, BIG, 1e-3, 0, &res), "ca epochs")
			check(&ok, c.wotan_ml_finance_ca_fit(ca, pan, pan, 2, 1e-3, 0, &res), "ca fit")
			c.wotan_ml_finance_conditionalautoencoder_free(ca)
			c.wotan_ml_finance_capanel_free(pan)
		}

		// clusters, columns, horizons and quotes
		{
			cl: ^c.Ml_Finance_FeatureClusters
			Xc := X
			for i in 0 ..< N {Xc[3 * i + 1] = 2}
			refused(&ok, c.wotan_ml_finance_cluster_features(&Xc[0], N, 3, 2, 1, &cl), "constant feature")
			refused(&ok, c.wotan_ml_finance_cluster_features(&X[0], N, 3, 2, BIG, &cl), "cluster starts")
			check(&ok, c.wotan_ml_finance_cluster_features(&X[0], N, 3, 2, 1, &cl), "clusters")
			c.wotan_ml_finance_featureclusters_free(cl)

			df: ^c.Core_Dataframe
			check(&ok, c.wotan_core_dataframe_new(&df), "frame")
			defer c.wotan_core_dataframe_free(df)
			txt: [N]cstring
			for &s in txt {s = "a"}
			check(&ok, c.wotan_core_dataframe_add_f64(df, "x", &px[0], N), "x")
			check(&ok, c.wotan_core_dataframe_add_f64(df, "y", &vol[0], N), "y")
			check(&ok, c.wotan_core_dataframe_add_string(df, "t", &txt[0], N), "t")
			pr: ^c.Ml_Finance_PairsTradingResult
			cfg: c.Ml_Finance_KalmanPairsConfig
			refused(&ok, c.wotan_ml_finance_extract_float_col(df, "nope", &arr), "missing column")
			refused(&ok, c.wotan_ml_finance_extract_float_col(df, "t", &arr), "text column")
			check(&ok, c.wotan_ml_finance_extract_float_col(df, "x", &arr), "column")
			c.wotan_array_f64_free(arr)
			refused(&ok, c.wotan_ml_finance_kalman_pairs_strategy(df, "x", "nope", 1e-5, 1e-4, 1, 0, 2, 0.5, 3.5, 3, 10, 5, &pr), "missing column")
			check(&ok, c.wotan_ml_finance_kalman_pairs_strategy(df, "x", "y", 1e-5, 1e-4, 1, 0, 2, 0.5, 3.5, 3, BIG, 5, &pr), "a warmup beyond the data")
			c.wotan_ml_finance_pairstradingresult_free(pr)
			th := [1]f64{1}
			days := [1]i64{1}
			refused(&ok, c.wotan_ml_finance_kalman_pairs_grid_search(df, "t", "y", &th[0], 1, &th[0], 1, &th[0], 1, &days[0], 1, &days[0], 1, 0, nil, 0, 0, &cfg, &f), "text column")

			refused(&ok, c.wotan_ml_finance_ensemble_term_structure_vol(0.2, 1e-6, 0.1, 0.8, 1e-4, BIG, &f), "horizon")
			check(&ok, c.wotan_ml_finance_ensemble_term_structure_vol(0.2, 1e-6, 0.1, 0.8, 1e-4, 20, &f), "term structure")
			gr: c.Ml_Finance_Finance_Greeks
			refused(&ok, c.wotan_ml_finance_ensemble_price_and_greeks(100, 100, 1e9, 0.01, 0.2, 1e-6, 0.1, 0.8, 1e-4, .Call, &f, &gr), "10^9 years")
			check(&ok, c.wotan_ml_finance_ensemble_price_and_greeks(100, 100, 1, 0.01, 0.2, 1e-6, 0.1, 0.8, 1e-4, .Call, &f, &gr), "price")

			quotes := [3]c.Ml_Finance_Finance_VolSurfacePoint{{90, 1, 0.22, 0}, {110, 1, 0.18, 0}, {100, math.nan_f64(), 0.5, 0}}
			grid: [20]f64
			check(&ok, c.wotan_ml_finance_deep_heston_grid_from_surface(&quotes[0], 3, 100, 0, &grid[0], 20, &flag), "a NaN expiry")
			step(&ok, flag == 1 && math.abs(grid[2] - 0.2) < 1e-12, "the other quotes")
			cal: ^c.Ml_Finance_DeepHestonCalibrator
			check(&ok, c.wotan_ml_finance_deep_heston_calibrator_new(4, &cal), "calibrator")
			hp: c.Ml_Finance_Finance_Heston_Params
			refused(&ok, c.wotan_ml_finance_deep_heston_calibrate(cal, &grid[0], 19, &hp), "19 vols")
			check(&ok, c.wotan_ml_finance_deep_heston_calibrate(cal, &grid[0], 20, &hp), "20 vols")
			c.wotan_ml_finance_deephestoncalibrator_free(cal)
		}

		// payoffs stored as a row (wotan_tensor_new_4d) or as a column
		{
			h: ^c.Ml_Finance_DeepHedger
			check(&ok, c.wotan_ml_finance_deep_hedger_new(2, 4, 1, .Variance, 0.1, 0.01, 1, &h), "hedger")
			paths, col, row: ^c.Tensor
			check(&ok, c.wotan_tensor_new_4d(&px[0], 24, 4, 3, 2, 1, 0, &paths), "paths")
			check(&ok, c.wotan_tensor_new(&y[0], 4, 4, 1, 0, &col), "column")
			check(&ok, c.wotan_tensor_new_4d(&y[0], 4, 4, 1, 1, 1, 0, &row), "row")
			s1, s2: ^c.Array_F64
			check(&ok, c.wotan_ml_finance_deep_hedging_evaluate(h, paths, col, &arr, &s1), "payoffs as a column")
			check(&ok, c.wotan_ml_finance_deep_hedging_evaluate(h, paths, row, &arr2, &s2), "payoffs as a row")
			step(&ok, arr2 != nil && slice.equal(arr.data, arr2.data), "payoffs as a row")
			for a in ([]^c.Array_F64{arr, arr2, s1, s2}) {c.wotan_array_f64_free(a)}
			for q in ([]^c.Tensor{paths, col, row}) {c.wotan_tensor_free(q)}
			c.wotan_ml_finance_deephedger_free(h)
		}

		// a backtest summary from its series
		{
			pnl := [5]f64{1, -2, 0, 3, -1}
			pos := [5]f64{1, 1, 0, -1, 1}
			eq := [5]f64{11, 9, 9, 12, 11}
			b: ^c.Ml_Finance_VRPBacktestResult
			refused(&ok, c.wotan_ml_finance_vrpbacktestresult_new(nil, 0, nil, 0, nil, 0, &b), "no days")
			refused(&ok, c.wotan_ml_finance_vrpbacktestresult_new(&pnl[0], 5, nil, 0, &pos[0], 4, &b), "4 positions")
			refused(&ok, c.wotan_ml_finance_vrpbacktestresult_new(&pnl[0], 5, &eq[0], 4, &pos[0], 5, &b), "4 equity values")
			for given in ([2]i64{0, 5}) {
				check(&ok, c.wotan_ml_finance_vrpbacktestresult_new(&pnl[0], 5, &eq[0] if given > 0 else nil, given, &pos[0], 5, &b), "backtest")
				want := mlf.VRPBacktestResult{daily_pnl = pnl[:], equity_curve = eq[:], positions = pos[:]}
				mlf.compute_backtest_metrics(&want)
				step(&ok, c.wotan_ml_finance_vrpbacktestresult_get_total_pnl(b) == 1 && c.wotan_ml_finance_vrpbacktestresult_get_max_drawdown(b) == 2, "P&L and drawdown")
				step(&ok, c.wotan_ml_finance_vrpbacktestresult_get_win_rate(b) == 0.5 && c.wotan_ml_finance_vrpbacktestresult_get_num_trades(b) == 3, "win rate and trades")
				step(&ok, c.wotan_ml_finance_vrpbacktestresult_get_sharpe_ratio(b) == want.sharpe_ratio, "Sharpe ratio")
				n: i64
				e := c.wotan_ml_finance_vrpbacktestresult_get_equity_curve(b, &n)
				step(&ok, n == 5 && e[4] == (11 if given > 0 else 1), "equity curve")
				check(&ok, c.wotan_ml_finance_compute_backtest_metrics(b), "metrics")
				c.wotan_ml_finance_vrpbacktestresult_free(b)
			}
		}
		expect(&passed, &total, ok, "financial machine learning with arguments no model supports: networks over 2^28 values, label spans outside the bars, CQL networks of other sizes, panels without returns, dates after the fit, missing or text columns, constant features and counts that would never finish are refused, the nearest sensible calls work; payoffs as a row or a column; a backtest summary from its series")
	}

	// 46. statistics with arguments found by calling every function with random
	// arguments: sizes and iteration counts that would never finish are
	// refused, the library refuses categories, factors and spans beyond the
	// data, and the nearest sensible calls work
	{
		ok := true
		check :: proc(ok: ^bool, s: c.Status, what: string) {
			if s != .Ok {
				fmt.println("  failed:", what, string(c.wotan_last_error()))
				ok^ = false
			}
		}
		step :: proc(ok: ^bool, cond: bool, what: string) {
			if !cond {
				fmt.println("  differs:", what)
				ok^ = false
			}
		}
		refused :: proc(ok: ^bool, s: c.Status, what: string, status := c.Status.Invalid_Argument) {
			if s != status {
				fmt.println("  accepted:", what, s)
				ok^ = false
			}
		}
		BIG :: i64(1) << 50
		N :: 40
		x, x2, y, pos: [N]f64
		code: [N]i64
		for i in 0 ..< N {
			x[i] = math.sin(f64(i) * 1.3) + 0.02 * f64(i)
			x2[i] = math.cos(f64(i) * 2.1)
			y[i] = 1 + 0.5 * x[i] + 0.3 * math.sin(f64(i) * 7)
			pos[i] = 1 + abs(y[i])
			code[i] = i64(i % 3)
		}
		cols := [2][^]f64{&x[0], &x2[0]}
		lens := [2]i64{N, N}
		nm := [2]cstring{"a", "b"}
		arr, arr2: ^c.Array_F64
		f: f64

		// sizes of samples and grids
		{
			S :: #type proc "c" (a, b: f64, n: i64, out: ^^c.Array_F64) -> c.Status
			for s in ([?]S{c.wotan_stats_normal_sample, c.wotan_stats_beta_sample, c.wotan_stats_gamma_sample, c.wotan_stats_weibull_sample, c.wotan_stats_noncentral_t_sample}) {
				for n in ([3]i64{-1, 1 << 24 + 1, BIG}) {refused(&ok, s(2, 3, n, &arr), "sample size")}
				check(&ok, s(2, 3, 5, &arr), "sample")
				step(&ok, len(arr.data) == 5, "sample length")
				c.wotan_array_f64_free(arr)
			}
			mean := [2]f64{1, 2}
			cov := [4]f64{1, 0.5, 0.5, 1}
			mv: c.Stats_Mv_Normal
			c.wotan_stats_mv_normal_init(&mv)
			mv.mean, mv.mean_len, mv.cov, mv.cov_len = &mean[0], 2, &cov[0], 4
			refused(&ok, c.wotan_stats_mv_normal_sample(&mv, BIG, &arr), "multivariate sample size")
			check(&ok, c.wotan_stats_mv_normal_sample(&mv, 7, &arr), "multivariate sample")
			step(&ok, len(arr.data) == 14, "multivariate sample length")
			c.wotan_array_f64_free(arr)
			refused(&ok, c.wotan_stats_plotting_positions(BIG, .Filliben, &arr), "plotting positions")
			k: ^c.Stats_Kde_Result
			ko: c.Stats_Kde_Options
			c.wotan_stats_kde_options_init(&ko)
			ko.bins = BIG
			refused(&ok, c.wotan_stats_kde(&x[0], N, &ko, &k), "kde bins")
			refused(&ok, c.wotan_stats_kde_bandwidth(&x[0], N, .Sheather_Jones, BIG, 0, 0, &f), "bandwidth bins")
			check(&ok, c.wotan_stats_kde(&x[0], N, nil, &k), "kde")
			refused(&ok, c.wotan_stats_kde_grid(k, BIG, 3, &arr, &arr2), "kde grid")
			check(&ok, c.wotan_stats_kde_grid(k, 11, 3, &arr, &arr2), "kde grid of 11")
			c.wotan_array_f64_free(arr)
			c.wotan_array_f64_free(arr2)
			c.wotan_stats_kde_result_free(k)
			refused(&ok, c.wotan_stats_beta_binomial_cdf(BIG, 2, 3, 5, &f), "beta-binomial n")
			refused(&ok, c.wotan_stats_beta_binomial_ppf(BIG, 2, 3, 0.5, &f), "beta-binomial quantile n")
			check(&ok, c.wotan_stats_beta_binomial_ppf(1000, 2.5, 3.5, 0.1, &f), "beta-binomial quantile")
			step(&ok, f == 174, "beta-binomial quantile")
			// n is the number of trials here, not a size
			t: c.Stats_Test_Result
			check(&ok, c.wotan_stats_proportion_z_test_one_sample(BIG / 2 + 1 << 26, BIG, 0.5, .Two_Sided, 0, &t), "proportion test with 2^50 trials")
			step(&ok, t.p_value > 0 && t.p_value < 1, "proportion test p-value")
		}

		// padding, spans and FFT lengths of spectra
		{
			so: c.Stats_Spectrum_Options
			c.wotan_stats_spectrum_options_init(&so)
			s: ^c.Stats_Spectrum
			cs: ^c.Stats_Cross_Spectrum_Result
			for p in ([3]i64{1 << 28, BIG, max(i64)}) {
				so.pad = p
				refused(&ok, c.wotan_stats_spec_pgram(&x[0], N, &so, &s), "pad")
				refused(&ok, c.wotan_stats_cross_spectrum(&x[0], N, &y[0], N, &so, &cs), "cross-spectrum pad")
			}
			so.pad = 1
			span := [1]i64{max(i64)}
			so.spans, so.spans_len = &span[0], 1
			refused(&ok, c.wotan_stats_spec_pgram(&x[0], N, &so, &s), "span", .Failed)
			span[0] = 5
			check(&ok, c.wotan_stats_spec_pgram(&x[0], N, &so, &s), "periodogram")
			c.wotan_stats_spectrum_free(s)
			refused(&ok, c.wotan_stats_spec_ar(&x[0], N, 2, BIG, 1, &s), "spec_ar frequencies")
			wo: c.Stats_Welch_Options
			c.wotan_stats_welch_options_init(&wo)
			wo.fft_length = BIG
			refused(&ok, c.wotan_stats_welch(&x[0], N, &wo, &s), "welch fft_length")
		}

		// iteration counts of fits, and codes beyond the rows
		{
			g: ^c.Stats_Glm_Result
			gopt: c.Stats_Glm_Options
			c.wotan_stats_glm_options_init(&gopt)
			gopt.max_iter = BIG
			refused(&ok, c.wotan_stats_glm(&y[0], N, &cols[0], &lens[0], 2, &nm[0], 2, .Gaussian, &gopt, &g), "glm max_iter")
			gopt.max_iter = 50
			check(&ok, c.wotan_stats_glm(&y[0], N, &cols[0], &lens[0], 2, &nm[0], 2, .Gaussian, &gopt, &g), "glm")
			c.wotan_stats_glm_result_free(g)

			p: ^c.Stats_Polr_Result
			po: c.Stats_Polr_Options
			c.wotan_stats_polr_options_init(&po)
			po.max_iter = BIG
			refused(&ok, c.wotan_stats_polr(&code[0], N, &cols[0], &lens[0], 2, &nm[0], 2, &po, &p), "polr max_iter")
			check(&ok, c.wotan_stats_polr(&code[0], N, &cols[0], &lens[0], 2, &nm[0], 2, nil, &p), "polr")
			c.wotan_stats_polr_result_free(p)
			m: ^c.Stats_Mnlogit_Result
			sr: ^c.Stats_Survreg_Result
			ro: c.Stats_Survreg_Options
			c.wotan_stats_survreg_options_init(&ro)
			ro.strata, ro.strata_len = &code[0], N
			ones: [N]i64
			for &v in ones {v = 1}
			for bad in ([3]i64{N, BIG, max(i64)}) {
				code[7] = bad
				refused(&ok, c.wotan_stats_polr(&code[0], N, &cols[0], &lens[0], 2, &nm[0], 2, nil, &p), "polr level", .Failed)
				refused(&ok, c.wotan_stats_mnlogit(&code[0], N, &cols[0], &lens[0], 2, &nm[0], 2, nil, &m), "mnlogit level", .Failed)
				refused(&ok, c.wotan_stats_survreg(&pos[0], N, &ones[0], N, &cols[0], &lens[0], 2, &nm[0], 2, &ro, &sr), "survreg stratum", .Failed)
			}
			code[7] = 1
			check(&ok, c.wotan_stats_survreg(&pos[0], N, &ones[0], N, &cols[0], &lens[0], 2, &nm[0], 2, &ro, &sr), "survreg with strata")
			c.wotan_stats_survreg_result_free(sr)

			lo: c.Stats_Loess_Options
			c.wotan_stats_loess_options_init(&lo)
			lo.iterations = BIG
			l: ^c.Stats_Loess_Result
			refused(&ok, c.wotan_stats_loess(&y[0], N, &cols[0], &lens[0], 1, &nm[0], 1, &lo, &l), "loess iterations")
			sp: c.Stats_Smooth_Spline_Options
			c.wotan_stats_smooth_spline_options_init(&sp)
			sp.max_iterations = BIG
			sm: ^c.Stats_Smooth_Spline_Result
			refused(&ok, c.wotan_stats_smooth_spline(&x[0], N, &y[0], N, &sp, &sm), "smooth_spline max_iterations")
			sp.max_iterations, sp.nknots = 0, 1
			refused(&ok, c.wotan_stats_smooth_spline(&x[0], N, &y[0], N, &sp, &sm), "smooth_spline with one knot", .Failed)
		}

		// factors: as many as variables, rotations, simulated eigenvalues
		{
			rows: [N][^]f64
			rl: [N]i64
			data: [N][4]f64
			for i in 0 ..< N {
				u := f64(i)
				data[i] = {x[i], x[i] + 0.3 * x2[i], x2[i], x2[i] - 0.2 * math.sin(u * 5)}
				rows[i], rl[i] = &data[i][0], 4
			}
			fa: ^c.Stats_Factanal_Result
			refused(&ok, c.wotan_stats_factanal(&rows[0], &rl[0], N, 4, nil, &fa), "as many factors as variables", .Failed)
			fo: c.Stats_Factanal_Options
			c.wotan_stats_factanal_options_init(&fo)
			ro: c.Stats_Rotation_Options
			c.wotan_stats_rotation_options_init(&ro)
			ro.max_iter = BIG
			fo.rotation = &ro
			refused(&ok, c.wotan_stats_factanal(&rows[0], &rl[0], N, 1, &fo, &fa), "rotation max_iter")
			load := [6]f64{0.8, 0.1, 0.7, 0.3, 0.2, 0.9}
			rr: ^c.Stats_Rotation_Result
			refused(&ok, c.wotan_stats_rotate_loadings(&load[0], 6, 2, &ro, &rr), "rotate_loadings max_iter")
			pa: ^c.Stats_Parallel_Result
			po: c.Stats_Parallel_Options
			c.wotan_stats_parallel_options_init(&po)
			po.iterations = BIG
			refused(&ok, c.wotan_stats_parallel_analysis(&rows[0], &rl[0], N, &po, &pa), "parallel analysis iterations")
			po.iterations = 5
			check(&ok, c.wotan_stats_parallel_analysis(&rows[0], &rl[0], N, &po, &pa), "parallel analysis")
			c.wotan_stats_parallel_result_free(pa)
			cor := [2][2]f64{{1, 0.3}, {0.3, 1}}
			cp := [2][^]f64{&cor[0][0], &cor[1][0]}
			cl := [2]i64{2, 2}
			refused(&ok, c.wotan_stats_parallel_analysis_from_cor(&cp[0], &cl[0], 2, BIG, nil, &pa), "parallel analysis n_obs")
		}

		// probabilities and contrasts
		{
			lo, hi := [2]f64{-1, -1}, [2]f64{1, 1}
			r := [4]f64{1, 0.5, 0.5, 1}
			mo: c.Stats_Mvn_Options
			c.wotan_stats_mvn_options_init(&mo)
			mo.max_evaluations = BIG
			res: c.Stats_Mvn_Result
			flag: i32
			refused(&ok, c.wotan_stats_mvn_probability(&lo[0], 2, &hi[0], 2, nil, 0, &r[0], 4, &mo, &res, &flag), "mvn max_evaluations")
			refused(&ok, c.wotan_stats_mvt_probability(&lo[0], 2, &hi[0], 2, nil, 0, &r[0], 4, 5, &mo, &res, &flag), "mvt max_evaluations")
			check(&ok, c.wotan_stats_mvn_probability(&lo[0], 2, &hi[0], 2, nil, 0, &r[0], 4, nil, &res, &flag), "mvn")
			want, _ := st.mvn_probability(lo[:], hi[:], nil, r[:])
			step(&ok, flag == 1 && res.probability == want.probability, "mvn probability")
			co: c.Stats_Contrast_Options
			c.wotan_stats_contrast_options_init(&co)
			co.mvt = &mo
			h: ^c.Stats_Contrast_Result
			b, L := [2]f64{1, 2}, [4]f64{1, 0, 0, 1}
			refused(&ok, c.wotan_stats_linear_contrasts(&b[0], 2, &r[0], 4, &L[0], 4, nil, 0, 5, nil, 0, &co, &h), "contrast max_evaluations")
			check(&ok, c.wotan_stats_linear_contrasts(&b[0], 2, &r[0], 4, &L[0], 4, nil, 0, 0.003, nil, 0, nil, &h), "contrasts with 0.003 degrees of freedom")
			step(&ok, math.is_inf(c.wotan_stats_contrast_result_get_critical(h)), "critical value beyond the f64 range")
			c.wotan_stats_contrast_result_free(h)
			check(&ok, c.wotan_stats_noncentral_chi_squared_cdf(9, 1e15, 1e15 + 2e6, &f), "noncentral chi-squared")
			step(&ok, abs(f - 0.5126135) < 1e-7, "noncentral chi-squared with nc = 1e15")
		}
		expect(&passed, &total, ok, "statistics with arguments found at random: sample sizes, grids, bins, pads, FFT lengths, iterations and evaluations over their limits are refused, and categories, strata, factors and spans beyond the data fail; the nearest sensible calls work")
	}
	fmt.printf("capi: %d/%d passed\n", passed, total)
}

@(private = "file")
tt_ :: proc(x: ^c.Tensor) -> ^wt.Tensor {return (^wt.Tensor)(rawptr(x))}

@(private = "file")
_th_ :: proc(x: ^wt.Tensor) -> ^c.Tensor {return (^c.Tensor)(rawptr(x))}

// the same bits (NaN payloads included)
@(private = "file")
_bits_equal :: proc(a, b: []f64) -> bool {
	if len(a) != len(b) {return false}
	for v, i in a {if transmute(u64)v != transmute(u64)b[i] {return false}}
	return true
}

// the values of a Float or Int column, NaN where null
@(private = "file")
_column_vals :: proc(col: ^wc.Column) -> []f64 {
	out := make([]f64, col.len, context.temp_allocator)
	for &v, i in out {
		x, null := wc.column_at_numeric(col, i)
		v = math.nan_f64() if null else x
	}
	return out
}

// equal values, NaN equal to NaN
@(private = "file")
_same_nan :: proc(a, b: []f64) -> bool {
	if len(a) != len(b) {return false}
	for v, i in a {if v != b[i] && !(math.is_nan(v) && math.is_nan(b[i])) {return false}}
	return true
}

// columns of one type, length, nulls and values (Float values to the bit)
@(private = "file")
_same_column :: proc(a, b: ^wc.Column) -> bool {
	if a.type != b.type || a.len != b.len {return false}
	for i in 0 ..< a.len {
		if wc.is_null(a, i) != wc.is_null(b, i) {return false}
		if wc.is_null(a, i) {continue}
		#partial switch a.type {
		case .Float:
			x, _ := wc.column_at_float(a, i)
			y, _ := wc.column_at_float(b, i)
			if transmute(u64)x != transmute(u64)y {return false}
		case .Int:
			x, _ := wc.column_at_int(a, i)
			y, _ := wc.column_at_int(b, i)
			if x != y {return false}
		case .Bool:
			x, _ := wc.column_at_bool(a, i)
			y, _ := wc.column_at_bool(b, i)
			if x != y {return false}
		case .String:
			x, _ := wc.column_at_string(a, i)
			y, _ := wc.column_at_string(b, i)
			if x != y {return false}
		case:
			return false
		}
	}
	return true
}
