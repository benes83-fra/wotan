package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "../wotan/util"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// MCMC samplers in wotan/bayes (NUTS, adaptive Metropolis, slice) on
// posteriors with exact answers from real data:
//
// - the Nile's annual flow (1871-1970), normal with unknown mean and
//   variance under the reference prior, sampled as (μ, log σ): the mean,
//   sd and 5% / 95% quantiles of μ and the mean of σ against the exact
//   t and inverse gamma posteriors, for every sampler and for NUTS with
//   gradients by central differences;
// - Rubin's eight schools, the hierarchical model with μ ~ N(0, 5),
//   τ ~ half-Cauchy(0, 5): the means of μ, τ and θ₁ against quadrature
//   at 40 digits (μ integrated out analytically given τ). The non-centred
//   parametrization samples without divergences; the centred one shows
//   them, as in Stan;
// - Potsdam's annual (mean daily maximum, rain, hot days) means, a
//   correlated normal posterior: means and a correlation;
// - Potsdam's yearly hot days 1994-2025, the gamma posterior of the rate
//   sampled on the log scale (with its Jacobian);
// - the metric adaptation on 100 independent normals with scales 1 to 100.
//
// Estimates must be within 4.5 Monte Carlo standard errors of the exact
// values. Also: the same draws for the same seed with 1, 3 and all threads;
// sample_summary = summarize_chains of sample_chains; the stored log
// densities; ok = false for invalid input.
bayes_samplers_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: MCMC samplers ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	Z :: 4.5

	nd := _Bs_Nile{}
	{
		nd.n = f64(len(_BS_NILE))
		for v in _BS_NILE {nd.xbar += v}
		nd.xbar /= nd.n
		for v in _BS_NILE {nd.ss += (v - nd.xbar) * (v - nd.xbar)}
	}

	// 1. the Nile model with every sampler
	{
		p, _ := by.normal_posterior(by.NORMAL_REFERENCE_PRIOR, _BS_NILE[:])
		a, b := p.variance.shape, p.variance.scale
		sigma_mean := math.sqrt(b) * math.exp(st.log_gamma(a - 0.5) - st.log_gamma(a))
		worst, where_ := 0.0, ""
		configs := [4]struct {
			s:    by.Sampler,
			grad: bool,
		}{{.NUTS, true}, {.NUTS, false}, {.Metropolis, false}, {.Slice, false}}
		all_ok := true
		for cf in configs {
			res, ok := by.sample(_bs_nile_lp, &nd, 2, {sampler = cf.s, has_gradient = cf.grad})
			defer by.sample_result_destroy(&res)
			all_ok = all_ok && ok && res.divergences == 0
			mu := by.sample_chains(res, 0)
			defer by.chains_destroy(mu)
			sg := by.sample_chains(res, 1)
			defer by.chains_destroy(sg)
			for c in sg {for &v in c {v = math.exp(v)}}
			sm, _ := by.summarize_chains(mu)
			ss, _ := by.summarize_chains(sg)
			q05, q95 := _bs_quantile(mu, 0.05), _bs_quantile(mu, 0.95)
			zs := [5]f64 {
				(sm.draws.mean - p.mean.loc) / sm.mcse_mean,
				(sm.draws.sd - math.sqrt(st.variance(p.mean))) / sm.mcse_sd,
				(q05 - st.ppf(p.mean, 0.05)) / by.mcse_quantile(mu, 0.05),
				(q95 - st.ppf(p.mean, 0.95)) / by.mcse_quantile(mu, 0.95),
				(ss.draws.mean - sigma_mean) / ss.mcse_mean,
			}
			for z, i in zs {
				if !(abs(z) <=
					   worst) {worst, where_ = abs(z), fmt.tprintf("%v%s %d", cf.s, "" if cf.grad else " (no gradient)", i)}
			}
			all_ok = all_ok && sm.rhat < 1.05 && sm.ess_bulk > 100
		}
		expect(
			&passed,
			&total,
			all_ok && worst <= Z,
			fmt.tprintf(
				"Nile (μ, log σ), NUTS with and without gradient, Metropolis, slice: mean, sd, quantiles of μ, mean of σ within %.1f MCSE of exact (worst |z| %.2f at %s)",
				Z,
				worst,
				where_,
			),
		)
	}

	// 2. eight schools
	{
		res, ok := by.sample(_bs_eight_noncentered, nil, 10, {has_gradient = true})
		defer by.sample_result_destroy(&res)
		mu := by.sample_chains(res, 0)
		defer by.chains_destroy(mu)
		tau := by.sample_chains(res, 1)
		defer by.chains_destroy(tau)
		th := by.sample_chains(res, 2)
		defer by.chains_destroy(th)
		for c, ci in tau {
			for &v, i in c {
				v = math.exp(v)
				th[ci][i] = mu[ci][i] + v * th[ci][i]
			}
		}
		sm, _ := by.summarize_chains(mu)
		stau, _ := by.summarize_chains(tau)
		sth, _ := by.summarize_chains(th)
		zs := [3]f64 {
			(sm.draws.mean - _BS_EIGHT_MU) / sm.mcse_mean,
			(stau.draws.mean - _BS_EIGHT_TAU) / stau.mcse_mean,
			(sth.draws.mean - _BS_EIGHT_THETA1) / sth.mcse_mean,
		}
		worst := max(abs(zs[0]), abs(zs[1]), abs(zs[2]))
		cres, cok := by.sample(_bs_eight_centered, nil, 10, {has_gradient = true})
		defer by.sample_result_destroy(&cres)
		expect(
			&passed,
			&total,
			ok &&
			cok &&
			worst <= Z &&
			res.divergences <= 20 &&
			cres.divergences > res.divergences &&
			stau.rhat < 1.01,
			fmt.tprintf(
				"eight schools: means of μ, τ, θ₁ within %.1f MCSE of quadrature (worst |z| %.2f), %d divergences non-centred, %d centred",
				Z,
				worst,
				res.divergences,
				cres.divergences,
			),
		)
	}

	// 3. a correlated normal posterior: Potsdam's annual means
	{
		g := _bs_annual_posterior()
		defer {delete(g.m); delete(g.P); delete(g.C)}
		worst := 0.0
		corr_err := 0.0
		for smp in ([]by.Sampler{.NUTS, .Metropolis}) {
			res, _ := by.sample(
				_bs_gauss_lp,
				&g,
				3,
				{sampler = smp, has_gradient = true, init = g.m},
			)
			defer by.sample_result_destroy(&res)
			s := by.sample_summary(res)
			defer delete(s)
			for j in 0 ..< 3 {worst = max(worst, abs((s[j].draws.mean - g.m[j]) / s[j].mcse_mean))}
			if smp == .NUTS {
				cv := 0.0
				N := f64(res.chains * res.draws)
				for k in 0 ..< res.chains * res.draws {
					cv +=
						(res.samples[k * 3] - s[0].draws.mean) *
						(res.samples[k * 3 + 2] - s[2].draws.mean) /
						(N - 1)
				}
				corr_err = abs(
					cv / (s[0].draws.sd * s[2].draws.sd) - g.C[2] / math.sqrt(g.C[0] * g.C[8]),
				)
			}
		}
		expect(
			&passed,
			&total,
			worst <= Z && corr_err < 0.03,
			fmt.tprintf(
				"correlated posterior (Potsdam annual means), NUTS and Metropolis: means within %.1f MCSE (worst %.2f), correlation off by %.3f",
				Z,
				worst,
				corr_err,
			),
		)
	}

	// 4. a rate on the log scale: Potsdam's hot days
	{
		prior := st.Gamma{2, 5}
		post, _ := by.poisson_posterior(prior, _BS_HOT[:])
		hd := _Bs_Rate{post.shape, 1 / post.scale}
		worst := 0.0
		for smp in ([]by.Sampler{.NUTS, .Slice}) {
			res, _ := by.sample(_bs_rate_lp, &hd, 1, {sampler = smp, has_gradient = true})
			defer by.sample_result_destroy(&res)
			ch := by.sample_chains(res, 0)
			defer by.chains_destroy(ch)
			for c in ch {for &v in c {v = math.exp(v)}}
			s, _ := by.summarize_chains(ch)
			worst = max(
				worst,
				abs((s.draws.mean - st.mean(post)) / s.mcse_mean),
				abs((s.draws.sd - math.sqrt(st.variance(post))) / s.mcse_sd),
			)
		}
		expect(
			&passed,
			&total,
			worst <= Z,
			fmt.tprintf(
				"hot-day rate on the log scale (Jacobian), NUTS and slice: mean and sd within %.1f MCSE of the gamma posterior (worst %.2f)",
				Z,
				worst,
			),
		)
	}

	// 5. the metric adaptation: 100 normals with scales 1 to 100
	{
		d :: 100
		g := _Bs_Gauss{d, make([]f64, d), make([]f64, d * d), nil}
		defer {delete(g.m); delete(g.P)}
		for i in 0 ..< d {
			sd := math.pow(100, f64(i) / f64(d - 1))
			g.P[i * d + i] = 1 / (sd * sd)
		}
		res, ok := by.sample(_bs_gauss_lp, &g, d, {has_gradient = true})
		defer by.sample_result_destroy(&res)
		s := by.sample_summary(res)
		defer delete(s)
		worst_sd := 0.0
		for j in 0 ..< d {worst_sd = max(worst_sd, abs(s[j].draws.sd / math.pow(100, f64(j) / f64(d - 1)) - 1))}
		acc := 0.0
		for v in res.accept_stat {acc += v}
		acc /= f64(len(res.accept_stat))
		ratio := res.inv_metric[d - 1] / 1e4
		expect(
			&passed,
			&total,
			ok && worst_sd < 0.1 && ratio > 0.6 && ratio < 1.6 && acc > 0.7 && acc < 0.95,
			fmt.tprintf(
				"metric adaptation, 100 scales from 1 to 100: sds within %.3f, adapted variance of the widest %.3g (exact 1e4), mean acceptance %.3f",
				worst_sd,
				res.inv_metric[d - 1],
				acc,
			),
		)
	}

	// 6. reproducibility and thread invariance; the result helpers
	{
		ok := true
		bad := ""
		check :: proc(ok: ^bool, bad: ^string, c: bool, name: string) {
			if !c && ok^ {ok^, bad^ = false, name}
		}
		o := by.Sample_Options {
			has_gradient = true,
			chains       = 6,
			warmup       = 200,
			draws        = 200,
		}
		rand.reset(77)
		a, _ := by.sample(_bs_eight_noncentered, nil, 10, o)
		defer by.sample_result_destroy(&a)
		rand.reset(77)
		o.serial = true
		b, _ := by.sample(_bs_eight_noncentered, nil, 10, o)
		defer by.sample_result_destroy(&b)
		rand.reset(77)
		o.serial = false
		keep := util.parallel_max_threads
		util.parallel_max_threads = 3
		c, _ := by.sample(_bs_eight_noncentered, nil, 10, o)
		util.parallel_max_threads = keep
		defer by.sample_result_destroy(&c)
		same := len(a.samples) == len(b.samples) && len(a.samples) == len(c.samples)
		for v, i in a.samples {if v != b.samples[i] || v != c.samples[i] {same = false}}
		check(&ok, &bad, same, "threads")
		for smp in by.Sampler {
			rand.reset(5)
			x, _ := by.sample(_bs_nile_lp, &nd, 2, {sampler = smp, draws = 50, warmup = 50})
			rand.reset(5)
			y, _ := by.sample(_bs_nile_lp, &nd, 2, {sampler = smp, draws = 50, warmup = 50})
			for v, i in x.samples {if v != y.samples[i] {check(&ok, &bad, false, "same seed")}}
			// stored log densities
			for k in 0 ..< x.chains * x.draws {
				lp := _bs_nile_lp(x.samples[k * 2:(k + 1) * 2], nil, &nd)
				if abs(lp - x.log_density[k]) >
				   1e-9 * abs(lp) {check(&ok, &bad, false, "log density")}
			}
			by.sample_result_destroy(&x)
			by.sample_result_destroy(&y)
		}
		s := by.sample_summary(a)
		defer delete(s)
		for j in 0 ..< a.dim {
			ch := by.sample_chains(a, j)
			cs, _ := by.summarize_chains(ch)
			check(
				&ok,
				&bad,
				cs == s[j] || (math.is_nan(cs.rhat) && cs.draws == s[j].draws),
				"sample_summary",
			)
			by.chains_destroy(ch)
		}
		expect(
			&passed,
			&total,
			ok,
			fmt.tprintf(
				"same draws for the same seed (every sampler), with 1, 3 and all threads; stored log densities; sample_summary%s",
				fmt.tprintf(" (%s)", bad) if !ok else "",
			),
		)
	}

	// 7. invalid input
	{
		_, a := by.sample(_bs_nile_lp, &nd, 0)
		_, b := by.sample(_bs_nile_lp, &nd, 2, {init = []f64{1, 2, 3}})
		_, c := by.sample(_bs_nile_lp, &nd, 2, {init = []f64{math.nan_f64(), 1}})
		nowhere :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {return math.inf_f64(-1)}
		_, d := by.sample(nowhere, nil, 2, {draws = 10, warmup = 10})
		expect(
			&passed,
			&total,
			!a && !b && !c && !d,
			"ok = false for dim 0, a wrong init, a NaN init, a density that is -Inf everywhere",
		)
	}

	fmt.printf("Bayes MCMC samplers: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
_Bs_Nile :: struct {
	n, xbar, ss: f64,
}

// (μ, log σ) under p(μ, σ²) ∝ 1/σ²: -n log σ - (SS + n (x̄ - μ)²) / (2σ²)
@(private = "file")
_bs_nile_lp :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	d := (^_Bs_Nile)(data)
	mu, eta := x[0], x[1]
	s2 := math.exp(2 * eta)
	q := d.ss + d.n * (d.xbar - mu) * (d.xbar - mu)
	if g != nil {
		g[0] = d.n * (d.xbar - mu) / s2
		g[1] = -d.n + q / s2
	}
	return -d.n * eta - q / (2 * s2)
}

@(private = "file")
_bs_quantile :: proc(chains: [][]f64, p: f64) -> f64 {
	all := make([dynamic]f64, 0, len(chains) * len(chains[0]))
	defer delete(all)
	for c in chains {append(&all, ..c)}
	q, _ := st.quantile(all[:], p)
	return q
}

// eight schools, x = (μ, log τ, θ̃_1..8), θ_j = μ + τ θ̃_j
@(private = "file")
_bs_eight_noncentered :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	mu, eta := x[0], x[1]
	tau := math.exp(eta)
	l := -mu * mu / 50 - math.ln(1 + tau * tau / 25) + eta
	if g != nil {
		g[0] = -mu / 25
		g[1] = -2 * tau * tau / 25 / (1 + tau * tau / 25) + 1
	}
	for j in 0 ..< 8 {
		t := x[2 + j]
		th := mu + tau * t
		r := (_BS_Y[j] - th) / (_BS_S[j] * _BS_S[j])
		l += -0.5 * t * t - 0.5 * (_BS_Y[j] - th) * (_BS_Y[j] - th) / (_BS_S[j] * _BS_S[j])
		if g != nil {
			g[0] += r
			g[1] += r * tau * t
			g[2 + j] = -t + r * tau
		}
	}
	return l
}

// eight schools, x = (μ, log τ, θ_1..8)
@(private = "file")
_bs_eight_centered :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	mu, eta := x[0], x[1]
	tau := math.exp(eta)
	l := -mu * mu / 50 - math.ln(1 + tau * tau / 25) + eta - 8 * eta
	if g != nil {
		g[0] = -mu / 25
		g[1] = -2 * tau * tau / 25 / (1 + tau * tau / 25) + 1 - 8
	}
	for j in 0 ..< 8 {
		th := x[2 + j]
		d := (th - mu) / tau
		l += -0.5 * d * d - 0.5 * (_BS_Y[j] - th) * (_BS_Y[j] - th) / (_BS_S[j] * _BS_S[j])
		if g != nil {
			g[0] += d / tau
			g[1] += d * d
			g[2 + j] = -d / tau + (_BS_Y[j] - th) / (_BS_S[j] * _BS_S[j])
		}
	}
	return l
}

// N(m, C) with precision P (row-major)
@(private = "file")
_Bs_Gauss :: struct {
	d:       int,
	m, P, C: []f64,
}

@(private = "file")
_bs_gauss_lp :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	q := (^_Bs_Gauss)(data)
	l := 0.0
	for i in 0 ..< q.d {
		s := 0.0
		for j in 0 ..< q.d {s += q.P[i * q.d + j] * (x[j] - q.m[j])}
		l -= 0.5 * (x[i] - q.m[i]) * s
		if g != nil {g[i] = -s}
	}
	return l
}

// the posterior of the mean of Potsdam's annual rows with the sample
// covariance taken as known: N(x̄, S / n)
@(private = "file")
_bs_annual_posterior :: proc() -> _Bs_Gauss {
	n := f64(len(_BS_ANNUAL))
	g := _Bs_Gauss{3, make([]f64, 3), make([]f64, 9), make([]f64, 9)}
	for row in _BS_ANNUAL {for v, j in row {g.m[j] += v / n}}
	for row in _BS_ANNUAL {
		for i in 0 ..< 3 {for j in 0 ..< 3 {g.C[i * 3 + j] += (row[i] - g.m[i]) * (row[j] - g.m[j]) / ((n - 1) * n)}}
	}
	a := g.C
	det :=
		a[0] * (a[4] * a[8] - a[5] * a[7]) -
		a[1] * (a[3] * a[8] - a[5] * a[6]) +
		a[2] * (a[3] * a[7] - a[4] * a[6])
	g.P[0], g.P[1], g.P[2] =
		(a[4] * a[8] - a[5] * a[7]) /
		det,
		(a[2] * a[7] - a[1] * a[8]) /
		det,
		(a[1] * a[5] - a[2] * a[4]) /
		det
	g.P[3], g.P[4], g.P[5] =
		(a[5] * a[6] - a[3] * a[8]) /
		det,
		(a[0] * a[8] - a[2] * a[6]) /
		det,
		(a[2] * a[3] - a[0] * a[5]) /
		det
	g.P[6], g.P[7], g.P[8] =
		(a[3] * a[7] - a[4] * a[6]) /
		det,
		(a[1] * a[6] - a[0] * a[7]) /
		det,
		(a[0] * a[4] - a[1] * a[3]) /
		det
	return g
}

// a gamma(shape, rate) posterior of a rate λ sampled as η = log λ:
// shape η - rate e^η (the Jacobian e^η included)
@(private = "file")
_Bs_Rate :: struct {
	shape, rate: f64,
}

@(private = "file")
_bs_rate_lp :: proc(x: []f64, g: []f64, data: rawptr) -> f64 {
	r := (^_Bs_Rate)(data)
	e := math.exp(x[0])
	if g != nil {g[0] = r.shape - r.rate * e}
	return r.shape * x[0] - r.rate * e
}

// odinfmt: disable
// Rubin (1981): estimated coaching effects and standard errors in eight schools
@(private = "file")
_BS_Y := [8]f64{28, 8, -3, 7, -1, 1, 18, 12}
@(private = "file")
_BS_S := [8]f64{15, 10, 16, 11, 9, 11, 10, 18}
// posterior means by quadrature over τ with μ integrated out analytically (mpmath, 40 digits)
@(private = "file")
_BS_EIGHT_MU :: 4.396820713833003
@(private = "file")
_BS_EIGHT_TAU :: 3.5977054840976637
@(private = "file")
_BS_EIGHT_THETA1 :: 6.211884204056291
// the Nile's annual flow at Aswan, 1871-1970 (10⁸ m³)
@(private = "file")
_BS_NILE := [100]f64{
	1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960,
	1180, 799, 958, 1140, 1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840, 874, 694,
	940, 833, 701, 916, 692, 1020, 1050, 969, 831, 726, 456, 824, 702, 1120, 1100, 832,
	764, 821, 768, 845, 864, 862, 698, 845, 744, 796, 1040, 759, 781, 865, 845, 944,
	984, 897, 822, 1010, 771, 676, 649, 846, 812, 742, 801, 1040, 860, 874, 848, 890,
	744, 749, 838, 1050, 918, 986, 797, 923, 975, 815, 1020, 906, 901, 1170, 912, 746,
	919, 718, 714, 740,
}
// days of 30 °C or more at Potsdam (DWD 3987), 1994-2025
@(private = "file")
_BS_HOT := [32]int{
	20, 19, 6, 11, 10, 12, 11, 10, 7, 25, 6, 9, 20, 12, 16, 6,
	18, 7, 10, 13, 15, 23, 15, 6, 33, 28, 20, 11, 21, 15, 22, 14,
}
// Potsdam, 1893-2025: mean daily maximum (°C), rain (100 mm), days of 30 °C or more
@(private = "file")
_BS_ANNUAL := [133][3]f64{
	{12.623562, 4.987, 9}, {12.627945, 6.245, 5}, {12.506849, 5.514, 8}, {12.353825, 5.856, 4},
	{12.461644, 5.219, 4}, {13.196164, 6.395, 6}, {13.198082, 6.175, 2}, {13.092603, 5.965, 10},
	{12.811781, 5.929, 7}, {11.330959, 5.863, 4}, {13.150411, 5.811, 2}, {13.00765, 4.508, 7},
	{12.49863, 7.329, 5}, {13.419452, 6.17, 10}, {12.516438, 7.013, 3}, {12.621038, 4.437, 8},
	{12.298904, 7.382, 1}, {13.544658, 5.759, 6}, {14.490685, 4.074, 22}, {12.662022, 5.581, 2},
	{13.74274, 4.804, 1}, {13.708767, 6.879, 7}, {12.685753, 5.839, 8}, {13.181148, 6.614, 0},
	{12.821096, 5.081, 10}, {13.745479, 6.096, 3}, {12.181918, 5.744, 12}, {13.54071, 5.857, 6},
	{14.495068, 5.587, 17}, {11.733699, 6.535, 6}, {12.425479, 5.222, 8}, {12.571585, 4.915, 3},
	{13.428493, 5.782, 7}, {13.253699, 7.882, 3}, {12.405205, 7.695, 3}, {13.087705, 5.629, 9},
	{12.516712, 4.225, 10}, {13.375616, 6.912, 9}, {12.281096, 7.274, 8}, {13.44071, 4.996, 15},
	{12.670411, 5.067, 4}, {15.212877, 4.909, 10}, {13.376438, 6.172, 11}, {13.189891, 5.407, 6},
	{13.173425, 6.369, 9}, {13.874247, 5.438, 8}, {13.163288, 7.208, 5}, {11.248361, 5.896, 1},
	{11.381096, 6.618, 8}, {12.072329, 5.096, 9}, {14.171233, 4.421, 12}, {13.415027, 5.349, 17},
	{13.460548, 6.07, 8}, {13.151233, 5.394, 6}, {13.368219, 5.873, 26}, {14.402459, 6.327, 13},
	{14.629041, 5.104, 11}, {13.439178, 6.023, 11}, {13.989589, 5.788, 6}, {12.359563, 5.468, 6},
	{14.586301, 4.828, 14}, {12.508767, 6.961, 6}, {12.601096, 6.889, 4}, {11.547541, 7.206, 1},
	{13.572603, 5.7, 7}, {12.804658, 7.111, 4}, {14.631781, 4.972, 8}, {13.089344, 6.704, 4},
	{13.753151, 7.606, 7}, {11.77589, 5.135, 2}, {12.572877, 4.684, 10}, {12.951913, 5.014, 15},
	{12.342466, 6.331, 0}, {13.065479, 7.199, 8}, {14.074795, 6.957, 2}, {13.346995, 6.143, 10},
	{12.64, 5.842, 18}, {12.410959, 6.243, 5}, {13.941096, 5.298, 16}, {12.89153, 4.997, 9},
	{13.381096, 4.915, 13}, {13.794247, 7.143, 5}, {14.186027, 4.288, 18}, {13.471311, 3.77, 16},
	{13.387123, 6.607, 3}, {12.794247, 6.216, 7}, {12.444658, 5.84, 7}, {12.089344, 6.446, 2},
	{12.875616, 7.863, 4}, {14.565753, 3.972, 14}, {14.372329, 6.145, 16}, {12.663661, 5.49, 4},
	{12.607123, 4.911, 5}, {13.081644, 7.24, 11}, {11.956438, 6.645, 3}, {13.848634, 5.431, 4},
	{15.091781, 4.613, 11}, {14.550411, 6.542, 8}, {13.342466, 5.062, 7}, {14.378962, 5.54, 14},
	{13.033699, 6.715, 2}, {14.146027, 7.429, 20}, {13.548219, 5.981, 19}, {11.547268, 4.317, 6},
	{13.915616, 4.807, 11}, {13.679726, 5.957, 10}, {14.821644, 4.061, 12}, {14.912842, 5.378, 11},
	{13.50411, 6.268, 10}, {14.050685, 7.625, 7}, {14.745205, 4.283, 25}, {13.750546, 6.302, 6},
	{14.021918, 6.171, 9}, {14.763562, 5.023, 20}, {14.95863, 7.983, 12}, {14.703825, 5.538, 16},
	{14.154521, 5.993, 6}, {12.480274, 6.466, 18}, {14.883288, 6.069, 7}, {14.00765, 6.06, 10},
	{13.587397, 6.821, 13}, {15.512329, 5.416, 15}, {15.416438, 5.659, 23}, {14.736885, 5.033, 15},
	{14.34, 7.46, 6}, {16.210411, 3.458, 33}, {16.068219, 5.427, 28}, {15.828415, 4.987, 20},
	{14.292329, 6.132, 11}, {15.950959, 4.044, 21}, {15.691233, 7.962, 15}, {16.427596, 6.013, 22},
	{15.524932, 4.593, 14},
}
// odinfmt: enable
