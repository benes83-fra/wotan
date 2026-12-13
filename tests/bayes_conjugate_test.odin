package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Conjugate Bayesian models (wotan/bayes) and the distributions behind them
// (wotan/stats), on real data: wet days (>= 1 mm) at Potsdam in 2025, the
// yearly number of days of 30 °C or more since 1994 (with the days
// observed as exposures), the gaps in days between days with more than
// 20 mm of rain, the annual mean temperature since 1994, the Nile's annual
// flow, Potsdam's annual (mean daily maximum, rain in 100 mm, hot days)
// for 1893-2025, and the days with more than 20 mm of rain by month
// (DWD station 3987, SILSO-free).
//
// - distributions: Inverse_Gamma, Scaled_T and Beta_Binomial (pdf, logpdf,
//   cdf, sf, ppf, isf, mean, variance), Dirichlet, Mv_Normal, Mv_T,
//   Wishart, Inverse_Wishart and log_multigamma, against mpmath at 40
//   digits (densities by their formulas, cdfs by the regularized
//   incomplete gamma and beta functions, quantiles by bisection, the
//   beta-binomial by exact sums), crosschecked with scipy.stats.
// - conjugate models: posteriors, predictives and log evidences of the
//   binomial, Poisson (with and without exposures), exponential,
//   normal-mean, normal (normal-inverse-gamma, also the reference prior),
//   multivariate normal (normal-inverse-Wishart, also the reference prior)
//   and multinomial models, against the same formulas in mpmath. The
//   reference checked every log evidence against the chain rule of its
//   one-step predictives, the binomial's against quadrature over θ, the
//   normal-mean's against the n-variate normal density, and the marginal of
//   μ in the normal model against quadrature over σ².
// - highest-density intervals of distributions (mpmath solving equal
//   densities and the probability together) and summaries of draws (numpy
//   quantiles, ArviZ's hdi).
// - identities: the chain rule in wotan itself; the Jeffreys posterior's
//   interval is proportion_ci's Jeffreys interval; the reference prior's
//   interval for a normal mean is the t interval.
// - random draws: sample moments of every new distribution within 5
//   standard errors, and hdi_draws of 200 000 gamma draws near hdi_gamma.
// - ok = false and NaN for invalid input.
bayes_conjugate_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: conjugate models ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	against :: proc(passed, total: ^int, got: []f64, want: []f64, tol: f64, name: string) {
		worst, where_ := 0.0, -1
		if len(got) != len(want) {
			expect(
				passed,
				total,
				false,
				fmt.tprintf("%s (%d values, want %d)", name, len(got), len(want)),
			)
			return
		}
		for g, i in got {
			w := want[i]
			e: f64
			switch {
			case math.is_nan(w):
				e = 0 if math.is_nan(g) else math.inf_f64(1)
			case math.is_inf(w):
				e = 0 if g == w else math.inf_f64(1)
			case w == 0:
				e = abs(g)
			case:
				e = abs(g - w) / abs(w)
			}
			if math.is_nan(e) {e = math.inf_f64(1)}
			if e > worst {worst, where_ = e, i}
		}
		ok := worst <= tol
		expect(
			passed,
			total,
			ok,
			fmt.tprintf(
				"%s (%d values, worst %.1e%s)",
				name,
				len(got),
				worst,
				fmt.tprintf(" at %d", where_) if !ok else "",
			),
		)
	}

	// 1. univariate distributions against mpmath
	{
		got := make([dynamic]f64)
		defer delete(got)
		for q, i in _BY_INVGAMMA {
			d := st.Inverse_Gamma{q[0], q[1]}
			xs := _BY_INVGAMMA_X[i]
			for x in xs {append(&got, st.pdf(d, x))}
			for x in xs {append(&got, st.logpdf(d, x))}
			for x in xs {append(&got, st.cdf(d, x))}
			for x in xs {append(&got, st.sf(d, x))}
			for p in _BY_PS {append(&got, st.ppf(d, p))}
			for p in _BY_PS {append(&got, st.isf(d, p))}
			append(&got, st.mean(d), st.variance(d))
		}
		for q, i in _BY_SCALED_T {
			d := st.Scaled_T{q[0], q[1], q[2]}
			xs := _BY_SCALED_T_X[i]
			for x in xs {append(&got, st.pdf(d, x))}
			for x in xs {append(&got, st.logpdf(d, x))}
			for x in xs {append(&got, st.cdf(d, x))}
			for x in xs {append(&got, st.sf(d, x))}
			for p in _BY_PS {append(&got, st.ppf(d, p))}
			for p in _BY_PS {append(&got, st.isf(d, p))}
			append(&got, st.mean(d), st.variance(d))
		}
		for q, i in _BY_BETABINOM {
			d := st.Beta_Binomial{int(q[0]), q[1], q[2]}
			ks := _BY_BETABINOM_K[i]
			for k in ks {append(&got, st.pmf(d, k))}
			for k in ks {append(&got, st.logpmf(d, k))}
			for k in ks {append(&got, st.cdf(d, k))}
			for k in ks {append(&got, st.sf(d, k))}
			for p in _BY_PS {append(&got, st.ppf(d, p))}
			for p in _BY_PS {append(&got, st.isf(d, p))}
			append(&got, st.mean(d), st.variance(d))
		}
		against(
			&passed,
			&total,
			got[:],
			REF_BY_UNIVARIATE[:],
			1e-12,
			"inverse gamma, scaled t, beta-binomial: pdf, cdf, sf, ppf, isf, moments",
		)
	}

	// 2. multivariate distributions against mpmath
	{
		got := make([dynamic]f64)
		defer delete(got)
		for c in _BY_DIRICHLET {
			d := st.Dirichlet{c.alpha}
			append(&got, st.logpdf(d, c.x))
			m := st.dirichlet_mean(d)
			cv := st.dirichlet_covariance(d)
			append(&got, ..m)
			append(&got, ..cv)
			delete(m)
			delete(cv)
		}
		for c in _BY_MV {
			for x in c.xs {
				append(
					&got,
					st.mv_normal_logpdf(st.Mv_Normal{c.loc, c.scale}, x) if math.is_inf(c.df) else st.mv_t_logpdf(st.Mv_T{c.df, c.loc, c.scale}, x),
				)
			}
		}
		for c in _BY_WISHART {
			wd := st.Wishart{c.df, c.scale}
			iw := st.Inverse_Wishart{c.df, c.scale}
			for x in c.xs {append(&got, st.logpdf(wd, x))}
			for x in c.xs {append(&got, st.logpdf(iw, x))}
			m1 := st.wishart_mean(wd)
			m2 := st.inverse_wishart_mean(iw)
			append(&got, ..m1)
			append(&got, ..m2)
			delete(m1)
			delete(m2)
		}
		for q in _BY_MULTIGAMMA {append(&got, st.log_multigamma(q[0], int(q[1])))}
		against(
			&passed,
			&total,
			got[:],
			REF_BY_MULTIVARIATE[:],
			1e-12,
			"Dirichlet, multivariate normal and t, Wishart, inverse Wishart, log_multigamma",
		)
	}

	// 3. conjugate models against mpmath
	{
		got := make([dynamic]f64)
		defer delete(got)
		b01 :: proc(ok: bool) -> f64 {return 1 if ok else 0}
		k, n := _BY_WET[0], _BY_WET[1]
		for q in _BY_PRIOR_BINOMIAL {
			prior := st.Beta{q[0], q[1]}
			post, ok := by.binomial_posterior(prior, k, n)
			pred := by.binomial_predictive(post, 31)
			append(&got, post.a, post.b, b01(ok), by.binomial_log_evidence(prior, k, n))
			append(&got, st.pmf(pred, 8), st.cdf(pred, 8), st.mean(pred))
		}
		for q in _BY_PRIOR_POISSON {
			prior := st.Gamma{q[0], q[1]}
			p1, ok1 := by.poisson_posterior(prior, _BY_HOT[:])
			p2, ok2 := by.poisson_posterior(prior, _BY_HOT[:], _BY_HOT_DAYS[:])
			d1 := by.poisson_predictive(p1)
			d2 := by.poisson_predictive(p2, 3.65)
			append(&got, p1.shape, p1.scale, b01(ok1), p2.shape, p2.scale, b01(ok2))
			append(
				&got,
				by.poisson_log_evidence(prior, _BY_HOT[:]),
				by.poisson_log_evidence(prior, _BY_HOT[:], _BY_HOT_DAYS[:]),
			)
			append(&got, d1.n, d1.p, d2.n, d2.p)
		}
		for q in _BY_PRIOR_EXPONENTIAL {
			prior := st.Gamma{q[0], q[1]}
			p, ok := by.exponential_posterior(prior, _BY_GAPS[:])
			d := by.exponential_predictive(p)
			append(
				&got,
				p.shape,
				p.scale,
				b01(ok),
				by.exponential_log_evidence(prior, _BY_GAPS[:]),
			)
			append(&got, d.shape, d.loc, d.scale, st.sf(d, 100))
		}
		for q, i in _BY_PRIOR_NORMAL_MEAN {
			x := _BY_NILE[:] if i == 0 else _BY_TMEAN[:]
			prior := st.Normal{q[0], q[1]}
			p, ok := by.normal_mean_posterior(prior, x, q[2])
			d := by.normal_mean_predictive(p, q[2])
			append(
				&got,
				p.mu,
				p.sigma,
				b01(ok),
				by.normal_mean_log_evidence(prior, x, q[2]),
				d.mu,
				d.sigma,
			)
		}
		for q, i in _BY_PRIOR_NIG {
			x := _BY_NILE[:] if i < 2 else _BY_TMEAN[:]
			prior := by.Normal_Inverse_Gamma{q[0], q[1], q[2], q[3]}
			p, ok := by.normal_posterior(prior, x)
			pp := p.params
			append(&got, pp.mu, pp.kappa, pp.alpha, pp.beta, b01(ok))
			append(&got, p.mean.df, p.mean.loc, p.mean.scale, p.variance.shape, p.variance.scale)
			append(
				&got,
				p.predictive.df,
				p.predictive.loc,
				p.predictive.scale,
				by.normal_log_evidence(prior, x),
			)
		}
		annual := _by_annual_rows()
		defer delete(annual)
		for prior in _BY_PRIOR_NIW {
			p, ok := by.mv_normal_posterior(prior, annual)
			append(&got, ..p.params.mu)
			append(&got, p.params.kappa, p.params.nu)
			append(&got, ..p.params.psi)
			append(&got, p.mean.df)
			append(&got, ..p.mean.scale)
			append(&got, ..p.predictive.scale)
			append(&got, b01(ok), by.mv_normal_log_evidence(prior, annual))
			by.mv_normal_posterior_destroy(&p)
		}
		for a in _BY_PRIOR_DIRICHLET {
			prior := st.Dirichlet{a}
			p, ok := by.multinomial_posterior(prior, _BY_HEAVY[:])
			append(&got, ..p.alpha)
			append(&got, b01(ok), by.multinomial_log_evidence(prior, _BY_HEAVY[:]))
			m := st.dirichlet_mean(p)
			append(&got, ..m)
			delete(m)
			delete(p.alpha)
		}
		against(
			&passed,
			&total,
			got[:],
			REF_BY_CONJUGATE[:],
			1e-12,
			"posteriors, predictives and log evidences of the 7 conjugate models",
		)
	}

	// 4. highest-density intervals and draw summaries
	{
		got := make([dynamic]f64)
		defer delete(got)
		for c in _BY_HDI {
			q := c.q
			lo, hi: f64
			ok: bool
			switch c.kind {
			case "beta":
				lo, hi, ok = by.hdi(st.Beta{q[0], q[1]}, c.prob)
			case "gamma":
				lo, hi, ok = by.hdi(st.Gamma{q[0], q[1]}, c.prob)
			case "inverse_gamma":
				lo, hi, ok = by.hdi(st.Inverse_Gamma{q[0], q[1]}, c.prob)
			case "chi_squared":
				lo, hi, ok = by.hdi(st.Chi_Squared{q[0]}, c.prob)
			case "log_normal":
				lo, hi, ok = by.hdi(st.Log_Normal{q[0], q[1]}, c.prob)
			case "normal":
				lo, hi, ok = by.hdi(st.Normal{q[0], q[1]}, c.prob)
			case "student_t":
				lo, hi, ok = by.hdi(st.Student_T{q[0]}, c.prob)
			case "scaled_t":
				lo, hi, ok = by.hdi(st.Scaled_T{q[0], q[1], q[2]}, c.prob)
			}
			append(&got, lo, hi, f64(1 if ok else 0))
		}
		series := [4][]f64{_BY_NILE[:], _BY_GAPS[:], _BY_TMEAN[:], nil}
		hot := make([]f64, len(_BY_HOT))
		defer delete(hot)
		for v, i in _BY_HOT {hot[i] = f64(v)}
		series[3] = hot
		for prob, i in _BY_SUMMARY_PROB {
			s, ok := by.summarize_draws(series[i], prob)
			append(
				&got,
				s.mean,
				s.sd,
				s.median,
				s.lower,
				s.upper,
				s.hdi_lower,
				s.hdi_upper,
				f64(1 if ok else 0),
			)
		}
		against(
			&passed,
			&total,
			got[:],
			REF_BY_SUMMARY[:],
			1e-12,
			"highest-density intervals of 8 families, summaries of draws",
		)
	}

	// 5. identities
	{
		ok := true
		bad := ""
		check :: proc(ok: ^bool, bad: ^string, c: bool, name: string) {
			if !c && ok^ {ok^, bad^ = false, name}
		}
		close :: proc(a, b, tol: f64) -> bool {return abs(a - b) <= tol * max(1, abs(b))}
		// the chain rule: log p(x_1..x_n) = Σ log p(x_i | x_<i)
		{
			prior := st.Gamma{2, 5}
			s := 0.0
			cur := prior
			for y, i in _BY_HOT {
				s += st.logpmf(by.poisson_predictive(cur), f64(y))
				cur, _ = by.poisson_posterior(cur, _BY_HOT[i:i + 1])
			}
			check(
				&ok,
				&bad,
				close(s, by.poisson_log_evidence(prior, _BY_HOT[:]), 1e-12),
				"poisson chain rule",
			)
			eprior := st.Gamma{1, 30}
			s, cur = 0, eprior
			for x, i in _BY_GAPS {
				s += st.logpdf(by.exponential_predictive(cur), x)
				cur, _ = by.exponential_posterior(cur, _BY_GAPS[i:i + 1])
			}
			check(
				&ok,
				&bad,
				close(s, by.exponential_log_evidence(eprior, _BY_GAPS[:]), 1e-12),
				"exponential chain rule",
			)
			nprior := st.Normal{1000, 200}
			ncur := nprior
			s = 0
			for x, i in _BY_NILE {
				s += st.logpdf(by.normal_mean_predictive(ncur, 170), x)
				ncur, _ = by.normal_mean_posterior(ncur, _BY_NILE[i:i + 1], 170)
			}
			check(
				&ok,
				&bad,
				close(s, by.normal_mean_log_evidence(nprior, _BY_NILE[:], 170), 1e-12),
				"normal mean chain rule",
			)
			gprior := by.Normal_Inverse_Gamma{1000, 2, 3, 2 * 150 * 150}
			g := by.normal_inverse_gamma_marginals(gprior)
			s = 0
			for x, i in _BY_NILE {
				s += st.logpdf(g.predictive, x)
				g, _ = by.normal_posterior(g.params, _BY_NILE[i:i + 1])
			}
			check(
				&ok,
				&bad,
				close(s, by.normal_log_evidence(gprior, _BY_NILE[:]), 1e-12),
				"normal chain rule",
			)
			annual := _by_annual_rows()
			defer delete(annual)
			wprior := _BY_PRIOR_NIW[0]
			s = 0
			wcur, okc := by.normal_inverse_wishart_marginals(
				by.Normal_Inverse_Wishart {
					clone_f64(wprior.mu),
					wprior.kappa,
					wprior.nu,
					clone_f64(wprior.psi),
				},
			)
			check(&ok, &bad, okc, "niw prior")
			for i in 0 ..< len(annual) {
				s += st.logpdf(wcur.predictive, annual[i])
				next, okn := by.mv_normal_posterior(wcur.params, annual[i:i + 1])
				check(&ok, &bad, okn, "niw steps")
				by.mv_normal_posterior_destroy(&wcur)
				wcur = next
			}
			by.mv_normal_posterior_destroy(&wcur)
			check(
				&ok,
				&bad,
				close(s, by.mv_normal_log_evidence(wprior, annual), 1e-12),
				"multivariate normal chain rule",
			)
			// binomial and multinomial: one outcome at a time
			bprior := st.Beta{30, 60}
			bcur := bprior
			s = _log_choose(_BY_WET[1], _BY_WET[0])
			for i in 0 ..< _BY_WET[1] {
				succ := 1 if i < _BY_WET[0] else 0
				s += st.logpmf(by.binomial_predictive(bcur, 1), f64(succ))
				bcur, _ = by.binomial_posterior(bcur, succ, 1)
			}
			check(
				&ok,
				&bad,
				close(s, by.binomial_log_evidence(bprior, _BY_WET[0], _BY_WET[1]), 1e-12),
				"binomial chain rule",
			)
		}
		// Jeffreys' posterior interval is proportion_ci's Jeffreys interval
		{
			post, _ := by.binomial_posterior(st.Beta{0.5, 0.5}, _BY_WET[0], _BY_WET[1])
			lo, hi, _ := st.proportion_ci(_BY_WET[0], _BY_WET[1], 0.95, .Jeffreys)
			check(
				&ok,
				&bad,
				lo == st.ppf(post, 0.025) && hi == st.isf(post, 0.025),
				"Jeffreys interval",
			)
		}
		// the reference prior's interval for a normal mean is the t interval
		{
			p, _ := by.normal_posterior(by.NORMAL_REFERENCE_PRIOR, _BY_NILE[:])
			t, _ := st.t_test_one_sample(_BY_NILE[:])
			check(
				&ok,
				&bad,
				close(st.ppf(p.mean, 0.025), t.ci_low, 1e-13) &&
				close(st.isf(p.mean, 0.025), t.ci_high, 1e-13),
				"reference prior t interval",
			)
		}
		// symmetric highest-density intervals are equal-tailed; a flat density starts at 0
		{
			prob := 0.9 // a variable: the constant 0.5 * (1 - 0.9) folds to exactly 0.05
			lo, hi, _ := by.hdi(st.Normal{3, 2}, prob)
			t := 0.5 * (1 - prob)
			check(
				&ok,
				&bad,
				lo == st.ppf(st.Normal{3, 2}, t) && hi == st.isf(st.Normal{3, 2}, t),
				"normal hdi",
			)
			lo, hi, _ = by.hdi(st.Beta{1, 1}, 0.9)
			check(&ok, &bad, lo == 0 && close(hi, 0.9, 1e-15), "flat hdi")
		}
		expect(
			&passed,
			&total,
			ok,
			fmt.tprintf(
				"identities: chain rules of 6 models, Jeffreys and t intervals, symmetric hdi%s",
				fmt.tprintf(" (%s)", bad) if !ok else "",
			),
		)
	}

	// 6. random draws: sample moments within 5 standard errors
	{
		ok := true
		bad := ""
		N :: 200_000
		near :: proc(ok: ^bool, bad: ^string, mean, want, sd: f64, n: int, name: string) {
			if !(abs(mean - want) <= 5 * sd / math.sqrt(f64(n))) && ok^ {ok^, bad^ = false, name}
		}
		moments :: proc(x: []f64) -> (m, v: f64) {
			for e in x {m += e}
			m /= f64(len(x))
			for e in x {v += (e - m) * (e - m)}
			return m, v / f64(len(x) - 1)
		}
		{
			d := st.Inverse_Gamma{6, 10}
			x := st.sample(d, N)
			defer delete(x)
			m, _ := moments(x)
			near(&ok, &bad, m, st.mean(d), math.sqrt(st.variance(d)), N, "inverse gamma")
		}
		{
			d := st.Scaled_T{7, 10, 2}
			x := st.sample(d, N)
			defer delete(x)
			m, v := moments(x)
			near(&ok, &bad, m, 10, math.sqrt(st.variance(d)), N, "scaled t mean")
			near(&ok, &bad, v, st.variance(d), 3 * st.variance(d), N, "scaled t variance")
		}
		{
			d := st.Beta_Binomial{31, 2.5, 4}
			x := st.sample(d, N)
			defer delete(x)
			xf := make([]f64, N)
			defer delete(xf)
			for v, i in x {xf[i] = f64(v)}
			m, v := moments(xf)
			near(&ok, &bad, m, st.mean(d), math.sqrt(st.variance(d)), N, "beta-binomial mean")
			near(&ok, &bad, v, st.variance(d), 2 * st.variance(d), N, "beta-binomial variance")
		}
		{
			alpha := []f64{0.05, 1.5, 3}
			d := st.Dirichlet{alpha}
			x, _ := st.sample(d, N)
			defer delete(x)
			mean := st.dirichlet_mean(d)
			cv := st.dirichlet_covariance(d)
			defer delete(mean)
			defer delete(cv)
			for j in 0 ..< 3 {
				s := 0.0
				for i in 0 ..< N {s += x[i * 3 + j]}
				near(&ok, &bad, s / N, mean[j], math.sqrt(cv[j * 3 + j]), N, "dirichlet mean")
			}
			for i in 0 ..< N {if !(abs(x[i * 3] + x[i * 3 + 1] + x[i * 3 + 2] - 1) < 1e-14) {ok, bad = false, "dirichlet sum"}}
		}
		{
			loc := []f64{9.5, 6, 10}
			sc := []f64{0.6, 0.5, 3, 0.5, 1.2, -1, 3, -1, 40}
			for df in ([]f64{math.INF_F64, 5}) {
				x: []f64
				if math.is_inf(
					df,
				) {x, _ = st.sample(st.Mv_Normal{loc, sc}, N)} else {x, _ = st.sample(st.Mv_T{df, loc, sc}, N)}
				defer delete(x)
				f := 1.0 if math.is_inf(df) else df / (df - 2)
				for j in 0 ..< 3 {
					col := make([]f64, N)
					defer delete(col)
					for i in 0 ..< N {col[i] = x[i * 3 + j]}
					m, v := moments(col)
					near(&ok, &bad, m, loc[j], math.sqrt(f * sc[j * 3 + j]), N, "mv mean")
					if math.is_inf(
						df,
					) {near(&ok, &bad, v, sc[j * 3 + j], math.SQRT_TWO * sc[j * 3 + j], N, "mv variance")}
				}
				// the covariance of the first two coordinates
				c := 0.0
				for i in 0 ..< N {c += (x[i * 3] - loc[0]) * (x[i * 3 + 1] - loc[1])}
				near(
					&ok,
					&bad,
					c / N,
					f * sc[1],
					3 * f * math.sqrt(sc[0] * sc[4]),
					N,
					"mv covariance",
				)
			}
		}
		{
			sc := []f64{2, 0.5, 0.1, 0.5, 1, 0.2, 0.1, 0.2, 0.5}
			for inverse in ([]bool{false, true}) {
				df := 8.5
				x: []f64
				if inverse {x, _ = st.sample(st.Inverse_Wishart{df, sc}, 50_000)} else {x, _ = st.sample(st.Wishart{df, sc}, 50_000)}
				defer delete(x)
				mean :=
					st.inverse_wishart_mean(st.Inverse_Wishart{df, sc}) if inverse else st.wishart_mean(st.Wishart{df, sc})
				defer delete(mean)
				for e in 0 ..< 9 {
					col := make([]f64, 50_000)
					defer delete(col)
					for i in 0 ..< 50_000 {col[i] = x[i * 9 + e]}
					m, v := moments(col)
					near(
						&ok,
						&bad,
						m,
						mean[e],
						math.sqrt(v),
						50_000,
						"wishart mean" if !inverse else "inverse wishart mean",
					)
				}
			}
		}
		{
			d := st.Gamma{3, 1.5}
			x := st.sample(d, N)
			defer delete(x)
			lo, hi, _ := by.hdi_draws(x, 0.9)
			wlo, whi, _ := by.hdi(d, 0.9)
			if !(abs(lo - wlo) < 0.02 && abs(hi - whi) < 0.03) {ok, bad = false, "hdi of draws"}
		}
		expect(
			&passed,
			&total,
			ok,
			fmt.tprintf(
				"draws: moments of 8 distributions within 5 standard errors, hdi of draws%s",
				fmt.tprintf(" (%s)", bad) if !ok else "",
			),
		)
	}

	// 7. invalid input
	{
		_, a := by.binomial_posterior(st.Beta{1, 1}, 5, 3)
		_, b := by.binomial_posterior(st.Beta{0, 0}, 0, 10) // Beta(0, 10): improper
		_, c := by.poisson_posterior(st.Gamma{1, 1}, []int{1, -2})
		_, d := by.exponential_posterior(st.Gamma{1, 1}, []f64{1, math.nan_f64()})
		_, e := by.normal_posterior(by.NORMAL_REFERENCE_PRIOR, []f64{5})
		_, f := by.mv_normal_posterior({kappa = 0, nu = -1}, [][]f64{{1, 2}, {3, 4}})
		_, _, g := by.hdi(st.Beta{0.5, 0.5})
		_, h := by.summarize_draws([]f64{1})
		_, i := by.multinomial_posterior(st.Dirichlet{[]f64{0, 1}}, []int{0, 3})
		_, j := st.sample(st.Mv_Normal{[]f64{0, 0}, []f64{1, 2, 2, 1}}, 3)
		nans :=
			math.is_nan(st.logpdf(st.Wishart{0.5, []f64{1, 0, 0, 1}}, []f64{1, 0, 0, 1})) &&
			math.is_nan(by.normal_log_evidence(by.NORMAL_REFERENCE_PRIOR, _BY_NILE[:])) &&
			math.is_inf(st.logpdf(st.Dirichlet{[]f64{2, 2}}, []f64{0.5, 0.6})) &&
			math.is_inf(st.logpdf(st.Wishart{3, []f64{1, 0, 0, 1}}, []f64{1, 2, 2, 1}))
		ok := !a && !b && !c && !d && !e && !f && !g && !h && !i && !j && nans
		expect(&passed, &total, ok, "ok = false and NaN for invalid input")
	}

	fmt.printf("Bayes conjugate models: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
_By_Dirichlet :: struct {
	alpha, x: []f64,
}

@(private = "file")
_By_Mv :: struct {
	loc, scale: []f64,
	df:         f64,
	xs:         [][]f64,
}

@(private = "file")
_By_Wishart :: struct {
	df:    f64,
	scale: []f64,
	xs:    [][]f64,
}

@(private = "file")
_By_Hdi :: struct {
	kind: string,
	q:    []f64,
	prob: f64,
}

// the annual rows as slices of _BY_ANNUAL; free the outer slice
@(private = "file")
_by_annual_rows :: proc() -> [][]f64 {
	r := make([][]f64, len(_BY_ANNUAL))
	for i in 0 ..< len(_BY_ANNUAL) {r[i] = _BY_ANNUAL[i][:]}
	return r
}

@(private = "file")
clone_f64 :: proc(x: []f64) -> []f64 {
	if x == nil {return nil}
	c := make([]f64, len(x))
	copy(c, x)
	return c
}

@(private = "file")
_log_choose :: proc(n, k: int) -> f64 {
	return st.log_gamma(f64(n + 1)) - st.log_gamma(f64(k + 1)) - st.log_gamma(f64(n - k + 1))
}

// odinfmt: disable
@(private = "file")
_BY_WET := [2]int{98, 365}

@(private = "file")
_BY_HOT := [32]int{
	20, 19, 6, 11, 10, 12, 11, 10, 7, 25, 6, 9, 20, 12, 16, 6,
	18, 7, 10, 13, 15, 23, 15, 6, 33, 28, 20, 11, 21, 15, 22, 14,
}

@(private = "file")
_BY_HOT_DAYS := [32]f64{
	3.65, 3.65, 3.66, 3.65, 3.65, 3.65, 3.66, 3.65, 3.65, 3.65, 3.66, 3.65, 3.65, 3.65, 3.66, 3.65,
	3.65, 3.65, 3.66, 3.65, 3.65, 3.65, 3.66, 3.65, 3.65, 3.65, 3.66, 3.65, 3.65, 3.65, 3.66, 3.65,
}

@(private = "file")
_BY_GAPS := [343]f64{
	113, 226, 35, 298, 159, 260, 39, 10, 374, 194, 85, 14, 19, 1, 9, 70, 205, 1, 52, 742,
	9, 265, 145, 253, 55, 65, 230, 135, 295, 127, 239, 322, 20, 18, 1, 9, 2, 52, 262, 259,
	25, 101, 20, 57, 22, 240, 29, 24, 1417, 14, 51, 46, 173, 131, 31, 22, 293, 55, 315, 368,
	457, 200, 81, 23, 18, 11, 263, 8, 67, 344, 5, 736, 22, 353, 153, 156, 8, 20, 23, 121,
	203, 22, 8, 25, 14, 671, 387, 7, 67, 243, 35, 2, 36, 23, 121, 490, 46, 129, 298, 9,
	68, 219, 59, 75, 247, 3, 42, 221, 110, 19, 27, 329, 45, 35, 227, 71, 60, 16, 32, 219,
	351, 38, 29, 55, 325, 281, 91, 12, 689, 308, 1, 355, 52, 12, 97, 62, 212, 1, 5, 295,
	262, 48, 87, 349, 67, 73, 182, 387, 8, 353, 42, 42, 1, 11, 279, 16, 23, 11, 262, 52,
	17, 9, 30, 61, 265, 91, 246, 39, 42, 3, 256, 37, 44, 24, 1, 74, 228, 25, 51, 50,
	164, 15, 45, 14, 39, 115, 18, 277, 219, 214, 216, 58, 1, 339, 337, 9, 53, 2, 277, 69,
	23, 254, 123, 61, 101, 66, 34, 95, 223, 406, 15, 24, 327, 23, 409, 195, 195, 63, 10, 294,
	617, 20, 26, 78, 341, 33, 279, 43, 248, 22, 48, 7, 117, 149, 137, 64, 272, 6, 397, 1,
	741, 265, 131, 104, 202, 124, 718, 185, 29, 1, 11, 72, 202, 98, 35, 396, 263, 1, 21, 304,
	37, 41, 8, 35, 7, 378, 544, 91, 49, 5, 435, 29, 570, 93, 8, 5, 372, 18, 238, 48,
	25, 8, 41, 447, 183, 72, 331, 8, 343, 195, 109, 21, 18, 6, 48, 12, 3, 642, 160, 262,
	65, 1, 279, 27, 1, 25, 114, 204, 322, 31, 109, 255, 35, 319, 64, 91, 190, 65, 153, 177,
	7, 25, 2, 350, 335, 90, 356, 27, 276, 1, 9, 118, 239, 56, 300, 1, 150, 184, 2, 47,
	17, 115, 287,
}

@(private = "file")
_BY_TMEAN := [32]f64{
	9.842465753424658, 9.18520547945206, 7.353278688524597, 9.300000000000004, 9.452876712328761, 10.21452054794521, 10.407923497267758, 9.304931506849313, 9.747123287671238, 9.772054794520551, 9.380327868852458, 9.498904109589041,
	10.167397260273974, 10.523835616438351, 10.259836065573769, 9.648219178082199, 8.331780821917805, 10.192876712328758, 9.594262295081972, 9.421917808219177, 10.976438356164387, 10.720547945205483, 10.313114754098356, 10.110958904109589,
	11.252876712328773, 11.309863013698632, 11.103825136612024, 9.876986301369861, 11.042739726027392, 11.182465753424653, 11.778961748633881, 10.66630136986301,
}

@(private = "file")
_BY_NILE := [100]f64{
	1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960,
	1180, 799, 958, 1140, 1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840, 874, 694,
	940, 833, 701, 916, 692, 1020, 1050, 969, 831, 726, 456, 824, 702, 1120, 1100, 832,
	764, 821, 768, 845, 864, 862, 698, 845, 744, 796, 1040, 759, 781, 865, 845, 944,
	984, 897, 822, 1010, 771, 676, 649, 846, 812, 742, 801, 1040, 860, 874, 848, 890,
	744, 749, 838, 1050, 918, 986, 797, 923, 975, 815, 1020, 906, 901, 1170, 912, 746,
	919, 718, 714, 740,
}

@(private = "file")
_BY_ANNUAL := [133][3]f64{
	{12.623562, 4.987, 9},
	{12.627945, 6.245, 5},
	{12.506849, 5.514, 8},
	{12.353825, 5.856, 4},
	{12.461644, 5.219, 4},
	{13.196164, 6.395, 6},
	{13.198082, 6.175, 2},
	{13.092603, 5.965, 10},
	{12.811781, 5.929, 7},
	{11.330959, 5.863, 4},
	{13.150411, 5.811, 2},
	{13.00765, 4.508, 7},
	{12.49863, 7.329, 5},
	{13.419452, 6.17, 10},
	{12.516438, 7.013, 3},
	{12.621038, 4.437, 8},
	{12.298904, 7.382, 1},
	{13.544658, 5.759, 6},
	{14.490685, 4.074, 22},
	{12.662022, 5.581, 2},
	{13.74274, 4.804, 1},
	{13.708767, 6.879, 7},
	{12.685753, 5.839, 8},
	{13.181148, 6.614, 0},
	{12.821096, 5.081, 10},
	{13.745479, 6.096, 3},
	{12.181918, 5.744, 12},
	{13.54071, 5.857, 6},
	{14.495068, 5.587, 17},
	{11.733699, 6.535, 6},
	{12.425479, 5.222, 8},
	{12.571585, 4.915, 3},
	{13.428493, 5.782, 7},
	{13.253699, 7.882, 3},
	{12.405205, 7.695, 3},
	{13.087705, 5.629, 9},
	{12.516712, 4.225, 10},
	{13.375616, 6.912, 9},
	{12.281096, 7.274, 8},
	{13.44071, 4.996, 15},
	{12.670411, 5.067, 4},
	{15.212877, 4.909, 10},
	{13.376438, 6.172, 11},
	{13.189891, 5.407, 6},
	{13.173425, 6.369, 9},
	{13.874247, 5.438, 8},
	{13.163288, 7.208, 5},
	{11.248361, 5.896, 1},
	{11.381096, 6.618, 8},
	{12.072329, 5.096, 9},
	{14.171233, 4.421, 12},
	{13.415027, 5.349, 17},
	{13.460548, 6.07, 8},
	{13.151233, 5.394, 6},
	{13.368219, 5.873, 26},
	{14.402459, 6.327, 13},
	{14.629041, 5.104, 11},
	{13.439178, 6.023, 11},
	{13.989589, 5.788, 6},
	{12.359563, 5.468, 6},
	{14.586301, 4.828, 14},
	{12.508767, 6.961, 6},
	{12.601096, 6.889, 4},
	{11.547541, 7.206, 1},
	{13.572603, 5.7, 7},
	{12.804658, 7.111, 4},
	{14.631781, 4.972, 8},
	{13.089344, 6.704, 4},
	{13.753151, 7.606, 7},
	{11.77589, 5.135, 2},
	{12.572877, 4.684, 10},
	{12.951913, 5.014, 15},
	{12.342466, 6.331, 0},
	{13.065479, 7.199, 8},
	{14.074795, 6.957, 2},
	{13.346995, 6.143, 10},
	{12.64, 5.842, 18},
	{12.410959, 6.243, 5},
	{13.941096, 5.298, 16},
	{12.89153, 4.997, 9},
	{13.381096, 4.915, 13},
	{13.794247, 7.143, 5},
	{14.186027, 4.288, 18},
	{13.471311, 3.77, 16},
	{13.387123, 6.607, 3},
	{12.794247, 6.216, 7},
	{12.444658, 5.84, 7},
	{12.089344, 6.446, 2},
	{12.875616, 7.863, 4},
	{14.565753, 3.972, 14},
	{14.372329, 6.145, 16},
	{12.663661, 5.49, 4},
	{12.607123, 4.911, 5},
	{13.081644, 7.24, 11},
	{11.956438, 6.645, 3},
	{13.848634, 5.431, 4},
	{15.091781, 4.613, 11},
	{14.550411, 6.542, 8},
	{13.342466, 5.062, 7},
	{14.378962, 5.54, 14},
	{13.033699, 6.715, 2},
	{14.146027, 7.429, 20},
	{13.548219, 5.981, 19},
	{11.547268, 4.317, 6},
	{13.915616, 4.807, 11},
	{13.679726, 5.957, 10},
	{14.821644, 4.061, 12},
	{14.912842, 5.378, 11},
	{13.50411, 6.268, 10},
	{14.050685, 7.625, 7},
	{14.745205, 4.283, 25},
	{13.750546, 6.302, 6},
	{14.021918, 6.171, 9},
	{14.763562, 5.023, 20},
	{14.95863, 7.983, 12},
	{14.703825, 5.538, 16},
	{14.154521, 5.993, 6},
	{12.480274, 6.466, 18},
	{14.883288, 6.069, 7},
	{14.00765, 6.06, 10},
	{13.587397, 6.821, 13},
	{15.512329, 5.416, 15},
	{15.416438, 5.659, 23},
	{14.736885, 5.033, 15},
	{14.34, 7.46, 6},
	{16.210411, 3.458, 33},
	{16.068219, 5.427, 28},
	{15.828415, 4.987, 20},
	{14.292329, 6.132, 11},
	{15.950959, 4.044, 21},
	{15.691233, 7.962, 15},
	{16.427596, 6.013, 22},
	{15.524932, 4.593, 14},
}

@(private = "file")
_BY_HEAVY := [12]int{4, 5, 6, 13, 39, 63, 75, 65, 35, 15, 19, 5}

@(private = "file")
_BY_INVGAMMA := [5][2]f64{
	{0.5, 1},
	{3, 2},
	{51.5, 1200000},
	{1000.5, 5},
	{2.5, 0.01},
}

@(private = "file")
_BY_INVGAMMA_X := [5][5]f64{
	{0.04, 0.6, 2, 6, 60},
	{0.013333333333333332, 0.19999999999999998, 0.6666666666666666, 2, 20},
	{466.0194174757282, 6990.291262135923, 23300.97087378641, 69902.91262135922, 699029.1262135922},
	{9.995002498750625e-05, 0.0014992503748125937, 0.004997501249375313, 0.014992503748125937, 0.14992503748125938},
	{8e-05, 0.0012, 0.004, 0.012, 0.12},
}

@(private = "file")
_BY_PS := [7]f64{1e-12, 0.001, 0.025, 0.5, 0.975, 0.999, 0.999999999}

@(private = "file")
_BY_SCALED_T := [5][3]f64{
	{1, 0, 1},
	{3.5, 10, 2},
	{99, -5, 0.01},
	{math.INF_F64, 1, 2},
	{0.7, 3, 0.5},
}

@(private = "file")
_BY_SCALED_T_X := [5][5]f64{
	{-30, -2, 0, 1.5, 50},
	{-50, 6, 10, 13, 110},
	{-5.3, -5.02, -5, -4.985, -4.5},
	{-59, -3, 1, 4, 101},
	{-12, 2, 3, 3.75, 28},
}

@(private = "file")
_BY_BETABINOM := [5][3]f64{
	{10, 1, 1},
	{365, 100.5, 200.5},
	{50, 0.3, 0.7},
	{1000, 2, 3},
	{31, 0.5, 0.7},
}

@(private = "file")
_BY_BETABINOM_K := [5][6]f64{
	{0, 1, 2, 5, 9, 10},
	{0, 1, 91, 182, 364, 365},
	{0, 1, 12, 25, 49, 50},
	{0, 1, 250, 500, 999, 1000},
	{0, 1, 7, 15, 30, 31},
}

@(private = "file")
_BY_DIRICHLET := []_By_Dirichlet{
	{alpha = []f64{1, 1, 1}, x = []f64{0.2, 0.3, 0.5}},
	{alpha = []f64{0.5, 2, 3.5}, x = []f64{0.05, 0.25, 0.7}},
	{alpha = []f64{100, 200, 50, 20}, x = []f64{0.27, 0.54, 0.135, 0.055}},
	{alpha = []f64{0.1, 0.2}, x = []f64{0.999, 0.001}},
}

@(private = "file")
_BY_MV := []_By_Mv{
	{loc = []f64{9.5, 6, 10}, scale = []f64{0.6, 0.5, 3, 0.5, 1.2, -1, 3, -1, 40}, df = math.INF_F64, xs = [][]f64{{9, 5.5, 7}, {12, 3, 30}, {9.5, 6, 10}}},
	{loc = []f64{9.5, 6, 10}, scale = []f64{0.6, 0.5, 3, 0.5, 1.2, -1, 3, -1, 40}, df = 4.5, xs = [][]f64{{9, 5.5, 7}, {12, 3, 30}, {9.5, 6, 10}}},
	{loc = []f64{0, 0}, scale = []f64{1, 0.9, 0.9, 1}, df = 1, xs = [][]f64{{1, -1}, {0.5, 0.4}}},
}

@(private = "file")
_BY_WISHART := []_By_Wishart{
	{df = 5, scale = []f64{2, 0.5, 0.1, 0.5, 1, 0.2, 0.1, 0.2, 0.5}, xs = [][]f64{{8, 2, 0.3, 2, 6, 1, 0.3, 1, 2.5}, {1, 0, 0, 0, 1, 0, 0, 0, 1}}},
	{df = 3.5, scale = []f64{0.6, 0.5, 0.5, 1.2}, xs = [][]f64{{0.4, 0.1, 0.1, 0.9}, {3, -1, -1, 2}}},
	{df = 40, scale = []f64{0.6, 0.5, 3, 0.5, 1.2, -1, 3, -1, 40}, xs = [][]f64{{25, 20, 120, 20, 50, -40, 120, -40, 1600}}},
}

@(private = "file")
_BY_MULTIGAMMA := [4][2]f64{
	{2.5, 1},
	{3, 3},
	{0.75, 2},
	{50.25, 4},
}

@(private = "file")
_BY_HDI := []_By_Hdi{
	{"beta", []f64{99.5, 268.5}, 0.95},
	{"beta", []f64{0.5, 30}, 0.9},
	{"beta", []f64{3, 1}, 0.8},
	{"beta", []f64{2, 5}, 0.5},
	{"beta", []f64{0.5, 0.5}, 0.95},
	{"gamma", []f64{0.7, 2}, 0.95},
	{"gamma", []f64{3, 1.5}, 0.95},
	{"gamma", []f64{426, 0.0303}, 0.99},
	{"inverse_gamma", []f64{3, 2}, 0.95},
	{"inverse_gamma", []f64{50, 1200000}, 0.9},
	{"chi_squared", []f64{4}, 0.95},
	{"log_normal", []f64{0, 0.5}, 0.95},
	{"normal", []f64{1, 2}, 0.95},
	{"student_t", []f64{3}, 0.9},
	{"scaled_t", []f64{5, 10, 2}, 0.95},
}

@(private = "file")
_BY_SUMMARY_PROB := [4]f64{0.95, 0.9, 0.5, 0.95}

@(private = "file")
_BY_PRIOR_BINOMIAL := [4][2]f64{
	{1, 1},
	{0.5, 0.5},
	{0, 0},
	{30, 60},
}

@(private = "file")
_BY_PRIOR_POISSON := [3][2]f64{
	{2, 5},
	{0.5, 1e+300},
	{13, 1},
}

@(private = "file")
_BY_PRIOR_EXPONENTIAL := [2][2]f64{
	{1, 30},
	{2, 0.05},
}

@(private = "file")
_BY_PRIOR_NORMAL_MEAN := [2][3]f64{
	{1000, 200, 170},
	{8, 2, 0.7},
}

@(private = "file")
_BY_PRIOR_NIG := [3][4]f64{
	{1000, 2, 3, 45000},
	{0, 0, -0.5, 0},
	{9, 1, 2, 1},
}

@(private = "file")
_BY_PRIOR_NIW := []by.Normal_Inverse_Wishart{
	{mu = []f64{9, 5, 8}, kappa = 1, nu = 5, psi = []f64{1, 0, 0, 0, 1, 0, 0, 0, 50}},
	{kappa = 0, nu = -1},
}

@(private = "file")
_BY_PRIOR_DIRICHLET := [][]f64{
	[]f64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
	[]f64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5},
	[]f64{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
}

// the reference values, flattened in the order the test computes them
@(private = "file")
REF_BY_UNIVARIATE := [560]f64{
	9.79429158188584e-10, 0.22928415939701224, 0.12098536225957167, 0.03249494262045686,
	0.0011938779926721316, -20.744051205622398, -1.4727931739423807, -2.112085713764618,
	-3.426670813433449, -6.730548452924518, 1.5374597944280357e-12, 0.06788915486182902,
	0.3173105078629141, 0.563702861650773, 0.8551321405847059, 0.9999999999984626,
	0.932110845138171, 0.6826894921370859, 0.43629713834922695, 0.14486785941529412,
	0.039335909221782955, 0.18471371760525424, 0.3980981904108257, 4.396218676635465,
	2036.5165394393366, 1273238.8780683891, 1.273239616754513e+18, 1.2732395447351627e+24,
	1273238.8780683912, 2036.5165394393398, 4.396218676635465, 0.39809819041082584,
	0.18471371760525426, 0.0535835426049942, math.INF_F64, math.INF_F64,
	9.08098084103612e-58, 0.11349982440621208, 1.008188134449245, 0.09196986029286058,
	2.262093545089899e-05, -131.34375318473488, -2.1759539891437085, 0.008154793552548202,
	-2.386294361119891, -10.696634733096074, 8.180326919004665e-62, 0.002769395715511574,
	0.4231900811268435, 0.9196986029286058, 0.9998453469297354, 1,
	0.9972306042844884, 0.5768099188731565, 0.08030139707139419, 0.00015465307026467164,
	0.058733055992991084, 0.17811227671161706, 0.27682857612446415, 0.7479262863802243,
	3.23273011015803, 10.496848507721339, 1100.1423357723888, 11005.924153896027,
	10.496848507721342, 3.232730110158031, 0.7479262863802243, 0.2768285761244642,
	0.17811227671161706, 0.07498419729843894, 1, 1,
	0, 2.2498357603924097e-29, 0.00012266959467668732, 8.925822980071568e-15,
	1.4470982386628519e-60, -2327.1248082541238, -65.96411047865644, -9.006016039101421,
	-32.349827860843845, -137.78554524303124, 0, 1.2936150794075274e-27,
	0.4814676707613893, 0.9999999999820742, 1, 1,
	1, 0.5185323292386107, 1.7925754827699786e-11, 2.030555688322318e-56,
	10072.7420378963, 15676.084697597247, 18048.54859931109, 23452.591676171865,
	31246.499345001233, 37343.228390364275, 62058.836317009205, 75830.46391176418,
	37343.228390364275, 31246.499345001233, 23452.591676171865, 18048.54859931109,
	15676.084697597249, 11237.762882540017, 23762.37623762376, 11407081.302189626,
	0, 0, 2524.814803098894, 1.7366502194720386e-185,
	0, -45098.77503707, -1120.887313473863, 7.833922993712193,
	-425.4262841073997, -2431.3152547409363, 0, 0,
	0.4957958067483731, 1, 1, 1,
	1, 0.5042041932516269, 3.900643157895462e-190, 0,
	0.004034144958609289, 0.004540903222357227, 0.00470173754204544, 0.004999166706813224,
	0.005322220400070692, 0.0055212235721434095, 0.006080613983236293, 0.006298151798660882,
	0.0055212235721434095, 0.005322220400070692, 0.004999166706813224, 0.00470173754204544,
	0.004540903222357227, 0.004159663705283715, 0.0050025012506253125, 2.5062612681530114e-08,
	8.486695261164895e-46, 30.2070807518941, 152.55190168673423, 17.27099549298142,
	0.011562140227627032, -103.78041460392677, 3.408076358882157, 5.027504877074715,
	2.8490285334029974, -4.460019292076162, 5.4969224674552144e-52, 0.0051773442519659,
	0.41588018699550794, 0.8930721407359578, 0.9994315549374843, 1,
	0.9948226557480341, 0.5841198130044921, 0.10692785926404226, 0.0005684450625157719,
	0.00030656680091515866, 0.0009748961486456231, 0.0015585425203365995, 0.0045961583288585215,
	0.02406126150729114, 0.09514177432680732, 24.621761834269208, 390.2710503153927,
	0.09514177432680736, 0.02406126150729115, 0.0045961583288585215, 0.0015585425203366,
	0.0009748961486456231, 0.0003945380642646826, 0.006666666666666667, 8.888888888888889e-05,
	0.00035328511230165447, 0.06366197723675814, 0.3183098861837907, 0.09794150344116637,
	0.0001272730452554141, -7.9482351434577385, -2.7541677982835004, -1.1447298858494002,
	-2.3233848821910463, -8.969175816727018, 0.010606402405535424, 0.14758361765043326,
	0.5, 0.8128329581890011, 0.9936346508990272, 0.9893935975944645,
	0.8524163823495667, 0.5, 0.18716704181099883, 0.006365349100972796,
	-318309886183.79065, -318.30883898555044, -12.706204736174705, 0,
	12.706204736174694, 318.30883898555015, 318309895.1862093, 318309886183.79065,
	318.30883898555044, 12.706204736174705, 0, -12.706204736174694,
	-318.30883898555015, -318309895.1862093, math.INF_F64, math.QNAN_F64,
	6.959240262356644e-07, 0.03345895253431542, 0.18588617186604767, 0.06083416241227115,
	7.025352063501623e-08, -14.178025340277506, -3.397435888924965, -1.6826207718194472,
	-2.7996037660257023, -16.47115541418737, 1.1968065997811304e-05, 0.06306926128795677,
	0.5, 0.8910909064923274, 0.9999979904577762, 0.9999880319340022,
	0.9369307387120432, 0.5, 0.10890909350767261, 2.009542223849108e-06,
	-6316.06136759603, -6.631135209032235, 4.119822724034541, 10,
	15.880177275965458, 26.63113520903223, 888.9969939815755, 6336.06136759603,
	26.631135209032234, 15.88017727596546, 10, 4.119822724034543,
	-6.63113520903223, -868.9969939815755, 10, 9.333333333333334,
	2.53103819976549e-49, 5.491764126614919, 39.79361384240755, 12.93664071417936,
	4.3778324498459686e-70, -111.89803998250312, 1.7032495384427904, 3.6837064431949997,
	2.5600636505921175, -159.70440278215003, 8.504249558641555e-52, 0.024119846686318804,
	0.5, 0.9316015911420092, 1, 1,
	0.9758801533136812, 0.5, 0.0683984088579908, 2.297682949679696e-72,
	-5.08036982609972, -5.031746038497557, -5.019842169515864, -5,
	-4.980157830484136, -4.968253961502443, -4.933944823850046, -4.91963017390028,
	-4.968253961502443, -4.980157830484136, -5, -5.019842169515864,
	-5.031746038497557, -5.066055176149954, -5, 0.0001020618556701031,
	7.368230674392738e-197, 0.026995483256594024, 0.19947114020071635, 0.06475879783294586,
	0, -451.6120857137646, -3.612085713764618, -1.612085713764618,
	-2.737085713764618, -1251.6120857137646, 4.906713927148187e-198, 0.02275013194817921,
	0.5, 0.9331927987311419, 1, 1,
	0.9772498680518208, 0.5, 0.06680720126885807, 0,
	-13.068967650602264, -5.180464612335627, -2.9199279690801085, 1,
	4.919927969080108, 7.180464612335626, 12.995614039203275, 15.068967650602264,
	7.180464612335627, 4.919927969080108, 1, -2.9199279690801077,
	-5.180464612335626, -10.995614039203275, 1, 4,
	0.0013404679542634913, 0.11677944182875136, 0.5892725899813382, 0.17350055197114567,
	0.0005627263080776612, -6.614736506382669, -2.147468235820037, -0.5288664010635036,
	-1.7515744982103953, -7.482717179325492, 0.028738377617670178, 0.1845740758332613,
	0.5, 0.7798174514903798, 0.9798990889738513, 0.9712616223823298,
	0.8154259241667388, 0.5, 0.22018254850962013, 0.0201009110261488,
	-1.3087536826945828e+16, -1815.5073150528688, -15.305707515794348, 3,
	21.305707515794325, 1821.5073150528667, 677865683477.3627, 1.3087536826945834e+16,
	1821.5073150528688, 21.305707515794346, 3, -15.305707515794325,
	-1815.5073150528667, -677865683471.3627, math.INF_F64, math.QNAN_F64,
	0.09090909090909091, 0.09090909090909091, 0.09090909090909091, 0.09090909090909091,
	0.09090909090909091, 0.09090909090909091, -2.3978952727983707, -2.3978952727983707,
	-2.3978952727983707, -2.3978952727983707, -2.3978952727983707, -2.3978952727983707,
	0.09090909090909091, 0.18181818181818182, 0.2727272727272727, 0.5454545454545454,
	0.9090909090909091, 1, 0.9090909090909091, 0.8181818181818182,
	0.7272727272727273, 0.45454545454545453, 0.09090909090909091, 0,
	0, 0, 0, 5,
	10, 10, 10, 10,
	10, 10, 5, 0,
	0, 0, 5, 10,
	3.0805668946157587e-40, 2.001822765487025e-38, 0.001911389901858271, 2.585767401972781e-06,
	2.240706454198203e-92, 1.4222090636081923e-94, -90.97829008301927, -86.80417538552737,
	-6.25992460425891, -12.865488226759377, -211.031037357969, -216.09078740004423,
	3.0805668946157587e-40, 2.0326284344331827e-38, 0.009660308263806342, 0.9999930256048554,
	1, 1, 1, 1,
	0.9903396917361936, 6.974395144673221e-06, 1.4222090636081923e-94, 0,
	40, 82, 96, 122,
	149, 165, 206, 221,
	165, 149, 122, 96,
	82, 50, 121.8687707641196, 179.02249198527187,
	0.23774150263654048, 0.07175296860257761, 0.015011624344962022, 0.010214565408812557,
	0.015315454098006963, 0.021572911058049808, -1.4365713189459717, -2.6345260509463446,
	-4.1989304216727374, -4.583940596031438, -4.178892888597825, -3.836316869038594,
	0.23774150263654048, 0.3094944712391181, 0.57757693220779, 0.7316429006117318,
	0.9784270889419502, 1, 0.7622584973634595, 0.6905055287608819,
	0.42242306779220995, 0.2683570993882683, 0.021572911058049808, 0,
	0, 0, 0, 8,
	49, 50, 50, 50,
	50, 49, 8, 0,
	0, 0, 15, 267.75,
	1.1916441909331765e-05, 2.3785313192278972e-05, 0.0016841326684252996, 0.0014970074790613176,
	7.128465492191501e-08, 2.3785313192278972e-08, -11.33759143842561, -10.646442260528337,
	-6.386504584539882, -6.504287177524182, -16.45658475117545, -17.554197539510476,
	1.1916441909331765e-05, 3.570175510161074e-05, 0.2631919575639315, 0.6878744386221953,
	0.9999999762146868, 1, 0.9999880835580907, 0.9999642982448984,
	0.7368080424360686, 0.3121255613778047, 2.3785313192278972e-08, 0,
	0, 12, 67, 386,
	807, 937, 1000, 1000,
	937, 807, 386, 67,
	12, 0, 400, 40200,
	0.12612817555783165, 0.06368034922300946, 0.028500844171493376, 0.022150094845552557,
	0.03304719539292257, 0.04644882301770223, -2.070456622763425, -2.7538792534313754,
	-3.5578215720937982, -3.809913500533905, -3.4098185758034423, -3.06940415273649,
	0.12612817555783165, 0.1898085247808411, 0.40612904849638676, 0.5992751787867058,
	0.9535511769822977, 1, 0.8738718244421684, 0.8101914752191589,
	0.5938709515036132, 0.4007248212132942, 0.04644882301770223, 0,
	0, 0, 0, 11,
	31, 31, 31, 31,
	31, 31, 11, 0,
	0, 0, 12.916666666666668, 110.28093434343435,
}

@(private = "file")
REF_BY_MULTIVARIATE := [120]f64{
	0.6931471805599453, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333,
	0.05555555555555555, -0.027777777777777776, -0.027777777777777776, -0.027777777777777776,
	0.05555555555555555, -0.027777777777777776, -0.027777777777777776, -0.027777777777777776,
	0.05555555555555555, 2.2340376133205453, 0.08333333333333333, 0.3333333333333333,
	0.5833333333333334, 0.010912698412698412, -0.003968253968253968, -0.006944444444444444,
	-0.003968253968253968, 0.031746031746031744, -0.027777777777777776, -0.006944444444444444,
	-0.027777777777777776, 0.034722222222222224, 9.510416281121302, 0.2702702702702703,
	0.5405405405405406, 0.13513513513513514, 0.05405405405405406, 0.0005316017554671303,
	-0.0003937790781238002, -9.844476953095005e-05, -3.937790781238002e-05, -0.0003937790781238002,
	0.0006694244328104604, -0.0001968895390619001, -7.875581562476005e-05, -9.844476953095005e-05,
	-0.0001968895390619001, 0.0003150232624990402, -1.968895390619001e-05, -3.937790781238002e-05,
	-7.875581562476005e-05, -1.968895390619001e-05, 0.00013782267734333006, 2.84612619413902,
	0.3333333333333333, 0.6666666666666666, 0.17094017094017094, -0.17094017094017094,
	-0.17094017094017094, 0.17094017094017094, -3.7510269609852167, -37.560117870076134,
	-3.497617870076126, -3.752281417376207, -13.781688649683854, -3.3520693306995986,
	-5.574295119583654, -1.3579337397707776, -11.90794093706306, -8.524894451653983,
	-28.766663416431214, -9.371881819720299, 10, 2.5,
	0.5, 2.5, 5, 1,
	0.5, 1, 2.5, 2,
	0.5, 0.1, 0.5, 1,
	0.2, 0.1, 0.2, 0.5,
	-2.735596530335641, -7.262270882804574, -2.0393604495937794, -9.947669855339594,
	2.1, 1.75, 1.75, 4.2,
	1.2, 1, 1, 2.4,
	-22.7420282240954, -411.52227413434343, 24, 20,
	120, 20, 48, -40,
	120, -40, 1600, 0.016666666666666666,
	0.013888888888888888, 0.08333333333333333, 0.013888888888888888, 0.03333333333333333,
	-0.027777777777777776, 0.08333333333333333, -0.027777777777777776, 1.1111111111111112,
	0.2846828704729192, 2.694924879806965, 2.063668419054073, 573.9160760552526,
}

@(private = "file")
REF_BY_CONJUGATE := [282]f64{
	99, 268, 1, -5.902633333401366,
	0.15407403096166242, 0.535299344194477, 8.362397820163487, 98.5,
	267.5, 1, -6.232581623575681, 0.15421035450633244,
	0.538352689383809, 8.342896174863387, 98, 267,
	1, math.QNAN_F64, 0.1543386373908464, 0.5414228056955713,
	8.323287671232876, 128, 327, 1,
	-4.553401785307798, 0.1508169835322014, 0.4789895688208167, 8.72087912087912,
	473, 0.031055900621118012, 1, 473,
	0.008541168431841476, 1, -122.59211667036745, -123.07705425888578,
	473, 0.9698795180722891, 473, 0.9697672492338275,
	471.5, 0.03125, 1, 471.5,
	0.008555783709787816, 1, -466.4223892766056, -467.1025736578837,
	471.5, 0.9696969696969697, 471.5, 0.9697170828839293,
	484, 0.030303030303030304, 1, 484,
	0.00848320325755005, 1, -121.56450570366138, -127.66724056495686,
	484, 0.9705882352941176, 484, 0.9699662634740394,
	344, 2.0726662986532506e-05, 1, -2049.948436420418,
	0.0029069767441860465, 0, 140.253003875969, 0.4905346680317478,
	345, 2.071808896347401e-05, 1, -2045.6419685366627,
	0.002898550724637681, 0, 139.90434782608696, 0.4896645800858448,
	919.928516468515, 16.938918287962302, 1, -657.0742774689744,
	919.928516468515, 170.8418185128169, 10.05260542379571, 0.12350751142278923,
	1, -47.6542275950892, 10.05260542379571, 0.7108122856126294,
	920.9313725490196, 102, 53, 1468955.2598039217,
	1, 106, 920.9313725490196, 16.48413883440937,
	53, 1468955.2598039217, 106, 920.9313725490196,
	167.29573757434636, -658.6521096267595, 919.35, 100,
	49.5, 1417578.375, 1, 99,
	919.35, 16.922750063065095, 49.5, 1417578.375,
	99, 919.35, 170.0715333011199, math.QNAN_F64,
	10.028327809875082, 33, 18, 14.456030324101805,
	1, 36, 10.028327809875082, 0.15600240827428524,
	18, 14.456030324101805, 36, 10.028327809875082,
	0.9096425381273736, -45.729223110614434, 13.440245850746269, 5.841097014925373,
	9.402985074626866, 134, 138, 175.742005570157,
	-27.964240263059697, 571.4811670597014, -27.964240263059697, 130.19781173880597,
	-318.7552388059702, 571.4811670597014, -318.7552388059702, 5156.238805970149,
	136, 0.009643437531286051, -0.0015344732365594653, 0.0313587119764981,
	-0.0015344732365594653, 0.007144304858362926, -0.017490959109195025, 0.0313587119764981,
	-0.017490959109195025, 0.28293672113532425, 1.301864066723617, -0.2071538869355278,
	4.233426116827244, -0.2071538869355278, 0.964481155878995, -2.3612794797413286,
	4.233426116827244, -2.3612794797413286, 38.19645735326878, 1,
	-806.5391752639474, 13.473631157894737, 5.847421052631579, 9.413533834586467,
	133, 132, 154.87798338354568, -31.7269980758421,
	565.2047293157895, -31.7269980758421, 128.48504842105262, -319.94415789473686,
	565.2047293157895, -319.94415789473686, 5104.255639097744, 130,
	0.00895766242819813, -0.0018349912131776808, 0.03268968937627469, -0.0018349912131776808,
	0.007431176889592401, -0.018504578247237526, 0.03268968937627469, -0.018504578247237526,
	0.295214322677718, 1.2003267653785494, -0.2458888225658092, 4.380418376420809,
	-0.2458888225658092, 0.9957777032053817, -2.479613485129829, 4.380418376420809,
	-2.479613485129829, 39.55871923881421, 1, math.QNAN_F64,
	5, 6, 7, 14,
	40, 64, 76, 66,
	36, 16, 20, 6,
	1, -46.93450784122887, 0.014044943820224719, 0.016853932584269662,
	0.019662921348314606, 0.03932584269662921, 0.11235955056179775, 0.1797752808988764,
	0.21348314606741572, 0.1853932584269663, 0.10112359550561797, 0.0449438202247191,
	0.056179775280898875, 0.016853932584269662, 4.5, 5.5,
	6.5, 13.5, 39.5, 63.5,
	75.5, 65.5, 35.5, 15.5,
	19.5, 5.5, 1, -48.70038425085741,
	0.012857142857142857, 0.015714285714285715, 0.018571428571428572, 0.03857142857142857,
	0.11285714285714285, 0.18142857142857144, 0.21571428571428572, 0.18714285714285714,
	0.10142857142857142, 0.04428571428571428, 0.055714285714285716, 0.015714285714285715,
	4, 5, 6, 13,
	39, 63, 75, 65,
	35, 15, 19, 5,
	1, math.QNAN_F64, 0.011627906976744186, 0.014534883720930232,
	0.01744186046511628, 0.0377906976744186, 0.11337209302325581, 0.18313953488372092,
	0.2180232558139535, 0.18895348837209303, 0.10174418604651163, 0.0436046511627907,
	0.055232558139534885, 0.014534883720930232,
}

@(private = "file")
REF_BY_SUMMARY := [77]f64{
	0.22547913204111178, 0.3159810941540261, 1, 0,
	0.04445007443195982, 1, 0.5848035476425731, 1,
	1, 0.10659677848988396, 0.3226910839995844, 1,
	0, 0, 0, 0,
	4.765240037296743, 1, 0.45525083808426786, 9.601833072225608,
	1, 11.334520401252142, 14.554533795733484, 1,
	0.17589394095853764, 2.464123285733058, 1, 18762.585663108064,
	30057.417890450204, 1, 0.08472666685991308, 9.530336494778151,
	1, 0.26165230907139775, 2.318078758277374, 1,
	-2.9199279690801077, 4.919927969080108, 1, -2.353363434801824,
	2.353363434801824, 1, 4.858836328727371, 15.14116367127263,
	1, 919.35, 169.22750063065095, 893.5,
	683.6, 1240.4999999999998, 692, 1260,
	1, 140.66180758017492, 166.91932401629367, 67,
	2, 396.9, 1, 341,
	1, 10.060463053933677, 0.9126628356433001, 10.139178082191782,
	9.487397260273971, 10.679863013698629, 9.300000000000004, 10.259836065573769,
	1, 14.71875, 6.896630196299938, 13.5,
	6, 29.12499999999999, 6, 28,
	1,
}

// odinfmt: enable
