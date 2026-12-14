package tests

import by "../wotan/bayes"
import "../wotan/util"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Bayesian linear regression and model averaging in wotan/bayes on real
// data:
//
// - linear_posterior, linear_coefficient, linear_predictive,
//   linear_mean_response, linear_log_evidence: Longley's macroeconomic
//   data under the reference prior against NIST's certified least-squares
//   values; Swiss fertility 1888 under the reference prior, a proper
//   diagonal prior, a flat intercept with proper slopes, a prior on σ²
//   only and Zellner's g-prior; UScrime (logs) with a proper prior. The
//   40-digit references (mpmath) solve the normal equations and take the
//   evidence from the n-dimensional multivariate t distribution of y.
// - regression_bma on Swiss fertility (all 32 models) under six
//   combinations of g-prior and model prior against 40-digit references
//   (R² by the normal equations, the g integrals over s = g/(1 + g) and
//   hyper-g's 2F1 form): every model's R², Bayes factor, prior,
//   probability and shrinkage, the inclusion probabilities, mean,
//   covariance, E[σ²], intercept and a prediction.
// - regression_bma on UScrime (15 predictors, 32768 models) against a
//   float64 reference (numpy: inverse Gram matrices, trapezoid rule in
//   ln g), with the top models' Bayes factors and shrinkage also in 40
//   digits.
// - MC3: visiting all 32 Swiss models reproduces enumeration exactly; on
//   UScrime 20 000 steps find the most probable model and the inclusion
//   probabilities within 0.03; a seeded generator repeats the run; the
//   enumeration does not depend on the number of threads.
// - ok = false for invalid input.
bayes_regression_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: linear regression and model averaging ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	// relative error, against a floor for values that may be near zero
	worst :: proc(w: ^f64, where_: ^string, got, want: f64, name: string, floor := 1.0) {
		e := abs(got - want) / max(abs(want), floor)
		if math.is_nan(e) {e = math.inf_f64(1)}
		if e > w^ {w^, where_^ = e, name}
	}

	// 1. conjugate linear regression against 40-digit references
	{
		w, where_ := 0.0, ""
		n_ev := 0
		for &c, ci in _BR_LIN {
			x, y := _br_design(c.data)
			defer delete(x)
			defer delete(y)
			k := c.k
			prior := by.Linear_Prior {
				mean      = c.m0[:k],
				precision = c.p0[:k * k],
				alpha     = c.a0,
				beta      = c.b0,
			}
			if c.flat_prior {prior.mean, prior.precision = nil, nil}
			post, ok := by.linear_posterior(x, y, k, prior)
			if !ok {
				worst(&w, &where_, math.nan_f64(), 1, fmt.tprintf("case %d failed", ci))
				continue
			}
			defer by.linear_posterior_destroy(&post)
			for j in 0 ..< k {
				sd := math.sqrt(c.scale[j * k + j])
				worst(
					&w,
					&where_,
					post.mean[j],
					c.mean[j],
					fmt.tprintf("case %d mean %d", ci, j),
					sd,
				)
				for l in 0 ..< k {
					worst(
						&w,
						&where_,
						post.scale[j * k + l],
						c.scale[j * k + l],
						fmt.tprintf("case %d scale %d %d", ci, j, l),
						math.sqrt(c.scale[j * k + j] * c.scale[l * k + l]),
					)
				}
				m := by.linear_coefficient(post, j)
				worst(
					&w,
					&where_,
					m.scale,
					math.sqrt(c.beta / c.alpha * c.scale[j * k + j]),
					fmt.tprintf("case %d coefficient %d", ci, j),
				)
			}
			worst(&w, &where_, post.alpha, c.alpha, fmt.tprintf("case %d alpha", ci))
			worst(&w, &where_, post.beta, c.beta, fmt.tprintf("case %d beta", ci))
			worst(&w, &where_, post.coefficients.df, 2 * c.alpha, fmt.tprintf("case %d df", ci))
			pr := by.linear_predictive(post, c.xnew[:k])
			worst(
				&w,
				&where_,
				pr.loc,
				c.pred_loc,
				fmt.tprintf("case %d predictive loc", ci),
				c.pred_scale,
			)
			worst(&w, &where_, pr.scale, c.pred_scale, fmt.tprintf("case %d predictive scale", ci))
			mr := by.linear_mean_response(post, c.xnew[:k])
			worst(&w, &where_, mr.scale, c.mr_scale, fmt.tprintf("case %d mean response", ci))
			ev := by.linear_log_evidence(x, y, k, prior)
			if math.is_nan(c.log_evidence) {
				if !math.is_nan(
					ev,
				) {worst(&w, &where_, ev, 0, fmt.tprintf("case %d improper evidence", ci))}
			} else {
				worst(&w, &where_, ev, c.log_evidence, fmt.tprintf("case %d log evidence", ci))
				n_ev += 1
			}
		}
		expect(
			&passed,
			&total,
			w < 1e-11 && n_ev == 3,
			fmt.tprintf(
				"linear_posterior: Longley, Swiss (reference, proper, flat intercept, σ² prior only, g-prior) and UScrime: mean, scale, αn, βn, marginals, predictive and %d evidences against 40-digit references (worst %.1e at %s)",
				n_ev,
				w,
				where_,
			),
		)
	}

	// 2. Longley under the reference prior against NIST's certified values
	{
		x, y := _br_design(0)
		defer delete(x)
		defer delete(y)
		post, ok := by.linear_posterior(x, y, 7)
		defer by.linear_posterior_destroy(&post)
		// NIST StRD Longley: certified estimates and standard deviations,
		// residual standard deviation
		est := [7]f64 {
			-3482258.63459582,
			15.0618722713733,
			-0.358191792925910e-1,
			-2.02022980381683,
			-1.03322686717359,
			-0.511041056535807e-1,
			1829.15146461355,
		}
		sds := [7]f64 {
			890420.383607373,
			84.9149257747669,
			0.334910077722432e-1,
			0.488399681651699,
			0.214274163161675,
			0.226073200069370,
			455.478499142212,
		}
		w := 0.0
		for j in 0 ..< 7 {
			m := by.linear_coefficient(post, j)
			w = max(w, abs(m.loc - est[j]) / abs(est[j]), abs(m.scale - sds[j]) / sds[j])
		}
		rsd := math.sqrt(2 * post.beta / f64(16 - 7))
		w = max(w, abs(rsd - 304.854073561965) / 304.854073561965)

		// updating in two batches: the posterior of Swiss's first 30 rows
		// is the prior for the other 17, and the result is the posterior of
		// all 47
		xs, ys := _br_design(1)
		defer delete(xs)
		defer delete(ys)
		c := &_BR_LIN[2] // swiss proper diagonal
		prior := by.Linear_Prior{c.m0[:6], c.p0[:36], c.a0, c.b0}
		first, _ := by.linear_posterior(xs[:30 * 6], ys[:30], 6, prior)
		defer by.linear_posterior_destroy(&first)
		second, _ := by.linear_posterior(
			xs[30 * 6:],
			ys[30:],
			6,
			{first.mean, first.precision, first.alpha, first.beta},
		)
		defer by.linear_posterior_destroy(&second)
		all, _ := by.linear_posterior(xs, ys, 6, prior)
		defer by.linear_posterior_destroy(&all)
		ws := abs(second.alpha - all.alpha) / all.alpha + abs(second.beta - all.beta) / all.beta
		for j in 0 ..< 6 {
			ws = max(ws, abs(second.mean[j] - all.mean[j]) / math.sqrt(all.scale[j * 6 + j]))
			for l in 0 ..< 6 {
				f := math.sqrt(all.scale[j * 6 + j] * all.scale[l * 6 + l])
				ws = max(ws, abs(second.scale[j * 6 + l] - all.scale[j * 6 + l]) / f)
			}
		}
		// the evidences multiply: p(y) = p(y_1) p(y_2 | y_1)
		e1 := by.linear_log_evidence(xs[:30 * 6], ys[:30], 6, prior)
		e2 := by.linear_log_evidence(
			xs[30 * 6:],
			ys[30:],
			6,
			{first.mean, first.precision, first.alpha, first.beta},
		)
		ea := by.linear_log_evidence(xs, ys, 6, prior)
		ws = max(ws, abs(e1 + e2 - ea) / abs(ea))
		expect(
			&passed,
			&total,
			ok && w < 1e-11 && post.coefficients.df == 9 && ws < 1e-12,
			fmt.tprintf(
				"linear_posterior: Longley under the reference prior gives NIST's certified estimates, standard deviations and residual sd (worst %.1e), t with 9 df; Swiss in two batches equals all at once, evidences multiply (worst %.1e)",
				w,
				ws,
			),
		)
	}

	// 3. model averaging over the 32 Swiss models against 40-digit references
	{
		w, where_ := 0.0, ""
		x, y := _br_swiss_bma()
		defer delete(x)
		defer delete(y)
		for &c, ci in _BR_BMA {
			res, ok := by.regression_bma(x, y, 5, c.prior, c.model_prior, {top = -1})
			if !ok || len(res.models) != 32 || !res.enumerated || res.visited != 32 {
				worst(&w, &where_, math.nan_f64(), 1, fmt.tprintf("config %d failed", ci))
				continue
			}
			defer by.bma_destroy(&res)
			for m in res.models {
				r := &c.models[m.include]
				name := fmt.tprintf("config %d model %05b", ci, m.include)
				worst(&w, &where_, m.r2, r.r2, name)
				worst(&w, &where_, m.log_bf, r.lbf, name)
				worst(&w, &where_, m.log_prior, r.lprior, name)
				worst(&w, &where_, m.probability, r.prob, name, 1e-6)
				worst(&w, &where_, m.shrinkage, r.shrinkage, name)
			}
			for j in 0 ..< 5 {
				worst(
					&w,
					&where_,
					res.inclusion[j],
					c.inclusion[j],
					fmt.tprintf("config %d inclusion %d", ci, j),
				)
				worst(
					&w,
					&where_,
					res.mean[j],
					c.mean[j],
					fmt.tprintf("config %d mean %d", ci, j),
					c.sd[j],
				)
				worst(
					&w,
					&where_,
					res.sd[j],
					c.sd[j],
					fmt.tprintf("config %d sd %d", ci, j),
					1e-300,
				)
				for l in 0 ..< 5 {
					worst(
						&w,
						&where_,
						res.covariance[j * 5 + l],
						c.cov[j * 5 + l],
						fmt.tprintf("config %d cov %d %d", ci, j, l),
						c.sd[j] * c.sd[l],
					)
				}
			}
			worst(&w, &where_, res.sigma2, c.sigma2, fmt.tprintf("config %d sigma2", ci))
			worst(
				&w,
				&where_,
				res.intercept,
				c.intercept,
				fmt.tprintf("config %d intercept", ci),
				c.intercept_sd,
			)
			worst(
				&w,
				&where_,
				res.intercept_sd,
				c.intercept_sd,
				fmt.tprintf("config %d intercept sd", ci),
			)
			pm, ps := by.bma_predict(res, c.xnew[:])
			worst(&w, &where_, pm, c.pred_mean, fmt.tprintf("config %d prediction", ci), c.pred_sd)
			worst(&w, &where_, ps, c.pred_sd, fmt.tprintf("config %d prediction sd", ci))
			// in decreasing probability
			for t in 1 ..< len(res.models) {
				if res.models[t].probability > res.models[t - 1].probability {
					worst(&w, &where_, 1, 0, fmt.tprintf("config %d order", ci))
				}
			}
		}
		expect(
			&passed,
			&total,
			w < 1e-11,
			fmt.tprintf(
				"regression_bma: Swiss fertility, 32 models, %d g-prior and model-prior combinations: each model's R², Bayes factor, prior, probability, shrinkage; inclusion, mean, covariance, E[σ²], intercept, prediction against 40-digit references (worst %.1e at %s)",
				len(_BR_BMA),
				w,
				where_,
			),
		)
	}

	// 4. UScrime: 15 predictors, 32768 models, against a float64 reference
	// and the top models in 40 digits
	{
		w, where_ := 0.0, ""
		wm, wherem := 0.0, ""
		x, y := _br_uscrime_bma()
		defer delete(x)
		defer delete(y)
		for &c, ci in _BR_UCB {
			res, ok := by.regression_bma(x, y, 15, c.prior, c.model_prior, {top = 20})
			if !ok || res.visited != 32768 || len(res.models) != 20 {
				worst(&w, &where_, math.nan_f64(), 1, fmt.tprintf("config %d failed", ci))
				continue
			}
			defer by.bma_destroy(&res)
			for t in 0 ..< 20 {
				m, r := res.models[t], c.top[t]
				name := fmt.tprintf("config %d top %d", ci, t)
				if m.include != r.mask {worst(&w, &where_, f64(m.include), f64(r.mask), name)}
				worst(&w, &where_, m.log_bf, r.lbf, name)
				worst(&w, &where_, m.r2, r.r2, name)
				worst(&w, &where_, m.probability, r.prob, name, 1e-6)
				worst(&w, &where_, m.shrinkage, r.shrinkage, name)
			}
			for j in 0 ..< 15 {
				worst(
					&w,
					&where_,
					res.inclusion[j],
					c.inclusion[j],
					fmt.tprintf("config %d inclusion %d", ci, j),
				)
				worst(
					&w,
					&where_,
					res.mean[j],
					c.mean[j],
					fmt.tprintf("config %d mean %d", ci, j),
					c.sd[j],
				)
				worst(
					&w,
					&where_,
					res.sd[j],
					c.sd[j],
					fmt.tprintf("config %d sd %d", ci, j),
					1e-300,
				)
				for l in 0 ..< 15 {
					worst(
						&w,
						&where_,
						res.covariance[j * 15 + l],
						c.cov[j * 15 + l],
						fmt.tprintf("config %d cov %d %d", ci, j, l),
						c.sd[j] * c.sd[l],
					)
				}
			}
			worst(&w, &where_, res.sigma2, c.sigma2, fmt.tprintf("config %d sigma2", ci))
			worst(
				&w,
				&where_,
				res.intercept,
				c.intercept,
				fmt.tprintf("config %d intercept", ci),
				c.intercept_sd,
			)
			worst(
				&w,
				&where_,
				res.intercept_sd,
				c.intercept_sd,
				fmt.tprintf("config %d intercept sd", ci),
			)
			pm, ps := by.bma_predict(res, c.xnew[:])
			worst(&w, &where_, pm, c.pred_mean, fmt.tprintf("config %d prediction", ci), c.pred_sd)
			worst(&w, &where_, ps, c.pred_sd, fmt.tprintf("config %d prediction sd", ci))
			// the top models in 40 digits
			for r in _BR_UCM {
				if r.config != ci {continue}
				for m in res.models {
					if m.include != r.mask {continue}
					name := fmt.tprintf("config %d model %015b", ci, m.include)
					worst(&wm, &wherem, m.r2, r.r2, name)
					worst(&wm, &wherem, m.log_bf, r.lbf, name)
					worst(&wm, &wherem, m.shrinkage, r.shrinkage, name)
				}
			}
		}
		expect(
			&passed,
			&total,
			w < 1e-9 && wm < 1e-11,
			fmt.tprintf(
				"regression_bma: UScrime, 15 predictors, 32768 models, %d configurations: top 20 models, inclusion, mean, covariance, E[σ²], intercept, prediction against float64 numpy (worst %.1e at %s); top models in 40 digits (worst %.1e at %s)",
				len(_BR_UCB),
				w,
				where_,
				wm,
				wherem,
			),
		)
	}

	// 5. MC3 and thread invariance
	{
		// Swiss: 5 predictors; 200 000 steps visit every model, even one of
		// probability 1.6e-8, so the renormalized average is exact
		xs, ys := _br_swiss_bma()
		defer delete(xs)
		defer delete(ys)
		en, _ := by.regression_bma(xs, ys, 5)
		defer by.bma_destroy(&en)
		mc, okm := by.regression_bma(xs, ys, 5, options = {method = .Mc3, iterations = 200_000})
		defer by.bma_destroy(&mc)
		ws := 0.0
		for j in 0 ..< 5 {
			ws = max(
				ws,
				abs(mc.inclusion[j] - en.inclusion[j]),
				abs(mc.mean[j] - en.mean[j]) / en.sd[j],
			)
			ws = max(ws, abs(mc.sd[j] - en.sd[j]) / en.sd[j])
		}
		ws = max(ws, abs(mc.sigma2 - en.sigma2) / en.sigma2)

		// UScrime: 20 000 steps
		x, y := _br_uscrime_bma()
		defer delete(x)
		defer delete(y)
		eu, _ := by.regression_bma(x, y, 15)
		defer by.bma_destroy(&eu)
		state := rand.create(20260214)
		context.random_generator = rand.default_random_generator(&state)
		m1, ok1 := by.regression_bma(x, y, 15, options = {method = .Mc3})
		defer by.bma_destroy(&m1)
		state = rand.create(20260214)
		m2, ok2 := by.regression_bma(x, y, 15, options = {method = .Mc3})
		defer by.bma_destroy(&m2)
		wu := 0.0
		same := ok1 && ok2 && m1.visited == m2.visited
		for j in 0 ..< 15 {
			wu = max(wu, abs(m1.inclusion[j] - eu.inclusion[j]))
			same = same && m1.inclusion[j] == m2.inclusion[j] && m1.mean[j] == m2.mean[j]
		}
		top_ok := m1.models[0].include == eu.models[0].include
		// the enumeration with one thread
		keep := util.parallel_max_threads
		util.parallel_max_threads = 1
		e1, _ := by.regression_bma(x, y, 15)
		util.parallel_max_threads = keep
		defer by.bma_destroy(&e1)
		threads := true
		for j in 0 ..< 15 {
			threads = threads && e1.inclusion[j] == eu.inclusion[j] && e1.mean[j] == eu.mean[j]
			for l in 0 ..< 15 {threads = threads && e1.covariance[j * 15 + l] == eu.covariance[j * 15 + l]}
		}
		threads = threads && e1.sigma2 == eu.sigma2
		expect(
			&passed,
			&total,
			okm &&
			mc.visited == 32 &&
			!mc.enumerated &&
			ws < 1e-12 &&
			wu < 0.03 &&
			top_ok &&
			same &&
			threads,
			fmt.tprintf(
				"MC3: all 32 Swiss models visited (%d) reproduce enumeration (worst %.1e); UScrime, 20 000 steps, %d models visited: inclusion within %.3f of enumeration, same top model, repeatable with a seed; enumeration identical on one thread",
				mc.visited,
				ws,
				m1.visited,
				wu,
			),
		)
	}

	// 6. invalid input
	{
		x, y := _br_swiss_bma()
		defer delete(x)
		defer delete(y)
		bad := 0
		check :: proc(bad: ^int, ok: bool) {if ok {bad^ += 1}}
		bma_ok :: proc(
			x, y: []f64,
			p: int,
			prior := by.ZELLNER_SIOW,
			mp := by.BETA_BINOMIAL,
			o := by.Bma_Options{},
		) -> bool {
			r, ok := by.regression_bma(x, y, p, prior, mp, o)
			by.bma_destroy(&r)
			return ok
		}
		check(&bad, bma_ok(x, y, 0))
		check(&bad, bma_ok(x, y[:46], 5))
		check(&bad, bma_ok(x[:15], y[:3], 5))
		check(&bad, bma_ok(x, y, 5, {kind = .Zellner_Siow, r = 0}))
		check(&bad, bma_ok(x, y, 5, {kind = .Hyper_g, a = 2}))
		check(&bad, bma_ok(x, y, 5, mp = {kind = .Bernoulli, p = 1}))
		check(&bad, bma_ok(x, y, 5, mp = {kind = .Beta_Binomial, a = 0, b = 1}))
		// a constant predictor, a constant response, NaN
		{
			x2 := make([]f64, len(x))
			defer delete(x2)
			copy(x2, x)
			for i in 0 ..< 47 {x2[i * 5 + 2] = 3}
			check(&bad, bma_ok(x2, y, 5))
			copy(x2, x)
			x2[7] = math.nan_f64()
			check(&bad, bma_ok(x2, y, 5))
			y2 := make([]f64, 47)
			defer delete(y2)
			for &v in y2 {v = 1}
			check(&bad, bma_ok(x, y2, 5))
		}
		// more than 22 predictors to enumerate
		{
			n, p := 30, 23
			xb := make([]f64, n * p)
			defer delete(xb)
			for &v in xb {v = rand.float64()}
			check(&bad, bma_ok(xb, y[:n], p, o = {method = .Enumerate}))
		}
		// linear_posterior
		lin_ok :: proc(x, y: []f64, k: int, prior := by.Linear_Prior{}) -> bool {
			post, ok := by.linear_posterior(x, y, k, prior)
			by.linear_posterior_destroy(&post)
			return ok
		}
		xl, yl := _br_design(1)
		defer delete(xl)
		defer delete(yl)
		check(&bad, lin_ok(xl, yl[:40], 6))
		check(&bad, lin_ok(xl[:6 * 5], yl[:5], 6)) // fewer rows than coefficients, flat prior
		indef := [36]f64{}
		for j in 0 ..< 6 {indef[j * 6 + j] = 1}
		indef[0] = -1
		check(&bad, lin_ok(xl, yl, 6, {precision = indef[:], alpha = 1, beta = 1}))
		asym := [36]f64{}
		for j in 0 ..< 6 {asym[j * 6 + j] = 1}
		asym[1] = 0.5
		check(&bad, lin_ok(xl, yl, 6, {precision = asym[:], alpha = 1, beta = 1}))
		check(&bad, lin_ok(xl, yl, 6, {beta = -1}))
		check(&bad, lin_ok(xl, yl, 6, {mean = []f64{1, 2}}))
		{
			// two equal columns with a flat prior
			x2 := make([]f64, len(xl))
			defer delete(x2)
			copy(x2, xl)
			for i in 0 ..< 47 {x2[i * 6 + 2] = x2[i * 6 + 1]}
			check(&bad, lin_ok(x2, yl, 6))
		}
		// the evidence of an improper prior is NaN
		ev := by.linear_log_evidence(xl, yl, 6, {})
		if !math.is_nan(ev) {bad += 1}
		// a fewer rows than coefficients are fine with a proper prior
		few := [36]f64{}
		for j in 0 ..< 6 {few[j * 6 + j] = 1}
		pf, okf := by.linear_posterior(
			xl[:6 * 3],
			yl[:3],
			6,
			{precision = few[:], alpha = 1, beta = 1},
		)
		by.linear_posterior_destroy(&pf)
		expect(
			&passed,
			&total,
			bad == 0 && okf,
			fmt.tprintf(
				"invalid input gives ok = false (%d accepted); the evidence of an improper prior is NaN; a proper prior fits 3 rows of 6 coefficients",
				bad,
			),
		)
	}

	fmt.printf("\nBayes regression: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

// the design of _BR_LIN's data sets: 0 Longley, 1 Swiss, 2 UScrime (logs
// except the 0/1 So), each with a column of ones first
@(private = "file")
_br_design :: proc(data: int) -> (x, y: []f64) {
	switch data {
	case 0:
		x = make([]f64, 16 * 7)
		y = make([]f64, 16)
		for i in 0 ..< 16 {
			y[i] = _BR_LONGLEY[i][0]
			x[i * 7] = 1
			for j in 1 ..< 7 {x[i * 7 + j] = _BR_LONGLEY[i][j]}
		}
	case 1:
		x = make([]f64, 47 * 6)
		y = make([]f64, 47)
		for i in 0 ..< 47 {
			y[i] = _BR_SWISS[i][0]
			x[i * 6] = 1
			for j in 1 ..< 6 {x[i * 6 + j] = _BR_SWISS[i][j]}
		}
	case 2:
		xu, yu := _br_uscrime_bma()
		defer delete(xu)
		x = make([]f64, 47 * 16)
		y = yu
		for i in 0 ..< 47 {
			x[i * 16] = 1
			for j in 0 ..< 15 {x[i * 16 + 1 + j] = xu[i * 15 + j]}
		}
	}
	return
}

@(private = "file")
_br_swiss_bma :: proc() -> (x, y: []f64) {
	x = make([]f64, 47 * 5)
	y = make([]f64, 47)
	for i in 0 ..< 47 {
		y[i] = _BR_SWISS[i][0]
		for j in 0 ..< 5 {x[i * 5 + j] = _BR_SWISS[i][j + 1]}
	}
	return
}

// UScrime: log crime rate on the logs of the 15 predictors, So (0/1) as is
@(private = "file")
_br_uscrime_bma :: proc() -> (x, y: []f64) {
	x = make([]f64, 47 * 15)
	y = make([]f64, 47)
	for i in 0 ..< 47 {
		y[i] = math.ln(_BR_USCRIME[i][15])
		for j in 0 ..< 15 {
			v := _BR_USCRIME[i][j]
			x[i * 15 + j] = v if j == 1 else math.ln(v)
		}
	}
	return
}

@(private = "file")
_Br_Lin :: struct {
	data, k:                        int,
	flat_prior:                     bool,
	m0:                             [16]f64,
	p0:                             [256]f64,
	a0, b0:                         f64,
	xnew:                           [16]f64,
	mean:                           [16]f64,
	scale:                          [256]f64,
	alpha, beta:                    f64,
	pred_loc, pred_scale, mr_scale: f64,
	log_evidence:                   f64,
}

@(private = "file")
_Br_Model :: struct {
	r2, lbf, lprior, prob, shrinkage: f64,
}

@(private = "file")
_Br_Bma :: struct {
	prior:                           by.G_Prior,
	model_prior:                     by.Model_Prior,
	models:                          [32]_Br_Model, // by mask
	inclusion, mean, sd:             [5]f64,
	cov:                             [25]f64,
	sigma2, intercept, intercept_sd: f64,
	xnew:                            [5]f64,
	pred_mean, pred_sd:              f64,
}

@(private = "file")
_Br_Top :: struct {
	mask:                     u64,
	lbf, prob, r2, shrinkage: f64,
}

@(private = "file")
_Br_Ucb :: struct {
	prior:                           by.G_Prior,
	model_prior:                     by.Model_Prior,
	top:                             [20]_Br_Top,
	inclusion, mean, sd:             [15]f64,
	cov:                             [225]f64,
	sigma2, intercept, intercept_sd: f64,
	xnew:                            [15]f64,
	pred_mean, pred_sd:              f64,
}

@(private = "file")
_Br_Ucm :: struct {
	config:             int,
	mask:               u64,
	r2, lbf, shrinkage: f64,
}

// odinfmt: disable
// 40-digit references (mpmath): prior, new x; posterior mean, scale Λn⁻¹, αn, βn, predictive loc and scale, mean response scale, log evidence
@(private = "file")
_BR_LIN := [?]_Br_Lin{
	{ // longley reference
		data = 0, k = 7, flat_prior = true,
		m0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, a0 = 0.0, b0 = 0.0,
		xnew = {1.0, 116.9, 554894.0, 4007.0, 2827.0, 130081.0, 1962.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		mean = {-3482258.6345958184, 15.061872271373323, -0.03581917929259102, -2.020229803816825, -1.033226867173592, -0.05110410565358071, 1829.151464613552, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		scale = {8531122.567458304, -166.72779982930135, 0.2618737081471084, 3.9118831719319593, 1.128558205365344, -0.889550869241154, -4362.587098522139, -166.72779982930135, 0.07758612529951173, -1.98725210367003e-05, -0.0002476670966791358, -6.829119205812732e-05, 0.00013616079751492153, 0.07752552454657202, 0.2618737081471084, -1.98725210367003e-05, 1.2069031668748672e-08, 1.6642954675328166e-07, 3.618436004322956e-08, -6.788058144093119e-08, -0.0001315871903624836, 3.9118831719319593, -0.0002476670966791358, 1.6642954675328166e-07, 2.566650525179869e-06, 6.965414091403741e-07, -9.008583076668085e-07, -0.0019726037064507515, 1.128558205365344, -6.829119205812732e-05, 3.618436004322956e-08, 6.965414091403741e-07, 4.940326025628087e-07, -9.846914373123995e-08, -0.0005769211121557188, -0.889550869241154, 0.00013616079751492153, -6.788058144093119e-08, -9.008583076668085e-07, -9.846914373123995e-08, 5.499385426310192e-07, 0.00043007443410635803, -4362.587098522139, 0.07752552454657202, -0.0001315871903624836, -0.0019726037064507515, -0.0005769211121557188, 0.00043007443410635803, 2.2322958747261605, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		alpha = 4.5, beta = 418212.0277529573, pred_loc = 70757.75782519374, pred_scale = 396.14782220435944, mr_scale = 252.97646307499227,
		log_evidence = math.QNAN_F64,
	},
	{ // swiss reference
		data = 1, k = 6, flat_prior = true,
		m0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, a0 = 0.0, b0 = 0.0,
		xnew = {1.0, 50.0, 15.0, 10.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		mean = {66.91518167896872, -0.1721139709414553, -0.25800823983472393, -0.870940062939424, 0.10411533074376751, 1.0770481406909862, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		scale = {2.232443245671681, -0.009445343510909225, -0.023422568435024167, -0.00547821538905706, -0.0004320708772342038, -0.0636089817450513, -0.009445343510909225, 9.626801584703464e-05, 8.513162366095908e-05, 9.328588998609251e-05, -9.958305172698652e-06, 0.00012787948780714265, -0.023422568435024167, 8.513162366095908e-05, 0.001255375716189819, -0.0005319303024758054, 9.999411149776702e-05, 6.782848063454935e-06, -0.00547821538905706, 9.328588998609251e-05, -0.0005319303024758054, 0.0006524704122915937, -5.8438252442307576e-05, 0.00023891947716624245, -0.0004320708772342038, -9.958305172698652e-06, 9.999411149776702e-05, -5.8438252442307576e-05, 2.4212220115244565e-05, -5.349820236252107e-05, -0.0636089817450513, 0.00012787948780714265, 6.782848063454935e-06, 0.00023891947716624245, -5.349820236252107e-05, 0.0028379970211055094, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		alpha = 20.5, beta = 1052.521465222042, pred_loc = 71.43553494855128, pred_scale = 7.2496759598993155, mr_scale = 1.102402387926414,
		log_evidence = math.QNAN_F64,
	},
	{ // swiss proper diagonal
		data = 1, k = 6, flat_prior = false,
		m0 = {70.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, a0 = 2.0, b0 = 50.0,
		xnew = {1.0, 50.0, 15.0, 10.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		mean = {66.97178989538025, -0.1721333879328494, -0.258157469917487, -0.8707454159595999, 0.10414336230309411, 1.0742176250295823, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		scale = {2.227245356889875, -0.009431725566387652, -0.023389622082652595, -0.0054698630528435795, -0.0004334313377099526, -0.06341220238115626, -0.009431725566387652, 9.621751423433394e-05, 8.504429874111094e-05, 9.322513302457617e-05, -9.953752681779225e-06, 0.0001274221828888321, -0.023389622082652595, 8.504429874111094e-05, 0.0012534476956304397, -0.0005309336571199321, 9.983552625859106e-05, 6.727789658354916e-06, -0.0054698630528435795, 9.322513302457617e-05, -0.0005309336571199321, 0.0006516908088224893, -5.8332239332553264e-05, 0.00023804197886023552, -0.0004334313377099526, -9.953752681779225e-06, 9.983552625859106e-05, -5.8332239332553264e-05, 2.4195271384424913e-05, -5.3333771467340476e-05, -0.06341220238115626, 0.0001274221828888321, 6.727789658354916e-06, 0.00023804197886023552, -5.3333771467340476e-05, 0.0028294875189500165, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		alpha = 25.5, beta = 1103.533145995477, pred_loc = 71.4353912830949, pred_scale = 6.6558272661257005, mr_scale = 1.0120409821844512,
		log_evidence = -184.94052864134576,
	},
	{ // swiss flat intercept
		data = 1, k = 6, flat_prior = false,
		m0 = {0.0, 0.0, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, a0 = 2.0, b0 = 50.0,
		xnew = {1.0, 50.0, 15.0, 10.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		mean = {66.98554824558065, -0.1722196795005642, -0.25851167624801, -0.8708041456716236, 0.10412274131541673, 1.0741143554477948, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		scale = {2.2277415295876875, -0.009433826711061645, -0.023394832685900084, -0.0054710815969519775, -0.0004335278950090767, -0.06342632898082896, -0.009433826711061645, 9.622641196079189e-05, 8.506636410526745e-05, 9.323029319859354e-05, -9.953343790166114e-06, 0.00012748200486169516, -0.023394832685900084, 8.506636410526745e-05, 0.0012535024152599608, -0.0005309208604668385, 9.983654026395372e-05, 6.876141444850074e-06, -0.0054710815969519775, 9.323029319859354e-05, -0.0005309208604668385, 0.0006516938014291978, -5.833200219873174e-05, 0.0002380766721935825, -0.0004335278950090767, -9.953343790166114e-06, 9.983654026395372e-05, -5.833200219873174e-05, 2.419529017488246e-05, -5.333102237147886e-05, -0.06342632898082896, 0.00012748200486169516, 6.876141444850074e-06, 0.0002380766721935825, -5.333102237147886e-05, 0.002829889719270979, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		alpha = 25.0, beta = 1103.2181348988647, pred_loc = 71.43604443168861, pred_scale = 6.721097904887869, mr_scale = 1.021974388687661,
		log_evidence = math.QNAN_F64,
	},
	{ // swiss sigma prior only
		data = 1, k = 6, flat_prior = false,
		m0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, a0 = 3.0, b0 = 100.0,
		xnew = {1.0, 50.0, 15.0, 10.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		mean = {66.91518167896872, -0.1721139709414553, -0.25800823983472393, -0.870940062939424, 0.10411533074376751, 1.0770481406909862, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		scale = {2.232443245671681, -0.009445343510909225, -0.023422568435024167, -0.00547821538905706, -0.0004320708772342038, -0.0636089817450513, -0.009445343510909225, 9.626801584703464e-05, 8.513162366095908e-05, 9.328588998609251e-05, -9.958305172698652e-06, 0.00012787948780714265, -0.023422568435024167, 8.513162366095908e-05, 0.001255375716189819, -0.0005319303024758054, 9.999411149776702e-05, 6.782848063454935e-06, -0.00547821538905706, 9.328588998609251e-05, -0.0005319303024758054, 0.0006524704122915937, -5.8438252442307576e-05, 0.00023891947716624245, -0.0004320708772342038, -9.958305172698652e-06, 9.999411149776702e-05, -5.8438252442307576e-05, 2.4212220115244565e-05, -5.349820236252107e-05, -0.0636089817450513, 0.00012787948780714265, 6.782848063454935e-06, 0.00023891947716624245, -5.349820236252107e-05, 0.0028379970211055094, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		alpha = 23.5, beta = 1152.521465222042, pred_loc = 71.43553494855128, pred_scale = 7.085502003608095, mr_scale = 1.0774377188223232,
		log_evidence = math.QNAN_F64,
	},
	{ // swiss g-prior g = n
		data = 1, k = 6, flat_prior = false,
		m0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {1.0, 50.65957446808509, 16.48936170212766, 10.97872340425532, 41.14382978723404, 19.942553191489353, 50.65957446808509, 3071.2174468085113, 713.5978723404256, 419.4914893617021, 2456.1502127659573, 1006.3410638297873, 16.48936170212766, 713.5978723404256, 334.1914893617021, 233.46808510638297, 491.9293617021277, 326.24680851063823, 10.97872340425532, 419.4914893617021, 233.46808510638297, 211.0212765957447, 391.3206382978724, 216.2212765957447, 41.14382978723404, 2456.1502127659573, 491.9293617021277, 391.3206382978724, 3395.102999999999, 841.3775531914896, 19.942553191489353, 1006.3410638297873, 326.24680851063823, 216.2212765957447, 841.3775531914896, 406.0087234042554, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, a0 = 1.0, b0 = 10.0,
		xnew = {1.0, 50.0, 15.0, 10.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		mean = {65.52111539399017, -0.16852826321350822, -0.2526330681715005, -0.8527954782948526, 0.10194626135327232, 1.054609637759925, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		scale = {2.185934011386851, -0.009248565521098602, -0.022934598259294482, -0.005364085901785022, -0.0004230694006251594, -0.0622837946253626, -0.009248565521098602, 9.426243218355469e-05, 8.335804816802236e-05, 9.134243394471552e-05, -9.750840481600758e-06, 0.00012521533181116004, -0.022934598259294482, 8.335804816802236e-05, 0.0012292220554358643, -0.0005208484211742261, 9.791090084156355e-05, 6.641538728799053e-06, -0.005364085901785022, 9.134243394471552e-05, -0.0005208484211742261, 0.0006388772787021854, -5.722078884975949e-05, 0.00023394198805861183, -0.0004230694006251594, -9.750840481600758e-06, 9.791090084156355e-05, -5.722078884975949e-05, 2.370779886284364e-05, -5.238365647996849e-05, -0.0622837946253626, 0.00012521533181116004, 6.641538728799053e-06, 0.00023394198805861183, -5.238365647996849e-05, 0.002778872083165807, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
		alpha = 24.5, beta = 3524.103413863249, pred_loc = 69.94729463712312, pred_scale = 12.131561209411329, mr_scale = 1.8258756008572854,
		log_evidence = -199.41147711348805,
	},
	{ // uscrime proper
		data = 2, k = 16, flat_prior = false,
		m0 = {-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, p0 = {0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25}, a0 = 1.0, b0 = 0.1,
		xnew = {1.0, 5.017279836814924, 1.0, 4.51085950651685, 4.060443010546419, 4.02535169073515, 6.234410725718371, 6.856461984594587, 3.4965075614664802, 5.707110264748875, 4.68213122712422, 3.713572066704308, 5.976350909297934, 5.564520407322694, -2.469797371987457, 3.2658013946185416},
		mean = {-6.0846923927563825, 0.3137677470872938, 0.051914960246957374, 0.5844493553664248, 0.44806691419484285, 0.2868934152375502, 0.1928944785323984, -0.14946327526497166, -0.06331480872916016, 0.14098816734216002, -0.05494485101777425, 0.0912937702128872, 0.16953796527715656, 0.6488480935217109, -0.30332247207535074, -0.22870738270775104},
		scale = {83.02328140323468, -2.298156743895077, -0.4212604586501098, -1.3241880217897526, 0.1002673524729809, -0.3904875901767257, -2.3670636865068744, -3.6656024052486575, -0.09529559911281159, 0.19413920328941922, -0.5615578149044553, -0.39626984355359046, -1.6282978107177377, -1.7585168210601236, -0.13445396262842166, -0.4573612457712248, -2.298156743895077, 2.1910561552953483, -0.1999010595965055, -0.05446439326198923, 0.04944096575239524, -0.036791915380939316, -0.3150482473295123, -0.5804730478064215, 0.0442149883356681, 0.002834325660591766, -0.09023689626671336, 0.16555981779580964, 0.010821783099352545, -0.38541573275009977, 0.04267840120958374, -0.14449327509068283, -0.4212604586501098, -0.1999010595965055, 0.35037964147739636, 0.0809206562554533, 0.033932461839106566, -0.012274779647611304, 0.23869845749624133, -0.02693302758602561, 0.01212342086115369, -0.05842683552006002, 0.1533669080392538, -0.08353209028856386, -0.023214480629576633, -0.13626345754185265, -0.09692615616467268, -0.05063309929295767, -1.3241880217897526, -0.05446439326198923, 0.0809206562554533, 2.4997018725691094, -0.08814989311825236, -0.18196273221209727, -0.5248471226559323, -0.41245637744989044, 0.025910189435624207, 0.040655158787278656, -0.19868412022612755, 0.24360325927141238, -0.4818488226611559, -0.013275954678118282, -0.05308618705029502, -0.00483627505473868, 0.1002673524729809, 0.04944096575239524, 0.033932461839106566, -0.08814989311825236, 1.9963181912376684, -1.5802530495856488, -0.03513363945663997, -0.017175149970850505, -0.026753734897170988, -0.04666187589175742, 0.053410399592253244, -0.07168636373921133, -0.29054214527587957, 0.11544776744174741, 0.06611467202881724, 0.05490376973691942, -0.3904875901767257, -0.036791915380939316, -0.012274779647611304, -0.18196273221209727, -1.5802530495856488, 1.9902095217791682, 0.03215645796471574, -0.07991019007238917, -0.022122991312189137, -0.041446661049271735, 0.08497612924151773, -0.05180144149967741, -0.2415150513367245, 0.2538534957163976, 0.07786005853929838, 0.1671004171671264, -2.3670636865068744, -0.3150482473295123, 0.23869845749624133, -0.5248471226559323, -0.03513363945663997, 0.03215645796471574, 2.46238298076167, -0.7376291481992217, 0.01630369565119294, -0.029563967435362375, 0.09459544867937165, 0.14354337248989432, -0.3900512997564173, -0.493162758993445, -0.046324843887748685, -0.05792138179332979, -3.6656024052486575, -0.5804730478064215, -0.02693302758602561, -0.41245637744989044, -0.017175149970850505, -0.07991019007238917, -0.7376291481992217, 2.9872314846000676, 0.04347407315984024, 0.013366073191812934, -0.2772450041790967, -0.056554020839591476, -0.4643693493963194, -0.5300522965008566, -0.03338717665588228, -0.06024957517565995, -0.09529559911281159, 0.0442149883356681, 0.01212342086115369, 0.025910189435624207, -0.026753734897170988, -0.022122991312189137, 0.01630369565119294, 0.04347407315984024, 0.04257504186154503, -0.0068182930369330005, 0.03897656323900797, -0.019112027853850112, -0.025643613065025255, -0.05803643951989047, -0.014995927172041375, -0.07257260243399685, 0.19413920328941922, 0.002834325660591766, -0.05842683552006002, 0.040655158787278656, -0.04666187589175742, -0.041446661049271735, -0.029563967435362375, 0.013366073191812934, -0.0068182930369330005, 0.04787589945589773, 0.002499559928368307, -0.01314619551073461, 0.05710324167673381, -0.06253692233389192, -0.009493154950267547, -0.02919499295503737, -0.5615578149044553, -0.09023689626671336, 0.1533669080392538, -0.19868412022612755, 0.053410399592253244, 0.08497612924151773, 0.09459544867937165, -0.2772450041790967, 0.03897656323900797, 0.002499559928368307, 1.3127090855927654, -0.7363377676397825, -0.08861912697275535, -0.11346647066458672, -0.04401963329301232, 0.023638598670019714, -0.39626984355359046, 0.16555981779580964, -0.08353209028856386, 0.24360325927141238, -0.07168636373921133, -0.05180144149967741, 0.14354337248989432, -0.056554020839591476, -0.019112027853850112, -0.01314619551073461, -0.7363377676397825, 0.800039050586544, -0.06493462857726996, -0.05663496025455853, 0.04394062354006632, -0.00042049573886183636, -1.6282978107177377, 0.010821783099352545, -0.023214480629576633, -0.4818488226611559, -0.29054214527587957, -0.2415150513367245, -0.3900512997564173, -0.4643693493963194, -0.025643613065025255, 0.05710324167673381, -0.08861912697275535, -0.06493462857726996, 1.7145512120839037, 0.3416832896370967, 0.03447170470916748, -0.030773158946770945, -1.7585168210601236, -0.38541573275009977, -0.13626345754185265, -0.013275954678118282, 0.11544776744174741, 0.2538534957163976, -0.493162758993445, -0.5300522965008566, -0.05803643951989047, -0.06253692233389192, -0.11346647066458672, -0.05663496025455853, 0.3416832896370967, 1.501767831673133, -0.010375988167810065, 0.010334010852607902, -0.13445396262842166, 0.04267840120958374, -0.09692615616467268, -0.05308618705029502, 0.06611467202881724, 0.07786005853929838, -0.046324843887748685, -0.03338717665588228, -0.014995927172041375, -0.009493154950267547, -0.04401963329301232, 0.04394062354006632, 0.03447170470916748, -0.010375988167810065, 0.2389551588431399, 0.2559031904869492, -0.4573612457712248, -0.14449327509068283, -0.05063309929295767, -0.00483627505473868, 0.05490376973691942, 0.1671004171671264, -0.05792138179332979, -0.06024957517565995, -0.07257260243399685, -0.02919499295503737, 0.023638598670019714, -0.00042049573886183636, -0.030773158946770945, 0.010334010852607902, 0.2559031904869492, 0.6830925306147878},
		alpha = 24.5, beta = 1.1580796329985372, pred_loc = 6.620843581528051, pred_scale = 0.2302632846186192, mr_scale = 0.07584605325549473,
		log_evidence = -15.52678308696021,
	},
}
// Swiss: every model (by mask) and the averages, 40 digits
@(private = "file")
_BR_BMA := [?]_Br_Bma{
	{ // zs 0.353553 ['beta_binomial', 1, 1]
		prior = {kind = .Zellner_Siow, r = 0.3535533905932738}, model_prior = {kind = .Beta_Binomial, a = 1.0, b = 1.0},
		models = {
			{0.0, 0.0, -1.791759469228055, 2.1669074919629657e-08, 0.0},
			{0.12466490990574784, 1.2753327952847133, -3.4011973816621555, 1.5514592118150058e-08, 0.8559647455004364},
			{0.41716447050059063, 9.515681011416138, -3.4011973816621555, 5.881364849241338e-05, 0.9425560096152374},
			{0.4326044571960433, 8.500961768549244, -4.0943445622221, 1.066009703866606e-05, 0.9178730938103243},
			{0.44061564672392345, 10.37572326607032, -3.4011973816621555, 0.00013899197530447063, 0.9469363168851077},
			{0.4492484219233656, 9.096888761781075, -4.0943445622221, 1.9345010191722065e-05, 0.9222367144999019},
			{0.5054845186373224, 11.270555468827913, -4.0943445622221, 0.00017005148124161538, 0.9356863485613589},
			{0.5568480262510548, 11.95910760344341, -4.0943445622221, 0.0003385437587945465, 0.9274654714825108},
			{0.21500350161854373, 3.4161721027752914, -3.4011973816621555, 1.319760300450168e-07, 0.8898617365568618},
			{0.24827823875967675, 3.0173700031320427, -4.0943445622221, 4.428610785025178e-08, 0.8561889883932775},
			{0.43024705652222633, 8.41816125036507, -4.0943445622221, 9.812989856818327e-06, 0.9172401391875763},
			{0.4460680797307749, 7.626494571892772, -4.0943445622221, 4.446157878316381e-06, 0.894817141982012},
			{0.5745071226526531, 14.342493110167645, -4.0943445622221, 0.0036703373704583013, 0.9497552960288846},
			{0.6422540825480629, 16.2136587652173, -4.0943445622221, 0.02384201211533287, 0.9474990841938178},
			{0.5748498489175243, 12.777027585042942, -4.0943445622221, 0.0007670663766643528, 0.9320281733483798},
			{0.6497897428602283, 15.085091961800773, -3.4011973816621555, 0.015425617734236046, 0.9351118314772179},
			{0.1735189273248623, 2.3959804613324045, -3.4011973816621555, 4.758076933728174e-08, 0.8751362643326974},
			{0.31726073325992843, 4.858497757289254, -4.0943445622221, 2.7916382321556916e-07, 0.8822541723240682},
			{0.5363016290559837, 12.58062883845705, -4.0943445622221, 0.0006302865716956896, 0.9422753623908766},
			{0.5397678715896782, 11.216262161687467, -4.0943445622221, 0.00016106498464760836, 0.9229551868061106},
			{0.564780008270049, 13.878217011794941, -4.0943445622221, 0.002307137286347428, 0.9479193736413392},
			{0.566083296615593, 12.37405773899692, -4.0943445622221, 0.0005126551988572769, 0.9298302527501386},
			{0.6190959851418483, 14.959463555936532, -4.0943445622221, 0.006802254015779304, 0.9424569122686544},
			{0.6443623757653019, 14.78772748947263, -3.4011973816621555, 0.01145773610553887, 0.9336786246525971},
			{0.33092007430572984, 5.250292914123781, -4.0943445622221, 4.1306044835943955e-07, 0.8869870701580183},
			{0.3858918945559965, 5.67381594873469, -4.0943445622221, 6.308808269573453e-07, 0.8734983177818437},
			{0.5409672110200133, 11.267418323478722, -4.0943445622221, 0.00016951884094996186, 0.9232777853581652},
			{0.5447723085153896, 10.07502984099312, -3.4011973816621555, 0.00010289641213757615, 0.904149990794635},
			{0.662543817438168, 17.385972525702254, -4.0943445622221, 0.07699673358127579, 0.9516985530770106},
			{0.6993475830776011, 18.05439954403638, -3.4011973816621555, 0.30046678001387056, 0.9474392813900402},
			{0.6638653944672316, 15.88012704504295, -3.4011973816621555, 0.03416031874543313, 0.9387502963261395},
			{0.7067350015927255, 16.996861536053043, -1.791759469228055, 0.5217753353963038, 0.9376716667416721},
		},
		inclusion = {0.8741180628301781, 0.5920444233166888, 0.9988509161656302, 0.9773920959378108, 0.9555440878387049}, mean = {-0.13745816251780005, -0.14542157169352593, -0.8373667685427069, 0.10177977204331473, 0.9996094863636822}, sd = {0.08466679466711712, 0.23736048671775473, 0.1936142811077386, 0.03813650522026978, 0.44235165011959815},
		cov = {0.007168466119203772, 0.004595540039321129, 0.007930520049300917, -0.0010104779464446254, 0.01095379288394069, 0.004595540039321129, 0.056340000654889415, -0.023141053116341216, 0.004728611502724917, -0.0011325933831047208, 0.007930520049300917, -0.023141053116341216, 0.03748648984886642, -0.003624634777031356, 0.01889337506312603, -0.0010104779464446254, 0.004728611502724917, -0.003624634777031356, 0.0014543930304156646, -0.004284054061735248, 0.01095379288394069, -0.0011325933831047208, 0.01889337506312603, -0.004284054061735248, 0.1956749823635314},
		sigma2 = 56.40421790851897, intercept = 64.57487727723918, intercept_sd = 12.222853921841395,
		xnew = {50.0, 15.0, 10.0, 40.0, 20.0}, pred_mean = 71.21035849952546, pred_sd = 7.597824231916125,
	},
	{ // zs 1.0 ['uniform']
		prior = {kind = .Zellner_Siow, r = 1.0}, model_prior = {kind = .Uniform},
		models = {
			{0.0, 0.0, -3.4657359027997265, 5.5673893919518564e-09, 0.0},
			{0.12466490990574784, 0.7718353824572024, -3.4657359027997265, 1.2046349110817519e-08, 0.9652073371499847},
			{0.41716447050059063, 9.748974192440425, -3.4657359027997265, 9.540635272777998e-05, 0.9752390989027245},
			{0.4326044571960433, 8.362252037921083, -3.4657359027997265, 2.3841386812149254e-05, 0.9641386180464546},
			{0.44061564672392345, 10.654674564582225, -3.4657359027997265, 0.00023600324119701124, 0.9761111436954196},
			{0.4492484219233656, 9.005504591973313, -3.4657359027997265, 4.5362037017665473e-05, 0.9650264816136793},
			{0.5054845186373224, 11.33158315492085, -3.4657359027997265, 0.00046440365917611756, 0.9680967714620714},
			{0.5568480262510548, 11.847526991184, -3.4657359027997265, 0.0007779777816022399, 0.9614969686645065},
			{0.21500350161854373, 3.177814042521988, -3.4657359027997265, 1.335853094351507e-07, 0.9681436063701374},
			{0.24827823875967675, 2.2779155337968118, -3.4657359027997265, 5.4317246250221376e-08, 0.9549126336211117},
			{0.43024705652222633, 8.272663172345469, -3.4657359027997265, 2.1798347116580373e-05, 0.9640136233811077},
			{0.4460680797307749, 7.1277420347237355, -3.4657359027997265, 6.937302491394989e-06, 0.9536547048445128},
			{0.5745071226526531, 14.576034878593319, -3.4657359027997265, 0.011910859819636223, 0.9720169890484356},
			{0.6422540825480629, 16.368502900831338, -3.4657359027997265, 0.07151581371496148, 0.9680067719264107},
			{0.5748498489175243, 12.723787019422861, -3.4657359027997265, 0.00186862471669386, 0.9628345818154542},
			{0.6497897428602283, 15.024998654516907, -3.4657359027997265, 0.01866060000982279, 0.9607041819059663},
			{0.1735189273248623, 2.040506198106655, -3.4657359027997265, 4.283829524799118e-08, 0.9667779073339338},
			{0.31726073325992843, 4.361183187506952, -3.4657359027997265, 4.3620374564641005e-07, 0.9582384669755294},
			{0.5363016290559837, 12.72055903682994, -3.4657359027997265, 0.0018626025535836968, 0.9698261295545106},
			{0.5397678715896782, 11.048194594611298, -3.4657359027997265, 0.0003498014013930845, 0.9602445333314651},
			{0.564780008270049, 14.088351228308793, -3.4657359027997265, 0.007313828882444974, 0.9714542333338942},
			{0.566083296615593, 12.292557929297688, -3.4657359027997265, 0.0012140642610430508, 0.9621809208491696},
			{0.6190959851418483, 15.044601827315576, -3.4657359027997265, 0.019030016009186412, 0.966200262235162},
			{0.6443623757653019, 14.70736232066213, -3.4657359027997265, 0.013582443177338515, 0.9601818428733181},
			{0.33092007430572984, 4.798387513703405, -3.4657359027997265, 6.754058482928422e-07, 0.9589146435980987},
			{0.3858918945559965, 4.9429260510308515, -3.4657359027997265, 7.804356615820045e-07, 0.9496628594804597},
			{0.5409672110200133, 11.103353795679501, -3.4657359027997265, 0.00036963822975923734, 0.9603319504585716},
			{0.5447723085153896, 9.60160431546724, -3.4657359027997265, 8.233327090345575e-05, 0.9510269901705238},
			{0.662543817438168, 17.600421296201286, -3.4657359027997265, 0.2451418423666067, 0.9696152984236145},
			{0.6993475830776011, 18.174247337135533, -3.4657359027997265, 0.43513791742409824, 0.9655903250699809},
			{0.6638653944672316, 15.872079998741992, -3.4657359027997265, 0.043531973626614026, 0.9620704929212097},
			{0.7067350015927255, 16.94083069058646, -3.4657359027997265, 0.12675377002792837, 0.9594174082688763},
		},
		inclusion = {0.668152144798415, 0.22748216785314973, 0.9971855007553677, 0.9550037526006979, 0.8943721661144506}, mean = {-0.10578302704194897, -0.0623870273721024, -0.8551805137445815, 0.10526064583752653, 1.0070194920351487}, sd = {0.0947998788698612, 0.1821538633433353, 0.19808210093280978, 0.0402654531842129, 0.514344157854407},
		cov = {0.008987017033740356, 0.001566542947471138, 0.012069375287034558, -0.0017366327471780919, 0.018754577311322095, 0.001566542947471138, 0.03318002993090247, -0.015424151063306671, 0.003515576209924966, -0.003082136920298137, 0.012069375287034558, -0.015424151063306671, 0.03923651870995585, -0.003917006514129983, 0.03308169568263399, -0.0017366327471780919, 0.003515576209924966, -0.003917006514129983, 0.001621306720130041, -0.007128546050729063, 0.018754577311322095, -0.003082136920298137, 0.03308169568263399, -0.007128546050729063, 0.2645499127189591},
		sigma2 = 56.1934203616314, intercept = 61.50562302793923, intercept_sd = 13.750420462040307,
		xnew = {50.0, 15.0, 10.0, 40.0, 20.0}, pred_mean = 71.07967680201847, pred_sd = 7.581406052741414,
	},
	{ // hyper_g 3 ['beta_binomial', 1, 1]
		prior = {kind = .Hyper_g, a = 3.0}, model_prior = {kind = .Beta_Binomial, a = 1.0, b = 1.0},
		models = {
			{0.0, 0.0, -1.791759469228055, 3.797342464342997e-08, 0.0},
			{0.12466490990574784, 1.1722864670487037, -3.4011973816621555, 2.4526032836709605e-08, 0.724783732127129},
			{0.41716447050059063, 8.96678348438531, -3.4011973816621555, 5.9529789822630664e-05, 0.9334769923449748},
			{0.4326044571960433, 8.007714041418406, -4.0943445622221, 1.140737679054139e-05, 0.9040494678169735},
			{0.44061564672392345, 9.815596204400528, -3.4011973816621555, 0.00013911342068603568, 0.9395481061341617},
			{0.4492484219233656, 8.591209821174443, -4.0943445622221, 2.0445361040605122e-05, 0.9103071620066574},
			{0.5054845186373224, 10.729972520920048, -4.0943445622221, 0.00017355919322402445, 0.9284181322317138},
			{0.5568480262510548, 11.43290603759392, -4.0943445622221, 0.00035053208018153337, 0.9204182748995022},
			{0.21500350161854373, 3.0737068603582034, -3.4011973816621555, 1.642115460440552e-07, 0.8312603783044756},
			{0.24827823875967675, 2.7863643949871317, -4.0943445622221, 6.160024609440024e-08, 0.7845139515426557},
			{0.43024705652222633, 7.926766108379987, -4.0943445622221, 1.0520358661019193e-05, 0.9031244132127743},
			{0.4460680797307749, 7.190796062600904, -4.0943445622221, 5.039678317745092e-06, 0.875861202994141},
			{0.5745071226526531, 13.77008124110532, -4.0943445622221, 0.0036286916406172184, 0.9458081572528207},
			{0.6422540825480629, 15.643408214256862, -4.0943445622221, 0.02362248769743521, 0.9442983879767906},
			{0.5748498489175243, 12.240150922221437, -4.0943445622221, 0.0007857959191140956, 0.9260417405061084},
			{0.6497897428602283, 14.538663584802347, -3.4011973816621555, 0.015652046543375722, 0.9309026666438524},
			{0.1735189273248623, 2.1447803763059485, -3.4011973816621555, 6.485986551747278e-08, 0.7892547189374066},
			{0.31726073325992843, 4.493313236673756, -4.0943445622221, 3.3954779147119466e-07, 0.8433976930899492},
			{0.5363016290559837, 12.024604145216438, -4.0943445622221, 0.0006334305323343345, 0.936735223168148},
			{0.5397678715896782, 10.701029180775887, -4.0943445622221, 0.0001686078108809769, 0.9147362186233604},
			{0.564780008270049, 13.309721929282357, -4.0943445622221, 0.0022899107474670987, 0.9436146387335638},
			{0.566083296615593, 11.84227221486752, -4.0943445622221, 0.0005278533012016458, 0.9233478699168802},
			{0.6190959851418483, 14.399642980377752, -4.0943445622221, 0.006810284478950675, 0.9384741809666998},
			{0.6443623757653019, 14.244371334705738, -3.4011973816621555, 0.011661693702581064, 0.9292408243782213},
			{0.33092007430572984, 4.864880157801876, -4.0943445622221, 4.923459542247294e-07, 0.8526261910141079},
			{0.3858918945559965, 5.314628822799059, -4.0943445622221, 7.719581150083549e-07, 0.8411787503129072},
			{0.5409672110200133, 10.751386521096443, -4.0943445622221, 0.00017731586899230123, 0.9151469024913966},
			{0.5447723085153896, 9.602950564411682, -3.4011973816621555, 0.00011246521080960443, 0.8928712195548563},
			{0.662543817438168, 16.80733683150736, -4.0943445622221, 0.07565077949344924, 0.9490665883325665},
			{0.6993475830776011, 17.482782890529187, -3.4011973816621555, 0.297293832190219, 0.9448840863479274},
			{0.6638653944672316, 15.326038521809616, -3.4011973816621555, 0.03439724985089647, 0.9350859754186701},
			{0.7067350015927255, 16.44357429143538, -1.791759469228055, 0.5258154507299754, 0.9344803954188141},
		},
		inclusion = {0.8752430593149945, 0.5968249291249081, 0.998819726350415, 0.9771531652977243, 0.955540542629484}, mean = {-0.13723420014542453, -0.14612751891915687, -0.8343311203667619, 0.10136888800343723, 0.9961838352111522}, sd = {0.08457937312613047, 0.237971903397628, 0.194345941009814, 0.03822264472765678, 0.4425705087722973},
		cov = {0.0071536703584092, 0.004596121193857495, 0.007935240661024615, -0.0010105091540942987, 0.010872940953097918, 0.004596121193857495, 0.056630626806689996, -0.02329429821381002, 0.004755152799893552, -0.0011316087480470205, 0.007935240661024615, -0.02329429821381002, 0.0377703447869901, -0.0036597350723851585, 0.018583235594227566, -0.0010105091540942987, 0.004755152799893552, -0.0036597350723851585, 0.001460970569976669, -0.004241398950207341, 0.010872940953097918, -0.0011316087480470205, 0.018583235594227566, -0.004241398950207341, 0.1958686552349701},
		sigma2 = 56.74433695478474, intercept = 64.62706608955132, intercept_sd = 12.218641505945788,
		xnew = {50.0, 15.0, 10.0, 40.0, 20.0}, pred_mean = 71.20856431918565, pred_sd = 7.620683404765659,
	},
	{ // hyper_g_n 3 ['bernoulli', '0.3']
		prior = {kind = .Hyper_g_n, a = 3.0}, model_prior = {kind = .Bernoulli, p = 0.3},
		models = {
			{0.0, 0.0, -1.7833747196936618, 1.4470182459232343e-07, 0.0},
			{0.12466490990574784, 0.717052000132992, -2.6306725800808657, 1.2703077536201839e-07, 0.9364715157424272},
			{0.41716447050059063, 9.598406194593775, -2.6306725800808657, 0.0009141807401743013, 0.9748174465384254},
			{0.4326044571960433, 8.169111985514357, -3.477970440468069, 9.3825458221645e-05, 0.9578125626307032},
			{0.44061564672392345, 10.504370757639064, -2.6306725800808657, 0.002261973319042898, 0.9762867974877891},
			{0.4492484219233656, 8.806576238637117, -3.477970440468069, 0.00017748755289517993, 0.9598183313466792},
			{0.5054845186373224, 11.119364972469937, -3.477970440468069, 0.0017930784313905308, 0.9658758636935352},
			{0.5568480262510548, 11.610606126857299, -4.325268300855273, 0.001255931126273889, 0.9568667609446453},
			{0.21500350161854373, 3.068001791719136, -2.6306725800808657, 1.3332557661761696e-06, 0.9552215167063666},
			{0.24827823875967675, 2.2180048163602115, -3.477970440468069, 2.442236340750474e-07, 0.9233233401893655},
			{0.43024705652222633, 8.080413843608802, -3.477970440468069, 8.586171928624237e-05, 0.9575193297120974},
			{0.4460680797307749, 6.964889248347668, -4.325268300855273, 1.2060258568529535e-05, 0.9386614014873111},
			{0.5745071226526531, 14.360250992685922, -3.477970440468069, 0.04582454923375921, 0.9721517856770377},
			{0.6422540825480629, 16.11256932534376, -4.325268300855273, 0.11327748513424274, 0.9674783565154802},
			{0.5748498489175243, 12.480130514152185, -4.325268300855273, 0.0029963701858981176, 0.9592952619117925},
			{0.6497897428602283, 14.755634812590072, -5.172566161242477, 0.012498492738513146, 0.9575403784289664},
			{0.1735189273248623, 1.9518437909892492, -2.6306725800808657, 4.3668895737326635e-07, 0.9480516497982312},
			{0.31726073325992843, 4.234413324168964, -3.477970440468069, 1.8344368991303201e-06, 0.9398199209062655},
			{0.5363016290559837, 12.50503082499094, -3.477970440468069, 0.007167807281029608, 0.9688109693276235},
			{0.5397678715896782, 10.819004999998551, -4.325268300855273, 0.0005690858963331288, 0.9544493148320468},
			{0.564780008270049, 13.872227362280707, -3.477970440468069, 0.02812886649866798, 0.9713292626546072},
			{0.566083296615593, 12.052000718666191, -4.325268300855273, 0.0019528148071339259, 0.9581272111391171},
			{0.6190959851418483, 14.79055922103498, -4.325268300855273, 0.030199649699249626, 0.9648117786801025},
			{0.6443623757653019, 14.440330015784356, -5.172566161242477, 0.009118481238143648, 0.9566920806934824},
			{0.33092007430572984, 4.661094825634655, -3.477970440468069, 2.8106592627875774e-06, 0.9424424167924016},
			{0.3858918945559965, 4.845955459486639, -4.325268300855273, 1.4491567599168689e-06, 0.9253036041282731},
			{0.5409672110200133, 10.873578578751255, -4.325268300855273, 0.000601006026325824, 0.9546228925024108},
			{0.5447723085153896, 9.409915241086642, -5.172566161242477, 5.9599296099921054e-05, 0.9387775202756097},
			{0.662543817438168, 17.34488885228373, -4.325268300855273, 0.3884482499602743, 0.9697078121466396},
			{0.6993475830776011, 17.89244221650578, -5.172566161242477, 0.287843076977784, 0.964820052322252},
			{0.6638653944672316, 15.597546251835121, -5.172566161242477, 0.029006487021379167, 0.9596905951946612},
			{0.7067350015927255, 16.652620932166943, -6.01986402162968, 0.03570519924543302, 0.9566458770368877},
		},
		inclusion = {0.4625671945777112, 0.13207711636232033, 0.9904881931700814, 0.9163642750929872, 0.8188068548897334}, mean = {-0.07515202380713822, -0.046649389678760485, -0.8222505538811339, 0.09943590257731577, 0.9710243434418196}, sd = {0.09520885470128339, 0.17144833941636967, 0.209326044516512, 0.04430639617670138, 0.5884952063781963},
		cov = {0.009064726013530092, -0.00014259560229138433, 0.013139290577739916, -0.0020920373793931932, 0.022856890157430393, -0.00014259560229138433, 0.029394533088630694, -0.01729983255844379, 0.0035697792076610905, -0.006804909918484843, 0.013139290577739916, -0.01729983255844379, 0.04381739291292876, -0.004513822670508829, 0.04234856721211767, -0.0020920373793931932, 0.0035697792076610905, -0.004513822670508829, 0.0019630567421668184, -0.009913703415775429, 0.022856890157430393, -0.006804909918484843, 0.04234856721211767, -0.009913703415775429, 0.3463266079301158},
		sigma2 = 58.830876888924976, intercept = 60.29032432792708, intercept_sd = 14.93286107887488,
		xnew = {50.0, 15.0, 10.0, 40.0, 20.0}, pred_mean = 71.00839972550645, pred_sd = 7.756194275664147,
	},
	{ // fixed 47 ['uniform']
		prior = {kind = .Fixed_g, g = 47.0}, model_prior = {kind = .Uniform},
		models = {
			{0.0, 0.0, -3.4657359027997265, 3.030621105011737e-09, 0.0},
			{0.12466490990574784, 1.0586734244753904, -3.4657359027997265, 8.735900315295101e-09, 0.9791666666666666},
			{0.41716447050059063, 10.140523496550824, -3.4657359027997265, 7.682543738281151e-05, 0.9791666666666666},
			{0.4326044571960433, 8.800402897018806, -3.4657359027997265, 2.0113982132368856e-05, 0.9791666666666666},
			{0.44061564672392345, 11.051157816600066, -3.4657359027997265, 0.00019098026942769892, 0.9791666666666666},
			{0.4492484219233656, 9.4600691799502, -3.4657359027997265, 3.890339355103224e-05, 0.9791666666666666},
			{0.5054845186373224, 11.840212959783296, -3.4657359027997265, 0.00042040783021859274, 0.9791666666666666},
			{0.5568480262510548, 12.317219668884572, -3.4657359027997265, 0.0006773797007842444, 0.9791666666666666},
			{0.21500350161854373, 3.501281556411278, -3.4657359027997265, 1.004890875567002e-07, 0.9791666666666666},
			{0.24827823875967675, 2.5350295863766723, -3.4657359027997265, 3.8236752868219664e-08, 0.9791666666666666},
			{0.43024705652222633, 8.708480865049925, -3.4657359027997265, 1.8347497143253893e-05, 0.9791666666666666},
			{0.4460680797307749, 7.396948244827189, -3.4657359027997265, 4.94294125371997e-06, 0.9791666666666666},
			{0.5745071226526531, 15.144415764292443, -3.4657359027997265, 0.011446371611963796, 0.9791666666666666},
			{0.6422540825480629, 16.991099399251972, -3.4657359027997265, 0.07255583656482337, 0.9791666666666666},
			{0.5748498489175243, 13.226465813785122, -3.4657359027997265, 0.001681561522653168, 0.9791666666666666},
			{0.6497897428602283, 15.517387898414619, -3.4657359027997265, 0.016620633810634864, 0.9791666666666666},
			{0.1735189273248623, 2.3473183113571836, -3.4657359027997265, 3.169268493241018e-08, 0.9791666666666666},
			{0.31726073325992843, 4.684978396847676, -3.4657359027997265, 3.2824030604482496e-07, 0.9791666666666666},
			{0.5363016290559837, 13.257161503029259, -3.4657359027997265, 0.0017339785858802496, 0.9791666666666666},
			{0.5397678715896782, 11.486538266929067, -3.4657359027997265, 0.0002951697373189554, 0.9791666666666666},
			{0.564780008270049, 14.649030651533945, -3.4657359027997265, 0.006974688569919822, 0.9791666666666666},
			{0.566083296615593, 12.77918858610871, -3.4657359027997265, 0.0010751343298913832, 0.9791666666666666},
			{0.6190959851418483, 15.627069151699377, -3.4657359027997265, 0.018547336195150407, 0.9791666666666666},
			{0.6443623757653019, 15.183792354337774, -3.4657359027997265, 0.011906082214897348, 0.9791666666666666},
			{0.33092007430572984, 5.135611093839525, -3.4657359027997265, 5.151090766236218e-07, 0.9791666666666666},
			{0.3858918945559965, 5.108493497564827, -3.4657359027997265, 5.013282525413822e-07, 0.9791666666666666},
			{0.5409672110200133, 11.543898012893761, -3.4657359027997265, 0.00031259559224332495, 0.9791666666666666},
			{0.5447723085153896, 9.791233237421915, -3.4657359027997265, 5.417640828033318e-05, 0.9791666666666666},
			{0.662543817438168, 18.256509804153414, -3.4657359027997265, 0.25717758278012137, 0.9791666666666666},
			{0.6993475830776011, 18.810583341581943, -3.4657359027997265, 0.44757331973830905, 0.9791666666666666},
			{0.6638653944672316, 16.405798111676138, -3.4657359027997265, 0.04040910526334627, 0.9791666666666666},
			{0.7067350015927255, 17.408921889101702, -3.4657359027997265, 0.11018699915999056, 0.9791666666666666},
		},
		inclusion = {0.661009568523079, 0.20296565587931048, 0.997482322955683, 0.9580426280539327, 0.8962475449456693}, mean = {-0.10602078930374853, -0.056762236009094864, -0.8685868120772642, 0.1072429678493484, 1.0239713661815684}, sd = {0.09537128612250341, 0.17451699751173522, 0.1962387394591911, 0.039813972309885884, 0.5137712262501213},
		cov = {0.009095682216660413, 0.0013591564769101956, 0.012401755398663608, -0.0017831138300127515, 0.019080596484533502, 0.0013591564769101956, 0.030456182420510996, -0.014074348971779848, 0.003259795026427661, -0.0032269652191055736, 0.012401755398663608, -0.014074348971779848, 0.03850964286453228, -0.0038112973137063946, 0.034038402907554416, -0.0017831138300127515, 0.003259795026427661, -0.0038112973137063946, 0.0015851523910923597, -0.0072319566180899094, 0.019080596484533502, -0.0032269652191055736, 0.034038402907554416, -0.0072319566180899094, 0.2639608729225533},
		sigma2 = 54.7101372501665, intercept = 61.15247881363409, intercept_sd = 13.750529002480782,
		xnew = {50.0, 15.0, 10.0, 40.0, 20.0}, pred_mean = 71.0832837251429, pred_sd = 7.480594434743506,
	},
	{ // hyper_g 4 ['beta_binomial', 2, 3]
		prior = {kind = .Hyper_g, a = 4.0}, model_prior = {kind = .Beta_Binomial, a = 2.0, b = 3.0},
		models = {
			{0.0, 0.0, -1.791759469228055, 1.5392700070811258e-07, 0.0},
			{0.12466490990574784, 1.1154443632363882, -3.044522437723423, 1.34177005304935e-07, 0.6144853575834114},
			{0.41716447050059063, 8.178122334775658, -3.044522437723423, 0.00015666073693243305, 0.897803357914815},
			{0.4326044571960433, 7.440900452195264, -3.7376696182833684, 3.747647837381082e-05, 0.8689097731047408},
			{0.44061564672392345, 8.979069188858066, -3.044522437723423, 0.00034898516356881215, 0.9071199231859634},
			{0.4492484219233656, 7.990655737305292, -3.7376696182833684, 6.494032543121052e-05, 0.8774436936841302},
			{0.5054845186373224, 10.016619696568842, -3.7376696182833684, 0.0004924696021505078, 0.9021744213097485},
			{0.5568480262510548, 10.792429383915971, -3.960813169597578, 0.0008558532060857705, 0.897973416709295},
			{0.21500350161854373, 2.75556003575268, -3.044522437723423, 6.917852229005083e-07, 0.7472709700370215},
			{0.24827823875967675, 2.628385376071467, -3.7376696182833684, 3.045860664554123e-07, 0.711765196624387},
			{0.43024705652222633, 7.364753521113452, -3.7376696182833684, 3.4728704420616696e-05, 0.8676489835040159},
			{0.4460680797307749, 6.772701921944648, -3.960813169597578, 1.5369290747681127e-05, 0.8409251440453783},
			{0.5745071226526531, 12.917568948712697, -3.7376696182833684, 0.008958714183179077, 0.925937967816658},
			{0.6422540825480629, 14.824542263414665, -3.960813169597578, 0.04825292625581755, 0.9285876979810966},
			{0.5748498489175243, 11.563031608896747, -3.960813169597578, 0.0018495563864303899, 0.9051822976549262},
			{0.6497897428602283, 13.839600663338032, -3.7376696182833684, 0.02252573481078015, 0.9149012344081338},
			{0.1735189273248623, 1.9433331841565624, -3.044522437723423, 3.0706169377358714e-07, 0.6917477335896786},
			{0.31726073325992843, 4.172448098689055, -3.7376696182833684, 1.4265531347398596e-06, 0.7872311455194313},
			{0.5363016290559837, 11.24949199474569, -3.7376696182833684, 0.0016896979013866777, 0.9135389790244217},
			{0.5397678715896782, 10.095036725245253, -3.960813169597578, 0.0004261137010574882, 0.8906900447270119},
			{0.564780008270049, 12.477049355191609, -3.7376696182833684, 0.005766741080158586, 0.9229402459769421},
			{0.566083296615593, 11.183041505872618, -3.960813169597578, 0.0012648527549972502, 0.9017288909845704},
			{0.6190959851418483, 13.6305010124851, -3.960813169597578, 0.0146203621197171, 0.9211208156301486},
			{0.6443623757653019, 13.557191477671369, -3.7376696182833684, 0.016983618117438416, 0.9128545628100015},
			{0.33092007430572984, 4.513357931907566, -3.7376696182833684, 2.0060567364691617e-06, 0.7994684571283269},
			{0.3858918945559965, 5.020045383564104, -3.960813169597578, 2.6636966414554026e-06, 0.7968520946162088},
			{0.5409672110200133, 10.142979789593635, -3.960813169597578, 0.0004470405377123142, 0.8912164391042381},
			{0.5447723085153896, 9.123152524003853, -3.7376696182833684, 0.00020153550404911863, 0.8680690762238751},
			{0.662543817438168, 15.943725877700562, -3.960813169597578, 0.14776749932501096, 0.9347007610588952},
			{0.6993475830776011, 16.67068107056651, -3.7376696182833684, 0.3821215807569803, 0.9321204042584068},
			{0.6638653944672316, 14.595749338153926, -3.7376696182833684, 0.04798109598976008, 0.9200532797678925},
			{0.7067350015927255, 15.725960635401877, -3.044522437723423, 0.2971287592243119, 0.9214945359428074},
		},
		inclusion = {0.7698832894389186, 0.4054460723113545, 0.996983689301818, 0.9572902070938674, 0.9164053003807866}, mean = {-0.11804805006397939, -0.10178135609573638, -0.8222918498663534, 0.10017450543990669, 0.9690133345085735}, sd = {0.09064080627719945, 0.21754335843051836, 0.20185758469922566, 0.04035969294809258, 0.4857641561622139},
		cov = {0.008215755762580799, 0.00327827279609028, 0.010224215512869042, -0.0014147563744329199, 0.014213601732957482, 0.00327827279609028, 0.04732511279722898, -0.02059726957471138, 0.004399343419307068, -0.0023548826306575453, 0.010224215512869042, -0.02059726957471138, 0.040746484500605064, -0.004103050191688802, 0.024163572779511745, -0.0014147563744329199, 0.004399343419307068, -0.004103050191688802, 0.0016289048148643139, -0.005540049035909989, 0.014213601732957482, -0.0023548826306575453, 0.024163572779511745, -0.005540049035909989, 0.23596681541198775},
		sigma2 = 59.45496155051888, intercept = 63.38267877942998, intercept_sd = 13.082397186691951,
		xnew = {50.0, 15.0, 10.0, 40.0, 20.0}, pred_mean = 71.11788434389916, pred_sd = 7.7994262503280565,
	},
}
// UScrime: the top 20 models and the averages, float64 reference (numpy)
@(private = "file")
_BR_UCB := [?]_Br_Ucb{
	{ // zs 0.353553 ['beta_binomial', 1, 1]
		prior = {kind = .Zellner_Siow, r = 0.3535533905932738}, model_prior = {kind = .Beta_Binomial, a = 1.0, b = 1.0},
		top = {
			{32767, 16.735585142656777, 0.042453733831642304, 0.8695219044554212, 0.9172502752936528},
			{32751, 18.052881814637725, 0.01056621173808844, 0.8695105533036566, 0.9248343802713025},
			{32255, 17.97895739049966, 0.009813283371620875, 0.8688453403646595, 0.9244115584464306},
			{32765, 17.95109327289604, 0.009543619312447743, 0.8685936617293997, 0.9242514851685546},
			{32735, 17.70100244431045, 0.0074319031339628965, 0.8663114388387069, 0.9227973987970435},
			{29965, 23.722384296287622, 0.00713995804891721, 0.8419669949900878, 0.95291480096775},
			{13581, 23.64862649598637, 0.006632283077695649, 0.8264704176243924, 0.9545397068739894},
			{32759, 17.54290775316708, 0.006345128014671128, 0.8648468238947178, 0.9218618347963882},
			{32239, 19.3455403938848, 0.00549813953308943, 0.8688446563498748, 0.931598305189717},
			{32749, 19.315621074850387, 0.005336075455066373, 0.8685843525538951, 0.9314477815478492},
			{32013, 23.12244362501041, 0.005038360128635821, 0.8505654600232903, 0.9495947487362927},
			{32703, 17.294247031050837, 0.004948213263363286, 0.8625082078734078, 0.9203640962543833},
			{13325, 23.07946612482536, 0.004826411146615861, 0.8045504975104731, 0.9553307328368912},
			{13589, 23.27675957241936, 0.004572600942166894, 0.8228976429629631, 0.9534381791282279},
			{32253, 19.15950878648536, 0.004564815791614142, 0.8672171858223705, 0.93065623909993},
			{13709, 23.229177188051246, 0.0043601209273020965, 0.8375119343161644, 0.9513780534121228},
			{32237, 20.57253047000441, 0.004327814913074692, 0.8672163887341815, 0.9375202920922759},
			{32733, 19.05120822011104, 0.00409627324013078, 0.8662598299023557, 0.9301010008462822},
			{32719, 19.04117308078502, 0.004055372134835302, 0.8661707492512075, 0.9300492964158239},
			{32205, 21.581436442428746, 0.00395648679843819, 0.863385145954417, 0.9421858001553481},
		},
		inclusion = {0.8927693357272704, 0.4384778339917155, 0.9717760247017772, 0.7233516480832741, 0.5552035613792368, 0.40543307945686863, 0.42630699842232334, 0.5486227461451215, 0.7826715540747337, 0.43594944343122616, 0.7251674292695935, 0.5606145590150007, 0.9958306229435029, 0.9162199414981275, 0.5547231006132858},
		mean = {1.2021557873966198, 0.041234486078066755, 1.8510311069324956, 0.601628751451669, 0.24518062635413945, 0.16389981825538552, -0.494042493348142, -0.034016195473417034, 0.07508338895600139, -0.05863628443075176, 0.262200267261047, 0.3261654103849888, 1.388820641604419, -0.2296892093368817, -0.12863248168405167},
		sd = {0.643174830435504, 0.10412743856570994, 0.654226699721052, 0.5876687244697687, 0.5866392890436825, 0.4767979094968123, 1.414549220165377, 0.04701205640253134, 0.05614330338591995, 0.23195119487418833, 0.24019851350408378, 0.4235074781545256, 0.38333274652844057, 0.1192169038602103, 0.18109962999600138},
		cov = {0.4136738625057394, -0.012199271159039581, 0.112303401119497, 0.014467428728217433, -0.026679392150666434, 0.03288307189571509, -0.21568445644424616, 0.004046394536848562, -0.001088168398197265, -0.014302075799590655, 0.06831051235724332, 0.06610838041440519, -0.011823701539047337, 0.005072856576252415, -0.017653450149033217, -0.012199271159039581, 0.010842523462255697, 0.00420357715013678, 0.0017066235130583824, -0.0017464766743134263, 0.01441757476923647, 0.010625399114974494, 0.00044834934886889787, -0.0017426643414040056, 0.0037921682996046916, -0.0014650623922383061, -0.003708062277224363, -0.004375631889257231, -0.0034757115743089336, -0.001111071420810879, 0.11230340111949698, 0.0042035771501367745, 0.4280125746278995, 0.0033444845254335985, -0.04646589265901055, -0.04659991898333506, -0.20553322834557114, 0.0010431616078390184, 0.008470497001761512, -0.03125033357624399, 0.06771968083226529, -0.04459185814594647, 0.027708979671153926, -0.014244577661948938, -0.009290515391634304, 0.014467428728217279, 0.0017066235130584085, 0.003344484525433629, 0.34535452971992486, -0.315748325182005, -0.013933533641672841, -0.035416249860664537, -0.0016933596706424992, -0.002957170438905335, 0.0006839663203278565, -0.005996759785592941, -0.03866972811459764, -0.012529121268845322, 0.0047441159714127325, -0.005374592343403414, -0.026679392150666212, -0.0017464766743134656, -0.046465892659010605, -0.3157483251820049, 0.3441456554496772, 0.012092961217811317, 0.07884134059908461, 0.0009470303378376083, -0.005442706425126312, 0.010785734770555604, -0.00885118715777989, -0.0012026950834666222, 0.03953852711733828, 0.008019576603465745, 0.023110947548301203, 0.03288307189571513, 0.014417574769236469, -0.04659991898333506, -0.013933533641672907, 0.01209296121781139, 0.22733624650053041, -0.25700990481539504, -0.0028132393591903983, -0.0014645301749117057, 0.01313705904760523, 0.024708450306756738, 0.011550193209098879, -0.017423467036228872, -0.002417603326555102, -0.0068967282740738396, -0.2156844564442462, 0.010625399114974494, -0.20553322834557114, -0.0354162498606644, 0.0788413405990844, -0.2570099048153952, 2.0009494962704766, 0.03364495985723454, -0.018258618869739972, -0.044220122052953864, -0.059943261535886236, -0.18298240325339274, -0.12440438540402413, 0.01764202220541955, 0.05317820739647591, 0.004046394536848567, 0.0004483493488688974, 0.0010431616078390204, -0.0016933596706424868, 0.0009470303378375946, -0.0028132393591904013, 0.033644959857234535, 0.0022101334471947877, -0.000644487626556449, 0.00045995860567295526, -0.0005566423343286935, -0.0051375748513733015, -0.0053139533479071325, 0.00016515222173023013, -0.0013205297171271454, -0.0010881683981972651, -0.0017426643414040046, 0.008470497001761508, -0.0029571704389053572, -0.00544270642512629, -0.001464530174911699, -0.018258618869739986, -0.0006444876265564493, 0.0031520705150834506, -7.5762056365401e-05, -5.432253052114514e-05, 0.00417899734239302, -0.006209374458976665, -0.0023161467051930865, -0.0036291806737295505, -0.01430207579959066, 0.003792168299604691, -0.03125033357624399, 0.0006839663203277899, 0.010785734770555682, 0.013137059047605247, -0.04422012205295384, 0.00045995860567295526, -7.5762056365403e-05, 0.053801356803563696, -0.037085774026012916, -0.0009943989176432173, 0.0007353092128233238, 2.5979891276648557e-05, 0.0032167439471083746, 0.06831051235724334, -0.0014650623922383085, 0.06771968083226529, -0.00599675978559289, -0.008851187157779937, 0.024708450306756714, -0.05994326153588623, -0.000556642334328693, -5.432253052114455e-05, -0.037085774026012916, 0.05769532588957151, 0.005297817971982462, -0.002117269959110035, -9.854709481710655e-05, -0.0044234210691902, 0.06610838041440519, -0.0037080622772243605, -0.04459185814594647, -0.03866972811459776, -0.001202695083466497, 0.011550193209098888, -0.18298240325339277, -0.005137574851373301, 0.004178997342393021, -0.0009943989176432087, 0.0052978179719824605, 0.17935858405280597, 0.06535991883859457, 0.00042676571537175794, -0.008825194033173561, -0.011823701539047327, -0.004375631889257238, 0.02770897967115392, -0.012529121268845323, 0.03953852711733828, -0.017423467036228876, -0.12440438540402413, -0.005313953347907131, -0.006209374458976666, 0.0007353092128233214, -0.0021172699591100355, 0.06535991883859456, 0.14694399456103766, -0.00019666006154416685, 0.004470717712539249, 0.005072856576252415, -0.0034757115743089357, -0.014244577661948938, 0.004744115971412728, 0.008019576603465743, -0.0024176033265551154, 0.017642022205419564, 0.0001651522217302301, -0.0023161467051930865, 2.5979891276644085e-05, -9.85470948171038e-05, 0.0004267657153717661, -0.00019666006154416303, 0.014212670166014628, 0.014398913335253364, -0.017653450149033204, -0.0011110714208108822, -0.009290515391634306, -0.005374592343403456, 0.02311094754830123, -0.006896728274073852, 0.05317820739647595, -0.001320529717127145, -0.003629180673729552, 0.0032167439471083663, -0.004423421069190195, -0.008825194033173557, 0.0044707177125392576, 0.014398913335253364, 0.0327970759846886},
		sigma2 = 0.03958013202734852, intercept = -19.647099865765096, intercept_sd = 8.427523097993816,
		xnew = {5.017279836814924, 1.0, 4.51085950651685, 4.060443010546419, 4.02535169073515, 6.234410725718371, 6.856461984594587, 3.4965075614664802, 5.707110264748875, 4.68213122712422, 3.713572066704308, 5.976350909297934, 5.564520407322694, -2.469797371987457, 3.2658013946185416}, pred_mean = 6.67300611867471, pred_sd = 0.21497432232642905,
	},
	{ // zs 1.0 ['uniform']
		prior = {kind = .Zellner_Siow, r = 1.0}, model_prior = {kind = .Uniform},
		top = {
			{29965, 23.868183978639834, 0.018209650922101132, 0.8419669949900878, 0.9635794424842121},
			{13581, 23.83188752623985, 0.017560556368917787, 0.8264704176243924, 0.9652740620209583},
			{13589, 23.441017068862422, 0.011879150613600321, 0.8228976429629631, 0.9646366958540223},
			{13709, 23.348076204756016, 0.010824844946103262, 0.8375119343161644, 0.962668823228989},
			{13325, 23.287307762509307, 0.010186624211004577, 0.8045504975104731, 0.9666054850484126},
			{32013, 23.20167731856854, 0.009350642559803167, 0.8505654600232903, 0.9609417243029595},
			{28941, 23.189269348709324, 0.00923533690266188, 0.8205580828489424, 0.9642209301443273},
			{29973, 23.072404933041582, 0.008216732947212497, 0.8351005537190564, 0.962178410503674},
			{15629, 22.945757846627384, 0.0072393077846499045, 0.8339809168540648, 0.9619512940743704},
			{13333, 22.90495944636946, 0.006949899449080237, 0.8007112035071718, 0.9660194611296926},
			{12685, 22.88873211151983, 0.006838031219965877, 0.8177250338265531, 0.9637191559823547},
			{15637, 22.851371653994928, 0.006587272639469055, 0.8331416063375481, 0.9617812857376561},
			{30477, 22.82908860891924, 0.006442111469174559, 0.8474824134116555, 0.9602323616934849},
			{12684, 22.79118303587016, 0.006202489732580301, 0.7995543701529086, 0.9658433878386276},
			{15757, 22.780116420350396, 0.0061342275756379305, 0.8470725509727668, 0.9601383289369555},
			{12557, 22.7770374826978, 0.006115369717368125, 0.7994100794240809, 0.9658214427273453},
			{13717, 22.751779154500134, 0.0059628401323450755, 0.8322514564657845, 0.9616012080119352},
			{32021, 22.745327042339124, 0.005924491068282718, 0.8467807292674847, 0.9600714162855994},
			{13327, 22.692740181688794, 0.005620990686084906, 0.815853700134963, 0.963388727946894},
			{30989, 22.654363883254007, 0.005409364555674907, 0.831376230538489, 0.9614243784275862},
		},
		inclusion = {0.8497938211918153, 0.2703865035773876, 0.9734987450753194, 0.6642506420356787, 0.44772110753885536, 0.19877468846192783, 0.2015976877255694, 0.3653004160068923, 0.6881824336324561, 0.24845574118085118, 0.6088983194856513, 0.3545607339455093, 0.9964070924277353, 0.8955325971678192, 0.36572428020340564},
		mean = {1.1385889814869776, 0.0352084369003782, 1.8535793438234078, 0.6019244541525488, 0.32019117771730277, 0.058259023780592, -0.021582280428403752, -0.022259603348092138, 0.06607313584583989, -0.023682725186118848, 0.20472598562238709, 0.20322018928903093, 1.3906809487618321, -0.2140017297848629, -0.08268477033184485},
		sd = {0.6760635154360075, 0.09203346729526746, 0.6381625799137095, 0.5363098318259284, 0.5225593796032971, 0.31892574942395135, 0.8078033041798298, 0.039827371333096495, 0.057566796827688914, 0.17565449697031568, 0.2211170016757111, 0.36976925453372755, 0.37091039582632207, 0.11797486090672663, 0.1598032291963417},
		cov = {0.45706187690369277, -0.013185016201678154, 0.10575662296426816, 0.01774017224585789, -0.012029094828684759, 0.01058041071974482, -0.0820786673909207, 0.008557634841448976, -0.006737009349938284, -0.011372260589958216, 0.07045421543616949, 0.04188446464335932, -0.0249361062226271, 0.01615197144319486, -0.004859284481659845, -0.013185016201678152, 0.008470159102389064, 0.004818722383793523, 0.0012753594919519518, -0.0009830027286030411, 0.00618012080555537, 0.007958042238007442, 0.0001784027851368157, -0.0015068531705059757, 0.0017194328839302388, -0.001371645976678221, -0.0027888903622907647, -0.001361918195947216, -0.002742532354921654, -0.0002862189146877566, 0.10575662296426816, 0.004818722383793522, 0.40725147840212167, -0.009229168979096508, -0.027846255476024095, -0.03701801761166555, -0.11375112246791602, 0.00396447414393153, 0.0065126139132357565, -0.02044111954314546, 0.06193286504181406, -0.060782251883697035, 0.013653127828851823, -0.009046738656777227, -0.0012693474012371708, 0.01774017224585788, 0.0012753594919519455, -0.00922916897909645, 0.2876282357131556, -0.25420586312516824, -0.006954286373688901, -0.00994315521680859, -0.0012246256684500954, -0.004379236809730641, 0.0014117132315363578, -0.005759774033276084, -0.03153849301837716, -0.004780086338619011, 0.007766906414122976, 0.0002016743072159736, -0.012029094828684783, -0.0009830027286030346, -0.027846255476024158, -0.2542058631251682, 0.2730683052113828, 0.010371794614431664, 0.018260733966679547, -3.642130199123586e-05, -0.003987940186712144, 0.0036550848242437113, -0.0009140467817979992, 0.006216874160925646, 0.03692542290691987, 0.0035851909791536573, 0.012402423921737293, 0.010580410719744833, 0.0061801208055553706, -0.037018017611665545, -0.006954286373688887, 0.01037179461443165, 0.10171363364562899, -0.03290536326586266, 0.0002675952710827434, -0.0021514557932169097, 0.002353738762059204, 0.011770913131147637, -0.003248935052321801, -0.014252699740333918, 0.0017651894231239089, 0.0011322198634695225, -0.08207866739092072, 0.007958042238007442, -0.11375112246791606, -0.009943155216808575, 0.01826073396667951, -0.03290536326586266, 0.6525461782438506, 0.0089260656933542, -0.005252910135401108, -0.010220269687136456, -0.019589915009442835, -0.03715851359364398, -0.04120128418943366, 0.0016234570299157414, 0.01165461200629588, 0.008557634841448981, 0.0001784027851368157, 0.003964474143931529, -0.0012246256684500946, -3.642130199123682e-05, 0.00026759527108274347, 0.0089260656933542, 0.0015862195073043563, -0.0004443182356861421, 0.00020782224197303764, 0.0011299023480146264, -0.001631806332282911, -0.003136726662524278, 0.0002118892159463862, -0.0013784336028783916, -0.0067370093499382845, -0.0015068531705059761, 0.006512613913235759, -0.004379236809730644, -0.0039879401867121385, -0.00215145579321691, -0.00525291013540111, -0.0004443182356861421, 0.0033139360970004146, 0.0004967933264597662, -0.0017418926110894426, 0.001296962088733493, -0.008674528622822867, -0.002340117953533035, -0.003060559400476071, -0.011372260589958215, 0.0017194328839302388, -0.020441119543145453, 0.0014117132315363597, 0.0036550848242437105, 0.0023537387620592037, -0.010220269687136454, 0.00020782224197303737, 0.0004967933264597659, 0.030854502305894642, -0.023086890755664405, 0.0009450939232585741, -2.408772847672126e-05, -0.0008307451406836207, 0.0009849615622094829, 0.07045421543616949, -0.0013716459766782217, 0.06193286504181406, -0.005759774033276093, -0.0009140467817979928, 0.011770913131147634, -0.019589915009442824, 0.0011299023480146268, -0.0017418926110894426, -0.023086890755664412, 0.04889272843005643, -0.004055980618048619, -0.004188911204031302, 0.0033752019288919217, 0.0009211485128730181, 0.04188446464335932, -0.0027888903622907664, -0.06078225188369702, -0.031538493018377176, 0.006216874160925661, -0.003248935052321803, -0.03715851359364399, -0.0016318063322829106, 0.0012969620887334974, 0.0009450939232585754, -0.004055980618048617, 0.1367293015984286, 0.04649473884708472, 0.004615171186844147, -0.0012969866678538512, -0.024936106222627118, -0.0013619181959472146, 0.013653127828851811, -0.0047800863386190445, 0.0369254229069199, -0.014252699740333918, -0.041201284189433654, -0.003136726662524277, -0.008674528622822865, -2.4087728476722086e-05, -0.004188911204031304, 0.04649473884708472, 0.13757452173203893, 0.0003325825184971822, 0.005799659815071166, 0.01615197144319486, -0.0027425323549216543, -0.009046738656777228, 0.007766906414122977, 0.0035851909791536594, 0.0017651894231239078, 0.0016234570299157364, 0.0002118892159463862, -0.002340117953533035, -0.0008307451406836198, 0.00337520192889192, 0.004615171186844151, 0.0003325825184971847, 0.013918067805961495, 0.011765431677098382, -0.0048592844816598415, -0.00028621891468775634, -0.0012693474012371775, 0.00020167430721597263, 0.01240242392173729, 0.0011322198634695227, 0.011654612006295884, -0.001378433602878392, -0.003060559400476071, 0.0009849615622094827, 0.0009211485128730177, -0.0012969866678538499, 0.005799659815071167, 0.011765431677098384, 0.025537072061578524},
		sigma2 = 0.03884473462121272, intercept = -21.555892788639753, intercept_sd = 6.953477310504965,
		xnew = {5.017279836814924, 1.0, 4.51085950651685, 4.060443010546419, 4.02535169073515, 6.234410725718371, 6.856461984594587, 3.4965075614664802, 5.707110264748875, 4.68213122712422, 3.713572066704308, 5.976350909297934, 5.564520407322694, -2.469797371987457, 3.2658013946185416}, pred_mean = 6.661497259268705, pred_sd = 0.2115371602839288,
	},
	{ // fixed 47.0 ['uniform']
		prior = {kind = .Fixed_g, g = 47.0}, model_prior = {kind = .Uniform},
		top = {
			{13581, 24.557278854214047, 0.02469581239506267, 0.8264704176243924, 0.9791666666666666},
			{29965, 24.528175510966193, 0.023987439695921185, 0.8419669949900878, 0.9791666666666666},
			{13589, 24.13927688752387, 0.016258758105203625, 0.8228976429629631, 0.9791666666666666},
			{13325, 24.040407063946567, 0.014728168730839581, 0.8045504975104731, 0.9791666666666666},
			{13709, 23.963709509575573, 0.013640786962660465, 0.8375119343161644, 0.9791666666666666},
			{28941, 23.86961594679243, 0.012415811523281639, 0.8205580828489424, 0.9791666666666666},
			{32013, 23.722819423180624, 0.010720676495400365, 0.8505654600232903, 0.9791666666666666},
			{29973, 23.663863946631054, 0.010106904286391829, 0.8351005537190564, 0.9791666666666666},
			{13333, 23.63652986522596, 0.009834382870851513, 0.8007112035071718, 0.9791666666666666},
			{12685, 23.547251278888048, 0.008994435562306983, 0.8177250338265531, 0.9791666666666666},
			{15629, 23.52595939535903, 0.008804951482787557, 0.8339809168540648, 0.9791666666666666},
			{12684, 23.516213461371663, 0.008719555813082843, 0.7995543701529086, 0.9791666666666666},
			{12557, 23.50125056188157, 0.008590057229094714, 0.7994100794240809, 0.9791666666666666},
			{15637, 23.423121904072346, 0.00794447517435981, 0.8331416063375481, 0.9791666666666666},
			{13327, 23.33676881722831, 0.007287231110325584, 0.815853700134963, 0.9791666666666666},
			{13717, 23.31455536425228, 0.0071271412023615685, 0.8322514564657845, 0.9791666666666666},
			{30477, 23.31114528370359, 0.007102878469228682, 0.8474824134116555, 0.9791666666666666},
			{15757, 23.256967763710648, 0.006728300596431307, 0.8470725509727668, 0.9791666666666666},
			{32021, 23.218471047354186, 0.0064742054118538854, 0.8467807292674847, 0.9791666666666666},
			{30989, 23.208306342279904, 0.006408730354322819, 0.831376230538489, 0.9791666666666666},
		},
		inclusion = {0.8503615274037405, 0.23068900327215985, 0.9775864253727291, 0.6654872844173584, 0.4215796563689339, 0.1567424356250572, 0.16032985321573615, 0.33018360352120646, 0.6792925276600332, 0.20826082248082328, 0.5996083920507592, 0.3124839659274975, 0.9974810097236975, 0.8963338187278759, 0.3333490478188428},
		mean = {1.1652362358968813, 0.03166294690258648, 1.9044911339515023, 0.6238407271442126, 0.3263306161918263, 0.0445475744974187, 0.000768318483682032, -0.020756571276545517, 0.06663923727745352, -0.019676890702211628, 0.20304650335768742, 0.18307036105773772, 1.4165246470154063, -0.2156149889833103, -0.07929725998540868},
		sd = {0.6754622055787899, 0.08629093185568033, 0.6168733761373947, 0.5289343149875234, 0.513746553890084, 0.2760700762735655, 0.699923506809514, 0.038478762118546755, 0.057705539201463145, 0.15978060328743623, 0.2165882259364596, 0.3529013258850439, 0.3586671497977365, 0.11648120579897461, 0.15550002688365006},
		cov = {0.4562491911653634, -0.011980469688721072, 0.10659365043617611, 0.018503458094231703, -0.012451965782145684, 0.009343267469643467, -0.0679116036884043, 0.008881745628301027, -0.007394645043999553, -0.010701763114395932, 0.07213732295392682, 0.03903159684192285, -0.026530994740490622, 0.01641494510325077, -0.0043734493702941675, -0.01198046968872107, 0.007446124920521666, 0.004680487826892592, 0.001262229018347882, -0.0008449311439849357, 0.00461211506536427, 0.006389984556277927, 0.00012945741221275737, -0.0013719101665890625, 0.0013071762082952456, -0.0012153706380943908, -0.0023535882453675065, -0.0006178196473320074, -0.002403833599512701, -0.00012788309438768183, 0.10659365043617605, 0.004680487826892591, 0.3805327621871476, -0.012494163998846336, -0.025344444038664628, -0.0275638884762772, -0.0952748221395306, 0.004034600204064058, 0.006302152068383531, -0.017791767387121803, 0.06074925162989831, -0.055740321252646365, 0.008009196105475534, -0.008568071111815066, -0.0010919399454677352, 0.018503458094231717, 0.0012622290183478782, -0.012494163998846284, 0.2797715095713207, -0.2468160444767688, -0.005301188687001168, -0.008071784649697704, -0.0011331537819835045, -0.004621738276637161, 0.0011276244283903393, -0.005441903723580094, -0.02920298558726485, -0.0043899171285484906, 0.008360130117120515, 0.0005920164812730838, -0.012451965782145698, -0.0008449311439849331, -0.025344444038664673, -0.2468160444767688, 0.26393552163393696, 0.008318920898618954, 0.01567068966760782, 1.9518941882591844e-05, -0.0038500337644484382, 0.0030222601044727557, -0.00063984874389048, 0.006279960205022779, 0.0355410383650584, 0.003167018194858966, 0.011632506980929668, 0.009343267469643477, 0.00461211506536427, -0.027563888476277207, -0.0053011886870011635, 0.008318920898618952, 0.07621468701369229, -0.019177401619156192, 0.0003188661208762971, -0.0017748809226779884, 0.0012660024926911225, 0.00964303130629672, -0.0026463335309333297, -0.010503784028532748, 0.001566970148091989, 0.0011369759627774421, -0.06791160368840433, 0.006389984556277924, -0.0952748221395306, -0.00807178464969769, 0.01567068966760781, -0.019177401619156192, 0.4898929153845277, 0.0065254902225860755, -0.004309914025079603, -0.006006928747935166, -0.016739782260703027, -0.02708415314839288, -0.03010838059999551, 0.0015392095712309691, 0.00923106306537717, 0.008881745628301026, 0.00012945741221275737, 0.004034600204064059, -0.0011331537819835031, 1.95189418825909e-05, 0.0003188661208762971, 0.006525490222586076, 0.0014806151341757085, -0.00045757938755489703, 0.00016569177334765014, 0.0012672709261696516, -0.0013283073882932059, -0.0027550839605459286, 0.0002942901703387097, -0.0012512459841227412, -0.0073946450439995514, -0.001371910166589062, 0.0063021520683835324, -0.0046217382766371665, -0.0038500337644484317, -0.0017748809226779886, -0.004309914025079603, -0.00045757938755489703, 0.0033299292545316, 0.00046044722580076996, -0.0017963412420103858, 0.001190729547687775, -0.008798716507813574, -0.0024753380215407025, -0.003095744633266336, -0.010701763114395928, 0.0013071762082952456, -0.0177917673871218, 0.0011276244283903415, 0.0030222601044727552, 0.001266002492691122, -0.0060069287479351694, 0.00016569177334765014, 0.00046044722580077007, 0.025529841186897075, -0.0196940595148842, 0.0007102838938559212, -8.976514406628666e-05, -0.0006880380772105556, 0.0008928798030979452, 0.07213732295392682, -0.001215370638094391, 0.06074925162989832, -0.005441903723580097, -0.0006398487438904751, 0.009643031306296719, -0.016739782260703023, 0.0012672709261696519, -0.0017963412420103865, -0.0196940595148842, 0.04691045961430287, -0.0037131851436470564, -0.004211872438640651, 0.0033522055544981232, 0.0010369076235619149, 0.039031596841922846, -0.002353588245367506, -0.05574032125264635, -0.02920298558726487, 0.006279960205022782, -0.0026463335309333306, -0.02708415314839289, -0.0013283073882932055, 0.001190729547687777, 0.0007102838938559218, -0.0037131851436470573, 0.12453934581142195, 0.041768896183929725, 0.004177018527768803, -0.001304037001831114, -0.02653099474049065, -0.0006178196473320063, 0.008009196105475526, -0.004389917128548508, 0.035541038365058404, -0.010503784028532743, -0.030108380599995516, -0.0027550839605459277, -0.008798716507813572, -8.976514406628733e-05, -0.004211872438640653, 0.04176889618392973, 0.12864212434403197, 0.0006305883210044988, 0.0059722271429662865, 0.01641494510325077, -0.002403833599512701, -0.008568071111815068, 0.008360130117120513, 0.0031670181948589677, 0.001566970148091989, 0.0015392095712309678, 0.00029429017033870967, -0.002475338021540702, -0.0006880380772105554, 0.0033522055544981237, 0.004177018527768804, 0.0006305883210044982, 0.013567871304383076, 0.011224141114329787, -0.004373449370294166, -0.00012788309438768164, -0.0010919399454677415, 0.0005920164812730839, 0.011632506980929665, 0.0011369759627774423, 0.00923106306537717, -0.001251245984122741, -0.0030957446332663375, 0.0008928798030979454, 0.001036907623561914, -0.0013040370018311128, 0.0059722271429662865, 0.011224141114329787, 0.024180258360815887},
		sigma2 = 0.036072294417021554, intercept = -22.15811250770908, intercept_sd = 6.613295443137921,
		xnew = {5.017279836814924, 1.0, 4.51085950651685, 4.060443010546419, 4.02535169073515, 6.234410725718371, 6.856461984594587, 3.4965075614664802, 5.707110264748875, 4.68213122712422, 3.713572066704308, 5.976350909297934, 5.564520407322694, -2.469797371987457, 3.2658013946185416}, pred_mean = 6.659988948779641, pred_sd = 0.2040358440509189,
	},
}
// UScrime: the top five models of the first two configurations, 40 digits
@(private = "file")
_BR_UCM := [?]_Br_Ucm{
	{0, 32767, 0.869521904455393, 16.7355851426537, 0.9172502752936327},
	{0, 32751, 0.8695105533036578, 18.052881814637804, 0.9248343802713032},
	{0, 32255, 0.8688453403646648, 17.97895739050018, 0.9244115584464325},
	{0, 32765, 0.8685936617294029, 17.951093272896337, 0.9242514851685577},
	{0, 32735, 0.8663114388386917, 17.701002444308738, 0.9227973987970334},
	{1, 29965, 0.8419669949900874, 23.868183978639735, 0.9635794424842125},
	{1, 13581, 0.8264704176243918, 23.831887526239722, 0.9652740620209577},
	{1, 13589, 0.8228976429629634, 23.4410170688624, 0.9646366958540225},
	{1, 13709, 0.8375119343161641, 23.34807620475592, 0.962668823228989},
	{1, 13325, 0.8045504975104731, 23.287307762509254, 0.9666054850484113},
}
// R's swiss: fertility, agriculture, examination, education, Catholic, infant mortality
@(private = "file")
_BR_SWISS := [47][6]f64{
	{80.2, 17.0, 15.0, 12.0, 9.96, 22.2},
	{83.1, 45.1, 6.0, 9.0, 84.84, 22.2},
	{92.5, 39.7, 5.0, 5.0, 93.4, 20.2},
	{85.8, 36.5, 12.0, 7.0, 33.77, 20.3},
	{76.9, 43.5, 17.0, 15.0, 5.16, 20.6},
	{76.1, 35.3, 9.0, 7.0, 90.57, 26.6},
	{83.8, 70.2, 16.0, 7.0, 92.85, 23.6},
	{92.4, 67.8, 14.0, 8.0, 97.16, 24.9},
	{82.4, 53.3, 12.0, 7.0, 97.67, 21.0},
	{82.9, 45.2, 16.0, 13.0, 91.38, 24.4},
	{87.1, 64.5, 14.0, 6.0, 98.61, 24.5},
	{64.1, 62.0, 21.0, 12.0, 8.52, 16.5},
	{66.9, 67.5, 14.0, 7.0, 2.27, 19.1},
	{68.9, 60.7, 19.0, 12.0, 4.43, 22.7},
	{61.7, 69.3, 22.0, 5.0, 2.82, 18.7},
	{68.3, 72.6, 18.0, 2.0, 24.2, 21.2},
	{71.7, 34.0, 17.0, 8.0, 3.3, 20.0},
	{55.7, 19.4, 26.0, 28.0, 12.11, 20.2},
	{54.3, 15.2, 31.0, 20.0, 2.15, 10.8},
	{65.1, 73.0, 19.0, 9.0, 2.84, 20.0},
	{65.5, 59.8, 22.0, 10.0, 5.23, 18.0},
	{65.0, 55.1, 14.0, 3.0, 4.52, 22.4},
	{56.6, 50.9, 22.0, 12.0, 15.14, 16.7},
	{57.4, 54.1, 20.0, 6.0, 4.2, 15.3},
	{72.5, 71.2, 12.0, 1.0, 2.4, 21.0},
	{74.2, 58.1, 14.0, 8.0, 5.23, 23.8},
	{72.0, 63.5, 6.0, 3.0, 2.56, 18.0},
	{60.5, 60.8, 16.0, 10.0, 7.72, 16.3},
	{58.3, 26.8, 25.0, 19.0, 18.46, 20.9},
	{65.4, 49.5, 15.0, 8.0, 6.1, 22.5},
	{75.5, 85.9, 3.0, 2.0, 99.71, 15.1},
	{69.3, 84.9, 7.0, 6.0, 99.68, 19.8},
	{77.3, 89.7, 5.0, 2.0, 100.0, 18.3},
	{70.5, 78.2, 12.0, 6.0, 98.96, 19.4},
	{79.4, 64.9, 7.0, 3.0, 98.22, 20.2},
	{65.0, 75.9, 9.0, 9.0, 99.06, 17.8},
	{92.2, 84.6, 3.0, 3.0, 99.46, 16.3},
	{79.3, 63.1, 13.0, 13.0, 96.83, 18.1},
	{70.4, 38.4, 26.0, 12.0, 5.62, 20.3},
	{65.7, 7.7, 29.0, 11.0, 13.79, 20.5},
	{72.7, 16.7, 22.0, 13.0, 11.22, 18.9},
	{64.4, 17.6, 35.0, 32.0, 16.92, 23.0},
	{77.6, 37.6, 15.0, 7.0, 4.97, 20.0},
	{67.6, 18.7, 25.0, 7.0, 8.65, 19.5},
	{35.0, 1.2, 37.0, 53.0, 42.34, 18.0},
	{44.7, 46.6, 16.0, 29.0, 50.43, 18.2},
	{42.8, 27.7, 22.0, 29.0, 58.33, 19.3},
}
// MASS's UScrime: M, So, Ed, Po1, Po2, LF, M.F, Pop, NW, U1, U2, GDP, Ineq, Prob, Time, y (y: crime rate)
@(private = "file")
_BR_USCRIME := [47][16]f64{
	{151.0, 1.0, 91.0, 58.0, 56.0, 510.0, 950.0, 33.0, 301.0, 108.0, 41.0, 394.0, 261.0, 0.084602, 26.2011, 791.0},
	{143.0, 0.0, 113.0, 103.0, 95.0, 583.0, 1012.0, 13.0, 102.0, 96.0, 36.0, 557.0, 194.0, 0.029599, 25.2999, 1635.0},
	{142.0, 1.0, 89.0, 45.0, 44.0, 533.0, 969.0, 18.0, 219.0, 94.0, 33.0, 318.0, 250.0, 0.083401, 24.3006, 578.0},
	{136.0, 0.0, 121.0, 149.0, 141.0, 577.0, 994.0, 157.0, 80.0, 102.0, 39.0, 673.0, 167.0, 0.015801, 29.9012, 1969.0},
	{141.0, 0.0, 121.0, 109.0, 101.0, 591.0, 985.0, 18.0, 30.0, 91.0, 20.0, 578.0, 174.0, 0.041399, 21.2998, 1234.0},
	{121.0, 0.0, 110.0, 118.0, 115.0, 547.0, 964.0, 25.0, 44.0, 84.0, 29.0, 689.0, 126.0, 0.034201, 20.9995, 682.0},
	{127.0, 1.0, 111.0, 82.0, 79.0, 519.0, 982.0, 4.0, 139.0, 97.0, 38.0, 620.0, 168.0, 0.0421, 20.6993, 963.0},
	{131.0, 1.0, 109.0, 115.0, 109.0, 542.0, 969.0, 50.0, 179.0, 79.0, 35.0, 472.0, 206.0, 0.040099, 24.5988, 1555.0},
	{157.0, 1.0, 90.0, 65.0, 62.0, 553.0, 955.0, 39.0, 286.0, 81.0, 28.0, 421.0, 239.0, 0.071697, 29.4001, 856.0},
	{140.0, 0.0, 118.0, 71.0, 68.0, 632.0, 1029.0, 7.0, 15.0, 100.0, 24.0, 526.0, 174.0, 0.044498, 19.5994, 705.0},
	{124.0, 0.0, 105.0, 121.0, 116.0, 580.0, 966.0, 101.0, 106.0, 77.0, 35.0, 657.0, 170.0, 0.016201, 41.6, 1674.0},
	{134.0, 0.0, 108.0, 75.0, 71.0, 595.0, 972.0, 47.0, 59.0, 83.0, 31.0, 580.0, 172.0, 0.031201, 34.2984, 849.0},
	{128.0, 0.0, 113.0, 67.0, 60.0, 624.0, 972.0, 28.0, 10.0, 77.0, 25.0, 507.0, 206.0, 0.045302, 36.2993, 511.0},
	{135.0, 0.0, 117.0, 62.0, 61.0, 595.0, 986.0, 22.0, 46.0, 77.0, 27.0, 529.0, 190.0, 0.0532, 21.501, 664.0},
	{152.0, 1.0, 87.0, 57.0, 53.0, 530.0, 986.0, 30.0, 72.0, 92.0, 43.0, 405.0, 264.0, 0.0691, 22.7008, 798.0},
	{142.0, 1.0, 88.0, 81.0, 77.0, 497.0, 956.0, 33.0, 321.0, 116.0, 47.0, 427.0, 247.0, 0.052099, 26.0991, 946.0},
	{143.0, 0.0, 110.0, 66.0, 63.0, 537.0, 977.0, 10.0, 6.0, 114.0, 35.0, 487.0, 166.0, 0.076299, 19.1002, 539.0},
	{135.0, 1.0, 104.0, 123.0, 115.0, 537.0, 978.0, 31.0, 170.0, 89.0, 34.0, 631.0, 165.0, 0.119804, 18.1996, 929.0},
	{130.0, 0.0, 116.0, 128.0, 128.0, 536.0, 934.0, 51.0, 24.0, 78.0, 34.0, 627.0, 135.0, 0.019099, 24.9008, 750.0},
	{125.0, 0.0, 108.0, 113.0, 105.0, 567.0, 985.0, 78.0, 94.0, 130.0, 58.0, 626.0, 166.0, 0.034801, 26.401, 1225.0},
	{126.0, 0.0, 108.0, 74.0, 67.0, 602.0, 984.0, 34.0, 12.0, 102.0, 33.0, 557.0, 195.0, 0.0228, 37.5998, 742.0},
	{157.0, 1.0, 89.0, 47.0, 44.0, 512.0, 962.0, 22.0, 423.0, 97.0, 34.0, 288.0, 276.0, 0.089502, 37.0994, 439.0},
	{132.0, 0.0, 96.0, 87.0, 83.0, 564.0, 953.0, 43.0, 92.0, 83.0, 32.0, 513.0, 227.0, 0.0307, 25.1989, 1216.0},
	{131.0, 0.0, 116.0, 78.0, 73.0, 574.0, 1038.0, 7.0, 36.0, 142.0, 42.0, 540.0, 176.0, 0.041598, 17.6, 968.0},
	{130.0, 0.0, 116.0, 63.0, 57.0, 641.0, 984.0, 14.0, 26.0, 70.0, 21.0, 486.0, 196.0, 0.069197, 21.9003, 523.0},
	{131.0, 0.0, 121.0, 160.0, 143.0, 631.0, 1071.0, 3.0, 77.0, 102.0, 41.0, 674.0, 152.0, 0.041698, 22.1005, 1993.0},
	{135.0, 0.0, 109.0, 69.0, 71.0, 540.0, 965.0, 6.0, 4.0, 80.0, 22.0, 564.0, 139.0, 0.036099, 28.4999, 342.0},
	{152.0, 0.0, 112.0, 82.0, 76.0, 571.0, 1018.0, 10.0, 79.0, 103.0, 28.0, 537.0, 215.0, 0.038201, 25.8006, 1216.0},
	{119.0, 0.0, 107.0, 166.0, 157.0, 521.0, 938.0, 168.0, 89.0, 92.0, 36.0, 637.0, 154.0, 0.0234, 36.7009, 1043.0},
	{166.0, 1.0, 89.0, 58.0, 54.0, 521.0, 973.0, 46.0, 254.0, 72.0, 26.0, 396.0, 237.0, 0.075298, 28.3011, 696.0},
	{140.0, 0.0, 93.0, 55.0, 54.0, 535.0, 1045.0, 6.0, 20.0, 135.0, 40.0, 453.0, 200.0, 0.041999, 21.7998, 373.0},
	{125.0, 0.0, 109.0, 90.0, 81.0, 586.0, 964.0, 97.0, 82.0, 105.0, 43.0, 617.0, 163.0, 0.042698, 30.9014, 754.0},
	{147.0, 1.0, 104.0, 63.0, 64.0, 560.0, 972.0, 23.0, 95.0, 76.0, 24.0, 462.0, 233.0, 0.049499, 25.5005, 1072.0},
	{126.0, 0.0, 118.0, 97.0, 97.0, 542.0, 990.0, 18.0, 21.0, 102.0, 35.0, 589.0, 166.0, 0.040799, 21.6997, 923.0},
	{123.0, 0.0, 102.0, 97.0, 87.0, 526.0, 948.0, 113.0, 76.0, 124.0, 50.0, 572.0, 158.0, 0.0207, 37.4011, 653.0},
	{150.0, 0.0, 100.0, 109.0, 98.0, 531.0, 964.0, 9.0, 24.0, 87.0, 38.0, 559.0, 153.0, 0.0069, 44.0004, 1272.0},
	{177.0, 1.0, 87.0, 58.0, 56.0, 638.0, 974.0, 24.0, 349.0, 76.0, 28.0, 382.0, 254.0, 0.045198, 31.6995, 831.0},
	{133.0, 0.0, 104.0, 51.0, 47.0, 599.0, 1024.0, 7.0, 40.0, 99.0, 27.0, 425.0, 225.0, 0.053998, 16.6999, 566.0},
	{149.0, 1.0, 88.0, 61.0, 54.0, 515.0, 953.0, 36.0, 165.0, 86.0, 35.0, 395.0, 251.0, 0.047099, 27.3004, 826.0},
	{145.0, 1.0, 104.0, 82.0, 74.0, 560.0, 981.0, 96.0, 126.0, 88.0, 31.0, 488.0, 228.0, 0.038801, 29.3004, 1151.0},
	{148.0, 0.0, 122.0, 72.0, 66.0, 601.0, 998.0, 9.0, 19.0, 84.0, 20.0, 590.0, 144.0, 0.0251, 30.0001, 880.0},
	{141.0, 0.0, 109.0, 56.0, 54.0, 523.0, 968.0, 4.0, 2.0, 107.0, 37.0, 489.0, 170.0, 0.088904, 12.1996, 542.0},
	{162.0, 1.0, 99.0, 75.0, 70.0, 522.0, 996.0, 40.0, 208.0, 73.0, 27.0, 496.0, 224.0, 0.054902, 31.9989, 823.0},
	{136.0, 0.0, 121.0, 95.0, 96.0, 574.0, 1012.0, 29.0, 36.0, 111.0, 37.0, 622.0, 162.0, 0.0281, 30.0001, 1030.0},
	{139.0, 1.0, 88.0, 46.0, 41.0, 480.0, 968.0, 19.0, 49.0, 135.0, 53.0, 457.0, 249.0, 0.056202, 32.5996, 455.0},
	{126.0, 0.0, 104.0, 106.0, 97.0, 599.0, 989.0, 40.0, 24.0, 78.0, 25.0, 593.0, 171.0, 0.046598, 16.6999, 508.0},
	{130.0, 0.0, 121.0, 90.0, 91.0, 623.0, 1049.0, 3.0, 22.0, 113.0, 40.0, 588.0, 160.0, 0.052802, 16.0997, 849.0},
}
// NIST StRD Longley: TOTEMP, GNPDEFL, GNP, UNEMP, ARMED, POP, YEAR
@(private = "file")
_BR_LONGLEY := [16][7]f64{
	{60323.0, 83.0, 234289.0, 2356.0, 1590.0, 107608.0, 1947.0},
	{61122.0, 88.5, 259426.0, 2325.0, 1456.0, 108632.0, 1948.0},
	{60171.0, 88.2, 258054.0, 3682.0, 1616.0, 109773.0, 1949.0},
	{61187.0, 89.5, 284599.0, 3351.0, 1650.0, 110929.0, 1950.0},
	{63221.0, 96.2, 328975.0, 2099.0, 3099.0, 112075.0, 1951.0},
	{63639.0, 98.1, 346999.0, 1932.0, 3594.0, 113270.0, 1952.0},
	{64989.0, 99.0, 365385.0, 1870.0, 3547.0, 115094.0, 1953.0},
	{63761.0, 100.0, 363112.0, 3578.0, 3350.0, 116219.0, 1954.0},
	{66019.0, 101.2, 397469.0, 2904.0, 3048.0, 117388.0, 1955.0},
	{67857.0, 104.6, 419180.0, 2822.0, 2857.0, 118734.0, 1956.0},
	{68169.0, 108.4, 442769.0, 2936.0, 2798.0, 120445.0, 1957.0},
	{66513.0, 110.8, 444546.0, 4681.0, 2637.0, 121950.0, 1958.0},
	{68655.0, 112.6, 482704.0, 3813.0, 2552.0, 123366.0, 1959.0},
	{69564.0, 114.2, 502601.0, 3931.0, 2514.0, 125368.0, 1960.0},
	{69331.0, 115.7, 518173.0, 4806.0, 2572.0, 127852.0, 1961.0},
	{70551.0, 116.9, 554894.0, 4007.0, 2827.0, 130081.0, 1962.0},
}
// odinfmt: enable
