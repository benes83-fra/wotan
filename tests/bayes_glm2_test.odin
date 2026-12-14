package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// GLM families, group-level terms and the horseshoe in wotan/bayes on real
// data:
//
// - bayes_glm_log_density of 12 models at 3 random points each, against an
//   independent mpmath computation: negative binomial (MASS quine, epil),
//   gamma (airquality), Student t (stackloss, with default and other
//   priors), ordinal (wine, with judges), varying intercepts and slopes
//   (sleepstudy), crossed (Penicillin) and nested (Pastes) groupings, three
//   correlated coefficients per subject with LKJ(2) (epil, Poisson), the
//   horseshoe (UScrime). The reference takes the LKJ density on the
//   correlation matrix with a numerical Jacobian (wotan: on its Cholesky
//   factor, as Stan), and its normalizing constant was checked by
//   integration. Gradients against central differences; the natural
//   parameters (bayes_glm_natural) against the reference's.
// - bayes_glm (NUTS) against posterior means and sds within 4.5 Monte Carlo
//   standard errors: importance sampling for the fixed-effects models,
//   exact conditional normals averaged over the variance parameters for
//   sleepstudy and Penicillin.
// - prior draws: LKJ correlations, ordered cutpoints; replicated counts of
//   the negative binomial and ordinal models; new groups with correlated
//   effects; Scale_Prior .Gamma in bayes_meta; invalid input.
bayes_glm2_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: GLM families, group-level terms, horseshoe ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	models := _bt_models()

	// 1. log densities, gradients and natural parameters
	{
		wv, wg, wn := 0.0, 0.0, 0.0
		where_v, where_g, where_n := "", "", ""
		ok := true
		for &md in models {
			m, mok := by.bayes_glm_model(md.x, md.y, md.p, md.family, md.opts)
			if !mok {
				fmt.printfln("  %s: the model was refused", md.name)
				ok = false
				continue
			}
			defer by.bayes_glm_model_destroy(&m)
			g := make([]f64, m.dim)
			th := make([]f64, m.dim)
			defer {delete(g); delete(th)}
			if m.dim != len(md.points[0].x) {
				fmt.printfln("  %s: dim %d, want %d", md.name, m.dim, len(md.points[0].x))
				ok = false
				continue
			}
			for pt, k in md.points {
				copy(th, pt.x)
				lp := by.bayes_glm_log_density(th, g, &m)
				e := abs(lp - pt.lp) / max(1, abs(pt.lp))
				if !(e <= wv) {wv, where_v = e, fmt.tprintf("%s point %d", md.name, k)}
				for j in 0 ..< m.dim {
					h := 1e-5 * max(1, abs(th[j]))
					keep := th[j]
					th[j] = keep + h
					a := by.bayes_glm_log_density(th, nil, &m)
					th[j] = keep - h
					b := by.bayes_glm_log_density(th, nil, &m)
					th[j] = keep
					eg := abs((a - b) / (2 * h) - g[j]) / max(1, abs(g[j]), 1e-9 * abs(lp))
					if !(eg <=
						   wg) {wg, where_g = eg, fmt.tprintf("%s point %d parameter %d", md.name, k, j)}
				}
				nat := by.bayes_glm_natural(&m, th)
				defer delete(nat)
				if len(nat) != len(pt.nat) {
					fmt.printfln(
						"  %s: %d natural parameters, want %d",
						md.name,
						len(nat),
						len(pt.nat),
					)
					ok = false
					continue
				}
				for v, j in nat {
					en := abs(v - pt.nat[j]) / max(abs(pt.nat[j]), 1e-3)
					if !(en <=
						   wn) {wn, where_n = en, fmt.tprintf("%s point %d natural %d", md.name, k, j)}
				}
			}
		}
		fmt.printfln("  log density: worst relative error %.1e (%s)", wv, where_v)
		fmt.printfln("  gradient: worst error %.1e (%s)", wg, where_g)
		fmt.printfln("  natural parameters: worst relative error %.1e (%s)", wn, where_n)
		expect(
			&passed,
			&total,
			ok && wv < 1e-12,
			"bayes_glm_log_density: 12 models x 3 points against mpmath",
		)
		expect(
			&passed,
			&total,
			ok && wg < 1e-5,
			"bayes_glm_log_density: gradients against central differences",
		)
		expect(&passed, &total, ok && wn < 1e-12, "bayes_glm_natural against the reference")
	}

	// 2. NUTS against the reference posteriors
	fits: [len(_BT_FITS)]by.Bayes_Glm
	defer for &f in fits {by.bayes_glm_destroy(&f)}
	{
		zm, zs, rh := 0.0, 0.0, 0.0
		where_m, where_s := "", ""
		ok := true
		div := 0
		for &rf, k in _BT_FITS {
			md := &models[rf.model]
			fit, fok := by.bayes_glm(md.x, md.y, md.p, md.family, md.opts)
			if !fok || fit.q != rf.q {
				fmt.printfln("  %s: fit failed or q %d, want %d", md.name, fit.q, rf.q)
				ok = false
				by.bayes_glm_destroy(&fit)
				continue
			}
			fits[k] = fit
			div += fit.sample.divergences
			for j in 0 ..< fit.q {
				s := fit.summary[j]
				z1 :=
					abs(s.draws.mean - rf.mean[j]) /
					math.sqrt(s.mcse_mean * s.mcse_mean + rf.mean_se[j] * rf.mean_se[j])
				z2 :=
					abs(s.draws.sd - rf.sd[j]) /
					math.sqrt(s.mcse_sd * s.mcse_sd + rf.sd_se[j] * rf.sd_se[j])
				if !(z1 <= zm) {zm, where_m = z1, fmt.tprintf("%s parameter %d", md.name, j)}
				if !(z2 <= zs) {zs, where_s = z2, fmt.tprintf("%s parameter %d", md.name, j)}
				rh = max(rh, s.rhat)
			}
		}
		fmt.printfln(
			"  means: worst %.2f Monte Carlo errors (%s); sds: %.2f (%s); max R-hat %.4f, %d divergences",
			zm,
			where_m,
			zs,
			where_s,
			rh,
			div,
		)
		expect(
			&passed,
			&total,
			ok && zm < 4.5 && zs < 4.5 && rh < 1.01 && div == 0,
			"bayes_glm (NUTS): NB, gamma, Student t, ordinal, sleepstudy, Penicillin against the reference posteriors",
		)
	}

	// 3. predictions: replicated data against the expectations over the draws
	{
		zmax := 0.0
		where_ := ""
		for k in 0 ..< 4 {
			if k == 2 {continue} 	// Student t: heavy tails, no variance check
			fit := &fits[k]
			if fit.q == 0 {zmax = math.inf_f64(1); continue}
			md := &models[_BT_FITS[k].model]
			n, p := len(md.y), md.p
			rep := by.bayes_glm_replicate(fit^)
			defer delete(rep)
			S := fit.sample.chains * fit.sample.draws
			for i in 0 ..< n {
				m, e, v := 0.0, 0.0, 0.0
				for s in 0 ..< S {
					d := fit.draws[s * fit.q:(s + 1) * fit.q]
					eta := 0.0 if md.family == .Ordinal else d[0]
					for j in 0 ..< p {eta += d[fit.slope_index + j] * md.x[i * p + j]}
					m += rep[s * n + i]
					#partial switch md.family {
					case .Negative_Binomial:
						mu := math.exp(eta)
						e += mu
						v += mu + mu * mu / d[fit.aux_index]
					case .Gamma:
						mu := math.exp(eta)
						e += mu
						v += mu * mu / d[fit.aux_index]
					case .Ordinal:
						// P(y = k) from the cutpoints
						K1 := fit.slope_index
						e1, e2, prev := 0.0, 0.0, 0.0
						for c in 0 ..= K1 {
							cum := 1.0 if c == K1 else 1 / (1 + math.exp(-(d[c] - eta)))
							pk := cum - prev
							e1 += f64(c) * pk
							e2 += f64(c * c) * pk
							prev = cum
						}
						e += e1
						v += e2 - e1 * e1
					}
				}
				z := abs(m - e) / math.sqrt(v)
				if z > zmax {zmax, where_ = z, fmt.tprintf("%s row %d", md.name, i)}
			}
		}
		fmt.printfln("  replicated data: worst deviation %.2f standard errors (%s)", zmax, where_)
		expect(
			&passed,
			&total,
			zmax < 4.5,
			"bayes_glm_replicate: negative binomial, gamma and ordinal counts against their expectations",
		)

		// sleepstudy: a new subject at days 0 and 9, the rows sharing it
		sl := &fits[4]
		y_rep, pok := by.bayes_glm_predict(sl^, []f64{0, 9}, {groups = []int{18, 18}})
		defer delete(y_rep)
		S := sl.sample.chains * sl.sample.draws
		t := sl.terms[0]
		ev, ec, m9, m0, f9, f0, f09 := 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
		for s in 0 ..< S {
			d := sl.draws[s * sl.q:(s + 1) * sl.q]
			t1, t2, r := d[t.tau], d[t.tau + 1], d[t.cor]
			sg := d[sl.sigma_index]
			ev += sg * sg + t1 * t1 + 81 * t2 * t2 + 18 * r * t1 * t2
			ec += t1 * t1 + 9 * r * t1 * t2
			a9 := d[0] + 9 * d[1]
			f9 += a9
			f0 += d[0]
			f09 += d[0] * a9
			m9 += a9 * a9
			m0 += d[0] * d[0]
		}
		fS := f64(S)
		var_true := ev / fS + (m9 / fS - (f9 / fS) * (f9 / fS))
		cov_true := ec / fS + (f09 / fS - (f0 / fS) * (f9 / fS))
		a0, a9, v9, c09 := 0.0, 0.0, 0.0, 0.0
		for s in 0 ..< S {a0 += y_rep[2 * s]; a9 += y_rep[2 * s + 1]}
		a0 /= fS
		a9 /= fS
		for s in 0 ..< S {
			v9 += (y_rep[2 * s + 1] - a9) * (y_rep[2 * s + 1] - a9)
			c09 += (y_rep[2 * s] - a0) * (y_rep[2 * s + 1] - a9)
		}
		v9 /= fS - 1
		c09 /= fS - 1
		fmt.printfln(
			"  new subject at day 9: variance %.0f (expected %.0f), covariance with day 0 %.0f (expected %.0f)",
			v9,
			var_true,
			c09,
			cov_true,
		)

		// bayes_glm_mean with groups of two terms
		pen := &fits[5]
		pm := by.bayes_glm_mean(pen^, nil, 3, []int{2})
		defer delete(pm)
		sm := by.bayes_glm_mean(sl^, []f64{9}, 0)
		defer delete(sm)
		exact := true
		for s in 0 ..< S {
			d := pen.draws[s * pen.q:(s + 1) * pen.q]
			want := d[0] + d[pen.terms[0].u + 3] + d[pen.terms[1].u + 2]
			exact = exact && abs(pm[s] - want) <= 1e-12 * abs(want)
			e := sl.draws[s * sl.q:(s + 1) * sl.q]
			want2 := e[0] + 9 * e[1] + e[t.u] + 9 * e[t.u + 1]
			exact = exact && abs(sm[s] - want2) <= 1e-12 * abs(want2)
		}
		expect(
			&passed,
			&total,
			pok && abs(v9 / var_true - 1) < 0.1 && abs(c09 / cov_true - 1) < 0.15 && exact,
			"bayes_glm_predict: a new group with correlated effects; bayes_glm_mean with groups of crossed terms",
		)
	}

	// 4. prior draws
	{
		ok := true
		md := &models[_bt_index(models, "epil_d3")]
		pr, pok := by.bayes_glm_prior(md.x, md.y, md.p, md.family, md.opts, 20000)
		ok = ok && pok
		if pok {
			defer by.bayes_glm_destroy(&pr)
			t := pr.terms[0]
			// LKJ(2) in 3 dimensions: each correlation is 2 beta(2.5, 2.5) - 1, variance 1/6
			for c in 0 ..< 3 {
				m, v := 0.0, 0.0
				for s in 0 ..< 20000 {
					r := pr.draws[s * pr.q + t.cor + c]
					m += r
					v += r * r
				}
				m /= 20000
				v = v / 20000 - m * m
				fmt.printfln(
					"  LKJ(2) prior correlation %d: mean %.4f, variance %.4f (1/6)",
					c,
					m,
					v,
				)
				ok = ok && abs(m) < 5 * math.sqrt(1.0 / 6 / 20000) && abs(v * 6 - 1) < 0.05
			}
			mt := 0.0
			for s in 0 ..< 20000 {mt += pr.draws[s * pr.q + t.tau]}
			ok =
				ok &&
				abs(mt / 20000 - math.sqrt(2 / math.PI)) < 5 * math.sqrt((1 - 2 / math.PI) / 20000)
		}
		mo := &models[_bt_index(models, "ord_wine")]
		po, ook := by.bayes_glm_prior(mo.x, mo.y, mo.p, mo.family, mo.opts, 2000)
		ok = ok && ook
		if ook {
			defer by.bayes_glm_destroy(&po)
			for s in 0 ..< 2000 {
				for c in 1 ..< po.slope_index {ok = ok && po.draws[s * po.q + c] > po.draws[s * po.q + c - 1]}
			}
		}
		mt := &models[_bt_index(models, "t_stack")]
		ptt, tok := by.bayes_glm_prior(mt.x, mt.y, mt.p, mt.family, mt.opts, 20000)
		ok = ok && tok
		if tok {
			defer by.bayes_glm_destroy(&ptt)
			mn := 0.0
			for s in 0 ..< 20000 {mn += ptt.draws[s * ptt.q + ptt.nu_index]}
			fmt.printfln("  Student t prior: mean ν %.2f (gamma(2, rate 0.1): 20)", mn / 20000)
			ok = ok && abs(mn / 20000 - 20) < 5 * math.sqrt(200.0 / 20000)
		}
		expect(
			&passed,
			&total,
			ok,
			"bayes_glm_prior: LKJ correlations, half-normal τ, ordered cutpoints, gamma ν",
		)
	}

	// 5. the horseshoe and nested groups fit cleanly with a higher target acceptance
	{
		ok := true
		for name in ([2]string{"hs_uscrime", "pastes"}) {
			md := &models[_bt_index(models, name)]
			o := md.opts
			o.sample.target_accept = 0.99
			o.sample.draws = 2000
			fit, fok := by.bayes_glm(md.x, md.y, md.p, md.family, o)
			if !fok {ok = false; continue}
			d := by.sampler_diagnostics(fit.sample)
			rh := 0.0
			for s in fit.summary {rh = max(rh, s.rhat)}
			fmt.printfln(
				"  %s (target acceptance 0.99, 4 x 2000 draws): %d divergences, min E-BFMI %.2f, max R-hat %.4f",
				name,
				d.divergences,
				d.min_e_bfmi,
				rh,
			)
			ok = ok && d.ok && rh < 1.01
			by.bayes_glm_destroy(&fit)
		}
		expect(
			&passed,
			&total,
			ok,
			"bayes_glm: the horseshoe (UScrime) and nested groups (Pastes) without warnings at target acceptance 0.99, R-hat < 1.01",
		)
	}

	// 6. bayes_meta with a gamma prior on τ (BCG trials)
	{
		m, ok := by.bayes_meta(
			_BT_META_Y[:],
			_BT_META_S[:],
			{kind = .Gamma, df = 2, scale = 0.5},
			{0, 4},
		)
		w := 0.0
		if ok {
			defer by.bayes_meta_destroy(&m)
			sums := [3]by.Meta_Summary{m.tau, m.mu, m.prediction}
			for s, k in sums {
				got := [5]f64{s.mean, s.sd, s.median, s.lower, s.upper}
				for v, j in got {w = max(w, abs(v - _BT_META_SUM[k][j]) / max(abs(_BT_META_SUM[k][j]), 1e-3))}
			}
			for i in 0 ..< 13 {
				w = max(
					w,
					abs(m.theta_mean[i] - _BT_META_THETA[i][0]) /
					max(abs(_BT_META_THETA[i][0]), 1e-3),
				)
				w = max(w, abs(m.theta_sd[i] - _BT_META_THETA[i][1]) / _BT_META_THETA[i][1])
			}
			for v, j in ([3]f64{m.log_evidence, m.log_bf_tau, m.log_bf_mu}) {w = max(w, abs(v - _BT_META_LOG[j]) / max(1, abs(_BT_META_LOG[j])))}
		}
		fmt.printfln("  bayes_meta, gamma(2, 0.5) prior on τ: worst relative error %.1e", w)
		expect(
			&passed,
			&total,
			ok && w < 1e-10,
			"bayes_meta: Scale_Prior .Gamma against 22-digit mpmath",
		)
	}

	// 7. invalid input
	{
		ok := true
		y := []f64{1, 2, 3, 4}
		x := []f64{1, 2, 3, 5}
		bad :: proc(x, y: []f64, p: int, f: by.Glm_Family, o: by.Bayes_Glm_Options) -> bool {
			m, ok := by.bayes_glm_model(x, y, p, f, o)
			by.bayes_glm_model_destroy(&m)
			return !ok
		}
		ok = ok && bad(x, []f64{0, 1.5, 2, 3}, 1, .Ordinal, {})
		ok = ok && bad(x, []f64{1, 0, 2, 3}, 1, .Gamma, {})
		ok = ok && bad(x, []f64{0, 0, 0, 0}, 1, .Ordinal, {})
		ok = ok && bad(x, []f64{1, -1, 2, 3}, 1, .Negative_Binomial, {})
		g := []int{0, 0, 1, 1}
		ok =
			ok &&
			bad(x, y, 1, .Gaussian, {terms = []by.Glm_Group_Term{{groups = g, slopes = []int{1}}}})
		ok =
			ok &&
			bad(
				x,
				y,
				1,
				.Gaussian,
				{terms = []by.Glm_Group_Term{{groups = g, no_intercept = true}}},
			)
		ok =
			ok &&
			bad(
				x,
				y,
				1,
				.Gaussian,
				{terms = []by.Glm_Group_Term{{groups = g, slopes = []int{0, 0}}}},
			)
		ok =
			ok &&
			bad(x, y, 1, .Gaussian, {terms = []by.Glm_Group_Term{{groups = []int{0, 2, 2, 2}}}})
		ok = ok && bad(x, y, 1, .Gaussian, {prior_intercept = {kind = .Horseshoe}})
		ok = ok && bad(nil, y, 0, .Gaussian, {prior = {kind = .Horseshoe}})
		ok = ok && bad(x, y, 1, .Gaussian, {prior_tau = {kind = .Jeffreys}, groups = g})
		ok = ok && bad(x, y, 1, .Gaussian, {lkj = -1})
		ok = ok && bad(x, y, 1, .Gaussian, {prior_df = {kind = .Gamma, scale = 1, df = -2}})
		ok =
			ok &&
			!bad(
					x,
					y,
					1,
					.Gaussian,
					{
						terms = []by.Glm_Group_Term {
							{groups = g, no_intercept = true, slopes = []int{0}},
						},
					},
				)
		expect(&passed, &total, ok, "invalid input refused")
	}

	fmt.printf("Bayes GLM families and terms: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

@(private = "file")
_Bt_Point :: struct {
	x, nat: []f64,
	lp:     f64,
}

@(private = "file")
_Bt_Model :: struct {
	name:   string,
	family: by.Glm_Family,
	p:      int,
	x, y:   []f64,
	opts:   by.Bayes_Glm_Options,
	points: [3]_Bt_Point,
}

@(private = "file")
_Bt_Fit :: struct {
	model:                    int,
	q:                        int,
	mean, sd, mean_se, sd_se: [64]f64,
}

@(private = "file")
_bt_index :: proc(models: []_Bt_Model, name: string) -> int {
	for m, i in models {if m.name == name {return i}}
	return -1
}

// the models of the references, with their data
@(private = "file")
_bt_models :: proc() -> []_Bt_Model {
	ms := make([]_Bt_Model, 12, context.temp_allocator)
	{ 	// nb_quine
		m := &ms[0]
		m.name, m.family, m.p = "nb_quine", .Negative_Binomial, 6
		m.x = _BT_NB_QUINE_X[:876]
		m.y = _BT_NB_QUINE_Y[:]
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_NB_QUINE_PX[k][:],
				nat = _BT_NB_QUINE_PN[k][:],
				lp  = _BT_NB_QUINE_LP[k],
			}}
	}
	{ 	// gamma_air
		m := &ms[1]
		m.name, m.family, m.p = "gamma_air", .Gamma, 2
		m.x = _BT_GAMMA_AIR_X[:232]
		m.y = _BT_GAMMA_AIR_Y[:]
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_GAMMA_AIR_PX[k][:],
				nat = _BT_GAMMA_AIR_PN[k][:],
				lp  = _BT_GAMMA_AIR_LP[k],
			}}
	}
	{ 	// t_stack
		m := &ms[2]
		m.name, m.family, m.p = "t_stack", .Student_T, 3
		m.x = _BT_T_STACK_X[:63]
		m.y = _BT_T_STACK_Y[:]
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_T_STACK_PX[k][:],
				nat = _BT_T_STACK_PN[k][:],
				lp  = _BT_T_STACK_LP[k],
			}}
	}
	{ 	// t_stack_priors
		m := &ms[3]
		m.name, m.family, m.p = "t_stack_priors", .Student_T, 3
		m.x = _BT_T_STACK_PRIORS_X[:63]
		m.y = _BT_T_STACK_PRIORS_Y[:]
		m.opts.prior = {
			kind  = .Normal,
			loc   = 0.0,
			scale = 2.0,
			df    = 0.0,
		}
		m.opts.prior_intercept = {
			kind  = .Student_T,
			loc   = 15.0,
			scale = 20.0,
			df    = 3.0,
		}
		m.opts.prior_sigma = {
			kind  = .Half_Cauchy,
			scale = 5.0,
			df    = 0.0,
		}
		m.opts.prior_df = {
			kind  = .Gamma,
			scale = 5.0,
			df    = 3.0,
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_T_STACK_PRIORS_PX[k][:],
				nat = _BT_T_STACK_PRIORS_PN[k][:],
				lp  = _BT_T_STACK_PRIORS_LP[k],
			}}
	}
	{ 	// ord_wine
		m := &ms[4]
		m.name, m.family, m.p = "ord_wine", .Ordinal, 2
		m.x = _BT_ORD_WINE_X[:144]
		m.y = _BT_ORD_WINE_Y[:]
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_ORD_WINE_PX[k][:],
				nat = _BT_ORD_WINE_PN[k][:],
				lp  = _BT_ORD_WINE_LP[k],
			}}
	}
	{ 	// ord_wine_judge
		m := &ms[5]
		m.name, m.family, m.p = "ord_wine_judge", .Ordinal, 2
		m.x = _BT_ORD_WINE_JUDGE_X[:144]
		m.y = _BT_ORD_WINE_JUDGE_Y[:]
		m.opts.terms = make([]by.Glm_Group_Term, 1, context.temp_allocator)
		m.opts.terms[0] = {
			groups       = _BT_ORD_WINE_JUDGE_G0[:],
			no_intercept = false,
			slopes       = nil,
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_ORD_WINE_JUDGE_PX[k][:],
				nat = _BT_ORD_WINE_JUDGE_PN[k][:],
				lp  = _BT_ORD_WINE_JUDGE_LP[k],
			}}
	}
	{ 	// sleep
		m := &ms[6]
		m.name, m.family, m.p = "sleep", .Gaussian, 1
		m.x = _BT_SLEEP_X[:180]
		m.y = _BT_SLEEP_Y[:]
		m.opts.terms = make([]by.Glm_Group_Term, 1, context.temp_allocator)
		m.opts.terms[0] = {
			groups       = _BT_SLEEP_G0[:],
			no_intercept = false,
			slopes       = _BT_SLEEP_S0[:],
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_SLEEP_PX[k][:],
				nat = _BT_SLEEP_PN[k][:],
				lp  = _BT_SLEEP_LP[k],
			}}
	}
	{ 	// penicillin
		m := &ms[7]
		m.name, m.family, m.p = "penicillin", .Gaussian, 0
		m.x = _BT_PENICILLIN_X[:0]
		m.y = _BT_PENICILLIN_Y[:]
		m.opts.terms = make([]by.Glm_Group_Term, 2, context.temp_allocator)
		m.opts.terms[0] = {
			groups       = _BT_PENICILLIN_G0[:],
			no_intercept = false,
			slopes       = nil,
		}
		m.opts.terms[1] = {
			groups       = _BT_PENICILLIN_G1[:],
			no_intercept = false,
			slopes       = nil,
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_PENICILLIN_PX[k][:],
				nat = _BT_PENICILLIN_PN[k][:],
				lp  = _BT_PENICILLIN_LP[k],
			}}
	}
	{ 	// pastes
		m := &ms[8]
		m.name, m.family, m.p = "pastes", .Gaussian, 0
		m.x = _BT_PASTES_X[:0]
		m.y = _BT_PASTES_Y[:]
		m.opts.terms = make([]by.Glm_Group_Term, 2, context.temp_allocator)
		m.opts.terms[0] = {
			groups       = _BT_PASTES_G0[:],
			no_intercept = false,
			slopes       = nil,
		}
		m.opts.terms[1] = {
			groups       = _BT_PASTES_G1[:],
			no_intercept = false,
			slopes       = nil,
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_PASTES_PX[k][:],
				nat = _BT_PASTES_PN[k][:],
				lp  = _BT_PASTES_LP[k],
			}}
	}
	{ 	// epil_d3
		m := &ms[9]
		m.name, m.family, m.p = "epil_d3", .Poisson, 5
		m.x = _BT_EPIL_D3_X[:1180]
		m.y = _BT_EPIL_D3_Y[:]
		m.opts.terms = make([]by.Glm_Group_Term, 1, context.temp_allocator)
		m.opts.terms[0] = {
			groups       = _BT_EPIL_D3_G0[:],
			no_intercept = false,
			slopes       = _BT_EPIL_D3_S0[:],
		}
		m.opts.prior_tau = {
			kind  = .Half_Normal,
			scale = 1.0,
			df    = 0.0,
		}
		m.opts.lkj = 2.0
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_EPIL_D3_PX[k][:],
				nat = _BT_EPIL_D3_PN[k][:],
				lp  = _BT_EPIL_D3_LP[k],
			}}
	}
	{ 	// epil_nb
		m := &ms[10]
		m.name, m.family, m.p = "epil_nb", .Negative_Binomial, 4
		m.x = _BT_EPIL_NB_X[:944]
		m.y = _BT_EPIL_NB_Y[:]
		m.opts.terms = make([]by.Glm_Group_Term, 1, context.temp_allocator)
		m.opts.terms[0] = {
			groups       = _BT_EPIL_NB_G0[:],
			no_intercept = false,
			slopes       = nil,
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_EPIL_NB_PX[k][:],
				nat = _BT_EPIL_NB_PN[k][:],
				lp  = _BT_EPIL_NB_LP[k],
			}}
	}
	{ 	// hs_uscrime
		m := &ms[11]
		m.name, m.family, m.p = "hs_uscrime", .Gaussian, 15
		m.x = _BT_HS_USCRIME_X[:705]
		m.y = _BT_HS_USCRIME_Y[:]
		m.opts.prior = {
			kind = .Horseshoe,
		}
		for k in 0 ..< 3 {m.points[k] = {
				x   = _BT_HS_USCRIME_PX[k][:],
				nat = _BT_HS_USCRIME_PN[k][:],
				lp  = _BT_HS_USCRIME_LP[k],
			}}
	}
	return ms
}

// odinfmt: disable
@(private = "file") _BT_NB_QUINE_X := [876]f64{0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0}
@(private = "file") _BT_NB_QUINE_Y := [146]f64{2.0, 11.0, 14.0, 5.0, 5.0, 13.0, 20.0, 22.0, 6.0, 6.0, 15.0, 7.0, 14.0, 6.0, 32.0, 53.0, 57.0, 14.0, 16.0, 16.0, 17.0, 40.0, 43.0, 46.0, 8.0, 23.0, 23.0, 28.0, 34.0, 36.0, 38.0, 3.0, 5.0, 11.0, 24.0, 45.0, 5.0, 6.0, 6.0, 9.0, 13.0, 23.0, 25.0, 32.0, 53.0, 54.0, 5.0, 5.0, 11.0, 17.0, 19.0, 8.0, 13.0, 14.0, 20.0, 47.0, 48.0, 60.0, 81.0, 2.0, 0.0, 2.0, 3.0, 5.0, 10.0, 14.0, 21.0, 36.0, 40.0, 6.0, 17.0, 67.0, 0.0, 0.0, 2.0, 7.0, 11.0, 12.0, 0.0, 0.0, 5.0, 5.0, 5.0, 11.0, 17.0, 3.0, 4.0, 22.0, 30.0, 36.0, 8.0, 0.0, 1.0, 5.0, 7.0, 16.0, 27.0, 0.0, 30.0, 10.0, 14.0, 27.0, 41.0, 69.0, 25.0, 10.0, 11.0, 20.0, 33.0, 5.0, 7.0, 0.0, 1.0, 5.0, 5.0, 5.0, 5.0, 7.0, 11.0, 15.0, 5.0, 14.0, 6.0, 6.0, 7.0, 28.0, 0.0, 5.0, 14.0, 2.0, 2.0, 3.0, 8.0, 10.0, 12.0, 1.0, 1.0, 9.0, 22.0, 3.0, 3.0, 5.0, 15.0, 18.0, 22.0, 37.0}
@(private = "file") _BT_NB_QUINE_PX := [3][8]f64{{2.653737342868641, 0.13833496271995674, 0.6638576380351824, 0.6618912601743905, -0.463145871998801, 0.6131905949397949, -0.7675371515506251, -0.05809439253416991}, {2.708985904973182, -0.22373436088833332, 0.11812932928710503, 0.05327555272517067, -0.92798854904658, -0.35896097601088783, 0.6341477544313376, -0.2522645187611162}, {2.8970456483761327, -0.7299484619901833, 0.48170184892574824, 1.082240307341415, -0.7868329730523614, -1.6265340847509104, 0.07668099702148004, -0.02871849527782183}}
@(private = "file") _BT_NB_QUINE_PN := [3][8]f64{{2.391627696203213, 0.13833496271995674, 0.6638576380351824, 0.6618912601743905, -0.463145871998801, 0.6131905949397949, -0.7675371515506251, 0.9435608781306956}, {2.818535769844025, -0.22373436088833332, 0.11812932928710503, 0.05327555272517067, -0.92798854904658, -0.35896097601088783, 0.6341477544313376, 0.7770391694433257}, {3.2734065820265497, -0.7299484619901833, 0.48170184892574824, 1.082240307341415, -0.7868329730523614, -1.6265340847509104, 0.07668099702148004, 0.9716899612820702}}
@(private = "file") _BT_NB_QUINE_LP := [3]f64{-650.350894598072, -599.8660993939532, -672.2435080956221}
@(private = "file") _BT_GAMMA_AIR_X := [232]f64{67.0, 7.4, 72.0, 8.0, 74.0, 12.6, 62.0, 11.5, 66.0, 14.9, 65.0, 8.6, 59.0, 13.8, 61.0, 20.1, 74.0, 6.9, 69.0, 9.7, 66.0, 9.2, 68.0, 10.9, 58.0, 13.2, 64.0, 11.5, 66.0, 12.0, 57.0, 18.4, 68.0, 11.5, 62.0, 9.7, 59.0, 9.7, 73.0, 16.6, 61.0, 9.7, 61.0, 12.0, 67.0, 12.0, 81.0, 14.9, 79.0, 5.7, 76.0, 7.4, 82.0, 9.7, 90.0, 13.8, 87.0, 11.5, 82.0, 8.0, 77.0, 14.9, 72.0, 20.7, 65.0, 9.2, 73.0, 11.5, 76.0, 10.3, 84.0, 4.1, 85.0, 9.2, 81.0, 9.2, 83.0, 4.6, 83.0, 10.9, 88.0, 5.1, 92.0, 6.3, 92.0, 5.7, 89.0, 7.4, 73.0, 14.3, 81.0, 14.9, 80.0, 14.3, 81.0, 6.9, 82.0, 10.3, 84.0, 6.3, 87.0, 5.1, 85.0, 11.5, 74.0, 6.9, 86.0, 8.6, 85.0, 8.0, 82.0, 8.6, 86.0, 12.0, 88.0, 7.4, 86.0, 7.4, 83.0, 7.4, 81.0, 9.2, 81.0, 6.9, 81.0, 13.8, 82.0, 7.4, 86.0, 6.9, 85.0, 7.4, 87.0, 4.6, 89.0, 4.0, 90.0, 10.3, 90.0, 8.0, 86.0, 11.5, 82.0, 11.5, 80.0, 9.7, 77.0, 10.3, 79.0, 6.3, 76.0, 7.4, 78.0, 10.9, 78.0, 10.3, 77.0, 15.5, 72.0, 14.3, 79.0, 9.7, 81.0, 3.4, 86.0, 8.0, 97.0, 9.7, 94.0, 2.3, 96.0, 6.3, 94.0, 6.3, 91.0, 6.9, 92.0, 5.1, 93.0, 2.8, 93.0, 4.6, 87.0, 7.4, 84.0, 15.5, 80.0, 10.9, 78.0, 10.3, 75.0, 10.9, 73.0, 9.7, 81.0, 14.9, 76.0, 15.5, 77.0, 6.3, 71.0, 10.9, 71.0, 11.5, 78.0, 6.9, 67.0, 13.8, 76.0, 10.3, 68.0, 10.3, 82.0, 8.0, 64.0, 12.6, 71.0, 9.2, 81.0, 10.3, 69.0, 10.3, 63.0, 16.6, 70.0, 6.9, 75.0, 14.3, 76.0, 8.0, 68.0, 11.5}
@(private = "file") _BT_GAMMA_AIR_Y := [116]f64{41.0, 36.0, 12.0, 18.0, 28.0, 23.0, 19.0, 8.0, 7.0, 16.0, 11.0, 14.0, 18.0, 14.0, 34.0, 6.0, 30.0, 11.0, 1.0, 11.0, 4.0, 32.0, 23.0, 45.0, 115.0, 37.0, 29.0, 71.0, 39.0, 23.0, 21.0, 37.0, 20.0, 12.0, 13.0, 135.0, 49.0, 32.0, 64.0, 40.0, 77.0, 97.0, 97.0, 85.0, 10.0, 27.0, 7.0, 48.0, 35.0, 61.0, 79.0, 63.0, 16.0, 80.0, 108.0, 20.0, 52.0, 82.0, 50.0, 64.0, 59.0, 39.0, 9.0, 16.0, 78.0, 35.0, 66.0, 122.0, 89.0, 110.0, 44.0, 28.0, 65.0, 22.0, 59.0, 23.0, 31.0, 44.0, 21.0, 9.0, 45.0, 168.0, 73.0, 76.0, 118.0, 84.0, 85.0, 96.0, 78.0, 73.0, 91.0, 47.0, 32.0, 20.0, 23.0, 21.0, 24.0, 44.0, 21.0, 28.0, 9.0, 13.0, 46.0, 18.0, 13.0, 24.0, 16.0, 13.0, 23.0, 36.0, 7.0, 14.0, 30.0, 14.0, 18.0, 20.0}
@(private = "file") _BT_GAMMA_AIR_PX := [3][4]f64{{3.3805831687715138, 0.030007018004692264, 0.16808827827940864, 0.3384147398537096}, {3.533448894302979, 0.06489835317642051, 0.030176789631187383, 0.22490241456912657}, {3.8988496030779283, 0.019248602156124762, -0.02134025850786863, 0.7030586002553653}}
@(private = "file") _BT_GAMMA_AIR_PN := [3][4]f64{{-0.6137822104356306, 0.030007018004692264, 0.16808827827940864, 1.4027221475597516}, {-1.8178362055305106, 0.06489835317642051, 0.030176789631187383, 1.2522005137027004}, {2.6104067794290207, 0.019248602156124762, -0.02134025850786863, 2.019921400990548}}
@(private = "file") _BT_GAMMA_AIR_LP := [3]f64{-622.0607854678017, -527.8716870615307, -528.7088558644881}
@(private = "file") _BT_T_STACK_X := [63]f64{80.0, 27.0, 89.0, 80.0, 27.0, 88.0, 75.0, 25.0, 90.0, 62.0, 24.0, 87.0, 62.0, 22.0, 87.0, 62.0, 23.0, 87.0, 62.0, 24.0, 93.0, 62.0, 24.0, 93.0, 58.0, 23.0, 87.0, 58.0, 18.0, 80.0, 58.0, 18.0, 89.0, 58.0, 17.0, 88.0, 58.0, 18.0, 82.0, 58.0, 19.0, 93.0, 50.0, 18.0, 89.0, 50.0, 18.0, 86.0, 50.0, 19.0, 72.0, 50.0, 19.0, 79.0, 50.0, 20.0, 80.0, 56.0, 20.0, 82.0, 70.0, 20.0, 91.0}
@(private = "file") _BT_T_STACK_Y := [21]f64{42.0, 37.0, 37.0, 28.0, 18.0, 18.0, 19.0, 20.0, 15.0, 14.0, 14.0, 13.0, 11.0, 12.0, 8.0, 7.0, 8.0, 8.0, 9.0, 15.0, 15.0}
@(private = "file") _BT_T_STACK_PX := [3][6]f64{{23.717349371648133, 0.015259639637056224, 1.904495345617843, 0.43086048832215573, 1.5051479076903775, 1.296858514786478}, {18.86464508999179, 0.12321031042697557, 0.497501851085499, 0.8707544704387049, 1.6476468669657856, 1.4648825571625819}, {18.75228172334172, 0.19973305997798368, 0.7390265707600854, -0.24808311698181465, 2.1805144287923715, 2.335748809396166}}
@(private = "file") _BT_T_STACK_PN := [3][6]f64{{-54.557656611584015, 0.015259639637056224, 1.904495345617843, 0.43086048832215573, 4.5048198785194495, 3.6577877134636307}, {-74.209369405134, 0.12321031042697557, 0.497501851085499, 0.8707544704387049, 5.194741515774649, 4.327035031186927}, {12.49878572392596, 0.19973305997798368, 0.7390265707600854, -0.24808311698181465, 8.850858224097145, 10.33719762268914}}
@(private = "file") _BT_T_STACK_LP := [3]f64{-95.05243579505554, -88.70812476642429, -85.97353424828299}
@(private = "file") _BT_T_STACK_PRIORS_X := [63]f64{80.0, 27.0, 89.0, 80.0, 27.0, 88.0, 75.0, 25.0, 90.0, 62.0, 24.0, 87.0, 62.0, 22.0, 87.0, 62.0, 23.0, 87.0, 62.0, 24.0, 93.0, 62.0, 24.0, 93.0, 58.0, 23.0, 87.0, 58.0, 18.0, 80.0, 58.0, 18.0, 89.0, 58.0, 17.0, 88.0, 58.0, 18.0, 82.0, 58.0, 19.0, 93.0, 50.0, 18.0, 89.0, 50.0, 18.0, 86.0, 50.0, 19.0, 72.0, 50.0, 19.0, 79.0, 50.0, 20.0, 80.0, 56.0, 20.0, 82.0, 70.0, 20.0, 91.0}
@(private = "file") _BT_T_STACK_PRIORS_Y := [21]f64{42.0, 37.0, 37.0, 28.0, 18.0, 18.0, 19.0, 20.0, 15.0, 14.0, 14.0, 13.0, 11.0, 12.0, 8.0, 7.0, 8.0, 8.0, 9.0, 15.0, 15.0}
@(private = "file") _BT_T_STACK_PRIORS_PX := [3][6]f64{{15.949509414732969, 0.00409274913612168, -1.7452246196248258, -0.6258766981302266, 1.979230018709379, 1.922146502763483}, {16.230829157916535, 0.022579729926077204, -0.7282126256341706, 0.6124532124442876, 2.148947676007494, 1.623170516940107}, {16.84138512924661, -0.259215267229874, -0.6790374737857838, -0.39175597823632363, 1.6069095946314618, 2.1908909423957503}}
@(private = "file") _BT_T_STACK_PRIORS_PN := [3][6]f64{{106.52233726482964, 0.00409274913612168, -1.7452246196248258, -0.6258766981302266, 7.237168355025535, 6.835615400438673}, {-22.61777584538364, 0.022579729926077204, -0.7282126256341706, 0.6124532124442876, 8.575829096422432, 5.069136649155364}, {80.63279501334331, -0.259215267229874, -0.6790374737857838, -0.39175597823632363, 4.9873743785042635, 8.943177422220487}}
@(private = "file") _BT_T_STACK_PRIORS_LP := [3]f64{-109.8639447256976, -91.18658049048439, -118.25134775174799}
@(private = "file") _BT_ORD_WINE_X := [144]f64{0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0}
@(private = "file") _BT_ORD_WINE_Y := [72]f64{1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0, 4.0, 3.0, 1.0, 2.0, 2.0, 1.0, 4.0, 4.0, 3.0, 3.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 4.0, 2.0, 1.0, 2.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 1.0, 1.0, 3.0, 4.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 0.0, 1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 3.0}
@(private = "file") _BT_ORD_WINE_PX := [3][6]f64{{-2.4660325605931077, 0.6115638464470876, 0.5617581543671932, -0.15974282631643513, 0.799188109463033, -0.7681016978985483}, {-2.2848947265161472, 0.6054856115514752, 0.09034178252487424, 0.29208205260829556, -0.17141437116093405, -0.08977763437061853}, {-2.4770562769396864, 0.6368481172712579, 0.6593366192656019, -1.0071799309716516, -0.916797910706169, -0.1098124151424443}}
@(private = "file") _BT_ORD_WINE_PN := [3][6]f64{{-2.4504893548108653, -0.6071775522575625, 1.1465756078846863, 1.998938573990121, 0.799188109463033, -0.7681016978985483}, {-2.4154907292819234, -0.5833490272132485, 0.511199290056726, 1.8504121890993597, -0.17141437116093405, -0.08977763437061853}, {-2.9903614398639933, -1.0998486356108208, 0.8336606204632832, 1.1989081723394144, -0.916797910706169, -0.1098124151424443}}
@(private = "file") _BT_ORD_WINE_LP := [3]f64{-114.3651038455003, -117.63714248389886, -133.63873621176077}
@(private = "file") _BT_ORD_WINE_JUDGE_X := [144]f64{0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0}
@(private = "file") _BT_ORD_WINE_JUDGE_Y := [72]f64{1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0, 4.0, 3.0, 1.0, 2.0, 2.0, 1.0, 4.0, 4.0, 3.0, 3.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 4.0, 2.0, 1.0, 2.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 1.0, 1.0, 3.0, 4.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 0.0, 1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 3.0}
@(private = "file") _BT_ORD_WINE_JUDGE_G0 := [72]int{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8}
@(private = "file") _BT_ORD_WINE_JUDGE_PX := [3][16]f64{{-2.509216305615297, 0.7663848069773925, 0.23453935150358812, 0.27044950154882935, 0.462104380590309, 0.4673195455453434, -1.6942310795206565, 0.5518699835070161, -1.7581030469484338, -1.3508086472852496, 1.8378863199202862, -1.2190928391774982, 0.7883438936705897, 0.47714433144645957, 0.27414741919208335, 0.5003236179376905}, {-2.3013290283587744, 0.6762715082598783, 0.14788240912918, 0.2066785135718564, 0.467638216162794, 0.08709909217467054, -1.712600550270103, 0.8899669934941641, -0.23411766515232296, 1.4225074106319773, -0.20803375499412396, 0.2750442205988152, -0.7408708613945436, -0.2680222250553257, 0.5197380239609254, -0.3715633014432127}, {-2.253299012307358, 0.6162240528534448, 0.27649309070217737, 0.023934178929311545, 0.2291373440707333, -1.6871091244872773, -1.7683534778600483, -0.27976977859046537, -0.16235663897832944, 0.41564315204641955, 0.7381603701472531, 0.10004122133736229, 0.6735959687623707, 0.14572262153415438, -0.5310146504508026, 1.2204625177773194}}
@(private = "file") _BT_ORD_WINE_JUDGE_PN := [3][16]f64{{-2.0445043425474707, 0.10746803601653761, 1.3717942606113562, 2.682347674754185, 0.462104380590309, 0.4673195455453434, 0.18374045652430787, 0.1014008427116414, -0.32303465646308194, -0.24819819752917455, 0.33769407146193353, -0.22399667481598817, 0.14485066692118456, 0.08767071728795815, 0.0503719719573142, 0.09192968996976465}, {-2.0239603741900423, -0.05742852573674198, 1.1019480305113551, 2.3315352431431324, 0.467638216162794, 0.08709909217467054, 0.1803960530866426, 0.16054653300373295, -0.04223390275133927, 0.25661472236450866, -0.03752846830973359, 0.04961689182031811, -0.1336501792424767, -0.04835015153948061, 0.09375868816160182, -0.06702855305219799}, {-2.98228490251563, -1.130362839277943, 0.18813500351406973, 1.2123579037380476, 0.2291373440707333, -1.6871091244872773, 0.17061367687880885, -0.047732550604889554, -0.027700263141778123, 0.07091440644013745, 0.12594025487704538, 0.017068400611814128, 0.11492468496129135, 0.02486227226436117, -0.09059836198992688, 0.2082275976507571}}
@(private = "file") _BT_ORD_WINE_JUDGE_LP := [3]f64{-123.84764237630222, -120.90956494321993, -142.3221347357873}
@(private = "file") _BT_SLEEP_X := [180]f64{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}
@(private = "file") _BT_SLEEP_Y := [180]f64{249.56, 258.7047, 250.8006, 321.4398, 356.8519, 414.6901, 382.2038, 290.1486, 430.5853, 466.3535, 222.7339, 205.2658, 202.9778, 204.707, 207.7161, 215.9618, 213.6303, 217.7272, 224.2957, 237.3142, 199.0539, 194.3322, 234.32, 232.8416, 229.3074, 220.4579, 235.4208, 255.7511, 261.0125, 247.5153, 321.5426, 300.4002, 283.8565, 285.133, 285.7973, 297.5855, 280.2396, 318.2613, 305.3495, 354.0487, 287.6079, 285.0, 301.8206, 320.1153, 316.2773, 293.3187, 290.075, 334.8177, 293.7469, 371.5811, 234.8606, 242.8118, 272.9613, 309.7688, 317.4629, 309.9976, 454.1619, 346.8311, 330.3003, 253.8644, 283.8424, 289.555, 276.7693, 299.8097, 297.171, 338.1665, 332.0265, 348.8399, 333.36, 362.0428, 265.4731, 276.2012, 243.3647, 254.6723, 279.0244, 284.1912, 305.5248, 331.5229, 335.7469, 377.299, 241.6083, 273.9472, 254.4907, 270.8021, 251.4519, 254.6362, 245.4523, 235.311, 235.7541, 237.2466, 312.3666, 313.8058, 291.6112, 346.1222, 365.7324, 391.8385, 404.2601, 416.6923, 455.8643, 458.9167, 236.1032, 230.3167, 238.9256, 254.922, 250.7103, 269.7744, 281.5648, 308.102, 336.2806, 351.6451, 256.2968, 243.4543, 256.2046, 255.5271, 268.9165, 329.7247, 379.4445, 362.9184, 394.4872, 389.0527, 250.5265, 300.0576, 269.8939, 280.5891, 271.8274, 304.6336, 287.7466, 266.5955, 321.5418, 347.5655, 221.6771, 298.1939, 326.8785, 346.8555, 348.7402, 352.8287, 354.4266, 360.4326, 375.6406, 388.5417, 271.9235, 268.4369, 257.2424, 277.6566, 314.8222, 317.2135, 298.1353, 348.1229, 340.28, 366.5131, 225.264, 234.5235, 238.9008, 240.473, 267.5373, 344.1937, 281.1481, 347.5855, 365.163, 372.2288, 269.8804, 272.4428, 277.8989, 281.7895, 279.1705, 284.512, 259.2658, 304.6306, 350.7807, 369.4692, 269.4117, 273.474, 297.5968, 310.6316, 287.1726, 329.6076, 334.4818, 343.2199, 369.1417, 364.1236}
@(private = "file") _BT_SLEEP_G0 := [180]int{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17}
@(private = "file") _BT_SLEEP_S0 := [1]int{0}
@(private = "file") _BT_SLEEP_PX := [3][42]f64{{293.78378407809936, -6.969452091955745, 3.356731905546973, 2.61523474589067, 1.8691564139692118, 0.6089165770032627, -0.1215581446511088, 0.4105576246958083, -0.6211635150037085, -0.6646146091163274, -0.3272563688199603, -0.5450180338732546, -1.1514954773313006, -1.669577712168397, -0.9435193894617282, 1.7909169051118676, 0.6298116347416083, -0.2003114492449963, -0.06984553719807364, 0.15613858256175095, 0.06084216296809447, 0.7417993680458858, -0.9681218048268818, 0.5676897157860534, -1.4439188107623886, -0.04290487727158535, -0.11164614280259579, 0.5094715645068536, -0.8167776226858093, 1.012779625727204, 0.006045111938851353, -0.3228380647633269, 1.2612837389040772, -0.20455945352159904, 0.8157407498317097, 0.5797207354375921, -0.2715710934537996, -0.45095142653703685, -0.4224645123121204, 0.014924518284365968, -0.7909714743842462, 0.5209969588395735}, {294.3644156625113, -2.4870115791651655, 3.9326375118051184, 2.774839167739194, 0.9106790703542126, 0.7109972511709907, 0.957787022538598, -0.044168749814202594, 0.737306939287084, 0.9616596121125441, 0.1235060109472654, -0.901538722774922, 0.4678519508380808, -2.654653135478102, 0.6603690573355896, -1.2668661805134187, 0.4298205548219576, 0.5120847703424793, 0.09162608107446399, 0.10043459589592722, -0.014904586521163476, -0.032238048725291804, -0.39369839906363113, -1.378872244422926, -0.9442897454664511, -0.483525052443669, 0.7566234833295004, 0.7760686114102219, -1.578341134738534, -0.4206640915566935, -0.9194534740483702, -0.6476321364583391, -1.6934419016843516, 0.4582086978156976, 0.7181135451400802, 1.4050926780075372, -0.763079259113111, 1.0476168338467937, 1.5500355548230644, -0.27056783034611415, 0.7766333084524656, -0.34929754494886156}, {311.44468379832074, -0.630593018395492, 3.6984700026231967, 2.895168561670482, 1.6748442829882653, -0.397545367228295, 0.8577680985188731, 1.174366244274001, 2.1353191917117718, 0.13732597798552473, -1.5375790353667995, 0.9448205679352915, -0.17527455203597275, 2.71103967225905, -0.052978990480074054, -0.26878808377054636, 0.12308351204508962, -1.185796382177108, 1.4535634799506547, 1.428942252493943, 1.3708674879599028, 1.1008920118129242, -0.8694768519242463, -1.3245981437319592, 0.806405779118154, 0.49929192917397647, 1.0448103860081561, 0.6333233203384959, -0.2148476674544478, -0.3211400958003409, 2.55475167894586, 1.013174788900599, 0.06475998913317851, 0.2800581805404059, 0.5565832949828057, -0.6041982009471315, -0.5043148216721098, 0.18751507977999737, -0.5884455868633748, -1.8718788855749835, -1.163992644817995, 1.0918659982552397}}
@(private = "file") _BT_SLEEP_PN := [3][42]f64{{325.1463184919002, -6.969452091955745, 28.6952586575126, 13.67042507737517, 6.482825271088775, 0.5433639999985583, -1.661751508997716, 1.806190711919344, -8.491569292657204, -5.805110726427485, -4.473733671047122, -4.118930766886026, -15.741432649793902, -13.142547510135003, -12.898311122687318, 6.423152636985891, 8.609792765594332, 1.1283750669865713, -0.9548181832552861, 0.6037218795945899, 0.8317382304007855, 4.251423457957865, -13.234636598659113, -0.32069631948103716, -19.738983920339887, -5.319754719519874, -1.5262502303608148, 2.3794267658809005, -11.165697295802962, 2.6347376116975862, 0.08263924984441356, -1.7356919176171743, 17.242284853999813, 3.329637970275116, 11.15152280313623, 6.0284965330961855, -3.7124922862410177, -3.4108375106235096, -5.775269463412681, -1.4069216431197815, -10.81291627891081, 0.049205087938819704}, {305.55596776875456, -2.4870115791651655, 51.04142264593498, 16.036047674440326, 2.486010136103177, 0.6113018020917019, 15.35911835538921, 1.3686527234177088, 11.823489229103359, 3.0124778142228874, 1.980548279630297, -1.5860150596252687, 7.502496188219375, -4.511828194198948, 10.589709686158733, -1.4888963712396313, 6.892622908579304, 1.6606863938193033, 1.469320204332239, 0.3368416529470482, -0.2390106600211982, -0.08607639525910257, -6.3133662967352215, -3.3111285305020384, -15.14267537678513, -2.3863374689147623, 12.133250250272974, 2.6766973276493506, -25.310353683197377, -3.2262328746145887, -14.744399744269446, -2.6714616738485506, -27.15611506930515, -1.6720378092721524, 11.515703045527681, 3.8557296988932643, -12.236775378514452, 0.901451354103237, 24.856444054220223, 1.8232716689611383, 12.454128759902058, 0.49303575837378416}, {314.28235238110045, -0.630593018395492, 40.385467407747946, 18.086549883386883, 5.337963872569925, -0.3778467268536312, 15.514065502239513, 4.07395242299299, 38.62055707784832, -3.6280945630546224, -27.8094999228115, 7.770732832339179, -3.170111928686911, 13.752154852864447, -0.9582071540893381, -1.2215630894362215, 2.2261560804259637, -6.108754205620383, 26.289948388796944, 4.1304520254910395, 24.794263204500048, 2.675937670652866, -15.72583645477807, -4.792820385663725, 14.585098350271956, 0.8411601688251232, 18.89701516521722, 1.0227309951853578, -3.8858530547441865, -1.153821719296029, 46.206643680920685, -0.14539696282276982, 1.1712847739048255, 1.2535012588654326, 10.066671528966351, -4.108689794525896, -9.121315179103973, 1.9439153429941853, -10.642950460463297, -8.064440067145835, -21.052611034396094, 7.743969814782222}}
@(private = "file") _BT_SLEEP_LP := [3]f64{-1416.9476630384313, -1098.4507993457325, -1142.6337837864883}
@(private = "file") _BT_PENICILLIN_X := [1]f64{0}
@(private = "file") _BT_PENICILLIN_Y := [144]f64{27.0, 23.0, 26.0, 23.0, 23.0, 21.0, 27.0, 23.0, 26.0, 23.0, 23.0, 21.0, 25.0, 21.0, 25.0, 24.0, 24.0, 20.0, 26.0, 23.0, 25.0, 23.0, 23.0, 20.0, 25.0, 22.0, 26.0, 22.0, 23.0, 20.0, 24.0, 22.0, 25.0, 23.0, 22.0, 19.0, 24.0, 20.0, 23.0, 21.0, 22.0, 19.0, 26.0, 22.0, 26.0, 24.0, 24.0, 21.0, 24.0, 21.0, 24.0, 22.0, 22.0, 20.0, 24.0, 21.0, 24.0, 23.0, 22.0, 19.0, 26.0, 23.0, 26.0, 24.0, 24.0, 21.0, 25.0, 22.0, 26.0, 24.0, 24.0, 20.0, 26.0, 24.0, 26.0, 24.0, 25.0, 22.0, 26.0, 23.0, 26.0, 23.0, 23.0, 20.0, 26.0, 23.0, 25.0, 24.0, 24.0, 22.0, 25.0, 22.0, 25.0, 23.0, 23.0, 20.0, 25.0, 21.0, 24.0, 23.0, 23.0, 20.0, 25.0, 22.0, 24.0, 23.0, 23.0, 19.0, 24.0, 21.0, 23.0, 21.0, 21.0, 19.0, 26.0, 23.0, 26.0, 24.0, 24.0, 21.0, 25.0, 21.0, 24.0, 22.0, 22.0, 18.0, 25.0, 22.0, 25.0, 22.0, 22.0, 20.0, 24.0, 21.0, 24.0, 22.0, 24.0, 19.0, 24.0, 21.0, 24.0, 22.0, 21.0, 18.0}
@(private = "file") _BT_PENICILLIN_G0 := [144]int{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23}
@(private = "file") _BT_PENICILLIN_G1 := [144]int{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5}
@(private = "file") _BT_PENICILLIN_PX := [3][34]f64{{22.529945672297746, 0.03440408035327169, -1.146457759924178, 0.4576506990836105, 0.7949493230023083, 0.2908399276842178, 0.7800710519715635, -0.3646163580065217, 0.9855208987286866, -2.585782380118821, 2.468468036813534, -0.27159257898904987, -0.6259815670896348, 0.8240156258994744, -0.8066474298093941, 0.5221232334613612, -0.513446776002876, -0.28241104414238627, -0.032355326880640176, 0.7517695390999677, -0.26271228105381894, -0.22752634567391306, 0.9413781268617881, 0.03405335273197417, -0.1780367627790662, 0.5242384039861342, 0.35710560357606635, -1.060507537300403, 0.7128619465626855, 1.0116895965726855, -0.6921632483401939, 0.18270713265718908, 1.4775256311859752, 0.2280119581021594}, {23.219936476250314, 0.09542482478278935, -0.2730046914881811, -0.24287448558647626, 1.371116630713735, -0.010256374195169561, 0.1751548751097357, -1.0783849289001988, 1.1798657824043854, -1.4649740524590227, -0.6057673468786234, 1.9035414602671594, 0.42783159290282013, -0.922713844062905, -0.1649324972554392, -0.23558606763663262, -0.041100831044390475, 0.5726462114369893, 0.17439702141782557, 0.3338002614179404, 0.31513861730184045, 2.528661386887899, 0.23209851029821132, -0.33292093469635126, -2.4023463864215855, -0.7713184190992681, -1.7265631978072336, -1.2606420272221022, 0.7852071060832795, -2.578584430162163, 0.5632731297063304, -0.2288711841911479, 0.1474335861363426, 0.3568263373137378}, {22.860485784245018, 0.5314516762696664, -0.789405922585624, -2.1711151849769563, 0.537785298531369, 0.5635377991841994, 0.6543652421012587, 0.016277900672489052, -1.1565389443840401, -0.9601303010782252, -1.034921170757019, 0.30529193935026105, -1.0108846522914694, 0.39588122907761353, -2.0161963808061407, -1.3707529983250124, -0.012579122098143183, 1.1145330912952398, 0.6760221873763526, -0.4045420421144615, -0.9785687204380645, 0.9818727490215041, 1.3912343418971225, 1.2971541504671895, -0.7751360354272668, -1.3031498147850928, 0.5732068467011527, 0.3181075266396977, 0.36355090187885275, 0.7899970105874573, -0.18280414426873698, -0.8309731996436958, 0.9739465540135066, 1.9709880435157443}}
@(private = "file") _BT_PENICILLIN_PN := [3][34]f64{{22.529945672297746, 1.0350027465168412, 0.31776036167500366, 0.1454232516616263, 0.2526033843905128, 0.09241740061046895, 0.24787565960668456, -0.11586062579277494, 0.3131594772183021, -0.8216591443194082, 0.7843812961610548, -0.08630135612780748, -0.19891212916028791, 0.2618395033116715, -0.2563205790404452, 0.1659100675036045, -0.16315303324353847, -0.08973903552770007, -0.01028124037170519, 0.23888256064065652, -0.08347954944412671, -0.07229885389193451, 0.29913265406453926, 0.010820805680358585, -0.056573026132122894, 0.16658218485456067, 0.11347400574850132, 0.3462800156983137, 0.24684984604645718, 0.3503278893830102, -0.23968230050103814, 0.06326782876472531, 0.5116375987617403, 0.07895598443101899}, {23.219936476250314, 1.1001261167054963, 0.7610892169794923, -0.18484915205930819, 1.0435420828574762, -0.007806015805250271, 0.1333084867474095, -0.8207471411391377, 0.8979831244710497, -1.1149759544813111, -0.461042995707596, 1.4487648794827317, 0.32561801204149626, -0.7022675570739737, -0.12552834519061448, -0.1793020157488424, -0.031281399316781554, 0.43583485666885097, 0.1327316924744486, 0.2540517795901301, 0.23984860348225762, 1.924536914952788, 0.1766476734649723, -0.25338253350412665, -1.8283999301551173, -0.5870421316341218, -1.3140686322847155, 0.28347197134153596, 0.22258420627280978, -0.7309564116886595, 0.15967214448157016, -0.06487856576593648, 0.04179328930402119, 0.10115026526490513}, {22.860485784245018, 1.701400399335674, 0.45411449432798895, -0.9859348743536288, 0.24421609889959925, 0.2559106827112405, 0.2971567410226252, 0.007392030632608597, -0.5252010978995846, -0.436009086163118, -0.46997270412765396, 0.13863749466045489, -0.4590573726992656, 0.17977540415652324, -0.915583999935702, -0.6224788046829377, -0.0057123616706883235, 0.5061256311653481, 0.30699147377491337, -0.1837084048892207, -0.44438223964691886, 0.4458826469163328, 0.6317796796623443, 0.5890565011048599, -0.3520005087634554, -0.591779219174745, 0.2603015373350351, 1.3745240512341503, 0.49970945848034976, 1.0858698914555398, -0.2512686929626564, -1.142192648841257, 1.3387129631081853, 2.7091704705073325}}
@(private = "file") _BT_PENICILLIN_LP := [3]f64{-469.1992974758827, -468.2881629603153, -482.2877572681701}
@(private = "file") _BT_PASTES_X := [1]f64{0}
@(private = "file") _BT_PASTES_Y := [60]f64{62.8, 62.6, 60.1, 62.3, 62.7, 63.1, 60.0, 61.4, 57.5, 56.9, 61.1, 58.9, 58.7, 57.5, 63.9, 63.1, 65.4, 63.7, 57.1, 56.4, 56.9, 58.6, 64.7, 64.5, 55.1, 55.1, 54.7, 54.2, 58.8, 57.5, 63.4, 64.9, 59.3, 58.1, 60.5, 60.0, 62.5, 62.6, 61.0, 58.7, 56.9, 57.7, 59.2, 59.4, 65.2, 66.0, 64.8, 64.1, 54.8, 54.8, 64.0, 64.0, 57.7, 56.8, 58.3, 59.3, 59.2, 59.2, 58.9, 56.6}
@(private = "file") _BT_PASTES_G0 := [60]int{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9}
@(private = "file") _BT_PASTES_G1 := [60]int{0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29}
@(private = "file") _BT_PASTES_PX := [3][44]f64{{60.47500085254784, 0.5955710588058807, 0.49190261318647743, 1.2182042059062086, -1.451865719549207, -0.337431644459933, -0.06236706093865053, 0.11596444775437216, 0.5505772977566118, 0.47430078300703093, -0.6133313502734924, -0.8226587054936232, 1.0359325757440774, 0.17747128685221375, -1.3567702981479712, 0.35966138861747937, -1.170006984727756, 0.6569747537909071, -0.25790966223379963, 0.4998881401705211, 0.34306864199325726, -0.8763374132913003, 0.17410331924727337, -0.4830782578159971, 0.2023879310042559, 0.24588021098742432, -1.8327706732621587, -1.4233225949151036, 0.09069326617635709, -1.3830502779504337, -1.1832224831124338, 0.5051594615966291, -0.2746459754609733, 1.2610194844765223, -1.5731322786175561, -0.38368939193974066, -0.6541092883489785, 1.4433995122977228, -0.6042067409487007, -0.783345261445338, 0.4142786583294333, 1.5502289600963308, -0.26468424466819274, -1.1020497490480605}, {59.399536001092606, 1.0330817552034184, -0.17432278028445267, 2.5454451290444, -1.473715346157479, 0.5545175548024767, 1.9784333617856098, -0.20863180946511117, 0.019272863507801927, 0.6917692453662435, -1.6000124877514004, 0.48521407231889974, -1.0997232214821324, -0.021822955546001152, -0.175366126643344, -0.7377676223425034, -1.37344019248799, -0.3967505109545423, -0.48619489030298024, 0.39451439309120717, 0.9352247238719247, 1.631152587837003, 0.4134797723367274, -1.0546079855551018, 0.8123834669989447, -0.3475130493781968, 0.7369086908810093, -1.4329652602859562, -0.9650687069586721, -1.5588560427024616, 0.7440838765316067, 0.2717696467690661, 0.5489537195890635, -0.27702072567104435, 1.0272794050063232, 0.47996043721657533, 0.17379444918041065, 1.1185600495687116, 0.2794094470054833, 0.09608708702898179, -0.18603595783937346, 2.1545037587090428, 0.20228751936433856, -0.39124590642471485}, {59.82040250325272, 0.6231958209962689, -0.3869599476164078, 1.0447693994030247, -0.6141485710109086, -0.25167223802398053, 0.23937289446060403, -0.8770424913985098, 0.3109004273618635, -1.8821426093362252, 1.1207376550716521, 0.2563785650618566, -0.9442959616326189, 0.8323449109516402, 0.13495090575527327, 1.4656866816568157, -0.930290516730231, 1.8704501641300684, 0.6529597018074408, -1.3995556176488348, -1.6350066914464843, 0.12088912708503897, -0.9627172766707829, -0.6833429397341043, -0.09030074095642021, 1.2460362700679322, -1.3800374116007734, -0.7948459224467035, -0.49575186878818805, -1.5983887271673676, -1.0944439724061372, -0.819158808021196, -0.5290184798355928, -0.4662351200242229, 0.02386151632722698, 2.1734186650948124, 0.6846079568941765, -0.5672574764525975, 2.5728913332497485, -1.1812455659747063, -0.2072636428682402, -1.7693965977572368, -0.30640074374330306, 1.2654695156913756}}
@(private = "file") _BT_PASTES_PN := [3][44]f64{{60.47500085254784, 1.8140665879249833, 1.6354248426354672, 1.9922814217420253, -2.374417265921591, -0.5518440940411128, -0.10199664082122913, 0.18965113872000294, 0.9004277905422675, 0.7756832834111523, -1.0030573270044247, -1.3453964839746058, 1.6941898696672117, 1.1941937683480253, -1.6202466351279996, 0.42950538900239127, -1.3972150500855496, 0.7845551569390794, -0.3079941114363476, 0.5969633018627204, 0.40969043438396746, -1.0465166779226989, 0.20791309889380066, -0.5768890451082845, 0.2416904059941325, 0.2936286157212798, -2.1886833168206845, -1.6997229731965575, 0.10830533329893438, -1.6516300232404122, -1.4129969159021452, 0.603258281060738, -0.327980512397359, 1.5059016101273024, -1.8786247639122151, -0.45819948083568135, -0.7811332359649118, 1.7236987028225195, -0.7215399248348081, -0.9354660296829773, 0.49472899213659, 1.8512737636596779, -0.31608427556265983, -1.316060942722699}, {59.399536001092606, 2.809711348746874, 0.8400257101561246, 2.1382393521889704, -1.2379587802239154, 0.4658090027669882, 1.661934889730526, -0.1752560839070873, 0.016189700854883374, 0.5811039516029451, -1.3440516262820377, 0.407592295677429, -0.9237957801007094, 0.9784134423917514, -0.17158057564802204, -0.7218417590613064, -1.3437923466513642, -0.38818603319372, -0.4756996162946189, 0.3859981854174606, 0.915036441493405, 1.5959416185318158, 0.40455416741133515, -1.0318426295207976, 0.7948469044885833, -0.34001143891817626, 0.7210013689732874, -1.4020324731441745, -0.9442361957199908, -1.5252057069336986, 0.7280216670654883, 0.2659030756329123, 0.5371036984968919, -0.27104080181766754, 1.0051039789503868, 0.4695997435889196, 0.1700428252911839, 1.0944141886204113, 0.2733779588814106, 0.09401289758942188, -0.18202008191826813, 2.107995439204482, 0.19792082817415058, -0.38280025412668633}, {59.82040250325272, 1.8648783461023266, 0.6791182946883689, 0.7095220128651735, -0.41707953023022687, -0.17091522110725094, 0.1625625118807043, -0.5956156011277943, 0.21113816804787386, -1.2781974792127342, 0.7611134451053018, 0.17411137389945908, -0.6412886631450575, 2.29870267845463, 0.31021200851952496, 3.3691779008998, -2.1384613025487234, 4.29960880220169, 1.5009602154677004, -3.2171622469356, -3.7583942609192755, 0.2778881602264212, -2.213000782477675, -1.570802245869846, -0.20757455510296083, 2.864266911456772, -3.172295694414292, -1.827114450886978, -1.139586148632296, -3.6742204483513143, -2.5158012907885126, -1.883002546078025, -1.2160561965500736, -1.071735919189297, 0.05485053149338554, 4.996043306856731, 1.5737101442039951, -1.3039562804949998, 5.9143121991139, -2.7153323464187125, -0.47643749100748756, -4.0673166985130695, -0.7043242103232213, 2.908938165222448}}
@(private = "file") _BT_PASTES_LP := [3]f64{-252.87681849076426, -223.54349379165282, -319.45815775824434}
@(private = "file") _BT_EPIL_D3_X := [1180]f64{0.0, -0.7563537887175562, 0.1142036952992651, 0.0, 1.0, 0.0, -0.7563537887175562, 0.1142036952992651, 0.0, 2.0, 0.0, -0.7563537887175562, 0.1142036952992651, 0.0, 3.0, 0.0, -0.7563537887175562, 0.1142036952992651, 1.0, 4.0, 0.0, -0.7563537887175562, 0.0814138724762743, 0.0, 1.0, 0.0, -0.7563537887175562, 0.0814138724762743, 0.0, 2.0, 0.0, -0.7563537887175562, 0.0814138724762743, 0.0, 3.0, 0.0, -0.7563537887175562, 0.0814138724762743, 1.0, 4.0, 0.0, -1.3624895922878717, -0.1009076843176801, 0.0, 1.0, 0.0, -1.3624895922878717, -0.1009076843176801, 0.0, 2.0, 0.0, -1.3624895922878717, -0.1009076843176801, 0.0, 3.0, 0.0, -1.3624895922878717, -0.1009076843176801, 1.0, 4.0, 0.0, -1.074807519836091, 0.2637354292702287, 0.0, 1.0, 0.0, -1.074807519836091, 0.2637354292702287, 0.0, 2.0, 0.0, -1.074807519836091, 0.2637354292702287, 0.0, 3.0, 0.0, -1.074807519836091, 0.2637354292702287, 1.0, 4.0, 0.0, 1.0354056805104987, -0.2287410558275651, 0.0, 1.0, 0.0, 1.0354056805104987, -0.2287410558275651, 0.0, 2.0, 0.0, 1.0354056805104987, -0.2287410558275651, 0.0, 3.0, 0.0, 1.0354056805104987, -0.2287410558275651, 1.0, 4.0, 0.0, 0.1415878044884024, 0.0475123208005929, 0.0, 1.0, 0.0, 0.1415878044884024, 0.0475123208005929, 0.0, 2.0, 0.0, 0.1415878044884024, 0.0475123208005929, 0.0, 3.0, 0.0, 0.1415878044884024, 0.0475123208005929, 1.0, 4.0, 0.0, -0.6693424117279263, 0.1142036952992651, 0.0, 1.0, 0.0, -0.6693424117279263, 0.1142036952992651, 0.0, 2.0, 0.0, -0.6693424117279263, 0.1142036952992651, 0.0, 3.0, 0.0, -0.6693424117279263, 0.1142036952992651, 1.0, 4.0, 0.0, 0.7969946570655007, 0.4178861090974872, 0.0, 1.0, 0.0, 0.7969946570655007, 0.4178861090974872, 0.0, 2.0, 0.0, 0.7969946570655007, 0.4178861090974872, 0.0, 3.0, 0.0, 0.7969946570655007, 0.4178861090974872, 1.0, 4.0, 0.0, -0.0187548455867769, 0.2911344034583432, 0.0, 1.0, 0.0, -0.0187548455867769, 0.2911344034583432, 0.0, 2.0, 0.0, -0.0187548455867769, 0.2911344034583432, 0.0, 3.0, 0.0, -0.0187548455867769, 0.2911344034583432, 1.0, 4.0, 0.0, -0.851663968521881, 0.0124210009893226, 0.0, 1.0, 0.0, -0.851663968521881, 0.0124210009893226, 0.0, 2.0, 0.0, -0.851663968521881, 0.0124210009893226, 0.0, 3.0, 0.0, -0.851663968521881, 0.0124210009893226, 1.0, 4.0, 0.0, 0.7969946570655007, 0.2637354292702287, 0.0, 1.0, 0.0, 0.7969946570655007, 0.2637354292702287, 0.0, 2.0, 0.0, 0.7969946570655007, 0.2637354292702287, 0.0, 3.0, 0.0, 0.7969946570655007, 0.2637354292702287, 1.0, 4.0, 0.0, 0.3422584999505533, -0.1417296788379354, 0.0, 1.0, 0.0, 0.3422584999505533, -0.1417296788379354, 0.0, 2.0, 0.0, 0.3422584999505533, -0.1417296788379354, 0.0, 3.0, 0.0, 0.3422584999505533, -0.1417296788379354, 1.0, 4.0, 0.0, -0.2638773036197619, -0.1842892932567315, 0.0, 1.0, 0.0, -0.2638773036197619, -0.1842892932567315, 0.0, 2.0, 0.0, -0.2638773036197619, -0.1842892932567315, 0.0, 3.0, 0.0, -0.2638773036197619, -0.1842892932567315, 1.0, 4.0, 0.0, 0.5834205567674415, 0.2637354292702287, 0.0, 1.0, 0.0, 0.5834205567674415, 0.2637354292702287, 0.0, 2.0, 0.0, 0.5834205567674415, 0.2637354292702287, 0.0, 3.0, 0.0, 0.5834205567674415, 0.2637354292702287, 1.0, 4.0, 0.0, 1.3116590571386568, -0.061686971164399, 0.0, 1.0, 0.0, 1.3116590571386568, -0.061686971164399, 0.0, 2.0, 0.0, 1.3116590571386568, -0.061686971164399, 0.0, 3.0, 0.0, 1.3116590571386568, -0.061686971164399, 1.0, 4.0, 0.0, 0.7577739439122195, -0.061686971164399, 0.0, 1.0, 0.0, 0.7577739439122195, -0.061686971164399, 0.0, 2.0, 0.0, 0.7577739439122195, -0.061686971164399, 0.0, 3.0, 0.0, 0.7577739439122195, -0.061686971164399, 1.0, 4.0, 0.0, -0.2638773036197619, 0.0124210009893226, 0.0, 1.0, 0.0, -0.2638773036197619, 0.0124210009893226, 0.0, 2.0, 0.0, -0.2638773036197619, 0.0124210009893226, 0.0, 3.0, 0.0, -0.2638773036197619, 0.0124210009893226, 1.0, 4.0, 0.0, 1.5552811397964077, 0.1142036952992651, 0.0, 1.0, 0.0, 1.5552811397964077, 0.1142036952992651, 0.0, 2.0, 0.0, 1.5552811397964077, 0.1142036952992651, 0.0, 3.0, 0.0, 1.5552811397964077, 0.1142036952992651, 1.0, 4.0, 0.0, -0.2638773036197619, 0.1459523936138453, 0.0, 1.0, 0.0, -0.2638773036197619, 0.1459523936138453, 0.0, 2.0, 0.0, -0.2638773036197619, 0.1459523936138453, 0.0, 3.0, 0.0, -0.2638773036197619, 0.1459523936138453, 1.0, 4.0, 0.0, -0.1585167879619358, -0.2752610714624581, 0.0, 1.0, 0.0, -0.1585167879619358, -0.2752610714624581, 0.0, 2.0, 0.0, -0.1585167879619358, -0.2752610714624581, 0.0, 3.0, 0.0, -0.1585167879619358, -0.2752610714624581, 1.0, 4.0, 0.0, -0.6693424117279263, 0.0475123208005929, 0.0, 1.0, 0.0, -0.6693424117279263, 0.0475123208005929, 0.0, 2.0, 0.0, -0.6693424117279263, 0.0475123208005929, 0.0, 3.0, 0.0, -0.6693424117279263, 0.0475123208005929, 1.0, 4.0, 0.0, -0.9570244841797072, -0.2752610714624581, 0.0, 1.0, 0.0, -0.9570244841797072, -0.2752610714624581, 0.0, 2.0, 0.0, -0.9570244841797072, -0.2752610714624581, 0.0, 3.0, 0.0, -0.9570244841797072, -0.2752610714624581, 1.0, 4.0, 0.0, -0.3210357174597107, 0.1459523936138453, 0.0, 1.0, 0.0, -0.3210357174597107, 0.1459523936138453, 0.0, 2.0, 0.0, -0.3210357174597107, 0.1459523936138453, 0.0, 3.0, 0.0, -0.3210357174597107, 0.1459523936138453, 1.0, 4.0, 0.0, 0.1779554486592771, -0.1009076843176801, 0.0, 1.0, 0.0, 0.1779554486592771, -0.1009076843176801, 0.0, 2.0, 0.0, 0.1779554486592771, -0.1009076843176801, 0.0, 3.0, 0.0, 0.1779554486592771, -0.1009076843176801, 1.0, 4.0, 0.0, 0.8530841237165443, 0.0814138724762743, 0.0, 1.0, 0.0, 0.8530841237165443, 0.0814138724762743, 0.0, 2.0, 0.0, 0.8530841237165443, 0.0814138724762743, 0.0, 3.0, 0.0, 0.8530841237165443, 0.0814138724762743, 1.0, 4.0, 0.0, -0.9570244841797072, 0.3690959449280551, 0.0, 1.0, 0.0, -0.9570244841797072, 0.3690959449280551, 0.0, 2.0, 0.0, -0.9570244841797072, 0.3690959449280551, 0.0, 3.0, 0.0, -0.9570244841797072, 0.3690959449280551, 1.0, 4.0, 0.0, -0.851663968521881, -0.3753445300194409, 0.0, 1.0, 0.0, -0.851663968521881, -0.3753445300194409, 0.0, 2.0, 0.0, -0.851663968521881, -0.3753445300194409, 0.0, 3.0, 0.0, -0.851663968521881, -0.3753445300194409, 1.0, 4.0, 0.0, 0.695898540194132, -0.2287410558275651, 0.0, 1.0, 0.0, 0.695898540194132, -0.2287410558275651, 0.0, 2.0, 0.0, 0.695898540194132, -0.2287410558275651, 0.0, 3.0, 0.0, 0.695898540194132, -0.2287410558275651, 1.0, 4.0, 1.0, 1.1764842787704042, -0.4294117512897166, 0.0, 1.0, 1.0, 1.1764842787704042, -0.4294117512897166, 0.0, 2.0, 1.0, 1.1764842787704042, -0.4294117512897166, 0.0, 3.0, 1.0, 1.1764842787704042, -0.4294117512897166, 1.0, 4.0, 1.0, 0.4833370982104592, 0.1459523936138453, 0.0, 1.0, 1.0, 0.4833370982104592, 0.1459523936138453, 0.0, 2.0, 1.0, 0.4833370982104592, 0.1459523936138453, 0.0, 3.0, 1.0, 0.4833370982104592, 0.1459523936138453, 1.0, 4.0, 1.0, -0.2098100823494861, -0.3240512356318903, 0.0, 1.0, 1.0, -0.2098100823494861, -0.3240512356318903, 0.0, 2.0, 1.0, -0.2098100823494861, -0.3240512356318903, 0.0, 3.0, 1.0, -0.2098100823494861, -0.3240512356318903, 1.0, 4.0, 1.0, -0.851663968521881, 0.0814138724762743, 0.0, 1.0, 1.0, -0.851663968521881, 0.0814138724762743, 0.0, 2.0, 1.0, -0.851663968521881, 0.0814138724762743, 0.0, 3.0, 1.0, -0.851663968521881, 0.0814138724762743, 1.0, 4.0, 1.0, -0.2098100823494861, -0.4294117512897166, 0.0, 1.0, 1.0, -0.2098100823494861, -0.4294117512897166, 0.0, 2.0, 1.0, -0.2098100823494861, -0.4294117512897166, 0.0, 3.0, 1.0, -0.2098100823494861, -0.4294117512897166, 1.0, 4.0, 1.0, 0.0238047688320188, -0.1417296788379354, 0.0, 1.0, 1.0, 0.0238047688320188, -0.1417296788379354, 0.0, 2.0, 1.0, 0.0238047688320188, -0.1417296788379354, 0.0, 3.0, 1.0, 0.0238047688320188, -0.1417296788379354, 1.0, 4.0, 1.0, 0.2797381429692194, 0.0814138724762743, 0.0, 1.0, 1.0, 0.2797381429692194, 0.0814138724762743, 0.0, 2.0, 1.0, 0.2797381429692194, 0.0814138724762743, 0.0, 3.0, 1.0, 0.2797381429692194, 0.0814138724762743, 1.0, 4.0, 1.0, -0.515191731900668, 0.2355645523035323, 0.0, 1.0, 1.0, -0.515191731900668, 0.2355645523035323, 0.0, 2.0, 1.0, -0.515191731900668, 0.2355645523035323, 0.0, 3.0, 1.0, -0.515191731900668, 0.2355645523035323, 1.0, 4.0, 1.0, -0.7563537887175562, -0.023946643181552, 0.0, 1.0, 1.0, -0.7563537887175562, -0.023946643181552, 0.0, 2.0, 1.0, -0.7563537887175562, -0.023946643181552, 0.0, 3.0, 1.0, -0.7563537887175562, -0.023946643181552, 1.0, 4.0, 1.0, 1.0504435578750393, -0.3240512356318903, 0.0, 1.0, 1.0, 1.0504435578750393, -0.3240512356318903, 0.0, 2.0, 1.0, 1.0504435578750393, -0.3240512356318903, 0.0, 3.0, 1.0, 1.0504435578750393, -0.3240512356318903, 1.0, 4.0, 1.0, 0.5593230051883811, -0.2287410558275651, 0.0, 1.0, 1.0, 0.5593230051883811, -0.2287410558275651, 0.0, 2.0, 1.0, 0.5593230051883811, -0.2287410558275651, 0.0, 3.0, 1.0, 0.5593230051883811, -0.2287410558275651, 1.0, 4.0, 1.0, -1.2083389124606134, 0.0124210009893226, 0.0, 1.0, 1.0, -1.2083389124606134, 0.0124210009893226, 0.0, 2.0, 1.0, -1.2083389124606134, 0.0124210009893226, 0.0, 3.0, 1.0, -1.2083389124606134, 0.0124210009893226, 1.0, 4.0, 1.0, -0.0632066081576108, -0.1842892932567315, 0.0, 1.0, 1.0, -0.0632066081576108, -0.1842892932567315, 0.0, 2.0, 1.0, -0.0632066081576108, -0.1842892932567315, 0.0, 3.0, 1.0, -0.0632066081576108, -0.1842892932567315, 1.0, 4.0, 1.0, -0.5892997040543899, 0.3690959449280551, 0.0, 1.0, 1.0, -0.5892997040543899, 0.3690959449280551, 0.0, 2.0, 1.0, -0.5892997040543899, 0.3690959449280551, 0.0, 3.0, 1.0, -0.5892997040543899, 0.3690959449280551, 1.0, 4.0, 1.0, 0.6743923349731682, 0.176724052280599, 0.0, 1.0, 1.0, 0.6743923349731682, 0.176724052280599, 0.0, 2.0, 1.0, 0.6743923349731682, 0.176724052280599, 0.0, 3.0, 1.0, 0.6743923349731682, 0.176724052280599, 1.0, 4.0, 1.0, 0.4292698769401835, -0.2752610714624581, 0.0, 1.0, 1.0, 0.4292698769401835, -0.2752610714624581, 0.0, 2.0, 1.0, 0.4292698769401835, -0.2752610714624581, 0.0, 3.0, 1.0, 0.4292698769401835, -0.2752610714624581, 1.0, 4.0, 1.0, 0.4833370982104592, 0.2355645523035323, 0.0, 1.0, 1.0, 0.4833370982104592, 0.2355645523035323, 0.0, 2.0, 1.0, 0.4833370982104592, 0.2355645523035323, 0.0, 3.0, 1.0, 0.4833370982104592, 0.2355645523035323, 1.0, 4.0, 1.0, -1.2083389124606134, -0.1009076843176801, 0.0, 1.0, 1.0, -1.2083389124606134, -0.1009076843176801, 0.0, 2.0, 1.0, -1.2083389124606134, -0.1009076843176801, 0.0, 3.0, 1.0, -1.2083389124606134, -0.1009076843176801, 1.0, 4.0, 1.0, 0.4292698769401835, -0.061686971164399, 0.0, 1.0, 1.0, 0.4292698769401835, -0.061686971164399, 0.0, 2.0, 1.0, 0.4292698769401835, -0.061686971164399, 0.0, 3.0, 1.0, 0.4292698769401835, -0.061686971164399, 1.0, 4.0, 1.0, -0.7563537887175562, -0.1009076843176801, 0.0, 1.0, 1.0, -0.7563537887175562, -0.1009076843176801, 0.0, 2.0, 1.0, -0.7563537887175562, -0.1009076843176801, 0.0, 3.0, 1.0, -0.7563537887175562, -0.1009076843176801, 1.0, 4.0, 1.0, 1.8630307752989972, -0.2287410558275651, 0.0, 1.0, 1.0, 1.8630307752989972, -0.2287410558275651, 0.0, 2.0, 1.0, 1.8630307752989972, -0.2287410558275651, 0.0, 3.0, 1.0, 1.8630307752989972, -0.2287410558275651, 1.0, 4.0, 1.0, -0.0632066081576108, 0.1459523936138453, 0.0, 1.0, 1.0, -0.0632066081576108, 0.1459523936138453, 0.0, 2.0, 1.0, -0.0632066081576108, 0.1459523936138453, 0.0, 3.0, 1.0, -0.0632066081576108, 0.1459523936138453, 1.0, 4.0, 1.0, 0.5593230051883811, -0.1009076843176801, 0.0, 1.0, 1.0, 0.5593230051883811, -0.1009076843176801, 0.0, 2.0, 1.0, 0.5593230051883811, -0.1009076843176801, 0.0, 3.0, 1.0, 0.5593230051883811, -0.1009076843176801, 1.0, 4.0, 1.0, 0.3114868412837996, 0.2355645523035323, 0.0, 1.0, 1.0, 0.3114868412837996, 0.2355645523035323, 0.0, 2.0, 1.0, 0.3114868412837996, 0.2355645523035323, 0.0, 3.0, 1.0, 0.3114868412837996, 0.2355645523035323, 1.0, 4.0, 1.0, 0.8711026292192223, -0.2752610714624581, 0.0, 1.0, 1.0, 0.8711026292192223, -0.2752610714624581, 0.0, 2.0, 1.0, 0.8711026292192223, -0.2752610714624581, 0.0, 3.0, 1.0, 0.8711026292192223, -0.2752610714624581, 1.0, 4.0, 1.0, 0.0238047688320188, 0.3937885575184268, 0.0, 1.0, 1.0, 0.0238047688320188, 0.3937885575184268, 0.0, 2.0, 1.0, 0.0238047688320188, 0.3937885575184268, 0.0, 3.0, 1.0, 0.0238047688320188, 0.3937885575184268, 1.0, 4.0, 1.0, -0.3816603392761455, 0.1459523936138453, 0.0, 1.0, 1.0, -0.3816603392761455, 0.1459523936138453, 0.0, 2.0, 1.0, -0.3816603392761455, 0.1459523936138453, 0.0, 3.0, 1.0, -0.3816603392761455, 0.1459523936138453, 1.0, 4.0, 1.0, -0.0632066081576108, -0.061686971164399, 0.0, 1.0, 1.0, -0.0632066081576108, -0.061686971164399, 0.0, 2.0, 1.0, -0.0632066081576108, -0.061686971164399, 0.0, 3.0, 1.0, -0.0632066081576108, -0.061686971164399, 1.0, 4.0, 1.0, 0.0646267633522741, -0.2752610714624581, 0.0, 1.0, 1.0, 0.0646267633522741, -0.2752610714624581, 0.0, 2.0, 1.0, 0.0646267633522741, -0.2752610714624581, 0.0, 3.0, 1.0, 0.0646267633522741, -0.2752610714624581, 1.0, 4.0, 1.0, -0.5892997040543899, 0.2637354292702287, 0.0, 1.0, 1.0, -0.5892997040543899, 0.2637354292702287, 0.0, 2.0, 1.0, -0.5892997040543899, 0.2637354292702287, 0.0, 3.0, 1.0, -0.5892997040543899, 0.2637354292702287, 1.0, 4.0, 1.0, -0.6693424117279263, 0.2911344034583432, 0.0, 1.0, 1.0, -0.6693424117279263, 0.2911344034583432, 0.0, 2.0, 1.0, -0.6693424117279263, 0.2911344034583432, 0.0, 3.0, 1.0, -0.6693424117279263, 0.2911344034583432, 1.0, 4.0}
@(private = "file") _BT_EPIL_D3_Y := [236]f64{5.0, 3.0, 3.0, 3.0, 3.0, 5.0, 3.0, 3.0, 2.0, 4.0, 0.0, 5.0, 4.0, 4.0, 1.0, 4.0, 7.0, 18.0, 9.0, 21.0, 5.0, 2.0, 8.0, 7.0, 6.0, 4.0, 0.0, 2.0, 40.0, 20.0, 23.0, 12.0, 5.0, 6.0, 6.0, 5.0, 14.0, 13.0, 6.0, 0.0, 26.0, 12.0, 6.0, 22.0, 12.0, 6.0, 8.0, 4.0, 4.0, 4.0, 6.0, 2.0, 7.0, 9.0, 12.0, 14.0, 16.0, 24.0, 10.0, 9.0, 11.0, 0.0, 0.0, 5.0, 0.0, 0.0, 3.0, 3.0, 37.0, 29.0, 28.0, 29.0, 3.0, 5.0, 2.0, 5.0, 3.0, 0.0, 6.0, 7.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 2.0, 3.0, 3.0, 5.0, 8.0, 12.0, 2.0, 8.0, 18.0, 24.0, 76.0, 25.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 13.0, 15.0, 13.0, 12.0, 11.0, 14.0, 9.0, 8.0, 8.0, 7.0, 9.0, 4.0, 0.0, 4.0, 3.0, 0.0, 3.0, 6.0, 1.0, 3.0, 2.0, 6.0, 7.0, 4.0, 4.0, 3.0, 1.0, 3.0, 22.0, 17.0, 19.0, 16.0, 5.0, 4.0, 7.0, 4.0, 2.0, 4.0, 0.0, 4.0, 3.0, 7.0, 7.0, 7.0, 4.0, 18.0, 2.0, 5.0, 2.0, 1.0, 1.0, 0.0, 0.0, 2.0, 4.0, 0.0, 5.0, 4.0, 0.0, 3.0, 11.0, 14.0, 25.0, 15.0, 10.0, 5.0, 3.0, 8.0, 19.0, 7.0, 6.0, 7.0, 1.0, 1.0, 2.0, 3.0, 6.0, 10.0, 8.0, 8.0, 2.0, 1.0, 0.0, 0.0, 102.0, 65.0, 72.0, 63.0, 4.0, 3.0, 2.0, 4.0, 8.0, 6.0, 5.0, 7.0, 1.0, 3.0, 1.0, 5.0, 18.0, 11.0, 28.0, 13.0, 6.0, 3.0, 4.0, 0.0, 3.0, 5.0, 4.0, 3.0, 1.0, 23.0, 19.0, 8.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 4.0, 3.0, 2.0}
@(private = "file") _BT_EPIL_D3_G0 := [236]int{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32, 33, 33, 33, 33, 34, 34, 34, 34, 35, 35, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37, 38, 38, 38, 38, 39, 39, 39, 39, 40, 40, 40, 40, 41, 41, 41, 41, 42, 42, 42, 42, 43, 43, 43, 43, 44, 44, 44, 44, 45, 45, 45, 45, 46, 46, 46, 46, 47, 47, 47, 47, 48, 48, 48, 48, 49, 49, 49, 49, 50, 50, 50, 50, 51, 51, 51, 51, 52, 52, 52, 52, 53, 53, 53, 53, 54, 54, 54, 54, 55, 55, 55, 55, 56, 56, 56, 56, 57, 57, 57, 57, 58, 58, 58, 58}
@(private = "file") _BT_EPIL_D3_S0 := [2]int{4, 3}
@(private = "file") _BT_EPIL_D3_PX := [3][189]f64{{2.243900918436096, -0.6914552397102625, 0.2961776480628867, -0.1241981703656408, 1.2028075529508557, 0.13858826847199673, -1.5058958448280113, -1.587801710363046, -0.345060256445629, -0.3108111618299806, -0.15425532382373944, 0.08843962857748651, -0.5023710159694856, -0.17049166086501719, -0.01899996318540649, -0.045657316675425524, -1.0340110941513383, -0.06340080401695238, -0.42372714195978944, 0.12440590634896256, -1.1143325048465988, 1.0243620104545836, -0.3012997718288781, -0.38575220440062385, -1.458898621841739, -0.372323085413309, 0.034128933090996454, 0.5632933208557497, 0.647026881430668, 1.3211263173533634, -0.08103674175939085, -0.4957765171585747, 0.7869173348896304, -0.7097608392203675, 1.0944910801262848, 1.2677990922365603, -0.08537827330739925, -1.121395638695871, 0.8567641748977994, 0.10407850453455039, -0.8260360423479706, -1.3880093773693412, 0.25558365095764557, -0.2290692399437116, -0.2915374097427107, -1.0724816973709372, 1.337435115317146, 1.4410746708677378, 0.44928921417656975, 0.47522783226818865, 1.2710136892838972, -1.1324983970661984, -0.24758061851364785, -0.9865673801419046, -0.08202013540256671, -0.7189982100209044, 0.8062326233971557, -1.5094291111430844, 0.43583178555627533, 0.11001090686300398, -0.6361662033504412, 1.45893157028311, -0.4788935764172915, 0.690312222195312, 1.6707566907371079, -1.448269353498122, 0.9726813602881113, 1.1558794435160877, 0.4871175429649657, -0.5134572276457955, 0.5809511362369633, 0.09020044778128872, -0.04241889966680908, 0.807778424423331, 0.267293284961529, 0.9423003638996369, -0.3655773435795692, -0.24798978613546804, 0.6818736562909588, 0.7804388352553044, 1.08615860004643, -2.1704085525763963, 0.4691754636128228, 1.0007744663761575, -1.0070586182740875, -0.6966827918808932, -1.7803767127377215, 0.1630625655064652, 1.0484901656160779, 0.4095882401389093, -0.4530266938661002, -1.2789443612823168, 1.2067283825632553, 1.1102124618651548, -2.021996741932604, 0.16819997095497188, 0.20854079779929807, 1.96842280770687, -0.5766420483571962, -0.7550611437944171, 0.9774384233987055, 0.7256422882382514, -0.3939622831914974, -0.3625409788549087, -0.5597120250176509, 0.5383098662886916, -0.7051640189807278, -1.6096431820415356, 0.1303151789693598, -0.07342599506183996, 0.26725319731938585, 0.08588898409445948, -0.12527552671219624, 0.2265988652381968, -0.8466686253013014, -0.8161331906855778, 2.077748768193991, -0.06794155259210366, 0.3177128502904493, 1.0375087648649925, -0.254254666425792, 0.389694651965319, -0.38334339493814296, -0.8810180974715154, -0.8301687563751268, -0.10160259362878593, 0.9087403846930928, -0.1455320548254805, -0.5046903306434231, -0.27603903763208293, -0.07415593106752508, 0.7165237200191563, 1.1260660094851844, 0.19412735242472184, 0.9414716555749215, 0.35536446626969775, 0.1097038415328869, 0.6225729417708489, 0.5786384417667334, 1.6861983132236515, -1.9201681523901615, 0.9884098812438622, -1.4349842597499183, 0.8557058462605247, -0.1644333798453792, 0.42552437188699027, -2.719246300838486, -2.0285047966830234, -0.5524432834034061, 0.6330244058694536, -0.01746791811610435, -1.7527704152254249, -1.5781127758982723, -1.1159972878163462, -0.842006075419383, -0.6293960675963093, 0.804263571277876, -0.48053386481263777, 0.2983335023580631, 0.44250873107381744, 0.28115866084545765, -0.554118320036305, 1.6561768113186146, 0.23018538613910183, 0.07296860507148277, -0.05411732486514322, -0.5933924528720999, 0.26290484013068716, -0.6554424023351368, -0.5030309957138731, -0.08250713577243386, 1.4464780061117941, -0.02745672590373013, 1.0697100206271268, 0.6509104451574139, 0.48911515121028926, 0.25048609896525853, -0.9218998837774789, 0.04324995686145468, 1.1378096023452864, -0.29550142505139926, 0.37477099012053217, -0.46031658814426585, 1.202949215398406, 0.012453509623240148, 0.6157138212441583, 0.45081673494291047, -1.089263199547954, 0.5255456025211812}, {1.9482158192965555, -1.05133415174797, 0.4236711106402457, 0.19504350703033613, 1.1573818055483014, 0.10525933436502058, -1.43046313799123, -0.753565901371448, 0.1813012430156145, -0.7711182809454499, -0.47190836316207113, 0.6029217103332676, -0.978283651675759, -0.748164798594537, -0.5686958491936209, -0.4688518442397129, 0.23341905351870249, 0.27211444127190415, 0.5837636006816898, 1.138392220297297, 0.4502303401913049, -0.1162165004929982, 0.6663722651382182, -0.5615368762583696, -0.32659379514964787, -0.9225229729402459, 0.24323765565587935, 0.7621029874344114, 0.9991996977231293, 0.779305801361485, 1.3742559670430832, -2.172749625310743, 1.8588400700160121, 0.7126431411633447, -0.09063117065166085, -0.5333029449134806, -0.8228091339845769, 0.04594201324204638, 0.6374707391070374, -0.9240657129234034, 1.3426294888654393, -0.10468474094110672, -0.6886867267250987, -0.5504017230426937, -0.7645990301455377, 1.0010011042797784, -0.4660211503812952, 0.6494919075321834, -0.012524893106778777, -0.4425120164856087, -1.0991958147127772, -1.2911416409510184, -1.4919658475503677, 0.743869621323442, 0.32085503118843367, 1.311870016451411, 0.3936210767896085, -0.3517603092272063, -0.3637613287608277, -0.8191179152475863, -1.1801027532825101, 0.1703569561589112, 1.8925287750775759, 0.4222803380641848, 1.3447935278913792, 0.6491778132156657, -0.7016897260501636, -0.36519016078902816, -0.8804839308054432, -0.13446439548716502, 0.21186532344329295, 0.3368526345114782, -0.11391409451596453, -0.6314534867842895, -2.438609825657945, -0.01621159302665834, -1.1080505940533971, 1.3004561023652463, -1.625193686453139, 1.0561465525352618, 0.33734206337467026, 1.6398976128749947, 0.6720653504812154, 1.5075383272318508, -0.8665241850410149, -1.7258833269593323, 0.7359021303467319, -0.7276476263861064, 0.1210469288412766, -0.04136741320663775, -0.13042026063049716, 1.9573086327277145, -0.962327482648732, -0.46343961294520564, 0.4317658533178993, -0.7091468843373387, -0.2833007062153928, 0.0946993036608848, 1.6340674186996766, 0.39090776704063407, 2.4481971588076767, -1.4162577476998455, 1.1155358539038955, 0.8630041837564032, 1.1805212780439143, -1.0032808256442456, -2.1979758696301834, 0.9153373288276798, 0.49764045331768036, 1.635142514445742, -0.1814565777765687, 0.29370519592842803, 0.1282395971577646, 0.693928615358297, -0.32961323022059463, 0.5501904366266489, 0.5504070087026117, -0.6384369194407402, 1.8362334108387268, -0.3143347510862449, -2.207998326438206, -0.19918912949108203, -0.37965821818235707, 0.010452616819571017, -0.8242175509606439, -0.1662678729113747, -0.5537369862169725, -1.3815059447698144, 1.6835724622115447, 2.206149495875706, -1.0091394920889416, -1.033146339360563, -0.030109296796228154, -0.869579937472184, -0.3079269828187672, -0.07632940359577065, -0.8406448398086848, 0.8575398874799164, -0.5718195112644799, 0.8139617514429155, -0.09642999125657693, -0.2820770205734427, -0.17196500574571894, 0.4611340123444125, -1.2858116392475165, -0.15775047164093903, 1.6694934833507147, 0.45679838198145456, 1.488394226743826, 0.7708114030330975, -1.1177032849981612, -0.12208979704988021, 0.3376246689759787, 1.0662101504211787, -1.603245431848096, 0.6836352329094182, 0.67990170850254, 1.2133451108697069, -1.0477323607962687, -0.8007440260429285, -0.6256706352736583, -0.9778618693312219, 1.7072738340490115, 1.6240968145985208, 0.2259481685655036, 0.1381594971279372, 0.5698562718189937, -1.1170464662526793, -0.6604981354943856, 1.2781805531199344, 0.21056834890748005, -0.2416996632152183, -1.1952381663247005, 0.5780114338125537, 0.5560006900255584, -0.24675369058310617, -0.012869202738104824, 1.046916950869076, 1.7584027967534095, -0.3297817588094836, -0.4428178283988088, -0.16449722908346917, -0.12802395496872626, 0.42028478395138635, -1.2114136297852272, -0.4505847935839741, -0.5490113866792059, -1.136857111223241, 0.015672126975152294}, {2.124114679796831, 0.5347875445152969, -0.16908255342908518, -1.5736793120025194, -0.09743047467817491, -0.039343200504065194, -0.9259663090514703, -1.0835062404423776, -0.05049899345405939, -0.5702373156145262, -0.8690645047598473, 1.4063068785630821, -0.1070077214691425, 1.2650375883756955, 0.3500887664661856, -0.14174816685322783, -0.5194396905942572, 0.8747459885664055, 1.35069616538785, 0.3283697902634874, -1.3063658601686876, 0.14935406844666776, 0.4151995356301239, 1.1396858225812094, -1.6000083847819164, -0.7790082883838604, 0.8196640103786932, 0.04334046570514128, -2.3459113056595395, -0.5115563919142029, -1.1939019365616348, 0.4011185682083196, -2.192167911278325, -1.6009998140539305, 0.5321199091087048, -0.6590185417117466, -1.3120117261344588, -0.4772647366944508, 1.2436128469165226, -1.8875859286149048, -0.28923241485281537, 1.101202307402185, -0.22126857885046045, 0.652565955102839, -0.940203827406486, -0.33471585459400327, 0.4508602259776254, -1.2483315761854339, -0.7341639927748533, -1.3935249935416518, -1.775566592045992, 0.8367291755844829, 0.8114258889312241, -0.4554538969274642, 0.746642672031292, 0.5156280588687522, 1.0301763787600366, -0.5515008228476096, -0.09651431421415642, -0.34512632495301604, -0.1416356700414463, 1.5226783365817493, -1.1368057707035268, 0.5555142674589929, -2.19176698478696, -0.13678927608816016, 0.2808838078426817, -1.0908460101081041, 0.25990184073466593, 1.6824222334955132, -0.7243058137050781, 0.01720897683460053, 0.8963096884123327, -2.2582187298252374, 1.1023375787977898, 1.1931349917861822, -1.5256227610654982, 0.5393931165419883, 1.4568104431312288, -0.34124317976997526, 0.8826409451173818, 0.42008864633677195, 0.26249940280302814, 1.1180452075472906, 0.09799029734848952, -0.6635694549449919, 0.5539006497742789, -1.6247794227091046, 0.9115034351221808, 0.9738444464268365, 1.3429447772082415, 0.6102925727702398, -0.7257300388230555, -0.40479521928954076, 1.2243974931872703, -0.20109511321620832, 0.5534104061255884, -1.209459392851052, 1.1017640913359437, -0.08362929121950854, 0.051212385883806284, -0.37786664388409513, 0.2931788489117412, -0.8971530966906381, -1.2334544958031404, -1.4554925438597452, 0.40092139398192445, -0.7643286618966236, -0.7410482584898681, 1.6367264021936707, -0.28270870604353443, 1.73661078750004, -0.21548840818835754, 0.6934218927692563, 0.6591945315886356, 0.21264201776149505, -0.3622163270325747, -0.15362220210393057, 0.1914163895139908, -0.43348958449516023, 0.23479968941339657, 0.5736435854692564, 0.4411939759700415, -0.24064996560930618, 1.0512920206628407, 0.9528592493582663, -1.0014708471060474, 0.09624155469207822, -0.42029382177593516, 0.1432019112358111, 0.6549765461846999, 1.3989139360320717, 0.7109547449920458, 1.1338137684352392, 0.4625759673282743, -0.44078120348318467, 0.2701492951470925, 0.8802065256861556, 1.6217487294779742, -0.376281813876174, 1.6321858909396967, 0.9965015087294872, 0.40885593600105835, 0.2984192943540687, -0.6067759711374786, 0.2804118173466555, 1.8479649395312727, -0.20625465619307204, 1.1971336609201815, 0.33999057236502733, -0.2518566055541267, 1.2137376890256928, -0.46876474243474253, 0.2758559190626352, 1.7611702206778843, 2.308162809701392, -0.2993674543453858, 0.8506156679270958, -0.8070823496067564, -0.2491484814826049, -0.9848852909570125, -1.4434592209278694, -0.22530330259887993, -0.5714343543878098, -0.4965648072406242, -1.132131916488076, -0.9637966544266743, -1.0075558614529778, 0.1716188219418119, -0.6696880550124084, -0.18648246980582736, 0.8473145190606072, -0.9369025265051274, 2.981010028120049, -1.478395266276483, -0.2557721187012201, -0.5331156213172125, 1.191275535910141, -0.6915972676351898, 0.5512110933409488, -0.9857337800185274, 0.793134253452622, 2.1661081791185364, -0.4462082970461313, -0.46548955214122356, 1.5751617640836333, -1.1823640235170827, 0.20895191487026635, -0.9090748608418081}}
@(private = "file") _BT_EPIL_D3_PN := [3][189]f64{{1.96003534937463, -0.6914552397102625, 0.2961776480628867, -0.1241981703656408, 1.2028075529508557, 0.13858826847199673, 0.22181848984959632, 0.20437439238740102, 0.7081776799122692, -0.30117486156675516, -0.15304337110305125, 0.1292160025511562, -0.11143518010655874, -0.0023041228881545677, 0.030678079189944925, -0.010127637035527682, -0.19870300623081633, -0.10308057880673355, -0.09399051473780602, 0.05032628879318266, -0.7232047335494692, 0.22722243421833213, -0.12177079753876312, -0.3985327697616373, -0.3236106891405919, 0.017238543575635184, 0.1589253671955466, 0.12494887377458652, 0.09142380708090597, 0.8998579980693857, -0.0179754476793998, -0.09163143318166925, 0.5267430528124721, -0.15743807751024405, 0.25698747522103094, 1.0282822319703788, -0.0189384796510134, -0.21328802797942314, 0.5372834190879058, 0.02308653670165833, -0.16738837715029348, -1.0298643147649245, 0.05669317948567127, -0.06037396959227338, -0.2450743661525803, -0.2378962705021531, 0.3266599906382194, 1.2033837091684227, 0.09966065499435854, 0.06495996699205073, 0.8666745705969776, -0.25120908419431265, 0.0214582612621958, -0.5802843775436108, -0.01819358257225676, -0.13507347826619365, 0.5265344726400892, -0.33481928596877747, 0.17784613695742227, 0.26718905355282346, -0.14111342652054606, 0.3234815572171688, -0.17482797038168682, 0.15312401465208308, 0.28311514119918946, -0.9812763762670191, 0.21575871044395994, 0.16539274615300875, 0.30550705170608666, -0.11389430683875075, 0.14482324286813641, 0.15439226863259944, -0.009409296265173136, 0.1600349415223034, 0.24079545548349335, 0.20901964370494253, -0.12924644294074805, -0.29757163297791, 0.15125218470668317, 0.11012489739114514, 0.7314442288884978, -0.4814367474891444, 0.22502921236720308, 0.9618431205459533, -0.2233842218955792, -0.07378617057941042, -1.174973892496256, 0.036170292031644985, 0.19429818281186534, 0.3325794727149814, -0.10048969709493373, -0.22136226846244442, 0.8113664966017485, 0.24626565170313117, -0.4623932517231162, -0.12789603632263163, 0.046258204839870316, 0.3707800249482925, -0.3030680035613438, -0.1674865226605865, 0.23696400375775017, 0.6480247552589317, -0.08738811871523695, -0.04640448862913222, -0.36986125012000637, 0.11940708161129569, -0.17056021956343814, -1.223967896942368, 0.02890631620346326, -0.02233084606949999, 0.16764750350539015, 0.019051764746549002, -0.029701005480291795, 0.14092129111687543, -0.1878067558673684, -0.10693766368110649, 1.4897949205416925, -0.01507069259401736, 0.06609945884479879, 0.7502313560623061, -0.05639838614378204, 0.09159566211289892, -0.2156180056697539, -0.195426103911296, -0.1075586924316715, -0.026589671589827727, 0.20157541979796306, -0.08429720307849098, -0.45929817760734026, -0.061230562467084526, 0.0025389895029322607, 0.5248334936748498, 0.2497822616949648, -0.03147957571075042, 0.5462451963467475, 0.07882640925415217, -0.0004939053061903075, 0.4022571242325954, 0.12835270532162038, 0.29299827536463774, -1.2971836510287051, 0.21924758720993234, -0.3404960380077036, 0.4008079100548846, -0.036474363998167066, 0.09304962121106844, -1.8515153338538737, -0.44995987065289067, 0.01719644991626465, 0.6270353388868705, -0.003874707217330673, -0.3405135931590055, -1.206422712050941, -0.2475488330596672, -0.09540206917931883, -0.36978143020083815, 0.1784005308219016, -0.14315325276304913, 0.09113829609274048, 0.09815661847205533, 0.027556138043060417, -0.4168831096234613, 0.3673706392106149, -0.057082010937572515, -0.11442279711995824, -0.012004223276286079, -0.11231227720196899, 0.15250666291765086, -0.14538924386937158, -0.05768915891416289, -0.01753145705412705, 0.32085556691637335, -0.0943851412195728, 0.587235301893179, 0.14438397197214603, 0.05525612155084338, 0.1342628869667084, -0.20449444001203873, 0.06517394834260434, 0.8957621735819867, -0.06554767985330505, 0.09122610141765235, -0.2657274241388347, 0.26683637832543117, -0.07161744347349287, 0.29960925364824237, 0.09999948734396215, -0.24003000066564878, 0.250258421824289}, {1.9481179422373875, -1.05133415174797, 0.4236711106402457, 0.19504350703033613, 1.1573818055483014, 0.10525933436502058, 0.23919811485176026, 0.4706851398607054, 1.1987762478777322, -0.6475792406416297, -0.43973994648340275, 0.6537274828950277, -0.23400360527113764, 0.02984897736345203, -0.43425389221375604, -0.11214847728691045, 0.22662717561884368, 0.6293919838259523, 0.13963515280213593, 0.23036250304638192, 0.7613100002570807, -0.027798767832593836, 0.27442534710245675, -0.06113292517935142, -0.07812062012207774, -0.2313254626341697, -0.14275070260365702, 0.18229359791720595, 0.12608064553746082, 0.884904199680666, 0.32871943664048825, -1.198162326461859, -0.3000463189066349, 0.17046289592830893, -0.2497237356111756, -0.9118666203927637, -0.19681439373192022, 0.2672747166620237, 1.038458377381105, -0.22103477653042597, 0.7632097940435786, 1.1715238265409396, -0.16473256675607298, 0.012508058518578587, -0.649764988100393, 0.23943757710825328, -0.472254767993583, -0.20923119257460454, -0.0029959308198612903, -0.15489422446827242, -1.2469856957334537, -0.30883864652209186, -0.1415626224856534, 0.4891420461380734, 0.07674791860097607, 0.37271834556220745, 0.9492650446478561, -0.08414040284681999, -0.023248444195600123, -0.7684770909252057, -0.2822783539165484, 0.4208027403409432, 2.437087644996473, 0.10100866080391703, 0.3536116968039533, 1.1466436820933434, -0.1678428596820472, 0.08289964894758925, -0.640486896601741, -0.03216362991521141, 0.1169734133799515, 0.49931234323277457, -0.027248036663263957, -0.19175616754328073, -2.5177673887008933, -0.003877782490720617, -0.39247335422869273, 0.5446096764408049, -0.3887432660685736, 0.8741674442235461, 1.775656734402719, 0.39226041754960045, -0.2588067516627258, 0.8926387645542653, -0.20727095153526864, -0.3548856604554126, 0.12230288051939531, -0.17405194050791462, 0.26520614362053785, 0.4163297079727061, -0.031196280481290167, 0.7417635102389339, 0.3322483030843703, -0.11085388176412261, 0.2961167945559776, -0.1481218471185501, -0.0677649948628943, 0.12031669881415587, 1.68605476751105, 0.09350440095703073, 0.7589223008675571, -0.06924975644780315, 0.26683407330336045, -0.03049583142576702, 0.9833528631634983, -0.23998288216102112, -0.482522698858564, 0.08307685837555714, 0.11903465830756454, 0.43477839995539347, 0.5222454485796372, 0.07025372918824688, -0.04352851762587786, 0.5488527363404663, -0.07884286329896549, 0.29780002200902844, 0.992213271696548, -0.1527129075819902, 0.8531850149978776, 1.117359920585507, -0.5281490372798605, 0.6015695632124414, 0.7040589363305279, 0.002500246238509189, -0.2988008665950675, -0.6346959595076039, -0.132452843226795, -0.3267102506058037, 1.0166423835138596, 0.5277068004946301, -1.0343866091573026, -2.685565764416599, -0.007202087033169919, -0.30270708247204003, -0.7680984276884217, -0.01825784944786751, -0.27824102350461355, 0.3298874833875973, -0.13677814912991848, 0.46623046512259564, 0.6864574562349823, -0.06747229156416869, 0.02430157382962413, 0.46702829152225067, -0.3075637201624576, 0.3353440348901456, 2.1001175235194327, 0.10926531183729822, 0.39459438991462803, 1.3220957886096854, -0.2673525187351799, 0.296893712356221, 0.8244823903382539, 0.2550354580165577, -0.9000090849181517, -0.8727472303449042, 0.16263120695829858, 0.22794173099339723, -0.6041899929192409, -0.1915364615082773, 0.019667749764357402, -0.8277669657485293, 0.4083766826402605, 0.062113314039971154, 0.24760369831452114, 0.03304749126186977, 0.16227349478646186, -0.7549765652879401, -0.15798990887335956, 0.6597575027438736, 1.2810410154122094, -0.05781410380138556, -0.355014052677571, -0.04223293564765286, 0.13299431691039149, -0.25797327699881745, -0.447993377971401, 0.25042056105423594, 0.31156434823335005, 0.16974210460902622, -0.10592118977574533, 0.07597472617573509, 0.021858981252896682, 0.10053132802205096, -0.5625923456931016, -1.333300588787097, -0.13132248872581687, -0.2404045997507517, -0.35626610347726484}, {1.965840233964263, 0.5347875445152969, -0.16908255342908518, -1.5736793120025194, -0.09743047467817491, -0.039343200504065194, 0.3961484322471688, 0.33840690708781207, 0.950754885650316, -0.5155335424209929, -0.7008985178961346, 0.9032669598855892, -0.04239094109834251, 0.3854921901872918, 0.941747035365352, -0.0561533140728163, -0.12589279775913909, 0.05636855596753341, 0.5350761683606594, -0.1404250439075079, -1.112205553602332, 0.059166380064883776, 0.09433929906232548, 0.5074544648603247, -0.633840813213681, 0.053248200524794044, 0.8547776197199809, 0.017169257541953902, -0.6878063107763137, -1.599882737773163, -0.4729623804257504, 0.3246008261028449, 0.34949516800994357, -0.6342335663654733, 0.4336096945775065, 1.1802289049622647, -0.5197513883980677, 0.09050100682486108, 0.9772205653206185, -0.7477642063526108, 0.24543957713001335, 1.4291896149533132, -0.08765520061716896, 0.22782743227299096, 0.24506689447471278, -0.1325971610456857, 0.1891307408855195, 0.10277350040238853, -0.2908379147500799, -0.27599883913256223, -0.9053863005581455, 0.3314689511232589, 0.08931372407288017, -0.21246011540700127, 0.29578132397403334, 0.019257574040108815, 0.13548640506149848, -0.2184761863541041, 0.06822858892343578, 0.20127047069693427, -0.05610874863719625, 0.46624160847150237, 0.6535675138202952, 0.22006610614481445, -0.7324629000380178, -1.730999861907633, 0.11127168012049336, -0.36531620856063907, -0.7616257113298943, 0.6664889301770277, -0.503542906234805, -1.5512728701246348, 0.35507167787249394, -0.8111871544723991, -1.6095624935551098, 0.47265855645533467, -0.6505400937882327, -1.543341945661836, 0.5771131731277395, -0.35310577579480495, -0.8992569004530737, 0.16641745865114754, 0.0028283770089500048, 0.2284368979203438, 0.03881870267003802, -0.20951098012987737, -0.29064804992486537, -0.6436538210536717, 0.5477683272256065, 1.9361428745356595, 0.5320054680855683, -0.05732343916208322, -0.7554745551724819, -0.16035899150270047, 0.4256598006294262, 0.9429410700223442, 0.21923266477592082, -0.44725561394129293, -0.7506122535711165, -0.03312961260655023, 0.02944005779894368, -0.03194656322475561, 0.11614234136441583, -0.31129596738595644, -1.1215522037903094, -0.5765910893974816, 0.3701807779295987, 0.9713573874498037, -0.2935651058202559, 0.6038857727775733, 1.389363360452971, 0.6879556408916621, -0.36545459820698956, -1.0694182367164347, 0.2611388802347448, -0.05334323443167691, -0.42497574810729827, -0.06085719452182981, 0.08230605710647608, 0.08156225339628656, 0.0930155288532392, 0.12537655049697904, 0.32679504295474493, -0.09533310659646173, 0.34682751694736486, 1.0912596719459597, -0.3967311060223047, 0.20262392969261347, 0.5934616612268413, 0.05672921263086479, 0.1649408702578465, 0.7370082449953549, 0.28164360762728463, 0.2047393273088319, 0.3530324034865538, -0.1746147827238839, 0.15523407035777936, 0.7321375652532459, 0.6424532166815373, -0.3920410986946033, -0.7952379033811444, 0.3947625104151247, -0.05529359480555804, -0.3246413125340938, -0.24037334969136548, 0.187169364976075, 1.1523396674228312, -0.08170745869456429, 0.38311668413394, 0.9638862441250753, -0.09977259944136087, 0.3958870840224466, 0.7506948434444713, 0.10927988986276481, 0.46256159561889343, 1.5988445587057238, -0.11859394770475046, 0.29888114962128837, 0.4579363349740085, -0.09869978033609669, -0.24212123106498962, -0.8787502133354814, -0.08925355010465576, -0.12639267930815856, -0.3491549047646149, -0.44849228381373396, -0.0819607594964134, -0.14099856129004154, 0.0679865272563548, -0.22413043440847125, -0.5755195857739952, 0.3356623183461233, -0.4194967011901241, -0.1933861208800849, -0.5856639669770644, 0.18375462809251902, 0.6642347285801699, 0.47192193592520815, -0.4083728843550909, -1.036891009648605, -0.3904968915674152, 0.40195677957044557, 1.8129203665367208, -0.17676471733050392, -0.05713269960579046, 0.5112930820083097, -0.4683916542617469, 0.2668652555274782, 0.6285350390598298}}
@(private = "file") _BT_EPIL_D3_LP := [3]f64{-4061.9994968358737, -14271.76356617533, -5121.782987209401}
@(private = "file") _BT_EPIL_NB_X := [944]f64{0.0, -0.7563537887175562, 0.1142036952992651, 0.0, 0.0, -0.7563537887175562, 0.1142036952992651, 0.0, 0.0, -0.7563537887175562, 0.1142036952992651, 0.0, 0.0, -0.7563537887175562, 0.1142036952992651, 1.0, 0.0, -0.7563537887175562, 0.0814138724762743, 0.0, 0.0, -0.7563537887175562, 0.0814138724762743, 0.0, 0.0, -0.7563537887175562, 0.0814138724762743, 0.0, 0.0, -0.7563537887175562, 0.0814138724762743, 1.0, 0.0, -1.3624895922878717, -0.1009076843176801, 0.0, 0.0, -1.3624895922878717, -0.1009076843176801, 0.0, 0.0, -1.3624895922878717, -0.1009076843176801, 0.0, 0.0, -1.3624895922878717, -0.1009076843176801, 1.0, 0.0, -1.074807519836091, 0.2637354292702287, 0.0, 0.0, -1.074807519836091, 0.2637354292702287, 0.0, 0.0, -1.074807519836091, 0.2637354292702287, 0.0, 0.0, -1.074807519836091, 0.2637354292702287, 1.0, 0.0, 1.0354056805104987, -0.2287410558275651, 0.0, 0.0, 1.0354056805104987, -0.2287410558275651, 0.0, 0.0, 1.0354056805104987, -0.2287410558275651, 0.0, 0.0, 1.0354056805104987, -0.2287410558275651, 1.0, 0.0, 0.1415878044884024, 0.0475123208005929, 0.0, 0.0, 0.1415878044884024, 0.0475123208005929, 0.0, 0.0, 0.1415878044884024, 0.0475123208005929, 0.0, 0.0, 0.1415878044884024, 0.0475123208005929, 1.0, 0.0, -0.6693424117279263, 0.1142036952992651, 0.0, 0.0, -0.6693424117279263, 0.1142036952992651, 0.0, 0.0, -0.6693424117279263, 0.1142036952992651, 0.0, 0.0, -0.6693424117279263, 0.1142036952992651, 1.0, 0.0, 0.7969946570655007, 0.4178861090974872, 0.0, 0.0, 0.7969946570655007, 0.4178861090974872, 0.0, 0.0, 0.7969946570655007, 0.4178861090974872, 0.0, 0.0, 0.7969946570655007, 0.4178861090974872, 1.0, 0.0, -0.0187548455867769, 0.2911344034583432, 0.0, 0.0, -0.0187548455867769, 0.2911344034583432, 0.0, 0.0, -0.0187548455867769, 0.2911344034583432, 0.0, 0.0, -0.0187548455867769, 0.2911344034583432, 1.0, 0.0, -0.851663968521881, 0.0124210009893226, 0.0, 0.0, -0.851663968521881, 0.0124210009893226, 0.0, 0.0, -0.851663968521881, 0.0124210009893226, 0.0, 0.0, -0.851663968521881, 0.0124210009893226, 1.0, 0.0, 0.7969946570655007, 0.2637354292702287, 0.0, 0.0, 0.7969946570655007, 0.2637354292702287, 0.0, 0.0, 0.7969946570655007, 0.2637354292702287, 0.0, 0.0, 0.7969946570655007, 0.2637354292702287, 1.0, 0.0, 0.3422584999505533, -0.1417296788379354, 0.0, 0.0, 0.3422584999505533, -0.1417296788379354, 0.0, 0.0, 0.3422584999505533, -0.1417296788379354, 0.0, 0.0, 0.3422584999505533, -0.1417296788379354, 1.0, 0.0, -0.2638773036197619, -0.1842892932567315, 0.0, 0.0, -0.2638773036197619, -0.1842892932567315, 0.0, 0.0, -0.2638773036197619, -0.1842892932567315, 0.0, 0.0, -0.2638773036197619, -0.1842892932567315, 1.0, 0.0, 0.5834205567674415, 0.2637354292702287, 0.0, 0.0, 0.5834205567674415, 0.2637354292702287, 0.0, 0.0, 0.5834205567674415, 0.2637354292702287, 0.0, 0.0, 0.5834205567674415, 0.2637354292702287, 1.0, 0.0, 1.3116590571386568, -0.061686971164399, 0.0, 0.0, 1.3116590571386568, -0.061686971164399, 0.0, 0.0, 1.3116590571386568, -0.061686971164399, 0.0, 0.0, 1.3116590571386568, -0.061686971164399, 1.0, 0.0, 0.7577739439122195, -0.061686971164399, 0.0, 0.0, 0.7577739439122195, -0.061686971164399, 0.0, 0.0, 0.7577739439122195, -0.061686971164399, 0.0, 0.0, 0.7577739439122195, -0.061686971164399, 1.0, 0.0, -0.2638773036197619, 0.0124210009893226, 0.0, 0.0, -0.2638773036197619, 0.0124210009893226, 0.0, 0.0, -0.2638773036197619, 0.0124210009893226, 0.0, 0.0, -0.2638773036197619, 0.0124210009893226, 1.0, 0.0, 1.5552811397964077, 0.1142036952992651, 0.0, 0.0, 1.5552811397964077, 0.1142036952992651, 0.0, 0.0, 1.5552811397964077, 0.1142036952992651, 0.0, 0.0, 1.5552811397964077, 0.1142036952992651, 1.0, 0.0, -0.2638773036197619, 0.1459523936138453, 0.0, 0.0, -0.2638773036197619, 0.1459523936138453, 0.0, 0.0, -0.2638773036197619, 0.1459523936138453, 0.0, 0.0, -0.2638773036197619, 0.1459523936138453, 1.0, 0.0, -0.1585167879619358, -0.2752610714624581, 0.0, 0.0, -0.1585167879619358, -0.2752610714624581, 0.0, 0.0, -0.1585167879619358, -0.2752610714624581, 0.0, 0.0, -0.1585167879619358, -0.2752610714624581, 1.0, 0.0, -0.6693424117279263, 0.0475123208005929, 0.0, 0.0, -0.6693424117279263, 0.0475123208005929, 0.0, 0.0, -0.6693424117279263, 0.0475123208005929, 0.0, 0.0, -0.6693424117279263, 0.0475123208005929, 1.0, 0.0, -0.9570244841797072, -0.2752610714624581, 0.0, 0.0, -0.9570244841797072, -0.2752610714624581, 0.0, 0.0, -0.9570244841797072, -0.2752610714624581, 0.0, 0.0, -0.9570244841797072, -0.2752610714624581, 1.0, 0.0, -0.3210357174597107, 0.1459523936138453, 0.0, 0.0, -0.3210357174597107, 0.1459523936138453, 0.0, 0.0, -0.3210357174597107, 0.1459523936138453, 0.0, 0.0, -0.3210357174597107, 0.1459523936138453, 1.0, 0.0, 0.1779554486592771, -0.1009076843176801, 0.0, 0.0, 0.1779554486592771, -0.1009076843176801, 0.0, 0.0, 0.1779554486592771, -0.1009076843176801, 0.0, 0.0, 0.1779554486592771, -0.1009076843176801, 1.0, 0.0, 0.8530841237165443, 0.0814138724762743, 0.0, 0.0, 0.8530841237165443, 0.0814138724762743, 0.0, 0.0, 0.8530841237165443, 0.0814138724762743, 0.0, 0.0, 0.8530841237165443, 0.0814138724762743, 1.0, 0.0, -0.9570244841797072, 0.3690959449280551, 0.0, 0.0, -0.9570244841797072, 0.3690959449280551, 0.0, 0.0, -0.9570244841797072, 0.3690959449280551, 0.0, 0.0, -0.9570244841797072, 0.3690959449280551, 1.0, 0.0, -0.851663968521881, -0.3753445300194409, 0.0, 0.0, -0.851663968521881, -0.3753445300194409, 0.0, 0.0, -0.851663968521881, -0.3753445300194409, 0.0, 0.0, -0.851663968521881, -0.3753445300194409, 1.0, 0.0, 0.695898540194132, -0.2287410558275651, 0.0, 0.0, 0.695898540194132, -0.2287410558275651, 0.0, 0.0, 0.695898540194132, -0.2287410558275651, 0.0, 0.0, 0.695898540194132, -0.2287410558275651, 1.0, 1.0, 1.1764842787704042, -0.4294117512897166, 0.0, 1.0, 1.1764842787704042, -0.4294117512897166, 0.0, 1.0, 1.1764842787704042, -0.4294117512897166, 0.0, 1.0, 1.1764842787704042, -0.4294117512897166, 1.0, 1.0, 0.4833370982104592, 0.1459523936138453, 0.0, 1.0, 0.4833370982104592, 0.1459523936138453, 0.0, 1.0, 0.4833370982104592, 0.1459523936138453, 0.0, 1.0, 0.4833370982104592, 0.1459523936138453, 1.0, 1.0, -0.2098100823494861, -0.3240512356318903, 0.0, 1.0, -0.2098100823494861, -0.3240512356318903, 0.0, 1.0, -0.2098100823494861, -0.3240512356318903, 0.0, 1.0, -0.2098100823494861, -0.3240512356318903, 1.0, 1.0, -0.851663968521881, 0.0814138724762743, 0.0, 1.0, -0.851663968521881, 0.0814138724762743, 0.0, 1.0, -0.851663968521881, 0.0814138724762743, 0.0, 1.0, -0.851663968521881, 0.0814138724762743, 1.0, 1.0, -0.2098100823494861, -0.4294117512897166, 0.0, 1.0, -0.2098100823494861, -0.4294117512897166, 0.0, 1.0, -0.2098100823494861, -0.4294117512897166, 0.0, 1.0, -0.2098100823494861, -0.4294117512897166, 1.0, 1.0, 0.0238047688320188, -0.1417296788379354, 0.0, 1.0, 0.0238047688320188, -0.1417296788379354, 0.0, 1.0, 0.0238047688320188, -0.1417296788379354, 0.0, 1.0, 0.0238047688320188, -0.1417296788379354, 1.0, 1.0, 0.2797381429692194, 0.0814138724762743, 0.0, 1.0, 0.2797381429692194, 0.0814138724762743, 0.0, 1.0, 0.2797381429692194, 0.0814138724762743, 0.0, 1.0, 0.2797381429692194, 0.0814138724762743, 1.0, 1.0, -0.515191731900668, 0.2355645523035323, 0.0, 1.0, -0.515191731900668, 0.2355645523035323, 0.0, 1.0, -0.515191731900668, 0.2355645523035323, 0.0, 1.0, -0.515191731900668, 0.2355645523035323, 1.0, 1.0, -0.7563537887175562, -0.023946643181552, 0.0, 1.0, -0.7563537887175562, -0.023946643181552, 0.0, 1.0, -0.7563537887175562, -0.023946643181552, 0.0, 1.0, -0.7563537887175562, -0.023946643181552, 1.0, 1.0, 1.0504435578750393, -0.3240512356318903, 0.0, 1.0, 1.0504435578750393, -0.3240512356318903, 0.0, 1.0, 1.0504435578750393, -0.3240512356318903, 0.0, 1.0, 1.0504435578750393, -0.3240512356318903, 1.0, 1.0, 0.5593230051883811, -0.2287410558275651, 0.0, 1.0, 0.5593230051883811, -0.2287410558275651, 0.0, 1.0, 0.5593230051883811, -0.2287410558275651, 0.0, 1.0, 0.5593230051883811, -0.2287410558275651, 1.0, 1.0, -1.2083389124606134, 0.0124210009893226, 0.0, 1.0, -1.2083389124606134, 0.0124210009893226, 0.0, 1.0, -1.2083389124606134, 0.0124210009893226, 0.0, 1.0, -1.2083389124606134, 0.0124210009893226, 1.0, 1.0, -0.0632066081576108, -0.1842892932567315, 0.0, 1.0, -0.0632066081576108, -0.1842892932567315, 0.0, 1.0, -0.0632066081576108, -0.1842892932567315, 0.0, 1.0, -0.0632066081576108, -0.1842892932567315, 1.0, 1.0, -0.5892997040543899, 0.3690959449280551, 0.0, 1.0, -0.5892997040543899, 0.3690959449280551, 0.0, 1.0, -0.5892997040543899, 0.3690959449280551, 0.0, 1.0, -0.5892997040543899, 0.3690959449280551, 1.0, 1.0, 0.6743923349731682, 0.176724052280599, 0.0, 1.0, 0.6743923349731682, 0.176724052280599, 0.0, 1.0, 0.6743923349731682, 0.176724052280599, 0.0, 1.0, 0.6743923349731682, 0.176724052280599, 1.0, 1.0, 0.4292698769401835, -0.2752610714624581, 0.0, 1.0, 0.4292698769401835, -0.2752610714624581, 0.0, 1.0, 0.4292698769401835, -0.2752610714624581, 0.0, 1.0, 0.4292698769401835, -0.2752610714624581, 1.0, 1.0, 0.4833370982104592, 0.2355645523035323, 0.0, 1.0, 0.4833370982104592, 0.2355645523035323, 0.0, 1.0, 0.4833370982104592, 0.2355645523035323, 0.0, 1.0, 0.4833370982104592, 0.2355645523035323, 1.0, 1.0, -1.2083389124606134, -0.1009076843176801, 0.0, 1.0, -1.2083389124606134, -0.1009076843176801, 0.0, 1.0, -1.2083389124606134, -0.1009076843176801, 0.0, 1.0, -1.2083389124606134, -0.1009076843176801, 1.0, 1.0, 0.4292698769401835, -0.061686971164399, 0.0, 1.0, 0.4292698769401835, -0.061686971164399, 0.0, 1.0, 0.4292698769401835, -0.061686971164399, 0.0, 1.0, 0.4292698769401835, -0.061686971164399, 1.0, 1.0, -0.7563537887175562, -0.1009076843176801, 0.0, 1.0, -0.7563537887175562, -0.1009076843176801, 0.0, 1.0, -0.7563537887175562, -0.1009076843176801, 0.0, 1.0, -0.7563537887175562, -0.1009076843176801, 1.0, 1.0, 1.8630307752989972, -0.2287410558275651, 0.0, 1.0, 1.8630307752989972, -0.2287410558275651, 0.0, 1.0, 1.8630307752989972, -0.2287410558275651, 0.0, 1.0, 1.8630307752989972, -0.2287410558275651, 1.0, 1.0, -0.0632066081576108, 0.1459523936138453, 0.0, 1.0, -0.0632066081576108, 0.1459523936138453, 0.0, 1.0, -0.0632066081576108, 0.1459523936138453, 0.0, 1.0, -0.0632066081576108, 0.1459523936138453, 1.0, 1.0, 0.5593230051883811, -0.1009076843176801, 0.0, 1.0, 0.5593230051883811, -0.1009076843176801, 0.0, 1.0, 0.5593230051883811, -0.1009076843176801, 0.0, 1.0, 0.5593230051883811, -0.1009076843176801, 1.0, 1.0, 0.3114868412837996, 0.2355645523035323, 0.0, 1.0, 0.3114868412837996, 0.2355645523035323, 0.0, 1.0, 0.3114868412837996, 0.2355645523035323, 0.0, 1.0, 0.3114868412837996, 0.2355645523035323, 1.0, 1.0, 0.8711026292192223, -0.2752610714624581, 0.0, 1.0, 0.8711026292192223, -0.2752610714624581, 0.0, 1.0, 0.8711026292192223, -0.2752610714624581, 0.0, 1.0, 0.8711026292192223, -0.2752610714624581, 1.0, 1.0, 0.0238047688320188, 0.3937885575184268, 0.0, 1.0, 0.0238047688320188, 0.3937885575184268, 0.0, 1.0, 0.0238047688320188, 0.3937885575184268, 0.0, 1.0, 0.0238047688320188, 0.3937885575184268, 1.0, 1.0, -0.3816603392761455, 0.1459523936138453, 0.0, 1.0, -0.3816603392761455, 0.1459523936138453, 0.0, 1.0, -0.3816603392761455, 0.1459523936138453, 0.0, 1.0, -0.3816603392761455, 0.1459523936138453, 1.0, 1.0, -0.0632066081576108, -0.061686971164399, 0.0, 1.0, -0.0632066081576108, -0.061686971164399, 0.0, 1.0, -0.0632066081576108, -0.061686971164399, 0.0, 1.0, -0.0632066081576108, -0.061686971164399, 1.0, 1.0, 0.0646267633522741, -0.2752610714624581, 0.0, 1.0, 0.0646267633522741, -0.2752610714624581, 0.0, 1.0, 0.0646267633522741, -0.2752610714624581, 0.0, 1.0, 0.0646267633522741, -0.2752610714624581, 1.0, 1.0, -0.5892997040543899, 0.2637354292702287, 0.0, 1.0, -0.5892997040543899, 0.2637354292702287, 0.0, 1.0, -0.5892997040543899, 0.2637354292702287, 0.0, 1.0, -0.5892997040543899, 0.2637354292702287, 1.0, 1.0, -0.6693424117279263, 0.2911344034583432, 0.0, 1.0, -0.6693424117279263, 0.2911344034583432, 0.0, 1.0, -0.6693424117279263, 0.2911344034583432, 0.0, 1.0, -0.6693424117279263, 0.2911344034583432, 1.0}
@(private = "file") _BT_EPIL_NB_Y := [236]f64{5.0, 3.0, 3.0, 3.0, 3.0, 5.0, 3.0, 3.0, 2.0, 4.0, 0.0, 5.0, 4.0, 4.0, 1.0, 4.0, 7.0, 18.0, 9.0, 21.0, 5.0, 2.0, 8.0, 7.0, 6.0, 4.0, 0.0, 2.0, 40.0, 20.0, 23.0, 12.0, 5.0, 6.0, 6.0, 5.0, 14.0, 13.0, 6.0, 0.0, 26.0, 12.0, 6.0, 22.0, 12.0, 6.0, 8.0, 4.0, 4.0, 4.0, 6.0, 2.0, 7.0, 9.0, 12.0, 14.0, 16.0, 24.0, 10.0, 9.0, 11.0, 0.0, 0.0, 5.0, 0.0, 0.0, 3.0, 3.0, 37.0, 29.0, 28.0, 29.0, 3.0, 5.0, 2.0, 5.0, 3.0, 0.0, 6.0, 7.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 2.0, 3.0, 3.0, 5.0, 8.0, 12.0, 2.0, 8.0, 18.0, 24.0, 76.0, 25.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 13.0, 15.0, 13.0, 12.0, 11.0, 14.0, 9.0, 8.0, 8.0, 7.0, 9.0, 4.0, 0.0, 4.0, 3.0, 0.0, 3.0, 6.0, 1.0, 3.0, 2.0, 6.0, 7.0, 4.0, 4.0, 3.0, 1.0, 3.0, 22.0, 17.0, 19.0, 16.0, 5.0, 4.0, 7.0, 4.0, 2.0, 4.0, 0.0, 4.0, 3.0, 7.0, 7.0, 7.0, 4.0, 18.0, 2.0, 5.0, 2.0, 1.0, 1.0, 0.0, 0.0, 2.0, 4.0, 0.0, 5.0, 4.0, 0.0, 3.0, 11.0, 14.0, 25.0, 15.0, 10.0, 5.0, 3.0, 8.0, 19.0, 7.0, 6.0, 7.0, 1.0, 1.0, 2.0, 3.0, 6.0, 10.0, 8.0, 8.0, 2.0, 1.0, 0.0, 0.0, 102.0, 65.0, 72.0, 63.0, 4.0, 3.0, 2.0, 4.0, 8.0, 6.0, 5.0, 7.0, 1.0, 3.0, 1.0, 5.0, 18.0, 11.0, 28.0, 13.0, 6.0, 3.0, 4.0, 0.0, 3.0, 5.0, 4.0, 3.0, 1.0, 23.0, 19.0, 8.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 4.0, 3.0, 2.0}
@(private = "file") _BT_EPIL_NB_G0 := [236]int{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32, 33, 33, 33, 33, 34, 34, 34, 34, 35, 35, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37, 38, 38, 38, 38, 39, 39, 39, 39, 40, 40, 40, 40, 41, 41, 41, 41, 42, 42, 42, 42, 43, 43, 43, 43, 44, 44, 44, 44, 45, 45, 45, 45, 46, 46, 46, 46, 47, 47, 47, 47, 48, 48, 48, 48, 49, 49, 49, 49, 50, 50, 50, 50, 51, 51, 51, 51, 52, 52, 52, 52, 53, 53, 53, 53, 54, 54, 54, 54, 55, 55, 55, 55, 56, 56, 56, 56, 57, 57, 57, 57, 58, 58, 58, 58}
@(private = "file") _BT_EPIL_NB_PX := [3][66]f64{{1.955967870764344, -1.3105949555776717, 0.40553398930054413, -0.6934786496258006, -0.07416681550964431, 0.43536107675213054, -1.0036396548033506, 0.037411640004490564, -1.1756084612027167, 0.07639360143954471, 0.6005391733350628, 0.4560982011811566, -1.0457532774982548, 0.8873342140460164, -0.2632911460216584, -0.7501192154881843, -0.5613545187865863, 1.1795547361681267, 0.7919182311850145, 1.1914849751341272, 0.2246034546708867, -1.0485842834266426, 2.165100029000068, 0.43497650046012737, 1.168090388268776, -1.569895106672937, 0.9397562100344931, -1.915821329160517, 1.175397468136424, -0.29944721578000516, 0.7419355438650147, 0.6360761412933239, 0.6234232689140937, -0.4739296565323732, 0.32788400588130473, -1.009016573933794, -0.4402525090132866, 0.43407166458916074, 0.6449225370182338, -1.3303481504201227, 1.8722160327285333, -0.504444173376758, 1.0960001536971669, -0.24034344751306055, -1.0960640962915005, 0.6298424462076886, -1.1354584702587338, -0.8166269001085052, -0.36698186044928327, 2.854519128001824, -1.4525503084804374, 0.2658257622707378, 1.7004810688475442, -0.8434160361040249, -0.32091383772120075, -0.9035067737722946, 0.4094187450085287, 0.6911397713483997, 0.0301645608138128, -0.917613941918644, 1.2398173478022778, -0.19677424620248737, 0.8907621466917515, -1.045360149214726, -0.8922665308321551, -0.6883383372599922}, {2.1632718529218034, 0.5383576648287481, 0.07264952864794537, 0.5396157297299207, 0.15218258455373707, -0.05940756490106123, -1.0147197362855138, 0.6711304432835291, 0.18027768584548343, -0.3717203036894777, -0.7026413691877321, -0.45615444983121883, -0.045291029586767756, 1.8458979486093856, -1.0281601938174783, 0.796633164759336, -1.0481677017799003, -0.39761514034313805, 0.6699100584256296, -0.2756809364430456, 1.2414797238982778, 1.2789150844368948, -0.030695972691782668, -0.39186144695172964, 1.10170169447434, -0.4657092234209629, 0.8262566038070535, -2.352323170748456, 0.2038732659367299, 0.4608495529641295, -1.664503498096094, -0.9830507299069994, 1.8330159829541037, -0.7333031915412165, 0.40630505006087625, 0.682476326079401, -1.2002061650624718, -0.20165864740277786, 0.2223389261305018, 0.3043061415702291, 0.7417675280760845, -0.1243694343262497, 0.7504586810454623, 0.09416711570401998, 0.5708428809796936, -0.28276864543272545, -1.0590725642935885, -0.35856796024253523, -1.0253339930562515, 0.7593600822953457, 1.3959487319395933, -0.5337017406496142, -0.476319284993067, -0.1263335040318273, 0.6409404565744373, 0.040086599498732736, 0.9780331809652749, -0.26109144609457074, 1.2661915328909261, 1.3526275535297434, -0.9543850492392345, -0.2988190608449772, -1.7438002611090113, -1.3896377953754044, -1.4277932633100774, 0.599920504380542}, {2.1552191119406774, -0.39806148941684993, 0.0025009241959630412, -1.5119145883944125, 0.9461117128674591, -0.111829887049839, -1.648195081855509, 0.3703054490747583, 0.744160564717962, -1.149914240992671, 2.327749363856518, -0.9103909530513422, -0.8328358158220739, 1.245642945977929, -0.39605553734447585, -0.7999155155289608, -1.1229529462352228, 1.0761434445701261, -0.025171044367787263, 1.3131323705904034, 0.33159438487692566, 0.49139435572042695, -1.5971527144182673, -0.5254744968541297, 0.31699938030095043, -0.8880604648082226, -0.23206476388768077, 0.61733053549039, -0.6163718576859123, -2.635090962159816, -0.8056301953896, -0.20106548596201984, -1.395308277612047, 0.7400852888941319, 0.3114256449462477, 0.35860028991298926, -1.3082673297570064, 0.6076535470192163, 2.6077910210292066, -0.6045867774357748, 0.47754749232988264, -0.8920041120587862, 0.8505992564435354, -1.2633542466080556, 2.083654347736974, -1.9927319915927404, -0.25522508228365576, 0.9100504561240161, -1.0168183383671405, 0.2035888804702683, 1.0695074329851042, 0.38760622619030505, -0.3872807836864185, 2.3929993783826435, 0.42842896960937205, -0.03870576717394149, 0.6206384643479622, 1.5957982311037626, 1.1653813610712824, -0.7959055048034321, 0.4994492483826398, -0.534529300432027, 2.2444837763502434, -0.22954155886777813, -0.6063715165846143, -1.051531060784426}}
@(private = "file") _BT_EPIL_NB_PN := [3][66]f64{{2.6631272631656167, -1.3105949555776717, 0.40553398930054413, -0.6934786496258006, -0.07416681550964431, 1.545521009920326, 0.3665429207083071, 0.013712971795733712, -0.43091095897864223, 0.028001533795077048, 0.22012338259398617, 0.16717956679074616, -0.383313460674495, 0.325246074460837, -0.09650750565941602, -0.274950888124463, -0.20576052486884155, 0.4323574381303817, 0.2902720214207115, 0.43673038276572756, 0.08232680627624266, -0.3843511458560288, 0.7936020882553252, 0.15943755691813336, 0.4281552625673376, -0.5754339376055776, 0.34446098597981234, -0.7022307455457668, 0.4308336209638742, -0.10976025706997375, 0.27195122122558874, 0.23314920662252472, 0.22851138582529223, -0.17371556051566087, 0.12018356116927316, -0.3698478820527823, -0.16137144050289035, 0.1591058957352276, 0.23639179034927468, -0.48762969661388594, 0.686247532833236, -0.18490044064380448, 0.40173109743291296, -0.0880961892245409, -0.4017545351381977, 0.23086428981903095, -0.4161942640316227, -0.2993288090947424, -0.13451460297604864, 1.0463037783955185, -0.5324220325461719, 0.09743655130222832, 0.6232992975845626, -0.30914817724579224, -0.1176286953740406, -0.3311740117382365, 0.15006954258815572, 0.25333239040771394, 0.011056606222578291, -0.3363448943535226, 0.45444627180827385, -0.07212620692323522, 0.326502558904796, -0.38316936228523735, -0.32705398026148685, -0.2523055445747772}, {1.8423603150936878, 0.5383576648287481, 0.07264952864794537, 0.5396157297299207, 0.15218258455373707, 0.942322633251472, 0.3625040123178914, 0.24328747847896437, 0.06535138445037209, -0.13475010154746078, -0.25471031555108975, -0.16535781830047713, -0.016418179947211644, 0.6691454127002673, -0.3727121955643768, 0.28878271857075916, -0.3799649974772369, -0.14413708373272904, 0.2428450840714038, -0.09993544558015764, 0.4500413811244337, 0.46361184952224926, -0.011127413262771642, -0.14205134679269657, 0.39937128462436805, -0.16882146206354837, 0.2995213340842112, -0.8527265876646597, 0.07390487690641709, 0.16705981202440356, -0.6033891965769999, -0.35635983390331905, 0.6644756484636862, -0.26582534917920625, 0.14728721087208937, 0.24740040651575645, -0.4350795504438155, -0.07310206880210592, 0.08059875281675817, 0.11031219729218435, 0.2688937051347048, -0.04508441895297201, 0.27204428295777283, 0.034135957271110365, 0.20693283475824348, -0.10250476852705818, -0.3839180538922239, -0.1299823242765612, -0.37168768644881617, 0.27527107662610706, 0.5060370163181752, -0.19346902236652783, -0.172667651954376, -0.04579640210171591, 0.2323434871650948, 0.014531553158470992, 0.35454095227994253, -0.09464669679116236, 0.4589995110359021, 0.49033291532626544, -0.34596840964543085, -0.10832310851336838, -0.6321345913330033, -0.503749276492173, -0.5175807867103587, 0.21747358990971963}, {2.1278421357902935, -0.39806148941684993, 0.0025009241959630412, -1.5119145883944125, 0.9461117128674591, 0.894196358943421, 0.19239685599709055, 0.07124560416057422, 0.14317415300875533, -0.2212398846332706, 0.4478516591552216, -0.1751563570952731, -0.16023499252593898, 0.23965778650110725, -0.07619984018531543, -0.15390123025106392, -0.21605261628832673, 0.20704661533717156, -0.004842829798525543, 0.2526425396096, 0.06379771711660968, 0.09454272909532607, -0.30728716080129365, -0.10109964110138761, 0.060989684122928906, -0.1708600413644169, -0.04464853095969694, 0.11877245413935135, -0.11858800754385566, -0.5069832163858969, -0.1550007166892808, -0.03868436734861976, -0.26845292575927343, 0.14239008275292947, 0.059917314964524265, 0.06899356833890431, -0.25170652104895697, 0.11691063198197744, 0.501730793543462, -0.1163205951560558, 0.09187863611356413, -0.1716187866965869, 0.1636526226531992, -0.2430653850579629, 0.4008885454892622, -0.3833953700272639, -0.049104503402974106, 0.1750908465569789, -0.19563265142202363, 0.03916986051844709, 0.20576986757185306, 0.07457421928391184, -0.07451160516935623, 0.4604055568038127, 0.08242838677091624, -0.0074468679132217355, 0.1194088892514103, 0.3070265624700824, 0.2242157099077249, -0.1531297167949576, 0.09609246511892987, -0.10284175684144624, 0.4318316219062638, -0.04416307424683159, -0.11666397335706745, -0.20231127007820907}}
@(private = "file") _BT_EPIL_NB_LP := [3]f64{-862.240813692596, -853.6285324942415, -878.8451626424329}
@(private = "file") _BT_HS_USCRIME_X := [705]f64{151.0, 1.0, 91.0, 58.0, 56.0, 510.0, 950.0, 33.0, 301.0, 108.0, 41.0, 394.0, 261.0, 0.084602, 26.2011, 143.0, 0.0, 113.0, 103.0, 95.0, 583.0, 1012.0, 13.0, 102.0, 96.0, 36.0, 557.0, 194.0, 0.029599, 25.2999, 142.0, 1.0, 89.0, 45.0, 44.0, 533.0, 969.0, 18.0, 219.0, 94.0, 33.0, 318.0, 250.0, 0.083401, 24.3006, 136.0, 0.0, 121.0, 149.0, 141.0, 577.0, 994.0, 157.0, 80.0, 102.0, 39.0, 673.0, 167.0, 0.015801, 29.9012, 141.0, 0.0, 121.0, 109.0, 101.0, 591.0, 985.0, 18.0, 30.0, 91.0, 20.0, 578.0, 174.0, 0.041399, 21.2998, 121.0, 0.0, 110.0, 118.0, 115.0, 547.0, 964.0, 25.0, 44.0, 84.0, 29.0, 689.0, 126.0, 0.034201, 20.9995, 127.0, 1.0, 111.0, 82.0, 79.0, 519.0, 982.0, 4.0, 139.0, 97.0, 38.0, 620.0, 168.0, 0.0421, 20.6993, 131.0, 1.0, 109.0, 115.0, 109.0, 542.0, 969.0, 50.0, 179.0, 79.0, 35.0, 472.0, 206.0, 0.040099, 24.5988, 157.0, 1.0, 90.0, 65.0, 62.0, 553.0, 955.0, 39.0, 286.0, 81.0, 28.0, 421.0, 239.0, 0.071697, 29.4001, 140.0, 0.0, 118.0, 71.0, 68.0, 632.0, 1029.0, 7.0, 15.0, 100.0, 24.0, 526.0, 174.0, 0.044498, 19.5994, 124.0, 0.0, 105.0, 121.0, 116.0, 580.0, 966.0, 101.0, 106.0, 77.0, 35.0, 657.0, 170.0, 0.016201, 41.6, 134.0, 0.0, 108.0, 75.0, 71.0, 595.0, 972.0, 47.0, 59.0, 83.0, 31.0, 580.0, 172.0, 0.031201, 34.2984, 128.0, 0.0, 113.0, 67.0, 60.0, 624.0, 972.0, 28.0, 10.0, 77.0, 25.0, 507.0, 206.0, 0.045302, 36.2993, 135.0, 0.0, 117.0, 62.0, 61.0, 595.0, 986.0, 22.0, 46.0, 77.0, 27.0, 529.0, 190.0, 0.0532, 21.501, 152.0, 1.0, 87.0, 57.0, 53.0, 530.0, 986.0, 30.0, 72.0, 92.0, 43.0, 405.0, 264.0, 0.0691, 22.7008, 142.0, 1.0, 88.0, 81.0, 77.0, 497.0, 956.0, 33.0, 321.0, 116.0, 47.0, 427.0, 247.0, 0.052099, 26.0991, 143.0, 0.0, 110.0, 66.0, 63.0, 537.0, 977.0, 10.0, 6.0, 114.0, 35.0, 487.0, 166.0, 0.076299, 19.1002, 135.0, 1.0, 104.0, 123.0, 115.0, 537.0, 978.0, 31.0, 170.0, 89.0, 34.0, 631.0, 165.0, 0.119804, 18.1996, 130.0, 0.0, 116.0, 128.0, 128.0, 536.0, 934.0, 51.0, 24.0, 78.0, 34.0, 627.0, 135.0, 0.019099, 24.9008, 125.0, 0.0, 108.0, 113.0, 105.0, 567.0, 985.0, 78.0, 94.0, 130.0, 58.0, 626.0, 166.0, 0.034801, 26.401, 126.0, 0.0, 108.0, 74.0, 67.0, 602.0, 984.0, 34.0, 12.0, 102.0, 33.0, 557.0, 195.0, 0.0228, 37.5998, 157.0, 1.0, 89.0, 47.0, 44.0, 512.0, 962.0, 22.0, 423.0, 97.0, 34.0, 288.0, 276.0, 0.089502, 37.0994, 132.0, 0.0, 96.0, 87.0, 83.0, 564.0, 953.0, 43.0, 92.0, 83.0, 32.0, 513.0, 227.0, 0.0307, 25.1989, 131.0, 0.0, 116.0, 78.0, 73.0, 574.0, 1038.0, 7.0, 36.0, 142.0, 42.0, 540.0, 176.0, 0.041598, 17.6, 130.0, 0.0, 116.0, 63.0, 57.0, 641.0, 984.0, 14.0, 26.0, 70.0, 21.0, 486.0, 196.0, 0.069197, 21.9003, 131.0, 0.0, 121.0, 160.0, 143.0, 631.0, 1071.0, 3.0, 77.0, 102.0, 41.0, 674.0, 152.0, 0.041698, 22.1005, 135.0, 0.0, 109.0, 69.0, 71.0, 540.0, 965.0, 6.0, 4.0, 80.0, 22.0, 564.0, 139.0, 0.036099, 28.4999, 152.0, 0.0, 112.0, 82.0, 76.0, 571.0, 1018.0, 10.0, 79.0, 103.0, 28.0, 537.0, 215.0, 0.038201, 25.8006, 119.0, 0.0, 107.0, 166.0, 157.0, 521.0, 938.0, 168.0, 89.0, 92.0, 36.0, 637.0, 154.0, 0.0234, 36.7009, 166.0, 1.0, 89.0, 58.0, 54.0, 521.0, 973.0, 46.0, 254.0, 72.0, 26.0, 396.0, 237.0, 0.075298, 28.3011, 140.0, 0.0, 93.0, 55.0, 54.0, 535.0, 1045.0, 6.0, 20.0, 135.0, 40.0, 453.0, 200.0, 0.041999, 21.7998, 125.0, 0.0, 109.0, 90.0, 81.0, 586.0, 964.0, 97.0, 82.0, 105.0, 43.0, 617.0, 163.0, 0.042698, 30.9014, 147.0, 1.0, 104.0, 63.0, 64.0, 560.0, 972.0, 23.0, 95.0, 76.0, 24.0, 462.0, 233.0, 0.049499, 25.5005, 126.0, 0.0, 118.0, 97.0, 97.0, 542.0, 990.0, 18.0, 21.0, 102.0, 35.0, 589.0, 166.0, 0.040799, 21.6997, 123.0, 0.0, 102.0, 97.0, 87.0, 526.0, 948.0, 113.0, 76.0, 124.0, 50.0, 572.0, 158.0, 0.0207, 37.4011, 150.0, 0.0, 100.0, 109.0, 98.0, 531.0, 964.0, 9.0, 24.0, 87.0, 38.0, 559.0, 153.0, 0.0069, 44.0004, 177.0, 1.0, 87.0, 58.0, 56.0, 638.0, 974.0, 24.0, 349.0, 76.0, 28.0, 382.0, 254.0, 0.045198, 31.6995, 133.0, 0.0, 104.0, 51.0, 47.0, 599.0, 1024.0, 7.0, 40.0, 99.0, 27.0, 425.0, 225.0, 0.053998, 16.6999, 149.0, 1.0, 88.0, 61.0, 54.0, 515.0, 953.0, 36.0, 165.0, 86.0, 35.0, 395.0, 251.0, 0.047099, 27.3004, 145.0, 1.0, 104.0, 82.0, 74.0, 560.0, 981.0, 96.0, 126.0, 88.0, 31.0, 488.0, 228.0, 0.038801, 29.3004, 148.0, 0.0, 122.0, 72.0, 66.0, 601.0, 998.0, 9.0, 19.0, 84.0, 20.0, 590.0, 144.0, 0.0251, 30.0001, 141.0, 0.0, 109.0, 56.0, 54.0, 523.0, 968.0, 4.0, 2.0, 107.0, 37.0, 489.0, 170.0, 0.088904, 12.1996, 162.0, 1.0, 99.0, 75.0, 70.0, 522.0, 996.0, 40.0, 208.0, 73.0, 27.0, 496.0, 224.0, 0.054902, 31.9989, 136.0, 0.0, 121.0, 95.0, 96.0, 574.0, 1012.0, 29.0, 36.0, 111.0, 37.0, 622.0, 162.0, 0.0281, 30.0001, 139.0, 1.0, 88.0, 46.0, 41.0, 480.0, 968.0, 19.0, 49.0, 135.0, 53.0, 457.0, 249.0, 0.056202, 32.5996, 126.0, 0.0, 104.0, 106.0, 97.0, 599.0, 989.0, 40.0, 24.0, 78.0, 25.0, 593.0, 171.0, 0.046598, 16.6999, 130.0, 0.0, 121.0, 90.0, 91.0, 623.0, 1049.0, 3.0, 22.0, 113.0, 40.0, 588.0, 160.0, 0.052802, 16.0997}
@(private = "file") _BT_HS_USCRIME_Y := [47]f64{6.673297967767654, 7.399398083331354, 6.359573868672378, 7.585281078639126, 7.1180162044653335, 6.525029657843462, 6.870053411798126, 7.349230824613334, 6.752270376141742, 6.558197802812269, 7.422971251049421, 6.744059186311348, 6.236369590203704, 6.498282149476434, 6.682108597449809, 6.852242569051878, 6.289715570908998, 6.834108738813838, 6.620073206530356, 7.110696122978827, 6.60934924316738, 6.0844994130751715, 7.103322062526113, 6.875232087276577, 6.259581464064923, 7.597396320212795, 5.834810737062605, 7.103322062526113, 6.949856455000773, 6.54534966033442, 5.921578419643816, 6.625392368007956, 6.977281341630747, 6.827629234502852, 6.481577129276431, 7.148345743900068, 6.7226297948554485, 6.338594078203183, 6.716594773520978, 7.048386408721883, 6.779921907472252, 6.295266001439646, 6.71295620067707, 6.937314081223682, 6.12029741895095, 6.230481447578482, 6.744059186311348}
@(private = "file") _BT_HS_USCRIME_PX := [3][34]f64{{6.885433937115946, -2.152190866211004, -1.5313298818872247, 0.9698737430793053, -1.3780797828655584, 0.0327883793828217, -0.8025090298509253, 1.2207331385541886, 1.4248472999856723, -1.1122097050663249, 1.8817835973632775, -0.9835701157212318, -1.7721548290599827, 1.0429573396108165, -1.4233351876837828, -1.3661986257157683, 1.3165833065746237, 0.35702493045093514, 1.6095710635525375, -0.07972622448088591, 1.316982715247889, 0.7584184331087428, 0.05190937934162559, 0.2892797739935755, 0.8144956921628955, -0.6550518848596191, -0.6395829422687577, -0.890710876438074, -1.0446409344622463, -2.230350834929384, 1.6074295039955917, -4.107156429464333, 1.6472148830790592, -1.159033838454547}, {6.727654948661724, -0.9089857197241483, 1.040741645419766, 0.8733281818311026, -1.8727847026853668, -0.9459750680278335, -0.8295595322462462, 0.5849230494418851, 1.5745567905739644, 0.7863949642862899, 0.7837777728691976, -0.2560089799924428, -0.38168027471183474, 0.06145805161136622, -0.9767948576173923, -1.206675551366129, 1.1139292673093155, 1.2313593337641304, -2.069159120558858, -1.090538416753322, 1.2270043638821597, -1.7989959013915815, -0.18937400811147992, 0.23190398236500845, 0.14975867266101114, -2.903904074076875, -0.7414588121937075, 1.9471850969339868, 0.40829604389004964, -1.1050595194400745, 0.5325097334115644, -4.176502817617667, 2.4727098394876794, -1.4693223105898914}, {6.883647811216407, -0.9500308158236606, 1.3821268471060295, -0.5313193838439618, 1.206331907711094, 0.834660337965967, -0.20038273894545286, 0.1239130419108169, -0.43528983029523816, 1.2624288043109895, 0.9937897280202621, 1.13387069588676, 1.4842190034693274, 1.4549498467032749, 1.1232023277094447, 1.2423794583403407, 1.3817852570486733, 0.6802364014655768, -0.6612188577307714, -1.8693125165852666, -0.9367942322419556, 0.9965262843362599, -0.4551532081455794, -0.7981791969637837, -1.0136091848092013, 0.5597883583972322, 0.0838567933387105, -1.1164976440296803, -0.6154404564555365, 0.9648953805044682, -0.2560263508421044, -3.1844944674119677, 1.3072464657197427, -1.7650605746088932}}
@(private = "file") _BT_HS_USCRIME_PN := [3][19]f64{{7.251247144058771, -0.004319602147426795, -0.030901228575897523, 0.002930458957318083, -0.00028959788799916536, 2.959048768705177e-05, -0.0002867187343952419, 0.00029512090194068973, 0.0003380441770510007, -0.00016517116910897756, 0.0003666941237590048, -0.0004155288559287894, -5.097667782335254e-05, 6.220746196233092e-05, -0.04551290031819635, -0.0065022400293535745, 0.3137892055374174, 0.01645449758917081, 2.2787053244704327}, {7.003554013881752, -0.0013903021958361892, 0.04697039730469399, 6.221739602939303e-05, -0.00013363220579899943, -0.0007281576829730696, -2.14347042625676e-05, 0.00010365321524413165, 0.00032911073565471604, 5.605725294807781e-05, 1.5036591682252116e-05, -9.113650118228886e-05, -0.0001748740288717416, 1.4622853097657352e-05, -0.08978864191782454, -0.0018300392853111624, 0.23008135606320465, 0.015352102899566912, 3.4430404051760855}, {7.139677266945741, -0.005103771450125128, 0.09686386936229195, -0.00041720325926546695, 0.00010653557386627752, 0.0001990619464883171, -0.00022818985967595142, 4.539006595163806e-05, -8.758162811511435e-05, 7.581760440405218e-05, 0.0016406992405826098, 0.0024839130000097933, 8.570536671758302e-05, 0.00033535312374413266, 2.20281366314679, 0.0023091026128564157, 0.17117641722636198, 0.04139916914092788, 1.9224938681233763}}
@(private = "file") _BT_HS_USCRIME_LP := [3]f64{-92.55703077420822, -106.81303324767573, -177.65359310542385}

// posterior means and sds of the natural parameters: importance sampling (fixed effects) and exact conditionals over the variance parameters (Gaussian hierarchical)
@(private = "file")
_BT_FITS := [?]_Bt_Fit{
	{model = 0, q = 8, mean = {2.915517044483184, -0.5705736348783031, 0.08412719516921066, -0.45538747973514154, 0.08284835368097428, 0.35080444349473716, 0.2910031376841511, 1.2122432910748222, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd = {0.23607214070141372, 0.1629807432866388, 0.1702684148256788, 0.24574499648850048, 0.2501844317221464, 0.25545618934005404, 0.1889378399403109, 0.1534630167650032, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, mean_se = {0.00031314249254411414, 0.00021543799836028338, 0.00022531063472087557, 0.00032539871215483924, 0.00033224456462319904, 0.0003393060114156595, 0.00025001901077211343, 0.00019563575713523566, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd_se = {0.00020537487777912947, 0.00013950531929278945, 0.0001460634022956976, 0.00021207982658040257, 0.00021687369040728998, 0.00022097060570344096, 0.000162068153649758, 0.00012328166200662824, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, // nb_quine, ESS 501652
	{model = 1, q = 4, mean = {0.29666104574968355, 0.04939079629183215, -0.05939006031847296, 3.5833796398691478, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd = {0.5572796088664905, 0.005957413721979889, 0.01488877495655917, 0.4519762271814086, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, mean_se = {0.0006195163634527261, 6.622569161020307e-06, 1.6554217244388848e-05, 0.0004978339787067614, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd_se = {0.0003872732902346324, 4.140298475029131e-06, 1.0345871088534507e-05, 0.00030836618410356976, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, // gamma_air, ESS 643304
	{model = 2, q = 6, mean = {-40.18592243169381, 0.7622939053632469, 1.1260434131541497, -0.14004249700865645, 3.1221898083095354, 19.03477646401755, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd = {11.957824533984141, 0.15301680312458832, 0.4271424034257637, 0.15746374935566915, 0.7172105344076488, 13.915393410135984, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, mean_se = {0.016755197901208302, 0.00022586329796820082, 0.0007406878444333249, 0.0002256731350230971, 0.0017729012214552984, 0.021298588248260315, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd_se = {0.013487792605586664, 0.00015268477752935063, 0.00045804234262764243, 0.00017418930270932028, 0.0018077424604558013, 0.011965534624329085, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, // t_stack, ESS 386177
	{model = 4, q = 6, mean = {-1.374331142872331, 1.2333201845539885, 3.435461382942575, 5.016241996369761, 2.488344183640233, 1.516153721033127, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd = {0.5194088371141063, 0.4340910862491032, 0.5850791935414226, 0.7168988266305342, 0.5238757125456153, 0.47456333989174976, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, mean_se = {0.0006756817561317603, 0.0005403855924984389, 0.0007281173742453617, 0.0008913119837134747, 0.0006498668006932225, 0.0005843618126978724, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd_se = {0.00048393377147886113, 0.00034020517889355286, 0.000459858110872944, 0.0005605288359361585, 0.0004154457840037913, 0.0003681856390900251, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, // ord_wine, ESS 534500
	{model = 6, q = 42, mean = {251.41166651125047, 10.45441091595001, 25.905235278819585, 26.516176310890334, 6.535530970959075, 0.0920433904314697, 2.62101090387895, 9.150856985980726, -39.74921795755392, -8.719698163658443, -38.20373920813897, -5.56634981836057, 22.864860216621132, -4.664590879973127, 21.55063774142585, -2.9394116468373492, 8.797087841791432, -0.2200041819559429, 16.399608864037017, -0.13795861562615644, -6.995381989706856, 1.046033954996498, -0.811490014951566, -10.662287555228296, 34.387767906174425, 8.72608728166262, -24.50614972129105, 1.0660951970913293, -12.430849513114522, 6.518886045957527, 4.3254346752915405, -2.9619392785916285, 20.490217116745594, 3.6110200800393404, 3.233250334453206, 0.8908018702376462, -24.732681434824972, 4.686101512070632, 0.7437444830965393, -0.9663687996978447, 12.058626732531303, 1.3387717891441855, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd = {7.374252677155458, 1.714718604543568, 1.561463500816771, 6.764113758198883, 1.5103843582354068, 0.298464355500828, 14.066369519964367, 2.8791268073563483, 14.362643669137105, 2.8856813941966806, 14.276501569849088, 2.864320591599067, 14.398844865895672, 2.9068405833353044, 14.070623942188334, 2.8505819451209673, 13.392765844951047, 2.7462762536271046, 13.582687421528854, 2.7726604710177627, 13.39554807831181, 2.747736412634328, 14.397427679506183, 2.939408589301327, 14.150342060162808, 2.861683076694481, 14.000441988624722, 2.8336889033416766, 14.169154050977033, 2.882940244681822, 13.46238520714571, 2.7611451462381726, 13.588938118988114, 2.77304005047029, 13.316434652362801, 2.7356965547909424, 14.517151467251562, 2.9248676207067006, 13.320923033636161, 2.7365908555110465, 13.412667117523862, 2.74829121482775, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, mean_se = {3.634124365837455e-05, 1.2659086868317478e-05, 0.003784057720144083, 0.016508760997263738, 0.003701306717296321, 0.000773617934168584, 0.011366687198908121, 0.0022248619678248613, 0.012988434717809447, 0.0022127451565150404, 0.012580474269860305, 0.002082078697219337, 0.013885582937211358, 0.002492439700460319, 0.01151997052971702, 0.0020366099428712815, 0.003758770639705942, 0.0006435466151008451, 0.006788235908019252, 0.0011553967785623137, 0.0038501003334081257, 0.000683901476584322, 0.013739476374820437, 0.00267005614054957, 0.011526840885945803, 0.0020161905109188816, 0.0109036395286111, 0.0018756927347452319, 0.012292532636008142, 0.0022956944570015634, 0.005127426893988514, 0.0009623830802452407, 0.0066500246213919804, 0.0011174362105924218, 0.0011120966658666929, 0.0002029422873979192, 0.014647257960005641, 0.002623545110970508, 0.0014565867496455136, 0.0002752690491728785, 0.004092952369348653, 0.0006804010785361148, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd_se = {0.0035007236526319744, 0.0008429947670662351, 0.0024011076345334037, 0.011912392070673045, 0.0028481816096573003, 0.00046981048574301566, 0.0043810341373723746, 0.0008522511501923156, 0.004781391756726972, 0.0008669119657244109, 0.004622915300662184, 0.0008417219643423785, 0.00480417689683426, 0.0008917942979031772, 0.004211580477237306, 0.0008098753545227764, 0.004133323053346595, 0.0008029669309722659, 0.0039817456244881, 0.0007856403962658667, 0.004130639279905133, 0.000801775719558012, 0.004942067031224768, 0.0009501775714669229, 0.00446272871281391, 0.0008405958406992835, 0.004127656259609152, 0.0007976247808325371, 0.004425142041474585, 0.0008522453608913081, 0.00407825171796036, 0.0007920704883278691, 0.004065106729276752, 0.0007971392034653416, 0.0042390160411921365, 0.0008148922682388065, 0.0050669425013366584, 0.0009280296163243737, 0.0042294156388525146, 0.000813104745020225, 0.004131323235260655, 0.0008041579874998203, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, // sleep, ESS 132219
	{model = 7, q = 34, mean = {22.97222222222206, 0.5557326265066768, 0.886798772379765, 0.8043273736020564, 0.8043273736020563, 0.18162231016821107, 0.3372985760266671, 0.0259460443097486, -0.4410827532656262, -1.3751403484164173, 0.8043273736020564, -0.7524352849825544, -0.7524352849825543, 0.9600036394605244, 0.4929748418851287, 1.427032437035878, 0.4929748418851287, 0.9600036394605244, 0.025946044309748603, -0.28540648740717045, -0.2854064874071705, -1.3751403484164173, 0.9600036394605244, -0.9081115508410095, -0.28540648740717045, -0.5967590191240726, -1.21946408255795, 2.198472458396524, 2.186694290929212, -1.0103081217581997, 1.9375772198106882, -0.0968788609903782, -0.013839837284209736, -3.0032446907061767, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd = {0.9421270198704317, 0.0370950944438476, 0.1475849828187822, 0.2831913609386497, 0.2831913609386497, 0.28260633123527334, 0.28268337800174187, 0.28257550664658965, 0.2827604037744626, 0.28437312561333045, 0.2831913609386497, 0.283114452414698, 0.2831144524146988, 0.2834526938319591, 0.282806609168205, 0.2845109335523105, 0.282806609168205, 0.2834526938319595, 0.28257550664658965, 0.28265256181537385, 0.2826525618153738, 0.28437312561333045, 0.2834526938319591, 0.283360486214226, 0.28265256181537396, 0.2829143924072105, 0.2839899749112259, 0.762948970915629, 0.9300286614634748, 0.9300190929463192, 0.9300260474919121, 0.930016519882884, 0.930016496491368, 0.9300394432882226, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, mean_se = {3.689846912816231e-15, 8.713344758829125e-05, 0.0003476223768231255, 4.347777209628787e-05, 4.3477772096287936e-05, 9.81756144110026e-06, 1.823261410489792e-05, 1.402508777303319e-06, 2.3842649214089046e-05, 7.433296519686683e-05, 4.34777720962879e-05, 4.067275454168262e-05, 4.067275454168266e-05, 5.1892824760083915e-05, 2.6647666768694586e-05, 7.713798275148005e-05, 2.6647666768694593e-05, 5.189282476008388e-05, 1.4025087773033226e-06, 1.5427596550291072e-05, 1.542759655029106e-05, 7.433296519686685e-05, 5.189282476008389e-05, 4.908780720547983e-05, 1.5427596550291072e-05, 3.225770187788785e-05, 6.591791253307177e-05, 0.0018469657212791793, 1.080614665965984e-05, 4.992713329795864e-06, 9.575066660488562e-06, 4.787533328054764e-07, 6.839333307992408e-08, 1.4841353323228638e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, sd_se = {0.0007927582018730414, 5.529307685705608e-05, 0.0002512961983546881, 5.617989902706041e-05, 5.6179899027060424e-05, 5.615580713500596e-05, 5.61555274386663e-05, 5.615621304721812e-05, 5.615629649518708e-05, 5.641112740173224e-05, 5.6179899027060424e-05, 5.617329094517808e-05, 5.61732909451779e-05, 5.621010426883062e-05, 5.615726060227101e-05, 5.645379129036159e-05, 5.615726060227101e-05, 5.6210104268830656e-05, 5.6156213047218135e-05, 5.6155513370366786e-05, 5.6155513370366806e-05, 5.641112740173225e-05, 5.621010426883065e-05, 5.6198081126441326e-05, 5.615551337036674e-05, 5.616097378826157e-05, 5.630963477404951e-05, 0.0019642365883400254, 0.0008053238726281734, 0.0008053304998605682, 0.0008053256829375343, 0.0008053322822402726, 0.0008053322984442415, 0.0008053164068411293, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, // penicillin, ESS 136948
}
// bayes_meta on the BCG trials, gamma(2, 0.5) prior on τ, N(0, 4²) on μ: 22-digit mpmath (B7 reference)
@(private = "file") _BT_META_Y := [13]f64{-0.8893113339202054, -1.5853886572014306, -1.348073148299693, -1.4415511900213054, -0.2175473222112957, -0.786115585818864, -1.6208982235983924, 0.011952333523841173, -0.4694176487381487, -1.3713448034727846, -0.33935882833839015, 0.4459134005713783, -0.017313948216879493}
@(private = "file") _BT_META_S := [13]f64{0.5706003548929507, 0.44111350171825825, 0.644490469571091, 0.14145681992130169, 0.2262966463950159, 0.08310005087789513, 0.4722470196542432, 0.06294107798423641, 0.2375588568402554, 0.27023100046632126, 0.11141011610962319, 0.7297299810204818, 0.26721650339001574}
@(private = "file") _BT_META_SUM := [3][5]f64{{0.6275089874319424, 0.17317713237879062, 0.6015525069617909, 0.3666349610289573, 1.0381865528493843}, {-0.714372975527973, 0.20273187423085104, -0.7117143253590609, -1.1248325891052253, -0.3178923993243931}, {-0.714372975527973, 0.6818050024134147, -0.7110604817978485, -2.089284876981333, 0.6443274922994516}}
@(private = "file") _BT_META_THETA := [13][2]f64{{-0.8051108568703057, 0.4245990037258406}, {-1.2741260952981108, 0.3750388706133848}, {-1.0109518990535362, 0.46104078350607786}, {-1.3990168213831726, 0.13950525194214808}, {-0.283152603239142, 0.21382209071325844}, {-0.7844650937372241, 0.08232352547106875}, {-1.2697961748103632, 0.3933659920721229}, {0.0031760930920966654, 0.0627576993840522}, {-0.5040813466169194, 0.2216778504573384}, {-1.2531503025515547, 0.25261884302847654}, {-0.35298538858876, 0.10973038359427244}, {-0.2337074195811323, 0.5000646696287112}, {-0.1385594728889012, 0.24956134422932988}}
@(private = "file") _BT_META_LOG := [3]f64{-17.09019494041869, 57.73198990273455, 2.330829925829717}
// odinfmt: enable
