package tests

import by "../wotan/bayes"
import pl "../wotan/plot"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Predictive checks, model weights and decisions in wotan/bayes on real
// data:
//
// - beta_compare and gamma_compare (cbpp's periods, the BCG and Salk
//   vaccine trials, Doll and Hill's British doctors) against 30-digit
//   quadrature (Evan Miller's closed form for the Salk trial's large
//   counts): P(B > A), including tails of 1e-10, and the expected losses.
// - p_direction and rope (HDI shares) on the Nile flows, against ArviZ's
//   hdi; rope_decision.
// - ppc_stat p-values on rolling windows of the Nile flows and cbpp's
//   incidence; loo_pit for a normal model of the Nile flows on lattice
//   draws against ArviZ's psislw and _loo_pit.
// - kfold with exact conjugate predictive densities (leave-one-out and
//   5-fold) of four linear models of Swiss fertility against 30-digit
//   references, and loo_model_weights: stacking against the KKT solution
//   over every support (two models get weight zero), pseudo-BMA exactly,
//   pseudo-BMA+ within Monte Carlo error; kfold_split and
//   kfold_split_grouped.
// - e_bfmi against ArviZ's bfmi; sampler_diagnostics flags the centred
//   eight schools model and passes the non-centred one.
// - bayes_glm_replicate and bayes_glm_predict on cbpp: replicated counts
//   against the Rao-Blackwellized expectations, new and shared new herds;
//   bayes_glm_prior against the priors' moments; loo_pit for counts.
// - sbc: uniform ranks for an exact conjugate posterior, rejected ranks
//   for a posterior that is too narrow.
// - bayesian_bootstrap_mean against Rubin's moments; the plots; invalid
//   input.
bayes_predictive_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: predictive checks, model weights, decisions ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	worst :: proc(w: ^f64, where_: ^string, got, want: f64, name: string, floor := 1e-300) {
		e := abs(got - want) / max(abs(want), floor)
		if math.is_nan(e) {e = math.inf_f64(1)}
		if e > w^ {w^, where_^ = e, name}
	}

	// 1. posterior comparisons against 30-digit quadrature
	{
		w, where_ := 0.0, ""
		for c in _BP_CMP {
			r: by.Posterior_Comparison
			ok: bool
			if c.beta {
				r, ok = by.beta_compare(st.Beta{c.a[0], c.a[1]}, st.Beta{c.b[0], c.b[1]})
			} else {
				r, ok = by.gamma_compare(st.Gamma{c.a[0], c.a[1]}, st.Gamma{c.b[0], c.b[1]})
			}
			if !ok {worst(&w, &where_, math.nan_f64(), 1, c.label); continue}
			worst(&w, &where_, r.prob_b_greater, c.p, fmt.tprintf("%s: P", c.label))
			worst(
				&w,
				&where_,
				1 - r.prob_b_greater,
				1 - c.p,
				fmt.tprintf("%s: 1 - P", c.label),
				1e-12,
			)
			worst(&w, &where_, r.loss_a, c.loss_a, fmt.tprintf("%s: loss A", c.label))
			worst(&w, &where_, r.loss_b, c.loss_b, fmt.tprintf("%s: loss B", c.label))
		}
		fmt.printfln("  comparisons: worst relative error %.2e (%s)", w, where_)
		expect(
			&passed,
			&total,
			w < 1e-10,
			"beta_compare / gamma_compare against 30-digit quadrature",
		)
	}

	// 2. p_direction and ROPE on the Nile flows minus 919
	{
		d := make([]f64, len(_BP_NILE))
		defer delete(d)
		for v, i in _BP_NILE {d[i] = v - 919}
		ok := by.p_direction(d) == _BP_PDIR
		for r in _BP_ROPE {
			share, rok := by.rope(d, r.lo, r.hi, r.prob)
			if !rok || share != r.share {
				fmt.printfln("  rope [%v, %v] %v: %v, want %v", r.lo, r.hi, r.prob, share, r.share)
				ok = false
			}
			dec, s2, dok := by.rope_decision(d, r.lo, r.hi, r.prob)
			want :=
				by.Rope_Decision.Reject if r.share == 0 else .Accept if r.share == 1 else .Undecided
			if !dok || dec != want || s2 != share {ok = false}
		}
		expect(&passed, &total, ok, "p_direction and rope against ArviZ's hdi on the Nile flows")
	}

	// 3. ppc_stat on rolling windows
	{
		n := 20
		rep := make([]f64, 80 * n)
		defer delete(rep)
		for s in 0 ..< 80 {copy(rep[s * n:(s + 1) * n], _BP_NILE[s + 1:s + 1 + n])}
		stats := [4]by.Ppc_Stat{by.ppc_mean, by.ppc_sd, by.ppc_min, by.ppc_max}
		ok := true
		w, where_ := 0.0, ""
		for f, k in stats {
			r, rok := by.ppc_stat(_BP_NILE[:n], rep, f)
			if !rok {ok = false; continue}
			worst(&w, &where_, r.observed, _BP_PPC[k][0], fmt.tprintf("stat %d", k))
			if r.p_value != _BP_PPC[k][1] || len(r.replicated) != 80 {ok = false}
			by.ppc_destroy(&r)
		}
		inc := make([]f64, len(_BP_CBPP))
		defer delete(inc)
		for r, i in _BP_CBPP {inc[i] = r[1]}
		zr := make([]f64, 28 * 28)
		defer delete(zr)
		for s in 0 ..< 28 {copy(zr[s * 28:(s + 1) * 28], inc[s + 1:s + 29])}
		rz, zok := by.ppc_stat(inc[:28], zr, by.ppc_zeros)
		ok = ok && zok && rz.observed == _BP_PPC[4][0] && rz.p_value == _BP_PPC[4][1]
		by.ppc_destroy(&rz)
		fmt.printfln("  ppc statistics: worst relative error %.2e (%s)", w, where_)
		expect(&passed, &total, ok && w < 1e-14, "ppc_stat p-values on the Nile flows and cbpp")
	}

	// 4. LOO-PIT of a normal model of the Nile flows on lattice draws
	{
		S, n := 1000, len(_BP_NILE)
		ll := make([]f64, S * n)
		rep := make([]f64, S * n)
		defer {delete(ll); delete(rep)}
		sd := _BP_PIT_SIGMA
		for s in 0 ..< S {
			theta :=
				_BP_PIT_MU +
				sd / math.sqrt(f64(n)) * st.normal_ppf(st.STANDARD_NORMAL, (f64(s) + 0.5) / f64(S))
			for i in 0 ..< n {
				ll[s * n + i] = st.normal_logpdf(st.Normal{theta, sd}, _BP_NILE[i])
				u := math.mod(0.5 + f64(s * n + i) * 0.6180339887498949, 1.0)
				rep[s * n + i] = theta + sd * st.normal_ppf(st.STANDARD_NORMAL, u)
			}
		}
		pit, ok := by.loo_pit(_BP_NILE[:], rep, ll)
		defer delete(pit)
		w, where_ := 0.0, ""
		for v, i in pit {worst(&w, &where_, v, _BP_PIT[i], fmt.tprintf("obs %d", i), 1)}
		fmt.printfln("  LOO-PIT: worst error %.2e (%s)", w, where_)
		expect(&passed, &total, ok && w < 1e-12, "loo_pit against ArviZ (psislw, _loo_pit)")
	}

	// 5. K-fold with exact predictive densities, and model weights
	{
		results: [2][4]by.Loo_Result
		ok := true
		w, where_ := 0.0, ""
		for scheme in 0 ..< 2 {
			N := len(_BP_SWISS)
			folds := make([]int, N)
			defer delete(folds)
			for i in 0 ..< N {folds[i] = i if scheme == 0 else i % 5}
			for m in 0 ..< 4 {
				cv := _Bp_Cv{_BP_MODELS[m].cols[:_BP_MODELS[m].k]}
				r, rok := by.kfold(folds, _bp_linear_fit, &cv)
				if !rok {ok = false; continue}
				results[scheme][m] = r
				pw := _BP_LOO_PW[m] if scheme == 0 else _BP_KF_PW[m]
				tot := _BP_LOO_TOT[m] if scheme == 0 else _BP_KF_TOT[m]
				for v, i in r.pointwise {worst(&w, &where_, v, pw[i], fmt.tprintf("scheme %d model %d obs %d", scheme, m, i))}
				worst(
					&w,
					&where_,
					r.elpd,
					tot[0],
					fmt.tprintf("scheme %d model %d elpd", scheme, m),
				)
				worst(&w, &where_, r.se, tot[1], fmt.tprintf("scheme %d model %d se", scheme, m))
				if !math.is_nan(r.p) {ok = false}
			}
		}
		fmt.printfln("  K-fold: worst relative error %.2e (%s)", w, where_)
		expect(
			&passed,
			&total,
			ok && w < 1e-12,
			"kfold: exact leave-one-out and 5-fold elpd of Swiss linear models",
		)

		ws, sok := by.loo_model_weights(results[0][:], .Stacking)
		wp, pok := by.loo_model_weights(results[0][:], .Pseudo_BMA)
		wb, bok := by.loo_model_weights(results[0][:], .Pseudo_BMA_Plus, 20000)
		es, ep, eb := 0.0, 0.0, 0.0
		for k in 0 ..< 4 {
			es = max(es, abs(ws[k] - _BP_STACK[k]))
			ep = max(ep, abs(wp[k] - _BP_PBMA[k]))
			eb = max(
				eb,
				abs(wb[k] - _BP_PBMA_PLUS[k]) /
				(_BP_PBMA_PLUS_SD[k] / math.sqrt(20000.0) + 1e-3 * _BP_PBMA_PLUS_SD[k]),
			)
		}
		fmt.printfln(
			"  stacking %.6f %.6f %.6f %.6f (error %.1e), pseudo-BMA error %.1e, pseudo-BMA+ %.2f Monte Carlo errors",
			ws[0],
			ws[1],
			ws[2],
			ws[3],
			es,
			ep,
			eb,
		)
		expect(
			&passed,
			&total,
			sok && es < 1e-10 && ws[0] == 0 && ws[3] == 0,
			"loo_model_weights: stacking at the KKT optimum",
		)
		expect(
			&passed,
			&total,
			pok && bok && ep < 1e-12 && eb < 5,
			"loo_model_weights: pseudo-BMA and pseudo-BMA+",
		)
		delete(ws)
		delete(wp)
		delete(wb)
		one, _ := by.loo_model_weights(results[0][1:2], .Stacking)
		expect(&passed, &total, len(one) == 1 && one[0] == 1, "loo_model_weights: one model")
		delete(one)
		for &row in results {for &r in row {by.loo_destroy(&r)}}

		// the splits
		f := by.kfold_split(47, 5)
		counts: [5]int
		for v in f {counts[v] += 1}
		sok2 := len(f) == 47
		for c in counts {sok2 = sok2 && (c == 9 || c == 10)}
		delete(f)
		groups := make([]int, len(_BP_CBPP))
		defer delete(groups)
		for r, i in _BP_CBPP {groups[i] = int(r[0])}
		g := by.kfold_split_grouped(groups, 4)
		herd_fold: [15]int
		for &h in herd_fold {h = -1}
		for v, i in g {
			if herd_fold[groups[i]] < 0 {herd_fold[groups[i]] = v}
			sok2 = sok2 && herd_fold[groups[i]] == v && v >= 0 && v < 4
		}
		delete(g)
		sok2 = sok2 && by.kfold_split(5, 6) == nil && by.kfold_split_grouped(groups, 16) == nil
		expect(
			&passed,
			&total,
			sok2,
			"kfold_split balanced, kfold_split_grouped keeps the herds together",
		)
	}

	// 6. E-BFMI and the sampler's warnings
	{
		ok := true
		for chains in ([2]int{2, 4}) {
			r := by.Sample_Result {
				sampler = .NUTS,
				chains  = chains,
				draws   = 100 / chains,
				energy  = _BP_NILE[:],
			}
			b := by.e_bfmi(r)
			want := _BP_BFMI2[:] if chains == 2 else _BP_BFMI4[:]
			for v, c in b {ok = ok && abs(v - want[c]) < 1e-13 * want[c]}
			ok = ok && len(b) == chains
			delete(b)
		}
		expect(&passed, &total, ok, "e_bfmi against ArviZ's bfmi")

		centred, cok := by.sample(
			_bp_schools_centred,
			nil,
			10,
			{has_gradient = true, target_accept = 0.95},
		)
		non, nok := by.sample(
			_bp_schools_noncentred,
			nil,
			10,
			{has_gradient = true, target_accept = 0.95},
		)
		dc := by.sampler_diagnostics(centred)
		dn := by.sampler_diagnostics(non)
		fmt.printfln(
			"  eight schools centred: %d divergences, %d at the depth limit, min E-BFMI %.2f; non-centred: %d, %d, %.2f",
			dc.divergences,
			dc.max_depth_hits,
			dc.min_e_bfmi,
			dn.divergences,
			dn.max_depth_hits,
			dn.min_e_bfmi,
		)
		expect(
			&passed,
			&total,
			cok && nok && !dc.ok && dc.divergences > 0 && dn.ok,
			"sampler_diagnostics: the centred eight schools model fails, the non-centred passes",
		)
		by.sample_result_destroy(&centred)
		by.sample_result_destroy(&non)
	}

	// 7. predictions of a binomial GLM with herd intercepts (cbpp)
	{
		n := len(_BP_CBPP)
		y := make([]f64, n)
		o: by.Bayes_Glm_Options
		o.groups = make([]int, n)
		o.trials = make([]f64, n)
		defer {delete(y); delete(o.groups); delete(o.trials)}
		for r, i in _BP_CBPP {o.groups[i], y[i], o.trials[i] = int(r[0]), r[1], r[2]}
		fit, ok := by.bayes_glm(nil, y, 0, .Binomial, o)
		if !ok {
			expect(&passed, &total, false, "bayes_glm on cbpp")
		} else {
			defer by.bayes_glm_destroy(&fit)
			S := fit.sample.chains * fit.sample.draws
			rep := by.bayes_glm_replicate(fit)
			defer delete(rep)
			// the replicated counts' means against E[trials p] over the draws
			zmax := 0.0
			for i in 0 ..< n {
				g := o.groups[i]
				m, e, v := 0.0, 0.0, 0.0
				for s in 0 ..< S {
					d := fit.draws[s * fit.q:(s + 1) * fit.q]
					p := 1 / (1 + math.exp(-(d[0] + d[fit.u_index + g])))
					m += rep[s * n + i]
					e += o.trials[i] * p
					v += o.trials[i] * p * (1 - p)
				}
				zmax = max(zmax, abs(m - e) / math.sqrt(v))
			}
			integral := true
			for v, k in rep {integral = integral && v == math.round(v) && v >= 0 && v <= o.trials[k % n]}
			fmt.printfln(
				"  replicated cbpp counts: largest deviation from the expectation %.2f binomial standard errors",
				zmax,
			)
			expect(
				&passed,
				&total,
				integral && zmax < 4.5,
				"bayes_glm_replicate against the Rao-Blackwellized expectations",
			)

			// new herds: each row its own (-1), or two rows sharing herd G
			m := 2
			tr := []f64{20, 20}
			own, ok1 := by.bayes_glm_predict(fit, nil, {groups = []int{-1, -1}, trials = tr})
			shared, ok2 := by.bayes_glm_predict(fit, nil, {groups = []int{15, 15}, trials = tr})
			defer {delete(own); delete(shared)}
			corr :: proc(a: []f64, m: int) -> f64 {
				S := len(a) / m
				mx, my, sxy, sxx, syy := 0.0, 0.0, 0.0, 0.0, 0.0
				for s in 0 ..< S {mx += a[s * m]; my += a[s * m + 1]}
				mx /= f64(S); my /= f64(S)
				for s in 0 ..< S {
					dx, dy := a[s * m] - mx, a[s * m + 1] - my
					sxy += dx * dy; sxx += dx * dx; syy += dy * dy
				}
				return sxy / math.sqrt(sxx * syy)
			}
			c_own, c_shared := corr(own, m), corr(shared, m)
			pm := by.bayes_glm_mean(fit, nil, -1)
			defer delete(pm)
			ep, vp, mo := 0.0, 0.0, 0.0
			for v in pm {ep += v}
			ep /= f64(S)
			for v in pm {vp += (v - ep) * (v - ep)}
			vp /= f64(S - 1)
			for v in own {mo += v}
			mo /= f64(len(own))
			se := math.sqrt(
				20 * 20 * vp / f64(S) +
				20 * ep * (1 - ep) / f64(len(own)) +
				20 * 20 * vp / f64(len(own)),
			)
			fmt.printfln(
				"  new herd of 20: mean %.3f, expected %.3f (se %.3f); correlation of two rows: own herds %.3f, shared herd %.3f",
				mo,
				20 * ep,
				se,
				c_own,
				c_shared,
			)
			expect(
				&passed,
				&total,
				ok1 &&
				ok2 &&
				len(own) == S * m &&
				abs(mo - 20 * ep) < 5 * se &&
				c_shared > c_own + 0.1,
				"bayes_glm_predict for new and shared new herds",
			)

			// LOO-PIT for counts: randomized within the jump of the predictive CDF
			p1, pok1 := by.loo_pit(y, rep, fit.log_lik, nil, true)
			p2, pok2 := by.loo_pit(y, rep, fit.log_lik, nil, false)
			defer {delete(p1); delete(p2)}
			pit_ok := pok1 && pok2
			for v, i in p1 {pit_ok = pit_ok && v >= 0 && v <= p2[i] + 1e-15}
			expect(&passed, &total, pit_ok, "loo_pit: the randomized transform for counts")

			// the plots
			pl_ok := pl.trace_png(
				fit.draws,
				fit.sample.chains,
				fit.sample.draws,
				fit.q,
				fit.tau_index,
				"plots/bayes_trace.png",
			)
			pl_ok =
				pl_ok &&
				pl.rank_png(
					fit.draws,
					fit.sample.chains,
					fit.sample.draws,
					fit.q,
					fit.tau_index,
					"plots/bayes_rank.png",
				)
			props := make([]f64, len(rep))
			defer delete(props)
			yp := make([]f64, n)
			defer delete(yp)
			for v, k in rep {props[k] = v / o.trials[k % n]}
			for v, i in y {yp[i] = v / o.trials[i]}
			pl_ok = pl_ok && pl.ppc_density_png(yp, props, "plots/bayes_ppc_density.png")
			r, rok := by.ppc_stat(y, rep, by.ppc_zeros)
			pl_ok =
				pl_ok &&
				rok &&
				pl.ppc_stat_png(r.replicated, r.observed, "plots/bayes_ppc_zeros.png")
			by.ppc_destroy(&r)
			pl_ok =
				pl_ok &&
				!pl.trace_png(fit.draws, 4, 1000, fit.q, fit.q, "plots/x.png") &&
				!pl.ppc_density_png(yp, props[:7], "plots/x.png")
			expect(&passed, &total, pl_ok, "trace_png, rank_png, ppc_density_png, ppc_stat_png")
		}

		// prior draws against the priors' moments: intercept N(0, 2.5²), τ exponential with mean 1
		pr, pok := by.bayes_glm_prior(nil, y, 0, .Binomial, o, 20000)
		if pok {
			defer by.bayes_glm_destroy(&pr)
			ma, va, mt := 0.0, 0.0, 0.0
			for s in 0 ..< 20000 {
				ma += pr.draws[s * pr.q]
				va += pr.draws[s * pr.q] * pr.draws[s * pr.q]
				mt += pr.draws[s * pr.q + pr.tau_index]
			}
			ma /= 20000; va = va / 20000 - ma * ma; mt /= 20000
			fmt.printfln(
				"  prior draws: intercept mean %.3f sd %.3f (0, 2.5), τ mean %.3f (1)",
				ma,
				math.sqrt(va),
				mt,
			)
			pok =
				abs(ma) < 5 * 2.5 / math.sqrt(20000.0) &&
				abs(math.sqrt(va) - 2.5) < 0.05 &&
				abs(mt - 1) < 5 / math.sqrt(20000.0)
			pp := by.bayes_glm_replicate(pr)
			for v, k in pp {pok = pok && v >= 0 && v <= o.trials[k % n]}
			delete(pp)
		}
		flat := o
		flat.prior_intercept = {
			kind = .Flat,
		}
		_, fok := by.bayes_glm_prior(nil, y, 0, .Binomial, flat, 100)
		improper := o
		improper.prior_tau = {
			kind = .Improper_Uniform,
		}
		_, iok := by.bayes_glm_prior(nil, y, 0, .Binomial, improper, 100)
		expect(
			&passed,
			&total,
			pok && !fok && !iok,
			"bayes_glm_prior: the priors' moments; improper priors refused",
		)
	}

	// 8. simulation-based calibration of a normal mean
	{
		Sbc_Normal :: struct {
			m0, s0, sigma: f64,
			shrink:        f64, // 1 = the exact posterior; < 1 too narrow
		}
		prior :: proc(theta: []f64, data: rawptr) {
			d := (^Sbc_Normal)(data)
			theta[0] = st.normal_random(st.Normal{d.m0, d.s0})
		}
		simulate :: proc(theta: []f64, y: []f64, data: rawptr) {
			d := (^Sbc_Normal)(data)
			for &v in y {v = st.normal_random(st.Normal{theta[0], d.sigma})}
		}
		posterior :: proc(y: []f64, data: rawptr, allocator: mem.Allocator) -> ([]f64, bool) {
			d := (^Sbc_Normal)(data)
			prec := 1 / (d.s0 * d.s0) + f64(len(y)) / (d.sigma * d.sigma)
			sy := 0.0
			for v in y {sy += v}
			mean := (d.m0 / (d.s0 * d.s0) + sy / (d.sigma * d.sigma)) / prec
			out := make([]f64, 99, allocator)
			for &v in out {v = st.normal_random(st.Normal{mean, d.shrink / math.sqrt(prec)})}
			return out, true
		}
		good := Sbc_Normal{1000, 200, 170, 1}
		bad := Sbc_Normal{1000, 200, 170, 0.5}
		model := by.Sbc_Model{1, 10, &good, prior, simulate, posterior}
		r1, ok1 := by.sbc(model, 1000)
		model.data = &bad
		r2, ok2 := by.sbc(model, 1000)
		fmt.printfln(
			"  SBC: exact posterior chi² %.1f (p %.3f), too narrow chi² %.1f (p %.1e), %d bins, ranks 0..%d",
			r1.chi_square[0],
			r1.p_value[0],
			r2.chi_square[0],
			r2.p_value[0],
			r1.bins,
			r1.max_rank,
		)
		expect(
			&passed,
			&total,
			ok1 &&
			ok2 &&
			r1.p_value[0] > 0.001 &&
			r2.p_value[0] < 1e-10 &&
			r1.max_rank == 99 &&
			r1.bins == 20,
			"sbc: uniform ranks for the exact posterior, not for a narrow one",
		)
		by.sbc_destroy(&r1)
		by.sbc_destroy(&r2)
	}

	// 9. the Bayesian bootstrap
	{
		B := 20000
		b := by.bayesian_bootstrap_mean(_BP_NILE[:], B)
		defer delete(b)
		n := f64(len(_BP_NILE))
		xm, ss := 0.0, 0.0
		for v in _BP_NILE {xm += v}
		xm /= n
		for v in _BP_NILE {ss += (v - xm) * (v - xm)}
		want_var := ss / (n * (n + 1))
		m, v := 0.0, 0.0
		for x in b {m += x}
		m /= f64(B)
		for x in b {v += (x - m) * (x - m)}
		v /= f64(B - 1)
		wts := by.bayesian_bootstrap_weights(100, 10)
		defer delete(wts)
		sums := true
		for s in 0 ..< 10 {
			t := 0.0
			for x in wts[s * 100:(s + 1) * 100] {t += x}
			sums = sums && abs(t - 1) < 1e-14
		}
		fmt.printfln(
			"  Bayesian bootstrap of the Nile mean: %.2f (x̄ %.2f), variance ratio %.4f",
			m,
			xm,
			v / want_var,
		)
		expect(
			&passed,
			&total,
			sums && abs(m - xm) < 5 * math.sqrt(want_var / f64(B)) && abs(v / want_var - 1) < 0.05,
			"bayesian_bootstrap_mean: Rubin's mean and variance",
		)
	}

	// 10. invalid input
	{
		ok := true
		_, c1 := by.beta_compare(st.Beta{0, 1}, st.Beta{1, 1})
		_, c2 := by.gamma_compare(st.Gamma{1, 1}, st.Gamma{1, math.inf_f64(1)})
		_, r1 := by.rope([]f64{1, 2}, 2, 1)
		_, r2 := by.rope(nil, 0, 1)
		_, r3 := by.rope([]f64{1, 2}, 0, 1, 0)
		_, p1 := by.ppc_stat([]f64{1, 2}, []f64{1, 2, 3}, by.ppc_mean)
		_, l1 := by.loo_pit([]f64{1, 2}, []f64{1, 2, 3, 4}, []f64{0, 0, 0})
		_, w1 := by.loo_model_weights(nil)
		_, k1 := by.kfold([]int{0, 0, 0}, _bp_linear_fit)
		_, s1 := by.sbc({}, 10)
		ok = !c1 && !c2 && !r1 && !r2 && !r3 && !p1 && !l1 && !w1 && !k1 && !s1
		ok = ok && math.is_nan(by.p_direction(nil)) && by.bayesian_bootstrap_mean(nil, 10) == nil
		d := by.sampler_diagnostics(by.Sample_Result{sampler = .Metropolis})
		ok = ok && d.ok && math.is_nan(d.min_e_bfmi)
		expect(&passed, &total, ok, "invalid input refused")
	}

	fmt.printf("Bayes predictive checks: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

// a linear model of Swiss fertility on some columns, for kfold: the exact
// leave-out predictive density (Student t, reference prior) of every test
// row, as two identical "draws"
@(private = "file")
_Bp_Cv :: struct {
	cols: []int,
}

@(private = "file")
_bp_linear_fit :: proc(
	train, test: []int,
	data: rawptr,
	allocator: mem.Allocator,
) -> (
	[]f64,
	bool,
) {
	cv := (^_Bp_Cv)(data)
	k := 1 + len(cv.cols)
	x := make([]f64, len(train) * k, context.temp_allocator)
	y := make([]f64, len(train), context.temp_allocator)
	for t, r in train {
		x[r * k] = 1
		for c, j in cv.cols {x[r * k + 1 + j] = _BP_SWISS[t][c]}
		y[r] = _BP_SWISS[t][0]
	}
	post, ok := by.linear_posterior(x, y, k, {}, context.temp_allocator)
	if !ok {return nil, false}
	out := make([]f64, 2 * len(test), allocator)
	xn := make([]f64, k, context.temp_allocator)
	for t, i in test {
		xn[0] = 1
		for c, j in cv.cols {xn[1 + j] = _BP_SWISS[t][c]}
		l := st.scaled_t_logpdf(by.linear_predictive(post, xn), _BP_SWISS[t][0])
		out[i], out[len(test) + i] = l, l
	}
	return out, true
}

// the eight schools with μ ~ N(0, 5²), τ ~ half-Cauchy(0, 5), sampled as
// (μ, log τ, θ) (centred) or (μ, log τ, z) with θ = μ + τ z (non-centred)
@(private = "file")
_bp_schools :: proc(x, grad: []f64, centred: bool) -> f64 {
	Y := [8]f64{28, 8, -3, 7, -1, 1, 18, 12}
	SE := [8]f64{15, 10, 16, 11, 9, 11, 10, 18}
	mu, lt := x[0], x[1]
	tau := math.exp(lt)
	lp := -0.5 * mu * mu / 25 + lt - math.ln(1 + tau * tau / 25)
	gmu := -mu / 25
	glt := 1 - 2 * (tau * tau / 25) / (1 + tau * tau / 25)
	for j in 0 ..< 8 {
		if centred {
			th := x[2 + j]
			lp +=
				-0.5 * (th - mu) * (th - mu) / (tau * tau) -
				lt -
				0.5 * (Y[j] - th) * (Y[j] - th) / (SE[j] * SE[j])
			gmu += (th - mu) / (tau * tau)
			glt += (th - mu) * (th - mu) / (tau * tau) - 1
			if grad != nil {grad[2 + j] = -(th - mu) / (tau * tau) + (Y[j] - th) / (SE[j] * SE[j])}
		} else {
			z := x[2 + j]
			th := mu + tau * z
			r := (Y[j] - th) / (SE[j] * SE[j])
			lp += -0.5 * z * z - 0.5 * (Y[j] - th) * (Y[j] - th) / (SE[j] * SE[j])
			gmu += r
			glt += r * tau * z
			if grad != nil {grad[2 + j] = -z + r * tau}
		}
	}
	if grad != nil {grad[0], grad[1] = gmu, glt}
	return lp
}

@(private = "file")
_bp_schools_centred :: proc(x, grad: []f64, _: rawptr) -> f64 {return _bp_schools(x, grad, true)}

@(private = "file")
_bp_schools_noncentred :: proc(x, grad: []f64, _: rawptr) -> f64 {return _bp_schools(
		x,
		grad,
		false,
	)}

@(private = "file")
_Bp_Cmp :: struct {
	label:             string,
	beta:              bool,
	a, b:              [2]f64,
	p, loss_a, loss_b: f64,
}

@(private = "file")
_Bp_Rope :: struct {
	lo, hi, prob, share: f64,
}

@(private = "file")
_Bp_Model :: struct {
	cols: [5]int,
	k:    int,
}

// odinfmt: disable
// R's swiss: fertility, agriculture, examination, education, Catholic, infant mortality
@(private = "file")
_BP_SWISS := [47][6]f64{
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
// lme4's cbpp: herd (0-14), incidence, size, period
@(private = "file")
_BP_CBPP := [56][4]f64{
	{0.0, 2.0, 14.0, 1.0},
	{0.0, 3.0, 12.0, 2.0},
	{0.0, 4.0, 9.0, 3.0},
	{0.0, 0.0, 5.0, 4.0},
	{1.0, 3.0, 22.0, 1.0},
	{1.0, 1.0, 18.0, 2.0},
	{1.0, 1.0, 21.0, 3.0},
	{2.0, 8.0, 22.0, 1.0},
	{2.0, 2.0, 16.0, 2.0},
	{2.0, 0.0, 16.0, 3.0},
	{2.0, 2.0, 20.0, 4.0},
	{3.0, 2.0, 10.0, 1.0},
	{3.0, 0.0, 10.0, 2.0},
	{3.0, 2.0, 9.0, 3.0},
	{3.0, 0.0, 6.0, 4.0},
	{4.0, 5.0, 18.0, 1.0},
	{4.0, 0.0, 25.0, 2.0},
	{4.0, 0.0, 24.0, 3.0},
	{4.0, 1.0, 4.0, 4.0},
	{5.0, 3.0, 17.0, 1.0},
	{5.0, 0.0, 17.0, 2.0},
	{5.0, 0.0, 18.0, 3.0},
	{5.0, 1.0, 20.0, 4.0},
	{6.0, 8.0, 16.0, 1.0},
	{6.0, 1.0, 10.0, 2.0},
	{6.0, 3.0, 9.0, 3.0},
	{6.0, 0.0, 5.0, 4.0},
	{7.0, 12.0, 34.0, 1.0},
	{8.0, 2.0, 9.0, 1.0},
	{8.0, 0.0, 6.0, 2.0},
	{8.0, 0.0, 8.0, 3.0},
	{8.0, 0.0, 6.0, 4.0},
	{9.0, 1.0, 22.0, 1.0},
	{9.0, 1.0, 22.0, 2.0},
	{9.0, 0.0, 18.0, 3.0},
	{9.0, 2.0, 22.0, 4.0},
	{10.0, 0.0, 25.0, 1.0},
	{10.0, 5.0, 27.0, 2.0},
	{10.0, 3.0, 22.0, 3.0},
	{10.0, 1.0, 22.0, 4.0},
	{11.0, 2.0, 10.0, 1.0},
	{11.0, 1.0, 8.0, 2.0},
	{11.0, 0.0, 6.0, 3.0},
	{11.0, 0.0, 5.0, 4.0},
	{12.0, 1.0, 21.0, 1.0},
	{12.0, 2.0, 24.0, 2.0},
	{12.0, 0.0, 19.0, 3.0},
	{12.0, 0.0, 23.0, 4.0},
	{13.0, 11.0, 19.0, 1.0},
	{13.0, 0.0, 2.0, 2.0},
	{13.0, 0.0, 3.0, 3.0},
	{13.0, 0.0, 2.0, 4.0},
	{14.0, 1.0, 19.0, 1.0},
	{14.0, 1.0, 15.0, 2.0},
	{14.0, 1.0, 15.0, 3.0},
	{14.0, 0.0, 15.0, 4.0},
}
// the Nile's annual flow at Aswan, 1871-1970
@(private = "file")
_BP_NILE := [100]f64{1120.0, 1160.0, 963.0, 1210.0, 1160.0, 1160.0, 813.0, 1230.0, 1370.0, 1140.0, 995.0, 935.0, 1110.0, 994.0, 1020.0, 960.0, 1180.0, 799.0, 958.0, 1140.0, 1100.0, 1210.0, 1150.0, 1250.0, 1260.0, 1220.0, 1030.0, 1100.0, 774.0, 840.0, 874.0, 694.0, 940.0, 833.0, 701.0, 916.0, 692.0, 1020.0, 1050.0, 969.0, 831.0, 726.0, 456.0, 824.0, 702.0, 1120.0, 1100.0, 832.0, 764.0, 821.0, 768.0, 845.0, 864.0, 862.0, 698.0, 845.0, 744.0, 796.0, 1040.0, 759.0, 781.0, 865.0, 845.0, 944.0, 984.0, 897.0, 822.0, 1010.0, 771.0, 676.0, 649.0, 846.0, 812.0, 742.0, 801.0, 1040.0, 860.0, 874.0, 848.0, 890.0, 744.0, 749.0, 838.0, 1050.0, 918.0, 986.0, 797.0, 923.0, 975.0, 815.0, 1020.0, 906.0, 901.0, 1170.0, 912.0, 746.0, 919.0, 718.0, 714.0, 740.0}
// P(B > A) and the expected losses: 30-digit quadrature (Miller's closed form for Salk)
@(private = "file")
_BP_CMP := [?]_Bp_Cmp{
	{label = "cbpp period 1 vs 2, uniform priors", beta = true, a = {62.0, 218.0}, b = {18.0, 196.0}, p = 9.993627623814457e-06, loss_a = 7.393082288147286e-08, loss_b = 0.13731649582668404},
	{label = "cbpp period 1 vs 4, uniform priors", beta = true, a = {62.0, 218.0}, b = {8.0, 149.0}, p = 1.8171647461394204e-07, loss_a = 1.3253515561134302e-09, loss_b = 0.17047315874118413},
	{label = "cbpp period 2 vs 3, uniform priors", beta = true, a = {18.0, 196.0}, b = {15.0, 184.0}, p = 0.3687789842504179, loss_a = 0.006764300168083693, loss_b = 0.01549956527868342},
	{label = "BCG Aronson vaccinated 4/123 vs control 11/139, Jeffreys", beta = true, a = {4.5, 119.5}, b = {11.5, 128.5}, p = 0.9497853967039044, loss_a = 0.04648482830126556, loss_b = 0.0006322937390535801},
	{label = "Salk 1954 placebo 142/201229 vs vaccine 57/200745, uniform", beta = true, a = {143.0, 201088.0}, b = {58.0, 200689.0}, p = 5.666939773239968e-10, loss_a = 6.351690359648148e-15, loss_b = 0.00042170521587186214},
	{label = "cbpp herd 1: period 1 (2/14) vs period 4 (0/5), Jeffreys", beta = true, a = {2.5, 12.5}, b = {0.5, 5.5}, p = 0.21755307664671347, loss_a = 0.024161642557671226, loss_b = 0.10749497589100455},
	{label = "British doctors deaths per person-year: non-smokers vs smokers, Jeffreys", beta = false, a = {101.5, 2.5497195308516064e-05}, b = {630.5, 7.030025237790604e-06}, p = 0.999999963573739, loss_a = 0.0018444655910543962, loss_b = 2.441800938742367e-12},
	{label = "British doctors aged 35-44: non-smokers vs smokers, Jeffreys", beta = false, a = {2.5, 5.321979776476849e-05}, b = {32.5, 1.9081420420936135e-05}, p = 0.9989307648106167, loss_a = 0.0004871627746263584, loss_b = 6.610535785526111e-08},
	{label = "equal rates, different exposures", beta = false, a = {3.0, 2.0}, b = {30.0, 0.2}, p = 0.5661600427779342, loss_a = 1.4095062365642665, loss_b = 1.409506236564266},
}
_BP_PDIR :: 0.56
@(private = "file")
_BP_ROPE := [?]_Bp_Rope{{-50.0, 50.0, 0.95, 0.1875}, {-50.0, 50.0, 1.0, 0.18}, {-400.0, 400.0, 0.95, 1.0}, {-1000.0, -500.0, 0.95, 0.0}, {0.0, 1000.0, 0.89, 0.4111111111111111}, {-100.0, 0.0, 0.5, 0.5294117647058824}}
// ppc_stat: observed value and p-value (mean, sd, min, max; zeros on cbpp)
@(private = "file")
_BP_PPC := [5][2]f64{
	{1070.85, 0.0875},
	{143.85565682308084, 0.475},
	{799.0, 0.1},
	{1370.0, 0.1},
	{0.32142857142857145, 1.0},
}
_BP_PIT_MU :: 919.35
_BP_PIT_SIGMA :: 169.22750063065095
// ArviZ loo_pit (psislw, _loo_pit)
@(private = "file")
_BP_PIT := [100]f64{0.8828473581337181, 0.9217466583671133, 0.6039524333861407, 0.955342812941818, 0.920770043454586, 0.9247695760548656, 0.26387207994333634, 0.9666400749782817, 0.996166956378923, 0.9063940480374861, 0.6747407568026521, 0.5393611586585999, 0.8700557015164189, 0.6735402088476174, 0.725086978713704, 0.5939969789053171, 0.9383807921565945, 0.2362519547396585, 0.5889889407747548, 0.907535342374237, 0.8575476910510291, 0.9593291807009967, 0.9147893403168269, 0.9750189772026354, 0.9777741603024279, 0.9619987956416243, 0.7450602856086945, 0.858608028978469, 0.19117374406885687, 0.3225144397706922, 0.3919499017387327, 0.0913840401905818, 0.5494492947345038, 0.30332198372809194, 0.09793401600995873, 0.4929127001941432, 0.08567654366514267, 0.7261059997560774, 0.7794326006181713, 0.6163778265225911, 0.30022129253768925, 0.12595543771266682, 0.002347871832845641, 0.28619441830819303, 0.09947063721509088, 0.8832330875353757, 0.8559075487876509, 0.30128142612287845, 0.1793367291282054, 0.2790474455264376, 0.1819401501509691, 0.3303201575374939, 0.3708125777688059, 0.36686834856106587, 0.09525722144212152, 0.33068736494164, 0.14969904893290023, 0.2300718535298827, 0.7632942863971792, 0.1714729103961543, 0.20643747067554802, 0.3725675712462099, 0.32922571336546985, 0.556623853935107, 0.6483931304425915, 0.4494922243261389, 0.2809515779556557, 0.7037203514640883, 0.18991228923779266, 0.07283507725878809, 0.05471926259904814, 0.33229943969355813, 0.26163727835096207, 0.14294208906586733, 0.24057769373724902, 0.7648959048728595, 0.3637923222384489, 0.3941041075894092, 0.33652223277442583, 0.42942410620151833, 0.14872524916352758, 0.1574486306062448, 0.3130959231633965, 0.7839749604767986, 0.49802432074458663, 0.6516289543589141, 0.2335025690237747, 0.5111087766421893, 0.6291900343531266, 0.2689588817731221, 0.7229484747595554, 0.4687189693912455, 0.45863706829516804, 0.9293657142815651, 0.4838618424705327, 0.1500954568299466, 0.4979137659243937, 0.1160522384146379, 0.1140642053374349, 0.1426461875399898}
@(private = "file")
_BP_MODELS := [4]_Bp_Model{{{1, 2, 3, 4, 5}, 5}, {{1, 3, 4, 5, 0}, 4}, {{3, 4, 0, 0, 0}, 2}, {{0, 0, 0, 0, 0}, 0}}
// exact leave-one-out log predictive densities (30 digits)
@(private = "file")
_BP_LOO_PW := [4][47]f64{
	{-3.346641029489235, -2.975951713107668, -3.506574648770673, -3.798459857869795, -4.528969618932492, -5.6395220986122965, -3.171849443449633, -4.3172344558651226, -2.9601507151103443, -3.0881359874714076, -3.1132539014325027, -3.2180748441128415, -2.9532493814502447, -3.053455213039837, -3.1224335773389504, -3.2399788731212427, -2.942406189344774, -2.960875326054622, -3.309790102281471, -2.9950734033939383, -3.0596031350391435, -4.196998301306138, -3.1943240871519123, -3.4542451147625304, -2.9715791121568644, -3.0048719819642455, -3.009533573235945, -2.970358926428552, -3.2330292638502454, -3.4617192665932444, -3.008616427833176, -3.5811368864629527, -2.9812191732594786, -3.3198915774464877, -3.104570623284929, -3.6667856657980034, -5.76980331455193, -3.6826973107947762, -3.1857319316976387, -3.5352769710980776, -3.140490191675333, -4.489714683197532, -3.209881898581481, -3.3454915672029406, -3.2117613964566774, -4.1815874128791135, -5.647444681076793},
	{-3.531918320425669, -2.995395752709841, -3.696529323295125, -3.98879194602381, -4.792835096654335, -5.3185324153788205, -3.011915815223605, -3.997627333977813, -2.9494125772905373, -3.0438929920463758, -3.0097490162065554, -3.155455943792146, -2.960540675250739, -3.055768077785854, -3.2378932813242205, -3.377435325469717, -2.9436703743179997, -2.9631535423164133, -3.1682002945909713, -2.978410137468415, -2.993570230743106, -4.086446863049755, -3.2699379344627024, -3.5568884808230745, -2.960253209192889, -3.0374151694578524, -3.031644269574221, -2.9540436105546846, -3.2799681803223715, -3.338762436526545, -2.9966598175679477, -3.5636786792801294, -2.9786589747794516, -3.440909694490539, -3.091955250185809, -3.6507492901715457, -6.0382025199364, -3.6388061036105634, -3.0422488658272298, -3.7752659319715898, -3.1412368161098714, -4.050280636749127, -3.3008250775848693, -3.5021381636322224, -3.2127311343199527, -3.6404157851510632, -5.400741576026142},
	{-4.621505247685896, -3.3981319662061606, -4.164189622894365, -4.396007853913987, -4.544919246220032, -3.1362337094712496, -3.2564214236444102, -4.541517341454304, -3.1494624865504455, -3.667949972596043, -3.4259648656841595, -3.0929974319529174, -3.111984998057579, -3.1726435957459174, -3.680729131494832, -3.4497133783301885, -3.1642212484418457, -3.1427965392261683, -3.2291842358535154, -3.1186530743554597, -3.0909653404554773, -3.496704999724726, -3.787534454243568, -4.281855300084061, -3.104276399010019, -3.317016925321479, -3.0878885381877073, -3.4059317166779626, -3.1430732335548672, -3.1526383916291287, -3.616026944194752, -4.068176462940037, -3.4150365500655364, -3.8533981447416576, -3.1787010989277515, -4.424351152932967, -3.7600692431797174, -3.2472047452583968, -3.25892379433231, -3.086021209647016, -3.4828809510444776, -4.649018804672543, -3.5966411986502638, -3.108736937041834, -3.411744466933696, -4.3259078254174, -4.979177173235227},
	{-3.797619717510662, -4.0155557285731, -5.1320157292938875, -4.270497524317201, -3.6180247884048966, -3.585257512841702, -4.0767682720983425, -5.11663742867515, -3.9577163155755137, -3.99868713236409, -4.4116435680688815, -3.5885452457316758, -3.504999710446001, -3.4762457617315183, -3.7007471472825344, -3.4821763244655197, -3.4790704233211396, -4.1494700161974745, -4.289855799797925, -3.5528853110454626, -3.5404361293873436, -3.5561594245977073, -4.066488721205083, -3.9974419591442487, -3.489106838218392, -3.524088582749729, -3.482352901962748, -3.7710756663449057, -3.925016238349775, -3.54345138806359, -3.5634145111607047, -3.4735741108880633, -3.6359748935565888, -3.4717095956052404, -3.7474642139472514, -3.5561594245977073, -5.086118785911662, -3.7414943569878454, -3.471512658385599, -3.534599529013476, -3.4922577775854036, -3.577165572031622, -3.6501248085152307, -3.49201428017503, -7.8213536585659975, -5.64633067194201, -6.002951251406739},
}
// exact 5-fold (fold i % 5)
@(private = "file")
_BP_KF_PW := [4][47]f64{
	{-3.2008724689642314, -2.865179237158385, -3.6359409288556517, -3.6977052052763413, -4.385578494885475, -5.049060475293591, -3.1755498849406276, -4.306163978966549, -3.001088902040096, -3.080195203041601, -3.007155354587498, -3.2249910875925254, -2.981882543252858, -3.0978886080397996, -3.1973063796001093, -3.1371697651171973, -2.8341577137747223, -2.9885698050362444, -3.257474518058645, -3.0437863908813214, -3.089560551334375, -4.271798382629622, -3.2224808094345843, -3.475365519228145, -3.025765010048689, -2.9736123886838914, -2.9198690634751516, -3.0207361463446762, -3.246191077962754, -3.3703204987583826, -3.0562942283515757, -3.363904273317506, -2.998237168864219, -3.3672331232383987, -3.1572250948919836, -3.8725648663650105, -5.333083386385236, -3.7718413375575164, -3.1410954473335213, -3.627077397427721, -3.1536789599490946, -4.048349818269115, -3.2128775181133085, -3.367824726742993, -3.3203334972838476, -4.21451681850464, -5.324196474480683},
	{-3.513592151868231, -2.8997874507067927, -3.860868884706842, -3.7584951168995895, -4.540818731722682, -4.725594960369235, -2.922070956369167, -4.113412401406857, -2.9807498221837245, -3.052199871606284, -2.9694408001946404, -3.1491181698432777, -2.9760844441956777, -3.0944272049534187, -3.228338913984689, -3.3737020938208118, -2.843272942240581, -2.985969669338129, -3.1746488814945435, -3.0252147998377974, -2.997562186676645, -4.041445563556677, -3.2791608065039615, -3.5589252021781697, -3.006612610845244, -3.018149055557352, -2.990622734426791, -2.994521949963083, -3.2712533946895297, -3.330368140681103, -3.031063556863277, -3.3214230960844398, -2.9940301015762243, -3.42463587801586, -3.1468005189326673, -3.8358467838635013, -5.865243568866426, -3.7403694643023684, -3.055083553191931, -3.764554727690298, -3.188719248950758, -3.5347966121029546, -3.304677473072291, -3.4540764331722795, -3.3131688563475126, -3.6703792739987535, -5.086134483518102},
	{-4.646306965742263, -3.375219449006752, -4.308832390462137, -4.234763642743493, -4.308170139384358, -3.1883664467302713, -3.2355359785228797, -4.6690337574477745, -3.148465284874842, -3.663426984911583, -3.2172303187211106, -3.0718717454138944, -3.113747408678321, -3.173221183296419, -3.6883801394812763, -3.3607723126415996, -3.1437858111378, -3.1173766925551547, -3.2389050551058873, -3.168157330890038, -3.0387466674717323, -3.44941311080719, -3.7711102099482217, -4.151397918728704, -3.17095344930287, -3.3576468587201407, -3.0697426387182496, -3.416130629606765, -3.160051850881018, -3.2034775866232823, -3.7721244858109975, -3.9293061894062538, -3.231762583368335, -3.7777202495807582, -3.1993769759710875, -4.658880170485368, -3.6781168812765594, -3.35732471818276, -3.2489364682917707, -3.1282293694861343, -3.5099544614002096, -4.285383052436367, -3.5062848414320187, -3.127157991873195, -3.4088215276267246, -4.315848754841894, -4.519188357373729},
	{-3.811253222059688, -4.011346975723218, -5.157943335792186, -4.1805536177237395, -3.56150513780923, -3.6112693832953724, -4.071446857708549, -5.1437151573835544, -3.9139529538570064, -3.9223988451887206, -4.3616989312752334, -3.564586148138332, -3.4587704671280206, -3.5086859597515643, -3.718311200225685, -3.505322165528916, -3.462400457390405, -4.063090024947097, -4.2718288561342, -3.5492152202822425, -3.5561529378157792, -3.532810027807049, -3.984811110571024, -4.009216946138854, -3.4474097417003344, -3.5520019012763195, -3.466133543329441, -3.704325416601741, -3.9427707577014703, -3.537949247925302, -3.5902446490314777, -3.4537979222077477, -3.646175977176326, -3.5005344403747545, -3.6835833088876186, -3.5701486427433164, -5.010008552003056, -3.7645849380473106, -3.500597157719236, -3.5272812216307736, -3.5203715352441747, -3.553412325123847, -3.6622808197671155, -3.526525580597059, -7.343844314480085, -5.315496243647609, -5.727790689271238},
}
@(private = "file")
_BP_LOO_TOT := [4][2]f64{
	{-163.86044485603523, 4.886562234637497},
	{-163.15156294365062, 4.718435172838174},
	{-168.79512937188406, 3.6708130211242636},
	{-187.06425740804238, 5.64627736797224},
}
@(private = "file")
_BP_KF_TOT := [4][2]f64{
	{-162.1137505303401, 4.221179229377675},
	{-161.40743354337118, 4.184649252252711},
	{-167.51465703740018, 3.4268154794187495},
	{-185.47955486616303, 5.108621742987651},
}
// stacking weights: the KKT solution over every support
@(private = "file")
_BP_STACK := [4]f64{0.0, 0.8497166365953488, 0.1502833634046512, 0.0}
@(private = "file")
_BP_PBMA := [4]f64{0.3290652388354184, 0.6685678837940275, 0.002366877343012109, 2.7541922829477787e-11}
// pseudo-BMA+: 4000000 Bayesian bootstrap draws, and the per-draw sd
@(private = "file")
_BP_PBMA_PLUS := [4]f64{0.33127895887279807, 0.5774437942124417, 0.09127520552285191, 2.041391907489734e-06}
@(private = "file")
_BP_PBMA_PLUS_SD := [4]f64{0.2105940481173021, 0.24190793674373395, 0.2315310737083675, 0.00046764756729788875}
// ArviZ bfmi
@(private = "file")
_BP_BFMI2 := [2]f64{0.9994044186304264, 1.6018165751252567}
@(private = "file")
_BP_BFMI4 := [4]f64{1.7423833917497882, 1.3624378782017996, 1.7078518341219837, 1.5416460497699473}
// odinfmt: enable
