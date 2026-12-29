package tests

import by "../wotan/bayes"
import st "../wotan/stats"
import tn "../wotan/tensor"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// Log densities through the tensor package's automatic differentiation, and
// constrained parameters, in wotan/bayes:
//
// - the lp_* log densities (vectorized over rows, with broadcast scalars):
//   values against the stats package's densities, gradients from
//   tensor_backward against central differences, including log odds of
//   ±25 (softplus without cut-offs);
// - two bayes_glm models written as tensor models (Student t regression of
//   stackloss, Pastes with crossed group intercepts, gathered by gather and
//   by a one-hot product) reproduce bayes_glm_log_density and its hand-written gradient
//   at B10's reference points;
// - a multivariate normal model of three Swiss variables with LKJ
//   correlations against the stats densities;
// - every Constraint: values → x → values round trips, the log Jacobian
//   against a numerical log |det J|, params_gradient against central
//   differences, and tensor_constrain equal to params_constrain and
//   params_gradient;
// - NUTS through tensor_log_density on a product of distributions with
//   known moments, one per constraint: Dirichlet (Mendel's peas, a uniform
//   prior) on a simplex, ordered standard normals (order statistics), a
//   beta on an interval, ordered exponentials, LKJ(2) correlations in 3
//   dimensions, shifted exponentials above and below a bound; a Wishart(6,
//   I) matrix through its Bartlett factor with the hand-written
//   params_gradient;
// - bridge sampling of the Dirichlet-multinomial evidence of Mendel's peas
//   against its closed form; invalid input.
bayes_autodiff_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Bayes: log densities by tensor autodiff, constrained parameters ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// 1. the log densities
	{
		wg, wv := 0.0, 0.0
		where_g, where_v := "", ""
		for c in 0 ..< _BA_N_CASES {
			for trial in 0 ..< 4 {
				x: [4]f64
				_ba_point(c, trial, x[:])
				n := _ba_arity(c)
				prob := by.Tensor_Problem {
					model = _ba_case_model,
					data  = rawptr(uintptr(c)),
				}
				g: [4]f64
				v := by.tensor_log_density(x[:n], g[:n], &prob)
				want := _ba_case_want(c, x[:n])
				e := abs(v - want) / max(1, abs(want))
				if !(e <= wv) {wv, where_v = e, fmt.tprintf("case %d", c)}
				for j in 0 ..< n {
					h := 1e-6 * max(1, abs(x[j]))
					xp, xm := x, x
					xp[j] += h
					xm[j] -= h
					fd :=
						(by.tensor_log_density(xp[:n], nil, &prob) -
							by.tensor_log_density(xm[:n], nil, &prob)) /
						(2 * h)
					eg := abs(fd - g[j]) / max(1, abs(g[j]))
					if !(eg <=
						   wg) {wg, where_g = eg, fmt.tprintf("case %d trial %d input %d", c, trial, j)}
				}
			}
		}
		fmt.printfln(
			"  %d log densities: values against stats, worst %.1e (%s); gradients against central differences, worst %.1e (%s)",
			_BA_N_CASES,
			wv,
			where_v,
			wg,
			where_g,
		)
		expect(
			&passed,
			&total,
			wg < 1e-7 && wv < 1e-13,
			"lp_* log densities: values and tensor_backward gradients",
		)
	}

	// 2. bayes_glm models written as tensor models
	{
		wv, wg := 0.0, 0.0
		for which in 0 ..< 2 {
			m: by.Bayes_Glm_Model
			ok: bool
			model: by.Tensor_Model
			if which == 0 {
				m, ok = by.bayes_glm_model(_BA_STACK_X[:], _BA_STACK_Y[:], 3, .Student_T)
				model = _ba_t_model
			} else {
				o := by.Bayes_Glm_Options {
					terms = []by.Glm_Group_Term {
						{groups = _BA_PASTES_G0[:]},
						{groups = _BA_PASTES_G1[:]},
					},
				}
				m, ok = by.bayes_glm_model(nil, _BA_PASTES_Y[:], 0, .Gaussian, o)
				model = _ba_pastes_model
			}
			if !ok {wv = math.inf_f64(1); continue}
			defer by.bayes_glm_model_destroy(&m)
			prob := by.Tensor_Problem {
				model = model,
				data  = &m,
			}
			g1 := make([]f64, m.dim)
			g2 := make([]f64, m.dim)
			defer {delete(g1); delete(g2)}
			for k in 0 ..< 3 {
				x := _BA_STACK_PX[k][:] if which == 0 else _BA_PASTES_PX[k][:]
				a := by.bayes_glm_log_density(x, g1, &m)
				b := by.tensor_log_density(x, g2, &prob)
				wv = max(wv, abs(a - b) / max(1, abs(a)))
				for j in 0 ..< m.dim {wg = max(wg, abs(g1[j] - g2[j]) / max(1, abs(g1[j])))}
			}
		}
		fmt.printfln(
			"  Student t regression and crossed intercepts as tensor models: value %.1e, gradient %.1e from the hand-written ones",
			wv,
			wg,
		)
		expect(
			&passed,
			&total,
			wv < 1e-13 && wg < 1e-12,
			"tensor_log_density reproduces bayes_glm_log_density and its gradient",
		)
	}

	// 2b. Swiss fertility, education and Catholic shares with LKJ(2)
	// correlations, against the stats densities
	{
		sl, _ := by.param_layout(
			[]by.Param {
				{name = "mu", size = 3},
				{name = "tau", constraint = .Positive, size = 3},
				{name = "L", constraint = .Cholesky_Corr, size = 3},
			},
		)
		defer by.param_layout_destroy(&sl)
		prob := by.Tensor_Problem {
			model  = _ba_swiss,
			data   = &sl,
			layout = &sl,
		}
		x := make([]f64, sl.dim)
		g := make([]f64, sl.dim)
		v := make([]f64, sl.n_values)
		defer {delete(x); delete(g); delete(v)}
		wv, wg := 0.0, 0.0
		for trial in 0 ..< 3 {
			vals := []f64 {
				60 + 10 * rand.float64(),
				10 + 5 * rand.float64(),
				40 + 10 * rand.float64(),
				12,
				10,
				40,
				1,
				0,
				0,
				0,
				1,
				0,
				0,
				0,
				1,
			}
			by.params_unconstrain(sl, vals, x)
			for k in 6 ..< 9 {x[k] = rand.float64() - 0.5}
			for k in 3 ..< 6 {x[k] += 0.3 * (rand.float64() - 0.5)}
			lp := by.tensor_log_density(x, g, &prob)
			lj := by.params_constrain(sl, x, v)
			want := lj + by.lkj_cholesky_log_density(v[6:15], 3, 2)
			cov: [9]f64
			for i in 0 ..< 3 {
				want +=
					st.normal_logpdf(st.Normal{50, 50}, v[i]) +
					math.LN2 +
					st.cauchy_logpdf(st.Cauchy{0, 25}, v[3 + i])
				for j in 0 ..< 3 {
					r := 0.0
					for c in 0 ..= min(i, j) {r += v[6 + i * 3 + c] * v[6 + j * 3 + c]}
					cov[i * 3 + j] = v[3 + i] * v[3 + j] * r
				}
			}
			for i in 0 ..< 47 {want += st.mv_normal_logpdf(st.Mv_Normal{v[0:3], cov[:]}, _BA_SWISS3[i * 3:(i + 1) * 3])}
			wv = max(wv, abs(lp - want) / abs(want))
			for j in 0 ..< sl.dim {
				h := 1e-6 * max(1, abs(x[j]))
				keep := x[j]
				x[j] = keep + h
				a := by.tensor_log_density(x, nil, &prob)
				x[j] = keep - h
				b := by.tensor_log_density(x, nil, &prob)
				x[j] = keep
				wg = max(wg, abs((a - b) / (2 * h) - g[j]) / max(1, abs(g[j])))
			}
			_ = trial
		}
		fmt.printfln(
			"  multivariate normal with LKJ correlations (Swiss): value %.1e from the stats densities, gradient %.1e from central differences",
			wv,
			wg,
		)
		expect(
			&passed,
			&total,
			wv < 1e-12 && wg < 1e-6,
			"lp_multi_normal_cholesky and lp_lkj_cholesky: value and gradient",
		)
	}

	// 3. the transforms: round trips, log Jacobians, gradients
	layout, lok := by.param_layout(_ba_params())
	defer by.param_layout_destroy(&layout)
	{
		ok := lok
		wr, wj, wgr := 0.0, 0.0, 0.0
		where_j := ""
		x := make([]f64, layout.dim)
		x2 := make([]f64, layout.dim)
		v := make([]f64, layout.n_values)
		dv := make([]f64, layout.n_values)
		grad := make([]f64, layout.dim)
		defer {delete(x); delete(x2); delete(v); delete(dv); delete(grad)}
		for trial in 0 ..< 5 {
			for &a in x {a = rand.float64() * 2 - 1}
			lj := by.params_constrain(layout, x, v)
			ok = ok && by.params_unconstrain(layout, v, x2)
			for a, i in x {wr = max(wr, abs(a - x2[i]))}
			// per slot: the log |det| of the Jacobian of x → the free values, numerically
			for s in layout.slots {
				free := _ba_free_values(s)
				defer delete(free)
				n := s.n_free
				J := make([]f64, n * n)
				defer delete(J)
				vp := make([]f64, layout.n_values)
				vm := make([]f64, layout.n_values)
				defer {delete(vp); delete(vm)}
				for q in 0 ..< n {
					h := 1e-6
					keep := x[s.first + q]
					x[s.first + q] = keep + h
					by.params_constrain(layout, x, vp)
					x[s.first + q] = keep - h
					by.params_constrain(layout, x, vm)
					x[s.first + q] = keep
					for f, r in free {J[r * n + q] = (vp[s.value_first + f] - vm[s.value_first + f]) / (2 * h)}
				}
				ld := _ba_log_abs_det(J, n)
				// the slot's own log Jacobian, from a layout of the slot alone
				sl, _ := by.param_layout([]by.Param{s.param})
				defer by.param_layout_destroy(&sl)
				vv := make([]f64, sl.n_values)
				defer delete(vv)
				ljs := by.params_constrain(sl, x[s.first:s.first + n], vv)
				e := abs(ljs - ld)
				if !(e <= wj) {wj, where_j = e, s.name}
			}
			// the gradient of c · v(x) + log J(x) for random c
			for &a in dv {a = rand.float64() * 2 - 1}
			by.params_gradient(layout, x, dv, grad)
			for q in 0 ..< layout.dim {
				h := 1e-6
				keep := x[q]
				x[q] = keep + h
				fp := by.params_constrain(layout, x, v)
				for a, i in v {fp += dv[i] * a}
				x[q] = keep - h
				fm := by.params_constrain(layout, x, v)
				for a, i in v {fm += dv[i] * a}
				x[q] = keep
				wgr = max(wgr, abs((fp - fm) / (2 * h) - grad[q]) / max(1, abs(grad[q])))
			}
			_ = lj
		}
		fmt.printfln(
			"  transforms: round trip %.1e, log Jacobian against numerical log |det J| %.1e (%s), gradient %.1e",
			wr,
			wj,
			where_j,
			wgr,
		)
		expect(
			&passed,
			&total,
			ok && wr < 1e-12 && wj < 1e-6 && wgr < 1e-6,
			"transforms: round trips, log Jacobians, params_gradient",
		)
	}


	// 3b. tensor_constrain = params_constrain, its gradient = params_gradient
	{
		ok := lok
		wv, wg := 0.0, 0.0
		x := make([]f64, layout.dim)
		v := make([]f64, layout.n_values)
		c := make([]f64, layout.n_values)
		g1 := make([]f64, layout.dim)
		g2 := make([]f64, layout.dim)
		defer {delete(x); delete(v); delete(c); delete(g1); delete(g2)}
		cc := _Ba_Lin {
			c      = c,
			layout = &layout,
		}
		for trial in 0 ..< 5 {
			for &a in x {a = rand.float64() * 2 - 1}
			for &a in c {a = rand.float64() * 2 - 1}
			// c · values + log J, by the transforms and by the tensor graph
			lj := by.params_constrain(layout, x, v)
			f1 := lj
			for a, i in v {f1 += c[i] * a}
			by.params_gradient(layout, x, c, g1)
			prob := by.Tensor_Problem {
				model  = _ba_lin,
				data   = &cc,
				layout = &layout,
			}
			f2 := by.tensor_log_density(x, g2, &prob)
			wv = max(wv, abs(f1 - f2) / max(1, abs(f1)))
			for gv, i in g1 {wg = max(wg, abs(gv - g2[i]) / max(1, abs(gv)))}
			_ = trial
		}
		fmt.printfln(
			"  tensor_constrain against params_constrain: value %.1e, gradient %.1e",
			wv,
			wg,
		)
		expect(
			&passed,
			&total,
			ok && wv < 1e-13 && wg < 1e-12,
			"tensor_constrain and its gradient = params_constrain and params_gradient",
		)
	}

	// 4. NUTS through every constraint, against exact moments
	{
		prob := by.Tensor_Problem {
			model  = _ba_target,
			data   = &layout,
			layout = &layout,
		}
		res, ok := by.sample(
			by.tensor_log_density,
			&prob,
			layout.dim,
			{has_gradient = true, draws = 2000, target_accept = 0.9},
		)
		if ok {
			defer by.sample_result_destroy(&res)
			vals := by.params_draws(layout, res)
			defer by.sample_result_destroy(&vals)
			// the correlations of the LKJ factor, as extra columns
			S := vals.chains * vals.draws
			L0 := by.param_value_index(layout, "L")
			ext := by.Sample_Result {
				dim     = vals.dim + 3,
				chains  = vals.chains,
				draws   = vals.draws,
				samples = make([]f64, S * (vals.dim + 3)),
			}
			defer delete(ext.samples)
			for s in 0 ..< S {
				src := vals.samples[s * vals.dim:(s + 1) * vals.dim]
				dst := ext.samples[s * ext.dim:(s + 1) * ext.dim]
				copy(dst, src)
				Lm := src[L0:L0 + 9]
				dst[vals.dim] = Lm[3] // r10 = L10
				dst[vals.dim + 1] = Lm[6] // r20
				dst[vals.dim + 2] = Lm[6] * Lm[3] + Lm[7] * Lm[4] // r21
			}
			sm := by.sample_summary(ext)
			defer delete(sm)
			zmax, rh := 0.0, 0.0
			where_ := ""
			for e in _ba_expected(layout) {
				s := sm[e.index]
				z1 := abs(s.draws.mean - e.mean) / s.mcse_mean
				z2 := abs(s.draws.sd - e.sd) / _ba_se_sd(ext, e.index)
				if max(z1, z2) >
				   zmax {zmax, where_ = max(z1, z2), fmt.tprintf("%s %d: mean %.4f (exact %.4f, z %.2f), sd %.4f (exact %.4f, z %.2f)", e.name, e.index, s.draws.mean, e.mean, z1, s.draws.sd, e.sd, z2)}
				rh = max(rh, s.rhat)
			}
			d := by.sampler_diagnostics(res)
			fmt.printfln(
				"  NUTS through every constraint: worst %.2f Monte Carlo errors (%s), max R-hat %.4f, %d divergences",
				zmax,
				where_,
				rh,
				d.divergences,
			)
			ok = zmax < 4.5 && rh < 1.01 && d.divergences == 0
		}
		expect(
			&passed,
			&total,
			ok,
			"tensor_log_density with a Param_Layout: Dirichlet, ordered, beta, positive ordered, LKJ, bounds against exact moments",
		)
	}

	// 5. the hand-written gradient path: Wishart(6, I) through its Bartlett factor
	{
		wl, _ := by.param_layout([]by.Param{{name = "L", constraint = .Cholesky_Cov, size = 3}})
		defer by.param_layout_destroy(&wl)
		res, ok := by.sample(_ba_bartlett, &wl, wl.dim, {has_gradient = true, draws = 2000})
		if ok {
			defer by.sample_result_destroy(&res)
			vals := by.params_draws(wl, res)
			defer by.sample_result_destroy(&vals)
			S := vals.chains * vals.draws
			// Σ = L Lᵀ: E Σ = 6 I, var Σ_ii = 12, var Σ_ij = 6
			sig := by.Sample_Result {
				dim     = 6,
				chains  = vals.chains,
				draws   = vals.draws,
				samples = make([]f64, S * 6),
			}
			defer delete(sig.samples)
			pairs := [6][2]int{{0, 0}, {1, 1}, {2, 2}, {1, 0}, {2, 0}, {2, 1}}
			for s in 0 ..< S {
				L := vals.samples[s * 9:(s + 1) * 9]
				for pq, k in pairs {
					a, b := pq[0], pq[1]
					v := 0.0
					for c in 0 ..= b {v += L[a * 3 + c] * L[b * 3 + c]}
					sig.samples[s * 6 + k] = v
				}
			}
			sm := by.sample_summary(sig)
			defer delete(sm)
			zmax := 0.0
			for k in 0 ..< 6 {
				m := 6.0 if k < 3 else 0.0
				sd := math.sqrt(12.0) if k < 3 else math.sqrt(6.0)
				zmax = max(
					zmax,
					abs(sm[k].draws.mean - m) / sm[k].mcse_mean,
					abs(sm[k].draws.sd - sd) / _ba_se_sd(sig, k),
				)
			}
			fmt.printfln(
				"  Wishart(6, I) by its Bartlett factor (params_gradient): worst %.2f Monte Carlo errors, %d divergences",
				zmax,
				res.divergences,
			)
			ok = zmax < 4.5 && res.divergences == 0
		}
		expect(&passed, &total, ok, "Cholesky_Cov with params_gradient: Wishart moments")
	}

	// 6. bridge sampling through tensor_log_density: Mendel's peas
	{
		ml, _ := by.param_layout([]by.Param{{name = "p", constraint = .Simplex, size = 4}})
		defer by.param_layout_destroy(&ml)
		prob := by.Tensor_Problem {
			model  = _ba_mendel,
			layout = &ml,
		}
		res, ok := by.sample(
			by.tensor_log_density,
			&prob,
			ml.dim,
			{has_gradient = true, draws = 2000},
		)
		if ok {
			defer by.sample_result_destroy(&res)
			br, bok := by.bridge_sampling(
				by.tensor_log_density,
				&prob,
				res.samples,
				ml.dim,
				res.chains,
			)
			err := br.log_evidence - _BA_MENDEL_LOG_EVIDENCE
			fmt.printfln(
				"  Mendel's peas, Dirichlet-multinomial evidence: bridge %.5f, exact %.5f (error %.1e, estimated %.1e)",
				br.log_evidence,
				_BA_MENDEL_LOG_EVIDENCE,
				err,
				br.rel_error,
			)
			ok = bok && abs(err) < 4 * br.rel_error + 1e-3
		}
		expect(
			&passed,
			&total,
			ok,
			"bridge_sampling with tensor_log_density against the exact evidence",
		)
	}

	// 7. a layout keeps its own names, and a correlation matrix of dimension 1
	// (the value 1, no free parameter) beside other parameters
	{
		name := [2]u8{'m', 'u'}
		l, ok := by.param_layout(
			[]by.Param{{name = "L", constraint = .Cholesky_Corr, size = 1}, {name = string(name[:])}},
		)
		defer by.param_layout_destroy(&l)
		name = {'x', 'x'}
		ok = ok && by.param_value_index(l, "mu") == 1 && by.param_value_index(l, "xx") == -1
		// N(mu | L, 1)
		model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
			l := (^by.Param_Layout)(data)^
			return by.lp_normal(by.tensor_param(l, p, "mu"), by.tensor_param(l, p, "L"), by.const_fill(p, 1, 1))
		}
		prob := by.Tensor_Problem{model, &l, &l}
		g: [1]f64
		v := by.tensor_log_density({3}, g[:], &prob)
		ok = ok && l.dim == 1 && abs(v - (-0.5 * math.ln(2 * math.PI) - 2)) < 1e-14 && abs(g[0] + 2) < 1e-14
		expect(&passed, &total, ok, "a layout keeps its own names; a 1 x 1 correlation matrix")
	}

	// 8. invalid input
	{
		ok := true
		bad :: proc(p: by.Param) -> bool {
			l, ok := by.param_layout([]by.Param{p})
			by.param_layout_destroy(&l)
			return !ok
		}
		ok = ok && bad({constraint = .Simplex, size = 1})
		ok = ok && bad({constraint = .Interval, lower = 1, upper = 1})
		ok = ok && bad({constraint = .Lower, lower = math.inf_f64(-1)})
		ok = ok && bad({constraint = .Real, size = -1})
		l, _ := by.param_layout(
			[]by.Param{{constraint = .Simplex, size = 3}, {constraint = .Ordered, size = 2}},
		)
		defer by.param_layout_destroy(&l)
		x: [4]f64
		ok = ok && !by.params_unconstrain(l, []f64{0.5, 0.5, 0.5, 0, 1}, x[:])
		ok = ok && !by.params_unconstrain(l, []f64{0.2, 0.3, 0.5, 1, 1}, x[:])
		ok = ok && by.params_unconstrain(l, []f64{0.2, 0.3, 0.5, 1, 2}, x[:])
		expect(&passed, &total, ok, "invalid input refused")
	}

	fmt.printf("Bayes tensor autodiff and constraints: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

// ---------------------------------------------------------------------------
// the log density cases: models of the raw x (1 x n) and their values from
// the stats package

@(private = "file")
_BA_N_CASES :: 14

@(private = "file")
_BA_Y3 := [3]f64{0.3, 1.2, 2.5}
@(private = "file")
_BA_YB := [3]f64{0.15, 0.4, 0.85}
@(private = "file")
_BA_K := [3]f64{0, 3, 7}
@(private = "file")
_BA_BK := [3]f64{1, 4, 0}
@(private = "file")
_BA_BN := [3]f64{3, 9, 2}
@(private = "file")
_BA_NBK := [3]f64{0, 5, 12}
@(private = "file")
_BA_MVY := [6]f64{0.7, 1.1, -0.4, 0.2, 1.5, -0.3}

@(private = "file")
_ba_arity :: proc(c: int) -> int {
	switch c {
	case 5, 9, 13:
		return 1
	case 0, 2, 4, 6, 7, 10:
		return 2
	case 1, 3, 8, 12:
		return 3
	case 11:
		return 4
	}
	return 1
}

@(private = "file")
_ba_point :: proc(c, trial: int, x: []f64) {
	for &v in x {v = 0.3 + 1.7 * rand.float64()}
	switch c {
	case 8, 9:
		for &v in x {v = rand.float64() * 3 - 1}
	case 10:
		x[0] = rand.float64() * 3 - 1
	case 11:
		x[0] = rand.float64() * 2 - 1
		x[2] = rand.float64() - 0.5
	case 12:
		for &v in x {v = rand.float64() * 2 - 1}
	case 13:
		x[0] = (25.0 if trial % 2 == 0 else -25.0) + rand.float64()
	}
}

@(private = "file")
_ba_case_model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
	c := int(uintptr(data))
	s :: proc(p: ^tn.Tensor, i: int) -> ^tn.Tensor {return tn.tensor_slice_cols(p, i, 1)}
	k :: proc(p: ^tn.Tensor, v: f64) -> ^tn.Tensor {return by.const_fill(p, v)}
	switch c {
	case 0:
		return by.lp_normal(by.const_row(p, _BA_Y3[:]), s(p, 0), s(p, 1))
	case 1:
		return by.lp_normal(s(p, 0), s(p, 1), s(p, 2))
	case 2:
		return by.lp_lognormal(by.const_row(p, _BA_Y3[:]), s(p, 0), s(p, 1))
	case 3:
		return by.lp_student_t(by.const_row(p, _BA_Y3[:]), s(p, 0), s(p, 1), s(p, 2))
	case 4:
		return by.lp_cauchy(by.const_row(p, _BA_Y3[:]), s(p, 0), s(p, 1))
	case 5:
		return by.lp_exponential(by.const_row(p, _BA_Y3[:]), s(p, 0))
	case 6:
		return by.lp_gamma(by.const_row(p, _BA_Y3[:]), s(p, 0), s(p, 1))
	case 7:
		return by.lp_beta(by.const_row(p, _BA_YB[:]), s(p, 0), s(p, 1))
	case 8:
		return by.lp_poisson_log(_BA_K[:], p)
	case 9, 13:
		return by.lp_binomial_logit(_BA_BK[:], _BA_BN[:], s(p, 0))
	case 10:
		return by.lp_neg_binomial_2_log(_BA_NBK[:], s(p, 0), s(p, 1))
	case 11:
		mu := tn.tensor_concat([]^tn.Tensor{s(p, 0), k(p, 0.5)}, 1)
		L := tn.tensor_concat([]^tn.Tensor{s(p, 1), k(p, 0), s(p, 2), s(p, 3)}, 1)
		return by.lp_multi_normal_cholesky(_BA_MVY[:], 2, mu, L)
	case 12:
		lay, _ := by.param_layout(
			[]by.Param{{constraint = .Cholesky_Corr, size = 3}},
			context.temp_allocator,
		)
		L, _ := by.tensor_constrain(lay, p)
		return by.lp_lkj_cholesky(L, 3, 2)
	}
	return nil
}

@(private = "file")
_ba_case_want :: proc(c: int, x: []f64) -> f64 {
	sum3 :: proc(y: []f64, f: proc(v: f64, x: []f64) -> f64, x: []f64) -> f64 {
		t := 0.0
		for v in y {t += f(v, x)}
		return t
	}
	switch c {
	case 0:
		return sum3(
			_BA_Y3[:],
			proc(v: f64, x: []f64) -> f64 {return st.normal_logpdf(st.Normal{x[0], x[1]}, v)},
			x,
		)
	case 1:
		return st.normal_logpdf(st.Normal{x[1], x[2]}, x[0])
	case 2:
		return sum3(
			_BA_Y3[:],
			proc(v: f64, x: []f64) -> f64 {return st.log_normal_logpdf(
					st.Log_Normal{x[0], x[1]},
					v,
				)},
			x,
		)
	case 3:
		return sum3(
			_BA_Y3[:],
			proc(v: f64, x: []f64) -> f64 {return st.scaled_t_logpdf(
					st.Scaled_T{x[0], x[1], x[2]},
					v,
				)},
			x,
		)
	case 4:
		return sum3(
			_BA_Y3[:],
			proc(v: f64, x: []f64) -> f64 {return st.cauchy_logpdf(st.Cauchy{x[0], x[1]}, v)},
			x,
		)
	case 5:
		return sum3(
			_BA_Y3[:],
			proc(v: f64, x: []f64) -> f64 {return st.exponential_logpdf(st.Exponential{x[0]}, v)},
			x,
		)
	case 6:
		return sum3(
			_BA_Y3[:],
			proc(v: f64, x: []f64) -> f64 {return st.gamma_logpdf(st.Gamma{x[0], 1 / x[1]}, v)},
			x,
		)
	case 7:
		return sum3(
			_BA_YB[:],
			proc(v: f64, x: []f64) -> f64 {return st.beta_logpdf(st.Beta{x[0], x[1]}, v)},
			x,
		)
	case 8:
		t := 0.0
		for v, i in _BA_K {t += st.poisson_logpmf(st.Poisson{math.exp(x[i])}, v)}
		return t
	case 9, 13:
		t := 0.0
		for v, i in _BA_BK {
			// the binomial log pmf at log odds x[0], stably at |x[0]| = 25
			e := x[0]
			lc :=
				st.log_gamma(_BA_BN[i] + 1) - st.log_gamma(v + 1) - st.log_gamma(_BA_BN[i] - v + 1)
			sp := max(e, 0) + math.log1p(math.exp(-abs(e)))
			t += lc + v * e - _BA_BN[i] * sp
		}
		return t
	case 10:
		t := 0.0
		mu := math.exp(x[0])
		for v in _BA_NBK {t += st.negative_binomial_logpmf(st.Negative_Binomial{x[1], x[1] / (x[1] + mu)}, v)}
		return t
	case 11:
		cov := []f64{x[1] * x[1], x[1] * x[2], x[1] * x[2], x[2] * x[2] + x[3] * x[3]}
		t := 0.0
		for r in 0 ..< 3 {t += st.mv_normal_logpdf(st.Mv_Normal{[]f64{x[0], 0.5}, cov}, _BA_MVY[r * 2:(r + 1) * 2])}
		return t
	case 12:
		lay, _ := by.param_layout(
			[]by.Param{{constraint = .Cholesky_Corr, size = 3}},
			context.temp_allocator,
		)
		v: [9]f64
		by.params_constrain(lay, x, v[:])
		return by.lkj_cholesky_log_density(v[:], 3, 2)
	}
	return math.nan_f64()
}

// ---------------------------------------------------------------------------
// bayes_glm models as tensor models

@(private = "file")
_ba_add :: proc(ts: ..^tn.Tensor) -> ^tn.Tensor {
	s := ts[0]
	for t in ts[1:] {s = tn.tensor_add(s, t)}
	return s
}

@(private = "file")
_ba_t_model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
	m := (^by.Bayes_Glm_Model)(data)
	q, n := m.p, m.n
	alpha, beta := tn.tensor_slice_cols(p, 0, 1), tn.tensor_slice_cols(p, 1, q)
	ls, lnu := tn.tensor_slice_cols(p, 1 + q, 1), tn.tensor_slice_cols(p, 2 + q, 1)
	sigma, nu := tn.tensor_exp(ls), tn.tensor_exp(lnu)
	xt := make([]f64, q * n, context.temp_allocator) // the centred predictors, transposed
	for i in 0 ..< n {for j in 0 ..< q {xt[j * n + i] = m.x[i * q + j]}}
	eta := tn.tensor_add(
		by.broadcast(alpha, n),
		tn.tensor_matmul(beta, by.const_matrix(p, xt, q, n)),
	)
	k :: by.const_fill
	return _ba_add(
		by.lp_normal(alpha, k(p, m.prior_intercept.loc), k(p, m.prior_intercept.scale)),
		by.lp_normal(beta, k(p, 0), by.const_row(p, m.slope_scale)),
		by.lp_exponential(sigma, k(p, 1 / m.prior_sigma.scale)),
		ls,
		by.lp_gamma(nu, k(p, m.prior_df.df), k(p, 1 / m.prior_df.scale)),
		lnu,
		by.lp_student_t(by.const_row(p, m.y), nu, eta, sigma),
	)
}

@(private = "file")
_ba_pastes_model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
	m := (^by.Bayes_Glm_Model)(data)
	n := m.n
	k :: by.const_fill
	alpha, ls := tn.tensor_slice_cols(p, 0, 1), tn.tensor_slice_cols(p, 1, 1)
	sigma := tn.tensor_exp(ls)
	lp := _ba_add(
		by.lp_normal(alpha, k(p, m.prior_intercept.loc), k(p, m.prior_intercept.scale)),
		by.lp_exponential(sigma, k(p, 1 / m.prior_sigma.scale)),
		ls,
	)
	eta := by.broadcast(alpha, n)
	for t in m.terms {
		lt := tn.tensor_slice_cols(p, t.first, 1)
		z := tn.tensor_slice_cols(p, t.first + 1, t.n_groups)
		tau := tn.tensor_exp(lt)
		lp = _ba_add(
			lp,
			by.lp_exponential(tau, k(p, 1 / m.prior_tau.scale)),
			lt,
			by.lp_normal(z, k(p, 0), k(p, 1)),
		)
		// the group effects of the rows: gathered for the first term, a
		// one-hot product for the second
		if t.first == m.terms[0].first {
			eta = tn.tensor_add(eta, tn.tensor_matmul(tau, by.gather(z, t.groups)))
		} else {
			oh := make([]f64, t.n_groups * n, context.temp_allocator)
			for g, i in t.groups {oh[g * n + i] = 1}
			eta = tn.tensor_add(
				eta,
				tn.tensor_matmul(tau, tn.tensor_matmul(z, by.const_matrix(p, oh, t.n_groups, n))),
			)
		}
	}
	return tn.tensor_add(lp, by.lp_normal(by.const_row(p, m.y), eta, sigma))
}

// Swiss: μ ~ N(50, 50²), τ ~ half-Cauchy(0, 25), LKJ(2), y_i ~ N(μ, diag(τ) L Lᵀ diag(τ))
@(private = "file")
_ba_swiss :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
	lay := (^by.Param_Layout)(data)^
	k :: by.const_fill
	mu, tau, L :=
		by.tensor_param(lay, p, "mu"), by.tensor_param(lay, p, "tau"), by.tensor_param(lay, p, "L")
	rep: [27]f64 // τ_i repeated along row i of L
	for i in 0 ..< 3 {for j in 0 ..< 3 {rep[i * 9 + i * 3 + j] = 1}}
	Lc := tn.tensor_mul(L, tn.tensor_matmul(tau, by.const_matrix(p, rep[:], 3, 9)))
	return _ba_add(
		by.lp_normal(mu, k(p, 50), k(p, 50)),
		by.lp_cauchy(tau, k(p, 0), k(p, 25)),
		k(p, 3 * math.LN2),
		by.lp_lkj_cholesky(L, 3, 2),
		by.lp_multi_normal_cholesky(_BA_SWISS3[:], 3, mu, Lc),
	)
}

// c · values, for comparing the tensor graph's gradient with params_gradient
@(private = "file")
_Ba_Lin :: struct {
	c:      []f64,
	layout: ^by.Param_Layout,
}

@(private = "file")
_ba_lin :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
	d := (^_Ba_Lin)(data)
	return tn.tensor_matmul(p, by.const_matrix(p, d.c, len(d.c), 1))
}

// Dirichlet(Mendel + 1) · 5! Π N(o_k) · Beta(2, 5) · 3! Π Exp(e_k) · LKJ(2) · Exp(lo - 2) · Exp(rate 2)(5 - up)
@(private = "file")
_ba_target :: proc(v: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
	lay := (^by.Param_Layout)(data)^
	k :: by.const_fill
	pr := by.tensor_param(lay, v, "p")
	return _ba_add(
		tn.tensor_matmul(tn.tensor_log(pr), by.const_matrix(v, _BA_MENDEL[:], 4, 1)),
		by.lp_normal(by.tensor_param(lay, v, "o"), k(v, 0), k(v, 1)),
		by.lp_beta(by.tensor_param(lay, v, "b"), k(v, 2), k(v, 5)),
		by.lp_exponential(by.tensor_param(lay, v, "e"), k(v, 1)),
		by.lp_lkj_cholesky(by.tensor_param(lay, v, "L"), 3, 2),
		by.lp_exponential(tn.tensor_add(by.tensor_param(lay, v, "lo"), k(v, -2)), k(v, 1)),
		by.lp_exponential(tn.tensor_sub(k(v, 5), by.tensor_param(lay, v, "up")), k(v, 2)),
	)
}

// the multinomial likelihood of Mendel's peas with a uniform Dirichlet prior
@(private = "file")
_ba_mendel :: proc(v: ^tn.Tensor, _: rawptr) -> ^tn.Tensor {
	N := 0.0
	for a in _BA_MENDEL {N += a}
	lc := st.log_gamma(N + 1) + st.log_gamma(4)
	for a in _BA_MENDEL {lc -= st.log_gamma(a + 1)}
	return tn.tensor_add(
		tn.tensor_matmul(tn.tensor_log(v), by.const_matrix(v, _BA_MENDEL[:], 4, 1)),
		by.const_fill(v, lc),
	)
}

// ---------------------------------------------------------------------------
// the constrained target: independent parameters with known moments

@(private = "file")
_ba_params :: proc() -> []by.Param {
	ps := make([]by.Param, 7, context.temp_allocator)
	ps[0] = {
		name       = "p",
		constraint = .Simplex,
		size       = 4,
	}
	ps[1] = {
		name       = "o",
		constraint = .Ordered,
		size       = 5,
	}
	ps[2] = {
		name       = "b",
		constraint = .Interval,
		lower      = 0,
		upper      = 1,
	}
	ps[3] = {
		name       = "e",
		constraint = .Positive_Ordered,
		size       = 3,
	}
	ps[4] = {
		name       = "L",
		constraint = .Cholesky_Corr,
		size       = 3,
	}
	ps[5] = {
		name       = "lo",
		constraint = .Lower,
		lower      = 2,
	}
	ps[6] = {
		name       = "up",
		constraint = .Upper,
		upper      = 5,
	}
	return ps
}

@(private = "file")
_Ba_Expect :: struct {
	name:     string,
	index:    int,
	mean, sd: f64,
}

@(private = "file")
_ba_expected :: proc(l: by.Param_Layout) -> []_Ba_Expect {
	out := make([dynamic]_Ba_Expect, 0, 32, context.temp_allocator)
	A := 0.0
	for a in _BA_MENDEL {A += a + 1}
	for k in 0 ..< 4 {
		a := _BA_MENDEL[k] + 1
		append(
			&out,
			_Ba_Expect{"Dirichlet share", k, a / A, math.sqrt(a * (A - a) / (A * A * (A + 1)))},
		)
	}
	for k in 0 ..< 5 {append(&out, _Ba_Expect{"normal order statistic", 4 + k, _BA_ORDER[k][0], _BA_ORDER[k][1]})}
	append(&out, _Ba_Expect{"beta(2, 5)", 9, 2.0 / 7, math.sqrt(10.0 / (49 * 8))})
	// exponential order statistics: sums of independent Exp(3), Exp(2), Exp(1)
	m, v := 0.0, 0.0
	for k in 0 ..< 3 {
		r := f64(3 - k)
		m += 1 / r
		v += 1 / (r * r)
		append(&out, _Ba_Expect{"exponential order statistic", 10 + k, m, math.sqrt(v)})
	}
	// LKJ(2), d = 3: each correlation is 2 beta(2.5, 2.5) - 1
	for k in 0 ..< 3 {append(&out, _Ba_Expect{"LKJ correlation", l.n_values + k, 0, math.sqrt(1.0 / 6)})}
	append(&out, _Ba_Expect{"lower bound", 22, 3, 1})
	append(&out, _Ba_Expect{"upper bound", 23, 4.5, 0.5})
	return out[:]
}

// Bartlett: L_ii² ~ χ²(6 - i), L_ij ~ N(0, 1), so that L Lᵀ ~ Wishart(6, I);
// written by hand with params_gradient
@(private = "file")
_ba_bartlett :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	l := (^by.Param_Layout)(data)
	v: [9]f64
	dv: [9]f64
	lp := by.params_constrain(l^, x, v[:])
	for i in 0 ..< 3 {
		for j in 0 ..= i {
			e := v[i * 3 + j]
			if i == j {
				k := f64(6 - i) // the chi density with k degrees of freedom
				lp +=
					(k - 1) * math.ln(e) - e * e / 2 - (k / 2 - 1) * math.LN2 - st.log_gamma(k / 2)
				dv[i * 3 + j] = (k - 1) / e - e
			} else {
				lp += -0.5 * e * e - 0.5 * math.ln(2 * math.PI)
				dv[i * 3 + j] = -e
			}
		}
	}
	if grad != nil {by.params_gradient(l^, x, dv[:], grad)}
	return lp
}

// the free values of a slot: the coordinates its parameters determine
@(private = "file")
_ba_free_values :: proc(s: by.Param_Slot) -> []int {
	out := make([dynamic]int, 0, 16)
	n := s.size
	#partial switch s.constraint {
	case .Simplex:
		for k in 0 ..< n - 1 {append(&out, k)}
	case .Cholesky_Corr:
		for i in 1 ..< n {for j in 0 ..< i {append(&out, i * n + j)}}
	case .Cholesky_Cov:
		for i in 0 ..< n {for j in 0 ..= i {append(&out, i * n + j)}}
	case:
		for k in 0 ..< s.n_values {append(&out, k)}
	}
	return out[:]
}

// log |det A| by Gaussian elimination with partial pivoting
@(private = "file")
_ba_log_abs_det :: proc(A: []f64, n: int) -> f64 {
	a := make([]f64, n * n, context.temp_allocator)
	copy(a, A)
	ld := 0.0
	for k in 0 ..< n {
		p := k
		for i in k + 1 ..< n {if abs(a[i * n + k]) > abs(a[p * n + k]) {p = i}}
		if p != k {for j in 0 ..< n {a[k * n + j], a[p * n + j] = a[p * n + j], a[k * n + j]}}
		ld += math.ln(abs(a[k * n + k]))
		for i in k + 1 ..< n {
			f := a[i * n + k] / a[k * n + k]
			for j in k ..< n {a[i * n + j] -= f * a[k * n + j]}
		}
	}
	return ld
}


// The Monte Carlo error of a coordinate's sd from its squared deviations:
// se(var) = sd((x - m)²) / √ESS((x - m)²), se(sd) = se(var) / (2 sd). Unlike
// mcse_sd it makes no assumption about the tails (an exponential's sd error
// is larger than mcse_sd reports).
@(private = "file")
_ba_se_sd :: proc(r: by.Sample_Result, j: int) -> f64 {
	S := r.chains * r.draws
	m := 0.0
	for s in 0 ..< S {m += r.samples[s * r.dim + j]}
	m /= f64(S)
	ch := make([][]f64, r.chains, context.temp_allocator)
	q := make([]f64, S, context.temp_allocator)
	v, v2 := 0.0, 0.0
	for s in 0 ..< S {
		d := r.samples[s * r.dim + j] - m
		q[s] = d * d
		v += q[s]
	}
	v /= f64(S)
	for x in q {v2 += (x - v) * (x - v)}
	v2 /= f64(S - 1)
	for c in 0 ..< r.chains {ch[c] = q[c * r.draws:(c + 1) * r.draws]}
	se_var := math.sqrt(v2 / by.ess_mean(ch))
	return se_var / (2 * math.sqrt(v))
}

// odinfmt: disable
// R's stackloss: air flow, water temperature, acid concentration; stack loss
@(private = "file") _BA_STACK_X := [63]f64{80.0, 27.0, 89.0, 80.0, 27.0, 88.0, 75.0, 25.0, 90.0, 62.0, 24.0, 87.0, 62.0, 22.0, 87.0, 62.0, 23.0, 87.0, 62.0, 24.0, 93.0, 62.0, 24.0, 93.0, 58.0, 23.0, 87.0, 58.0, 18.0, 80.0, 58.0, 18.0, 89.0, 58.0, 17.0, 88.0, 58.0, 18.0, 82.0, 58.0, 19.0, 93.0, 50.0, 18.0, 89.0, 50.0, 18.0, 86.0, 50.0, 19.0, 72.0, 50.0, 19.0, 79.0, 50.0, 20.0, 80.0, 56.0, 20.0, 82.0, 70.0, 20.0, 91.0}
@(private = "file") _BA_STACK_Y := [21]f64{42.0, 37.0, 37.0, 28.0, 18.0, 18.0, 19.0, 20.0, 15.0, 14.0, 14.0, 13.0, 11.0, 12.0, 8.0, 7.0, 8.0, 8.0, 9.0, 15.0, 15.0}
// B10's reference points of the Student t model of stackloss and of Pastes
@(private = "file") _BA_STACK_PX := [3][6]f64{{23.717349371648133, 0.015259639637056224, 1.904495345617843, 0.43086048832215573, 1.5051479076903775, 1.296858514786478}, {18.86464508999179, 0.12321031042697557, 0.497501851085499, 0.8707544704387049, 1.6476468669657856, 1.4648825571625819}, {18.75228172334172, 0.19973305997798368, 0.7390265707600854, -0.24808311698181465, 2.1805144287923715, 2.335748809396166}}
// lme4's Pastes: strength, batch (0-9), cask within batch (0-29)
@(private = "file") _BA_PASTES_Y := [60]f64{62.8, 62.6, 60.1, 62.3, 62.7, 63.1, 60.0, 61.4, 57.5, 56.9, 61.1, 58.9, 58.7, 57.5, 63.9, 63.1, 65.4, 63.7, 57.1, 56.4, 56.9, 58.6, 64.7, 64.5, 55.1, 55.1, 54.7, 54.2, 58.8, 57.5, 63.4, 64.9, 59.3, 58.1, 60.5, 60.0, 62.5, 62.6, 61.0, 58.7, 56.9, 57.7, 59.2, 59.4, 65.2, 66.0, 64.8, 64.1, 54.8, 54.8, 64.0, 64.0, 57.7, 56.8, 58.3, 59.3, 59.2, 59.2, 58.9, 56.6}
@(private = "file") _BA_PASTES_G0 := [60]int{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9}
@(private = "file") _BA_PASTES_G1 := [60]int{0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29}
@(private = "file") _BA_PASTES_PX := [3][44]f64{{60.47500085254784, 0.5955710588058807, 0.49190261318647743, 1.2182042059062086, -1.451865719549207, -0.337431644459933, -0.06236706093865053, 0.11596444775437216, 0.5505772977566118, 0.47430078300703093, -0.6133313502734924, -0.8226587054936232, 1.0359325757440774, 0.17747128685221375, -1.3567702981479712, 0.35966138861747937, -1.170006984727756, 0.6569747537909071, -0.25790966223379963, 0.4998881401705211, 0.34306864199325726, -0.8763374132913003, 0.17410331924727337, -0.4830782578159971, 0.2023879310042559, 0.24588021098742432, -1.8327706732621587, -1.4233225949151036, 0.09069326617635709, -1.3830502779504337, -1.1832224831124338, 0.5051594615966291, -0.2746459754609733, 1.2610194844765223, -1.5731322786175561, -0.38368939193974066, -0.6541092883489785, 1.4433995122977228, -0.6042067409487007, -0.783345261445338, 0.4142786583294333, 1.5502289600963308, -0.26468424466819274, -1.1020497490480605}, {59.399536001092606, 1.0330817552034184, -0.17432278028445267, 2.5454451290444, -1.473715346157479, 0.5545175548024767, 1.9784333617856098, -0.20863180946511117, 0.019272863507801927, 0.6917692453662435, -1.6000124877514004, 0.48521407231889974, -1.0997232214821324, -0.021822955546001152, -0.175366126643344, -0.7377676223425034, -1.37344019248799, -0.3967505109545423, -0.48619489030298024, 0.39451439309120717, 0.9352247238719247, 1.631152587837003, 0.4134797723367274, -1.0546079855551018, 0.8123834669989447, -0.3475130493781968, 0.7369086908810093, -1.4329652602859562, -0.9650687069586721, -1.5588560427024616, 0.7440838765316067, 0.2717696467690661, 0.5489537195890635, -0.27702072567104435, 1.0272794050063232, 0.47996043721657533, 0.17379444918041065, 1.1185600495687116, 0.2794094470054833, 0.09608708702898179, -0.18603595783937346, 2.1545037587090428, 0.20228751936433856, -0.39124590642471485}, {59.82040250325272, 0.6231958209962689, -0.3869599476164078, 1.0447693994030247, -0.6141485710109086, -0.25167223802398053, 0.23937289446060403, -0.8770424913985098, 0.3109004273618635, -1.8821426093362252, 1.1207376550716521, 0.2563785650618566, -0.9442959616326189, 0.8323449109516402, 0.13495090575527327, 1.4656866816568157, -0.930290516730231, 1.8704501641300684, 0.6529597018074408, -1.3995556176488348, -1.6350066914464843, 0.12088912708503897, -0.9627172766707829, -0.6833429397341043, -0.09030074095642021, 1.2460362700679322, -1.3800374116007734, -0.7948459224467035, -0.49575186878818805, -1.5983887271673676, -1.0944439724061372, -0.819158808021196, -0.5290184798355928, -0.4662351200242229, 0.02386151632722698, 2.1734186650948124, 0.6846079568941765, -0.5672574764525975, 2.5728913332497485, -1.1812455659747063, -0.2072636428682402, -1.7693965977572368, -0.30640074374330306, 1.2654695156913756}}
// Mendel's peas: round yellow, round green, wrinkled yellow, wrinkled green
@(private = "file") _BA_MENDEL := [4]f64{315, 108, 101, 32}
// log of N!/(Π c!) Γ(4) Π c! / Γ(N + 4): the multinomial with a uniform Dirichlet prior (mpmath)
@(private = "file") _BA_MENDEL_LOG_EVIDENCE :: -17.181314206235639119
// the means and sds of the order statistics of 5 standard normals (mpmath quadrature)
@(private = "file") _BA_ORDER := [5][2]f64{{-1.1629644736405196128, 0.66897987190995663675}, {-0.4950189704577422092, 0.55813882870965525533}, {0.0, 0.53556854053041284}, {0.4950189704577422092, 0.55813882870965525533}, {1.1629644736405196128, 0.66897987190995663675}}
// R's swiss: fertility, education, Catholic share per province
@(private = "file") _BA_SWISS3 := [141]f64{80.2, 12.0, 9.96, 83.1, 9.0, 84.84, 92.5, 5.0, 93.4, 85.8, 7.0, 33.77, 76.9, 15.0, 5.16, 76.1, 7.0, 90.57, 83.8, 7.0, 92.85, 92.4, 8.0, 97.16, 82.4, 7.0, 97.67, 82.9, 13.0, 91.38, 87.1, 6.0, 98.61, 64.1, 12.0, 8.52, 66.9, 7.0, 2.27, 68.9, 12.0, 4.43, 61.7, 5.0, 2.82, 68.3, 2.0, 24.2, 71.7, 8.0, 3.3, 55.7, 28.0, 12.11, 54.3, 20.0, 2.15, 65.1, 9.0, 2.84, 65.5, 10.0, 5.23, 65.0, 3.0, 4.52, 56.6, 12.0, 15.14, 57.4, 6.0, 4.2, 72.5, 1.0, 2.4, 74.2, 8.0, 5.23, 72.0, 3.0, 2.56, 60.5, 10.0, 7.72, 58.3, 19.0, 18.46, 65.4, 8.0, 6.1, 75.5, 2.0, 99.71, 69.3, 6.0, 99.68, 77.3, 2.0, 100.0, 70.5, 6.0, 98.96, 79.4, 3.0, 98.22, 65.0, 9.0, 99.06, 92.2, 3.0, 99.46, 79.3, 13.0, 96.83, 70.4, 12.0, 5.62, 65.7, 11.0, 13.79, 72.7, 13.0, 11.22, 64.4, 32.0, 16.92, 77.6, 7.0, 4.97, 67.6, 7.0, 8.65, 35.0, 53.0, 42.34, 44.7, 29.0, 50.43, 42.8, 29.0, 58.33}
// odinfmt: enable
