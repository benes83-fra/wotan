package tests

import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strconv"
import "core:strings"

// Regression diagnostics, nonlinear least squares and model selection in
// wotan/stats.
//
// - glm_residuals / glm_influence on 8 GLMs (every family, trials, offset,
//   a high-leverage point): IRLS in 50-digit mpmath with R's definitions
//   (lm.influence, influence.measures; R-devel: σ = √dispersion); for the
//   linear model DFBETA and σ_(i) from exact leave-one-out refits.
// - R's published influence.measures example (stats-Ex.Rout.save):
//   LifeCycleSavings DFBETAS table, influential rows and their flags,
//   PRESS; Irwin's binomial Cook's distances.
// - vif / glm_vif: inverse correlation matrix and car's GVIF in mpmath.
// - nls: NIST StRD nonlinear regression problems from both starts
//   (certified parameters, standard errors, RSS and residual SD to 11
//   digits), numerical and analytic Jacobians; R's published nls examples
//   (DNase1, Puromycin weighted, BOD profile.nls) and MASS's wtloss profile
//   confidence limits; weights, bounds, anova, logLik.
// - model selection: R's published drop1 / add1 / extractAIC (glm.D93,
//   swiss) and MASS's birthwt stepAIC paths; R's family AIC (scipy
//   densities) for Gamma, inverse Gaussian and Gaussian with a log link;
//   information_criteria and akaike_weights.
//
// Case data are text lines; expected values follow as text.

@(private = "file")
_dg_nums :: proc(s: string) -> []f64 {
	f := strings.fields(s, context.temp_allocator)
	out := make([]f64, len(f), context.temp_allocator)
	for t, i in f {
		if t == "nan" {out[i] = math.nan_f64(); continue}
		out[i], _ = strconv.parse_f64(t)
	}
	return out
}

@(private = "file")
_dg_cols :: proc(s: string) -> [][]f64 {
	parts := strings.split(s, ";", context.temp_allocator)
	out := make([][]f64, len(parts), context.temp_allocator)
	for p, i in parts {out[i] = _dg_nums(p)}
	return out
}

// relative error per element, floored at floor * max |want|
@(private = "file")
_dg_err :: proc(got, want: []f64, floor: f64) -> f64 {
	if len(got) != len(want) {return math.inf_f64(1)}
	m := 0.0
	for v in want {if !math.is_nan(v) {m = max(m, abs(v))}}
	e := 0.0
	for v, i in got {
		if math.is_nan(v) && math.is_nan(want[i]) {continue}
		if math.is_nan(v) || math.is_nan(want[i]) {return math.inf_f64(1)}
		e = max(e, abs(v - want[i]) / max(abs(want[i]), floor * m))
	}
	return e
}

// log relative error (NIST's correct digits)
@(private = "file")
_dg_lre :: proc(got, want: f64) -> f64 {
	if got == want {return 15}
	return min(15, -math.log10(abs(got - want) / abs(want)))
}

// got agrees with a value printed to its digits (within half a unit)
@(private = "file")
_dg_printed :: proc(got: f64, printed: string) -> bool {
	v, _ := strconv.parse_f64(printed)
	dot := strings.index_byte(printed, '.')
	dec := 0 if dot < 0 else len(printed) - dot - 1
	return abs(got - v) <= 0.5 * math.pow(10, -f64(dec)) * (1 + 1e-9)
}

// ---- nls models

@(private = "file")
_Dg_Data :: struct {
	x:     []f64,
	y:     []f64, // Puromycin: the rates (the response of the fit is 0)
	extra: f64,
	name:  string,
}

@(private = "file")
_dg_model :: proc(b: []f64, f: []f64, data: rawptr) {
	d := (^_Dg_Data)(data)
	PI :: 3.141592653589793238462643383279
	for &v, i in f {
		x := d.x[i]
		switch d.name {
		case "Misra1a", "BoxBOD":
			v = b[0] * (1 - math.exp(-b[1] * x))
		case "Chwirut2":
			v = math.exp(-b[0] * x) / (b[1] + b[2] * x)
		case "Lanczos3":
			v =
				b[0] * math.exp(-b[1] * x) +
				b[2] * math.exp(-b[3] * x) +
				b[4] * math.exp(-b[5] * x)
		case "Kirby2":
			v = (b[0] + b[1] * x + b[2] * x * x) / (1 + b[3] * x + b[4] * x * x)
		case "ENSO":
			v =
				b[0] +
				b[1] * math.cos(2 * PI * x / 12) +
				b[2] * math.sin(2 * PI * x / 12) +
				b[4] * math.cos(2 * PI * x / b[3]) +
				b[5] * math.sin(2 * PI * x / b[3]) +
				b[7] * math.cos(2 * PI * x / b[6]) +
				b[8] * math.sin(2 * PI * x / b[6])
		case "MGH09":
			v = b[0] * (x * x + x * b[1]) / (x * x + x * b[2] + b[3])
		case "Thurber":
			v =
				(b[0] + b[1] * x + b[2] * x * x + b[3] * x * x * x) /
				(1 + b[4] * x + b[5] * x * x + b[6] * x * x * x)
		case "Rat42":
			v = b[0] / (1 + math.exp(b[1] - b[2] * x))
		case "MGH10":
			v = b[0] * math.exp(b[1] / (x + b[2]))
		case "Eckerle4":
			v = (b[0] / b[1]) * math.exp(-0.5 * ((x - b[2]) / b[1]) * ((x - b[2]) / b[1]))
		case "Rat43":
			v = b[0] / math.pow(1 + math.exp(b[1] - b[2] * x), 1 / b[3])
		case "Bennett5":
			v = b[0] * math.pow(b[1] + x, -1 / b[2])
		case "logis":
			v = b[0] / (1 + math.exp((b[1] - math.ln(x)) / b[2]))
		case "purw":
			pred := b[0] * x / (b[1] + x)
			v = -(d.y[i] - pred) / math.sqrt(pred)
		case "asymorig":
			v = b[0] * (1 - math.exp(-math.exp(b[1]) * x))
		case "expn2":
			v = b[0] + b[1] * math.pow((d.extra - b[0]) / b[1], x / b[2])
		case "misra_b2":
			// Misra1a with b2 fixed (for anova)
			v = b[0] * (1 - math.exp(-5.5e-4 * x))
		}
	}
}

@(private = "file")
_dg_jacobian :: proc(b: []f64, jac: []f64, data: rawptr) {
	d := (^_Dg_Data)(data)
	p := len(b)
	for x, i in d.x {
		J := jac[i * p:(i + 1) * p]
		switch d.name {
		case "Misra1a", "BoxBOD":
			e := math.exp(-b[1] * x)
			J[0] = 1 - e
			J[1] = b[0] * x * e
		case "Rat43":
			e := math.exp(b[1] - b[2] * x)
			u := 1 + e
			g := math.pow(u, -1 / b[3])
			J[0] = g
			J[1] = -b[0] / b[3] * g / u * e
			J[2] = b[0] / b[3] * g / u * e * x
			J[3] = b[0] * g * math.ln(u) / (b[3] * b[3])
		case "MGH09":
			den := x * x + x * b[2] + b[3]
			num := x * x + x * b[1]
			J[0] = num / den
			J[1] = b[0] * x / den
			J[2] = -b[0] * num * x / (den * den)
			J[3] = -b[0] * num / (den * den)
		case "Eckerle4":
			z := (x - b[2]) / b[1]
			e := math.exp(-0.5 * z * z)
			J[0] = e / b[1]
			J[1] = b[0] * e * (z * z - 1) / (b[1] * b[1])
			J[2] = b[0] / b[1] * e * z / b[1]
		}
	}
}

// the Glm_Influence fields in the order of the reference keys
@(private = "file")
_dg_influence_fields :: proc(infl: ^st.Glm_Influence, res: [4][]f64) -> [15][]f64 {
	return {
		infl.hat,
		res[1],
		res[0],
		res[2],
		res[3],
		infl.std_pearson,
		infl.std_deviance,
		infl.student,
		infl.predictive,
		infl.sigma,
		infl.cooks_distance,
		infl.dffits,
		infl.covratio,
		infl.dfbeta,
		infl.dfbetas,
	}
}

stats_diagnostics_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println(
		"\n=== Statistics: regression diagnostics, nonlinear least squares, model selection ===",
	)
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// ---- influence measures vs mpmath
	{
		worst := 0.0
		all_ok := true
		flags_ok := true
		for c in DG_INFLUENCE_CASES {
			p := strings.split(c, "|", context.temp_allocator)
			h := strings.fields(p[1], context.temp_allocator)
			fam, _ := strconv.parse_int(h[0])
			link, _ := strconv.parse_int(h[1])
			alpha, _ := strconv.parse_f64(h[2])
			o := st.Glm_Options {
				link  = st.Link(link),
				alpha = alpha,
			}
			if p[3] != "-" {o.trials = _dg_nums(p[3])}
			if p[4] != "-" {o.offset = _dg_nums(p[4])}
			fit, ok := st.glm(
				_dg_nums(p[2]),
				_dg_cols(p[5]),
				{"x1", "x2"},
				st.Family(fam),
				o,
				context.temp_allocator,
			)
			if !ok {all_ok = false; continue}
			res: [4][]f64
			for k, i in st.Glm_Residual {res[i], _ = st.glm_residuals(&fit, k, context.temp_allocator)}
			infl, iok := st.glm_influence(&fit, context.temp_allocator)
			if !iok {all_ok = false; continue}
			got := _dg_influence_fields(&infl, res)
			for g, i in got {worst = max(worst, _dg_err(g, _dg_nums(p[6 + i]), 1e-6))}
			want_flags := _dg_nums(p[21])
			for f, i in infl.flags {flags_ok &&= f64(transmute(u8)f) == want_flags[i]}
		}
		expect(
			&passed,
			&total,
			all_ok && flags_ok && worst <= 1e-9,
			fmt.tprintf(
				"glm_residuals + glm_influence (hat, standardized / studentized / PRESS residuals, σ_(i), Cook's distance, DFFITS, covratio, DFBETA(S), flags) on %d GLMs vs 50-digit mpmath and exact leave-one-out refits (worst %.1e)",
				len(DG_INFLUENCE_CASES),
				worst,
			),
		)
	}

	// ---- R's published influence.measures example
	{
		cols := make([][]f64, 4, context.temp_allocator)
		for i in 0 ..< 4 {cols[i] = _dg_nums(DG_LCS[i + 1])}
		fit, ok := st.glm(
			_dg_nums(DG_LCS[0]),
			cols,
			{"pop15", "pop75", "dpi", "ddpi"},
			.Gaussian,
			{},
			context.temp_allocator,
		)
		infl, iok := st.glm_influence(&fit, context.temp_allocator)
		table := _dg_nums(DG_LCS_DFBETAS_1000)
		bad := 0
		for v, i in infl.dfbetas {if abs(1000 * v - table[i]) > 0.5 + 1e-9 {bad += 1}}
		flagged := make([dynamic]int, 0, 4, context.temp_allocator)
		for f, i in infl.flags {if f != {} {append(&flagged, i + 1)}}
		// R's summary(inflm.SR): starred measures of Chile, United States, Zambia, Libya
		flags_ok :=
			slice.equal(flagged[:], []int{7, 44, 46, 49}) &&
			infl.flags[6] == {.Covratio} &&
			infl.flags[43] == {.Covratio, .Hat} &&
			infl.flags[45] == {.Covratio} &&
			infl.flags[48] == {.Dfbetas, .Dffits, .Covratio, .Hat}
		press := 0.0
		for v in infl.predictive {press += v * v}
		irwin, _ := st.glm(
			{0, 2, 14, 19, 30},
			{{1, 2, 3, 4, 5}},
			{"xi"},
			.Binomial,
			{trials = {40, 40, 40, 40, 40}},
			context.temp_allocator,
		)
		ii, _ := st.glm_influence(&irwin, context.temp_allocator)
		cooks_r := []string{"0.252", "0.261", "1.29", "0.0845", "0.364"}
		cok := true
		for v, i in ii.cooks_distance {
			want, _ := strconv.parse_f64(cooks_r[i])
			cok &&=
				abs(v - want) <=
				0.5e-3 * abs(want) * 10 / math.pow(10, math.floor(math.log10(abs(want)))) // 3 significant digits
		}
		expect(
			&passed,
			&total,
			ok && iok && bad == 0 && flags_ok && _dg_printed(press, "798.939") && cok,
			fmt.tprintf(
				"R's influence.measures example: LifeCycleSavings DFBETAS (%d values, 3 decimals, %d differ), influential rows 7, 44, 46, 49 with R's starred measures, PRESS %.3f; Irwin's Cook's distances (0.252 0.261 1.29 0.0845 0.364)",
				len(table),
				bad,
				press,
			),
		)
	}

	// ---- VIF and GVIF
	{
		worst := 0.0
		all_ok := true
		for c in DG_VIF_CASES {
			p := strings.split(c, "|", context.temp_allocator)
			v, ok := st.vif(_dg_cols(p[0]), context.temp_allocator)
			all_ok &&= ok
			worst = max(worst, _dg_err(v, _dg_nums(p[1]), 0))
		}
		p := strings.split(DG_GVIF, "|", context.temp_allocator)
		fit, fok := st.glm(
			_dg_nums(p[0]),
			{_dg_nums(p[1]), _dg_nums(p[2]), _dg_nums(p[3]), _dg_nums(p[4])},
			{"x1", "g[T.b]", "g[T.c]", "x2"},
			.Gaussian,
			{},
			context.temp_allocator,
		)
		g, gok := st.glm_vif(&fit, context.temp_allocator)
		want := _dg_nums(p[5])
		terms_ok := gok && len(g.terms) == 3 && g.terms[1] == "g" && g.df[1] == 2
		for t in 0 ..< len(g.terms) {
			worst = max(worst, abs(g.gvif[t] - want[2 * t]) / want[2 * t])
			worst = max(worst, abs(g.gvif_adjusted[t] - want[2 * t + 1]) / want[2 * t + 1])
		}
		_, bad := st.vif({{1, 2, 3, 4}, {5, 5, 5, 5}})
		expect(
			&passed,
			&total,
			all_ok && fok && terms_ok && worst <= 1e-13 && !bad,
			fmt.tprintf(
				"vif (columns near 1e5) and glm_vif (car's GVIF, a 3-level factor as one term with 2 df) vs mpmath (worst %.1e); a constant column -> false",
				worst,
			),
		)
	}

	// ---- nls: NIST StRD
	{
		worst_lre := 15.0
		n_conv := 0
		all_ok := true
		boxbod1_flagged := false
		for c in DG_NIST {
			p := strings.split(c, "|", context.temp_allocator)
			d := _Dg_Data {
				name = p[0],
				x    = _dg_nums(p[4]),
			}
			si, _ := strconv.parse_int(p[1])
			an := p[2] == "1"
			o := st.Nls_Options{}
			if an {o.jacobian = _dg_jacobian}
			r, ok := st.nls(
				_dg_nums(p[3]),
				_dg_model,
				_dg_nums(p[5]),
				nil,
				&d,
				o,
				context.temp_allocator,
			)
			if !ok {all_ok = false; continue}
			if p[0] == "BoxBOD" && si == 1 {
				// a start in a flat region: R's nls and MINPACK fail too
				boxbod1_flagged = !r.converged
				continue
			}
			if !r.converged {all_ok = false; continue}
			n_conv += 1
			cert, cse := _dg_nums(p[6]), _dg_nums(p[7])
			tail := _dg_nums(p[9])
			for v, i in r.params {worst_lre = min(worst_lre, _dg_lre(v, cert[i]))}
			for v, i in r.std_errors {worst_lre = min(worst_lre, _dg_lre(v, cse[i]))}
			worst_lre = min(worst_lre, _dg_lre(r.rss, tail[0]))
			worst_lre = min(worst_lre, _dg_lre(r.sigma, tail[1]))
		}
		expect(
			&passed,
			&total,
			all_ok && boxbod1_flagged && worst_lre >= 9,
			fmt.tprintf(
				"nls on %d NIST StRD problems / starts (lower to higher difficulty, numerical and analytic Jacobians): parameters, standard errors, RSS and residual SD to at least %.1f correct digits of the certified values; BoxBOD from start 1 reported as not converged",
				n_conv,
				worst_lre,
			),
		)
	}

	// ---- nls: R's published examples
	{
		ok_all := true
		// DNase1 (coef(summary(fm1DNase1)), 5 digits)
		dp := strings.split(DG_DNASE1, "|", context.temp_allocator)
		dd := _Dg_Data {
			name = "logis",
			x    = _dg_nums(dp[1]),
		}
		f1, ok1 := st.nls(
			_dg_nums(dp[0]),
			_dg_model,
			{3, 0, 1},
			{"Asym", "xmid", "scal"},
			&dd,
			{},
			context.temp_allocator,
		)
		sig5 :: proc(v: f64, printed: string) -> bool {
			return fmt.tprintf("%.5g", v) == printed
		}
		ok_all &&=
			ok1 &&
			sig5(f1.params[0], "2.3452") &&
			sig5(f1.std_errors[0], "0.078154") &&
			sig5(f1.statistics[0], "30.007")
		ok_all &&=
			sig5(f1.params[1], "1.4831") &&
			sig5(f1.std_errors[1], "0.081353") &&
			sig5(f1.statistics[1], "18.23")
		ok_all &&=
			sig5(f1.params[2], "1.0415") &&
			sig5(f1.std_errors[2], "0.032271") &&
			sig5(f1.statistics[2], "32.272")
		ok_all &&=
			fmt.tprintf("%.5g", f1.p_values[0]) == "2.1655e-13" &&
			fmt.tprintf("%.3g", f1.sigma) == "0.0192"
		// Puromycin, weighted.MM: (rate - pred) / sqrt(pred) fitted to 0
		pp := strings.split(DG_PUROMYCIN, "|", context.temp_allocator)
		pd := _Dg_Data {
			name = "purw",
			x    = _dg_nums(pp[1]),
			y    = _dg_nums(pp[0]),
		}
		zero := make([]f64, len(pd.x), context.temp_allocator)
		f2, ok2 := st.nls(
			zero,
			_dg_model,
			{200, 0.1},
			{"Vm", "K"},
			&pd,
			{},
			context.temp_allocator,
		)
		ok_all &&= ok2 && sig5(f2.params[0], "206.83") && sig5(f2.params[1], "0.054611")
		ok_all &&=
			fmt.tprintf("%.3g", f2.std_errors[0]) == "9.22" &&
			fmt.tprintf("%.3g", f2.std_errors[1]) == "0.00798"
		ok_all &&= fmt.tprintf("%.3g", f2.sigma) == "1.21"
		// BOD, profile.nls rows (tau printed to 4 decimals; R's profile fits stop at its 1e-5 tolerance)
		bd := _Dg_Data {
			name = "asymorig",
			x    = {1, 2, 3, 4, 5, 7},
		}
		f3, ok3 := st.nls(
			{8.3, 10.3, 19, 16, 15.6, 19.8},
			_dg_model,
			{20, -0.5},
			{"A", "lrc"},
			&bd,
			{},
			context.temp_allocator,
		)
		ok_all &&= ok3
		rows := [?][4]f64 {
			{0, 13.59751, -3.0873, 0.14033},
			{0, 17.75662, -0.6080, -0.44553},
			{0, 29.75928, 2.1841, -1.59599},
			{0, 41.42542, 2.9028, -2.12176},
			{1, -2.184153, -2.9550, 42.395076},
			{1, -0.845157, -0.5412, 20.482887},
			{1, 0.234850, 2.1335, 16.086803},
			{1, 0.779458, 3.0276, 15.265409},
		}
		for row in rows {
			j := int(row[0])
			tau, ps, pok := st.nls_profile_point(&f3, j, row[1], context.temp_allocator)
			ok_all &&= pok && abs(tau - row[2]) <= 0.5e-4 + 2e-5 * abs(row[2])
			half := 0.5e-5 if j == 0 else 0.5e-6 // R prints lrc with 5 decimals, A with 6
			ok_all &&= abs(ps[1 - j] - row[3]) <= 2e-5 * abs(row[3]) + half
		}
		// MASS wtloss: profile limits of d0 for w0 = 110, 100, 90 (R interpolates a spline: 1e-4)
		wp := strings.split(DG_WTLOSS, "|", context.temp_allocator)
		wy, wx := _dg_nums(wp[0]), _dg_nums(wp[1])
		r_ci := [3][3]f64 {
			{110, 256.2303, 267.5009},
			{100, 334.7293, 368.0151},
			{90, 457.2637, 594.8745},
		}
		d0s := [3]f64{260, 350, 500}
		worst_tau := 0.0
		for rc, i in r_ci {
			wd := _Dg_Data {
				name  = "expn2",
				x     = wx,
				extra = rc[0],
			}
			f4, ok4 := st.nls(
				wy,
				_dg_model,
				{81, 102, d0s[i]},
				{"b0", "b1", "d0"},
				&wd,
				{},
				context.temp_allocator,
			)
			lo, hi, cok := st.nls_profile_intervals(&f4, 0.95, context.temp_allocator)
			ok_all &&=
				ok4 &&
				cok &&
				abs(lo[2] - rc[1]) <= 1e-4 * rc[1] &&
				abs(hi[2] - rc[2]) <= 1e-4 * rc[2]
			crit := st.student_t_isf(st.Student_T{f4.df_resid}, 0.025)
			for lim in ([2]f64{lo[2], hi[2]}) {
				tau, _, _ := st.nls_profile_point(&f4, 2, lim, context.temp_allocator)
				worst_tau = max(worst_tau, abs(abs(tau) - crit) / crit)
			}
		}
		expect(
			&passed,
			&total,
			ok_all && worst_tau <= 1e-9,
			fmt.tprintf(
				"nls vs R's published examples: DNase1 estimates, SEs, t, p, σ; Puromycin weighted.MM; 8 BOD profile.nls rows; MASS wtloss profile limits of d0 within 1e-4 of R's spline values, exact: |τ(limit)| = t quantile (%.1e)",
				worst_tau,
			),
		)
	}

	// ---- nls: weights, bounds, anova, logLik, invalid input
	{
		c := DG_NIST[0]
		p := strings.split(c, "|", context.temp_allocator)
		y, x := _dg_nums(p[3]), _dg_nums(p[4])
		n := len(y)
		d := _Dg_Data {
			name = "Misra1a",
			x    = x,
		}
		wt := make([]f64, n, context.temp_allocator)
		yd := make([dynamic]f64, 0, 2 * n, context.temp_allocator)
		xd := make([dynamic]f64, 0, 2 * n, context.temp_allocator)
		append(&yd, ..y)
		append(&xd, ..x)
		for i in 0 ..< n {
			wt[i] = 2 if i % 2 == 0 else 1
			if i % 2 == 0 {append(&yd, y[i]); append(&xd, x[i])}
		}
		fw, ok1 := st.nls(
			y,
			_dg_model,
			{500, 1e-4},
			nil,
			&d,
			{weights = wt},
			context.temp_allocator,
		)
		dd := _Dg_Data {
			name = "Misra1a",
			x    = xd[:],
		}
		fd, ok2 := st.nls(yd[:], _dg_model, {500, 1e-4}, nil, &dd, {}, context.temp_allocator)
		werr := max(
			abs(fw.params[0] - fd.params[0]) / fd.params[0],
			abs(fw.params[1] - fd.params[1]) / fd.params[1],
		)
		slw := 0.0
		for v in wt {slw += math.ln(v)}
		nf := f64(n)
		llf := -nf * (math.ln(2 * math.PI) + 1 - math.ln(nf) - slw / nf + math.ln(fw.rss)) / 2
		// bounds: b1 <= 230 holds b1 on the bound, b2 = the fit with b1 = 230 fixed
		fb, ok3 := st.nls(
			y,
			_dg_model,
			{200, 1e-3},
			nil,
			&d,
			{lower = {0, 0}, upper = {230, 1}},
			context.temp_allocator,
		)
		ff, ok4 := st.nls(
			y,
			_dg_model,
			{230, 1e-3},
			nil,
			&d,
			{lower = {230, 0}, upper = {230, 1}},
			context.temp_allocator,
		)
		// anova: b2 fixed at 5.5e-4 against the full model
		full, _ := st.nls(y, _dg_model, {500, 1e-4}, nil, &d, {}, context.temp_allocator)
		dr := _Dg_Data {
			name = "misra_b2",
			x    = x,
		}
		red, _ := st.nls(y, _dg_model, {200}, nil, &dr, {}, context.temp_allocator)
		an, aok := st.nls_anova(&red, &full)
		fstat := (red.rss - full.rss) / (full.rss / full.df_resid)
		_, bad1 := st.nls(y[:1], _dg_model, {1, 1}, nil, &d)
		_, bad2 := st.nls(y, _dg_model, {500, 1e-4}, nil, &d, {lower = {600, 0}})
		ok :=
			ok1 &&
			ok2 &&
			werr <= 1e-13 &&
			abs(fw.log_likelihood - llf) <= 1e-12 * abs(llf) &&
			ok3 &&
			ok4 &&
			fb.converged &&
			fb.params[0] == 230 &&
			abs(fb.params[1] - ff.params[1]) <= 1e-10 * ff.params[1] &&
			aok &&
			an.df == 1 &&
			abs(an.statistic - fstat) <= 1e-12 * fstat &&
			!bad1 &&
			!bad2 &&
			len(st.nls_summary(&full, context.temp_allocator)) > 0
		expect(
			&passed,
			&total,
			ok,
			fmt.tprintf(
				"nls: integer weights = duplicated rows (%.1e), logLik.nls with weights, an active bound (converged, b2 = the fit with b1 fixed), nls_anova F; too few observations or a start outside the bounds -> false",
				werr,
			),
		)
	}

	// ---- model selection: R's drop1 / add1 / extractAIC
	{
		ok_all := true
		counts := []f64{18, 17, 15, 20, 10, 20, 25, 13, 12}
		dcols := [][]f64 {
			{0, 1, 0, 0, 1, 0, 0, 1, 0},
			{0, 0, 1, 0, 0, 1, 0, 0, 1},
			{0, 0, 0, 1, 1, 1, 0, 0, 0},
			{0, 0, 0, 0, 0, 0, 1, 1, 1},
		}
		d93, _ := st.glm(
			counts,
			dcols,
			{"outcome[T.2]", "outcome[T.3]", "treatment[T.2]", "treatment[T.3]"},
			.Poisson,
			{},
			context.temp_allocator,
		)
		edf, aic := st.glm_extract_aic(&d93)
		ok_all &&= edf == 5 && abs(aic - 56.76132) <= 5e-6
		t1, _ := st.glm_drop1(&d93, .LRT, allocator = context.temp_allocator)
		// R: <none> 5.13 56.8; outcome 2 10.58 58.2 5.45 0.065; treatment 2 5.13 52.8 0.00 1.000
		r := t1.rows
		ok_all &&=
			len(r) == 3 && r[1].term == "outcome" && r[2].term == "treatment" && r[1].df == 2
		ok_all &&= _dg_printed(r[0].deviance, "5.13") && _dg_printed(r[0].aic, "56.8")
		ok_all &&=
			_dg_printed(r[1].deviance, "10.58") &&
			_dg_printed(r[1].aic, "58.2") &&
			_dg_printed(r[1].statistic, "5.45") &&
			_dg_printed(r[1].p_value, "0.065")
		ok_all &&=
			_dg_printed(r[2].deviance, "5.13") &&
			_dg_printed(r[2].aic, "52.8") &&
			_dg_printed(r[2].statistic, "0.00") &&
			_dg_printed(r[2].p_value, "1.000")
		t2, _ := st.glm_drop1(&d93, .F, allocator = context.temp_allocator)
		ok_all &&=
			_dg_printed(t2.rows[1].statistic, "2.13") && _dg_printed(t2.rows[1].p_value, "0.23")

		// swiss, Gaussian: R prints lm's AIC = glm AIC - n (ln 2π + 1) - 2
		rows := strings.split(DG_SWISS, ";", context.temp_allocator)
		n := len(rows)
		sw := make([][]f64, 6, context.temp_allocator)
		for j in 0 ..< 6 {sw[j] = make([]f64, n, context.temp_allocator)}
		for row, i in rows {
			f := strings.fields(row, context.temp_allocator)
			for j in 0 ..< 6 {sw[j][i], _ = strconv.parse_f64(f[len(f) - 6 + j])}
		}
		names := []string {
			"Agriculture",
			"Examination",
			"Education",
			"Catholic",
			"Infant.Mortality",
		}
		lm1, _ := st.glm(sw[0], sw[1:], names, .Gaussian, {}, context.temp_allocator)
		shift := f64(n) * (math.ln(2 * math.PI) + 1) + 2
		_, a1 := st.glm_extract_aic(&lm1)
		ok_all &&= abs(a1 - shift - 190.6913) <= 5e-5
		t3, _ := st.glm_drop1(&lm1, .F, allocator = context.temp_allocator)
		want_f := [?][4]string {
			{"2105", "191", "", ""},
			{"2413", "195", "5.99", "0.0187"},
			{"2158", "190", "1.03", "0.3155"},
			{"3268", "209", "22.64", ""},
			{"2553", "198", "8.72", "0.0052"},
			{"2514", "197", "7.96", "0.0073"},
		}
		for wf, i in want_f {
			ok_all &&=
				_dg_printed(t3.rows[i].deviance, wf[0]) &&
				_dg_printed(t3.rows[i].aic - shift, wf[1])
			if wf[2] != "" {ok_all &&= _dg_printed(t3.rows[i].statistic, wf[2])}
			if wf[3] != "" {ok_all &&= _dg_printed(t3.rows[i].p_value, wf[3])}
		}
		ok_all &&= abs(t3.rows[3].p_value - 2.4e-5) <= 0.05e-5
		// add1(lm1, ~ I(Education^2) + .^2): Education:Catholic RSS 1827, AIC 186
		cand := make([dynamic][]f64, 0, 11, context.temp_allocator)
		cn := make([dynamic]string, 0, 11, context.temp_allocator)
		sq := make([]f64, n, context.temp_allocator)
		for v, i in sw[3] {sq[i] = v * v}
		append(&cand, sq)
		append(&cn, "I(Education^2)")
		for a in 0 ..< 5 {
			for b in a + 1 ..< 5 {
				pr := make([]f64, n, context.temp_allocator)
				for i in 0 ..< n {pr[i] = sw[1 + a][i] * sw[1 + b][i]}
				append(&cand, pr)
				append(&cn, strings.concatenate({names[a], ":", names[b]}, context.temp_allocator))
			}
		}
		t4, _ := st.glm_add1(&lm1, cand[:], cn[:], allocator = context.temp_allocator)
		ok_all &&= len(t4.rows) == 12
		for row in t4.rows {
			if row.term ==
			   "Education:Catholic" {ok_all &&= _dg_printed(row.deviance, "1827") && _dg_printed(row.aic - shift, "186")}
			if row.term ==
			   "I(Education^2)" {ok_all &&= _dg_printed(row.deviance, "2093") && _dg_printed(row.aic - shift, "192")}
		}
		expect(
			&passed,
			&total,
			ok_all,
			"glm_extract_aic, glm_drop1 (LRT, F) and glm_add1 vs R's published glm.D93 and swiss tables (deviances, AIC, LRT, F, p to their printed digits; lm's AIC differs by the constant n (ln 2π + 1) + 2)",
		)
	}

	// ---- model selection: MASS birthwt stepAIC
	{
		bw := make([][]f64, 9, context.temp_allocator)
		for i in 0 ..< 9 {bw[i] = _dg_nums(DG_BIRTHWT[i])}
		low, age, lwt, race, smoke, ptl, ht, ui, ftv :=
			bw[0], bw[1], bw[2], bw[3], bw[4], bw[5], bw[6], bw[7], bw[8]
		n := len(low)
		col :: proc(n: int) -> []f64 {return make([]f64, n, context.temp_allocator)}
		black, other, ptd, f1, f2 := col(n), col(n), col(n), col(n), col(n)
		for i in 0 ..< n {
			black[i] = 1 if race[i] == 2 else 0
			other[i] = 1 if race[i] == 3 else 0
			ptd[i] = 1 if ptl[i] > 0 else 0
			f1[i] = 1 if ftv[i] == 1 else 0
			f2[i] = 1 if ftv[i] >= 2 else 0
		}
		terms := [8][]string {
			{"age"},
			{"lwt"},
			{"race[T.black]", "race[T.other]"},
			{"smoke"},
			{"ptd"},
			{"ht"},
			{"ui"},
			{"ftv[T.1]", "ftv[T.2+]"},
		}
		tcols := [8][][]f64{{age}, {lwt}, {black, other}, {smoke}, {ptd}, {ht}, {ui}, {f1, f2}}
		xs := make([dynamic][]f64, 0, 11, context.temp_allocator)
		ns := make([dynamic]string, 0, 11, context.temp_allocator)
		for t, i in terms {append(&xs, ..tcols[i]); append(&ns, ..t)}
		full, _ := st.glm(low, xs[:], ns[:], .Binomial, {}, context.temp_allocator)
		s1, ok1 := st.glm_step(&full, allocator = context.temp_allocator)
		// candidates: all pairwise interactions and two squares
		cx := make([dynamic][]f64, 0, 64, context.temp_allocator)
		cn := make([dynamic]string, 0, 64, context.temp_allocator)
		for a in 0 ..< 8 {
			for b in a + 1 ..< 8 {
				for ca, ia in tcols[a] {
					for cb, ib in tcols[b] {
						pr := col(n)
						for i in 0 ..< n {pr[i] = ca[i] * cb[i]}
						append(&cx, pr)
						append(
							&cn,
							strings.concatenate(
								{terms[a][ia], ":", terms[b][ib]},
								context.temp_allocator,
							),
						)
					}
				}
			}
		}
		for v in ([2][]f64{age, lwt}) {
			m, s := 0.0, 0.0
			for u in v {m += u}
			m /= f64(n)
			for u in v {s += (u - m) * (u - m)}
			s = math.sqrt(s / f64(n - 1))
			sq := col(n)
			for u, i in v {sq[i] = ((u - m) / s) * ((u - m) / s)}
			append(&cx, sq)
		}
		append(&cn, "I(scale(age)^2)", "I(scale(lwt)^2)")
		s2, ok2 := st.glm_step(&full, cx[:], cn[:], allocator = context.temp_allocator)
		// MASS: birthwt.step$anova and birthwt.step2$anova
		P1 := [?]struct {
			ch:             string,
			df:             f64,
			dev, rdev, aic: string,
		} {
			{"", 0, "", "195.4755", "217.4755"},
			{"- ftv", 2, "1.358185", "196.8337", "214.8337"},
			{"- age", 1, "1.017866", "197.8516", "213.8516"},
		}
		P2 := [?]struct {
			ch:             string,
			df:             f64,
			dev, rdev, aic: string,
		} {
			{"", 0, "", "195.4755", "217.4755"},
			{"+ age:ftv", 2, "12.474896", "183.0006", "209.0006"},
			{"+ smoke:ui", 1, "3.056805", "179.9438", "207.9438"},
			{"- race", 2, "3.129586", "183.0734", "207.0734"},
		}
		ok := ok1 && ok2 && len(s1.path) == len(P1) && len(s2.path) == len(P2)
		if ok {
			for e, i in s1.path {
				w := P1[i]
				ok &&=
					e.change == w.ch &&
					_dg_printed(e.residual_deviance, w.rdev) &&
					_dg_printed(e.aic, w.aic)
				if i > 0 {ok &&= abs(e.df) == w.df && _dg_printed(e.deviance, w.dev)}
			}
			for e, i in s2.path {
				w := P2[i]
				ok &&=
					e.change == w.ch &&
					_dg_printed(e.residual_deviance, w.rdev) &&
					_dg_printed(e.aic, w.aic)
				if i > 0 {ok &&= abs(e.df) == w.df && _dg_printed(e.deviance, w.dev)} 	// MASS prints |Df|
			}
			ok &&= len(s2.fit.params) == 12 && s2.fit.names[11] == "smoke:ui"
		}
		// forward from the intercept-only model with BIC, keep
		null, _ := st.glm(low, nil, nil, .Binomial, {}, context.temp_allocator)
		s3, ok3 := st.glm_step(&null, xs[:], ns[:], {k = math.ln(f64(n))}, context.temp_allocator)
		s4, ok4 := st.glm_step(
			&full,
			options = {keep = {"age", "ftv"}},
			allocator = context.temp_allocator,
		)
		ok &&= ok3 && len(s3.path) == 2 && s3.path[1].change == "+ ptd"
		ok &&= ok4 && len(s4.path) == 1
		expect(
			&passed,
			&total,
			ok,
			"glm_step vs MASS's published birthwt stepAIC paths (backward; with 28 interaction terms and 2 squares as candidates, marginality respected): every change, Df, deviance and AIC; BIC forward from the null model, keep",
		)
	}

	// ---- R's family AIC, information criteria, Akaike weights
	{
		worst := 0.0
		for c in DG_FAMILY_AIC {
			p := strings.split(c, "|", context.temp_allocator)
			h := strings.fields(p[1], context.temp_allocator)
			fam, _ := strconv.parse_int(h[0])
			link, _ := strconv.parse_int(h[1])
			fit, _ := st.glm(
				_dg_nums(p[2]),
				_dg_cols(p[3]),
				{"x1", "x2"},
				st.Family(fam),
				{link = st.Link(link)},
				context.temp_allocator,
			)
			want, _ := strconv.parse_f64(p[4])
			for k in ([2]f64{2, math.ln(f64(fit.n))}) {
				_, a := st.glm_extract_aic(&fit, k)
				worst = max(worst, abs(a - (want + k * 3)) / abs(want + k * 3))
			}
		}
		aic, aicc, bic, hqic := st.information_criteria(-100, 3, 50)
		wts, wok := st.akaike_weights({10, 12, math.nan_f64(), 10})
		ok :=
			aic == 206 &&
			abs(aicc - (206 + 24.0 / 46)) <= 1e-13 &&
			abs(bic - (200 + 3 * math.ln(f64(50)))) <= 1e-13 &&
			abs(hqic - (200 + 6 * math.ln(math.ln(f64(50))))) <= 1e-13 &&
			wok &&
			abs(wts[0] - 1 / (2 + math.exp(-1.0))) <= 1e-15 &&
			wts[2] == 0 &&
			wts[0] == wts[3]
		expect(
			&passed,
			&total,
			ok && worst <= 1e-12,
			fmt.tprintf(
				"glm_extract_aic = R's family AIC for Gamma (log, inverse), inverse Gaussian and Gaussian with a log link (dispersion deviance / n), AIC and BIC (worst %.1e); information_criteria, akaike_weights",
				worst,
			),
		)
	}

	fmt.printf(
		"Regression diagnostics, nonlinear least squares, model selection: %d/%d passed\n",
		passed,
		total,
	)
	record_failures(total - passed)
}

// ---- generated by scratchpad r18/test/gen_diag.py: do not edit by hand
@(private = "file")
DG_INFLUENCE_CASES := [?]string {
	"gaussian identity|0 1 0.0|1.839 0.9896 0.4692 -0.2623 0.0132 0.9794 -0.2744 0.2395 0.4074 0.8583 -0.3896 -0.2628 0.8632 -0.8265 -0.8941 0.8584 0.9464 -0.2693 -0.8413 0.6628 0.7711 -0.5865 1.2626 -0.391 0.6259 1.166 0.6011 1.2688 0.4814 0.4178|-|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.3438818116092997 0.039498684849950914 0.049149402576807284 0.09342834600869374 0.04019238384344934 0.044671183146250994 0.1218123507851498 0.03971245120203016 0.04577472678575988 0.037091797629087174 0.21617844479558046 0.051699764174792474 0.10710351563760898 0.22425709264087998 0.13958833234706222 0.10391416156077792 0.06597504744050628 0.09227475872027413 0.2710203400338857 0.03559706486949204 0.03726759487488243 0.04238058166474816 0.0458287793032536 0.121348971777993 0.0533796939403447 0.054501767201052626 0.16710379355947005 0.18283151537148337 0.034828229673643143 0.0977074119757897|0.04366713650027375 0.7016451669339331 -0.06400740278955665 -0.9073806667742651 -0.1210823542322975 0.9144274033560631 0.18362237560840292 -0.32533527963260384 0.26635196852925336 0.6369883320867865 -0.7089475026576435 -0.2648855009128488 0.2203742443573753 -0.012403361289156875 -0.5542840904876298 0.35931524731562364 0.8497612006378151 -0.5194343876024954 -0.8844079034024037 0.3786073172407388 0.24251351360615406 -0.7247299816374645 0.6867335280308265 -0.08476421291901756 -0.12097945523515291 0.43419033148357816 -0.3186903503767909 -0.14069231173429692 0.04756927899904192 -0.2137422830022422|0.04366713650027375 0.7016451669339331 -0.06400740278955665 -0.9073806667742651 -0.1210823542322975 0.9144274033560631 0.18362237560840292 -0.32533527963260384 0.26635196852925336 0.6369883320867865 -0.7089475026576435 -0.2648855009128488 0.2203742443573753 -0.012403361289156875 -0.5542840904876298 0.35931524731562364 0.8497612006378151 -0.5194343876024954 -0.8844079034024037 0.3786073172407388 0.24251351360615406 -0.7247299816374645 0.6867335280308265 -0.08476421291901756 -0.12097945523515291 0.43419033148357816 -0.3186903503767909 -0.14069231173429692 0.04756927899904192 -0.2137422830022422|0.04366713650027375 0.7016451669339331 -0.06400740278955665 -0.9073806667742651 -0.1210823542322975 0.9144274033560631 0.18362237560840292 -0.32533527963260384 0.26635196852925336 0.6369883320867865 -0.7089475026576435 -0.2648855009128488 0.2203742443573753 -0.012403361289156875 -0.5542840904876298 0.35931524731562364 0.8497612006378151 -0.5194343876024954 -0.8844079034024037 0.3786073172407388 0.24251351360615406 -0.7247299816374645 0.6867335280308265 -0.08476421291901756 -0.12097945523515291 0.43419033148357816 -0.3186903503767909 -0.14069231173429692 0.04756927899904192 -0.2137422830022422|0.04366713650027375 0.7016451669339331 -0.06400740278955665 -0.9073806667742651 -0.1210823542322975 0.9144274033560631 0.18362237560840292 -0.32533527963260384 0.26635196852925336 0.6369883320867865 -0.7089475026576435 -0.2648855009128488 0.2203742443573753 -0.012403361289156875 -0.5542840904876298 0.35931524731562364 0.8497612006378151 -0.5194343876024954 -0.8844079034024037 0.3786073172407388 0.24251351360615406 -0.7247299816374645 0.6867335280308265 -0.08476421291901756 -0.12097945523515291 0.43419033148357816 -0.3186903503767909 -0.14069231173429692 0.04756927899904192 -0.2137422830022422|0.10439999320188562 1.3864536369565061 -0.12711911441649573 -1.8455475919389908 -0.23934565936654006 1.8117972183864939 0.37946238718005093 -0.6429353537434405 0.5280405182492094 1.2571173763643133 -1.5507517180305106 -0.5267712363022495 0.4516448629209029 -0.02727201848661432 -1.157220352073954 0.7350851255361899 1.7027639760770492 -1.055820977662695 -2.0060035847075546 0.7466147004011987 0.47865207279009886 -1.434222566040755 1.3614819554513162 -0.17512216517810641 -0.24080223395411945 0.8647420596590706 -0.6762546538762121 -0.30140562724512127 0.0937693830544985 -0.43576620275785216|0.10439999320188562 1.3864536369565061 -0.12711911441649573 -1.8455475919389908 -0.23934565936654006 1.8117972183864939 0.37946238718005093 -0.6429353537434405 0.5280405182492094 1.2571173763643133 -1.5507517180305106 -0.5267712363022495 0.4516448629209029 -0.02727201848661432 -1.157220352073954 0.7350851255361899 1.7027639760770492 -1.055820977662695 -2.0060035847075546 0.7466147004011987 0.47865207279009886 -1.434222566040755 1.3614819554513162 -0.17512216517810641 -0.24080223395411945 0.8647420596590706 -0.6762546538762121 -0.30140562724512127 0.0937693830544985 -0.43576620275785216|0.10246910382727542 1.411717417408282 -0.12478019220187771 -1.9373654836885426 -0.23512107678914473 1.8969802412588668 0.37336592283304476 -0.6358026033548424 0.5208661824348481 1.2713867169024418 -1.5944247912785123 -0.5196011288208583 0.4448858851942728 -0.026762584793561667 -1.1648427303709674 0.72867230339234 1.7685903323095542 -1.0581587932355048 -2.133937245600072 0.7403403298997439 0.4717101218744213 -1.4642958549767109 1.3843979257747874 -0.1719462447791332 -0.2365550122672804 0.8605779804613253 -0.669305753275068 -0.29627022207470083 0.09203151624942407 -0.4291320367117539|0.06655376618559944 0.7304989132933383 -0.06731594107740675 -1.0008923870268798 -0.12615273331249355 0.957186036078772 0.2090924141014415 -0.3387894386841097 0.27912902330920836 0.6615255021385914 -0.9044756398320163 -0.2793266213651696 0.24680827869396582 -0.015989010239722247 -0.6442080126593659 0.40098306646768256 0.9097842603768004 -0.5722374612720786 -1.213213415918236 0.3925820872678117 0.25190126801085166 -0.7568037654221259 0.719717293013057 -0.09647085156269841 -0.12780145794540868 0.4592185542200852 -0.38262912943108224 -0.17217050630416247 0.049285816744264244 -0.23688799602164867|0.5261029502306694 0.5071317288553281 0.5260516815833968 0.49190008292646603 0.5256506412469688 0.4931851439356378 0.5248041516336723 0.5221655435225991 0.5234850603201199 0.510577137863436 0.5022285963045047 0.523498174658885 0.5242176659905501 0.5262019232634043 0.5129936320750245 0.5209170557396532 0.49715339751777854 0.5152317838160255 0.4854150820577521 0.5207488665304763 0.5239718474924983 0.5057675052543663 0.5078250905295032 0.5259102404720303 0.5256438188585393 0.5188711907144488 0.5217337285563706 0.5253231721860147 0.5261234825773392 0.5243554798909694|0.0019041748069065407 0.026349605636090633 0.00027842384207336186 0.11700536292750931 0.0007996306463603496 0.051164943567653554 0.006657638560623571 0.005698214014297725 0.004458492992975844 0.02029193205936477 0.22108459021716698 0.005042728128821762 0.008155967915332922 7.167070631797222e-05 0.07241919601362458 0.020887147757551967 0.06826669613733055 0.037773551943761904 0.49868766930834085 0.006858473819574522 0.0029562721273081283 0.030344907440146746 0.02967662445160236 0.0014118243264512982 0.0010899335761930806 0.014368180458643357 0.030584029525419814 0.006775181090858817 0.00010576151205840685 0.006854344901403765|0.07418336041147673 0.2862794069218297 -0.028369300661021796 -0.6219419062082326 -0.04811398725179248 0.41020419354582444 0.13905502166597108 -0.12929597338987014 0.11408106962000711 0.2495308048813526 -0.8373396013439927 -0.12132252423593753 0.1540813000094577 -0.014389385352494828 -0.46917915368730406 0.2481388838566772 0.4700432960526651 -0.3373767096365595 -1.3011425552333762 0.14223590533554634 0.09280857043703515 -0.30804617285916075 0.3034009441825838 -0.06390024673532588 -0.056173603708633946 0.20661657639728467 -0.2997935402943897 -0.1401385849631143 0.017482356478498322 -0.14121505450025215|1.7047594924523837 0.9342164418165861 1.1756524867764764 0.82428996014588 1.159363893334278 0.7945620330797573 1.2549228247529445 1.1134449134667956 1.1376157806108351 0.9705190667964274 1.0799712458265107 1.1448957493698328 1.2259974673524228 1.4435025131343364 1.1173425175815566 1.1762039153892885 0.8527166889922421 1.0871318905118021 0.946640227822258 1.0907676465219849 1.1338690509219689 0.9220051914097257 0.9481551002253423 1.2702058666777143 1.1754233827888283 1.0887230005372772 1.277389577124742 1.3566521606911024 1.1591570403829357 1.2151454015859604|0.0010356191994245003 0.0058737187714635215 -0.001924861514075552 0.024513646975342293 -0.007742014647046901 -0.004279310999803302 -0.0020086821185487363 0.00016106839426226208 0.0012545210082146236 -0.031587648569036064 -0.035458220858553574 -0.0145883038182702 -0.004618388233601441 0.0010762332106562223 -0.0013129118161395628 0.03560972378036785 -0.014755771727668015 0.00841151290375568 0.009218102350793496 -0.00906047087809888 0.00503929645981772 -0.010419874467403521 -0.004266211142560623 0.001466382233542713 0.010356498601596053 -0.0006585437404208853 0.004707927265768736 0.02305147824002199 -0.006649424973438571 0.0005258889370457351 -0.02681432978327734 0.03963303897108517 0.04229061171745463 -0.0105549700228588 0.005920958532798536 -0.0021930408193144143 0.006644592777593796 -0.002777495229604832 -0.009551799805771399 -0.0008093020607352838 0.0007027340770381731 -0.0008888796399402207 -0.026342220386543526 0.03438730089421411 -0.001224340301618558 0.013613777307252866 0.01296032190419869 0.009712080119443623 0.03498058749928674 0.0026120198650017696 0.02445030697636018 -0.021272629774902446 -0.010587296758604208 -0.01768282499732294 -0.05136648835579605 -0.03856916646891461 -0.07867531184368272 0.013635659873624048 0.00017181095167421661 0.0027974371717738606 0.007772781689599485 0.0017376385659990223 -0.0019079379069855303 -0.027909866784666615 0.003872902666455706 -0.010566018246178475 0.022388047260100585 0.013046158377393832 0.0007302179767809477 -0.003930624204648462 0.004692424644347355 -0.00041408727298924004 -0.0035999664460135434 -0.002606841077274332 0.0015143411383387114 0.013187233707771945 0.010600549210672956 -0.003402219453042134 -0.008639864175120339 0.0013074055096386587 0.020956553090502705 -0.0031083683220530633 -0.007208760973217753 0.00812153785577498 0.001577763830138734 4.5892944300805594e-05 -0.00028788828848991813 -0.0064556327338118474 0.0023802200963648503 0.008598903282941387|0.010537266198936794 0.06809399905286466 -0.0241752389019521 0.2587532062151605 -0.09311070907061825 -0.05575644676731647 -0.020440023736544893 0.0018674472556059962 0.01575765354528834 -0.34374706391266563 -0.43964938857290137 -0.19596112592858525 -0.04703182541166432 0.012487503398815745 -0.016503664291796498 0.3865068671031693 -0.18248130183373965 0.1126953902886819 0.09402489550308799 -0.1052979546390624 0.06344752257425118 -0.10682007340078456 -0.04983111029019082 0.018555856370062258 0.10590275410462381 -0.007672674292654843 0.05942476531063159 0.24167738438459016 -0.0794308397911369 0.0068057296427791346 -0.2858012372972144 0.48130720785343345 0.5563967086348879 -0.10792956533836615 0.06898319042670904 -0.02768047676434232 0.06785085316248865 -0.03231529298277694 -0.12039697673919374 -0.008232975266319525 0.008145261117553091 -0.011161756657427928 -0.2748773784781388 0.408839212586334 -0.015770018170435357 0.13989708345360397 0.1517447378900462 0.12319290649579437 0.3766476681467114 0.032044425682586884 0.3249645050868199 -0.22101264964890505 -0.12532821920397874 -0.22677283279230034 -0.5664547279836016 -0.4846111652305995 -1.0709451528242961 0.14016720775221128 0.0020122824457130756 0.03549555985832839 0.07940852190496021 0.020226368816304324 -0.024060148625105002 -0.29539656167094686 0.04670378601154878 -0.1380392069625726 0.23599383399485052 0.15668770530697199 0.00950124218274724 -0.04000815207209879 0.054419194365093924 -0.005202622054709197 -0.03666109957510546 -0.03024749561565971 0.019035933593838733 0.1360481812933625 0.12460493327807873 -0.0433256201572675 -0.08864548024018207 0.015283676118862086 0.2654073592678066 -0.03167411664749151 -0.08369518928692116 0.1021536143692922 0.016052877999473806 0.0005320159630785023 -0.0036155829863485033 -0.06590397343388663 0.02768584193709375 0.10835757462109905|20.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0",
	"gaussian log|0 2 0.0|3.0744 1.3194 1.1524 1.553 1.2086 1.3218 0.7696 1.4035 1.0196 1.2427 1.1657 1.1232 1.3737 0.6353 0.8727 1.6386 1.0473 1.1815 1.0154 1.1307 1.532 1.3099 1.5182 0.8748 1.547 1.2058 1.8527 2.0616 1.4206 1.1938|-|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.7052217226058434 0.04083766179295181 0.04979121701664717 0.0957810689360752 0.04148245243948813 0.04186048110728221 0.051185811132867076 0.03737459757258665 0.04717956198964491 0.03904825652279264 0.1611103308749696 0.04327467437887563 0.11384432779865268 0.06466843367254525 0.057691477097963094 0.10990047822083407 0.06272657610800615 0.09144306598617274 0.22563340938141246 0.03959180001743309 0.03678203735682401 0.0439805560188633 0.042803850665674166 0.0545891403120333 0.043428710254691964 0.04446301483773635 0.21711193187579758 0.25727400178926324 0.03685494566593788 0.10306440657013424|0.13903691933518614 0.11584379389207093 -0.217851775796857 -0.0005281308650746391 0.08330829463341 0.24661502676003538 -0.02938826525592203 -0.028175856743557635 -0.12287817710346724 0.07452802070964304 0.021001866961461224 0.09061030106926489 -0.04334260529017887 -0.041256222260200585 0.04504458294319873 0.19552402082399506 -0.08334873103516789 -0.07008957882016793 -0.15142837145225724 -0.09686026892114026 0.13971585459137853 0.1750263619091166 0.06358771457520153 0.026361711246276547 -0.03464801507447734 -0.3730717735259148 0.21666804315125157 -0.18084113764268106 0.10356510608232015 -0.21916131183467147|0.13903691933518614 0.11584379389207093 -0.217851775796857 -0.0005281308650746391 0.08330829463341 0.24661502676003538 -0.02938826525592203 -0.028175856743557635 -0.12287817710346724 0.07452802070964304 0.021001866961461224 0.09061030106926489 -0.04334260529017887 -0.041256222260200585 0.04504458294319873 0.19552402082399506 -0.08334873103516789 -0.07008957882016793 -0.15142837145225724 -0.09686026892114026 0.13971585459137853 0.1750263619091166 0.06358771457520153 0.026361711246276547 -0.03464801507447734 -0.3730717735259148 0.21666804315125157 -0.18084113764268106 0.10356510608232015 -0.21916131183467147|0.047366174307709986 0.09625125382942243 -0.1589866764961259 -0.0003399557784515637 0.07403262126265331 0.22936985997570736 -0.03678184841239032 -0.019680332395662175 -0.10755406936087052 0.06379884300504918 0.018347078898183326 0.08775053747204088 -0.03058666346965854 -0.06097973960297659 0.05442431960800826 0.13549114782967914 -0.07371761781296814 -0.0560004493535645 -0.12977775922930854 -0.07890469525074101 0.10035010098486277 0.1542254186144908 0.043714545251920284 0.031070864664770652 -0.02190627418000194 -0.23629010270591894 0.13243509226347133 -0.08064476458578819 0.0786350510230243 -0.15510779382211085|0.13903691933518614 0.11584379389207093 -0.217851775796857 -0.0005281308650746391 0.08330829463341 0.24661502676003538 -0.02938826525592203 -0.028175856743557635 -0.12287817710346724 0.07452802070964304 0.021001866961461224 0.09061030106926489 -0.04334260529017887 -0.041256222260200585 0.04504458294319873 0.19552402082399506 -0.08334873103516789 -0.07008957882016793 -0.15142837145225724 -0.09686026892114026 0.13971585459137853 0.1750263619091166 0.06358771457520153 0.026361711246276547 -0.03464801507447734 -0.3730717735259148 0.21666804315125157 -0.18084113764268106 0.10356510608232015 -0.21916131183467147|1.7169684601552895 0.7930610719454082 -1.4984129008095417 -0.003723785623752968 0.570516395466145 1.6892155794422148 -0.20228481613966753 -0.19254329109846752 -0.8440130218443287 0.5097400031598024 0.1537394769939889 0.6211033297810893 -0.30870233987343065 -0.28601353231621496 0.3111185671055201 1.3895070515022712 -0.5772258341722002 -0.4930117794570727 -1.1537557204030116 -0.6626705342901968 0.9544722894585765 1.2001900509355952 0.43576531969837357 0.18177879687035325 -0.23751968466011925 -2.5588719887858256 1.6418177373239606 -1.4068987270355144 0.7075343418341691 -1.5515407315770404|1.7169684601552895 0.7930610719454082 -1.4984129008095417 -0.003723785623752968 0.570516395466145 1.6892155794422148 -0.20228481613966753 -0.19254329109846752 -0.8440130218443287 0.5097400031598024 0.1537394769939889 0.6211033297810893 -0.30870233987343065 -0.28601353231621496 0.3111185671055201 1.3895070515022712 -0.5772258341722002 -0.4930117794570727 -1.1537557204030116 -0.6626705342901968 0.9544722894585765 1.2001900509355952 0.43576531969837357 0.18177879687035325 -0.23751968466011925 -2.5588719887858256 1.6418177373239606 -1.4068987270355144 0.7075343418341691 -1.5515407315770404|1.7851438561314634 0.7874619202452738 -1.5356379213284606 -0.003654176954623619 0.5632569640282352 1.7528477737504387 -0.1986540476763259 -0.18907388424010754 -0.8393826829726344 0.5026357202442802 0.15093166583201192 0.613894260904943 -0.3034677154593762 -0.28109316013134805 0.3058514836525698 1.4150656338135301 -0.5699633074458162 -0.48598823131378793 -1.1611741375511935 -0.6556366223075797 0.9528431723516285 1.210487048032711 0.4291311609367519 0.17849001728175914 -0.23332356125513087 -2.88513070805157 1.6981218758044596 -1.4341690252233577 0.7008357019210909 -1.5953154115856618|0.47166609617328015 0.12077600347467404 -0.2292672723071153 -0.000584074107421339 0.08691368754326398 0.2573894739724734 -0.03097367809287411 -0.029269803884779812 -0.12896257490032115 0.0775564654682483 0.025035314814838956 0.09470879325833562 -0.04891082532091586 -0.044108660228577165 0.04780237241670539 0.2196653475705435 -0.08892680503952126 -0.07714384888410444 -0.19555127156414592 -0.10085322982758628 0.14505113069941394 0.18307824491545602 0.0664312268905627 0.027883867607547096 -0.03622104849467367 -0.39043153673697095 0.2767548158836902 -0.243482977677281 0.1075280463895723 -0.24434453648628496|0.1434528492543914 0.15020941400545798 0.14553342696939495 0.15199005678997363 0.1510711865844069 0.1437344784790284 0.15187487983386488 0.15188571337394274 0.14997166832281605 0.15125698840072505 0.1519235551133161 0.1509003909403897 0.15172163241503614 0.1517596737780949 0.15171740962633612 0.1464550164481303 0.1510493785222634 0.1513044231430863 0.14819603821623617 0.15074903353987976 0.14940391525362917 0.14788017508387943 0.15145467842174268 0.15189706198604075 0.15183122366524301 0.1322827295627929 0.14420362146256194 0.14631288670652162 0.15057448532139878 0.14505633530964912|2.3508969080342137 0.00892607971569231 0.03921709800594054 4.896143876508148e-07 0.004695473140878462 0.041555103079977666 0.0007358236370125684 0.00047979391325444104 0.011757632457873311 0.00351946174136531 0.0015131015890046463 0.005816383030012047 0.004080937685834605 0.0018852921495087277 0.001975373141397388 0.07946232536098466 0.007432853018729456 0.008154399207156446 0.1292895066330877 0.006034252140384716 0.011596224167133887 0.02208883343134498 0.0028305183240515844 0.0006359908432836046 0.0008537634356554997 0.10156107077879226 0.24917969471055393 0.22854498417207703 0.006385249475123373 0.09220459323856003|2.7611393280467564 0.16248524767139783 -0.3515245643940836 -0.0011893032795505208 0.1171760214350367 0.3663801469371488 -0.046140428991169845 -0.03725556463344451 -0.18678045344256686 0.10132191354356965 0.0661438754406405 0.13056201452809027 -0.10877101544852419 -0.0739117786157934 0.07567803748170879 0.49722973381968094 -0.14744822124323487 -0.1541789445859831 -0.6267953321217276 -0.13311834147642837 0.1861988654689659 0.2596313563118466 0.09074673329434757 0.0428900710578412 -0.049715108490104416 -0.6223593175435248 0.8942539467639139 -0.8440807119736916 0.13709393928042185 -0.5407795809482939|2.6855862879245467 1.0878532392134226 0.9083160994316555 1.238502775234249 1.1265988151923292 0.8360196933263611 1.1749355084733626 1.15857392431457 1.0847353359763379 1.1320630919458001 1.3314515190125926 1.121074398517683 1.2504160358193228 1.186457620851901 1.1757064781186992 1.007085770572468 1.1511366186164578 1.1996018125029855 1.2426604323595958 1.1100713029320626 1.0488824405502404 0.9937394409956669 1.1454462958368756 1.180198808223991 1.1633991093490188 0.5093905694436317 1.0433663952388945 1.1999036184685081 1.0992491568984801 0.9434925275488307|-0.006860293651636688 0.033250384600357175 -0.007867871879863965 0.0037030007447458628 -0.0014800463388074175 5.056711813439918e-05 -0.006279826688346972 0.0025158236493898253 0.0019312123961701918 -1.796364727301593e-05 -6.939923587477629e-06 -1.3375206628527983e-05 0.002875410097748902 -0.0008256147636498424 0.0009255238580048458 0.008479505852507624 -0.0030498956271098956 0.0022424642370235857 -0.001030263282738566 0.0004984086345768142 -0.00036284642654925154 -0.0008475799918232339 7.267549137392802e-05 -0.00011577696687970787 -0.004368778903201726 0.00085792811424479 -0.001980996374182563 0.00246005822955508 -0.0008677346620624537 0.00036747403627870857 0.0006433583094533254 -0.000706487290757434 -0.0007012696375553083 0.0031096687624459418 -0.0012870572548063966 0.0007036067001570082 -0.0011566884295954938 0.0008614020655598726 0.0012350396073359854 -0.0015028349281879037 0.0005501291531166644 -0.0009548671030271675 0.001504938614732695 -0.0009937578308215828 6.849492001294224e-05 0.007348892033628389 0.0022570588912306662 0.0062931248201266565 -0.003126951271053054 0.00033442638034335677 -0.00194275340694249 -0.0027400175133884684 -0.0002462940986158584 -0.002182348605499968 -0.007844371844845299 -0.0021485307232057566 -0.009636986432715867 -0.0032579173503111433 0.0006699810389404389 -0.0010225988260012125 0.004187120147307626 -0.000804634270867819 0.00011835935661045015 0.006136317487604628 -0.001453210981034843 0.0024216663818439716 0.001964490933196877 5.6661093582600706e-05 0.0005880932481453296 0.000887927035602645 -0.0005503856381591372 7.977414665398316e-05 -0.0009321591549148534 -3.534215812509749e-05 4.9181072197801715e-05 -0.010371294694249184 -0.0011443692219885262 -0.001093398155850753 0.004707952734270694 -0.004794533170629857 -0.011842545834573386 -0.0007671453223132923 -0.0033794777307035633 0.010316519411350237 0.0032094645202072765 -0.0008536243433264046 0.000161181196934444 -0.005886016204960915 0.0040902019980083104 0.005666365059147299|-0.29196247028347266 2.3718522783465277 -0.4907483577818075 0.15050473029075664 -0.10082733858618785 0.003012186140589178 -0.26343799016286484 0.17689582454625263 0.11873480372349227 -0.000721560654533976 -0.00046723961144806074 -0.0007874012085473234 0.11620147891897614 -0.055923707141848994 0.05481718533730347 0.3601663121362722 -0.2171321648835845 0.13959675480165712 -0.04141481992551603 0.033581473856773056 -0.021377044304431207 -0.03406883422692633 0.004896335792319971 -0.006820496599665975 -0.17784609997960132 0.058538531011713246 -0.11819121909813618 0.0992940991734332 -0.058704533261301914 0.02173811914629259 0.025853616488454367 -0.047586019877718495 -0.04130196131677434 0.12581061010315459 -0.08727857456985011 0.041720581771942135 -0.04654385885082015 0.05809764717615171 0.07283567226432071 -0.060457251316122326 0.037094405794473644 -0.056298561902149435 0.06055874535367713 -0.06702630640731833 0.004039556604312592 0.30634522636974154 0.15770257390971595 0.38447919853907075 -0.12638504079972138 0.02265592134513405 -0.11508255380837625 -0.11055928384603032 -0.016657220109251747 -0.1290575022509396 -0.3231581259238654 -0.1483560007235945 -0.5818558542281312 -0.13194077425804404 0.04547870797691023 -0.060696200764085335 0.17109879326274754 -0.05511079679003547 0.007088451485838309 0.25333276760395074 -0.10055851645118581 0.14652614070794537 0.07918826683322182 0.0038282686052855106 0.03474355504416252 0.035687934085196854 -0.03707813332958066 0.0046991958731406975 -0.03748197609163711 -0.0023819471221819583 0.0028983288157602887 -0.47865580384676815 -0.0885244350605765 -0.07395813374622746 0.19931933482352043 -0.3402281965842973 -0.7348177888461342 -0.03201021304768214 -0.2363562836960809 0.6309012314393635 0.13012918024190412 -0.05801169393117219 0.009577975977413855 -0.24772980136245862 0.2885414420632523 0.34952528926390847|31.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0",
	"binomial logit, trials|1 3 0.0|4.0 14.0 13.0 18.0 11.0 10.0 9.0 14.0 3.0 13.0 17.0 17.0 14.0 4.0 2.0 17.0 6.0 11.0 11.0 6.0 5.0 6.0 14.0 3.0 17.0 9.0 17.0 22.0 7.0 17.0|7.0 21.0 23.0 24.0 16.0 21.0 21.0 25.0 9.0 23.0 29.0 27.0 18.0 21.0 13.0 22.0 8.0 18.0 21.0 18.0 7.0 14.0 23.0 12.0 24.0 13.0 22.0 24.0 9.0 25.0|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.07075320072766492 0.04579244085153785 0.06101268083440266 0.13401664397382934 0.038241063328391056 0.05711277371739596 0.16926246172916412 0.0636620304852702 0.024228587671532766 0.04890860683139058 0.3153231566972879 0.08706888692396414 0.09113501641848967 0.2579249838591713 0.11642103951867691 0.13165243411927352 0.03035428461055211 0.09339704766383472 0.3058140102849518 0.03776020390082473 0.016012477519445314 0.035127679002089386 0.06826283072513938 0.09468025095060655 0.08297465615230673 0.04647310603185317 0.15903781789058088 0.1823309077616927 0.018336792512269096 0.1169219273064106|-3.149989813619704 0.8333162349026803 -0.8669443663410132 0.588195693770693 1.2557275522577052 -0.2806486364032068 0.8524692553214694 -1.117000065744922 -1.214926180883779 0.08069124244871721 0.13759938436842262 1.5020028866537265 0.9028471539399884 -0.6247333096100353 -1.615508287951544 1.1693371060673659 1.2815110211499576 0.29663597149733145 0.048297811510317416 -2.1194933967101854 0.33866564509856084 -0.7860375816213863 -0.6290040953934974 -0.9387801875963011 -0.0821834623042317 -0.1646509959477841 0.24318579800887002 0.8572077911300453 0.9509127700506279 0.04541496780726399|-2.3848754004797654 0.8438305505288121 -0.8532289570803095 0.5993875822249662 1.2751380850047307 -0.2806583485879806 0.8377352363717503 -1.0936464495849398 -1.2202030588024206 0.08074503665228534 0.13778182644168802 1.5083289917500833 0.9332879467351178 -0.6435186676296423 -1.727457912863114 1.2106045721087066 1.3157904231190873 0.2978408588249379 0.048304558152476806 -2.1068601728671585 0.34399870556237766 -0.785250863356042 -0.6202389405951105 -0.9675152232281669 -0.0819668139781003 -0.16351915593014502 0.24573692644225914 0.92036367911566 0.9885841236881235 0.0454670550329216|-4.176887626430087 0.36805949655549264 -0.3793399827253518 0.26070939044235564 0.6290609621474611 -0.12249646538497325 0.3925786563792518 -0.4734588482961945 -0.81197867392407 0.033870291034806044 0.05166547482309499 0.5783758807039171 0.45558468086269077 -0.31506070679754 -0.9279381190887966 0.5241372107358564 0.907185996059359 0.14150441269876637 0.021093404351938495 -1.0121479354754892 0.26897333033131515 -0.42109396048139114 -0.2790052356788453 -0.5578575534601959 -0.037197735750123175 -0.10094657395800684 0.11978200013129062 0.4970496925699013 0.6544765448173085 0.019404184464659784|-0.3393653263025565 0.08984261070251558 -0.08614419192109007 0.055293714453373936 0.156667217128303 -0.0306184372505873 0.08814779862275866 -0.10541056747500972 -0.20198199128987268 0.008358070705972281 0.012636725704723618 0.1444666481757073 0.09940010638076098 -0.05898964559552435 -0.21634955829257307 0.11858009346500628 0.2262863547914256 0.03454658641536671 0.005266097938587263 -0.24657420242667163 0.06091651170064567 -0.10480441382706923 -0.06165478066312653 -0.13165072863088711 -0.0075655607123532006 -0.020658262319931415 0.02244203192177513 0.06159722794975825 0.15351286007893492 0.004251700048906924|-3.2677107921133963 0.8530773606682355 -0.8946668899176092 0.6320727511182969 1.2804490672248794 -0.28902343639051314 0.9352911120230388 -1.1543483360258908 -1.2299171173093015 0.08273995432348293 0.16629288617771149 1.5719971820532912 0.9470317681586887 -0.7252216444027443 -1.7186462998274554 1.2548532377426755 1.3014149882261274 0.31154102899890507 0.057968161961085146 -2.1606797944903686 0.34141008642699205 -0.8002181301387308 -0.6516385410335428 -0.9866495412871426 -0.0858210382915316 -0.16861565296412037 0.26518562326727585 0.9479759484257988 0.9597528770338661 0.048328070927708994|-2.4740026301984543 0.8638410110663594 -0.8805128991615354 0.6440995099001443 1.3002417352328246 -0.28903343839534795 0.9191256058982994 -1.1302138630019485 -1.2352591064607477 0.0827951143360323 0.1665133727668253 1.5786180876941593 0.9789623088920983 -0.7470286267168098 -1.837743063401046 1.2991386821254085 1.3362268055057176 0.31280645825880055 0.05797625943865523 -2.1478010794449385 0.3467863643584078 -0.799417219044962 -0.6425579758566486 -1.0168498055232704 -0.08559480075211169 -0.16745655919413396 0.26796753976561716 1.0178192972979672 0.9977744402876878 0.048383499242591686|-3.2677107921133963 0.8530773606682355 -0.8946668899176092 0.6320727511182969 1.2804490672248794 -0.28902343639051314 0.9352911120230388 -1.1543483360258908 -1.2299171173093015 0.08273995432348293 0.16629288617771149 1.5719971820532912 0.9470317681586887 -0.7252216444027443 -1.7186462998274554 1.2548532377426755 1.3014149882261274 0.31154102899890507 0.057968161961085146 -2.1606797944903686 0.34141008642699205 -0.8002181301387308 -0.6516385410335428 -0.9866495412871426 -0.0858210382915316 -0.16861565296412037 0.26518562326727585 0.9479759484257988 0.9597528770338661 0.048328070927708994|-3.3898312225410576 0.8733070985586556 -0.9232759044194517 0.6792228622843386 1.3056572747880495 -0.29764814771081677 1.0261595462459392 -1.1929453916344146 -1.245093026433948 0.0848406820083717 0.20096982352240386 1.6452532563961682 0.9933787418921038 -0.8418735249422213 -1.8283688953746793 1.3466233476238965 1.3216280965416862 0.32719502041433884 0.06957474254146624 -2.202666534165809 0.3441767678565797 -0.8146545035185939 -0.6750874776016824 -1.0369598018623165 -0.08961961940921162 -0.17267577557522396 0.2891756647116727 1.048355379048881 0.9686751655735378 0.05142803248272035|0.9522260432930774 1.1355325455701561 1.1343008750334829 1.1410776491116 1.11998419258767 1.1463905672517196 1.1330398141611115 1.125243719167506 1.1221602292198134 1.1476763028049033 1.1473275951023414 1.1056125009064537 1.132664659903599 1.1389449024805889 1.0971866837270865 1.1210978916340895 1.1190543436481069 1.1461636912193718 1.1477347068290407 1.0667075877570622 1.1458364151846863 1.1370116050547214 1.1406542725794797 1.1313632328240388 1.1476676003956603 1.1473145561255234 1.1466121633512696 1.132634281354175 1.1322527512676954 1.147751876062339|0.2710072988066135 0.01164143503608488 0.017336517255569686 0.020609244647825712 0.0217303684832976 0.0016866243508997262 0.05941131670745965 0.03019954217868137 0.012520176341341786 0.00011734709406453466 0.00424518199110428 0.0785610457662358 0.029977384980455615 0.06093486616280682 0.12972923788767363 0.079579264030838 0.017673284662929858 0.003332922878081003 0.000493445666188238 0.0610675621383585 0.0006322668060385867 0.007770968100133365 0.010370104751425946 0.033936104452068655 0.0002221418565384687 0.00046189501532947855 0.004433050091261397 0.06679686732897687 0.005735330474712463 0.00010308002848335583|-0.9016772684391242 0.18688045673171563 -0.22805602769212013 0.24865183277723318 0.2553254892287348 -0.07113278465446983 0.4221776286379691 -0.30099605734302254 -0.19380538956392662 0.01876276318119493 0.11285187625074224 0.4854720767445924 0.29988690358427933 -0.4275565442002034 -0.6238491112945669 0.48860801476491766 0.23026040473513804 0.09999384298167067 0.03847514780432577 -0.42802182936746985 0.0435522722497433 -0.1526856388151816 -0.176381161846377 -0.3190741502475654 -0.025815219728203092 -0.03722479074472328 0.11532194185749818 0.44765008878244467 0.13117161058757107 0.017585223497302144|0.4292849181650172 1.0803430390586233 1.0889459776410293 1.2353609100822618 0.9692418698821266 1.176338239745626 1.2206557879604365 1.0294840682175734 0.9685984023266552 1.1765380793025446 1.6304241978864156 0.9341940684920047 1.1129783837190326 1.4211202158295069 0.9177654117644817 1.08110371805351 0.9557320610167417 1.2215170141534692 1.6126013797126706 0.7091347919676434 1.1229327339784871 1.078950974737148 1.1449090521988399 1.107843681773418 1.2201715175396022 1.1706157560476633 1.3209171227446819 1.2368637227685233 1.0276592518326075 1.2678127456825912|-0.012807912038942751 -0.08044737481223593 0.031483318394991924 0.01555579281380606 -0.004008066762652042 -0.0019366491081080233 -0.014959714338739634 -0.00300355446272822 0.00944070395551201 0.012394278398614973 0.01784518722410869 0.0016398671115376345 0.02252137572690943 -0.006150553676102457 0.007090078339652382 -0.005918833227257305 0.0030643596976066985 -0.0018763463197550856 0.022113852253019067 -0.03230045673094898 0.01787364127032092 -0.0212277101038059 -0.015205700914695048 0.00564957617136304 -0.016497780182001428 0.001408085082768321 -0.0072085853079466205 0.001655171602329831 -0.0004568293901213362 0.00011151700993815807 0.00342931145775615 -0.005503570038588911 -0.004606218053819688 0.037312178477768555 -0.026967210671761395 0.012293354718355937 0.01229326414966009 -0.00042067346475439647 -0.017049401435143087 -0.019200639648670064 0.027776712017164192 -0.025810075269005982 -0.02862722933706746 0.0521585864807865 -0.010834924290574402 0.025901941436453826 0.03017084169850366 0.01058472419064286 0.017293876809922393 0.00060441315814985 0.011032066353374627 0.006305541563922565 0.0035301035739241427 0.004060805213655508 0.001696979536543419 0.0011731638070973322 0.0020877478253659514 -0.03838791578170494 -0.0034710405500481202 -0.006514360975757517 0.0032412456126582746 0.0016274344947168518 -0.0010529030376413852 -0.013319283162405115 0.002237675769770244 -0.00509657988981229 -0.011738139710829943 -0.010453901076099227 0.001647556212082868 -0.01575844415295919 0.026168721761008828 -0.006426259315416119 -0.0013925982903030766 -0.001663034496728721 0.0008399737459350674 -0.0020300240106583857 -0.002533886274344651 0.0009460921105414287 0.0031172316226596476 0.0019492662096446591 -0.007577450957242499 0.008866993246065522 0.03172057600236386 -0.025004462189307065 0.01079333283492862 0.0024103015546061484 -0.0023437837600547183 0.0007635155820092914 3.5337059024977472e-06 -0.000983169142344195|-0.14063864901051276 -0.854816716371901 0.42394960197378434 0.1708120479723187 -0.042588866038776686 -0.026078623868184256 -0.16426674447689363 -0.03191513171518675 0.12712709105429973 0.13609670055051998 0.18961916882381874 0.022082202406493112 0.2472983766956096 -0.06535447688064712 0.09547392216878631 -0.06499238176129088 0.032561235224945244 -0.025266595644240622 0.24282352157217113 -0.3432177920597962 0.24068374900341258 -0.23309314285644572 -0.16157254797151993 0.07607633792348055 -0.18115564109234927 0.014962012988411382 -0.09706971907332905 0.018174788937061467 -0.004854172061141061 0.0015016711829242608 0.037655921510756155 -0.05847976617869444 -0.06202663537627438 0.4097103694026982 -0.2865478523065265 0.16554045461099115 0.1349875027780313 -0.0044699868783219686 -0.22958466009319897 -0.21083467876076617 0.29514944165100077 -0.3475545684202425 -0.31434435578866027 0.5542260605789746 -0.14590145113597017 0.28441904030073184 0.32058895509128066 0.14253229444641832 0.1898972653236999 0.006422365830923816 0.14855613632537323 0.0692386740425263 0.03751013072281852 0.054682188593441705 0.018633865433514734 0.012465789414383342 0.02811329633302957 -0.42152261800776536 -0.03688253957709704 -0.08772139925457374 0.03559084436944181 0.017292773246251784 -0.014178232997067405 -0.14625381436518298 0.023777067409402042 -0.06862977366633681 -0.12889189946092455 -0.11108093224924781 0.02218574267104816 -0.17303728269223329 0.27806327875341824 -0.0865350356264974 -0.01529157458039051 -0.01767105130558742 0.011310959371876334 -0.022290895928222282 -0.02692453731088908 0.012739933213596023 0.034229095478695216 0.02071248868657567 -0.10203680809611977 0.09736496839768548 0.3370561026143243 -0.3367063045810165 0.1185173464347489 0.02561135233043226 -0.03156103749044057 0.00838386456947638 3.754840830104613e-05 -0.013239206913971029|4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 20.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
	"binomial probit, trials|1 4 0.0|4.0 14.0 13.0 18.0 11.0 10.0 9.0 14.0 3.0 13.0 17.0 17.0 14.0 4.0 2.0 17.0 6.0 11.0 11.0 6.0 5.0 6.0 14.0 3.0 17.0 9.0 17.0 22.0 7.0 17.0|7.0 21.0 23.0 24.0 16.0 21.0 21.0 25.0 9.0 23.0 29.0 27.0 18.0 21.0 13.0 22.0 8.0 18.0 21.0 18.0 7.0 14.0 23.0 12.0 24.0 13.0 22.0 24.0 9.0 25.0|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.09195982520286547 0.04439682510908825 0.05895975983976684 0.1344751720471357 0.03689848776238257 0.054767649655752745 0.1638415740361361 0.06130833395284724 0.023418775853412184 0.04737111000462903 0.3066373394980067 0.08307387847657684 0.09029831200109384 0.26662170062935225 0.1126029022944207 0.1308113783746455 0.02929993066364455 0.09108054623600016 0.29556082849472526 0.03664570749902178 0.015374121854943005 0.03392772869369213 0.06627496886332458 0.09103312113854874 0.08106310089186668 0.045545224110089086 0.16466423152123547 0.20894288422274826 0.01766660031269052 0.11547798075935788|-3.3342033247428575 0.842468387851702 -0.834043617217155 0.6519897867988684 1.2550361717718035 -0.2943376250971875 0.7745612588060828 -1.0657455766502895 -1.2109609145861924 0.08579339344287441 0.11348318616956007 1.473500985417443 0.9230064448605969 -0.6821541856704573 -1.6706496410661862 1.2257353750260052 1.2859157970311106 0.328638108420231 0.07971597782309228 -2.099652131896828 0.3596687009225718 -0.7836233539197527 -0.5758392137507364 -0.9908286260500172 -0.03054130775389252 -0.1240016115301245 0.2632986378082145 0.831883013419337 0.9684646933595022 0.07223055008042019|-2.4722491495976913 0.8531311223627466 -0.821577169182597 0.6654068565098575 1.274443748267963 -0.2943341995636356 0.7629047960819932 -1.0450021017668076 -1.2163640762244738 0.08585379440016933 0.11360999375999882 1.4801685617793603 0.9545165618156923 -0.7041296772780867 -1.7859488726458386 1.2698540124684545 1.3201735382124167 0.3300674539688411 0.07973197691878592 -2.0883736255433027 0.3655737550728112 -0.7828675458273403 -0.5686727064467436 -1.021544728865162 -0.030511907869747956 -0.1233717276822619 0.26627084411226687 0.8917517404817935 1.0069539510543675 0.07236085088194327|-2.280473786019646 0.23194807375316626 -0.22380005031535385 0.17432253129827377 0.3936690169410327 -0.08050636912669697 0.21781665866598932 -0.2756703546806919 -0.5066015588553154 0.022502688176983907 0.026587533673192925 0.3554686433663167 0.2832410062792955 -0.20199401984580848 -0.5909296354732769 0.336251084721039 0.5701487985072207 0.09767887721604558 0.021807657017056337 -0.6246132617366817 0.175016469796204 -0.2628127664173658 -0.15558250580015684 -0.3636614924449848 -0.008269888916966759 -0.045534783696913154 0.07639405949151598 0.2633947793098718 0.4116753285150794 0.018784098452226995|-0.3462924015821652 0.09085816960720043 -0.08304430560860242 0.06164104326544985 0.15657925138143938 -0.032110441712671856 0.08051485221623021 -0.10090522954024478 -0.20134091987761302 0.008887635275324634 0.01041489177806712 0.14174606120424743 0.1018189720074393 -0.0649141651138341 -0.22474360310447308 0.12481567088183029 0.22708100608325776 0.03831771916201371 0.00869375071303018 -0.24443498513084558 0.0648649061359186 -0.10448694549717027 -0.056657423571710025 -0.1394760547530694 -0.002825497057526031 -0.01563822065362042 0.024360054687209545 0.05939848814299344 0.156598611250974 0.006775723802704291|-3.498964598359087 0.8618165338503868 -0.8597747087633738 0.7008111897801114 1.2788517748178663 -0.3027446610101261 0.8470547571703128 -1.0999984108588745 -1.2253945396997667 0.08790062682729552 0.13628601583233133 1.538803828150348 0.9677322921128718 -0.7965600488589294 -1.7734803452617587 1.31473947835899 1.3051787707088525 0.34471106389135003 0.09497813311341995 -2.139214476216298 0.36246578987137096 -0.7972647487675071 -0.5959251789967647 -1.0392607273003618 -0.03185992755622103 -0.1269257246568588 0.28808329338492883 0.9353159395264264 0.9771344775258322 0.07680095102972505|-2.5944165397989987 0.8727241489374148 -0.8469236581624613 0.7152329380619162 1.2986276300523718 -0.30274113763456845 0.8343073313341203 -1.0785882451425515 -1.2308621024335549 0.08796251133604532 0.13643830360166107 1.5457668991843974 1.000769285381434 -0.8222211076582208 -1.8958763976739212 1.3620616945231148 1.3399496916552398 0.3462103155365661 0.09499719534262395 -2.127723456492111 0.3684167667323253 -0.7964957834911413 -0.5885086952875427 -1.0714782455595575 -0.03182925833319512 -0.12628098735987467 0.2913352774734851 1.0026284988615526 1.0159682945621218 0.07693949663772286|-3.498964598359087 0.8618165338503868 -0.8597747087633738 0.7008111897801114 1.2788517748178663 -0.3027446610101261 0.8470547571703128 -1.0999984108588745 -1.2253945396997667 0.08790062682729552 0.13628601583233133 1.538803828150348 0.9677322921128718 -0.7965600488589294 -1.7734803452617587 1.31473947835899 1.3051787707088525 0.34471106389135003 0.09497813311341995 -2.139214476216298 0.36246578987137096 -0.7972647487675071 -0.5959251789967647 -1.0392607273003618 -0.03185992755622103 -0.1269257246568588 0.28808329338492883 0.9353159395264264 0.9771344775258322 0.07680095102972505|-3.6718676301825 0.8816090297605752 -0.8862996305823654 0.753288369948846 1.3031193034428126 -0.31139182338606136 0.9263331382605201 -1.1353521238109665 -1.2400002013600289 0.09005961748996642 0.16367074928349684 1.607000772286104 1.0146254063691555 -0.9301532186810699 -1.8826404158699137 1.4102064207121348 1.324730303058761 0.36157011169612574 0.1131623297619181 -2.179522267395405 0.365284631356789 -0.8111436144007627 -0.6167117668996571 -1.0900602091146643 -0.033235478718434464 -0.12991879202920678 0.3152009619888651 1.051609291956083 0.9858818743898743 0.0816605449149019|0.9471581895557258 1.157331979160171 1.1573903876966145 1.1615050162803304 1.1424015853206222 1.1681004215902864 1.1577510698968496 1.1495414017669194 1.1446528869175994 1.169481332726311 1.1693029468540912 1.1300044345751052 1.1541075807819354 1.1591288155373831 1.1166974878329832 1.1408336678755684 1.141255822702571 1.1676530056238972 1.1694600488441227 1.0917758861038018 1.1674461995320513 1.159110181230667 1.1637547154116206 1.1517130207846213 1.1695916898100474 1.1693434656660808 1.1682430235474115 1.1551350552231885 1.1538028429519653 1.1695113938931865|0.41328621100396007 0.011502247779162615 0.01543816178043102 0.025435681526391384 0.020886019016824815 0.0017701793005199579 0.04686377379824209 0.026342647050007648 0.012002907148969622 0.0001280715019358677 0.0027380786865236055 0.07151142019932279 0.030986308683913766 0.07689236626153809 0.1330341334790249 0.0867140843540205 0.017139584111028533 0.003969076034280811 0.0012616223691448588 0.05802624627301206 0.0006838043594628017 0.0074409611852722796 0.008402194823390335 0.036056133395409425 2.9847353918619232e-05 0.00025625098088651613 0.005453220837066337 0.07702206539872425 0.005723761026936993 0.0002566861722428292|-1.1134893951052611 0.18575990777745302 -0.21520800482624494 0.2762372975888197 0.25031591449701 -0.07287343755827547 0.37495509250405745 -0.28111908713216704 -0.18975964124889377 0.0196013904049586 0.09063242278329989 0.4631784327858632 0.30489166281113905 -0.480288557832283 -0.6317455187312964 0.5100414228884371 0.22675703370146116 0.10912024607213106 0.061521273616811416 -0.4172274425526636 0.04529252784277341 -0.14940844539655995 -0.15876581644098015 -0.3288896474293897 -0.00946266673596073 -0.02772639433210796 0.12790489635349778 0.4806934534567459 0.13103924252227261 0.02774992822924931|0.3875598458352089 1.076952626620851 1.0940502186082532 1.223235283503162 0.9683203213208839 1.1723245694401188 1.2342842347524507 1.0408373599097032 0.9689679856276155 1.1745198882918975 1.6116857910125253 0.9403176638650736 1.1070532651521663 1.4204606438133722 0.8959230589056006 1.0621754406586088 0.9536800653280321 1.2153600348952072 1.5880924703275696 0.714748216814821 1.1202963939953707 1.0781835526129 1.1515345159281627 1.0904210570473505 1.2185257008312298 1.1711400946000918 1.3278774347278606 1.2818787759118857 1.023114966257004 1.2652229468960488|-0.00924029139230652 -0.0589377025815781 0.02142690707192825 0.00949810366700433 -0.002636281063255776 -0.0010579117600306328 -0.00873623661614327 -0.0011378280613795427 0.005139684535265162 0.008485370723068101 0.011640260625684675 0.001719020462322136 0.013610148056643383 -0.0036000611491456076 0.004213150203678596 -0.0037547708037062814 0.0018586911006438236 -0.0011332123189877698 0.012603639081840437 -0.01685855829380398 0.009143946678704 -0.012348495630584403 -0.00801112796681659 0.0026348444154530495 -0.009949671883431703 0.0007900120784619054 -0.004315157928548944 0.0010628030165044722 -0.0003005997731594865 7.716047452260399e-05 0.0016827421271755454 -0.002757198003516518 -0.002255154880755422 0.022149456259555656 -0.015209704754133403 0.006765033535909407 0.0076463754036123575 -0.0010913623212176309 -0.010269269031950759 -0.014018441064539327 0.018013771821403537 -0.017147077117999662 -0.018417992537259842 0.031361464985969624 -0.005670201490008763 0.016603263501264256 0.018538831373784884 0.007618877039282827 0.010505516557172639 0.00048828041709819133 0.006617705685657299 0.004225111866701837 0.002307197843451433 0.0027822953272887093 0.0016748589885275788 0.0011754087491629053 0.002042872625542252 -0.02299990017147045 -0.0016468494393532928 -0.004257477745864657 0.0020968673860234776 0.0009192430981788435 -0.0005836966075067032 -0.00803048132016702 0.0012923827658814172 -0.0030398223339179594 -0.006566230318460767 -0.005411889623081861 0.0005531222283389584 -0.010308358832148048 0.01599953143793332 -0.0035241745247793868 -0.0003192126803978956 -0.0003505096290967471 0.00016852053851456068 -0.0009441133612345229 -0.0010927530353871942 0.00036883393334507066 0.0020948176586481847 0.0009257419889900576 -0.005002072917581719 0.005720182832239522 0.019742374297490806 -0.01574377357120447 0.006668573359900107 0.0011742016337984262 -0.0012238094775725416 0.0007383108373704444 -7.303639778710536e-05 -0.000917807757394912|-0.16511438109844803 -1.0520219345963189 0.4813947346187686 0.16972121787112324 -0.04705689877319479 -0.023767926432892786 -0.1561074473479381 -0.02030992091545545 0.11547243214209271 0.15162473517846006 0.20777548099517829 0.038620944986873774 0.24319916738794248 -0.06426011074230441 0.09465614040329844 -0.06709384272628784 0.03317712978054666 -0.025459691486716476 0.22521390053986545 -0.3009206727426123 0.2054355194609406 -0.22065475286184552 -0.14299645172432174 0.059196608445673315 -0.177790271477075 0.014101500376394531 -0.0969479308832861 0.01899118272891349 -0.005365624058059274 0.0017335514655090385 0.03006884881446598 -0.049215233215269466 -0.05066618722436919 0.39578770914179856 -0.2714890862590833 0.15198887607874922 0.13663276284393278 -0.01948052011229514 -0.23071794840802434 -0.2504949380994259 0.3215409194937469 -0.38524051142786636 -0.32911033968014225 0.5597936061496049 -0.1273914677631573 0.29668302230254595 0.33091308946100917 0.17117203514751245 0.18772263674512463 0.008715672422251764 0.14867888592776826 0.07549834754378279 0.04118285295231202 0.06250936340065315 0.029927985339093764 0.020980725954226523 0.04589687732959205 -0.4109842558969873 -0.029395813838845514 -0.0956520398737786 0.03746883577470866 0.01640823887174543 -0.01311381397815892 -0.1434963354300722 0.023068680285248836 -0.06829517955215324 -0.11733169541441127 -0.09660075540297514 0.012426904519123047 -0.18419963358817687 0.28558727739126866 -0.07917703915041642 -0.005703998058606552 -0.006256501389524043 0.0037861227308122313 -0.016870322234297203 -0.019505343981347543 0.008286530242792916 0.037432209281817556 0.016524242302223238 -0.11238073496186973 0.10221370820638571 0.35239600276619415 -0.3537127255355158 0.11916045894897458 0.02095917927382678 -0.027495122683936203 0.013192845527814927 -0.0013036798030867452 -0.020620233257137553|7.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 20.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
	"poisson log, offset|2 2 0.0|3.0 4.0 14.0 16.0 3.0 1.0 2.0 15.0 12.0 0.0 6.0 9.0 22.0 2.0 0.0 18.0 0.0 4.0 7.0 5.0 6.0 2.0 4.0 4.0 25.0 18.0 7.0 0.0 13.0 27.0|-|0.0 1.609438 1.791759 1.94591 0.693147 0.0 1.386294 1.94591 2.079442 0.0 1.386294 1.94591 2.197225 1.386294 1.386294 2.197225 0.0 1.098612 2.197225 1.386294 1.098612 0.693147 0.693147 1.94591 2.197225 1.94591 0.693147 0.0 2.197225 2.197225|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.3529724745843062 0.042834964899869404 0.05969370538072168 0.14590147382096763 0.018992871352418172 0.010547671227702336 0.0770139018723855 0.05847908485729015 0.08103589058980384 0.008568833902255735 0.1675882508718935 0.08281649981393513 0.22290797941968965 0.08916876300882962 0.08825816143941842 0.18165402436709127 0.012704565257345842 0.0482676910496629 0.2988359936940434 0.03196345202258738 0.02296863439126488 0.019455706604922518 0.0196070817073646 0.1420198661212203 0.12049307453521317 0.09446508342799974 0.11095400764953203 0.12552777448474622 0.06491932555652724 0.19938319208899152|-1.418487240423824 -1.2888074531846472 0.6238565894205238 0.5832920682380772 0.3298676163213512 -0.15559232717586138 -0.44028946013951875 0.37511192156144574 0.7084986000955239 -1.1777247944868592 -0.4007547761202183 0.4560695773871961 0.22086814285060005 0.17393786099272757 -1.8075887421199437 0.7621790753309214 -1.0661623061840042 0.05670793828972904 -0.5556197684169883 -0.320079264911634 0.1263466281104101 -0.29440983908618934 0.06863640635686445 -0.7671275507379448 0.8108086203713809 0.4793015892063245 0.2535074649119905 -2.2167462551069907 -0.6483024221482725 1.4073518286778615|-1.5924815508365666 -1.4167858451345874 0.6063096185483879 0.5689623591891523 0.3192547353448795 -0.1595690342771995 -0.46241555377587246 0.3690114203342652 0.6839993097049735 -1.6655543771063825 -0.41151617406041774 0.44438432185531146 0.21912815823688184 0.17033915735790198 -2.5563165142989472 0.7390629577831522 -1.507781193096395 0.05643933579366937 -0.5746761402133906 -0.3276150788953083 0.12525596067905734 -0.3044215972800362 0.06824273235131809 -0.814193414273865 0.7886347978819538 0.4701991329475167 0.2494290629449905 -3.134952618312075 -0.6674023509801675 1.3426831435268887|-0.5496135760675283 -0.469398936532292 0.18121096978240261 0.156842283443259 0.20944611904468202 -0.14395797206596808 -0.26661745369147716 0.10165728156310253 0.22650801188776096 -1.0 -0.15077025850495795 0.16401726241671244 0.04821099496981762 0.13078858304674928 -1.0 0.19650718013589485 -1.0 0.028758792172901466 -0.1891081074190136 -0.13326488669186098 0.052928235626916564 -0.1876346407521393 0.03491212457738089 -0.3169932903002846 0.17584209746056054 0.11953394403607429 0.1005171435320687 -1.0 -0.16436670044759935 0.309995752647884|-3.66094677944778 -3.5386203975134647 2.1477565327902286 2.1692468982226907 0.5195257128365158 -0.16816694434196838 -0.7270897160929032 1.3841502697490178 2.2161258763158145 -1.3870356915491149 -1.065225941612914 1.2681559023322762 1.0118591528097145 0.23132278660677316 -3.2673770606387604 2.9562122995738087 -1.1367020631275941 0.11181937842653414 -1.6324700789888429 -0.7687751692856769 0.3016059433266291 -0.4619464348550345 0.13493754203193895 -1.8564578403023366 3.738641817645471 1.9218809792336289 0.6393539699583768 -4.913963959530867 -2.5570631363821086 6.389246151809947|-1.763453674404018 -1.317330133075905 0.6433541325111025 0.631149270512613 0.3330455234435879 -0.15641944443460368 -0.45829034654281076 0.38658578512555686 0.7390770580578981 -1.1828033197457128 -0.4392478113131107 0.47621490746337325 0.2505514120732215 0.1822532018681401 -1.8930569774957287 0.8425361543020825 -1.073000093235193 0.05812814337110913 -0.6635411821939847 -0.3253206743215274 0.12782311681170772 -0.297316294608476 0.06931934557653405 -0.8281880587082276 0.8645671410505171 0.5036818117313356 0.2688615128514227 -2.3705164496133935 -0.6704294811219712 1.572860949747811|-1.9797622158407864 -1.4481408229750588 0.625258761852076 0.6156438558063815 0.3223303991780698 -0.16041729141562727 -0.4813210480204932 0.3802986827408818 0.7135203901069481 -1.6727364964043074 -0.4510428559977036 0.46401349531551145 0.2485775846288188 0.17848245721094957 -2.6771868519194784 0.8169828881321392 -1.5174512842808054 0.05785281393978642 -0.6862989892211515 -0.3329798898830456 0.1267197038234426 -0.30742689029355824 0.06892175447461824 -0.879000190427058 0.8409231419190516 0.49411634864319226 0.26453609654368393 -3.3524165128717787 -0.6901813051762478 1.5005870183307768|-1.763453674404018 -1.317330133075905 0.6433541325111025 0.631149270512613 0.3330455234435879 -0.15641944443460368 -0.45829034654281076 0.38658578512555686 0.7390770580578981 -1.1828033197457128 -0.4392478113131107 0.47621490746337325 0.2505514120732215 0.1822532018681401 -1.8930569774957287 0.8425361543020825 -1.073000093235193 0.05812814337110913 -0.6635411821939847 -0.3253206743215274 0.12782311681170772 -0.297316294608476 0.06931934557653405 -0.8281880587082276 0.8645671410505171 0.5036818117313356 0.2688615128514227 -2.3705164496133935 -0.6704294811219712 1.572860949747811|-2.1923135951789576 -1.346484050213789 0.6634610371008074 0.6829329993666446 0.336254046161833 -0.15725095858728105 -0.47702718495186175 0.3984106093963814 0.7709752675218711 -1.1879037443641836 -0.48143815430282083 0.4972500893165603 0.28422392329503265 0.1909660691560293 -1.9825664082430245 0.9313653369425471 -1.0798817341456737 0.059583916355925824 -0.7924248298828687 -0.3306479136354906 0.1293168597834015 -0.30025144307026913 0.07000908011085542 -0.8941087566560474 0.9218899782317218 0.5293021621085272 0.2851455010125687 -2.534953301462315 -0.6933117535918699 1.7578344780819213|0.8425816287904137 0.8733875034954419 0.9020149059083628 0.9023464772608817 0.9084515221737732 0.9102797678508718 0.9063510453076596 0.9076355402714634 0.8991892244293077 0.8807619952483522 0.9067136146244439 0.90599556490321 0.9094700841324687 0.9100949118452217 0.8316952791709541 0.895682819053015 0.8861537132730734 0.9107251719893334 0.901452264017398 0.9085591753129869 0.9104514717589784 0.9089281666057615 0.9106950541007051 0.8961973561780758 0.8948749665764988 0.9054240894327416 0.9092689620541126 0.7832123067714366 0.9012562173724373 0.8569717732780893|0.5654900126124848 0.025886872656782405 0.008758669310588553 0.02268269331843927 0.0007158209581302223 8.694045979623967e-05 0.005841631149589376 0.003094148139484259 0.01605598846096764 0.004030537557656313 0.01294801889171621 0.006825671078325999 0.0060024094937784446 0.0010839366592387812 0.11563494768279446 0.05252473985065387 0.004938453219578103 5.712067884591549e-05 0.06255007018250083 0.0011648338834965271 0.00012803367759348292 0.0005846500086883264 3.2033208936407634e-05 0.03784500271404008 0.03413493019327326 0.008821803781266967 0.0030071478849843683 0.2688800009023338 0.010401832837052732 0.20536349503065157|-1.3024860989037288 -0.27867654721979607 0.162098759809462 0.26086026902408466 0.04634072587250514 -0.016149965306115028 -0.13238162050967697 0.09634544316392331 0.2194720150335867 -0.10996186917731501 -0.19708895624856465 0.14309791485195722 0.13419101490537783 0.05702464360008174 -0.5889862842616824 0.3969561934923822 -0.12171836204424667 0.013090532324460547 -0.43318611536786644 -0.05911431003140933 0.0195984956764658 -0.041880186557189295 0.009803041712102572 -0.33694956320215086 0.3200074851934245 0.16268193305896295 0.0949812805501858 -0.8981313950124455 -0.1766507812356294 0.7849143170384617|1.2332532390625306 0.9638359189028882 1.1358582511776558 1.2527170883969105 1.127074543187472 1.128628166579128 1.184386848960293 1.1691593721443927 1.144943203390725 0.9652136647324754 1.3158319105400909 1.1895976778031927 1.4307271815405282 1.224813316080896 0.833803075056139 1.2622319141251863 0.9960264633602846 1.1762161224652499 1.5187041814431756 1.1428437161905343 1.1440480104095858 1.130529483227655 1.1416429886125343 1.2071707927736206 1.1695090659360063 1.2011984596362415 1.2491934656184402 0.7120107180544645 1.13760373401828 1.0649423756831722|0.022457691047299347 -0.08349394846354556 0.037417099357772585 -0.019611678715962904 0.01019896859766818 -0.003000971527428326 0.00828551398946878 -0.0018149569662718192 -0.0030758132945971077 0.009120244350695576 0.009986823717635002 0.004519546698057736 0.0034475338879766844 -0.0016835797441051782 0.0016066030974101991 -0.0011703917587949054 0.0007218853814349209 -0.0005256702407260176 -0.008066934697092368 0.0075680410914375 -0.0050721837413300165 0.005452574510306316 0.0015058953595122075 8.095546134776904e-05 0.015893876704351016 -0.005923952118974326 0.008901940644343829 -0.008142209692457962 0.004169566940695186 -0.002424703294761634 -0.005576055726309881 0.008138755761592542 0.004605140754832721 0.010007386123727178 -0.007140677743554925 0.004428313620080182 0.0033983920342591273 -0.0017254730892644623 -0.004977490641309342 0.0032805394038387327 -0.002841657065332951 0.002777119637648293 -0.03272810732909211 0.036676774251439045 -0.013293410646644972 0.016716298880917375 0.010703371559199888 0.011845054318076389 -0.008103113008251884 0.0023684433033583064 -0.00563273543998545 0.0007299277905221499 4.135211546887559e-05 0.0005648404288886768 -0.01876730299207269 -0.0022504542333003723 -0.02111271893952234 -0.004422796206631658 0.0012183047086647373 -0.0017402370802100456 0.0011918821204491522 7.106781970517075e-05 -5.1411866499828364e-05 -0.0030872245493166997 0.0013089990615558417 -0.0015993486723722009 0.0005152985012264816 0.00023306425132093097 7.997575846736951e-05 -0.019430960446919887 0.020683612182133854 -0.00833041231727729 0.010629464137822784 0.011370866803012797 -0.005697050708833405 0.0056706255325729696 0.006182361418293719 -0.0017461264421586237 0.0004927204615696077 0.0005265768468939552 -0.004625940867425958 0.01149741065491122 -0.044410834744825635 0.04077202260216313 -0.01216693971176374 0.0023053473733750263 -0.0009024024087480997 0.021714143478932177 -0.009875834164299638 -0.028189504084220808|0.29682952578226374 -1.2349193065773558 0.6471534407340657 -0.2592129921456653 0.15084809690052803 -0.051903784174995894 0.10951193438259023 -0.026844165828793273 -0.053198221957860364 0.12054479687754396 0.1477103628136212 0.07816854449993 0.04556701073726205 -0.024901027780064824 0.027787261445402202 -0.015469392201133645 0.01067706356059049 -0.009091813925086631 -0.10662291130513919 0.11193529865062582 -0.08772676708183266 0.07206818825576969 0.0222729825019453 0.001400178160698055 0.21007377272480632 -0.08761836010373027 0.1539649415929626 -0.10761784177820392 0.06167008280102257 -0.041936844568317914 -0.07370027370534502 0.1203764680729715 0.07964895023150932 0.13227039552595327 -0.10561437050031618 0.07659060817308141 0.04491748923906698 -0.02552065233617139 -0.0860889873890189 0.043359798364871575 -0.04202959899763007 0.04803211792687774 -0.4325764637951807 0.54246873527435 -0.22991831506789676 0.22094395453240429 0.15830848135895698 0.20486803598346492 -0.10710109006904082 0.03503051916544634 -0.0974218788548096 0.009647657876299811 0.0006116194850052737 0.009769288194304669 -0.24805264421958018 -0.033285398911093195 -0.3651584152560701 -0.05845732305610032 0.018019365878726778 -0.030098549419411143 0.015753436266273034 0.0010511303423216638 -0.0008892021795113567 -0.04080470236352451 0.01936078294479912 -0.027661791374112114 0.0068108430841451765 0.0034471425645282343 0.001383233552461983 -0.2568243887052114 0.3059214767478374 -0.14407998178350417 0.14049257302116716 0.16818108624592099 -0.09853425389833485 0.07495022904079206 0.0914403692265588 -0.030200409823188244 0.00651242287744058 0.007788347857448537 -0.08000870191358546 0.15196446265261304 -0.6568595479892421 0.7051790535760998 -0.16081381372901762 0.034097297254916795 -0.015607645535642773 0.2870018515280343 -0.14606876908420163 -0.4875560872919702|19.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
	"gamma log|3 2 0.0|3.55757 0.51006 1.18402 0.72421 1.19577 0.43449 1.56953 1.71427 0.9099 2.20701 1.03388 0.58046 1.27079 0.90216 1.2521 2.65262 0.67789 1.99005 0.97759 0.78612 2.01087 1.03218 1.39038 0.67873 1.7735 1.31202 3.08082 1.9277 0.82455 3.61771|-|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.3438818116092997 0.039498684849950914 0.049149402576807284 0.09342834600869374 0.04019238384344934 0.044671183146250994 0.1218123507851498 0.03971245120203016 0.04577472678575988 0.037091797629087174 0.21617844479558046 0.051699764174792474 0.10710351563760898 0.22425709264087998 0.13958833234706222 0.10391416156077792 0.06597504744050628 0.09227475872027413 0.2710203400338857 0.03559706486949204 0.03726759487488243 0.04238058166474816 0.0458287793032536 0.121348971777993 0.0533796939403447 0.054501767201052626 0.16710379355947005 0.18283151537148337 0.034828229673643143 0.0977074119757897|0.1929112224881012 -0.6245989666039083 -0.2456694339694883 -0.5362482573555074 -0.022069625277754842 -0.6333734928058828 0.7629518145470534 0.103545732852158 -0.24958749837960276 0.6990975132981883 -0.30443118688617715 -0.4956152801875787 -0.2604994759030088 0.2792515656769177 0.2742229556635958 0.8578572875163799 -0.41805016901028297 0.5953431048319885 -0.07673553379473413 -0.4065076971539228 0.3101062281954045 -0.15204324334409808 -0.10113336927731265 -0.3176764248036475 0.029373034359895307 -0.22657661606128557 0.5186694734166155 -0.2434674164373453 -0.4352906159864033 1.1262443703916434|0.1817388097833579 -0.8428065441642036 -0.2692773907888687 -0.6814068534848643 -0.022234104180118862 -0.8602768715832364 0.62603872566367 0.1001732852776023 -0.2740245357897744 0.5813781518603369 -0.3423277526943929 -0.6144927810031084 -0.2873353866494138 0.25681266741490916 0.2525328072928078 0.6905555152304462 -0.49663037966789014 0.506466739246087 -0.0787911516987814 -0.4800486161857341 0.2828356556181675 -0.1605141467656339 -0.10475914433662468 -0.3593740625490743 0.029090271882804213 -0.24638201622452624 0.44907653765094224 -0.2666167990946807 -0.5218302957051011 0.8624235077236971|0.1929112224881012 -0.6245989666039083 -0.2456694339694883 -0.5362482573555074 -0.022069625277754842 -0.6333734928058828 0.7629518145470534 0.103545732852158 -0.24958749837960276 0.6990975132981883 -0.30443118688617715 -0.4956152801875787 -0.2604994759030088 0.2792515656769177 0.2742229556635958 0.8578572875163799 -0.41805016901028297 0.5953431048319885 -0.07673553379473413 -0.4065076971539228 0.3101062281954045 -0.15204324334409808 -0.10113336927731265 -0.3176764248036475 0.029373034359895307 -0.22657661606128557 0.5186694734166155 -0.2434674164373453 -0.4352906159864033 1.1262443703916434|0.575311192358105 -0.8486469683471742 -0.3856101506521584 -0.8374229458306144 -0.02698576146167495 -0.7506125266155981 0.6792447482710686 0.16085001117053777 -0.3026331041729911 0.9080792542796546 -0.4525006146967316 -0.5703678843496108 -0.4476536773074229 0.1969351449320128 0.26946191893676447 1.2248354129792853 -0.4869698623134204 0.7426380834207262 -0.08125070684320711 -0.5384464623284609 0.4759791974657223 -0.18507546957208254 -0.1564345690113523 -0.3160033269331661 0.05060660683584728 -0.3843600516586962 1.052188981909574 -0.6203726698142953 -0.6355815709323276 1.9162545838788343|0.48973541967576395 -1.3105311251399683 -0.5180719081771951 -1.158136866293664 -0.04632313292274709 -1.3325346328319896 1.674165963409934 0.2172834347187109 -0.525402858337182 1.4650092766739142 -0.7070914731690188 -1.0465664749887993 -0.5668933439577599 0.6519762421980865 0.6079190074882376 1.8635253223260961 -0.8894964610127575 1.28494690448242 -0.18481357738464627 -0.8512057957981952 0.6499093036886907 -0.3194962122223779 -0.21290035218100767 -0.6969022009747706 0.062080608571120306 -0.4791591502270181 1.1686657235530127 -0.5538346242691199 -0.9111126147599355 2.4381139463532744|0.4613724962844834 -1.7683734166330762 -0.5678567716824379 -1.4716362937153733 -0.04666836660756528 -1.8099095371525993 1.3737338404586843 0.21020659077522844 -0.5768448952499016 1.2183198617209794 -0.7951124765999081 -1.2975942619789411 -0.6252930744310978 0.5995875347884551 0.5598345813032254 1.5000953046975303 -1.056693664762385 1.0931223752078587 -0.18976442713828376 -1.0051966229005438 0.5927566339793415 -0.3372965530843339 -0.2205331324648325 -0.7883763339331661 0.061482983332821456 -0.521043166667433 1.0118589654937413 -0.6064943593322175 -1.092249976727447 1.8669898266509095|0.48272950314570406 -1.32899680161993 -0.5109333235464955 -1.1658134867408643 -0.04545901008672134 -1.352867222706559 1.7354132517240903 0.21340836810233163 -0.5182374156624755 1.4984115258704735 -0.7003887469746511 -1.0484898262851539 -0.55963678643788 0.6448851917527659 0.6006801359662527 1.9590078357000738 -0.8859462269217553 1.301344255413473 -0.18147363532421318 -0.8467323946726725 0.6428081899314262 -0.3141181430783976 -0.20909614041976168 -0.6901098138290865 0.06092446939669477 -0.47221412863875406 1.1769741468098898 -0.5465953216576852 -0.9081506946508308 2.7092985086274295|0.29401901349704374 -0.6502843429280821 -0.25836807026808734 -0.591512270425179 -0.022993800951622314 -0.662990042414732 0.8687799415411682 0.10782784071476333 -0.26156035203184774 0.7260271660131684 -0.38839348683997593 -0.5226354075049829 -0.29174655793278104 0.3599795280469666 0.31871134013283564 0.9573382936288474 -0.44757922993888627 0.6558626749132414 -0.10526430023891352 -0.4215122977605954 0.3221105122716866 -0.15877209717448468 -0.10599079817505283 -0.36155016565163667 0.031029372782168316 -0.23963727080753336 0.6227300225477126 -0.29794029140517475 -0.45099808072423936 1.2482030611132804|0.4933584966887876 0.47954386986960407 0.4930951769720466 0.4830985687660554 0.4955447610531681 0.47899201097799166 0.4691379203930281 0.49513099343547134 0.49302461851545565 0.47546024437915596 0.490954652448497 0.48540867936332627 0.4926063924333424 0.491648032451149 0.49216122140647944 0.46259833458374383 0.48824949317542515 0.4801732062789238 0.49525090058127375 0.4888699424526179 0.49167292340837293 0.4946267864745654 0.49514831202483617 0.49108715214102794 0.49552908410824636 0.4934529487373511 0.4828678859402854 0.49274149007044815 0.48788681291368313 0.4376249561894181|0.0419014357603114 0.02354279911054667 0.004624500092738482 0.04607602900112935 2.9952575158729065e-05 0.027676446782223935 0.12959246817517242 0.0006508147351126606 0.004414062248843057 0.027558304226371493 0.04596477422085649 0.019904674787846632 0.01284943626692165 0.04096101032468078 0.019985407963221957 0.13423768880516462 0.01862895213787696 0.0559471046975694 0.004232850867353807 0.008914634789368464 0.005450169750872145 0.0015058584206238351 0.0007256772047720343 0.022358470795725893 7.244208467509591e-05 0.004411519266316248 0.09133869107084831 0.022875911171626167 0.009985036421582801 0.21456894355546444|0.3494760408315267 -0.26950465544814356 -0.11616283656603901 -0.3742547641792527 -0.009302501764880473 -0.2925448541818487 0.6463308849581729 0.04339844243754233 -0.11350531228484685 0.29408820237237515 -0.36782119632454346 -0.24481361818686662 -0.19382400399106628 0.34673412915184704 0.24194390408365934 0.6671119727674986 -0.23546045515465164 0.4149124363966063 -0.11065136524520326 -0.1626761961617193 0.12647197167551139 -0.06608151725080559 -0.04582495050531459 -0.25646496342384817 0.014467446566644141 -0.11337411460779416 0.5271869315040736 -0.25854469743251074 -0.17251279591061888 0.8915524915942384|1.661743383574144 0.9572876608054889 1.1429904641103603 1.0601876287398202 1.1664966761619207 0.9558441894547702 0.917880763309421 1.1600848090509033 1.1379707055330166 0.9071325112343435 1.3508323099818607 1.0429649870998017 1.2099558105141544 1.3765068667150973 1.24884466048792 0.8268850471248205 1.0966364859667375 1.0209476810232532 1.5304057747263604 1.0702170254393557 1.1094877867605948 1.1562272747880702 1.1677661080871096 1.2069947322050039 1.1825225856411996 1.1544739363379324 1.1506663569821844 1.3242608771531947 1.0565261001204145 0.5886205969300096|0.004575124036170235 0.02594871932459396 -0.008503589141877538 -0.021821854250630823 0.006891880078229259 0.003809408735663046 -0.0077096051016307555 0.0006182032003217042 0.004815028458570785 -0.018667822799576746 -0.020955272511946073 -0.008621467027868972 -0.000841791509167635 0.00019616453463639535 -0.00023930383571289858 -0.024664894168577353 0.01022051028206144 -0.00582619165619974 0.03830125763222352 -0.03764629813873259 0.020938299950207864 0.0033163742314488926 0.00135782371883351 -0.0004667112130754231 -0.009704649799351189 0.0006170943119091052 -0.0044116054230974745 0.025299099376989924 -0.007297773333720073 0.0005771654355979801 -0.011514418501904967 0.01701893729598215 0.01816013325531725 -0.01974892701647645 0.011078437710252326 -0.004103299487445022 -0.007854424827182273 0.0032832151222800155 0.011290969371624016 0.018220775989445225 -0.015821484732448123 0.020012400297380557 0.013032381150945205 -0.017012552678914116 0.0006057222677138921 0.03250259531400682 0.030942484843424503 0.02318737868668618 -0.01720911769704192 -0.001285014360743471 -0.012028620459664009 0.024381353565339086 0.012134495278869744 0.020266944560018506 -0.00445680651199424 -0.003346448585120231 -0.006826252940036487 -0.014640500703467717 -0.00018447206678390775 -0.0030035862775137415 0.00993919050738966 0.0022219485160069625 -0.0024397132315157844 -0.005855293384792211 0.0008125076890478281 -0.0022166761746935954 -0.003297026515431826 -0.0019212720785813306 -0.00010753720516672473 -0.014731059271114342 0.017586108964415925 -0.0015519021519799939 0.0008740487209806897 0.0006329242629232498 -0.00036767229776797004 -0.0068815875713006186 -0.005531759678615165 0.0017754042752039494 0.014061404108416019 -0.002127806274725692 -0.03410685119027681 -0.005379017484161941 -0.012474728634626907 0.014054284948973605 -0.01443759089802452 -0.0004199510359307676 0.002634369766978637 0.034015824672815616 -0.012541783713407076 -0.04530908100131674|0.04964080963663905 0.32078920476753253 -0.11388897362896293 -0.24359137262765423 0.08765481889328249 0.052489356941910564 -0.0836950887540385 0.00764657447642716 0.06452234248976604 -0.20685047117386582 -0.264559883486632 -0.11791999259195879 -0.009093273367844983 0.002414371143229387 -0.003190867665944942 -0.275644659065019 0.130139980711586 -0.08037084222369371 0.43702984035047066 -0.48942727411623876 0.2949055195743048 0.035854363327150564 0.016725908122496108 -0.006228308921324397 -0.10536827202365709 0.007633950966173015 -0.05912485363701442 0.2848324380691846 -0.09361438519869593 0.00802099282863682 -0.12554494358676532 0.21142555864803383 0.24441039534334352 -0.21778830902361387 0.13919941535006225 -0.05585572598734982 -0.08535185018140568 0.040650484359112844 0.1514513707930646 0.1983860630156143 -0.1962724571706258 0.26895950588654544 0.1417473593415584 -0.21082811215766822 0.008132202237971304 0.37610799999027145 0.4079599693427559 0.33119945413649804 -0.18867545206904993 -0.016052127792810664 -0.16278562191912552 0.2718056532090847 0.15413108046251395 0.27888963842161285 -0.04817226886391669 -0.04121215375683157 -0.09107498850614912 -0.16031021231908835 -0.0023014614565805844 -0.04059651917539011 0.10821147536123157 0.027562850413363257 -0.032787213735689595 -0.0633679451515602 0.010018813129066648 -0.029611925223804954 -0.035643942346683825 -0.023665734989151286 -0.0014350448181248358 -0.16057354677089486 0.2184125634163394 -0.020880831344763276 0.009442023729300753 0.007790207458723172 -0.004902682646880256 -0.07465200695455111 -0.06837289743395 0.02377352248698065 0.15588307431052784 -0.026876343990910788 -0.46671883321300717 -0.05843626084295918 -0.15441105956963463 0.18846540605285628 -0.15840695557874615 -0.00524983925208443 0.03567793223922534 0.4160806503872942 -0.1747928466143538 -0.6841088294617835|20.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0",
	"inverse gaussian log|4 2 0.0|3.55757 0.51006 1.18402 0.72421 1.19577 0.43449 1.56953 1.71427 0.9099 2.20701 1.03388 0.58046 1.27079 0.90216 1.2521 2.65262 0.67789 1.99005 0.97759 0.78612 2.01087 1.03218 1.39038 0.67873 1.7735 1.31202 3.08082 1.9277 0.82455 3.61771|-|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.206074947281881 0.039857615219493374 0.050883458762707286 0.09222272333579393 0.037896892602339305 0.04234829719228249 0.14891474295811447 0.04312086781017721 0.04359120556573834 0.03632856220121735 0.20559085184724643 0.05013314661527153 0.09791530473580723 0.3436215325425181 0.16907047251229393 0.10378261624387979 0.06531163809042002 0.09421532562546095 0.3164823934076667 0.03523634815338213 0.04044476678537034 0.04004719916522714 0.048823855174984346 0.14296122881600945 0.05613021837417177 0.0572485375085784 0.13359926099576028 0.13049368163466454 0.036991136420701974 0.09066117242084022|0.18700089098739622 -0.53571721601964 -0.18590676725739547 -0.426584296445888 -0.02959814937990119 -0.582419821933243 0.7040101438843579 0.09917794638088519 -0.23380760870748832 0.6073083192479398 -0.24213800111684938 -0.46608884173982107 -0.18330479892526025 0.21096709651730586 0.22889520855458936 0.7269156541590519 -0.3934969166457423 0.5144409140654826 -0.10194484513163847 -0.35384769600026766 0.26961663626751353 -0.14611485574353106 -0.07018643545166504 -0.3353949112048045 0.04646980907563282 -0.15973420275434067 0.4323657195645261 -0.11919836600329532 -0.35721769810405596 0.92816118096461|0.16348585385716097 -0.873343054097359 -0.2119463980678889 -0.621523100781889 -0.030097580156990742 -0.9688693875516613 0.5430924238899676 0.0936074184569099 -0.2716317887830698 0.466700567792293 -0.2879256097491863 -0.6620910204561514 -0.20978032049689715 0.1938709355959713 0.2063156151437241 0.5320625374964255 -0.5205595437581231 0.40955770393616053 -0.10785807625348272 -0.4597469557339251 0.23366837937072574 -0.15963163118022458 -0.0734380720606465 -0.4128934495424562 0.04513322913446793 -0.1791753079293404 0.34181844769439657 -0.13188276056203385 -0.47290646773525785 0.6268626516029836|0.3083591976531299 -0.623728378107699 -0.23062456243815893 -0.5289194453050633 -0.032912085796046917 -0.6386385450195121 0.6803909918444476 0.12256031845797254 -0.2591059739057523 0.6933307781895093 -0.29276244284421415 -0.504433413755212 -0.23648393262661055 0.18414269285436294 0.2308615498401067 0.8665631184822505 -0.42859788814572025 0.5777594979349345 -0.10664267866160562 -0.4076273212514019 0.33135379120161074 -0.16217976669481532 -0.08659404420663916 -0.34016256347251017 0.060105194017881065 -0.20523356409350899 0.5999687911261122 -0.183108182902229 -0.42942146746997306 1.1923102310024842|0.8384619703538652 -0.8455032960967562 -0.35491657399847854 -0.8131279197725226 -0.040694629985872435 -0.7678795222930203 0.6355033314344677 0.18716275078345784 -0.3182108605999927 0.9036556711076196 -0.4279767545505271 -0.5908457661907787 -0.39360195493515876 0.14029235901042192 0.23484505352559576 1.2314947384246444 -0.5084724336286615 0.7287360908746259 -0.11669778009611136 -0.540949981790345 0.500475082218534 -0.19980266044264627 -0.13181283351656253 -0.34990214850605567 0.10055281512837685 -0.33880462057364347 1.1552699410944043 -0.43209839637600406 -0.6205622027739586 1.9675284021402306|0.501594969794347 -1.3066733464290163 -0.4560733313362004 -1.0700755976783054 -0.07211954848312434 -1.4224322971936927 1.82386056443432 0.24231808024579973 -0.5713945710199619 1.4785771382039576 -0.6492920488939634 -1.1429746271570278 -0.46126385859513414 0.6223530368838287 0.6001417712374032 1.8351712198045143 -0.9727632748270385 1.2918802745376121 -0.29470646799369354 -0.8610039736905635 0.6578258673478371 -0.3564254311614431 -0.1719974315756429 -0.8658755657398813 0.1143178629262053 -0.3931864666500346 1.110174113136531 -0.3055154524352811 -0.8699956385155068 2.3262681955446918|0.4385202738569449 -2.1301799848002214 -0.519954713093884 -1.5590745113713256 -0.07333647328744108 -2.3662503519217783 1.406975259348912 0.2287078001205251 -0.6638318157612468 1.136247879460992 -0.7720713321362426 -1.6236244455564943 -0.5278862346052204 0.5719193538873222 0.5409401948086624 1.3432450523839654 -1.2868746490954237 1.0284942440108733 -0.3118006865007583 -1.1186845647251287 0.5701172837821364 -0.38939759192100487 -0.1799658252055957 -1.0659504281940462 0.11102981493239238 -0.4410408354685006 0.8776782590558716 -0.33802662412679146 -1.1517530249455945 1.5711179042020669|0.4945280405204439 -1.3248201582021468 -0.44928178121905166 -1.0730732833433152 -0.07077821828545684 -1.4512788577256246 1.9113788332692045 0.2380473576810886 -0.5641345695005315 1.5135052705922527 -0.6421879910184094 -1.1497692994943156 -0.4544353973298357 0.615147421741832 0.592890929645333 1.924915536194024 -0.9717596735910646 1.3088274198001597 -0.2896637113886209 -0.856752635957835 0.6507650131837144 -0.3505884444082232 -0.1688747837664601 -0.8617382250334423 0.11220805083999921 -0.3869459093529188 1.1151711222276315 -0.3003239428595429 -0.865956584718026 2.5529097481693905|0.2355397280224011 -0.5579560120576362 -0.19587348779639077 -0.4699217610000662 -0.03076400975354875 -0.6081749974710632 0.8271910928539449 0.10364730825921134 -0.24446409324978138 0.6302026763760404 -0.30480263436026 -0.4906886055440016 -0.20320131788908793 0.3214107515356171 0.27546885864875703 0.8110930086096847 -0.4209926352798736 0.5679505611206256 -0.14914735794427147 -0.3667713800400555 0.28098084084671626 -0.152210458281355 -0.07378910397776743 -0.39134158509708933 0.049233284061269506 -0.1694340545833883 0.49903664678477416 -0.1370874063657033 -0.37093915914372183 1.020698943908025|0.42438790756981243 0.4126775606628551 0.4247336011446575 0.4172398956503813 0.42633807818288105 0.41009217836455075 0.39925063060890076 0.4259152637917474 0.4237933582230903 0.4087528550456021 0.42303729317158817 0.41593611535948277 0.4246958577194112 0.4233098312629605 0.42352572964846996 0.39890149316323653 0.41884086079544014 0.41299104253532565 0.4256928214043129 0.42048495032044575 0.4229485115152445 0.42537487666886054 0.42614549895177645 0.4204175882471959 0.4262759478261073 0.42515672330933446 0.41653387979784223 0.42564150871827805 0.42036031269960805 0.3812633604314583|0.021768614136061012 0.023625906377281063 0.003717108029098847 0.03877629417541848 6.82915118137059e-05 0.029824304282697424 0.1940111277731484 0.0008820247942122687 0.004960281044755117 0.027471725711333602 0.036367920063953355 0.022983393662844367 0.007698052450759784 0.06758937279807806 0.02442811922643425 0.12999994716145372 0.022040265350352844 0.05786552060422393 0.013404725613321978 0.009025245340852781 0.00607985184596781 0.001766600626483754 0.0005061669533894836 0.0416876599252808 0.00025905476744619854 0.003129270091327166 0.06334993588531757 0.00466940828079712 0.009691260898113003 0.1798431526809299|0.25194965456093726 -0.26992602665762117 -0.1040273053485752 -0.3420256681336813 -0.014047227552959621 -0.3051863126578229 0.7995195481282009 0.05053340583412718 -0.1204371231784633 0.29386208050819473 -0.3266945989518589 -0.26414465299046136 -0.14971792007046936 0.4450842542762096 0.26744014157206375 0.6550392191148801 -0.2568743517643743 0.42211489523794476 -0.19710335425568723 -0.1637345871587708 0.13360428115028133 -0.07160753619512032 -0.03826047570110063 -0.35195266614399945 0.02736316587565423 -0.09535288786947901 0.4379092667833445 -0.11634516181932406 -0.16971874573683043 0.8060894914426224|1.3714942712996312 0.9587932924137738 1.1528576270110884 1.0832561456524674 1.1633184662378013 0.9257139999187044 0.886943790135941 1.1627266945631285 1.1289554794746401 0.9020514477586942 1.3446931460692524 1.0159973048767807 1.212317393767732 1.6337714574841775 1.2945239929161458 0.8378689730030147 1.0765220405319775 1.0209731604660592 1.6226458891260114 1.0677689957917567 1.1118610772838944 1.1502086711016148 1.1734970024056293 1.2008265740690722 1.184754564075193 1.1675959855746512 1.1235144842599507 1.2746372364342378 1.0678136161483522 0.6295354536337684|0.007217625141880674 0.01937504608229938 -0.006989739491526974 -0.021335414827522107 0.003607153182474587 0.007059324506958648 -0.007121016913379242 -0.0007353606233102665 0.005089846446887648 -0.01784595210784323 -0.022083773669471098 -0.00433056504969079 -0.001231759496702051 0.0001382325460362508 -0.00019818475247178167 -0.024474724860098968 0.008251950639917663 -0.0028788933468914444 0.03626062304151712 -0.04754786425785257 0.02287779593395967 0.0038479941627431163 0.0021696287854236517 -0.0011226475547893293 -0.009891146714726677 -0.000821470721832727 -0.00346152490032182 0.02456648679858764 -0.00382152153542027 -0.003182951332454548 -0.010805472240232736 0.013687511475394404 0.01737281091408793 -0.019855228491456406 0.010513240489868635 -0.0018614256003456247 -0.007044596003947101 0.001191366229163021 0.009300540950229471 0.015500638763384604 -0.02110534512871825 0.02550482782384769 0.011453861865324998 -0.01896144833348859 -0.0008000403176651904 0.03186362680663221 0.03641715722375863 0.01669923526316057 -0.017421362585017256 -0.004247179353430785 -0.01122464926510729 0.02324538056823001 0.01689757899265646 0.017189633459926287 -0.006629670716858805 -0.00736213779700415 -0.011321755783134723 -0.014351356792200742 -0.0025553081699965356 -0.0007816223245374217 0.010417834500721366 0.004057544526092976 -0.004021644425153161 -0.006129452900304196 2.3671492835355246e-05 -0.001625770044952329 -0.002761075120072543 -0.0020155052066581297 0.0003794136043800257 -0.01628267047311619 0.024177356076665997 -5.891879287965273e-05 0.0017660094104512455 0.001420922502727084 -0.0009051828048604356 -0.006134798318819035 -0.005417269239381458 0.002356424078348648 0.01629400749292725 0.0015031424351795134 -0.029124314383795397 -0.004276890544945461 -0.006181284497913619 0.006437030235700273 -0.013947710641321498 -0.002806747709620723 0.0046487868618017335 0.03558009648941343 -0.004681428697414467 -0.044371542174895|0.08032756273608344 0.23171265671234226 -0.0935616565823411 -0.24418754279183497 0.04436328978991873 0.0971744754713306 -0.07918787074385444 -0.00878726581803919 0.06807505082214185 -0.20201664913408665 -0.2686318312487231 -0.05896015981387672 -0.01364599048867529 0.001645607269543134 -0.002640681537093793 -0.2818834642840678 0.10212807561661419 -0.03987897649781433 0.42896604754659906 -0.6044430894080933 0.32551311018670503 0.042672144425399045 0.025854267803999756 -0.014973390257519025 -0.11023658879945011 -0.00983802578425199 -0.046399492192181 0.28386740155414064 -0.04745101705342503 -0.04423531382973407 -0.12064195475849385 0.1642161458060075 0.23328743699710094 -0.2254662418608094 0.12828621177486316 -0.025422541484934502 -0.07834500905395084 0.01423761593240796 0.12440278350381805 0.17295156987885735 -0.2530487035943027 0.3422661539419779 0.12773367576508116 -0.22722793458622245 -0.01073079721499599 0.3772791570143848 0.46335130701222943 0.23781039531151563 -0.19645647365773228 -0.051466136900280346 -0.15223820325106044 0.2658454897574543 0.20766048613284502 0.23644269320128963 -0.07355782848771035 -0.08777637241130586 -0.1510836156808094 -0.1612039849403087 -0.030843442194803544 -0.010559574345916664 0.11633843601698025 0.04869067628477882 -0.05401521168110206 -0.06805862083240705 0.00028243845327846737 -0.021711368310493036 -0.03060226594421884 -0.024004686139980864 0.005057721446552779 -0.1829270898568585 0.2918757026482712 -0.0007961096304435724 0.01956750497163613 0.016918021658925152 -0.012062723697976013 -0.06815292610143402 -0.064669779864327 0.03148504469128336 0.18476123146041806 0.01831554378008774 -0.3971963897817562 -0.04745887400304218 -0.07370632742485655 0.08590955881891958 -0.15671641583610663 -0.03388844830937447 0.06282288003675114 0.4407733397093436 -0.062319413133676275 -0.6611185842523526|4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 20.0 0.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0",
	"negative binomial, alpha 0.4|5 2 0.4|5.0 8.0 3.0 10.0 1.0 1.0 3.0 7.0 2.0 3.0 10.0 6.0 7.0 3.0 0.0 2.0 4.0 4.0 6.0 0.0 1.0 2.0 1.0 3.0 4.0 11.0 5.0 17.0 5.0 5.0|-|-|3.3395 -0.284 -0.0221 1.5146 -0.1483 -0.4122 -1.404 0.5909 0.1062 -0.2397 -1.6758 -0.6323 -0.4261 -1.3145 -1.8601 1.4327 0.3381 0.9385 1.5582 0.1762 0.3658 -0.0076 0.8175 -1.6739 0.8566 0.9732 -0.1898 1.5352 0.1483 -0.3723 ; -1.1615 -0.5004 -1.0333 0.5634 0.2227 0.1268 0.7007 -0.3501 0.529 -0.2057 -2.4189 0.0649 -1.9479 2.0842 -0.3121 0.9767 0.9881 1.2212 2.7625 0.1104 -0.5133 0.3913 -0.0952 -0.1899 -0.6531 -0.4481 -2.6269 -2.1305 -0.4584 -1.8379|0.40812938129637527 0.04027088868377116 0.04894872191224981 0.09491959541968621 0.04209488474356107 0.046183044909058085 0.10550247427503874 0.03902467422434969 0.0476781812394924 0.03842310835766527 0.22272402481806408 0.052436893046218756 0.11222388733130514 0.16414102696092925 0.12358714114251891 0.1050339219276785 0.0666867069580999 0.09205785876052444 0.24380293394260513 0.03706889560102811 0.03667308886320027 0.04434687294731209 0.04545068056262377 0.1091063263529749 0.05215383547853654 0.05345403076147926 0.18494229551751867 0.20636278208361838 0.034877318561844575 0.10169452332067161|-0.7852954970072599 1.1238337564359522 -0.5277974308913439 1.3283662898392437 -0.8871962454055197 -0.8681845567964321 0.2363250708996117 0.5321181248298126 -0.5435415143728116 -0.30390886943945367 1.3709355770427618 0.9086725541750753 0.2915619052446709 0.6599165761115091 -1.1523868719552997 -0.6865643397094697 0.2030879702052918 0.09641324972264369 1.1887957384632013 -1.2434626410561602 -1.0235223197087506 -0.5487841580152173 -1.0250346361432403 0.052225604521207794 -0.3837514181076128 1.3005024516349868 -0.40039881822832063 1.1639702908688996 0.11027376845307321 -0.1525431392830551|-0.9764017432986162 0.9293143020633708 -0.6039066693054315 1.070206242798216 -1.169738860431447 -1.1357164450504023 0.22491039623354112 0.4811852936565609 -0.6268574935003937 -0.32674339458945173 1.0985102362812467 0.7735497773386829 0.2751296995090229 0.580745204118455 -1.94624664855401 -0.829375791669316 0.19472306352975563 0.09446126416298282 0.9722263178761801 -2.194984410777655 -1.4350487967171643 -0.633925394418034 -1.438235148775639 0.05163451855691118 -0.4209424969305774 1.0519628283788451 -0.44091403072626034 0.9596127210953311 0.1077555644103625 -0.15784260432014924|-0.5497364171684719 0.8970497184764639 -0.40792872152291154 1.0316591689121557 -0.7275357032353303 -0.7173283446751515 0.2118989086737201 0.41280476175220304 -0.4470522054451505 -0.2453134232287378 1.0679152817377662 0.7562830050747936 0.22097725150671763 0.6423424278745535 -1.0 -0.5440640091955246 0.16897149469020298 0.07890147029062666 1.0203786172909786 -1.0 -0.7956715587855695 -0.45074737295510403 -0.7963800069284848 0.045180231637845604 -0.2915292818305484 0.9913107097916729 -0.29452974833444057 0.8292870684905775 0.08664237958684133 -0.1158553769458507|-6.104606702938296 3.78292549632022 -2.0669574915313036 5.077914567060742 -2.6702056448288003 -2.537673414233175 0.5245460008845582 2.0453168126936454 -1.616977985435496 -0.9751601424193204 5.164211953791196 2.5836940956195824 1.2668874531758734 1.173340742416022 -2.832744041646605 -2.386580661182513 0.5781885887131345 0.2925252118504306 3.03025960151712 -4.052731886398206 -3.8940812843110755 -1.6413116688407208 -3.911109095504099 0.1296816480169533 -1.645963760273974 5.476000181231989 -2.0874710708146735 7.706762053466314 0.39867016607517247 -0.655183405095227|-1.0207507704572183 1.1471698877357444 -0.5412093677323679 1.396285618062677 -0.9064804643557259 -0.8889545092927241 0.24987351438949035 0.5428151165631334 -0.5569816055496505 -0.3099212578278329 1.554996531916191 0.9334763922400482 0.3094418521465931 0.7218093988527935 -1.2309599741292998 -0.7257348107746381 0.21021827752142738 0.10118301928863833 1.3670668290502173 -1.267170733800305 -1.0428226880771114 -0.5613728739581287 -1.0491542744708462 0.055331257220814535 -0.39416772870850114 1.3367196122208056 -0.4435050899945348 1.3065645857637962 0.11224860571715499 -0.1609461735991423|-1.2691564328919356 0.9486112847777012 -0.6192526290099324 1.1249258556244162 -1.1951644643110193 -1.1628866779557145 0.23780443994230516 0.49085839981148854 -0.6423577297192434 -0.3332075303523621 1.2459955349444498 0.7946651982063497 0.2920019462939209 0.6352126342111353 -2.0789474285561025 -0.8766940669870835 0.20155968355753495 0.09913446483058938 1.1180207890182472 -2.236834396667435 -1.4621092426594626 -0.648467189407505 -1.4720776262835613 0.054705021683094185 -0.43236829911982905 1.0812585107036348 -0.48838210298012286 1.0771718206790624 0.10968530442918034 -0.16653756645923062|-1.1948599750982556 1.3526464861550935 -0.6213777093493648 1.6750033452826054 -1.0549940592027973 -1.0337497608539261 0.28522524740982197 0.6232488168358368 -0.6397672334291707 -0.35406680614194896 1.89005633875943 1.0878212708506831 0.3535164787141467 0.8335636691767424 -1.459239907851303 -0.8382189954911341 0.2398500195934947 0.11534747167566275 1.636299869787413 -1.505851682600822 -1.2221644092215773 -0.6448915479182652 -1.230015302576667 0.06306568327726828 -0.4509853822093691 1.5963712337363154 -0.5079632925093303 1.5569586417060826 0.12796966575750268 -0.1835486521504966|-1.3268026358992002 1.1709905880573537 -0.5549621172399558 1.4676776594839744 -0.9261838477269329 -0.9102213502942552 0.26419868596962065 0.5537271463242971 -0.5707540283811379 -0.31605259244571643 1.763769395705134 0.9589572953048678 0.32841828146087726 0.7895070788223296 -1.3148904198616924 -0.767140069921163 0.21759892601912653 0.10618875955137991 1.5720713446578916 -1.291330849502765 -1.0624869998710154 -0.5742503660378451 -1.0738414613792915 0.05862159095530826 -0.4048667731871409 1.373945369691044 -0.4912521113858469 1.466627653784675 0.11425880934509931 -0.1698120998292756|0.8542848465346579 0.8480929048923805 0.8709829135954363 0.8336016892116097 0.8592280273508884 0.8599320096174974 0.8760567890067005 0.8709444797969196 0.8706003940905398 0.8753185908751423 0.822724963286988 0.858115590541876 0.8753251143260217 0.865931932428963 0.8435624378871736 0.8658057317699074 0.8764572038714522 0.877201882440454 0.8354622855453908 0.8414977042172702 0.8532589234383838 0.8704919079343838 0.85296034307301 0.8773591967211498 0.8740144232114146 0.8373488471677143 0.8731046052631619 0.8391774519662836 0.877150104696386 0.8768583790371726|0.23949103308002032 0.018406735330422155 0.005025123950061676 0.06815472831322845 0.012036562510564647 0.012754262313209763 0.0024547241582397925 0.003988500602333767 0.00517721733087679 0.0012793517126906805 0.23095608898489078 0.01607363978297711 0.004034769245934013 0.034104206412779024 0.07122478611188389 0.02060429043618238 0.0010525228002004807 0.00034601642089860724 0.2008455325350185 0.020604564759176602 0.013799822042179463 0.004874659759529969 0.01747026417892166 0.00012498096683184604 0.0028496352252497512 0.033635519066572785 0.014877290696664037 0.1479618860246069 0.00015177534250481129 0.000977492817407538|-0.9922076090176356 0.2770802566611085 -0.1409692474366909 0.5424379135295905 -0.22115839537991783 -0.22747002982419623 0.09795570083930116 0.12559576266699518 -0.14314954307153493 -0.07077656028384477 1.0117440539151417 0.2559009808990806 0.1256899603168177 0.3693863529475254 -0.5479727611943878 -0.2871567320710277 0.06411293646020773 0.036729027313089274 0.9291051463060312 -0.29545368733975563 -0.23846054459899582 -0.13892104554327125 -0.26839938948928105 0.022070142359492527 -0.10578806249856931 0.3793615121015852 -0.24196707408208887 0.7939291546949385 0.024326930735984745 -0.061757251348820236|1.6117467277807884 0.9515229616157231 1.1265779334576418 0.9098540140618934 1.030944957726413 1.0404638953194432 1.2402858108689405 1.1146485364114793 1.122113490145753 1.1479428277698018 0.979174662800049 1.0341272283030576 1.2434268508970443 1.2378752606886008 1.0090252174561545 1.1551104867120148 1.1919669124741792 1.2315343158816785 1.1036553480093365 0.9049607826739435 0.9831475517405036 1.1173661388057912 0.9901067664104647 1.256452525848507 1.1542000846688465 0.8937256278853579 1.333879746576154 1.0799612498152864 1.1581594544990603 1.2418240095654034|-0.007877211483176034 -0.10014807518788657 0.031643287461394096 0.0327808777745204 -0.011934626070662447 -0.0029386630548223374 -0.013360783254075427 0.002202402387936444 0.007341358183723877 0.038303950354108544 0.03823911101683018 0.021252282306573583 -0.028686837556588605 0.007759788590690345 -0.009581267107341824 -0.02864761448461798 0.012244819104963202 -0.008182404543353217 0.009707551073474888 -0.008350449836057941 0.005082149864036284 0.013919459180227372 0.0044004026650316065 -0.0006972721372123267 -0.017961641570131453 0.002129275801869153 -0.008783072001071743 -0.00925415781120082 0.0030549214569396406 -0.0008949044511281751 0.04184516716032241 -0.06474920342883642 -0.06434874877038663 0.030647589468989527 -0.016913809575906817 0.007850741651995879 0.0068027503871969566 -0.0036915928332351845 -0.010040568501010039 0.03202907845986884 -0.023311803843102632 0.030451468724255644 -0.04509555902682153 0.05230975964635439 -0.004428682654722743 -0.021945847870741095 -0.017729017789722353 -0.016899322032371107 0.007119934142458956 3.946534151099484e-05 0.0049994964577707215 0.0033634692882568524 0.0012699821255763818 0.0028206780557545135 0.056912821140190015 0.03289791792354573 0.07992849083616242 -0.037742661804263396 0.0021478409303469686 -0.010250758303392298 -0.02680316193847915 -0.0036292275623790874 0.0042077725373710784 -0.017942429780282043 0.003333183731312052 -0.007536597548666633 -0.027426829978044465 -0.013233595500587227 -0.0034224249041485875 0.0020062080926780794 -0.0021414033537376417 0.0003030663774112907 -0.009004737104138546 -0.005853194987702153 0.003096592081736321 0.031437342076364456 0.02277733935736012 -0.005306335485523348 -0.007571130210158207 0.0024554337286126623 0.022381395933340074 0.013852131525171257 0.0499108042137648 -0.0587455120616244 0.0030216985818094263 -0.00014910720814396844 -0.00028680356504909803 -0.0035835183588043763 0.0017388708838378707 0.0048341840095325475|-0.05992401785551188 -0.9104594712423753 0.3049097789703838 0.2511934269016282 -0.10929142807000262 -0.028523237786270327 -0.09969041537889164 0.019638474454086608 0.06938398472648484 0.2986180822607876 0.356262339463154 0.20986472649592564 -0.21697283395091488 0.07013941974570288 -0.09179245221628134 -0.21649878865424904 0.11058824668997776 -0.0783266029961968 0.07201260920877639 -0.07402839372189189 0.04775377044129921 0.10386351428503711 0.03923942749596532 -0.006590286571152665 -0.13407823630146665 0.018994758373604655 -0.08304625316638527 -0.0687071399954428 0.02710532447561133 -0.00841594667545454 0.33053827355431314 -0.6112240992275262 -0.6438399057472747 0.2321034796393945 -0.15307926155496746 0.07531081595858252 0.05050638312144772 -0.0327540584155815 -0.09442377813364689 0.24037639101516003 -0.2090801674059453 0.28947892319579027 -0.3474142787620399 0.48159969754369625 -0.04321651949229665 -0.16472633275898568 -0.1590321511363989 -0.16067240142485686 0.05279300510789065 0.0003497082392350846 0.046955666502858366 0.02491833578160261 0.011243946428105769 0.02646954184417804 0.44270495861076 0.3058174602320392 0.7875302101877659 -0.29148130976367914 0.019823023371900946 -0.100275657338652 -0.20414385596660575 -0.03303346082092191 0.040594189557184183 -0.13395151788263568 0.029738237761751777 -0.07126939068949499 -0.20896709084324464 -0.12049519537115382 -0.03302916138513926 0.014860371524231773 -0.01895578437520973 0.0028434970655044603 -0.06695508422776501 -0.0520109883604408 0.029164723190769494 0.2439891512506311 0.21126000213572005 -0.05216518318859213 -0.0563541052367369 0.021841509631085533 0.2110150108510314 0.10727386360078138 0.46191437269915214 -0.5762531958174292 0.02238764148189632 -0.0013202173422634633 -0.0026915539250115706 -0.026558974359549296 0.015401343014878971 0.04538226636716952|20.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0",
}

@(private = "file")
DG_LCS := [?]string {
	"11.43 12.07 13.17 5.75 12.88 8.79 0.6 11.9 4.98 10.78 16.85 3.59 11.24 12.64 12.55 10.67 3.01 7.7 1.27 9.0 11.34 14.28 21.1 3.98 10.35 15.48 10.25 14.65 10.67 7.3 4.44 2.02 12.7 12.78 12.49 11.14 13.3 11.77 6.86 14.13 5.13 2.81 7.81 7.56 9.22 18.56 7.72 9.24 8.89 4.71",
	"29.35 23.32 23.8 41.89 42.19 31.72 39.74 44.75 46.64 47.64 24.42 46.31 27.84 25.06 23.31 25.62 46.05 47.32 34.03 41.31 31.16 24.52 27.01 41.74 21.8 32.54 25.95 24.71 32.61 45.04 43.56 41.18 44.19 46.26 28.96 31.94 31.92 27.74 21.44 23.49 43.42 46.12 23.27 29.81 46.4 45.25 41.12 28.13 43.69 47.2",
	"2.87 4.41 4.43 1.67 0.83 2.85 1.34 0.67 1.06 1.14 3.93 1.19 2.37 4.7 3.35 3.1 0.87 0.58 3.08 0.96 4.19 3.48 1.91 0.91 3.73 2.47 3.67 3.25 3.17 1.21 1.2 1.05 1.28 1.12 2.85 2.28 1.52 2.87 4.54 3.73 1.08 1.21 4.46 3.43 0.9 0.56 1.73 2.72 2.07 0.66",
	"2329.68 1507.99 2108.47 189.13 728.47 2982.88 662.86 289.52 276.65 471.24 2496.53 287.77 1681.25 2213.82 2457.12 870.85 289.71 232.44 1900.1 88.94 1139.95 1390.0 1257.28 207.68 2449.39 601.05 2231.03 1740.7 1487.52 325.54 568.56 220.56 400.06 152.01 579.51 651.11 250.96 768.79 3299.49 2630.96 389.66 249.87 1813.93 4001.89 813.39 138.33 380.47 766.54 123.58 242.69",
	"2.87 3.93 3.82 0.22 4.56 2.43 2.67 6.51 3.08 2.8 3.99 2.19 4.32 4.52 3.44 6.28 1.48 3.19 1.12 1.54 2.99 3.54 8.21 5.81 1.57 8.12 3.62 7.66 1.76 2.48 3.61 1.03 0.67 2.0 7.48 2.19 2.0 4.35 3.01 2.7 2.96 1.13 2.01 2.45 0.53 5.14 10.23 1.88 16.71 5.08",
}

@(private = "file")
DG_LCS_DFBETAS_1000 := "12 -10 -27 45 0 -10 6 41 -37 -8 -64 51 121 -35 -7 6 -13 -23 32 41 90 -62 -179 120 68 5 -7 10 -35 -3 -199 133 220 -20 120 21 -6 -83 52 111 39 -52 -25 2 9 -234 284 142 56 -33 -41 21 47 152 49 72 -95 -61 20 48 -113 111 117 -44 -17 -166 147 219 -29 24 -8 8 8 -7 0 -148 164 29 157 -60 16 -55 6 6 97 -2 10 -10 8 -2 248 -274 -233 -126 185 21 -16 -14 -14 -19 -310 296 482 -257 -93 66 -71 3 -70 -29 640 -656 -674 146 389 -169 135 219 5 -169 -68 69 44 -28 49 37 -49 8 -87 153 2 0 -6 -16 -1 14 -17 -12 4 23 -60 65 94 -26 -65 -12 18 10 -5 -10 28 -53 14 -35 -8 -232 164 158 144 270 -72 147 91 -86 -287 -157 227 157 -111 -171 -21 26 -4 40 -28 22 -20 -7 -20 -16 144 -135 -92 -70 -58 -30 31 4 35 5 101 -82 -62 -255 -13 43 -46 -44 91 -19 -11 -12 26 2 25 74 -105 -77 44 103 47 -36 -171 126 100 69 -73 37 -233 -33 -51 101 -34 114 -124 164 -79 -339 94 228 110 -100 -57 -7 -295 -134 129 30 131 100 551 -483 -380 -19 -1024 37 -61 32 -50 -72"

@(private = "file")
DG_VIF_CASES := [?]string {
	"99999.37361 99998.70973 99999.35688 99999.68649 99999.67515 99999.44055 99998.50587 100001.15775 100000.37338 99999.15865 99999.36715 99998.9984 99999.00139 100000.87598 99999.87726 100000.50406 100000.67299 99999.78438 99998.90966 100001.25509 99998.69824 99999.60092 99999.24051 100001.48012 99999.99547 99998.08776 100000.45332 99999.85315 100000.14557 100000.41478 ; -0.57641 -0.80379 0.01261 -0.33832 0.26509 -0.05976 -1.06048 0.65147 0.42602 -0.84796 -0.46573 -0.63768 -1.4621 0.19278 -0.2898 0.25988 0.96635 -0.13073 -1.30105 1.25619 -0.79196 -0.3351 -0.65092 1.67144 0.13234 -1.82525 0.48793 -0.14173 -0.19698 0.51363 ; -0.85079 -1.21377 0.70085 0.12515 0.66814 0.13218 -1.20845 0.86785 0.34702 -0.83896 0.27639 -0.91846 -0.9762 1.2846 -0.04867 1.00954 0.39236 -0.11402 -1.58509 1.18897 -0.62471 -0.3982 -0.58298 0.92484 -0.73815 -1.61226 0.66411 0.33205 0.4425 0.25045|7.811097319362091 7.386262815480921 3.9160154987336364",
	"100001.71081 99999.60629 99999.54585 100000.07827 99999.85507 100000.29957 99999.91765 100000.33813 100001.33109 100000.65809 99999.66415 100001.02916 100001.00611 99999.23045 100000.46053 100000.47127 99999.84167 100000.01628 100000.39065 99999.37342 99999.46831 99998.76927 99999.40066 99999.77705 99999.08132 99998.00502 100001.17008 99999.50975 100000.95485 99998.94517 99998.03064 100000.22521 100001.20477 100001.17127 100000.68494 99999.85819 99999.07783 100000.27056 100000.93795 100000.4832 99998.39443 99999.52567 100000.77466 100001.23311 99998.72028 100001.72381 99999.86156 100000.98622 100000.51517 99999.80405 ; 1.55624 0.8011 -0.88337 -0.20185 -0.29794 -0.87836 -1.45541 -0.59634 -0.06808 0.4051 -0.56229 0.02389 -0.29451 -0.16134 -1.17168 0.01968 -1.09254 -0.39521 1.60698 -1.45855 -1.5176 0.65891 -0.15469 0.52256 0.74264 -1.06127 0.88041 0.53683 -0.0808 -0.36565 -0.99033 -0.09772 0.45404 1.44542 0.26788 -0.8429 -0.06879 -0.31879 0.66846 0.28148 -0.22691 -0.67759 0.53496 -0.03927 0.26332 -0.31523 0.26751 -0.69861 0.35554 -1.05912 ; 0.55109 -0.74871 -2.14283 0.63381 -2.76945 0.75347 -0.94166 -0.57003 1.84614 0.55612 0.3112 -0.16007 -0.73752 0.88324 -0.36501 -0.43041 0.03425 -0.97703 -0.01114 -0.49058 -0.08127 1.38318 -0.69919 0.13633 -0.24658 -0.60157 2.74346 0.32745 -0.6844 -1.36025 -0.675 -0.61677 -0.3269 0.61525 0.55908 -0.44896 -0.76184 -0.85009 0.25603 -0.51416 -1.32481 -0.61624 -1.11045 0.95974 -1.53249 -0.82979 -1.34551 0.84124 0.42771 -0.14613 ; 0.70715 -0.63618 0.11439 -0.12455 -0.56803 0.31391 -1.18231 0.0437 1.15523 0.22171 -1.29341 -0.3724 -0.51429 -0.89394 0.92839 1.01841 -1.6113 -1.35118 1.08426 0.21662 -0.00153 0.42889 -0.09411 0.63939 -0.05767 -1.42463 1.3711 -0.08343 -0.08114 0.46285 -1.10382 -1.41764 0.87545 0.56919 1.3648 -0.85134 -1.07619 -0.03007 0.89687 0.73659 -1.12754 0.85716 -1.10061 1.02586 -1.02115 -0.63553 0.08223 0.85005 0.37744 -0.27669|1.4059073439742305 1.23200906864112 1.3465253152336283 1.5855582949760538",
}

@(private = "file")
DG_GVIF := "0.4507 -0.1016 0.2711 0.1827 2.15 -0.6751 -0.0436 1.1863 0.917 -0.189 0.06 -0.7862 0.2437 0.9122 0.5196 0.4266 -0.6177 0.0122 1.1131 0.2905 0.1585 -0.5588 -0.4056 0.5804 1.7447 -1.0224 1.2049 1.1864 0.6362 1.1745 -1.7456 -0.1309 2.7155 -0.6942 0.2755 -0.6294 -0.7397 0.1814 -0.7066 -0.2254|-0.2392 0.8317 -0.7413 0.6073 -0.1251 1.1941 0.2985 1.4639 0.2513 -0.724 -0.3038 -1.4469 -1.689 0.6902 1.9795 -1.9506 1.1596 0.5958 -1.0609 0.1703 -1.4799 -1.5053 1.8597 1.6477 0.4487 -0.8885 -0.7674 -1.3485 -0.6501 -0.464 -1.5068 0.4712 -0.9003 -1.5801 0.6027 -0.1004 0.6022 0.5317 -0.4103 0.4694|0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0|1.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 1.0 1.0 1.0 0.0 1.0 1.0 0.0 1.0 0.0 1.0 0.0 0.0 1.0 0.0|-0.1014 0.5098 -0.0669 -0.8639 -1.174 0.9674 1.6703 0.3895 0.5572 0.2268 -0.0569 -0.8772 -0.0203 1.4562 0.4776 -2.7445 1.485 3.7638 -0.8137 -1.1012 2.1543 -1.092 1.822 1.3529 -0.3716 -1.3292 -2.5242 -0.0446 -2.9982 -0.032 0.5065 0.806 -0.5519 -0.3383 1.057 0.9854 0.969 0.0247 -0.1438 -0.4375|1.471923503149556 1.2132285453077487 1.3971299613240695 1.0871993937213171 1.6685957730491487 1.2917413723532853"

@(private = "file")
DG_NIST := [?]string {
	"Misra1a|1|0|10.07 14.73 17.94 23.93 29.61 35.18 40.02 44.82 50.76 55.05 61.01 66.4 75.47 81.78|77.6 114.9 141.1 190.8 239.9 289.0 332.8 378.4 434.8 477.3 536.8 593.1 689.1 760.0|500.0 0.0001|238.94212918 0.00055015643181|2.7070075241 7.2668688436e-06|-|0.12455138894 0.1018787633",
	"Misra1a|2|1|10.07 14.73 17.94 23.93 29.61 35.18 40.02 44.82 50.76 55.05 61.01 66.4 75.47 81.78|77.6 114.9 141.1 190.8 239.9 289.0 332.8 378.4 434.8 477.3 536.8 593.1 689.1 760.0|250.0 0.0005|238.94212918 0.00055015643181|2.7070075241 7.2668688436e-06|-|0.12455138894 0.1018787633",
	"Chwirut2|1|0|92.9 57.1 31.05 11.5875 8.025 63.6 21.4 14.25 8.475 63.8 26.8 16.4625 7.125 67.3 41.0 21.15 8.175 81.5 13.12 59.9 14.62 32.9 5.44 12.56 5.44 32.0 13.95 75.8 20.0 10.42 59.5 21.67 8.55 62.0 20.2 7.76 3.75 11.81 54.7 23.7 11.55 61.3 17.7 8.74 59.2 16.3 8.62 81.0 4.87 14.62 81.7 17.17 81.3 28.9|0.5 1.0 1.75 3.75 5.75 0.875 2.25 3.25 5.25 0.75 1.75 2.75 4.75 0.625 1.25 2.25 4.25 0.5 3.0 0.75 3.0 1.5 6.0 3.0 6.0 1.5 3.0 0.5 2.0 4.0 0.75 2.0 5.0 0.75 2.25 3.75 5.75 3.0 0.75 2.5 4.0 0.75 2.5 4.0 0.75 2.5 4.0 0.5 6.0 3.0 0.5 2.75 0.5 1.75|0.1 0.01 0.02|0.16657666537 0.0051653291286 0.012150007096|0.03830328681 0.00066621605126 0.0015304234767|-|513.04802941 3.171713304",
	"Lanczos3|2|0|2.5134 2.0443 1.6684 1.3664 1.1232 0.9269 0.7679 0.6389 0.5338 0.4479 0.3776 0.3197 0.272 0.2325 0.1997 0.1723 0.1493 0.1301 0.1138 0.1 0.0883 0.0783 0.0698 0.0624|0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 1.0 1.05 1.1 1.15|0.5 0.7 3.6 4.2 4.0 6.3|0.086816414977 0.95498101505 0.84400777463 2.9515951832 1.5825685901 4.9863565084|0.017197908859 0.097041624475 0.041488663282 0.10766312506 0.058371576281 0.034436403035|-|1.6117193594e-08 2.9923229172e-05",
	"Kirby2|1|0|0.0082 0.0112 0.0149 0.0198 0.0248 0.0324 0.042 0.0549 0.0719 0.0963 0.1291 0.171 0.2314 0.3227 0.4809 0.7084 1.022 1.458 1.952 2.541 3.223 3.999 4.852 5.732 6.727 7.835 9.025 10.267 11.578 12.944 14.377 15.856 17.331 18.885 20.575 22.32 22.303 23.46 24.06 25.272 25.853 27.11 27.658 28.924 29.511 30.71 31.35 32.52 33.23 34.33 35.06 36.17 36.84 38.01 38.67 39.87 40.03 40.5 41.37 41.67 42.31 42.73 43.46 44.14 44.55 45.22 45.92 46.3 47.0 47.68 48.06 48.74 49.41 49.76 50.43 51.11 51.5 52.12 52.76 53.18 53.78 54.46 54.83 55.4 56.43 57.03 58.0 58.61 59.58 60.11 61.1 61.65 62.59 63.12 64.03 64.62 65.49 66.03 66.89 67.42 68.23 68.77 69.59 70.11 70.86 71.43 72.16 72.7 73.4 73.93 74.6 75.16 75.82 76.34 76.98 77.48 78.08 78.6 79.17 79.62 79.88 80.19 80.66 81.22 81.66 82.16 82.59 83.14 83.5 84.0 84.4 84.89 85.26 85.74 86.07 86.54 86.89 87.32 87.65 88.1 88.43 88.83 89.12 89.54 89.85 90.25 90.55 90.93 91.2 91.55 92.2|9.65 10.74 11.81 12.88 14.06 15.28 16.63 18.19 19.88 21.84 24.0 26.25 28.86 31.85 35.79 40.18 44.74 49.53 53.94 58.29 62.63 67.03 71.25 75.22 79.33 83.56 87.75 91.93 96.1 100.28 104.46 108.66 112.71 116.88 121.33 125.79 125.79 128.74 130.27 133.33 134.79 137.93 139.33 142.46 143.9 146.91 148.51 151.41 153.17 155.97 157.76 160.56 162.3 165.21 166.9 169.92 170.32 171.54 173.79 174.57 176.25 177.34 179.19 181.02 182.08 183.88 185.75 186.8 188.63 190.45 191.48 193.35 195.22 196.23 198.05 199.97 201.06 202.83 204.69 205.86 207.58 209.5 210.65 212.33 215.43 217.16 220.21 221.98 225.06 226.79 229.92 231.69 234.77 236.6 239.63 241.5 244.48 246.4 249.35 251.32 254.22 256.24 259.11 261.18 264.02 266.13 268.94 271.09 273.87 276.08 278.83 281.08 283.81 286.11 288.81 291.08 293.75 295.99 298.64 300.84 302.02 303.48 305.65 308.27 310.41 313.01 315.12 317.71 319.79 322.36 324.42 326.98 329.01 331.56 333.56 336.1 338.08 340.6 342.57 345.08 347.02 349.52 351.44 353.93 355.83 358.32 360.2 362.67 364.53 367.0 371.3|2.0 -0.1 0.003 -0.001 1e-05|1.6745063063 -0.13927397867 0.0025961181191 -0.001724181187 2.1664802578e-05|0.087989634338 0.0041182041386 4.1856520458e-05 5.8931897355e-05 2.0129761919e-07|-|3.9050739624 0.16354535131",
	"ENSO|1|0|12.9 11.3 10.6 11.2 10.9 7.5 7.7 11.7 12.9 14.3 10.9 13.7 17.1 14.0 15.3 8.5 5.7 5.5 7.6 8.6 7.3 7.6 12.7 11.0 12.7 12.9 13.0 10.9 10.4 10.2 8.0 10.9 13.6 10.5 9.2 12.4 12.7 13.3 10.1 7.8 4.8 3.0 2.5 6.3 9.7 11.6 8.6 12.4 10.5 13.3 10.4 8.1 3.7 10.7 5.1 10.4 10.9 11.7 11.4 13.7 14.1 14.0 12.5 6.3 9.6 11.7 5.0 10.8 12.7 10.8 11.8 12.6 15.7 12.6 14.8 7.8 7.1 11.2 8.1 6.4 5.2 12.0 10.2 12.7 10.2 14.7 12.2 7.1 5.7 6.7 3.9 8.5 8.3 10.8 16.7 12.6 12.5 12.5 9.8 7.2 4.1 10.6 10.1 10.1 11.9 13.6 16.3 17.6 15.5 16.0 15.2 11.2 14.3 14.5 8.5 12.0 12.7 11.3 14.5 15.1 10.4 11.5 13.4 7.5 0.6 0.3 5.5 5.0 4.6 8.2 9.9 9.2 12.5 10.9 9.9 8.9 7.6 9.5 8.4 10.7 13.6 13.7 13.7 16.5 16.8 17.1 15.4 9.5 6.1 10.1 9.3 5.3 11.2 16.6 15.6 12.0 11.5 8.6 13.8 8.7 8.6 8.6 8.7 12.8 13.2 14.0 13.4 14.8|1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0 21.0 22.0 23.0 24.0 25.0 26.0 27.0 28.0 29.0 30.0 31.0 32.0 33.0 34.0 35.0 36.0 37.0 38.0 39.0 40.0 41.0 42.0 43.0 44.0 45.0 46.0 47.0 48.0 49.0 50.0 51.0 52.0 53.0 54.0 55.0 56.0 57.0 58.0 59.0 60.0 61.0 62.0 63.0 64.0 65.0 66.0 67.0 68.0 69.0 70.0 71.0 72.0 73.0 74.0 75.0 76.0 77.0 78.0 79.0 80.0 81.0 82.0 83.0 84.0 85.0 86.0 87.0 88.0 89.0 90.0 91.0 92.0 93.0 94.0 95.0 96.0 97.0 98.0 99.0 100.0 101.0 102.0 103.0 104.0 105.0 106.0 107.0 108.0 109.0 110.0 111.0 112.0 113.0 114.0 115.0 116.0 117.0 118.0 119.0 120.0 121.0 122.0 123.0 124.0 125.0 126.0 127.0 128.0 129.0 130.0 131.0 132.0 133.0 134.0 135.0 136.0 137.0 138.0 139.0 140.0 141.0 142.0 143.0 144.0 145.0 146.0 147.0 148.0 149.0 150.0 151.0 152.0 153.0 154.0 155.0 156.0 157.0 158.0 159.0 160.0 161.0 162.0 163.0 164.0 165.0 166.0 167.0 168.0|11.0 3.0 0.5 40.0 -0.7 -1.3 25.0 -0.3 1.4|10.510749193 3.0762128085 0.53280138227 44.3110887 -1.6231428586 0.52554493756 26.88761444 0.21232288488 1.4966870418|0.17488832467 0.24310052139 0.24354686618 0.94408025976 0.28078369611 0.48073701119 0.4161293913 0.51460022911 0.25434468893|-|788.53978668 2.2269642403",
	"MGH09|1|1|0.1957 0.1947 0.1735 0.16 0.0844 0.0627 0.0456 0.0342 0.0323 0.0235 0.0246|4.0 2.0 1.0 0.5 0.25 0.167 0.125 0.1 0.0833 0.0714 0.0625|25.0 39.0 41.5 39.0|0.19280693458 0.19128232873 0.12305650693 0.13606233068|0.011435312227 0.19633220911 0.080842031232 0.090025542308|-|0.00030750560385 0.0066279236551",
	"MGH09|2|0|0.1957 0.1947 0.1735 0.16 0.0844 0.0627 0.0456 0.0342 0.0323 0.0235 0.0246|4.0 2.0 1.0 0.5 0.25 0.167 0.125 0.1 0.0833 0.0714 0.0625|0.25 0.39 0.415 0.39|0.19280693458 0.19128232873 0.12305650693 0.13606233068|0.011435312227 0.19633220911 0.080842031232 0.090025542308|-|0.00030750560385 0.0066279236551",
	"Thurber|1|0|80.574 84.248 87.264 87.195 89.076 89.608 89.868 90.101 92.405 95.854 100.696 101.06 401.672 390.724 567.534 635.316 733.054 759.087 894.206 990.785 1090.109 1080.914 1122.643 1178.351 1260.531 1273.514 1288.339 1327.543 1353.863 1414.509 1425.208 1421.384 1442.962 1464.35 1468.705 1447.894 1457.628|-3.067 -2.981 -2.921 -2.912 -2.84 -2.797 -2.702 -2.699 -2.633 -2.481 -2.363 -2.322 -1.501 -1.46 -1.274 -1.212 -1.1 -1.046 -0.915 -0.714 -0.566 -0.545 -0.4 -0.309 -0.109 -0.103 0.01 0.119 0.377 0.79 0.963 1.006 1.115 1.572 1.841 2.047 2.2|1000.0 1000.0 400.0 40.0 0.7 0.3 0.03|1288.13968 1491.0792535 583.23836877 75.416644291 0.96629502864 0.39797285797 0.049727297349|4.6647963344 39.571156086 28.698696102 5.567537027 0.031333340687 0.014984928198 0.0065842344623|-|5642.7082397 13.714600784",
	"BoxBOD|2|0|109.0 149.0 149.0 191.0 213.0 224.0|1.0 2.0 3.0 5.0 7.0 10.0|100.0 0.75|213.80940889 0.54723748542|12.354515176 0.10455993237|-|1168.0088766 17.088072423",
	"Rat42|1|0|8.93 10.8 18.59 22.33 39.35 56.11 61.73 64.62 67.08|9.0 14.0 21.0 28.0 42.0 57.0 63.0 70.0 79.0|100.0 1.0 0.1|72.462237576 2.6180768402 0.067359200066|1.7340283401 0.088295217536 0.0034465663377|-|8.0565229338 1.1587725499",
	"MGH10|1|0|34780.0 28610.0 23650.0 19630.0 16370.0 13720.0 11540.0 9744.0 8261.0 7030.0 6005.0 5147.0 4427.0 3820.0 3307.0 2872.0|50.0 55.0 60.0 65.0 70.0 75.0 80.0 85.0 90.0 95.0 100.0 105.0 110.0 115.0 120.0 125.0|2.0 400000.0 25000.0|0.005609636471 6181.3463463 345.22363462|0.00015687892471 23.309021107 0.78486103508|-|87.945855171 2.6009740065",
	"MGH10|2|0|34780.0 28610.0 23650.0 19630.0 16370.0 13720.0 11540.0 9744.0 8261.0 7030.0 6005.0 5147.0 4427.0 3820.0 3307.0 2872.0|50.0 55.0 60.0 65.0 70.0 75.0 80.0 85.0 90.0 95.0 100.0 105.0 110.0 115.0 120.0 125.0|0.02 4000.0 250.0|0.005609636471 6181.3463463 345.22363462|0.00015687892471 23.309021107 0.78486103508|-|87.945855171 2.6009740065",
	"Eckerle4|1|1|0.0001575 0.0001699 0.000235 0.0003102 0.0004917 0.000871 0.0017418 0.00464 0.0065895 0.0097302 0.0149002 0.023731 0.0401683 0.0712559 0.1264458 0.2073413 0.2902366 0.3445623 0.3698049 0.3668534 0.3106727 0.2078154 0.1164354 0.0616764 0.03372 0.0194023 0.0117831 0.0074357 0.0022732 0.00088 0.0004579 0.0002345 0.0001586 0.0001143 7.1e-05|400.0 405.0 410.0 415.0 420.0 425.0 430.0 435.0 436.5 438.0 439.5 441.0 442.5 444.0 445.5 447.0 448.5 450.0 451.5 453.0 454.5 456.0 457.5 459.0 460.5 462.0 463.5 465.0 470.0 475.0 480.0 485.0 490.0 495.0 500.0|1.0 10.0 500.0|1.5543827178 4.0888321754 451.54121844|0.015408051163 0.046803020753 0.046800518816|-|0.0014635887487 0.0067629245447",
	"Eckerle4|2|0|0.0001575 0.0001699 0.000235 0.0003102 0.0004917 0.000871 0.0017418 0.00464 0.0065895 0.0097302 0.0149002 0.023731 0.0401683 0.0712559 0.1264458 0.2073413 0.2902366 0.3445623 0.3698049 0.3668534 0.3106727 0.2078154 0.1164354 0.0616764 0.03372 0.0194023 0.0117831 0.0074357 0.0022732 0.00088 0.0004579 0.0002345 0.0001586 0.0001143 7.1e-05|400.0 405.0 410.0 415.0 420.0 425.0 430.0 435.0 436.5 438.0 439.5 441.0 442.5 444.0 445.5 447.0 448.5 450.0 451.5 453.0 454.5 456.0 457.5 459.0 460.5 462.0 463.5 465.0 470.0 475.0 480.0 485.0 490.0 495.0 500.0|1.5 5.0 450.0|1.5543827178 4.0888321754 451.54121844|0.015408051163 0.046803020753 0.046800518816|-|0.0014635887487 0.0067629245447",
	"Rat43|1|1|16.08 33.83 65.8 97.2 191.55 326.2 386.87 520.53 590.03 651.92 724.93 699.56 689.96 637.56 717.41|1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0|100.0 10.0 1.0 1.0|699.6415127 5.2771253025 0.75962938329 1.2792483859|16.302297817 2.0828735829 0.19566123451 0.68761936385|-|8786.404908 28.262414662",
	"Rat43|2|0|16.08 33.83 65.8 97.2 191.55 326.2 386.87 520.53 590.03 651.92 724.93 699.56 689.96 637.56 717.41|1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0|700.0 5.0 0.75 1.3|699.6415127 5.2771253025 0.75962938329 1.2792483859|16.302297817 2.0828735829 0.19566123451 0.68761936385|-|8786.404908 28.262414662",
	"Bennett5|1|0|-34.834702 -34.3932 -34.152901 -33.979099 -33.845901 -33.732899 -33.640301 -33.5592 -33.486801 -33.4231 -33.365101 -33.313 -33.260899 -33.2174 -33.176899 -33.139198 -33.101601 -33.066799 -33.035 -33.003101 -32.971298 -32.942299 -32.916302 -32.890202 -32.864101 -32.841 -32.817799 -32.797501 -32.7743 -32.757 -32.733799 -32.7164 -32.6991 -32.678799 -32.6614 -32.644001 -32.626701 -32.612202 -32.597698 -32.583199 -32.568699 -32.554298 -32.539799 -32.525299 -32.510799 -32.499199 -32.487598 -32.473202 -32.461601 -32.435501 -32.435501 -32.4268 -32.4123 -32.400799 -32.392101 -32.380501 -32.366001 -32.3573 -32.348598 -32.339901 -32.3284 -32.319698 -32.311001 -32.2994 -32.290699 -32.282001 -32.2733 -32.264599 -32.256001 -32.247299 -32.238602 -32.2299 -32.224098 -32.215401 -32.2038 -32.198002 -32.1894 -32.183601 -32.1749 -32.169102 -32.1633 -32.154598 -32.145901 -32.140099 -32.131401 -32.125599 -32.119801 -32.111198 -32.1054 -32.096699 -32.0909 -32.088001 -32.0793 -32.073502 -32.067699 -32.061901 -32.056099 -32.050301 -32.044498 -32.038799 -32.033001 -32.027199 -32.0243 -32.018501 -32.012699 -32.004002 -32.001099 -31.9953 -31.9895 -31.9837 -31.9779 -31.972099 -31.969299 -31.963501 -31.957701 -31.9519 -31.9461 -31.9403 -31.937401 -31.931601 -31.9258 -31.922899 -31.917101 -31.911301 -31.9084 -31.902599 -31.8969 -31.893999 -31.888201 -31.8853 -31.882401 -31.8766 -31.873699 -31.867901 -31.862101 -31.8592 -31.8563 -31.8505 -31.8447 -31.841801 -31.8389 -31.833099 -31.8302 -31.827299 -31.8216 -31.818701 -31.812901 -31.809999 -31.8071 -31.8013 -31.798401 -31.7955 -31.7897 -31.7868|7.447168 8.102586 8.452547 8.711278 8.916774 9.087155 9.23259 9.359535 9.472166 9.573384 9.665293 9.749461 9.827092 9.899128 9.966321 10.02928 10.08851 10.14443 10.19738 10.24767 10.29556 10.34125 10.38495 10.42682 10.467 10.50564 10.54283 10.57869 10.61331 10.64678 10.67915 10.71052 10.74092 10.77044 10.7991 10.82697 10.85408 10.88047 10.90619 10.93126 10.95572 10.97959 11.00291 11.0257 11.04798 11.06977 11.0911 11.11198 11.13244 11.15248 11.17213 11.19141 11.21031 11.22887 11.24709 11.26498 11.28256 11.29984 11.31682 11.33352 11.34994 11.3661 11.382 11.39766 11.41307 11.42824 11.4432 11.45793 11.47244 11.48675 11.50086 11.51477 11.52849 11.54202 11.55538 11.56855 11.58156 11.59442 11.607121 11.61964 11.632 11.64421 11.65628 11.6682 11.67998 11.69162 11.70313 11.71451 11.72576 11.73688 11.74789 11.75878 11.76955 11.7802 11.79073 11.80116 11.81148 11.8217 11.83181 11.84182 11.85173 11.86155 11.87127 11.88089 11.89042 11.89987 11.90922 11.91849 11.92768 11.93678 11.94579 11.95473 11.96359 11.97237 11.98107 11.9897 11.99826 12.00674 12.01515 12.02349 12.03176 12.03997 12.0481 12.05617 12.06418 12.07212 12.08001 12.08782 12.09558 12.10328 12.11092 12.1185 12.12603 12.1335 12.14091 12.14827 12.15557 12.16283 12.17003 12.17717 12.18427 12.19132 12.19832 12.20527 12.21217 12.21903 12.22584 12.2326 12.23932 12.24599 12.25262 12.2592 12.26575 12.27224|-2000.0 50.0 0.8|-2523.5058043 46.736564644 0.93218483193|297.15175411 1.2448871856 0.020272299378|-|0.00052404744073 0.0018629312528",
	"BoxBOD|1|0|109.0 149.0 149.0 191.0 213.0 224.0|1.0 2.0 3.0 5.0 7.0 10.0|1.0 1.0|213.80940889 0.54723748542|12.354515176 0.10455993237|-|1168.0088766 17.088072423",
}

@(private = "file")
DG_DNASE1 := "0.017 0.018 0.121 0.124 0.206 0.215 0.377 0.374 0.614 0.609 1.019 1.001 1.334 1.364 1.73 1.71|0.04882812 0.04882812 0.1953125 0.1953125 0.390625 0.390625 0.78125 0.78125 1.5625 1.5625 3.125 3.125 6.25 6.25 12.5 12.5"

@(private = "file")
DG_PUROMYCIN := "76.0 47.0 97.0 107.0 123.0 139.0 159.0 152.0 191.0 201.0 207.0 200.0|0.02 0.02 0.06 0.06 0.11 0.11 0.22 0.22 0.56 0.56 1.1 1.1"

@(private = "file")
DG_WTLOSS := "184.35 182.51 180.45 179.91 177.91 175.81 173.11 170.06 169.31 165.1 163.11 158.3 155.8 154.31 153.86 154.2 152.2 152.8 150.3 147.8 146.1 145.6 142.5 142.3 139.4 137.9 133.7 133.7 133.3 131.2 133.0 132.2 130.8 131.3 129.0 127.9 126.9 127.7 129.5 128.4 125.4 124.9 124.9 118.2 118.2 115.3 115.7 116.0 115.5 112.6 114.0 112.6|0.0 4.0 7.0 7.0 11.0 18.0 24.0 30.0 32.0 43.0 46.0 60.0 64.0 70.0 71.0 71.0 73.0 74.0 84.0 88.0 95.0 102.0 106.0 109.0 115.0 122.0 133.0 137.0 140.0 143.0 147.0 148.0 149.0 150.0 153.0 156.0 161.0 164.0 165.0 165.0 170.0 176.0 179.0 198.0 214.0 218.0 221.0 225.0 233.0 238.0 241.0 246.0"

@(private = "file")
DG_SWISS := "Courtelary    80.2 17 15 12 9.96 22.2 ; Delemont        83.1 45.1 6 9 84.84 22.2 ; Franches-Mnt    92.5 39.7 5 5 93.4 20.2 ; Moutier         85.8 36.5 12 7 33.77 20.3 ; Neuveville      76.9 43.5 17 15 5.16 20.6 ; Porrentruy      76.1 35.3 9 7 90.57 26.6 ; Broye           83.8 70.2 16 7 92.85 23.6 ; Glane           92.4 67.8 14 8 97.16 24.9 ; Gruyere         82.4 53.3 12 7 97.67 21 ; Sarine          82.9 45.2 16 13 91.38 24.4 ; Veveyse         87.1 64.5 14 6 98.61 24.5 ; Aigle           64.1 62 21 12 8.52 16.5 ; Aubonne         66.9 67.5 14 7 2.27 19.1 ; Avenches        68.9 60.7 19 12 4.43 22.7 ; Cossonay        61.7 69.3 22 5 2.82 18.7 ; Echallens       68.3 72.6 18 2 24.2 21.2 ; Grandson        71.7 34 17 8 3.3 20 ; Lausanne        55.7 19.4 26 28 12.11 20.2 ; La Vallee       54.3 15.2 31 20 2.15 10.8 ; Lavaux          65.1 73 19 9 2.84 20 ; Morges          65.5 59.8 22 10 5.23 18 ; Moudon          65 55.1 14 3 4.52 22.4 ; Nyone           56.6 50.9 22 12 15.14 16.7 ; Orbe            57.4 54.1 20 6 4.2 15.3 ; Oron            72.5 71.2 12 1 2.4 21 ; Payerne         74.2 58.1 14 8 5.23 23.8 ; Paysd'enhaut    72 63.5 6 3 2.56 18 ; Rolle           60.5 60.8 16 10 7.72 16.3 ; Vevey           58.3 26.8 25 19 18.46 20.9 ; Yverdon         65.4 49.5 15 8 6.1 22.5 ; Conthey         75.5 85.9 3 2 99.71 15.1 ; Entremont       69.3 84.9 7 6 99.68 19.8 ; Herens          77.3 89.7 5 2 100 18.3 ; Martigwy        70.5 78.2 12 6 98.96 19.4 ; Monthey         79.4 64.9 7 3 98.22 20.2 ; St Maurice      65 75.9 9 9 99.06 17.8 ; Sierre          92.2 84.6 3 3 99.46 16.3 ; Sion            79.3 63.1 13 13 96.83 18.1 ; Boudry          70.4 38.4 26 12 5.62 20.3 ; La Chauxdfnd    65.7 7.7 29 11 13.79 20.5 ; Le Locle        72.7 16.7 22 13 11.22 18.9 ; Neuchatel       64.4 17.6 35 32 16.92 23 ; Val de Ruz      77.6 37.6 15 7 4.97 20 ; ValdeTravers    67.6 18.7 25 7 8.65 19.5 ; V. De Geneve    35 1.2 37 53 42.34 18 ; Rive Droite     44.7 46.6 16 29 50.43 18.2 ; Rive Gauche     42.8 27.7 22 29 58.33 19.3"

@(private = "file")
DG_BIRTHWT := [?]string {
	"0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0",
	"19.0 33.0 20.0 21.0 18.0 21.0 22.0 17.0 29.0 26.0 19.0 19.0 22.0 30.0 18.0 18.0 15.0 25.0 20.0 28.0 32.0 31.0 36.0 28.0 25.0 28.0 17.0 29.0 26.0 17.0 17.0 24.0 35.0 25.0 25.0 29.0 19.0 27.0 31.0 33.0 21.0 19.0 23.0 21.0 18.0 18.0 32.0 19.0 24.0 22.0 22.0 23.0 22.0 30.0 19.0 16.0 21.0 30.0 20.0 17.0 17.0 23.0 24.0 28.0 26.0 20.0 24.0 28.0 20.0 22.0 22.0 31.0 23.0 16.0 16.0 18.0 25.0 32.0 20.0 23.0 22.0 32.0 30.0 20.0 23.0 17.0 19.0 23.0 36.0 22.0 24.0 21.0 19.0 25.0 16.0 29.0 29.0 19.0 19.0 30.0 24.0 19.0 24.0 23.0 20.0 25.0 30.0 22.0 18.0 16.0 32.0 18.0 29.0 33.0 20.0 28.0 14.0 28.0 25.0 16.0 20.0 26.0 21.0 22.0 25.0 31.0 35.0 19.0 24.0 45.0 28.0 29.0 34.0 25.0 25.0 27.0 23.0 24.0 24.0 21.0 32.0 19.0 25.0 16.0 25.0 20.0 21.0 24.0 21.0 20.0 25.0 19.0 19.0 26.0 24.0 17.0 20.0 22.0 27.0 20.0 17.0 25.0 20.0 18.0 18.0 20.0 21.0 26.0 31.0 15.0 23.0 20.0 24.0 15.0 23.0 30.0 22.0 17.0 23.0 17.0 26.0 20.0 26.0 14.0 28.0 14.0 23.0 17.0 21.0",
	"182.0 155.0 105.0 108.0 107.0 124.0 118.0 103.0 123.0 113.0 95.0 150.0 95.0 107.0 100.0 100.0 98.0 118.0 120.0 120.0 121.0 100.0 202.0 120.0 120.0 167.0 122.0 150.0 168.0 113.0 113.0 90.0 121.0 155.0 125.0 140.0 138.0 124.0 215.0 109.0 185.0 189.0 130.0 160.0 90.0 90.0 132.0 132.0 115.0 85.0 120.0 128.0 130.0 95.0 115.0 110.0 110.0 153.0 103.0 119.0 119.0 119.0 110.0 140.0 133.0 169.0 115.0 250.0 141.0 158.0 112.0 150.0 115.0 112.0 135.0 229.0 140.0 134.0 121.0 190.0 131.0 170.0 110.0 127.0 123.0 120.0 105.0 130.0 175.0 125.0 133.0 134.0 235.0 95.0 135.0 135.0 154.0 147.0 147.0 137.0 110.0 184.0 110.0 110.0 120.0 241.0 112.0 169.0 120.0 170.0 186.0 120.0 130.0 117.0 170.0 134.0 135.0 130.0 120.0 95.0 158.0 160.0 115.0 129.0 130.0 120.0 170.0 120.0 116.0 123.0 120.0 130.0 187.0 105.0 85.0 150.0 97.0 128.0 132.0 165.0 105.0 91.0 115.0 130.0 92.0 150.0 200.0 155.0 103.0 125.0 89.0 102.0 112.0 117.0 138.0 130.0 120.0 130.0 130.0 80.0 110.0 105.0 109.0 148.0 110.0 121.0 100.0 96.0 102.0 110.0 187.0 122.0 105.0 115.0 120.0 142.0 130.0 120.0 110.0 120.0 154.0 105.0 190.0 101.0 95.0 100.0 94.0 142.0 130.0",
	"2.0 3.0 1.0 1.0 1.0 3.0 1.0 3.0 1.0 1.0 3.0 3.0 3.0 3.0 1.0 1.0 2.0 1.0 3.0 1.0 3.0 1.0 1.0 3.0 3.0 1.0 1.0 1.0 2.0 2.0 2.0 1.0 2.0 1.0 2.0 1.0 1.0 1.0 1.0 1.0 2.0 1.0 2.0 1.0 1.0 1.0 1.0 3.0 1.0 3.0 1.0 3.0 1.0 1.0 3.0 3.0 3.0 3.0 3.0 3.0 3.0 3.0 3.0 1.0 3.0 3.0 3.0 3.0 1.0 2.0 1.0 3.0 3.0 2.0 1.0 2.0 1.0 1.0 2.0 1.0 1.0 1.0 3.0 3.0 3.0 3.0 3.0 1.0 1.0 1.0 1.0 3.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 3.0 1.0 3.0 2.0 1.0 1.0 1.0 2.0 1.0 3.0 1.0 1.0 1.0 3.0 1.0 3.0 1.0 3.0 1.0 3.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 3.0 1.0 2.0 3.0 3.0 3.0 3.0 2.0 3.0 1.0 1.0 1.0 3.0 3.0 1.0 1.0 2.0 1.0 3.0 3.0 3.0 1.0 1.0 1.0 1.0 3.0 2.0 1.0 2.0 3.0 1.0 3.0 3.0 3.0 2.0 1.0 3.0 3.0 1.0 1.0 2.0 2.0 2.0 3.0 3.0 1.0 1.0 1.0 1.0 2.0 3.0 3.0 1.0 3.0 1.0 3.0 3.0 2.0 1.0",
	"0.0 0.0 1.0 1.0 1.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 1.0 1.0 1.0 1.0 1.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 1.0 1.0 1.0 0.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 1.0 1.0 1.0 0.0 1.0 1.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0 1.0 1.0 1.0 0.0 0.0 0.0 1.0 1.0 1.0 0.0 1.0 0.0 1.0",
	"0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 2.0 1.0 0.0 0.0 2.0 1.0 2.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 2.0 0.0 0.0 1.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 1.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0",
	"0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0",
	"1.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 1.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
	"0.0 3.0 1.0 2.0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0 0.0 2.0 0.0 0.0 0.0 3.0 0.0 1.0 2.0 3.0 1.0 0.0 2.0 0.0 0.0 2.0 0.0 1.0 1.0 1.0 1.0 1.0 0.0 2.0 2.0 0.0 2.0 1.0 2.0 2.0 1.0 0.0 0.0 0.0 4.0 0.0 2.0 0.0 1.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 1.0 2.0 6.0 1.0 2.0 0.0 2.0 1.0 0.0 0.0 0.0 1.0 4.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 2.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1.0 0.0 0.0 1.0 0.0 2.0 4.0 2.0 1.0 2.0 1.0 0.0 1.0 0.0 0.0 2.0 1.0 1.0 0.0 1.0 0.0 2.0 2.0 1.0 0.0 1.0 1.0 0.0 2.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 1.0 0.0 0.0 0.0 1.0 0.0 2.0 2.0 0.0 0.0 0.0 1.0 2.0 0.0 0.0 0.0 0.0 3.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 4.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 1.0 3.0 0.0 2.0 1.0 3.0 0.0 0.0 2.0 2.0 0.0 0.0 3.0",
}

@(private = "file")
DG_FAMILY_AIC := [?]string {
	"gamma log|3 2|2.43669 1.25309 5.82288 2.47304 2.17972 1.49043 1.74193 1.70905 0.59245 1.72137 0.48258 4.21734 2.03064 0.66034 0.97198 3.65127 1.55383 1.92948 1.835 1.93564 0.95283 2.0828 3.75057 2.09944 2.12233 1.4178 2.42977 2.50575 1.04503 1.1557 2.38513 0.12796 1.67201 1.788 0.48362 1.66413 1.01064 1.60256 1.39429 0.76817 4.38266 3.69246 0.76965 0.39205 1.19877 0.77177 0.90442 1.36796 5.13896 2.50943 1.81244 0.71143 0.98222 1.27981 2.067 0.72028 1.5498 5.36911 1.03072 3.49922|-0.6518 -0.1747 1.6637 0.6591 -1.6414 -0.0052 -0.6235 0.1486 -1.6082 0.2418 0.2354 1.5756 0.3166 0.5105 -1.4931 2.2527 -1.9156 1.1018 -0.3299 -0.8806 -0.6563 -0.672 0.3802 -0.1101 1.4826 -1.8296 -0.0031 -0.8921 0.7759 -2.1181 -0.3437 0.2102 -1.4843 0.9852 0.1787 1.0069 0.9592 -0.9799 -0.7978 -0.2033 0.748 0.851 -0.7097 -0.6072 -0.7978 -0.5842 -0.2379 -0.1318 2.0581 -0.5064 -0.2887 0.4586 -0.9531 -0.3686 0.0133 0.7741 -1.316 1.3715 -0.3525 0.1694 ; 0.8471 0.6608 1.0592 0.1732 -0.0196 0.3165 -0.9957 1.2142 -0.7754 -1.2602 2.0564 -0.1364 -1.1791 1.8523 -0.3297 1.0621 -0.8295 -0.2488 -1.6885 -1.9089 -0.9764 -0.078 0.798 2.4262 -1.0319 1.009 -0.6043 -0.1525 -1.4812 -1.479 -0.7785 -1.1931 -0.0036 -0.7025 1.2507 0.153 0.1652 1.1374 0.5181 -0.0373 -0.0907 -0.1209 1.0767 0.7831 0.3659 0.7988 -0.5445 0.511 -1.4123 1.3473 0.09 0.1834 0.5994 -0.0097 -0.2541 1.1898 0.1158 -0.9159 0.4396 -1.7051|158.87945414652475",
	"gamma inverse|3 6|2.43669 1.25309 5.82288 2.47304 2.17972 1.49043 1.74193 1.70905 0.59245 1.72137 0.48258 4.21734 2.03064 0.66034 0.97198 3.65127 1.55383 1.92948 1.835 1.93564 0.95283 2.0828 3.75057 2.09944 2.12233 1.4178 2.42977 2.50575 1.04503 1.1557 2.38513 0.12796 1.67201 1.788 0.48362 1.66413 1.01064 1.60256 1.39429 0.76817 4.38266 3.69246 0.76965 0.39205 1.19877 0.77177 0.90442 1.36796 5.13896 2.50943 1.81244 0.71143 0.98222 1.27981 2.067 0.72028 1.5498 5.36911 1.03072 3.49922|-0.6518 -0.1747 1.6637 0.6591 -1.6414 -0.0052 -0.6235 0.1486 -1.6082 0.2418 0.2354 1.5756 0.3166 0.5105 -1.4931 2.2527 -1.9156 1.1018 -0.3299 -0.8806 -0.6563 -0.672 0.3802 -0.1101 1.4826 -1.8296 -0.0031 -0.8921 0.7759 -2.1181 -0.3437 0.2102 -1.4843 0.9852 0.1787 1.0069 0.9592 -0.9799 -0.7978 -0.2033 0.748 0.851 -0.7097 -0.6072 -0.7978 -0.5842 -0.2379 -0.1318 2.0581 -0.5064 -0.2887 0.4586 -0.9531 -0.3686 0.0133 0.7741 -1.316 1.3715 -0.3525 0.1694 ; 0.8471 0.6608 1.0592 0.1732 -0.0196 0.3165 -0.9957 1.2142 -0.7754 -1.2602 2.0564 -0.1364 -1.1791 1.8523 -0.3297 1.0621 -0.8295 -0.2488 -1.6885 -1.9089 -0.9764 -0.078 0.798 2.4262 -1.0319 1.009 -0.6043 -0.1525 -1.4812 -1.479 -0.7785 -1.1931 -0.0036 -0.7025 1.2507 0.153 0.1652 1.1374 0.5181 -0.0373 -0.0907 -0.1209 1.0767 0.7831 0.3659 0.7988 -0.5445 0.511 -1.4123 1.3473 0.09 0.1834 0.5994 -0.0097 -0.2541 1.1898 0.1158 -0.9159 0.4396 -1.7051|156.49431415046098",
	"IG log|4 2|2.43669 1.25309 5.82288 2.47304 2.17972 1.49043 1.74193 1.70905 0.59245 1.72137 0.48258 4.21734 2.03064 0.66034 0.97198 3.65127 1.55383 1.92948 1.835 1.93564 0.95283 2.0828 3.75057 2.09944 2.12233 1.4178 2.42977 2.50575 1.04503 1.1557 2.38513 0.12796 1.67201 1.788 0.48362 1.66413 1.01064 1.60256 1.39429 0.76817 4.38266 3.69246 0.76965 0.39205 1.19877 0.77177 0.90442 1.36796 5.13896 2.50943 1.81244 0.71143 0.98222 1.27981 2.067 0.72028 1.5498 5.36911 1.03072 3.49922|-0.6518 -0.1747 1.6637 0.6591 -1.6414 -0.0052 -0.6235 0.1486 -1.6082 0.2418 0.2354 1.5756 0.3166 0.5105 -1.4931 2.2527 -1.9156 1.1018 -0.3299 -0.8806 -0.6563 -0.672 0.3802 -0.1101 1.4826 -1.8296 -0.0031 -0.8921 0.7759 -2.1181 -0.3437 0.2102 -1.4843 0.9852 0.1787 1.0069 0.9592 -0.9799 -0.7978 -0.2033 0.748 0.851 -0.7097 -0.6072 -0.7978 -0.5842 -0.2379 -0.1318 2.0581 -0.5064 -0.2887 0.4586 -0.9531 -0.3686 0.0133 0.7741 -1.316 1.3715 -0.3525 0.1694 ; 0.8471 0.6608 1.0592 0.1732 -0.0196 0.3165 -0.9957 1.2142 -0.7754 -1.2602 2.0564 -0.1364 -1.1791 1.8523 -0.3297 1.0621 -0.8295 -0.2488 -1.6885 -1.9089 -0.9764 -0.078 0.798 2.4262 -1.0319 1.009 -0.6043 -0.1525 -1.4812 -1.479 -0.7785 -1.1931 -0.0036 -0.7025 1.2507 0.153 0.1652 1.1374 0.5181 -0.0373 -0.0907 -0.1209 1.0767 0.7831 0.3659 0.7988 -0.5445 0.511 -1.4123 1.3473 0.09 0.1834 0.5994 -0.0097 -0.2541 1.1898 0.1158 -0.9159 0.4396 -1.7051|176.01770956326502",
	"gauss log|0 2|1.35844 1.16533 1.85529 1.68834 1.15915 1.66117 1.76165 1.21615 0.91777 2.55647 0.74249 2.65814 1.90131 1.20881 1.08355 2.99321 0.23963 2.82627 1.83285 1.94831 1.89339 1.14539 1.55511 1.13624 3.13142 0.56428 1.92263 1.34108 2.35643 1.58969 1.81399 1.51135 0.81686 3.0752 1.84046 2.25387 1.63155 0.91766 1.49828 1.69156 2.01219 1.97045 1.33334 1.12273 1.31499 1.3389 2.21583 1.49813 4.14478 0.55784 1.83107 2.10295 1.10697 0.80961 1.58493 1.67442 1.72749 3.17768 1.609 2.69814|-0.6518 -0.1747 1.6637 0.6591 -1.6414 -0.0052 -0.6235 0.1486 -1.6082 0.2418 0.2354 1.5756 0.3166 0.5105 -1.4931 2.2527 -1.9156 1.1018 -0.3299 -0.8806 -0.6563 -0.672 0.3802 -0.1101 1.4826 -1.8296 -0.0031 -0.8921 0.7759 -2.1181 -0.3437 0.2102 -1.4843 0.9852 0.1787 1.0069 0.9592 -0.9799 -0.7978 -0.2033 0.748 0.851 -0.7097 -0.6072 -0.7978 -0.5842 -0.2379 -0.1318 2.0581 -0.5064 -0.2887 0.4586 -0.9531 -0.3686 0.0133 0.7741 -1.316 1.3715 -0.3525 0.1694 ; 0.8471 0.6608 1.0592 0.1732 -0.0196 0.3165 -0.9957 1.2142 -0.7754 -1.2602 2.0564 -0.1364 -1.1791 1.8523 -0.3297 1.0621 -0.8295 -0.2488 -1.6885 -1.9089 -0.9764 -0.078 0.798 2.4262 -1.0319 1.009 -0.6043 -0.1525 -1.4812 -1.479 -0.7785 -1.1931 -0.0036 -0.7025 1.2507 0.153 0.1652 1.1374 0.5181 -0.0373 -0.0907 -0.1209 1.0767 0.7831 0.3659 0.7988 -0.5445 0.511 -1.4123 1.3473 0.09 0.1834 0.5994 -0.0097 -0.2541 1.1898 0.1158 -0.9159 0.4396 -1.7051|33.33751058564313",
}
