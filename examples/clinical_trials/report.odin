package main

// Stage 6: the report. Five charts as PNG files, the tables as HTML, the
// PBC patients with their risk scores as an Excel workbook.

import w "../../wotan/core"
import ex "../../wotan/exporter"
import plot "../../wotan/plot"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strings"

OUT_DIR :: "examples/clinical_trials/output"

out_path :: proc(name: string) -> string {
	return strings.concatenate({OUT_DIR, "/", name}, context.temp_allocator)
}

ensure_out_dir :: proc() {
	if !os.exists(OUT_DIR) {_ = os.make_directory(OUT_DIR)}
}

// a step function through (0, start) and the points (x[i], y[i]), in
// percent, for line charts; stops at x_max
@(private = "file")
steps :: proc(x, y: []f64, start: f64, x_max: f64) -> (xs, ys: []f64) {
	ta := context.temp_allocator
	sx := make([dynamic]f64, ta)
	sy := make([dynamic]f64, ta)
	append(&sx, 0)
	append(&sy, 100 * start)
	last := start
	for t, i in x {
		if t > x_max {break}
		append(&sx, t)
		append(&sy, 100 * last)
		append(&sx, t)
		append(&sy, 100 * y[i])
		last = y[i]
	}
	if sx[len(sx) - 1] < x_max {
		append(&sx, min(x_max, x[len(x) - 1]))
		append(&sy, 100 * last)
	}
	return sx[:], sy[:]
}

write_charts :: proc(colon: ^Colon_Trial, pt: ^Pbc_Trial, m: ^Mayo) {
	ta := context.temp_allocator
	arms := ARMS
	cfg := plot.DEFAULT_PLOT_CONFIG
	cfg.width, cfg.height, cfg.show_grid = 1000, 560, true

	// colon: survival per arm
	{
		lines := make([]plot.LineData, 3, ta)
		for a in 0 ..< 3 {
			km := &colon.death.km[a]
			xs, ys := steps(km.time, km.survival, 1, 9)
			lines[a] = {
				xs    = xs,
				ys    = ys,
				label = arms[a],
			}
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"Colon cancer: survival by treatment (Kaplan-Meier)",
			"years since randomisation",
			"alive (%)"
		plot.multi_line_png(lines, out_path("colon_survival.png"), cfg)
	}

	// colon: subgroups
	{
		k := len(colon.subgroups)
		labels := make([]string, k, ta)
		hr := make([]f64, k, ta)
		lo := make([]f64, k, ta)
		hi := make([]f64, k, ta)
		wt := make([]f64, k, ta)
		for s, i in colon.subgroups {
			labels[i] = fmt.tprintf("%s: %s", s.variable, s.level)
			hr[i], lo[i], hi[i], wt[i] = s.hr, s.lo, s.hi, f64(s.events)
		}
		c := &colon.death.cox
		sum := plot.Forest_Summary {
			label    = "all patients",
			estimate = c.hazard_ratios[1],
			ci_low   = math.exp(c.ci_low[1]),
			ci_high  = math.exp(c.ci_high[1]),
		}
		fcfg := cfg
		fcfg.width, fcfg.height, fcfg.show_grid = 1000, 520, false
		fcfg.title, fcfg.x_label, fcfg.y_label =
			"Hazard ratio of death, Lev + 5-FU against observation", "hazard ratio", ""
		plot.forest_png(labels, hr, lo, hi, out_path("colon_subgroups.png"), wt, &sum, 1, fcfg)
	}

	// PBC: cumulative incidence of death and transplant per arm
	{
		names := [2]string{"placebo", "D-penicillamine"}
		lines := make([dynamic]plot.LineData, ta)
		for &c in pt.cif.curves {
			xs, ys := steps(c.time, c.estimate, 0, 12)
			append(
				&lines,
				plot.LineData {
					xs = xs,
					ys = ys,
					label = fmt.tprintf(
						"%s, %s",
						"death" if c.cause == 1 else "transplant",
						names[c.group],
					),
					style = .Solid if c.cause == 1 else .Dashed,
				},
			)
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"PBC trial: cumulative incidence of death and liver transplant",
			"years since randomisation",
			"patients (%)"
		plot.multi_line_png(lines[:], out_path("pbc_incidence.png"), cfg)
	}

	// Mayo: the shape of bilirubin's effect
	{
		s := &m.smooth
		// a + b log(bilirubin), least squares on the smooth
		n := len(s.x)
		lx := make([]f64, n, ta)
		for x, i in s.x {lx[i] = math.ln(x)}
		mx, my := mean(lx), mean(s.fitted)
		sxy, sxx := 0.0, 0.0
		for i in 0 ..< n {
			sxy += (lx[i] - mx) * (s.fitted[i] - my)
			sxx += (lx[i] - mx) * (lx[i] - mx)
		}
		b := sxy / sxx
		curve := make([]f64, n, ta)
		for i in 0 ..< n {curve[i] = my + b * (lx[i] - mx)}
		lines := []plot.LineData {
			{xs = s.x, ys = s.fitted, label = "lowess of the martingale residuals"},
			{xs = s.x, ys = curve, label = "a + b log(bilirubin)", style = .Dashed},
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"PBC: excess deaths against bilirubin (model without covariates)",
			"bilirubin (mg/dl)",
			"martingale residual"
		plot.multi_line_png(lines, out_path("mayo_bilirubin.png"), cfg)
	}

	// Mayo: validation, survival by risk group
	{
		groups := RISK_GROUPS
		lines := make([dynamic]plot.LineData, ta)
		for g in 0 ..< 3 {
			kt := &m.km_train[g]
			xs, ys := steps(kt.time, kt.survival, 1, 12)
			append(
				&lines,
				plot.LineData {
					xs = xs,
					ys = ys,
					label = fmt.tprintf("%s, trial", groups[g]),
					style = .Dashed,
				},
			)
			kv := &m.km_valid[g]
			xs, ys = steps(kv.time, kv.survival, 1, 12)
			append(
				&lines,
				plot.LineData {
					xs = xs,
					ys = ys,
					label = fmt.tprintf("%s, outside the trial", groups[g]),
				},
			)
		}
		// one colour per group for both cohorts
		colors := [3]plot.Color{plot.BLUE, plot.ORANGE, plot.RED}
		for &l, i in lines {l.color = colors[i / 2]}
		cfg.title, cfg.x_label, cfg.y_label =
			"Mayo model: survival by risk group", "years", "alive (%)"
		plot.multi_line_png(lines[:], out_path("mayo_validation.png"), cfg)
	}
}

write_tables :: proc(d: ^Data, colon: ^Colon_Trial, m: ^Mayo, fu: ^Follow_Up) {
	ta := context.temp_allocator
	arms := ARMS

	// colon: both endpoints per arm
	{
		k := 6
		endpoint := make([]string, k, ta)
		arm := make([]string, k, ta)
		cols: [8][]f64
		for &c in cols {c = make([]f64, k, ta)}
		for e, i in ([2]^Endpoint{&colon.recur, &colon.death}) {
			for a in 0 ..< 3 {
				r := i * 3 + a
				endpoint[r], arm[r] = e.name, arms[a]
				hr, lo, hi := 1.0, math.nan_f64(), math.nan_f64()
				if a > 0 {
					hr = e.cox.hazard_ratios[a - 1]
					lo, hi = math.exp(e.cox.ci_low[a - 1]), math.exp(e.cox.ci_high[a - 1])
				}
				row := [8]f64 {
					f64(colon.n[a]),
					f64(e.events[a]),
					100 * e.at5[a][0],
					100 * e.at5[a][1],
					100 * e.at5[a][2],
					hr,
					lo,
					hi,
				}
				for c in 0 ..< 8 {cols[c][r] = row[c]}
			}
		}
		df := w.df_from(
			w.column_from_strings("endpoint", endpoint),
			w.column_from_strings("arm", arm),
			w.column_from_floats("patients", cols[0]),
			w.column_from_floats("events", cols[1]),
			w.column_from_floats("5 years %", cols[2]),
			w.column_from_floats("5 years low %", cols[3]),
			w.column_from_floats("5 years high %", cols[4]),
			w.column_from_floats("hazard ratio", cols[5]),
			w.column_from_floats("HR low", cols[6]),
			w.column_from_floats("HR high", cols[7]),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("colon.html"), ta)
	}

	// subgroups
	{
		k := len(colon.subgroups)
		v := make([]string, k, ta)
		l := make([]string, k, ta)
		n := make([]int, k, ta)
		e := make([]int, k, ta)
		hr := make([]f64, k, ta)
		lo := make([]f64, k, ta)
		hi := make([]f64, k, ta)
		ip := make([]f64, k, ta)
		for s, i in colon.subgroups {
			v[i], l[i], n[i], e[i], hr[i], lo[i], hi[i] =
				s.variable, s.level, s.n, s.events, s.hr, s.lo, s.hi
			ip[i] = colon.interactions[i / 2].p
		}
		df := w.df_from(
			w.column_from_strings("variable", v),
			w.column_from_strings("subgroup", l),
			w.column_from_ints("patients", n),
			w.column_from_ints("deaths", e),
			w.column_from_floats("hazard ratio", hr),
			w.column_from_floats("low", lo),
			w.column_from_floats("high", hi),
			w.column_from_floats("interaction p", ip),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("subgroups.html"), ta)
	}

	// the Mayo model: entry values, latest values, Weibull
	{
		k := len(MAYO_NAMES)
		names := make([]string, k, ta)
		cols: [6][]f64
		for &c in cols {c = make([]f64, k, ta)}
		mayo_names := MAYO_NAMES
		for j in 0 ..< k {
			names[j] = mayo_names[j]
			cols[0][j] = m.cox.params[j]
			cols[1][j] = m.cox.std_errors[j]
			cols[2][j] = m.cox.p_values[j]
			cols[3][j] = fu.current.params[j]
			cols[4][j] = fu.current.std_errors[j]
			cols[5][j] = m.aft[0].params[j + 1]
		}
		df := w.df_from(
			w.column_from_strings("predictor", names),
			w.column_from_floats("Cox coef (entry)", cols[0]),
			w.column_from_floats("se", cols[1]),
			w.column_from_floats("p", cols[2]),
			w.column_from_floats("Cox coef (latest)", cols[3]),
			w.column_from_floats("se (latest)", cols[4]),
			w.column_from_floats("Weibull coef", cols[5]),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("mayo_model.html"), ta)
	}

	// the PBC patients with their risk score
	{
		groups := RISK_GROUPS
		n := m.train.n + m.valid.n
		cohort := make([]string, n, ta)
		years := make([]f64, n, ta)
		died := make([]bool, n, ta)
		bili := make([]f64, n, ta)
		lp := make([]f64, n, ta)
		grp := make([]string, n, ta)
		r := 0
		for c, k in ([2]^Cohort{&m.train, &m.valid}) {
			for i in 0 ..< c.n {
				cohort[r] = "trial" if k == 0 else "outside the trial"
				years[r], died[r], bili[r], lp[r] = c.years[i], c.died[i], c.bili[i], c.lp[i]
				grp[r] = groups[c.group[i]]
				r += 1
			}
		}
		df := w.df_from(
			w.column_from_strings("cohort", cohort),
			w.column_from_floats("years", years),
			w.column_from_bools("died", died),
			w.column_from_floats("bilirubin", bili),
			w.column_from_floats("risk score", lp),
			w.column_from_strings("risk group", grp),
		)
		defer w.destroy_dataframe(&df)
		ex.xlsx_save(&df, out_path("pbc_patients.xlsx"), ta)
	}
	_ = d
}

mean :: proc(x: []f64) -> f64 {
	s := 0.0
	for v in x {s += v}
	return s / f64(len(x))
}
