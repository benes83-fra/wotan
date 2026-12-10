package main

// Stage 6: the report. Four charts as PNG files, the tables as HTML, the
// scale scores of every person as an Excel workbook.

import w "../../wotan/core"
import ex "../../wotan/exporter"
import plot "../../wotan/plot"
import "core:fmt"
import "core:os"
import "core:strings"

OUT_DIR :: "examples/personality/output"

out_path :: proc(name: string) -> string {
	return strings.concatenate({OUT_DIR, "/", name}, context.temp_allocator)
}

ensure_out_dir :: proc() {
	if !os.exists(OUT_DIR) {_ = os.make_directory(OUT_DIR)}
}

write_charts :: proc(st_: ^Structure, f: ^Factors, g: ^Groups) {
	ta := context.temp_allocator
	traits := TRAITS
	cfg := plot.DEFAULT_PLOT_CONFIG
	cfg.width, cfg.height, cfg.show_grid = 1000, 560, true

	// scree plot with the parallel analysis
	{
		k := 15
		xs := make([]f64, k, ta)
		for i in 0 ..< k {xs[i] = f64(i + 1)}
		lines := []plot.LineData {
			{xs = xs, ys = st_.pa.observed_pc[:k], label = "observed (components)"},
			{xs = xs, ys = st_.pa.pc_quantile[:k], label = "random data, 95th percentile"},
			{xs = xs, ys = st_.pa.observed_fa[:k], label = "observed (principal axes)"},
			{xs = xs, ys = st_.pa.fa_quantile[:k], label = "random data, principal axes"},
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"Eigenvalues of the 50 item correlations against random data", "factor", "eigenvalue"
		plot.multi_line_png(lines, out_path("scree.png"), cfg)
	}

	// loadings
	{
		rows := make([]string, N_ITEMS, ta)
		for j in 0 ..< N_ITEMS {rows[j] = item_name(j)}
		cols := []string{"E", "N", "A", "C", "O"}
		hcfg := cfg
		hcfg.width, hcfg.height, hcfg.show_grid = 520, 1400, false
		hcfg.title, hcfg.x_label, hcfg.y_label = "Varimax loadings", "factor", "statement"
		plot.heatmap_png(f.loadings, N_ITEMS, 5, out_path("loadings.png"), rows, cols, hcfg)
	}

	// age curves
	{
		lines := make([dynamic]plot.LineData, ta)
		for t in 0 ..< 5 {
			if g.curve[t] == nil {continue}
			append(&lines, plot.LineData{xs = g.ages, ys = g.curve[t], label = traits[t]})
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"Trait means by age (loess)", "age", "scale mean (1..5)"
		plot.multi_line_png(lines[:], out_path("age.png"), cfg)
	}

	// gender differences
	{
		labels := make([]string, 5, ta)
		ds := make([]f64, 5, ta)
		for t in 0 ..< 5 {labels[t], ds[t] = traits[t], g.traits[t].d.estimate}
		bcfg := cfg
		bcfg.title, bcfg.x_label, bcfg.y_label = "Women minus men, Cohen's d", "", "d"
		plot.bar_png(labels, ds, out_path("gender.png"), bcfg)
	}
}

write_tables :: proc(s: ^Survey, st_: ^Structure, f: ^Factors, sc: ^Scores, g: ^Groups) {
	ta := context.temp_allocator
	traits := TRAITS

	// model fit
	{
		k := make([]int, MAX_FACTORS, ta)
		cols: [8][]f64
		for &c in cols {c = make([]f64, MAX_FACTORS, ta)}
		for m, i in st_.fits {
			k[i] = m.k
			row := [8]f64{m.statistic, m.dof, m.rmsea, m.rmsea_lo, m.rmsea_hi, m.tli, m.cfi, m.bic}
			for c in 0 ..< 8 {cols[c][i] = row[c]}
		}
		df := w.df_from(
			w.column_from_ints("factors", k),
			w.column_from_floats("chi-square", cols[0]),
			w.column_from_floats("dof", cols[1]),
			w.column_from_floats("RMSEA", cols[2]),
			w.column_from_floats("RMSEA 5%", cols[3]),
			w.column_from_floats("RMSEA 95%", cols[4]),
			w.column_from_floats("TLI", cols[5]),
			w.column_from_floats("CFI", cols[6]),
			w.column_from_floats("BIC", cols[7]),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("model_fit.html"), ta)
	}

	// statements: loadings, keying, cluster
	{
		names := make([]string, N_ITEMS, ta)
		texts := make([]string, N_ITEMS, ta)
		keyed := make([]string, N_ITEMS, ta)
		cluster := make([]string, N_ITEMS, ta)
		load: [5][]f64
		for &c in load {c = make([]f64, N_ITEMS, ta)}
		for j in 0 ..< N_ITEMS {
			names[j], texts[j] = item_name(j), ITEM_TEXT[j]
			keyed[j] = "reversed" if f.reversed[j] else ""
			cluster[j] = traits[f.cluster_of[j]]
			for t in 0 ..< 5 {load[t][j] = f.loadings[j * 5 + t]}
		}
		df := w.df_from(
			w.column_from_strings("item", names),
			w.column_from_strings("statement", texts),
			w.column_from_floats("E", load[0]),
			w.column_from_floats("N", load[1]),
			w.column_from_floats("A", load[2]),
			w.column_from_floats("C", load[3]),
			w.column_from_floats("O", load[4]),
			w.column_from_floats("uniqueness", f.uniqueness),
			w.column_from_strings("keying", keyed),
			w.column_from_strings("cluster", cluster),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("statements.html"), ta)
	}

	// scales: reliability and the gender comparison
	{
		names := make([]string, 5, ta)
		cols: [9][]f64
		for &c in cols {c = make([]f64, 5, ta)}
		for t in 0 ..< 5 {
			r, gt := sc.scales[t], g.traits[t]
			names[t] = traits[t]
			row := [9]f64 {
				r.mean,
				r.sd,
				r.alpha,
				r.omega_total,
				gt.mean_f,
				gt.mean_m,
				gt.d.estimate,
				gt.d.ci_low,
				gt.d.ci_high,
			}
			for c in 0 ..< 9 {cols[c][t] = row[c]}
		}
		df := w.df_from(
			w.column_from_strings("trait", names),
			w.column_from_floats("mean", cols[0]),
			w.column_from_floats("sd", cols[1]),
			w.column_from_floats("alpha", cols[2]),
			w.column_from_floats("omega total", cols[3]),
			w.column_from_floats("women", cols[4]),
			w.column_from_floats("men", cols[5]),
			w.column_from_floats("Cohen's d", cols[6]),
			w.column_from_floats("d 2.5%", cols[7]),
			w.column_from_floats("d 97.5%", cols[8]),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("scales.html"), ta)
	}

	// everyone's scores
	{
		cols: [5][]f64
		for &c in cols {c = make([]f64, s.n, ta)}
		gender := make([]string, s.n, ta)
		for i in 0 ..< s.n {
			for t in 0 ..< 5 {cols[t][i] = sc.score[i][t]}
			switch s.gender[i] {
			case 1:
				gender[i] = "male"
			case 2:
				gender[i] = "female"
			case 3:
				gender[i] = "other"
			case:
				gender[i] = ""
			}
		}
		df := w.df_from(
			w.column_from_floats("age", s.age),
			w.column_from_strings("gender", gender),
			w.column_from_floats(traits[0], cols[0]),
			w.column_from_floats(traits[1], cols[1]),
			w.column_from_floats(traits[2], cols[2]),
			w.column_from_floats(traits[3], cols[3]),
			w.column_from_floats(traits[4], cols[4]),
		)
		defer w.destroy_dataframe(&df)
		ex.xlsx_save(&df, out_path("scores.xlsx"), ta)
	}
	_ = fmt.tprint
}
