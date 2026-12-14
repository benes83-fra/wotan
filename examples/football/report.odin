package main

// Stage 6: the report. Three charts as PNG files and the forecast table as
// HTML.

import w "../../wotan/core"
import ex "../../wotan/exporter"
import plot "../../wotan/plot"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"

OUT_DIR :: "examples/football/output"

out_path :: proc(name: string) -> string {
	return strings.concatenate({OUT_DIR, "/", name}, context.temp_allocator)
}

ensure_out_dir :: proc() {
	if !os.exists(OUT_DIR) {_ = os.make_directory(OUT_DIR)}
}

write_report :: proc(h: ^Home, s: ^Strength, f: ^Forecast) {
	ta := context.temp_allocator
	cfg := plot.DEFAULT_PLOT_CONFIG
	cfg.width, cfg.height = 1000, 560

	// the home advantage by period, with the random-effects summary
	{
		n := len(h.periods) + 1
		labels := make([]string, n, ta)
		est := make([]f64, n, ta)
		lo := make([]f64, n, ta)
		hi := make([]f64, n, ta)
		for p, i in h.periods {
			labels[i] = p.label
			est[i], lo[i], hi[i] =
				math.exp(p.y), math.exp(p.y - 1.96 * p.se), math.exp(p.y + 1.96 * p.se)
		}
		g := h.ghost
		labels[n - 1] = g.label
		est[n - 1], lo[n - 1], hi[n - 1] =
			math.exp(g.y), math.exp(g.y - 1.96 * g.se), math.exp(g.y + 1.96 * g.se)
		m := &h.meta
		sum := plot.Forest_Summary {
			label    = "seasons with fans (Bayesian random effects)",
			estimate = math.exp(m.mu.median),
			ci_low   = math.exp(m.mu.lower),
			ci_high  = math.exp(m.mu.upper),
			pi_low   = math.exp(m.prediction.lower),
			pi_high  = math.exp(m.prediction.upper),
			show_pi  = true,
		}
		c := cfg
		c.title, c.x_label =
			"Home advantage: goals of home teams / goals of away teams", "ratio (95% interval)"
		plot.forest_png(labels, est, lo, hi, out_path("football_home.png"), nil, &sum, 1, c)
	}

	// team strength: goals scored / conceded against an average team
	{
		teams := slice.clone(s.teams, ta)
		slice.sort_by(teams, proc(a, b: Team_Strength) -> bool {return a.net > b.net})
		n := len(teams)
		labels := make([]string, n, ta)
		est := make([]f64, n, ta)
		lo := make([]f64, n, ta)
		hi := make([]f64, n, ta)
		for t, i in teams {
			labels[i] = t.name
			est[i], lo[i], hi[i] = t.net, t.net_lo, t.net_hi
		}
		c := cfg
		c.title = fmt.tprintf(
			"%s: goals scored / conceded against an average team",
			season_label(SEASON),
		)
		c.x_label = "ratio (90% interval)"
		plot.forest_png(labels, est, lo, hi, out_path("football_strength.png"), nil, nil, 1, c)
	}

	// predicted final points from the first round, with the actual points
	{
		n := len(f.teams)
		labels := make([]string, n, ta)
		est := make([]f64, n, ta)
		lo := make([]f64, n, ta)
		hi := make([]f64, n, ta)
		for t, i in f.teams {
			labels[i] = fmt.tprintf("%s (actual %d)", t.name, t.points_final)
			est[i], lo[i], hi[i] = t.points_mean, t.points_lo, t.points_hi
		}
		c := cfg
		c.title = fmt.tprintf(
			"%s: final points predicted after the first round",
			season_label(SEASON),
		)
		c.x_label = "points (90% interval)"
		plot.forest_png(
			labels,
			est,
			lo,
			hi,
			out_path("football_forecast.png"),
			nil,
			nil,
			math.nan_f64(),
			c,
		)
	}

	// the forecast table
	{
		n := len(f.teams)
		names := make([]string, n, ta)
		cols: [9][]f64
		for &c in cols {c = make([]f64, n, ta)}
		for t, i in f.teams {
			names[i] = t.name
			row := [9]f64 {
				f64(t.points_half),
				t.points_mean,
				t.points_lo,
				t.points_hi,
				t.p_title,
				t.p_top4,
				t.p_relegation,
				f64(t.points_final),
				f64(t.place_final),
			}
			for c in 0 ..< 9 {cols[c][i] = row[c]}
		}
		df := w.df_from(
			w.column_from_strings("team", names),
			w.column_from_floats("points after the first round", cols[0]),
			w.column_from_floats("predicted final points", cols[1]),
			w.column_from_floats("5%", cols[2]),
			w.column_from_floats("95%", cols[3]),
			w.column_from_floats("P(title)", cols[4]),
			w.column_from_floats("P(top 4)", cols[5]),
			w.column_from_floats("P(relegation)", cols[6]),
			w.column_from_floats("actual final points", cols[7]),
			w.column_from_floats("actual place", cols[8]),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("forecast.html"), ta)
	}
}
