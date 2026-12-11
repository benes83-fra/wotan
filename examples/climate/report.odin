package main

// Stage 7: the report. Six charts as PNG files, the trend tests as an HTML
// table, the annual series as an Excel workbook.

import w "../../wotan/core"
import ex "../../wotan/exporter"
import plot "../../wotan/plot"
import st "../../wotan/stats"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strings"

OUT_DIR :: "examples/climate/output"

out_path :: proc(name: string) -> string {
	return strings.concatenate({OUT_DIR, "/", name}, context.temp_allocator)
}

ensure_out_dir :: proc() {
	if !os.exists(OUT_DIR) {_ = os.make_directory(OUT_DIR)}
}

write_charts :: proc(
	d: ^Data,
	wr: ^Warming,
	se: ^Seasons,
	counts: ^[5]Count_Index,
	h: ^Heat,
	k: ^Keeling,
) {
	ta := context.temp_allocator
	a := &d.annual
	cfg := plot.DEFAULT_PLOT_CONFIG
	cfg.width, cfg.height, cfg.show_grid = 1000, 560, true

	// annual means, the loess curve and the levels before and after the shift
	{
		seg :: proc(s: Segment, ta: ^[2][]f64) {
			ta[0] = make([]f64, 2, context.temp_allocator)
			ta[1] = make([]f64, 2, context.temp_allocator)
			ta[0][0], ta[0][1] = f64(s.first), f64(s.last)
			ta[1][0], ta[1][1] = s.mean, s.mean
		}
		b, af: [2][]f64
		seg(wr.before, &b)
		seg(wr.after, &af)
		lines := []plot.LineData {
			{xs = a.year, ys = a.tmean, label = "annual mean", color = plot.GRAY},
			{xs = a.year, ys = wr.smooth, label = "loess (span 0.3)", color = plot.RED},
			{
				xs = b[0],
				ys = b[1],
				label = fmt.tprintf("mean %d-%d", wr.before.first, wr.before.last),
				color = plot.BLUE,
				style = .Dashed,
			},
			{
				xs = af[0],
				ys = af[1],
				label = fmt.tprintf("mean %d-%d", wr.after.first, wr.after.last),
				color = plot.ORANGE,
				style = .Dashed,
			},
		}
		cfg.title, cfg.x_label, cfg.y_label = "Potsdam: annual mean temperature", "year", "°C"
		plot.multi_line_png(lines, out_path("climate_annual.png"), cfg)
	}

	// warming per month
	{
		months := MONTHS
		labels := make([]string, 12, ta)
		est := make([]f64, 12, ta)
		lo := make([]f64, 12, ta)
		hi := make([]f64, 12, ta)
		for m in 0 ..< 12 {
			t := &se.months[m]
			labels[m] = months[m]
			est[m], lo[m], hi[m] = 100 * t.sen.slope, 100 * t.sen.ci_low, 100 * t.sen.ci_high
		}
		fcfg := cfg
		fcfg.show_grid = false
		fcfg.title, fcfg.x_label, fcfg.y_label =
			"Warming by month: Sen's slope with 95% interval", "°C per century", ""
		plot.forest_png(labels, est, lo, hi, out_path("climate_months.png"), nil, nil, 0, fcfg)
	}

	// warming by quantile
	{
		q := QUANTILES
		k := 2 * len(q)
		labels := make([]string, k, ta)
		est := make([]f64, k, ta)
		lo := make([]f64, k, ta)
		hi := make([]f64, k, ta)
		for i in 0 ..< len(q) {
			s, wn := se.summer[i], se.winter[i]
			labels[i] = fmt.tprintf("summer maximum, %2.0f%% quantile", 100 * q[i])
			est[i], lo[i], hi[i] = 100 * s.slope, 100 * s.lo, 100 * s.hi
			j := len(q) + i
			labels[j] = fmt.tprintf("winter minimum, %2.0f%% quantile", 100 * q[i])
			est[j], lo[j], hi[j] = 100 * wn.slope, 100 * wn.lo, 100 * wn.hi
		}
		fcfg := cfg
		fcfg.show_grid = false
		fcfg.title, fcfg.x_label, fcfg.y_label =
			"Quantile regression of daily temperatures on the year",
			"°C per century (95% interval)",
			""
		plot.forest_png(labels, est, lo, hi, out_path("climate_quantiles.png"), nil, nil, 0, fcfg)
	}

	// hot days and tropical nights with the negative binomial trends
	{
		colors := [2]plot.Color{plot.RED, plot.PURPLE}
		lines := make([dynamic]plot.LineData, ta)
		for k, i in ([2]int{0, 2}) {
			c := &counts[k]
			append(
				&lines,
				plot.LineData{xs = a.year, ys = c.counts, label = c.name, color = colors[i]},
			)
			append(
				&lines,
				plot.LineData {
					xs = a.year,
					ys = c.fitted,
					label = fmt.tprintf("%s, negative binomial trend", c.name),
					color = colors[i],
					style = .Dashed,
				},
			)
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"Hot days (max >= 30 °C) and tropical nights (min >= 20 °C)", "year", "days"
		plot.multi_line_png(lines[:], out_path("climate_hot_days.png"), cfg)
	}

	// return levels of the hottest day, then and now
	{
		ts := CURVE_T
		lx := make([]f64, len(ts), ta)
		for t, i in ts {lx[i] = math.log10(t)}
		lines := []plot.LineData {
			{
				xs = lx,
				ys = h.curve_first,
				label = fmt.tprintf("climate of %d", int(h.first)),
				color = plot.BLUE,
			},
			{
				xs = lx,
				ys = h.curve_last,
				label = fmt.tprintf("climate of %d", int(h.last)),
				color = plot.RED,
			},
			{
				xs = {lx[0], lx[len(lx) - 1]},
				ys = {h.record, h.record},
				label = fmt.tprintf("record: %.1f °C in %d", h.record, h.record_year),
				color = plot.GRAY,
				style = .Dashed,
			},
		}
		cfg.title, cfg.x_label, cfg.y_label =
			"Hottest day of the year: return levels (GEV with a trend in the location)",
			"return period, log10 years (1 = 10 years, 2 = 100 years)",
			"°C"
		plot.multi_line_png(lines, out_path("climate_return_levels.png"), cfg)
	}

	// the Keeling curve
	{
		n := len(k.monthly)
		t := make([]f64, n, ta)
		for i in 0 ..< n {t[i] = f64(k.first) + (f64(i) + 0.5) / 12}
		lines := []plot.LineData {
			{xs = t, ys = k.monthly, label = "monthly mean", color = plot.BLUE},
			{xs = t, ys = k.trend, label = "STL trend", color = plot.BLACK},
		}
		cfg.title, cfg.x_label, cfg.y_label = "CO2 at Mauna Loa (NOAA)", "year", "ppm"
		plot.multi_line_png(lines, out_path("climate_co2.png"), cfg)
	}
}

write_tables :: proc(d: ^Data, wr: ^Warming, h: ^Heat) {
	ta := context.temp_allocator
	a := &d.annual
	// the trend tests on every annual series
	{
		names := []string {
			"mean temperature (°C)",
			"hottest day (°C)",
			"total precipitation (mm)",
			"wettest day (mm)",
			"hot days",
			"summer days",
			"tropical nights",
			"frost days",
			"ice days",
		}
		series := [][]f64 {
			a.tmean,
			a.tmax,
			a.precip,
			a.precip_max,
			a.hot_days,
			a.summer_days,
			a.tropical_nights,
			a.frost_days,
			a.ice_days,
		}
		k := len(names)
		cols: [7][]f64
		for &c in cols {c = make([]f64, k, ta)}
		for x, i in series {
			mk, _ := st.mann_kendall(x)
			hr, _ := st.mann_kendall(x, {hamed_rao = true})
			sen, _ := st.sens_slope(x, a.year)
			row := [7]f64 {
				mk.tau,
				mk.p_value,
				hr.p_value,
				100 * sen.slope,
				100 * sen.ci_low,
				100 * sen.ci_high,
				mean(x),
			}
			for c in 0 ..< 7 {cols[c][i] = row[c]}
		}
		df := w.df_from(
			w.column_from_strings("series", names),
			w.column_from_floats("Kendall tau", cols[0]),
			w.column_from_floats("Mann-Kendall p", cols[1]),
			w.column_from_floats("Hamed-Rao p", cols[2]),
			w.column_from_floats("Sen per century", cols[3]),
			w.column_from_floats("low", cols[4]),
			w.column_from_floats("high", cols[5]),
			w.column_from_floats("mean", cols[6]),
		)
		defer w.destroy_dataframe(&df)
		ex.html_write(&df, out_path("trends.html"), ta)
	}
	// the annual series
	{
		df := w.df_from(
			w.column_from_floats("year", a.year),
			w.column_from_floats("mean temperature", a.tmean),
			w.column_from_floats("loess", wr.smooth),
			w.column_from_floats("hottest day", a.tmax),
			w.column_from_floats("GEV location", h.trend.location),
			w.column_from_floats("precipitation", a.precip),
			w.column_from_floats("wettest day", a.precip_max),
			w.column_from_floats("hot days", a.hot_days),
			w.column_from_floats("summer days", a.summer_days),
			w.column_from_floats("tropical nights", a.tropical_nights),
			w.column_from_floats("frost days", a.frost_days),
			w.column_from_floats("ice days", a.ice_days),
		)
		defer w.destroy_dataframe(&df)
		ex.xlsx_save(&df, out_path("potsdam_annual.xlsx"), ta)
	}
}

mean :: proc(x: []f64) -> f64 {
	s := 0.0
	for v in x {s += v}
	return s / f64(len(x))
}
