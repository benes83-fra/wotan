package plot

import w "../core"
import "core:fmt"
import "core:math"
import "core:mem"

// Forest and funnel plots for meta-analyses. The inputs are plain slices,
// typically from stats.effect_sizes_* and stats.meta_analysis:
//
//     m, _ := stats.meta_analysis(yi, vi)
//     lo, hi := ...  // yi ± 1.96 √vi
//     s := plot.Forest_Summary{label = "RE model", estimate = m.estimate,
//                             ci_low = m.ci_low, ci_high = m.ci_high,
//                             pi_low = m.pi_low, pi_high = m.pi_high, show_pi = true}
//     plot.forest_png(labels, yi, lo, hi, "forest.png", weights = w, summary = &s)
//
// Ratios belong on the log scale (log odds ratios, say); exponentiate the
// slices first for a plot on the ratio scale.

// The pooled estimate drawn as a diamond under the studies.
Forest_Summary :: struct {
	label:    string,
	estimate: f64,
	ci_low:   f64,
	ci_high:  f64,
	pi_low:   f64, // prediction interval, drawn as a line through the diamond when show_pi
	pi_high:  f64,
	show_pi:  bool,
}

// Forest plot: one row per study with its interval and a square sized by
// √weight (equal squares when weights is nil), the labels on the left and
// "estimate [low, high]" on the right, the optional summary diamond below,
// and a dashed line at reference (NaN for none). The height grows with the
// number of rows when config.height is too small. false for slices of
// different or zero length, or a failed write.
forest_png :: proc(
	labels: []string,
	estimates, ci_low, ci_high: []f64,
	path: string,
	weights: []f64 = nil,
	summary: ^Forest_Summary = nil,
	reference := 0.0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	w.TEMP_GUARD()
	ta := context.temp_allocator
	n := len(estimates)
	if n == 0 || len(labels) != n || len(ci_low) != n || len(ci_high) != n {return false}
	if weights != nil && len(weights) != n {return false}
	cfg := config_resolve(config)
	size := cfg.font_size if cfg.font_size > 0 else font_size_for_scale(cfg.font_scale)
	f := font_get(size)
	lh := line_height(f)
	pad := max(6, size / 2)

	// right column texts and the widths of both columns
	texts := make([]string, n + 1, ta)
	widest_label, widest_text := 0.0, 0.0
	for i in 0 ..< n {
		texts[i] = fmt.tprintf("%.2f [%.2f, %.2f]", estimates[i], ci_low[i], ci_high[i])
		widest_label = max(widest_label, text_width(f, labels[i]))
		widest_text = max(widest_text, text_width(f, texts[i]))
	}
	if summary != nil {
		texts[n] = fmt.tprintf(
			"%.2f [%.2f, %.2f]",
			summary.estimate,
			summary.ci_low,
			summary.ci_high,
		)
		widest_label = max(widest_label, text_width(f, summary.label))
		widest_text = max(widest_text, text_width(f, texts[n]))
	}
	cfg.margin_left = max(cfg.margin_left, int(math.ceil(widest_label)) + 2 * pad)
	cfg.margin_right = max(cfg.margin_right, int(math.ceil(widest_text)) + 2 * pad)
	base := 2.0 if summary != nil else 0.0 // the studies sit above the summary row
	rows := f64(n) + base
	cfg.height = max(cfg.height, int(rows * 1.6 * f64(lh)) + 6 * lh)
	if cfg.x_label == "" {cfg.x_label = "Estimate"}

	// x range over every interval and the reference
	xmin, xmax := math.inf_f64(1), math.inf_f64(-1)
	for i in 0 ..< n {
		for v in ([3]f64{estimates[i], ci_low[i], ci_high[i]}) {
			if _mp_finite(v) {xmin, xmax = min(xmin, v), max(xmax, v)}
		}
	}
	if summary != nil {
		vals := [3]f64{summary.ci_low, summary.ci_high, summary.estimate}
		for v in vals {if _mp_finite(v) {xmin, xmax = min(xmin, v), max(xmax, v)}}
		if summary.show_pi {
			for v in ([2]f64{summary.pi_low, summary.pi_high}) {
				if _mp_finite(v) {xmin, xmax = min(xmin, v), max(xmax, v)}
			}
		}
	}
	if _mp_finite(reference) {xmin, xmax = min(xmin, reference), max(xmax, reference)}

	img := image_new(cfg.width, cfg.height, allocator)
	defer image_free(&img)
	image_clear(&img, cfg.bg_color.r, cfg.bg_color.g, cfg.bg_color.b, cfg.bg_color.a)
	ax := axes_setup(&img, cfg, xmin, xmax, -0.8, rows - 1 + 0.8, {pad_frac = 0.04})
	ax.yticks, ax.ylabels, ax.yoffset = nil, nil, "" // rows carry labels instead of y ticks
	axes_draw_grid(&ax)
	row_px := abs(axes_py(&ax, 1) - axes_py(&ax, 0))
	row_y :: proc(i, n: int, base: f64) -> f64 {return f64(n - 1 - i) + base}

	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)

	// reference line, dashed
	if _mp_finite(reference) {
		px := axes_px(&ax, reference)
		xs := [2]f64{px, px}
		ys := [2]f64{f64(ax.top), f64(ax.bottom)}
		cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
		cov_flush(&img, &cv, GRAY)
	}

	// study intervals, then the squares
	for i in 0 ..< n {
		py := axes_py(&ax, row_y(i, n, base))
		if _mp_finite(ci_low[i]) && _mp_finite(ci_high[i]) {
			cov_segment(&cv, axes_px(&ax, ci_low[i]), py, axes_px(&ax, ci_high[i]), py, 0.5 * lw)
		}
	}
	cov_flush(&img, &cv, cfg.axis_color)
	wmax := 0.0
	if weights != nil {for v in weights {if _mp_finite(v) {wmax = max(wmax, v)}}}
	for i in 0 ..< n {
		if !_mp_finite(estimates[i]) {continue}
		side := 0.45 * row_px
		if weights != nil && wmax > 0 && _mp_finite(weights[i]) {
			side = max(3, 0.7 * row_px * math.sqrt(max(0, weights[i]) / wmax))
		}
		px, py := axes_px(&ax, estimates[i]), axes_py(&ax, row_y(i, n, base))
		fill_rect_clipped(
			&ax,
			px - side / 2,
			py - side / 2,
			px + side / 2,
			py + side / 2,
			cfg.bar_color,
		)
	}

	// summary: prediction interval line, then the diamond
	if summary != nil {
		py := axes_py(&ax, 0)
		sep := axes_py(&ax, base - 1)
		draw_line(
			&img,
			ax.left + 1,
			int(math.round(sep)),
			ax.right - 1,
			int(math.round(sep)),
			grid_color_of(cfg),
		)
		if summary.show_pi && _mp_finite(summary.pi_low) && _mp_finite(summary.pi_high) {
			cov_segment(
				&cv,
				axes_px(&ax, summary.pi_low),
				py,
				axes_px(&ax, summary.pi_high),
				py,
				0.5 * lw,
			)
			cov_flush(&img, &cv, GRAY)
		}
		if _mp_finite(summary.estimate) &&
		   _mp_finite(summary.ci_low) &&
		   _mp_finite(summary.ci_high) {
			lo, mid, hi :=
				axes_px(&ax, summary.ci_low),
				axes_px(&ax, summary.estimate),
				axes_px(&ax, summary.ci_high)
			h := 0.35 * row_px
			for yy := int(math.floor(py - h)); yy <= int(math.ceil(py + h)); yy += 1 {
				d := abs(f64(yy) + 0.5 - py) / h
				if d > 1 {continue}
				fill_rect_clipped(
					&ax,
					lo + (mid - lo) * d,
					f64(yy),
					hi - (hi - mid) * d,
					f64(yy + 1),
					cfg.point_color,
				)
			}
		}
	}

	// labels and the right column
	for i in 0 ..< n {
		py := axes_py(&ax, row_y(i, n, base))
		draw_string(&img, f, f64(ax.left - pad), py, labels[i], cfg.axis_color, .Right, .Middle)
		draw_string(&img, f, f64(ax.right + pad), py, texts[i], cfg.axis_color, .Left, .Middle)
	}
	if summary != nil {
		py := axes_py(&ax, 0)
		draw_string(
			&img,
			f,
			f64(ax.left - pad),
			py,
			summary.label,
			cfg.axis_color,
			.Right,
			.Middle,
		)
		draw_string(&img, f, f64(ax.right + pad), py, texts[n], cfg.axis_color, .Left, .Middle)
	}
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

// Funnel plot: the estimates yi against their standard errors sei (0 at the
// top), a vertical line at estimate and the dashed pseudo-confidence region
// estimate ± crit · se. Studies flagged in filled (stats.trim_and_fill's
// imputed ones, say) are drawn as open circles. Empty axis labels become
// "Estimate" and "Standard error". false for slices of different or zero
// length, or a failed write.
funnel_png :: proc(
	yi, sei: []f64,
	estimate: f64,
	path: string,
	filled: []bool = nil,
	crit := 1.959963984540054,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	w.TEMP_GUARD()
	n := len(yi)
	if n == 0 || len(sei) != n || (filled != nil && len(filled) != n) {return false}
	cfg := config_resolve(config)
	if cfg.x_label == "" {cfg.x_label = "Estimate"}
	if cfg.y_label == "" {cfg.y_label = "Standard error"}
	_, se_max := data_range(sei)
	if !_mp_finite(se_max) || se_max <= 0 {se_max = 1}
	xmin, xmax := data_range(yi)
	if _mp_finite(estimate) {
		xmin = min(xmin, estimate - crit * se_max)
		xmax = max(xmax, estimate + crit * se_max)
	}
	img := image_new(cfg.width, cfg.height, allocator)
	defer image_free(&img)
	image_clear(&img, cfg.bg_color.r, cfg.bg_color.g, cfg.bg_color.b, cfg.bg_color.a)
	ax := axes_setup(&img, cfg, xmin, xmax, 0, se_max, {pad_frac = 0.04})
	ax.ymin, ax.ymax = ax.ymax, ax.ymin // standard error 0 at the top
	axes_draw_grid(&ax)
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)

	if _mp_finite(estimate) {
		top := min(ax.ymin, ax.ymax)
		xs := [3]f64 {
			axes_px(&ax, estimate - crit * se_max),
			axes_px(&ax, estimate),
			axes_px(&ax, estimate + crit * se_max),
		}
		ys := [3]f64{axes_py(&ax, se_max), axes_py(&ax, 0), axes_py(&ax, se_max)}
		cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
		cov_flush(&img, &cv, GRAY)
		px := axes_px(&ax, estimate)
		cov_segment(&cv, px, axes_py(&ax, top), px, axes_py(&ax, max(ax.ymin, ax.ymax)), 0.5 * lw)
		cov_flush(&img, &cv, cfg.axis_color)
	}
	radius := max(3.0, 1.8 * lw)
	for i in 0 ..< n {
		if filled != nil && filled[i] {continue}
		px, py := axes_px(&ax, yi[i]), axes_py(&ax, sei[i])
		if _mp_finite(px) && _mp_finite(py) {cov_disc(&cv, px, py, radius)}
	}
	cov_flush(&img, &cv, cfg.point_color)
	if filled != nil {
		for i in 0 ..< n {
			if !filled[i] {continue}
			px, py := axes_px(&ax, yi[i]), axes_py(&ax, sei[i])
			if _mp_finite(px) && _mp_finite(py) {cov_disc(&cv, px, py, radius)}
		}
		cov_flush(&img, &cv, cfg.axis_color)
		for i in 0 ..< n {
			if !filled[i] {continue}
			px, py := axes_px(&ax, yi[i]), axes_py(&ax, sei[i])
			if _mp_finite(px) && _mp_finite(py) {cov_disc(&cv, px, py, radius - 1.3)}
		}
		cov_flush(&img, &cv, cfg.bg_color)
	}
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

@(private = "file")
_mp_finite :: proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}
