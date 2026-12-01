package plot

import w "../core"
import "core:math"
import "core:mem"

// A Q-Q (probability) plot: the points (theoretical[i], ordered[i]) and the
// reference line y = intercept + slope · x across the plot. The inputs are
// those of stats.prob_plot:
//
//     pp, _ := stats.prob_plot(x, stats.Normal{0, 1})
//     defer stats.prob_plot_destroy(&pp)
//     plot.qq_png(pp.theoretical, pp.ordered, pp.slope, pp.intercept, "qq.png")
//
// Points in config.point_color, the line in config.bar_color (dashed with
// line_style = .Dashed). Empty axis labels become "Theoretical quantiles"
// and "Ordered values". Pass slope = NaN to leave the line out. false for
// slices of different or zero length, or a failed write.
qq_png :: proc(
	theoretical, ordered: []f64,
	slope, intercept: f64,
	path: string,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	w.TEMP_GUARD() // scratch (ticks, labels, PNG bytes) released on return
	config := config_resolve(config)
	n := len(theoretical)
	if n == 0 || len(ordered) != n {return false}
	if config.x_label == "" {config.x_label = "Theoretical quantiles"}
	if config.y_label == "" {config.y_label = "Ordered values"}

	min_x, max_x := data_range(theoretical)
	min_y, max_y := data_range(ordered)
	img := image_new(config.width, config.height, allocator)
	image_clear(&img, config.bg_color.r, config.bg_color.g, config.bg_color.b, config.bg_color.a)
	defer image_free(&img)
	ax := axes_setup(&img, config, min_x, max_x, min_y, max_y, {pad_frac = 0.05})
	axes_draw_grid(&ax)

	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)

	// the reference line over the whole x range of the axes
	if !math.is_nan(slope) && !math.is_nan(intercept) {
		lx := [2]f64{ax.xmin, ax.xmax}
		px := [2]f64{axes_px(&ax, lx[0]), axes_px(&ax, lx[1])}
		py := [2]f64 {
			axes_py(&ax, intercept + slope * lx[0]),
			axes_py(&ax, intercept + slope * lx[1]),
		}
		cov_polyline(&cv, px[:], py[:], 0.5 * line_width_of(config), config.line_style)
		cov_flush(&img, &cv, config.bar_color)
	}

	radius := max(2.5, 1.6 * line_width_of(config))
	for i in 0 ..< n {
		px, py := axes_px(&ax, theoretical[i]), axes_py(&ax, ordered[i])
		if !math.is_nan(px) && !math.is_nan(py) && !math.is_inf(px) && !math.is_inf(py) {
			cov_disc(&cv, px, py, radius)
		}
	}
	marker := config.point_color
	marker.a = u8(f64(marker.a) * 0.85)
	cov_flush(&img, &cv, marker)

	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}
