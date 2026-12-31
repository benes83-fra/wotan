package plot

import w "../core"
import st "../stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"

// More charts for Bayesian workflows: posterior intervals, pairs plots with
// divergences, the NUTS energy plot, autocorrelations, a posterior density
// with an interval, Pareto k values, the PIT-ECDF check of calibration and
// power-scaling sensitivity.
// As in bayes_plots.odin the inputs are plain slices, the draws in the
// layout of bayes.Sample_Result (chain c, draw i, coordinate j at
// samples[(c * draws + i) * dim + j]):
//
//     plot.posterior_intervals_png(r.samples, r.chains, r.draws, r.dim, "intervals.png", labels = names)
//     plot.pairs_png(r.samples, r.chains, r.draws, r.dim, "pairs.png", coords = {0, 1, 2}, divergent = r.divergent)
//     plot.energy_png(r.energy, r.chains, r.draws, "energy.png")
//     plot.autocorrelation_png(r.samples, r.chains, r.draws, r.dim, 0, "acf.png")
//     lo, hi := bayes.hdi_draws(x, 0.9)
//     plot.posterior_density_png(x, "posterior.png", lo, hi)
//     plot.pareto_k_png(l.k_hat, "khat.png", l.k_threshold)
//     plot.pit_ecdf_png(pit, "pit.png")
//     plot.powerscale_png(q.alphas, prior_series, likelihood_series, "powerscale.png")

// NaN as a constant default: "no reference line"
@(private = "file")
NO_LINE :: f64(0h7FF8_0000_0000_0000)

// Posterior intervals, as bayesplot's mcmc_intervals: one row per
// coordinate (coords, nil = all, from the top) with the median as a dot, the
// central `inner` interval as a thick line (0.5) and the central `outer`
// interval as a thin one (0.9), quantiles of all chains together. Labels
// (nil = "x[j]") go on the left, "median [outer interval]" on the right, and
// a dashed line marks reference (NaN for none). The height grows with the
// number of rows. false for sizes that do not fit, a coordinate out of
// range, labels of the wrong length, probabilities outside (0, 1) with
// inner > outer, or a failed write.
posterior_intervals_png :: proc(
	samples: []f64,
	chains, draws, dim: int,
	path: string,
	coords: []int = nil,
	labels: []string = nil,
	inner := 0.5,
	outer := 0.9,
	reference := NO_LINE,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if !_pp_fit(samples, chains, draws, dim) {return false}
	if !(inner > 0 && inner <= outer && outer < 1) {return false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	idx, ok := _pp_coords(coords, dim, ta)
	if !ok || (labels != nil && len(labels) != len(idx)) {return false}
	n := len(idx)
	names := make([]string, n, ta)
	med := make([]f64, n, ta)
	q := make([][4]f64, n, ta) // outer lo, inner lo, inner hi, outer hi
	col := make([]f64, chains * draws, ta)
	for j, r in idx {
		names[r] = labels[r] if labels != nil else fmt.tprintf("x[%d]", j)
		for k in 0 ..< len(col) {col[k] = samples[k * dim + j]}
		slice.sort(col)
		med[r] = st.quantile_sorted(col, 0.5)
		q[r] = {
			st.quantile_sorted(col, (1 - outer) / 2),
			st.quantile_sorted(col, (1 - inner) / 2),
			st.quantile_sorted(col, (1 + inner) / 2),
			st.quantile_sorted(col, (1 + outer) / 2),
		}
	}

	cfg := config_resolve(config)
	size := cfg.font_size if cfg.font_size > 0 else font_size_for_scale(cfg.font_scale)
	f := font_get(size)
	lh := line_height(f)
	pad := max(6, size / 2)
	texts := make([]string, n, ta)
	widest_label, widest_text := 0.0, 0.0
	for r in 0 ..< n {
		texts[r] = fmt.tprintf("%.3g [%.3g, %.3g]", med[r], q[r][0], q[r][3])
		widest_label = max(widest_label, text_width(f, names[r]))
		widest_text = max(widest_text, text_width(f, texts[r]))
	}
	cfg.margin_left = max(cfg.margin_left, int(math.ceil(widest_label)) + 2 * pad)
	cfg.margin_right = max(cfg.margin_right, int(math.ceil(widest_text)) + 2 * pad)
	cfg.height = max(cfg.height, int(f64(n) * 1.6 * f64(lh)) + 6 * lh)

	xmin, xmax := math.inf_f64(1), math.inf_f64(-1)
	for r in 0 ..< n {
		for v in q[r] {if _pp_finite(v) {xmin, xmax = min(xmin, v), max(xmax, v)}}
	}
	if _pp_finite(reference) {xmin, xmax = min(xmin, reference), max(xmax, reference)}

	img := _pp_begin(cfg, allocator)
	defer image_free(&img)
	ax := axes_setup(&img, cfg, xmin, xmax, -0.8, f64(n) - 0.2, {pad_frac = 0.04})
	ax.yticks, ax.ylabels, ax.yoffset = nil, nil, ""
	axes_draw_grid(&ax)
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)
	row_px := abs(axes_py(&ax, 1) - axes_py(&ax, 0))
	row_y :: proc(r, n: int) -> f64 {return f64(n - 1 - r)}

	if _pp_finite(reference) {
		px := axes_px(&ax, reference)
		xs := [2]f64{px, px}
		ys := [2]f64{f64(ax.top), f64(ax.bottom)}
		cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
		cov_flush(&img, &cv, GRAY)
	}
	for r in 0 ..< n {
		py := axes_py(&ax, row_y(r, n))
		cov_segment(&cv, axes_px(&ax, q[r][0]), py, axes_px(&ax, q[r][3]), py, 0.5 * lw)
	}
	cov_flush(&img, &cv, cfg.bar_color)
	thick := clamp(0.12 * row_px, 1.5 * lw, 4 * lw)
	for r in 0 ..< n {
		py := axes_py(&ax, row_y(r, n))
		cov_segment(&cv, axes_px(&ax, q[r][1]), py, axes_px(&ax, q[r][2]), py, thick)
	}
	cov_flush(&img, &cv, cfg.bar_color)
	dot := thick + 1.5 * lw
	for r in 0 ..< n {cov_disc(&cv, axes_px(&ax, med[r]), axes_py(&ax, row_y(r, n)), dot)}
	cov_flush(&img, &cv, cfg.bar_color)
	for r in 0 ..< n {cov_disc(&cv, axes_px(&ax, med[r]), axes_py(&ax, row_y(r, n)), dot - 1.5 * lw)}
	cov_flush(&img, &cv, cfg.bg_color)

	for r in 0 ..< n {
		py := axes_py(&ax, row_y(r, n))
		draw_string(&img, f, f64(ax.left - pad), py, names[r], cfg.axis_color, .Right, .Middle)
		draw_string(&img, f, f64(ax.right + pad), py, texts[r], cfg.axis_color, .Left, .Middle)
	}
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

// Pairs plot, as bayesplot's mcmc_pairs: for the coordinates coords (nil =
// all) a grid with each coordinate's histogram on the diagonal and the draws
// of every pair below it, all chains together. Draws of divergent
// transitions (divergent from bayes.Sample_Result, nil for none) are drawn
// on top in red: where they gather, typically the neck of a funnel, the
// sampler cannot follow the posterior. Each panel is at least 200 pixels;
// the image is max(width, height) wide when that is larger. false for sizes
// that do not fit, fewer than two coordinates, a coordinate out of range,
// labels or divergent of the wrong length, or a failed write.
pairs_png :: proc(
	samples: []f64,
	chains, draws, dim: int,
	path: string,
	coords: []int = nil,
	labels: []string = nil,
	divergent: []bool = nil,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if !_pp_fit(samples, chains, draws, dim) {return false}
	N := chains * draws
	if divergent != nil && len(divergent) != N {return false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	idx, ok := _pp_coords(coords, dim, ta)
	k := len(idx)
	if !ok || k < 2 || (labels != nil && len(labels) != k) {return false}
	cfg := config_resolve(config)
	pw := max(max(cfg.width, cfg.height) / k, 200)
	size := cfg.font_size if cfg.font_size > 0 else font_size_for_scale(cfg.font_scale)
	tf := font_get(int(math.round(f64(size) * 1.25)), true)
	top := 0
	if cfg.title != "" {top = line_height(tf) + 2 * max(6, size / 2)}
	img := image_new(k * pw, k * pw + top, allocator)
	defer image_free(&img)
	image_clear(&img, cfg.bg_color.r, cfg.bg_color.g, cfg.bg_color.b, cfg.bg_color.a)
	if cfg.title != "" {
		draw_string(
			&img,
			tf,
			f64(k * pw) / 2,
			f64(max(6, size / 2)),
			cfg.title,
			cfg.axis_color,
			.Center,
			.Top,
		)
	}

	cols := make([][]f64, k, ta)
	lo := make([]f64, k, ta)
	hi := make([]f64, k, ta)
	names := make([]string, k, ta)
	for j, r in idx {
		cols[r] = make([]f64, N, ta)
		for i in 0 ..< N {cols[r][i] = samples[i * dim + j]}
		lo[r], hi[r] = data_range(cols[r])
		names[r] = labels[r] if labels != nil else fmt.tprintf("x[%d]", j)
	}
	pcfg := cfg
	pcfg.width, pcfg.height, pcfg.title = pw, pw, ""
	pcfg.margin_left, pcfg.margin_right, pcfg.margin_top, pcfg.margin_bottom = 10, 10, 8, 10
	if cfg.font_size == 0 {pcfg.font_scale = max(1, cfg.font_scale - 1)}
	cloud := cfg.bar_color
	cloud.a = u8(clamp(4000 / max(f64(N), 1) * 60, 25, 120))
	panel := image_new(pw, pw, allocator)
	defer image_free(&panel)
	for row in 0 ..< k {
		for c in 0 ..= row {
			image_clear(&panel, cfg.bg_color.r, cfg.bg_color.g, cfg.bg_color.b, cfg.bg_color.a)
			pc := pcfg
			pc.x_label = names[c] if row == k - 1 else ""
			pc.y_label = names[row] if c == 0 else ""
			if row == c {
				B := 30
				counts := make([]int, B, ta)
				span := hi[c] - lo[c]
				for v in cols[c] {
					if !_pp_finite(v) {continue}
					b := int((v - lo[c]) / span * f64(B)) if span > 0 else 0
					counts[clamp(b, 0, B - 1)] += 1
				}
				most := 1
				for v in counts {most = max(most, v)}
				ax := axes_setup(
					&panel,
					pc,
					lo[c],
					hi[c],
					0,
					f64(most),
					{y_from_zero = true, x_exact = span > 0},
				)
				ax.yticks, ax.ylabels, ax.yoffset = nil, nil, ""
				_pp_more_ticks(&ax)
				for v, b in counts {
					if v == 0 {continue}
					x0 := axes_px(&ax, lo[c] + span * f64(b) / f64(B))
					x1 := axes_px(&ax, lo[c] + span * f64(b + 1) / f64(B))
					fill_rect_clipped(
						&ax,
						x0,
						axes_py(&ax, f64(v)),
						x1 - 1,
						axes_py(&ax, 0),
						cfg.bar_color,
					)
				}
				axes_draw_frame(&ax)
			} else {
				ax := axes_setup(&panel, pc, lo[c], hi[c], lo[row], hi[row])
				_pp_more_ticks(&ax)
				axes_draw_grid(&ax)
				for i in 0 ..< N {
					if divergent != nil && divergent[i] {continue}
					_pp_dot(&ax, axes_px(&ax, cols[c][i]), axes_py(&ax, cols[row][i]), 1.2, cloud)
				}
				if divergent != nil {
					for i in 0 ..< N {
						if !divergent[i] {continue}
						_pp_dot(
							&ax,
							axes_px(&ax, cols[c][i]),
							axes_py(&ax, cols[row][i]),
							2.2,
							RED,
						)
					}
				}
				axes_draw_frame(&ax)
			}
			// copy the panel into its cell
			for y in 0 ..< pw {
				src := panel.pixels[y * pw * 4:(y + 1) * pw * 4]
				at := ((top + row * pw + y) * img.width + c * pw) * 4
				copy(img.pixels[at:at + pw * 4], src)
			}
		}
	}
	return image_save_png(&img, path)
}

// The energy plot of NUTS (Betancourt 2016; ArviZ's plot_energy): kernel
// densities of the energy at the draws, centred, and of its changes between
// successive draws, all chains together. When the transition density is
// much narrower than the marginal one, momentum resampling moves slowly
// through the energy levels (E-BFMI is the ratio of their variances; the
// title shows the lowest over the chains unless config has one). energy as
// in bayes.Sample_Result. false for sizes that do not fit, fewer than 3
// draws per chain, constant energies or a failed write.
energy_png :: proc(
	energy: []f64,
	chains, draws: int,
	path: string,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if chains < 1 || draws < 3 || len(energy) != chains * draws {return false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	marg := make([]f64, len(energy), ta)
	trans := make([]f64, chains * (draws - 1), ta)
	m := 0.0
	for v in energy {m += v}
	m /= f64(len(energy))
	lowest := math.inf_f64(1)
	for c in 0 ..< chains {
		e := energy[c * draws:(c + 1) * draws]
		mc := 0.0
		for v in e {mc += v}
		mc /= f64(draws)
		num, den := 0.0, 0.0
		for i in 0 ..< draws {
			marg[c * draws + i] = e[i] - m
			den += (e[i] - mc) * (e[i] - mc)
			if i > 0 {
				d := e[i] - e[i - 1]
				trans[c * (draws - 1) + i - 1] = d
				num += d * d
			}
		}
		lowest = min(lowest, (num / f64(draws - 1)) / (den / f64(draws - 1)))
	}
	km, ok1 := st.kde(marg, {}, ta)
	kt, ok2 := st.kde(trans, {}, ta)
	if !ok1 || !ok2 {return false}
	a, b := data_range(marg)
	c, d := data_range(trans)
	lo := min(a, c) - 3 * max(km.bandwidth, kt.bandwidth)
	hi := max(b, d) + 3 * max(km.bandwidth, kt.bandwidth)
	G := 256
	grid := make([]f64, G, ta)
	for i in 0 ..< G {grid[i] = lo + (hi - lo) * f64(i) / f64(G - 1)}
	lines := []LineData {
		{xs = grid, ys = st.kde_evaluate(&km, grid, ta), color = BLUE, label = "marginal energy"},
		{
			xs = grid,
			ys = st.kde_evaluate(&kt, grid, ta),
			color = ORANGE,
			label = "energy transition",
		},
	}
	cfg := config
	if cfg.title == "" {cfg.title = fmt.tprintf("lowest E-BFMI %.2f", lowest)}
	if cfg.x_label == "" {cfg.x_label = "energy (centred)"}
	if cfg.y_label == "" {cfg.y_label = "density"}
	return multi_line_png(lines, path, cfg, allocator)
}

// Autocorrelation of coordinate j in each chain at lags 0 .. max_lag (0 =
// min(100, draws - 1)), as ArviZ's plot_autocorr: the sample
// autocorrelation of the chain about its own mean, sum over pairs divided
// by the sum of squares. Slowly decaying lines mean few effective draws.
// false for sizes that do not fit, a constant chain or a failed write.
autocorrelation_png :: proc(
	samples: []f64,
	chains, draws, dim, j: int,
	path: string,
	max_lag := 0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if !_pp_fit(samples, chains, draws, dim) || j < 0 || j >= dim {return false}
	L := max_lag if max_lag > 0 else 100
	L = min(L, draws - 1)
	w.TEMP_GUARD()
	ta := context.temp_allocator
	lags := make([]f64, L + 1, ta)
	for l in 0 ..= L {lags[l] = f64(l)}
	lines := make([]LineData, chains + 1, ta)
	x := make([]f64, draws, ta)
	for c in 0 ..< chains {
		m := 0.0
		for i in 0 ..< draws {
			x[i] = samples[(c * draws + i) * dim + j]
			m += x[i]
		}
		m /= f64(draws)
		for &v in x {v -= m}
		s0 := 0.0
		for v in x {s0 += v * v}
		if !(s0 > 0) {return false}
		ys := make([]f64, L + 1, ta)
		for l in 0 ..= L {
			s := 0.0
			for i in 0 ..< draws - l {s += x[i] * x[i + l]}
			ys[l] = s / s0
		}
		lines[c] = LineData {
			xs    = lags,
			ys    = ys,
			label = fmt.tprintf("chain %d", c + 1),
		}
	}
	lines[chains] = LineData {
		xs    = []f64{0, f64(L)},
		ys    = []f64{0, 0},
		color = GRAY,
		style = .Dashed,
	}
	cfg := config
	if cfg.x_label == "" {cfg.x_label = "lag"}
	if cfg.y_label == "" {cfg.y_label = "autocorrelation"}
	return multi_line_png(lines, path, cfg, allocator)
}

// The kernel density of one parameter's draws with the area over the
// interval [low, high] shaded (from bayes.hdi_draws, say; NaN for none) and
// a dashed line at reference (NaN for none), as ArviZ's plot_posterior.
// false for fewer than 2 finite draws, a constant sample, low > high or a
// failed write.
posterior_density_png :: proc(
	values: []f64,
	path: string,
	low := NO_LINE,
	high := NO_LINE,
	reference := NO_LINE,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if low > high {return false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	vals := make([dynamic]f64, 0, len(values), ta)
	for v in values {if _pp_finite(v) {append(&vals, v)}}
	if len(vals) < 2 {return false}
	kd, ok := st.kde(vals[:], {}, ta)
	if !ok {return false}
	a, b := data_range(vals[:])
	lo, hi := a - 3 * kd.bandwidth, b + 3 * kd.bandwidth
	if _pp_finite(reference) {lo, hi = min(lo, reference), max(hi, reference)}
	G := 512
	grid := make([]f64, G, ta)
	for i in 0 ..< G {grid[i] = lo + (hi - lo) * f64(i) / f64(G - 1)}
	dens := st.kde_evaluate(&kd, grid, ta)
	top := 0.0
	for v in dens {top = max(top, v)}

	cfg := config_resolve(config)
	if cfg.y_label == "" {cfg.y_label = "density"}
	img := _pp_begin(cfg, allocator)
	defer image_free(&img)
	ax := axes_setup(&img, cfg, lo, hi, 0, top, {y_from_zero = true, x_exact = true})
	axes_draw_grid(&ax)
	if _pp_finite(low) && _pp_finite(high) {
		// one column of pixels at a time, up to the density at its centre
		x0 := max(int(math.floor(axes_px(&ax, low))), ax.left + 1)
		x1 := min(int(math.ceil(axes_px(&ax, high))), ax.right)
		if x1 > x0 {
			at := make([]f64, x1 - x0, ta)
			for px in x0 ..< x1 {
				x :=
					ax.xmin +
					(f64(px) + 0.5 - f64(ax.left)) / f64(ax.right - ax.left) * (ax.xmax - ax.xmin)
				at[px - x0] = clamp(x, low, high)
			}
			fd := st.kde_evaluate(&kd, at, ta)
			shade := cfg.bar_color
			shade.a = 70
			for px in x0 ..< x1 {
				fill_rect_clipped(
					&ax,
					f64(px),
					axes_py(&ax, fd[px - x0]),
					f64(px + 1),
					axes_py(&ax, 0),
					shade,
				)
			}
		}
	}
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)
	if _pp_finite(reference) {
		px := axes_px(&ax, reference)
		xs := [2]f64{px, px}
		ys := [2]f64{f64(ax.top), f64(ax.bottom)}
		cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
		cov_flush(&img, &cv, GRAY)
	}
	pxs := make([]f64, G, ta)
	pys := make([]f64, G, ta)
	for i in 0 ..< G {pxs[i], pys[i] = axes_px(&ax, grid[i]), axes_py(&ax, dens[i])}
	cov_polyline(&cv, pxs, pys, 0.5 * lw, .Solid)
	cov_flush(&img, &cv, cfg.bar_color)
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

// The Pareto k diagnostic of each observation from PSIS-LOO (k_hat of
// bayes.loo) against its index, as ArviZ's plot_khat, with a dashed line at
// threshold (0 = 0.7; the loo result's k_threshold is the one for its
// number of draws). Points above it, whose leave-one-out estimates are unreliable,
// are red. false for no finite values or a failed write.
pareto_k_png :: proc(
	k: []f64,
	path: string,
	threshold := 0.0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	t := threshold if threshold > 0 else 0.7
	lo, hi := data_range(k)
	if !(lo <= hi) {return false}
	cfg := config_resolve(config)
	if cfg.x_label == "" {cfg.x_label = "observation"}
	if cfg.y_label == "" {cfg.y_label = "Pareto k"}
	img := _pp_begin(cfg, allocator)
	defer image_free(&img)
	ax := axes_setup(&img, cfg, 0, f64(max(len(k) - 1, 1)), min(lo, 0), max(hi, t))
	axes_draw_grid(&ax)
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)
	py := axes_py(&ax, t)
	xs := [2]f64{f64(ax.left), f64(ax.right)}
	ys := [2]f64{py, py}
	cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
	cov_flush(&img, &cv, GRAY)
	r := clamp(300 / math.sqrt(f64(max(len(k), 1))), 1.5, 3.5)
	for above in ([2]bool{false, true}) {
		for v, i in k {
			if !_pp_finite(v) || (v > t) != above {continue}
			cov_disc(&cv, axes_px(&ax, f64(i)), axes_py(&ax, v), r)
		}
		cov_flush(&img, &cv, RED if above else cfg.bar_color)
	}
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

// Graphical check that probability integral transforms are uniform, as
// bayesplot's ppc_pit_ecdf and ArviZ's plot_ecdf: the empirical
// distribution function of pit (from bayes.loo_pit, say) at `points` equally
// spaced values in (0, 1] (0 = min(n, 100)) with the simultaneous band of
// level prob (0 = 0.95) from stats.ecdf_band, which a uniform sample leaves
// anywhere with probability 1 - prob. With difference (the default) the
// uniform distribution function is subtracted, so that the band is
// horizontal. An S shape below then above zero means predictions that are
// too wide, the reverse too narrow, and a curve above zero predictions that
// are too high. false for fewer than 2 values, values outside [0, 1] or a
// failed write.
pit_ecdf_png :: proc(
	pit: []f64,
	path: string,
	prob := 0.0,
	points := 0,
	difference := true,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	n := len(pit)
	if n < 2 || points > MAX_BINS {return false}
	for v in pit {if !(v >= 0 && v <= 1) {return false}}
	p := prob if prob > 0 && prob < 1 else 0.95
	G := points if points > 0 else min(n, 100)
	w.TEMP_GUARD()
	ta := context.temp_allocator
	z := make([]f64, G, ta)
	for i in 0 ..< G {z[i] = f64(i + 1) / f64(G)}
	band, ok := st.ecdf_band(n, z, p, ta)
	if !ok {return false}
	sorted := slice.clone(pit, ta)
	slice.sort(sorted)
	// values at t_0 = 0, t_1 .. t_G = z
	t := make([]f64, G + 1, ta)
	v := make([]f64, G + 1, ta)
	bl := make([]f64, G + 1, ta)
	bu := make([]f64, G + 1, ta)
	at := 0
	for i in 0 ..< G {
		for at < n && sorted[at] <= z[i] {at += 1}
		sub := z[i] if difference else 0
		t[i + 1] = z[i]
		v[i + 1] = f64(at) / f64(n) - sub
		bl[i + 1], bu[i + 1] = band.lower[i] - sub, band.upper[i] - sub
	}
	ymin, ymax := math.inf_f64(1), math.inf_f64(-1)
	for i in 0 ..= G {ymin, ymax = min(ymin, v[i], bl[i]), max(ymax, v[i], bu[i])}

	cfg := config_resolve(config)
	if cfg.x_label == "" {cfg.x_label = "PIT"}
	if cfg.y_label == "" {cfg.y_label = "ECDF - uniform" if difference else "ECDF"}
	if cfg.title == "" {cfg.title = fmt.tprintf("%.0f%% simultaneous band", 100 * p)}
	img := _pp_begin(cfg, allocator)
	defer image_free(&img)
	ax := axes_setup(&img, cfg, 0, 1, ymin, ymax, {x_exact = true})
	axes_draw_grid(&ax)
	shade := Color{200, 200, 200, 255}
	for i in 0 ..< G {
		x0, x1 := axes_px(&ax, t[i]), axes_px(&ax, t[i + 1])
		fill_rect_clipped(&ax, x0, axes_py(&ax, bu[i]), x1, axes_py(&ax, bl[i]), shade)
	}
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)
	if difference {
		y0 := axes_py(&ax, 0)
		xs := [2]f64{f64(ax.left), f64(ax.right)}
		ys := [2]f64{y0, y0}
		cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
		cov_flush(&img, &cv, GRAY)
	}
	// the step line: v_i from t_i to t_{i+1}
	pxs := make([]f64, 2 * G + 1, ta)
	pys := make([]f64, 2 * G + 1, ta)
	for i in 0 ..< G {
		pxs[2 * i], pys[2 * i] = axes_px(&ax, t[i]), axes_py(&ax, v[i])
		pxs[2 * i + 1], pys[2 * i + 1] = axes_px(&ax, t[i + 1]), axes_py(&ax, v[i])
	}
	pxs[2 * G], pys[2 * G] = axes_px(&ax, t[G]), axes_py(&ax, v[G])
	cov_polyline(&cv, pxs, pys, 0.5 * lw, .Solid)
	cov_flush(&img, &cv, cfg.bar_color)
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

// One coordinate's power-scaled posteriors (from bayes.powerscale_sequence:
// q05, median and q95 of a component at [j * len(alphas):(j + 1) * len(alphas)],
// and its k_hat); nil slices for a component that was not scaled.
Powerscale_Series :: struct {
	lo, mid, hi: []f64,
	k_hat:       []f64,
}

// How a posterior moves when the prior or the likelihood is power-scaled by
// alpha, as priorsense's powerscale_plot_quantities: the median and the 90%
// interval against alpha (increasing, from bayes.powerscale_sequence), in
// blue for the prior and orange for the likelihood, with a dashed line at
// alpha = 1. Alphas whose weights have a Pareto k̂ above k_threshold (0 =
// 0.7) are marked red: there the estimates are unreliable. A flat band for
// the prior and a moving one for the likelihood is the usual healthy
// picture. false for fewer than 2 alphas, alphas that do not increase, series
// of other lengths, neither series, or a failed write.
powerscale_png :: proc(
	alphas: []f64,
	prior, likelihood: Powerscale_Series,
	path: string,
	k_threshold := 0.0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	A := len(alphas)
	if A < 2 || !_pp_finite(alphas[0]) || !_pp_finite(alphas[A - 1]) {return false}
	for i in 1 ..< A {if !(alphas[i] > alphas[i - 1]) {return false}}
	series := [2]Powerscale_Series{prior, likelihood}
	any := false
	for s in series {
		if s.mid == nil {continue}
		if len(s.mid) != A ||
		   len(s.lo) != A ||
		   len(s.hi) != A ||
		   (s.k_hat != nil && len(s.k_hat) != A) {return false}
		any = true
	}
	if !any {return false}
	kt := k_threshold if k_threshold > 0 else 0.7
	w.TEMP_GUARD()
	ta := context.temp_allocator
	ymin, ymax := math.inf_f64(1), math.inf_f64(-1)
	for s in series {
		if s.mid == nil {continue}
		a, b := data_range(s.lo)
		c, d := data_range(s.hi)
		ymin, ymax = min(ymin, a, c), max(ymax, b, d)
	}
	cfg := config_resolve(config)
	if cfg.x_label == "" {cfg.x_label = "power-scaling α"}
	img := _pp_begin(cfg, allocator)
	defer image_free(&img)
	ax := axes_setup(&img, cfg, alphas[0], alphas[A - 1], ymin, ymax)
	axes_draw_grid(&ax)
	colors := [2]Color{BLUE, ORANGE}
	// the bands, one pixel column at a time
	for s, c in series {
		if s.mid == nil {continue}
		shade := colors[c]
		shade.a = 60
		x0 := int(math.ceil(axes_px(&ax, alphas[0])))
		x1 := int(math.floor(axes_px(&ax, alphas[A - 1])))
		seg := 0
		for px in x0 ..= x1 {
			x :=
				ax.xmin +
				(f64(px) + 0.5 - f64(ax.left)) / f64(ax.right - ax.left) * (ax.xmax - ax.xmin)
			x = clamp(x, alphas[0], alphas[A - 1])
			for seg < A - 2 && x > alphas[seg + 1] {seg += 1}
			t := (x - alphas[seg]) / (alphas[seg + 1] - alphas[seg])
			lo := s.lo[seg] + t * (s.lo[seg + 1] - s.lo[seg])
			hi := s.hi[seg] + t * (s.hi[seg + 1] - s.hi[seg])
			fill_rect_clipped(&ax, f64(px), axes_py(&ax, hi), f64(px + 1), axes_py(&ax, lo), shade)
		}
	}
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	lw := line_width_of(cfg)
	{
		px := axes_px(&ax, 1)
		xs := [2]f64{px, px}
		ys := [2]f64{f64(ax.top), f64(ax.bottom)}
		cov_polyline(&cv, xs[:], ys[:], 0.5 * lw, .Dashed)
		cov_flush(&img, &cv, GRAY)
	}
	pxs := make([]f64, A, ta)
	pys := make([]f64, A, ta)
	for s, c in series {
		if s.mid == nil {continue}
		for i in 0 ..< A {pxs[i], pys[i] = axes_px(&ax, alphas[i]), axes_py(&ax, s.mid[i])}
		cov_polyline(&cv, pxs, pys, 0.5 * lw, .Solid)
		for i in 0 ..< A {cov_disc(&cv, pxs[i], pys[i], 1.5 * lw + 1)}
		cov_flush(&img, &cv, colors[c])
		if s.k_hat == nil {continue}
		for i in 0 ..< A {
			if s.k_hat[i] > kt {cov_disc(&cv, pxs[i], pys[i], 1.5 * lw + 1)}
		}
		cov_flush(&img, &cv, RED)
	}
	entries := make([dynamic]Legend_Entry, 0, 3, ta)
	pts_x := make([dynamic][]f64, 0, 2, ta)
	pts_y := make([dynamic][]f64, 0, 2, ta)
	names := [2]string{"prior scaled", "likelihood scaled"}
	for s, c in series {
		if s.mid == nil {continue}
		append(&entries, Legend_Entry{names[c], colors[c], .Solid, false})
		append(&pts_x, alphas)
		append(&pts_y, s.mid)
	}
	axes_draw_frame(&ax)
	axes_draw_legend(&ax, entries[:], pts_x[:], pts_y[:], allocator)
	return image_save_png(&img, path)
}

@(private = "file")
_pp_begin :: proc(cfg: PlotConfig, allocator: mem.Allocator) -> Image {
	img := image_new(cfg.width, cfg.height, allocator)
	image_clear(&img, cfg.bg_color.r, cfg.bg_color.g, cfg.bg_color.b, cfg.bg_color.a)
	return img
}

@(private = "file")
_pp_finite :: proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}

@(private = "file")
_pp_fit :: proc(samples: []f64, chains, draws, dim: int) -> bool {
	return chains >= 1 && draws >= 2 && dim >= 1 && len(samples) == chains * draws * dim
}

// the coordinates to show: coords, checked, or all
@(private = "file")
_pp_coords :: proc(coords: []int, dim: int, allocator: mem.Allocator) -> ([]int, bool) {
	if coords == nil {
		out := make([]int, dim, allocator)
		for j in 0 ..< dim {out[j] = j}
		return out, true
	}
	if len(coords) == 0 {return nil, false}
	for j in coords {if j < 0 || j >= dim {return nil, false}}
	return coords, true
}

// small panels: at least two ticks per axis where the labels fit (the
// axes give narrow boxes few ticks, often only one)
@(private = "file")
_pp_more_ticks :: proc(ax: ^Axes) {
	retick :: proc(
		ax: ^Axes,
		lo, hi: f64,
		room: f64,
		ticks: ^[]f64,
		labels: ^[]string,
		offset: string,
	) {
		if len(ticks^) >= 2 || offset != "" {return}
		for want in ([3]int{5, 4, 3}) {
			t, step := nice_ticks(lo, hi, want)
			if len(t) < 2 {continue}
			l, _, off := format_ticks_offset(t, step)
			if off != "" {return}
			widest := 0.0
			for v in l {widest = max(widest, text_width(ax.font, v))}
			if f64(len(t)) * (widest + f64(ax.pad)) <= room {
				ticks^, labels^ = t, l
				return
			}
		}
	}
	retick(ax, ax.xmin, ax.xmax, f64(ax.right - ax.left), &ax.xticks, &ax.xlabels, ax.xoffset)
	if ax.yticks != nil {
		retick(
			ax,
			ax.ymin,
			ax.ymax,
			f64(ax.bottom - ax.top) / 1.5,
			&ax.yticks,
			&ax.ylabels,
			ax.yoffset,
		)
	}
}

// an anti-aliased dot blended over what is there (overlapping dots darken),
// clipped to the plot box
@(private = "file")
_pp_dot :: proc(ax: ^Axes, cx, cy, r: f64, c: Color) {
	if !_pp_finite(cx) || !_pp_finite(cy) {return}
	x0 := max(int(math.floor(cx - r - 1)), ax.left + 1)
	x1 := min(int(math.ceil(cx + r + 1)), ax.right - 1)
	y0 := max(int(math.floor(cy - r - 1)), ax.top + 1)
	y1 := min(int(math.ceil(cy + r + 1)), ax.bottom - 1)
	for y in y0 ..= y1 {
		for x in x0 ..= x1 {
			dx, dy := f64(x) - cx, f64(y) - cy
			a := clamp(r + 0.5 - math.sqrt(dx * dx + dy * dy), 0, 1)
			if a > 0 {blend_pixel(ax.img, x, y, c, f32(a))}
		}
	}
}
