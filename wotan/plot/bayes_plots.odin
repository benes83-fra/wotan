package plot

import w "../core"
import st "../stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"

// Charts for Bayesian workflows. The inputs are plain slices, typically from
// the bayes package: draws in the layout of bayes.Sample_Result (chain c,
// draw i, coordinate j at samples[(c * draws + i) * dim + j]) and replicated
// data sets S x n, row-major, from bayes.bayes_glm_replicate.
//
//     plot.trace_png(r.samples, r.chains, r.draws, r.dim, 0, "trace.png")
//     plot.rank_png(r.samples, r.chains, r.draws, r.dim, 0, "rank.png")
//     plot.ppc_density_png(y, y_rep, "ppc.png")
//     plot.ppc_stat_png(ppc.replicated, ppc.observed, "ppc_sd.png")

// Trace plot of coordinate j: one line per chain against the draw number.
// Well-mixed chains overlap as a band of noise without trends. false for
// sizes that do not fit or a failed write.
trace_png :: proc(
	samples: []f64,
	chains, draws, dim, j: int,
	path: string,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if !_draws_fit(samples, chains, draws, dim, j) {return false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	lines := make([]LineData, chains, ta)
	xs := make([]f64, draws, ta)
	for i in 0 ..< draws {xs[i] = f64(i + 1)}
	for c in 0 ..< chains {
		ys := make([]f64, draws, ta)
		for i in 0 ..< draws {ys[i] = samples[(c * draws + i) * dim + j]}
		lines[c] = LineData {
			xs    = xs,
			ys    = ys,
			label = _chain_label(c, ta),
		}
	}
	cfg := config
	if cfg.x_label == "" {cfg.x_label = "draw"}
	return multi_line_png(lines, path, cfg, allocator)
}

// Rank plot of coordinate j (Vehtari et al. 2021): the draws of all chains
// are ranked together, and each chain's ranks are counted in `bins` equal
// bins (0 = 20), drawn as a step line per chain with the uniform
// expectation dashed. Chains that sample the same distribution give flat,
// overlapping histograms. false for sizes that do not fit or a failed write.
rank_png :: proc(
	samples: []f64,
	chains, draws, dim, j: int,
	path: string,
	bins := 0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if !_draws_fit(samples, chains, draws, dim, j) || bins > MAX_BINS {return false}
	B := bins if bins > 0 else 20
	w.TEMP_GUARD()
	ta := context.temp_allocator
	N := chains * draws
	Key :: struct {
		v: f64,
		k: int,
	}
	keys := make([]Key, N, ta)
	for k in 0 ..< N {keys[k] = {samples[k * dim + j], k}}
	slice.sort_by(keys, proc(a, b: Key) -> bool {return a.v < b.v || (a.v == b.v && a.k < b.k)})
	rank := make([]int, N, ta)
	for key, r in keys {rank[key.k] = r}
	lines := make([]LineData, chains + 1, ta)
	for c in 0 ..< chains {
		counts := make([]f64, B, ta)
		for i in 0 ..< draws {counts[rank[c * draws + i] * B / N] += 1}
		xs := make([]f64, 2 * B, ta)
		ys := make([]f64, 2 * B, ta)
		for b in 0 ..< B {
			xs[2 * b], xs[2 * b + 1] = f64(b) / f64(B), f64(b + 1) / f64(B)
			ys[2 * b], ys[2 * b + 1] = counts[b], counts[b]
		}
		lines[c] = LineData {
			xs    = xs,
			ys    = ys,
			label = _chain_label(c, ta),
		}
	}
	e := f64(draws) / f64(B)
	lines[chains] = LineData {
		xs    = []f64{0, 1},
		ys    = []f64{e, e},
		color = GRAY,
		style = .Dashed,
		label = "uniform",
	}
	cfg := config
	if cfg.x_label == "" {cfg.x_label = "rank (fraction of all draws)"}
	if cfg.y_label == "" {cfg.y_label = "draws per bin"}
	return multi_line_png(lines, path, cfg, allocator)
}

// Posterior predictive density overlay: kernel density estimates of the
// data y (black) and of up to `shown` (0 = 50) replicated data sets from
// y_rep (S x n, row-major; light blue), as bayesplot's ppc_dens_overlay.
// false for sizes that do not fit, data a KDE cannot use or a failed write.
ppc_density_png :: proc(
	y: []f64,
	y_rep: []f64,
	path: string,
	shown := 0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	n := len(y)
	if n < 2 || len(y_rep) == 0 || len(y_rep) % n != 0 {return false}
	S := len(y_rep) / n
	m := min(S, shown if shown > 0 else 50)
	w.TEMP_GUARD()
	ta := context.temp_allocator
	lo, hi := data_range(y)
	for s in 0 ..< m {
		a, b := data_range(y_rep[s * n:(s + 1) * n])
		lo, hi = min(lo, a), max(hi, b)
	}
	ky, ok := st.kde(y, {}, ta)
	if !ok {return false}
	pad := 3 * ky.bandwidth
	G := 256
	grid := make([]f64, G, ta)
	for i in 0 ..< G {grid[i] = lo - pad + (hi - lo + 2 * pad) * f64(i) / f64(G - 1)}
	lines := make([dynamic]LineData, 0, m + 1, ta)
	for s in 0 ..< m {
		k, kok := st.kde(y_rep[s * n:(s + 1) * n], {}, ta)
		if !kok {continue} 	// a constant replicate
		append(
			&lines,
			LineData {
				xs = grid,
				ys = st.kde_evaluate(&k, grid, ta),
				color = Color{166, 206, 227, 255},
				label = "y_rep" if len(lines) == 0 else "",
			},
		)
	}
	append(
		&lines,
		LineData{xs = grid, ys = st.kde_evaluate(&ky, grid, ta), color = BLACK, label = "y"},
	)
	cfg := config
	if cfg.y_label == "" {cfg.y_label = "density"}
	return multi_line_png(lines[:], path, cfg, allocator)
}

// Histogram of a test statistic over the replicated data sets (`bins` bars,
// 0 = 30; one bar per value for a statistic with at most 60 values) with its value on the data as a vertical line, as bayesplot's
// ppc_stat: a line in the tail shows what the model fails to reproduce.
// false for no finite draws, a NaN observed value or a failed write.
ppc_stat_png :: proc(
	replicated: []f64,
	observed: f64,
	path: string,
	bins := 0,
	config: PlotConfig = DEFAULT_PLOT_CONFIG,
	allocator: mem.Allocator = context.allocator,
) -> bool {
	if len(replicated) == 0 || math.is_nan(observed) || bins > MAX_BINS {return false}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	cfg := config_resolve(config)
	vals := make([dynamic]f64, 0, len(replicated), ta)
	for v in replicated {if !math.is_nan(v) && !math.is_inf(v) {append(&vals, v)}}
	if len(vals) == 0 {return false}
	slice.sort(vals[:])
	// a statistic with few n_values values (counts, shares) gets one bar per
	// value; otherwise `bins` equal bins
	n_values := 1
	gap := math.inf_f64(1)
	for i in 1 ..< len(vals) {
		if vals[i] != vals[i - 1] {
			n_values += 1
			gap = min(gap, vals[i] - vals[i - 1])
		}
	}
	lo, hi := min(vals[0], observed), max(vals[len(vals) - 1], observed)
	lefts, rights: [dynamic]f64
	counts: [dynamic]int
	lefts.allocator, rights.allocator, counts.allocator = ta, ta, ta
	if n_values <= 60 {
		half := 0.4 * gap if n_values > 1 else 0.4 * max(abs(vals[0]), 1)
		for i := 0; i < len(vals); {
			j := i
			for j < len(vals) && vals[j] == vals[i] {j += 1}
			append(&lefts, vals[i] - half)
			append(&rights, vals[i] + half)
			append(&counts, j - i)
			i = j
		}
		lo, hi = min(lo, lefts[0]), max(hi, rights[len(rights) - 1])
	} else {
		B := bins if bins > 0 else 30
		for b in 0 ..< B {
			append(&lefts, lo + (hi - lo) * f64(b) / f64(B))
			append(&rights, lo + (hi - lo) * f64(b + 1) / f64(B))
			append(&counts, 0)
		}
		for v in vals {counts[clamp(int((v - lo) / (hi - lo) * f64(B)), 0, B - 1)] += 1}
	}
	top := 1
	for c in counts {top = max(top, c)}
	img := image_new(cfg.width, cfg.height, allocator)
	image_clear(&img, cfg.bg_color.r, cfg.bg_color.g, cfg.bg_color.b, cfg.bg_color.a)
	defer image_free(&img)
	ax := axes_setup(&img, cfg, lo, hi, 0, f64(top), {y_from_zero = true, pad_frac = 0.05})
	axes_draw_grid(&ax)
	for c, b in counts {
		if c == 0 {continue}
		x0 := axes_px(&ax, lefts[b])
		x1 := axes_px(&ax, rights[b])
		fill_rect_clipped(&ax, x0, axes_py(&ax, f64(c)), x1 - 1, axes_py(&ax, 0), cfg.bar_color)
	}
	cv := coverage_new(&ax, allocator)
	defer coverage_free(&cv, allocator)
	px := axes_px(&ax, observed)
	cov_segment(&cv, px, f64(ax.top), px, f64(ax.bottom), line_width_of(cfg))
	cov_flush(&img, &cv, BLACK)
	axes_draw_frame(&ax)
	return image_save_png(&img, path)
}

@(private = "file")
_draws_fit :: proc(samples: []f64, chains, draws, dim, j: int) -> bool {
	return(
		chains >= 1 &&
		draws >= 2 &&
		dim >= 1 &&
		j >= 0 &&
		j < dim &&
		len(samples) == chains * draws * dim \
	)
}

@(private = "file")
_chain_label :: proc(c: int, allocator: mem.Allocator) -> string {
	return fmt.aprintf("chain %d", c + 1, allocator = allocator)
}
