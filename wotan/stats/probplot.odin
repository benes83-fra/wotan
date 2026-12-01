package stats

import "core:math"
import "core:slice"

// Probability plots (Q-Q plots against a distribution): the ordered sample
// against the distribution's quantiles at plotting positions, with a
// least-squares line and its correlation, as scipy.stats.probplot. A sample
// from the distribution lies near a straight line; for a location-scale
// family (normal, logistic, Gumbel, ...) its intercept and slope estimate the
// location and scale. Draw it with plot.qq_png.

// Where the i-th of n ordered values sits in probability
Plotting_Positions :: enum {
	// Filliben's estimate of the median of the i-th uniform order statistic:
	// (i - 0.3175) / (n + 0.365), with 1 - 0.5^(1/n) and 0.5^(1/n) at the ends
	// (scipy's probplot, the default)
	Filliben,
	// (i - a) / (n + 1 - 2a) with a = 3/8 for n <= 10, else 1/2 (R's ppoints,
	// used by qqnorm)
	R_Ppoints,
}

Prob_Plot :: struct {
	theoretical: []f64, // the distribution's quantiles at the plotting positions
	ordered:     []f64, // the sample, sorted ascending
	slope:       f64, // least-squares line ordered ≈ intercept + slope · theoretical
	intercept:   f64,
	r:           f64, // correlation of theoretical and ordered (the PPCC)
}

prob_plot_destroy :: proc(p: ^Prob_Plot, allocator := context.allocator) {
	delete(p.theoretical, allocator)
	delete(p.ordered, allocator)
	p^ = {}
}

// The plotting positions of n ordered values (in allocator)
plotting_positions :: proc(
	n: int,
	method := Plotting_Positions.Filliben,
	allocator := context.allocator,
) -> []f64 {
	if n <= 0 {return nil}
	p := make([]f64, n, allocator)
	nf := f64(n)
	switch method {
	case .Filliben:
		last := math.pow(0.5, 1 / nf)
		for i in 0 ..< n {p[i] = (f64(i + 1) - 0.3175) / (nf + 0.365)}
		p[n - 1] = last
		p[0] = -expm1(math.ln(0.5) / nf) // 1 - 0.5^(1/n) without cancellation
	case .R_Ppoints:
		a := 0.375 if n <= 10 else 0.5
		for i in 0 ..< n {p[i] = (f64(i + 1) - a) / (nf + 1 - 2 * a)}
	}
	return p
}

// The probability plot of x against `dist` (any distribution of this package,
// with its parameters, for example Normal{0, 1} or a fitted Weibull).
// ok = false for fewer than 2 values or a non-finite one. Free with
// prob_plot_destroy.
prob_plot :: proc(
	x: []f64,
	dist: $D,
	positions := Plotting_Positions.Filliben,
	allocator := context.allocator,
) -> (
	res: Prob_Plot,
	ok: bool,
) {
	n := len(x)
	if n < 2 || !_all_finite(x) {return {}, false}
	res.ordered = make([]f64, n, allocator)
	copy(res.ordered, x)
	slice.sort(res.ordered)
	res.theoretical = plotting_positions(n, positions, allocator)
	for &q in res.theoretical {q = ppf(dist, q)}
	res.slope, res.intercept, res.r = _line_fit(res.theoretical, res.ordered)
	return res, true
}

// least squares y = a + b x and the correlation, from centred sums
@(private)
_line_fit :: proc(x, y: []f64) -> (slope, intercept, r: f64) {
	cx, cy := _center(x), _center(y)
	sxx, syy, sxy: _Sum
	for i in 0 ..< len(x) {
		dx, dy := _dev(cx, x[i]), _dev(cy, y[i])
		_sum_add(&sxx, dx * dx)
		_sum_add(&syy, dy * dy)
		_sum_add(&sxy, dx * dy)
	}
	b := _sum(sxy) / _sum(sxx)
	mx, my := cx.c + cx.m, cy.c + cy.m
	return b, my - b * mx, _sum(sxy) / math.sqrt(_sum(sxx) * _sum(syy))
}
