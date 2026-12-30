package stats

import w "../core"
import la "../linalg"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Scatterplot smoothing: lowess (R's lowess, Cleveland 1979) and loess
// (R's loess, Cleveland, Grosse and Shyu 1992). loess is a port of the
// netlib code that R uses: local fits at the vertices of a k-d tree blended
// by cubic Hermite interpolation (surface Interpolate, R's default) or a
// local fit at every point (Direct), with R's approximate or exact
// statistics, robustness iterations and standard errors of predictions.

// ---------------------------------------------------------------------------
// lowess
// ---------------------------------------------------------------------------

Lowess_Result :: struct {
	x:      []f64, // the x values in increasing order
	fitted: []f64, // the smooth at x
	order:  []int, // order[i] = index in the input of x[i] (stable for ties)
}

// R's lowess(x, y, f, iter, delta). f is the fraction of points in each
// local fit, iterations the number of robustifying iterations; points closer
// than delta to the last fitted one are interpolated (delta < 0 = R's
// default 0.01 * range(x)).
lowess :: proc(
	x, y: []f64,
	f := 2.0 / 3.0,
	iterations := 3,
	delta := -1.0,
	allocator := context.allocator,
) -> (
	res: Lowess_Result,
	ok: bool,
) {
	n := len(x)
	if n == 0 || len(y) != n || !(f > 0) || math.is_inf(f) || iterations < 0 {return}
	for i in 0 ..< n {if !_finite(x[i]) || !_finite(y[i]) {return}}
	if math.is_nan(delta) || math.is_inf(delta) {return}
	ta := context.temp_allocator
	order := make([]int, n, allocator)
	for i in 0 ..< n {order[i] = i}
	_lowess_order(x, order)
	xs := make([]f64, n, allocator)
	ys := make([]f64, n, ta)
	for o, i in order {xs[i] = x[o]; ys[i] = y[o]}
	dl := delta
	if dl < 0 {dl = 0.01 * (xs[n - 1] - xs[0])}
	fit := make([]f64, n, allocator)
	_clowess(xs, ys, f, iterations, dl, fit)
	return {xs, fit, order}, true
}

lowess_destroy :: proc(r: ^Lowess_Result, allocator := context.allocator) {
	delete(r.x, allocator)
	delete(r.fitted, allocator)
	delete(r.order, allocator)
	r^ = {}
}

@(private)
_finite :: #force_inline proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}

// stable order of x (bottom-up merge sort of the indices)
@(private)
_lowess_order :: proc(x: []f64, order: []int) {
	n := len(order)
	tmp := make([]int, n, context.temp_allocator)
	for width := 1; width < n; width *= 2 {
		for lo := 0; lo < n; lo += 2 * width {
			mid := min(lo + width, n)
			hi := min(lo + 2 * width, n)
			i, j, k := lo, mid, lo
			for i < mid && j < hi {
				if x[order[j]] <
				   x[order[i]] {tmp[k] = order[j]; j += 1} else {tmp[k] = order[i]; i += 1}
				k += 1
			}
			for i < mid {tmp[k] = order[i]; i += 1; k += 1}
			for j < hi {tmp[k] = order[j]; j += 1; k += 1}
		}
		copy(order, tmp)
	}
}

// R's clowess() on sorted x (0-based arrays, the C code's 1-based indices
// shifted by one).
@(private)
_clowess :: proc(x, y: []f64, f: f64, nsteps: int, delta: f64, ys: []f64) {
	n := len(x)
	if n < 2 {ys[0] = y[0]; return}
	ta := context.temp_allocator
	rw := make([]f64, n, ta)
	res := make([]f64, n, ta)
	ns := max(2, min(n, int(f * f64(n) + 1e-7)))
	X :: #force_inline proc(x: []f64, i: int) -> f64 {return x[i - 1]} 	// 1-based
	iter := 1
	for iter <= nsteps + 1 {
		nleft, nright, last, i := 1, ns, 0, 1
		for {
			if nright < n {
				d1 := x[i - 1] - x[nleft - 1]
				d2 := x[nright] - x[i - 1]
				if d1 > d2 {nleft += 1; nright += 1; continue}
			}
			v, fit_ok := _lowest(x, y, x[i - 1], nleft, nright, res, iter > 1, rw)
			ys[i - 1] = v if fit_ok else y[i - 1]
			if last < i - 1 {
				denom := x[i - 1] - X(x, last)
				for j in last + 1 ..< i {
					alpha := (x[j - 1] - X(x, last)) / denom
					ys[j - 1] = alpha * ys[i - 1] + (1 - alpha) * ys[last - 1]
				}
			}
			last = i
			cut := x[last - 1] + delta
			i = last + 1
			for i <= n {
				if x[i - 1] > cut {break}
				if x[i - 1] == x[last - 1] {ys[i - 1] = ys[last - 1]; last = i}
				i += 1
			}
			i = max(last + 1, i - 1)
			if last >= n {break}
		}
		sc := 0.0
		for k in 0 ..< n {res[k] = y[k] - ys[k]; sc += abs(res[k])}
		sc /= f64(n)
		if iter > nsteps {break}
		for k in 0 ..< n {rw[k] = abs(res[k])}
		m1 := n / 2
		cmad: f64
		if n % 2 == 0 {
			m2 := n - m1 - 1
			cmad = 3 * (_select_value(rw, m1) + _select_value(rw, m2))
		} else {
			cmad = 6 * _select_value(rw, m1)
		}
		if cmad < 1e-7 * sc {break}
		c9 := 0.999 * cmad
		c1 := 0.001 * cmad
		for k in 0 ..< n {
			r := abs(res[k])
			if r <= c1 {
				rw[k] = 1
			} else if r <= c9 {
				u := r / cmad
				rw[k] = (1 - u * u) * (1 - u * u)
			} else {
				rw[k] = 0
			}
		}
		iter += 1
	}
}

// the k-th smallest (0-based) of a, which is reordered
@(private)
_select_value :: proc(a: []f64, k: int) -> f64 {
	lo, hi := 0, len(a) - 1
	for lo < hi {
		p := a[(lo + hi) / 2]
		i, j := lo, hi
		for i <= j {
			for a[i] < p {i += 1}
			for p < a[j] {j -= 1}
			if i <= j {a[i], a[j] = a[j], a[i]; i += 1; j -= 1}
		}
		if k <= j {hi = j} else if k >= i {lo = i} else {break}
	}
	return a[k]
}

// R's lowest(): the local linear fit at xs from points nleft..nright (1-based)
@(private)
_lowest :: proc(
	x, y: []f64,
	xs: f64,
	nleft, nright: int,
	w: []f64,
	userw: bool,
	rw: []f64,
) -> (
	ys: f64,
	ok: bool,
) {
	n := len(x)
	rng := x[n - 1] - x[0]
	h := max(xs - x[nleft - 1], x[nright - 1] - xs)
	h9 := 0.999 * h
	h1 := 0.001 * h
	a := 0.0
	j := nleft
	for j <= n {
		w[j - 1] = 0
		r := abs(x[j - 1] - xs)
		if r <= h9 {
			if r <= h1 {
				w[j - 1] = 1
			} else {
				q := r / h
				t := 1 - q * q * q
				w[j - 1] = t * t * t
			}
			if userw {w[j - 1] *= rw[j - 1]}
			a += w[j - 1]
		} else if x[j - 1] > xs {
			break
		}
		j += 1
	}
	nrt := j - 1
	if a <= 0 {return 0, false}
	for k in nleft ..= nrt {w[k - 1] /= a}
	if h > 0 {
		a = 0
		for k in nleft ..= nrt {a += w[k - 1] * x[k - 1]}
		b := xs - a
		c := 0.0
		for k in nleft ..= nrt {d := x[k - 1] - a; c += w[k - 1] * d * d}
		if math.sqrt(c) > 0.001 * rng {
			b /= c
			for k in nleft ..= nrt {w[k - 1] *= b * (x[k - 1] - a) + 1}
		}
	}
	for k in nleft ..= nrt {ys += w[k - 1] * y[k - 1]}
	return ys, true
}

// ---------------------------------------------------------------------------
// loess
// ---------------------------------------------------------------------------

Loess_Degree :: enum {
	Quadratic, // R's default degree = 2
	Linear,
	Constant,
}

Loess_Family :: enum {
	Gaussian, // least squares
	Symmetric, // robustness iterations with Tukey's biweight
}

Loess_Surface :: enum {
	Interpolate, // local fits at the vertices of a k-d tree, blended
	Direct, // a local fit at every point
}

Loess_Statistics :: enum {
	Approximate, // trace of the operator, delta1 and delta2 from Cleveland's approximations
	Exact, // delta1 and delta2 from the full n x n operator (O(n^3))
}

Loess_Trace_Hat :: enum {
	Exact, // trace of the operator computed (R's default)
	Approximate, // trace from a formula in span and dimension
}

Loess_Options :: struct {
	span:         f64, // fraction of the points in each neighbourhood (0 = 0.75, or from enp_target)
	enp_target:   f64, // with span = 0: span = 1.2 tau / enp_target (R)
	degree:       Loess_Degree,
	family:       Loess_Family,
	surface:      Loess_Surface,
	statistics:   Loess_Statistics,
	trace_hat:    Loess_Trace_Hat, // only with surface Interpolate and statistics Approximate
	cell:         f64, // cells of the k-d tree hold at most n span cell points (0 = 0.2)
	iterations:   int, // robustness: number of fits with family Symmetric (0 = 4)
	no_normalize: bool, // R normalize = FALSE: no scaling of 2+ predictors by a trimmed sd
	weights:      []f64, // prior weights >= 0 (nil = all 1)
	parametric:   []bool, // per predictor: globally polynomial ("conditionally parametric")
	drop_square:  []bool, // per predictor: leave out its square (degree 2, 2+ predictors)
}

Loess_Result :: struct {
	n, d:           int,
	names:          []string,
	span:           f64,
	degree:         Loess_Degree,
	family:         Loess_Family,
	surface:        Loess_Surface,
	statistics:     Loess_Statistics,
	trace_hat_kind: Loess_Trace_Hat,
	cell:           f64,
	iterations:     int,
	normalize:      bool,
	fitted:         []f64,
	residuals:      []f64,
	robust_weights: []f64, // final robustness weights (all 1 with Gaussian)
	enp:            f64, // equivalent number of parameters: one_delta + 2 trace_hat - n
	residual_scale: f64, // R's s: sqrt(weighted RSS / one_delta), pseudovalues with Symmetric
	one_delta:      f64, // tr((I-L)'(I-L)), exact or approximated
	two_delta:      f64, // tr(((I-L)'(I-L))^2)
	trace_hat:      f64, // tr(L)
	divisor:        []f64, // per predictor: the trimmed sd used for normalising (1 otherwise)
	singular_fits:  int, // local fits that needed a pseudoinverse
	_m:             _Loess_Model,
}

// prediction at new points, with standard errors when asked
Loess_Prediction :: struct {
	fit:            []f64, // NaN outside the range of the data with surface Interpolate
	se:             []f64, // nil without se
	ci_low:         []f64, // fit -+ t quantile (df) * se
	ci_high:        []f64,
	df:             f64, // one_delta^2 / two_delta
	residual_scale: f64,
}

// loess of y on 1 to 4 predictors x (columns). names may be nil.
loess :: proc(
	y: []f64,
	x: [][]f64,
	names: []string = nil,
	options := Loess_Options{},
	allocator := context.allocator,
) -> (
	res: Loess_Result,
	ok: bool,
) {
	n := len(y)
	d := len(x)
	if n == 0 || d < 1 || d > 4 {return}
	if names != nil && len(names) != d {return}
	for c in x {if len(c) != n {return}}
	for i in 0 ..< n {
		if !_finite(y[i]) {return}
		for c in x {if !_finite(c[i]) {return}}
	}
	o := options
	if o.weights != nil {
		if len(o.weights) != n {return}
		for v in o.weights {if !(v >= 0) || math.is_inf(v) {return}}
	}
	if o.parametric != nil && len(o.parametric) != d {return}
	if o.drop_square != nil && len(o.drop_square) != d {return}
	deg := _loess_deg(o.degree)
	nsq, npar := 0, 0
	for j in 0 ..< d {
		if o.drop_square != nil && o.drop_square[j] {nsq += 1}
		if o.parametric != nil && o.parametric[j] {npar += 1}
	}
	if deg == 1 && nsq > 0 {return}
	if d == 1 && nsq > 0 {return}
	if npar == d {return}
	span := o.span
	if span == 0 && o.enp_target > 0 {
		taus := [3]int{1, d + 1, (d + 1) * (d + 2) / 2}
		span = 1.2 * f64(taus[deg] - nsq) / o.enp_target
	}
	if span == 0 {span = 0.75}
	if !(span > 0) || math.is_inf(span) {return}
	cell := o.cell if o.cell != 0 else 0.2
	if !(cell > 0) || math.is_inf(cell) {return}
	iters := 1
	if o.family == .Symmetric {iters = o.iterations if o.iterations != 0 else 4}
	if iters < 1 {return}

	ta := context.temp_allocator
	context.allocator = allocator // the k-d tree kept in the result
	defer if !ok {loess_destroy(&res, allocator)}
	wts := make([]f64, n, allocator)
	for i in 0 ..< n {wts[i] = o.weights[i] if o.weights != nil else 1}

	m := &res._m
	m.wts = wts
	m.y = slice.clone(y, allocator)
	m.lo, res.divisor = _lo_setup(x, o, deg, span, d, n, allocator) or_return
	m.surface = o.surface
	m.cell = cell
	m.family = o.family

	robust := make([]f64, n, allocator)
	for i in 0 ..< n {robust[i] = 1}
	fitted := make([]f64, n, allocator)
	resid := make([]f64, n, allocator)
	res.fitted, res.residuals, res.robust_weights = fitted, resid, robust
	m.robust = robust
	rw := make([]f64, n, ta)
	tr, d1, d2: f64
	lo := &m.lo
	_lo_work(lo)
	defer _lo_compact(lo)
	for j in 1 ..= iters {
		_lo_free_kd(&m.kd)
		if j == 1 {
			tr, d1, d2 = _lo_fit_stats(
				lo,
				&m.kd,
				m.y,
				wts,
				o.surface,
				o.statistics,
				o.trace_hat,
				cell,
				fitted,
			) or_return
		} else {
			for i in 0 ..< n {rw[i] = wts[i] * robust[i]}
			_lo_fit_plain(lo, &m.kd, m.y, rw, o.surface, cell, fitted) or_return
		}
		for i in 0 ..< n {resid[i] = y[i] - fitted[i]}
		if j < iters {_lo_robust_weights(resid, robust)}
	}
	ss: _Sum
	if iters > 1 {
		pv := make([]f64, n, ta)
		_lo_pseudovalues(y, fitted, wts, robust, pv)
		zz := make([]f64, n, ta)
		kd2: _Lo_Kd
		_lo_fit_plain(lo, &kd2, pv, wts, o.surface, cell, zz) or_return
		_lo_free_kd(&kd2)
		for i in 0 ..< n {r := pv[i] - zz[i]; _sum_add(&ss, wts[i] * r * r)}
	} else {
		for i in 0 ..< n {_sum_add(&ss, wts[i] * resid[i] * resid[i])}
	}

	res.n = n
	res.d = d
	nm := make([]string, d, allocator)
	for j in 0 ..< d {nm[j] = strings.clone(names[j] if names != nil else fmt.tprintf("x%d", j + 1), allocator)}
	res.names = nm
	res.span = span
	res.degree = o.degree
	res.family = o.family
	res.surface = o.surface
	res.statistics = o.statistics
	res.trace_hat_kind = o.trace_hat
	res.cell = cell
	res.iterations = iters
	res.normalize = !o.no_normalize
	res.trace_hat = tr
	res.one_delta = d1
	res.two_delta = d2
	res.enp = d1 + 2 * tr - f64(n)
	res.residual_scale = math.sqrt(_sum(ss) / d1)
	res.singular_fits = lo.sing
	return res, true
}

// loess on DataFrame columns (numeric predictors; rows with a null in a used
// column are left out). weights names an optional weight column.
loess_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	options := Loess_Options{},
	weights := "",
	allocator := context.allocator,
) -> (
	res: Loess_Result,
	ok: bool,
) {
	y, cols, names, wv, _ := _regression_frame(df, response, predictors, weights) or_return
	if len(cols) != len(predictors) {return}
	o := options
	if weights != "" {o.weights = wv}
	return loess(y, cols, names, o, allocator)
}

loess_destroy :: proc(r: ^Loess_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.fitted, allocator)
	delete(r.residuals, allocator)
	delete(r.robust_weights, allocator)
	delete(r.divisor, allocator)
	m := &r._m
	delete(m.y, allocator)
	delete(m.wts, allocator)
	delete(m.lo.x, allocator)
	_lo_free_kd(&m.kd)
	r^ = {}
}

// Predictions at new points (columns in the order of the fit). With se, the
// standard errors of R's predict(..., se = TRUE) and intervals at level
// (0 = 0.95).
loess_predict :: proc(
	r: ^Loess_Result,
	x: [][]f64,
	se := false,
	level := 0.0,
	allocator := context.allocator,
) -> (
	p: Loess_Prediction,
	ok: bool,
) {
	m := &r._m
	lo := &m.lo
	d := r.d
	if len(x) != d {return}
	nm := len(x[0])
	for c in x {if len(c) != nm {return}}
	lv := level if level != 0 else 0.95
	if !(lv > 0 && lv < 1) {return}
	ta := context.temp_allocator
	_lo_work(lo)
	defer _lo_compact(lo)
	defer if !ok {loess_prediction_destroy(&p, allocator)}
	// normalised and reordered points
	z := make([]f64, nm * d, ta)
	for i in 0 ..< nm {
		for j in 0 ..< d {
			src := lo.order[j]
			z[i * d + j] = x[src][i] / r.divisor[src]
		}
	}
	n := r.n
	fit := make([]f64, nm, allocator)
	inside := make([]bool, nm, ta)
	for i in 0 ..< nm {
		inside[i] = true
		for j in 0 ..< d {
			v := z[i * d + j]
			if math.is_nan(v) {inside[i] = false; continue}
			if m.surface == .Interpolate && (v < lo.xmin[j] || v > lo.xmax[j]) {inside[i] = false}
		}
	}
	rw := make([]f64, n, ta)
	for i in 0 ..< n {rw[i] = m.wts[i] * m.robust[i]}
	if m.surface == .Interpolate {
		for i in 0 ..< nm {
			fit[i] = math.nan_f64()
			if inside[i] {fit[i] = _lo_eval(&m.kd, m.kd.vval[:], z[i * d:][:d], nil)}
		}
	} else {
		for i in 0 ..< nm {
			fit[i] = math.nan_f64()
			if !inside[i] {continue}
			s: [5]f64
			_lo_local(lo, z[i * d:][:d], m.y, rw, s[:1], false) or_return
			fit[i] = s[0]
		}
	}
	p.fit = fit
	p.residual_scale = r.residual_scale
	p.df = r.one_delta * r.one_delta / r.two_delta
	if !se {return p, true}
	sev := make([]f64, nm, allocator)
	lrow := make([]f64, n, ta)
	if m.surface == .Interpolate {
		kd: _Lo_Kd
		lf: _Lo_Lf
		_lo_build(lo, &kd, m.y, m.wts, m.cell, nil, &lf) or_return
		unit := make([]f64, kd.nv * (d + 1), ta)
		for i in 0 ..< nm {
			sev[i] = math.nan_f64()
			if !inside[i] {continue}
			_lo_lrow(&kd, &lf, z[i * d:][:d], lrow, unit)
			sev[i] = _lo_se(lrow, m.wts, r.residual_scale)
		}
		_lo_free_kd(&kd)
	} else {
		for i in 0 ..< nm {
			sev[i] = math.nan_f64()
			if !inside[i] {continue}
			s: [5]f64
			_lo_local(lo, z[i * d:][:d], m.y, rw, s[:1], true) or_return
			slice.fill(lrow, 0)
			for q in 0 ..< lo.nf {lrow[lo.psi[q]] += lo.op[q]}
			sev[i] = _lo_se(lrow, m.wts, r.residual_scale)
		}
	}
	p.se = sev
	p.ci_low = make([]f64, nm, allocator)
	p.ci_high = make([]f64, nm, allocator)
	tq := student_t_isf(Student_T{df = p.df}, (1 - lv) / 2)
	for i in 0 ..< nm {
		p.ci_low[i] = fit[i] - tq * sev[i]
		p.ci_high[i] = fit[i] + tq * sev[i]
	}
	return p, true
}

loess_prediction_destroy :: proc(p: ^Loess_Prediction, allocator := context.allocator) {
	delete(p.fit, allocator)
	delete(p.se, allocator)
	delete(p.ci_low, allocator)
	delete(p.ci_high, allocator)
	p^ = {}
}

// R's loess.smooth(x, y, span, degree, family, evaluation): the smooth at
// evaluation equally spaced points over the range of x.
loess_smooth :: proc(
	x, y: []f64,
	span := 2.0 / 3.0,
	degree := Loess_Degree.Linear,
	family := Loess_Family.Symmetric,
	evaluation := 50,
	allocator := context.allocator,
) -> (
	grid, smooth: []f64,
	ok: bool,
) {
	if evaluation < 1 || len(x) == 0 {return}
	fit := loess(
		y,
		{x},
		nil,
		{span = span, degree = degree, family = family},
		context.temp_allocator,
	) or_return
	defer loess_destroy(&fit, context.temp_allocator)
	lo, hi := slice.min(x), slice.max(x)
	// R's seq.int(min, max, length.out = evaluation)
	g := make([]f64, evaluation, allocator)
	g[0] = lo
	if evaluation > 1 {g[evaluation - 1] = hi}
	if evaluation > 2 {
		by := (hi - lo) / f64(evaluation - 1)
		for i in 1 ..< evaluation - 1 {
			g[i] = lo + f64(i) * by if i < evaluation / 2 else hi - f64(evaluation - 1 - i) * by
		}
	}
	p := loess_predict(&fit, {g}, allocator = context.temp_allocator) or_return
	sm := make([]f64, evaluation, allocator)
	copy(sm, p.fit)
	return g, sm, true
}

// R's anova(a, b) for two loess fits of the same response: F test of the
// difference in residual sum of squares (df = numerator, df2 = denominator).
loess_anova :: proc(a, b: ^Loess_Result) -> (t: Test_Result, ok: bool) {
	if a.n != b.n {return}
	rss_a := a.residual_scale * a.residual_scale * a.one_delta
	rss_b := b.residual_scale * b.residual_scale * b.one_delta
	big := b if b.enp >= a.enp else a
	d1diff := abs(b.one_delta - a.one_delta)
	t.df = d1diff * d1diff / abs(b.two_delta - a.two_delta)
	t.df2 = big.one_delta * big.one_delta / big.two_delta
	t.statistic = (abs(rss_b - rss_a) / d1diff) / (big.residual_scale * big.residual_scale)
	t.p_value = fisher_f_sf(Fisher_F{t.df, t.df2}, t.statistic)
	return t, true
}

// R's summary(loess) as text
loess_summary :: proc(r: ^Loess_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	fmt.sbprintf(&b, "Number of Observations: %d\n", r.n)
	fmt.sbprintf(&b, "Equivalent Number of Parameters: %.2f\n", r.enp)
	fmt.sbprintf(
		&b,
		"Residual %s: %.4g\n",
		"Standard Error" if r.family == .Gaussian else "Scale Estimate",
		r.residual_scale,
	)
	fmt.sbprintf(
		&b,
		"Trace of smoother matrix: %.2f  (%s)\n",
		r.trace_hat,
		"exact" if r.trace_hat_kind == .Exact else "approximate",
	)
	fmt.sbprintf(&b, "\nControl settings:\n")
	fmt.sbprintf(&b, "  span     :  %v\n", r.span)
	fmt.sbprintf(&b, "  degree   :  %d\n", _loess_deg(r.degree))
	fmt.sbprintf(&b, "  family   :  %s", "gaussian" if r.family == .Gaussian else "symmetric")
	if r.family != .Gaussian {fmt.sbprintf(&b, "    iterations = %d", r.iterations)}
	fmt.sbprintf(
		&b,
		"\n  surface  :  %s",
		"interpolate" if r.surface == .Interpolate else "direct",
	)
	if r.surface == .Interpolate {fmt.sbprintf(&b, "    cell = %v", r.cell)}
	fmt.sbprintf(&b, "\n  normalize:  %v\n", r.normalize)
	return strings.to_string(b)
}

@(private)
_loess_deg :: proc(d: Loess_Degree) -> int {
	switch d {
	case .Quadratic:
		return 2
	case .Linear:
		return 1
	case .Constant:
		return 0
	}
	return 2
}

// ---------------------------------------------------------------------------
// loess internals
// ---------------------------------------------------------------------------

@(private)
_Loess_Model :: struct {
	lo:      _Lo,
	kd:      _Lo_Kd,
	y:       []f64,
	wts:     []f64,
	robust:  []f64,
	surface: Loess_Surface,
	family:  Loess_Family,
	cell:    f64,
}

// the data and settings of the local fits, plus work space
@(private)
_Lo :: struct {
	n, d, dd:   int, // points, predictors, nonparametric predictors (first dd columns)
	tdeg, nf:   int, // degree, points in a neighbourhood
	tau:        int, // R's tau: parameters of a local fit for the approximations
	cdeg:       [4]int,
	f:          f64, // span
	x:          []f64, // n x d row-major, normalised, nonparametric columns first
	order:      [4]int, // column j of x = input predictor order[j]
	xmin, xmax: [4]f64,
	sing:       int,
	// work (temp allocator)
	dist:       []f64,
	psi:        []int,
	w:          []f64,
	b:          []f64, // k columns of nf
	qraux:      [15]f64,
	rank:       int, // of the QR of the design (k unless nf < k)
	u, v:       [15 * 15]f64, // svd of R: U, V (row-major k x k)
	sigma:      [15]f64,
	svd_work:   [30]f64,
	colnor:     [15]f64,
	k:          int,
	tol:        f64,
	op:         []f64, // (od+1) rows of nf: influence of y[psi[i]] on the local coefficients
	eta, zv:    []f64,
}

@(private)
_lo_setup :: proc(
	x: [][]f64,
	o: Loess_Options,
	deg: int,
	span: f64,
	d, n: int,
	allocator := context.allocator,
) -> (
	lo: _Lo,
	divisor: []f64,
	ok: bool,
) {
	ta := context.temp_allocator
	divisor = make([]f64, d, allocator)
	for j in 0 ..< d {divisor[j] = 1}
	if !o.no_normalize && d > 1 {
		trim := int(math.ceil(0.1 * f64(n)))
		srt := make([]f64, n, ta)
		for j in 0 ..< d {
			copy(srt, x[j])
			slice.sort(srt)
			lo_i, hi_i := trim, n - trim
			if hi_i - lo_i < 2 {delete(divisor, allocator); return}
			mean := 0.0
			for i in lo_i ..< hi_i {mean += srt[i]}
			mean /= f64(hi_i - lo_i)
			ssq := 0.0
			for i in lo_i ..< hi_i {e := srt[i] - mean; ssq += e * e}
			divisor[j] = math.sqrt(ssq / f64(hi_i - lo_i - 1))
			if !(divisor[j] > 0) || math.is_inf(divisor[j]) {delete(divisor, allocator); return}
		}
	}
	// nonparametric predictors first (stable)
	nc := 0
	for j in 0 ..< d {if o.parametric == nil || !o.parametric[j] {lo.order[nc] = j; nc += 1}}
	lo.dd = nc
	for j in 0 ..< d {if o.parametric != nil && o.parametric[j] {lo.order[nc] = j; nc += 1}}
	lo.n = n
	lo.d = d
	lo.tdeg = deg
	lo.f = span
	nsq := 0
	for j in 0 ..< d {
		src := lo.order[j]
		ds := o.drop_square != nil && o.drop_square[src]
		lo.cdeg[j] = 1 if ds else 2
		if ds {nsq += 1}
	}
	lo.nf = min(n, int(math.floor(f64(n) * span + 1e-5)))
	if lo.nf <= 0 {delete(divisor, allocator); return}
	tau0 := (d + 2) * (d + 1) / 2 if deg > 1 else d + 1
	lo.tau = tau0 - nsq
	lo.x = make([]f64, n * d, allocator)
	for j in 0 ..< d {
		src := lo.order[j]
		lo.xmin[j], lo.xmax[j] = math.inf_f64(1), math.inf_f64(-1)
		for i in 0 ..< n {
			v := x[src][i] / divisor[src]
			lo.x[i * d + j] = v
			lo.xmin[j] = min(lo.xmin[j], v)
			lo.xmax[j] = max(lo.xmax[j], v)
		}
	}
	return lo, divisor, true
}

@(private)
_lo_work :: proc(lo: ^_Lo) {
	ta := context.temp_allocator
	lo.dist = make([]f64, lo.n, ta)
	lo.psi = make([]int, lo.n, ta)
	for i in 0 ..< lo.n {lo.psi[i] = i}
	lo.w = make([]f64, lo.nf, ta)
	lo.b = make([]f64, lo.nf * 15, ta)
	lo.op = make([]f64, lo.nf * 5, ta)
	lo.eta = make([]f64, lo.nf, ta)
	lo.zv = make([]f64, lo.nf, ta)
}

// drop the work space references (they live in the temp allocator)
@(private)
_lo_compact :: proc(lo: ^_Lo) {
	lo.dist, lo.psi, lo.w, lo.b, lo.op, lo.eta, lo.zv = nil, nil, nil, nil, nil, nil, nil
}

// The local fit at q (ehg127): coefficients s[0] (value) and s[1..d]
// (slopes) when len(s) > 1; with want_op, lo.op holds their influence rows
// (len(s) rows of nf, column i for the point psi[i]). false when the
// neighbourhood has zero width.
@(private)
_lo_local :: proc(lo: ^_Lo, q: []f64, y, rw: []f64, s: []f64, want_op: bool) -> bool {
	n, d, dd, nf := lo.n, lo.d, lo.dd, lo.nf
	dist := lo.dist
	x := lo.x
	for i in 0 ..< n {
		t := 0.0
		for j in 0 ..< dd {e := x[i * d + j] - q[j]; t += e * e}
		dist[i] = t
	}
	_ehg106(1, n, nf, dist, 1, 0, lo.psi)
	psi := lo.psi
	rho := dist[psi[nf - 1]] * max(1.0, lo.f)
	if !(rho > 0) {return false}
	wv := lo.w
	for i in 0 ..< nf {
		r := math.sqrt(dist[psi[i]] / rho)
		t := 1 - r * r * r
		wv[i] = math.sqrt(rw[psi[i]] * (t * t * t))
	}
	// design, column-major
	b := lo.b
	col := 0
	for i in 0 ..< nf {b[i] = wv[i]}
	if lo.tdeg >= 1 {
		for j in 0 ..< d {
			if lo.cdeg[j] >= 1 {
				col += 1
				for i in 0 ..< nf {b[col * nf + i] = wv[i] * (x[psi[i] * d + j] - q[j])}
			}
		}
	}
	if lo.tdeg >= 2 {
		for j in 0 ..< d {
			if lo.cdeg[j] < 1 {continue}
			if lo.cdeg[j] >= 2 {
				col += 1
				for i in 0 ..< nf {e := x[psi[i] * d + j] - q[j]; b[col * nf + i] = wv[i] * (e * e)}
			}
			for jj in j + 1 ..< d {
				if lo.cdeg[jj] >= 1 {
					col += 1
					for i in 0 ..< nf {
						b[col * nf + i] =
							wv[i] * (x[psi[i] * d + j] - q[j]) * (x[psi[i] * d + jj] - q[jj])
					}
				}
			}
		}
	}
	k := col + 1
	lo.k = k
	for j in 0 ..< k {
		sc := 0.0
		for i in 0 ..< nf {sc += b[j * nf + i] * b[j * nf + i]}
		sc = math.sqrt(sc)
		if sc > 0 {
			for i in 0 ..< nf {b[j * nf + i] /= sc}
			lo.colnor[j] = sc
		} else {
			lo.colnor[j] = 1
		}
	}
	lo.rank, _ = la.qr_factor(b, nf, k, lo.qraux[:])
	// R (k x k row-major, rows beyond nf zero) -> U diag(sigma) Vᵀ
	for i in 0 ..< k * k {lo.u[i] = 0}
	for j in 0 ..< k {for i in 0 ..= j {if i < nf {lo.u[i * k + j] = b[j * nf + i]}}}
	la.svd_jacobi_inplace(lo.u[:k * k], k, k, lo.v[:k * k], lo.sigma[:k], lo.svd_work[:])
	lo.tol = lo.sigma[0] * (100 * math.F64_EPSILON)
	if lo.sigma[k - 1] <= lo.tol {lo.sing += 1}
	od := len(s)
	if !want_op {
		eta := lo.eta
		for i in 0 ..< nf {eta[i] = wv[i] * y[psi[i]]}
		la.qr_qty(b, nf, lo.qraux[:], lo.rank, eta)
		dg: [15]f64
		for j in 0 ..< k {
			if lo.tol < lo.sigma[j] {
				t := 0.0
				for i in 0 ..< min(k, nf) {t += lo.u[i * k + j] * eta[i]} // u is 0 in the rows beyond nf
				dg[j] = t / lo.sigma[j]
			}
		}
		for c in 0 ..< od {
			s[c] = 0
			if c < k {
				t := 0.0
				for j in 0 ..< k {t += (lo.v[c * k + j] / lo.colnor[c]) * dg[j]}
				s[c] = t
			}
		}
		return true
	}
	// influence rows: op[c][i] = sum_j V[c,j]/colnor[c]/sigma_j (Q u_j)_i w_i
	op := lo.op
	for i in 0 ..< od * nf {op[i] = 0}
	zv := lo.zv
	for j in 0 ..< k {
		if !(lo.tol < lo.sigma[j]) {continue}
		for i in 0 ..< nf {zv[i] = 0}
		for i in 0 ..< min(k, nf) {zv[i] = lo.u[i * k + j]}
		la.qr_qy(b, nf, lo.qraux[:], lo.rank, zv)
		sc := 1 / lo.sigma[j]
		for c in 0 ..< min(od, k) {
			cf := lo.v[c * k + j] / lo.colnor[c]
			for i in 0 ..< nf {op[c * nf + i] += cf * (zv[i] * (sc * wv[i]))}
		}
	}
	for c in 0 ..< od {
		t := 0.0
		for i in 0 ..< nf {t += op[c * nf + i] * y[psi[i]]}
		s[c] = t
	}
	return true
}

// ehg106: Floyd and Rivest selection on the 1-based range il..ir of pi so
// that the key of pi[k-1] is the k-th smallest; key(p) = vals[p*stride+off]
@(private)
_ehg106 :: proc(il, ir, k: int, vals: []f64, stride, off: int, pi: []int) {
	K :: #force_inline proc(vals: []f64, stride, off, p: int) -> f64 {return(
			vals[p * stride + off] \
		)}
	l, r := il, ir
	for l < r {
		t := K(vals, stride, off, pi[k - 1])
		i, j := l, r
		pi[l - 1], pi[k - 1] = pi[k - 1], pi[l - 1]
		if t < K(vals, stride, off, pi[r - 1]) {pi[l - 1], pi[r - 1] = pi[r - 1], pi[l - 1]}
		for i < j {
			pi[i - 1], pi[j - 1] = pi[j - 1], pi[i - 1]
			i += 1
			j -= 1
			for K(vals, stride, off, pi[i - 1]) < t {i += 1}
			for t < K(vals, stride, off, pi[j - 1]) {j -= 1}
		}
		if K(vals, stride, off, pi[l - 1]) == t {
			pi[l - 1], pi[j - 1] = pi[j - 1], pi[l - 1]
		} else {
			j += 1
			pi[r - 1], pi[j - 1] = pi[j - 1], pi[r - 1]
		}
		if j <= k {l = j + 1}
		if k <= j {r = j - 1}
	}
}

// ---------------------------------------------------------------------------
// k-d tree and interpolation (ehg124-ehg139); cells and vertices 1-based
// ---------------------------------------------------------------------------

@(private)
_Lo_Kd :: struct {
	d, vc, nv, nc: int,
	nvmax, ncmax:  int,
	v:             [dynamic]f64, // vertex coordinates, (vertex-1)*d + k-1
	vval:          [dynamic]f64, // value and slopes, (vertex-1)*(d+1) + c
	a:             [dynamic]int, // split dimension (1-based), 0 = leaf
	xi:            [dynamic]f64,
	lo, hi:        [dynamic]int, // children, or for a leaf its range in pi
	c:             [dynamic]int, // corner vertices, (cell-1)*vc + j-1
	pi:            [dynamic]int, // points by cell: a leaf holds pi[lo-1 .. hi-1]
	vmap:          map[[4]f64]int, // only while building
}

// vertex influence operators for L rows (setLf)
@(private)
_Lo_Lf :: struct {
	psi: [][]int, // per vertex: the nf points of its neighbourhood
	op:  [][]f64, // per vertex: (d+1) rows of nf
}

// the arrays remember their allocator
@(private)
_lo_free_kd :: proc(kd: ^_Lo_Kd) {
	delete(kd.v)
	delete(kd.vval)
	delete(kd.a)
	delete(kd.xi)
	delete(kd.lo)
	delete(kd.hi)
	delete(kd.c)
	delete(kd.vmap)
	delete(kd.pi)
	kd^ = {}
}

@(private)
_kv :: #force_inline proc(kd: ^_Lo_Kd, vert, k: int) -> f64 {return(
		kd.v[(vert - 1) * kd.d + k - 1] \
	)}
@(private)
_kc :: #force_inline proc(kd: ^_Lo_Kd, j, cell: int) -> int {return(
		kd.c[(cell - 1) * kd.vc + j - 1] \
	)}

@(private)
_lo_vkey :: proc(kd: ^_Lo_Kd, vert: int) -> [4]f64 {
	key: [4]f64
	for k in 1 ..= kd.d {key[k - 1] = _kv(kd, vert, k) + 0.0}
	return key
}

// Build the tree on the data (ehg126, ehg124), then fit at the vertices
// (ehg139) with weights rw. diag (optional) receives the diagonal of the
// operator; lf (optional) the vertex influence operators.
@(private)
_lo_build :: proc(
	lo: ^_Lo,
	kd: ^_Lo_Kd,
	y, rw: []f64,
	cell: f64,
	diag: []f64,
	lf: ^_Lo_Lf,
) -> bool {
	n, d := lo.n, lo.d
	x := lo.x
	vc := 1 << uint(d)
	kd.d = d
	kd.vc = vc
	kd.nvmax = max(200, n)
	kd.ncmax = kd.nvmax
	kd.pi = make([dynamic]int, n)
	for i in 0 ..< n {kd.pi[i] = i}
	resize(&kd.v, vc * d)
	// bounding box, expanded a little
	for k in 1 ..= d {
		alpha, beta := math.F64_MAX, -math.F64_MAX
		for i in 0 ..< n {t := x[i * d + k - 1]; alpha = min(alpha, t); beta = max(beta, t)}
		mu := 0.005 * max(beta - alpha, 1e-10 * max(abs(alpha), abs(beta)) + 1e-30)
		kd.v[(1 - 1) * d + k - 1] = alpha - mu
		kd.v[(vc - 1) * d + k - 1] = beta + mu
	}
	for i in 2 ..= vc - 1 {
		j := i - 1
		for k in 1 ..= d {
			src := 1 + (j % 2) * (vc - 1)
			kd.v[(i - 1) * d + k - 1] = kd.v[(src - 1) * d + k - 1]
			j /= 2
		}
	}
	kd.nv = vc
	kd.vmap = make(map[[4]f64]int)
	for i in 1 ..= vc {kd.vmap[_lo_vkey(kd, i)] = i}
	kd.nc = 1
	append(&kd.a, 0, 0)
	append(&kd.xi, 0, 0)
	append(&kd.lo, 0, 1)
	append(&kd.hi, 0, n)
	for j in 1 ..= vc {append(&kd.c, j)}
	fc := int(math.floor(f64(n) * (lo.f * cell)))
	_ehg124(lo, kd, fc)
	delete(kd.vmap)
	kd.vmap = nil
	// vertex values
	resize(&kd.vval, kd.nv * (d + 1))
	return _ehg139(lo, kd, y, rw, diag, lf)
}

@(private)
_ehg124 :: proc(lo: ^_Lo, kd: ^_Lo_Kd, fc: int) {
	d, dd, vc := lo.d, lo.dd, kd.vc
	x := lo.x
	pi := kd.pi[:]
	p := 1
	l, u := kd.lo[1], kd.hi[1]
	for p <= kd.nc {
		diam := 0.0
		for i4 in 1 ..= dd {
			t := _kv(kd, _kc(kd, vc, p), i4) - _kv(kd, _kc(kd, 1, p), i4)
			diam += t * t
		}
		diam = math.sqrt(diam)
		leaf: bool
		if (u - l) + 1 <= fc || diam <= 0 {
			leaf = true
		} else {
			leaf = kd.ncmax < kd.nc + 2 || f64(kd.nvmax) < f64(kd.nv) + f64(vc) / 2
		}
		m, k: int
		if !leaf {
			// widest nonparametric dimension
			best := -1.0
			for kk in 1 ..= dd {
				alpha, beta := math.F64_MAX, -math.F64_MAX
				for i in l ..= u {t := x[pi[i - 1] * d + kk - 1]; alpha = min(alpha, t); beta = max(beta, t)}
				if beta - alpha > best {best = beta - alpha; k = kk}
			}
			m = (l + u) / 2
			_ehg106(l, u, m, x, d, k - 1, pi)
			XV :: #force_inline proc(x: []f64, pi: []int, d, pos, k: int) -> f64 {return(
					x[pi[pos - 1] * d + k - 1] \
				)}
			offset := 0
			for !((m + offset) >= u || (m + offset) < l) {
				lower, check, upper: int
				if offset < 0 {
					lower = l
					check = m + offset
					upper = check
				} else {
					lower = m + offset + 1
					check = lower
					upper = u
				}
				_ehg106(lower, upper, check, x, d, k - 1, pi)
				if XV(x, pi, d, m + offset, k) == XV(x, pi, d, m + offset + 1, k) {
					offset = -offset
					if offset >= 0 {offset += 1}
				} else {
					m += offset
					break
				}
			}
			xm := XV(x, pi, d, m, k)
			leaf = _kv(kd, _kc(kd, 1, p), k) == xm || _kv(kd, _kc(kd, vc, p), k) == xm
		}
		if leaf {
			kd.a[p] = 0
		} else {
			kd.a[p] = k
			kd.xi[p] = x[pi[m - 1] * d + k - 1]
			// left son
			kd.nc += 1
			kd.lo[p] = kd.nc
			append(&kd.a, 0)
			append(&kd.xi, 0)
			append(&kd.lo, l)
			append(&kd.hi, m)
			// right son
			kd.nc += 1
			kd.hi[p] = kd.nc
			append(&kd.a, 0)
			append(&kd.xi, 0)
			append(&kd.lo, m + 1)
			append(&kd.hi, u)
			resize(&kd.c, kd.nc * vc)
			_ehg125(kd, p, k, kd.xi[p], 1 << uint(k - 1), 1 << uint(d - k))
		}
		p += 1
		if p <= kd.nc {l = kd.lo[p]; u = kd.hi[p]}
	}
}

// ehg125: the vertices of the split of cell p at t in dimension k
@(private)
_ehg125 :: proc(kd: ^_Lo_Kd, p, k: int, t: f64, r, s: int) {
	d, vc := kd.d, kd.vc
	F :: #force_inline proc(kd: ^_Lo_Kd, cell, i, b, j, r: int) -> int {
		return (cell - 1) * kd.vc + (i - 1) + r * b + 2 * r * (j - 1)
	}
	lc, uc := kd.lo[p], kd.hi[p]
	for i in 1 ..= r {
		for j in 1 ..= s {
			src := kd.c[F(kd, p, i, 0, j, r)]
			key: [4]f64
			for i3 in 1 ..= d {key[i3 - 1] = _kv(kd, src, i3) + 0.0}
			key[k - 1] = t + 0.0
			mv, found := kd.vmap[key]
			if !found {
				kd.nv += 1
				mv = kd.nv
				for i3 in 1 ..= d {append(&kd.v, key[i3 - 1])}
				kd.v[(mv - 1) * d + k - 1] = t
				kd.vmap[key] = mv
			}
			kd.c[F(kd, lc, i, 0, j, r)] = kd.c[F(kd, p, i, 0, j, r)]
			kd.c[F(kd, lc, i, 1, j, r)] = mv
			kd.c[F(kd, uc, i, 0, j, r)] = mv
			kd.c[F(kd, uc, i, 1, j, r)] = kd.c[F(kd, p, i, 1, j, r)]
		}
	}
	_ = vc
}

// ehg139: local fits at the vertices
@(private)
_ehg139 :: proc(lo: ^_Lo, kd: ^_Lo_Kd, y, rw: []f64, diag: []f64, lf: ^_Lo_Lf) -> bool {
	n, d := lo.n, lo.d
	nf := lo.nf
	ta := context.temp_allocator
	if diag != nil {for i in 0 ..< n {diag[i] = 0}}
	want := diag != nil || lf != nil
	if lf != nil {
		lf.psi = make([][]int, kd.nv + 1, ta)
		lf.op = make([][]f64, kd.nv + 1, ta)
	}
	phi: []int
	vval2: []f64
	if diag != nil {
		phi = make([]int, n, ta)
		vval2 = make([]f64, kd.nv * (d + 1), ta)
	}
	q: [4]f64
	s: [5]f64
	leaves := make([dynamic]int, 0, 16, ta)
	for l in 1 ..= kd.nv {
		for i5 in 1 ..= d {q[i5 - 1] = _kv(kd, l, i5)}
		_lo_local(lo, q[:d], y, rw, s[:d + 1], want) or_return
		for c in 0 ..= d {kd.vval[(l - 1) * (d + 1) + c] = s[c]}
		if diag != nil {
			for i in 0 ..< n {phi[i] = 0}
			for i in 0 ..< nf {phi[lo.psi[i]] = i + 1}
			clear(&leaves)
			_ehg137(kd, q[:d], &leaves)
			z: [4]f64
			for lf_cell in leaves {
				for ii in kd.lo[lf_cell] ..= kd.hi[lf_cell] {
					pt := kd.pi[ii - 1]
					i := phi[pt]
					if i == 0 {continue}
					for c in 0 ..= d {vval2[(l - 1) * (d + 1) + c] = lo.op[c * nf + i - 1] if c < lo.k else 0}
					for i5 in 0 ..< d {z[i5] = lo.x[pt * d + i5]}
					diag[pt] += _lo_eval(kd, vval2, z[:d], nil)
					for c in 0 ..= d {vval2[(l - 1) * (d + 1) + c] = 0}
				}
			}
		}
		if lf != nil {
			lf.psi[l] = slice.clone(lo.psi[:nf], ta)
			op := make([]f64, (d + 1) * nf, ta)
			for c in 0 ..= d {
				if c < lo.k {copy(op[c * nf:][:nf], lo.op[c * nf:][:nf])}
			}
			lf.op[l] = op
		}
	}
	return true
}

// ehg137: the leaves whose closure contains z
@(private)
_ehg137 :: proc(kd: ^_Lo_Kd, z: []f64, leaves: ^[dynamic]int) {
	stack := make([dynamic]int, 0, 32, context.temp_allocator)
	p := 1
	for p > 0 {
		if kd.a[p] == 0 {
			append(leaves, p)
			if len(stack) > 0 {p = pop(&stack)} else {p = 0}
		} else if z[kd.a[p] - 1] == kd.xi[p] {
			append(&stack, kd.hi[p])
			p = kd.lo[p]
		} else if z[kd.a[p] - 1] <= kd.xi[p] {
			p = kd.lo[p]
		} else {
			p = kd.hi[p]
		}
	}
}

// records the vertices an evaluation reads
@(private)
_Lo_Touched :: struct {
	ids: [32]int,
	n:   int,
}

@(private)
_lo_touch :: #force_inline proc(t: ^_Lo_Touched, id: int) {
	if t == nil {return}
	for i in 0 ..< t.n {if t.ids[i] == id {return}}
	t.ids[t.n] = id
	t.n += 1
}

@(private)
_hermite :: #force_inline proc(h: f64) -> (phi0, phi1, psi0, psi1: f64) {
	phi0 = (1 - h) * (1 - h) * (1 + 2 * h)
	phi1 = h * h * (3 - 2 * h)
	psi0 = h * (1 - h) * (1 - h)
	psi1 = h * h * (h - 1)
	return
}

// ehg128: the interpolant at z from vertex values vval
@(private)
_lo_eval :: proc(kd: ^_Lo_Kd, vval: []f64, z: []f64, touched: ^_Lo_Touched) -> f64 {
	d, vc := kd.d, kd.vc
	G :: #force_inline proc(vval: []f64, d, vert, c: int) -> f64 {return(
			vval[(vert - 1) * (d + 1) + c] \
		)}
	path: [64]int
	nt := 1
	path[1] = 1
	j := 1
	for kd.a[j] != 0 {
		nt += 1
		j = kd.lo[j] if z[kd.a[j] - 1] <= kd.xi[j] else kd.hi[j]
		path[nt] = j
	}
	g: [5][17]f64
	for i12 in 1 ..= vc {
		cv := _kc(kd, i12, j)
		_lo_touch(touched, cv)
		for i11 in 0 ..= d {g[i11][i12] = G(vval, d, cv, i11)}
	}
	lg := vc
	ll := _kc(kd, 1, j)
	ur := _kc(kd, vc, j)
	for i := d; i >= 1; i -= 1 {
		wd := _kv(kd, ur, i) - _kv(kd, ll, i)
		h := (z[i - 1] - _kv(kd, ll, i)) / wd
		lg /= 2
		phi0, phi1, psi0, psi1 := _hermite(h)
		for ig in 1 ..= lg {
			g[0][ig] =
				phi0 * g[0][ig] +
				phi1 * g[0][ig + lg] +
				(psi0 * g[i][ig] + psi1 * g[i][ig + lg]) * wd
			for ii in 1 ..< i {g[ii][ig] = phi0 * g[ii][ig] + phi1 * g[ii][ig + lg]}
		}
	}
	s := g[0][1]
	if d != 2 {return s}

	// blending along the four edges (2-d only)
	Edge :: struct {
		dim_split: int, // the split dimension that made this edge
		xibar:     f64,
		up:        bool, // neighbour on the hi side
		c0, c1:    int, // the edge's corners in this cell
		m0, m1:    int, // the corners of the neighbour cell on this edge
		along:     int, // the dimension along the edge
	}
	edge :: proc(
		kd: ^_Lo_Kd,
		vval: []f64,
		z: []f64,
		path: []int,
		nt, j: int,
		e: Edge,
		touched: ^_Lo_Touched,
	) -> (
		gv, gp: f64,
	) {
		d := kd.d
		ll := _kc(kd, 1, j)
		ur := _kc(kd, kd.vc, j)
		v0 := _kv(kd, ll, e.along)
		v1 := _kv(kd, ur, e.along)
		g0v, g1v := _kc(kd, e.c0, j), _kc(kd, e.c1, j)
		m := nt - 1
		for !(m == 0 || (kd.a[path[m]] == e.dim_split && kd.xi[path[m]] == e.xibar)) {m -= 1}
		if m >= 1 {
			m = kd.hi[path[m]] if e.up else kd.lo[path[m]]
			for kd.a[m] != 0 {m = kd.lo[m] if z[kd.a[m] - 1] <= kd.xi[m] else kd.hi[m]}
			a0, a1 := _kc(kd, e.m0, m), _kc(kd, e.m1, m)
			if v0 < _kv(kd, a0, e.along) {v0 = _kv(kd, a0, e.along); g0v = a0}
			if _kv(kd, a1, e.along) < v1 {v1 = _kv(kd, a1, e.along); g1v = a1}
		}
		_lo_touch(touched, g0v)
		_lo_touch(touched, g1v)
		h := (z[e.along - 1] - v0) / (v1 - v0)
		phi0, phi1, psi0, psi1 := _hermite(h)
		other := 3 - e.along
		G0 := vval[(g0v - 1) * (d + 1):][:d + 1]
		G1 := vval[(g1v - 1) * (d + 1):][:d + 1]
		gv = phi0 * G0[0] + phi1 * G1[0] + (psi0 * G0[e.along] + psi1 * G1[e.along]) * (v1 - v0)
		gp = phi0 * G0[other] + phi1 * G1[other]
		return
	}
	gn, gpn := edge(kd, vval, z, path[:], nt, j, {2, _kv(kd, ur, 2), true, 3, 4, 1, 2, 1}, touched)
	gs, gps := edge(
		kd,
		vval,
		z,
		path[:],
		nt,
		j,
		{2, _kv(kd, ll, 2), false, 1, 2, 3, 4, 1},
		touched,
	)
	ge, gpe := edge(kd, vval, z, path[:], nt, j, {1, _kv(kd, ur, 1), true, 2, 4, 1, 3, 2}, touched)
	gw, gpw := edge(
		kd,
		vval,
		z,
		path[:],
		nt,
		j,
		{1, _kv(kd, ll, 1), false, 1, 3, 2, 4, 2},
		touched,
	)
	w2 := _kv(kd, ur, 2) - _kv(kd, ll, 2)
	h := (z[1] - _kv(kd, ll, 2)) / w2
	phi0, phi1, psi0, psi1 := _hermite(h)
	sns := phi0 * gs + phi1 * gn + (psi0 * gps + psi1 * gpn) * w2
	w1 := _kv(kd, ur, 1) - _kv(kd, ll, 1)
	h = (z[0] - _kv(kd, ll, 1)) / w1
	phi0, phi1, psi0, psi1 = _hermite(h)
	sew := phi0 * gw + phi1 * ge + (psi0 * gpw + psi1 * gpe) * w1
	return (sns + sew) - s
}

// the row of the operator at z (interpolated surface): weights of y. unit
// is zero work space of nv*(d+1) values.
@(private)
_lo_lrow :: proc(kd: ^_Lo_Kd, lf: ^_Lo_Lf, z: []f64, row: []f64, unit: []f64) {
	d := kd.d
	for i in 0 ..< len(row) {row[i] = 0}
	t: _Lo_Touched
	_lo_eval(kd, kd.vval[:], z, &t)
	for ti in 0 ..< t.n {
		v := t.ids[ti]
		ps := lf.psi[v]
		op := lf.op[v]
		nf := len(ps)
		for c in 0 ..= d {
			unit[(v - 1) * (d + 1) + c] = 1
			bw := _lo_eval(kd, unit, z, nil)
			unit[(v - 1) * (d + 1) + c] = 0
			if bw == 0 {continue}
			for i in 0 ..< nf {row[ps[i]] += bw * op[c * nf + i]}
		}
	}
}

@(private)
_lo_se :: proc(lrow, wts: []f64, s: f64) -> f64 {
	t := 0.0
	for v, i in lrow {t += v * v / wts[i]}
	return s * math.sqrt(t)
}

// ---------------------------------------------------------------------------
// fits and statistics (loess_raw)
// ---------------------------------------------------------------------------

@(private)
_lo_fit_plain :: proc(
	lo: ^_Lo,
	kd: ^_Lo_Kd,
	y, rw: []f64,
	surface: Loess_Surface,
	cell: f64,
	fitted: []f64,
) -> bool {
	n, d := lo.n, lo.d
	if surface == .Interpolate {
		_lo_build(lo, kd, y, rw, cell, nil, nil) or_return
		for i in 0 ..< n {fitted[i] = _lo_eval(kd, kd.vval[:], lo.x[i * d:][:d], nil)}
		return true
	}
	s: [5]f64
	for i in 0 ..< n {
		_lo_local(lo, lo.x[i * d:][:d], y, rw, s[:1], false) or_return
		fitted[i] = s[0]
	}
	return true
}

@(private)
_lo_fit_stats :: proc(
	lo: ^_Lo,
	kd: ^_Lo_Kd,
	y, wts: []f64,
	surface: Loess_Surface,
	statistics: Loess_Statistics,
	trace_hat: Loess_Trace_Hat,
	cell: f64,
	fitted: []f64,
) -> (
	tr, d1, d2: f64,
	ok: bool,
) {
	n, d := lo.n, lo.d
	ta := context.temp_allocator
	if statistics == .Approximate {
		if surface == .Interpolate {
			if trace_hat == .Exact {
				diag := make([]f64, n, ta)
				_lo_build(lo, kd, y, wts, cell, diag, nil) or_return
				for v in diag {tr += v}
			} else {
				_lo_build(lo, kd, y, wts, cell, nil, nil) or_return
				tr = _ehg196(lo.tau, d, lo.f)
			}
			for i in 0 ..< n {fitted[i] = _lo_eval(kd, kd.vval[:], lo.x[i * d:][:d], nil)}
		} else {
			s: [5]f64
			for i in 0 ..< n {
				_lo_local(lo, lo.x[i * d:][:d], y, wts, s[:1], true) or_return
				fitted[i] = s[0]
				pos := lo.nf - 1
				for q in 0 ..< lo.nf {if lo.psi[q] == i {pos = q; break}}
				tr += lo.op[pos]
			}
		}
		d1, d2 = _lowesa(tr, n, d, lo.tau)
		return tr, d1, d2, true
	}
	// exact: the full operator
	L := make([]f64, n * n, ta)
	if surface == .Interpolate {
		lf: _Lo_Lf
		_lo_build(lo, kd, y, wts, cell, nil, &lf) or_return
		unit := make([]f64, kd.nv * (d + 1), ta)
		for i in 0 ..< n {
			_lo_lrow(kd, &lf, lo.x[i * d:][:d], L[i * n:][:n], unit)
			fitted[i] = _lo_eval(kd, kd.vval[:], lo.x[i * d:][:d], nil)
		}
	} else {
		s: [5]f64
		for i in 0 ..< n {
			_lo_local(lo, lo.x[i * d:][:d], y, wts, s[:1], true) or_return
			fitted[i] = s[0]
			for q in 0 ..< lo.nf {L[i * n + lo.psi[q]] += lo.op[q]}
		}
	}
	tr, d1, d2 = _lowesc(L, n)
	return tr, d1, d2, true
}

// lowesc: trace of L, tr((I-L)(I-L)') and tr(((I-L)(I-L)')^2)
@(private)
_lowesc :: proc(L: []f64, n: int) -> (tr, d1, d2: f64) {
	ta := context.temp_allocator
	for i in 0 ..< n {L[i * n + i] -= 1}
	ll := make([]f64, n * n, ta)
	for i in 0 ..< n {
		ri := L[i * n:][:n]
		for j in 0 ..= i {
			rj := L[j * n:][:n]
			t := 0.0
			for k in 0 ..< n {t += ri[k] * rj[k]}
			ll[i * n + j] = t
			ll[j * n + i] = t
		}
	}
	for i in 0 ..< n {L[i * n + i] += 1}
	for i in 0 ..< n {tr += L[i * n + i]; d1 += ll[i * n + i]}
	for i in 0 ..< n {for j in 0 ..< n {d2 += ll[i * n + j] * ll[j * n + i]}}
	return
}

// lowesa: delta1 and delta2 approximated from the trace (ehg141)
@(private)
_lowesa :: proc(trl: f64, n, d, tau: int) -> (delta1, delta2: f64) {
	dka, d1a, d2a := _ehg141(trl, n, 1, tau, d)
	dkb, d1b, d2b := _ehg141(trl, n, 2, tau, d)
	alpha := f64(tau - dka) / f64(dkb - dka)
	delta1 = (1 - alpha) * d1a + alpha * d1b
	delta2 = (1 - alpha) * d2a + alpha * d2b
	return
}

@(private)
_EHG141_C := [48]f64 {
	.2971620,
	.3802660,
	.5886043,
	.4263766,
	.3346498,
	.6271053,
	.5241198,
	.3484836,
	.6687687,
	.6338795,
	.4076457,
	.7207693,
	.1611761,
	.3091323,
	.4401023,
	.2939609,
	.3580278,
	.5555741,
	.3972390,
	.4171278,
	.6293196,
	.4675173,
	.4699070,
	.6674802,
	.2848308,
	.2254512,
	.2914126,
	.5393624,
	.2517230,
	.3898970,
	.7603231,
	.2969113,
	.4740130,
	.9664956,
	.3629838,
	.5348889,
	.2075670,
	.2822574,
	.2369957,
	.3911566,
	.2981154,
	.3623232,
	.5508869,
	.3501989,
	.4371032,
	.7002667,
	.4291632,
	.4930370,
}

@(private)
_ehg141 :: proc(trl: f64, n, deg, k, d: int) -> (dk: int, delta1, delta2: f64) {
	if deg == 0 {dk = 1}
	if deg == 1 {dk = d + 1}
	if deg == 2 {dk = int(f64((d + 2) * (d + 1)) / 2)}
	corx := math.sqrt(f64(k) / f64(n))
	z := (math.sqrt(f64(k) / trl) - corx) / (1 - corx)
	z = min(1.0, max(0.0, z))
	c4 := math.exp(_ehg176(z))
	c := &_EHG141_C
	i := 1 + 3 * (min(d, 4) - 1 + 4 * (deg - 1))
	cf :: proc(c: ^[48]f64, i, d: int) -> (c1, c2, c3: f64) {
		if d <= 4 {return c[i - 1], c[i], c[i + 1]}
		e := f64(d - 4)
		return c[i - 1] + e * (c[i - 1] - c[i - 4]),
			c[i] + e * (c[i] - c[i - 3]),
			c[i + 1] + e * (c[i + 1] - c[i - 2])
	}
	c1, c2, c3 := cf(c, i, d)
	delta1 = f64(n) - trl * math.exp(c1 * math.pow(z, c2) * math.pow(1 - z, c3) * c4)
	i += 24
	c1, c2, c3 = cf(c, i, d)
	delta2 = f64(n) - trl * math.exp(c1 * math.pow(z, c2) * math.pow(1 - z, c3) * c4)
	return
}

// ehg176: a fixed 1-d loess interpolant used by the approximations
@(private)
_ehg176 :: proc(z: f64) -> f64 {
	kd: _Lo_Kd
	kd.d = 1
	kd.vc = 2
	ta := context.temp_allocator
	kd.v = make([dynamic]f64, ta)
	append(&kd.v, -0.005, 1.005, 0.3705, 0.2017, 0.5591, 0.1204, 0.2815, 0.4536, 0.7132, 0.8751)
	kd.nv = 10
	kd.nc = 17
	kd.a = make([dynamic]int, ta)
	append(&kd.a, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0)
	kd.xi = make([dynamic]f64, ta)
	append(
		&kd.xi,
		0,
		0.3705,
		0.2017,
		0.5591,
		0.1204,
		0.2815,
		0.4536,
		0.7132,
		0,
		0,
		0,
		0,
		0,
		0,
		0,
		0.8751,
		0,
		0,
	)
	kd.lo = make([dynamic]int, ta)
	append(&kd.lo, 0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0)
	kd.hi = make([dynamic]int, ta)
	append(&kd.hi, 0, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0)
	kd.c = make([dynamic]int, ta)
	append(
		&kd.c,
		1,
		2,
		1,
		3,
		3,
		2,
		1,
		4,
		4,
		3,
		3,
		5,
		5,
		2,
		1,
		6,
		6,
		4,
		4,
		7,
		7,
		3,
		3,
		8,
		8,
		5,
		5,
		9,
		9,
		2,
		9,
		10,
		10,
		2,
	)
	vval := [20]f64 {
		-9.0572e-2,
		4.4844,
		-1.0856e-2,
		-0.7736,
		-5.3718e-2,
		-0.3495,
		2.6152e-2,
		-0.7286,
		-5.8387e-2,
		0.1611,
		9.5807e-2,
		-0.7978,
		-3.1926e-2,
		-0.4457,
		-6.4170e-2,
		3.2813e-2,
		-2.0636e-2,
		0.3350,
		4.0172e-2,
		-4.1032e-2,
	}
	zz := [1]f64{z}
	return _lo_eval(&kd, vval[:], zz[:], nil)
}

// ehg196 / ehg197: the approximate trace
@(private)
_ehg196 :: proc(tau, d: int, f: f64) -> f64 {
	ehg197 :: proc(deg, d: int, f: f64) -> (dk: int, trl: f64) {
		if deg == 1 {dk = d + 1}
		if deg == 2 {dk = int(f64((d + 2) * (d + 1)) / 2)}
		fd := f64(d)
		g1 := (-0.08125 * fd + 0.13) * fd + 1.05
		trl = f64(dk) * (1 + max(0.0, (g1 - f) / f))
		return
	}
	dka, trla := ehg197(1, d, f)
	dkb, trlb := ehg197(2, d, f)
	alpha := f64(tau - dka) / f64(dkb - dka)
	return (1 - alpha) * trla + alpha * trlb
}

// lowesw: robustness weights from residuals
@(private)
_lo_robust_weights :: proc(res, rw: []f64) {
	n := len(res)
	ta := context.temp_allocator
	a := make([]f64, n, ta)
	for i in 0 ..< n {a[i] = abs(res[i])}
	nh := n / 2 + 1
	cmad: f64
	if (n - nh) + 1 < nh {
		cmad = 3 * (_select_value(a, nh - 1) + _select_value(a, nh - 2))
	} else {
		cmad = 6 * _select_value(a, nh - 1)
	}
	if cmad < math.F64_MIN {
		for i in 0 ..< n {rw[i] = 1}
		return
	}
	for i in 0 ..< n {
		r := abs(res[i])
		if cmad * 0.999 < r {
			rw[i] = 0
		} else if cmad * 0.001 < r {
			u := r / cmad
			rw[i] = (1 - u * u) * (1 - u * u)
		} else {
			rw[i] = 1
		}
	}
}

// lowesp: pseudovalues for the robust residual scale
@(private)
_lo_pseudovalues :: proc(y, yhat, pw, rw, out: []f64) {
	n := len(y)
	ta := context.temp_allocator
	a := make([]f64, n, ta)
	for i in 0 ..< n {a[i] = abs(y[i] - yhat[i]) * math.sqrt(pw[i])}
	m := n / 2 + 1
	mad: f64
	if (n - m) + 1 < m {
		mad = (_select_value(a, m - 2) + _select_value(a, m - 1)) / 2
	} else {
		mad = _select_value(a, m - 1)
	}
	c := (6 * mad) * (6 * mad) / 5
	t := 0.0
	for i := n - 1; i >= 0; i -= 1 {
		r := y[i] - yhat[i]
		t += (1 - (r * r * pw[i]) / c) * math.sqrt(rw[i])
	}
	cc := f64(n) / t
	for i in 0 ..< n {out[i] = yhat[i] + (cc * rw[i]) * (y[i] - yhat[i])}
}
