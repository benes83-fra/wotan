package stats

import w "../core"
import opt "../optimize"
import "core:math"

// Multiple change points.
//
// - changepoints: changes in the mean, the variance, both (normal), or the
//   rate of Poisson counts or exponential waiting times, found by PELT
//   (the optimal segmentation for a penalty, Killick, Fearnhead and Eckley
//   2012), binary segmentation, or at most one change; R's changepoint
//   package (cpt.mean, cpt.var, cpt.meanvar), whose costs, penalties and
//   conventions it follows
// - breakpoints: structural breaks in a linear regression, the partition
//   with the smallest residual sum of squares for each number of breaks by
//   dynamic programming, the number chosen by BIC, and Bai's (1997)
//   intervals for the break dates; R's strucchange::breakpoints and
//   confint (Bai and Perron 2003)
//
// A change point τ starts a new segment: x[:τ] and x[τ:] (R's cpts, the
// last index of the earlier segment counted from 1).

// What changes between segments.
Change_Type :: enum {
	Mean, // normal mean, variance 1 (R's cpt.mean: scale the data first)
	Variance, // normal variance around the overall mean (cpt.var)
	Mean_Var, // normal mean and variance (cpt.meanvar)
	Poisson, // the rate of counts (cpt.meanvar, test.stat = "Poisson")
	Exponential, // the rate of exponential data (cpt.meanvar, test.stat = "Exponential")
}

Changepoint_Method :: enum {
	PELT, // the optimal segmentation for the penalty
	Binary_Segmentation, // splits greedily, at most max_changes changes
	AMOC, // at most one change
}

Changepoint_Penalty :: enum {
	MBIC, // (p + 2) log n plus log(segment length) per segment (Zhang and Siegmund 2007; R's default)
	BIC, // (p + 1) log n, p the parameters that change (1; 2 for Mean_Var)
	AIC, // 2 (p + 1)
	Hannan_Quinn, // 2 (p + 1) log log n
	Manual, // penalty_value
	None, // 0
}

// Options of changepoints. The zero value is R's default: PELT with the
// MBIC penalty, for a change in mean.
Changepoint_Options :: struct {
	type:          Change_Type,
	method:        Changepoint_Method,
	penalty:       Changepoint_Penalty,
	penalty_value: f64, // the penalty for .Manual
	min_segment:   int, // shortest segment (0 = R's default: 1 for Mean, else 2)
	max_changes:   int, // binary segmentation's Q (0 = 5)
	known_mean:    bool, // Variance: the mean is `mean`, not the sample mean
	mean:          f64,
}

Segment :: struct {
	start, end: int, // x[start:end]
	mean:       f64,
	variance:   f64, // divisor n: around the segment mean, or for Variance around the overall (or known) mean
}

Changepoint_Result :: struct {
	changepoints: []int, // starts of the segments after the first, increasing
	segments:     []Segment,
	penalty:      f64, // the penalty per change used
	cost:         f64, // PELT: the minimised cost plus penalties (R's lastchangelike[n]); AMOC: its statistic
	statistic:    []f64, // binary segmentation: 2 × the likelihood gain of each split in the order found (R's cps[2, ]); AMOC: null - alternative cost
	order:        []int, // binary segmentation: the split points in the order found (R's cps[1, ])
}

changepoint_destroy :: proc(r: ^Changepoint_Result, allocator := context.allocator) {
	delete(r.changepoints, allocator)
	delete(r.segments, allocator)
	delete(r.statistic, allocator)
	delete(r.order, allocator)
	r^ = {}
}

// Change points of x (R's cpt.mean, cpt.var, cpt.meanvar). ok is false for
// a non-finite value, fewer than 2 min_segment values (4 for the AMOC
// variance tests), negative values for Poisson or Exponential (or
// non-integers for Poisson), a negative manual penalty, or max_changes
// above n / min_segment + 1.
changepoints :: proc(
	x: []f64,
	options := Changepoint_Options{},
	allocator := context.allocator,
) -> (
	res: Changepoint_Result,
	ok: bool,
) {
	n := len(x)
	o := options
	if !_all_finite(x) || n < 2 {return {}, false}
	ms := o.min_segment
	if ms == 0 {ms = 1 if o.type == .Mean else 2}
	if ms < 1 || (ms < 2 && (o.type == .Variance || o.type == .Mean_Var)) {return {}, false}
	if n < 2 * ms {return {}, false}
	switch o.type {
	case .Poisson:
		for v in x {if v < 0 || v != math.floor(v) {return {}, false}}
	case .Exponential:
		for v in x {if v < 0 {return {}, false}}
	case .Mean, .Variance, .Mean_Var:
	}
	if o.method == .AMOC && (o.type != .Mean && n < 4) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	// cumulative sums: x, x², (x - mu)²
	mu := o.mean if o.known_mean else _mean_c(x)
	cs := _Cp_Sums {
		s1 = make([]f64, n + 1, context.temp_allocator),
		s2 = make([]f64, n + 1, context.temp_allocator),
		s3 = make([]f64, n + 1, context.temp_allocator),
	}
	for v, i in x {
		cs.s1[i + 1] = cs.s1[i] + v
		cs.s2[i + 1] = cs.s2[i] + v * v
		cs.s3[i + 1] = cs.s3[i] + (v - mu) * (v - mu)
	}
	cs.type = o.type
	cs.mbic = o.penalty == .MBIC
	// the penalty: p = 1 except the normal mean and variance in the
	// multiple-change methods (R's single.meanvar.norm also uses 1)
	p := 2.0 if o.type == .Mean_Var && o.method != .AMOC else 1.0
	nf := f64(n)
	pen: f64
	switch o.penalty {
	case .MBIC:
		pen = (p + 2) * math.ln(nf)
	case .BIC:
		pen = (p + 1) * math.ln(nf)
	case .AIC:
		pen = 2 * (p + 1)
	case .Hannan_Quinn:
		pen = 2 * (p + 1) * math.ln(math.ln(nf))
	case .Manual:
		pen = o.penalty_value
	case .None:
		pen = 0
	}
	if !(pen >= 0) {return {}, false}
	res.penalty = pen
	cps := make([dynamic]int, context.temp_allocator)
	switch o.method {
	case .PELT:
		res.cost = _pelt(&cs, n, pen, ms, &cps)
	case .Binary_Segmentation:
		q := o.max_changes if o.max_changes != 0 else 5
		if q <= 0 || f64(q) > nf / f64(ms) + 1 || q > n {return {}, false}
		order, stat := _binseg(&cs, n, pen, ms, q, &cps)
		res.order = make([]int, q, allocator)
		res.statistic = make([]f64, q, allocator)
		copy(res.order, order)
		copy(res.statistic, stat)
	case .AMOC:
		tau, stat, found := _amoc(&cs, x, n, pen, ms, o.type, o.penalty == .MBIC)
		res.cost = stat
		res.statistic = make([]f64, 1, allocator)
		res.statistic[0] = stat
		if found {append(&cps, tau)}
	}
	res.changepoints = make([]int, len(cps), allocator)
	copy(res.changepoints, cps[:])
	// segments
	res.segments = make([]Segment, len(cps) + 1, allocator)
	start := 0
	for k in 0 ..= len(cps) {
		end := cps[k] if k < len(cps) else n
		m := end - start
		sg := Segment {
			start = start,
			end   = end,
		}
		sg.mean = _mean_c(x[start:end])
		if o.type == .Variance {
			sg.variance = (cs.s3[end] - cs.s3[start]) / f64(m)
		} else {
			ss: _Sum
			for v in x[start:end] {_sum_add(&ss, (v - sg.mean) * (v - sg.mean))}
			sg.variance = _sum(ss) / f64(m)
		}
		res.segments[k] = sg
		start = end
	}
	return res, true
}

@(private)
_Cp_Sums :: struct {
	s1, s2, s3: []f64,
	type:       Change_Type,
	mbic:       bool,
}

// R's cost functions (twice the negative log-likelihood up to constants)
// of x[a:b], plus log(b - a) with MBIC
@(private)
_cp_cost :: proc(c: ^_Cp_Sums, a, b: int) -> f64 {
	n := f64(b - a)
	x := c.s1[b] - c.s1[a]
	x2 := c.s2[b] - c.s2[a]
	v: f64
	switch c.type {
	case .Mean:
		v = x2 - x * x / n
	case .Variance:
		x3 := c.s3[b] - c.s3[a]
		if x3 <= 0 {x3 = 1e-11}
		v = n * (math.ln(2 * math.PI) + math.ln(x3 / n) + 1)
	case .Mean_Var:
		s := (x2 - x * x / n) / n
		if s <= 0 {s = 1e-11}
		v = n * (math.ln(2 * math.PI) + math.ln(s) + 1)
	case .Exponential:
		v = 2 * n * (math.ln(x) - math.ln(n))
	case .Poisson:
		if x == 0 {return 0} 	// R returns 0 here, MBIC term included
		v = 2 * x * (math.ln(n) - math.ln(x))
	}
	if c.mbic {v += math.ln(n)}
	return v
}

// R's PELTC: F(t) = min over candidates s of F(s) + C(s, t) + pen, with
// F(0) = -pen, candidates pruned when F(s) + C(s, t) + pen > F(t) + pen
@(private)
_pelt :: proc(c: ^_Cp_Sums, n: int, pen: f64, ms: int, cps: ^[dynamic]int) -> f64 {
	ta := context.temp_allocator
	F := make([]f64, n + 1, ta)
	last := make([]int, n + 1, ta)
	check := make([]int, n + 1, ta)
	tmp := make([]f64, n + 1, ta)
	F[0] = -pen
	for j in ms ..< 2 * ms {
		F[j] = _cp_cost(c, 0, j)
		last[j] = 0
	}
	nc := 2
	check[0], check[1] = 0, ms
	for t in 2 * ms ..= n {
		best, bi := math.inf_f64(1), 0
		for i in 0 ..< nc {
			tmp[i] = F[check[i]] + _cp_cost(c, check[i], t) + pen
			if i == 0 || tmp[i] < best {best, bi = tmp[i], i}
		}
		F[t] = best
		last[t] = check[bi]
		k := 0
		for i in 0 ..< nc {
			if tmp[i] <= F[t] + pen {
				check[k] = check[i]
				k += 1
			}
		}
		nc = k
		check[nc] = t - (ms - 1)
		nc += 1
	}
	// back from n
	rev := make([dynamic]int, ta)
	for l := last[n]; l != 0; l = last[l] {append(&rev, l)}
	for i := len(rev) - 1; i >= 0; i -= 1 {append(cps, rev[i])}
	return F[n]
}

// R's binseg: q splits, each the best of all segments; the gains are made
// non-increasing, and the first op_cps with 2 gain >= pen are kept
@(private)
_binseg :: proc(
	c: ^_Cp_Sums,
	n: int,
	pen: f64,
	ms, q: int,
	cps: ^[dynamic]int,
) -> (
	order: []int,
	stat: []f64,
) {
	ta := context.temp_allocator
	lambda := make([]f64, n, ta)
	tau := make([dynamic]int, ta)
	append(&tau, 0, n)
	order = make([]int, q, ta)
	stat = make([]f64, q, ta)
	oldmax := 1.7e308
	// costs in R's 1-based terms: segment st .. end is x[st-1 : end]
	cost :: proc(c: ^_Cp_Sums, st, end: int) -> f64 {return _cp_cost(c, st - 1, end)}
	for k in 0 ..< q {
		for &l in lambda {l = 0}
		i := 1
		st := tau[0] + 1
		end := tau[1]
		null := -0.5 * cost(c, st, end)
		for j in 2 ..< n - 2 {
			if j == end {
				st = end + 1
				i += 1
				end = tau[i]
				null = -0.5 * cost(c, st, end)
			} else if j - st >= ms && end - j >= ms {
				lambda[j] = -0.5 * cost(c, st, j) - 0.5 * cost(c, j + 1, end) - null
			}
		}
		mx, wj := lambda[0], 0
		for p in 1 ..< n {if lambda[p] > mx {mx, wj = lambda[p], p}}
		order[k] = wj
		stat[k] = min(oldmax, mx)
		oldmax = stat[k]
		append(&tau, wj)
		// R sorts tau with a bubble sort; any sort gives the same order
		for a := len(tau) - 1;
		    a > 0 && tau[a - 1] > tau[a];
		    a -= 1 {tau[a - 1], tau[a] = tau[a], tau[a - 1]}
	}
	op := 0
	for op < q && 2 * stat[op] >= pen {op += 1}
	kept := make([]int, op, ta)
	copy(kept, order[:op])
	for a in 1 ..< op {
		for b := a;
		    b > 0 && kept[b - 1] > kept[b];
		    b -= 1 {kept[b - 1], kept[b] = kept[b], kept[b - 1]}
	}
	for v in kept {append(cps, v)}
	for &s in stat {s *= 2}
	return order, stat
}

// R's single.*.calc and decision: the best single split and whether
// null - alternative (with log τ + log(n - τ + 1) added for MBIC) reaches
// the penalty
@(private)
_amoc :: proc(
	c: ^_Cp_Sums,
	x: []f64,
	n: int,
	pen: f64,
	ms: int,
	type: Change_Type,
	mbic: bool,
) -> (
	tau: int,
	stat: f64,
	found: bool,
) {
	s1, s2, s3 := c.s1, c.s2, c.s3
	nf := f64(n)
	null: f64
	lo, hi := ms, n - ms + 1
	if type == .Poisson || type == .Exponential {hi = n - ms}
	switch type {
	case .Mean:
		null = s2[n] - s1[n] * s1[n] / nf
	case .Variance:
		null = nf * math.ln(s3[n] / nf)
	case .Mean_Var:
		null = nf * math.ln((s2[n] - s1[n] * s1[n] / nf) / nf)
	case .Poisson:
		null =
			math.inf_f64(1) if s1[n] == 0 else 2 * s1[n] * math.ln(nf) - 2 * s1[n] * math.ln(s1[n])
	case .Exponential:
		null = 2 * nf * math.ln(s1[n]) - 2 * nf * math.ln(nf)
	}
	best := math.nan_f64()
	for t in lo ..= hi {
		tf, rf := f64(t), f64(n - t)
		v: f64
		switch type {
		case .Mean:
			v =
				s2[t] -
				s1[t] * s1[t] / tf +
				(s2[n] - s2[t]) -
				(s1[n] - s1[t]) * (s1[n] - s1[t]) / rf
		case .Variance:
			a := s3[t] / tf
			b := (s3[n] - s3[t]) / rf
			if a <= 0 {a = 1e-10}
			if b <= 0 {b = 1e-10}
			v = tf * math.ln(a) + rf * math.ln(b)
		case .Mean_Var:
			a := (s2[t] - s1[t] * s1[t] / tf) / tf
			b := ((s2[n] - s2[t]) - (s1[n] - s1[t]) * (s1[n] - s1[t]) / rf) / rf
			if a <= 0 {a = 1e-10}
			if b <= 0 {b = 1e-10}
			v = tf * math.ln(a) + rf * math.ln(b)
		case .Poisson:
			y, z := s1[t], s1[n] - s1[t]
			v = 2 * math.ln(tf) * y - 2 * y * math.ln(y) + 2 * math.ln(rf) * z - 2 * z * math.ln(z)
		case .Exponential:
			v =
				2 * tf * math.ln(s1[t]) -
				2 * tf * math.ln(tf) +
				2 * rf * math.ln(s1[n] - s1[t]) -
				2 * rf * math.ln(rf)
		}
		// R skips NaN (0/0 at an empty second segment, 0 log 0)
		if math.is_nan(v) {continue}
		if math.is_nan(best) || v < best {best, tau = v, t}
	}
	if math.is_nan(best) {return n, math.nan_f64(), false}
	alt := best
	if mbic {alt += math.ln(f64(tau)) + math.ln(nf - f64(tau) + 1)}
	stat = null if math.is_inf(alt) else null - alt
	return tau, stat, stat >= pen
}

// ---------------------------------------------------------------------------
// structural breaks in regression

// Options of breakpoints. The zero value is strucchange's default: segments
// of at least 15% of the data, as many breaks as fit, the number chosen by
// BIC, 95% intervals.
Breakpoints_Options :: struct {
	h:          f64, // minimum segment: a fraction of n below 1, else a count (0 = 0.15)
	max_breaks: int, // 0 = ceil(n / h) - 2
	breaks:     Maybe(int), // a fixed number of breaks (nil: chosen by BIC)
	confidence: f64, // of the break-date intervals (0 = 0.95)
}

Breakpoints_Result :: struct {
	breakpoints: []int, // starts of the segments after the first (R's breakpoints, counted from 1, are the same numbers)
	ci_low:      []int, // Bai's interval for each break, in the same units (R's confint: bp - ceiling(upper), bp - floor(lower))
	ci_high:     []int,
	coef:        [][]f64, // the regression of each segment (intercept first)
	rss:         []f64, // the smallest residual sum of squares with 0 .. max_breaks breaks
	bic:         []f64, // n (log RSS + 1 - log n + log 2π) + log(n) (k + 1)(m + 1)
	n_breaks:    int,
	h:           int, // the minimum segment length used
	n:           int,
	k:           int, // regressors including the intercept
}

breakpoints_destroy :: proc(r: ^Breakpoints_Result, allocator := context.allocator) {
	delete(r.breakpoints, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	for c in r.coef {delete(c, allocator)}
	delete(r.coef, allocator)
	delete(r.rss, allocator)
	delete(r.bic, allocator)
	r^ = {}
}

// Structural breaks in the regression of y on an intercept and the columns
// of x (x = nil: breaks in the mean), as R's strucchange::breakpoints(y ~ x)
// and confint(..., het.reg = TRUE, het.err = TRUE): the partition with the
// smallest residual sum of squares for every number of breaks up to
// max_breaks (dynamic programming over all segments of at least h
// observations, Bai and Perron 2003), the number chosen by BIC unless
// options.breaks fixes it, and Bai's (1997) intervals for the break dates,
// which allow the regressors' distribution and the error variance to
// differ between segments. ok is false for a non-finite value, columns of
// another length, h <= k or h > n / 2, or a singular segment.
breakpoints :: proc(
	y: []f64,
	x: [][]f64,
	options := Breakpoints_Options{},
	allocator := context.allocator,
) -> (
	res: Breakpoints_Result,
	ok: bool,
) {
	n := len(y)
	k := len(x) + 1
	if n < 3 || !_all_finite(y) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	hf := options.h if options.h != 0 else 0.15
	h := int(math.floor(f64(n) * hf)) if hf < 1 else int(hf)
	if h <= k || h > n / 2 {return {}, false}
	// R's breaks argument (the most breaks tried) is max_breaks; a fixed
	// number is then taken from the same tables
	cap := int(math.ceil(f64(n) / f64(h))) - 2
	if cap < 1 {return {}, false}
	maxb := cap
	if options.max_breaks > 0 {maxb = min(options.max_breaks, cap)}
	if fixed, has := options.breaks.?; has {
		if fixed < 0 || fixed > cap {return {}, false}
		maxb = max(maxb, fixed)
	}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	// design row t: 1, x[0][t], ..
	X := make([]f64, n * k, ta)
	for t in 0 ..< n {
		X[t * k] = 1
		for c, j in x {X[t * k + j + 1] = c[t]}
	}
	// RSS[i][j - i]: residual sum of squares of observations i .. j (0-based, inclusive)
	rss := make([][]f64, n - h + 1, ta)
	for i in 0 ..< n - h + 1 {
		rss[i] = _bp_rss_row(X, y, k, i, n)
	}
	RSS :: proc(rss: [][]f64, i, j: int) -> f64 {return rss[i][j - i]} 	// i, j 0-based inclusive
	// tables in R's 1-based indices: brk[m][i] / val[m][i] for the m-th break at i
	nan := math.nan_f64()
	val := make([][]f64, maxb + 1, ta)
	brk := make([][]int, maxb + 1, ta)
	for m in 1 ..= maxb {
		val[m] = make([]f64, n + 1, ta)
		brk[m] = make([]int, n + 1, ta)
		for &v in val[m] {v = nan}
	}
	for i in h ..= n - h {val[1][i] = RSS(rss, 0, i - 1)}
	for m in 2 ..= maxb {
		for i in m * h ..= n - h {
			best, bj := nan, 0
			for j in (m - 1) * h ..= i - h {
				if math.is_nan(val[m - 1][j]) {continue}
				v := val[m - 1][j] + RSS(rss, j, i - 1)
				if math.is_nan(best) || v < best {best, bj = v, j}
			}
			val[m][i], brk[m][i] = best, bj
		}
	}
	extract :: proc(val: [][]f64, brk: [][]int, rss: [][]f64, m, h, n: int, out: []int) -> f64 {
		best, bi := math.nan_f64(), 0
		for i in h ..= n - h {
			if math.is_nan(val[m][i]) {continue}
			v := val[m][i] + rss[i][n - 1 - i]
			if math.is_nan(best) || v < best {best, bi = v, i}
		}
		out[m - 1] = bi
		for b := m; b > 1; b -= 1 {out[b - 2] = brk[b][out[b - 1]]}
		return best
	}
	res.rss = make([]f64, maxb + 1, allocator)
	res.bic = make([]f64, maxb + 1, allocator)
	nf := f64(n)
	bpbuf := make([]int, maxb, ta)
	res.rss[0] = RSS(rss, 0, n - 1)
	for m in 1 ..= maxb {
		// R recomputes the RSS from the segments of the optimal breaks
		extract(val, brk, rss, m, h, n, bpbuf)
		s: _Sum
		prev := 0
		for b in 0 ..= m {
			e := bpbuf[b] if b < m else n
			_sum_add(&s, RSS(rss, prev, e - 1))
			prev = e
		}
		res.rss[m] = _sum(s)
	}
	best := 0
	for m in 0 ..= maxb {
		res.bic[m] =
			nf * (math.ln(res.rss[m]) + 1 - math.ln(nf) + math.ln(2 * math.PI)) +
			math.ln(nf) * f64(k + 1) * f64(m + 1)
		if res.bic[m] < res.bic[best] {best = m}
	}
	nb := best
	if fixed, has := options.breaks.?; has {nb = fixed}
	res.n_breaks, res.h, res.n, res.k = nb, h, n, k
	res.breakpoints = make([]int, nb, allocator)
	if nb > 0 {
		extract(val, brk, rss, nb, h, n, bpbuf)
		copy(res.breakpoints, bpbuf[:nb])
	}
	// segment fits
	bounds := make([]int, nb + 2, ta)
	bounds[nb + 1] = n
	for b in 0 ..< nb {bounds[b + 1] = res.breakpoints[b]}
	res.coef = make([][]f64, nb + 1, allocator)
	sig := make([]f64, nb + 1, ta)
	Q := make([][]f64, nb + 1, ta)
	for s in 0 ..= nb {
		a, e := bounds[s], bounds[s + 1]
		beta, ss, fit_ok := _bp_ols(X[a * k:e * k], y[a:e], k)
		if !fit_ok {
			breakpoints_destroy(&res, allocator)
			return {}, false
		}
		res.coef[s] = make([]f64, k, allocator)
		copy(res.coef[s], beta)
		sig[s] = ss / f64(e - a)
		q := make([]f64, k * k, ta)
		for t in a ..< e {
			for r in 0 ..< k {for c in 0 ..< k {q[r * k + c] += X[t * k + r] * X[t * k + c]}}
		}
		for &v in q {v /= f64(e - a)}
		Q[s] = q
	}
	// Bai's intervals (R's confint.breakpointsfull, het.reg and het.err)
	res.ci_low = make([]int, nb, allocator)
	res.ci_high = make([]int, nb, allocator)
	a2 := (1 - conf) / 2
	for b in 0 ..< nb {
		d := make([]f64, k, ta)
		for j in 0 ..< k {d[j] = res.coef[b + 1][j] - res.coef[b][j]}
		qf :: proc(d, m: []f64, k: int) -> f64 {
			s := 0.0
			for r in 0 ..< k {for c in 0 ..< k {s += d[r] * m[r * k + c] * d[c]}}
			return s
		}
		q1, q2 := qf(d, Q[b], k), qf(d, Q[b + 1], k)
		xi := q2 / q1
		phi1, phi2 := math.sqrt(sig[b]), math.sqrt(sig[b + 1])
		p := _Bai{xi, phi1, phi2, 0}
		p0 := _pargmax_v(0, &p)
		if math.is_nan(p0) || p0 < a2 || p0 > 1 - a2 {
			// R warns and gives NA: the interval cannot be computed
			res.ci_low[b], res.ci_high[b] = -1, -1
			continue
		}
		ub, lb := 0.0, 0.0
		for _pargmax_v(ub, &p) < 1 - a2 {ub += 1000}
		for _pargmax_v(lb, &p) > a2 {lb -= 1000}
		p.level = 1 - a2
		up, _ := _find_root_bai(&p, 0, ub)
		p.level = a2
		lo, _ := _find_root_bai(&p, lb, 0)
		scale := phi1 * phi1 / q1
		bp := f64(res.breakpoints[b])
		res.ci_low[b] = int(bp - math.ceil(up * scale))
		res.ci_high[b] = int(bp - math.floor(lo * scale))
	}
	return res, true
}

@(private)
_Bai :: struct {
	xi, phi1, phi2: f64,
	level:          f64,
}

@(private)
_find_root_bai :: proc(p: ^_Bai, a, b: f64) -> (f64, bool) {
	f :: proc(x: f64, data: rawptr) -> f64 {
		q := (^_Bai)(data)
		return _pargmax_v(x, q) - q.level
	}
	return opt.find_root(f, a, b, p)
}

// the distribution function of the location of the maximum of a two-sided
// Brownian motion with drift (Bai 1997; strucchange's pargmaxV)
@(private)
_pargmax_v :: proc(x: f64, p: ^_Bai) -> f64 {
	xi := p.xi
	phi := xi * (p.phi2 / p.phi1) * (p.phi2 / p.phi1)
	ax := abs(x)
	lp :: proc(z: f64) -> f64 {return _log_ndtr(z)}
	if x < 0 {
		frac := xi / phi
		return(
			-math.exp(math.ln(ax) / 2 - ax / 8 - math.ln(2 * math.PI) / 2) -
			(phi / xi * (phi + 2 * xi) / (phi + xi)) *
				math.exp(frac * (1 + frac) * ax / 2 + lp(-(0.5 + frac) * math.sqrt(ax))) +
			math.exp(
				math.ln(ax / 2 - 2 + (phi + 2 * xi) * (phi + 2 * xi) / ((phi + xi) * xi)) +
				lp(-math.sqrt(ax) / 2),
			) \
		)
	}
	frac := xi * xi / phi
	return(
		1 +
		math.sqrt(frac) * math.exp(math.ln(ax) / 2 - frac * ax / 8 - math.ln(2 * math.PI) / 2) +
		(xi / phi * (2 * phi + xi) / (phi + xi)) *
			math.exp((phi + xi) * ax / 2 + lp(-(phi + xi / 2) / math.sqrt(phi) * math.sqrt(ax))) -
		math.exp(
			math.ln((2 * phi + xi) * (2 * phi + xi) / ((phi + xi) * phi) - 2 + frac * ax / 2) +
			lp(-math.sqrt(frac) * math.sqrt(ax) / 2),
		) \
	)
}

// least squares by Givens rotations that add one row at a time to the
// triangular factor R (Q'y in z); `ss` accumulates the residual sum of
// squares, exact for every prefix of rows
@(private)
_Givens_Ls :: struct {
	R, z, row: []f64,
	k:         int,
	ss:        _Sum,
}

@(private)
_givens_init :: proc(k: int) -> _Givens_Ls {
	ta := context.temp_allocator
	return {R = make([]f64, k * k, ta), z = make([]f64, k, ta), row = make([]f64, k, ta), k = k}
}

@(private)
_givens_add :: proc(g: ^_Givens_Ls, x: []f64, y: f64) {
	k, R, z, row := g.k, g.R, g.z, g.row
	copy(row, x)
	yt := y
	for c in 0 ..< k {
		if row[c] == 0 {continue}
		r := R[c * k + c]
		if r == 0 {
			// an empty pivot takes the row: no residual
			for j in c ..< k {R[c * k + j] = row[j]}
			z[c] = yt
			yt = 0
			break
		}
		hyp := math.hypot(r, row[c])
		cs, sn := r / hyp, row[c] / hyp
		for j in c ..< k {
			a, b := R[c * k + j], row[j]
			R[c * k + j] = cs * a + sn * b
			row[j] = -sn * a + cs * b
		}
		a, b := z[c], yt
		z[c] = cs * a + sn * b
		yt = -sn * a + cs * b
	}
	// what is left of y once the row is rotated in is a residual
	_sum_add(&g.ss, yt * yt)
}

// the coefficients (temp); false when R is singular
@(private)
_givens_solve :: proc(g: ^_Givens_Ls) -> (beta: []f64, ok: bool) {
	k := g.k
	beta = make([]f64, k, context.temp_allocator)
	for c := k - 1; c >= 0; c -= 1 {
		d := g.R[c * k + c]
		if d == 0 {return nil, false}
		v := g.z[c]
		for j in c + 1 ..< k {v -= g.R[c * k + j] * beta[j]}
		beta[c] = v / d
	}
	return beta, true
}

// RSS of the regressions of y[i .. j] on X[i .. j], j = i .. n-1 (NaN
// until the segment has k observations; temp)
@(private)
_bp_rss_row :: proc(X, y: []f64, k, i, n: int) -> []f64 {
	out := make([]f64, n - i, context.temp_allocator)
	g := _givens_init(k)
	for t in i ..< n {
		_givens_add(&g, X[t * k:(t + 1) * k], y[t])
		out[t - i] = _sum(g.ss) if t - i + 1 >= k else math.nan_f64()
	}
	return out
}

// OLS of y on the k columns of the row-major X: coefficients (temp) and RSS
@(private)
_bp_ols :: proc(X, y: []f64, k: int) -> (beta: []f64, rss: f64, ok: bool) {
	g := _givens_init(k)
	for t in 0 ..< len(y) {_givens_add(&g, X[t * k:(t + 1) * k], y[t])}
	beta = _givens_solve(&g) or_return
	return beta, _sum(g.ss), true
}
