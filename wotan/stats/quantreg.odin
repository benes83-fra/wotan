package stats

import w "../core"
import la "../linalg"
import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:slice"

// Quantile regression (R's quantreg::rq with method "br" and summary.rq;
// statsmodels' QuantReg). The fit minimises sum w_i rho_tau(y_i - x_i beta)
// with rho_tau(u) = u (tau - [u < 0]) exactly, by a simplex method on the
// observations the fitted plane passes through.

// How summary.rq estimates the covariance of the coefficients.
Quantreg_Se :: enum {
	Nid, // Huber sandwich with a local sparsity from fits at tau +- h (R se = "nid"; R's default for n > 1000)
	Iid, // iid errors: sparsity from the order statistics of the residuals (R se = "iid", Koenker and Bassett)
	Ker, // Powell's kernel sandwich with a normal kernel (R se = "ker")
	// intervals by inverting the rank-score test (R se = "rank", R's default
	// for n < 1001); no standard errors, p-values or covariance (NaN)
	Rank,
}

// Options of quantreg and quantreg_from_df. The zero value is R's
// summary(rq(...), se = "nid"): an intercept, Hall-Sheather bandwidth, 95%
// intervals.
Quantreg_Options :: struct {
	se:           Quantreg_Se,
	weights:      []f64, // positive case weights (nil = all 1); R multiplies the rows of x and y by them
	no_intercept: bool, // leave out the constant column
	bofinger:     bool, // Bofinger's bandwidth n^(-1/5) instead of Hall and Sheather's n^(-1/3) (R hs = FALSE)
	confidence:   f64, // level of the intervals (0 = 0.95; for Rank 0.90, R's alpha = 0.1)
	// Rank: the test with local sparsities from fits at tau ± h (R's
	// rq.fit.br iid = FALSE, Koenker and Machado 1999) instead of iid errors
	rank_nid:     bool,
}

Quantreg_Result :: struct {
	tau:            f64,
	se:             Quantreg_Se,
	intercept:      bool,
	names:          []string, // "Intercept" first, then the predictors
	params:         []f64,
	std_errors:     []f64,
	statistics:     []f64, // params / std_errors, t with df_resid degrees of freedom
	p_values:       []f64, // two-sided
	ci_low:         []f64, // params -+ t quantile * std_errors
	ci_high:        []f64,
	cov:            []f64, // covariance of the parameters, p x p row-major
	fitted:         []f64,
	residuals:      []f64, // y - fitted (without weights)
	basis:          []int, // the p observations the fit passes through
	n:              int,
	df_resid:       f64, // n - parameters
	objective:      f64, // sum w_i rho_tau(residual_i), the minimum
	objective_null: f64, // the minimum of the intercept-only model
	pseudo_r2:      f64, // 1 - objective / objective_null (Koenker and Machado's R1)
	bandwidth:      f64, // h of the sparsity estimate (a quantile distance for Nid, Iid; a residual distance for Ker)
	sparsity:       f64, // Iid: estimated 1 / f(F^-1(tau)); NaN otherwise
	unique:         bool, // false when other coefficients give the same minimum
	iterations:     int, // simplex steps of the fit
}

// Fits the tau-quantile of y as a linear function of the columns x[j] (one
// slice per predictor, all of length len(y)) named names[j]. Returns
// ok = false for invalid input: lengths that differ, non-finite values, tau
// outside (0, 1), non-positive weights, collinear columns, no more
// observations than parameters. The coefficients are the exact minimum;
// when it is not unique (unique = false, as R's "Solution may be nonunique")
// they are one of the minimising vertices, which need not be R's.
//
//     res, _ := stats.quantreg(food, {income}, {"income"}, 0.9)
//     defer stats.quantreg_destroy(&res)
quantreg :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	tau: f64,
	options := Quantreg_Options{},
	allocator := context.allocator,
) -> (
	res: Quantreg_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || !_all_finite(y) || !(tau > 0 && tau < 1) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	wts := options.weights
	if wts != nil {
		if len(wts) != n {return {}, false}
		for v in wts {if !(v > 0) || math.is_inf(v) {return {}, false}}
	}
	conf :=
		options.confidence if options.confidence != 0 else (0.90 if options.se == .Rank else 0.95)
	if !_valid_confidence(conf) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	// R's weighted fit: rows of x and y multiplied by the weights
	icpt := !options.no_intercept
	k0 := 1 if icpt else 0
	p := len(x) + k0
	if p == 0 || n <= p {return {}, false}
	m: _Rq
	m.n, m.p = n, p
	m.cols = make([][]f64, p, ta)
	m.y = make([]f64, n, ta)
	for j in 0 ..< p {m.cols[j] = make([]f64, n, ta)}
	for i in 0 ..< n {
		wi := wts[i] if wts != nil else 1
		m.y[i] = wi * y[i]
		if icpt {m.cols[0][i] = wi}
		for c, j in x {m.cols[j + k0][i] = wi * c[i]}
	}
	_rq_rows(&m)

	fit := _rq_solve(&m, tau, nil) or_return
	params := fit.beta
	r := make([]f64, n, ta)
	_rq_residuals(&m, params, r, fit.beta_lo)
	for k in fit.basis {r[k] = 0}
	obj := _rq_objective(r, tau)

	// intercept-only model (the column of weights)
	null_obj := math.nan_f64()
	{
		mn: _Rq
		mn.n, mn.p = n, 1
		mn.cols = make([][]f64, 1, ta)
		mn.cols[0] = make([]f64, n, ta)
		for i in 0 ..< n {mn.cols[0][i] = wts[i] if wts != nil else 1}
		mn.y = m.y
		_rq_rows(&mn)
		if nf, nok := _rq_solve(&mn, tau, nil); nok {
			rn := make([]f64, n, ta)
			_rq_residuals(&mn, nf.beta, rn, nf.beta_lo)
			for k in nf.basis {rn[k] = 0}
			null_obj = _rq_objective(rn, tau)
		}
	}

	// The covariance is computed with centred predictors, w (x_j - c_j),
	// whose cross products are well conditioned also for data far from 0,
	// and mapped back by beta = T beta~: beta_0 = beta~_0 - sum c_j beta~_j.
	mc := m
	shift: []f64
	mc.cols, shift = _centred_design(x, wts, icpt, n)
	_rq_rows(&mc)
	ct, bw, sparsity := _rq_cov(&mc, tau, options, r)
	cov := _uncentre_cov(ct, shift)
	rank_lo, rank_hi: []f64
	if options.se == .Rank {
		rank_lo, rank_hi, bw = _rq_rank_intervals(&m, tau, conf, options.rank_nid)
	}

	res.tau, res.se, res.intercept = tau, options.se, icpt
	res.n, res.df_resid = n, f64(n - p)
	res.objective, res.objective_null = obj, null_obj
	res.pseudo_r2 = 1 - obj / null_obj if null_obj > 0 else math.nan_f64()
	res.bandwidth, res.sparsity = bw, sparsity
	res.unique, res.iterations = fit.unique, fit.iterations
	res.names = make([]string, p, allocator)
	if icpt {res.names[0] = fmt.aprint("Intercept", allocator = allocator)}
	for s, j in names {res.names[j + k0] = fmt.aprint(s, allocator = allocator)}
	res.params = slice.clone(params, allocator)
	res.cov = slice.clone(cov, allocator)
	res.basis = slice.clone(fit.basis, allocator)
	slice.sort(res.basis)
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	crit := student_t_isf(Student_T{res.df_resid}, (1 - conf) / 2)
	for j in 0 ..< p {
		se := math.sqrt(cov[j * p + j])
		res.std_errors[j] = se
		res.statistics[j] = params[j] / se
		res.p_values[j] = _p_t(res.statistics[j], res.df_resid, .Two_Sided)
		res.ci_low[j] = params[j] - crit * se
		res.ci_high[j] = params[j] + crit * se
		if options.se == .Rank {
			res.ci_low[j], res.ci_high[j] = rank_lo[j], rank_hi[j]
		}
	}
	res.fitted = make([]f64, n, allocator)
	res.residuals = make([]f64, n, allocator)
	for i in 0 ..< n {
		f := params[0] if icpt else 0
		for c, j in x {f += params[j + k0] * c[i]}
		res.fitted[i] = f
		res.residuals[i] = y[i] - f
	}
	for k in fit.basis {res.residuals[k] = 0; res.fitted[k] = y[k]}
	return res, true
}

// quantreg on DataFrame columns: response and predictors by name, String
// predictors as dummy columns name[T.label] against their first label, rows
// with a null in any used column dropped. weights names an optional weight
// column; options.weights is ignored.
quantreg_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	tau: f64,
	options := Quantreg_Options{},
	weights := "",
	allocator := context.allocator,
) -> (
	res: Quantreg_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	y, cols, names, wv, _ := _regression_frame(df, response, predictors, weights) or_return
	opts := options
	opts.weights = wv
	return quantreg(y, cols, names, tau, opts, allocator)
}

quantreg_destroy :: proc(r: ^Quantreg_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.fitted, allocator)
	delete(r.residuals, allocator)
	delete(r.basis, allocator)
	r^ = {}
}

// Fitted tau-quantiles for new observations: x[j] holds predictor j as in
// the fit (without the intercept column).
quantreg_predict :: proc(
	r: ^Quantreg_Result,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	q: []f64,
	ok: bool,
) {
	k := 1 if r.intercept else 0
	if len(x) + k != len(r.params) || len(x) == 0 && !r.intercept {return nil, false}
	n := len(x[0]) if len(x) > 0 else 1
	for c in x {if len(c) != n {return nil, false}}
	q = make([]f64, n, allocator)
	for i in 0 ..< n {
		f := r.params[0] if r.intercept else 0
		for c, j in x {f += r.params[j + k] * c[i]}
		q[i] = f
	}
	return q, true
}

// ---------------------------------------------------------------------------
// internals

@(private)
_Rq :: struct {
	n, p:  int,
	cols:  [][]f64, // p columns of length n
	rows:  []f64, // the same, n x p row-major
	y:     []f64,
	colsz: []f64, // sum_i |x_ij| per column
}

@(private)
_Rq_Fit :: struct {
	beta:       []f64,
	beta_lo:    []f64, // the rounding remainder: the vertex is beta + beta_lo
	basis:      []int,
	unique:     bool,
	iterations: int,
}

@(private)
_rq_rows :: proc(m: ^_Rq) {
	n, p := m.n, m.p
	m.rows = make([]f64, n * p, context.temp_allocator)
	m.colsz = make([]f64, p, context.temp_allocator)
	for c, j in m.cols {
		for v, i in c {m.rows[i * p + j] = v; m.colsz[j] += abs(v)}
	}
}

@(private)
_rq_residuals :: proc(m: ^_Rq, beta, r: []f64, beta_lo: []f64 = nil) {
	p := m.p
	for i in 0 ..< m.n {
		row := m.rows[i * p:][:p]
		r[i] = _rq_resid2(row, beta, m.y[i])
		if beta_lo != nil {for v, j in row {r[i] -= v * beta_lo[j]}}
	}
}

// y - row·beta with the products and the sum carried in double-double
@(private)
_rq_resid2 :: proc(row, beta: []f64, y: f64) -> f64 {
	s, c := y, 0.0
	for v, i in row {
		pr := -v * beta[i]
		pe := intrinsics.fused_mul_add(-v, beta[i], -pr)
		t := s + pr
		bb := t - s
		c += (s - (t - bb)) + (pr - bb) + pe
		s = t
	}
	return s + c
}

@(private)
_rq_objective :: proc(r: []f64, tau: f64) -> f64 {
	s: _Sum
	for v in r {_sum_add(&s, v * (tau if v > 0 else tau - 1))}
	return _sum(s)
}

// B = X_h^-1 (row-major, column k belongs to observation h[k]) by Gauss-Jordan
// elimination with partial pivoting
@(private)
_rq_invert :: proc(m: ^_Rq, h: []int, b: []f64) -> bool {
	p := m.p
	a := make([]f64, p * p, context.temp_allocator)
	for k in 0 ..< p {copy(a[k * p:][:p], m.rows[h[k] * p:][:p])}
	return la.gauss_jordan_inverse(a, p, b)
}

// first basis: the p linearly independent observations closest to the
// least-squares plane shifted to the tau-quantile of its residuals
@(private)
_rq_start :: proc(m: ^_Rq, tau: f64) -> (h: []int, ok: bool) {
	n, p := m.n, m.p
	ta := context.temp_allocator
	ones := make([]f64, n, ta)
	for &v in ones {v = 1}
	beta := _wls(m.cols, ones, m.y) or_return
	r := make([]f64, n, ta)
	_rq_residuals(m, beta, r)
	s := slice.clone(r, ta)
	slice.sort(s)
	q := s[min(n - 1, int(tau * f64(n)))]
	order := _rq_order(r, q)
	// greedy selection by Gram-Schmidt on the rows
	qv := make([]f64, p * p, ta)
	h = make([]int, p, ta)
	got := 0
	v := make([]f64, p, ta)
	for i in order {
		if got == p {break}
		row := m.rows[i * p:][:p]
		nrm0 := 0.0
		for e, j in row {v[j] = e; nrm0 += e * e}
		if nrm0 == 0 {continue}
		for _ in 0 ..< 2 {
			for g in 0 ..< got {
				qq := qv[g * p:][:p]
				d := 0.0
				for j in 0 ..< p {d += qq[j] * v[j]}
				for j in 0 ..< p {v[j] -= d * qq[j]}
			}
		}
		nrm := 0.0
		for e in v {nrm += e * e}
		if !(nrm > 1e-26 * nrm0) {continue} 	// only rounding left (rows near 1e6 keep 1e-12 of their norm)
		nrm = math.sqrt(nrm)
		for j in 0 ..< p {qv[got * p + j] = v[j] / nrm}
		h[got] = i
		got += 1
	}
	return h, got == p
}

// indices by |r_i - c|, ties in index order (R's order)
@(private)
_rq_order :: proc(r: []f64, c: f64) -> []int {
	Key :: struct {
		d: f64,
		i: int,
	}
	keys := make([]Key, len(r), context.temp_allocator)
	for v, i in r {keys[i] = {abs(v - c), i}}
	slice.sort_by(keys, proc(a, b: Key) -> bool {return a.d < b.d || a.d == b.d && a.i < b.i})
	order := make([]int, len(r), context.temp_allocator)
	for k, i in keys {order[i] = k.i}
	return order
}

@(private)
_Rq_Break :: struct {
	t:  f64,
	j:  int,
	a:  f64,
	nd: bool, // the residual is non-zero
}

// Weighted selection along an edge: in the order of (t, j), the first
// breakpoint at which the slopes a crossed so far (itself included) reach
// need. Rearranges bp so that the breakpoints before the returned position
// are exactly those crossed before it; -1 when the slopes never reach need.
// Expected linear time (quickselect with a median-of-three pivot).
@(private)
_rq_wselect :: proc(bp: []_Rq_Break, need: f64) -> int {
	less :: #force_inline proc(x, y: _Rq_Break) -> bool {return(
			x.t < y.t ||
			x.t == y.t && x.j < y.j \
		)}
	need := need
	lo, hi := 0, len(bp)
	// The sums of different groupings round differently: when the slopes
	// left of a pivot reached need but the search inside them falls short by
	// a rounding, that pivot is the stop (the slope there is 0 to rounding).
	cand := -1
	for lo < hi {
		// median of three as the pivot, moved to hi - 1
		mid := lo + (hi - lo) / 2
		if less(bp[mid], bp[lo]) {bp[mid], bp[lo] = bp[lo], bp[mid]}
		if less(bp[hi - 1], bp[lo]) {bp[hi - 1], bp[lo] = bp[lo], bp[hi - 1]}
		if less(bp[mid], bp[hi - 1]) {bp[mid], bp[hi - 1] = bp[hi - 1], bp[mid]}
		piv := bp[hi - 1]
		store := lo
		sum := 0.0
		for i in lo ..< hi - 1 {
			if less(bp[i], piv) {
				sum += bp[i].a
				bp[i], bp[store] = bp[store], bp[i]
				store += 1
			}
		}
		bp[hi - 1], bp[store] = bp[store], bp[hi - 1]
		if sum >= need {
			hi = store
			cand = store
		} else if sum + piv.a >= need {
			return store
		} else {
			need -= sum + piv.a
			lo = store + 1
		}
	}
	return cand
}

// Exact minimum of sum rho_tau(y - X beta) by a simplex method over bases h
// of p observations with X_h beta = y_h (Barrodale and Roberts' algorithm):
// from a vertex, release the basis observation whose edge descends most
// steeply, step along the edge to the minimum of the (piecewise linear)
// objective, where a new observation joins the basis. Residuals within
// rounding of 0 off the basis are degenerate; they carry the side they are
// counted on (u or v basic in the LP), which makes every step a simplex
// pivot, and Bland's rule after a step of length 0 prevents cycling.
@(private)
_rq_solve :: proc(m: ^_Rq, tau: f64, start: []int) -> (fit: _Rq_Fit, ok: bool) {
	n, p := m.n, m.p
	ta := context.temp_allocator
	h: []int
	if start != nil {h = slice.clone(start, ta)} else {h = _rq_start(m, tau) or_return}
	inb := make([]bool, n, ta)
	for k in h {inb[k] = true}
	b := make([]f64, p * p, ta)
	_rq_invert(m, h, b) or_return
	beta := make([]f64, p, ta)
	r := make([]f64, n, ta)
	zt := make([]f64, n, ta)
	lab := make([]i8, n, ta)
	c := make([]_Sum, p, ta)
	u := make([]f64, p, ta)
	bp := make([dynamic]_Rq_Break, 0, n, ta)
	EPS :: math.F64_EPSILON
	max_iter := 50 * (n + p) + 1000
	since := 0 // pivots since B was inverted afresh
	bland := false
	unique := true
	// Ties (more than p zero residuals) make degenerate vertices, where
	// steps of length 0 can cycle. On the first such step y is perturbed by
	// tiny distinct amounts, which removes the ties; at the optimum the data
	// are restored and the search continues from that basis, the perturbed
	// signs telling on which side each tied observation is counted.
	yv := m.y
	yp: []f64
	perturbs := 0
	for {
		for i in 0 ..< p {
			s := 0.0
			for k in 0 ..< p {s += b[i * p + k] * yv[h[k]]}
			beta[i] = s
		}
		for j in 0 ..< n {
			row := m.rows[j * p:][:p]
			s, mag := 0.0, abs(yv[j])
			for v, i in row {t := v * beta[i]; s += t; mag += abs(t)}
			if inb[j] {r[j] = 0; continue}
			r[j] = yv[j] - s
			zt[j] = 16 * EPS * mag
			if r[j] >
			   zt[j] {lab[j] = 1} else if r[j] < -zt[j] {lab[j] = -1} else if lab[j] == 0 {lab[j] = 1}
		}
		// c = sum over the observations off the basis of psi_j x_j
		for &e in c {e = {}}
		for j in 0 ..< n {
			if inb[j] {continue}
			psi := tau if lab[j] > 0 else tau - 1
			row := m.rows[j * p:][:p]
			for v, i in row {_sum_add(&c[i], psi * v)}
		}
		// directional derivatives along the 2p edges
		best, best_s, best_g := -1, 0, 0.0
		unique = true
		for k in 0 ..< p {
			z, bound := 0.0, 1.0
			for i in 0 ..< p {
				z += _sum(c[i]) * b[i * p + k]
				bound += abs(b[i * p + k]) * m.colsz[i]
			}
			tol := 64 * EPS * bound
			for s in ([2]int{1, -1}) {
				g := (1 - tau) - z if s == 1 else tau + z
				if g <= tol {unique = false}
				if g >= -tol {continue}
				if bland {
					// lowest variable index: u_i = 2i, v_i = 2i + 1 (s = 1 releases v)
					vi := 2 * h[k] + (1 if s == 1 else 0)
					if best < 0 ||
					   vi <
						   2 * h[best] + (1 if best_s == 1 else 0) {best, best_s, best_g = k, s, g}
				} else if best < 0 || g < best_g {best, best_s, best_g = k, s, g}
			}
		}
		if best < 0 {
			if since != 0 {
				// confirm with a fresh inverse
				_rq_invert(m, h, b) or_return
				since = 0
				continue
			}
			if raw_data(yv) != raw_data(m.y) {yv = m.y; continue}
			break
		}
		if fit.iterations >= max_iter {return {}, false}
		fit.iterations += 1
		k, s := best, f64(best_s)
		// breakpoints along the edge beta + t s b_k: r_j(t) = r_j - t a_j
		clear(&bp)
		for j in 0 ..< n {
			if inb[j] {continue}
			row := m.rows[j * p:][:p]
			a, mag := 0.0, 0.0
			for v, i in row {t := v * b[i * p + k]; a += t; mag += abs(t)}
			a *= s
			// a slope that is 0 up to rounding (x_j a combination of basis
			// rows) would make a pivot on noise
			if abs(a) <= 1e-12 * mag {continue}
			if abs(r[j]) <= zt[j] {
				if (lab[j] > 0) == (a > 0) {append(&bp, _Rq_Break{0, j, abs(a), false})}
			} else if (r[j] > 0) == (a > 0) {
				append(&bp, _Rq_Break{r[j] / a, j, abs(a), true})
			}
		}
		stop := -1
		if bland {
			// textbook ratio test: the first breakpoint, ties by index
			for e, q in bp {
				if stop < 0 || e.t < bp[stop].t || e.t == bp[stop].t && e.j < bp[stop].j {stop = q}
			}
			if stop >= 0 {bp[0], bp[stop] = bp[stop], bp[0]; stop = 0}
		} else {
			stop = _rq_wselect(bp[:], -best_g)
		}
		if stop < 0 {
			// the slopes never turn: only by rounding at a degenerate vertex
			if raw_data(yv) != raw_data(m.y) || perturbs >= 3 {return {}, false}
			if yp == nil {yp = make([]f64, n, ta)}
			_rq_perturb(m, yp, r, beta, perturbs)
			perturbs += 1
			yv = yp
			continue
		}
		for q in 0 ..< stop {j := bp[q].j; lab[j] = -lab[j]}
		jin := bp[stop].j
		out := h[k]
		inb[out] = false
		lab[out] = i8(-best_s)
		inb[jin] = true
		h[k] = jin
		bland = bp[stop].t == 0
		if bland && raw_data(yv) == raw_data(m.y) && perturbs < 3 {
			if yp == nil {yp = make([]f64, n, ta)}
			_rq_perturb(m, yp, r, beta, perturbs)
			perturbs += 1
			yv = yp
		}
		// replace row k of X_h by x_jin: B' = B - b_k (u - e_k)ᵀ / u_k
		row := m.rows[jin * p:][:p]
		for l in 0 ..< p {
			d := 0.0
			for v, i in row {d += v * b[i * p + l]}
			u[l] = d
		}
		uk := u[k]
		for i in 0 ..< p {
			bk := b[i * p + k] / uk
			for l in 0 ..< p {if l != k {b[i * p + l] -= bk * u[l]}}
			b[i * p + k] = bk
		}
		since += 1
		if since >= 32 || p * p <= n {
			_rq_invert(m, h, b) or_return
			since = 0
		}
	}
	// iterative refinement of X_h beta = y_h (X_h is ill-conditioned for
	// data far from 0, near 1e6 say): one step into beta, then the rounding
	// remainder of beta kept as beta_lo, so that the residuals of the exact
	// vertex come out right even where y is large and they are small
	lo := make([]f64, p, ta)
	for step in 0 ..< 3 {
		for k in 0 ..< p {
			row := m.rows[h[k] * p:][:p]
			u[k] = _rq_resid2(row, beta, m.y[h[k]])
			for v, i in row {u[k] -= v * lo[i]}
		}
		for i in 0 ..< p {
			s := 0.0
			for k in 0 ..< p {s += b[i * p + k] * u[k]}
			if step == 0 {beta[i] += s} else {lo[i] += s}
		}
	}
	fit.beta = beta
	fit.beta_lo = lo
	fit.basis = h
	fit.unique = unique
	return fit, true
}

// y + distinct offsets of about 1e-9 (1e-12, 1e-15 on later calls) of the
// mean absolute residual, at least 1e-11 of the size of the terms of the
// observation, so they stand out of the rounding
@(private)
_rq_perturb :: proc(m: ^_Rq, yp, r, beta: []f64, count: int) {
	n, p := m.n, m.p
	s := 0.0
	for v in r {s += abs(v)}
	s = s / f64(n) if s > 0 else 1
	level := 1e-9 * math.pow(1e-3, f64(count))
	for j in 0 ..< n {
		row := m.rows[j * p:][:p]
		mag := abs(m.y[j])
		for v, i in row {mag += abs(v * beta[i])}
		f := math.mod(f64(j + 1) * 0.6180339887498949, 1.0) - 0.5
		yp[j] = m.y[j] + f * (level * s + 1e-11 * mag)
	}
}

// R's bandwidth.rq with alpha = 0.05
@(private)
_rq_bandwidth :: proc(tau: f64, n: int, bofinger: bool) -> f64 {
	x0 := normal_ppf(STANDARD_NORMAL, tau)
	f0 := normal_pdf(STANDARD_NORMAL, x0)
	fn := f64(n)
	if bofinger {
		return(
			math.pow(fn, -0.2) *
			math.pow(4.5 * f0 * f0 * f0 * f0 / ((2 * x0 * x0 + 1) * (2 * x0 * x0 + 1)), 0.2) \
		)
	}
	z := normal_isf(STANDARD_NORMAL, 0.025)
	return(
		math.pow(fn, -1.0 / 3) *
		math.pow(z, 2.0 / 3) *
		math.cbrt(1.5 * f0 * f0 / (2 * x0 * x0 + 1)) \
	)
}

// covariance of summary.rq (R quantreg 5.97) on the weighted data; r are
// the residuals of the fit
@(private)
_rq_cov :: proc(
	m: ^_Rq,
	tau: f64,
	o: Quantreg_Options,
	r: []f64,
) -> (
	cov: []f64,
	bw, sparsity: f64,
) {
	n, p := m.n, m.p
	ta := context.temp_allocator
	sparsity = math.nan_f64()
	nan_cov :: proc(p: int) -> []f64 {
		c := make([]f64, p * p, context.temp_allocator)
		for &v in c {v = math.nan_f64()}
		return c
	}
	EPS_R :: 1.4901161193847656e-08 // sqrt(.Machine$double.eps)
	ones := make([]f64, n, ta)
	for &v in ones {v = 1}
	h := _rq_bandwidth(tau, n, o.bofinger)
	switch o.se {
	case .Iid:
		bw = h
		xxinv, xok := _wqr_inv(m.cols, ones)
		if !xok {return nan_cov(p), bw, sparsity}
		pz := 0
		for v in r {if abs(v) < EPS_R {pz += 1}}
		hh := max(p + 1, int(math.ceil(f64(n) * h)))
		if hh + pz + 1 > n {return nan_cov(p), bw, sparsity}
		order := _rq_order(r, 0)
		cnt := hh + 1
		sm: _Rq
		sm.n, sm.p = cnt, 2
		sm.cols = make([][]f64, 2, ta)
		sm.cols[0] = make([]f64, cnt, ta)
		sm.cols[1] = make([]f64, cnt, ta)
		sm.y = make([]f64, cnt, ta)
		for q in 0 ..< cnt {
			i := pz + q // ir = (pz + 1):(h + pz + 1), 1-based
			sm.y[q] = r[order[i]]
			sm.cols[0][q] = 1
			sm.cols[1][q] = f64(i + 1) / f64(n - p)
		}
		slice.sort(sm.y)
		_rq_rows(&sm)
		sf, sok := _rq_solve(&sm, 0.5, nil)
		if !sok {return nan_cov(p), bw, sparsity}
		sparsity = sf.beta[1]
		for &v in xxinv {v *= sparsity * sparsity * tau * (1 - tau)}
		return xxinv, bw, sparsity
	case .Nid:
		for tau - h < 0 || tau + h > 1 {h /= 2}
		bw = h
		hi, hok := _rq_solve(m, tau + h, nil)
		lo, lok := _rq_solve(m, tau - h, nil)
		if !hok || !lok {return nan_cov(p), bw, sparsity}
		f := make([]f64, n, ta)
		for i in 0 ..< n {
			row := m.rows[i * p:][:p]
			d := 0.0
			for v, j in row {d += v * ((hi.beta[j] - lo.beta[j]) + (hi.beta_lo[j] - lo.beta_lo[j]))}
			f[i] = max(0, 2 * h / (d - EPS_R))
		}
		return _rq_sandwich(m, f, tau), bw, sparsity
	case .Rank:
		return nan_cov(p), math.nan_f64(), sparsity
	case .Ker:
		for tau - h < 0 || tau + h > 1 {h /= 2}
		s := slice.clone(r, ta)
		slice.sort(s)
		_, v := _mean_var(r)
		iqr := (quantile_sorted(s, 0.75) - quantile_sorted(s, 0.25)) / 1.34
		bw =
			(normal_ppf(STANDARD_NORMAL, tau + h) - normal_ppf(STANDARD_NORMAL, tau - h)) *
			min(math.sqrt(v), iqr)
		f := make([]f64, n, ta)
		for i in 0 ..< n {f[i] = normal_pdf(STANDARD_NORMAL, r[i] / bw) / bw}
		return _rq_sandwich(m, f, tau), bw, sparsity
	}
	return nan_cov(p), bw, sparsity
}

// tau (1 - tau) (Xᵀ F X)⁻¹ Xᵀ X (Xᵀ F X)⁻¹
@(private)
_rq_sandwich :: proc(m: ^_Rq, f: []f64, tau: f64) -> []f64 {
	n, p := m.n, m.p
	ta := context.temp_allocator
	cov := make([]f64, p * p, ta)
	a, ok := _wqr_inv(m.cols, f)
	if !ok {
		for &v in cov {v = math.nan_f64()}
		return cov
	}
	xx := make([]f64, p * p, ta)
	for i in 0 ..< p {
		for j in i ..< p {
			s: _Sum
			for t in 0 ..< n {_sum_add(&s, m.cols[i][t] * m.cols[j][t])}
			xx[i * p + j] = _sum(s)
			xx[j * p + i] = xx[i * p + j]
		}
	}
	t := make([]f64, p * p, ta)
	for i in 0 ..< p {
		for j in 0 ..< p {
			s := 0.0
			for k in 0 ..< p {s += a[i * p + k] * xx[k * p + j]}
			t[i * p + j] = s
		}
	}
	for i in 0 ..< p {
		for j in 0 ..< p {
			s := 0.0
			for k in 0 ..< p {s += t[i * p + k] * a[k * p + j]}
			cov[i * p + j] = tau * (1 - tau) * s
		}
	}
	return cov
}

// rq.fit.br(ci = TRUE, alpha = 1 - conf, tcrit = TRUE) on the weighted
// design: q_j = 1 / [(Xᵀ F X)⁻¹]_jj with F = 1 (iid) or the local
// sparsities of R's iid = FALSE. NaN intervals for a single column (R gives
// none: the test needs a model without the coefficient) or a premature end.
// Also returns the bandwidth (NaN for iid).
@(private = "file")
_rq_rank_intervals :: proc(m: ^_Rq, tau, conf: f64, nid: bool) -> (lo, hi: []f64, bw: f64) {
	n, p := m.n, m.p
	ta := context.temp_allocator
	lo = make([]f64, p, ta)
	hi = make([]f64, p, ta)
	for j in 0 ..< p {lo[j], hi[j] = math.nan_f64(), math.nan_f64()}
	bw = math.nan_f64()
	if p < 2 {return}
	f := make([]f64, n, ta)
	for &v in f {v = 1}
	if nid {
		// R: h from Hall-Sheather, f = pmax(eps, 2h / (dyhat - eps)), eps = eps^(2/3)
		EPS :: 3.666852862501036e-11
		h := _rq_bandwidth(tau, n, false)
		for tau - h < 0 || tau + h > 1 {h /= 2}
		bw = h
		fh, hok := _rq_solve(m, tau + h, nil)
		fl, lok := _rq_solve(m, tau - h, nil)
		if !hok || !lok {return}
		for i in 0 ..< n {
			row := m.rows[i * p:][:p]
			d := 0.0
			for v, j in row {d += v * ((fh.beta[j] - fl.beta[j]) + (fh.beta_lo[j] - fl.beta_lo[j]))}
			f[i] = max(EPS, 2 * h / (d - EPS))
		}
	}
	// q_j: the sum of squared residuals of x_j regressed on the other columns
	// by least squares weighted with f (R: lm(x[, j] ~ x[, -j] - 1, weights =
	// f)$resid; = 1 / [(XᵀX)⁻¹]_jj when f = 1)
	qn := make([]f64, p, ta)
	a := make([]f64, n * (p - 1), ta)
	rhs := make([]f64, n, ta)
	qraux := make([]f64, p - 1, ta)
	for j in 0 ..< p {
		c := 0
		for k in 0 ..< p {
			if k == j {continue}
			for i in 0 ..< n {a[c * n + i] = math.sqrt(f[i]) * m.cols[k][i]}
			c += 1
		}
		for i in 0 ..< n {rhs[i] = math.sqrt(f[i]) * m.cols[j][i]}
		rank, ok := la.qr_factor(a, n, p - 1, qraux, .Fail, 1e-28)
		if !ok || rank < p - 1 {return}
		la.qr_qty(a, n, qraux, p - 1, rhs)
		la.qr_r_solve(a, n, p - 1, rhs)
		s: _Sum
		for i in 0 ..< n {
			fit := 0.0
			c = 0
			for k in 0 ..< p {
				if k == j {continue}
				fit += m.cols[k][i] * rhs[c]
				c += 1
			}
			e := m.cols[j][i] - fit
			_sum_add(&s, e * e)
		}
		qn[j] = _sum(s)
	}
	cutoff := student_t_isf(Student_T{f64(n - p)}, (1 - conf) / 2)
	if !_rq_rank_ci(m.cols, m.y, tau, qn, cutoff, lo, hi) {
		for j in 0 ..< p {lo[j], hi[j] = math.nan_f64(), math.nan_f64()}
	}
	return
}
