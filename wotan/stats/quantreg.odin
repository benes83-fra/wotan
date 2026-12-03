package stats

import w "../core"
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
}

// Options of quantreg and quantreg_from_df. The zero value is R's
// summary(rq(...), se = "nid"): an intercept, Hall-Sheather bandwidth, 95%
// intervals.
Quantreg_Options :: struct {
	se:           Quantreg_Se,
	weights:      []f64, // positive case weights (nil = all 1); R multiplies the rows of x and y by them
	no_intercept: bool, // leave out the constant column
	bofinger:     bool, // Bofinger's bandwidth n^(-1/5) instead of Hall and Sheather's n^(-1/3) (R hs = FALSE)
	confidence:   f64, // level of the intervals (0 = 0.95)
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
	conf := options.confidence if options.confidence != 0 else 0.95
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
	_rq_residuals(&m, params, r)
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
			_rq_residuals(&mn, nf.beta, rn)
			for k in nf.basis {rn[k] = 0}
			null_obj = _rq_objective(rn, tau)
		}
	}

	// The covariance is computed with centred predictors, w (x_j - c_j),
	// whose cross products are well conditioned also for data far from 0,
	// and mapped back by beta = T beta~: beta_0 = beta~_0 - sum c_j beta~_j.
	mc := m
	shift := make([]f64, p, ta)
	if icpt && p > 1 {
		mc.cols = make([][]f64, p, ta)
		mc.cols[0] = m.cols[0]
		for c, j in x {
			cn := _center(c)
			shift[j + 1] = cn.c + cn.m
			col := make([]f64, n, ta)
			for i in 0 ..< n {col[i] = (wts[i] if wts != nil else 1) * (c[i] - shift[j + 1])}
			mc.cols[j + 1] = col
		}
		_rq_rows(&mc)
	}
	ct, bw, sparsity := _rq_cov(&mc, tau, options, r)
	cov := make([]f64, p * p, ta)
	for i in 0 ..< p {
		for j in 0 ..< p {
			s := ct[i * p + j]
			if i == 0 {for k in 1 ..< p {s -= shift[k] * ct[k * p + j]}}
			cov[i * p + j] = s
		}
	}
	for i in 0 ..< p {
		s := cov[i * p]
		for k in 1 ..< p {s -= cov[i * p + k] * shift[k]}
		cov[i * p] = s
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
	ta := context.temp_allocator
	yc := _numeric_column(df, response) or_return
	nrow := yc.len
	keep := make([]bool, nrow, ta)
	for i in 0 ..< nrow {_, null := w.column_at_numeric(yc, i); keep[i] = !null}
	wc: ^w.Column
	if weights != "" {
		wc = _numeric_column(df, weights) or_return
		for i in 0 ..< nrow {_, null := w.column_at_numeric(wc, i); if null {keep[i] = false}}
	}
	Pred :: struct {
		num:    ^w.Column,
		codes:  []int,
		labels: []string,
	}
	preds := make([]Pred, len(predictors), ta)
	for name, j in predictors {
		idx, found := df.name_to_index[name]
		if !found {return {}, false}
		c := &df.columns[idx]
		if c.type == .String {
			codes, labels := _group_codes(df, name, ta) or_return
			preds[j] = {nil, codes, labels}
			for i in 0 ..< nrow {if codes[i] < 0 {keep[i] = false}}
		} else {
			num := _numeric_column(df, name) or_return
			preds[j] = {num, nil, nil}
			for i in 0 ..< nrow {_, null := w.column_at_numeric(num, i); if null {keep[i] = false}}
		}
	}
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	y := make([]f64, nr, ta)
	for r, i in rows {y[i], _ = w.column_at_numeric(yc, r)}
	cols := make([dynamic][]f64, 0, ta)
	names := make([dynamic]string, 0, ta)
	for pr, j in preds {
		if pr.num != nil {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i], _ = w.column_at_numeric(pr.num, r)}
			append(&cols, c)
			append(&names, predictors[j])
			continue
		}
		for l in 1 ..< len(pr.labels) {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i] = 1 if pr.codes[r] == l else 0}
			append(&cols, c)
			append(&names, fmt.tprintf("%s[T.%s]", predictors[j], pr.labels[l]))
		}
	}
	opts := options
	opts.weights = nil
	if wc != nil {
		opts.weights = make([]f64, nr, ta)
		for r, i in rows {opts.weights[i], _ = w.column_at_numeric(wc, r)}
	}
	return quantreg(y, cols[:], names[:], tau, opts, allocator)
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
_rq_residuals :: proc(m: ^_Rq, beta, r: []f64) {
	p := m.p
	for i in 0 ..< m.n {r[i] = _rq_resid2(m.rows[i * p:][:p], beta, m.y[i])}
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
	for i in 0 ..< p * p {b[i] = 0}
	for i in 0 ..< p {b[i * p + i] = 1}
	for c in 0 ..< p {
		piv, best := c, abs(a[c * p + c])
		for r in c + 1 ..< p {if abs(a[r * p + c]) > best {piv, best = r, abs(a[r * p + c])}}
		if !(best > 0) {return false}
		if piv != c {
			for j in 0 ..< p {
				a[c * p + j], a[piv * p + j] = a[piv * p + j], a[c * p + j]
				b[c * p + j], b[piv * p + j] = b[piv * p + j], b[c * p + j]
			}
		}
		d := a[c * p + c]
		for j in 0 ..< p {a[c * p + j] /= d; b[c * p + j] /= d}
		for r in 0 ..< p {
			if r == c || a[r * p + c] == 0 {continue}
			f := a[r * p + c]
			for j in 0 ..< p {a[r * p + j] -= f * a[c * p + j]; b[r * p + j] -= f * b[c * p + j]}
		}
	}
	return true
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
	for {
		for i in 0 ..< p {
			s := 0.0
			for k in 0 ..< p {s += b[i * p + k] * m.y[h[k]]}
			beta[i] = s
		}
		for j in 0 ..< n {
			row := m.rows[j * p:][:p]
			s, mag := 0.0, abs(m.y[j])
			for v, i in row {t := v * beta[i]; s += t; mag += abs(t)}
			if inb[j] {r[j] = 0; continue}
			r[j] = m.y[j] - s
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
					if best < 0 || h[k] < h[best] {best, best_s, best_g = k, s, g}
				} else if best < 0 || g < best_g {best, best_s, best_g = k, s, g}
			}
		}
		if best < 0 {
			if since == 0 {break}
			// confirm with a fresh inverse
			_rq_invert(m, h, b) or_return
			since = 0
			continue
		}
		if fit.iterations >= max_iter {break}
		fit.iterations += 1
		k, s := best, f64(best_s)
		// breakpoints along the edge beta + t s b_k: r_j(t) = r_j - t a_j
		clear(&bp)
		for j in 0 ..< n {
			if inb[j] {continue}
			row := m.rows[j * p:][:p]
			a := 0.0
			for v, i in row {a += v * b[i * p + k]}
			a *= s
			if a == 0 {continue}
			if abs(r[j]) <= zt[j] {
				if (lab[j] > 0) == (a > 0) {append(&bp, _Rq_Break{0, j, abs(a), false})}
			} else if (r[j] > 0) == (a > 0) {
				append(&bp, _Rq_Break{r[j] / a, j, abs(a), true})
			}
		}
		slice.sort_by(bp[:], proc(x, y: _Rq_Break) -> bool {
			return x.t < y.t || x.t == y.t && x.j < y.j
		})
		g := best_g
		stop := -1
		for e, q in bp {
			g += e.a
			if g >= 0 {stop = q; break}
		}
		if stop < 0 {return {}, false} 	// unbounded: only by rounding
		for q in 0 ..< stop {j := bp[q].j; lab[j] = -lab[j]}
		jin := bp[stop].j
		out := h[k]
		inb[out] = false
		lab[out] = i8(-best_s)
		inb[jin] = true
		h[k] = jin
		bland = bp[stop].t == 0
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
		if since >= 32 {
			_rq_invert(m, h, b) or_return
			since = 0
		}
	}
	// iterative refinement of X_h beta = y_h (X_h is ill-conditioned for
	// data far from 0, near 1e6 say)
	for _ in 0 ..< 2 {
		for k in 0 ..< p {u[k] = _rq_resid2(m.rows[h[k] * p:][:p], beta, m.y[h[k]])}
		for i in 0 ..< p {
			s := 0.0
			for k in 0 ..< p {s += b[i * p + k] * u[k]}
			beta[i] += s
		}
	}
	fit.beta = beta
	fit.basis = h
	fit.unique = unique
	return fit, true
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
			for v, j in row {d += v * (hi.beta[j] - lo.beta[j])}
			f[i] = max(0, 2 * h / (d - EPS_R))
		}
		return _rq_sandwich(m, f, tau), bw, sparsity
	case .Ker:
		for tau - h < 0 || tau + h > 1 {h /= 2}
		s := slice.clone(r, ta)
		slice.sort(s)
		_, v := _mean_var(r)
		iqr := (_quantile_sorted(s, 0.75) - _quantile_sorted(s, 0.25)) / 1.34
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
