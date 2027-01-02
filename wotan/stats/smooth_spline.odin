package stats

import w "../core"
import la "../linalg"
import "core:math"

// Cubic smoothing splines as R's smooth.spline: the cubic B-spline s that
// minimises sum w_i (y_i - s(x_i))² + λ ∫ s''(t)² dt on x scaled to [0, 1],
// with λ given directly, given through spar, or chosen by generalized or
// ordinary cross-validation or to match a target number of degrees of
// freedom. A port of R's sbart.c / sslvrg.f (banded Cholesky, leverages from
// the band of the inverse, Brent's search over spar).

Smooth_Spline_Criterion :: enum {
	GCV, // generalized cross-validation (R's default, cv = FALSE)
	CV, // ordinary leave-one-out cross-validation (cv = TRUE)
	None, // no leverages and no criterion (cv = NA): needs spar or lambda
}

Smooth_Spline_Options :: struct {
	weights:        []f64, // prior weights >= 0 (nil = all 1)
	df:             f64, // > 1: choose spar so that the trace of the smoother is df
	spar:           Maybe(f64), // smoothing parameter: λ = r 256^(3 spar - 1), r = tr(XᵀWX) / tr(Ω)
	lambda:         Maybe(f64), // λ itself (not with spar)
	criterion:      Smooth_Spline_Criterion, // what the spar search minimises (without df)
	all_knots:      bool, // a knot at every distinct x
	nknots:         int, // number of interior knots, at least 4, or 2 with lambda, as spar's r needs 4 (0 = R's .nknots.smspl)
	df_offset:      f64, // GCV: added to the degrees of freedom
	penalty:        f64, // GCV: multiplies the degrees of freedom (0 = 1)
	tol:            f64, // x values closer than tol are merged (0 = 1e-6 IQR(x))
	spar_range:     [2]f64, // where spar is searched ({0, 0} = {-1.5, 1.5})
	spar_tol:       f64, // absolute tolerance of the search (0 = 1e-4)
	spar_eps:       f64, // relative tolerance of the search (0 = 2e-8)
	max_iterations: int, // of the search (0 = 500)
}

Smooth_Spline_Result :: struct {
	x:          []f64, // the distinct x values (within tol), increasing
	y:          []f64, // the smooth at x
	w:          []f64, // summed weights at each distinct x
	yin:        []f64, // weighted mean response at each distinct x
	lev:        []f64, // leverages at each distinct x (nil with criterion None)
	fitted:     []f64, // the smooth at each input point, in input order
	residuals:  []f64, // y - fitted, in input order
	group:      []int, // group[i] = index in x of input point i
	n:          int, // number of input points
	df:         f64, // equivalent degrees of freedom: the sum of the leverages (NaN with None)
	spar:       f64, // NaN when lambda was given
	lambda:     f64,
	ratio:      f64, // tr(XᵀWX) / tr(Ω) (NaN when lambda was given)
	crit:       f64, // the criterion of the fit: GCV, CV, or 3 + (df target - df)² (R's crit)
	cv_crit:    f64, // GCV or leave-one-out CV score on the input points (NaN with None)
	pen_crit:   f64, // sum w (yin - y)²
	tol:        f64,
	criterion:  Smooth_Spline_Criterion,
	df_matched: bool, // spar was chosen to match options.df
	iterations: int, // of the spar search (0 when spar or lambda was given)
	flat:       bool, // the search ran into a λ too large to factor: y is mean(y), df 1 (R warns)
	no_weights: bool,
	knots:      []f64, // knot sequence on the [0, 1] scale (len(coef) + 4)
	coef:       []f64, // B-spline coefficients
	min, range: f64, // x scaled as (x - min) / range
}

// R's smooth.spline(x, y, w, df, spar, lambda, cv, all.knots, nknots,
// df.offset, penalty, control.spar, tol). Needs four distinct x values.
smooth_spline :: proc(
	x, y: []f64,
	options := Smooth_Spline_Options{},
	allocator := context.allocator,
) -> (
	res: Smooth_Spline_Result,
	ok: bool,
) {
	n := len(x)
	if n == 0 || len(y) != n {return}
	for i in 0 ..< n {if !_finite(x[i]) || !_finite(y[i]) {return}}
	o := options
	_, has_spar := o.spar.?
	_, has_lambda := o.lambda.?
	if has_spar && has_lambda {return}
	if has_spar && !_finite(o.spar.?) {return}
	if has_lambda && !(o.lambda.? >= 0 && _finite(o.lambda.?)) {return}
	if o.weights != nil {
		if len(o.weights) != n {return}
		any_pos := false
		for v in o.weights {
			if !(v >= 0) || math.is_inf(v) {return}
			if v > 0 {any_pos = true}
		}
		if !any_pos {return}
	}
	if o.df != 0 && (o.criterion == .None || !(o.df > 1)) {return}
	if o.criterion == .None && !has_spar && !has_lambda {return}
	if o.nknots < 0 ||
	   (o.nknots != 0 && o.nknots < (2 if has_lambda else 4) && !o.all_knots) ||
	   o.df_offset < 0 ||
	   o.penalty < 0 ||
	   o.spar_tol < 0 ||
	   o.spar_eps < 0 ||
	   o.max_iterations < 0 {return}
	if !_finite(o.df_offset) || !_finite(o.penalty) || !_finite(o.tol) || !_finite(o.df) {return}
	penalty := o.penalty if o.penalty != 0 else 1
	lspar, uspar := o.spar_range[0], o.spar_range[1]
	if lspar == 0 && uspar == 0 {lspar, uspar = -1.5, 1.5}
	if !_finite(lspar) || !_finite(uspar) || !(lspar < uspar) {return}
	stol := o.spar_tol if o.spar_tol != 0 else 1e-4
	seps := o.spar_eps if o.spar_eps != 0 else 2e-8
	maxit := o.max_iterations if o.max_iterations != 0 else 500

	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	// weights scaled so that they sum to the number of positive ones
	wt := make([]f64, n, ta)
	if o.weights == nil {
		for &v in wt {v = 1}
	} else {
		sw, npos := 0.0, 0
		for v in o.weights {sw += v; if v > 0 {npos += 1}}
		for v, i in o.weights {wt[i] = v * f64(npos) / sw}
	}

	// x values within tol of each other are one point (R rounds (x - mean) / tol)
	order := make([]int, n, ta)
	for i in 0 ..< n {order[i] = i}
	_lowess_order(x, order)
	tol := o.tol
	if tol == 0 {
		xs := make([]f64, n, ta)
		for oi, i in order {xs[i] = x[oi]}
		tol = 1e-6 * (quantile_sorted(xs, 0.75) - quantile_sorted(xs, 0.25))
	}
	if !(tol > 0) || math.is_inf(tol) {return}
	xm := 0.0
	for v in x {xm += v}
	xm /= f64(n)
	{
		t := 0.0
		for v in x {t += v - xm}
		xm += t / f64(n)
	}
	group := make([]int, n, allocator)
	nx := 0
	prev := 0.0
	first := make([dynamic]int, 0, n, ta) // input index of the first point of each group
	for oi, k in order {
		r := _round_even((x[oi] - xm) / tol)
		if k == 0 || prev < r {append(&first, oi); nx += 1}
		prev = r
		group[oi] = nx - 1
	}
	if nx <= 3 {delete(group, allocator); return}

	ux := make([]f64, nx, allocator)
	for g in 0 ..< nx {ux[g] = x[first[g]]}
	wbar := make([]f64, nx, allocator)
	ybar := make([]f64, nx, allocator)
	yssw := 0.0
	{
		swy := make([]f64, nx, ta)
		swy2 := make([]f64, nx, ta)
		for i in 0 ..< n {
			g := group[i]
			if o.weights == nil && nx < n {
				wbar[g] += 1
				swy[g] += y[i]
				swy2[g] += y[i] * y[i]
			} else {
				wbar[g] += wt[i]
				swy[g] += wt[i] * y[i]
				swy2[g] += wt[i] * (y[i] * y[i])
			}
		}
		for g in 0 ..< nx {
			ybar[g] = swy[g] / (wbar[g] if wbar[g] > 0 else 1)
			yssw += swy2[g] - wbar[g] * (ybar[g] * ybar[g])
		}
	}

	r_ux := ux[nx - 1] - ux[0]
	xbar := make([]f64, nx, ta)
	for g in 0 ..< nx {xbar[g] = (ux[g] - ux[0]) / r_ux}
	nknots := nx
	if !o.all_knots {
		nknots = o.nknots if o.nknots > 0 else smooth_spline_nknots(nx)
		if nknots >
		   nx {delete(group, allocator); delete(ux, allocator); delete(wbar, allocator); delete(ybar, allocator); return}
	}
	nk := nknots + 2
	knots := make([]f64, nk + 4, allocator)
	for i in 0 ..< 3 {knots[i] = xbar[0]; knots[nk + 1 + i] = xbar[nx - 1]}
	for i in 0 ..< nknots {
		idx := i
		if !o.all_knots {idx = int(_seq_int(1, f64(nx), i, nknots)) - 1}
		knots[3 + i] = xbar[idx]
	}

	icrit := 0
	switch o.criterion {
	case .GCV:
		icrit = 1
	case .CV:
		icrit = 2
	case .None:
		icrit = 0
	}
	dofoff := o.df_offset
	if o.df != 0 {
		if o.df >
		   f64(
			   nx,
		   ) {delete(group, allocator); delete(ux, allocator); delete(wbar, allocator); delete(ybar, allocator); delete(knots, allocator); return}
		icrit = 3
		dofoff = o.df
	}

	sb := _Sbart {
		penalt = penalty,
		dofoff = dofoff,
		icrit  = icrit,
		n      = nx,
		nk     = nk,
		x      = xbar,
		y      = ybar,
		knots  = knots,
	}
	sb.ws = make([]f64, nx, ta)
	for g in 0 ..< nx {sb.ws[g] = math.sqrt(wbar[g]) if wbar[g] > 0 else wbar[g]}
	sb.ssw = yssw
	coef := make([]f64, nk, allocator)
	sz := make([]f64, nx, allocator)
	lev := make([]f64, nx, allocator)
	sb.coef, sb.sz, sb.lev = coef, sz, lev
	_sbart_setup(&sb, has_lambda)

	spar := 0.0
	iterations := 0
	if has_lambda {
		spar = o.lambda.?
		_sbart_eval(&sb, spar)
	} else if has_spar {
		spar = o.spar.?
		_sbart_eval(&sb, spar)
	} else {
		spar, iterations = _sbart_search(&sb, lspar, uspar, stol, seps, maxit)
	}

	res = Smooth_Spline_Result {
		x          = ux,
		y          = sz,
		w          = wbar,
		yin        = ybar,
		group      = group,
		n          = n,
		tol        = tol,
		criterion  = o.criterion,
		df_matched = o.df != 0,
		iterations = iterations,
		no_weights = o.weights == nil,
		knots      = knots,
		coef       = coef,
		min        = ux[0],
		range      = r_ux,
		lambda     = sb.lambda,
		crit       = sb.crit,
		spar       = math.nan_f64() if has_lambda else spar,
		ratio      = math.nan_f64() if has_lambda else sb.ratio,
	}
	df := 0.0
	if o.criterion == .None {
		delete(lev, allocator)
		df = math.nan_f64()
	} else {
		res.lev = lev
		for v in lev {df += v}
	}
	if sb.ier > 0 {
		// R: an error for a λ too small (or a λ given), else a flat fit
		if has_lambda || spar < 0.5 {
			smooth_spline_destroy(&res, allocator)
			return {}, false
		}
		my := 0.0
		for v in y {my += v}
		my /= f64(n)
		for &v in sz {v = my}
		for &v in coef {v = my}
		df = 1
		res.flat = true
	}
	res.df = df
	res.fitted = make([]f64, n, allocator)
	res.residuals = make([]f64, n, allocator)
	for i in 0 ..< n {
		res.fitted[i] = sz[group[i]]
		res.residuals[i] = y[i] - res.fitted[i]
	}
	pen := 0.0
	for g in 0 ..< nx {pen += wbar[g] * ((ybar[g] - sz[g]) * (ybar[g] - sz[g]))}
	res.pen_crit = pen
	res.cv_crit = math.nan_f64()
	if o.criterion != .None {
		s, sw := 0.0, 0.0
		for i in 0 ..< n {
			r := res.residuals[i]
			if o.criterion == .CV {
				g := group[i]
				ww := wbar[g] if wbar[g] != 0 else 1
				r /= 1 - (lev[g] * wt[i]) / ww
			}
			s += wt[i] * (r * r)
			sw += wt[i]
		}
		if o.criterion == .CV {
			res.cv_crit = s / sw
		} else {
			d := 1 - (o.df_offset + penalty * df) / f64(n)
			res.cv_crit = (s / sw) / (d * d)
		}
	}
	return res, true
}

// smooth_spline on two columns of a data frame (rows with a missing value
// dropped)
smooth_spline_from_df :: proc(
	df: ^w.DataFrame,
	x_col, y_col: string,
	options := Smooth_Spline_Options{},
	weights := "",
	allocator := context.allocator,
) -> (
	res: Smooth_Spline_Result,
	ok: bool,
) {
	y, cols, _, wv, _ := _regression_frame(df, y_col, []string{x_col}, weights) or_return
	if len(cols) != 1 {return}
	o := options
	if weights != "" {o.weights = wv}
	return smooth_spline(cols[0], y, o, allocator)
}

smooth_spline_destroy :: proc(r: ^Smooth_Spline_Result, allocator := context.allocator) {
	delete(r.x, allocator)
	delete(r.y, allocator)
	delete(r.w, allocator)
	delete(r.yin, allocator)
	delete(r.lev, allocator)
	delete(r.fitted, allocator)
	delete(r.residuals, allocator)
	delete(r.group, allocator)
	delete(r.knots, allocator)
	delete(r.coef, allocator)
	r^ = {}
}

// The smooth or its deriv-th derivative at x (R's predict.smooth.spline):
// linear beyond the range of the data for deriv 0, the end slope for
// deriv 1, 0 for higher derivatives there.
smooth_spline_predict :: proc(
	r: ^Smooth_Spline_Result,
	x: []f64,
	deriv := 0,
	allocator := context.allocator,
) -> (
	out: []f64,
	ok: bool,
) {
	if deriv < 0 || r.coef == nil {return}
	out = make([]f64, len(x), allocator)
	end_val, end_slope: [2]f64
	if deriv <= 1 {
		// R: predict(fit, range, 1) * range
		for e in 0 ..< 2 {
			end_val[e] = _ss_bvalue(r.knots, r.coef, f64(e), 0)
			end_slope[e] = _ss_bvalue(r.knots, r.coef, f64(e), 1) / r.range * r.range
		}
	}
	scale := _pow_di(r.range, deriv)
	for v, i in x {
		xs := (v - r.min) / r.range
		y: f64
		if math.is_nan(xs) {
			y = math.nan_f64()
		} else if xs < 0 || xs > 1 {
			e := 0 if xs < 0 else 1
			switch deriv {
			case 0:
				y = end_val[e] + end_slope[e] * (xs - f64(e))
			case 1:
				y = end_slope[e]
			case:
				y = 0
			}
		} else {
			y = _ss_bvalue(r.knots, r.coef, xs, deriv)
		}
		if deriv > 0 {y /= scale}
		out[i] = y
	}
	return out, true
}

// R's .nknots.smspl(n): the number of interior knots for n distinct x values
smooth_spline_nknots :: proc(n: int) -> int {
	if n < 50 {return n}
	a1, a2, a3, a4 := math.log2(50.0), math.log2(100.0), math.log2(140.0), math.log2(200.0)
	fn := f64(n)
	v: f64
	if n < 200 {
		v = math.pow(2, a1 + (a2 - a1) * (fn - 50) / 150)
	} else if n < 800 {
		v = math.pow(2, a2 + (a3 - a2) * (fn - 200) / 600)
	} else if n < 3200 {
		v = math.pow(2, a3 + (a4 - a3) * (fn - 800) / 2400)
	} else {
		v = 200 + math.pow(fn - 3200, 0.2)
	}
	return int(v)
}

// ---------------------------------------------------------------------------
// internals: sbart.c / sslvrg.f / sgram.f / stxwx.f
// ---------------------------------------------------------------------------

@(private)
_Sbart :: struct {
	penalt, dofoff, ssw:     f64,
	icrit, n, nk, ier:       int,
	x, y, ws, knots:         []f64,
	coef, sz, lev:           []f64,
	xwy, hs0, hs1, hs2, hs3: []f64,
	sg0, sg1, sg2, sg3:      []f64,
	abd, sig:                []f64, // band of X'WX + λΩ (then R) and of its inverse, 4 x nk
	ratio, lambda, crit:     f64,
	spar_is_lambda:          bool,
}

// x^n by binary powering (R's R_pow_di)
@(private)
_pow_di :: proc(x: f64, n: int) -> f64 {
	xn, xx, k := 1.0, x, n
	for {
		if k & 1 != 0 {xn *= xx}
		k >>= 1
		if k == 0 {break}
		xx *= xx
	}
	return xn
}

// R's round(): halves to even
@(private)
_round_even :: proc(v: f64) -> f64 {
	r := math.round(v)
	if abs(v - math.trunc(v)) == 0.5 {r = 2 * math.round(v / 2)}
	return r
}

// the 0-based i-th of R's seq.int(from, to, length.out = n)
@(private)
_seq_int :: proc(from, to: f64, i, n: int) -> f64 {
	if i == 0 {return from}
	if i == n - 1 {return to}
	by := (to - from) / f64(n - 1)
	return from + f64(i) * by if i < n / 2 else to - f64(n - 1 - i) * by
}

// Gram matrix Ω, XᵀWX, XᵀWy and the ratio of their traces
@(private)
_sbart_setup :: proc(s: ^_Sbart, spar_is_lambda: bool) {
	ta := context.temp_allocator
	nk := s.nk
	s.xwy = make([]f64, nk, ta)
	s.hs0 = make([]f64, nk, ta)
	s.hs1 = make([]f64, nk, ta)
	s.hs2 = make([]f64, nk, ta)
	s.hs3 = make([]f64, nk, ta)
	s.sg0 = make([]f64, nk, ta)
	s.sg1 = make([]f64, nk, ta)
	s.sg2 = make([]f64, nk, ta)
	s.sg3 = make([]f64, nk, ta)
	s.abd = make([]f64, 4 * nk, ta)
	s.sig = make([]f64, 4 * nk, ta)
	_sgram(s)
	_stxwx(s)
	s.spar_is_lambda = spar_is_lambda
	s.ratio = 1
	if !spar_is_lambda {
		t1, t2 := 0.0, 0.0
		for i in 2 ..< nk - 3 {t1 += s.hs0[i]; t2 += s.sg0[i]}
		s.ratio = t1 / t2
	}
}

// sgram.f: Ω[i][j] = ∫ B_i'' B_j'' with B'' linear on each knot interval
// (R's quadrature, including its 0.3330 for 1/3)
@(private)
_sgram :: proc(s: ^_Sbart) {
	tb := s.knots
	sp: _Spl
	_spl_init(&sp, tb, 4)
	yw1, yw2: [4]f64
	for i in 0 ..< s.nk {
		wpt := tb[i + 1] - tb[i]
		if !(wpt > 0) {continue}
		// interval i: B-splines i-3 .. i
		for ii in 0 ..< 4 {
			yw1[ii] = _ss_piece_deriv(&sp, i + 1, ii, tb[i], 2)
			yw2[ii] = _ss_piece_deriv(&sp, i + 1, ii, tb[i + 1], 2) - yw1[ii]
		}
		term :: #force_inline proc(wpt: f64, yw1, yw2: [4]f64, ii, jj: int) -> f64 {
			cross := (yw2[ii] * yw1[jj] + yw2[jj] * yw1[ii]) * 0.5
			return wpt * (yw1[ii] * yw1[jj] + cross + yw2[ii] * yw2[jj] * 0.3330)
		}
		base := i - 3
		for ii in 0 ..< 4 {
			s.sg0[base + ii] += term(wpt, yw1, yw2, ii, ii)
			if ii + 1 < 4 {s.sg1[base + ii] += term(wpt, yw1, yw2, ii, ii + 1)}
			if ii + 2 < 4 {s.sg2[base + ii] += term(wpt, yw1, yw2, ii, ii + 2)}
			if ii + 3 < 4 {s.sg3[base + ii] += term(wpt, yw1, yw2, ii, ii + 3)}
		}
	}
}

// the der-th derivative at x of the polynomial piece of B-spline ii (0..3)
// on the interval that ends at knot curs
@(private)
_ss_piece_deriv :: proc(sp: ^_Spl, curs, ii: int, x: f64, der: int) -> f64 {
	sp.curs = curs
	sp.boundary = false
	for j in 0 ..< 4 {sp.a[j] = 0}
	sp.a[ii] = 1
	return _spl_evaluate(sp, x, der)
}

// stxwx.f: XᵀW²y and the bands of XᵀW²X (ws are the square roots of the weights)
@(private)
_stxwx :: proc(s: ^_Sbart) {
	sp: _Spl
	_spl_init(&sp, s.knots, 4)
	v: [4]f64
	for i in 0 ..< s.n {
		curs := _spl_cursor(&sp, s.x[i])
		_spl_basis_funcs(&sp, s.x[i], v[:])
		j := curs - 4
		w2 := s.ws[i] * s.ws[i]
		s.xwy[j] += w2 * s.y[i] * v[0]
		s.hs0[j] += w2 * (v[0] * v[0])
		s.hs1[j] += w2 * v[0] * v[1]
		s.hs2[j] += w2 * v[0] * v[2]
		s.hs3[j] += w2 * v[0] * v[3]
		s.xwy[j + 1] += w2 * s.y[i] * v[1]
		s.hs0[j + 1] += w2 * (v[1] * v[1])
		s.hs1[j + 1] += w2 * v[1] * v[2]
		s.hs2[j + 1] += w2 * v[1] * v[3]
		s.xwy[j + 2] += w2 * s.y[i] * v[2]
		s.hs0[j + 2] += w2 * (v[2] * v[2])
		s.hs1[j + 2] += w2 * v[2] * v[3]
		s.xwy[j + 3] += w2 * s.y[i] * v[3]
		s.hs0[j + 3] += w2 * (v[3] * v[3])
	}
}

// sbart.c SSPLINE_COMP: the fit for spar (or λ) and its criterion
@(private)
_sbart_eval :: proc(s: ^_Sbart, spar: f64) {
	s.lambda = spar if s.spar_is_lambda else s.ratio * math.pow(16.0, spar * 6 - 2)
	_sslvrg(s)
}

// sslvrg.f
@(private)
_sslvrg :: proc(s: ^_Sbart) {
	nk, lambda := s.nk, s.lambda
	abd := s.abd
	for i in 0 ..< nk {
		s.coef[i] = s.xwy[i]
		abd[i * 4 + 3] = s.hs0[i] + lambda * s.sg0[i]
	}
	for i in 0 ..< nk - 1 {abd[(i + 1) * 4 + 2] = s.hs1[i] + lambda * s.sg1[i]}
	for i in 0 ..< nk - 2 {abd[(i + 2) * 4 + 1] = s.hs2[i] + lambda * s.sg2[i]}
	for i in 0 ..< nk - 3 {abd[(i + 3) * 4 + 0] = s.hs3[i] + lambda * s.sg3[i]}
	if !la.band_chol_factor(abd, nk, 3) {
		s.ier = 1
		return
	}
	la.band_chol_solve(abd, nk, 3, s.coef)
	for i in 0 ..< s.n {s.sz[i] = _ss_bvalue(s.knots, s.coef, s.x[i], 0)}
	if s.icrit < 1 {return}

	la.band_chol_inverse_band(abd, nk, 3, s.sig)
	sig := s.sig
	S :: #force_inline proc(sig: []f64, a, b: int) -> f64 {return sig[b * 4 + 3 + a - b]}
	sp: _Spl
	_spl_init(&sp, s.knots, 4)
	b: [4]f64
	right := s.knots[nk]
	for i in 0 ..< s.n {
		xv := s.x[i]
		if xv >= right {xv = right - 1e-11} 	// R evaluates the last point just inside
		curs := _spl_cursor(&sp, xv)
		_spl_basis_funcs(&sp, xv, b[:])
		j := curs - 4
		b0, b1, b2, b3 := b[0], b[1], b[2], b[3]
		s.lev[i] =
			(S(sig, j, j) * (b0 * b0) +
				2 * S(sig, j, j + 1) * b0 * b1 +
				2 * S(sig, j, j + 2) * b0 * b2 +
				2 * S(sig, j, j + 3) * b0 * b3 +
				S(sig, j + 1, j + 1) * (b1 * b1) +
				2 * S(sig, j + 1, j + 2) * b1 * b2 +
				2 * S(sig, j + 1, j + 3) * b1 * b3 +
				S(sig, j + 2, j + 2) * (b2 * b2) +
				2 * S(sig, j + 2, j + 3) * b2 * b3 +
				S(sig, j + 3, j + 3) * (b3 * b3)) *
			(s.ws[i] * s.ws[i])
	}
	df := 0.0
	switch s.icrit {
	case 1:
		rss, sumw := s.ssw, 0.0
		for i in 0 ..< s.n {
			r := (s.y[i] - s.sz[i]) * s.ws[i]
			rss += r * r
			df += s.lev[i]
			sumw += s.ws[i] * s.ws[i]
		}
		d := 1 - (s.dofoff + s.penalt * df) / sumw
		s.crit = (rss / sumw) / (d * d)
	case 2:
		c := 0.0
		for i in 0 ..< s.n {
			r := ((s.y[i] - s.sz[i]) * s.ws[i]) / (1 - s.lev[i])
			c += r * r
		}
		s.crit = c / f64(s.n)
	case:
		for i in 0 ..< s.n {df += s.lev[i]}
		s.crit = 3 + (s.dofoff - df) * (s.dofoff - df)
	}
}

// sbart.c: Brent's minimisation of the criterion over spar in [a, b], as R
// (the fit left in s is the last one evaluated)
@(private)
_sbart_search :: proc(s: ^_Sbart, ax, bx, tol, eps: f64, maxit: int) -> (spar: f64, iter: int) {
	BIG :: 1e100
	C_GOLD :: 0.381966011250105151795413165634
	fsign :: #force_inline proc(x, y: f64) -> f64 {return abs(x) if y >= 0 else -abs(x)}
	a, b := ax, bx
	v := a + C_GOLD * (b - a)
	w_, x := v, v
	d, e, u := 0.0, 0.0, 0.0
	_sbart_eval(s, x)
	fx := s.crit
	fv, fw := fx, fx
	for s.ier == 0 {
		xm := (a + b) * 0.5
		tol1 := eps * abs(x) + tol / 3
		tol2 := tol1 * 2
		iter += 1
		if abs(x - xm) <= tol2 - (b - a) * 0.5 || iter > maxit {break}
		golden := true
		if !(abs(e) <= tol1 || fx >= BIG || fv >= BIG || fw >= BIG) {
			r := (x - w_) * (fx - fv)
			q := (x - v) * (fx - fw)
			p := (x - v) * q - (x - w_) * r
			q = (q - r) * 2
			if q > 0 {p = -p}
			q = abs(q)
			r = e
			e = d
			if !(abs(p) >= abs(0.5 * q * r) || q == 0) && !(p <= q * (a - x) || p >= q * (b - x)) {
				d = p / q
				u = x + d
				if u - a < tol2 || b - u < tol2 {d = fsign(tol1, xm - x)}
				golden = false
			}
		}
		if golden {
			e = a - x if x >= xm else b - x
			d = C_GOLD * e
		}
		u = x + (d if abs(d) >= tol1 else fsign(tol1, d))
		_sbart_eval(s, u)
		fu := s.crit
		if !_finite(fu) {fu = 2 * BIG}
		if fu <= fx {
			if u >= x {a = x} else {b = x}
			v, fv = w_, fw
			w_, fw = x, fx
			x, fx = u, fu
		} else {
			if u < x {a = u} else {b = u}
			if fu <= fw || w_ == x {
				v, fv = w_, fw
				w_, fw = u, fu
			} else if fu <= fv || v == x || v == w_ {
				v, fv = u, fu
			}
		}
	}
	s.crit = fx
	return x, iter
}

// bvalue.f: the deriv-th derivative at x in [0, 1] of the cubic spline
// (right-continuous, the last interval closed)
@(private)
_ss_bvalue :: proc(knots, coef: []f64, x: f64, deriv: int) -> f64 {
	if deriv >= 4 {return 0}
	sp: _Spl
	_spl_init(&sp, knots, 4)
	curs := _spl_cursor(&sp, x)
	if curs < 4 || curs > len(coef) {return math.nan_f64()}
	sp.boundary = false
	for k in 0 ..< 4 {sp.a[k] = coef[curs - 4 + k]}
	return _spl_evaluate(&sp, x, deriv)
}
