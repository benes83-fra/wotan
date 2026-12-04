package stats

import w "../core"
import la "../linalg"
import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:slice"

// Robust linear regression by M-estimation (statsmodels' RLM, R's
// MASS::rlm with method "M"). The estimate solves
// sum psi((y_i - x_i beta) / s) x_i = 0 together with the scale equation for
// s. Both packages iterate reweighted least squares from the least-squares
// fit and stop early (statsmodels at a 1e-8 change of the deviance, MASS at
// 1e-4 of the residuals); here the same iteration is followed by Newton
// steps on the joint equations, so the result is their exact solution.

// The psi function.
Rlm_Norm :: enum {
	Huber, // psi(u) = max(-k, min(k, u)), k = 1.345
	Tukey_Bisquare, // u (1 - (u/c)²)² for |u| < c, c = 4.685; redescending
	Hampel, // three-part redescending, a = 2, b = 4, c = 8
	Andrew_Wave, // sin(u/a) for |u| <= a pi, a = 1.339; redescending
}

// The scale equation.
Rlm_Scale :: enum {
	Mad, // s = median |r| / Phi^-1(3/4) (statsmodels' scale_est = "mad")
	Mad_Mass, // s = median |r| / 0.6745 (MASS's scale.est = "MAD")
	Huber_Proposal2, // s² = sum min(r², (k s)²) / ((n - p) gamma(k)) (MASS "Huber", statsmodels HuberScale)
}

// The covariance of the coefficients.
Rlm_Cov :: enum {
	H1, // statsmodels' default: K² S / m² (XᵀX)⁻¹
	H2, // K S / m W⁻¹, W = sum psi'(u_i) x_i x_iᵀ
	H3, // S / K W⁻¹ XᵀX W⁻¹
	Mass_XtX, // summary.rlm's default: as H1 with var(psi') over n - 1
	Mass_XtWX, // summary.rlm(method = "XtWX"): (XᵀWX / mean(w))⁻¹ in place of (XᵀX)⁻¹
}

// Options of rlm and rlm_from_df. The zero value is statsmodels'
// RLM(...).fit(): Huber's psi with k = 1.345, the MAD scale, H1 covariance.
Rlm_Options :: struct {
	norm:         Rlm_Norm,
	tuning:       [3]f64, // Huber k, bisquare c, Andrew a, or Hampel a, b, c (zeros: the defaults above)
	scale:        Rlm_Scale,
	scale_k:      f64, // k of Huber_Proposal2 (0 = 1.345, MASS's k2; statsmodels' HuberScale uses 2.5)
	cov:          Rlm_Cov,
	weights:      []f64, // inverse-variance weights as MASS's wt.method = "inv.var" (nil = none)
	no_intercept: bool,
	confidence:   f64, // level of the intervals (0 = 0.95)
	max_iter:     int, // reweighting iterations before the Newton steps (0 = 1000)
}

Rlm_Result :: struct {
	norm:       Rlm_Norm,
	scale_est:  Rlm_Scale,
	cov_type:   Rlm_Cov,
	intercept:  bool,
	names:      []string, // "Intercept" first, then the predictors
	params:     []f64,
	std_errors: []f64,
	statistics: []f64, // params / std_errors, compared with the standard normal (as statsmodels)
	p_values:   []f64, // two-sided
	ci_low:     []f64,
	ci_high:    []f64,
	cov:        []f64, // p x p row-major
	fitted:     []f64,
	residuals:  []f64, // y - fitted
	weights:    []f64, // the final weights psi(u) / u of the observations, u = residual / scale
	scale:      f64,
	n:          int,
	df_resid:   f64, // n - parameters
	iterations: int, // reweighting iterations
	converged:  bool,
}

// Fits y on the columns x[j] (one slice per predictor, all of length
// len(y)) named names[j]. Returns ok = false for invalid input: lengths
// that differ, non-finite values, negative or non-finite weights, invalid
// tuning constants, collinear columns, no more observations than
// parameters. With a redescending psi the solution need not be unique; as
// in statsmodels and MASS it is the one reached from least squares. A
// perfect fit of more than half the data gives scale 0 (converged, NaN
// standard errors).
//
//     res, _ := stats.rlm(loss, {air, water, acid}, {"air", "water", "acid"})
//     defer stats.rlm_destroy(&res)
rlm :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	options := Rlm_Options{},
	allocator := context.allocator,
) -> (
	res: Rlm_Result,
	ok: bool,
) {
	n := len(y)
	if len(names) != len(x) || !_all_finite(y) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	o := options
	wts := o.weights
	if wts != nil {
		if len(wts) != n {return {}, false}
		for v in wts {if !(v >= 0) || math.is_inf(v) {return {}, false}}
	}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	t := _rlm_tuning(o.norm, o.tuning) or_return
	k2 := o.scale_k if o.scale_k != 0 else 1.345
	if !(k2 > 0) || math.is_inf(k2) {return {}, false}
	max_iter := o.max_iter if o.max_iter > 0 else 1000
	icpt := !o.no_intercept
	k0 := 1 if icpt else 0
	p := len(x) + k0
	if p == 0 || n <= p {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	// the fit runs in centred coordinates, sqrt(w) (x_j - c_j), which keep
	// the reweighted least squares well conditioned for data far from 0
	m: _Rlm
	m.n, m.p, m.norm, m.t, m.scale, m.k2 = n, p, o.norm, t, o.scale, k2
	sw: []f64
	if wts != nil {
		sw = make([]f64, n, ta)
		for v, i in wts {sw[i] = math.sqrt(v)}
	}
	m.cols, m.shift = _centred_design(x, sw, icpt, n)
	m.y = make([]f64, n, ta)
	for i in 0 ..< n {m.y[i] = math.sqrt(wts[i]) * y[i] if wts != nil else y[i]}
	switch o.scale {
	case .Mad:
		m.mad_c = normal_ppf(STANDARD_NORMAL, 0.75)
	case .Mad_Mass:
		m.mad_c = 0.6745
	case .Huber_Proposal2:
		th := 2 * normal_cdf(STANDARD_NORMAL, k2) - 1
		m.gamma = th + k2 * k2 * (1 - th) - 2 * k2 * normal_pdf(STANDARD_NORMAL, k2)
	}

	beta, lo, s, iters, conv := _rlm_fit(&m, max_iter) or_return
	r := make([]f64, n, ta)
	_rlm_resid(&m, beta, lo, r)

	// covariance (in the centred coordinates, then mapped back)
	ct := _rlm_cov(&m, r, s, o.cov)
	cov := _uncentre_cov(ct, m.shift)

	res.norm, res.scale_est, res.cov_type, res.intercept = o.norm, o.scale, o.cov, icpt
	res.n, res.df_resid, res.scale = n, f64(n - p), s
	res.iterations, res.converged = iters, conv
	res.names = make([]string, p, allocator)
	if icpt {res.names[0] = fmt.aprint("Intercept", allocator = allocator)}
	for nm, j in names {res.names[j + k0] = fmt.aprint(nm, allocator = allocator)}
	res.params = make([]f64, p, allocator)
	for j in 0 ..< p {res.params[j] = beta[j] + lo[j]}
	if icpt {
		b0 := _Sum{beta[0], lo[0]}
		for j in 1 ..< p {_sum_add(&b0, -m.shift[j] * beta[j]); _sum_add(&b0, -m.shift[j] * lo[j])}
		res.params[0] = _sum(b0)
	}
	res.cov = slice.clone(cov, allocator)
	res.std_errors = make([]f64, p, allocator)
	res.statistics = make([]f64, p, allocator)
	res.p_values = make([]f64, p, allocator)
	res.ci_low = make([]f64, p, allocator)
	res.ci_high = make([]f64, p, allocator)
	crit := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< p {
		se := math.sqrt(cov[j * p + j])
		res.std_errors[j] = se
		res.statistics[j] = res.params[j] / se
		res.p_values[j] = _p_normal(res.statistics[j], .Two_Sided)
		res.ci_low[j] = res.params[j] - crit * se
		res.ci_high[j] = res.params[j] + crit * se
	}
	res.fitted = make([]f64, n, allocator)
	res.residuals = make([]f64, n, allocator)
	res.weights = make([]f64, n, allocator)
	for i in 0 ..< n {
		sw := math.sqrt(wts[i]) if wts != nil else 1
		// residual of the unweighted data: r / sqrt(w), or from the
		// coefficients for a zero weight
		if sw > 0 {
			res.residuals[i] = r[i] / sw
		} else {
			f := res.params[0] if icpt else 0
			for c, j in x {f += res.params[j + k0] * c[i]}
			res.residuals[i] = y[i] - f
		}
		res.fitted[i] = y[i] - res.residuals[i]
		res.weights[i] = 1
		if s > 0 {_, _, res.weights[i] = _rlm_psi(o.norm, t, r[i] / s)}
	}
	return res, true
}

// rlm on DataFrame columns: response and predictors by name, String
// predictors as dummy columns name[T.label] against their first label, rows
// with a null in any used column dropped. weights names an optional
// inverse-variance weight column; options.weights is ignored.
rlm_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	options := Rlm_Options{},
	weights := "",
	allocator := context.allocator,
) -> (
	res: Rlm_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	y, cols, names, wv, _ := _regression_frame(df, response, predictors, weights) or_return
	opts := options
	opts.weights = wv
	return rlm(y, cols, names, opts, allocator)
}

rlm_destroy :: proc(r: ^Rlm_Result, allocator := context.allocator) {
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
	delete(r.weights, allocator)
	r^ = {}
}

// Fitted values for new observations: x[j] holds predictor j as in the fit
// (without the intercept column).
rlm_predict :: proc(
	r: ^Rlm_Result,
	x: [][]f64,
	allocator := context.allocator,
) -> (
	fitted: []f64,
	ok: bool,
) {
	k := 1 if r.intercept else 0
	if len(x) + k != len(r.params) || len(x) == 0 && !r.intercept {return nil, false}
	n := len(x[0]) if len(x) > 0 else 1
	for c in x {if len(c) != n {return nil, false}}
	fitted = make([]f64, n, allocator)
	for i in 0 ..< n {
		f := r.params[0] if r.intercept else 0
		for c, j in x {f += r.params[j + k] * c[i]}
		fitted[i] = f
	}
	return fitted, true
}

// ---------------------------------------------------------------------------
// internals

@(private)
_Rlm :: struct {
	n, p:  int,
	norm:  Rlm_Norm,
	t:     [3]f64,
	scale: Rlm_Scale,
	k2:    f64,
	mad_c: f64,
	gamma: f64,
	cols:  [][]f64, // centred, weighted design
	shift: []f64, // c_j of the centring (0 for the intercept)
	y:     []f64,
}

@(private)
_rlm_tuning :: proc(norm: Rlm_Norm, t: [3]f64) -> (out: [3]f64, ok: bool) {
	out = t
	switch norm {
	case .Huber:
		if out[0] == 0 {out[0] = 1.345}
	case .Tukey_Bisquare:
		if out[0] == 0 {out[0] = 4.685}
	case .Andrew_Wave:
		if out[0] == 0 {out[0] = 1.339}
	case .Hampel:
		if out == {} {out = {2, 4, 8}}
		if !(out[0] > 0 && out[1] >= out[0] && out[2] > out[1]) {return {}, false}
	}
	if !(out[0] > 0) || math.is_inf(out[0]) || math.is_inf(out[2]) {return {}, false}
	return out, true
}

// psi(u), psi'(u) and the weight psi(u) / u
@(private)
_rlm_psi :: proc(norm: Rlm_Norm, t: [3]f64, u: f64) -> (psi, dpsi, wt: f64) {
	au := abs(u)
	switch norm {
	case .Huber:
		k := t[0]
		if au <= k {return u, 1, 1}
		return math.copy_sign(k, u), 0, k / au
	case .Tukey_Bisquare:
		q := u / t[0]
		q *= q
		if q >= 1 {return 0, 0, 0}
		return u * (1 - q) * (1 - q), (1 - q) * (1 - 5 * q), (1 - q) * (1 - q)
	case .Hampel:
		a, b, c := t[0], t[1], t[2]
		if au <= a {return u, 1, 1}
		if au <= b {return math.copy_sign(a, u), 0, a / au}
		if au <= c {
			v := a * (c - au) / (c - b)
			return math.copy_sign(v, u), -a / (c - b), v / au
		}
		return 0, 0, 0
	case .Andrew_Wave:
		a := t[0]
		if au > a * math.PI {return 0, 0, 0}
		sn := math.sin(u / a)
		return sn, math.cos(u / a) / a, sn / u if u != 0 else 1 / a
	}
	return
}

// residuals y - X (beta + lo), products and sum in double-double
@(private)
_rlm_resid :: proc(m: ^_Rlm, beta, lo, r: []f64) {
	for i in 0 ..< m.n {
		s, c := m.y[i], 0.0
		for col, j in m.cols {
			v := col[i]
			pr := -v * beta[j]
			pe := intrinsics.fused_mul_add(-v, beta[j], -pr)
			t := s + pr
			bb := t - s
			c += (s - (t - bb)) + (pr - bb) + pe - v * lo[j]
			s = t
		}
		r[i] = s + c
	}
}

// median of |r| and the indices of the middle element(s)
@(private)
_rlm_median_abs :: proc(r: []f64) -> (med: f64, i1, i2: int) {
	Key :: struct {
		v: f64,
		i: int,
	}
	n := len(r)
	keys := make([]Key, n, context.temp_allocator)
	for v, i in r {keys[i] = {abs(v), i}}
	slice.sort_by(keys, proc(a, b: Key) -> bool {return a.v < b.v || a.v == b.v && a.i < b.i})
	if n % 2 == 1 {
		k := keys[n / 2]
		return k.v, k.i, k.i
	}
	a, b := keys[n / 2 - 1], keys[n / 2]
	return (a.v + b.v) / 2, a.i, b.i
}

// a scale within rounding of 0 for the size of the data: an exact fit of
// more than half of the observations
@(private)
_rlm_zero_scale :: proc(m: ^_Rlm, beta: []f64, s: f64) -> bool {
	mag := 0.0
	for i in 0 ..< m.n {
		t := abs(m.y[i])
		for c, j in m.cols {t += abs(c[i] * beta[j])}
		mag = max(mag, t)
	}
	return s <= 64 * math.F64_EPSILON * mag
}

// scale 0: least squares on the observations the fit passes through
// (residual within 1e-8 of the size of the data), which gives the exact
// coefficients the reweighting only approaches
@(private)
_rlm_exact_fit :: proc(m: ^_Rlm, beta, r: []f64) -> []f64 {
	mag := 0.0
	for i in 0 ..< m.n {
		t := abs(m.y[i])
		for c, j in m.cols {t += abs(c[i] * beta[j])}
		mag = max(mag, t)
	}
	wt := make([]f64, m.n, context.temp_allocator)
	for i in 0 ..< m.n {wt[i] = 1 if abs(r[i]) <= 1e-8 * mag else 0}
	b, ok := _wls(m.cols, wt, m.y)
	return b if ok else beta
}

// one step of the scale equation from the residuals (and the current s for
// Huber's proposal 2)
@(private)
_rlm_scale_step :: proc(m: ^_Rlm, r: []f64, s: f64) -> f64 {
	if m.scale == .Huber_Proposal2 {
		ks := m.k2 * s
		acc: _Sum
		for v in r {_sum_add(&acc, min(v * v, ks * ks))}
		return math.sqrt(_sum(acc) / (f64(m.n - m.p) * m.gamma))
	}
	med, _, _ := _rlm_median_abs(r)
	return med / m.mad_c
}

// IRLS from least squares in MASS's order (scale from the residuals, then
// weights, then weighted least squares), then Newton steps on
// F(beta, s) = (sum psi(r_i/s) x_i, scale equation) = 0
@(private)
_rlm_fit :: proc(
	m: ^_Rlm,
	max_iter: int,
) -> (
	beta, lo: []f64,
	s: f64,
	iters: int,
	converged: bool,
	ok: bool,
) {
	n, p := m.n, m.p
	ta := context.temp_allocator
	ones := make([]f64, n, ta)
	for &v in ones {v = 1}
	beta = _wls(m.cols, ones, m.y) or_return
	lo = make([]f64, p, ta)
	r := make([]f64, n, ta)
	wt := make([]f64, n, ta)
	_rlm_resid(m, beta, lo, r)
	med, _, _ := _rlm_median_abs(r)
	s = 1.4826 * med // R's mad(resid, 0), the start of proposal 2
	for iters < max_iter {
		iters += 1
		s_new := _rlm_scale_step(m, r, s)
		if _rlm_zero_scale(
			m,
			beta,
			s_new,
		) {return _rlm_exact_fit(m, beta, r), lo, 0, iters, true, true}
		any := false
		for i in 0 ..< n {_, _, wt[i] = _rlm_psi(m.norm, m.t, r[i] / s_new); any ||= wt[i] > 0}
		if !any {return nil, nil, 0, iters, false, false}
		b_new, bok := _wls(m.cols, wt, m.y)
		if !bok {return nil, nil, 0, iters, false, false}
		change := abs(s_new - s) / s_new
		bs := 0.0
		for j in 0 ..< p {bs = max(bs, abs(b_new[j]))}
		for j in 0 ..< p {change = max(change, abs(b_new[j] - beta[j]) / max(bs, 1e-300))}
		beta, s = b_new, s_new
		_rlm_resid(m, beta, lo, r)
		if change < 1e-9 {break}
	}
	// Newton on the joint equations from the reweighting's point. The steps
	// must shrink (quadratically near the solution); otherwise the point is
	// restored and the reweighting continues. Once a step is below 1e-15
	// of beta, it and one more step go into lo, the rounding remainder.
	q := p + 1
	jac := make([]f64, q * q, ta)
	f := make([]f64, q, ta)
	saved := slice.clone(beta, ta)
	saved_s := s
	prev := math.inf_f64(1)
	stalls := 0
	for _ in 0 ..< 60 {
		_rlm_equations(m, beta, lo, s, r, jac, f)
		if !_solve_in_place(jac, f, q) {break}
		// the Newton step is -f
		bs := 0.0
		for j in 0 ..< p {bs = max(bs, abs(beta[j]))}
		size := abs(f[p]) / s
		for j in 0 ..< p {size = max(size, abs(f[j]) / max(bs, 1e-300))}
		if size <= 1e-15 {
			for j in 0 ..< p {lo[j] -= f[j]}
			s -= f[p]
			_rlm_resid(m, beta, lo, r)
			_rlm_equations(m, beta, lo, s, r, jac, f)
			if _solve_in_place(jac, f, q) {
				for j in 0 ..< p {lo[j] -= f[j]}
				s -= f[p]
			}
			converged = s > 0
			break
		}
		if size > 0.5 * prev {stalls += 1; if stalls > 3 {break}}
		prev = size
		for j in 0 ..< p {beta[j] -= f[j]}
		s -= f[p]
		_rlm_resid(m, beta, lo, r)
	}
	if !converged {
		copy(beta, saved)
		for &v in lo {v = 0}
		s = saved_s
		_rlm_resid(m, beta, lo, r)
	}
	if !converged {
		// Newton did not settle: keep reweighting to a fixed point
		for iters < max_iter {
			iters += 1
			s_new := _rlm_scale_step(m, r, s)
			if _rlm_zero_scale(
				m,
				beta,
				s_new,
			) {return _rlm_exact_fit(m, beta, r), lo, 0, iters, true, true}
			for i in 0 ..< n {_, _, wt[i] = _rlm_psi(m.norm, m.t, r[i] / s_new)}
			b_new := _wls(m.cols, wt, m.y) or_return
			change := abs(s_new - s) / s_new
			for j in 0 ..< p {change = max(change, abs(b_new[j] - beta[j]) / max(abs(b_new[j]), 1e-300))}
			beta, s = b_new, s_new
			_rlm_resid(m, beta, lo, r)
			if change < 1e-14 {converged = true; break}
		}
	}
	return beta, lo, s, iters, converged, true
}

// F(beta + lo, s) into f and its Jacobian J (q x q row-major, q = p + 1)
// into jac; r are the residuals at beta + lo
@(private)
_rlm_equations :: proc(m: ^_Rlm, beta, lo: []f64, s: f64, r: []f64, jac, f: []f64) {
	n, p := m.n, m.p
	q := p + 1
	for &v in jac {v = 0}
	fs := make([]_Sum, q, context.temp_allocator)
	for i in 0 ..< n {
		u := r[i] / s
		psi, dpsi, _ := _rlm_psi(m.norm, m.t, u)
		for j in 0 ..< p {
			xj := m.cols[j][i]
			_sum_add(&fs[j], psi * xj)
			if dpsi != 0 {
				// d/d beta_l psi(r/s) = -psi' x_l / s; d/ds = -psi' u / s
				for l in j ..< p {jac[j * q + l] -= dpsi * xj * m.cols[l][i] / s}
				jac[j * q + p] -= dpsi * u * xj / s
			}
		}
	}
	for j in 0 ..< p {for l in 0 ..< j {jac[j * q + l] = jac[l * q + j]}}
	// scale equation
	if m.scale == .Huber_Proposal2 {
		ks := m.k2 * s
		acc: _Sum
		ds := -2 * f64(n - p) * m.gamma * s
		for i in 0 ..< n {
			v := r[i]
			if abs(v) < ks {
				_sum_add(&acc, v * v)
				for l in 0 ..< p {jac[p * q + l] -= 2 * v * m.cols[l][i]}
			} else {
				_sum_add(&acc, ks * ks)
				ds += 2 * m.k2 * ks
			}
		}
		_sum_add(&acc, -f64(n - p) * m.gamma * s * s)
		fs[p] = acc
		jac[p * q + p] = ds
	} else {
		med, i1, i2 := _rlm_median_abs(r)
		fs[p] = {med - m.mad_c * s, 0}
		for l in 0 ..< p {
			jac[p * q + l] =
				-(math.sign(r[i1]) * m.cols[l][i1] + math.sign(r[i2]) * m.cols[l][i2]) / 2
		}
		jac[p * q + p] = -m.mad_c
	}
	for j in 0 ..< q {f[j] = _sum(fs[j])}
}

// covariance of the coefficients (statsmodels' bcov_scaled H1-H3, MASS's
// summary.rlm) in the coordinates of m.cols
@(private)
_rlm_cov :: proc(m: ^_Rlm, r: []f64, s: f64, kind: Rlm_Cov) -> []f64 {
	n, p := m.n, m.p
	ta := context.temp_allocator
	cov := make([]f64, p * p, ta)
	if !(s > 0) {
		for &v in cov {v = math.nan_f64()}
		return cov
	}
	psi := make([]f64, n, ta)
	dpsi := make([]f64, n, ta)
	wt := make([]f64, n, ta)
	ss, sd, sw: _Sum
	for i in 0 ..< n {
		psi[i], dpsi[i], wt[i] = _rlm_psi(m.norm, m.t, r[i] / s)
		_sum_add(&ss, psi[i] * psi[i])
		_sum_add(&sd, dpsi[i])
		_sum_add(&sw, wt[i])
	}
	fn := f64(n)
	mean := _sum(sd) / fn
	vs: _Sum
	for v in dpsi {_sum_add(&vs, (v - mean) * (v - mean))}
	var0 := _sum(vs) / fn
	big_s := _sum(ss) * s * s / f64(n - p)
	inv: []f64
	ok: bool
	fac: f64
	// statsmodels' K counts df_model + 1 parameters, one more than p
	// without an intercept; MASS counts p and takes var(psi') over n - 1
	kp := f64(p) + (0 if _rlm_has_intercept(m) else 1)
	var := var0
	if kind == .Mass_XtX || kind == .Mass_XtWX {
		kp = f64(p)
		var = _sum(vs) / (fn - 1)
	}
	k := 1 + kp / fn * var / (mean * mean)
	ones := make([]f64, n, ta)
	for &v in ones {v = 1}
	switch kind {
	case .H1, .Mass_XtX:
		fac = k * k * big_s / (mean * mean)
		inv, ok = _wqr_inv(m.cols, ones)
	case .Mass_XtWX:
		fac = k * k * big_s / (mean * mean)
		mw := _sum(sw) / fn
		ww := make([]f64, n, ta)
		for i in 0 ..< n {ww[i] = wt[i] / mw}
		inv, ok = _wqr_inv(m.cols, ww)
	case .H2:
		fac = k * big_s / mean
		inv, ok = _rlm_weighted_inv(m, dpsi)
	case .H3:
		fac = big_s / k
		wi: []f64
		wi, ok = _rlm_weighted_inv(m, dpsi)
		if !ok {break}
		xx := _rlm_cross(m, ones)
		tmp := make([]f64, p * p, ta)
		inv = make([]f64, p * p, ta)
		for i in 0 ..< p {for j in 0 ..< p {
				a := 0.0
				for l in 0 ..< p {a += wi[i * p + l] * xx[l * p + j]}
				tmp[i * p + j] = a
			}}
		for i in 0 ..< p {for j in 0 ..< p {
				a := 0.0
				for l in 0 ..< p {a += tmp[i * p + l] * wi[l * p + j]}
				inv[i * p + j] = a
			}}
	}
	if !ok {
		for &v in cov {v = math.nan_f64()}
		return cov
	}
	for i in 0 ..< p * p {cov[i] = fac * inv[i]}
	return cov
}

@(private)
_rlm_has_intercept :: proc(m: ^_Rlm) -> bool {return len(m.shift) > 0 && m.shift[0] == 1}

// sum_i d_i x_i x_iᵀ of the design
@(private)
_rlm_cross :: proc(m: ^_Rlm, d: []f64) -> []f64 {
	p := m.p
	a := make([]f64, p * p, context.temp_allocator)
	for j in 0 ..< p {
		for l in j ..< p {
			s: _Sum
			for i in 0 ..< m.n {_sum_add(&s, d[i] * m.cols[j][i] * m.cols[l][i])}
			a[j * p + l] = _sum(s)
			a[l * p + j] = a[j * p + l]
		}
	}
	return a
}

// (sum_i d_i x_i x_iᵀ)⁻¹ for weights of any sign
@(private)
_rlm_weighted_inv :: proc(m: ^_Rlm, d: []f64) -> (inv: []f64, ok: bool) {
	p := m.p
	a := _rlm_cross(m, d)
	inv = make([]f64, p * p, context.temp_allocator)
	piv := make([]int, p, context.temp_allocator)
	la.lu_factor(a, p, piv, 1e-13) or_return
	col := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {
		for &v in col {v = 0}
		col[j] = 1
		la.lu_solve_factored(a, p, piv, col)
		for i in 0 ..< p {inv[i * p + j] = col[i]}
	}
	return inv, true
}

// Design columns m_i (1, x_1 - c_1, ...) with row multipliers m (nil = 1),
// centred at the means c_j of the predictors (with an intercept), whose
// cross products stay well conditioned for data far from 0; shift[0] = 1
// marks the intercept, shift[j] = c_j. Without an intercept the columns are
// m_i x_j and shift is all 0.
@(private)
_centred_design :: proc(
	x: [][]f64,
	mult: []f64,
	icpt: bool,
	n: int,
) -> (
	cols: [][]f64,
	shift: []f64,
) {
	ta := context.temp_allocator
	k0 := 1 if icpt else 0
	p := len(x) + k0
	cols = make([][]f64, p, ta)
	shift = make([]f64, p, ta)
	if icpt {
		shift[0] = 1
		cols[0] = make([]f64, n, ta)
		for i in 0 ..< n {cols[0][i] = mult[i] if mult != nil else 1}
	}
	for c, j in x {
		col := make([]f64, n, ta)
		sh := 0.0
		if icpt {
			cn := _center(c)
			sh = cn.c + cn.m
			shift[j + k0] = sh
		}
		for i in 0 ..< n {col[i] = (mult[i] if mult != nil else 1) * (c[i] - sh)}
		cols[j + k0] = col
	}
	return cols, shift
}

// covariance of beta = T beta~ (beta_0 = beta~_0 - sum c_j beta~_j) from
// that of beta~ (shift as from _centred_design)
@(private)
_uncentre_cov :: proc(ct, shift: []f64) -> []f64 {
	p := len(shift)
	cov := slice.clone(ct, context.temp_allocator)
	if p == 0 || shift[0] != 1 {return cov}
	for j in 0 ..< p {
		s := ct[j]
		for k in 1 ..< p {s -= shift[k] * ct[k * p + j]}
		cov[j] = s
	}
	for i in 0 ..< p {
		s := cov[i * p]
		for k in 1 ..< p {s -= cov[i * p + k] * shift[k]}
		cov[i * p] = s
	}
	return cov
}

// response, numeric design columns with String predictors as dummies, and
// optional weight and offset columns, from a DataFrame without the rows that
// have a null in any used column. With yvals (one value per row, NaN to
// drop the row) the response column is not read. rows_out (optional)
// receives the indices of the rows kept.
@(private)
_regression_frame :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	weights: string,
	offset := "",
	yvals: []f64 = nil,
	rows_out: ^[]int = nil,
) -> (
	y: []f64,
	cols: [][]f64,
	names: []string,
	wv: []f64,
	ov: []f64,
	ok: bool,
) {
	ta := context.temp_allocator
	yc: ^w.Column
	nrow: int
	if yvals != nil {
		nrow = len(yvals)
	} else {
		yc = _numeric_column(df, response) or_return
		nrow = yc.len
	}
	keep := make([]bool, nrow, ta)
	for i in 0 ..< nrow {
		if yvals != nil {keep[i] = !math.is_nan(yvals[i]); continue}
		_, null := w.column_at_numeric(yc, i)
		keep[i] = !null
	}
	extra := [2]string{weights, offset}
	extra_cols: [2]^w.Column
	for name, e in extra {
		if name == "" {continue}
		c := _numeric_column(df, name) or_return
		if c.len != nrow {return}
		extra_cols[e] = c
		for i in 0 ..< nrow {_, null := w.column_at_numeric(c, i); if null {keep[i] = false}}
	}
	Pred :: struct {
		num:    ^w.Column,
		codes:  []int,
		labels: []string,
	}
	preds := make([]Pred, len(predictors), ta)
	for name, j in predictors {
		idx, found := df.name_to_index[name]
		if !found {return}
		c := &df.columns[idx]
		if c.type == .String {
			codes, labels := _group_codes(df, name, ta) or_return
			if len(codes) != nrow {return}
			preds[j] = {nil, codes, labels}
			for i in 0 ..< nrow {if codes[i] < 0 {keep[i] = false}}
		} else {
			num := _numeric_column(df, name) or_return
			if num.len != nrow {return}
			preds[j] = {num, nil, nil}
			for i in 0 ..< nrow {_, null := w.column_at_numeric(num, i); if null {keep[i] = false}}
		}
	}
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&rows, i)}}
	nr := len(rows)
	if rows_out != nil {rows_out^ = rows[:]}
	y = make([]f64, nr, ta)
	for r, i in rows {
		if yvals != nil {y[i] = yvals[r]} else {y[i], _ = w.column_at_numeric(yc, r)}
	}
	cl := make([dynamic][]f64, 0, ta)
	nm := make([dynamic]string, 0, ta)
	for pr, j in preds {
		if pr.num != nil {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i], _ = w.column_at_numeric(pr.num, r)}
			append(&cl, c)
			append(&nm, predictors[j])
			continue
		}
		for l in 1 ..< len(pr.labels) {
			c := make([]f64, nr, ta)
			for r, i in rows {c[i] = 1 if pr.codes[r] == l else 0}
			append(&cl, c)
			append(&nm, fmt.tprintf("%s[T.%s]", predictors[j], pr.labels[l]))
		}
	}
	out: [2][]f64
	for e in 0 ..< 2 {
		if extra_cols[e] == nil {continue}
		out[e] = make([]f64, nr, ta)
		for r, i in rows {out[e][i], _ = w.column_at_numeric(extra_cols[e], r)}
	}
	return y, cl[:], nm[:], out[0], out[1], true
}
