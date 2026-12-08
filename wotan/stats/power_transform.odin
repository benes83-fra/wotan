package stats

import w "../core"
import la "../linalg"
import "core:math"

// Power transformations towards normality (scipy.stats.boxcox and
// yeojohnson with their _llf and inverse, R's MASS::boxcox for a linear
// model):
//
//     Box-Cox (x > 0):    (x^λ - 1) / λ,  log x for λ = 0
//     Yeo-Johnson (any x): ((x + 1)^λ - 1) / λ            for x >= 0
//                          -((1 - x)^(2-λ) - 1) / (2 - λ) for x < 0
//                          (log(x + 1) at λ = 0, -log(1 - x) at λ = 2)
//
// computed as expm1(λ log x) / λ and with log1p, so λ near 0 (or 2) loses
// no digits. power_fit finds the maximum-likelihood λ of the normal model
// for the transformed values, alone (scipy's boxcox / yeojohnson) or as
// the response of a linear model (MASS::boxcox), with the profile
// likelihood interval.

Power_Family :: enum {
	Box_Cox,
	Yeo_Johnson,
}

// The transformed values of x. ok is false for non-finite values or, for
// Box-Cox, values <= 0.
power_transform :: proc(
	x: []f64,
	lambda: f64,
	family := Power_Family.Box_Cox,
	allocator := context.allocator,
) -> (
	y: []f64,
	ok: bool,
) {
	if !_power_valid(x, family) || math.is_nan(lambda) || math.is_inf(lambda) {return}
	y = make([]f64, len(x), allocator)
	for v, i in x {y[i] = _power_one(v, lambda, family)}
	return y, true
}

// The inverse of power_transform (scipy.special.inv_boxcox; the inverse
// Yeo-Johnson of sklearn's PowerTransformer). Values outside the range of
// the transform (y <= -1/λ for Box-Cox with λ > 0, say) give NaN.
power_transform_inverse :: proc(
	y: []f64,
	lambda: f64,
	family := Power_Family.Box_Cox,
	allocator := context.allocator,
) -> (
	x: []f64,
	ok: bool,
) {
	if math.is_nan(lambda) || math.is_inf(lambda) {return}
	for v in y {if math.is_nan(v) || math.is_inf(v) {return}}
	x = make([]f64, len(y), allocator)
	for v, i in y {
		switch family {
		case .Box_Cox:
			x[i] = math.exp(v) if lambda == 0 else math.exp(math.log1p(lambda * v) / lambda)
		case .Yeo_Johnson:
			if v >= 0 {
				x[i] = expm1(v) if lambda == 0 else expm1(math.log1p(lambda * v) / lambda)
			} else {
				x[i] =
					-expm1(-v) if lambda == 2 else -expm1(math.log1p(-(2 - lambda) * v) / (2 - lambda))
			}
		}
	}
	return x, true
}

// The profile log-likelihood of λ, up to a constant: (λ - 1) Σ J(x_i) -
// n/2 log(RSS(λ) / n), J the log of the transform's derivative (log x for
// Box-Cox, sign(x) log(1 + |x|) for Yeo-Johnson) and RSS the residual sum
// of squares of the transformed values: about their mean without design
// (scipy's boxcox_llf / yeojohnson_llf), else of the least-squares fit on
// an intercept and the columns of design (MASS::boxcox's loglik minus
// n/2 log n). NaN for invalid input.
power_log_likelihood :: proc(
	x: []f64,
	lambda: f64,
	family := Power_Family.Box_Cox,
	design: [][]f64 = nil,
	no_intercept := false,
) -> f64 {
	w.TEMP_GUARD()
	pm, ok := _power_model(x, family, design, no_intercept)
	if !ok || math.is_nan(lambda) || math.is_inf(lambda) {return math.nan_f64()}
	return _power_llf(&pm, lambda)
}

Power_Fit_Options :: struct {
	design:       [][]f64, // predictor columns of a linear model for the transformed values (nil = mean only)
	no_intercept: bool, // with design: leave out the constant column
	confidence:   f64, // level of the profile interval (0 = 0.95)
}

Power_Fit :: struct {
	lambda:         f64, // maximum-likelihood λ
	log_likelihood: f64, // power_log_likelihood at λ
	ci_low:         f64, // profile likelihood interval: llf >= max - χ²₁(confidence) / 2
	ci_high:        f64, // (±Inf when the likelihood never falls that far)
}

// The maximum-likelihood λ (scipy's boxcox / yeojohnson with method
// "mle", MASS::boxcox for a linear model, which shows the profile on a
// grid instead) and its profile likelihood interval (scipy's boxcox
// alpha). The maximum is located by bracketing from (-2, 2) as scipy does
// and Brent's method to full precision. ok is false for invalid input,
// fewer than 2 + p observations (p design columns), constant values or a
// likelihood without a maximum for |λ| <= 1e3.
power_fit :: proc(
	x: []f64,
	family := Power_Family.Box_Cox,
	options := Power_Fit_Options{},
) -> (
	res: Power_Fit,
	ok: bool,
) {
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return}
	w.TEMP_GUARD()
	pm := _power_model(x, family, options.design, options.no_intercept) or_return
	neg :: proc(data: rawptr, l: f64) -> f64 {
		v := -_power_llf((^_Power_Model)(data), l)
		return v if !math.is_nan(v) else math.inf_f64(1)
	}
	// bracket the minimum of -llf: downhill from (-2, 2) with golden steps
	GOLD :: 1.618033988749895
	a, b := -2.0, 2.0
	fa, fb := neg(&pm, a), neg(&pm, b)
	if fa < fb {a, b, fa, fb = b, a, fb, fa}
	c := b + GOLD * (b - a)
	fc := neg(&pm, c)
	for fc < fb {
		if abs(c) > 1e3 {return}
		a, fa, b, fb = b, fb, c, fc
		c = b + GOLD * (b - a)
		fc = neg(&pm, c)
	}
	if math.is_inf(fb) {return}
	lam := _brent_min(neg, &pm, min(a, c), max(a, c), 1e-14)
	// polish: the root of the analytic derivative (the likelihood is too
	// flat at its maximum to locate it closer than about √eps)
	{
		dneg :: proc(data: rawptr, l: f64) -> f64 {return -_power_dllf((^_Power_Model)(data), l)}
		d := 1e-6 * max(1, abs(lam))
		for _ in 0 ..< 30 {
			lo, hi := lam - d, lam + d
			flo, fhi := dneg(&pm, lo), dneg(&pm, hi)
			if flo < 0 && fhi > 0 {
				lam = _bracket_root_from(dneg, &pm, lo, hi, flo, fhi, 0)
				break
			}
			if math.is_nan(flo) || math.is_nan(fhi) {break}
			d *= 4
		}
	}
	res.lambda = lam
	res.log_likelihood = _power_llf(&pm, lam)
	if math.is_nan(res.log_likelihood) || math.is_inf(res.log_likelihood) {return}

	// profile interval: llf(λ) = max - χ²₁ / 2 on either side
	pm.target = res.log_likelihood - 0.5 * chi_squared_isf(Chi_Squared{1}, 1 - conf)
	gap :: proc(data: rawptr, l: f64) -> f64 {
		p := (^_Power_Model)(data)
		v := _power_llf(p, l)
		if math.is_nan(v) {v = math.inf_f64(-1)}
		return p.side * (v - p.target)
	}
	for side in ([2]f64{-1, 1}) {
		// step outwards until the likelihood falls below the target
		inner, step := lam, 0.5
		outer := lam + side * step
		found := false
		for _ in 0 ..< 60 {
			v := _power_llf(&pm, outer)
			if math.is_nan(v) || v < pm.target {
				found = true
				break
			}
			inner = outer
			step *= 2
			outer = lam + side * step
			if abs(outer) > 1e4 {break}
		}
		lim := math.inf_f64(1) * side
		if found {
			// gap rises from the outer point to the inner one on the left,
			// falls on the right
			pm.side = 1 if side < 0 else -1
			lim = _bracket_root(gap, &pm, min(inner, outer), max(inner, outer))
		}
		if side < 0 {res.ci_low = lim} else {res.ci_high = lim}
	}
	return res, true
}

// ---------------------------------------------------------------------------
// internals

@(private = "file")
_power_valid :: proc(x: []f64, family: Power_Family) -> bool {
	for v in x {
		if math.is_nan(v) || math.is_inf(v) {return false}
		if family == .Box_Cox && !(v > 0) {return false}
	}
	return true
}

@(private = "file")
_power_one :: proc(v, l: f64, family: Power_Family) -> f64 {
	switch family {
	case .Box_Cox:
		lx := math.ln(v)
		return lx if l == 0 else expm1(l * lx) / l
	case .Yeo_Johnson:
		if v >= 0 {
			lx := math.log1p(v)
			return lx if l == 0 else expm1(l * lx) / l
		}
		lx := math.log1p(-v)
		k := 2 - l
		return -lx if k == 0 else -expm1(k * lx) / k
	}
	return math.nan_f64()
}

// the data of a profile likelihood: log-scale values, the QR of the
// design and the Jacobian sum
@(private = "file")
_Power_Model :: struct {
	family:   Power_Family,
	n:        int,
	logs:     []f64, // Box-Cox: log x; Yeo-Johnson: log(1 + |x|)
	negative: []bool, // Yeo-Johnson: x < 0
	jac:      f64, // Σ log x, or Σ sign(x) log(1 + |x|)
	a, qraux: []f64, // QR of the design (n x k column-major)
	k:        int, // its rank
	z:        []f64, // scratch
	target:   f64, // power_fit's interval search
	side:     f64,
}

@(private = "file")
_power_model :: proc(
	x: []f64,
	family: Power_Family,
	design: [][]f64,
	no_intercept: bool,
) -> (
	pm: _Power_Model,
	ok: bool,
) {
	n := len(x)
	if !_power_valid(x, family) || n < 2 {return}
	{
		constant := true
		for v in x {if v != x[0] {constant = false}}
		if constant {return}
	}
	ta := context.temp_allocator
	pm.family = family
	pm.n = n
	pm.logs = make([]f64, n, ta)
	pm.negative = make([]bool, n, ta)
	s: _Sum
	for v, i in x {
		switch family {
		case .Box_Cox:
			pm.logs[i] = math.ln(v)
			_sum_add(&s, pm.logs[i])
		case .Yeo_Johnson:
			pm.negative[i] = v < 0
			pm.logs[i] = math.log1p(abs(v))
			_sum_add(&s, -pm.logs[i] if v < 0 else pm.logs[i])
		}
	}
	pm.jac = _sum(s)
	ncol := len(design) + (0 if no_intercept && design != nil else 1)
	if ncol == 0 || n < ncol + 1 {return}
	for c in design {
		if len(c) != n {return}
		for v in c {if math.is_nan(v) || math.is_inf(v) {return}}
	}
	pm.a = make([]f64, n * ncol, ta)
	off := 0
	if !(no_intercept && design != nil) {
		for i in 0 ..< n {pm.a[i] = 1}
		off = 1
	}
	for c, j in design {copy(pm.a[(j + off) * n:(j + off + 1) * n], c)}
	pm.qraux = make([]f64, ncol, ta)
	rank, fok := la.qr_factor(pm.a, n, ncol, pm.qraux, .Fail, 1e-24)
	if !fok || rank < ncol {return}
	pm.k = rank
	pm.z = make([]f64, n, ta)
	return pm, true
}

// (λ - 1) J - n/2 log(RSS / n). The transformed values are expm1(e_i) / λ
// (e_i the exponent λ log x), so small λ keeps its digits; when an
// exponent exceeds 100 they are scaled by e^-m (m the largest exponent),
// so large |λ| does not overflow.
@(private = "file")
_power_llf :: proc(pm: ^_Power_Model, l: f64) -> f64 {
	n := pm.n
	z := pm.z
	scale_log := 0.0 // log of the factor taken out of z
	// exponents: Box-Cox / Yeo-Johnson x >= 0: λ log; Yeo-Johnson x < 0: (2 - λ) log
	big := false
	m := math.inf_f64(-1)
	for v, i in pm.logs {
		e := (2 - l) * v if pm.negative[i] else l * v
		if abs(e) > 100 {big = true}
		m = max(m, e)
	}
	if !big {
		for v, i in pm.logs {
			if pm.negative[i] {
				k := 2 - l
				z[i] = -v if k == 0 else -expm1(k * v) / k
			} else {
				z[i] = v if l == 0 else expm1(l * v) / l
			}
		}
	} else if pm.family == .Box_Cox || !_any(pm.negative) {
		// (exp(e_i) - 1) / λ = e^m (exp(e_i - m) - e^-m) / λ
		em := math.exp(-m)
		for v, i in pm.logs {z[i] = (math.exp(l * v - m) - em) / l}
		scale_log = m
	} else {
		// mixed signs with large exponents: two scales; scale by the larger
		mn := math.inf_f64(-1)
		for v, i in pm.logs {
			e := (2 - l) * v if pm.negative[i] else l * v
			mn = max(mn, e)
		}
		em := math.exp(-mn)
		for v, i in pm.logs {
			if pm.negative[i] {
				k := 2 - l
				z[i] = -(math.exp(k * v - mn) - em) / k if k != 0 else -v * em
			} else {
				z[i] = (math.exp(l * v - mn) - em) / l if l != 0 else v * em
			}
		}
		scale_log = mn
	}
	la.qr_qty(pm.a, n, pm.qraux, pm.k, z)
	s: _Sum
	for v in z[pm.k:] {_sum_add(&s, v * v)}
	rss := _sum(s)
	if !(rss > 0) || math.is_inf(rss) {return math.nan_f64()}
	return (l - 1) * pm.jac - 0.5 * f64(n) * (math.ln(rss / f64(n)) + 2 * scale_log)
}

// d/dλ of _power_llf: J - n/2 RSS'(λ) / RSS(λ), RSS' = 2 rᵀ ∂z/∂λ with r
// the residuals; ∂z/∂λ = v² g(e) for a value with log v and exponent e
// (Yeo-Johnson's negative branch alike with k = 2 - λ), g(e) = (e eᵉ -
// expm1(e)) / e², a series near 0, scaled by e^-m like the values
@(private = "file")
_power_dllf :: proc(pm: ^_Power_Model, l: f64) -> f64 {
	n := pm.n
	ta := context.temp_allocator
	z := make([]f64, n, ta)
	dz := make([]f64, n, ta)
	m := 0.0
	for v, i in pm.logs {
		e := (2 - l) * v if pm.negative[i] else l * v
		if e > 100 {m = max(m, e)}
	}
	em := math.exp(-m)
	for v, i in pm.logs {
		k := 2 - l if pm.negative[i] else l
		e := k * v
		val, g: f64
		if abs(e) < 0.5 {
			// expm1(e)/k = v (1 + e/2 + e²/6 + ...), g = 1/2 + e/3 + e²/8 + ...: Σ e^j / (j! (j + 2))
			s1, s2, t := 0.0, 0.0, 1.0
			for j in 0 ..< 25 {
				s1 += t / f64(j + 1)
				s2 += t / f64(j + 2)
				t *= e / f64(j + 1)
			}
			val, g = v * s1 * em, s2 * em
		} else {
			ex := math.exp(e - m)
			val = (ex - em) / k
			g = (e * ex - (ex - em)) / (e * e)
		}
		if pm.negative[i] {val = -val}
		z[i] = val
		dz[i] = v * v * g
	}
	la.qr_qty(pm.a, n, pm.qraux, pm.k, z)
	la.qr_qty(pm.a, n, pm.qraux, pm.k, dz)
	rss, drss: _Sum
	for i in pm.k ..< n {
		_sum_add(&rss, z[i] * z[i])
		_sum_add(&drss, z[i] * dz[i])
	}
	r := _sum(rss)
	if !(r > 0) || math.is_inf(r) {return math.nan_f64()}
	return pm.jac - f64(n) * _sum(drss) / r
}

@(private = "file")
_any :: proc(b: []bool) -> bool {
	for v in b {if v {return true}}
	return false
}

// Brent's minimization on [ax, bx] (R's Brent_fmin): golden sections and
// parabolic steps, to tol + sqrt(eps) |x|
@(private)
_brent_min :: proc(fn: proc(data: rawptr, x: f64) -> f64, data: rawptr, ax, bx, tol: f64) -> f64 {
	C :: 0.3819660112501051 // (3 - √5) / 2
	eps := math.sqrt(math.F64_EPSILON)
	a, b := ax, bx
	v := a + C * (b - a)
	wv, x := v, v
	d, e := 0.0, 0.0
	fx := fn(data, x)
	fv, fw := fx, fx
	tol3 := tol / 3
	for _ in 0 ..< 500 {
		xm := (a + b) * 0.5
		tol1 := eps * abs(x) + tol3
		t2 := tol1 * 2
		if abs(x - xm) <= t2 - (b - a) * 0.5 {break}
		p, q, r := 0.0, 0.0, 0.0
		if abs(e) > tol1 {
			r = (x - wv) * (fx - fv)
			q = (x - v) * (fx - fw)
			p = (x - v) * q - (x - wv) * r
			q = (q - r) * 2
			if q > 0 {p = -p} else {q = -q}
			r = e
			e = d
		}
		u: f64
		if abs(p) >= abs(q * 0.5 * r) || p <= q * (a - x) || p >= q * (b - x) {
			e = b - x if x < xm else a - x
			d = C * e
		} else {
			d = p / q
			u = x + d
			if u - a < t2 || b - u < t2 {
				d = tol1
				if x >= xm {d = -d}
			}
		}
		if abs(d) >= tol1 {
			u = x + d
		} else if d > 0 {
			u = x + tol1
		} else {
			u = x - tol1
		}
		fu := fn(data, u)
		if fu <= fx {
			if u < x {b = x} else {a = x}
			v, fv = wv, fw
			wv, fw = x, fx
			x, fx = u, fu
		} else {
			if u < x {a = u} else {b = u}
			if fu <= fw || wv == x {
				v, fv = wv, fw
				wv, fw = u, fu
			} else if fu <= fv || v == x || v == wv {
				v, fv = u, fu
			}
		}
	}
	return x
}
