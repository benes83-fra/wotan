package optimize

import "core:math"

// ============================================================================
// Functions of one variable: roots and minima
// ============================================================================
// - find_root: the root inside a bracket [a, b] where f changes sign
// - find_root_from: the same when f(a) and f(b) are already known
// - find_root_monotone: the root of a monotone function anywhere on the real
//   line, bracketed by doubling steps from a starting point
// - minimize_scalar: the minimum on [a, b] (Brent's method, R's optimize)

// f(x); user_data is passed through unchanged
Scalar_Func :: proc(x: f64, user_data: rawptr) -> f64

// The root of f inside [a, b], where f(a) and f(b) have opposite signs.
// Regula falsi with the Illinois modification, with a bisection step
// whenever three steps have not halved the bracket, so it always converges
// and is superlinear near a simple root. Infinite values of f are allowed:
// they only steer the bracket (bisection while an end is infinite).
// The search stops when the bracket is narrower than x_tol or than 4e-16
// relative to its ends. ok = false when f(a) and f(b) have the same sign or
// one is NaN (x = NaN), or when f is NaN inside the bracket (x is then that
// point).
find_root :: proc(
	f: Scalar_Func,
	a, b: f64,
	user_data: rawptr,
	x_tol := 0.0,
) -> (
	x: f64,
	ok: bool,
) {
	fa, fb := f(a, user_data), f(b, user_data)
	if fa == 0 {return a, true}
	if fb == 0 {return b, true}
	return find_root_from(f, a, b, fa, fb, user_data, x_tol)
}

// find_root for a caller that already has fa = f(a) and fb = f(b)
find_root_from :: proc(
	f: Scalar_Func,
	a, b, fa, fb: f64,
	user_data: rawptr,
	x_tol := 0.0,
) -> (
	x: f64,
	ok: bool,
) {
	if math.is_nan(fa) || math.is_nan(fb) || !(a <= b) {return math.nan_f64(), false}
	if fa == 0 {return a, true}
	if fb == 0 {return b, true}
	if (fa > 0) == (fb > 0) {return math.nan_f64(), false}
	// work with an increasing function: f negated (exactly) when it decreases
	sign := 1.0 if fa < 0 else -1.0
	return _illinois(f, user_data, a, b, sign * fa, sign * fb, sign, x_tol)
}

// The root of a monotone f anywhere on the real line: steps of step, 2 step,
// 4 step, ... from x0 towards the root until f changes sign, then find_root
// on that bracket to a width of 1e-17 step. increasing says which way f
// runs. ok = false when f is NaN on the way or no sign change is found
// before the steps overflow (x = NaN, or ±Inf when the root runs to
// infinity).
find_root_monotone :: proc(
	f: Scalar_Func,
	x0, step: f64,
	user_data: rawptr,
	increasing := true,
) -> (
	x: f64,
	ok: bool,
) {
	if !(step > 0) {return math.nan_f64(), false}
	sign := 1.0 if increasing else -1.0
	x = x0
	fx := sign * f(x, user_data)
	if fx == 0 {return x, true}
	if math.is_nan(fx) {return fx, false}
	a, b, fa, fb: f64
	s := step
	found := false
	for _ in 0 ..< 1100 {
		nx := x - s if fx > 0 else x + s
		fn_x := sign * f(nx, user_data)
		if math.is_nan(fn_x) {return fn_x, false}
		if fn_x == 0 {return nx, true}
		if (fn_x > 0) != (fx > 0) {
			if nx < x {a, fa, b, fb = nx, fn_x, x, fx} else {a, fa, b, fb = x, fx, nx, fn_x}
			found = true
			break
		}
		x, fx = nx, fn_x
		s *= 2
		if math.is_inf(x) {return x, false}
	}
	if !found {return math.nan_f64(), false}
	return _illinois(f, user_data, a, b, fa, fb, sign, 1e-17 * step)
}

// Illinois steps on [a, b] with fa < 0 < fb for sign * f
@(private)
_illinois :: proc(
	f: Scalar_Func,
	user_data: rawptr,
	a_in, b_in, fa_in, fb_in, sign, x_tol: f64,
) -> (
	x: f64,
	ok: bool,
) {
	a, b, fa, fb := a_in, b_in, fa_in, fb_in
	side := 0
	width := b - a // the bracket three steps ago
	for it in 0 ..< 400 {
		if b - a <= 4e-16 * max(abs(a), abs(b)) || b - a <= x_tol {break}
		m := 0.5 * (a + b)
		nx := m
		if !math.is_inf(fa) && !math.is_inf(fb) {
			nx = a - fa * (b - a) / (fb - fa)
			if !(nx > a && nx < b) {nx = m}
		}
		if it % 3 == 2 {
			if b - a > 0.5 * width {nx = m}
			width = b - a
		}
		v := sign * f(nx, user_data)
		if v == 0 {return nx, true}
		if math.is_nan(v) {return nx, false}
		if v < 0 {
			a, fa = nx, v
			if side == -1 {fb *= 0.5}
			side = -1
		} else {
			b, fb = nx, v
			if side == 1 {fa *= 0.5}
			side = 1
		}
	}
	return 0.5 * (a + b), true
}

// The minimum of f on [a, b] by Brent's method, as R's optimize: golden
// section steps with parabolic interpolation. x is found to within about
// 2 (1.5e-8 |x| + x_tol / 3): near a minimum f changes only quadratically,
// so its rounding hides any finer position. Finds a local minimum; the
// first point tried is a + 0.382 (b - a). Returns the point and f there.
minimize_scalar :: proc(
	f: Scalar_Func,
	a_in, b_in: f64,
	user_data: rawptr,
	x_tol := 1e-10,
) -> (
	x: f64,
	fx: f64,
) {
	C :: 0.3819660112501051 // (3 - √5) / 2
	eps := math.sqrt(math.F64_EPSILON)
	a, b := a_in, b_in
	v := a + C * (b - a)
	wv := v
	x = v
	d, e := 0.0, 0.0
	fx = f(x, user_data)
	fv, fw := fx, fx
	tol3 := x_tol / 3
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
		fu := f(u, user_data)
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
	return x, fx
}
