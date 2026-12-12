package optimize

import "core:math"

// ============================================================================
// Hessian by finite differences of an analytic gradient
// ============================================================================

// f at x with its gradient written to grad; ok = false where f is not
// defined
Gradient_Func :: proc(x, grad: []f64, user_data: rawptr) -> (f: f64, ok: bool)

// The Hessian of f at x (n x n, row-major, written to hess) from central
// differences of its gradient: column j is (g(x + h_j e_j) - g(x - h_j e_j))
// / (2 h_j), with the step h_j = steps[j]. With richardson = true the
// differences at h_j and h_j / 2 are combined as (4 D(h/2) - D(h)) / 3,
// which cancels the h² error term, so the error falls as h⁴. The result is
// symmetrised. ok = false when f is
// undefined or not finite at a point used; hess is then incomplete.
// Choose each step near the scale on which f's curvature changes: 1e-4 to
// 1e-3 times the parameter's typical size with Richardson, 1e-5 without.
hessian_from_gradient :: proc(
	g: Gradient_Func,
	x, steps, hess: []f64,
	user_data: rawptr,
	richardson := true,
) -> (
	ok: bool,
) {
	n := len(x)
	if len(steps) != n || len(hess) != n * n {return false}
	ta := context.temp_allocator
	gp := make([]f64, n, ta)
	gm := make([]f64, n, ta)
	d0 := make([]f64, n, ta)
	t := make([]f64, n, ta)
	defer {
		delete(t, ta)
		delete(d0, ta)
		delete(gm, ta)
		delete(gp, ta)
	}
	copy(t, x)
	for j in 0 ..< n {
		for r in 0 ..< (2 if richardson else 1) {
			h := steps[j] if r == 0 else 0.5 * steps[j]
			t[j] = x[j] + h
			fp, okp := g(t, gp, user_data)
			t[j] = x[j] - h
			fm, okm := g(t, gm, user_data)
			t[j] = x[j]
			if !okp || !okm || !_finite(fp) || !_finite(fm) {return false}
			for i in 0 ..< n {
				dv := (gp[i] - gm[i]) / (2 * h)
				if r == 0 {d0[i] = dv} else {d0[i] = (4 * dv - d0[i]) / 3}
			}
		}
		for i in 0 ..< n {hess[i * n + j] = d0[i]}
	}
	for i in 0 ..< n {
		for j in i + 1 ..< n {
			s := 0.5 * (hess[i * n + j] + hess[j * n + i])
			hess[i * n + j], hess[j * n + i] = s, s
		}
	}
	return true
}

@(private)
_finite :: #force_inline proc(v: f64) -> bool {return !math.is_nan(v) && !math.is_inf(v)}
