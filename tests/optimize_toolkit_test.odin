package tests

import opt "../wotan/optimize"
import "core:fmt"
import "core:math"
import "core:mem"

// The general-purpose solvers of wotan/optimize: find_root,
// find_root_from, find_root_monotone, minimize_scalar, newton_minimize,
// newton_maximize, hessian_from_gradient and nelder_mead.
//
// - roots against 40-digit mpmath (Kepler's equation, x³ - 2x - 5, the
//   Dottie number cos x = x, ln 1e10, tan 1.2): increasing and decreasing
//   functions, an infinite end value, x_tol, few evaluations on a smooth
//   function and the bisection safeguard on x^(1/9); ok = false without a
//   sign change, with NaN, and when a monotone function never reaches 0
// - minima: exact ones (x = 1/3, 9/4) and sin x + sin(10x/3) against mpmath;
//   f returned at the point
// - Newton: Rosenbrock from (-1.2, 1) to (1, 1); logistic and Poisson
//   regression on a binary covariate against their closed forms; a full
//   step leaving the domain (log x - x from 5); damping where the Hessian is
//   indefinite (x⁴ - x² from 0.1); the stop callback; an undefined start;
//   maximize f = minimize -f
// - Hessian of exp(x) sin y + x² y³ against the exact one (Richardson and
//   plain differences), symmetric; ok = false outside the domain and for
//   wrong lengths
// - Nelder-Mead on Rosenbrock with xtol; no parameters

@(private = "file")
_Count :: struct {
	n: int,
}

optimize_toolkit_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== optimize: roots, minima, Newton, Hessians, Nelder-Mead ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	rel :: proc(got, want: f64) -> f64 {
		if want == 0 {return abs(got)}
		return abs(got - want) / abs(want)
	}

	// ---------------------------------------------------------------- roots
	{
		kepler :: proc(e: f64, _: rawptr) -> f64 {return e - 0.9 * math.sin(e) - 0.3}
		cubic :: proc(x: f64, _: rawptr) -> f64 {return x * x * x - 2 * x - 5}
		dottie :: proc(x: f64, _: rawptr) -> f64 {return math.cos(x) - x} 	// decreasing
		log_fn :: proc(x: f64, _: rawptr) -> f64 {return math.ln(x)} 	// -Inf at 0
		r1, ok1 := opt.find_root(kepler, 0, math.PI, nil)
		r2, ok2 := opt.find_root(cubic, 2, 3, nil)
		r3, ok3 := opt.find_root(dottie, 0, 1, nil)
		r4, ok4 := opt.find_root(log_fn, 0, 5, nil)
		worst := max(
			rel(r1, 1.1035177203030869803),
			rel(r2, 2.0945514815423265915),
			rel(r3, 0.73908513321516064166),
			rel(r4, 1),
		)
		expect(
			&passed,
			&total,
			ok1 && ok2 && ok3 && ok4 && worst <= 4.5e-16,
			fmt.tprintf(
				"find_root: Kepler, cubic, Dottie (decreasing), ln x from -Inf = mpmath (worst %.1e)",
				worst,
			),
		)

		// x_tol stops early; find_root_from with the end values = find_root
		r5, _ := opt.find_root(cubic, 2, 3, nil, x_tol = 1e-3)
		r6, _ := opt.find_root_from(cubic, 2, 3, cubic(2, nil), cubic(3, nil), nil)
		expect(
			&passed,
			&total,
			abs(r5 - 2.0945514815423265915) <= 1e-3 && r6 == r2,
			fmt.tprintf("find_root: x_tol = 1e-3 gives %.6f; find_root_from = find_root", r5),
		)

		// evaluations: superlinear on a smooth function, bisection keeps
		// x^(1/9) (where regula falsi stalls) bounded
		counted :: proc(x: f64, data: rawptr) -> f64 {
			(^_Count)(data).n += 1
			return math.exp(x) - 2
		}
		ninth :: proc(x: f64, data: rawptr) -> f64 {
			(^_Count)(data).n += 1
			return math.sign(x - 0.3) * math.pow(abs(x - 0.3), 1.0 / 9)
		}
		c1, c2: _Count
		r7, _ := opt.find_root(counted, -10, 10, &c1)
		r8, ok8 := opt.find_root(ninth, -1, 2, &c2)
		expect(
			&passed,
			&total,
			rel(r7, math.LN2) <= 2.3e-16 &&
			c1.n <= 40 &&
			ok8 &&
			abs(r8 - 0.3) <= 1e-15 &&
			c2.n <= 200,
			fmt.tprintf(
				"find_root: e^x = 2 in %d evaluations from [-10, 10]; x^(1/9) in %d",
				c1.n,
				c2.n,
			),
		)

		// failures
		nan_fn :: proc(x: f64, _: rawptr) -> f64 {return math.nan_f64() if x > 0.5 else x - 1}
		ra, oka := opt.find_root(cubic, 3, 4, nil) // both positive
		rb, okb := opt.find_root(nan_fn, 0, 1, nil) // NaN at an end
		rc, okc := opt.find_root(cubic, 3, 2, nil) // a > b
		expect(
			&passed,
			&total,
			!oka && math.is_nan(ra) && !okb && math.is_nan(rb) && !okc && math.is_nan(rc),
			"find_root: ok = false without a sign change, with f NaN at an end, for a > b",
		)
	}
	{
		up :: proc(x: f64, _: rawptr) -> f64 {return math.exp(x) - 1e10}
		down :: proc(x: f64, _: rawptr) -> f64 {return 1.2 - math.atan(x)}
		never :: proc(x: f64, _: rawptr) -> f64 {return math.atan(x) - 2}
		nan_fn :: proc(x: f64, _: rawptr) -> f64 {return math.nan_f64() if x > 3 else x - 10}
		r1, ok1 := opt.find_root_monotone(up, 0, 1, nil)
		r2, ok2 := opt.find_root_monotone(down, 0, 0.1, nil, increasing = false)
		r3, ok3 := opt.find_root_monotone(never, 0, 1, nil)
		r4, ok4 := opt.find_root_monotone(nan_fn, 0, 1, nil)
		worst := max(rel(r1, 23.02585092994045684), rel(r2, 2.5721516221263189354))
		expect(
			&passed,
			&total,
			ok1 && ok2 && worst <= 2.3e-16 && !ok3 && math.is_inf(r3) && !ok4 && math.is_nan(r4),
			fmt.tprintf(
				"find_root_monotone: e^x = 1e10, decreasing 1.2 - atan x = mpmath (worst %.1e); ok = false when never 0, at NaN",
				worst,
			),
		)
	}

	// -------------------------------------------------------------- minima
	{
		quad :: proc(x: f64, _: rawptr) -> f64 {return (x - 1.0 / 3) * (x - 1.0 / 3) + 2}
		quartic :: proc(x: f64, _: rawptr) -> f64 {return x * x * x * x - 3 * x * x * x + 2}
		wavy :: proc(x: f64, _: rawptr) -> f64 {return math.sin(x) + math.sin(10 * x / 3)}
		x1, f1 := opt.minimize_scalar(quad, -5, 5, nil)
		x2, f2 := opt.minimize_scalar(quartic, 0, 5, nil)
		x3, f3 := opt.minimize_scalar(wavy, 4, 6.5, nil)
		e1, e2, e3 := abs(x1 - 1.0 / 3), abs(x2 - 2.25), abs(x3 - 5.1457352902561279576)
		// the documented resolution: 2 (1.5e-8 |x| + x_tol / 3)
		tol :: proc(x: f64) -> f64 {return 2 * (math.sqrt(math.F64_EPSILON) * abs(x) + 1e-10 / 3)}
		expect(
			&passed,
			&total,
			e1 <= tol(1.0 / 3) &&
			e2 <= tol(2.25) &&
			e3 <= tol(5.15) &&
			f1 == quad(x1, nil) &&
			f2 == quartic(x2, nil) &&
			f3 == wavy(x3, nil),
			fmt.tprintf(
				"minimize_scalar: (x - 1/3)², x⁴ - 3x³ (9/4), sin x + sin(10x/3) = mpmath within 2 (1.5e-8 |x| + x_tol / 3) (errors %.1e, %.1e, %.1e); f at the point",
				e1,
				e2,
				e3,
			),
		)
	}

	// -------------------------------------------------------------- Newton
	{
		rosen :: proc(x, g, h: []f64, _: rawptr) -> (f64, bool) {
			a, b := x[0], x[1]
			if g != nil {
				g[0] = -2 * (1 - a) - 400 * a * (b - a * a)
				g[1] = 200 * (b - a * a)
			}
			if h != nil {
				h[0] = 2 - 400 * (b - a * a) + 800 * a * a
				h[1] = -400 * a
				h[2] = -400 * a
				h[3] = 200
			}
			return (1 - a) * (1 - a) + 100 * (b - a * a) * (b - a * a), true
		}
		x := []f64{-1.2, 1}
		r := opt.newton_minimize(rosen, x, nil)
		expect(
			&passed,
			&total,
			r.ok && r.converged && abs(x[0] - 1) <= 1e-15 && abs(x[1] - 1) <= 1e-15 && r.f == 0,
			fmt.tprintf(
				"newton_minimize: Rosenbrock from (-1.2, 1) to (1, 1) in %d iterations",
				r.iterations,
			),
		)
	}
	{
		// logistic regression on a binary covariate: 3 of 10 at x = 0, 7 of
		// 12 at x = 1; the MLE is the pair of group logits
		Logit :: struct {
			k, n: [2]f64,
		}
		ll :: proc(b, g, h: []f64, data: rawptr) -> (f64, bool) {
			d := (^Logit)(data)
			f := 0.0
			if g != nil {g[0], g[1] = 0, 0}
			if h != nil {for &v in h {v = 0}}
			for x in 0 ..< 2 {
				eta := b[0] + b[1] * f64(x)
				p := 1 / (1 + math.exp(-eta))
				f += d.k[x] * eta - d.n[x] * math.ln(1 + math.exp(eta))
				r := d.k[x] - d.n[x] * p
				w := d.n[x] * p * (1 - p)
				if g != nil {g[0] += r; g[1] += r * f64(x)}
				if h != nil {
					h[0] -= w
					h[1] -= w * f64(x)
					h[2] -= w * f64(x)
					h[3] -= w * f64(x * x)
				}
			}
			return f, true
		}
		d := Logit{{3, 7}, {10, 12}}
		b := []f64{0, 0}
		r := opt.newton_maximize(ll, b, &d)
		b0 := math.ln(3.0 / 7)
		b1 := math.ln(7.0 / 5) - b0
		e := max(abs(b[0] - b0), abs(b[1] - b1))

		// Poisson regression: means 2.5 and 6 in the two groups
		Pois :: struct {
			s, n: [2]f64,
		}
		pll :: proc(b, g, h: []f64, data: rawptr) -> (f64, bool) {
			d := (^Pois)(data)
			f := 0.0
			if g != nil {g[0], g[1] = 0, 0}
			if h != nil {for &v in h {v = 0}}
			for x in 0 ..< 2 {
				eta := b[0] + b[1] * f64(x)
				mu := math.exp(eta)
				f += d.s[x] * eta - d.n[x] * mu
				if g != nil {g[0] += d.s[x] - d.n[x] * mu; g[1] += (d.s[x] - d.n[x] * mu) * f64(x)}
				if h != nil {
					h[0] -= d.n[x] * mu
					h[1] -= d.n[x] * mu * f64(x)
					h[2] -= d.n[x] * mu * f64(x)
					h[3] -= d.n[x] * mu * f64(x)
				}
			}
			return f, true
		}
		pd := Pois{{10, 30}, {4, 5}}
		pb := []f64{0, 0}
		pr := opt.newton_maximize(pll, pb, &pd)
		pe := max(abs(pb[0] - math.ln(2.5)), abs(pb[1] - math.ln(6.0 / 2.5)))
		expect(
			&passed,
			&total,
			r.converged && e <= 4e-16 && pr.converged && pe <= 4e-16,
			fmt.tprintf(
				"newton_maximize: logistic and Poisson regression on a binary covariate = closed forms (errors %.1e, %.1e)",
				e,
				pe,
			),
		)
	}
	{
		// log x - x from 5: the first full step lands at x = -15, outside the domain
		dom :: proc(x, g, h: []f64, _: rawptr) -> (f64, bool) {
			if !(x[0] > 0) {return 0, false}
			if g != nil {g[0] = 1 / x[0] - 1}
			if h != nil {h[0] = -1 / (x[0] * x[0])}
			return math.ln(x[0]) - x[0], true
		}
		x := []f64{5}
		r := opt.newton_maximize(dom, x, nil)
		// x⁴ - x² from 0.1, where the second derivative is negative
		dw :: proc(x, g, h: []f64, _: rawptr) -> (f64, bool) {
			v := x[0]
			if g != nil {g[0] = 4 * v * v * v - 2 * v}
			if h != nil {h[0] = 12 * v * v - 2}
			return v * v * v * v - v * v, true
		}
		y := []f64{0.1}
		r2 := opt.newton_minimize(dw, y, nil)
		expect(
			&passed,
			&total,
			r.converged &&
			x[0] == 1 &&
			r2.converged &&
			rel(y[0], 0.7071067811865475244) <= 2.3e-16,
			fmt.tprintf(
				"newton: a step out of the domain is shortened (log x - x, %d iterations); damping on x⁴ - x² from 0.1 (%d iterations)",
				r.iterations,
				r2.iterations,
			),
		)
	}
	{
		rosen :: proc(x, g, h: []f64, _: rawptr) -> (f64, bool) {
			a, b := x[0], x[1]
			if g != nil {
				g[0] = -2 * (1 - a) - 400 * a * (b - a * a)
				g[1] = 200 * (b - a * a)
			}
			if h != nil {
				h[0] = 2 - 400 * (b - a * a) + 800 * a * a
				h[1] = -400 * a
				h[2] = -400 * a
				h[3] = 200
			}
			return (1 - a) * (1 - a) + 100 * (b - a * a) * (b - a * a), true
		}
		neg :: proc(x, g, h: []f64, data: rawptr) -> (f64, bool) {
			f, ok := rosen(x, g, h, data)
			if g != nil {for &v in g {v = -v}}
			if h != nil {for &v in h {v = -v}}
			return -f, ok
		}
		Stopper :: struct {
			calls: int,
		}
		stop :: proc(_: []f64, data: rawptr) -> bool {
			s := (^Stopper)(data)
			s.calls += 1
			return s.calls >= 3
		}
		with_stop :: proc(x, g, h: []f64, data: rawptr) -> (f64, bool) {return rosen(x, g, h, nil)}
		x1 := []f64{-1.2, 1}
		x2 := []f64{-1.2, 1}
		x3 := []f64{-1.2, 1}
		r1 := opt.newton_minimize(rosen, x1, nil)
		r2 := opt.newton_maximize(neg, x2, nil)
		s: Stopper
		r3 := opt.newton_minimize(with_stop, x3, &s, {stop = stop})
		bad :: proc(x, g, h: []f64, _: rawptr) -> (f64, bool) {return 0, false}
		r4 := opt.newton_minimize(bad, []f64{1}, nil)
		expect(
			&passed,
			&total,
			x1[0] == x2[0] &&
			x1[1] == x2[1] &&
			r1.iterations == r2.iterations &&
			r2.f == -r1.f &&
			!r3.converged &&
			r3.iterations == 3 &&
			r3.ok &&
			!r4.ok &&
			!r4.converged &&
			r4.iterations == 0,
			"newton: maximize -f = minimize f; stop after 3 steps gives converged = false; undefined start gives ok = false",
		)
	}

	// -------------------------------------------------------------- Hessian
	{
		gfun :: proc(x, g: []f64, _: rawptr) -> (f64, bool) {
			a, b := x[0], x[1]
			g[0] = math.exp(a) * math.sin(b) + 2 * a * b * b * b
			g[1] = math.exp(a) * math.cos(b) + 3 * a * a * b * b
			return math.exp(a) * math.sin(b) + a * a * b * b * b, true
		}
		want := [4]f64 {
			3.8650041043554867604,
			2.7902907195886298058,
			2.7902907195886298058,
			-0.60900410435548676038,
		}
		x := []f64{0.3, 1.1}
		h1, h2: [4]f64
		ok1 := opt.hessian_from_gradient(gfun, x, []f64{1e-3, 1e-3}, h1[:], nil)
		ok2 := opt.hessian_from_gradient(
			gfun,
			x,
			[]f64{1e-5, 1e-5},
			h2[:],
			nil,
			richardson = false,
		)
		e1, e2 := 0.0, 0.0
		for i in 0 ..< 4 {
			e1 = max(e1, abs(h1[i] - want[i]) / 3.87)
			e2 = max(e2, abs(h2[i] - want[i]) / 3.87)
		}
		lg :: proc(x, g: []f64, _: rawptr) -> (f64, bool) {
			if !(x[0] > 0) {return 0, false}
			g[0] = 1 / x[0]
			return math.ln(x[0]), true
		}
		h3: [1]f64
		ok3 := opt.hessian_from_gradient(lg, []f64{1e-4}, []f64{1e-3}, h3[:], nil)
		ok4 := opt.hessian_from_gradient(gfun, x, []f64{1e-3}, h1[:], nil)
		expect(
			&passed,
			&total,
			ok1 &&
			ok2 &&
			e1 <= 1e-10 &&
			e2 <= 1e-8 &&
			h1[1] == h1[2] &&
			h2[1] == h2[2] &&
			!ok3 &&
			!ok4,
			fmt.tprintf(
				"hessian_from_gradient: exp(x) sin y + x²y³ = exact (Richardson %.1e, plain %.1e), symmetric; ok = false outside the domain, wrong lengths",
				e1,
				e2,
			),
		)
	}

	// --------------------------------------------------------- Nelder-Mead
	{
		rosen :: proc(x: []f64, _: rawptr) -> f64 {
			return (1 - x[0]) * (1 - x[0]) + 100 * (x[1] - x[0] * x[0]) * (x[1] - x[0] * x[0])
		}
		xs, f, conv := opt.nelder_mead(rosen, []f64{-1.2, 1}, nil, 5000, 1e-14, xtol = 1e-8)
		defer delete(xs)
		x0, f0, c0 := opt.nelder_mead(rosen, []f64{}, nil)
		defer delete(x0)
		expect(
			&passed,
			&total,
			conv &&
			abs(xs[0] - 1) <= 1e-6 &&
			abs(xs[1] - 1) <= 1e-6 &&
			f == rosen(xs, nil) &&
			len(x0) == 0 &&
			f0 == 0 &&
			c0,
			fmt.tprintf("nelder_mead: Rosenbrock to (1, 1) (f = %.1e); no parameters", f),
		)
	}

	fmt.printf("optimize toolkit: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
