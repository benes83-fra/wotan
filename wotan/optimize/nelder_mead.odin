package optimize

import "core:math"

// ============================================================================
// Nelder-Mead simplex minimisation (no derivatives)
// ============================================================================

// Minimizes f from x0 with the Nelder-Mead simplex (reflection 1, expansion
// 2, contraction 0.5, shrink 0.5), starting from x0 and the n points that
// add 0.05 to one coordinate of x0 each. Converged when the values at the
// vertices differ by less than tol and, with xtol > 0, every vertex is
// within xtol of the best one in every coordinate. tol is absolute: scale
// it to f, because a spread below f's rounding (about 2e-16 |f|) is never
// reached. Returns the best vertex (allocated in allocator) and f there.
nelder_mead :: proc(
	f: ObjectiveFunc,
	x0: []f64,
	user_data: rawptr,
	max_iter := 1000,
	tol := 1e-8,
	xtol := 0.0,
	allocator := context.allocator,
) -> (
	best_x: []f64,
	best_f: f64,
	converged: bool,
) {
	n := len(x0)
	if n == 0 {
		return make([]f64, 0, allocator), 0, true
	}

	ta := context.temp_allocator
	simplex := make([][]f64, n + 1, ta)
	values := make([]f64, n + 1, ta)
	for i in 0 ..< n + 1 {simplex[i] = make([]f64, n, ta)}
	defer {
		for v in simplex {delete(v, ta)}
		delete(values, ta)
		delete(simplex, ta)
	}

	copy(simplex[0], x0)
	for i in 1 ..< n + 1 {
		copy(simplex[i], simplex[0])
		simplex[i][i - 1] += 0.05
	}
	for i in 0 ..< n + 1 {values[i] = f(simplex[i], user_data)}

	centroid := make([]f64, n, ta)
	xr := make([]f64, n, ta)
	xe := make([]f64, n, ta)
	xc := make([]f64, n, ta)
	defer {
		delete(centroid, ta)
		delete(xr, ta)
		delete(xe, ta)
		delete(xc, ta)
	}

	alpha :: 1.0
	gamma :: 2.0
	rho :: 0.5
	sigma :: 0.5

	sort_simplex :: proc(simplex: [][]f64, values: []f64) {
		n := len(values) - 1
		for i in 0 ..< n + 1 {
			for j in i + 1 ..< n + 1 {
				if values[j] < values[i] {
					values[i], values[j] = values[j], values[i]
					simplex[i], simplex[j] = simplex[j], simplex[i]
				}
			}
		}
	}

	for _ in 0 ..< max_iter {
		sort_simplex(simplex, values)

		// a flat value spread alone can stop on a ridge far from the optimum
		// (a poorly scaled log-likelihood); xtol also requires a small simplex
		if math.abs(values[n] - values[0]) < tol {
			small := true
			if xtol > 0 {
				outer: for i in 1 ..< n + 1 {
					for j in 0 ..< n {
						if math.abs(simplex[i][j] - simplex[0][j]) >= xtol {
							small = false
							break outer
						}
					}
				}
			}
			if small {
				converged = true
				break
			}
		}

		// centroid of all but the worst vertex
		for j in 0 ..< n {centroid[j] = 0}
		for i in 0 ..< n {for j in 0 ..< n {centroid[j] += simplex[i][j]}}
		for j in 0 ..< n {centroid[j] /= f64(n)}

		for j in 0 ..< n {xr[j] = centroid[j] + alpha * (centroid[j] - simplex[n][j])}
		fr := f(xr, user_data)
		if fr >= values[0] && fr < values[n - 1] {
			copy(simplex[n], xr)
			values[n] = fr
			continue
		}
		if fr < values[0] {
			for j in 0 ..< n {xe[j] = centroid[j] + gamma * (xr[j] - centroid[j])}
			fe := f(xe, user_data)
			if fe < fr {
				copy(simplex[n], xe)
				values[n] = fe
			} else {
				copy(simplex[n], xr)
				values[n] = fr
			}
			continue
		}
		for j in 0 ..< n {xc[j] = centroid[j] + rho * (simplex[n][j] - centroid[j])}
		fc := f(xc, user_data)
		if fc < values[n] {
			copy(simplex[n], xc)
			values[n] = fc
			continue
		}
		for i in 1 ..< n + 1 {
			for j in 0 ..< n {simplex[i][j] = simplex[0][j] + sigma * (simplex[i][j] - simplex[0][j])}
			values[i] = f(simplex[i], user_data)
		}
	}

	// the last step may have placed a new best vertex anywhere
	sort_simplex(simplex, values)
	best_x = make([]f64, n, allocator)
	copy(best_x, simplex[0])
	return best_x, values[0], converged
}
