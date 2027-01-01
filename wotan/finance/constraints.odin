// wotan/finance/constraints.odin
package finance

import l "../linalg"
import "core:math"
import "core:mem"
import "core:slice"

// ============================================================================
// Portfolio Constraints
// ============================================================================
// The feasible set is C = {Σw = 1, lo ≤ w_i ≤ hi} ∩ {min_g ≤ Σ_{i∈g} w_i ≤ max_g},
// with lo = 0 for no_short_selling (raised to min_weight when that is > 0) and
// hi = max_weight when > 0. With min_weight_if_held, min_weight applies only to
// the assets held: each weight is 0 or in [min_weight, hi] (and never negative).
// That set is not convex; the optimizers and project_constraints then search
// the assets held exactly, by branch and bound over the convex relaxations.
PortfolioConstraints :: struct {
	no_short_selling:   bool, // weights >= 0
	max_weight:         f64, // weights <= max_weight (0 = no limit)
	min_weight:         f64, // weights >= min_weight (0 = no limit)
	min_weight_if_held: bool, // min_weight only for weights that are not 0
	group_limits:       []GroupLimit, // sector/asset class limits
}

GroupLimit :: struct {
	asset_indices: []int, // indices of assets in this group (no duplicates)
	max_weight:    f64, // sum of weights in group <= max_weight (0 = no upper limit)
	min_weight:    f64, // sum of weights in group >= min_weight (0 = no lower limit)
}

// ============================================================================
// Projection Operators
// ============================================================================

// Euclidean projection onto the simplex {w ≥ 0, Σw = 1} (Duchi et al. 2008)
project_simplex :: proc(weights: []f64, allocator: mem.Allocator = context.allocator) -> []f64 {
	n := len(weights)
	result := make([]f64, n, allocator)
	if n == 0 {return result}
	sorted := slice.clone(weights, context.temp_allocator)
	defer delete(sorted, context.temp_allocator)
	slice.sort(sorted)
	slice.reverse(sorted)

	cumsum, theta := 0.0, 0.0
	for j in 0 ..< n {
		cumsum += sorted[j]
		t := (cumsum - 1.0) / f64(j + 1)
		if sorted[j] - t > 0.0 {theta = t}
	}
	for i in 0 ..< n {result[i] = math.max(weights[i] - theta, 0.0)}
	return result
}

// Clip to min_weight <= w <= max_weight in place (max_w = 0: no upper limit).
// A clip, not a projection onto the budget: the sum changes
project_box :: proc(weights: []f64, min_w: f64, max_w: f64) {
	for i in 0 ..< len(weights) {
		if weights[i] < min_w {
			weights[i] = min_w
		}
		if max_w > 0.0 && weights[i] > max_w {
			weights[i] = max_w
		}
	}
}

// Scale each over-limit group down to its upper limit, and raise each group
// below its lower limit by an equal amount per asset, in place (the sum changes)
project_groups :: proc(weights: []f64, groups: []GroupLimit) {
	for group in groups {
		sum, cnt := 0.0, 0
		for idx in group.asset_indices {
			if idx >= 0 && idx < len(weights) {
				sum += weights[idx]
				cnt += 1
			}
		}
		if group.max_weight > 0.0 && sum > group.max_weight && sum > 1e-10 {
			scale := group.max_weight / sum
			for idx in group.asset_indices {
				if idx >= 0 && idx < len(weights) {
					weights[idx] *= scale
				}
			}
		} else if group.min_weight != 0.0 && sum < group.min_weight && cnt > 0 {
			shift := (group.min_weight - sum) / f64(cnt)
			for idx in group.asset_indices {
				if idx >= 0 && idx < len(weights) {
					weights[idx] += shift
				}
			}
		}
	}
}

// Nearest point of the feasible set (see PortfolioConstraints), as a new slice;
// the input is not modified
project_constraints :: proc(
	weights: []f64,
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	if _semicontinuous(constraints) {
		// nearest point of the non-convex set: min ‖w − weights‖² by branch and bound
		o := _Objective {
			kind  = .Distance,
			point = weights,
			scale = 1.0,
		}
		return _spg_minimize(
			&o,
			constraints,
			nil,
			0,
			len(weights),
			10_000,
			1e-13,
			allocator,
			weights,
		)
	}
	result := slice.clone(weights, allocator)
	_project_constraints_exact(result, constraints)
	return result
}

@(private = "file")
_semicontinuous :: proc(c: PortfolioConstraints) -> bool {
	return c.min_weight_if_held && c.min_weight > 0.0
}

// Per-asset bounds of a branch-and-bound node (nil: the constraints' own bounds)
@(private = "file")
_Bounds :: struct {
	lo, hi: []f64,
}

// Exact Euclidean projection onto C in place. If the box cannot hold a budget of
// 1 the weights end at the nearest bound
@(private)
_project_constraints_exact :: proc(v: []f64, c: PortfolioConstraints) {
	_project_feasible(v, c, nil, 0)
}

// Bounds of every asset. relaxed: the branch-and-bound relaxation of
// min_weight_if_held (0 ≤ w ≤ hi); otherwise min_weight is a plain lower bound
// (projections outside the branch and bound, e.g. risk parity, which holds
// every asset)
@(private = "file")
_asset_bounds :: proc(c: PortfolioConstraints, relaxed: bool) -> (lo, hi: f64) {
	lo = -math.F64_MAX
	if c.no_short_selling || c.min_weight_if_held {lo = 0.0}
	if c.min_weight > 0.0 && !(relaxed && c.min_weight_if_held) {lo = math.max(lo, c.min_weight)}
	hi = c.max_weight if c.max_weight > 0.0 else math.F64_MAX
	return
}

// Projection onto C, intersected with {μᵀw = target} when mu is given.
// Box, budget and target: w_i = clamp(v_i - θ - φ μ_i, lo, hi), θ and φ by nested
// bisection (μᵀw is monotone in φ). Group limits are added with Dykstra's
// alternating projections, that set last so the result meets the budget, bounds
// and target exactly. False when no portfolio meets the bounds and the group
// limits: v is then a compromise that meets the bounds, budget and target only
@(private = "file")
_project_feasible :: proc(
	v: []f64,
	c: PortfolioConstraints,
	mu: []f64,
	target: f64,
	nb: ^_Bounds = nil,
) -> bool {
	n := len(v)
	if n == 0 {return true}
	slo, shi := _asset_bounds(c, false)
	lo := make([]f64, n, context.temp_allocator)
	hi := make([]f64, n, context.temp_allocator)
	defer {delete(lo, context.temp_allocator); delete(hi, context.temp_allocator)}
	for i in 0 ..< n {
		lo[i], hi[i] = slo, shi
		if nb != nil {lo[i], hi[i] = nb.lo[i], nb.hi[i]}
	}

	lo_sum, hi_sum := 0.0, 0.0
	for i in 0 ..< n {lo_sum += lo[i]; hi_sum += hi[i]}
	box_ok := lo_sum <= 1.0 + 1e-9 && hi_sum >= 1.0 - 1e-9
	m := len(c.group_limits)
	if m == 0 || !box_ok {
		_project_box_budget_target(v, lo, hi, mu, target)
		return box_ok
	}
	n_sets := m

	inc := make([]f64, (n_sets + 1) * n, context.temp_allocator)
	defer delete(inc, context.temp_allocator)
	prev := make([]f64, n, context.temp_allocator)
	defer delete(prev, context.temp_allocator)
	inc_prev := make([]f64, len(inc), context.temp_allocator)
	defer delete(inc_prev, context.temp_allocator)
	// Dykstra has converged when neither the point nor the increments move: after
	// a long gradient step the box clamps saturate and the point can stay put for
	// many sweeps while the increments still drift towards the projection
	scale := 1.0
	for x in v {scale = math.max(scale, math.abs(x))}
	shifts := make([]f64, m, context.temp_allocator)
	defer delete(shifts, context.temp_allocator)
	check := 64 // sweeps before the next feasibility check
	for sweep in 1 ..= 20_000 {
		copy(prev, v)
		copy(inc_prev, inc)
		for k in 0 ..< n_sets {
			p := inc[k * n:(k + 1) * n]
			for i in 0 ..< n {v[i] += p[i]; p[i] = v[i]}
			// projection onto the slab min_g ≤ Σ_{i∈g} w_i ≤ max_g
			g := c.group_limits[k]
			s, cnt := 0.0, 0
			for idx in g.asset_indices {
				if idx >= 0 && idx < n {s += v[idx]; cnt += 1}
			}
			gmax := g.max_weight if g.max_weight > 0.0 else math.F64_MAX
			gmin := g.min_weight if g.min_weight != 0.0 else -math.F64_MAX
			shift := 0.0
			if s > gmax {shift = (s - gmax) / f64(max(cnt, 1))}
			if s < gmin {shift = (s - gmin) / f64(max(cnt, 1))}
			shifts[k] = shift
			if shift != 0.0 && cnt > 0 {
				for idx in g.asset_indices {
					if idx >= 0 && idx < n {v[idx] -= shift}
				}
			}
			for i in 0 ..< n {p[i] -= v[i]}
		}
		p := inc[n_sets * n:]
		for i in 0 ..< n {v[i] += p[i]; p[i] = v[i]}
		_project_box_budget_target(v, lo, hi, mu, target)
		for i in 0 ..< n {p[i] -= v[i]}

		change, inc_change := 0.0, 0.0
		for i in 0 ..< n {change = math.max(change, math.abs(v[i] - prev[i]))}
		for q, i in inc {inc_change = math.max(inc_change, math.abs(q - inc_prev[i]))}
		if change <= 1e-15 && inc_change <= 1e-15 * scale {break}
		if sweep == check {
			if _groups_infeasible(shifts, c, lo, hi, mu, target) {return false}
			check *= 2
		}
	}
	return true
}

// Whether the Dykstra increments λ_k 1_g of the group limits prove that no
// portfolio meets them: one that did would have
// Σ_k λ_k Σ_{i∈g_k} w_i ≤ R = Σ_k (λ_k max_k or, for λ_k < 0, λ_k min_k), so the
// limits are out of reach when the left side exceeds R for every w within the
// bounds, budget and target. Its minimum there is bounded from below by the dual
// function of the target's multiplier φ, which is concave. On limits that
// contradict each other the increments grow until this holds.
@(private = "file")
_groups_infeasible :: proc(
	lambda: []f64,
	c: PortfolioConstraints,
	lo, hi, mu: []f64,
	target: f64,
) -> bool {
	n := len(lo)
	cost := make([]f64, 2 * n, context.temp_allocator)
	defer delete(cost, context.temp_allocator)
	tilted := cost[n:]
	R, size := 0.0, 0.0
	for g, k in c.group_limits {
		if lambda[k] == 0 {continue}
		R += lambda[k] * (g.max_weight if lambda[k] > 0 else g.min_weight)
		size += math.abs(lambda[k])
		for i in g.asset_indices {if i >= 0 && i < n {cost[i] += lambda[k]}}
	}
	if size == 0 {return false}
	span := 1.0
	for i in 0 ..< n {
		for b in ([2]f64{lo[i], hi[i]}) {
			if math.abs(b) < _NO_BOUND {span = math.max(span, math.abs(b))} else {span = _NO_BOUND}
		}
	}
	tol := 1e-9 + 1e-15 * f64(n) * span

	if mu == nil {
		least, _ := _min_over_box(cost[:n], nil, lo, hi)
		return least > R + tol * size
	}
	// the projection moves a target out of reach of the bounds to the nearest
	// return they allow
	for i in 0 ..< n {tilted[i] = -mu[i]}
	least, _ := _min_over_box(mu, nil, lo, hi)
	most, _ := _min_over_box(tilted, nil, lo, hi)
	t := math.clamp(target, least, -most)
	mu_max := 0.0
	for x in mu {mu_max = math.max(mu_max, math.abs(x))}
	if mu_max == 0 {return false}

	// bisection on the slope μᵀw(φ) − t
	a, b := math.inf_f64(-1), math.inf_f64(1)
	phi, step := 0.0, size / mu_max
	for _ in 0 ..< 120 {
		for i in 0 ..< n {tilted[i] = cost[i] + phi * mu[i]}
		value, ret := _min_over_box(tilted, mu, lo, hi)
		if value - phi * t > R + tol * (size + math.abs(phi) * mu_max) {return true}
		if ret > t {a = phi} else if ret < t {b = phi} else {break}
		if math.is_inf(b) {
			phi += step
			step *= 2
		} else if math.is_inf(a) {
			phi -= step
			step *= 2
		} else {
			mid := 0.5 * (a + b)
			if mid <= a || mid >= b {break}
			phi = mid
		}
	}
	return false
}

// Bounds beyond this count as this in the feasibility check
@(private = "file")
_NO_BOUND :: 1e6

// min costᵀw over lo ≤ w ≤ hi, Σw = 1 (the cheapest assets filled first), and
// muᵀw at the minimum
@(private = "file")
_min_over_box :: proc(cost, mu, lo, hi: []f64) -> (least, ret: f64) {
	n := len(cost)
	Item :: struct {
		cost: f64,
		i:    int,
	}
	order := make([]Item, n, context.temp_allocator)
	defer delete(order, context.temp_allocator)
	left := 1.0
	for x, i in cost {
		order[i] = {x, i}
		left -= math.max(lo[i], -_NO_BOUND)
	}
	slice.sort_by(order, proc(a, b: Item) -> bool {
		return a.cost < b.cost || (a.cost == b.cost && a.i < b.i)
	})
	for it in order {
		l := math.max(lo[it.i], -_NO_BOUND)
		w := l + math.clamp(left, 0.0, math.min(hi[it.i], _NO_BOUND) - l)
		left -= w - l
		least += it.cost * w
		if mu != nil {ret += mu[it.i] * w}
	}
	return
}

// w_i = clamp(v_i - θ - φ μ_i, lo, hi) with Σw = 1 and μᵀw = target (φ = 0
// without mu). μᵀw(φ) is non-increasing in φ, so φ is found by bisection. A
// target outside the attainable range ends at the nearest attainable return: the
// projection onto the portfolios with the least or the largest return
@(private = "file")
_project_box_budget_target :: proc(v: []f64, lo, hi: []f64, mu: []f64, target: f64) {
	if mu == nil {
		_project_box_budget(v, lo, hi)
		return
	}
	if _project_extreme_return(v, lo, hi, mu, target, 1) || _project_extreme_return(v, lo, hi, mu, target, -1) {return}
	orig := slice.clone(v, context.temp_allocator)
	defer delete(orig, context.temp_allocator)
	at :: proc(v, orig, mu: []f64, phi: f64, lo, hi: []f64) -> f64 {
		for i in 0 ..< len(v) {v[i] = orig[i] - phi * mu[i]}
		_project_box_budget(v, lo, hi)
		return l.dot_simd(mu, v)
	}
	// scale φ to the data: one unit of φ moves the weights by about |μ|
	mu_max := 0.0
	for x in mu {mu_max = math.max(mu_max, math.abs(x))}
	if mu_max == 0 {
		_project_box_budget(v, lo, hi)
		return
	}
	step := 1.0 / mu_max
	a, b := 0.0, 0.0
	for at(v, orig, mu, a, lo, hi) < target && step < 1e300 {a -= step; step *= 2}
	step = 1.0 / mu_max
	for at(v, orig, mu, b, lo, hi) > target && step < 1e300 {b += step; step *= 2}
	for _ in 0 ..< 200 {
		mid := 0.5 * (a + b)
		if mid <= a || mid >= b {break}
		if at(v, orig, mu, mid, lo, hi) > target {a = mid} else {b = mid}
	}
	at(v, orig, mu, 0.5 * (a + b), lo, hi)
}

// If target is not above the least return (side = 1) or not below the largest
// (side = -1) the bounds and the budget allow: v becomes the nearest portfolio
// with that return. False, v unchanged, if it is inside or there is no extreme.
// That portfolio holds the assets on the good side of some return at their best
// bound, the others at the opposite one; only assets that tie there share the
// rest of the budget
@(private = "file")
_project_extreme_return :: proc(v, lo, hi, mu: []f64, target, side: f64) -> bool {
	n := len(v)
	// the sum of a side's bounds, infinite when one of them is not set
	bound :: proc(x: f64) -> f64 {return math.inf_f64(1) if x >= math.F64_MAX else math.inf_f64(-1) if x <= -math.F64_MAX else x}
	order := make([]int, n, context.temp_allocator)
	defer delete(order, context.temp_allocator)
	for &k, i in order {k = i}
	Key :: struct {
		mu:   []f64,
		side: f64,
	}
	key := Key{mu, side}
	slice.sort_by_with_data(order, proc(a, b: int, user: rawptr) -> bool {
			k := (^Key)(user)
			x, y := k.side * k.mu[a], k.side * k.mu[b]
			return x < y || (x == y && a < b)
		}, &key)
	rest := make([]f64, n + 1, context.temp_allocator) // Σ lo of order[i:]
	defer delete(rest, context.temp_allocator)
	for i := n - 1; i >= 0; i -= 1 {rest[i] = rest[i + 1] + bound(lo[order[i]])}

	held := 0.0 // Σ hi of the assets before the tie
	for i := 0; i < n; {
		j := i
		tie_lo, tie_hi := 0.0, 0.0
		for j < n && mu[order[j]] == mu[order[i]] {
			tie_lo += bound(lo[order[j]])
			tie_hi += bound(hi[order[j]])
			j += 1
		}
		if math.is_inf(held) {return false}
		if math.is_inf(rest[j]) || held + tie_hi + rest[j] < 1.0 && j < n {
			held += tie_hi
			i = j
			continue
		}
		least, size := 0.0, 0.0
		budget := 1.0 - held - rest[j]
		for k, q in order {
			x := hi[k] if q < i else lo[k]
			if q >= i && q < j {continue}
			least += mu[k] * x
			size += math.abs(mu[k] * x)
		}
		least += mu[order[i]] * budget
		size += math.abs(mu[order[i]] * budget)
		if side * (target - least) > 1e-15 * size {return false}
		for k, q in order {if q < i {v[k] = hi[k]} else if q >= j {v[k] = lo[k]}}
		tie := make([]f64, 3 * (j - i), context.temp_allocator)
		defer delete(tie, context.temp_allocator)
		m := j - i
		for k, q in order[i:j] {tie[q], tie[m + q], tie[2 * m + q] = v[k], lo[k], hi[k]}
		_project_box_budget(tie[:m], tie[m:2 * m], tie[2 * m:], budget)
		for k, q in order[i:j] {v[k] = tie[q]}
		return true
	}
	return false
}

// w_i = clamp(v_i - θ, lo_i, hi_i) with Σw = total
@(private = "file")
_project_box_budget :: proc(v: []f64, lo, hi: []f64, total := 1.0) {
	n := len(v)
	excess :: proc(v: []f64, theta: f64, lo, hi: []f64, total: f64) -> f64 {
		s := 0.0
		for x, i in v {s += math.clamp(x - theta, lo[i], hi[i])}
		return s - total
	}
	// bracket the root of the decreasing excess(θ), starting from the unclamped θ
	mean := 0.0
	for x in v {mean += x}
	a := (mean - total) / f64(n)
	b := a
	step := 1.0
	for excess(v, a, lo, hi, total) < 0 && step < 1e300 {a -= step; step *= 2}
	step = 1.0
	for excess(v, b, lo, hi, total) > 0 && step < 1e300 {b += step; step *= 2}
	for _ in 0 ..< 200 {
		mid := 0.5 * (a + b)
		if mid <= a || mid >= b {break}
		if excess(v, mid, lo, hi, total) > 0 {a = mid} else {b = mid}
	}
	theta := 0.5 * (a + b)
	for &x, i in v {x = math.clamp(x - theta, lo[i], hi[i])}
}

// ============================================================================
// Objectives
// ============================================================================

// Compute portfolio variance: w' Σ w
portfolio_variance :: proc(weights: []f64, cov: ^l.Matrix(f64)) -> f64 {
	n := len(weights)
	var := 0.0
	for i in 0 ..< n {
		var += weights[i] * l.dot_simd(cov.data[i * cov.cols:i * cov.cols + n], weights)
	}
	return var
}

// Compute portfolio variance gradient: 2 Σ w
portfolio_variance_gradient :: proc(
	weights: []f64,
	cov: ^l.Matrix(f64),
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	n := len(weights)
	grad := make([]f64, n, allocator)
	for i in 0 ..< n {
		grad[i] = 2.0 * l.dot_simd(cov.data[i * cov.cols:i * cov.cols + n], weights)
	}
	return grad
}

// Negative Sharpe ratio -(μᵀw - rf) / σ(w); 1e10 for a zero-volatility portfolio
negative_sharpe :: proc(weights: []f64, returns: []f64, cov: ^l.Matrix(f64), rf: f64) -> f64 {
	port_return := l.dot_simd(weights, returns)
	port_vol := math.sqrt(math.max(portfolio_variance(weights, cov), 0.0))
	if port_vol < 1e-10 {
		return 1e10 // Avoid division by zero
	}
	return -(port_return - rf) / port_vol
}

// Gradient of the negative Sharpe ratio: -(μ σ - (μᵀw - rf) Σw / σ) / σ²
negative_sharpe_gradient :: proc(
	weights: []f64,
	returns: []f64,
	cov: ^l.Matrix(f64),
	rf: f64,
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	n := len(weights)
	grad := make([]f64, n, allocator)
	port_return := l.dot_simd(weights, returns)
	port_vol := math.sqrt(math.max(portfolio_variance(weights, cov), 0.0))
	if port_vol < 1e-10 {
		return grad
	}
	excess := port_return - rf
	for i in 0 ..< n {
		sigma_w := l.dot_simd(cov.data[i * cov.cols:i * cov.cols + n], weights)
		grad[i] = -(returns[i] * port_vol - excess * sigma_w / port_vol) / (port_vol * port_vol)
	}
	return grad
}

// ============================================================================
// Constrained Portfolio Optimization
// ============================================================================
// All solve min f(w) over the feasible set by spectral projected gradient
// (Birgin, Martínez & Raydan 2000): Barzilai-Borwein steps, a non-monotone
// Armijo line search and the exact projection. Variance and the mean-variance
// utility are convex and the negative Sharpe ratio is pseudoconvex where the
// excess return is positive, so a stationary point is the global optimum.
// Iteration stops when the projected gradient step ‖P(w - ∇f) - w‖∞ falls below
// tol (f scaled to O(1)).

@(private = "file")
_Objective_Kind :: enum {
	Variance,
	Sharpe,
	Utility, // gamma/2 w'Σw - μ'w
	Custom,
	Distance, // ‖w − point‖² (the projection onto a non-convex set)
}

@(private = "file")
_Objective :: struct {
	kind:  _Objective_Kind,
	cov:   ^l.Matrix(f64),
	mu:    []f64,
	rf:    f64,
	gamma: f64,
	scale: f64, // the objective is multiplied by this
	f:     proc(w: []f64, user: rawptr) -> f64,
	grad:  proc(w, g: []f64, user: rawptr),
	user:  rawptr,
	point: []f64,
}

@(private = "file")
_obj_value :: proc(o: ^_Objective, w: []f64) -> f64 {
	switch o.kind {
	case .Sharpe:
		return o.scale * negative_sharpe(w, o.mu, o.cov, o.rf)
	case .Utility:
		return o.scale * (0.5 * o.gamma * portfolio_variance(w, o.cov) - l.dot_simd(o.mu, w))
	case .Custom:
		return o.scale * o.f(w, o.user)
	case .Distance:
		s := 0.0
		for x, i in w {s += (x - o.point[i]) * (x - o.point[i])}
		return o.scale * s
	case .Variance:
	}
	return o.scale * portfolio_variance(w, o.cov)
}

@(private = "file")
_obj_grad :: proc(o: ^_Objective, w, g: []f64) {
	n := len(w)
	switch o.kind {
	case .Sharpe:
		gs := negative_sharpe_gradient(w, o.mu, o.cov, o.rf, context.temp_allocator)
		for i in 0 ..< n {g[i] = o.scale * gs[i]}
		delete(gs, context.temp_allocator)
	case .Utility:
		for i in 0 ..< n {
			g[i] =
				o.scale *
				(o.gamma * l.dot_simd(o.cov.data[i * o.cov.cols:i * o.cov.cols + n], w) - o.mu[i])
		}
	case .Custom:
		o.grad(w, g, o.user)
		for i in 0 ..< n {g[i] *= o.scale}
	case .Distance:
		for i in 0 ..< n {g[i] = 2.0 * o.scale * (w[i] - o.point[i])}
	case .Variance:
		for i in 0 ..< n {
			g[i] = 2.0 * o.scale * l.dot_simd(o.cov.data[i * o.cov.cols:i * o.cov.cols + n], w)
		}
	}
}

@(private = "file")
_spg_minimize :: proc(
	o: ^_Objective,
	c: PortfolioConstraints,
	target_mu: []f64,
	target: f64,
	n: int,
	max_iter: int,
	tol: f64,
	allocator: mem.Allocator,
	init: []f64 = nil,
) -> []f64 {
	if _semicontinuous(c) {
		return _bb_minimize(o, c, target_mu, target, n, max_iter, tol, allocator, init)
	}
	return _spg_relaxed(o, c, target_mu, target, n, max_iter, tol, allocator, init, nil)
}

// Branch and bound for min_weight_if_held: a node fixes some assets out (w = 0)
// and some in (w ≥ min_weight); its convex relaxation, solved by SPG, bounds
// every portfolio below it. An asset strictly between 0 and min_weight is
// branched on (out first if it is below min_weight / 2). Depth first, at most
// _BB_MAX_NODES nodes; the best portfolio meeting all constraints is returned.
@(private = "file")
_BB_MAX_NODES :: 20_000

@(private = "file")
_bb_minimize :: proc(
	o: ^_Objective,
	c: PortfolioConstraints,
	target_mu: []f64,
	target: f64,
	n: int,
	max_iter: int,
	tol: f64,
	allocator: mem.Allocator,
	init: []f64,
) -> []f64 {
	Node :: struct {
		lo, hi: []f64,
	}
	mw := c.min_weight
	base_lo, base_hi := _asset_bounds(c, true)
	stack := make([dynamic]Node, 0, 64, context.temp_allocator)
	defer {
		for nd in stack {delete(nd.lo, context.temp_allocator); delete(nd.hi, context.temp_allocator)}
		delete(stack)
	}
	root := Node{make([]f64, n, context.temp_allocator), make([]f64, n, context.temp_allocator)}
	for i in 0 ..< n {root.lo[i], root.hi[i] = base_lo, base_hi}
	append(&stack, root)
	best: []f64
	best_f := math.inf_f64(1)
	feas_tol := 1e-9

	for nodes := 0; len(stack) > 0 && nodes < _BB_MAX_NODES; nodes += 1 {
		nd := pop(&stack)
		defer {delete(nd.lo, context.temp_allocator); delete(nd.hi, context.temp_allocator)}
		b := _Bounds{nd.lo, nd.hi}
		w := _spg_relaxed(
			o,
			c,
			target_mu,
			target,
			n,
			max_iter,
			tol,
			context.temp_allocator,
			init,
			&b,
		)
		defer delete(w, context.temp_allocator)
		if !_bb_feasible(w, c, &b, target_mu, target, feas_tol) {continue} 	// empty node
		f := _obj_value(o, w)
		if f >= best_f - 1e-12 * max(1.0, abs(best_f)) {continue} 	// bound
		// branch on the asset deepest inside (0, min_weight)
		k, depth := -1, 0.0
		for i in 0 ..< n {
			if nd.lo[i] < mw && nd.hi[i] > 0.0 && w[i] > feas_tol && w[i] < mw - feas_tol {
				d := min(w[i], mw - w[i])
				if d > depth {k, depth = i, d}
			}
		}
		if k < 0 {
			// every weight is 0 or ≥ min_weight: snap the tiny ones and accept
			if best != nil {delete(best, allocator)}
			best = make([]f64, n, allocator)
			copy(best, w)
			best_f = f
			continue
		}
		out := Node {
			slice.clone(nd.lo, context.temp_allocator),
			slice.clone(nd.hi, context.temp_allocator),
		}
		out.hi[k] = 0.0
		in_ := Node {
			slice.clone(nd.lo, context.temp_allocator),
			slice.clone(nd.hi, context.temp_allocator),
		}
		in_.lo[k] = mw
		// the child explored first is pushed last
		if w[k] < 0.5 * mw {append(&stack, in_, out)} else {append(&stack, out, in_)}
	}
	if best == nil {
		// no portfolio meets the constraints: the relaxation's solution
		return _spg_relaxed(o, c, target_mu, target, n, max_iter, tol, allocator, init, nil)
	}
	for &x in best {if abs(x) <= feas_tol {x = 0.0}}
	return best
}

// The relaxed solution meets the budget, the node's bounds, the group limits
// and the target (a node whose bounds cannot hold them is empty)
@(private = "file")
_bb_feasible :: proc(
	w: []f64,
	c: PortfolioConstraints,
	b: ^_Bounds,
	mu: []f64,
	target: f64,
	tol: f64,
) -> bool {
	s := 0.0
	for x, i in w {
		s += x
		if x < b.lo[i] - tol || x > b.hi[i] + tol {return false}
	}
	if abs(s - 1.0) > tol {return false}
	for g in c.group_limits {
		gs := 0.0
		for idx in g.asset_indices {if idx >= 0 && idx < len(w) {gs += w[idx]}}
		if g.max_weight > 0.0 && gs > g.max_weight + tol {return false}
		if g.min_weight != 0.0 && gs < g.min_weight - tol {return false}
	}
	if mu != nil && abs(l.dot_simd(mu, w) - target) > tol * max(1.0, abs(target)) {return false}
	return true
}

// SPG on the convex set (with per-asset bounds when nb is given)
@(private = "file")
_spg_relaxed :: proc(
	o: ^_Objective,
	c: PortfolioConstraints,
	target_mu: []f64,
	target: f64,
	n: int,
	max_iter: int,
	tol: f64,
	allocator: mem.Allocator,
	init: []f64,
	nb: ^_Bounds,
) -> []f64 {
	MEMORY :: 10
	ALPHA_MIN, ALPHA_MAX :: 1e-30, 1e30
	w := make([]f64, n, allocator)
	if n == 0 {return w}
	buf := make([]f64, 5 * n, context.temp_allocator)
	defer delete(buf, context.temp_allocator)
	g, d, wn, gn, pg :=
		buf[0:n], buf[n:2 * n], buf[2 * n:3 * n], buf[3 * n:4 * n], buf[4 * n:5 * n]

	for i in 0 ..< n {w[i] = init[i] if init != nil else 1.0 / f64(n)}
	// no portfolio meets the constraints: nothing to minimize over
	if !_project_feasible(w, c, target_mu, target, nb) {return w}
	f := _obj_value(o, w)
	_obj_grad(o, w, g)
	history: [MEMORY]f64
	for &h in history {h = f}

	pg_norm :: proc(
		w, g, pg: []f64,
		c: PortfolioConstraints,
		mu: []f64,
		target: f64,
		nb: ^_Bounds,
	) -> f64 {
		for i in 0 ..< len(w) {pg[i] = w[i] - g[i]}
		_project_feasible(pg, c, mu, target, nb)
		r := 0.0
		for i in 0 ..< len(w) {r = math.max(r, math.abs(pg[i] - w[i]))}
		return r
	}
	alpha := 1.0
	if r := pg_norm(w, g, pg, c, target_mu, target, nb);
	   r > 0 {alpha = math.clamp(1.0 / r, ALPHA_MIN, ALPHA_MAX)}

	for k in 0 ..< max_iter {
		if pg_norm(w, g, pg, c, target_mu, target, nb) < tol {break}
		for i in 0 ..< n {d[i] = w[i] - alpha * g[i]}
		_project_feasible(d, c, target_mu, target, nb)
		gd := 0.0
		for i in 0 ..< n {
			d[i] -= w[i]
			gd += g[i] * d[i]
		}
		if gd >= 0 {break} 	// no descent left at round-off level

		f_max := history[0]
		for h in history {f_max = math.max(f_max, h)}
		lambda := 1.0
		fn: f64
		for _ in 0 ..< 60 {
			for i in 0 ..< n {wn[i] = w[i] + lambda * d[i]}
			fn = _obj_value(o, wn)
			if fn <= f_max + 1e-4 * lambda * gd {break}
			// safeguarded quadratic interpolation
			lt := -0.5 * lambda * lambda * gd / (fn - f - lambda * gd)
			lambda = math.clamp(lt, 0.1 * lambda, 0.5 * lambda)
		}
		_obj_grad(o, wn, gn)
		sy, ss := 0.0, 0.0
		for i in 0 ..< n {
			s := wn[i] - w[i]
			sy += s * (gn[i] - g[i])
			ss += s * s
		}
		copy(w, wn)
		copy(g, gn)
		if sy > 0 {
			alpha = math.clamp(ss / sy, ALPHA_MIN, ALPHA_MAX)
		} else {
			// no positive curvature along the step (non-convex objectives): restart from
			// the initial step rule. Birgin et al.'s ALPHA_MAX here makes the next trial
			// point w - 1e30 g, whose projection keeps only ~1e14 of rounding noise
			r := pg_norm(w, g, pg, c, target_mu, target, nb)
			alpha = math.clamp(1.0 / r, ALPHA_MIN, ALPHA_MAX) if r > 0 else 1.0
		}
		f = fn
		history[k % MEMORY] = f
	}
	return w
}

// Mean of the covariance diagonal, to scale the variance objective to O(1)
@(private = "file")
_variance_scale :: proc(cov: ^l.Matrix(f64)) -> f64 {
	n := cov.rows
	s := 0.0
	for i in 0 ..< n {s += cov.data[i * cov.cols + i]}
	return f64(n) / s if s > 0 else 1.0
}

// Constrained minimum variance portfolio: min wᵀΣw over the feasible set
constrained_min_variance_portfolio :: proc(
	cov: ^l.Matrix(f64),
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
	max_iter: int = 10_000,
	tol: f64 = 1e-12,
) -> []f64 {
	o := _Objective {
		cov   = cov,
		scale = _variance_scale(cov),
	}
	return _spg_minimize(&o, constraints, nil, 0, cov.rows, max_iter, tol, allocator)
}

// Constrained maximum Sharpe ratio portfolio: max (μᵀw - rf)/σ(w) over the
// feasible set. Global when some feasible portfolio beats rf
constrained_max_sharpe_portfolio :: proc(
	returns: []f64,
	cov: ^l.Matrix(f64),
	rf: f64,
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
	max_iter: int = 10_000,
	tol: f64 = 1e-12,
) -> []f64 {
	o := _Objective {
		kind  = .Sharpe,
		cov   = cov,
		mu    = returns,
		rf    = rf,
		scale = 1.0,
	}
	return _spg_minimize(&o, constraints, nil, 0, len(returns), max_iter, tol, allocator)
}

// Constrained mean-variance portfolio: min wᵀΣw over the feasible set with
// μᵀw = target_return exactly (the target is part of the projection). The
// target must be attainable under the constraints
constrained_mean_variance_portfolio :: proc(
	returns: []f64,
	cov: ^l.Matrix(f64),
	target_return: f64,
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
	max_iter: int = 10_000,
	tol: f64 = 1e-12,
) -> []f64 {
	o := _Objective {
		cov   = cov,
		scale = _variance_scale(cov),
	}
	return _spg_minimize(
		&o,
		constraints,
		returns,
		target_return,
		len(returns),
		max_iter,
		tol,
		allocator,
	)
}

// Constrained mean-variance utility portfolio: max μᵀw - (γ/2) wᵀΣw over the
// feasible set (unconstrained: risk_aversion_portfolio)
constrained_risk_aversion_portfolio :: proc(
	returns: []f64,
	cov: ^l.Matrix(f64),
	gamma: f64,
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
	max_iter: int = 10_000,
	tol: f64 = 1e-12,
) -> []f64 {
	o := _Objective {
		kind  = .Utility,
		cov   = cov,
		mu    = returns,
		gamma = gamma,
		scale = 1.0,
	}
	return _spg_minimize(&o, constraints, nil, 0, len(returns), max_iter, tol, allocator)
}

// min f(w) over the feasible set for a user objective and its gradient (scale both
// to O(1): tol applies to the projected gradient step), from init (nil = equal
// weights). Global only for convex f; for others a stationary point near init
constrained_minimize :: proc(
	n: int,
	f: proc(w: []f64, user: rawptr) -> f64,
	grad: proc(w, g: []f64, user: rawptr),
	user: rawptr,
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
	init: []f64 = nil,
	max_iter: int = 10_000,
	tol: f64 = 1e-12,
) -> []f64 {
	assert(init == nil || len(init) == n, "constrained_minimize: init must have n weights")
	o := _Objective {
		kind  = .Custom,
		f     = f,
		grad  = grad,
		user  = user,
		scale = 1.0,
	}
	return _spg_minimize(&o, constraints, nil, 0, n, max_iter, tol, allocator, init)
}

// ============================================================================
// Strict Constraint Enforcement
// ============================================================================

// The nearest feasible weights (exact projection, new slice). The optimizers
// above already return feasible weights; this is for weights from elsewhere
enforce_constraints :: proc(
	weights: []f64,
	constraints: PortfolioConstraints,
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	return project_constraints(weights, constraints, allocator)
}
