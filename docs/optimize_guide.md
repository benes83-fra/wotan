# The `optimize` package: a user guide

`wotan/optimize` holds Wotan's numerical solvers. It finds roots and minima of functions of one variable, runs Newton's method on smooth objectives with known derivatives, computes Hessians by finite differences, minimises without derivatives by Nelder–Mead, and solves assignment problems. It also contains L-BFGS, nonlinear least squares and calibration, and the optimisers that train neural networks. The other packages are built on it: the statistics package fits its maximum-likelihood models with `newton_maximize` and finds the noncentrality limits of its effect-size intervals with `find_root_monotone`, and the ARIMA-type and Holt–Winters fits use `nelder_mead`.

This guide covers the general-purpose solvers, with one worked problem: whether the temperature at launch affected O-ring damage on the space shuttle. It assumes you know basic Odin and have read the [core user guide](core_guide.md). Every example was compiled and run against the current code, and the output shown is the real output.

## Contents

1. [Setup](#1-setup)
2. [Choosing a solver](#2-choosing-a-solver)
3. [Newton's method](#3-newtons-method)
4. [Hessians from a gradient](#4-hessians-from-a-gradient)
5. [Functions of one variable: roots and minima](#5-functions-of-one-variable-roots-and-minima)
6. [Nelder–Mead](#6-neldermead)
7. [Linear assignment](#7-linear-assignment)
8. [Memory management](#8-memory-management)
9. [Accuracy and validation](#9-accuracy-and-validation)
10. [Quick reference](#10-quick-reference)

## 1. Setup

```odin
import optim "wotan/optimize"
```

Every solver takes the function as a procedure and passes a `user_data: rawptr` through to it unchanged. Put your data in a struct and pass a pointer to it; the procedure casts it back. The procedure types are:

| Type | Signature | Used by |
|---|---|---|
| `Scalar_Func` | `proc(x: f64, user_data: rawptr) -> f64` | `find_root`, `find_root_from`, `find_root_monotone`, `minimize_scalar` |
| `Newton_Func` | `proc(x, grad, hess: []f64, user_data: rawptr) -> (f: f64, ok: bool)` | `newton_minimize`, `newton_maximize` |
| `Gradient_Func` | `proc(x, grad: []f64, user_data: rawptr) -> (f: f64, ok: bool)` | `hessian_from_gradient` |
| `ObjectiveFunc` | `proc(x: []f64, user_data: rawptr) -> f64` | `nelder_mead` |
| `ValueGradFunc` | `proc(x, grad: []f64, user_data: rawptr) -> f64` | `lbfgs_minimize` |

The example of this guide is the record of the 23 shuttle launches before the Challenger accident: the temperature at launch in °F, and whether any O-ring showed thermal damage. Its log-likelihood under a logistic regression, P(damage) = 1 / (1 + exp(−(b0 + b1 · temp))), with the gradient and the Hessian when they are asked for:

```odin
Launches :: struct {
    temp, damage: []f64,
}

loglik :: proc(b, g, h: []f64, data: rawptr) -> (f64, bool) {
    d := (^Launches)(data)
    ll := 0.0
    if g != nil {g[0], g[1] = 0, 0}
    if h != nil {h[0], h[1], h[2], h[3] = 0, 0, 0, 0}
    for t, i in d.temp {
        eta := b[0] + b[1] * t
        p := 1 / (1 + math.exp(-eta))
        ll += d.damage[i] * eta - math.log1p(math.exp(eta))
        if g != nil {
            g[0] += d.damage[i] - p
            g[1] += (d.damage[i] - p) * t
        }
        if h != nil {
            w := p * (1 - p)
            h[0] -= w
            h[1] -= w * t
            h[2] -= w * t
            h[3] -= w * t * t
        }
    }
    return ll, true
}

d := Launches {
    temp   = {66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78, 67, 53, 67, 75, 70, 81, 76, 79, 75, 76, 58},
    damage = {0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1},
}
```

The statistics package has this model ready made (`stats.glm`); it is written out here to show the solvers.

## 2. Choosing a solver

| Problem | Solver |
|---|---|
| a root of f(x) = 0 between two points where f changes sign | `find_root`, `find_root_from` |
| a root of a monotone f, with no bracket known | `find_root_monotone` |
| the minimum of f(x) on an interval | `minimize_scalar` |
| a smooth objective of a few dozen parameters, with gradient and Hessian | `newton_minimize`, `newton_maximize` |
| the Hessian when only the gradient is known (standard errors) | `hessian_from_gradient` |
| a smooth objective with a gradient, many parameters or no Hessian | `lbfgs_minimize` ([ML guide](ml_guide.md#minimising-your-own-function-with-l-bfgs)) |
| a sum of squared residuals, box bounds | `least_squares` ([ML guide](ml_guide.md#minimising-your-own-function-with-l-bfgs)) |
| calibrating a model to market prices, box bounds, no gradient | `calibrate` ([ML guide](ml_guide.md#minimising-your-own-function-with-l-bfgs)) |
| an objective without derivatives, a handful of parameters | `nelder_mead` |
| training a network: SGD, Adam, RMSProp, learning-rate schedules | `optimizer_*` ([neural networks guide, section 6](nn_guide.md#6-optimisers-and-training-loops)) |

Newton's method needs the Hessian but converges in a few iterations to the last digit, and the Hessian at the end gives standard errors. L-BFGS needs only the gradient and scales to many parameters, but approaches the optimum more slowly. Nelder–Mead needs neither and is the slowest; use it for a few parameters when derivatives are not available.

## 3. Newton's method

`newton_maximize(f, x, user_data, options)` maximises f from the starting point `x`, which receives the maximiser. `newton_minimize` minimises in the same way. The procedure fills `grad` and `hess` (row-major n × n) when they are not nil. The maximum-likelihood fit of the launch data, with standard errors from the inverse of the negative Hessian:

```odin
// standard errors from the 2 x 2 Hessian of the log-likelihood
std_errors :: proc(h: []f64) -> (se0, se1: f64) {
    det := h[0] * h[3] - h[1] * h[2]
    return math.sqrt(-h[3] / det), math.sqrt(-h[0] / det)
}

b := []f64{0, 0}
r := optim.newton_maximize(loglik, b, &d)
h: [4]f64
loglik(b, nil, h[:], &d)
se0, se1 := std_errors(h[:])
fmt.printfln("b0 = %.4f (se %.4f), b1 = %.4f (se %.4f)", b[0], se0, b[1], se1)
fmt.printfln("log-likelihood %.6f after %d iterations, converged %v", r.f, r.iterations, r.converged)
fmt.printfln("P(damage) at 31 °F: %.4f", 1 / (1 + math.exp(-(b[0] + b[1] * 31))))
```

```
b0 = 15.0429 (se 7.3786), b1 = -0.2322 (se 0.1082)
log-likelihood -10.157596 after 7 iterations, converged true
P(damage) at 31 °F: 0.9996
```

These are the estimates of statsmodels' `Logit` (and R's `glm`). Each degree colder multiplies the odds of damage by exp(0.2322) ≈ 1.26. At 31 °F, far below the coldest of these launches (53 °F), the fitted probability is close to 1: an extrapolation, but its direction is clear.

Each step solves (−H + λI) s = g by Cholesky (H + λI for minimising), with λ = 0 unless the Hessian has the wrong sign far from the optimum, and then halves the step until f does not fall (rise, for minimising). How the search behaves:
- **Domain.** Return `ok = false` where f is not defined, for example a negative scale. The step is then halved, as for a step that makes f worse.
- **Convergence.** `converged` is true when the step, relative to max(1, |x_j|) in each component, falls below 1e-15, or below 1e-12 for three steps in a row (the rounding floor). Newton converges quadratically, so this costs only a step or two more than a loose tolerance.
- **Not converged.** `converged` is false when `options.max_iter` (default 100) is reached, the derivatives overflow, no halving of the step stops f from getting worse, or `options.stop` returns true. The stop procedure, `proc(x: []f64, user_data: rawptr) -> bool`, is called after every step; the statistics package uses it to stop when a parameter runs to infinity.
- **The result.** `Newton_Result` holds `f` at the final x, `iterations`, `converged`, and `ok`, which is false only when f is not defined at the starting point (or at an accepted point when it is evaluated again).

## 4. Hessians from a gradient

When the gradient is known but the Hessian is not, `hessian_from_gradient(g, x, steps, hess, user_data, richardson)` computes it by central differences of the gradient: column j is (g(x + h_j e_j) − g(x − h_j e_j)) / (2 h_j), with h_j = `steps[j]`. With `richardson = true` (the default) the differences at h_j and h_j / 2 are combined to cancel the h² error term. The result is symmetrised. The launch model's standard errors from its gradient alone:

```odin
grad :: proc(x, g: []f64, data: rawptr) -> (f64, bool) {return loglik(x, g, nil, data)}
hd: [4]f64
ok := optim.hessian_from_gradient(grad, b, []f64{1e-3, 1e-5}, hd[:], &d)
d0, d1 := std_errors(hd[:])
fmt.printfln("standard errors %.10f, %.10f (exact %.10f, %.10f), ok %v", d0, d1, se0, se1, ok)
```

```
standard errors 7.3786363852, 0.1082365217 (exact 7.3786363849, 0.1082365216), ok true
```

Richardson extrapolation makes the error fall as h⁴ instead of h². Choose each step near the scale on which the gradient changes: about 1e-3 times the parameter's typical size with Richardson extrapolation, 1e-5 without. The slope multiplies temperatures near 70, so its step is smaller. `ok` is false when the gradient procedure returns `ok = false` or a non-finite value at a point it needs (a step outside the domain: make it smaller), or when `steps` and `hess` do not have the lengths n and n².

## 5. Functions of one variable: roots and minima

`find_root(f, a, b, user_data, x_tol)` returns the root of f inside [a, b], where f(a) and f(b) have opposite signs; `find_root_from(f, a, b, fa, fb, user_data, x_tol)` does the same when f(a) and f(b) are already known. It uses regula falsi with the Illinois modification, and takes a bisection step whenever three steps have not halved the bracket. So it converges on any function that changes sign, and superlinearly near a simple root.

`find_root_monotone(f, x0, step, user_data, increasing)` needs no bracket: for a monotone f it steps from x0 by step, 2·step, 4·step, ... towards the root until f changes sign, then runs `find_root` on that bracket. `increasing` says which way f runs.

`minimize_scalar(f, a, b, user_data, x_tol)` returns the minimum of f on [a, b] and the value there, by Brent's method (golden-section steps with parabolic interpolation), as R's `optimize`.

Together they give the profile-likelihood interval of the temperature effect. For a fixed slope b1, `minimize_scalar` finds the best intercept. The interval holds the slopes whose likelihood-ratio statistic against the maximum stays below 3.84, the 95% point of χ² with one degree of freedom:

```odin
Profile :: struct {
    d:      ^Launches,
    b1:     f64, // the fixed slope
    b0_hat: f64,
    ll_max: f64,
}

// the largest log-likelihood with the slope fixed at b1
profile_ll :: proc(b1: f64, p: ^Profile) -> f64 {
    p.b1 = b1
    neg :: proc(b0: f64, data: rawptr) -> f64 {
        p := (^Profile)(data)
        ll, _ := loglik([]f64{b0, p.b1}, nil, nil, p.d)
        return -ll
    }
    _, f := optim.minimize_scalar(neg, p.b0_hat - 100, p.b0_hat + 100, p)
    return -f
}

// likelihood-ratio statistic minus the 95% point of chi-squared(1)
gap :: proc(b1: f64, data: rawptr) -> f64 {
    p := (^Profile)(data)
    return 2 * (p.ll_max - profile_ll(b1, p)) - 3.841458820694124
}

p := Profile{d = &d, b0_hat = b[0], ll_max = r.f}
// the LR test rejects b1 = 0, so the upper limit lies between b1 and 0
upper, ok_u := optim.find_root(gap, b[1], 0, &p)
// no such bound below: step down from b1 until gap changes sign
lower, ok_l := optim.find_root_monotone(gap, b[1], se1, &p, increasing = false)
fmt.printfln("95%% profile-likelihood interval for b1: [%.4f, %.4f] (%v, %v)", lower, upper, ok_l, ok_u)
fmt.printfln("Wald interval:                         [%.4f, %.4f]", b[1] - 1.959963984540054 * se1, b[1] + 1.959963984540054 * se1)
```

```
95% profile-likelihood interval for b1: [-0.5154, -0.0608] (true, true)
Wald interval:                         [-0.4443, -0.0200]
```

With 23 launches and 7 damaged ones, the likelihood is far from quadratic, and the Wald interval (estimate ± 1.96 se) is shifted. Both exclude 0: colder launches had more damage.

Details:
- **Accuracy.** The root finders stop when the bracket is narrower than `x_tol` (default 0) or than 4e-16 relative to its ends, so the default is the root to the last digit. `find_root_monotone` stops at 1e-17 · step. `minimize_scalar` finds x to within about 2 (1.5e-8 |x| + `x_tol` / 3), with `x_tol` defaulting to 1e-10: near a minimum f changes only quadratically, so its rounding hides any finer position. The value at the minimum is accurate to the last digit; the profile above needs only that.
- **Infinite values.** f may return ±Inf, for example the logarithm of 0 at an end of the bracket. Such values steer the bracket, with bisection while an end is infinite.
- **Failure.** All of them return `(x, ok)`. `find_root` returns ok = false and NaN when f(a) and f(b) have the same sign or one is NaN, or when a > b. When f is NaN inside the bracket, the search stops there with ok = false. `find_root_monotone` returns ok = false when f is NaN on the way, or when no sign change is found before the steps overflow (x is then ±Inf).
- **Local minima.** `minimize_scalar` finds a local minimum, starting at a + 0.382 (b − a). For a function with several minima, narrow [a, b] first, for example by a scan on a grid.

## 6. Nelder–Mead

`nelder_mead(f, x0, user_data, max_iter, tol, xtol, allocator)` minimises a function of several variables without derivatives. The simplex starts at x0 and the n points that add 0.05 to one coordinate of x0 each, and moves by reflection, expansion, contraction and shrinking. The launch model once more, from the log-likelihood alone:

```odin
negll :: proc(x: []f64, data: rawptr) -> f64 {
    ll, _ := loglik(x, nil, nil, data)
    return -ll
}
x, f, conv := optim.nelder_mead(negll, []f64{0, 0}, &d, max_iter = 5000, tol = 1e-12, xtol = 1e-9)
defer delete(x)
fmt.printfln("b0 = %.4f, b1 = %.4f, log-likelihood %.6f, converged %v", x[0], x[1], -f, conv)
fmt.printfln("difference to Newton: %.1e, %.1e", abs(x[0] - b[0]), abs(x[1] - b[1]))
```

```
b0 = 15.0429, b1 = -0.2322, log-likelihood -10.157596, converged true
difference to Newton: 2.4e-07, 3.5e-09
```

It returns the best vertex (allocated in `allocator`), f there, and whether it converged: the values at the vertices differ by less than `tol` (default 1e-8) and, with `xtol > 0`, every vertex is within `xtol` of the best one in every coordinate. Without `xtol`, a flat spread of values can stop the search on a ridge far from the minimum. `tol` is absolute: scale it to the size of f, because a spread below f's rounding error (about 2e-16 · |f|) is never reached and the run then uses all `max_iter` iterations (default 1000). At the end of the budget it still returns its best vertex. As above, Nelder–Mead reaches the minimum less precisely than Newton's method; restarting from its result with a fresh simplex often gains a few digits, and the ARIMA fits do so.

## 7. Linear assignment

`linear_sum_assignment(cost, rows, cols, maximize, allocator)` solves the assignment problem, as SciPy's function of the same name: given a `rows x cols` cost matrix (row-major), pair rows with columns, each at most once, so that the total cost of the `min(rows, cols)` pairs is smallest (largest with `maximize = true`). It returns `col_for_row`, the column of every row, with -1 for the rows left out when there are more rows than columns. The algorithm is the shortest augmenting path method that SciPy uses (Crouse 2016), O(n³) for an n x n matrix.

A common use is to match the labels of a clustering to known classes. A Gaussian mixture fitted to the iris measurements (see the [ML guide](ml_guide.md#gaussian-mixtures)) numbers its three clusters arbitrarily. Which cluster is which species? Count the points of every cluster and species, and choose the pairing with the most points in agreement:

```odin
// counts[c * 3 + s]: points of cluster c and species s
counts: [9]f64
for c, i in g.labels {counts[c * 3 + species_of[i]] += 1}
species, ok := optim.linear_sum_assignment(counts[:], 3, 3, maximize = true)
defer delete(species)
matched := 0.0
for s, c in species {matched += counts[c * 3 + s]}
fmt.printfln("cluster -> species %v, %v of 150 points agree", species, matched)
```

```
cluster -> species [0, 2, 1], 145 of 150 points agree
```

A cost of +Inf (-Inf when maximizing) forbids a pair. `ok` is false when the sizes do not match, for a NaN, or when no complete assignment avoids the forbidden pairs. The Bayesian mixtures use it to relabel their components (see the [Bayesian statistics guide](bayes_guide.md#label-switching)).

## 8. Memory management

`nelder_mead` and `linear_sum_assignment` return memory: free the point or the assignment with `delete`. The other solvers write into slices you pass (`x`, `hess`) and use `context.temp_allocator` for their work space, which they give back before returning. Your procedures can use the temporary allocator too; in a long loop, clear it with `free_all(context.temp_allocator)` between solves. Results of `lbfgs_minimize`, `least_squares` and `calibrate` are covered in the [ML guide](ml_guide.md#minimising-your-own-function-with-l-bfgs).

## 9. Accuracy and validation

The test [`optimize_toolkit_test.odin`](../tests/optimize_toolkit_test.odin) checks the solvers of this guide:
- **Roots** against 40-digit mpmath: Kepler's equation, a cubic, cos x = x (a decreasing function), ln x from −Inf at 0, eˣ = 10¹⁰ and the decreasing 1.2 − atan x, all to within 4.5e-16. It also checks `x_tol`, the number of evaluations (eˣ = 2 from [−10, 10]), the bisection safeguard on x^(1/9), where plain regula falsi stalls, and every failure case.
- **Minima:** exact minima and sin x + sin(10x/3) against mpmath, within the resolution stated in section 5.
- **Newton:** Rosenbrock's function from (−1.2, 1) to (1, 1) exactly; logistic and Poisson regressions on a binary covariate against their closed forms (to 2e-16); a step out of the domain; damping where the Hessian is indefinite; the stop procedure; maximising −f gives the same steps as minimising f.
- **Hessians:** exp(x) sin y + x² y³ against the exact Hessian, 9e-14 with Richardson extrapolation and 1e-11 without.

[`ml_mixture_reference_test.odin`](../tests/ml_mixture_reference_test.odin) checks `linear_sum_assignment` against SciPy and against brute force over every assignment: square, rectangular and maximizing problems from real data, forbidden pairs and an infeasible one. The optimal totals agree to 1.4e-16, and the assignments equal SciPy's wherever the optimum is unique.

The examples above match statsmodels' `Logit` (estimates, standard errors, log-likelihood) and a separate SciPy computation of the profile-likelihood interval. The solvers are also tested through the models built on them: the statistics package's maximum-likelihood regressions, noncentral confidence intervals and meta-analysis estimators (see the [statistics guide](stats_guide.md#43-accuracy-and-validation)), and the ARIMA and Holt–Winters fits ([analytics guide](analytics_guide.md)).

## 10. Quick reference

| Task | Procedure |
|---|---|
| root in a bracket | `find_root(f, a, b, user_data, x_tol = 0) -> (x, ok)` |
| root in a bracket, end values known | `find_root_from(f, a, b, fa, fb, user_data, x_tol = 0) -> (x, ok)` |
| root of a monotone function | `find_root_monotone(f, x0, step, user_data, increasing = true) -> (x, ok)` |
| minimum on an interval | `minimize_scalar(f, a, b, user_data, x_tol = 1e-10) -> (x, fx)` |
| Newton's method | `newton_minimize(f, x, user_data, options)`, `newton_maximize(...)` → `Newton_Result{f, iterations, converged, ok}`; `Newton_Options{max_iter, stop}` |
| Hessian by differences | `hessian_from_gradient(g, x, steps, hess, user_data, richardson = true) -> ok` |
| derivative-free minimum | `nelder_mead(f, x0, user_data, max_iter = 1000, tol = 1e-8, xtol = 0, allocator) -> (x, f, converged)` |
| assignment problem | `linear_sum_assignment(cost, rows, cols, maximize = false, allocator) -> (col_for_row, ok)` |
| L-BFGS, least squares, calibration | `lbfgs_minimize`, `least_squares`, `calibrate` ([ML guide](ml_guide.md#minimising-your-own-function-with-l-bfgs)) |
| training optimisers | `optimizer_init`, `optimizer_step`, `adam_update`, `lr_cosine`, ... ([neural networks guide](nn_guide.md#6-optimisers-and-training-loops)) |
| procedure types | `Scalar_Func`, `Newton_Func`, `Newton_Stop`, `Gradient_Func`, `ObjectiveFunc`, `ValueGradFunc` |
