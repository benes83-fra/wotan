package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "core:math"
import "core:math/rand"
import "core:mem"

// Weights for combining models by their predictions, and K-fold
// cross-validation, as R's loo package (Yao, Vehtari, Simpson and Gelman
// 2018):
//
// - loo_model_weights from the models' pointwise elpd (loo, waic or
//   kfold results over the same observations):
//   - .Stacking maximizes Σ_i log Σ_k w_k exp(elpd_ik) over the simplex:
//     the mixture of the models' leave-one-out predictive distributions
//     that predicts best. Unlike posterior model probabilities it does not
//     put all weight on one of several similar models.
//   - .Pseudo_BMA_Plus: w_k ∝ exp(elpd_k), averaged over Bayesian
//     bootstrap draws of the observations, which accounts for the
//     uncertainty of the elpd estimates.
//   - .Pseudo_BMA: w_k ∝ exp(elpd_k).
// - kfold_split and kfold_split_grouped assign observations to K folds;
//   kfold refits a model without each fold and scores its predictions of
//   the fold, for when PSIS-LOO is unreliable (many k̂ above the
//   threshold) or groups rather than observations are left out.

Model_Weight_Method :: enum {
	Stacking,
	Pseudo_BMA_Plus,
	Pseudo_BMA,
}

// The weights of models (each with pointwise elpd over the same n
// observations). bootstrap: Bayesian bootstrap draws for .Pseudo_BMA_Plus
// (0 = 1000, as loo). ok = false for no models or different observations.
// Allocated; delete it.
loo_model_weights :: proc(
	models: []Loo_Result,
	method := Model_Weight_Method.Stacking,
	bootstrap := 0,
	allocator := context.allocator,
) -> (
	weights: []f64,
	ok: bool,
) {
	K := len(models)
	if K < 1 {return}
	n := len(models[0].pointwise)
	if n < 1 {return}
	for m in models {
		if len(m.pointwise) != n {return}
		for v in m.pointwise {if !_finite1(v) {return}}
	}
	weights = make([]f64, K, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	switch method {
	case .Pseudo_BMA:
		z := make([]f64, K, context.temp_allocator)
		for m, k in models {for v in m.pointwise {z[k] += v}}
		_softmax(z, weights)
	case .Pseudo_BMA_Plus:
		B := bootstrap if bootstrap > 0 else 1000
		a := make([]f64, n, context.temp_allocator)
		z := make([]f64, K, context.temp_allocator)
		wb := make([]f64, K, context.temp_allocator)
		for _ in 0 ..< B {
			t := 0.0
			for &v in a {
				v = st.exponential_random(st.Exponential{1})
				t += v
			}
			// z_k = n Σ_i a_i elpd_ik with Dirichlet(1) weights a
			for m, k in models {
				s := 0.0
				for v, i in m.pointwise {s += a[i] * v}
				z[k] = f64(n) * s / t
			}
			_softmax(z, wb)
			for k in 0 ..< K {weights[k] += wb[k]}
		}
		for &v in weights {v /= f64(B)}
	case .Stacking:
		_stacking(models, weights)
	}
	return weights, true
}

@(private = "file")
_softmax :: proc(z, out: []f64) {
	mx := math.inf_f64(-1)
	for v in z {mx = max(mx, v)}
	t := 0.0
	for v, k in z {
		out[k] = math.exp(v - mx)
		t += out[k]
	}
	for &v in out {v /= t}
}

// Stacking: the maximum of the concave f(w) = Σ_i log Σ_k w_k P_ik over the
// simplex (P_ik = exp(elpd_ik - max_k elpd_ik)), by Newton's method on the
// face of the active models with the step cut at the simplex's edge, then
// the KKT check of the others: at the optimum ∂f/∂w_k = n for the active
// models and ≤ n for those at zero.
@(private = "file")
_stacking :: proc(models: []Loo_Result, weights: []f64) {
	K := len(models)
	n := len(models[0].pointwise)
	if K == 1 {
		weights[0] = 1
		return
	}
	P := make([]f64, n * K, context.temp_allocator)
	for i in 0 ..< n {
		mx := math.inf_f64(-1)
		for m in models {mx = max(mx, m.pointwise[i])}
		for m, k in models {P[i * K + k] = math.exp(m.pointwise[i] - mx)}
	}
	f := proc(P, wt: []f64, n, K: int) -> f64 {
		s := 0.0
		for i in 0 ..< n {
			d := 0.0
			for k in 0 ..< K {d += P[i * K + k] * wt[k]}
			s += math.ln(d)
		}
		return s
	}
	active := make([]bool, K, context.temp_allocator)
	for k in 0 ..< K {
		weights[k] = 1 / f64(K)
		active[k] = true
	}
	g := make([]f64, K, context.temp_allocator)
	H := make([]f64, K * K, context.temp_allocator)
	A := make([]f64, K * K, context.temp_allocator)
	idx := make([]int, K, context.temp_allocator)
	x := make([]f64, K, context.temp_allocator)
	one := make([]f64, K, context.temp_allocator)
	d := make([]f64, K, context.temp_allocator)
	trial := make([]f64, K, context.temp_allocator)
	fw := f(P, weights, n, K)
	for _ in 0 ..< 500 {
		// gradient and Hessian of f at weights
		for &v in g {v = 0}
		for &v in H {v = 0}
		for i in 0 ..< n {
			s := 0.0
			for k in 0 ..< K {s += P[i * K + k] * weights[k]}
			for k in 0 ..< K {
				g[k] += P[i * K + k] / s
				for l in 0 ..< K {H[k * K + l] += P[i * K + k] * P[i * K + l] / (s * s)}
			}
		}
		m := 0
		for k in 0 ..< K {if active[k] {idx[m] = k; m += 1}}
		// Newton on the face: (-H) d + ν 1 = g, Σ d = 0, with -H regularized
		tr := 0.0
		for a in 0 ..< m {tr += H[idx[a] * K + idx[a]]}
		eps := 1e-12 * tr / f64(m)
		for a in 0 ..< m {
			for b in 0 ..< m {A[a * m + b] = H[idx[a] * K + idx[b]] + (eps if a == b else 0)}
		}
		if !la.chol_factor(A[:m * m], m) {break}
		for a in 0 ..< m {x[a], one[a] = g[idx[a]], 1}
		la.chol_solve(A[:m * m], m, x[:m])
		la.chol_solve(A[:m * m], m, one[:m])
		sx, s1 := 0.0, 0.0
		for a in 0 ..< m {sx += x[a]; s1 += one[a]}
		nu := sx / s1
		for &v in d {v = 0}
		step := 0.0
		for a in 0 ..< m {
			d[idx[a]] = x[a] - nu * one[a]
			step = max(step, abs(d[idx[a]]))
		}
		// the largest step that stays on the simplex
		tmax, hit := 1.0, -1
		for k in 0 ..< K {
			if d[k] < 0 && weights[k] + d[k] < 0 {
				t := -weights[k] / d[k]
				if t < tmax {tmax, hit = t, k}
			}
		}
		// near the optimum f is flat to rounding while the weights are
		// still off by sqrt(ε): finish with full Newton steps
		newton := hit < 0 && step < 1e-6
		if newton {
			for k in 0 ..< K {weights[k] += d[k]}
			fw = f(P, weights, n, K)
			if step > 1e-15 {continue}
		}
		// backtracking on f
		t := tmax
		improved := false
		for _ in 0 ..< (0 if newton else 60) {
			for k in 0 ..< K {trial[k] = max(0, weights[k] + t * d[k])}
			if t == tmax && hit >= 0 {trial[hit] = 0}
			ft := f(P, trial, n, K)
			if ft >= fw {
				copy(weights, trial)
				improved = ft > fw
				fw = ft
				if t == tmax && hit >= 0 {active[hit] = false}
				break
			}
			t *= 0.5
		}
		if step > 1e-13 && improved {continue}
		// converged on the face: KKT for the inactive models
		best, add := f64(n) * (1 + 1e-12), -1
		for k in 0 ..< K {
			if !active[k] && g[k] > best {best, add = g[k], k}
		}
		if add < 0 {break}
		active[add] = true
	}
	t := 0.0
	for &v in weights {
		v = max(v, 0)
		t += v
	}
	for &v in weights {v /= t}
}

// Random folds 1 .. k for n observations, as loo's kfold_split_random:
// fold sizes differ by at most one. Values 0 .. k-1. Allocated; nil for
// k < 2 or k > n.
kfold_split :: proc(n, k: int, allocator := context.allocator) -> []int {
	if k < 2 || k > n {return nil}
	perm := make([]int, n, allocator)
	for i in 0 ..< n {perm[i] = i}
	rand.shuffle(perm)
	folds := make([]int, n, allocator)
	for i in 0 ..< n {folds[perm[i]] = i * k / n}
	delete(perm, allocator)
	return folds
}

// Random folds 0 .. k-1 that keep every group (values 0 .. G-1) together,
// with the groups spread evenly over the folds, as loo's
// kfold_split_grouped. Allocated; nil for k < 2, more folds than groups or
// a negative group.
kfold_split_grouped :: proc(groups: []int, k: int, allocator := context.allocator) -> []int {
	G := 0
	for g in groups {
		if g < 0 {return nil}
		G = max(G, g + 1)
	}
	if k < 2 || k > G {return nil}
	gf := kfold_split(G, k, context.temp_allocator)
	defer delete(gf, context.temp_allocator)
	folds := make([]int, len(groups), allocator)
	for g, i in groups {folds[i] = gf[g]}
	return folds
}

// A model refitted without one fold: the log likelihood of each test
// observation under each of S posterior draws given the training
// observations, S x len(test), row-major, allocated with allocator.
Kfold_Fit :: #type proc(
	train: []int,
	test: []int,
	data: rawptr,
	allocator: mem.Allocator,
) -> (
	log_lik: []f64,
	ok: bool,
)

// K-fold cross-validation: for every fold k of folds (values 0 .. K-1, one
// per observation), fit is called with the other observations as train and
// the fold as test; elpd_i = log mean_s p(y_i | θ_s). The result is a
// Loo_Result with p NaN and no k̂; compare models with loo_compare and
// loo_model_weights. ok = false for an empty fold, a failed fit or a log
// likelihood of the wrong size or with a NaN or +Inf. Free with
// loo_destroy.
kfold :: proc(
	folds: []int,
	fit: Kfold_Fit,
	data: rawptr = nil,
	allocator := context.allocator,
) -> (
	res: Loo_Result,
	ok: bool,
) {
	n := len(folds)
	if n < 2 || fit == nil {return}
	K := 0
	for f in folds {
		if f < 0 {return}
		K = max(K, f + 1)
	}
	if K < 2 {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	res = Loo_Result {
		pointwise   = make([]f64, n, allocator),
		n_obs       = n,
		k_threshold = math.nan_f64(),
		allocator   = allocator,
	}
	train := make([dynamic]int, 0, n, context.temp_allocator)
	test := make([dynamic]int, 0, n, context.temp_allocator)
	for k in 0 ..< K {
		clear(&train)
		clear(&test)
		for f, i in folds {
			if f == k {append(&test, i)} else {append(&train, i)}
		}
		if len(test) == 0 || len(train) == 0 {
			loo_destroy(&res)
			return {}, false
		}
		ll, fok := fit(train[:], test[:], data, context.allocator)
		S, dok := _ll_dims(ll, len(test))
		if !fok || !dok {
			delete(ll)
			loo_destroy(&res)
			return {}, false
		}
		res.n_draws = max(res.n_draws, S)
		col := make([]f64, S, context.temp_allocator)
		for i, t in test {
			for s in 0 ..< S {col[s] = ll[s * len(test) + t]}
			res.pointwise[i] = _lse(col) - math.ln(f64(S))
		}
		delete(ll)
	}
	_ic_totals(&res, math.nan_f64())
	return res, true
}
