package ML

import l "../../linalg"
import "../../util"
import "core:math"
import "core:math/rand"
import "core:mem"

// ============================================================================
// Gaussian mixture models fitted by EM (scikit-learn's GaussianMixture)
// ============================================================================

// The covariance structure of the components (scikit-learn's covariance_type;
// mclust's VVV, EEE, VVI and VII). The layout of Gmm.covariances follows it:
//   Full      every component its own p x p matrix   (K x p x p values)
//   Tied      one p x p matrix shared by all         (p x p)
//   Diag      every component its own diagonal       (K x p)
//   Spherical every component its own variance σ_k² I (K)
Gmm_Covariance :: enum {
	Full,
	Tied,
	Diag,
	Spherical,
}

// How the first responsibilities are chosen (scikit-learn's init_params):
//   KMeans           one k-means run (k-means++ start); each point belongs to its cluster
//   KMeans_Plus_Plus k-means++ centres; each centre point alone starts a component
//   Random           uniform random responsibilities, normalized per point
//   Random_From_Data K distinct random points start one component each
Gmm_Init :: enum {
	KMeans,
	KMeans_Plus_Plus,
	Random,
	Random_From_Data,
}

Gmm_Params :: struct {
	n_components:     int,
	covariance:       Gmm_Covariance,
	tol:              f64, // 0 → 1e-3: stop when the mean log-likelihood per point changes by less
	reg_covar:        f64, // 0 → 1e-6 added to every covariance diagonal; < 0 → none
	max_iter:         int, // 0 → 100 EM iterations per start
	n_init:           int, // ≤ 0 → 1; the start with the highest final bound is kept
	init:             Gmm_Init,
	random_state:     int, // ≠ 0: reproducible runs from this seed; 0: global RNG
	// optional starting parameters (scikit-learn's weights_init, means_init and,
	// as covariances, precisions_init); given ones replace the init's
	weights_init:     []f64, // K, non-negative, summing to 1
	means_init:       []f64, // K x p
	covariances_init: []f64, // the layout of Gmm.covariances
}

Gmm :: struct {
	n_components:   int,
	n_features:     int,
	covariance:     Gmm_Covariance,
	weights:        []f64, // K mixing proportions
	means:          l.Matrix(f64), // K x p
	covariances:    []f64, // layout by covariance type (see Gmm_Covariance)
	log_likelihood: f64, // Σ_i log p(x_i) at the final parameters
	lower_bound:    f64, // the kept start's mean log-likelihood before its last M-step (scikit-learn's lower_bound_)
	n_iter:         int, // EM iterations of the kept start
	converged:      bool, // whether the kept start met tol
	labels:         []int, // most probable component of every training point
	chol:           []f64, // Cholesky factors (Full, Tied) or standard deviations (Diag, Spherical)
	allocator:      mem.Allocator,
}

gmm_free :: proc(g: ^Gmm) {
	delete(g.weights, g.allocator)
	l.matrix_free(&g.means)
	delete(g.covariances, g.allocator)
	delete(g.chol, g.allocator)
	delete(g.labels, g.allocator)
	g^ = {}
}

// the number of covariance values for K components of dimension p
gmm_covariance_len :: proc(c: Gmm_Covariance, k, p: int) -> int {
	switch c {
	case .Full:
		return k * p * p
	case .Tied:
		return p * p
	case .Diag:
		return k * p
	case .Spherical:
		return k
	}
	return 0
}

// The number of free parameters: K - 1 weights, K p means and the
// covariances (K p(p+1)/2, p(p+1)/2, K p or K)
gmm_n_parameters :: proc(g: ^Gmm) -> int {
	k, p := g.n_components, g.n_features
	cov := 0
	switch g.covariance {
	case .Full:
		cov = k * p * (p + 1) / 2
	case .Tied:
		cov = p * (p + 1) / 2
	case .Diag:
		cov = k * p
	case .Spherical:
		cov = k
	}
	return cov + k * p + k - 1
}

// Fits a K-component Gaussian mixture to the rows of X by EM, as
// scikit-learn's GaussianMixture: from the init's responsibilities (or
// the given starting parameters) it alternates E-steps (responsibilities
// r_ik ∝ w_k N(x_i | μ_k, Σ_k)) and M-steps (weighted means and
// covariances, reg_covar added to their diagonals) until the mean
// log-likelihood per point changes by less than tol. Covariances are
// accumulated about the new means. With n_init > 1 the start with the
// highest bound is kept; starts whose covariances stop being positive
// definite are skipped. ok = false (nothing allocated) for invalid
// parameters or when every start failed.
gmm_fit :: proc(
	X: ^l.Matrix(f64),
	params: Gmm_Params,
	allocator: mem.Allocator = context.allocator,
) -> (
	g: Gmm,
	ok: bool,
) {
	n, p, k := X.rows, X.cols, params.n_components
	if k < 1 || p < 1 || n < 2 || n < k || len(X.data) != n * p {return {}, false}
	for v in X.data {if math.is_nan(v) || math.is_inf(v) {return {}, false}}
	cl := gmm_covariance_len(params.covariance, k, p)
	if params.weights_init != nil {
		if len(params.weights_init) != k {return {}, false}
		s := 0.0
		for v in params.weights_init {
			if !(v >= 0 && v <= 1) {return {}, false}
			s += v
		}
		if abs(s - 1) > 1e-8 {return {}, false}
	}
	if params.means_init != nil && len(params.means_init) != k * p {return {}, false}
	if params.covariances_init != nil && len(params.covariances_init) != cl {return {}, false}

	o := params
	if o.tol == 0 {o.tol = 1e-3}
	if o.reg_covar == 0 {o.reg_covar = 1e-6} else if o.reg_covar < 0 {o.reg_covar = 0}
	if o.max_iter <= 0 {o.max_iter = 100}
	if o.n_init <= 0 {o.n_init = 1}

	rng_state := rand.create_u64(u64(o.random_state))
	gen := context.random_generator
	if o.random_state != 0 {gen = rand.default_random_generator(&rng_state)}
	context.random_generator = gen

	g = Gmm {
		n_components = k,
		n_features   = p,
		covariance   = o.covariance,
		weights      = make([]f64, k, allocator),
		means        = l.matrix_new(f64, k, p, allocator),
		covariances  = make([]f64, cl, allocator),
		chol         = make([]f64, cl, allocator),
		labels       = make([]int, n, allocator),
		allocator    = allocator,
	}
	cur := _Gmm_State {
		k     = k,
		p     = p,
		cov   = o.covariance,
		w     = make([]f64, k, context.temp_allocator),
		mu    = make([]f64, k * p, context.temp_allocator),
		sigma = make([]f64, cl, context.temp_allocator),
		chol  = make([]f64, cl, context.temp_allocator),
	}
	resp := make([]f64, n * k, context.temp_allocator)
	norm := make([]f64, n, context.temp_allocator)
	defer {
		delete(cur.w, context.temp_allocator)
		delete(cur.mu, context.temp_allocator)
		delete(cur.sigma, context.temp_allocator)
		delete(cur.chol, context.temp_allocator)
		delete(resp, context.temp_allocator)
		delete(norm, context.temp_allocator)
	}

	all_given := o.weights_init != nil && o.means_init != nil && o.covariances_init != nil
	best := math.inf_f64(-1)
	found := false
	for _ in 0 ..< o.n_init {
		// starting parameters
		if !all_given {
			if !_gmm_init_resp(X, o, resp) {continue}
			if !_gmm_m_step(X, resp, &cur, o.reg_covar, f64(n)) {continue}
		}
		if o.weights_init != nil {copy(cur.w, o.weights_init)}
		if o.means_init != nil {copy(cur.mu, o.means_init)}
		if o.covariances_init != nil {
			copy(cur.sigma, o.covariances_init)
			if !_gmm_factor(&cur) {break} 	// the same for every start
		}

		bound := math.inf_f64(-1)
		iters := 0
		conv := false
		failed := false
		for it in 1 ..= o.max_iter {
			prev := bound
			bound = _gmm_e_step(X, &cur, resp, norm) / f64(n)
			if !_gmm_m_step(X, resp, &cur, o.reg_covar, 0) {failed = true; break}
			iters = it
			if abs(bound - prev) < o.tol {conv = true; break}
		}
		if failed || math.is_nan(bound) {continue}
		if bound > best || !found {
			best = bound
			found = true
			copy(g.weights, cur.w)
			copy(g.means.data, cur.mu)
			copy(g.covariances, cur.sigma)
			copy(g.chol, cur.chol)
			g.lower_bound = bound
			g.n_iter = iters
			g.converged = conv
		}
	}
	if !found {
		gmm_free(&g)
		return {}, false
	}

	// final responsibilities at the kept parameters
	copy(cur.w, g.weights)
	copy(cur.mu, g.means.data)
	copy(cur.chol, g.chol)
	g.log_likelihood = _gmm_e_step(X, &cur, resp, norm)
	for i in 0 ..< n {g.labels[i] = _argmax(resp[i * k:(i + 1) * k])}
	return g, true
}

// log p(x_i) for every row of X
gmm_score_samples :: proc(
	g: ^Gmm,
	X: ^l.Matrix(f64),
	allocator: mem.Allocator = context.allocator,
) -> []f64 {
	assert(X.cols == g.n_features, "gmm_score_samples: X has the wrong number of columns")
	out := make([]f64, X.rows, allocator)
	resp := make([]f64, X.rows * g.n_components, context.temp_allocator)
	defer delete(resp, context.temp_allocator)
	st := _gmm_view(g)
	_gmm_e_step(X, &st, resp, out)
	return out
}

// the mean log-likelihood per row of X (scikit-learn's score)
gmm_score :: proc(g: ^Gmm, X: ^l.Matrix(f64)) -> f64 {
	lp := gmm_score_samples(g, X, context.temp_allocator)
	defer delete(lp, context.temp_allocator)
	s := 0.0
	for v in lp {s += v}
	return s / f64(X.rows)
}

// the responsibilities P(component k | x_i): an X.rows x K matrix
gmm_predict_proba :: proc(
	g: ^Gmm,
	X: ^l.Matrix(f64),
	allocator: mem.Allocator = context.allocator,
) -> l.Matrix(f64) {
	assert(X.cols == g.n_features, "gmm_predict_proba: X has the wrong number of columns")
	out := l.matrix_new(f64, X.rows, g.n_components, allocator)
	norm := make([]f64, X.rows, context.temp_allocator)
	defer delete(norm, context.temp_allocator)
	st := _gmm_view(g)
	_gmm_e_step(X, &st, out.data, norm)
	return out
}

// the most probable component of every row of X
gmm_predict :: proc(
	g: ^Gmm,
	X: ^l.Matrix(f64),
	allocator: mem.Allocator = context.allocator,
) -> []int {
	pr := gmm_predict_proba(g, X, context.temp_allocator)
	defer l.matrix_free(&pr)
	k := g.n_components
	out := make([]int, X.rows, allocator)
	for i in 0 ..< X.rows {out[i] = _argmax(pr.data[i * k:(i + 1) * k])}
	return out
}

// -2 log L + (number of parameters) log n: lower is better (scikit-learn's
// sign; mclust reports the negative)
gmm_bic :: proc(g: ^Gmm, X: ^l.Matrix(f64)) -> f64 {
	return -2 * gmm_score(g, X) * f64(X.rows) + f64(gmm_n_parameters(g)) * math.ln(f64(X.rows))
}

// -2 log L + 2 (number of parameters)
gmm_aic :: proc(g: ^Gmm, X: ^l.Matrix(f64)) -> f64 {
	return -2 * gmm_score(g, X) * f64(X.rows) + 2 * f64(gmm_n_parameters(g))
}

// n draws from the fitted mixture (rows of samples) and the component of
// each, from context.random_generator
gmm_sample :: proc(
	g: ^Gmm,
	n: int,
	allocator: mem.Allocator = context.allocator,
) -> (
	samples: l.Matrix(f64),
	labels: []int,
) {
	k, p := g.n_components, g.n_features
	samples = l.matrix_new(f64, n, p, allocator)
	labels = make([]int, n, allocator)
	z := make([]f64, p, context.temp_allocator)
	defer delete(z, context.temp_allocator)
	for i in 0 ..< n {
		u := rand.float64()
		c := k - 1
		acc := 0.0
		for j in 0 ..< k {
			acc += g.weights[j]
			if u < acc {c = j; break}
		}
		labels[i] = c
		for &v in z {v = rand.norm_float64()}
		x := samples.data[i * p:(i + 1) * p]
		mu := g.means.data[c * p:(c + 1) * p]
		switch g.covariance {
		case .Full, .Tied:
			lc := g.chol[c * p * p:(c + 1) * p * p] if g.covariance == .Full else g.chol
			for a in 0 ..< p {
				s := 0.0
				for b in 0 ..= a {s += lc[a * p + b] * z[b]}
				x[a] = mu[a] + s
			}
		case .Diag:
			for a in 0 ..< p {x[a] = mu[a] + g.chol[c * p + a] * z[a]}
		case .Spherical:
			for a in 0 ..< p {x[a] = mu[a] + g.chol[c] * z[a]}
		}
	}
	return
}

// ---------------------------------------------------------------------------
// model selection

// BIC over numbers of components and covariance types
Gmm_Selection :: struct {
	n_components: []int,
	covariances:  []Gmm_Covariance,
	bic:          []f64, // len(covariances) x len(n_components); NaN where the fit failed
	best:         Gmm, // the fit with the lowest BIC
	allocator:    mem.Allocator,
}

gmm_selection_free :: proc(s: ^Gmm_Selection) {
	delete(s.n_components, s.allocator)
	delete(s.covariances, s.allocator)
	delete(s.bic, s.allocator)
	gmm_free(&s.best)
	s^ = {}
}

// Fits every combination of n_components and covariance type with the other
// settings of params (the same random_state for each) and keeps the fit with
// the lowest BIC. ok = false when no fit succeeded.
gmm_select :: proc(
	X: ^l.Matrix(f64),
	n_components: []int,
	covariances: []Gmm_Covariance,
	params: Gmm_Params = {},
	allocator: mem.Allocator = context.allocator,
) -> (
	sel: Gmm_Selection,
	ok: bool,
) {
	if len(n_components) == 0 || len(covariances) == 0 {return {}, false}
	sel = Gmm_Selection {
		n_components = make([]int, len(n_components), allocator),
		covariances  = make([]Gmm_Covariance, len(covariances), allocator),
		bic          = make([]f64, len(n_components) * len(covariances), allocator),
		allocator    = allocator,
	}
	copy(sel.n_components, n_components)
	copy(sel.covariances, covariances)
	best := math.inf_f64(1)
	for c, a in covariances {
		for k, b in n_components {
			o := params
			o.n_components = k
			o.covariance = c
			fit, fit_ok := gmm_fit(X, o, allocator)
			idx := a * len(n_components) + b
			if !fit_ok {
				sel.bic[idx] = math.nan_f64()
				continue
			}
			bic := gmm_bic(&fit, X)
			sel.bic[idx] = bic
			if bic < best {
				best = bic
				if ok {gmm_free(&sel.best)}
				sel.best = fit
				ok = true
			} else {
				gmm_free(&fit)
			}
		}
	}
	if !ok {
		gmm_selection_free(&sel)
		return {}, false
	}
	return sel, true
}

// ---------------------------------------------------------------------------
// internals

@(private = "file")
_Gmm_State :: struct {
	k, p:  int,
	cov:   Gmm_Covariance,
	w:     []f64,
	mu:    []f64,
	sigma: []f64,
	chol:  []f64,
}

@(private = "file")
_gmm_view :: proc(g: ^Gmm) -> _Gmm_State {
	return _Gmm_State {
		k = g.n_components,
		p = g.n_features,
		cov = g.covariance,
		w = g.weights,
		mu = g.means.data,
		sigma = g.covariances,
		chol = g.chol,
	}
}

@(private = "file")
_argmax :: proc(v: []f64) -> int {
	best := 0
	for x, i in v {if x > v[best] {best = i}}
	return best
}

// chol = Cholesky factors (Full, Tied) or square roots (Diag, Spherical) of sigma
@(private = "file")
_gmm_factor :: proc(s: ^_Gmm_State) -> bool {
	copy(s.chol, s.sigma)
	p := s.p
	switch s.cov {
	case .Full:
		for c in 0 ..< s.k {
			if !l.chol_factor(s.chol[c * p * p:(c + 1) * p * p], p) {return false}
		}
	case .Tied:
		if !l.chol_factor(s.chol, p) {return false}
	case .Diag, .Spherical:
		for &v in s.chol {
			if !(v > 0) || math.is_inf(v) {return false}
			v = math.sqrt(v)
		}
	}
	return true
}

// initial responsibilities from the init method
@(private = "file")
_gmm_init_resp :: proc(X: ^l.Matrix(f64), o: Gmm_Params, resp: []f64) -> bool {
	n, k := X.rows, o.n_components
	for &v in resp {v = 0}
	switch o.init {
	case .KMeans:
		seed := int(rand.uint64() >> 2) + 1
		km := km_fit(
			X,
			KMParams {
				n_clusters = k,
				max_iter = 300,
				tol = 1e-4,
				init = .KMeansPlusPlus,
				n_init = 1,
				random_state = seed,
			},
			context.temp_allocator,
		)
		defer km_free(&km)
		for lab, i in km.labels {resp[i * k + lab] = 1}
	case .KMeans_Plus_Plus:
		idx := make([]int, k, context.temp_allocator)
		defer delete(idx, context.temp_allocator)
		c := _init_centroids_kmeanspp(X, k, 0, context.temp_allocator, idx)
		l.matrix_free(&c)
		for i, j in idx {resp[i * k + j] = 1}
	case .Random:
		for i in 0 ..< n {
			s := 0.0
			for j in 0 ..< k {
				resp[i * k + j] = rand.float64()
				s += resp[i * k + j]
			}
			for j in 0 ..< k {resp[i * k + j] /= s}
		}
	case .Random_From_Data:
		taken := make([]bool, n, context.temp_allocator)
		defer delete(taken, context.temp_allocator)
		for j in 0 ..< k {
			i := int(rand.int63_max(i64(n)))
			for taken[i] {i = int(rand.int63_max(i64(n)))}
			taken[i] = true
			resp[i * k + j] = 1
		}
	}
	return true
}

// M-step. weight_total = 0 normalizes the weights by their sum (EM steps),
// otherwise by weight_total (the start, as scikit-learn's n_samples)
@(private = "file")
_gmm_m_step :: proc(
	X: ^l.Matrix(f64),
	resp: []f64,
	s: ^_Gmm_State,
	reg: f64,
	weight_total: f64,
) -> bool {
	n, p, k := X.rows, s.p, s.k
	eps10 := 10 * math.F64_EPSILON
	for &v in s.mu {v = 0}
	for &v in s.sigma {v = 0}
	for c in 0 ..< k {
		nk := 0.0
		for i in 0 ..< n {nk += resp[i * k + c]}
		nk += eps10
		s.w[c] = nk
		mu := s.mu[c * p:(c + 1) * p]
		for i in 0 ..< n {
			r := resp[i * k + c]
			if r == 0 {continue}
			x := X.data[i * p:(i + 1) * p]
			for a in 0 ..< p {mu[a] += r * x[a]}
		}
		for &v in mu {v /= nk}
		// scatter about the new mean
		switch s.cov {
		case .Full, .Tied:
			sg := s.sigma[c * p * p:(c + 1) * p * p] if s.cov == .Full else s.sigma
			f := 1 / nk if s.cov == .Full else 1.0
			for i in 0 ..< n {
				r := resp[i * k + c]
				if r == 0 {continue}
				x := X.data[i * p:(i + 1) * p]
				for a in 0 ..< p {
					da := r * f * (x[a] - mu[a])
					for b in 0 ..= a {sg[a * p + b] += da * (x[b] - mu[b])}
				}
			}
		case .Diag, .Spherical:
			for i in 0 ..< n {
				r := resp[i * k + c]
				if r == 0 {continue}
				x := X.data[i * p:(i + 1) * p]
				for a in 0 ..< p {
					d := x[a] - mu[a]
					if s.cov == .Diag {
						s.sigma[c * p + a] += r * d * d
					} else {
						s.sigma[c] += r * d * d
					}
				}
			}
			if s.cov == .Diag {
				for a in 0 ..< p {s.sigma[c * p + a] = s.sigma[c * p + a] / nk + reg}
			} else {
				s.sigma[c] = s.sigma[c] / (nk * f64(p)) + reg
			}
		}
	}
	total := 0.0
	for v in s.w {total += v}
	if s.cov == .Tied {for &v in s.sigma {v /= total}}
	if s.cov == .Full || s.cov == .Tied {
		m := k if s.cov == .Full else 1
		for c in 0 ..< m {
			sg := s.sigma[c * p * p:(c + 1) * p * p]
			for a in 0 ..< p {
				sg[a * p + a] += reg
				for b in 0 ..< a {sg[b * p + a] = sg[a * p + b]}
			}
		}
	}
	div := weight_total if weight_total > 0 else total
	for &v in s.w {v /= div}
	return _gmm_factor(s)
}

@(private = "file")
_Gmm_E_Job :: struct {
	X:      ^l.Matrix(f64),
	s:      ^_Gmm_State,
	resp:   []f64,
	norm:   []f64,
	logdet: []f64, // log w_k - Σ log L_ii (half log det)
}

// E-step: resp = responsibilities, norm[i] = log p(x_i); returns Σ norm
@(private = "file")
_gmm_e_step :: proc(X: ^l.Matrix(f64), s: ^_Gmm_State, resp, norm: []f64) -> f64 {
	n, p, k := X.rows, s.p, s.k
	logdet := make([]f64, k, context.temp_allocator)
	defer delete(logdet, context.temp_allocator)
	for c in 0 ..< k {
		ld := 0.0
		switch s.cov {
		case .Full:
			lc := s.chol[c * p * p:(c + 1) * p * p]
			for a in 0 ..< p {ld += math.ln(lc[a * p + a])}
		case .Tied:
			for a in 0 ..< p {ld += math.ln(s.chol[a * p + a])}
		case .Diag:
			for a in 0 ..< p {ld += math.ln(s.chol[c * p + a])}
		case .Spherical:
			ld = f64(p) * math.ln(s.chol[c])
		}
		logdet[c] = math.ln(s.w[c]) - ld - 0.5 * f64(p) * math.ln(2 * math.PI)
	}
	job := _Gmm_E_Job{X, s, resp, norm, logdet}
	body :: proc(data: rawptr, lo, hi: int) {
		jb := (^_Gmm_E_Job)(data)
		s := jb.s
		p, k := s.p, s.k
		z := make([]f64, p)
		defer delete(z)
		for i in lo ..< hi {
			x := jb.X.data[i * p:(i + 1) * p]
			r := jb.resp[i * k:(i + 1) * k]
			for c in 0 ..< k {
				mu := s.mu[c * p:(c + 1) * p]
				q := 0.0
				switch s.cov {
				case .Full, .Tied:
					for a in 0 ..< p {z[a] = x[a] - mu[a]}
					lc := s.chol[c * p * p:(c + 1) * p * p] if s.cov == .Full else s.chol
					l.lower_solve(lc, p, z)
					for v in z {q += v * v}
				case .Diag:
					for a in 0 ..< p {
						d := (x[a] - mu[a]) / s.chol[c * p + a]
						q += d * d
					}
				case .Spherical:
					for a in 0 ..< p {
						d := x[a] - mu[a]
						q += d * d
					}
					q /= s.chol[c] * s.chol[c]
				}
				r[c] = jb.logdet[c] - 0.5 * q
			}
			m := r[0]
			for v in r {if v > m {m = v}}
			t := 0.0
			for v in r {t += math.exp(v - m)}
			lse := m + math.ln(t)
			jb.norm[i] = lse
			for &v in r {v = math.exp(v - lse)}
		}
	}
	work := n * k * (p * p if s.cov == .Full || s.cov == .Tied else p)
	util.parallel_for(n, &job, body, 1 if work < 200_000 else 0)
	total := 0.0
	for v in norm {total += v}
	return total
}
