package bayes

import la "../linalg"
import opt "../optimize"
import st "../stats"
import "../util"
import "base:runtime"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"

// ============================================================================
// Bayesian Gaussian mixtures: finite and Dirichlet process
// ============================================================================

Mixture_Kind :: enum {
	Finite, // K components, weights ~ Dirichlet(α, ..., α)
	Dirichlet_Process, // unbounded number of components, DP(α) (Chinese restaurant process)
}

// The conjugate prior of every component: Σ_k ~ Inverse_Wishart(nu, psi),
// μ_k | Σ_k ~ N(mean, Σ_k / kappa). Zero values take mclust's default prior
// (Fraley & Raftery 2007): mean = the data mean, kappa = 0.01, nu = p + 2,
// psi = cov(x) / K^(2/p) with K the number of components (for the
// Dirichlet process the prior expected number of clusters, Σ_i α/(α+i),
// at α or at the prior mean of α).
Mixture_Prior :: struct {
	mean:        []f64, // p; nil = the data mean
	kappa:       f64, // 0 → 0.01
	nu:          f64, // 0 → p + 2; must exceed p - 1
	psi:         []f64, // p x p, positive definite; nil = the default above
	alpha:       f64, // weights' Dirichlet / DP concentration; 0 → 1
	// Dirichlet process: shape and rate > 0 put a Gamma(shape, rate) prior on
	// α (updated as Escobar & West 1995); alpha is then only the start
	alpha_shape: f64,
	alpha_rate:  f64,
}

Mixture_Options :: struct {
	kind:          Mixture_Kind,
	components:    int, // Finite: the number of components K (required)
	prior:         Mixture_Prior,
	chains:        int, // 0 → 4, run in parallel
	warmup:        int, // sweeps per chain; 0 → 1000, -1 → none
	draws:         int, // 0 → 1000 per chain
	co_clustering: bool, // accumulate P(z_i = z_j) (an n x n matrix)
	serial:        bool, // run the chains on one thread
}

// Draws of a Bayesian Gaussian mixture. Draw s (chain c's draws are
// c*draws ..< (c+1)*draws) has the components offsets[s] ..< offsets[s+1]:
// weights[j], means[j*p:], covariances[j*p*p:]. A finite mixture has K
// components in every draw, in the sampler's labelling (see
// mixture_relabel); a Dirichlet process lists its occupied clusters and
// gives the rest of the mass to rest_weight, whose density is the prior
// predictive (as the expected density of the unused part of the DP).
Mixture_Result :: struct {
	kind:           Mixture_Kind,
	dim, n:         int,
	chains, draws:  int,
	data:           []f64, // a copy of x (n x p)
	offsets:        []int, // S + 1
	weights:        []f64,
	means:          []f64,
	covariances:    []f64,
	rest_weight:    []f64, // S; 0 for finite mixtures
	occupied:       []int, // S: components with at least one point
	alpha:          []f64, // S: the concentration of each draw
	log_lik:        []f64, // S x n: log p(x_i | draw s), for loo / waic
	log_likelihood: []f64, // S: Σ_i log_lik
	co_clustering:  []f64, // n x n: P(z_i = z_j), when requested
	prior:          Mixture_Prior, // the prior used (defaults filled in)
	allocator:      mem.Allocator,
}

mixture_destroy :: proc(r: ^Mixture_Result) {
	a := r.allocator
	delete(r.data, a)
	delete(r.offsets, a)
	delete(r.weights, a)
	delete(r.means, a)
	delete(r.covariances, a)
	delete(r.rest_weight, a)
	delete(r.occupied, a)
	delete(r.alpha, a)
	delete(r.log_lik, a)
	delete(r.log_likelihood, a)
	delete(r.co_clustering, a)
	delete(r.prior.mean, a)
	delete(r.prior.psi, a)
	r^ = {}
}

// Samples the posterior of a Gaussian mixture of the rows of x (n x dim,
// row-major) with full covariance matrices by collapsed Gibbs sampling
// (Neal 2000, algorithm 3): every sweep reassigns each point given the
// others with the component parameters integrated out, then draws the
// weights, means and covariances given the assignments. Chains start from a
// sequential assignment in random order and run in parallel, each from its
// own generator seeded from context.random_generator (the same draws with
// any number of threads). ok = false for invalid options or data.
bayes_mixture :: proc(
	x: []f64,
	dim: int,
	options: Mixture_Options,
	allocator := context.allocator,
) -> (
	res: Mixture_Result,
	ok: bool,
) {
	p := dim
	if p < 1 || len(x) == 0 || len(x) % p != 0 {return {}, false}
	n := len(x) / p
	for v in x {if math.is_nan(v) || math.is_inf(v) {return {}, false}}
	o := options
	if o.kind == .Finite && o.components < 1 {return {}, false}
	if o.chains <= 0 {o.chains = 4}
	if o.warmup == 0 {o.warmup = 1000} else if o.warmup < 0 {o.warmup = 0}
	if o.draws <= 0 {o.draws = 1000}

	prior, prior_ok := _mx_prior(x, n, p, o, allocator)
	if !prior_ok {return {}, false}

	m, nd := o.chains, o.draws
	s_total := m * nd
	res = Mixture_Result {
		kind           = o.kind,
		dim            = p,
		n              = n,
		chains         = m,
		draws          = nd,
		data           = slice.clone(x, allocator),
		rest_weight    = make([]f64, s_total, allocator),
		occupied       = make([]int, s_total, allocator),
		alpha          = make([]f64, s_total, allocator),
		log_lik        = make([]f64, s_total * n, allocator),
		log_likelihood = make([]f64, s_total, allocator),
		prior          = prior,
		allocator      = allocator,
	}

	Job :: struct {
		x:     []f64,
		n, p:  int,
		o:     Mixture_Options,
		prior: Mixture_Prior,
		res:   ^Mixture_Result,
		seeds: []u64,
		out:   []_Mx_Chain_Out,
	}
	job := Job {
		x     = x,
		n     = n,
		p     = p,
		o     = o,
		prior = prior,
		res   = &res,
		seeds = make([]u64, m, context.temp_allocator),
		out   = make([]_Mx_Chain_Out, m, context.temp_allocator),
	}
	defer delete(job.seeds, context.temp_allocator)
	defer delete(job.out, context.temp_allocator)
	for &s in job.seeds {s = rand.uint64()}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		for c in begin ..< end {
			state := rand.create(jb.seeds[c])
			context.random_generator = rand.default_random_generator(&state)
			_mx_chain(jb.x, jb.n, jb.p, jb.o, jb.prior, jb.res, c, &jb.out[c])
		}
	}
	util.parallel_for(m, &job, body, 1 if o.serial else m)

	// gather the chains' components in chain order
	total := 0
	for &c in job.out {total += len(c.weights)}
	res.offsets = make([]int, s_total + 1, allocator)
	res.weights = make([]f64, total, allocator)
	res.means = make([]f64, total * p, allocator)
	res.covariances = make([]f64, total * p * p, allocator)
	at, s := 0, 0
	for &c in job.out {
		for cnt in c.counts {
			res.offsets[s] = at
			s += 1
			at += cnt
		}
		base := res.offsets[s - nd]
		copy(res.weights[base:], c.weights[:])
		copy(res.means[base * p:], c.means[:])
		copy(res.covariances[base * p * p:], c.covs[:])
	}
	res.offsets[s_total] = total
	if o.co_clustering {
		res.co_clustering = make([]f64, n * n, allocator)
		for &c in job.out {
			for v, i in c.co {res.co_clustering[i] += f64(v)}
		}
		for i in 0 ..< n {
			res.co_clustering[i * n + i] = f64(s_total)
			for j in i + 1 ..< n {res.co_clustering[j * n + i] = res.co_clustering[i * n + j]}
		}
		for &v in res.co_clustering {v /= f64(s_total)}
	}
	for &c in job.out {_mx_chain_out_free(&c)}
	return res, true
}

// ---------------------------------------------------------------------------
// summaries

// Density summaries at points: the posterior mean density (the posterior
// predictive density) and the central prob interval of the draws' densities.
Mixture_Density :: struct {
	mean, lower, upper: []f64,
	allocator:          mem.Allocator,
}

mixture_density_destroy :: proc(d: ^Mixture_Density) {
	delete(d.mean, d.allocator)
	delete(d.lower, d.allocator)
	delete(d.upper, d.allocator)
	d^ = {}
}

// The mixture density of every draw at the rows of points (m x dim):
// Σ_k w_k N(x | μ_k, Σ_k), plus rest_weight times the prior predictive
// density for a Dirichlet process. ok = false for points of the wrong size.
mixture_density :: proc(
	r: ^Mixture_Result,
	points: []f64,
	prob := 0.9,
	allocator := context.allocator,
) -> (
	d: Mixture_Density,
	ok: bool,
) {
	if !(prob > 0 && prob < 1) {return {}, false}
	dens, dok := mixture_density_draws(r, points, context.temp_allocator)
	if !dok {return {}, false}
	defer delete(dens, context.temp_allocator)
	m := len(points) / r.dim
	s_total := r.chains * r.draws
	d = Mixture_Density {
		mean      = make([]f64, m, allocator),
		lower     = make([]f64, m, allocator),
		upper     = make([]f64, m, allocator),
		allocator = allocator,
	}
	col := make([]f64, s_total, context.temp_allocator)
	defer delete(col, context.temp_allocator)
	for j in 0 ..< m {
		t := 0.0
		for s in 0 ..< s_total {
			col[s] = dens[s * m + j]
			t += col[s]
		}
		d.mean[j] = t / f64(s_total)
		slice.sort(col)
		d.lower[j] = _mx_quantile(col, (1 - prob) / 2)
		d.upper[j] = _mx_quantile(col, (1 + prob) / 2)
	}
	return d, true
}

// The mixture density of every draw at the rows of points (m x dim): an
// S x m block, draw s at [s*m:]. ok = false for points of the wrong size.
mixture_density_draws :: proc(
	r: ^Mixture_Result,
	points: []f64,
	allocator := context.allocator,
) -> (
	dens: []f64,
	ok: bool,
) {
	p := r.dim
	if p == 0 || len(points) == 0 || len(points) % p != 0 {return nil, false}
	m := len(points) / p
	dens = make([]f64, r.chains * r.draws * m, allocator)
	_mx_eval_draws(r, points, m, dens, false)
	return dens, true
}

// Relabels the components of a finite mixture's draws (label switching) by
// Stephens' (2000) algorithm: it alternates between the mean classification
// probabilities Q_ik over draws and, for every draw, the permutation of its
// components that minimizes the Kullback-Leibler divergence of its
// classification probabilities p_ik = w_k N(x_i | θ_k) / Σ_j w_j N(x_i | θ_j)
// from Q (a linear assignment problem), until no permutation changes. The
// draws are permuted in place. Returns the number of passes; ok = false for
// a Dirichlet process result.
mixture_relabel :: proc(r: ^Mixture_Result, max_iter := 100) -> (iterations: int, ok: bool) {
	if r.kind != .Finite || r.n == 0 {return 0, false}
	s_total := r.chains * r.draws
	k := r.offsets[1] - r.offsets[0]
	n := r.n
	perm := make([]int, s_total * k, context.temp_allocator)
	next := make([]int, s_total * k, context.temp_allocator)
	q := make([]f64, n * k, context.temp_allocator)
	defer {
		delete(perm, context.temp_allocator)
		delete(next, context.temp_allocator)
		delete(q, context.temp_allocator)
	}
	for s in 0 ..< s_total {for j in 0 ..< k {perm[s * k + j] = j}}
	_mx_stephens_pass(r, perm, nil, q) // Q from the sampler's labels
	for it in 1 ..= max_iter {
		iterations = it
		_mx_stephens_pass(r, perm, next, q)
		if slice.equal(perm, next) {break}
		copy(perm, next)
	}
	// apply: label j of draw s becomes component perm[s*k + j]
	p := r.dim
	w := make([]f64, k, context.temp_allocator)
	mu := make([]f64, k * p, context.temp_allocator)
	cv := make([]f64, k * p * p, context.temp_allocator)
	defer {
		delete(w, context.temp_allocator)
		delete(mu, context.temp_allocator)
		delete(cv, context.temp_allocator)
	}
	for s in 0 ..< s_total {
		b := r.offsets[s]
		for j in 0 ..< k {
			c := b + perm[s * k + j]
			w[j] = r.weights[c]
			copy(mu[j * p:(j + 1) * p], r.means[c * p:(c + 1) * p])
			copy(cv[j * p * p:(j + 1) * p * p], r.covariances[c * p * p:(c + 1) * p * p])
		}
		copy(r.weights[b:b + k], w)
		copy(r.means[b * p:(b + k) * p], mu)
		copy(r.covariances[b * p * p:(b + k) * p * p], cv)
	}
	return iterations, true
}

// The posterior mean of every point's classification probabilities
// P(z_i = k | x, θ) over the draws of a finite mixture (n x K); meaningful
// after mixture_relabel.
mixture_classify :: proc(
	r: ^Mixture_Result,
	allocator := context.allocator,
) -> (
	probs: []f64,
	ok: bool,
) {
	if r.kind != .Finite || r.n == 0 {return nil, false}
	s_total := r.chains * r.draws
	k := r.offsets[1] - r.offsets[0]
	probs = make([]f64, r.n * k, allocator)
	perm := make([]int, s_total * k, context.temp_allocator)
	defer delete(perm, context.temp_allocator)
	for s in 0 ..< s_total {for j in 0 ..< k {perm[s * k + j] = j}}
	_mx_stephens_pass(r, perm, nil, probs)
	return probs, true
}

// ---------------------------------------------------------------------------
// internals

// the prior with defaults filled in (mean and psi allocated)
@(private = "file")
_mx_prior :: proc(
	x: []f64,
	n, p: int,
	o: Mixture_Options,
	allocator: mem.Allocator,
) -> (
	pr: Mixture_Prior,
	ok: bool,
) {
	in_ := o.prior
	pr = in_
	if pr.kappa == 0 {pr.kappa = 0.01}
	if pr.nu == 0 {pr.nu = f64(p + 2)}
	if pr.alpha == 0 {pr.alpha = 1}
	shape_set := pr.alpha_shape != 0 || pr.alpha_rate != 0
	if !(pr.kappa > 0) ||
	   math.is_inf(pr.kappa) ||
	   !(pr.nu > f64(p - 1)) ||
	   math.is_inf(pr.nu) {return {}, false}
	if !(pr.alpha > 0) || math.is_inf(pr.alpha) {return {}, false}
	if shape_set {
		if o.kind != .Dirichlet_Process ||
		   !(pr.alpha_shape > 0) ||
		   !(pr.alpha_rate > 0) {return {}, false}
		if math.is_inf(pr.alpha_shape) || math.is_inf(pr.alpha_rate) {return {}, false}
	}
	if in_.mean != nil && len(in_.mean) != p {return {}, false}
	if in_.psi != nil && len(in_.psi) != p * p {return {}, false}

	xbar := make([]f64, p, context.temp_allocator)
	defer delete(xbar, context.temp_allocator)
	for i in 0 ..< n {for j in 0 ..< p {xbar[j] += x[i * p + j]}}
	for &v in xbar {v /= f64(n)}
	pr.mean = make([]f64, p, allocator)
	pr.psi = make([]f64, p * p, allocator)
	if in_.mean != nil {copy(pr.mean, in_.mean)} else {copy(pr.mean, xbar)}
	if in_.psi != nil {
		copy(pr.psi, in_.psi)
	} else {
		if n < 2 {delete(pr.mean, allocator); delete(pr.psi, allocator); return {}, false}
		// prior number of components
		g := f64(o.components)
		if o.kind == .Dirichlet_Process {
			a := pr.alpha_shape / pr.alpha_rate if shape_set else pr.alpha
			g = 0
			for i in 0 ..< n {g += a / (a + f64(i))}
		}
		f := 1 / (f64(n - 1) * math.pow(g, 2 / f64(p)))
		for i in 0 ..< n {
			for a in 0 ..< p {
				da := x[i * p + a] - xbar[a]
				for b in 0 ..< p {pr.psi[a * p + b] += f * da * (x[i * p + b] - xbar[b])}
			}
		}
	}
	for v in pr.mean {if math.is_nan(v) || math.is_inf(v) {delete(pr.mean, allocator); delete(pr.psi, allocator); return {}, false}}
	l := make([]f64, p * p, context.temp_allocator)
	defer delete(l, context.temp_allocator)
	copy(l, pr.psi)
	if !la.chol_factor(l, p) {
		delete(pr.mean, allocator)
		delete(pr.psi, allocator)
		return {}, false
	}
	return pr, true
}

// a component's sufficient statistics (data shifted by the data mean) and its
// posterior predictive multivariate t
@(private = "file")
_Mx_Cluster :: struct {
	n:    int,
	mean: []f64, // p
	m2:   []f64, // p x p scatter about mean
	loc:  []f64, // predictive location
	chol: []f64, // Cholesky factor of the predictive scale
	df:   f64,
	c:    f64, // log normalizing constant of the predictive t
}

@(private = "file")
_Mx_Chain_Out :: struct {
	counts:  [dynamic]int, // components per draw
	weights: [dynamic]f64,
	means:   [dynamic]f64,
	covs:    [dynamic]f64,
	co:      []i32, // upper triangle counts, n x n
}

@(private = "file")
_mx_chain_out_free :: proc(c: ^_Mx_Chain_Out) {
	delete(c.counts)
	delete(c.weights)
	delete(c.means)
	delete(c.covs)
	delete(c.co, runtime.heap_allocator())
}

@(private = "file")
_Mx_State :: struct {
	p:     int,
	m0:    []f64, // shifted prior mean
	kappa: f64,
	nu:    f64,
	psi:   []f64,
	pool:  []_Mx_Cluster,
	z:     []f64, // p
}

// Ψn and μn of a cluster into psi_n, mu_n; returns κn
@(private = "file")
_mx_posterior :: proc(s: ^_Mx_State, cl: ^_Mx_Cluster, psi_n, mu_n: []f64) -> (kn, nun: f64) {
	p := s.p
	nn := f64(cl.n)
	kn = s.kappa + nn
	nun = s.nu + nn
	copy(psi_n, s.psi)
	if cl.n == 0 {
		copy(mu_n, s.m0)
		return
	}
	f := s.kappa * nn / kn
	for a in 0 ..< p {
		mu_n[a] = (s.kappa * s.m0[a] + nn * cl.mean[a]) / kn
		da := cl.mean[a] - s.m0[a]
		for b in 0 ..< p {
			psi_n[a * p + b] += cl.m2[a * p + b] + f * da * (cl.mean[b] - s.m0[b])
		}
	}
	return
}

// recompute a cluster's predictive t from its statistics
@(private = "file")
_mx_refresh :: proc(s: ^_Mx_State, cl: ^_Mx_Cluster) {
	p := s.p
	kn, nun := _mx_posterior(s, cl, cl.chol, cl.loc)
	df := nun - f64(p) + 1
	f := (kn + 1) / (kn * df)
	for &v in cl.chol {v *= f}
	if !la.chol_factor(cl.chol, p) {
		// cannot happen for a positive definite prior scale; keep a valid factor
		for &v in cl.chol {v = 0}
		for a in 0 ..< p {cl.chol[a * p + a] = math.F64_MAX}
	}
	ld := 0.0
	for a in 0 ..< p {ld += math.ln(cl.chol[a * p + a])}
	fp := f64(p)
	cl.df = df
	cl.c =
		st.log_gamma(0.5 * (df + fp)) -
		st.log_gamma(0.5 * df) -
		0.5 * fp * math.ln(df * math.PI) -
		ld
}

@(private = "file")
_mx_log_pred :: proc(s: ^_Mx_State, cl: ^_Mx_Cluster, x: []f64) -> f64 {
	p := s.p
	for a in 0 ..< p {s.z[a] = x[a] - cl.loc[a]}
	la.lower_solve(cl.chol, p, s.z)
	q := 0.0
	for v in s.z {q += v * v}
	return cl.c - 0.5 * (cl.df + f64(p)) * math.log1p(q / cl.df)
}

@(private = "file")
_mx_add :: proc(s: ^_Mx_State, cl: ^_Mx_Cluster, x: []f64) {
	p := s.p
	cl.n += 1
	nn := f64(cl.n)
	for a in 0 ..< p {s.z[a] = x[a] - cl.mean[a]} 	// d = x - old mean
	f := (nn - 1) / nn
	for a in 0 ..< p {
		for b in 0 ..< p {cl.m2[a * p + b] += f * s.z[a] * s.z[b]}
	}
	for a in 0 ..< p {cl.mean[a] += s.z[a] / nn}
	_mx_refresh(s, cl)
}

@(private = "file")
_mx_remove :: proc(s: ^_Mx_State, cl: ^_Mx_Cluster, x: []f64) {
	p := s.p
	cl.n -= 1
	if cl.n == 0 {
		for &v in cl.mean {v = 0}
		for &v in cl.m2 {v = 0}
	} else {
		nn := f64(cl.n)
		for a in 0 ..< p {cl.mean[a] -= (x[a] - cl.mean[a]) / nn}
		f := nn / (nn + 1)
		for a in 0 ..< p {s.z[a] = x[a] - cl.mean[a]} 	// d = x - new mean
		for a in 0 ..< p {
			for b in 0 ..< p {cl.m2[a * p + b] -= f * s.z[a] * s.z[b]}
		}
	}
	_mx_refresh(s, cl)
}

// draw from Σ_k exp(lw[k] - max) weights
@(private = "file")
_mx_pick :: proc(lw: []f64) -> int {
	m := lw[0]
	for v in lw {if v > m {m = v}}
	t := 0.0
	for &v in lw {
		v = math.exp(v - m)
		t += v
	}
	u := rand.float64() * t
	acc := 0.0
	for v, i in lw {
		acc += v
		if u < acc {return i}
	}
	return len(lw) - 1
}

// one chain: sequential start, warmup and draws
@(private = "file")
_mx_chain :: proc(
	x: []f64,
	n, p: int,
	o: Mixture_Options,
	prior: Mixture_Prior,
	res: ^Mixture_Result,
	chain: int,
	out: ^_Mx_Chain_Out,
) {
	context.allocator = runtime.heap_allocator()
	dp := o.kind == .Dirichlet_Process
	// shift the data and the prior mean by the data mean
	center := make([]f64, p)
	defer delete(center)
	for i in 0 ..< n {for a in 0 ..< p {center[a] += x[i * p + a]}}
	for &v in center {v /= f64(n)}
	xs := make([]f64, n * p)
	defer delete(xs)
	for i in 0 ..< n {for a in 0 ..< p {xs[i * p + a] = x[i * p + a] - center[a]}}
	m0 := make([]f64, p)
	defer delete(m0)
	for a in 0 ..< p {m0[a] = prior.mean[a] - center[a]}

	cap_ := n + 1 if dp else o.components
	s := _Mx_State {
		p     = p,
		m0    = m0,
		kappa = prior.kappa,
		nu    = prior.nu,
		psi   = prior.psi,
		pool  = make([]_Mx_Cluster, cap_ + 1), // last entry: the empty (prior) cluster
		z     = make([]f64, p),
	}
	buf := make([]f64, (cap_ + 1) * (2 * p + 2 * p * p))
	defer {
		delete(s.pool)
		delete(s.z)
		delete(buf)
	}
	for &cl, i in s.pool {
		b := buf[i * (2 * p + 2 * p * p):]
		cl.mean = b[:p]
		cl.loc = b[p:2 * p]
		cl.m2 = b[2 * p:2 * p + p * p]
		cl.chol = b[2 * p + p * p:2 * p + 2 * p * p]
		_mx_refresh(&s, &cl)
	}
	empty := &s.pool[cap_]

	// active clusters (pool indices); free list for the DP
	active := make([dynamic]int)
	free_ := make([dynamic]int)
	defer {delete(active); delete(free_)}
	if dp {
		for i := cap_ - 1; i >= 0; i -= 1 {append(&free_, i)}
	} else {
		for i in 0 ..< cap_ {append(&active, i)}
	}
	z := make([]int, n)
	defer delete(z)
	lw := make([]f64, cap_ + 1)
	defer delete(lw)
	alpha := prior.alpha

	// log weight of joining a cluster with m others / opening a new one
	assign :: proc(
		s: ^_Mx_State,
		active, free_: ^[dynamic]int,
		empty: ^_Mx_Cluster,
		lw: []f64,
		xi: []f64,
		dp: bool,
		alpha: f64,
	) -> int {
		na := len(active)
		for idx, j in active {
			cl := &s.pool[idx]
			cnt := f64(cl.n)
			lw[j] = math.ln(cnt if dp else cnt + alpha) + _mx_log_pred(s, cl, xi)
		}
		m := na
		if dp {
			lw[na] = math.ln(alpha) + _mx_log_pred(s, empty, xi)
			m += 1
		}
		j := _mx_pick(lw[:m])
		if j < na {return active[j]}
		idx := pop(free_)
		append(active, idx)
		return idx
	}

	// sequential start in random order
	order := make([]int, n)
	defer delete(order)
	for i in 0 ..< n {order[i] = i}
	rand.shuffle(order)
	for i in order {
		xi := xs[i * p:(i + 1) * p]
		z[i] = assign(&s, &active, &free_, empty, lw, xi, dp, alpha)
		_mx_add(&s, &s.pool[z[i]], xi)
	}

	if o.co_clustering {out.co = make([]i32, n * n, runtime.heap_allocator())}
	nd := o.draws
	sigma := make([]f64, p * p)
	lchol := make([]f64, p * p)
	mu := make([]f64, p)
	psi_n := make([]f64, p * p)
	mu_n := make([]f64, p)
	g := make([]f64, cap_ + 1)
	comp_ld := make([dynamic]f64)
	comp_chol := make([dynamic]f64)
	defer {
		delete(comp_chol)
		delete(sigma)
		delete(lchol)
		delete(mu)
		delete(psi_n)
		delete(mu_n)
		delete(g)
		delete(comp_ld)
	}
	for sweep in 0 ..< o.warmup + nd {
		for i in 0 ..< n {
			xi := xs[i * p:(i + 1) * p]
			old := z[i]
			_mx_remove(&s, &s.pool[old], xi)
			if dp && s.pool[old].n == 0 {
				for idx, j in active {if idx == old {unordered_remove(&active, j); break}}
				append(&free_, old)
			}
			z[i] = assign(&s, &active, &free_, empty, lw, xi, dp, alpha)
			_mx_add(&s, &s.pool[z[i]], xi)
		}
		k_occ := 0
		for idx in active {if s.pool[idx].n > 0 {k_occ += 1}}
		if dp && prior.alpha_shape > 0 {
			// Escobar & West (1995): η ~ Beta(α + 1, n), α from a two-part gamma mixture
			eta := st.beta_random(st.Beta{alpha + 1, f64(n)})
			rate := prior.alpha_rate - math.ln(eta)
			a, kk := prior.alpha_shape, f64(k_occ)
			odds := (a + kk - 1) / (f64(n) * rate)
			shape := a + kk if rand.float64() < odds / (1 + odds) else a + kk - 1
			alpha = st.gamma_random(st.Gamma{shape, 1 / rate})
		}
		if sweep < o.warmup {continue}

		// draw the weights and component parameters given the assignments
		d := chain * nd + (sweep - o.warmup)
		na := len(active)
		gt := 0.0
		for idx, j in active {
			cnt := f64(s.pool[idx].n)
			g[j] = st.gamma_random(st.Gamma{cnt if dp else cnt + alpha, 1})
			gt += g[j]
		}
		rest := 0.0
		if dp {
			rest = st.gamma_random(st.Gamma{alpha, 1})
			gt += rest
		}
		append(&out.counts, na)
		resize(&comp_ld, 0)
		resize(&comp_chol, 0)
		base := len(out.weights)
		for idx, j in active {
			kn, nun := _mx_posterior(&s, &s.pool[idx], psi_n, mu_n)
			st.inverse_wishart_random(st.Inverse_Wishart{nun, psi_n}, sigma)
			copy(lchol, sigma)
			if !la.chol_factor(lchol, p) {
				// a numerically singular draw: keep the posterior scale's shape
				for v, e in psi_n {sigma[e] = v / (nun + f64(p) + 1)}
				copy(lchol, sigma)
				la.chol_factor(lchol, p)
			}
			for &v in s.z {v = rand.norm_float64()}
			fk := 1 / math.sqrt(kn)
			for a in 0 ..< p {
				t := 0.0
				for b in 0 ..= a {t += lchol[a * p + b] * s.z[b]}
				mu[a] = mu_n[a] + fk * t
			}
			append(&out.weights, g[j] / gt)
			for a in 0 ..< p {append(&out.means, mu[a])} 	// shifted for now
			for v in sigma {append(&out.covs, v)}
			ld := 0.0
			for a in 0 ..< p {ld += math.ln(lchol[a * p + a])}
			append(&comp_ld, ld)
			for v in lchol {append(&comp_chol, v)}
		}
		// pointwise log-likelihood (shifted data and means)
		rest_w := rest / gt
		ll := res.log_lik[d * n:(d + 1) * n]
		total := 0.0
		fp := f64(p)
		for i in 0 ..< n {
			xi := xs[i * p:(i + 1) * p]
			for j in 0 ..< na {
				cj := base + j
				for a in 0 ..< p {s.z[a] = xi[a] - out.means[cj * p + a]}
				la.lower_solve(comp_chol[j * p * p:(j + 1) * p * p], p, s.z)
				q := 0.0
				for v in s.z {q += v * v}
				lw[j] = math.ln(out.weights[cj]) - comp_ld[j] - 0.5 * q - fp * LOG_SQRT_2PI
			}
			m := na
			if dp {
				lw[na] = math.ln(rest_w) + _mx_log_pred(&s, empty, xi)
				m += 1
			}
			mx := lw[0]
			for v in lw[:m] {if v > mx {mx = v}}
			t := 0.0
			for v in lw[:m] {t += math.exp(v - mx)}
			ll[i] = mx + math.ln(t)
			total += ll[i]
		}
		res.log_likelihood[d] = total
		res.rest_weight[d] = rest_w
		res.occupied[d] = k_occ
		res.alpha[d] = alpha
		for j in 0 ..< na {
			cj := base + j
			for a in 0 ..< p {out.means[cj * p + a] += center[a]}
		}
		if o.co_clustering {
			for i in 0 ..< n {
				for j in i + 1 ..< n {if z[i] == z[j] {out.co[i * n + j] += 1}}
			}
		}
	}
}

// densities (or log densities) of every draw at the rows of pts:
// out[s*m + j]
@(private = "file")
_mx_eval_draws :: proc(r: ^Mixture_Result, pts: []f64, m: int, out: []f64, log_: bool) {
	Job :: struct {
		r:    ^Mixture_Result,
		pts:  []f64,
		m:    int,
		out:  []f64,
		log_: bool,
		pred: st.Mv_T,
	}
	p := r.dim
	// prior predictive for the rest of a Dirichlet process
	pr := r.prior
	df := pr.nu - f64(p) + 1
	scale := make([]f64, p * p, context.temp_allocator)
	defer delete(scale, context.temp_allocator)
	for v, i in pr.psi {scale[i] = v * (pr.kappa + 1) / (pr.kappa * df)}
	job := Job{r, pts, m, out, log_, st.Mv_T{df, pr.mean, scale}}
	body :: proc(data: rawptr, lo, hi: int) {
		jb := (^Job)(data)
		r := jb.r
		p := r.dim
		lchol := make([]f64, p * p)
		z := make([]f64, p)
		lw := make([dynamic]f64)
		defer {delete(lchol); delete(z); delete(lw)}
		for s in lo ..< hi {
			b, e := r.offsets[s], r.offsets[s + 1]
			resize(&lw, e - b + 1)
			for j in 0 ..< jb.m {
				x := jb.pts[j * p:(j + 1) * p]
				for c in b ..< e {
					copy(lchol, r.covariances[c * p * p:(c + 1) * p * p])
					la.chol_factor(lchol, p)
					ld := 0.0
					for a in 0 ..< p {
						z[a] = x[a] - r.means[c * p + a]
						ld += math.ln(lchol[a * p + a])
					}
					la.lower_solve(lchol, p, z)
					q := 0.0
					for v in z {q += v * v}
					lw[c - b] = math.ln(r.weights[c]) - ld - 0.5 * q - f64(p) * LOG_SQRT_2PI
				}
				cnt := e - b
				if r.kind == .Dirichlet_Process && r.rest_weight[s] > 0 {
					lw[cnt] = math.ln(r.rest_weight[s]) + st.mv_t_logpdf(jb.pred, x)
					cnt += 1
				}
				mx := math.inf_f64(-1)
				for v in lw[:cnt] {if v > mx {mx = v}}
				t := 0.0
				for v in lw[:cnt] {t += math.exp(v - mx)}
				lv := mx + math.ln(t)
				jb.out[s * jb.m + j] = lv if jb.log_ else math.exp(lv)
			}
		}
	}
	util.parallel_for(r.chains * r.draws, &job, body)
}

// One pass of Stephens' algorithm. With next == nil it only accumulates Q
// (into q) under perm; otherwise it finds every draw's best permutation
// against q into next and then replaces q by the mean under next.
@(private = "file")
_mx_stephens_pass :: proc(r: ^Mixture_Result, perm, next: []int, q: []f64) {
	CHUNKS :: 64
	s_total := r.chains * r.draws
	n, p := r.n, r.dim
	k := r.offsets[1] - r.offsets[0]
	part := make([]f64, CHUNKS * n * k, context.temp_allocator)
	logq := make([]f64, n * k, context.temp_allocator)
	defer {
		delete(part, context.temp_allocator)
		delete(logq, context.temp_allocator)
	}
	for v, i in q {logq[i] = math.ln(v) if v > 0 else -1e300}
	Job :: struct {
		r:          ^Mixture_Result,
		perm, next: []int,
		logq, part: []f64,
		s_total:    int,
	}
	job := Job{r, perm, next, logq, part, s_total}
	body :: proc(data: rawptr, lo, hi: int) {
		jb := (^Job)(data)
		r := jb.r
		n, p := r.n, r.dim
		k := r.offsets[1] - r.offsets[0]
		pr := make([]f64, n * k)
		cost := make([]f64, k * k)
		lchol := make([]f64, p * p)
		z := make([]f64, p)
		ld := make([]f64, k)
		defer {delete(pr); delete(cost); delete(lchol); delete(z); delete(ld)}
		per := (jb.s_total + CHUNKS - 1) / CHUNKS
		for chunk in lo ..< hi {
			acc := jb.part[chunk * n * k:(chunk + 1) * n * k]
			for s in chunk * per ..< min((chunk + 1) * per, jb.s_total) {
				b := r.offsets[s]
				for j in 0 ..< k {
					c := b + j
					copy(lchol, r.covariances[c * p * p:(c + 1) * p * p])
					la.chol_factor(lchol, p)
					ld[j] = math.ln(r.weights[c])
					for a in 0 ..< p {ld[j] -= math.ln(lchol[a * p + a])}
					for i in 0 ..< n {
						for a in 0 ..< p {z[a] = r.data[i * p + a] - r.means[c * p + a]}
						la.lower_solve(lchol, p, z)
						q := 0.0
						for v in z {q += v * v}
						pr[i * k + j] = ld[j] - 0.5 * q
					}
				}
				for i in 0 ..< n {
					row := pr[i * k:(i + 1) * k]
					mx := row[0]
					for v in row {if v > mx {mx = v}}
					t := 0.0
					for &v in row {v = math.exp(v - mx); t += v}
					for &v in row {v /= t}
				}
				pm := jb.perm[s * k:(s + 1) * k]
				if jb.next != nil {
					// cost of giving label a the draw's component j: -Σ_i p_ij log Q_ia
					for a in 0 ..< k {
						for j in 0 ..< k {
							t := 0.0
							for i in 0 ..< n {
								pij := pr[i * k + j]
								if pij > 0 {t -= pij * jb.logq[i * k + a]}
							}
							cost[a * k + j] = t
						}
					}
					cols, _ := opt.linear_sum_assignment(cost, k, k, false, context.temp_allocator)
					copy(jb.next[s * k:(s + 1) * k], cols)
					delete(cols, context.temp_allocator)
					pm = jb.next[s * k:(s + 1) * k]
				}
				for i in 0 ..< n {
					for a in 0 ..< k {acc[i * k + a] += pr[i * k + pm[a]]}
				}
			}
		}
	}
	util.parallel_for(CHUNKS, &job, body)
	for &v in q {v = 0}
	for c in 0 ..< CHUNKS {
		for i in 0 ..< n * k {q[i] += part[c * n * k + i]}
	}
	for &v in q {v /= f64(s_total)}
	_ = p
}

@(private = "file")
_mx_quantile :: proc(sorted: []f64, prob: f64) -> f64 {
	// type 7 (linear interpolation), as numpy's default
	h := prob * f64(len(sorted) - 1)
	lo := int(math.floor(h))
	hi := min(lo + 1, len(sorted) - 1)
	return sorted[lo] + (h - f64(lo)) * (sorted[hi] - sorted[lo])
}
