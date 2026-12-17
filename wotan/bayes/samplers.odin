package bayes

import w "../core"
import "../util"
import "core:math"
import "core:math/rand"
import "core:mem"

// Markov chain Monte Carlo for any posterior given by its log density:
//
// - NUTS, the no-U-turn sampler as in Stan (Hoffman and Gelman 2014,
//   Betancourt 2017): Hamiltonian trajectories doubled until they turn
//   back, multinomial sampling of the draw, step size by dual averaging
//   and a metric (the inverse mass matrix) estimated in widening windows
//   during warmup: the variances (Diagonal, the default) or the whole
//   covariance (Dense), for posteriors with strongly correlated coordinates.
//   Needs the gradient: from the log density, or by central differences.
// - Metropolis, a random-walk Metropolis sampler whose proposal covariance
//   is estimated in the same windows and whose scale is tuned to an
//   acceptance rate of 0.234 (0.44 in one dimension).
// - Slice, Neal's (2003) slice sampler, one coordinate at a time, with
//   stepping out and shrinkage; widths from the warmup draws.
//
// The log density is a procedure of the parameter vector x; when grad is
// not nil it also fills grad with the gradient (if has_gradient is set).
// Constants can be left out. Return -Inf outside the support. Sample on an
// unconstrained scale: for a positive parameter σ use x = log σ and add the
// log Jacobian x to the log density, for a probability use the logit and
// add log p + log(1 - p).
//
// Chains run in parallel, one per task, each from its own generator seeded
// from context.random_generator: a seeded generator gives the same draws
// on every run, with any number of threads. With chains in parallel the
// log density is called from several threads at once, so it must not
// write to shared data.

Log_Density :: #type proc(x: []f64, grad: []f64, data: rawptr) -> f64

Sampler :: enum {
	NUTS,
	Metropolis,
	Slice,
	Variational, // not MCMC: independent draws from a normal approximation (vi.odin, options.vi)
	SMC, // sequential Monte Carlo (smc.odin): needs the prior and the likelihood apart, so not for sample; models that have them (bayes_glm) take it with options.smc
}

// The metric of NUTS: the momentum's covariance is its inverse, and warmup
// sets it to the covariance of the draws (Stan's diag_e and dense_e). The
// right metric makes the posterior look like a standard normal to the
// sampler. Diagonal corrects different scales; Dense also corrects
// correlations, at O(dim²) per leapfrog step instead of O(dim), and needs
// enough warmup draws to estimate dim(dim+1)/2 values.
Metric :: enum {
	Diagonal,
	Dense,
}

// The zero value is NUTS with 4 chains of 1000 warmup and 1000 draws.
Sample_Options :: struct {
	sampler:       Sampler,
	chains:        int, // 0 = 4
	warmup:        int, // iterations of adaptation, discarded; 0 = 1000 (use -1 for none)
	draws:         int, // 0 = 1000
	init:          []f64, // the start of every chain; nil = each coordinate uniform in (-init_radius, init_radius), as Stan
	inits:         []f64, // one start per chain instead, chains x dim, row-major (for example draws of a pilot fit or of variational)
	init_radius:   f64, // random starts: uniform(-r, r) per coordinate; 0 = 2
	init_jitter:   f64, // with init or inits: add uniform(-j, j) to every coordinate of every chain (0 = start exactly there)
	has_gradient:  bool, // the log density fills grad (NUTS); otherwise central differences
	target_accept: f64, // 0 = 0.8 (NUTS), 0.234 (Metropolis; 0.44 in one dimension)
	max_depth:     int, // NUTS: the most doublings of a trajectory; 0 = 10
	step_size:     f64, // NUTS: the first step size, before the heuristic; 0 = 1
	metric:        Metric, // NUTS: Diagonal (default) or Dense
	inv_metric:    []f64, // NUTS: the metric to start from, dim variances (Diagonal) or a dim x dim covariance, row-major (Dense); nil = identity. Warmup replaces it, unless it is shorter than 20 iterations
	serial:        bool, // run the chains one after another on the calling thread
	vi:            Vi_Options, // Variational: the method and its settings (draws 0 = chains x draws)
	smc:           Smc_Options, // SMC in bayes_glm: its settings (runs 0 = chains, particles 0 = draws)
}

// The draws and the sampler's statistics, chain by chain. Free with
// sample_result_destroy.
Sample_Result :: struct {
	dim, chains, draws: int,
	samples:            []f64, // chain c, draw i, coordinate j at [(c * draws + i) * dim + j]
	log_density:        []f64, // at each draw, [c * draws + i]
	accept_stat:        []f64, // NUTS: mean acceptance probability over the tree; Metropolis: min(1, ratio); Slice: 1
	divergent:          []bool, // NUTS: the trajectory's energy error exceeded 1000
	tree_depth:         []int, // NUTS
	n_leapfrog:         []int, // NUTS: leapfrog steps; Slice: log density evaluations
	energy:             []f64, // NUTS: the Hamiltonian at the draw
	step_size:          []f64, // per chain after warmup: NUTS step size, Metropolis proposal scale
	inv_metric:         []f64, // per chain, dim values: NUTS metric, Metropolis proposal variances, Slice widths; with a Dense NUTS metric dim x dim per chain
	divergences:        int, // all chains
	sampler:            Sampler,
	metric:             Metric, // NUTS
	max_depth:          int, // NUTS: the limit on the tree depth
	allocator:          mem.Allocator,
}

sample_result_destroy :: proc(r: ^Sample_Result) {
	a := r.allocator
	delete(r.samples, a)
	delete(r.log_density, a)
	delete(r.accept_stat, a)
	delete(r.divergent, a)
	delete(r.tree_depth, a)
	delete(r.n_leapfrog, a)
	delete(r.energy, a)
	delete(r.step_size, a)
	delete(r.inv_metric, a)
	r^ = {}
}

// Draws from the distribution with log density f (up to a constant) over
// dim coordinates. Chains that start apart make R-hat meaningful: with a
// common init, init_jitter spreads them. ok = false for dim < 1, the SMC
// sampler (smc needs the prior and the likelihood apart), an init (or
// inits) of the wrong length or where the log density (or its gradient) is
// not finite, a negative init_radius or init_jitter, an inv_metric of the
// wrong length or not positive definite, or when no chain finds a finite
// starting point in 100 tries.
sample :: proc(
	f: Log_Density,
	data: rawptr,
	dim: int,
	options := Sample_Options{},
	allocator := context.allocator,
) -> (
	res: Sample_Result,
	ok: bool,
) {
	o := options
	if dim < 1 || f == nil || o.sampler == .SMC {return {}, false}
	if o.init != nil && len(o.init) != dim {return {}, false}
	if !(o.init_radius >= 0) ||
	   !(o.init_jitter >= 0) ||
	   math.is_inf(o.init_radius) ||
	   math.is_inf(o.init_jitter) {return {}, false}
	if o.init_radius == 0 {o.init_radius = 2}
	dense := o.sampler == .NUTS && o.metric == .Dense
	if o.sampler == .NUTS && o.inv_metric != nil {
		if len(o.inv_metric) != (dim * dim if dense else dim) {return {}, false}
		if dense {
			w.TEMP_GUARD()
			l := make([]f64, dim * dim, context.temp_allocator)
			copy(l, o.inv_metric)
			for i in 0 ..< dim {
				for j in 0 ..< i {if o.inv_metric[i * dim + j] != o.inv_metric[j * dim + i] {return {}, false}}
			}
			if !_chol(l, dim) {return {}, false}
		} else {
			for v in o.inv_metric {if !(v > 0) || math.is_inf(v) {return {}, false}}
		}
	}
	if o.chains <= 0 {o.chains = 4}
	if o.warmup == 0 {o.warmup = 1000}
	if o.warmup < 0 {o.warmup = 0}
	if o.draws <= 0 {o.draws = 1000}
	if o.inits != nil {
		if len(o.inits) != o.chains * dim {return {}, false}
		for v in o.inits {if !_finite1(v) {return {}, false}}
	}
	if o.max_depth <= 0 {o.max_depth = 10}
	if !(o.step_size > 0) {o.step_size = 1}
	if !(o.target_accept > 0 && o.target_accept < 1) {
		o.target_accept = 0.8 if o.sampler == .NUTS else (0.44 if dim == 1 else 0.234)
	}
	if o.sampler == .Variational {
		vo := o.vi
		if vo.init == nil {vo.init = o.init}
		if vo.inits == nil && o.inits != nil && vo.method == .Pathfinder {
			// one start per path
			if vo.paths <= 0 {vo.paths = o.chains}
			if vo.paths != o.chains {return {}, false}
			vo.inits = o.inits
		}
		if vo.init_radius == 0 {vo.init_radius = o.init_radius}
		vo.has_gradient = vo.has_gradient || o.has_gradient
		vo.serial = vo.serial || o.serial
		if vo.draws <= 0 {vo.draws = o.chains * o.draws}
		vr, vok := variational(f, data, dim, vo, allocator)
		if !vok {return {}, false}
		res = vr.draws
		vr.draws = {}
		vi_destroy(&vr)
		return res, true
	}
	m, n := o.chains, o.draws
	res = Sample_Result {
		dim         = dim,
		chains      = m,
		draws       = n,
		samples     = make([]f64, m * n * dim, allocator),
		log_density = make([]f64, m * n, allocator),
		accept_stat = make([]f64, m * n, allocator),
		divergent   = make([]bool, m * n, allocator),
		tree_depth  = make([]int, m * n, allocator),
		n_leapfrog  = make([]int, m * n, allocator),
		energy      = make([]f64, m * n, allocator),
		step_size   = make([]f64, m, allocator),
		inv_metric  = make([]f64, m * dim * (dim if dense else 1), allocator),
		sampler     = o.sampler,
		metric      = .Dense if dense else .Diagonal,
		max_depth   = o.max_depth,
		allocator   = allocator,
	}
	Job :: struct {
		f:     Log_Density,
		data:  rawptr,
		dim:   int,
		o:     Sample_Options,
		res:   ^Sample_Result,
		seeds: []u64,
		ok:    []bool,
	}
	job := Job{f, data, dim, o, &res, make([]u64, m, allocator), make([]bool, m, allocator)}
	defer delete(job.seeds, allocator)
	defer delete(job.ok, allocator)
	for &s in job.seeds {s = rand.uint64()}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		for c in begin ..< end {
			state := rand.create(jb.seeds[c])
			context.random_generator = rand.default_random_generator(&state)
			oc := jb.o
			if oc.inits != nil {oc.init = oc.inits[c * jb.dim:(c + 1) * jb.dim]}
			jb.ok[c] = _run_chain(jb.f, jb.data, jb.dim, oc, jb.res, c)
		}
	}
	util.parallel_for(m, &job, body, 1 if o.serial else m)
	for v in job.ok {if !v {sample_result_destroy(&res); return {}, false}}
	for v in res.divergent {if v {res.divergences += 1}}
	return res, true
}

// The draws of coordinate j as chains, for the diagnostics (rhat, ess_bulk,
// summarize_chains, ...). One block; free with chains_destroy.
sample_chains :: proc(r: Sample_Result, j: int, allocator := context.allocator) -> [][]f64 {
	if j < 0 || j >= r.dim || r.chains == 0 {return nil}
	block := make([]f64, r.chains * r.draws, allocator)
	out := make([][]f64, r.chains, allocator)
	for c in 0 ..< r.chains {
		out[c] = block[c * r.draws:(c + 1) * r.draws]
		for i in 0 ..< r.draws {out[c][i] = r.samples[(c * r.draws + i) * r.dim + j]}
	}
	return out
}

// Frees the chains of sample_chains
chains_destroy :: proc(chains: [][]f64, allocator := context.allocator) {
	if len(chains) == 0 {return}
	free(raw_data(chains[0]), allocator)
	delete(chains, allocator)
}

// summarize_chains for every coordinate; delete the slice
sample_summary :: proc(
	r: Sample_Result,
	prob := 0.95,
	allocator := context.allocator,
) -> []Chain_Summary {
	out := make([]Chain_Summary, r.dim, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	for j in 0 ..< r.dim {
		ch := sample_chains(r, j, context.temp_allocator)
		out[j], _ = summarize_chains(ch, prob)
	}
	return out
}

// The sampler's own warnings, from a NUTS result: divergent transitions
// (the trajectory's energy error exceeded 1000; the posterior has regions
// the sampler cannot follow, and the draws may be biased), transitions that
// stopped at the tree-depth limit (an efficiency problem), and the energy
// Bayesian fraction of missing information per chain (Betancourt 2016):
// E-BFMI = mean((E_t - E_{t-1})²) / var(E), as ArviZ's bfmi. Below 0.3 the
// momentum resampling explores the energy distribution poorly, typically
// in heavy tails or funnels.
Sampler_Diagnostics :: struct {
	divergences:    int,
	max_depth_hits: int,
	min_e_bfmi:     f64, // over the chains; NaN without NUTS energies
	low_e_bfmi:     int, // chains with E-BFMI below 0.3
	ok:             bool, // no divergences, no depth hits and no low E-BFMI
}

// E-BFMI per chain from the energies of a NUTS result (nil otherwise, or
// with fewer than 3 draws per chain). Allocated; delete it.
e_bfmi :: proc(r: Sample_Result, allocator := context.allocator) -> []f64 {
	if r.sampler != .NUTS || len(r.energy) != r.chains * r.draws || r.draws < 3 {return nil}
	out := make([]f64, r.chains, allocator)
	for c in 0 ..< r.chains {
		e := r.energy[c * r.draws:(c + 1) * r.draws]
		num := 0.0
		for i in 1 ..< len(e) {num += (e[i] - e[i - 1]) * (e[i] - e[i - 1])}
		num /= f64(len(e) - 1)
		m := 0.0
		for v in e {m += v}
		m /= f64(len(e))
		den := 0.0
		for v in e {den += (v - m) * (v - m)}
		den /= f64(len(e) - 1)
		out[c] = num / den
	}
	return out
}

// The warnings of a NUTS result (for other samplers only the divergences,
// which are 0, and ok)
sampler_diagnostics :: proc(r: Sample_Result) -> Sampler_Diagnostics {
	d := Sampler_Diagnostics {
		divergences = r.divergences,
		min_e_bfmi  = math.nan_f64(),
	}
	if r.sampler == .NUTS {
		for t in r.tree_depth {if t >= r.max_depth {d.max_depth_hits += 1}}
		w.TEMP_GUARD()
		b := e_bfmi(r, context.temp_allocator)
		for v in b {
			if !(v >= d.min_e_bfmi) {d.min_e_bfmi = v}
			if v < 0.3 {d.low_e_bfmi += 1}
		}
	}
	d.ok = d.divergences == 0 && d.max_depth_hits == 0 && d.low_e_bfmi == 0
	return d
}

// ---------------------------------------------------------------------------
// The chain driver

@(private)
_Target :: struct {
	f:        Log_Density,
	data:     rawptr,
	dim:      int,
	has_grad: bool,
}

// the log density, and the gradient into grad (not nil): from f or by
// central differences with steps of ∛ε max(|x_j|, 1)
@(private)
_logp :: proc(t: ^_Target, x: []f64, grad: []f64) -> f64 {
	if grad == nil {return t.f(x, nil, t.data)}
	if t.has_grad {return t.f(x, grad, t.data)}
	lp := t.f(x, nil, t.data)
	for j in 0 ..< len(x) {
		xj := x[j]
		h := 6.0554544523933395e-6 * max(abs(xj), 1)
		x[j] = xj + h
		hi := x[j]
		fp := t.f(x, nil, t.data)
		x[j] = xj - h
		lo := x[j]
		fm := t.f(x, nil, t.data)
		x[j] = xj
		grad[j] = (fp - fm) / (hi - lo)
	}
	return lp
}

@(private = "file")
_finite :: proc(x: []f64) -> bool {
	for v in x {if math.is_nan(v) || math.is_inf(v) {return false}}
	return true
}

// a starting point: init (plus uniform(-jitter, jitter) per coordinate) or
// uniform(-radius, radius) coordinates, drawn again until the log density
// (and gradient) is finite, up to 100 tries; an init without jitter is
// tried once. evals counts the log density's evaluations.
@(private)
_initial :: proc(
	t: ^_Target,
	init: []f64,
	radius, jitter: f64,
	x, g: []f64,
	evals: ^int = nil,
) -> (
	lp: f64,
	ok: bool,
) {
	for _ in 0 ..< 100 {
		if init != nil {
			copy(x, init)
			if jitter > 0 {for &v in x {v += jitter * (2 * rand.float64() - 1)}}
		} else {
			for &v in x {v = 2 * radius * rand.float64() - radius}
		}
		lp = _logp(t, x, g)
		if evals != nil {evals^ += 1}
		if !math.is_nan(lp) && !math.is_inf(lp) && (g == nil || _finite(g)) {return lp, true}
		if init != nil && !(jitter > 0) {return 0, false}
	}
	return 0, false
}

@(private = "file")
_run_chain :: proc(
	f: Log_Density,
	data: rawptr,
	dim: int,
	o: Sample_Options,
	res: ^Sample_Result,
	c: int,
) -> bool {
	w.TEMP_GUARD()
	t := _Target{f, data, dim, o.has_gradient}
	switch o.sampler {
	case .NUTS:
		return _run_nuts(&t, o, res, c)
	case .Metropolis:
		return _run_metropolis(&t, o, res, c)
	case .Slice:
		return _run_slice(&t, o, res, c)
	case .Variational, .SMC:
	}
	return false
}

// ---------------------------------------------------------------------------
// Stan's adaptation: dual averaging of the step size and windowed estimates
// of the variances

@(private = "file")
_Dual_Averaging :: struct {
	counter, s_bar, x_bar, mu: f64,
	delta, gamma, kappa, t0:   f64,
}

@(private = "file")
_da_init :: proc(delta: f64) -> _Dual_Averaging {
	return _Dual_Averaging{delta = delta, gamma = 0.05, kappa = 0.75, t0 = 10}
}

@(private = "file")
_da_restart :: proc(d: ^_Dual_Averaging) {
	d.counter, d.s_bar, d.x_bar = 0, 0, 0
}

// one step on log ε towards the target acceptance; returns the new ε
@(private = "file")
_da_learn :: proc(d: ^_Dual_Averaging, accept: f64) -> f64 {
	d.counter += 1
	a := min(accept, 1)
	eta := 1 / (d.counter + d.t0)
	d.s_bar = (1 - eta) * d.s_bar + eta * (d.delta - a)
	x := d.mu - d.s_bar * math.sqrt(d.counter) / d.gamma
	x_eta := math.pow(d.counter, -d.kappa)
	d.x_bar = (1 - x_eta) * d.x_bar + x_eta * x
	return math.exp(x)
}

// Stan's windowed_adaptation: an initial buffer of 75 iterations, windows
// of 25, 50, 100, ... and a terminal buffer of 50 (15%, 75% and 10% of the
// warmup when it is shorter than 150); none below 20 warmup iterations
@(private = "file")
_Windows :: struct {
	num_warmup, init_buffer, term_buffer, base_window: int,
	counter, window_size, next_window:                 int,
	active:                                            bool,
}

@(private = "file")
_windows_init :: proc(warmup: int) -> _Windows {
	wd := _Windows {
		num_warmup  = warmup,
		init_buffer = 75,
		term_buffer = 50,
		base_window = 25,
	}
	if warmup < 20 {return wd}
	wd.active = true
	if wd.init_buffer + wd.base_window + wd.term_buffer > warmup {
		wd.init_buffer = int(0.15 * f64(warmup))
		wd.term_buffer = int(0.1 * f64(warmup))
		wd.base_window = warmup - (wd.init_buffer + wd.term_buffer)
	}
	wd.counter = 0
	wd.window_size = wd.base_window
	wd.next_window = wd.init_buffer + wd.window_size - 1
	return wd
}

@(private = "file")
_in_window :: proc(wd: ^_Windows) -> bool {
	return(
		wd.active &&
		wd.counter >= wd.init_buffer &&
		wd.counter < wd.num_warmup - wd.term_buffer &&
		wd.counter != wd.num_warmup \
	)
}

@(private = "file")
_window_end :: proc(wd: ^_Windows) -> bool {
	return wd.active && wd.counter == wd.next_window && wd.counter != wd.num_warmup
}

@(private = "file")
_next_window :: proc(wd: ^_Windows) {
	last := wd.num_warmup - wd.term_buffer - 1
	if wd.next_window == last {return}
	wd.window_size *= 2
	wd.next_window = wd.counter + wd.window_size
	if wd.next_window != last {
		if wd.next_window + 2 * wd.window_size >=
		   wd.num_warmup - wd.term_buffer {wd.next_window = last}
	}
}

// Welford's running mean and covariance (diagonal only when full is false)
@(private = "file")
_Welford :: struct {
	n:     int,
	mean:  []f64,
	m2:    []f64, // d values, or d x d
	delta: []f64,
	full:  bool,
}

@(private = "file")
_welford_make :: proc(d: int, full: bool) -> _Welford {
	return _Welford {
		0,
		make([]f64, d, context.temp_allocator),
		make([]f64, d * d if full else d, context.temp_allocator),
		make([]f64, d, context.temp_allocator),
		full,
	}
}

@(private = "file")
_welford_add :: proc(e: ^_Welford, x: []f64) {
	e.n += 1
	d := len(x)
	delta := e.delta
	for v, j in x {
		delta[j] = v - e.mean[j]
		e.mean[j] += delta[j] / f64(e.n)
	}
	if e.full {
		for i in 0 ..< d {for j in 0 ..< d {e.m2[i * d + j] += (x[i] - e.mean[i]) * delta[j]}}
	} else {
		for j in 0 ..< d {e.m2[j] += (x[j] - e.mean[j]) * delta[j]}
	}
}

// the regularized estimate (n / (n + 5)) S + 1e-3 (5 / (n + 5)) I into out,
// and restart
@(private = "file")
_welford_take :: proc(e: ^_Welford, out: []f64) {
	n := f64(e.n)
	d := len(e.mean)
	for v, k in e.m2 {
		s := v / (n - 1) if e.n > 1 else 0
		diag := !e.full || k / d == k % d
		out[k] = (n / (n + 5)) * s + (1e-3 * (5 / (n + 5)) if diag else 0)
	}
	e.n = 0
	for &v in e.mean {v = 0}
	for &v in e.m2 {v = 0}
}

// ---------------------------------------------------------------------------
// NUTS

@(private = "file")
_Point :: struct {
	q, p, g: []f64,
	lp:      f64,
}

@(private = "file")
_point_make :: proc(d: int) -> _Point {
	return _Point {
		make([]f64, d, context.temp_allocator),
		make([]f64, d, context.temp_allocator),
		make([]f64, d, context.temp_allocator),
		0,
	}
}

@(private = "file")
_point_copy :: proc(dst, src: ^_Point) {
	copy(dst.q, src.q)
	copy(dst.p, src.p)
	copy(dst.g, src.g)
	dst.lp = src.lp
}

// the buffers of one level of the tree recursion
@(private = "file")
_Level :: struct {
	z_final:                                                  _Point,
	p_sharp_init_end, p_sharp_final_beg, rho_init, rho_final: []f64,
	p_init_end, p_final_beg, rho_ext:                         []f64,
}

@(private = "file")
_Nuts :: struct {
	t:              ^_Target,
	d:              int,
	eps:            f64,
	minv:           []f64, // the metric: d variances, or d x d with dense
	dense:          bool,
	lchol:          []f64, // dense: the lower Cholesky factor of minv
	z:              _Point, // the integrator's state
	levels:         []_Level,
	n_leapfrog:     int,
	sum_metro_prob: f64,
	divergent:      bool,
}

// row i of the dense metric times p
@(private = "file")
_minv_row :: #force_inline proc(s: ^_Nuts, i: int, p: []f64) -> f64 {
	r := 0.0
	row := s.minv[i * s.d:(i + 1) * s.d]
	for v, j in row {r += v * p[j]}
	return r
}

@(private = "file")
_hamiltonian :: proc(s: ^_Nuts, z: ^_Point) -> f64 {
	k := 0.0
	if s.dense {
		for v, i in z.p {k += v * _minv_row(s, i, z.p)}
	} else {
		for v, j in z.p {k += s.minv[j] * v * v}
	}
	return -z.lp + 0.5 * k
}

@(private = "file")
_leapfrog :: proc(s: ^_Nuts, eps: f64) {
	z := &s.z
	for j in 0 ..< s.d {z.p[j] += 0.5 * eps * z.g[j]}
	if s.dense {
		for i in 0 ..< s.d {z.q[i] += eps * _minv_row(s, i, z.p)}
	} else {
		for j in 0 ..< s.d {z.q[j] += eps * s.minv[j] * z.p[j]}
	}
	z.lp = _logp(s.t, z.q, z.g)
	for j in 0 ..< s.d {z.p[j] += 0.5 * eps * z.g[j]}
}

// a momentum from N(0, M), M = minv⁻¹: z / √minv, or with dense
// minv = L Lᵀ the solution of Lᵀ p = z (Stan's dense_e_metric::sample_p)
@(private = "file")
_sample_p :: proc(s: ^_Nuts, p: []f64) {
	d := s.d
	if !s.dense {
		for j in 0 ..< d {p[j] = rand.norm_float64() / math.sqrt(s.minv[j])}
		return
	}
	for j in 0 ..< d {p[j] = rand.norm_float64()}
	for i := d - 1; i >= 0; i -= 1 {
		v := p[i]
		for k in i + 1 ..< d {v -= s.lchol[k * d + i] * p[k]}
		p[i] = v / s.lchol[i * d + i]
	}
}

@(private = "file")
_log_sum_exp :: proc(a, b: f64) -> f64 {
	if math.is_inf(a, -1) {return b}
	if math.is_inf(b, -1) {return a}
	m := max(a, b)
	return m + math.ln(math.exp(a - m) + math.exp(b - m))
}

// the generalized no-U-turn criterion
@(private = "file")
_criterion :: proc(p_sharp_minus, p_sharp_plus, rho: []f64) -> bool {
	a, b := 0.0, 0.0
	for v, j in rho {
		a += p_sharp_plus[j] * v
		b += p_sharp_minus[j] * v
	}
	return a > 0 && b > 0
}

@(private = "file")
_set_sharp :: proc(s: ^_Nuts, p_sharp, p: []f64) {
	if s.dense {
		for i in 0 ..< s.d {p_sharp[i] = _minv_row(s, i, p)}
		return
	}
	for v, j in p {p_sharp[j] = s.minv[j] * v}
}

// Stan's base_nuts::build_tree
@(private = "file")
_build_tree :: proc(
	s: ^_Nuts,
	depth: int,
	z_propose: ^_Point,
	p_sharp_beg, p_sharp_end, rho, p_beg, p_end: []f64,
	H0, sign: f64,
	log_sum_weight: ^f64,
) -> bool {
	if depth == 0 {
		_leapfrog(s, sign * s.eps)
		s.n_leapfrog += 1
		h := _hamiltonian(s, &s.z)
		if math.is_nan(h) {h = math.inf_f64(1)}
		if h - H0 > 1000 {s.divergent = true}
		log_sum_weight^ = _log_sum_exp(log_sum_weight^, H0 - h)
		s.sum_metro_prob += 1 if H0 - h > 0 else math.exp(H0 - h)
		_point_copy(z_propose, &s.z)
		_set_sharp(s, p_sharp_beg, s.z.p)
		copy(p_sharp_end, p_sharp_beg)
		for v, j in s.z.p {rho[j] += v}
		copy(p_beg, s.z.p)
		copy(p_end, s.z.p)
		return !s.divergent
	}
	b := &s.levels[depth]
	for j in 0 ..< s.d {
		b.p_init_end[j], b.p_sharp_init_end[j], b.rho_init[j] = 0, 0, 0
	}
	lsw_init := math.inf_f64(-1)
	if !_build_tree(
		s,
		depth - 1,
		z_propose,
		p_sharp_beg,
		b.p_sharp_init_end,
		b.rho_init,
		p_beg,
		b.p_init_end,
		H0,
		sign,
		&lsw_init,
	) {
		return false
	}
	_point_copy(&b.z_final, &s.z)
	for j in 0 ..< s.d {
		b.p_final_beg[j], b.p_sharp_final_beg[j], b.rho_final[j] = 0, 0, 0
	}
	lsw_final := math.inf_f64(-1)
	if !_build_tree(
		s,
		depth - 1,
		&b.z_final,
		b.p_sharp_final_beg,
		p_sharp_end,
		b.rho_final,
		b.p_final_beg,
		p_end,
		H0,
		sign,
		&lsw_final,
	) {
		return false
	}
	lsw_sub := _log_sum_exp(lsw_init, lsw_final)
	log_sum_weight^ = _log_sum_exp(log_sum_weight^, lsw_sub)
	if lsw_final > lsw_sub {
		_point_copy(z_propose, &b.z_final)
	} else if rand.float64() < math.exp(lsw_final - lsw_sub) {
		_point_copy(z_propose, &b.z_final)
	}
	// rho_subtree into rho_ext, added to rho
	for j in 0 ..< s.d {
		b.rho_ext[j] = b.rho_init[j] + b.rho_final[j]
		rho[j] += b.rho_ext[j]
	}
	persist := _criterion(p_sharp_beg, p_sharp_end, b.rho_ext)
	for j in 0 ..< s.d {b.rho_ext[j] = b.rho_init[j] + b.p_final_beg[j]}
	persist = persist && _criterion(p_sharp_beg, b.p_sharp_final_beg, b.rho_ext)
	for j in 0 ..< s.d {b.rho_ext[j] = b.rho_final[j] + b.p_init_end[j]}
	persist = persist && _criterion(b.p_sharp_init_end, p_sharp_end, b.rho_ext)
	return persist
}

@(private = "file")
_Top :: struct {
	z_fwd, z_bck, z_sample, z_propose:                                  _Point,
	p_sharp_fwd_bck, p_sharp_fwd_fwd, p_sharp_bck_fwd, p_sharp_bck_bck: []f64,
	p_fwd_fwd, p_fwd_bck, p_bck_fwd, p_bck_bck:                         []f64,
	rho, rho_fwd, rho_bck, rho_ext:                                     []f64,
}

@(private = "file")
_vec :: proc(d: int) -> []f64 {return make([]f64, d, context.temp_allocator)}

// one NUTS transition from s.z (q, lp, g); returns the accept statistic,
// tree depth and energy, with s.z at the draw
@(private = "file")
_nuts_transition :: proc(
	s: ^_Nuts,
	tp: ^_Top,
	max_depth: int,
) -> (
	accept: f64,
	depth: int,
	energy: f64,
) {
	d := s.d
	_sample_p(s, s.z.p)
	_point_copy(&tp.z_fwd, &s.z)
	_point_copy(&tp.z_bck, &s.z)
	_point_copy(&tp.z_sample, &s.z)
	_point_copy(&tp.z_propose, &s.z)
	_set_sharp(s, tp.p_sharp_fwd_bck, s.z.p)
	copy(tp.p_sharp_fwd_fwd, tp.p_sharp_fwd_bck)
	copy(tp.p_sharp_bck_fwd, tp.p_sharp_fwd_bck)
	copy(tp.p_sharp_bck_bck, tp.p_sharp_fwd_bck)
	copy(tp.p_fwd_fwd, s.z.p)
	copy(tp.p_fwd_bck, s.z.p)
	copy(tp.p_bck_fwd, s.z.p)
	copy(tp.p_bck_bck, s.z.p)
	copy(tp.rho, s.z.p)
	log_sum_weight := 0.0
	H0 := _hamiltonian(s, &s.z)
	s.n_leapfrog, s.sum_metro_prob, s.divergent = 0, 0, false
	for depth < max_depth {
		for j in 0 ..< d {tp.rho_fwd[j], tp.rho_bck[j] = 0, 0}
		valid: bool
		lsw_sub := math.inf_f64(-1)
		if rand.float64() > 0.5 {
			_point_copy(&s.z, &tp.z_fwd)
			copy(tp.rho_bck, tp.rho)
			copy(tp.p_bck_fwd, tp.p_fwd_bck)
			copy(tp.p_sharp_bck_fwd, tp.p_sharp_fwd_bck)
			valid = _build_tree(
				s,
				depth,
				&tp.z_propose,
				tp.p_sharp_fwd_bck,
				tp.p_sharp_fwd_fwd,
				tp.rho_fwd,
				tp.p_fwd_bck,
				tp.p_fwd_fwd,
				H0,
				1,
				&lsw_sub,
			)
			_point_copy(&tp.z_fwd, &s.z)
		} else {
			_point_copy(&s.z, &tp.z_bck)
			copy(tp.rho_fwd, tp.rho)
			copy(tp.p_fwd_bck, tp.p_bck_fwd)
			copy(tp.p_sharp_fwd_bck, tp.p_sharp_bck_fwd)
			valid = _build_tree(
				s,
				depth,
				&tp.z_propose,
				tp.p_sharp_bck_fwd,
				tp.p_sharp_bck_bck,
				tp.rho_bck,
				tp.p_bck_fwd,
				tp.p_bck_bck,
				H0,
				-1,
				&lsw_sub,
			)
			_point_copy(&tp.z_bck, &s.z)
		}
		if !valid {break}
		depth += 1
		if lsw_sub > log_sum_weight {
			_point_copy(&tp.z_sample, &tp.z_propose)
		} else if rand.float64() < math.exp(lsw_sub - log_sum_weight) {
			_point_copy(&tp.z_sample, &tp.z_propose)
		}
		log_sum_weight = _log_sum_exp(log_sum_weight, lsw_sub)
		for j in 0 ..< d {tp.rho[j] = tp.rho_bck[j] + tp.rho_fwd[j]}
		persist := _criterion(tp.p_sharp_bck_bck, tp.p_sharp_fwd_fwd, tp.rho)
		for j in 0 ..< d {tp.rho_ext[j] = tp.rho_bck[j] + tp.p_fwd_bck[j]}
		persist = persist && _criterion(tp.p_sharp_bck_bck, tp.p_sharp_fwd_bck, tp.rho_ext)
		for j in 0 ..< d {tp.rho_ext[j] = tp.rho_fwd[j] + tp.p_bck_fwd[j]}
		persist = persist && _criterion(tp.p_sharp_bck_fwd, tp.p_sharp_fwd_fwd, tp.rho_ext)
		if !persist {break}
	}
	accept = s.sum_metro_prob / f64(s.n_leapfrog)
	_point_copy(&s.z, &tp.z_sample)
	return accept, depth, _hamiltonian(s, &s.z)
}

// Stan's init_stepsize: double or halve ε until one leapfrog step's
// acceptance crosses 0.8
@(private = "file")
_init_stepsize :: proc(s: ^_Nuts, z_init: ^_Point) {
	if s.eps == 0 || s.eps > 1e7 || math.is_nan(s.eps) {return}
	trial :: proc(s: ^_Nuts, z_init: ^_Point) -> f64 {
		_point_copy(&s.z, z_init)
		_sample_p(s, s.z.p)
		H0 := _hamiltonian(s, &s.z)
		_leapfrog(s, s.eps)
		h := _hamiltonian(s, &s.z)
		if math.is_nan(h) {h = math.inf_f64(1)}
		return H0 - h
	}
	direction := 1 if trial(s, z_init) > math.ln(0.8) else -1
	for {
		dh := trial(s, z_init)
		if direction == 1 && !(dh > math.ln(0.8)) {break}
		if direction == -1 && !(dh < math.ln(0.8)) {break}
		s.eps = s.eps * 2 if direction == 1 else s.eps * 0.5
		if s.eps > 1e7 || s.eps == 0 {break}
	}
	_point_copy(&s.z, z_init)
}

@(private = "file")
_run_nuts :: proc(t: ^_Target, o: Sample_Options, res: ^Sample_Result, c: int) -> bool {
	d := t.dim
	dense := o.metric == .Dense
	s := _Nuts {
		t     = t,
		d     = d,
		eps   = o.step_size,
		minv  = make([]f64, d * d if dense else d, context.temp_allocator),
		dense = dense,
		z     = _point_make(d),
	}
	if o.inv_metric != nil {
		copy(s.minv, o.inv_metric)
	} else if dense {
		for j in 0 ..< d {s.minv[j * d + j] = 1}
	} else {
		for &v in s.minv {v = 1}
	}
	minv_new: []f64 // the estimate at the end of a window
	if dense {
		s.lchol = make([]f64, d * d, context.temp_allocator)
		copy(s.lchol, s.minv)
		_chol(s.lchol, d) // checked in sample
		minv_new = make([]f64, d * d, context.temp_allocator)
	}
	s.levels = make([]_Level, o.max_depth + 1, context.temp_allocator)
	for &l in s.levels {
		l = _Level {
			z_final           = _point_make(d),
			p_sharp_init_end  = _vec(d),
			p_sharp_final_beg = _vec(d),
			rho_init          = _vec(d),
			rho_final         = _vec(d),
			p_init_end        = _vec(d),
			p_final_beg       = _vec(d),
			rho_ext           = _vec(d),
		}
	}
	tp := _Top {
		z_fwd           = _point_make(d),
		z_bck           = _point_make(d),
		z_sample        = _point_make(d),
		z_propose       = _point_make(d),
		p_sharp_fwd_bck = _vec(d),
		p_sharp_fwd_fwd = _vec(d),
		p_sharp_bck_fwd = _vec(d),
		p_sharp_bck_bck = _vec(d),
		p_fwd_fwd       = _vec(d),
		p_fwd_bck       = _vec(d),
		p_bck_fwd       = _vec(d),
		p_bck_bck       = _vec(d),
		rho             = _vec(d),
		rho_fwd         = _vec(d),
		rho_bck         = _vec(d),
		rho_ext         = _vec(d),
	}
	lp, ok := _initial(t, o.init, o.init_radius, o.init_jitter, s.z.q, s.z.g)
	if !ok {return false}
	s.z.lp = lp
	da := _da_init(o.target_accept)
	da.mu = math.ln(10 * s.eps)
	wd := _windows_init(o.warmup)
	est := _welford_make(d, dense)
	z_init := _point_make(d)
	if o.warmup > 0 {
		_point_copy(&z_init, &s.z)
		_init_stepsize(&s, &z_init)
	}
	for it in 0 ..< o.warmup + o.draws {
		accept, depth, energy := _nuts_transition(&s, &tp, o.max_depth)
		if it < o.warmup {
			s.eps = _da_learn(&da, accept)
			if _in_window(&wd) {_welford_add(&est, s.z.q)}
			if _window_end(&wd) {
				_next_window(&wd)
				if dense {
					// keep the old metric if the estimate is not positive definite
					_welford_take(&est, minv_new)
					copy(s.lchol, minv_new)
					if _chol(s.lchol, d) {
						copy(s.minv, minv_new)
					} else {
						copy(s.lchol, s.minv)
						_chol(s.lchol, d)
					}
				} else {
					_welford_take(&est, s.minv)
				}
				wd.counter += 1
				_point_copy(&z_init, &s.z)
				_init_stepsize(&s, &z_init)
				da.mu = math.ln(10 * s.eps)
				_da_restart(&da)
			} else {
				wd.counter += 1
			}
			if it == o.warmup - 1 {s.eps = math.exp(da.x_bar)}
			continue
		}
		k := c * o.draws + (it - o.warmup)
		copy(res.samples[k * d:(k + 1) * d], s.z.q)
		res.log_density[k] = s.z.lp
		res.accept_stat[k] = accept
		res.divergent[k] = s.divergent
		res.tree_depth[k] = depth
		res.n_leapfrog[k] = s.n_leapfrog
		res.energy[k] = energy
	}
	res.step_size[c] = s.eps
	copy(res.inv_metric[c * len(s.minv):(c + 1) * len(s.minv)], s.minv)
	return true
}

// ---------------------------------------------------------------------------
// Adaptive random-walk Metropolis

@(private = "file")
_run_metropolis :: proc(t: ^_Target, o: Sample_Options, res: ^Sample_Result, c: int) -> bool {
	d := t.dim
	x := _vec(d)
	y := _vec(d)
	z := _vec(d)
	cov := _vec(d * d) // the proposal covariance and, in l, its Cholesky factor
	l := _vec(d * d)
	for j in 0 ..< d {cov[j * d + j], l[j * d + j] = 1, 1}
	lp, ok := _initial(t, o.init, o.init_radius, o.init_jitter, x, nil)
	if !ok {return false}
	eps0 := 2.38 / math.sqrt(f64(d))
	eps := eps0
	da := _da_init(o.target_accept)
	da.mu = math.ln(eps0)
	wd := _windows_init(o.warmup)
	est := _welford_make(d, true)
	for it in 0 ..< o.warmup + o.draws {
		for &v in z {v = rand.norm_float64()}
		for i in 0 ..< d {
			s := 0.0
			for k in 0 ..= i {s += l[i * d + k] * z[k]}
			y[i] = x[i] + eps * s
		}
		ly := _logp(t, y, nil)
		ratio := ly - lp
		accept := 0.0
		if !math.is_nan(ratio) {accept = 1 if ratio >= 0 else math.exp(ratio)}
		if rand.float64() < accept {
			copy(x, y)
			lp = ly
		}
		if it < o.warmup {
			eps = _da_learn(&da, accept)
			if _in_window(&wd) {_welford_add(&est, x)}
			if _window_end(&wd) {
				_next_window(&wd)
				_welford_take(&est, cov)
				copy(l, cov)
				if !_chol(l, d) {
					for &v in cov {v = 0}
					for &v in l {v = 0}
					for j in 0 ..< d {cov[j * d + j], l[j * d + j] = 1, 1}
				}
				eps = eps0
				da.mu = math.ln(eps0)
				_da_restart(&da)
			}
			wd.counter += 1
			if it == o.warmup - 1 {eps = math.exp(da.x_bar)}
			continue
		}
		k := c * o.draws + (it - o.warmup)
		copy(res.samples[k * d:(k + 1) * d], x)
		res.log_density[k] = lp
		res.accept_stat[k] = accept
	}
	res.step_size[c] = eps
	for j in 0 ..< d {res.inv_metric[c * d + j] = cov[j * d + j]}
	return true
}

// Cholesky factor in place (lower triangle, upper zeroed)
@(private)
_chol :: proc(a: []f64, n: int) -> bool {
	for j in 0 ..< n {
		s := a[j * n + j]
		for k in 0 ..< j {s -= a[j * n + k] * a[j * n + k]}
		if !(s > 0) {return false}
		dj := math.sqrt(s)
		a[j * n + j] = dj
		for i in j + 1 ..< n {
			v := a[i * n + j]
			for k in 0 ..< j {v -= a[i * n + k] * a[j * n + k]}
			a[i * n + j] = v / dj
		}
	}
	for i in 0 ..< n {for j in i + 1 ..< n {a[i * n + j] = 0}}
	return true
}

// ---------------------------------------------------------------------------
// Slice sampling

@(private = "file")
_run_slice :: proc(t: ^_Target, o: Sample_Options, res: ^Sample_Result, c: int) -> bool {
	d := t.dim
	x := _vec(d)
	width := _vec(d)
	for &v in width {v = 1}
	lp, ok := _initial(t, o.init, o.init_radius, o.init_jitter, x, nil)
	if !ok {return false}
	wd := _windows_init(o.warmup)
	est := _welford_make(d, false)
	vars := _vec(d)
	M :: 50 // the most steps out on each side
	for it in 0 ..< o.warmup + o.draws {
		evals := 0
		for j in 0 ..< d {
			xj := x[j]
			level := lp - (-math.ln(1 - rand.float64())) // log of a uniform height under the density
			wj := width[j]
			lo := xj - wj * rand.float64()
			hi := lo + wj
			jl := int(math.floor(f64(M) * rand.float64()))
			jr := M - 1 - jl
			at :: proc(t: ^_Target, x: []f64, j: int, v: f64, evals: ^int) -> f64 {
				x[j] = v
				evals^ += 1
				r := _logp(t, x, nil)
				return r if !math.is_nan(r) else math.inf_f64(-1)
			}
			for jl > 0 && at(t, x, j, lo, &evals) > level {lo -= wj; jl -= 1}
			for jr > 0 && at(t, x, j, hi, &evals) > level {hi += wj; jr -= 1}
			for {
				v := lo + rand.float64() * (hi - lo)
				lv := at(t, x, j, v, &evals)
				if lv > level {
					lp = lv
					break
				}
				if v < xj {lo = v} else {hi = v}
				if hi - lo < 1e-300 * max(abs(xj), 1) {
					x[j] = xj
					break
				}
			}
		}
		if it < o.warmup {
			if _in_window(&wd) {_welford_add(&est, x)}
			if _window_end(&wd) {
				_next_window(&wd)
				_welford_take(&est, vars)
				for j in 0 ..< d {width[j] = 2 * math.sqrt(vars[j])}
			}
			wd.counter += 1
			continue
		}
		k := c * o.draws + (it - o.warmup)
		copy(res.samples[k * d:(k + 1) * d], x)
		res.log_density[k] = lp
		res.accept_stat[k] = 1
		res.n_leapfrog[k] = evals
	}
	res.step_size[c] = math.nan_f64()
	copy(res.inv_metric[c * d:(c + 1) * d], width)
	return true
}
