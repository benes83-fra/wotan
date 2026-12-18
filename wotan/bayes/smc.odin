package bayes

import w "../core"
import la "../linalg"
import st_ "../stats"
import "../util"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"

// Sequential Monte Carlo with adaptive tempering (Del Moral, Doucet and Jasra
// 2006; as PyMC's sample_smc): particles drawn from the prior move through
// the distributions
//
//     p_β(θ) ∝ p(θ) p(y | θ)^β,   0 = β_0 < β_1 < ... < β_K = 1,
//
// from the prior to the posterior. At each stage:
// - the next β is chosen by bisection so that the effective sample size of
//   the weights p(y | θ_i)^(β_new - β) is ess_threshold times the particles
//   (1 at once when that is already reached);
// - the mean of those weights multiplies the estimate of the evidence p(y);
// - the particles are resampled by their weights (systematic resampling);
// - each particle takes Metropolis steps that leave p_β invariant:
//   independent proposals from a multivariate t (5 degrees of freedom) with
//   the particles' mean and covariance, or a random walk with that
//   covariance (scaled to an acceptance near 0.234). All particles step
//   together until 99% of them have accepted a move since the resampling
//   and no coordinate's rank correlation with its position at the stage's
//   start exceeds `correlation`, at most max_steps times. Resampling
//   duplicates particles, and copies that have not moved apart make the
//   evidence and the spread of the draws too small: the stopping rule is
//   what keeps them honest. (With independent proposals the correlation
//   alone stops too early: it measures the share of particles that have
//   moved, and leaves the rest as copies.)
//
// What it is for:
// - posteriors with several modes: the particles spread over all of them
//   while β is small, and resampling keeps each mode's share, where an MCMC
//   chain stays in the mode it starts in;
// - the evidence p(y), for Bayes factors, as a by-product: the product of
//   the stages' mean weights estimates p(y). With fixed temperatures it
//   would be unbiased; choosing them from the same weights adds a small
//   bias, below what the tests can see (within 0.01 in log p(y), against a
//   spread of 0.1 between runs, for a 7-parameter regression).
//
// Several independent runs give R-hat between runs and the standard error
// of the evidence. The runs go one after another; within a run the
// particles move in parallel, in 64 fixed chunks with generators seeded
// from the run's, so the draws are the same with any number of threads
// (the model's procedures must allow calls from several threads at once).
// The particles of a run are not a Markov chain: ESS estimates that read
// them as one (ess_bulk) do not apply.
//
// The model gives the log prior density and the log likelihood separately,
// both with every constant, on the scale that is sampled (for an
// unconstrained parameter x = log σ the prior includes the Jacobian), and
// draws from the prior on that scale. The gradient is not used.

// Draws x (dim values) from the prior, with the context's generator
Smc_Prior_Draw :: #type proc(x: []f64, data: rawptr)

Smc_Model :: struct {
	log_prior:  Log_Density, // normalized, with the Jacobian of the sampled scale; called with grad = nil
	log_lik:    Log_Density, // with its constants; -Inf where impossible
	prior_draw: Smc_Prior_Draw,
	data:       rawptr,
}

Smc_Kernel :: enum {
	Independent, // independent Metropolis-Hastings from a multivariate t (5 degrees of freedom) with the particles' mean and covariance Σ
	Random_Walk, // Metropolis random walk, N(0, s² Σ) steps with Σ the particles' covariance
}

// The zero value is PyMC's default size: 4 runs of 2000 particles.
Smc_Options :: struct {
	particles:     int, // per run; 0 = 2000
	runs:          int, // independent runs; 0 = 4
	ess_threshold: f64, // the share of particles the weights' ESS keeps per stage; 0 = 0.5
	kernel:        Smc_Kernel,
	max_steps:     int, // Metropolis steps per particle and stage, at most; 0 = 100
	correlation:   f64, // move until no coordinate's rank correlation with the stage's start exceeds this (and 99% of the particles have moved); 0 = 0.1
	serial:        bool, // move the particles on the calling thread
}

// Free with smc_destroy.
Smc_Result :: struct {
	draws:            Sample_Result, // the final particles: runs as chains, particles as draws; log_density = log prior + log likelihood
	log_evidence:     f64, // log p(y): the log of the mean of the runs' estimates of p(y)
	log_evidence_se:  f64, // its standard error, from the spread of the runs (NaN for one run)
	run_log_evidence: []f64, // per run
	betas:            [][]f64, // per run: the inverse temperatures β_1 .. β_K = 1
	acceptance:       [][]f64, // per run and stage: the Metropolis acceptance rate
	steps:            [][]int, // per run and stage: Metropolis steps per particle
	allocator:        mem.Allocator,
}

smc_destroy :: proc(r: ^Smc_Result) {
	a := r.allocator
	sample_result_destroy(&r.draws)
	delete(r.run_log_evidence, a)
	for b in r.betas {delete(b, a)}
	for b in r.acceptance {delete(b, a)}
	for b in r.steps {delete(b, a)}
	delete(r.betas, a)
	delete(r.acceptance, a)
	delete(r.steps, a)
	r^ = {}
}

// the most tempering stages of a run
SMC_MAX_STAGES :: 1000

// Draws from the posterior of model and its log evidence. ok = false for dim
// < 1, a missing procedure, an ess_threshold outside (0, 1), fewer than 2
// particles, a prior draw where the log prior is not finite, no finite
// likelihood among the prior draws, or a run that needs more than
// SMC_MAX_STAGES stages.
smc :: proc(
	model: Smc_Model,
	dim: int,
	options := Smc_Options{},
	allocator := context.allocator,
) -> (
	res: Smc_Result,
	ok: bool,
) {
	o := options
	if dim < 1 ||
	   model.log_prior == nil ||
	   model.log_lik == nil ||
	   model.prior_draw == nil {return}
	if o.particles == 0 {o.particles = 2000}
	if o.runs <= 0 {o.runs = 4}
	if o.ess_threshold == 0 {o.ess_threshold = 0.5}
	if o.max_steps <= 0 {o.max_steps = 100}
	if o.correlation == 0 {o.correlation = 0.1}
	if o.particles < 2 || !(o.ess_threshold > 0 && o.ess_threshold < 1) {return}
	R, N := o.runs, o.particles
	res.allocator = allocator
	res.draws = Sample_Result {
		dim         = dim,
		chains      = R,
		draws       = N,
		samples     = make([]f64, R * N * dim, allocator),
		log_density = make([]f64, R * N, allocator),
		sampler     = .SMC,
		allocator   = allocator,
	}
	M := SMC_MAX_STAGES
	log_z := make([]f64, R, allocator)
	n_stage := make([]int, R, allocator)
	betas := make([]f64, R * M, allocator)
	accs := make([]f64, R * M, allocator)
	steps := make([]int, R * M, allocator)
	defer {
		delete(n_stage, allocator)
		delete(betas, allocator)
		delete(accs, allocator)
		delete(steps, allocator)
	}
	seeds := make([]u64, R, context.temp_allocator)
	for &s in seeds {s = rand.uint64()}
	all_ok := true
	for r in 0 ..< R {
		state := rand.create(seeds[r])
		gen := rand.default_random_generator(&state)
		ok_r: bool
		ok_r, log_z[r], n_stage[r] = _smc_run(
			model,
			dim,
			o,
			gen,
			res.draws.samples[r * N * dim:][:N * dim],
			res.draws.log_density[r * N:][:N],
			betas[r * M:][:M],
			accs[r * M:][:M],
			steps[r * M:][:M],
		)
		if !ok_r {all_ok = false; break}
	}
	delete(seeds, context.temp_allocator)
	if !all_ok {
		res.run_log_evidence = log_z
		smc_destroy(&res)
		return {}, false
	}
	res.run_log_evidence = log_z
	res.betas = make([][]f64, R, allocator)
	res.acceptance = make([][]f64, R, allocator)
	res.steps = make([][]int, R, allocator)
	for r in 0 ..< R {
		k := n_stage[r]
		res.betas[r] = make([]f64, k, allocator)
		res.acceptance[r] = make([]f64, k, allocator)
		res.steps[r] = make([]int, k, allocator)
		copy(res.betas[r], betas[r * M:][:k])
		copy(res.acceptance[r], accs[r * M:][:k])
		copy(res.steps[r], steps[r * M:][:k])
	}
	// log of the mean of the runs' p(y), and its standard error by the delta
	// method: sd(p_r) / (mean(p_r) √R)
	mx := log_z[0]
	for v in log_z {mx = max(mx, v)}
	m, m2 := 0.0, 0.0
	for v in log_z {
		e := math.exp(v - mx)
		m += e
		m2 += e * e
	}
	m /= f64(R)
	res.log_evidence = mx + math.ln(m)
	res.log_evidence_se = math.nan_f64()
	if R > 1 {
		v := (m2 / f64(R) - m * m) * f64(R) / f64(R - 1)
		res.log_evidence_se = math.sqrt(max(v, 0) / f64(R)) / m
	}
	return res, true
}

// the chunks of particles that run in parallel: fixed, so that the draws
// do not depend on the number of threads
@(private = "file")
SMC_CHUNKS :: 64

// the state of a run, shared by its chunks
@(private = "file")
_Smc_Run :: struct {
	model:    Smc_Model,
	d, n:     int,
	x:        []f64, // n x d
	lp, ll:   []f64, // log prior, log likelihood
	seeds:    []u64, // per chunk
	accepted: []int, // per chunk
	moved:    []bool, // per particle: a move accepted since the stage's resampling
	bad:      []bool, // per chunk: a prior draw without a finite log prior
	// the move
	beta:     f64,
	kernel:   Smc_Kernel,
	n_steps:  int,
	scale:    f64,
	mean, L:  []f64,
}

@(private = "file")
_smc_chunk :: proc(st: ^_Smc_Run, c: int) -> (lo, hi: int) {
	return c * st.n / SMC_CHUNKS, (c + 1) * st.n / SMC_CHUNKS
}

// prior draws and their log densities, chunk by chunk
@(private = "file")
_smc_init_body :: proc(data: rawptr, begin, end: int) {
	st := (^_Smc_Run)(data)
	d := st.d
	for c in begin ..< end {
		state := rand.create(st.seeds[c])
		context.random_generator = rand.default_random_generator(&state)
		lo, hi := _smc_chunk(st, c)
		for i in lo ..< hi {
			xi := st.x[i * d:][:d]
			st.model.prior_draw(xi, st.model.data)
			st.lp[i] = st.model.log_prior(xi, nil, st.model.data)
			st.ll[i] = st.model.log_lik(xi, nil, st.model.data)
			if !_finite1(st.lp[i]) ||
			   math.is_nan(st.ll[i]) ||
			   math.is_inf(st.ll[i], 1) {st.bad[c] = true}
		}
	}
}

// Metropolis steps that leave p_β invariant, chunk by chunk
@(private = "file")
_smc_move_body :: proc(data: rawptr, begin, end: int) {
	st := (^_Smc_Run)(data)
	d := st.d
	m := st.model
	w.TEMP_GUARD()
	z := make([]f64, d, context.temp_allocator)
	y := make([]f64, d, context.temp_allocator)
	L, mean := st.L, st.mean
	for c in begin ..< end {
		state := rand.create(st.seeds[c])
		context.random_generator = rand.default_random_generator(&state)
		lo, hi := _smc_chunk(st, c)
		acc := 0
		for i in lo ..< hi {
			xi := st.x[i * d:][:d]
			for _ in 0 ..< st.n_steps {
				for &v in z {v = rand.norm_float64()}
				lq_x, lq_y := 0.0, 0.0
				if st.kernel == .Independent {
					// a multivariate t: z / √(χ²_ν / ν)
					g := math.sqrt(st_.gamma_random(st_.Gamma{0.5 * SMC_T_DF, 2 / SMC_T_DF}))
					for &v in z {v /= g}
				}
				for a in 0 ..< d {
					v := 0.0
					for b in 0 ..= a {v += L[a * d + b] * z[b]}
					y[a] = xi[a] + st.scale * v if st.kernel == .Random_Walk else mean[a] + v
				}
				if st.kernel == .Independent {
					lq_y = _smc_t_log(L, mean, y, d, z)
					lq_x = _smc_t_log(L, mean, xi, d, z)
				}
				lpy := m.log_prior(y, nil, m.data)
				if !_finite1(lpy) {continue}
				lly := m.log_lik(y, nil, m.data)
				if math.is_nan(lly) || math.is_inf(lly, -1) {continue}
				cur := st.lp[i] + st.beta * st.ll[i] if _finite1(st.ll[i]) else math.inf_f64(-1)
				log_a := lpy + st.beta * lly - cur + lq_x - lq_y
				if log_a >= 0 || math.ln(rand.float64()) < log_a {
					copy(xi, y)
					st.lp[i], st.ll[i] = lpy, lly
					st.moved[i] = true
					acc += 1
				}
			}
		}
		st.accepted[c] = acc
	}
}

// one run with the generator gen: the final particles into x (N x dim) and
// their log densities into lp_out; the log evidence and the number of stages
@(private = "file")
_smc_run :: proc(
	model: Smc_Model,
	d: int,
	o: Smc_Options,
	gen: rand.Generator,
	x: []f64,
	lp_out: []f64,
	betas, accs: []f64,
	steps: []int,
) -> (
	ok: bool,
	log_z: f64,
	n_stage: int,
) {
	context.random_generator = gen
	w.TEMP_GUARD()
	ta := context.temp_allocator
	N := o.particles
	tasks := 1 if o.serial else SMC_CHUNKS
	st := _Smc_Run {
		model    = model,
		d        = d,
		n        = N,
		x        = x,
		lp       = make([]f64, N, ta),
		ll       = make([]f64, N, ta),
		seeds    = make([]u64, SMC_CHUNKS, ta),
		accepted = make([]int, SMC_CHUNKS, ta),
		bad      = make([]bool, SMC_CHUNKS, ta),
		moved    = make([]bool, N, ta),
		kernel   = o.kernel,
		mean     = make([]f64, d, ta),
		L        = make([]f64, d * d, ta),
		scale    = 2.38 / math.sqrt(f64(d)),
		n_steps  = 1,
	}
	x2 := make([]f64, N * d, ta)
	lp2 := make([]f64, N, ta)
	ll2 := make([]f64, N, ta)
	lw := make([]f64, N, ta)
	C := make([]f64, d * d, ta)
	x0 := make([]f64, N * d, ta) // the ranks of the positions at the stage's start
	rcol := make([]f64, N, ta)
	ridx := make([]int, N, ta)

	for &s in st.seeds {s = rand.uint64()}
	util.parallel_for(SMC_CHUNKS, &st, _smc_init_body, tasks)
	for b in st.bad {if b {return}}
	any_finite := false
	for v in st.ll {if _finite1(v) {any_finite = true}}
	if !any_finite {return}

	lp, ll, mean, L := st.lp, st.ll, st.mean, st.L
	beta := 0.0
	for beta < 1 {
		if n_stage >= SMC_MAX_STAGES {return}
		// the next β: ESS(Δ) = (Σ w)² / Σ w², w = e^{Δ ll}, decreasing in Δ
		ess :: proc(ll, lw: []f64, delta: f64) -> f64 {
			for v, i in ll {lw[i] = delta * v if _finite1(v) else math.inf_f64(-1)}
			m := _lse(lw)
			s, s2 := 0.0, 0.0
			for v in lw {
				e := math.exp(v - m)
				s += e
				s2 += e * e
			}
			return s * s / s2
		}
		target := o.ess_threshold * f64(N)
		delta := 1 - beta
		if ess(ll, lw, delta) < target {
			lo, hi := 0.0, delta
			for _ in 0 ..< 100 {
				mid := 0.5 * (lo + hi)
				if ess(ll, lw, mid) >= target {lo = mid} else {hi = mid}
				if hi - lo <= 1e-14 * max(beta, 1e-3) {break}
			}
			delta = lo
			if !(delta > 0) {delta = hi}
		}
		new_beta := beta + delta if beta + delta < 1 else 1
		delta = new_beta - beta
		ess(ll, lw, delta) // the incremental log weights into lw
		lse := _lse(lw)
		log_z += lse - math.ln(f64(N))
		// systematic resampling
		u := rand.float64() / f64(N)
		cum := 0.0
		j := 0
		for i in 0 ..< N {
			t := u + f64(i) / f64(N)
			for j < N - 1 && cum + math.exp(lw[j] - lse) < t {
				cum += math.exp(lw[j] - lse)
				j += 1
			}
			copy(x2[i * d:][:d], x[j * d:][:d])
			lp2[i], ll2[i] = lp[j], ll[j]
		}
		copy(x, x2)
		copy(lp, lp2)
		copy(ll, ll2)
		beta = new_beta

		// the particles' mean and covariance, its Cholesky factor (with a
		// growing ridge if it is singular)
		for &v in mean {v = 0}
		for i in 0 ..< N {for k in 0 ..< d {mean[k] += x[i * d + k] / f64(N)}}
		for &v in C {v = 0}
		for i in 0 ..< N {
			for a in 0 ..< d {
				da := x[i * d + a] - mean[a]
				for b in 0 ..= a {C[a * d + b] += da * (x[i * d + b] - mean[b]) / f64(N - 1)}
			}
		}
		for a in 0 ..< d {for b in 0 ..< a {C[b * d + a] = C[a * d + b]}}
		ridge := 0.0
		for a in 0 ..< d {ridge = max(ridge, C[a * d + a])}
		ridge = max(ridge, 1e-300) * 1e-10
		copy(L, C)
		for !la.chol_factor(L, d) {
			// singular (particles on a lower-dimensional set): a growing ridge
			copy(L, C)
			for a in 0 ..< d {L[a * d + a] += ridge}
			ridge *= 10
			if !(ridge < 1e300) {return}
		}

		// the moves, one step of every particle at a time (chunk by chunk),
		// until no coordinate's correlation with the stage's start positions
		// exceeds o.correlation
		st.beta = beta
		_smc_ranks(x, N, d, x0, rcol, ridx)
		for &v in st.moved {v = false}
		accepted, n_steps := 0, 0
		for n_steps < o.max_steps {
			for &s in st.seeds {s = rand.uint64()}
			util.parallel_for(SMC_CHUNKS, &st, _smc_move_body, tasks)
			n_steps += 1
			for a in st.accepted {accepted += a}
			// every resampled copy must have moved (99% of the particles), and
			// the cloud as a whole away from its start
			n_moved := 0
			for v in st.moved {if v {n_moved += 1}}
			if f64(n_moved) >= 0.99 * f64(N) &&
			   _smc_max_corr(x0, x, N, d, rcol, ridx) < o.correlation {break}
		}
		acc := f64(accepted) / f64(N * n_steps)
		betas[n_stage], accs[n_stage], steps[n_stage] = beta, acc, n_steps
		n_stage += 1
		// the random walk's scale towards an acceptance of 0.234
		if o.kernel == .Random_Walk {st.scale *= math.exp(acc - 0.234)}
	}
	for i in 0 ..< N {lp_out[i] = lp[i] + ll[i]}
	return true, log_z, n_stage
}

// the largest |rank correlation| (Spearman's) over the coordinates between
// the particles' positions at the stage's start (their ranks in ra, n x d,
// from _smc_ranks) and now (b, n x d); rb and idx are scratch. A coordinate
// constant at the start counts as 0. Ranks, unlike values, are not moved by
// the few particles that jump far into a tail: the correlation falls only
// when most particles have moved.
@(private = "file")
_smc_max_corr :: proc(ra, b: []f64, n, d: int, rb: []f64, idx: []int) -> f64 {
	worst := 0.0
	m := f64(n + 1) / 2
	for j in 0 ..< d {
		_smc_rank_col(b, n, d, j, rb, idx)
		sab, saa, sbb := 0.0, 0.0, 0.0
		for i in 0 ..< n {
			da, db := ra[i * d + j] - m, rb[i] - m
			sab += da * db
			saa += da * da
			sbb += db * db
		}
		if !(saa > 0) {continue}
		if !(sbb > 0) {return 1}
		worst = max(worst, abs(sab) / math.sqrt(saa * sbb))
	}
	return worst
}

// the ranks (1 .. n, ties averaged) of column j of x (n x d) into r
@(private = "file")
_smc_rank_col :: proc(x: []f64, n, d, j: int, r: []f64, idx: []int) {
	for i in 0 ..< n {idx[i] = i}
	Ctx :: struct {
		x:    []f64,
		d, j: int,
	}
	ctx := Ctx{x, d, j}
	context.user_ptr = &ctx
	slice.sort_by(idx, proc(a, b: int) -> bool {
		c := (^Ctx)(context.user_ptr)
		return c.x[a * c.d + c.j] < c.x[b * c.d + c.j]
	})
	i := 0
	for i < n {
		k := i
		for k + 1 < n && x[idx[k + 1] * d + j] == x[idx[i] * d + j] {k += 1}
		avg := f64(i + k) / 2 + 1
		for q in i ..= k {r[idx[q]] = avg}
		i = k + 1
	}
}

// the ranks of every column of x (n x d) into r (n x d)
@(private = "file")
_smc_ranks :: proc(x: []f64, n, d: int, r: []f64, col: []f64, idx: []int) {
	for j in 0 ..< d {
		_smc_rank_col(x, n, d, j, col, idx)
		for i in 0 ..< n {r[i * d + j] = col[i]}
	}
}

// the degrees of freedom of the independent proposal: heavier tails than a
// normal's, so that particles reach the tails of early, prior-like stages
@(private = "file")
SMC_T_DF :: 5.0

// log t_ν(v; mean, L Lᵀ) up to its constant (which cancels in the
// acceptance ratio), z as scratch
@(private = "file")
_smc_t_log :: proc(L, mean, v: []f64, d: int, z: []f64) -> f64 {
	q := 0.0
	for a in 0 ..< d {
		s := v[a] - mean[a]
		for b in 0 ..< a {s -= L[a * d + b] * z[b]}
		z[a] = s / L[a * d + a]
		q += z[a] * z[a]
	}
	return -0.5 * (SMC_T_DF + f64(d)) * math.log1p(q / SMC_T_DF)
}
