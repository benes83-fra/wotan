package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "../util"
import "core:math"
import "core:math/bits"
import "core:math/rand"
import "core:slice"

// Bayesian model averaging for linear regression: every subset of the p
// predictors is a model (each with an intercept), with the g-prior of
// regression_bf on its coefficients and a prior on which predictors are
// in. The posterior probability of a model is proportional to its prior
// times its Bayes factor against the intercept-only model. Averaging over
// models gives each predictor's posterior inclusion probability and the
// posterior mean and covariance of the coefficients, with a coefficient set
// to zero in the models that leave it out.
//
// Up to 20 predictors (by default) every model is enumerated. Beyond, MC3
// (Madigan and York 1995) walks the model space, adding, dropping or
// swapping one predictor at a time, and the averages use the visited models
// with their exact Bayes factors, renormalized.
//
// The averages are exact for each model: given g, the posterior of β is
// normal around s β̂ with s = g/(1 + g) the shrinkage factor, and the
// moments over g are one-dimensional integrals.

// The prior on the predictors that are in
Model_Prior_Kind :: enum {
	Beta_Binomial, // the number of predictors in is beta-binomial(p, a, b), every model of a size equally likely
	Uniform, // every model equally likely
	Bernoulli, // each predictor in with probability p, independently
}

Model_Prior :: struct {
	kind: Model_Prior_Kind,
	a, b: f64, // beta-binomial parameters
	p:    f64, // Bernoulli inclusion probability
}

// The beta-binomial(1, 1) prior: every model size equally likely (Scott and
// Berger 2010), which guards against including predictors because there
// are many of them
BETA_BINOMIAL :: Model_Prior {
	kind = .Beta_Binomial,
	a    = 1,
	b    = 1,
}
UNIFORM_MODELS :: Model_Prior {
	kind = .Uniform,
}

Bma_Method :: enum {
	Auto, // enumerate up to 20 predictors, MC3 beyond
	Enumerate, // all 2^p models (p ≤ 22)
	Mc3, // Markov chain over the models
}

Bma_Options :: struct {
	method:     Bma_Method,
	iterations: int, // MC3 steps (0 = 20 000)
	top:        int, // models listed in the result (0 = 100, -1 = every model with a Bayes factor)
}

// One model of the average
Bma_Model :: struct {
	include:     u64, // bit j set when predictor j is in
	size:        int, // predictors in
	r2:          f64,
	log_bf:      f64, // against the intercept-only model
	log_prior:   f64, // the model's prior probability, log
	probability: f64, // posterior probability
	shrinkage:   f64, // E[g/(1 + g) | y]: the posterior mean of β is this times least squares
}

// The model-averaged posterior. The slices are owned; free with
// bma_destroy.
Bma_Result :: struct {
	n, p:         int,
	models:       []Bma_Model, // the most probable models, in decreasing probability
	inclusion:    []f64, // P(β_j ≠ 0 | y)
	mean:         []f64, // E[β_j | y] (zero in the models without j)
	sd:           []f64, // sd(β_j | y)
	covariance:   []f64, // Cov(β | y), p x p
	intercept:    f64, // E and sd of the intercept for the uncentred predictors
	intercept_sd: f64,
	sigma2:       f64, // E[σ² | y]
	x_mean:       []f64, // the predictors' means, for bma_predict
	y_mean:       f64,
	visited:      int, // models with a Bayes factor computed (2^p when enumerated)
	enumerated:   bool,
}

bma_destroy :: proc(r: ^Bma_Result, allocator := context.allocator) {
	delete(r.models, allocator)
	delete(r.inclusion, allocator)
	delete(r.mean, allocator)
	delete(r.sd, allocator)
	delete(r.covariance, allocator)
	delete(r.x_mean, allocator)
	r^ = {}
}

// The median probability model (Barbieri and Berger 2004): the predictors
// with inclusion probability above 1/2. It predicts best under squared
// error when the predictors are orthogonal.
bma_median_model :: proc(r: Bma_Result) -> (include: u64) {
	for v, j in r.inclusion {if v > 0.5 {include |= 1 << uint(j)}}
	return include
}

// The model-averaged prediction for a new observation with predictors
// x_new (p values): its posterior mean and standard deviation, including
// the noise σ. The predictive distribution is a mixture of t distributions,
// not a t; mean and sd are exact.
bma_predict :: proc(r: Bma_Result, x_new: []f64) -> (mean, sd: f64) {
	p := r.p
	assert(len(x_new) == p, "bma_predict: x_new needs one value per predictor")
	mean = r.y_mean
	v := r.sigma2 * (1 + 1 / f64(r.n))
	for i in 0 ..< p {
		ci := x_new[i] - r.x_mean[i]
		mean += ci * r.mean[i]
		for j in 0 ..< p {v += ci * r.covariance[i * p + j] * (x_new[j] - r.x_mean[j])}
	}
	return mean, math.sqrt(max(v, 0))
}

// Model averaging over the predictors in the n x p row-major x (without the
// intercept column) for y (n = len(y)). The g-prior and the model prior are
// as in regression_bf; the defaults are Zellner-Siow with BayesFactor's
// scale √2/4 and the beta-binomial(1, 1) model prior (R's BAS uses r = 1,
// "ZS-null"). Models with predictors that are collinear (one predictor's R²
// on the others above 1 - 1e-10) or with n ≤ size + 1 get probability zero.
// MC3 draws from context.random_generator: a seeded generator repeats the
// result. ok = false for p outside 1 .. 64 (22 to enumerate), n < 4, sizes
// that do not match, values not finite, a constant y or predictor, or a
// prior parameter out of range (Bernoulli p outside (0, 1), beta-binomial
// a, b ≤ 0).
regression_bma :: proc(
	x: []f64,
	y: []f64,
	p: int,
	prior := ZELLNER_SIOW,
	model_prior := BETA_BINOMIAL,
	options := Bma_Options{},
	allocator := context.allocator,
) -> (
	res: Bma_Result,
	ok: bool,
) {
	n := len(y)
	if p < 1 || p > 64 || n < 4 || len(x) != n * p || !_g_prior_ok(prior) {return}
	switch model_prior.kind {
	case .Uniform:
	case .Bernoulli:
		if !(model_prior.p > 0 && model_prior.p < 1) {return}
	case .Beta_Binomial:
		if !(model_prior.a > 0) || !(model_prior.b > 0) {return}
		if math.is_inf(model_prior.a) || math.is_inf(model_prior.b) {return}
	}
	method := options.method
	if method == .Auto {method = .Enumerate if p <= 20 else .Mc3}
	if method == .Enumerate && p > 22 {return}
	iterations := options.iterations if options.iterations > 0 else 20_000
	top := options.top if options.top != 0 else 100

	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	b := _Bma {
		n      = n,
		p      = p,
		prior  = prior,
		mprior = model_prior,
	}
	// standardized predictors: correlation matrix and Zᵀ(y - ȳ)
	xm := make([]f64, p, context.temp_allocator)
	b.dsd = make([]f64, p, context.temp_allocator)
	b.corr = make([]f64, p * p, context.temp_allocator)
	b.zy = make([]f64, p, context.temp_allocator)
	ym, sst, oky := _mean_ss(y)
	if !oky || !(sst > 0) {return}
	b.sst = sst
	for j in 0 ..< p {
		s := 0.0
		for i in 0 ..< n {
			v := x[i * p + j]
			if math.is_nan(v) || math.is_inf(v) {return}
			s += v
		}
		xm[j] = s / f64(n)
	}
	xc := make([]f64, n * p, context.temp_allocator)
	for i in 0 ..< n {for j in 0 ..< p {xc[i * p + j] = x[i * p + j] - xm[j]}}
	for j in 0 ..< p {
		s := 0.0
		for i in 0 ..< n {s += xc[i * p + j] * xc[i * p + j]}
		if !(s > 0) {return}
		b.dsd[j] = math.sqrt(s)
	}
	for i in 0 ..< n {for j in 0 ..< p {xc[i * p + j] /= b.dsd[j]}}
	for j in 0 ..< p {
		for l in 0 ..= j {
			s := 0.0
			for i in 0 ..< n {s += xc[i * p + j] * xc[i * p + l]}
			b.corr[j * p + l] = s
			b.corr[l * p + j] = s
		}
		b.corr[j * p + j] = 1
		s := 0.0
		for i in 0 ..< n {s += xc[i * p + j] * (y[i] - ym)}
		b.zy[j] = s
	}

	// the models and their Bayes factors
	recs: []_Bma_Rec
	if method == .Enumerate {
		recs = make([]_Bma_Rec, 1 << uint(p), context.temp_allocator)
		_bma_parallel(&b, recs, .Evaluate)
	} else {
		recs = _bma_mc3(&b, iterations)
	}

	// normalize; moments of the models within e^-50 of the best
	lmax := math.NEG_INF_F64
	for r in recs {lmax = max(lmax, r.lbf + r.lprior)}
	tot := 0.0
	for r in recs {tot += math.exp(r.lbf + r.lprior - lmax)}
	b.lse = lmax + math.ln(tot)
	b.lcut = lmax - 50
	b.mean = make([]f64, p, context.temp_allocator)
	b.m2 = make([]f64, p * p, context.temp_allocator)
	b.inclusion = make([]f64, p, context.temp_allocator)
	_bma_parallel(&b, recs, .Moments)
	_bma_parallel(&b, recs, .Covariance)

	res.n, res.p = n, p
	res.enumerated = method == .Enumerate
	res.visited = len(recs)
	res.inclusion = make([]f64, p, allocator)
	res.mean = make([]f64, p, allocator)
	res.sd = make([]f64, p, allocator)
	res.covariance = make([]f64, p * p, allocator)
	res.x_mean = make([]f64, p, allocator)
	copy(res.inclusion, b.inclusion)
	copy(res.mean, b.mean)
	copy(res.covariance, b.m2)
	copy(res.x_mean, xm)
	for j in 0 ..< p {
		res.inclusion[j] = min(res.inclusion[j], 1)
		res.sd[j] = math.sqrt(max(res.covariance[j * p + j], 0))
	}
	res.sigma2 = b.sigma2
	res.y_mean = ym
	res.intercept = ym
	iv := b.sigma2 / f64(n)
	for i in 0 ..< p {
		res.intercept -= xm[i] * res.mean[i]
		for j in 0 ..< p {iv += xm[i] * res.covariance[i * p + j] * xm[j]}
	}
	res.intercept_sd = math.sqrt(max(iv, 0))

	// the most probable models
	Key :: struct {
		lp:   f64,
		mask: u64,
		i:    int,
	}
	keys := make([dynamic]Key, 0, len(recs), context.temp_allocator)
	for r, i in recs {if !math.is_inf(r.lbf, -1) {append(&keys, Key{r.lbf + r.lprior, r.mask, i})}}
	slice.sort_by(keys[:], proc(a, b: Key) -> bool {
		if a.lp != b.lp {return a.lp > b.lp}
		return a.mask < b.mask
	})
	nt := len(keys) if top < 0 else min(top, len(keys))
	res.models = make([]Bma_Model, nt, allocator)
	for t in 0 ..< nt {
		r := &recs[keys[t].i]
		k := int(bits.count_ones(r.mask))
		es := r.es
		if k > 0 && !r.has_moments {
			rg, _ := _reg_init(r.r2, n, k, prior)
			es, _ = _reg_shrinkage(&rg, r.lbf)
		}
		res.models[t] = Bma_Model {
			include     = r.mask,
			size        = k,
			r2          = r.r2,
			log_bf      = r.lbf,
			log_prior   = r.lprior,
			probability = math.exp(r.lbf + r.lprior - b.lse),
			shrinkage   = es if k > 0 else 0,
		}
	}
	return res, true
}

@(private = "file")
_Bma :: struct {
	n, p:      int,
	corr:      []f64, // p x p correlation matrix of the predictors
	zy:        []f64, // Zᵀ(y - ȳ), Z the standardized predictors
	dsd:       []f64, // the predictors' centred root sums of squares
	sst:       f64,
	prior:     G_Prior,
	mprior:    Model_Prior,
	lse, lcut: f64, // log normalizer, log posterior cut-off for the moments
	// the averages
	mean, m2:  []f64,
	inclusion: []f64,
	sigma2:    f64,
}

@(private = "file")
_Bma_Rec :: struct {
	mask:        u64,
	r2:          f64,
	lbf, lprior: f64, // lbf = -Inf: probability zero
	es, es2:     f64, // E[s], E[s²]
	has_moments: bool,
}

@(private = "file")
_model_log_prior :: proc(mp: Model_Prior, k, p: int) -> f64 {
	switch mp.kind {
	case .Uniform:
		return -f64(p) * math.LN2
	case .Bernoulli:
		return f64(k) * math.ln(mp.p) + f64(p - k) * math.log1p(-mp.p)
	case .Beta_Binomial:
		return st.log_beta(mp.a + f64(k), mp.b + f64(p - k)) - st.log_beta(mp.a, mp.b)
	}
	return math.nan_f64()
}

// the Cholesky factor of the model's correlation matrix in l (k x k) and
// L⁻¹ Z_Mᵀ(y - ȳ) in z; false when the predictors are collinear
@(private = "file")
_bma_factor :: proc(b: ^_Bma, mask: u64, l, z: []f64) -> (k: int, ok: bool) {
	idx: [64]int
	for j in 0 ..< b.p {
		if mask & (1 << uint(j)) != 0 {
			idx[k] = j
			k += 1
		}
	}
	for r in 0 ..< k {
		for c in 0 ..< k {l[r * k + c] = b.corr[idx[r] * b.p + idx[c]]}
		z[r] = b.zy[idx[r]]
	}
	if !la.chol_factor(l[:k * k], k, 1e-10) {return k, false}
	la.lower_solve(l[:k * k], k, z[:k])
	return k, true
}

@(private = "file")
_bma_eval :: proc(b: ^_Bma, mask: u64, l, z: []f64) -> _Bma_Rec {
	k := int(bits.count_ones(mask))
	rec := _Bma_Rec {
		mask   = mask,
		lprior = _model_log_prior(b.mprior, k, b.p),
		lbf    = math.NEG_INF_F64,
	}
	if k == 0 {
		rec.lbf = 0
		return rec
	}
	if k + 1 >= b.n {return rec}
	_, ok := _bma_factor(b, mask, l, z)
	if !ok {return rec}
	s := 0.0
	for v in z[:k] {s += v * v}
	r2 := s / b.sst
	rg, rok := _reg_init(r2, b.n, k, b.prior)
	if !rok {return rec}
	rec.r2 = r2
	rec.lbf = _reg_log_bf(&rg)
	return rec
}

@(private = "file")
_Bma_Stage :: enum {
	Evaluate, // the Bayes factor of every mask = index
	Moments, // E[s], E[s²], inclusion, mean, σ²
	Covariance, // Σ w (Cov_M + (μ_M - μ)(μ_M - μ)ᵀ)
}

@(private = "file")
_BMA_CHUNKS :: 64

@(private = "file")
_Bma_Job :: struct {
	b:       ^_Bma,
	recs:    []_Bma_Rec,
	stage:   _Bma_Stage,
	chunks:  int,
	scratch: []f64, // per chunk: l (p²), z (p), inv (p²), beta (p)
	acc:     []f64, // per chunk: mean (p), m2 (p²), inclusion (p), σ² (1)
}

// one task per fixed chunk of the records, with its own scratch and sums
// added up in chunk order afterwards, so the result does not depend on the
// number of threads
@(private = "file")
_bma_parallel :: proc(b: ^_Bma, recs: []_Bma_Rec, stage: _Bma_Stage) {
	p := b.p
	chunks := min(_BMA_CHUNKS, len(recs))
	sw := 2 * p * p + 2 * p
	aw := p * p + 2 * p + 1
	job := _Bma_Job {
		b       = b,
		recs    = recs,
		stage   = stage,
		chunks  = chunks,
		scratch = make([]f64, chunks * sw, context.temp_allocator),
		acc     = make([]f64, chunks * aw, context.temp_allocator),
	}
	body :: proc(data: rawptr, begin, end: int) {
		jb := (^_Bma_Job)(data)
		b := jb.b
		p := b.p
		sw := 2 * p * p + 2 * p
		aw := p * p + 2 * p + 1
		nr := len(jb.recs)
		for c in begin ..< end {
			sc := jb.scratch[c * sw:(c + 1) * sw]
			l, z := sc[:p * p], sc[p * p:p * p + p]
			inv, beta := sc[p * p + p:2 * p * p + p], sc[2 * p * p + p:]
			acc := jb.acc[c * aw:(c + 1) * aw]
			for i in nr * c / jb.chunks ..< nr * (c + 1) / jb.chunks {
				switch jb.stage {
				case .Evaluate:
					jb.recs[i] = _bma_eval(b, u64(i), l, z)
				case .Moments:
					_bma_moments(b, &jb.recs[i], l, z, inv, beta, acc)
				case .Covariance:
					_bma_covariance(b, &jb.recs[i], l, z, inv, beta, acc)
				}
			}
		}
	}
	util.parallel_for(chunks, &job, body, chunks)
	if stage == .Evaluate {return}
	for c in 0 ..< chunks {
		acc := job.acc[c * aw:(c + 1) * aw]
		if stage == .Moments {
			for j in 0 ..< p {
				b.mean[j] += acc[j]
				b.inclusion[j] += acc[p + p * p + j]
			}
			b.sigma2 += acc[aw - 1]
		} else {
			for j in 0 ..< p * p {b.m2[j] += acc[p + j]}
		}
	}
}

// β̂ (in beta, original scale) and (XᵀX)⁻¹ of the model (in inv, k x k)
@(private = "file")
_bma_ls :: proc(b: ^_Bma, mask: u64, l, z, inv, beta: []f64) -> (k: int, idx: [64]int) {
	for j in 0 ..< b.p {
		if mask & (1 << uint(j)) != 0 {
			idx[k] = j
			k += 1
		}
	}
	_bma_factor(b, mask, l, z)
	lk := l[:k * k]
	copy(beta[:k], z[:k])
	la.lower_t_solve(lk, k, beta[:k])
	for r in 0 ..< k {beta[r] /= b.dsd[idx[r]]}
	// C⁻¹ = L⁻ᵀ L⁻¹ column by column, scaled by the root sums of squares
	for c in 0 ..< k {
		col := z[:k]
		for &v in col {v = 0}
		col[c] = 1
		la.lower_solve(lk, k, col)
		la.lower_t_solve(lk, k, col)
		for r in 0 ..< k {inv[r * k + c] = col[r] / (b.dsd[idx[r]] * b.dsd[idx[c]])}
	}
	return k, idx
}

@(private = "file")
_bma_weight :: proc(b: ^_Bma, rec: ^_Bma_Rec) -> (wt: f64, use: bool) {
	lp := rec.lbf + rec.lprior
	if !(lp >= b.lcut) {return 0, false}
	return math.exp(lp - b.lse), true
}

@(private = "file")
_bma_moments :: proc(b: ^_Bma, rec: ^_Bma_Rec, l, z, inv, beta, acc: []f64) {
	wt, use := _bma_weight(b, rec)
	if !use {return}
	p := b.p
	df := f64(b.n - 3)
	if rec.mask == 0 {
		acc[len(acc) - 1] += wt * b.sst / df
		return
	}
	k, idx := _bma_ls(b, rec.mask, l, z, inv, beta)
	rg, _ := _reg_init(rec.r2, b.n, k, b.prior)
	rec.es, rec.es2 = _reg_shrinkage(&rg, rec.lbf)
	rec.has_moments = true
	for r in 0 ..< k {
		acc[idx[r]] += wt * rec.es * beta[r]
		acc[p + p * p + idx[r]] += wt
	}
	acc[len(acc) - 1] += wt * b.sst * (1 - rec.r2 * rec.es) / df
}

// Cov(β | M, y) = SST (E[s] - R² E[s²])/(n - 3) (XᵀX)⁻¹ + Var(s) β̂β̂ᵀ, and
// the spread of the model means around the average
@(private = "file")
_bma_covariance :: proc(b: ^_Bma, rec: ^_Bma_Rec, l, z, inv, beta, acc: []f64) {
	wt, use := _bma_weight(b, rec)
	if !use {return}
	p := b.p
	m2 := acc[p:p + p * p]
	k := 0
	idx: [64]int
	if rec.mask != 0 {k, idx = _bma_ls(b, rec.mask, l, z, inv, beta)}
	c1 := b.sst * (rec.es - rec.r2 * rec.es2) / f64(b.n - 3)
	vs := rec.es2 - rec.es * rec.es
	for i in 0 ..< p {
		mi := -b.mean[i]
		for r in 0 ..< k {if idx[r] == i {mi += rec.es * beta[r]}}
		for j in 0 ..< p {
			mj := -b.mean[j]
			for r in 0 ..< k {if idx[r] == j {mj += rec.es * beta[r]}}
			m2[i * p + j] += wt * mi * mj
		}
	}
	for r in 0 ..< k {
		for c in 0 ..< k {
			m2[idx[r] * p + idx[c]] += wt * (c1 * inv[r * k + c] + vs * beta[r] * beta[c])
		}
	}
}

// MC3 from the intercept-only model: with probability 1/2 (when the model
// has predictors both in and out) swap one in for one out, else add or
// drop one; Metropolis-Hastings on prior × Bayes factor. Returns the
// distinct models visited.
@(private = "file")
_bma_mc3 :: proc(b: ^_Bma, iterations: int) -> []_Bma_Rec {
	p := b.p
	seen := make(map[u64]int, 1024, context.temp_allocator)
	recs := make([dynamic]_Bma_Rec, 0, 1024, context.temp_allocator)
	l := make([]f64, p * p, context.temp_allocator)
	z := make([]f64, p, context.temp_allocator)
	visit :: proc(
		b: ^_Bma,
		seen: ^map[u64]int,
		recs: ^[dynamic]_Bma_Rec,
		mask: u64,
		l, z: []f64,
	) -> f64 {
		i, found := seen[mask]
		if !found {
			i = len(recs)
			append(recs, _bma_eval(b, mask, l, z))
			seen[mask] = i
		}
		return recs[i].lbf + recs[i].lprior
	}
	p_flip :: proc(k, p: int) -> f64 {return 0.5 if k > 0 && k < p else 1}
	cur := u64(0)
	cur_lp := visit(b, &seen, &recs, cur, l, z)
	for _ in 0 ..< iterations {
		k := int(bits.count_ones(cur))
		prop := cur
		correction := 0.0
		if p_flip(k, p) < 1 && rand.float64() < 0.5 {
			// swap the i-th predictor in for the j-th out
			i, j := rand.int_max(k), rand.int_max(p - k)
			for v in 0 ..< p {
				bit := u64(1) << uint(v)
				if cur & bit != 0 {
					if i == 0 {prop ~= bit}
					i -= 1
				} else {
					if j == 0 {prop ~= bit}
					j -= 1
				}
			}
		} else {
			prop ~= u64(1) << uint(rand.int_max(p))
			k2 := int(bits.count_ones(prop))
			correction = math.ln(p_flip(k2, p) / p_flip(k, p))
		}
		lp := visit(b, &seen, &recs, prop, l, z)
		if math.is_inf(lp, -1) {continue}
		if math.ln(rand.float64()) < lp - cur_lp + correction {
			cur, cur_lp = prop, lp
		}
	}
	return recs[:]
}
