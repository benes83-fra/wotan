package bayes

import w "../core"
import st "../stats"
import "core:math"
import "core:mem"

// Bayesian change points. The series is cut into segments; each segment has
// its own parameter with a conjugate prior, so that the evidence of every
// segment is exact, and a new segment starts at each step with probability
// `hazard` (geometric segment lengths). bocpd is the online detector of
// Adams and MacKay (2007): after each observation, the distribution of the
// current run length. bayes_changepoints is the exact offline posterior of
// Fearnhead (2006) under the same prior: the probability of a change at
// every position, the number of changes, the most probable segmentation and
// the segment parameter over time. Both cost O(n²).

Cp_Family :: enum {
	Normal, // N(μ, σ²) with both unknown: normal-inverse-gamma prior
	Poisson, // counts with a gamma prior on the rate
	Bernoulli, // 0/1 with a beta prior on the probability
}

// The model of the segments. The prior of the family must be proper.
Cp_Model :: struct {
	family: Cp_Family,
	normal: Normal_Inverse_Gamma, // Normal: kappa, alpha, beta > 0
	rate:   st.Gamma, // Poisson: shape, scale > 0
	prob:   st.Beta, // Bernoulli: a, b > 0
	hazard: f64, // the probability that a new segment starts at a step, in (0, 1)
}

// The posterior of one segment after k observations: Normal (mu, kappa,
// alpha, beta); Poisson shape alpha, rate beta; Bernoulli alpha, beta
@(private = "file")
_Seg :: struct {
	mu, kappa, alpha, beta: f64,
}

@(private = "file")
_cp_ok :: proc(m: Cp_Model, y: []f64) -> bool {
	if !(m.hazard > 0 && m.hazard < 1) || len(y) < 1 {return false}
	switch m.family {
	case .Normal:
		p := m.normal
		if !(p.kappa > 0 && p.alpha > 0 && p.beta > 0) || !_finite1(p.mu) {return false}
		if !_finite1(p.kappa) || !_finite1(p.alpha) || !_finite1(p.beta) {return false}
		for v in y {if !_finite1(v) {return false}}
	case .Poisson:
		if !(m.rate.shape > 0 && m.rate.scale > 0) {return false}
		if !_finite1(m.rate.shape) || !_finite1(m.rate.scale) {return false}
		for v in y {if !(v >= 0) || !_finite1(v) || v != math.floor(v) {return false}}
	case .Bernoulli:
		if !(m.prob.a > 0 && m.prob.b > 0) ||
		   !_finite1(m.prob.a) ||
		   !_finite1(m.prob.b) {return false}
		for v in y {if v != 0 && v != 1 {return false}}
	}
	return true
}

@(private = "file")
_seg_prior :: proc(m: ^Cp_Model) -> _Seg {
	switch m.family {
	case .Normal:
		return {m.normal.mu, m.normal.kappa, m.normal.alpha, m.normal.beta}
	case .Poisson:
		return {0, 0, m.rate.shape, 1 / m.rate.scale}
	case .Bernoulli:
		return {0, 0, m.prob.a, m.prob.b}
	}
	return {}
}

// log p(y | the segment so far): Student t, negative binomial or Bernoulli
@(private = "file")
_seg_log_pred :: proc(m: ^Cp_Model, s: _Seg, y: f64) -> f64 {
	switch m.family {
	case .Normal:
		nu := 2 * s.alpha
		s2 := s.beta * (s.kappa + 1) / (s.alpha * s.kappa)
		d := y - s.mu
		return(
			st.log_gamma(s.alpha + 0.5) -
			st.log_gamma(s.alpha) -
			0.5 * math.ln(nu * math.PI * s2) -
			(s.alpha + 0.5) * math.log1p(d * d / (nu * s2)) \
		)
	case .Poisson:
		a, b := s.alpha, s.beta
		return(
			st.log_gamma(a + y) -
			st.log_gamma(a) -
			st.log_gamma(y + 1) +
			a * math.ln(b / (b + 1)) -
			y * math.log1p(b) \
		)
	case .Bernoulli:
		return math.ln((s.alpha if y == 1 else s.beta) / (s.alpha + s.beta))
	}
	return math.nan_f64()
}

@(private = "file")
_seg_add :: proc(m: ^Cp_Model, s: ^_Seg, y: f64) {
	switch m.family {
	case .Normal:
		k1 := s.kappa + 1
		d := y - s.mu
		s.beta += s.kappa * d * d / (2 * k1)
		s.mu += d / k1
		s.kappa = k1
		s.alpha += 0.5
	case .Poisson:
		s.alpha += y
		s.beta += 1
	case .Bernoulli:
		if y == 1 {s.alpha += 1} else {s.beta += 1}
	}
}

// the posterior mean and variance of the segment parameter (μ, the rate or
// the probability); the variance is +Inf for a Normal segment with alpha <= 1
@(private = "file")
_seg_moments :: proc(m: ^Cp_Model, s: _Seg) -> (mean, variance: f64) {
	switch m.family {
	case .Normal:
		if s.alpha <= 1 {return s.mu, math.INF_F64}
		return s.mu, s.beta / ((s.alpha - 1) * s.kappa)
	case .Poisson:
		return s.alpha / s.beta, s.alpha / (s.beta * s.beta)
	case .Bernoulli:
		ab := s.alpha + s.beta
		return s.alpha / ab, s.alpha * s.beta / (ab * ab * (ab + 1))
	}
	return math.nan_f64(), math.nan_f64()
}

// the mean and variance of the next observation given the segment
@(private = "file")
_seg_predictive :: proc(m: ^Cp_Model, s: _Seg) -> (mean, variance: f64) {
	switch m.family {
	case .Normal:
		if s.alpha <= 1 {return s.mu, math.INF_F64}
		return s.mu, s.beta * (s.kappa + 1) / (s.kappa * (s.alpha - 1))
	case .Poisson:
		r := s.alpha / s.beta
		return r, r + s.alpha / (s.beta * s.beta)
	case .Bernoulli:
		p := s.alpha / (s.alpha + s.beta)
		return p, p * (1 - p)
	}
	return math.nan_f64(), math.nan_f64()
}

@(private = "file")
_lae :: #force_inline proc(a, b: f64) -> f64 {
	if a == math.NEG_INF_F64 {return b}
	if b == math.NEG_INF_F64 {return a}
	if a > b {return a + math.log1p(math.exp(b - a))}
	return b + math.log1p(math.exp(a - b))
}

// ---------------------------------------------------------------------------
// online: Bayesian online change point detection

Bocpd_Options :: struct {
	max_run:          int, // keep at most this many run lengths, dropping the longest (an approximation); 0 = all (exact)
	keep_run_lengths: bool, // keep the whole run length distribution at every step (O(n²) memory)
}

// R_t is the length of the segment that holds y_t, counted up to and
// including y_t (R_t = 1: y_t starts a new segment). Free with
// bocpd_destroy.
Bocpd_Result :: struct {
	n:              int,
	p_new:          []f64, // P(R_t = 1 | y_0..y_t); 1 at t = 0
	map_run:        []int, // the most probable R_t given y_0..y_t
	mean_run:       []f64, // E[R_t | y_0..y_t]
	log_predictive: []f64, // log p(y_t | y_0..y_{t-1})
	forecast_mean:  []f64, // E[y_{t+1} | y_0..y_t]
	forecast_sd:    []f64, // its sd (+Inf when the Normal predictive has no variance)
	log_evidence:   f64, // log p(y_0..y_{n-1}) = Σ log_predictive
	run_lengths:    []f64, // keep_run_lengths: the rows of bocpd_run_lengths
	offsets:        []int, // n + 1 row offsets into run_lengths
	allocator:      mem.Allocator,
}

bocpd_destroy :: proc(r: ^Bocpd_Result) {
	a := r.allocator
	delete(r.p_new, a)
	delete(r.map_run, a)
	delete(r.mean_run, a)
	delete(r.log_predictive, a)
	delete(r.forecast_mean, a)
	delete(r.forecast_sd, a)
	delete(r.run_lengths, a)
	delete(r.offsets, a)
	r^ = {}
}

// P(R_t = r | y_0..y_t) for r = 1 .. len (a view; nil unless the run lengths
// were kept)
bocpd_run_lengths :: proc(r: ^Bocpd_Result, t: int) -> []f64 {
	if r.run_lengths == nil || t < 0 || t >= r.n {return nil}
	return r.run_lengths[r.offsets[t]:r.offsets[t + 1]]
}

// The run length distribution after every observation of y under model.
// ok = false for invalid input: an improper prior, a hazard outside (0, 1),
// counts that are not nonnegative integers (Poisson), values other than 0
// and 1 (Bernoulli), non-finite values, or max_run < 0.
bocpd :: proc(
	y: []f64,
	model: Cp_Model,
	options := Bocpd_Options{},
	allocator := context.allocator,
) -> (
	res: Bocpd_Result,
	ok: bool,
) {
	if !_cp_ok(model, y) || options.max_run < 0 {return}
	model := model
	m := &model
	n := len(y)
	max_run := options.max_run if options.max_run > 0 else n
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	res = {
		n              = n,
		p_new          = make([]f64, n, allocator),
		map_run        = make([]int, n, allocator),
		mean_run       = make([]f64, n, allocator),
		log_predictive = make([]f64, n, allocator),
		forecast_mean  = make([]f64, n, allocator),
		forecast_sd    = make([]f64, n, allocator),
		allocator      = allocator,
	}
	if options.keep_run_lengths {
		res.offsets = make([]int, n + 1, allocator)
		total := 0
		for t in 0 ..< n {
			res.offsets[t] = total
			total += min(t + 1, max_run)
		}
		res.offsets[n] = total
		res.run_lengths = make([]f64, total, allocator)
	}
	ta := context.temp_allocator
	// run length r = i + 1 at index i
	segs := make([]_Seg, max_run + 1, ta)
	lp := make([]f64, max_run + 1, ta) // log P(R_{t-1} = i + 1 | y_0..y_{t-1})
	nlp := make([]f64, max_run + 1, ta)
	prior := _seg_prior(m)
	lh, l1h := math.ln(model.hazard), math.log1p(-model.hazard)
	runs := 0
	for t in 0 ..< n {
		yt := y[t]
		p0 := _seg_log_pred(m, prior, yt)
		total := math.NEG_INF_F64
		if runs == 0 {
			nlp[0] = p0
			total = p0
		} else {
			// a new segment: all mass times H; a continued run: (1 - H) p(y | run)
			nlp[0] = lh + p0
			for i in 0 ..< runs {
				nlp[i + 1] = lp[i] + l1h + _seg_log_pred(m, segs[i], yt)
			}
			for i in 0 ..= runs {total = _lae(total, nlp[i])}
		}
		res.log_predictive[t] = total
		// shift the runs up by one and start a new segment at the front
		k := min(runs + 1, max_run)
		for i := k - 1; i >= 1; i -= 1 {segs[i] = segs[i - 1]}
		segs[0] = prior
		for i in 0 ..< k {_seg_add(m, &segs[i], yt)}
		norm := total
		if k < runs + 1 {
			// drop the longest run and renormalize
			norm = math.NEG_INF_F64
			for i in 0 ..< k {norm = _lae(norm, nlp[i])}
		}
		best, mean := 0, 0.0
		fm, fm2 := 0.0, 0.0
		pm, pv := _seg_predictive(m, prior)
		fm += model.hazard * pm
		fm2 += model.hazard * (pv + pm * pm)
		for i in 0 ..< k {
			lp[i] = nlp[i] - norm
			p := math.exp(lp[i])
			if lp[i] > lp[best] {best = i}
			mean += p * f64(i + 1)
			sm, sv := _seg_predictive(m, segs[i])
			fm += (1 - model.hazard) * p * sm
			fm2 += (1 - model.hazard) * p * (sv + sm * sm)
			if res.run_lengths != nil {res.run_lengths[res.offsets[t] + i] = p}
		}
		runs = k
		res.p_new[t] = math.exp(lp[0])
		res.map_run[t] = best + 1
		res.mean_run[t] = mean
		res.forecast_mean[t] = fm
		res.forecast_sd[t] =
			math.sqrt(max(fm2 - fm * fm, 0)) if !math.is_inf(fm2) else math.INF_F64
	}
	for v in res.log_predictive {res.log_evidence += v}
	return res, true
}

// ---------------------------------------------------------------------------
// offline: the exact posterior of the segmentation

Changepoint_Options :: struct {
	max_count: int, // the distribution of the number of changes for 0 .. max_count; 0 = 10, -1 = skip (saves a pass)
}

// The posterior of the segmentation. Free with bayes_changepoints_destroy.
Bayes_Changepoints :: struct {
	n:              int,
	log_evidence:   f64, // log p(y) under the model (equal to bocpd's)
	prob:           []f64, // P(a segment starts at t | y); 1 at t = 0
	expected_count: f64, // E[number of changes | y] = Σ_{t >= 1} prob[t]
	count:          []f64, // P(number of changes = k | y), k = 0 .. max_count (nil when skipped)
	map_changes:    []int, // the starts (>= 1) of the segments of the most probable segmentation
	mean:           []f64, // E[θ_t | y]: the segment's μ (Normal), rate (Poisson) or probability (Bernoulli) at t
	sd:             []f64, // its posterior sd (+Inf when a Normal segment's μ has no variance)
	allocator:      mem.Allocator,
}

bayes_changepoints_destroy :: proc(c: ^Bayes_Changepoints) {
	a := c.allocator
	delete(c.prob, a)
	delete(c.count, a)
	delete(c.map_changes, a)
	delete(c.mean, a)
	delete(c.sd, a)
	c^ = {}
}

// The exact posterior of the change points of y under model (Fearnhead 2006).
// ok = false for invalid input (as bocpd) or max_count < -1.
bayes_changepoints :: proc(
	y: []f64,
	model: Cp_Model,
	options := Changepoint_Options{},
	allocator := context.allocator,
) -> (
	res: Bayes_Changepoints,
	ok: bool,
) {
	if !_cp_ok(model, y) || options.max_count < -1 {return}
	model := model
	m := &model
	n := len(y)
	K := options.max_count if options.max_count != 0 else 10
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	lh, l1h := math.ln(model.hazard), math.log1p(-model.hazard)
	prior := _seg_prior(m)

	// Q(t) = p(y_t..y_{n-1} | a segment starts at t)
	lq := make([]f64, n + 1, ta)
	lq[n] = 0
	for t := n - 1; t >= 0; t -= 1 {
		seg := prior
		lp := 0.0
		acc := math.NEG_INF_F64
		for s in t ..< n {
			lp += _seg_log_pred(m, seg, y[s])
			_seg_add(m, &seg, y[s])
			term := lp + f64(s - t) * l1h
			term += lh + lq[s + 1] if s < n - 1 else 0
			acc = _lae(acc, term)
		}
		lq[t] = acc
	}
	lz := lq[0]

	// F(t) = p(y_0..y_{t-1}, a segment starts at t); segment probabilities
	// for the parameter profile; the best segmentation
	lf := make([]f64, n + 1, ta)
	for &v in lf {v = math.NEG_INF_F64}
	lf[0] = 0
	best := make([]f64, n + 1, ta)
	from := make([]int, n + 1, ta)
	for &v in best {v = math.NEG_INF_F64}
	best[0] = 0
	// difference arrays of E[θ - c] and E[(θ - c)²], centred at the prior
	// mean c to keep the variance's digits
	dm := make([]f64, n + 1, ta)
	dm2 := make([]f64, n + 1, ta)
	c, _ := _seg_moments(m, prior)
	for u in 0 ..< n {
		seg := prior
		lp := 0.0
		for s in u ..< n {
			lp += _seg_log_pred(m, seg, y[s])
			_seg_add(m, &seg, y[s])
			wgt := f64(s - u) * l1h
			last := s == n - 1
			if !last {
				lf[s + 1] = _lae(lf[s + 1], lf[u] + lp + wgt + lh)
				if b := best[u] + lp + wgt + lh; b > best[s + 1] {best[s + 1], from[s + 1] = b, u}
			} else if b := best[u] + lp + wgt; b > best[n] {best[n], from[n] = b, u}
			lpi := lf[u] + lp + wgt + (lh + lq[s + 1] if !last else 0) - lz
			if lpi > -745 {
				pi := math.exp(lpi)
				mu, v := _seg_moments(m, seg)
				mu -= c
				dm[u] += pi * mu
				dm[s + 1] -= pi * mu
				dm2[u] += pi * (v + mu * mu)
				dm2[s + 1] -= pi * (v + mu * mu)
			}
		}
	}
	res = {
		n            = n,
		log_evidence = lz,
		prob         = make([]f64, n, allocator),
		mean         = make([]f64, n, allocator),
		sd           = make([]f64, n, allocator),
		allocator    = allocator,
	}
	res.prob[0] = 1
	for t in 1 ..< n {
		res.prob[t] = math.exp(lf[t] + lq[t] - lz)
		res.expected_count += res.prob[t]
	}
	cm, cm2 := 0.0, 0.0
	for t in 0 ..< n {
		cm += dm[t]
		cm2 += dm2[t]
		res.mean[t] = c + cm
		res.sd[t] = math.sqrt(max(cm2 - cm * cm, 0)) if !math.is_inf(cm2) else math.INF_F64
	}
	// the best segmentation, backwards from the end
	starts := make([dynamic]int, 0, 16, ta)
	for e := from[n]; e > 0; e = from[e] {append(&starts, e)}
	res.map_changes = make([]int, len(starts), allocator)
	for v, i in starts {res.map_changes[len(starts) - 1 - i] = v}

	if K > 0 {
		// fk[u]: the distribution of the number of changes before u, given a
		// segment starts at u and y_0..y_{u-1}
		fk := make([]f64, (n + 1) * (K + 1), ta)
		fk[0] = 1
		res.count = make([]f64, K + 1, allocator)
		for u in 0 ..< n {
			seg := prior
			lp := 0.0
			src := fk[u * (K + 1):][:K + 1]
			for s in u ..< n {
				lp += _seg_log_pred(m, seg, y[s])
				_seg_add(m, &seg, y[s])
				wgt := f64(s - u) * l1h
				if s < n - 1 {
					lr := lf[u] + lp + wgt + lh - lf[s + 1]
					if lr < -745 {continue}
					rho := math.exp(lr)
					dst := fk[(s + 1) * (K + 1):][:K + 1]
					for k in 0 ..< K {dst[k + 1] += rho * src[k]}
				} else {
					lr := lf[u] + lp + wgt - lz
					if lr < -745 {continue}
					rho := math.exp(lr)
					for k in 0 ..= K {res.count[k] += rho * src[k]}
				}
			}
		}
	}
	return res, true
}
