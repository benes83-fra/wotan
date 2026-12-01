package stats

import w "../core"
import opt "../optimize"
import "core:math"

// Maximum likelihood fits of the distributions to a sample:
//
//     res, ok := stats.fit(x, stats.Weibull)      // or stats.fit_weibull(x)
//     res.dist                                     // the fitted Weibull{shape, scale}
//     res.se                                       // standard errors, by field
//
// Closed forms where the maximum has one (normal, log-normal, exponential,
// uniform, Laplace, Pareto, Poisson, geometric, binomial); otherwise the
// log-likelihood is maximized numerically: L-BFGS from a moment estimate,
// with positive parameters on the log scale, then Newton steps on the
// analytic gradient to full precision. Standard errors come from the observed
// information (the inverse of minus the Hessian of the log-likelihood at the
// maximum, as R's fitdistr and statsmodels); a parameter that sits on the
// edge of the data (the uniform's ends, the Pareto scale) has none (NaN).
//
// ok is false for invalid data: too few values, a non-finite value, values
// outside the support (x <= 0 for the gamma, say), or a sample whose
// likelihood has no finite maximum (all values equal; a negative binomial
// sample with variance at most its mean).

// The result of a maximum likelihood fit. se and cov follow the fields of D
// in order (Weibull: shape, scale; Gen_Extreme: shape, loc, scale); entries
// of fixed parameters (the threshold of Gen_Pareto, the trials of a
// Binomial) and of unused fields are NaN.
Fit_Result :: struct($D: typeid) {
	dist:           D,
	se:             [3]f64, // standard errors of the fields of D
	cov:            [3][3]f64, // their covariance matrix
	log_likelihood: f64,
	aic:            f64, // -2 log L + 2k
	bic:            f64, // -2 log L + k log n
	n:              int, // observations
	k:              int, // estimated parameters
	converged:      bool, // the gradient vanishes and the Hessian is negative definite
}

// fit(x, D): the maximum likelihood fit of distribution type D, for example
// fit(x, Weibull). The binomial needs its number of trials: fit_binomial.
fit :: proc(x: []f64, $D: typeid) -> (Fit_Result(D), bool) {
	when D == Normal {
		return fit_normal(x)
	} else when D == Log_Normal {
		return fit_log_normal(x)
	} else when D == Exponential {
		return fit_exponential(x)
	} else when D == Gamma {
		return fit_gamma(x)
	} else when D == Beta {
		return fit_beta(x)
	} else when D == Uniform {
		return fit_uniform(x)
	} else when D == Laplace {
		return fit_laplace(x)
	} else when D == Logistic {
		return fit_logistic(x)
	} else when D == Cauchy {
		return fit_cauchy(x)
	} else when D == Gumbel {
		return fit_gumbel(x)
	} else when D == Weibull {
		return fit_weibull(x)
	} else when D == Gen_Extreme {
		return fit_gen_extreme(x)
	} else when D == Pareto {
		return fit_pareto(x)
	} else when D == Gen_Pareto {
		return fit_gen_pareto(x)
	} else when D == Poisson {
		return fit_poisson(x)
	} else when D == Geometric {
		return fit_geometric(x)
	} else when D == Negative_Binomial {
		return fit_negative_binomial(x)
	} else {
		#panic("stats.fit: no maximum likelihood fit for this distribution type")
	}
}

// ---------------------------------------------------------------------------
// result helpers

@(private)
_fit_nan3 :: proc() -> (se: [3]f64, cov: [3][3]f64) {
	nan := math.nan_f64()
	for i in 0 ..< 3 {
		se[i] = nan
		for j in 0 ..< 3 {cov[i][j] = nan}
	}
	return
}

// log-likelihood, AIC and BIC of dist on x; se / cov all NaN
@(private)
_fit_finish :: proc(dist: $D, x: []f64, k: int) -> Fit_Result(D) {
	res: Fit_Result(D)
	res.dist = dist
	res.se, res.cov = _fit_nan3()
	s: _Sum
	for v in x {
		when D == Poisson || D == Geometric || D == Negative_Binomial || D == Binomial {
			_sum_add(&s, logpmf(dist, v))
		} else {
			_sum_add(&s, logpdf(dist, v))
		}
	}
	res.log_likelihood = _sum(s)
	res.n = len(x)
	res.k = k
	res.aic = -2 * res.log_likelihood + 2 * f64(k)
	res.bic = -2 * res.log_likelihood + f64(k) * math.ln(f64(len(x)))
	res.converged = true
	return res
}

// standard errors from a diagonal of variances, placed at the given fields
@(private)
_fit_set_var :: proc(res: ^Fit_Result($D), field: int, variance: f64) {
	res.cov[field][field] = variance
	res.se[field] = math.sqrt(variance)
}

@(private)
_fit_check :: proc(x: []f64, min_n: int) -> bool {
	return len(x) >= min_n && _all_finite(x)
}

// the mean by a compensated sum (exact counts give the correctly rounded mean)
@(private)
_fit_mean :: proc(x: []f64) -> f64 {
	s: _Sum
	for v in x {_sum_add(&s, v)}
	return _sum(s) / f64(len(x))
}

@(private)
_all_integers :: proc(x: []f64, lo: f64) -> bool {
	for v in x {if v < lo || v != math.floor(v) {return false}}
	return true
}

// ---------------------------------------------------------------------------
// closed forms

// The normal fit: the sample mean and the standard deviation with divisor n
// (the maximum likelihood estimate; R's fitdistr, scipy's norm.fit). Standard
// errors σ/√n and σ/√(2n).
fit_normal :: proc(x: []f64) -> (res: Fit_Result(Normal), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	m, v := _mean_var(x, 0)
	if !(v > 0) {return {}, false}
	sd := math.sqrt(v)
	n := f64(len(x))
	res = _fit_finish(Normal{m, sd}, x, 2)
	_fit_set_var(&res, 0, v / n)
	_fit_set_var(&res, 1, v / (2 * n))
	res.cov[0][1], res.cov[1][0] = 0, 0
	return res, true
}

// The log-normal fit: the normal fit of log x (x > 0)
fit_log_normal :: proc(x: []f64) -> (res: Fit_Result(Log_Normal), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	w.TEMP_GUARD()
	lx := make([]f64, len(x), context.temp_allocator)
	for v, i in x {
		if !(v > 0) {return {}, false}
		lx[i] = math.ln(v)
	}
	nf, nok := fit_normal(lx)
	if !nok {return {}, false}
	res = _fit_finish(Log_Normal{nf.dist.mu, nf.dist.sigma}, x, 2)
	res.se, res.cov = nf.se, nf.cov
	return res, true
}

// The exponential fit: rate 1 / mean (x >= 0, not all 0); standard error
// rate / √n
fit_exponential :: proc(x: []f64) -> (res: Fit_Result(Exponential), ok: bool) {
	if !_fit_check(x, 1) {return {}, false}
	for v in x {if v < 0 {return {}, false}}
	m := _fit_mean(x)
	if !(m > 0) {return {}, false}
	rate := 1 / m
	res = _fit_finish(Exponential{rate}, x, 1)
	_fit_set_var(&res, 0, rate * rate / f64(len(x)))
	return res, true
}

// The uniform fit: the smallest and largest value. They are on the edge of
// the data, so they have no standard errors.
fit_uniform :: proc(x: []f64) -> (res: Fit_Result(Uniform), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	lo, hi := x[0], x[0]
	for v in x {lo, hi = min(lo, v), max(hi, v)}
	if !(hi > lo) {return {}, false}
	return _fit_finish(Uniform{lo, hi}, x, 2), true
}

// The Laplace fit: the median and the mean absolute deviation from it.
// The log-likelihood has a kink at the median, so the standard errors are
// those of the Fisher information: scale / √n for both.
fit_laplace :: proc(x: []f64) -> (res: Fit_Result(Laplace), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	w.TEMP_GUARD()
	med := _median_sorted(_sorted(x))
	s: _Sum
	for v in x {_sum_add(&s, abs(v - med))}
	b := _sum(s) / f64(len(x))
	if !(b > 0) {return {}, false}
	res = _fit_finish(Laplace{med, b}, x, 2)
	n := f64(len(x))
	_fit_set_var(&res, 0, b * b / n)
	_fit_set_var(&res, 1, b * b / n)
	res.cov[0][1], res.cov[1][0] = 0, 0
	return res, true
}

// The Pareto fit: scale = the smallest value, shape = n / Σ log(x / scale)
// (x > 0). The scale is on the edge of the data (no standard error); the
// shape's is shape / √n.
fit_pareto :: proc(x: []f64) -> (res: Fit_Result(Pareto), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	xm := x[0]
	for v in x {
		if !(v > 0) {return {}, false}
		xm = min(xm, v)
	}
	s: _Sum
	for v in x {_sum_add(&s, _log_ratio(v, xm))}
	if !(_sum(s) > 0) {return {}, false}
	a := f64(len(x)) / _sum(s)
	res = _fit_finish(Pareto{a, xm}, x, 2)
	_fit_set_var(&res, 0, a * a / f64(len(x)))
	return res, true
}

// The Poisson fit: λ = the mean of the counts (integers >= 0); standard
// error √(λ / n)
fit_poisson :: proc(x: []f64) -> (res: Fit_Result(Poisson), ok: bool) {
	if !_fit_check(x, 1) || !_all_integers(x, 0) {return {}, false}
	m := _fit_mean(x)
	res = _fit_finish(Poisson{m}, x, 1)
	_fit_set_var(&res, 0, m / f64(len(x)))
	return res, true
}

// The geometric fit: p = 1 / mean of the trial counts (integers >= 1);
// standard error p √((1 - p) / n)
fit_geometric :: proc(x: []f64) -> (res: Fit_Result(Geometric), ok: bool) {
	if !_fit_check(x, 1) || !_all_integers(x, 1) {return {}, false}
	m := _fit_mean(x)
	p := 1 / m
	res = _fit_finish(Geometric{p}, x, 1)
	_fit_set_var(&res, 0, p * p * (1 - p) / f64(len(x)))
	return res, true
}

// The binomial fit with a known number of `trials`: p = mean / trials
// (counts integers in [0, trials]); standard error √(p (1 - p) / (n trials))
fit_binomial :: proc(x: []f64, trials: int) -> (res: Fit_Result(Binomial), ok: bool) {
	if trials < 1 || !_fit_check(x, 1) || !_all_integers(x, 0) {return {}, false}
	for v in x {if v > f64(trials) {return {}, false}}
	m := _fit_mean(x)
	p := m / f64(trials)
	res = _fit_finish(Binomial{trials, p}, x, 1)
	_fit_set_var(&res, 1, p * (1 - p) / (f64(len(x)) * f64(trials)))
	return res, true
}

// ---------------------------------------------------------------------------
// the numerical maximization

@(private)
_Par :: enum u8 {
	Free,
	Positive, // optimized as log θ
	Unit, // in (0, 1), optimized as logit θ
}

// A log-likelihood in np <= 3 natural parameters θ, with its gradient
@(private)
_Ml :: struct {
	x:     []f64,
	np:    int,
	kind:  [3]_Par,
	typ:   [3]f64, // a typical size of each free parameter (finite-difference steps)
	extra: f64, // a fixed parameter (the Gen_Pareto threshold)
	sums:  [4]f64, // sufficient statistics some models precompute
	ll:    proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64,
}

@(private)
_ml_theta :: proc(m: ^_Ml, u: []f64) -> (th: [3]f64) {
	for i in 0 ..< m.np {
		switch m.kind[i] {
		case .Free:
			th[i] = u[i]
		case .Positive:
			th[i] = math.exp(u[i])
		case .Unit:
			th[i] = 1 / (1 + math.exp(-u[i]))
		}
	}
	return
}

@(private)
_ml_fg :: proc(u, grad: []f64, data: rawptr) -> f64 {
	m := (^_Ml)(data)
	th := _ml_theta(m, u)
	g: [3]f64
	l := m.ll(m, th, &g)
	n := f64(len(m.x))
	for i in 0 ..< m.np {
		d := 1.0
		switch m.kind[i] {
		case .Free:
		case .Positive:
			d = th[i]
		case .Unit:
			d = th[i] * (1 - th[i])
		}
		grad[i] = -g[i] * d / n
	}
	if math.is_nan(l) {return math.inf_f64(1)}
	return -l / n
}

@(private)
_ml_valid :: proc(m: ^_Ml, th: [3]f64) -> bool {
	for i in 0 ..< m.np {
		if math.is_nan(th[i]) || math.is_inf(th[i]) {return false}
		switch m.kind[i] {
		case .Free:
		case .Positive:
			if !(th[i] > 0) {return false}
		case .Unit:
			if !(th[i] > 0 && th[i] < 1) {return false}
		}
	}
	return true
}

// Hessian of the log-likelihood: central differences of the analytic
// gradient at steps h and h/2, Richardson-extrapolated (error O(h^4))
@(private)
_ml_hessian :: proc(m: ^_Ml, th: [3]f64) -> (H: [3][3]f64, ok: bool) {
	for j in 0 ..< m.np {
		// a free parameter (location, shape) steps by its typical size, so a
		// location far from 0 does not get a step beyond the data's spread
		h := 1e-3 * m.typ[j]
		if m.kind[j] == .Positive {h = 1e-3 * th[j]}
		if m.kind[j] == .Unit {h = min(h, 0.25 * th[j], 0.25 * (1 - th[j]))}
		d: [2][3]f64
		for r in 0 ..< 2 {
			hr := h if r == 0 else 0.5 * h
			tp, tm := th, th
			tp[j] += hr
			tm[j] -= hr
			gp, gm: [3]f64
			lp := m.ll(m, tp, &gp)
			lm := m.ll(m, tm, &gm)
			if math.is_inf(lp) || math.is_nan(lp) || math.is_inf(lm) || math.is_nan(lm) {
				return {}, false
			}
			for i in 0 ..< m.np {d[r][i] = (gp[i] - gm[i]) / (2 * hr)}
		}
		for i in 0 ..< m.np {H[i][j] = (4 * d[1][i] - d[0][i]) / 3}
	}
	for i in 0 ..< m.np {
		for j in i + 1 ..< m.np {
			s := 0.5 * (H[i][j] + H[j][i])
			H[i][j], H[j][i] = s, s
		}
	}
	return H, true
}

// inverse of a symmetric positive definite matrix (np <= 3) by Cholesky
@(private)
_spd3_inverse :: proc(A: [3][3]f64, np: int) -> (inv: [3][3]f64, ok: bool) {
	L: [3][3]f64
	for j in 0 ..< np {
		s := A[j][j]
		for k in 0 ..< j {s -= L[j][k] * L[j][k]}
		if !(s > 0) {return {}, false}
		L[j][j] = math.sqrt(s)
		for i in j + 1 ..< np {
			t := A[i][j]
			for k in 0 ..< j {t -= L[i][k] * L[j][k]}
			L[i][j] = t / L[j][j]
		}
	}
	// columns of A^-1 by forward and back substitution
	for c in 0 ..< np {
		y: [3]f64
		for i in 0 ..< np {
			t := 1.0 if i == c else 0.0
			for k in 0 ..< i {t -= L[i][k] * y[k]}
			y[i] = t / L[i][i]
		}
		for i := np - 1; i >= 0; i -= 1 {
			t := y[i]
			for k in i + 1 ..< np {t -= L[k][i] * inv[k][c]}
			inv[i][c] = t / L[i][i]
		}
	}
	return inv, true
}

// Maximizes m.ll from th0: L-BFGS, then Newton. Returns the maximizer, the
// covariance (minus the inverse Hessian), and whether it converged.
@(private)
_ml_maximize :: proc(
	m: ^_Ml,
	th0: [3]f64,
) -> (
	th: [3]f64,
	cov: [3][3]f64,
	cov_ok: bool,
	converged: bool,
) {
	u: [3]f64
	for i in 0 ..< m.np {
		switch m.kind[i] {
		case .Free:
			u[i] = th0[i]
		case .Positive:
			u[i] = math.ln(th0[i])
		case .Unit:
			u[i] = math.ln(th0[i] / (1 - th0[i]))
		}
	}
	w.TEMP_GUARD()
	opt.lbfgs_minimize(
		_ml_fg,
		u[:m.np],
		m,
		max_iter = 500,
		gtol = 1e-10,
		allocator = context.temp_allocator,
	)
	th = _ml_theta(m, u[:m.np])
	if !_ml_valid(m, th) {th = th0}

	// Newton on the analytic gradient
	for _ in 0 ..< 50 {
		g: [3]f64
		l0 := m.ll(m, th, &g)
		H, hok := _ml_hessian(m, th)
		if !hok {break}
		N: [3][3]f64
		for i in 0 ..< m.np {for j in 0 ..< m.np {N[i][j] = -H[i][j]}}
		Ninv, nok := _spd3_inverse(N, m.np)
		if !nok {break}
		delta: [3]f64
		for i in 0 ..< m.np {for j in 0 ..< m.np {delta[i] += Ninv[i][j] * g[j]}}
		t := 1.0
		accepted := false
		small := true
		for _ in 0 ..< 40 {
			tn := th
			for i in 0 ..< m.np {tn[i] += t * delta[i]}
			if _ml_valid(m, tn) {
				gn: [3]f64
				ln := m.ll(m, tn, &gn)
				if !math.is_nan(ln) && !math.is_inf(ln) && ln >= l0 - 1e-13 * abs(l0) {
					for i in 0 ..< m.np {
						if abs(tn[i] - th[i]) > 1e-15 * max(abs(th[i]), 1e-300) {small = false}
					}
					th = tn
					accepted = true
					break
				}
			}
			t *= 0.5
		}
		if !accepted || small {break}
	}

	// convergence: the Newton decrement g' N^-1 g is negligible
	g: [3]f64
	l := m.ll(m, th, &g)
	H, hok := _ml_hessian(m, th)
	if hok && !math.is_nan(l) {
		N: [3][3]f64
		for i in 0 ..< m.np {for j in 0 ..< m.np {N[i][j] = -H[i][j]}}
		cov, cov_ok = _spd3_inverse(N, m.np)
		if cov_ok {
			dec := 0.0
			for i in 0 ..< m.np {for j in 0 ..< m.np {dec += g[i] * cov[i][j] * g[j]}}
			converged = dec <= 1e-9 * max(1, abs(l) * 1e-3)
		}
	}
	return
}

// The result of a numerical fit: θ index i is field fields[i] of D
@(private)
_fit_numeric :: proc(
	m: ^_Ml,
	th0: [3]f64,
	fields: [3]int,
	make_dist: proc(th: [3]f64, extra: f64) -> $D,
) -> (
	res: Fit_Result(D),
	ok: bool,
) {
	th, cov, cov_ok, conv := _ml_maximize(m, th0)
	if !_ml_valid(m, th) {return {}, false}
	res = _fit_finish(make_dist(th, m.extra), m.x, m.np)
	if math.is_inf(res.log_likelihood) || math.is_nan(res.log_likelihood) {return {}, false}
	res.converged = conv
	if cov_ok {
		for i in 0 ..< m.np {
			for j in 0 ..< m.np {res.cov[fields[i]][fields[j]] = cov[i][j]}
			res.se[fields[i]] = math.sqrt(cov[i][i])
		}
	}
	return res, true
}

// ---------------------------------------------------------------------------
// gamma, beta

@(private)
_ll_gamma :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	k, s := th[0], th[1]
	n := f64(len(m.x))
	sx, slx := m.sums[0], m.sums[1]
	g[0] = slx - n * digamma(k) - n * math.ln(s)
	g[1] = sx / (s * s) - n * k / s
	return (k - 1) * slx - sx / s - n * log_gamma(k) - n * k * math.ln(s)
}

// The gamma fit (x > 0): shape from Minka's start and Newton, scale =
// mean / shape at the maximum
fit_gamma :: proc(x: []f64) -> (res: Fit_Result(Gamma), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	sx, slx: _Sum
	for v in x {
		if !(v > 0) {return {}, false}
		_sum_add(&sx, v)
		_sum_add(&slx, math.ln(v))
	}
	n := f64(len(x))
	mean := _sum(sx) / n
	s := math.ln(mean) - _sum(slx) / n
	if !(s > 0) {return {}, false}
	k0 := (3 - s + math.sqrt((s - 3) * (s - 3) + 24 * s)) / (12 * s)
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Positive, .Positive, .Free},
		typ  = {k0, mean / k0, 0},
		ll   = _ll_gamma,
	}
	m.sums[0], m.sums[1] = _sum(sx), _sum(slx)
	return _fit_numeric(&m, {k0, mean / k0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Gamma {
		return Gamma{th[0], th[1]}
	})
}

@(private)
_ll_beta :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	a, b := th[0], th[1]
	n := f64(len(m.x))
	slx, sly := m.sums[0], m.sums[1]
	dab := digamma(a + b)
	g[0] = slx - n * (digamma(a) - dab)
	g[1] = sly - n * (digamma(b) - dab)
	return (a - 1) * slx + (b - 1) * sly - n * log_beta(a, b)
}

// The beta fit (0 < x < 1), from the method of moments
fit_beta :: proc(x: []f64) -> (res: Fit_Result(Beta), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	slx, sly: _Sum
	for v in x {
		if !(v > 0 && v < 1) {return {}, false}
		_sum_add(&slx, math.ln(v))
		_sum_add(&sly, math.log1p(-v))
	}
	mean, v := _mean_var(x, 0)
	if !(v > 0) {return {}, false}
	c := mean * (1 - mean) / v - 1
	a0, b0 := 1.0, 1.0
	if c > 0 {a0, b0 = mean * c, (1 - mean) * c}
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Positive, .Positive, .Free},
		typ  = {a0, b0, 0},
		ll   = _ll_beta,
	}
	m.sums[0], m.sums[1] = _sum(slx), _sum(sly)
	return _fit_numeric(&m, {a0, b0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Beta {
		return Beta{th[0], th[1]}
	})
}

// ---------------------------------------------------------------------------
// Weibull

@(private)
_ll_weibull :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	k, lam := th[0], th[1]
	d := Weibull{k, lam}
	l, gk, gl: _Sum
	for v in m.x {
		y, lz := _weibull_y(d, v)
		_sum_add(&l, math.ln(k / lam) + (k - 1) * lz - y)
		_sum_add(&gk, 1 / k + lz - y * lz)
		_sum_add(&gl, y - 1)
	}
	g[0] = _sum(gk)
	g[1] = k / lam * _sum(gl)
	return _sum(l)
}

// The Weibull fit (x > 0), from the moments of log x
fit_weibull :: proc(x: []f64) -> (res: Fit_Result(Weibull), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	w.TEMP_GUARD()
	lx := make([]f64, len(x), context.temp_allocator)
	for v, i in x {
		if !(v > 0) {return {}, false}
		lx[i] = math.ln(v)
	}
	ml, vl := _mean_var(lx, 0)
	if !(vl > 0) {return {}, false}
	k0 := math.PI / math.sqrt(6 * vl)
	l0 := math.exp(ml + EULER_GAMMA / k0)
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Positive, .Positive, .Free},
		typ  = {k0, l0, 0},
		ll   = _ll_weibull,
	}
	return _fit_numeric(&m, {k0, l0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Weibull {
		return Weibull{th[0], th[1]}
	})
}

// ---------------------------------------------------------------------------
// location-scale: Gumbel, logistic, Cauchy

@(private)
_ll_gumbel :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	mu, b := th[0], th[1]
	d := Gumbel{mu, b}
	l, gm, gb: _Sum
	for v in m.x {
		t, z := _gumbel_t(d, v)
		_sum_add(&l, -z - t)
		_sum_add(&gm, 1 - t)
		_sum_add(&gb, z - z * t - 1)
	}
	n := f64(len(m.x))
	g[0] = _sum(gm) / b
	g[1] = _sum(gb) / b
	return _sum(l) - n * math.ln(b)
}

// The Gumbel fit (maxima), from the method of moments
fit_gumbel :: proc(x: []f64) -> (res: Fit_Result(Gumbel), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	mean, v := _mean_var(x, 0)
	if !(v > 0) {return {}, false}
	b0 := math.sqrt(6 * v) / math.PI
	mu0 := mean - EULER_GAMMA * b0
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Free, .Positive, .Free},
		typ  = {b0, b0, 0},
		ll   = _ll_gumbel,
	}
	return _fit_numeric(&m, {mu0, b0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Gumbel {
		return Gumbel{th[0], th[1]}
	})
}

@(private)
_ll_logistic :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	mu, s := th[0], th[1]
	l, gm, gs: _Sum
	for v in m.x {
		z := (v - mu) / s
		a := abs(z)
		_sum_add(&l, -a - 2 * math.log1p(math.exp(-a)))
		t := math.tanh(0.5 * z) // 2F(z) - 1
		_sum_add(&gm, t)
		_sum_add(&gs, t * z - 1)
	}
	n := f64(len(m.x))
	g[0] = _sum(gm) / s
	g[1] = _sum(gs) / s
	return _sum(l) - n * math.ln(s)
}

// The logistic fit, from the median and the standard deviation
fit_logistic :: proc(x: []f64) -> (res: Fit_Result(Logistic), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	w.TEMP_GUARD()
	_, v := _mean_var(x, 0)
	if !(v > 0) {return {}, false}
	med := _median_sorted(_sorted(x))
	s0 := math.sqrt(3 * v) / math.PI
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Free, .Positive, .Free},
		typ  = {s0, s0, 0},
		ll   = _ll_logistic,
	}
	return _fit_numeric(&m, {med, s0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Logistic {
		return Logistic{th[0], th[1]}
	})
}

@(private)
_ll_cauchy :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	mu, s := th[0], th[1]
	l, gm, gs: _Sum
	for v in m.x {
		z := (v - mu) / s
		q := 1 + z * z
		_sum_add(&l, -math.log1p(z * z))
		_sum_add(&gm, 2 * z / q)
		_sum_add(&gs, 2 * z * z / q - 1)
	}
	n := f64(len(m.x))
	g[0] = _sum(gm) / s
	g[1] = _sum(gs) / s
	return _sum(l) - n * math.ln(math.PI * s)
}

// The Cauchy fit, from the median and half the interquartile range. The
// Cauchy likelihood can have several local maxima; this finds the one
// nearest the median.
fit_cauchy :: proc(x: []f64) -> (res: Fit_Result(Cauchy), ok: bool) {
	if !_fit_check(x, 2) {return {}, false}
	w.TEMP_GUARD()
	s := _sorted(x)
	if !(s[len(s) - 1] > s[0]) {return {}, false}
	med := _median_sorted(s)
	q1 := _quantile_sorted(s, 0.25)
	q3 := _quantile_sorted(s, 0.75)
	s0 := 0.5 * (q3 - q1)
	if !(s0 > 0) {s0 = 0.5 * (s[len(s) - 1] - s[0]) / f64(len(s))}
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Free, .Positive, .Free},
		typ  = {s0, s0, 0},
		ll   = _ll_cauchy,
	}
	return _fit_numeric(&m, {med, s0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Cauchy {
		return Cauchy{th[0], th[1]}
	})
}

// linear interpolation quantile of a sorted slice (R type 7)
@(private)
_quantile_sorted :: proc(s: []f64, p: f64) -> f64 {
	h := f64(len(s) - 1) * p
	i := int(math.floor(h))
	if i >= len(s) - 1 {return s[len(s) - 1]}
	return s[i] + (h - f64(i)) * (s[i + 1] - s[i])
}

// ---------------------------------------------------------------------------
// GEV and generalized Pareto

// L/ξ² - z/(ξw), w = 1 + ξz, L = log(1 + ξz): the ξ-derivative term of both
// likelihoods, which cancels for small ξz; there the series
// z² Σ_{j>=2} (-ξz)^(j-2) (1 - 1/j)
@(private)
_xi_term :: proc(xi, z, l, w: f64) -> f64 {
	u := xi * z
	if abs(u) < 0.1 {
		s := 0.0
		p := 1.0
		for j in 2 ..= 30 {
			s += p * (1 - 1 / f64(j))
			p *= -u
			if abs(p) < 1e-17 {break}
		}
		return z * z * s
	}
	return l / (xi * xi) - z / (xi * w)
}

@(private)
_ll_gev :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	xi, mu, sg := th[0], th[1], th[2]
	l, gx, gm, gs: _Sum
	for v in m.x {
		z := (v - mu) / sg
		L, wv := _log1p_xi_z(xi, v, mu, sg)
		if xi != 0 && !(wv > 0) {return math.inf_f64(-1)}
		if xi == 0 {L, wv = 0, 1}
		lxi := z if xi == 0 else L / xi
		t := math.exp(-lxi)
		_sum_add(&l, -L - lxi - t)
		dz := (t - xi - 1) / wv
		_sum_add(&gm, dz)
		_sum_add(&gs, z * dz)
		_sum_add(&gx, (1 - t) * _xi_term(xi, z, L, wv) - z / wv)
	}
	n := f64(len(m.x))
	g[0] = _sum(gx)
	g[1] = -_sum(gm) / sg
	g[2] = -n / sg - _sum(gs) / sg
	return _sum(l) - n * math.ln(sg)
}

// The generalized extreme value fit (block maxima), from probability
// weighted moments (Hosking, Wallis and Wood 1985). The maximum likelihood
// estimate is regular for shape > -1/2; below, converged or the standard
// errors may fail.
fit_gen_extreme :: proc(x: []f64) -> (res: Fit_Result(Gen_Extreme), ok: bool) {
	if !_fit_check(x, 3) {return {}, false}
	w.TEMP_GUARD()
	s := _sorted(x)
	if !(s[len(s) - 1] > s[0]) {return {}, false}
	xi0, mu0, sg0 := _gev_pwm(s)
	// the start must have every point inside the support
	for !_gev_start_ok(s, xi0, mu0, sg0) && xi0 != 0 {xi0 = 0.5 * xi0 if abs(xi0) > 1e-3 else 0}
	m := _Ml {
		x    = x,
		np   = 3,
		kind = {.Free, .Free, .Positive},
		typ  = {0.1, sg0, sg0},
		ll   = _ll_gev,
	}
	return _fit_numeric(
		&m,
		{xi0, mu0, sg0},
		{0, 1, 2},
		proc(th: [3]f64, _: f64) -> Gen_Extreme {return Gen_Extreme{th[0], th[1], th[2]}},
	)
}

@(private)
_gev_start_ok :: proc(s: []f64, xi, mu, sg: f64) -> bool {
	if xi == 0 {return true}
	for v in ([2]f64{s[0], s[len(s) - 1]}) {if !(1 + xi * (v - mu) / sg > 0) {return false}}
	return true
}

// GEV start values from probability weighted moments: Hosking's
// approximation of the shape from the L-skewness, in our sign convention
@(private)
_gev_pwm :: proc(s: []f64) -> (xi, mu, sg: f64) {
	n := f64(len(s))
	b0, b1, b2: f64
	for v, i in s {
		fi := f64(i)
		b0 += v
		b1 += v * fi / (n - 1)
		b2 += v * fi * (fi - 1) / ((n - 1) * (n - 2))
	}
	b0 /= n
	b1 /= n
	b2 /= n
	l1 := b0
	l2 := 2 * b1 - b0
	t3 := (6 * b2 - 6 * b1 + b0) / l2 // L-skewness
	c := 2 / (3 + t3) - math.LN2 / math.ln(3.0)
	k := 7.859 * c + 2.9554 * c * c // Hosking's k = -ξ
	k = clamp(k, -0.9, 0.9)
	if abs(k) < 1e-6 {
		sg = l2 / math.LN2
		return 0, l1 - EULER_GAMMA * sg, sg
	}
	gk := math.exp(log_gamma(1 + k))
	sg = l2 * k / ((1 - math.pow(2, -k)) * gk)
	mu = l1 - sg * (1 - gk) / k
	return -k, mu, sg
}

@(private)
_ll_gpd :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	xi, sg := th[0], th[1]
	loc := m.extra
	l, gx, gs: _Sum
	for v in m.x {
		z := (v - loc) / sg
		L, wv := _log1p_xi_z(xi, v, loc, sg)
		if xi != 0 && !(wv > 0) {return math.inf_f64(-1)}
		if xi == 0 {L, wv = 0, 1}
		lxi := z if xi == 0 else L / xi
		_sum_add(&l, -L - lxi)
		_sum_add(&gs, z * (xi + 1) / wv)
		_sum_add(&gx, _xi_term(xi, z, L, wv) - z / wv)
	}
	n := f64(len(m.x))
	g[0] = _sum(gx)
	g[1] = (-n + _sum(gs)) / sg
	return _sum(l) - n * math.ln(sg)
}

// The generalized Pareto fit of the excesses over a known threshold `loc`
// (peaks over threshold: pass the values above it, all >= loc), estimating
// shape and scale from the method of moments. Regular for shape > -1/2.
fit_gen_pareto :: proc(x: []f64, loc := 0.0) -> (res: Fit_Result(Gen_Pareto), ok: bool) {
	if !_fit_check(x, 2) || math.is_nan(loc) || math.is_inf(loc) {return {}, false}
	w.TEMP_GUARD()
	y := make([]f64, len(x), context.temp_allocator)
	ymax := 0.0
	for v, i in x {
		if v < loc {return {}, false}
		y[i] = v - loc
		ymax = max(ymax, y[i])
	}
	mean, v := _mean_var(y, 0)
	if !(v > 0) || !(mean > 0) {return {}, false}
	r := mean * mean / v
	xi0 := 0.5 * (1 - r)
	sg0 := 0.5 * mean * (r + 1)
	if xi0 < 0 && !(1 + xi0 * ymax / sg0 > 0) {xi0, sg0 = 0, mean}
	m := _Ml {
		x     = x,
		np    = 2,
		kind  = {.Free, .Positive, .Free},
		typ   = {0.1, sg0, 0},
		extra = loc,
		ll    = _ll_gpd,
	}
	return _fit_numeric(
		&m,
		{xi0, sg0, 0},
		{0, 2, 1},
		proc(th: [3]f64, extra: f64) -> Gen_Pareto {return Gen_Pareto{th[0], extra, th[1]}},
	)
}

// ---------------------------------------------------------------------------
// negative binomial

@(private)
_ll_nbinom :: proc(m: ^_Ml, th: [3]f64, g: ^[3]f64) -> f64 {
	r, p := th[0], th[1]
	n := f64(len(m.x))
	l, gr: _Sum
	lgr := log_gamma(r)
	for v in m.x {
		_sum_add(&l, log_gamma(v + r) - lgr - log_gamma(v + 1))
		// ψ(v + r) - ψ(r)
		if v < 64 {
			for j in 0 ..< int(v) {_sum_add(&gr, 1 / (r + f64(j)))}
		} else {
			_sum_add(&gr, digamma(v + r) - digamma(r))
		}
	}
	sx := m.sums[0]
	g[0] = _sum(gr) + n * math.ln(p)
	g[1] = n * r / p - sx / (1 - p)
	return _sum(l) + n * r * math.ln(p) + sx * math.log1p(-p)
}

// The negative binomial fit (counts, integers >= 0) of both n (the size,
// any real > 0) and p, from the method of moments. The maximum is finite
// only for samples with variance (divisor n) above the mean; others give
// ok = false (a Poisson fits them better).
fit_negative_binomial :: proc(x: []f64) -> (res: Fit_Result(Negative_Binomial), ok: bool) {
	if !_fit_check(x, 2) || !_all_integers(x, 0) {return {}, false}
	mean, v := _mean_var(x, 0)
	if !(v > mean) || !(mean > 0) {return {}, false}
	r0 := mean * mean / (v - mean)
	p0 := r0 / (r0 + mean)
	m := _Ml {
		x    = x,
		np   = 2,
		kind = {.Positive, .Unit, .Free},
		typ  = {r0, min(p0, 1 - p0), 0},
		ll   = _ll_nbinom,
	}
	m.sums[0] = mean * f64(len(x))
	return _fit_numeric(&m, {r0, p0, 0}, {0, 1, 2}, proc(th: [3]f64, _: f64) -> Negative_Binomial {
		return Negative_Binomial{th[0], th[1]}
	})
}
