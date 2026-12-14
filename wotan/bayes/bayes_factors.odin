package bayes

import w "../core"
import la "../linalg"
import st "../stats"
import "core:math"

// Default Bayes factors for the common tests, as in R's BayesFactor package
// (Morey and Rouder) and JASP:
//
// - ttest_bf: the JZS t-test (Rouder, Speckman, Sun, Morey and Iverson
//   2009): a Cauchy prior with scale r on the standardized effect δ.
// - correlation_bf: Pearson's ρ with a stretched beta prior (Ly, Verhagen
//   and Wagenmakers 2016).
// - proportion_bf: a binomial proportion with a logistic prior on its
//   log odds, centred on the null value.
// - contingency_bf: independence in a two-way table (Gunel and Dickey 1974)
//   under Poisson, multinomial or hypergeometric sampling.
// - regression_bf: a linear model against the intercept-only model with a
//   g-prior on the coefficients: Zellner-Siow, hyper-g or a fixed g (Liang,
//   Paulo, Molina, Clyde and Berger 2008).
//
// Every procedure returns log BF₁₀, the log of the Bayes factor of the
// alternative over the null: positive favours an effect, negative favours
// none. The Bayes factor of two alternatives against each other is the
// difference of their logs. The default prior scales are BayesFactor's
// "medium" settings.
//
// The one-dimensional integrals are done on the log scale by adaptive
// Gauss-Kronrod quadrature (stats.log_integrate), to about 1e-13
// relative error: the Bayes factors are exact up to rounding.

// the Cauchy prior scale of the t-tests: BayesFactor's "medium" √2/2
// ("wide" is 1, "ultrawide" √2)
TTEST_SCALE :: math.SQRT_TWO / 2
// the stretched-beta width of the correlation test: BayesFactor's "medium"
// 1/3 (1 is the uniform prior of JASP, "wide" 1/√3)
CORRELATION_KAPPA :: 1.0 / 3
// the logistic prior scale of the proportion test: BayesFactor's "medium"
// 1/2 ("wide" √2/2, "ultrawide" 1)
PROPORTION_SCALE :: 0.5
// the Zellner-Siow scale of regression_bf: BayesFactor's "medium" √2/4
// ("wide" 1/2, "ultrawide" √2/2)
REGRESSION_SCALE :: math.SQRT_TWO / 4

// ---------------------------------------------------------------------------
// t-tests
// ---------------------------------------------------------------------------

// The JZS Bayes factor of a t statistic: one-sample (or paired) with n1
// observations when n2 = 0, otherwise two-sample with pooled variance. The
// alternative puts a Cauchy(0, r) prior on δ, the mean (difference) over
// the standard deviation, restricted to [lo, hi]: lo = 0 tests for a
// positive effect, hi = 0 for a negative one. The null is δ = 0. With the
// whole line this is one integral over g (δ | g ~ N(0, g r²), g inverse
// gamma), otherwise one over δ of the noncentral t density; both give
// BayesFactor's ttest.tstat. False for t not finite, n1 + n2 < 3 (a
// one-sample test needs 2), r ≤ 0 or an empty interval.
ttest_bf_t :: proc(
	t: f64,
	n1: int,
	n2 := 0,
	r := TTEST_SCALE,
	lo := math.NEG_INF_F64,
	hi := math.INF_F64,
) -> (
	log_bf: f64,
	ok: bool,
) {
	if math.is_nan(t) || math.is_inf(t) || !(r > 0) || n1 < 1 || n2 < 0 {return}
	if math.is_nan(lo) || math.is_nan(hi) || !(lo < hi) {return}
	j := _Jzs {
		t  = t,
		r  = r,
		nu = f64(n1 - 1),
		ne = f64(n1),
	}
	if n2 > 0 {
		j.nu = f64(n1 + n2 - 2)
		j.ne = f64(n1) * f64(n2) / f64(n1 + n2)
	}
	if j.nu < 1 {return}
	j.sq = math.sqrt(j.ne)
	if math.is_inf(lo, -1) && math.is_inf(hi, 1) {return _jzs_whole(&j), true}
	return _jzs_interval(&j, lo, hi), true
}

// The JZS Bayes factor from data: one-sample of x against mean mu (y nil),
// paired (the differences x - y against mu) or two-sample with pooled
// variance (the mean difference x̄ - ȳ against mu). r, lo and hi as in
// ttest_bf_t. False for too few values, values not finite, unequal lengths
// when paired, or no variation.
ttest_bf :: proc(
	x: []f64,
	y: []f64 = nil,
	paired := false,
	mu := 0.0,
	r := TTEST_SCALE,
	lo := math.NEG_INF_F64,
	hi := math.INF_F64,
) -> (
	log_bf: f64,
	ok: bool,
) {
	if y == nil || paired {
		if paired && (y == nil || len(y) != len(x)) {return}
		n := len(x)
		if n < 2 {return}
		w.TEMP_GUARD()
		d := x
		if paired {
			d = make([]f64, n, context.temp_allocator)
			for i in 0 ..< n {d[i] = x[i] - y[i]}
		}
		m, ss, dok := _mean_ss(d)
		if !dok || !(ss > 0) {return}
		t := (m - mu) / math.sqrt(ss / f64(n - 1) / f64(n))
		return ttest_bf_t(t, n, 0, r, lo, hi)
	}
	mx, ssx, okx := _mean_ss(x)
	my, ssy, oky := _mean_ss(y)
	n1, n2 := len(x), len(y)
	if !okx || !oky || n1 + n2 < 3 || !(ssx + ssy > 0) {return}
	s2 := (ssx + ssy) / f64(n1 + n2 - 2)
	t := (mx - my - mu) / math.sqrt(s2 * (1 / f64(n1) + 1 / f64(n2)))
	return ttest_bf_t(t, n1, n2, r, lo, hi)
}

@(private = "file")
_Jzs :: struct {
	t, r, nu, ne, sq: f64,
}

// over u = ln g: the likelihood ratio of t under δ | g ~ N(0, g r²) and
// δ = 0, times the inverse gamma(1/2, 1/2) density of g and the Jacobian g
@(private = "file")
_jzs_g_log :: proc(data: rawptr, u: f64) -> f64 {
	j := (^_Jzs)(data)
	a := j.ne * j.r * j.r * math.exp(u)
	return(
		-0.5 * math.log1p(a) -
		0.5 * (j.nu + 1) * math.log1p(j.t * j.t / ((1 + a) * j.nu)) -
		0.5 * u -
		0.5 * math.exp(-u) \
	)
}

@(private = "file")
_jzs_whole :: proc(j: ^_Jzs) -> f64 {
	// the posterior of g sits near t² / (n r²) for large t, near 1 / (n r²)
	// otherwise
	guess := math.ln(max(j.t * j.t, 1) / (j.ne * j.r * j.r))
	li := st.log_integrate(_jzs_g_log, j, math.NEG_INF_F64, math.INF_F64, guess, 1)
	return li + 0.5 * (j.nu + 1) * math.log1p(j.t * j.t / j.nu) - 0.5 * math.ln(2 * math.PI)
}

@(private = "file")
_jzs_delta_log :: proc(data: rawptr, d: f64) -> f64 {
	j := (^_Jzs)(data)
	return(
		st.noncentral_t_logpdf(st.Noncentral_T{df = j.nu, nc = d * j.sq}, j.t) +
		st.cauchy_logpdf(st.Cauchy{0, j.r}, d) \
	)
}

@(private = "file")
_jzs_interval :: proc(j: ^_Jzs, lo, hi: f64) -> f64 {
	guess := clamp(j.t / j.sq, lo, hi)
	li := st.log_integrate(_jzs_delta_log, j, lo, hi, guess, 1 / j.sq)
	// the prior probability of the interval
	lp := math.ln((math.atan(hi / j.r) - math.atan(lo / j.r)) / math.PI)
	return li - lp - st.student_t_logpdf(st.Student_T{j.nu}, j.t)
}

// ---------------------------------------------------------------------------
// correlation
// ---------------------------------------------------------------------------

// The Bayes factor for Pearson's correlation r of n pairs from a bivariate
// normal: the alternative gives ρ a stretched beta prior, (ρ + 1)/2 ~
// Beta(1/kappa, 1/kappa) (kappa = 1 is uniform; smaller values concentrate
// on small correlations), restricted to [lo, hi]; the null is ρ = 0. The
// likelihood is the exact sampling density of r. With the whole range this
// is Ly, Verhagen and Wagenmakers' closed form (BayesFactor's
// correlationBF), otherwise an integral over ρ (BayesFactor integrates
// Jeffreys' approximation of the likelihood there, which differs in the
// third or fourth digit). False for n < 3, |r| ≥ 1, kappa ≤ 0 or an empty
// interval.
correlation_bf_r :: proc(
	r: f64,
	n: int,
	kappa := CORRELATION_KAPPA,
	lo := -1.0,
	hi := 1.0,
) -> (
	log_bf: f64,
	ok: bool,
) {
	if n < 3 || !(abs(r) < 1) || !(kappa > 0) || math.is_nan(lo) || math.is_nan(hi) {return}
	lo, hi := max(lo, -1), min(hi, 1)
	if !(lo < hi) {return}
	nn := f64(n)
	if lo == -1 && hi == 1 {
		a := 1 / kappa
		c := 0.5 * (nn + 2 * a)
		lf := _log_hyp2f1(0.5 * (nn - 1), 0.5 * (nn - 1), c, r * r)
		log_bf =
			(1 - 2 * a) * math.LN2 +
			0.5 * math.ln(math.PI) -
			st.log_beta(a, a) +
			st.log_gamma(c - 0.5) -
			st.log_gamma(c) +
			lf
		return log_bf, true
	}
	c := _Corr {
		r     = r,
		n     = nn,
		a     = 1 / kappa,
		lf0   = _log_hyp2f1(0.5, 0.5, nn - 0.5, 0.5),
		lbeta = st.log_beta(1 / kappa, 1 / kappa),
	}
	h := max((1 - r * r) / math.sqrt(nn), 1e-4)
	li := st.log_integrate(_corr_log, &c, lo, hi, clamp(r, lo, hi), h)
	b := st.Beta{c.a, c.a}
	plo, phi := 0.5 * (lo + 1), 0.5 * (hi + 1)
	// the prior probability of the interval, from the nearer tail
	lp: f64
	if phi <= 0.5 {
		lp = math.ln(st.beta_cdf(b, phi) - st.beta_cdf(b, plo))
	} else {
		lp = math.ln(st.beta_sf(b, plo) - st.beta_sf(b, phi))
	}
	return li - lp, true
}

// The correlation Bayes factor of the pairs (x[i], y[i]); see
// correlation_bf_r. False for fewer than 3 pairs, unequal lengths, values
// not finite or a constant x or y.
correlation_bf :: proc(
	x, y: []f64,
	kappa := CORRELATION_KAPPA,
	lo := -1.0,
	hi := 1.0,
) -> (
	log_bf: f64,
	ok: bool,
) {
	if len(x) != len(y) || len(x) < 3 {return}
	res, rok := st.pearson(x, y)
	if !rok || math.is_nan(res.coefficient) {return}
	return correlation_bf_r(res.coefficient, len(x), kappa, lo, hi)
}

@(private = "file")
_Corr :: struct {
	r, n, a, lf0, lbeta: f64,
}

// the log density of r at ρ over that at ρ = 0 (Hotelling's form: (1 -
// ρ²)^((n-1)/2) (1 - ρr)^(3/2 - n) F((1 + ρr)/2) / F(1/2), with F =
// 2F1(1/2, 1/2; n - 1/2; ·)), plus the log prior density of ρ
@(private = "file")
_corr_log :: proc(data: rawptr, rho: f64) -> f64 {
	c := (^_Corr)(data)
	if !(abs(rho) < 1) {return math.NEG_INF_F64}
	x := rho * c.r
	l1 := math.log1p(-rho) + math.log1p(rho)
	ll :=
		0.5 * (c.n - 1) * l1 -
		(c.n - 1.5) * math.log1p(-x) +
		_log_hyp2f1(0.5, 0.5, c.n - 0.5, 0.5 * (1 + x)) -
		c.lf0
	// the stretched beta: Beta(a, a) density of (ρ + 1)/2, over 2
	lprior := (c.a - 1) * (l1 - 2 * math.LN2) - c.lbeta - math.LN2
	return ll + lprior
}

// ln 2F1(a, b; c; z) for a, b, c > 0 and 0 ≤ z < 1 by its series, whose
// terms are all positive: summed on the log scale from the largest term,
// until the rest is below 1e-17 of the sum
@(private = "file")
_log_hyp2f1 :: proc(a, b, c, z: f64) -> f64 {
	if z == 0 {return 0}
	lz := math.ln(z)
	lt := 0.0 // the log of the current term
	m := 0.0 // the scale of the sum
	s, comp := 1.0, 0.0 // Σ exp(lt - m), compensated
	for k := 0.0; k < 1e8; k += 1 {
		ratio := (a + k) * (b + k) / ((c + k) * (k + 1)) * z
		lt += math.ln(ratio)
		if lt > m {
			f := math.exp(m - lt)
			s *= f
			comp *= f
			m = lt
		}
		v := math.exp(lt - m) - comp
		t := s + v
		comp = (t - s) - v
		s = t
		// the remaining terms fall at least geometrically at this ratio
		if ratio < 1 && lt + math.ln(ratio / (1 - ratio)) < m + math.ln(s) - 39 {break}
	}
	return m + math.ln(s)
}

// ---------------------------------------------------------------------------
// proportion
// ---------------------------------------------------------------------------

// The Bayes factor for a binomial proportion p against the null value p0:
// the alternative gives the log odds a logistic prior centred on
// logit(p0) with scale r, restricted to p in [lo, hi] (lo = p0 tests for p
// > p0). As BayesFactor's proportionBF. False for trials < 1, successes
// outside 0 .. trials, p0 outside (0, 1), r ≤ 0 or an empty interval.
proportion_bf :: proc(
	successes, trials: int,
	p0 := 0.5,
	r := PROPORTION_SCALE,
	lo := 0.0,
	hi := 1.0,
) -> (
	log_bf: f64,
	ok: bool,
) {
	if trials < 1 ||
	   successes < 0 ||
	   successes > trials ||
	   !(p0 > 0 && p0 < 1) ||
	   !(r > 0) {return}
	lo, hi := max(lo, 0), min(hi, 1)
	if math.is_nan(lo) || math.is_nan(hi) || !(lo < hi) {return}
	y, n := f64(successes), f64(trials)
	pr := _Prop {
		y     = y,
		n     = n,
		prior = st.Logistic{_logit(p0), r},
	}
	tlo, thi := _logit(lo), _logit(hi)
	guess := clamp(math.ln((y + 0.5) / (n - y + 0.5)), tlo, thi)
	h := min(1, math.sqrt(1 / (y + 0.5) + 1 / (n - y + 0.5)))
	li := st.log_integrate(_prop_log, &pr, tlo, thi, guess, h)
	null := y * math.ln(p0) + (n - y) * math.log1p(-p0)
	// the prior probability of the interval, from the nearer tail
	lp: f64
	if thi <= pr.prior.loc {
		lp = math.ln(st.logistic_cdf(pr.prior, thi) - st.logistic_cdf(pr.prior, tlo))
	} else {
		lp = math.ln(st.logistic_sf(pr.prior, tlo) - st.logistic_sf(pr.prior, thi))
	}
	return li - lp - null, true
}

@(private = "file")
_Prop :: struct {
	y, n:  f64,
	prior: st.Logistic,
}

@(private = "file")
_logit :: proc(p: f64) -> f64 {
	if p <= 0 {return math.NEG_INF_F64}
	if p >= 1 {return math.INF_F64}
	return math.ln(p) - math.log1p(-p)
}

// ln(1 + e^x) without overflow
@(private = "file")
_log1pexp :: proc(x: f64) -> f64 {
	return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))
}

// the binomial log likelihood at log odds θ (without the binomial
// coefficient) plus the log prior density
@(private = "file")
_prop_log :: proc(data: rawptr, theta: f64) -> f64 {
	pr := (^_Prop)(data)
	return(
		-pr.y * _log1pexp(-theta) -
		(pr.n - pr.y) * _log1pexp(theta) +
		st.logistic_logpdf(pr.prior, theta) \
	)
}

// ---------------------------------------------------------------------------
// contingency tables
// ---------------------------------------------------------------------------

// How the table's counts arose, which decides what is random under the
// null of independence.
Contingency_Sampling :: enum {
	Poisson, // nothing fixed: independent Poisson counts
	Joint_Multinomial, // the grand total fixed
	Rows_Fixed, // each row total fixed: one multinomial per row
	Cols_Fixed, // each column total fixed: one multinomial per column
	Hypergeometric, // both margins fixed (2 x 2 tables only)
}

// The Gunel-Dickey Bayes factor for association in a contingency table of
// counts (row-major, `cols` columns, as stats.chi_square_contingency): the
// alternative gives the cell probabilities a Dirichlet prior with every
// parameter `a` (≥ 1; 1 is uniform), the null makes rows and columns
// independent with the margins' implied Dirichlet priors. As
// BayesFactor's contingencyTableBF with priorConcentration = a. False for
// fewer than 2 rows or columns, counts that are not non-negative integers,
// an empty table, a < 1, or a hypergeometric table that is not 2 x 2.
contingency_bf :: proc(
	table: []f64,
	cols: int,
	sampling: Contingency_Sampling,
	a := 1.0,
) -> (
	log_bf: f64,
	ok: bool,
) {
	if cols < 2 ||
	   len(table) == 0 ||
	   len(table) % cols != 0 ||
	   !(a >= 1) ||
	   math.is_inf(a) {return}
	rows := len(table) / cols
	if rows < 2 {return}
	total := 0.0
	for v in table {
		if !(v >= 0) || v != math.floor(v) || math.is_inf(v) {return}
		total += v
	}
	if total == 0 {return}
	w.TEMP_GUARD()
	y := table
	nr, nc := rows, cols
	if sampling == .Cols_Fixed {
		// the transpose: columns become the fixed rows
		y = make([]f64, len(table), context.temp_allocator)
		for i in 0 ..< rows {for j in 0 ..< cols {y[j * rows + i] = table[i * cols + j]}}
		nr, nc = cols, rows
	}
	yr := make([]f64, nr, context.temp_allocator)
	yc := make([]f64, nc, context.temp_allocator)
	for i in 0 ..< nr {for j in 0 ..< nc {
			yr[i] += y[i * nc + j]
			yc[j] += y[i * nc + j]
		}}
	ri, cj := f64(nr), f64(nc)
	ar := cj * a // the row margins' Dirichlet parameters under the alternative
	ac := ri * a
	// log B(v + add) = Σ lgamma(v_i + add) - lgamma(Σ (v_i + add))
	ldir :: proc(v: []f64, add: f64) -> f64 {
		s, t := 0.0, 0.0
		for x in v {
			s += st.log_gamma(x + add)
			t += x + add
		}
		return s - st.log_gamma(t)
	}
	ldir_const :: proc(k: int, add: f64) -> f64 {
		return f64(k) * st.log_gamma(add) - st.log_gamma(f64(k) * add)
	}
	cells := ldir(y, a) - ldir_const(nr * nc, a) // log B(y + a) - log B(a)
	row_h0 := ldir(yr, ar - (cj - 1)) - ldir_const(nr, ar - (cj - 1))
	col_h0 := ldir(yc, ac - (ri - 1)) - ldir_const(nc, ac - (ri - 1))
	switch sampling {
	case .Joint_Multinomial:
		log_bf = cells - row_h0 - col_h0
	case .Rows_Fixed, .Cols_Fixed:
		// one Dirichlet-multinomial per row against shared column probabilities
		log_bf = cells - (ldir(yr, ar) - ldir_const(nr, ar)) - col_h0
	case .Poisson:
		// cells iid Gamma(a, b) with b = IJ a / n against a total rate with
		// shape IJ a - (I-1)(J-1) times independent margins
		df := (ri - 1) * (cj - 1)
		b := ri * cj * a / total
		cell_sum := 0.0
		for v in y {cell_sum += st.log_gamma(v + a) - st.log_gamma(a)}
		a0 := ri * cj * a - df
		log_bf =
			cell_sum -
			df * math.log1p(1 / b) +
			st.log_gamma(a0) -
			st.log_gamma(total + a0) -
			row_h0 -
			col_h0
	case .Hypergeometric:
		if nr != 2 || nc != 2 {return}
		// the alternative's probability of the table, conditional on both
		// margins: a sum over the tables with these margins
		lmult :: proc(v: []f64) -> f64 {
			s, t := 0.0, 0.0
			for x in v {
				s += st.log_gamma(x + 1)
				t += x
			}
			return st.log_gamma(t + 1) - s
		}
		lo := max(0, yc[0] - yr[1])
		hi := min(yc[0], yr[0])
		terms := make([]f64, int(hi - lo) + 1, context.temp_allocator)
		for &v, k in terms {
			i := lo + f64(k)
			t := [4]f64{i, yr[0] - i, yc[0] - i, yr[1] - yc[0] + i}
			v = lmult(t[:]) + ldir(t[:], a) - ldir_const(4, a)
		}
		log_bf = cells + lmult(yc) + lmult(yr) - _lse(terms)
	}
	return log_bf, true
}

// ---------------------------------------------------------------------------
// regression
// ---------------------------------------------------------------------------

G_Prior_Kind :: enum {
	Zellner_Siow, // g inverse gamma(1/2, r² n/2): Cauchy-like coefficients with scale r
	Hyper_g, // g/(1 + g) ~ Beta(1, a/2 - 1), a > 2
	Hyper_g_n, // g/n/(1 + g/n) ~ Beta(1, a/2 - 1), a > 2
	Fixed_g, // a fixed g
}

// The prior on g in β | g, σ ~ N(0, g σ² (XᵀX)⁻¹) for the centred
// predictors; the intercept and σ have the usual flat and 1/σ priors.
G_Prior :: struct {
	kind: G_Prior_Kind,
	r:    f64, // Zellner-Siow scale
	a:    f64, // hyper-g parameter
	g:    f64, // fixed g
}

ZELLNER_SIOW :: G_Prior {
	kind = .Zellner_Siow,
	r    = REGRESSION_SCALE,
}
HYPER_G :: G_Prior {
	kind = .Hyper_g,
	a    = 3,
}
HYPER_G_N :: G_Prior {
	kind = .Hyper_g_n,
	a    = 3,
}

// The Bayes factor of a linear model with p predictors (and an intercept)
// against the intercept-only model, from its R² on n observations: one
// integral over g, or the closed form for a fixed g. With the Zellner-Siow
// prior this is BayesFactor's linearReg.R2stat (and regressionBF for one
// model). Compare two models by the difference of their log Bayes factors.
// False for p < 1, n ≤ p + 1, R² outside [0, 1), or a prior parameter out
// of range (r ≤ 0, a ≤ 2, g ≤ 0).
regression_bf_r2 :: proc(r2: f64, n, p: int, prior := ZELLNER_SIOW) -> (log_bf: f64, ok: bool) {
	rg := _reg_init(r2, n, p, prior) or_return
	return _reg_log_bf(&rg), true
}

// true when the prior's parameter is in range
@(private)
_g_prior_ok :: proc(prior: G_Prior) -> bool {
	switch prior.kind {
	case .Fixed_g:
		return prior.g > 0 && !math.is_inf(prior.g)
	case .Zellner_Siow:
		return prior.r > 0 && !math.is_inf(prior.r)
	case .Hyper_g, .Hyper_g_n:
		return prior.a > 2 && !math.is_inf(prior.a)
	}
	return false
}

// the integrand's constants for a model with p predictors and R² r2
@(private)
_reg_init :: proc(r2: f64, n, p: int, prior: G_Prior) -> (rg: _Reg, ok: bool) {
	if p < 1 || n <= p + 1 || !(r2 >= 0 && r2 < 1) || !_g_prior_ok(prior) {return}
	rg = _Reg {
		n     = f64(n),
		p     = f64(p),
		l1mr2 = math.log1p(-r2),
		prior = prior,
	}
	#partial switch prior.kind {
	case .Zellner_Siow:
		rg.s = prior.r * prior.r * rg.n / 2
		rg.lc = 0.5 * math.ln(rg.s) - 0.5 * math.ln(math.PI)
	case .Hyper_g, .Hyper_g_n:
		rg.lc = math.ln(0.5 * (prior.a - 2))
		if prior.kind == .Hyper_g_n {rg.lc -= math.ln(rg.n)}
	}
	// the likelihood ratio peaks near g = R² / (1 - R²) n / p
	rg.guess = math.ln(max(r2 / (1 - r2) * rg.n / rg.p, 1))
	return rg, true
}

@(private)
_reg_log_bf :: proc(rg: ^_Reg) -> f64 {
	if rg.prior.kind == .Fixed_g {return _reg_lik(rg, math.ln(rg.prior.g))}
	rg.moment = 0
	return st.log_integrate(_reg_log, rg, math.NEG_INF_F64, math.INF_F64, rg.guess, 1)
}

// The posterior moments E[s] and E[s²] of the shrinkage factor s = g/(1 + g)
// (the posterior mean of β is E[s] times the least-squares estimate), given
// the model's log Bayes factor
@(private)
_reg_shrinkage :: proc(rg: ^_Reg, log_bf: f64) -> (es, es2: f64) {
	if rg.prior.kind == .Fixed_g {
		s := rg.prior.g / (1 + rg.prior.g)
		return s, s * s
	}
	rg.moment = 1
	l1 := st.log_integrate(_reg_log, rg, math.NEG_INF_F64, math.INF_F64, rg.guess, 1)
	rg.moment = 2
	l2 := st.log_integrate(_reg_log, rg, math.NEG_INF_F64, math.INF_F64, rg.guess, 1)
	rg.moment = 0
	return min(1, math.exp(l1 - log_bf)), min(1, math.exp(l2 - log_bf))
}

// The regression Bayes factor from data: x is n x p row-major without the
// intercept column (n = len(y)). Also returns R². False for p < 1, n ≤ p +
// 1, values not finite, a constant y or predictors that are collinear
// (with the intercept), or a prior parameter out of range.
regression_bf :: proc(
	x: []f64,
	y: []f64,
	p: int,
	prior := ZELLNER_SIOW,
) -> (
	log_bf, r2: f64,
	ok: bool,
) {
	n := len(y)
	if p < 1 || n <= p + 1 || len(x) != n * p {return}
	w.TEMP_GUARD()
	my, ssy, oky := _mean_ss(y)
	if !oky || !(ssy > 0) {return}
	// centred columns, column-major for the QR kernel
	a := make([]f64, n * p, context.temp_allocator)
	for j in 0 ..< p {
		m := 0.0
		for i in 0 ..< n {
			v := x[i * p + j]
			if math.is_nan(v) || math.is_inf(v) {return}
			m += v
		}
		m /= f64(n)
		for i in 0 ..< n {a[j * n + i] = x[i * p + j] - m}
	}
	qty := make([]f64, n, context.temp_allocator)
	for i in 0 ..< n {qty[i] = y[i] - my}
	qraux := make([]f64, p, context.temp_allocator)
	rank, qok := la.qr_factor(a, n, p, qraux, .Fail, 1e-14)
	if !qok || rank < p {return}
	la.qr_qty(a, n, qraux, rank, qty)
	rss := 0.0
	for i in p ..< n {rss += qty[i] * qty[i]}
	r2 = max(0, 1 - rss / ssy)
	log_bf, ok = regression_bf_r2(r2, n, p, prior)
	return log_bf, r2, ok
}

@(private)
_Reg :: struct {
	n, p, l1mr2: f64,
	s, lc:       f64, // Zellner-Siow rate, log prior constant
	guess:       f64, // near the mode in ln g
	moment:      f64, // the integrand carries s^moment, s = g/(1 + g)
	prior:       G_Prior,
}

// the log likelihood ratio at g = e^u: ((n-p-1) ln(1+g) - (n-1) ln(1 +
// g(1-R²)))/2
@(private = "file")
_reg_lik :: proc(rg: ^_Reg, u: f64) -> f64 {
	return 0.5 * ((rg.n - rg.p - 1) * _log1pexp(u) - (rg.n - 1) * _log1pexp(u + rg.l1mr2))
}

// over u = ln g: the likelihood ratio times the prior density of g and the
// Jacobian g
@(private = "file")
_reg_log :: proc(data: rawptr, u: f64) -> f64 {
	rg := (^_Reg)(data)
	lp: f64
	#partial switch rg.prior.kind {
	case .Zellner_Siow:
		lp = rg.lc - 0.5 * u - rg.s * math.exp(-u)
	case .Hyper_g:
		lp = rg.lc - 0.5 * rg.prior.a * _log1pexp(u) + u
	case .Hyper_g_n:
		lp = rg.lc - 0.5 * rg.prior.a * _log1pexp(u - math.ln(rg.n)) + u
	}
	if rg.moment != 0 {lp += rg.moment * (u - _log1pexp(u))}
	return _reg_lik(rg, u) + lp
}
