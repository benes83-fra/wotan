package bayes

import w "../core"
import st "../stats"
import "core:math"

// Turning a posterior into decisions:
//
// - p_direction: the posterior probability that an effect has the sign of
//   its median, as bayestestR's p_direction.
// - rope and rope_decision: the share of the posterior inside a region of
//   practical equivalence (ROPE) around zero, and Kruschke's (2018) HDI +
//   ROPE rule: the null value is rejected when the highest density interval
//   lies entirely outside the ROPE and accepted when it lies entirely
//   inside, as bayestestR's rope and equivalence_test.
// - beta_compare and gamma_compare: two conjugate posteriors (proportions,
//   rates) in an A/B test, exactly: P(B > A) and the expected loss of
//   choosing either, E[max(B - A, 0)] for A.
// - bayesian_bootstrap_weights and bayesian_bootstrap_mean: Rubin's (1981)
//   Bayesian bootstrap, the posterior of a statistic under a Dirichlet
//   process with no prior information: every draw weighs the observations
//   with Dirichlet(1, ..., 1) weights.

// The posterior probability of direction: max(P(x > 0), P(x < 0)) over the
// draws (zeros count for neither), between 0.5 and 1. NaN for no draws.
p_direction :: proc(draws: []f64) -> f64 {
	if len(draws) == 0 {return math.nan_f64()}
	pos, neg := 0, 0
	for v in draws {
		if v > 0 {pos += 1} else if v < 0 {neg += 1}
	}
	return f64(max(pos, neg)) / f64(len(draws))
}

// The share of the draws inside [lo, hi] among those inside the prob
// highest density interval (hdi_draws); prob = 1 uses every draw. ok =
// false for no draws, a NaN draw, lo > hi or prob outside (0, 1].
rope :: proc(draws: []f64, lo, hi: f64, prob := 0.95) -> (share: f64, ok: bool) {
	if len(draws) == 0 || !(lo <= hi) || !(prob > 0 && prob <= 1) {return}
	a, b := math.inf_f64(-1), math.inf_f64(1)
	if prob < 1 {
		a, b = hdi_draws(draws, prob) or_return
	}
	inside, total := 0, 0
	for v in draws {
		if math.is_nan(v) {return}
		if v < a || v > b {continue}
		total += 1
		if v >= lo && v <= hi {inside += 1}
	}
	if total == 0 {return}
	return f64(inside) / f64(total), true
}

Rope_Decision :: enum {
	Undecided, // the HDI overlaps the ROPE's edge
	Reject, // the HDI lies entirely outside the ROPE: a practically relevant effect
	Accept, // the HDI lies entirely inside the ROPE: practically equivalent to zero
}

// Kruschke's decision rule for the ROPE [lo, hi] and the prob HDI, with the
// share of rope. ok as for rope.
rope_decision :: proc(
	draws: []f64,
	lo, hi: f64,
	prob := 0.95,
) -> (
	decision: Rope_Decision,
	share: f64,
	ok: bool,
) {
	share = rope(draws, lo, hi, prob) or_return
	decision = .Reject if share == 0 else .Accept if share == 1 else .Undecided
	return decision, share, true
}

// The comparison of two posteriors A and B: the probability that B is
// larger, and the expected loss of choosing either one, the amount by which
// the other one is larger on average: loss_a = E[max(B - A, 0)], loss_b =
// E[max(A - B, 0)].
Posterior_Comparison :: struct {
	prob_b_greater: f64,
	loss_a, loss_b: f64,
}

// Two independent beta posteriors (of proportions), exactly: P(B > A) by
// one integral on the logit scale, and the losses from the identity
// E[B 1(B > A)] = E[B] P(B' > A), where B' is B's size-biased beta(a + 1,
// b). ok = false for parameters not positive and finite.
beta_compare :: proc(a, b: st.Beta) -> (res: Posterior_Comparison, ok: bool) {
	for v in ([4]f64{a.a, a.b, b.a, b.b}) {if !(v > 0) || !_finite1(v) {return}}
	res.prob_b_greater, _ = _beta_greater(a, b)
	ma, mb := st.beta_mean(a), st.beta_mean(b)
	// E[(B - A)+] = E[B 1(B > A)] - E[A 1(B > A)], each loss directly (the
	// smaller one would lose its digits as the other plus E[A] - E[B])
	g1, _ := _beta_greater(a, st.Beta{b.a + 1, b.b})
	g2, _ := _beta_greater(st.Beta{a.a + 1, a.b}, b)
	_, l1 := _beta_greater(st.Beta{a.a + 1, a.b}, b)
	_, l2 := _beta_greater(a, st.Beta{b.a + 1, b.b})
	res.loss_a = max(0, mb * g1 - ma * g2)
	res.loss_b = max(0, ma * l1 - mb * l2)
	return res, true
}

// Two independent gamma posteriors (of rates), in closed form: with
// G_A, G_B standard gammas, B > A exactly when G_A / (G_A + G_B), a
// beta(a_A, a_B) variable, is below s_B / (s_A + s_B) (scales s). ok = false
// for parameters not positive and finite.
gamma_compare :: proc(a, b: st.Gamma) -> (res: Posterior_Comparison, ok: bool) {
	for v in ([4]f64{a.shape, a.scale, b.shape, b.scale}) {if !(v > 0) || !_finite1(v) {return}}
	res.prob_b_greater, _ = _gamma_greater(a, b)
	ma, mb := a.shape * a.scale, b.shape * b.scale
	a1, b1 := st.Gamma{a.shape + 1, a.scale}, st.Gamma{b.shape + 1, b.scale}
	g1, l2 := _gamma_greater(a, b1)
	g2, l1 := _gamma_greater(a1, b)
	res.loss_a = max(0, mb * g1 - ma * g2)
	res.loss_b = max(0, ma * l1 - mb * l2)
	return res, true
}

// P(B > A) and P(B < A)
@(private = "file")
_gamma_greater :: proc(a, b: st.Gamma) -> (greater, less: f64) {
	s := a.scale + b.scale
	return st.beta_inc_pair(a.shape, b.shape, b.scale / s, a.scale / s)
}

@(private = "file")
_Beta_Pair :: struct {
	a, b:    st.Beta,
	lb:      f64, // log B(a.a, a.b)
	greater: bool,
}

// log of A's density on the logit scale times P(B > x) (or P(B < x))
@(private = "file")
_beta_pair_log :: proc(data: rawptr, u: f64) -> f64 {
	d := (^_Beta_Pair)(data)
	lx, ly := -st.log1pexp(-u), -st.log1pexp(u) // log x, log(1 - x)
	x, y := math.exp(lx), math.exp(ly)
	cdf, sf := st.beta_inc_pair(d.b.a, d.b.b, x, y)
	t := sf if d.greater else cdf
	if !(t > 0) {return math.inf_f64(-1)}
	return d.a.a * lx + d.a.b * ly - d.lb + math.ln(t)
}

// P(B > A) and P(B < A) from the integrals of P(B > x) and P(B < x)
// against A's density, normalized to sum 1, which removes the common
// quadrature error and keeps either tail accurate
@(private = "file")
_beta_greater :: proc(a, b: st.Beta) -> (greater, less: f64) {
	d := _Beta_Pair{a, b, st.log_beta(a.a, a.b), true}
	guess := math.ln(a.a / a.b)
	h := 0.5 * math.sqrt(1 / a.a + 1 / a.b)
	lg := st.log_integrate(_beta_pair_log, &d, math.inf_f64(-1), math.inf_f64(1), guess, h)
	d.greater = false
	ll := st.log_integrate(_beta_pair_log, &d, math.inf_f64(-1), math.inf_f64(1), guess, h)
	if math.is_inf(lg, -1) {return 0, 1}
	if math.is_inf(ll, -1) {return 1, 0}
	return 1 / (1 + math.exp(ll - lg)), 1 / (1 + math.exp(lg - ll))
}

// draws x n Dirichlet(1, ..., 1) weights, row-major: each row sums to 1.
// Allocated; delete it. nil for n < 1 or draws < 1.
bayesian_bootstrap_weights :: proc(n, draws: int, allocator := context.allocator) -> []f64 {
	if n < 1 || draws < 1 {return nil}
	out := make([]f64, n * draws, allocator)
	for s in 0 ..< draws {
		row := out[s * n:(s + 1) * n]
		t := 0.0
		for &v in row {
			v = st.exponential_random(st.Exponential{1})
			t += v
		}
		for &v in row {v /= t}
	}
	return out
}

// Draws of the mean of x under the Bayesian bootstrap: Σ w_i x_i with
// Dirichlet(1, ..., 1) weights. Their mean is x̄ and their variance
// Σ (x_i - x̄)² / (n (n + 1)). Allocated; delete it. nil for no data or
// draws < 1.
bayesian_bootstrap_mean :: proc(x: []f64, draws: int, allocator := context.allocator) -> []f64 {
	n := len(x)
	if n < 1 || draws < 1 {return nil}
	out := make([]f64, draws, allocator)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	row := make([]f64, n, context.temp_allocator)
	for s in 0 ..< draws {
		t, m := 0.0, 0.0
		for &v, i in row {
			v = st.exponential_random(st.Exponential{1})
			t += v
			m += v * x[i]
		}
		out[s] = m / t
	}
	return out
}
