package bayes

import w "../core"
import la "../linalg"
import "core:math"
import "core:math/rand"
import "core:slice"

// Bridge sampling (Meng and Wong 1996) of the marginal likelihood from
// posterior draws, as R's bridgesampling package (Gronau et al. 2017) with
// its normal proposal: the log evidence of any model that can be sampled,
// and so Bayes factors between any two models (the difference of their log
// evidences).
//
// The log density must be the complete log of prior times likelihood,
// with every constant: unlike sampling, the evidence depends on them. On
// an unconstrained scale (x = log σ, ...) the log Jacobian must be included,
// as it is for sampling; the evidence is the same on either scale.

Bridge_Result :: struct {
	log_evidence: f64, // log p(y) = log ∫ p(y | θ) p(θ) dθ
	rel_error:    f64, // approximate relative error of the evidence (not the log), Frühwirth-Schnatter 2004
	iterations:   int, // of the fixed-point iteration
}

// The log evidence from posterior draws, row-major draw by draw, `chains`
// chains one after another (as Sample_Result.samples). The first half of
// every chain fits a normal proposal (mean and covariance); the second
// half, with as many draws from the proposal, enters the iterative bridge
// estimate, in which the posterior draws count by their effective sample
// size (the median over coordinates of ess_mean). The proposal draws come
// from context.random_generator. The log density is called serially, with
// grad = nil. False for fewer than 4 draws per chain or dim + 2 draws per
// fitting half, draws not finite, a singular covariance, or a log density
// that is NaN or +Inf at a draw.
bridge_sampling :: proc(
	f: Log_Density,
	data: rawptr,
	draws: []f64,
	dim: int,
	chains := 1,
) -> (
	res: Bridge_Result,
	ok: bool,
) {
	if dim < 1 || chains < 1 || len(draws) % (dim * chains) != 0 {return}
	per := len(draws) / (dim * chains) // draws per chain
	half := per / 2 // the fitting half: draws 0 ..< half of each chain
	n1 := per - half // the bridge half
	if per < 4 || half * chains < dim + 2 {return}
	for v in draws {if math.is_nan(v) || math.is_inf(v) {return}}
	w.TEMP_GUARD()
	ta := context.temp_allocator

	// the proposal: mean and covariance (divisor n - 1) of the fitting halves
	nf := half * chains
	mean := make([]f64, dim, ta)
	for c in 0 ..< chains {for i in 0 ..< half {
			row := draws[(c * per + i) * dim:][:dim]
			for j in 0 ..< dim {mean[j] += row[j]}
		}}
	for &v in mean {v /= f64(nf)}
	l := make([]f64, dim * dim, ta)
	for c in 0 ..< chains {for i in 0 ..< half {
			row := draws[(c * per + i) * dim:][:dim]
			for a in 0 ..< dim {for b in 0 ..= a {
					l[a * dim + b] += (row[a] - mean[a]) * (row[b] - mean[b])
				}}
		}}
	for a in 0 ..< dim {for b in 0 ..= a {
			l[a * dim + b] /= f64(nf - 1)
			l[b * dim + a] = l[a * dim + b]
		}}
	if !la.chol_factor(l, dim) {return}
	log_det := 0.0
	for j in 0 ..< dim {log_det += math.ln(l[j * dim + j])}
	lnorm := -0.5 * f64(dim) * math.ln(2 * math.PI) - log_det

	// log proposal density: z = L⁻¹(x - mean)
	z := make([]f64, dim, ta)
	log_g :: proc(x, mean, l, z: []f64, dim: int, lnorm: f64) -> f64 {
		for j in 0 ..< dim {z[j] = x[j] - mean[j]}
		la.lower_solve(l, dim, z)
		q := 0.0
		for v in z {q += v * v}
		return lnorm - 0.5 * q
	}

	// the bridge half: log posterior kernel and log proposal at each draw
	np := n1 * chains
	n2 := np
	q11 := make([]f64, np, ta)
	q12 := make([]f64, np, ta)
	for c in 0 ..< chains {for i in 0 ..< n1 {
			row := draws[(c * per + half + i) * dim:][:dim]
			k := c * n1 + i
			q11[k] = f(row, nil, data)
			q12[k] = log_g(row, mean, l, z, dim, lnorm)
			if math.is_nan(q11[k]) || math.is_inf(q11[k], 1) {return}
		}}
	// proposal draws
	q21 := make([]f64, n2, ta)
	q22 := make([]f64, n2, ta)
	x := make([]f64, dim, ta)
	e := make([]f64, dim, ta)
	for k in 0 ..< n2 {
		for &v in e {v = rand.norm_float64()}
		q := 0.0
		for a in 0 ..< dim {
			s := mean[a]
			for b in 0 ..= a {s += l[a * dim + b] * e[b]}
			x[a] = s
			q += e[a] * e[a]
		}
		q22[k] = lnorm - 0.5 * q
		q21[k] = f(x, nil, data)
		if math.is_nan(q21[k]) || math.is_inf(q21[k], 1) {return}
	}

	// the effective size of the bridge half: median over coordinates
	chain_rows := make([][]f64, chains, ta)
	for &cr in chain_rows {cr = make([]f64, n1, ta)}
	ess := make([]f64, dim, ta)
	for j in 0 ..< dim {
		for c in 0 ..< chains {for i in 0 ..< n1 {chain_rows[c][i] = draws[(c * per + half + i) * dim + j]}}
		ess[j] = ess_mean(chain_rows)
		if math.is_nan(ess[j]) {ess[j] = f64(np)}
	}
	slice.sort(ess)
	neff := ess[dim / 2] if dim % 2 == 1 else 0.5 * (ess[dim / 2 - 1] + ess[dim / 2])
	neff = clamp(neff, 1, f64(np))

	// the fixed point: r = mean_g[l2 / (s1 l2 + s2 r)] / mean_p[1 / (s1 l1 + s2 r)]
	// with l = p / g, on the log scale around the median of log l1
	l1 := make([]f64, np, ta)
	l2 := make([]f64, n2, ta)
	for k in 0 ..< np {l1[k] = q11[k] - q12[k]}
	for k in 0 ..< n2 {l2[k] = q21[k] - q22[k]}
	sorted := slice.clone(l1, ta)
	slice.sort(sorted)
	lstar := sorted[np / 2] if np % 2 == 1 else 0.5 * (sorted[np / 2 - 1] + sorted[np / 2])
	ls1 := math.ln(neff / (neff + f64(n2)))
	ls2 := math.ln(f64(n2) / (neff + f64(n2)))
	num := make([]f64, n2, ta)
	den := make([]f64, np, ta)
	lr := 0.0 // log r, relative to lstar
	converged := false
	for it in 1 ..= 1000 {
		for k in 0 ..< n2 {
			v := l2[k] - lstar
			num[k] = v - _logaddexp(ls1 + v, ls2 + lr)
		}
		for k in 0 ..< np {
			den[k] = -_logaddexp(ls1 + l1[k] - lstar, ls2 + lr)
		}
		nlr := (_lse(num) - math.ln(f64(n2))) - (_lse(den) - math.ln(f64(np)))
		res.iterations = it
		if math.is_nan(nlr) || math.is_inf(nlr) {return}
		if abs(nlr - lr) <= 1e-10 * max(1, abs(nlr + lstar)) {
			lr = nlr
			converged = true
			break
		}
		lr = nlr
	}
	if !converged {return}
	res.log_evidence = lr + lstar

	// relative mean-square error: f1 on the proposal draws, f2 on the
	// posterior draws, with s1, s2 from the raw counts
	ss1 := math.ln(f64(np) / f64(np + n2))
	ss2 := math.ln(f64(n2) / f64(np + n2))
	f1 := make([]f64, n2, ta)
	for k in 0 ..< n2 {
		lp := q21[k] - res.log_evidence
		f1[k] = math.exp(lp - _logaddexp(ss1 + lp, ss2 + q22[k]))
	}
	f2c := make([][]f64, chains, ta)
	f2 := make([]f64, np, ta)
	for c in 0 ..< chains {
		f2c[c] = f2[c * n1:][:n1]
	}
	for k in 0 ..< np {
		lp := q11[k] - res.log_evidence
		f2[k] = math.exp(q12[k] - _logaddexp(ss1 + lp, ss2 + q12[k]))
	}
	m1, v1 := _mean_var(f1)
	m2, v2 := _mean_var(f2)
	ess2 := ess_mean(f2c)
	if math.is_nan(ess2) || !(ess2 > 0) {ess2 = f64(np)}
	re2 := v1 / (m1 * m1) / f64(n2) + v2 / (m2 * m2) / ess2
	res.rel_error = math.sqrt(re2)
	return res, true
}

@(private = "file")
_logaddexp :: proc(a, b: f64) -> f64 {
	m := max(a, b)
	if math.is_inf(m, -1) {return m}
	return m + math.log1p(math.exp(min(a, b) - m))
}

// mean and variance (divisor n - 1)
@(private = "file")
_mean_var :: proc(x: []f64) -> (m, v: f64) {
	for t in x {m += t}
	m /= f64(len(x))
	for t in x {v += (t - m) * (t - m)}
	return m, v / f64(len(x) - 1)
}
