package stats

import w "../core"
import la "../linalg"
import "core:math"

// One-way MANOVA and Box's M test of equal covariance matrices.

// The four MANOVA test statistics, from the eigenvalues λ of E⁻¹H (H the
// between-groups and E the within-groups cross-product matrix).
Manova_Statistic :: enum {
	Pillai, // Pillai's trace Σ λ/(1 + λ): the most robust, R's default
	Wilks, // Wilks' lambda Π 1/(1 + λ); small values reject
	Hotelling_Lawley, // Hotelling-Lawley trace Σ λ
	Roy, // Roy's largest root max λ; its F is an upper bound, so p is a lower bound
}

Manova_Test :: struct {
	value:     f64, // the statistic itself
	statistic: f64, // its F approximation
	df1, df2:  f64,
	p_value:   f64,
}

Manova_Result :: struct {
	tests:         [Manova_Statistic]Manova_Test,
	df_hypothesis: f64, // groups - 1
	df_error:      f64, // observations - groups
}

// One-way MANOVA: do the mean vectors of the groups differ? groups[g][i]
// is observation i of group g, every row the same length p. All four
// statistics are given with the F approximations of R's summary.manova
// (Rao's F for Wilks' lambda; Pillai-Samson for the Hotelling-Lawley
// trace, where SAS and statsmodels use McKeon's approximation when
// observations - groups > p + 1, so their F and p differ slightly).
//
// Needs two groups, each non-empty, and a nonsingular within-groups matrix
// (at least p + groups observations).
manova_oneway :: proc(groups: [][][]f64) -> (res: Manova_Result, ok: bool) {
	k := len(groups)
	if k < 2 {return {}, false}
	p := 0
	ntot := 0
	for g in groups {
		if len(g) == 0 {return {}, false}
		gp := _mv_columns(g) or_return
		if p == 0 {p = gp}
		if gp != p {return {}, false}
		ntot += len(g)
	}
	if ntot - k < p {return {}, false}
	w.TEMP_GUARD()
	c := groups[0][0]
	e := make([]f64, p * p, context.temp_allocator)
	h := make([]f64, p * p, context.temp_allocator)
	means := make([][]f64, k, context.temp_allocator)
	grand := make([]f64, p, context.temp_allocator)
	for g, gi in groups {
		m, s := _mv_moments(g, c, p)
		means[gi] = m
		f := f64(len(g) - 1)
		for i in 0 ..< p * p {e[i] += f * s[i]}
		for j in 0 ..< p {grand[j] += f64(len(g)) * m[j]}
	}
	for j in 0 ..< p {grand[j] /= f64(ntot)}
	for m, gi in means {
		f := f64(len(groups[gi]))
		for i in 0 ..< p {for j in 0 ..< p {h[i * p + j] += f * (m[i] - grand[i]) * (m[j] - grand[j])}}
	}
	// λ: eigenvalues of L⁻¹ H L⁻ᵀ, E = L Lᵀ
	l := _cholesky(e, p) or_return
	a := make([]f64, p * p, context.temp_allocator)
	copy(a, h)
	la.lower_solve_matrix(l, p, a, p) // a = L⁻¹ H
	for i in 0 ..< p {la.lower_solve(l, p, a[i * p:][:p])} 	// a = L⁻¹ H L⁻ᵀ
	am := la.Matrix(f64) {
		rows      = p,
		cols      = p,
		data      = a,
		allocator = context.temp_allocator,
	}
	lam, _, eig_ok := la.eigh(&am, allocator = context.temp_allocator)
	if !eig_ok {return}

	q := f64(k - 1)
	dfe := f64(ntot - k)
	res.df_hypothesis, res.df_error = q, dfe
	fp := f64(p)
	s := min(fp, q)
	mm := 0.5 * (abs(fp - q) - 1)
	nn := 0.5 * (dfe - fp - 1)

	pil, hl, roy, lw := 0.0, 0.0, 0.0, 0.0
	for v in lam {
		x := max(v, 0)
		pil += x / (1 + x)
		hl += x
		roy = max(roy, x)
		lw += math.log1p(x)
	}
	{
		t1 := 2 * mm + s + 1
		t2 := 2 * nn + s + 1
		res.tests[.Pillai] = {pil, (t2 / t1 * pil) / (s - pil), s * t1, s * t2, 0}
	}
	{
		wilks := math.exp(-lw)
		t1 := dfe - 0.5 * (fp - q + 1)
		t2 := (fp * q - 2) / 4
		t3 := fp * fp + q * q - 5
		t3 = math.sqrt((fp * q * fp * q - 4) / t3) if t3 > 0 else 1
		// Λ^(-1/t) - 1 = expm1(Σ log(1 + λ) / t)
		df2 := t1 * t3 - 2 * t2
		res.tests[.Wilks] = {wilks, expm1(lw / t3) * df2 / (fp * q), fp * q, df2, 0}
	}
	{
		t1 := 2 * mm + s + 1
		t2 := 2 * (s * nn + 1)
		res.tests[.Hotelling_Lawley] = {hl, t2 * hl / s / s / t1, s * t1, t2, 0}
	}
	{
		t1 := max(fp, q)
		t2 := dfe - t1 + q
		res.tests[.Roy] = {roy, t2 * roy / t1, t1, t2, 0}
	}
	for &t in res.tests {
		if t.statistic >= 0 && t.df1 > 0 && t.df2 > 0 {
			t.p_value = fisher_f_sf(Fisher_F{t.df1, t.df2}, t.statistic)
		} else {
			t.p_value = math.nan_f64()
		}
	}
	return res, true
}

// Result of Box's M test.
Box_M_Result :: struct {
	m:         f64, // Box's M: (N - k) ln|S_pooled| - Σ (n_g - 1) ln|S_g|
	chi2:      f64, // the chi-squared approximation (1 - c1) M
	df_chi2:   f64,
	p_chi2:    f64,
	statistic: f64, // Box's F approximation
	df1, df2:  f64,
	p_value:   f64, // from the F approximation
}

// Box's M test: are the covariance matrices of the groups equal?
// groups[g][i] is observation i of group g, every row the same length p.
// Gives Box's chi-squared and F approximations (statsmodels'
// test_cov_oneway; R's biotools::boxM gives the chi-squared one). Very
// sensitive to non-normality: a small p-value may reflect heavy tails
// rather than unequal covariances.
//
// Needs two groups, each with more observations than variables and a
// nonsingular covariance.
box_m :: proc(groups: [][][]f64) -> (res: Box_M_Result, ok: bool) {
	k := len(groups)
	if k < 2 {return {}, false}
	p := 0
	ntot := 0
	for g in groups {
		gp := _mv_columns(g) or_return
		if p == 0 {p = gp}
		if gp != p || len(g) <= p {return {}, false}
		ntot += len(g)
	}
	w.TEMP_GUARD()
	c := groups[0][0]
	pooled := make([]f64, p * p, context.temp_allocator)
	sum_ld := 0.0
	c1s, c2s := 0.0, 0.0
	for g in groups {
		_, s := _mv_moments(g, c, p)
		f := f64(len(g) - 1)
		for i in 0 ..< p * p {pooled[i] += f * s[i]}
		sum_ld += f * (_logdet_spd(s, p) or_return)
		c1s += 1 / f
		c2s += 1 / (f * f)
	}
	fe := f64(ntot - k)
	for i in 0 ..< p * p {pooled[i] /= fe}
	stat0 := fe * (_logdet_spd(pooled, p) or_return) - sum_ld
	fp, fk := f64(p), f64(k)
	c1 := (c1s - 1 / fe) * (2 * fp * fp + 3 * fp - 1) / (6 * (fp + 1) * (fk - 1))
	a1 := (fk - 1) * fp * (fp + 1) / 2
	res.m = stat0
	res.chi2 = (1 - c1) * stat0
	res.df_chi2 = a1
	res.p_chi2 = chi_squared_sf(Chi_Squared{a1}, res.chi2)

	c2 := (c2s - 1 / (fe * fe)) * (fp - 1) * (fp + 2) / (6 * (fk - 1))
	a2 := (a1 + 2) / abs(c2 - c1 * c1)
	if c2 > c1 * c1 {
		res.statistic = (1 - c1 - a1 / a2) / a1 * stat0
	} else {
		t := (1 - c1 + 2 / a2) / a2 * stat0
		res.statistic = a2 / a1 * t / (1 + t)
	}
	res.df1, res.df2 = a1, a2
	res.p_value = fisher_f_sf(Fisher_F{a1, a2}, res.statistic)
	return res, true
}

// ln det of a symmetric positive definite matrix
@(private)
_logdet_spd :: proc(a: []f64, p: int) -> (ld: f64, ok: bool) {
	l := _cholesky(a, p) or_return
	for j in 0 ..< p {ld += 2 * math.ln(l[j * p + j])}
	return ld, true
}
