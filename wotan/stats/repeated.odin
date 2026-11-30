package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Repeated measures: every subject is measured under every condition.
// Friedman's rank test and Kendall's W, Page's trend test, and the
// repeated-measures ANOVA with Mauchly's sphericity test and the
// Greenhouse-Geisser and Huynh-Feldt corrections.

// ---------------------------------------------------------------------------
// Friedman and Kendall's W

Friedman_Result :: struct {
	statistic: f64, // Friedman's chi-squared, corrected for ties
	p_value:   f64,
	df:        f64, // conditions - 1
	kendall_w: f64, // Kendall's coefficient of concordance, statistic / (n (k - 1))
}

// Friedman test: do k conditions differ, judged by the ranks within each
// subject? x[i][j] is subject i under condition j (every row the same
// length). The values are ranked within each row (ties share the mean
// rank), the statistic is corrected for ties and compared with chi-squared
// on k - 1 degrees of freedom (scipy's friedmanchisquare, R's
// friedman.test). kendall_w is Kendall's W of agreement between the
// subjects, from 0 (none) to 1 (all rank the conditions alike), with the
// same tie correction.
//
// Needs two subjects and two conditions. Rows that are all ties everywhere
// give a NaN statistic.
friedman :: proc(x: [][]f64) -> (res: Friedman_Result, ok: bool) {
	n := len(x)
	if n < 2 {return {}, false}
	k := len(x[0])
	if k < 2 {return {}, false}
	for row in x {if len(row) != k || !_all_finite(row) {return {}, false}}
	w.TEMP_GUARD()
	ranks := make([]f64, k, context.temp_allocator)
	sums := make([]f64, k, context.temp_allocator)
	ties := 0.0
	for row in x {
		ties += _rank(row, ranks)
		for r, j in ranks {sums[j] += r}
	}
	nf, kf := f64(n), f64(k)
	// Σ (R_j - n (k + 1) / 2)² holds the digits Σ R_j² - n² k (k + 1)² / 4 loses
	ss := 0.0
	for s in sums {
		d := s - nf * (kf + 1) / 2
		ss += d * d
	}
	c := 1 - ties / (nf * kf * (kf * kf - 1))
	res.statistic = 12 * ss / (nf * kf * (kf + 1)) / c
	res.df = kf - 1
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, res.statistic)
	res.kendall_w = res.statistic / (nf * (kf - 1))
	if c <= 0 {
		res.statistic, res.p_value, res.kendall_w = math.nan_f64(), math.nan_f64(), math.nan_f64()
	}
	return res, true
}

// ---------------------------------------------------------------------------
// Page's trend test

// Page's L test for an ordered trend across k conditions: x[i][j] is
// subject i under condition j, the columns in the predicted order of
// increasing values (or give predicted_ranks, a permutation of 1 ..= k, the
// predicted rank of each column). L = Σ_j predicted_rank_j × (sum of the
// within-row ranks of column j); large L supports the trend. The test is
// one-sided, against an increasing trend; reverse the predicted ranks for a
// decreasing one.
//
// Method Auto uses the exact null distribution when k <= 8 and the subjects
// are at most 20 (at most 12 when k > 3), otherwise the normal
// approximation (the rule of Page and scipy's page_trend_test). Exact works
// for up to 10 conditions and any number of subjects. The exact null
// distribution is that of the within-row ranks in random order, with each
// row's ties as observed: without ties it is Page's distribution (and
// scipy's), with ties it stays exact where scipy truncates a half-integer L
// and ignores the ties (its p-value can be several times too large). The
// normal approximation uses Page's mean and variance without a tie
// correction, as scipy.
//
// Needs two subjects and three conditions.
page_trend_test :: proc(
	x: [][]f64,
	predicted_ranks: []int = nil,
	method := Method.Auto,
) -> (
	res: Test_Result,
	ok: bool,
) {
	m := len(x)
	if m < 2 {return {}, false}
	n := len(x[0])
	if n < 3 {return {}, false}
	for row in x {if len(row) != n || !_all_finite(row) {return {}, false}}
	w.TEMP_GUARD()
	pred := make([]f64, n, context.temp_allocator)
	if predicted_ranks == nil {
		for j in 0 ..< n {pred[j] = f64(j + 1)}
	} else {
		if len(predicted_ranks) != n {return {}, false}
		seen := make([]bool, n, context.temp_allocator)
		for r, j in predicted_ranks {
			if r < 1 || r > n || seen[r - 1] {return {}, false}
			seen[r - 1] = true
			pred[j] = f64(r)
		}
	}
	// doubled ranks are integers (ties give halves)
	ranks := make([]f64, n, context.temp_allocator)
	r2 := make([]int, m * n, context.temp_allocator)
	l := 0.0
	for row, i in x {
		_ = _rank(row, ranks)
		for r, j in ranks {
			l += pred[j] * r
			r2[i * n + j] = int(2 * r)
		}
	}
	res.statistic = l

	exact: bool
	switch method {
	case .Exact:
		if n > 10 {return {}, false}
		exact = true
	case .Asymptotic:
		exact = false
	case .Auto:
		exact = !(n > 8 || (m > 12 && n > 3) || m > 20)
	}
	mf, nf := f64(m), f64(n)
	if !exact {
		e0 := mf * nf * (nf + 1) * (nf + 1) / 4
		v0 := mf * nf * nf * (nf + 1) * (nf * nf - 1) / 144
		res.p_value = normal_sf(STANDARD_NORMAL, (l - e0) / math.sqrt(v0))
		return res, true
	}
	ipred := make([]int, n, context.temp_allocator)
	for v, j in pred {ipred[j] = int(v)}
	res.p_value = _page_exact_sf(r2, ipred, m, n, int(2 * l))
	return res, true
}

// P(2L >= l2) under the null that the ranks of each row are in random
// order: for each row the distribution of 2 Σ pred_j r_π(j) over all k!
// orderings of its (doubled) ranks, so ties count as observed, then the
// convolution over the rows (Odeh 1977 without ties). Rows with the same
// ranks share one enumeration. Every probability is a sum of positive
// terms, so the far tail keeps its relative accuracy.
@(private)
_page_exact_sf :: proc(r2, pred: []int, m, k, l2: int) -> f64 {
	_Row_Dist :: struct {
		key:  []int,
		lo:   int,
		prob: []f64,
	}
	cache := make([dynamic]_Row_Dist, 0, context.temp_allocator)
	perm := make([]int, k, context.temp_allocator)
	c := make([]int, k, context.temp_allocator)
	dot :: proc(p, pred: []int) -> int {
		s := 0
		for v, i in p {s += pred[i] * v}
		return s
	}
	row_dist :: proc(key, pred, perm, c: []int) -> _Row_Dist {
		k := len(key)
		// range: smallest and largest dot product (rearrangement inequality)
		ps := slice.clone(pred, context.temp_allocator)
		slice.sort(ps)
		lo, hi := 0, 0
		for i in 0 ..< k {
			lo += ps[i] * key[k - 1 - i]
			hi += ps[i] * key[i]
		}
		counts := make([]f64, hi - lo + 1, context.temp_allocator)
		copy(perm, key)
		for &v in c {v = 0}
		counts[dot(perm, pred) - lo] += 1
		total := 1.0
		// Heap's algorithm over all k! orderings
		i := 0
		for i < k {
			if c[i] < i {
				if i % 2 == 0 {
					perm[0], perm[i] = perm[i], perm[0]
				} else {
					perm[c[i]], perm[i] = perm[i], perm[c[i]]
				}
				counts[dot(perm, pred) - lo] += 1
				total += 1
				c[i] += 1
				i = 0
			} else {
				c[i] = 0
				i += 1
			}
		}
		for &v in counts {v /= total}
		return {key, lo, counts}
	}
	dist := []f64{1}
	lo_sum := 0
	for i in 0 ..< m {
		key := slice.clone(r2[i * k:(i + 1) * k], context.temp_allocator)
		slice.sort(key)
		rd: ^_Row_Dist
		for &e in cache {if slice.equal(e.key, key) {rd = &e; break}}
		if rd == nil {
			append(&cache, row_dist(key, pred, perm, c))
			rd = &cache[len(cache) - 1]
		}
		next := make([]f64, len(dist) + len(rd.prob) - 1, context.temp_allocator)
		for u, a in dist {
			if u == 0 {continue}
			for v, b in rd.prob {next[a + b] += u * v}
		}
		dist = next
		lo_sum += rd.lo
	}
	from := l2 - lo_sum
	if from <= 0 {return 1}
	sf := 0.0
	for j := len(dist) - 1; j >= from; j -= 1 {sf += dist[j]}
	return min(sf, 1)
}

// ---------------------------------------------------------------------------
// repeated-measures ANOVA

// One term of a repeated-measures ANOVA: a within-subject factor or an
// interaction of them, tested against its interaction with the subjects.
Rm_Term :: struct {
	name:                    string, // factor name, "a:b" for an interaction
	df:                      f64, // numerator degrees of freedom
	df2:                     f64, // denominator (error) degrees of freedom, df (subjects - 1)
	sum_sq:                  f64,
	sum_sq_error:            f64, // sum of squares of the term-by-subject interaction
	f:                       f64,
	p_value:                 f64, // assuming sphericity
	gg_epsilon:              f64, // Greenhouse-Geisser epsilon, 1 / df ..= 1
	hf_epsilon:              f64, // Huynh-Feldt epsilon as computed; may exceed 1
	p_gg:                    f64, // p-value with both df scaled by gg_epsilon
	p_hf:                    f64, // with both df scaled by min(hf_epsilon, 1)
	mauchly_w:               f64, // Mauchly's W; NaN for a 1-df term or too few subjects
	mauchly_p:               f64, // p-value of Mauchly's test of sphericity
	partial_eta_squared:     f64, // sum_sq / (sum_sq + sum_sq_error)
	generalized_eta_squared: f64, // sum_sq / (sum_sq + all error sums incl. subjects)
}

Rm_Anova_Result :: struct {
	terms:       []Rm_Term,
	n_subjects:  int,
	ss_subjects: f64, // sum of squares between the subjects
}

// Repeated-measures ANOVA: y[i] is measured on subject subject[i] in the
// cell given by within[f][i], the level of within-subject factor f (any
// non-negative integers). Every subject needs exactly one value in every
// cell (balanced design); with aggregate, several values in a cell are
// averaged first (statsmodels' aggregate_func = "mean"). The terms are every
// factor and interaction, in order of size, then in the order of the
// factors (a, b, a:b), as statsmodels' AnovaRM; F, degrees of freedom and
// p-values match it.
//
// Each term also carries the sphericity diagnostics of R's car::Anova and
// afex: Mauchly's test (with R's mauchly.test correction term), the
// Greenhouse-Geisser epsilon and the Huynh-Feldt epsilon, with p-values
// whose degrees of freedom are scaled by them. With within-subject factors
// only, the Huynh-Feldt epsilon is ((n) p ε_GG - 2) / (p (n - 1 - p ε_GG))
// for n subjects and p = df, which is also Lecoutre's corrected form; it is
// reported as computed and capped at 1 for p_hf. A term with one degree of
// freedom is always spherical: both epsilons are 1 and Mauchly's W is NaN.
//
// Needs two subjects, every factor with two or more levels, finite y.
anova_rm :: proc(
	y: []f64,
	subject: []int,
	within: [][]int,
	names: []string,
	aggregate := false,
	allocator := context.allocator,
) -> (
	res: Rm_Anova_Result,
	ok: bool,
) {
	n_obs := len(y)
	nf := len(within)
	if nf == 0 || nf > 16 || len(names) != nf || len(subject) != n_obs || !_all_finite(y) {
		return {}, false
	}
	for f in within {if len(f) != n_obs {return {}, false}}
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	// dense codes of subjects and levels
	subj, ns := _rm_dense(subject) or_return
	if ns < 2 {return {}, false}
	levels := make([]int, nf, context.temp_allocator)
	codes := make([][]int, nf, context.temp_allocator)
	for f, j in within {
		codes[j], levels[j] = _rm_dense(f) or_return
		if levels[j] < 2 {return {}, false}
	}
	nc := 1
	for l in levels {nc *= l}
	if nc > 1 << 20 {return {}, false}

	// cell means Y[subject][cell], cell index row-major over the factors
	cn := _center(y)
	sums := make([]f64, ns * nc, context.temp_allocator)
	cnt := make([]int, ns * nc, context.temp_allocator)
	for v, i in y {
		cell := 0
		for j in 0 ..< nf {cell = cell * levels[j] + codes[j][i]}
		at := subj[i] * nc + cell
		sums[at] += _dev(cn, v)
		cnt[at] += 1
	}
	for c, i in cnt {
		if c == 0 || (c > 1 && !aggregate) {return {}, false}
		sums[i] /= f64(c)
	}

	// orthonormal Helmert contrasts of each factor: helm[j][level][c]
	helm := make([][][]f64, nf, context.temp_allocator)
	for l, j in levels {
		h := make([][]f64, l, context.temp_allocator)
		for lv in 0 ..< l {h[lv] = make([]f64, l - 1, context.temp_allocator)}
		for c in 1 ..< l {
			s := 1 / math.sqrt(f64(c * (c + 1)))
			for lv in 0 ..< c {h[lv][c - 1] = s}
			h[c][c - 1] = -f64(c) * s
		}
		helm[j] = h
	}

	terms := make([dynamic]u32, 0, context.temp_allocator)
	for size in 1 ..= nf {_anova_masks(&terms, nf, size, 0, 0, 0)}
	nt := len(terms)

	// subjects: the mean of each subject's cells, scaled so its squares are SS
	nsf := f64(ns)
	ss_subj := 0.0
	{
		z := make([]f64, ns, context.temp_allocator)
		zm := 0.0
		for i in 0 ..< ns {
			s := 0.0
			for c in 0 ..< nc {s += sums[i * nc + c]}
			z[i] = s / math.sqrt(f64(nc))
			zm += z[i]
		}
		zm /= nsf
		for v in z {ss_subj += (v - zm) * (v - zm)}
	}

	res.n_subjects = ns
	res.ss_subjects = ss_subj
	res.terms = make([]Rm_Term, nt, allocator)
	digits := make([]int, nf, context.temp_allocator)
	err_total := ss_subj
	for t, ti in terms {
		// transformed data Z = Y M for the term's contrast matrix M (Kronecker
		// product of Helmert contrasts for the term's factors and 1/√l
		// averages over the others)
		p := 1
		for j in 0 ..< nf {if t & (u32(1) << uint(j)) != 0 {p *= levels[j] - 1}}
		mrow := make([]f64, nc * p, context.temp_allocator) // M[cell][q]
		for cell in 0 ..< nc {
			r := cell
			for j := nf - 1; j >= 0; j -= 1 {
				digits[j] = r % levels[j]
				r /= levels[j]
			}
			for q in 0 ..< p {
				v := 1.0
				rq := q
				for j := nf - 1; j >= 0; j -= 1 {
					if t & (u32(1) << uint(j)) != 0 {
						d := levels[j] - 1
						v *= helm[j][digits[j]][rq % d]
						rq /= d
					} else {
						v /= math.sqrt(f64(levels[j]))
					}
				}
				mrow[cell * p + q] = v
			}
		}
		z := make([]f64, ns * p, context.temp_allocator)
		for i in 0 ..< ns {
			for cell in 0 ..< nc {
				yv := sums[i * nc + cell]
				for q in 0 ..< p {z[i * p + q] += yv * mrow[cell * p + q]}
			}
		}
		// effect from the column means, error from the centred columns
		means := make([]f64, p, context.temp_allocator)
		for i in 0 ..< ns {for q in 0 ..< p {means[q] += z[i * p + q]}}
		ss_eff := 0.0
		for &m in means {
			m /= nsf
			ss_eff += nsf * m * m
		}
		for i in 0 ..< ns {for q in 0 ..< p {z[i * p + q] -= means[q]}}
		// S = Z'Z / (n - 1)
		s := make([]f64, p * p, context.temp_allocator)
		for i in 0 ..< ns {
			for a in 0 ..< p {
				za := z[i * p + a]
				for b in a ..< p {s[a * p + b] += za * z[i * p + b]}
			}
		}
		for a in 0 ..< p {
			for b in a ..< p {
				s[a * p + b] /= nsf - 1
				s[b * p + a] = s[a * p + b]
			}
		}
		tr, tr2 := 0.0, 0.0
		for a in 0 ..< p {tr += s[a * p + a]}
		for v in s {tr2 += v * v}
		ss_err := tr * (nsf - 1)
		err_total += ss_err

		pf := f64(p)
		e := &res.terms[ti]
		e.name = _anova_term_name(t, names, allocator)
		e.df = pf
		e.df2 = pf * (nsf - 1)
		e.sum_sq = ss_eff
		e.sum_sq_error = ss_err
		e.f = (ss_eff / e.df) / (ss_err / e.df2)
		e.p_value = fisher_f_sf(Fisher_F{e.df, e.df2}, e.f)
		e.partial_eta_squared = ss_eff / (ss_eff + ss_err)
		nan := math.nan_f64()
		if p == 1 {
			e.gg_epsilon, e.hf_epsilon = 1, 1
			e.p_gg, e.p_hf = e.p_value, e.p_value
			e.mauchly_w, e.mauchly_p = nan, nan
			continue
		}
		gg := tr * tr / (pf * tr2)
		hf := (nsf * pf * gg - 2) / (pf * (nsf - 1 - pf * gg))
		e.gg_epsilon, e.hf_epsilon = gg, hf
		hf_used := hf
		if !(hf_used <= 1) || nsf - 1 - pf * gg <= 0 {hf_used = 1}
		e.p_gg = fisher_f_sf(Fisher_F{e.df * gg, e.df2 * gg}, e.f)
		e.p_hf = fisher_f_sf(Fisher_F{e.df * hf_used, e.df2 * hf_used}, e.f)
		e.mauchly_w, e.mauchly_p = _mauchly(s, p, nsf - 1)
	}
	for &e in res.terms {
		e.generalized_eta_squared = e.sum_sq / (e.sum_sq + err_total)
	}
	return res, true
}

// anova_rm on a DataFrame in long format: one row per measurement, with the
// numeric `response`, the `subject` id and one column per within-subject
// factor (String, Int or Bool). Rows with a null in any of them are left
// out.
//
//     r, _ := stats.anova_rm_from_df(&df, "rt", "subject", {"cue", "target"})
//     defer stats.anova_rm_destroy(&r)
anova_rm_from_df :: proc(
	df: ^w.DataFrame,
	response, subject: string,
	within: []string,
	aggregate := false,
	allocator := context.allocator,
) -> (
	res: Rm_Anova_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	cv := _numeric_column(df, response) or_return
	sc, _ := _group_codes(df, subject, context.temp_allocator) or_return
	nf := len(within)
	codes := make([][]int, nf, context.temp_allocator)
	for name, j in within {
		codes[j], _ = _group_codes(df, name, context.temp_allocator) or_return
	}
	y := make([dynamic]f64, 0, context.temp_allocator)
	s := make([dynamic]int, 0, context.temp_allocator)
	fl := make([][dynamic]int, nf, context.temp_allocator)
	for &l in fl {l = make([dynamic]int, 0, context.temp_allocator)}
	rows: for i in 0 ..< cv.len {
		v, null := w.column_at_numeric(cv, i)
		if null || sc[i] < 0 {continue}
		for j in 0 ..< nf {if codes[j][i] < 0 {continue rows}}
		append(&y, v)
		append(&s, sc[i])
		for j in 0 ..< nf {append(&fl[j], codes[j][i])}
	}
	fs := make([][]int, nf, context.temp_allocator)
	for l, j in fl {fs[j] = l[:]}
	return anova_rm(y[:], s[:], fs, within, aggregate, allocator)
}

anova_rm_destroy :: proc(r: ^Rm_Anova_Result, allocator := context.allocator) {
	for e in r.terms {delete(e.name, allocator)}
	delete(r.terms, allocator)
	r^ = {}
}

// A table of the terms: F test, the corrected p-values and Mauchly's test.
anova_rm_summary :: proc(r: ^Rm_Anova_Result, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	fmt.sbprintf(&b, "Repeated-measures ANOVA, %d subjects\n", r.n_subjects)
	width := 4
	for e in r.terms {width = max(width, len(e.name))}
	fmt.sbprintf(
		&b,
		"%-*s %10s %7s %8s %10s %10s %10s %7s %7s %9s %10s\n",
		width,
		"Term",
		"F",
		"Num DF",
		"Den DF",
		"Pr > F",
		"Pr > F GG",
		"Pr > F HF",
		"GG eps",
		"HF eps",
		"Mauchly W",
		"Mauchly p",
	)
	for e in r.terms {
		fmt.sbprintf(
			&b,
			"%-*s %10.4f %7.0f %8.0f %10.4g %10.4g %10.4g %7.4f %7.4f %9.4f %10.4g\n",
			width,
			e.name,
			e.f,
			e.df,
			e.df2,
			e.p_value,
			e.p_gg,
			e.p_hf,
			e.gg_epsilon,
			e.hf_epsilon,
			e.mauchly_w,
			e.mauchly_p,
		)
	}
	return strings.to_string(b)
}

// dense codes 0 ..< count of non-negative integer labels, in sorted order
@(private)
_rm_dense :: proc(v: []int) -> (codes: []int, count: int, ok: bool) {
	u := slice.clone(v, context.temp_allocator)
	slice.sort(u)
	u = slice.unique(u)
	if len(u) > 0 && u[0] < 0 {return nil, 0, false}
	codes = make([]int, len(v), context.temp_allocator)
	for x, i in v {codes[i], _ = slice.binary_search(u, x)}
	return codes, len(u), true
}

// Mauchly's W of the p × p covariance s with `df` residual degrees of
// freedom, and its p-value as R's mauchly.test (chi-squared with the
// second-order correction). NaN when df < p (s is singular).
@(private)
_mauchly :: proc(s: []f64, p: int, df: f64) -> (wst, pval: f64) {
	pf := f64(p)
	if df < pf {return math.nan_f64(), math.nan_f64()}
	// log det by Cholesky
	l := slice.clone(s, context.temp_allocator)
	logdet := 0.0
	tr := 0.0
	for a in 0 ..< p {tr += s[a * p + a]}
	for j in 0 ..< p {
		d := l[j * p + j]
		for k in 0 ..< j {d -= l[j * p + k] * l[j * p + k]}
		if d <= 0 {return 0, 0}
		d = math.sqrt(d)
		l[j * p + j] = d
		logdet += 2 * math.ln(d)
		for i in j + 1 ..< p {
			v := l[i * p + j]
			for k in 0 ..< j {v -= l[i * p + k] * l[j * p + k]}
			l[i * p + j] = v / d
		}
	}
	logw := logdet - pf * math.ln(tr / pf)
	rho := 1 - (2 * pf * pf + pf + 2) / (6 * pf * df)
	w2 :=
		(pf + 2) *
		(pf - 1) *
		(pf - 2) *
		(2 * pf * pf * pf + 6 * pf * pf + 3 * pf + 2) /
		(288 * (df * pf * rho) * (df * pf * rho))
	z := -df * rho * logw
	f := pf * (pf + 1) / 2 - 1
	pr1 := chi_squared_sf(Chi_Squared{f}, z)
	pr2 := chi_squared_sf(Chi_Squared{f + 4}, z)
	return math.exp(logw), pr1 + w2 * (pr2 - pr1)
}
