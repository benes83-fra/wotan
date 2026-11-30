package stats

import w "../core"
import "core:math"
import "core:slice"

// Agreement between raters, and Dunn's post-hoc test after Kruskal-Wallis.
//
// Cohen's kappa compares two raters who classify the same subjects, Fleiss'
// kappa several raters (the same number for every subject), and
// Krippendorff's alpha any number of raters with missing ratings and
// nominal, ordinal, interval or ratio data. Each is 1 for perfect agreement,
// 0 for agreement as expected by chance and negative below that.

// Weights of a weighted kappa: how much a disagreement between categories
// i and j counts, from the category scores s (0, 1, ..., k - 1 unless
// given). None counts every disagreement fully (the unweighted kappa).
Kappa_Weights :: enum {
	None,
	Linear, // |s_i - s_j| / (s_max - s_min), Cicchetti-Allison
	Quadratic, // (s_i - s_j)² / (s_max - s_min)², Fleiss-Cohen
}

// Result of cohen_kappa.
Kappa_Result :: struct {
	kappa:      f64,
	std_error:  f64, // asymptotic standard error, for the confidence interval
	std_error0: f64, // standard error under kappa = 0, for the test
	statistic:  f64, // z = kappa / std_error0
	p_value:    f64,
	ci_low:     f64,
	ci_high:    f64,
	kappa_max:  f64, // largest unweighted kappa the margins allow
}

// Cohen's kappa for two raters, from the k x k table of their ratings
// (row-major: table[i * k + j] counts the subjects that the first rater put
// in category i and the second in j), with its standard errors, the z test
// of kappa = 0 and a confidence interval (Fleiss, Cohen and Everitt 1969),
// as statsmodels' cohens_kappa. scores, if given, are the k category
// scores of a weighted kappa, non-decreasing with s[k - 1] > s[0]. ok is
// false for a table that is not square with k >= 2, negative or non-finite
// counts, no subjects, invalid scores or confidence level. kappa is NaN
// when both raters use one and the same category for every subject.
cohen_kappa :: proc(
	table: []f64,
	weights := Kappa_Weights.None,
	scores: []f64 = nil,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Kappa_Result,
	ok: bool,
) {
	k := _square_side(table) or_return
	if k < 2 || !_valid_confidence(confidence) {return {}, false}
	if scores != nil {
		if len(scores) != k || !_all_finite(scores) {return {}, false}
		for i in 1 ..< k {if scores[i] < scores[i - 1] {return {}, false}}
		if !(scores[k - 1] > scores[0]) {return {}, false}
	}
	n: f64
	for v in table {n += v}
	if !(n > 0) {return {}, false}
	w.TEMP_GUARD()
	p := make([]f64, k * k, context.temp_allocator)
	for v, i in table {p[i] = v / n}
	row := make([]f64, k, context.temp_allocator)
	col := make([]f64, k, context.temp_allocator)
	for i in 0 ..< k {
		for j in 0 ..< k {
			row[i] += table[i * k + j]
			col[j] += table[i * k + j]
		}
	}
	// Agreement weights aw (the identity for the unweighted kappa) and
	// disagreement weights d = 1 - aw. With the counts r_i, c_j and t_ij:
	//     kappa = Σ d_ij (r_i c_j - n t_ij) / Σ d_ij r_i c_j,
	// whose numerator is exact for whole counts (observed minus chance
	// agreement would cancel near kappa = 0).
	aw := make([]f64, k * k, context.temp_allocator)
	num, den, dt, mx, rc: f64
	lo := scores[0] if scores != nil else 0
	span := (scores[k - 1] if scores != nil else f64(k - 1)) - lo
	for i in 0 ..< k {
		si := (scores[i] if scores != nil else f64(i)) - lo
		for j in 0 ..< k {
			d: f64 = 0 if i == j else 1
			if weights != .None {
				sj := (scores[j] if scores != nil else f64(j)) - lo
				d = abs(si - sj) / span
				if weights == .Quadratic {d *= d}
			}
			aw[i * k + j] = 1 - d
			rcij := row[i] * col[j]
			num += d * (rcij - n * table[i * k + j])
			den += d * rcij
			dt += d * table[i * k + j]
		}
		mx += min(row[i], col[i])
		rc += row[i] * col[i]
	}
	res.kappa_max = (n * mx - rc) / (n * n - rc)
	res.kappa = num / den
	omk := n * dt / den // 1 - kappa
	for i in 0 ..< k {row[i] /= n; col[i] /= n}
	wr := make([]f64, k, context.temp_allocator) // Σ_j col_j aw_ij
	wc := make([]f64, k, context.temp_allocator) // Σ_i row_i aw_ij
	for i in 0 ..< k {
		for j in 0 ..< k {
			wr[i] += col[j] * aw[i * k + j]
			wc[j] += row[i] * aw[i * k + j]
		}
	}
	// The variances (Fleiss, Cohen and Everitt 1969) as weighted variances
	// of the influence of one subject in cell (i, j), which cannot cancel
	// below zero: g = aw_ij - (wr_i + wc_j)(1 - kappa) weighted by p_ij, and
	// under kappa = 0, h = aw_ij - wr_i - wc_j weighted by row_i col_j.
	gm, hm: f64
	for i in 0 ..< k {
		for j in 0 ..< k {
			a := aw[i * k + j]
			gm += p[i * k + j] * (a - (wr[i] + wc[j]) * omk)
			hm += row[i] * col[j] * (a - wr[i] - wc[j])
		}
	}
	sg, sh: f64
	for i in 0 ..< k {
		for j in 0 ..< k {
			a := aw[i * k + j]
			g := a - (wr[i] + wc[j]) * omk - gm
			h := a - wr[i] - wc[j] - hm
			sg += p[i * k + j] * g * g
			sh += row[i] * col[j] * h * h
		}
	}
	// when a rater uses one category for every subject, kappa is 0 and both
	// variances are exactly 0 (the influence is constant); rounding would
	// leave about 1e-16 and a meaningless z
	if slice.max(row) == 1 || slice.max(col) == 1 {sg, sh = 0, 0}
	ope := den / (n * n) // 1 - chance agreement
	fac := 1 / (ope * ope * n)
	res.std_error = math.sqrt(sg * fac)
	res.std_error0 = math.sqrt(sh * fac)
	res.statistic = res.kappa / res.std_error0
	res.p_value = _p_normal(res.statistic, alternative)
	res.ci_low, res.ci_high = _ci(
		res.kappa,
		res.std_error,
		confidence,
		alternative,
		_upper_q_normal,
		nil,
	)
	return res, true
}

// Cohen's kappa of two DataFrame columns holding the ratings of the two
// raters (both String, or both Int / Bool); rows with a null in either are
// left out. The categories are those of paired_table, sorted, so a weighted
// kappa uses equally spaced scores in sorted order: numeric order for Int
// columns, alphabetical for String ones.
cohen_kappa_from_df :: proc(
	df: ^w.DataFrame,
	first, second: string,
	weights := Kappa_Weights.None,
	alternative := Alternative.Two_Sided,
	confidence := 0.95,
) -> (
	res: Kappa_Result,
	ok: bool,
) {
	w.TEMP_GUARD()
	t := paired_table(df, first, second, context.temp_allocator) or_return
	return cohen_kappa(t.counts, weights, nil, alternative, confidence)
}

// How fleiss_kappa defines agreement by chance.
Fleiss_Method :: enum {
	Fleiss, // from the overall shares of the categories (Fleiss 1971)
	Randolph, // all k categories equally likely (Randolph's free-marginal kappa)
}

// Result of fleiss_kappa.
Fleiss_Result :: struct {
	kappa:     f64,
	std_error: f64, // standard error under kappa = 0 (Fleiss, Nee and Landis 1979); NaN for Randolph
	statistic: f64, // z = kappa / std_error
	p_value:   f64,
}

// Fleiss' kappa for several raters. counts[i][j] is the number of raters
// who put subject i in category j; every subject needs the same number of
// raters, at least 2, and every row the same number k >= 2 of categories.
// The kappa is statsmodels' fleiss_kappa; the test of kappa = 0 uses the
// standard error under the null of Fleiss, Nee and Landis (1979), as R's
// irr::kappam.fleiss. kappa is NaN when all ratings fall in one category.
fleiss_kappa :: proc(
	counts: [][]f64,
	method := Fleiss_Method.Fleiss,
	alternative := Alternative.Two_Sided,
) -> (
	res: Fleiss_Result,
	ok: bool,
) {
	ns := len(counts)
	if ns == 0 {return {}, false}
	k := len(counts[0])
	if k < 2 {return {}, false}
	m: f64 // raters per subject
	for r, i in counts {
		if len(r) != k || !_valid_counts(r) {return {}, false}
		s: f64
		for v in r {s += v}
		if i == 0 {m = s} else if s != m {return {}, false}
	}
	if m < 2 {return {}, false}
	w.TEMP_GUARD()
	// with A = Σ x (x - 1) over all cells, S_j the category totals, B = Σ S_j²
	// and T = N m: kappa = (A T - B (m - 1)) / ((m - 1)(T² - B)), whose
	// numerator is exact for whole counts (a difference of proportions would
	// cancel near kappa = 0)
	pj := make([]f64, k, context.temp_allocator)
	a: f64
	for r in counts {
		for v, j in r {
			pj[j] += v
			a += v * (v - 1)
		}
	}
	nf := f64(ns)
	tt := nf * m
	b: f64
	for v in pj {b += v * v}
	for &v in pj {v /= tt}
	spq, spqq: f64
	for v in pj {
		q := 1 - v
		spq += v * q
		spqq += v * q * (q - v)
	}
	switch method {
	case .Fleiss:
		res.kappa = (a * tt - b * (m - 1)) / ((m - 1) * (tt * tt - b))
		// Σ p q = 1 - pe; var0 = 2 / (N m (m-1)) (spq² - spqq) / spq²
		res.std_error = math.sqrt(2 / (nf * m * (m - 1)) * (spq * spq - spqq)) / spq
	case .Randolph:
		// (k pbar - 1) / (k - 1) with pbar = A / (T (m - 1))
		res.kappa = (f64(k) * a - tt * (m - 1)) / (tt * (m - 1) * f64(k - 1))
		res.std_error = math.nan_f64()
	}
	res.statistic = res.kappa / res.std_error
	res.p_value = _p_normal(res.statistic, alternative)
	return res, true
}

// Fleiss' kappa from DataFrame columns, one per rater, each row a subject
// (all String, or all Int / Bool). Rows with a null in any of the columns
// are left out, since every subject needs the same number of raters.
fleiss_kappa_from_df :: proc(
	df: ^w.DataFrame,
	raters: []string,
	method := Fleiss_Method.Fleiss,
	alternative := Alternative.Two_Sided,
) -> (
	res: Fleiss_Result,
	ok: bool,
) {
	w.TEMP_GUARD()
	codes, k := _rater_codes(df, raters, false) or_return
	counts := make([dynamic][]f64, 0, len(codes), context.temp_allocator)
	rows: for r in codes {
		c := make([]f64, k, context.temp_allocator)
		for v in r {
			if v < 0 {continue rows}
			c[int(v)] += 1
		}
		append(&counts, c)
	}
	return fleiss_kappa(counts[:], method, alternative)
}

// Level of measurement of Krippendorff's alpha: how far apart two values
// c and k are (the squared distance δ²).
Alpha_Metric :: enum {
	Nominal, // 0 if equal, 1 otherwise
	Ordinal, // from the number of values between c and k
	Interval, // (c - k)²
	Ratio, // ((c - k) / (c + k))²; values must be >= 0
}

// Krippendorff's alpha. x[u] holds the values that the raters gave to unit
// u, NaN for a missing rating; rows may differ in length. Units with fewer
// than two values are left out, as alpha is computed from the pairs of
// values within units (Krippendorff 2011). For the nominal and ordinal
// metrics the values are category codes; ordinal uses only their order.
// ok is false for no units, an infinite value or, for Ratio, a negative
// one. alpha is NaN without pairable values or when all of them are equal.
krippendorff_alpha :: proc(x: [][]f64, metric := Alpha_Metric.Nominal) -> (alpha: f64, ok: bool) {
	if len(x) == 0 {return 0, false}
	for r in x {
		for v in r {
			if math.is_inf(v) {return 0, false}
			if metric == .Ratio && v < 0 {return 0, false}
		}
	}
	w.TEMP_GUARD()
	// distinct pairable values
	vals := make([dynamic]f64, 0, context.temp_allocator)
	for r in x {
		if _count_present(r) < 2 {continue}
		for v in r {if !math.is_nan(v) {append(&vals, v)}}
	}
	if len(vals) == 0 {return math.nan_f64(), true}
	slice.sort(vals[:])
	uniq := slice.unique(vals[:])
	v := len(uniq)
	// coincidence matrix o[c][k]
	o := make([]f64, v * v, context.temp_allocator)
	idx := make([dynamic]int, 0, context.temp_allocator)
	for r in x {
		mu := _count_present(r)
		if mu < 2 {continue}
		clear(&idx)
		for val in r {
			if math.is_nan(val) {continue}
			i, _ := slice.binary_search(uniq, val)
			append(&idx, i)
		}
		wgt := 1 / f64(mu - 1)
		for a, ia in idx {
			for b, ib in idx {
				if ia != ib {o[a * v + b] += wgt}
			}
		}
	}
	nc := make([]f64, v, context.temp_allocator)
	n: f64
	for c in 0 ..< v {
		for kk in 0 ..< v {nc[c] += o[c * v + kk]}
		n += nc[c]
	}
	// cumulative counts for the ordinal metric
	cum := make([]f64, v + 1, context.temp_allocator)
	for c in 0 ..< v {cum[c + 1] = cum[c] + nc[c]}
	delta2 :: proc(metric: Alpha_Metric, uniq, nc, cum: []f64, c, kk: int) -> f64 {
		if c == kk {return 0}
		switch metric {
		case .Nominal:
			return 1
		case .Ordinal:
			lo, hi := min(c, kk), max(c, kk)
			d := cum[hi + 1] - cum[lo] - (nc[lo] + nc[hi]) / 2
			return d * d
		case .Interval:
			d := uniq[c] - uniq[kk]
			return d * d
		case .Ratio:
			s := uniq[c] + uniq[kk]
			if s == 0 {return 0}
			d := (uniq[c] - uniq[kk]) / s
			return d * d
		}
		return 0
	}
	do_, de: f64
	for c in 0 ..< v {
		for kk in c + 1 ..< v {
			d := delta2(metric, uniq, nc, cum[:], c, kk)
			do_ += o[c * v + kk] * d
			de += nc[c] * nc[kk] * d
		}
	}
	if de == 0 {return math.nan_f64(), true}
	return 1 - (n - 1) * do_ / de, true
}

// Krippendorff's alpha from DataFrame columns, one per rater, each row a
// unit; nulls (and NaN) are missing ratings. Int, Float and Bool columns
// give their values; String columns, all of them, are coded by their sorted
// labels and allowed only with the Nominal metric.
krippendorff_alpha_from_df :: proc(
	df: ^w.DataFrame,
	raters: []string,
	metric := Alpha_Metric.Nominal,
) -> (
	alpha: f64,
	ok: bool,
) {
	w.TEMP_GUARD()
	codes, _ := _rater_codes(df, raters, true, metric != .Nominal) or_return
	return krippendorff_alpha(codes, metric)
}

// Result of dunn_test for one pair of groups.
Dunn_Pair :: struct {
	i, j:       int,
	diff:       f64, // mean rank of group i - mean rank of group j
	std_error:  f64,
	statistic:  f64, // z = diff / std_error
	p_value:    f64, // two-sided, unadjusted
	p_adjusted: f64, // adjusted for all k (k - 1) / 2 comparisons
}

Dunn_Result :: struct {
	pairs:      []Dunn_Pair, // (0,1), (0,2), ..., (1,2), ...
	mean_ranks: []f64, // mean rank of each group in the pooled ranking
}

// Dunn's test (1964): the pairwise comparisons that follow a Kruskal-Wallis
// test. Ranks all values together (ties get their mean rank) and compares
// the mean ranks of every pair of groups with a z test whose variance is
// corrected for ties, as R's FSA::dunnTest and PMCMRplus. The p-values are
// adjusted with p_adjust (Holm by default, as FSA). Needs two groups, each
// with a value; ok is false for an empty group or a non-finite value. All
// values equal give NaN statistics. Free with dunn_destroy.
dunn_test :: proc(
	samples: [][]f64,
	adjust := P_Adjust.Holm,
	allocator := context.allocator,
) -> (
	res: Dunn_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 {return {}, false}
	n := 0
	for s in samples {
		if len(s) == 0 || !_all_finite(s) {return {}, false}
		n += len(s)
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	all := make([]f64, n, context.temp_allocator)
	o := 0
	for s in samples {
		copy(all[o:], s)
		o += len(s)
	}
	ranks := make([]f64, n, context.temp_allocator)
	tie_term := _rank(all, ranks)
	nf := f64(n)
	// variance of a single rank, corrected for ties
	s2 := nf * (nf + 1) / 12 - tie_term / (12 * (nf - 1))
	res.mean_ranks = make([]f64, k, allocator)
	sums := make([]f64, k, context.temp_allocator) // rank sums, exact (halves)
	o = 0
	for s, g in samples {
		for r in ranks[o:o + len(s)] {sums[g] += r}
		res.mean_ranks[g] = sums[g] / f64(len(s))
		o += len(s)
	}
	m := k * (k - 1) / 2
	res.pairs = make([]Dunn_Pair, m, allocator)
	p := make([]f64, m, context.temp_allocator)
	q := 0
	for i in 0 ..< k {
		for j in i + 1 ..< k {
			e := &res.pairs[q]
			e.i, e.j = i, j
			ni, nj := f64(len(samples[i])), f64(len(samples[j]))
			e.diff = (sums[i] * nj - sums[j] * ni) / (ni * nj) // no cancellation of two rounded means
			e.std_error = math.sqrt(s2 * (1 / f64(len(samples[i])) + 1 / f64(len(samples[j]))))
			e.statistic = e.diff / e.std_error
			e.p_value = _p_normal(e.statistic, .Two_Sided)
			p[q] = e.p_value
			q += 1
		}
	}
	if _all_in_unit(p) {
		adj, _ := p_adjust(p, adjust, context.temp_allocator)
		for &e, i in res.pairs {e.p_adjusted = adj[i]}
	} else {
		for &e in res.pairs {e.p_adjusted = math.nan_f64()}
	}
	return res, true
}

dunn_destroy :: proc(r: ^Dunn_Result, allocator := context.allocator) {
	delete(r.pairs, allocator)
	delete(r.mean_ranks, allocator)
	r^ = {}
}

// ---------------------------------------------------------------------------

@(private)
_count_present :: proc(r: []f64) -> int {
	c := 0
	for v in r {if !math.is_nan(v) {c += 1}}
	return c
}

@(private)
_all_in_unit :: proc(p: []f64) -> bool {
	for v in p {if !(v >= 0 && v <= 1) {return false}}
	return true
}

// The ratings in rater columns as rows of values (temp allocator), one row
// per DataFrame row, NaN for null. String columns (all of them, and only
// when strings_ok) are coded 0 .. k-1 by their sorted labels; with
// numeric_ok, Int / Float / Bool columns give their values, otherwise only
// Int / Bool columns are allowed and coded by their sorted distinct values.
// k is the number of distinct codes (0 for numeric values). For
// fleiss_kappa_from_df the codes become -1 for null.
@(private)
_rater_codes :: proc(
	df: ^w.DataFrame,
	raters: []string,
	numeric_ok: bool,
	no_strings := false,
) -> (
	rows: [][]f64,
	k: int,
	ok: bool,
) {
	if len(raters) < 2 {return nil, 0, false}
	cs := make([]^w.Column, len(raters), context.temp_allocator)
	for name, j in raters {
		idx, found := df.name_to_index[name]
		if !found {return nil, 0, false}
		cs[j] = &df.columns[idx]
	}
	n := cs[0].len
	for c in cs {n = min(n, c.len)}
	all_string, all_int, all_num := true, true, true
	for c in cs {
		all_string &&= c.type == .String
		all_int &&= _is_int_like(c)
		all_num &&= c.type == .Int || c.type == .Float || c.type == .Bool
	}
	missing: f64 = math.nan_f64() if numeric_ok else -1
	rows = make([][]f64, n, context.temp_allocator)
	for &r in rows {r = make([]f64, len(cs), context.temp_allocator)}
	switch {
	case all_string && !no_strings:
		keys := make([dynamic]string, 0, context.temp_allocator)
		for c in cs {
			for i in 0 ..< n {
				s, null := w.column_at_string(c, i)
				if !null {append(&keys, s)}
			}
		}
		slice.sort(keys[:])
		uniq := slice.unique(keys[:])
		for c, j in cs {
			for i in 0 ..< n {
				s, null := w.column_at_string(c, i)
				rows[i][j] = missing
				if !null {
					code, _ := slice.binary_search(uniq, s)
					rows[i][j] = f64(code)
				}
			}
		}
		return rows, len(uniq), true
	case numeric_ok && all_num:
		for c, j in cs {
			for i in 0 ..< n {
				v, null := w.column_at_numeric(c, i)
				rows[i][j] = missing if null || math.is_nan(v) else v
			}
		}
		return rows, 0, true
	case !numeric_ok && all_int:
		keys := make([dynamic]int, 0, context.temp_allocator)
		for c in cs {
			for i in 0 ..< n {
				v, null := _int_key(c, i)
				if !null {append(&keys, v)}
			}
		}
		slice.sort(keys[:])
		uniq := slice.unique(keys[:])
		for c, j in cs {
			for i in 0 ..< n {
				v, null := _int_key(c, i)
				rows[i][j] = missing
				if !null {
					code, _ := slice.binary_search(uniq, v)
					rows[i][j] = f64(code)
				}
			}
		}
		return rows, len(uniq), true
	}
	return nil, 0, false
}
