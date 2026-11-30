package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

// Tests on paired and matched observations: the sign test, McNemar's test
// for paired yes / no outcomes, Bowker's symmetry test and the
// Stuart-Maxwell marginal homogeneity test for paired outcomes with k
// categories, and Cochran's Q test for k matched yes / no outcomes.
//
// Square tables are row-major slices of k * k counts: table[i * k + j]
// counts the subjects with category i in the first measurement and j in
// the second. paired_table builds one from two DataFrame columns.

// Result of sign_test and sign_test_paired.
Sign_Test_Result :: struct {
	statistic: f64, // (n_pos - n_neg) / 2, as statsmodels' sign_test
	p_value:   f64,
	n_pos:     int, // values above mu (pairs with x > y)
	n_neg:     int, // values below mu (pairs with x < y)
	n_zero:    int, // values equal to mu, left out of the test
}

// Sign test: is the median of x equal to mu? Counts the values above and
// below mu; under the null each value is above with probability 1/2, so
// n_pos follows a binomial distribution with n_pos + n_neg trials. Values
// equal to mu are dropped (as statsmodels' sign_test and R's SIGN.test).
// Greater tests for a median above mu. Without any value different from mu
// the p-value is NaN.
sign_test :: proc(
	x: []f64,
	mu := 0.0,
	alternative := Alternative.Two_Sided,
) -> (
	res: Sign_Test_Result,
	ok: bool,
) {
	if len(x) < 1 || !_all_finite(x) || math.is_nan(mu) || math.is_inf(mu) {return {}, false}
	for v in x {
		switch {
		case v > mu:
			res.n_pos += 1
		case v < mu:
			res.n_neg += 1
		case:
			res.n_zero += 1
		}
	}
	res.statistic = f64(res.n_pos - res.n_neg) / 2
	n := res.n_pos + res.n_neg
	if n == 0 {
		res.p_value = math.nan_f64()
		return res, true
	}
	b, _ := binomial_test(res.n_pos, n, 0.5, alternative)
	res.p_value = b.p_value
	return res, true
}

// Paired sign test: the sign test on the differences x[i] - y[i]. Greater
// tests whether x tends to be larger than y.
sign_test_paired :: proc(
	x, y: []f64,
	mu := 0.0,
	alternative := Alternative.Two_Sided,
) -> (
	res: Sign_Test_Result,
	ok: bool,
) {
	if len(x) != len(y) || len(x) < 1 {return {}, false}
	d := make([]f64, len(x))
	defer delete(d)
	for i in 0 ..< len(x) {d[i] = x[i] - y[i]}
	return sign_test(d, mu, alternative)
}

// McNemar's test on the paired 2 x 2 table {a, b, c, d} (row-major): did
// the share of "yes" change between the two measurements? Only the
// discordant counts b (yes, then no) and c (no, then yes) matter. exact
// gives the binomial test of b against b + c trials with probability 1/2,
// statistic min(b, c) and p-value 2 P(X <= min(b, c)) capped at 1; it
// needs whole counts. Otherwise the statistic is (|b - c| - 1)² / (b + c)
// with `correction` (Edwards' continuity correction) or (b - c)² / (b + c)
// without, referred to chi-squared with 1 degree of freedom; with
// b + c = 0 it is NaN. As statsmodels' mcnemar (exact by default) and R's
// mcnemar.test (exact = false).
mcnemar :: proc(table: []f64, exact := true, correction := true) -> (res: Test_Result, ok: bool) {
	if len(table) != 4 || !_valid_counts(table) {return {}, false}
	b, c := table[1], table[2]
	if exact {
		if b != math.floor(b) || c != math.floor(c) {return {}, false}
		k := min(b, c)
		res.statistic = k
		res.p_value = min(1, 2 * binomial_cdf(Binomial{int(b + c), 0.5}, k))
		return res, true
	}
	res.df = 1
	if b + c == 0 {
		res.statistic, res.p_value = math.nan_f64(), math.nan_f64()
		return res, true
	}
	d := abs(b - c)
	if correction {d -= 1}
	res.statistic = d * d / (b + c)
	res.p_value = chi_squared_sf(Chi_Squared{1}, res.statistic)
	return res, true
}

// Bowker's test of symmetry of a square k x k table of paired outcomes:
// is the count of (i, j) the same as that of (j, i) for every pair of
// categories? The statistic Σ_{i<j} (n_ij - n_ji)² / (n_ij + n_ji) is
// referred to chi-squared with k (k - 1) / 2 degrees of freedom; pairs with
// n_ij = n_ji = 0 add nothing but still count in the degrees of freedom (as
// statsmodels' SquareTable.symmetry). For k = 2 it is McNemar's test
// without continuity correction. Needs k >= 2.
bowker :: proc(table: []f64) -> (res: Test_Result, ok: bool) {
	k := _square_side(table) or_return
	if k < 2 {return {}, false}
	s: _Sum
	for i in 0 ..< k {
		for j in i + 1 ..< k {
			a, b := table[i * k + j], table[j * k + i]
			if a + b > 0 {_sum_add(&s, (a - b) * (a - b) / (a + b))}
		}
	}
	res.statistic = _sum(s)
	res.df = f64(k * (k - 1) / 2)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, res.statistic)
	return res, true
}

// The covariance estimate of marginal_homogeneity.
Homogeneity_Method :: enum {
	Stuart_Maxwell, // covariance under the null of homogeneity
	Bhapkar, // unrestricted covariance (Wald test); larger statistic
}

// Test of marginal homogeneity of a square k x k table of paired outcomes:
// is the distribution of categories the same in both measurements (row
// totals equal to column totals)? The statistic n dᵀ V⁻¹ d, d the
// differences of the first k - 1 column and row shares and V their
// estimated covariance, is referred to chi-squared with k - 1 degrees of
// freedom. When V is singular (a category that never occurs, or a table
// with all counts on the diagonal) the statistic and p-value are NaN. As
// statsmodels' SquareTable.homogeneity; for k = 2 Stuart-Maxwell equals
// McNemar's test without continuity correction. Needs k >= 2.
marginal_homogeneity :: proc(
	table: []f64,
	method := Homogeneity_Method.Stuart_Maxwell,
) -> (
	res: Test_Result,
	ok: bool,
) {
	k := _square_side(table) or_return
	if k < 2 {return {}, false}
	n: f64
	for v in table {n += v}
	if n <= 0 {return {}, false}
	m := k - 1
	res.df = f64(m)
	w.TEMP_GUARD()
	row := make([]f64, m, context.temp_allocator)
	col := make([]f64, m, context.temp_allocator)
	d := make([]f64, m, context.temp_allocator)
	v := make([]f64, m * m, context.temp_allocator)
	for i in 0 ..< m {
		for j in 0 ..< k {
			row[i] += table[i * k + j] / n
			col[i] += table[j * k + i] / n
		}
		d[i] = col[i] - row[i]
	}
	for i in 0 ..< m {
		for j in 0 ..< m {
			pij, pji := table[i * k + j] / n, table[j * k + i] / n
			if i == j {
				v[i * m + j] = row[i] + col[i] - 2 * pij
				if method == .Bhapkar {v[i * m + j] -= d[i] * d[i]}
			} else {
				v[i * m + j] = -(pij + pji)
				if method == .Bhapkar {v[i * m + j] -= d[i] * d[j]}
			}
		}
	}
	sol := make([]f64, m, context.temp_allocator)
	copy(sol, d)
	if !_solve_in_place(v, sol, m) {
		res.statistic, res.p_value = math.nan_f64(), math.nan_f64()
		return res, true
	}
	s: _Sum
	for i in 0 ..< m {_sum_add(&s, d[i] * sol[i])}
	res.statistic = n * _sum(s)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, res.statistic)
	return res, true
}

// Cochran's Q test: do k treatments, each applied to every subject with a
// yes / no outcome, have the same success rate? x[s][t] is 1 (success) or
// 0 for subject s under treatment t; every row needs k >= 2 values. The
// statistic is referred to chi-squared with k - 1 degrees of freedom; it is
// NaN when every subject has the same outcome under all treatments. For
// k = 2 it is McNemar's test without continuity correction. As
// statsmodels' cochrans_q.
cochran_q :: proc(x: [][]f64) -> (res: Test_Result, ok: bool) {
	if len(x) < 1 {return {}, false}
	k := len(x[0])
	if k < 2 {return {}, false}
	w.TEMP_GUARD()
	colsum := make([]f64, k, context.temp_allocator)
	total, row_sq: f64
	for r in x {
		if len(r) != k {return {}, false}
		rs: f64
		for v, j in r {
			if v != 0 && v != 1 {return {}, false}
			colsum[j] += v
			rs += v
		}
		total += rs
		row_sq += rs * rs
	}
	kf := f64(k)
	col_sq: f64
	for c in colsum {col_sq += c * c}
	// all sums are integers far below 2^53: numerator and denominator exact
	res.statistic = (kf - 1) * (kf * col_sq - total * total) / (kf * total - row_sq)
	res.df = kf - 1
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, res.statistic)
	return res, true
}

// Cochran's Q test on DataFrame columns, one per treatment, each Bool or
// numeric with values 0 and 1. Rows with a null or NaN in any of the
// columns are left out.
cochran_q_from_df :: proc(df: ^w.DataFrame, columns: []string) -> (res: Test_Result, ok: bool) {
	if len(columns) < 2 {return {}, false}
	w.TEMP_GUARD()
	cs := make([]^w.Column, len(columns), context.temp_allocator)
	for name, j in columns {cs[j] = _numeric_column(df, name) or_return}
	rows := make([dynamic][]f64, 0, cs[0].len, context.temp_allocator)
	rowloop: for i in 0 ..< cs[0].len {
		r := make([]f64, len(cs), context.temp_allocator)
		for c, j in cs {
			v, null := w.column_at_numeric(c, i)
			if null || math.is_nan(v) {continue rowloop}
			r[j] = v
		}
		append(&rows, r)
	}
	return cochran_q(rows[:])
}

// The square table of paired outcomes from two DataFrame columns holding
// the first and second measurement (both String, or both Int / Bool). Rows
// with a null in either column are left out; the labels are the categories
// found in either column of the remaining rows, sorted, so that row i and
// column i are the same category. For mcnemar, bowker and
// marginal_homogeneity:
//
//     t, _ := stats.paired_table(&df, "before", "after")
//     defer stats.table_destroy(&t)
//     res, _ := stats.bowker(t.counts)
paired_table :: proc(
	df: ^w.DataFrame,
	first, second: string,
	allocator := context.allocator,
) -> (
	t: Table,
	ok: bool,
) {
	ia, fa := df.name_to_index[first]
	ib, fb := df.name_to_index[second]
	if !fa || !fb {return {}, false}
	ca, cb := &df.columns[ia], &df.columns[ib]
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	n := min(ca.len, cb.len)
	codes_a := make([]int, n, context.temp_allocator)
	codes_b := make([]int, n, context.temp_allocator)
	labels: []string
	switch {
	case ca.type == .String && cb.type == .String:
		keys := make([dynamic]string, 0, context.temp_allocator)
		for i in 0 ..< n {
			sa, na := w.column_at_string(ca, i)
			sb, nb := w.column_at_string(cb, i)
			if !na && !nb {append(&keys, sa, sb)}
		}
		slice.sort(keys[:])
		uniq := slice.unique(keys[:])
		for i in 0 ..< n {
			sa, na := w.column_at_string(ca, i)
			sb, nb := w.column_at_string(cb, i)
			codes_a[i], codes_b[i] = -1, -1
			if !na && !nb {
				codes_a[i], _ = slice.binary_search(uniq, sa)
				codes_b[i], _ = slice.binary_search(uniq, sb)
			}
		}
		labels = make([]string, len(uniq), allocator)
		for s, i in uniq {labels[i] = strings.clone(s, allocator)}
	case _is_int_like(ca) && _is_int_like(cb):
		keys := make([dynamic]int, 0, context.temp_allocator)
		for i in 0 ..< n {
			va, na := _int_key(ca, i)
			vb, nb := _int_key(cb, i)
			if !na && !nb {append(&keys, va, vb)}
		}
		slice.sort(keys[:])
		uniq := slice.unique(keys[:])
		for i in 0 ..< n {
			va, na := _int_key(ca, i)
			vb, nb := _int_key(cb, i)
			codes_a[i], codes_b[i] = -1, -1
			if !na && !nb {
				codes_a[i], _ = slice.binary_search(uniq, va)
				codes_b[i], _ = slice.binary_search(uniq, vb)
			}
		}
		both_bool := ca.type == .Bool && cb.type == .Bool
		labels = make([]string, len(uniq), allocator)
		for v, i in uniq {
			if both_bool {
				labels[i] = strings.clone("true" if v == 1 else "false", allocator)
			} else {
				labels[i] = fmt.aprint(v, allocator = allocator)
			}
		}
	case:
		return {}, false
	}
	k := len(labels)
	t = Table {
		counts     = make([]f64, k * k, allocator),
		rows       = k,
		cols       = k,
		row_labels = labels,
		col_labels = _clone_labels(labels, allocator),
	}
	for i in 0 ..< n {
		if codes_a[i] >= 0 {t.counts[codes_a[i] * k + codes_b[i]] += 1}
	}
	return t, true
}

// ---------------------------------------------------------------------------

@(private)
_valid_counts :: proc(t: []f64) -> bool {
	for v in t {if !(v >= 0) || math.is_inf(v) {return false}}
	return true
}

// side k of a square table of k * k valid counts
@(private)
_square_side :: proc(t: []f64) -> (k: int, ok: bool) {
	if len(t) == 0 || !_valid_counts(t) {return 0, false}
	k = int(math.round(math.sqrt(f64(len(t)))))
	if k * k != len(t) {return 0, false}
	return k, true
}

@(private)
_is_int_like :: proc(c: ^w.Column) -> bool {return c.type == .Int || c.type == .Bool}

@(private)
_clone_labels :: proc(l: []string, allocator: mem.Allocator) -> []string {
	out := make([]string, len(l), allocator)
	for s, i in l {out[i] = strings.clone(s, allocator)}
	return out
}

// solves a x = b (a m x m row-major, overwritten) by Gaussian elimination
// with partial pivoting; b receives x. false when a is singular (a pivot
// below 1e-13 of the largest entry of a).
@(private)
_solve_in_place :: proc(a, b: []f64, m: int) -> bool {
	scale: f64
	for v in a {scale = max(scale, abs(v))}
	if scale == 0 {return false}
	tol := 1e-13 * scale
	for c in 0 ..< m {
		p := c
		for r in c + 1 ..< m {if abs(a[r * m + c]) > abs(a[p * m + c]) {p = r}}
		if !(abs(a[p * m + c]) > tol) {return false}
		if p != c {
			for j in 0 ..< m {a[c * m + j], a[p * m + j] = a[p * m + j], a[c * m + j]}
			b[c], b[p] = b[p], b[c]
		}
		for r in c + 1 ..< m {
			f := a[r * m + c] / a[c * m + c]
			if f == 0 {continue}
			for j in c ..< m {a[r * m + j] -= f * a[c * m + j]}
			b[r] -= f * b[c]
		}
	}
	for c := m - 1; c >= 0; c -= 1 {
		s := b[c]
		for j in c + 1 ..< m {s -= a[c * m + j] * b[j]}
		b[c] = s / a[c * m + c]
	}
	return true
}
