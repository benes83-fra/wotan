package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:slice"

// Reliability of a scale: Cronbach's alpha with the item analysis of R
// psych's alpha, and the six intraclass correlations of Shrout and
// Fleiss (1979) as psych's ICC reports them. For agreement between raters
// on categories see cohen_kappa, fleiss_kappa and krippendorff_alpha.

// One item left out (psych's alpha.drop).
Alpha_Drop :: struct {
	raw_alpha:    f64,
	std_alpha:    f64,
	g6:           f64,
	average_r:    f64,
	signal_noise: f64,
	ase:          f64,
	var_r:        f64,
	median_r:     f64,
}

// One item (psych's item.stats).
Alpha_Item :: struct {
	raw_r:  f64, // correlation of the item with the scale score
	std_r:  f64, // the same for standardised items: colSums(R) / sqrt(sum(R))
	r_cor:  f64, // std_r corrected for item overlap (the diagonal of R replaced by the SMCs)
	r_drop: f64, // correlation with the score of the other items
	mean:   f64,
	sd:     f64,
}

Alpha_Result :: struct {
	raw_alpha:     f64, // k/(k-1) (1 - tr C / sum C), C the item covariance matrix
	std_alpha:     f64, // the same on the correlation matrix R
	g6:            f64, // Guttman's lambda 6: 1 - Σ(1 - smc) / sum R
	average_r:     f64, // mean inter-item correlation
	signal_noise:  f64, // k r̄ / (1 - r̄)
	ase:           f64, // asymptotic standard error of raw_alpha (Duhachek and Iacobucci 2004)
	median_r:      f64, // median inter-item correlation
	var_r:         f64, // variance of the inter-item correlations
	mean:          f64, // mean of the scale score (the item mean per subject, psych's default)
	sd:            f64, // its standard deviation
	feldt_low:     f64, // Feldt's interval: 1 - (1 - alpha) F quantiles on (n - 1, (n - 1)(k - 1)) df
	feldt_high:    f64,
	duhachek_low:  f64, // raw_alpha ∓ z ase
	duhachek_high: f64,
	drop:          []Alpha_Drop, // per item, the statistics without it (NaN with two items)
	items:         []Alpha_Item,
	n_obs:         int,
	n_items:       int,
}

alpha_destroy :: proc(r: ^Alpha_Result, allocator := context.allocator) {
	delete(r.drop, allocator)
	delete(r.items, allocator)
	r^ = {}
}

// Cronbach's alpha of the items in the columns of x (rows: subjects),
// with psych's alpha.drop and item.stats. confidence 0 = 0.95. ok is false
// for ragged or non-finite rows, fewer than 2 subjects or items, an item
// without variance, or confidence outside (0, 1). Reverse-keyed items must
// be reversed beforehand.
cronbach_alpha :: proc(
	x: [][]f64,
	confidence := 0.0,
	allocator := context.allocator,
) -> (
	res: Alpha_Result,
	ok: bool,
) {
	k := _mv_columns(x) or_return
	n := len(x)
	conf := confidence if confidence != 0 else 0.95
	if n < 2 || k < 2 || !(conf > 0 && conf < 1) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	c0 := make([]f64, k, context.temp_allocator)
	for row in x {for j in 0 ..< k {c0[j] += row[j]}}
	for j in 0 ..< k {c0[j] /= f64(n)}
	mu, cv := _mv_moments(x, c0, k)
	sd := make([]f64, k, context.temp_allocator)
	for j in 0 ..< k {
		if !(cv[j * k + j] > 0) {return}
		sd[j] = math.sqrt(cv[j * k + j])
	}
	r := make([]f64, k * k, context.temp_allocator)
	for i in 0 ..< k {
		for j in 0 ..< k {r[i * k + j] = cv[i * k + j] / (sd[i] * sd[j])}
		r[i * k + i] = 1
	}
	all := make([]int, k, context.temp_allocator)
	for j in 0 ..< k {all[j] = j}
	t := _alpha_one(cv, r, k, all)
	res.raw_alpha, res.std_alpha, res.g6, res.average_r =
		t.raw_alpha, t.std_alpha, t.g6, t.average_r
	res.signal_noise, res.var_r, res.median_r = t.signal_noise, t.var_r, t.median_r
	res.ase = math.sqrt(t.ase / f64(n))
	nf, kf := f64(n), f64(k)
	alpha_lvl := 1 - conf
	fd := Fisher_F{nf - 1, (nf - 1) * (kf - 1)}
	res.feldt_low = 1 - (1 - res.raw_alpha) * fisher_f_ppf(fd, 1 - alpha_lvl / 2)
	res.feldt_high = 1 - (1 - res.raw_alpha) * fisher_f_ppf(fd, alpha_lvl / 2)
	z := normal_ppf(STANDARD_NORMAL, 1 - alpha_lvl / 2)
	res.duhachek_low = res.raw_alpha - z * res.ase
	res.duhachek_high = res.raw_alpha + z * res.ase

	// scale score: the item mean of each subject
	score := make([]f64, n, context.temp_allocator)
	for row, i in x {
		s := 0.0
		for v in row {s += v}
		score[i] = s / kf
	}
	sm := 0.0
	for v in score {sm += v}
	sm /= nf
	ss := 0.0
	for v in score {ss += (v - sm) * (v - sm)}
	res.mean, res.sd = sm, math.sqrt(ss / (nf - 1))

	res.drop = make([]Alpha_Drop, k, allocator)
	res.items = make([]Alpha_Item, k, allocator)
	rest := make([]int, k - 1, context.temp_allocator)
	for i in 0 ..< k {
		if k == 2 {
			nan := math.nan_f64()
			res.drop[i] = {nan, nan, nan, nan, nan, nan, nan, nan}
		} else {
			l := 0
			for j in 0 ..< k {if j != i {rest[l] = j; l += 1}}
			d := _alpha_one(cv, r, k, rest)
			d.ase = math.sqrt(d.ase / f64(n))
			res.drop[i] = d
		}
	}
	// item statistics
	smc := _smc(r, k)
	sum_r, sum_rc, sum_c := 0.0, 0.0, 0.0
	for i in 0 ..< k {
		for j in 0 ..< k {
			sum_r += r[i * k + j]
			sum_rc += smc[i] if i == j else r[i * k + j]
			sum_c += cv[i * k + j]
		}
	}
	for i in 0 ..< k {
		col_r, col_rc, col_c := 0.0, 0.0, 0.0
		for j in 0 ..< k {
			col_r += r[j * k + i]
			col_rc += smc[i] if i == j else r[j * k + i]
			col_c += cv[j * k + i]
		}
		it := &res.items[i]
		it.std_r = col_r / math.sqrt(sum_r)
		it.r_cor = col_rc / math.sqrt(sum_rc)
		// cor(score, item) = cov(Σ x, x_i) / sqrt(var(Σ x) var(x_i))
		it.raw_r = col_c / math.sqrt(sum_c * cv[i * k + i])
		c_drop := col_c - cv[i * k + i]
		v_drop := sum_c - 2 * col_c + cv[i * k + i]
		it.r_drop = c_drop / math.sqrt(cv[i * k + i] * v_drop)
		it.mean = c0[i] + mu[i]
		it.sd = sd[i]
	}
	res.n_obs, res.n_items = n, k
	return res, true
}

// cronbach_alpha on numeric DataFrame columns (all Int, Float and Bool
// columns when names is nil), rows with a null or NaN left out.
cronbach_alpha_from_df :: proc(
	df: ^w.DataFrame,
	names: []string = nil,
	confidence := 0.0,
	allocator := context.allocator,
) -> (
	res: Alpha_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	rows, _ := _df_complete_rows(df, names, context.temp_allocator) or_return
	return cronbach_alpha(rows, confidence, allocator)
}

// McDonald's omega from a maximum-likelihood factor model (factanal) of
// the standardised items, with psych's omega definitions: the total
// variance of the unit-weighted sum is V = 1ᵀR1, and
//
//     omega_total = (V - Σ ψ_i) / V          (any number of factors)
//     omega_h     = (Σ λ_i)² / V              (one factor only)
//
// omega_total is the share of the sum's variance that is common to the
// items; it does not depend on the rotation. With one factor omega_h is
// the share due to that factor; it differs from omega_total by the
// residual correlations the factor leaves. psych's omega fits by minimum
// residual instead, so its values differ in about the third decimal.
// Reverse-keyed items must be reversed beforehand, as for alpha.
Omega_Result :: struct {
	omega_total:  f64,
	omega_h:      f64, // NaN with more than one factor (that needs a Schmid-Leiman solution)
	loadings:     []f64, // p x k of the fit (varimax-rotated when k > 1)
	uniquenesses: []f64,
	n_factors:    int,
	n_items:      int,
	n_obs:        int,
}

omega_destroy :: proc(r: ^Omega_Result, allocator := context.allocator) {
	delete(r.loadings, allocator)
	delete(r.uniquenesses, allocator)
	r^ = {}
}

// McDonald's omega of the items in the columns of x (rows: subjects) with
// the given number of factors. ok is false where factanal fails (ragged
// or non-finite rows, a constant item, too many factors, n <= p) and for
// fewer than 3 items.
mcdonald_omega :: proc(
	x: [][]f64,
	factors := 1,
	allocator := context.allocator,
) -> (
	res: Omega_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	if p < 3 {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	fa := factanal(x, factors, {}, context.temp_allocator) or_return
	r := _correlation_of_rows(x, p) or_return
	v, upsi, slam := 0.0, 0.0, 0.0
	for e in r {v += e}
	for u in fa.uniquenesses {upsi += u}
	res.omega_total = (v - upsi) / v
	res.omega_h = math.nan_f64()
	if factors == 1 {
		for l in fa.loadings {slam += l}
		res.omega_h = slam * slam / v
	}
	res.loadings = slice.clone(fa.loadings, allocator)
	res.uniquenesses = slice.clone(fa.uniquenesses, allocator)
	res.n_factors, res.n_items, res.n_obs = factors, p, len(x)
	return res, true
}

// mcdonald_omega on numeric DataFrame columns (all Int, Float and Bool
// columns when names is nil), rows with a null or NaN left out.
mcdonald_omega_from_df :: proc(
	df: ^w.DataFrame,
	names: []string = nil,
	factors := 1,
	allocator := context.allocator,
) -> (
	res: Omega_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	rows, _ := _df_complete_rows(df, names, context.temp_allocator) or_return
	return mcdonald_omega(rows, factors, allocator)
}

// The six intraclass correlations of Shrout and Fleiss (1979), named as
// in psych's ICC; McGraw and Wong (1996) / irr's icc names in brackets.
Icc_Type :: enum {
	ICC1, // single rater, one-way random (oneway, single)
	ICC2, // single random rater, absolute agreement (twoway, agreement, single)
	ICC3, // single fixed rater, consistency (twoway, consistency, single)
	ICC1k, // mean of k raters, one-way
	ICC2k, // mean of k random raters, agreement
	ICC3k, // mean of k fixed raters, consistency
}

Icc_Row :: struct {
	icc:      f64,
	f:        f64, // F test of icc = 0: MSB / MSW (ICC1) or MSB / MSE
	df1, df2: f64,
	p_value:  f64,
	lower:    f64, // confidence interval (psych's; ICC2 with Satterthwaite's df)
	upper:    f64,
}

Icc_Result :: struct {
	rows:        [Icc_Type]Icc_Row,
	ms_subjects: f64, // MSB, between subjects
	ms_raters:   f64, // MSJ, between raters
	ms_error:    f64, // MSE, residual of the two-way layout
	ms_within:   f64, // MSW, within subjects (raters and error pooled)
	n_subjects:  int,
	n_raters:    int,
}

// Intraclass correlations of x (rows: subjects, columns: raters, complete)
// from the two-way analysis of variance without replication. confidence
// 0 = 0.95. ok is false for ragged or non-finite rows, fewer than 2
// subjects or raters, or confidence outside (0, 1).
icc :: proc(x: [][]f64, confidence := 0.0) -> (res: Icc_Result, ok: bool) {
	k := _mv_columns(x) or_return
	n := len(x)
	conf := confidence if confidence != 0 else 0.95
	if n < 2 || k < 2 || !(conf > 0 && conf < 1) {return}
	w.TEMP_GUARD()
	nf, kf := f64(n), f64(k)
	gm := 0.0
	for row in x {for v in row {gm += v}}
	gm /= nf * kf
	rm := make([]f64, n, context.temp_allocator)
	cm := make([]f64, k, context.temp_allocator)
	for row, i in x {
		for v, j in row {
			rm[i] += v - gm
			cm[j] += v - gm
		}
	}
	for &v in rm {v /= kf}
	for &v in cm {v /= nf}
	ssb, ssj, sse := 0.0, 0.0, 0.0
	for v in rm {ssb += v * v}
	for v in cm {ssj += v * v}
	ssb *= kf
	ssj *= nf
	for row, i in x {
		for v, j in row {
			e := v - gm - rm[i] - cm[j]
			sse += e * e
		}
	}
	dfb, dfj, dfe := nf - 1, kf - 1, (nf - 1) * (kf - 1)
	msb, msj, mse := ssb / dfb, ssj / dfj, sse / dfe
	msw := (ssj + sse) / (dfj + dfe)
	res.ms_subjects, res.ms_raters, res.ms_error, res.ms_within = msb, msj, mse, msw
	res.n_subjects, res.n_raters = n, k

	icc1 := (msb - msw) / (msb + (kf - 1) * msw)
	icc2 := (msb - mse) / (msb + (kf - 1) * mse + kf * (msj - mse) / nf)
	icc3 := (msb - mse) / (msb + (kf - 1) * mse)
	f11, df11n, df11d := msb / msw, nf - 1, nf * (kf - 1)
	f21, df21n, df21d := msb / mse, nf - 1, (nf - 1) * (kf - 1)
	p11 := fisher_f_sf(Fisher_F{df11n, df11d}, f11)
	p21 := fisher_f_sf(Fisher_F{df21n, df21d}, f21)
	q := 1 - (1 - conf) / 2
	f1l := f11 / fisher_f_ppf(Fisher_F{df11n, df11d}, q)
	f1u := f11 * fisher_f_ppf(Fisher_F{df11d, df11n}, q)
	f3l := f21 / fisher_f_ppf(Fisher_F{df21n, df21d}, q)
	f3u := f21 * fisher_f_ppf(Fisher_F{df21d, df21n}, q)
	// ICC2: Satterthwaite's df for the denominator (psych, Shrout-Fleiss)
	fj := msj / mse
	vn :=
		(kf - 1) * (nf - 1) * math.pow(kf * icc2 * fj + nf * (1 + (kf - 1) * icc2) - kf * icc2, 2)
	vd :=
		(nf - 1) * kf * kf * icc2 * icc2 * fj * fj +
		math.pow(nf * (1 + (kf - 1) * icc2) - kf * icc2, 2)
	v := vn / vd
	f2u := fisher_f_ppf(Fisher_F{nf - 1, v}, q)
	f2l := fisher_f_ppf(Fisher_F{v, nf - 1}, q)
	l2 := nf * (msb - f2u * mse) / (f2u * (kf * msj + (kf * nf - kf - nf) * mse) + nf * msb)
	u2 := nf * (f2l * msb - mse) / (kf * msj + (kf * nf - kf - nf) * mse + nf * f2l * msb)

	res.rows[.ICC1] = {
		icc1,
		f11,
		df11n,
		df11d,
		p11,
		(f1l - 1) / (f1l + kf - 1),
		(f1u - 1) / (f1u + kf - 1),
	}
	res.rows[.ICC2] = {icc2, f21, df21n, df21d, p21, l2, u2}
	res.rows[.ICC3] = {
		icc3,
		f21,
		df21n,
		df21d,
		p21,
		(f3l - 1) / (f3l + kf - 1),
		(f3u - 1) / (f3u + kf - 1),
	}
	res.rows[.ICC1k] = {(msb - msw) / msb, f11, df11n, df11d, p11, 1 - 1 / f1l, 1 - 1 / f1u}
	res.rows[.ICC2k] = {
		(msb - mse) / (msb + (msj - mse) / nf),
		f21,
		df21n,
		df21d,
		p21,
		l2 * kf / (1 + l2 * (kf - 1)),
		u2 * kf / (1 + u2 * (kf - 1)),
	}
	res.rows[.ICC3k] = {(msb - mse) / msb, f21, df21n, df21d, p21, 1 - 1 / f3l, 1 - 1 / f3u}
	return res, true
}

// icc on the rater columns of a DataFrame (all Int, Float and Bool
// columns when raters is nil), subjects with a null or NaN left out.
icc_from_df :: proc(
	df: ^w.DataFrame,
	raters: []string = nil,
	confidence := 0.0,
) -> (
	res: Icc_Result,
	ok: bool,
) {
	w.TEMP_GUARD()
	rows, _ := _df_complete_rows(df, raters, context.temp_allocator) or_return
	return icc(rows, confidence)
}

// ---------------------------------------------------------------------------

// psych's alpha.1 on the items idx of the k x k covariance c and
// correlation r; ase holds Q (the caller divides by n and takes the root)
@(private = "file")
_alpha_one :: proc(c, r: []f64, k: int, idx: []int) -> (d: Alpha_Drop) {
	m := len(idx)
	mf := f64(m)
	cs := make([]f64, m * m, context.temp_allocator)
	rs := make([]f64, m * m, context.temp_allocator)
	for a, ai in idx {
		for b, bi in idx {
			cs[ai * m + bi] = c[a * k + b]
			rs[ai * m + bi] = r[a * k + b]
		}
	}
	tr_c, sum_c, sum_r := 0.0, 0.0, 0.0
	for i in 0 ..< m {
		tr_c += cs[i * m + i]
		for j in 0 ..< m {
			sum_c += cs[i * m + j]
			sum_r += rs[i * m + j]
		}
	}
	d.raw_alpha = (1 - tr_c / sum_c) * mf / (mf - 1)
	d.std_alpha = (1 - mf / sum_r) * mf / (mf - 1)
	smc := _smc(rs, m)
	ssmc := 0.0
	for v in smc {ssmc += v}
	d.g6 = 1 - (mf - ssmc) / sum_r
	d.average_r = (sum_r - mf) / (mf * (mf - 1))
	d.signal_noise = mf * d.average_r / (1 - d.average_r)
	// Q = 2m² / ((m-1)² (ΣC)³) (ΣC (tr C² + (tr C)²) - 2 tr C Σ(C²)), C² the matrix square
	c2 := make([]f64, m * m, context.temp_allocator)
	_matmul(cs, cs, c2, m)
	tr_c2, sum_c2 := 0.0, 0.0
	for i in 0 ..< m {
		tr_c2 += c2[i * m + i]
		for j in 0 ..< m {sum_c2 += c2[i * m + j]}
	}
	d.ase =
		(2 * mf * mf / ((mf - 1) * (mf - 1) * sum_c * sum_c * sum_c)) *
		(sum_c * (tr_c2 + tr_c * tr_c) - 2 * tr_c * sum_c2)
	// spread of the off-diagonal correlations
	off := make([]f64, m * (m - 1) / 2, context.temp_allocator)
	l := 0
	for i in 0 ..< m {for j in 0 ..< i {off[l] = rs[i * m + j]; l += 1}}
	mean_off := 0.0
	for v in off {mean_off += v}
	mean_off /= f64(len(off))
	vr := 0.0
	for v in off {vr += (v - mean_off) * (v - mean_off)}
	d.var_r = vr / f64(len(off) - 1) if len(off) > 1 else math.nan_f64()
	slice.sort(off)
	h := len(off) / 2
	d.median_r = off[h] if len(off) % 2 == 1 else (off[h - 1] + off[h]) / 2
	return
}

// squared multiple correlations 1 - 1 / (R⁻¹)_ii, clamped to [0, 1]
// (psych's smc; the pseudo-inverse when R is singular)
@(private)
_smc :: proc(r: []f64, m: int) -> []f64 {
	out := make([]f64, m, context.temp_allocator)
	l := make([]f64, m * m, context.temp_allocator)
	copy(l, r)
	inv := make([]f64, m * m, context.temp_allocator)
	if la.chol_factor(l, m, 1e-12) {
		la.chol_inverse(l, m, inv)
	} else {
		am := la.matrix_new(f64, m, m, context.temp_allocator)
		copy(am.data, r)
		pi := la.pinv(&am, -1, context.temp_allocator)
		copy(inv, pi.data)
	}
	for i in 0 ..< m {out[i] = clamp(1 - 1 / inv[i * m + i], 0, 1)}
	return out
}
