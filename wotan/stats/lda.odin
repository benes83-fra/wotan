package stats

import w "../core"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

// Linear discriminant analysis (MASS::lda and predict.lda). The variables
// are scaled by their pooled within-group standard deviations, the
// within-group residuals sphered by a singular value decomposition
// (directions with singular value <= tol dropped: collinear variables),
// and a second decomposition of the prior-weighted, centred group means
// gives the discriminant directions (scaling) and their singular values
// (svd; svd² / Σ svd² is R's "proportion of trace"). The discriminant
// scores x·scaling have pooled within-group variance 1. Classification is
// Gaussian with the pooled covariance (sklearn's
// LinearDiscriminantAnalysis gives the same posteriors). Signs: the
// largest-magnitude coefficient of each discriminant is positive.

Lda_Method :: enum {
	Moment, // pooled covariance with divisor n - g (R's default "moment")
	Mle, // divisor n ("mle")
}

Lda_Options :: struct {
	prior:  []f64, // prior probabilities of the groups in level order (nil = the group proportions)
	method: Lda_Method,
	tol:    f64, // singular values below tol count as zero (0 = 1e-4, R's default)
}

Lda_Result :: struct {
	prior:      []f64, // per group, in level order
	counts:     []int, // observations per group
	means:      []f64, // g x p row-major group means
	scaling:    []f64, // p x r row-major: the linear discriminants (R's scaling)
	svd:        []f64, // r singular values: between- to within-group standard deviations
	proportion: []f64, // svd² / Σ svd² (R's "proportion of trace")
	levels:     []int, // the group codes in order (lda), nil from lda_from_df
	labels:     []string, // the group labels in order (lda_from_df), nil from lda
	n_obs:      int,
	n_vars:     int,
	n_groups:   int,
	rank:       int, // r, the number of discriminants
}

lda_destroy :: proc(r: ^Lda_Result, allocator := context.allocator) {
	delete(r.prior, allocator)
	delete(r.counts, allocator)
	delete(r.means, allocator)
	delete(r.scaling, allocator)
	delete(r.svd, allocator)
	delete(r.proportion, allocator)
	delete(r.levels, allocator)
	for l in r.labels {delete(l, allocator)}
	delete(r.labels, allocator)
	r^ = {}
}

// LDA of the rows of x with group codes groups (any ints; the groups are
// their sorted distinct values, R's factor levels). ok is false for ragged
// or non-finite rows, fewer than 2 groups, a variable constant within
// groups (R: "variable appears to be constant within groups"), group
// means that coincide, an invalid prior (negative, wrong length or not
// summing to 1 within 1e-5) or n <= g.
lda :: proc(
	x: [][]f64,
	groups: []int,
	options := Lda_Options{},
	allocator := context.allocator,
) -> (
	res: Lda_Result,
	ok: bool,
) {
	if len(groups) != len(x) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	levels := slice.clone(groups, context.temp_allocator)
	slice.sort(levels)
	levels = slice.unique(levels)
	codes := make([]int, len(groups), context.temp_allocator)
	for v, i in groups {codes[i], _ = slice.binary_search(levels, v)}
	res = _lda_fit(x, codes, len(levels), options, allocator) or_return
	res.levels = slice.clone(levels, allocator)
	return res, true
}

// lda with the groups in the column group (String, Int or Bool) and the
// numeric columns names (nil = all other Int, Float and Bool columns);
// rows with a null group or a null / NaN value are left out.
lda_from_df :: proc(
	df: ^w.DataFrame,
	group: string,
	names: []string = nil,
	options := Lda_Options{},
	allocator := context.allocator,
) -> (
	res: Lda_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	codes, labels := _group_codes(df, group, context.temp_allocator) or_return
	cols := names
	if cols == nil {
		d := make([dynamic]string, 0, len(df.columns), context.temp_allocator)
		for &c in df.columns {
			if c.name != group &&
			   (c.type == .Int || c.type == .Float || c.type == .Bool) {append(&d, c.name)}
		}
		cols = d[:]
	}
	idx := make([]^w.Column, len(cols), context.temp_allocator)
	for nm, j in cols {idx[j] = _numeric_column(df, nm) or_return}
	if len(cols) == 0 {return}
	rows := make([dynamic][]f64, 0, len(codes), context.temp_allocator)
	kept := make([dynamic]int, 0, len(codes), context.temp_allocator)
	row_loop: for r in 0 ..< len(codes) {
		if codes[r] < 0 {continue}
		row := make([]f64, len(cols), context.temp_allocator)
		for c, j in idx {
			v, null := w.column_at_numeric(c, r)
			if null || v != v {continue row_loop}
			row[j] = v
		}
		append(&rows, row)
		append(&kept, codes[r])
	}
	// groups that lost all their rows are dropped (R's droplevels)
	present := make([]int, len(labels), context.temp_allocator)
	for c in kept {present[c] = 1}
	remap := make([]int, len(labels), context.temp_allocator)
	g := 0
	for v, i in present {
		remap[i] = g
		g += v
	}
	for &c in kept {c = remap[c]}
	res = _lda_fit(rows[:], kept[:], g, options, allocator) or_return
	res.labels = make([]string, g, allocator)
	for v, i in present {if v == 1 {res.labels[remap[i]] = strings.clone(labels[i], allocator)}}
	return res, true
}

Lda_Prediction :: struct {
	class:     []int, // index of the predicted group (into levels / labels), the most probable
	posterior: []f64, // n x g row-major posterior probabilities
	scores:    []f64, // n x dimen row-major discriminant scores (R's x)
	dimen:     int,
}

lda_prediction_destroy :: proc(p: ^Lda_Prediction, allocator := context.allocator) {
	delete(p.class, allocator)
	delete(p.posterior, allocator)
	delete(p.scores, allocator)
	p^ = {}
}

// Classifies newdata (R's predict.lda with method "plug-in"): scores
// centred at the prior-weighted mean of the group means, posteriors from
// the first dimen discriminants (0 = all; fewer give the reduced-rank
// rule). prior nil keeps the fit's. ok is false for rows of the wrong
// length or not finite, dimen out of range, or an invalid prior.
lda_predict :: proc(
	r: ^Lda_Result,
	newdata: [][]f64,
	prior: []f64 = nil,
	dimen := 0,
	allocator := context.allocator,
) -> (
	pred: Lda_Prediction,
	ok: bool,
) {
	p, g, rk := r.n_vars, r.n_groups, r.rank
	if p == 0 || dimen < 0 || dimen > rk {return}
	pr := r.prior if prior == nil else prior
	_lda_prior_ok(pr, g) or_return
	for row in newdata {if len(row) != p || !_all_finite(row) {return}}
	d := dimen if dimen > 0 else rk
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	center := make([]f64, p, context.temp_allocator)
	for k in 0 ..< g {for j in 0 ..< p {center[j] += pr[k] * r.means[k * p + j]}}
	dm := make([]f64, g * d, context.temp_allocator)
	cst := make([]f64, g, context.temp_allocator)
	for k in 0 ..< g {
		for c in 0 ..< d {
			t := 0.0
			for j in 0 ..< p {t += (r.means[k * p + j] - center[j]) * r.scaling[j * rk + c]}
			dm[k * d + c] = t
			cst[k] += 0.5 * t * t
		}
		cst[k] -= math.ln(pr[k])
	}
	n := len(newdata)
	pred.dimen = d
	pred.class = make([]int, n, allocator)
	pred.posterior = make([]f64, n * g, allocator)
	pred.scores = make([]f64, n * d, allocator)
	dist := make([]f64, g, context.temp_allocator)
	for row, i in newdata {
		sc := pred.scores[i * d:(i + 1) * d]
		for c in 0 ..< d {
			t := 0.0
			for j in 0 ..< p {t += (row[j] - center[j]) * r.scaling[j * rk + c]}
			sc[c] = t
		}
		lo := math.inf_f64(1)
		for k in 0 ..< g {
			t := cst[k]
			for c in 0 ..< d {t -= sc[c] * dm[k * d + c]}
			dist[k] = t
			lo = min(lo, t)
		}
		post := pred.posterior[i * g:(i + 1) * g]
		tot := 0.0
		for k in 0 ..< g {
			post[k] = math.exp(-(dist[k] - lo))
			tot += post[k]
		}
		best := 0
		for k in 0 ..< g {
			post[k] /= tot
			if post[k] > post[best] {best = k}
		}
		pred.class[i] = best
	}
	return pred, true
}

// ---------------------------------------------------------------------------

@(private = "file")
_lda_prior_ok :: proc(prior: []f64, g: int) -> bool {
	if len(prior) != g {return false}
	s := 0.0
	for v in prior {
		if !(v >= 0) || math.is_inf(v) {return false}
		s += v
	}
	return abs(s - 1) <= 1e-5
}

@(private = "file")
_lda_fit :: proc(
	x: [][]f64,
	codes: []int,
	g: int,
	options: Lda_Options,
	allocator: mem.Allocator,
) -> (
	res: Lda_Result,
	ok: bool,
) {
	p := _mv_columns(x) or_return
	n := len(x)
	tol := options.tol if options.tol != 0 else 1e-4
	if g < 2 || n <= g || !(tol > 0) {return}
	counts := make([]int, g, context.temp_allocator)
	for c in codes {counts[c] += 1}
	prior := make([]f64, g, context.temp_allocator)
	if options.prior != nil {
		_lda_prior_ok(options.prior, g) or_return
		copy(prior, options.prior)
	} else {
		for c, k in counts {prior[k] = f64(c) / f64(n)}
	}
	// group means (refined by the mean residual)
	means := make([]f64, g * p, context.temp_allocator)
	for row, i in x {for j in 0 ..< p {means[codes[i] * p + j] += row[j]}}
	for k in 0 ..< g {for j in 0 ..< p {means[k * p + j] /= f64(counts[k])}}
	corr := make([]f64, g * p, context.temp_allocator)
	for row, i in x {for j in 0 ..< p {corr[codes[i] * p + j] += row[j] - means[codes[i] * p + j]}}
	for k in 0 ..< g {for j in 0 ..< p {means[k * p + j] += corr[k * p + j] / f64(counts[k])}}
	// within-group residuals, scaled by their standard deviations (var(): divisor n - 1)
	e := make([]f64, n * p, context.temp_allocator)
	for row, i in x {for j in 0 ..< p {e[i * p + j] = row[j] - means[codes[i] * p + j]}}
	f1 := make([]f64, p, context.temp_allocator)
	for j in 0 ..< p {
		mu := 0.0
		for i in 0 ..< n {mu += e[i * p + j]}
		mu /= f64(n)
		ss := 0.0
		for i in 0 ..< n {ss += (e[i * p + j] - mu) * (e[i * p + j] - mu)}
		f1[j] = math.sqrt(ss / f64(n - 1))
		if !(f1[j] >= tol) {return}
	}
	fac := 1 / f64(n - g) if options.method == .Moment else 1 / f64(n)
	sf := math.sqrt(fac)
	for i in 0 ..< n {for j in 0 ..< p {e[i * p + j] *= sf / f1[j]}}
	s1, v1 := _svd_right(e, n, p)
	m1 := len(s1)
	r1 := 0
	for v in s1 {if v > tol {r1 += 1}}
	if r1 == 0 {return}
	// scaling1 = diag(1/f1) V[:, :r1] diag(1/d)
	sc1 := make([]f64, p * r1, context.temp_allocator)
	for j in 0 ..< p {for c in 0 ..< r1 {sc1[j * r1 + c] = v1[j * m1 + c] / (f1[j] * s1[c])}}
	// between groups: sqrt(n prior fac2) (mean_k - xbar) · scaling1
	xbar := make([]f64, p, context.temp_allocator)
	for k in 0 ..< g {for j in 0 ..< p {xbar[j] += prior[k] * means[k * p + j]}}
	fac2 := 1 / f64(g - 1) if options.method == .Moment else 1 / f64(g)
	b := make([]f64, g * r1, context.temp_allocator)
	for k in 0 ..< g {
		wk := math.sqrt(f64(n) * prior[k] * fac2)
		for c in 0 ..< r1 {
			t := 0.0
			for j in 0 ..< p {t += (means[k * p + j] - xbar[j]) * sc1[j * r1 + c]}
			b[k * r1 + c] = wk * t
		}
	}
	s2, v2 := _svd_right(b, g, r1)
	m2 := len(s2)
	r2 := 0
	for v in s2 {if v > tol * s2[0] {r2 += 1}}
	if r2 == 0 || !(s2[0] > 0) {return}

	res.scaling = make([]f64, p * r2, allocator)
	for j in 0 ..< p {
		for c in 0 ..< r2 {
			t := 0.0
			for l in 0 ..< r1 {t += sc1[j * r1 + l] * v2[l * m2 + c]}
			res.scaling[j * r2 + c] = t
		}
	}
	_pca_orient(res.scaling, p, r2)
	res.svd = make([]f64, r2, allocator)
	res.proportion = make([]f64, r2, allocator)
	tot := 0.0
	for c in 0 ..< r2 {
		res.svd[c] = s2[c]
		tot += s2[c] * s2[c]
	}
	for c in 0 ..< r2 {res.proportion[c] = s2[c] * s2[c] / tot}
	res.prior = slice.clone(prior, allocator)
	res.counts = slice.clone(counts, allocator)
	res.means = slice.clone(means, allocator)
	res.n_obs, res.n_vars, res.n_groups, res.rank = n, p, g, r2
	return res, true
}
