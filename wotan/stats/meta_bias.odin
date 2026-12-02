package stats

import w "../core"
import "core:math"
import "core:slice"

// Small-study effects and publication bias (metafor's regtest, ranktest and
// trimfill) and leave-one-out sensitivity analysis (leave1out).

// Result of egger_test.
Egger_Result :: struct {
	statistic:      f64, // z (t with Knapp-Hartung or classic) of the standard-error slope
	p_value:        f64, // two-sided
	df:             f64, // 0 for z
	slope:          f64, // coefficient of the standard error
	limit_estimate: f64, // the intercept: the effect of a study with standard error 0
	limit_ci_low:   f64,
	limit_ci_high:  f64,
}

// Egger's regression test for funnel plot asymmetry: the meta-regression of
// yi on the standard errors √vi (metafor's regtest, predictor "sei"). By
// default the mixed-effects model of options (regtest's model = "rma");
// classic = true is Egger's original weighted least squares with weights
// 1/vi and a t test on k - 2 df (model = "lm"), and ignores options.method.
// ok is false for invalid input (as meta_analysis) or fewer than 3 studies.
egger_test :: proc(
	yi, vi: []f64,
	options := Meta_Options{},
	classic := false,
) -> (
	res: Egger_Result,
	ok: bool,
) {
	w.TEMP_GUARD()
	k := len(yi)
	if k < 3 || len(vi) != k {return}
	sei := make([]f64, k, context.temp_allocator)
	for v, i in vi {sei[i] = math.sqrt(v)}
	opts := options
	if classic {
		opts.method = .Fixed
		opts.knapp_hartung = true
	}
	r := meta_regression(
		yi,
		vi,
		{sei},
		{"sei"},
		opts,
		allocator = context.temp_allocator,
	) or_return
	res.statistic = r.statistics[1]
	res.p_value = r.p_values[1]
	res.df = r.df
	res.slope = r.coefficients[1]
	res.limit_estimate = r.coefficients[0]
	res.limit_ci_low = r.ci_low[0]
	res.limit_ci_high = r.ci_high[0]
	return res, true
}

// Begg and Mazumdar's rank correlation test: Kendall's τ between the
// standardized estimates (yi - θ)/√(vi - 1/Σw), θ the fixed-effect
// estimate, and the variances vi (metafor's ranktest). The p-value is exact
// without ties, from the normal approximation with ties (R's cor.test). ok
// is false for invalid input (as meta_analysis) or fewer than 3 studies.
begg_test :: proc(yi, vi: []f64) -> (res: Correlation_Result, ok: bool) {
	w.TEMP_GUARD()
	k := len(yi)
	if k < 3 || len(vi) != k || !_all_finite(yi) || !_all_finite(vi) {return}
	for v in vi {if !(v > 0) {return}}
	fe := _meta_fit(yi, vi, 0)
	vb := 1 / fe.s
	ys := make([]f64, k, context.temp_allocator)
	for y, i in yi {ys[i] = ((y - fe.c) - fe.m) / math.sqrt(vi[i] - vb)}
	ties := false
	{
		a := slice.clone(ys, context.temp_allocator)
		b := slice.clone(vi, context.temp_allocator)
		slice.sort(a)
		slice.sort(b)
		for i in 1 ..< k {if a[i] == a[i - 1] || b[i] == b[i - 1] {ties = true}}
	}
	return kendall(ys, vi, .Two_Sided, .Asymptotic if ties else .Exact)
}

// Estimator of the number of missing studies in trim_and_fill.
Trim_Fill_Estimator :: enum {
	L0,
	R0,
	Q0,
}

// Side of the funnel on which studies are missing; Auto takes the side
// opposite to the sign of the √vi slope of egger_test's model (metafor).
Trim_Fill_Side :: enum {
	Auto,
	Left,
	Right,
}

// Result of trim_and_fill. The slices are owned by the result
// (trim_fill_destroy).
Trim_Fill_Result :: struct {
	k0:        int, // estimated number of missing studies
	k0_se:     f64,
	k0_p:      f64, // R0 only: p-value of k0 (NaN otherwise)
	side:      Trim_Fill_Side, // Left or Right
	result:    Meta_Result, // the meta-analysis with the filled studies (the original one when k0 = 0)
	filled_yi: []f64, // the k0 imputed studies
	filled_vi: []f64,
}

// Duval and Tweedie's trim-and-fill method as metafor's trimfill: studies
// are trimmed from the side with too many (the right when side = Left),
// the estimate recomputed until the number k0 of trimmed studies settles,
// and the k0 mirror images about the trimmed estimate added. options
// applies to every fit (metafor drops the Knapp-Hartung test from the
// final one; wotan keeps it). ok is false for invalid input (as
// meta_analysis), fewer than 3 studies, no convergence in 100 rounds, or
// (Q0) an estimate of k0 that is not real.
trim_and_fill :: proc(
	yi, vi: []f64,
	options := Meta_Options{},
	estimator := Trim_Fill_Estimator.L0,
	side := Trim_Fill_Side.Auto,
	allocator := context.allocator,
) -> (
	res: Trim_Fill_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	k := len(yi)
	if k < 3 || len(vi) != k {return}
	base := meta_analysis(yi, vi, options) or_return
	s := side
	if s == .Auto {
		sei := make([]f64, k, ta)
		for v, i in vi {sei[i] = math.sqrt(v)}
		r := meta_regression(
			yi,
			vi,
			{sei},
			{"sei"},
			{method = options.method},
			allocator = ta,
		) or_return
		s = .Right if r.coefficients[1] < 0 else .Left
	}
	res.side = s
	sign := -1.0 if s == .Right else 1.0
	// sorted by sign * yi (stable), as R's sort with index.return
	ys := make([]f64, k, ta)
	vs := make([]f64, k, ta)
	{
		Pair :: struct {
			y: f64,
			i: int,
		}
		pairs := make([]Pair, k, ta)
		for i in 0 ..< k {pairs[i] = {sign * yi[i], i}}
		slice.stable_sort_by(pairs, proc(a, b: Pair) -> bool {return a.y < b.y})
		for p, j in pairs {ys[j], vs[j] = p.y, vi[p.i]}
	}
	kf := f64(k)
	k0, k0_prev := 0, -1
	k0_se := 0.0
	beta := 0.0
	yc := make([]f64, k, ta)
	order := make([]int, k, ta)
	for iter := 0; k0 != k0_prev; iter += 1 {
		if iter >= 100 {return {}, false}
		k0_prev = k0
		r := meta_analysis(ys[:k - k0], vs[:k - k0], {method = options.method}) or_return
		beta = r.estimate
		for j in 0 ..< k {yc[j] = ys[j] - beta}
		// ranks of |yc|, ties by order of appearance (R's ties.method = "first")
		for j in 0 ..< k {order[j] = j}
		Ctx :: struct {
			yc: []f64,
		}
		ctx := Ctx{yc}
		context.user_ptr = &ctx
		slice.stable_sort_by(order, proc(a, b: int) -> bool {
			c := (^Ctx)(context.user_ptr)
			return abs(c.yc[a]) < abs(c.yc[b])
		})
		sr := 0.0
		max_neg := 0.0
		for j, r in order {
			rank := f64(r + 1)
			if yc[j] > 0 {sr += rank}
			if yc[j] < 0 {max_neg = max(max_neg, rank)}
		}
		k0f: f64
		switch estimator {
		case .R0:
			k0f = (kf - max_neg) - 1
			k0_se = math.sqrt(2 * max(0, k0f) + 2)
		case .L0:
			k0f = (4 * sr - kf * (kf + 1)) / (2 * kf - 1)
			var_sr :=
				(kf * (kf + 1) * (2 * kf + 1) +
					10 * k0f * k0f * k0f +
					27 * k0f * k0f +
					17 * k0f -
					18 * kf * k0f * k0f -
					18 * kf * k0f +
					6 * kf * kf * k0f) /
				24
			k0_se = 4 * math.sqrt(var_sr) / (2 * kf - 1)
		case .Q0:
			k0f = kf - 0.5 - math.sqrt(2 * kf * kf - 4 * sr + 0.25)
			var_sr :=
				(kf * (kf + 1) * (2 * kf + 1) +
					10 * k0f * k0f * k0f +
					27 * k0f * k0f +
					17 * k0f -
					18 * kf * k0f * k0f -
					18 * kf * k0f +
					6 * kf * kf * k0f) /
				24
			k0_se =
				2 *
				math.sqrt(var_sr) /
				math.sqrt((kf - 0.5) * (kf - 0.5) - k0f * (2 * kf - k0f - 1))
		}
		if math.is_nan(k0f) || math.is_nan(k0_se) {return {}, false} 	// Q0 without a real root, as metafor's error
		k0 = max(0, int(math.round(k0f)))
		k0 = min(k0, k - 1)
		k0_se = max(0, k0_se)
	}
	res.k0 = k0
	res.k0_se = k0_se
	res.k0_p = math.pow(0.5, f64(k0 + 1)) if estimator == .R0 else math.nan_f64()
	res.filled_yi = make([]f64, k0, allocator)
	res.filled_vi = make([]f64, k0, allocator)
	if k0 == 0 {
		res.result = base
		return res, true
	}
	all_y := make([]f64, k + k0, ta)
	all_v := make([]f64, k + k0, ta)
	copy(all_y, yi)
	copy(all_v, vi)
	for j in 0 ..< k0 {
		src := k - k0 + j
		// mirror of the trimmed study about the trimmed estimate, on the original scale
		fy := sign * (2 * beta - ys[src])
		res.filled_yi[j] = fy
		res.filled_vi[j] = vs[src]
		all_y[k + j] = fy
		all_v[k + j] = vs[src]
	}
	res.result = meta_analysis(all_y, all_v, options) or_return
	return res, true
}

trim_fill_destroy :: proc(r: ^Trim_Fill_Result, allocator := context.allocator) {
	delete(r.filled_yi, allocator)
	delete(r.filled_vi, allocator)
	r^ = {}
}

// Leave-one-out analysis: the meta-analysis without study i, for every i
// (metafor's leave1out). ok is false for invalid input (as meta_analysis)
// or fewer than 2 studies.
meta_leave_one_out :: proc(
	yi, vi: []f64,
	options := Meta_Options{},
	allocator := context.allocator,
) -> (
	res: []Meta_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	k := len(yi)
	if k < 2 || len(vi) != k {return}
	_ = meta_analysis(yi, vi, options) or_return // validates the input
	ys := make([]f64, k - 1, context.temp_allocator)
	vs := make([]f64, k - 1, context.temp_allocator)
	out := make([]Meta_Result, k, context.temp_allocator)
	for i in 0 ..< k {
		copy(ys[:i], yi[:i])
		copy(ys[i:], yi[i + 1:])
		copy(vs[:i], vi[:i])
		copy(vs[i:], vi[i + 1:])
		out[i] = meta_analysis(ys, vs, options) or_return
	}
	res = make([]Meta_Result, k, allocator)
	copy(res, out)
	return res, true
}
