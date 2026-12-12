package stats

import w "../core"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

// Helpers shared by the regression models fitted by maximum likelihood
// (zero_count, tobit, betareg, survreg, extremes) with
// optimize.newton_maximize.

// Parameters and covariance in the original coordinates from those of
// centred designs (_centred_design): the block of coefficients starting at
// starts[b] has the shifts shifts[b]; its intercept becomes
// theta_0 - sum shift_j theta_j and cov = T C T'. The covariance is the
// inverse of info (NaN when info is singular).
@(private)
_ml_uncentre :: proc(
	theta, info: []f64,
	starts: []int,
	shifts: [][]f64,
	allocator := context.allocator,
) -> (
	params: []f64,
	cov: []f64,
) {
	d := len(theta)
	ta := context.temp_allocator
	ct := make([]f64, d * d, ta)
	if !_spd_inverse(slice.clone(info, ta), ct, d) {for &v in ct {v = math.nan_f64()}}
	return _ml_uncentre_params(
		theta,
		starts,
		shifts,
		allocator,
	), _ml_uncentre_cov(ct, starts, shifts, allocator)
}

// the parameters of _ml_uncentre
@(private)
_ml_uncentre_params :: proc(
	theta: []f64,
	starts: []int,
	shifts: [][]f64,
	allocator := context.allocator,
) -> []f64 {
	params := make([]f64, len(theta), allocator)
	copy(params, theta)
	for sh, b in shifts {
		s0 := starts[b]
		if len(sh) == 0 || sh[0] != 1 {continue}
		s := _Sum{theta[s0], 0}
		for j in 1 ..< len(sh) {_sum_add(&s, -sh[j] * theta[s0 + j])}
		params[s0] = _sum(s)
	}
	return params
}

// T C T' for a covariance ct of the centred coefficients (as _ml_uncentre)
@(private)
_ml_uncentre_cov :: proc(
	ct: []f64,
	starts: []int,
	shifts: [][]f64,
	allocator := context.allocator,
) -> []f64 {
	d := int(math.sqrt(f64(len(ct))) + 0.5)
	ta := context.temp_allocator
	T := make([]f64, d * d, ta)
	for j in 0 ..< d {T[j * d + j] = 1}
	for sh, b in shifts {
		s0 := starts[b]
		if len(sh) == 0 || sh[0] != 1 {continue}
		for j in 1 ..< len(sh) {T[s0 * d + s0 + j] = -sh[j]}
	}
	tc := make([]f64, d * d, ta)
	for i in 0 ..< d {for j in 0 ..< d {
			s := 0.0
			for k in 0 ..< d {if T[i * d + k] != 0 {s += T[i * d + k] * ct[k * d + j]}}
			tc[i * d + j] = s
		}}
	cov := make([]f64, d * d, allocator)
	for i in 0 ..< d {for j in 0 ..< d {
			s := 0.0
			for k in 0 ..< d {if T[j * d + k] != 0 {s += tc[i * d + k] * T[j * d + k]}}
			cov[i * d + j] = s
		}}
	return cov
}

// a scale sigma that collapsed to 0: below 1e-8 times the (weighted)
// standard deviation of the responses y, the observed values fitted
// exactly, where the likelihood grows without bound
@(private)
_scale_collapsed :: proc(sigma: f64, y, wq: []f64) -> bool {
	sw, m := 0.0, 0.0
	for v, i in y {sw += wq[i]; m += wq[i] * v}
	m /= sw
	ss := 0.0
	for v, i in y {ss += wq[i] * (v - m) * (v - m)}
	return sigma < 1e-8 * math.sqrt(ss / sw)
}

// standard errors, z statistics, two-sided normal p-values and intervals
@(private)
_ml_table :: proc(
	params, cov: []f64,
	conf: f64,
	allocator := context.allocator,
) -> (
	se, z, p, lo, hi: []f64,
) {
	d := len(params)
	se = make([]f64, d, allocator)
	z = make([]f64, d, allocator)
	p = make([]f64, d, allocator)
	lo = make([]f64, d, allocator)
	hi = make([]f64, d, allocator)
	crit := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	for j in 0 ..< d {
		se[j] = math.sqrt(cov[j * d + j])
		z[j] = params[j] / se[j]
		p[j] = _p_normal(z[j], .Two_Sided)
		lo[j] = params[j] - crit * se[j]
		hi[j] = params[j] + crit * se[j]
	}
	return
}

// Response, the design columns of two models with their own predictor
// lists (String predictors as dummy columns name[T.label]), optional weight
// and offset columns, and an optional extra numeric column (extra = "" for
// none), all on the rows without a null in any used column. yvals and
// rows_out as for _regression_frame.
@(private)
_two_part_frame :: proc(
	df: ^w.DataFrame,
	response: string,
	pa: []string,
	pb: []string,
	weights: string,
	offset: string,
	extra: string,
	yvals: []f64 = nil,
	rows_out: ^[]int = nil,
) -> (
	y: []f64,
	xa: [][]f64,
	na: []string,
	xb: [][]f64,
	nb: []string,
	wv: []f64,
	ov: []f64,
	ev: []f64,
	ok: bool,
) {
	ta := context.temp_allocator
	// one frame over the union of the columns, so both models use the same rows
	all := make([dynamic]string, 0, ta)
	add :: proc(all: ^[dynamic]string, s: string) {
		for v in all {if v == s {return}}
		append(all, s)
	}
	for s in pa {add(&all, s)}
	for s in pb {add(&all, s)}
	if extra != "" {add(&all, extra)}
	cols: [][]f64
	nm: []string
	y, cols, nm, wv, ov = _regression_frame(
		df,
		response,
		all[:],
		weights,
		offset,
		yvals,
		rows_out,
	) or_return
	// the design columns of each source column, in order
	Span :: struct {
		lo, hi: int,
	}
	spans := make([]Span, len(all), ta)
	c := 0
	for s, k in all {
		lo := c
		prefix := fmt.tprintf("%s[T.", s)
		for c < len(nm) && (nm[c] == s || strings.has_prefix(nm[c], prefix)) {c += 1}
		spans[k] = {lo, c}
	}
	find :: proc(all: []string, s: string) -> int {
		for v, k in all {if v == s {return k}}
		return -1
	}
	collect :: proc(
		names: []string,
		all: []string,
		spans: []Span,
		cols: [][]f64,
		nm: []string,
	) -> (
		[][]f64,
		[]string,
	) {
		x := make([dynamic][]f64, 0, context.temp_allocator)
		xn := make([dynamic]string, 0, context.temp_allocator)
		for s in names {
			sp := spans[find(all, s)]
			for j in sp.lo ..< sp.hi {append(&x, cols[j]); append(&xn, nm[j])}
		}
		return x[:], xn[:]
	}
	xa, na = collect(pa, all[:], spans, cols, nm)
	xb, nb = collect(pb, all[:], spans, cols, nm)
	if extra != "" {
		sp := spans[find(all[:], extra)]
		if sp.hi != sp.lo + 1 || nm[sp.lo] != extra {return}
		ev = cols[sp.lo]
	}
	ok = true
	return
}
