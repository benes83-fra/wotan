package stats

import la "../linalg"
import "core:fmt"
import "core:math"
import "core:slice"

// Regression spline bases as in R's splines package: B-splines (bs),
// natural cubic splines (ns) and the general B-spline design matrix
// (splineDesign). The bases are columns ready for glm, cox_ph and the other
// regressions; spline_basis_predict evaluates a basis at new points with the
// same knots (R's predict.bs / predict.ns).

Spline_Kind :: enum {
	B_Spline, // bs()
	Natural, // ns()
}

Spline_Options :: struct {
	df:        int, // degrees of freedom: chooses the interior knots at quantiles of x (0 = not given)
	knots:     []f64, // interior knots (overrides df)
	degree:    int, // bs only: degree of the pieces (0 = 3, cubic)
	intercept: bool, // keep the first basis function (the columns then sum to 1 for bs)
	boundary:  []f64, // the two boundary knots (nil = range of x); x outside is extrapolated
}

Spline_Basis :: struct {
	kind:      Spline_Kind,
	degree:    int,
	knots:     []f64, // interior knots
	boundary:  [2]f64,
	intercept: bool,
	columns:   int,
}

// R's bs(x, df, knots, degree, intercept, Boundary.knots): the basis and its
// columns at x (NaN in x gives a row of NaN).
bs_basis :: proc(
	x: []f64,
	options := Spline_Options{},
	allocator := context.allocator,
) -> (
	basis: Spline_Basis,
	design: [][]f64,
	ok: bool,
) {
	degree := options.degree if options.degree != 0 else 3
	if degree < 1 {return}
	return _spline_make(.B_Spline, x, options, degree, allocator)
}

// R's ns(x, df, knots, intercept, Boundary.knots): natural cubic splines,
// linear beyond the boundary knots.
ns_basis :: proc(
	x: []f64,
	options := Spline_Options{},
	allocator := context.allocator,
) -> (
	basis: Spline_Basis,
	design: [][]f64,
	ok: bool,
) {
	return _spline_make(.Natural, x, options, 3, allocator)
}

// The basis at new points (R's predict(basis, newx)): same knots, values
// beyond the boundary knots extrapolated as R does.
spline_basis_predict :: proc(
	b: ^Spline_Basis,
	x: []f64,
	allocator := context.allocator,
) -> (
	design: [][]f64,
	ok: bool,
) {
	return _spline_eval(b, x, true, allocator)
}

// Column names prefix1, prefix2, ... (R names the columns 1..k)
spline_basis_names :: proc(
	b: ^Spline_Basis,
	prefix: string,
	allocator := context.allocator,
) -> []string {
	out := make([]string, b.columns, allocator)
	for j in 0 ..< b.columns {out[j] = fmt.aprintf("%s%d", prefix, j + 1, allocator = allocator)}
	return out
}

spline_basis_destroy :: proc(b: ^Spline_Basis, allocator := context.allocator) {
	delete(b.knots, allocator)
	b^ = {}
}

spline_design_destroy :: proc(design: [][]f64, allocator := context.allocator) {
	for c in design {delete(c, allocator)}
	delete(design, allocator)
}

// R's splineDesign(knots, x, ord, derivs, outer.ok): the B-spline basis of
// order ord (degree ord-1) on the knot sequence, or its derivatives
// (derivs recycled over x), as len(knots)-ord columns. Without outer_ok, x
// must lie in [knots[ord-1], knots[len-ord]].
spline_design :: proc(
	knots: []f64,
	x: []f64,
	ord := 4,
	derivs: []int = nil,
	outer_ok := false,
	allocator := context.allocator,
) -> (
	design: [][]f64,
	ok: bool,
) {
	nk := len(knots)
	if nk == 0 || ord < 1 || ord > nk {return}
	for v in knots {if !_finite(v) {return}}
	for v in x {if math.is_nan(v) {return}}
	for d in derivs {if d < 0 || d >= ord {return}}
	if !outer_ok && nk < 2 * ord - 1 {return}
	if len(derivs) > len(x) && len(x) > 0 {return}
	kn := slice.clone(knots, context.temp_allocator)
	slice.sort(kn)
	return _spline_design(kn, x, ord, derivs, outer_ok, allocator)
}

// ---------------------------------------------------------------------------
// internals
// ---------------------------------------------------------------------------

@(private)
_spline_make :: proc(
	kind: Spline_Kind,
	x: []f64,
	options: Spline_Options,
	degree: int,
	allocator := context.allocator,
) -> (
	b: Spline_Basis,
	design: [][]f64,
	ok: bool,
) {
	ta := context.temp_allocator
	for v in x {if math.is_inf(v) {return}}
	for v in options.knots {if !_finite(v) {return}}
	if options.df < 0 {return}
	ord := degree + 1
	xs := make([dynamic]f64, 0, len(x), ta)
	for v in x {if !math.is_nan(v) {append(&xs, v)}}
	given := options.boundary != nil
	bk: [2]f64
	if given {
		if len(options.boundary) != 2 ||
		   !_finite(options.boundary[0]) ||
		   !_finite(options.boundary[1]) {return}
		bk = {
			min(options.boundary[0], options.boundary[1]),
			max(options.boundary[0], options.boundary[1]),
		}
	} else {
		if len(xs) == 0 {return}
		bk = {slice.min(xs[:]), slice.max(xs[:])}
		if kind == .Natural && len(xs) == 1 {
			a, c := xs[0] * 7 / 8, xs[0] * 9 / 8
			bk = {min(a, c), max(a, c)}
		}
	}
	knots: []f64
	if options.df > 0 && options.knots == nil {
		// R: bs df = interior knots + degree + intercept, ns df = interior knots + 1 + intercept
		icpt := 1 if options.intercept else 0
		nik := options.df - ord + 1 - icpt if kind == .B_Spline else options.df - 1 - icpt
		nik = max(nik, 0)
		if nik > 0 {
			inside := make([dynamic]f64, 0, len(xs), ta)
			for v in xs {if !given || (v >= bk[0] && v <= bk[1]) {append(&inside, v)}}
			if len(inside) == 0 {return}
			slice.sort(inside[:])
			knots = make([]f64, nik, allocator)
			for i in 0 ..< nik {
				p := _seq_point(i + 1, nik + 2)
				knots[i] = _quantile7(inside[:], p)
			}
			// interior knots equal to a boundary knot are moved inside
			kmin, kmax := slice.min(knots), slice.max(knots)
			lo_eq := kmin == bk[0] || kmax == bk[0]
			hi_eq := kmin == bk[1] || kmax == bk[1]
			if lo_eq {
				m, any := math.inf_f64(1), false
				for v in knots {if v > bk[0] {m = min(m, v); any = true}}
				if !any {if kind == .Natural {delete(knots, allocator); return}} else {
					for &v in knots {if v == bk[0] {v += (m - bk[0]) / 8}}
				}
			}
			if hi_eq {
				m, any := math.inf_f64(-1), false
				for v in knots {if v < bk[1] {m = max(m, v); any = true}}
				if !any {if kind == .Natural {delete(knots, allocator); return}} else {
					for &v in knots {if v == bk[1] {v -= (bk[1] - m) / 8}}
				}
			}
		}
	} else if options.knots != nil {
		knots = slice.clone(options.knots, allocator)
	}
	if knots == nil {knots = make([]f64, 0, allocator)}
	slice.sort(knots)
	if bk[0] >= bk[1] {delete(knots, allocator); return}
	b = Spline_Basis {
		kind      = kind,
		degree    = degree,
		knots     = knots,
		boundary  = bk,
		intercept = options.intercept,
	}
	design, ok = _spline_eval(&b, x, given, allocator)
	if !ok {delete(knots, allocator); return {}, nil, false}
	return b, design, true
}

// the 0-based i-th of seq.int(0, 1, length.out = n)
@(private)
_seq_point :: proc(i, n: int) -> f64 {
	if i == 0 {return 0}
	if i == n - 1 {return 1}
	by := 1.0 / f64(n - 1)
	return f64(i) * by if i < n / 2 else 1 - f64(n - 1 - i) * by
}

// R's quantile type 7 on sorted values
@(private)
_quantile7 :: proc(s: []f64, p: f64) -> f64 {
	n := len(s)
	index := 1 + f64(max(n - 1, 0)) * p
	lo := int(math.floor(index))
	hi := int(math.ceil(index))
	q := s[lo - 1]
	h := index - f64(lo)
	if index > f64(lo) && s[hi - 1] != q {q = (1 - h) * q + h * s[hi - 1]}
	return q
}

// the basis at x; with outside, points beyond the boundary knots are
// extrapolated (R does this only when Boundary.knots is given)
@(private)
_spline_eval :: proc(
	b: ^Spline_Basis,
	x: []f64,
	outside: bool,
	allocator := context.allocator,
) -> (
	design: [][]f64,
	ok: bool,
) {
	ta := context.temp_allocator
	ord := b.degree + 1
	nik := len(b.knots)
	ak := make([]f64, 2 * ord + nik, ta)
	for i in 0 ..< ord {ak[i] = b.boundary[0]; ak[ord + nik + i] = b.boundary[1]}
	for i in 0 ..< nik {ak[ord + i] = b.knots[i]}
	slice.sort(ak)
	nk := len(ak)
	if nk < 2 * ord - 1 {return}
	ncoef := nk - ord
	n := len(x)
	// full basis, rows x ncoef (row-major)
	full := make([]f64, n * ncoef, ta)
	nan_row := make([]bool, n, ta)
	for i in 0 ..< n {
		v := x[i]
		if math.is_nan(v) {nan_row[i] = true; continue}
		row := full[i * ncoef:][:ncoef]
		if outside && (v < b.boundary[0] || v > b.boundary[1]) {
			left := v < b.boundary[0]
			if b.kind == .B_Spline {
				e := 0.25
				piv :=
					(1 - e) * b.boundary[0] + e * ak[ord] if left else (1 - e) * b.boundary[1] + e * ak[nk - ord - 1]
				fact := 1.0
				// Taylor expansion at a pivot a quarter inside the boundary
				for r in 0 ..< ord {
					if r > 0 {fact *= f64(r)}
					tt := _spline_row(ak, piv, ord, r, ta)
					pw := 1.0 if r == 0 else math.pow(v - piv, f64(r))
					for c in 0 ..< ncoef {row[c] += pw * (tt[c] / fact)}
				}
			} else {
				piv := b.boundary[0] if left else b.boundary[1]
				t0 := _spline_row(ak, piv, 4, 0, ta)
				t1 := _spline_row(ak, piv, 4, 1, ta)
				for c in 0 ..< ncoef {row[c] = 1 * t0[c] + (v - piv) * t1[c]}
			}
		} else {
			if v < ak[ord - 1] || v > ak[nk - ord] {return}
			copy(row, _spline_row(ak, v, ord, 0, ta))
		}
	}
	first := 0 if b.intercept else 1
	if b.kind == .B_Spline {
		b.columns = ncoef - first
		design = make([][]f64, b.columns, allocator)
		for j in 0 ..< b.columns {
			c := make([]f64, n, allocator)
			for i in 0 ..< n {c[i] = math.nan_f64() if nan_row[i] else full[i * ncoef + j + first]}
			design[j] = c
		}
		return design, true
	}
	// natural: project out the second derivatives at the boundary knots
	nr := ncoef - first
	cst := make([]f64, nr * 2, ta) // t(const), column-major nr x 2
	for e in 0 ..< 2 {
		r := _spline_row(ak, b.boundary[e], 4, 2, ta)
		for c in 0 ..< nr {cst[e * nr + c] = r[c + first]}
	}
	qraux: [2]f64
	n0 := _spline_norm(cst[0:nr])
	n1 := _spline_norm(cst[nr:2 * nr])
	la.qr_factor(cst, nr, 2, qraux[:])
	// R's dqrdc2 would pivot a column whose norm fell below 1e-7 of the
	// original: |R_22| is what is left of the second column
	if nr < 3 || n0 == 0 || abs(cst[nr + 1]) < 1e-7 * n1 {return}
	b.columns = nr - 2
	design = make([][]f64, b.columns, allocator)
	for j in 0 ..< b.columns {design[j] = make([]f64, n, allocator)}
	v := make([]f64, nr, ta)
	for i in 0 ..< n {
		if nan_row[i] {
			for j in 0 ..< b.columns {design[j][i] = math.nan_f64()}
			continue
		}
		copy(v, full[i * ncoef + first:][:nr])
		la.qr_qty(cst, nr, qraux[:], 2, v)
		for j in 0 ..< b.columns {design[j][i] = v[j + 2]}
	}
	return design, true
}

@(private)
_spline_norm :: proc(v: []f64) -> f64 {
	scale, ssq := 0.0, 1.0
	for t in v {
		if t != 0 {
			a := abs(t)
			if scale <
			   a {ssq = 1 + ssq * (scale / a) * (scale / a); scale = a} else {ssq += (a / scale) * (a / scale)}
		}
	}
	return scale * math.sqrt(ssq)
}

// one row of splineDesign (all ncoef columns) at x, derivative der
@(private)
_spline_row :: proc(knots: []f64, x: f64, ord, der: int, allocator := context.allocator) -> []f64 {
	nk := len(knots)
	row := make([]f64, nk - ord, allocator)
	vals: [32]f64
	sp: _Spl
	_spl_init(&sp, knots, ord)
	curs := _spl_cursor(&sp, x)
	io := curs - ord
	if io < 0 || io > nk {
		for &v in row {v = math.nan_f64()}
		return row
	}
	if der > 0 {
		for ii in 0 ..< ord {
			for j in 0 ..< ord {sp.a[j] = 0}
			sp.a[ii] = 1
			vals[ii] = _spl_evaluate(&sp, x, der)
		}
	} else {
		_spl_basis_funcs(&sp, x, vals[:ord])
	}
	for j in 0 ..< ord {
		c := io + j
		if c >= 0 && c < nk - ord {row[c] = vals[j]}
	}
	return row
}

@(private)
_spline_design :: proc(
	knots_in: []f64,
	x: []f64,
	ord: int,
	derivs: []int,
	outer_ok: bool,
	allocator := context.allocator,
) -> (
	design: [][]f64,
	ok: bool,
) {
	ta := context.temp_allocator
	nk := len(knots_in)
	degree := ord - 1
	n := len(x)
	ncoef := nk - ord
	need_outer := false
	for v in x {if v < knots_in[ord - 1] || knots_in[nk - degree - 1] < v {need_outer = true}}
	knots := knots_in
	shift := 0
	if need_outer {
		if !outer_ok {return}
		// extend: the boundary knots repeated at least ord times
		m := 0
		for i := nk - 1; i >= 1; i -= 1 {
			m += 1
			if knots_in[i] - knots_in[i - 1] > 0 {break}
		}
		extra_r := max(0, ord - m)
		ext := make([dynamic]f64, 0, nk + degree + extra_r, ta)
		for _ in 0 ..< degree {append(&ext, knots_in[0])}
		append(&ext, ..knots_in)
		for _ in 0 ..< extra_r {append(&ext, knots_in[nk - 1])}
		knots = ext[:]
		shift = degree
	}
	design = make([][]f64, ncoef, allocator)
	for j in 0 ..< ncoef {design[j] = make([]f64, n, allocator)}
	sp: _Spl
	_spl_init(&sp, knots, ord)
	vals: [32]f64
	nke := len(knots)
	for i in 0 ..< n {
		v := x[i]
		if need_outer && !(knots_in[0] <= v && v <= knots_in[nk - 1]) {continue}
		der := derivs[i % len(derivs)] if len(derivs) > 0 else 0
		curs := _spl_cursor(&sp, v)
		io := curs - ord
		if io < 0 || io > nke {
			for j in 0 ..< ncoef {design[j][i] = math.nan_f64()}
			continue
		}
		if der > 0 {
			for ii in 0 ..< ord {
				for j in 0 ..< ord {sp.a[j] = 0}
				sp.a[ii] = 1
				vals[ii] = _spl_evaluate(&sp, v, der)
			}
		} else {
			_spl_basis_funcs(&sp, v, vals[:ord])
		}
		for j in 0 ..< ord {
			c := io + j - shift
			if c >= 0 && c < ncoef {design[c][i] = vals[j]}
		}
	}
	return design, true
}

// R's splines.c (de Boor): knots sorted, order ord <= 32
@(private)
_Spl :: struct {
	order, ordm1, nknots, curs: int,
	boundary:                   bool,
	knots:                      []f64,
	ldel, rdel, a:              [32]f64,
}

@(private)
_spl_init :: proc(sp: ^_Spl, knots: []f64, ord: int) {
	sp.order = ord
	sp.ordm1 = ord - 1
	sp.knots = knots
	sp.nknots = len(knots)
}

@(private)
_spl_cursor :: proc(sp: ^_Spl, x: f64) -> int {
	// the first knot > x; without one, the last knot if it equals x
	sp.boundary = false
	lo, hi := 0, sp.nknots
	for lo < hi {
		mid := (lo + hi) / 2
		if sp.knots[mid] > x {hi = mid} else {lo = mid + 1}
	}
	sp.curs = lo
	if lo ==
	   sp.nknots {sp.curs = sp.nknots - 1 if sp.nknots > 0 && sp.knots[sp.nknots - 1] == x else -1}
	if sp.curs > sp.nknots - sp.order {
		last := sp.nknots - sp.order
		if x == sp.knots[last] {sp.boundary = true; sp.curs = last}
	}
	return sp.curs
}

@(private)
_spl_diff_table :: proc(sp: ^_Spl, x: f64, ndiff: int) {
	for i in 0 ..< ndiff {
		sp.rdel[i] = sp.knots[sp.curs + i] - x
		sp.ldel[i] = x - sp.knots[sp.curs - (i + 1)]
	}
}

@(private)
_spl_basis_funcs :: proc(sp: ^_Spl, x: f64, b: []f64) {
	_spl_diff_table(sp, x, sp.ordm1)
	b[0] = 1
	for j in 1 ..= sp.ordm1 {
		saved := 0.0
		for r in 0 ..< j {
			den := sp.rdel[r] + sp.ldel[j - 1 - r]
			if den != 0 {
				term := b[r] / den
				b[r] = saved + sp.rdel[r] * term
				saved = sp.ldel[j - 1 - r] * term
			} else {
				if r != 0 || sp.rdel[r] != 0 {b[r] = saved}
				saved = 0
			}
		}
		b[j] = saved
	}
}

@(private)
_spl_evaluate :: proc(sp: ^_Spl, x: f64, nder_in: int) -> f64 {
	nder := nder_in
	ti := sp.curs // index of ti in knots
	outer := sp.ordm1
	if sp.boundary && nder == sp.ordm1 {return 0}
	for nder > 0 {
		nder -= 1
		lpt := ti - outer
		for k in 0 ..< outer {
			sp.a[k] =
				f64(outer) *
				(sp.a[k + 1] - sp.a[k]) /
				(sp.knots[lpt + k + outer] - sp.knots[lpt + k])
		}
		outer -= 1
	}
	_spl_diff_table(sp, x, outer)
	for outer > 0 {
		outer -= 1
		lp := outer
		rp := 0
		for k in 0 ..< outer + 1 {
			sp.a[k] =
				(sp.a[k + 1] * sp.ldel[lp] + sp.a[k] * sp.rdel[rp]) / (sp.rdel[rp] + sp.ldel[lp])
			lp -= 1
			rp += 1
		}
	}
	return sp.a[0]
}
