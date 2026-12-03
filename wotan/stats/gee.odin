package stats

import w "../core"
import "core:math"
import "core:slice"
import "core:strings"

// Generalized estimating equations (Liang and Zeger 1986) for clustered or
// longitudinal data, with the conventions of R's gee package (Carey), which
// statsmodels' GEE follows for the independence and exchangeable
// structures:
//
//     sum_i D_i' V_i^-1 (y_i - mu_i) = 0,   V_i = phi A_i^1/2 R(alpha) A_i^1/2,
//
// mu = g^-1(x beta + offset) with a GLM family and link, A_i the variance
// function, R the working correlation. The scale and correlation are the
// moment estimates from the Pearson residuals e = (y - mu) / sqrt(V(mu)):
//
//     phi   = sum e^2 / (N - p),
//     exchangeable: alpha = sum_i sum_{j<k} e_ij e_ik / (phi (sum_i n_i (n_i - 1) / 2 - p)),
//     AR(1): alpha = mean_i [sum_t e_it e_i,t+1 / (n_i - 1)] / mean_i [e_i'e_i / n_i]
//            (means over the clusters of more than one, and over all clusters),
//     unstructured: R_jk = mean_i e_ij e_ik / mean_i [e_i'e_i / n_i],
//
// with positions in the cluster (the data order) as time. The estimates are
// iterated to the exact fixed point (gee stops at a relative change of 1e-3
// by default). Covariances: robust (sandwich), naive (model based) and the
// bias-reduced sandwich of Mancl and DeRouen (statsmodels' "bias_reduced").

Gee_Correlation :: enum {
	Independence,
	Exchangeable,
	AR1, // by position within the cluster
	Unstructured, // by position within the cluster
}

Gee_Cov :: enum {
	Robust, // sandwich (the zero value)
	Naive, // model based: phi (sum D'V^-1 D)^-1
	Bias_Reduced, // Mancl-DeRouen sandwich with (I - H_ii)^-1 e_i
}

// Options of gee and gee_from_df. The zero value uses the family's
// canonical link, an independence working correlation, robust standard
// errors, an intercept and 95% intervals.
Gee_Options :: struct {
	link:         Link,
	correlation:  Gee_Correlation,
	cov:          Gee_Cov, // the covariance behind std_errors and the tests
	offset:       []f64, // added to x beta (nil = 0)
	scale:        f64, // fixed phi > 0 (0 = estimated, also for the binomial and Poisson as R's gee; statsmodels fixes 1 for those)
	nb_alpha:     f64, // Negative_Binomial: the fixed alpha of mu + alpha mu^2 (0 = 1, as statsmodels)
	no_intercept: bool,
	confidence:   f64, // level of the intervals (0 = 0.95)
	max_iter:     int, // iterations (0 = 100)
}

Gee_Result :: struct {
	family:              Family,
	link:                Link,
	correlation:         Gee_Correlation,
	names:               []string, // "Intercept", then the predictors
	params:              []f64,
	std_errors:          []f64, // from cov
	statistics:          []f64, // params / std_errors, compared with the standard normal
	p_values:            []f64, // two-sided
	ci_low:              []f64,
	ci_high:             []f64,
	cov:                 []f64, // the covariance chosen in the options
	cov_robust:          []f64,
	cov_naive:           []f64,
	scale:               f64, // phi
	alpha:               f64, // exchangeable or AR(1) correlation (NaN otherwise)
	working_correlation: []f64, // R for the largest cluster, m x m row-major
	max_cluster_size:    int, // m
	fitted:              []f64, // mu of each observation
	linear_predictor:    []f64,
	n:                   int, // observations
	n_clusters:          int,
	iterations:          int,
	converged:           bool,
}

// Fits y on the columns x[j] named names[j] with observations grouped
// into clusters by groups (any integer ids; the order within a cluster is
// the data order). Returns ok = false for invalid input: lengths that
// differ, non-finite values, responses outside the family's range,
// collinear columns, fewer observations than parameters, a fixed scale
// <= 0, or a starting GLM fit that fails.
//
//     res, _ := stats.gee(seizures, {treatment, age}, {"treatment", "age"}, patient, .Poisson, {correlation = .Exchangeable})
//     defer stats.gee_destroy(&res)
gee :: proc(
	y: []f64,
	x: [][]f64,
	names: []string,
	groups: []int,
	family: Family,
	options := Gee_Options{},
	allocator := context.allocator,
) -> (
	res: Gee_Result,
	ok: bool,
) {
	n := len(y)
	o := options
	if len(names) != len(x) || n == 0 || len(groups) != n || !_all_finite(y) {return {}, false}
	for c in x {if len(c) != n || !_all_finite(c) {return {}, false}}
	if o.offset != nil && (len(o.offset) != n || !_all_finite(o.offset)) {return {}, false}
	conf := o.confidence if o.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	if !(o.scale >= 0) ||
	   math.is_inf(o.scale) ||
	   o.nb_alpha < 0 ||
	   math.is_inf(o.nb_alpha) {return {}, false}
	for v in y {
		switch family {
		case .Binomial:
			if v < 0 || v > 1 {return {}, false}
		case .Poisson, .Negative_Binomial:
			if v < 0 {return {}, false}
		case .Gamma, .Inverse_Gaussian:
			if !(v > 0) {return {}, false}
		case .Gaussian:
		}
	}
	icpt := !o.no_intercept
	k0 := 1 if icpt else 0
	p := len(x) + k0
	if p == 0 || n <= p {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	link := o.link if o.link != .Default else _canonical_link(family)
	nb_alpha := o.nb_alpha if o.nb_alpha > 0 else 1

	// clusters: the rows of each id in data order
	order := make([]int, n, ta)
	for i in 0 ..< n {order[i] = i}
	{
		ids := groups
		Key :: struct {
			id, row: int,
		}
		keys := make([]Key, n, ta)
		for i in 0 ..< n {keys[i] = {ids[i], i}}
		slice.sort_by(
			keys,
			proc(a, b: Key) -> bool {return a.id < b.id || a.id == b.id && a.row < b.row},
		)
		for k, i in keys {order[i] = k.row}
	}
	starts := make([dynamic]int, 0, ta)
	for i in 0 ..< n {if i == 0 || groups[order[i]] != groups[order[i - 1]] {append(&starts, i)}}
	append(&starts, n)
	m := _Gee {
		n       = n,
		p       = p,
		y       = y,
		off     = o.offset,
		family  = family,
		link    = link,
		alpha   = nb_alpha,
		corr    = o.correlation,
		order   = order,
		starts  = starts[:],
		fix_phi = o.scale,
	}
	nc := len(starts) - 1
	for c in 0 ..< nc {m.max_size = max(m.max_size, starts[c + 1] - starts[c])}
	shift: []f64
	m.cols, shift = _centred_design(x, nil, icpt, n)
	{
		ones := make([]f64, n, ta)
		for &v in ones {v = 1}
		_, _ = _wqr(m.cols, ones, nil) or_return
	}
	// start: the GLM fit (the independence GEE), in centred coordinates
	theta := make([]f64, p, ta)
	{
		g := glm(
			y,
			x,
			names,
			family,
			{link = link, offset = o.offset, alpha = nb_alpha, no_intercept = !icpt},
			ta,
		) or_return
		copy(theta, g.params)
		if icpt {for j in 1 ..< p {theta[0] += shift[j] * g.params[j]}}
	}
	max_iter := o.max_iter if o.max_iter > 0 else 100
	iters, conv := _gee_iterate(&m, theta, max_iter) or_return

	// final scale, correlation and covariances at theta
	_gee_moments(&m, theta) or_return
	B, meat, bc := _gee_matrices(&m, theta, o.cov == .Bias_Reduced) or_return
	Bi := make([]f64, p * p, ta)
	if !_lu_inverse(B, Bi, p) {for &v in Bi {v = math.nan_f64()}}
	sandwich :: proc(Bi, M: []f64, p: int) -> []f64 {
		t := make([]f64, p * p, context.temp_allocator)
		r := make([]f64, p * p, context.temp_allocator)
		for i in 0 ..< p {for j in 0 ..< p {s := 0.0; for k in 0 ..< p {s += Bi[i * p + k] * M[k * p + j]}; t[i * p + j] = s}}
		for i in 0 ..< p {for j in 0 ..< p {s := 0.0; for k in 0 ..< p {s += t[i * p + k] * Bi[k * p + j]}; r[i * p + j] = s}}
		return r
	}
	naive := make([]f64, p * p, ta)
	for v, i in Bi {naive[i] = m.phi * v}
	sh := [][]f64{shift}
	st := []int{0}
	res.params = _ml_uncentre_params(theta, st, sh, allocator)
	res.cov_robust = _ml_uncentre_cov(sandwich(Bi, meat, p), st, sh, allocator)
	res.cov_naive = _ml_uncentre_cov(naive, st, sh, allocator)
	switch o.cov {
	case .Robust:
		res.cov = slice.clone(res.cov_robust, allocator)
	case .Naive:
		res.cov = slice.clone(res.cov_naive, allocator)
	case .Bias_Reduced:
		res.cov = _ml_uncentre_cov(sandwich(Bi, bc, p), st, sh, allocator)
	}
	res.std_errors, res.statistics, res.p_values, res.ci_low, res.ci_high = _ml_table(
		res.params,
		res.cov,
		conf,
		allocator,
	)
	res.family, res.link, res.correlation = family, link, o.correlation
	res.scale = m.phi
	res.alpha =
		m.rho if o.correlation == .Exchangeable || o.correlation == .AR1 else math.nan_f64()
	res.max_cluster_size = m.max_size
	mm := m.max_size
	res.working_correlation = make([]f64, mm * mm, allocator)
	for j in 0 ..< mm {for k in 0 ..< mm {res.working_correlation[j * mm + k] = _gee_r(&m, j, k)}}
	res.n, res.n_clusters = n, nc
	res.iterations, res.converged = iters, conv
	res.names = make([]string, p, allocator)
	if icpt {res.names[0] = strings.clone("Intercept", allocator)}
	for s, j in names {res.names[j + k0] = strings.clone(s, allocator)}
	res.fitted = make([]f64, n, allocator)
	res.linear_predictor = make([]f64, n, allocator)
	for i in 0 ..< n {
		eta := 0.0
		for c, j in m.cols {eta += theta[j] * c[i]}
		if o.offset != nil {eta += o.offset[i]}
		res.linear_predictor[i] = eta
		res.fitted[i], _, _ = _linkinv(link, eta)
	}
	return res, true
}

// gee on DataFrame columns: response and predictors as in glm_from_df
// (String predictors become dummy columns name[T.label]); groups names the
// cluster column (String, Int or Bool); offset optionally a numeric
// column, whose option is then ignored. Rows with a null in any used
// column are dropped.
gee_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	groups: string,
	family: Family,
	options := Gee_Options{},
	offset := "",
	allocator := context.allocator,
) -> (
	res: Gee_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	codes, _ := _group_codes(df, groups, ta) or_return
	yc := _numeric_column(df, response) or_return
	if yc.len != len(codes) {return {}, false}
	yv := make([]f64, yc.len, ta)
	for i in 0 ..< yc.len {
		v, null := w.column_at_numeric(yc, i)
		yv[i] = math.nan_f64() if null || codes[i] < 0 else v
	}
	rows: []int
	y, cols, nm, _, ov := _regression_frame(
		df,
		response,
		predictors,
		"",
		offset,
		yv,
		&rows,
	) or_return
	g := make([]int, len(y), ta)
	for r, i in rows {g[i] = codes[r]}
	o := options
	o.offset = ov
	return gee(y, cols, nm, g, family, o, allocator)
}

gee_destroy :: proc(r: ^Gee_Result, allocator := context.allocator) {
	for s in r.names {delete(s, allocator)}
	delete(r.names, allocator)
	delete(r.params, allocator)
	delete(r.std_errors, allocator)
	delete(r.statistics, allocator)
	delete(r.p_values, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	delete(r.cov, allocator)
	delete(r.cov_robust, allocator)
	delete(r.cov_naive, allocator)
	delete(r.working_correlation, allocator)
	delete(r.fitted, allocator)
	delete(r.linear_predictor, allocator)
	r^ = {}
}

// Means mu = g^-1(x beta + offset) for new observations: x[j] holds
// predictor j as in the fit (without the intercept column).
gee_predict :: proc(
	r: ^Gee_Result,
	x: [][]f64,
	offset: []f64 = nil,
	allocator := context.allocator,
) -> (
	mean: []f64,
	ok: bool,
) {
	p := len(r.params)
	k0 := p - len(x)
	if k0 < 0 || k0 > 1 {return nil, false}
	n := len(x[0]) if len(x) > 0 else (len(offset) if offset != nil else 1)
	for c in x {if len(c) != n {return nil, false}}
	if offset != nil && len(offset) != n {return nil, false}
	mean = make([]f64, n, allocator)
	for i in 0 ..< n {
		e := r.params[0] if k0 == 1 else 0
		for c, j in x {e += r.params[j + k0] * c[i]}
		if offset != nil {e += offset[i]}
		mean[i], _, _ = _linkinv(r.link, e)
	}
	return mean, true
}

// ---------------------------------------------------------------------------
// internals

@(private)
_Gee :: struct {
	n, p:     int,
	y:        []f64,
	cols:     [][]f64, // centred design
	off:      []f64,
	family:   Family,
	link:     Link,
	alpha:    f64, // negative binomial alpha
	corr:     Gee_Correlation,
	order:    []int, // rows by cluster
	starts:   []int, // cluster c = order[starts[c] ..< starts[c+1]]
	max_size: int,
	fix_phi:  f64,
	// current moment estimates
	phi:      f64,
	rho:      f64, // exchangeable / AR(1)
	unstr:    []f64, // max_size^2
}

// working correlation between positions j and k
@(private)
_gee_r :: proc(m: ^_Gee, j, k: int) -> f64 {
	if j == k {return 1}
	switch m.corr {
	case .Independence:
		return 0
	case .Exchangeable:
		return m.rho
	case .AR1:
		return math.pow(m.rho, f64(abs(j - k)))
	case .Unstructured:
		return m.unstr[j * m.max_size + k]
	}
	return 0
}

// mu, dmu/deta and the Pearson residual of row i
@(private)
_gee_row :: proc(m: ^_Gee, theta: []f64, i: int) -> (dmu, sd, e: f64, ok: bool) {
	eta := 0.0
	for c, j in m.cols {eta += theta[j] * c[i]}
	if m.off != nil {eta += m.off[i]}
	mu, muc, d := _linkinv(m.link, eta)
	if !_mu_ok(m.family, mu, muc) {return}
	v := _variance(m.family, mu, muc, m.alpha)
	if !(v > 0) {return}
	sd = math.sqrt(v)
	return d, sd, (m.y[i] - mu) / sd, true
}

// phi and the correlation parameters from the Pearson residuals at theta
@(private)
_gee_moments :: proc(m: ^_Gee, theta: []f64) -> bool {
	n, p := m.n, m.p
	e := make([]f64, n, context.temp_allocator)
	ss := 0.0
	for i in 0 ..< n {
		_, _, ei, ok := _gee_row(m, theta, i)
		if !ok {return false}
		e[i] = ei
		ss += ei * ei
	}
	m.phi = m.fix_phi if m.fix_phi > 0 else ss / f64(n - p)
	phi_lz := ss / f64(n - p) // the correlation always uses the estimated scale, as gee
	nc := len(m.starts) - 1
	switch m.corr {
	case .Independence:
	case .Exchangeable:
		num, pairs := 0.0, 0.0
		for c in 0 ..< nc {
			rows := m.order[m.starts[c]:m.starts[c + 1]]
			s, s2 := 0.0, 0.0
			for r in rows {s += e[r]; s2 += e[r] * e[r]}
			num += 0.5 * (s * s - s2)
			ni := f64(len(rows))
			pairs += 0.5 * ni * (ni - 1)
		}
		m.rho = num / (phi_lz * (pairs - f64(p)))
	case .AR1, .Unstructured:
		mm := m.max_size
		lag, norm, nns := 0.0, 0.0, 0
		if m.corr == .Unstructured {
			m.unstr = make([]f64, mm * mm, context.temp_allocator)
		}
		for c in 0 ..< nc {
			rows := m.order[m.starts[c]:m.starts[c + 1]]
			ni := len(rows)
			s2 := 0.0
			for r in rows {s2 += e[r] * e[r]}
			norm += s2 / f64(ni)
			if ni < 2 {continue}
			nns += 1
			if m.corr == .AR1 {
				l := 0.0
				for t in 1 ..< ni {l += e[rows[t]] * e[rows[t - 1]]}
				lag += l / f64(ni - 1)
			} else {
				for j in 0 ..< ni {for k in 0 ..< ni {m.unstr[j * mm + k] += e[rows[j]] * e[rows[k]]}}
			}
		}
		f := f64(nc) / (norm * f64(nns)) if nns > 0 else 0
		if m.corr == .AR1 {
			m.rho = lag * f
		} else {
			for &v in m.unstr {v *= f}
		}
	}
	return true
}

// R^-1 of the first ni positions (unstructured), computed once per size
@(private)
_gee_unstr_inverse :: proc(m: ^_Gee, ni: int, cache: [][]f64) -> ([]f64, bool) {
	if cache[ni] != nil {return cache[ni], true}
	ta := context.temp_allocator
	r := make([]f64, ni * ni, ta)
	for j in 0 ..< ni {for k in 0 ..< ni {r[j * ni + k] = _gee_r(m, j, k)}}
	inv := make([]f64, ni * ni, ta)
	if !_lu_inverse(r, inv, ni) {return nil, false}
	cache[ni] = inv
	return inv, true
}

// R_i^-1 v for a cluster of size ni (positions 0 .. ni-1); rinv holds
// R_i^-1 for the unstructured case
@(private)
_gee_rsolve :: proc(m: ^_Gee, ni: int, v: []f64, rinv: []f64) {
	switch m.corr {
	case .Independence:
	case .Exchangeable:
		a := m.rho
		s := 0.0
		for x in v {s += x}
		c := a / ((1 - a) * (1 + a * f64(ni - 1)))
		for &x in v {x = x / (1 - a) - c * s}
	case .AR1:
		if ni == 1 {return}
		// tridiagonal inverse: (1 / (1 - r^2)) [1, 1 + r^2, ..., 1 + r^2, 1] on the diagonal, -r beside it
		r := m.rho
		q := 1 / (1 - r * r)
		out := make([]f64, ni, context.temp_allocator)
		for t in 0 ..< ni {
			d := 1 + r * r if t > 0 && t < ni - 1 else 1
			s := d * v[t]
			if t > 0 {s -= r * v[t - 1]}
			if t < ni - 1 {s -= r * v[t + 1]}
			out[t] = q * s
		}
		copy(v, out)
	case .Unstructured:
		out := make([]f64, ni, context.temp_allocator)
		for i in 0 ..< ni {
			s := 0.0
			for k in 0 ..< ni {s += rinv[i * ni + k] * v[k]}
			out[i] = s
		}
		copy(v, out)
	}
}

// B = sum D~' R^-1 D~, the score U = sum D~' R^-1 e and the sandwich meats
// (plain and bias-reduced) at theta, with D~ = A^-1/2 D and e Pearson
// residuals (phi cancels from all of them)
@(private)
_gee_matrices :: proc(
	m: ^_Gee,
	theta: []f64,
	bias_reduced: bool,
	score: []f64 = nil,
) -> (
	B: []f64,
	meat: []f64,
	bc: []f64,
	ok: bool,
) {
	p := m.p
	ta := context.temp_allocator
	B = make([]f64, p * p, ta)
	meat = make([]f64, p * p, ta)
	if score != nil {for &v in score {v = 0}}
	nc := len(m.starts) - 1
	mm := m.max_size
	D := make([]f64, mm * p, ta) // D~ of a cluster, row-major
	RD := make([]f64, mm * p, ta) // R^-1 D~
	e := make([]f64, mm, ta)
	Re := make([]f64, mm, ta)
	col := make([]f64, mm, ta)
	u := make([]f64, p, ta)
	rinv: []f64
	cache := make([][]f64, mm + 1, ta) // R_i^-1 by cluster size (unstructured)
	for c in 0 ..< nc {
		rows := m.order[m.starts[c]:m.starts[c + 1]]
		ni := len(rows)
		for r, t in rows {
			dmu, sd, ei, rok := _gee_row(m, theta, r)
			if !rok {return}
			e[t] = ei
			for j in 0 ..< p {D[t * p + j] = dmu / sd * m.cols[j][r]}
		}
		if m.corr == .Unstructured {
			rinv = _gee_unstr_inverse(m, ni, cache) or_return
		}
		for j in 0 ..< p {
			for t in 0 ..< ni {col[t] = D[t * p + j]}
			_gee_rsolve(m, ni, col[:ni], rinv)
			for t in 0 ..< ni {RD[t * p + j] = col[t]}
		}
		copy(Re[:ni], e[:ni])
		_gee_rsolve(m, ni, Re[:ni], rinv)
		for j in 0 ..< p {
			s := 0.0
			for t in 0 ..< ni {s += D[t * p + j] * Re[t]}
			u[j] = s
			for k in 0 ..< p {
				b := 0.0
				for t in 0 ..< ni {b += D[t * p + j] * RD[t * p + k]}
				B[j * p + k] += b
			}
		}
		if score != nil {for j in 0 ..< p {score[j] += u[j]}}
		for j in 0 ..< p {for k in 0 ..< p {meat[j * p + k] += u[j] * u[k]}}
	}
	if !bias_reduced {return B, meat, nil, true}
	// Mancl-DeRouen: e_i replaced by (I - H_i)^-1 e_i, H_i = D~_i B^-1 D~_i' R_i^-1
	Bi := make([]f64, p * p, ta)
	if !_lu_inverse(B, Bi, p) {return}
	bc = make([]f64, p * p, ta)
	for c in 0 ..< nc {
		rows := m.order[m.starts[c]:m.starts[c + 1]]
		ni := len(rows)
		for r, t in rows {
			dmu, sd, ei, _ := _gee_row(m, theta, r)
			e[t] = ei
			for j in 0 ..< p {D[t * p + j] = dmu / sd * m.cols[j][r]}
		}
		if m.corr == .Unstructured {
			rinv = _gee_unstr_inverse(m, ni, cache) or_return
		}
		for j in 0 ..< p {
			for t in 0 ..< ni {col[t] = D[t * p + j]}
			_gee_rsolve(m, ni, col[:ni], rinv)
			for t in 0 ..< ni {RD[t * p + j] = col[t]}
		}
		// I - H with H[t, s] = sum_jk D[t, j] Bi[j, k] RD[s, k] (H = D Bi D' R^-1, R symmetric)
		A := make([]f64, ni * ni, ta)
		DB := make([]f64, ni * p, ta)
		for t in 0 ..< ni {for k in 0 ..< p {s := 0.0; for j in 0 ..< p {s += D[t * p + j] * Bi[j * p + k]}; DB[t * p + k] = s}}
		for t in 0 ..< ni {
			for s in 0 ..< ni {
				h := 0.0
				for k in 0 ..< p {h += DB[t * p + k] * RD[s * p + k]}
				A[t * ni + s] = (1 if t == s else 0) - h
			}
		}
		a := slice.clone(e[:ni], ta)
		if !_lu_solve_in_place(A, a, ni) {return}
		copy(Re[:ni], a)
		_gee_rsolve(m, ni, Re[:ni], rinv)
		for j in 0 ..< p {
			s := 0.0
			for t in 0 ..< ni {s += D[t * p + j] * Re[t]}
			u[j] = s
		}
		for j in 0 ..< p {for k in 0 ..< p {bc[j * p + k] += u[j] * u[k]}}
	}
	return B, meat, bc, true
}

// inverse of a (n x n, not modified) by Gaussian elimination with partial
// pivoting; false when a is singular. The working correlation need not be
// positive definite (an exchangeable alpha below -1 / (m - 1)): like R's
// gee, the equations are solved whenever it can be inverted.
@(private)
_lu_inverse :: proc(a, inv: []f64, n: int) -> bool {
	// Gauss-Jordan on [a | I]
	w := slice.clone(a, context.temp_allocator)
	for &v in inv {v = 0}
	for j in 0 ..< n {inv[j * n + j] = 1}
	for j in 0 ..< n {
		piv := j
		for i in j + 1 ..< n {if abs(w[i * n + j]) > abs(w[piv * n + j]) {piv = i}}
		if w[piv * n + j] == 0 {return false}
		if piv != j {
			for k in 0 ..< n {
				w[j * n + k], w[piv * n + k] = w[piv * n + k], w[j * n + k]
				inv[j * n + k], inv[piv * n + k] = inv[piv * n + k], inv[j * n + k]
			}
		}
		d := 1 / w[j * n + j]
		for k in 0 ..< n {w[j * n + k] *= d; inv[j * n + k] *= d}
		for i in 0 ..< n {
			if i == j {continue}
			f := w[i * n + j]
			if f == 0 {continue}
			for k in 0 ..< n {w[i * n + k] -= f * w[j * n + k]; inv[i * n + k] -= f * inv[j * n + k]}
		}
	}
	return true
}

// Gaussian elimination with partial pivoting, a (n x n) overwritten, b the solution
@(private)
_lu_solve_in_place :: proc(a, b: []f64, n: int) -> bool {
	for j in 0 ..< n {
		piv := j
		for i in j + 1 ..< n {if abs(a[i * n + j]) > abs(a[piv * n + j]) {piv = i}}
		if a[piv * n + j] == 0 {return false}
		if piv != j {
			for k in 0 ..< n {a[j * n + k], a[piv * n + k] = a[piv * n + k], a[j * n + k]}
			b[j], b[piv] = b[piv], b[j]
		}
		for i in j + 1 ..< n {
			f := a[i * n + j] / a[j * n + j]
			if f == 0 {continue}
			for k in j ..< n {a[i * n + k] -= f * a[j * n + k]}
			b[i] -= f * b[j]
		}
	}
	for i := n - 1; i >= 0; i -= 1 {
		s := b[i]
		for k in i + 1 ..< n {s -= a[i * n + k] * b[k]}
		b[i] = s / a[i * n + i]
	}
	return true
}

// alternate the moment estimates and Fisher scoring steps
// beta += B^-1 U to the fixed point
@(private)
_gee_iterate :: proc(
	m: ^_Gee,
	theta: []f64,
	max_iter: int,
) -> (
	iters: int,
	converged: bool,
	ok: bool,
) {
	p := m.p
	ta := context.temp_allocator
	U := make([]f64, p, ta)
	small := 0
	for iters < max_iter {
		iters += 1
		_gee_moments(m, theta) or_return
		B, _, _ := _gee_matrices(m, theta, false, U) or_return
		step := slice.clone(U, ta)
		if !_lu_solve_in_place(slice.clone(B, ta), step, p) {return iters, false, true}
		size := 0.0
		for j in 0 ..< p {
			size = max(size, abs(step[j]) / max(1, abs(theta[j])))
			theta[j] += step[j]
		}
		if math.is_nan(size) {return iters, false, true}
		if size < 1e-15 {return iters, true, true}
		// rounding floor: steps below 1e-12 that stop shrinking
		if size < 1e-12 {small += 1; if small >= 3 {return iters, true, true}}
	}
	return iters, false, true
}
