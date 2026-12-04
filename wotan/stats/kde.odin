package stats

import w "../core"
import la "../linalg"
import "core:math"
import "core:math/rand"
import "core:slice"

// Kernel density estimation: a smooth estimate of the density of a sample,
// the average of one small bump (the kernel) centred on every observation.
//
// Univariate estimates (kde) take any of nine kernels, optional weights and
// a bandwidth chosen by a rule (R's bw.nrd0, bw.nrd, bw.SJ, bw.ucv and
// bw.bcv) or given directly. The bandwidth is the standard deviation of the
// kernel, as in R's density(), so a rule gives about the same smoothing with
// every kernel. statsmodels' KDEUnivariate scales its kernels by their
// half-width instead: its bandwidth h equals h * kernel_std(kernel) here.
//
// The multivariate estimate (gaussian_kde) is scipy's gaussian_kde: a
// Gaussian kernel whose covariance is the data covariance times factor².
//
// Densities, distribution functions and grids are computed exactly from
// every observation (no binning, no FFT), to about 1e-15 relative.

// Kernel shape. Except for the Gaussian, each lives on a finite interval
// and is 0 outside it.
Kernel :: enum {
	Gaussian,
	Epanechnikov, // 3/4 (1 - t²)
	Uniform, // 1/2 (R's "rectangular")
	Triangular, // 1 - |t|
	Biweight, // 15/16 (1 - t²)², also called quartic
	Triweight, // 35/32 (1 - t²)³
	Tricube, // 70/81 (1 - |t|³)³
	Cosine, // π/4 cos(πt/2): statsmodels' "cos", R's "optcosine"
	Raised_Cosine, // (1 + cos πt) / 2: R's "cosine", statsmodels' "cos2"
}

// How kde chooses the bandwidth when none is given. All are R's, computed
// from the data without the weights (as R does).
Bandwidth_Rule :: enum {
	Silverman, // R's bw.nrd0, the default of density(): 0.9 min(sd, IQR/1.34) n^(-1/5)
	Scott, // R's bw.nrd: 1.06 min(sd, IQR/1.34) n^(-1/5)
	Sheather_Jones, // R's bw.SJ(method = "ste"): solve-the-equation plug-in
	Sheather_Jones_Dpi, // R's bw.SJ(method = "dpi"): direct plug-in
	Ucv, // R's bw.ucv: unbiased (least-squares) cross-validation
	Bcv, // R's bw.bcv: biased cross-validation
}

// Options of kde. The zero value is R's density(): Gaussian kernel,
// bandwidth by Silverman's rule, equal weights.
Kde_Options :: struct {
	kernel:    Kernel,
	rule:      Bandwidth_Rule,
	bandwidth: f64, // > 0: this bandwidth (standard deviation of the kernel), the rule is ignored
	adjust:    f64, // multiplies the bandwidth, as R's adjust (0 = 1)
	weights:   []f64, // one non-negative weight per value, normalised to sum 1; nil = equal
	bins:      int, // bins of the Sheather-Jones and cross-validation rules (0 = 1000, R's nb)
}

// A univariate kernel density estimate. Free it with kde_destroy.
Kde :: struct {
	x:           []f64, // the data, sorted; values of weight 0 are left out
	weights:     []f64, // normalised weights in the order of x; nil when all are equal
	kernel:      Kernel,
	bandwidth:   f64, // standard deviation of the kernel, adjust included
	_cum:        []f64, // _cum[i] = weight of x[:i], _rcum[i] = weight of x[i:] (weighted only)
	_rcum:       []f64,
	_log_wratio: f64, // log(max weight / min weight)
}

// Kernel density estimate of x. ok is false for an empty or non-finite x,
// weights of the wrong length, negative or all zero, a bandwidth or adjust
// that is negative or not finite, or a rule that cannot be computed (see
// kde_bandwidth).
//
//     k, _ := stats.kde(returns)                     // Gaussian, Silverman
//     defer stats.kde_destroy(&k)
//     fmt.println(stats.kde_pdf(&k, 0), stats.kde_cdf(&k, -0.02))
//     xs, ys := stats.kde_grid(&k)                   // 512 points, as density()
kde :: proc(
	x: []f64,
	options := Kde_Options{},
	allocator := context.allocator,
) -> (
	k: Kde,
	ok: bool,
) {
	n := len(x)
	if n == 0 || !_all_finite(x) {return {}, false}
	o := options
	if o.weights != nil {
		if len(o.weights) != n {return {}, false}
		total := 0.0
		for v in o.weights {
			if !(v >= 0) || math.is_inf(v) {return {}, false}
			total += v
		}
		if !(total > 0) {return {}, false}
	}
	adjust := o.adjust if o.adjust != 0 else 1
	if !(adjust > 0) || math.is_inf(adjust) {return {}, false}
	bw := o.bandwidth
	if bw != 0 {
		if !(bw > 0) || math.is_inf(bw) {return {}, false}
	} else {
		bins := o.bins if o.bins != 0 else 1000
		bw = kde_bandwidth(x, o.rule, bins) or_return
	}
	bw *= adjust
	if !(bw > 0) || math.is_inf(bw) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	idx := _order(x)
	if o.weights == nil {
		k.x = make([]f64, n, allocator)
		for i in 0 ..< n {k.x[i] = x[idx[i]]}
	} else {
		m := 0
		total: _Sum
		wmax, wmin := 0.0, math.inf_f64(1)
		for v in o.weights {
			if v > 0 {
				m += 1
				_sum_add(&total, v)
				wmax = max(wmax, v)
				wmin = min(wmin, v)
			}
		}
		t := _sum(total)
		k.x = make([]f64, m, allocator)
		k.weights = make([]f64, m, allocator)
		j := 0
		for i in idx {
			if o.weights[i] > 0 {
				k.x[j] = x[i]
				k.weights[j] = o.weights[i] / t
				j += 1
			}
		}
		k._cum = make([]f64, m + 1, allocator)
		k._rcum = make([]f64, m + 1, allocator)
		s: _Sum
		for i in 0 ..< m {
			_sum_add(&s, k.weights[i])
			k._cum[i + 1] = _sum(s)
		}
		s = {}
		for i := m - 1; i >= 0; i -= 1 {
			_sum_add(&s, k.weights[i])
			k._rcum[i] = _sum(s)
		}
		k._log_wratio = math.ln(wmax / wmin)
	}
	k.kernel = o.kernel
	k.bandwidth = bw
	return k, true
}

kde_destroy :: proc(k: ^Kde, allocator := context.allocator) {
	delete(k.x, allocator)
	delete(k.weights, allocator)
	delete(k._cum, allocator)
	delete(k._rcum, allocator)
	k^ = {}
}

// Standard deviation of a kernel in its usual form on [-1, 1] (1 for the
// Gaussian). A statsmodels bandwidth h (the half-width) is the bandwidth
// h * kernel_std(kernel) here.
kernel_std :: proc(kernel: Kernel) -> f64 {
	switch kernel {
	case .Gaussian:
		return 1
	case .Epanechnikov:
		return 0.44721359549995793928 // sqrt(1/5)
	case .Uniform:
		return 0.57735026918962576451 // sqrt(1/3)
	case .Triangular:
		return 0.40824829046386301637 // sqrt(1/6)
	case .Biweight:
		return 0.37796447300922722721 // sqrt(1/7)
	case .Triweight:
		return 1.0 / 3
	case .Tricube:
		return 0.37952126778264466628 // sqrt(35/243)
	case .Cosine:
		return 0.43523617825657738405 // sqrt(1 - 8/π²)
	case .Raised_Cosine:
		return 0.35894658013907755566 // sqrt(1/3 - 2/π²)
	}
	return math.nan_f64()
}

// Estimated density at x.
kde_pdf :: proc(k: ^Kde, x: f64) -> f64 {
	n := len(k.x)
	if n == 0 || math.is_nan(x) {return math.nan_f64()}
	if math.is_inf(x) {return 0}
	if k.kernel == .Gaussian {
		lo, hi := _kde_gauss_window(k, x)
		s: _Sum
		for i in lo ..< hi {
			u, _ := _kde_tc(x, k.x[i], k.bandwidth)
			_sum_add(&s, _kde_w(k, i) * math.exp(-0.5 * u * u))
		}
		return _sum(s) / (k.bandwidth * math.sqrt(2 * math.PI))
	}
	a := k.bandwidth / kernel_std(k.kernel)
	lo, hi := _kde_range(k.x, x - a, x + a)
	s: _Sum
	for i in lo ..< hi {
		t, c := _kde_tc(x, k.x[i], a)
		_sum_add(&s, _kde_w(k, i) * _kernel_pdf(k.kernel, t, c))
	}
	return _sum(s) / a
}

// Logarithm of the estimated density at x; for the Gaussian kernel finite
// even where the density underflows to 0 far from the data.
kde_logpdf :: proc(k: ^Kde, x: f64) -> f64 {
	p := kde_pdf(k, x)
	if k.kernel != .Gaussian || math.is_nan(p) || p > 1e-280 || math.is_inf(x) {return math.ln(p)}
	// log-sum-exp over the observations that matter
	lo, hi := _kde_gauss_window(k, x)
	if lo >= hi {
		j := _kde_nearest(k.x, x)
		lo, hi = j, j + 1
	}
	lmax := math.inf_f64(-1)
	for i in lo ..< hi {
		u, _ := _kde_tc(x, k.x[i], k.bandwidth)
		lmax = max(lmax, math.ln(_kde_w(k, i)) - 0.5 * u * u)
	}
	s: _Sum
	for i in lo ..< hi {
		u, _ := _kde_tc(x, k.x[i], k.bandwidth)
		_sum_add(&s, math.exp(math.ln(_kde_w(k, i)) - 0.5 * u * u - lmax))
	}
	return lmax + math.ln(_sum(s)) - math.ln(k.bandwidth * math.sqrt(2 * math.PI))
}

// Estimated distribution function P(X <= x).
kde_cdf :: proc(k: ^Kde, x: f64) -> f64 {
	return _kde_tail(k, x, false)
}

// Estimated upper tail P(X > x), accurate where it is small.
kde_sf :: proc(k: ^Kde, x: f64) -> f64 {
	return _kde_tail(k, x, true)
}

// The density at each of the points (delete the result).
kde_evaluate :: proc(k: ^Kde, points: []f64, allocator := context.allocator) -> []f64 {
	out := make([]f64, len(points), allocator)
	for p, i in points {out[i] = kde_pdf(k, p)}
	return out
}

// The density on n equally spaced points from min(x) - cut * bandwidth to
// max(x) + cut * bandwidth, the grid of R's density(). Delete both slices.
kde_grid :: proc(
	k: ^Kde,
	n := 512,
	cut := 3.0,
	allocator := context.allocator,
) -> (
	x: []f64,
	density: []f64,
) {
	if n < 2 || len(k.x) == 0 {return nil, nil}
	from := k.x[0] - cut * k.bandwidth
	to := k.x[len(k.x) - 1] + cut * k.bandwidth
	x = make([]f64, n, allocator)
	step := (to - from) / f64(n - 1)
	for i in 0 ..< n {x[i] = from + f64(i) * step}
	x[n - 1] = to
	return x, kde_evaluate(k, x, allocator)
}

// n draws from the estimated density: an observation picked by weight plus
// a draw from the kernel (delete the result). Uses context.random_generator.
kde_sample :: proc(k: ^Kde, n: int, allocator := context.allocator) -> []f64 {
	out := make([]f64, max(n, 0), allocator)
	m := len(k.x)
	if m == 0 {return out}
	a := k.bandwidth / kernel_std(k.kernel)
	for i in 0 ..< len(out) {
		j: int
		if k.weights == nil {
			j = min(int(rand.float64() * f64(m)), m - 1)
		} else {
			u := rand.float64()
			// first j with _cum[j + 1] > u
			lo, hi := 0, m - 1
			for lo < hi {
				mid := (lo + hi) / 2
				if k._cum[mid + 1] > u {hi = mid} else {lo = mid + 1}
			}
			j = lo
		}
		out[i] = k.x[j] + a * _kernel_random(k.kernel)
	}
	return out
}

// ---------------------------------------------------------------------------
// bandwidth rules

// Bandwidth of a rule for the data x, the standard deviation of the kernel
// (R's bw.* functions). ok is false with fewer than 2 values, a non-finite
// value, bins < 1, a rule that gives no positive bandwidth (Scott's rule
// when both the standard deviation and the IQR are 0; the binned rules for
// constant data or data too sparse for Sheather-Jones), or lower/upper
// given but not 0 < lower < upper.
//
// Sheather_Jones, Ucv and Bcv search [lower, upper]; 0 gives R's defaults
// 0.1 hmax and hmax, hmax = 1.144 n^(-1/5) times the scale (min(sd,
// IQR/1.349) for Sheather-Jones, sd for the cross-validations). For
// Sheather_Jones a default interval is widened until it holds the root,
// as in R. Unlike R, the bandwidth is found to full precision: R stops
// at a tolerance of 0.1 * lower (1% of hmax), so its bandwidths differ in
// the third digit. Ucv and Bcv return the smallest value of the criterion
// in the interval; at an end of the interval (R warns there) the end is
// returned, and a wider interval may hold a better minimum.
//
// The three use R's binned pair distances: the data range times 1.01 is
// cut into `bins` bins of width d, and pairs count as distance
// d * (difference of bin numbers), bin numbers truncating x / d toward 0.
// As in R, the result changes slightly when the data are shifted.
kde_bandwidth :: proc(
	x: []f64,
	rule := Bandwidth_Rule.Silverman,
	bins := 1000,
	lower := 0.0,
	upper := 0.0,
) -> (
	bw: f64,
	ok: bool,
) {
	n := len(x)
	if n < 2 || !_all_finite(x) || bins < 1 {return 0, false}
	w.TEMP_GUARD()
	if lower != 0 || upper != 0 {
		if !(lower > 0 && upper > lower) || math.is_inf(upper) {return 0, false}
	}
	_, v := _mean_var(x)
	sd := math.sqrt(v)
	nf := f64(n)
	switch rule {
	case .Silverman:
		lo := min(sd, _kde_iqr(x) / 1.34)
		if lo == 0 {
			lo = sd
			if lo == 0 {lo = abs(x[0])}
			if lo == 0 {lo = 1}
		}
		bw = 0.9 * lo * math.pow(nf, -0.2)
	case .Scott:
		bw = 1.06 * min(sd, _kde_iqr(x) / 1.34) * math.pow(nf, -0.2)
	case .Sheather_Jones, .Sheather_Jones_Dpi:
		b := _kde_bins(x, bins) or_return
		scale := min(sd, _kde_iqr(x) / 1.349)
		a := 1.24 * scale * math.pow(nf, -1.0 / 7)
		bb := 1.23 * scale * math.pow(nf, -1.0 / 9)
		b.c1 = 1 / (2 * math.sqrt(math.PI) * nf)
		b.td = -_kde_phi6(&b, bb)
		if !(b.td > 0) || math.is_inf(b.td) {return 0, false}
		if rule == .Sheather_Jones_Dpi {
			bw = math.pow(b.c1 / _kde_phi4(&b, math.pow(2.394 / (nf * b.td), 1.0 / 7)), 0.2)
		} else {
			b.alph2 = 1.357 * math.pow(_kde_phi4(&b, a) / b.td, 1.0 / 7)
			if math.is_nan(b.alph2) || math.is_inf(b.alph2) {return 0, false}
			lo, hi := lower, upper
			given := lo != 0
			if !given {
				hmax := 1.144 * scale * math.pow(nf, -0.2)
				lo, hi = 0.1 * hmax, hmax
			}
			flo, fhi := _kde_fsd(&b, lo), _kde_fsd(&b, hi)
			for itry := 1; flo * fhi > 0; itry += 1 {
				if itry > 99 || given {return 0, false}
				if itry % 2 == 1 {
					hi *= 1.2
					fhi = _kde_fsd(&b, hi)
				} else {
					lo /= 1.2
					flo = _kde_fsd(&b, lo)
				}
			}
			if math.is_nan(flo * fhi) {return 0, false}
			bw = _kde_zeroin(_kde_fsd_fn, &b, lo, hi, flo, fhi)
		}
	case .Ucv, .Bcv:
		b := _kde_bins(x, bins) or_return
		lo, hi := lower, upper
		if lo == 0 {
			hmax := 1.144 * sd * math.pow(nf, -0.2)
			lo, hi = 0.1 * hmax, hmax
		}
		b.bcv = rule == .Bcv
		bw = _kde_cv_min(&b, lo, hi)
	}
	if !(bw > 0) || math.is_inf(bw) {return 0, false}
	return bw, true
}

// ---------------------------------------------------------------------------
// multivariate Gaussian KDE

// How gaussian_kde scales the data covariance (scipy's bw_method).
Kde_Factor :: enum {
	Scott, // neff^(-1/(d+4))
	Silverman, // (neff (d+2) / 4)^(-1/(d+4))
}

// A multivariate Gaussian kernel density estimate, scipy's gaussian_kde.
// Free it with gaussian_kde_destroy.
Gaussian_Kde :: struct {
	d:          int, // dimension
	n:          int, // observations
	points:     []f64, // the data, n x d row-major
	weights:    []f64, // normalised weights; nil when all are equal
	neff:       f64, // effective number of observations, 1 / Σ w²
	factor:     f64, // bandwidth factor
	covariance: []f64, // covariance of the kernel, d x d: data covariance x factor²
	_mean:      []f64, // weighted mean
	_z:         []f64, // L⁻¹ (x_i - mean), L the Cholesky factor of covariance
	_chol:      []f64,
	_log_norm:  f64, // log((2π)^(d/2) det L)
}

// Gaussian KDE of points, one observation per row, all rows the same length
// d. factor gives the bandwidth factor rule; bw_factor > 0 sets it
// directly (scipy's scalar bw_method). The data covariance is weighted as
// numpy's cov with aweights. ok is false with no rows, rows of different
// lengths, non-finite values, invalid weights, or a singular covariance
// (n <= d, or points on a line or plane).
gaussian_kde :: proc(
	points: [][]f64,
	factor := Kde_Factor.Scott,
	bw_factor := 0.0,
	weights: []f64 = nil,
	allocator := context.allocator,
) -> (
	k: Gaussian_Kde,
	ok: bool,
) {
	n := len(points)
	if n == 0 {return {}, false}
	d := len(points[0])
	if d == 0 {return {}, false}
	for p in points {if len(p) != d || !_all_finite(p) {return {}, false}}
	if !(bw_factor >= 0) || math.is_inf(bw_factor) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	wt := make([]f64, n, ta)
	if weights == nil {
		for i in 0 ..< n {wt[i] = 1 / f64(n)}
	} else {
		if len(weights) != n {return {}, false}
		t: _Sum
		for v in weights {
			if !(v >= 0) || math.is_inf(v) {return {}, false}
			_sum_add(&t, v)
		}
		tot := _sum(t)
		if !(tot > 0) {return {}, false}
		for i in 0 ..< n {wt[i] = weights[i] / tot}
	}
	w2: _Sum
	for v in wt {_sum_add(&w2, v * v)}
	sw2 := _sum(w2)
	neff := 1 / sw2
	if weights == nil {neff = f64(n)}
	df := f64(d)
	f := bw_factor
	if f == 0 {
		switch factor {
		case .Scott:
			f = math.pow(neff, -1 / (df + 4))
		case .Silverman:
			f = math.pow(neff * (df + 2) / 4, -1 / (df + 4))
		}
	}
	// weighted mean, refined by the mean residual
	mean := make([]f64, d, allocator)
	for j in 0 ..< d {
		s: _Sum
		for i in 0 ..< n {_sum_add(&s, wt[i] * points[i][j])}
		m := _sum(s)
		r: _Sum
		for i in 0 ..< n {_sum_add(&r, wt[i] * (points[i][j] - m))}
		mean[j] = m + _sum(r)
	}
	// covariance Σ w (x - m)(x - m)ᵀ / (1 - Σ w²), times factor²
	fact := 1 - sw2
	if weights == nil {fact = f64(n - 1) / f64(n)}
	cov := make([]f64, d * d, allocator)
	for a in 0 ..< d {
		for b in 0 ..= a {
			s: _Sum
			for i in 0 ..< n {_sum_add(&s, wt[i] * (points[i][a] - mean[a]) * (points[i][b] - mean[b]))}
			c := _sum(s) / fact * f * f
			cov[a * d + b] = c
			cov[b * d + a] = c
		}
	}
	chol := make([]f64, d * d, allocator)
	copy(chol, cov)
	good := n > 1 && fact > 0 && la.chol_factor(chol, d)
	if good {
		for j in 0 ..< d {
			// numerically singular: a pivot lost all but 7 digits of its diagonal
			if !(chol[j * d + j] * chol[j * d + j] > 1e-14 * cov[j * d + j]) {good = false}
		}
	}
	if !good {
		delete(mean, allocator)
		delete(cov, allocator)
		delete(chol, allocator)
		return {}, false
	}
	k.d, k.n = d, n
	k.points = make([]f64, n * d, allocator)
	k._z = make([]f64, n * d, allocator)
	for i in 0 ..< n {
		for j in 0 ..< d {
			k.points[i * d + j] = points[i][j]
			k._z[i * d + j] = points[i][j] - mean[j]
		}
		la.lower_solve(chol, d, k._z[i * d:(i + 1) * d])
	}
	if weights != nil {
		k.weights = make([]f64, n, allocator)
		copy(k.weights, wt)
	}
	k.neff = neff
	k.factor = f
	k.covariance = cov
	k._mean = mean
	k._chol = chol
	ld := 0.0
	for j in 0 ..< d {ld += math.ln(chol[j * d + j])}
	k._log_norm = 0.5 * df * math.ln(2 * math.PI) + ld
	return k, true
}

gaussian_kde_destroy :: proc(k: ^Gaussian_Kde, allocator := context.allocator) {
	delete(k.points, allocator)
	delete(k.weights, allocator)
	delete(k.covariance, allocator)
	delete(k._mean, allocator)
	delete(k._z, allocator)
	delete(k._chol, allocator)
	k^ = {}
}

// Estimated density at the point x (length d).
gaussian_kde_pdf :: proc(k: ^Gaussian_Kde, x: []f64) -> f64 {
	if k.n == 0 || len(x) != k.d {return math.nan_f64()}
	w.TEMP_GUARD()
	zy := make([]f64, k.d, context.temp_allocator)
	if !_kde_whiten(k, x, zy) {return math.nan_f64()}
	s: _Sum
	for i in 0 ..< k.n {
		q := _kde_dist2(k._z[i * k.d:(i + 1) * k.d], zy)
		wi := k.weights[i] if k.weights != nil else 1 / f64(k.n)
		_sum_add(&s, wi * math.exp(-0.5 * q))
	}
	p := _sum(s) * math.exp(-k._log_norm)
	if p > 1e-280 {return p}
	return math.exp(gaussian_kde_logpdf(k, x))
}

// Logarithm of the estimated density at x, finite far from the data.
gaussian_kde_logpdf :: proc(k: ^Gaussian_Kde, x: []f64) -> f64 {
	if k.n == 0 || len(x) != k.d {return math.nan_f64()}
	w.TEMP_GUARD()
	zy := make([]f64, k.d, context.temp_allocator)
	if !_kde_whiten(k, x, zy) {return math.nan_f64()}
	l := make([]f64, k.n, context.temp_allocator)
	lmax := math.inf_f64(-1)
	for i in 0 ..< k.n {
		wi := k.weights[i] if k.weights != nil else 1 / f64(k.n)
		l[i] = math.ln(wi) - 0.5 * _kde_dist2(k._z[i * k.d:(i + 1) * k.d], zy)
		lmax = max(lmax, l[i])
	}
	if math.is_inf(lmax) {return lmax}
	s: _Sum
	for v in l {_sum_add(&s, math.exp(v - lmax))}
	return lmax + math.ln(_sum(s)) - k._log_norm
}

// The density at each row of points (delete the result).
gaussian_kde_evaluate :: proc(
	k: ^Gaussian_Kde,
	points: [][]f64,
	allocator := context.allocator,
) -> []f64 {
	out := make([]f64, len(points), allocator)
	for p, i in points {out[i] = gaussian_kde_pdf(k, p)}
	return out
}

// n draws from the estimate, n x d row-major: draw i is out[i*d:(i+1)*d]
// (delete the result). Uses context.random_generator.
gaussian_kde_sample :: proc(k: ^Gaussian_Kde, n: int, allocator := context.allocator) -> []f64 {
	d := k.d
	out := make([]f64, max(n, 0) * d, allocator)
	if k.n == 0 {return out}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	z := make([]f64, d, context.temp_allocator)
	for i in 0 ..< max(n, 0) {
		j: int
		if k.weights == nil {
			j = min(int(rand.float64() * f64(k.n)), k.n - 1)
		} else {
			u := rand.float64()
			c := 0.0
			j = k.n - 1
			for v, t in k.weights {
				c += v
				if c > u {j = t; break}
			}
		}
		for a in 0 ..< d {z[a] = rand.norm_float64()}
		for a in 0 ..< d {
			s := k.points[j * d + a]
			for b in 0 ..= a {s += k._chol[a * d + b] * z[b]}
			out[i * d + a] = s
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// internals: kernels

@(private)
_kde_w :: #force_inline proc(k: ^Kde, i: int) -> f64 {
	return k.weights[i] if k.weights != nil else 1 / f64(len(k.x))
}

// t = (y - xi) / a and c = 1 - |t|, both to full relative accuracy: the
// difference y - xi is kept exactly (two-sum), so c stays accurate at the
// ends of a kernel's support where 1 - |t| cancels
@(private)
_kde_tc :: #force_inline proc(y, xi, a: f64) -> (t, c: f64) {
	s := y - xi
	bb := s - y
	err := (y - (s - bb)) + (-xi - bb) // y - xi = s + err exactly
	t = (s + err) / a
	c = ((a - abs(s)) - (err if s >= 0 else -err)) / a
	return
}

// density of the kernel in its usual form at t, c = 1 - |t|
@(private)
_kernel_pdf :: proc(kernel: Kernel, t, c: f64) -> f64 {
	if kernel == .Gaussian {return math.exp(-0.5 * t * t) / math.sqrt(2 * math.PI)}
	if c <= 0 {return 0} 	// open support, as R
	a := abs(t)
	q := c * (1 + a) // 1 - t², accurate near the ends
	switch kernel {
	case .Gaussian:
	case .Epanechnikov:
		return 0.75 * q
	case .Uniform:
		return 0.5
	case .Triangular:
		return c
	case .Biweight:
		return 0.9375 * q * q
	case .Triweight:
		return 1.09375 * q * q * q
	case .Tricube:
		r := c * (1 + a + a * a)
		return 70.0 / 81 * r * r * r
	case .Cosine:
		return math.PI / 4 * math.sin(math.PI / 2 * c)
	case .Raised_Cosine:
		s := math.sin(math.PI / 2 * c)
		return s * s
	}
	return 0
}

// distribution function of the kernel from its left end, at s = 1 + t in [0, 1]
@(private)
_kernel_cdf_low :: proc(kernel: Kernel, s: f64) -> f64 {
	switch kernel {
	case .Gaussian:
		return normal_cdf(STANDARD_NORMAL, s - 1)
	case .Uniform:
		return s / 2
	case .Triangular:
		return s * s / 2
	case .Epanechnikov:
		return s * s * (3 - s) / 4
	case .Biweight:
		return s * s * s * (20 + s * (-15 + 3 * s)) / 16
	case .Triweight:
		return s * s * s * s * (70 + s * (-84 + s * (35 - 5 * s))) / 32
	case .Tricube:
		p :=
			27.0 / 4 + s * (-81.0 / 5 + s * (18 + s * (-81.0 / 7 + s * (4.5 + s * (-1 + s / 10)))))
		return 70.0 / 81 * s * s * s * s * p
	case .Cosine:
		v := math.sin(math.PI / 4 * s)
		return v * v
	case .Raised_Cosine:
		// (πs - sin πs) / (2π), by its series for small πs
		y := math.PI * s
		if y < 0.5 {
			y2 := y * y
			term := y * y2 / 6
			sum := 0.0
			for j := 1; j < 12; j += 1 {
				sum += term
				term *= -y2 / f64((2 * j + 2) * (2 * j + 3))
			}
			return sum / (2 * math.PI)
		}
		return (y - math.sin(y)) / (2 * math.PI)
	}
	return 0
}

// distribution function of the kernel in its usual form at t, c = 1 - |t|
@(private)
_kernel_cdf :: proc(kernel: Kernel, t, c: f64) -> f64 {
	if kernel == .Gaussian {return normal_cdf(STANDARD_NORMAL, t)}
	if c <= 0 {return 0 if t < 0 else 1}
	if t <= 0 {return _kernel_cdf_low(kernel, c)}
	return 1 - _kernel_cdf_low(kernel, c)
}

// one draw from the kernel in its usual form
@(private)
_kernel_random :: proc(kernel: Kernel) -> f64 {
	switch kernel {
	case .Gaussian:
		return rand.norm_float64()
	case .Uniform:
		return 2 * rand.float64() - 1
	case .Triangular:
		return rand.float64() + rand.float64() - 1
	case .Epanechnikov, .Biweight, .Triweight:
		// 2 B - 1, B ~ Beta(m + 1, m + 1) with m = 1, 2, 3
		m := 1.0 if kernel == .Epanechnikov else (2.0 if kernel == .Biweight else 3.0)
		g1, g2 := _std_gamma(m + 1), _std_gamma(m + 1)
		return (g1 - g2) / (g1 + g2)
	case .Cosine:
		return 2 / math.PI * math.asin(2 * rand.float64() - 1)
	case .Tricube, .Raised_Cosine:
		// invert the distribution function by bisection and Newton
		u := rand.float64()
		lo, hi := -1.0, 1.0
		t := 0.0
		for _ in 0 ..< 100 {
			f := _kernel_cdf(kernel, t, 1 - abs(t)) - u
			if f > 0 {hi = t} else {lo = t}
			p := _kernel_pdf(kernel, t, 1 - abs(t))
			nt := t - f / p if p > 0 else 0.5 * (lo + hi)
			if !(nt > lo && nt < hi) {nt = 0.5 * (lo + hi)}
			if abs(nt - t) <= 1e-15 {return nt}
			t = nt
		}
		return t
	}
	return 0
}

// ---------------------------------------------------------------------------
// internals: windows and tails

// indices [lo, hi) of the sorted x inside [a, b]
@(private)
_kde_range :: proc(x: []f64, a, b: f64) -> (lo, hi: int) {
	lo, _ = slice.binary_search_by(x, a, proc(v, key: f64) -> slice.Ordering {
		return .Less if v < key else .Greater
	})
	hi, _ = slice.binary_search_by(x, b, proc(v, key: f64) -> slice.Ordering {
		return .Less if v <= key else .Greater
	})
	return
}

// index of the observation nearest to y
@(private)
_kde_nearest :: proc(x: []f64, y: f64) -> int {
	p, _ := _kde_range(x, y, math.inf_f64(1))
	if p == len(x) {return p - 1}
	if p == 0 {return 0}
	return p if x[p] - y < y - x[p - 1] else p - 1
}

// Gaussian kernel: the observations whose terms matter at y. Leaving out
// those with u² > u_min² + 2 (ln n + 40 + ln(wmax/wmin)) changes the sum by
// less than e^-40 relative (u_min the nearest observation).
@(private)
_kde_gauss_window :: proc(k: ^Kde, y: f64) -> (lo, hi: int) {
	j := _kde_nearest(k.x, y)
	um := (y - k.x[j]) / k.bandwidth
	r := math.sqrt(um * um + 2 * (math.ln(f64(len(k.x))) + 40 + k._log_wratio))
	return _kde_range(k.x, y - r * k.bandwidth, y + r * k.bandwidth)
}

// weight of the observations below index i (upper: from index i on)
@(private)
_kde_cum :: proc(k: ^Kde, i: int, upper: bool) -> f64 {
	n := len(k.x)
	if k.weights == nil {
		return f64(n - i) / f64(n) if upper else f64(i) / f64(n)
	}
	return k._rcum[i] if upper else k._cum[i]
}

// P(X <= y), or P(X > y) when upper
@(private)
_kde_tail :: proc(k: ^Kde, y: f64, upper: bool) -> f64 {
	n := len(k.x)
	if n == 0 || math.is_nan(y) {return math.nan_f64()}
	if math.is_inf(y) {return 1 if (y > 0) != upper else 0}
	h := k.bandwidth
	lo, hi: int
	if k.kernel == .Gaussian {
		// terms beyond 8.7 h on the near side are 1 to within 4e-18; on the
		// far side they are left out by the window rule of the density
		j := _kde_nearest(k.x, y)
		um := abs(y - k.x[j]) / h
		r := math.sqrt(um * um + 2 * (math.ln(f64(n)) + 40 + k._log_wratio))
		if upper {
			lo, hi = _kde_range(k.x, y - r * h, y + 8.7 * h)
		} else {
			lo, hi = _kde_range(k.x, y - 8.7 * h, y + r * h)
		}
	} else {
		a := h / kernel_std(k.kernel)
		lo, hi = _kde_range(k.x, y - a, y + a)
	}
	a := h / kernel_std(k.kernel)
	s: _Sum
	// fully counted: below the window for the cdf, above it for the sf
	if upper {_sum_add(&s, _kde_cum(k, hi, true))} else {_sum_add(&s, _kde_cum(k, lo, false))}
	for i in lo ..< hi {
		t, c := _kde_tc(y, k.x[i], a)
		_sum_add(&s, _kde_w(k, i) * _kernel_cdf(k.kernel, -t if upper else t, c))
	}
	return min(_sum(s), 1)
}

// ---------------------------------------------------------------------------
// internals: binned bandwidth rules (R's bandwidths.c)

@(private)
_Kde_Bins :: struct {
	n:     f64,
	d:     f64, // bin width
	cnt:   []f64, // cnt[i]: pairs whose bins are i apart (temp allocator)
	c1:    f64,
	td:    f64,
	alph2: f64,
	bcv:   bool,
}

@(private)
_KDE_DELMAX :: 1000.0

@(private)
_kde_bins :: proc(x: []f64, nb: int) -> (b: _Kde_Bins, ok: bool) {
	n := len(x)
	xmin, xmax := slice.min(x), slice.max(x)
	rang := (xmax - xmin) * 1.01
	if rang == 0 {return {}, false}
	dd := rang / f64(nb)
	ta := context.temp_allocator
	// bin numbers as R: trunc(x / d); for few values far from 0 (beyond the
	// int range) R's pairwise code anchors them at the minimum instead
	anchored := f64(n) <= f64(nb) / 2 && (xmin / dd < -2147483648 || xmax / dd > 2147483647)
	idx := make([]f64, n, ta)
	for v, i in x {idx[i] = math.trunc((v - xmin) / dd) if anchored else math.trunc(v / dd)}
	imin := slice.min(idx)
	nbin := int(slice.max(idx) - imin) + 1
	occ := make([]f64, nbin, ta)
	for v in idx {occ[int(v - imin)] += 1}
	used := make([dynamic]int, 0, min(n, nbin), ta)
	for c, i in occ {if c > 0 {append(&used, i)}}
	cnt := make([]f64, nb, ta)
	for ii, a in used {
		wi := occ[ii]
		cnt[0] += wi * (wi - 1) / 2
		for jj in used[:a] {
			dist := min(ii - jj, nb - 1)
			cnt[dist] += wi * occ[jj]
		}
	}
	return {n = f64(n), d = dd, cnt = cnt}, true
}

// R's bw_phi4: estimate of the integrated squared second derivative
@(private)
_kde_phi4 :: proc(b: ^_Kde_Bins, h: f64) -> f64 {
	s: _Sum
	for c, i in b.cnt {
		delta := f64(i) * b.d / h
		delta *= delta
		if delta >= _KDE_DELMAX {break}
		if c != 0 {_sum_add(&s, c * math.exp(-delta / 2) * (delta * delta - 6 * delta + 3))}
	}
	sum := 2 * _sum(s) + b.n * 3
	return sum / (b.n * (b.n - 1) * math.pow(h, 5)) / math.sqrt(2 * math.PI)
}

// R's bw_phi6
@(private)
_kde_phi6 :: proc(b: ^_Kde_Bins, h: f64) -> f64 {
	s: _Sum
	for c, i in b.cnt {
		delta := f64(i) * b.d / h
		delta *= delta
		if delta >= _KDE_DELMAX {break}
		if c != 0 {
			_sum_add(
				&s,
				c *
				math.exp(-delta / 2) *
				(delta * delta * delta - 15 * delta * delta + 45 * delta - 15),
			)
		}
	}
	sum := 2 * _sum(s) - 15 * b.n
	return sum / (b.n * (b.n - 1) * math.pow(h, 7)) / math.sqrt(2 * math.PI)
}

// Sheather-Jones equation: (c1 / phi4(alph2 h^(5/7)))^(1/5) - h
@(private)
_kde_fsd :: proc(b: ^_Kde_Bins, h: f64) -> f64 {
	return math.pow(b.c1 / _kde_phi4(b, b.alph2 * math.pow(h, 5.0 / 7)), 0.2) - h
}

@(private)
_kde_fsd_fn :: proc(data: rawptr, h: f64) -> f64 {return _kde_fsd((^_Kde_Bins)(data), h)}

// cross-validation criterion: R's bw_ucv or bw_bcv
@(private)
_kde_cv :: proc(b: ^_Kde_Bins, h: f64) -> f64 {
	s: _Sum
	for c, i in b.cnt {
		delta := f64(i) * b.d / h
		delta *= delta
		if delta >= _KDE_DELMAX {break}
		if c == 0 {continue}
		if b.bcv {
			_sum_add(&s, c * math.exp(-delta / 4) * (delta * delta - 12 * delta + 12))
		} else {
			_sum_add(&s, c * (math.exp(-delta / 4) - math.sqrt(8.0) * math.exp(-delta / 2)))
		}
	}
	if b.bcv {
		return (1 + _sum(s) / (32 * b.n)) / (2 * b.n * h * math.sqrt(math.PI))
	}
	return (0.5 + _sum(s) / b.n) / (b.n * h * math.sqrt(math.PI))
}

// a function with the sign of the criterion's derivative in h
@(private)
_kde_cv_slope :: proc(b: ^_Kde_Bins, h: f64) -> f64 {
	s: _Sum
	for c, i in b.cnt {
		delta := f64(i) * b.d / h
		delta *= delta
		if delta >= _KDE_DELMAX {break}
		if c == 0 {continue}
		if b.bcv {
			e := math.exp(-delta / 4)
			_sum_add(
				&s,
				c *
				e *
				(delta * (delta * delta - 20 * delta + 60) / 2 -
						(delta * delta - 12 * delta + 12)),
			)
		} else {
			e4, e2 := math.exp(-delta / 4), math.sqrt(8.0) * math.exp(-delta / 2)
			_sum_add(&s, c * (delta * (e4 / 2 - e2) - e4 + e2))
		}
	}
	if b.bcv {return _sum(s) / (32 * b.n) - 1}
	return _sum(s) / b.n - 0.5
}

@(private)
_kde_cv_slope_fn :: proc(data: rawptr, h: f64) -> f64 {return _kde_cv_slope((^_Kde_Bins)(data), h)}

// smallest value of the criterion on [lo, hi]: a scan of 100 log-spaced
// bandwidths, then the root of the derivative next to the best one
@(private)
_kde_cv_min :: proc(b: ^_Kde_Bins, lo, hi: f64) -> f64 {
	G :: 100
	hs: [G]f64
	fs: [G]f64
	best := 0
	for j in 0 ..< G {
		hs[j] = lo * math.pow(hi / lo, f64(j) / f64(G - 1))
		if j == G - 1 {hs[j] = hi}
		fs[j] = _kde_cv(b, hs[j])
		if fs[j] < fs[best] {best = j}
	}
	g := _kde_cv_slope(b, hs[best])
	if g == 0 {return hs[best]}
	// look on the side the slope points to
	a, c := best, best + 1
	if g > 0 {a, c = best - 1, best}
	if a < 0 || c >= G {return hs[best]} 	// minimum at an end of the interval
	ga, gc := _kde_cv_slope(b, hs[a]), _kde_cv_slope(b, hs[c])
	if ga < 0 && gc > 0 {
		return _kde_zeroin(_kde_cv_slope_fn, b, hs[a], hs[c], ga, gc)
	}
	// no sign change: golden-section search on the criterion
	l, r := hs[max(best - 1, 0)], hs[min(best + 1, G - 1)]
	gr := (math.sqrt(5.0) - 1) / 2
	x1, x2 := r - gr * (r - l), l + gr * (r - l)
	f1, f2 := _kde_cv(b, x1), _kde_cv(b, x2)
	for _ in 0 ..< 200 {
		if r - l <= 1e-15 * r {break}
		if f1 < f2 {
			r, x2, f2 = x2, x1, f1
			x1 = r - gr * (r - l)
			f1 = _kde_cv(b, x1)
		} else {
			l, x1, f1 = x1, x2, f2
			x2 = l + gr * (r - l)
			f2 = _kde_cv(b, x2)
		}
	}
	m := 0.5 * (l + r)
	return m if _kde_cv(b, m) <= fs[best] else hs[best]
}

// Brent's root finder on [a, b] with f(a) = fa, f(b) = fb of opposite signs
@(private)
_kde_zeroin :: proc(
	f: proc(data: rawptr, x: f64) -> f64,
	data: rawptr,
	a_in, b_in, fa_in, fb_in: f64,
) -> f64 {
	a, b, fa, fb := a_in, b_in, fa_in, fb_in
	if fa == 0 {return a}
	if fb == 0 {return b}
	c, fc := a, fa
	d := b - a
	e := d
	for _ in 0 ..< 200 {
		if (fb > 0) == (fc > 0) {
			c, fc = a, fa
			d = b - a
			e = d
		}
		if abs(fc) < abs(fb) {
			a, b, c = b, c, b
			fa, fb, fc = fb, fc, fb
		}
		tol := 2 * 2.220446049250313e-16 * abs(b) + 1e-300
		m := 0.5 * (c - b)
		if abs(m) <= tol || fb == 0 {return b}
		if abs(e) < tol || abs(fa) <= abs(fb) {
			d = m
			e = m
		} else {
			s := fb / fa
			p, q: f64
			if a == c {
				p = 2 * m * s
				q = 1 - s
			} else {
				qq := fa / fc
				r := fb / fc
				p = s * (2 * m * qq * (qq - r) - (b - a) * (r - 1))
				q = (qq - 1) * (r - 1) * (s - 1)
			}
			if p > 0 {q = -q} else {p = -p}
			if 2 * p < min(3 * m * q - abs(tol * q), abs(e * q)) {
				e = d
				d = p / q
			} else {
				d = m
				e = m
			}
		}
		a, fa = b, fb
		b += d if abs(d) > tol else (tol if m > 0 else -tol)
		fb = f(data, b)
	}
	return b
}

// interquartile range, quantiles of R's type 7; both quantiles are taken
// relative to a value of the sample, so a large common offset costs nothing
@(private)
_kde_iqr :: proc(x: []f64) -> f64 {
	s := _sorted(x)
	q :: proc(s: []f64, p, c: f64) -> f64 {
		h := f64(len(s) - 1) * p
		lo := int(math.floor(h))
		if lo + 1 >= len(s) {return s[len(s) - 1] - c}
		g := h - f64(lo)
		return (1 - g) * (s[lo] - c) + g * (s[lo + 1] - c)
	}
	c := s[int(math.floor(f64(len(s) - 1) * 0.25))]
	return q(s, 0.75, c) - q(s, 0.25, c)
}

// ---------------------------------------------------------------------------
// internals: multivariate

// zy = L⁻¹ (x - mean)
@(private)
_kde_whiten :: proc(k: ^Gaussian_Kde, x: []f64, zy: []f64) -> bool {
	for j in 0 ..< k.d {
		if math.is_nan(x[j]) {return false}
		zy[j] = x[j] - k._mean[j]
	}
	la.lower_solve(k._chol, k.d, zy)
	return true
}

@(private)
_kde_dist2 :: #force_inline proc(a, b: []f64) -> f64 {
	s := 0.0
	for i in 0 ..< len(a) {
		t := a[i] - b[i]
		s += t * t
	}
	return s
}
