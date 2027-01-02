package stats

import w "../core"
import ft "../fft"
import "core:math"

// Spectral analysis: how the variance of a series is spread over
// frequencies. A peak at frequency f is a cycle of period 1 / f.
//
// - spec_pgram: the periodogram, raw or smoothed with modified Daniell
//   kernels, with tapering, detrending and padding (R's spec.pgram), and
//   cross_spectrum, the squared coherency and phase of two series
// - spec_ar: the spectrum of an autoregression fitted by Yule-Walker with
//   the order chosen by AIC (R's spec.ar and ar.yw); ar_yule_walker is the
//   fit itself
// - welch: Welch's average of the periodograms of overlapping windowed
//   segments (scipy.signal.welch)
// - fisher_g_test and cumulative_periodogram_test: is there a periodic
//   component, or is the series white noise?
//
// Frequencies are in cycles per unit of time: with `frequency` = 12
// observations per year, 1 is the annual cycle. The spectrum is scaled so
// that its integral over (-frequency/2, frequency/2) is the variance (R's
// convention; welch's .Density is one-sided, scipy's).

// What is removed from the series before its periodogram.
Detrend :: enum {
	Linear, // the least-squares line (R's default detrend = TRUE)
	Mean, // the mean only (R's demean = TRUE, detrend = FALSE)
	None,
}

// Options of spec_pgram and cross_spectrum. The zero value is R's default:
// raw periodogram, linear detrending, a 10% split cosine bell taper and
// zero padding to a length with factors 2, 3 and 5.
Spectrum_Options :: struct {
	spans:        []int, // modified Daniell smoothers, R's spans (e.g. {3, 5}; a span s gives m = s / 2); nil: the raw periodogram
	taper:        f64, // proportion tapered at each end, at most 0.5 (0 = 0.1; negative: no taper)
	pad:          int, // appends pad × n zeros (R's pad)
	exact_length: bool, // no padding to next_fast_len (R's fast = FALSE)
	detrend:      Detrend,
	frequency:    f64, // observations per unit of time (0 = 1)
}

Spectrum_Method :: enum {
	Periodogram,
	Smoothed_Periodogram,
	AR,
	Welch,
}

Spectrum :: struct {
	freq:      []f64,
	spec:      []f64,
	df:        f64, // equivalent degrees of freedom of each estimate (0 when unknown: AR, Welch)
	bandwidth: f64, // R's bandwidth (standard deviation of the smoothing kernel) in frequency units
	n_used:    int, // length after padding
	n_orig:    int,
	taper:     f64,
	kernel:    []f64, // weights k[0 .. m] of the symmetric smoother (spec_pgram with spans)
	method:    Spectrum_Method,
	ar:        Ar_Result, // spec_ar: the autoregression
}

spectrum_destroy :: proc(s: ^Spectrum, allocator := context.allocator) {
	delete(s.freq, allocator)
	delete(s.spec, allocator)
	delete(s.kernel, allocator)
	ar_destroy(&s.ar, allocator)
	s^ = {}
}

// The smoothed or raw periodogram of x (R's spec.pgram, one series):
// detrend, taper with a split cosine bell, pad, |FFT|² / (n frequency) at
// the frequencies k frequency / N, k = 1 .. N/2, smoothed by the kernel,
// and divided by the taper's loss of variance. df and bandwidth follow R,
// including its corrections for taper and padding. ok is false for fewer
// than 2 values, a non-finite value, a taper above 0.5, a negative pad or
// span, or a kernel wider than the series.
spec_pgram :: proc(
	x: []f64,
	options := Spectrum_Options{},
	allocator := context.allocator,
) -> (
	s: Spectrum,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	xs := [][]f64{x}
	pg := _pgram(xs, options) or_return
	s.freq = make([]f64, len(pg.freq), allocator)
	copy(s.freq, pg.freq)
	s.spec = make([]f64, len(pg.freq), allocator)
	for k in 0 ..< len(pg.freq) {s.spec[k] = real(pg.p[0][k]) / pg.u2}
	s.df, s.bandwidth = pg.df, pg.bandwidth
	s.n_used, s.n_orig, s.taper = pg.n_used, len(x), pg.taper
	if pg.kernel != nil {
		s.kernel = make([]f64, len(pg.kernel), allocator)
		copy(s.kernel, pg.kernel)
		s.method = .Smoothed_Periodogram
	}
	return s, true
}

// The multiplicative interval of a spectrum estimate: spec × lower and
// spec × upper cover the true spectrum with the given confidence, from
// spec df / S ~ χ²(df) (R's plot.spec, which splits the tails as
// 1 - a P(χ² > df) and a P(χ² <= df)). ok is false without df.
spectrum_ci :: proc(s: ^Spectrum, confidence := 0.95) -> (lower, upper: f64, ok: bool) {
	return _spec_ci(s.df, confidence)
}

@(private)
_spec_ci :: proc(df, confidence: f64) -> (lower, upper: f64, ok: bool) {
	if !(df > 0) || !_valid_confidence(confidence) {return 0, 0, false}
	d := Chi_Squared{df}
	tail := 1 - confidence
	uq := 1 - tail * chi_squared_sf(d, df)
	lq := tail * chi_squared_cdf(d, df)
	return df / chi_squared_ppf(d, uq), df / chi_squared_ppf(d, lq), true
}

Cross_Spectrum :: struct {
	freq:      []f64,
	spec_x:    []f64,
	spec_y:    []f64,
	coherency: []f64, // squared coherency |f_xy|² / (f_x f_y), in [0, 1] (1 everywhere without smoothing)
	phase:     []f64, // arg f_xy in (-π, π]: positive when x leads y
	df:        f64,
	bandwidth: f64,
	n_used:    int,
	n_orig:    int,
}

cross_spectrum_destroy :: proc(c: ^Cross_Spectrum, allocator := context.allocator) {
	delete(c.freq, allocator)
	delete(c.spec_x, allocator)
	delete(c.spec_y, allocator)
	delete(c.coherency, allocator)
	delete(c.phase, allocator)
	c^ = {}
}

// The spectra of x and y with their squared coherency and phase (R's
// spec.pgram of the two-column series). Coherency is informative only
// when smoothed (options.spans): the raw coherency is 1 at every
// frequency. ok is false as for spec_pgram, or for different lengths.
cross_spectrum :: proc(
	x, y: []f64,
	options := Spectrum_Options{},
	allocator := context.allocator,
) -> (
	c: Cross_Spectrum,
	ok: bool,
) {
	if len(x) != len(y) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	xs := [][]f64{x, y}
	pg := _pgram(xs, options) or_return
	nf := len(pg.freq)
	c.freq = make([]f64, nf, allocator)
	copy(c.freq, pg.freq)
	c.spec_x = make([]f64, nf, allocator)
	c.spec_y = make([]f64, nf, allocator)
	c.coherency = make([]f64, nf, allocator)
	c.phase = make([]f64, nf, allocator)
	for k in 0 ..< nf {
		sx, sy, sxy := real(pg.p[0][k]), real(pg.p[1][k]), pg.p[2][k]
		a := abs(sxy)
		c.coherency[k] = a * a / (sx * sy)
		c.phase[k] = math.atan2(imag(sxy), real(sxy))
		c.spec_x[k], c.spec_y[k] = sx / pg.u2, sy / pg.u2
	}
	c.df, c.bandwidth = pg.df, pg.bandwidth
	c.n_used, c.n_orig = pg.n_used, len(x)
	return c, true
}

// The interval of the squared coherency at index k, from Fisher's z of
// its square root with standard error sqrt(1 / df) (Bloomfield 1976,
// p. 225; R's plot.spec.coherency).
coherency_ci :: proc(
	c: ^Cross_Spectrum,
	k: int,
	confidence := 0.95,
) -> (
	lower, upper: f64,
	ok: bool,
) {
	if k < 0 ||
	   k >= len(c.coherency) ||
	   !(c.df > 0) ||
	   !_valid_confidence(confidence) {return 0, 0, false}
	gg := 2 / c.df
	se := math.sqrt(gg / 2)
	z := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	r := min(0.99999, math.sqrt(c.coherency[k]))
	hi := math.tanh(math.atanh(r) + z * se)
	lo := max(0, math.tanh(math.atanh(r) - z * se))
	return lo * lo, hi * hi, true
}

// The half-width of the phase's interval at index k: phase -+ the value
// (Bloomfield 1976, p. 225; R's plot.spec.phase, which takes the t quantile
// with df - 2 degrees of freedom at `confidence` itself, not at
// (1 + confidence) / 2). ok is false for df <= 2.
phase_ci :: proc(c: ^Cross_Spectrum, k: int, confidence := 0.95) -> (half_width: f64, ok: bool) {
	if k < 0 ||
	   k >= len(c.coherency) ||
	   !(c.df > 2) ||
	   !_valid_confidence(confidence) {return 0, false}
	gg := 2 / c.df
	r := math.sqrt(c.coherency[k])
	t := student_t_ppf(Student_T{2 / gg - 2}, confidence)
	v := t * math.sqrt(gg * (1 / (r * r) - 1) / (2 * (1 - gg)))
	return math.asin(min(0.9999, v)), true
}

// ---------------------------------------------------------------------------
// the periodogram matrix

@(private)
_Pgram :: struct {
	freq:      []f64,
	p:         [][]complex128, // per series, then (for two) the cross term x conj(y); frequencies 1 .. N/2
	u2:        f64,
	df:        f64,
	bandwidth: f64,
	taper:     f64,
	n_used:    int,
	kernel:    []f64,
}

// in the temp allocator
@(private)
_pgram :: proc(xs: [][]f64, o: Spectrum_Options) -> (pg: _Pgram, ok: bool) {
	n0 := len(xs[0])
	if n0 < 2 || o.pad < 0 || o.pad > (1 << 40) / n0 {return {}, false}
	for x in xs {if !_all_finite(x) {return {}, false}}
	taper := o.taper if o.taper != 0 else 0.1
	if taper < 0 {taper = 0}
	if !(taper <= 0.5) {return {}, false}
	xfreq := o.frequency if o.frequency != 0 else 1
	if !(xfreq > 0) || math.is_inf(xfreq) {return {}, false}
	n := n0 * (1 + o.pad)
	if !o.exact_length {n = ft.next_fast_len(n)}
	// kernel
	kern: []f64
	if len(o.spans) > 0 {
		for s in o.spans {if s > n {return {}, false}} // wider than the frequencies
		kern = _modified_daniell(o.spans) or_return
	}
	nspec := n / 2
	m := len(kern) - 1
	if kern != nil && n <= 2 * m {return {}, false}
	ta := context.temp_allocator
	ffts := make([][]complex128, len(xs), ta)
	for x, si in xs {
		buf := make([]complex128, n, ta)
		v := _detrended(x, o.detrend)
		_split_cosine_taper(v, taper)
		for t in 0 ..< n0 {buf[t] = complex(v[t], 0)}
		ft.fft_inplace(buf)
		ffts[si] = buf
	}
	// terms: the spectra, then the cross spectrum
	nterm := 1 if len(xs) == 1 else 3
	scale := 1 / (f64(n0) * xfreq)
	pg.p = make([][]complex128, nterm, ta)
	full := make([]complex128, n, ta)
	sm := make([]complex128, n, ta)
	for term in 0 ..< nterm {
		a, b := ffts[0], ffts[0]
		if term == 1 {a, b = ffts[1], ffts[1]}
		if term == 2 {a, b = ffts[0], ffts[1]}
		for k in 0 ..< n {full[k] = a[k] * conj(b[k]) * complex(scale, 0)}
		// the value at frequency 0 is meaningless after removing the mean
		full[0] = 0.5 * (full[1] + full[n - 1])
		src := full
		if kern != nil {
			for t in 0 ..< n {
				acc := complex(kern[0], 0) * full[t]
				for i in 1 ..= m {
					acc += complex(kern[i], 0) * (full[(t - i + n) % n] + full[(t + i) % n])
				}
				sm[t] = acc
			}
			src = sm
		}
		out := make([]complex128, nspec, ta)
		copy(out, src[1:nspec + 1])
		pg.p[term] = out
	}
	pg.freq = make([]f64, nspec, ta)
	for k in 0 ..< nspec {pg.freq[k] = f64(k + 1) * xfreq / f64(n)}
	// Bloomfield (1976, p. 194): the total taper is 2 taper
	pg.u2 = 1 - (5.0 / 8) * taper * 2
	u4 := 1 - (93.0 / 128) * taper * 2
	if kern != nil {
		s2, bw := kern[0] * kern[0], kern[0] / 12
		for i in 1 ..= m {
			s2 += 2 * kern[i] * kern[i]
			bw += 2 * (1.0 / 12 + f64(i * i)) * kern[i]
		}
		pg.df, pg.bandwidth = 2 / s2, math.sqrt(bw)
		pg.kernel = kern
	} else {
		pg.df, pg.bandwidth = 2, math.sqrt(1.0 / 12)
	}
	pg.df = pg.df / (u4 / (pg.u2 * pg.u2)) * (f64(n0) / f64(n))
	pg.bandwidth *= xfreq / f64(n)
	pg.taper = taper
	pg.n_used = n
	return pg, true
}

// R's kernel("modified.daniell", spans %/% 2): for m, the weights
// (1, .., 1, 1/2) / (2m) on 0 .. m, composed by convolution over the spans
@(private)
_modified_daniell :: proc(spans: []int) -> (k: []f64, ok: bool) {
	ta := context.temp_allocator
	k = make([]f64, 1, ta)
	k[0] = 1
	for s in spans {
		if s < 0 {return nil, false}
		m := s / 2
		if m == 0 {continue}
		d := make([]f64, m + 1, ta)
		for i in 0 ..< m {d[i] = 1 / f64(2 * m)}
		d[m] = 0.5 / f64(2 * m)
		// symmetric convolution of k (half-width a) and d (half-width m)
		a := len(k) - 1
		c := make([]f64, a + m + 1, ta)
		at :: proc(v: []f64, i: int) -> f64 {
			j := abs(i)
			return v[j] if j < len(v) else 0
		}
		for t in 0 ..= a + m {
			acc := 0.0
			for i in -m ..= m {acc += at(d, i) * at(k, t - i)}
			c[t] = acc
		}
		k = c
	}
	return k, true
}

// a copy of x with the mean or the least-squares line removed (temp)
@(private)
_detrended :: proc(x: []f64, how: Detrend) -> []f64 {
	n := len(x)
	v := make([]f64, n, context.temp_allocator)
	copy(v, x)
	if how == .None {return v}
	mean := _mean_c(x)
	if how == .Mean {
		for &e in v {e -= mean}
		return v
	}
	// t = i - (n + 1)/2 for i = 1 .. n; Σ t² = n (n² - 1) / 12
	nf := f64(n)
	sumt2 := nf * (nf * nf - 1) / 12
	st: _Sum
	for e, i in x {_sum_add(&st, e * (f64(i + 1) - (nf + 1) / 2))}
	b := _sum(st) / sumt2
	for &e, i in v {e = e - mean - b * (f64(i + 1) - (nf + 1) / 2)}
	return v
}

@(private)
_mean_c :: proc(x: []f64) -> f64 {
	s: _Sum
	for v in x {_sum_add(&s, v)}
	return _sum(s) / f64(len(x))
}

// R's spec.taper: the first and last floor(n p) values multiplied by
// (1 - cos(π (2j - 1) / (2m))) / 2, j = 1 .. m
@(private)
_split_cosine_taper :: proc(v: []f64, p: f64) {
	n := len(v)
	m := int(math.floor(f64(n) * p))
	if m == 0 {return}
	for j in 1 ..= m {
		wj := 0.5 * (1 - math.cos(math.PI * f64(2 * j - 1) / f64(2 * m)))
		v[j - 1] *= wj
		v[n - j] *= wj
	}
}

// ---------------------------------------------------------------------------
// autoregression

Ar_Result :: struct {
	order:       int,
	coef:        []f64, // φ_1 .. φ_p of x_t - μ = Σ φ_j (x_{t-j} - μ) + e_t
	var_pred:    f64, // innovations variance, times n / (n - (p + 1)) as R
	x_mean:      f64, // the mean removed (0 without demean)
	aic:         []f64, // AIC of orders 0 .. order_max, minus their minimum
	partial_acf: []f64, // lags 1 .. order_max
	order_max:   int,
	n:           int,
}

ar_destroy :: proc(a: ^Ar_Result, allocator := context.allocator) {
	delete(a.coef, allocator)
	delete(a.aic, allocator)
	delete(a.partial_acf, allocator)
	a^ = {}
}

// The autoregression of x fitted by the Yule-Walker equations, solved by
// the Durbin-Levinson recursion on the sample autocovariances (divisor n),
// as R's ar.yw. With order < 0 the order is chosen by AIC,
// n log v_k + 2k + 2 demean, among 0 .. order_max (0 = R's default
// min(n - 1, floor(10 log10 n))); otherwise order is fitted (and
// order_max = order). ok is false for fewer than 2 values, a non-finite
// value, a constant series or order_max >= n.
ar_yule_walker :: proc(
	x: []f64,
	order := -1,
	order_max := 0,
	demean := true,
	allocator := context.allocator,
) -> (
	res: Ar_Result,
	ok: bool,
) {
	n := len(x)
	if n < 2 || !_all_finite(x) {return {}, false}
	pmax := order_max if order_max > 0 else min(n - 1, int(math.floor(10 * math.log10(f64(n)))))
	if order >= 0 {pmax = order}
	if pmax >= n {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	mean := _mean_c(x) if demean else 0
	r := make([]f64, pmax + 1, ta)
	for lag in 0 ..= pmax {
		s: _Sum
		for t in lag ..< n {_sum_add(&s, (x[t] - mean) * (x[t - lag] - mean))}
		r[lag] = _sum(s) / f64(n)
	}
	if !(r[0] > 0) {return {}, false}
	// Durbin-Levinson: phi[k] holds the order-k coefficients
	phi := make([][]f64, pmax + 1, ta)
	v := make([]f64, pmax + 1, ta)
	pacf := make([]f64, pmax, allocator)
	v[0] = r[0]
	phi[0] = nil
	for k in 1 ..= pmax {
		prev := phi[k - 1]
		acc: _Sum
		_sum_add(&acc, r[k])
		for j in 1 ..< k {_sum_add(&acc, -prev[j - 1] * r[k - j])}
		kk := _sum(acc) / v[k - 1]
		cur := make([]f64, k, ta)
		for j in 1 ..< k {cur[j - 1] = prev[j - 1] - kk * prev[k - j - 1]}
		cur[k - 1] = kk
		phi[k] = cur
		v[k] = v[k - 1] * (1 - kk * kk)
		pacf[k - 1] = kk
	}
	aic := make([]f64, pmax + 1, allocator)
	best := 0
	for k in 0 ..= pmax {
		aic[k] = f64(n) * math.ln(v[k]) + 2 * f64(k) + (2 if demean else 0)
		if aic[k] < aic[best] {best = k}
	}
	amin := aic[best]
	for &a in aic {a -= amin}
	p := best if order < 0 else order
	res.order, res.order_max, res.n, res.x_mean = p, pmax, n, mean
	res.coef = make([]f64, p, allocator)
	if p > 0 {copy(res.coef, phi[p])}
	res.var_pred = v[p] * f64(n) / f64(n - (p + 1))
	res.aic, res.partial_acf = aic, pacf
	return res, true
}

// The spectrum of the autoregression of x (R's spec.ar): on n_freq
// frequencies from 0 to frequency / 2,
// var_pred / (frequency |1 - Σ φ_j e^(-2πi f j)|²). order < 0 chooses the
// order by AIC (ar_yule_walker). The fit is kept in s.ar.
spec_ar :: proc(
	x: []f64,
	order := -1,
	n_freq := 500,
	frequency := 1.0,
	allocator := context.allocator,
) -> (
	s: Spectrum,
	ok: bool,
) {
	if n_freq < 2 || !(frequency > 0) || math.is_inf(frequency) {return {}, false}
	s.ar = ar_yule_walker(x, order, allocator = allocator) or_return
	s.method = .AR
	s.n_used, s.n_orig = len(x), len(x)
	s.freq = make([]f64, n_freq, allocator)
	s.spec = make([]f64, n_freq, allocator)
	for k in 0 ..< n_freq {
		f := 0.5 * f64(k) / f64(n_freq - 1)
		cs, sn: f64
		for c, j in s.ar.coef {
			si, co := math.sincos(2 * math.PI * f * f64(j + 1))
			cs += c * co
			sn += c * si
		}
		s.freq[k] = f * frequency
		s.spec[k] = s.ar.var_pred / (frequency * ((1 - cs) * (1 - cs) + sn * sn))
	}
	return s, true
}

// ---------------------------------------------------------------------------
// Welch

Window :: enum {
	Hann,
	Hamming,
	Blackman,
	Rectangular,
}

Welch_Scaling :: enum {
	Density, // power per unit frequency (V²/Hz): one-sided, integrates to the variance
	Spectrum, // power at each frequency (V²): a sinusoid's peak is its mean square
}

// Options of welch. The zero value is scipy's default.
Welch_Options :: struct {
	segment_length: int, // values per segment (0 = 256, at most n)
	overlap:        int, // values shared by neighbouring segments (0 = half a segment; negative: none)
	fft_length:     int, // zero-padded FFT length (0 = segment_length)
	window:         Window, // periodic (scipy's get_window(..., fftbins = True))
	detrend:        Welch_Detrend, // per segment (zero value: the mean, scipy's 'constant')
	scaling:        Welch_Scaling,
	frequency:      f64, // sampling frequency (0 = 1)
}

// Welch's estimate (scipy.signal.welch): the series is cut into segments
// of segment_length values that overlap by `overlap`; each is detrended
// (by default its mean removed), multiplied by the window and
// transformed, and the periodograms are averaged. One-sided: the
// frequencies k frequency / fft_length, k = 0 .. fft_length / 2, all but
// 0 and the Nyquist frequency doubled. ok is false for fewer than 2
// values, a non-finite value, an overlap not below the segment length or
// an FFT shorter than a segment.
welch :: proc(
	x: []f64,
	options := Welch_Options{},
	allocator := context.allocator,
) -> (
	s: Spectrum,
	ok: bool,
) {
	n := len(x)
	if n < 2 || !_all_finite(x) {return {}, false}
	fs := options.frequency if options.frequency != 0 else 1
	if !(fs > 0) || math.is_inf(fs) {return {}, false}
	seg := options.segment_length if options.segment_length != 0 else 256
	if seg < 1 {return {}, false}
	seg = min(seg, n)
	ov := options.overlap
	if ov == 0 {ov = seg / 2} else if ov < 0 {ov = 0}
	if ov >= seg {return {}, false}
	nfft := options.fft_length if options.fft_length != 0 else seg
	if nfft < seg {return {}, false}
	step := seg - ov
	nseg := (n - ov) / step
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	win := make([]f64, seg, ta)
	_window(win, options.window)
	sw, sw2: f64
	for v in win {sw += v; sw2 += v * v}
	scale := 1 / (fs * sw2) if options.scaling == .Density else 1 / (sw * sw)
	nf := nfft / 2 + 1
	acc := make([]f64, nf, ta)
	buf := make([]complex128, nfft, ta)
	for g in 0 ..< nseg {
		part := x[g * step:g * step + seg]
		d: []f64
		switch options.detrend {
		case .Constant:
			d = _detrended(part, .Mean)
		case .Linear:
			d = _detrended(part, .Linear)
		case .None:
			d = _detrended(part, .None)
		}
		for &b in buf {b = 0}
		for v, i in d {buf[i] = complex(v * win[i], 0)}
		ft.fft_inplace(buf)
		for k in 0 ..< nf {
			a := abs(buf[k])
			acc[k] += a * a * scale
		}
	}
	s.freq = make([]f64, nf, allocator)
	s.spec = make([]f64, nf, allocator)
	for k in 0 ..< nf {
		v := acc[k] / f64(nseg)
		inner := k > 0 && !(nfft % 2 == 0 && k == nfft / 2)
		s.spec[k] = 2 * v if inner else v
		s.freq[k] = f64(k) * fs / f64(nfft)
	}
	s.method = .Welch
	s.n_used, s.n_orig = nfft, n
	return s, true
}

// What welch removes from each segment.
Welch_Detrend :: enum {
	Constant, // the segment's mean (scipy's default)
	Linear,
	None,
}

// periodic windows: w_j = f(2π j / n), j = 0 .. n-1 (scipy's sym = False)
@(private)
_window :: proc(win: []f64, kind: Window) {
	n := f64(len(win))
	for &v, j in win {
		a := 2 * math.PI * f64(j) / n
		switch kind {
		case .Hann:
			v = 0.5 - 0.5 * math.cos(a)
		case .Hamming:
			v = 0.54 - 0.46 * math.cos(a)
		case .Blackman:
			v = 0.42 - 0.5 * math.cos(a) + 0.08 * math.cos(2 * a)
		case .Rectangular:
			v = 1
		}
	}
}

// ---------------------------------------------------------------------------
// periodicity tests

Periodicity_Test :: struct {
	statistic: f64,
	p_value:   f64,
	frequency: f64, // fisher_g_test: the frequency of the largest ordinate (in cycles per observation × frequency)
	m:         int, // the periodogram ordinates used: k = 1 .. m, m = floor((n - 1) / 2)
}

// Fisher's (1929) g test for a hidden periodic component of unknown
// frequency: g = max I_k / Σ I_k over the periodogram ordinates of the
// mean-removed series at the Fourier frequencies k / n, k = 1 .. m,
// m = floor((n - 1) / 2) (no taper, no padding). Under Gaussian white noise
// P(g > x) = Σ_{j=1}^{floor(1/x)} (-1)^(j-1) C(m, j) (1 - j x)^(m-1),
// exact; small p-values are accurate to rounding, values near 1 may lose
// digits to cancellation (they are clamped to [0, 1]). ok is false for
// fewer than 5 values or a non-finite or constant series.
fisher_g_test :: proc(x: []f64, frequency := 1.0) -> (res: Periodicity_Test, ok: bool) {
	n := len(x)
	if n < 5 || !_all_finite(x) || !(frequency > 0) {return {}, false}
	w.TEMP_GUARD()
	I := _fourier_ordinates(x) or_return
	m := len(I)
	tot: _Sum
	imax := 0
	for v, k in I {
		_sum_add(&tot, v)
		if v > I[imax] {imax = k}
	}
	g := I[imax] / _sum(tot)
	res.statistic, res.m = g, m
	res.frequency = f64(imax + 1) * frequency / f64(n)
	p: _Sum
	lc := 0.0 // log C(m, j)
	for j in 1 ..= int(math.floor(1 / g)) {
		if j > m {break}
		lc += math.ln(f64(m - j + 1) / f64(j))
		t := math.exp(lc + f64(m - 1) * math.log1p(-f64(j) * g))
		_sum_add(&p, t if j % 2 == 1 else -t)
	}
	res.p_value = clamp(_sum(p), 0, 1)
	return res, true
}

// Bartlett's cumulative periodogram test of white noise (Brockwell and
// Davis 1991, section 10.2; the test behind R's cpgram plot). With the
// periodogram I_1 .. I_q of the mean-removed series at the Fourier
// frequencies k / n, k = 1 .. q = floor((n - 1) / 2), the values
// Y_i = Σ_{k<=i} I_k / Σ_{k<=q} I_k, i = 1 .. q - 1, are the order
// statistics of q - 1 uniforms under white noise; the statistic is their
// Kolmogorov-Smirnov distance from the uniform distribution, with the
// exact p-value. `taper` (R's cpgram uses 0.1) tapers the series first,
// which makes the null distribution approximate. The cumulative curve is
// returned for plotting (free with delete). ok is false for fewer than 7
// values or a non-finite or constant series.
cumulative_periodogram_test :: proc(
	x: []f64,
	taper := 0.0,
	allocator := context.allocator,
) -> (
	res: Periodicity_Test,
	cumulative: []f64,
	ok: bool,
) {
	n := len(x)
	if n < 7 || !_all_finite(x) || !(taper >= 0 && taper <= 0.5) {return {}, nil, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	v := _detrended(x, .Mean)
	_split_cosine_taper(v, taper)
	I := _fourier_ordinates(v) or_return
	q := len(I)
	cumulative = make([]f64, q, allocator)
	tot: _Sum
	for e in I {_sum_add(&tot, e)}
	t := _sum(tot)
	run: _Sum
	for e, k in I {
		_sum_add(&run, e)
		cumulative[k] = _sum(run) / t
	}
	cumulative[q - 1] = 1
	uniform :: proc(u: f64) -> f64 {return clamp(u, 0, 1)}
	ks, _ := ks_test_one_sample_fn(cumulative[:q - 1], uniform)
	res.statistic, res.p_value, res.m = ks.statistic, ks.p_value, q
	return res, cumulative, true
}

// the periodogram |Σ x_t e^(-2πi kt/n)|² / n of the mean-removed series at
// k = 1 .. floor((n - 1) / 2) (temp); false for a constant series
@(private)
_fourier_ordinates :: proc(x: []f64) -> (I: []f64, ok: bool) {
	n := len(x)
	v := _detrended(x, .Mean)
	buf := make([]complex128, n, context.temp_allocator)
	for e, i in v {buf[i] = complex(e, 0)}
	ft.fft_inplace(buf)
	q := (n - 1) / 2
	I = make([]f64, q, context.temp_allocator)
	tot := 0.0
	for k in 1 ..= q {
		a := abs(buf[k])
		I[k - 1] = a * a / f64(n)
		tot += I[k - 1]
	}
	return I, tot > 0
}
