package stats

import w "../core"
import "core:math"
import "core:slice"

// Goodness-of-fit and randomness tests: Cramér-von Mises for one and two
// samples (scipy's cramervonmises and cramervonmises_2samp), the k-sample
// Anderson-Darling test (scipy's anderson_ksamp) and the Wald-Wolfowitz
// runs test (R's randtests::runs.test).

// Cramér-von Mises test that x comes from the distribution dist:
// W = 1/(12 n) + Σ ((2i - 1)/(2n) - F(x_(i)))². The p-value uses Csörgő
// and Faraway's finite-sample correction of the limiting distribution, as
// scipy. wotan sums its series to full precision; scipy stops at terms
// below 1e-7, which leaves p-values of order 1e-9 for statistics far in the
// tail where the true value is far smaller. p is 1 minus a distribution
// function, so small p-values are accurate to about 1e-15 absolute. ok is
// false for fewer than 2 values or a non-finite value.
cramer_von_mises :: proc(x: []f64, dist: $D) -> (res: Test_Result, ok: bool) {
	if len(x) < 2 || !_all_finite(x) {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	f := make([]f64, len(s), context.temp_allocator)
	for v, i in s {f[i] = cdf(dist, v)}
	return _cvm_from_cdf(f), true
}

// cramer_von_mises against a cumulative distribution function of your own.
cramer_von_mises_fn :: proc(
	x: []f64,
	cdf_fn: proc(x: f64) -> f64,
) -> (
	res: Test_Result,
	ok: bool,
) {
	if len(x) < 2 || !_all_finite(x) {return}
	w.TEMP_GUARD()
	s := _sorted(x)
	f := make([]f64, len(s), context.temp_allocator)
	for v, i in s {f[i] = cdf_fn(v)}
	return _cvm_from_cdf(f), true
}

@(private)
_cvm_from_cdf :: proc(f: []f64) -> (res: Test_Result) {
	n := f64(len(f))
	ws: _Sum
	_sum_add(&ws, 1 / (12 * n))
	for v, i in f {
		d := (2 * f64(i + 1) - 1) / (2 * n) - v
		_sum_add(&ws, d * d)
	}
	res.statistic = _sum(ws)
	x := res.statistic
	if math.is_nan(x) { // a distribution with invalid parameters
		res.p_value = math.nan_f64()
		return
	}
	y: f64
	if x <= 1 / (12 * n) {
		y = 0
	} else if x >= n / 3 {
		y = 1
	} else {
		y = _cvm_inf_cdf(x) * (1 + 1 / (12 * n)) + _cvm_psi1(x) / n
	}
	res.p_value = max(0, 1 - y)
	return
}

// Cramér-von Mises test that x and y come from the same distribution:
// T = U / (m n N) - (4 m n - 1)/(6 N) with U = m Σ (r_i - i)² + n Σ (s_j - j)²
// over the ranks of the sorted samples among all N values (midranks for
// ties). Method Auto is exact when neither sample has more than 20 values
// (scipy's rule), counting the lattice paths of the two samples (as scipy,
// this distribution assumes no ties; with ties U uses midranks); otherwise
// the limiting distribution of the normalised statistic (Anderson 1962).
// df is 0. ok is false for a sample with fewer than 2 values or a
// non-finite value, and for .Exact samples so large that the counts do not
// fit (lcm(m, n)² N over 9e18). Exact time grows steeply with the samples:
// 30 and 31 values take 0.2 seconds, 50 and 49 about 4.
cramer_von_mises_two_sample :: proc(
	x, y: []f64,
	method := Method.Auto,
) -> (
	res: Test_Result,
	ok: bool,
) {
	nx, ny := len(x), len(y)
	if nx < 2 || ny < 2 || !_all_finite(x) || !_all_finite(y) {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	nt := nx + ny
	z := make([]f64, nt, ta)
	copy(z, _sorted(x))
	copy(z[nx:], _sorted(y))
	r := make([]f64, nt, ta)
	_rank(z, r)
	us: _Sum
	for i in 0 ..< nx {d := r[i] - f64(i + 1); _sum_add(&us, f64(nx) * d * d)}
	for j in 0 ..< ny {d := r[nx + j] - f64(j + 1); _sum_add(&us, f64(ny) * d * d)}
	u := _sum(us)
	k, N := f64(nx) * f64(ny), f64(nt)
	res.statistic = u / (k * N) - (4 * k - 1) / (6 * N)
	exact := method == .Exact || (method == .Auto && max(nx, ny) <= 20)
	if exact {
		res.p_value = _cvm_2samp_exact(u, nx, ny) or_return
		return res, true
	}
	et := (1 + 1 / N) / 6
	vt :=
		(N + 1) *
		(4 * k * N - 3 * (f64(nx) * f64(nx) + f64(ny) * f64(ny)) - 2 * k) /
		(45 * N * N * 4 * k)
	tn := 1.0 / 6 + (res.statistic - et) / math.sqrt(45 * vt)
	res.p_value = 1 if tn < 0.003 else max(0, 1 - _cvm_inf_cdf(tn))
	return res, true
}

// P(U >= u) by counting the paths from (0, 0) to (ny, nx) in steps of one,
// each scored by Σ (a v - b u)² over its points with a = lcm/nx and
// b = lcm/ny (Xiao, Gordon and Yakovlev 2007), as scipy.
@(private)
_cvm_2samp_exact :: proc(u_stat: f64, nx, ny: int) -> (p: f64, ok: bool) {
	ta := context.temp_allocator
	gcd :: proc(a, b: int) -> int {
		a, b := a, b
		for b != 0 {a, b = b, a % b}
		return a
	}
	lcm := nx / gcd(nx, ny) * ny
	a, b := lcm / nx, lcm / ny
	mn := nx * ny
	// the scores must fit 64 bits
	if f64(lcm) * f64(lcm) * f64(nx + ny) > 9e18 {return}
	// ζ = lcm² (nx + ny) (6 U - mn (4 mn - 1)) / (6 mn²), floored; 4U is an integer
	s4 := int(math.round(4 * u_stat))
	num := i128(lcm) * i128(lcm) * i128(nx + ny) * (6 * i128(s4) - 4 * i128(mn) * (4 * i128(mn) - 1))
	zeta := int(math.floor_div(num, 24 * i128(mn) * i128(mn)))
	// the scores reached at a point with their numbers of paths, ascending
	Score :: struct {
		key:   int,
		count: f64,
	}
	prev := make([][dynamic]Score, nx + 1, ta) // the points (uu - 1, v), then (uu, v)
	scratch: [dynamic]Score
	for &l in prev {l.allocator = context.allocator}
	scratch.allocator = context.allocator
	defer {
		for l in prev {delete(l)}
		delete(scratch)
	}
	append(&prev[0], Score{0, 1})
	for uu in 0 ..= ny {
		for v in 0 ..= nx {
			add := (a * v - b * uu) * (a * v - b * uu)
			below := prev[v - 1][:] if v > 0 else nil
			left := prev[v][:]
			clear(&scratch)
			i, j := 0, 0
			for i < len(below) || j < len(left) {
				switch {
				case j == len(left) || (i < len(below) && below[i].key < left[j].key):
					append(&scratch, Score{below[i].key + add, below[i].count})
					i += 1
				case i == len(below) || left[j].key < below[i].key:
					append(&scratch, Score{left[j].key + add, left[j].count})
					j += 1
				case:
					append(&scratch, Score{below[i].key + add, below[i].count + left[j].count})
					i, j = i + 1, j + 1
				}
			}
			prev[v], scratch = scratch, prev[v]
		}
	}
	total, tail: _Sum
	for s in prev[nx] {
		_sum_add(&total, s.count)
		if s.key >= zeta {_sum_add(&tail, s.count)}
	}
	return _sum(tail) / _sum(total), true
}

// limiting distribution function of the Cramér-von Mises statistic
// (Csörgő and Faraway 1996, (1.3)), summed to full precision
@(private)
_cvm_inf_cdf :: proc(x: f64) -> f64 {
	tot: _Sum
	for k := 0; k < 100000; k += 1 {
		kf := f64(k)
		y := 4 * kf + 1
		q := y * y / (16 * x)
		u :=
			math.exp(log_gamma(kf + 0.5) - log_gamma(kf + 1)) /
			(math.pow(math.PI, 1.5) * math.sqrt(x))
		t := u * math.sqrt(y) * math.exp(-2 * q) * _bessel_k_scaled(0.25, q)
		_sum_add(&tot, t)
		if t <= 1e-17 * abs(_sum(tot)) || t == 0 {break}
	}
	return _sum(tot)
}

// Csörgő and Faraway's first-order correction ψ1 (scipy's _psi1_mod)
@(private)
_cvm_psi1 :: proc(x: f64) -> f64 {
	// e^{-z} K_ν(z) for z = y²/4 enters as exp(-2z) times the scaled K
	ed2 :: proc(y: f64) -> f64 {
		z := y * y / 4
		b := _bessel_k_scaled(0.25, z) + _bessel_k_scaled(0.75, z)
		return math.exp(-2 * z) * math.pow(y / 2, 1.5) * b / math.sqrt(math.PI)
	}
	ed3 :: proc(y: f64) -> f64 {
		z := y * y / 4
		c := math.exp(-2 * z) / math.sqrt(math.PI)
		return(
			c *
			math.pow(y / 2, 2.5) *
			(2 * _bessel_k_scaled(0.25, z) +
					3 * _bessel_k_scaled(0.75, z) -
					_bessel_k_scaled(1.25, z)) \
		)
	}
	sx := 2 * math.sqrt(x)
	y1, y2 := math.pow(x, 0.75), math.pow(x, 1.25)
	tot: _Sum
	for k := 0; k < 100000; k += 1 {
		kf := f64(k)
		m := 2 * kf + 1
		g := math.exp(log_gamma(kf + 0.5) - log_gamma(kf + 1)) // Γ(k + 1/2) / k!
		e1 := m * g * ed2((4 * kf + 3) / sx) / (9 * y1)
		e2 := g * ed3((4 * kf + 1) / sx) / (72 * y2)
		e3 := 2 * (m + 2) * (kf + 0.5) * g * ed3((4 * kf + 5) / sx) / (12 * y2)
		e4 := 7 * m * g * ed2((4 * kf + 1) / sx) / (144 * y1)
		e5 := 7 * m * g * ed2((4 * kf + 5) / sx) / (144 * y1)
		t := -(e1 + e2 + e3 + e4 + e5) / math.PI
		_sum_add(&tot, t)
		if abs(t) <= 1e-17 * abs(_sum(tot)) || t == 0 {break}
	}
	return _sum(tot)
}

// e^z K_ν(z) for z > 0 from K_ν(z) = ∫_0^∞ exp(-z cosh t) cosh(ν t) dt: the
// trapezoid rule on the scaled integrand exp(-z (cosh t - 1)) cosh(ν t),
// analytic in a strip, converges geometrically in the step
@(private)
_bessel_k_scaled :: proc(nu, z: f64) -> f64 {
	h := 0.05
	g := proc(t, nu, z: f64) -> f64 {
		s := math.sinh(t / 2)
		return math.exp(-2 * z * s * s) * math.cosh(nu * t)
	}
	sum := 0.5 * g(0, nu, z)
	for i := 1; i < 1_000_000; i += 1 {
		v := g(f64(i) * h, nu, z)
		sum += v
		if v <= 1e-18 * sum {break}
	}
	return h * sum
}

// Result of anderson_ksamp.
Anderson_Ksamp_Result :: struct {
	statistic:       f64, // the normalised statistic (A² - (k - 1)) / σ
	p_value:         f64, // interpolated from the table; within [0.001, 0.25]
	critical_values: [7]f64, // at significance 25, 10, 5, 2.5, 1, 0.5 and 0.1 %
}

// k-sample Anderson-Darling test: do the samples come from the same
// distribution? Scholz and Stephens' A²akN for ties (midrank, the default)
// or A²kN (midrank = false), normalised by its mean and standard deviation.
// As scipy's anderson_ksamp, the p-value is interpolated from the table of
// critical values (a quadratic in log p) and capped to [0.001, 0.25]. ok is
// false for fewer than 2 samples, an empty sample, a non-finite value,
// fewer than 4 values in all, or a single distinct value.
anderson_ksamp :: proc(
	samples: [][]f64,
	midrank := true,
) -> (
	res: Anderson_Ksamp_Result,
	ok: bool,
) {
	k := len(samples)
	if k < 2 {return}
	n := 0
	for s in samples {
		if len(s) == 0 || !_all_finite(s) {return}
		n += len(s)
	}
	if n < 4 {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	z := make([]f64, n, ta)
	o := 0
	for s in samples {copy(z[o:], s); o += len(s)}
	slice.sort(z)
	zs := make([dynamic]f64, 0, n, ta)
	for v, i in z {if i == 0 || v != z[i - 1] {append(&zs, v)}}
	if len(zs) < 2 {return}
	N := f64(n)
	// positions in a sorted slice: the count of values < v and <= v
	below :: proc(s: []f64, v: f64) -> int {
		i, _ := slice.binary_search_by(
			s,
			v,
			proc(a, b: f64) -> slice.Ordering {return .Less if a < b else .Greater},
		)
		return i
	}
	upto :: proc(s: []f64, v: f64) -> int {
		i, _ := slice.binary_search_by(
			s,
			v,
			proc(a, b: f64) -> slice.Ordering {return .Less if a <= b else .Greater},
		)
		return i
	}
	a2: _Sum
	for s in samples {
		srt := _sorted(s)
		ni := f64(len(s))
		inner: _Sum
		if midrank {
			for v in zs {
				left := f64(below(z[:], v))
				lj := f64(upto(z[:], v)) - left
				bj := left + lj / 2
				mij := f64(upto(srt, v)) - f64(upto(srt, v) - below(srt, v)) / 2
				d := N * mij - bj * ni
				_sum_add(&inner, lj / N * d * d / (bj * (N - bj) - N * lj / 4))
			}
		} else {
			bj := 0.0
			for v in zs[:len(zs) - 1] {
				lj := f64(upto(z[:], v) - below(z[:], v))
				bj += lj
				mij := f64(upto(srt, v))
				d := N * mij - bj * ni
				_sum_add(&inner, lj / N * d * d / (bj * (N - bj)))
			}
		}
		_sum_add(&a2, _sum(inner) / ni)
	}
	a2k := _sum(a2)
	if midrank {a2k *= (N - 1) / N}
	// mean k - 1 and the variance of Scholz and Stephens
	hsum := 0.0
	for s in samples {hsum += 1 / f64(len(s))}
	hs: _Sum
	g: _Sum
	for j in 0 ..< n - 2 {
		_sum_add(&hs, 1 / (N - 1 - f64(j))) // Σ_{l <= j} 1/(N - 1 - l)
		_sum_add(&g, _sum(hs) / f64(j + 2))
	}
	h := _sum(hs) + 1
	gg := _sum(g)
	kf := f64(k)
	ca := (4 * gg - 6) * (kf - 1) + (10 - 6 * gg) * hsum
	cb := (2 * gg - 4) * kf * kf + 8 * h * kf + (2 * gg - 14 * h - 4) * hsum - 8 * h + 4 * gg - 6
	cc := (6 * h + 2 * gg - 2) * kf * kf + (4 * h - 4 * gg + 6) * kf + (2 * h - 6) * hsum + 4 * h
	cd := (2 * h + 6) * kf * kf - 4 * h * kf
	sigmasq := (ca * N * N * N + cb * N * N + cc * N + cd) / ((N - 1) * (N - 2) * (N - 3))
	m := kf - 1
	res.statistic = (a2k - m) / math.sqrt(sigmasq)
	b0 := [7]f64{0.675, 1.281, 1.645, 1.96, 2.326, 2.573, 3.085}
	b1 := [7]f64{-0.245, 0.25, 0.678, 1.149, 1.822, 2.364, 3.615}
	b2 := [7]f64{-0.105, -0.305, -0.362, -0.391, -0.396, -0.345, -0.154}
	sig := [7]f64{0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001}
	for i in 0 ..< 7 {res.critical_values[i] = b0[i] + b1[i] / math.sqrt(m) + b2[i] / m}
	if res.statistic < res.critical_values[0] {
		res.p_value = 0.25
	} else if res.statistic > res.critical_values[6] {
		res.p_value = 0.001
	} else {
		// least-squares quadratic of log(sig) in the critical values, by
		// Householder QR of the centred and scaled design
		lsig: [7]f64
		for i in 0 ..< 7 {lsig[i] = math.ln(sig[i])}
		res.p_value = math.exp(_quad_fit_eval(res.critical_values, lsig, res.statistic))
	}
	return res, true
}

// value at x0 of the least-squares quadratic through the points (x, y)
@(private)
_quad_fit_eval :: proc(x, y: [7]f64, x0: f64) -> f64 {
	// centre and scale x for conditioning
	mx := 0.0
	for v in x {mx += v}
	mx /= 7
	sx := 0.0
	for v in x {sx = max(sx, abs(v - mx))}
	cols: [3][7]f64
	for i in 0 ..< 7 {
		t := (x[i] - mx) / sx
		cols[0][i], cols[1][i], cols[2][i] = 1, t, t * t
	}
	rhs := y
	r: [3][3]f64
	for j in 0 ..< 3 {
		nrm := 0.0
		for i in j ..< 7 {nrm += cols[j][i] * cols[j][i]}
		alpha := -math.copy_sign(math.sqrt(nrm), cols[j][j])
		v: [7]f64
		for i in j ..< 7 {v[i] = cols[j][i]}
		v[j] -= alpha
		vtv := 0.0
		for i in j ..< 7 {vtv += v[i] * v[i]}
		for l in j + 1 ..< 3 {
			d := 0.0
			for i in j ..< 7 {d += v[i] * cols[l][i]}
			for i in j ..< 7 {cols[l][i] -= 2 * d / vtv * v[i]}
			r[j][l] = cols[l][j]
		}
		d := 0.0
		for i in j ..< 7 {d += v[i] * rhs[i]}
		for i in j ..< 7 {rhs[i] -= 2 * d / vtv * v[i]}
		r[j][j] = alpha
	}
	c: [3]f64
	for j := 2; j >= 0; j -= 1 {
		s := rhs[j]
		for l in j + 1 ..< 3 {s -= r[j][l] * c[l]}
		c[j] = s / r[j][j]
	}
	t := (x0 - mx) / sx
	return c[0] + c[1] * t + c[2] * t * t
}

// Result of runs_test.
Runs_Test_Result :: struct {
	statistic: f64, // (R - E[R]) / sd(R), with the continuity correction if asked
	p_value:   f64,
	runs:      int, // number of runs R
	n_above:   int, // values above the threshold
	n_below:   int,
	expected:  f64, // E[R] = 1 + 2 n1 n2 / n
	variance:  f64,
}

// Wald-Wolfowitz runs test for randomness of a sequence: x is split at
// threshold (NaN, the default, means the median); values equal to it are
// dropped, as R's randtests::runs.test. Less means fewer runs than expected
// (clustering, trend), Greater more (alternation). Method Auto is exact up
// to 50 values left, otherwise the normal approximation; correction
// subtracts 1/2 from |R - E[R]| in the normal approximation (towards 0).
// statsmodels' runstest_1samp splits at x >= the mean instead, and its
// correction moves the statistic away from 0 when 0 < R - E[R] < 1/2.
// The statistic is NaN when every value lies on one side. ok is false for
// fewer than 2 values or a non-finite value or threshold.
runs_test :: proc(
	x: []f64,
	threshold := math.QNAN_F64,
	alternative := Alternative.Two_Sided,
	method := Method.Auto,
	correction := false,
) -> (
	res: Runs_Test_Result,
	ok: bool,
) {
	if len(x) < 2 || !_all_finite(x) || math.is_inf(threshold) {return}
	w.TEMP_GUARD()
	thr := threshold
	if math.is_nan(thr) {thr = _median_sorted(_sorted(x))}
	prev := 0
	for v in x {
		if v == thr {continue}
		s := 1 if v > thr else -1
		if s > 0 {res.n_above += 1} else {res.n_below += 1}
		if s != prev {res.runs += 1}
		prev = s
	}
	n1, n2 := f64(res.n_above), f64(res.n_below)
	n := n1 + n2
	res.expected = 1 + 2 * n1 * n2 / n
	res.variance = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / (n * n * (n - 1))
	r := f64(res.runs)
	d := r - res.expected
	if correction {d = math.copy_sign(max(0, abs(d) - 0.5), d)}
	res.statistic = d / math.sqrt(res.variance)
	nn := res.n_above + res.n_below
	exact := method == .Exact || (method == .Auto && nn <= 50)
	if exact && res.n_above > 0 && res.n_below > 0 {
		lo, hi: _Sum
		for rr in 2 ..= nn {
			p := _runs_pmf(rr, res.n_above, res.n_below)
			if rr <= res.runs {_sum_add(&lo, p)}
			if rr >= res.runs {_sum_add(&hi, p)}
		}
		l, h := min(1, _sum(lo)), min(1, _sum(hi))
		switch alternative {
		case .Less:
			res.p_value = l
		case .Greater:
			res.p_value = h
		case .Two_Sided:
			res.p_value = min(1, 2 * min(l, h))
		}
		return res, true
	}
	res.p_value = _p_normal(res.statistic, alternative)
	return res, true
}

// P(R = r) for n1 and n2 values of the two kinds in random order
@(private)
_runs_pmf :: proc(r, n1, n2: int) -> f64 {
	lc :: proc(n, k: int) -> f64 {
		if k < 0 || k > n {return math.inf_f64(-1)}
		return log_gamma(f64(n + 1)) - log_gamma(f64(k + 1)) - log_gamma(f64(n - k + 1))
	}
	total := lc(n1 + n2, n1)
	if r % 2 == 0 {
		k := r / 2
		return 2 * math.exp(lc(n1 - 1, k - 1) + lc(n2 - 1, k - 1) - total)
	}
	k := (r - 1) / 2
	return(
		math.exp(lc(n1 - 1, k) + lc(n2 - 1, k - 1) - total) +
		math.exp(lc(n1 - 1, k - 1) + lc(n2 - 1, k) - total) \
	)
}
