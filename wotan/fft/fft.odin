package fft

import w "../core"
import "core:math"

// The discrete Fourier transform of any length.
//
//     X_k = Σ_{j=0}^{n-1} x_j e^(-2πi jk/n),  k = 0 .. n-1
//
// fft is unnormalized and ifft divides by n, so ifft(fft(x)) = x (numpy's
// and scipy's convention; R's fft(z, inverse = TRUE) does not divide).
// Lengths whose prime factors are at most 100 use a mixed-radix Cooley-Tukey
// transform (radix 4, 2 and a general radix for odd primes); others use
// Bluestein's algorithm, a convolution of power-of-two length. Both take
// O(n log n) operations. The twiddle factors are computed directly, not by
// recurrence, so the relative error stays near 1e-16 log n.
//
// next_fast_len(n) gives the smallest length >= n with prime factors 2, 3
// and 5 only (R's nextn), for zero padding.

// primes above this use Bluestein's algorithm
@(private)
BLUESTEIN_PRIME :: 100

// The DFT of x, in a new slice.
fft :: proc(x: []complex128, allocator := context.allocator) -> []complex128 {
	out := make([]complex128, len(x), allocator)
	copy(out, x)
	fft_inplace(out)
	return out
}

// The inverse DFT of x divided by n, in a new slice: ifft(fft(x)) = x.
ifft :: proc(x: []complex128, allocator := context.allocator) -> []complex128 {
	out := make([]complex128, len(x), allocator)
	copy(out, x)
	fft_inplace(out, inverse = true)
	s := 1 / f64(max(len(x), 1))
	for &v in out {v *= complex(s, 0)}
	return out
}

// The DFT of a real series: the n/2 + 1 values X_0 .. X_{n/2} (the others
// are their complex conjugates, X_{n-k} = conj(X_k)).
rfft :: proc(x: []f64, allocator := context.allocator) -> []complex128 {
	n := len(x)
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	buf := make([]complex128, n, context.temp_allocator)
	for v, i in x {buf[i] = complex(v, 0)}
	fft_inplace(buf)
	out := make([]complex128, n / 2 + 1 if n > 0 else 0, allocator)
	copy(out, buf[:len(out)])
	return out
}

// The real series of length n whose rfft is x (len(x) = n/2 + 1): the
// inverse of rfft, divided by n. The imaginary parts of X_0 and, for even
// n, of X_{n/2} are ignored.
irfft :: proc(x: []complex128, n: int, allocator := context.allocator) -> []f64 {
	if n <= 0 || len(x) != n / 2 + 1 {return nil}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	buf := make([]complex128, n, context.temp_allocator)
	for k in 0 ..= n / 2 {buf[k] = x[k]}
	buf[0] = complex(real(x[0]), 0)
	if n % 2 == 0 {buf[n / 2] = complex(real(x[n / 2]), 0)}
	for k in n / 2 + 1 ..< n {buf[k] = conj(x[n - k])}
	fft_inplace(buf, inverse = true)
	out := make([]f64, n, allocator)
	for v, i in buf {out[i] = real(v) / f64(n)}
	return out
}

// The DFT of x in place, or with inverse = true the unnormalized inverse
// (the sum with e^(+2πi jk/n), not divided by n).
fft_inplace :: proc(x: []complex128, inverse := false) {
	n := len(x)
	if n <= 1 {return}
	w.TEMP_GUARD()
	factors, big := _factorize(n)
	if big {
		_bluestein(x, inverse)
		return
	}
	tw := _twiddles(n, inverse)
	src := make([]complex128, n, context.temp_allocator)
	copy(src, x)
	scratch := make([]complex128, _max_factor(factors[:]), context.temp_allocator)
	p := _Plan{n, tw, inverse, scratch}
	_work(&p, x, src, 0, 1, factors[:])
}

// The smallest length >= n whose prime factors are 2, 3 and 5 (R's nextn).
next_fast_len :: proc(n: int) -> int {
	if n <= 1 {return 1}
	for m := n;; m += 1 {
		r := m
		for f in ([3]int{2, 3, 5}) {for r % f == 0 {r /= f}}
		if r == 1 {return m}
	}
}

@(private)
_Plan :: struct {
	n:       int,
	tw:      []complex128, // e^(∓2πi k/n), k < n
	inverse: bool,
	scratch: []complex128,
}

// radices: 4 while possible, then 2, then the odd primes; pairs (p, m)
// with m the length left after p. big = a prime factor above BLUESTEIN_PRIME.
@(private)
_factorize :: proc(n: int) -> (f: [dynamic]int, big: bool) {
	f = make([dynamic]int, context.temp_allocator)
	r := n
	push :: proc(f: ^[dynamic]int, p: int, r: ^int) {
		r^ /= p
		append(f, p, r^)
	}
	for r % 4 == 0 {push(&f, 4, &r)}
	for r % 2 == 0 {push(&f, 2, &r)}
	for p := 3; p * p <= r; p += 2 {
		for r % p == 0 {
			if p > BLUESTEIN_PRIME {big = true}
			push(&f, p, &r)
		}
	}
	if r > 1 {
		if r > BLUESTEIN_PRIME {big = true}
		push(&f, r, &r)
	}
	return
}

@(private)
_max_factor :: proc(f: []int) -> int {
	m := 1
	for i := 0; i < len(f); i += 2 {m = max(m, f[i])}
	return m
}

// e^(-2πi k/n) (e^(+2πi k/n) for the inverse), from the angles of k <= n/2
// and conjugate symmetry
@(private)
_twiddles :: proc(n: int, inverse: bool) -> []complex128 {
	tw := make([]complex128, n, context.temp_allocator)
	sg := 1.0 if inverse else -1.0
	for k in 0 ..= n / 2 {
		s, c := math.sincos(2 * math.PI * f64(k) / f64(n))
		tw[k] = complex(c, sg * s)
	}
	for k in n / 2 + 1 ..< n {tw[k] = conj(tw[n - k])}
	return tw
}

// decimation in time: out[0 .. p m) is the DFT of the p m values
// src[start + j fstride]
@(private)
_work :: proc(p: ^_Plan, out, src: []complex128, start, fstride: int, factors: []int) {
	r, m := factors[0], factors[1]
	if m == 1 {
		for k in 0 ..< r {out[k] = src[start + k * fstride]}
	} else {
		for k in 0 ..< r {
			_work(p, out[k * m:(k + 1) * m], src, start + k * fstride, fstride * r, factors[2:])
		}
	}
	switch r {
	case 2:
		_bfly2(p, out, fstride, m)
	case 4:
		_bfly4(p, out, fstride, m)
	case:
		_bfly_generic(p, out, fstride, r, m)
	}
}

@(private)
_bfly2 :: proc(p: ^_Plan, out: []complex128, fstride, m: int) {
	for k in 0 ..< m {
		t := out[m + k] * p.tw[k * fstride]
		out[m + k] = out[k] - t
		out[k] += t
	}
}

@(private)
_bfly4 :: proc(p: ^_Plan, out: []complex128, fstride, m: int) {
	tw := p.tw
	for k in 0 ..< m {
		s0 := out[k + m] * tw[k * fstride]
		s1 := out[k + 2 * m] * tw[2 * k * fstride]
		s2 := out[k + 3 * m] * tw[3 * k * fstride]
		s5 := out[k] - s1
		a := out[k] + s1
		s3 := s0 + s2
		s4 := s0 - s2
		out[k + 2 * m] = a - s3
		out[k] = a + s3
		// -i s4 forward, +i s4 inverse
		if p.inverse {
			out[k + m] = complex(real(s5) - imag(s4), imag(s5) + real(s4))
			out[k + 3 * m] = complex(real(s5) + imag(s4), imag(s5) - real(s4))
		} else {
			out[k + m] = complex(real(s5) + imag(s4), imag(s5) - real(s4))
			out[k + 3 * m] = complex(real(s5) - imag(s4), imag(s5) + real(s4))
		}
	}
}

// radix r: out[u + q m] = Σ_j scratch_j tw[(j (u + q m) fstride) mod n]
@(private)
_bfly_generic :: proc(p: ^_Plan, out: []complex128, fstride, r, m: int) {
	tw, n := p.tw, p.n
	sc := p.scratch[:r]
	for u in 0 ..< m {
		for q in 0 ..< r {sc[q] = out[u + q * m]}
		for q in 0 ..< r {
			k := u + q * m
			step := (fstride * k) % n
			idx := 0
			acc := sc[0]
			for j in 1 ..< r {
				idx += step
				if idx >= n {idx -= n}
				acc += sc[j] * tw[idx]
			}
			out[k] = acc
		}
	}
}

// Bluestein: X_k = c_k Σ_j (x_j c_j) conj(c_{k-j}) with the chirp
// c_k = e^(∓πi k²/n), a convolution done by FFTs of power-of-two length.
// k² is reduced mod 2n in integers, so the chirp's angle stays exact.
@(private)
_bluestein :: proc(x: []complex128, inverse: bool) {
	n := len(x)
	M := 1
	for M < 2 * n - 1 {M *= 2}
	sg := 1.0 if inverse else -1.0
	c := make([]complex128, n, context.temp_allocator)
	for k in 0 ..< n {
		e := (k * k) % (2 * n)
		s, co := math.sincos(math.PI * f64(e) / f64(n))
		c[k] = complex(co, sg * s)
	}
	a := make([]complex128, M, context.temp_allocator)
	b := make([]complex128, M, context.temp_allocator)
	for k in 0 ..< n {a[k] = x[k] * c[k]}
	b[0] = conj(c[0])
	for k in 1 ..< n {
		b[k] = conj(c[k])
		b[M - k] = conj(c[k])
	}
	fft_inplace(a)
	fft_inplace(b)
	for k in 0 ..< M {a[k] *= b[k]}
	fft_inplace(a, inverse = true)
	s := 1 / f64(M)
	for k in 0 ..< n {x[k] = a[k] * complex(s, 0) * c[k]}
}
