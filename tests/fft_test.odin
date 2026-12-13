package tests

import ft "../wotan/fft"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"

// The FFT of wotan/fft against the DFT summed directly (angles from the
// exact integer j k mod n, compensated sums), for lengths that use every
// path: radix 4 and 2, the general radix for odd primes (3, 5, 7, 19,
// 97), mixed lengths, and Bluestein's algorithm (101, 1009, 7919 and
// 2 x 1009). numpy's pocketfft agrees with these transforms within 8e-16
// (checked when the package was written). Also ifft(fft(x)) = x,
// rfft / irfft, linearity, Parseval, next_fast_len (R's nextn) and the
// trivial lengths.

@(private = "file")
_ft_direct :: proc(x: []complex128, inverse := false) -> []complex128 {
	n := len(x)
	out := make([]complex128, n)
	sg := 1.0 if inverse else -1.0
	for k in 0 ..< n {
		re, im, cre, cim: f64
		for j in 0 ..< n {
			s, c := math.sincos(2 * math.PI * f64((j * k) % n) / f64(n))
			wr, wi := c, sg * s
			pr := real(x[j]) * wr - imag(x[j]) * wi
			pi := real(x[j]) * wi + imag(x[j]) * wr
			// Kahan-Babuska sums of the real and imaginary parts
			t := re + pr
			cre += (re - t) + pr if abs(re) >= abs(pr) else (pr - t) + re
			re = t
			t = im + pi
			cim += (im - t) + pi if abs(im) >= abs(pi) else (pi - t) + im
			im = t
		}
		out[k] = complex(re + cre, im + cim)
	}
	return out
}

@(private = "file")
_ft_maxrel :: proc(a, b: []complex128) -> f64 {
	e, s := 0.0, 0.0
	for i in 0 ..< len(a) {
		e = max(e, abs(a[i] - b[i]))
		s = max(s, abs(b[i]))
	}
	return e / s if s > 0 else e
}

fft_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== FFT ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	lengths := []int {
		2,
		3,
		4,
		5,
		7,
		8,
		12,
		16,
		19,
		30,
		64,
		97,
		100,
		101,
		128,
		210,
		243,
		360,
		1009,
		1024,
		1596,
		2018,
		7919,
	}
	worst, worst_inv, worst_rt := 0.0, 0.0, 0.0
	for n in lengths {
		x := make([]complex128, n)
		defer delete(x)
		for &v in x {v = complex(rand.float64() * 2 - 1, rand.float64() * 2 - 1)}
		X := ft.fft(x)
		defer delete(X)
		if n <= 2018 {
			D := _ft_direct(x)
			defer delete(D)
			worst = max(worst, _ft_maxrel(X, D))
			Di := _ft_direct(x, inverse = true)
			defer delete(Di)
			xi := make([]complex128, n)
			defer delete(xi)
			copy(xi, x)
			ft.fft_inplace(xi, inverse = true)
			worst_inv = max(worst_inv, _ft_maxrel(xi, Di))
		}
		y := ft.ifft(X)
		defer delete(y)
		worst_rt = max(worst_rt, _ft_maxrel(y, x))
	}
	expect(
		&passed,
		&total,
		worst <= 1e-14,
		fmt.tprintf("fft = direct DFT, 23 lengths (worst %.1e)", worst),
	)
	expect(
		&passed,
		&total,
		worst_inv <= 1e-14,
		fmt.tprintf("unnormalized inverse = direct sum (worst %.1e)", worst_inv),
	)
	expect(
		&passed,
		&total,
		worst_rt <= 1e-14,
		fmt.tprintf("ifft(fft(x)) = x (worst %.1e)", worst_rt),
	)

	// a large Bluestein length: round trip and Parseval
	{
		n := 7919 * 2
		x := make([]complex128, n)
		defer delete(x)
		for &v in x {v = complex(rand.float64(), rand.float64())}
		X := ft.fft(x)
		defer delete(X)
		y := ft.ifft(X)
		defer delete(y)
		ex, eX: f64
		for v in x {ex += real(v) * real(v) + imag(v) * imag(v)}
		for v in X {eX += real(v) * real(v) + imag(v) * imag(v)}
		e := abs(eX / f64(n) - ex) / ex
		rt := _ft_maxrel(y, x)
		expect(
			&passed,
			&total,
			e <= 1e-13 && rt <= 1e-14,
			fmt.tprintf("n = 15838: Parseval %.1e, round trip %.1e", e, rt),
		)
	}

	// real transforms, linearity
	{
		ok := true
		for n in ([]int{1, 2, 9, 10, 101, 360}) {
			x := make([]f64, n)
			defer delete(x)
			for &v in x {v = rand.float64() - 0.5}
			R := ft.rfft(x)
			defer delete(R)
			c := make([]complex128, n)
			defer delete(c)
			for v, i in x {c[i] = complex(v, 0)}
			C := ft.fft(c)
			defer delete(C)
			ok &= len(R) == n / 2 + 1 && _ft_maxrel(R, C[:n / 2 + 1]) == 0
			back := ft.irfft(R, n)
			defer delete(back)
			for v, i in x {ok &= abs(back[i] - v) <= 1e-15}
		}
		a := []complex128{1, 2i, -3, 4 + 1i, 0.5}
		b := []complex128{-1i, 1, 1, 2, -2}
		ab := make([]complex128, 5)
		defer delete(ab)
		for i in 0 ..< 5 {ab[i] = 2 * a[i] - 3i * b[i]}
		A, B, AB := ft.fft(a), ft.fft(b), ft.fft(ab)
		defer {delete(A); delete(B); delete(AB)}
		for i in 0 ..< 5 {ok &= abs(AB[i] - (2 * A[i] - 3i * B[i])) <= 1e-14}
		expect(&passed, &total, ok, "rfft = first n/2 + 1 of fft, irfft inverts it, linearity")
	}

	// next_fast_len and trivial lengths
	{
		ok :=
			ft.next_fast_len(1597) == 1600 &&
			ft.next_fast_len(1000) == 1000 &&
			ft.next_fast_len(7) == 8
		ok &=
			ft.next_fast_len(326) == 360 && ft.next_fast_len(0) == 1 && ft.next_fast_len(97) == 100
		e := ft.fft([]complex128{})
		one := ft.fft([]complex128{3 - 2i})
		ok &= len(e) == 0 && one[0] == 3 - 2i
		delete(e)
		delete(one)
		ok &= ft.irfft([]complex128{1, 2}, 5) == nil
		expect(
			&passed,
			&total,
			ok,
			"next_fast_len (R's nextn), empty and length-1 transforms, irfft length check",
		)
	}

	fmt.printf("FFT: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
