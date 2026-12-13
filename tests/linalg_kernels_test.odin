package tests

import l "../wotan/linalg"
import "core:fmt"
import "core:math/rand"
import "core:mem"

// Banded Cholesky kernels of wotan/linalg (LINPACK dpbfa layout):
// - band_chol_factor / band_chol_solve / band_chol_inverse_band on the
//   second-difference matrix tridiag(-1, 2, -1), whose inverse is known in
//   closed form: min(i, j) (n + 1 - max(i, j)) / (n + 1)
// - random symmetric positive definite band matrices with 0 to 5 bands
//   against a dense Gauss-Jordan inverse
// - a matrix that is not positive definite gives false

linalg_kernels_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Linear Algebra: banded Cholesky kernels ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}

	// second differences: exact inverse, and a solve with an integer solution
	{
		n :: 40
		abd := make([]f64, 2 * n)
		for j in 0 ..< n {
			abd[j * 2 + 1] = 2
			if j > 0 {abd[j * 2] = -1}
		}
		ok := l.band_chol_factor(abd, n, 1)
		x0 := make([]f64, n)
		b := make([]f64, n)
		for i in 0 ..< n {x0[i] = f64(i % 7 - 3)}
		for i in 0 ..< n {
			b[i] = 2 * x0[i]
			if i > 0 {b[i] -= x0[i - 1]}
			if i < n - 1 {b[i] -= x0[i + 1]}
		}
		l.band_chol_solve(abd, n, 1, b)
		es := 0.0
		for i in 0 ..< n {es = max(es, abs(b[i] - x0[i]))}
		sig := make([]f64, 2 * n)
		l.band_chol_inverse_band(abd, n, 1, sig)
		ei := 0.0
		for j in 0 ..< n {
			for i in max(j - 1, 0) ..= j {
				exact := f64((i + 1) * (n - j)) / f64(n + 1) // i <= j, 1-based min(i,j) (n+1-max(i,j))
				ei = max(ei, abs(sig[j * 2 + 1 + i - j] - exact) / exact)
			}
		}
		expect(
			&passed,
			&total,
			ok && es <= 1e-12 && ei <= 1e-13,
			fmt.tprintf(
				"band_chol on tridiag(-1, 2, -1), n = %d: solve to the integer solution (%.1e), in-band inverse vs its closed form (%.1e)",
				n,
				es,
				ei,
			),
		)
	}

	// random SPD band matrices against a dense inverse
	{
		worst := 0.0
		all_ok := true
		ncase := 0
		for m in ([]int{0, 1, 2, 3, 5}) {
			for n in ([]int{1, 2, 4, 7, 30}) {
				ncase += 1
				dense := make([]f64, n * n)
				for i in 0 ..< n {
					for j in i ..< min(n, i + m + 1) {
						v := rand.float64() - 0.5
						if i == j {v = f64(m) + 1.5 + rand.float64()}
						dense[i * n + j] = v
						dense[j * n + i] = v
					}
				}
				ld := m + 1
				abd := make([]f64, ld * n)
				for j in 0 ..< n {for i in max(j - m, 0) ..= j {abd[j * ld + m + i - j] = dense[i * n + j]}}
				b := make([]f64, n)
				for &v in b {v = rand.float64() - 0.5}
				x := make([]f64, n)
				copy(x, b)
				if !l.band_chol_factor(abd, n, m) {all_ok = false; continue}
				l.band_chol_solve(abd, n, m, x)
				sig := make([]f64, ld * n)
				l.band_chol_inverse_band(abd, n, m, sig)
				a2 := make([]f64, n * n)
				copy(a2, dense)
				inv := make([]f64, n * n)
				if !l.gauss_jordan_inverse(a2, n, inv) {all_ok = false; continue}
				for i in 0 ..< n {
					s := 0.0
					for k in 0 ..< n {s += inv[i * n + k] * b[k]}
					worst = max(worst, abs(s - x[i]))
					for j in i ..< min(n, i + m + 1) {worst = max(worst, abs(inv[i * n + j] - sig[j * ld + m + i - j]))}
				}
			}
		}
		// not positive definite: diag 1, off-diagonal 2
		nd := []f64{0, 1, 2, 1, 2, 1}
		indefinite := l.band_chol_factor(nd, 3, 1)
		expect(
			&passed,
			&total,
			all_ok && worst <= 1e-14 && !indefinite,
			fmt.tprintf(
				"band_chol, %d random SPD band matrices (0-5 bands, n 1-30): solve and in-band inverse vs dense Gauss-Jordan (worst %.1e); not positive definite -> false",
				ncase,
				worst,
			),
		)
	}

	fmt.printf("Banded Cholesky kernels: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
