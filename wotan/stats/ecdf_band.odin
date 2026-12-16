package stats

import w "../core"
import "core:math"
import "core:mem"

// Simultaneous confidence band for the empirical distribution function of n
// independent draws from a continuous distribution (Säilynoja, Bürkner and
// Vehtari 2022, "Graphical test for discrete uniformity and its
// applications in goodness-of-fit evaluation and multiple sample
// comparison"), as ArviZ's ecdf_confidence_band with method "optimized".
//
// cdf holds the distribution function F at the evaluation points: values in
// [0, 1], non-decreasing (for a uniformity check of probability integral
// transforms, the points themselves). The band at point i is the central
// binomial interval [ppf((1-γ)/2), ppf((1+γ)/2)] of Binomial(n, F_i),
// divided by n. A pointwise level γ = prob would let the whole ECDF leave
// the band too often, so γ is raised to the smallest level at which the
// probability that the ECDF stays inside the band at every point is at
// least prob. That probability is computed exactly, by stepping the count
// of draws below each point along the points: given j draws below F_{i-1},
// the count below F_i is j plus Binomial(n - j, (F_i - F_{i-1}) / (1 - F_{i-1})).
//
// Returns the band as ECDF values (fractions of n) at each point, the
// pointwise level γ and the exact simultaneous coverage. ok = false for
// n < 1, prob outside (0, 1), an empty cdf or one with values outside
// [0, 1] or decreasing.
Ecdf_Band :: struct {
	lower, upper: []f64, // at each evaluation point
	gamma:        f64, // the pointwise level of the band
	coverage:     f64, // the probability that the ECDF stays inside: ≥ prob
	allocator:    mem.Allocator,
}

ecdf_band_destroy :: proc(b: ^Ecdf_Band) {
	delete(b.lower, b.allocator)
	delete(b.upper, b.allocator)
	b^ = {}
}

ecdf_band :: proc(
	n: int,
	cdf: []f64,
	prob := 0.95,
	allocator := context.allocator,
) -> (
	band: Ecdf_Band,
	ok: bool,
) {
	if n < 1 || !(prob > 0 && prob < 1) || len(cdf) == 0 {return {}, false}
	for v, i in cdf {
		if !(v >= 0 && v <= 1) {return {}, false}
		if i > 0 && v < cdf[i - 1] {return {}, false}
	}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	// the distinct values decide the coverage
	u := make([dynamic]f64, 0, len(cdf), ta)
	for v in cdf {if len(u) == 0 || v > u[len(u) - 1] {append(&u, v)}}
	lf := make([]f64, n + 1, ta) // log k!
	for k in 1 ..= n {lf[k] = lf[k - 1] + math.ln(f64(k))}
	G := len(u)
	lo, hi := make([]int, G, ta), make([]int, G, ta) // at the trial level
	lo_a, hi_a := make([]int, G, ta), make([]int, G, ta) // at the level below
	lo_b, hi_b := make([]int, G, ta), make([]int, G, ta) // at the level above
	cur := make([]f64, n + 1, ta)
	nxt := make([]f64, n + 1, ta)

	intervals :: proc(g: f64, n: int, u: []f64, lo, hi: []int) {
		for f, i in u {lo[i], hi[i] = _ecdf_interval(n, f, g)}
	}
	// the probability that the counts stay inside [lo, hi] at every point
	coverage :: proc(n: int, u: []f64, lf: []f64, lo, hi: []int, cur, nxt: []f64) -> f64 {
		// cur: the probability of count j below the previous point and inside the band so far
		for &v in cur {v = 0}
		cur[0] = 1
		jlo, jhi := 0, 0
		prev := 0.0
		for f, i in u {
			p := (f - prev) / (1 - prev)
			lp, lq := math.ln(p), math.log1p(-p)
			for k in lo[i] ..= hi[i] {
				s := 0.0
				for j in jlo ..= min(jhi, k) {
					if cur[j] == 0 {continue}
					m, r := n - j, k - j
					t: f64
					if p >= 1 {
						t = 1 if r == m else 0
					} else if p <= 0 {
						t = 1 if r == 0 else 0
					} else {
						t = math.exp(lf[m] - lf[r] - lf[m - r] + f64(r) * lp + f64(m - r) * lq)
					}
					s += cur[j] * t
				}
				nxt[k] = s
			}
			for j in jlo ..= jhi {cur[j] = 0}
			for k in lo[i] ..= hi[i] {cur[k], nxt[k] = nxt[k], 0}
			jlo, jhi = lo[i], hi[i]
			prev = f
			if prev >= 1 {break}
		}
		total := 0.0
		for j in jlo ..= jhi {total += cur[j]}
		return total
	}
	same :: proc(a, b, c, d: []int) -> bool {
		for v, i in a {if v != c[i] || b[i] != d[i] {return false}}
		return true
	}

	// the smallest level whose coverage reaches prob: the coverage is a
	// non-decreasing step function of the level, so bisect, computing it
	// only when the trial level changes the band
	a, b := prob, 1.0
	intervals(a, n, u[:], lo_a, hi_a)
	g := a
	c := coverage(n, u[:], lf, lo_a, hi_a, cur, nxt)
	if c < prob {
		intervals(b, n, u[:], lo_b, hi_b)
		c = math.nan_f64() // at b, computed when needed
		for _ in 0 ..< 64 {
			m := 0.5 * (a + b)
			if m <= a || m >= b {break}
			intervals(m, n, u[:], lo, hi)
			if same(lo, hi, lo_b, hi_b) {
				b = m
			} else if same(lo, hi, lo_a, hi_a) {
				a = m
			} else if cm := coverage(n, u[:], lf, lo, hi, cur, nxt); cm >= prob {
				b, c = m, cm
				copy(lo_b, lo)
				copy(hi_b, hi)
			} else {
				a = m
				copy(lo_a, lo)
				copy(hi_a, hi)
			}
		}
		g = b
		if math.is_nan(c) {c = coverage(n, u[:], lf, lo_b, hi_b, cur, nxt)}
	}
	band = Ecdf_Band {
		lower     = make([]f64, len(cdf), allocator),
		upper     = make([]f64, len(cdf), allocator),
		gamma     = g,
		coverage  = c,
		allocator = allocator,
	}
	for f, i in cdf {
		l, h := _ecdf_interval(n, f, g)
		band.lower[i], band.upper[i] = f64(l) / f64(n), f64(h) / f64(n)
	}
	return band, true
}

// the central interval of level g of Binomial(n, f) in counts, as scipy's
// binom.interval: [ppf((1 - g) / 2), ppf((1 + g) / 2)]
@(private = "file")
_ecdf_interval :: proc(n: int, f, g: f64) -> (lo, hi: int) {
	if f <= 0 {return 0, 0}
	if f >= 1 {return n, n}
	d := Binomial{n, f}
	lo = max(int(binomial_ppf(d, (1 - g) / 2)), 0)
	hi = min(int(binomial_ppf(d, (1 + g) / 2)), n)
	return
}
