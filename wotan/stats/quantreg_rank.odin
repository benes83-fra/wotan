package stats

import "core:math"

// Confidence intervals of quantile regression coefficients by inverting the
// regression rank-score test (Gutenbrunner, Jurečková, Koenker and Portnoy
// 1993; Koenker 1994): R's summary.rq(se = "rank"), rq.fit.br(ci = TRUE).
//
// For coefficient j and a value b, the model without x_j is fitted to
// y - b x_j; its dual solution gives the rank scores â_i(τ), and
// T(b) = Σ x_ij (â_i + τ - 1) / sqrt(q_j τ (1 - τ)) is the rank test of
// β_j = b, with q_j = 1 / [(XᵀX)⁻¹]_jj (iid) or its version weighted by the
// local sparsities (Koenker and Machado 1999). T is a step function of b; the
// interval is where |T| stays below the t quantile, found by parametric
// programming from the estimate outward, and interpolated linearly between
// the last step inside and the first outside, as R does. The simplex is a
// literal port of quantreg's Fortran rqbr (Barrodale-Roberts as modified by
// Koenker and d'Orey), so the intervals are R's.

// lower[j], upper[j]: the interpolated interval of coefficient j (±Inf
// when the test never rejects on that side); ok = false when the simplex
// ends prematurely (a conditioning problem, R's "Premature end").
@(private)
_rq_rank_ci :: proc(
	a: [][]f64, // columns of the (weighted) design, intercept included
	b: []f64, // the (weighted) response
	tau: f64,
	qn: []f64,
	cutoff: f64,
	lower, upper: []f64,
) -> (
	ok: bool,
) {
	m, nn := len(b), len(a)
	ta := context.temp_allocator
	TOLER :: 3.666852862501036e-11 // .Machine$double.eps^(2/3)
	BIG :: max(f64)
	m1, m2, m3, m4, m5 := m + 1, m + 2, m + 3, m + 4, m + 5
	// wa is (m + 5) x (nn + 4), column-major, 1-based as in the Fortran
	wa := make([]f64, m5 * (nn + 4), ta)
	W :: #force_inline proc(wa: []f64, m5, i, j: int) -> ^f64 {return &wa[(j - 1) * m5 + i - 1]}
	A :: #force_inline proc(a: [][]f64, i, j: int) -> f64 {return a[j - 1][i - 1]}
	sgn :: #force_inline proc(v: f64) -> f64 {return math.copy_sign(1.0, v)}
	wb := make([]f64, m + 1, ta)
	s := make([]int, m + 1, ta)
	x := make([]f64, nn + 1, ta)
	dsol := make([]f64, m + 1, ta)
	sol1 := make([]f64, nn + 1, ta)
	sol2 := make([]f64, nn + 1, ta)
	ci: [5][]f64 // ci[1..4][j]
	tnmat: [5][]f64
	for r in 1 ..= 4 {
		ci[r] = make([]f64, nn + 1, ta)
		tnmat[r] = make([]f64, nn + 1, ta)
	}

	n := nn
	t := tau
	lci2, lup := false, true
	idxcf := 0
	tnew, told, tn, smax := 0.0, 0.0, 0.0, 0.0
	kr, kl, kount, in_, out := 1, 1, 0, 0, 0
	W(wa, m5, m2, nn + 1)^ = 1

	// the simplex from the current tableau; false: premature end
	State :: enum {
		Stage2_Choose,
		Leave,
		Label20,
		Label30,
	}
	simplex :: proc(
		wa: []f64,
		m, m5, n: int,
		t: f64,
		init: bool,
		kr, kl, kount, in_, out: ^int,
		wb: []f64,
		s: []int,
	) -> bool {
		W :: #force_inline proc(wa: []f64, m5, i, j: int) -> ^f64 {return(
				&wa[(j - 1) * m5 + i - 1] \
			)}
		m1, m2, m3, m4 := m + 1, m + 2, m + 3, m + 4
		n1, n3, n4 := n + 1, n + 3, n + 4
		for j in 1 ..= n {W(wa, m5, m1, j)^ = W(wa, m5, m2, j)^ + W(wa, m5, m3, j)^ * t}
		stage := !init
		st := State.Stage2_Choose
		if !init {
			kr^, kl^ = 1, 1
			st = .Label30
		}
		for {
			switch st {
			case .Stage2_Choose:
				stage = false
				max_d := -BIG
				for j in kr^ ..= n {
					d := W(wa, m5, m1, j)^
					if d < 0 {
						if d > -2 {continue}
						d = -d - 2
					}
					if d > max_d {max_d = d; in_^ = j}
				}
				if max_d <= TOLER {return true}
				if W(wa, m5, m1, in_^)^ <= 0 {
					for i in 1 ..= m4 {W(wa, m5, i, in_^)^ = -W(wa, m5, i, in_^)^}
					W(wa, m5, m1, in_^)^ -= 2
					W(wa, m5, m2, in_^)^ -= 2
				}
				st = .Leave
			case .Leave:
				k := 0
				test := false
				for i in kl^ ..= m {
					d := W(wa, m5, i, in_^)^
					if d > TOLER {
						k += 1
						wb[k] = W(wa, m5, i, n1)^ / d
						s[k] = i
						test = true
					}
				}
				pivoted := false
				for {
					if k <= 0 {
						test = false
					} else {
						mn := BIG
						j := 0
						for i in 1 ..= k {
							if wb[i] < mn {j = i; mn = wb[i]; out^ = s[i]}
						}
						wb[j] = wb[k]
						s[j] = s[k]
						k -= 1
					}
					if !test && stage {break} 	// linear dependence in stage 1
					if !test {return false}
					pivot := W(wa, m5, out^, in_^)^
					if W(wa, m5, m1, in_^)^ - pivot - pivot <= TOLER {
						pivoted = true
						break
					}
					for j in kr^ ..= n3 {
						d := W(wa, m5, out^, j)^
						W(wa, m5, m1, j)^ = W(wa, m5, m1, j)^ - d - d
						W(wa, m5, m2, j)^ = W(wa, m5, m2, j)^ - d - d
						W(wa, m5, out^, j)^ = -d
					}
					W(wa, m5, out^, n4)^ = -W(wa, m5, out^, n4)^
				}
				if !pivoted {
					for i in 1 ..= m4 {
						W(wa, m5, i, kr^)^, W(wa, m5, i, in_^)^ =
							W(wa, m5, i, in_^)^, W(wa, m5, i, kr^)^
					}
					kr^ += 1
					st = .Label20
					continue
				}
				// label 10: pivot on wa(out, in)
				o, c := out^, in_^
				pivot := W(wa, m5, o, c)^
				for j in kr^ ..= n3 {if j != c {W(wa, m5, o, j)^ /= pivot}}
				for i in 1 ..= m3 {
					if i == o {continue}
					d := W(wa, m5, i, c)^
					for j in kr^ ..= n3 {if j != c {W(wa, m5, i, j)^ -= d * W(wa, m5, o, j)^}}
				}
				for i in 1 ..= m3 {if i != o {W(wa, m5, i, c)^ = -W(wa, m5, i, c)^ / pivot}}
				W(wa, m5, o, c)^ = 1 / pivot
				d := W(wa, m5, o, n4)^
				W(wa, m5, o, n4)^ = W(wa, m5, m4, c)^
				W(wa, m5, m4, c)^ = d
				kount^ += 1
				if !stage {
					st = .Stage2_Choose
					continue
				}
				// interchange rows in stage 1
				kl^ += 1
				for j in kr^ ..= n4 {
					W(wa, m5, o, j)^, W(wa, m5, kount^, j)^ =
						W(wa, m5, kount^, j)^, W(wa, m5, o, j)^
				}
				st = .Label20
			case .Label20:
				st = .Stage2_Choose if kount^ + kr^ == n1 else .Label30
			case .Label30:
				max_d := -1.0
				for j in kr^ ..= n {
					if abs(W(wa, m5, m4, j)^) <= f64(n) {
						d := abs(W(wa, m5, m1, j)^)
						if d > max_d {max_d = d; in_^ = j}
					}
				}
				if W(wa, m5, m1, in_^)^ < 0 {
					for i in 1 ..= m4 {W(wa, m5, i, in_^)^ = -W(wa, m5, i, in_^)^}
				}
				st = .Leave
			}
		}
	}

	for { 	// #0: a fresh tableau
		n1, n2, n3, n4 := n + 1, n + 2, n + 3, n + 4
		for i in 1 ..= m {
			k := 1
			for j in 1 ..= nn {
				if k <= nn && j != idxcf {
					W(wa, m5, i, k)^ = A(a, i, j)
					k += 1
				}
			}
			W(wa, m5, i, n4)^ = f64(n + i)
			W(wa, m5, i, n2)^ = b[i - 1]
			W(wa, m5, i, n3)^ = tnew * A(a, i, idxcf) if idxcf != 0 else 0
			W(wa, m5, i, n1)^ = W(wa, m5, i, n2)^ - W(wa, m5, i, n3)^
			if W(wa, m5, i, n1)^ < 0 {
				for j in 1 ..= n4 {W(wa, m5, i, j)^ = -W(wa, m5, i, j)^}
			}
		}
		for j in 1 ..= n {
			W(wa, m5, m4, j)^ = f64(j)
			W(wa, m5, m2, j)^ = 0
			W(wa, m5, m3, j)^ = 0
			for i in 1 ..= m {
				aux := sgn(W(wa, m5, m4, j)^) * W(wa, m5, i, j)^
				W(wa, m5, m2, j)^ += aux * (1 - sgn(W(wa, m5, i, n4)^))
				W(wa, m5, m3, j)^ += aux * sgn(W(wa, m5, i, n4)^)
			}
			W(wa, m5, m3, j)^ *= 2
		}
		kount = 0
		init := false
		// what to do after this tableau: next side (70) or next coefficient (60)
		Next :: enum {
			None,
			Go60,
			Go70,
		}
		next := Next.None
		for next == .None { 	// #1
			if !simplex(wa, m, m5, n, t, init, &kr, &kl, &kount, &in_, &out, wb, s) {
				return false // premature end
			}
			if kr == 1 {
				for j in 1 ..= n {
					d := abs(W(wa, m5, m1, j)^)
					if d <= TOLER || 2 - d <= TOLER {
						W(wa, m5, m2, nn + 1)^ = 0 // nonunique (R's flag 1)
						break
					}
				}
			}
			kount = 0
			if !lci2 {
				for i in 1 ..= kl - 1 {
					k := int(W(wa, m5, i, n4)^ * sgn(W(wa, m5, i, n4)^))
					x[k] = W(wa, m5, i, n1)^ * sgn(W(wa, m5, i, n4)^)
				}
			}
			for i in 1 ..= n {
				kd := int(abs(W(wa, m5, m4, i)^)) - n
				dsol[kd] = 1 + W(wa, m5, m1, i)^ / 2
				if W(wa, m5, m4, i)^ < 0 {dsol[kd] = 1 - dsol[kd]}
			}
			for i in kl ..= m {
				kd := int(abs(W(wa, m5, i, n4)^)) - n
				if W(wa, m5, i, n4)^ < 0 {dsol[kd] = 0}
				if W(wa, m5, i, n4)^ > 0 {dsol[kd] = 1}
			}
			if !lci2 {break}

			// the rank test at tnew, then the next break point
			a1 := 0.0
			for i in 1 ..= m {a1 += A(a, i, idxcf) * (dsol[i] + t - 1)}
			tn = a1 / math.sqrt(qn[idxcf - 1] * t * (1 - t))
			if abs(tn) < cutoff {
				smax = BIG if lup else -BIG
				for i in 1 ..= kl - 1 {
					k := int(W(wa, m5, i, n4)^ * sgn(W(wa, m5, i, n4)^))
					sol1[k] = W(wa, m5, i, n2)^ * sgn(W(wa, m5, i, n4)^)
					sol2[k] = W(wa, m5, i, n3)^ * sgn(W(wa, m5, i, n4)^) / tnew
				}
				for i in kl ..= m {
					a1 = 0
					b1 := 0.0
					k := int(W(wa, m5, i, n4)^ * sgn(W(wa, m5, i, n4)^)) - n
					l := 1
					for j in 1 ..= n {
						if j == idxcf {l += 1}
						a1 += A(a, k, l) * sol1[j]
						b1 += A(a, k, l) * sol2[j]
						l += 1
					}
					tnt := (b[k - 1] - a1) / (A(a, k, idxcf) - b1)
					if lup {
						if tnt > tnew && tnt < smax {smax = tnt; out = i}
					} else {
						if tnt < tnew && tnt > smax {smax = tnt; out = i}
					}
				}
				if lup {
					told = tnew
					tnew = smax + TOLER
					ci[3][idxcf] = told - TOLER
					tnmat[3][idxcf] = tn
					if !(tnew < BIG - TOLER) {
						ci[3][idxcf], ci[4][idxcf] = BIG, BIG
						tnmat[3][idxcf], tnmat[4][idxcf] = tn, tn
						lup = false
						next = .Go70
						continue
					}
				} else {
					told = tnew
					tnew = smax - TOLER
					ci[2][idxcf] = told + TOLER
					tnmat[2][idxcf] = tn
					if !(tnew > -BIG + TOLER) {
						ci[2][idxcf], ci[1][idxcf] = -BIG, -BIG
						tnmat[2][idxcf], tnmat[1][idxcf] = tn, tn
						lup = true
						next = .Go60
						continue
					}
				}
				// update the new marginal cost
				for i in 1 ..= m {
					W(wa, m5, i, n3)^ = W(wa, m5, i, n3)^ / told * tnew
					W(wa, m5, i, n1)^ = W(wa, m5, i, n2)^ - W(wa, m5, i, n3)^
				}
				for j in kr ..= n3 {
					d := W(wa, m5, out, j)^
					W(wa, m5, m1, j)^ = W(wa, m5, m1, j)^ - d - d
					W(wa, m5, m2, j)^ = W(wa, m5, m2, j)^ - d - d
					W(wa, m5, out, j)^ = -d
				}
				W(wa, m5, out, n4)^ = -W(wa, m5, out, n4)^
				init = true
			} else if lup {
				ci[4][idxcf] = tnew - TOLER
				tnmat[4][idxcf] = tn
				lup = false
				next = .Go70
			} else {
				ci[1][idxcf] = tnew + TOLER
				tnmat[1][idxcf] = tn
				lup = true
				next = .Go60
			}
		}

		if !lci2 {
			// the first fit (labels 40 and 50): rqbr stops here when its
			// flag cell holds 2
			if W(wa, m5, m2, nn + 1)^ == 2 {return false}
			lci2 = true
			n = nn - 1
			next = .Go60
		}
		if next == .Go60 {
			idxcf += 1
			if idxcf > nn {break}
		}
		// label 70: start a side of coefficient idxcf at the estimate
		if lup {
			tnew = x[idxcf] + TOLER
			told = tnew
			ci[3][idxcf] = x[idxcf]
			tnmat[3][idxcf] = 0
		} else {
			tnew = x[idxcf] - TOLER
			told = tnew
			ci[2][idxcf] = x[idxcf]
			tnmat[2][idxcf] = 0
		}
	}

	// R's interp = TRUE: between the last step inside and the first outside
	for j in 1 ..= nn {
		up :=
			ci[3][j] +
			abs(ci[4][j] - ci[3][j]) * (cutoff - abs(tnmat[3][j])) / abs(tnmat[4][j] - tnmat[3][j])
		lo :=
			ci[2][j] -
			abs(ci[1][j] - ci[2][j]) * (cutoff - abs(tnmat[2][j])) / abs(tnmat[1][j] - tnmat[2][j])
		if math.is_nan(up) || up >= BIG {up = math.inf_f64(1)}
		if math.is_nan(lo) || lo <= -BIG {lo = math.inf_f64(-1)}
		lower[j - 1], upper[j - 1] = lo, up
	}
	return true
}
