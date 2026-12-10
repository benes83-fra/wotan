package main

// Stage 2: how many factors? The test was built for five traits, but the
// data are asked, not told: the eigenvalues of the item correlations
// against those of random data (parallel analysis), Velicer's minimum
// average partial, and the fit of maximum-likelihood factor models with
// 1 to 8 factors. With almost 20 000 people every statistical criterion
// finds small factors beyond the five; what those extra factors are
// decides whether to keep them.

import st "../../wotan/stats"
import "core:fmt"
import "core:math/rand"

MAX_FACTORS :: 8
PA_ITERATIONS :: 100
SEED :: 2012 // the parallel analysis and the split halves use seeded random numbers

Model_Fit :: struct {
	k:                         int,
	statistic, dof:            f64,
	rmsea, rmsea_lo, rmsea_hi: f64,
	tli, cfi, bic:             f64,
}

Structure :: struct {
	pa:       st.Parallel_Result,
	mapt:     st.Map_Result,
	fits:     [MAX_FACTORS]Model_Fit,
	best_bic: int,
	// the seven-factor solution against the five-factor one
	extra:    [dynamic]Extra_Factor,
}

// a factor of the 7-factor solution without a counterpart among the five
Extra_Factor :: struct {
	best_match: f64, // its largest congruence with a five-factor factor
	top_items:  [5]int,
	loadings:   [5]f64,
}

how_many_factors :: proc(s: ^Survey) -> (res: Structure) {
	state := rand.create(SEED)
	context.random_generator = rand.default_random_generator(&state)
	res.pa, _ = st.parallel_analysis(s.items, {iterations = PA_ITERATIONS})
	res.mapt, _ = st.map_test(s.items)

	for k in 1 ..= MAX_FACTORS {
		fa, ok := st.factanal(s.items, k, {}, context.temp_allocator)
		if !ok {continue}
		res.fits[k - 1] = {
			k         = k,
			statistic = fa.statistic,
			dof       = fa.dof,
			rmsea     = fa.rmsea,
			rmsea_lo  = fa.rmsea_low,
			rmsea_hi  = fa.rmsea_high,
			tli       = fa.tli,
			cfi       = fa.cfi,
			bic       = fa.bic,
		}
		if res.fits[k - 1].bic < res.fits[res.best_bic].bic {res.best_bic = k - 1}
	}

	// what do the two factors beyond five look like?
	f5, _ := st.factanal(s.items, 5, {}, context.temp_allocator)
	f7, _ := st.factanal(s.items, 7, {}, context.temp_allocator)
	cg, _ := st.factor_congruence(f7.loadings, f5.loadings, N_ITEMS, context.temp_allocator)
	for i in 0 ..< 7 {
		best := 0.0
		for j in 0 ..< 5 {best = max(best, abs(cg[i * 5 + j]))}
		if best >= 0.9 {continue}
		e := Extra_Factor {
			best_match = best,
		}
		// the five items loading most strongly
		used: [N_ITEMS]bool
		for t in 0 ..< 5 {
			top := -1
			for j in 0 ..< N_ITEMS {
				if !used[j] &&
				   (top < 0 ||
						   abs(f7.loadings[j * 7 + i]) > abs(f7.loadings[top * 7 + i])) {top = j}
			}
			used[top] = true
			e.top_items[t], e.loadings[t] = top, f7.loadings[top * 7 + i]
		}
		append(&res.extra, e)
	}
	return
}

print_structure :: proc(r: ^Structure) {
	fmt.println("  eigenvalues of the item correlations against random data (parallel analysis):")
	fmt.println("    #   observed  random 95%   principal axis  random 95%")
	for j in 0 ..< 9 {
		fmt.printfln(
			"    %d   %7.3f   %7.3f      %7.3f        %7.3f",
			j + 1,
			r.pa.observed_pc[j],
			r.pa.pc_quantile[j],
			r.pa.observed_fa[j],
			r.pa.fa_quantile[j],
		)
	}
	fmt.printfln(
		"  factors to keep: parallel analysis %d (components), %d (principal axes); MAP %d (squared), %d (4th power)",
		r.pa.retain_pc,
		r.pa.retain_fa,
		r.mapt.retain,
		r.mapt.retain_fourth,
	)
	fmt.println("  maximum-likelihood factor models:")
	fmt.println("    k   chi-square    dof   RMSEA [90% CI]           TLI     CFI     BIC")
	for f in r.fits {
		fmt.printfln(
			"    %d   %10.0f   %4.0f   %.4f [%.4f, %.4f]   %.3f   %.3f   %9.0f",
			f.k,
			f.statistic,
			f.dof,
			f.rmsea,
			f.rmsea_lo,
			f.rmsea_hi,
			f.tli,
			f.cfi,
			f.bic,
		)
	}
	fmt.printfln("  BIC is lowest at k = %d, the largest model tried", r.fits[r.best_bic].k)
	fmt.println("  the factors of the 7-factor model that the 5-factor model does not have:")
	for e in r.extra {
		fmt.printf("    best congruence with the five %.2f; strongest items:", e.best_match)
		for j, t in e.top_items {fmt.printf(" %s %+.2f", item_name(j), e.loadings[t])}
		fmt.println()
	}
}
