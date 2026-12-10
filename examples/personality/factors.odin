package main

// Stage 3: the five factors. A maximum-likelihood factor analysis with five
// factors, varimax-rotated:
// - which trait each factor is: the one whose ten statements load on it
// - whether every statement loads most on its own trait's factor
// - the reverse-keyed statements ("I don't talk a lot" for Extraversion):
//   read off the signs of the loadings, not taken from a key
// - how the traits correlate when the factors may correlate (promax)
// - whether the structure replicates: two random halves of the sample,
//   analysed separately, compared by Tucker's congruence
// - an independent route: clustering the 50 statements by their
//   correlations alone (average linkage on 1 - |r|)

import st "../../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"

Factors :: struct {
	loadings:    []f64, // 50 x 5, varimax, columns in trait order E N A C O
	uniqueness:  []f64,
	misplaced:   [dynamic]int, // statements loading more on another trait's factor
	reversed:    [N_ITEMS]bool, // loading negatively on their own trait's factor
	phi:         [25]f64, // promax factor correlations, trait order
	half_phi:    [5]f64, // congruence of each factor between the two halves
	cluster_hit: int, // statements the clustering puts with their own trait
	cluster_of:  []int, // per statement, the cluster (numbered by trait majority)
}

five_factors :: proc(s: ^Survey) -> (res: Factors) {
	ta := context.temp_allocator
	fa, _ := st.factanal(s.items, 5)
	vm := fa.loadings
	// factor order: by the trait whose statements have most of the factor's
	// squared loadings
	col := factor_order(vm, 5)
	res.loadings = make([]f64, N_ITEMS * 5)
	for j in 0 ..< N_ITEMS {for t in 0 ..< 5 {res.loadings[j * 5 + t] = vm[j * 5 + col[t]]}}
	res.uniqueness = fa.uniquenesses
	// the sign of each factor: positive for most of its own statements, so
	// Neuroticism means being anxious rather than calm
	for t in 0 ..< 5 {
		pos := 0
		for j in t * 10 ..< t * 10 + 10 {if res.loadings[j * 5 + t] > 0 {pos += 1}}
		if pos < 5 {for j in 0 ..< N_ITEMS {res.loadings[j * 5 + t] = -res.loadings[j * 5 + t]}}
	}
	for j in 0 ..< N_ITEMS {
		own := j / 10
		best := 0
		for t in 1 ..< 5 {if abs(res.loadings[j * 5 + t]) > abs(res.loadings[j * 5 + best]) {best = t}}
		if best != own {append(&res.misplaced, j)}
		res.reversed[j] = res.loadings[j * 5 + own] < 0
	}

	// promax: correlated factors
	pr, _ := st.factanal(s.items, 5, {rotation = {method = .Promax}}, ta)
	pcol := factor_order(pr.loadings, 5)
	psign: [5]f64
	for t in 0 ..< 5 {
		sum := 0.0
		for j in t * 10 ..< t * 10 + 10 {
			v := pr.loadings[j * 5 + pcol[t]]
			sum += v if !res.reversed[j] else -v
		}
		psign[t] = 1 if sum >= 0 else -1
	}
	for a in 0 ..< 5 {for b in 0 ..< 5 {res.phi[a * 5 + b] = psign[a] * psign[b] * pr.phi[pcol[a] * 5 + pcol[b]]}}

	// split halves
	state := rand.create(SEED + 1)
	context.random_generator = rand.default_random_generator(&state)
	idx := make([]int, s.n, ta)
	for i in 0 ..< s.n {idx[i] = i}
	rand.shuffle(idx)
	half := s.n / 2
	h1 := make([][]f64, half, ta)
	h2 := make([][]f64, s.n - half, ta)
	for i in 0 ..< half {h1[i] = s.items[idx[i]]}
	for i in half ..< s.n {h2[i - half] = s.items[idx[i]]}
	fa1, _ := st.factanal(h1, 5, {}, ta)
	fa2, _ := st.factanal(h2, 5, {}, ta)
	c1, c2 := factor_order(fa1.loadings, 5), factor_order(fa2.loadings, 5)
	cg, _ := st.factor_congruence(fa1.loadings, fa2.loadings, N_ITEMS, ta)
	for t in 0 ..< 5 {res.half_phi[t] = abs(cg[c1[t] * 5 + c2[t]])}

	// clustering the statements: distance 1 - |r|, average linkage, 5 clusters
	r := item_correlations(s.items)
	d := make([]f64, N_ITEMS * (N_ITEMS - 1) / 2, ta)
	k := 0
	for i in 0 ..< N_ITEMS {
		for j in i + 1 ..< N_ITEMS {
			d[k] = 1 - abs(r[i * N_ITEMS + j])
			k += 1
		}
	}
	hc, _ := st.hclust(d, .Average, nil, ta)
	groups, _ := st.cutree(&hc, 5, ta)
	// name each cluster after the trait most of its statements belong to
	label: [5]int
	for c in 0 ..< 5 {
		counts: [5]int
		for j in 0 ..< N_ITEMS {if groups[j] == c {counts[j / 10] += 1}}
		best := 0
		for t in 1 ..< 5 {if counts[t] > counts[best] {best = t}}
		label[c] = best
	}
	res.cluster_of = make([]int, N_ITEMS)
	for j in 0 ..< N_ITEMS {
		res.cluster_of[j] = label[groups[j]]
		if label[groups[j]] == j / 10 {res.cluster_hit += 1}
	}
	return
}

// for each trait (E N A C O), the factor (column of the p x k loadings)
// that its ten statements load on most, by squared loadings; assigned
// greedily, strongest pair first
factor_order :: proc(load: []f64, k: int) -> (col: [5]int) {
	ss: [5][8]f64
	for t in 0 ..< 5 {
		for j in t * 10 ..< t * 10 + 10 {for f in 0 ..< k {ss[t][f] += load[j * k + f] * load[j * k + f]}}
	}
	used_t: [5]bool
	used_f: [8]bool
	for _ in 0 ..< 5 {
		bt, bf, bv := -1, -1, -1.0
		for t in 0 ..< 5 {
			if used_t[t] {continue}
			for f in 0 ..< k {if !used_f[f] && ss[t][f] > bv {bt, bf, bv = t, f, ss[t][f]}}
		}
		col[bt] = bf
		used_t[bt], used_f[bf] = true, true
	}
	return
}

// the 50 x 50 correlation matrix of the answers
item_correlations :: proc(x: [][]f64) -> []f64 {
	n := f64(len(x))
	p := N_ITEMS
	m := make([]f64, p, context.temp_allocator)
	for row in x {for j in 0 ..< p {m[j] += row[j] / n}}
	c := make([]f64, p * p, context.temp_allocator)
	for row in x {
		for i in 0 ..< p {
			di := row[i] - m[i]
			for j in i ..< p {c[i * p + j] += di * (row[j] - m[j])}
		}
	}
	r := make([]f64, p * p, context.temp_allocator)
	for i in 0 ..< p {
		for j in i ..< p {
			v := c[i * p + j] / math.sqrt(c[i * p + i] * c[j * p + j])
			r[i * p + j], r[j * p + i] = v, v
		}
	}
	return r
}

print_factors :: proc(f: ^Factors) {
	traits := TRAITS
	fmt.println("  varimax loadings, factors named after the trait whose statements load on them:")
	fmt.println(
		"    statement                                                   E      N      A      C      O",
	)
	for j in 0 ..< N_ITEMS {
		if j % 10 != 0 && j % 10 != 1 && j % 10 != 2 {continue} 	// three per trait here; all in the report
		fmt.printf("    %-3s %-55s", item_name(j), ITEM_TEXT[j])
		for t in 0 ..< 5 {fmt.printf(" %+.2f", f.loadings[j * 5 + t])}
		fmt.println()
	}
	fmt.printf("  statements loading most on another trait's factor (%d):", len(f.misplaced))
	for j in f.misplaced {
		best := 0
		for t in 1 ..< 5 {if abs(f.loadings[j * 5 + t]) > abs(f.loadings[j * 5 + best]) {best = t}}
		fmt.printf(
			" %s (%s %+.2f, own %+.2f)",
			item_name(j),
			traits[best][:1],
			f.loadings[j * 5 + best],
			f.loadings[j * 5 + j / 10],
		)
	}
	fmt.println()
	nrev := 0
	for r in f.reversed {if r {nrev += 1}}
	fmt.printf("  reverse-keyed by the sign of their loading (%d):", nrev)
	for r, j in f.reversed {if r {fmt.printf(" %s", item_name(j))}}
	fmt.println()
	fmt.println("  promax factor correlations:")
	fmt.println("          E      N      A      C      O")
	for a in 0 ..< 5 {
		fmt.printf("    %s", traits[a][:1])
		for b in 0 ..< 5 {fmt.printf("  %+.2f", f.phi[a * 5 + b])}
		fmt.println()
	}
	fmt.printf("  two random halves, congruence factor by factor:")
	for t in 0 ..< 5 {fmt.printf(" %s %.3f", traits[t][:1], f.half_phi[t])}
	fmt.println()
	fmt.printfln(
		"  clustering the statements by correlation alone (average linkage, 1 - |r|, 5 clusters): %d of 50 with their own trait",
		f.cluster_hit,
	)
}
