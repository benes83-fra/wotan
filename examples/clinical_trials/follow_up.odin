package main

// Stage 5: the latest laboratory values. The trial patients came back for
// visits, and the laboratory values changed as the disease progressed. A
// Cox model on (start, stop] rows uses at every time the values of the
// patient's latest visit: one row per interval between visits, the last
// one ending at death or the end of follow-up.
//
// The same five predictors as the Mayo model, once with the values at
// entry and once with the latest values, on the same 312 patients.

import st "../../wotan/stats"
import "core:fmt"
import "core:math"

Follow_Up :: struct {
	rows:          int,
	patients:      int,
	visits:        int,
	baseline:      st.Cox_Result,
	current:       st.Cox_Result,
	zph:           st.Cox_Zph_Result,
	median_visits: f64,
}

follow_up :: proc(v: ^Visits) -> (f: Follow_Up) {
	ta := context.temp_allocator
	start := make([dynamic]f64)
	stop := make([dynamic]f64)
	event := make([dynamic]bool)
	x := make([][dynamic]f64, 5)
	for &c in x {c = make([dynamic]f64)}
	id := make([dynamic]int)
	// values at entry, one row per patient
	b_years := make([dynamic]f64, ta)
	b_died := make([dynamic]bool, ta)
	bx := make([][dynamic]f64, 5, ta)
	for &c in bx {c = make([dynamic]f64, ta)}
	counts := make([dynamic]f64, ta)

	i := 0
	for i < v.n {
		j := i // visits of one patient: [i, j)
		for j < v.n && v.id[j] == v.id[i] {j += 1}
		append(&counts, f64(j - i))
		for k in i ..< j {
			a := v.day[k]
			b := v.day[k + 1] if k + 1 < j else v.futime[k]
			// a visit on the last day of follow-up gives no interval
			if !(b > a) {continue}
			append(&start, a)
			append(&stop, b)
			append(&event, k + 1 == j && v.died[k])
			append(&id, v.id[k])
			vals := values(v, k)
			for c in 0 ..< 5 {append(&x[c], vals[c])}
		}
		append(&b_years, v.futime[i])
		append(&b_died, v.died[i])
		vals := values(v, i)
		for c in 0 ..< 5 {append(&bx[c], vals[c])}
		f.patients += 1
		i = j
	}
	f.rows, f.visits = len(start), v.n
	f.median_visits, _ = st.median(counts[:])
	xs := make([][]f64, 5, ta)
	bxs := make([][]f64, 5, ta)
	for c in 0 ..< 5 {xs[c], bxs[c] = x[c][:], bx[c][:]}
	f.baseline, _ = st.cox_ph(b_years[:], b_died[:], bxs, MAYO_NAMES)
	f.current, _ = st.cox_ph(stop[:], event[:], xs, MAYO_NAMES, {entry = start[:]})
	f.zph, _ = st.cox_zph(&f.current)
	return f
}

// the predictors at visit k: age at entry, edema, log bilirubin, log
// albumin, log prothrombin time
@(private = "file")
values :: proc(v: ^Visits, k: int) -> [5]f64 {
	return {v.age[k], v.edema[k], math.ln(v.bili[k]), math.ln(v.albumin[k]), math.ln(v.protime[k])}
}

print_follow_up :: proc(f: ^Follow_Up) {
	fmt.printfln(
		"  %d visits of %d patients (median %.0f per patient) give %d (start, stop] rows",
		f.visits,
		f.patients,
		f.median_visits,
		f.rows,
	)
	fmt.println("                       values at entry          latest values")
	for j in 0 ..< len(f.current.names) {
		b, c := &f.baseline, &f.current
		fmt.printfln(
			"    %-16s HR %6.2f (%.2f to %5.2f)   HR %6.2f (%.2f to %5.2f)",
			c.names[j],
			b.hazard_ratios[j],
			math.exp(b.ci_low[j]),
			math.exp(b.ci_high[j]),
			c.hazard_ratios[j],
			math.exp(c.ci_low[j]),
			math.exp(c.ci_high[j]),
		)
	}
	fmt.printfln(
		"    doubling of bilirubin: hazard x %.2f at entry, x %.2f with the latest value",
		math.pow(2, f.baseline.params[2]),
		math.pow(2, f.current.params[2]),
	)
	fmt.printfln(
		"    LR chi2 on 5 df: %.1f at entry, %.1f with the latest values; concordance %.3f and %.3f",
		f.baseline.lr_test.statistic,
		f.current.lr_test.statistic,
		f.baseline.concordance,
		f.current.concordance,
	)
	g := len(f.zph.tests) - 1
	fmt.printfln(
		"    proportional hazards, latest values: global p = %.3f",
		f.zph.tests[g].p_value,
	)
}
