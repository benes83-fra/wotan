package main

// Stage 3: a trial that did not work. The Mayo Clinic randomised 312
// patients with primary biliary cholangitis (PBC), a slowly progressing
// liver disease, to D-penicillamine or placebo.
//
// - Kaplan-Meier curves, the log-rank test and the hazard ratio: no effect
// - what "no effect" means: the confidence interval of the hazard ratio,
//   the difference in restricted mean survival over 10 years, and the
//   effects the trial was large enough to detect
// - competing risks: some patients received a liver transplant, which ends
//   the observation of their natural course. The cumulative incidence of
//   death and of transplant, and Gray's test per arm

import st "../../wotan/stats"
import "core:fmt"
import "core:math"

Pbc_Trial :: struct {
	n:           [2]int, // placebo, D-penicillamine
	deaths:      [2]int,
	tx:          [2]int,
	km:          [2]st.Km_Result,
	at10:        [2][3]f64,
	logrank:     st.Logrank_Result,
	cox:         st.Cox_Result,
	rmst:        st.Rmst_Result, // 10 years, D-penicillamine against placebo
	hr_80:       f64, // the hazard ratio the trial detects with 80% power
	power_075:   f64,
	need_075:    f64, // deaths needed for HR 0.75 with 80% power
	cif:         st.Cif_Result, // causes 1 death, 2 transplant; groups 0 placebo, 1 D-penicillamine
	cif10:       [2][2]f64, // [cause][arm] at 10 years
	naive10:     f64, // 1 - Kaplan-Meier of death, transplants censored, at 10 years (both arms)
	cif_death10: f64, // the cumulative incidence of death at 10 years, both arms
}

pbc_trial :: proc(p: ^Pbc) -> (t: Pbc_Trial) {
	ta := context.temp_allocator
	m := p.n_trial
	years := make([]f64, m)
	died := make([]bool, m)
	cause := make([]int, m)
	arm := make([]int, m)
	k := 0
	for i in 0 ..< p.n {
		if !p.trial[i] {continue}
		years[k], died[k], cause[k], arm[k] = p.years[i], p.cause[i] == 1, p.cause[i], p.dpen[i]
		t.n[arm[k]] += 1
		if p.cause[i] == 1 {t.deaths[arm[k]] += 1}
		if p.cause[i] == 2 {t.tx[arm[k]] += 1}
		k += 1
	}
	for a in 0 ..< 2 {
		ty, te := split(years, died, arm, a)
		t.km[a], _ = st.kaplan_meier(ty, te)
		t.at10[a] = km_at(&t.km[a], 10)
	}
	t.logrank, _ = st.logrank_test(years, died, arm)
	dpen := make([]f64, m)
	for a, i in arm {dpen[i] = f64(a)}
	t.cox, _ = st.cox_ph(years, died, {dpen}, {"D-penicillamine"})
	t.rmst, _ = st.rmst_test(years, died, arm, tau = 10)

	d := f64(t.deaths[0] + t.deaths[1])
	t.hr_80, _ = st.solve_power_logrank(events = d, power = 0.8)
	t.power_075 = st.power_logrank(0.75, d)
	t.need_075, _ = st.solve_power_logrank(hazard_ratio = 0.75, power = 0.8)

	// competing risks
	t.cif, _ = st.cumulative_incidence(years, cause, {group = arm})
	for &c in t.cif.curves {
		f, _ := st.cif_at(&c, 10)
		t.cif10[c.cause - 1][c.group] = f
	}
	all, _ := st.cumulative_incidence(years, cause, allocator = ta)
	for &c in all.curves {if c.cause == 1 {t.cif_death10, _ = st.cif_at(&c, 10)}}
	km_all, _ := st.kaplan_meier(years, died, allocator = ta)
	t.naive10 = 1 - st.km_survival_at(&km_all, 10)
	return t
}

print_pbc_trial :: proc(t: ^Pbc_Trial) {
	names := [2]string{"placebo", "D-penicillamine"}
	fmt.printfln(
		"  %d patients: %d placebo, %d D-penicillamine; %d deaths, %d transplants",
		t.n[0] + t.n[1],
		t.n[0],
		t.n[1],
		t.deaths[0] + t.deaths[1],
		t.tx[0] + t.tx[1],
	)
	for a in 0 ..< 2 {
		fmt.printfln(
			"    %-16s %3d deaths, median survival %.1f years, alive after 10 years %.1f%% (%.1f to %.1f)",
			names[a],
			t.deaths[a],
			t.km[a].median,
			100 * t.at10[a][0],
			100 * t.at10[a][1],
			100 * t.at10[a][2],
		)
	}
	fmt.printfln(
		"  log-rank: chi2 = %.3f, p = %.2f; hazard ratio D-penicillamine/placebo %.2f (%.2f to %.2f)",
		t.logrank.statistic,
		t.logrank.p_value,
		t.cox.hazard_ratios[0],
		math.exp(t.cox.ci_low[0]),
		math.exp(t.cox.ci_high[0]),
	)
	r := &t.rmst
	fmt.printfln(
		"  mean years alive within 10: placebo %.2f, D-penicillamine %.2f; difference %.2f (%.2f to %.2f), p = %.2f",
		r.rmst[0],
		r.rmst[1],
		r.difference,
		r.difference_low,
		r.difference_high,
		r.difference_p,
	)
	fmt.printfln(
		"  with %d deaths the trial detected HR %.2f (or %.2f) with 80%% power; for HR 0.75 its power was %.0f%%, and %.0f deaths would be needed",
		t.deaths[0] + t.deaths[1],
		t.hr_80,
		1 / t.hr_80,
		100 * t.power_075,
		math.ceil(t.need_075),
	)
	fmt.println("  competing risks, cumulative incidence after 10 years:")
	for a in 0 ..< 2 {
		fmt.printfln(
			"    %-16s death %.1f%%, transplant %.1f%%",
			names[a],
			100 * t.cif10[0][a],
			100 * t.cif10[1][a],
		)
	}
	for x in t.cif.tests {
		fmt.printfln(
			"    Gray's test, %s: chi2 = %.3f, p = %.2f",
			"death" if x.cause == 1 else "transplant",
			x.statistic,
			x.p_value,
		)
	}
	fmt.printfln(
		"    both arms: death by 10 years %.1f%%; 1 - Kaplan-Meier with transplants censored says %.1f%%",
		100 * t.cif_death10,
		100 * t.naive10,
	)
}
