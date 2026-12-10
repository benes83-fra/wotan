package main

// Stage 2: a trial that worked. Moertel's colon cancer trial randomised 929
// patients after surgery to observation, levamisole, or levamisole plus
// fluorouracil (5-FU).
//
// - Kaplan-Meier curves of survival and of freedom from recurrence per arm,
//   the share alive after 5 years
// - the log-rank test of the three arms, then each drug arm against
//   observation (Holm-adjusted)
// - Cox regression: hazard ratios, unadjusted and adjusted for the
//   tumour's prognostic factors; the test of proportional hazards
// - the restricted mean survival time: years of life gained in 5 years
// - subgroups: the effect of Lev + 5-FU by sex, age, nodes, ... with
//   interaction tests, and why a single significant one is not a finding
// - power: what the trial could detect, and how many events a new trial
//   would need

import st "../../wotan/stats"
import "core:fmt"
import "core:math"

Endpoint :: struct {
	name:      string,
	km:        [3]st.Km_Result,
	at5:       [3][3]f64, // S(5), interval
	events:    [3]int,
	logrank:   st.Logrank_Result, // three arms
	pair_p:    [2]f64, // each drug arm against observation
	pair_holm: [2]f64,
	cox:       st.Cox_Result, // two indicators: Lev, Lev + 5-FU
	adjusted:  st.Cox_Result, // the indicators plus nodes, extent, obstruction, differentiation
	zph:       st.Cox_Zph_Result, // of the adjusted model
	rmst:      st.Rmst_Result, // Lev + 5-FU against observation, 5 years
}

Subgroup :: struct {
	variable, level: string,
	n, events:       int,
	hr, lo, hi:      f64,
}

Interaction :: struct {
	variable:  string,
	statistic: f64,
	p, holm:   f64,
}

Colon_Trial :: struct {
	n:             [3]int,
	death, recur:  Endpoint,
	subgroups:     [dynamic]Subgroup,
	interactions:  [5]Interaction,
	// power, Lev + 5-FU against observation, deaths
	events_2arm:   int,
	patients_2arm: int,
	power_075:     f64, // power for a hazard ratio of 0.75 with the trial's deaths
	hr_80:         f64, // the hazard ratio detected with 80% power
	need_obs:      f64, // deaths needed for the observed hazard ratio with 90% power
	need_075:      f64, // deaths needed for 0.75 with 90% power
	share_dead:    f64, // share of the two arms' patients who died
}

colon_trial :: proc(c: ^Colon) -> (t: Colon_Trial) {
	for a in c.arm {t.n[a] += 1}
	t.death = endpoint(c, "death", c.death_years, c.died)
	t.recur = endpoint(c, "recurrence", c.recur_years, c.recurred)
	subgroups(c, &t)

	// power of the comparison Lev + 5-FU against observation, on survival
	n2 := 0
	for a, i in c.arm {
		if a == 1 {continue}
		n2 += 1
		if c.died[i] {t.events_2arm += 1}
	}
	t.patients_2arm = n2
	d := f64(t.events_2arm)
	t.share_dead = d / f64(n2)
	t.power_075 = st.power_logrank(0.75, d)
	t.hr_80, _ = st.solve_power_logrank(events = d, power = 0.8)
	t.need_obs, _ = st.solve_power_logrank(
		hazard_ratio = t.death.cox.hazard_ratios[1],
		power = 0.9,
	)
	t.need_075, _ = st.solve_power_logrank(hazard_ratio = 0.75, power = 0.9)
	return t
}

@(private = "file")
endpoint :: proc(c: ^Colon, name: string, years: []f64, ev: []bool) -> (e: Endpoint) {
	e.name = name
	n := c.n
	// curves per arm
	for a in 0 ..< 3 {
		ta, ea := split(years, ev, c.arm, a)
		e.km[a], _ = st.kaplan_meier(ta, ea)
		e.at5[a] = km_at(&e.km[a], 5)
		e.events[a] = e.km[a].events
	}
	e.logrank, _ = st.logrank_test(years, ev, c.arm)
	for a in 1 ..< 3 {
		ta, ea, ga := pair(years, ev, c.arm, a)
		lr, _ := st.logrank_test(ta, ea, ga, allocator = context.temp_allocator)
		e.pair_p[a - 1] = lr.p_value
	}
	holm, _ := st.p_adjust(e.pair_p[:], .Holm, context.temp_allocator)
	copy(e.pair_holm[:], holm)

	// Cox: the two drug arms against observation
	lev := make([]f64, n)
	lev5 := make([]f64, n)
	for a, i in c.arm {
		lev[i] = 1 if a == 1 else 0
		lev5[i] = 1 if a == 2 else 0
	}
	e.cox, _ = st.cox_ph(years, ev, {lev, lev5}, {"levamisole", "lev + 5-FU"})

	// adjusted for the tumour, on the patients with a known differentiation
	rows := make([dynamic]int, context.temp_allocator)
	for i in 0 ..< n {if !math.is_nan(c.differ[i]) {append(&rows, i)}}
	m := len(rows)
	cols := make([][]f64, 6)
	for &cl in cols {cl = make([]f64, m)}
	ty := make([]f64, m)
	te := make([]bool, m)
	for r, k in rows {
		ty[k], te[k] = years[r], ev[r]
		cols[0][k], cols[1][k] = lev[r], lev5[r]
		cols[2][k], cols[3][k], cols[4][k], cols[5][k] =
			c.nodes4[r], c.extent[r], c.obstruct[r], c.differ[r]
	}
	e.adjusted, _ = st.cox_ph(
		ty,
		te,
		cols,
		{"levamisole", "lev + 5-FU", "> 4 nodes", "extent", "obstruction", "differentiation"},
	)
	e.zph, _ = st.cox_zph(&e.adjusted)

	// restricted mean survival time up to 5 years: Lev + 5-FU against observation
	ta, ea, ga := pair(years, ev, c.arm, 2)
	e.rmst, _ = st.rmst_test(ta, ea, ga, tau = 5)
	return e
}

// the subjects of one arm
split :: proc(years: []f64, ev: []bool, arm: []int, a: int) -> (t: []f64, e: []bool) {
	tt := make([dynamic]f64)
	ee := make([dynamic]bool)
	for g, i in arm {
		if g != a {continue}
		append(&tt, years[i])
		append(&ee, ev[i])
	}
	return tt[:], ee[:]
}

// the subjects of arm a and of observation (arm 0)
@(private = "file")
pair :: proc(years: []f64, ev: []bool, arm: []int, a: int) -> (t: []f64, e: []bool, g: []int) {
	ta := context.temp_allocator
	tt := make([dynamic]f64, ta)
	ee := make([dynamic]bool, ta)
	gg := make([dynamic]int, ta)
	for x, i in arm {
		if x != 0 && x != a {continue}
		append(&tt, years[i])
		append(&ee, ev[i])
		append(&gg, x)
	}
	return tt[:], ee[:], gg[:]
}

// S(t) with its interval
km_at :: proc(km: ^st.Km_Result, t: f64) -> [3]f64 {
	r := -1
	for x, i in km.time {if x <= t {r = i}}
	if r < 0 {return {1, 1, 1}}
	return {km.survival[r], km.ci_low[r], km.ci_high[r]}
}

// The effect of Lev + 5-FU on survival within subgroups. Each variable
// splits the patients in two; the interaction test asks whether the
// hazard ratio differs between the two halves (likelihood ratio, 1 df).
@(private = "file")
subgroups :: proc(c: ^Colon, t: ^Colon_Trial) {
	ta := context.temp_allocator
	Var :: struct {
		name:   string,
		levels: [2]string,
		value:  []f64,
	}
	n := c.n
	old := make([]f64, n, ta)
	deep := make([]f64, n, ta)
	for i in 0 ..< n {
		old[i] = 1 if c.age[i] >= 60 else 0
		deep[i] = 1 if c.extent[i] >= 3 else 0
	}
	vars := [5]Var {
		{"sex", {"women", "men"}, c.male},
		{"age", {"under 60", "60 and over"}, old},
		{"lymph nodes", {"1 to 4", "more than 4"}, c.nodes4},
		{"tumour extent", {"submucosa, muscle", "serosa or beyond"}, deep},
		{"obstruction", {"no", "yes"}, c.obstruct},
	}
	t.subgroups = make([dynamic]Subgroup)
	pv: [5]f64
	for v, k in vars {
		// observation and Lev + 5-FU only
		yy := make([dynamic]f64, ta)
		ee := make([dynamic]bool, ta)
		tr := make([dynamic]f64, ta)
		xv := make([dynamic]f64, ta)
		for i in 0 ..< n {
			if c.arm[i] == 1 {continue}
			append(&yy, c.death_years[i])
			append(&ee, c.died[i])
			append(&tr, 1.0 if c.arm[i] == 2 else 0)
			append(&xv, v.value[i])
		}
		for lv in 0 ..< 2 {
			sy := make([dynamic]f64, ta)
			se := make([dynamic]bool, ta)
			sx := make([dynamic]f64, ta)
			events := 0
			for x, i in xv {
				if int(x) != lv {continue}
				append(&sy, yy[i])
				append(&se, ee[i])
				append(&sx, tr[i])
				if ee[i] {events += 1}
			}
			fit, _ := st.cox_ph(sy[:], se[:], {sx[:]}, {"lev + 5-FU"}, allocator = ta)
			append(
				&t.subgroups,
				Subgroup {
					variable = v.name,
					level = v.levels[lv],
					n = len(sy),
					events = events,
					hr = fit.hazard_ratios[0],
					lo = math.exp(fit.ci_low[0]),
					hi = math.exp(fit.ci_high[0]),
				},
			)
		}
		inter := make([]f64, len(tr), ta)
		for x, i in tr {inter[i] = x * xv[i]}
		m0, _ := st.cox_ph(yy[:], ee[:], {tr[:], xv[:]}, {"trt", "v"}, allocator = ta)
		m1, _ := st.cox_ph(
			yy[:],
			ee[:],
			{tr[:], xv[:], inter},
			{"trt", "v", "trt:v"},
			allocator = ta,
		)
		stat := 2 * (m1.log_likelihood - m0.log_likelihood)
		pv[k] = st.chi_squared_sf(st.Chi_Squared{1}, stat)
		t.interactions[k] = {
			variable  = v.name,
			statistic = stat,
			p         = pv[k],
		}
	}
	holm, _ := st.p_adjust(pv[:], .Holm, ta)
	for k in 0 ..< 5 {t.interactions[k].holm = holm[k]}
}

print_colon :: proc(c: ^Colon, t: ^Colon_Trial) {
	arms := ARMS
	fmt.printfln(
		"  %d patients: %d observation, %d levamisole, %d levamisole + 5-FU",
		c.n,
		t.n[0],
		t.n[1],
		t.n[2],
	)
	for e in ([2]^Endpoint{&t.recur, &t.death}) {
		label := "free of recurrence" if e.name == "recurrence" else "alive"
		fmt.printfln("  %s: %d events", e.name, e.events[0] + e.events[1] + e.events[2])
		for a in 0 ..< 3 {
			fmt.printfln(
				"    %-12s %3d events, %s after 5 years %.1f%% (%.1f to %.1f)",
				arms[a],
				e.events[a],
				label,
				100 * e.at5[a][0],
				100 * e.at5[a][1],
				100 * e.at5[a][2],
			)
		}
		fmt.printfln(
			"    log-rank, three arms: chi2 = %.2f, df = %.0f, p = %.2g",
			e.logrank.statistic,
			e.logrank.df,
			e.logrank.p_value,
		)
		for a in 1 ..< 3 {
			fmt.printfln(
				"    %-12s against observation: HR %.2f (%.2f to %.2f), log-rank p = %.2g, Holm %.2g",
				arms[a],
				e.cox.hazard_ratios[a - 1],
				math.exp(e.cox.ci_low[a - 1]),
				math.exp(e.cox.ci_high[a - 1]),
				e.pair_p[a - 1],
				e.pair_holm[a - 1],
			)
		}
		adj := &e.adjusted
		fmt.printfln(
			"    adjusted for nodes, extent, obstruction, differentiation (%d patients): Lev + 5-FU HR %.2f (%.2f to %.2f)",
			adj.n,
			adj.hazard_ratios[1],
			math.exp(adj.ci_low[1]),
			math.exp(adj.ci_high[1]),
		)
		fmt.print("      other factors:")
		for j in 2 ..< len(adj.names) {
			fmt.printf(
				" %s %.2f (p = %.2g)%s",
				adj.names[j],
				adj.hazard_ratios[j],
				adj.p_values[j],
				";" if j + 1 < len(adj.names) else "\n",
			)
		}
		fmt.print("    proportional hazards (cox.zph):")
		for x, j in e.zph.tests {
			fmt.printf(
				" %s p = %.2g%s",
				e.zph.names[j],
				x.p_value,
				";" if j + 1 < len(e.zph.tests) else "\n",
			)
		}
		r := &e.rmst
		fmt.printfln(
			"    mean years %s within 5: observation %.2f, Lev + 5-FU %.2f; gain %.2f years (%.2f to %.2f), p = %.2g",
			label,
			r.rmst[0],
			r.rmst[1],
			r.difference,
			r.difference_low,
			r.difference_high,
			r.difference_p,
		)
	}
	fmt.println("  subgroups (survival, Lev + 5-FU against observation):")
	k := 0
	for it in t.interactions {
		for _ in 0 ..< 2 {
			s := t.subgroups[k]
			fmt.printfln(
				"    %-14s %-18s %3d patients %3d deaths  HR %.2f (%.2f to %.2f)",
				s.variable,
				s.level,
				s.n,
				s.events,
				s.hr,
				s.lo,
				s.hi,
			)
			k += 1
		}
		fmt.printfln(
			"    %-14s interaction: chi2 = %.2f, p = %.3f, Holm over the five tests %.2f",
			"",
			it.statistic,
			it.p,
			it.holm,
		)
	}
	fmt.printfln(
		"  power: %d deaths among %d patients of the two arms; power for HR 0.75 was %.0f%%; HR %.2f detected with 80%% power",
		t.events_2arm,
		t.patients_2arm,
		100 * t.power_075,
		t.hr_80,
	)
	fmt.printfln(
		"  a new trial needs %.0f deaths for the observed HR %.2f with 90%% power, %.0f for HR 0.75 (about %.0f patients at this trial's death rate)",
		math.ceil(t.need_obs),
		t.death.cox.hazard_ratios[1],
		math.ceil(t.need_075),
		math.ceil(math.ceil(t.need_075) / t.share_dead),
	)
}
