package main

// Stage 4: reliability and scale scores. The reverse-keyed statements found
// in stage 3 are reversed (6 - answer), then each trait's ten statements
// form a scale, scored as their mean (1..5). How consistently do the ten
// measure one thing? Cronbach's alpha with Feldt's interval, McDonald's
// omega from a one-factor model, and the statement that fits its scale
// worst (the lowest correlation with the other nine).

import st "../../wotan/stats"
import "core:fmt"

Scale :: struct {
	alpha, alpha_lo, alpha_hi: f64,
	omega_total, omega_h:      f64,
	weakest:                   int, // statement index
	weakest_r:                 f64, // its correlation with the rest of the scale
	alpha_without:             f64, // alpha without it
	mean, sd:                  f64,
}

Scores :: struct {
	scales: [5]Scale,
	score:  [][5]f64, // per person, the five scale scores
}

score_scales :: proc(s: ^Survey, f: ^Factors) -> (res: Scores) {
	ta := context.temp_allocator
	keyed := make([][]f64, s.n, ta)
	for row, i in s.items {
		k := make([]f64, N_ITEMS, ta)
		for v, j in row {k[j] = 6 - v if f.reversed[j] else v}
		keyed[i] = k
	}
	res.score = make([][5]f64, s.n)
	for t in 0 ..< 5 {
		scale := make([][]f64, s.n, ta)
		for row, i in keyed {
			scale[i] = row[t * 10:][:10]
			m := 0.0
			for v in scale[i] {m += v}
			res.score[i][t] = m / 10
		}
		al, _ := st.cronbach_alpha(scale, 0.95, ta)
		om, _ := st.mcdonald_omega(scale, 1, ta)
		sc := Scale {
			alpha         = al.raw_alpha,
			alpha_lo      = al.feldt_low,
			alpha_hi      = al.feldt_high,
			omega_total   = om.omega_total,
			omega_h       = om.omega_h,
			mean          = al.mean,
			sd            = al.sd,
			weakest       = t * 10,
			weakest_r     = al.items[0].r_drop,
			alpha_without = al.drop[0].raw_alpha,
		}
		for it, j in al.items {
			if it.r_drop < sc.weakest_r {
				sc.weakest, sc.weakest_r, sc.alpha_without =
					t * 10 + j, it.r_drop, al.drop[j].raw_alpha
			}
		}
		res.scales[t] = sc
	}
	return
}

print_scales :: proc(r: ^Scores) {
	traits := TRAITS
	fmt.println(
		"    scale              mean   sd    alpha [95% Feldt]     omega_t  omega_h  weakest statement (r with the rest; alpha without it)",
	)
	for sc, t in r.scales {
		fmt.printfln(
			"    %-17s  %.2f  %.2f  %.3f [%.3f, %.3f]   %.3f    %.3f    %s \"%s\" (%.2f; %.3f)",
			traits[t],
			sc.mean,
			sc.sd,
			sc.alpha,
			sc.alpha_lo,
			sc.alpha_hi,
			sc.omega_total,
			sc.omega_h,
			item_name(sc.weakest),
			ITEM_TEXT[sc.weakest],
			sc.weakest_r,
			sc.alpha_without,
		)
	}
}
