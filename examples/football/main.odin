package main

// End-to-end example: twenty Bundesliga seasons, analysed the Bayesian way.
//
//     odin run examples/football -o:speed      (from the repository root)
//
// 1. data       every match 2005/06 to 2024/25, with bookmaker odds  (data.odin)
// 2. home       the home advantage by season, its random-effects model,
//               and the ghost games of 2020/21 against it            (home.odin)
// 3. strength   a hierarchical Poisson model of every team's attack and
//               defence, written as a log density and sampled by NUTS (strength.odin)
// 4. compare    which parts of the model predict best: PSIS-LOO       (compare.odin)
// 5. predict    the second half of 2023/24 from the first: the table,
//               and the model against the bookmakers                  (predict.odin)
// 6. report     charts and an HTML table                              (report.odin)
//
// Without a network connection the program stops at step 1: it never makes
// up data. The simulations use a fixed seed, so every run prints the same
// numbers.

import stats "../../wotan/stats"
import "core:fmt"
import "core:math"
import "core:math/rand"
import vmem "core:mem/virtual"
import "core:os"
import "core:time"

SEASON :: 2023 // 2023/24, the season of Leverkusen's unbeaten title

main :: proc() {
	arena: vmem.Arena
	_ = vmem.arena_init_growing(&arena)
	defer vmem.arena_destroy(&arena)
	context.allocator = vmem.arena_allocator(&arena)
	state := rand.create(1963) // the Bundesliga's first season
	context.random_generator = rand.default_random_generator(&state)
	run_start := time.tick_now()

	fmt.println("1. Data")
	d, ok := load_data()
	if !ok {os.exit(1)}
	with_odds := 0
	for m in d.matches {if m.odds[0] > 0 {with_odds += 1}}
	fmt.printfln(
		"  %d matches in %d seasons (%d with bookmaker odds)",
		len(d.matches),
		LAST_SEASON - FIRST_SEASON + 1,
		with_odds,
	)

	fmt.println("2. The home advantage")
	h := home_advantage(&d)
	print_home(&h)
	free_all(context.temp_allocator)

	fmt.printfln("3. Team strengths, %s", season_label(SEASON))
	season := season_matches(&d, SEASON)
	st := fit_strength(season)
	print_strength(&st)
	free_all(context.temp_allocator)

	fmt.println("4. Model comparison by PSIS-LOO")
	cmp := compare_models(season, &st)
	print_compare(&cmp)
	free_all(context.temp_allocator)

	fmt.println("5. The second half predicted from the first")
	fc := forecast(season)
	print_forecast(&fc)
	free_all(context.temp_allocator)

	fmt.println("6. Report")
	write_report(&h, &st, &fc)
	fmt.printfln(
		"  written to %s: football_home.png, football_strength.png, football_forecast.png, forecast.html",
		OUT_DIR,
	)
	fmt.printfln("done in %.1f s", time.duration_seconds(time.tick_since(run_start)))
}

print_home :: proc(h: ^Home) {
	fmt.println("  period                          matches  home goals  away goals  ratio [95%]")
	row :: proc(p: Period) {
		fmt.printfln(
			"  %-30s %7d %11d %11d  %.2f [%.2f, %.2f]",
			p.label,
			p.matches,
			p.home_goals,
			p.away_goals,
			math.exp(p.y),
			math.exp(p.y - 1.96 * p.se),
			math.exp(p.y + 1.96 * p.se),
		)
	}
	for p in h.periods {row(p)}
	row(h.ghost)
	m := &h.meta
	fmt.printfln(
		"  seasons with fans (%d): home/away goals %.3f [%.3f, %.3f]; season-to-season sd τ %.3f [%.3f, %.3f]",
		m.k,
		math.exp(m.mu.median),
		math.exp(m.mu.lower),
		math.exp(m.mu.upper),
		m.tau.median,
		m.tau.lower,
		m.tau.upper,
	)
	fmt.printfln(
		"  a new season with fans: %.3f [%.3f, %.3f]; Bayes factor for variation between seasons %.2g",
		math.exp(m.prediction.median),
		math.exp(m.prediction.lower),
		math.exp(m.prediction.upper),
		math.exp(m.log_bf_tau),
	)
	fmt.printfln(
		"  ghost games: home share of the goals %.3f (usual %.3f); P(a season with fans that low) %.2g",
		h.share_ghost,
		h.share_usual,
		h.p_new_season,
	)
	fmt.printfln(
		"  Bayes factors: ghost games, some home advantage against none %.2f; smaller than usual against usual %.3g; seasons with fans, some against none 10^%.0f",
		math.exp(h.log_bf_none),
		math.exp(h.log_bf_usual),
		h.log_bf_fans / math.LN10,
	)
	fmt.printfln(
		"  with priors scaled to the plausible effects: some against none %.2f; smaller than usual against usual %.2f",
		math.exp(h.log_bf_none_scaled),
		math.exp(h.log_bf_usual_scaled),
	)
	fmt.printfln(
		"  home wins: with fans %.3f, ghost games %.3f; P(fewer home wins without fans) %.4f",
		stats.beta_mean(h.win_fans),
		stats.beta_mean(h.win_ghost),
		h.p_fewer_wins,
	)
}

print_strength :: proc(s: ^Strength) {
	fmt.printfln(
		"  NUTS, 4 x 1000 draws of %d parameters in %.2f s: max R-hat %.3f, min bulk ESS %.0f, %d divergences",
		s.fit.dim,
		s.seconds,
		s.max_rhat,
		s.min_ess,
		s.divergences,
	)
	fmt.printfln(
		"  goals of an average away team %.2f [%.2f, %.2f]; home factor %.2f [%.2f, %.2f]",
		s.goals_avg[0],
		s.goals_avg[1],
		s.goals_avg[2],
		s.home_factor[0],
		s.home_factor[1],
		s.home_factor[2],
	)
	fmt.printfln(
		"  spread of the teams (log scale): attack τ %.2f [%.2f, %.2f], defence τ %.2f [%.2f, %.2f]",
		s.tau_attack[0],
		s.tau_attack[1],
		s.tau_attack[2],
		s.tau_defence[0],
		s.tau_defence[1],
		s.tau_defence[2],
	)
	fmt.println("  team                 attack [90%]          conceding [90%]")
	for t in s.teams {
		fmt.printfln(
			"  %-18s %.2f [%.2f, %.2f]   %.2f [%.2f, %.2f]",
			t.name,
			t.attack,
			t.attack_lo,
			t.attack_hi,
			t.defence,
			t.defence_lo,
			t.defence_hi,
		)
	}
}

print_compare :: proc(c: ^Compare) {
	for m, k in c.models {
		fmt.printfln(
			"  %-36s elpd %8.1f (se %.1f), p_loo %5.1f, k̂ > %.2f: %d%s",
			m.label,
			m.loo.elpd,
			m.loo.se,
			m.loo.p,
			m.loo.k_threshold,
			m.loo.n_flagged,
			"" if k == 0 else fmt.tprintf(";  difference %.1f ± %.1f", m.diff, m.se),
		)
	}
}

print_forecast :: proc(f: ^Forecast) {
	s := &f.strength
	fmt.printfln(
		"  fitted to the first round, %d matches: max R-hat %.3f, %d divergences",
		f.half,
		s.max_rhat,
		s.divergences,
	)
	fmt.println(
		"  team               half  predicted [90%]   final place  P(title)  P(top 4)  P(relegation)",
	)
	for t in f.teams {
		fmt.printfln(
			"  %-18s %4d  %5.1f [%3.0f, %3.0f]  %3d %5d  %8.3f  %8.3f  %8.3f",
			t.name,
			t.points_half,
			t.points_mean,
			t.points_lo,
			t.points_hi,
			t.points_final,
			t.place_final,
			t.p_title,
			t.p_top4,
			t.p_relegation,
		)
	}
	fmt.printfln(
		"  second half, %d matches: log score model %.4f, bookmakers %.4f, first-half frequencies %.4f; Brier model %.4f, bookmakers %.4f",
		f.n_scored,
		f.log_score_model,
		f.log_score_books,
		f.log_score_base,
		f.brier_model,
		f.brier_books,
	)
}
