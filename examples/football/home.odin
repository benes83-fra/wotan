package main

// Stage 2: the home advantage, season by season, and the natural
// experiment of the ghost games.
//
// From 16 May 2020, when the Bundesliga resumed after its COVID break, to
// the end of the 2020/21 season, the matches were played without
// spectators (a few in September and October 2020 before small crowds).
// In 2021/22 the crowds came back under changing limits. Every other
// season had full stadiums.
//
// The home advantage of a period is the ratio of the goals scored by the
// home teams to those of the away teams, on the log scale: y = ln(H / A).
// Given the total, the home goals are binomial, so y is the log odds of a
// goal being scored by the home team, with standard error √(1/H + 1/A).
//
// - bayes_meta pools the seasons with fans in a random-effects model: the
//   typical home advantage μ, its variation from season to season τ, and
//   the range expected for a new season with fans.
// - The ghost games are then compared with that expectation, and
//   proportion_bf weighs "no home advantage" and "the usual home
//   advantage" against the alternatives.
// - Home wins: the conjugate beta posteriors of the home-win rate with and
//   without fans.

import by "../../wotan/bayes"
import st "../../wotan/stats"
import "core:fmt"
import "core:math"

GHOST_START :: 20200516
GHOST_END :: 20210630

Period :: struct {
	label:                       string,
	fans:                        bool, // part of the meta-analysis
	ghost:                       bool,
	matches:                     int,
	home_goals, away_goals:      int,
	home_wins, draws, away_wins: int,
	y, se:                       f64, // ln(H / A) and its standard error
}

Home :: struct {
	periods:             []Period,
	meta:                by.Bayes_Meta,
	ghost:               Period,
	// the ghost games against the seasons with fans
	p_new_season:        f64, // P(a new season with fans shows a home advantage as small as the ghost games')
	share_ghost:         f64, // the home teams' share of the goals
	share_usual:         f64, // the share implied by μ
	log_bf_none:         f64, // ghost games: log BF of "some home advantage" against "none" (share 1/2)
	log_bf_usual:        f64, // ghost games: log BF of "a smaller advantage" against "the usual one"
	log_bf_fans:         f64, // the seasons with fans: log BF of "some home advantage" against "none"
	// the same two ghost-game Bayes factors with priors scaled to the
	// effects that are plausible here: the usual advantage is 0.25 on the
	// log-odds scale, so r = 0.25 for "some against none" and r = 0.1 for
	// a reduction
	log_bf_none_scaled:  f64,
	log_bf_usual_scaled: f64,
	win_fans:            st.Beta, // posterior of the home-win rate (uniform prior)
	win_ghost:           st.Beta,
	p_fewer_wins:        f64, // P(home-win rate of the ghost games < with fans)
}

home_advantage :: proc(d: ^Data) -> (h: Home) {
	periods := make([dynamic]Period)
	add :: proc(p: ^Period, m: Match) {
		p.matches += 1
		p.home_goals += m.hg
		p.away_goals += m.ag
		switch {
		case m.hg > m.ag:
			p.home_wins += 1
		case m.hg == m.ag:
			p.draws += 1
		case:
			p.away_wins += 1
		}
	}
	ghost := Period {
		label = "ghost games 05/2020-05/2021",
		ghost = true,
	}
	fans_all := Period {
		label = "all seasons with fans",
	}
	for s in FIRST_SEASON ..= LAST_SEASON {
		p := Period {
			label = season_label(s),
			fans  = s != 2020 && s != 2021,
		}
		if s == 2019 {p.label = "2019/20 before the break"}
		if s == 2021 {p.label = "2021/22 (crowd limits)"}
		for m in season_matches(d, s) {
			if m.date >= GHOST_START && m.date <= GHOST_END {
				add(&ghost, m)
			} else {
				add(&p, m)
				if p.fans {add(&fans_all, m)}
			}
		}
		if p.matches > 0 {append(&periods, p)}
	}
	finish :: proc(p: ^Period) {
		p.y = math.ln(f64(p.home_goals) / f64(p.away_goals))
		p.se = math.sqrt(1 / f64(p.home_goals) + 1 / f64(p.away_goals))
	}
	for &p in periods {finish(&p)}
	finish(&ghost)
	finish(&fans_all)
	h.periods = periods[:]
	h.ghost = ghost

	// the random-effects model of the seasons with fans: μ flat, τ
	// half-normal(0.5) on the log scale (a factor of e^0.5 = 1.65 between
	// seasons would be huge)
	ys := make([dynamic]f64, context.temp_allocator)
	ses := make([dynamic]f64, context.temp_allocator)
	for p in periods {
		if p.fans {
			append(&ys, p.y)
			append(&ses, p.se)
		}
	}
	h.meta, _ = by.bayes_meta(ys[:], ses[:], {kind = .Half_Normal, scale = 0.5})

	// a new season with fans, observed with the ghost games' precision:
	// P(θ_new + e <= y_ghost), e ~ N(0, se²), by quadrature over e
	{
		n := 400
		lo, hi := -8.0, 8.0
		dz := (hi - lo) / f64(n)
		s := 0.0
		for i in 0 ..= n {
			z := lo + f64(i) * dz
			wt := 0.5 if i == 0 || i == n else 1.0
			s +=
				wt *
				math.exp(-0.5 * z * z) *
				by.bayes_meta_predictive_cdf(h.meta, ghost.y - ghost.se * z)
		}
		h.p_new_season = s * dz / math.sqrt(2 * math.PI)
	}

	// Bayes factors on the home teams' share of the goals
	total := ghost.home_goals + ghost.away_goals
	h.share_ghost = f64(ghost.home_goals) / f64(total)
	h.share_usual = 1 / (1 + math.exp(-h.meta.mu.mean))
	h.log_bf_none, _ = by.proportion_bf(ghost.home_goals, total, 0.5)
	// against the usual share: the alternative restricted to smaller shares
	h.log_bf_usual, _ = by.proportion_bf(
		ghost.home_goals,
		total,
		h.share_usual,
		hi = h.share_usual,
	)
	h.log_bf_none_scaled, _ = by.proportion_bf(ghost.home_goals, total, 0.5, r = 0.25)
	h.log_bf_usual_scaled, _ = by.proportion_bf(
		ghost.home_goals,
		total,
		h.share_usual,
		r = 0.1,
		hi = h.share_usual,
	)
	h.log_bf_fans, _ = by.proportion_bf(
		fans_all.home_goals,
		fans_all.home_goals + fans_all.away_goals,
		0.5,
	)

	// home wins
	h.win_fans, _ = by.binomial_posterior(st.Beta{1, 1}, fans_all.home_wins, fans_all.matches)
	h.win_ghost, _ = by.binomial_posterior(st.Beta{1, 1}, ghost.home_wins, ghost.matches)
	// P(rate_ghost < rate_fans) = ∫ F_ghost(x) f_fans(x) dx
	{
		n := 4000
		s := 0.0
		for i in 1 ..< n {
			x := f64(i) / f64(n)
			s += st.beta_cdf(h.win_ghost, x) * st.beta_pdf(h.win_fans, x)
		}
		h.p_fewer_wins = s / f64(n)
	}
	return
}

season_label :: proc(s: int) -> string {
	return fmt.aprintf("%d/%02d", s, (s + 1) % 100)
}
