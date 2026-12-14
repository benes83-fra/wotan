package main

// Stage 5: predicting the second half of the season from the first.
//
// The strength model is fitted to the first round (the Hinrunde): the
// first meeting of every pair of teams, 17 matches per team, 153 in all.
// Matches postponed into January still belong to it; the second round
// repeats every pairing with home and away swapped. Every posterior draw then plays the remaining
// 153 matches once, with Poisson goals at that draw's rates: 4000 simulated
// second halves. Added to the points already won, they give every team's
// distribution of final points and places: the chance of the title, of the
// top four (the Champions League) and of the last two places (relegation).
//
// The same draws give each remaining match's probabilities of a home win,
// a draw and an away win, which are compared with the bookmakers' average
// odds (margin removed) by the log score: the mean log probability of the
// results that happened.

import by "../../wotan/bayes"
import st "../../wotan/stats"
import "core:math"
import "core:math/rand"
import "core:slice"

Team_Forecast :: struct {
	name:                          string,
	points_half:                   int, // after the first half
	points_final:                  int, // the actual final points
	place_final:                   int, // the actual final place (1 = champion)
	points_mean:                   f64, // predicted final points: mean and 90% interval
	points_lo, points_hi:          f64,
	p_title, p_top4, p_relegation: f64,
}

Forecast :: struct {
	half:            int, // matches in the first half
	teams:           []Team_Forecast, // by predicted points
	// the second half's matches
	n_scored:        int,
	log_score_model: f64, // mean log probability of the actual results
	log_score_books: f64,
	log_score_base:  f64, // the first half's frequencies of home wins, draws, away wins
	brier_model:     f64,
	brier_books:     f64,
	strength:        Strength,
}

forecast :: proc(season_ms: []Match) -> (f: Forecast) {
	// by date (stable: the files list each day's matches in order), then the
	// first round first
	by_date := slice.clone(season_ms, context.temp_allocator)
	slice.stable_sort_by(by_date, proc(a, b: Match) -> bool {return a.date < b.date})
	ms := make([]Match, len(by_date), context.temp_allocator)
	first_round := make([]bool, len(by_date), context.temp_allocator)
	for m, i in by_date {
		first_round[i] = true
		for e in by_date[:i] {
			if e.home == m.away && e.away == m.home {first_round[i] = false}
		}
	}
	half := 0
	for m, i in by_date {if first_round[i] {ms[half] = m; half += 1}}
	k := half
	for m, i in by_date {if !first_round[i] {ms[k] = m; k += 1}}
	f.half = half
	teams, home, away := season_teams(ms)
	T := len(teams)
	f.strength = fit_strength(ms[:half])
	s := &f.strength
	// fit_strength indexes the teams of the first half: the same 18 teams
	assert(len(s.model.teams) == T)

	points :: proc(hg, ag: int) -> (ph, pa: int) {
		if hg > ag {return 3, 0}
		if hg == ag {return 1, 1}
		return 0, 3
	}
	pts_half := make([]int, T, context.temp_allocator)
	pts_final := make([]int, T, context.temp_allocator)
	gd_final := make([]int, T, context.temp_allocator)
	for m, i in ms {
		ph, pa := points(m.hg, m.ag)
		if i < half {
			pts_half[home[i]] += ph
			pts_half[away[i]] += pa
		}
		pts_final[home[i]] += ph
		pts_final[away[i]] += pa
		gd_final[home[i]] += m.hg - m.ag
		gd_final[away[i]] += m.ag - m.hg
	}

	// simulate the second half once per draw
	S := s.fit.chains * s.fit.draws
	final_pts := make([]f64, S * T, context.temp_allocator)
	title := make([]f64, T, context.temp_allocator)
	top4 := make([]f64, T, context.temp_allocator)
	releg := make([]f64, T, context.temp_allocator)
	pts := make([]f64, T, context.temp_allocator)
	order := make([]int, T, context.temp_allocator)
	probs := make([][3]f64, len(ms) - half, context.temp_allocator)
	for k in 0 ..< S {
		x := s.fit.samples[k * s.fit.dim:(k + 1) * s.fit.dim]
		for t in 0 ..< T {pts[t] = f64(pts_half[t])}
		for i in half ..< len(ms) {
			mh, ma := match_rates(&s.model, x, home[i], away[i])
			hg := st.poisson_random(st.Poisson{mh})
			ag := st.poisson_random(st.Poisson{ma})
			ph, pa := points(int(hg), int(ag))
			pts[home[i]] += f64(ph)
			pts[away[i]] += f64(pa)
			// the outcome probabilities at this draw
			p := outcome_probs(mh, ma)
			for j in 0 ..< 3 {probs[i - half][j] += p[j] / f64(S)}
		}
		// places, ties broken at random (goal difference is not simulated)
		for t in 0 ..< T {order[t] = t}
		jitter := make([]f64, T, context.temp_allocator)
		for &j in jitter {j = rand.float64()}
		for a in 1 ..< T {
			for b := a; b > 0; b -= 1 {
				u, v := order[b], order[b - 1]
				if pts[u] > pts[v] || (pts[u] == pts[v] && jitter[u] > jitter[v]) {
					order[b], order[b - 1] = v, u
				} else {
					break
				}
			}
		}
		title[order[0]] += 1
		for r in 0 ..< 4 {top4[order[r]] += 1}
		releg[order[T - 1]] += 1
		releg[order[T - 2]] += 1
		for t in 0 ..< T {final_pts[k * T + t] = pts[t]}
	}

	// actual final places: points, then goal difference
	fin := make([]int, T, context.temp_allocator)
	for t in 0 ..< T {fin[t] = t}
	for a in 1 ..< T {
		for b := a; b > 0; b -= 1 {
			u, v := fin[b], fin[b - 1]
			if pts_final[u] > pts_final[v] ||
			   (pts_final[u] == pts_final[v] && gd_final[u] > gd_final[v]) {
				fin[b], fin[b - 1] = v, u
			} else {
				break
			}
		}
	}
	place := make([]int, T, context.temp_allocator)
	for r in 0 ..< T {place[fin[r]] = r + 1}

	f.teams = make([]Team_Forecast, T)
	col := make([]f64, S, context.temp_allocator)
	for t in 0 ..< T {
		for k in 0 ..< S {col[k] = final_pts[k * T + t]}
		d, _ := by.summarize_draws(col, 0.9)
		f.teams[t] = Team_Forecast {
			name         = teams[t],
			points_half  = pts_half[t],
			points_final = pts_final[t],
			place_final  = place[t],
			points_mean  = d.mean,
			points_lo    = d.lower,
			points_hi    = d.upper,
			p_title      = title[t] / f64(S),
			p_top4       = top4[t] / f64(S),
			p_relegation = releg[t] / f64(S),
		}
	}
	slice.sort_by(
		f.teams,
		proc(a, b: Team_Forecast) -> bool {return a.points_mean > b.points_mean},
	)

	// the second half's results against the model and the bookmakers
	base: [3]f64
	for m in ms[:half] {base[outcome(m)] += 1 / f64(half)}
	for m, i in ms[half:] {
		if m.odds[0] == 0 || m.odds[1] == 0 || m.odds[2] == 0 {continue}
		books: [3]f64
		tot := 0.0
		for j in 0 ..< 3 {
			books[j] = 1 / m.odds[j]
			tot += books[j]
		}
		for j in 0 ..< 3 {books[j] /= tot}
		o := outcome(m)
		f.log_score_model += math.ln(probs[i][o])
		f.log_score_books += math.ln(books[o])
		f.log_score_base += math.ln(base[o])
		for j in 0 ..< 3 {
			hit := 1.0 if j == o else 0.0
			f.brier_model += (probs[i][j] - hit) * (probs[i][j] - hit)
			f.brier_books += (books[j] - hit) * (books[j] - hit)
		}
		f.n_scored += 1
	}
	n := f64(f.n_scored)
	f.log_score_model /= n
	f.log_score_books /= n
	f.log_score_base /= n
	f.brier_model /= n
	f.brier_books /= n
	return
}

// 0 home win, 1 draw, 2 away win
outcome :: proc(m: Match) -> int {
	if m.hg > m.ag {return 0}
	if m.hg == m.ag {return 1}
	return 2
}

// P(home win), P(draw), P(away win) for independent Poisson scores
outcome_probs :: proc(mh, ma: f64) -> (p: [3]f64) {
	MAX :: 20
	ph, pa: [MAX + 1]f64
	ph[0], pa[0] = math.exp(-mh), math.exp(-ma)
	for k in 1 ..= MAX {
		ph[k] = ph[k - 1] * mh / f64(k)
		pa[k] = pa[k - 1] * ma / f64(k)
	}
	for i in 0 ..= MAX {
		for j in 0 ..= MAX {
			q := ph[i] * pa[j]
			if i > j {p[0] += q} else if i == j {p[1] += q} else {p[2] += q}
		}
	}
	return
}
