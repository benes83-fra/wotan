package main

// Stage 3: the strength of every team, in the hierarchical Poisson model of
// Maher (1982) and Baio and Blangiardo (2010):
//
//     home goals ~ Poisson(exp(c + h + attack[home] - defence[away]))
//     away goals ~ Poisson(exp(c +     attack[away] - defence[home]))
//
// c sets the goals of an average team, h is the home advantage. The teams'
// attack and defence strengths come from N(0, τ_a²) and N(0, τ_d²): with
// little data a team is pulled toward the average, and how strongly is
// learned from the league itself. The model is written as a log density
// with its gradient and sampled by NUTS (bayes.sample); the strengths are
// sampled non-centred, attack = τ_a z_a, as bayes_glm does for its group
// intercepts.
//
// Priors: c, h ~ N(0, 1), τ_a, τ_d ~ half-normal(0, 1), z ~ N(0, 1).

import by "../../wotan/bayes"
import st "../../wotan/stats"
import "core:math"
import "core:time"

Strength_Model :: struct {
	teams:      []string,
	home, away: []int, // team indices per match
	hg, ag:     []f64,
	lfact:      []f64, // ln(hg!) + ln(ag!)
	with_home:  bool, // h in the model
	with_teams: bool, // attack and defence in the model
}

// the parameters: c, h, ln τ_a, ln τ_d, z_a (T), z_d (T)
model_dim :: proc(m: ^Strength_Model) -> int {return 4 + 2 * len(m.teams)}

// log p(parameters, goals), with every constant, and its gradient
strength_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	m := (^Strength_Model)(data)
	T := len(m.teams)
	c, h := x[0], x[1] if m.with_home else 0
	ta, td := math.exp(x[2]), math.exp(x[3])
	za, zd := x[4:4 + T], x[4 + T:4 + 2 * T]
	if grad != nil {for &g in grad {g = 0}}
	LOG_SQRT_2PI :: 0.91893853320467274178
	// priors (and the Jacobians of τ = e^x)
	lp := -0.5 * c * c - LOG_SQRT_2PI
	if grad != nil {grad[0] = -c}
	if m.with_home {
		lp += -0.5 * h * h - LOG_SQRT_2PI
		if grad != nil {grad[1] = -h}
	} else {
		lp += -0.5 * x[1] * x[1] - LOG_SQRT_2PI // h unused: keep it a proper N(0, 1)
		if grad != nil {grad[1] = -x[1]}
	}
	for k in 0 ..< 2 {
		t := ta if k == 0 else td
		// half-normal(0, 1) on τ, plus ln τ
		lp += math.LN2 - LOG_SQRT_2PI - 0.5 * t * t + x[2 + k]
		if grad != nil {grad[2 + k] = -t * t + 1}
	}
	for i in 0 ..< T {
		lp -= 0.5 * (za[i] * za[i] + zd[i] * zd[i]) + 2 * LOG_SQRT_2PI
		if grad != nil {
			grad[4 + i] = -za[i]
			grad[4 + T + i] = -zd[i]
		}
	}
	// the goals
	for i in 0 ..< len(m.hg) {
		a, b := m.home[i], m.away[i]
		eh, ea := c + h, c
		if m.with_teams {
			eh += ta * za[a] - td * zd[b]
			ea += ta * za[b] - td * zd[a]
		}
		mh, ma := math.exp(eh), math.exp(ea)
		lp += m.hg[i] * eh - mh + m.ag[i] * ea - ma - m.lfact[i]
		if grad != nil {
			dh, da := m.hg[i] - mh, m.ag[i] - ma // d/dη of the two Poisson terms
			grad[0] += dh + da
			if m.with_home {grad[1] += dh}
			if m.with_teams {
				grad[4 + a] += ta * dh
				grad[4 + T + b] -= td * dh
				grad[4 + b] += ta * da
				grad[4 + T + a] -= td * da
				grad[2] += ta * (za[a] * dh + za[b] * da)
				grad[3] -= td * (zd[b] * dh + zd[a] * da)
			}
		}
	}
	return lp
}

// the expected goals of a match at a draw x
match_rates :: proc(m: ^Strength_Model, x: []f64, home, away: int) -> (mh, ma: f64) {
	T := len(m.teams)
	c, h := x[0], x[1] if m.with_home else 0
	eh, ea := c + h, c
	if m.with_teams {
		ta, td := math.exp(x[2]), math.exp(x[3])
		eh += ta * x[4 + home] - td * x[4 + T + away]
		ea += ta * x[4 + away] - td * x[4 + T + home]
	}
	return math.exp(eh), math.exp(ea)
}

// the log likelihood of each match (both scores) at every draw: S x n, for loo
pointwise_log_lik :: proc(m: ^Strength_Model, r: ^by.Sample_Result) -> []f64 {
	n := len(m.hg)
	S := r.chains * r.draws
	ll := make([]f64, S * n)
	for s in 0 ..< S {
		x := r.samples[s * r.dim:(s + 1) * r.dim]
		for i in 0 ..< n {
			mh, ma := match_rates(m, x, m.home[i], m.away[i])
			ll[s * n + i] = m.hg[i] * math.ln(mh) - mh + m.ag[i] * math.ln(ma) - ma - m.lfact[i]
		}
	}
	return ll
}

Team_Strength :: struct {
	name:                            string,
	attack, attack_lo, attack_hi:    f64, // goals scored relative to an average team (factor), 90% interval
	defence, defence_lo, defence_hi: f64, // goals conceded relative to an average team (factor; smaller is better)
	net, net_lo, net_hi:             f64, // attack / defence: the ratio of goals scored to conceded against an average team
}

Strength :: struct {
	model:       Strength_Model,
	fit:         by.Sample_Result,
	seconds:     f64,
	// diagnostics over all parameters
	max_rhat:    f64,
	min_ess:     f64,
	divergences: int,
	// the league
	goals_avg:   [3]f64, // e^c: mean, 90% interval
	home_factor: [3]f64, // e^h
	tau_attack:  [3]f64,
	tau_defence: [3]f64,
	teams:       []Team_Strength,
}

// Fits the model to the matches ms (one season) with 4 chains of 1000 draws
fit_strength :: proc(ms: []Match, with_home := true, with_teams := true) -> (s: Strength) {
	teams, home, away := season_teams(ms)
	s.model = Strength_Model {
		teams      = teams,
		home       = home,
		away       = away,
		hg         = make([]f64, len(ms)),
		ag         = make([]f64, len(ms)),
		lfact      = make([]f64, len(ms)),
		with_home  = with_home,
		with_teams = with_teams,
	}
	for m, i in ms {
		s.model.hg[i], s.model.ag[i] = f64(m.hg), f64(m.ag)
		s.model.lfact[i] = st.log_gamma(f64(m.hg) + 1) + st.log_gamma(f64(m.ag) + 1)
	}
	dim := model_dim(&s.model)
	init := make([]f64, dim, context.temp_allocator)
	init[0] = math.ln(1.5) // about 1.5 goals per team and match
	init[2], init[3] = math.ln(0.2), math.ln(0.2)
	start := time.tick_now()
	ok: bool
	s.fit, ok = by.sample(strength_log_density, &s.model, dim, {has_gradient = true, init = init})
	s.seconds = time.duration_seconds(time.tick_since(start))
	if !ok {return}
	s.divergences = s.fit.divergences
	sums := by.sample_summary(s.fit, 0.9, context.temp_allocator)
	s.min_ess = math.INF_F64
	for j in 0 ..< dim {
		if j == 1 && !with_home {continue}
		if j >= 2 && !with_teams {continue}
		s.max_rhat = max(s.max_rhat, sums[j].rhat)
		s.min_ess = min(s.min_ess, sums[j].ess_bulk)
	}
	// summaries of derived quantities from the draws
	S := s.fit.chains * s.fit.draws
	v := make([]f64, S, context.temp_allocator)
	summary3 :: proc(v: []f64) -> [3]f64 {
		d, _ := by.summarize_draws(v, 0.9)
		return {d.mean, d.lower, d.upper}
	}
	draw :: proc(s: ^Strength, k: int) -> []f64 {return(
			s.fit.samples[k *
			s.fit.dim:(k + 1) *
			s.fit.dim] \
		)}
	for k in 0 ..< S {v[k] = math.exp(draw(&s, k)[0])}
	s.goals_avg = summary3(v)
	for k in 0 ..< S {v[k] = math.exp(draw(&s, k)[1])}
	s.home_factor = summary3(v)
	if !with_teams {return}
	for k in 0 ..< S {v[k] = math.exp(draw(&s, k)[2])}
	s.tau_attack = summary3(v)
	for k in 0 ..< S {v[k] = math.exp(draw(&s, k)[3])}
	s.tau_defence = summary3(v)
	T := len(teams)
	s.teams = make([]Team_Strength, T)
	for t in 0 ..< T {
		for k in 0 ..< S {d := draw(&s, k); v[k] = math.exp(math.exp(d[2]) * d[4 + t])}
		a := summary3(v)
		for k in 0 ..< S {d := draw(&s, k); v[k] = math.exp(-math.exp(d[3]) * d[4 + T + t])}
		b := summary3(v)
		for k in 0 ..< S {
			d := draw(&s, k)
			v[k] = math.exp(math.exp(d[2]) * d[4 + t] + math.exp(d[3]) * d[4 + T + t])
		}
		c := summary3(v)
		s.teams[t] = {teams[t], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]}
	}
	return
}
