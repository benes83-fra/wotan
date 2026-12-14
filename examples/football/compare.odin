package main

// Stage 4: which parts of the model earn their place? Three versions of
// the strength model on the same season, compared by PSIS-LOO: how well each
// predicts every match's score when that match is left out.
//
// - the full model: home advantage and team strengths;
// - without team strengths: every match is a home team against an away team;
// - without the home advantage: team strengths only.

import by "../../wotan/bayes"

Model_Loo :: struct {
	label:    string,
	loo:      by.Loo_Result,
	diff, se: f64, // elpd against the full model (negative: worse)
	max_rhat: f64,
}

Compare :: struct {
	models: [3]Model_Loo,
}

compare_models :: proc(ms: []Match, full: ^Strength) -> (c: Compare) {
	labels := [3]string {
		"home advantage and team strengths",
		"home advantage only",
		"team strengths only",
	}
	fits := [3]Strength{}
	fits[0] = full^
	fits[1] = fit_strength(ms, with_home = true, with_teams = false)
	fits[2] = fit_strength(ms, with_home = false, with_teams = true)
	for k in 0 ..< 3 {
		f := &fits[k]
		ll := pointwise_log_lik(&f.model, &f.fit)
		r_eff := by.loo_relative_eff(ll, len(f.model.hg), f.fit.chains)
		c.models[k].label = labels[k]
		c.models[k].loo, _ = by.loo(ll, len(f.model.hg), r_eff)
		c.models[k].max_rhat = f.max_rhat
	}
	for k in 1 ..< 3 {
		c.models[k].diff, c.models[k].se, _ = by.loo_compare(c.models[k].loo, c.models[0].loo)
	}
	return
}
