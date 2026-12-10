package main

// Stage 4: from a failed trial to a prognostic model. The PBC trial found
// no drug effect, but its careful follow-up made it the basis of the Mayo
// risk score, which helped decide when a patient should receive a liver
// transplant. This stage rebuilds the model on the 312 trial patients and
// checks it on the patients who did not take part.
//
// - the shape of bilirubin's effect: martingale residuals of a model
//   without covariates, smoothed by lowess, against bilirubin
// - the Cox model with age, edema, log bilirubin, log albumin and log
//   prothrombin time; proportional hazards
// - external validation: the concordance on the other patients, and their
//   survival by the risk groups set on the trial patients
// - accelerated failure time models (Weibull, log-normal, log-logistic):
//   how much a doubling of bilirubin shortens the time to death

import st "../../wotan/stats"
import "core:fmt"
import "core:math"

MAYO_NAMES :: []string{"age", "edema", "log bilirubin", "log albumin", "log prothrombin"}
RISK_GROUPS :: [3]string{"low risk", "medium risk", "high risk"}

Cohort :: struct {
	n:     int,
	years: []f64,
	died:  []bool,
	x:     [][]f64, // the five predictors
	bili:  []f64,
	lp:    []f64, // linear predictor of the model fitted on the trial
	group: []int, // risk group
}

Mayo :: struct {
	train, valid:  Cohort,
	// functional form
	smooth:        st.Lowess_Result, // martingale residual against bilirubin
	aic_linear:    f64, // Cox with bilirubin alone
	aic_log:       f64, // Cox with log bilirubin alone
	// the model
	cox:           st.Cox_Result,
	zph:           st.Cox_Zph_Result,
	c_train:       f64,
	c_valid:       f64,
	cuts:          [2]f64, // tertiles of the trial's linear predictor
	km_valid:      [3]st.Km_Result,
	km_train:      [3]st.Km_Result,
	at5_valid:     [3][3]f64,
	at5_train:     [3][3]f64,
	n_valid_group: [3]int,
	// parametric models
	aft:           [3]st.Survreg_Result, // Weibull, log-normal, log-logistic
	aft_names:     [3]string,
	n_excluded:    int, // non-trial patients without a prothrombin time
}

mayo_model :: proc(p: ^Pbc) -> (m: Mayo) {
	ta := context.temp_allocator
	m.train = cohort(p, true)
	m.valid = cohort(p, false)
	nontrial := p.n - p.n_trial
	m.n_excluded = nontrial - m.valid.n

	// 1. functional form: martingale residuals of the null model,
	// δ - H(t) with the Nelson-Aalen estimate H
	tr := &m.train
	na, _ := st.nelson_aalen(tr.years, tr.died, allocator = ta)
	mart := make([]f64, tr.n, ta)
	for i in 0 ..< tr.n {
		h := 0.0
		for t, r in na.time {if t <= tr.years[i] {h = na.cumhaz[r]}}
		mart[i] = (1 if tr.died[i] else 0) - h
	}
	m.smooth, _ = st.lowess(tr.bili, mart)
	logb := make([]f64, tr.n, ta)
	for b, i in tr.bili {logb[i] = math.ln(b)}
	lin, _ := st.cox_ph(tr.years, tr.died, {tr.bili}, {"bilirubin"}, allocator = ta)
	lg, _ := st.cox_ph(tr.years, tr.died, {logb}, {"log bilirubin"}, allocator = ta)
	m.aic_linear, m.aic_log = lin.aic, lg.aic

	// 2. the model
	m.cox, _ = st.cox_ph(tr.years, tr.died, tr.x, MAYO_NAMES)
	m.zph, _ = st.cox_zph(&m.cox)
	m.c_train = m.cox.concordance

	// 3. validation: the linear predictor xᵀβ on both cohorts
	for c in ([2]^Cohort{&m.train, &m.valid}) {
		c.lp = make([]f64, c.n)
		for i in 0 ..< c.n {
			s := 0.0
			for j in 0 ..< len(c.x) {s += m.cox.params[j] * c.x[j][i]}
			c.lp[i] = s
		}
	}
	m.c_valid, _ = st.concordance_index(m.valid.years, m.valid.died, m.valid.lp)
	m.cuts[0], _ = st.quantile(m.train.lp, 1.0 / 3)
	m.cuts[1], _ = st.quantile(m.train.lp, 2.0 / 3)
	for c, k in ([2]^Cohort{&m.train, &m.valid}) {
		c.group = make([]int, c.n)
		for v, i in c.lp {c.group[i] = 0 if v <= m.cuts[0] else (1 if v <= m.cuts[1] else 2)}
		for g in 0 ..< 3 {
			ty, te := split(c.years, c.died, c.group, g)
			km, _ := st.kaplan_meier(ty, te)
			if k == 0 {
				m.km_train[g] = km
				m.at5_train[g] = km_at(&m.km_train[g], 5)
			} else {
				m.km_valid[g] = km
				m.at5_valid[g] = km_at(&m.km_valid[g], 5)
				m.n_valid_group[g] = len(ty)
			}
		}
	}

	// 4. accelerated failure time models
	status := make([]int, tr.n, ta)
	for d, i in tr.died {status[i] = st.SURV_EVENT if d else st.SURV_RIGHT_CENSORED}
	dists := [3]st.Survreg_Dist{.Weibull, .Log_Normal, .Log_Logistic}
	m.aft_names = {"Weibull", "log-normal", "log-logistic"}
	for d, k in dists {
		m.aft[k], _ = st.survreg(tr.years, status, tr.x, MAYO_NAMES, {dist = d})
	}
	return m
}

// the patients of the trial (or the others) with all five predictors
@(private = "file")
cohort :: proc(p: ^Pbc, trial: bool) -> (c: Cohort) {
	rows := make([dynamic]int, context.temp_allocator)
	for i in 0 ..< p.n {
		if p.trial[i] != trial || math.is_nan(p.protime[i]) {continue}
		append(&rows, i)
	}
	n := len(rows)
	c.n = n
	c.years = make([]f64, n)
	c.died = make([]bool, n)
	c.bili = make([]f64, n)
	c.x = make([][]f64, 5)
	for &v in c.x {v = make([]f64, n)}
	for r, k in rows {
		c.years[k], c.died[k], c.bili[k] = p.years[r], p.cause[r] == 1, p.bili[r]
		c.x[0][k] = p.age[r]
		c.x[1][k] = p.edema[r]
		c.x[2][k] = math.ln(p.bili[r])
		c.x[3][k] = math.ln(p.albumin[r])
		c.x[4][k] = math.ln(p.protime[r])
	}
	return c
}

// the lowess curve at x (linear between the fitted points)
smooth_at :: proc(s: ^st.Lowess_Result, x: f64) -> f64 {
	n := len(s.x)
	if x <= s.x[0] {return s.fitted[0]}
	for i in 1 ..< n {
		if s.x[i] >= x {
			if s.x[i] == s.x[i - 1] {return s.fitted[i]}
			u := (x - s.x[i - 1]) / (s.x[i] - s.x[i - 1])
			return s.fitted[i - 1] + u * (s.fitted[i] - s.fitted[i - 1])
		}
	}
	return s.fitted[n - 1]
}

print_mayo :: proc(m: ^Mayo) {
	fmt.println(
		"  bilirubin: lowess of the martingale residuals (above 0 = more deaths than average)",
	)
	fmt.print("   ")
	for b in ([]f64{0.5, 1, 2, 4, 8, 16, 25}) {fmt.printf(" %g mg/dl: %+.2f", b, smooth_at(&m.smooth, b))}
	fmt.println()
	fmt.printfln(
		"    Cox with bilirubin alone: AIC %.1f as measured, %.1f on the log scale",
		m.aic_linear,
		m.aic_log,
	)
	fmt.printfln("  the Mayo model on the %d trial patients:", m.train.n)
	c := &m.cox
	for j in 0 ..< len(c.names) {
		fmt.printfln(
			"    %-16s coef %7.3f  se %.3f  HR %6.2f (%.2f to %.2f)  p = %.2g",
			c.names[j],
			c.params[j],
			c.std_errors[j],
			c.hazard_ratios[j],
			math.exp(c.ci_low[j]),
			math.exp(c.ci_high[j]),
			c.p_values[j],
		)
	}
	fmt.printfln(
		"    a doubling of bilirubin multiplies the hazard by %.2f; LR chi2 = %.1f on %.0f df",
		math.pow(2, c.params[2]),
		c.lr_test.statistic,
		c.lr_test.df,
	)
	fmt.print("    proportional hazards (cox.zph):")
	for x, j in m.zph.tests {
		fmt.printf(
			" %s p = %.3f%s",
			m.zph.names[j],
			x.p_value,
			";" if j + 1 < len(m.zph.tests) else "\n",
		)
	}
	fmt.printfln(
		"  validation on %d patients outside the trial (%d without a prothrombin time left out):",
		m.valid.n,
		m.n_excluded,
	)
	fmt.printfln(
		"    concordance: %.3f on the trial patients, %.3f on the others",
		m.c_train,
		m.c_valid,
	)
	groups := RISK_GROUPS
	for g in 0 ..< 3 {
		fmt.printfln(
			"    %-12s alive after 5 years: trial %.0f%% (%.0f to %.0f), others %.0f%% (%.0f to %.0f) of %d",
			groups[g],
			100 * m.at5_train[g][0],
			100 * m.at5_train[g][1],
			100 * m.at5_train[g][2],
			100 * m.at5_valid[g][0],
			100 * m.at5_valid[g][1],
			100 * m.at5_valid[g][2],
			m.n_valid_group[g],
		)
	}
	fmt.println("  accelerated failure time models:")
	for k in 0 ..< 3 {
		a := &m.aft[k]
		// coefficient of log bilirubin: time ratio per doubling
		fmt.printfln(
			"    %-13s AIC %.1f; a doubling of bilirubin multiplies the survival time by %.2f (%.2f to %.2f)",
			m.aft_names[k],
			a.aic,
			math.pow(2, a.params[3]),
			math.pow(2, a.ci_low[3]),
			math.pow(2, a.ci_high[3]),
		)
	}
	fmt.printfln("    Cox AIC %.1f (partial likelihood, not comparable with the above)", m.cox.aic)
}
