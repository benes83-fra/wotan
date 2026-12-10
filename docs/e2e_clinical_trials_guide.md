# End-to-end example: survival analysis of two clinical trials

This example analyses two classic clinical trials from start to finish with Wotan, on the published data of their patients. One trial found that its treatment works; the other found that its drug does not, and became famous for something else:

1. **Colon cancer (Moertel et al., 1990).** 929 patients operated on for colon cancer with affected lymph nodes were randomised to observation, levamisole, or levamisole plus fluorouracil (5-FU). Does chemotherapy after surgery prevent recurrence and death? By how much, for whom, and how large did the trial have to be?
2. **Primary biliary cholangitis (Mayo Clinic, 1974 to 1984).** 312 patients with this slowly progressing liver disease were randomised to D-penicillamine or placebo. The drug made no difference. What does "no difference" mean, and how do liver transplants, which end the observation of a patient's natural course, enter the analysis?
3. **The Mayo model.** The same trial became the basis of a prognostic model that helped decide when a patient needs a liver transplant. The example rebuilds it, checks its assumptions, validates it on 104 patients who were not in the trial, and refits it with the laboratory values of later visits.

The program is in [`examples/clinical_trials`](../examples/clinical_trials), one file per stage. Each section below shows the important code and the real output of a run on 2026-12-10.

The results, in short:
- **Levamisole plus 5-FU works; levamisole alone does not.** The combination lowers the hazard of recurrence to 0.60 and of death to 0.69 times that of observation. Five years after surgery, 63% of its patients are alive against 53%: on average 0.31 of the first 5 years more alive, 0.64 years more free of recurrence. Adjusting for the tumour's prognostic factors changes nothing, as randomisation promises.
- **A significant subgroup is not a finding.** The combination seems to work for men (hazard ratio 0.52) but not for women (0.86), interaction p = 0.042. It is one of five subgroup tests; after Holm's correction, p = 0.21.
- **The PBC trial shows no effect, but it cannot rule out a modest one.** Hazard ratio 1.06, interval 0.75 to 1.50. With 125 deaths the trial had 80% power only for a hazard ratio of 0.61; for 0.75 it would have needed 380 deaths.
- **Transplants are a competing risk.** Treating them as censorings overstates the 10-year risk of death: 56.1% instead of 53.0%.
- **Bilirubin acts on the log scale.** The martingale residuals show it, and the AIC agrees (1149 against 1197). The five-variable model separates patients well: concordance 0.84 on the trial, 0.79 on the 104 patients outside it.
- **The latest laboratory values predict better than those at entry.** With the values of each patient's most recent visit, the likelihood-ratio χ² more than doubles (474 against 211).

## Contents

1. [Running the example](#1-running-the-example)
2. [The data](#2-the-data)
3. [A trial that worked: colon cancer](#3-a-trial-that-worked-colon-cancer)
4. [A trial that did not: D-penicillamine in PBC](#4-a-trial-that-did-not-d-penicillamine-in-pbc)
5. [The Mayo model](#5-the-mayo-model)
6. [The latest laboratory values](#6-the-latest-laboratory-values)
7. [The report](#7-the-report)
8. [Things to try](#8-things-to-try)
9. [Validation](#9-validation)
10. [The packages used](#10-the-packages-used)

## 1. Running the example

From the repository root:

```sh
odin run examples/clinical_trials -o:speed
```

- **Network:** the program downloads three CSV files (0.3 MB in all) on every run. Without a connection it stops after step 1 with a message, and does not invent data.
- **Time:** under half a second on the test machine (Ryzen 7 6800H), download included.
- **Output:** the charts, three HTML tables, an Excel workbook and the downloaded files go to `examples/clinical_trials/output/`.

Nothing in the example is random, so every run gives the same output.

## 2. The data

The three tables come with R's `survival` package, where they are the standard examples of survival analysis. The [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) project publishes them as CSV files:

| Table | Rows | Content |
|---|---|---|
| `colon` | 1858 | two rows per patient of the colon trial: time to recurrence and time to death, each with an event flag, the treatment and the tumour's characteristics |
| `pbc` | 418 | the 312 trial patients and 106 patients who met the criteria but did not take part; time to death, liver transplant or the end of follow-up, laboratory values at entry |
| `pbcseq` | 1945 | the visits of the 312 trial patients, with the laboratory values measured at each visit |

`data.odin` downloads each file with `net.download_file` and reads it with `importer.try_csv_load_from_string`. Empty fields become nulls, which `core.column_at_numeric` reports:

```odin
num :: proc(c: ^w.Column, i: int) -> f64 {
	v, null := w.column_at_numeric(c, i)
	return math.nan_f64() if null else v
}
```

The loader then reshapes the tables for survival analysis:
- **colon:** the two rows of each patient become one, with both endpoints side by side.
- **pbc:** the status (0 censored, 1 transplant, 2 dead) becomes a cause code for competing risks (0 censored, 1 death, 2 transplant). The patients without a treatment are those outside the trial.
- **pbcseq:** checked to hold each patient's visits in time order.

All times are converted from days to years.

```
1. Data
  colon: 929 patients; pbc: 418 patients (312 in the trial), 161 deaths, 25 transplants; pbcseq: 1945 visits of 312 patients
```

## 3. A trial that worked: colon cancer

The colon trial's patients had their tumour removed. The question was whether chemotherapy afterwards (adjuvant chemotherapy) kills the cancer cells left behind. Two endpoints are recorded: recurrence of the cancer, and death.

### Curves and the log-rank test

`colon.odin` computes a Kaplan-Meier curve per arm and endpoint, reads off the share without event after 5 years, and compares the three arms with the log-rank test. Each drug arm is then compared with observation, and the two p-values are corrected with Holm's method:

```odin
for a in 0 ..< 3 {
	ta, ea := split(years, ev, c.arm, a)
	e.km[a], _ = st.kaplan_meier(ta, ea)
	e.at5[a] = km_at(&e.km[a], 5)
}
e.logrank, _ = st.logrank_test(years, ev, c.arm)
for a in 1 ..< 3 {
	ta, ea, ga := pair(years, ev, c.arm, a)
	lr, _ := st.logrank_test(ta, ea, ga, allocator = context.temp_allocator)
	e.pair_p[a - 1] = lr.p_value
}
holm, _ := st.p_adjust(e.pair_p[:], .Holm, context.temp_allocator)
```

The hazard ratios come from a Cox model with one indicator per drug arm:

```odin
e.cox, _ = st.cox_ph(years, ev, {lev, lev5}, {"levamisole", "lev + 5-FU"})
```

```
2. Colon cancer: levamisole and fluorouracil after surgery
  929 patients: 315 observation, 310 levamisole, 304 levamisole + 5-FU
  recurrence: 468 events
    Observation  177 events, free of recurrence after 5 years 45.0% (39.8 to 50.9)
    Levamisole   172 events, free of recurrence after 5 years 46.0% (40.7 to 52.0)
    Lev + 5-FU   119 events, free of recurrence after 5 years 61.5% (56.2 to 67.3)
    log-rank, three arms: chi2 = 23.06, df = 2, p = 9.8e-06
    Levamisole   against observation: HR 0.98 (0.80 to 1.21), log-rank p = 0.88, Holm 0.88
    Lev + 5-FU   against observation: HR 0.60 (0.47 to 0.76), log-rank p = 1.3e-05, Holm 2.5e-05
  death: 452 events
    Observation  168 events, alive after 5 years 52.6% (47.3 to 58.4)
    Levamisole   161 events, alive after 5 years 53.5% (48.3 to 59.4)
    Lev + 5-FU   123 events, alive after 5 years 63.4% (58.2 to 69.1)
    log-rank, three arms: chi2 = 11.68, df = 2, p = 0.0029
    Levamisole   against observation: HR 0.97 (0.78 to 1.21), log-rank p = 0.81, Holm 0.81
    Lev + 5-FU   against observation: HR 0.69 (0.55 to 0.87), log-rank p = 0.0016, Holm 0.0032
```

![Survival by treatment](images/e2e_ct_colon_survival.png)

Levamisole alone is indistinguishable from observation: hazard ratio 0.97 for death, with an interval that includes small harms and small benefits. The combination lowers the hazard of recurrence by 40% and the hazard of death by 31%. The curves separate after about a year and stay apart: ten percentage points more patients are alive after 5 years. This result made chemotherapy after surgery the standard treatment for this stage of colon cancer.

### Adjusting for the tumour, and proportional hazards

Randomisation balances the arms on every patient characteristic, measured or not, so adjusting for prognostic factors should leave the treatment effect unchanged. The example refits the Cox model with four characteristics of the tumour:
- more than 4 lymph nodes with cancer;
- the extent of the tumour (1 to 4, from the submucosa to neighbouring organs);
- obstruction of the colon;
- the differentiation of the cancer cells (1 to 3).

The 906 patients with a known differentiation enter. `cox_zph` then tests whether each hazard ratio stays constant over time:

```odin
e.adjusted, _ = st.cox_ph(ty, te, cols,
	{"levamisole", "lev + 5-FU", "> 4 nodes", "extent", "obstruction", "differentiation"})
e.zph, _ = st.cox_zph(&e.adjusted)
```

```
    adjusted for nodes, extent, obstruction, differentiation (906 patients): Lev + 5-FU HR 0.70 (0.55 to 0.88)
      other factors: > 4 nodes 2.46 (p = 7.9e-20); extent 1.52 (p = 0.00024); obstruction 1.30 (p = 0.023); differentiation 1.25 (p = 0.021)
    proportional hazards (cox.zph): levamisole p = 0.6; lev + 5-FU p = 0.33; > 4 nodes p = 0.013; extent p = 0.046; obstruction p = 0.011; differentiation p = 0.00036; GLOBAL p = 5.1e-05
```

The hazard ratio of the combination moves from 0.69 to 0.70; for recurrence it stays at 0.60. The tumour matters far more than the treatment: more than 4 affected nodes multiply the hazard of death by 2.5.

The global test rejects proportional hazards (p = 5e-5), but not because of the treatments. Their p-values are 0.33 and 0.6. The prognostic factors are the problem: their effects fade over time. A patient with a poorly differentiated tumour who survives the first years is no longer at much higher risk. The treatment comparison is unaffected. A model meant to predict the risk of individual patients would have to let these effects change with time, for example with (start, stop] rows (section 6) or with strata.

### Restricted mean survival time

A hazard ratio is a ratio of rates. It does not tell a patient how much time a treatment buys. The restricted mean survival time (RMST) up to τ is the area under the survival curve from 0 to τ: the expected time alive within the first τ years. Its difference between two arms is the time gained, and it needs no assumption of proportional hazards. `rmst_test` compares the combination with observation over 5 years:

```odin
ta, ea, ga := pair(years, ev, c.arm, 2)
e.rmst, _ = st.rmst_test(ta, ea, ga, tau = 5)
```

```
    mean years free of recurrence within 5: observation 3.00, Lev + 5-FU 3.64; gain 0.64 years (0.34 to 0.94), p = 3.8e-05
    mean years alive within 5: observation 3.67, Lev + 5-FU 3.97; gain 0.31 years (0.05 to 0.56), p = 0.018
```

Within the first 5 years after surgery, a patient on the combination lives on average 0.31 years (almost 4 months) longer, and 0.64 years longer free of recurrence. The gain is an average over all patients: many would have lived through the 5 years anyway, and the gain of those whose recurrence was prevented is much larger.

### Subgroups

Does the combination work for everyone? The example splits the patients of the two arms by five characteristics and fits the hazard ratio in each half. An interaction test asks whether the two halves differ: the likelihood-ratio test of adding treatment × characteristic to a model with both:

```odin
m0, _ := st.cox_ph(yy[:], ee[:], {tr[:], xv[:]}, {"trt", "v"}, allocator = ta)
m1, _ := st.cox_ph(yy[:], ee[:], {tr[:], xv[:], inter}, {"trt", "v", "trt:v"}, allocator = ta)
stat := 2 * (m1.log_likelihood - m0.log_likelihood)
pv[k] = st.chi_squared_sf(st.Chi_Squared{1}, stat)
```

```
  subgroups (survival, Lev + 5-FU against observation):
    sex            women              312 patients 152 deaths  HR 0.86 (0.63 to 1.19)
    sex            men                307 patients 139 deaths  HR 0.52 (0.37 to 0.74)
                   interaction: chi2 = 4.12, p = 0.042, Holm over the five tests 0.21
    age            under 60           280 patients 129 deaths  HR 0.84 (0.60 to 1.20)
    age            60 and over        339 patients 162 deaths  HR 0.58 (0.42 to 0.79)
                   interaction: chi2 = 2.58, p = 0.108, Holm over the five tests 0.43
    lymph nodes    1 to 4             453 patients 177 deaths  HR 0.66 (0.49 to 0.89)
    lymph nodes    more than 4        166 patients 114 deaths  HR 0.73 (0.50 to 1.06)
                   interaction: chi2 = 0.09, p = 0.759, Holm over the five tests 1.00
    tumour extent  submucosa, muscle   88 patients  28 deaths  HR 0.73 (0.35 to 1.55)
    tumour extent  serosa or beyond   531 patients 263 deaths  HR 0.68 (0.53 to 0.87)
                   interaction: chi2 = 0.06, p = 0.813, Holm over the five tests 1.00
    obstruction    no                 502 patients 231 deaths  HR 0.69 (0.53 to 0.90)
    obstruction    yes                117 patients  60 deaths  HR 0.71 (0.42 to 1.19)
                   interaction: chi2 = 0.00, p = 0.962, Holm over the five tests 1.00
```

![Subgroups](images/e2e_ct_colon_subgroups.png)

The forest plot shows each subgroup's hazard ratio with its interval, the squares sized by the number of deaths, and the overall result as a diamond. Every interval overlaps the overall 0.69. The sex interaction reaches p = 0.042, and a reader looking for news would report that the treatment works for men only. That would be a mistake:
- **Five tests were run.** By chance alone, one of five tests falls below 0.05 with probability 23%. Holm's correction gives 0.21.
- **The interval for women** (0.63 to 1.19) includes the overall effect.
- **No biological reason** was stated before the trial.

Subgroup analyses are for consistency, and here the effect is consistent. A subgroup claim needs a hypothesis stated in advance and a trial designed to test it.

### Power: how large did the trial have to be?

The power of the log-rank test depends on the number of events, not of patients. `power_logrank` uses Schoenfeld's formula: with d deaths split evenly between two arms, log HR is estimated with variance 4 / d.

```odin
t.power_075 = st.power_logrank(0.75, d)
t.hr_80, _ = st.solve_power_logrank(events = d, power = 0.8)
t.need_obs, _ = st.solve_power_logrank(hazard_ratio = t.death.cox.hazard_ratios[1], power = 0.9)
t.need_075, _ = st.solve_power_logrank(hazard_ratio = 0.75, power = 0.9)
```

```
  power: 291 deaths among 619 patients of the two arms; power for HR 0.75 was 69%; HR 0.72 detected with 80% power
  a new trial needs 305 deaths for the observed HR 0.69 with 90% power, 508 for HR 0.75 (about 1081 patients at this trial's death rate)
```

The comparison of the combination with observation had 291 deaths: enough to detect a hazard ratio of 0.72 with 80% power. The observed 0.69 was just inside its reach. A new trial expecting a smaller benefit, 0.75, would need 508 deaths for 90% power: about 1081 patients with this trial's follow-up, where 47% of the patients died.

## 4. A trial that did not: D-penicillamine in PBC

### No effect

`pbc_trial.odin` repeats the analysis of section 3 on the 312 PBC trial patients, with death as the endpoint:

```
3. PBC: D-penicillamine against placebo
  312 patients: 154 placebo, 158 D-penicillamine; 125 deaths, 19 transplants
    placebo           60 deaths, median survival 9.4 years, alive after 10 years 45.7% (35.2 to 59.5)
    D-penicillamine   65 deaths, median survival 9.0 years, alive after 10 years 42.5% (32.2 to 56.1)
  log-rank: chi2 = 0.102, p = 0.75; hazard ratio D-penicillamine/placebo 1.06 (0.75 to 1.50)
```

The curves cross and recross; p = 0.75. The drug is not effective.

### What "no effect" means

A p-value of 0.75 does not show that the drug is useless. It shows that the data are compatible with no effect. The question is which effects they rule out:

```odin
t.rmst, _ = st.rmst_test(years, died, arm, tau = 10)
d := f64(t.deaths[0] + t.deaths[1])
t.hr_80, _ = st.solve_power_logrank(events = d, power = 0.8)
t.power_075 = st.power_logrank(0.75, d)
t.need_075, _ = st.solve_power_logrank(hazard_ratio = 0.75, power = 0.8)
```

```
  mean years alive within 10: placebo 7.28, D-penicillamine 7.15; difference -0.14 (-0.94 to 0.66), p = 0.74
  with 125 deaths the trial detected HR 0.61 (or 1.65) with 80% power; for HR 0.75 its power was 36%, and 380 deaths would be needed
```

- **The interval of the hazard ratio,** 0.75 to 1.50, rules out large benefits and large harms. A 25% reduction in the hazard remains possible.
- **The restricted mean** over 10 years differs by −0.14 years, with an interval from −0.94 to +0.66: the drug could still add up to 8 months of life in 10 years, or take away 11.
- **The trial was too small for modest effects.** With 125 deaths it had 80% power only for a hazard ratio of 0.61 or 1.65, and 36% power for 0.75. A trial with that goal would have needed 380 deaths.

These RMST numbers are those of the survRM2 package's documentation, which uses this trial as its example.

### Competing risks: transplants

19 trial patients received a liver transplant. After a transplant the course of the disease is no longer natural, so the transplant ends the observation of death from PBC. Treating transplants as censorings assumes that the transplanted patients would have died at the same rate as the others. They were transplanted because they were very ill, so that assumption is wrong. The transplant is a competing risk: it prevents the event of interest.

`cumulative_incidence` estimates, for each cause, the probability of having failed from it by time t, with the other cause acting as a competitor, and runs Gray's test of equal curves per arm:

```odin
t.cif, _ = st.cumulative_incidence(years, cause, {group = arm})
for &c in t.cif.curves {
	f, _ := st.cif_at(&c, 10)
	t.cif10[c.cause - 1][c.group] = f
}
```

```
  competing risks, cumulative incidence after 10 years:
    placebo          death 51.4%, transplant 8.2%
    D-penicillamine  death 54.2%, transplant 7.6%
    Gray's test, death: chi2 = 0.067, p = 0.80
    Gray's test, transplant: chi2 = 0.019, p = 0.89
    both arms: death by 10 years 53.0%; 1 - Kaplan-Meier with transplants censored says 56.1%
```

![Cumulative incidence of death and transplant](images/e2e_ct_pbc_incidence.png)

Neither death nor transplant differs between the arms. One minus the Kaplan-Meier curve, with transplants censored, puts the 10-year risk of death at 56.1%. That is the risk in a world without transplants. The cumulative incidence, 53.0%, is the share of patients who actually died within 10 years.

## 5. The Mayo model

The PBC trial followed its patients carefully, with laboratory values at entry and regular visits. Its data became the basis of the Mayo risk score, which estimates a patient's survival from five measurements. `mayo.odin` rebuilds the model on the 312 trial patients and tests it on the 104 patients outside the trial who have all five values (2 lack a prothrombin time).

### The shape of bilirubin's effect

Bilirubin, a breakdown product of the blood that a failing liver no longer clears, ranges from 0.3 to 28 mg/dl in these patients. Should it enter the model as measured, or on the log scale? The martingale residuals of a model without covariates answer this without a model for bilirubin. For each patient, the residual is the number of deaths (0 or 1) minus the expected number, the Nelson-Aalen cumulative hazard at the patient's time. Smoothed against a covariate, the residuals trace the shape of its effect:

```odin
na, _ := st.nelson_aalen(tr.years, tr.died, allocator = ta)
for i in 0 ..< tr.n {
	h := 0.0
	for t, r in na.time {if t <= tr.years[i] {h = na.cumhaz[r]}}
	mart[i] = (1 if tr.died[i] else 0) - h
}
m.smooth, _ = st.lowess(tr.bili, mart)
```

```
4. The Mayo model
  bilirubin: lowess of the martingale residuals (above 0 = more deaths than average)
    0.5 mg/dl: -0.47 1 mg/dl: -0.33 2 mg/dl: +0.04 4 mg/dl: +0.32 8 mg/dl: +0.58 16 mg/dl: +0.81 25 mg/dl: +0.98
    Cox with bilirubin alone: AIC 1197.3 as measured, 1148.8 on the log scale
```

![Martingale residuals against bilirubin](images/e2e_ct_mayo_bilirubin.png)

Every doubling of bilirubin from 1 to 16 mg/dl adds about the same amount (+0.37, +0.28, +0.26, +0.23): the effect is close to linear in log bilirubin. The chart shows the curve a + b log(bilirubin) fitted to the smooth, and the AIC prefers the log scale by 48 points. Albumin and prothrombin time enter on the log scale as well, as in the published model.

### The model

```odin
m.cox, _ = st.cox_ph(tr.years, tr.died, tr.x, MAYO_NAMES)
m.zph, _ = st.cox_zph(&m.cox)
```

```
  the Mayo model on the 312 trial patients:
    age              coef   0.033  se 0.009  HR   1.03 (1.02 to 1.05)  p = 0.00012
    edema            coef   0.786  se 0.299  HR   2.19 (1.22 to 3.94)  p = 0.0086
    log bilirubin    coef   0.880  se 0.099  HR   2.41 (1.99 to 2.93)  p = 5e-19
    log albumin      coef  -3.060  se 0.724  HR   0.05 (0.01 to 0.19)  p = 2.4e-05
    log prothrombin  coef   3.014  se 1.024  HR  20.37 (2.74 to 151.55)  p = 0.0032
    a doubling of bilirubin multiplies the hazard by 1.84; LR chi2 = 199.3 on 5 df
    proportional hazards (cox.zph): age p = 0.450; edema p = 0.038; log bilirubin p = 0.219; log albumin p = 0.696; log prothrombin p = 0.021; GLOBAL p = 0.061
```

The hazard ratios of the log-scale variables are per unit of the log: a factor of e (2.7) in the measurement. The hazard ratio of 20 for prothrombin time looks huge, but prothrombin times vary little (9 to 17 seconds), so one unit of log prothrombin is a range the data barely cover. A doubling of bilirubin multiplies the hazard by 2^0.880 = 1.84. Edema is coded 0 (none), 0.5 (untreated, or resolved with diuretics) and 1 (despite diuretics).

The proportional-hazards tests flag edema (p = 0.038) and prothrombin time (p = 0.021): their effects weaken over the years of follow-up. The global test is not significant (p = 0.061). For a score that ranks patients by risk this is acceptable. For survival probabilities many years ahead, the score would overstate the influence of these two values.

### Validation outside the trial

A model always fits the data it was estimated on better than new data. The 104 patients outside the trial are an honest test: the example computes their linear predictor xᵀβ with the trial's coefficients, and measures how well it orders their deaths with `concordance_index`:

```odin
m.c_valid, _ = st.concordance_index(m.valid.years, m.valid.died, m.valid.lp)
m.cuts[0], _ = st.quantile(m.train.lp, 1.0 / 3)
m.cuts[1], _ = st.quantile(m.train.lp, 2.0 / 3)
```

The concordance is the share of comparable pairs of patients in which the one who died first had the higher risk score: 0.5 is chance, 1 a perfect ordering. The risk groups split the trial patients into thirds of their scores, and apply the same cut-offs to the others:

```
  validation on 104 patients outside the trial (2 without a prothrombin time left out):
    concordance: 0.844 on the trial patients, 0.786 on the others
    low risk     alive after 5 years: trial 97% (94 to 100), others 95% (87 to 100) of 21
    medium risk  alive after 5 years: trial 86% (79 to 94), others 82% (70 to 97) of 43
    high risk    alive after 5 years: trial 30% (22 to 41), others 39% (25 to 60) of 40
```

![Survival by risk group](images/e2e_ct_mayo_validation.png)

The concordance drops from 0.84 to 0.79 on new patients, which is still a strong separation. The three groups keep their order: 95%, 82% and 39% alive after 5 years. The patients outside the trial were sicker on average: only 21 of them fall in the low-risk third of the trial's scores, and 40 in the high-risk third. The validation group is small, so its intervals are wide.

### Accelerated failure time models

The Cox model leaves the baseline hazard unspecified. A parametric model assumes a distribution for the survival time and models log T directly, so its coefficients act on time: exp(coefficient) multiplies the survival time. `survreg` fits three distributions with the same predictors:

```odin
status := make([]int, tr.n, ta)
for d, i in tr.died {status[i] = st.SURV_EVENT if d else st.SURV_RIGHT_CENSORED}
dists := [3]st.Survreg_Dist{.Weibull, .Log_Normal, .Log_Logistic}
for d, k in dists {
	m.aft[k], _ = st.survreg(tr.years, status, tr.x, MAYO_NAMES, {dist = d})
}
```

```
  accelerated failure time models:
    Weibull       AIC 714.7; a doubling of bilirubin multiplies the survival time by 0.69 (0.64 to 0.75)
    log-normal    AIC 715.9; a doubling of bilirubin multiplies the survival time by 0.68 (0.62 to 0.75)
    log-logistic  AIC 708.3; a doubling of bilirubin multiplies the survival time by 0.69 (0.63 to 0.75)
    Cox AIC 1090.6 (partial likelihood, not comparable with the above)
```

All three distributions agree: a doubling of bilirubin shortens the remaining survival time by about 31%. The log-logistic model fits best by AIC. With its fitted scale (0.47, below 1) its hazard first rises, then falls. The Cox model's AIC rests on the partial likelihood, which is not the likelihood of the times, so it cannot be compared with the other three.

## 6. The latest laboratory values

The trial patients returned for visits, a median of 5 per patient, and their laboratory values changed as the disease progressed. A Cox model on (start, stop] rows uses the latest values at every time. Each interval between two visits becomes a row with the values of the visit that opens it, and the last row ends at death or the end of follow-up:

```odin
for k in i ..< j {
	a := v.day[k]
	b := v.day[k + 1] if k + 1 < j else v.futime[k]
	// a visit on the last day of follow-up gives no interval
	if !(b > a) {continue}
	append(&start, a)
	append(&stop, b)
	append(&event, k + 1 == j && v.died[k])
	vals := values(v, k)
	for c in 0 ..< 5 {append(&x[c], vals[c])}
}
...
f.current, _ = st.cox_ph(stop[:], event[:], xs, MAYO_NAMES, {entry = start[:]})
```

The model with the values at entry is fitted on the same table, one row per patient. `pbcseq` was compiled later than `pbc`: its follow-up differs for 182 patients (longer for 177), its outcome for 25, and 17 edema values at entry differ. The entry-value model here therefore differs a little from that of section 5. Both models of this section use the same follow-up, so they differ only in which values they use.

```
5. Follow-up visits
  1945 visits of 312 patients (median 5 per patient) give 1945 (start, stop] rows
                       values at entry          latest values
    age              HR   1.04 (1.02 to  1.06)   HR   1.05 (1.03 to  1.07)
    edema            HR   1.81 (1.05 to  3.10)   HR   2.24 (1.42 to  3.53)
    log bilirubin    HR   2.35 (1.93 to  2.85)   HR   2.96 (2.38 to  3.68)
    log albumin      HR   0.09 (0.02 to  0.37)   HR   0.02 (0.01 to  0.06)
    log prothrombin  HR  75.86 (9.70 to 593.21)   HR  17.26 (5.00 to 59.53)
    doubling of bilirubin: hazard x 1.81 at entry, x 2.12 with the latest value
    LR chi2 on 5 df: 211.0 at entry, 474.2 with the latest values; concordance 0.838 and 0.908
    proportional hazards, latest values: global p = 0.021
```

With the latest values, the likelihood-ratio χ² more than doubles and the concordance rises from 0.84 to 0.91. A value measured last month says more about the coming months than one measured years ago. Bilirubin, albumin and edema weigh more with their latest values (bilirubin ×2.12 per doubling instead of ×1.81); prothrombin time weighs less.

The two models answer different questions. The entry model predicts a patient's future from one visit. The latest-value model describes the current risk and has to be updated at each visit; it cannot predict survival years ahead, because it would need the future laboratory values. Proportional hazards are rejected here (p = 0.021). The effects of current values change over the course of the disease, as those of edema and prothrombin time did in section 5.

## 7. The report

`report.odin` writes the five charts above, three HTML tables and an Excel workbook (`exporter.html_write`, `exporter.xlsx_save` on DataFrames built with `core.df_from`):

| File | Contents |
|---|---|
| `colon_survival.png`, `colon_subgroups.png` | the Kaplan-Meier curves and the forest plot of section 3 |
| `pbc_incidence.png` | the cumulative incidences of section 4 |
| `mayo_bilirubin.png`, `mayo_validation.png` | the martingale residuals and the risk groups of section 5 |
| `colon.html` | both colon endpoints per arm: events, 5-year survival with interval, hazard ratio |
| `subgroups.html` | the subgroup hazard ratios and interaction p-values |
| `mayo_model.html` | the Cox coefficients with the values at entry and the latest values, and the Weibull coefficients |
| `pbc_patients.xlsx` | every PBC patient with complete values: cohort, follow-up, bilirubin, risk score and risk group |

The Kaplan-Meier curves are drawn as steps by `plot.multi_line_png`: each event time adds two points, one at the old level and one at the new. The forest plot is `plot.forest_png`, the same procedure that draws meta-analyses, with the hazard ratios, their intervals, the deaths as weights and the overall result as the summary diamond.

## 8. Things to try

Each of these is a small change in one file:
- **Recurrence and death together:** the colon patients who die after a recurrence have both events. Fit a Cox model for death with recurrence as a time-varying covariate (two (start, stop] rows per patient who recurred) to see how much a recurrence raises the hazard of death.
- **Time-varying effects in the colon model:** split each patient's follow-up at 2 years and give the prognostic factors a separate coefficient after that; `cox_zph` should no longer object.
- **Fine-Gray regression:** `fine_gray` with the Mayo variables for death and for transplant shows which patients were transplanted rather than dying.
- **Another τ:** the restricted mean survival time over 3 or 8 years in `colon.odin`; the gain grows with τ as the curves separate further.
- **The published Mayo score:** the coefficients in Dickson et al. (1989) are close to those fitted here. Compute the published score for the 104 validation patients and compare its concordance.

## 9. Validation

Every number in the output above was recomputed independently in Python, from the same CSV files:

| Quantity | Reference | Agreement |
|---|---|---|
| Kaplan-Meier at 5 and 10 years with intervals, medians | statsmodels `SurvfuncRight` | all printed digits |
| log-rank tests | statsmodels `survdiff` | all printed digits |
| Cox fits (colon, Mayo, subgroups, interactions) | statsmodels `PHReg` (Efron) | all printed digits |
| Cox fit on (start, stop] rows | a NumPy Efron fit with R's risk sets (entry < t ≤ stop) | all printed digits |
| `cox_zph` tests | R's score test written in NumPy (Efron information, Kaplan-Meier transform) | all printed digits |
| concordance, validation concordance | all pairs counted in Python | all printed digits |
| restricted mean survival times | the area under statsmodels' Kaplan-Meier curve, survRM2's variance; survRM2's published PBC output | all printed digits |
| power, events, detectable hazard ratios | Schoenfeld's formula with SciPy, roots by `brentq` | all printed digits |
| cumulative incidence | the Aalen-Johansen estimator in NumPy | all printed digits |
| martingale residuals, lowess | NumPy, statsmodels `lowess` with R's delta | all printed digits |
| AIC of bilirubin as measured | a direct maximisation of the partial likelihood | all printed digits |
| Weibull, log-normal, log-logistic fits | maximum likelihood with SciPy, numerical Hessian | all printed digits |

Gray's test was not recomputed here: its implementation is checked against cmprsk's own outputs in `stats_survival_more_test`. statsmodels' `PHReg` with entry times gives a slightly different fit on the (start, stop] rows (likelihood-ratio χ² 473.0 against 474.2). It counts a row as at risk at time t when the row starts exactly at t. 85 rows start at another patient's death time. R's `coxph` and wotan exclude such rows, and the NumPy fit with that rule reproduces wotan's numbers.

The new procedures behind sections 3 to 5 (`rmst_test`, `km_rmst`, `power_logrank`, `solve_power_logrank`, `concordance_index`) are validated against high-precision references in `stats_survival_more_test` and `stats_power_test` ([stats guide, section 41](stats_guide.md#41-accuracy-and-validation)).

## 10. The packages used

| Stage | Package | Procedures |
|---|---|---|
| data | `net`, `importer`, `core` | `download_file`, `try_csv_load_from_string`, `column`, `column_at_numeric`, `column_at_string` |
| colon | `stats` | `kaplan_meier`, `logrank_test`, `p_adjust`, `cox_ph`, `cox_zph`, `rmst_test`, `chi_squared_sf`, `power_logrank`, `solve_power_logrank` |
| PBC trial | `stats` | `kaplan_meier`, `km_survival_at`, `logrank_test`, `cox_ph`, `rmst_test`, `power_logrank`, `solve_power_logrank`, `cumulative_incidence`, `cif_at` |
| Mayo model | `stats` | `nelson_aalen`, `lowess`, `cox_ph`, `cox_zph`, `concordance_index`, `quantile`, `kaplan_meier`, `survreg` |
| follow-up | `stats` | `cox_ph` with `entry`, `cox_zph`, `median` |
| report | `plot`, `exporter`, `core` | `multi_line_png`, `forest_png`, `html_write`, `xlsx_save`, `df_from`, `column_from_*` |
