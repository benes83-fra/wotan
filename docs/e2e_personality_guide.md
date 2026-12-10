# End-to-end example: does a personality questionnaire measure what it claims?

This example checks a psychological test from start to finish with Wotan, on the real answers of 19 719 people. The test is a 50-statement Big Five questionnaire, built to measure five personality traits with ten statements each: Extraversion, Neuroticism, Agreeableness, Conscientiousness and Openness. The example asks the questions a psychometrician would ask of any such test:

1. **Data:** are the answers usable? Skipped statements, people who did not read the statements, impossible ages.
2. **Structure:** how many traits do the answers really contain? Parallel analysis, Velicer's MAP test, and the fit of factor models with 1 to 8 factors.
3. **Factors:** do the statements group into the five traits they were written for? Factor loadings, reverse-worded statements, correlated traits, a replication on two halves of the sample, and a check by cluster analysis.
4. **Reliability:** how precisely does each scale measure its trait? Cronbach's alpha and McDonald's omega.
5. **Groups:** how do women and men differ, and how do the traits change with age? t-tests, effect sizes, MANOVA, discriminant analysis and loess curves.
6. **Report:** charts, HTML tables and an Excel workbook.

The program is in [`examples/personality`](../examples/personality), one file per stage. Each section below shows the important code and the real output of a run on 2026-12-10.

The results, in short:
- **The test works as designed.** Five factors reproduce the five traits: every one of the 50 statements loads most on its own trait, the solution replicates almost perfectly on two random halves of the sample (congruence 0.999), and a cluster analysis that knows nothing about factors puts all 50 statements with their own trait.
- **The data find the reverse-worded statements on their own.** The test words 18 statements against the trait ("I don't talk a lot" for Extraversion). The signs of the loadings identify exactly those 18, without a scoring key.
- **Statistical criteria ask for more than five factors, and that is not a reason to keep them.** With almost 20 000 people, parallel analysis keeps 7 factors and the fit keeps improving up to 8. The two factors after the fifth are a "vocabulary" facet of Openness and a factor made only of reverse-worded statements from different traits: the wording of the statements, not a trait.
- **The scales are reliable** (alpha 0.79 to 0.89), and alpha and omega agree to 0.01: the ten statements of each scale load about equally.
- **Women and men differ, but the groups overlap widely.** Women score higher on Agreeableness (d = 0.45) and Neuroticism (d = 0.35), lower on Openness (d = −0.21). All five traits together tell a person's gender only 4.4 percentage points better than always guessing "woman".
- **Older people are more agreeable, more conscientious and less neurotic.** From 18 to 60, Neuroticism falls by half a point on the 1-to-5 scale, a well-known pattern called the maturity principle.

## Contents

1. [Running the example](#1-running-the-example)
2. [The data](#2-the-data)
3. [How many factors?](#3-how-many-factors)
4. [Five factors](#4-five-factors)
5. [Reliability](#5-reliability)
6. [Women and men, young and old](#6-women-and-men-young-and-old)
7. [The report](#7-the-report)
8. [Things to try](#8-things-to-try)
9. [Validation](#9-validation)
10. [The packages used](#10-the-packages-used)

## 1. Running the example

From the repository root:

```sh
odin run examples/personality -o:speed
```

- **Network:** the program downloads the data (a 0.5 MB zip archive) from openpsychometrics.org on every run. Without a connection it stops after step 1 with a message, and does not invent data.
- **Time:** about 20 seconds on the test machine (Ryzen 7 6800H). Nearly all of it goes to the maximum-likelihood factor analyses of the 19 692 × 50 answers; the 100 simulated data sets of the parallel analysis take under 2 seconds.
- **Output:** the charts, three HTML tables, an Excel workbook and the downloaded archive go to `examples/personality/output/`.

The data set no longer changes, and the random numbers (parallel analysis, split halves, training and test split) come from fixed seeds, so every run gives the same output.

## 2. The data

The [Open-Source Psychometrics Project](https://openpsychometrics.org/_rawdata/) publishes the answers to its online tests. This file holds the answers to a Big Five test of the [International Personality Item Pool](https://ipip.ori.org/) from about 2012: 50 statements rated from 1 (disagree) to 5 (agree), with 0 for a skipped statement, plus age, gender, native language, country and a few others.

`net.download_file` fetches the archive, `zip_min.zip_read_file` unpacks the table from it, and `importer.try_csv_load_from_string` reads it with a tab as separator:

```odin
if !net.download_file(DATA_URL, zip_path) {
	fmt.printfln("could not download %s (no network?)", DATA_URL)
	return
}
bytes, read_ok := zip.zip_read_file(zip_path, DATA_ENTRY, context.allocator)
df, csv_ok := im.try_csv_load_from_string(string(bytes), sep = '\t')
```

Three cleaning rules follow, each counted:
- **Skipped statements:** a row with an answer outside 1..5 is dropped. Factor analysis needs complete rows.
- **Straight-liners:** people who gave the same answer to all 50 statements did not read them. Half of the statements are worded against the other half within a trait, so a real person cannot agree with all of them. Such rows are dropped.
- **Ages:** the form asked for the age as free text. Values from 100 up are treated as unknown. Many of them are clearly birth years (1985, say), but the example does not guess.

```
1. Data
  19719 people answered; dropped 1 with a skipped statement and 26 straight-liners (the same answer to all 50)
  19692 people left; 83 ages from 100 up treated as unknown (73 of them look like birth years)
```

The sample is large but not representative. The people found the test online and chose to take it: 61% are women, half are 22 or younger, and 44% are in the United States. The results describe this sample. A comparison of women and men, or of age groups, assumes that the people who chose to take the test differ in the same way in every group.

## 3. How many factors?

The test was written for five traits. Factor analysis can check that: if the answers to the 50 statements come from five underlying traits, the 50 × 50 correlation matrix of the answers is explained by five factors plus noise. But "explained" needs a criterion, and the usual ones disagree. The example computes four of them.

### Eigenvalues against random data

The eigenvalues of the correlation matrix measure how much of the total variance each successive direction carries. Even random, uncorrelated data give eigenvalues above 1 for the first few directions, by chance. **Parallel analysis** (Horn 1965) therefore simulates data sets of the same size from uncorrelated normal variables, and keeps the factors whose eigenvalue is larger than the simulated one (here larger than its 95th percentile over 100 simulations):

```odin
state := rand.create(SEED)
context.random_generator = rand.default_random_generator(&state)
res.pa, _ = st.parallel_analysis(s.items, {iterations = PA_ITERATIONS})
res.mapt, _ = st.map_test(s.items)
```

![Eigenvalues against random data](images/e2e_pers_scree.png)

```
  eigenvalues of the item correlations against random data (parallel analysis):
    #   observed  random 95%   principal axis  random 95%
    1     8.069     1.105        7.533          0.108
    2     4.611     1.094        4.077          0.097
    3     3.750     1.087        3.148          0.090
    4     3.549     1.081        2.956          0.084
    5     2.762     1.075        2.177          0.078
    6     1.522     1.071        0.919          0.074
    7     1.304     1.067        0.693          0.070
    8     1.057     1.063        0.517          0.066
    9     0.969     1.059        0.366          0.061
  factors to keep: parallel analysis 7 (components), 20 (principal axes); MAP 6 (squared), 7 (4th power)
```

The first five eigenvalues stand far above the rest: the clear drop after the fifth is the five traits. But with 19 692 people, the simulated eigenvalues hardly differ from 1 (or, for principal axes, from 0), so any small systematic pattern counts. Parallel analysis keeps 7 factors on the components and 20 on the principal axes. **Velicer's MAP test** removes one principal component after another and watches the average squared partial correlation between the statements, which falls while common variance is removed and rises once only noise is left. It stops at 6, or 7 with fourth powers.

### The fit of factor models

`stats.factanal` fits a maximum-likelihood factor model with k factors and reports Bartlett's χ² test of fit, and the fit indices that are read when the test is hopeless:

```odin
for k in 1 ..= MAX_FACTORS {
	fa, ok := st.factanal(s.items, k, {}, context.temp_allocator)
	// fa.statistic, fa.rmsea, fa.rmsea_low, fa.rmsea_high, fa.tli, fa.cfi, fa.bic
}
```

```
  maximum-likelihood factor models:
    k   chi-square    dof   RMSEA [90% CI]           TLI     CFI     BIC
    1       254044   1175   0.1045 [0.1042, 0.1049]   0.295   0.323      242426
    2       184423   1126   0.0909 [0.0906, 0.0913]   0.466   0.510      173289
    3       133766   1078   0.0791 [0.0787, 0.0794]   0.597   0.645      123107
    4        93503   1031   0.0675 [0.0671, 0.0679]   0.706   0.753       83308
    5        57450    985   0.0540 [0.0536, 0.0543]   0.812   0.849       47711
    6        46056    940   0.0494 [0.0490, 0.0498]   0.843   0.879       36761
    7        37777    896   0.0457 [0.0453, 0.0461]   0.865   0.901       28917
    8        28996    853   0.0409 [0.0405, 0.0413]   0.892   0.925       20562
  BIC is lowest at k = 8, the largest model tried
```

Every model is rejected by the χ² test (p is 0 to machine precision), which says only that no model of real data fits exactly. The indices measure how far off each model is:
- **RMSEA** is the misfit per degree of freedom; below about 0.05 is usually read as a close fit. Five factors are at 0.054, six at 0.049.
- **TLI and CFI** compare the model with one in which the statements are uncorrelated; 0.95 is the usual threshold for a good fit. No model up to eight factors reaches it. The five traits are not all the structure in the answers: statements also share wording and content beyond their trait.
- **BIC** penalises each parameter by the logarithm of n, but at n = 19 692 the improvement in χ² outweighs the penalty all the way to eight factors.

The fit indices are fields of `Factanal_Result` ([stats guide, section 40](stats_guide.md#factor-analysis)).

### What are the extra factors?

The criteria leave a choice between 5 and about 8 factors. The example looks at what the 7-factor model adds. For each of its factors, `stats.factor_congruence` measures how similar it is to the most similar factor of the 5-factor model. The factors without a match (congruence below 0.9) are listed with their five strongest statements:

```odin
cg, _ := st.factor_congruence(f7.loadings, f5.loadings, N_ITEMS, context.temp_allocator)
```

```
  the factors of the 7-factor model that the 5-factor model does not have:
    best congruence with the five 0.72; strongest items: O8 +0.73 O1 +0.72 O7 +0.29 O2 -0.24 O9 +0.19
    best congruence with the five 0.09; strongest items: N2 +0.30 A1 +0.26 O4 +0.25 N4 +0.22 E6 +0.22
```

- The first is **"I use difficult words" (O8) and "I have a rich vocabulary" (O1)**: a narrow facet that splits off Openness. Two statements about the same thing correlate more than the trait explains.
- The second has weak loadings from four different traits, and all five of its statements are worded against their trait: "I am relaxed most of the time" (N2), "I feel little concern for others" (A1), "I am not interested in abstract ideas" (O4), "I seldom feel blue" (N4), "I have little to say" (E6). This is a **method factor**: some people answer reverse-worded statements differently from straight ones, whatever the trait. It is a known effect in questionnaires, not a sixth trait.

Neither is a new trait, so the rest of the example keeps five factors. The statistical criteria are right that there is more structure, and wrong as a rule for how much of it to interpret.

## 4. Five factors

`stats.factanal(s.items, 5)` fits the model with five factors, rotated by varimax towards simple structure, where each statement loads on as few factors as possible. Factors come in no particular order, so the example names each one after the trait whose ten statements load on it most (`factor_order` in `factors.odin`), and turns its sign so that most of its own statements load positively.

![Varimax loadings](images/e2e_pers_loadings.png)

```
  varimax loadings, factors named after the trait whose statements load on them:
    statement                                                   E      N      A      C      O
    E1  I am the life of the party.                             +0.67 -0.06 +0.06 +0.01 +0.04
    E2  I don't talk a lot.                                     -0.68 +0.00 -0.12 +0.02 -0.04
    E3  I feel comfortable around people.                       +0.66 -0.26 +0.26 +0.13 -0.02
    N1  I get stressed out easily.                              -0.11 +0.67 +0.06 -0.03 -0.08
    N2  I am relaxed most of the time.                          +0.11 -0.50 +0.02 -0.04 +0.07
    ...
    O3  I have a vivid imagination.                             +0.03 +0.10 +0.06 -0.08 +0.53
  statements loading most on another trait's factor (0):
  reverse-keyed by the sign of their loading (18): E2 E4 E6 E8 E10 N2 N4 A1 A3 A5 A7 C2 C4 C6 C8 O2 O4 O6
```

The program prints three statements per trait; the chart and `statements.html` have all 50.

- **Simple structure:** every statement loads most on its own trait's factor, mostly between 0.5 and 0.8, and mostly below 0.3 on the others. A few statements also touch a second trait. "I am interested in people" (A2) loads 0.53 on Agreeableness and 0.35 on Extraversion.
- **Reverse keying:** 18 statements load negatively on their own factor: "I don't talk a lot" is the opposite of Extraversion. These are exactly the 18 statements that the published scoring key of the IPIP reverses, found here from the data alone. The scales in section 5 reverse them (6 − answer).

### Correlated traits

Varimax keeps the factors uncorrelated, which is a convenience, not a finding. A **promax** rotation lets them correlate. It is the same model, rotated obliquely: `factanal(s.items, 5, {rotation = {method = .Promax}})`, with the factor correlations in `phi`:

```
  promax factor correlations:
          E      N      A      C      O
    E  +1.00  -0.32  +0.29  +0.10  +0.19
    N  -0.32  +1.00  -0.09  -0.30  -0.12
    A  +0.29  -0.09  +1.00  +0.21  +0.16
    C  +0.10  -0.30  +0.21  +1.00  +0.11
    O  +0.19  -0.12  +0.16  +0.11  +1.00
```

The traits are distinct but not independent. Extraverted people tend to be less neurotic (−0.32) and more agreeable (0.29), and conscientious people less neurotic (−0.30). This pattern is often reported for Big Five questionnaires.

### Does the structure replicate?

A structure found in one sample could be an accident of that sample. The example splits the people at random into two halves of 9 846, analyses each half separately, and compares the factors with Tucker's congruence coefficient (1 = the same loadings up to a factor):

```odin
fa1, _ := st.factanal(h1, 5, {}, ta)
fa2, _ := st.factanal(h2, 5, {}, ta)
cg, _ := st.factor_congruence(fa1.loadings, fa2.loadings, N_ITEMS, ta)
```

```
  two random halves, congruence factor by factor: E 0.999 N 0.999 A 0.999 C 0.999 O 0.999
```

Congruence above 0.95 is usually read as "the same factor". At 0.999 the five factors are, for practical purposes, identical in both halves.

### A second method: clustering the statements

Factor analysis assumes a model. Hierarchical clustering does not: it groups the statements by how strongly they correlate, whatever the sign. The distance between two statements is 1 − |r|, and average linkage joins the closest groups step by step. Cut into five clusters:

```odin
hc, _ := st.hclust(d, .Average, nil, ta)
groups, _ := st.cutree(&hc, 5, ta)
```

```
  clustering the statements by correlation alone (average linkage, 1 - |r|, 5 clusters): 50 of 50 with their own trait
```

All 50 statements land in the cluster of their own trait.

## 5. Reliability

Each trait's score is the mean of its ten statements, after reversing the reverse-keyed ones. How much of the variation in such a score is the trait, and how much is noise? **Cronbach's alpha** answers under the assumption that all ten statements measure the trait equally well. **McDonald's omega** drops that assumption: it fits a one-factor model to the ten statements and takes the share of the score's variance that the factor and the other common variance explain (`omega_t`), or that the factor alone explains (`omega_h`):

```odin
al, _ := st.cronbach_alpha(scale, 0.95, ta)
om, _ := st.mcdonald_omega(scale, 1, ta)
```

```
4. Reliability
    scale              mean   sd    alpha [95% Feldt]     omega_t  omega_h  weakest statement (r with the rest; alpha without it)
    Extraversion       3.01  0.92  0.893 [0.891, 0.895]   0.894    0.892    E8 "I don't like to draw attention to myself." (0.52; 0.890)
    Neuroticism        3.10  0.86  0.869 [0.867, 0.872]   0.871    0.864    N4 "I seldom feel blue." (0.35; 0.875)
    Agreeableness      3.85  0.71  0.832 [0.829, 0.836]   0.842    0.840    A3 "I insult people." (0.35; 0.835)
    Conscientiousness  3.35  0.73  0.813 [0.810, 0.817]   0.814    0.812    C3 "I pay attention to details." (0.35; 0.810)
    Openness           3.91  0.62  0.794 [0.790, 0.798]   0.798    0.791    O9 "I spend time reflecting on things." (0.27; 0.797)
```

- **All five scales are reliable**, from 0.79 (Openness) to 0.89 (Extraversion). Above 0.8 is the usual standard for research use.
- **Alpha and omega agree within 0.01.** Alpha underestimates reliability when the statements measure the trait unequally. Here they measure it about equally, so alpha's simpler assumption costs almost nothing. The intervals are narrow because n is large.
- **The weakest statement** of each scale is the one that correlates least with the rest. Leaving out "I seldom feel blue" (N4) would raise Neuroticism's alpha from 0.869 to 0.875: it asks about sadness, while most of the other statements ask about stress, mood swings and irritability. Openness has the weakest statements overall ("I spend time reflecting on things": 0.27).

## 6. Women and men, young and old

### Five tests, one per trait

For each trait, `stats.t_test_two_sample` (Welch's test, which does not assume equal variances) compares women and men, and `stats.smd_two_sample` gives Cohen's d, the difference in standard deviations, with a confidence interval. With five tests the p-values are adjusted for multiple testing with Holm's method (`stats.p_adjust`):

```odin
gt.t, _ = st.t_test_two_sample(xf, xm) // women minus men
gt.d, _ = st.smd_two_sample(xf, xm)
// ...
adj, _ := st.p_adjust(p, .Holm, ta)
```

```
  women (11981) and men (7588), scale means 1..5:
    trait              women  men    difference [95% CI]      t       Holm p     Cohen's d [95% CI]
    Extraversion       3.05   2.95   +0.098 [+0.072, +0.125]      7.3   6.4e-13    +0.11 [+0.08, +0.14]
    Neuroticism        3.21   2.91   +0.297 [+0.272, +0.321]     23.7   1.5e-121    +0.35 [+0.32, +0.38]
    Agreeableness      3.97   3.66   +0.311 [+0.291, +0.332]     29.9   3.5e-190    +0.45 [+0.42, +0.48]
    Conscientiousness  3.37   3.32   +0.042 [+0.021, +0.063]      3.9   8.3e-05    +0.06 [+0.03, +0.09]
    Openness           3.86   3.99   -0.132 [-0.149, -0.114]    -14.6   2.4e-47    -0.21 [-0.24, -0.18]
```

![Women minus men](images/e2e_pers_gender.png)

All five differences are significant, which with 19 569 people says little: even a difference of 0.06 standard deviations (Conscientiousness) is detected. The effect sizes carry the information. Women score higher on Agreeableness (d = 0.45) and Neuroticism (0.35), and lower on Openness (−0.21); the other two differences are small. The differences in Neuroticism and Agreeableness match, in direction and size, those of large cross-cultural studies. Even the largest difference, d = 0.45, means that two normal distributions overlap by 82%.

### All five traits at once

A MANOVA tests the five traits together, and `stats.box_m` tests whether the two groups have the same covariance matrix, which the MANOVA and the discriminant analysis assume:

```
  MANOVA, all five traits: Pillai 0.098, F(5, 19563) = 427.2, p < 1e-300; Box's M 162, p = 1.0e-26
  Mahalanobis D over all five traits: 0.68; discriminant analysis on 5871 held-out people: 65.7% right, always guessing the larger group: 61.3%
```

- **The covariance matrices differ** (Box's M), but Box's test reacts to the smallest differences when n is large. Pillai's trace, reported here, is the MANOVA statistic least affected by unequal covariances.
- **Mahalanobis' D** combines the five differences, taking their correlations into account: 0.68 standard deviations along the direction that separates the groups best. The example reads it off the linear discriminant analysis (`stats.lda`), whose discriminant has unit variance within groups. In five dimensions together the groups are further apart than on any single trait, but they still overlap by about 73%.
- **Classification** makes the overlap concrete. Trained on 70% of the people and tested on the other 30%, the discriminant analysis guesses the gender right 65.7% of the time. Always guessing "woman" is right 61.3% of the time. Personality, measured this way, says very little about an individual's gender.

### Age

How do the traits change with age? `stats.loess` fits a smooth curve to each trait's score as a function of age (local quadratic regression, three quarters of the data in each neighbourhood), and `stats.loess_predict` evaluates it from 15 to 65:

```odin
lo, ok := st.loess(y, {ages[:]}, nil, {}, ta)
pr, _ := st.loess_predict(&lo, {grid}, true, 0.95, ta)
```

```
  age (loess, 18770 people aged 15..65), fitted scale means:
    trait              age 18   age 30   age 45   age 60   change 18 -> 60
    Extraversion       2.93     3.07     3.17     3.23     +0.31
    Neuroticism        3.20     3.05     2.88     2.68     -0.52
    Agreeableness      3.76     3.90     4.02     4.14     +0.38
    Conscientiousness  3.21     3.46     3.61     3.68     +0.47
    Openness           3.85     3.98     4.01     4.01     +0.16
```

![Trait means by age](images/e2e_pers_age.png)

From 18 to 60, Neuroticism falls by 0.52 points (0.6 standard deviations), and Conscientiousness and Agreeableness rise. Personality research calls this pattern the **maturity principle**. Conscientiousness rises fastest in the early twenties; Openness is almost flat after 30.

Two cautions:
- **This is a cross-section.** A 60-year-old in 2012 grew up in a different time from an 18-year-old, so the curves mix the effects of age and of generation. Only following the same people over years separates the two.
- **Older people are scarce here.** Half the sample is 22 or younger, and only 566 people are between 55 and 65. The 95% intervals that `loess_predict` returns are about ±0.02 at 18 and ±0.05 to ±0.07 at 60; the chart shows the fitted curves only.

## 7. The report

`report.odin` writes the four charts above, three HTML tables and an Excel workbook (`exporter.html_write`, `exporter.xlsx_save` on DataFrames built with `core.df_from`):

| File | Contents |
|---|---|
| `scree.png`, `loadings.png`, `gender.png`, `age.png` | the charts of sections 3, 4 and 6 |
| `model_fit.html` | the fit of the models with 1 to 8 factors |
| `statements.html` | all 50 statements with their loadings, uniquenesses, keying and cluster |
| `scales.html` | reliability and the gender comparison per trait |
| `scores.xlsx` | every person's age, gender and five scale scores |

## 8. Things to try

Each of these is a small change in one file:
- **Six or seven factors:** change the `5` in `five_factors` (`factors.odin`) and look at the method factor's loadings.
- **Oblique factors throughout:** promax instead of varimax for the main solution; the reverse-keyed statements stay the same.
- **Native speakers only:** the column `engnat` (1 = native English speaker) is in the data. Do the reverse-worded statements work as well for people answering in a second language?
- **Countries:** compare the factor structure of the United States with that of India or the Philippines with `factor_congruence`.
- **Age as a smooth term in a model:** `stats.gam` with a smooth term for age and gender as a factor, instead of one loess curve per trait.

## 9. Validation

Every number in the output above was recomputed independently in Python, from the same zip archive:

| Quantity | Reference | Agreement |
|---|---|---|
| cleaning counts | pandas | exact |
| eigenvalues | NumPy | all printed digits |
| χ², RMSEA, TLI, CFI, BIC for 1 to 8 factors | statsmodels `Factor(method="ml")` fits, indices from their formulas | all printed digits; 2e-10 relative before rounding |
| extra factors of the 7-factor model | statsmodels fit, varimax as R, congruence in NumPy | all printed digits (signs of whole factors are arbitrary) |
| loadings, reverse-keyed and misplaced statements | statsmodels fit, varimax as R | all printed digits |
| promax factor correlations | R's `promax` algorithm in NumPy | all printed digits |
| clustering | SciPy `linkage(..., "average")`, `fcluster` | the same 50 assignments |
| alpha, Feldt interval, weakest statement | NumPy, SciPy F quantiles | all printed digits |
| omega | a one-factor likelihood fit with SciPy BFGS | all printed digits |
| t-tests, Cohen's d and its interval, Holm | SciPy `ttest_ind`, noncentral t inversion, statsmodels `multipletests` | all printed digits |
| MANOVA, Box's M | statsmodels `MANOVA`, `test_cov_oneway` | all printed digits |
| Mahalanobis D | NumPy, pooled covariance | all printed digits |
| classification accuracy | scikit-learn `LinearDiscriminantAnalysis`, 10-fold cross-validation | 66.4% against the example's 65.7% on one split |
| loess curves | a direct local quadratic fit at each age in NumPy | within 0.003 (wotan interpolates the surface, as R's default) |

The new procedures behind sections 3 and 5 are validated against high-precision references in `stats_multivariate_more_test` ([stats guide, section 41](stats_guide.md#multivariate-statistics-ii)).

## 10. The packages used

| Stage | Package | Procedures |
|---|---|---|
| data | `net`, `zip_min`, `importer`, `core` | `download_file`, `zip_read_file`, `try_csv_load_from_string`, `column`, `column_at_numeric` |
| how many factors | `stats` | `parallel_analysis`, `map_test`, `factanal` (fit indices), `factor_congruence` |
| five factors | `stats` | `factanal` (varimax, promax), `factor_congruence`, `hclust`, `cutree` |
| reliability | `stats` | `cronbach_alpha`, `mcdonald_omega` |
| groups | `stats` | `t_test_two_sample`, `smd_two_sample`, `p_adjust`, `manova_oneway`, `box_m`, `lda`, `lda_predict`, `loess`, `loess_predict` |
| report | `plot`, `exporter`, `core` | `multi_line_png`, `heatmap_png`, `bar_png`, `html_write`, `xlsx_save`, `df_from`, `column_from_*` |
