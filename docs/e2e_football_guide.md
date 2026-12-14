# End-to-end example: twenty Bundesliga seasons, the Bayesian way

This example analyses every Bundesliga match from 2005/06 to 2024/25, 6120 in all, with Wotan's `bayes` package. It goes from the raw results to conclusions that carry their uncertainty with them. The questions:

1. **How big is the home advantage, and does it change from season to season?** A random-effects model of the seasons.
2. **What happened without fans?** From May 2020 to May 2021 the matches were played in empty stadiums: a natural experiment on what the crowd is worth.
3. **How strong is each team?** A hierarchical Poisson model of attack and defence for 2023/24, the season Leverkusen won the title without losing a match. It is written as a log density and sampled by NUTS.
4. **Which parts of the model matter?** Leave-one-out cross-validation compares it with simpler versions.
5. **Could the title have been predicted at mid-season?** The second half of 2023/24 simulated 4000 times from the first, and the model's match forecasts against the bookmakers'.

The program is in [`examples/football`](../examples/football), one file per stage. Each section below shows the important code and the real output of a run on 2026-12-14.

The results, in short:
- **The home team scores 28% more goals** than the away team in a typical season with fans: a ratio of 1.280 [1.228, 1.334]. The seasons vary less than their sampling noise suggests. The season-to-season standard deviation is 0.05 on the log scale, and the Bayes factor is 0.27, mild evidence for no variation at all.
- **Without fans the advantage shrank, but the evidence is weak.** In the 388 ghost games the ratio was 1.14 [1.02, 1.28], and the home-win rate fell from 0.449 to 0.400, with posterior probability 0.97 of a real drop. Yet a season with fans as low as that has probability 0.08, and 2024/25, with full stadiums, was lower still at 1.08. The Bayes factors stay between 0.9 and 3.5 under any reasonable prior.
- **Leverkusen had the best team, not just the best luck.** They scored 1.61 times and conceded 0.64 times the goals of an average team. They are the strongest team by the ratio of the two, 2.58 [1.83, 3.59], ahead of Bayern's 1.91.
- **Team strength matters far more than home advantage for prediction.** Without team strengths the model loses 58 ± 12 in expected log predictive density; without the home advantage, 6.8 ± 3.7.
- **At mid-season the title was a coin flip** between Leverkusen (P = 0.52) and Bayern (0.48), and both were sure of the top four. Leverkusen's 90 points were at the top of their 90% range and Bayern's 72 at the bottom of theirs.
- **The bookmakers beat the model.** On the 153 matches of the second half, their log score is -0.976 against the model's -1.004: the odds know about injuries, transfers and form that the scores alone do not.

## Contents

1. [Running the example](#1-running-the-example)
2. [The data](#2-the-data)
3. [The home advantage](#3-the-home-advantage)
4. [The ghost games](#4-the-ghost-games)
5. [Team strengths](#5-team-strengths)
6. [Which parts of the model matter](#6-which-parts-of-the-model-matter)
7. [Predicting the second half](#7-predicting-the-second-half)
8. [The report](#8-the-report)
9. [Things to try](#9-things-to-try)
10. [Validation](#10-validation)
11. [The packages used](#11-the-packages-used)

## 1. Running the example

From the repository root:

```
odin run examples/football -o:speed
```

The run takes about 6 seconds:
- It downloads the 20 season files, then fits five Bayesian models with 4 x 1000 NUTS draws each.
- It writes three charts and an HTML table to `examples/football/output`.
- Without a network connection it stops after step 1; it never makes up data.
- The simulations start from a fixed seed, so every run prints the same numbers.

## 2. The data

[football-data.co.uk](https://www.football-data.co.uk/germanym.php) publishes one CSV file per season with every match's date, teams and final score. It also has the average decimal odds of the bookmakers it follows, for a home win, a draw and an away win. The layout changed over the years: two-digit years until 2017/18, `BbAvH` for the average odds until 2018/19 and `AvgH` from 2019/20, and a byte order mark in the latest file. `data.odin` therefore finds the columns by name:

```odin
c_odds := [3]int {
    find(header, "AvgH", "BbAvH"),
    find(header, "AvgD", "BbAvD"),
    find(header, "AvgA", "BbAvA"),
}
```

```
1. Data
  6120 matches in 20 seasons (6120 with bookmaker odds)
```

## 3. The home advantage

The home advantage of a season is the ratio of the goals scored by the home teams to those scored by the away teams. On the log scale, y = ln(H / A). Given the total number of goals, the home goals are binomial, so y is the log odds that a goal is scored by the home team. Its standard error is √(1/H + 1/A).

The seasons with fans are pooled by `bayes_meta` (section 17 of the [Bayesian statistics guide](bayes_guide.md)), the random-effects model of R's bayesmeta:
- each season's true advantage θ_s scatters around a typical value μ with a standard deviation τ;
- μ has a flat prior, τ a half-normal one with scale 0.5. A factor of e^0.5 = 1.65 between seasons would be extreme.

```odin
h.meta, _ = by.bayes_meta(ys[:], ses[:], {kind = .Half_Normal, scale = 0.5})
```

```
2. The home advantage
  period                          matches  home goals  away goals  ratio [95%]
  2005/06                            306         492         369  1.33 [1.16, 1.53]
  2006/07                            306         448         389  1.15 [1.01, 1.32]
  ...
  2023/24                            306         553         432  1.28 [1.13, 1.45]
  2024/25                            306         499         460  1.08 [0.96, 1.23]
  ghost games 05/2020-05/2021        388         630         552  1.14 [1.02, 1.28]
  seasons with fans (18): home/away goals 1.280 [1.228, 1.334]; season-to-season sd τ 0.050 [0.004, 0.107]
  a new season with fans: 1.280 [1.127, 1.454]; Bayes factor for variation between seasons 0.27
```

![Home advantage by season](images/e2e_fb_home.png)

How to read this:
- **The typical home advantage** is 28% more goals, known to within ±4%.
- **The seasons:** their spread is about what sampling noise alone would give. τ is 0.05 [0.004, 0.107], and the Bayes factor of 0.27 mildly favours "no variation at all". A season from 1.15 to 1.46 is no sign of anything.
- **A new season:** with fans it should fall between 1.13 and 1.45 (95%). The red line through the diamond is this prediction interval, wider than the interval for μ because it includes τ and a new season's sampling noise.

## 4. The ghost games

The Bundesliga resumed on 16 May 2020 after its COVID break without spectators, and played all of 2020/21 the same way (a few early matches allowed small crowds). In 2021/22 crowds came back under changing limits; that season is shown but left out of the model. In the ghost games the home teams scored 630 goals to the away teams' 552: a ratio of 1.14, below the usual 1.28.

Three ways to weigh this:
- **Against the seasons with fans:** how often would a season with fans show an advantage that low? The prediction for a new season, plus the ghost games' own sampling noise, gives P = 0.081. That is unusual but not rare. The very next season, 2024/25, came in at 1.08 with full stadiums.
- **Bayes factors** for the home teams' share of the goals, 0.533, from `proportion_bf` (section 15 of the Bayesian guide). One compares "some home advantage" with "none" (a share of 1/2). The other compares "a smaller advantage than usual" with "the usual one" (a share of 0.561), the alternative restricted to smaller shares with `hi`.
- **Home wins:** the conjugate beta posteriors of the home-win rate, with and without fans.

```odin
h.log_bf_none, _ = by.proportion_bf(ghost.home_goals, total, 0.5)
h.log_bf_usual, _ = by.proportion_bf(ghost.home_goals, total, h.share_usual, hi = h.share_usual)
// the same with priors on the scale of the plausible effects
h.log_bf_none_scaled, _ = by.proportion_bf(ghost.home_goals, total, 0.5, r = 0.25)
h.log_bf_usual_scaled, _ = by.proportion_bf(ghost.home_goals, total, h.share_usual, r = 0.1, hi = h.share_usual)
```

```
  ghost games: home share of the goals 0.533 (usual 0.561); P(a season with fans that low) 0.081
  Bayes factors: ghost games, some home advantage against none 0.94; smaller than usual against usual 0.97; seasons with fans, some against none 10^51
  with priors scaled to the plausible effects: some against none 1.77; smaller than usual against usual 3.50
  home wins: with fans 0.449, ghost games 0.400; P(fewer home wins without fans) 0.9707
```

What the numbers say:
- **The prior scale matters.** The default prior of `proportion_bf` (scale 1/2 on the log odds) expects effects far larger than any home advantage. It spreads its probability over shares from 0.4 to 0.6 and beyond, and so gives Bayes factors near 1 for both questions.
- **Priors on the scale of the question still give weak evidence.** The usual advantage is 0.25 on the log-odds scale, so r = 0.25 for "some advantage", and a reduction of about 0.1 is plausible. With these, the evidence for some remaining advantage is 1.8 to 1, and for a smaller one 3.5 to 1. Neither is strong.
- **With fans, by contrast,** 18 seasons of data give a Bayes factor of 10^51 for a home advantage.
- **Home wins fell from 44.9% to 40.0%.** The posterior probability that the ghost games really had fewer home wins is 0.97. Wins and goals tell the same story: the crowd seems to be worth something, but 388 matches cannot pin down how much.

## 5. Team strengths

The model of Maher (1982), in the Bayesian form of Baio and Blangiardo (2010), gives every team an attack and a defence strength:

- home goals ~ Poisson(exp(c + h + attack[home] - defence[away]))
- away goals ~ Poisson(exp(c + attack[away] - defence[home]))

The strengths come from N(0, τ_a²) and N(0, τ_d²). A team with few informative results is pulled toward the average, and how strongly is learned from the league: partial pooling. The model could also be given to `bayes_glm`, with one row per team and match: a Poisson model of the goals on a home dummy, with two crossed group-level terms, the scoring team (attack) and the conceding team (defence, with the opposite sign). Here it is written directly as a `Log_Density` with its gradient, the way any model can be given to `bayes.sample` (section 12 of the Bayesian guide). Its parameters are then exactly the quantities of interest, and its likelihood loops over the 306 matches once:

```odin
strength_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
    m := (^Strength_Model)(data)
    c, h := x[0], x[1]
    ta, td := math.exp(x[2]), math.exp(x[3])          // sampled as log τ
    za, zd := x[4:4 + T], x[4 + T:4 + 2 * T]          // attack = τ_a z_a: non-centred
    ...
    for i in 0 ..< len(m.hg) {
        eh := c + h + ta * za[m.home[i]] - td * zd[m.away[i]]
        ea := c + ta * za[m.away[i]] - td * zd[m.home[i]]
        lp += m.hg[i] * eh - math.exp(eh) + m.ag[i] * ea - math.exp(ea) - m.lfact[i]
        ... // the gradient: d/dη = goals - rate, by the chain rule into each parameter
    }
    return lp
}

s.fit, ok = by.sample(strength_log_density, &s.model, dim, {has_gradient = true, init = init})
```

Priors: c and h ~ N(0, 1), τ_a and τ_d ~ half-normal(0, 1). The strengths are sampled non-centred, attack = τ_a z_a, as `bayes_glm` does for its group intercepts, so that a small τ does not trap the sampler.

```
3. Team strengths, 2023/24
  NUTS, 4 x 1000 draws of 40 parameters in 0.23 s: max R-hat 1.006, min bulk ESS 1057, 0 divergences
  goals of an average away team 1.31 [1.07, 1.57]; home factor 1.28 [1.15, 1.42]
  spread of the teams (log scale): attack τ 0.35 [0.24, 0.50], defence τ 0.23 [0.15, 0.35]
  team                 attack [90%]          conceding [90%]
  Bayern Munich      1.72 [1.37, 2.13]   0.92 [0.73, 1.13]
  Darmstadt          0.67 [0.49, 0.86]   1.45 [1.18, 1.76]
  Dortmund           1.27 [1.00, 1.58]   0.87 [0.69, 1.08]
  Leverkusen         1.61 [1.28, 1.98]   0.64 [0.47, 0.82]
  RB Leipzig         1.42 [1.12, 1.77]   0.83 [0.64, 1.02]
  Stuttgart          1.44 [1.14, 1.79]   0.83 [0.65, 1.02]
  ...
```

![Team strengths](images/e2e_fb_strength.png)

What the model finds:
- **Diagnostics:** all clean, with R-hat at most 1.006, an effective sample size of at least 1057 for every parameter, and no divergences. 40 parameters take a quarter of a second.
- **Home advantage:** 1.28 [1.15, 1.42] in this season alone, the same as the long-run 1.28 of section 3.
- **Attack against defence:** the teams differ more in attack (τ 0.35) than in defence (0.23).
- **The best attack** was Bayern's, scoring 1.72 times the goals of an average team. Leverkusen's 1.61 was close behind.
- **The best defence** was Leverkusen's by a distance, conceding only 0.64 times the average. The others' defences overlap.
- **Overall,** the ratio of goals scored to conceded against an average team puts Leverkusen first at 2.58 [1.83, 3.59], ahead of Bayern's 1.91 [1.40, 2.56]. The intervals overlap; one season is not enough to be sure.

## 6. Which parts of the model matter

`compare.odin` fits two simpler versions:
- without team strengths: every match is just home team against away team;
- without the home advantage.

The three are compared by PSIS-LOO (section 14 of the Bayesian guide): how well each model predicts the score of every match when that match is left out. The pointwise log likelihood is the log probability of both scores of a match, computed from every draw:

```odin
ll := pointwise_log_lik(&f.model, &f.fit)                 // S x 306
r_eff := by.loo_relative_eff(ll, len(f.model.hg), f.fit.chains)
c.models[k].loo, _ = by.loo(ll, len(f.model.hg), r_eff)
c.models[k].diff, c.models[k].se, _ = by.loo_compare(c.models[k].loo, c.models[0].loo)
```

```
4. Model comparison by PSIS-LOO
  home advantage and team strengths    elpd   -926.1 (se 14.8), p_loo  25.5, k̂ > 0.70: 0
  home advantage only                  elpd   -984.4 (se 18.2), p_loo   2.2, k̂ > 0.70: 0;  difference -58.3 ± 11.6
  team strengths only                  elpd   -932.8 (se 15.2), p_loo  25.2, k̂ > 0.70: 0;  difference -6.8 ± 3.7
```

How to read this:
- **Team strengths:** without them the model loses 58 ± 12, five standard errors. Knowing who plays matters far more than where.
- **The home advantage:** dropping it loses 6.8 ± 3.7. That is clear but much smaller: over a season the home advantage is worth about 7 log points of prediction, the teams' strengths 58.
- **Effective parameters:** the full model has 25.5 (p_loo), fewer than its 40 parameters, because the hierarchy shrinks the strengths.
- **Reliability:** no Pareto k̂ exceeds the threshold, so PSIS's estimates can be trusted.

## 7. Predicting the second half

`predict.odin` fits the model to the first round of 2023/24 (the Hinrunde): the first meeting of every pair of teams, 17 matches per team, 153 in all. Bayern's match against Union, postponed by snow from December to January, still belongs to it; the second round repeats every pairing with home and away swapped. Every one of the 4000 posterior draws then plays the remaining 153 matches once, with Poisson goals at that draw's rates. The draws carry the uncertainty about the strengths into the table:

```odin
for k in 0 ..< S {
    x := s.fit.samples[k * s.fit.dim:(k + 1) * s.fit.dim]
    for i in half ..< len(ms) {
        mh, ma := match_rates(&s.model, x, home[i], away[i])
        hg := st.poisson_random(st.Poisson{mh})
        ag := st.poisson_random(st.Poisson{ma})
        ...
    }
}
```

```
5. The second half predicted from the first
  fitted to the first round, 153 matches: max R-hat 1.005, 0 divergences
  team               half  predicted [90%]   final place  P(title)  P(top 4)  P(relegation)
  Leverkusen           45   81.3 [ 71,  90]   90     1     0.519     0.999     0.000
  Bayern Munich        44   80.9 [ 72,  90]   72     3     0.476     0.999     0.000
  RB Leipzig           33   63.6 [ 54,  73]   65     4     0.002     0.770     0.000
  Stuttgart            34   63.5 [ 53,  74]   73     2     0.003     0.748     0.000
  Dortmund             30   56.7 [ 47,  67]   63     5     0.000     0.276     0.000
  ...
  Union Berlin         14   32.2 [ 23,  42]   33    15     0.000     0.000     0.198
  Mainz                11   28.8 [ 20,  38]   35    13     0.000     0.000     0.407
  FC Koln              11   26.9 [ 18,  37]   27    17     0.000     0.000     0.558
  Darmstadt            10   25.4 [ 16,  35]   17    18     0.000     0.000     0.662
  second half, 153 matches: log score model -1.0043, bookmakers -0.9759, first-half frequencies -1.0951; Brier model 0.6024, bookmakers 0.5795
```

![Predicted final points](images/e2e_fb_forecast.png)

What happened against the forecast:
- **The title:** at mid-season it was a coin flip between Leverkusen (45 points, P = 0.52) and Bayern (44, P = 0.48). Leverkusen won 14 of their remaining 17 matches, drew the other three and finished on 90, the very top of their 90% interval of 71 to 90. Bayern fell away to 72, exactly at their 5% point.
- **The rest of the table:** Stuttgart's 73 was one point below the top of their range, Gladbach's 34 exactly at the bottom of theirs. Every other team finished well inside its interval.
- **Relegation:** the two relegated teams, Köln and Darmstadt, had the highest relegation probabilities (0.56 and 0.66).
- **Calibration:** a calibrated forecast should see about one team in ten outside its 90% interval. Here none finished outside, but three of 18 landed exactly on an edge (points are whole numbers): Leverkusen at the top, Bayern and Gladbach at the bottom. One season cannot say more about calibration.

**Against the bookmakers.** The draws also give each remaining match's probabilities of a home win, a draw and an away win, averaged over the posterior. The bookmakers' average odds give theirs, after the margin is removed. The log score is the mean log probability given to the results that happened, so higher is better:

| | log score | Brier score (lower is better) |
|---|---|---|
| the model | -1.004 | 0.602 |
| the bookmakers | -0.976 | 0.580 |
| the first round's frequencies of home wins, draws, away wins | -1.095 | |

What the scores show:
- **The model beats the naive forecast clearly,** which ignores who plays.
- **The bookmakers do better still.** Their odds use what the scores alone cannot: injuries, transfers, form and the market's collective judgment.
- **The size of the gap:** 0.028 per match. Football is noisy; even the bookmakers give the actual result only about e^-0.976 = 38% on average.

## 8. The report

`report.odin` writes three charts with `plot.forest_png` (the forest plot of meta-analyses also serves for any set of estimates with intervals) and the forecast table with `exporter.html_write`:

| File | Content |
|---|---|
| `football_home.png` | the home advantage of every season and the ghost games, with the random-effects summary and its prediction interval |
| `football_strength.png` | the teams' goals scored / conceded against an average team, 2023/24 |
| `football_forecast.png` | the final points predicted after the first round, with the actual points in the labels |
| `forecast.html` | the forecast table of section 7 |

## 9. Things to try

- **Another season:** change `SEASON` in `main.odin`. 2012/13 (Bayern's treble) and 2022/23 (Dortmund lost the title on the last day) are interesting.
- **Other priors:**
  - a half-Cauchy on τ in section 3, `{kind = .Half_Cauchy, scale = 0.25}`;
  - a wider prior on the team spreads in the strength model;
  - the fit is fast enough to try many.
- **A team-specific home advantage:** add h_team ~ N(0, τ_h²) to the strength model, and ask PSIS-LOO whether it predicts better.
- **Dixon and Coles (1997):** their correction of the probabilities of the low scores 0-0, 1-0, 0-1 and 1-1, or a time decay of older results, both as changes to the log density.
- **Predicting at other times:** after matchday 10, or 25. The title probabilities move week by week; the bookmakers' odds of the time are in the files.

## 10. Validation

Every number printed by the example was checked by an independent Python program, using pandas, scipy and PyTorch (not part of the repository).

**Deterministic values, identical to the printed digits:**
- **The aggregates:** home and away goals per season, the ghost games' 630 to 552.
- **The meta-analysis:** μ, τ and the prediction interval, from scipy's quadrature over τ itself (wotan integrates over log τ). The Bayes factor 0.27 and the probability 0.081 also match.
- **The `proportion_bf` Bayes factors:** 0.94, 0.97, 1.77 and 3.50, by direct quadrature over the log odds, and the 10^51 for the seasons with fans.
- **Home wins:** the beta posterior means and the probability 0.9707.
- **Log and Brier scores:** the bookmakers' -0.9759 and 0.5795, and the first round's frequencies' -1.0951.

**Values from posterior draws:** the reference samples the same models with its own Hamiltonian Monte Carlo, written with PyTorch's automatic gradients (wotan uses its hand-written gradient and NUTS). All agree within Monte Carlo error:
- **League values:** goals 1.31, home factor 1.28, τ 0.35 and 0.23, identical.
- **Team strengths:** within 0.01.
- **PSIS-LOO:** -926.2, -984.4 and -932.9, against wotan's -926.1, -984.4 and -932.8.
- **Title probabilities:** 0.50 and 0.49, against 0.52 and 0.48.
- **Relegation probabilities:** within 0.01.
- **Predicted points:** within 0.2.
- **The model's log score:** -1.0041, against -1.0043.

The `bayes` procedures themselves are validated by the package's tests against exact references; see the validation section of the [Bayesian statistics guide](bayes_guide.md).

## 11. The packages used

| Package | Used for |
|---|---|
| `net` | downloading the season files |
| `bayes` | `bayes_meta`, `proportion_bf`, `binomial_posterior`, `sample` (NUTS) with a custom log density, `sample_summary`, `summarize_draws`, `loo`, `loo_relative_eff`, `loo_compare` |
| `stats` | `poisson_random`, `beta_cdf`, `beta_pdf`, `beta_mean`, `log_gamma` |
| `plot` | `forest_png` |
| `exporter` | `html_write` |
| `core` | data frames for the table |
