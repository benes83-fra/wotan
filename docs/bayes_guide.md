# Bayesian statistics guide (`bayes`)

The `bayes` package holds Bayesian inference in closed form:
- **Conjugate models:** the posterior, the predictive distribution of new data and the evidence (marginal likelihood) for binomial, Poisson, exponential, normal, multivariate normal and multinomial data.
- **Credible intervals:** equal-tailed and highest-density intervals of distributions, and summaries of posterior draws.
- **MCMC diagnostics:** the rank-normalized R-hat, bulk and tail effective sample sizes and Monte Carlo standard errors of chains of draws, as in R's posterior package and ArviZ.

The distributions it returns are those of the `stats` package. A posterior is an ordinary `st.Beta`, `st.Gamma` or `st.Scaled_T` value, so its density, tails, quantiles and draws are the procedures of the [statistics guide](stats_guide.md).

## Contents

1. [Setup](#1-setup)
2. [Priors, posteriors and evidence](#2-priors-posteriors-and-evidence)
3. [Proportions: binomial data](#3-proportions-binomial-data)
4. [Counts: Poisson data](#4-counts-poisson-data)
5. [Waiting times: exponential data](#5-waiting-times-exponential-data)
6. [Normal data](#6-normal-data)
7. [Multivariate normal data](#7-multivariate-normal-data)
8. [Categories: multinomial data](#8-categories-multinomial-data)
9. [Comparing models with the evidence](#9-comparing-models-with-the-evidence)
10. [Credible intervals and summaries of draws](#10-credible-intervals-and-summaries-of-draws)
11. [MCMC diagnostics](#11-mcmc-diagnostics)
12. [Accuracy and validation](#12-accuracy-and-validation)
13. [Quick reference](#13-quick-reference)

## 1. Setup

```odin
import by "wotan/bayes"
import st "wotan/stats"
import "core:fmt"
import "core:math"
```

The examples use real data from the German Weather Service's station at Potsdam (3987) and the Nile's annual flow at Aswan.

Almost nothing allocates. The posteriors of the univariate models are values. The exceptions:
- the multivariate normal posterior, freed with `mv_normal_posterior_destroy`;
- the multinomial posterior's `alpha`, freed with `delete`;
- `st.sample`, `st.dirichlet_mean` and the other multivariate means of `stats`.

Draws come from `context.random_generator`, so seed it for repeatable results:

```odin
r := rand.create(42) // import "core:math/rand"
context.random_generator = rand.default_random_generator(&r)
```

## 2. Priors, posteriors and evidence

A Bayesian model has two parts:
- **a prior** p(θ), the distribution of the parameter θ before seeing the data;
- **a likelihood** p(data | θ).

Three quantities follow from them:
- **The posterior** p(θ | data) ∝ p(data | θ) p(θ) is what the data say about θ.
- **The predictive distribution** of new data averages the likelihood over the posterior. It is wider than the likelihood at any single θ, because θ is uncertain.
- **The evidence** p(data) = ∫ p(data | θ) p(θ) dθ is the probability of the data under the model. Ratios of evidences, the Bayes factors, compare models (section 9).

For a **conjugate** prior the posterior is in the same family as the prior, and all three quantities are in closed form. The package's models:

| Data | Prior | Posterior | Predictive | Procedures |
|---|---|---|---|---|
| successes in n trials | `Beta` | `Beta` | `Beta_Binomial` | `binomial_posterior`, `binomial_predictive`, `binomial_log_evidence` |
| counts (with exposures) | `Gamma` on the rate | `Gamma` | `Negative_Binomial` | `poisson_posterior`, `poisson_predictive`, `poisson_log_evidence` |
| waiting times | `Gamma` on the rate | `Gamma` | Lomax, as `Gen_Pareto` | `exponential_posterior`, `exponential_predictive`, `exponential_log_evidence` |
| normal, known σ | `Normal` on the mean | `Normal` | `Normal` | `normal_mean_posterior`, `normal_mean_predictive`, `normal_mean_log_evidence` |
| normal | `Normal_Inverse_Gamma` on (μ, σ²) | `Normal_Posterior`: μ is `Scaled_T`, σ² is `Inverse_Gamma` | `Scaled_T` | `normal_posterior`, `normal_log_evidence` |
| multivariate normal | `Normal_Inverse_Wishart` on (μ, Σ) | `Mv_Normal_Posterior`: μ is `Mv_T`, Σ is `Inverse_Wishart` | `Mv_T` | `mv_normal_posterior`, `mv_normal_log_evidence` |
| category counts | `Dirichlet` | `Dirichlet` | `dirichlet_mean` of the posterior | `multinomial_posterior`, `multinomial_log_evidence` |

Every `_posterior` procedure returns the posterior and `ok`. `ok` is false for invalid data, such as negative counts or NaN, and for a posterior that is not a proper distribution. That happens when an improper prior meets too little data: the reference prior of the normal model with one observation, for example.

Priors may be improper where that is useful:
- **Proportions:** `Beta{0, 0}`.
- **Rates:** a gamma with shape 0 or scale `+Inf` (rate 0).
- **Normal and multivariate normal:** the reference priors of sections 6 and 7.

The log evidence of an improper prior is NaN, because it is only defined up to an arbitrary constant.

Gamma priors use the parametrization of `stats`: `Gamma{shape, scale}`. A rate prior with shape α and rate β is `Gamma{α, 1/β}`. Its mean is α·scale.

## 3. Proportions: binomial data

With a `Beta{a, b}` prior on a success probability and k successes in n trials, the posterior is `Beta{a + k, b + n - k}`. The prior acts like a + b earlier trials, a of them successes.

```odin
// wet days (at least 1 mm of rain) at Potsdam in 2025: 98 of 365
post, _ := by.binomial_posterior(st.Beta{1, 1}, 98, 365) // a uniform prior
fmt.printf("posterior Beta(%v, %v): mean %.4f, 95%% interval %.4f .. %.4f\n", post.a, post.b, st.mean(post), st.ppf(post, 0.025), st.isf(post, 0.025))
lo, hi, _ := by.hdi(post, 0.95)
fmt.printf("highest density %.4f .. %.4f, P(rate < 0.2886) = %.4f\n", lo, hi, st.cdf(post, 0.2886))

// the 1991-2020 rate, 28.9 %, as a prior worth 60 days
climate, _ := by.binomial_posterior(st.Beta{0.289 * 60, 0.711 * 60}, 98, 365)
fmt.printf("climate prior: mean %.4f, 95%% interval %.4f .. %.4f\n", st.mean(climate), st.ppf(climate, 0.025), st.isf(climate, 0.025))

pred := by.binomial_predictive(post, 31) // wet days in a 31-day month
fmt.printf("a 31-day month: mean %.2f wet days, 90%% between %v and %v\n", st.mean(pred), st.ppf(pred, 0.05), st.ppf(pred, 0.95))
```

```
posterior Beta(99, 268): mean 0.2698, 95% interval 0.2256 .. 0.3163
highest density 0.2248 .. 0.3154, P(rate < 0.2886) = 0.7938
climate prior: mean 0.2714, 95% interval 0.2302 .. 0.3146
a 31-day month: mean 8.36 wet days, 90% between 4 and 13
```

How to read the results:
- **2025 versus the climate:** 2025 had 26.8% wet days against 28.9% in 1991–2020. The posterior gives a 79% probability that 2025's underlying rate was below the climate's: some evidence of a drier year, not strong.
- **The informative prior:** it pulls the estimate a little towards 28.9%, and narrows the interval.
- **The predictive distribution:** it adds the year-to-year chance of single days to the uncertainty about the rate. A 31-day month has between 4 and 13 wet days nine times in ten.

The Jeffreys prior `Beta{0.5, 0.5}` gives the Jeffreys interval of `st.proportion_ci(k, n, method = .Jeffreys)`.

## 4. Counts: Poisson data

With a `Gamma{α, 1/β}` prior on a Poisson rate and counts y_i, the posterior is `Gamma{α + Σy, 1 / (β + n)}`.

When the counts come from unequal exposures t_i, pass them as the third argument; the posterior is then `Gamma{α + Σy, 1 / (β + Σt)}`. The exposures can be years of observation, areas or populations at risk, and the rate is then per unit of exposure. `poisson_predictive(post, t)` is the count over a new exposure t, a negative binomial.

```odin
// days of 30 °C or more at Potsdam, 1994-2025
hot := []int{20, 19, 6, 11, 10, 12, 11, 10, 7, 25, 6, 9, 20, 12, 16, 6, 18, 7, 10, 13, 15, 23, 15, 6, 33, 28, 20, 11, 21, 15, 22, 14}

prior := st.Gamma{shape = 2, scale = 5} // mean 10 a year, wide
post, _ := by.poisson_posterior(prior, hot)
lo, hi, _ := by.hdi(post, 0.95)
fmt.printf("rate: Gamma(%v, %.6f), mean %.2f a year, 95%% HDI %.2f .. %.2f\n", post.shape, post.scale, st.mean(post), lo, hi)
pred := by.poisson_predictive(post) // next year
fmt.printf("next year: mean %.2f, P(20 or more) = %.4f, 90%% between %v and %v\n", st.mean(pred), st.sf(pred, 19), st.ppf(pred, 0.05), st.ppf(pred, 0.95))
```

```
rate: Gamma(473, 0.031056), mean 14.69 a year, 95% HDI 13.38 .. 16.02
next year: mean 14.69, P(20 or more) = 0.1116, 90% between 9 and 21
```

The rate is known to within about ±1.3 days a year. A single year still varies far more, from 9 to 21 hot days nine times in ten. The Poisson model assumes one constant rate, and section 9 asks whether that holds.

## 5. Waiting times: exponential data

With a `Gamma{α, 1/β}` prior on the rate of an exponential distribution and waiting times x_i, the posterior is `Gamma{α + n, 1 / (β + Σx)}`. The predictive distribution of a new waiting time is the Lomax distribution, α β^α / (β + x)^(α+1). That is a generalized Pareto with shape 1/α and scale β/α, which `exponential_predictive` returns as `st.Gen_Pareto`.

```odin
// gaps: the 343 gaps in days between Potsdam's days with more than 20 mm of rain, 1893-2025
post, _ := by.exponential_posterior(st.Gamma{shape = 1, scale = 30}, gaps)
lo, hi, _ := by.hdi(post, 0.95)
fmt.printf("rate per day: mean %.5f, 95%% HDI %.5f .. %.5f, so a heavy-rain day every %.1f days\n", st.mean(post), lo, hi, 1 / st.mean(post))
pred := by.exponential_predictive(post)
fmt.printf("next gap: median %.1f days, P(longer than a year) = %.4f\n", st.ppf(pred, 0.5), st.sf(pred, 365))
```

```
rate per day: mean 0.00713, 95% HDI 0.00638 .. 0.00789, so a heavy-rain day every 140.3 days
next gap: median 97.3 days, P(longer than a year) = 0.0748
```

## 6. Normal data

### Unknown mean and variance

The conjugate prior of a normal mean μ and variance σ² is the normal-inverse-gamma distribution `Normal_Inverse_Gamma{mu, kappa, alpha, beta}`. Under it, σ² ~ inverse gamma(alpha, beta), and μ given σ² is normal with mean `mu` and variance σ² / kappa. `kappa` is the weight of the prior's mean in observations.

`normal_posterior` returns a `Normal_Posterior`:

| Field | Distribution |
|---|---|
| `params` | the posterior's `Normal_Inverse_Gamma` parameters |
| `mean` | the marginal posterior of μ: `Scaled_T{2α, μn, sqrt(β / (α κ))}` |
| `variance` | the marginal posterior of σ²: `Inverse_Gamma{α, β}` |
| `predictive` | a new observation: `Scaled_T{2α, μn, sqrt(β (κ + 1) / (α κ))}` |

`NORMAL_REFERENCE_PRIOR` is the improper prior p(μ, σ²) ∝ 1/σ². Its posterior needs at least two observations. It reproduces the classical results: the marginal of μ is x̄ + (s/√n) T, with T a t with n - 1 degrees of freedom, so its interval is the t interval.

```odin
// nile: the 100 annual flows of the Nile at Aswan, 1871-1970 (10⁸ m³)
p, _ := by.normal_posterior(by.NORMAL_REFERENCE_PRIOR, nile)
fmt.printf("mean: %.2f, 95%% interval %.2f .. %.2f\n", p.mean.loc, st.ppf(p.mean, 0.025), st.isf(p.mean, 0.025))
t, _ := st.t_test_one_sample(nile)
fmt.printf("the t interval:   %.2f .. %.2f\n", t.ci_low, t.ci_high)
fmt.printf("sd: 95%% interval %.1f .. %.1f\n", math.sqrt(st.ppf(p.variance, 0.025)), math.sqrt(st.isf(p.variance, 0.025)))
fmt.printf("a new year: 90%% between %.0f and %.0f\n", st.ppf(p.predictive, 0.05), st.isf(p.predictive, 0.05))
```

```
mean: 919.35, 95% interval 885.77 .. 952.93
the t interval:   885.77 .. 952.93
sd: 95% interval 148.6 .. 196.6
a new year: 90% between 637 and 1202
```

An interval for the standard deviation comes from the square roots of the variance's quantiles. Quantiles carry over through monotone transformations; means do not.

### An informative prior, and a known standard deviation

A proper prior shifts and narrows the posterior by as much as its weight in observations. `normal_mean_posterior` treats the standard deviation as known. Its prior and posterior on the mean are normal, and their precisions (1 / variance) add.

```odin
prior := by.Normal_Inverse_Gamma{mu = 1000, kappa = 2, alpha = 3, beta = 2 * 150 * 150}
p, _ := by.normal_posterior(prior, nile)
fmt.printf("informative prior: mean %.2f, 95%% interval %.2f .. %.2f\n", p.mean.loc, st.ppf(p.mean, 0.025), st.isf(p.mean, 0.025))
known, _ := by.normal_mean_posterior(st.Normal{mu = 1000, sigma = 200}, nile, 170)
fmt.printf("known sd of 170: mean %.2f, sd %.2f\n", known.mu, known.sigma)
```

```
informative prior: mean 920.93, 95% interval 888.25 .. 953.61
known sd of 170: mean 919.93, sd 16.94
```

What the prior means:
- **Its parts:** a prior mean of 1000, worth 2 observations, and a prior mean for σ² of β / (α - 1) = 150², worth 2α = 6 observations.
- **Its effect:** against 100 observations it moves the mean by 1.6.

`st.Normal{sigma = math.INF_F64}` is the flat prior on the mean, with the posterior `Normal{x̄, σ/√n}`.

## 7. Multivariate normal data

The conjugate prior of a mean vector μ and covariance matrix Σ is the normal-inverse-Wishart distribution `Normal_Inverse_Wishart{mu, kappa, nu, psi}`. Under it, Σ ~ inverse Wishart(nu, psi), and μ given Σ is normal with mean `mu` and covariance Σ / kappa.

The data are rows, `[][]f64`, one per observation. `mv_normal_posterior` returns an `Mv_Normal_Posterior` with:
- `params`;
- the marginal of μ, a multivariate t (`mean`);
- the marginal of Σ (`covariance`);
- the predictive multivariate t (`predictive`).

Free it with `mv_normal_posterior_destroy`.

`mu` and `psi` may be nil, meaning zero. `{kappa = 0, nu = -1}` is the reference prior p(μ, Σ) ∝ |Σ|^(-(d+1)/2). Its marginal of μ is a t with n - d degrees of freedom around the sample mean, with scale S / (n (n - d)), where S is the matrix of sums of squares and products.

```odin
// annual: per year 1893-2025, the mean daily maximum (°C), the rain (100 mm) and the days of 30 °C or more
p, _ := by.mv_normal_posterior({kappa = 0, nu = -1}, annual) // the reference prior
defer by.mv_normal_posterior_destroy(&p)
fmt.printf("posterior mean %.3f, t with %v degrees of freedom\n", p.params.mu, p.mean.df)
for j in 0 ..< 3 {
    m := st.Scaled_T{p.mean.df, p.mean.loc[j], math.sqrt(p.mean.scale[j * 3 + j])}
    fmt.printf("  variable %d: 95%% interval %.3f .. %.3f\n", j, st.ppf(m, 0.025), st.isf(m, 0.025))
}
// the correlation of the daily maximum and the hot days, from 4000 draws of Σ
draws, _ := st.sample(p.covariance, 4000)
defer delete(draws)
corr := make([]f64, 4000)
defer delete(corr)
for i in 0 ..< 4000 {
    s := draws[i * 9:]
    corr[i] = s[2] / math.sqrt(s[0] * s[8])
}
sm, _ := by.summarize_draws(corr)
fmt.printf("correlation: mean %.3f, sd %.3f, 95%% HDI %.3f .. %.3f\n", sm.mean, sm.sd, sm.hdi_lower, sm.hdi_upper)
```

```
posterior mean [13.474, 5.847, 9.414], t with 130 degrees of freedom
  variable 0: 95% interval 13.286 .. 13.661
  variable 1: 95% interval 5.677 .. 6.018
  variable 2: 95% interval 8.339 .. 10.488
correlation: mean 0.636, sd 0.051, 95% HDI 0.538 .. 0.734
```

Some points about the example:
- **Marginals of the mean:** each coordinate's marginal is a `Scaled_T` with the same degrees of freedom and the diagonal of the scale matrix.
- **Functions of Σ:** for a function of Σ such as a correlation, draw from the posterior's inverse Wishart and summarize the draws (section 10).
- **The years are treated as independent,** which the warming trend makes only approximately true.

## 8. Categories: multinomial data

With a `Dirichlet{alpha}` prior on the probabilities of k categories and counts c_i, the posterior is `Dirichlet{alpha + c}`. Its mean is the probability that the next observation falls in each category.

Any group of categories, set against the rest, has a beta posterior, because the Dirichlet aggregates.

```odin
// days with more than 20 mm of rain at Potsdam, 1893-2025, January to December
heavy := []int{4, 5, 6, 13, 39, 63, 75, 65, 35, 15, 19, 5}
uniform := st.Dirichlet{[]f64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}}
post, _ := by.multinomial_posterior(uniform, heavy)
defer delete(post.alpha)
m := st.dirichlet_mean(post)
defer delete(m)
fmt.printf("P(July) = %.4f, P(December) = %.4f\n", m[6], m[11])
// June to August together: one component of a Dirichlet against the rest is a beta
a, total := post.alpha[5] + post.alpha[6] + post.alpha[7], 0.0
for v in post.alpha {total += v}
summer := st.Beta{a, total - a}
fmt.printf("June to August: %.4f, 95%% interval %.4f .. %.4f\n", st.mean(summer), st.ppf(summer, 0.025), st.isf(summer, 0.025))
```

```
P(July) = 0.2135, P(December) = 0.0169
June to August: 0.5787, 95% interval 0.5270 .. 0.6294
```

More than half of Potsdam's heavy-rain days fall in summer: they come from thunderstorms.

## 9. Comparing models with the evidence

The Bayes factor of model 2 over model 1 is p(data | M2) / p(data | M1), the exponential of the difference of their log evidences. It multiplies the prior odds of the models into their posterior odds. Jeffreys' rough scale for reading it:
- 3 to 10: substantial;
- 10 to 30: strong;
- 30 to 100: very strong;
- above 100: decisive.

Within one family, the evidence compares priors. To compare structures, such as one rate against two, split the data, add the log evidences of the parts, and compare with the whole:

```odin
uniform := by.binomial_log_evidence(st.Beta{1, 1}, 98, 365)
climate := by.binomial_log_evidence(st.Beta{0.289 * 60, 0.711 * 60}, 98, 365)
fmt.printf("wet days: Bayes factor %.2f for the climate prior over the uniform one\n", math.exp(climate - uniform))

prior := st.Gamma{shape = 2, scale = 5}
one := by.poisson_log_evidence(prior, hot)
two := by.poisson_log_evidence(prior, hot[:16]) + by.poisson_log_evidence(prior, hot[16:])
fmt.printf("hot days: log evidence %.3f for one rate, %.3f for a new rate from 2010: Bayes factor %.1f\n", one, two, math.exp(two - one))

np := by.Normal_Inverse_Gamma{mu = 1000, kappa = 2, alpha = 3, beta = 2 * 150 * 150}
n1 := by.normal_log_evidence(np, nile)
n2 := by.normal_log_evidence(np, nile[:28]) + by.normal_log_evidence(np, nile[28:])
fmt.printf("Nile: Bayes factor %.3g for a new mean from 1899\n", math.exp(n2 - n1))
```

```
wet days: Bayes factor 6.22 for the climate prior over the uniform one
hot days: log evidence -122.592 for one rate, -119.507 for a new rate from 2010: Bayes factor 21.9
Nile: Bayes factor 1.32e+11 for a new mean from 1899
```

The results:
- **Wet days:** 2025 is 6 times more probable under the climate prior than under a uniform one.
- **Hot days:** the data favour a new rate from 2010 on (12.5 hot days a year before, 16.9 after) by a factor of 22.
- **The Nile:** the change in its mean in 1899 (found by `st.changepoints` in the statistics guide) is decisive.

The evidence depends on the prior far more than the posterior does. A prior that spreads its probability over implausible values lowers the evidence of the model that carries it, whatever the data (Lindley's paradox). Use priors that are honest about the plausible range, and check how a Bayes factor moves when they change.

When the split point is chosen after looking at the data, as for the Nile, the Bayes factor is optimistic.

## 10. Credible intervals and summaries of draws

A credible interval holds a given posterior probability. There are two kinds:
- **Equal-tailed:** the (1 - prob)/2 and (1 + prob)/2 quantiles, `st.ppf(post, (1 - prob)/2)` and `st.isf(post, (1 - prob)/2)`.
- **Highest density (HDI):** the shortest interval. Every value inside it is more probable than every value outside.

The two kinds coincide for symmetric posteriors and differ for skewed ones.

`hdi(d, prob)` computes the HDI of a unimodal distribution:
- **Families:** `Beta`, `Gamma`, `Inverse_Gamma`, `Chi_Squared`, `Log_Normal`, `Normal`, `Student_T` and `Scaled_T`.
- **How it is found:** it solves for equal densities at both ends.
- **Monotone densities:** where the density is highest at an end of the support, such as `Beta{0.5, 30}` at 0, the interval starts there.
- **U-shaped densities:** a U-shaped beta has no single interval and gives `ok = false`.

For draws, from a sampler or from `st.sample` of a posterior:
- `summarize_draws(draws, prob)` gives the mean, standard deviation, median, the equal-tailed interval (quantiles of R's type 7, as numpy) and the HDI.
- `hdi_draws` gives the HDI alone. As in ArviZ, it is the narrowest interval between sorted draws that holds prob of them.

```odin
post, _ := by.poisson_posterior(st.Gamma{2, 5}, hot)
draws := st.sample(post, 10_000)
defer delete(draws)
s, _ := by.summarize_draws(draws, 0.95)
fmt.printf("draws: mean %.3f, sd %.3f, median %.3f\n", s.mean, s.sd, s.median)
fmt.printf("       equal-tailed %.3f .. %.3f, HDI %.3f .. %.3f\n", s.lower, s.upper, s.hdi_lower, s.hdi_upper)
lo, hi, _ := by.hdi(post, 0.95)
fmt.printf("exact: mean %.3f, sd %.3f, equal-tailed %.3f .. %.3f, HDI %.3f .. %.3f\n", st.mean(post), math.sqrt(st.variance(post)), st.ppf(post, 0.025), st.isf(post, 0.025), lo, hi)
b := st.Beta{0.5, 30}
lo, hi, _ = by.hdi(b, 0.9)
fmt.printf("Beta(0.5, 30): HDI %.5f .. %.5f, equal-tailed %.5f .. %.5f\n", lo, hi, st.ppf(b, 0.05), st.isf(b, 0.05))
```

```
draws: mean 14.694, sd 0.675, median 14.687
       equal-tailed 13.411 .. 16.046, HDI 13.450 .. 16.065
exact: mean 14.689, sd 0.675, equal-tailed 13.395 .. 16.042, HDI 13.375 .. 16.021
Beta(0.5, 30): HDI 0.00000 .. 0.04445, equal-tailed 0.00007 .. 0.06252
```

**Accuracy of draws.** 10,000 draws give the equal-tailed ends to about ±0.02 here, and the HDI's ends only to about ±0.08. The HDI of draws is noisier because it depends on the few draws at its ends.

**Skewness.** The skewed `Beta{0.5, 30}` shows the difference between the two kinds of interval. Its equal-tailed interval leaves out the values nearest 0, which are the most probable ones.

## 11. MCMC diagnostics

Draws from Markov chain Monte Carlo samplers are correlated, and a sampler can fail to explore the whole posterior. Before using the draws, check two things:
- **Have the chains converged?** Several chains from different starts should agree with each other.
- **How many independent draws are they worth?** That number sets the precision of every estimate.

The diagnostics follow Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021), as R's posterior package and ArviZ compute them. They take `chains[c][i]`: chain c, iteration i. All chains must have the same length, at least 4 draws.

| Procedure | Meaning | Rule of thumb |
|---|---|---|
| `rhat` | rank-normalized split R-hat: do the chains, and the halves of each chain, agree in their bulk and their tails? | below 1.01 |
| `ess_bulk` | effective sample size of the rank-normalized draws: the precision of means and medians | at least 100 per chain |
| `ess_tail` | the smaller effective sample size of the 5% and 95% quantiles: the precision of intervals | at least 100 per chain |
| `ess_mean`, `ess_sd`, `ess_quantile(prob)` | effective sample sizes of those estimates | |
| `mcse_mean`, `mcse_sd`, `mcse_quantile(prob)` | Monte Carlo standard errors of the estimates | small against the posterior sd |
| `rhat_basic(split = true)` | the classical Gelman-Rubin R-hat, without rank normalization | |
| `autocovariance(x)` | the autocovariances of one chain at every lag | |
| `summarize_chains(chains, prob)` | `Chain_Summary`: the `Draws_Summary` of all draws, `mcse_mean`, `mcse_sd`, `ess_bulk`, `ess_tail`, `rhat` | |

How they are computed:
- **Split chains:** every chain is split into halves first, so that a chain that drifts disagrees with itself.
- **Rank normalization:** the ranks of the draws are replaced by normal quantiles. This makes R-hat and the bulk ESS work for heavy tails and unchanged by monotone transformations.
- **The tails' R-hat:** the same calculation on the draws' distances from their median, which catches chains with equal centres but different spreads.
- **Effective sample sizes:** these use Geyer's initial monotone sequence of autocorrelations, computed by FFT.

A single chain gives every effective sample size and standard error, but its `rhat` is NaN.

The sampler below is a plain random-walk Metropolis sampler for the Nile model of section 6. It is run twice: with steps of 25 and with steps of 2, which are too small.

```odin
// the log posterior of the Nile's mean μ and log standard deviation under
// the reference prior: -n log σ - Σ (x - μ)² / (2σ²)
log_post :: proc(x: []f64, mu, log_sigma: f64) -> f64 {
    s2 := math.exp(2 * log_sigma)
    l := -f64(len(x)) * log_sigma
    for v in x {l -= (v - mu) * (v - mu) / (2 * s2)}
    return l
}

// random-walk Metropolis: 4 chains of `draws` after `warmup`, from
// scattered starts; returns the draws of μ, chain by chain
metropolis :: proc(x: []f64, step: f64, draws, warmup: int) -> [][]f64 {
    chains := make([][]f64, 4)
    for &c in chains {
        c = make([]f64, draws)
        mu, ls := 900 + 100 * rand.norm_float64(), math.ln(170.0)
        lp := log_post(x, mu, ls)
        for i in 0 ..< warmup + draws {
            mu2, ls2 := mu + step * rand.norm_float64(), ls + step / 250 * rand.norm_float64()
            lp2 := log_post(x, mu2, ls2)
            if math.ln(rand.float64()) < lp2 - lp {mu, ls, lp = mu2, ls2, lp2}
            if i >= warmup {c[i - warmup] = mu}
        }
    }
    return chains
}

// in main, with the generator seeded by rand.create(7):
for step in ([]f64{25, 2}) {
    chains := metropolis(nile, step, 1000, 500)
    defer {for c in chains {delete(c)}; delete(chains)}
    s, _ := by.summarize_chains(chains)
    fmt.printf("step %v: mean %.2f ± %.2f (MCSE), 95%% HDI %.1f .. %.1f\n", step, s.draws.mean, s.mcse_mean, s.draws.hdi_lower, s.draws.hdi_upper)
    fmt.printf("         R-hat %.3f, ESS bulk %.0f, tail %.0f of %d draws\n", s.rhat, s.ess_bulk, s.ess_tail, 4 * 1000)
}
```

```
step 25: mean 919.18 ± 0.81 (MCSE), 95% HDI 885.4 .. 953.2
         R-hat 1.010, ESS bulk 434, tail 475 of 4000 draws
step 2: mean 918.11 ± 4.46 (MCSE), 95% HDI 881.3 .. 950.1
         R-hat 1.186, ESS bulk 15, tail 38 of 4000 draws
```

The exact posterior (section 6) has mean 919.35 and the interval 885.8 .. 952.9:
- **Steps of 25:** the run is usable. Its 4000 draws are worth about 430 independent ones, the mean is within its Monte Carlo error of 0.81, and R-hat is at the edge of 1.01.
- **Steps of 2:** the chains crawl. Their 4000 draws are worth 15, R-hat is 1.19, and the mean's Monte Carlo error is 4.5. The run says so itself: no estimate from it should be trusted.

The diagnostics of 4 chains of 100,000 draws take 0.8 s.

## 12. Accuracy and validation

Everything was compared with mpmath at 40 digits, using the closed forms of the models (Murphy's "Conjugate Bayesian analysis of the Gaussian distribution", Gelman et al.'s *Bayesian Data Analysis*). The data were the series of this guide.

The reference was itself checked in several ways:
- **Chain rule:** every log evidence was checked against the chain rule, the sum of the log one-step predictive densities, observation by observation.
- **Binomial:** its evidence was checked against quadrature over θ.
- **Normal, known σ:** its evidence was checked against the n-variate normal density with covariance σ²I + τ²11ᵀ.
- **Normal:** the marginal of μ was checked against quadrature over σ².
- **Multivariate distributions:** checked against scipy.

The results:
- **Posteriors, predictives and log evidences:** the 7 models with 2 to 4 priors each, proper, vague and improper, with and without exposures; 282 values within 7e-14.
- **Highest-density intervals:** 15 cases of 8 families, including boundary intervals and a U-shaped beta, against mpmath solving the two conditions together (equal densities and the probability). Within 5.6e-16.
- **Summaries of draws:** against numpy's quantiles and a port of ArviZ's `hdi`, within 3.5e-16.
- **Distributions:** the `stats` distributions behind the models (inverse gamma, scaled t, beta-binomial, Dirichlet, multivariate normal and t, Wishart, inverse Wishart) are covered in the statistics guide's validation section.

Identities checked in wotan itself:
- **Chain rule:** it holds for six models.
- **Jeffreys:** the Jeffreys posterior's equal-tailed interval equals `proportion_ci`'s Jeffreys interval exactly.
- **Reference prior:** its interval for a normal mean equals the t interval to 1e-13.
- **Symmetric posteriors:** their HDIs equal the equal-tailed intervals.

`bayes_conjugate_test` checks all of this, with a tolerance of 1e-12 against the references. It also checks the moments of the draws to within 5 standard errors, and `ok = false` for invalid input.

The MCMC diagnostics were checked on six sets of chains from Metropolis runs on real posteriors: the Nile model and the Potsdam hot-day rate. The sets cover these situations:
- well mixed;
- sticky, on a skewed parameter;
- not converged, with one chain started far off;
- many rejected steps, which give tied draws, with an odd length;
- a single chain;
- antithetic draws, whose effective sample size exceeds their number.

The reference is a 40-digit port of ArviZ 0.14's algorithms with directly summed autocovariances. wotan agrees with it within 5.8e-14 on 138 values: every R-hat, effective sample size, Monte Carlo standard error and autocovariance. ArviZ itself, run on the same draws, agrees with the port within 4.7e-12. Its FFT autocovariances and its formula for the Monte Carlo error of the standard deviation lose a few digits, which wotan avoids with `expm1` and `log1p`.

Two conventions are R's posterior package's rather than ArviZ's:
- **The tails' R-hat** folds around the median of all draws. ArviZ's `rhat` uses the median of the split chains, which differs only for odd lengths. ArviZ's `summary` agrees with posterior here.
- **`ess_sd`** uses (x - mean)². ArviZ squares x without centring, which for a parameter far from 0 merely repeats `ess_mean`. On the antithetic draws ArviZ reports 2322 for the standard deviation; the centred version gives 351.

`bayes_diagnostics_test` checks these values with a tolerance of 1e-12. It also checks these identities:
- `summarize_chains` agrees with the single procedures;
- the bulk and tail effective sample sizes are unchanged by a monotone transformation;
- the autocovariances equal their direct sums;
- constant chains are handled;
- independent draws give an effective sample size near their number;
- an AR(1) chain gives one near n (1 - ρ) / (1 + ρ).

## 13. Quick reference

### Conjugate models

| Procedure | Returns |
|---|---|
| `binomial_posterior(prior: st.Beta, successes, trials)` | `(st.Beta, ok)` |
| `binomial_predictive(post, trials)` | `st.Beta_Binomial` |
| `binomial_log_evidence(prior, successes, trials)` | `f64` |
| `poisson_posterior(prior: st.Gamma, counts: []int, exposure: []f64 = nil)` | `(st.Gamma, ok)` |
| `poisson_predictive(post, exposure = 1)` | `st.Negative_Binomial` |
| `poisson_log_evidence(prior, counts, exposure = nil)` | `f64` |
| `exponential_posterior(prior: st.Gamma, x)` | `(st.Gamma, ok)` |
| `exponential_predictive(post)` | `st.Gen_Pareto` (Lomax) |
| `exponential_log_evidence(prior, x)` | `f64` |
| `normal_mean_posterior(prior: st.Normal, x, sigma)` | `(st.Normal, ok)` |
| `normal_mean_predictive(post, sigma)` | `st.Normal` |
| `normal_mean_log_evidence(prior, x, sigma)` | `f64` |
| `normal_posterior(prior: Normal_Inverse_Gamma, x)` | `(Normal_Posterior, ok)` |
| `normal_inverse_gamma_marginals(params)` | `Normal_Posterior` |
| `normal_log_evidence(prior, x)` | `f64` |
| `mv_normal_posterior(prior: Normal_Inverse_Wishart, x: [][]f64, allocator)` | `(Mv_Normal_Posterior, ok)`; free with `mv_normal_posterior_destroy` |
| `normal_inverse_wishart_marginals(params, allocator)` | `(Mv_Normal_Posterior, ok)`; takes over `params`' slices |
| `mv_normal_log_evidence(prior, x)` | `f64` |
| `multinomial_posterior(prior: st.Dirichlet, counts, allocator)` | `(st.Dirichlet, ok)`; `delete` its `alpha` |
| `multinomial_log_evidence(prior, counts)` | `f64` |

### Types and constants

| Name | Meaning |
|---|---|
| `Normal_Inverse_Gamma{mu, kappa, alpha, beta}` | σ² ~ inverse gamma(alpha, beta), μ \| σ² ~ N(mu, σ² / kappa) |
| `NORMAL_REFERENCE_PRIOR` | p(μ, σ²) ∝ 1/σ²: `{0, 0, -0.5, 0}` |
| `Normal_Posterior{params, mean, variance, predictive}` | `Scaled_T`, `Inverse_Gamma`, `Scaled_T` |
| `Normal_Inverse_Wishart{mu, kappa, nu, psi}` | Σ ~ inverse Wishart(nu, psi), μ \| Σ ~ N(mu, Σ / kappa); `{kappa = 0, nu = -1}` is the reference prior |
| `Mv_Normal_Posterior{params, mean, covariance, predictive}` | `Mv_T`, `Inverse_Wishart`, `Mv_T` |

### Intervals and summaries

| Procedure | Returns |
|---|---|
| `hdi(d, prob = 0.95)` | `(lower, upper, ok)` for `Beta`, `Gamma`, `Inverse_Gamma`, `Chi_Squared`, `Log_Normal`, `Normal`, `Student_T`, `Scaled_T` |
| `hdi_draws(draws, prob = 0.95)` | `(lower, upper, ok)` |
| `summarize_draws(draws, prob = 0.95)` | `(Draws_Summary, ok)`: `n`, `mean`, `sd`, `median`, `lower`, `upper`, `hdi_lower`, `hdi_upper`, `prob` |

### MCMC diagnostics

`chains: [][]f64`, one slice per chain, equal lengths of at least 4. Invalid chains give NaN.

| Procedure | Returns |
|---|---|
| `rhat(chains)` | rank-normalized split R-hat (NaN for one chain) |
| `rhat_basic(chains, split = true)` | the classical R-hat |
| `ess_bulk(chains)`, `ess_tail(chains, prob = 0.05)` | effective sample sizes |
| `ess_mean(chains)`, `ess_sd(chains)`, `ess_quantile(chains, prob)` | effective sample sizes |
| `mcse_mean(chains)`, `mcse_sd(chains)`, `mcse_quantile(chains, prob)` | Monte Carlo standard errors |
| `autocovariance(x, allocator)` | the autocovariances at lags 0 .. n-1; `delete` it |
| `summarize_chains(chains, prob = 0.95)` | `(Chain_Summary, ok)`: `draws` (a `Draws_Summary`), `mcse_mean`, `mcse_sd`, `ess_bulk`, `ess_tail`, `rhat` |
