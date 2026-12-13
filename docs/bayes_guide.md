# Bayesian statistics guide (`bayes`)

The `bayes` package holds Bayesian inference in closed form:
- **Conjugate models:** the posterior, the predictive distribution of new data and the evidence (marginal likelihood) for binomial, Poisson, exponential, normal, multivariate normal and multinomial data.
- **Credible intervals:** equal-tailed and highest-density intervals of distributions, and summaries of posterior draws.
- **MCMC diagnostics:** the rank-normalized R-hat, bulk and tail effective sample sizes and Monte Carlo standard errors of chains of draws, as in R's posterior package and ArviZ.
- **MCMC sampling** from any posterior given by its log density: the no-U-turn sampler (NUTS) with Stan's adaptation, adaptive random-walk Metropolis and slice sampling, with chains in parallel.
- **Approximation and model comparison:** the Laplace approximation, Pareto-smoothed importance sampling (PSIS), leave-one-out cross-validation (PSIS-LOO) and WAIC, as in R's loo package.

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
12. [MCMC sampling](#12-mcmc-sampling)
13. [The Laplace approximation and importance sampling](#13-the-laplace-approximation-and-importance-sampling)
14. [Comparing models by prediction: LOO and WAIC](#14-comparing-models-by-prediction-loo-and-waic)
15. [Accuracy and validation](#15-accuracy-and-validation)
16. [Quick reference](#16-quick-reference)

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

## 12. MCMC sampling

When the posterior has no closed form, `sample` draws from it. All it needs is the log density.

```odin
Log_Density :: #type proc(x: []f64, grad: []f64, data: rawptr) -> f64
```

How to write the log density:
- **Inputs:** it takes the parameter vector `x` and your `data`.
- **Constants:** they can be left out.
- **Outside the support:** return `-Inf` there.
- **The gradient:** when `grad` is not nil and the options say `has_gradient`, also write the gradient into `grad`. Without it, NUTS uses central differences, which costs 2 × dim extra evaluations per step.

Three samplers are available:

| `sampler` | Method | Use it for |
|---|---|---|
| `.NUTS` (default) | the no-U-turn sampler of Stan, explained below | almost everything: it scales to hundreds of parameters |
| `.Metropolis` | random-walk Metropolis: Gaussian proposals with a covariance estimated during warmup, scaled to an acceptance rate of 0.234 (0.44 in one dimension) | log densities without gradients, a few parameters |
| `.Slice` | Neal's slice sampler, one coordinate at a time, with stepping out and shrinkage; widths from the warmup draws | a few parameters, no tuning, no gradients |

How NUTS works:
- **Trajectories:** Hamiltonian trajectories are doubled until they turn back on themselves.
- **The draw:** it is chosen among the trajectory's points with probabilities proportional to their densities (multinomial sampling).
- **Divergences:** a trajectory whose energy error exceeds 1000 is stopped and flagged.
- **Warmup, as in Stan:**
  - the step size is tuned by dual averaging to an average acceptance of 0.8;
  - a diagonal metric (the posterior variances) is estimated in windows of 25, 50, 100, ... iterations, between a buffer of 75 iterations at the start and 50 at the end.

**Constraints.** Sample on an unconstrained scale and add the log Jacobian of the transformation:
- **Positive parameters:** a scale or rate σ becomes `x = log σ`, and `x` is added to the log density.
- **Probabilities:** p becomes `logit p`, and log p + log(1 - p) is added.

**Options** (`Sample_Options`, zero values in brackets):
- `chains` (4), `warmup` (1000) and `draws` (1000);
- `init` (each coordinate uniform in (-2, 2), as Stan);
- `has_gradient`;
- `target_accept` (0.8 for NUTS);
- `max_depth` (10 doublings);
- `step_size` (1, the first guess);
- `serial`, to run the chains one after another.

**Chains run in parallel.** Each chain has its own generator, seeded from `context.random_generator`. So a seeded generator reproduces the draws exactly, with any number of threads.

**The result.** `Sample_Result` holds:
- the draws, `samples[(c * draws + i) * dim + j]` for chain c, draw i and coordinate j;
- the log density at each draw;
- for NUTS, per draw: the acceptance statistic, tree depth, leapfrog steps, energy and divergence flag;
- per chain: the adapted step size and metric;
- the total number of divergences.

Free it with `sample_result_destroy`.

The helpers:
- **`sample_chains(res, j)`** gives coordinate j as chains, ready for the diagnostics of section 11. Free it with `chains_destroy`.
- **`sample_summary(res)`** gives a `Chain_Summary` for every coordinate.

The eight-schools example (Rubin 1981) is the classic hierarchical model. Eight schools estimated the effect of coaching on test scores, y_j with standard errors σ_j:
- **The model:** the true effects θ_j are normal around a common mean μ with spread τ.
- **Priors:** μ ~ N(0, 5) and τ ~ half-Cauchy(0, 5).
- **Parametrization:** written as θ_j = μ + τ θ̃_j with θ̃_j ~ N(0, 1) (non-centred). This keeps the posterior easy to explore when τ is small.

```odin
Schools :: struct {
    y, sigma: [8]f64,
}

// x = (μ, log τ, θ̃_1 .. θ̃_8) with θ_j = μ + τ θ̃_j
eight_schools :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
    d := (^Schools)(data)
    mu, log_tau := x[0], x[1]
    tau := math.exp(log_tau)
    // μ ~ N(0, 5), τ ~ half-Cauchy(0, 5), and log τ's Jacobian τ
    lp := -mu * mu / 50 - math.ln(1 + tau * tau / 25) + log_tau
    if grad != nil {
        grad[0] = -mu / 25
        grad[1] = 1 - 2 * tau * tau / 25 / (1 + tau * tau / 25)
    }
    for j in 0 ..< 8 {
        t := x[2 + j] // θ̃_j ~ N(0, 1)
        theta := mu + tau * t
        r := (d.y[j] - theta) / (d.sigma[j] * d.sigma[j])
        lp += -0.5 * t * t - 0.5 * r * (d.y[j] - theta)
        if grad != nil {
            grad[0] += r
            grad[1] += r * tau * t
            grad[2 + j] = r * tau - t
        }
    }
    return lp
}

// in main, with the generator seeded by rand.create(1):
schools := Schools {
    y     = {28, 8, -3, 7, -1, 1, 18, 12},
    sigma = {15, 10, 16, 11, 9, 11, 10, 18},
}
res, _ := by.sample(eight_schools, &schools, 10, {has_gradient = true})
defer by.sample_result_destroy(&res)
fmt.printf("%d chains x %d draws, %d divergences, step sizes %.3f\n", res.chains, res.draws, res.divergences, res.step_size)

// μ directly; τ = e^(log τ) and θ_1 = μ + τ θ̃_1 transformed draw by draw
mu := by.sample_chains(res, 0)
tau := by.sample_chains(res, 1)
theta1 := by.sample_chains(res, 2)
defer {by.chains_destroy(mu); by.chains_destroy(tau); by.chains_destroy(theta1)}
for c in 0 ..< res.chains {
    for i in 0 ..< res.draws {
        tau[c][i] = math.exp(tau[c][i])
        theta1[c][i] = mu[c][i] + tau[c][i] * theta1[c][i]
    }
}
names := [3]string{"mu", "tau", "theta1"}
for ch, k in ([3][][]f64{mu, tau, theta1}) {
    s, _ := by.summarize_chains(ch)
    fmt.printf("%-7s mean %6.2f  sd %5.2f  95%% HDI %6.2f .. %6.2f  R-hat %.3f  ESS bulk %4.0f tail %4.0f\n",
        names[k], s.draws.mean, s.draws.sd, s.draws.hdi_lower, s.draws.hdi_upper, s.rhat, s.ess_bulk, s.ess_tail)
}
```

```
4 chains x 1000 draws, 0 divergences, step sizes [0.315, 0.442, 0.467, 0.399]
mu      mean   4.39  sd  3.42  95% HDI  -1.95 ..  11.32  R-hat 1.002  ESS bulk 3441 tail 2337
tau     mean   3.69  sd  3.26  95% HDI   0.00 ..  10.12  R-hat 1.001  ESS bulk 2583 tail 2039
theta1  mean   6.22  sd  5.54  95% HDI  -3.80 ..  18.30  R-hat 1.002  ESS bulk 3896 tail 3217
```

**The results.** The exact posterior means, by quadrature, are μ 4.40, τ 3.60 and θ₁ 6.21. All three are within the draws' Monte Carlo error. The run takes 7 ms.

**Shrinkage.** School 1's observed effect of 28 is pulled towards the common mean, to 6.2: with these standard errors, the schools barely differ.

**The centred form fails.** Sampling θ_j directly, with θ_j ~ N(μ, τ), creates a funnel: when τ is small, the θ_j must be very close to μ. In that form NUTS reports divergences (29 and 142 in two runs of 4000 draws) and far smaller effective sample sizes. Divergences mean that the draws miss part of the posterior; the remedy is a reparametrization like the one above.

## 13. The Laplace approximation and importance sampling

`laplace(f, data, dim, init, has_gradient)` approximates the posterior by a normal distribution:
- **Centre:** the mode, found by L-BFGS on the negative log density and polished by Newton steps.
- **Covariance:** the inverse of the negative Hessian there. The Hessian comes from differences of the gradient, with Richardson extrapolation, on steps of a tenth of each posterior standard deviation.
- **Evidence:** when the log density includes every constant, `log_evidence` = log p(mode) + d/2 log 2π + 1/2 log|Σ| approximates the log marginal likelihood.
- **Accuracy:** it is exact for normal posteriors, and the error shrinks as the posterior becomes more normal.

The result is a `Laplace_Result`, freed with `laplace_destroy`. `laplace_normal(res)` views it as an `st.Mv_Normal`.

`psis(log_ratios)` corrects such an approximation, or any proposal distribution, by importance sampling:
- **Input:** the log ratios log p(x_s) - log q(x_s) of draws x_s from the proposal q.
- **Smoothing:** the largest ratios are replaced by quantiles of a generalized Pareto distribution fitted to them (Zhang and Stephens's estimate with loo's prior).
- **Result:** the normalized log weights, their effective sample size, and the fitted shape k̂.

What k̂ says:
- **Below the threshold min(1 - 1/log10 S, 0.7)** (0.7 for 4000 draws), the weighted estimates are reliable.
- **Above 0.7,** the proposal is too narrow for the target, and no number of draws will fix it.

The hot-day rate on the log scale:

```odin
Rate :: struct {
    y:           []int,
    shape, rate: f64, // the gamma prior
}

// η = log λ: Poisson likelihood, gamma prior density of λ, Jacobian λ
log_rate :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
    d := (^Rate)(data)
    eta := x[0]
    lam := math.exp(eta)
    lp := d.shape * math.ln(d.rate) - st.log_gamma(d.shape) + d.shape * eta - d.rate * lam
    g := d.shape - d.rate * lam
    for y in d.y {
        lp += f64(y) * eta - lam - st.log_gamma(f64(y) + 1)
        g += f64(y) - lam
    }
    if grad != nil {grad[0] = g}
    return lp
}

// in main (rand.create(2) seeds the generator; hot as in section 4):
d := Rate{hot, 2, 0.2}
lap, _ := by.laplace(log_rate, &d, 1, has_gradient = true)
defer by.laplace_destroy(&lap)
sd := math.sqrt(lap.cov[0])
exact := by.poisson_log_evidence(st.Gamma{2, 5}, hot)
fmt.printf("mode of log λ %.5f, sd %.5f; log evidence %.5f (exact %.5f)\n", lap.mode[0], sd, lap.log_evidence, exact)
// importance sampling from the approximation, smoothed
S :: 4000
draws := st.sample(st.Normal{lap.mode[0], sd}, S)
defer delete(draws)
lr := make([]f64, S)
defer delete(lr)
for x, s in draws {lr[s] = log_rate([]f64{x}, nil, &d) - st.logpdf(st.Normal{lap.mode[0], sd}, x)}
ps, _ := by.psis(lr)
defer delete(ps.log_weights)
mean := 0.0
for v, s in ps.log_weights {mean += math.exp(v) * math.exp(draws[s])}
post, _ := by.poisson_posterior(st.Gamma{2, 5}, hot)
fmt.printf("k̂ %.3f, ESS %.0f of %d; E[λ]: Laplace %.4f, importance sampling %.4f, exact %.4f\n", ps.k_hat, ps.ess, S,
    math.exp(lap.mode[0] + lap.cov[0] / 2), mean, st.mean(post))
```

```
mode of log λ 2.68713, sd 0.04598; log evidence -122.59229 (exact -122.59212)
k̂ 0.160, ESS 3996 of 4000; E[λ]: Laplace 14.7050, importance sampling 14.6974, exact 14.6894
```

With 471 counts the posterior of log λ is almost normal:
- **The Laplace evidence** is off by 0.0002. That is exactly the first term of Stirling's series for log Γ(473), 1/(12 · 473).
- **k̂ = 0.16** confirms that the approximation is a good proposal.
- **The importance-sampling estimate of E[λ]** is within its Monte Carlo error (about 0.01) of the exact value.

## 14. Comparing models by prediction: LOO and WAIC

How well would a model predict data it has not seen? Leave-one-out cross-validation answers this with the expected log predictive density elpd_loo = Σ_i log p(y_i | y_-i): each observation is predicted from a fit to all the others.

PSIS-LOO estimates it from a single posterior sample:
- **The weights:** importance weights 1 / p(y_i | θ_s) turn posterior draws into draws from the posterior without observation i.
- **Smoothing:** these weights are smoothed with PSIS, and k̂ shows for which observations the estimate can be trusted.
- **WAIC** is an older, asymptotically equivalent estimate. Its warning sign is a variance of the log likelihood above 0.4 for an observation.

Both take the log likelihood as a matrix of draws by observations, `log_lik[s * n_obs + i] = log p(y_i | θ_s)`. They return a `Loo_Result`:

| Field | Meaning |
|---|---|
| `elpd`, `se` | the estimate and its standard error, sqrt(n var(elpd_i)) |
| `p` | the effective number of parameters: lpd - elpd. A p much larger than the model's parameters signals misspecification |
| `ic` | -2 elpd (LOOIC, WAIC) |
| `pointwise` | elpd_i |
| `k_hat`, `k_threshold`, `n_flagged` | for loo: each observation's k̂ and how many exceed the threshold; for waic: `n_flagged` counts variances above 0.4 |

How to use them:
- **Comparing two models:** `loo_compare(a, b)` gives the difference of two models' elpd with its standard error, from the pointwise values.
- **MCMC draws:** pass `loo_relative_eff(log_lik, n_obs, chains)` as `r_eff`. It gives the relative efficiency of each observation's draws (ESS / S), which sets the length of the tail PSIS smooths.

Do the hot days of 2010-2025 have a new rate? This compares the models of section 9, with draws from their exact posteriors:

```odin
// the log likelihood of each year's hot days at draws of the rate(s):
// rate_early for 1994-2009, rate_late for 2010-2025
hot_log_lik :: proc(hot: []int, rate_early, rate_late: []f64) -> []f64 {
    S, n := len(rate_early), len(hot)
    ll := make([]f64, S * n)
    for s in 0 ..< S {
        for y, i in hot {
            lam := rate_early[s] if i < 16 else rate_late[s]
            ll[s * n + i] = st.logpmf(st.Poisson{lam}, f64(y))
        }
    }
    return ll
}

// in main:
prior := st.Gamma{shape = 2, scale = 5}
one, _ := by.poisson_posterior(prior, hot)
early, _ := by.poisson_posterior(prior, hot[:16])
late, _ := by.poisson_posterior(prior, hot[16:])
lam := st.sample(one, 4000)
lam1 := st.sample(early, 4000)
lam2 := st.sample(late, 4000)
defer {delete(lam); delete(lam1); delete(lam2)}
ll1 := hot_log_lik(hot, lam, lam)
ll2 := hot_log_lik(hot, lam1, lam2)
defer {delete(ll1); delete(ll2)}

m1, _ := by.loo(ll1, len(hot))
m2, _ := by.loo(ll2, len(hot))
defer {by.loo_destroy(&m1); by.loo_destroy(&m2)}
for m, k in ([2]by.Loo_Result{m1, m2}) {
    fmt.printf("%s: elpd_loo %.2f ± %.2f, p_loo %.2f, max k %.2f (%d above %.2f)\n", "one rate " if k == 0 else "two rates",
        m.elpd, m.se, m.p, slice.max(m.k_hat), m.n_flagged, m.k_threshold)
}
diff, se, _ := by.loo_compare(m2, m1)
fmt.printf("two rates - one rate: %.2f ± %.2f\n", diff, se)
w1, _ := by.waic(ll1, len(hot))
w2, _ := by.waic(ll2, len(hot))
defer {by.loo_destroy(&w1); by.loo_destroy(&w2)}
fmt.printf("WAIC: %.2f and %.2f (p_waic %.2f and %.2f)\n", w1.ic, w2.ic, w1.p, w2.p)
```

```
one rate : elpd_loo -121.84 ± 10.75, p_loo 3.25, max k 0.34 (0 above 0.70)
two rates: elpd_loo -118.30 ± 9.85, p_loo 5.64, max k 0.29 (0 above 0.70)
two rates - one rate: 3.54 ± 5.66
WAIC: 243.68 and 236.53 (p_waic 3.25 and 5.60)
```

The two-rate model predicts better, by 3.5, but with a standard error of 5.7 the difference is within noise. The Bayes factor of section 9 favoured it by 22, and the two answers do not contradict each other:
- **The Bayes factor** weighs the two priors' predictions of the whole data set.
- **LOO** asks how well each fitted model predicts a new year.

A single year's count varies so much that knowing the rate better helps little.

There is a second finding: p_loo is 3.2 for a model with one parameter, and 5.6 for one with two. The years vary more than a Poisson model allows (overdispersion); a negative binomial model would fit them better.

## 15. Accuracy and validation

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

The samplers cannot be compared draw for draw with Stan; they were validated against exact posteriors instead. An estimate counts as correct when it is within a few Monte Carlo standard errors of the exact value. Calibration requires that, over many runs, (estimate - exact) / MCSE behaves like a standard normal. That checks the samplers and their error estimates together.

**The Nile model.** μ and log σ under the reference prior, over 30 runs of 4 x 1000 draws. The mean of z² should be about 1, give or take 0.26:

| Sampler | mean of μ | sd of μ | 5% quantile | 95% quantile | mean of σ |
|---|---|---|---|---|---|
| NUTS | 1.19 | 0.78 | 1.19 | 0.92 | 0.81 |
| NUTS, central differences | 1.05 | 0.99 | 0.99 | 0.83 | 1.00 |
| Metropolis | 0.67 | 0.90 | 1.54 | 1.14 | 1.65 |
| slice | 1.40 | 1.06 | 1.10 | 1.07 | 1.11 |

Metropolis is the least well calibrated. Its effective sample sizes of about 300 make its Monte Carlo errors themselves uncertain; one of its 150 values reached |z| = 4.4.

**Other targets:**
- **Eight schools:** NUTS's means of μ, τ and θ₁ agree with quadrature at 40 digits, with μ integrated out analytically given τ.
- **Correlated normal:** the posterior of Potsdam's three annual means gives correct means for NUTS and Metropolis, and correct correlations for NUTS.
- **Log-scale gamma:** Potsdam's hot-day rate, sampled on the log scale with its Jacobian, matches the gamma posterior with NUTS and the slice sampler.
- **Metric adaptation:** on 100 independent normals with scales from 1 to 100, the adapted metric reaches 1.08 · 10⁴ for the widest (exact 10⁴). The step size is about 0.45 and the mean acceptance 0.85 to 0.87, close to Stan's behaviour on such targets.
- **Neal's funnel:** in 10 dimensions, NUTS reports divergences and an R-hat of 1.12, as it should for a posterior it cannot explore.

`bayes_samplers_test` checks every estimate above to within 4.5 Monte Carlo standard errors. It also checks:
- divergences in the centred but not the non-centred eight-schools model;
- the adapted metric;
- identical draws for a seed with 1, 3 and all threads, for every sampler;
- the stored log densities;
- `ok = false` for invalid input.

**Approximation and model comparison.** These were checked on the hot-day and Nile models with one and with two rates or means. Each posterior gave 1000 draws at a deterministic lattice of probabilities, so the references use the same draws:
- **PSIS:** k̂, effective sample size and weighted mean agree with ArviZ 0.14's `_psislw` within 1.3e-13, for normal, t and two too narrow proposals. Only the narrowest exceeds the threshold. On identical log ratios the two implementations give the same k̂ to 8e-14. Building the reference uncovered that scipy 1.10's t quantile is off by 2.5e-9; its draws were recomputed with mpmath.
- **LOO and WAIC:** the totals, standard errors, effective numbers of parameters and all 264 pointwise values and k̂s agree within 1.8e-13 with loo's formulas applied to ArviZ's weights. ArviZ's own `loo` and `waic` agree too, with their variance divisor n where loo uses n - 1.
- **PSIS-LOO against exact LOO:** for these conjugate models the exact leave-one-out predictive densities are known (negative binomial and t). PSIS-LOO is within 0.0096 of them in all four models.
- **Laplace:**
  - It reproduces the exact posterior and evidence of a normal mean with known σ (to 1e-9; 1e-6 with gradients by differences).
  - For a gamma posterior on the log scale it reproduces the closed form of its own error, log Γ(a) - ((a - 1/2) log a - a + log √(2π)), to 1e-10.
  - For the Nile model with a normal-inverse-gamma prior, it gives the mode, covariance and evidence of a 40-digit mpmath computation.

`bayes_loo_test` checks these with tolerances from 1e-9 to 1e-6. It also checks `loo_compare`, `loo_relative_eff` on NUTS chains, and invalid input.

## 16. Quick reference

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

### MCMC sampling

| Procedure | Returns |
|---|---|
| `sample(f: Log_Density, data, dim, options = {}, allocator)` | `(Sample_Result, ok)`; free with `sample_result_destroy` |
| `sample_chains(res, j, allocator)` | coordinate j as `[][]f64` chains; free with `chains_destroy` |
| `sample_summary(res, prob = 0.95, allocator)` | `[]Chain_Summary`, one per coordinate; `delete` it |

| `Sample_Options` field | Meaning (zero value) |
|---|---|
| `sampler` | `.NUTS`, `.Metropolis`, `.Slice` (NUTS) |
| `chains`, `warmup`, `draws` | 4, 1000, 1000; `warmup = -1` for none |
| `init` | the start of every chain (uniform(-2, 2) per coordinate) |
| `has_gradient` | the log density fills `grad` (central differences) |
| `target_accept` | 0.8 for NUTS, 0.234 for Metropolis (0.44 in one dimension) |
| `max_depth`, `step_size` | NUTS: 10 doublings, first step 1 |
| `serial` | run the chains on the calling thread (in parallel) |

| `Sample_Result` field | Meaning |
|---|---|
| `samples` | `[(c * draws + i) * dim + j]` |
| `log_density`, `accept_stat`, `divergent`, `tree_depth`, `n_leapfrog`, `energy` | per draw, `[c * draws + i]` (`n_leapfrog` counts log density evaluations for the slice sampler) |
| `step_size`, `inv_metric` | per chain: NUTS step size and diagonal inverse metric, Metropolis scale and proposal variances, slice widths |
| `divergences` | over all chains |

### Laplace approximation, PSIS, LOO and WAIC

| Procedure | Returns |
|---|---|
| `laplace(f, data, dim, init = nil, has_gradient = false, allocator)` | `(Laplace_Result, ok)`: `mode`, `cov` (dim x dim), `log_density`, `log_evidence`; free with `laplace_destroy` |
| `laplace_normal(res)` | the approximation as `st.Mv_Normal` (a view) |
| `psis(log_ratios, r_eff = 1, allocator)` | `(Psis_Result, ok)`: normalized `log_weights` (`delete` them), `k_hat`, `ess`, `tail_length` |
| `pareto_k_threshold(S)` | min(1 - 1/log10 S, 0.7) |
| `loo(log_lik, n_obs, r_eff = nil, allocator)` | `(Loo_Result, ok)`; free with `loo_destroy` |
| `waic(log_lik, n_obs, allocator)` | `(Loo_Result, ok)` (no `k_hat`) |
| `loo_compare(a, b)` | `(diff, se, ok)`: elpd(a) - elpd(b) and its standard error |
| `loo_relative_eff(log_lik, n_obs, chains, allocator)` | ESS / S per observation from chains of draws; `delete` it |

`log_lik[s * n_obs + i] = log p(y_i | θ_s)`.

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
