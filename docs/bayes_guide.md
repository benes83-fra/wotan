# Bayesian statistics guide (`bayes`)

The `bayes` package does Bayesian inference, from conjugate models in closed form to models sampled by MCMC or approximated by optimization:
- **Conjugate models:** the posterior, the predictive distribution of new data and the evidence (marginal likelihood) for binomial, Poisson, exponential, normal, multivariate normal and multinomial data.
- **Credible intervals:** equal-tailed and highest-density intervals of distributions, and summaries of posterior draws.
- **MCMC diagnostics:** the rank-normalized R-hat, bulk and tail effective sample sizes and Monte Carlo standard errors of chains of draws, as in R's posterior package and ArviZ.
- **MCMC sampling** from any posterior given by its log density: the no-U-turn sampler (NUTS) with Stan's adaptation and a diagonal or dense metric, adaptive random-walk Metropolis and slice sampling, with chains in parallel. Sequential Monte Carlo with adaptive tempering, for posteriors with several modes and for the evidence.
- **Approximation and model comparison:** the Laplace approximation, Pareto-smoothed importance sampling (PSIS), leave-one-out cross-validation (PSIS-LOO, with moment matching where the importance weights fail) and WAIC, as in R's loo package.
- **Bayes factors:** the default Bayes factors of the t-test, correlation, proportion, contingency tables and linear regression, as in R's BayesFactor package, and bridge sampling of the evidence of any model from its posterior draws.
- **Linear regression:** the conjugate normal-inverse-gamma linear model, and Bayesian model averaging over all subsets of predictors with g-priors, as in R's BAS package.
- **Meta-analysis and regression:** random-effects meta-analysis in closed form up to one integral, as R's bayesmeta. Bayesian GLMs sampled by NUTS, as R's rstanarm and brms:
  - Gaussian, Student t, binomial, Poisson, negative binomial, gamma, ordinal, categorical and beta families, survival times (exponential, Weibull, lognormal) with right-, left- and interval-censored observations, and zero-inflated and hurdle counts whose zero probability can depend on predictors;
  - varying intercepts and slopes with LKJ-correlated effects, for crossed and nested groupings;
  - the regularized horseshoe for many predictors;
  - smooth terms of a covariate: penalized splines and Hilbert-space approximate Gaussian processes, as brms's `s()` and `gp()`;
  - distributional regression: predictors of σ, φ or the shape, as brms's `sigma ~ ...`;
  - several continuous responses at once (multivariate regression), with their residual correlations, group-level effects correlated across responses and missing responses, as brms's `mvbind(...)`;
  - average predictions, comparisons and slopes on the scale of the data, as R's marginaleffects;
  - models from DataFrame columns, with factors, interactions and grouping columns by name;
  - the likelihood on the threads for large data, and fits saved to files and loaded again.
- **Model checking and decisions:** posterior and prior predictive checks, LOO-PIT with simultaneous bands, the sampler's warnings (divergences, E-BFMI) and plots of the draws (intervals, pairs with divergences, energy, autocorrelation, Pareto k), prior and likelihood sensitivity by power-scaling (as R's priorsense, with moment matching), simulation-based calibration, K-fold cross-validation, stacking and pseudo-BMA+ model weights, regions of practical equivalence, exact A/B comparisons of proportions and rates, and the Bayesian bootstrap.
- **Your own models:** constrained parameters (positive, bounded, simplexes, ordered vectors, Cholesky factors of correlation and covariance matrices), and log densities written with the tensor package's operations, whose gradients come from its automatic differentiation, for `sample`, `laplace` and `bridge_sampling`.
- **Time series:** dynamic linear models (structural time series: trends, seasonals, regression effects) with the exact diffuse likelihood, sampled by NUTS with the states drawn by the simulation smoother; Bayesian change points, online (BOCPD) and as the exact offline posterior; stochastic volatility as a tensor model; ARIMA models with the exact likelihood and GARCH / GJR-GARCH models with normal or Student t errors, with forecasts.
- **Gaussian processes:** regression with the exact marginal likelihood (squared exponential, Matérn, rational quadratic, periodic, linear and ARD kernels, sums of them, mean functions), type-II maximum likelihood or NUTS over the hyperparameters, binary classification by the Laplace approximation, sparse regression for many data points through inducing inputs (VFE and FITC), and latent GPs in tensor models through the tensor package's Cholesky factor.
- **Variational inference:** Pathfinder and ADVI (mean-field and full-rank, deterministic or Stan's stochastic algorithm), normal approximations found by optimization, with their draws and the Pareto k̂ diagnostic; any model can use them as the `Variational` sampler.
- **Mixture models:** finite and Dirichlet process mixtures of multivariate normals, sampled by collapsed Gibbs sampling, with summaries that do not depend on the labels (density, number of clusters, co-clustering), relabeling by Stephens' algorithm, and `lp_mixture` for mixtures in tensor models.

For the package at work on real data, from download to conclusions, see the [football example](e2e_football_guide.md): twenty Bundesliga seasons with a random-effects meta-analysis, Bayes factors, a hierarchical model sampled by NUTS, PSIS-LOO and posterior predictive simulation.

The distributions it returns are those of the `stats` package. A posterior is an ordinary `st.Beta`, `st.Gamma` or `st.Scaled_T` value, so its density, tails, quantiles and draws are the procedures of the [statistics guide](stats_guide.md).

## Where to start

| Your question | Start with | Section |
|---|---|---|
| A rate, a proportion or a mean, with a prior in closed form | `binomial_posterior`, `poisson_posterior`, `normal_posterior`, ... | 2 to 8 |
| Is there an effect? A Bayes factor for a t-test, correlation, proportion or table | `ttest_bf`, `correlation_bf`, `proportion_bf`, `contingency_bf` | 15 |
| Regression with normal errors, or which predictors matter | `linear_posterior`, `regression_bma` | 16 |
| Combining the estimates of several studies | `bayes_meta` | 17 |
| Regression for counts, proportions, categories, survival times; groups and multilevel data; several responses | `bayes_glm`, `bayes_glm_from_df`, `bayes_mvreg` | 18 |
| Does the model fit? Is the prior too strong? Which model predicts better? | `bayes_glm_replicate`, `ppc_stat`, `bayes_glm_powerscale`, `bayes_glm_loo`, `loo_compare` | 19, 14 |
| A model the package does not have | `sample` with your log density, or a tensor model with automatic gradients | 12, 20 |
| Trends and seasons, change points, volatility, ARMA and GARCH | `dlm`, `bayes_changepoints`, `bayes_arma`, `bayes_garch` | 21 |
| A smooth unknown function | `gp`, or a smooth term in `bayes_glm` | 22, 18 |
| Clusters and subpopulations | `bayes_mixture` | 24 |

Whatever the model, the draws come with the same tools: the summaries of section 10, the convergence diagnostics of section 11 and LOO of section 14. Section 25 lists how each part was validated, and section 26 is the quick reference of every procedure.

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
15. [Bayes factors for common tests](#15-bayes-factors-for-common-tests)
16. [Linear regression and model averaging](#16-linear-regression-and-model-averaging)
17. [Random-effects meta-analysis](#17-random-effects-meta-analysis)
18. [Bayesian GLMs and multivariate regression](#18-bayesian-glms-and-multivariate-regression)
19. [Checking models and making decisions](#19-checking-models-and-making-decisions)
20. [Your own models: constraints and automatic differentiation](#20-your-own-models-constraints-and-automatic-differentiation)
21. [Time series: state space models, change points and volatility](#21-time-series-state-space-models-change-points-and-volatility)
22. [Gaussian processes](#22-gaussian-processes)
23. [Variational inference](#23-variational-inference)
24. [Mixture models](#24-mixture-models)
25. [Accuracy and validation](#25-accuracy-and-validation)
26. [Quick reference](#26-quick-reference)

## 1. Setup

```odin
import by "wotan/bayes"
import st "wotan/stats"
import "core:fmt"
import "core:math"
```

The examples use real data from the German Weather Service's station at Potsdam (3987) and the Nile's annual flow at Aswan.

The conjugate models of sections 2 to 8 hardly allocate: the posteriors of the univariate models are values. The exceptions:
- the multivariate normal posterior, freed with `mv_normal_posterior_destroy`;
- the multinomial posterior's `alpha`, freed with `delete`;
- `st.sample`, `st.dirichlet_mean` and the other multivariate means of `stats`.

Everything that samples allocates its draws, in `context.allocator` or the allocator passed to it. Every result type has its own `_destroy` procedure, named in the sections and the quick reference.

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

`.Variational` is not MCMC: it returns independent draws from a normal approximation (section 23).

How NUTS works:
- **Trajectories:** Hamiltonian trajectories are doubled until they turn back on themselves.
- **The draw:** it is chosen among the trajectory's points with probabilities proportional to their densities (multinomial sampling).
- **Divergences:** a trajectory whose energy error exceeds 1000 is stopped and flagged.
- **Warmup, as in Stan:**
  - the step size is tuned by dual averaging to an average acceptance of 0.8;
  - the metric is estimated in windows of 25, 50, 100, ... iterations, between a buffer of 75 iterations at the start and 50 at the end: the posterior variances, or with `metric = .Dense` the whole covariance (the end of this section).

**Constraints.** Sample on an unconstrained scale and add the log Jacobian of the transformation:
- **Positive parameters:** a scale or rate σ becomes `x = log σ`, and `x` is added to the log density.
- **Probabilities:** p becomes `logit p`, and log p + log(1 - p) is added.

**Options** (`Sample_Options`, zero values in brackets):
- `chains` (4), `warmup` (1000) and `draws` (1000);
- `init` (each coordinate uniform in (-2, 2), as Stan), `inits`, `init_radius` and `init_jitter`: where the chains start, below;
- `has_gradient`;
- `target_accept` (0.8 for NUTS);
- `max_depth` (10 doublings);
- `step_size` (1, the first guess);
- `metric` (`.Diagonal`) and `inv_metric`, the metric to start from (the identity);
- `serial`, to run the chains one after another.

**Where the chains start.** Without `init`, every coordinate of every chain starts uniform in (-`init_radius`, `init_radius`), (-2, 2) by default as in Stan. `init` starts every chain at the same point; `init_jitter` adds uniform(-j, j) noise to each coordinate of each chain. `inits` gives one start per chain, chains × dim values row by row: for example far-apart points you chose, or draws of a pilot fit or of `variational` (section 23).

Chains that start apart are what makes R-hat useful. A posterior with two equal modes at ±4 (sd 0.4), which NUTS cannot cross:
- **One start for all chains** (`init = {-4}`): every chain stays at -4, R-hat is 1.002, and nothing hints at the second mode.
- **Starts in both modes** (`inits = {-4, 4, -4, 4}`): each chain stays in its own mode, and R-hat is 1.74. Rank-normalized R-hat cannot grow much beyond that for chains that never mix.

The models' own starts (`bayes_glm`, `gp`, `dlm`) put every chain at the same point near the data. Give them `init_jitter` (or your own `inits`) to start the chains apart.

**Chains run in parallel.** Each chain has its own generator, seeded from `context.random_generator`. So a seeded generator reproduces the draws exactly, with any number of threads.

**Threads inside a chain.** A log density may run its own loops on the threads with `util.parallel_for`. Inside the parallel chains, each chain's loops get a share of the threads: with 16 threads and 4 chains, 4 each. `bayes_glm` does this from 1024 observations (section 18), and so does the exact GP likelihood from 256 points (section 22). `util.parallel_max_threads` caps the threads (1: everything on the calling thread). Such loops add their parts in a fixed order, so the draws stay the same with any number of threads.

**The result.** `Sample_Result` holds:
- the draws, `samples[(c * draws + i) * dim + j]` for chain c, draw i and coordinate j;
- the log density at each draw;
- for NUTS, per draw: the acceptance statistic, tree depth, leapfrog steps, energy and divergence flag;
- per chain: the adapted step size and metric (dim values, or dim x dim with a dense metric);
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

### Correlated posteriors: the dense metric

NUTS explores best a posterior that looks like a standard normal. The metric rescales it before the trajectories start: the momentum is drawn from a normal whose covariance is the metric's inverse, and the trajectories then move as if the posterior had the metric's shape divided out. The default metric, the posterior variances, removes different scales, but not correlations. Along a narrow diagonal ridge the step size must fit the ridge's width while the trajectory has to run its whole length, so the trees grow deep.

`metric = .Dense` estimates the whole posterior covariance in warmup instead, as Stan's `dense_e`:
- **What it fixes:** strong linear correlations, such as uncentred predictors or nearly collinear ones.
- **What it costs:** every leapfrog step multiplies by a dim x dim matrix, O(dim²) instead of O(dim). The warmup draws must also estimate dim(dim + 1)/2 values, which takes more of them for many parameters.
- **What it cannot fix:** a posterior whose shape changes from place to place, such as a funnel. No single metric fits it; reparametrize instead.

`inv_metric` sets the metric to start from: dim variances, or with `.Dense` a dim x dim covariance, row-major. A previous run's `res.inv_metric` for one chain can be reused this way. Warmup replaces it; with fewer than 20 warmup iterations it is kept, and only the step size is tuned.

**UScrime on the raw predictors.** The crime rates of 47 US states (MASS's UScrime) against all 15 predictors in their own units, with the reference prior p(β, σ²) ∝ 1/σ². The posterior is exactly known (β is multivariate t). The coefficients are correlated: -0.97 for the two police spendings, -0.77 for the two unemployment rates, -0.63 for the intercept and the sex ratio:

```odin
Crime :: struct {
    x: []f64, // 47 x 16, a column of ones first
    y: []f64,
}

// x = (β_0 .. β_15, log σ²): log p = -(n/2) log σ² - |y - X β|² / (2σ²)
uscrime :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
    d := (^Crime)(data)
    n, k := len(d.y), 16
    e := math.exp(-x[k])
    ssr := 0.0
    if grad != nil {for j in 0 ..< k {grad[j] = 0}}
    for i in 0 ..< n {
        r := d.y[i]
        for j in 0 ..< k {r -= d.x[i * k + j] * x[j]}
        ssr += r * r
        if grad != nil {for j in 0 ..< k {grad[j] += d.x[i * k + j] * r * e}}
    }
    if grad != nil {grad[k] = -f64(n) / 2 + ssr * e / 2}
    return -f64(n) / 2 * x[k] - ssr * e / 2
}

crime := Crime{x, y}
res, _ := by.sample(uscrime, &crime, 17, {has_gradient = true, metric = .Dense})
defer by.sample_result_destroy(&res)
```

| metric | leapfrog steps per draw | draws at the depth limit | time | smallest bulk ESS | ESS per second |
|---|---|---|---|---|---|
| diagonal | 445 | 12 | 1.01 s | 1899 | 1900 |
| dense | 7.3 | 0 | 0.14 s | 2580 | 18 950 |

Both agree with the exact posterior: their means and standard deviations are within 2.7 Monte Carlo standard errors of it. The dense metric needs 60 times fewer gradient evaluations per draw, and gives ten times the effective draws per second. The correlations of its adapted metric are within 0.2 of the exact ones in every chain.

**In the models.** `bayes_glm`, `gp` and `dlm` pass `sample` options through, so `{sample = {metric = .Dense}}` works for them too. `bayes_glm` already centres the predictors and scales its priors, which removes most of the correlation. On UScrime's log crime rate with the default priors the dense metric takes 41 instead of 64 leapfrog steps per draw, and gives 3200 instead of 2550 effective draws per second. What remains is the pair of police spendings (correlation 0.99 between the predictors), whose slopes trade off against each other:

![UScrime, bayes_glm with a dense metric: the slopes of police spending in 1960 and 1959 trade off](images/bayes_pairs_police.png)

![UScrime: standardized slopes with their medians, 50% and 90% intervals](images/bayes_intervals_uscrime.png)

For the horseshoe of section 18 the dense metric is slower, 236 against 391 effective draws per second. Its posterior is a set of funnels whose shape changes with the global scale, which no single metric fits.

### Several modes and the evidence: sequential Monte Carlo

`smc` (sequential Monte Carlo with adaptive tempering, as PyMC's `sample_smc`) moves a cloud of particles from the prior to the posterior through the distributions prior × likelihood^β, with β rising from 0 to 1. Each stage does three things:
- **The next β:** chosen so that the weights likelihood^(β_new - β) keep half the particles' effective sample size (`ess_threshold`).
- **Resampling:** the particles are resampled by those weights. The mean weight multiplies the estimate of the evidence.
- **Moves:** each particle takes Metropolis steps that leave the stage's distribution unchanged: independent proposals from a multivariate t with 5 degrees of freedom and the particles' mean and covariance (`.Independent`, the default), or a random walk with their covariance (`.Random_Walk`). The particles step until 99% of them have accepted a move since the resampling and no coordinate's rank correlation with where it started the stage exceeds 0.1 (`correlation`), at most 100 times (`max_steps`).

It needs the prior and the likelihood apart, and draws from the prior:

```odin
model := by.Smc_Model {
    log_prior  = my_log_prior,   // normalized, with the Jacobian of the sampled scale
    log_lik    = my_log_lik,     // with its constants
    prior_draw = my_prior_draw,  // proc(x: []f64, data: rawptr): a draw on the sampled scale
    data       = &data,
}
res, ok := by.smc(model, dim)     // 4 runs of 2000 particles
defer by.smc_destroy(&res)
// res.draws (runs as chains), res.log_evidence ± res.log_evidence_se, res.betas, res.steps
```

The runs are independent. Their spread gives the evidence's standard error and R-hat between runs. The particles of a run are not a Markov chain, so effective sample sizes computed from them as if they were (`ess_bulk`) do not apply. The particles of a run move in parallel; the procedures must allow calls from several threads.

**Several modes.** The two equal-width modes at ±4 from above, now holding 30% and 70% of the posterior (a N(0, 10²) prior):
- **NUTS from random starts:** each chain stays in the mode it finds. Here three chains of four settled in the mode at -4, so the draws give it 75% instead of 30%. R-hat is 1.53, which flags the problem but cannot fix it.
- **SMC** (33 ms): the particles spread over both modes while β is small, and resampling keeps each mode's share. The mode at +4 gets 71.4% of the draws, R-hat is 1.000, and the log evidence is -3.306 ± 0.008 (exact -3.302).

**The evidence.** `bayes_glm` takes `sampler = .SMC` (settings in `sample.smc`; runs default to `chains`, particles to `draws`), when every prior is proper. The fit then has `log_evidence` and `log_evidence_se`. `bayes_glm_smc_model` gives the model's prior, likelihood and prior draws for calling `smc` directly. On the bioChemists articles of section 18:

| model | SMC log evidence | time | bridge sampling of NUTS | time |
|---|---|---|---|---|
| Poisson | -1678.68 ± 0.02 | 3.7 s | -1678.66 | 0.7 s |
| negative binomial | -1589.33 ± 0.05 | 11.2 s | -1589.19 | 3.7 s |
| zero-inflated NB | -1593.37 ± 0.09 | 20.1 s | -1593.32 | 6.1 s |
| hurdle NB | -1615.60 ± 0.04 | 28.0 s | -1615.57 | 6.1 s |
| hurdle NB, π on the 5 predictors | -1598.46 ± 0.04 | 63.8 s | -1598.45 | 8.4 s |

What the table shows:
- **Agreement:** the two estimators agree within 0.05, except for the negative binomial (0.14, 2.8 standard errors; a run with 8 instead of 4 gives -1589.25 ± 0.03).
- **The Bayes factors** favour the plain negative binomial: e^4.0 ≈ 57 over the zero-inflated NB and e^9.1 ≈ 9,200 over the hurdle model with predictors of π (bridge sampling: e^4.1 and e^9.3). LOO put that hurdle model level with the negative binomial (+2.0 ± 4.4). The evidence averages the likelihood over the prior, so the zero part's six extra parameters cost it what their prior spreads over values the data rule out. LOO judges the fitted model's predictions.
- **Cost:** SMC takes 3 to 8 times as long as NUTS with bridge sampling. Its strengths are posteriors with several modes, where NUTS and the normal proposal of bridge sampling both fail, and the evidence without a separate fit.

**How it can go wrong.** Resampling duplicates particles. If the moves do not separate the copies, the cloud is too narrow: the evidence comes out low, and its standard error too small. Both parts of the stopping rule matter:
- **Every copy must move.** With independent proposals, an accepted step replaces the particle by a fresh draw. The correlation with the start then measures the share of particles that have not moved yet, and 0.1 leaves 6 to 10% of them as copies. Stopping on the correlation alone, the bioChemists models' log evidences come out 0.1 to 0.5 low, several standard errors.
- **The cloud must move away from its start.** A random walk accepts often but moves little: most particles moving once is not enough.
- **The proposal's tails:** with normal instead of t proposals, the particles of early, prior-like stages miss the heavy tails of a normal-inverse-gamma prior, and the Swiss regression's log evidence comes out 0.03 too high on average, about one standard error of the estimate from 8 runs.

`res.steps` shows the steps per stage: stages at `max_steps` did not reach the rule, and need more steps or the other kernel.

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

### When k̂ is high: moment matching

An observation with a high k̂ is one the fit depends on: without it, the posterior moves so far that reweighting the draws by 1 / p(y_i | θ) no longer works. Its elpd_i is then unreliable, and so is the total. Usually only a few observations are affected, and refitting the model once per observation would fix them, at the cost of one fit each.

Moment matching (Paananen, Piironen, Bürkner and Vehtari 2021; R's `loo_moment_match`) fixes them without refitting:
- **Moving the draws:** the draws are moved towards the posterior without observation i by affine maps on the unconstrained scale. The maps match the weighted mean, then also the marginal variances, then the covariance, as in power-scaling's moment matching (section 19). A map is kept when it lowers k̂, until k̂ is at or below the threshold.
- **The split step:** half of the draws are then moved by the combined map and half are kept. Weighting them against the mixture of the two makes the estimate consistent, even where the maps cannot reach the leave-one-out posterior exactly.

Moving draws needs the model itself, not only its log likelihood at the draws. A `Loo_Model` holds the posterior's log density on the unconstrained scale (as for `sample`) and `log_lik_i(x, i, data)`, the log likelihood of one observation. For a `bayes_glm` fit, `bayes_glm_loo(&fit, moment_match = true)` does everything.

Seizure counts of 59 epilepsy patients (MASS's epil: four two-week visits each, with treatment, log baseline count and log age as predictors and an indicator of the fourth visit) are far more variable than a Poisson model allows. One visit is extreme: patient 49 had 102 seizures in the first two weeks.

```odin
o := by.Bayes_Glm_Options {
    prior           = {kind = .Normal, scale = 1},
    prior_intercept = {kind = .Normal, loc = 2, scale = 2.5},
}
pois, _ := by.bayes_glm(x, seizures, 4, .Poisson, o)
nb, _ := by.bayes_glm(x, seizures, 4, .Negative_Binomial, o)
plain, _ := by.bayes_glm_loo(&pois)
mm, _ := by.bayes_glm_loo(&pois, moment_match = true)     // 0.19 s
nbl, _ := by.bayes_glm_loo(&nb, moment_match = true)
names := [3]string{"Poisson:          ", "moment matched:   ", "negative binomial:"}
for r, k in ([3]by.Loo_Result{plain, mm, nbl}) {
    fmt.printf("%s elpd_loo %.2f ± %.2f, p_loo %.2f, max k %.2f (%d above %.2f)\n", names[k], r.elpd, r.se, r.p,
        slice.max(r.k_hat), r.n_flagged, r.k_threshold)
}
for i in 0 ..< len(seizures) {
    if mm.mm_steps[i] > 0 {
        fmt.printf("visit %d: k %.2f -> %.2f after %d map(s), elpd_i %.2f -> %.2f\n", i, plain.k_hat[i], mm.k_hat[i],
            mm.mm_steps[i], plain.pointwise[i], mm.pointwise[i])
    }
}
diff, se, _ := by.loo_compare(nbl, mm)
fmt.printf("negative binomial - Poisson: %.1f ± %.1f\n", diff, se)
```

```
Poisson:           elpd_loo -876.35 ± 75.59, p_loo 33.13, max k 1.16 (1 above 0.70)
moment matched:    elpd_loo -875.97 ± 75.45, p_loo 32.74, max k 0.63 (0 above 0.70)
negative binomial: elpd_loo -657.15 ± 17.73, p_loo 6.22, max k 0.36 (0 above 0.70)
visit 192: k 1.16 -> 0.29 after 1 map(s), elpd_i -30.68 -> -30.30
negative binomial - Poisson: 218.8 ± 62.1
```

What the results show:
- **The flagged visit:** its k̂ of 1.16 drops to 0.29 after one map. The exact value, from the ratio of two evidences (with and without the visit), is -30.284, so moment matching is 0.02 off where plain PSIS was 0.4 off.
- **The comparison:** here the correction is small next to the standard error. The negative binomial model predicts far better, by 219 ± 62, and needs no matching: its largest k̂ is 0.36.
- **What p_loo says:** 33 effective parameters for a Poisson model with 5 is the sign of misspecification noted at the start of this section. Moment matching makes the estimate right; it does not make the model right.

For your own models, call `loo_moment_match(model, upars, dim, n_obs)` with the sampler's draws (`Sample_Result.samples`). `Loo_Result.mm_steps` holds the maps kept per observation (0: not moved), and `k_hat` holds k̂ after matching.

Things to know:
- **Thread safety:** the model's functions run in parallel over the draws, so they must be safe to call from several threads.
- **Cost:** each map costs one evaluation of the log density and of one observation's log likelihood per draw. If you already have the log likelihood matrix, pass it as `log_lik` (`bayes_glm_loo` passes `fit.log_lik`); otherwise it is evaluated from the model.
- **Options:** `Loo_Mm_Options` sets the most maps per observation (`max_iter`, 30), the threshold (`k_threshold`, 0 = `pareto_k_threshold(S)`), and `no_cov` and `no_split` to skip the covariance map and the split step. Without the split step, the estimate is biased where the maps fall short. On the stack loss data of section 25 it was about 4 times further from the exact values.

## 15. Bayes factors for common tests

Section 9 compared models through their evidence. For the standard tests there are default Bayes factors, whose priors were designed for the test itself (Jeffreys; Rouder, Morey and Wagenmakers). They are the Bayes factors of R's BayesFactor package and of JASP:

| Procedure | Null | Alternative's prior |
|---|---|---|
| `ttest_bf`, `ttest_bf_t` | the standardized effect δ = 0 (the mean difference over the standard deviation) | δ ~ Cauchy(0, r), the JZS prior |
| `correlation_bf`, `correlation_bf_r` | ρ = 0 | a stretched beta, (ρ + 1)/2 ~ Beta(1/κ, 1/κ) |
| `proportion_bf` | p = p0 | logit p ~ Logistic(logit p0, r) |
| `contingency_bf` | rows and columns independent | Dirichlet(a, ..., a) on the cell probabilities (Gunel and Dickey) |
| `regression_bf`, `regression_bf_r2` | only an intercept | a g-prior on the coefficients: Zellner-Siow, hyper-g, hyper-g/n or a fixed g |

Every procedure returns `(log_bf, ok)`, the natural log of BF₁₀, the Bayes factor of the alternative over the null:
- **Positive** favours the effect; **negative** favours the null. BF₀₁ = 1/BF₁₀ = `exp(-log_bf)`.
- **Two alternatives** compare by the difference of their log Bayes factors, since the null cancels.
- **The defaults** are BayesFactor's "medium" priors: `TTEST_SCALE` = √2/2, `CORRELATION_KAPPA` = 1/3, `PROPORTION_SCALE` = 1/2, `REGRESSION_SCALE` = √2/4. JASP's default for correlations is κ = 1, the uniform prior.

The values are exact, not simulated: each is a one-dimensional integral, computed on the log scale to about 1e-13 by `st.log_integrate`.

### t-tests

```odin
sleep1 := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0} // extra hours of sleep, drug 1
sleep2 := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}    // the same ten patients, drug 2
two, _ := by.ttest_bf(sleep2, sleep1, paired = true)
more, _ := by.ttest_bf(sleep2, sleep1, paired = true, lo = 0)
t, _ := st.t_test_paired(sleep2, sleep1)
fmt.printf("sleep: t = %.2f, p = %.4f; BF10 %.2f, for more sleep %.2f\n", t.statistic, t.p_value, math.exp(two), math.exp(more))

// Darwin's Zea mays: crossed minus self-fertilized plants, eighths of an inch
darwin := []f64{49, -67, 8, 16, 6, 23, 28, 41, 14, 29, 56, 24, 75, 60, -48}
bf, _ := by.ttest_bf(darwin)
td, _ := st.t_test_one_sample(darwin)
fmt.printf("Darwin: t = %.2f, p = %.4f; BF10 %.2f\n", td.statistic, td.p_value, math.exp(bf))
```

```
sleep: t = 4.06, p = 0.0028; BF10 17.26, for more sleep 34.42
Darwin: t = 2.15, p = 0.0497; BF10 1.54
```

The two data sets give opposite pictures:
- **Student's sleep data** (Cushny and Peebles): the second drug gives more sleep, with a Bayes factor of 17. BayesFactor's `ttestBF` prints the same 17.25888. The one-sided alternative (`lo = 0`: δ > 0) doubles it, as a directional hypothesis that the data agree with should.
- **Darwin's plants** are significant at 5%, yet the Bayes factor is 1.5: the data barely move the odds. A p-value just below 0.05 is weak evidence. With the wider priors r = 1 and √2 the factor drops to 1.31 and 1.05.

The options:
- **One or two samples:** `ttest_bf(x)` tests the mean of x against `mu` (0). With `y` it is the two-sample test with pooled variance, δ = (mean of x - mean of y - mu)/σ, and with `paired = true` the one-sample test of x - y.
- **From a t statistic:** `ttest_bf_t(t, n1, n2 = 0)` takes a published t statistic and the sample size(s).
- **Intervals:** `lo` and `hi` restrict the alternative to δ in [lo, hi], with the Cauchy prior truncated there. `lo = 0` is "a positive effect", `hi = 0` "a negative one". For an interval such as [0.2, 1.5], the Bayes factor against a different interval hypothesis is the difference of the two log Bayes factors.

The interval tests integrate the noncentral t density over δ. The whole line uses Rouder's integral over g, where δ | g ~ N(0, g r²) and g has an inverse gamma(1/2, 1/2) distribution.

### Correlations and proportions

```odin
years: [100]f64
for &y, i in years {y = f64(1871 + i)}
two, _ := by.correlation_bf(years[:], nile)
neg, _ := by.correlation_bf(years[:], nile, hi = 0)
fmt.printf("Nile against year: BF10 %.0f, for a decline %.0f\n", math.exp(two), math.exp(neg))

// Mendel: 5474 round and 1850 wrinkled peas; his theory says 3/4 round
peas, _ := by.proportion_bf(5474, 7324, p0 = 0.75)
fmt.printf("Mendel: %.4f round; BF01 %.1f for 3:1\n", 5474.0 / 7324, math.exp(-peas))
```

```
Nile against year: BF10 18135, for a decline 36270
Mendel: 0.7474 round; BF01 26.0 for 3:1
```

The Nile's flow fell over the century (r = -0.47), decisively. Mendel's peas support his 3:1 ratio by a factor of 26. A point null can gain support, which a p-value cannot give.

How they work:
- **The correlation test** uses the exact sampling density of r for bivariate normal data. Over the whole range it uses Ly, Verhagen and Wagenmakers' closed form with a hypergeometric function. For intervals (`lo`, `hi` in [-1, 1]) it integrates over ρ; BayesFactor uses Jeffreys' approximation of the likelihood there, which differs in the third or fourth digit.
- **The proportion test**'s interval is on p (`lo = p0`: p > p0). Its prior is centred on the null, so `p0` and `r` define both hypotheses.

### Contingency tables

Whether rows and columns of a table are associated depends on how the counts arose. The sampling plan decides which totals are random under the null:

| `Contingency_Sampling` | Fixed by design |
|---|---|
| `.Poisson` | nothing: counts collected over a period |
| `.Joint_Multinomial` | the grand total |
| `.Rows_Fixed`, `.Cols_Fixed` | the row (column) totals: one multinomial per row (column), as in a trial with fixed group sizes |
| `.Hypergeometric` | both margins, as in Fisher's tea tasting; 2 x 2 tables only |

The table is row-major, `cols` columns, as for `st.chi_square_contingency`. `a` (1, at least 1) is the Dirichlet parameter of every cell under the alternative.

Berkeley's graduate admissions of 1973 are the classic case of Simpson's paradox:

```odin
// admitted and rejected men, then women, for departments A to F
depts := [6][4]f64{
    {512, 313, 89, 19}, {353, 207, 17, 8}, {120, 205, 202, 391},
    {138, 279, 131, 244}, {53, 138, 94, 299}, {22, 351, 24, 317},
}
total: [4]f64
for d in depts {for v, k in d {total[k] += v}}
all, _ := by.contingency_bf(total[:], 2, .Joint_Multinomial)
fmt.printf("all departments: log10 BF10 %.1f\n", all / math.LN10)
for &d, k in depts {
    bf, _ := by.contingency_bf(d[:], 2, .Joint_Multinomial)
    fmt.printf("  %c: men %.0f%%, women %.0f%% admitted: BF10 %.3g\n", 'A' + rune(k),
        100 * d[0] / (d[0] + d[1]), 100 * d[2] / (d[2] + d[3]), math.exp(bf))
}
```

```
all departments: log10 BF10 19.0
  A: men 62%, women 82% admitted: BF10 835
  B: men 63%, women 68% admitted: BF10 0.0672
  C: men 37%, women 34% admitted: BF10 0.165
  D: men 33%, women 35% admitted: BF10 0.146
  E: men 28%, women 24% admitted: BF10 0.21
  F: men 6%, women 7% admitted: BF10 0.0836
```

Pooled, the evidence that admission depended on sex is overwhelming (BF₁₀ = 10¹⁹): 44.5% of men and 30.4% of women were admitted. Within departments it vanishes:
- **Department A** admitted women more often, decisively (BF₁₀ = 835).
- **The other five** favour independence, by factors of 5 to 15.

Women applied mostly to the departments that admitted few applicants of either sex. The sampling plan matters, but not to the conclusion: for department A the four plans give 1112 (Poisson), 835 (joint), 1352 (rows fixed) and 607 (columns fixed).

### Regression

`regression_bf(x, y, p)` compares a linear model with `p` predictors and an intercept against the intercept-only model. `x` is n x p, row-major, without the intercept column; the procedure also returns R². `regression_bf_r2(r2, n, p)` does the same from a published R². Two models compare by the difference of their log Bayes factors.

The prior on the coefficients is β | g, σ ~ N(0, g σ² (XᵀX)⁻¹) for the centred predictors. The `G_Prior` sets the distribution of g:

| `G_Prior` | g | |
|---|---|---|
| `ZELLNER_SIOW` (default) | inverse gamma(1/2, r² n/2), r = `REGRESSION_SCALE` = √2/4 | multivariate Cauchy coefficients with scale r; BayesFactor's `regressionBF` |
| `HYPER_G`, `HYPER_G_N` | g/(1 + g), or g/n over 1 + g/n, ~ Beta(1, a/2 - 1), a = 3 | Liang et al. 2008 |
| `{kind = .Fixed_g, g = ...}` | fixed: g = n is the unit information prior | closed form |

Which predictors explain fertility in the 47 French-speaking provinces of Switzerland in 1888?

```odin
// swiss: R's swiss data, 47 rows of fertility, agriculture, examination,
// education, Catholic and infant mortality; fertility: its first column
n := len(swiss)
models := [][]int{{1, 2, 3, 4, 5}, {1, 3, 4, 5}, {3, 4, 5}, {3}} // columns of the predictors
for cols in models {
    p := len(cols)
    x := make([]f64, n * p)
    defer delete(x)
    for row, i in swiss {for c, j in cols {x[i * p + j] = row[c]}}
    bf, r2, _ := by.regression_bf(x, fertility, p)
    fmt.printf("%v: R² %.3f, log BF10 %.2f\n", cols, r2, bf)
}
```

```
[1, 2, 3, 4, 5]: R² 0.707, log BF10 17.00
[1, 3, 4, 5]: R² 0.699, log BF10 18.05
[3, 4, 5]: R² 0.663, log BF10 17.39
[3]: R² 0.441, log BF10 10.38
```

The columns are agriculture, examination, education, Catholic and infant mortality. Dropping examination raises the Bayes factor by e^1.05 = 2.9: it adds too little to R² to pay for its parameter. Dropping agriculture as well lowers it by e^0.66 = 1.9, so agriculture stays. Education alone is far behind, by e^7.67 ≈ 2100 against the best model.

### Bridge sampling: the evidence of any model

The tests above have their Bayes factors in closed form. For any other model, `bridge_sampling` estimates the log evidence from posterior draws, as R's bridgesampling package does. The Bayes factor of two models is then the exponential of the difference of their log evidences.

```odin
res, _ := by.sample(log_density, &data, dim)
defer by.sample_result_destroy(&res)
b, ok := by.bridge_sampling(log_density, &data, res.samples, dim, res.chains)
// b.log_evidence, b.rel_error
```

How it works:
- **The proposal:** the first half of each chain fits a normal distribution, by its mean and covariance.
- **The estimate:** the second half, with as many draws from the proposal, enters Meng and Wong's iterative bridge estimate. The posterior draws count by their effective sample size.
- **Its error:** `rel_error` is the approximate relative error of the evidence (Frühwirth-Schnatter's formula). A relative error of 0.01 in the evidence is an error of about 0.01 in the log evidence.

The log density must be complete, unlike for sampling, because the evidence depends on every constant:
- the prior's normalizing constants;
- the likelihood's 2π terms;
- the log Jacobian, for parameters sampled on a transformed scale.

The Nile's model of section 9, with the normal-inverse-gamma prior written out in full and sampled on (μ, log σ²):

```
one mean: -658.650 (± 2.1e-03), exact -658.652
two means: -633.035 (± 3.6e-03, 2.7e-03), exact -633.043
Bayes factor 1.33e+11 (exact 1.32e+11)
```

The bridge estimates are within their estimated errors of the exact evidences, and the Bayes factor for a new mean from 1899 is section 9's. The normal proposal suits posteriors that are roughly normal on the sampling scale. For heavy tails, many modes or hundreds of parameters, check the estimate with a second run or another seed, or with sequential Monte Carlo (section 12), which estimates the evidence in another way.

## 16. Linear regression and model averaging

### The conjugate linear model

`linear_posterior(x, y, k, prior)` fits y = Xβ + ε, ε ~ N(0, σ² I), with the conjugate normal-inverse-gamma prior:

- σ² ~ Inverse_Gamma{alpha, beta};
- β | σ² ~ N(mean, σ² precision⁻¹).

`x` is the full n x k design matrix, row-major. Include a column of ones for an intercept. A precision of nil (or zero) is flat, and `alpha = beta = 0` gives p(σ²) ∝ 1/σ². The zero value `Linear_Prior{}` is therefore the reference prior p(β, σ²) ∝ 1/σ².

The posterior has the same form, so all of it is exact:

| Field or procedure | Distribution |
|---|---|
| `post.coefficients` | β: `st.Mv_T` with 2αn degrees of freedom |
| `post.variance` | σ²: `st.Inverse_Gamma{αn, βn}` |
| `linear_coefficient(post, j)` | one coefficient: `st.Scaled_T` |
| `linear_mean_response(post, x_new)` | the regression line at x_new: `st.Scaled_T` |
| `linear_predictive(post, x_new)` | a new observation at x_new: `st.Scaled_T` |
| `linear_log_evidence(x, y, k, prior)` | log p(y), for a proper prior |

Under the reference prior, the posterior mean is the least-squares estimate. The equal-tailed intervals are the classical t confidence and prediction intervals. Swiss fertility in 1888 on the five predictors of section 15:

```odin
// x: 47 x 6, a column of ones and the five predictors; y: fertility
post, _ := by.linear_posterior(x, y, 6)
defer by.linear_posterior_destroy(&post)
for j in 0 ..< 6 {
    c := by.linear_coefficient(post, j)
    fmt.printf("%-17s %8.3f  [%8.3f, %8.3f]\n", names[j], c.loc,
               st.scaled_t_ppf(c, 0.025), st.scaled_t_ppf(c, 0.975))
}
pr := by.linear_predictive(post, []f64{1, 50, 15, 10, 40, 20})
```

```
intercept           66.915  [  45.294,   88.536]
agriculture         -0.172  [  -0.314,   -0.030]
examination         -0.258  [  -0.771,    0.255]
education           -0.871  [  -1.241,   -0.501]
catholic             0.104  [   0.033,    0.175]
infant mortality     1.077  [   0.306,    1.848]
```

A province with 50% in agriculture, 15% top examination marks, 10% beyond primary school, 40% Catholics and 20% infant mortality is predicted at 71.4. Its 95% predictive interval is [56.8, 86.1]. The interval for the mean fertility of such provinces is [69.2, 73.7], much narrower.

With a prior on the slopes, each N(0, σ²), and σ² ~ Inverse_Gamma{2, 50}, the intervals narrow slightly. The data dominate this prior:

```odin
prec := make([]f64, 36)        // 6 x 6, the intercept's row and column stay 0: flat
for j in 1 ..< 6 {prec[j * 6 + j] = 1}
post, _ := by.linear_posterior(x, y, 6, {precision = prec, alpha = 2, beta = 50})
```

```
education           -0.871  [  -1.211,   -0.530]
infant mortality     1.074  [   0.364,    1.784]
```

A posterior is the prior for more data. Its fields `mean`, `precision`, `alpha` and `beta` form a `Linear_Prior`, and updating in batches gives the posterior of all the data:

```odin
first, _ := by.linear_posterior(x[:30 * 6], y[:30], 6, prior)
both, _ := by.linear_posterior(x[30 * 6:], y[30:], 6,
                               {first.mean, first.precision, first.alpha, first.beta})
```

The mean and scale come from a QR factorization of x stacked on the prior's Cholesky factor, never from XᵀX. Under the reference prior they are as accurate as least squares: on NIST's ill-conditioned Longley data they reproduce the certified values to 13 digits.

The evidence `linear_log_evidence` needs a proper prior: a positive definite precision, alpha > 0 and beta > 0. Comparing models with different predictors by these evidences makes the result depend on the priors chosen for each. The g-priors of `regression_bf` and `regression_bma` choose them in a consistent way.

### Model averaging

Which predictors matter, when many models fit about equally well? `regression_bma` gives every subset of the p predictors a posterior probability: its prior times its Bayes factor against the intercept-only model, with the g-prior of `regression_bf`. Averaging over the models gives these quantities:
- **`inclusion`:** each predictor's posterior inclusion probability, P(β_j ≠ 0 | y).
- **`mean`, `sd`, `covariance`:** the posterior moments of the coefficients, with β_j = 0 in the models without j.
- **`sigma2`, `intercept`, `intercept_sd`:** E[σ²], and the moments of the intercept for the uncentred predictors.
- **`models`:** the most probable models with their R², Bayes factors, prior and posterior probabilities, and shrinkage E[g/(1 + g) | y]. The posterior mean of the coefficients is the shrinkage times least squares.
- **`bma_predict(res, x_new)`:** the mean and standard deviation of a new observation.
- **`bma_median_model(res)`:** the predictors with inclusion probability above 1/2 (Barbieri and Berger 2004).

Every model's moments are exact (one-dimensional integrals over g). Up to 20 predictors every model is enumerated, in parallel. Beyond, MC3 (Madigan and York 1995) walks the model space by adding, dropping or swapping one predictor. Its averages use the visited models with their exact Bayes factors, renormalized.

The prior on the models matters:

| `Model_Prior` | Prior |
|---|---|
| `BETA_BINOMIAL` (default) | beta-binomial(1, 1): every number of predictors equally likely, as R's BAS package |
| `UNIFORM_MODELS` | every model equally likely, as BayesFactor's `regressionBF` |
| `{kind = .Bernoulli, p = ...}` | each predictor in with probability p |
| `{kind = .Beta_Binomial, a = ..., b = ...}` | other beta-binomials |

The uniform prior favours middle-sized models, because there are many more of them: with 15 predictors, 6435 models have 7 predictors and one has all 15. The beta-binomial(1, 1) gives each size the same total probability, 1/16. That guards against including predictors only because there are many of them (Scott and Berger 2010).

The crime rates of 47 US states in 1960 (MASS's UScrime), on the logs of 15 predictors, are the example of Raftery, Madigan and Hoeting's 1997 paper on model averaging:

```odin
// x: 47 x 15, row-major; y: log crime rate
res, _ := by.regression_bma(x, y, 15)                                  // 32768 models, 0.3 s
defer by.bma_destroy(&res)
uni, _ := by.regression_bma(x, y, 15, model_prior = by.UNIFORM_MODELS)
defer by.bma_destroy(&uni)
```

| Predictor | | inclusion, beta-binomial | inclusion, uniform | mean | sd |
|---|---|---|---|---|---|
| Ineq | income inequality | 0.996 | 0.995 | 1.389 | 0.383 |
| Ed | years of schooling | 0.972 | 0.968 | 1.851 | 0.654 |
| Prob | probability of imprisonment | 0.916 | 0.890 | -0.230 | 0.119 |
| M | young men per 1000 | 0.893 | 0.844 | 1.202 | 0.643 |
| NW | non-white per 1000 | 0.783 | 0.687 | 0.075 | 0.056 |
| U2 | unemployment, men 35-39 | 0.725 | 0.608 | 0.262 | 0.240 |
| Po1 | police spending 1960 | 0.723 | 0.663 | 0.602 | 0.588 |
| GDP | wealth | 0.561 | 0.375 | 0.326 | 0.424 |
| Po2 | police spending 1959 | 0.555 | 0.464 | 0.245 | 0.587 |
| Time | time served | 0.555 | 0.380 | -0.129 | 0.181 |
| Pop | state population | 0.549 | 0.383 | -0.034 | 0.047 |
| So | southern state | 0.438 | 0.293 | 0.041 | 0.104 |
| U1 | unemployment, men 14-24 | 0.436 | 0.270 | -0.059 | 0.232 |
| M.F | men per 1000 women | 0.426 | 0.225 | -0.494 | 1.415 |
| LF | labour force participation | 0.405 | 0.223 | 0.164 | 0.477 |

Mean and sd are under the beta-binomial prior. What the data show:
- **The clear predictors:** inequality, education, the probability of imprisonment and the share of young men are in under either prior. Higher inequality and more young men go with more crime; a higher chance of prison goes with less.
- **Police spending:** the two years are nearly the same variable (correlation 0.99). Together they are in, but the data cannot say which: Po1 0.72, Po2 0.56, each with a wide sd.
- **No single best model:** under the uniform prior the most probable model, M Ed Po1 NW U2 Ineq Prob Time, has probability 0.015. The ten best together have 0.09. Under the beta-binomial prior the single most probable model is the full one, with 0.04, because it alone carries its size's 1/16. Any one selected model would understate the uncertainty.
- **The median model:** M Ed Po1 NW U2 Ineq Prob under the uniform prior, its second most probable model. Under the beta-binomial prior it adds Po2, Pop, GDP and Time.

The prediction for the first state is 6.673 ± 0.215 on the log scale, as observed. Its sd includes σ and the uncertainty about which predictors are in.

MC3 is the method beyond 20 predictors; it can be tried here, where enumeration gives the exact answer:

```odin
res, _ := by.regression_bma(x, y, 15, options = {method = .Mc3})   // 20 000 steps
```

In 0.15 s it visits about 6000 of the 32768 models and finds the same most probable model. Its inclusion probabilities are within 0.023 of the exact ones. `Bma_Options` sets the method, the number of steps and how many models the result lists (`top`, default 100; -1 lists all). MC3 draws from `context.random_generator`: a seeded generator repeats the result. Enumeration is identical with any number of threads.

## 17. Random-effects meta-analysis

`bayes_meta(y, sigma, tau_prior, mu_prior)` combines k estimates y_i with standard errors σ_i in the normal-normal hierarchical model, as R's bayesmeta package:

- y_i | θ_i ~ N(θ_i, σ_i²): each study measures its own effect θ_i;
- θ_i ~ N(μ, τ²): the effects scatter around the overall effect μ, with heterogeneity τ;
- μ ~ N(mean, sd²), or flat (the zero value `Mu_Prior{}`); τ from a `Scale_Prior`.

Given τ, everything is normal. The posterior is therefore exact up to one integral over τ, done by adaptive quadrature over log τ, in about 20 ms. The result holds the summaries:
- **`tau`, `mu`, `prediction`:** mean, sd, median and 95% equal-tailed interval of τ, μ and a new study's effect θ_new. Each is a `Meta_Summary`.
- **`theta_mean`, `theta_sd`:** each study's effect, shrunk toward μ.
- **`log_evidence`:** log p(y), when both priors are proper.
- **`log_bf_tau`:** the log Bayes factor for heterogeneity, τ > 0 against τ = 0, for a proper τ prior.
- **`log_bf_mu`:** the log Bayes factor for an effect, μ ≠ 0 against μ = 0 (Savage-Dickey), for a normal μ prior.

`bayes_meta_tau_pdf`, `_cdf` and `_quantile` give τ's posterior distribution. The `mu_`, `predictive_` and `theta_` variants do the same for μ, θ_new and each θ_i.

| `Scale_Prior` | Prior on τ |
|---|---|
| `{kind = .Half_Normal, scale = s}` | \|N(0, s²)\| |
| `{kind = .Half_Cauchy, scale = s}` | \|Cauchy(0, s)\| |
| `{kind = .Half_T, scale = s, df = ν}` | \|t_ν(0, s)\| |
| `{kind = .Exponential, scale = s}` | exponential with mean s |
| `{kind = .Uniform, scale = s}` | uniform on (0, s) |
| `{kind = .Gamma, df = k, scale = s}` | gamma with shape k and scale s (mean k s); shape 2 keeps τ away from 0 (Chung et al. 2013) |
| `{kind = .Improper_Uniform}` | flat on (0, ∞); needs k ≥ 3 (k ≥ 2 with a normal μ prior) |
| `{kind = .Jeffreys}` | Jeffreys' prior √Σ (τ/(σ_i² + τ²))², improper; needs k ≥ 2 |

The eight schools of section 12 under four priors on τ, with a flat prior on μ:

```odin
y := []f64{28, 8, -3, 7, -1, 1, 18, 12}
s := []f64{15, 10, 16, 11, 9, 11, 10, 18}
m, _ := by.bayes_meta(y, s, {kind = .Half_Cauchy, scale = 25})
defer by.bayes_meta_destroy(&m)
```

| τ prior | τ median [95%] | μ mean [95%] | new school [95%] |
|---|---|---|---|
| improper uniform | 5.24 [0.24, 20.75] | 7.93 [-2.09, 18.22] | [-12.41, 28.86] |
| half-Cauchy(25) | 4.78 [0.22, 18.03] | 7.91 [-1.75, 17.76] | [-10.53, 26.86] |
| half-normal(10) | 4.05 [0.19, 13.99] | 7.86 [-1.27, 17.12] | [-7.72, 23.82] |
| Jeffreys | 7.22 [1.32, 21.11] | 8.01 [-2.58, 18.85] | [-14.62, 31.12] |

What the posterior shows:
- **The prior on τ matters:** eight noisy estimates say little about τ. Jeffreys' prior, which vanishes at τ = 0, pushes τ up; a half-normal pulls it down. μ hardly changes.
- **Shrinkage:** school A's 28 points shrink to 10.9 ± 7.9 under the half-Cauchy prior, school C's -3 to 6.4 ± 7.4. Every school's posterior lies between its own estimate and μ.
- **Uncertainty:** P(τ < 1) is 0.11, and P(μ > 0) is 0.95.

With section 12's priors, μ ~ N(0, 5) and τ ~ half-Cauchy(0, 5), `bayes_meta` gives E[μ] = 4.3968, E[τ] = 3.5977 and E[θ_A] = 6.2119. These are the quadrature values NUTS was checked against, without any sampling.

The BCG vaccine trials of the statistics guide's meta-analysis, as log risk ratios. The priors are weakly informative for log ratios: τ ~ half-normal(0.5), and μ ~ N(0, 4²):

```odin
m, _ := by.bayes_meta(log_rr, se, {kind = .Half_Normal, scale = 0.5}, {0, 4})
```

| | Bayesian | classical (REML) |
|---|---|---|
| risk ratio (median, 95%) | 0.49 [0.34, 0.71] | 0.49 [0.34, 0.70] |
| τ | 0.55 [0.35, 0.90] | 0.56 |
| a new trial's risk ratio | [0.14, 1.68] | [0.15, 1.55] |

- **The overall effect:** both analyses agree that the vaccine halves the risk on average. The Bayes factor for an effect is e^3.04 = 21.
- **Heterogeneity:** the Bayes factor for heterogeneity is e^57.8; the trials differ beyond doubt.
- **The next trial:** its effect could lie anywhere from a strong benefit to a 68% increase. P(a new trial's risk ratio < 1) is 0.89.

## 18. Bayesian GLMs and multivariate regression

`bayes_glm` is the package's regression model: one response on predictors, sampled by NUTS with an analytic gradient, as R's rstanarm and brms do with Stan. Its options add the parts of a model one at a time, and this section takes them in that order:

| You have | Use | Subsection |
|---|---|---|
| a response and some predictors | `bayes_glm(x, y, p, family)` | A first model |
| counts, proportions, ordered or unordered categories, survival times, values below a detection limit, excess zeros | `family`, `censoring`, `zi_x` | The families |
| prior knowledge about the coefficients or scales | `prior`, `prior_intercept`, `prior_sigma`, ... | Priors |
| repeated measures, groups, multilevel data | `groups`, `terms` | Group-level terms |
| many predictors, few of them relevant | `prior = {kind = .Horseshoe}` | Many predictors |
| a covariate that acts nonlinearly | `smooths` | Smooth terms |
| a spread that changes with the predictors | `aux_x` | Distributional regression |
| a DataFrame, with factors and interactions by name | `bayes_glm_from_df` | From a DataFrame |
| effects on the scale of the data | `bayes_glm_avg_prediction`, `_comparison`, `_slope` | Average predictions |
| several continuous responses of the same units | `bayes_mvreg` | Several responses |
| many rows, or fits worth keeping | threads, `bayes_glm_save` | Large data and saved fits |

Checking a fitted model is section 19, and comparing models by LOO is section 14.

### A first model

`bayes_glm(x, y, p, family, options)` fits a generalized linear model by NUTS (section 12):
- **The data:** x is the n x p matrix of predictors, row-major, without a column of ones: the model has its own intercept. y holds the n responses as f64, counts and categories included.
- **The model:** the linear predictor η = α + xβ goes through the family's link: identity for `.Gaussian`, logit for `.Binomial`, log for `.Poisson`. The other families follow below.
- **The defaults:** weakly informative priors scaled to the data, and 4 chains of 1000 draws after 1000 warmup iterations. Options left at zero keep them.
- **The fit:** a `Bayes_Glm` with the draws on the natural scale, a summary per parameter and the pointwise log likelihood. Free it with `bayes_glm_destroy`. `bayes_glm_mean(fit, x_new)` gives draws of the mean response at new predictors, and `summarize_draws` (section 10) turns any draws into a mean and intervals.

**Challenger.** The O-rings of the 23 shuttle flights before 1986 failed more often in the cold. The night before the Challenger launch the forecast was 31 °F, far below any earlier launch:

```odin
fit, _ := by.bayes_glm(temperature, failed, 1, .Binomial)    // 4 x 1000 draws, 25 ms
defer by.bayes_glm_destroy(&fit)
p31 := by.bayes_glm_mean(fit, []f64{31})
defer delete(p31)
s, _ := by.summarize_draws(p31)
```

| Temperature | P(O-ring failure) [95%] |
|---|---|
| 70 °F | 0.24 [0.07, 0.45] |
| 53 °F, the coldest earlier launch | 0.90 [0.52, 1.00] |
| 31 °F | 0.985 [0.86, 1.00] |

The temperature effect is -0.25 per °F [-0.49, -0.07] on the log-odds scale. Even the lower end of the interval at 31 °F means failure was more likely than not.

**British doctors.** Doll and Hill's coronary deaths by age and smoking, with log person-years as offset:

```odin
fit, _ := by.bayes_glm(x, deaths, 2, .Poisson, {offset = log_person_years})   // x: smoker, (age - 60)/10
```

Smokers die of coronary disease at 1.50 [1.23, 1.86] times the rate of non-smokers of the same age. The rate grows 2.3-fold per decade of age.

For a DataFrame with named columns, factors and interactions, `bayes_glm_from_df` builds x and y (From a DataFrame, below). `bayes_glm_loo(&fit)` gives the fit's PSIS-LOO for comparing models (section 14).

### The families

`family` sets the distribution of y given η, and with it the link:

| `family` | Model | Options |
|---|---|---|
| `.Gaussian` | y ~ N(η, σ²) | σ's prior `prior_sigma` |
| `.Student_T` | y ~ η + σ t_ν: regression robust to outliers | `prior_sigma`; ν's prior `prior_df` |
| `.Binomial` | y ~ Binomial(trials, logit⁻¹ η) | `trials` (nil: y in {0, 1}) |
| `.Poisson` | y ~ Poisson(e^η) | `offset`: log exposure |
| `.Negative_Binomial` | y ~ NB(μ = e^η, φ): variance μ + μ²/φ, for overdispersed counts | `offset`; φ's prior `prior_aux` |
| `.Gamma` | y ~ Gamma(shape a, mean e^η): variance μ²/a, for positive skewed values | a's prior `prior_aux` |
| `.Ordinal` | P(y ≤ k) = logit⁻¹(c_k - η) for the categories y = 0 .. K-1 (cumulative logit, as R's `ordinal::clm`) | `categories` (0: max(y) + 1) |
| `.Categorical` | P(y = k) = e^{η_k} / Σ_l e^{η_l} for unordered categories y = 0 .. K-1, η_0 = 0 (multinomial logit, as brms's `categorical()` and `stats.mnlogit`) | `categories` (0: max(y) + 1) |
| `.Beta` | y ~ Beta with mean logit⁻¹ η and precision φ: variance μ(1 - μ)/(1 + φ), for proportions in (0, 1) (as R's betareg) | φ's prior `prior_aux` |
| `.Exponential` | survival times with mean e^η | `censoring` |
| `.Weibull` | survival times with mean e^η and shape k (scale e^η / Γ(1 + 1/k), as brms) | `censoring`; k's prior `prior_aux` |
| `.Lognormal` | log y ~ N(η, σ²) | `censoring`; `prior_sigma` |
| `.Zero_Inflated_Poisson`, `.Zero_Inflated_Negative_Binomial` | a zero with probability π, otherwise a Poisson or NB count (possibly zero too) | π's prior `prior_zi`, its predictors `zi_x`; NB: `prior_aux` |
| `.Hurdle_Poisson`, `.Hurdle_Negative_Binomial` | a zero with probability π, otherwise a count from the zero-truncated Poisson or NB | `prior_zi`, `zi_x`; NB: `prior_aux` |

η = α + xβ + offset, plus the group-level terms. The ordinal model has the K-1 ordered cutpoints c_0 < ... < c_{K-2} in place of the intercept. The categorical model has K-1 linear predictors η_1 .. η_{K-1}, each with its own intercept, slopes and copy of every group-level term; it takes no offset, smooth terms or horseshoe.

π is one probability for all rows, with a beta(1, 1) prior by default (`prior_zi`, an `st.Beta`). Or π depends on predictors of its own, as brms's `zi ~ ...` and `hu ~ ...` and pscl's `y ~ x | z`:
- **The model:** logit π_i = ζ + Σ_j γ_j z_ij, with the n × `zi_p` predictors in `zi_x`. They may be the columns of x, others, or a few of them.
- **The priors:** `prior_zi` is then the prior of π at the predictors' means. The slopes γ_j have `prior_zi_coef`, by default N(0, (2.5 / sd(z_j))²), the default of a logistic regression's slopes.
- **The draws:** `zi_index` holds the intercept of logit π for the uncentred predictors, followed by the slopes from `zi_slope_index`. Without predictors, `zi_index` holds π itself.
- **Predictions:** `bayes_glm_mean(fit, x_new, zi_new = z)` takes π's predictors for the new row, and `Glm_New_Data.zi_x` gives them for `bayes_glm_predict`.

In a hurdle model π is the probability of a zero, so the slopes have the opposite signs of pscl's zero hurdle, which models crossing the hurdle (a positive count).

**Censoring.** `censoring` (one `Censoring` per row, nil for none) marks rows whose value is only partly known:
- `.Right`: the value exceeds y, such as the survival time of a patient still alive at the end of the study;
- `.Left`: the value is at most y, such as a measurement below a detection limit;
- `.Interval`: the value lies in (y, `y_upper[i]`], such as a time known only to the month.

Their likelihood is the probability of what is known: P(Y > y), P(Y ≤ y) or P(y < Y ≤ y_upper). Censoring works for the Gaussian (the tobit model), lognormal, Weibull and exponential families. `log_lik` holds these log probabilities for the censored rows, so LOO compares the models on what was observed. Replications and predictions (`bayes_glm_replicate`, `bayes_glm_predict`) are uncensored values.

### The families in use

**Overdispersed counts.** In MASS's quine data, 146 Australian schoolchildren's days absent vary far more than a Poisson model allows: their sd is 16.3 around a mean of 16.5. A negative binomial model on ethnicity, sex, age group and learner status:

```odin
nb, _ := by.bayes_glm(x, days, 6, .Negative_Binomial)    // 8 parameters, 0.4 s
```

| | rate ratio [95%] | `MASS::glm.nb` |
|---|---|---|
| not Aboriginal | 0.57 [0.42, 0.77] | 0.57 |
| slow learner | 1.36 [0.93, 1.91] | 1.34 |
| age group F3 against F0 | 1.47 [0.86, 2.34] | 1.43 |
| φ | 1.21 [0.94, 1.53] | 1.27 |

What the comparison shows:
- **The Poisson model fails:** none of its replications reaches the data's spread (`ppc_stat` of the sd: p = 0.000 against the negative binomial's 0.764). LOO prefers the negative binomial by 640 ± 98 in elpd.
- **The coefficients:** they agree with `glm.nb`. The posterior of φ lies a little below the maximum-likelihood estimate, as posteriors of dispersion parameters tend to in small samples.

**Positive, skewed values.** Daily ozone in New York (R's airquality, the 116 days with ozone measured) against temperature and wind, with a gamma model and log link:

```odin
g, _ := by.bayes_glm(x, ozone, 2, .Gamma)
m := by.bayes_glm_mean(g, []f64{90, 5})    // 90 °F, 5 mph
```

- **Temperature:** each °F multiplies the mean ozone by 1.051 [1.039, 1.063].
- **Wind:** each mph multiplies it by 0.943 [0.914, 0.971].
- **Shape:** a = 3.6 [2.8, 4.6], a coefficient of variation of about 0.5.
- **A hot, calm day** (90 °F, 5 mph) has mean ozone 85.5 [71.9, 100.6] ppb. Maximum likelihood gives the same coefficients, 1.051 and 0.942.

**Outliers.** Brownlee's stack loss data (R's stackloss: 21 days of a plant oxidizing ammonia) has a few days that least squares fits badly. The Student t model lets the data choose how heavy the tails are:

```odin
t, _ := by.bayes_glm(x, loss, 3, .Student_T)
```

| | Student t | Gaussian |
|---|---|---|
| air flow | 0.76 [0.47, 1.04] | 0.72 [0.43, 1.02] |
| water temperature | 1.12 [0.32, 1.95] | 1.28 [0.47, 2.06] |
| acid concentration | -0.14 [-0.45, 0.17] | -0.16 [-0.49, 0.17] |

What the posterior says:
- **The degrees of freedom:** ν has median 15.6, and P(ν < 10) = 0.29. 21 days cannot tell heavy tails from light ones.
- **The coefficients** move little, and LOO sees no difference (0.3 ± 0.6).
- **The advantage:** the t model adapts on its own, with no need to decide beforehand which days are outliers.

**Ordered categories.** In the wine data of R's ordinal package, judges rated the bitterness of wines from 1 to 5. The wines were made at a cold or warm temperature, with or without skin contact. The cumulative logit model (`y` holds the ratings minus 1):

```odin
o, _ := by.bayes_glm(x, rating, 2, .Ordinal)
```

| | posterior mean [95%] | `ordinal::clm` |
|---|---|---|
| warm | 2.49 [1.49, 3.60] | 2.50 |
| contact | 1.51 [0.54, 2.47] | 1.53 |
| cutpoints | -1.37, 1.23, 3.43, 5.01 | -1.34, 1.25, 3.47, 5.01 |

The category probabilities:
- **Cold, without contact:** the ratings 1 to 5 have probabilities 0.22, 0.55, 0.20, 0.03 and 0.01.
- **Warm, with contact:** they have 0.01, 0.06, 0.30, 0.36 and 0.28.

The judges differ, so a varying intercept per judge (`terms = {{groups = judge}}`) gives τ = 1.23 [0.50, 2.29]. The effects grow to 2.98 (warm) and 1.79 (contact), as they do in `ordinal::clmm`: the judges' scatter had attenuated them.

**Unordered categories.** In carData's Chile survey, taken before the 1988 plebiscite on Pinochet's rule, 2518 voters said they would abstain (A, coded 0), vote no (N), were undecided (U) or would vote yes (Y). Their support for the status quo is on a standardized scale; age is in years; the five regions get varying intercepts:

```odin
opts := by.Bayes_Glm_Options{groups = region, sample = {target_accept = 0.99}}
fit, _ := by.bayes_glm(x, vote, 2, .Categorical, opts)    // statusquo, age; 27 parameters, 42 s
p := by.bayes_glm_probs(fit, []f64{1, 40}, 4)              // S x 4: P(A, N, U, Y) in region 4
```

What the model says:
- **The coefficients** compare each category with abstaining, on the log-odds scale. One unit of support for the status quo raises the log odds of yes against abstaining by 1.90 [1.67, 2.14] and lowers those of no by 1.78 [1.53, 2.03].
- **On the probability scale** (average predictions, below), one unit raises P(yes) by 0.233 [0.228, 0.238] and lowers P(no) by 0.270 [0.262, 0.277], averaged over the voters. `stats.mnlogit` without the regions gives 0.235 and -0.268 at its maximum.
- **The regions** differ most for yes: averaged over the voters of a region, P(yes) is 0.28 [0.26, 0.30] in the city of Santiago and 0.44 [0.38, 0.50] in the rest of the metropolitan area. LOO prefers the region term by 5.3 ± 3.8.
- **The sampler:** with only five regions, the region τ near 0 gives NUTS a funnel. There were 12 divergences at the default target acceptance, 3 at 0.95 and none at 0.99. Without the regions the fit takes 4.8 s.

**Survival times.** R's survival package has the veteran data: 137 men with advanced lung cancer, of whom 9 were still alive at the end (right-censored). Survival time against the Karnofsky performance score (0 to 100), age and treatment (standard or test):

```odin
cens := make([]by.Censoring, n)
for s, i in status {cens[i] = .Right if s == 0 else .None}
fit, _ := by.bayes_glm(x, time, 3, .Weibull, {censoring = cens})    // 0.3 s
```

| | Weibull | lognormal | exponential |
|---|---|---|---|
| Karnofsky score (log mean per point) | 0.035 [0.026, 0.046] | 0.041 [0.031, 0.050] | 0.035 [0.026, 0.045] |
| age | 0.001 [-0.018, 0.020] | 0.011 [-0.008, 0.029] | 0.000 [-0.018, 0.018] |
| test treatment | -0.13 [-0.53, 0.22] | -0.14 [-0.53, 0.25] | -0.13 [-0.47, 0.22] |
| shape k or σ | k = 0.96 [0.84, 1.09] | σ = 1.13 [1.01, 1.29] | |
| elpd (PSIS-LOO) | -731.5 (se 20.8) | -726.1 (se 20.7) | -730.6 (se 20.8) |

What the models say:
- **The Karnofsky score:** each 10 points multiply the mean survival by 1.42 [1.29, 1.57] (Weibull). A patient with score 60, aged 60, on the standard treatment has a mean survival of 128 [95, 163] days.
- **The treatment** makes no clear difference, and neither does age.
- **The shape:** the Weibull's k is close to 1, so the exponential (k = 1) fits as well. The lognormal, whose hazard rises and then falls, fits best, by 5.4 in elpd.
- **Interval censoring:** with the deaths known only to the month, `{censoring = cens, y_upper = upper}` with intervals of 30 days gives the Karnofsky effect 0.037 [0.027, 0.049]: little information is lost.

**Values below a limit: the tobit model.** In AER's Affairs data, 601 people reported their number of affairs in the past year, and 451 reported none. A Gaussian model with the zeros left-censored at 0, `{censoring = cens}` with `.Left` for y = 0, is the tobit model of Kleiber and Zeileis (2008):

| | tobit [95%] | `AER::tobit` | Gaussian, zeros as values |
|---|---|---|---|
| years married | 0.56 [0.30, 0.84] | 0.554 | 0.16 [0.09, 0.23] |
| religiousness | -1.72 [-2.52, -0.88] | -1.686 | -0.48 [-0.70, -0.26] |
| self-rated marriage | -2.31 [-3.17, -1.55] | -2.285 | -0.71 [-0.93, -0.47] |
| σ | 8.41 [7.45, 9.64] | 8.247 | 3.09 [2.93, 3.27] |

Treating the zeros as exact values shrinks every effect to about a third: they are bounds, not measurements.

**Proportions.** betareg's GasolineYield: the share of crude oil converted to gasoline, in 10 batches of crude at temperatures from 205 to 470 °F (32 observations). The beta model on the batch and the temperature (0.8 s):
- **Temperature:** each °F raises the log odds of the yield by 0.0109 [0.0098, 0.0121], as betareg's 0.01097.
- **The precision** φ has median 222 [100, 371], where maximum likelihood gives 440. With 12 parameters and 32 observations, the maximum-likelihood estimate of a precision is biased upwards, and the posterior spreads over a wide range.

**Excess zeros.** pscl's bioChemists: the articles of 915 PhD students in biochemistry in their last three years, 30% of them none. They are modelled against sex, marriage, young children, the PhD programme's prestige and the mentor's articles:

```odin
fit, _ := by.bayes_glm(x, articles, 5, .Zero_Inflated_Negative_Binomial)
```

| family | elpd (se) | replicated share of zeros (p-value) | π |
|---|---|---|---|
| Poisson | -1660.9 (42.8) | 0.210 (0.000) | |
| zero-inflated Poisson | -1631.2 (38.2) | 0.289 (0.305) | 0.156 [0.117, 0.196] |
| hurdle Poisson | -1649.9 (37.8) | 0.301 (0.498) | 0.301 [0.269, 0.329] |
| negative binomial | -1568.2 (26.7) | 0.307 (0.639) | |
| zero-inflated NB | -1569.1 (26.8) | 0.310 (0.686) | 0.011 [0.000, 0.039] |
| hurdle NB | -1595.0 (26.5) | 0.301 (0.505) | 0.301 [0.272, 0.330] |

What the models say:
- **The Poisson** cannot make 30% zeros. Zero-inflation or a hurdle fixes the zeros but not the spread of the other counts.
- **The negative binomial** fits best: its overdispersion alone explains the zeros. The zero-inflated NB agrees, with π near 0.
- **The hurdle models** reproduce the share of zeros exactly by construction (π is the share of zeros), but with one π for everyone they cannot say who has none.
- **Cost:** the count families with π take 1.6 to 5 s here (915 observations, 7 to 8 parameters).

**Who has none: predictors of π.** The same five predictors for the probability of no articles (6.9 s):

```odin
fit, _ := by.bayes_glm(x, articles, 5, .Hurdle_Negative_Binomial, {zi_x = x, zi_p = 5})
```

What the model says:
- **The fit:** elpd -1566.1, 28.9 (se 7.9) above the hurdle model with one π, and level with the plain negative binomial (+2.0, se 4.4).
- **The mentor:** each of the mentor's articles lowers the log odds of no articles by 0.081 [0.057, 0.106]. For a married woman with one young child in a programme of prestige 3, P(no articles) is 0.48 [0.40, 0.55] with a mentor without articles, 0.36 [0.30, 0.43] with 6 and 0.16 [0.10, 0.21] with 20.
- **Children:** each child under 6 raises the log odds of no articles by 0.29 [0.08, 0.51].
- **The zero-inflated NB** with the same predictors fits as well (elpd -1566.6) but separates its two kinds of zeros poorly: its π slopes have wide intervals, the sampler's ESS is lower (about 1,500 of 4,000) and it takes 19.5 s.

**Doctor visits.** AER's NMES1988, the example of pscl's paper (Zeileis, Kleiber and Jackman 2008): office visits of 4406 people aged 66 and over, 15.5% of them none. The count part uses hospital stays, self-rated health (poor, excellent), chronic conditions, sex, years of school and private insurance. The hurdle uses hospital stays, chronic conditions, insurance, school and sex (10.2 s):
- **Against pscl's maximum-likelihood fit:** the posterior medians are within 0.007 of its published estimates (the priors and the median against the mode make the difference), for example the hurdle's chronic conditions -0.547 (pscl's +0.548 for crossing it).
- **Against simpler models:** elpd -12107.5. That is 73.6 (se 14.0) above the plain negative binomial, whose replications have too few zeros (posterior predictive p-value 0.008). It is 172.8 (se 20.3) above the hurdle model with one π.
- **The hurdle:** chronic conditions and private insurance lower the probability of no visit the most (log odds -0.55 per condition, -0.74 with insurance), and men are more likely to have none (+0.42).

### Priors

The defaults are weakly informative and scaled to the data, as rstanarm's. With s_y = sd(y) for the Gaussian and Student t families and 1 otherwise:
- **Intercept:** at the predictors' means, N(ȳ, (2.5 s_y)²) for the identity link and N(0, 2.5²) otherwise.
- **Cutpoints:** each Student t(3, 0, 2.5), as brms; ordered.
- **Slopes:** N(0, (2.5 s_y / sd(x_j))²).
- **σ and τ:** exponential with mean s_y.
- **φ and a:** exponential with mean 1.
- **ν:** gamma(2, rate 0.1), `{kind = .Gamma, df = 2, scale = 10}` (brms).

`Coef_Prior` sets other priors:
- `.Normal`, `.Student_T` (df = 1 is the Cauchy) or `.Flat`;
- `.Horseshoe` for the slopes: the regularized horseshoe (Piironen and Vehtari 2017) for many predictors of which few matter. It acts on the standardized slopes β_j sd(x_j) / s_y. Its fields `scale` (the global scale, 0.01), `df` (1), `global_df` (1), `slab_df` (4) and `slab_scale` (2.5) default to rstanarm's `hs()`. Piironen and Vehtari suggest the global scale p₀ / (p - p₀) / √n for p₀ relevant predictors, times σ / s_y for the Gaussian family.

A `Scale_Prior` sets σ, φ, a, ν and τ; its kinds are in the table of section 17.

The beta precision and the Weibull shape have brms's vague default, gamma(0.01, rate 0.01). The intercept's default prior of the survival families is centred at the log of the mean of y (lognormal: the mean of log y), as brms centres it on the data.

### What the fit holds

The result's `summary` has a `Chain_Summary` per parameter, on the natural scale. In order:
- the intercept for the uncentred predictors (ordinal: the K-1 cutpoints; categorical: the K-1 intercepts of η_1 .. η_{K-1});
- the slopes, from `slope_index` (categorical: p per category, η_1's first);
- σ (`sigma_index`), φ or a (`aux_index`), ν (`nu_index`);
- with the horseshoe, its global scale τ and slab c (`hs_index`);
- per group-level term, at the indices in `terms[t]` (a `Glm_Term_Index`): the d standard deviations (`tau`), the d(d-1)/2 correlations (`cor`) and the effects u_g (`u`, group by group). `tau_index` and `u_index` are the first term's.

Other parts of the result:
- **`draws`:** every draw of these parameters.
- **`log_lik`:** the pointwise log likelihood, for `loo` and `waic` (section 14).
- **`sample`:** the sampler's statistics.
- **`bayes_glm_mean(fit, x_new, group, more_groups, zi_new, smooth_new)`:** draws of the mean response at x_new (ordinal: the expected category). The groups of the terms can be fitted groups or new ones (-1), whose effects are drawn from N(0, Σ). For a categorical fit, `bayes_glm_probs(fit, x_new, group, more_groups)` gives the draws of all K probabilities instead (S x K).
- **`bayes_glm_model` with `bayes_glm_log_density`:** the model as a log density, for `laplace` and `bridge_sampling`. `bayes_glm_natural(&model, x)` turns its parameters, such as a Laplace mode, into the natural ones above.

### Group-level terms: varying intercepts and slopes

Each `Glm_Group_Term` in `terms` gives every row a group 0 .. G-1 with its own coefficients:
- **A varying intercept** (unless `no_intercept`).
- **Varying slopes:** for the predictor columns in `slopes`. The term `{groups = subject, slopes = {0}}` is lme4's `(1 + x | subject)`.

A group's d coefficients are u_g ~ N(0, Σ):
- **Standard deviations:** Σ has τ_1 .. τ_d, each with the prior `prior_tau`.
- **Correlations:** an LKJ(η) prior with η = `lkj` (default 1, uniform over correlation matrices; larger values pull toward independence).

Several terms make crossed groupings, such as plates and samples, or nested ones, such as casks within batches: give each cask its own index. `groups` is shorthand for a first term with a varying intercept: the varying-intercept model of rstanarm's `stan_glmer(y ~ x + (1 | g))`.

The sampler works on u_g = diag(τ) L z_g:
- z_g is standard normal (non-centred), which avoids the funnel of section 12.
- L is the Cholesky factor of the correlations, in Stan's parameterization.
- Varying slopes multiply the uncentred predictors, so τ and the correlations read as lme4's.

**Herds.** In lme4's cbpp data, 15 herds of cattle were examined for contagious bovine pleuropneumonia in four periods. The herds differ, so each gets its own intercept:

```odin
fit, _ := by.bayes_glm(period_dummies, cases, 3, .Binomial, {trials = herd_size, groups = herd})
```

| | Bayesian (posterior mean, 95%) | maximum likelihood (`stats.glmm`, as lme4) |
|---|---|---|
| intercept (period 1) | -1.40 [-1.91, -0.94] | -1.40 |
| period 2 | -1.00 [-1.60, -0.41] | -0.99 |
| period 3 | -1.14 [-1.81, -0.51] | -1.13 |
| period 4 | -1.62 [-2.50, -0.79] | -1.58 |
| τ, herd sd | 0.72 [0.39, 1.19] | 0.64 |

What the comparison shows:
- **Coefficients:** the two fits agree.
- **τ:** its posterior mean is above the maximum-likelihood estimate. The posterior also averages over the uncertainty in the fixed effects, and τ's distribution is skewed to the right.
- **Period:** LOO prefers the model with period, by 9.3 ± 8.2 in elpd (section 14).
- **Herd 15 against a new herd:** herd 15, with 3 cases in 64 examinations over the four periods, has an incidence of 0.13 [0.05, 0.24] in period 1. A new herd's is 0.23 [0.05, 0.55], wider because its intercept is unknown.

**Varying slopes.** In lme4's sleepstudy, 18 subjects' reaction times were measured on 10 days of sleep deprivation. Each subject gets an intercept and a slope, with a correlation:

```odin
terms := []by.Glm_Group_Term{{groups = subject, slopes = []int{0}}}    // (1 + days | subject)
fit, _ := by.bayes_glm(days, reaction, 1, .Gaussian, {terms = terms})  // 42 parameters, 0.9 s
```

| | posterior mean [95%] | lme4 (REML) |
|---|---|---|
| intercept | 251.2 [236.6, 266.0] | 251.4 |
| days | 10.5 [7.2, 13.9] | 10.5 |
| τ intercept | 26.3 [15.2, 41.7] | 24.7 |
| τ days | 6.5 [4.2, 9.8] | 5.9 |
| correlation | 0.09 [-0.47, 0.68] | 0.07 |
| σ | 25.9 [23.0, 29.0] | 25.6 |

The posterior widths differ from lme4's:
- **The correlation:** with 18 subjects it is barely determined; lme4 reports only its point estimate.
- **Subject 308:** a slope of 19.6 ms per day and an intercept of 254.0 (lme4: 19.7, 253.7).
- **Predictions at day 9:** subject 308's mean response is 430 [402, 459] ms. A new subject's is 346 [206, 486] ms, wide because the new subject's correlated intercept and slope are drawn from the fitted N(0, Σ).

**Crossed groupings.** In lme4's Penicillin data, the potency of 6 penicillin samples was measured by the diameter of the zone of inhibition on 24 plates, every sample on every plate. Plates and samples are crossed:

```odin
terms := []by.Glm_Group_Term{{groups = plate}, {groups = sample}}
fit, _ := by.bayes_glm(nil, diameter, 0, .Gaussian, {terms = terms})
```

- **The plates:** τ_plate = 0.89 [0.65, 1.24] (lme4 0.85).
- **The samples:** τ_sample = 2.21 [1.18, 4.24] (lme4 1.93). With only 6 samples it is uncertain, and its distribution is skewed to the right.
- **Residual:** σ = 0.555 [0.489, 0.630] (lme4 0.550).

**Nested groupings.** In lme4's Pastes, two casks were chosen from each of 10 deliveries (batches) of a chemical paste, and each cask was assayed twice. Casks are nested in batches: number the 30 casks 0 .. 29 across the batches, and give batch and cask a term each:

| | posterior mean [95%] | lme4 (REML) |
|---|---|---|
| τ batch | 1.29 [0.04, 3.30] | 1.29 |
| τ cask within batch | 3.06 [2.26, 4.18] | 2.90 |
| σ | 0.85 [0.66, 1.11] | 0.82 |

The casks hold 0.77 [0.39, 0.96] of the variance. The batches add little, and their τ reaches down to 0.

That near-zero τ is a funnel (section 12). With the default target acceptance of 0.8, NUTS reports 182 divergent transitions (section 19). With `sample = {target_accept = 0.99, draws = 2000}` there are none, and every R-hat is at most 1.009. Above are the numbers of that run.

### Many predictors: the horseshoe

UScrime (MASS) has the crime rates of 47 US states in 1960 with 15 predictors. Many are related, such as police spending in 1959 and 1960. The regularized horseshoe shrinks predictors that do not help to near zero and leaves strong ones alone. Here the global scale assumes about 3 relevant predictors, with p₀ / (p - p₀) / √n · σ / s_y ≈ 3/12/√47 · 0.5:

```odin
o := by.Bayes_Glm_Options{
    prior  = {kind = .Horseshoe, scale = 3.0 / 12 / math.sqrt(47.0) * 0.5},
    sample = {target_accept = 0.99},    // rstanarm's advice for the horseshoe
}
fit, _ := by.bayes_glm(x, log_crime, 15, .Gaussian, o)    // 34 parameters, 2.3 s
```

Standardized slopes (per sd of the predictor, in sd of log crime):

| predictor | horseshoe | default priors |
|---|---|---|
| Po1, police spending 1960 | 0.52 [-0.08, 1.15] | 1.15 [-0.38, 2.71] |
| Po2, police spending 1959 | 0.23 [-0.25, 0.99] | -0.53 [-2.09, 1.08] |
| Ineq, income inequality | 0.42 [-0.01, 0.96] | 0.78 [0.29, 1.26] |
| Ed, schooling | 0.20 [-0.05, 0.65] | 0.58 [0.20, 0.98] |
| M, young men | 0.16 [-0.03, 0.48] | 0.35 [0.07, 0.64] |
| Prob, probability of prison | -0.14 [-0.44, 0.03] | -0.33 [-0.62, -0.05] |
| the other 9 | between -0.01 and 0.11 | between -0.19 and 0.40 |

What the shrinkage does:
- **The nearly collinear police spendings:** under the default priors they have estimates of opposite signs. The horseshoe gives both the same sign, most of the weight on 1960's.
- **Prediction:** LOO is the same for both (-0.4 ± 4.3). With 12.2 effective parameters against 17.9 the horseshoe says it more simply.

### Smooth terms: splines and approximate GPs

When a covariate acts nonlinearly, a smooth term adds a function f(x) of it to the linear predictor, as brms's `s(x)` and `gp(x)` do. `Bayes_Glm_Options.smooths` takes one `Glm_Smooth` per term, with its covariate `x` (one value per row) and its `kind`:
- **`.Spline`: a penalized cubic spline.** It is written in mixed-model form, the form brms and gamm4 use (O'Sullivan splines; Wand and Ormerod 2008):
  - **The basis:** `k` B-spline functions (default 10) on x scaled to [0, 1], with interior knots at quantiles of the distinct values.
  - **The two parts:** the penalty on roughness, ∫ f''², splits the basis into a straight line, β (x - x̄) with the slopes' prior, and k - 2 wiggly functions Z b with b ~ N(0, σ_s² I). The prior on σ_s then sets the smoothness, and the data choose it.
  - **Scaling:** Z is centred, so f has mean 0 over the data, and scaled so that σ_s is f's typical departure from a line, in units of the linear predictor.
  - **Beyond the data:** the spline continues as a straight line.
- **`.Gp`: a Gaussian process, approximated in a Hilbert space (HSGP).** The method is Solin and Särkkä's, with Riutort-Mayol et al.'s 2023 recommendations:
  - **The basis:** f(x) is a sum of `k` sine functions on [c_x - L, c_x + L], where c_x is the centre of the range of x and L is `c` times half the range (default 1.5). Their coefficients are N(0, S(ω_j)), with S the kernel's spectral density at the functions' frequencies ω_j.
  - **Kernels:** `kernel` is the squared exponential (the default) or a Matérn kernel (1/2, 3/2, 5/2), each with an sd σ_f and a length scale ℓ.
  - **Cost:** it costs O(n k) per evaluation instead of the exact GP's O(n³).
  - **Where it is defined:** only inside [c_x - L, c_x + L], so predictions beyond it are NaN.

The priors:
- **σ_s and σ_f:** `prior_smooth_sd`, by default exponential with mean s_y, as the group-level τ.
- **ℓ:** `prior_lengthscale`, by default inverse gamma(2, range / 10), as in section 22.

All the coefficients are sampled non-centred, as standard normals.

**Motorcycle crash, again.** The head accelerations of section 22, as a spline and as an approximate GP:

```odin
spline, _ := by.bayes_glm(nil, accel, 0, .Gaussian, {smooths = []by.Glm_Smooth{{kind = .Spline, x = times, k = 20}}})
gp, _ := by.bayes_glm(nil, accel, 0, .Gaussian,
    {smooths = []by.Glm_Smooth{{kind = .Gp, x = times, k = 30}}, sample = {target_accept = 0.95}})
eta := by.bayes_glm_mean(gp, nil, smooth_new = []f64{20})      // draws of α + f(20 ms)
f := by.bayes_glm_smooth(gp, 0, []f64{14, 20, 30, 40, 50})     // draws of f alone, S x 5
```

| | spline, k = 20 (0.76 s) | HSGP, m = 30 (3.0 s) | exact GP (section 22, 15.7 s) |
|---|---|---|---|
| noise σ | 22.8 [20.1, 26.0] | 22.8 [20.2, 25.9] | 22.8 [20.2, 25.8] |
| σ_s or σ_f | 124 [84, 182] | 50.4 [29.6, 92.4] | 48.0 [28.9, 85.2] |
| length ℓ | | 5.12 [3.46, 6.88] ms | 5.05 [3.48, 6.72] ms |
| 14 ms | -11.0 [-23.0, 1.0] | -11.1 [-21.8, 0.2] | |
| 20 ms | -112 [-126, -100] | -114 [-126, -102] | -114 [-126, -102] |
| 30 ms | 29.1 [13.8, 44.4] | 30.7 [16.8, 44.8] | 31 [17, 45] |
| 50 ms | -8.3 [-28.5, 12.1] | -8.4 [-29.4, 11.9] | |
| 60 ms (beyond the data) | 15 [-60, 91] | 4 [-51, 61] | |

What the comparison shows:
- **The approximation:** the HSGP's posterior is the exact GP's. With m = 30 basis functions it differs from it by 0.001 posterior sds; section 25 has the check. It takes a fifth of the time, and the gap grows with n.
- **The spline:** it finds the same dip and rebound. Its σ_s is on its own scale, a different quantity from the GP's σ_f.
- **Beyond the data:** the spline goes on as a line, with an interval of ±75 g at 60 ms. The GP returns towards the intercept with its prior's spread.
- **Prediction:** LOO cannot tell the two apart (GP - spline 0.8 ± 0.7).

**Coal mining disasters, again.** Section 22 wrote the log-Gaussian Cox process as a tensor model with an exact latent GP; it took 5 minutes. As a Poisson GLM with a GP term:

```odin
fit, _ := by.bayes_glm(nil, coal, 0, .Poisson,
    {smooths = []by.Glm_Smooth{{kind = .Gp, x = years, k = 40}}, sample = {target_accept = 0.99}})
rate := by.bayes_glm_mean(fit, nil, smooth_new = []f64{1891})    // disasters per year
```

| year | GP term, m = 40 (4.1 s) | exact latent GP, same priors (6 min 40 s) |
|---|---|---|
| 1851 | 2.90 [1.68, 4.71] | 2.93 [1.69, 4.73] |
| 1871 | 3.50 [2.56, 4.58] | 3.49 [2.55, 4.59] |
| 1886 | 2.38 [1.67, 3.32] | 2.39 [1.69, 3.32] |
| 1891 | 1.69 [1.06, 2.38] | 1.69 [1.08, 2.38] |
| 1901 | 1.03 [0.58, 1.56] | 1.04 [0.59, 1.58] |
| 1921 | 0.80 [0.37, 1.27] | 0.80 [0.37, 1.29] |
| 1962 | 0.56 [0.17, 1.20] | 0.57 [0.17, 1.23] |
| length ℓ | 15.0 [6.8, 30.2] years | 15.4 [6.6, 31.7] years |

The two agree within 0.06 posterior sds, and the GP term is about 100 times faster. The GP term had no divergences at target acceptance 0.99; the exact GP had 5. (These are the default priors, inverse gamma(2, 11.1) for ℓ; section 22 used a lognormal one around 20 years, hence its slightly different rates.)

Choosing the settings:
- **The number of functions:** a GP term needs more of them for shorter length scales. Riutort-Mayol et al. recommend m ≥ 1.75 c / (ℓ / half the range) for the squared exponential (more for Matérn kernels), and c ≥ 1.2. If the posterior of ℓ sits near the shortest length m can represent, raise m.
- **The spline's k:** k sets only the most wiggliness the term can have, because the penalty chooses the actual smoothness. 10 is mgcv's default; give a wiggly curve such as this one 20.
- **The sampler:** GP terms can produce a few divergences where the length scale meets the coefficients' scales: 9 on mcycle at the default target acceptance of 0.8, 1 at 0.95, none at 0.99. Raise `sample.target_accept` until they go. Spline terms had none.

For predictions, `bayes_glm_mean` takes the covariates of the smooth terms in `smooth_new` (one per term) and `bayes_glm_predict` in `Glm_New_Data.smooth_x` (rows x terms). `bayes_glm_smooth(fit, term, x_grid)` gives the draws of one term's f, to plot it. In `fit.draws`, each term's parameters are indexed by `fit.smooths[t]`:
- **`.lin`:** the spline's slope per unit of x;
- **`.sd`:** σ_s or σ_f;
- **`.ls`:** ℓ;
- **`.coef`:** the k coefficients.

### Distributional regression: predictors of σ and φ

So far every row shared one σ (or φ, a, k). In distributional regression the auxiliary parameter has predictors of its own, as brms's `bf(y ~ x, sigma ~ w)`:

log σ_i = log σ̄ + Σ_j γ_j (w_ij - w̄_j)

How to set it up:
- **The predictors:** `Bayes_Glm_Options.aux_x` holds them, n x `aux_p` row-major. They apply to σ (Gaussian, Student t, lognormal), φ (negative binomial and its zero-inflated and hurdle forms, beta), the gamma shape a or the Weibull shape k.
- **The priors:** σ̄, the value at the predictors' means, keeps the family's prior, as without predictors. The slopes γ_j have `prior_aux_coef`, by default N(0, (2.5 / sd(w_j))²).
- **In the draws:** `fit.draws` holds σ̄ at `sigma_index` (or `aux_index`) and the slopes from `aux_slope_index`.

**Motorcycle crash, a third time.** The accelerations scatter far more in the middle of the crash than at its start, which the models above ignored. Here the spline above stays for the mean, and log σ gets a natural spline of time with 4 degrees of freedom, built with the stats package:

```odin
basis, cols, _ := st.ns_basis(times, {df = 4})
w := make([]f64, n * 4)                                   // n x 4, row-major
for c, j in cols {for i in 0 ..< n {w[i * 4 + j] = c[i]}}
smooth := []by.Glm_Smooth{{kind = .Spline, x = times, k = 20}}
homo, _ := by.bayes_glm(nil, accel, 0, .Gaussian, {smooths = smooth})
het, _ := by.bayes_glm(nil, accel, 0, .Gaussian,
    {smooths = smooth, aux_x = w, aux_p = 4, sample = {target_accept = 0.95}})    // 6.7 s
l1, _ := by.bayes_glm_loo(&homo)
l2, _ := by.bayes_glm_loo(&het, moment_match = true)
diff, se, _ := by.loo_compare(l2, l1)
```

| time | σ [95%] |
|---|---|
| 5 ms | 1.5 [1.0, 2.3] g |
| 15 ms | 14.7 [11.5, 18.6] g |
| 20 ms | 24.6 [20.0, 30.3] g |
| 30 ms | 32.9 [25.8, 42.0] g |
| 40 ms | 26.2 [19.8, 35.5] g |
| 50 ms | 13.4 [9.3, 20.2] g |

The constant-σ model put σ at 22.8 g throughout.

What the results show:
- **The noise:** σ grows twentyfold from the quiet start to the impact and falls again afterwards.
- **Prediction:** LOO prefers this model by 35.7 ± 9.6. The constant-σ model's intervals were far too wide at the start and too narrow in the middle.
- **The mean:** it is barely changed (-111.6 g at 20 ms against -112.2).
- **LOO's diagnostics:** one reading had a plain k̂ of 1.0. Moment matching (section 14) brings it down to 0.62.

For predictions, `bayes_glm_mean` takes the predictors of σ in `aux_new`, and `bayes_glm_predict` in `Glm_New_Data.aux_x`. Here those are `st.spline_basis_predict(&basis, new_times)`. They change the mean only for the lognormal and hurdle families, but every simulated observation.

### From a DataFrame

`bayes_glm_from_df` takes the model from the columns of a DataFrame. The predictors are terms of `stats.model_matrix` (the [statistics guide](stats_guide.md), section 24): numeric columns, String columns as treatment contrasts, `"a:b"` and `"a*b"`. Everything else is named by column in `Glm_Df_Options`:

```odin
d := by.Glm_Df_Options{terms = {{groups = "Subject", slopes = {"Days"}}}}
fit, design, ok := by.bayes_glm_from_df(&df, "Reaction", {"Days"}, .Gaussian, d)
defer {by.bayes_glm_destroy(&fit); by.glm_design_destroy(&design)}
names := by.bayes_glm_param_names(&fit, design = &design)
// Intercept, b_Days, sigma, sd_Subject[Intercept], sd_Subject[Days],
// cor_Subject[Days,Intercept], r_Subject[308,Intercept], r_Subject[308,Days], ...
```

This is the sleepstudy model of the group-level terms above, and it gives the same draws as building the arrays by hand. The columns:
- **The response:** numeric, or a String column. A binomial response then has two labels, and the second is 1 (for example no and yes). Ordinal and categorical responses take the labels as their categories, sorted or in the order of `response_levels`.
- **Group-level terms:** `groups` for a varying intercept, or `terms` with the grouping column (String, Int or Bool) and the varying slopes named by design column (`"Days"`, `"wc[T.yes]"`).
- **More columns:** `trials`, `offset`, `censoring` (String none, right, left, interval, or Int 0 to 3) with `y_upper`, `smooths` (a column per smooth term), and `zi` and `aux`: terms for the predictors of π and of σ or φ.
- **Nulls:** rows with a null in any column used are left out; `design.rows` lists the rows used. `Glm_Df_Options.design` passes `levels` and `factors` to the model matrices, for example `factors = {"period"}` for an Int column of codes.

The `Glm_Design` keeps the model matrices and the labels of the response and of each grouping column. `glm_design_new(&design, &new_df, set)` builds the predictors and the `Glm_New_Data` of other rows for `bayes_glm_predict`: a fitted subject keeps its effects, an unknown label is a new group (rows with the same label share it), and a null is a new group of its own. With `fitted_rows = true` on the fitted DataFrame, it gives one row per fitted row with the variables in `set` held at values. That is the counterfactual design of the `_at` effects below. `bayes_glm_param_names` and `bayes_glm_draws_frame` name the parameters by the columns when given the design.

### Average predictions, comparisons and slopes

A coefficient on the log-odds or log scale is hard to read, and in a categorical model it compares with the baseline category. On the scale of the data, an effect depends on the other predictors. The procedures below average it over the rows of the data, draw by draw, as R's marginaleffects does with `avg_predictions`, `avg_comparisons` and `avg_slopes` on a brms fit. The draws of the average are the posterior of the effect:

| Procedure | The average over the rows of |
|---|---|
| `bayes_glm_avg_prediction(&fit, set, options)` | the prediction, with the predictors in `set` held at given values (nil: as observed) |
| `bayes_glm_avg_comparison(&fit, from, to, options)` | the prediction with the predictors set as in `to`, minus the one with them as in `from`; with `ratio = true`, the ratio of the two averages |
| `bayes_glm_avg_slope(&fit, column, options)` | the derivative of the prediction by one predictor (central differences, step 1e-4 sd) |

How it works:
- **Setting predictors:** a `Glm_Set{column, value, shift}` sets column j of x to a value, or with `shift = true` adds the value to the observed one. A comparison of +1 unit is then `to = {{j, 1, true}}` with `from = nil`. A factor coded by several dummy columns takes one `Glm_Set` per column.
- **The prediction:** the mean response E[y] (with σ for the lognormal family and π for zero-inflated and hurdle ones); for a categorical fit, the probabilities of all K categories. With `link = true`, the linear predictor (categorical: η_1 .. η_{K-1}).
- **What each row keeps:** its group-level effects, smooth terms, offset and the predictors of σ and π. `no_groups = true` leaves the group-level effects out (brms's `re_formula = NA`).
- **Which rows:** `rows` limits the average to some rows, such as the treated ones or one region.
- **The result:** a `Glm_Effect` with the draws (S x outputs) and a `Draws_Summary` per output. Free it with `bayes_glm_effect_destroy`.

**Women's labour force participation.** carData's Mroz data, from the 1975 PSID: whether 753 married women worked, by their number of children under 6 (k5) and from 6 to 18, age, college education of wife and husband, log wage and other family income. A logistic regression:

```odin
fit, _ := by.bayes_glm(x, lfp, 7, .Binomial)
kids, _ := by.bayes_glm_avg_slope(&fit, 0)                                        // per child under 6
college, _ := by.bayes_glm_avg_comparison(&fit, {{3, 0, false}}, {{3, 1, false}})  // wife's college
defer by.bayes_glm_effect_destroy(&kids)
```

| | posterior mean [95%] | statsmodels `get_margeff` at the MLE |
|---|---|---|
| coefficient of k5 (log odds) | -1.49 [-1.88, -1.09] | -1.46 |
| average slope of k5 | -0.305 [-0.371, -0.233] | -0.304 |
| wife's college: difference | 0.163 [0.074, 0.245] | |
| wife's college: ratio | 1.31 [1.14, 1.50] | |
| average P(working) | 0.568 [0.537, 0.600] | 0.568 (observed share) |

Each child under 6 lowers the probability of working by about 30 percentage points on average. A college degree raises it by 16 points, or by a factor of 1.31. Each effect takes about 10 ms for the 4000 draws and 753 rows. The effects in the Chile example above come from the same procedures, one output per category.

**Factors and interactions.** A `Glm_Set` changes one column. When a variable enters several columns, as a factor's indicators or a term of an interaction do, build the design with `stats.model_matrix` and give the effects whole counterfactual designs. `stats.model_matrix_new` sets a variable for every row, and the columns that contain it follow:

```odin
mm, _ := st.model_matrix(&df, {"k5*wc", "age", "inc"}, {required = {"lfp"}})
fit, _ := by.bayes_glm(mm.x, lfp, mm.p, .Binomial)                // lfp in the rows of mm.rows
x0, _, _ := st.model_matrix_new(&mm, &df, {{name = "wc", level = "no"}})
x1, _, _ := st.model_matrix_new(&mm, &df, {{name = "wc", level = "yes"}})
college, _ := by.bayes_glm_avg_comparison_at(&fit, x0, x1)
```

`bayes_glm_avg_prediction_at`, `_comparison_at` and `_slope_at` take designs with one row per row averaged over (all rows, or those of `options.rows`). For a fit of `bayes_glm_from_df`, `glm_design_new(&design, &df, {{name = "wc", level = "yes"}}, fitted_rows = true)` builds such a design directly. Each row keeps its group-level effects, smooth terms and offset. With the interaction of young children and the wife's college:
- **The interaction coefficient** is small on the log-odds scale: 0.14 [-0.51, 0.83].
- **On the probability scale** the effect of young children still differs. Each child lowers the probability of working by 0.336 [0.240, 0.429] for women without college and by 0.248 [0.166, 0.326] for those with it: the latter work more often, nearer the probability's upper end, where the logistic curve is flatter. For these slopes, `model_matrix_new` shifts k5 by ±h/2 and `rows` picks each group.
- **College** raises the probability of working by 0.219 [0.148, 0.286], close to the model without the interaction.

### Several responses: multivariate regression

Several continuous outcomes of the same units, such as two exam scores of each student, are often correlated beyond what the predictors explain. `bayes_mvreg(y, r, xs, options)` models the r responses jointly, as brms's `mvbind(y1, y2) ~ ...` with residual correlations. y is n x r, row-major:

    y_i = (y_i1 .. y_ir) ~ N_r(μ_i, Σ),   μ_ik = α_k + Σ_j β_kj x_kij + (the group-level effects of response k),   Σ = diag(σ) Ω diag(σ)

The parts of the model:
- **Each response** has its own intercept, slopes and residual sd σ_k. `xs` holds the predictors: one `Mvreg_X{x, p}` shared by all responses, or one per response (seemingly unrelated regressions).
- **The residual correlations** Ω have an LKJ(η) prior on their Cholesky factor, as brms (`lkj_rescor`, default 1: uniform over correlation matrices). `no_rescor = true` makes the residuals independent.
- **`family = .Student_T`** is the multivariate t, with one ν for all responses: a row that is an outlier is one in all its responses.
- **Group-level terms** (`groups`, `terms` with `Mvreg_Group_Term`) give every response a varying intercept and varying slopes. By default the effects of all responses form one vector per group, with one correlation matrix (brms's `(1 | p | school)` in every formula). The correlation between a school's effects on two scores is then part of the posterior. `separate = true` gives each response its own correlation matrix (brms's `(1 | school)`).
- **Missing responses** are NaN in y. A row's likelihood is the density of its observed responses, so a row with one score missing still informs the other. `bayes_mvreg_impute(&fit)` draws the missing values from their distribution given the row's observed responses, draw by draw. Every row needs at least one observed response.
- **The priors** are `bayes_glm`'s Gaussian defaults, response by response: the intercepts N(ȳ_k, (2.5 s_k)²), the slopes N(0, (2.5 s_k / sd(x_kj))²), and σ_k and the τ of response k exponential with mean s_k, where s_k is the sd of response k's observed values. `prior`, `prior_intercept`, `prior_sigma`, `prior_tau`, `prior_df` and `lkj` replace them, as in `bayes_glm`.

The draws hold, per response, its intercept (for the uncentred predictors) and slopes from `coef_index[k]`, then σ_1 .. σ_r (`sigma_index`), the residual correlations (`rescor_index`), ν (`nu_index`), and per term its τ, correlations and effects (`terms`, as in `bayes_glm`). With one response the model is `bayes_glm`'s Gaussian or Student t model, with the same log density.

**GCSE scores.** mlmRev's Gcsemv, Goldstein's classic example of a multivariate multilevel model: the written paper and coursework scores (out of 100) of 1905 students in 73 schools, with 202 written and 180 coursework scores missing. Both scores, by gender, with school intercepts correlated across the two:

```odin
df := imp.csv_load("Gcsemv.csv")                 // school, student, gender, written, course
fit, design, ok := by.bayes_mvreg_from_df(&df, {"written", "course"}, {"gender"}, {groups = "school"})
defer {by.bayes_mvreg_destroy(&fit); by.mvreg_design_destroy(&design)}
names := by.bayes_mvreg_param_names(&fit, design = &design)
// b_written_Intercept, b_written_gender[T.M], b_course_Intercept, b_course_gender[T.M],
// sigma_written, sigma_course, rescor__written__course,
// sd_school__written_Intercept, sd_school__course_Intercept,
// cor_school__written_Intercept__course_Intercept, r_school__written[20920,Intercept], ...
```

`bayes_mvreg_from_df` takes the responses as numeric columns, where a null is a missing score. The predictors are `stats.model_matrix` terms, shared or per response (`Mvreg_Df_Options.predictors`). Groups and varying slopes are named by column, as in `bayes_glm_from_df`. The fit takes 6.5 s, with no divergences and R-hat at most 1.014 for the 156 parameters:

| | posterior mean [95%] | maximum likelihood |
|---|---|---|
| girls' written score (intercept) | 46.5 [44.6, 48.3] | 46.5 |
| boys minus girls, written | 2.5 [1.4, 3.6] | 2.5 |
| girls' coursework score | 76.3 [73.9, 78.6] | 76.4 |
| boys minus girls, coursework | -6.8 [-8.1, -5.4] | -6.8 |
| student-level sd σ: written, coursework | 11.2, 13.4 | 11.2, 13.4 |
| student-level correlation | 0.485 [0.448, 0.523] | 0.486 |
| school-level sd τ: written, coursework | 7.0 [5.7, 8.6], 8.9 [7.3, 10.9] | 6.8, 8.7 |
| school-level correlation | 0.40 [0.16, 0.62] | 0.42 |

The maximum-likelihood column integrates the school effects out (numpy). What the fit shows:
- **Gender:** girls score 2.5 points lower on the written paper and 6.8 points higher on coursework.
- **The two scores go together:** a student who does well on one tends to do well on the other, beyond gender and school (correlation 0.49). Schools strong in one tend to be strong in the other (0.40).
- **The school sds** are a little above their maximum-likelihood values, because their posteriors are skewed to the right and the mean is not the mode.

**Comparing models.** `fit.log_lik` holds each row's log density of its observed responses, so `loo` compares models of the same rows:

| model | elpd_loo difference |
|---|---|
| correlated school effects (above) | 0 |
| separate school effects (`terms = {{groups = "school", separate = true}}`) | -0.7 ± 1.6 |
| also independent residuals (`no_rescor = true`): two separate regressions | -205.0 ± 19.6 |

The residual correlation matters a great deal for prediction, and the correlation of the school effects hardly at all.

**Missing scores.** The 180 students without a coursework score get imputed scores averaging 71.5, below the observed mean of 73.4. Their written scores (45.2 on average, against 46.4) and their schools point lower, and the correlations carry that over. An analysis of the complete rows alone would lose them. The first student, with 23 on the written paper, gets a coursework score of 51.2 [27.2, 75.7].

**Predictions.** A new girl in a new school, drawn with `bayes_mvreg_predict` (gender[T.M] = 0, group -1):

```odin
y_rep, _ := by.bayes_mvreg_predict(&fit, {{x = {0}, p = 1}}, {groups = {{-1}}})   // S x 1 x 2
defer delete(y_rep)
```

Her written score is 46.2 [21.1, 71.5] and her coursework score 76.2 [44.0, 107.8]. The two draws correlate at 0.45, through the school and the student. The upper end exceeds 100: the normal model knows nothing of the scale's ceiling. `bayes_mvreg_mean` gives the expected scores μ without the residuals. `mvreg_design_new(&design, &new_df)` builds the predictors and groups of new rows from a DataFrame: a known school keeps its effects, and an unknown or null one is a new school.

### Large data and saved fits

**The likelihood on the threads.** From 1024 observations (`by.glm_parallel_min`), `bayes_glm` splits the rows of its likelihood into 64 fixed chunks. The chunks run on the threads, and their sums are added in chunk order. Inside NUTS each chain gets its share of the threads (section 12). The draws are the same with any number of threads. Below 1024 rows they are added in order on one thread. Times for 4 x 300 iterations on synthetic data with 5 predictors and 100 groups, on an 8-core machine with 16 threads:

| model | rows | one thread per chain | all threads |
|---|---|---|---|
| Gaussian with a spline term | 5,000 | 16.0 s | 8.6 s |
| Gaussian with a spline term | 50,000 | 190 s | 102 s |
| Poisson | 50,000 | 71 s | 32 s |
| negative binomial | 50,000 | 226 s | 90 s |

With one thread per chain, four chains keep only four of the eight cores busy; sharing the threads uses all of them, for a gain of about 2 to 2.5 times. The pointwise log likelihood `fit.log_lik` (S x n) is computed draw by draw on the threads as well. The doctor-visit hurdle model above (4406 rows) takes 10.2 s rather than 23.4 s on one thread per chain.

**Saving a fit.** A fit that took minutes can be kept in a file and loaded in a later program:

```odin
opts := by.Bayes_Glm_Options{zi_x = Z, zi_p = 5}
fit, _ := by.bayes_glm(X, visits, 7, .Hurdle_Negative_Binomial, opts)
by.bayes_glm_save(&fit, "nmes_hurdle.fit")                 // 645 KB, 2 ms

// later: the same data and options
fit2, ok := by.bayes_glm_load("nmes_hurdle.fit", X, visits, 7, .Hurdle_Negative_Binomial, opts)  // 0.45 s
defer by.bayes_glm_destroy(&fit2)
```

How it works:
- **What the file holds:** the sampler's result exactly: the draws on the internal scale, the per-draw statistics, the step sizes and the metric. With `.SMC` it also holds the evidence. It does not hold the data.
- **Loading:** `bayes_glm_load` rebuilds the model from the data and options you pass, then recomputes the natural draws, the summary and `fit.log_lik`. The loaded fit is the fitted one, value for value.
- **The check:** the file stores the log density at three draws. If the rebuilt model gives other values (other data, family, priors or terms), loading fails with a message.
- **Any sampler's result:** `sample_result_save` and `sample_result_load` keep a `Sample_Result` of your own models the same way.

**Exporting the draws.** `bayes_glm_draws_frame(&fit)` gives the natural draws as a DataFrame: the columns are `chain` and `draw`, then one per parameter, named by `bayes_glm_param_names` after brms. For the hurdle model they are Intercept, b[1] .. b[7], shape, hu_Intercept and hu_b[1] .. hu_b[5]. The [data I/O guide](data_io_guide.md)'s `exporter.csv_save` or `exporter.parquet_save` writes the frame for ArviZ, R or a spreadsheet. `draws_frame(res, names)` does the same for any `Sample_Result`.

## 19. Checking models and making decisions

A posterior is only as good as the model behind it. This section has the tools to check a model and the sampler, and to turn a posterior into decisions:
- **Predictive checks:** simulate data from the fitted model and compare it with the real data.
- **LOO-PIT:** check that each observation's leave-one-out predictive distribution is calibrated.
- **Sampler warnings and plots of the draws:** divergences, the tree-depth limit and the energy diagnostic E-BFMI; pairs, energy, autocorrelation, posterior density and Pareto k plots.
- **Prior sensitivity:** power-scale the prior and the likelihood to see which parameters depend on the prior.
- **Simulation-based calibration (SBC):** check that a posterior computation is correct at all.
- **K-fold cross-validation and model weights:** stacking and pseudo-BMA+.
- **Decisions:** the probability of direction, regions of practical equivalence, A/B comparisons of proportions and rates, and the Bayesian bootstrap.

### Posterior predictive checks

A posterior predictive check simulates replicated data sets y_rep from the fitted model, one per posterior draw, and compares a statistic T of the real data with its distribution over the replications. The p-value P(T(y_rep) ≥ T(y)) near 0 or 1 shows what the model cannot reproduce.

For `bayes_glm` fits:
- **`bayes_glm_replicate(fit)`:** replicated data sets at the observed predictors, groups, trials and offsets. The result is S x n, row-major.
- **`bayes_glm_predict(fit, x_new, new)`:** new observations at new predictors. `Glm_New_Data` gives their groups, trials and offsets. A group of the fit keeps its estimated effects. A group index of G or more is a new group, shared by the rows with that index; -1 gives each row a new group of its own. A model with predictors of π needs them for the new rows too (`zi_x`).
- **`bayes_glm_prior(x, y, p, family, options, draws)`:** a `Bayes_Glm` whose draws come from the priors alone. The same procedures then give the prior predictive distribution: what the model expects before it sees the data. Improper priors are refused.

`ppc_stat(y, y_rep, stat, data)` evaluates the statistic on the data and on every replication. It returns a `Ppc_Result` with `observed`, `replicated` and `p_value`. `ppc_mean`, `ppc_sd`, `ppc_min`, `ppc_max` and `ppc_zeros` (the share of zeros) are ready-made. Any `proc(y: []f64, data: rawptr) -> f64` works, with `data` passed through.

**Herds of cattle.** cbpp's 56 herd-period counts of pleuropneumonia (section 18), fitted with one rate for all herds and with an intercept per herd (the periods are left out here to keep the example small). The statistic of interest is the spread of the proportions y / size, which needs the sizes:

```odin
prop_sd :: proc(y: []f64, data: rawptr) -> f64 {
    size := (^[]f64)(data)^
    p := make([]f64, len(y), context.temp_allocator)
    for v, i in y {p[i] = v / size[i]}
    return by.ppc_sd(p, nil)
}

fit, _ := by.bayes_glm(nil, cases, 0, .Binomial, {trials = size, groups = herd})
rep := by.bayes_glm_replicate(fit)
sd, _ := by.ppc_stat(cases, rep, prop_sd, &size)
zeros, _ := by.ppc_stat(cases, rep, by.ppc_zeros)
pit, _ := by.loo_pit(cases, rep, fit.log_lik, discrete = true)
```

| | data | one rate: p-value | herd intercepts: p-value |
|---|---|---|---|
| sd of the proportions | 0.140 | 0.034 | 0.585 |
| share of zero counts | 0.393 | 0.004 | 0.048 |
| largest count | 12 | 0.000 | 0.385 |
| LOO-PIT, Kolmogorov-Smirnov p-value | | 0.022 | 0.173 |
| elpd (PSIS-LOO) | | -121.9 | -109.1 |

![cbpp, one rate: the sd of the proportions](images/bayes_ppc_sd.png)

What the checks show:
- **One rate for all herds:** the data spread more than the model allows. The replicated sd is 0.102 [0.077, 0.147] against the data's 0.140. Not one replication reaches the data's largest count of 12, and there are too few zeros. This is overdispersion: the herds differ.
- **Herd intercepts:** these reproduce the spread (replicated sd 0.150 [0.103, 0.209]) and the largest count, and LOO prefers them by 12.8 in elpd.
- **The zeros:** they are still at the edge (p = 0.048). The incidence falls over the four periods; with the periods added, as in section 18, their p-value is 0.34.

![cbpp, herd intercepts: the proportions of the data and 50 replications](images/bayes_ppc_density.png)

A **new herd** of 20 cattle, from `bayes_glm_predict(fit, nil, {trials = []f64{20}})`: no case with probability 0.157, one or two with 0.383, three to five with 0.310, six or more with 0.150, 2.95 on average. Its intercept is unknown, so the predictions spread over the herds' range.

The **prior predictive distribution** of the herd model (`bayes_glm_prior`, 4000 draws) shows what the default priors imply. The mean incidence proportion over the 56 herd-periods has median 0.51 and a 90% range of 0.024 to 0.977. The priors are weakly informative: they allow nearly any incidence without piling up at 0 or 1, with P(< 1%) = 0.03 and P(> 99%) = 0.02.

### LOO-PIT

The probability integral transform of observation i under its leave-one-out predictive distribution, P(y_rep,i ≤ y_i), is uniform when the model is calibrated. A U shape means predictions that are too narrow; a hump in the middle means predictions that are too wide. `loo_pit(y, y_rep, log_lik, r_eff, discrete)` computes it from the replications and the pointwise log likelihood (the same draws) with PSIS weights, as ArviZ's `loo_pit`. For counts the transform is randomized, P(y_rep < y) + U P(y_rep = y) with U uniform, so that it is uniform too (`discrete = true`). A test of uniformity, such as `stats.ks_test_one_sample(pit, st.Uniform{0, 1})`, summarizes it. For cbpp it is 0.022 with one rate and 0.173 with herd intercepts (the table above).

`plot.pit_ecdf_png(pit, path)` shows where the transforms depart from uniformity (Säilynoja, Bürkner and Vehtari 2022, as bayesplot's `ppc_pit_ecdf`):
- **The curve:** the empirical distribution function of the transforms minus the uniform one.
- **The band:** a simultaneous 95% band, from `stats.ecdf_band`. A uniform sample leaves it anywhere with probability 5%, so a curve that leaves the band is evidence against calibration.
- **How to read it:** a curve that rises and then falls back means too many small transforms, observations below their predictions, as in the plot of the one-rate model.

The band of pointwise binomial intervals at level γ is widened until the probability that the whole curve stays inside reaches 95%. That probability is computed exactly, by stepping the count of transforms below each grid point along the grid, as ArviZ's `ecdf_confidence_band`.

![cbpp, one rate: the LOO-PIT curve reaches the edge of the band](images/bayes_pit_ecdf_onerate.png)

### Sampler warnings

`sampler_diagnostics(res)` collects the warnings of a NUTS run:
- **Divergences:** transitions whose energy error exceeded 1000. The posterior has regions the sampler cannot follow, and the draws may be biased.
- **Depth-limit hits:** transitions that stopped at `max_depth` doublings. They are an efficiency problem.
- **E-BFMI:** the energy Bayesian fraction of missing information of each chain, mean((E_t - E_{t-1})²) / var(E) (`e_bfmi`, as ArviZ's `bfmi`). Below 0.3, momentum resampling explores the energy distribution poorly, typically in funnels and heavy tails.

`ok` is true when none of them fires. `trace_png` and `rank_png` of the `plot` package draw a coordinate's chains. Well-mixed chains give rank histograms that are flat and overlap.

The eight schools of section 12, centred (the effects θ_j sampled directly) and non-centred (θ_j = μ + τ z_j):

```odin
res, _ := by.sample(schools_centred, nil, 10, {has_gradient = true})
d := by.sampler_diagnostics(res)
plot.rank_png(res.samples, res.chains, res.draws, res.dim, 1, "rank.png")   // log τ
```

| | divergences | E-BFMI of the four chains | R-hat of log τ | bulk ESS of log τ |
|---|---|---|---|---|
| centred | 135 | 0.31, 0.19, 0.14, 0.32 | 1.084 | 37 |
| non-centred (target acceptance 0.95) | 0 | 0.98, 0.90, 0.94, 0.93 | 1.004 | 2328 |

![Eight schools, centred: rank histograms of log τ](images/bayes_rank_centred.png)

The centred model fails every check: divergences, low E-BFMI in two chains, and chains that disagree about small τ. Chains 2 and 3 pile up in the lowest ranks, the neck of the funnel. The non-centred model passes them all.

### Plots of the draws

The `plot` package draws the draws of a `Sample_Result` (or any draws in its layout):

| Procedure | Shows |
|---|---|
| `trace_png`, `rank_png` | one coordinate by chain (above) |
| `posterior_intervals_png(samples, chains, draws, dim, path, coords, labels, inner = 0.5, outer = 0.9, reference)` | medians with 50% and 90% intervals, one row per coordinate, as bayesplot's `mcmc_intervals` (section 12) |
| `pairs_png(samples, chains, draws, dim, path, coords, labels, divergent)` | histograms and pairwise scatter plots, with the draws of divergent transitions in red, as `mcmc_pairs` |
| `energy_png(energy, chains, draws, path)` | the energy's density and that of its changes between draws, as ArviZ's `plot_energy` |
| `autocorrelation_png(samples, chains, draws, dim, j, path, max_lag)` | each chain's autocorrelation of coordinate j |
| `posterior_density_png(values, path, low, high, reference)` | a kernel density with an interval shaded, such as the HDI, as ArviZ's `plot_posterior` |
| `pareto_k_png(k, path, threshold)` | PSIS-LOO's k̂ of every observation, those above the threshold in red |
| `pit_ecdf_png(pit, path, prob)` | LOO-PIT with its simultaneous band (above) |

For the centred eight schools of the table above:

```odin
plot.pairs_png(res.samples, res.chains, res.draws, res.dim, "pairs.png", coords = {0, 1, 2}, labels = {"μ", "log τ", "θ1"}, divergent = res.divergent)
plot.energy_png(res.energy, res.chains, res.draws, "energy.png")
plot.autocorrelation_png(res.samples, res.chains, res.draws, res.dim, 1, "acf.png", max_lag = 50)
```

![Eight schools, centred: the divergent transitions gather at small τ](images/bayes_pairs_centred.png)

The divergences gather where log τ is small, at the neck of the funnel that chains 2 and 3 cannot leave. That is where the posterior's curvature changes faster than the step size allows.

![Eight schools, centred: the energy and its transitions](images/bayes_energy_centred.png)

The energy plot shows E-BFMI as a picture. The changes of the energy between draws (orange) are much narrower than the energy's own spread (blue), so each draw moves only a little through the energy levels.

![Eight schools, centred: autocorrelation of log τ](images/bayes_acf_centred.png)

The autocorrelations of log τ decay slowly; in chain 3 they are still 0.55 after 50 draws. That is why its bulk ESS is 37 out of 4000 draws.

![Eight schools, non-centred: τ with its 90% HDI](images/bayes_posterior_tau.png)

The posterior of τ in the non-centred model has mean 3.53, and its 90% HDI [0.01, 7.66] starts at zero: the schools may not differ at all.

![cbpp, herd intercepts: Pareto k of PSIS-LOO](images/bayes_pareto_k.png)

The herd model's PSIS-LOO has five herd-periods with k̂ above 0.7 (the largest 1.28): their leave-one-out estimates are unreliable. Each herd's intercept rests on about four observations, so leaving one out changes the posterior a lot. K-fold cross-validation (below) avoids the importance sampling.

### Prior sensitivity: power-scaling

How much does a posterior depend on its prior? Power-scaling (Kallioinen, Paananen, Bürkner and Vehtari 2023; R's priorsense, ArviZ's `psens`) answers it without refitting:
- **The perturbation:** raise the prior to a power α, p(θ)^α p(y | θ). α > 1 makes it stronger, α < 1 weaker. Raising the likelihood instead does the same to the data.
- **No refitting:** the power-scaled posterior is the posterior reweighted by p(θ)^(α-1), with Pareto-smoothed importance sampling (section 13). All the model has to provide is the log prior and the log likelihood at each draw.
- **The measure:** the cumulative Jensen-Shannon distance between the distribution functions of the draws with and without the weights (`cjs_distance`), per parameter. The sensitivity is its derivative with respect to log₂ α, from α = 0.99 and 1.01.

What the two sensitivities say, with priorsense's threshold of 0.05:

| prior | likelihood | diagnosis | meaning |
|---|---|---|---|
| < 0.05 | ≥ 0.05 | none | the data dominate, as usual |
| ≥ 0.05 | ≥ 0.05 | `.Prior_Data_Conflict` | prior and data pull in different directions |
| > 0.05 | < 0.05 | `.Strong_Prior_Weak_Likelihood` | the posterior is mostly the prior |

```odin
// draws: S x dim; lprior: the log prior at each draw; log_lik: S values or S x n pointwise
r, _ := by.powerscale_sensitivity(draws, dim, lprior, log_lik)
defer by.powerscale_sensitivity_destroy(&r)
// r.prior[j], r.likelihood[j], r.diagnosis[j]; r.k_hat: Pareto k̂ of the four weightings
```

**The log prior.** It is the density of the parameters as the model states them, without the Jacobians of the transformations to the sampled scale. In hierarchical models it covers the top-level parameters only: the distribution of group effects given their standard deviation is part of the model, not the prior (brms's `lprior` convention). For `bayes_glm` fits, `bayes_glm_powerscale(&fit)` does it all; `bayes_glm_log_priors(&fit)` gives the log prior of every draw.

**The Nile after the first Aswan dam.** The flow of 1899-1970 (72 years, mean 850, sd 125), with a normal model for the mean flow and the sd known. Three priors for the mean flow:

```odin
post, _ := by.normal_mean_posterior(prior, after, sd)
// S = 4000 draws th[s] from post; lp[s] = log prior(th[s]); ll[s] = Σ_i log N(y_i | th[s], sd)
r, _ := by.powerscale_sensitivity(th, 1, lp, ll)
```

| prior for the mean flow | posterior | prior | likelihood | diagnosis |
|---|---|---|---|---|
| N(1098, 25.5²): the mean of 1871-1898 and its standard error | 911.8 (sd 12.7) | 0.585 | 0.603 | prior-data conflict |
| N(1098, 135²): one year of 1871-1898 | 852.9 (sd 14.6) | 0.031 | 0.103 | none |
| N(1000, 500²): weakly informative | 850.1 (sd 14.7) | 0.001 | 0.083 | none |

The first prior says the flow is still that of the years before the dam, give or take 25. The data say 850, and the posterior settles at 912, a compromise that neither supports. Power-scaling flags it. The other two priors leave the data in charge.

`powerscale_sequence(draws, dim, lprior, log_lik, lower_alpha = 0.8, steps = 4)` shows the same as a picture. It computes the power-scaled posteriors for α from 0.8 to 1.25: their means, standard deviations, 5%, 50% and 95% quantiles, CJS distances and k̂. `plot.powerscale_png` draws a parameter's median and 90% interval against α:

```odin
q, _ := by.powerscale_sequence(th, 1, lp, ll)
plot.powerscale_png(q.alphas, {q.q05[0], q.median[0], q.q95[0], q.k_hat[0]}, {q.q05[1], q.median[1], q.q95[1], q.k_hat[1]}, "powerscale.png", q.k_threshold)
```

![The Nile with the prior from 1871-1898: the mean flow moves with both the prior and the likelihood](images/bayes_powerscale_nile.png)

With the conflicting prior, a stronger prior (α = 1.25) moves the mean flow from 912 to 923, and a stronger likelihood moves it to 902. Without a conflict the prior's line would be flat. For a parameter with more than one coordinate, take its rows from the arrays: `q.median[c][j * len(q.alphas):(j + 1) * len(q.alphas)]` for coordinate j.

**Eight schools** (non-centred, section 12), with the log prior of μ ~ N(0, 5²) and τ ~ half-Cauchy(0, 5); the θ̃_j belong to the model, not the prior:

| parameter | prior | likelihood | diagnosis |
|---|---|---|---|
| μ | 0.110 | 0.103 | prior-data conflict |
| τ | 0.179 | 0.029 | strong prior, weak likelihood |
| θ₁ | 0.095 | 0.070 | prior-data conflict |

Eight estimates say little about their spread τ, so its posterior is mostly the half-Cauchy prior: a different prior on τ gives a different answer. μ's N(0, 5²) prior is narrow next to the data's average effect of about 8 with a standard error of about 4, so μ depends on both.

**UScrime with `bayes_glm`** (section 18):
- **Default priors:** no flags. Every prior sensitivity is below 0.05 (the largest are the police spendings, 0.049 and 0.048); the likelihood sensitivities are 0.10 to 0.50. The data dominate.
- **The horseshoe:** it is a strong prior by design, and it shows. The clear predictors are flagged as prior-data conflicts, for example education (0.115, 0.588), inequality (0.080, 0.491) and the probability of prison (0.114, 0.400). So are the global scale τ (0.380, 0.658) and the slab c (0.551, 0.138). The predictors shrunk to near zero are not flagged. Their estimates depend on the choices of global scale and slab, so report those choices, and compare with the default priors as in section 18.

**When k̂ is too high: moment matching.** Reweighting works while the power-scaled posterior stays close to the base one. Far from it, or in many dimensions, a few draws carry all the weight: k̂ rises above `k_threshold` and the estimates are wrong, often without looking wrong. Importance weighted moment matching (Paananen, Piironen, Bürkner and Vehtari 2021; R's iwmm, which priorsense uses) then moves the draws as well as reweighting them:
- **The maps:** affine maps of the draws on the unconstrained scale give them the weighted mean, then also the weighted marginal variances, then the weighted covariance. A map is kept when it lowers k̂.
- **The new weights:** each moved draw u' is weighted by the target over the density it came from, log p(u') + (α - 1) log c(u') - log p(u). The maps' constant Jacobian cancels.
- **When it stops:** matching starts when the plain weights' k̂ is above the threshold. It goes on while a map lowers k̂, at most 10 maps (`max_iter`). iwmm stops as soon as k̂ is below the threshold (`stop_at_threshold = true`). The weights are then usable but still uneven, and going on makes the estimates considerably more accurate.

Moving draws needs the model itself, not only its values at the draws. A `Powerscale_Model` holds:
- **`log_density`:** the posterior's log density on the unconstrained scale (the one you sample, with its Jacobians);
- **`log_prior`, `log_lik`:** the components, as for `powerscale_sensitivity`;
- **`transform`:** optionally, the reported quantities at a draw.

The functions run in parallel over the draws, so they must be safe to call from several threads.

```odin
model := by.Powerscale_Model{log_density, log_prior, log_lik, transform, out_dim, &data}
r, _ := by.powerscale_sensitivity_model(model, fit.samples, dim)   // r.matched[c][a]: moved draws
q, _ := by.powerscale_sequence_model(model, fit.samples, dim, lower_alpha = 0.2)
mm, _ := by.powerscale_moment_match(model, fit.samples, dim, component = 0, alpha = 10)  // one weighting
```

Where the plain weights' k̂ is below the threshold, the results are those of `powerscale_sensitivity` and `powerscale_sequence`. Where draws were moved, the CJS distance compares the base draws with the moved, weighted ones (`cjs_distance_between`, priorsense's `cjs_dist`). For `bayes_glm`, `bayes_glm_powerscale(&fit, moment_match = true)` does it all, and `bayes_glm_powerscale_model(&fit)` gives the model.

**Swiss fertility with tight priors.** A Gaussian GLM of fertility on five predictors, with priors that matter: slopes N(0, 0.1²), the intercept N(70, 5²) and σ exponential with mean 5. Power-scaling the prior by α gives the same model with the priors' variances divided by α (σ's mean too), so refits give the truth to compare with. Base posterior means: education -0.222, infant mortality 0.059.

| prior ^ α | k̂: plain, moment matched | education: refit, plain, matched | infant mortality: refit, plain, matched |
|---|---|---|---|
| 0.1 | 1.31, 0.30 (5 maps, 30 ms) | -0.729, -0.465, -0.735 | 0.452, 0.159, 0.453 |
| 10 | 2.40, 0.19 (3 maps, 25 ms) | -0.036, 0.021, -0.035 | 0.007, -0.011, 0.007 |

(The refits used 20,000 draws, the base fit 8000.) Plain reweighting is off by up to 1.8 posterior sds, and nothing but k̂ says so. Moment matching is within 0.04 sds of the refits everywhere.

It has limits. In 66 dimensions (the diabetes data with all 64 of Efron et al.'s predictors) and at k̂ near 1 or above, the weighted moments it starts from rest on a dozen effective draws. Hardly any map then lowers k̂, and the result stays that of plain reweighting. Between k̂ = 0.7 and about 0.95 it still helps: the effective sample size rises 2 to 3 times and the errors halve.

**Cautions:**
- **k̂:** the importance weights must be reliable. `r.k_hat` holds the Pareto k̂ of the four weightings (prior and likelihood, α below and above 1); above `r.k_threshold` the sensitivities are unreliable. For α near 1 this is rare; in all the examples above k̂ ≤ 0.11. Longer sequences (`lower_alpha` far from 1) reach it sooner; moment matching then helps.
- **Constant components:** a component that is constant over the draws, such as a flat prior, cannot be power-scaled. Its sensitivities are NaN.
- **The number of draws:** the CJS distance is normalized over the range of the draws, so the values shift slightly with their number. For the Nile model over all 100 years with a N(1200, 50²) prior, the prior sensitivity is 0.241 from 4000 draws and 0.220 from 100,000.
- **Cost:** a few milliseconds per parameter, without any new fits: 20 ms for eight schools and 35 ms for the 17 parameters of UScrime.

### Simulation-based calibration

SBC (Talts et al. 2018) checks the posterior computation itself, not the model:
1. Draw parameters θ from the prior.
2. Simulate data from the model given θ.
3. Compute the posterior from the data.
4. Record the rank of θ among the posterior draws.

When the computation is correct, the ranks are uniform. `sbc(model, sims, thin, bins)` takes an `Sbc_Model` with `prior`, `simulate` and `posterior` procedures. It returns the ranks and a chi-squared test of their uniformity for every parameter. MCMC draws are autocorrelated, which makes the ranks non-uniform even for a correct sampler: thin them to roughly independent draws.

A normal model with unknown mean and sd, y_i ~ N(μ, σ²), μ ~ N(0, 1), σ ~ half-normal(0, 1), sampled by NUTS on (μ, log σ). There are 500 simulations of 3 observations each, with 2 x 500 draws thinned by 10:

```odin
model := by.Sbc_Model{dim = 2, n = 3, prior = prior, simulate = simulate, posterior = nuts_posterior}
r, _ := by.sbc(model, 500, thin = 10)
```

| | μ: χ², p-value | σ: χ², p-value |
|---|---|---|
| the correct log density | 28.6, 0.073 | 29.0, 0.066 |
| without the Jacobian of log σ | p = 0.001 | 155.2, 2.2e-23 |

The correct sampler passes. Forgetting the term log σ that the change of variables to log σ requires is a classic bug. It passes every convergence diagnostic, but SBC finds it at once. With 3 observations per data set the prior matters, so its mistakes show; with many observations the same bug can hide.

### K-fold cross-validation and model weights

PSIS-LOO (section 14) needs one fit. When many k̂ exceed the threshold, or when whole groups rather than observations should be left out, K-fold cross-validation refits the model K times:
- **`kfold_split(n, k)`:** random folds of sizes differing by at most one, as loo's `kfold_split_random`.
- **`kfold_split_grouped(groups, k)`:** whole groups go to one fold.
- **`kfold(folds, fit, data)`:** calls `fit(train, test, data, allocator)` for every fold. `fit` returns the S x len(test) log likelihood of the held-out observations under the posterior from the others. The result is a `Loo_Result` for `loo_compare` and `loo_model_weights`; its effective number of parameters is NaN.

`loo_model_weights(models, method)` combines models by their pointwise elpd, as loo's `loo_model_weights`:
- **`.Stacking`:** the weights that maximize Σ_i log Σ_k w_k exp(elpd_ik). The weighted mixture of the models' predictive distributions predicts best. Stacking spreads weight over models that predict different observations well, and gives none to a model that adds nothing.
- **`.Pseudo_BMA_Plus`:** w_k ∝ exp(elpd_k) averaged over Bayesian bootstrap draws of the observations. This accounts for the uncertainty in the elpd estimates.
- **`.Pseudo_BMA`:** w_k ∝ exp(elpd_k).

**Swiss fertility** (section 16) with four sets of predictors. Under the reference prior the leave-one-out predictive distributions are Student t in closed form, so `kfold` with one fold per province gives the exact LOO. The callback refits `linear_posterior` without the fold:

```odin
fit :: proc(train, test: []int, data: rawptr, allocator: mem.Allocator) -> ([]f64, bool) {
    // build x, y from the train rows; post := by.linear_posterior(x, y, k)
    // out[s * len(test) + i] = st.scaled_t_logpdf(by.linear_predictive(post, x_i), y_i)
}
r, _ := by.kfold(folds, fit, &model)
w, _ := by.loo_model_weights(results[:], .Stacking)
```

| model | exact LOO elpd (se) | 10-fold elpd | stacking | pseudo-BMA | pseudo-BMA+ |
|---|---|---|---|---|---|
| all five predictors | -163.86 (4.89) | -163.34 | 0.000 | 0.329 | 0.322 |
| without Examination | -163.15 (4.72) | -162.96 | 0.850 | 0.669 | 0.582 |
| Education + Catholic | -168.80 (3.67) | -168.83 | 0.150 | 0.002 | 0.097 |
| intercept only | -187.06 (5.65) | -187.26 | 0.000 | 0.000 | 0.000 |

How the weights differ:
- **The full model:** its elpd is only 0.71 ± 1.14 below the best, so pseudo-BMA gives it a third of the weight. Stacking gives it none: it predicts the same provinces as the model without Examination, and nothing better.
- **Education + Catholic:** 5.6 ± 4.2 below the best, it has almost no pseudo-BMA weight. Stacking gives it 0.15 because it predicts some provinces better than the others do.
- **Pseudo-BMA+** sits in between. The bootstrap shows that the ranking of the top models is uncertain.

### Decisions: direction, ROPE and A/B comparisons

`p_direction(draws)` is the posterior probability that an effect has the sign of most of its draws, max(P(> 0), P(< 0)), as bayestestR's `p_direction`. It measures existence, not size.

A region of practical equivalence (ROPE) is an interval of effects too small to matter, such as ±0.1 standard deviations. `rope(draws, lo, hi, prob)` gives the share of the draws inside the 95% HDI that lie in the ROPE. `rope_decision` applies Kruschke's rule:
- **`.Reject`:** the HDI lies entirely outside the ROPE, so the effect is practically relevant.
- **`.Accept`:** the HDI lies entirely inside, so the effect is practically zero.
- **`.Undecided`:** otherwise.

Swiss fertility on all five predictors, with draws of two coefficients from `linear_coefficient`. The ROPE is ±0.1 sd(y) / sd(x), a tenth of a standard deviation of fertility per standard deviation of the predictor:

| coefficient | posterior | p_direction | ROPE | share in ROPE | decision |
|---|---|---|---|---|---|
| Examination | -0.258 (sd 0.260) | 0.844 | ±0.157 | 0.313 | undecided |
| Education | -0.871 | 1.000 | ±0.130 | 0.000 | reject: a relevant effect |

**A/B comparisons.** `beta_compare(a, b)` compares two beta posteriors of proportions; `gamma_compare(a, b)` compares two gamma posteriors of rates. Both are exact, with no draws. They return the probability that B is larger, and the expected loss of choosing either one: loss_a = E[max(B - A, 0)], the amount by which B exceeds A on average. P(B > A) comes from one integral (beta) or in closed form (gamma), and stays accurate deep in the tails.

```odin
control := st.Beta{0.5 + 11, 0.5 + 128}   // Jeffreys prior, 11 of 139 unvaccinated got TB
vaccine := st.Beta{0.5 + 4, 0.5 + 119}    // 4 of 123 vaccinated
c, _ := by.beta_compare(control, vaccine)  // c.prob_b_greater: P(vaccine rate > control rate)
```

| comparison | result |
|---|---|
| BCG, Aronson's trial (section 17): tuberculosis 4/123 vaccinated, 11/139 not | P(vaccine rate lower) = 0.9498. Choosing the vaccine risks E[max(vaccine - control, 0)] = 0.0006; choosing no vaccine, 0.0465 |
| Salk 1954, placebo-controlled areas: polio 57/200 745 vaccinated, 142/201 229 placebo | P(placebo rate higher) = 1 - 5.7 · 10⁻¹⁰; 42 excess cases per 100 000 without the vaccine |
| British doctors aged 35-44: coronary deaths 2 in 18 790 person-years of non-smokers, 32 in 52 407 of smokers | P(smokers' rate higher) = 0.9989 |

**The Bayesian bootstrap.** `bayesian_bootstrap_mean(x, draws)` gives draws of the mean of x under Rubin's (1981) Bayesian bootstrap. Every draw weighs the observations with Dirichlet(1, ..., 1) weights: the posterior of the mean when the data's distribution is left unknown. `bayesian_bootstrap_weights(n, draws)` gives the weights for any other statistic. The Nile's mean flow before (1871-1898) and after (1899-1970) the drop around the first Aswan dam:

```odin
before := by.bayesian_bootstrap_mean(nile[:28], 20000)
after := by.bayesian_bootstrap_mean(nile[28:], 20000)
// d[i] = before[i] - after[i]
```

The mean dropped by 247.8 (sd 28.6; 95% HDI 190.9 to 303.4), with p_direction 1.0000. None of the draws lies in a ROPE of ±50.

## 20. Your own models: constraints and automatic differentiation

`sample` (section 12) takes any log density over the whole real line, ideally with its gradient. Two tools take the tedious parts off your hands:
- **Constrained parameters:** standard deviations, probabilities, shares that sum to 1, ordered cutpoints and correlation matrices. They are sampled on an unconstrained scale and transformed, with the log Jacobian added, as in Stan.
- **Gradients by the tensor package's automatic differentiation:** write the log density once with tensor operations, and `tensor_backward` gives its exact gradient. This is the same engine that trains the neural networks of the `nn` package.

### Constrained parameters

A `Param_Layout` lists the parameters, each a `Param` with a name, a `Constraint` and a size:

| `Constraint` | Values | Unconstrained values |
|---|---|---|
| `.Real` | y | size |
| `.Positive` | e^y | size |
| `.Lower`, `.Upper` | lower + e^y, upper - e^y | size |
| `.Interval` | lower + (upper - lower) logistic(y) | size |
| `.Simplex` | size shares ≥ 0 summing to 1 (stick-breaking) | size - 1 |
| `.Ordered` | y_0 < y_0 + e^y_1 < ... | size |
| `.Positive_Ordered` | 0 < e^y_0 < e^y_0 + e^y_1 < ... | size |
| `.Cholesky_Corr` | the Cholesky factor L of a size x size correlation matrix (size² values, row-major) | size(size - 1)/2 |
| `.Cholesky_Cov` | a lower-triangular factor with positive diagonal: the Cholesky factor of a covariance matrix | size(size + 1)/2 |

The procedures:
- **`params_constrain(layout, x, values)`:** the values at the sampler's x, returning the log Jacobian that belongs in the log density.
- **`params_gradient(layout, x, dvalues, grad)`:** turns the gradient of your log density by the values into the gradient by x, the Jacobian's own included.
- **`params_unconstrain(layout, values, x)`:** maps values back, for initial values.
- **`params_draws(layout, res)`:** turns the sampler's draws into draws of the values, for `sample_summary`.

With a hand-written density and gradient:

```odin
lj := by.params_constrain(layout, x, values)
lp := my_log_density(values, dvalues)   // fills dvalues = ∂lp/∂values
if grad != nil {by.params_gradient(layout, x, dvalues, grad)}
return lp + lj
```

`lkj_cholesky_log_density(L, d, eta)` is the LKJ prior of a `.Cholesky_Corr` factor, with its normalizing constant.

### Log densities as tensor graphs

A `Tensor_Model` receives the parameters as one row tensor (1 x n) and returns its log density as a 1 x 1 tensor. A `Tensor_Problem` pairs it with the data and, optionally, a layout. Then:
- the model receives the constrained values, from `tensor_constrain`, the same transformations written as tensor operations;
- the log Jacobian is added for it;
- `tensor_log_density` serves as the `Log_Density` of `sample`, `laplace` and `bridge_sampling`.

The graph is built in `context.temp_allocator` for each evaluation, so the chains can run in parallel.

The building blocks:
- **Parameters and data:**
  - `tensor_param(layout, p, name)` picks a parameter's values out of the row.
  - `const_row`, `const_fill` and `const_matrix` make constants, such as data and design matrices.
  - `broadcast(a, n)` repeats a 1 x 1 tensor along a row.
  - `gather(values, index)` looks up entries by index, such as each observation's group effect. It is `tensor_embedding`, a lookup whose gradient is a scatter-add.
- **Arithmetic:** the tensor package's `tensor_add`, `_sub`, `_mul`, `_div`, `_matmul`, `_exp`, `_log`, `_lgamma`, `_softplus` and the rest (the [tensor guide](tensor_guide.md)).
- **Log densities with every constant**, as the `stats` package's, summed over a row of observations with 1 x 1 arguments broadcast:
  - **Continuous:** `lp_normal`, `lp_lognormal`, `lp_student_t`, `lp_cauchy`, `lp_exponential`, `lp_gamma`, `lp_inv_gamma`, `lp_beta`, `lp_weibull`.
  - **Censored observations:** the log tail probabilities `lp_normal_lcdf`, `lp_normal_lccdf`, `lp_lognormal_lccdf`, `lp_weibull_lccdf` and `lp_exponential_lccdf`: log P(Y ≤ y) for left-censored and log P(Y > y) for right-censored values. The normal ones are accurate while |y - μ|/σ stays below about 37.
  - **Counts and categories:** `lp_poisson_log`, `lp_binomial_logit`, `lp_neg_binomial_2_log`, `lp_categorical_logit(k, etas)` (one 1 x n row of logits per category, as `lp_mixture`'s terms) and `lp_ordered_logistic(k, eta, cuts)` (the cumulative logit of the `Ordinal` family).
  - **Multivariate:** `lp_multi_normal_cholesky`, vectorized over the rows of a data matrix, `lp_dirichlet` and `lp_lkj_cholesky`.
  - **Per observation:** every `lp_X` above except the Dirichlet and LKJ densities has `lp_X_pointwise`, which returns the 1 x n row of the observations' terms instead of their sum. `lp_mixture` combines such rows into the log density of a mixture (section 24).

Write the likelihood over whole rows of data: a linear predictor is one `tensor_matmul` of the coefficients with the transposed design matrix, not one operation per observation. A model then has a few dozen graph nodes, whatever the number of observations.

**Enzyme kinetics.** In R's Puromycin data, the reaction rate of an enzyme treated with puromycin was measured twice at each of 6 substrate concentrations, from 0.02 to 1.1 ppm; the rates range from 47 to 207 counts/min². The Michaelis-Menten model, rate = Vm c / (K + c) + N(0, σ²), is nonlinear, and all three parameters are positive:

```odin
model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
    d := (^Data)(data)
    k :: by.const_fill
    vm := by.tensor_param(d.layout^, p, "Vm")
    km := by.tensor_param(d.layout^, p, "K")
    sigma := by.tensor_param(d.layout^, p, "sigma")
    conc := by.const_row(p, d.conc)
    mu := tn.tensor_div(tn.tensor_matmul(vm, conc), tn.tensor_add(by.broadcast(km, len(d.conc)), conc))
    lp := tn.tensor_add(by.lp_normal(vm, k(p, 0), k(p, 500)), by.lp_normal(km, k(p, 0), k(p, 1)))  // half-normal priors
    lp = tn.tensor_add(lp, by.lp_exponential(sigma, k(p, 0.02)))
    return tn.tensor_add(lp, by.lp_normal(by.const_row(p, d.rate), mu, sigma))
}

layout, _ := by.param_layout([]by.Param{{name = "Vm", constraint = .Positive}, {name = "K", constraint = .Positive}, {name = "sigma", constraint = .Positive}})
data := Data{layout = &layout, conc = conc, rate = rate}
prob := by.Tensor_Problem{model = model, data = &data, layout = &layout}
res, _ := by.sample(by.tensor_log_density, &prob, layout.dim, {has_gradient = true})   // 0.17 s
values := by.params_draws(layout, res)
```

| | posterior mean [95%] | `nls` (estimate ± se) |
|---|---|---|
| Vm | 213.9 [197.7, 232.2] | 212.7 ± 6.9 |
| K | 0.067 [0.048, 0.091] | 0.064 ± 0.008 |
| σ | 12.4 [7.9, 20.3] | 10.9 |

What the posterior adds:
- **The curve:** the mean rate is 50.0 [40.9, 59.6] at 0.02 ppm and 201.6 [188.5, 215.3] at 1.1 ppm, straight from the draws.
- **σ:** with 12 points its posterior is skewed, and the mean lies above the least-squares value.
- **The Laplace approximation:** `laplace(by.tensor_log_density, &prob, layout.dim, init, true)` finds the mode on the unconstrained scale, and `params_constrain` maps it back. That mode, σ = 10.3, is the mode of log σ's density, not of σ's.

**Correlations.** Fertility, education and the Catholic share of the 47 Swiss provinces of section 16. The model is a multivariate normal with means μ, scales τ and correlations with an LKJ(2) prior:

```odin
layout, _ := by.param_layout([]by.Param{{name = "mu", size = 3}, {name = "tau", constraint = .Positive, size = 3},
                                        {name = "L", constraint = .Cholesky_Corr, size = 3}})
// in the model: by.lp_lkj_cholesky(L, 3, 2), and the covariance's Cholesky factor
// diag(τ) L as tn.tensor_mul(L, τ repeated along the rows) for
// by.lp_multi_normal_cholesky(y, 3, mu, Lc)
```

| | posterior mean [95%] | sample correlation |
|---|---|---|
| fertility, education | -0.62 [-0.77, -0.42] | -0.66 |
| fertility, Catholic share | 0.42 [0.18, 0.63] | 0.46 |
| education, Catholic share | -0.11 [-0.38, 0.16] | -0.15 |

The LKJ(2) prior pulls the correlations a little toward 0. NUTS needs 0.5 s for the 9 parameters.

### How fast

Per gradient evaluation, and for NUTS with 4 x 1000 draws. The tensor models are written over whole rows:

| | hand-written gradient | tensor graph | central differences |
|---|---|---|---|
| negative binomial GLM of quine (8 parameters, 146 rows), one gradient | 15 µs | 24 µs | 231 µs |
| Pastes, crossed intercepts (44 parameters, 60 rows), one gradient | 2.3 µs | 15 µs | 128 µs |
| NUTS fit of quine | 0.31 s | 0.46 s | 4.4 s |
| NUTS fit of Pastes (target acceptance 0.99) | 1.1 s | 6.7 s | 63 s |

How to choose:
- **A tensor graph** costs a fixed overhead per node and for the backward pass. This dominates for small models, about 1.5 to 6 times a hand-written gradient here. It is still about 9 to 10 times faster than central differences, which need 2 dim evaluations per gradient and give NUTS a less exact one.
- **Hand-written gradients** pay off for models fitted often, such as `bayes_glm`.

## 21. Time series: state space models, change points and volatility

Four kinds of models for series observed over time:
- **Dynamic linear models:** a level that wanders, a slope, a seasonal pattern and regression effects, all estimated together, with forecasts.
- **Change points:** a series that jumps between segments, each with its own mean or rate.
- **Stochastic volatility:** returns whose variance follows its own random process, written as a tensor model (section 20).
- **ARMA and GARCH models:** autoregressive moving-average models of a series and its differences, and GARCH models of returns whose variance responds to past shocks.

### Dynamic linear models

A dynamic linear model, or structural time series, describes each observation as the sum of unobserved components plus noise:

```
y_t = μ_t + γ_t + x_tᵀβ + ε_t                   ε_t ~ N(0, σ_ε²)
μ_{t+1} = μ_t + ν_t + ξ_t                       ξ_t ~ N(0, σ_level²)    the level
ν_{t+1} = ν_t + ζ_t                             ζ_t ~ N(0, σ_slope²)    the slope
γ_{t+1} = -(γ_t + ... + γ_{t-s+2}) + ω_t        ω_t ~ N(0, σ_seasonal²) s seasons summing to about 0
```

A `Dlm_Spec` chooses the components:
- **`trend`:** `.Local_Level` (the default: a random walk), `.Local_Linear_Trend` (level and slope both random walks), `.Smooth_Trend` (only the slope moves, so the trend bends smoothly), `.Random_Walk_Drift` (a constant slope), `.Constant` or `.None`.
- **`seasonal`:** the period s of a dummy seasonal, such as 12 for monthly data; `fixed_seasonal` keeps the pattern constant.
- **`x`, `p`:** regressors, n x p row-major, with constant coefficients β.
- **`priors`:** one `Scale_Prior` (section 17) per standard deviation. The zero value is an exponential prior with mean sd(y).

These are statsmodels' `UnobservedComponents` and R's `StructTS` models. The unknowns are the standard deviations. The level, slope, seasonal effects and β at the first time point get a flat prior, so the likelihood is the exact diffuse likelihood of Durbin and Koopman, which statsmodels also uses. `dlm` samples the log standard deviations by NUTS, with the likelihood's exact gradient. For every posterior draw it then draws all the states, μ_t, γ_t and β, by the simulation smoother. A missing observation is NaN; the model fills it in like any other state.

**The Nile.** The annual flow at Aswan, 1871 to 1970, as a local level, the textbook example of Durbin and Koopman:

```odin
fit, _ := by.dlm(nile, {trend = .Local_Level})   // 0.19 s
defer by.dlm_destroy(&fit)
// fit.summary: σ_ε and σ_level (the order of fit.model.components)
// fit.level: S x 100 draws of μ_t
f := by.dlm_forecast(&fit, 5)                    // S x 5 draws of 1971..1975
```

| | posterior mean [95%] | maximum likelihood (statsmodels) |
|---|---|---|
| σ_ε | 121.8 [96.5, 147.6] | 122.8 |
| σ_level | 44.2 [18.9, 80.7] | 38.5 |

What it shows:
- **The level** falls from 1112 [982, 1243] in 1871 to 999 in 1898 and 942 in 1899, while the first Aswan dam was being built (1898 to 1902). The model has no break in it; the random walk moves fast when the data demand it. The step from 1898 to 1899 is -56 [-167, 22].
- **The forecast** for 1971 is 793 [494, 1086]. Plugging in the maximum likelihood estimates gives 798 ± 281, slightly narrower: the posterior also carries the uncertainty of the two standard deviations.

**Seat belts.** Monthly drivers killed or seriously injured in Great Britain, 1969 to 1984 (R's Seatbelts). The seat belt law came into force in February 1983, and petrol prices affect how much people drive. On the log scale, a local level, a monthly seasonal, and the law and log petrol price as regressors:

```odin
// y: log drivers; x: n x 2 rows {law, log petrol price}
fit, _ := by.dlm(y, {trend = .Local_Level, seasonal = 12, x = x, p = 2})   // 12.6 s
// fit.beta: S x 2 draws of the coefficients; fit.seasonal: S x n draws of γ_t
```

| | posterior mean [95%] |
|---|---|
| σ_ε | 0.062 [0.053, 0.071] |
| σ_level | 0.019 [0.010, 0.030] |
| σ_seasonal | 0.005 [0.000, 0.013] |
| law (log scale) | -0.237 [-0.337, -0.139] |
| log petrol price | -0.279 [-0.484, -0.059] |

What it shows:
- **The law** cut the casualties by 21.1% [13.0%, 28.6%], with posterior probability 1. statsmodels' maximum likelihood estimate is -0.236 ± 0.045.
- **Petrol:** a 10% rise in price reduces the casualties by about 2.6%.
- **December** has 27% more casualties than the average month (γ = 0.237 [0.190, 0.278] in 1984), and the seasonal pattern hardly changes over the 16 years.

**Forecasting airline passengers.** The monthly international airline passengers of 1949 to 1960 (Box and Jenkins), on the log scale, with a local linear trend and a monthly seasonal. This is the basic structural model:

```odin
fit, _ := by.dlm(log_air, {trend = .Local_Linear_Trend, seasonal = 12})   // 16.8 s
f := by.dlm_forecast(&fit, 12)    // log passengers in 1961, S x 12
```

The forecasts, back on the original scale: January 1961 457 [421, 494] thousand, July 650 [549, 769], December 484 [385, 603]. The year's total is 6209 [5412, 7101], against 5714 in 1960. The intervals widen with the horizon because the level, slope and seasonal pattern keep moving. Each draw is a whole path, so sums and other functions of the forecasts have correct intervals too.

**At fixed standard deviations:**
- `dlm_model(y, spec)` builds the model alone.
- `dlm_log_likelihood(&m, sd, grad)` is the exact diffuse log likelihood and its gradient.
- `dlm_smooth(&m, sd)` gives the means and covariances of the states given all the data.
- `dlm_simulate_states(&m, sd, draws)` draws whole paths of the states.
- `dlm_predict(&m, sd, h, x_future)` gives the forecasts' means and variances.

These are the classical (plug-in) results of statsmodels, and `dlm_log_density` is the posterior density for `sample`, `laplace` or `bridge_sampling`.

**How fast.** One evaluation of the likelihood and its gradient costs O(n s²) for s states: 14 µs for the Nile (n = 100, 1 state) and 0.74 ms for Seatbelts (n = 192, 14 states: the level, 11 seasonal effects and 2 coefficients). The transition matrix is sparse, so a step costs O(s²) rather than O(s³). NUTS with 4 x 1000 draws then takes 0.2 s for the Nile and 10 to 20 s for the monthly models, including one draw of all the states per posterior draw.

### Change points

A series cut into segments, each with its own parameter: a mean and variance (`.Normal`), a rate of counts (`.Poisson`) or a probability (`.Bernoulli`). A `Cp_Model` holds the family, its conjugate prior and the `hazard`, the probability that a new segment starts at any step. 1/hazard is the expected length of a segment. Because the priors are conjugate, the evidence of every possible segment is exact, and so is everything below:
- **`bayes_changepoints(y, model)`:** the posterior of the whole segmentation given all the data (Fearnhead 2006):
  - `prob`: the probability that a segment starts at each t;
  - `count`: the distribution of the number of changes;
  - `map_changes`: the most probable segmentation;
  - `mean`, `sd`: the segment parameter at each t;
  - `log_evidence`.
- **`bocpd(y, model)`:** the online detector of Adams and MacKay (2007). After each observation it gives the distribution of the current run length, the number of observations since the last change, using only the data so far. It also gives the one-step forecast. Its evidence equals the offline one.

Both cost O(n²): 1.3 ms for the 100 Nile years.

**The Nile, once more.** Segments with unknown means and variances. The prior: μ near 900, weighted as 0.1 observations; σ² inverse gamma(2, 45000), with prior mean 212²; a change every 100 years on average:

```odin
model := by.Cp_Model{family = .Normal, normal = {mu = 900, kappa = 0.1, alpha = 2, beta = 45000}, hazard = 0.01}
c, _ := by.bayes_changepoints(nile, model)
defer by.bayes_changepoints_destroy(&c)
```

The results:
- **One change, in 1899:** the most probable segmentation has one change, in 1899, with probability 0.74 for that year. 1898 has 0.12, 1897 0.06 and 1900 0.06.
- **The number of changes:** P(exactly one) = 0.87, P(two) = 0.12, P(none) < 0.001.
- **The mean flow** is 1096 ± 30 before and 850 ± 26 after.
- **The hazard:** the evidence for 0.001, 0.01, 0.05 and 0.2 is -641.5, -639.9, -641.6 and -651.8, so 0.01 fits best of these.
- **PELT:** `st.changepoints(nile, {type = .Mean_Var})` (statistics guide) also finds 1899, but adds changes in 1875 and 1877. The two years between are both 1160, a segment with zero variance and an infinite likelihood, hence that guide's `min_segment = 5`. The Bayesian segments have a proper prior on their variance and need no such floor.

Online, `bocpd` sees the change with a delay. In 1899 the probability of a new segment is only 0.034, since one low year could be noise. The one-step forecast drifts down from 1097 to 1016 by 1901. In 1902 the most probable run length drops from 31 to 4, a segment started in 1899, and the forecast jumps to 865.

**Coal mining disasters.** British coal mining disasters per year, 1851 to 1962 (Jarrett 1979), as Poisson counts with a gamma(2, 1) prior on the rates:

```odin
c, _ := by.bayes_changepoints(coal, {family = .Poisson, rate = st.Gamma{2, 1}, hazard = 0.01})
```

The results:
- **The most probable segmentation** has one change, in 1892, the same year as PELT.
- **The change's year is uncertain:** 1887 to 1893 together hold 0.91 of the probability, no single year more than 0.21.
- **The number of changes:** the posterior favours two changes (0.41) over one (0.32), with 2.0 expected.
- **The rate** falls from 3.1 ± 0.3 disasters a year in the 1850s to 0.7 ± 0.3 at the end.

### Stochastic volatility

Daily returns y_t with a log variance h_t that follows an AR(1) process:

```
y_t ~ N(0, exp(h_t / 2)²)      h_t = μ + φ (h_{t-1} - μ) + σ η_t,   η_t ~ N(0, 1)
```

This is not a linear model, so it is written as a tensor model (section 20). The 1859 log variances are parameters too. Sampled directly ("centred"), they mix badly with φ and σ. The non-centred form samples standard normals z_t instead and builds h from them by the AR(1) recursion h̃_t = φ h̃_{t-1} + σ z_t.

That recursion is a linear scan, one call of `tensor_ssm`, the selective scan of the Mamba layers, with one channel and one state. exp(A) = φ needs φ > 0, which daily volatility always has:

```odin
// parameters: mu (.Real), phi (.Interval 0..1), sigma (.Positive), z (.Real, size T)
z0 := tn.tensor_div(tn.tensor_slice_cols(z, 0, 1), tn.tensor_sqrt(tn.tensor_sub(one, tn.tensor_mul(phi, phi))))
x := tn.tensor_mul(by.broadcast(sigma, T), tn.tensor_concat({z0, tn.tensor_slice_cols(z, 1, T - 1)}, 1))
ones := by.const_fill(p, 1, T)
ht := tn.tensor_ssm(x, by.const_fill(p, 0), tn.tensor_log(phi), ones, ones, ones, by.const_fill(p, 0))
h := tn.tensor_add(by.broadcast(mu, T), tn.tensor_reshape(ht, {1, T, 1, 1}))
lp = tn.tensor_add(lp, by.lp_normal(by.const_row(p, y), by.const_fill(p, 0, T), tn.tensor_exp(tn.tensor_scale(h, 0.5))))
// priors: μ ~ N(0, 10²), (φ + 1)/2 ~ Beta(20, 1.5), σ ~ N⁺(0, 1), z ~ N(0, 1)
```

On the DAX's daily log returns of 1991 to 1998 (R's EuStockMarkets, in %, centred), NUTS needs 18 s for the 1862 parameters with 4 x 1000 draws. There were no divergences and the worst R-hat over all parameters is 1.006:

| | posterior mean [95%] |
|---|---|
| μ | -0.24 [-0.50, 0.04] |
| φ | 0.957 [0.928, 0.978] |
| σ | 0.22 [0.17, 0.29] |

The typical daily volatility is exp(μ/2) = 0.89%, about 14% a year. A volatility shock halves in log 0.5 / log 0.957 ≈ 16 trading days. With 500 + 500 iterations, the centred form leaves R-hat at 1.33 for σ, the non-centred one at 1.02.

### ARMA models

`bayes_arma(y, p, q, options)` samples an ARIMA(p, d, q) model of y by NUTS:

x_t − μ = Σ_i φ_i (x_{t−i} − μ) + ε_t + Σ_j θ_j ε_{t−j},  ε_t ~ N(0, σ²),

where x is y differenced `d` times. How it is set up:
- **The likelihood** is exact: a Kalman filter from the stationary distribution, as statsmodels' `ARIMA` and R's `arima(method = "ML")`. Its gradient comes from the filter's derivatives.
- **Stationarity and invertibility:** φ is sampled through its partial autocorrelations r_k = tanh(z_k) (Monahan 1984), which keeps the process stationary, and θ the same way, which keeps it invertible.
- **The priors:** every partial autocorrelation r has (r + 1)/2 ~ beta(a, a), with a = `pacf_shape` (1, uniform on (−1, 1): Jones's reference prior; for an AR(1) this is uniform on the stationary φ). μ ~ N(x̄, (2.5 s_x)²) and σ is exponential with mean s_x, as in `bayes_glm`. `no_mean` fixes μ at 0.
- **The result:** `fit.draws` holds μ, σ, φ and θ, at `mean_index`, `sigma_index`, `ar_index` and `ma_index`. `fit.log_lik` holds the one-step-ahead predictive log densities; they sum to the log likelihood but are not leave-one-out terms.
- **Forecasts:** `bayes_arma_forecast(&fit, h)` draws the next h values on the original scale (S x h). Per posterior draw it draws the filtered state after the last observation, runs the model forward with new shocks and undoes the differencing.

**Lake Huron.** R's LakeHuron: the lake's level in feet, 1875 to 1972. An AR(2) with a mean (0.28 s):

```odin
fit, _ := by.bayes_arma(level, 2, 0)
defer by.bayes_arma_destroy(&fit)
fc := by.bayes_arma_forecast(&fit, 5)     // 4000 x 5 draws of 1973 .. 1977
```

| | posterior mean [95%] | maximum likelihood (statsmodels, R) |
|---|---|---|
| μ | 579.07 [578.19, 580.01] | 579.05 |
| φ_1 | 1.042 [0.838, 1.241] | 1.044 |
| φ_2 | −0.230 [−0.433, −0.024] | −0.249 |
| σ | 0.710 [0.617, 0.819] | 0.692 |
| 1973 | 579.81 [578.47, 581.21] | 579.79 ± 0.69 |
| 1977 | 579.33 [576.57, 582.20] | 579.23 ± 1.27 |

The forecasts start near the last level, 579.96 ft, and fall back toward μ. Their intervals carry the uncertainty about φ and μ too, so they are a little wider than the maximum-likelihood ones.

### GARCH models

`bayes_garch(y, p, q, options)` samples a GARCH(p, q) model of returns y_t = μ + ε_t, ε_t = σ_t z_t:

σ²_t = ω + Σ_i (α_i + γ 1[ε_{t−i} < 0]) ε²_{t−i} + Σ_j β_j σ²_{t−j}.

The options:
- **`gjr`:** adds the leverage term γ (Glosten, Jagannathan and Runkle), which lets falling prices raise the variance more than rising ones.
- **`dist`:** `.Normal` or `.Student_T`, a standardized t with ν > 2 degrees of freedom.
- **`no_mean`:** fixes μ at 0, for returns that are already demeaned.

How it is set up:
- **The likelihood** follows analytics' `garch_fit_spec` (the [analytics guide](analytics_guide.md)): σ²_t starts at the mean of ε² for the first max(p, q) values, and the likelihood is conditional on them. NUTS runs on its analytic gradient.
- **Stationarity:** α, β and γ/2 are sampled together with the slack 1 − persistence as a point of a simplex. So every coefficient is positive and Σα + Σβ + γ/2 < 1.
- **The priors:** the simplex is Dirichlet(a, ..., a), with a = `dirichlet` (1: uniform over the covariance-stationary region). ω is exponential with mean var(y), ν − 2 exponential with mean 100 (as Ardia's bayesGARCH), and μ ~ N(ȳ, (2.5 s_y)²).
- **The volatility:** `bayes_garch_volatility(&fit)` gives the draws of σ_t over the sample (S x n).
- **Forecasts:** `bayes_garch_forecast(&fit, h)` gives the draws of σ_{n+1} .. σ_{n+h} and of the returns, simulated forward per posterior draw. Their quantiles are a value at risk that includes the parameter uncertainty.

**The DAX.** Daily log returns in % of the DAX, 1991 to 1998 (R's EuStockMarkets, 1859 returns). A GARCH(1,1) with Student t errors (8.8 s):

```odin
fit, _ := by.bayes_garch(returns, 1, 1, {dist = .Student_T})
defer by.bayes_garch_destroy(&fit)
sigma, next := by.bayes_garch_forecast(&fit, 10)      // S x 10 each
```

| | posterior mean [95%] | maximum likelihood (analytics) |
|---|---|---|
| ω | 0.027 [0.012, 0.051] | 0.022 |
| α | 0.088 [0.057, 0.125] | 0.079 |
| β | 0.891 [0.844, 0.929] | 0.904 |
| ν | 6.19 [4.70, 8.26] | 6.02 |
| persistence α + β | 0.978 [0.953, 0.997] | 0.983 |

What the fit says:
- **Volatility is persistent:** a shock to the variance halves in about 30 days. The persistence has most of its posterior mass near, but below, 1.
- **The tails are heavy:** ν ≈ 6 puts more mass in the tails than a normal distribution.
- **The next day:** σ is 1.65% [1.50, 1.81]. The 1% quantile of the predictive draws is a return of −3.94%, and −4.28% ten days out, as volatility drifts back to its long-run level.
- **Leverage:** with `gjr = true`, γ = 0.071 [0.015, 0.140], and α falls to 0.061. So falling prices raise the variance more than rising ones.

## 22. Gaussian processes

A Gaussian process (GP) is a prior on a whole function f. Any finite set of values f(x_1), ..., f(x_n) is multivariate normal, and its covariance is given by a kernel k(x_i, x_j). The kernel encodes what the function looks like: smooth or rough, periodic, trending.

With normal noise the computations are exact matrix algebra (Rasmussen and Williams, *Gaussian Processes for Machine Learning*, 2006):
- the marginal likelihood of the kernel's hyperparameters;
- the predictions with their uncertainty.

The hyperparameters can be fitted by type-II maximum likelihood (empirical Bayes) or sampled by NUTS. For many data points, inducing inputs make regression cost O(n M²) instead of O(n³). Binary classification uses the Laplace approximation. For other likelihoods, such as counts, write the GP as a tensor model, or, for a GP of one covariate, use a GLM's approximate GP term ([section 18](#smooth-terms-splines-and-approximate-gps)), which is much faster.

### Kernels and models

A kernel is a sum of `Gp_Term`s. Each term is sd² times a base kernel of the scaled distance r = |x - x'| / ℓ:

| `Gp_Kernel` | k / sd² | Hyperparameters |
|---|---|---|
| `.Squared_Exponential` | exp(-r²/2) | ℓ (one per dimension with `ard`) |
| `.Matern12`, `.Matern32`, `.Matern52` | exp(-r), (1 + √3 r) e^{-√3 r}, (1 + √5 r + 5r²/3) e^{-√5 r} | ℓ (or per dimension) |
| `.Rational_Quadratic` | (1 + r²/(2α))^-α | ℓ, α |
| `.Periodic` | exp(-2 sin²(π d / period) / ℓ²) | ℓ; `period` is fixed |
| `.Linear` | x·x' | none |

A term's other options:
- **`decay`:** multiplies it by a squared exponential with its own length, for a pattern that changes slowly.
- **`dims`:** restricts it to some input columns.

The mean is `Gp_Mean`: `.Zero`, `.Constant`, `.Linear` (in the inputs) or `.Basis` (your own n x m columns). Its coefficients have a flat prior and are integrated out, so the likelihood is the REML likelihood (Rasmussen and Williams section 2.7) and the predictions carry the coefficients' uncertainty.

`gp_model(x, y, d, terms, options, classification)` builds the model; x is n x d, row-major. The hyperparameters live on the log scale, in the order of `gp_param_names(&m)`: "noise", then per term "1.sd", "1.length" (or "1.length.1", ...), "1.alpha", "1.decay". Then:
- **`gp_log_likelihood(&m, th, grad)`:** the exact log marginal likelihood and its gradient (sklearn's `log_marginal_likelihood`).
- **`gp_fit_ml(&m, init)`:** maximizes it (type-II maximum likelihood); `map_ = true` maximizes the posterior instead.
- **`gp_predict(&m, th, xs)`:** the means and variances of f and of new observations at the new inputs, optionally the whole covariance of f.
- **`gp(x, y, d, terms)`:** samples the hyperparameters by NUTS. `gp_predict_draws(&fit, xs)` then draws f jointly at the new inputs, one draw per posterior draw.

The default priors are on the natural scale, set in `Gp_Options.priors`:
- the noise and every sd: exponential, mean sd(y);
- the length scales: inverse gamma(2, range / 10), which keeps them away from 0;
- α: gamma(2, 1).

**Mauna Loa CO₂.** Monthly means 1958 to 2001, with Rasmussen and Williams' kernel (section 5.4.3):
- a long-term trend (squared exponential);
- a yearly cycle that changes slowly (periodic with decay);
- medium-term irregularities (rational quadratic);
- short-term noise (squared exponential plus noise);
- a constant mean.

```odin
terms := []by.Gp_Term{{kernel = .Squared_Exponential}, {kernel = .Periodic, period = 1, decay = true},
                      {kernel = .Rational_Quadratic}, {kernel = .Squared_Exponential}}
m, _ := by.gp_model(year, ppm, 1, terms, {mean = .Constant})
th, loglik, _ := by.gp_fit_ml(&m, init)       // 1.2 s for 521 months and 11 hyperparameters
p, _ := by.gp_predict(&m, th, []f64{2002.04, 2005.04, 2010.04})
```

| | estimate | Rasmussen and Williams |
|---|---|---|
| trend: sd, length | 58.9 ppm, 57.5 years | 66, 67 |
| cycle: sd, periodic length, decay | 2.64 ppm, 1.49, 91.8 years | 2.4, 1.3, 90 |
| irregularities: sd, length, α | 0.54 ppm, 0.97 years, 2.7 | 0.66, 1.2, 0.78 |
| short term: sd, length | 0.19 ppm, 1.5 months | 0.18, 1.6 |
| noise | 0.19 ppm | 0.19 |

The log likelihood is -110.23. These are their data's estimates to within the different span (they used data to 2003). The irregular term trades α against its scale, so those two differ most.

The forecasts are 371.9 ± 0.2 ppm in January 2002, 376.4 ± 0.9 in 2005 and 383.6 ± 1.4 in 2010. The uncertainty grows with the distance from the data, and a forecast can be no better than the assumption that the trend keeps the shape it had.

The kernel matrix is ill conditioned here: the long-term term's sd of 59 ppm stands against noise of 0.19. In double precision any implementation's log likelihood is then good to about 1e-8. A 30-digit computation puts wotan 1.4e-8 from the exact value, and sklearn's dense formulas 1.9e-8.

**Motorcycle crash.** The head acceleration in a simulated motorcycle crash (MASS mcycle), 133 readings over 58 ms. A squared exponential plus noise, with the hyperparameters sampled:

```odin
fit, _ := by.gp(times, accel, 1, []by.Gp_Term{{kernel = .Squared_Exponential}})   // 15.7 s
f := by.gp_predict_draws(&fit, []f64{14, 20, 30, 40, 50})                        // S x 5
```

| | posterior mean [95%] | maximum likelihood |
|---|---|---|
| noise | 22.8 [20.2, 25.8] g | 22.6 |
| sd | 48.0 [28.9, 85.2] g | 45.2 |
| length | 5.05 [3.48, 6.72] ms | 5.24 |

The curve has a dip to -114 [-126, -102] g at 20 ms and a rebound to 31 [17, 45] g at 30 ms. The intervals of f are slightly wider than the plug-in ones from the maximum likelihood estimates: at 50 ms, [-29.1, 12.5] against -7.9 ± 19.6. They include the uncertainty of the hyperparameters. The data's noise is not constant over time, which this model ignores; a GP for the log noise variance would be the next step.

### Classification

With `classification = true`, y holds 0 and 1, P(y = 1) = σ(f), and the posterior of f is approximated by a normal distribution at its mode (Laplace; Rasmussen and Williams, algorithms 3.1, 3.2 and 5.1). The procedures:
- **`gp_classify_log_likelihood`:** the approximate log marginal likelihood and its gradient, which `gp_fit_ml` maximizes.
- **`gp_predict`:** gives `prob`, the probability ∫ σ(f) N(f; mean, var) df, integrated numerically rather than through sklearn's erf approximation.

**Diabetes in Pima women.** MASS's Pima data: 7 standardized predictors (pregnancies, glucose, blood pressure, skin fold, BMI, pedigree, age), 200 women for training and 332 for testing:

| | log likelihood | test accuracy | test log score |
|---|---|---|---|
| GP, one length scale | -102.72 | 0.798 | -0.4411 |
| GP, a length per predictor (ARD) | -99.89 | 0.795 | -0.4429 |
| GP, hyperparameters by NUTS (1 min 52 s) | | 0.795 | -0.4463 |
| logistic regression | | 0.801 | -0.4407 |

What the comparison shows:
- **ARD's lengths:** those of pregnancies, blood pressure and skin fold go to 10⁷ or more, which removes those predictors. Glucose, BMI, pedigree and age remain, with lengths 3 to 7.
- **The fit:** ARD fits the training data better, but on the test women no GP beats logistic regression. The relation is nearly linear on the logit scale, which is what the logistic model assumes.

### Latent GPs in your own models

For other likelihoods, write the GP into a tensor model (section 20). The pieces:
- **`tensor_gp_cov(kernel, dist, n, sd, length, jitter)`:** the covariance matrix from a constant matrix of distances, for the squared exponential and Matérn kernels.
- **`tensor_cholesky`:** the tensor package's Cholesky factor (see the [tensor guide](tensor_guide.md)).

Non-centred, f = μ + L z with z ~ N(0, I) and L Lᵀ = K, so NUTS sees independent normals.

**Coal mining disasters as a log-Gaussian Cox process.** The yearly counts of section 21, with a smoothly varying log rate instead of segments:

```odin
L := tn.tensor_cholesky(by.tensor_gp_cov(.Squared_Exponential, dist, n, sd, length))
f := tn.tensor_add(by.broadcast(mu, n), tn.tensor_transpose(tn.tensor_matmul(L, tn.tensor_transpose(z))))
lp = tn.tensor_add(lp, by.lp_poisson_log(counts, f))
// priors: μ ~ N(0, 2²), sd ~ N⁺(0, 1), length ~ LogNormal(log 20, 1) years, z ~ N(0, I)
```

NUTS with target acceptance 0.95 takes 5 min 14 s for the 115 parameters. There are no divergences, and the worst R-hat is 1.007.

The rate, disasters per year:

| 1851 | 1871 | 1886 | 1891 | 1901 | 1921 | 1962 |
|---|---|---|---|---|---|---|
| 2.87 [1.66, 4.56] | 3.48 [2.58, 4.49] | 2.36 [1.71, 3.17] | 1.73 [1.13, 2.35] | 1.06 [0.64, 1.60] | 0.85 [0.43, 1.29] | 0.53 [0.16, 1.13] |

The rate's length scale is 19 [8, 43] years. The rate falls over about 20 years around 1890, rather than in one step, while the change-point model of section 21 put a step in 1892 (probability 0.21 for that year). Both fit; the data cannot say whether the change was a step or a slope of a decade or two.

A note on the jitter: the squared exponential's K over 112 years is nearly singular. A jitter of 1e-8 on the diagonal keeps it positive definite, but then the log density is good to only about 1e-8, in wotan as in PyTorch (both checked against 40 digits). That is harmless for sampling. A Matérn kernel or a larger jitter is better conditioned.

### Many data points: inducing inputs

An exact GP factors the n x n kernel matrix, which costs O(n³). On the 2225 weekly CO₂ readings, one evaluation of the likelihood and its gradient takes 0.35 s, and the cost grows eightfold with every doubling of n. Sparse GPs summarize f by its values u = f(z_1), ..., f(z_M) at M inducing inputs. The kernel matrix is replaced by Q = K_fu K_uu⁻¹ K_uf, and the cost falls to O(n M²): 57 ms for the weekly CO₂ readings with M = 200.

There are two approximations, set by `Gp_Options.approx`:
- **`.VFE`** (variational free energy; Titsias 2009). Its likelihood is a lower bound on the exact log marginal likelihood:

  log N(y | 0, Q + σ²I) - tr(K - Q) / (2σ²)

  More or better-placed inducing inputs can only raise the bound, so maximizing it moves the hyperparameters and the inducing inputs towards the exact GP. The predictions are those of the fitted distribution of u.
- **`.FITC`** (fully independent training conditional; Snelson and Ghahramani 2006). A model of its own, with covariance Q + diag(K - Q) + σ²I: every point keeps its exact variance. Its likelihood is not a bound and can exceed the exact one. When its inducing inputs are fitted too, it tends to shrink the noise and explain the data through the inducing inputs instead (Bauer, van der Wilk and Rasmussen 2016).

VFE is the safer default. Both give the exact GP when the inducing inputs are all the distinct inputs.

The other options:
- **`inducing`:** your own M x d inducing inputs.
- **`n_inducing`:** without `inducing`, M inducing inputs are chosen by k-means on the inputs scaled by their sds (default M = min(n, 100)). The choice uses a fixed seed, so the model does not depend on the random state. M is at most the number of distinct inputs; at that number they are the distinct inputs themselves.
- **`jitter`:** added to the diagonal of K_uu so that close inducing inputs do not break its Cholesky factor (default 1e-8 var(y)).
- **`optimize_inducing`:** `gp_fit_ml` moves the inducing inputs along with the hyperparameters, and so does the start of `gp`. Their gradient comes from the kernels' derivatives by the inputs.

The procedures are those of the exact GP:
- **`gp_log_likelihood(&m, th, grad, grad_inducing)`:** the bound (VFE) or FITC's likelihood, with the gradients by the hyperparameters and by the inducing inputs (`m.inducing`, M x d).
- **`gp_fit_ml`, `gp_predict`, `gp_predict_draws`:** as for the exact GP.
- **`gp`:** NUTS samples the hyperparameters with the sparse likelihood in place of the exact one. The inducing inputs stay fixed while it samples.

Classification is exact only.

**Motorcycle crash.** The squared exponential model of mcycle (133 readings), fitted by type-II maximum likelihood with M k-means inducing inputs, fixed or optimized. The table shows the sparse objective at its maximum, with the exact log likelihood at the same hyperparameters in brackets:

| M | VFE, fixed | VFE, optimized | FITC, fixed | FITC, optimized |
|---|---|---|---|---|
| 10 | -622.84 (-621.45) | -621.67 (-621.25) | -621.78 (-621.16) | -581.74 (-254651) |
| 15 | -621.15 (-621.137) | -621.140 (-621.1366) | -621.12 (-621.137) | -611.76 (-630.27) |
| 20 | -621.1367 (-621.1366) | -621.1366 (-621.1366) | -621.1365 (-621.1366) | -611.77 (-630.27) |
| 30 | -621.1366 (-621.1366) | -621.1366 (-621.1366) | -621.1366 (-621.1366) | -611.89 (-631.09) |

The exact maximum is -621.1366. What the table shows:
- **VFE:** the bound stays below the exact likelihood and closes on it. With 20 inducing inputs it reaches the exact maximum to four decimals.
- **FITC with fixed inducing inputs:** close to the exact GP as well.
- **FITC with optimized inducing inputs:** it "beats" the exact likelihood by shrinking the noise from 22.6 g to 17.6 g, or to 0.34 g with M = 10. These are poor hyperparameters for the exact GP.

A fit takes 3 to 8 ms with fixed inducing inputs, and 25 ms to 1.2 s when they move too.

NUTS on the VFE model with 20 optimized inducing inputs (`gp(times, accel, 1, terms, {approx = .VFE, n_inducing = 20, optimize_inducing = true})`) takes 5.1 s. The exact model takes 15.7 s:

| | VFE, M = 20 | exact | FITC, M = 20 |
|---|---|---|---|
| noise | 22.7 [20.1, 25.7] g | 22.8 [20.2, 25.8] | 17.8 [15.3, 20.6] |
| sd | 48.0 [29.4, 81.1] g | 48.0 [28.9, 85.2] | 54.4 [37.0, 82.4] |
| length | 5.04 [3.49, 6.66] ms | 5.05 [3.48, 6.72] | 5.59 [4.40, 6.74] |
| f at 20 ms | -114.3 g | -114.0 | -116.5 |
| f at 30 ms | 30.6 g | 31 | 19.6 |

VFE's posterior is the exact one to within the Monte Carlo error. FITC's is not: its smaller noise moves the curve, here most at the rebound at 30 ms.

**Weekly CO₂.** The 2225 weekly Mauna Loa readings, 1958 to 2001 (statsmodels' `co2` data, missing weeks dropped), with Rasmussen and Williams' kernel and a constant mean. Type-II maximum likelihood from the monthly estimates above, with M k-means inducing inputs held fixed:

```odin
m, _ := by.gp_model(year, ppm, 1, terms, {mean = .Constant, approx = .VFE, n_inducing = 400})
th, bound, _ := by.gp_fit_ml(&m, init)      // 28 s
```

| | objective | exact log likelihood at its estimates | time | forecast 2002 | 2005 | 2010 |
|---|---|---|---|---|---|---|
| VFE, M = 100 | -1044.33 | -1033.61 | 1.9 s | 372.05 ± 0.19 | 376.85 ± 0.89 | 384.67 ± 1.56 |
| VFE, M = 200 | -980.91 | -973.59 | 5.7 s | 372.02 ± 0.21 | 376.36 ± 0.86 | 383.62 ± 1.37 |
| VFE, M = 400 | -945.53 | -938.97 | 28.0 s | 372.08 ± 0.22 | 376.52 ± 0.88 | 383.87 ± 1.44 |
| FITC, M = 100 | -1022.27 | -1014.53 | 3.6 s | 372.11 ± 0.26 | 376.90 ± 0.93 | 384.80 ± 1.59 |
| FITC, M = 200 | -969.10 | -955.89 | 8.1 s | 371.97 ± 0.25 | 376.41 ± 0.88 | 383.72 ± 1.43 |
| FITC, M = 400 | -929.68 | -907.10 | 21.7 s | 372.06 ± 0.28 | 376.83 ± 0.90 | 384.62 ± 1.63 |
| exact | -878.69 | -878.69 | 49 s | 372.07 ± 0.40 | 376.69 ± 0.84 | 384.29 ± 1.43 |

(± is the sd of f.) What the table shows:
- **The forecasts:** every model agrees within half a ppm, well inside the uncertainty. The long-term trend and the yearly cycle are smooth, and a few hundred inducing inputs capture them.
- **The likelihood:** the sparse fits fall short of the exact maximum, by 50 to 170. The exact fit explains the week-to-week scatter by a short-term term with a length of 4 days (0.012 years) and almost no noise. Inducing inputs 40 to 160 days apart cannot carry a term that short, so the sparse fits put that scatter into the noise (0.30 to 0.36 ppm).
- **The cost:** the exact fit took 49 s, 2 to 26 times as long as the sparse ones. That ratio grows with n³ / (n M²).

A sparse GP describes structure on the scale of the spacing of its inducing inputs or longer. Shorter structure becomes noise.

### How fast

One evaluation of the likelihood and its gradient costs O(n³) for the Cholesky factor and the inverse, plus O(n²) per hyperparameter:

| | likelihood | with gradient |
|---|---|---|
| mcycle, n = 133, 3 hyperparameters | 0.31 ms | 1.05 ms |
| Pima classification (Laplace), n = 200, 2 hyperparameters | 4.2 ms | 8.2 ms |

NUTS needs tens of thousands of evaluations: 16 s for mcycle and under 2 minutes for the Pima classifier. Type-II maximum likelihood needs a few hundred, about 1 s for the 521 CO₂ months.

For thousands of points, exact GPs become slow: the cost grows with n³. From 256 points on, the exact likelihood's Cholesky factor and inverse (the [linalg guide](linalg_guide.md), section 12) and its gradient's sum over pairs run on the threads. A sparse model costs O(n M²), and its work is spread over the threads too. In both cases the results do not depend on the number of threads. On the 2225 weekly CO₂ readings with Rasmussen and Williams' kernel (11 hyperparameters):

| | likelihood | with gradient |
|---|---|---|
| exact | 106 ms | 349 ms |
| VFE, M = 50 | 4.4 ms | 10.2 ms |
| VFE, M = 100 | 8.5 ms | 24.8 ms |
| VFE, M = 200 | 17.6 ms | 57.3 ms |

Within NUTS, each chain's evaluations run on its share of the threads (section 12). With M close to n a sparse model is slower than the exact one.

## 23. Variational inference

MCMC (section 12) draws from the posterior itself and becomes exact with enough draws. Variational inference fits an approximation instead: the normal distribution q on the unconstrained scale that comes closest to the posterior. Closest means the largest evidence lower bound,

  ELBO(q) = E_q[log p(θ)] - E_q[log q(θ)],

which is the log evidence minus the Kullback-Leibler divergence from q to the posterior. It is an optimization, not a simulation, and so it is often much faster than NUTS. The price is that the answer is only as good as a normal distribution can be. Use it for a first look at a model, for models too slow to sample, or for starting values. Then check it, and confirm the final results with NUTS where you can.

`variational` takes the same log density as `sample`:

```odin
res, ok := by.variational(eight_schools, &schools, 10, {method = .Fullrank, has_gradient = true})
defer by.vi_destroy(&res)
// res.mean, res.cov: the normal; res.draws: 1000 draws as a Sample_Result with one chain
// res.k_hat: the diagnostic, below
```

### The methods

| `method` | How it works |
|---|---|
| `.Pathfinder` (default) | Zhang, Carpenter, Gelman and Vehtari (2022), as in Stan. Details below the table. |
| `.Meanfield` | ADVI (Kucukelbir et al. 2017) with independent normals: a mean and a standard deviation per coordinate. |
| `.Fullrank` | ADVI with a full covariance, through its Cholesky factor: d(d+3)/2 parameters. |

**Pathfinder:**
- **The path:** L-BFGS runs from a random start towards the mode.
- **A normal at each iterate:** the inverse Hessian estimate from the last `history` steps (5), with a diagonal updated as Gilbert and Lemaréchal's, gives a normal there. Its ELBO is estimated from `elbo_draws` draws (25).
- **The best normal:** the one with the highest ELBO; it draws `path_draws` points (1000).
- **Several paths:** `paths` (4) run in parallel from different starts. Their pooled draws are resampled by Pareto-smoothed importance weights (section 13) down to `draws` (1000); with `no_resample` all the pooled draws are returned.

**ADVI.** ADVI maximizes the ELBO directly, in one of two ways:
- **Deterministic (default):** the expectation is an average over a fixed set of standard normal draws, `fixed_draws` of them (30 for mean-field, 200 for full-rank). L-BFGS maximizes that average exactly (Giordano, Ingram and Broderick 2024). The result is reproducible and has a clear convergence test.
  - **The convergence test:** `converged` says that moving any parameter by one standard deviation of the approximation changes the ELBO by less than `tol_grad` (1e-3), to first order.
  - **The cost of fixed draws:** they add a Monte Carlo error to the fit of about 1/√`fixed_draws` posterior standard deviations. You can also pass your own draws, `base_draws`.
- **Stochastic (`stochastic = true`):** Stan's algorithm.
  - **The steps:** stochastic gradient ascent, with `grad_samples` draws per gradient (1) and an adaptive step size whose scale `eta` is tried at 100, 10, 1, 0.1 and 0.01 for `adapt_iterations` (50) each.
  - **When it stops:** when the mean or median relative change of the ELBO, estimated from `elbo_samples` draws (100) every `eval_elbo` iterations (100), falls below `tol_rel_obj` (0.01), or after `iterations` (10,000).

  Its estimates keep the noise of the last steps. The relative test depends on the constants left out of the log density: near an ELBO of zero it rarely stops early.

Mean-field ADVI ignores correlations, so it understates the variance of correlated parameters. Full-rank ADVI captures them, but costs more per step.

The building blocks of Pathfinder are public: `lbfgs_normal` forms the normal from an iterate, its gradient and the history; `lbfgs_diagonal_update` is the update of the diagonal; and `lbfgs_minimize` (package `optimize`) reports every iterate to an `iterate` callback.

### The diagnostic: Pareto k̂

`k_hat` is the shape estimated by Pareto-smoothed importance sampling (section 13) of log p(θ) - log q(θ) over the draws (Yao, Vehtari, Simpson and Gelman 2018):
- **Below 0.5:** the approximation is close, and its means and variances can be used.
- **0.5 to 0.7:** usable for means; importance weighting by `psis` can correct it.
- **Above 0.7:** the approximation is far from the posterior. Do not use it for inference.

k̂ only sees where q puts its draws. A posterior with mass where q has none can still give a small k̂, so it can miss a failure, as the eight schools below show.

### In the models

**Starting MCMC from Pathfinder.** Pathfinder's paths start uniform in (-`init_radius`, `init_radius`), or at `inits`, one row per path. Its draws in turn make good starts for MCMC, near the posterior's bulk and spread over it:

```odin
vi, _ := by.variational(f, data, dim, {has_gradient = true})
defer by.vi_destroy(&vi)
inits := make([]f64, 4 * dim)
for c in 0 ..< 4 {copy(inits[c * dim:], vi.draws.samples[c * 250 * dim:][:dim])}
res, _ := by.sample(f, data, dim, {has_gradient = true, inits = inits})
```

`Sampler.Variational` makes `sample` call `variational`, with the method and its settings in `Sample_Options.vi`. It returns the draws as one chain of chains × draws (4000 by default). So every model that takes `Sample_Options` can use it: `bayes_glm`, `gp`, `dlm` and tensor models:

```odin
fit, ok := by.bayes_glm(x, y, 7, .Binomial, {sample = {sampler = .Variational}})                              // Pathfinder
fit2, ok2 := by.bayes_glm(x, y, 7, .Binomial, {sample = {sampler = .Variational, vi = {method = .Fullrank}}})
```

The draws are independent, so R-hat and effective sample sizes say nothing about them. Pathfinder's resampling repeats draws.

### Pima diabetes: logistic regression

The diabetes data of MASS's `Pima.tr` (200 women, seven predictors on their own scales), with `bayes_glm`'s default priors. Three coefficients, posterior mean and (sd), with the time of the whole `bayes_glm` call and the k̂ of the same approximation from `variational`:

| | glucose | BMI | pedigree | time | k̂ |
|---|---|---|---|---|---|
| NUTS, 4 x 1000 | 0.0337 (0.0072) | 0.086 (0.042) | 1.90 (0.68) | 331 ms | |
| Pathfinder | 0.0340 (0.0072) | 0.085 (0.044) | 1.92 (0.67) | 120 ms | 0.51 |
| mean-field ADVI | 0.0336 (0.0054) | 0.081 (0.035) | 1.94 (0.62) | 227 ms | 0.73 |
| full-rank ADVI | 0.0348 (0.0071) | 0.086 (0.044) | 1.86 (0.72) | 1.96 s | 0.31 |
| mean-field ADVI, stochastic | 0.0388 (0.0075) | 0.085 (0.034) | 1.94 (0.68) | 191 ms | |

What the table shows:
- **Pathfinder and full-rank ADVI:** they match NUTS to well within a posterior standard deviation.
- **Mean-field ADVI:** it understates the standard deviations by up to a quarter, because the coefficients are correlated. k̂ (0.73) warns.
- **Stochastic ADVI:** off by up to 0.7 sd (glucose 0.039 against 0.034), from the noise of its last steps.

Full-rank ADVI is the slowest here. The coefficients' scales differ by a factor of 250, which makes its optimization ill conditioned; standardized predictors help.

### Eight schools: when it fails

The eight schools of section 12, non-centred and centred. The exact posterior means are μ 4.40 and τ 3.60:

| | non-centred: k̂ | μ | τ | centred: k̂ | μ | τ |
|---|---|---|---|---|---|---|
| Pathfinder | 0.79 | 2.02 | 6.16 | 1.13 | 0.13 | 0.54 |
| mean-field ADVI | 0.33 | 4.37 | 3.17 | 0.60 | 4.61 | 5.72 |
| full-rank ADVI | 0.15 | 4.47 | 3.01 | 0.92 | 4.80 | 4.06 |

**Pathfinder fails on both forms:**
- **Non-centred:** the joint mode of the non-centred posterior lies at τ ≈ 29, far from its bulk. The normal of the Laplace approximation there has an ELBO of -23, so the normals near the end of each path are poor.
- **Centred:** the funnel has no mode at all, so L-BFGS runs to its iteration limit (`converged` is false).

k̂ flags both.

**ADVI:**
- **Non-centred:** both versions find μ, and τ to within its large uncertainty. A normal on log τ cannot follow τ's skewed posterior.
- **Centred:** mean-field ADVI puts τ at 5.72, far too high, yet its k̂ of 0.60 looks acceptable. Its draws miss the neck of the funnel, and k̂ cannot see what the draws miss.

Reparametrize as you would for NUTS, and check against NUTS when the model is new.

### Coal mining disasters: a large latent model

The log-Gaussian Cox process of section 22 has 115 parameters, and NUTS takes 5 min 14 s. The rate in disasters per year, posterior mean [95% interval]:

| | time | k̂ | length scale | 1871 | 1891 | 1921 | 1962 |
|---|---|---|---|---|---|---|---|
| NUTS | 5 min 14 s | | 19 [8, 43] | 3.48 [2.58, 4.49] | 1.73 [1.13, 2.35] | 0.85 [0.43, 1.29] | 0.53 [0.16, 1.13] |
| full-rank ADVI | 27 s | 5.9 | 18 [12, 25] | 3.56 [2.56, 4.95] | 1.76 [1.07, 2.67] | 0.94 [0.46, 1.70] | 0.78 [0.09, 2.79] |
| mean-field ADVI | 1.9 s | 1.6 | 26 [20, 34] | 2.92 [1.93, 4.31] | 1.74 [0.84, 2.95] | 0.97 [0.44, 1.77] | 0.93 [0.37, 1.81] |
| Pathfinder (means only: its intervals collapse) | 5.8 s | 3.0 | 33 | 2.54 | 2.09 | 1.51 | 1.36 |

**Full-rank ADVI:** it recovers the rate curve in a twelfth of NUTS's time. Its length scale's interval is too narrow.

**Mean-field ADVI:** it smooths the curve too much.

**Pathfinder:** it collapses onto a nearly degenerate normal near the joint mode, where the latent field's scale shrinks.

**k̂:** above 0.7 for all three. In 115 dimensions a normal is far from the posterior in the tails, even when the summaries look close. Full-rank ADVI is good for a quick first picture, or for starting NUTS, but not as the final answer.

## 24. Mixture models

A mixture model says that every observation comes from one of K groups, its component, without saying which:

  p(x) = Σ_k w_k N(x | μ_k, Σ_k).

The weights w_k are the shares of the components. Mixtures find subpopulations (two kinds of geyser eruption, groups of galaxies). They cluster data with honest uncertainty about which observation belongs where. And they describe densities of any shape. The package has two tools:
- **`bayes_mixture`:** mixtures of multivariate normals with conjugate priors, sampled by Gibbs sampling. The number of components is fixed (a finite mixture) or left open (a Dirichlet process).
- **`lp_mixture`:** the log density of a mixture of any components, for your own tensor models and NUTS (section 20).

For maximum-likelihood fits by EM, see `gmm_fit` in the [ML guide](ml_guide.md#gaussian-mixtures).

### The model and the sampler

Every component is a multivariate normal with its own mean and full covariance matrix. Its prior is the conjugate normal-inverse-Wishart distribution of section 7:

  Σ_k ~ Inverse-Wishart(ν, Ψ),   μ_k | Σ_k ~ N(m, Σ_k / κ).

The weights depend on the kind of mixture:
- **A finite mixture (`kind = .Finite`, the default):** K = `components`, with weights ~ Dirichlet(α, ..., α).
- **A Dirichlet process (`.Dirichlet_Process`):** there is no fixed number of components. Each observation joins an existing cluster with probability proportional to the cluster's size, or starts a new one with probability proportional to the concentration α (the Chinese restaurant process). A priori, n observations then form about α log(1 + n/α) clusters. With `alpha_shape` and `alpha_rate`, α gets a Gamma(shape, rate) prior and is sampled too (Escobar and West 1995).

The fields of `Mixture_Prior` left at zero take mclust's default prior (Fraley and Raftery 2007), scaled to the data:
- m = the data mean, κ = 0.01, ν = p + 2;
- Ψ = cov(x) / K^(2/p), where K is the number of components, or for the Dirichlet process the prior expected number of clusters;
- α = 1.

The prior on the means is vague, but the one on the covariances is not: Ψ sets the size of a typical component, and so how many components the data seem to need.

The sampler is collapsed Gibbs sampling (Neal 2000, algorithm 3). Every sweep reassigns each observation given all the others, with the component parameters integrated out. It then draws the weights, means and covariances given the assignments. The chains start from a sequential assignment in random order and run in parallel, seeded as in `sample` (section 12).

```odin
res, ok := by.bayes_mixture(x, 2, {components = 2})   // x: n rows of 2 values, row-major
defer by.mixture_destroy(&res)
```

The result has S = chains × draws draws. The components of draw s are `offsets[s] ..< offsets[s+1]`:
- **`weights`, `means`, `covariances`:** the components' parameters, draw after draw.
- **`log_lik` (S x n) and `log_likelihood` (S):** log p(x_i | draw), for `loo`, `waic` and R-hat.
- **`occupied` (S):** the number of components with at least one observation. **`alpha` (S):** the concentration.
- **`rest_weight` (S):** for the Dirichlet process, the weight of all clusters not occupied yet. Their density is the prior predictive.
- **`co_clustering` (n x n, when `co_clustering = true`):** the posterior probability that two observations share a component.

### Label switching

Swapping the labels of two components does not change the likelihood, so the posterior has K! identical modes. A chain may move between them, and different chains may settle in different ones. Averaging "component 1" over the draws then mixes different components. There are three ways out:
- **Summaries that ignore labels:**
  - the density, from `mixture_density` (mean and band) or `mixture_density_draws` (every draw);
  - the number of occupied components;
  - co-clustering probabilities;
  - `log_lik` and LOO.
- **Relabeling:** `mixture_relabel` permutes the components of every draw of a finite mixture by Stephens' (2000) algorithm. For each draw, it finds the permutation whose classification probabilities are closest to the average ones, and repeats until no permutation changes. Each draw's permutation solves an assignment problem with `optimize.linear_sum_assignment`. Afterwards, `mixture_classify` gives every observation's probability of belonging to each component.
- **An ordering constraint** in your own model, as below.

### Old Faithful: two kinds of eruption

Old Faithful's 272 eruptions (R's `faithful`): the length of each and the waiting time before it, in minutes. A finite mixture of two components:

```odin
res, ok := by.bayes_mixture(faithful, 2, {components = 2})
defer by.mixture_destroy(&res)
passes, _ := by.mixture_relabel(&res)
probs, _ := by.mixture_classify(&res)   // n x 2
defer delete(probs)
```

Posterior mean [95% interval], next to EM's estimates (`gmm_fit`):

| | long eruptions | EM | short eruptions | EM |
|---|---|---|---|---|
| weight | 0.644 [0.585, 0.701] | 0.644 | 0.356 [0.299, 0.415] | 0.356 |
| length (min) | 4.29 [4.23, 4.35] | 4.29 | 2.04 [1.98, 2.09] | 2.04 |
| waiting time (min) | 80.0 [79.1, 80.9] | 80.0 | 54.5 [53.3, 55.6] | 54.5 |
| sd of the length | 0.42 [0.37, 0.46] | 0.41 | 0.27 [0.24, 0.32] | 0.26 |
| sd of the waiting time | 6.0 [5.4, 6.7] | 6.0 | 5.8 [5.1, 6.8] | 5.8 |
| correlation | 0.39 [0.26, 0.51] | 0.38 | 0.31 [0.13, 0.48] | 0.29 |

The run took 0.32 s for 4 chains of 2000 sweeps, and relabeling 2 passes. The R-hat of the log-likelihood is 1.000. The groups are well separated, so the posterior means lie close to EM's estimates; the Bayesian fit adds the intervals. The most uncertain eruption, 2.9 minutes after a wait of 63 minutes, is a long one with probability 0.22. PSIS-LOO gives elpd -1141.6 (se 17.1) with p_loo 11.2, the model's 11 parameters.

### How many components? Galaxies

The velocities of 82 galaxies in the Corona Borealis region (Roeder 1990; MASS's `galaxies`), in 1000 km/s. Clusters of galaxies at different distances appear as groups of velocities. How many groups are there? A Dirichlet process lets the data decide. Here α ~ Gamma(2, 4), as in Escobar and West's (1995) analysis of these data:

```odin
o := by.Mixture_Options {
    kind          = .Dirichlet_Process,
    prior         = {alpha_shape = 2, alpha_rate = 4},
    co_clustering = true,
}
res, ok := by.bayes_mixture(velocities, 1, o)
defer by.mixture_destroy(&res)
dens, _ := by.mixture_density(&res, []f64{9.5, 16, 19.5, 21, 23, 26, 33})  // mean, 90% band
defer by.mixture_density_destroy(&dens)
```

The run took 0.16 s. The number of occupied clusters:

| clusters | ≤ 4 | 5 | 6 | 7 | 8 | 9 | ≥ 10 |
|---|---|---|---|---|---|---|---|
| posterior probability | 0.075 | 0.151 | 0.238 | 0.242 | 0.147 | 0.082 | 0.064 |

α's posterior mean is 0.97 [0.32, 1.95]. The posterior predictive density, mean [90% band]:

| velocity | 9.5 | 16 | 19.5 | 21 | 23 | 26 | 33 |
|---|---|---|---|---|---|---|---|
| density | 0.043 [0.018, 0.080] | 0.009 [0.002, 0.026] | 0.193 [0.117, 0.270] | 0.111 [0.062, 0.166] | 0.124 [0.086, 0.172] | 0.019 [0.006, 0.036] | 0.012 [0.003, 0.027] |

**Which galaxies belong together?** Turn the co-clustering probabilities into dissimilarities and cluster them with `stats.hclust` (see the [statistics guide](stats_guide.md)):

```odin
n := res.n
d := make([]f64, n * (n - 1) / 2)   // 1 - P(same cluster), in hclust's order
k := 0
for i in 0 ..< n {for j in i + 1 ..< n {d[k] = 1 - res.co_clustering[i * n + j]; k += 1}}
tree, _ := st.hclust(d, .Average)
groups, _ := st.cutree(&tree, 3)
```

Three groups stand out: 7 slow galaxies (9.2 to 10.4), 72 in the middle (16.1 to 27.0) and 3 fast ones (32.1 to 34.3). The two slowest share a cluster with probability 0.96. Finer cuts split off two galaxies at 16.1 to 16.2, and then divide the middle group near 21. The six or seven clusters of the posterior come mostly from the broad middle group, which several normals describe better than one. Read the number of clusters as a description of the density's shape, not as a count of physical groups: it depends on α and Ψ.

The count of small clusters changes slowly from sweep to sweep. Its R-hat is 1.02, and its bulk effective sample size 160 of 4000 draws, so run more draws for final numbers.

**Finite mixtures by LOO.** PSIS-LOO of finite mixtures with 2 to 6 components, against the Dirichlet process (elpd -209.0, se 9.4, p_loo 11.0):

| components | elpd_loo (se) | difference to the DP (se) | p_loo | R-hat of the log-likelihood |
|---|---|---|---|---|
| 2 | -232.8 (12.9) | -23.8 (7.4) | 16.6 | 1.18 |
| 3 | -218.2 (9.6) | -9.2 (2.9) | 13.8 | 1.43 |
| 4 | -208.7 (9.5) | 0.4 (1.7) | 9.1 | 1.00 |
| 5 | -208.8 (9.5) | 0.3 (1.0) | 12.0 | 1.02 |
| 6 | -209.0 (9.4) | 0.0 (1.2) | 13.6 | 1.00 |

Two or three components are clearly too few. From four on, the predictions are as good as the Dirichlet process's. With too few components, the chains also disagree (R-hat 1.18 and 1.43): several ways of merging the groups fit about equally badly, and each chain settles in one of them. Check the R-hat of `log_likelihood` before you trust a finite mixture.

### Mixtures in your own models: `lp_mixture`

`lp_mixture(log_weights, terms)` is the log density Σ_i log Σ_k w_k p_k(y_i) for any components:
- **`log_weights`:** a 1 x K row, such as the log of a `Simplex` parameter.
- **`terms[k]`:** a 1 x n row with each observation's log density under component k, from an `lp_X_pointwise` (section 20).

The sum over components is a log-sum-exp per observation (the tensor package's `tensor_logsumexp_dim1`), exact and with a GPU kernel. An `Ordered` parameter for the means removes label switching. The Old Faithful waiting times with two components and the prior of `bayes_mixture`:

```odin
Mix :: struct {
    y:               []f64,
    m0, kappa, a, b: f64,   // from res.prior of bayes_mixture: m, κ, ν/2, Ψ/2
}

mix_model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
    d := (^Mix)(data)
    k :: by.const_fill
    w := tn.tensor_slice_cols(p, 0, 2)
    terms: [2]^tn.Tensor
    lp := k(p, 0)
    for j in 0 ..< 2 {
        mu := tn.tensor_slice_cols(p, 2 + j, 1)
        s2 := tn.tensor_slice_cols(p, 4 + j, 1)
        sd := tn.tensor_sqrt(s2)
        // μ | σ² ~ N(m0, σ² / κ), σ² ~ Inverse-Gamma(a, b)
        lp = tn.tensor_add(lp, by.lp_normal(mu, k(p, d.m0), tn.tensor_scale(sd, 1 / math.sqrt(d.kappa))))
        lp = tn.tensor_add(lp, tn.tensor_scale(tn.tensor_log(s2), -(d.a + 1)))
        lp = tn.tensor_sub(lp, tn.tensor_scale(tn.tensor_div(k(p, 1), s2), d.b))
        terms[j] = by.lp_normal_pointwise(by.const_row(p, d.y), mu, sd)
    }
    return tn.tensor_add(lp, by.lp_mixture(tn.tensor_log(w), terms[:]))
}

layout, _ := by.param_layout([]by.Param {
    {name = "w", constraint = .Simplex, size = 2},
    {name = "mu", constraint = .Ordered, size = 2},
    {name = "s2", constraint = .Positive, size = 2},
})
defer by.param_layout_destroy(&layout)
prob := by.Tensor_Problem{mix_model, &data, &layout}
// start near the two groups: w, μ_1, log(μ_2 - μ_1), log σ_1², log σ_2²
init := []f64{0, 55, math.ln(f64(25)), math.ln(f64(30)), math.ln(f64(30))}
res, ok := by.sample(by.tensor_log_density, &prob, layout.dim, {has_gradient = true, init = init})
```

| | weight of the short waits | mean waits | time |
|---|---|---|---|
| NUTS with `lp_mixture` | 0.361 | 54.60, 80.07 | 1.43 s |
| `bayes_mixture` | 0.362 | 54.60, 80.07 | 0.22 s |

There were no divergences, and both agree with importance sampling of the exact posterior (section 25). The starting point matters: from random starts a chain can put both means in one group, a poor local mode. Use `lp_mixture` where `bayes_mixture` does not reach:
- components that are not normal (Poisson counts with `lp_poisson_log_pointwise`, heavy tails with `lp_student_t_pointwise`);
- regressions with coefficients per component;
- mixtures inside larger models.

**What it costs.** A sweep of `bayes_mixture` costs O(n K p²), plus O(p³) whenever an observation moves. Thousands of observations in a few dimensions take seconds. The components always have full covariance matrices.

## 25. Accuracy and validation

Every part of the package was checked against an independent reference: closed forms, high-precision arithmetic (mpmath), established packages (R, Stan, ArviZ, scipy, statsmodels) or the exact posterior computed another way. The subsections follow the order of the guide, and each block names the test in `tests/` that keeps its checks.

### Conjugate models and intervals

The conjugate models were compared with mpmath at 40 digits, using their closed forms (Murphy's "Conjugate Bayesian analysis of the Gaussian distribution", Gelman et al.'s *Bayesian Data Analysis*). The data were the series of this guide.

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

### MCMC diagnostics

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

### MCMC sampling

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

**Starting points:** `inits` with identical rows give exactly the draws of `init` for NUTS, Metropolis and the slice sampler. Each chain's and each Pathfinder path's first evaluation is its own row. Jittered and random starts stay in their boxes. `bayes_inits_test` checks these, the two-mode example of section 12 and `ok = false` for invalid input.

**The dense metric, ECDF bands and plots:**
- **The dense metric, exactly:** NUTS with a dense metric Σ = L Lᵀ on a posterior f is the same algorithm as NUTS with the identity metric on x ↦ f(L x), mapped back by L. On the raw UScrime regression of section 12, with a fixed Σ and the same seed, both give the same 4000 draws within 7e-15 posterior standard deviations, with the same trees. A diagonal metric v and the target x ↦ f(√v x) agree within 1e-16. With the step size adapted as well, the dense run agrees within 2.6e-8.
- **Against the exact posterior:** on the same regression, a 40-digit mpmath reference (multivariate t for β, inverse gamma for σ²). Over 8 seeds of 16,000 draws, the largest of the 34 deviations of means and standard deviations is 1.7 to 3.0 Monte Carlo standard errors, as expected of the largest of 34 standard normal deviations.
- **`ecdf_band`:** 8 cases, n from 10 to 4000, levels 0.9 to 0.99, a uniform grid and a normal reference with ties. These were checked three ways:
  - every band is the binomial interval at its level, checked in 30-digit arithmetic;
  - ArviZ's recursion gives the same coverage on its counts within 3e-11;
  - every lower level gives a band whose coverage falls short of the target.

  20,000 simulated uniform samples per case stay inside the band as often as the coverage says, within 1.9 standard errors. ArviZ 0.20's own `ecdf_confidence_band` computes its coverage on counts truncated from `lower * n`, which moves some of them by one and the coverage by up to 4e-4. Its optimizer can also settle on a band just short of the target (0.9495 for 0.95 at n = 10).

`bayes_metric_plots_test` checks these, that the plots of section 19's table write their files, and `ok = false` for invalid input.

**Sequential Monte Carlo:** the tolerances are statistical, z = (estimate - exact) / standard error with the standard error from the spread of 8 runs:
- **Swiss fertility** as a normal-inverse-gamma conjugate regression (7 parameters): the log evidence is within 0.5 standard errors of the closed form, with both kernels, and the posterior means of the coefficients and of log σ² within 1.9.
- **The eight schools** (10 parameters): the log evidence is within 1.3 standard errors of quadrature over τ (30-digit mpmath).
- **Two separated modes** with masses 0.3 and 0.7: each mode's share is within 0.6 standard errors, the evidence within 0.8.
- **`bayes_glm`:** Challenger's log evidence is within 0.02 standard errors of quadrature, and P(failure at 31 °F) within 0.0004. Dyestuff's evidence is within 0.7 combined standard errors of bridge sampling of NUTS draws.
- **Threads:** the draws and the evidence are the same with the particles moved in parallel or on one thread.
- **Calibration:** over 20 seeds, for the Swiss and eight-schools evidences, z has mean -0.08 to 0.42 and mean square 1.47 to 1.52 with independent proposals, as expected for t with 7 degrees of freedom (1.4); with the random walk 0.92 to 2.05. Each run's log evidence is within 0.01 of the exact one on average, against a spread of about 0.09 between runs.
- **Larger models:** on bioChemists, the evidences of five count models (8 to 13 parameters) agree with bridge sampling within 0.05, except the negative binomial's (0.06 to 0.14 low, 2 to 3 standard errors).

`bayes_smc_test` checks these and `ok = false` for invalid input.

### The Laplace approximation, PSIS and LOO

These were checked on the hot-day and Nile models with one and with two rates or means. Each posterior gave 1000 draws at a deterministic lattice of probabilities, so the references use the same draws:
- **PSIS:** k̂, effective sample size and weighted mean agree with ArviZ 0.14's `_psislw` within 1.3e-13, for normal, t and two too narrow proposals. Only the narrowest exceeds the threshold. On identical log ratios the two implementations give the same k̂ to 8e-14. Building the reference uncovered that scipy 1.10's t quantile is off by 2.5e-9; its draws were recomputed with mpmath.
- **LOO and WAIC:** the totals, standard errors, effective numbers of parameters and all 264 pointwise values and k̂s agree within 1.8e-13 with loo's formulas applied to ArviZ's weights. ArviZ's own `loo` and `waic` agree too, with their variance divisor n where loo uses n - 1.
- **PSIS-LOO against exact LOO:** for these conjugate models the exact leave-one-out predictive densities are known (negative binomial and t). PSIS-LOO is within 0.0096 of them in all four models.
- **Laplace:**
  - It reproduces the exact posterior and evidence of a normal mean with known σ (to 1e-9; 1e-6 with gradients by differences).
  - For a gamma posterior on the log scale it reproduces the closed form of its own error, log Γ(a) - ((a - 1/2) log a - a + log √(2π)), to 1e-10.
  - For the Nile model with a normal-inverse-gamma prior, it gives the mode, covariance and evidence of a 40-digit mpmath computation.

`bayes_loo_test` checks these with tolerances from 1e-9 to 1e-6. It also checks `loo_compare`, `loo_relative_eff` on NUTS chains, and invalid input.

**Moment matching for PSIS-LOO:**
- **An independent port:** a Python port of R loo's `loo_moment_match` (the three maps, the loop, the split step; ArviZ's PSIS). It ran on 4000 exact posterior draws of a normal-inverse-gamma regression of R's stackloss (21 days, three standardized predictors), for three draw sets at thresholds 0.7, 0.5 and 0.3, with and without the split step and the covariance map. In 36 matched observations (up to 30 maps, one with all three kinds) the numbers of maps agree, elpd_i within 4e-14 and k̂ within 4e-12. The split step uses the exact inverse of the combined map.
- **Exact:** that model's leave-one-out predictive densities are Student t. Day 21 has k̂ of 0.73 to 0.88; plain PSIS misses its elpd_i by 0.20 to 0.43, and moment matching is within 0.022 of it (0.083 without the split step).
- **A GLM:** a Poisson regression of MASS's epil counts (`bayes_glm`, NUTS). The reference is log p(y) - log p(y_-i), two evidences by importance sampling from a multivariate t at the mode, with 4 million draws each (±0.0005). The matched observations are within 0.022 of it.

`bayes_loo_mm_test` checks these, that the GLM's model reproduces `fit.log_lik`, that nothing above the threshold gives the plain `loo`, the same results on one thread and on all, and `ok = false` for invalid input.

### Bayes factors

These were checked against mpmath at 40 digits, with formulas other than wotan's wherever one exists:
- **t-tests:** 26 cases from the sleep data (paired and two-sample), Darwin's plants, the Nile before and after 1899 and t statistics up to n = 10000, over the whole line and three kinds of interval. The reference integrates over g itself (wotan: over log g) and, for intervals, over δ with the noncentral t density in its closed form with Kummer's function (wotan: an integral over the chi variable). The largest difference is 1.8e-15. BayesFactor's printed 17.25888 for the sleep data is reproduced.
- **Correlations:** 17 cases, r up to 0.999 and n from 3 to 1000. The reference is the closed form with mpmath's hypergeometric function and, for intervals, Ly et al.'s other form of the likelihood (wotan: Hotelling's). Within 2.2e-14.
- **Proportions:** 10 cases, among them Mendel's peas and Berkeley's admission rate. Within 1.9e-13.
- **Contingency tables:** 28 values from Berkeley's admissions, hair against eye colour of 592 students and Fisher's tea tasting, every sampling plan, a = 1 and 2. The reference derives each marginal likelihood afresh (products of Dirichlet-multinomials, the Poisson total by quadrature, the hypergeometric by enumeration) rather than using BayesFactor's rearranged formulas. Within 2.3e-13.
- **Regression:** Swiss fertility on four sets of predictors with five priors, from the data and from R². R² is within 2.8e-16 of a 40-digit computation. The hyper-g reference is its closed form with a hypergeometric function; the others are quadrature over g. Within 1.8e-15.
- **Identities:** the halves of one-sided tests, weighted by their prior probabilities, give the two-sided Bayes factor. The interval integrals over the whole range equal the closed forms and the integral over g, for t up to 10⁴. Columns fixed is rows fixed of the transpose.
- **Bridge sampling** on NUTS draws reproduces the exact evidence of the Nile's normal model (2 parameters) and of a conjugate regression of Swiss fertility (7 parameters, a multivariate t marginal), each within its estimated error of about 0.002 to 0.005. The Laplace approximation is 0.22 off for the regression.

The interval integrals evaluate the noncentral t density far in its tails, where the noncentrality is many times t. There it agrees with a 1500-digit reference to the last digit; scipy 1.10 returns NaN at such points.

`bayes_factors_test` checks all of this with a tolerance of 1e-11, the bridge estimates to within 4 estimated errors, and `ok = false` for invalid input.

### Linear regression and model averaging

- **Conjugate linear model:** 7 data sets and priors, from Longley's data under the reference prior to UScrime with a proper prior: the posterior mean, scale, αn, βn, the marginals, the predictive and the evidence. The 40-digit reference solves the normal equations, and takes the evidence from the n-variate t distribution of y rather than wotan's determinant formula. Within 1.4e-13.
- **NIST:** under the reference prior, Longley's estimates, standard deviations and residual standard deviation agree with NIST's certified values within 1.4e-13.
- **Batches:** updating in two batches equals one fit, and the two evidences add up to the evidence of all the data, within 1e-13.
- **Model averaging, Swiss:** all 32 models under six combinations of g-prior and model prior. Every model's R², Bayes factor, prior, probability and shrinkage, and the inclusion probabilities, means, covariances, E[σ²], intercept and a prediction are within 3.2e-14 of 40-digit references. The references integrate over s = g/(1 + g) (wotan: over log g) and use the hypergeometric closed form for hyper-g.
- **Model averaging, UScrime:** all 32768 models against a float64 reference with numpy's inverses of the Gram matrices (wotan: Cholesky factors of the correlation matrix) and a trapezoid rule in log g. Within 4.2e-12; the top models' Bayes factors and shrinkage agree with 40-digit values within 4.9e-15.
- **MC3:** when it visits every Swiss model it reproduces enumeration to 4e-16. On UScrime, 20 000 steps find the most probable model and the inclusion probabilities within 0.025.

`bayes_regression_test` checks these, together with the repeatability of MC3 with a seed, enumeration on one thread and `ok = false` for invalid input.

### Meta-analysis and GLMs

**Meta-analysis, the GLM log density and NUTS:**
- **Meta-analysis:** the eight schools and the BCG trials under seven priors on τ, with flat and normal priors on μ (11 combinations), against mpmath at 22 digits. The reference integrates over τ itself (wotan: over log τ) and finds quantiles by root finding. It covers the summaries of τ, μ and a new study's effect, every study's shrunken effect, densities and distribution functions at three points each, the evidences and the Bayes factors. All agree within 4.9e-14. With section 12's priors, the posterior means of μ, τ and θ_A equal that section's 40-digit quadrature within 4e-16. One study with a flat μ prior leaves τ's prior unchanged, as it must.
- **The GLM log density:** for five models with every kind of prior, its gradient matches central differences (8.5e-8, the differences' own error). Its value matches the sum of the `stats` package's densities, with every constant, within 6.5e-16.
- **Laplace:** on the Challenger model, `laplace` finds the mode and covariance of an exact Newton solution within 2.3e-7. Its log evidence, -13.306, is 0.07 from the exact -13.237 found by quadrature, the approximation's own error for this skewed posterior.
- **NUTS:** on five models (Challenger, British doctors, cars, Dyestuff with batch intercepts, cbpp with herd intercepts), the posterior means and standard deviations of all 34 parameters are within 2.4 Monte Carlo standard errors of exact values. The exact values come from quadrature, after integrating analytically where the model allows: the coefficients given σ, the intercepts given σ and τ, and each herd's effect by its own integral. There were no divergences, and every R-hat is below 1.008.

`bayes_glm_test` checks these with tolerances of 1e-10 (meta-analysis) and 4.5 Monte Carlo standard errors, together with the pointwise log likelihood, `loo`, predictions for a group and a new group, and `ok = false` for invalid input.

**GLM families, group-level terms and the horseshoe:**
- **The log density** of 12 models at 3 random points each agrees within 5.6e-15 with an independent mpmath computation, with every constant. The models:
  - negative binomial (quine, and epil with subject intercepts);
  - gamma (airquality);
  - Student t (stackloss, with default and other priors);
  - ordinal (wine, with and without judges);
  - varying intercepts and slopes (sleepstudy), crossed groups (Penicillin), nested groups (Pastes);
  - three LKJ(2)-correlated coefficients per subject (epil, Poisson);
  - the horseshoe (UScrime).
- **How the reference differs:** it takes the LKJ density on the correlation matrix, with the Jacobian of the parameterization computed numerically; wotan uses the density of the Cholesky factor. The normalizing constant was checked against direct integration over the correlations in 2 and 3 dimensions, within 1e-11.
- **Gradients and conversions:** the gradients agree with central differences within 2e-7, and `bayes_glm_natural` agrees with the reference's natural parameters within 5.5e-15.
- **NUTS:** six fits agree with reference posteriors within 2.4 Monte Carlo errors in all means and standard deviations, with no divergences and every R-hat below 1.01:
  - the negative binomial, gamma, Student t and ordinal models, against importance sampling with 1 million draws and effective sample sizes of 386 000 or more;
  - sleepstudy and Penicillin, against the exact normal posterior of the coefficients and group effects given the variance parameters, averaged over those by importance sampling.
- **Predictions:** replicated counts and values of the negative binomial, gamma and ordinal models match their expectations over the draws. A new sleepstudy subject's predictions have the variance and covariance implied by the fitted τ and correlation.
- **Prior draws:** they have the priors' moments: LKJ(2) correlations in 3 dimensions with variance 1/6, ordered cutpoints, gamma ν.
- **Meta-analysis:** `bayes_meta` with a gamma prior on τ agrees with a 22-digit reference within 6.4e-15.

`bayes_glm2_test` checks these, the horseshoe and Pastes without sampler warnings at target acceptance 0.99, and `ok = false` for invalid input.

**More GLM families, censoring and log densities:**
- **Likelihoods:** 11 models on real data (veteran survival times right-censored and coarsened to months, Affairs left-censored at 0, bioChemists' counts, GasolineYield's proportions) at the maximum-likelihood estimates and two other points. They agree within 3e-11 with scipy's densities and tail probabilities, and statsmodels' `ZeroInflatedPoisson`, `ZeroInflatedNegativeBinomialP` and `BetaModel` agree with those. The gradients agree with Richardson-extrapolated central differences within 2e-6.
- **Maximum likelihood:** L-BFGS on these likelihoods finds the references' estimates within 3e-6 and their maximum log likelihood within 9e-10. Affairs' tobit model matches the published `AER::tobit` estimates to their 4 digits, and GasolineYield's φ and temperature effect betareg's.
- **Extreme predictors:** the beta likelihood with η near ±25 (μ within 1e-11 of 0 or 1) agrees with 40-digit arithmetic within 1e-15. It takes 1 - μ as logit⁻¹(-η), where 1 - logit⁻¹(η) would lose all digits.
- **Simulation:** the replications of these 8 families (beta, exponential, Weibull, lognormal, and the zero-inflated and hurdle counts) at fixed parameters have the means of `bayes_glm_mean` (within 3.1 standard errors with 20,000 draws) and the zero-inflated and hurdle families their P(0).
- **NUTS:** with the default priors, the veteran Weibull and GasolineYield beta posteriors' medians lie within 0.27 posterior standard deviations of the maximum-likelihood estimates (φ excepted, above).
- **Tensor densities:** the `lp_*` of these families and the censored tails agree with scipy within 7e-16, and their automatic gradients with differences of scipy's within 6e-10.

`bayes_families_test` checks these and `ok = false` for invalid input.

**Predictors of the zero probability:**
- **Likelihoods:** 7 zero-inflated and hurdle models with 2 to 8 predictors of π (NMES1988 doctor visits, bioChemists articles) at the maximum-likelihood estimates and two other points. They agree within 3e-14 (relative) with statsmodels' `ZeroInflatedPoisson` and `ZeroInflatedNegativeBinomialP` with inflation predictors and with an independent scipy likelihood. The gradients agree with central differences within 1e-5.
- **Maximum likelihood:** the references are statsmodels' fits and, for hurdles, the factorized likelihood: statsmodels' `Logit` of 1[y = 0] for π, and a zero-truncated count fit. At their estimates the score is below 4e-7 posterior standard deviations (g_j / √|H_jj|), and L-BFGS reaches their maximum log likelihood within 1e-9.
- **Published fits:** pscl's NMES hurdle model with all predictors matches within 2e-6 (the published 6 digits), and the reduced hurdle and zero-inflated models match their 3 published digits and log likelihoods (-12090.1 and -12090.7).
- **NUTS:** with the default priors, the bioChemists hurdle model's coefficient medians lie within 0.17 posterior standard deviations of the maximum-likelihood estimates.
- **Simulation:** with π varying by row, the replications have the means of `bayes_glm_mean` and the shares of zeros of P(0), row by row.
- **Where P(0) rounds to 1:** the hurdle likelihoods at η = -40, -20 and -800 (μ/φ below 1e-16, μ underflowing) agree with 50-digit arithmetic within 5e-16, with finite gradients. They take log(1 + μ/φ) directly and log(1 - P(0)) from its logarithm.

`bayes_zero_models_test` checks these and `ok = false` for invalid input.

**Categorical GLMs and average effects:**
- **Log densities:** carData's Womenlf (263 women: not working, part time, full time) and Chile (2518 voters, four intentions, a region term) at three points each agree within 2e-15 with an independent numpy implementation. The gradients agree with Richardson-extrapolated differences within 2e-9.
- **Maximum likelihood:** at statsmodels' `MNLogit` estimates for Womenlf (flat priors) the log likelihood is statsmodels' -211.440963, and the gradient is below 4e-13 per sd of a predictor.
- **Posteriors:** the reference is importance sampling from a multivariate t at the mode, with 1 million draws (effective sample size about 700 000).
  - **Womenlf:** NUTS is within 2.1 Monte Carlo errors of it for the 6 coefficients and, per category, the average probability, the comparison of children absent and present, and the average slope of husband's income.
  - **Mroz (logistic):** NUTS is within 1.2 Monte Carlo errors for the 8 coefficients, the average probability, the average slope of young children, and the difference and ratio for wife's college.
- **Exact relations:** the average prediction equals the row-by-row mean of `bayes_glm_mean` (Mroz) and of `bayes_glm_probs` with each voter's region (Chile), within 7e-15. On the link scale a +1 comparison equals the coefficient, and so does the slope. A categorical fit's average probabilities sum to 1, and their slopes to 0, in every draw.

`bayes_categorical_test` checks these, the replications, predictions, LOO, saved file, names and prior draws of a categorical fit, and `ok = false` for invalid input.

`stats_model_matrix_test` also checks a counterfactual comparison with an interaction (Mroz, `k5*wc`): `bayes_glm_avg_comparison_at` with wife's college set for every row agrees with the draws computed by hand within 4e-16.

**Smooth terms in GLMs:**
- **Log densities:** HSGP models of mcycle (Gaussian, squared exponential, m = 30) and of the coal disasters (Poisson, Matérn 3/2, m = 25) at six points agree within 7e-16 with mpmath at 30 digits, computed from the formulas. Gradients of models with a slope, a group-level intercept, a spline and a GP term of each of the four kernels agree with Richardson-extrapolated differences within 3e-7.
- **Exact posteriors:** for a Gaussian likelihood the coefficients can be integrated analytically. The posterior then reduces to a quadrature over the hyperparameters: σ and σ_s for the spline, σ, σ_f and ℓ for the HSGP. For this the spline basis was built independently with scipy, its penalty integrated by Gauss-Legendre.
  - **NUTS against the quadrature:** on mcycle, the spline (k = 20) and the HSGP (m = 30) fits are within 1.9 Monte Carlo errors of it, for the curve at 14 points (beyond the data too) and for the hyperparameters.
  - **The HSGP against the exact GP:** the same quadrature with the exact squared exponential kernel puts the HSGP's posterior of the curve within 0.001 posterior sds of the exact GP's.
- **A non-Gaussian likelihood:** the coal disasters with a GP term (m = 40), against the exact latent GP written as a tensor model with the same priors and sampled by NUTS. Their rates at seven years agree within 0.06 posterior sds; the GP term takes 4.1 s, the exact GP 6 min 40 s.

`bayes_glm_smooth_test` checks these, that `bayes_glm_mean`, `bayes_glm_smooth`, `bayes_glm_predict` and `bayes_glm_replicate` agree, the spline's straight continuation and the GP's NaN outside its domain, the priors of prior draws, and `ok = false` for invalid input.

**Distributional regression:**
- **Likelihoods:** 10 models with log σ, log φ, log a or log k linear in predictors were compared with scipy's densities, in brms's parametrizations, at 2 points each. They agree within 8e-15. The data:
  - R's cars: Gaussian, Gaussian with right-censored rows, Student t, lognormal, gamma, Weibull and negative binomial;
  - betareg's GasolineYield: beta;
  - MASS's quine: zero-inflated and hurdle negative binomial.

  Their gradients, also with a group-level and a smooth term, agree with Richardson-extrapolated differences within 9e-9.
- **Maximum likelihood:** the beta model of GasolineYield, yield ~ batch + temp | temp (Cribari-Neto and Zeileis 2010), at `stats.betareg`'s estimates. It has betareg's log likelihood, 86.977065, and a gradient of at most 1e-8 per sd of a predictor.
- **Exact posterior:** cars with log σ linear in speed. The mean coefficients integrate analytically, and log σ̄ and the slope by quadrature. NUTS is within 0.4 Monte Carlo errors of it for both coefficients, σ̄, the slope and σ at 5, 15 and 25 mph.

`bayes_distreg_test` checks these, the predictions with each row's σ, the slopes' prior in prior draws, and `ok = false` for invalid input.

**DataFrame input:** `bayes_glm_from_df` gives the same draws and pointwise log likelihoods, bit for bit, as `bayes_glm` on arrays built by hand from the same data:
- lme4's sleepstudy (a varying slope by a String column) and cbpp (trials, an Int column as a factor, an Int grouping column);
- survival's veteran (Weibull, censoring from a String column) and pscl's bioChemists with added nulls (a hurdle negative binomial with predictors of π and φ);
- MASS's mcycle (a spline term), carData's Chile (a categorical String response in a given order, a region term, nulls) and Mroz (a String binomial response, `k5*wc`).

The predictions for new rows with fitted, unknown and null subjects are the same as by hand. The counterfactual design of `glm_design_new` is the hand-built one. `bayes_glm_df_test` checks these, the names by columns and `ok = false` for invalid input.

**Threaded likelihoods and saved fits:**
- **Chunks against rows in order:** on AER's NMES1988 (4406 rows), a negative binomial model with a region term. At three points the chunked log density agrees with the rows added in order within 8e-15, and its gradient within 2e-15 (relative). With 1, 3 and all threads the bits are the same.
- **Draws:** NUTS on that data gives the same draws, bit for bit, with 1 thread and with all, the chains in parallel and each likelihood on its share of the threads. Below 1024 rows the draws are those of the rows in order, bit for bit.
- **Nested loops:** an inner `parallel_for` inside a four-range outer loop runs on several threads and gives the serial result.
- **Files:** saved and loaded results are the same value for value: the draws and every per-draw statistic, and for a GLM the natural draws, the pointwise log likelihood and the summary.

`bayes_glm_io_test` checks these, that loading refuses other data, priors or family, a truncated file and a file of another kind, the parameter names, and the draws as a DataFrame and a CSV file.

**Multivariate regression:**
- **Log densities:** 8 models at three points each agree within 9e-15 with an independent reference: scipy's multivariate normal and t log densities of every row's observed responses, scipy's priors, and the LKJ density with the Jacobian of Stan's correlation transform from torch autograd. The models are airquality's log ozone and solar radiation with their real missing values (Gaussian, multivariate t, other predictors per response, independent residuals), Gcsemv (school intercepts correlated across the two scores; intercepts and slopes with the multivariate t; separate terms) and iris with three responses and every prior option. The gradients agree with Richardson-extrapolated differences within 3e-8.
- **One response:** the log density and gradient are `bayes_glm`'s within 6e-15 (Gaussian and Student t, with a varying intercept and slope).
- **Posteriors:** the reference is importance sampling with 1 million draws in numpy, with the same priors and a proposal adapted in four rounds (effective sample sizes 570 000 to 610 000). For Gcsemv it integrates the school effects out, school by school (Woodbury's identity), and gives the conditional means of the effects. NUTS is within 2.0 Monte Carlo errors, and its sds within 5%:
  - **airquality, Gaussian and multivariate t:** the coefficients, σ, the residual correlation and ν, and the imputed values of four missing cells;
  - **Gcsemv:** the 10 hyperparameters and the effects of three schools.
- **Consistency:** the pointwise log likelihood sums to the likelihood. The expected responses equal the draws by hand. The predictive residuals are centred and correlated as the residual correlation.
- **DataFrame input:** `bayes_mvreg_from_df` gives the draws of `bayes_mvreg` on the same arrays bit for bit, names the parameters as brms, and maps new rows' schools (known, unknown, null).

`bayes_mvreg_test` checks these and `ok = false` for invalid input.

### Checking models and making decisions

**Predictive checks, model weights and decisions:**
- **A/B comparisons:** P(B > A) and both expected losses for six pairs of beta posteriors (cbpp's periods, the BCG and Salk vaccine trials) and three of gamma posteriors (the British doctors). The reference is 30-digit quadrature of P(B > x) against A's density, and of the losses as ∫ f_B(x) ∫₀ˣ F_A(u) du dx (wotan uses the identity E[B 1(B > A)] = E[B] P(B' > A)). For the Salk trial's large counts it is Evan Miller's closed-form sum. All agree within 7e-13, including probabilities of 1e-10 and their complements.
- **K-fold and LOO:** `kfold` with the exact Student t predictive densities of four linear models of Swiss fertility, for leave-one-out and five folds. These were compared with 30-digit references that solve each training set's normal equations: all 376 pointwise values, the totals and the standard errors are within 1.6e-15.
- **Stacking:** the weights of the four models agree within 6e-16 with the optimum found by solving the KKT conditions on every support with mpmath. Two of the four weights are exactly zero. Pseudo-BMA agrees within 3e-14, and pseudo-BMA+ with 20 000 bootstrap draws is within 2 Monte Carlo errors of a 4-million-draw reference.
- **ArviZ:** `loo_pit` for a normal model of the Nile flows on lattice draws agrees with ArviZ 0.14's `_psislw` and `_loo_pit` within 2.8e-15. `e_bfmi` agrees with its `bfmi` within 1e-13, and `rope`'s HDI shares with its `hdi` exactly.
- **Posterior predictive p-values:** these are counted exactly.
- **Simulation and calibration:** checked statistically:
  - the replicated cbpp counts match the expectations from the posterior draws within 2.7 binomial standard errors;
  - two rows of a shared new herd are correlated, and rows of separate new herds are not;
  - draws from the priors have the priors' moments;
  - SBC accepts an exact conjugate posterior and rejects one that is half as wide (p = 4e-207);
  - the Bayesian bootstrap's mean and variance are Rubin's x̄ and Σ (x_i - x̄)² / (n (n + 1)).

`bayes_predictive_test` checks these, the sampler warnings on the centred and non-centred eight schools, the plots, and `ok = false` for invalid input.

**Prior sensitivity by power-scaling:**
- **ArviZ:** ArviZ 0.20's `psens` (its `_powerscale_sens`, `_cjs_dist` and PSIS, with α = 1/1.01 and 1.01), run on the same draws:
  - real NUTS draws, eight schools (10 parameters) and the UScrime `bayes_glm` fit (17): sensitivities within 6e-12, k̂ within 2e-13, and `powerscale_sequence`'s weighted means, standard deviations, quantiles and CJS distances within 4e-14;
  - lattice draws of the Nile model with three priors and quasi-random draws of a normal-inverse-gamma model: within 3e-13.
- **Exact:** the power-scaled posteriors of a normal mean with known σ are normal. The CJS distance of their distribution functions was integrated numerically (scipy's `quad`) over the draws' range. The sensitivities from 4000 lattice draws are within 0.3% of it, and from 100,000 within 0.03%. `powerscale_sequence`'s means and standard deviations for α from 0.8 to 1.25 are within 0.003 and 0.006 standard deviations of the closed forms (0.00006 and 0.00015 from 100,000 draws).
- **`bayes_glm_log_prior`:** within 1.4e-14 of the `stats` package's densities, for four models (group-level slopes with LKJ, Student t, ordinal, horseshoe) at random parameters.
- **R's priorsense** was not run (no R here). Its formulas are the ones above, and its default α are 0.99 and 1.01, as here. It smooths the weights with the posterior package's `pareto_smooth`, where ArviZ and this package use the PSIS of section 13.

`bayes_powerscale_test` checks these, the diagnoses, `powerscale_png`, and `ok = false` for invalid input.

**Moment matching for power-scaling:**
- **An independent port:** a Python port of iwmm's `moment_match` (its three maps and its loop, ArviZ's PSIS) and of priorsense's `cjs_dist`. It ran on 4000 exact posterior draws of a normal-inverse-gamma regression of the diabetes data (10 standardized predictors), for 14 weightings of the prior and the likelihood, with both stopping rules. The numbers of maps agree, and so do k̂ before and after (3e-9), the moved draws' weighted means and standard deviations (4e-10 sds) and the CJS distances (4e-11).
- **Exact:** that model's family is closed under power-scaling of the prior or the likelihood, so the power-scaled posteriors have closed forms. Where plain weighting has k̂ above the threshold, the moment-matched means are within 1.8 Monte Carlo errors of them, also along a sequence from α = 0.2 to 5.
- **Refits:** Swiss fertility with tight priors (`bayes_glm`). Moment matching of the prior at α = 0.1 and 10 agrees with refits that use the power-scaled priors, within 2.5 Monte Carlo errors. Plain reweighting is up to 1.9 posterior sds off.

`bayes_powerscale_mm_test` checks these, that low k̂ gives the plain results, the same results on one thread and on all, and `ok = false` for invalid input.

### Your own models

**Log densities as tensor graphs and constrained parameters:**
- **The `lp_*` log densities:** their values match the `stats` package's within 1e-15, with broadcast scalars and over rows. Their gradients from `tensor_backward` match central differences within 1.4e-9. Log odds of ±25 are included, where softplus must be exact.
- **Against hand-written code:** a Student t regression (stackloss) and Pastes' crossed intercepts, written as tensor models with `gather` and with a one-hot product, reproduce `bayes_glm_log_density` and its hand-written gradient at the reference points of the GLM checks within 2e-15. A multivariate normal model of three Swiss variables with LKJ correlations matches the `stats` densities within 4e-16.
- **Every constraint:**
  - values → x → values round trips within 1e-15;
  - the log Jacobian against a numerical log determinant of the Jacobian within 6e-10;
  - `params_gradient` against central differences within 3e-9;
  - `tensor_constrain` equals `params_constrain` within 1e-15, and its gradient through `tensor_backward` equals `params_gradient` within 4e-16.
- **Sampling:** NUTS through `tensor_log_density` on a product of distributions with known moments gets every mean and standard deviation within 3.1 Monte Carlo errors, with no divergences at target acceptance 0.9. The distributions:
  - a Dirichlet from Mendel's peas;
  - the order statistics of 5 standard normals (moments by mpmath quadrature);
  - a beta;
  - ordered exponentials;
  - LKJ(2) correlations in 3 dimensions;
  - shifted exponentials above and below a bound.

  The standard deviations' Monte Carlo errors come from the squared deviations' own effective sample size: `mcse_sd` underestimates them for an exponential's tail.
- **The hand-written path:** a Wishart(6, I) matrix sampled through its Bartlett factor with `.Cholesky_Cov` and `params_gradient` has the Wishart's moments.
- **Bridge sampling** through `tensor_log_density` reproduces the exact Dirichlet-multinomial evidence of Mendel's peas within its estimated error.

`bayes_autodiff_test` checks these, and `ok = false` for invalid input.

### Time series

**Dynamic linear models, change points and stochastic volatility:**
- **The DLM likelihood:** 10 models at fixed standard deviations, on the Nile (also with 40 years missing), Seatbelts and the airline passengers:
  - every trend, fixed and random seasonals, regressors, and no level.

  Two references:
  - **statsmodels' `UnobservedComponents`** with its exact diffuse initialization;
  - **an independent dense computation:** the flat prior on the first state integrated out of the n-variate normal distribution of y, which makes the likelihood a REML likelihood. Done in numpy, and for the regression models at 30 digits in mpmath.

  wotan agrees with mpmath within 4.4e-12, and with statsmodels within 1.3e-12 for the models without regressors. With regressors in the state, statsmodels' exact diffuse filter loses digits: its log likelihood is 1.1e-8 off and its smoothed variances 9e-4 relatively off, which mpmath settled.
- **Gradient, smoother and forecasts:** the gradient matches the exact REML score -½ tr(P ∂Ω) + ½ yᵀP ∂Ω P y within 6.4e-10. The smoothed means and variances and the forecasts' means and variances match the references (dense GLS with regressors, statsmodels otherwise) within 3.5e-12.
- **Draws:** 4000 draws of the simulation smoother have the smoother's means and variances (worst |z| 3.5 over 2980 state values). The log density adds the priors and Jacobian exactly, and its gradient matches differences.
- **Sampling:** NUTS agrees with grid quadrature of the posterior over the log standard deviations (2 for the Nile, 3 for Seatbelts) for the standard deviations, the level at three times and a forecast, within 2.7 Monte Carlo errors. There were no divergences, and the draws of the states do not depend on the number of threads.
- **Change points:** all three families, against two references:
  - brute force over all 2^11 segmentations of 12-year windows, in mpmath, with the closed-form evidence of each segment (wotan: one-step predictive densities, observation by observation);
  - an O(n²) mpmath recursion over the whole series.

  The evidence, change probabilities, number of changes, segment parameter, MAP segmentation, run lengths and one-step forecasts agree within 5.4e-12. The online and offline evidences agree within 1e-14.
- **Stochastic volatility:** the non-centred model's log density and its gradient through `tensor_ssm` agree with PyTorch float64 autograd within 1.6e-15. PyTorch runs the AR(1) recursion as a plain loop.

`bayes_timeseries_test` checks these, `max_run` truncation, `linalg.givens_lsq` and `ok = false` for invalid input.

**ARMA and GARCH models:**
- **ARMA likelihood:** 15 points of AR(2), ARMA(2,1), ARMA(1,1), ARIMA(1,1,1) and MA(2) models of R's LakeHuron and lh agree with statsmodels 0.13.5's `ARIMA` (stationary start) within 1.5e-14. The gradients agree with Richardson-extrapolated differences within 5e-10.
- **GARCH likelihood:** on the DAX's daily log returns, GARCH(1,1), Student t, GJR, GARCH(2,1) and GJR(1,2) models at three points each agree with analytics' GARCH likelihood within 4e-16. The gradients agree within 6e-9. The exception is the derivative by μ in the GJR models, where the indicator 1[y_t − μ < 0] makes the likelihood kink as a residual crosses 0, so finite differences are only first-order accurate there (within 2e-6).
- **Posteriors:** against importance sampling with 1 million draws in numpy with the same priors (LakeHuron's AR(2) likelihood in closed form, a Kalman filter for lh, the GARCH recursion over draws), NUTS is within 4.5 Monte Carlo errors. That holds for LakeHuron's AR(2), its forecasts 1 to 3 years ahead (with predictive sds within 1%), lh's ARMA(1,1), and the DAX's GARCH(1,1) with Student t errors, including its persistence and σ of the next day. For the GARCH reference, the proposal was adapted in four rounds to an effective sample size of 271 000.
- **Consistency:** the forecast σ_{n+1} equals the recursion from the volatility draws, the one-step log densities sum to the likelihood, and an ARIMA(1,1,0)'s forecasts undo the differencing.

`bayes_timeseries_more_test` checks these and `ok = false` for invalid input.

### Gaussian processes

**Exact Gaussian processes:**
- **Regression, 10 models:** squared exponential, Matérn 1/2, 3/2 and 5/2, rational quadratic, periodic with decay, linear and ARD kernels, sums of terms, and zero, constant and linear means, on mcycle, Old Faithful, the Mauna Loa CO₂ record and Pima glucose. Checked against two references:
  - sklearn 1.2's `GaussianProcessRegressor`;
  - an independent dense REML computation on sklearn's kernel matrices and kernel gradients.

  The log likelihood, its gradient and the predictions agree within 1e-11, except for CO₂.
- **CO₂:** its kernel is ill conditioned, and the double-precision references agree with each other only to 1e-8. A 30-digit mpmath computation with its own kernel code puts wotan within 1.4e-8 of the exact value on all 521 months, and within 3e-11 on every fourth month.
- **Classification:** three models on Pima, with the Laplace approximation, against sklearn's `GaussianProcessClassifier`:
  - the approximate log likelihood, its gradient, and the latent means and variances agree within 5e-12;
  - the probabilities agree with mpmath quadrature within 4e-13.
- **Type-II maximum likelihood:** from the same start it reaches sklearn's optimum or higher, in four fits.
- **NUTS:** on mcycle, NUTS agrees with grid quadrature of the posterior (three hyperparameters, and f at two times) within 1.8 Monte Carlo errors.
- **Latent GP:** the coal model's log density and gradient through `tensor_gp_cov` and `tensor_cholesky` agree with PyTorch float64 autograd within 7e-12 at a jitter of 1e-4.
- **The tensor ops:** `tensor_cholesky` and `tensor_triangular_solve` agree with PyTorch within 4e-16 and with finite differences. Their GPU kernels agree with the CPU within 3.5e-7 (f32).

`bayes_gp_test` checks these and `ok = false` for invalid input.

**Sparse Gaussian processes:**
- **VFE and FITC, 14 models:** squared exponential, Matérn 1/2, 3/2 and 5/2, rational quadratic, periodic with decay, linear and ARD kernels, sums of terms with restricted dims, and zero, constant and linear means, on mcycle, every fourth CO₂ month and the diabetes data of Efron et al. (442 patients, 4 predictors). The reference is an independent dense n x n computation in PyTorch float64, with gradients by autograd. The log likelihoods agree within 1.3e-15 relative, the gradients by the hyperparameters and by the inducing inputs within 9e-12, and the predictive means, variances and covariances within 4e-11.
- **CO₂:** K_uu of the 67-year trend is ill conditioned. Against 30-digit mpmath, wotan's VFE bound is within 9e-11 relative (2e-7 absolute) and PyTorch's within 2e-12; wotan's predictive variances are within 2e-8, and PyTorch's are 4e-6 off.
- **Exactness:** with the 94 distinct mcycle times as inducing inputs, VFE and FITC give the exact likelihood, gradient and predictions within 1.1e-11. VFE's bound lies below the exact likelihood in every case.
- **Fitting:** with the inducing inputs optimized, `gp_fit_ml` reaches scipy's L-BFGS-B optimum of the dense objective from the same start (1e-12 higher). With 30 fixed k-means inducing inputs, it matches the exact maximum to four decimals.
- **NUTS:** with 15 inducing inputs, NUTS agrees with Simpson quadrature of that model's posterior (numpy, GPflow's form of the bound) within 1.6 Monte Carlo errors.
- **Threads:** the likelihood and gradients are the same, bit for bit, on one thread and on all.

`bayes_gp_sparse_test` checks these, the k-means inducing inputs and `ok = false` for invalid input.

### Variational inference

- **Pathfinder's normal (`lbfgs_normal`):** seven approximations from real L-BFGS trajectories (eight schools, Pima; two in the dense form, five low-rank), against two references:
  - a port of Stan's formulas;
  - the covariance from sequential dense BFGS updates.

  The mean, covariance, log determinant, draws and their log densities agree within 2e-15. The diagonal update agrees within 7e-16 with Gilbert and Lemaréchal's formula and with the diagonal of the equivalent BFGS update.
- **Deterministic ADVI:** six fits (a correlated normal, Pima, eight schools; mean-field and full-rank) on the same fixed draws, against scipy's BFGS followed by Newton steps on PyTorch's exact Hessian. The parameters agree within 1e-7 and the objective within 4e-16. On the normal target, the full-rank optimum satisfies its exact identities (mean + L z̄ = m, L C Lᵀ = Σ) within 4e-8.
- **Stochastic ADVI:** on the normal target, within 0.06 standard deviations and 7% of the exact optimum of the KL divergence.
- **Pathfinder and full-rank ADVI on Pima:** the means are within 0.15 posterior standard deviations and the standard deviations within 9% of importance sampling with 400,000 draws (effective sample size 273,000), and k̂ ≤ 0.66.

`bayes_vi_test` checks these, the funnel's k̂ and unconverged L-BFGS, Pathfinder's independence from the number of threads, `sample` and `bayes_glm` with the `Variational` sampler, and `ok = false` for invalid input.

### Mixture models

- **Exact posteriors:** 10-observation subsets of the galaxies (1-D) and of Old Faithful (2-D) were checked for four models: finite mixtures of 2 and 3 components, and Dirichlet processes with α = 1 and with α ~ Gamma(2, 4).
  - **The reference:** enumerating all 115,975 partitions of the 10 observations gives the exact posterior, from 30-digit marginal likelihoods and, for the gamma prior on α, mpmath quadrature over α.
  - **The result:** the Gibbs sampler's probabilities of the number of occupied components, posterior predictive densities and E[α] are within 1.7 Monte Carlo standard errors of it. The co-clustering probabilities are within 0.006, and the default prior equals the reference's.
- **Old Faithful waiting times, 2 components:** the Gibbs sampler, and NUTS on the `lp_mixture` model of section 24, agree with importance sampling with 1,000,000 draws (effective sample size 608,000) within 1.2 Monte Carlo standard errors. The quantities compared are the weights, means, standard deviations and densities at three points.
- **`lp_mixture`:** its value is within 2e-16 of a scalar log-sum-exp, and its gradient within 5e-9 of central differences.
- **Relabeling:** on 300 draws of a 3-component mixture of the galaxies with randomly permuted labels, `mixture_relabel` gives the same permutations as a Python port of Stephens' algorithm and puts all 300 draws in one order.

`bayes_mixture_test` checks these, the independence from the number of threads, and `ok = false` for invalid input. The EM fits, the adjusted Rand index and the linear assignment are checked in `ml_mixture_reference_test` (see the [ML guide](ml_guide.md#gaussian-mixtures)).

## 26. Quick reference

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

### MCMC sampling

| Procedure | Returns |
|---|---|
| `sample(f: Log_Density, data, dim, options = {}, allocator)` | `(Sample_Result, ok)`; free with `sample_result_destroy` |
| `sample_chains(res, j, allocator)` | coordinate j as `[][]f64` chains; free with `chains_destroy` |
| `sample_summary(res, prob = 0.95, allocator)` | `[]Chain_Summary`, one per coordinate; `delete` it |
| `sample_result_save(res, path)` | `bool`: the result in a binary file, exactly |
| `sample_result_load(path, allocator)` | `(Sample_Result, ok)`; false for a missing, foreign, truncated or inconsistent file |
| `draws_frame(res, names = nil, allocator)` | a `core.DataFrame`: `chain`, `draw`, one Float column per coordinate (`x[0]`, ... without names; a name that is taken gets the suffix `_2`); free with `core.destroy_dataframe` |

| `Sample_Options` field | Meaning (zero value) |
|---|---|
| `sampler` | `.NUTS`, `.Metropolis`, `.Slice`, `.Variational`, `.SMC` (NUTS) |
| `chains`, `warmup`, `draws` | 4, 1000, 1000; `warmup = -1` for none |
| `init` | the start of every chain (uniform(-`init_radius`, `init_radius`) per coordinate) |
| `inits` | one start per chain instead, chains x dim, row-major (nil) |
| `init_radius` | random starts: uniform(-r, r) per coordinate (2) |
| `init_jitter` | with `init` or `inits`: adds uniform(-j, j) to every coordinate of every chain (0) |
| `has_gradient` | the log density fills `grad` (central differences) |
| `target_accept` | 0.8 for NUTS, 0.234 for Metropolis (0.44 in one dimension) |
| `max_depth`, `step_size` | NUTS: 10 doublings, first step 1 |
| `metric`, `inv_metric` | NUTS: `.Diagonal` or `.Dense`; the metric to start from, dim variances or dim x dim (identity) |
| `serial` | run the chains on the calling thread (in parallel) |
| `vi` | `.Variational`: a `Vi_Options` (draws 0 = chains x draws) |
| `smc` | `.SMC` (in `bayes_glm`; `sample` itself returns false): an `Smc_Options` (runs 0 = chains, particles 0 = draws) |

| `Sample_Result` field | Meaning |
|---|---|
| `samples` | `[(c * draws + i) * dim + j]` |
| `log_density`, `accept_stat`, `divergent`, `tree_depth`, `n_leapfrog`, `energy` | per draw, `[c * draws + i]` (`n_leapfrog` counts log density evaluations for the slice sampler) |
| `step_size`, `inv_metric` | per chain: NUTS step size and metric (dim values, dim x dim when dense), Metropolis scale and proposal variances, slice widths |
| `divergences` | over all chains |
| `sampler`, `max_depth`, `metric` | the sampler, NUTS's tree-depth limit and metric |

| Sequential Monte Carlo | Returns |
|---|---|
| `smc(model: Smc_Model, dim, options = Smc_Options{}, allocator)` | `(Smc_Result, ok)`: `draws` (a `Sample_Result`: runs as chains), `log_evidence`, `log_evidence_se`, `run_log_evidence`, per run `betas`, `acceptance`, `steps`; free with `smc_destroy` |
| `Smc_Model` | `log_prior` (normalized, with the Jacobian), `log_lik`, `prior_draw: proc(x, data)`, `data` |
| `Smc_Options` | `particles` (2000), `runs` (4), `ess_threshold` (0.5), `kernel` (`.Independent` or `.Random_Walk`), `max_steps` (100), `correlation` (0.1), `serial` |
| `bayes_glm_smc_model(&model)` | `(Smc_Model, ok)` of a `bayes_glm` model with proper priors |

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
| `loo_moment_match(model, upars, dim, n_obs, log_lik = nil, r_eff = nil, options = {}, allocator)` | `(Loo_Result, ok)`, moment matched where k̂ is above the threshold; `mm_steps` per observation |
| `bayes_glm_loo(&fit, moment_match = false, mm = {}, allocator)` | `loo` of `fit.log_lik` with the chains' `r_eff`; with `moment_match`, `loo_moment_match` |
| `bayes_glm_loo_model(&fit)` | the `Loo_Model` of a fit (data: the fit) |

`log_lik[s * n_obs + i] = log p(y_i | θ_s)`. `Loo_Model`: `log_density`, `log_lik_i(x, i, data)`, `data`. `Loo_Mm_Options`: `max_iter` (30), `k_threshold` (0 = `pareto_k_threshold(S)`), `no_cov`, `no_split`.

### Bayes factors

Each returns `(log_bf, ok)`: the natural log of BF₁₀, the alternative over the null. `lo` and `hi` restrict the alternative to an interval.

| Procedure | Test |
|---|---|
| `ttest_bf(x, y = nil, paired = false, mu = 0, r = TTEST_SCALE, lo = -Inf, hi = +Inf)` | JZS t-test, one-sample, paired or two-sample (pooled); δ ~ Cauchy(0, r) |
| `ttest_bf_t(t, n1, n2 = 0, r, lo, hi)` | the same from a t statistic |
| `correlation_bf(x, y, kappa = CORRELATION_KAPPA, lo = -1, hi = 1)` | Pearson's ρ; (ρ + 1)/2 ~ Beta(1/κ, 1/κ) |
| `correlation_bf_r(r, n, kappa, lo, hi)` | the same from r |
| `proportion_bf(successes, trials, p0 = 0.5, r = PROPORTION_SCALE, lo = 0, hi = 1)` | p against p0; logit p ~ Logistic(logit p0, r) |
| `contingency_bf(table, cols, sampling: Contingency_Sampling, a = 1)` | independence; `.Poisson`, `.Joint_Multinomial`, `.Rows_Fixed`, `.Cols_Fixed`, `.Hypergeometric` (2 x 2) |
| `regression_bf(x, y, p, prior = ZELLNER_SIOW)` | `(log_bf, r2, ok)`: p predictors against the intercept only; x is n x p row-major |
| `regression_bf_r2(r2, n, p, prior)` | the same from R² |
| `bridge_sampling(f, data, draws, dim, chains = 1)` | `(Bridge_Result, ok)`: `log_evidence`, `rel_error`, `iterations`; draws as `Sample_Result.samples` |

| Constant | Value |
|---|---|
| `TTEST_SCALE` | √2/2 (BayesFactor "medium"; "wide" 1, "ultrawide" √2) |
| `CORRELATION_KAPPA` | 1/3 (BayesFactor "medium"; JASP uses 1) |
| `PROPORTION_SCALE` | 1/2 |
| `REGRESSION_SCALE` | √2/4 |
| `ZELLNER_SIOW`, `HYPER_G`, `HYPER_G_N` | `G_Prior{kind, r, a, g}` values: r = √2/4; a = 3; `{kind = .Fixed_g, g = ...}` for a fixed g |

### Linear regression and model averaging

| Procedure | Returns |
|---|---|
| `linear_posterior(x, y, k, prior = Linear_Prior{}, allocator)` | `(Linear_Posterior, ok)`: `mean`, `precision` (Λn), `factor` (L, Λn = L Lᵀ), `scale` (Λn⁻¹), `alpha`, `beta`, `coefficients` (`st.Mv_T`), `variance` (`st.Inverse_Gamma`); x is the n x k design, row-major |
| `linear_posterior_destroy(&post)` | frees it |
| `linear_coefficient(post, j)` | `st.Scaled_T` of β_j |
| `linear_mean_response(post, x_new)`, `linear_predictive(post, x_new)` | `st.Scaled_T` of x_newᵀβ, of a new observation |
| `linear_log_evidence(x, y, k, prior)` | log p(y); NaN for an improper prior |
| `regression_bma(x, y, p, prior = ZELLNER_SIOW, model_prior = BETA_BINOMIAL, options = Bma_Options{}, allocator)` | `(Bma_Result, ok)`: `models`, `inclusion`, `mean`, `sd`, `covariance`, `intercept`, `intercept_sd`, `sigma2`, `visited`, `enumerated`; x is n x p without the intercept |
| `bma_predict(res, x_new)` | `(mean, sd)` of a new observation |
| `bma_median_model(res)` | `u64`: bit j set when predictor j has inclusion probability above 1/2 |
| `bma_destroy(&res)` | frees it |

| Type | Fields |
|---|---|
| `Linear_Prior` | `mean`, `precision` (k x k; nil = flat), `alpha`, `beta`; the zero value is the reference prior p(β, σ²) ∝ 1/σ² |
| `Model_Prior` | `kind` (`.Beta_Binomial`, `.Uniform`, `.Bernoulli`), `a`, `b`, `p`; `BETA_BINOMIAL` (a = b = 1), `UNIFORM_MODELS` |
| `Bma_Options` | `method` (`.Auto`: enumerate up to 20 predictors, `.Enumerate` up to 22, `.Mc3`), `iterations` (20 000), `top` (100; -1 all) |
| `Bma_Model` | `include` (bit mask), `size`, `r2`, `log_bf`, `log_prior`, `probability`, `shrinkage` |

### Meta-analysis and GLMs

| Procedure | Returns |
|---|---|
| `bayes_meta(y, sigma, tau_prior: Scale_Prior, mu_prior = Mu_Prior{}, allocator)` | `(Bayes_Meta, ok)`: `tau`, `mu`, `prediction` (`Meta_Summary`: mean, sd, median, lower, upper), `theta_mean`, `theta_sd`, `log_evidence`, `log_bf_tau`, `log_bf_mu` |
| `bayes_meta_tau_pdf/_cdf/_quantile(m, x or p)` | τ's posterior |
| `bayes_meta_mu_pdf/_cdf/_quantile`, `bayes_meta_predictive_pdf/_cdf/_quantile` | μ's posterior, a new study's effect |
| `bayes_meta_theta_pdf/_cdf/_quantile(m, i, x or p)` | study i's effect |
| `bayes_meta_destroy(&m)` | frees it |
| `bayes_glm(x, y, p, family: Glm_Family, options = Bayes_Glm_Options{}, allocator)` | `(Bayes_Glm, ok)`: `summary` and `draws` of the natural parameters (intercept or cutpoints, slopes from `slope_index`, `sigma_index`, `aux_index`, `aux_slope_index`, `nu_index`, `zi_index` and `zi_slope_index`, `hs_index`, per term `terms[t]`, per smooth term `smooths[t]`), `log_lik` (S x n), `sample`; with `.SMC` `log_evidence` and `log_evidence_se` |
| `bayes_glm_mean(fit, x_new, group = -1, more_groups = nil, zi_new = nil, smooth_new = nil, aux_new = nil, allocator)` | draws of the mean response; -1 is a new group, its effects drawn from N(0, Σ); `zi_new`: π's predictors (with `zi_x`); `smooth_new`: one covariate value per smooth term; `aux_new`: the predictors of σ or φ (with `aux_x`) |
| `bayes_glm_smooth(fit, term, x_grid, allocator)` | draws of one smooth term's f at x_grid, S x len(x_grid) |
| `bayes_glm_probs(fit, x_new, group = -1, more_groups = nil, allocator)` | categorical: draws of the K category probabilities, S x K |
| `bayes_glm_avg_prediction(&fit, set = nil, options = {}, allocator)` | `(Glm_Effect, ok)`: the average prediction over the rows, with the predictors in `set` held at values |
| `bayes_glm_avg_comparison(&fit, from, to, options = {}, allocator)` | `(Glm_Effect, ok)`: the average with `to` minus (`ratio`: over) the average with `from` |
| `bayes_glm_avg_slope(&fit, column, options = {}, allocator)` | `(Glm_Effect, ok)`: the average derivative by one predictor |
| `bayes_glm_avg_prediction_at(&fit, x, options = {}, allocator)` | `(Glm_Effect, ok)`: the average with the rows' predictors replaced by x (rows x p, e.g. from `stats.model_matrix_new`) |
| `bayes_glm_avg_comparison_at(&fit, x_from, x_to, options = {}, allocator)` | `(Glm_Effect, ok)`: the same between two designs |
| `bayes_glm_avg_slope_at(&fit, x_lo, x_hi, h, options = {}, allocator)` | `(Glm_Effect, ok)`: (average at x_hi - average at x_lo) / h |
| `bayes_glm_effect_destroy(&e)` | frees a `Glm_Effect` |
| `bayes_glm_destroy(&fit)` | frees it |
| `bayes_glm_model(x, y, p, family, options, allocator)` | `(Bayes_Glm_Model, ok)`: the model alone; free with `bayes_glm_model_destroy` |
| `bayes_glm_log_density` | its `Log_Density` (data: `^Bayes_Glm_Model`), for `sample`, `laplace`, `bridge_sampling` |
| `bayes_glm_natural(&model, x, allocator)` | the natural parameters at internal parameters x, in the layout of `draws`; `delete` them |
| `bayes_glm_from_df(&df, response, predictors, family, df_options = {}, options = {}, allocator)` | `(Bayes_Glm, Glm_Design, ok)`: the model from columns; free the design with `glm_design_destroy` |
| `glm_design_new(&design, &df, set = nil, fitted_rows = false, allocator)` | `(x, Glm_New_Data, rows, ok)`: other rows for predictions, or the fitted rows with variables set; free with `delete`, `glm_new_data_destroy` |
| `bayes_glm_save(&fit, path)` | `bool`: the sampler's result and the log density at three draws |
| `bayes_glm_load(path, x, y, p, family, options, allocator)` | `(Bayes_Glm, ok)`: the fit, rebuilt from the same data and options; false for another model or a bad file |
| `bayes_glm_param_names(&fit, allocator)` | `[]string` after brms (Intercept, b[j], sigma / phi / shape, hu or zi, sd_t[a], cor_t[a,b], r_t[g,a], s_k_...); delete each and the slice |
| `bayes_glm_draws_frame(&fit, allocator)` | the natural draws as a `core.DataFrame` with those names |
| `glm_parallel_min` | package variable: from this many rows (1024) the likelihood runs in chunks on the threads |
| `bayes_mvreg(y, r, xs, options = {}, allocator)` | `(Bayes_Mvreg, ok)`: r responses (n x r, row-major, NaN = missing) on predictors shared or per response, by NUTS; free with `bayes_mvreg_destroy` |
| `bayes_mvreg_model(y, r, xs, options, allocator)` | `(Bayes_Mvreg_Model, ok)`: the model alone; free with `bayes_mvreg_model_destroy` |
| `bayes_mvreg_log_density` | its `Log_Density` (data: `^Bayes_Mvreg_Model`), for `sample`, `laplace`, `bridge_sampling` |
| `bayes_mvreg_log_likelihood(&model, x)` | the log likelihood at internal parameters x |
| `bayes_mvreg_predict(&fit, xs, new = {}, allocator)` | `(y_rep, ok)`: S x m x r draws of new rows' responses |
| `bayes_mvreg_mean(&fit, xs, new = {}, allocator)` | `(mu, ok)`: S x m x r expected responses |
| `bayes_mvreg_impute(&fit, allocator)` | `(draws, cells)`: S x (missing values) draws given each row's observed responses; cells are row * r + response |
| `bayes_mvreg_from_df(&df, responses, predictors, df_options = {}, options = {}, allocator)` | `(Bayes_Mvreg, Mvreg_Design, ok)`: the model from columns; free the design with `mvreg_design_destroy` |
| `mvreg_design_new(&design, &df, set = nil, allocator)` | `(xs, Mvreg_New_Data, rows, ok)`: other rows for predictions; free with `mvreg_new_destroy(xs, &new)` and `delete(rows)` |
| `bayes_mvreg_param_names(&fit, allocator, design = nil)` | `[]string` after brms (b_y1_Intercept, sigma_y1, rescor__y1__y2, sd_t__y1_Intercept, cor_t__..., r_t__y1[g,Intercept]) |
| `bayes_mvreg_draws_frame(&fit, allocator, design = nil)` | the natural draws as a `core.DataFrame` with those names |

| Type | Fields |
|---|---|
| `Glm_Family` | `.Gaussian`, `.Binomial`, `.Poisson`, `.Negative_Binomial`, `.Gamma`, `.Student_T`, `.Ordinal`, `.Beta`, `.Exponential`, `.Weibull`, `.Lognormal`, `.Zero_Inflated_Poisson`, `.Zero_Inflated_Negative_Binomial`, `.Hurdle_Poisson`, `.Hurdle_Negative_Binomial`, `.Categorical` |
| `Censoring` | `.None`, `.Right`, `.Left`, `.Interval` |
| `Scale_Prior` | `kind` (`.Half_Normal`, `.Half_Cauchy`, `.Half_T`, `.Exponential`, `.Uniform`, `.Gamma` (shape `df`), `.Inverse_Gamma` (shape `df`), `.Improper_Uniform`, `.Jeffreys`), `scale`, `df`; in `bayes_glm` scale 0 is the family's default |
| `Mu_Prior` | `mean`, `sd`; sd = 0 is flat |
| `Coef_Prior` | `kind` (`.Default`, `.Normal`, `.Student_T`, `.Flat`, `.Horseshoe`), `loc`, `scale`, `df`; horseshoe also `global_df`, `slab_df`, `slab_scale` |
| `Glm_Group_Term` | `groups` (0 .. G-1 per row), `no_intercept`, `slopes` (predictor columns) |
| `Glm_Smooth` | `kind` (`.Spline`, `.Gp`), `x` (per row), `k` (Spline: basis dimension, 10; Gp: functions, 20), `c` (Gp: boundary factor, 1.5), `kernel` (Gp: `.Squared_Exponential`, `.Matern12`, `.Matern32`, `.Matern52`) |
| `Glm_Smooth_Index` | `kind`, `lin` (Spline's slope), `sd`, `ls` (Gp's ℓ), `coef`, `k`: positions in `fit.draws` |
| `Glm_Term_Index` | `tau`, `cor` (-1 for one coefficient), `u` (group-major), `d`, `n_groups`, `intercept`, `slopes`, `category` (categorical: the k of η_k the copy enters) |
| `Glm_Df_Options` | `groups`, `terms` (`Glm_Df_Term`: `groups`, `no_intercept`, `slopes` by design column name), `trials`, `offset`, `zi`, `aux` (terms), `smooths` (`Glm_Df_Smooth`: `column`, `smooth`), `censoring`, `y_upper`, `response_levels`, `design` (`stats.Model_Matrix_Options`) |
| `Glm_Design` | `x`, `zi`, `aux` (`stats.Model_Matrix`), `rows`, `response_labels`, `group_columns`, `group_labels`, `smooth_columns` |
| `Glm_Set` | `column`, `value`, `shift` (add the value to the observed one) |
| `Glm_Effect_Options` | `rows` (nil: all), `link`, `no_groups`, `ratio`, `step` (slopes; 0: 1e-4 sd), `prob` (0.95) |
| `Glm_Effect` | `outputs` (1; categorical K, or K-1 on the link scale), `draws` (S x outputs), `summary` (`Draws_Summary` per output) |
| `Bayes_Glm_Options` | `trials`, `offset`, `groups`, `terms`, `prior`, `prior_intercept`, `prior_sigma`, `prior_aux`, `prior_zi` (`st.Beta`), `zi_x`, `zi_p`, `prior_zi_coef`, `aux_x`, `aux_p`, `prior_aux_coef`, `censoring`, `y_upper`, `prior_df`, `prior_tau`, `lkj`, `smooths`, `prior_smooth_sd`, `prior_lengthscale`, `categories`, `sample` (`Sample_Options`) |
| `Mvreg_Family` | `.Gaussian`, `.Student_T` (the multivariate t) |
| `Mvreg_X` | `x` (n x p, row-major, without the intercept), `p` |
| `Mvreg_Group_Term` | `groups` (0 .. G-1 per row), `no_intercept`, `slopes` (the same column of every response's predictors), `separate` (no correlations across responses) |
| `Bayes_Mvreg_Options` | `family`, `groups`, `terms`, `no_rescor`, `prior`, `prior_intercept`, `prior_sigma`, `prior_tau`, `prior_df`, `lkj_rescor`, `lkj`, `sample` (`Sample_Options`) |
| `Mvreg_New_Data` | `groups`: per term, a fitted group, a shared new one (≥ G) or -1 (a new one of its own) per row |
| `Mvreg_Term_Index` | `tau`, `cor` (-1 for one coefficient), `u` (group-major), `d`, `n_groups`, `response` and `column` (-1: intercept) per coefficient, `user_term` |
| `Mvreg_Df_Options` | `predictors` (per response; nil: shared), `groups`, `terms` (`Mvreg_Df_Term`: `groups`, `no_intercept`, `slopes` by design column name, `separate`), `design` (`stats.Model_Matrix_Options`) |
| `Mvreg_Design` | `x` (one `stats.Model_Matrix`, or one per response), `responses`, `rows`, `group_columns`, `group_labels` |

### Predictive checks, model weights and decisions

| Procedure | Returns |
|---|---|
| `bayes_glm_replicate(fit, allocator)` | replicated data sets at the observed data, S x n; `delete` it |
| `bayes_glm_predict(fit, x_new, new = Glm_New_Data{}, allocator)` | `(y_rep, ok)`: new observations, S x m |
| `bayes_glm_prior(x, y, p, family, options, draws = 4000, allocator)` | `(Bayes_Glm, ok)` with draws from the priors; free with `bayes_glm_destroy` |
| `ppc_stat(y, y_rep, stat: Ppc_Stat, data = nil, allocator)` | `(Ppc_Result, ok)`: `observed`, `replicated`, `p_value` = P(T(y_rep) ≥ T(y)); free with `ppc_destroy` |
| `ppc_mean`, `ppc_sd`, `ppc_min`, `ppc_max`, `ppc_zeros` | statistics for `ppc_stat` |
| `loo_pit(y, y_rep, log_lik, r_eff = nil, discrete = false, allocator)` | `(pit, ok)`, one value per observation; `delete` it |
| `sampler_diagnostics(res)` | `Sampler_Diagnostics`: `divergences`, `max_depth_hits`, `min_e_bfmi`, `low_e_bfmi` (chains below 0.3), `ok` |
| `e_bfmi(res, allocator)` | E-BFMI per chain of a NUTS result; `delete` it |
| `sbc(model: Sbc_Model, sims, thin = 1, bins = 0, allocator)` | `(Sbc_Result, ok)`: `ranks` (sims x dim), `max_rank`, `bins`, `chi_square`, `p_value`, `failed`; free with `sbc_destroy` |
| `kfold_split(n, k, allocator)`, `kfold_split_grouped(groups, k, allocator)` | fold of every observation, 0 .. k-1; `delete` it |
| `kfold(folds, fit: Kfold_Fit, data = nil, allocator)` | `(Loo_Result, ok)`; free with `loo_destroy` |
| `loo_model_weights(models: []Loo_Result, method = .Stacking, bootstrap = 0, allocator)` | `(weights, ok)`; methods `.Stacking`, `.Pseudo_BMA_Plus` (1000 draws), `.Pseudo_BMA`; `delete` them |
| `p_direction(draws)` | max(P(> 0), P(< 0)) |
| `rope(draws, lo, hi, prob = 0.95)` | `(share, ok)`: the share of the prob HDI's draws in [lo, hi]; prob = 1 uses all draws |
| `rope_decision(draws, lo, hi, prob = 0.95)` | `(Rope_Decision, share, ok)`: `.Reject`, `.Accept`, `.Undecided` |
| `beta_compare(a, b: st.Beta)`, `gamma_compare(a, b: st.Gamma)` | `(Posterior_Comparison, ok)`: `prob_b_greater`, `loss_a` = E[max(B - A, 0)], `loss_b` = E[max(A - B, 0)] |
| `bayesian_bootstrap_mean(x, draws, allocator)` | draws of the mean; `delete` them |
| `bayesian_bootstrap_weights(n, draws, allocator)` | draws x n Dirichlet(1, ..., 1) weights; `delete` them |

| Type | Fields |
|---|---|
| `Glm_New_Data` | `groups` (the first term's: a fitted group, ≥ G a new shared group, -1 a new group per row; nil = -1), `more_groups` (the further terms'), `trials`, `offset`, `zi_x` (π's predictors, needed with them) |
| `Ppc_Stat` | `proc(y: []f64, data: rawptr) -> f64` |
| `Sbc_Model` | `dim`, `n`, `data`, `prior(theta, data)`, `simulate(theta, y, data)`, `posterior(y, data, allocator) -> (draws S x dim, ok)` |
| `Kfold_Fit` | `proc(train, test: []int, data: rawptr, allocator) -> (log_lik S x len(test), ok)` |

The `plot` package draws them:
- **By chain:** `trace_png` and `rank_png` (one coordinate of a `Sample_Result`'s draws), `autocorrelation_png`.
- **Draws:** `posterior_intervals_png`, `pairs_png` (with divergences), `energy_png`, `posterior_density_png`.
- **Checks:** `ppc_density_png(y, y_rep)` (kernel densities of the data and of 50 replications), `ppc_stat_png(replicated, observed)` (a statistic's histogram with the data's value), `pit_ecdf_png(pit)` and `pareto_k_png(k)`.

`stats.ecdf_band(n, cdf, prob)` gives the simultaneous band of an ECDF: `Ecdf_Band` with `lower`, `upper`, `gamma` (the pointwise level) and `coverage`; free with `ecdf_band_destroy`.

### Prior sensitivity

| Procedure | Returns |
|---|---|
| `powerscale_sensitivity(draws, dim, log_prior, log_lik, options = {}, allocator)` | `(Powerscale_Sensitivity, ok)`: `prior`, `likelihood`, `diagnosis` per coordinate, `k_hat` [prior, likelihood][lower, upper], `k_threshold`; free with `powerscale_sensitivity_destroy` |
| `powerscale_sequence(draws, dim, log_prior, log_lik, lower_alpha = 0.8, steps = 4, allocator)` | `(Powerscale_Sequence, ok)`: `alphas`; per component c and coordinate j at `[c][j * len(alphas) + a]`: `mean`, `sd`, `q05`, `median`, `q95`, `cjs`; `k_hat[c][a]`; free with `powerscale_sequence_destroy` |
| `powerscale_weights(log_component, alpha, allocator)` | `(weights, k_hat, ok)`: normalized PSIS weights; `delete` them |
| `cjs_distance(x, weights)` | the cumulative Jensen-Shannon distance between x and x weighted, in [0, 1] |
| `bayes_glm_log_prior(&fit.model, x)`, `bayes_glm_log_priors(&fit, allocator)` | the log prior of one sampled draw, of every draw |
| `bayes_glm_powerscale(&fit, options = {}, allocator, moment_match = false, mm = {})` | `powerscale_sensitivity` of every natural parameter; with `moment_match`, `powerscale_sensitivity_model` |
| `powerscale_moment_match(model, upars, dim, component, alpha, options = {}, allocator)` | `(Powerscale_Mm, ok)`: `upars`, `draws` (moved), `weights`, `k_hat`, `k_hat_start`, `steps`; free with `powerscale_mm_destroy` |
| `powerscale_sensitivity_model(model, upars, dim, options = {}, mm = {}, allocator)` | as `powerscale_sensitivity`, moment matched where k̂ is too high; `matched[c][a]` |
| `powerscale_sequence_model(model, upars, dim, lower_alpha = 0.8, steps = 4, mm = {}, allocator)` | as `powerscale_sequence`, moment matched where k̂ is too high; `matched[c][a]` |
| `cjs_distance_between(x, y, y_weights = nil)` | the CJS distance between x and y weighted (priorsense's `cjs_dist`) |
| `bayes_glm_powerscale_model(&fit)` | the `Powerscale_Model` of a fit (data: the fit) |

`Powerscale_Options`: `lower_alpha` (0.99), `upper_alpha` (1.01), `threshold` (0.05). `Powerscale_Model`: `log_density`, `log_prior`, `log_lik`, `transform` (nil = the draws), `out_dim`, `data`. `Powerscale_Mm_Options`: `max_iter` (10), `no_cov`, `k_threshold` (0 = `pareto_k_threshold(S)`), `stop_at_threshold`. `Powerscale_Diagnosis`: `.None`, `.Prior_Data_Conflict`, `.Strong_Prior_Weak_Likelihood`. `plot.powerscale_png(alphas, prior, likelihood: Powerscale_Series, path, k_threshold)` draws one coordinate of a sequence.

### Constrained parameters and tensor log densities

| Procedure | Returns |
|---|---|
| `param_layout(params: []Param, allocator)` | `(Param_Layout, ok)`: `slots`, `dim` (unconstrained), `n_values`; free with `param_layout_destroy` |
| `params_constrain(layout, x, values)` | the log Jacobian; fills the values |
| `params_gradient(layout, x, dvalues, grad)` | grad = Jᵀ dvalues + ∇ log Jacobian |
| `params_unconstrain(layout, values, x)` | `ok`: false for values outside their constraint |
| `params_draws(layout, res, allocator)` | a `Sample_Result` of the values; free with `sample_result_destroy` |
| `param_value_index(layout, name)` | the first value of a parameter, or -1 |
| `lkj_cholesky_log_density(L, d, eta, dL = nil)` | the LKJ density of a correlation matrix's Cholesky factor |
| `tensor_log_density` | the `Log_Density` of a `Tensor_Problem{model, data, layout}` |
| `tensor_constrain(layout, x)` | `(values, log_jacobian)` as tensors |
| `tensor_param(layout, p, name)` | a parameter's values, 1 x n |
| `const_row(like, values)`, `const_fill(like, v, n = 1)`, `const_matrix(like, values, rows, cols)` | constant tensors |
| `broadcast(a, n)`, `gather(values, index)` | a 1 x 1 tensor repeated, entries looked up by index |
| `lp_normal`, `lp_lognormal`, `lp_student_t`, `lp_cauchy`, `lp_exponential`, `lp_gamma`, `lp_inv_gamma(y, shape, scale)`, `lp_beta`, `lp_weibull(y, shape, scale)` | log densities summed over a row (y, then the parameters) |
| `lp_normal_lcdf`, `lp_normal_lccdf`, `lp_lognormal_lccdf(y, mu, sigma)`, `lp_weibull_lccdf(y, shape, scale)`, `lp_exponential_lccdf(y, rate)` | log P(Y ≤ y) and log P(Y > y), for censored observations |
| `lp_poisson_log(k, eta)`, `lp_binomial_logit(k, trials, eta)`, `lp_neg_binomial_2_log(k, eta, phi)` | log probabilities of counts |
| `lp_categorical_logit(k, etas: []^Tensor)`, `lp_ordered_logistic(k, eta, cuts)` | categories with one row of logits per category; ordered categories with cutpoints |
| `lp_multi_normal_cholesky(y, d, mu, L)`, `lp_dirichlet(theta, alpha)`, `lp_lkj_cholesky(L, d, eta)` | multivariate normal rows, Dirichlet, LKJ prior |
| `lp_X_pointwise` (all of the above but `lp_dirichlet` and `lp_lkj_cholesky`) | the 1 x n row of the observations' terms |
| `lp_mixture(log_weights, terms)` | the log density of a mixture (section 24) |

| Type | Fields |
|---|---|
| `Param` | `name`, `constraint`, `size`, `lower`, `upper` |
| `Constraint` | `.Real`, `.Positive`, `.Lower`, `.Upper`, `.Interval`, `.Simplex`, `.Ordered`, `.Positive_Ordered`, `.Cholesky_Corr`, `.Cholesky_Cov` |
| `Tensor_Model` | `proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor` |

### Time series

| Procedure | Returns |
|---|---|
| `dlm(y, spec: Dlm_Spec, options = Dlm_Options{}, allocator)` | `(Dlm_Fit, ok)`: `sd` (S x k, `model.components` order), `summary`, `level`, `slope`, `seasonal` (S x n each; nil when absent), `beta` (S x p), `state` (S x states, the last), `sample`; free with `dlm_destroy` |
| `dlm_forecast(&fit, h, x_future = nil, allocator)` | S x h draws of y_n .. y_{n+h-1}; `delete` them |
| `dlm_model(y, spec, allocator)` | `(Dlm_Model, ok)`; free with `dlm_model_destroy` |
| `dlm_log_likelihood(&m, sd, grad = nil)` | the exact diffuse log likelihood; grad by sd |
| `dlm_log_density` | its `Log_Density` over log σ (data: `^Dlm_Model`) |
| `dlm_smooth(&m, sd, allocator)` | `(Dlm_Smoothed, ok)`: `mean` (n x states), `cov` (n x states x states); free with `dlm_smoothed_destroy` |
| `dlm_simulate_states(&m, sd, draws, allocator)` | draws x n x states; `delete` them |
| `dlm_predict(&m, sd, h, x_future = nil, allocator)` | `(mean, variance, ok)` of the forecasts |
| `bayes_changepoints(y, model: Cp_Model, options = Changepoint_Options{}, allocator)` | `(Bayes_Changepoints, ok)`: `log_evidence`, `prob`, `expected_count`, `count`, `map_changes`, `mean`, `sd`; free with `bayes_changepoints_destroy` |
| `bocpd(y, model, options = Bocpd_Options{}, allocator)` | `(Bocpd_Result, ok)`: `p_new`, `map_run`, `mean_run`, `log_predictive`, `forecast_mean`, `forecast_sd`, `log_evidence`; free with `bocpd_destroy` |
| `bocpd_run_lengths(&res, t)` | P(R_t = r \| y_0..y_t), r = 1, 2, ... (with `keep_run_lengths`) |
| `bayes_arma(y, p, q, options = Arma_Options{}, allocator)` | `(Bayes_Arma, ok)`: `draws` (μ, σ, φ, θ at `mean_index`, `sigma_index`, `ar_index`, `ma_index`), `summary`, `log_lik` (one-step-ahead), `sample`; free with `bayes_arma_destroy` |
| `bayes_arma_forecast(&fit, h, allocator)` | S x h draws of the next values on the original scale |
| `bayes_arma_model`, `bayes_arma_log_density`, `bayes_arma_log_likelihood` | the model alone (free with `bayes_arma_model_destroy`), its `Log_Density` (data: `^Bayes_Arma_Model`), the exact log likelihood |
| `bayes_garch(y, p, q, options = Garch_Options{}, allocator)` | `(Bayes_Garch, ok)`: `draws` (μ, ω, α, β, γ, ν at `mean_index`, `omega_index`, `alpha_index`, `beta_index`, `gamma_index`, `nu_index`), `summary`, `log_lik`, `sample`; free with `bayes_garch_destroy` |
| `bayes_garch_volatility(&fit, allocator)` | S x n draws of σ_t |
| `bayes_garch_forecast(&fit, h, allocator)` | `(sigma, y)`: S x h draws each |
| `bayes_garch_model`, `bayes_garch_log_density`, `bayes_garch_log_likelihood` | the model alone (free with `bayes_garch_model_destroy`), its `Log_Density` (data: `^Bayes_Garch_Model`), the log likelihood |

| Type | Fields |
|---|---|
| `Dlm_Spec` | `trend` (`.Local_Level`, `.Local_Linear_Trend`, `.Smooth_Trend`, `.Random_Walk_Drift`, `.Constant`, `.None`), `seasonal` (period), `fixed_seasonal`, `x`, `p`, `priors: [Dlm_Component]Scale_Prior` |
| `Dlm_Component` | `.Irregular`, `.Level`, `.Slope`, `.Seasonal` |
| `Dlm_Options` | `sample` (`Sample_Options`), `prob` |
| `Cp_Model` | `family` (`.Normal`, `.Poisson`, `.Bernoulli`), `normal` (`Normal_Inverse_Gamma`), `rate` (`st.Gamma`), `prob` (`st.Beta`), `hazard` |
| `Changepoint_Options` | `max_count` (10; -1 skips the count distribution) |
| `Bocpd_Options` | `max_run` (0 = exact), `keep_run_lengths` |
| `Arma_Options` | `d`, `no_mean`, `prior_mean`, `prior_sigma`, `pacf_shape` (1), `sample` |
| `Garch_Options` | `gjr`, `dist` (`.Normal`, `.Student_T`), `no_mean`, `prior_mean`, `prior_omega`, `prior_df` (of ν − 2), `dirichlet` (1), `sample` |

### Gaussian processes

| Procedure | Returns |
|---|---|
| `gp_model(x, y, d, terms: []Gp_Term, options = Gp_Options{}, classification = false, allocator)` | `(Gp_Model, ok)`; free with `gp_model_destroy` |
| `gp_param_names(&m)` | the hyperparameters' names, in order (temp) |
| `gp_log_likelihood(&m, th, grad = nil, grad_inducing = nil)` | the exact (REML with a mean basis) log marginal likelihood, VFE's bound or FITC's likelihood; grad by log hyperparameters, grad_inducing (M x d) by the inducing inputs |
| `gp_classify_log_likelihood(&m, th, grad = nil)` | its Laplace approximation for classification |
| `gp_log_density` | the `Log_Density` of the log hyperparameters (data: `^Gp_Model`) |
| `gp_fit_ml(&m, init = nil, map_ = false, allocator)` | `(th, loglik, ok)`: type-II maximum likelihood (or the posterior mode); with `optimize_inducing` it also moves `m.inducing` |
| `gp_predict(&m, th, xs, basis_new = nil, full_cov = false, allocator)` | `(Gp_Prediction, ok)`: `mean`, `var_f`, `var_y`, `prob` (classification), `cov`; free with `gp_prediction_destroy` |
| `gp(x, y, d, terms, options, classification, allocator)` | `(Gp_Fit, ok)`: `params` (S x dim), `summary`, `sample`; free with `gp_destroy` |
| `gp_predict_draws(&fit, xs, basis_new = nil, allocator)` | S x k draws of f (classification: of P(y = 1)); `delete` them |
| `tensor_gp_cov(kernel, dist, n, sd, length, jitter = 1e-8)` | the covariance matrix as a tensor, for latent GPs in tensor models |

| Type | Fields |
|---|---|
| `Gp_Term` | `kernel` (`.Squared_Exponential`, `.Matern12`, `.Matern32`, `.Matern52`, `.Rational_Quadratic`, `.Periodic`, `.Linear`), `ard`, `decay`, `period`, `dims` |
| `Gp_Options` | `mean` (`.Zero`, `.Constant`, `.Linear`, `.Basis`), `basis`, `m`, `priors`, `sample`, `prob`; sparse regression: `approx` (`Gp_Approx`: `.Exact`, `.VFE`, `.FITC`), `inducing` (M x d), `n_inducing` (0 = min(n, 100), by k-means), `jitter` (0 = 1e-8 var(y)), `optimize_inducing` |
| `Gp_Model` (sparse) | `approx`, `inducing` (M x d), `n_inducing`, `jitter` |

`Scale_Prior` also has `.Inverse_Gamma` (shape `df`, scale `scale`).

### Variational inference

| Procedure | Returns |
|---|---|
| `variational(f: Log_Density, data, dim, options = Vi_Options{}, allocator)` | `(Vi_Result, ok)`; free with `vi_destroy` |
| `lbfgs_normal(x, grad, s, y, alpha, allocator)` | `(Lbfgs_Normal, ok)`: N(x + H grad, H) from an L-BFGS history; free with `lbfgs_normal_destroy` |
| `lbfgs_normal_draw(a, u, out)` | out = mean + F u for standard normal u; returns log q(out) |
| `lbfgs_normal_cov(a, out)` | H, dim x dim |
| `lbfgs_diagonal_update(alpha, s, y)` | updates the diagonal in place; false when the pair fails the curvature test |

| `Vi_Options` field | Meaning (zero value) |
|---|---|
| `method` | `.Pathfinder`, `.Meanfield`, `.Fullrank` (Pathfinder) |
| `draws` | draws returned (1000) |
| `init`, `has_gradient`, `serial` | as for `sample` (Pathfinder: uniform(-`init_radius`, `init_radius`) per path; ADVI: zeros) |
| `inits`, `init_radius` | Pathfinder: one start per path, paths x dim (nil); the random starts' radius (2) |
| `iterations` | L-BFGS iterations (1000); stochastic ADVI: gradient steps (10,000) |
| `paths`, `history`, `elbo_draws`, `path_draws`, `no_resample` | Pathfinder: 4, 5, 25, 1000, resampling on |
| `stochastic` | ADVI: Stan's stochastic gradient ascent instead of fixed draws |
| `fixed_draws`, `base_draws`, `tol_grad` | deterministic ADVI: 30 (mean-field) or 200 (full-rank) draws, your own draws, 1e-3 |
| `grad_samples`, `elbo_samples`, `eval_elbo`, `eta`, `adapt_iterations`, `tol_rel_obj` | stochastic ADVI: 1, 100, 100, adapted, 50, 0.01 |

| `Vi_Result` field | Meaning |
|---|---|
| `mean`, `cov` | the normal (Pathfinder: the best path's) |
| `draws` | a `Sample_Result` with one chain; `log_density` holds log p at each draw |
| `log_q` | the approximation's log density at each draw |
| `elbo`, `k_hat`, `converged` | the ELBO estimate, the Pareto k̂, the convergence test |
| `iterations`, `evaluations`, `eta` | work done; stochastic ADVI's step size |
| `path_elbo`, `path_iteration` | Pathfinder: per path, -Inf where a path failed |

### Mixture models

| Procedure | Returns |
|---|---|
| `bayes_mixture(x, dim, options = Mixture_Options{}, allocator)` | `(Mixture_Result, ok)`; free with `mixture_destroy` |
| `mixture_density(r, points, prob = 0.9, allocator)` | `(Mixture_Density{mean, lower, upper}, ok)`: the posterior predictive density and the central band at the rows of points; free with `mixture_density_destroy` |
| `mixture_density_draws(r, points, allocator)` | `(dens, ok)`: every draw's density, S x m |
| `mixture_relabel(r, max_iter = 100)` | `(passes, ok)`: Stephens' relabeling of a finite mixture, in place |
| `mixture_classify(r, allocator)` | `(probs, ok)`: P(z_i = k), n x K, the mean over draws |
| `lp_mixture(log_weights, terms)`, `lp_mixture_pointwise` | Σ_i log Σ_k w_k p_k(y_i), or its 1 x n terms |

| `Mixture_Options` field | Meaning (zero value) |
|---|---|
| `kind` | `.Finite` or `.Dirichlet_Process` (finite) |
| `components` | K of a finite mixture (required) |
| `prior` | `Mixture_Prior{mean, kappa, nu, psi, alpha, alpha_shape, alpha_rate}` (mclust's default prior; α = 1; α fixed) |
| `chains`, `warmup`, `draws` | 4, 1000 (-1: none), 1000 per chain |
| `co_clustering`, `serial` | accumulate the n x n co-clustering matrix; one thread |

| `Mixture_Result` field | Meaning |
|---|---|
| `offsets` | S + 1: draw s has the components `offsets[s] ..< offsets[s+1]` |
| `weights`, `means`, `covariances` | per component: w, μ (dim values), Σ (dim x dim) |
| `rest_weight`, `occupied`, `alpha` | per draw: the DP's unoccupied mass, the occupied components, α |
| `log_lik`, `log_likelihood` | S x n pointwise log-likelihoods and their sums per draw |
| `co_clustering`, `prior`, `data` | P(z_i = z_j); the prior used; a copy of x |
