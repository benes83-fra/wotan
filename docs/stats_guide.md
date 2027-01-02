# Statistics guide (`stats`)

The `stats` package holds classical statistics:
- **Probability distributions** and the special functions behind them: densities, cumulative probabilities and their tails, quantiles, moments and random draws for 28 distributions, among them the noncentral t, chi-squared and F, the Weibull, the extreme value distributions, the hypergeometric and the beta-binomial; densities, moments and draws of the Dirichlet, multivariate normal and t, Wishart and inverse Wishart distributions.
- **Descriptive statistics:** quantiles of all nine types, skewness and kurtosis with their standard errors, the empirical distribution function, weighted means and variances, and one-call summaries of samples and DataFrame columns.
- **Fitting distributions:** maximum likelihood estimates with standard errors for 18 distributions, and probability (Q-Q) plots.
- **Hypothesis tests:** t- and z-tests, tests and intervals for proportions, chi-squared and Fisher's exact test, rank tests, Kolmogorov-Smirnov and normality tests, tests for equal variances, correlation tests, and corrections for multiple testing.
- **Analysis of variance:** one-way ANOVA (classical, Welch, Brown-Forsythe), factorial ANOVA with Type I, II or III sums of squares, effect sizes, and Tukey's HSD, Games-Howell and Dunnett comparisons.
- **Paired and repeated measures:** sign test, McNemar, Bowker and marginal homogeneity tests for paired categories, Cochran's Q, Friedman's test with Kendall's W, Page's trend test, and repeated-measures ANOVA with Mauchly's test and Greenhouse-Geisser and Huynh-Feldt corrections.
- **Agreement and resampling:** Cohen's kappa (also weighted), Fleiss' kappa, Krippendorff's alpha, Dunn's post-hoc test, permutation tests with any statistic, and bootstrap confidence intervals (BCa, percentile, basic).
- **Kernel density estimation:** nine kernels, R's bandwidth rules (Silverman, Scott, Sheather-Jones, cross-validation), densities, tails and draws, and multivariate Gaussian estimates.
- **Generalized linear models:** Gaussian, binomial, Poisson, gamma, inverse Gaussian and negative binomial regression with any of eight links, offsets, likelihood-ratio tests and a summary table.
- **Quantile, robust, ordinal and multinomial regression:** exact quantile regression with R's standard errors, M-estimation with four ψ functions, ordered logit, probit and other cumulative link models, and the multinomial logit.
- **Count, censored, bounded, survival and clustered regression:** zero-inflated and hurdle count models, Tobit, beta regression, parametric survival (accelerated failure time) models with right, left and interval censoring, and generalized estimating equations.
- **Survival analysis:** Kaplan-Meier and Nelson-Aalen curves with confidence intervals, log-rank tests with several weightings, Cox proportional hazards regression with time-varying covariates, case weights and robust variances, Cox residuals and the test of proportional hazards, and competing risks: cumulative incidence, Gray's test and Fine-Gray regression.
- **Mixed models:** regression for grouped data with random intercepts and slopes; linear models fitted by REML or ML, binomial and Poisson models (GLMMs) by the Laplace approximation or adaptive quadrature.
- **Effect sizes and equivalence tests:** standardized mean differences, η², ω² and ε², Cramér's V, odds ratios, risk ratios and risk differences, all with confidence intervals; equivalence tests (TOST) for means and proportions.
- **Stratified tables and robust statistics:** the Cochran-Mantel-Haenszel and Breslow-Day tests; trimmed means and Yuen's tests, the MAD, Qn and Sn scale estimators, and Huber and Tukey M-estimators.
- **Meta-analysis:** fixed- and random-effects models with seven estimators of the between-study variance, meta-regression, subgroups, effect sizes from summary data, Mantel-Haenszel and Peto pooling, tests for small-study effects, trim-and-fill, forest and funnel plots.
- **Power analysis:** power and sample size for t-, z-, ANOVA, chi-squared and F tests, solving for whichever quantity is missing.
- **Multivariate statistics:** multivariate normal and t probabilities, Hotelling's T² (also with unequal covariances), MANOVA with all four statistics, Box's M, the Mardia, Henze-Zirkler and Royston tests of multivariate normality, and Bartlett's test of sphericity; principal components, factor rotations, maximum-likelihood factor analysis, canonical correlation, linear discriminant analysis, hierarchical clustering, Cronbach's alpha and intraclass correlations.
- **Smoothing:** lowess, local regression (loess) with standard errors and tests, B-spline and natural spline bases for regressions, smoothing splines with the smoothness chosen by cross-validation, and generalized additive models.
- **Diagnostics, nonlinear regression and model selection:** influence measures and variance inflation factors for GLMs, nonlinear least squares with profile confidence intervals, single-term deletions and additions, stepwise selection by AIC or BIC, and information criteria for any model.
- **Inference on fitted models:** standard errors and intervals for predictions, robust (sandwich) covariances, Wald tests of linear hypotheses, contrasts with multiplicity adjustment, estimated marginal means, and Box-Cox and Yeo-Johnson transformations.
- **Trends and extremes:** the Mann-Kendall test (also seasonal, and with the Hamed-Rao correction for autocorrelation), Sen's slope with its interval, Pettitt's change-point test, multiple change points (PELT, binary segmentation; R's changepoint) and structural breaks in regression (R's strucchange), GEV return levels with delta-method and profile-likelihood intervals, GEV regression with covariates in the location and scale, and peaks over threshold (threshold diagnostics, declustering, the extremal index, GPD return levels).
- **Spectral analysis:** raw and smoothed periodograms (R's `spec.pgram`), autoregressive spectra (`spec.ar`), Welch's method, cross spectra with coherency and phase, Fisher's g and the cumulative periodogram test, on an FFT of any length (`wotan/fft`).

All of it matches scipy.stats, statsmodels and R, at their accuracy or better.

## Contents

1. [Setup](#1-setup)
2. [Distributions as values](#2-distributions-as-values)
3. [Continuous distributions](#3-continuous-distributions)
4. [Discrete distributions](#4-discrete-distributions)
5. [Tails and quantiles](#5-tails-and-quantiles)
6. [Random draws](#6-random-draws)
7. [Special functions](#7-special-functions)
8. [Fitting distributions and probability plots](#8-fitting-distributions-and-probability-plots)
9. [Descriptive statistics](#9-descriptive-statistics)
10. [Hypothesis tests: conventions](#10-hypothesis-tests-conventions)
11. [Means](#11-means)
12. [Proportions and counts](#12-proportions-and-counts)
13. [Rank tests](#13-rank-tests)
14. [Distribution and normality tests](#14-distribution-and-normality-tests)
15. [Variances and correlation](#15-variances-and-correlation)
16. [Multiple testing](#16-multiple-testing)
17. [Tests on DataFrame columns](#17-tests-on-dataframe-columns)
18. [Analysis of variance](#18-analysis-of-variance)
19. [Paired and matched outcomes](#19-paired-and-matched-outcomes)
20. [Repeated measures](#20-repeated-measures)
21. [Agreement between raters and Dunn's test](#21-agreement-between-raters-and-dunns-test)
22. [Permutation tests and the bootstrap](#22-permutation-tests-and-the-bootstrap)
23. [Kernel density estimation](#23-kernel-density-estimation)
24. [Generalized linear models](#24-generalized-linear-models)
25. [Survival analysis](#25-survival-analysis)
26. [Linear and generalized linear mixed models](#26-linear-and-generalized-linear-mixed-models)
27. [Effect sizes with confidence intervals](#27-effect-sizes-with-confidence-intervals)
28. [Equivalence tests](#28-equivalence-tests)
29. [Stratified 2 x 2 tables](#29-stratified-2-x-2-tables)
30. [Robust statistics](#30-robust-statistics)
31. [Meta-analysis](#31-meta-analysis)
32. [Power analysis](#32-power-analysis)
33. [Multivariate statistics](#33-multivariate-statistics)
34. [Quantile, robust, ordinal and multinomial regression](#34-quantile-robust-ordinal-and-multinomial-regression)
35. [Count, censored, bounded, survival and clustered regression](#35-count-censored-bounded-survival-and-clustered-regression)
36. [Survival analysis II: time-varying covariates, diagnostics and competing risks](#36-survival-analysis-ii-time-varying-covariates-diagnostics-and-competing-risks)
37. [Smoothing: lowess, loess, splines and additive models](#37-smoothing-lowess-loess-splines-and-additive-models)
38. [Regression diagnostics, nonlinear least squares and model selection](#38-regression-diagnostics-nonlinear-least-squares-and-model-selection)
39. [Inference on fitted models: predictions, robust covariances, hypotheses, power transformations](#39-inference-on-fitted-models-predictions-robust-covariances-hypotheses-power-transformations)
40. [Multivariate statistics II: components, factors, discriminants, clusters and reliability](#40-multivariate-statistics-ii-components-factors-discriminants-clusters-and-reliability)
41. [Trends, change points and extremes](#41-trends-change-points-and-extremes)
42. [Spectral analysis](#42-spectral-analysis)
43. [Accuracy and validation](#43-accuracy-and-validation)
44. [Quick reference](#44-quick-reference)

## 1. Setup

```odin
import st "wotan/stats"
import "core:fmt"
```

The distributions and special functions allocate nothing except `sample` and the means and covariances of the multivariate distributions, which return slices to `delete`. The tests take slices and return their results by value; their scratch memory comes from `context.temp_allocator` and is released before they return. The fits of section 8 return their results by value, while its probability plots return memory to free. Otherwise only `p_adjust`, the DataFrame helpers of section 17, the ANOVA tables, Tukey's HSD, Games-Howell and Dunnett results (section 18), `paired_table` (section 19), the repeated-measures ANOVA results (section 20), Dunn's test (section 21), the permutation and bootstrap results when they keep their distributions (section 22), the density estimates and the slices from `kde_evaluate`, `kde_grid`, `kde_sample` and `gaussian_kde_sample` (section 23), the GLM results and design matrices (section 24) and the regressions of sections 34 and 35, the survival results (sections 25 and 36), the mixed model results (section 26) and, in section 31, the effect sizes, meta-regressions, predictions, subgroups, trim-and-fill and leave-one-out results return memory to free. The power calculations of section 32 allocate nothing. Of section 9, `quantiles`, `ecdf`, `ecdf_band` and `describe_from_df` return memory to free; of section 38, the residuals, influence measures, VIF results, `nls` fits and profile limits, term tables and step results; of section 39, the predictions, robust covariances, term tables, contrast results, marginal means and transformed values; of section 41, the seasonal Mann-Kendall and GEV regression results.

## 2. Distributions as values

A distribution is a struct of its parameters, such as `st.Student_T{df = 24}` or `st.Binomial{n = 50, p = 0.1}`. The procedures take it as their first argument. Each one exists under the distribution's name (`st.student_t_cdf(d, x)`) and in a group that takes any distribution (`st.cdf(d, x)`):

```odin
t := st.Student_T{df = 24}
fmt.printf("t(24): 97.5%% quantile %.6f, P(T > 2.8) = %.6g\n", st.ppf(t, 0.975), st.sf(t, 2.8))
chi := st.Chi_Squared{df = 10}
fmt.printf("chi-squared(10): P(X > 35) = %.6g, 95%% quantile %.6f\n", st.sf(chi, 35), st.ppf(chi, 0.95))

z := st.STANDARD_NORMAL
fmt.printf("normal: P(Z > 9) = %.6g, 1 - cdf(9) = %.6g\n", st.sf(z, 9), 1 - st.cdf(z, 9))
fmt.printf("normal: isf(1e-12) = %.6f\n", st.isf(z, 1e-12))

b := st.Binomial{n = 50, p = 0.1}
fmt.printf(
    "binomial(50, 0.1): P(X = 5) = %.6f, P(X <= 2) = %.6f, P(X > 10) = %.6g, median %v\n",
    st.pmf(b, 5), st.cdf(b, 2), st.sf(b, 10), st.ppf(b, 0.5),
)

r := rand.create(42)    // import "core:math/rand"
context.random_generator = rand.default_random_generator(&r)
draws := st.sample(st.Gamma{shape = 2, scale = 3}, 4)
defer delete(draws)
fmt.printf("gamma(2, 3): mean %v, variance %v, draws %.4f\n", st.mean(st.Gamma{2, 3}), st.variance(st.Gamma{2, 3}), draws)
```

```
t(24): 97.5% quantile 2.063899, P(T > 2.8) = 0.00496459
chi-squared(10): P(X > 35) = 0.000124865, 95% quantile 18.307038
normal: P(Z > 9) = 1.12859e-19, 1 - cdf(9) = 0
normal: isf(1e-12) = 7.034484
binomial(50, 0.1): P(X = 5) = 0.184925, P(X <= 2) = 0.111729, P(X > 10) = 0.0093546, median 5
gamma(2, 3): mean 6, variance 18, draws [2.9354, 5.5070, 0.4553, 3.7636]
```

scipy gives the same values for every line but the draws, which depend on the generator.

The procedures of every distribution:

| Procedure | Result |
|---|---|
| `pdf(d, x)`, `logpdf(d, x)` | the density and its logarithm (continuous) |
| `pmf(d, k)`, `logpmf(d, k)` | the probability of the value k and its logarithm (discrete) |
| `cdf(d, x)` | P(X ≤ x) |
| `sf(d, x)` | P(X > x), the survival function, computed directly, not as 1 - cdf |
| `ppf(d, p)` | the quantile: the x with cdf(x) = p |
| `isf(d, q)` | the inverse of sf: the x with sf(x) = q |
| `mean(d)`, `variance(d)` | the moments |
| `random(d)`, `sample(d, n)` | one draw, or a slice of n draws |

Invalid parameters, such as a standard deviation of 0, and probabilities outside [0, 1] give NaN, as in scipy. The log densities are `-Inf` outside the support.

For the normal distribution there are also the logarithms of the tails:
- **`normal_logcdf(d, x)`, `normal_logsf(d, x)`:** log P(X ≤ x) and log P(X > x), as scipy's `norm.logcdf` and `norm.logsf`. They keep full relative accuracy far into both tails: -50,000,010.13 at 10,000 sds below the mean, and -2.75e-89 at 20 sds above, where log(cdf) rounds to 0.
- **`log1pexp(x)`:** log(1 + eˣ), the softplus function, without overflow for large x or loss of digits for very negative x.

## 3. Continuous distributions

| Struct | Parameters | Support | scipy.stats equivalent |
|---|---|---|---|
| `Normal` | `mu`, `sigma` > 0; `STANDARD_NORMAL` is {0, 1} | all reals | `norm(mu, sigma)` |
| `Log_Normal` | `mu`, `sigma` > 0: the distribution of e^X for X normal | x > 0 | `lognorm(sigma, scale = e^mu)` |
| `Student_T` | `df` > 0 (`+Inf` gives the standard normal) | all reals | `t(df)` |
| `Chi_Squared` | `df` > 0 | x ≥ 0 | `chi2(df)` |
| `Fisher_F` | `d1`, `d2` > 0 | x ≥ 0 | `f(d1, d2)` |
| `Gamma` | `shape` > 0, `scale` > 0 (the rate is 1 / scale) | x ≥ 0 | `gamma(shape, scale = scale)` |
| `Beta` | `a`, `b` > 0 | 0 ≤ x ≤ 1 | `beta(a, b)` |
| `Exponential` | `rate` > 0 | x ≥ 0 | `expon(scale = 1 / rate)` |
| `Uniform` | `low` < `high` | low ≤ x ≤ high | `uniform(low, high - low)` |
| `Cauchy` | `loc`, `scale` > 0 | all reals | `cauchy(loc, scale)` |
| `Laplace` | `loc`, `scale` > 0: density e^(-\|x - loc\| / scale) / (2 scale) | all reals | `laplace(loc, scale)` |
| `Logistic` | `loc`, `scale` > 0 | all reals | `logistic(loc, scale)` |
| `Gumbel` | `loc`, `scale` > 0: the largest-value extreme value distribution | all reals | `gumbel_r(loc, scale)` |
| `Weibull` | `shape` > 0, `scale` > 0: cdf 1 - e^(-(x/scale)^shape) | x ≥ 0 | `weibull_min(shape, scale = scale)` |
| `Gen_Extreme` | `shape` ξ, `loc`, `scale` > 0: cdf e^(-(1 + ξz)^(-1/ξ)), z = (x - loc) / scale | 1 + ξz > 0 | `genextreme(-shape, loc, scale)` |
| `Pareto` | `shape` > 0, `scale` > 0: sf (scale / x)^shape | x ≥ scale | `pareto(shape, scale = scale)` |
| `Gen_Pareto` | `shape` ξ, `loc`, `scale` > 0: sf (1 + ξz)^(-1/ξ) | z ≥ 0 (and z ≤ -1/ξ for ξ < 0) | `genpareto(shape, loc, scale)` |
| `Inverse_Gamma` | `shape` a > 0, `scale` b > 0: 1/X for X ~ Gamma{a, 1/b} | x > 0 | `invgamma(a, scale = b)` |
| `Scaled_T` | `df` > 0 (`+Inf` gives the normal), `loc`, `scale` > 0: loc + scale T | all reals | `t(df, loc, scale)` |
| `Studentized_Range` | `k` > 1 groups, `df` > 0 (`+Inf` allowed) | x ≥ 0 | `studentized_range(k, df)`; `cdf`, `sf`, `ppf` and `isf` only |
| `Noncentral_T` | `df` > 0 (`+Inf` gives the normal with mean nc), noncentrality `nc` (any real) | all reals | `nct(df, nc)` |
| `Noncentral_Chi_Squared` | 0 < `df` ≤ 1e15, 0 ≤ `nc` ≤ 1e15 | x ≥ 0 | `ncx2(df, nc)` |
| `Noncentral_F` | `d1`, `d2` > 0, 0 ≤ `nc` ≤ 1e15 | x ≥ 0 | `ncf(d1, d2, nc)` |

Degrees of freedom and shapes may be any positive real, not only integers. A density that is infinite at the edge of its support, such as Gamma or Weibull with shape below 1 at 0, is `+Inf` there.

The extreme value distributions:
- **`Gen_Extreme`** is the distribution of block maxima, such as annual maximum floods or sea levels. Shape 0 is the Gumbel distribution. A positive shape gives the heavy-tailed Fréchet type, bounded below at loc - scale/ξ, and a negative shape the Weibull type, bounded above there.
- **`Gen_Pareto`** is the distribution of the excesses over a high threshold (peaks over threshold). Shape 0 is the exponential distribution.
- **Sign convention.** Both use the shape convention of R (evd, extRemes) and of extreme value theory. scipy's `genextreme` uses the opposite sign (c = -ξ); its `genpareto` uses the same one.
- **Shapes near 0.** All of their formulas are evaluated through log1p and expm1, so a shape of 1e-9 gives the Gumbel or exponential values to full precision.
- **Moments.** The GEV and Weibull means and variances use a series for log Γ(1 + t). Γ(1 + 2t) - Γ(1 + t)² loses most of its digits for a Weibull with a large shape or a GEV with a shape near 0; the series does not.

```odin
w := st.Weibull{shape = 2, scale = 3}
fmt.printf("Weibull(2, 3): P(X > 10) = %.6g, median %.6f, mean %.6f\n", st.sf(w, 10), st.ppf(w, 0.5), st.mean(w))
g := st.Gen_Extreme{shape = 0.2, loc = 0, scale = 1}
fmt.printf("GEV(0.2): 100-year level isf(0.01) = %.6f, lower end of the support %.1f\n", st.isf(g, 0.01), st.ppf(g, 0))
c := st.Cauchy{loc = 0, scale = 1}
fmt.printf("Cauchy: P(X < -1e10) = %.6g, mean %v\n", st.cdf(c, -1e10), st.mean(c))
```

```
Weibull(2, 3): P(X > 10) = 1.49453e-05, median 2.497664, mean 2.658681
GEV(0.2): 100-year level isf(0.01) = 7.546826, lower end of the support -5.0
Cauchy: P(X < -1e10) = 3.1831e-11, mean NaN
```

Where a moment does not exist, `mean` and `variance` follow scipy:
- **`+Inf` where the integral diverges:**
  - the mean of t with df ≤ 1 and the variance of t with 1 < df ≤ 2;
  - F's mean for d2 ≤ 2 and variance for d2 ≤ 4;
  - the Pareto mean for shape ≤ 1 and variance for shape ≤ 2;
  - the GEV and generalized Pareto mean for shape ≥ 1 and variance for shape ≥ 1/2.
- **NaN where it is undefined:** the variance of t with df ≤ 1, and both moments of the Cauchy distribution.

`Inverse_Gamma` and `Scaled_T` are the posteriors of a normal variance and mean in the [Bayesian guide](bayes_guide.md). The inverse gamma's mean is `+Inf` for shape ≤ 1 and its variance for shape ≤ 2; `Scaled_T`'s moments are those of t, scaled.

The noncentral distributions are those of the t, chi-squared and F statistics when the null hypothesis is false, and the power calculations of section 32 are built on them. With `nc = 0` each is the central distribution. Their mean and variance are NaN where they do not exist (the mean of the noncentral t for df ≤ 1, its variance for df ≤ 2, the noncentral F's mean for d2 ≤ 2 and variance for d2 ≤ 4), as in scipy. A cdf or sf takes 1 to 100 µs, a quantile up to a few milliseconds; the cost grows with the noncentrality, to milliseconds and seconds at nc = 1e6.

## 4. Discrete distributions

| Struct | Parameters | Values | scipy.stats equivalent |
|---|---|---|---|
| `Binomial` | `n` ≥ 0 trials (int), success probability `p` | 0 .. n | `binom(n, p)` |
| `Poisson` | mean `lambda` ≥ 0 | 0, 1, 2, ... | `poisson(lambda)` |
| `Negative_Binomial` | `n` > 0 successes (any real), success probability `p` | the failures before the n-th success | `nbinom(n, p)` |
| `Geometric` | success probability 0 < `p` ≤ 1 | the trials up to and including the first success: 1, 2, ... | `geom(p)` |
| `Hypergeometric` | `population`, `successes`, `draws` (ints) | the successes among `draws` items drawn without replacement: max(0, draws - population + successes) .. min(draws, successes) | `hypergeom(population, successes, draws)` |
| `Beta_Binomial` | `n` ≥ 0 trials (int), shapes `a`, `b` > 0 | the successes in n trials whose success probability is drawn from Beta(a, b): 0 .. n | `betabinom(n, a, b)` |

The value is passed as an `f64`. `pmf` of a non-integer is 0, and `cdf` and `sf` round the value down, so `cdf(d, 2.5)` is `cdf(d, 2)`. The probabilities use Loader's saddle-point form, as R does. It keeps full precision where the factorials of the textbook formula overflow or cancel, for example for a binomial with ten million trials.

`ppf(d, p)` is the smallest k with `cdf(k) ≥ p`, and `isf(d, q)` the smallest k with `sf(k) ≤ q`, both as in scipy. So `ppf(d, 0)` is one below the smallest value: -1 for most, 0 for the geometric. `ppf(d, 1)` is the largest value: n for the binomial, min(draws, successes) for the hypergeometric, and `+Inf` for the unbounded distributions. Quantiles are returned as `f64` for that reason.

For the number of failures before the first success, use `Negative_Binomial{1, p}` instead of `Geometric`. The hypergeometric probabilities are R's: the pmf from Loader's binomial terms, and each tail summed from its own end. The beta-binomial's pmf is scipy's combination of log beta functions, and each of its tails is also summed from its own end; it is the predictive distribution of a binomial count under a beta prior.

```odin
h := st.Hypergeometric{population = 52, successes = 4, draws = 5}
fmt.printf("aces in a poker hand: P(none) = %.6f, P(at least 2) = %.6f\n", st.pmf(h, 0), st.sf(h, 1))
geo := st.Geometric{p = 1.0 / 6}
fmt.printf("rolls until a six: mean %v, P(more than 10) = %.6f\n", st.mean(geo), st.sf(geo, 10))
```

```
aces in a poker hand: P(none) = 0.658842, P(at least 2) = 0.041684
rolls until a six: mean 6, P(more than 10) = 0.161506
```

### Multivariate distributions

Five distributions of vectors and matrices, the priors and posteriors of the multivariate models in the [Bayesian guide](bayes_guide.md):

| Struct | Parameters | Values | scipy.stats equivalent |
|---|---|---|---|
| `Dirichlet` | `alpha`: k ≥ 2 concentrations > 0 | probabilities x_1 .. x_k ≥ 0 that sum to 1 | `dirichlet(alpha)` |
| `Mv_Normal` | `mean` (d values), `cov` (d x d) | d-vectors | `multivariate_normal(mean, cov)` |
| `Mv_T` | `df` > 0 (`+Inf` gives the normal), `loc`, `scale` (d x d) | d-vectors | `multivariate_t(loc, scale, df)` |
| `Wishart` | `df` > p - 1, `scale` (p x p) | p x p positive definite matrices | `wishart(df, scale)` |
| `Inverse_Wishart` | `df` > p - 1, `scale` (p x p) | p x p positive definite matrices | `invwishart(df, scale)` |

Matrices are row-major slices and must be symmetric and positive definite. The structs hold slices they do not own: they view your data, and there is nothing to free.

| Procedure | Result |
|---|---|
| `pdf(d, x)`, `logpdf(d, x)` | the density at a vector or matrix x: NaN for invalid parameters, -Inf outside the support (off the simplex, or a matrix that is not positive definite) |
| `random(d, out)` | fills `out` with one draw; false for invalid parameters |
| `sample(d, n)` | n draws in one row-major block (n x d values, or n x p x p), and ok |
| `dirichlet_mean`, `dirichlet_covariance`, `wishart_mean`, `inverse_wishart_mean` | allocated slices |
| `log_multigamma(a, p)` | log Γ_p(a), the multivariate gamma function of the Wishart densities (scipy's `multigammaln`) |

```odin
dir := st.Dirichlet{alpha = []f64{2, 3, 5}}
m := st.dirichlet_mean(dir)
defer delete(m)
fmt.printf("Dirichlet(2, 3, 5): mean %v, density at (0.2, 0.3, 0.5) %.6f\n", m, st.pdf(dir, []f64{0.2, 0.3, 0.5}))

cov := []f64{4, 1.2, 1.2, 1} // 2 x 2, row-major
mvn := st.Mv_Normal{mean = []f64{0, 0}, cov = cov}
fmt.printf("normal: log density at (1, 1) %.6f\n", st.logpdf(mvn, []f64{1, 1}))
mvt := st.Mv_T{df = 5, loc = []f64{0, 0}, scale = cov}
fmt.printf("t(5): log density at (1, 1) %.6f\n", st.logpdf(mvt, []f64{1, 1}))

w := st.Wishart{df = 10, scale = cov}
draws, _ := st.sample(w, 20_000) // 20 000 matrices, each 2 x 2 row-major
defer delete(draws)
avg: [4]f64
for i in 0 ..< 20_000 {for j in 0 ..< 4 {avg[j] += draws[i * 4 + j] / 20_000}}
wm := st.wishart_mean(w)
defer delete(wm)
fmt.printf("Wishart(10): mean %v, average of draws %.2f\n", wm, avg)
```

```
Dirichlet(2, 3, 5): mean [0.2, 0.3, 0.5], density at (0.2, 0.3, 0.5) 8.505000
normal: log density at (1, 1) -2.815693
t(5): log density at (1, 1) -2.955109
Wishart(10): mean [40, 12, 12, 10], average of draws [40.20, 12.11, 12.11, 10.08]
```

Probabilities of rectangles under the multivariate normal and t are `mvn_probability` and `mvt_probability` (section 33).

## 5. Tails and quantiles

`1 - cdf(x)` loses its digits once cdf(x) is close to 1. In the example above, P(Z > 9) is 1.1e-19, while `1 - cdf(9)` gives 0. `sf` computes the upper tail directly, and `isf` inverts it, so p-values and critical values keep their full relative precision down to 1e-300:

```odin
st.sf(st.Chi_Squared{df = 5}, 100)      // 5.4e-20: a test statistic far out in the tail
st.isf(st.Student_T{df = 30}, 1e-300)   // 5.0e10
st.ppf(st.Normal{0, 1}, 1e-300)         // -37.047096
```

The same applies to quantiles near 1. Pass the upper-tail probability to `isf` rather than `ppf(d, 1 - q)`, because `1 - q` rounds when q is small.

A quantile beyond the range of `f64` is `±Inf`. An example is the 1e-300 quantile of t with 0.3 degrees of freedom, about -10^1000.

## 6. Random draws

`random(d)` draws one value and `sample(d, n)` a slice of n values: `f64` for the continuous distributions and `int` for the discrete ones. They use `context.random_generator`, so a seeded generator (`rand.create(seed)`, as in the example) gives the same draws on every run. Invalid parameters give NaN, or -1 for the discrete distributions.

| Distribution | Method |
|---|---|
| normal, log-normal | `core:math/rand`'s normal |
| gamma | Marsaglia and Tsang's method; shapes below 1 by multiplying with U^(1/shape) |
| chi-squared, beta, t, F | from gammas and normals |
| exponential, uniform, Cauchy, Laplace, logistic, Gumbel, Weibull, GEV, Pareto, generalized Pareto | inversion of the cdf |
| geometric | inversion: ⌈log U / log(1 - p)⌉ |
| hypergeometric | inversion: the quantile of a uniform draw |
| Poisson | multiplying uniforms for a mean below 10, Hörmann's PTRS above |
| binomial | inversion for n·min(p, 1 - p) below 10, Hörmann's BTRS above |
| negative binomial | a Poisson draw with a gamma-distributed mean |
| noncentral t, chi-squared, F | from normals, gammas and a Poisson draw of the mixture index |
| inverse gamma, scaled t | 1 / gamma; loc + scale t |
| beta-binomial | a binomial draw with a beta-distributed success probability |
| Dirichlet | gamma draws, normalized on the log scale (concentrations far below 1 do not underflow) |
| multivariate normal and t | L z with L the Cholesky factor, divided by sqrt(W / df) with W chi-squared for t |
| Wishart, inverse Wishart | Bartlett's decomposition; the inverse Wishart inverts a Wishart draw with the inverse scale |

A draw takes 12 to 130 ns.

## 7. Special functions

The distributions are built on these functions, which are public:

| Procedure | Function | scipy.special |
|---|---|---|
| `gamma_p(a, x)`, `gamma_q(a, x)`, `gamma_pq(a, x)` | the regularized incomplete gamma functions P and Q = 1 - P, each computed directly | `gammainc`, `gammaincc` |
| `gamma_p_inv(a, p)`, `gamma_q_inv(a, q)` | their inverses in x | `gammaincinv`, `gammainccinv` |
| `beta_inc(a, b, x)`, `beta_inc_c(a, b, x)` | the regularized incomplete beta function I_x(a, b) and 1 - I_x(a, b) | `betainc` |
| `beta_inc_pair(a, b, x, y)` | both at once, with y = 1 - x given exactly | |
| `beta_inc_inv(a, b, p)`, `beta_inc_inv_pair(a, b, p, q)` | the x with I_x(a, b) = p; the pair form also returns 1 - x | `betaincinv` |
| `log_beta(a, b)`, `log_gamma(x)` | log B(a, b) and log Γ(x) | `betaln`, `gammaln` |
| `expm1(x)`, `log1pmx(x)` | e^x - 1 and log(1 + x) - x, accurate near 0 | `expm1` |
| `erf_inv(y)`, `erfc_inv(y)` | the inverse error functions | `erfinv`, `erfcinv` |
| `digamma(x)`, `trigamma(x)` | ψ(x) = d/dx log Γ(x) and its derivative ψ'(x), for any x but the poles 0, -1, -2, ... | `digamma`, `polygamma(1, x)` |

The error function and the gamma function are Odin's (`math.erf`, `math.erfc`, `math.lgamma`).

The incomplete gamma function uses its series below x = a + 1 and a continued fraction above it. For small a and x, it uses the series for Q directly. The incomplete beta function uses a power series where b·x ≤ 1 and otherwise the continued fraction of Didonato and Morris, which Boost also uses. Each computes the tail that is below the mean directly and the other as its complement. For large parameters, the factors x^a e^-x / Γ(a) and x^a (1-x)^b / B(a, b) go through Stirling's series and log1p, so they keep their precision for parameters in the millions. The inverses are Newton iterations on the logarithm of the smaller tail probability, with bisection as a fallback.

The normal quantile is Acklam's approximation with one Halley step, accurate to the last bits.

The integrals behind several distributions (the noncentral t, the multivariate normal and t probabilities) go through one public integrator, `log_integrate(g, data, lo, hi, guess, h)`. It returns ln ∫ e^g(x) dx over [lo, hi], either end possibly infinite, for the log of a unimodal integrand: `g: Log_Integrand` is `proc(data: rawptr, x: f64) -> f64`, `guess` is a point near the mode and `h` the scale on which g changes (a smaller value is safe; it is doubled while climbing to the mode). It locates the mode, lays panels that widen geometrically away from it until g has fallen by 45, and integrates them by adaptive Gauss-Kronrod to about 1e-13 relative error. Working with the log keeps integrands far outside the double range, such as the likelihood of a large sample, exact. A second mode is integrated only if it lies within that fall of 45 from the first. The Bayes factors of the `bayes` package are such integrals.

To integrate several functions against the same peaked density, split the two steps. `log_integrate_breaks(g, data, lo, hi, guess, h, breaks)` fills `breaks` (at least `INTEGRATION_BREAKS` long) with the panel boundaries and returns their number and the peak value of g. `integrate_panels(f, data, breaks, tol = 1e-13, abs_tol = 0)` then integrates any f over those panels by adaptive Gauss-Kronrod. For ∫ f(x) e^g(x) dx, let f return f(x) e^(g(x) - peak). The Bayesian meta-analysis computes all its moments, densities and distribution functions this way.

## 8. Fitting distributions and probability plots

`fit(x, D)` fits distribution type `D` to a sample by maximum likelihood. It returns a `Fit_Result(D)` and `ok`. The example fits the generalized extreme value distribution to the 65 annual maximum sea levels at Port Pirie, South Australia (1923–1987, in metres). This is the example of Coles' *An Introduction to Statistical Modeling of Extreme Values* (2001):

```odin
port_pirie := []f64{4.03, 3.83, 3.65, 3.88, 4.01, 4.08, 4.18, 3.80, 4.36, 3.96, /* ... 65 values */}

fit, ok := st.fit(port_pirie, st.Gen_Extreme)
fmt.printf("shape %.4f (%.4f)  loc %.4f (%.4f)  scale %.4f (%.4f)\n",
    fit.dist.shape, fit.se[0], fit.dist.loc, fit.se[1], fit.dist.scale, fit.se[2])
fmt.printf("log-likelihood %.4f, AIC %.4f\n", fit.log_likelihood, fit.aic)
fmt.printf("100-year return level %.4f m\n", st.isf(fit.dist, 0.01))

gum, _ := st.fit(port_pirie, st.Gumbel)
fmt.printf("Gumbel: loc %.4f, scale %.4f, AIC %.4f\n", gum.dist.loc, gum.dist.scale, gum.aic)
```

```
shape -0.0501 (0.0983)  loc 3.8747 (0.0279)  scale 0.1980 (0.0202)
log-likelihood 4.3391, AIC -2.6781
100-year return level 4.6884 m
Gumbel: loc 3.8694, scale 0.1949, AIC -4.4354
```

These are Coles' estimates:
- location 3.87, scale 0.198 and shape -0.050, with standard errors 0.028, 0.020 and 0.098;
- a 100-year return level of 4.69 m.

The shape is within half a standard error of 0. The Gumbel distribution (shape 0) has the lower AIC, so the simpler model is enough.

`fit.dist` is an ordinary distribution value, so every procedure of sections 2 to 6 applies to it. Above, `isf(fit.dist, 0.01)` is the level exceeded with probability 1% in a year; `gev_return_level` (section 41) gives it with a confidence interval.

### The result

| Field | Meaning |
|---|---|
| `dist` | the fitted distribution, a value of type `D` |
| `se`, `cov` | standard errors and their covariance matrix, by field of `D` in order (for `Gen_Extreme`: shape, loc, scale); NaN for fixed parameters and unused fields |
| `log_likelihood` | the maximized log-likelihood |
| `aic`, `bic` | -2 log L + 2k and -2 log L + k log n, as R computes them |
| `n`, `k` | the number of observations and of estimated parameters |
| `converged` | the gradient vanishes and the Hessian is negative definite at the estimate |

The standard errors come from the observed information: the inverse of minus the Hessian of the log-likelihood at the maximum. R's `fitdistr` and statsmodels do the same.

### The distributions

| Procedure | Estimate |
|---|---|
| `fit_normal`, `fit_log_normal` | the mean and the standard deviation with divisor n (of log x for the log-normal) |
| `fit_exponential` | rate 1 / mean |
| `fit_uniform` | the smallest and largest value |
| `fit_laplace` | the median and the mean absolute deviation from it |
| `fit_pareto` | scale = the smallest value, shape = n / Σ log(x / scale) |
| `fit_poisson`, `fit_geometric` | λ = mean; p = 1 / mean |
| `fit_binomial(x, trials)` | p = mean / trials, for a known number of trials |
| `fit_gamma`, `fit_beta`, `fit_weibull` | numerical |
| `fit_gumbel`, `fit_logistic`, `fit_cauchy` | numerical |
| `fit_gen_extreme` | numerical |
| `fit_gen_pareto(x, loc)` | numerical, for the excesses over a known threshold `loc` |
| `fit_negative_binomial` | numerical, both n (any real > 0) and p |

`fit(x, D)` calls the procedure for `D`. The binomial and the generalized Pareto distribution need an extra argument, so call `fit_binomial` and `fit_gen_pareto` directly.

The procedures down to `fit_binomial` have closed forms. The others maximize the log-likelihood numerically:
1. **Start:** a moment estimate. The GEV uses probability weighted moments and the gamma Minka's approximation.
2. **L-BFGS** from there, with positive parameters on the log scale.
3. **Newton steps** on the analytic gradient, until the estimate stops changing.

**Parameters without standard errors.** The ends of the uniform and the Pareto scale sit on the edge of the data. The likelihood has no interior maximum in them, so they get no standard error (NaN).

**The Laplace standard errors.** The Laplace location sits at a kink of the likelihood. Its standard errors come from the Fisher information instead: scale / √n for both parameters.

`ok` is false when the data don't allow a fit:
- fewer than two values (three for the GEV), or a NaN or infinite value;
- values outside the support:
  - x ≤ 0 for the gamma, Weibull, log-normal and Pareto;
  - x outside (0, 1) for the beta;
  - non-integers or negative counts for the discrete distributions;
  - values below `loc` for the generalized Pareto;
- all values equal;
- a negative binomial sample whose variance (with divisor n) is at most its mean. Its likelihood keeps growing as n → ∞, which is the Poisson limit, so fit a Poisson instead.

**No maximum in the interior.** Sometimes the likelihood has no maximum inside the parameter space. An example is a GEV fitted to very few points, whose likelihood is unbounded for shapes below -1. The fit then returns its last estimate with `converged = false`. The GEV and GPD estimates are regular, with the usual standard errors, for shapes above -1/2.

### Choosing between distributions

The AIC compares fits with different numbers of parameters; lower is better. The example uses the lifetimes, in millions of revolutions, of 23 ball bearings (Lieblein and Zelen, 1956):

```
weibull      AIC 231.38  Weibull{shape = 2.102058875194621, scale = 81.87833405163154}
gamma        AIC 230.06  Gamma{shape = 4.025414617929466, scale = 17.942089121551575}
log_normal   AIC 230.26  Log_Normal{mu = 4.1504544938938315, sigma = 0.5216493340456834}
exponential  AIC 244.87  Exponential{rate = 0.013845746345926942}
```

The gamma, log-normal and Weibull fit about equally well. The exponential, a constant failure rate, does not.

You can test the data against a fitted distribution with `ks_test_one_sample(x, fit.dist)` (section 14). The p-value is too large, though, because the parameters were estimated from the same data, so use it only as a rough check.

### Probability plots

`prob_plot(x, dist)` returns the data of a probability (Q-Q) plot, as `scipy.stats.probplot` does: the sample sorted, the distribution's quantiles at plotting positions, and a least-squares line through the points. A sample from the distribution lies close to the line. `plot.qq_png` draws it:

```odin
pp, _ := st.prob_plot(port_pirie, fit.dist)
defer st.prob_plot_destroy(&pp)
fmt.printf("probability plot: r = %.4f, slope %.4f, intercept %.4f\n", pp.r, pp.slope, pp.intercept)
cfg := plot.PlotConfig {
    width      = 640,
    height     = 480,
    title      = "Port Pirie annual maxima against the fitted GEV",
    show_grid  = true,
    line_style = .Dashed,
}
plot.qq_png(pp.theoretical, pp.ordered, pp.slope, pp.intercept, "stats_qq_gev.png", cfg)    // import plot "wotan/plot"
```

```
probability plot: r = 0.9973, slope 1.0349, intercept -0.1360
```

![65 annual maximum sea levels against the quantiles of the fitted GEV, close to a dashed reference line](images/stats_qq_gev.png)

| Field of `Prob_Plot` | Meaning |
|---|---|
| `theoretical` | the distribution's quantiles at the plotting positions |
| `ordered` | the sample, sorted ascending |
| `slope`, `intercept` | the least-squares line `ordered ≈ intercept + slope · theoretical` |
| `r` | the correlation of the two, the probability plot correlation coefficient |

Against a fitted distribution the line is close to the diagonal (slope 1, intercept 0). Against a standard location-scale distribution, such as `Normal{0, 1}`, the intercept and slope estimate the location and scale.

The third argument picks the plotting positions:
- `.Filliben` (the default) is scipy's choice: (i - 0.3175) / (n + 0.365), with 1 - 0.5^(1/n) and 0.5^(1/n) at the ends;
- `.R_Ppoints` is R's `ppoints`, used by `qqnorm`: (i - a) / (n + 1 - 2a), with a = 3/8 for n ≤ 10 and 1/2 above.

`plotting_positions(n, method)` returns the positions themselves. `prob_plot` needs at least two finite values. Free its result with `prob_plot_destroy`.

## 9. Descriptive statistics

These procedures summarise a sample: quantiles, the median and the five-number summary, skewness and kurtosis, the empirical distribution function, weighted means and variances, and a one-call summary of a sample or of DataFrame columns. NaN values make `ok` false, except in `describe`, which leaves them out and counts them.

### Quantiles

`quantile(x, p, type)` and `quantiles(x, probs, type)` compute sample quantiles by any of the nine definitions of Hyndman and Fan (1996), numbered as in R's `quantile`. The computation is R's, including its allowance for rounding (`p` = k/n lands on an order statistic even when n · p is not an exact integer in floating point). Type 7, the default, is also numpy's default and Excel's PERCENTILE.INC.

| Type | Definition | Also |
|---|---|---|
| 1 | inverse of the empirical distribution function | numpy `inverted_cdf` |
| 2 | as 1, averaging at the discontinuities | numpy `averaged_inverted_cdf`, SAS 5 |
| 3 | nearest even order statistic | SAS 2 |
| 4 | linear interpolation of the empirical distribution function | numpy `interpolated_inverted_cdf` |
| 5 | piecewise linear with knots at (k - 0.5)/n | numpy `hazen` |
| 6 | p_k = k/(n + 1) = E F(x_(k)) | Minitab, SPSS, Excel PERCENTILE.EXC, numpy `weibull` |
| 7 | p_k = (k - 1)/(n - 1) | R and numpy default, Excel PERCENTILE.INC |
| 8 | median-unbiased for any distribution | numpy `median_unbiased`; recommended by Hyndman and Fan |
| 9 | approximately unbiased for normal data | numpy `normal_unbiased` |

`quantile_sorted(s, p, type)` takes values already sorted, for many quantiles of one sample. `median(x)`, `iqr(x, type)` (R's `IQR`) and `fivenum(x)` (Tukey's minimum, lower hinge, median, upper hinge and maximum, as R's `fivenum`) complete the set. The stopping distances of the cars data from section 37:

```odin
dist := []f64{2, 10, 4, 22, 16, 10, 18, 26, 34, 17, 28, 14, 20, 24, 28, 26, 34, 34, 46, 26, 36, 60, 80, 20, 26, 54, 32, 40, 32, 40, 50, 42, 56, 76, 84, 36, 46, 68, 32, 48, 52, 56, 64, 66, 54, 70, 92, 93, 120, 85}
probs := []f64{0.1, 0.25, 0.5, 0.75, 0.9}
for t in ([]int{7, 6, 1}) {
	q, _ := st.quantiles(dist, probs, t, context.temp_allocator)
	fmt.printf("type %d: %.4g\n", t, q)
}
f, _ := st.fivenum(dist)
fmt.printf("fivenum %v\n", f)
```

```
type 7: [15.8, 26, 36, 56, 80.4]
type 6: [14.2, 25.5, 36, 57, 83.6]
type 1: [14, 26, 36, 56, 80]
fivenum [2, 26, 36, 56, 120]
```

### Skewness and kurtosis

`skewness(x, estimator)` and `kurtosis(x, estimator, excess)` offer the three usual estimators, built from the central moments m_k = Σ (x - x̄)^k / n (Joanes and Gill 1998). Kurtosis is excess kurtosis (0 for normal data) unless `excess = false`.

| `Moment_Estimator` | Skewness | Used by |
|---|---|---|
| `.Adjusted` (default) | G1 = g1 √(n (n - 1)) / (n - 2) | SAS, SPSS, Excel, pandas, scipy with `bias = false`; R e1071 type 2 |
| `.Moment` | g1 = m3 / m2^1.5 | scipy's default; e1071 type 1 |
| `.Minitab` | b1 = g1 ((n - 1)/n)^1.5 | Minitab, R psych's `describe`; e1071 type 3 |

The kurtosis estimators follow the same pattern: G2, g2 = m4 / m2² - 3, and b2. `skewness_se(n)` and `kurtosis_se(n)` are the standard errors of the adjusted estimators for normal data, as SPSS and SAS print them. The moments are taken about the mean computed relative to a data value, so data far from zero lose no digits (scipy and pandas lose about 1e-8 at an offset of 10⁶).

### The empirical distribution function

`ecdf(x)` returns the distinct values with the fraction of the sample at or below each (R's `ecdf`); `ecdf_eval(&e, t)` evaluates the step function at t. Free it with `ecdf_destroy`.

`ecdf_band(n, cdf, prob = 0.95)` gives a simultaneous confidence band for the ECDF of n independent draws from a continuous distribution F (Säilynoja, Bürkner and Vehtari 2022), as ArviZ's `ecdf_confidence_band`. `cdf` holds F at the evaluation points. The band is the binomial interval of level γ at every point, with γ the smallest level at which the whole ECDF stays inside with probability at least prob. That probability is computed exactly, so a sample leaves the band anywhere with probability at most 1 - prob. The result, `Ecdf_Band`, holds `lower` and `upper` (ECDF values), `gamma` and the exact `coverage`; free it with `ecdf_band_destroy`. The [Bayesian statistics guide](bayes_guide.md) uses it to check that probability integral transforms are uniform.

### Weighted mean and variance

`weighted_mean(x, w)` is R's `weighted.mean`. `weighted_variance(x, w, kind)` divides Σ w (x - x̄_w)² by a divisor that depends on what the weights mean (V1 = Σ w, V2 = Σ w²):

| `Weights_Kind` | Divisor | Use when |
|---|---|---|
| `.Frequency` (default) | V1 - 1 | w_i counts copies of x_i (R Hmisc's `wtd.var`, SAS VARDEF=WDF) |
| `.Reliability` | V1 - V2/V1 | w_i is proportional to 1 / variance of x_i; unbiased for any scaling of the weights (R's `cov.wt`) |
| `.Population` | V1 | the weighted population variance |

### describe

`describe(x, options)` returns a `Description`: the counts (values used, NaN left out), mean, standard deviation and its standard error, minimum, quartiles, median, maximum, range, IQR, MAD, trimmed mean, skewness and kurtosis with their standard errors, and the sum. `Describe_Options` sets the quantile type of the quartiles, the skewness and kurtosis estimator, the trimming fraction of the trimmed mean (10%, as R psych) and the MAD constant (1.4826, as R's `mad`).

```odin
d, _ := st.describe(dist)
fmt.printf("n %d  mean %.4f  sd %.4f  se %.4f\n", d.n, d.mean, d.sd, d.se_mean)
fmt.printf("median %.1f  IQR %.1f  MAD %.4f  10%% trimmed mean %.4f\n", d.median, d.iqr, d.mad, d.trimmed_mean)
fmt.printf("skewness %.4f (se %.4f)  kurtosis %.4f (se %.4f)\n", d.skewness, d.se_skewness, d.kurtosis, d.se_kurtosis)
for e in st.Moment_Estimator {
	s, _ := st.skewness(dist, e)
	k, _ := st.kurtosis(dist, e)
	fmt.printf("%-8v skewness %.6f  kurtosis %.6f\n", e, s, k)
}
e, _ := st.ecdf(dist, context.temp_allocator)
fmt.printf("F(20) = %.2f  F(50) = %.2f\n", st.ecdf_eval(&e, 20), st.ecdf_eval(&e, 50))
```

```
n 50  mean 42.9800  sd 25.7694  se 3.6443
median 36.0  IQR 30.0  MAD 23.7216  10% trimmed mean 40.8750
skewness 0.8069 (se 0.3366)  kurtosis 0.4051 (se 0.6619)
Adjusted skewness 0.806895  kurtosis 0.405053
Moment   skewness 0.782484  kurtosis 0.248019
Minitab  skewness 0.759127  kurtosis 0.119397
F(20) = 0.20  F(50) = 0.66
```

The distances are skewed to the right: a few cars needed far longer to stop than the rest.

`describe_from_df(&df, names, options)` summarises DataFrame columns (all Int, Float and Bool columns when `names` is nil) into a new DataFrame with one row per column, like R psych's `describe`: the column name, `n`, `missing` (nulls and NaN), and the statistics above. Free it with `core.destroy_dataframe`. `core.describe` gives the pandas layout instead: one row per statistic, with fewer statistics.

## 10. Hypothesis tests: conventions

Every test returns a result struct and `ok`:

```odin
drug1 := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
drug2 := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}

r, ok := st.t_test_paired(drug1, drug2)
if ok {
    fmt.printf("paired t: t = %.4f, df = %v, p = %.4g, mean difference %.2f, 95%% CI [%.4f, %.4f]\n",
        r.statistic, r.df, r.p_value, r.estimate, r.ci_low, r.ci_high)
}
welch, _ := st.t_test_two_sample(drug1, drug2)
fmt.printf("Welch t:  t = %.4f, df = %.3f, p = %.4g\n", welch.statistic, welch.df, welch.p_value)
wil, _ := st.wilcoxon_signed_rank(drug1, drug2)
fmt.printf("Wilcoxon: V = %v, p = %.4g (normal approximation: a zero difference and ties)\n", wil.statistic, wil.p_value)
sw, _ := st.shapiro_wilk(drug1)
fmt.printf("Shapiro-Wilk on drug 1: W = %.4f, p = %.4f\n", sw.statistic, sw.p_value)
```

```
paired t: t = -4.0621, df = 9, p = 0.002833, mean difference -1.58, 95% CI [-2.4599, -0.7001]
Welch t:  t = -1.8608, df = 17.776, p = 0.07939
Wilcoxon: V = 0, p = 0.007632 (normal approximation: a zero difference and ties)
Shapiro-Wilk on drug 1: W = 0.9258, p = 0.4079
```

The data are Student's 1908 sleep data: extra hours of sleep of ten patients under two drugs. R and scipy give the same values.

**`ok` is false** when the input cannot be tested at all: too few values, slices of different lengths where pairs are needed, a NaN or infinite value, a confidence level outside (0, 1), counts that do not fit (k > n). The result is then zero and must not be used.

**Undefined statistics** give `ok = true` and NaN or infinity, as in scipy. Examples are a correlation with a constant variable and a t-test on samples without spread. A few such cases, where scipy raises an error instead, give `ok = false`: Kruskal-Wallis and Shapiro-Wilk with all values equal, and an exact Kendall p-value with ties.

**Common parameters:**

| Parameter | Values | Meaning |
|---|---|---|
| `alternative` | `.Two_Sided` (default), `.Less`, `.Greater` | the alternative hypothesis. For two samples, `.Less` means the first tends to be smaller than the second; for one sample, smaller than the hypothesised value. |
| `confidence` | 0.95 by default | level of the confidence interval. One-sided alternatives give one-sided intervals, with one end at ±Inf (or 0 or 1 for a proportion). |
| `method` | `.Auto` (default), `.Exact`, `.Asymptotic` | for tests with a discrete null distribution: the exact distribution or the normal (or limiting) approximation. `.Auto` follows each test's rule, given with the test. |

**Result structs:**

| Struct | Fields | Returned by |
|---|---|---|
| `Test_Result` | `statistic`, `p_value`, `df`, `df2` (0 when unused) | most tests |
| `Mean_Test_Result` | `statistic`, `p_value`, `df`, `estimate`, `std_error`, `ci_low`, `ci_high` | t- and z-tests |
| `Binomial_Test_Result` | `estimate`, `p_value`, `ci_low`, `ci_high` | `binomial_test` |
| `Fisher_Result` | `odds_ratio`, `p_value` | `fisher_exact` |
| `Correlation_Result` | `coefficient`, `p_value`, `ci_low`, `ci_high` | `pearson`, `spearman`, `kendall` |
| `Anderson_Result` | `statistic`, `p_value`, `critical_values` | `anderson_darling` |
| `Sign_Test_Result` | `statistic`, `p_value`, `n_pos`, `n_neg`, `n_zero` | `sign_test`, `sign_test_paired` |
| `Friedman_Result` | `statistic`, `p_value`, `df`, `kendall_w` | `friedman` |
| `Kappa_Result` | `kappa`, `std_error`, `std_error0`, `statistic`, `p_value`, `ci_low`, `ci_high`, `kappa_max` | `cohen_kappa` |
| `Fleiss_Result` | `kappa`, `std_error`, `statistic`, `p_value` | `fleiss_kappa` |
| `Dunn_Result` | `pairs` (`Dunn_Pair`: `i`, `j`, `diff`, `std_error`, `statistic`, `p_value`, `p_adjusted`), `mean_ranks` | `dunn_test` |

## 11. Means

| Procedure | Tests | Like |
|---|---|---|
| `t_test_one_sample(x, mu)` | mean of x = mu | scipy `ttest_1samp` |
| `t_test_paired(x, y, mu)` | mean of x[i] - y[i] = mu | scipy `ttest_rel` |
| `t_test_two_sample(x, y, mu, equal_var)` | mean(x) - mean(y) = mu | statsmodels `ttest_ind`, R `t.test` |
| `z_test_one_sample(x, mu)`, `z_test_two_sample(x, y, mu)` | the same with the normal distribution as reference | statsmodels `ztest` |

`t_test_two_sample` is Welch's test by default, which does not assume equal variances (R's default). `equal_var = true` gives Student's test with the pooled variance, scipy's default. The z-tests use the sample variance, pooled for two samples; they suit large samples. Each test needs two values per sample.

`estimate` is the mean or the difference of means, and the interval is around it. For data with a large common offset, such as prices near 10^6 that differ in the decimals, the means are taken relative to a value of the sample, so their difference keeps its digits.

## 12. Proportions and counts

```odin
party := []f64{762, 327, 468, 484, 239, 477} // rows: women, men; columns: three parties
expected: [6]f64
chi, _ := st.chi_square_contingency(party, cols = 3, expected = expected[:])
fmt.printf("independence: X2 = %.3f, df = %v, p = %.3g; expected %.1f\n", chi.statistic, chi.df, chi.p_value, expected)
tea, _ := st.fisher_exact({{3, 1}, {1, 3}}, .Greater)
fmt.printf("tea tasting: odds ratio %v, one-sided p = %.4f\n", tea.odds_ratio, tea.p_value)
b, _ := st.binomial_test(682, 925, p = 0.75)
fmt.printf("Mendel: 682 of 925, p = %.4f, 95%% CI [%.4f, %.4f]\n", b.p_value, b.ci_low, b.ci_high)
```

```
independence: X2 = 30.070, df = 2, p = 2.95e-07; expected [703.7, 319.6, 533.7, 542.3, 246.4, 411.3]
tea tasting: odds ratio 9, one-sided p = 0.2429
Mendel: 682 of 925, p = 0.3825, 95% CI [0.7077, 0.7654]
```

| Procedure | What it does | Like |
|---|---|---|
| `binomial_test(k, n, p)` | exact test of a success probability, with the Clopper-Pearson interval | scipy `binomtest`, R `binom.test` |
| `proportion_ci(k, n, confidence, method)` | confidence interval for a proportion | scipy `proportion_ci`, statsmodels `proportion_confint` |
| `proportion_z_test_one_sample(k, n, p0)` | z-test of one proportion | statsmodels `proportions_ztest` |
| `proportion_z_test_two_sample(k1, n1, k2, n2)` | z-test of two proportions, pooled | statsmodels `proportions_ztest` |
| `chi_square_test(observed, expected, ddof)` | goodness of fit | scipy `chisquare`, `power_divergence` |
| `chi_square_contingency(observed, cols)` | independence of rows and columns | scipy `chi2_contingency` |
| `fisher_exact({{a, b}, {c, d}})` | exact test for a 2 x 2 table | scipy `fisher_exact` |
| `poisson_test(x, t, rate)` | exact test of a Poisson rate, with the exact interval of the rate | R `poisson.test` |
| `poisson_test_two_sample(x1, t1, x2, t2, ratio)` | exact test of the ratio of two rates, with its interval | R `poisson.test` with two counts |
| `cochran_armitage_test(x, n, scores)` | trend in proportions over ordered groups | R `prop.trend.test`, DescTools `CochranArmitageTest` |

**The two-sided binomial and Fisher p-values** add the probabilities of all outcomes no more likely than the observed one, as scipy and R do.

**`proportion_ci` methods:**
- `.Wilson`: the score interval, the default; good coverage for any n.
- `.Wilson_CC`: Wilson with continuity correction.
- `.Clopper_Pearson`: exact, from beta quantiles; conservative.
- `.Jeffreys`: beta quantiles of the Jeffreys posterior.
- `.Agresti_Coull`: the Wald interval on k + z²/2 successes in n + z² trials.
- `.Normal`: the Wald interval p ± z √(p(1 - p)/n), clipped to [0, 1]; poor for small n or p near 0 or 1.

**Chi-squared tests:**
- `chi_square_test` with `expected = nil` tests equal frequencies. Given expected counts must have the same total as the observed ones. `ddof` lowers the degrees of freedom k - 1 for parameters estimated from the data.
- `chi_square_contingency` takes the table row-major with its number of columns. `crosstab` (section 17) builds one from two DataFrame columns. A 2 x 2 table gets Yates' continuity correction unless `correction = false`. The optional `expected` slice receives the expected counts. Every row and column must have a positive total.
- Both take `divergence` for the Cressie-Read family: `.Pearson` (the usual statistic), `.Log_Likelihood` (the G-test), `.Freeman_Tukey`, `.Mod_Log_Likelihood`, `.Neyman`, `.Cressie_Read`.

**Fisher's test** reports the sample odds ratio ad / (bc), as scipy does; R reports the conditional maximum-likelihood estimate instead. `.Less` tests for an odds ratio below 1. A table with a zero row or column total gives p = 1 and a NaN odds ratio.

**Poisson rates and trends.** The examples of R's documentation: 137 cancer deaths among Welsh nickel workers where 24.19893 were expected, the lung cancer rates of Fredericia against three other Danish cities, and the share of smokers in four groups of patients:

```odin
smr, _ := st.poisson_test(137, 24.19893)
fmt.printf("SMR %.3f, p = %.3g, 95%% CI [%.3f, %.3f]\n", smr.estimate, smr.p_value, smr.ci_low, smr.ci_high)
rr, _ := st.poisson_test_two_sample(11, 800, 6 + 8 + 7, 1083 + 1050 + 878)
fmt.printf("rate ratio %.3f, p = %.4f, 95%% CI [%.3f, %.3f]\n", rr.estimate, rr.p_value, rr.ci_low, rr.ci_high)
trend, _ := st.cochran_armitage_test({83, 90, 129, 70}, {86, 93, 136, 82})
fmt.printf("trend: z = %.4f (X² = %.4f), p = %.5f\n", trend.statistic, trend.statistic * trend.statistic, trend.p_value)
```

```
SMR 5.661, p = 2.85e-56, 95% CI [4.753, 6.693]
rate ratio 1.971, p = 0.0797, 95% CI [0.858, 4.277]
trend: z = -2.8679 (X² = 8.2249), p = 0.00413
```

- **Poisson tests.** `poisson_test` takes x events in time (or exposure) t and tests rate · t as the mean; the interval of the rate comes from gamma quantiles. `poisson_test_two_sample` conditions on x1 + x2, which makes x1 binomial: it tests that the ratio of the rates is `ratio`, and its interval of the rate ratio is exact. `.Greater` means a larger rate (ratio). `expected` holds the expected count, of the first sample for two; R prints (x1 + x2) · ratio · t1 / (t1 + ratio · t2) there, which is not the expected count unless the ratio is 1.
- **Two-sided p-values.** `two_sided_method` is `.Minlike` by default, adding the outcomes no more likely than the observed one as R does; `.Central` doubles the smaller tail.
- **Cochran-Armitage.** The scores default to 1, 2, ..., k. The statistic is z, signed so that `.Greater` means a proportion rising with the score; z² is the X² of R's `prop.trend.test`.

## 13. Rank tests

| Procedure | Tests | Auto is exact when |
|---|---|---|
| `mann_whitney_u(x, y)` | x and y come from the same distribution (Wilcoxon rank-sum) | a sample has at most 8 values and there are no ties |
| `wilcoxon_signed_rank(x, y)` | the differences x - y (or x alone, with `y = nil`) are symmetric about 0 | at most 50 differences, without zeros or ties |
| `kruskal_wallis(samples)` | k samples come from the same distribution | (chi-squared approximation) |
| `median_test(samples, ties)` | k samples have the same median (Mood's median test) | (chi-squared of the 2 x k table) |
| `brunner_munzel_test(x, y)` | P(X < Y) + P(X = Y)/2 = 1/2, without assuming equal spreads | (t approximation) |
| `jonckheere_terpstra_test(samples)` | samples in a given order do not tend to increase | at most 100 values and no ties |

**The statistics:**
- `mann_whitney_u` reports U for x: the number of pairs with x[i] > y[j], ties counting 1/2. `.Greater` tests for x tending to be larger.
- `wilcoxon_signed_rank` reports the smaller rank sum for a two-sided test and the positive rank sum for a one-sided one.

The asymptotic p-values correct for ties. The Mann-Whitney approximation applies a continuity correction unless `continuity = false`; the Wilcoxon one applies it only with `correction = true`. This follows scipy's defaults; R's `wilcox.test` corrects by default, so its p-values differ slightly.

**Zeros in `wilcoxon_signed_rank`** are handled by `zero_method`:
- `.Wilcox` (default): drop them.
- `.Pratt`: rank them, then drop them.
- `.Zsplit`: split their ranks between the two sums.

**Ordered alternatives and unequal spreads.** Scores of three dose groups:

```odin
low := []f64{40, 35, 38, 43, 44, 41}
mid := []f64{38, 40, 47, 44, 40, 42}
high := []f64{48, 40, 45, 43, 46, 44}
jt, _ := st.jonckheere_terpstra_test({low, mid, high}, .Greater)
fmt.printf("Jonckheere-Terpstra: JT = %v, p = %.4f\n", jt.statistic, jt.p_value)
bm, _ := st.brunner_munzel_test(low, high)
fmt.printf("Brunner-Munzel: W = %.4f, df = %.2f, p = %.4f, P(X < Y) + P(X = Y)/2 = %.3f [%.3f, %.3f]\n",
    bm.statistic, bm.df, bm.p_value, bm.estimate, bm.ci_low, bm.ci_high)
```

```
Jonckheere-Terpstra: JT = 79, p = 0.0203
Brunner-Munzel: W = 3.0053, df = 8.93, p = 0.0150, P(X < Y) + P(X = Y)/2 = 0.847 [0.586, 1.109]
```

- **Jonckheere-Terpstra** counts the pairs from samples i < j with the earlier value below the later one, ties as 1/2 (R's clinfun and DescTools). `.Greater` tests for values rising with the order of the samples. Without ties the exact distribution is used up to 100 values. With ties the normal approximation uses the variance corrected for ties; clinfun and DescTools use the variance without ties, which gives larger p-values.
- **Brunner-Munzel** compares the placements of each sample among the other; it remains valid when the spreads differ, where the Mann-Whitney test does not. The statistic is positive when y tends to be larger (as scipy and R's lawstat), while `.Greater` means x tends to be larger (scipy's convention). `use_t = false` compares with the normal distribution. The estimate and its interval are lawstat's; the interval is not clipped to [0, 1]. When one sample lies entirely above the other, the statistic is infinite and the p-value NaN, as in scipy.
- **Mood's median test** counts each sample above and below the grand median and tests the table with `chi_square_contingency`. Values equal to the median count as below (`ties = .Below`, scipy's default), above, or not at all; `correction` and `divergence` are passed on. A table with an empty row or column gives `ok = false`, where scipy raises an error.

**Exact distributions.** The exact Mann-Whitney distribution is counted in 128-bit integers while the number of arrangements fits (up to about 60 x 60 values), and in floating point beyond. The Wilcoxon and Kendall distributions are built in floating point for any size. All three agree with integer counts to about 1e-14. Asking for `method = .Exact` on data with ties ignores the ties.

## 14. Distribution and normality tests

| Procedure | Tests | Like |
|---|---|---|
| `ks_test_one_sample(x, dist)` | x comes from `dist`, any distribution of section 3 with fixed parameters | scipy `kstest` |
| `ks_test_one_sample_fn(x, cdf)` | the same, for a cdf procedure of your own | |
| `ks_test_two_sample(x, y)` | x and y come from the same distribution | scipy `ks_2samp` |
| `shapiro_wilk(x)` | normality, 3 or more values | R `shapiro.test`, scipy `shapiro` |
| `shapiro_francia(x)` | normality, 5 to 5000 values; more power than Shapiro-Wilk for heavy tails | R `nortest::sf.test` |
| `anderson_darling(x)` | normality, with critical values | scipy `anderson`, statsmodels `normal_ad` |
| `dagostino_pearson(x)` | normality from skewness and kurtosis together, 8 or more values | scipy `normaltest` |
| `skew_test(x)`, `kurtosis_test(x)` | normal skewness, normal kurtosis | scipy `skewtest`, `kurtosistest` |
| `jarque_bera(x)` | normality from skewness and kurtosis, for large samples | scipy `jarque_bera` |
| `cramer_von_mises(x, dist)`, `cramer_von_mises_fn(x, cdf)` | x comes from `dist` (Cramér-von Mises) | scipy `cramervonmises` |
| `cramer_von_mises_two_sample(x, y, method)` | x and y come from the same distribution | scipy `cramervonmises_2samp` |
| `anderson_ksamp(samples, midrank)` | k samples come from the same distribution | scipy `anderson_ksamp` |
| `runs_test(x, threshold)` | the order of the values is random (Wald-Wolfowitz) | R randtests `runs.test` |

**Kolmogorov-Smirnov.**
- The one-sample test uses the exact distribution of D for any n, by the algorithms scipy uses: Durbin's matrix, Pomeranz's recursion and the Pelz-Good series. `.Asymptotic` uses Kolmogorov's limit.
- The one-sided statistics are D+ = sup(F_n - F) for `.Greater` and D- for `.Less`. They have exact p-values from the Birnbaum-Tingey formula.
- The two-sample test is exact by lattice-path counting when both samples have at most 10,000 values (`.Auto`); larger samples use the asymptotic distribution. An exact p-value reports D rounded to the lattice of the sample sizes, as scipy does.
- The one-sided two-sample test stays exact for sizes where scipy's exact method overflows and falls back to an approximation (1000 x 1500, say).

**Shapiro-Wilk** uses Royston's algorithm (AS R94), computed in double precision throughout as R does. scipy's version runs in single precision, so its W differs from R's and this one by up to about 1e-6 (6e-5 for 5000 values), and its p-values by up to a few percent for large samples. Samples above 5000 are accepted; the p-value approximation was fitted up to 5000.

**Cramér-von Mises.**
- The one-sample p-value uses Csörgő and Faraway's finite-sample correction of the limiting distribution, as scipy. wotan sums its series to full precision; scipy stops at terms below 1e-7, which leaves p-values near 1e-9 far in the tail where the true value is much smaller. p is 1 minus a distribution function, so small p-values are accurate to about 1e-15 absolute.
- The two-sample test is exact when neither sample has more than 20 values, counting the lattice paths of the two samples as scipy does; this distribution assumes no ties. Larger samples use the limiting distribution of the normalised statistic.

**k-sample Anderson-Darling** returns Scholz and Stephens' statistic normalised by its mean and standard deviation, `midrank = true` (the default) for data with ties. `critical_values` are those of the significance levels 25, 10, 5, 2.5, 1, 0.5 and 0.1 %. The p-value is interpolated from them as scipy does and lies in [0.001, 0.25]; a statistic beyond the table gets the bound.

**Runs test.** The values are split at `threshold`, the median by default (`threshold` NaN); values equal to it are dropped, as R's randtests. `.Less` means fewer runs than expected (clustering or a trend), `.Greater` more (alternation). The p-value is exact up to 50 values, otherwise normal; `correction` subtracts 1/2 from |R - E[R]|. statsmodels' `runstest_1samp` splits at x ≥ the mean instead, and its continuity correction moves the statistic away from 0 when 0 < R - E[R] < 1/2. The result also holds the number of runs, the counts above and below the threshold, and E[R] and Var(R).

**Anderson-Darling** estimates the mean and standard deviation from the data. `critical_values[i]` belongs to the significance level `ANDERSON_LEVELS[i]` (15, 10, 5, 2.5 and 1 %): A² above it rejects normality at that level. `p_value` is D'Agostino and Stephens' approximation, as statsmodels' `normal_ad`.

## 15. Variances and correlation

| Procedure | Tests | Like |
|---|---|---|
| `levene(samples, center)` | equal variances; F statistic with `df` and `df2` | scipy `levene` |
| `bartlett(samples)` | equal variances, assuming normal data | scipy `bartlett` |
| `pearson(x, y)` | zero linear correlation; r with a Fisher-z interval | scipy `pearsonr` |
| `spearman(x, y)` | zero rank correlation (rho); t approximation | scipy `spearmanr` |
| `kendall(x, y)` | zero rank correlation (tau-b) | scipy `kendalltau` |
| `fligner_killeen(samples, center)` | equal spreads, robust to non-normal data; chi-squared | scipy `fligner`, R `fligner.test` |
| `ansari_bradley(x, y, alternative, method)` | equal scales (Ansari-Bradley) | scipy `ansari` |
| `mood_test(x, y)` | equal scales (Mood), z statistic | scipy `mood` |
| `partial_correlation(x, y, covariates, spearman)` | zero partial correlation given covariates; t test | R ppcor `pcor.test` |
| `compare_correlations(r1, n1, r2, n2)` | two correlations of independent samples are equal; Fisher's z | R psych `r.test` |
| `compare_dependent_correlations(r12, r13, r23, n)` | two correlations sharing a variable are equal; Williams' t | R psych `r.test` |
| `compare_dependent_correlations_nonoverlapping(r12, r34, r13, r14, r23, r24, n)` | two correlations of one sample without a shared variable are equal; Steiger's z | R psych `r.test` |

**Levene.** `center` is `.Median` by default (the Brown-Forsythe test, robust to non-normal data). `.Mean` gives Levene's original test. `.Trimmed` uses the trimmed mean and trims the samples by `proportion_to_cut` at each end. Bartlett's test is more powerful for normal data but misleading otherwise.

**Pearson** tests with the exact distribution of r for normal data. Its interval uses Fisher's z and needs 4 pairs. scipy 1.10.0's one-sided p-values are wrong for negative r; these are correct.

**Scale tests.**
- `fligner_killeen` ranks the absolute deviations from each sample's centre (`Levene_Center`, the median by default as R's `fligner.test`) and turns the ranks into normal scores.
- `ansari_bradley` sums the scores min(r, N + 1 - r) of x; `.Greater` means x has the larger scale. It is exact when both samples have fewer than 55 values and there are no ties (scipy's rule; R's is 50), and its exact two-sided p-value doubles the smaller tail, as scipy (R splits at the centre of the distribution). Otherwise the normal approximation, corrected for ties.
- `mood_test` reports z for Mood's statistic; with ties it uses scipy's correction (Mielke's), where R's `mood.test` uses plain midranks.

**Partial and compared correlations.** Two measurements that both grow with age:

```odin
x := []f64{2.1, 3.4, 1.9, 4.8, 3.3, 5.1, 2.7, 4.0, 3.6, 4.4}
y := []f64{1.8, 3.1, 2.4, 4.1, 2.9, 4.9, 2.2, 3.5, 3.9, 4.0}
age := []f64{25, 34, 28, 45, 37, 52, 30, 41, 39, 47}
r, _ := st.pearson(x, y)
pc, _ := st.partial_correlation(x, y, {age})
fmt.printf("r = %.3f; given age r = %.3f, t = %.3f on %v df, p = %.3f\n", r.coefficient, pc.coefficient, pc.statistic, pc.df, pc.p_value)
```

```
r = 0.940; given age r = 0.035, t = 0.092 on 7 df, p = 0.929
```

- `partial_correlation` correlates the residuals of x and y after least-squares regression on the covariates (`covariates[j]` holds covariate j); `spearman = true` ranks every variable first. The t test on n - 2 - g degrees of freedom (g covariates) is ppcor's; the interval uses Fisher's z with standard error 1/√(n - 3 - g).
- The comparisons take correlations and sample sizes and return a z or t statistic, signed so that `.Greater` means the first correlation is larger; psych's `r.test` reports |z| for independent samples. `compare_dependent_correlations_nonoverlapping` uses the mean of r12 and r34 in the covariance unless `pooled = false`.

**Kendall** handles ties (tau-b). `.Auto` is exact without ties for up to 33 pairs; otherwise it uses the normal approximation with the variance corrected for ties. Its run time is O(n log n). Spearman and Kendall leave the interval NaN.

## 16. Multiple testing

`p_adjust(p, method)` returns the adjusted p-values in the original order; delete the slice. Hypothesis i is rejected at level α when its adjusted value is at most α. This is statsmodels' `multipletests` and R's `p.adjust`.

```odin
p := []f64{0.01, 0.04, 0.03, 0.005, 0.2}
holm, _ := st.p_adjust(p, .Holm)
defer delete(holm)
bh, _ := st.p_adjust(p, .BH)
defer delete(bh)
fmt.printf("Holm %.4g\nBH   %.4g\n", holm, bh)
```

```
Holm [0.04, 0.09, 0.09, 0.025, 0.2]
BH   [0.025, 0.05, 0.05, 0.025, 0.2]
```

| Method | Controls | Note |
|---|---|---|
| `.Bonferroni` | family-wise error | min(1, m p) |
| `.Sidak` | family-wise error | 1 - (1 - p)^m; exact for independent tests |
| `.Holm` (default) | family-wise error | step-down Bonferroni; never worse than Bonferroni |
| `.Holm_Sidak` | family-wise error | step-down Sidak |
| `.Hochberg` | family-wise error | step-up; independent or positively dependent tests |
| `.Hommel` | family-wise error | more powerful than Hochberg, same conditions |
| `.BH` | false discovery rate | Benjamini-Hochberg |
| `.BY` | false discovery rate | Benjamini-Yekutieli; any dependence |

## 17. Tests on DataFrame columns

The tests take slices. These helpers take them from a DataFrame:

| Procedure | Returns |
|---|---|
| `column_values(&df, name)` | the numbers of an Int, Float or Bool column, without nulls and NaN |
| `paired_values(&df, a, b)` | the rows where both columns hold a number, as two slices |
| `grouped_values(&df, value, group)` | `Groups{labels, samples}`: the values split by the labels of a String, Int or Bool column; free with `groups_destroy` |
| `crosstab(&df, row, col)` | `Table{counts, rows, cols, row_labels, col_labels}`: counts of label pairs; free with `table_destroy` |

Labels are sorted, numerically for Int columns. Each returns `ok = false` for a missing column or one of the wrong type. Free the slices of `column_values` and `paired_values` with `delete`.

```odin
df := w.dataframe_new()      // import w "wotan/core"
defer w.destroy_dataframe(&df)
w.add_column(&df, w.column_from_floats("fev", []f64{2.9, 3.0, 2.5, 2.6, 3.2, 3.8, 2.7, 4.0, 2.4, 2.8, 3.4, 3.7, 2.2, 2.0}))
w.add_column(&df, w.column_from_strings("group", []string{"normal", "normal", "normal", "normal", "normal",
    "airway", "airway", "airway", "airway", "asbestosis", "asbestosis", "asbestosis", "asbestosis", "asbestosis"}))
g, _ := st.grouped_values(&df, "fev", "group")
defer st.groups_destroy(&g)
kw, _ := st.kruskal_wallis(g.samples)
fmt.printf("groups %v: Kruskal-Wallis H = %.4f, df = %v, p = %.4f\n", g.labels, kw.statistic, kw.df, kw.p_value)
lev, _ := st.levene(g.samples)
fmt.printf("Levene (median): W = %.4f, p = %.4f\n", lev.statistic, lev.p_value)
```

```
groups ["airway", "asbestosis", "normal"]: Kruskal-Wallis H = 0.7714, df = 2, p = 0.6800
Levene (median): W = 4.4769, p = 0.0378
```

For a contingency table, pass `t.counts` and `t.cols` of a `crosstab` result to `chi_square_contingency`.

## 18. Analysis of variance

### One-way

`anova_oneway(samples, variance)` tests whether k groups share one mean. It returns `Oneway_Result{statistic, p_value, df, df2, ss_between, ss_within, eta_squared, omega_squared}`.

| `variance` | Test | Like |
|---|---|---|
| `.Equal` (default) | classical F test, equal variances assumed | scipy `f_oneway`, R `aov` |
| `.Welch` | Welch's F test; unequal variances | R `oneway.test`, statsmodels `anova_oneway(use_var = "unequal")` |
| `.Brown_Forsythe` | Brown-Forsythe F* test for means; unequal variances, k - 1 numerator df | statsmodels `anova_oneway(use_var = "bf")`, its `df2` and `pvalue2` |

Welch's test is the safer choice when the group variances or sizes differ. Brown-Forsythe's test of means is a different test from the Brown-Forsythe test of variances, `levene` with `.Median`. The sums of squares and the effect sizes are those of the classical ANOVA whichever test is chosen:
- **η²** (eta squared): `ss_between / ss_total`.
- **ω²** (omega squared): the less biased estimate of the share of variance the groups explain, `(ss_between - (k - 1) MS_within) / (ss_total + MS_within)`.

Welch and Brown-Forsythe need two values in every group, and give NaN for a group without spread.

### Tukey's HSD

`tukey_hsd(samples, confidence)` compares every pair of group means after an ANOVA. Its p-values and intervals hold for all pairs together. With unequal group sizes it is the Tukey-Kramer method. It returns `Tukey_Result{pairs, df, mse, q_crit}`; free it with `tukey_destroy`. Each `Tukey_Pair` holds:
- `i`, `j` (i < j) and `diff = mean_i - mean_j`;
- `std_error` and the studentized range `statistic`;
- the adjusted `p_value`;
- the simultaneous interval `ci_low`, `ci_high`.

This is scipy's `tukey_hsd` and R's `TukeyHSD`. R reports `mean_j - mean_i`, the same numbers with the sign flipped.

```odin
ctrl := []f64{4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14}
trt1 := []f64{4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69}
trt2 := []f64{6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26}
groups := [][]f64{ctrl, trt1, trt2}

a, _ := st.anova_oneway(groups)
fmt.printf("ANOVA:  F = %.4f, df = %v and %v, p = %.4f, eta² = %.3f\n", a.statistic, a.df, a.df2, a.p_value, a.eta_squared)
wl, _ := st.anova_oneway(groups, .Welch)
fmt.printf("Welch:  F = %.4f, df = %v and %.3f, p = %.4f\n", wl.statistic, wl.df, wl.df2, wl.p_value)

hsd, _ := st.tukey_hsd(groups)
defer st.tukey_destroy(&hsd)
names := []string{"ctrl", "trt1", "trt2"}
for p in hsd.pairs {
    fmt.printf("%s - %s: %6.3f  [%7.4f, %7.4f]  p = %.4f\n", names[p.i], names[p.j], p.diff, p.ci_low, p.ci_high, p.p_value)
}
```

```
ANOVA:  F = 4.8461, df = 2 and 27, p = 0.0159, eta² = 0.264
Welch:  F = 5.1810, df = 2 and 17.128, p = 0.0174
ctrl - trt1:  0.371  [-0.3202,  1.0622]  p = 0.3909
ctrl - trt2: -0.494  [-1.1852,  0.1972]  p = 0.1980
trt1 - trt2: -0.865  [-1.5562, -0.1738]  p = 0.0120
```

These are R's `PlantGrowth` data. The overall test finds a difference, and Tukey's HSD places it between the two treatments.

The p-values come from the `Studentized_Range` distribution, which is also usable on its own (section 3). Each p-value is a numerical double integral and takes a few milliseconds.

### Games-Howell

Tukey's HSD assumes that every group has the same variance. When the variances or the group sizes differ a lot, `games_howell(samples, confidence)` is the safer choice: it is to Tukey's HSD what Welch's test is to the classical ANOVA. Each pair of groups gets its own standard error and Welch-Satterthwaite degrees of freedom, and its p-value and interval come from the studentized range for k groups at those degrees of freedom. It returns a `Games_Howell_Result{pairs}`; free it with `games_howell_destroy`. Each `Games_Howell_Pair` holds:
- `i`, `j` (i < j) and `diff = mean_i - mean_j`;
- `std_error = sqrt((s_i²/n_i + s_j²/n_j) / 2)`, on the scale of the studentized range as in `tukey_hsd`, and the pair's `df`;
- the studentized range `statistic = |diff| / std_error` and the adjusted `p_value`;
- the simultaneous interval `ci_low`, `ci_high`.

This is the test of R's `rstatix::games_howell_test` and `PMCMRplus::gamesHowellTest`. Like `TukeyHSD`, rstatix reports `mean_j - mean_i`. Every group needs two values. A pair of groups that are both constant has no standard error, and its statistic, p-value and interval are NaN.

### Dunnett's test

When several treatments are each compared with one control, and the treatments are not compared with each other, `dunnett(samples, control, alternative, confidence)` has more power than Tukey's HSD, which pays for comparisons nobody asked for. `control` is the index of the control group in `samples`. The test uses the pooled variance of all groups, as the classical ANOVA does. It returns a `Dunnett_Result{comparisons, control, df, mse, critical}`; free it with `dunnett_destroy`. Each `Dunnett_Comparison` holds:
- `group`, the index of the treatment, and `diff = mean_treatment - mean_control`;
- `std_error = sqrt(MSE (1/n_i + 1/n_control))` and the t `statistic = diff / std_error`;
- the adjusted `p_value` and the simultaneous interval `ci_low`, `ci_high`.

`critical` is the multiple of the standard error that the intervals use. With `.Greater`, the test asks whether treatments have larger means than the control, and the intervals are lower bounds (`ci_high` is +Inf); `.Less` is the mirror image.

```odin
// PlantGrowth again: ctrl, trt1, trt2 as above
gh, _ := st.games_howell(groups)
defer st.games_howell_destroy(&gh)
for p in gh.pairs {
    fmt.printf("%s - %s: %6.3f  df = %6.3f  [%7.4f, %7.4f]  p = %.4f\n", names[p.i], names[p.j], p.diff, p.df, p.ci_low, p.ci_high, p.p_value)
}

dn, _ := st.dunnett(groups, control = 0)
defer st.dunnett_destroy(&dn)
fmt.printf("critical value %.4f on %v df\n", dn.critical, dn.df)
for c in dn.comparisons {
    fmt.printf("%s - ctrl: %6.3f  t = %7.4f  [%7.4f, %7.4f]  p = %.4f\n", names[c.group], c.diff, c.statistic, c.ci_low, c.ci_high, c.p_value)
}
up, _ := st.dunnett(groups, control = 0, alternative = .Greater)
defer st.dunnett_destroy(&up)
for c in up.comparisons {
    fmt.printf("%s > ctrl: p = %.4f, lower bound %.4f\n", names[c.group], c.p_value, c.ci_low)
}
```

```
ctrl - trt1:  0.371  df = 16.524  [-0.4301,  1.1721]  p = 0.4746
ctrl - trt2: -0.494  df = 16.786  [-1.0886,  0.1006]  p = 0.1129
trt1 - trt2: -0.865  df = 14.104  [-1.6165, -0.1135]  p = 0.0237
critical value 2.3334 on 27 df
trt1 - ctrl: -0.371  t = -1.3308  [-1.0215,  0.2795]  p = 0.3227
trt2 - ctrl:  0.494  t =  1.7720  [-0.1565,  1.1445]  p = 0.1535
trt1 > ctrl: p = 0.9680, lower bound -0.9278
trt2 > ctrl: p = 0.0768, lower bound -0.0628
```

Games-Howell agrees with Tukey's HSD here, because the three variances are similar: only the two treatments differ. Neither treatment differs significantly from the control.

The p-values and the critical value come from the multivariate t distribution of the statistics, whose correlations follow from the group sizes. wotan computes it by numerical integration to about 13 significant digits, also far in the tails. scipy's `dunnett` (from version 1.11) and R's `multcomp` and `DescTools` use randomized integration instead, so their p-values and intervals vary from run to run in the fourth digit. A test takes from 10 ms (one comparison) to a few hundred milliseconds (ten treatments of different sizes). Treatments of equal size cost no more than one, so balanced designs are fast.

### Factorial designs

`anova(y, factors, names, interactions, type)` fits an ANOVA with one or more factors:
- **`factors[f][i]`** is the level of observation i in factor f, any non-negative integer.
- **`interactions = true`** (the default) includes every interaction of the factors: a, b and a:b for two factors.
- **`interactions = false`** fits the main effects only.

`anova_from_df(&df, response, factors)` takes the response and String, Int or Bool factor columns from a DataFrame and leaves out rows with a null. Both return an `Anova_Table{terms, n, ss_tot}` to free with `anova_table_destroy`. Its last line is the residual. Each `Anova_Term` holds `name`, `df`, `sum_sq`, `mean_sq`, `f`, `p_value` and three effect sizes:
- `eta_squared`: the term's share of the total sum of squares.
- `partial_eta_squared`: `sum_sq / (sum_sq + residual sum_sq)`.
- `omega_squared`: the partial ω².

```odin
// len, supp ("VC" / "OJ") and dose (500, 1000, 2000) of R's ToothGrowth
t, _ := st.anova_from_df(&df, "len", {"supp", "dose"})
defer st.anova_table_destroy(&t)
for e in t.terms {
    fmt.printf("%-10s %3v %9.2f %9.2f %8.3f %10.3g %7.3f\n", e.name, e.df, e.sum_sq, e.mean_sq, e.f, e.p_value, e.partial_eta_squared)
}
```

```
            df    sum_sq   mean_sq        F          p part η²
supp         1    205.35    205.35   15.572   0.000231   0.224
dose         2   2426.43   1213.22   92.000   4.05e-18   0.773
supp:dose    2    108.32     54.16    4.107     0.0219   0.132
Residual    54    712.11     13.19      NaN        NaN     NaN
```

With the same number of observations in every cell, as here, the three types agree. In unbalanced data they answer different questions:

| `type` | Sum of squares of a term | Like |
|---|---|---|
| `.I` | after the terms listed before it; depends on the order of the factors | R `anova`, statsmodels `anova_lm(typ = 1)` |
| `.II` (default) | after every term that does not contain it: a after b, but not after a:b | R `car::Anova`, statsmodels `typ = 2` |
| `.III` | after every other term, in sum-to-zero coding | R `car::Anova(type = 3)` with `contr.sum`, statsmodels `typ = 3` with `C(a, Sum)` |

Type II is the usual choice. It tests each main effect with full power when the interaction is absent. Type III tests main effects averaged over the levels of the other factors, which is mostly meaningful when there is an interaction. Types I and II do not depend on how the factors are coded. Type III needs sum-to-zero coding, which `anova` always uses; statsmodels gives a different and rarely intended answer unless you write `C(a, Sum)`.

The sums of squares come from a QR decomposition of the design, not from subtracting two residual sums. A small effect beside a large residual keeps its digits. Unbalanced designs and empty cells are allowed. When a cell is empty, the interaction loses the degrees of freedom that the data cannot estimate, as in R.

## 19. Paired and matched outcomes

These tests compare two or more measurements taken on the same subjects: before and after a treatment, two raters on the same cases, or several treatments that each subject receives. Pairing removes the differences between subjects, so these tests can detect smaller effects than the tests for independent samples. For paired numbers, see also `t_test_paired` (section 11) and `wilcoxon_signed_rank` (section 13).

| Procedure | Tests | Like |
|---|---|---|
| `sign_test(x, mu)`, `sign_test_paired(x, y, mu)` | median of x (or of x[i] - y[i]) = mu, from the signs alone | statsmodels `sign_test`, R `SIGN.test` |
| `mcnemar(table, exact, correction)` | 2 x 2 table of paired yes / no outcomes: did the share of "yes" change? | statsmodels `mcnemar`, R `mcnemar.test` |
| `bowker(table)` | k x k table of paired categories: is it symmetric, count(i, j) = count(j, i)? | statsmodels `SquareTable.symmetry` |
| `marginal_homogeneity(table, method)` | k x k table: do both measurements have the same distribution of categories? | statsmodels `SquareTable.homogeneity` |
| `cochran_q(x)` | k yes / no treatments on the same subjects: equal success rates? | statsmodels `cochrans_q` |

```odin
drug1 := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
drug2 := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}
s, _ := st.sign_test_paired(drug2, drug1)
fmt.printf("sign test: %v up, %v down, %v tied, p = %.4g\n", s.n_pos, s.n_neg, s.n_zero, s.p_value)

// approval of the president in two surveys of the same 1600 people
// rows: first survey approve / disapprove; columns: second survey
approval := []f64{794, 150, 86, 570}
ex, _ := st.mcnemar(approval)
cs, _ := st.mcnemar(approval, exact = false)
fmt.printf("McNemar exact: p = %.4g; chi-squared %.4f, p = %.4g\n", ex.p_value, cs.statistic, cs.p_value)

// unaided distance vision of 7477 women, right eye (rows) by left eye (columns),
// grades best, second, third, worst
vision := []f64{1520, 266, 124, 66, 234, 1512, 432, 78, 117, 362, 1772, 205, 36, 82, 179, 492}
b, _ := st.bowker(vision)
h, _ := st.marginal_homogeneity(vision)
fmt.printf("Bowker: %.3f on %v df, p = %.4g\n", b.statistic, b.df, b.p_value)
fmt.printf("Stuart-Maxwell: %.3f on %v df, p = %.4g\n", h.statistic, h.df, h.p_value)

// 12 patients, 3 treatments, 1 = symptom gone
q, _ := st.cochran_q({{1, 1, 0}, {1, 0, 0}, {1, 1, 1}, {0, 0, 0}, {1, 0, 1}, {1, 1, 0},
                      {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {1, 0, 0}, {1, 1, 1}, {1, 0, 0}})
fmt.printf("Cochran's Q: %.4f on %v df, p = %.4f\n", q.statistic, q.df, q.p_value)
```

```
sign test: 9 up, 0 down, 1 tied, p = 0.003906
McNemar exact: p = 3.716e-05; chi-squared 16.8178, p = 4.115e-05
Bowker: 19.107 on 6 df, p = 0.003987
Stuart-Maxwell: 11.957 on 3 df, p = 0.007533
Cochran's Q: 8.2222 on 2 df, p = 0.0164
```

The approval table is Agresti's example of McNemar's test, and the vision table is Stuart's 1955 data, for which the literature gives 19.11 (Bowker) and 11.96 (Stuart-Maxwell).

**Tables** are row-major slices of k * k counts: `table[i * k + j]` counts the subjects with category i in the first measurement and j in the second. The side k follows from the length, so a slice whose length is not a square gives `ok = false`. For McNemar's test the table is `{a, b, c, d}`, and only the discordant counts b (yes, then no) and c (no, then yes) matter.

**The sign test** counts the values above (`n_pos`) and below (`n_neg`) mu; values equal to mu are dropped and counted in `n_zero`. The p-value is exact, from the binomial distribution with n_pos + n_neg trials and probability 1/2. `statistic` is (n_pos - n_neg) / 2, as in statsmodels. `.Greater` tests for a median above mu, or for x tending to be larger than y. Without any value different from mu, the p-value is NaN. The sign test uses only the direction of each difference, so it needs no assumption about their distribution, but it is less powerful than the Wilcoxon test when the differences are roughly symmetric.

**McNemar's test** is exact by default, as in statsmodels: the binomial test of b against b + c trials, with statistic min(b, c) and p-value 2 P(X <= min(b, c)), capped at 1. The exact test needs whole counts. `exact = false` gives the chi-squared test with 1 degree of freedom, statistic (|b - c| - 1)² / (b + c), or (b - c)² / (b + c) with `correction = false`. Without discordant pairs (b + c = 0), the exact test gives p = 1 and the chi-squared test gives NaN.

**Bowker's test** generalises McNemar's test to k categories. It has k (k - 1) / 2 degrees of freedom; a pair of cells that are both zero adds nothing to the statistic but still counts in the degrees of freedom, as in statsmodels.

**Marginal homogeneity** asks a weaker question than symmetry: are the row totals equal to the column totals? Stuart-Maxwell (the default) estimates the covariance of the differences under the null; `.Bhapkar` estimates it without that assumption and gives a slightly larger statistic. Both have k - 1 degrees of freedom. A category that never occurs, or a table with all counts on the diagonal, makes the covariance singular and gives NaN. For a 2 x 2 table, Bowker's test, both homogeneity tests and Cochran's Q all equal McNemar's chi-squared test without correction.

**Cochran's Q** takes one row per subject with one value per treatment, each 0 or 1. Every row needs the same number of values, at least 2. When every subject has the same outcome under all treatments, Q is NaN.

**DataFrame input.** `paired_table` builds the square table from two columns holding the first and second measurement, both String or both Int / Bool. Rows with a null in either column are left out. The labels are the categories found in either column of the remaining rows, sorted, so row i and column i are the same category even when a category appears in only one of the columns. `cochran_q_from_df` takes one column per treatment, each Bool or numeric with values 0 and 1, and leaves out rows with a null or NaN in any of them:

```odin
t, _ := st.paired_table(&df, "before", "after")
defer st.table_destroy(&t)
sym, _ := st.bowker(t.counts)
hom, _ := st.marginal_homogeneity(t.counts)

q, _ := st.cochran_q_from_df(&df, {"treatment_a", "treatment_b", "treatment_c"})
```

For paired numeric columns, `paired_values` (section 17) gives the two slices for `sign_test_paired`.

## 20. Repeated measures

In a repeated-measures design every subject is measured under every condition: the same patients at several visits, the same participants in each version of a task. The subjects differ from each other far more than the conditions do, so the tests here compare the conditions *within* each subject. For two conditions, use the paired tests of sections 11 and 13 (`t_test_paired`, `wilcoxon_signed_rank`). For more, there are three tests:

| Procedure | Question | Like |
|---|---|---|
| `friedman(x)` | do the conditions differ? Rank-based | scipy `friedmanchisquare`, R `friedman.test` |
| `page_trend_test(x, predicted_ranks, method)` | do the values rise in a predicted order? Rank-based | scipy `page_trend_test` |
| `anova_rm(y, subject, within, names)` | do the condition means differ? One or more within-subject factors | statsmodels `AnovaRM`; sphericity as R's `car::Anova` and `afex` |

`friedman` and `page_trend_test` take the data as a table, `x[i][j]` for subject i under condition j, every row the same length. `anova_rm` takes long format, one value per row, so it can handle several factors.

### Friedman's test and Kendall's W

`friedman(x)` ranks the values within each subject, ties sharing the mean rank, and asks whether some conditions have higher ranks than others. It returns `Friedman_Result{statistic, p_value, df, kendall_w}`. The statistic is corrected for ties and compared with chi-squared on k - 1 degrees of freedom.

`kendall_w` is Kendall's coefficient of concordance, `statistic / (n (k - 1))`. It runs from 0, when the subjects rank the conditions in unrelated orders, to 1, when they all rank them alike. It is the usual effect size to report with Friedman's test.

### Page's trend test

When the conditions have a natural order, such as doses, sessions or difficulty levels, and the question is whether the values *rise* along that order, Page's L test has more power than Friedman's. `page_trend_test(x)` assumes the columns are already in the predicted order of increasing values. Otherwise, `predicted_ranks` gives the predicted rank of each column, a permutation of 1 ..= k. L adds up the within-row ranks of each column times its predicted rank, so a large L supports the trend. The test is one-sided. For a falling trend, reverse the predicted ranks.

| `method` | p-value |
|---|---|
| `.Auto` (default) | exact for k <= 8 conditions and at most 20 subjects (at most 12 when k > 3), otherwise normal |
| `.Exact` | the exact permutation distribution; up to 10 conditions, any number of subjects |
| `.Asymptotic` | the normal approximation with Page's mean and variance |

The exact distribution treats each subject's ranks as randomly ordered, with that subject's ties as observed. Without ties this is Page's own distribution. With ties, scipy differs: it truncates L to an integer and ignores the ties. As a result its p-value can be several times too large. In scipy's own example it is 0.00182 where the exact value is 0.000384. The normal approximation has no tie correction, the same as in scipy.

The exact computation enumerates the k! orderings of each distinct pattern of ranks. With 10 conditions, this takes about 60 ms per pattern.

### Repeated-measures ANOVA

`anova_rm(y, subject, within, names)` tests the within-subject factors and their interactions:
- **`y[i]`** is a measurement.
- **`subject[i]`** says whose measurement it is.
- **`within[f][i]`** is its level in factor f.

Subjects and levels can be any non-negative integers. Every subject needs exactly one value in every cell, so the design must be balanced. With `aggregate = true`, several values in one cell are averaged first, which matches statsmodels' `aggregate_func = "mean"`. A subject with a missing cell gives `ok = false`; leave such subjects out, or use a mixed model (section 26), which allows them.

`anova_rm_from_df(&df, response, subject, within)` reads long-format columns from a DataFrame. The response is numeric, and the subject and factors are String, Int or Bool columns. Rows with a null are left out.

Both return an `Rm_Anova_Result{terms, n_subjects, ss_subjects}`. Free it with `anova_rm_destroy`. `anova_rm_summary` formats it as a table. The terms are every factor and every interaction, in the order a, b, a:b. Each term is tested against its own interaction with the subjects, as in statsmodels' `AnovaRM`.

| Field of `Rm_Term` | Meaning |
|---|---|
| `name` | the factor, or `"a:b"` for an interaction |
| `df`, `df2` | numerator and error degrees of freedom; `df2 = df (subjects - 1)` |
| `sum_sq`, `sum_sq_error` | sums of squares of the term and of its interaction with the subjects |
| `f`, `p_value` | the F test, assuming sphericity |
| `gg_epsilon`, `p_gg` | Greenhouse-Geisser epsilon, and the p-value with both df multiplied by it |
| `hf_epsilon`, `p_hf` | Huynh-Feldt epsilon, and the p-value with both df multiplied by `min(hf_epsilon, 1)` |
| `mauchly_w`, `mauchly_p` | Mauchly's test of sphericity |
| `partial_eta_squared` | `sum_sq / (sum_sq + sum_sq_error)` |
| `generalized_eta_squared` | `sum_sq` over itself plus every error sum of squares, the subjects included, as R's `ez` and `afex` |

**Sphericity.** The F test assumes that the differences between any two conditions have the same variance. When some conditions are closer in time or in kind, this usually fails, and the F test then rejects too often. Mauchly's test checks the assumption, but it has little power in small samples, so many analysts correct the degrees of freedom whenever a factor has more than two levels:
- **Greenhouse-Geisser** epsilon lies between 1 / df and 1, where 1 means the assumption holds. Multiplying both degrees of freedom by epsilon gives a conservative test.
- **Huynh-Feldt** epsilon is less conservative. With within-subject factors only, its Lecoutre-corrected form, used by R's `car` and `afex`, is the same as Huynh and Feldt's original: `(n df ε_GG - 2) / (df (n - 1 - df ε_GG))` for n subjects. It is reported as computed and may exceed 1; `p_hf` caps it at 1, as `ezANOVA` and `afex` do.

A term with one degree of freedom, a factor with two levels for example, is always spherical. Both epsilons are then 1, its corrected p-values equal `p_value`, and Mauchly's W is NaN. Mauchly's test also needs more subjects than the term has degrees of freedom; with fewer, W is NaN while the epsilons are still computed. Its p-value includes the second-order term of R's `mauchly.test`, which is why it differs slightly from SAS and SPSS.

### Example: depression after an earthquake

These are the data that Howell (*Statistical Methods for Psychology*) adapted from Nolen-Hoeksema and Morrow: depression scores of 25 students at five sessions three weeks apart. Sessions close in time correlate more than distant ones.

```odin
scores := [][]f64 {
    {7, 10, 8, 14, 16}, {3, 4, 8, 5, 6}, {3, 4, 8, 15, 16}, {5, 5, 8, 10, 7}, {5, 7, 9, 7, 12},
    {6, 7, 9, 7, 7}, {3, 9, 11, 8, 8}, {7, 9, 11, 8, 8}, {14, 10, 11, 8, 9}, {8, 3, 11, 8, 11},
    {8, 12, 8, 8, 21}, {8, 10, 11, 9, 11}, {10, 10, 13, 10, 11}, {10, 11, 12, 6, 12}, {12, 11, 12, 19, 7},
    {12, 12, 12, 12, 19}, {13, 12, 12, 13, 14}, {13, 12, 13, 13, 15}, {8, 12, 13, 13, 15}, {14, 10, 13, 14, 15},
    {14, 14, 11, 15, 16}, {14, 14, 14, 7, 6}, {14, 14, 15, 11, 18}, {15, 14, 15, 10, 4}, {16, 17, 16, 21, 19},
}
fr, _ := st.friedman(scores)
fmt.printf("Friedman: chi2 = %.3f, df = %v, p = %.5f, Kendall's W = %.3f\n", fr.statistic, fr.df, fr.p_value, fr.kendall_w)
pg, _ := st.page_trend_test(scores)
fmt.printf("Page:     L = %v, p = %.5f\n", pg.statistic, pg.p_value)

// long format: one value per subject and session
y: [dynamic]f64
subject, session: [dynamic]int
defer {delete(y); delete(subject); delete(session)}
for row, s in scores {
    for v, t in row {
        append(&y, v)
        append(&subject, s)
        append(&session, t)
    }
}
r, _ := st.anova_rm(y[:], subject[:], {session[:]}, {"session"})
defer st.anova_rm_destroy(&r)
t := r.terms[0]
fmt.printf("F = %.3f, df = %v and %v, p = %.4f\n", t.f, t.df, t.df2, t.p_value)
fmt.printf("Mauchly's W = %.4f, p = %.5f\n", t.mauchly_w, t.mauchly_p)
fmt.printf("Greenhouse-Geisser: epsilon = %.3f, p = %.4f\n", t.gg_epsilon, t.p_gg)
fmt.printf("Huynh-Feldt:        epsilon = %.3f, p = %.4f\n", t.hf_epsilon, t.p_hf)
fmt.printf("generalized eta² = %.3f\n", t.generalized_eta_squared)
fmt.print(st.anova_rm_summary(&r, context.temp_allocator))
```

```
Friedman: chi2 = 21.148, df = 4, p = 0.00030, Kendall's W = 0.211
Page:     L = 1217, p = 0.00012
F = 2.726, df = 4 and 96, p = 0.0337
Mauchly's W = 0.2736, p = 0.00066
Greenhouse-Geisser: epsilon = 0.617, p = 0.0625
Huynh-Feldt:        epsilon = 0.693, p = 0.0552
generalized eta² = 0.050
Repeated-measures ANOVA, 25 subjects
Term             F  Num DF   Den DF     Pr > F  Pr > F GG  Pr > F HF  GG eps  HF eps Mauchly W  Mauchly p
session     2.7260       4       96    0.03372    0.06251    0.05523  0.6168  0.6929    0.2736  0.0006566
```

The uncorrected F test is significant at 5%. Mauchly's test, however, rejects sphericity clearly, and after either correction the result is no longer significant. These are the numbers Howell reports from R. The rank tests are less affected by the unequal correlations: both find a change across the sessions, and Page's test finds a rising trend.

## 21. Agreement between raters and Dunn's test

When several people (or instruments, or models) classify or score the same subjects, the question is how far they agree beyond what chance alone would give. The agreement coefficients here are 1 for perfect agreement, 0 for agreement at the level expected by chance, and negative below that.

| Procedure | Measures | Like |
|---|---|---|
| `cohen_kappa(table, weights, scores)` | agreement of two raters; weighted for ordered categories | statsmodels `cohens_kappa`, SAS `PROC FREQ / AGREE`, R `irr::kappa2` |
| `fleiss_kappa(counts, method)` | agreement of several raters, the same number for every subject | statsmodels `fleiss_kappa`, R `irr::kappam.fleiss` |
| `krippendorff_alpha(x, metric)` | agreement of any number of raters, with missing ratings, for nominal, ordinal, interval or ratio data | the `krippendorff` Python package, Krippendorff (2011) |
| `dunn_test(samples, adjust)` | which pairs of groups differ, after a Kruskal-Wallis test | R `FSA::dunnTest`, `PMCMRplus::kwAllPairsDunnTest` |

```odin
NA :: 0h7FF8000000000000

// two raters put 19 subjects into three ordered categories
// (rows: first rater, columns: second)
grades := []f64{0, 4, 1, 0, 8, 0, 0, 1, 5}
k, _ := st.cohen_kappa(grades)
kw, _ := st.cohen_kappa(grades, .Linear)
fmt.printf("Cohen's kappa:     %.4f (95%% CI %.4f to %.4f), z = %.3f, p = %.4f\n", k.kappa, k.ci_low, k.ci_high, k.statistic, k.p_value)
fmt.printf("weighted (linear): %.4f (95%% CI %.4f to %.4f), z = %.3f, p = %.4f\n", kw.kappa, kw.ci_low, kw.ci_high, kw.statistic, kw.p_value)

// 14 psychiatrists each diagnose 10 patients into one of 5 categories:
// counts[i][j] = psychiatrists who put patient i in category j
counts := [][]f64 {
    {0, 0, 0, 0, 14}, {0, 2, 6, 4, 2}, {0, 0, 3, 5, 6}, {0, 3, 9, 2, 0}, {2, 2, 8, 1, 1},
    {7, 7, 0, 0, 0}, {3, 2, 6, 3, 0}, {2, 5, 3, 2, 2}, {6, 5, 2, 1, 0}, {0, 2, 2, 3, 7},
}
f, _ := st.fleiss_kappa(counts)
fmt.printf("Fleiss' kappa:     %.4f, z = %.2f, p = %.3g\n", f.kappa, f.statistic, f.p_value)

// four coders, twelve units, some ratings missing (NaN)
units := [][]f64 {
    {1, 1, NA, 1}, {2, 2, 3, 2}, {3, 3, 3, 3}, {3, 3, 3, 3}, {2, 2, 2, 2}, {1, 2, 3, 4},
    {4, 4, 4, 4}, {1, 1, 2, 1}, {2, 2, 2, 2}, {NA, 5, 5, 5}, {NA, NA, 1, 1}, {NA, 3, NA, NA},
}
for m in st.Alpha_Metric {
    a, _ := st.krippendorff_alpha(units, m)
    fmt.printf("Krippendorff's alpha, %-8v %.3f\n", m, a)
}

// Likert scores for three speakers; Kruskal-Wallis, then Dunn
pooh := []f64{3, 5, 4, 4, 4, 4, 4, 4, 5, 5}
piglet := []f64{2, 4, 2, 2, 1, 2, 3, 2, 2, 3}
tigger := []f64{4, 4, 4, 4, 5, 3, 5, 4, 4, 3}
names := []string{"Pooh", "Piglet", "Tigger"}
kw2, _ := st.kruskal_wallis({pooh, piglet, tigger})
fmt.printf("Kruskal-Wallis: H = %.3f, p = %.5f\n", kw2.statistic, kw2.p_value)
d, _ := st.dunn_test({pooh, piglet, tigger})
defer st.dunn_destroy(&d)
for e in d.pairs {
    fmt.printf("%-6s - %-6s  rank diff %6.2f  z = %7.4f  p = %.6f  Holm p = %.6f\n", names[e.i], names[e.j], e.diff, e.statistic, e.p_value, e.p_adjusted)
}
```

```
Cohen's kappa:     0.4842 (95% CI 0.2137 to 0.7547), z = 3.263, p = 0.0011
weighted (linear): 0.4701 (95% CI 0.1845 to 0.7558), z = 3.297, p = 0.0010
Fleiss' kappa:     0.2099, z = 12.37, p = 3.6e-35
Krippendorff's alpha, Nominal  0.743
Krippendorff's alpha, Ordinal  0.815
Krippendorff's alpha, Interval 0.849
Krippendorff's alpha, Ratio    0.797
Kruskal-Wallis: H = 16.842, p = 0.00022
Pooh   - Piglet  rank diff  14.10  z =  3.7702  p = 0.000163  Holm p = 0.000489
Pooh   - Tigger  rank diff   1.80  z =  0.4813  p = 0.630298  Holm p = 0.630298
Piglet - Tigger  rank diff -12.30  z = -3.2889  p = 0.001006  Holm p = 0.002011
```

The first table is the agreement example of SAS's PROC FREQ documentation, and the numbers are those SAS prints. The psychiatric diagnoses are the worked example of Fleiss' kappa on Wikipedia (0.210), the coded units are Krippendorff's (2011) example, for which he gives 0.743, 0.815, 0.849 and 0.797, and the Likert scores are from the R Companion's chapter on the Kruskal-Wallis test, whose `FSA::dunnTest` output shows the same z-values.

### Cohen's kappa

`cohen_kappa` takes the k x k table of the two raters' classifications as a row-major slice, like the tables of section 19: `table[i * k + j]` counts the subjects that the first rater put in category i and the second in category j. kappa compares the share of subjects on the diagonal with the share that two raters with these margins would reach by chance.

It returns a `Kappa_Result`:

| Field | Meaning |
|---|---|
| `kappa` | Cohen's kappa |
| `std_error` | its asymptotic standard error (Fleiss, Cohen and Everitt 1969), for the confidence interval |
| `std_error0` | its standard error when the true kappa is 0, for the test |
| `statistic`, `p_value` | z = kappa / `std_error0` and its p-value for `alternative` |
| `ci_low`, `ci_high` | confidence interval at `confidence`, kappa ± z · `std_error` |
| `kappa_max` | the largest unweighted kappa the two raters' margins allow |

**Weights.** For ordered categories, a disagreement between neighbouring categories is less serious than one between the extremes. `.Linear` weights count a disagreement in proportion to the distance |s_i − s_j| between the category scores (Cicchetti-Allison), `.Quadratic` in proportion to its square (Fleiss-Cohen; the quadratically weighted kappa is close to an intraclass correlation). The scores are 0, 1, ..., k − 1 unless `scores` gives them; they must not decrease, and equal scores merge two categories. `.None`, the default, counts every disagreement fully, and then `scores` is not used.

kappa is NaN when both raters put every subject in one and the same category. When only one of them does, kappa is 0, both standard errors are 0 and z is NaN.

### Fleiss' kappa

`fleiss_kappa` takes one row per subject with the number of raters who chose each category: `counts[i][j]` raters put subject i in category j. Every subject needs the same number of raters, at least 2, but they do not have to be the same people. It returns `Fleiss_Result{kappa, std_error, statistic, p_value}`:
- **`.Fleiss`** (the default): chance agreement is computed from the overall share of each category (Fleiss 1971). The standard error is the one under kappa = 0 of Fleiss, Nee and Landis (1979), which R's `irr::kappam.fleiss` also uses for its z test.
- **`.Randolph`**: Randolph's free-marginal kappa, where chance agreement assumes all k categories equally likely. It suits designs where the raters did not know how many subjects belong to each category. Its standard error, z and p-value are NaN.

kappa is NaN when all ratings fall in one category.

### Krippendorff's alpha

`krippendorff_alpha(x, metric)` takes one row per unit (subject) with the values that the raters gave it, NaN for a missing rating; rows may differ in length. Data with one row per rater must be transposed first. alpha compares the disagreement within units with the disagreement between all pairs of values, so units with fewer than two values carry no information and are left out. Unlike the kappas, it handles any number of raters, missing ratings and four levels of measurement:

| `metric` | Distance between values c and k | For |
|---|---|---|
| `.Nominal` (default) | 0 if equal, 1 otherwise | categories |
| `.Ordinal` | from the number of values ranked between c and k | ordered categories; only the order of the values matters |
| `.Interval` | (c − k)² | measurements on an interval scale |
| `.Ratio` | ((c − k) / (c + k))², 0 for c = k = 0 | measurements with a true zero; values must be ≥ 0 |

alpha is NaN when no unit has two values or when all values are equal.

### Dunn's test

A significant Kruskal-Wallis test (section 13) says that some groups differ, not which ones. `dunn_test(samples, adjust)` compares every pair:
- It ranks all values together, ties getting their mean rank, as the Kruskal-Wallis test does.
- For groups i and j, z is the difference of their mean ranks divided by its standard error under the null. The variance is corrected for ties.
- The two-sided p-values are adjusted with `p_adjust` (section 16), by Holm's method unless `adjust` says otherwise.

It returns a `Dunn_Result` to free with `dunn_destroy`. `mean_ranks` holds each group's mean rank, and `pairs` holds one `Dunn_Pair{i, j, diff, std_error, statistic, p_value, p_adjusted}` per pair, in the order (0, 1), (0, 2), ..., (1, 2), .... `diff` is the mean rank of group i minus that of group j, and `p_value` is unadjusted. When all values are equal, the statistics and p-values are NaN.

### DataFrame input

- `cohen_kappa_from_df(&df, first, second, weights)` takes two columns with the two raters' classifications, both String or both Int / Bool. It builds the table with `paired_table`. The categories are sorted, so weighted kappas use equally spaced scores in sorted order: numeric order for Int columns, alphabetical for String ones.
- `fleiss_kappa_from_df(&df, raters)` takes one column per rater and one row per subject, all String or all Int / Bool.
- `krippendorff_alpha_from_df(&df, raters, metric)` takes one column per rater and one row per unit. Int, Float and Bool columns give their values; String columns are allowed with the nominal metric only.

Rows with a null in either column are left out of Cohen's kappa. They are also left out of Fleiss' kappa, which needs the same number of raters for every subject. For Krippendorff's alpha a null is a missing rating.

```odin
k, _ := st.cohen_kappa_from_df(&df, "rater_a", "rater_b", .Quadratic)
f, _ := st.fleiss_kappa_from_df(&df, {"rater_a", "rater_b", "rater_c"})
a, _ := st.krippendorff_alpha_from_df(&df, {"rater_a", "rater_b", "rater_c"}, .Ordinal)
```

For Dunn's test, `grouped_values` (section 17) splits a column by groups:

```odin
g, _ := st.grouped_values(&df, "score", "speaker")
defer st.groups_destroy(&g)
d, _ := st.dunn_test(g.samples)
defer st.dunn_destroy(&d)
```

## 22. Permutation tests and the bootstrap

The tests of the earlier sections each come with a formula for the distribution of their statistic. Resampling needs no such formula: it recomputes the statistic on rearranged or resampled copies of the data, and reads the answer from those values. This works for any statistic you can compute, such as a trimmed mean, a ratio of medians or a difference of two correlations, and it needs no assumption about the shape of the data.

- A **permutation test** asks whether an observed statistic is unusual among the values it takes when the data are rearranged in every way the null hypothesis allows.
- The **bootstrap** gives a confidence interval and a standard error for a statistic, from its values on samples drawn with replacement from the data.

Both take the statistic as a procedure of the samples. `user_data` passes any extra data your statistic needs. Random rearrangements and resamples are drawn in blocks of 256, each from its own generator seeded from `context.random_generator`, so a seeded generator (section 6) gives the same result on every run, with any number of threads:

```odin
Statistic_Proc :: #type proc(samples: [][]f64, user_data: rawptr) -> f64
```

### Permutation tests

`permutation_test(samples, statistic, user_data, type, alternative, n_resamples)` returns a `Permutation_Result{statistic, p_value, exact, n_resamples, null_distribution}`. `type` says what the null hypothesis allows to be exchanged:

| `type` | Null hypothesis | Rearrangements | Like scipy's |
|---|---|---|---|
| `.Independent` (default) | all samples come from one distribution | every split of the pooled values into groups of the sample sizes: N! / (n₁! ⋯ n_k!) | `"independent"` |
| `.Paired` | within each observation, the values of the samples are exchangeable (before and after, say) | every reordering within each observation: (k!)ⁿ; for one sample, every choice of signs: 2ⁿ | `"samples"` |
| `.Pairings` | the samples are not associated | every ordering of each sample but the first: (n!)^(k-1); for one sample, its orderings | `"pairings"` |

When there are at most `n_resamples` rearrangements (9999 by default), the test evaluates all of them. This is an **exact test**, `exact` is true, and the p-value is the share of rearrangements with a statistic at least as extreme as the observed one. With more, it evaluates `n_resamples` random ones, and the p-value is (b + 1) / (R + 1): b random rearrangements as extreme as the observed one, out of R, with the observed arrangement counted once more. This keeps the p-value from ever being 0. Pass `PERMUTATION_ALL` as `n_resamples` to always enumerate.

`.Greater` is the share at or above the observed value, `.Less` the share at or below, and `.Two_Sided` twice the smaller of the two, capped at 1. Values within a relative 1e-14 of the observed one (an absolute 1e-14 near 0) count as equal to it, as in scipy. Rearrangements that give the same statistic in exact arithmetic often differ in the last bit in floating point (0.1 + 0.2 is not 0.3), and would otherwise be lost. In the means example below, four of the 1716 splits tie with the observed difference only up to rounding.

For `.Pairings`, scipy counts (n!)^k rearrangements instead of (n!)^(k-1). Each distinct pairing then appears n! times, so the p-value is the same, but scipy falls back to random sampling much sooner: for a correlation of 7 pairs, wotan enumerates the 5040 orderings, and scipy samples from 7!² = 25 million.

Three common cases have their own procedures:

| Procedure | Statistic | `type` |
|---|---|---|
| `permutation_test_means(x, y, alternative, n_resamples)` | mean(x) - mean(y) | `.Independent` |
| `permutation_test_paired(x, y, alternative, n_resamples)` | mean of x[i] - y[i] | `.Paired` (signs of the differences) |
| `permutation_test_correlation(x, y, alternative, n_resamples)` | Pearson's r | `.Pairings` |

With `keep_null = true`, `null_distribution` holds the statistic of every rearrangement evaluated; free it with `delete`.

### The bootstrap

`bootstrap(samples, statistic, user_data, confidence, method, n_resamples, paired)` draws `n_resamples` (9999) resamples of the same sizes with replacement and computes the statistic on each. It returns a `Bootstrap_Result{statistic, ci_low, ci_high, standard_error, bootstrap_distribution}`. Each sample is resampled on its own. With `paired = true`, the same observations are drawn from every sample, so pairs stay together; use this for a correlation or a paired difference.

| `method` | Interval |
|---|---|
| `.BCa` (default) | bias-corrected and accelerated: the percentile interval at levels moved by the bias of the bootstrap distribution and by its skewness from the jackknife (Efron and Tibshirani). Usually the most accurate. |
| `.Percentile` | the (1 - confidence) / 2 and (1 + confidence) / 2 quantiles of the bootstrap distribution |
| `.Basic` | the percentile interval reflected about the observed statistic: 2 θ̂ - upper, 2 θ̂ - lower |

`standard_error` is the standard deviation of the bootstrap distribution. Quantiles interpolate linearly, as numpy's `percentile` does. With `keep_distribution = true`, `bootstrap_distribution` holds the resampled statistics; free it with `delete`. `bootstrap_interval(samples, statistic, distribution, ...)` computes the interval from a distribution you already have. Use it to get another method or confidence level without resampling again, or with resamples you drew yourself.

For BCa, resample statistics within a relative 1e-14 of the observed one count as ties, as in the permutation tests. scipy counts only exact ties. A resample whose statistic equals the observed one in exact arithmetic can differ from it in the last bit. With small samples, many resamples do, and scipy's interval then shifts. In validation, 7 of 81 BCa intervals had an end moved by up to 10% of the interval's width, and one was NaN. The BCa interval is NaN when the whole bootstrap distribution lies on one side of the observed statistic, or when the jackknife values are all equal, as for constant data.

```odin
// trimmed mean: drop the smallest and largest value
trimmed_mean :: proc(s: [][]f64, _: rawptr) -> f64 {
    x := s[0]
    lo, hi, sum := x[0], x[0], 0.0
    for v in x {
        lo = min(lo, v)
        hi = max(hi, v)
        sum += v
    }
    return (sum - lo - hi) / f64(len(x) - 2)
}

main :: proc() {
    gen := rand.create(42)
    context.random_generator = rand.default_random_generator(&gen)

    control := []f64{7.4, 6.1, 8.3, 7.4, 5.9, 6.8, 7.0}
    treated := []f64{5.2, 6.1, 4.9, 6.6, 5.8, 6.1}
    r, _ := st.permutation_test_means(control, treated)
    fmt.printf("difference %.4f, p = %.5f, exact: %v over %v splits\n", r.statistic, r.p_value, r.exact, r.n_resamples)

    before := []f64{0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0}
    after := []f64{1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4}
    pr, _ := st.permutation_test_paired(after, before, .Greater)
    fmt.printf("paired: mean change %.2f, p = %.6f\n", pr.statistic, pr.p_value)

    incomes := []f64{31.5, 28.0, 45.2, 39.9, 27.3, 152.0, 33.8, 41.0, 36.4, 29.9, 38.7, 44.1}
    s := [][]f64{incomes}
    b, _ := st.bootstrap(s, trimmed_mean)
    fmt.printf("trimmed mean %.3f, 95%% BCa interval [%.3f, %.3f], standard error %.3f\n", b.statistic, b.ci_low, b.ci_high, b.standard_error)
}
```

```
difference 1.2024, p = 0.01632, exact: true over 1716 splits
paired: mean change 1.58, p = 0.001953
trimmed mean 36.850, 95% BCa interval [32.039, 58.930], standard error 8.093
```

The first two tests are exact. The two-sided p-value of the means is 7/429 = 0.01632, and the paired one is 2/1024, both over every arrangement. The bootstrap interval is far from symmetric around 36.85, because one income of 152 is still in the trimmed mean whenever a resample draws it twice.

**Speed and threads.** The statistic is called once per rearrangement or resample, so the cost is n_resamples times that of the statistic. With `parallel = true`, `permutation_test` and `bootstrap` evaluate the random rearrangements and resamples on several threads, with the same result as without it. Your statistic is then called from several threads at once, each with that thread's context (allocator and temp allocator), so it must not change shared state, `user_data` included. The three prebuilt permutation tests always run in parallel; exact enumerations run on one thread. On the test machine (16 threads), a permutation test of two samples of 50 with 9999 rearrangements takes about 9 ms on one thread and 1.4 ms in parallel, and a BCa bootstrap of 9999 resamples of 50 values 4 ms and 0.8 ms. Scratch memory comes from `context.temp_allocator` and is released before they return; the statistic may use the temp allocator too.

### Dependent data: block bootstraps

Resampling single observations assumes they are independent. For a time series, whose neighbouring values are alike, it understates the uncertainty. `resample = .Moving_Block` draws blocks of `block_size` consecutive values (Künsch), each starting anywhere in the series, until n values are drawn. `.Stationary` draws blocks of random length with mean `block_size`, wrapping around the end of the series (Politis and Romano). The dependence within a block is kept. Choose `block_size` longer than the range of the dependence. With `paired`, every sample takes the same blocks. BCa assumes independent observations, so use `.Percentile` or `.Basic` with blocks.

The mean annual flow of the Nile over a century, where wet and dry years come in runs:

```odin
mean :: proc(s: [][]f64, _: rawptr) -> f64 {
    m := 0.0
    for v in s[0] {m += v}
    return m / f64(len(s[0]))
}

main :: proc() {
    gen := rand.create(7)
    context.random_generator = rand.default_random_generator(&gen)

    // annual flow of the Nile at Aswan, 1871-1970 (10^8 m³)
    nile := []f64{1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960, 1180, 799, 958, 1140, 1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840, 874, 694, 940, 833, 701, 916, 692, 1020, 1050, 969, 831, 726, 456, 824, 702, 1120, 1100, 832, 764, 821, 768, 845, 864, 862, 698, 845, 744, 796, 1040, 759, 781, 865, 845, 944, 984, 897, 822, 1010, 771, 676, 649, 846, 812, 742, 801, 1040, 860, 874, 848, 890, 744, 749, 838, 1050, 918, 986, 797, 923, 975, 815, 1020, 906, 901, 1170, 912, 746, 919, 718, 714, 740}
    s := [][]f64{nile}
    iid, _ := st.bootstrap(s, mean, method = .Percentile)
    blk, _ := st.bootstrap(s, mean, method = .Percentile, resample = .Moving_Block, block_size = 10)
    sta, _ := st.bootstrap(s, mean, method = .Percentile, resample = .Stationary, block_size = 10)
    fmt.printf("mean %.1f\n", iid.statistic)
    fmt.printf("iid:          se %.1f  95%% [%.1f, %.1f]\n", iid.standard_error, iid.ci_low, iid.ci_high)
    fmt.printf("moving block: se %.1f  95%% [%.1f, %.1f]\n", blk.standard_error, blk.ci_low, blk.ci_high)
    fmt.printf("stationary:   se %.1f  95%% [%.1f, %.1f]\n", sta.standard_error, sta.ci_low, sta.ci_high)
}
```

```
mean 919.4
iid:          se 16.8  95% [887.4, 953.2]
moving block: se 32.0  95% [858.6, 981.2]
stationary:   se 35.2  95% [855.5, 992.9]
```

The iid bootstrap gives the textbook s/√n; blocks of ten years double it, in line with a Newey-West standard error of the mean (29 to 39 for 5 to 15 lags, statsmodels).

## 23. Kernel density estimation

A kernel density estimate is a smooth version of a histogram. It places a small bump, the *kernel*, on every observation and averages them. The width of the bumps, the *bandwidth*, decides how smooth the result is. Too small a bandwidth gives a spike at every observation; too large a bandwidth hides the shape of the data, such as two peaks. Choosing the bandwidth matters far more than choosing the kernel.

| Procedure | What it does | Like |
|---|---|---|
| `kde(x, options)` | the estimate for one variable; free with `kde_destroy` | R's `density`, statsmodels' `KDEUnivariate` |
| `kde_pdf`, `kde_logpdf`, `kde_cdf`, `kde_sf` | density, log density, P(X <= x) and P(X > x) at a point | |
| `kde_evaluate(&k, points)`, `kde_grid(&k, n, cut)` | the density at many points, or on R's grid | `density()$y` |
| `kde_sample(&k, n)` | random draws from the estimate | scipy's `resample` |
| `kde_bandwidth(x, rule, bins, lower, upper)` | a bandwidth from one of R's rules | R's `bw.nrd0`, `bw.nrd`, `bw.SJ`, `bw.ucv`, `bw.bcv` |
| `gaussian_kde(points, factor, bw_factor, weights)` | the estimate for several variables; free with `gaussian_kde_destroy` | scipy's `gaussian_kde` |

### Example: Old Faithful

The eruptions of the Old Faithful geyser last either about 2 or about 4.5 minutes, a classic two-peaked sample. These are the first 15 durations of R's `faithful` data:

```odin
eruptions := []f64{3.6, 1.8, 3.333, 2.283, 4.533, 2.883, 4.7, 3.6, 1.95, 4.35, 1.833, 3.917, 4.2, 1.75, 4.7}
for rule in st.Bandwidth_Rule {
    bw, _ := st.kde_bandwidth(eruptions, rule)
    fmt.printf("%-19v %.4f\n", rule, bw)
}

k, _ := st.kde(eruptions, {rule = .Sheather_Jones})
defer st.kde_destroy(&k)
fmt.printf("density at 2 and 3: %.4f, %.4f\n", st.kde_pdf(&k, 2), st.kde_pdf(&k, 3))
fmt.printf("P(X <= 3) = %.4f, P(X > 5) = %.4f\n", st.kde_cdf(&k, 3), st.kde_sf(&k, 5))
xs, ys := st.kde_grid(&k, 256) // for a plot
defer delete(xs)
defer delete(ys)
fmt.printf("grid from %.4f to %.4f\n", xs[0], xs[len(xs) - 1])
```

```
Silverman           0.5896
Scott               0.6944
Sheather_Jones      0.4226
Sheather_Jones_Dpi  0.5438
Ucv                 0.5673
Bcv                 0.7494
density at 2 and 3: 0.2877, 0.1813
P(X <= 3) = 0.3960, P(X > 5) = 0.0473
grid from 0.4822 to 5.9678
```

The rules disagree by almost a factor of two. The rules of thumb (Silverman, Scott) assume roughly normal data and smooth a two-peaked sample too much; Sheather-Jones looks at the data's own curvature and gives the smallest bandwidth here, which keeps the two peaks apart.

### Options

`Kde_Options` has zero-value defaults that give R's `density()`: a Gaussian kernel and Silverman's bandwidth.

| Field | Meaning |
|---|---|
| `kernel` | the kernel shape (table below); `.Gaussian` by default |
| `rule` | the bandwidth rule when no bandwidth is given; `.Silverman` by default |
| `bandwidth` | a bandwidth of your own (> 0); the rule is then ignored |
| `adjust` | multiplies the bandwidth, as R's `adjust`; 2 smooths twice as much |
| `weights` | one non-negative weight per value (normalised to sum 1); values with weight 0 are left out |
| `bins` | bins of the Sheather-Jones and cross-validation rules; 1000 by default, as R |

`kde` copies and sorts the data, so the slice can be freed or changed afterwards. With weights, the bandwidth rules still use the unweighted data, as R does; for a weighted sample, consider giving the bandwidth yourself.

### Kernels and the meaning of the bandwidth

The **bandwidth is the standard deviation of the kernel**, as in R. A rule therefore gives about the same amount of smoothing whichever kernel you pick. Each kernel except the Gaussian is zero outside an interval, given here for the kernel in its usual form on [-1, 1]; with bandwidth h it is stretched to ±h / `kernel_std(kernel)`.

| `Kernel` | Form on [-1, 1] | `kernel_std` | R | statsmodels |
|---|---|---|---|---|
| `.Gaussian` | normal density (all of the line) | 1 | `"gaussian"` | `"gau"` |
| `.Epanechnikov` | 3/4 (1 - t²) | 0.4472 | `"epanechnikov"` | `"epa"` |
| `.Uniform` | 1/2 | 0.5774 | `"rectangular"` | `"uni"` |
| `.Triangular` | 1 - \|t\| | 0.4082 | `"triangular"` | `"tri"` |
| `.Biweight` | 15/16 (1 - t²)² | 0.3780 | `"biweight"` | `"biw"` |
| `.Triweight` | 35/32 (1 - t²)³ | 0.3333 | | `"triw"` |
| `.Tricube` | 70/81 (1 - \|t\|³)³ | 0.3795 | | `"tric"` |
| `.Cosine` | π/4 cos(πt/2) | 0.4352 | `"optcosine"` | `"cos"` |
| `.Raised_Cosine` | (1 + cos πt) / 2 | 0.3589 | `"cosine"` | `"cos2"` |

On the edge of its interval a kernel is 0, as in R.

**statsmodels** uses a different convention: its bandwidth is the half-width of the kernel, so its `bw` for the Epanechnikov kernel smooths less than the same number here. Its bandwidth h corresponds to `h * kernel_std(kernel)` here (`h * kernel_std(.Raised_Cosine) / 2` for its `"cos2"`, which lives on [-1/2, 1/2]). **scipy's** `gaussian_kde` takes a factor that multiplies the standard deviation of the data (weighted when there are weights); for one variable its bandwidth is that factor times the standard deviation.

### Bandwidth rules

All are R's. They use the data without the weights.

| `Bandwidth_Rule` | R | How |
|---|---|---|
| `.Silverman` | `bw.nrd0` (default of `density`) | 0.9 min(sd, IQR / 1.34) n^(-1/5); falls back to sd, then \|x[0]\|, then 1 when the minimum is 0 |
| `.Scott` | `bw.nrd` | 1.06 min(sd, IQR / 1.34) n^(-1/5) |
| `.Sheather_Jones` | `bw.SJ(method = "ste")` | solves Sheather and Jones' equation for the bandwidth that minimises the asymptotic error, estimating the curvature from the data |
| `.Sheather_Jones_Dpi` | `bw.SJ(method = "dpi")` | the same in one direct step |
| `.Ucv` | `bw.ucv` | minimises the unbiased (least-squares) cross-validation criterion |
| `.Bcv` | `bw.bcv` | minimises the biased cross-validation criterion |

The IQR uses R's default quantiles (type 7). scipy's `"scott"` and `"silverman"` and statsmodels' `"scott"` and `"silverman"` are other formulas with the same names: scipy's use the standard deviation alone (n^(-1/5) sd and (3n/4)^(-1/5) sd for one variable), statsmodels' use 1.059 and 0.9 with IQR / 1.349.

The last four follow R's code exactly, including its approximation: the pairwise distances are binned. The range of the data times 1.01 is cut into `bins` bins of width d, and a pair counts as d times the difference of its bin numbers (bin numbers truncate x / d toward 0, so the results change slightly when the data are shifted). Unlike R, the bandwidth is then found to full precision. R stops its search at a tolerance of 0.1 * lower, about 1% of the bandwidth, so R prints values that differ from these in the third digit; on the same data R's own search algorithm, ported, reproduces R's printed digits.

`lower` and `upper` give the interval that `.Sheather_Jones`, `.Ucv` and `.Bcv` search; 0 gives R's defaults, 0.1 hmax and hmax with hmax = 1.144 n^(-1/5) times the scale (min(sd, IQR/1.349) for Sheather-Jones, sd for the cross-validations). For Sheather-Jones, a default interval is widened until it holds the solution, as in R; a given interval without a solution gives `ok = false`. The cross-validations return the smallest value of their criterion in the interval. When that lies at an end of the interval (R warns there), the end is returned, and a wider interval may hold a better minimum: on R's `rnorm(100)` after `set.seed(123456)`, the default interval ends at 0.4525, while `lower = 0.01, upper = 1` finds the UCV minimum at 0.5484.

The cross-validations often end at an end of R's default interval: on six normal samples of 500 to 20,000 values, 3 of the 12 UCV and BCV minima lay at hmax. With very many observations the binning also distorts them, because every pair in the same bin counts as distance 0: with 100,000 normal values UCV falls to the lower end, 0.1 hmax. Sheather-Jones is the safer choice for large samples (or raise `bins`).

`kde_bandwidth` gives `ok = false` with fewer than 2 values or a non-finite one, and when a rule gives no positive bandwidth: Scott's rule when both the standard deviation and the IQR are 0, the binned rules for constant data, or Sheather-Jones for data too sparse to estimate the curvature.

### Densities, tails and draws

`kde_pdf`, `kde_cdf` and `kde_sf` sum over the observations exactly, without R's binning and FFT, so they agree with the definition of the estimate to about 1e-15. Far from the data the Gaussian kernel's density underflows to 0 after about 38 bandwidths; `kde_logpdf` stays finite there. `kde_sf` gives small upper tails accurately, where `1 - kde_cdf` would round to 0.

`kde_grid(&k, n = 512, cut = 3)` evaluates the density on R's grid: n equally spaced points from min(x) - cut * bandwidth to max(x) + cut * bandwidth. For points of your own, use `kde_evaluate`. Delete the returned slices.

`kde_sample(&k, n)` draws from the estimate: an observation picked by weight, plus a draw from the kernel. It uses `context.random_generator`, so a seeded generator repeats the draws.

Speed: each density or distribution value looks only at the observations within reach of the kernel (for the Gaussian, those whose terms are not below 1e-17 of the total). `kde_evaluate`, `kde_grid` and `gaussian_kde_evaluate` compute large sets of points on several threads, with the same result as on one. The 512-point grid of a Gaussian estimate takes about 0.5 ms for 1000 observations, 20 ms for 100,000 and 0.12 s for a million; building the estimate (sorting, bandwidth) takes about as long. Sheather-Jones takes 20 ms for 100,000 observations.

### Several variables: gaussian_kde

`gaussian_kde(points, factor, bw_factor, weights)` is scipy's `gaussian_kde`. Each row of `points` is one observation of d variables. The kernel is a d-dimensional normal density whose covariance is the data covariance (weighted as numpy's `cov` with `aweights`) times factor². The factor is Scott's neff^(-1/(d+4)) by default, Silverman's (neff (d+2) / 4)^(-1/(d+4)) with `factor = .Silverman`, or `bw_factor` when it is positive. neff, the effective number of observations, is n without weights and 1 / Σ w² with normalised weights.

```odin
waiting := []f64{79, 54, 74, 62, 85, 55, 88, 85, 51, 85, 54, 84, 78, 47, 83}
pts := make([][]f64, len(eruptions))
for i in 0 ..< len(pts) {
    p := make([]f64, 2)
    p[0], p[1] = eruptions[i], waiting[i]
    pts[i] = p
}
g, _ := st.gaussian_kde(pts)
defer st.gaussian_kde_destroy(&g)
fmt.printf("factor %.4f, density at (4.5, 80): %.6f, at (2, 80): %.2e\n", g.factor,
    st.gaussian_kde_pdf(&g, {4.5, 80}), st.gaussian_kde_pdf(&g, {2, 80}))
```

```
factor 0.6368, density at (4.5, 80): 0.011312, at (2, 80): 9.00e-09
```

Long eruptions come after long waits: a 2-minute eruption after an 80-minute wait is almost impossible.

The result holds `d`, `n`, `neff`, `factor`, the kernel `covariance` (d x d, row-major), the data and the normalised `weights` (nil when equal). `gaussian_kde_pdf`, `gaussian_kde_logpdf` and `gaussian_kde_evaluate` give the density; `gaussian_kde_sample(&g, n)` returns n draws as one slice of n * d values, draw i at `[i*d : (i+1)*d]`. `ok` is false for rows of different lengths, non-finite values, invalid weights, or a singular covariance: n <= d, or all points on a line or plane (scipy raises an error there).

For one variable, `gaussian_kde` with rows of length 1 is scipy's univariate estimate; `kde` with `bandwidth = factor * sd` gives the same densities.

## 24. Generalized linear models

A generalized linear model relates the mean μ of a response to predictors through a link function: g(μ) = Xβ + offset. The response follows a distribution of the chosen family. `glm` fits it by iteratively reweighted least squares (Fisher scoring), like statsmodels' `GLM` and R's `glm`.

```odin
res, ok := st.glm(y, {x1, x2}, {"x1", "x2"}, .Poisson)   // columns of predictors, their names, the family
defer st.glm_destroy(&res)
fmt.print(st.glm_summary(&res, context.temp_allocator))
```

### Families and links

| `Family` | Response | Variance | Default link | Scale |
|---|---|---|---|---|
| `.Gaussian` | any real | 1 | `.Identity` | estimated |
| `.Binomial` | 0/1, a proportion, or successes with `trials` | μ(1 − μ) | `.Logit` | 1 |
| `.Poisson` | counts ≥ 0 | μ | `.Log` | 1 |
| `.Gamma` | > 0 | μ² | `.Inverse` | estimated |
| `.Inverse_Gaussian` | > 0 | μ³ | `.Inverse_Squared` | estimated |
| `.Negative_Binomial` | overdispersed counts ≥ 0 | μ + αμ² | `.Log` | 1 |

Other links: `.Probit`, `.Cloglog`, `.Sqrt`, and any of the above with any family (`.Log` for Gamma is common). Steps that would leave the family's range, such as a negative Poisson mean under the identity link, are halved, as in R.

The estimated scale (dispersion) is Pearson's χ² divided by the residual degrees of freedom, as in R and statsmodels. It multiplies the covariance of the coefficients.

### Options

`Glm_Options` is all zeros by default, which gives the usual model:

| Field | Meaning |
|---|---|
| `link` | `.Default` uses the table above |
| `offset` | added to the linear predictor; log exposure turns a Poisson model of counts into one of rates |
| `trials` | Binomial only: the number of trials of each observation; y then counts the successes |
| `alpha` | Negative_Binomial only: 0 estimates α by maximum likelihood (R's `MASS::glm.nb`); a positive value fixes it (statsmodels' `NegativeBinomial(alpha)`) |
| `no_intercept` | leave out the constant column |
| `use_t` | t statistics and intervals on the residual df (R's choice for the families with an estimated scale); z otherwise (statsmodels) |
| `confidence` | level of the intervals; 0 means 0.95 |
| `max_iter` | IRLS iterations; 0 means 100 |

### The result

`Glm_Result` holds everything a summary needs. Free it with `glm_destroy`.

| Field | Content |
|---|---|
| `names`, `params`, `std_errors`, `statistics`, `p_values`, `ci_low`, `ci_high` | one entry per coefficient, `"Intercept"` first |
| `cov` | covariance of the coefficients, p x p row-major |
| `fitted` | μ for every observation (proportions for Binomial) |
| `deviance`, `null_deviance` | the model's deviance and that of the intercept-only model with the same offset |
| `pearson_chi2`, `scale` | Pearson's χ² and the dispersion |
| `log_likelihood`, `aic`, `bic` | AIC = −2 llf + 2k and BIC = −2 llf + k ln n, with k counting an estimated scale or α (R's convention) |
| `alpha` | the negative binomial's α |
| `n`, `df_model`, `df_resid`, `iterations`, `converged` | |
| `linear_predictor` | η = Xβ + offset for every observation |
| `data` | the data of the fit (design, response, prior weights, offset, options, and the levels of `glm_from_df`'s String predictors), which the diagnostics and refits of section 38 and the marginal means of section 39 use |
| `cov_type`, `clusters` | `.Model`, or the sandwich set by `glm_set_robust_cov` (section 39), and its number of clusters |

statsmodels' `aic` does not count the scale, and its `bic` in 0.13 is deviance-based. The values here are R's `AIC` and `BIC` for Gaussian (identity link), binomial, Poisson and negative binomial fits. For Gamma, inverse Gaussian and other Gaussian fits the log-likelihood uses the Pearson dispersion, as statsmodels; R uses deviance / n there, and `glm_extract_aic` (section 38) gives R's value.

`converged = false` with `ok = true` means the fit ran into a boundary. Complete separation in a logistic model is the usual case: a predictor that splits the 0s from the 1s pushes its coefficient towards infinity. The coefficients are then the last iterate, and the standard errors may be NaN. `ok = false` is reserved for input that cannot be fitted:
- slices of different lengths, or non-finite values;
- y outside the family's range;
- collinear predictors;
- no more observations than coefficients.

### Example: dose and response

The budworm data of Venables & Ripley record how many of 20 moths died at each log dose, by sex:

```odin
dead := []f64{1, 4, 9, 13, 18, 20, 0, 2, 6, 10, 12, 16}
trials := []f64{20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20}
ldose := []f64{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5}
male := []f64{1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0}
fit, _ := st.glm(dead, {male, ldose}, {"male", "ldose"}, .Binomial, {trials = trials})
defer st.glm_destroy(&fit)
fmt.print(st.glm_summary(&fit, context.temp_allocator))
```

```
Generalized linear model: Binomial family, logit link
Observations: 12    Df model: 2    Df residuals: 9
Deviance: 6.75706    Null deviance: 124.876    Pearson chi2: 5.30602    Scale: 1
Log-likelihood: -18.4337    AIC: 42.8675    BIC: 44.3222
Iterations: 6
                 coef     std err         z     P>|z|      [lower      upper]
Intercept      -3.473      0.4685    -7.413  1.23e-13      -4.391      -2.555
male            1.101      0.3558     3.093   0.00198      0.4033       1.798
ldose           1.064      0.1311     8.119   4.7e-16      0.8073       1.321
```

Each unit of log dose multiplies the odds of death by e^1.064 = 2.9. Males have three times the odds of females at the same dose.

### DataFrame input and overdispersion

`glm_from_df(&df, response, predictors, family, options, trials = "", offset = "")` takes the columns by name:
- **Int, Float and Bool predictors** enter as numbers.
- **A String predictor** with L labels enters as L − 1 indicator columns against its first label in sorted order. They are named `"name[T.label]"`, as in patsy and R's treatment contrasts. A column with a single label adds no column.
- **Interactions:** `"a:b"` is the product of a and b, and `"a*b"` stands for a, b and a:b, as in R's and patsy's formulas. The predictors are terms of `model_matrix` (the next subsection), kept in the order given.
- **`trials` and `offset`** name optional columns.
- **Nulls:** a row with a null in any column used is left out.

R's `warpbreaks` data count the breaks of yarn by wool and tension:

```odin
pois, _ := st.glm_from_df(&df, "breaks", {"wool", "tension"}, .Poisson)
defer st.glm_destroy(&pois)
nb, _ := st.glm_from_df(&df, "breaks", {"wool", "tension"}, .Negative_Binomial)
defer st.glm_destroy(&nb)
fmt.printf("Poisson: deviance %.2f on %v df, Pearson chi2 / df = %.2f, AIC %.1f\n", pois.deviance, pois.df_resid, pois.pearson_chi2 / pois.df_resid, pois.aic)
fmt.printf("NB:      alpha = %.4f (theta = %.3f), AIC %.1f\n", nb.alpha, 1 / nb.alpha, nb.aic)
for name, j in nb.names {
    fmt.printf("  %-12s %8.4f  se %.4f (Poisson se %.4f)\n", name, nb.params[j], nb.std_errors[j], pois.std_errors[j])
}
wool_only, _ := st.glm_from_df(&df, "breaks", {"wool"}, .Negative_Binomial)
defer st.glm_destroy(&wool_only)
lr, _ := st.glm_lr_test(&wool_only, &nb)
fmt.printf("tension: LR = %.3f, df = %v, p = %.4g\n", lr.statistic, lr.df, lr.p_value)
```

```
Poisson: deviance 210.39 on 50 df, Pearson chi2 / df = 4.26, AIC 493.1
NB:      alpha = 0.1006 (theta = 9.944), AIC 408.8
  Intercept      3.1620  se 0.1028 (Poisson se 0.0557)
  wool[T.B]     -0.1862  se 0.1010 (Poisson se 0.0516)
  tension[T.L]   0.5114  se 0.1237 (Poisson se 0.0640)
  tension[T.M]   0.2122  se 0.1259 (Poisson se 0.0683)
tension: LR = 15.211, df = 2, p = 0.0004977
```

The Poisson model is overdispersed: Pearson's χ² is four times its degrees of freedom. Its standard errors are too small by about half. The negative binomial absorbs the extra variance with α, and its AIC is much lower. θ = 1/α = 9.944 is R's `glm.nb` result. The labels sort as H, L, M, so high tension is the baseline.

The negative binomial's standard errors are those of the GLM at the estimated α, as in R's `glm.nb`. statsmodels' discrete `NegativeBinomial` reports standard errors from the observed information including α. Its coefficients and α are the same.

### Design matrices: `model_matrix`

Every `*_from_df` fitter of this guide with predictors (`glm_from_df`, `mnlogit_from_df`, `ordinal_from_df`, `cox_ph_from_df`, `mixed_from_df`, `meta_regression_from_df` and the others) builds its columns with `model_matrix`. It is also public, for your own fits and for `bayes_glm`:

```odin
mm, ok := st.model_matrix(&df, {"k5*wc", "age", "inc"}, {required = {"lfp"}})
defer st.model_matrix_destroy(&mm)
// mm.x: n x p row-major; mm.names: "wc[T.yes]", "k5", "k5:wc[T.yes]", "age", "inc"
// mm.rows: the rows of df used (without nulls)
```

The terms and their columns are those of patsy's `dmatrix`, the formula engine of statsmodels:

| Term | Columns |
|---|---|
| `"age"`, an Int, Float or Bool column | its values |
| `"wc"`, a String column | treatment contrasts `wc[T.yes]` against the first level in sorted order (`levels` sets another order) |
| `"k5:wc"` | the products: `k5:wc[T.yes]` |
| `"k5*wc"`, `"a*b*c"` | every main effect and interaction of the parts, by degree |

How it codes and orders the columns:
- **Full rank:** a categorical variable gets treatment contrasts where the model already spans its reference level, through the intercept or a lower-order term. Otherwise it gets all its indicators, named `g[level]`. So an interaction without its main effects, or a model with `no_intercept`, stays full rank. This is patsy's rule; for models with all their lower-order terms it agrees with R's.
- **Order:** by default patsy's. The terms of categorical variables come first, then the terms with numeric variables, grouped by those variables in the order they first appear. `order = .Formula` keeps the order given; the fitters use it.
- **The intercept:** it is in the coding, but its column is left out by default because the fitters add their own. `intercept_column = true` adds it, as patsy does.
- **Other options:** `factors` treats Int or Bool columns as categorical. `required` names further columns, such as the response, whose nulls drop a row.

`model_matrix_new(&mm, &new_df, set)` builds the same columns for other rows, with the levels of the fit, for predictions. `set` holds variables at a value for every row: `{name = "wc", level = "yes"}`, or `{name = "age", value = 10, shift = true}` for ten years more. Interactions follow the variables they contain. `bayes_glm` uses such counterfactual designs for its average effects (see the [Bayesian guide](bayes_guide.md), section 17). `model_matrix_columns` copies the columns for fitters that take one slice per predictor. `factor_codes(&df, name)` gives the group index of each row and the sorted labels, for grouping factors.

### Tests and prediction

- **`glm_lr_test(&restricted, &full)`:** the likelihood-ratio test of nested models, 2(llf_full − llf_restricted) against χ² with the difference in the number of coefficients. Both fits need the same family and observations.
- **`glm_predict(&res, x, offset)`:** returns μ for new rows. Pass the predictors as at fitting, without the intercept column. `glm_prediction` (section 39) adds standard errors and intervals.
- **`glm_summary(&res, allocator)`:** returns the table above as a string.

Residuals, influence measures, variance inflation factors and stepwise selection are in section 38.

### Accuracy

The coefficients come from a QR decomposition of the weighted design at every step, not from the normal equations. Each step solves for the change in β from the working residuals, so data far from zero (values near 10^6) keep their digits.

## 25. Survival analysis

Survival data record how long subjects last until an event: death, relapse, failure, default. Some subjects are still event-free when the study ends or when they drop out. Their times are *censored*: the event lies somewhere after the last time they were seen. Every procedure here takes the times and an event flag per subject: `true` when the event happened at that time, `false` when the subject was censored then.

```odin
km, ok := st.kaplan_meier(weeks, relapsed)        // survival curve
lr, _ := st.logrank_test(weeks, relapsed, group)  // do the curves of the groups differ?
cox, _ := st.cox_ph(weeks, relapsed, {treated, age}, {"treated", "age"})  // hazard ratios
rm, _ := st.rmst_test(weeks, relapsed, group, tau = 23)  // mean time without event up to 23 weeks
```

Section 36 adds (start, stop] data with time-varying covariates, case weights and robust variances, the Nelson-Aalen estimator, Cox residuals, the test of proportional hazards, and competing risks.

The examples use Freireich's leukemia trial: weeks in remission for 21 patients on 6-mercaptopurine (6-MP) and 21 on placebo.

### Kaplan-Meier curves

`kaplan_meier(time, event, options)` estimates S(t), the probability of no event up to and including t, as in R's `survfit` and statsmodels' `SurvfuncRight`. Free the result with `km_destroy`.

```odin
km, _ := st.kaplan_meier(weeks[:21], relapse[:21])   // the 6-MP group
defer st.km_destroy(&km)
for t, i in km.time {
    if km.n_events[i] == 0 {continue}
    fmt.printf("%6.0f %8.0f %7.0f %9.0f %9.4f %8.4f   %.4f  %.4f\n", t, km.n_at_risk[i], km.n_events[i],
               km.n_censored[i], km.survival[i], km.std_error[i], km.ci_low[i], km.ci_high[i])
}
fmt.printf("median %v (%v, %v); S(20) = %.4f\n", km.median, km.median_low, km.median_high, st.km_survival_at(&km, 20))
```

```
  time  at risk  events  censored  survival  std err   [95% interval]
     6       21       3         1    0.8571   0.0764   0.7198  1.0000
     7       17       1         0    0.8067   0.0869   0.6531  0.9964
    10       15       1         1    0.7529   0.0963   0.5859  0.9676
    13       12       1         0    0.6902   0.1068   0.5096  0.9348
    16       11       1         0    0.6275   0.1141   0.4394  0.8960
    22        7       1         0    0.5378   0.1282   0.3370  0.8582
    23        6       1         0    0.4482   0.1346   0.2488  0.8074
median 23 (16, NaN); S(20) = 0.6275
```

The table has one row per distinct time, censorings included; the loop above prints only the rows with events. A NaN upper limit of the median means the upper band never falls below 0.5: the data cannot rule out a long median. The placebo group's median is 8 weeks (4, 12).

`Km_Result` holds:

| Field | Content |
|---|---|
| `time`, `n_at_risk`, `n_events`, `n_censored` | per distinct time; at risk counts the subjects just before the time |
| `survival` | S(t) |
| `std_error` | Greenwood's standard error of S(t) |
| `ci_low`, `ci_high` | the confidence interval of S(t) |
| `median`, `median_low`, `median_high` | the median survival time and its interval |
| `n`, `events` | subjects and events in total |

`Km_Options` is all zeros by default:

| Field | Meaning |
|---|---|
| `conf_type` | how the interval is formed: `.Log` (default, R's choice) exp(log S ± z se(log S)) capped at 1; `.Log_Log` on log(−log S), always inside [0, 1] (Stata, SAS); `.Plain` S ± z se, clipped to [0, 1] |
| `confidence` | level of the intervals; 0 means 0.95 |
| `entry` | delayed entry (left truncation): subject i is at risk only on (entry[i], time[i]], e.g. patients who join a registry some time after diagnosis |

Conventions:
- **The median** is the first time S(t) falls below 0.5. If S(t) is exactly 0.5 on a stretch, the median is the midpoint between the start of that stretch and the time S falls below, as in R. Its interval is where the lower and upper bands cross 0.5. NaN means not reached.
- **Once S(t) = 0** (the last subject at risk had the event), the standard error and the interval are NaN, as R's `NA`.
- **`km_survival_at(&km, t)`** returns S(t): 1 before the first time, NaN after the last observed time (the curve is unknown there) unless it has reached 0.

### Restricted mean survival time

The median is undefined when fewer than half of the subjects have the event, and a hazard ratio assumes that the ratio stays the same over time. The restricted mean survival time (RMST) needs neither: it is the area under the Kaplan-Meier curve up to a time τ, ∫₀^τ S(t) dt, the expected time without event within the first τ time units. Two groups are compared by the difference of their RMSTs, the time gained, or by their ratio.

`km_rmst(&km, tau)` returns the RMST of a curve and its standard error, as R's `print(survfit, rmean = tau)`. `rmst_test(time, event, group, tau, confidence)` compares two groups as survRM2's `rmst2`. With tau = NaN (the default) it takes the smaller of the two groups' largest times, survRM2's default.

```odin
rm, _ := st.rmst_test(weeks, relapse, group)   // group: 0 = 6-MP, 1 = placebo
fmt.printf("tau = %v weeks\n", rm.tau)
for g in 0 ..< 2 {
    fmt.printf("  group %d: RMST %.3f (se %.3f, %.3f to %.3f)\n", rm.labels[g], rm.rmst[g], rm.std_error[g], rm.ci_low[g], rm.ci_high[g])
}
fmt.printf("difference %.3f (%.3f to %.3f), p = %.3g\n", rm.difference, rm.difference_low, rm.difference_high, rm.difference_p)
fmt.printf("ratio %.3f (%.3f to %.3f), p = %.3g\n", rm.ratio, rm.ratio_low, rm.ratio_high, rm.ratio_p)
```

```
tau = 23 weeks
  group 0: RMST 17.909 (se 1.553, 14.865 to 20.953)
  group 1: RMST 8.667 (se 1.377, 5.967 to 11.366)
difference -9.243 (-13.311 to -5.174), p = 8.5e-06
ratio 0.484 (0.339 to 0.690), p = 6.1e-05
```

Over the first 23 weeks, patients on placebo stayed in remission 9.2 weeks less than those on 6-MP: 8.7 weeks against 17.9.

The details:
- **The standard error** is √(Σ A_j² d_j / (n_j (n_j − d_j))) over the event times t_j ≤ τ, with A_j = ∫_{t_j}^τ S(t) dt, as survival and survRM2 compute it. A time where every subject at risk has the event adds nothing, since S = 0 after it.
- **The intervals** are RMST ± z se per group and for the difference; the ratio's interval and test are formed on the log scale by the delta method.
- **`Rmst_Result`** holds `tau`, `labels` (the two group labels in increasing order), `n`, `events`, `rmst`, `std_error`, `ci_low`, `ci_high` per group, then `difference`, `difference_se`, `difference_low`, `difference_high`, `difference_p` and `ratio`, `ratio_low`, `ratio_high`, `ratio_p`. Index 0 is the smaller label; the difference and ratio are group 1 against group 0.
- **ok = false** when tau is not above 0, or lies beyond the last time of a curve that has not reached 0 there (the curve is unknown). `rmst_test` also returns ok = false without exactly two groups, for lengths that differ, a non-finite time or a confidence outside (0, 1).

### Comparing groups: the log-rank test

`logrank_test(time, event, group, options)` tests whether k ≥ 2 groups have the same survival curve, like R's `survdiff` and statsmodels' `survdiff`. At every event time it compares the events in each group with those expected if all groups shared one hazard. The statistic is χ² with k − 1 degrees of freedom. `group` holds any integer label per subject. Free the result with `logrank_destroy`.

```odin
lr, _ := st.logrank_test(weeks, relapse, group)   // group: 0 = 6-MP, 1 = placebo
defer st.logrank_destroy(&lr)
fmt.printf("log-rank: chi2 = %.3f, df = %v, p = %.3g\n", lr.statistic, lr.df, lr.p_value)
for l, j in lr.labels {
    fmt.printf("  group %d: n = %d, observed %v, expected %.2f\n", l, lr.n[j], lr.observed[j], lr.expected[j])
}
```

```
log-rank: chi2 = 16.793, df = 1, p = 4.17e-05
  group 0: n = 21, observed 9, expected 19.25
  group 1: n = 21, observed 21, expected 10.75
```

The placebo group relapsed twice as often as expected under equal curves.

`Logrank_Options` selects relatives of the test, which weight the event times differently:

| `weight` | Weight of an event time | Sensitive to |
|---|---|---|
| `.Log_Rank` (default) | 1 | differences that persist (proportional hazards) |
| `.Gehan_Breslow` | n at risk (the generalised Wilcoxon test) | early differences |
| `.Tarone_Ware` | √n | in between |
| `.Fleming_Harrington` | S(t−)^p (1 − S(t−))^q with the fields `p`, `q` | early (p > 0) or late (q > 0) differences; p = 1, q = 0 is R's `survdiff(rho = 1)` |

`strata` gives each subject a stratum: the groups are compared within each stratum and the comparisons are summed, as in R's `strata()` term. The result's `observed` and `expected` are the unweighted event counts.

`logrank_test_from_df(&df, time, event, group, options, strata = "")` takes DataFrame columns. The event column is Bool or numeric (nonzero = event). Group and strata columns are Int, Bool or String; String labels are numbered in sorted order and returned as `group_labels`. Rows with a null are left out.

### Cox regression

`cox_ph(time, event, x, names, options)` fits the proportional hazards model: the hazard of subject i is h₀(t) exp(xᵢᵀβ), where the baseline hazard h₀ is left unspecified. exp(βⱼ) is the hazard ratio of a unit change in covariate j. The fit maximises Cox's partial likelihood by Newton's method, like R's `coxph` and statsmodels' `PHReg`. There is no intercept: it is absorbed in h₀. Free the result with `cox_destroy`.

```odin
cox, _ := st.cox_ph(weeks, relapse, {placebo}, {"placebo"})
defer st.cox_destroy(&cox)
fmt.print(st.cox_summary(&cox, context.temp_allocator))
fmt.printf("S(10 | placebo) = %.4f, S(10 | 6-MP) = %.4f\n", st.cox_survival(&cox, {1}, 10), st.cox_survival(&cox, {0}, 10))
```

```
Cox proportional hazards model (Efron ties)
Observations: 42    Events: 30
Log partial likelihood: -85.0084    Null: -93.1843    AIC: 172.017    Concordance: 0.6900
Iterations: 6
                 coef   exp(coef)     std err         z     P>|z|      [lower      upper]
placebo         1.572       4.817      0.4124     3.812  0.000138      0.7638        2.38
Likelihood ratio        16.35 on 1 df, p = 5.261e-05
Wald                    14.53 on 1 df, p = 0.0001378
Score (log-rank)        17.25 on 1 df, p = 3.283e-05
```

Patients on placebo relapse at 4.8 times the rate of those on 6-MP at any time. The interval of the hazard ratio is exp() of the coefficient's interval: 2.1 to 10.8.

`Cox_Options` is all zeros by default:

| Field | Meaning |
|---|---|
| `ties` | how events at the same time enter the likelihood: `.Efron` (default, R) or `.Breslow` (statsmodels' default, SAS, Stata). They agree when there are few ties |
| `strata` | stratum of each subject: every stratum gets its own baseline hazard, β is shared |
| `entry`, `weights`, `cluster`, `variance` | (start, stop] rows, case weights and the robust variance: see section 36 |
| `confidence` | level of the intervals; 0 means 0.95 |
| `max_iter` | Newton iterations; 0 means 50 |

`Cox_Result` holds:

| Field | Content |
|---|---|
| `names`, `params`, `hazard_ratios`, `std_errors`, `statistics`, `p_values`, `ci_low`, `ci_high` | per covariate; z statistics, intervals of β |
| `cov` | covariance of β, p x p row-major |
| `robust`, `model_std_errors`, `robust_score_test` | whether the robust variance is used, the standard errors from the inverse information, R's robust score test (section 36) |
| `log_likelihood`, `null_log_likelihood`, `aic` | log partial likelihood at β and at β = 0; AIC = −2 llf + 2p |
| `lr_test`, `wald_test`, `score_test` | the three tests of β = 0, χ² with p df. With one group indicator, the score test is the log-rank test |
| `concordance` | Harrell's C as in R: among pairs whose order of events is known, the share where the subject with the higher risk score has the event first (ties in the score count half, pairs weigh the product of their weights). A subject censored at the time of another's event counts as lasting longer. 0.5 is no better than chance |
| `baseline_time`, `baseline_cumhaz`, `baseline_stratum`, `strata` | Breslow's estimate of the cumulative baseline hazard H₀(t) at x = 0, a step per event time and stratum |
| `n`, `events`, `iterations`, `converged` | |
| `data` | a copy of the fitted data, for `cox_residuals` and `cox_zph` |

Prediction and output:
- **`cox_predict(&res, x)`** returns the relative risks exp(xᵀβ) of new subjects (x as at fitting, one slice per covariate).
- **`cox_survival(&res, x, t, stratum = 0)`** returns S(t | x) = exp(−H₀(t) exp(xᵀβ)) for one subject; `stratum` is the label used in `options.strata`.
- **`cox_summary(&res, allocator)`** returns the table above as a string.
- **`concordance_index(time, event, risk, options)`** returns Harrell's C of any risk scores under the rule of `Cox_Result.concordance`, where a higher score means an earlier event. Its main use is a model's linear predictor xᵀβ on subjects it was not fitted to (external validation, as R's `concordance(fit, newdata = ...)`). `options.entry`, `options.strata` and `options.weights` act as in `cox_ph`. It returns ok = false for lengths that differ, non-finite values or no comparable pair. On the leukemia data, `concordance_index(weeks, relapse, placebo)` gives 0.6900, the concordance of the fit above.

`cox_ph_from_df(&df, time, event, covariates, options, strata = "", entry = "", weights = "", cluster = "")` takes DataFrame columns. Int, Float and Bool covariates enter as numbers. A String covariate with L labels enters as L − 1 indicators named `"name[T.label]"` against its first label in sorted order, as in `glm_from_df`. Rows with a null in a column used are left out.

`converged = false` with `ok = true` means a coefficient runs off to infinity. This happens when a covariate separates the subjects with events from the others, e.g. everyone in one group has the event before anyone in the other. The result holds the last iterate, NaN standard errors and NaN Wald test. `ok = false` is reserved for input that cannot be fitted: slices of different lengths, non-finite values, no events, collinear or constant covariates.

### Accuracy

The covariates are centred before fitting, so values far from zero (near 10^6) lose no digits in the information matrix. The partial likelihood, score and information are summed with compensated sums. Newton's method stops after a step below 1e-8 has been followed by one more step, which leaves the coefficients at full double precision.

## 26. Linear and generalized linear mixed models

A linear mixed model is a regression for grouped data: repeated measurements of the same pigs, pupils in the same schools, readings from the same machines. Observations in one group share effects that a plain regression would treat as independent noise. The model is

y = Xβ + Zb + ε,   b_g ~ N(0, Ψ) for each group g,   ε ~ N(0, σ² I).

The fixed effects β are the same for every group. The random effects b_g are the group's own deviations: a random intercept shifts the whole group, a random slope changes how strongly it reacts to a predictor. Ψ, their covariance, and σ², the residual variance, are estimated from the data. `mixed_lm` fits models with one grouping factor, like R's `lmer(y ~ x + (1 + z | group))` and statsmodels' `MixedLM`.

```odin
res, ok := st.mixed_lm(y, {x1, x2}, {"x1", "x2"}, groups)   // random intercept per group
defer st.mixed_destroy(&res)
fmt.print(st.mixed_summary(&res, context.temp_allocator))
```

`groups` holds one integer per observation; any integers work, and the groups need not be contiguous. Random slopes are extra columns:

```odin
res, ok := st.mixed_lm(y, {x1, x2}, {"x1", "x2"}, groups, {x1}, {"x1"})   // intercept and slope on x1 vary by group
```

Ψ is unstructured: every random effect has its own variance, and every pair a covariance.

### REML and ML

`Mixed_Options.method` chooses how the variances are estimated:
- **`.REML`** (the default, as in `lmer` and `MixedLM`) maximises the restricted likelihood. It accounts for the degrees of freedom used by β, so the variances are not biased low.
- **`.ML`** maximises the likelihood itself. Use it to compare models with different fixed effects: REML likelihoods of such models are not comparable.

The variances are found by maximising the likelihood with β and σ² profiled out, as in lme4. The optimiser is `optimize.lbfgs_minimize` on the analytic gradient, followed by Newton steps. The work per step is a small q x q system for each group and a p x p system for β, so many groups cost little: 100,000 observations in 5,000 groups with a random intercept and slope take about 0.6 seconds in an optimised build (`-o:speed`).

### Options

`Mixed_Options` is all zeros by default, which gives the usual model:

| Field | Meaning |
|---|---|
| `method` | `.REML` or `.ML` |
| `no_intercept` | leave out the fixed constant column |
| `no_random_intercept` | random slopes only (then at least one slope column is needed) |
| `confidence` | level of the intervals; 0 means 0.95 |
| `max_iter` | optimiser iterations; 0 means 500 |

### The result

`Mixed_Result` holds the fit. Free it with `mixed_destroy`.

| Field | Content |
|---|---|
| `names`, `params`, `std_errors`, `statistics`, `p_values`, `ci_low`, `ci_high` | one entry per fixed effect, `"Intercept"` first; z statistics and normal p-values, as statsmodels |
| `cov` | covariance of β: σ² (Xᵀ V⁻¹ X)⁻¹ at the estimated variances (lme4's `vcov`), p x p row-major |
| `random_names`, `cov_random` | the random effects and Ψ, q x q row-major |
| `scale` | σ², the residual variance |
| `theta` | lme4's θ: the lower triangle of Λ by columns, where Ψ = σ² ΛΛᵀ |
| `group_ids`, `group_names` | the groups in sorted order |
| `random_effects` | the predicted random effects (BLUPs) b_g, q values per group in `group_ids` order |
| `fitted` | Xβ + Zb_g of every observation, in input order |
| `log_likelihood`, `aic`, `bic` | the REML or ML log-likelihood; AIC = −2 llf + 2k and BIC = −2 llf + k ln n with k = p + q(q+1)/2 + 1, as lme4 (statsmodels reports no AIC for REML fits) |
| `n`, `n_groups`, `iterations`, `converged` | |

A variance can be estimated as exactly 0: when the groups differ no more than the noise explains, the likelihood is largest on that boundary. This is a valid fit; `converged` stays true. `ok = false` is reserved for input that cannot be fitted:
- slices of different lengths, or non-finite values;
- fewer than two groups;
- collinear fixed predictors;
- no more observations than fixed effects;
- no random effect at all (`no_random_intercept` without slope columns).

### Example: pig growth

The dietox data (from R's geepack) weigh 72 pigs weekly for 12 weeks. Pigs differ in their starting weight and in how fast they grow, so both the intercept and the slope on `Time` get a random effect:

```odin
fit, _ := st.mixed_lm(weight, {time}, {"Time"}, pig, {time}, {"Time"})
defer st.mixed_destroy(&fit)
fmt.print(st.mixed_summary(&fit, context.temp_allocator))
fmt.printf("pig %s: intercept %+.3f, slope %+.3f\n", fit.group_names[0], fit.random_effects[0], fit.random_effects[1])
```

```
Linear mixed model (REML)
Observations: 861    Groups: 72
REML log-likelihood: -2217.05    AIC: 4446.09    BIC: 4474.64    Scale: 6.03745
Iterations: 19
                            coef     std err         z     P>|z|      [lower      upper]
Intercept                  15.74      0.5501    28.609 5.16e-180       14.66       16.82
Time                       6.939     0.07983    86.927         0       6.783       7.095
Random effects (variance / covariance):
Intercept Var              19.49
Intercept x Time Cov      0.2938
Time Var                  0.4161
Residual                   6.037
pig 4601: intercept -0.629, slope -0.091
```

The average pig weighs 15.7 kg at week 0 and gains 6.94 kg a week. Pigs vary around that: the standard deviation of the start weight is √19.49 = 4.4 kg, that of the weekly gain √0.416 = 0.65 kg. These are lme4's values for `lmer(Weight ~ Time + (1 + Time | Pig), dietox)`. Pig 4601 starts 0.63 kg lighter and grows 0.09 kg a week slower than average.

### Tests and prediction

- **`mixed_lr_test(&restricted, &full)`:** the likelihood-ratio test of nested models, 2(llf_full − llf_restricted) against χ² with the difference in the number of parameters. Test fixed effects with `.ML` fits. REML fits can be compared only with the same fixed effects, to test random effects. Such a test is conservative: the null hypothesis puts a variance on its boundary 0, where the χ² distribution overstates the p-value.
- **`mixed_predict(&res, x, groups, z)`:** returns Xβ for new rows. Pass the fixed predictors as at fitting, without the intercept column. With `groups` and the random-slope columns `z`, each row also gets its group's random effects; a group that was not in the fit gets none.
- **`mixed_summary(&res, allocator)`:** returns the table above as a string.

```odin
ri, _ := st.mixed_lm(weight, {time}, {"Time"}, pig, options = {method = .ML})
rs, _ := st.mixed_lm(weight, {time}, {"Time"}, pig, {time}, {"Time"}, {method = .ML})
lr, _ := st.mixed_lr_test(&ri, &rs)
fmt.printf("random slope: LR = %.2f, df = %v, p = %.3g\n", lr.statistic, lr.df, lr.p_value)
pred, _ := st.mixed_predict(&fit, {{12}}, []int{4601}, {{12}})
pop, _ := st.mixed_predict(&fit, {{12}})
fmt.printf("week 12: pig 4601 %.2f kg, average pig %.2f kg\n", pred[0], pop[0])
```

```
random slope: LR = 374.36, df = 2, p = 5.12e-82
week 12: pig 4601 97.29 kg, average pig 99.01 kg
```

Free `pred` and `pop` with `delete` (or pass an allocator).

### DataFrame input

`mixed_from_df(&df, response, predictors, group, random_slopes, options)` takes the columns by name:
- **Int, Float and Bool predictors** enter as numbers; **a String predictor** with L labels enters as L − 1 indicator columns named `"name[T.label]"`, as in `glm_from_df`.
- **`group`** names a String, Int or Bool column. `group_ids` are then the codes 0, 1, ... of its sorted labels, and `group_names` the labels.
- **`random_slopes`** name numeric columns.
- **Nulls:** a row with a null in any column used is left out.

```odin
fit, ok := st.mixed_from_df(&df, "Weight", {"Time"}, "Pig", {"Time"})
```

### Generalized linear mixed models

`glmm` is the same model for binomial and Poisson responses, as R's `lme4::glmer`: the mean of y given the group's random effects b_g follows a GLM,

```
g(E[y | b]) = X β + Z b_g + offset,    b_g ~ N(0, Ψ) per group,
```

with g the link function. The likelihood integrates over the random effects, and has no closed form. It is approximated per group, around the most likely value of the group's random effects:
- **Laplace** (the default, lme4's `nAGQ = 1`): a normal approximation to the integrand at its peak. It is accurate when each group has many observations or moderately many events.
- **Adaptive Gauss-Hermite quadrature** with `n_agq` nodes (lme4's `nAGQ`): the integral by quadrature centred and scaled at the peak; more nodes, more accuracy. It works with one random effect only (a random intercept), as in lme4. With 0/1 data and small groups the Laplace approximation can understate the variance; 10 to 25 nodes then give the maximum-likelihood estimate to many digits.

```odin
res, ok := st.glmm(y, {x1}, {"x1"}, groups, nil, nil, .Binomial)               // random intercept, logit link
res, ok := st.glmm(y, {x1}, {"x1"}, groups, {x1}, {"x1"}, .Poisson)           // intercept and slope on x1 vary by group
res, ok := st.glmm(y, {x1}, {"x1"}, groups, nil, nil, .Binomial, {n_agq = 25}) // quadrature
```

The approximate deviance is minimised over the fixed effects and the random-effects covariance together, with its exact gradient, to the minimum itself. lme4 stops at the tolerance of its derivative-free optimiser, so its estimates agree with these to 3 or 4 digits.

`Glmm_Options`:
- `link`: for `.Binomial` `.Logit` (default), `.Probit` or `.Cloglog`; for `.Poisson` `.Log` (default), `.Identity` or `.Sqrt`.
- `trials`: binomial trials per observation; y then counts the successes, as in `glm`. Without it, y is 0/1 or a proportion.
- `offset`: added to the linear predictor, such as the log of the exposure for rates.
- `n_agq`: 0 or 1 for Laplace, 2 to 100 for quadrature.
- `no_intercept`, `no_random_intercept`, `confidence` and `max_iter` (Newton iterations, default 100) as for `mixed_lm`.

`ok` is false for invalid input, including another family, a link the family lacks, and quadrature with more than one random effect.

`Glmm_Result` has the fields of `Mixed_Result` that apply, and:

| Field | Meaning |
|---|---|
| `params`, `std_errors`, `statistics`, `p_values`, `ci_low`, `ci_high` | fixed effects with Wald z-tests and intervals |
| `cov` | covariance of the fixed effects: the fixed-effect block of 2 H⁻¹, H the Hessian of the deviance in all parameters (lme4's `vcov`). When a variance is 0 and H is singular, the inverse of the fixed-effect block alone. |
| `cov_random`, `theta` | Ψ and its Cholesky factor (lme4's `theta`); there is no residual variance |
| `random_effects` | the conditional modes of b_g (lme4's `ranef`), one row per group |
| `fitted`, `linear_predictor` | μ and η of every observation, with its group's random effects |
| `log_likelihood`, `deviance`, `aic`, `bic` | the approximate log-likelihood with the binomial and Poisson constants, as lme4's `logLik` |
| `n_agq`, `link`, `iterations`, `converged` | |

### Example: contagious bovine pleuropneumonia

The cbpp data of lme4: new cases of the disease among the cattle of 15 Ethiopian herds, at 4 visits. The herds differ in their risk, so each gets a random intercept:

```odin
// cbpp (R's lme4): new cases of contagious bovine pleuropneumonia among
// `size` zebu cattle of 15 herds in Ethiopia, at 4 visits
herd := []int{1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15}
period := []int{1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4}
incidence := []f64{2, 3, 4, 0, 3, 1, 1, 8, 2, 0, 2, 2, 0, 2, 0, 5, 0, 0, 1, 3, 0, 0, 1, 8, 1, 3, 0, 12, 2, 0, 0, 0, 1, 1, 0, 2, 0, 5, 3, 1, 2, 1, 0, 0, 1, 2, 0, 0, 11, 0, 0, 0, 1, 1, 1, 0}
size := []f64{14, 12, 9, 5, 22, 18, 21, 22, 16, 16, 20, 10, 10, 9, 6, 18, 25, 24, 4, 17, 17, 18, 20, 16, 10, 9, 5, 34, 9, 6, 8, 6, 22, 22, 18, 22, 25, 27, 22, 22, 10, 8, 6, 5, 21, 24, 19, 23, 19, 2, 3, 2, 19, 15, 15, 15}
n := len(herd)
p2, p3, p4 := make([]f64, n), make([]f64, n), make([]f64, n)
for v, i in period {
    p2[i] = 1 if v == 2 else 0
    p3[i] = 1 if v == 3 else 0
    p4[i] = 1 if v == 4 else 0
}
x := [][]f64{p2, p3, p4}
names := []string{"period2", "period3", "period4"}

res, ok := st.glmm(incidence, x, names, herd, nil, nil, .Binomial, {trials = size})
defer st.glmm_destroy(&res)
fmt.println(st.glmm_summary(&res, context.temp_allocator))

q25, _ := st.glmm(incidence, x, names, herd, nil, nil, .Binomial, {trials = size, n_agq = 25})
defer st.glmm_destroy(&q25)
fmt.printf("25 nodes: period4 %.4f (se %.4f), herd variance %.4f, log-likelihood %.4f\n",
    q25.params[3], q25.std_errors[3], q25.cov_random[0], q25.log_likelihood)
```

```
Generalized linear mixed model: Binomial, Logit link (Laplace approximation)
Observations: 56    Groups: 15
Log-likelihood: -92.0263    Deviance: 184.053    AIC: 194.053    BIC: 204.179
Iterations: 11
                     coef     std err         z     P>|z|      [lower      upper]
Intercept          -1.399      0.2325    -6.016  1.79e-09      -1.854     -0.9429
period2           -0.9923      0.3066    -3.236   0.00121      -1.593     -0.3913
period3            -1.129      0.3266    -3.455  0.000549      -1.769     -0.4885
period4             -1.58      0.4274    -3.697  0.000218      -2.418     -0.7426
Random effects (variance / covariance):
Intercept Var      0.4125

25 nodes: period4 -1.5795 (se 0.4276), herd variance 0.4193, log-likelihood -91.9834
```

The risk falls after the first visit: in period 4 the odds of a new case are exp(−1.58) ≈ 0.21 times those of period 1. The herds differ with a standard deviation of √0.4125 ≈ 0.64 on the log-odds scale. lme4 prints −1.3983, −0.9919, −1.1282, −1.5797, a variance of 0.4123, AIC 194.1 and BIC 204.2. With these herds of 9 to 34 animals, quadrature changes the estimates only in the third digit.

### Prediction and tests

`glmm_predict(&res, x, groups, z, offset, response)` gives μ (or η with `response = false`) for new rows. With `groups` (and the random-slope columns `z`), each row gets its group's conditional modes; without, or for a group not in the fit, b = 0, the prediction for a typical group:

```odin
// risk in period 1: a typical herd (b = 0), and herds 1, 8 and 15
one := [][]f64{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}
typical, _ := st.glmm_predict(&res, one)
defer delete(typical)
own, _ := st.glmm_predict(&res, one, []int{1, 8, 15})
defer delete(own)
fmt.printf("period 1: typical herd %.3f; herds 1, 8, 15: %.3f\n", typical[0], own)
```

```
period 1: typical herd 0.198; herds 1, 8, 15: [0.308, 0.310, 0.127]
```

`glmm_lr_test(&restricted, &full)` compares nested fits by their likelihood ratio, with the difference in the number of parameters as degrees of freedom. Both fits need the same observations, family, link and approximation. `glmm_summary(&res)` gives the table above. `glmm_from_df(&df, response, predictors, group, random_slopes, family, options, trials, offset)` takes DataFrame columns as `mixed_from_df` does, and the trials and offset as column names. Free a result with `glmm_destroy`.

## 27. Effect sizes with confidence intervals

A p-value says whether an effect can be told apart from no effect. An effect size says how large the effect is, and its confidence interval how precisely the data pin it down. The procedures of this section return an `Effect_Size` and `ok`:

| Field | Meaning |
|---|---|
| `estimate` | the effect size |
| `ci_low`, `ci_high` | its confidence interval |

Like the tests, they take `alternative` and `confidence` (0.95 by default). `.Greater` gives a lower bound, with the upper end at the largest possible value; `.Less` gives an upper bound. The estimates and intervals follow R's effectsize package. `ok` is false when the input cannot be used: too few values, a non-finite value, a confidence level outside (0, 1).

### Standardized mean differences

The example compares the fuel consumption, in miles per gallon, of the 13 cars with a manual and the 19 with an automatic transmission in R's mtcars data (Motor Trend, 1974):

```odin
manual := []f64{21.0, 21.0, 22.8, 32.4, 30.4, 33.9, 27.3, 26.0, 30.4, 15.8, 19.7, 15.0, 21.4}
automatic := []f64{21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8, 16.4, 17.3, 15.2, 10.4, 10.4,
    14.7, 21.5, 15.5, 15.2, 13.3, 19.2}
d, _ := st.smd_two_sample(manual, automatic)
g, _ := st.smd_two_sample(manual, automatic, .Hedges_G)
fmt.printf("Cohen's d %.3f [%.3f, %.3f]\n", d.estimate, d.ci_low, d.ci_high)
fmt.printf("Hedges' g %.3f [%.3f, %.3f]\n", g.estimate, g.ci_low, g.ci_high)
```

```
Cohen's d 1.478 [0.671, 2.266]
Hedges' g 1.441 [0.654, 2.209]
```

The manual cars go 1.48 standard deviations further per gallon. The interval is wide because the groups are small.

`smd_two_sample(x, y, kind, pooled_sd, mu)` divides mean(x) - mean(y) - mu by a standard deviation that depends on `kind`:

| `Smd_Kind` | Divides by |
|---|---|
| `.Cohens_D` (default) | the pooled standard deviation; with `pooled_sd = false`, √((s1² + s2²) / 2) |
| `.Hedges_G` | as d, then multiplied by J(df) = Γ(df/2) / (√(df/2) Γ((df - 1)/2)), which removes most of d's upward bias in small samples |
| `.Glass_Delta` | the standard deviation of y, the control group |

`smd_one_sample(x, mu)` is (mean(x) - mu) / sd(x). `smd_paired(x, y)` is the same for the differences x[i] - y[i], often called d_z. Glass's Δ needs two samples, and Hedges' g needs more than 1 degree of freedom.

**The interval.** The t statistic behind d has a noncentral t distribution. The interval is the range of noncentralities under which the observed t is in neither tail, scaled back to the units of d. With `pooled_sd = false` the degrees of freedom are Welch's.

`cohen_d` and `cohen_d_one_sample` (section 32) give the plain point estimate, for planning a study.

### Proportion of variance explained

These effect sizes come from an F statistic and its degrees of freedom. The example is R's PlantGrowth data: the dried weights of plants under a control and two treatments, 10 plants each.

```odin
ctrl := []f64{4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14}
trt1 := []f64{4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69}
trt2 := []f64{6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26}
a, _ := st.anova_oneway({ctrl, trt1, trt2})
eta, _ := st.eta_squared_from_f(a.statistic, a.df, a.df2)
omega, _ := st.omega_squared_from_f(a.statistic, a.df, a.df2)
fmt.printf("F = %.3f on %v and %v df, p = %.4f\n", a.statistic, a.df, a.df2, a.p_value)
fmt.printf("eta² %.3f [%.3f, %.3f]   omega² %.3f [%.3f, %.3f]\n", eta.estimate, eta.ci_low, eta.ci_high,
    omega.estimate, omega.ci_low, omega.ci_high)
```

```
F = 4.846 on 2 and 27 df, p = 0.0159
eta² 0.264 [0.011, 0.490]   omega² 0.204 [0.000, 0.434]
```

| Procedure | Estimate |
|---|---|
| `eta_squared_from_f(f, df, df2)` | partial η² = f df / (f df + df2) |
| `omega_squared_from_f(f, df, df2)` | partial ω² = max(0, (f - 1) df / (f df + df2 + 1)), less biased than η² |
| `epsilon_squared_from_f(f, df, df2)` | partial ε² = max(0, (f - 1) df / (f df + df2)), the adjusted η² |

For a term of a factorial ANOVA, pass the term's `f` and `df` and the residual `df`. The `Anova_Term` fields already hold the point estimates; these procedures add the intervals.

**The interval** inverts the noncentral F distribution of the statistic: it takes the noncentralities λ under which the observed F is in neither tail and converts them to λ / (λ + df2). When F is small, the lower end is 0. For ω² and ε² the interval is that of η² at the F that matches the estimate, as in effectsize.

effectsize reports these intervals one-sided by default (`alternative = "greater"`). Pass `.Greater` for the same intervals:

```odin
eg, _ := st.eta_squared_from_f(a.statistic, a.df, a.df2, .Greater)
fmt.printf("eta² one-sided %.3f [%.3f, %.3f]\n", eg.estimate, eg.ci_low, eg.ci_high)
```

```
eta² one-sided 0.264 [0.035, 1.000]
```

`cohen_f` (section 32) turns η² into Cohen's f. Applied to both ends of the interval, it gives the interval of f.

### Contingency tables

The example table has the groups in the rows (treatment, control) and the outcome in the columns (event, no event). There are 15 events among 40 treated patients and 25 among 40 controls:

```odin
trial := [2][2]int{{15, 25}, {25, 15}}
orw, _ := st.odds_ratio(trial)
orc, _ := st.odds_ratio(trial, .Conditional)
rr, _ := st.risk_ratio(trial)
rd, _ := st.risk_difference(trial)
v, _ := st.cramers_v([]f64{15, 25, 25, 15}, 2)
fmt.printf("odds ratio %.3f [%.3f, %.3f], conditional %.3f [%.3f, %.3f]\n",
    orw.estimate, orw.ci_low, orw.ci_high, orc.estimate, orc.ci_low, orc.ci_high)
fmt.printf("risk ratio %.3f [%.3f, %.3f], risk difference %.3f [%.3f, %.3f], V %.3f [%.3f, %.3f]\n",
    rr.estimate, rr.ci_low, rr.ci_high, rd.estimate, rd.ci_low, rd.ci_high, v.estimate, v.ci_low, v.ci_high)
```

```
odds ratio 0.360 [0.146, 0.890], conditional 0.365 [0.132, 0.974]
risk ratio 0.600 [0.376, 0.957], risk difference -0.250 [-0.438, -0.031], V 0.225 [0.000, 0.458]
```

| Procedure | Estimate and interval |
|---|---|
| `odds_ratio(table, .Wald)` | the sample odds ratio ad / (bc); exp(log OR ± z √(1/a + 1/b + 1/c + 1/d)) |
| `odds_ratio(table, .Conditional)` | R's `fisher.test`: the conditional maximum likelihood estimate and its exact interval |
| `risk_ratio(table)` | (a / (a + b)) / (c / (c + d)); the normal interval of its log |
| `risk_difference(table, method)` | a / (a + b) - c / (c + d); Newcombe's interval (default) or Wald's |
| `cramers_v(observed, cols, adjust)` | √(χ² / (n (min(r, c) - 1))) for an r x c table; the interval inverts the noncentral χ² distribution |

Some properties of these measures:
- **Orientation.** The risk ratio and the risk difference compare the rows, with the event in the first column. The odds ratio is the same either way round.
- **Zero cells.** With a zero count, the Wald intervals of the odds ratio and the risk ratio are [0, +Inf]. The conditional odds ratio still gives a finite end where the data allow: with a = 0 the estimate is 0, and the upper end is finite.
- **Sample and conditional odds ratios.** `fisher_exact` (section 12) reports the sample odds ratio, as scipy does. `.Conditional` gives R's estimate, which is closer to 1.
- **Cramér's V** uses Pearson's χ² without a continuity correction. `adjust` (the default) applies Bergsma's bias correction, as effectsize does, so small associations can give V = 0. Unadjusted, V of a 2 x 2 table is |φ|.

## 28. Equivalence tests

An ordinary test cannot show that two treatments are the same: a large p-value only says the data do not tell them apart. An equivalence test turns the question around:
1. Choose the equivalence region (low, upp): the differences too small to matter.
2. The null hypothesis is that the effect lies outside the region, at or below low or at or above upp.
3. Two one-sided tests (TOST) check each side. Rejecting both shows equivalence. The p-value is the larger of the two one-sided p-values.

Equivalence at level α holds exactly when the 1 - 2α confidence interval lies inside (low, upp). The interval defaults to 90%, the one that matches α = 0.05.

The example compares the control and the first treatment of the PlantGrowth data above:

```odin
for b in ([]f64{0.5, 1.0}) {
    t, _ := st.tost_two_sample(ctrl, trt1, -b, b)
    fmt.printf("TOST ctrl - trt1 in (-%.1f, %.1f): p = %.4f (lower %.4f, upper %.4f), 90%% CI [%.3f, %.3f]\n",
        b, b, t.p_value, t.p_lower, t.p_upper, t.ci_low, t.ci_high)
}
```

```
TOST ctrl - trt1 in (-0.5, 0.5): p = 0.3420 (lower 0.0063, upper 0.3420), 90% CI [-0.172, 0.914]
TOST ctrl - trt1 in (-1.0, 1.0): p = 0.0300 (lower 0.0002, upper 0.0300), 90% CI [-0.172, 0.914]
```

The weights are equivalent within ±1 at the 5% level, but not within ±0.5: the interval reaches 0.914.

| Field of `Tost_Result` | Meaning |
|---|---|
| `p_value` | max(`p_lower`, `p_upper`): equivalence at level α when below α |
| `p_lower`, `statistic_lower` | the test of effect ≤ low against effect > low |
| `p_upper`, `statistic_upper` | the test of effect ≥ upp against effect < upp |
| `df` | degrees of freedom of the t reference; 0 for z and binomial tests |
| `estimate`, `std_error` | the effect and its standard error (NaN for the exact binomial test) |
| `ci_low`, `ci_high` | the confidence interval at `confidence` |

| Procedure | Effect | Tests |
|---|---|---|
| `tost_one_sample(x, low, upp)` | mean | t |
| `tost_paired(x, y, low, upp)` | mean of x[i] - y[i] | t (statsmodels `ttost_paired`) |
| `tost_two_sample(x, y, low, upp, equal_var)` | mean(x) - mean(y) | Welch's t by default, or pooled (statsmodels `ttost_ind`) |
| `tost_z_one_sample`, `tost_z_two_sample` | as above | z (statsmodels `ztost`) |
| `tost_proportion(k, n, low, upp)` | k / n | exact binomial, Clopper-Pearson interval (statsmodels `binom_tost`) |
| `tost_proportions_two_sample(k1, n1, k2, n2, low, upp, method)` | k1/n1 - k2/n2 | z (statsmodels `tost_proportions_2indep`) |

The bounds are in the units of the effect. For bounds in standard deviations, such as d = ±0.3, multiply them by the standard deviation.

For two proportions, `method` chooses the test:
- **`.Score`** (the default) is the Miettinen-Nurminen score test, the usual choice for equivalence and non-inferiority trials. Its variance comes from the proportions that maximize the likelihood under each bound.
- **`.Wald`** uses the variance at the observed proportions.
- **`.Agresti_Caffo`** adds one success and one failure to each group first. It is statsmodels' default.

The interval is the one the chosen test inverts:

```odin
tp, _ := st.tost_proportions_two_sample(152, 200, 147, 200, -0.1, 0.1)
fmt.printf("TOST proportions: diff %.3f, p = %.4f, 90%% CI [%.4f, %.4f]\n", tp.estimate, tp.p_value, tp.ci_low, tp.ci_high)
```

```
TOST proportions: diff 0.025, p = 0.0423, 90% CI [-0.0466, 0.0965]
```

## 29. Stratified 2 x 2 tables

Two binary variables are often measured in several strata: centres of a trial, age groups, departments. Adding the tables up can mislead when the strata differ, which is Simpson's paradox. The Cochran-Mantel-Haenszel test asks whether the variables are associated within the strata. The Breslow-Day test asks whether the odds ratio is the same in all of them.

The classic example is the 1973 graduate admissions at UC Berkeley, by department (R's UCBAdmissions). Each table has admitted and rejected applicants in the rows and men and women in the columns:

```odin
ucb := [][2][2]int {
    {{512, 89}, {313, 19}},     // department A
    {{353, 17}, {207, 8}},
    {{120, 202}, {205, 391}},
    {{138, 131}, {279, 244}},
    {{53, 94}, {138, 299}},
    {{22, 24}, {351, 317}},     // department F
}
c, _ := st.cmh_test(ucb)
fmt.printf("CMH X² = %.4f, p = %.4f, common odds ratio %.7f [%.7f, %.7f]\n",
    c.statistic, c.p_value, c.odds_ratio, c.ci_low, c.ci_high)
ce, _ := st.cmh_test(ucb, exact = true)
fmt.printf("exact: S = %v, p = %.4f, %.5f [%.5f, %.5f]\n", ce.statistic, ce.p_value, ce.odds_ratio, ce.ci_low, ce.ci_high)
bd, _ := st.breslow_day_test(ucb)
fmt.printf("Breslow-Day X² = %.4f on %v df, p = %.6f\n", bd.statistic, bd.df, bd.p_value)
```

```
CMH X² = 1.4269, p = 0.2323, common odds ratio 0.9046968 [0.7719074, 1.0603298]
exact: S = 1198, p = 0.2278, 0.90507 [0.76973, 1.06343]
Breslow-Day X² = 18.8255 on 5 df, p = 0.002071
```

The table of all departments together has an odds ratio of 1.84: men were admitted more often. Within the departments the common odds ratio is 0.90, with an interval that contains 1, so there is no sign that men were favoured. Women applied more often to the departments that admitted few applicants. The Breslow-Day test shows that the departments differ: in department A the odds ratio is 0.35, while in the others it is between 0.80 and 1.22.

| Field of `Cmh_Result` | Meaning |
|---|---|
| `statistic` | the Mantel-Haenszel χ² on 1 degree of freedom; for the exact test, the sum of the top-left counts |
| `p_value` | |
| `odds_ratio` | the Mantel-Haenszel common odds ratio Σ (ad / n) / Σ (bc / n); for the exact test, the conditional maximum likelihood estimate |
| `ci_low`, `ci_high` | the Robins-Breslow-Greenland interval of the common odds ratio; for the exact test, the exact interval |

`cmh_test(tables, correction, exact, alternative, confidence)` works as R's `mantelhaen.test`:
- **Continuity correction.** By default, ½ is subtracted from |Σ (a - E[a])| before squaring, but only when that sum is at least ½.
- **One-sided alternatives.** `.Less` and `.Greater` use the signed square root of the statistic as a z statistic. `.Greater` tests for a common odds ratio above 1.
- **`exact = true`.** The test uses the exact distribution of Σ a given all the margins, the convolution of the strata's hypergeometric distributions. The two-sided p-value adds the outcomes no more likely than the observed one.

Every stratum needs at least 2 observations.

`breslow_day_test(tables, tarone)` compares each top-left count with its expectation under the common odds ratio, on K - 1 degrees of freedom; `tarone` subtracts Tarone's correction. A stratum with an empty row or column makes the statistic NaN.

## 30. Robust statistics

A few wild values can dominate the mean and the standard deviation. The example is MASS's chem data: 24 determinations of copper in wholemeal flour, in parts per million, one of them 28.95. The mean is 4.28 and the standard deviation 5.30; the median is 3.385.

```odin
chem := []f64{2.90, 3.10, 3.40, 3.40, 3.70, 3.70, 2.80, 2.50, 2.40, 2.40, 2.70, 2.20,
    5.28, 3.37, 3.03, 3.03, 28.95, 3.77, 3.40, 2.20, 3.50, 3.60, 3.70, 3.70}
tm, _ := st.trimmed_mean(chem)
m, _ := st.mad(chem)
q, _ := st.qn_scale(chem)
s, _ := st.sn_scale(chem)
h, _ := st.huber_location(chem)
h2, _ := st.huber_proposal2(chem)
tk, _ := st.tukey_biweight_location(chem)
fmt.printf("20%% trimmed mean %.4f; MAD %.4f, Qn %.4f, Sn %.4f\n", tm, m, q, s)
fmt.printf("Huber %.4f (scale %.4f), proposal 2 %.4f (scale %.4f), biweight %.4f\n",
    h.location, h.scale, h2.location, h2.scale, tk.location)
tt, _ := st.trimmed_t_test_one_sample(chem, 3)
ot, _ := st.t_test_one_sample(chem, 3)
fmt.printf("trimmed t: t = %.3f, df %v, p = %.4f, CI [%.3f, %.3f]\n", tt.statistic, tt.df, tt.p_value, tt.ci_low, tt.ci_high)
fmt.printf("ordinary t: t = %.3f, p = %.4f, CI [%.3f, %.3f]\n", ot.statistic, ot.p_value, ot.ci_low, ot.ci_high)
```

```
20% trimmed mean 3.2394; MAD 0.5263, Qn 0.6330, Sn 0.7990
Huber 3.2067 (scale 0.5263), proposal 2 3.2055 (scale 0.6737), biweight 3.1443
trimmed t: t = 1.485, df 15, p = 0.1583, CI [2.896, 3.583]
ordinary t: t = 1.184, p = 0.2485, CI [2.044, 6.517]
```

The robust estimates of location all lie near 3.2, and those of scale near 0.5 to 0.8. The ordinary t interval is more than six times as wide as the trimmed one, because the single outlier inflates the standard deviation.

### Trimmed means and Yuen's tests

| Procedure | Result |
|---|---|
| `trimmed_mean(x, trim)` | the mean without the ⌊trim n⌋ lowest and highest values (R's `mean(x, trim)`, scipy's `trim_mean`) |
| `winsorized_variance(x, trim)` | the variance after setting those values to the nearest remaining one (WRS2's `winvar`) |
| `trimmed_t_test_one_sample(x, mu, trim)` | the test of a trimmed mean (WRS2's `trimci`) |
| `trimmed_t_test_paired(x, y, mu, trim)` | Yuen's test for dependent samples (WRS2's `yuend`) |
| `trimmed_t_test_two_sample(x, y, mu, trim)` | Yuen's test (WRS2's `yuen`, scipy's `ttest_ind(trim = ...)`) |

The tests return the `Mean_Test_Result` of section 11. `trim` is 0.2 by default and must be below 0.5. With `trim = 0` they are the ordinary one-sample and Welch t-tests. Details:
- **Standard errors** come from the winsorized variances. The one-sample test divides by (1 - 2 trim) √n, as WRS2 does.
- **Degrees of freedom** are h - 1 with h = n - 2⌊trim n⌋ values left; the two-sample test uses Welch-type degrees of freedom.
- **The paired test** compares the trimmed means of x and y, not the trimmed mean of the differences.

### Scale

| Procedure | Estimate | Efficiency at the normal | Breakdown |
|---|---|---|---|
| `mad(x, constant)` | median of \|x - median\|, times 1.4826 | 37% | 50% |
| `qn_scale(x, finite_correction)` | the first quartile of the \|x_i - x_j\|, i < j | 82% | 50% |
| `sn_scale(x, finite_correction)` | the low median over i of the low median over j of \|x_i - x_j\| | 58% | 50% |

The breakdown point is the share of the data that can be moved arbitrarily far before the estimate follows.

Each is scaled to estimate the standard deviation of normal data:
- **MAD.** `mad` uses the exact constant `MAD_NORMAL` = 1 / Φ⁻¹(3/4) = 1.482602..., as scipy does. R's `mad` uses 1.4826, so pass `constant = 1.4826` for R's values, or 1 for the raw MAD.
- **Qn and Sn.** With `finite_correction`, they are robustbase's `Qn` and `Sn`, with its small-sample corrections. Without, Qn is statsmodels' `qn_scale` and Sn robustbase's `Sn(x, finite.corr = FALSE)`.

Qn and Sn are computed exactly in O(n log n): 10^6 values take under a second.

### M-estimators of location

| Procedure | Estimate |
|---|---|
| `huber_location(x, k, scale)` | μ with Σ ψ((x - μ) / scale) = 0, ψ(r) = max(-k, min(k, r)), k = 1.5 (MASS's `huber`) |
| `huber_proposal2(x, k)` | location and scale together, Huber's proposal 2 (MASS's `hubers`) |
| `tukey_biweight_location(x, c, scale)` | the redescending biweight, ψ(r) = r (1 - (r/c)²)² for \|r\| < c; c = 4.685 gives 95% efficiency |

They return an `M_Estimate{location, scale, converged}`. How they work:
- **The scale.** `scale = 0` (the default) uses `mad(x)`. MASS's `huber` uses R's `mad`, so pass `scale = mad(x, 1.4826)` to reproduce it.
- **Huber with a fixed scale** is solved exactly, not to a tolerance.
- **The biweight** starts from the median and gives values more than c scales from the estimate no weight at all.
- **Proposal 2.** It solves Σ ψ(r)² = (n - 1) β as MASS does. statsmodels' `robust.scale.Huber` uses n instead of n - 1.

`ok` is false when the MAD is 0, which happens when more than half of the values are equal.

## 31. Meta-analysis

A meta-analysis pools the results of several studies of the same question. Each study contributes an estimate yi, such as a log risk ratio or a mean difference, and its sampling variance vi, the square of its standard error. The procedures follow R's metafor package.

The example is metafor's classic data set: 13 trials of the BCG vaccine against tuberculosis. Each trial gives a 2 x 2 table of vaccinated and control participants with and without tuberculosis. The trials were run at different latitudes, and their allocation of participants was random, alternating or systematic.

```odin
bcg := [][2][2]int {
    {{4, 119}, {11, 128}},           // {{vaccinated TB, no TB}, {control TB, no TB}}
    {{6, 300}, {29, 274}},
    {{3, 228}, {11, 209}},
    {{62, 13536}, {248, 12619}},
    {{33, 5036}, {47, 5761}},
    {{180, 1361}, {372, 1079}},
    {{8, 2537}, {10, 619}},
    {{505, 87886}, {499, 87892}},
    {{29, 7470}, {45, 7232}},
    {{17, 1699}, {65, 1600}},
    {{186, 50448}, {141, 27197}},
    {{5, 2493}, {3, 2338}},
    {{27, 16886}, {29, 17825}},
}
ablat := []f64{44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33}    // absolute latitude
alloc := []string{"random", "random", "random", "random", "alternate", "alternate", "random",
    "random", "random", "systematic", "systematic", "systematic", "systematic"}

yi, vi, _ := st.effect_sizes_binary(bcg, .Log_Risk_Ratio)
defer delete(yi)
defer delete(vi)

m, _ := st.meta_analysis(yi, vi)    // REML random-effects model
fmt.printf("pooled log RR %.4f (SE %.4f), z = %.2f, 95%% CI [%.4f, %.4f]\n",
    m.estimate, m.std_error, m.statistic, m.ci_low, m.ci_high)
fmt.printf("risk ratio %.3f [%.3f, %.3f], prediction interval [%.3f, %.3f]\n",
    math.exp(m.estimate), math.exp(m.ci_low), math.exp(m.ci_high), math.exp(m.pi_low), math.exp(m.pi_high))
fmt.printf("tau² = %.4f [%.4f, %.4f], I² = %.1f%% [%.1f, %.1f], Q(%v) = %.2f, p = %.2g\n",
    m.tau2, m.tau2_ci_low, m.tau2_ci_high, m.i2, m.i2_ci_low, m.i2_ci_high, m.q_df, m.q, m.q_p_value)
```

```
pooled log RR -0.7145 (SE 0.1798), z = -3.97, 95% CI [-1.0669, -0.3622]
risk ratio 0.489 [0.344, 0.696], prediction interval [0.155, 1.549]
tau² = 0.3132 [0.1197, 1.1115], I² = 92.2% [81.9, 97.7], Q(12) = 152.23, p = 2e-26
```

Vaccination roughly halves the risk of tuberculosis, but the trials disagree far more than chance allows: Q is huge and 92% of the variability comes from real differences between the trials. The prediction interval for the effect in a new trial runs from a strong benefit to none at all.

### The random-effects model

The random-effects model takes each estimate to be yi = μ + ui + ei: the true effect of study i, μ + ui, scatters around μ with variance τ², and ei is sampling error with the known variance vi. The estimate of μ weights the studies by 1/(vi + τ²). `meta_analysis(yi, vi, options)` returns a `Meta_Result`:

| Field | Meaning |
|---|---|
| `estimate`, `std_error`, `statistic`, `p_value` | the pooled estimate and its z test (t with Knapp-Hartung) |
| `ci_low`, `ci_high` | its confidence interval |
| `pi_low`, `pi_high` | the prediction interval for the true effect of a new study, estimate ± crit √(SE² + τ²) |
| `tau2`, `tau2_se` | the between-study variance τ² and its standard error |
| `tau2_ci_low`, `tau2_ci_high` | the Q-profile interval of τ² |
| `i2`, `h2` (with intervals) | I², the share of the total variability due to heterogeneity in %, and H², total over sampling variability |
| `q`, `q_df`, `q_p_value` | Cochran's Q test of homogeneity, with weights 1/vi on k - 1 df |
| `df`, `k` | k - 1 with Knapp-Hartung (0 for z) and the number of studies |

`Meta_Options` has three fields, all with zero-value defaults:
- **`method`.** The estimator of τ²: `.REML` (the default, as in metafor), `.ML`, `.DL` (DerSimonian-Laird), `.PM` (Paule-Mandel, which equals metafor's empirical Bayes estimator), `.HE` (Hedges), `.SJ` (Sidik-Jonkman), `.HS` (Hunter-Schmidt), or `.Fixed` for the fixed-effect model with τ² = 0.
- **`knapp_hartung`.** Tests and intervals use the t distribution on k - 1 df with the Knapp-Hartung variance, which keeps the error rate near its nominal level when there are few studies.
- **`confidence`.** The level of every interval; 0 means 0.95.

Every estimator is solved to full precision. metafor stops its iterations at a tolerance of 1e-5 and its root searches at 1.2e-4, so its τ² can differ from wotan's in the fourth or fifth digit. For the CLASP trials, its maximum likelihood τ = 0.0023 is where the iteration stops; the likelihood is largest at τ² = 0, which wotan returns.

### Meta-regression and subgroups

Moderators explain part of the heterogeneity. The effect of the vaccine depends strongly on the latitude of the trial:

```odin
r, _ := st.meta_regression(yi, vi, {ablat}, {"ablat"})
defer st.meta_regression_destroy(&r)
fmt.printf("slope per degree %.4f [%.4f, %.4f], QM = %.2f, p = %.2g\n",
    r.coefficients[1], r.ci_low[1], r.ci_high[1], r.qm, r.qm_p_value)
fmt.printf("residual tau² = %.4f, R² = %.1f%%, QE(%v) = %.2f, p = %.4f\n", r.tau2, r.r2, r.qe_df, r.qe, r.qe_p_value)
p, _ := st.meta_predict(&r, {{10, 50}})
defer delete(p)
for q, i in p {
    fmt.printf("latitude %v: risk ratio %.3f [%.3f, %.3f]\n", 10 if i == 0 else 50,
        math.exp(q.estimate), math.exp(q.ci_low), math.exp(q.ci_high))
}

s, _ := st.meta_subgroups(yi, vi, alloc)
defer st.meta_subgroups_destroy(&s)
for l, i in s.labels {
    fmt.printf("%-10s k = %v: %.4f [%.4f, %.4f]\n", l, s.results[i].k, s.results[i].estimate,
        s.results[i].ci_low, s.results[i].ci_high)
}
fmt.printf("subgroup differences: Q(%v) = %.2f, p = %.3f\n", s.q_between_df, s.q_between, s.q_between_p_value)
```

```
slope per degree -0.0291 [-0.0432, -0.0150], QM = 16.36, p = 5.2e-05
residual tau² = 0.0763, R² = 75.6%, QE(11) = 30.73, p = 0.0012
latitude 10: risk ratio 0.961 [0.667, 1.386]
latitude 50: risk ratio 0.300 [0.214, 0.420]
alternate  k = 2: -0.5408 [-1.0927, 0.0111]
random     k = 7: -0.9710 [-1.5118, -0.4301]
systematic k = 4: -0.4242 [-1.1293, 0.2809]
subgroup differences: Q(2) = 1.86, p = 0.394
```

Latitude explains three quarters of τ². Near the equator the vaccine shows no effect; at 50° it cuts the risk by 70%. The allocation method does not explain the differences.

`meta_regression(yi, vi, x, names, options, no_intercept)` takes the moderators as columns, `x[j]` holding moderator j for every study, as `glm` does. The `Meta_Regression_Result` has, besides the coefficients with their standard errors, tests, intervals and covariance:
- **`qm`, `qm_df`, `qm_p_value`.** The omnibus test of the moderators, all coefficients but the intercept: χ², or F on (`qm_df`, `qm_df2`) degrees of freedom with Knapp-Hartung.
- **`qe`, `qe_df`, `qe_p_value`.** The test of the heterogeneity the moderators leave, on k - p df.
- **`tau2`, `i2`, `h2`.** The residual heterogeneity, with the Q-profile interval of τ².
- **`r2`.** The share of τ² explained, 100 (τ²₀ - τ²) / τ²₀ with τ²₀ from the model without moderators (metafor's pseudo R²); NaN without intercept or moderators.

`meta_predict(&r, x)` gives the mean effect for new moderator values with its confidence and prediction intervals. `meta_regression_from_df` takes DataFrame columns, with String moderators in treatment coding as `glm_from_df`.

Without intercept, metafor still estimates τ² from the yi centred at their mean, which changes the model when the moderators cannot reproduce a constant; wotan uses the yi themselves.

`meta_subgroups(yi, vi, groups, options)` fits a separate model in each subgroup, each with its own τ², and tests whether the subgroup estimates differ with Cochran's Q of the estimates, on G - 1 df. For a τ² shared by the subgroups, use the subgroup as a String moderator of `meta_regression_from_df`. `meta_subgroups_from_df` takes the groups from a String, Int or Bool column.

### Effect sizes from summary data

The `effect_sizes_*` procedures turn the summary data of each study into yi and vi, as metafor's `escalc`. They return two slices to `delete`:

| Procedure | Measures (`yi`) | Variance (`vi`) |
|---|---|---|
| `effect_sizes_binary(tables, measure, add)` | log odds ratio, log risk ratio, risk difference, Peto's log odds ratio | the large-sample variances |
| `effect_sizes_means(m1, sd1, n1, m2, sd2, n2, measure)` | Hedges' g (pooled SD, exact correction), mean difference, log ratio of means | |
| `effect_sizes_correlations(r, n, fisher_z)` | Fisher's z = atanh(r), or r | 1/(n - 3), or (1 - r²)²/(n - 1) |
| `effect_sizes_proportions(x, n, measure, add)` | proportion, log proportion, logit | |
| `effect_sizes_rates(x1, t1, x2, t2, measure, add)` | log rate ratio, rate difference of person-time data | |

Tables are {{a, b}, {c, d}} as in section 29: the rows are the groups, the columns event and no event. A table with a zero cell gets `add` (default ½) added to all four cells; a proportion or a pair of rates with a zero count gets it added to both counts. A study whose effect is undefined gets NaN in yi and vi.

### Mantel-Haenszel and Peto

For 2 x 2 tables with few events, the Mantel-Haenszel and Peto methods pool the counts directly, without the large-sample variances of each table:

```odin
mh, _ := st.meta_mantel_haenszel(bcg, .Risk_Ratio)
pe, _ := st.meta_peto(bcg)
fmt.printf("Mantel-Haenszel log RR %.4f [%.4f, %.4f]; Peto log OR %.4f [%.4f, %.4f]\n",
    mh.estimate, mh.ci_low, mh.ci_high, pe.estimate, pe.ci_low, pe.ci_high)
```

```
Mantel-Haenszel log RR -0.4537 [-0.5308, -0.3766]; Peto log OR -0.4744 [-0.5541, -0.3948]
```

Both are fixed-effect methods: with the strong heterogeneity of the BCG trials they give much narrower intervals than the random-effects model.

`meta_mantel_haenszel(tables, measure, correct, confidence)` pools odds ratios, risk ratios or risk differences, as metafor's `rma.mh`. For odds ratios, the `Meta_Mh_Result` also has the Cochran-Mantel-Haenszel test (`correct` subtracts ½, always, as `rma.mh`; the `cmh_test` of section 29 follows `mantelhaen.test` instead) and the Breslow-Day and Tarone tests of equal odds ratios. `meta_mantel_haenszel_rates` does the same for person-time data. `meta_peto(tables)` is Peto's one-step odds ratio. Ratios are on the log scale. Q, I² and H² come from the `escalc` estimates of the tables with events, around the pooled estimate.

### Small-study effects and sensitivity

Small studies with large effects are a warning sign of publication bias:

```odin
eg, _ := st.egger_test(yi, vi)
bg, _ := st.begg_test(yi, vi)
tf, _ := st.trim_and_fill(yi, vi)
defer st.trim_fill_destroy(&tf)
fmt.printf("Egger z = %.3f, p = %.3f; Begg tau = %.3f, p = %.3f\n", eg.statistic, eg.p_value, bg.coefficient, bg.p_value)
fmt.printf("trim-and-fill: %v missing on the %v, adjusted %.4f [%.4f, %.4f]\n",
    tf.k0, tf.side, tf.result.estimate, tf.result.ci_low, tf.result.ci_high)

loo, _ := st.meta_leave_one_out(yi, vi)
defer delete(loo)
lo, hi := loo[0].estimate, loo[0].estimate
for q in loo {lo, hi = min(lo, q.estimate), max(hi, q.estimate)}
fmt.printf("leave-one-out estimates from %.4f to %.4f\n", lo, hi)
```

```
Egger z = -0.803, p = 0.422; Begg tau = 0.026, p = 0.952
trim-and-fill: 1 missing on the Right, adjusted -0.6571 [-1.0070, -0.3072]
leave-one-out estimates from -0.7948 to -0.6284
```

Neither test finds asymmetry, trim-and-fill adds a single study, and no single trial changes the conclusion.

| Procedure | Result |
|---|---|
| `egger_test(yi, vi, options, classic)` | Egger's regression test: the meta-regression on the standard errors √vi (metafor's `regtest`); `limit_estimate` is the effect of a study with standard error 0. `classic` is Egger's weighted least squares with a t test. |
| `begg_test(yi, vi)` | Begg and Mazumdar's rank test: Kendall's τ of the standardized estimates and the variances, exact without ties (metafor's `ranktest`) |
| `trim_and_fill(yi, vi, options, estimator, side)` | Duval and Tweedie's trim-and-fill with the L0, R0 or Q0 estimator: the number of missing studies `k0` (with its standard error), the imputed studies and the meta-analysis including them |
| `meta_leave_one_out(yi, vi, options)` | the meta-analysis without each study in turn (a slice to `delete`) |

`trim_and_fill` picks the side opposite to the sign of the √vi slope unless `side` says otherwise, as metafor's `trimfill`. Its final fit keeps the Knapp-Hartung option, which metafor drops. Q0 can fail to give a real number of missing studies; `ok` is false then, where metafor stops with an error.

### Forest and funnel plots

`plot.forest_png(labels, estimates, ci_low, ci_high, path, weights, summary, reference, config)` draws a forest plot: each study's interval with a square sized by √weight, the labels on the left and "estimate [low, high]" on the right. An optional `Forest_Summary` adds the pooled estimate as a diamond, with the prediction interval as a line through it:

```odin
n := len(yi)
labels := make([]string, n)
cl := make([]f64, n)
ch := make([]f64, n)
wt := make([]f64, n)
for i in 0 ..< n {
    labels[i] = fmt.tprintf("Trial %d", i + 1)
    h := 1.959963984540054 * math.sqrt(vi[i])
    cl[i], ch[i], wt[i] = yi[i] - h, yi[i] + h, 1 / (vi[i] + m.tau2)
}
sum := plot.Forest_Summary{label = "RE model", estimate = m.estimate, ci_low = m.ci_low,
    ci_high = m.ci_high, pi_low = m.pi_low, pi_high = m.pi_high, show_pi = true}
cfg := plot.DEFAULT_PLOT_CONFIG
cfg.x_label = "Log risk ratio"
plot.forest_png(labels, yi, cl, ch, "bcg_forest.png", weights = wt, summary = &sum, config = cfg)
```

![Forest plot of the 13 BCG trials: log risk ratios with 95% intervals, squares sized by weight, and the random-effects diamond at -0.71 with its prediction interval](images/stats_meta_forest.png)

`plot.funnel_png(yi, sei, estimate, path, filled, crit, config)` plots the estimates against their standard errors, 0 at the top, with the region estimate ± 1.96 SE in which 95% of the studies would lie without heterogeneity or bias. Studies flagged in `filled`, such as those `trim_and_fill` imputes, are drawn as open circles.

Ratios belong on the log scale in both plots; exponentiate the slices first for a plot on the ratio scale.

## 32. Power analysis

The power of a test is the probability that it rejects the null hypothesis when the true effect has a given size. Power analysis links four quantities: the effect size, the sample size, the significance level alpha and the power. Given any three, the fourth follows. The usual question before a study is how many observations give 80% or 90% power for the smallest effect worth finding.

### Effect sizes

The procedures take Cohen's standardised effect sizes:

| Test | Effect size | Helper |
|---|---|---|
| t and z tests | d: difference of the means over the standard deviation (of the differences, for pairs) | `cohen_d(x, y)`, `cohen_d_one_sample(x, mu)` from pilot data |
| two proportions | h = 2 asin √p1 − 2 asin √p2 | `cohen_h(p1, p2)` |
| one-way ANOVA, F test | f: standard deviation of the group means over the standard deviation within groups | `cohen_f(eta_squared)`, f = √(η² / (1 − η²)) |
| chi-squared goodness of fit | w = √Σ (p1 − p0)² / p0 over the cells | `cohen_w(p0, p1)` |

Cohen's conventions for small, medium and large effects are d = 0.2, 0.5, 0.8; h the same; f = 0.1, 0.25, 0.4; w = 0.1, 0.3, 0.5. They are a last resort; an effect size from earlier studies or from the smallest difference that matters is better.

`cohen_d` and `cohen_d_one_sample` return (d, ok), with ok = false for too few values or a non-finite one. For effect sizes with confidence intervals, see section 27. `cohen_w` normalises both sets of cell probabilities (or counts) to add up to 1, and returns ok = false for cells that do not match or a zero null probability. `cohen_h` and `cohen_f` return NaN for arguments outside [0, 1].

### Power of a test

| Procedure | Test | Degrees of freedom and noncentrality |
|---|---|---|
| `power_t_one_sample(d, nobs, alpha, alternative)` | one-sample or paired t test | df = nobs − 1, nc = d √nobs |
| `power_t_two_sample(d, nobs1, alpha, ratio, alternative)` | two-sample t test with pooled variance; nobs2 = ratio · nobs1 | df = nobs1 + nobs2 − 2, nc = d √(nobs1 nobs2 / (nobs1 + nobs2)) |
| `power_z_one_sample(d, nobs, alpha, alternative)` | z test (known standard deviation) | nc = d √nobs |
| `power_z_two_sample(d, nobs1, alpha, ratio, alternative)` | two-sample z test; with d = `cohen_h(p1, p2)` the test of two proportions | as the two-sample t |
| `power_anova(f, nobs, alpha, k_groups)` | one-way ANOVA, nobs in total over k equal groups | F(k − 1, nobs − k), nc = f² nobs |
| `power_chi2_gof(w, nobs, alpha, n_bins, ddof)` | chi-squared goodness of fit over n_bins cells, ddof estimated parameters | χ²(n_bins − 1 − ddof), nc = w² nobs |
| `power_f_test(f, df_num, df_denom, alpha, ncc)` | F test of df_num restrictions, for example in a regression with df_denom residual degrees of freedom | F(df_num, df_denom), nc = f² (df_num + df_denom + ncc) |

These are statsmodels' `TTestPower`, `TTestIndPower`, `NormalIndPower`, `FTestAnovaPower` and `GofChisquarePower`. `power_f_test` with the default ncc = 1 is R's `pwr.f2.test` with f² = R² change / (1 − R²). alpha defaults to 0.05, `alternative` to `.Two_Sided`, and `ratio` to 1. The power is NaN for invalid arguments, such as alpha outside (0, 1) or a sample too small for one degree of freedom.

The alternatives are those of the tests in section 10. For `.Greater` the power exceeds alpha only for d > 0, and for `.Less` only for d < 0. A two-sided test counts rejections in both tails. With no effect at all, the power equals alpha.

### Solving for the missing quantity

Each `solve_power_<test>` takes the same quantities as named arguments and solves for the one left at NaN. effect_size, the sample size and power default to NaN and alpha to 0.05, so you name the ones you know:

```odin
import st "wotan/stats"
import "core:fmt"
import "core:math"

n, _ := st.solve_power_t_two_sample(effect_size = 0.5, power = 0.8)
fmt.printf("per group for d = 0.5:         %.2f, so %v\n", n, math.ceil(n))
fmt.printf("power with 50 per group:       %.4f\n", st.power_t_two_sample(0.5, 50))
d, _ := st.solve_power_t_two_sample(nobs1 = 30, power = 0.8)
fmt.printf("detectable d with 30 per group: %.4f\n", d)
np, _ := st.solve_power_t_one_sample(effect_size = 0.4, power = 0.9, alternative = .Greater)
fmt.printf("pairs, one-sided, d = 0.4:     %.2f\n", np)
h := st.cohen_h(0.65, 0.45)
n2, _ := st.solve_power_z_two_sample(effect_size = h, power = 0.9)
fmt.printf("65%% vs 45%%: h = %.4f, per group %.2f\n", h, n2)
na, _ := st.solve_power_anova(effect_size = 0.25, power = 0.8, k_groups = 4)
fmt.printf("ANOVA, 4 groups, f = 0.25:     %.2f in total\n", na)
_, ok := st.solve_power_t_two_sample(nobs1 = 30, power = 0.03)
fmt.println("power below alpha:", ok)
```

```
per group for d = 0.5:         63.77, so 64
power with 50 per group:       0.6969
detectable d with 30 per group: 0.7356
pairs, one-sided, d = 0.4:     54.91
65% vs 45%: h = 0.4049, per group 128.21
ANOVA, 4 groups, f = 0.25:     178.40 in total
power below alpha: false
```

Sample sizes come back as real numbers; round them up. For ANOVA the size is the total over all groups, here about 45 per group. Rounded, the results match the tables in Cohen's *Statistical Power Analysis for the Behavioral Sciences* (1988): 64 per group for d = 0.5, 392 for h = 0.2, 45 per group for f = 0.25 with four groups and 87 for w = 0.3 with one degree of freedom.

For the F test the solvable sample quantity is `df_denom`; `df_num` is a required first argument: `solve_power_f_test(3, effect_size = 0.35, power = 0.8)`.

The solvers return (value, ok). ok is false when:
- not exactly one of the quantities is NaN;
- an argument is invalid: alpha or power outside (0, 1), a sample size too small for one degree of freedom, fewer than two groups or no chi-squared degrees of freedom;
- no value reaches the power: a power at or below alpha, a zero effect, or a sample size beyond 10^15.

Solving for the effect size of a one-sided `.Less` test gives a negative d. Solving for the power only evaluates it.

### The log-rank test

The power of a survival comparison depends on the number of events, not of subjects. `power_logrank(hazard_ratio, events, alpha, allocation, method, alternative)` gives the power of the log-rank test of two groups when the hazard ratio of group 1 against group 0 is `hazard_ratio` and a share `allocation` (default 0.5) of the subjects is in group 1. `solve_power_logrank` solves for the one of `hazard_ratio`, `events`, `alpha` and `power` left at NaN.

```odin
d, _ := st.solve_power_logrank(hazard_ratio = 0.75, power = 0.8)
fmt.printf("events for HR 0.75, 80%% power:   %.1f\n", d)
d2, _ := st.solve_power_logrank(hazard_ratio = 0.75, power = 0.8, method = .Freedman)
fmt.printf("  with Freedman's formula:        %.1f\n", d2)
fmt.printf("power with 200 events:           %.4f\n", st.power_logrank(0.75, 200))
h, _ := st.solve_power_logrank(events = 125, power = 0.8)
fmt.printf("HR detected with 125 events:     %.4f\n", h)
d3, _ := st.solve_power_logrank(hazard_ratio = 0.6, power = 0.9, alpha = 0.025, allocation = 2.0 / 3, alternative = .Less)
fmt.printf("2:1, one-sided 2.5%%, HR 0.6, 90%%: %.1f\n", d3)
```

```
events for HR 0.75, 80% power:   379.4
  with Freedman's formula:        384.6
power with 200 events:           0.5296
HR detected with 125 events:     0.6058
2:1, one-sided 2.5%, HR 0.6, 90%: 181.2
```

A trial needs events / P(event) subjects: if 40% of the patients are expected to die during follow-up, 380 deaths take about 950 patients.

`Logrank_Power_Method` selects the approximation of the log-rank statistic under the alternative:

| `method` | Mean of the statistic | Events for power 1 − β |
|---|---|---|
| `.Schoenfeld` (default; gsDesign's `nEvents`) | log(HR) √(d p (1 − p)) | (z_α + z_β)² / (p (1 − p) log² HR) |
| `.Freedman` (lifelines' `power_under_cph`) | √d √φ (HR − 1) / (1 + φ HR), φ = p / (1 − p) | (z_α + z_β)² (1 + φ HR)² / (φ (HR − 1)²) |

The statistic is treated as normal with variance 1, so the power counts both tails of a two-sided test. `.Greater` is the alternative HR > 1 and `.Less` HR < 1. Solved for the hazard ratio, a two-sided or `.Less` problem returns the ratio below 1 and `.Greater` the one above 1. With Schoenfeld's method, a two-sided problem gives its reciprocal the same power: 125 events detect 0.6058 or 1.6507. Freedman's mean is bounded, so a power beyond its reach gives ok = false.

### The noncentral distributions behind it

The power of a t test is a tail of the noncentral t: under the alternative, the t statistic follows `Noncentral_T{df, nc}`. The power with 50 per group above is the probability beyond the critical value 1.9845 (the 97.5% quantile of t with 98 df), plus the negligible lower tail:

```odin
t := st.Noncentral_T{df = 98, nc = 0.5 * math.sqrt(25.0)}
fmt.printf("P(T > 1.9845) = %.4f\n", st.sf(t, 1.9845)) // 0.6969
```

Likewise ANOVA and F tests use `Noncentral_F`, and chi-squared tests `Noncentral_Chi_Squared`. Use the distributions directly for tests the procedures above do not cover, such as unequal group sizes in an ANOVA (the noncentrality is Σ n_i (μ_i − μ)² / σ²).

## 33. Multivariate statistics

The procedures of this section work on several variables measured together. Observations are rows: `x[i]` is observation i, and every row has the same length p. Groups of observations are `[][][]f64`, so `groups[g][i]` is observation i of group g.

### Normal and t probabilities

`mvn_probability(lower, upper, mean, cov, options)` is the probability that a multivariate normal vector lies in the box `lower ≤ X ≤ upper`. `cov` is the covariance matrix, row-major p x p. `lower = nil` means no lower bounds, and `mean = nil` the zero vector; infinite bounds are allowed. `mvn_cdf(x, mean, cov)` is the probability below `x`. `mvt_probability(lower, upper, loc, scale, df, options)` and `mvt_cdf` do the same for the multivariate t with `df` degrees of freedom and scale matrix `scale`.

```odin
cov := []f64{1, 0.6, 0.6, 1}
r, _ := st.mvn_cdf([]f64{1, 0.5}, nil, cov)
fmt.printf("P(X1 <= 1, X2 <= 0.5) = %.15f (%v)\n", r.probability, r.method)

eq := []f64 {          // four t variables, correlations 0.5
    1, 0.5, 0.5, 0.5,
    0.5, 1, 0.5, 0.5,
    0.5, 0.5, 1, 0.5,
    0.5, 0.5, 0.5, 1,
}
t, _ := st.mvt_probability([]f64{-2.4, -2.4, -2.4, -2.4}, []f64{2.4, 2.4, 2.4, 2.4}, nil, eq, 20)
fmt.printf("P(all |T_i| <= 2.4) = %.15f (%v)\n", t.probability, t.method)

blk := []f64 {         // a chain of correlations: no exact method
    1, 0.6, 0, 0,
    0.6, 1, 0, 0.2,
    0, 0, 1, -0.3,
    0, 0.2, -0.3, 1,
}
l, _ := st.mvn_cdf([]f64{1, 0.5, 0, 1.5}, nil, blk)
fmt.printf("lattice: %.6f, error %.1e, %d evaluations\n", l.probability, l.error, l.evaluations)
```

```
P(X1 <= 1, X2 <= 0.5) = 0.641828990063871 (Quadrature)
P(all |T_i| <= 2.4) = 0.917069770168100 (Quadrature)
lattice: 0.295246, error 5.5e-06, 95232 evaluations
```

There are two methods, and `Mvn_Options.method = .Auto` (the default) picks one:
- **Quadrature.** An exact calculation to about 13 significant digits, also far in the tails. It covers two variables, three normal variables, and correlations of one-factor form ρ_ij = λ_i λ_j for any number of variables. The one-factor form includes equal correlations and the comparisons of Dunnett's test with a control.
- **Lattice.** Genz's randomized lattice rule, the method of R's mvtnorm, for every other correlation matrix. The points are the embedded lattice of Cools, Kuo and Nuyens (up to 1024 dimensions; Richtmyer's lattice beyond), with 12 random shifts per batch and batches of doubling size. The shifts of a batch are integrated on separate threads, with the same result as on one: a probability of 10 variables takes about 35 ms, of 20 variables about 0.15 s. `Mvn_Result.error` estimates its error (3.5 standard errors), usually within a factor of 2 of the true error. The batches are combined with weights fixed in advance rather than by their estimated variances. This keeps the estimate and its error honest when the integrand has narrow features, as with nearly singular correlations, where a batch whose shifts all miss such a feature has both a high mean and a small variance. It stops at `abs_tol` (default 1e-5), at `rel_tol` relative to the probability, or after `max_evaluations` (default 1,000,000). The shifts come from `seed`, so the same call gives the same result.

Singular correlation matrices are accepted. Examples are correlations of ±1 and the correlations of all pairwise differences of k means. A matrix that is not positive semidefinite gives ok = false. Forcing `.Quadrature` on a correlation it does not cover also gives ok = false.

| Field of `Mvn_Result` | Meaning |
|---|---|
| `probability` | |
| `error` | estimated absolute error |
| `evaluations` | integrand evaluations of the lattice rule (0 for quadrature) |
| `method` | `.Quadrature` or `.Lattice` |

### Hotelling's T²

`hotelling_one_sample(x, mu, confidence, intervals)` tests whether the mean vector is `mu` (nil: zero). `hotelling_two_sample(x, y, mu, equal_cov, confidence, intervals)` tests whether the difference of the mean vectors is `mu`. They are the multivariate t-tests: one test for all variables at once, with the correlations between them taken into account.

```odin
a := [][]f64{{-0.03, 0.16}, {-1.1, -0.65}, {-0.1, -0.81}, {0.85, -0.94}, {-0.45, -2.21}, {0.5, 0.87}}
b := [][]f64{{0.92, 3.55}, {1.24, -0.95}, {2.96, -0.24}, {1.09, 1.01}, {-0.58, 1.12}, {0.65, 0.63}, {-0.38, 1.09}}
h, _ := st.hotelling_two_sample(a, b)
defer st.hotelling_destroy(&h)
fmt.printf("T² = %.4f, F = %.4f on (%v, %v) df, p = %.4f\n", h.t2, h.statistic, h.df1, h.df2, h.p_value)
for j in 0 ..< 2 {
    fmt.printf("  variable %d: difference %.4f [%.4f, %.4f]\n", j, h.estimate[j], h.ci_low[j], h.ci_high[j])
}
hu, _ := st.hotelling_two_sample(a, b, equal_cov = false)
defer st.hotelling_destroy(&hu)
fmt.printf("unequal covariances: F = %.4f on (%v, %.3f) df, p = %.4f\n", hu.statistic, hu.df1, hu.df2, hu.p_value)
h1, _ := st.hotelling_one_sample(b, []f64{0, 0}, intervals = .Bonferroni)
defer st.hotelling_destroy(&h1)
fmt.printf("one sample: T² = %.4f, p = %.4f\n", h1.t2, h1.p_value)
```

```
T² = 8.5243, F = 3.8747 on (2, 10) df, p = 0.0568
  variable 0: difference -0.8979 [-2.5419, 0.7462]
  variable 1: difference -1.4838 [-3.5864, 0.6188]
unequal covariances: F = 3.8717 on (2, 9.242) df, p = 0.0601
one sample: T² = 9.7071, p = 0.0902
```

- **Pooled covariances.** By default the two samples share one covariance matrix, and (n1 + n2 - p - 1) / (p (n1 + n2 - 2)) T² follows F(p, n1 + n2 - p - 1), as statsmodels' `test_mvmean_2indep`. The one-sample test uses F(p, n - p), as `test_mvmean`.
- **`equal_cov = false`.** The covariances may differ, the multivariate Behrens-Fisher problem. T² uses S1/n1 + S2/n2, with the degrees of freedom of Krishnamoorthy and Yu (2004). With one variable this is Welch's t-test.
- **Simultaneous intervals.** `ci_low` and `ci_high` hold jointly for all p variables at the confidence level. `.Scheffe` (the default) takes them from the T² distribution: they also hold for every linear combination, so they widen with p. `.Bonferroni` uses t quantiles at (1 - confidence) / (2p), which are narrower when only the p variables matter. Under `equal_cov = false` each variable gets Welch's degrees of freedom.

statsmodels' `confint_mvmean(simult = true)` divides the covariance by n where Johnson and Wichern, the source it cites, divide by n - 1. Its intervals are therefore narrower by a factor of sqrt((n - 1) / n). wotan follows Johnson and Wichern.

| Field of `Hotelling_Result` | Meaning |
|---|---|
| `t2` | Hotelling's T² |
| `statistic`, `df1`, `df2`, `p_value` | T² scaled to F, its degrees of freedom, the p-value |
| `estimate` | the mean vector, or the difference of means x - y |
| `ci_low`, `ci_high` | simultaneous confidence intervals per variable |

The slices are freed with `hotelling_destroy`. The tests need more observations than variables (two-sample pooled: n1 + n2 > p + 1) and a nonsingular covariance.

### MANOVA and Box's M

`manova_oneway(groups)` is the one-way analysis of variance for several variables: do the mean vectors of the groups differ? It gives all four classical statistics, computed from the eigenvalues λ of E⁻¹H, where H is the between-groups and E the within-groups matrix of cross-products. `box_m(groups)` tests whether the groups' covariance matrices are equal, an assumption of MANOVA.

```odin
c := [][]f64 {
    {-0.26, -3.41}, {2.03, -0.47}, {0.64, 2.5}, {1.74, 1.0},
    {1.67, -1.06}, {1.35, 1.57}, {1.36, -0.4}, {-3.15, -1.06},
}
m, _ := st.manova_oneway([][][]f64{a, b, c})
for s in st.Manova_Statistic {
    x := m.tests[s]
    fmt.printf("%-16v %8.4f  F = %.4f on (%v, %v) df, p = %.4f\n", s, x.value, x.statistic, x.df1, x.df2, x.p_value)
}
bm, _ := st.box_m([][][]f64{a, b, c})
fmt.printf("Box's M = %.4f: chi² = %.4f on %v df, p = %.4f; F = %.4f, p = %.4f\n",
    bm.m, bm.chi2, bm.df_chi2, bm.p_chi2, bm.statistic, bm.p_value)
```

```
Pillai             0.2131  F = 1.0735 on (4, 36) df, p = 0.3839
Wilks              0.7917  F = 1.0528 on (4, 34) df, p = 0.3947
Hotelling_Lawley   0.2569  F = 1.0277 on (4, 32) df, p = 0.4080
Roy                0.2302  F = 2.0722 on (2, 18) df, p = 0.1549
Box's M = 7.6730: chi² = 6.4151 on 6 df, p = 0.3783; F = 1.0678, p = 0.3794
```

| Statistic | Value | Notes |
|---|---|---|
| `.Pillai` | Σ λ/(1 + λ) | the most robust to unequal covariances; R's default |
| `.Wilks` | Π 1/(1 + λ) | small values reject; Rao's F |
| `.Hotelling_Lawley` | Σ λ | |
| `.Roy` | max λ | its F is an upper bound, so its p-value is a lower bound |

The F approximations are those of R's `summary.manova`. SAS and statsmodels use McKeon's approximation for the Hotelling-Lawley trace when the error degrees of freedom exceed p + 1, so their F and p for it differ a little. With two groups all four statistics give the same F as Hotelling's pooled two-sample test, and with one variable the F of the one-way ANOVA. `Manova_Result` also holds `df_hypothesis` (groups - 1) and `df_error` (observations - groups). MANOVA needs at least p + groups observations.

Box's M has a chi-squared and an F approximation, as statsmodels' `test_cov_oneway`; every group needs more observations than variables. The test is very sensitive to non-normality, so a small p-value may come from heavy tails rather than from unequal covariances.

### Multivariate normality and sphericity

| Procedure | Tests | Like |
|---|---|---|
| `mardia(x)` | multivariate skewness and kurtosis (`Mardia_Result`) | R `MVN::mvn(mvn_test = "mardia")` |
| `henze_zirkler(x)` | multivariate normality, from the characteristic function | R `MVN::mvn(mvn_test = "hz")` |
| `royston(x)` | multivariate normality from each variable's Shapiro-Wilk or Shapiro-Francia W, 4 to 2000 observations | R `MVN::mvn(mvn_test = "royston")` |
| `bartlett_sphericity(x)` | the variables are uncorrelated (the correlation matrix is the identity) | statsmodels `test_cov_diagonal`, R `psych::cortest.bartlett` |

```odin
all := make([dynamic][]f64, 0, 21)
append(&all, ..a)
append(&all, ..b)
append(&all, ..c)
md, _ := st.mardia(all[:])
fmt.printf("Mardia skewness %.4f (statistic %.4f, p = %.4f), kurtosis %.4f (z = %.4f, p = %.4f)\n",
    md.skewness, md.skew_statistic, md.skew_p_value, md.kurtosis, md.kurt_statistic, md.kurt_p_value)
hz, _ := st.henze_zirkler(all[:])
fmt.printf("Henze-Zirkler %.4f, p = %.4f\n", hz.statistic, hz.p_value)
ro, _ := st.royston(all[:])
fmt.printf("Royston H = %.4f on %.4f df, p = %.4f\n", ro.statistic, ro.df, ro.p_value)
bs, _ := st.bartlett_sphericity(all[:])
fmt.printf("Bartlett's sphericity %.4f on %v df, p = %.4f\n", bs.statistic, bs.df, bs.p_value)
```

```
Mardia skewness 0.8421 (statistic 2.9473, p = 0.5667), kurtosis 8.1703 (z = 0.0976, p = 0.9223)
Henze-Zirkler 0.2732, p = 0.8062
Royston H = 2.3427 on 2.0010 df, p = 0.3101
Bartlett's sphericity 0.9219 on 1 df, p = 0.3370
```

- **Mardia.** The skewness b1,p is referred to chi-squared on p(p + 1)(p + 2)/6 degrees of freedom; below 20 observations its statistic has a small-sample correction. The kurtosis b2,p is p(p + 2) under normality, and its z statistic is two-sided.
- **Henze-Zirkler.** Large values reject; the p-value comes from a log-normal approximation.
- **Royston.** Each variable's W is Shapiro-Francia when its kurtosis exceeds 3 and Shapiro-Wilk otherwise. The W values are combined into H on e degrees of freedom (in `df`), where e is the equivalent number of independent variables. With one variable e = 1.
- **Bartlett's sphericity.** Often used before a factor analysis, which needs correlated variables.

`shapiro_francia(x)` (section 14) is the univariate test behind Royston's.

The covariances of Mardia and Henze-Zirkler have divisor n, as in MVN. The four tests need more observations than variables and no constant variable.

## 34. Quantile, robust, ordinal and multinomial regression

These models complete the GLMs of section 24. They take the response and the predictor columns as the GLMs do: `x[j]` is predictor j, a slice with one value per observation, named `names[j]`. Each has a `_from_df` version for DataFrame columns, which turns String predictors into indicators `name[T.label]` and drops rows with a null. The results own their slices; free them with the model's `_destroy`.

### Quantile regression

`quantreg(y, x, names, tau, options)` fits the tau-quantile of y as a linear function of the predictors (R's `quantreg::rq`, statsmodels' `QuantReg`). The fit minimizes Σ ρ_τ(yᵢ − xᵢβ), where ρ_τ(u) = u (τ − [u < 0]); tau = 0.5 gives least absolute deviations, the median regression.

```odin
income := []f64{420, 541, 901, 639, 750, 945, 829, 979, 1309, 1492, 502, 1184, 2132, 863, 1045, 682}
food := []f64{255, 310, 485, 403, 433, 553, 518, 543, 637, 879, 281, 610, 1009, 465, 582, 359}
for tau in ([]f64{0.5, 0.9}) {
    r, _ := st.quantreg(food, {income}, {"income"}, tau)
    defer st.quantreg_destroy(&r)
    fmt.printf("tau %.1f: ", tau)
    for name, j in r.names {
        fmt.printf("%s %.4f (se %.4f)  ", name, r.params[j], r.std_errors[j])
    }
    fmt.printf("R1 %.4f, unique %v\n", r.pseudo_r2, r.unique)
}
q, _ := st.quantreg(food, {income}, {"income"}, 0.5, {se = .Ker})
defer st.quantreg_destroy(&q)
fmt.printf("ker standard errors: %.4f %.4f; passes through rows %v\n", q.std_errors[0], q.std_errors[1], q.basis)
```

```
tau 0.5: Intercept 87.0318 (se 37.3852)  income 0.4417 (se 0.0512)  R1 0.7891, unique true
tau 0.9: Intercept 46.4185 (se 26.1673)  income 0.5580 (se 0.0268)  R1 0.8580, unique true
ker standard errors: 77.0540 0.0772; passes through rows [2, 11]
```

The coefficients are the exact minimum, found by a simplex method like R's default `method = "br"`. The fitted plane passes through p observations, listed in `basis`. When other coefficients reach the same minimum, `unique` is false (R warns "Solution may be nonunique"), and the coefficients are one of the minimizing solutions, which need not be R's. This happens with tied data, and in an intercept-only fit when n·tau is a whole number. statsmodels' `QuantReg` only approximates the minimum (it reweights least squares); its coefficients differ from the exact ones by up to about 1e-7.

`Quantreg_Options`:

| Field | Meaning |
|---|---|
| `se` | `.Nid` (default): Huber sandwich with a local sparsity estimate from fits at tau ± h, R's `se = "nid"`; `.Iid`: assumes identically distributed errors, R's `"iid"`; `.Ker`: Powell's kernel sandwich, R's `"ker"`; `.Rank`: intervals by inverting the rank-score test, R's `"rank"` (see below) |
| `weights` | positive case weights; R multiplies the rows of x and y by them |
| `no_intercept` | leave out the constant |
| `bofinger` | Bofinger's bandwidth instead of Hall and Sheather's (R's `hs = FALSE`) |
| `confidence` | level of the intervals (default 0.95; 0.90 for `.Rank`, R's `alpha = 0.1`) |
| `rank_nid` | `.Rank` only: the test with local sparsities from fits at tau ± h (R's `iid = FALSE`, Koenker and Machado 1999) instead of identically distributed errors |

The standard errors are those of R's `summary.rq`. R's default for larger n is `"nid"`; for n ≤ 1000 it is the rank-inversion interval, `.Rank`. The t statistics and p-values use n − p degrees of freedom, as R does. For `.Iid`, R estimates the sparsity from a median regression of a few ordered residuals; with small n that fit is often not unique, so R's value then depends on its simplex path.

**Rank-inversion intervals.** `se = .Rank` gives the intervals of R's `summary.rq(se = "rank")` (`rq.fit.br(ci = TRUE)`). For coefficient j and a value b, the model without x_j is fitted to y − b·x_j. Its dual solution, the regression rank scores, gives the rank test of β_j = b (Gutenbrunner, Jurečková, Koenker and Portnoy 1993). The interval is the set of b that this test does not reject at the t quantile with n − p degrees of freedom. The test statistic is a step function of b. It is followed from the estimate outward by parametric linear programming, and the end points are interpolated linearly between the last step inside and the first step outside, as R does. The intervals need not be symmetric and do not rely on a density estimate. `std_errors`, `p_values` and `cov` are NaN, since R reports none for this method. A side that the test never rejects is ±Inf, where R prints ±1.797693e+308. A model with a single column has no intervals (NaN), as in R. The parametric programming is a port of quantreg's Fortran `rqbr`, so the intervals are R's also for tied data and non-unique fits.

```odin
rk, _ := st.quantreg(food, {income}, {"income"}, 0.5, {se = .Rank})
defer st.quantreg_destroy(&rk)
for name, j in rk.names {
    fmt.printf("%-9s %.4f  [%.4f, %.4f]\n", name, rk.params[j], rk.ci_low[j], rk.ci_high[j])
}
```

```
Intercept 87.0318  [6.7129, 129.6548]
income    0.4417  [0.4114, 0.5541]
```

These are 90 % intervals, R's default level for this method.

The result also holds the minimized objective, the objective of the intercept-only model and Koenker and Machado's pseudo-R² `1 - objective / objective_null`, the `bandwidth` of the sparsity estimate and, for `.Iid`, the `sparsity`. `quantreg_predict(&res, x)` gives the fitted quantiles of new rows.

### Robust regression

`rlm(y, x, names, options)` fits a regression that down-weights outliers (statsmodels' `RLM`, R's `MASS::rlm`). It solves Σ ψ((yᵢ − xᵢβ)/s) xᵢ = 0 together with an equation for the scale s.

```odin
air := []f64{80, 80, 75, 62, 62, 62, 62, 62, 58, 58, 58, 58, 58, 58, 50, 50, 50, 50, 50, 56, 70}
water := []f64{27, 27, 25, 24, 22, 23, 24, 24, 23, 18, 18, 17, 18, 19, 18, 18, 19, 19, 20, 20, 20}
acid := []f64{89, 88, 90, 87, 87, 87, 93, 93, 87, 80, 89, 88, 82, 93, 89, 86, 72, 79, 80, 82, 91}
loss := []f64{42, 37, 37, 28, 18, 18, 19, 20, 15, 14, 14, 13, 11, 12, 8, 7, 8, 8, 9, 15, 15}
h, _ := st.rlm(loss, {air, water, acid}, {"air", "water", "acid"})
defer st.rlm_destroy(&h)
for name, j in h.names {
    fmt.printf("%-9s %9.4f  se %.4f  p %.4f\n", name, h.params[j], h.std_errors[j], h.p_values[j])
}
fmt.printf("scale %.4f, weight of row 21 %.4f\n", h.scale, h.weights[20])
b, _ := st.rlm(loss, {air, water, acid}, {"air", "water", "acid"},
               {norm = .Tukey_Bisquare, scale = .Mad_Mass, cov = .Mass_XtX})
defer st.rlm_destroy(&b)
fmt.printf("bisquare, MASS settings: %.4f %.4f %.4f %.4f, scale %.4f\n",
           b.params[0], b.params[1], b.params[2], b.params[3], b.scale)
```

```
Intercept  -41.0265  se 9.7919  p 0.0000
air          0.8294  se 0.1110  p 0.0000
water        0.9261  se 0.3029  p 0.0022
acid        -0.1278  se 0.1286  p 0.3203
scale 2.4405, weight of row 21 0.3681
bisquare, MASS settings: -42.2853 0.9276 0.6507 -0.1123, scale 2.2819
```

`Rlm_Options`:

| Field | Meaning |
|---|---|
| `norm` | ψ function: `.Huber` (default, k = 1.345), `.Tukey_Bisquare` (c = 4.685), `.Hampel` (a, b, c = 2, 4, 8), `.Andrew_Wave` (a = 1.339) |
| `tuning` | the constants above; zeros keep the defaults |
| `scale` | `.Mad` (default): median \|r\| / Φ⁻¹(3/4), as statsmodels; `.Mad_Mass`: median \|r\| / 0.6745, as `MASS::rlm`; `.Huber_Proposal2`: Huber's proposal 2, MASS's `scale.est = "Huber"` and statsmodels' `HuberScale` |
| `scale_k` | the constant of proposal 2 (default 1.345, MASS's `k2`; statsmodels' `HuberScale` uses 2.5) |
| `cov` | `.H1` (default), `.H2`, `.H3`: statsmodels' covariances; `.Mass_XtX`, `.Mass_XtWX`: those of MASS's `summary.rlm` |
| `weights` | inverse-variance weights, MASS's `wt.method = "inv.var"` |
| `no_intercept`, `confidence`, `max_iter` | as for the GLMs |

Both packages reweight least squares from the least-squares fit and stop early: statsmodels when the deviance changes by less than 1e-8, MASS when the residuals change by less than 1e-4. wotan follows the same path and then solves the estimating equations exactly, so its estimates are their limit. They agree with statsmodels to about 1e-8 and with MASS to about 1e-4. The bisquare, Hampel and Andrew ψ functions redescend to 0, so the solution need not be unique; like both packages, wotan returns the one reached from least squares. The statistics are z values with normal p-values, as statsmodels reports them. `weights` holds each observation's final weight ψ(u)/u; row 21 above, the largest residual, counts a third. When more than half the data lie exactly on the fit, the scale is 0, `converged` is true and the standard errors are NaN.

statsmodels 0.13.5's `Hampel` norm has two sign errors: `psi(-3)` returns +2 and `psi_deriv` is positive on the descending part. Its coefficients are unaffected (the weights are right), but its standard errors are wrong when residuals fall between b and c.

### Ordinal regression

`polr(y, x, names, options)` fits the cumulative link model for ordered categories (R's `MASS::polr`, statsmodels' `OrderedModel`):

P(Y ≤ k) = F(ζₖ − xβ − offset),  k = 0 … K−2.

`y` holds the category of each observation, 0 to K−1, and every category must occur. The thresholds ζ take the place of an intercept. A positive coefficient shifts the distribution toward the higher categories.

```odin
dose := []f64{0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1.2, 2.2}
male := []f64{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0}
resp := []int{0, 0, 1, 0, 2, 2, 0, 1, 0, 1, 2, 1, 0, 0, 1, 2, 2, 2, 1, 1} // none, partial, full
o, _ := st.polr(resp, {dose, male}, {"dose", "male"})
defer st.polr_destroy(&o)
for name, j in o.names {
    fmt.printf("%-6s %8.4f  se %.4f\n", name, o.params[j], o.std_errors[j])
}
fmt.printf("log-likelihood %.4f, LR test %.4f (p %.4f)\n", o.log_likelihood, o.lr_statistic, o.lr_p_value)
pr, _ := st.polr_predict(&o, {[]f64{2.0}, []f64{0}})
defer delete(pr)
fmt.printf("dose 2, female: P(none, partial, full) = %.4f %.4f %.4f\n", pr[0], pr[1], pr[2])
```

```
dose     2.8579  se 0.9466
male     0.3188  se 1.0054
0|1      3.8066  se 1.6177
1|2      6.8289  se 2.2704
log-likelihood -13.7557, LR test 16.3312 (p 0.0003)
dose 2, female: P(none, partial, full) = 0.1291 0.6236 0.2473
```

`params` holds β, then the K−1 thresholds; `names` labels them, the thresholds as "0|1", "1|2" (or with the response labels from `polr_from_df`). `Polr_Options.link` is `.Logit` (default, the proportional odds model), `.Probit`, `.Cloglog` (F(x) = 1 − exp(−eˣ)), `.Loglog` (F(x) = exp(−e⁻ˣ)) or `.Cauchit`; `weights` are frequency weights and `offset` is added to xβ. The fit is Newton's method with the exact derivatives. R's polr stops its BFGS search early (6e-4 from the maximum in R's own example) and takes standard errors from a numerical Hessian; wotan's standard errors are the inverse observed information at the exact maximum. The result also holds the thresholds-only model, the likelihood-ratio test against it, AIC, BIC and the fitted probabilities of each observation (`fitted`, n × K). When a category boundary is perfectly separated by the predictors, the maximum lies at infinity and `converged` is false.

`polr_from_df(&df, response, predictors, options, levels, weights, offset)` reads a String, Int or Bool response. Ordered labels rarely sort alphabetically, so pass their order in `levels`, as in `levels = {"low", "mid", "high"}`; rows with other labels are dropped.

### Multinomial logit

`mnlogit(y, x, names, options)` fits unordered categories (statsmodels' `MNLogit`, R's `nnet::multinom`, Stata's `mlogit`). Category 0 is the baseline, and each other category k has its own coefficients:

P(Y = k) = exp(xβₖ) / (1 + Σₗ exp(xβₗ)).

```odin
age := []f64{23, 35, 41, 52, 29, 61, 47, 33, 58, 26, 44, 39, 55, 31, 65, 28, 50, 37, 42, 60}
mode := []int{0, 1, 1, 2, 0, 2, 1, 0, 2, 0, 1, 1, 2, 1, 2, 0, 1, 0, 2, 2} // bike, bus, car
m, _ := st.mnlogit(mode, {age}, {"age"})
defer st.mnlogit_destroy(&m)
p := len(m.names)
for k in 1 ..< m.levels {
    fmt.printf("category %d vs 0: ", k)
    for name, j in m.names {
        fmt.printf("%s %.4f (se %.4f)  ", name, m.params[(k - 1) * p + j], m.std_errors[(k - 1) * p + j])
    }
    fmt.println()
}
fmt.printf("pseudo R2 %.4f, LR %.4f on %v df\n", m.pseudo_r2, m.lr_statistic, m.df_model)
mp, _ := st.mnlogit_predict(&m, {[]f64{30, 60}})
defer delete(mp)
fmt.printf("age 30: %.3f %.3f %.3f; age 60: %.3f %.3f %.3f\n", mp[0], mp[1], mp[2], mp[3], mp[4], mp[5])
```

```
category 1 vs 0: Intercept -12.4205 (se 6.5653)  age 0.3641 (se 0.1914)  
category 2 vs 0: Intercept -26.3965 (se 9.7124)  age 0.6523 (se 0.2427)  
pseudo R2 0.5929, LR 25.9958 on 2 df
age 30: 0.816 0.183 0.001; age 60: 0.000 0.035 0.965
```

`params`, `std_errors` and the other coefficient slices are (K−1) × p, row k−1 for category k; `names` labels the p columns and `categories` the categories. The fit is Newton's method to the exact maximum (multinom stops its BFGS search at a relative change of 1e-8). The result holds the intercept-only model, the likelihood-ratio test, McFadden's pseudo-R², AIC, BIC and the fitted probabilities (n × K). With two categories the model is the logistic GLM of section 24. `mnlogit_from_df` takes the response labels in the order of `levels`, the first being the baseline. Separation gives `converged = false`, as for `polr`.

## 35. Count, censored, bounded, survival and clustered regression

These models cover responses that the GLMs of section 24 handle poorly:
- counts with more zeros than a Poisson or negative binomial allows;
- values censored at a limit;
- proportions strictly between 0 and 1;
- survival times with censoring;
- observations grouped in clusters.

They take the response and predictor columns as the GLMs do, and each has a `_from_df` version that turns String predictors into indicators `name[T.label]` and drops rows with a null. The results own their slices; free them with the model's `_destroy`.

Except for GEE, the models are fitted by maximum likelihood, using Newton's method with the exact derivatives (`optimize.newton_maximize`, see the [optimize guide](optimize_guide.md#3-newtons-method)). They stop at the maximum itself rather than at an optimizer's tolerance, so their estimates are the limits that R's packages approach; the standard errors are the inverse observed information unless stated otherwise. When the likelihood keeps rising toward infinite coefficients, `converged` is false. This happens with separation, with a scale that collapses to 0, or with a negative binomial that has no overdispersion.

### Zero-inflated and hurdle count models

`zeroinfl(y, x, names, z, zero_names, options)` and `hurdle(y, x, names, z, zero_names, options)` add a binary "zero part" with its own regressors z to a count model with mean μ = exp(xβ + offset) (R's `pscl::zeroinfl` and `pscl::hurdle`, statsmodels' `ZeroInflatedPoisson` and `ZeroInflatedNegativeBinomialP`):

- zero-inflated: P(Y = 0) = π + (1 − π) f(0) and P(Y = y) = (1 − π) f(y), where π = F(zγ) is the probability of an extra zero;
- hurdle: P(Y = 0) = 1 − F(zγ) and P(Y = y) = F(zγ) f(y) / (1 − f(0)), where F(zγ) is the probability of a positive count.

Pass the same columns as x and z to use the same regressors in both parts, or `nil` for a zero part with only an intercept.

```odin
fish := []f64{0, 1, 3, 0, 0, 2, 0, 7, 0, 2, 0, 0, 5, 1, 0, 0, 4, 1, 0, 9, 0, 0, 0, 2, 6, 0, 1, 0, 0, 3}
people := []f64{1, 2, 4, 1, 2, 3, 1, 4, 2, 3, 1, 2, 4, 2, 1, 3, 3, 1, 2, 4, 1, 3, 2, 1, 4, 2, 2, 1, 3, 3}
camper := []f64{0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1}
zi, _ := st.zeroinfl(fish, {people}, {"people"}, {camper}, {"camper"})
defer st.zero_count_destroy(&zi)
for name, j in zi.names {
    fmt.printf("%-16s %8.4f  se %.4f\n", name, zi.params[j], zi.std_errors[j])
}
fmt.printf("log-likelihood %.4f, AIC %.4f, converged %v\n", zi.log_likelihood, zi.aic, zi.converged)
mean, p0, _ := st.zero_count_predict(&zi, {[]f64{2}}, {[]f64{0}})
defer delete(mean)
defer delete(p0)
fmt.printf("2 people, no camper: E(fish) %.4f, P(0) %.4f\n", mean[0], p0[0])
h, _ := st.hurdle(fish, {people}, {"people"}, {camper}, {"camper"})
defer st.zero_count_destroy(&h)
fmt.printf("hurdle: log-likelihood %.4f, AIC %.4f\n", h.log_likelihood, h.aic)
```

```
count_Intercept   -2.4306  se 0.9998
count_people       1.0513  se 0.2632
zero_Intercept    -1.1636  se 2.4820
zero_camper       -0.5402  se 2.3737
log-likelihood -37.0685, AIC 82.1370, converged true
2 people, no camper: E(fish) 0.5489, P(0) 0.6088
hurdle: log-likelihood -38.4797, AIC 84.9593
```

`params` holds the count coefficients, then the zero-part coefficients, then `log(theta)` for the negative binomial. The names carry the prefixes `count_` and `zero_`, as R's `coef()` does, and `n_count` and `n_zero` give the sizes of the two parts.

`Zero_Count_Options`:

| Field | Meaning |
|---|---|
| `dist` | `.Poisson` (default), `.Negative_Binomial` (variance μ + μ²/θ, θ estimated) or `.Geometric` (θ = 1) |
| `link` | inverse link F of the zero part: `.Logit` (default), `.Probit`, `.Cloglog`, `.Loglog`, `.Cauchit` |
| `weights` | frequency weights |
| `offset`, `zero_offset` | added to xβ and to zγ |
| `no_intercept`, `zero_no_intercept` | leave out the constant of either part |
| `confidence`, `max_iter` | as for the GLMs |

The result also holds θ, the expected count (`fitted`), the probability of a zero (`zero_prob`) and μ (`count_mean`) of each observation, and AIC and BIC. `zero_count_predict(&res, x, z, offset, zero_offset)` gives the expected count and P(Y = 0) of new rows. `zeroinfl_from_df` and `hurdle_from_df` take two predictor lists and optional weight, offset and zero-offset columns.

The hurdle's zero part is an ordinary binary regression of y > 0. Its count part uses only the positive counts, so the two parts are fitted independently. The zero-inflated likelihood mixes them and can have more than one maximum: for example, many extra zeros with little overdispersion, or the reverse. wotan therefore fits it from three starting points and keeps the highest maximum:
- pscl's start (Poisson regression, logistic regression of the zero indicator, θ = 1);
- the plain count regression with little inflation;
- a mix of the two.

In small samples, the likelihood can keep rising toward infinite coefficients. This happens when a combination of the zero-part regressors separates some zeros, or when there are no more positive counts than count coefficients. Such fits return `converged = false`. pscl stops at a finite point in these cases. With the negative binomial, data without overdispersion send θ to infinity: the fit then stops with `converged = false`, and its coefficients equal the Poisson model's.

### Tobit regression

`tobit(y, x, names, options)` fits the censored normal regression (R's `AER::tobit`, which is `survreg` with a Gaussian distribution; Stata's `tobit`). The latent y* = xβ + offset + σε is observed as the limit when it falls beyond it:

```odin
hours := []f64{0, 18.5, 0, 22, 31.4, 6.2, 0, 40.2, 0, 11.3, 17.3, 45.8, 0, 0, 26.9, 0, 34.1, 0, 12.6, 38.2}
educ := []f64{10, 12, 9, 16, 14, 11, 8, 18, 12, 10, 15, 17, 9, 11, 13, 10, 18, 8, 14, 16}
t, _ := st.tobit(hours, {educ}, {"educ"})
defer st.tobit_destroy(&t)
for name, j in t.names {
    fmt.printf("%-10s %8.4f  se %.4f\n", name, t.params[j], t.std_errors[j])
}
fmt.printf("sigma %.4f, %d censored, %d observed, LR %.4f (p %.2e)\n",
           t.scale, t.n_left, t.n_uncensored, t.lr_statistic, t.lr_p_value)
```

```
Intercept  -61.8275  se 12.2013
educ         5.7860  se 0.8682
log(scale)   2.2517  se 0.2124
sigma 9.5037, 8 censored, 12 observed, LR 28.0466 (p 1.18e-07)
```

`Tobit_Options.censoring` is `.Left` (default; values ≤ `left`, which is 0 by default as in AER), `.Right` (values ≥ `right`) or `.Both`. The options also take weights, an offset, `no_intercept`, `confidence` and `max_iter`.

`params` ends with log σ, as in R's output. The result also holds:
- σ itself (`scale`);
- the counts of censored and uncensored rows;
- the latent means (`fitted`);
- the likelihood-ratio test against the intercept-only model;
- the Wald test of all slopes that AER's `summary` prints;
- AIC and BIC.

`tobit_predict(&res, x)` gives latent means. Without any censored value the fit is least squares, with σ² = RSS / n. The scale is identified as long as some values are uncensored, or values sit at both limits.

### Beta regression

`betareg(y, x, names, z, precision_names, options)` models responses strictly between 0 and 1, such as rates and shares (R's `betareg`, statsmodels' `BetaModel`): y has a beta distribution with mean μ = F(xβ + offset) and precision φ = exp(zγ), so Var(y) = μ(1 − μ) / (1 + φ). With `z = nil` the precision is constant.

```odin
share := []f64{0.18, 0.24, 0.05, 0.52, 0.33, 0.12, 0.41, 0.44, 0.21, 0.55, 0.16, 0.47, 0.13, 0.26, 0.63, 0.31}
price := []f64{3.1, 2.2, 3.6, 1.5, 2.4, 2.9, 1.2, 2.0, 3.3, 0.9, 2.6, 1.8, 3.8, 2.1, 1.1, 2.7}
b, _ := st.betareg(share, {price}, {"price"}, nil, nil)
defer st.betareg_destroy(&b)
for name, j in b.names {
    fmt.printf("%-20s %8.4f  se %.4f\n", name, b.params[j], b.std_errors[j])
}
fmt.printf("phi %.4f (se %.4f), pseudo R2 %.4f\n", b.phi, b.phi_std_error, b.pseudo_r2)
```

```
Intercept              1.1791  se 0.2635
price                 -0.8913  se 0.1169
precision_Intercept    3.5747  se 0.3502
phi 35.6839 (se 12.4982), pseudo R2 0.7839
```

The precision coefficients are on the log scale and named `precision_...`. When the precision is constant, `phi` and `phi_std_error` give it on its own scale, the "(phi)" row of R's summary.

`Betareg_Options`:
- `link`: any of the five links of the zero part above, logit by default.
- `weights` and `offset`.
- `no_intercept` and `precision_no_intercept`.
- `observed_information`: by default the standard errors come from the expected information, as in betareg. Set this to use the observed information, statsmodels' default.

The result also holds:
- μ and φ of each observation (`fitted`, `precision`);
- betareg's pseudo-R², the squared correlation of xβ + offset with F⁻¹(y);
- the likelihood-ratio test against a constant mean and precision (when both parts have an intercept);
- AIC and BIC.

`betareg_predict(&res, x, z)` gives μ and φ of new rows.

### Parametric survival regression

`survreg(time, status, x, names, options)` fits the accelerated failure time model (R's `survival::survreg`):

log T = xβ + offset + σW,

where W has the extreme value (Weibull, exponential), normal (log-normal) or logistic (log-logistic) distribution. The Gaussian and logistic models use T itself rather than log T. `status` codes each observation as in survival's `Surv(type = "interval")`:
- 0, right-censored at `time`;
- 1, an event at `time`;
- 2, left-censored at `time`;
- 3, interval-censored between `time` and `options.time2`.

The constants `SURV_RIGHT_CENSORED`, `SURV_EVENT`, `SURV_LEFT_CENSORED` and `SURV_INTERVAL_CENSORED` name the codes.

```odin
months := []f64{5, 8, 12, 3, 22, 15, 9, 30, 18, 7, 26, 11, 14, 4, 20, 33}
status := []int{1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0}
dose := []f64{1, 2, 3, 1, 4, 3, 2, 4, 3, 1, 4, 2, 3, 1, 3, 4}
s, _ := st.survreg(months, status, {dose}, {"dose"})
defer st.survreg_destroy(&s)
for name, j in s.names {
    fmt.printf("%-10s %8.4f  se %.4f\n", name, s.params[j], s.std_errors[j])
}
fmt.printf("Weibull shape %.4f, log-likelihood %.4f\n", 1 / s.scale[0], s.log_likelihood)
med, _ := st.survreg_predict(&s, {[]f64{1, 4}})
defer delete(med)
fmt.printf("median survival: dose 1 %.2f months, dose 4 %.2f months\n", med[0], med[1])
```

```
Intercept    1.0658  se 0.1626
dose         0.6344  se 0.0700
log(scale)  -1.5284  se 0.2531
Weibull shape 4.6110, log-likelihood -26.3965
median survival: dose 1 5.06 months, dose 4 33.91 months
```

A positive coefficient lengthens survival. In the Weibull model the shape of R's `dweibull` is 1/σ and its scale is exp(xβ + offset). The exponential is the Weibull with σ = 1.

`Survreg_Options`:

| Field | Meaning |
|---|---|
| `dist` | `.Weibull` (default), `.Exponential`, `.Log_Normal`, `.Log_Logistic`, `.Gaussian`, `.Logistic` |
| `time2` | upper ends of the interval-censored rows |
| `strata` | stratum 0 … S−1 of each row; each stratum gets its own scale, named `log(scale)[k]` |
| `scale` | a fixed σ (0 = estimated) |
| `weights`, `offset`, `no_intercept`, `confidence`, `max_iter` | as above |

The log-likelihood is that of the times, as survreg reports it: for the log-scale distributions it includes −log t of each exact time. The result also holds the scales, the linear predictors, the counts by status, the likelihood-ratio test against the intercept-only model (with the same strata), AIC and BIC. `survreg_predict(&res, x, p, offset, strata)` gives the p-quantile of the survival time, the median by default.

`survreg_from_df(&df, time, status, predictors, options, time2, weights, offset, strata)` reads:
- a numeric status column, or a Bool column of events;
- a `time2` column, which may be null except on interval-censored rows;
- a strata column with any labels.

### Generalized estimating equations

`gee(y, x, names, groups, family, options)` fits a GLM mean to clustered or longitudinal data (R's `gee`, statsmodels' `GEE`). Observations with the same `groups` id form a cluster, in data order. The estimating equations

Σᵢ Dᵢᵀ Vᵢ⁻¹ (yᵢ − μᵢ) = 0,  Vᵢ = φ Aᵢ^½ R(α) Aᵢ^½

use a working correlation R between the observations of a cluster. The robust (sandwich) standard errors remain valid when R is wrong.

```odin
patient := []int{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8}
week := []f64{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}
treated := []f64{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0}
symptom := []f64{1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1}
g, _ := st.gee(symptom, {week, treated}, {"week", "treated"}, patient, .Binomial, {correlation = .Exchangeable})
defer st.gee_destroy(&g)
p := len(g.params)
for name, j in g.names {
    fmt.printf("%-10s %8.4f  robust se %.4f  naive se %.4f\n",
               name, g.params[j], g.std_errors[j], math.sqrt(g.cov_naive[j * p + j]))
}
fmt.printf("exchangeable correlation %.4f, scale %.4f, %d clusters\n", g.alpha, g.scale, g.n_clusters)
```

```
Intercept    2.8665  robust se 1.1758  naive se 1.1551
week        -0.8390  robust se 0.4845  naive se 0.5066
treated     -1.9439  robust se 0.7515  naive se 0.8265
exchangeable correlation -0.1308, scale 1.3072, 8 clusters
```

`Gee_Options`:

| Field | Meaning |
|---|---|
| `link` | as for the GLMs (default: the family's canonical link) |
| `correlation` | `.Independence` (default), `.Exchangeable`, `.AR1`, `.Unstructured`; AR(1) and unstructured go by position within the cluster |
| `cov` | the covariance behind `std_errors` and the tests: `.Robust` (default), `.Naive` (model based), `.Bias_Reduced` (the sandwich of Mancl and DeRouen, for few clusters) |
| `scale` | a fixed φ (0 = estimated) |
| `nb_alpha` | α of the negative binomial's variance μ + αμ² (default 1, as statsmodels) |
| `offset`, `no_intercept`, `confidence`, `max_iter` | as for the GLMs |

The estimators are those of R's `gee` package, computed from the Pearson residuals e:
- the scale φ = Σe² / (N − p), estimated for every family;
- exchangeable: α = Σᵢ Σⱼ<ₖ eᵢⱼeᵢₖ / (φ (Σᵢ nᵢ(nᵢ−1)/2 − p)), the same as statsmodels;
- AR(1) and unstructured: gee's moment ratios ("AR-M" with M = 1).

statsmodels fixes φ = 1 for the binomial and Poisson. Set `scale = 1` to match it; the robust covariance does not depend on φ.

The estimates are iterated to the exact fixed point, where gee stops at a relative change of 1e-3 by default. A working correlation that is not positive definite (an exchangeable α below −1/(m − 1)) is still used whenever it can be inverted, as gee does. In very small samples the iteration may have no fixed point; then `converged` is false.

The result holds:
- the robust and naive covariances;
- φ and α;
- the working correlation matrix of the largest cluster;
- the fitted means and the number of clusters.

`gee_predict(&res, x)` gives means of new rows. `gee_from_df(&df, response, predictors, groups, family, options, offset)` takes the cluster column by name (String, Int or Bool).

## 36. Survival analysis II: time-varying covariates, diagnostics and competing risks

This section extends the survival analysis of section 25:
- **Cox models on (start, stop] rows:** delayed entry and covariates that change over time.
- **Case weights and robust variances** for weighted data and for subjects with several rows or several events.
- **The Nelson-Aalen estimator** of the cumulative hazard.
- **Cox residuals and the test of proportional hazards:** how well the model fits, and which subjects drive it.
- **Competing risks:** cumulative incidence curves, Gray's test and Fine-Gray regression, for subjects who can fail from one of several causes.

```odin
res, _ := st.cox_ph(stop, event, {age, transplant}, {"age", "transplant"}, {entry = start})  // time-varying covariates
zph, _ := st.cox_zph(&res)                       // proportional hazards?
mart, _ := st.cox_residuals(&res, .Martingale)
ci, _ := st.cumulative_incidence(months, cause, {group = sex})   // competing risks
fg, _ := st.fine_gray(months, cause, {age, male}, {"age", "male"})
```

### (start, stop] data: delayed entry and time-varying covariates

`Cox_Options.entry` gives every row the start of its interval: row i is at risk on (entry[i], time[i]], as in R's `Surv(start, stop, event)`. This covers two situations:
- **Delayed entry (left truncation):** a subject joins the study some time after the origin of the time scale, e.g. at the first visit after diagnosis. It is in no risk set before its entry.
- **Time-varying covariates:** a subject whose covariates change gets one row per interval in which they are constant. Only the last row carries the event.

The Stanford heart transplant data (R's `jasa1`) are the classical example. Patients join the waiting list at time 0, and some receive a heart later. A patient transplanted at day 35 has two rows: (0, 35] with `transplant = 0` and no event, and (35, end] with `transplant = 1` and the event or censoring at the end. The 103 patients give 170 rows; `age` is centred at 48 years and `year` counts years since 1967.

```odin
res, _ := st.cox_ph(stop, event, {age, year, surgery, transplant}, {"age", "year", "surgery", "transplant"},
                    {entry = start})
defer st.cox_destroy(&res)
fmt.print(st.cox_summary(&res, context.temp_allocator))
```

```
Cox proportional hazards model (Efron ties)
Observations: 170    Events: 75
Log partial likelihood: -290.565    Null: -298.121    AIC: 589.131    Concordance: 0.6355
Iterations: 6
                  coef   exp(coef)     std err         z     P>|z|      [lower      upper]
age            0.02719       1.028     0.01371     1.983    0.0474    0.000314     0.05407
year           -0.1464      0.8638     0.07047    -2.077    0.0378     -0.2845   -0.008253
surgery        -0.6371      0.5288      0.3672    -1.735    0.0828      -1.357     0.08263
transplant    -0.01288      0.9872      0.3133    -0.041     0.967      -0.627      0.6012
Likelihood ratio        15.11 on 4 df, p = 0.004474
Wald                    14.49 on 4 df, p = 0.005878
Score (log-rank)        15.03 on 4 df, p = 0.004632
```

Once age, calendar year and prior surgery are accounted for, a transplant shows no effect on the hazard (hazard ratio 0.99). Comparing transplanted with non-transplanted patients directly would be wrong: patients who die early never get the chance of a transplant. The (start, stop] rows count each patient as untransplanted until the day of the transplant.

The risk set at an event time t holds the rows of the stratum with entry < t ≤ time. A row whose interval starts exactly at t is not at risk at t. `n` counts rows and `events` counts the rows with an event, unweighted.

The options of section 25 gain four fields:

| Field | Meaning |
|---|---|
| `entry` | start of each row's interval (nil = at risk from the start); must be below the row's time |
| `weights` | case weights, finite and > 0 (nil = all 1) |
| `cluster` | subject (or other cluster) of each row for the robust variance (nil = each row its own cluster) |
| `variance` | `.Auto` (default), `.Model` or `.Robust`: the covariance behind the standard errors, intervals and Wald test |

`cox_ph_from_df(&df, time, event, covariates, options, strata = "", entry = "", weights = "", cluster = "")` takes them as column names. The DataFrame columns replace `options.strata`, `options.entry`, `options.weights` and `options.cluster`, which are ignored there. `res.data.rows` holds the data frame row of each fitted row, since rows with a null are left out.

### Case weights and the robust variance

With `weights`, row i counts w_i times in the partial likelihood. With Breslow's ties a whole-number weight is the same as repeating the row. Efron's method gives the tied events of a time their mean weight, as R does. Repeating a row that ties with an event adds tied events, which changes Efron's correction, so weights and repeated rows then differ slightly.

The robust (sandwich) variance of Lin and Wei does not rely on the model's own information matrix. It is the variance to use when the rows of a subject are not independent: several events per subject, weights that are not frequencies, or clustered subjects. It is D′D, where D holds the dfbeta residuals (below) summed per cluster.

`variance = .Auto` follows R's rule: robust when `cluster` is given or a weight is not a whole number, else the model variance. With the robust variance:
- `std_errors`, `cov`, the intervals, z statistics and the Wald test use it;
- `model_std_errors` keeps the standard errors from the inverse information;
- `robust_score_test` holds R's robust score test.

The likelihood-ratio and score tests assume independent rows either way.

The Andersen-Gill model treats recurrent events as (start, stop] rows of one subject. In R's `bladder2` data, 85 patients with bladder cancer have 112 tumour recurrences in 178 rows. The covariates are the treatment (`rx`: 1 = thiotepa, 0 = placebo), the size of the largest initial tumour and the number of initial tumours. Each patient is a cluster:

```odin
ag, _ := st.cox_ph(stop, event, {rx, size, number}, {"rx", "size", "number"},
                   {entry = start, cluster = id, ties = .Breslow})
defer st.cox_destroy(&ag)
fmt.print(st.cox_summary(&ag, context.temp_allocator))
```

```
Cox proportional hazards model (Breslow ties)
Observations: 178    Events: 112
Log partial likelihood: -453.243    Null: -461.629    AIC: 912.485    Concordance: 0.6343
Iterations: 6
                 coef   exp(coef)     std err   robust se         z     P>|z|      [lower      upper]
rx            -0.4598      0.6314         0.2       0.258    -1.782    0.0747     -0.9655      0.0459
size         -0.04256      0.9583     0.06903     0.07555    -0.563     0.573     -0.1906      0.1055
number         0.1716       1.187     0.04733     0.06131     2.799   0.00512     0.05147      0.2918
Likelihood ratio        16.77 on 3 df, p = 0.000787
Wald                    11.76 on 3 df, p = 0.008256
Score (log-rank)        18.57 on 3 df, p = 0.0003355
Robust score            11.44 on 3 df, p = 0.009588
```

These are R's results for this model. The robust standard errors are 9% to 30% larger than the model ones: the recurrences of one patient are correlated, and the model variance ignores that. With the model variance alone, the effect of thiotepa would look significant at 2.2% instead of 7.5%.

The result also holds the fitted data in `data` (`Cox_Data`: times, entries, weights, events, strata and covariates). The diagnostics below need no inputs besides the result; `cox_destroy` frees the copy.

### The Nelson-Aalen estimator

`nelson_aalen(time, event, options)` estimates the cumulative hazard H(t) = Σ d/n over the event times up to t, as R's `survfit(stype = 2)`. It also estimates the survival function exp(−H(t)) (the Breslow or Fleming-Harrington estimate). This is the step-function analogue of a Cox model without covariates; it lies a little above the Kaplan-Meier curve. Free the result with `na_destroy`.

```odin
na, _ := st.nelson_aalen(weeks[:21], relapse[:21])   // the 6-MP group
defer st.na_destroy(&na)
for t, i in na.time {
    if na.n_events[i] == 0 {continue}
    fmt.printf("%6.0f %8.0f %7.0f %9.4f %8.4f %9.4f   %.4f  %.4f\n", t, na.n_at_risk[i], na.n_events[i],
               na.cumhaz[i], na.std_error[i], na.survival[i], na.ci_low[i], na.ci_high[i])
}
```

```
  time  at risk  events    H(t)   std err  exp(-H)   [95% interval]
     6       21       3    0.1429   0.0825    0.8669   0.7375  1.0000
     7       17       1    0.2017   0.1013    0.8174   0.6702  0.9969
    10       15       1    0.2683   0.1213    0.7646   0.6029  0.9698
    13       12       1    0.3517   0.1471    0.7035   0.5272  0.9387
    16       11       1    0.4426   0.1730    0.6424   0.4577  0.9016
    22        7       1    0.5854   0.2243    0.5569   0.3588  0.8644
    23        6       1    0.7521   0.2795    0.4714   0.2726  0.8152
```

`Na_Options` is all zeros by default:

| Field | Meaning |
|---|---|
| `ties` | `.Nelson_Aalen` (default): d/n per time; `.Fleming_Harrington`: the d tied events leave one at a time, Σ_{l<d} 1/(n − l) (R's `ctype = 2`) |
| `entry` | delayed entry, as in `kaplan_meier` |
| `conf_type`, `confidence` | the interval of exp(−H), formed like those of `kaplan_meier` with the standard error of H as that of log S |

`Na_Result` holds `time`, `n_at_risk`, `n_events`, `n_censored`, `cumhaz`, `std_error` (of H: √(Σ d/n²), or Σ 1/(n − l)² for Fleming-Harrington), `survival`, `ci_low`, `ci_high`, the median of exp(−H) with its interval, `n` and `events`. One row per distinct time, as in `Km_Result`.

### Cox residuals

`cox_residuals(&res, type, collapse = nil)` returns the residuals of a fit (R's `residuals.coxph`) in a `Cox_Residuals`: `values` (rows × columns, row-major), `rows`, `columns` and `row`, the fitted row of each result row. Free it with `cox_residuals_destroy`.

| `type` | Columns | What it shows |
|---|---|---|
| `.Martingale` | 1 | events minus expected events: δ − exp(xᵀβ) H₀ over the row's interval. Plotted against a covariate left out of the model, it shows the covariate's functional form |
| `.Deviance` | 1 | the martingale residual made more symmetric: sign(m) √(−2 (m + δ log(δ − m))). Large values flag subjects the model fits badly |
| `.Score` | one per covariate | each row's contribution to the score at β̂ |
| `.Schoenfeld` | one per covariate | per event: the covariate minus its risk-weighted mean at the event time. Rows by stratum, then time; `time` and `stratum` hold them |
| `.Scaled_Schoenfeld` | one per covariate | Schoenfeld × V × events + β̂ (V the model covariance): estimates of β(t). A trend over time means the effect is not proportional |
| `.Dfbeta` | one per covariate | the approximate change in β̂ when the row is left out: weight × score × V |
| `.Dfbetas` | one per covariate | dfbeta divided by the standard errors |

The residuals follow R's weighting: martingale, deviance, score and Schoenfeld residuals are not multiplied by the case weights; dfbeta and dfbetas are. With Efron's ties a subject that fails gets only its share of the hazard jump at its own time, as in R.

`collapse` sums the rows of each label, e.g. the rows of one subject in (start, stop] data. The result then has one row per label, in increasing order (in `row`). Deviance residuals are formed from the summed martingale residuals and events, as in R. A subject with more than one event can then give NaN, as in R; the formula assumes at most one event. The Schoenfeld kinds take no collapse.

```odin
dfb, _ := st.cox_residuals(&cox, .Dfbeta)          // the leukemia fit of section 25
defer st.cox_residuals_destroy(&dfb)
mart, _ := st.cox_residuals(&res, .Martingale, id)  // the heart fit, one row per patient
defer st.cox_residuals_destroy(&mart)
```

The largest dfbeta of the leukemia fit belongs to the placebo patient who relapsed at week 23, the longest placebo remission: leaving them out would raise the coefficient from 1.572 by 0.133. The collapsed martingale residuals of the heart fit have 103 rows, one per patient.

### Testing proportional hazards

The Cox model assumes that the hazard ratio of a covariate does not change with time. `cox_zph(&res, transform)` tests this, as R's `cox.zph`. For each covariate it is the score test of adding x · g(t) to the model, with g a function of time. A small p-value means the effect changes with time. The GLOBAL row tests all covariates at once. Free the result with `cox_zph_destroy`.

```odin
zph, _ := st.cox_zph(&res)          // the heart fit
defer st.cox_zph_destroy(&zph)
for t, j in zph.tests {
    fmt.printf("%-10s %8.4f %3v %8.4f\n", zph.names[j], t.statistic, t.df, t.p_value)
}
```

```
age          0.8687   1   0.3513
year         1.7154   1   0.1903
surgery      0.0977   1   0.7546
transplant   0.1874   1   0.6651
GLOBAL       3.4418   4   0.4868
```

Nothing suggests non-proportional hazards in the heart data. For the leukemia fit of section 25 the test gives χ² = 0.0229 (p = 0.88).

| `transform` | g(t) |
|---|---|
| `.Km` (default, R's) | 1 − the Kaplan-Meier estimate just before t |
| `.Rank` | the rank of t among all times |
| `.Identity` | t |
| `.Log` | log t; ok = false if a time is not above 0 |

g is centred at its mean over the events. `Cox_Zph_Result` holds:
- `names` (the covariates, then "GLOBAL") and `tests`;
- the plotting data, one row per event by stratum then time: `time`, `x` (the transformed times) and `y` (the scaled Schoenfeld residuals + β̂, rows × covariates, an estimate of β(t));
- `stratum` and `var`.

Plotting `y[, j]` against `x` shows how the effect of covariate j changes. With strata, the residuals are scaled within each stratum and are NaN for a covariate that is constant in the stratum, as in R.

There is one test per column, as R's `cox.zph(terms = FALSE)`. A String covariate's indicator columns are tested separately, not as one term.

### Competing risks

When subjects can fail from several causes, the failure from one cause prevents the others: a patient who dies cannot progress to cancer afterwards. One minus the Kaplan-Meier curve of one cause, with the other causes treated as censorings, then overstates the probability of that cause. It describes a world without the other causes. The cumulative incidence F_k(t) = P(T ≤ t, cause k) is the probability that a subject fails from cause k by time t in the world as it is. The incidences of all causes and the overall survival add to 1.

The procedures take an integer cause per subject: 0 = censored, any other value = the cause of failure. The examples use R's `mgus2`: 1384 patients with monoclonal gammopathy of undetermined significance (MGUS), followed for progression to a plasma cell malignancy (PCM, cause 1) or death without progression (cause 2), times in months.

### Cumulative incidence and Gray's test

`cumulative_incidence(time, cause, options)` estimates F_k(t) for every cause, per group with `options.group`, as R's `cmprsk::cuminc`. The estimate is the Aalen-Johansen estimator; its variance is cmprsk's. With several groups it runs Gray's test of equal incidence curves per cause: χ² with groups − 1 df, stratified with `options.strata`, weighted by (1 − F(t−))^ρ with `options.rho`. Free the result with `cif_destroy`.

```odin
ci, _ := st.cumulative_incidence(months, cause, {group = sex})   // sex: 0 = female, 1 = male
defer st.cif_destroy(&ci)
for &c in ci.curves {
    f10, v10 := st.cif_at(&c, 120)
    f20, v20 := st.cif_at(&c, 240)
    fmt.printf("cause %d, %s: F(120) = %.4f (se %.4f), F(240) = %.4f (se %.4f)\n", c.cause,
               "male" if c.group == 1 else "female", f10, math.sqrt(v10), f20, math.sqrt(v20))
}
for t in ci.tests {fmt.printf("Gray's test, cause %d: chi2 = %.4f, p = %.4g\n", t.cause, t.statistic, t.p_value)}
```

```
cause 1, female: F(120) = 0.0739 (se 0.0108), F(240) = 0.1049 (se 0.0143)
cause 1, male: F(120) = 0.0553 (se 0.0087), F(240) = 0.0957 (se 0.0136)
cause 2, female: F(120) = 0.4805 (se 0.0208), F(240) = 0.6953 (se 0.0238)
cause 2, male: F(120) = 0.5752 (se 0.0190), F(240) = 0.7481 (se 0.0208)
Gray's test, cause 1: chi2 = 1.1945, p = 0.2744
Gray's test, cause 2: chi2 = 11.6513, p = 0.0006416
```

About 10% of the patients progress within 20 years, while 70% die first. Men die without progression more often (p = 0.0006); the difference in progression is not significant.

`Cif_Result` holds `causes`, `groups` (labels in increasing order), `curves` (by cause, then group) and `tests` (one per cause; nil with one group). A `Cif_Curve` holds the `group`, the `cause`, the `time`s of that cause in the group with the `estimate` and `variance` after each, `n`, `events` and `last_time`, the group's largest time. `cif_at(&curve, t)` returns the estimate and variance at t: 0 before the first time, NaN after `last_time`.

`cumulative_incidence_from_df(&df, time, cause, group = "", strata = "", rho = 0)` takes DataFrame columns. The cause column is Int or Float with whole-number codes; group and strata are Int, Bool or String columns, numbered in sorted order. It returns the group labels as a second value.

### Fine-Gray regression

`fine_gray(time, cause, x, names, options)` fits the proportional subdistribution hazards model of Fine and Gray, as R's `cmprsk::crr`. It models the cumulative incidence of one cause directly: F(t | x) = 1 − exp(−H₀(t) exp(xᵀβ)). exp(β) is the subdistribution hazard ratio. It acts on the incidence the way a hazard ratio acts on survival, combining the effect on the cause with the effect on the competing causes.

The fit is a weighted Cox model. Subjects that failed from a competing cause stay in the risk sets after their failure, with weight G(t−)/G(T−), where G is the Kaplan-Meier estimate of the censoring distribution. Ties are handled by Breslow's method. The standard errors are cmprsk's sandwich, which includes the variation from estimating G. Free the result with `fine_gray_destroy`.

```odin
fg, _ := st.fine_gray(months, cause, {age, male}, {"age", "male"}, {cause = 1})   // progression
defer st.fine_gray_destroy(&fg)
for nm, j in fg.names {
    fmt.printf("%-5s coef %8.5f  sHR %.4f  se %.5f  p %.4g  [%.4f, %.4f]\n", nm, fg.params[j], fg.hazard_ratios[j],
               fg.std_errors[j], fg.p_values[j], fg.ci_low[j], fg.ci_high[j])
}
fmt.printf("F(240 | age 70, male) = %.4f\n", st.fine_gray_cif(&fg, {70, 1}, 240))
```

```
age   coef -0.01734  sHR 0.9828  se 0.00574  p 0.00251  [-0.0286, -0.0061]
male  coef -0.26004  sHR 0.7710  se 0.18568  p 0.1614  [-0.6240, 0.1039]
F(240 | age 70, male) = 0.0869
```

Older patients have a lower incidence of progression (subdistribution hazard ratio 0.98 per year). Age does not protect against PCM: older patients die without progression sooner, so fewer of them live to progress. The same model for death without progression (cause 2) gives a ratio of 1.06 per year of age and 1.45 for men.

`Fine_Gray_Options` is all zeros by default:

| Field | Meaning |
|---|---|
| `cause` | the cause of interest; 0 means 1. Every other nonzero code is a competing cause |
| `confidence` | level of the intervals; 0 means 0.95 |
| `max_iter` | Newton iterations; 0 means 50 |

`Fine_Gray_Result` holds:

| Field | Content |
|---|---|
| `names`, `params`, `hazard_ratios`, `std_errors`, `statistics`, `p_values`, `ci_low`, `ci_high` | per covariate, from the sandwich covariance `cov` |
| `model_std_errors` | from the inverse information alone (cmprsk's `invinf`) |
| `log_likelihood`, `null_log_likelihood` | the log pseudo partial likelihood at β̂ and at β = 0 |
| `wald_test` | β′ cov⁻¹ β, χ² with p df |
| `baseline_time`, `baseline_cumhaz` | the cumulative subdistribution hazard H₀ at x = 0, at the times of the cause |
| `n`, `events`, `competing`, `cause`, `iterations`, `converged` | |

`fine_gray_cif(&res, x, t)` returns F(t | x) for one subject (R's `predict.crr`). `fine_gray_from_df(&df, time, cause, covariates, options)` takes DataFrame columns, with String covariates as indicator columns as in `cox_ph_from_df`.

Conventions:
- **One censoring distribution** is estimated for all subjects; cmprsk's `cengroup` (separate censoring distributions per group) is not offered.
- **Time-dependent covariate functions** (cmprsk's `cov2` and `tf`) are not offered.
- **No competing events:** the model is the Cox model with Breslow's ties, and its sandwich is Cox's robust variance.
- **A covariate that separates** the failures of the cause from the others gives `converged = false` with NaN standard errors, as in `cox_ph`.

`ok = false` marks input that cannot be fitted: different lengths, non-finite values, no failure from the cause, collinear columns.

## 37. Smoothing: lowess, loess, splines and additive models

Smoothers estimate a curve or surface from noisy data without assuming its form. This section covers five tools, each a port of the R function it is named after:

| Tool | Use it for | R |
|---|---|---|
| `lowess` | a quick robust curve through a scatterplot | `lowess` |
| `loess` | local regression on 1 to 4 predictors, with standard errors and tests | `loess` |
| `bs_basis`, `ns_basis`, `spline_design` | spline columns for `glm`, `cox_ph` and the other regressions | `splines::bs`, `ns`, `splineDesign` |
| `smooth_spline` | a smoothing spline with its smoothness chosen by cross-validation or degrees of freedom | `smooth.spline` |
| `gam` | an additive model: smooth and linear terms, any GLM family | the `gam` package |

```odin
lw, _ := st.lowess(x, y)                                     // robust scatterplot smoother
lo, _ := st.loess(y, {x1, x2}, {"x1", "x2"}, {span = 0.5})   // local regression surface
basis, cols, _ := st.ns_basis(age, {df = 4})                 // spline columns for glm
ss, _ := st.smooth_spline(x, y)                              // smoothness by GCV
g, _ := st.gam(y, {age, dose}, {"age", "dose"}, {4, 0}, .Binomial)  // s(age, 4) + dose
```

### lowess

`lowess(x, y, f, iterations, delta)` is Cleveland's (1979) locally weighted linear regression, as R's `lowess`. Each fitted value comes from a weighted straight-line fit to the fraction `f` of the points nearest to it (2/3 by default). `iterations` robustness steps (3 by default) then downweight points with large residuals. Points closer than `delta` to the last fitted point are interpolated (by default 1% of the range of x). The result holds the x values in increasing order, the smooth at each of them, and the order in which they appeared in the input.

```odin
speed := []f64{4, 4, 7, 7, 8, 9, 10, 10, 10, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 16, 16, 17, 17, 17, 18, 18, 18, 18, 19, 19, 19, 20, 20, 20, 20, 20, 22, 23, 24, 24, 24, 24, 25}
dist := []f64{2, 10, 4, 22, 16, 10, 18, 26, 34, 17, 28, 14, 20, 24, 28, 26, 34, 34, 46, 26, 36, 60, 80, 20, 26, 54, 32, 40, 32, 40, 50, 42, 56, 76, 84, 36, 46, 68, 32, 48, 52, 56, 64, 66, 54, 70, 92, 93, 120, 85}
lw, _ := st.lowess(speed, dist)
defer st.lowess_destroy(&lw)
for i in 0 ..< 5 {fmt.printf("%.0f -> %.4f   ", lw.x[i], lw.fitted[i])}
```

```
4 -> 4.9655   4 -> 4.9655   7 -> 13.1245   7 -> 13.1245   8 -> 15.8586
```

These are R's cars data: the speeds of 50 cars in mph and the distances they needed to stop, in feet. The examples below use them again.

### loess

`loess(y, x, names, options)` fits a local regression of y on 1 to 4 predictors, as R's `loess`. Around each point it fits a weighted polynomial (linear or quadratic) to the fraction `span` of the data nearest to it. R's implementation is the netlib code of Cleveland, Grosse and Shyu, and wotan ports it:
- **The surface:** by default the local fits are made only at the vertices of a k-d tree and blended between them (surface `Interpolate`), which is fast for large n. Surface `Direct` makes a local fit at every point.
- **The statistics:** the equivalent number of parameters, the residual standard error and the degrees of freedom for tests come from Cleveland's approximations (statistics `Approximate`, the default) or from the full n × n operator (`Exact`, O(n³)).

| `Loess_Options` field | Meaning (R's argument) | Default |
|---|---|---|
| `span` | fraction of the points in each neighbourhood; above 1 the neighbourhood is all points, with distances stretched | 0.75 |
| `enp_target` | with `span` = 0: the span that gives about this many equivalent parameters | |
| `degree` | `.Quadratic`, `.Linear` or `.Constant` | `.Quadratic` |
| `family` | `.Gaussian` (least squares) or `.Symmetric` (robustness iterations with Tukey's biweight) | `.Gaussian` |
| `surface`, `statistics`, `trace_hat` | as above; `trace_hat = .Approximate` estimates the trace from the span (large n) | `.Interpolate`, `.Approximate`, `.Exact` |
| `cell` | a k-d tree cell holds at most n · span · cell points | 0.2 |
| `iterations` | number of fits with family `.Symmetric` | 4 |
| `weights` | prior weights | all 1 |
| `parametric`, `drop_square` | per predictor: globally polynomial ("conditionally parametric"); no square term | none |
| `no_normalize` | with 2 or more predictors, R scales each by a 10% trimmed standard deviation; this turns that off | |

`loess_predict(&res, x, se, level)` evaluates the surface at new points. With `se`, it also gives standard errors and pointwise intervals from the t distribution with the residual degrees of freedom. With surface `Interpolate`, points outside the range of the data give NaN, as in R. `loess_anova(&a, &b)` compares two fits of the same response with R's approximate F test. `loess_smooth(x, y)` is R's `loess.smooth`: the smooth at 50 equally spaced points, with R's settings for it (span 2/3, degree 1, family symmetric).

The example is the gas data of Cleveland, Grosse and Shyu: the NOx emissions of an engine against its equivalence ratio E. The numbers below match the published output of their netlib test programs:

```odin
E := []f64{0.831, 1.045, 1.021, 0.970, 0.825, 0.891, 0.71, 0.801, 1.074, 1.148, 1.000, 0.928, 0.767, 0.701, 0.807, 0.902, 0.997, 1.224, 1.089, 0.973, 0.980, 0.665}
NOx := []f64{4.818, 2.849, 3.275, 4.691, 4.255, 5.064, 2.118, 4.602, 2.286, 0.970, 3.965, 5.344, 3.834, 1.990, 5.199, 5.283, 3.752, 0.537, 1.640, 5.055, 4.937, 1.561}
gas, _ := st.loess(NOx, {E}, {"E"}, {span = 2.0 / 3.0})
defer st.loess_destroy(&gas)
fmt.print(st.loess_summary(&gas, context.temp_allocator))
p, _ := st.loess_predict(&gas, {{0.665, 0.949, 1.224}}, se = true, level = 0.99)
defer st.loess_prediction_destroy(&p)
for i in 0 ..< 3 {fmt.printf("fit %.6f  se %.6f  99%% [%.6f, %.6f]\n", p.fit[i], p.se[i], p.ci_low[i], p.ci_high[i])}
null, _ := st.loess(NOx, {E}, {"E"}, {span = 1})
defer st.loess_destroy(&null)
a, _ := st.loess_anova(&null, &gas)
fmt.printf("F = %.4f on %.4f and %.3f df, p = %.6g\n", a.statistic, a.df, a.df2, a.p_value)
```

```
Number of Observations: 22
Equivalent Number of Parameters: 5.52
Residual Standard Error: 0.3404
Trace of smoother matrix: 6.09  (exact)

Control settings:
  span     :  0.6666666666666666
  degree   :  2
  family   :  gaussian
  surface  :  interpolate    cell = 0.2
  normalize:  true
fit 1.196414  se 0.269436  99% [0.407208, 1.985621]
fit 5.068747  se 0.140456  99% [4.657338, 5.480156]
fit 0.523682  se 0.323773  99% [-0.424684, 1.472049]
F = 10.1397 on 2.5531 and 15.663 df, p = 0.000860102
```

The smaller span fits the data significantly better than span 1 (p = 0.0009): the curve rises and falls more sharply than a wide neighbourhood can follow.

The result also holds the fitted values, residuals and robustness weights, `one_delta` and `two_delta` (the traces from which the degrees of freedom come), and the number of local fits that needed a pseudoinverse. `loess_from_df` takes the columns of a DataFrame.

### Regression splines: bs, ns and spline_design

A regression spline turns one predictor into several columns, so that an ordinary regression fits a smooth curve in it. Unlike the smoothers above, the result is a model with coefficients, standard errors and tests, and any regression in the package can use it.
- **`bs_basis(x, options)`:** B-splines of a given degree (cubic by default), as R's `bs`.
- **`ns_basis(x, options)`:** natural cubic splines, as R's `ns`: linear beyond the boundary knots, so they behave better at the ends of the data.

`Spline_Options` takes `df` (the number of columns; the interior knots are then put at quantiles of x, as R does), or `knots` (interior knots given directly). It also takes `degree` (bs only), `intercept` (keep the first basis column, which you don't want next to a model intercept), and `boundary` (the two boundary knots; by default the range of x). Each procedure returns the basis, which holds the knots, and the columns. `spline_basis_predict` evaluates the same basis at new x. That is what you need for predictions, because the new columns must use the knots of the fit. `spline_basis_names` names the columns.

```odin
basis, cols, _ := st.ns_basis(speed, {df = 3})
defer st.spline_basis_destroy(&basis)
defer st.spline_design_destroy(cols)
names := st.spline_basis_names(&basis, "ns", context.temp_allocator)
fit, _ := st.glm(dist, cols, names, .Gaussian)
defer st.glm_destroy(&fit)
fmt.printf("interior knots %v, boundary %v\n", basis.knots, basis.boundary)
for nm, j in fit.names {fmt.printf("%-10s %9.4f\n", nm, fit.params[j])}
nd, _ := st.spline_basis_predict(&basis, {5, 15, 30})
defer st.spline_design_destroy(nd)
pred, _ := st.glm_predict(&fit, nd)
defer delete(pred)
fmt.printf("predicted stopping distance at 5, 15, 30 mph: %.3f %.3f %.3f\n", pred[0], pred[1], pred[2])
```

```
interior knots [13, 18], boundary [4, 25]
Intercept     2.5937
ns1          35.9592
ns2          96.4442
ns3          72.9860
predicted stopping distance at 5, 15, 30 mph: 6.228 38.608 125.102
```

At 30 mph, beyond the fastest car in the data, the natural spline continues in a straight line.

Beyond the boundary knots, `ns` is linear and `bs` uses R's Taylor expansion at a point a quarter of the way inside the boundary. In the fit itself this happens only when `boundary` is given and some x lies outside it, as in R. The order of a basis (degree + 1) is at most 32. `spline_design(knots, x, ord, derivs, outer_ok)` is R's `splineDesign`: the B-spline basis of any order on a knot sequence you give, or its derivatives.

### Smoothing splines

`smooth_spline(x, y, options)` fits R's `smooth.spline`: the cubic spline s that minimises

  Σ wᵢ (yᵢ − s(xᵢ))² + λ ∫ s″(t)² dt

with x scaled to [0, 1]. Large λ gives a straight line; λ near 0 gives a curve through every point. The smoothness can be set in four ways:
- **chosen by generalized cross-validation:** the default;
- **chosen by leave-one-out cross-validation:** `criterion = .CV`;
- **a target number of degrees of freedom:** `df`. The degrees of freedom are the trace of the smoother, from 2 for a line to the number of distinct x values;
- **given directly:** `spar` (R's scale, λ = r · 256^(3·spar − 1), where r is the ratio of the traces of XᵀWX and the penalty matrix) or `lambda`.

The search for spar is R's: Brent's method over [−1.5, 1.5] (`spar_range`), with R's tolerances.

As in R:
- **Knots:** with fewer than 50 distinct x values there is a knot at each. With more, a number of knots that grows slowly with n is placed at evenly spaced positions among the sorted distinct values (`smooth_spline_nknots`). `all_knots` puts a knot at every distinct value; `nknots` sets the number, at least 4 (2 when `lambda` is given).
- **Merged x values:** x values closer than `tol` (by default 10⁻⁶ times the interquartile range) are merged into one point, with their weights summed and their mean response.

```odin
ss, _ := st.smooth_spline(speed, dist)   // GCV
defer st.smooth_spline_destroy(&ss)
fmt.printf("spar %.7f  lambda %.7f  (%d iterations)\n", ss.spar, ss.lambda, ss.iterations)
fmt.printf("df %.6f  penalised RSS %.3f  GCV %.4f\n", ss.df, ss.pen_crit, ss.cv_crit)
s10, _ := st.smooth_spline(speed, dist, {df = 10})
defer st.smooth_spline_destroy(&s10)
v, _ := st.smooth_spline_predict(&s10, {12, 21, 30})
d1, _ := st.smooth_spline_predict(&s10, {12, 21, 30}, deriv = 1)
defer delete(v)
defer delete(d1)
fmt.printf("df 10: spar %.4f; at 12, 21, 30 mph: %.3f %.3f %.3f; slopes %.3f %.3f %.3f\n", s10.spar, v[0], v[1], v[2], d1[0], d1[1], d1[2])
```

```
spar 0.7801305  lambda 0.1112206  (11 iterations)
df 2.635278  penalised RSS 4187.776  GCV 244.1044
df 10: spar 0.3541; at 12, 21, 30 mph: 25.727 54.198 124.027; slopes 6.841 5.278 5.800
```

These are the numbers R prints for `smooth.spline(speed, dist)`. GCV prefers a nearly straight curve (2.6 degrees of freedom).

The result holds:
- **per distinct x:** the smooth (`y`), the summed weights (`w`), the mean response (`yin`) and the leverages (`lev`);
- **per input point:** `fitted` and `residuals`;
- **the smoothing parameter:** `spar`, `lambda`, `df`;
- **the criteria:** `crit` is the one the search minimised (for a df target it is 3 + (target − df)², as in R), `cv_crit` the GCV or CV score and `pen_crit` the weighted residual sum of squares;
- **the spline itself:** `knots` and `coef`.

`smooth_spline_predict(&res, x, deriv)` evaluates the spline or its first three derivatives. Beyond the data it is linear for `deriv` 0, the end slope for `deriv` 1 and 0 for higher derivatives, as in R.

Some behaviour follows R and is worth knowing:
- **The returned fit is the last one evaluated by the search.** It is within the search tolerance of the reported spar.
- **A large spar can fail to factor.** When the search or a given spar of 0.5 or more reaches a λ so large that the penalised system cannot be factored, R falls back to the mean (df = 1) with a warning. wotan does the same and sets `flat`. A given λ that fails, or a small spar that fails, returns `ok = false`.
- **The spar range may need widening.** With `all_knots` on 20,000 or more points, the default spar range cannot reach a small df, and R and wotan both stop at the end of the range; widen `spar_range`.

### Generalized additive models

`gam(y, x, names, df, family, options)` fits an additive model, as R's `gam` package by Hastie:

  g(E[y]) = β₀ + Σ fⱼ(xⱼ)

with each fⱼ either linear (`df[j] = 0`) or a smoothing spline with `df[j]` degrees of freedom (R's `s(x, df)`). The fit is R's: backfitting of the smooths inside the local scoring (IRLS) iterations of a GLM. The families are those of `glm` except the negative binomial, with any link (`options.link`); options also take prior weights (trials for the binomial), an offset and the iteration controls.

A smooth term includes its linear part: the coefficient of x in `coefficients` is the linear trend, and `smooth[j]` is the nonlinear part with mean 0 and no linear trend. Its degrees of freedom split into 1 for the linear part and `nl_df[j]` (about df − 1) for the rest.

The example is R's kyphosis data: whether a spinal deformity was present after surgery in 81 children, against their age in months and the number of vertebrae involved:

```odin
kyphosis := []f64{0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}
age := []f64{71, 158, 128, 2, 1, 1, 61, 37, 113, 59, 82, 148, 18, 1, 168, 1, 78, 175, 80, 27, 22, 105, 96, 131, 15, 9, 8, 100, 4, 151, 31, 125, 130, 112, 140, 93, 1, 52, 20, 91, 73, 35, 143, 61, 97, 139, 136, 131, 121, 177, 68, 9, 139, 2, 140, 72, 2, 120, 51, 102, 130, 114, 81, 118, 118, 17, 195, 159, 18, 15, 158, 127, 87, 206, 11, 178, 157, 26, 120, 42, 36}
number := []f64{3, 3, 4, 5, 4, 2, 2, 3, 2, 6, 5, 3, 5, 4, 3, 3, 6, 5, 5, 4, 2, 6, 3, 2, 7, 5, 3, 3, 3, 2, 3, 2, 5, 3, 5, 3, 3, 5, 6, 5, 5, 3, 9, 4, 3, 3, 4, 5, 3, 2, 5, 2, 10, 2, 4, 5, 3, 5, 7, 3, 4, 7, 4, 3, 4, 4, 2, 4, 4, 5, 5, 4, 4, 4, 3, 4, 3, 7, 2, 7, 4}
fit, _ := st.gam(kyphosis, {age, number}, {"age", "number"}, {4, 0}, .Binomial)
defer st.gam_destroy(&fit)
fmt.print(st.gam_summary(&fit, context.temp_allocator))
p, _ := st.gam_predict(&fit, {{12, 100, 200}, {4, 4, 4}}, response = true)
defer delete(p)
fmt.printf("P(kyphosis) at 12, 100, 200 months with 4 vertebrae: %.4f %.4f %.4f\n", p[0], p[1], p[2])
```

```
Generalized additive model: binomial family
(Dispersion Parameter for binomial family taken to be 1)
    Null Deviance: 83.2345 on 80 degrees of freedom
Residual Deviance: 63.1073 on 75 degrees of freedom
AIC: 75.1072
Number of Local Scoring Iterations: 9

Anova for Parametric Effects
                       Df       Sum Sq      Mean Sq    F value       Pr(>F)
age                     1     0.381786     0.381786     0.4459       0.5063
number                  1       7.4412       7.4412     8.6914      0.00426
Residuals              75      64.2116     0.856154

Anova for Nonparametric Effects
                  Npar Df Npar Chisq       P(Chi)
age               2.99998     5.8993       0.1166
P(kyphosis) at 12, 100, 200 months with 4 vertebrae: 0.0365 0.3658 0.0101
```

The risk rises with age up to about 100 months and falls again. A linear term in age cannot show that, and indeed its linear part alone is not significant (p = 0.51).

The two tables are those of R's `summary`, also available as values from `gam_anova`:
- **Parametric effects:** sequential sums of squares of the working linear fit.
- **Nonparametric effects:** a test of each smooth's nonlinear part. The statistic is chi-squared for the binomial and Poisson, and F with the estimated dispersion otherwise. R prints a p-value below 1e-16 as 0, because it computes 1 − F(x); wotan computes the upper tail directly.

Predictions:
- **`gam_predict(&fit, x, response)`:** the additive predictor, or the mean with `response`, at new points.
- **`gam_predict_terms`:** R's `predict(type = "terms")`, each predictor's contribution. Linear parts are centred at the predictor's mean when the model has an intercept.

As in R, a smooth at new x is the smoothing spline refitted to its partial residuals and evaluated there, linear beyond the data. Offsets are not added to predictions. `gam_from_df` takes DataFrame columns; a String predictor enters as indicator columns and cannot be smoothed.

Some behaviour follows the gam package:
- **Rounding:** smoothed predictors are rounded to 6 significant digits before fitting.
- **Degrees of freedom:** the df of each smooth is matched in the first backfitting sweep of every local scoring step, and later sweeps keep that smoothing parameter.
- **Aliased columns:** a linear column that is a combination of the others is left out (its coefficient is NaN; the package stores 0).

## 38. Regression diagnostics, nonlinear least squares and model selection

This section covers what comes after fitting a regression: checking which observations drive it and whether predictors are collinear, fitting models that are nonlinear in their parameters, and choosing among models.

| Tool | Use it for | R |
|---|---|---|
| `glm_residuals`, `glm_influence` | residuals of every kind, leverages, Cook's distance, DFFITS, DFBETAS, flags for influential points | `residuals.glm`, `influence.measures` |
| `vif`, `glm_vif` | variance inflation factors (generalized for factors) | car's `vif` |
| `nls` | nonlinear least squares with standard errors and profile confidence intervals | `nls`, `confint.nls` |
| `glm_drop1`, `glm_add1`, `glm_step` | single-term deletions and additions, stepwise selection by AIC or BIC | `drop1`, `add1`, `step` |
| `information_criteria`, `akaike_weights` | AIC, AICc, BIC, HQIC and Akaike weights for any model | `AIC`, `BIC` |

A `Glm_Result` keeps its data (`fit.data`: the design matrix, the response, the prior weights, the offset and the options), so these procedures need nothing but the fit. A linear model is a Gaussian GLM with the identity link.

### Residuals and influence

`glm_residuals(&fit, kind)` returns `.Deviance` (the default, as R), `.Pearson`, `.Working` or `.Response` residuals.

`glm_influence(&fit)` computes R's influence measures from the QR factorization of √W X at the solution, W the working weights. For a linear model they are the exact leave-one-out quantities; for other GLMs the usual one-step approximations (Pregibon 1981, Williams 1987).

| `Glm_Influence` field | Meaning |
|---|---|
| `hat` | leverages: the diagonal of the hat matrix |
| `std_pearson`, `std_deviance` | residual / (σ √(1 - h)), σ² the dispersion (R's `rstandard`) |
| `student` | studentized residuals (R's `rstudent`): the Pearson residual over σ without the observation |
| `predictive` | residual / (1 - h); for a linear model the leave-one-out prediction error, whose squares sum to PRESS |
| `sigma` | σ without observation i |
| `cooks_distance`, `dffits`, `covratio` | Cook's distance, DFFITS and the covariance ratio |
| `dfbeta`, `dfbetas` | n × p, row-major: the change of each coefficient when observation i is left out, raw and scaled by its standard error |
| `flags` | which of R's rules of thumb the observation breaks: \|DFBETAS\| > 1, \|DFFITS\| > 3 √(p/(n - p)), \|1 - covratio\| > 3p/(n - p), Cook's distance beyond the median of F(p, n - p), leverage > 3p/n |

R's development version changed two conventions for GLMs: σ is the square root of the dispersion, and `rstandard` defaults to Pearson residuals. wotan follows it and returns both kinds. A measure that divides by 1 - h = 0 is NaN.

Huber's data from R's documentation: five points on a line and one far to the right.

```odin
xh := []f64{-4, -3, -2, -1, 0, 10}
yh := []f64{2.48, 0.73, -0.04, -1.44, -1.32, 0}
fit, _ := st.glm(yh, {xh}, {"xh"}, .Gaussian)
defer st.glm_destroy(&fit)
infl, _ := st.glm_influence(&fit)
defer st.glm_influence_destroy(&infl)
fmt.println("  x     hat  rstudent  cooks.d   dffits  flags")
for i in 0 ..< 6 {
	fmt.printf("%3.0f  %6.4f  %8.4f  %7.4f  %7.4f  %v\n", xh[i], infl.hat[i], infl.student[i], infl.cooks_distance[i], infl.dffits[i], infl.flags[i])
}
```

```
  x     hat  rstudent  cooks.d   dffits  flags
 -4  0.2897    2.2964   0.5200   1.4667  bit_set[Influence_Flag]{Dfbetas}
 -3  0.2359    0.2699   0.0146   0.1500  bit_set[Influence_Flag]{}
 -2  0.1974   -0.1700   0.0047  -0.0843  bit_set[Influence_Flag]{}
 -1  0.1744   -1.1842   0.1345  -0.5442  bit_set[Influence_Flag]{}
  0  0.1667   -0.9751   0.0963  -0.4361  bit_set[Influence_Flag]{}
 10  0.9359    5.3170  26.3986  20.3160  bit_set[Influence_Flag]{Dfbetas, Dffits, Cooks}
```

The point at x = 10 has almost all the leverage (0.94) and pulls the line towards itself. For a binomial model, Irwin's data of Williams (1987), the mice responding to five doses:

```odin
irwin, _ := st.glm({0, 2, 14, 19, 30}, {{1, 2, 3, 4, 5}}, {"dose"}, .Binomial, {trials = {40, 40, 40, 40, 40}})
defer st.glm_destroy(&irwin)
ii, _ := st.glm_influence(&irwin)
defer st.glm_influence_destroy(&ii)
fmt.printf("Irwin Cook's distances: %.3g\n", ii.cooks_distance)
```

```
Irwin Cook's distances: [0.252, 0.261, 1.29, 0.0845, 0.364]
```

These are the values R prints in its example (the C_i of Williams' Table 3).

### Variance inflation factors

`vif(columns)` gives 1 / (1 - R²_j) for each column, R²_j from the regression of column j on the others with a constant. Values above 5 or 10 are the usual warning signs of collinearity. `glm_vif(&fit)` is car's generalized VIF (Fox and Monette 1992) from the correlations of the coefficients. It treats the indicator columns `g[T.a]`, `g[T.b]` of a String predictor as one term, and also reports GVIF^(1/(2 df)), which is comparable across terms with different df. For terms of one column it equals `vif`.

### Nonlinear least squares

`nls(y, model, start, names, user_data, options)` fits a model that is nonlinear in its parameters by minimizing Σ w (y - f(θ))², as R's `nls` and scipy's `curve_fit`. The model is a procedure that fills the fitted values for the parameters θ; `user_data` passes it the predictors.

The fit runs MINPACK's trust-region Levenberg-Marquardt (`optimize.least_squares` with `.Trust_Region`) from the start values, then Gauss-Newton steps on the QR factorization of √W J until Bates and Watts' relative offset (the convergence criterion R reports) stops falling. `converged` is true when the offset is at most 1e-6. R stops at 1e-5; wotan continues to the rounding limit, typically 1e-12, so the estimates and standard errors are correct to about 11 digits. Without an analytic Jacobian (`options.jacobian`), central differences refined by Richardson extrapolation give about 11 digits (R uses forward differences, about 7). `options` also takes prior weights, bounds per parameter (a parameter held at a bound is left out of the Gauss-Newton steps) and the confidence level.

| `Nls_Result` field | Meaning |
|---|---|
| `params`, `std_errors`, `statistics`, `p_values` | estimates, standard errors from the linearization, t statistics and two-sided p-values on `df_resid` degrees of freedom (R's `summary.nls`) |
| `ci_low`, `ci_high`, `cov` | Wald intervals and the covariance σ² (Jᵀ W J)⁻¹ |
| `fitted`, `residuals`, `rss`, `sigma` | fitted values, y - fitted, the weighted residual sum of squares, the residual standard error |
| `log_likelihood`, `aic`, `bic` | as R's `logLik.nls`, with σ counted as a parameter |
| `convergence`, `iterations`, `converged` | the relative offset at the end, the iterations, and whether it fell below 1e-6 |

`nls_profile_intervals(&fit, level)` gives profile-t intervals (R's `confint.nls`). For each parameter the limits are where τ = sign(c - θ̂) √(S(c) - S(θ̂)) / σ, with the other parameters refitted, equals the t quantile. They follow the curvature of the model where Wald intervals cannot. wotan solves for the limits exactly; R interpolates a spline through a sampled profile, which differs in the fourth or fifth digit. `nls_profile_point(&fit, j, value)` returns τ and the refitted parameters at one value (a row of R's `profile.nls`). `nls_anova(&restricted, &full)` is the F test of nested fits (R's `anova.nls`). The model, its `user_data` and the data are kept in the result for profiling, so `user_data` must stay valid until then.

The Michaelis-Menten model for the treated samples of R's Puromycin data, the reaction rate against the substrate concentration:

```odin
Data :: struct {
	conc: []f64,
}
mm :: proc(b: []f64, f: []f64, data: rawptr) {
	d := (^Data)(data)
	for c, i in d.conc {f[i] = b[0] * c / (b[1] + c)} // Vm conc / (K + conc)
}
d := Data {
	conc = {0.02, 0.02, 0.06, 0.06, 0.11, 0.11, 0.22, 0.22, 0.56, 0.56, 1.1, 1.1},
}
rate := []f64{76, 47, 97, 107, 123, 139, 159, 152, 191, 201, 207, 200}
fit, _ := st.nls(rate, mm, {200, 0.1}, {"Vm", "K"}, &d)
defer st.nls_destroy(&fit)
fmt.print(st.nls_summary(&fit, context.temp_allocator))
lo, hi, _ := st.nls_profile_intervals(&fit)
defer delete(lo)
defer delete(hi)
for nm, j in fit.names {fmt.printf("%-3s Wald [%.4f, %.4f]  profile [%.4f, %.4f]\n", nm, fit.ci_low[j], fit.ci_high[j], lo[j], hi[j])}
```

```
Nonlinear least squares: 12 observations, 2 parameters

                   Estimate     Std. Error    t value   Pr(>|t|)
Vm                  212.684        6.94716     30.615  3.241e-11
K                 0.0641213     0.00828095      7.743  1.565e-05

Residual standard error: 10.9337 on 10 degrees of freedom
Log-likelihood -44.6355, AIC 95.271, BIC 96.7257
Iterations: 26, achieved convergence tolerance: 7.34e-14
Vm  Wald [197.2045, 228.1630]  profile [197.3019, 229.2891]
K   Wald [0.0457, 0.0826]  profile [0.0469, 0.0862]
```

The profile intervals are skewed to the right: the data constrain large values of K less than small ones.

A start far from the solution can leave the fit on a plateau where the model stops depending on a parameter. `converged` is then false, as for NIST's BoxBOD from its first start values, where R's `nls` and MINPACK fail too. MGH10 from its first start, where R's `nls` fails, is solved.

### Model selection

`glm_extract_aic(&fit, k)` returns R's `extractAIC`: the number of coefficients and -2 log-likelihood + k · coefficients (+ 2 for an estimated dispersion). k = 2 gives AIC, k = ln n BIC. The log-likelihood is R's: for Gamma, inverse Gaussian and Gaussian models with a non-identity link it uses the dispersion deviance / n, where the fit's own `aic` uses the Pearson dispersion (as statsmodels). For the negative binomial it does not count α (MASS's `extractAIC.negbin`).

`glm_drop1(&fit, test, k)` refits the model without each term and `glm_add1(&fit, columns, names, test, k)` with each candidate term. They return a `Term_Table` with one row per term (the first, `<none>`, is the model itself): the change in coefficients, the deviance, the AIC and, with `test`, a likelihood-ratio (`.LRT`) or `.F` test with its p-value. As in R, the AIC of a refit is approximated from its deviance (n ln(deviance/n) for Gaussian models, deviance/dispersion otherwise) and anchored at the fit's AIC, and a negative binomial keeps its α.

Terms come from the column names: the indicator columns `g[T.a]`, `g[T.b]` of a String predictor of `glm_from_df` form the term `g`, and a column named `a:b` is the interaction of a and b (build it as the product of the columns). Selection respects marginality as R does: a term is not dropped while an interaction containing it is in the model, and an interaction is not added before its lower-order terms. A candidate whose columns are collinear with the model (an empty cell of an interaction, which `glm` refuses where R drops aliased columns) gets a row of NaN and is passed over.

`glm_step(&fit, columns, names, options)` is R's `step` (MASS's `stepAIC`). At each step it makes the deletion or addition with the lowest AIC, until none lowers it. The candidates for addition are the fit's own terms and the terms of `columns`. `Step_Options` sets the direction (by default both ways when candidates are given, else backward, as R), the penalty `k` (ln n for BIC), the terms to `keep` and the maximum number of steps. The result holds the selected fit and the path: each change with the change of residual df and deviance, and the AIC after it. Free it with `step_result_destroy`.

R's swiss data: fertility in 47 French-speaking provinces of Switzerland in 1888 against five socio-economic indicators:

```odin
fertility := []f64{80.2, 83.1, 92.5, 85.8, 76.9, 76.1, 83.8, 92.4, 82.4, 82.9, 87.1, 64.1, 66.9, 68.9, 61.7, 68.3, 71.7, 55.7, 54.3, 65.1, 65.5, 65, 56.6, 57.4, 72.5, 74.2, 72, 60.5, 58.3, 65.4, 75.5, 69.3, 77.3, 70.5, 79.4, 65, 92.2, 79.3, 70.4, 65.7, 72.7, 64.4, 77.6, 67.6, 35, 44.7, 42.8}
agriculture := []f64{17, 45.1, 39.7, 36.5, 43.5, 35.3, 70.2, 67.8, 53.3, 45.2, 64.5, 62, 67.5, 60.7, 69.3, 72.6, 34, 19.4, 15.2, 73, 59.8, 55.1, 50.9, 54.1, 71.2, 58.1, 63.5, 60.8, 26.8, 49.5, 85.9, 84.9, 89.7, 78.2, 64.9, 75.9, 84.6, 63.1, 38.4, 7.7, 16.7, 17.6, 37.6, 18.7, 1.2, 46.6, 27.7}
examination := []f64{15, 6, 5, 12, 17, 9, 16, 14, 12, 16, 14, 21, 14, 19, 22, 18, 17, 26, 31, 19, 22, 14, 22, 20, 12, 14, 6, 16, 25, 15, 3, 7, 5, 12, 7, 9, 3, 13, 26, 29, 22, 35, 15, 25, 37, 16, 22}
education := []f64{12, 9, 5, 7, 15, 7, 7, 8, 7, 13, 6, 12, 7, 12, 5, 2, 8, 28, 20, 9, 10, 3, 12, 6, 1, 8, 3, 10, 19, 8, 2, 6, 2, 6, 3, 9, 3, 13, 12, 11, 13, 32, 7, 7, 53, 29, 29}
catholic := []f64{9.96, 84.84, 93.4, 33.77, 5.16, 90.57, 92.85, 97.16, 97.67, 91.38, 98.61, 8.52, 2.27, 4.43, 2.82, 24.2, 3.3, 12.11, 2.15, 2.84, 5.23, 4.52, 15.14, 4.2, 2.4, 5.23, 2.56, 7.72, 18.46, 6.1, 99.71, 99.68, 100, 98.96, 98.22, 99.06, 99.46, 96.83, 5.62, 13.79, 11.22, 16.92, 4.97, 8.65, 42.34, 50.43, 58.33}
infant_mortality := []f64{22.2, 22.2, 20.2, 20.3, 20.6, 26.6, 23.6, 24.9, 21, 24.4, 24.5, 16.5, 19.1, 22.7, 18.7, 21.2, 20, 20.2, 10.8, 20, 18, 22.4, 16.7, 15.3, 21, 23.8, 18, 16.3, 20.9, 22.5, 15.1, 19.8, 18.3, 19.4, 20.2, 17.8, 16.3, 18.1, 20.3, 20.5, 18.9, 23, 20, 19.5, 18, 18.2, 19.3}
lm1, _ := st.glm(fertility, {agriculture, examination, education, catholic, infant_mortality}, {"Agriculture", "Examination", "Education", "Catholic", "Infant.Mortality"}, .Gaussian)
defer st.glm_destroy(&lm1)
t, _ := st.glm_drop1(&lm1, .F)
defer st.term_table_destroy(&t)
for r in t.rows {fmt.printf("%-17s %3.0f  %8.2f  %7.3f  %6.3f  %8.3g\n", r.term, r.df, r.deviance, r.aic, r.statistic, r.p_value)}
s, _ := st.glm_step(&lm1)
defer st.step_result_destroy(&s)
for e in s.path {fmt.printf("%-16s resid df %.0f  deviance %8.3f  AIC %.4f\n", e.change if e.change != "" else "(start)", e.residual_df, e.residual_deviance, e.aic)}
fmt.println("selected:", s.fit.names)
```

```
<none>            NaN   2105.04  326.072     NaN       NaN
Agriculture         1   2412.76  330.484   5.993    0.0187
Examination         1   2158.07  325.241   1.033     0.315
Education           1   3267.60  344.738  22.643  2.43e-05
Catholic            1   2552.75  333.135   8.720   0.00519
Infant.Mortality    1   2513.79  332.412   7.961   0.00734
(start)          resid df 41  deviance 2105.043  AIC 326.0716
- Examination    resid df 42  deviance 2158.069  AIC 325.2408
selected: ["Intercept", "Agriculture", "Education", "Catholic", "Infant.Mortality"]
```

The deviances, F values and p-values are those of R's `drop1(lm1, test = "F")`, and the step drops Examination as R's `step(lm1)` does. R prints the AIC of an `lm` fit on another scale, n ln(RSS/n) + 2p: 189.8606 for the selected model, which is the AIC above minus the constant n (ln 2π + 1) + 2. The selections are the same on both scales.

`information_criteria(llf, k, n)` returns AIC, AICc, BIC and HQIC for any log-likelihood with k parameters from n observations; the ARIMA, ARIMAX, SARIMA, GARCH and ADF fits of `analytics` compute theirs with it. `akaike_weights(criteria)` turns the criteria of competing models into weights exp(-Δ/2) / Σ exp(-Δ/2): for the full and the selected swiss model 0.398 and 0.602.

## 39. Inference on fitted models: predictions, robust covariances, hypotheses, power transformations

This section covers what you ask of a model once it is fitted: how certain its predictions are, standard errors that hold when its variance assumptions do not, tests and intervals for combinations of its coefficients, and a transformation of the response that makes a normal model fit.

| Tool | Use it for | R |
|---|---|---|
| `glm_prediction`, `nls_prediction` | standard errors and confidence or prediction intervals for new observations | `predict(se.fit = TRUE)`, `predict.lm(interval = )`, investr's `predFit` |
| `glm_set_robust_cov`, `nls_set_robust_cov` | heteroskedasticity-, autocorrelation- and cluster-robust (sandwich) covariances | sandwich's `vcovHC`, `NeweyWest`, `vcovCL` |
| `wald_test`, `glm_wald_test`, `nls_wald_test`, `glm_wald_terms` | joint Wald tests of linear hypotheses Lβ = c | car's `linearHypothesis`, `Anova(type = 3)` |
| `linear_contrasts`, `glm_contrasts` | linear combinations of coefficients with multiplicity-adjusted tests and intervals | multcomp's `glht` |
| `glm_marginal_means`, `glm_pairwise` | estimated marginal means of factor levels and their pairwise differences | emmeans' `emmeans`, `pairs` |
| `power_transform`, `power_fit` | Box-Cox and Yeo-Johnson transformations and the maximum-likelihood λ | MASS's `boxcox`, scipy's `boxcox`, `yeojohnson` |

Everything that takes a fit uses the covariance stored in it. Set a robust covariance first, and predictions, Wald tests, contrasts and marginal means all use it.

### Predictions

`glm_prediction(&fit, x, options)` returns a `Model_Prediction` for new rows x (one slice per predictor, as at fitting, without the intercept column). Free it with `model_prediction_destroy`.

| Field | Meaning |
|---|---|
| `fit`, `se_fit` | the predicted mean μ and its standard error \|dμ/dη\| · se of η (R's `predict(type = "response", se.fit = TRUE)`) |
| `linear`, `se_linear` | the linear predictor η and √(xᵀ V x) |
| `low`, `high` | the interval; nil without one |
| `df`, `residual_scale` | the t degrees of freedom of the interval (Inf for normal quantiles) and σ = √dispersion |

`Predict_Options` chooses the interval (`.None`, `.Confidence`, `.Prediction`) and its level, and takes the offsets of the new rows, their weights and a covariance to use instead of the fit's.
- **Confidence intervals** are η ± q · se, mapped through the inverse link, so they stay within the range of the mean: a probability interval lies inside [0, 1]. q is the t quantile on `df_resid` with `use_t`, else the normal one. When the interval of η crosses the edge of the link's domain (0 for the inverse, 1/√η and η² links), the interval of μ is what the link makes of it: ±Inf for the inverse link, for example.
- **Prediction intervals** cover a new observation: μ ± t √(se² + σ²/w), with the weight w of the new row (0 gives ±Inf). They exist for the Gaussian family with identity link, as R's `predict.lm`.

`nls_prediction(&fit, user_data, m, options)` does the same for `nls`. `user_data` describes the m new points the way the fit's `user_data` describes the data: the model procedure is called with it. The standard errors are the delta method's √(gᵀ V g), g the gradient of the prediction (from the fit's Jacobian procedure, else numerical differences), and the intervals use the t quantile on `df_resid`. R's `predict.nls` gives the values only; investr's `predFit` gives these intervals.

Irwin's dose-response data (section 38) and the Puromycin fit of section 38:

```odin
irwin, _ := st.glm({0, 2, 14, 19, 30}, {{1, 2, 3, 4, 5}}, {"dose"}, .Binomial, {trials = {40, 40, 40, 40, 40}})
defer st.glm_destroy(&irwin)
pr, _ := st.glm_prediction(&irwin, {{0.5, 3, 6}}, {interval = .Confidence})
defer st.model_prediction_destroy(&pr)
for d, i in ([]f64{0.5, 3, 6}) {
	fmt.printf("dose %.1f: p %.4f (se %.4f)  95%% [%.4f, %.4f]  logit %.3f (se %.3f)\n", d, pr.fit[i], pr.se_fit[i], pr.low[i], pr.high[i], pr.linear[i], pr.se_linear[i])
}
// the Puromycin fit: new concentrations through a new Data value
newd := Data{conc = {0.05, 0.5, 2}}
np, _ := st.nls_prediction(&fit, &newd, 3, {interval = .Prediction})
defer st.model_prediction_destroy(&np)
for c, i in newd.conc {
	fmt.printf("conc %.2f: rate %.2f (se %.2f)  95%% prediction [%.2f, %.2f]\n", c, np.fit[i], np.se_fit[i], np.low[i], np.high[i])
}
```

```
dose 0.5: p 0.0143 (se 0.0083)  95% [0.0046, 0.0440]  logit -4.233 (se 0.589)
dose 3.0: p 0.2332 (se 0.0398)  95% [0.1644, 0.3199]  logit -1.190 (se 0.222)
dose 6.0: p 0.9214 (se 0.0327)  95% [0.8287, 0.9660]  logit 2.462 (se 0.452)
conc 0.05: rate 93.18 (se 4.85)  95% prediction [66.54, 119.83]
conc 0.50: rate 188.51 (se 4.42)  95% prediction [162.24, 214.78]
conc 2.00: rate 206.08 (se 6.12)  95% prediction [178.16, 234.00]
```

The interval at dose 0.5 is not symmetric around 0.0143: it is symmetric on the logit scale.

### Robust covariances

`glm_set_robust_cov(&fit, options)` replaces the covariance of a fit by a sandwich and recomputes the standard errors, statistics, p-values and intervals. `glm_robust_cov(&fit, options)` returns the matrix (p x p, row-major) and leaves the fit as it is. With the bread B, the model-based covariance without its scale, and the score u_i = r_i x_i of each observation:

V = c · B (Σ u_i u_iᵀ) B

| `Cov_Type` | Meaning |
|---|---|
| `.Model` | the model-based covariance (sets a fit back) |
| `.HC0` | White's estimator, c = 1 |
| `.HC1` | c = n / (n - p) |
| `.HC2`, `.HC3` | r_i divided by √(1 - h_i) or 1 - h_i, h the leverages; HC3 is close to the jackknife and the safest choice in small samples |
| `.HAC` | Newey-West: adds Σ_j (1 - j/(L+1)) (Γ_j + Γ_jᵀ), Γ_j = Σ_t u_t u_{t-j}ᵀ, for observations in time order; `maxlags` L (nil: ⌊4 (n/100)^(2/9)⌋), `hac_correction` multiplies by n/(n - p) |
| `.Cluster` | sums the scores within each group of `groups`; `cluster_adjust` sets c |

`Cluster_Adjust` follows R and Stata. `.Full`, G/(G-1) · (n-1)/(n-p), is the factor of Stata's `regress`, R's `vcovCL` on `lm` and statsmodels. `.Groups`, G/(G-1), is that of R's `vcovCL` on `glm` and Stata's maximum-likelihood estimators. `.None` leaves it out. `.Default` means `.Full` for the Gaussian family with identity link and `.Groups` for other GLMs. After `.Cluster`, t statistics (with `use_t`) and intervals use G - 1 degrees of freedom, as statsmodels; `fit.cov_type` and `fit.clusters` record what is set.

For a GLM the bread is (Xᵀ W X)⁻¹ with the working weights, the scores x_i w_i (y_i - μ_i) / μ'_i and the leverages those of `glm_influence`; the dispersion cancels. This is R's sandwich package (its bread and estfun for `glm`). statsmodels differs in two places: its GLM `HC1` is HC0, and for non-canonical links it uses the observed instead of the expected information as bread. For `nls` the bread is (Jᵀ W J)⁻¹ and the scores w_i e_i J_i (`nls_set_robust_cov`, `nls_robust_cov`).

`sandwich_cov(bread, x, resid, hat, options)` is the computation itself, for other estimators: `analytics`' `ols_set_robust_cov` uses it.

Greene's public school expenditures (sandwich's PublicSchools data without Wisconsin, income in units of 10,000 dollars), a quadratic in income:

```odin
fit, _ := st.glm(expenditure, {inc, inc2}, {"Income", "Income2"}, .Gaussian, {use_t = true})
defer st.glm_destroy(&fit)
fmt.printf("classical se: %.4f\n", fit.std_errors)
st.glm_set_robust_cov(&fit, {type = .HC0})
fmt.printf("HC0 se:       %.4f\n", fit.std_errors)
st.glm_set_robust_cov(&fit, {type = .HC3})
fmt.printf("HC3 se:       %.4f  p %.4f\n", fit.std_errors, fit.p_values)
```

```
classical se: [327.2925, 828.9855, 519.0768]
HC0 se:       [460.8917, 1243.0430, 829.9927]
HC3 se:       [1095.0006, 2975.4114, 1995.2420]  p [0.4507, 0.5406, 0.4304]
```

These are Greene's Table 14.3. Alaska's expenditure dominates the fit; with HC3, which accounts for its leverage, none of the coefficients is significant.

### Linear hypotheses and contrasts

`wald_test(params, cov, L, c, df)` tests Lβ = c for any estimates with a covariance (L is q x p row-major, c nil for 0). With df = 0 the statistic W = (Lβ - c)ᵀ (L V Lᵀ)⁻¹ (Lβ - c) is chi-squared on q degrees of freedom; with df > 0 it is F = W / q on (q, df). Redundant rows of L count once (a generalized inverse). `glm_wald_test(&fit, L, c)` and `nls_wald_test` call it with the fit's estimates, covariance and degrees of freedom (F with `use_t`, chi-squared otherwise). `glm_wald_terms(&fit)` tests every term (the columns `g[T.a]`, `g[T.b]` together, as in section 38) and returns a `Term_Table`; this is statsmodels' `wald_test_terms` and car's `Anova(type = 3, test.statistic = "Wald")`.

`linear_contrasts(params, cov, L, c, df, names, options)` returns each row of Lβ - c with its standard error, statistic, p-value and interval in a `Contrast_Result` (free it with `contrast_result_destroy`); `glm_contrasts(&fit, L, c, names, options)` takes them from a fit. `Contrast_Options.adjust` controls the multiplicity:

| `Contrast_Adjust` | p-values | Intervals |
|---|---|---|
| `.Single_Step` (default) | P(max_j \|T_j\| >= \|t_i\|) under the joint multivariate t (or normal) distribution of the statistics: multcomp's default | simultaneous, from the quantile of max \|T_j\| |
| `.Tukey` | the studentized range for the k (k - 1) / 2 differences of k means: emmeans' default for pairs | simultaneous |
| `.Bonferroni`, `.Sidak` | `p_adjust` | at level 1 - α/q or (1 - α)^(1/q) |
| `.Holm`, `.Holm_Sidak`, `.Hochberg`, `.Hommel` | `p_adjust` | Bonferroni (Sidak for Holm-Sidak) |
| `.BH`, `.BY` | false discovery rate | unadjusted |
| `.None` | unadjusted | unadjusted |

The single-step probabilities come from `mvt_probability` (section 33): to about 1e-13 for normal statistics with up to three contrasts or one-factor correlations, otherwise by the lattice rule to `options.mvt.abs_tol` (1e-4 by default; multcomp uses 1e-3). With t statistics and several contrasts that costs up to a few seconds. Contrasts with correlation ±1 and singular sets (contrasts that are combinations of others) are allowed, as in multcomp. One-sided alternatives give one-sided intervals.

### Marginal means

`glm_marginal_means(&fit, factors, options)` estimates the mean response at each level of a factor (or each combination of levels of several factors), averaged over the other factors and with the covariates at their means: emmeans' estimated marginal means. The levels come from `glm_from_df`, which stores each String predictor's levels in `fit.data.factors`. For a fit from `glm` the factors are read from the column names `g[T.x]`, and `options.reference_label` names the reference level, which has no column.

Each column of the model is evaluated on the reference grid. An indicator `g[T.x]` is 1 at level x of a factor in the means; for another factor it is its weight, 1/L with `.Equal` weights (emmeans' default) or the level's share of the observations with `.Proportional`. A column named `a:b` is the product of its parts. A covariate takes its mean, or the value given in `options.at`. A covariate and its square entered as separate columns are both held at their means, as emmeans does. `Marginal_Means` holds the labels, the linear predictor with its standard error, the mean on the response scale with its delta-method standard error, the interval mapped through the inverse link, and the grid rows `L` (cells x p). Free it with `marginal_means_destroy`.

`glm_pairwise(&fit, &mm, options)` returns all differences "a - b" of the means on the linear-predictor scale, with the adjustment of `options` (`.Tukey` as emmeans' `pairs`, `.Single_Step` as multcomp). For log and logit links, exp of an estimate and of its interval is a ratio or an odds ratio of the means.

R's warpbreaks data, breaks per loom by wool (A, B) and tension (L, M, H), through `glm_from_df` (the String columns' levels sort alphabetically, so H is the reference here; the means do not depend on it):

```odin
fit, _ := st.glm_from_df(&df, "breaks", {"wool", "tension"}, .Gaussian, {use_t = true})
defer st.glm_destroy(&fit)
terms, _ := st.glm_wald_terms(&fit)
defer st.term_table_destroy(&terms)
for r in terms.rows {fmt.printf("%-9s df %.0f  F %7.3f  p %.4g\n", r.term, r.df, r.statistic, r.p_value)}
mm, _ := st.glm_marginal_means(&fit, {"tension"})
defer st.marginal_means_destroy(&mm)
for l, i in mm.labels {fmt.printf("tension %s: mean %.3f (se %.3f)  95%% [%.3f, %.3f]\n", l, mm.linear[i], mm.se_linear[i], mm.ci_low[i], mm.ci_high[i])}
pairs, _ := st.glm_pairwise(&fit, &mm, {adjust = .Tukey})
defer st.contrast_result_destroy(&pairs)
for nm, i in pairs.names {fmt.printf("%-6s %8.3f  se %.3f  t %6.3f  p %.4f  [%7.3f, %7.3f]\n", nm, pairs.estimate[i], pairs.std_error[i], pairs.statistic[i], pairs.p_value[i], pairs.ci_low[i], pairs.ci_high[i])}
// coefficients: Intercept, wool[T.B], tension[T.L], tension[T.M]
c, _ := st.glm_contrasts(&fit, {0, 0, 1, -0.5}, names = {"L - (M + H)/2"})
defer st.contrast_result_destroy(&c)
fmt.printf("%s: %.3f  se %.3f  p %.4f\n", c.names[0], c.estimate[0], c.std_error[0], c.p_value[0])
wt, _ := st.glm_wald_test(&fit, {0, 0, 1, 0, 0, 0, 0, 1})
fmt.printf("tension = 0: F %.3f on (%.0f, %.0f), p %.4g\n", wt.statistic, wt.df, wt.df2, wt.p_value)
```

```
Intercept df 1  F  60.316  p 3.828e-10
wool      df 1  F   3.339  p 0.07361
tension   df 2  F   7.537  p 0.001378
tension H: mean 21.667 (se 2.738)  95% [16.167, 27.166]
tension L: mean 36.389 (se 2.738)  95% [30.889, 41.889]
tension M: mean 26.389 (se 2.738)  95% [20.889, 31.889]
H - L   -14.722  se 3.872  t -3.802  p 0.0011  [-24.076,  -5.369]
H - M    -4.722  se 3.872  t -1.219  p 0.4474  [-14.076,   4.631]
L - M    10.000  se 3.872  t  2.582  p 0.0336  [  0.647,  19.353]
L - (M + H)/2: 12.361  se 3.354  p 0.0006
tension = 0: F 7.537 on (2, 50), p 0.001378
```

The pairs are R's `TukeyHSD(aov(breaks ~ wool + tension), "tension")`.

### Power transformations

`power_transform(x, λ, family)` applies the Box-Cox transformation (x > 0) or Yeo-Johnson's (any x):

- Box-Cox: (x^λ - 1) / λ, and log x at λ = 0;
- Yeo-Johnson: ((x + 1)^λ - 1) / λ for x >= 0 and -((1 - x)^(2-λ) - 1) / (2 - λ) for x < 0, with the logarithms at λ = 0 and λ = 2.

Both are computed with expm1 and log1p, so a λ near 0 (or 2) loses no digits. `power_transform_inverse` undoes them.

`power_log_likelihood(x, λ, family, design)` is the profile log-likelihood of λ, up to a constant: (λ - 1) Σ J(x_i) - n/2 ln(RSS(λ) / n), J the logarithm of the transformation's derivative and RSS the residual sum of squares of the transformed values. Without a design they are compared with their mean (scipy's `boxcox_llf` and `yeojohnson_llf`); with design columns, with the least-squares fit on an intercept and the columns (MASS's `boxcox` for a linear model, whose values are n/2 ln n higher). `power_fit(x, family, options)` returns the maximum-likelihood λ, the log-likelihood there and the profile interval where it stays within χ²₁(confidence)/2 of the maximum (±Inf when it never falls that far).

Box and Cox's (1964) poison data: survival times of animals under three poisons and four treatments. The additive model fits the reciprocal survival time, the rate of dying, much better than the time itself:

```odin
fit, _ := st.power_fit(time, .Box_Cox, {design = design}) // design: indicators of poisons 2, 3 and treatments B, C, D
fmt.printf("lambda %.4f  95%% [%.4f, %.4f]  log-likelihood %.4f\n", fit.lambda, fit.ci_low, fit.ci_high, fit.log_likelihood)
for l in ([]f64{1, 0, -1}) {fmt.printf("llf at %2.0f: %.4f\n", l, st.power_log_likelihood(time, l, .Box_Cox, design))}
```

```
lambda -0.7502  95% [-1.1380, -0.3561]  log-likelihood 120.0986
llf at  1: 91.7182
llf at  0: 113.5606
llf at -1: 119.2961
```

Box and Cox found λ = -0.75 and recommended λ = -1, inside the interval.

## 40. Multivariate statistics II: components, factors, discriminants, clusters and reliability

This section covers the methods that describe the structure of many variables at once: which directions carry the variance, which latent factors explain the correlations, how two sets of variables relate, which linear combinations separate groups, how observations cluster, and how reliably a set of items or raters measures one thing.

| Tool | Use it for | R |
|---|---|---|
| `pca`, `pca_from_cov`, `pca_predict` | principal components: standard deviations, loadings, scores, the variance summary | `prcomp`, `princomp` |
| `rotate_loadings` | varimax, quartimax, equamax and promax rotations of loadings | `varimax`, `promax` |
| `factanal` | maximum-likelihood factor analysis with the test of fit, RMSEA, TLI, CFI, BIC and factor scores | `factanal`; psych's `fa` for the indices |
| `parallel_analysis`, `map_test`, `factor_congruence` | how many factors to keep; whether two factor solutions agree | psych's `fa.parallel`, `VSS` (MAP), `factor.congruence` |
| `cancor` | canonical correlations, coefficients and sequential tests | `cancor` (tests as SAS's CANCORR) |
| `lda`, `lda_predict` | linear discriminant analysis and classification | MASS's `lda`, `predict.lda` |
| `distances`, `hclust`, `cutree`, `cophenetic` | hierarchical clustering | `dist`, `hclust`, `cutree`, `cophenetic` |
| `cronbach_alpha`, `mcdonald_omega`, `icc` | internal consistency of a scale, agreement of raters on a continuous scale | psych's `alpha`, `omega`, `ICC` |

Data come as rows: `x[i]` is observation i, every row the same length. Matrices that come back are flat and row-major, with their dimensions in the result. Every procedure has a `_from_df` variant (except the clustering ones) that reads numeric DataFrame columns and leaves out rows with a null or NaN, as R's `na.omit`.

The examples use the small data set of R's `?factanal` help page: 18 subjects answering 6 items, where items 1-2, 3-4 and 5-6 go together:

```odin
v := [][]f64 {
	{1, 1, 3, 3, 1, 1}, {1, 2, 3, 3, 1, 1}, {1, 1, 3, 4, 1, 1}, {1, 1, 3, 3, 1, 2}, {1, 1, 3, 3, 1, 1},
	{1, 1, 1, 1, 3, 3}, {1, 2, 1, 1, 3, 3}, {1, 1, 1, 2, 3, 3}, {1, 2, 1, 1, 3, 4}, {1, 1, 1, 1, 3, 3},
	{3, 3, 1, 1, 1, 1}, {3, 4, 1, 1, 1, 1}, {3, 3, 1, 2, 1, 1}, {3, 3, 1, 1, 1, 2}, {3, 3, 1, 1, 1, 1},
	{4, 4, 5, 5, 6, 6}, {5, 6, 4, 6, 4, 5}, {6, 5, 6, 4, 5, 4},
}
```

### Principal components

`pca(x, options)` is R's `prcomp`: the singular value decomposition of the centred data (scaled with `scale`) gives the loadings, the scores and the component standard deviations. It returns a `Pca_Result`; free it with `pca_destroy`.

| Field | Meaning |
|---|---|
| `sdev` | standard deviations of all min(n, p) components, decreasing |
| `proportion`, `cumulative` | each component's share of the total variance and the running sum (R's `summary`; the data of a scree plot) |
| `loadings` | p x k: column j is component j (R's `rotation`) |
| `scores` | n x k: the data in component coordinates (R's `x`) |
| `center`, `scale` | what was subtracted and divided (nil when not used) |

`Pca_Options`:
- `scale`: divide each variable by its standard deviation, which is the PCA of the correlation matrix. Use it when the variables have different units.
- `no_center`: do not subtract the means.
- `population`: divisor n instead of n - 1, as `princomp`.
- `rank`, `tol`: keep only the first `rank` components, or those with sdev above `tol` · sdev[0], in `loadings` and `scores`. `sdev` keeps all of them, as in R.

The sign of a component is arbitrary. Here the largest loading of each component is positive. R's signs come from LAPACK, so a column may be flipped against R's.

`pca_from_cov(cov, options)` starts from a covariance matrix (with `scale`, from the correlation matrix it implies), as `princomp(covmat = )`. It has no scores. `pca_predict(&r, newdata)` gives the scores of new rows. `pca_from_df(df, names, options)` reads DataFrame columns. analytics' `pca_dataframe` remains the lighter tool for finance pipelines, with sklearn's conventions.

```odin
pc, _ := st.pca(v, {scale = true})
defer st.pca_destroy(&pc)
fmt.printf("sdev %.4f\ncumulative %.4f\n", pc.sdev, pc.cumulative)
```

```
sdev [1.9225, 1.0359, 1.0004, 0.4013, 0.2024, 0.1677]
cumulative [0.6160, 0.7949, 0.9617, 0.9885, 0.9953, 1.0000]
```

Three components carry 96% of the variance: the three pairs of items.

### Rotations

`rotate_loadings(loadings, k, options)` rotates a p x k loading matrix towards simple structure, where each variable loads on few factors. It returns a `Rotation_Result` with the rotated `loadings`, the `rotation` matrix T (rotated = loadings · T, R's `rotmat`) and `phi`, the correlations of the rotated factors. Free it with `rotation_destroy`.

| `Rotation_Method` | Rotation |
|---|---|
| `.Varimax` | orthogonal; maximizes the variance of the squared loadings within each factor (R's default) |
| `.Quartimax` | orthogonal; simplifies the rows: each variable on as few factors as possible |
| `.Equamax` | orthogonal; between the two (orthomax with γ = k/2) |
| `.Promax` | oblique: varimax, then a least-squares fit to the loadings raised to the power `power` (default 4); the factors become correlated, see `phi` |

The orthogonal rotations use R's algorithm, which stops when the criterion grows by less than the factor `eps`. The loadings settle to about √eps, so the default 1e-14 stops at the rounding level of the criterion, at the maximum. R's default is 1e-5: pass `eps = 1e-5` to get R's results exactly. When the criterion is flat near its maximum (two factors on one dimension, say), R's stops up to 1e-2 short of it. `no_normalize` turns off Kaiser's normalization of the rows. `finance.varimax_rotation` uses this procedure.

statsmodels' `rotate_factors(A, "equamax")` is orthomax with γ = 1/p, which is not Kaiser's equamax; its Crawford-Ferguson rotation with κ = k/(2p) is.

### Factor analysis

`factanal(x, factors, options)` fits the factor model R = ΛΛᵀ + Ψ by maximum likelihood, as R's `factanal`: k common factors with loadings Λ, plus the uniqueness ψ of each variable, the share of its variance that the factors do not explain. It returns a `Factanal_Result`; free it with `factanal_destroy`.

| Field | Meaning |
|---|---|
| `loadings` | p x k, rotated and in R's order: factors by decreasing sum of squares, each column summing to a positive value |
| `uniquenesses` | ψ, between `lower` (0.005) and 1 |
| `rotation`, `phi` | the rotation matrix and, for promax, the factor correlations |
| `scores` | n x k factor scores, when asked for |
| `objective`, `statistic`, `dof`, `p_value` | the minimized discrepancy and Bartlett's χ² test that k factors suffice (NaN when dof = 0 or without n) |
| `rmsea`, `rmsea_low`, `rmsea_high`, `tli`, `cfi`, `bic` | fit indices (NaN when dof = 0 or without n), see below |
| `null_statistic`, `null_dof` | Bartlett's χ² of the model with no factors, uncorrelated variables, and its p(p - 1)/2 degrees of freedom |

`Factanal_Options` takes the rotation (`Rotation_Options`, varimax to the maximum by default; `no_rotation` keeps the unrotated solution), the scores (`.Regression`: Thomson's, times φ after promax; `.Bartlett`: weighted least squares), the lower bound and starting uniquenesses. `factanal_from_cov(cov, factors, n_obs)` works from a covariance or correlation matrix; with `n_obs` = 0 there is no test.

R minimizes with L-BFGS-B and stops about 1e-8 short of the minimum. Here a projected Newton method reaches it, also when uniquenesses sit at the lower bound (Heywood cases). There, R's uniquenesses and fit match to their printed digits.

The χ² test rejects every model of real data once n is large, because no model is exactly true. The fit indices measure how far off a model is instead:
- **RMSEA**, √(max(χ² − dof, 0) / (dof (n − 1))): the misfit per degree of freedom, with a 90% interval from the noncentral χ² (Steiger and Lind). Below 0.05 is usually read as close fit, above 0.10 as poor.
- **TLI** (Tucker-Lewis) and **CFI**: the improvement over the null model, (χ²₀/dof₀ − χ²/dof) / (χ²₀/dof₀ − 1) and 1 − max(χ² − dof, 0) / max(χ²₀ − dof₀, χ² − dof, 0). Above 0.95 is usually read as good fit.
- **BIC**, χ² − dof ln n, as psych reports it: lower is better, for models of the same data.

psych's `fa` computes its RMSEA as √(max(χ²/(dof n) − 1/(n − 1), 0)), a variant that differs from the usual formula above by about 1/n.

`finance.factor_analysis` is principal-axis factoring (psych's `fa(fm = "pa")`), without a test.

```odin
fa, _ := st.factanal(v, 3)
defer st.factanal_destroy(&fa)
fmt.printf("uniquenesses %.3f\n", fa.uniquenesses)
for i in 0 ..< 6 {fmt.printf("v%d %.3f\n", i + 1, fa.loadings[i * 3:i * 3 + 3])}
fp, _ := st.factanal(v, 2, {rotation = {method = .Promax}, scores = .Regression})
defer st.factanal_destroy(&fp)
fmt.printf("phi %.3f\nchi2 %.3f df %v p %.4f\n", fp.phi, fp.statistic, fp.dof, fp.p_value)
```

```
uniquenesses [0.005, 0.101, 0.005, 0.224, 0.084, 0.005]
v1 [0.944, 0.183, 0.267]
v2 [0.904, 0.235, 0.160]
v3 [0.235, 0.210, 0.946]
v4 [0.179, 0.242, 0.828]
v5 [0.241, 0.881, 0.286]
v6 [0.192, 0.959, 0.196]
phi [1.000, 0.578, 0.578, 1.000]
chi2 23.139 df 4 p 0.0001
```

The uniquenesses, the fit and the two-factor test are R's. R's varimax loadings differ in the third decimal (0.905 for v2, say): R's rotation stops short of the maximum here, and `rotation = {eps = 1e-5}` gives R's loadings. With three factors the model has no degrees of freedom left; two factors are rejected (p = 0.0001). The fit indices of the two-factor model agree: `fp.rmsea` is 0.531 with interval [0.334, 0.749], TLI 0.177, CFI 0.781.

### How many factors

The number of factors is a choice, and the usual criteria often disagree, so it helps to compute several.

`parallel_analysis(x, options)` is Horn's parallel analysis, as psych's `fa.parallel` with simulated data. It compares the eigenvalues of the correlation matrix with those of correlation matrices of uncorrelated normal data of the same size, and keeps the leading factors whose eigenvalue is larger. It does this twice: for principal components (eigenvalues of R) and for principal axes (R with the squared multiple correlations on the diagonal, psych's `SMC = TRUE`). It returns a `Parallel_Result`; free it with `parallel_destroy`.
- `observed_pc`, `observed_fa`: the observed eigenvalues, decreasing.
- `pc_mean`, `pc_quantile`, `fa_mean`, `fa_quantile`: the simulated eigenvalues, position by position.
- `retain_pc`, `retain_fa`: how many leading observed eigenvalues exceed the simulated quantile.

`Parallel_Options`: `iterations` (default 20, as psych), `quantile` (default 0.95) and `use_mean`, which compares with the simulated mean instead, as in Horn's original. The simulated data sets are generated on several threads, each from its own generator seeded from `context.random_generator`, so a seeded generator gives the same result every run, with any number of threads. `parallel_analysis_from_cor(r, n_obs, options)` starts from a correlation matrix.

`map_test(x)` is Velicer's minimum average partial test. After removing the first m principal components, it averages the squared partial correlations between the variables. Components that carry common variance lower the average; the m with the smallest average is the number to keep. `squared[m]` and `fourth[m]` (the fourth powers, Velicer, Eaton and Fava 2000) are given for m = 0 .. p − 2, and `retain`, `retain_fourth` are their minima. m = 0 is the average squared correlation itself; psych's `VSS` starts at m = 1. `map_test_from_cor(r)` takes a correlation matrix. Free the result with `map_destroy`.

`factor_congruence(a, b, p)` gives Tucker's congruence between every column of two p-row loading matrices: Σ aᵢbᵢ / √(Σ aᵢ² Σ bᵢ²). Values above 0.95 are usually read as the same factor. Use it to compare solutions from two samples or two methods. The order and signs of factors are arbitrary, so match the columns by the largest absolute value.

```odin
state := rand.create(1)
context.random_generator = rand.default_random_generator(&state)
pa, _ := st.parallel_analysis(v, {iterations = 1000})
defer st.parallel_destroy(&pa)
fmt.printf("observed %.3f\nrandom   %.3f\nretain %d (components), %d (principal axes)\n", pa.observed_pc, pa.pc_quantile, pa.retain_pc, pa.retain_fa)
mp, _ := st.map_test(v)
defer st.map_destroy(&mp)
fmt.printf("MAP %.4f retain %d\n", mp.squared, mp.retain)
f3, _ := st.factanal(v, 3)
defer st.factanal_destroy(&f3)
pc, _ := st.pca(v, {scale = true, rank = 3})
defer st.pca_destroy(&pc)
rc, _ := st.rotate_loadings(pc.loadings, 3)
defer st.rotation_destroy(&rc)
cg, _ := st.factor_congruence(f3.loadings, rc.loadings, 6)
defer delete(cg)
fmt.printf("congruence %.3f\n", cg)
```

```
observed [3.696, 1.073, 1.001, 0.161, 0.041, 0.028]
random   [2.261, 1.627, 1.253, 0.959, 0.716, 0.480]
retain 1 (components), 1 (principal axes)
MAP [0.3281, 0.2945, 0.5269, 0.3898, 0.4567] retain 1
congruence [0.223, 0.951, 0.214, 0.948, 0.214, 0.231, 0.254, 0.227, 0.937]
```

With only 18 subjects, both criteria keep one factor, although the data were built from three pairs of items: the second and third eigenvalues are no larger than chance at this size. The congruence matrix pairs each of the three maximum-likelihood factors with one varimax-rotated principal component (0.94 to 0.95).

With very many observations the opposite happens. The simulated eigenvalues then sit close to 1 (components) or 0 (principal axes), so small factors of no interest pass, and the fit indices keep improving with every factor. The [personality example](e2e_personality_guide.md) shows this on 19 692 people.

### Canonical correlation

`cancor(x, y, options)` finds the pairs of linear combinations of x and of y (the same observations) that correlate most, as R's `cancor`. It returns a `Cancor_Result`; free it with `cancor_destroy`.

| Field | Meaning |
|---|---|
| `cor` | the canonical correlations, decreasing; m = min(rank x, rank y) of them |
| `xcoef`, `ycoef` | p x m and q x m coefficients. As in R, the canonical variates x · xcoef have unit sum of squares; multiply by √(n - 1) for unit variance |
| `x_structure`, `y_structure` | correlations of each variable with each canonical variate, which are easier to read than the coefficients |
| `tests` | for each j, the test that the correlations from the j-th on are all zero: Wilks' Λ with Bartlett's χ² and with Rao's F |

Collinear columns get zero coefficients, as in R. `no_xcenter` and `no_ycenter` turn off the centring. R's `cancor` has no tests. They follow SAS's CANCORR. statsmodels' `CanCorr.corr_test` uses (n - q - 1) - (p - q + 1)/2 in Rao's F where the formula has n - 1 - (p + q + 1)/2, so its F differs whenever p ≠ q.

```odin
x := make([][]f64, 18)
y := make([][]f64, 18)
for r, i in v {x[i] = r[:3]; y[i] = r[3:]}
cc, _ := st.cancor(x, y)
defer st.cancor_destroy(&cc)
fmt.printf("cancor %.4f\n", cc.cor)
for t, j in cc.tests {fmt.printf("  %d: wilks %.4f chi2 %.3f df %v p %.4g\n", j, t.wilks, t.chi_square, t.df, t.p_chi_square)}
```

```
cancor [0.9227, 0.4624, 0.2697]
  0: wilks 0.1084 chi2 29.996 df 9 p 0.0004394
  1: wilks 0.7290 chi2 4.268 df 4 p 0.371
  2: wilks 0.9273 chi2 1.020 df 1 p 0.3126
```

Only the first canonical correlation is significant.

### Linear discriminant analysis

`lda(x, groups, options)` finds the linear combinations that separate the groups best relative to the spread within them, as MASS's `lda`. `groups` holds any integer codes; the groups are their sorted distinct values. It returns an `Lda_Result`; free it with `lda_destroy`.

| Field | Meaning |
|---|---|
| `scaling` | p x r: the linear discriminants (MASS's `scaling`); scores x · scaling have pooled within-group variance 1 |
| `svd`, `proportion` | the ratio of between- to within-group standard deviation of each discriminant, and svd² / Σ svd² ("proportion of trace") |
| `means`, `prior`, `counts`, `levels` | group means (g x p), priors, sizes and codes |

`Lda_Options` takes the `prior` (default: the group proportions), the `method` (`.Moment`: pooled covariance with divisor n - g, as R; `.Mle`: divisor n) and `tol`: directions with singular values below it count as collinear and are dropped. `lda_from_df(df, group, names)` takes the groups from a String, Int or Bool column, whose labels end up in `labels`.

`lda_predict(&r, newdata, prior, dimen)` classifies new rows with Gaussian class densities and the pooled covariance: `class` (indexes into `levels` / `labels`), `posterior` (n x g) and `scores`. `prior` replaces the fit's priors, `dimen` uses only the first discriminants. sklearn's `LinearDiscriminantAnalysis` gives the same posteriors.

```odin
g := []int{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 0, 1, 2}
ld, _ := st.lda(v, g)
defer st.lda_destroy(&ld)
pr, _ := st.lda_predict(&ld, {{1, 1, 3, 3, 2, 2}, {5, 5, 1, 1, 1, 1}})
defer st.lda_prediction_destroy(&pr)
fmt.printf("svd %.4f proportion %.4f class %v\n", ld.svd, ld.proportion, pr.class)
```

```
svd [20.0907, 4.6872] proportion [0.9484, 0.0516] class [0, 2]
```

### Hierarchical clustering

`distances(x, metric, p)` gives the dissimilarities between the rows of x as R's `dist`, condensed: the n(n-1)/2 values d(i, j), i < j, in the order (0,1), (0,2), .., (1,2), .. (also scipy's `pdist` order). Metrics: `.Euclidean`, `.Maximum`, `.Manhattan`, `.Canberra` (terms 0/0 left out and the sum scaled up for them, as R), `.Binary` and `.Minkowski` with power p. Large matrices are computed on several threads, with the same result.

`hclust(d, method, members)` clusters from condensed dissimilarities. It is a port of R's own code, so merges, ties and the order are R's. It returns an `Hclust_Result`; free it with `hclust_destroy`.

| Field | Meaning |
|---|---|
| `merge` | (n-1) x 2 in R's convention: -i is observation i (1-based), +k the cluster formed at step k |
| `height` | the dissimilarity at each merge |
| `order` | the observations (0-based) in the order of the dendrogram's leaves |

| `Linkage` | Distance between clusters |
|---|---|
| `.Complete` (default) | the largest pairwise dissimilarity |
| `.Single` | the smallest |
| `.Average` | the mean over all pairs (UPGMA) |
| `.Mcquitty` | the mean of the two merged clusters' distances (WPGMA) |
| `.Median`, `.Centroid` | the distance between (weighted) centroids; pass squared Euclidean distances, as in R |
| `.Ward_D2` | Ward's minimum variance method on Euclidean distances (scipy's `ward`) |
| `.Ward_D` | Ward's update on the dissimilarities as given (R's `ward.D`, meant for squared distances) |

`hclust_rows(x, method, metric)` computes the distances itself and squares them for `.Median` and `.Centroid`. `members` gives sizes for objects that are themselves clusters.

`cutree(&r, k)` assigns each observation to one of k clusters, numbered from 0 in the order the clusters first appear among the observations (R's numbers minus one). `cutree_height(&r, h)` cuts at height h; it refuses trees whose heights decrease, which median and centroid trees can do. `cophenetic(&r)` gives, for each pair, the height at which they first join (condensed). `hclust_scipy_linkage(&r)` returns the tree as scipy's linkage matrix Z. With tied dissimilarities, R and scipy may build different trees; this follows R. ml_finance's hierarchical risk parity clusters with `hclust`.

```odin
d, _ := st.distances([][]f64{{0, 0}, {0, 1}, {4, 0}, {4, 1.5}, {10, 0}, {10, 2}})
defer delete(d)
hc, _ := st.hclust(d, .Average)
defer st.hclust_destroy(&hc)
k3, _ := st.cutree(&hc, 3)
defer delete(k3)
fmt.printf("merge %v\nheight %.4f\norder %v\ncutree 3 %v\n", hc.merge, hc.height, hc.order, k3)
```

```
merge [-1, -2, -3, -4, -5, -6, 1, 2, 3, 4]
height [1.0000, 1.5000, 2.0000, 4.1066, 8.1035]
order [4, 5, 0, 1, 2, 3]
cutree 3 [0, 0, 1, 1, 2, 2]
```

### Reliability

`cronbach_alpha(x, confidence)` measures how consistently the items (columns) of a scale measure one thing, with the item analysis of psych's `alpha`. It returns an `Alpha_Result`; free it with `alpha_destroy`.
- `raw_alpha`: Cronbach's alpha from the covariances. `std_alpha`: the same from the correlations. `g6`: Guttman's λ6.
- `average_r`, `median_r`, `var_r`: the inter-item correlations. `signal_noise`: k r̄ / (1 - r̄).
- `ase` with `duhachek_low` / `duhachek_high`, and `feldt_low` / `feldt_high`: psych's two intervals.
- `mean`, `sd`: of the scale score, the mean of each subject's items.
- `drop[i]`: the statistics without item i. With two items, one is left and they are NaN.
- `items[i]`: `raw_r` (correlation with the score), `std_r`, `r_cor` (corrected for the item's overlap with the score), `r_drop` (correlation with the other items' score), `mean`, `sd`.

Reverse-keyed items must be reversed first.

`mcdonald_omega(x, factors)` gives McDonald's omega from a maximum-likelihood factor model (`factanal`) of the standardised items, with psych's `omega` definitions. With V = 1ᵀR1, the variance of the sum of the standardised items:
- `omega_total` = (V − Σ ψᵢ) / V, the share of the sum's variance that the items have in common. It does not depend on the rotation.
- `omega_h` = (Σ λᵢ)² / V, the share due to the one factor, for `factors` = 1 (NaN otherwise; with more factors it needs a Schmid-Leiman solution).

The result also holds the `loadings` and `uniquenesses` of the fit; free it with `omega_destroy`. psych's `omega` fits by minimum residual instead of maximum likelihood, so its values differ in about the third decimal. Alpha equals omega_total only when the items load equally on one factor; with unequal loadings alpha is lower. When the items measure several things, alpha can be well above omega_h, as in the example below. `mcdonald_omega_from_df(df, names, factors)` reads DataFrame columns.

`icc(x, confidence)` gives the six intraclass correlations of Shrout and Fleiss (1979) for subjects (rows) rated by raters (columns), with psych's F tests and intervals. Pick the row of `rows` that fits the design:

| `Icc_Type` | Raters | Measures | McGraw and Wong, irr's `icc` |
|---|---|---|---|
| `.ICC1` | different raters for each subject | agreement of one rater | oneway, single |
| `.ICC2` | a random sample of raters, all rating everyone | absolute agreement of one rater | twoway, agreement, single |
| `.ICC3` | these raters only | consistency of one rater | twoway, consistency, single |
| `.ICC1k`, `.ICC2k`, `.ICC3k` | as above | the same for the mean of the k raters | ..., average |

The result also holds the mean squares of the two-way analysis of variance. `cronbach_alpha_from_df` and `icc_from_df` read DataFrame columns. For agreement on categories, see Cohen's and Fleiss' kappa and Krippendorff's alpha (section 21).

```odin
al, _ := st.cronbach_alpha(v)
defer st.alpha_destroy(&al)
fmt.printf("alpha %.4f std %.4f G6 %.4f Feldt [%.4f, %.4f]\n", al.raw_alpha, al.std_alpha, al.g6, al.feldt_low, al.feldt_high)
om, _ := st.mcdonald_omega(v, 3)
defer st.omega_destroy(&om)
o1, _ := st.mcdonald_omega(v, 1)
defer st.omega_destroy(&o1)
fmt.printf("omega_total (3 factors) %.4f; one factor: omega_total %.4f omega_h %.4f\n", om.omega_total, o1.omega_total, o1.omega_h)
sf := [][]f64{{9, 2, 5, 8}, {6, 1, 3, 2}, {8, 4, 6, 8}, {7, 1, 2, 6}, {10, 5, 6, 9}, {6, 2, 4, 7}}
ic, _ := st.icc(sf)
for row, t in ic.rows {fmt.printf("%v %.2f F %.2f p %.5f [%.3f, %.3f]\n", t, row.icc, row.f, row.p_value, row.lower, row.upper)}
```

```
alpha 0.8752 std 0.8752 G6 0.9730 Feldt [0.7582, 0.9467]
omega_total (3 factors) 0.9809; one factor: omega_total 0.8556 omega_h 0.6678
ICC1 0.17 F 1.79 p 0.16477 [-0.133, 0.723]
ICC2 0.29 F 11.03 p 0.00013 [0.019, 0.761]
ICC3 0.71 F 11.03 p 0.00013 [0.342, 0.946]
ICC1k 0.44 F 1.79 p 0.16477 [-0.884, 0.912]
ICC2k 0.62 F 11.03 p 0.00013 [0.071, 0.927]
ICC3k 0.91 F 11.03 p 0.00013 [0.676, 0.986]
```

The six items share 98% of the variance of their sum with three factors. One factor accounts for only 67% (omega_h): the items measure three things, which a single alpha of 0.88 does not show. The ICCs are Shrout and Fleiss's example (four judges, six targets). The judges rank the targets consistently (ICC3 0.71), but differ in their levels, so their absolute agreement is low (ICC2 0.29).

## 41. Trends, change points and extremes

Rank-based tests for trends and shifts in a series observed over time, segmentations into any number of change points (also of regression coefficients), and the extreme value tools beyond the fit of section 8: return levels with their intervals, a GEV whose parameters move with covariates, and the peaks-over-threshold analysis of every value above a high threshold. The [climate example](e2e_climate_guide.md) uses all of them on 133 years of daily weather at Potsdam.

### Mann-Kendall and Sen's slope

`mann_kendall(x, options)` tests for a monotonic trend in `x`, a series in time order (R's `trend::mk.test`, pymannkendall's `original_test`). The statistic S counts the pairs of values in which the later one is larger, minus those in which it is smaller. Under no trend and independent values, S is approximately normal with variance (n (n-1) (2n+5) - Σ t (t-1) (2t+5)) / 18, summed over groups of t tied values. The test needs no normality and no straight line; S takes O(n log n).

`sens_slope(x, t, confidence)` is the matching estimate of the trend (R's `trend::sens.slope`): the median of the slopes (x_j - x_i) / (t_j - t_i) over all pairs. With `t = nil` the times are 0, 1, ..., n-1. One outlier cannot move it far. Its interval takes the slopes at ranks (k ∓ C) / 2 with C = z(1 - a/2) √Var S, rounded as R rounds them. It needs O(n²) time and memory, fine for annual or monthly series.

The flow of the Nile at Aswan, 1871 to 1970 (R's `Nile`):

```odin
mk, _ := st.mann_kendall(nile)
hr, _ := st.mann_kendall(nile, {hamed_rao = true})
sen, _ := st.sens_slope(nile, years) // years 1871 .. 1970
```

```
Mann-Kendall: S -1387, tau -0.281, z -4.128, p 3.66e-05
Hamed-Rao: variance x 2.143, z -2.820, p 0.0048
Sen's slope -2.60 per year (95% CI -3.63 to -1.43), intercept 5886.8
```

| Field of `Mann_Kendall_Result` | Meaning |
|---|---|
| `s`, `var_s` | the statistic and its variance (ties corrected, times the Hamed-Rao factor) |
| `z`, `p_value` | the normal test, with the continuity correction sign(S) (\|S\| - 1) unless `no_continuity` |
| `tau` | Kendall's tau of x against time, S / D with D corrected for ties (as R's `mk.test`) |
| `correction` | the Hamed-Rao factor n / n* (1 without it) |
| `n` | the number of values |

Like most tests, Mann-Kendall assumes independent values. A series whose neighbours are alike (positive autocorrelation) finds trends too often. With `hamed_rao = true` the variance of S is multiplied by Hamed and Rao's (1998) factor 1 + 2 / (n (n-1) (n-2)) Σ (n-k)(n-k-1)(n-k-2) r_k. The r_k are the autocorrelations of the ranks of the series after Sen's trend is removed, at the lags where they are significant (R's `modifiedmk::mmkh`, pymannkendall's `hamed_rao_modification_test`). The Nile's flows are autocorrelated: the factor is 2.1, and z falls from -4.1 to -2.8. `lags` limits the lags used, and `lag_significance` sets the level of the significance check (0.05).

`Sens_Slope_Result` holds `slope`, `intercept` (median(x) - slope median(t)), `ci_low`, `ci_high` (NaN when the interval reaches past the slopes, in very short series), `n` and `pairs`, the number of slopes.

### The seasonal Mann-Kendall test

`seasonal_mann_kendall(x, period, options)` tests a series with a seasonal cycle, such as monthly values with `period = 12` (Hirsch, Slack and Smith 1982; R's `trend::smk.test`). Each season is compared only with the same season of other cycles, and the seasons' statistics and variances are added. `x` starts with season 0 and need not end with a complete cycle. The result keeps every season's test (`season`, a `Mann_Kendall_Result` each) and Sen's slope (`slopes`), and the seasonal Sen slope over all within-season pairs (`slope`, per cycle). Free it with `seasonal_mann_kendall_destroy`.

The monthly temperatures at Nottingham, 1920 to 1939 (R's `nottem`, °F):

```odin
sm, _ := st.seasonal_mann_kendall(nottem, 12)
defer st.seasonal_mann_kendall_destroy(&sm)
```

```
seasonal: S 224, z 2.092, p 0.0364, slope 0.050 per year
August: S 80, p 0.0102, slope 0.222
```

The seasons are taken as independent of each other, as in R's `smk.test`. When the seasons of a year are correlated (a warm January followed by a warm February), the test is too liberal; Hirsch and Slack (1984) allow for that with the covariances between seasons, which this procedure does not do.

### Pettitt's change-point test

`pettitt_test(x)` looks for a single shift in the level of a series (Pettitt 1979; R's `trend::pettitt.test`). With the average ranks r of x, U_k = 2 Σ_{i<=k} r_i - k (n + 1) is the Mann-Whitney statistic of the first k values against the rest. The shift is where |U_k| peaks, and K = max |U_k| is the statistic. The p-value is Pettitt's approximation 2 exp(-6 K² / (n³ + n²)), good for p <= 0.5.

```odin
pt, _ := st.pettitt_test(nile)
// nile[:pt.change] before the shift, nile[pt.change:] after
```

```
Pettitt: K 1617, p 3.59e-07; the shift comes after 28 values: 1899 is the first year after
```

The drop in the Nile's flow around 1898 is the classic example of change-point analysis (Cobb 1978). The test says that the two parts differ; it does not say that the change was abrupt. A steady trend also gives a small p-value, with the "change" somewhere in the middle.

### Multiple change points

Pettitt's test finds one shift. `changepoints(x, options)` finds any number, in the mean, the variance, or the rate of counts or waiting times (R's changepoint package: `cpt.mean`, `cpt.var`, `cpt.meanvar`). A change point τ starts a new segment, x[:τ] and x[τ:]. R's `cpts` gives the same numbers, as the last index of the earlier segment counted from 1.

`type` is what changes:
- **`.Mean`:** the mean of normal data whose variance is 1 (R's `cpt.mean`). Divide the data by its noise standard deviation first, for example sd(diff(x)) / √2 when the series moves slowly.
- **`.Variance`:** the variance, around the overall mean (or around `mean` with `known_mean`).
- **`.Mean_Var`:** both.
- **`.Poisson`:** the rate of counts (non-negative integers).
- **`.Exponential`:** the rate of waiting times.

Each segment's cost is twice its negative log-likelihood, and each change pays a penalty. `penalty` sets it:
- **`.MBIC`:** R's default (Zhang and Siegmund 2007), (p + 2) log n plus log(length) per segment.
- **`.BIC`:** (p + 1) log n.
- **`.AIC`:** 2 (p + 1).
- **`.Hannan_Quinn`:** 2 (p + 1) log log n.
- **`.Manual`:** `penalty_value`.
- **`.None`:** 0.

Here p is the number of parameters that change: 1, or 2 for `.Mean_Var`.

`method` is how the segmentation is found:
- **`.PELT`** (the default; Killick, Fearnhead and Eckley 2012) finds the segmentation with the smallest total cost plus penalties, exactly, by dynamic programming. It prunes candidates that can no longer win, so it usually takes time linear in n.
- **`.Binary_Segmentation`** splits the best segment `max_changes` times (5) and keeps the splits whose doubled gain reaches the penalty. It is greedy, and fast for long series.
- **`.AMOC`** tests for at most one change.

`min_segment` is the shortest segment: 1 for `.Mean` and 2 otherwise, as in R.

The Nile again, and the number of days of 30 °C or more at Potsdam each year:

```odin
desc, _ := st.describe(nile)                 // R: cpt.mean(Nile / sd(Nile))
scaled := make([]f64, len(nile))
for v, i in nile {scaled[i] = v / desc.sd}
a, _ := st.changepoints(scaled)
b, _ := st.changepoints(nile, {type = .Mean_Var, min_segment = 5})
c, _ := st.changepoints(hot_days, {type = .Poisson})
d, _ := st.changepoints(hot_days, {type = .Poisson, method = .Binary_Segmentation})
```

```
Nile, mean: changes at [28] (year 1899); means 1098 and 850
Nile, mean and variance, segments of 5 or more: changes at [28]: mean 1098 sd 133; mean 850 sd 124;
hot days: changes at [101, 125]: 1893-1993 7.7 per year; 1994-2017 12.8 per year; 2018-2025 20.5 per year;
binary segmentation: splits in order [101, 125, 26, 128, 29], 2 x gain 110.6 20.7 12.7 9.0 2.6, penalty 14.67 -> [101, 125]
```

The number of hot days rose in two steps: from 7.7 a year to 12.8 in 1994, and to 20.5 in 2018. Binary segmentation finds the same two changes; its third split gains 12.7, less than the penalty of 14.67.

With the default `min_segment` of 2, the Nile's mean and variance gain two changes, 1875 and 1877: the flows of 1875 and 1876 are equal, and a segment of zero variance has an unbounded likelihood. R does the same. A longer `min_segment` keeps the variance estimable.

| Field of `Changepoint_Result` | Meaning |
|---|---|
| `changepoints` | the starts of the segments after the first |
| `segments` | `start`, `end`, `mean` and `variance` (divisor n) of each segment |
| `penalty` | the penalty per change |
| `cost` | PELT: the total cost plus penalties; AMOC: its statistic |
| `order`, `statistic` | binary segmentation: the splits in the order found and twice their gains (R's `cps`); AMOC: null minus alternative cost |

Free with `changepoint_destroy`. `ok` is false in these cases:
- a non-finite value;
- fewer than 2 `min_segment` values;
- negative or (for `.Poisson`) non-integer data where counts or times are needed;
- a negative penalty;
- `max_changes` above n / `min_segment` + 1.

R's `cpt.meanvar` with `method = "AMOC"` uses p = 1 in the penalty, and so does `changepoints`.

For the posterior probability of a change at every position, the distribution of the number of changes, and detection online as the data arrive, see `bayes_changepoints` and `bocpd` in the [Bayesian guide](bayes_guide.md#change-points).

### Structural breaks in regression

`breakpoints(y, x, options)` is R's `strucchange::breakpoints(y ~ x)` (Bai and Perron 2003). It finds breaks in the coefficients of a linear regression of y on an intercept and the columns of `x`; `x = nil` gives breaks in the mean.

For every number of breaks up to `max_breaks`, it finds the partition with the smallest residual sum of squares. It does this by dynamic programming over all segments of at least h observations: `h` is 15% of n by default, a fraction below 1 or a count. The number of breaks is the one with the smallest BIC, unless `breaks` fixes it.

Each break date gets Bai's (1997) interval, as `confint` computes it in strucchange, with `het.reg` and `het.err`. The interval allows the regressors and the error variance to differ between segments. The segments' sums of squares come from Givens rotations that add one observation at a time (`linalg.givens_lsq`). They take O(n² k²) time and n² / 2 values of memory, as in strucchange.

```odin
bp, _ := st.breakpoints(tmean, nil)          // annual mean temperature
defer st.breakpoints_destroy(&bp)
bt, _ := st.breakpoints(tmean, {years})      // a trend that may break
defer st.breakpoints_destroy(&bt)
```

```
temperature, mean: h 19, BIC 382.8 319.2 318.2 323.9 331.1 339.7 -> 2 breaks: 1988 (1982 to 1995) 2007 (1998 to 2013); means 8.59 9.51 10.44
temperature, trend: 1 breaks: 1984 (1979 to 1985); slopes per decade 0.059 0.595
```

As a sequence of steps, the annual mean temperature at Potsdam rose from 8.6 °C to 9.5 °C in 1988 and to 10.4 °C in 2007; the years are those that start a new segment. As a trend that may break, it warmed by 0.06 °C per decade until 1983 and by 0.6 °C per decade from 1984. Both describe the same warming; BIC chooses within each model, not between the two. For the Nile, `breakpoints(nile, nil)` gives the break after 28 years with the interval 25 to 32: R's documented example, 1898 with 1895 to 1902 in R's dates.

| Field of `Breakpoints_Result` | Meaning |
|---|---|
| `breakpoints` | the starts of the segments after the first |
| `ci_low`, `ci_high` | Bai's interval of each break (-1 when R cannot compute it either) |
| `coef` | the coefficients of each segment, intercept first |
| `rss`, `bic` | for 0 .. `max_breaks` breaks |
| `n_breaks`, `h`, `n`, `k` | |

Free with `breakpoints_destroy`. `ok` is false in these cases:
- a non-finite value, or columns of another length;
- h <= k or h > n / 2;
- more fixed breaks than fit;
- a singular segment.

### Return levels

The T-year return level is the value that an annual maximum exceeds with probability 1/T: the 1 - 1/T quantile of the fitted GEV, `isf(fit.dist, 1 / T)`. `gev_return_level(fit, x, period, confidence, method)` adds its standard error and interval to a fit of `fit_gen_extreme`:
- **`.Profile`** (the default): every level z whose profile log-likelihood is within χ²₁(confidence) / 2 of the maximum. For each trial level the shape and scale are refitted with the location tied to z, as in Coles (2001, section 3.3.3), R's ismev `gev.prof` and extRemes' `ci(..., method = "proflik")`. The interval follows the likelihood, which is skewed for long return periods. It needs the data `x`. The upper limit is +Inf when the likelihood never falls far enough.
- **`.Delta`:** level ± z(1 - a/2) se, with the delta-method standard error from the fit's covariance. Symmetric; pass `x = nil`.

Continuing the Port Pirie example of section 8:

```odin
fit, _ := st.fit_gen_extreme(port_pirie)
for T in ([]f64{10, 100}) {
	d, _ := st.gev_return_level(fit, nil, T, method = .Delta)
	p, _ := st.gev_return_level(fit, port_pirie, T)
}
```

```
 10 years: 4.296 m, se 0.055; delta 4.188 to 4.404; profile 4.205 to 4.445
100 years: 4.688 m, se 0.159; delta 4.377 to 5.000; profile 4.490 to 5.261
```

For 10 years the two intervals nearly agree. For 100 years the profile interval is shifted upwards: the data rule out low levels more firmly than high ones. Long return periods extrapolate far beyond the data, and the likelihood grows lopsided there. `Return_Level` holds `period`, `level`, `std_error`, `ci_low`, `ci_high` and `method`.

### GEV regression

When the climate changes, the distribution of the annual maxima moves with it. `gev_regression(y, x, names, z, scale_names, options)` fits a GEV whose location is x β and whose log scale is z γ, each with an intercept (z = nil for a constant scale), with a constant shape. This is ismev's `gev.fit` with `mul` and `sigl`, and extRemes' `fevd` with `location.fun` and `scale.fun`. The fit is maximum likelihood by Newton's method from the stationary fit, on centred covariates. The standard errors come from the observed information, as in both R packages.

The result compares the fit with the stationary GEV (`fit_gen_extreme` of the same data) by a likelihood-ratio test of all covariate coefficients. `gev_regression_distribution(&r, x_row, z_row)` gives the GEV for given covariates, as a `Gen_Extreme` value for every procedure of sections 2 to 6. `gev_regression_return_level(&r, period, x_row, z_row, confidence)` gives the return level there with a delta-method interval: the 100-year level "in the climate of" a given year.

Port Pirie's sea levels show no trend:

```odin
reg, _ := st.gev_regression(port_pirie, {years}, {"year"}, nil, nil)
defer st.gev_regression_destroy(&reg)
rl, _ := st.gev_regression_return_level(&reg, 100, {1987})
```

```
Intercept           4.56857 (2.58402)
year               -0.00035 (0.00132)
scale_Intercept    -1.61961 (0.10205)
shape              -0.05046 (0.09780)
log-likelihood 4.375 against 4.339 stationary: LR 0.072 on 1 df, p 0.788
100-year level in 1987: 4.676 m (4.353 to 4.999)
```

The year's coefficient is a fraction of its standard error, and the likelihood ratio is far from significant. The hottest day of the year at Potsdam, in the climate example, is a case where the trend is real (p = 8e-6).

| Field of `Gev_Regression_Result` | Meaning |
|---|---|
| `names`, `params`, `std_errors`, `statistics`, `p_values`, `ci_low`, `ci_high`, `cov` | the coefficients: "Intercept" and the location predictors, then "scale_Intercept" and "scale_<z>" (on the log scale), then "shape" |
| `n_location`, `n_scale` | the coefficients of each model, intercepts included |
| `location`, `scale`, `shape` | the fitted parameters of every observation |
| `log_likelihood`, `aic`, `bic`, `n` | |
| `stationary_log_likelihood`, `lr_statistic`, `lr_df`, `lr_p_value` | the test against the stationary GEV (NaN without covariates) |
| `iterations`, `converged` | |

`ok` is false when the lengths differ, a value is not finite, columns are collinear, there are not more than parameters + 2 observations, or the stationary fit fails. As for `fit_gen_extreme`, the maximum likelihood estimate is regular only for shape > -1/2.

### Peaks over threshold

Block maxima use one value per year and throw the rest away: a year with three storms counts once, and a dry year counts as much as a wet one. The peaks-over-threshold approach uses every value above a high threshold u. Above a high enough u, the excesses x - u follow a generalized Pareto distribution (GPD, `Gen_Pareto` of section 3) with shape ξ and scale σ. The shape is the same ξ as that of the GEV of the block maxima (Coles 2001, chapter 4). The workflow has three steps: choose u, deal with the clusters, and fit.

**Choosing the threshold.** Too low a threshold lets in values that do not follow the GPD; too high a threshold leaves too few to fit. Two diagnostics help, both computed over a list of candidate thresholds:
- `mean_residual_life(x, thresholds, confidence)` gives the mean excess over each u, with a normal interval (R's ismev `mrl.plot`). Where the GPD holds, the mean excess is a straight line in u with slope ξ / (1 - ξ). Choose the lowest u from which the curve is straight, within its intervals.
- `gpd_threshold_stability(x, thresholds, confidence)` fits the GPD at each u and gives the shape and the modified scale σ - ξ u, with their standard errors and intervals (ismev's `gpd.fitrange`). Both stay constant above a valid threshold.

**Clusters.** Extremes of daily data come in runs: a heat wave is several hot days, and a wet spell several rainy ones. The GPD fit assumes independent values. Fitting every day of a heat wave counts one event several times and makes the standard errors too small.
- `decluster_runs(x, threshold, run_length)` groups the exceedances into clusters by the runs method (extRemes' `decluster`). Two exceedances i < j belong to the same cluster when j - i ≤ run_length, so clusters are separated by at least `run_length` values at or below the threshold. Each `Cluster` holds its `first`, `last` and `peak` index, the peak `value` and its `size`. With `run_length = 0` every exceedance is its own cluster.
- `extremal_index(x, threshold)` estimates the extremal index θ, the reciprocal of the mean cluster size in the limit (θ = 1: no clustering). It uses Ferro and Segers' (2003) intervals estimator, which needs no run length: it is computed from the gaps between successive exceedances. It then picks a run length from the data: the K-th largest gap, K = ⌈θ N⌉, leaving about θ N clusters (extRemes' `extremalindex` and `decluster(method = "intervals")`, whose rounding and ties it follows). `Extremal_Index` holds `theta`, `n_exceed`, `run_length`, `n_clusters` (those of `decluster_runs` with that run length) and `tilde` (true when the bias-corrected form θ̃ was used, because some gap exceeds 2).

**The fit.** `pot_fit(x, threshold, options)` fits the GPD to the exceedances, or with `options.run_length > 0` to the cluster peaks (Coles section 5.3.2). It uses `fit_gen_pareto` with the location fixed at u: maximum likelihood, with standard errors from the observed information. The rate ζ at which peaks occur, peaks per observation, turns the fit into return levels. With m = T × `block_size` observations in T years, the level exceeded once in T years on average is x_T = u + σ ((m ζ)^ξ - 1) / ξ (Coles equation 4.13). `block_size` is the number of observations per year: 365.25 for daily data by default. ismev uses 365.

`pot_return_level(&r, period, confidence, method)` gives that level with an interval, as a `Return_Level` (the type of `gev_return_level`):
- **`.Profile`** (the default) is ismev's `gpd.prof`. It gives the levels whose profile log-likelihood is within χ²₁(confidence) / 2 of the maximum. The scale is tied to the level, the shape refitted, and the rate held at its estimate.
- **`.Delta`** is ismev's `gpd.rl`: level ± z(1 - a/2) se. The delta-method variance includes the rate's, ζ (1 - ζ) / n.

The level needs m ζ > 1, a period longer than the mean time between peaks. `pot_return_period(&r, level)` goes the other way: 1 / (block_size ζ P(X > level | X > u)), +Inf beyond the upper end of a bounded tail.

Daily precipitation at Potsdam, 1893 to 2025 (48,577 days; the [climate example](e2e_climate_guide.md) loads it as `rain`):

```odin
us := []f64{10, 15, 20, 25, 30, 35}
mrl, _ := st.mean_residual_life(rain, us)
stab, _ := st.gpd_threshold_stability(rain, us)
defer {delete(mrl); delete(stab)}

ei, _ := st.extremal_index(rain, 25)
pot, _ := st.pot_fit(rain, 25, {run_length = ei.run_length})
defer st.pot_destroy(&pot)
for T in ([]f64{10, 50, 100}) {
	d, _ := st.pot_return_level(&pot, T, method = .Delta)
	p, _ := st.pot_return_level(&pot, T)
}
```

```
u 10: 1654 days, mean excess  6.93 ( 6.50 to  7.36), shape  0.215 (0.029), modified scale  3.30 (0.45)
u 15:  691 days, mean excess  8.52 ( 7.73 to  9.32), shape  0.228 (0.049), modified scale  3.20 (1.05)
u 20:  344 days, mean excess  9.99 ( 8.73 to 11.25), shape  0.206 (0.072), modified scale  3.87 (2.00)
u 25:  180 days, mean excess 12.09 (10.21 to 13.96), shape  0.055 (0.079), modified scale 10.05 (2.96)
u 30:  117 days, mean excess 12.34 ( 9.96 to 14.72), shape  0.060 (0.099), modified scale  9.81 (4.22)
u 35:   74 days, mean excess 12.82 ( 9.68 to 15.97), shape  0.086 (0.142), modified scale  8.73 (6.68)
rain > 25 mm: 180 days, extremal index 0.908, run length 7, 164 clusters
GPD of 164 peaks: shape 0.0482 (0.0831), scale 11.951 (1.362), 1.23 peaks per year
 10 years:  56.9 mm, se  2.9; delta  51.1 to  62.7; profile  52.2 to  63.6
 50 years:  79.5 mm, se  7.0; delta  65.7 to  93.3; profile  69.5 to 100.5
100 years:  89.8 mm, se  9.9; delta  70.3 to 109.2; profile  76.4 to 121.4
the wettest day, 104.8 mm: return period 265 years
```

Below 25 mm the shape is about 0.21 and the modified scale about 3.3. From 25 mm on, the shape is about 0.06 and the modified scale about 10, and the mean excess stops rising. Moderate and heavy rain behave differently (showers against summer thunderstorms), and 25 mm is where the GPD of the heavy ones takes over. Heavy rain clusters little: θ = 0.91, and 180 days form 164 storms.

The GEV of the 133 annual maxima (`fit_gen_extreme`, `gev_return_level`) gives a 100-year level of 101.6 mm, with a profile interval from 80.0 to 151.7 mm and a shape of 0.19 (0.09). The 164 storm peaks carry more information than the 133 maxima: the interval of the peaks-over-threshold fit, 76.4 to 121.4 mm, reaches 32 mm above its estimate, against 50 mm for the GEV.

Heat clusters strongly. Days above 32 °C come in heat waves, and treating them as independent overstates what the data know:

```odin
eh, _ := st.extremal_index(tmax, 32)
h, _ := st.pot_fit(tmax, 32, {run_length = eh.run_length})
defer st.pot_destroy(&h)
```

```
tmax > 32 °C: 501 days, extremal index 0.410, run length 10, 199 clusters
GPD shape -0.291 (0.069), upper end 40.9 °C; 100 years 38.82 °C (profile 38.19 to 40.23)
every hot day as independent: shape -0.162 (0.043), 100 years 39.11 °C (profile 38.37 to 40.38)
```

The 501 hot days form 199 heat waves, about 2.5 days each. The fit of all 501 days has a standard error of the shape 40% smaller than the fit of the 199 peaks, a precision it does not have. The negative shape means a bounded tail, with an estimated upper end of 40.9 °C.

| Field of `Pot_Result` | Meaning |
|---|---|
| `threshold`, `fit` | u and the GPD fit of the peaks (a `Fit_Result(Gen_Pareto)` with loc = u; `se[0]` the shape's, `se[2]` the scale's) |
| `peaks`, `peak_index` | the values fitted and their positions in x |
| `n`, `n_exceed`, `n_peaks` | observations, values above u, values fitted |
| `run_length` | the declustering run length (0: none) |
| `rate`, `rate_se` | n_peaks / n and its binomial standard error |
| `extremal_index` | the runs estimate n_peaks / n_exceed (1 without declustering) |
| `block_size` | observations per year |

`ok` is false for a non-finite value or threshold, a negative run length, fewer than 3 peaks, or a failed fit. The threshold diagnostics return NaN rows (`converged = false` in `Threshold_Fit`) where too few values exceed u. As for `fit_gen_pareto`, the maximum likelihood estimate is regular for shape > -1/2.

## 42. Spectral analysis

A spectrum shows how the variance of a series is spread over frequencies; a peak at frequency f is a cycle of period 1 / f. Frequencies are in cycles per unit of time. With `frequency` observations per unit (12 for monthly data and years as the unit), the spectrum runs from 0 to `frequency` / 2. Its scale is R's: the spectrum integrates over (-frequency/2, frequency/2) to the variance.

### The FFT

The spectra are built on `wotan/fft`, a discrete Fourier transform of any length:
- **`fft(x)`, `ifft(x)`:** complex slices. `fft` is unnormalized and `ifft` divides by n, so `ifft(fft(x)) = x`; this is numpy's convention, and R's inverse does not divide.
- **`rfft(x)`, `irfft(X, n)`:** real series, keeping the n/2 + 1 values X_0 .. X_{n/2}.
- **`fft_inplace(x, inverse)`:** overwrites its argument, with the inverse unnormalized.
- **`next_fast_len(n)`:** the next length with prime factors 2, 3 and 5 (R's `nextn`), for zero padding.

Lengths whose prime factors are at most 100 use a mixed-radix Cooley-Tukey transform; other lengths use Bluestein's algorithm. Both take O(n log n) operations, and the results agree with numpy's pocketfft within 1e-15.

```odin
import ft "wotan/fft"

X := ft.fft(z)           // []complex128
defer delete(X)
```

### The periodogram

`spec_pgram(x, options)` is R's `spec.pgram` for one series. It works in five steps:
1. It removes the least-squares line (`detrend = .Linear`, R's default) or the mean.
2. It tapers 10% of each end with a split cosine bell (`taper`; negative for none).
3. It pads with zeros to a length with factors 2, 3 and 5 (`exact_length = true` keeps n; `pad` appends pad × n zeros).
4. It returns |FFT|² / (n frequency) at the frequencies k frequency / N.
5. With `spans`, it smooths with modified Daniell kernels; for example `{3, 3}` is R's `spans = c(3, 3)`.

`df` and `bandwidth` follow R, including its corrections for the taper and the padding.

The raw periodogram is not a consistent estimate: each ordinate has 2 degrees of freedom however long the series. Smoothing trades resolution for stability. `spectrum_ci(&s, confidence)` gives the factors by which to multiply the spectrum for its interval. They come from spec × df / f ~ χ²(df), with R's split of the tails. The interval is the same on a log scale at every frequency.

The yearly sunspot numbers, 1700 to 2025 (SILSO, Royal Observatory of Belgium):

```odin
raw, _ := st.spec_pgram(sunspots)
sm, _ := st.spec_pgram(sunspots, {spans = {3, 3}})
defer {st.spectrum_destroy(&raw); st.spectrum_destroy(&sm)}
lo, hi, _ := st.spectrum_ci(&sm)
```

```
raw: 180 frequencies (series padded from 326 to 360), df 1.62
smoothed: df 5.93, bandwidth 0.0029; peak at 0.0917 cycles per year = 10.9 years, 86556 (34743 to 401320)
```

The 11-year solar cycle stands out. With 6 degrees of freedom, the interval still spans a factor of 12.

| Field of `Spectrum` | Meaning |
|---|---|
| `freq`, `spec` | the estimate |
| `df`, `bandwidth` | equivalent degrees of freedom and R's bandwidth (0 when unknown: AR, Welch) |
| `n_used`, `n_orig` | the length after padding, and before |
| `taper`, `kernel` | the proportion tapered, and the smoother's weights k[0 .. m] |
| `method` | `.Periodogram`, `.Smoothed_Periodogram`, `.AR` or `.Welch` |
| `ar` | `spec_ar`'s autoregression |

Free with `spectrum_destroy`. `ok` is false in these cases:
- fewer than 2 values, or a non-finite value;
- a taper above 0.5, or a negative pad or span;
- a kernel wider than the series.

### The autoregressive spectrum

`spec_ar(x, order, n_freq, frequency)` is R's `spec.ar`. It fits an autoregression by `ar_yule_walker`, then evaluates its spectrum var / (frequency |1 - Σ φ_j e^(-2πi f j)|²) on `n_freq` frequencies (500) from 0 to frequency / 2. The result is smooth, and its resolution does not depend on a bandwidth.

`ar_yule_walker(x, order, order_max, demean)` is R's `ar.yw`:
- **The fit:** the Yule-Walker equations on the autocovariances (divisor n), solved by the Durbin-Levinson recursion.
- **The order:** with `order = -1`, chosen by AIC, n log v_k + 2k + 2, among 0 .. `order_max`. The default `order_max` is min(n - 1, 10 log10 n).
- **`Ar_Result`:** `coef`, `var_pred` (the innovations variance, times n / (n - p - 1) as in R), `aic` (relative to the minimum), `partial_acf`, `x_mean`; free with `ar_destroy`.

```odin
ar, _ := st.spec_ar(sunspots)
defer st.spectrum_destroy(&ar)
```

```
AR(9), innovations variance 584.8: peak at 0.0942 = 10.6 years
```

R's `ar(sunspot.year)` also chooses order 9.

### Welch's method

`welch(x, options)` is `scipy.signal.welch`. It cuts the series into segments of `segment_length` values (256 by default) overlapping by half a segment. It removes each segment's mean, multiplies by a periodic window (`.Hann`, `.Hamming`, `.Blackman`, `.Rectangular`) and averages the periodograms. The result is one-sided: frequencies 0 .. frequency / 2, with all but the end points doubled. `.Density` scaling (the default) gives power per unit frequency; `.Spectrum` gives the power of each frequency, the mean square of a sinusoid. Averaging K segments gives about 2K degrees of freedom per ordinate, for a resolution of about frequency / segment_length.

### Cross spectra: coherency and phase

`cross_spectrum(x, y, options)` estimates two spectra and how the series move together at each frequency (R's `spec.pgram` of two columns):
- **`coherency`:** the squared coherency |f_xy|² / (f_x f_y), from 0 (unrelated at that frequency) to 1. It is informative only when smoothed; the raw coherency is 1 everywhere.
- **`phase`:** arg f_xy in (-π, π]; positive when x leads y. A phase φ at frequency f is a lead of φ / (2π f) time units.
- **`coherency_ci(&c, k, confidence)`, `phase_ci(&c, k, confidence)`:** the intervals at index k (Bloomfield 1976, p. 225; R's `plot.spec.coherency` and `plot.spec.phase`).

Monthly mean temperature and precipitation at Potsdam, 1893 to 2025:

```odin
c, _ := st.cross_spectrum(tmean, precip, {spans = {11, 11}, frequency = 12})
defer st.cross_spectrum_destroy(&c)
```

```
at 0.9975 cycles per year: coherency 0.863 (0.731 to 0.933), phase 0.110 ± 0.136 rad = 0.21 months
```

Both series follow the annual cycle, with summer rain in step with summer warmth: the phase interval includes 0.

### Testing for periodicity

`fisher_g_test(x, frequency)` tests for a periodic component of unknown frequency (Fisher 1929). Its statistic is g = max I_k / Σ I_k over the periodogram of the mean-removed series at the Fourier frequencies k / n, k = 1 .. m = (n - 1) / 2. The p-value is Fisher's exact distribution under Gaussian white noise. `frequency` in the result is where the maximum is.

`cumulative_periodogram_test(x, taper)` tests white noise against any departure (Bartlett's test, Brockwell and Davis 1991, section 10.2; the test behind R's `cpgram` plot). Under white noise, the cumulative periodogram is a uniform empirical distribution function. The statistic is its Kolmogorov-Smirnov distance, with the exact p-value. The cumulative curve is returned for plotting. R's `cpgram` tapers 10% (`taper = 0.1`), which makes the p-value approximate.

```
Fisher's g 0.1882 at 0.0920 (10.9 years), p 4.25e-13
cumulative periodogram: D 0.678, p 7.75e-74
precipitation: Fisher's g 0.0824 at 1.000 per year, p 1.49e-27
```

Fisher's test looks for one strong cycle; the cumulative periodogram test notices any colour in the spectrum, such as a smooth rise towards low frequencies. `Periodicity_Test` holds `statistic`, `p_value`, `frequency` and `m`.

## 43. Accuracy and validation

### Distributions

5,281 values were compared with 60-digit references computed with mpmath:
- **What was compared:** every procedure of every distribution and the special functions.
- **Where:** in the centre and in the tails down to 1e-300.
- **Parameters:** t with 0.3 to a million degrees of freedom, Gamma with shapes from 0.01 to 10^5, Beta(10^5, 10^5), Binomial(10^7, 0.3) and Poisson(10^6).

The quantiles were checked by substituting them into the high-precision cdf. The largest relative errors, with scipy 1.10 scored the same way:

| | wotan | scipy 1.10 |
|---|---|---|
| normal, log-normal, exponential | 1.2e-13 | 5.7e-14 |
| t, chi-squared, gamma | 1.2e-13 | 7.3e-10 |
| F, beta | 2.9e-13 | 1.6e-10 |
| binomial, Poisson, negative binomial | 6.1e-13 | 6.6e-7 |
| quantiles (continuous) | 6.6e-14 | wrong in the far tails of beta and t; `Inf` for finite F quantiles |
| special functions | 4.7e-13 | 7.8e-7 for `betainc` with both parameters at 10^6; `betaincinv` wrong far in the tails |

The discrete quantiles were checked exactly: cdf(k - 1) < p ≤ cdf(k), computed at 60 digits. scipy fails this check far in the tails, for example the 1e-300 quantile of Poisson(10^6).

The random draws were tested against the cdf:
- **Continuous:** a Kolmogorov–Smirnov test on 200,000 draws.
- **Discrete:** a chi-squared test.
- **Coverage:** 36 parameter sets, including both sides of each method switch.

`stats_distributions_test` checks 136 of the reference values with a tolerance of 1e-12, the conventions above, the draws, and the helpers in other packages that are built on this one. Several helpers elsewhere are computed by `stats` and give the same values:
- `chi2_sf` and `jarque_bera` in `analytics`;
- the t and F helpers of `analytics/ML`'s regression output;
- `norm_inv`, `kendall_tau` and `spearman_rho` in `finance`;
- `digamma` in `tensor` and the GARCH t and GED likelihoods.

The uniform, Cauchy, Laplace, logistic, Gumbel, Weibull, GEV, Pareto, generalized Pareto, geometric and hypergeometric distributions were compared with 50-digit mpmath: 4,762 values of every procedure.
- **Continuous references:** their closed forms.
- **Hypergeometric references:** term-by-term sums of the tails.
- **Coverage:** probabilities down to 1e-300; GEV shapes of ±1e-9 and GPD shapes of 1e-7; Weibull shape 1000; densities at the ends of the support; hypergeometric populations up to 10^6.

All but eight are within 1e-13. The eight are GEV lower-tail probabilities below 1e-296, within 3.7e-13. There the cdf is e^(-t) with t near 690, so one rounding of t already costs 1.5e-13.

The inverse gamma, scaled t and beta-binomial (560 values of every procedure, probabilities from 1e-12 to 1 - 1e-9, inverse gamma shapes from 0.5 to 1000, beta-binomials with up to 1000 trials) and the five multivariate distributions with `log_multigamma` (120 values) agree with 40-digit mpmath within 1.2e-13: closed forms, regularized incomplete gamma and beta functions, quantiles by bisection, exact beta-binomial sums, and determinants and inverses at 40 digits; scipy agrees as well. Their draws match the means and variances within 5 standard errors. `bayes_conjugate_test` checks them with a tolerance of 1e-12.

Two things keep these distributions accurate in the far tails:
- **The rounding of the standardized value.** (x - loc) / scale is carried with its rounding error, by a two-sum and an fma residual. Without that, a Weibull with shape 1000 would lose 7e-11 at sf = 1e-300.
- **The upper end of the support.** Next to the finite end of a GEV or generalized Pareto distribution, sf keeps its precision.

Discrete quantiles and the draws were checked as for the other distributions. `stats_distributions_more_test` checks 802 of these values with a tolerance of 1e-12.

### Fitting and probability plots

29 fits of 18 distributions were compared with the maximum found at 40 digits: Newton's method in mpmath, with the standard errors from the 40-digit inverse observed information.
- **Data:** the published datasets of section 8, Coles' daily rainfall over 30 mm, Bliss and Fisher's red mites, von Bortkiewicz's horse kicks, and fixed beta, GEV, GPD, geometric and Cauchy samples.
- **Estimates and log-likelihoods:** within 2e-13.
- **Standard errors:** within 1e-9. They come from Richardson-extrapolated differences of the analytic gradient.
- **Published values:** the fits reproduce Coles' Port Pirie GEV and rainfall GPD with their standard errors, and Bliss and Fisher's negative binomial k = 1.025.
- **scipy 1.10:** its `fit` never found a higher likelihood. On Port Pirie it stops 1.4e-7 below the maximum.
- **Data far from 0:** data near 5e8 fit as well as the same data near 0.

`prob_plot` matches scipy's `probplot` and R's `ppoints` to 4e-15. `stats_fit_test` checks all of this, with tolerances 1e-11 for the estimates and 1e-7 for the standard errors.

### Hypothesis tests

5,051 results were compared on generated data: normal, skewed, heavy-tailed, with ties, and with a large common offset (values near 10^6 that differ in the decimals). Sample sizes ran from 2 to 20,000, and every alternative and option was covered. The references were:
- **40-digit computations (mpmath)** from exact rational means and moments, for the t- and z-tests, the moment-based normality tests, Pearson's r and the beta quantiles of the exact intervals.
- **A 40-digit port of R's Shapiro-Wilk algorithm.**
- **scipy 1.10 and statsmodels 0.13.5** where their computation is exact, for the rank tests, the exact Kolmogorov-Smirnov distributions, chi-squared, Fisher, Levene, Bartlett and `p_adjust`.

The largest relative errors, over every statistic, p-value, degrees of freedom and interval end:

| Tests | wotan | scipy / statsmodels on the same cases |
|---|---|---|
| t- and z-tests | 7.3e-13 | 1.2e-8 (the t quantile is off by 2e-11 at df = 1; offset data lose digits) |
| binomial test, proportion intervals and z-tests | 5.3e-14 | 6.4e-10 for scipy's exact interval |
| chi-squared, Fisher | 3.0e-14 | |
| Mann-Whitney, Wilcoxon, Kruskal-Wallis | 1.1e-14 | |
| Kolmogorov-Smirnov | 5.5e-13 | |
| Shapiro-Wilk | 1.3e-12 | 6e-5 in W and 8% in p for 5000 values (single precision) |
| Anderson-Darling | 3.5e-13 | statsmodels: 3e-8, and A² = Inf where it is 138.5 |
| skewness, kurtosis, D'Agostino-Pearson, Jarque-Bera | 3.5e-12 | 1.4e-8 |
| Levene, Bartlett | 2.9e-14 | |
| Pearson, Spearman, Kendall | 4.0e-13 | 4.7e-12; one-sided Pearson wrong for negative r |
| `p_adjust` | 5.1e-16 | |

The p-values were compared down to 1e-296. Below about 1e-200, a p-value from a z-score inherits about z² times the rounding of the statistic: skew_test's p-value of 2e-296 is off by 1.2e-11.

The exact null distributions were also checked against integer counts of the arrangements, permutations and lattice paths, at sizes beyond scipy's exact methods: Mann-Whitney 60 x 70, Wilcoxon with 80 differences, Kendall with 50 pairs and the one-sided two-sample Kolmogorov-Smirnov test with 1000 x 1500 values. They agree to 2.3e-14.

The tests added later were compared with 40-digit computations on the algorithms of R and scipy, with exact rational ranks and exact integer counts for their discrete distributions: 131 Poisson and Cochran-Armitage tests (within 1.0e-14), 180 median, Brunner-Munzel and Jonckheere-Terpstra tests (1.8e-14), 225 Fligner-Killeen, Ansari-Bradley and Mood tests (3.3e-15), 101 Cramér-von Mises, k-sample Anderson-Darling and runs tests (1.2e-13; one-sample Cramér-von Mises p-values to 1.2e-15 absolute) and 91 partial correlations and comparisons of correlations (1.3e-13). Along the way:
- **scipy 1.10** agrees within 2.4e-14 for `median_test`, `brunnermunzel`, `fligner`, `mood`, `anderson_ksamp` and `cramervonmises_2samp`. Its exact `ansari` p-value is off by 1.7e-7 at 54 x 54 values, and its one-sample `cramervonmises` reports p = 6e-10 where the true value is near 0.
- **statsmodels 0.13.5's** `test_poisson_2indep` (exact-cond) agrees within 1.1e-13, but stops with a ZeroDivisionError when the second count is 0.
- **R's** `poisson.test` reports a wrong expected count for a null ratio other than 1 (see section 12).

`stats_tests_more_test` checks all of these with a tolerance of 1e-12, and that the Jonckheere-Terpstra test on two samples is the exact Mann-Whitney test and the Cochran-Armitage test on two groups is Pearson's chi-squared.

`stats_tests_test` checks the tests on published data with known answers (Student's sleep data, Mendel's peas, the tea-tasting and twin-conviction tables, the Hollander & Wolfe examples of R's documentation), the exact distributions above, the conventions of section 10 and the DataFrame helpers.

### Analysis of variance

| What | Reference | Cases | wotan | scipy 1.10 / statsmodels |
|---|---|---|---|---|
| one-way ANOVA: classical, Welch, Brown-Forsythe | exact rational sums, 40-digit F tails | 180 | 5.8e-14 | |
| factorial ANOVA, Types I / II / III, balanced and unbalanced, one to three factors | exact rational least squares | 192 | 5.3e-13 | statsmodels agrees to 3e-15 |
| studentized range, k = 2 | Student's t, which it equals for k = 2 (mpmath) | 56 | 2.1e-14 | |
| studentized range, k = 3 to 50, df 1 to 10^6 and +Inf, both tails | 30-digit double integrals | 19 | 2.2e-15 | 3.4e-8 at df = 2.5, 1.6e-5 at df = 10^6, 13 times too large at sf = 8.8e-16 |
| Tukey's HSD p-values | 30-digit double integrals | 3 | 2.0e-15 | scipy's `tukey_hsd`: 1.6e-3 for small p-values |
| Games-Howell: differences, standard errors, degrees of freedom, statistics; p-values and intervals | exact rational statistics; the studentized range at the exact df and statistic; 30-digit double integrals for the test data | 150 designs, 1,242 pairs; ToothGrowth (9 pairs) and a design near 10^6 against the integrals | 4.0e-15; a difference of two close means to 6.8e-15 of its standard error | rstatix agrees to its printed digits, but prints p = 0 for p = 1.3e-13 (R's `ptukey` upper tail as 1 - cdf) |
| Dunnett: p-values, critical values and intervals, two- and one-sided, 1 to 5 treatments, balanced and unbalanced | 30-digit double integrals; for p below 1e-15 an independent adaptive double integral | 40 designs, 160 tails, p down to 2e-10; 7 test designs, p down to 7e-17 | 1.5e-14 | scipy's documented p-values are off by up to 1.1e-4 (randomized integration; 0.00593 for 0.00583); DescTools' interval ends by 5e-4 |

The data sets had values near 0 and near 5 x 10^5, and 2 to 70 observations.

`stats_anova_test` checks one-way and factorial ANOVA on R's `PlantGrowth` and `ToothGrowth` data, also unbalanced. It checks the studentized range against Student's t and the integrals, Tukey's HSD against the integrals and R's `TukeyHSD`, and the conventions.

### Paired and matched outcomes

1,802 results were compared on generated data: sign tests with 1 to 5,000 values and ties at mu, McNemar tables with up to 6 million discordant pairs, Bowker and homogeneity tables with 2 to 7 categories (including empty categories, empty cell pairs and diagonal-only tables), and Cochran's Q with up to 5,000 subjects and 6 treatments. The references were exact rational statistics and binomial tails, with chi-squared tails in 50-digit arithmetic (mpmath). The largest relative errors over statistics, p-values and degrees of freedom:

| Tests | wotan | statsmodels 0.13.5 on the same cases |
|---|---|---|
| sign test | 2.2e-13 | 4.6e-13 |
| McNemar | 7.2e-14 | statistic Inf and p = 0 for a chi-squared test without discordant pairs |
| Bowker | 1.1e-13 | 1.1e-13 |
| Stuart-Maxwell, Bhapkar | 6.7e-13 | p-value as 1 - cdf: 2.3e-6 near 1e-12, 0 or 1e-14 noise below; finite statistics (up to 1.5e5) for 7 tables with a singular covariance |
| Cochran's Q | 4.2e-14 | 4.2e-14 |

`stats_paired_test` checks the tests on published data (Student's sleep data, Agresti's approval table, Stuart's vision data), far tails (McNemar with 2 million discordant pairs and p = 4.5e-20, Cochran's Q with p = 7.7e-26), the equalities for 2 x 2 tables, NaN for undefined statistics, invalid input and the DataFrame helpers.

### Repeated measures

| What | Reference | Cases | wotan | scipy 1.10 / statsmodels |
|---|---|---|---|---|
| Friedman: statistic, p, Kendall's W; with and without ties, 2 to 8 conditions | exact rational ranks, 40-digit chi-squared tails | 300 | 3.5e-15 | scipy's `friedmanchisquare` 2.3e-13 |
| Page's L: exact p-values, with ties and predicted ranks | exact integer enumeration of the permutation distribution | 150 (85 with ties) | 2.4e-15 | scipy agrees without ties (4.6e-15); with ties it is 66% off in the worst random case and 4.7 times the exact value in its own documented example (truncated L, ties ignored) |
| Page's L: normal approximation | 40-digit normal tail | 150 | 3.8e-15 | |
| repeated-measures ANOVA, one to three within factors: sums of squares, F, p | exact rational sums of squares, 40-digit F tails | 220 (31 near 10^6, 24 with replicates) | 1.6e-14 | statsmodels' `AnovaRM` 6.5e-12; 2.8e-9 for values near 10^6 |
| Greenhouse-Geisser and Huynh-Feldt epsilons and corrected p-values, Mauchly's W and p | exact rational covariance of the cells, 40-digit F and chi-squared tails | 220 | 2.9e-14 | (statsmodels has no sphericity corrections) |

The ANOVA data had 3 to 14 subjects, factors with 2 to 6 levels, and values near 0 and near 10^6. The worst ANOVA error at the 10^6 offset was 8.4e-15.

`stats_repeated_test` checks the repeated-measures ANOVA on two data sets published with R output by Howell: Nolen-Hoeksema and Morrow (one factor, with Greenhouse-Geisser 0.617 and Huynh-Feldt 0.693) and Bouton and Swartzentruber (two factors). It also checks a three-factor design near 10^6, DataFrame input with replicates, Friedman's test with and without ties, Page's test (exact with ties, 10 conditions, and the normal approximation), and the conventions.

### Agreement and Dunn's test

1,995 results were compared with exact rational values, with square roots and normal tails in 50-digit arithmetic (mpmath):
- Cohen's kappa: 895 tables of 2 to 8 categories with 4 to 7.6 million subjects, empty categories and degenerate margins, all three weightings with and without scores, all alternatives and confidence levels 0.9 to 0.99.
- Fleiss' kappa: 400 tables of 3 to 1,000 subjects, 2 to 50 raters and 2 to 8 categories.
- Krippendorff's alpha: 400 data sets of 5 to 200 units with 2 to 7 raters, missing ratings and values up to 10^6, in all four metrics.
- Dunn's test: 300 sets of 2 to 6 groups of 1 to 100 values, with and without ties, and all eight adjustments.

The largest relative errors:

| What | wotan | statsmodels 0.13.5 on the same cases |
|---|---|---|
| Cohen's kappa, kappa_max | 8.8e-15 | 9.6e-14 near kappa = 0 |
| its standard errors and confidence limits | 1.2e-14 | 7.1e-8 in absolute terms where the exact value is 0 (perfect agreement on one side); `std_error0` NaN when one rater uses a single category |
| its z and p-value | z 8.6e-15; p 1.1e-12 at p = 1.2e-297 (4.9e-13 at 2.4e-233) | 7.7e-10 at p = 3.8e-22 |
| Fleiss' kappa | 0 | 6.4e-13 near kappa = 0 |
| its standard error, z and p-value | 5.5e-13 at p = 5e-89 | (none) |
| Krippendorff's alpha | 4.9e-14 | |
| Dunn's test: mean ranks, differences, z, p, adjusted p | 2.6e-14 | |

The kappas are computed from count differences such as n t_ii − r_i c_i, which are exact for whole counts, instead of as observed minus chance agreement, which cancel when kappa is near 0. The standard errors are computed as weighted variances, which cannot round below zero. A p-value from a z of about 37 inherits about z² times the rounding of z, as noted for the hypothesis tests above. scikit-learn's `cohen_kappa_score` gives the same kappas as wotan, to 7.8e-15.

`stats_agreement_test` checks the coefficients on published data:
- **Cohen's kappa:** the SAS example (kappa 0.4842, ASE 0.1380, z 3.2626), unweighted and with linear weights, and R's `irr::kappa2` on its anxiety data through DataFrame columns.
- **Fleiss' kappa:** Wikipedia's example and `irr::kappam.fleiss` on Fleiss' diagnoses data (0.4302445, z = 17.65183).
- **Randolph's kappa:** the values of Randolph's online calculator.
- **Krippendorff's alpha:** Wikipedia's and Krippendorff's (2011) examples.
- **Dunn's test:** the R Companion's Likert data against `FSA::dunnTest` and `PMCMRplus`.

It also checks far tails (p = 6.5e-152), a table of 2.3 million subjects, NaN for undefined statistics and invalid input.

### Permutation tests and the bootstrap

| What | Reference | Cases | wotan | scipy 1.10 |
|---|---|---|---|---|
| exact permutation p-values: all three types, 1 to 3 samples, three alternatives, integer, decimal and continuous data | exact enumeration in rational arithmetic, the data as exact decimals | 310 | equal | its exact mode agrees on the 289 cases small enough for it |
| Monte Carlo permutation p-values | exact p-values | 90 | within sampling error (largest deviation 2.4 standard deviations) | |
| bootstrap intervals (BCa, percentile, basic) and standard errors, on given distributions; 1 to 3 samples, paired and unpaired; mean, standard deviation, median, differences, correlation | exact resample statistics, 40-digit BCa levels | 280 | 1.8e-14 | BCa: where resample statistics tie with the observed one, an end moved by up to 10% of the width in 7 of 81 cases and NaN in 1; basic 2.9e-10 for data near 10^6 (its statistic) |

The statistic itself is your own procedure, so its rounding is yours as well. The prebuilt mean differences subtract one of the values before summing, so data near 10^6 lose nothing (statistic within 8.9e-16 of the exact value).

Bootstrap coverage in 1000 simulated samples of 30, at 95%: for the mean of normal data, BCa 0.942, percentile 0.932, basic 0.943. For the mean of exponential data, BCa 0.937, percentile 0.916, basic 0.904. Under the null hypothesis, Monte Carlo p-values fell at or below 0.05 in 4.5% to 5.0% of 1000 runs.

`stats_resampling_test` checks exact p-values on Student's sleep data, decimals with tied splits, a correlation and user statistics of one to three samples. It also checks Monte Carlo p-values against exact ones, bootstrap intervals against exact references, reproducibility from a seed, BCa coverage, and the conventions. The moving-block and stationary bootstraps are checked in `step5_reference_test`: on an AR(0.5) series they raise the standard error of the mean well above the iid one, as they should, and BCa with blocks is rejected. `stats_parallel_test` checks that every multi-threaded loop gives the same bits on one thread and on all: random permutations of each type and bootstrap resamples (also with `parallel` off), `parallel_analysis`, the lattice rule of `mvn_cdf` and `mvt_cdf`, the kernel density evaluations and `distances` (also against a direct double loop).

### Kernel density estimation

| What | Reference | Checks | wotan | scipy 1.10 / statsmodels 0.13.5 |
|---|---|---|---|---|
| pdf, cdf, sf, logpdf of the nine kernels, with and without weights, 1 to 250 observations, data near 0, 1e-8 and 1e6, at the data, between, on and just inside the ends of the kernels' support and in the far tails | 50-digit sums (mpmath) | 12,840 | 1.5e-15 (compact kernels); Gaussian 4e-15, and up to 1.7e-13 for values below 1e-30 far in the tails | statsmodels' `KDEUnivariate` (fft=False): 4e-15 for the Gaussian; 2.3e-13 for the tricube, whose constant 70/81 it rounds to 12 digits; near the ends of a compact kernel's support up to 6e-7 relative, and 0 where the density is 1e-20 just inside; its `cdf` integrates numerically, 8.5e-11. scipy's Gaussian on data near 1e6: 1e-8 (pdf), 3e-10 (logpdf) |
| bandwidth rules (Silverman, Scott, Sheather-Jones ste and dpi, UCV, BCV), 2 to 3000 observations, data near 1e6, 37 to 1000 bins | exact rules on the same binned counts, roots and minima to 40 digits | 198 data sets | 1.3e-14 | |
| gaussian_kde, 1 to 4 dimensions, weights, Scott, Silverman and fixed factors, data near 1e6 | 50-digit densities | 840 | 2.1e-15 (logpdf); pdf 2.7e-13 for values near 1e-165 | scipy's `gaussian_kde`: 1.5e-12 without an offset, 1e-8 for data near 1e6 (it whitens the points without centring them), logpdf 7e-11 |

Values far in the tails inherit the rounding of the standardised distance t: a relative error of about t² · 1e-16, the same for every implementation in double precision.

`stats_kde_test` checks every kernel on the first 15 eruptions of Old Faithful, the far tails and support edges, the bandwidth rules, R's published bandwidths for `rnorm(100)` after `set.seed(667478)`, `(672641)` and `(123456)` (bw.nrd 0.4040319 and bw.SJ dpi 0.5006905 to all printed digits; bw.ucv 0.4499177 and 0.5482419, bw.bcv 0.4500924 and 0.5070129 within R's search tolerance), `gaussian_kde` in 2 and 3 dimensions, the grid, draws from every kernel (Kolmogorov-Smirnov against `kde_cdf`) and invalid input. The R data were reproduced from R's Mersenne-Twister generator and inversion method; R's search algorithm (Brent's `optimize`), ported, reproduces R's printed cross-validation bandwidths from the same binned criteria.

### Generalized linear models

57 models were fitted on generated data and compared with IRLS run to convergence in 40-digit mpmath, an implementation independent of this one. They covered:
- every family, with canonical and other links (identity, log, sqrt, probit, cloglog);
- offsets, binomial trials, the negative binomial with fixed and estimated α, and models without an intercept;
- responses near 10^6;
- 25 to 120 observations and one to three predictors.

The largest relative error over coefficients, standard errors, deviances, Pearson's χ², scale, llf, AIC, BIC and α was 4.7e-14. statsmodels 0.13.5, fitted with `tol = 1e-15`, was off by up to 7.9e-8 (binomial with cloglog link) and 3e-9 for responses near 10^6.

`stats_glm_test` fits the families on published data: Dobson's counts and McCullagh & Nelder's clotting times from R's `?glm`, the budworm data and `warpbreaks`. It checks them against the 40-digit fits, and checks the DataFrame entry, the likelihood-ratio test, prediction, the summary and the conventions.

**Design matrices.** On carData's Chile survey (2700 voters, with nulls in five columns), 15 sets of terms give the same matrices as patsy 0.5.3's `dmatrix`: the names, the rows kept and every value, exactly. They cover main effects, interactions with and without their main effects, numeric by numeric and numeric by categorical terms, three-way terms, models without intercept and repeated terms. `model_matrix_new` on 300 shuffled rows, also with sex set to F and age shifted by 10, gives patsy's `build_design_matrices` exactly. `glm_from_df` with `region*sex` agrees with statsmodels' formula GLM within 3e-9 (coefficients and standard errors in standard errors, log likelihood relative). `stats_model_matrix_test` checks these, the options and `ok = false` for invalid input.

### Survival analysis

Eight datasets were compared with 50-digit mpmath implementations of the same estimators, written independently of this one:
- the leukemia, AML and Stanford heart transplant data;
- five generated sets of 120 to 400 subjects with heavy ties, up to 4 groups and 3 strata, delayed entry, and covariates near 10^6.

They covered every interval type of `kaplan_meier`, all log-rank weights with and without strata, and Cox fits with both ties methods. The largest relative error was 7.9e-16 for the Kaplan-Meier tables, 1.4e-15 for the log-rank statistics and 4.6e-15 for the Cox results (coefficients, standard errors, partial likelihoods, the three tests and the baseline hazard). The concordances are checked as exact fractions under R's rule, and against R's printed counts for `lung` (exact to 1e-15).

statsmodels 0.13.5 agrees to 1e-14 on ordinary data. With covariates near 10^6 its `PHReg` does not centre them: its standard errors were off by 1.3e-4 and its coefficients by 2.5e-9. Its `baseline_cumulative_hazard` reports H₀ just before each event time (H₀(t−)), so its values are shifted by one event time against R's `basehaz` and the values here.

The restricted mean survival times reproduce the printed output of survRM2's vignette for the Mayo PBC trial (τ = 10 years; RMSTs 7.146 and 7.283, difference −0.137 with interval −0.939 to 0.665). At τ = 5, 10, 12 years and the default τ, they agree within 5.3e-15 with a 50-digit implementation that integrates the exact Kaplan-Meier curve piece by piece. `concordance_index` equals a brute-force count over all pairs, with tied times and scores, delayed entry, weights and strata.

`stats_survival_test` checks R's printed results for the AML and leukemia data and the 50-digit values on the leukemia, heart transplant and a generated stratified set. It also checks the DataFrame entries, prediction, the summary and the conventions.

### Linear mixed models

17 fits were compared with an independent implementation in 50-digit mpmath. It evaluates the marginal likelihood with a dense Cholesky factorisation of each group's covariance matrix and optimises it by Newton steps until the gradient is below 1e-22. The fits covered:
- the dietox data with a random intercept and with a random slope, REML and ML;
- generated data with unbalanced groups (1 to 15 observations), values near 10^6, one to three random effects with correlated slopes, a random slope without random intercept, no fixed intercept;
- variances on the boundary 0 (identical groups, and a third random effect whose variance is 0).

Coefficients, standard errors, scale, the random-effects covariance, llf, AIC and BIC agreed to 4e-14 at worst. Random effects and fitted values agreed to 1e-14, except for responses near 10^6. There the random effects carry the rounding of the intercept, about 1e-10 in absolute terms.

statsmodels 0.13.5's `MixedLM`, with the best of its optimisers (lbfgs, bfgs, cg, Nelder-Mead then bfgs), stops short of the optimum:
- **Variances:** off by 2e-6 to 1e-4, and by 4e-4 to 3e-2 when a variance lies on the boundary 0.
- **Log-likelihood:** agreed to 4e-10, and to 8e-6 with a variance on the boundary.
- **Standard errors of the fixed effects:** up to 0.8% larger, 3% with a variance on the boundary. They come from the inverse of the full information matrix, including the variance parameters. At statsmodels' own estimates, σ²(XᵀV⁻¹X)⁻¹ agrees with the values here, which follow lme4's convention.

The dietox fits agree with lme4's printed results to the digits shown, up to the precision of lme4's optimiser (the slope covariance 0.2938323 against 0.2938321 here).

`stats_mixed_test` checks the dietox fits and four generated designs against the 50-digit references with a tolerance of 1e-9. It also checks lme4's printed dietox values, the DataFrame entry, prediction, the likelihood-ratio test, the summary and the conventions.

### Generalized linear mixed models

10 fits were compared with an independent implementation in Python (NumPy and SciPy) of the same approximations:
- **Laplace:** each group's mode found by Newton steps, with the log determinant from the Fisher weights, as in lme4.
- **Adaptive Gauss-Hermite quadrature:** around the same mode.

The reference optimises the deviance by BFGS and Newton steps. Its standard errors are the β block of twice the inverse of a Richardson-extrapolated Hessian of the deviance in (θ, β). The fits covered:
- R's cbpp (binomial with trials): Laplace, 5 and 25 nodes;
- mlmRev's Contraception (1934 women in 60 districts): random intercepts with the logit, probit and cloglog links, and a logit random intercept with an urban slope;
- MASS's epil (Poisson, 59 patients): Laplace, 9 nodes, and a random intercept with a slope.

Agreement, worst case:

| Quantity | Relative error |
|---|---|
| Fixed effects | 2.8e-8 |
| Random-effects covariance | 3.8e-9 |
| Log-likelihood | 2.7e-15 |
| Standard errors | 1.7e-6 |

The standard errors are limited by the finite differences of the reference; across step sizes the values here are stable to 1e-11. For probit and cloglog, the reference was Newton-polished from the estimate here. There its gradient was already zero (7e-8 in scaled units), and the polish moved the estimates by at most 3e-9.

With 25 nodes, the cbpp log-likelihood equals the exact marginal likelihood (an adaptive integral over each herd with SciPy's `quad`) to 14 digits.

lme4's printed cbpp fit agrees within its optimiser's tolerance: estimates within 1e-3, the herd variance 0.4123 against 0.4125 here, AIC 194.1 and BIC 204.2. Its printed standard errors (0.2312 to 0.4220) are about 1% smaller than the values here. They treat θ as known. The values here are the β block of the inverse of the full Hessian, which includes the uncertainty of θ; this is lme4's `vcov` with `use.hessian = TRUE`.

When the groups are also a fixed effect, θ goes to 0 (4e-44) and the estimates, standard errors and log-likelihood equal those of `glm` to 1e-11.

`stats_glmm_test` checks the 10 reference fits (estimates to 1e-7, standard errors to 3e-6) and the exact cbpp integral. It also checks lme4's printed cbpp fit, the boundary case, `glmm_from_df`, prediction, the likelihood-ratio test and invalid input.

### Power analysis and noncentral distributions

1,785 values of the noncentral t, chi-squared and F distributions were compared with 50- to 700-digit references computed with mpmath:
- **What was compared:** pdf, cdf, sf, ppf, isf, mean and variance.
- **Where:** in the centre and in the tails down to 1e-200, and for the t out to |t| = 10^6 and quantiles near ±10^285.
- **Parameters:** t with 0.7 to 10^5 degrees of freedom and noncentrality from −20 to 38, and t densities with the noncentrality far above t (1000 at t = 40 and 200, 40 at t = 2), where the integrand is a narrow peak; chi-squared and F with noncentrality up to 10^4.
- **References:** the t from Lenth's series and the closed form of its density with Kummer's function, a computation independent of the library's integral; chi-squared and F from Poisson mixtures of mpmath's incomplete gamma and beta functions, and the chi-squared density from its Bessel form. The quantiles were checked by substituting them into the high-precision tails.

| | wotan | scipy 1.10 |
|---|---|---|
| noncentral t | 8.9e-14 | 5.3e-8 for a cdf of 1e-9; NaN densities at df = 1000 and where the noncentrality far exceeds t; tails below 1e-15 wrong or 0 (3.9e-45 for 6.4e-118) |
| noncentral chi-squared | 8.1e-14 | 4.1e-13; 0 for lower tails near 1e-220 |
| noncentral F | 7.3e-14 | 3.6e-11 (density); 0 for lower tails near 1e-207 |

512 powers and solutions were compared with 40-digit mpmath computations, which also solve for the critical values. They cover every test, alternative and size ratio, with powers from 1e-66 to nearly 1. Solutions were checked by substituting them into the high-precision power. The largest relative errors:

| | wotan | statsmodels 0.13.5 |
|---|---|---|
| power, t tests | 4.0e-14 | 7.6e-9 for a power above 1e-3 (scipy's noncentral t); 0 or 1.1e-16 for powers of 2.9e-18 and 4.4e-17 |
| power, z, ANOVA, chi-squared, F | 2.1e-14 | 1.1e-13 |
| solved sample size, effect size, alpha | 1.0e-14 | 4e-5 (its root finder's tolerance) |

statsmodels 0.13.5 has two further problems:
- `GofChisquarePower` ignores `ddof`: it always uses n_bins − 1 degrees of freedom.
- `FTestPower` uses its `df_num` as the denominator degrees of freedom and `df_denom` as the numerator. `power_f_test(f, df_num, df_denom)` equals statsmodels' `FTestPower().power(f, df_num = df_denom, df_denom = df_num)`.

The log-rank powers and solutions (both methods, unequal allocation, one- and two-sided) agree with 40-digit mpmath closed forms and roots within 6.3e-16. Schoenfeld's 379.35 events for a hazard ratio of 0.75 at 80% power is gsDesign's `nEvents` result.

`stats_power_test` checks 45 distribution values, 17 powers and 10 solutions against these references with a tolerance of 1e-12, and the conventions, draws and effect sizes.

### Effect sizes and equivalence tests

277 effect sizes were compared with references computed with mpmath at 25 to 40 digits. The references solve for the ends of each interval with the noncentral t from its integral, the noncentral F and χ² from their Poisson mixtures, and the noncentral hypergeometric distribution summed exactly.
- **Standardized mean differences (65):** Cohen's d, Hedges' g and Glass's Δ on samples of 3 to 1400 values, with data near 1e6 and effects up to d = 5.
- **Proportion of variance (78):** η², ω² and ε² for F from 0.3 to 60.
- **Cramér's V (14):** with and without the bias correction.
- **2 x 2 tables (120):** odds ratios, risk ratios and risk differences, with zero cells.

All are within 2.4e-14. Two published results agree:
- **R's effectsize** gives d = -1.48 [-2.27, -0.67] for mtcars.
- **R's fisher.test examples** (tea tasting, convictions) agree to within R's tolerance.

R finds the ends of these intervals with `optim` or `uniroot`, to about 1e-5 or 1e-4 relative; wotan solves them to full precision. statsmodels' `Table2x2` and `confint_proportions_2indep` agree with the references to 1.5e-15.

65 equivalence tests (t, z, exact binomial, and two proportions by the score, Wald and Agresti-Caffo tests) agree with 50-digit references within 8.6e-14. For the score test, the references maximize the likelihood under each bound directly.

statsmodels 0.13.5 gets `tost_proportions_2indep` wrong in two ways:
- **The p-value.** It returns the smaller of the two one-sided p-values as the TOST p-value, instead of the larger.
- **The score test.** Its Farrington-Manning cubic has the count of the second group where the formula needs its size. Its constrained estimates, and so its p-values, are therefore wrong for nonzero bounds: by 1e-4 relative for 500/1000 against 520/1000, and by up to 70% in small samples.

Elsewhere statsmodels agrees to 7e-10, the accuracy of scipy's t distribution. `stats_effect_size_test` checks all of these with a tolerance of 1e-12.

### Stratified 2 x 2 tables

56 Cochran-Mantel-Haenszel and Breslow-Day results were compared with 40-digit mpmath values. The exact distributions were convolved in exact arithmetic. The data cover 7 sets of strata: large counts, strong associations, a stratum with an empty column, and a sum of deviations below ½, where the correction is not applied.
- **Accuracy:** all are within 4.3e-14.
- **R's mantelhaen.test** examples, penicillin in rabbits and UCBAdmissions, agree. So does the Breslow-Day test of DescTools on UCBAdmissions.
- **statsmodels' StratifiedTable** agrees within 4e-14, but it always subtracts the continuity correction. `stats_effect_size_test` checks these results too.

### Robust statistics

193 values were compared with 40-digit mpmath computations on the definitions of R's WRS2, MASS and robustbase. Qn and Sn were computed by brute force over all pairs, and the M-estimators were solved to 40 digits.
- **Data:** normal data, gross outliers, t with 2 degrees of freedom, values near 1e6, integers with many ties, n = 5 and n = 2000, and every n from 2 to 13 for the finite-sample corrections of Qn and Sn.
- **Accuracy:** all are within 2.8e-14.
- **scipy and statsmodels:** scipy's `trim_mean`, `ttest_ind(trim = ...)` and `median_abs_deviation`, and statsmodels' `qn_scale`, agree with the references within 6e-15.

`stats_robust_test` checks these values with a tolerance of 1e-12. It also checks that Qn and Sn equal the order statistics of all 1.1 million pairs of 1500 values with ties.

### Meta-analysis

Every result was compared with 40-digit mpmath computations on the definitions of R's metafor. The references solve each estimator of τ² and each Q-profile bound to 40 digits, and compute the traces of the meta-regression with explicit matrices.
- **Meta-analyses (228):** 14 data sets (BCG as risk and odds ratios, CLASP, Normand, Molloy, Raudenbush, Hackshaw, estimates near 1e6, a dominant study, 300 studies, no heterogeneity, equal estimates, 2 studies and 1), every estimator with z and Knapp-Hartung tests. All are within 3.2e-14.
- **Meta-regressions (161):** 10 designs, among them dummy moderators, models without intercept and estimates near 1e6, with predictions. All are within 4.3e-13; the worst is the BCG model on latitude and year, whose design is ill-conditioned.
- **Subgroups (16), effect sizes and Mantel-Haenszel and Peto analyses (67, with 1,038 values), small-study effects (64):** within 1.7e-15, 1.1e-13 and 1.5e-14.

The published results agree to the digits printed: metafor's tests and analysis examples (BCG, DerSimonian and Kacker's CLASP table, Raudenbush 2009, van Houwelingen 2002, Rothman 2008, Egger 2001) and Stata's `metan` on BCG. The exceptions come from metafor's tolerances, and the 40-digit references side with wotan:
- **CLASP, maximum likelihood:** metafor's τ = 0.0023 is where its iteration stops; the estimate is τ² = 0.
- **BCG, DerSimonian-Laird:** the lower bound of I² is 81.9206, not 81.9177.
- **van Houwelingen's meta-regression:** R² is 98.6780, not 98.6691, since R² magnifies the error of the small τ² = 0.0040.

statsmodels 0.13.5's `combine_effects` does not truncate the DerSimonian-Laird τ² at 0, so with little heterogeneity its estimate moves (by 6% on one of the data sets above) and I² can be -∞. Its Q loses digits for estimates near 1e6 (152.125 instead of 152.233), and its Paule-Mandel iteration stops at about 1e-6. Elsewhere it agrees to 4e-16.

`stats_meta_test` checks all of these with a tolerance of 1e-12.

### Multivariate statistics

- **Normal and t probabilities (449 cases):** bivariate (correlations -0.999 to 0.9999, tails down to 1e-222), trivariate, one-factor designs of up to 10 variables, t with 1 to 10,000 degrees of freedom, singular correlations and block-diagonal designs. The references are mpmath integrals of 20 to 90 digits: Plackett's identity, a positive single integral for bivariate tails, one-factor integrals and chi mixtures for t. Every quadrature result is within 1e-12, and probabilities below the smallest double are 0. The lattice rule converges to the references (errors of 3e-9 at a tolerance of 1e-8); its error estimate is exceeded by at most a factor of 2.1, as is usual for this 3.5-standard-error rule. On 60 random normal and t problems of 2 to 10 variables, many with nearly singular correlations (smallest eigenvalues down to 1e-4), the error estimate covered the true error in every case (median ratio 0.2). The references there are scrambled Sobol integration in two variable orders, scipy's `mvndst` and Monte Carlo. scipy's `mvndst` (Genz's Fortran) combines its batches by their estimated variances. On the correlation with smallest eigenvalue 0.012 and the box |x_i| ≤ 3.5, it returns 0.998402 at 10⁶ points with an estimated error of 3.2e-5, where the probability is 0.9981822; wotan gives 0.998197 with an estimated error of 4.6e-5 at 783,360 points.
- **Hotelling's T² (240 cases):** statsmodels 0.13.5's tests agree within 3e-12, Krishnamoorthy-Yu within 5e-14 of the published formula, and with one variable SciPy's Welch test within 1e-12. scipy's `t.isf` is off by up to 4e-9 (mpmath confirms wotan's quantiles to 6e-16). statsmodels' simultaneous intervals are narrower by exactly sqrt((n - 1) / n), as described above.
- **MANOVA and Box's M (56 cases):** Pillai, Wilks and Roy agree with statsmodels within 5e-12, the Hotelling-Lawley F with R's formula within 1e-12, and Box's M with statsmodels within 3e-14. For one variable all four F tests equal the one-way ANOVA within 2e-14. statsmodels' F p-value for Box's M is off by 7e-10 when the denominator has a million degrees of freedom (mpmath sides with wotan).
- **Normality and sphericity (88 cases):** Mardia, Henze-Zirkler, Royston, Shapiro-Francia and Bartlett's sphericity test agree with ports of R's MVN 6.3 and nortest code and with statsmodels within 1e-11, and within 5e-10 for p-values from 1e-29 down to 1e-160. With scipy's single-precision Shapiro-Wilk, Royston's H differs by 3e-4, which comes from scipy's W.

`stats_multivariate_test` checks these against 30-digit evaluations of the formulas, with a tolerance of 1e-12.

### Quantile, robust, ordinal and multinomial regression

- **Quantile regression (108 cases):** the references are HiGHS linear-programming solutions polished to the exact optimal vertex with 40-digit arithmetic and certified optimal, and R's `summary.rq` standard errors (from the quantreg 5.97 source) evaluated in mpmath. n from 15 to 3,000, tau from 0.05 to 0.95, weights, no intercept, data near 1e6, tied data. The coefficients are exact; objectives, standard errors and p-values agree within 4e-15, intervals within 4e-14. 2,000 random designs with heavy ties all reach the optimum. R's published `barro` fits (quantreg's tests) agree to their 8 digits. The rank-inversion intervals (`.Rank`) were compared on 55 fits (Engel at five quantiles, random designs with 15 to 400 rows and up to 6 columns, heavy-tailed and heteroscedastic errors, ties, weights, a non-unique fit, `rank_nid`) with R's Fortran `rqbr` compiled from the quantreg 5.97 source: they agree within 1.5e-14. With R's Engel table in the quantreg vignette they agree to its 5 decimals. Rebuilding the intervals from the definition, with restricted fits by HiGHS, rank scores from its dual solution and the test statistic followed outward by bisection, agrees within 6e-10, the precision of that bisection. scipy 1.10's `t.ppf` is off by up to 7e-10 at around 50 degrees of freedom (`t.ppf(0.95, 44)` = 1.6802299754 against 1.6802299766). Intervals computed with it differ from R's, whose `qt` is accurate, as wotan's t quantile is. statsmodels' `QuantReg` reweights least squares and is 1e-9 to 3e-7 from the minimum.
- **Robust regression (72 cases):** all four ψ functions, the three scale equations and the five covariances, against 40-digit solutions of the estimating equations reached from the same reweighting path. Agreement within 2.4e-15; statsmodels' estimates within 3e-9, the limit of its stopping rule. On `stackloss`, SAS's published values agree to their 4 decimals. R's `MASS::rlm` values differ by up to 9e-5: replaying MASS's iterations with its 1e-4 stopping rule reproduces R's printed values to 1e-8, so R reports a point short of the solution.
- **Ordinal regression (35 cases):** all five links, 2 to 6 categories, weights, offsets, thresholds only, data near 1e6. Against 50-digit maxima, coefficients, standard errors and probabilities agree within 4e-14 and the likelihoods within 3e-15. R's published `polr` fits of `ologit_ucla` are up to 6e-4 from the maximum (their log-likelihood is 3e-7 lower); statsmodels' `OrderedModel` with a strict tolerance agrees with wotan to 1e-7.
- **Multinomial logit (12 cases):** against 50-digit maxima within 3.2e-14. Stata 11's `mlogit` on `anes96` (944 observations, 7 categories, 36 coefficients) agrees to its printed digits: standard errors within 5e-9, the log-likelihood within 4e-11. With two categories both `polr` and `mnlogit` equal the logistic GLM.

`stats_regression_test` checks these against the references and published values, with a tolerance of 1e-12 for the references.

### Count, censored, bounded, survival and clustered regression

The references maximize the textbook likelihood in 60-digit mpmath, with derivatives by central differences (step 1e-20, exact to about 1e-35), so they are independent of wotan's derivative formulas. They start from a multi-start scipy search for the global maximum.

- **Zero-inflated and hurdle models (46 cases):** all three count distributions, all five zero links, weights, both offsets, data near 1e6. Coefficients agree within 5e-13 and standard errors within 2e-13; the largest errors come from ill-conditioned fits, such as a nearly separated zero part. Stata's zero-inflated Poisson fits of `randhie` (20,190 observations; logit, probit and offset), from statsmodels' test results, agree to their printed digits. The NMES hurdle negative binomial in pscl's vignette differs by up to 1.4e-6 from its 6 printed decimals: the 30-digit gradient is 0.1 at pscl's values and 1.5e-11 at wotan's, so pscl's BFGS stops short. The vignette's Table 2 hurdle and zero-inflated fits agree to their 3 decimals.
- **Tobit and beta regression (40 cases):**
  - Coverage: all censoring types, all links, precision regressors, both informations, φ from 0.6 to 5e4, data near 1e6.
  - Against the references: coefficients within 7e-14, standard errors within 4e-13, log-likelihoods within 3e-15. At φ = 5e4 the rounding of the data alone moves φ by about ε√φ, which bounds the agreement there.
  - R's betareg fit of the methylation data, stored at full precision in statsmodels' tests: log-likelihood, AIC, BIC, null log-likelihood and LR test within 4e-14; coefficients and standard errors to R's 9 printed digits.
  - FoodExpenditure (betareg) and AER's `Affairs` Tobit fits agree to their printed digits.
- **Parametric survival (36 cases):** all six distributions; right, left and interval censoring; strata, weights, offsets, fixed scales, data near 1e6. Coefficients and standard errors agree within 2.4e-15 and log-likelihoods within 4e-16. Fourteen survreg fits from the survival package's own test outputs agree to their printed digits, including per-stratum scales, interval and weighted interval censoring, and a SAS comparison. R's quantile predictions for the motor data agree to 1e-7, the limit of survreg's stopping rule.
- **GEE (30 cases):** against R gee's estimating equations solved at 40 digits with general matrix inverses; six families, four correlations, three covariances. Coefficients agree within 5e-14, standard errors within 3e-15. R gee's fits stored in statsmodels' tests agree within 2e-13 (R's tolerance 1e-8) and 1e-7 (R's default tolerance 1e-3), including its AR(1) estimator. statsmodels' GEE at a strict tolerance agrees within 9e-15 for all three covariances. statsmodels computes in the uncentred design, and with predictors near 1e6 its standard errors lose about three digits.

`stats_regression_more_test` checks these against the references (tolerance 1e-12) and the published values. The NMES hurdle model uses tolerance 2e-6 because of pscl's early stop.

### Survival analysis II

The references are 60-digit mpmath implementations written from the definitions: risk sets found by brute force for every event time, and cmprsk's Fortran loops for its variances and Gray's test. They are independent of wotan's single-sweep algorithms.

- **(start, stop] Cox fits (25 cases):** delayed entry, time-varying rows, integer and fractional weights, strata, heavy ties, both tie methods, covariates near 1e6. Coefficients, standard errors, likelihoods, the three tests, concordance and baseline agree within 5.3e-15. R's own test outputs agree to their printed digits: Kalbfleisch and Prentice's six models for the Stanford heart transplant data, the weighted `testw1` fits, `ovarian` with strata, and the Andersen-Gill fit of `bladder2` with its robust standard errors and robust score test. The concordance of `lung` with `ph.ecog` equals R's printed counts (8392, 4258, 7137) to 1e-15.
- **Nelson-Aalen (6 cases):** both tie methods, all interval types, delayed entry: within 3.7e-15.
- **Residuals and `cox_zph` (18 cases):** every residual type, collapsed residuals, the robust variance and robust score test, and all four transforms agree within 2.4e-14, relative to the size of each residual vector. A `cox_zph` statistic that is nearly 0 (2e-12) is limited by the cancellation in its score: absolute error 4e-22. R's weighted residuals (`testw1`, and `testw3` with its rows collapsed per subject) agree to their printed digits. So do the closed forms of R's `zph` test for Breslow and Efron ties, the identity and log transforms, a start time of 0 and doubled strata, which agree to 1e-15.
- **Cumulative incidence and Gray's test (8 cases):** groups, strata, three causes, ρ from 0 to 2: within 6.6e-14. The largest errors are in cmprsk's variance formula, which subtracts nearly equal terms. cmprsk's own test outputs agree to their 7 printed digits: incidence tables with variances, and eight Gray statistics with strata, missing groups and subsets. Their data were rebuilt with R's `RNGversion("1.6.2")` generator, reimplemented in Python, which reproduces them exactly.
- **Fine-Gray (8 cases):** the cause of interest 1 or 2, three causes, no censoring, covariates near 1e6. Coefficients, sandwich and model standard errors, pseudo likelihoods and baseline agree within 6.1e-16. The reference forms the sandwich with cmprsk's O(n³) nested loops; wotan's sums give the same in O(n p) after sorting. cmprsk's `crr` fits on its test data agree to their 4 printed digits.
- **Identities:** whole-number weights equal repeated rows (Breslow ties). Splitting rows into (start, stop] pieces changes nothing, including the residuals collapsed per subject and `cox_zph`. Fine-Gray without competing events equals Cox with Breslow ties and the robust variance. The incidences of all causes and the Kaplan-Meier survival add to 1.

100,000 rows with 5 covariates fit in 0.15 s (0.2 s with entry times, 0.3 s with the robust variance). `cox_zph` takes 0.2 s, the cumulative incidence with Gray's test 0.025 s, and Fine-Gray with 4 covariates 0.1 s.

`stats_survival_more_test` checks these against the references (tolerance 1e-12) and R's printed values (half a unit in the last printed digit).

### Smoothing

Where possible the reference is R's own code: R's C and Fortran for `loess` and `smooth.spline`, and the `gam` package's Fortran. scikit-misc ships the netlib loess code. The R sources of `smooth.spline` and of the `gam` package were compiled here and driven from Python as R drives them. Independent 40-digit implementations written from the algorithms check the numerics, and R's published outputs anchor both.

- **lowess:** R's outputs (statsmodels' R result files, R's regression tests) agree to 1.3e-14.
- **loess (186 cases):** 1 to 4 predictors, every option, weights, robustness iterations, predictions with standard errors.
  - Against the 40-digit port (78 cases), the largest relative error is 9e-12, in robustness weights near the biweight's cutoff.
  - Against scikit-misc (108 cases): 3.7e-13.
  - The published netlib test outputs for the gas data, anova included, agree to their printed digits. The `madeup` example agrees to 3e-6, because its data file is rounded; on the same rounded data wotan and the netlib code agree to 3e-14.
- **bs / ns / spline_design:**
  - R's `bs` vectors (patsy's test data, 20 digits) agree to 1.6e-15.
  - bs and ns against a 40-digit Cox-de Boor and Householder reference: 2.2e-15, including extrapolation, ties and x near 1e4.
  - `spline_design` with derivatives, repeated knots and `outer_ok`: 3e-16.
- **smooth_spline (182 cases against R's compiled code):**
  - With spar or λ given, the fit, leverages, coefficients and criteria agree to 1e-11. wotan and R are equally accurate against a 40-digit dense solve of the penalised fit (1.5e-11 and 1.4e-11); both lose digits alike at extreme λ.
  - When spar is searched, wotan takes the same number of Brent iterations as R. It ends within 4e-6 of R's λ, the rounding noise of a flat criterion.
  - Only degenerate searches take a different path: GCV with 12 or fewer points, where df → n gives 0/0, and settings where the GCV denominator crosses 0. R's own tests note these are platform-dependent.
  - The 127 values R prints in its examples (cars, y18) agree to every printed digit.
- **gam (45 cases against the package's compiled Fortran):** within 1e-8, with the same local scoring iterations. The package's published test results (`gam-results.RDS`: the kyphosis and `gam.data` fits, the summary tables, predictions at new data) agree within 3e-10.
- **Banded Cholesky kernels** (`linalg`): the in-band inverse agrees with the closed form for second differences to 5e-15, and with a dense inverse to 2e-16.

lowess on 100,000 points takes 0.15 s, and loess 0.06 s with 1 predictor or 0.28 s with 2. bs/ns with 10 df take 0.015 s. `smooth_spline` takes 0.12 s by GCV, or 0.5 s with a knot at every point. `gam` takes 0.37 s for a Gaussian model with one smooth, and 1.6 s for a binomial model.

`stats_smoothing_test` checks these against the references: tolerance 1e-10 for loess and for smoothing splines with λ given, the search's 1e-6 for searched spar, 1e-7 for gam, and half a unit in the last printed digit for R's printed values. `linalg_kernels_test` checks the band kernels.

### Descriptive statistics

- **Quantiles:** a line-by-line port of R's `quantile.default` in double precision is the reference, and wotan agrees with it bit for bit on all nine types (19,900 values with ties, an offset of 10⁶, infinities and p = k/n). R's regression test PR#16672 (quantiles never decrease in p) passes for every type. numpy 1.23 differs in two places: for type 2 it does not average at p = k/n when n · p is not an exact integer in floating point, and its type 3 is wrong (the median of 1 to 5 is 3 where R and SAS give 2).
- **Skewness, kurtosis and their standard errors:** within 6e-14 of 50-digit mpmath for all three estimators, with an offset of 10⁶ included; scipy loses 1.6e-9 and pandas 1.4e-8 there.
- **Weighted means and variances, `describe`:** within 3e-16 of 50-digit mpmath and the exact order statistics.

### Regression diagnostics, nonlinear least squares and model selection

- **Influence measures (52 GLMs, every family and link, trials, offsets, estimated α):** against IRLS in 50-digit mpmath with R's definitions, within 4e-11. That is the floor set by rounding the coefficients to double precision, for tiny residuals; with a response near 10⁴ it is 1.8e-10. For linear models DFBETA and σ without the observation agree with exact leave-one-out refits to 1.3e-14 and 2e-16. R's published example (stats-Ex.Rout.save) agrees completely: the 250 DFBETAS of the LifeCycleSavings regression, the influential rows and their flags, PRESS = 798.939, and Irwin's Cook's distances. statsmodels' DFBETAS lose 9e-6 with a response near 10⁴.
- **Deviance residuals:** the unit deviances of the binomial, Poisson, negative binomial and gamma families are computed without the cancellation of their two terms when y is near μ; the textbook form loses up to 1e-9 there.
- **VIF and GVIF:** within 9e-16 of the inverse correlation matrix and car's determinant formula in mpmath.
- **nls:** the NIST StRD nonlinear regression problems from both of their starts, with numerical and analytic Jacobians: every fit that converges agrees with the certified parameters, standard errors, residual sum of squares and residual standard deviation to at least 9.2 digits, typically 10.5 to 11. BoxBOD from its first start is reported as not converged (R's `nls` and MINPACK fail too); MGH10 from its first start, where R's `nls` fails, is solved. Lanczos1 has a residual sum of squares of 1.4 · 10⁻²⁵, which double precision gives to about 3 digits, though its parameters are correct to 10.6. R's published examples agree to their printed digits: DNase1, the weighted Puromycin fit, and the BOD profile (to R's profile tolerance). MASS's wtloss profile limits agree within 5e-5, the error of R's spline interpolation; the exact limits satisfy τ = t quantile to 1e-9 when checked by independent scipy refits.
- **Model selection:** R's published `drop1` and `add1` tables (glm.D93, swiss), `extractAIC` values and MASS's two birthwt `stepAIC` paths (one with 28 interaction terms and 2 squares as candidates) agree in every printed digit: 74 values. `glm_extract_aic` matches R's family AIC formulas (scipy densities) to 2e-16 for every family, and the paths of forward, backward and BIC selection match a brute-force search.

### Inference on fitted models

- **Predictions:** `glm_prediction` agrees with 50-digit mpmath (IRLS to convergence, the delta method) within 3e-13 on 19 fits: every family, offsets, weights, intervals that cross the edge of the link's domain. `nls_prediction` agrees within 5e-15 with analytic and 6.3e-13 with numerical gradients. statsmodels' `get_prediction` agrees within its own fit tolerance (1.6e-8); scipy 1.10's t quantile, which statsmodels uses, is off by 1.7e-9 at the 90% level.
- **Robust covariances:** against mpmath sandwiches (81 cases: every family and link, every covariance type and cluster adjustment, `nls` with zero weights) within 7.6e-13, the coefficient tables within 1.3e-11. R's sandwich package agrees to its printed digits on PublicSchools (classical, HC0, HC3), Investment (Newey-West) and PetersenCL (clustered, with Stata's `regress` and `brl` values). On sandwich's InstInnovation example (a clustered Poisson model with 147 coefficients) wotan differs from the printed standard errors by 4e-7: R evaluates the sandwich with the working weights of its last IRLS iteration, one step behind the coefficients; at the converged fit wotan agrees with an independent computation to 2e-13. statsmodels agrees to 2.4e-15 for canonical links. `analytics`' robust OLS gives bit-identical results through `sandwich_cov`.
- **Wald tests and contrasts:** Wald and term tests within 3e-14 of mpmath with a pseudo-inverse and of statsmodels' `wald_test`, estimates and standard errors within 2.5e-15, the eight `p_adjust` methods within 4e-15 of statsmodels' `multipletests`, intervals within 2.6e-13. Single-step p-values agree with exact integration for two contrasts (2.5e-9, the reference's accuracy) and within 9e-5 with scipy's multivariate normal and Monte Carlo for larger and singular sets. multcomp's published warpbreaks example agrees within its own Monte Carlo error of 1e-3, and with the exact Tukey values (`TukeyHSD`'s digits) to 2e-4; its one-sided example with contrasts of correlation -1 gives its 0.0232. Tukey p-values agree with scipy's studentized range wherever scipy is not 0 (below about 1e-17).
- **Marginal means:** the reference grids equal a brute-force enumeration of every combination of levels to 4e-16, the means and intervals agree with mpmath within 1e-13. emmeans' published pigs examples (means, standard errors, intervals and Tukey pairs) agree to their printed digits.
- **Power transformations:** against mpmath (17 cases: both families, λ from -50 to 50, data near 10⁻⁸ and 10⁶, linear-model designs) the maximum-likelihood λ within 8.7e-12, the log-likelihood within 1.9e-11, the transformations within 8.5e-14 and the interval limits within 1.7e-9. scipy's and sklearn's λ agree within 3e-8, the tolerance of their Brent searches; for data near 10⁶ scipy's variance loses all precision (it reports λ = -1855). Box and Cox's poison data give -0.7502 (their -0.75); car's Wool example -0.05915, where car prints -0.0592 because its optimizer stops short.

`stats_inference_test` checks predictions, covariances, hypotheses and transformations to 1e-9 or better against these references (Tukey p-values to 1e-7 against scipy), and the published sandwich, multcomp, emmeans, Box-Cox and car values to their printed digits.

### Multivariate statistics II

- **Principal components:** standard deviations, loadings and scores within 3e-15 of 30-digit mpmath singular value decompositions (correlation and covariance, princomp's divisor, no centring, n < p with an orthonormal completion of the null components); `pca_from_cov` within 8e-16 of mpmath eigen decompositions. R's `prcomp(USArrests, scale. = TRUE)` agrees to its printed digits. Data offset by 1e8 keep scores accurate to 1e-9 of their size: the mean itself is a double (R has the same limit).
- **Rotations:** at R's eps 1e-5, a port of R's `varimax` and `promax` gives the same loadings, rotation matrices and factor correlations within 5e-16 and the same iteration counts. At the default eps 1e-14 they agree with the port run to convergence within 6e-13; varimax and quartimax reach statsmodels' GPA criterion within 2e-15 and equamax its Crawford-Ferguson criterion (κ = k/2p) within 1e-13.
- **Factor analysis:** the uniquenesses satisfy the optimality conditions with a 30-digit gradient below 3e-12, and agree within 1e-12 with the optimum polished by a Newton step; loadings, rotations, factor correlations and scores agree within 7e-13, the test within 3e-13, and the objective is never above scipy's L-BFGS-B at its tightest settings. R's `?factanal` example agrees to its printed digits (the loadings with R's eps 1e-5), statsmodels' `Factor(method = "ml")` within its optimizer's 1.4e-6.
- **Fit indices, factor retention, omega:** RMSEA with its interval, TLI, CFI, BIC and the null χ² within 9e-15 of 40-digit mpmath evaluations at the polished optimum (the interval ends from a 40-digit noncentral χ² series); on 19 692 Big Five answers and 1 to 8 factors within 2e-10 of statsmodels' ML fits (its optimizer's precision). MAP within 5e-15 of mpmath, and within 1.3e-13 of residualising the 19 692 x 50 Big Five answers on their component scores; the parallel analysis eigenvalues within 3e-14 of mpmath, and the simulated means within 2 standard errors of 20 000 numpy runs. Omega within 1.2e-13 of 40-digit likelihood fits polished by Newton steps, and within 4e-10 of an independent BFGS fit on the Big Five scales.
- **Canonical correlation:** correlations, coefficients and structure correlations within 1e-15 of 30-digit mpmath; the Wilks, Bartlett and Rao tests within 3e-13. R's `cancor(LifeCycleSavings)` agrees to its printed digits. statsmodels' `CanCorr` agrees within 4e-16 when both sets have the same number of variables; otherwise its Rao F is off (see section 40).
- **Discriminant analysis:** a port of MASS's `lda` and `predict.lda` agrees within 1e-14 (coefficients) and 5e-15 (posteriors), sklearn's posteriors within 4e-15. R's `lda(Species ~ ., iris)` agrees to its printed digits.
- **Clustering:** merges, orders and heights identical, bit for bit, to a transcription of R's `hclust.f` on 27 trees (all eight methods, many ties, members); scipy's linkage, cophenetic distances and partitions agree except where tied dissimilarities let the two break ties differently. `distances` equals scipy's `pdist` and R's definitions exactly.
- **Reliability:** ports of psych's `alpha` and `ICC` (with 40-digit F and normal quantiles) agree within 1.3e-14; Shrout and Fleiss's example gives psych's published ICCs, F tests, p-values and intervals.

`stats_multivariate_more_test` checks these against the same references with tolerances from 1e-9 (factor analysis) to 1e-14 (clustering), and the published R, MASS and psych values to their printed digits.

`stats_descriptive_test` checks quantiles bit for bit and the moments to 1e-12; `stats_diagnostics_test` checks influence measures to 1e-9, NIST problems to 9 correct digits, and the published R and MASS values to their printed digits.

### Trends, change points and extremes

- **Mann-Kendall, Sen, Pettitt:** S, its variance, z, p and tau, Sen's slope with its 95% and 90% intervals, and Pettitt's statistic, change point and p-value agree within 3e-15 with a line-by-line Python port of R's `trend` package (`mk.test`, `sens.slope`, `pettitt.test`) on R's `Nile` and on Potsdam's annual maximum temperatures; pymannkendall agrees as well. S equals its O(n²) definition on series with many ties, and tau and the uncorrected p-value equal `kendall`'s tau-b and asymptotic p-value against time.
- **Hamed-Rao:** the variance factor, z and p within 3e-15 of a port of R's `modifiedmk::mmkh` and of pymannkendall's `hamed_rao_modification_test`.
- **Seasonal Mann-Kendall:** the totals and every season's S, p-value and Sen slope on R's `nottem` within 2e-15 of a port of `trend::smk.test` and of pymannkendall's `seasonal_test`.
- **Return levels:** on Port Pirie, the level within 1e-14 of 40-digit mpmath, the delta-method standard error within 3e-12 (the fit's numerical Hessian), the profile-likelihood limits within 2e-15 of mpmath (10 years) and of an independent SciPy profile (100 years, and Potsdam's heavy-tailed precipitation maxima). The fit gives Coles' (2001) printed estimates and standard errors.
- **GEV regression:** with a linear trend in the location of Potsdam's annual maxima, coefficients, log-likelihood and the 100-year levels of 1900 and 2025 within 6e-16 of 40-digit mpmath maxima, the observed-information standard errors within 7e-13; with a trend in the log scale as well, within SciPy's optimizer's 6e-7. Without covariates it reproduces `fit_gen_extreme`.

- **Multiple change points:** 23 segmentations of five real series (the Nile, Potsdam's annual temperature and hot days, gaps between heavy-rain days, sunspot differences), covering every change type, method and penalty. Change points and split orders are identical to a Python port of R's changepoint package (its C and R sources). Penalties, costs, statistics and segment estimates agree within 3.3e-13. Every PELT segmentation also equals exhaustive optimal partitioning.
- **Structural breaks:** five fits of means and trends, chosen by BIC or fixed, with h as a fraction and a count. Break dates and Bai's intervals are identical to a Python port of R's `strucchange::breakpoints` and `confint`, with every segment fitted by numpy's `lstsq` and the interval roots by `brentq`. RSS, BIC and coefficients agree within 7.2e-14. The Nile's break and interval are R's documented example.
- **Peaks over threshold:** on Potsdam's daily precipitation and maximum temperature (48,577 days), against an independent implementation of ismev's and extRemes' conventions (read from their sources) with 30-digit mpmath maximum likelihood: mean excesses and intervals at 33 thresholds within 1e-15; the shape and modified scale at 19 thresholds within 1e-14, their standard errors within 8e-10 (the reference's numerical Hessian); the extremal index, run length and clusters exactly; four fits (with and without declustering) and their 2-, 10- and 100-year levels within 6e-15, the delta-method standard errors within 4e-11 and the profile-likelihood limits within 2e-14.

`stats_trend_test` checks the trend tests and the GEV against the same references, with tolerances from 1e-6 (the SciPy fit) to 1e-14; `stats_changepoint_test` checks change points and breaks, with tolerances 1e-12 and exact break dates; `stats_pot_test` checks peaks over threshold, with tolerances from 5e-9 (standard errors) to 1e-13.

### Spectral analysis

- **The FFT:** `wotan/fft` agrees within 1.1e-15 (relative to the largest coefficient) with the DFT summed directly from exact integer angles, for 23 lengths that use every path (radix 4 and 2, odd primes up to 97, Bluestein for 101, 1009, 2018, 7919). It also agrees within 8e-16 with numpy's pocketfft, for lengths up to 65,536.
- **Periodograms and cross spectra:** six periodograms and a cross spectrum on R's `nottem`, SILSO's yearly sunspot numbers and Potsdam's monthly temperature and precipitation. They were compared with a Python port of R's `spec.pgram`, `kernel` and `kernapply` (smoothing by FFT, as R does) and `plot.spec`, read from R's sources. The options covered are the raw periodogram, modified Daniell spans, taper, padding, exact length and detrending. Spectra, degrees of freedom, bandwidths, kernels, intervals, squared coherency and its interval are within 5e-13, and the phase within 1e-13.
- **Autoregression:** coefficients, innovations variance, AIC and spectra within 1e-12 of statsmodels' `yule_walker`, with R's AIC choosing orders 9 (sunspots, as R's `ar(sunspot.year)`), 2 and 25.
- **Welch:** five configurations (windows, overlaps, odd and zero-padded FFT lengths, both scalings, detrending) within 1.3e-14 of `scipy.signal.welch`.
- **Periodicity tests:** Fisher's g p-values within 2e-13 of the exact distribution at 40 digits, down to 7e-124; the cumulative periodogram test within 2e-13 of `scipy.stats.kstest`.

`fft_test` and `stats_spectrum_test` check these with tolerances from 1e-14 to 2e-11.

## 44. Quick reference

### Distributions

| Distribution | Struct | Procedures (`<prefix>_pdf`, `_cdf`, ...) |
|---|---|---|
| normal | `Normal{mu, sigma}`, `STANDARD_NORMAL` | `normal_` |
| log-normal | `Log_Normal{mu, sigma}` | `log_normal_` |
| Student's t | `Student_T{df}` | `student_t_` |
| chi-squared | `Chi_Squared{df}` | `chi_squared_` |
| F | `Fisher_F{d1, d2}` | `fisher_f_` |
| noncentral t | `Noncentral_T{df, nc}` | `noncentral_t_` |
| noncentral chi-squared | `Noncentral_Chi_Squared{df, nc}` | `noncentral_chi_squared_` |
| noncentral F | `Noncentral_F{d1, d2, nc}` | `noncentral_f_` |
| gamma | `Gamma{shape, scale}` | `gamma_` |
| beta | `Beta{a, b}` | `beta_` |
| exponential | `Exponential{rate}` | `exponential_` |
| binomial | `Binomial{n, p}` | `binomial_` |
| Poisson | `Poisson{lambda}` | `poisson_` |
| negative binomial | `Negative_Binomial{n, p}` | `negative_binomial_` |
| uniform | `Uniform{low, high}` | `uniform_` |
| Cauchy | `Cauchy{loc, scale}` | `cauchy_` |
| Laplace | `Laplace{loc, scale}` | `laplace_` |
| logistic | `Logistic{loc, scale}` | `logistic_` |
| Gumbel | `Gumbel{loc, scale}` | `gumbel_` |
| Weibull | `Weibull{shape, scale}` | `weibull_` |
| generalized extreme value | `Gen_Extreme{shape, loc, scale}` | `gen_extreme_` |
| Pareto | `Pareto{shape, scale}` | `pareto_` |
| generalized Pareto | `Gen_Pareto{shape, loc, scale}` | `gen_pareto_` |
| geometric | `Geometric{p}` | `geometric_` |
| hypergeometric | `Hypergeometric{population, successes, draws}` | `hypergeometric_` |
| inverse gamma | `Inverse_Gamma{shape, scale}` | `inverse_gamma_` |
| scaled t | `Scaled_T{df, loc, scale}` | `scaled_t_` |
| beta-binomial | `Beta_Binomial{n, a, b}` | `beta_binomial_` |
| Dirichlet | `Dirichlet{alpha}` | `dirichlet_` (`pdf`, `logpdf`, `mean`, `covariance`, `random`, `sample`) |
| multivariate normal | `Mv_Normal{mean, cov}` | `mv_normal_` (`pdf`, `logpdf`, `random`, `sample`) |
| multivariate t | `Mv_T{df, loc, scale}` | `mv_t_` (`pdf`, `logpdf`, `random`, `sample`) |
| Wishart | `Wishart{df, scale}` | `wishart_` (`pdf`, `logpdf`, `mean`, `random`, `sample`) |
| inverse Wishart | `Inverse_Wishart{df, scale}` | `inverse_wishart_` (`pdf`, `logpdf`, `mean`, `random`, `sample`) |

| Group | Takes |
|---|---|
| `pdf`, `logpdf` | the continuous and multivariate distributions |
| `pmf`, `logpmf` | the discrete distributions |
| `cdf`, `sf`, `ppf`, `isf`, `mean`, `variance` | the univariate distributions |
| `random`, `sample` | all |

Special functions: `log_multigamma`, `gamma_p`, `gamma_q`, `gamma_pq`, `gamma_p_inv`, `gamma_q_inv`, `beta_inc`, `beta_inc_c`, `beta_inc_pair`, `beta_inc_inv`, `beta_inc_inv_pair`, `log_beta`, `log_gamma`, `expm1`, `log1pmx`, `erf_inv`, `erfc_inv`, `digamma`, `trigamma`; the integrators `log_integrate`, `log_integrate_breaks` and `integrate_panels`.

### Fitting and probability plots

| Procedure | Returns |
|---|---|
| `fit(x, D)` | `Fit_Result(D)` for any of the types below but `Binomial` |
| `fit_normal`, `fit_log_normal`, `fit_exponential`, `fit_gamma`, `fit_beta`, `fit_uniform`, `fit_laplace`, `fit_logistic`, `fit_cauchy`, `fit_gumbel`, `fit_weibull`, `fit_gen_extreme`, `fit_pareto`, `fit_poisson`, `fit_geometric`, `fit_negative_binomial` | `Fit_Result` of that distribution |
| `fit_gen_pareto(x, loc)`, `fit_binomial(x, trials)` | with the fixed threshold or number of trials |
| `prob_plot(x, dist, positions)` | `Prob_Plot{theoretical, ordered, slope, intercept, r}`; free with `prob_plot_destroy` |
| `plotting_positions(n, method)` | the plotting positions (`.Filliben` or `.R_Ppoints`) |
| `plot.qq_png(theoretical, ordered, slope, intercept, path, config)` | the plot as a PNG |

Types: `Fit_Result`, `Prob_Plot`, `Plotting_Positions`.

### Hypothesis tests

| Area | Procedures |
|---|---|
| means | `t_test_one_sample`, `t_test_paired`, `t_test_two_sample`, `z_test_one_sample`, `z_test_two_sample` |
| proportions | `binomial_test`, `proportion_ci`, `proportion_z_test_one_sample`, `proportion_z_test_two_sample` |
| counts | `chi_square_test`, `chi_square_contingency`, `fisher_exact`, `poisson_test`, `poisson_test_two_sample` (`Two_Sided_Method`), `cochran_armitage_test` |
| ranks | `mann_whitney_u`, `wilcoxon_signed_rank`, `kruskal_wallis`, `median_test` (`Median_Ties`), `brunner_munzel_test`, `jonckheere_terpstra_test` |
| paired outcomes | `sign_test`, `sign_test_paired`, `mcnemar`, `bowker`, `marginal_homogeneity` (`Homogeneity_Method`), `cochran_q` |
| distributions | `ks_test_one_sample`, `ks_test_one_sample_fn`, `ks_test_two_sample`, `cramer_von_mises`, `cramer_von_mises_fn`, `cramer_von_mises_two_sample`, `anderson_ksamp` |
| randomness | `runs_test` |
| normality | `shapiro_wilk`, `anderson_darling`, `dagostino_pearson`, `skew_test`, `kurtosis_test`, `jarque_bera` |
| variances and scale | `levene`, `bartlett`, `fligner_killeen`, `ansari_bradley`, `mood_test` |
| correlation | `pearson`, `spearman`, `kendall`, `partial_correlation`, `compare_correlations`, `compare_dependent_correlations`, `compare_dependent_correlations_nonoverlapping` |
| multiple testing | `p_adjust` |
| DataFrame input | `column_values`, `paired_values`, `grouped_values` / `groups_destroy`, `crosstab` / `table_destroy`, `paired_table`, `cochran_q_from_df` |

### Analysis of variance

| Procedure | Returns |
|---|---|
| `anova_oneway(samples, variance)` | `Oneway_Result`; `variance` is `.Equal`, `.Welch` or `.Brown_Forsythe` |
| `anova(y, factors, names, interactions, type)` | `Anova_Table`; `type` is `.I`, `.II` or `.III`; free with `anova_table_destroy` |
| `anova_from_df(&df, response, factors, interactions, type)` | `Anova_Table` from DataFrame columns |
| `tukey_hsd(samples, confidence)` | `Tukey_Result` of `Tukey_Pair`s; free with `tukey_destroy` |
| `games_howell(samples, confidence)` | `Games_Howell_Result` of `Games_Howell_Pair`s; free with `games_howell_destroy` |
| `dunnett(samples, control, alternative, confidence)` | `Dunnett_Result` of `Dunnett_Comparison`s; free with `dunnett_destroy` |
| `studentized_range_cdf`, `_sf`, `_ppf`, `_isf` | the `Studentized_Range{k, df}` distribution |

Types: `Oneway_Variance`, `Oneway_Result`, `Anova_Type`, `Anova_Term`, `Anova_Table`, `Tukey_Pair`, `Tukey_Result`, `Games_Howell_Pair`, `Games_Howell_Result`, `Dunnett_Comparison`, `Dunnett_Result`, `Studentized_Range`.

### Repeated measures

| Procedure | Returns |
|---|---|
| `friedman(x)` | `Friedman_Result{statistic, p_value, df, kendall_w}`; `x[subject][condition]` |
| `page_trend_test(x, predicted_ranks, method)` | `Test_Result` with L; one-sided for an increasing trend |
| `anova_rm(y, subject, within, names, aggregate)` | `Rm_Anova_Result` of `Rm_Term`s; free with `anova_rm_destroy` |
| `anova_rm_from_df(&df, response, subject, within, aggregate)` | `Rm_Anova_Result` from long-format DataFrame columns |
| `anova_rm_summary(&r)` | the table as a string |

Types: `Friedman_Result`, `Rm_Term`, `Rm_Anova_Result`.

### Agreement and Dunn's test

| Procedure | Returns |
|---|---|
| `cohen_kappa(table, weights, scores, alternative, confidence)` | `Kappa_Result`; `weights` is `.None`, `.Linear` or `.Quadratic` |
| `cohen_kappa_from_df(&df, first, second, weights, alternative, confidence)` | `Kappa_Result` from two rater columns |
| `fleiss_kappa(counts, method, alternative)` | `Fleiss_Result`; `method` is `.Fleiss` or `.Randolph` |
| `fleiss_kappa_from_df(&df, raters, method, alternative)` | `Fleiss_Result` from one column per rater |
| `krippendorff_alpha(x, metric)` | alpha; `metric` is `.Nominal`, `.Ordinal`, `.Interval` or `.Ratio` |
| `krippendorff_alpha_from_df(&df, raters, metric)` | alpha from one column per rater |
| `dunn_test(samples, adjust)` | `Dunn_Result` of `Dunn_Pair`s; free with `dunn_destroy` |

Types: `Kappa_Weights`, `Kappa_Result`, `Fleiss_Method`, `Fleiss_Result`, `Alpha_Metric`, `Dunn_Pair`, `Dunn_Result`.

### Permutation tests and the bootstrap

| Procedure | Returns |
|---|---|
| `permutation_test(samples, statistic, user_data, type, alternative, n_resamples, keep_null, parallel)` | `Permutation_Result{statistic, p_value, exact, n_resamples, null_distribution}`; `type` is `.Independent`, `.Paired` or `.Pairings` |
| `permutation_test_means(x, y, alternative, n_resamples)` | mean(x) - mean(y), independent samples |
| `permutation_test_paired(x, y, alternative, n_resamples)` | mean of x[i] - y[i], signs exchanged |
| `permutation_test_correlation(x, y, alternative, n_resamples)` | Pearson's r, pairings exchanged |
| `bootstrap(samples, statistic, user_data, confidence, method, n_resamples, paired, keep_distribution, parallel, resample, block_size)` | `Bootstrap_Result{statistic, ci_low, ci_high, standard_error, bootstrap_distribution}`; `method` is `.BCa`, `.Percentile` or `.Basic`; `resample` is `.IID`, `.Moving_Block` or `.Stationary` |
| `bootstrap_interval(samples, statistic, distribution, user_data, confidence, method, paired)` | `Bootstrap_Result` from a given bootstrap distribution |

Types: `Statistic_Proc`, `Permutation_Type`, `Permutation_Result`, `Bootstrap_Method`, `Bootstrap_Result`; constant `PERMUTATION_ALL`.

### Kernel density estimation

| Procedure | Returns |
|---|---|
| `kde(x, options)` | `Kde`; `Kde_Options{kernel, rule, bandwidth, adjust, weights, bins}`; free with `kde_destroy` |
| `kde_pdf`, `kde_logpdf`, `kde_cdf`, `kde_sf(&k, x)` | density, log density, lower and upper tail at x |
| `kde_evaluate(&k, points)`, `kde_grid(&k, n, cut)` | densities; the grid returns `x` and `density` |
| `kde_sample(&k, n)` | n draws |
| `kde_bandwidth(x, rule, bins, lower, upper)` | a bandwidth (standard deviation of the kernel) |
| `kernel_std(kernel)` | standard deviation of the kernel on [-1, 1]; statsmodels' bandwidth times it gives the bandwidth here |
| `gaussian_kde(points, factor, bw_factor, weights)` | `Gaussian_Kde`; free with `gaussian_kde_destroy` |
| `gaussian_kde_pdf`, `_logpdf(&g, x)`, `gaussian_kde_evaluate(&g, points)`, `gaussian_kde_sample(&g, n)` | densities; draws as n x d values |

Types: `Kernel`, `Bandwidth_Rule`, `Kde_Options`, `Kde`, `Kde_Factor`, `Gaussian_Kde`.

### Generalized linear models

| Procedure | Returns |
|---|---|
| `glm(y, x, names, family, options)` | `Glm_Result`; free with `glm_destroy` |
| `glm_from_df(&df, response, predictors, family, options, trials, offset)` | `Glm_Result` from DataFrame columns: terms of `model_matrix` (String columns as indicators, `"a:b"`, `"a*b"`) |
| `model_matrix(&df, terms, options)` | `(Model_Matrix, ok)`: `x` (n x p row-major), `names`, `term_of`, `terms`, `rows`, `factors`; free with `model_matrix_destroy` |
| `model_matrix_new(&mm, &df, set)` | `(x, rows, ok)`: the same columns for other rows, variables in `set` held at values |
| `model_matrix_columns(&mm)` | the columns as `[][]f64` |
| `factor_codes(&df, name)` | `(codes, labels, ok)`: the group index of each row and the sorted labels |
| `glm_lr_test(&restricted, &full)` | `Test_Result` of the likelihood-ratio test |
| `glm_predict(&res, x, offset)` | μ for new rows |
| `glm_summary(&res)` | the summary table as a string |

Types: `Family`, `Link`, `Glm_Options`, `Glm_Result`, `Model_Matrix`, `Model_Matrix_Options` (`no_intercept`, `intercept_column`, `levels`, `factors`, `required`, `order`), `Model_Factor`, `Model_Set` (`name`, `value`, `shift`, `level`), `Model_Order` (`.Patsy`, `.Formula`).

Types: `Alternative`, `Method`, `Test_Result`, `Mean_Test_Result`, `Binomial_Test_Result`, `Fisher_Result`, `Correlation_Result`, `Anderson_Result` and `ANDERSON_LEVELS`, `CI_Method`, `Divergence`, `Zero_Method`, `Levene_Center`, `P_Adjust`, `Groups`, `Table`.

### Survival analysis

| Procedure | Returns |
|---|---|
| `kaplan_meier(time, event, options)` | `Km_Result`: the survival table, median with interval; free with `km_destroy` |
| `km_survival_at(&km, t)` | S(t) of a Kaplan-Meier estimate |
| `km_rmst(&km, tau)` | restricted mean survival time up to tau, its standard error |
| `rmst_test(time, event, group, tau, confidence)` | `Rmst_Result`: RMST per group, difference and ratio with intervals and p-values |
| `logrank_test(time, event, group, options)` | `Logrank_Result`: χ², df, p, observed and expected events; free with `logrank_destroy` |
| `logrank_test_from_df(&df, time, event, group, options, strata)` | the same from DataFrame columns, plus the group labels |
| `cox_ph(time, event, x, names, options)` | `Cox_Result`; free with `cox_destroy` |
| `cox_ph_from_df(&df, time, event, covariates, options, strata, entry, weights, cluster)` | `Cox_Result` from DataFrame columns, String covariates as indicators |
| `cox_predict(&res, x)` | relative risks exp(xᵀβ) |
| `cox_survival(&res, x, t, stratum)` | S(t \| x) from Breslow's baseline |
| `cox_summary(&res)` | the summary table as a string |
| `concordance_index(time, event, risk, options)` | Harrell's C of any risk scores, e.g. on new subjects |

Types: `Km_Conf_Type`, `Km_Options`, `Km_Result`, `Rmst_Result`, `Logrank_Weight`, `Logrank_Options`, `Logrank_Result`, `Cox_Ties`, `Cox_Options`, `Cox_Result`.

### Linear mixed models

| Procedure | Returns |
|---|---|
| `mixed_lm(y, x, names, groups, z, z_names, options)` | `Mixed_Result`; free with `mixed_destroy` |
| `mixed_from_df(&df, response, predictors, group, random_slopes, options)` | `Mixed_Result` from DataFrame columns, String predictors as indicators |
| `mixed_lr_test(&restricted, &full)` | `Test_Result` of the likelihood-ratio test |
| `mixed_predict(&res, x, groups, z)` | X beta for new rows, plus the groups' random effects when `groups` is given |
| `mixed_summary(&res)` | the summary table as a string |
| `glmm(y, x, names, groups, z, z_names, family, options)` | `Glmm_Result` of a binomial or Poisson GLMM; free with `glmm_destroy` |
| `glmm_from_df(&df, response, predictors, group, random_slopes, family, options, trials, offset)` | `Glmm_Result` from DataFrame columns |
| `glmm_predict(&res, x, groups, z, offset, response)` | μ (or η) for new rows, with the groups' conditional modes when `groups` is given |
| `glmm_lr_test(&restricted, &full)` | `Test_Result` of the likelihood-ratio test |
| `glmm_summary(&res)` | the summary table as a string |

Types: `Mixed_Method`, `Mixed_Options`, `Mixed_Result`.

### Effect sizes

| Procedure | Estimate (all return `Effect_Size{estimate, ci_low, ci_high}`) |
|---|---|
| `smd_two_sample(x, y, kind, pooled_sd, mu)` | Cohen's d, Hedges' g or Glass's Δ (`Smd_Kind`) |
| `smd_one_sample(x, mu, kind)`, `smd_paired(x, y, mu, kind)` | d or g of one sample or of the differences |
| `eta_squared_from_f`, `omega_squared_from_f`, `epsilon_squared_from_f` (f, df, df2) | partial η², ω², ε² |
| `cramers_v(observed, cols, adjust)` | Cramér's V |
| `odds_ratio(table, method)` | Wald or conditional (`Odds_Ratio_Method`) odds ratio |
| `risk_ratio(table)`, `risk_difference(table, method)` | risk ratio; risk difference (`Risk_Difference_Method`) |

### Equivalence tests

| Procedure | Returns `Tost_Result` for |
|---|---|
| `tost_one_sample`, `tost_paired`, `tost_two_sample` | means, t-tests |
| `tost_z_one_sample`, `tost_z_two_sample` | means, z-tests |
| `tost_proportion`, `tost_proportions_two_sample` | a proportion (exact); two proportions (`Proportion_Diff_Method`) |

### Stratified 2 x 2 tables

| Procedure | Returns |
|---|---|
| `cmh_test(tables, correction, exact)` | `Cmh_Result`: the Cochran-Mantel-Haenszel test and the common odds ratio |
| `breslow_day_test(tables, tarone)` | `Test_Result`: equal odds ratios across the strata |

### Robust statistics

| Procedure | Returns |
|---|---|
| `trimmed_mean`, `winsorized_variance` | (value, ok) |
| `trimmed_t_test_one_sample`, `trimmed_t_test_paired`, `trimmed_t_test_two_sample` | `Mean_Test_Result` |
| `mad`, `qn_scale`, `sn_scale` | (scale, ok) |
| `huber_location`, `huber_proposal2`, `tukey_biweight_location` | `M_Estimate{location, scale, converged}` |

### Meta-analysis

| Procedure | Returns |
|---|---|
| `meta_analysis(yi, vi, options)` | `Meta_Result` |
| `meta_regression(yi, vi, x, names, options, no_intercept)`, `meta_regression_from_df` | `Meta_Regression_Result` (`meta_regression_destroy`) |
| `meta_predict(&r, x)` | `[]Meta_Prediction` |
| `meta_subgroups(yi, vi, groups, options)`, `meta_subgroups_from_df` | `Meta_Subgroup_Result` (`meta_subgroups_destroy`) |
| `effect_sizes_binary`, `effect_sizes_means`, `effect_sizes_correlations`, `effect_sizes_proportions`, `effect_sizes_rates` | (yi, vi, ok) |
| `meta_mantel_haenszel(tables, measure, correct)`, `meta_mantel_haenszel_rates`, `meta_peto(tables)` | `Meta_Mh_Result` |
| `egger_test(yi, vi, options, classic)`, `begg_test(yi, vi)` | `Egger_Result`, `Correlation_Result` |
| `trim_and_fill(yi, vi, options, estimator, side)` | `Trim_Fill_Result` (`trim_fill_destroy`) |
| `meta_leave_one_out(yi, vi, options)` | `[]Meta_Result` |
| `plot.forest_png`, `plot.funnel_png` | the plot as a PNG |

### Power analysis

| Test | Power | Solver (leave one of effect_size, the sample size, alpha, power at NaN) |
|---|---|---|
| one-sample or paired t | `power_t_one_sample(d, nobs, alpha, alternative)` | `solve_power_t_one_sample` |
| two-sample t | `power_t_two_sample(d, nobs1, alpha, ratio, alternative)` | `solve_power_t_two_sample` |
| one-sample z | `power_z_one_sample(d, nobs, alpha, alternative)` | `solve_power_z_one_sample` |
| two-sample z, two proportions | `power_z_two_sample(d, nobs1, alpha, ratio, alternative)` | `solve_power_z_two_sample` |
| one-way ANOVA | `power_anova(f, nobs, alpha, k_groups)` | `solve_power_anova` |
| chi-squared goodness of fit | `power_chi2_gof(w, nobs, alpha, n_bins, ddof)` | `solve_power_chi2_gof` |
| F test | `power_f_test(f, df_num, df_denom, alpha, ncc)` | `solve_power_f_test(df_num, ...)` |
| log-rank (two groups) | `power_logrank(hazard_ratio, events, alpha, allocation, method, alternative)` | `solve_power_logrank` (hazard_ratio, events, alpha or power) |

Effect sizes: `cohen_d`, `cohen_d_one_sample`, `cohen_h`, `cohen_f`, `cohen_w`. Type: `Logrank_Power_Method`.

### Multivariate statistics

| Procedure | Returns |
|---|---|
| `mvn_probability(lower, upper, mean, cov, options)`, `mvn_cdf(x, mean, cov, options)` | `Mvn_Result` |
| `mvt_probability(lower, upper, loc, scale, df, options)`, `mvt_cdf(x, loc, scale, df, options)` | `Mvn_Result` |
| `hotelling_one_sample(x, mu, confidence, intervals)` | `Hotelling_Result` (`hotelling_destroy`) |
| `hotelling_two_sample(x, y, mu, equal_cov, confidence, intervals)` | `Hotelling_Result` (`hotelling_destroy`) |
| `manova_oneway(groups)` | `Manova_Result` |
| `box_m(groups)` | `Box_M_Result` |
| `mardia(x)` | `Mardia_Result` |
| `henze_zirkler(x)`, `royston(x)`, `bartlett_sphericity(x)` | `Test_Result` |

### Quantile, robust, ordinal and multinomial regression

| Procedure | Returns |
|---|---|
| `quantreg(y, x, names, tau, options)`, `quantreg_from_df(&df, response, predictors, tau, options, weights)` | `Quantreg_Result`; free with `quantreg_destroy` |
| `quantreg_predict(&res, x)` | fitted quantiles of new rows |
| `rlm(y, x, names, options)`, `rlm_from_df(&df, response, predictors, options, weights)` | `Rlm_Result`; free with `rlm_destroy` |
| `rlm_predict(&res, x)` | fitted values of new rows |
| `polr(y, x, names, options)`, `polr_from_df(&df, response, predictors, options, levels, weights, offset)` | `Polr_Result`; free with `polr_destroy` |
| `polr_predict(&res, x, offset)` | category probabilities, n x K |
| `mnlogit(y, x, names, options)`, `mnlogit_from_df(&df, response, predictors, options, levels, weights)` | `Mnlogit_Result`; free with `mnlogit_destroy` |
| `mnlogit_predict(&res, x)` | category probabilities, n x K |

Types: `Quantreg_Se`, `Quantreg_Options`, `Quantreg_Result`, `Rlm_Norm`, `Rlm_Scale`, `Rlm_Cov`, `Rlm_Options`, `Rlm_Result`, `Ordinal_Link`, `Polr_Options`, `Polr_Result`, `Mnlogit_Options`, `Mnlogit_Result`.

### Count, censored, bounded, survival and clustered regression

| Procedure | Returns |
|---|---|
| `zeroinfl(y, x, names, z, zero_names, options)`, `hurdle(...)`, `zeroinfl_from_df(&df, response, predictors, zero_predictors, options, weights, offset, zero_offset)`, `hurdle_from_df(...)` | `Zero_Count_Result`; free with `zero_count_destroy` |
| `zero_count_predict(&res, x, z, offset, zero_offset)` | expected counts and P(Y = 0) of new rows |
| `tobit(y, x, names, options)`, `tobit_from_df(&df, response, predictors, options, weights, offset)` | `Tobit_Result`; free with `tobit_destroy` |
| `tobit_predict(&res, x, offset)` | latent means of new rows |
| `betareg(y, x, names, z, precision_names, options)`, `betareg_from_df(&df, response, predictors, precision_predictors, options, weights, offset)` | `Betareg_Result`; free with `betareg_destroy` |
| `betareg_predict(&res, x, z, offset)` | means and precisions of new rows |
| `survreg(time, status, x, names, options)`, `survreg_from_df(&df, time, status, predictors, options, time2, weights, offset, strata)` | `Survreg_Result`; free with `survreg_destroy` |
| `survreg_predict(&res, x, p, offset, strata)` | p-quantiles of the survival time of new rows |
| `gee(y, x, names, groups, family, options)`, `gee_from_df(&df, response, predictors, groups, family, options, offset)` | `Gee_Result`; free with `gee_destroy` |
| `gee_predict(&res, x, offset)` | means of new rows |

Types and constants: `Count_Dist`, `Zero_Count_Options`, `Zero_Count_Result`, `Tobit_Censoring`, `Tobit_Options`, `Tobit_Result`, `Betareg_Options`, `Betareg_Result`, `Survreg_Dist`, `Survreg_Options`, `Survreg_Result`, `SURV_RIGHT_CENSORED`, `SURV_EVENT`, `SURV_LEFT_CENSORED`, `SURV_INTERVAL_CENSORED`, `Gee_Correlation`, `Gee_Cov`, `Gee_Options`, `Gee_Result`.

### Survival analysis II

| Procedure | Returns |
|---|---|
| `nelson_aalen(time, event, options)` | `Na_Result`: cumulative hazard, its standard error, exp(−H) with interval; free with `na_destroy` |
| `cox_residuals(&res, type, collapse)` | `Cox_Residuals`; free with `cox_residuals_destroy` |
| `cox_zph(&res, transform)` | `Cox_Zph_Result`: the proportional hazards tests and β(t) estimates; free with `cox_zph_destroy` |
| `cumulative_incidence(time, cause, options)`, `cumulative_incidence_from_df(&df, time, cause, group, strata, rho)` | `Cif_Result`: incidence curves and Gray's tests; free with `cif_destroy` |
| `cif_at(&curve, t)` | estimate and variance of a curve at t |
| `fine_gray(time, cause, x, names, options)`, `fine_gray_from_df(&df, time, cause, covariates, options)` | `Fine_Gray_Result`; free with `fine_gray_destroy` |
| `fine_gray_cif(&res, x, t)` | F(t \| x) for one subject |

Types: `Cox_Variance`, `Cox_Data`, `Na_Ties`, `Na_Options`, `Na_Result`, `Cox_Residual_Type`, `Cox_Residuals`, `Cox_Zph_Transform`, `Cox_Zph_Result`, `Cif_Options`, `Cif_Curve`, `Gray_Test`, `Cif_Result`, `Fine_Gray_Options`, `Fine_Gray_Result`.

### Smoothing

| Procedure | Returns |
|---|---|
| `lowess(x, y, f, iterations, delta)` | `Lowess_Result`: sorted x, the smooth, the input order; free with `lowess_destroy` |
| `loess(y, x, names, options)`, `loess_from_df(&df, response, predictors, options, weights)` | `Loess_Result`; free with `loess_destroy` |
| `loess_predict(&res, x, se, level)` | `Loess_Prediction`: fit, standard errors, intervals; free with `loess_prediction_destroy` |
| `loess_anova(&a, &b)`, `loess_summary(&res)` | F test of two fits; text summary |
| `loess_smooth(x, y, span, degree, family, evaluation)` | grid and smooth (R's `loess.smooth`) |
| `bs_basis(x, options)`, `ns_basis(x, options)` | `Spline_Basis` and its columns; free with `spline_basis_destroy`, `spline_design_destroy` |
| `spline_basis_predict(&basis, x)`, `spline_basis_names(&basis, prefix)` | columns at new x; column names |
| `spline_design(knots, x, ord, derivs, outer_ok)` | B-spline basis or derivatives (R's `splineDesign`) |
| `smooth_spline(x, y, options)`, `smooth_spline_from_df(&df, x, y, options, weights)` | `Smooth_Spline_Result`; free with `smooth_spline_destroy` |
| `smooth_spline_predict(&res, x, deriv)` | the spline or a derivative at x |
| `smooth_spline_nknots(n)` | R's number of knots for n distinct x |
| `gam(y, x, names, df, family, options)`, `gam_from_df(&df, response, predictors, df, family, options, weights, offset)` | `Gam_Result`; free with `gam_destroy` |
| `gam_predict(&res, x, response)`, `gam_predict_terms(&res, x)` | predictions at new points; per-term contributions |
| `gam_anova(&res)`, `gam_summary(&res)` | `Gam_Anova` (free with `gam_anova_destroy`); text summary |

Types: `Lowess_Result`, `Loess_Degree`, `Loess_Family`, `Loess_Surface`, `Loess_Statistics`, `Loess_Trace_Hat`, `Loess_Options`, `Loess_Result`, `Loess_Prediction`, `Spline_Kind`, `Spline_Options`, `Spline_Basis`, `Smooth_Spline_Criterion`, `Smooth_Spline_Options`, `Smooth_Spline_Result`, `Gam_Options`, `Gam_Result`, `Gam_Anova`, `Gam_Anova_Row`, `Gam_Npar_Row`.

### Descriptive statistics

| Procedure | Returns |
|---|---|
| `quantile(x, p, type)`, `quantiles(x, probs, type)`, `quantile_sorted(s, p, type)` | sample quantiles, R's types 1-9 (default 7) |
| `median(x)`, `iqr(x, type)`, `fivenum(x)` | median, interquartile range, Tukey's five numbers |
| `skewness(x, estimator)`, `kurtosis(x, estimator, excess)` | skewness and (excess) kurtosis: `.Adjusted`, `.Moment`, `.Minitab` |
| `skewness_se(n)`, `kurtosis_se(n)` | their standard errors for normal data |
| `ecdf(x)`, `ecdf_eval(&e, t)` | the empirical distribution function; free with `ecdf_destroy` |
| `ecdf_band(n, cdf, prob = 0.95)` | `(Ecdf_Band, ok)`: a simultaneous band for an ECDF; free with `ecdf_band_destroy` |
| `weighted_mean(x, w)`, `weighted_variance(x, w, kind)` | weighted mean; variance for frequency, reliability or population weights |
| `describe(x, options)` | `Description`: counts, moments, quantiles, MAD, trimmed mean, skewness, kurtosis |
| `describe_from_df(&df, names, options)` | a DataFrame with one row per column; free with `core.destroy_dataframe` |

Types: `Moment_Estimator`, `Weights_Kind`, `Ecdf`, `Description`, `Describe_Options`.

### Regression diagnostics, nonlinear least squares and model selection

| Procedure | Returns |
|---|---|
| `glm_residuals(&fit, kind)` | deviance, Pearson, working or response residuals |
| `glm_influence(&fit)` | `Glm_Influence`: leverages, standardized and studentized residuals, Cook's distance, DFFITS, covratio, DFBETA(S), flags; free with `glm_influence_destroy` |
| `vif(columns)`, `glm_vif(&fit)` | variance inflation factors; `Vif_Result` with car's GVIF (free with `vif_result_destroy`) |
| `nls(y, model, start, names, user_data, options)` | `Nls_Result`; free with `nls_destroy` |
| `nls_profile_intervals(&fit, level)`, `nls_profile_point(&fit, j, value)` | profile-t confidence limits; τ and the refitted parameters at one value |
| `nls_anova(&restricted, &full)`, `nls_summary(&fit)` | F test of nested fits; text summary |
| `glm_extract_aic(&fit, k)` | R's `extractAIC`: (coefficients, AIC with penalty k) |
| `glm_drop1(&fit, test, k)`, `glm_add1(&fit, columns, names, test, k)` | `Term_Table` of single-term deletions or additions; free with `term_table_destroy` |
| `glm_step(&fit, columns, names, options)` | `Step_Result`: the selected fit and the path; free with `step_result_destroy` |
| `information_criteria(llf, k, n)`, `akaike_weights(criteria)` | AIC, AICc, BIC, HQIC; Akaike weights |

Types: `Glm_Residual`, `Glm_Influence`, `Influence_Flag`, `Influence_Flags`, `Vif_Result`, `Nls_Model_Func`, `Nls_Jacobian_Func`, `Nls_Options`, `Nls_Result`, `Term_Test`, `Term_Row`, `Term_Table`, `Step_Direction`, `Step_Options`, `Step_Entry`, `Step_Result`, `Glm_Data`.

### Inference on fitted models

| Procedure | Returns |
|---|---|
| `glm_prediction(&fit, x, options)`, `nls_prediction(&fit, user_data, m, options)` | `Model_Prediction`: means, standard errors, linear predictor, interval; free with `model_prediction_destroy` |
| `glm_set_robust_cov(&fit, options)`, `nls_set_robust_cov(&fit, options)` | replaces the covariance and the coefficient table by a sandwich (or `.Model` again) |
| `glm_robust_cov(&fit, options)`, `nls_robust_cov(&fit, options)` | the sandwich covariance, p x p |
| `sandwich_cov(bread, x, resid, hat, options)` | the sandwich of any estimator, and the number of clusters |
| `wald_test(params, cov, L, c, df)`, `glm_wald_test(&fit, L, c)`, `nls_wald_test(&fit, L, c)` | `Test_Result`: chi-squared or F |
| `glm_wald_terms(&fit)` | `Term_Table` of per-term Wald tests; free with `term_table_destroy` |
| `linear_contrasts(params, cov, L, c, df, names, options)`, `glm_contrasts(&fit, L, c, names, options)` | `Contrast_Result`; free with `contrast_result_destroy` |
| `glm_marginal_means(&fit, factors, options)` | `Marginal_Means`; free with `marginal_means_destroy` |
| `glm_pairwise(&fit, &mm, options)` | `Contrast_Result` of all pairwise differences |
| `power_transform(x, λ, family)`, `power_transform_inverse(y, λ, family)` | transformed values (to `delete`) |
| `power_log_likelihood(x, λ, family, design)` | the profile log-likelihood of λ |
| `power_fit(x, family, options)` | `Power_Fit`: λ, log-likelihood, profile interval |

Types: `Predict_Interval`, `Predict_Options`, `Model_Prediction`, `Cov_Type`, `Cluster_Adjust`, `Robust_Cov_Options`, `Contrast_Adjust`, `Contrast_Options`, `Contrast_Result`, `Marginal_Weights`, `Marginal_At`, `Marginal_Options`, `Marginal_Means`, `Glm_Factor`, `Power_Family`, `Power_Fit_Options`, `Power_Fit`.

### Multivariate statistics II

| Procedure | Returns |
|---|---|
| `pca(x, options)`, `pca_from_cov(cov, options)`, `pca_from_df(df, names, options)` | `Pca_Result`; free with `pca_destroy` |
| `pca_predict(&r, newdata)` | scores of new rows, n x k (to `delete`) |
| `rotate_loadings(loadings, k, options)` | `Rotation_Result`; free with `rotation_destroy` |
| `factanal(x, factors, options)`, `factanal_from_cov(cov, factors, n_obs, options)`, `factanal_from_df(df, factors, names, options)` | `Factanal_Result`; free with `factanal_destroy` |
| `cancor(x, y, options)`, `cancor_from_df(df, x_names, y_names, options)` | `Cancor_Result`; free with `cancor_destroy` |
| `lda(x, groups, options)`, `lda_from_df(df, group, names, options)` | `Lda_Result`; free with `lda_destroy` |
| `lda_predict(&r, newdata, prior, dimen)` | `Lda_Prediction`; free with `lda_prediction_destroy` |
| `distances(x, metric, p)` | condensed dissimilarities (to `delete`) |
| `hclust(d, method, members)`, `hclust_rows(x, method, metric)` | `Hclust_Result`; free with `hclust_destroy` |
| `cutree(&r, k)`, `cutree_height(&r, h)` | cluster of each observation (to `delete`) |
| `cophenetic(&r)`, `hclust_scipy_linkage(&r)` | condensed cophenetic distances; scipy's Z, (n-1) x 4 (to `delete`) |
| `parallel_analysis(x, options)`, `parallel_analysis_from_cor(r, n_obs, options)` | `Parallel_Result`; free with `parallel_destroy` |
| `map_test(x)`, `map_test_from_cor(r)` | `Map_Result`; free with `map_destroy` |
| `factor_congruence(a, b, p)` | ka x kb congruence coefficients (to `delete`) |
| `cronbach_alpha(x, confidence)`, `cronbach_alpha_from_df(df, names, confidence)` | `Alpha_Result`; free with `alpha_destroy` |
| `mcdonald_omega(x, factors)`, `mcdonald_omega_from_df(df, names, factors)` | `Omega_Result`; free with `omega_destroy` |
| `icc(x, confidence)`, `icc_from_df(df, raters, confidence)` | `Icc_Result` |

Types: `Pca_Options`, `Pca_Result`, `Rotation_Method`, `Rotation_Options`, `Rotation_Result`, `Factor_Scores`, `Factanal_Options`, `Factanal_Result`, `Cancor_Options`, `Cancor_Test`, `Cancor_Result`, `Lda_Method`, `Lda_Options`, `Lda_Result`, `Lda_Prediction`, `Distance_Metric`, `Linkage`, `Hclust_Result`, `Parallel_Options`, `Parallel_Result`, `Map_Result`, `Alpha_Drop`, `Alpha_Item`, `Alpha_Result`, `Omega_Result`, `Icc_Type`, `Icc_Row`, `Icc_Result`.

### Trends, change points and extremes

| Procedure | Returns |
|---|---|
| `mann_kendall(x, options)` | `Mann_Kendall_Result` |
| `seasonal_mann_kendall(x, period, options)` | `Seasonal_Mann_Kendall_Result`; free with `seasonal_mann_kendall_destroy` |
| `sens_slope(x, t, confidence)` | `Sens_Slope_Result` |
| `pettitt_test(x)` | `Pettitt_Result` |
| `gev_return_level(fit, x, period, confidence, method)` | `Return_Level` |
| `gev_regression(y, x, names, z, scale_names, options)` | `Gev_Regression_Result`; free with `gev_regression_destroy` |
| `gev_regression_distribution(&r, x_row, z_row)` | the `Gen_Extreme` at those covariates |
| `gev_regression_return_level(&r, period, x_row, z_row, confidence)` | `Return_Level` (delta method) |
| `changepoints(x, options)` | `Changepoint_Result`; free with `changepoint_destroy` |
| `breakpoints(y, x, options)` | `Breakpoints_Result`; free with `breakpoints_destroy` |
| `mean_residual_life(x, thresholds, confidence)` | `[]Mean_Excess` |
| `gpd_threshold_stability(x, thresholds, confidence)` | `[]Threshold_Fit` |
| `decluster_runs(x, threshold, run_length)` | `[]Cluster` |
| `extremal_index(x, threshold)` | `Extremal_Index` |
| `pot_fit(x, threshold, options)` | `Pot_Result`; free with `pot_destroy` |
| `pot_return_level(&r, period, confidence, method)` | `Return_Level` |
| `pot_return_period(&r, level)` | the return period in years |

Types: `Mann_Kendall_Options`, `Mann_Kendall_Result`, `Seasonal_Mann_Kendall_Result`, `Sens_Slope_Result`, `Pettitt_Result`, `Return_Level_Method`, `Return_Level`, `Gev_Regression_Options`, `Gev_Regression_Result`, `Change_Type`, `Changepoint_Method`, `Changepoint_Penalty`, `Changepoint_Options`, `Segment`, `Changepoint_Result`, `Breakpoints_Options`, `Breakpoints_Result`, `Mean_Excess`, `Threshold_Fit`, `Cluster`, `Extremal_Index`, `Pot_Options`, `Pot_Result`.

### Spectral analysis

| Procedure | Returns |
|---|---|
| `fft.fft(x)`, `fft.ifft(x)`, `fft.rfft(x)`, `fft.irfft(X, n)` | new slices (`wotan/fft`) |
| `fft.fft_inplace(x, inverse)`, `fft.next_fast_len(n)` | |
| `spec_pgram(x, options)` | `Spectrum`; free with `spectrum_destroy` |
| `spectrum_ci(&s, confidence)` | the multiplicative interval (lower, upper) |
| `cross_spectrum(x, y, options)` | `Cross_Spectrum`; free with `cross_spectrum_destroy` |
| `coherency_ci(&c, k, confidence)`, `phase_ci(&c, k, confidence)` | intervals at index k |
| `ar_yule_walker(x, order, order_max, demean)` | `Ar_Result`; free with `ar_destroy` |
| `spec_ar(x, order, n_freq, frequency)` | `Spectrum` |
| `welch(x, options)` | `Spectrum` |
| `fisher_g_test(x, frequency)` | `Periodicity_Test` |
| `cumulative_periodogram_test(x, taper)` | `Periodicity_Test` and the cumulative curve |

Types: `Detrend`, `Spectrum_Options`, `Spectrum_Method`, `Spectrum`, `Cross_Spectrum`, `Ar_Result`, `Window`, `Welch_Scaling`, `Welch_Detrend`, `Welch_Options`, `Periodicity_Test`.
