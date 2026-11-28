# Statistics guide (`stats`)

The `stats` package holds classical statistics:
- **Probability distributions** and the special functions behind them: densities, cumulative probabilities and their tails, quantiles, moments and random draws for eleven distributions.
- **Hypothesis tests:** t- and z-tests, tests and intervals for proportions, chi-squared and Fisher's exact test, rank tests, Kolmogorov-Smirnov and normality tests, tests for equal variances, correlation tests, and corrections for multiple testing.
- **Analysis of variance:** one-way ANOVA (classical, Welch, Brown-Forsythe), factorial ANOVA with Type I, II or III sums of squares, effect sizes, and Tukey's HSD comparisons.
- **Generalized linear models:** Gaussian, binomial, Poisson, gamma, inverse Gaussian and negative binomial regression with any of eight links, offsets, likelihood-ratio tests and a summary table.

All of it matches scipy.stats, statsmodels and R, at their accuracy or better.

## Contents

1. [Setup](#1-setup)
2. [Distributions as values](#2-distributions-as-values)
3. [Continuous distributions](#3-continuous-distributions)
4. [Discrete distributions](#4-discrete-distributions)
5. [Tails and quantiles](#5-tails-and-quantiles)
6. [Random draws](#6-random-draws)
7. [Special functions](#7-special-functions)
8. [Hypothesis tests: conventions](#8-hypothesis-tests-conventions)
9. [Means](#9-means)
10. [Proportions and counts](#10-proportions-and-counts)
11. [Rank tests](#11-rank-tests)
12. [Distribution and normality tests](#12-distribution-and-normality-tests)
13. [Variances and correlation](#13-variances-and-correlation)
14. [Multiple testing](#14-multiple-testing)
15. [Tests on DataFrame columns](#15-tests-on-dataframe-columns)
16. [Analysis of variance](#16-analysis-of-variance)
17. [Generalized linear models](#17-generalized-linear-models)
18. [Accuracy and validation](#18-accuracy-and-validation)
19. [Quick reference](#19-quick-reference)

## 1. Setup

```odin
import st "wotan/stats"
import "core:fmt"
```

The distributions and special functions allocate nothing except `sample`, which returns a slice to `delete`. The tests take slices and return their results by value; their scratch memory comes from `context.temp_allocator` and is released before they return. Only `p_adjust`, the DataFrame helpers of section 15, the ANOVA tables and Tukey's HSD (section 16) and the GLM results (section 17) return memory to free.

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
| `Studentized_Range` | `k` > 1 groups, `df` > 0 (`+Inf` allowed) | x ≥ 0 | `studentized_range(k, df)`; `cdf`, `sf`, `ppf` and `isf` only |

Degrees of freedom and shapes may be any positive real, not only integers. A density that is infinite at the edge of its support, such as Gamma with shape below 1 at 0, is `+Inf` there.

Where a moment does not exist, `mean` and `variance` follow scipy: `+Inf` where the integral diverges (the mean of t with df ≤ 1, the variance of t with 1 < df ≤ 2, F's mean for d2 ≤ 2 and variance for d2 ≤ 4) and NaN where it is undefined (the variance of t with df ≤ 1).

## 4. Discrete distributions

| Struct | Parameters | Values | scipy.stats equivalent |
|---|---|---|---|
| `Binomial` | `n` ≥ 0 trials (int), success probability `p` | 0 .. n | `binom(n, p)` |
| `Poisson` | mean `lambda` ≥ 0 | 0, 1, 2, ... | `poisson(lambda)` |
| `Negative_Binomial` | `n` > 0 successes (any real), success probability `p` | the failures before the n-th success | `nbinom(n, p)` |

The value is passed as an `f64`. `pmf` of a non-integer is 0, and `cdf` and `sf` round the value down, so `cdf(d, 2.5)` is `cdf(d, 2)`. The probabilities use Loader's saddle-point form, as R does. It keeps full precision where the factorials of the textbook formula overflow or cancel, for example for a binomial with ten million trials.

`ppf(d, p)` is the smallest k with `cdf(k) ≥ p`, and `isf(d, q)` the smallest k with `sf(k) ≤ q`, both as in scipy. So `ppf(d, 0)` is -1, and `ppf(d, 1)` is n for the binomial and `+Inf` for the unbounded distributions. Quantiles are returned as `f64` for that reason.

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
| exponential | inversion |
| Poisson | multiplying uniforms for a mean below 10, Hörmann's PTRS above |
| binomial | inversion for n·min(p, 1 - p) below 10, Hörmann's BTRS above |
| negative binomial | a Poisson draw with a gamma-distributed mean |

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

## 8. Hypothesis tests: conventions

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

## 9. Means

| Procedure | Tests | Like |
|---|---|---|
| `t_test_one_sample(x, mu)` | mean of x = mu | scipy `ttest_1samp` |
| `t_test_paired(x, y, mu)` | mean of x[i] - y[i] = mu | scipy `ttest_rel` |
| `t_test_two_sample(x, y, mu, equal_var)` | mean(x) - mean(y) = mu | statsmodels `ttest_ind`, R `t.test` |
| `z_test_one_sample(x, mu)`, `z_test_two_sample(x, y, mu)` | the same with the normal distribution as reference | statsmodels `ztest` |

`t_test_two_sample` is Welch's test by default, which does not assume equal variances (R's default). `equal_var = true` gives Student's test with the pooled variance, scipy's default. The z-tests use the sample variance, pooled for two samples; they suit large samples. Each test needs two values per sample.

`estimate` is the mean or the difference of means, and the interval is around it. For data with a large common offset, such as prices near 10^6 that differ in the decimals, the means are taken relative to a value of the sample, so their difference keeps its digits.

## 10. Proportions and counts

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
- `chi_square_contingency` takes the table row-major with its number of columns. `crosstab` (section 15) builds one from two DataFrame columns. A 2 x 2 table gets Yates' continuity correction unless `correction = false`. The optional `expected` slice receives the expected counts. Every row and column must have a positive total.
- Both take `divergence` for the Cressie-Read family: `.Pearson` (the usual statistic), `.Log_Likelihood` (the G-test), `.Freeman_Tukey`, `.Mod_Log_Likelihood`, `.Neyman`, `.Cressie_Read`.

**Fisher's test** reports the sample odds ratio ad / (bc), as scipy does; R reports the conditional maximum-likelihood estimate instead. `.Less` tests for an odds ratio below 1. A table with a zero row or column total gives p = 1 and a NaN odds ratio.

## 11. Rank tests

| Procedure | Tests | Auto is exact when |
|---|---|---|
| `mann_whitney_u(x, y)` | x and y come from the same distribution (Wilcoxon rank-sum) | a sample has at most 8 values and there are no ties |
| `wilcoxon_signed_rank(x, y)` | the differences x - y (or x alone, with `y = nil`) are symmetric about 0 | at most 50 differences, without zeros or ties |
| `kruskal_wallis(samples)` | k samples come from the same distribution | (chi-squared approximation) |

**The statistics:**
- `mann_whitney_u` reports U for x: the number of pairs with x[i] > y[j], ties counting 1/2. `.Greater` tests for x tending to be larger.
- `wilcoxon_signed_rank` reports the smaller rank sum for a two-sided test and the positive rank sum for a one-sided one.

The asymptotic p-values correct for ties. The Mann-Whitney approximation applies a continuity correction unless `continuity = false`; the Wilcoxon one applies it only with `correction = true`. This follows scipy's defaults; R's `wilcox.test` corrects by default, so its p-values differ slightly.

**Zeros in `wilcoxon_signed_rank`** are handled by `zero_method`:
- `.Wilcox` (default): drop them.
- `.Pratt`: rank them, then drop them.
- `.Zsplit`: split their ranks between the two sums.

**Exact distributions.** The exact Mann-Whitney distribution is counted in 128-bit integers while the number of arrangements fits (up to about 60 x 60 values), and in floating point beyond. The Wilcoxon and Kendall distributions are built in floating point for any size. All three agree with integer counts to about 1e-14. Asking for `method = .Exact` on data with ties ignores the ties.

## 12. Distribution and normality tests

| Procedure | Tests | Like |
|---|---|---|
| `ks_test_one_sample(x, dist)` | x comes from `dist`, any distribution of section 3 with fixed parameters | scipy `kstest` |
| `ks_test_one_sample_fn(x, cdf)` | the same, for a cdf procedure of your own | |
| `ks_test_two_sample(x, y)` | x and y come from the same distribution | scipy `ks_2samp` |
| `shapiro_wilk(x)` | normality, 3 or more values | R `shapiro.test`, scipy `shapiro` |
| `anderson_darling(x)` | normality, with critical values | scipy `anderson`, statsmodels `normal_ad` |
| `dagostino_pearson(x)` | normality from skewness and kurtosis together, 8 or more values | scipy `normaltest` |
| `skew_test(x)`, `kurtosis_test(x)` | normal skewness, normal kurtosis | scipy `skewtest`, `kurtosistest` |
| `jarque_bera(x)` | normality from skewness and kurtosis, for large samples | scipy `jarque_bera` |

**Kolmogorov-Smirnov.**
- The one-sample test uses the exact distribution of D for any n, by the algorithms scipy uses: Durbin's matrix, Pomeranz's recursion and the Pelz-Good series. `.Asymptotic` uses Kolmogorov's limit.
- The one-sided statistics are D+ = sup(F_n - F) for `.Greater` and D- for `.Less`. They have exact p-values from the Birnbaum-Tingey formula.
- The two-sample test is exact by lattice-path counting when both samples have at most 10,000 values (`.Auto`); larger samples use the asymptotic distribution. An exact p-value reports D rounded to the lattice of the sample sizes, as scipy does.
- The one-sided two-sample test stays exact for sizes where scipy's exact method overflows and falls back to an approximation (1000 x 1500, say).

**Shapiro-Wilk** uses Royston's algorithm (AS R94), computed in double precision throughout as R does. scipy's version runs in single precision, so its W differs from R's and this one by up to about 1e-6 (6e-5 for 5000 values), and its p-values by up to a few percent for large samples. Samples above 5000 are accepted; the p-value approximation was fitted up to 5000.

**Anderson-Darling** estimates the mean and standard deviation from the data. `critical_values[i]` belongs to the significance level `ANDERSON_LEVELS[i]` (15, 10, 5, 2.5 and 1 %): A² above it rejects normality at that level. `p_value` is D'Agostino and Stephens' approximation, as statsmodels' `normal_ad`.

## 13. Variances and correlation

| Procedure | Tests | Like |
|---|---|---|
| `levene(samples, center)` | equal variances; F statistic with `df` and `df2` | scipy `levene` |
| `bartlett(samples)` | equal variances, assuming normal data | scipy `bartlett` |
| `pearson(x, y)` | zero linear correlation; r with a Fisher-z interval | scipy `pearsonr` |
| `spearman(x, y)` | zero rank correlation (rho); t approximation | scipy `spearmanr` |
| `kendall(x, y)` | zero rank correlation (tau-b) | scipy `kendalltau` |

**Levene.** `center` is `.Median` by default (the Brown-Forsythe test, robust to non-normal data). `.Mean` gives Levene's original test. `.Trimmed` uses the trimmed mean and trims the samples by `proportion_to_cut` at each end. Bartlett's test is more powerful for normal data but misleading otherwise.

**Pearson** tests with the exact distribution of r for normal data. Its interval uses Fisher's z and needs 4 pairs. scipy 1.10.0's one-sided p-values are wrong for negative r; these are correct.

**Kendall** handles ties (tau-b). `.Auto` is exact without ties for up to 33 pairs; otherwise it uses the normal approximation with the variance corrected for ties. Its run time is O(n log n). Spearman and Kendall leave the interval NaN.

## 14. Multiple testing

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

## 15. Tests on DataFrame columns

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

## 16. Analysis of variance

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

## 17. Generalized linear models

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

statsmodels' `aic` does not count the scale, and its `bic` in 0.13 is deviance-based. The values here are R's `AIC` and `BIC`.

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
- **A String predictor** with L labels enters as L − 1 indicator columns against its first label in sorted order. They are named `"name[T.label]"`, as in patsy and R's treatment contrasts.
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

### Tests and prediction

- **`glm_lr_test(&restricted, &full)`:** the likelihood-ratio test of nested models, 2(llf_full − llf_restricted) against χ² with the difference in the number of coefficients. Both fits need the same family and observations.
- **`glm_predict(&res, x, offset)`:** returns μ for new rows. Pass the predictors as at fitting, without the intercept column.
- **`glm_summary(&res, allocator)`:** returns the table above as a string.

### Accuracy

The coefficients come from a QR decomposition of the weighted design at every step, not from the normal equations. Each step solves for the change in β from the working residuals, so data far from zero (values near 10^6) keep their digits.

## 18. Accuracy and validation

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

`stats_tests_test` checks the tests on published data with known answers (Student's sleep data, Mendel's peas, the tea-tasting and twin-conviction tables, the Hollander & Wolfe examples of R's documentation), the exact distributions above, the conventions of section 8 and the DataFrame helpers.

### Analysis of variance

| What | Reference | Cases | wotan | scipy 1.10 / statsmodels |
|---|---|---|---|---|
| one-way ANOVA: classical, Welch, Brown-Forsythe | exact rational sums, 40-digit F tails | 180 | 5.8e-14 | |
| factorial ANOVA, Types I / II / III, balanced and unbalanced, one to three factors | exact rational least squares | 192 | 5.3e-13 | statsmodels agrees to 3e-15 |
| studentized range, k = 2 | Student's t, which it equals for k = 2 (mpmath) | 56 | 2.1e-14 | |
| studentized range, k = 3 to 50, df 1 to 10^6 and +Inf, both tails | 30-digit double integrals | 19 | 2.2e-15 | 3.4e-8 at df = 2.5, 1.6e-5 at df = 10^6, 13 times too large at sf = 8.8e-16 |
| Tukey's HSD p-values | 30-digit double integrals | 3 | 2.0e-15 | scipy's `tukey_hsd`: 1.6e-3 for small p-values |

The data sets had values near 0 and near 5 x 10^5, and 2 to 70 observations.

`stats_anova_test` checks one-way and factorial ANOVA on R's `PlantGrowth` and `ToothGrowth` data, also unbalanced. It checks the studentized range against Student's t and the integrals, Tukey's HSD against the integrals and R's `TukeyHSD`, and the conventions.

### Generalized linear models

57 models were fitted on generated data and compared with IRLS run to convergence in 40-digit mpmath, an implementation independent of this one. They covered:
- every family, with canonical and other links (identity, log, sqrt, probit, cloglog);
- offsets, binomial trials, the negative binomial with fixed and estimated α, and models without an intercept;
- responses near 10^6;
- 25 to 120 observations and one to three predictors.

The largest relative error over coefficients, standard errors, deviances, Pearson's χ², scale, llf, AIC, BIC and α was 4.7e-14. statsmodels 0.13.5, fitted with `tol = 1e-15`, was off by up to 7.9e-8 (binomial with cloglog link) and 3e-9 for responses near 10^6.

`stats_glm_test` fits the families on published data: Dobson's counts and McCullagh & Nelder's clotting times from R's `?glm`, the budworm data and `warpbreaks`. It checks them against the 40-digit fits, and checks the DataFrame entry, the likelihood-ratio test, prediction, the summary and the conventions.

## 19. Quick reference

### Distributions

| Distribution | Struct | Procedures (`<prefix>_pdf`, `_cdf`, ...) |
|---|---|---|
| normal | `Normal{mu, sigma}`, `STANDARD_NORMAL` | `normal_` |
| log-normal | `Log_Normal{mu, sigma}` | `log_normal_` |
| Student's t | `Student_T{df}` | `student_t_` |
| chi-squared | `Chi_Squared{df}` | `chi_squared_` |
| F | `Fisher_F{d1, d2}` | `fisher_f_` |
| gamma | `Gamma{shape, scale}` | `gamma_` |
| beta | `Beta{a, b}` | `beta_` |
| exponential | `Exponential{rate}` | `exponential_` |
| binomial | `Binomial{n, p}` | `binomial_` |
| Poisson | `Poisson{lambda}` | `poisson_` |
| negative binomial | `Negative_Binomial{n, p}` | `negative_binomial_` |

| Group | Takes |
|---|---|
| `pdf`, `logpdf` | the continuous distributions |
| `pmf`, `logpmf` | the discrete distributions |
| `cdf`, `sf`, `ppf`, `isf`, `mean`, `variance`, `random`, `sample` | all |

Special functions: `gamma_p`, `gamma_q`, `gamma_pq`, `gamma_p_inv`, `gamma_q_inv`, `beta_inc`, `beta_inc_c`, `beta_inc_pair`, `beta_inc_inv`, `beta_inc_inv_pair`, `log_beta`, `log_gamma`, `expm1`, `log1pmx`, `erf_inv`, `erfc_inv`, `digamma`, `trigamma`.

### Hypothesis tests

| Area | Procedures |
|---|---|
| means | `t_test_one_sample`, `t_test_paired`, `t_test_two_sample`, `z_test_one_sample`, `z_test_two_sample` |
| proportions | `binomial_test`, `proportion_ci`, `proportion_z_test_one_sample`, `proportion_z_test_two_sample` |
| counts | `chi_square_test`, `chi_square_contingency`, `fisher_exact` |
| ranks | `mann_whitney_u`, `wilcoxon_signed_rank`, `kruskal_wallis` |
| distributions | `ks_test_one_sample`, `ks_test_one_sample_fn`, `ks_test_two_sample` |
| normality | `shapiro_wilk`, `anderson_darling`, `dagostino_pearson`, `skew_test`, `kurtosis_test`, `jarque_bera` |
| variances | `levene`, `bartlett` |
| correlation | `pearson`, `spearman`, `kendall` |
| multiple testing | `p_adjust` |
| DataFrame input | `column_values`, `paired_values`, `grouped_values` / `groups_destroy`, `crosstab` / `table_destroy` |

### Analysis of variance

| Procedure | Returns |
|---|---|
| `anova_oneway(samples, variance)` | `Oneway_Result`; `variance` is `.Equal`, `.Welch` or `.Brown_Forsythe` |
| `anova(y, factors, names, interactions, type)` | `Anova_Table`; `type` is `.I`, `.II` or `.III`; free with `anova_table_destroy` |
| `anova_from_df(&df, response, factors, interactions, type)` | `Anova_Table` from DataFrame columns |
| `tukey_hsd(samples, confidence)` | `Tukey_Result` of `Tukey_Pair`s; free with `tukey_destroy` |
| `studentized_range_cdf`, `_sf`, `_ppf`, `_isf` | the `Studentized_Range{k, df}` distribution |

Types: `Oneway_Variance`, `Oneway_Result`, `Anova_Type`, `Anova_Term`, `Anova_Table`, `Tukey_Pair`, `Tukey_Result`, `Studentized_Range`.

### Generalized linear models

| Procedure | Returns |
|---|---|
| `glm(y, x, names, family, options)` | `Glm_Result`; free with `glm_destroy` |
| `glm_from_df(&df, response, predictors, family, options, trials, offset)` | `Glm_Result` from DataFrame columns, String predictors as indicators |
| `glm_lr_test(&restricted, &full)` | `Test_Result` of the likelihood-ratio test |
| `glm_predict(&res, x, offset)` | μ for new rows |
| `glm_summary(&res)` | the summary table as a string |

Types: `Family`, `Link`, `Glm_Options`, `Glm_Result`.

Types: `Alternative`, `Method`, `Test_Result`, `Mean_Test_Result`, `Binomial_Test_Result`, `Fisher_Result`, `Correlation_Result`, `Anderson_Result` and `ANDERSON_LEVELS`, `CI_Method`, `Divergence`, `Zero_Method`, `Levene_Center`, `P_Adjust`, `Groups`, `Table`.
