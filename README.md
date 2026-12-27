<p align="center">
  <img src="https://raw.githubusercontent.com/benes83-fra/wotan/main/wotan%20logo.png" width="240" alt="Wotan logo">
</p>

<h1 align="center">Wotan</h1>

<p align="center">
  DataFrames, statistics, machine learning and quantitative finance, written in <a href="https://odin-lang.org/">Odin</a>.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/language-Odin-1e90ff.svg" alt="Odin">
  <img src="https://img.shields.io/badge/status-active%20development-orange.svg" alt="Status: active development">
</p>

---

Wotan is a library for data analysis, statistics and quantitative finance in Odin. It started as a typed DataFrame and grew into a toolkit covering classical statistics, time series, classical ML, a small autograd and deep learning stack, and a large set of finance models. It has no Python runtime dependency. The only external library is libcurl, used for HTTP requests. Parquet, Excel and PNG are read and written in pure Odin, including the Snappy and Zstandard codecs.

> **Status:** Wotan covers a lot of ground, but it is still a work in progress. APIs can change between commits and documentation is thin in places. Most modules are checked against reference implementations (QuantLib, statsmodels, SciPy, R, scikit-learn, PyTorch, Hugging Face, and high-precision mpmath values) in the test suite. Bug reports and feedback are very welcome. Planned Version 1.0 is tied to the arrival of Odin 1.0, since this will guarantee a high degree of stability. Recently a few breaking changes in the Odin compiler has force me to stay up to date.
>
> **Compiler:** Wotan needs Odin **dev-2026-12 or newer**. Older compilers fail to build it. See [Requirements](#requirements).

## Contents

- [Features](#features)
- [Getting started](#getting-started)
- [Examples](#examples)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Optional: pretrained weights](#optional-pretrained-weights)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

## Features

**Data handling** (`core`, `importer`, `exporter`)
- Typed columns: `Int`, `Float`, `String`, `Bool`, `Date`, `Time`, `Datetime`, `Duration`
- Slicing, column selection, sorting, boolean masks and filtering
- Expression-based `select` (arithmetic, type conversion, custom procs)
- GroupBy with aggregations; inner, left, right and outer joins on one or more keys
- Read and write CSV, JSON, JSONL, HTML tables, Excel (`.xlsx`) and Parquet (Snappy, gzip, Zstandard and LZ4; column selection, row filters, nested columns, file metadata with `parquet_info`)
- Date, time and datetime arithmetic to the nanosecond; durations; time zones

**Statistics** (`stats`)
- Distributions: normal, log-normal, t, chi-squared, F, gamma, beta, exponential, uniform, Cauchy, Laplace, logistic, Gumbel, Weibull, generalized extreme value, Pareto, generalized Pareto, binomial, Poisson, negative binomial, geometric, hypergeometric, beta-binomial, inverse gamma, scaled t, and noncentral t, chi-squared and F. Each has densities, tails and quantiles accurate far into the tails, moments and random draws. Dirichlet, multivariate normal and t, Wishart and inverse Wishart densities and draws
- Descriptive statistics: quantiles of R's nine types, skewness and kurtosis (three estimators, standard errors), ECDF, weighted means and variances, `describe` for samples and DataFrame columns
- Fitting distributions: maximum likelihood fits with standard errors and AIC for 18 distributions; probability (Q-Q) plots
- Special functions: incomplete gamma and beta functions and their inverses, digamma, trigamma
- Hypothesis tests: t (Student, Welch, paired), z, binomial and proportion tests, chi-squared, Fisher's exact, Mann–Whitney, Wilcoxon, Kruskal–Wallis, Kolmogorov–Smirnov, Shapiro–Wilk, Shapiro–Francia, Anderson–Darling, Jarque–Bera, Levene, Bartlett, correlation tests; Poisson and Cochran–Armitage trend tests, Mood's median, Brunner–Munzel and Jonckheere–Terpstra tests, Fligner–Killeen, Ansari–Bradley and Mood scale tests, Cramér–von Mises, k-sample Anderson–Darling and runs tests, partial correlation and comparisons of correlations; multiple-testing corrections
- ANOVA: one-way (also Welch and Brown–Forsythe), factorial with Type I/II/III sums of squares, Tukey's HSD, Games–Howell, Dunnett
- Paired and repeated measures: sign test, McNemar, Bowker, Stuart–Maxwell, Cochran's Q, Friedman, Page's trend test, repeated-measures ANOVA with sphericity corrections
- Nonparametric extras: Cohen's and Fleiss' kappa, Krippendorff's alpha, Dunn's test, permutation tests, bootstrap intervals (BCa; moving-block and stationary bootstraps for time series), kernel density estimation with R's bandwidth rules
- Generalized linear models: Gaussian, binomial, Poisson, gamma, inverse Gaussian and negative binomial families with any link, offsets and likelihood-ratio tests; residuals and influence measures (Cook's distance, DFFITS, DFBETAS), VIF and GVIF, `drop1` / `add1` and stepwise selection by AIC or BIC
- Nonlinear least squares (`nls`) with standard errors and profile confidence intervals
- Inference on fitted models: prediction standard errors and intervals, robust (HC0-HC3, Newey-West, clustered) covariances, Wald tests of linear hypotheses, contrasts with single-step, Tukey and p-value adjustments, estimated marginal means, Box-Cox and Yeo-Johnson transformations
- Quantile regression (exact, with R's standard errors), robust M-regression (Huber, bisquare, Hampel, Andrew), ordinal regression (ordered logit, probit and other links), multinomial logit
- Zero-inflated and hurdle count models, Tobit, beta regression, parametric survival (Weibull, log-normal, log-logistic; right, left and interval censoring), GEE for clustered data
- Survival analysis: Kaplan–Meier and Nelson–Aalen, log-rank tests (with weights and strata), Cox proportional hazards with (start, stop] data, time-varying covariates, case weights and robust variances, Cox residuals and the proportional-hazards test (`cox.zph`); competing risks: cumulative incidence, Gray's test, Fine–Gray regression
- Linear mixed models (REML or ML) with random intercepts and slopes; generalized linear mixed models (binomial, Poisson) by the Laplace approximation or adaptive Gauss-Hermite quadrature, as `lme4::glmer`
- Trends and extremes: Mann–Kendall (seasonal, Hamed–Rao), Sen's slope, Pettitt's change point, multiple change points (PELT, binary segmentation) and structural breaks in regression (Bai–Perron), GEV return levels with profile-likelihood intervals, GEV regression, and peaks over threshold (threshold diagnostics, declustering, the extremal index, GPD return levels)
- Spectral analysis: raw and smoothed periodograms, autoregressive spectra, Welch's method, coherency and phase, Fisher's g and the cumulative periodogram test, on an FFT of any length (`wotan/fft`)
- Smoothing: lowess, loess (1 to 4 predictors, robust fits, standard errors, anova), B-spline and natural spline bases (`bs`, `ns`, `splineDesign`), smoothing splines (`smooth.spline` with GCV, CV or df), generalized additive models (backfitting with smoothing-spline terms, any GLM family)
- Effect sizes with confidence intervals (d, g, η², ω², Cramér's V, odds and risk ratios), equivalence tests (TOST), Cochran–Mantel–Haenszel and Breslow–Day tests
- Robust statistics: trimmed means and Yuen's tests, MAD, Qn and Sn, Huber and Tukey M-estimators
- Meta-analysis: random-effects models (REML, DerSimonian-Laird, Paule-Mandel and more), meta-regression, subgroups, effect sizes from summary data, Mantel-Haenszel and Peto, Egger, Begg and trim-and-fill, forest and funnel plots
- Power analysis and sample sizes for t, z, ANOVA, chi-squared and F tests; Cohen's effect sizes
- Multivariate: normal and t probabilities, Hotelling's T² (also with unequal covariances), MANOVA, Box's M, Mardia, Henze–Zirkler and Royston normality tests, Bartlett's sphericity test
- Components, factors and clusters: PCA, varimax / quartimax / equamax / promax rotations, maximum-likelihood factor analysis, canonical correlation, linear discriminant analysis, hierarchical clustering (R's eight methods), Cronbach's alpha, intraclass correlations
- Works on slices and directly on DataFrame columns

**Bayesian statistics** (`bayes`)
- Conjugate models with posteriors, predictive distributions and evidences (Bayes factors): binomial, Poisson (with exposures), exponential, normal (known variance, or unknown mean and variance with the reference prior), multivariate normal (normal-inverse-Wishart) and multinomial (Dirichlet)
- Equal-tailed and highest-density credible intervals of distributions, summaries of posterior draws
- MCMC sampling from any log density: the no-U-turn sampler with Stan's step-size and metric adaptation (diagonal or dense metric), adaptive random-walk Metropolis, slice sampling; chains in parallel, reproducible with any number of threads; sequential Monte Carlo with adaptive tempering (as PyMC's sample_smc) for posteriors with several modes and the evidence
- MCMC diagnostics: rank-normalized R-hat, bulk and tail effective sample sizes, Monte Carlo standard errors (as R's posterior and ArviZ)
- The Laplace approximation; Pareto-smoothed importance sampling, PSIS leave-one-out cross-validation and WAIC (as R's loo)
- Default Bayes factors (as R's BayesFactor): JZS t-tests (one-sample, paired, two-sample, directional), correlation, proportion, contingency tables under every sampling plan (Gunel-Dickey), linear regression with Zellner-Siow and hyper-g priors; bridge sampling of the evidence of any sampled model
- Bayesian linear regression with the conjugate normal-inverse-gamma prior (exact posterior, predictive and evidence); model averaging over all subsets of predictors with g-priors and beta-binomial or uniform model priors (as R's BAS): inclusion probabilities, averaged coefficients and predictions, enumeration up to 20 predictors and MC3 beyond
- Random-effects meta-analysis (as R's bayesmeta): exact posteriors of the overall effect, the heterogeneity, each study's effect and a new study's, under half-normal, half-Cauchy, half-t, exponential, uniform and Jeffreys priors; Bayes factors for an effect and for heterogeneity
- Bayesian GLMs (as R's rstanarm and brms): Gaussian, Student t, binomial, Poisson, negative binomial, gamma, ordinal (cumulative logit) and beta models with offsets and trials; survival times (exponential, Weibull, lognormal) and tobit models with right-, left- and interval-censored observations; zero-inflated and hurdle Poisson and negative binomial counts, with predictors of the zero probability; varying intercepts and slopes with LKJ-correlated effects, crossed and nested groupings; the regularized horseshoe; sampled by NUTS with the analytic gradient; weakly informative defaults; pointwise log likelihood for LOO
- Your own models: constrained parameters (positive, bounded, simplexes, ordered vectors, Cholesky factors of correlation and covariance matrices) and log densities written as tensor graphs, with gradients from the tensor package's automatic differentiation, for NUTS, Laplace and bridge sampling
- Model checking and decisions: posterior and prior predictive checks, LOO-PIT, divergence and E-BFMI warnings, prior and likelihood sensitivity by power-scaling (as R's priorsense, with moment matching), simulation-based calibration, K-fold cross-validation, stacking and pseudo-BMA+ model weights, ROPE and probability of direction, exact A/B comparisons of proportions and rates, the Bayesian bootstrap; trace, rank, autocorrelation, interval, pairs (with divergences), energy, posterior density, Pareto k, predictive-check and PIT-ECDF plots (with simultaneous bands)
- Gaussian processes: regression with the exact marginal likelihood (squared exponential, Matérn, rational quadratic, periodic, linear and ARD kernels, sums of them, mean functions), type-II maximum likelihood or NUTS over the hyperparameters, binary classification by the Laplace approximation, sparse regression through inducing inputs (VFE and FITC, O(n M²)); latent GPs in tensor models through the tensor package's Cholesky factor and triangular solves (with GPU kernels)
- Variational inference: Pathfinder and ADVI (mean-field and full-rank, deterministic or Stan's stochastic algorithm) for any log density, with the Pareto k̂ diagnostic; any model can use it as its sampler
- Mixture models: finite and Dirichlet process Gaussian mixtures by collapsed Gibbs sampling, label switching handled by Stephens' relabeling, and mixtures of any components in your own tensor models
- Time series: dynamic linear models (local level, local linear and smooth trends, seasonals, regression effects, missing values) with the exact diffuse likelihood, sampled by NUTS with the states drawn by the simulation smoother, and forecasts; Bayesian change points for normal, Poisson and 0/1 data, exact offline (change probabilities, number of changes, segment profiles) and online (BOCPD); stochastic volatility as a tensor model

**Time series and linear algebra** (`analytics`, `linalg`)
- Linear algebra: LU, QR, Cholesky (also banded), SVD and symmetric eigen decompositions, eigenvalues of general matrices, with SIMD kernels
- Rolling and exponentially weighted statistics, rolling covariance and PCA
- ARMA, ARIMA, SARIMA and ARIMAX (regression with ARIMA errors)
- GARCH with any variance equation (GARCH, GJR, EGARCH) and error distribution (normal, Student-t, GED); regime-switching GARCH
- VAR with impulse responses, Granger causality, Engle–Granger and Johansen cointegration
- HP filter, classical and STL decomposition, Holt–Winters
- Diagnostics: ACF/PACF, Ljung–Box, Jarque–Bera, ADF, KPSS, Phillips–Perron; Durbin–Watson, ARCH-LM, Breusch–Pagan, White, Breusch–Godfrey
- Kalman filter and RTS smoother, EKF, UKF
- Numerical solvers (`optimize`): root finding, scalar minimisation, damped Newton, finite-difference Hessians, Nelder–Mead, L-BFGS, Levenberg–Marquardt least squares, calibration, linear assignment ([optimize guide](docs/optimize_guide.md))

**Machine learning** (`analytics/ML`)
- OLS (with HC0–HC3, Newey–West and clustered standard errors), WLS, GLS, Ridge, Lasso, ElasticNet
- Logistic regression, naive Bayes, KNN (with `predict_proba`), k-means, Gaussian mixtures by EM (four covariance types, BIC selection), adjusted Rand index
- Decision trees, random forests, gradient boosting (with early stopping)
- SVM, kernel SVM, SVR
- Sample weights and balanced class weights
- Standard, min-max and robust scalers; pipelines, grid and random search
- K-fold, stratified and time-series cross-validation
- Metrics, including ROC AUC, average precision, log loss and Brier score; model serialization

**Deep learning** (`tensor`, `nn`, `optimize`)
- Reverse-mode autograd on tensors, with per-graph memory arenas and no-grad (inference) scopes
- Dense, Conv1D/Conv2D, pooling, dropout, batch norm, layer norm, RMSNorm, RNN/GRU/LSTM, TCN
- Transformers (encoder/decoder, multi-head and flash attention), GPT (KV cache, weight tying) and BERT style models, mixture-of-experts, Mamba
- GAN, WGAN, VAE
- Tokenizers: GPT-2 BPE (including training a vocabulary), WordPiece (cased and uncased, sentence pairs), batch encoding; time-series tokenization
- SGD, Adam, AdamW, RMSProp, L-BFGS and learning-rate schedulers
- Optional GPU backend (`gpu`, WebGPU: Vulkan, DirectX 12, Metal) for training with the same tensor and `nn` calls

**Quantitative finance** (`finance`, `ml_finance`, `behavioral_finance`)
- European, American (trees, finite differences, LSM) and exotic options; Greeks computed with autograd; implied volatility and volatility surfaces (SABR, Heston)
- Heston, Merton and Bates pricing with the COS method; local volatility; Sobol' sequences and Brownian bridge
- Calendars, business-day conventions, day counts and schedules
- Bonds, callable, puttable and convertible bonds, yield curves, swaps, interest-rate (Hull–White, G2++), FX and credit derivatives, ISDA-style CDS
- Inflation: zero-inflation curves, zero-coupon inflation swaps, inflation-linked bonds
- Variance swaps and quanto options
- Portfolio optimisation with constraints, Black–Litterman, HRP, risk decomposition, VaR/ES, extreme value theory (GPD), factor models, backtesting
- Monte Carlo simulation, copulas, fractional Brownian motion and rough volatility
- ML methods for finance: deep hedging, deep BSDE, DeepLOB, TimeGAN, PPO and CQL agents, Kalman pairs trading, HMM regimes, neural SDF, event studies, probabilistic and token-based forecasting
- Behavioural finance: prospect theory, anchoring, behavioural portfolio theory

**Data sources and output** (`net`, `plot`)
- Yahoo Finance prices, dividends, splits and option chains; one ticker as arrays or several matched by date; CBOE index histories such as the VIX ([data in and out guide](docs/data_io_guide.md))
- PNG charts: line, multi-line, scatter, histogram, Q-Q, bar and heatmap

**Other languages** (`capi`)
- A shared library with a C interface and one header, `wotan.h`, for C, C++, Python, Rust, Java and any other language that can call C: procedures of `stats` (673), `finance` (275), `analytics` (107), `bayes` (133), `linalg` (88), `optimize` (39), the machine-learning package `ml` (146) `behavioral_finance` (82), `ml_finance` (139) and `plot` (35) generated from their Odin source (fitted models as handles, callbacks as function pointers), tensors with back-propagation and about 80 differentiable ops and layers (convolutions, recurrent cells, attention, CTC), neural networks built layer by layer or as GPT, BERT, VAE, GAN and MLP models (with cached generation, sampling, and the GPT-2, WordPiece and time-series tokenizers) and trained with Adam or SGD, DataFrames read from and written to CSV, Excel, JSON, JSON Lines, HTML and Parquet files, Bayesian GLMs, MCMC and optimization of functions written in the calling language ([C interface guide](docs/capi_guide.md))

## Getting started

### Requirements

- The [Odin](https://odin-lang.org/docs/install/) compiler, version **dev-2026-12 or newer**. Check yours with `odin version`.
  - Older compilers cannot build Wotan. The Excel reader, the Parquet gzip codec and the PNG tests use `core:compress/deflate` with the procedure names it has from dev-2026-12 onwards (`decompress_raw_from_bytes`, `compress_gzip_to_dynamic` and so on).
  - With dev-2026-12, `odin check .` reports no errors or warnings.
  - Build Wotan's static or dynamic library with the same compiler as the program that links it. Odin's own calling convention, used by Wotan's procedures, changed in dev-2026-12, so a library built with an older compiler cannot be called from code built with a newer one.
- libcurl, used through Odin's `vendor:curl` package. It is only needed for the `net` package (Yahoo Finance and HTTP).
- Optional: the wgpu-native library, used through Odin's `vendor:wgpu` package. It is only needed by programs that import the `gpu` package; the Windows build of Odin ships it (see the [gpu guide](docs/gpu_guide.md#1-setup)).

### Build and run

```sh
git clone https://github.com/benes83-fra/wotan
cd wotan

odin run . -debug          # runs main.odin; debug builds report memory leaks
```

`main.odin` is the demo and test driver. Comment calls in or out there to choose which examples run.

To build Wotan as a library:

```sh
odin build . -o:speed -build-mode:static
odin build . -o:speed -build-mode:dynamic
```

`makeall.sh` and `makeall.bat` build all three variants.

### Using Wotan in your project

Wotan is a set of ordinary Odin packages. Copy or submodule the `wotan/` directory and import the packages you need:

```odin
import w     "wotan/core"
import io    "wotan/importer"
import st    "wotan/stats"
import ts    "wotan/analytics"
import fin   "wotan/finance"
import net   "wotan/net"
```

### Using Wotan from other languages

The `capi` package builds Wotan as a shared library with a C interface:

```sh
odin build capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
```

Include [`capi/wotan.h`](capi/wotan.h) and link against `wotan.lib` (or `wotan.so` / `wotan.dylib`). Python reaches it through `ctypes`, Rust through `extern "C"`, Java through the Foreign Function & Memory API. The [C interface guide](docs/capi_guide.md) has an example for each, and explains the conventions: arrays, status codes, handles, options structs and callbacks written in your own language. So far the library has been built and tested on Windows only.

## Examples

The examples below are shortened. Every one of them has a complete, runnable version in [`tests/`](tests/). For a step-by-step introduction to DataFrames, see the [core user guide](docs/core_guide.md); the [documentation overview](docs/main_doc.md) lists all the guides.

For a complete program that uses most of the packages together, on real market data, see the end-to-end example [`examples/sector_rotation`](examples/sector_rotation) and [its guide](docs/e2e_sector_rotation_guide.md). It loads ten years of sector-ETF prices from Yahoo Finance, computes features, trains an LSTM on the GPU next to a ridge regression and a momentum rule, tests them walk-forward with purging, simulates weekly long/short portfolios with trading costs, and evaluates them with the probabilistic and deflated Sharpe ratios, charts, an Excel workbook and an HTML report. The second example, [`examples/volatility`](examples/volatility) ([guide](docs/e2e_volatility_guide.md)), forecasts the S&P 500's volatility with GARCH, a HAR regression, an LSTM and a Mamba network, compares them with formal tests, detects market regimes with a hidden Markov model, and uses the forecasts to sell delta-hedged straddles and to backtest the value at risk. The third, [`examples/personality`](examples/personality) ([guide](docs/e2e_personality_guide.md)), turns to statistics outside finance: it checks on 19 692 real answers whether a Big Five personality questionnaire measures the five traits it was built for, with parallel analysis, factor analysis, reliability, and comparisons of women and men and of age groups. The fourth, [`examples/clinical_trials`](examples/clinical_trials) ([guide](docs/e2e_clinical_trials_guide.md)), analyses two classic clinical trials on their published patient data: whether chemotherapy after colon cancer surgery works and for whom, what a negative trial can and cannot rule out, competing risks, and a prognostic model for liver disease validated on patients outside the trial. The fifth, [`examples/climate`](examples/climate) ([guide](docs/e2e_climate_guide.md)), analyses 133 years of daily weather at Potsdam: how fast it warms once autocorrelation is allowed for, when the warming began, which months and which parts of the temperature distribution warm fastest, how hot days and frost days change, and how the 100-year hottest day and the heaviest rain behave, with the CO₂ record of Mauna Loa alongside. The sixth, [`examples/football`](examples/football) ([guide](docs/e2e_football_guide.md)), analyses twenty Bundesliga seasons the Bayesian way: how big the home advantage is and what was left of it in the ghost games without fans, how strong each team is in a hierarchical model sampled by NUTS, which parts of the model predict best, and whether the 2023/24 title could be foreseen at mid-season, against the bookmakers' odds.

### DataFrames: load, filter, group, join

```odin
df := io.csv_load("people_dates.csv")            // column types are inferred
defer w.destroy_dataframe(&df)

// Filter: age < 31 AND active
m1   := w.mask_lt(w.column(&df, "age"), 31)
m2   := w.column_mask(w.column(&df, "active"))
mask := w.and(m1, m2)
young_active := w.wobei(&df, mask)
w.dataframe_pretty_print(&young_active, 10)

// Group by age and aggregate salary
gdf := w.groupby(&df, []string{"age"})
out := w.agg(&gdf, []w.Agg_Expr{
    w.count("n"),
    w.sum_agg("total_salary", w.column(&df, "salary")),
    w.avg_agg("avg_salary",   w.column(&df, "salary")),
})
w.dataframe_pretty_print(&out, 10)
```

Joins work on one or more keys:

```odin
people := w.df_from(
    w.column_from_ints("id",      []int{1, 2, 3}),
    w.column_from_strings("name", []string{"Alice", "Bob", "Charlie"}),
)
salary := w.df_from(
    w.column_from_ints("id",       []int{1, 2, 4}),
    w.column_from_floats("salary", []f64{50000, 42000, 90000}),
)

joined := w.join(&people, &salary, []string{"id"}, .Outer)
w.dataframe_pretty_print(&joined, 10)
```

### Statistics: tests, models and power

```odin
import st "wotan/stats"

// Welch's t-test (the default for two samples)
r, ok := st.t_test_two_sample(control, treated)
fmt.printf("t=%.3f  p=%.4f
", r.statistic, r.p_value)

// Logistic regression straight from DataFrame columns
fit, _ := st.glm_from_df(&df, "default", []string{"income", "balance"}, .Binomial)
defer st.glm_destroy(&fit)
fmt.println(st.glm_summary(&fit, context.temp_allocator)) // coefficients, z, p, intervals, AIC

// Sample size per group for 80% power at a medium effect (d = 0.5): leave n as NaN
n, _ := st.solve_power_t_two_sample(effect_size = 0.5, power = 0.8) // 63.77
```

The [statistics guide](docs/stats_guide.md) covers every procedure, with the survival, mixed-model and ANOVA counterparts.

### Option pricing with Greeks from autograd

Greeks are computed by differentiating the pricing graph, not by finite differences.

```odin
S, K, T, r, sigma := 100.0, 100.0, 1.0, 0.05, 0.20

price, g := fin.price_and_greeks(S, K, T, r, sigma, .Call)
fmt.printf("price=%.4f  delta=%.4f  gamma=%.4f  vega=%.4f\n",
    price, g.delta, g.gamma, g.vega)
// price=10.4506  delta=0.6368  gamma=0.0188  vega=0.3752

iv, converged, iters := fin.implied_volatility(10.45, S, K, T, r, .Call)
fmt.printf("implied vol=%.4f (converged=%v after %d iterations)\n", iv, converged, iters)
```

See `tests/american_options_test.odin`, `tests/exotic_pricing_test.odin` and `tests/vol_surface_test.odin` for more.

### Market data and volatility forecasting

```odin
s, ok := net.read_yahoo_series("AAPL", .Daily, .FiveYears) // ok = false: Yahoo unreachable or rate-limiting
if !ok {return}
defer net.yahoo_series_free(&s)

returns := ts.log_returns(s.adj_close) // daily log returns of the adjusted closes
defer delete(returns)

fit := ts.garch_fit(returns, .GARCH, p = 1, q = 1)
fmt.printf("omega=%.6f alpha=%.4f beta=%.4f\n",
    fit.params.omega, fit.params.alpha[0], fit.params.beta[0])

fc := ts.garch_forecast(&fit, returns, horizon = 5)
fmt.printf("5-day vol forecast: %.4f\n", fc.std_forecast)
```

ARIMA works the same way and returns prediction intervals:

```odin
fit := ts.arima_fit(y, 1, 0, 1)
fc  := ts.arima_forecast(y, fit, 1, 0, 1, h = 20, alpha = 0.05)
// fc.mean, fc.lower, fc.upper
```

### Kalman filter pairs trading

```odin
import ml_fin "wotan/ml_finance"

// aligned_df holds two date-aligned price columns
config := ml_fin.kalman_pairs_default_config()
config.entry_threshold = 2.0
config.exit_threshold  = 0.5

result := ml_fin.kalman_pairs_strategy(&aligned_df, "Asset_A", "Asset_B", config)
// result.betas    – dynamic hedge ratio
// result.z_scores – spread z-score
// result.returns  – strategy returns
```

The full version, including date alignment and a parameter grid search, is in `tests/kalman_pairs_test.odin`.

### Autograd

```odin
import l "wotan/linalg"
import t "wotan/tensor"

a := t.tensor_new(l.matrix_new(f64, 2, 2), true)   // requires_grad = true
b := t.tensor_new(l.matrix_new(f64, 2, 2), true)
// ...fill a.data.data and b.data.data...

loss := t.tensor_sum(t.tensor_relu(t.tensor_matmul(a, b)))
t.tensor_backward(loss)
// a.grad and b.grad now hold d(loss)/da and d(loss)/db
```

The same engine runs the neural network layers in `nn`, the deep hedging and deep BSDE solvers, and the Greeks calculation shown above.

### Plotting

```odin
import plot "wotan/plot"

plot.line_png(xs, ys, "equity_curve.png")
```

## Project layout

```
wotan/
├── core/               DataFrame, columns, masks, select, groupby, join, dates
├── importer/           CSV, JSON, JSONL, HTML, Excel and Parquet readers (with type inference)
├── exporter/           CSV, JSON, HTML, Excel and Parquet writers
├── parquet/            Parquet format: Thrift metadata, encodings, Snappy
├── zstd/               Zstandard compression and decompression
├── linalg/             matrices and decompositions (LU, QR, SVD, eigen, Cholesky)
├── fft/                discrete Fourier transforms of any length
├── stats/              distributions and fitting, hypothesis tests, effect sizes, robust statistics, meta-analysis, ANOVA, repeated measures, agreement, resampling, KDE, GLMs, quantile, robust, ordinal and multinomial regression, count, censored, bounded and clustered regression, survival, mixed models, power, multivariate (PCA, factor analysis, LDA, clustering, reliability), smoothing and GAMs, descriptive statistics, regression diagnostics, nls and model selection, prediction intervals, robust covariances, contrasts, marginal means, power transforms
├── bayes/              conjugate models, credible intervals, MCMC sampling and diagnostics, Laplace, PSIS-LOO, WAIC, Bayes factors, model averaging, meta-analysis, GLMs, predictive checks, model weights, dynamic linear models, change points, Gaussian processes, variational inference, mixture models
├── analytics/          time series, statistical tests, Kalman filters, GARCH
│   └── ML/             classical machine learning
├── tensor/             autograd engine
├── gpu/                optional GPU backend for tensor and nn (WebGPU)
├── nn/                 neural network layers and models, tokenizers
├── optimize/           solvers, optimizers and learning-rate schedulers
├── finance/            pricing, fixed income, portfolio, risk, backtesting
├── ml_finance/         ML methods for finance
├── behavioral_finance/ prospect theory, anchoring, behavioural portfolios
├── net/                HTTP via libcurl, Yahoo Finance, CBOE
├── plot/               PNG chart rendering
├── data/               dataset loaders (MNIST)
├── util/               shared worker pool for parallel loops
└── zip_min/            minimal ZIP reader (used by the Excel importer)
examples/               end-to-end example programs (output in examples/*/output/)
tests/                  runnable examples and regression tests
gpu_tests/              GPU test suite (separate program)
capi/                   C interface: shared library and wotan.h for other languages
tools/                  capi_gen, the generator of the C interface
scripts/                scripts to download MNIST and convert Hugging Face models (FinBERT, DistilGPT-2)
data/                   MNIST and stored SPY prices and options
demo_files/             input files for the I/O tests and demo; export tests write here too
docs/                   Markdown documentation
plots/                  charts written by the demo (created on first run)
model_checkpoints/      converted Hugging Face weights and vocabularies, and checkpoints written by the tests (created on first run)
main.odin               demo and test driver
```

## Tests

`tests/` holds about 280 files with about 500 test procedures. They cover DataFrame operations, I/O, linear algebra, statistics, every ML model, the deep learning stack, and the finance modules. Each is a plain `proc(allocator: mem.Allocator)` called from `main.odin`. [`test_catalog.md`](docs/test_catalog.md) lists what each file covers.

There are three kinds of test:

- **Reference tests** (`*_reference_test`) compare results with values from established libraries: QuantLib 1.44, statsmodels 0.13.5, SciPy 1.10, published R results, mpmath (high-precision values where the libraries above are not accurate enough), scikit-learn 1.2.1, pyarrow (Parquet), hmmlearn 0.3.3, pykalman 0.11.2, TA-Lib 0.8.3, NumPy/pandas, PyTorch (float64), and Hugging Face `transformers` / `tokenizers`. The reference values are hard-coded in the test files.
- **Contract tests** (`*_contracts_test`, the `gradcheck_*` tests and others) check properties instead of fixed numbers. Examples: gradients against finite differences, bit-identical results across thread counts, save/load round trips, and memory that is fully released.
- **Examples and demos** print results, often next to textbook values, and some write PNG charts to `plots/`. Tests marked 🌐 in the catalog need network access (Yahoo Finance and other HTTP sources).

Reference and contract tests print `OK` or `FAIL` for each check. Failed checks are counted, and the program exits with code 1 if any failed. Almost every test seeds the random generator from its own name, so runs are reproducible and do not depend on which other tests ran before.

Run with `-debug` to turn on the tracking allocator. It reports any leaked allocation when the program exits.

The GPU backend has its own test program, so that the main suite builds without the wgpu library: `odin run gpu_tests -collection:root=. -debug`. It compares every GPU result with the CPU engine, and prints `SKIP` on machines without a usable GPU.

## Optional: pretrained weights

The FinBERT and GPT-2 examples can load Hugging Face weights. The conversion scripts need Python with `transformers` installed. Run them from `scripts/`, because they write to `../model_checkpoints/`:

```sh
cd scripts
python convert_bert.py ProsusAI/finbert finbert_checkpoint.bin
python convert_gpt2.py
```

Without the FinBERT checkpoint, the event-study example runs with randomly initialised weights. Without the DistilGPT-2 checkpoint, `gpt_completion_test` prints a notice and skips.

The GPT-2 and BERT vocabularies (`vocab.json`, `merges.txt`, `bert_vocab.txt`) are downloaded into `model_checkpoints/` the first time `gpt_completion_test` and `event_study_test` run. `tokenizer_reference_test` skips its checks on the real vocabularies until they are there.

## Limitations

These are areas where Wotan is known to be incomplete:

- **API stability:** names and signatures are still changing. There are no versioned releases yet.
- **Documentation:** every package has a user guide, except a few small support packages. [`docs/main_doc.md`](docs/main_doc.md) is the entry point: it gives an overview of the packages, links each guide and lists the conventions they share.
- **Performance:** most code runs on the CPU. The matrix products, attention and element-wise operations of the neural-network stack are tuned (multi-threaded SIMD, AVX2 when the CPU has it); most other code has not been profiled. Neural network training can run on a GPU (the `gpu` package): MLPs, CNNs, TCNs, recurrent layers, Mamba, GPT, BERT, VAEs and the `ml_finance` models run entirely on it. The GPU pays off for wide layers and large batches. Small models train faster on the CPU when the loop reads a result (such as the loss) after every step (see the [gpu guide](docs/gpu_guide.md#11-performance)).
- **Validation:** most modules are tested against reference libraries (see [Tests](#tests)). The ML-for-finance models are mostly checked by examples rather than references; the behavioural finance models reproduce their papers' published tables and examples. Nothing has been validated for production trading or risk use.
- **Memory management:** ownership is explicit, as is usual in Odin. Most objects need a matching `destroy_*` or `*_free` call.

## Current and Future Wotan Projects
I plan to build a little Ecosystem around Wotan.
- **Skald:** A TTS Voice Clone CLI Tool powered by Wotan https://github.com/benes83-fra/skald.
Skald is currently in a state of Training and active Development. This might change a lot up onto a working PoC.
- **Wotan's Runebook:** The Wotan version of the Jupyter Notebook that greatly accelaterate Python's rise to the *de facto* Data Language. Development will start once the HTTP module is introduced into the Odin Standard Library

Additionally, I think about a real time Quant Dashboard utilizing Wotan excessive Quant Finance utilities.
Further ideas might target an Android App for Wotan, but I am clear on the scope yet
## Contributing

Contributions, bug reports and feature requests are welcome. Please open an issue or a pull request. When you add a feature, please also add a test in `tests/` that shows how to use it.

## License

[MIT](LICENSE) © 2026 Benjamin Eßer
