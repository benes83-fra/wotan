# Wotan documentation

Wotan is a library for data analysis, statistics, machine learning and quantitative finance, written in [Odin](https://odin-lang.org/). This page is the entry point to its documentation. It gives an overview of the packages, says which guide covers what, and lists the conventions that all the guides share. For installation and building, see the [README](../README.md).

## Contents

1. [The packages at a glance](#1-the-packages-at-a-glance)
2. [The guides](#2-the-guides)
3. [Where to start](#3-where-to-start)
4. [Conventions used throughout](#4-conventions-used-throughout)
5. [Tests and validation](#5-tests-and-validation)
6. [Packages without a guide](#6-packages-without-a-guide)

## 1. The packages at a glance

The packages build on each other in layers. Lower layers do not depend on higher ones.

```
 applications   finance  ·  ml_finance  ·  behavioral_finance
                     │             │
 models         analytics (+ analytics/ML)  ·  bayes  ·  nn (+ tokenizers)  ·  optimize
                     │                         │
 numerics       linalg  ·  fft  ──────────────  tensor (autograd)  ·  stats
                     │
 data           core (DataFrame)  ·  importer  ·  exporter  ·  net  ·  plot
```

| Package | Import as | What it does |
|---|---|---|
| `core` | `w "wotan/core"` | typed columns and the `DataFrame`: selection, masks, computed columns, sorting, indexes, groupby, joins, dates |
| `importer` / `exporter` | `io "wotan/importer"` | CSV, JSON, JSONL, HTML, Excel and Parquet in and out |
| `linalg` | `l "wotan/linalg"` | the `Matrix` type, products, LU, Cholesky, QR, least squares, eigenvalues, SVD, SIMD kernels |
| `fft` | `ft "wotan/fft"` | discrete Fourier transforms of any length (mixed radix, Bluestein), real transforms, `next_fast_len`; described in the [stats guide, section 42](stats_guide.md#42-spectral-analysis) |
| `tensor` | `t "wotan/tensor"` | reverse-mode autograd, graph scopes, convolutions, recurrent cells, attention, Cholesky factors and triangular solves |
| `nn` | `nn "wotan/nn"` | layers, sequential models, losses, optimizers, GPT, BERT, GAN, VAE, checkpoints; `nn/tokenizers` for BPE and WordPiece |
| `stats` | `st "wotan/stats"` | probability distributions (densities, tails, quantiles, random draws), the special functions behind them, and hypothesis tests (t, proportions, chi-squared, Fisher, rank, Kolmogorov-Smirnov, normality, variance and correlation tests; multiple-testing corrections), analysis of variance (one-way, Welch, factorial Type I/II/III, Tukey's HSD), generalized linear models (binomial, Poisson, gamma, negative binomial, ...), design matrices from DataFrame columns with factors and interactions (as patsy), survival analysis (Kaplan-Meier, log-rank, Cox), linear and generalized linear mixed models, power analysis, extreme values and spectral analysis |
| `bayes` | `by "wotan/bayes"` | conjugate Bayesian models (binomial, Poisson, exponential, normal, multivariate normal, multinomial): posteriors, predictive distributions, evidences and Bayes factors; credible and highest-density intervals, summaries of posterior draws; MCMC sampling from any log density (NUTS with a diagonal or dense metric, adaptive Metropolis, slice) and sequential Monte Carlo with adaptive tempering (several modes, the evidence) and its diagnostics (R-hat, effective sample sizes, Monte Carlo standard errors); the Laplace approximation, Pareto-smoothed importance sampling, PSIS-LOO and WAIC; default Bayes factors for t-tests, correlations, proportions, contingency tables and regression, and bridge sampling of any model's evidence; conjugate linear regression and Bayesian model averaging over subsets of predictors (enumeration or MC3); random-effects meta-analysis (as bayesmeta) and Bayesian GLMs (Gaussian, Student t, binomial, Poisson, negative binomial, gamma, ordinal, categorical, beta; survival families and censored data; zero-inflated and hurdle counts, with predictors of the zero probability) with varying intercepts and slopes, crossed and nested groupings and the horseshoe prior (as rstanarm and brms); multivariate regression of several continuous responses (residual correlations, group effects correlated across responses, missing responses imputed); constrained parameters and log densities as tensor graphs with automatic gradients; posterior and prior predictive checks, LOO-PIT with simultaneous bands, sampler warnings and plots of the draws, prior sensitivity by power-scaling (with moment matching), simulation-based calibration, K-fold cross-validation, stacking and pseudo-BMA+ weights, ROPE and exact A/B comparisons; dynamic linear models (structural time series) sampled by NUTS with simulation-smoother state draws and forecasts; Bayesian change points, offline (exact) and online (BOCPD); Bayesian ARIMA (exact likelihood) and GARCH / GJR-GARCH models with forecasts; Gaussian processes (regression, exact or sparse through inducing inputs, type-II maximum likelihood or NUTS, Laplace classification, latent GPs in tensor models); variational inference (Pathfinder, mean-field and full-rank ADVI) with the Pareto k̂ diagnostic; finite and Dirichlet process Gaussian mixtures (collapsed Gibbs sampling, Stephens' relabeling) and mixtures in tensor models; GLMs from DataFrame columns (factors, interactions, grouping columns); average predictions, comparisons and slopes of GLMs (as marginaleffects); fits and draws saved to files, and draws as DataFrames for CSV or Parquet |
| `optimize` | `optim "wotan/optimize"` | root finding, scalar minimisation, Newton's method, finite-difference Hessians, Nelder–Mead, L-BFGS, least squares, calibration, linear assignment; SGD, Adam, RMSProp and learning-rate schedules |
| `analytics` | `ts "wotan/analytics"` | rolling and EW statistics, tests, ARIMA, GARCH, VAR, cointegration, Kalman filters |
| `analytics/ML` | `ml "wotan/analytics/ML"` | regression, classification, SVMs, trees and ensembles, k-means, Gaussian mixtures (EM), scalers, metrics, cross-validation, pipelines |
| `finance` | `fin "wotan/finance"` | option pricing and simulation, volatility models, curves and bonds, swaps and credit, portfolios, risk, backtests |
| `ml_finance` | `mlf "wotan/ml_finance"` | machine learning for finance: labels and backtest statistics, asset pricing, forecasting, deep hedging, RL |
| `behavioral_finance` | `bf "wotan/behavioral_finance"` | prospect theory, behavioural portfolios, sentiment, herding, heuristics |
| `net` | `net "wotan/net"` | HTTP through libcurl, Yahoo Finance prices and option chains, CBOE index histories |
| `plot` | `plot "wotan/plot"` | PNG charts: lines, scatter, histograms, bars, heatmaps, Q-Q, forest and funnel plots, and charts of Bayesian draws and checks |
| `capi` (in the repository root, beside `wotan/`) | not imported: built as a shared library | the C interface for other languages (C, C++, Python, Rust, Java, ...): the header `wotan.h`, wrappers of 673 `stats`, 275 `finance`, 107 `analytics`, 133 `bayes`, 88 `linalg`, 39 `optimize`, 82 `behavioral_finance`, 139 `ml_finance`, 35 `plot` and 146 `ml` (machine learning) procedures generated from their source (fitted models as handles, callbacks as function pointers), tensors with back-propagation and about 80 differentiable ops and layers (convolutions, recurrent cells, attention, CTC), neural networks built layer by layer or as GPT, BERT, VAE, GAN and MLP models (with cached generation, sampling, and the GPT-2, WordPiece and time-series tokenizers) and trained with Adam or SGD, DataFrames read from and written to CSV, Excel, JSON, JSON Lines, HTML and Parquet files, Bayesian GLMs, MCMC and optimization of functions written in the calling language |

The aliases are the ones the guides use; any alias works.

## 2. The guides

Each guide is a user guide for one package, or one part of a large package. They all follow the same plan:
- **Setup** with the imports and the conventions of the package;
- **sections** that introduce one topic each, with runnable examples;
- **validation**: what the results were compared against;
- **quick reference**: a table of the procedures.

Every example in the guides was compiled and run against the current code, and the output shown is the real output.

### Data and numerics

| Guide | Covers |
|---|---|
| [core](core_guide.md) | the data model, building and loading DataFrames, printing, selecting and filtering, computed columns, sorting, indexes, grouping, joins, dates and times, memory |
| [data in and out](data_io_guide.md) (`importer`, `exporter`, `net`) | reading and writing CSV, JSON, JSON Lines, HTML, Excel and Parquet; HTTP; Yahoo Finance histories as a DataFrame, as arrays per ticker or as a date-matched panel; CBOE index histories; prices to returns |
| [linalg](linalg_guide.md) | the `Matrix` type, matrices from DataFrames, products, covariance and correlation, LU, Cholesky, QR, least squares, eigenvalues and SVD, vector kernels |
| [tensor](tensor_guide.md) | tensors and gradients, element-wise and matrix operations, reductions and losses, normalisation, convolution, recurrent cells and attention, the backward pass, graph scopes |
| [gpu](gpu_guide.md) | the opt-in GPU backend (WebGPU): moving tensors to the GPU, training MLPs, CNNs, TCNs, GPT, BERT and the `ml_finance` models on the GPU, reading results, ops with GPU kernels and the CPU fallback, precision, performance |
| [plot](plot_guide.md) | configuration, line charts, several series, scatter plots and histograms, bars, heatmaps, themes, axes, drawing your own charts |

### Statistics and machine learning

| Guide | Covers |
|---|---|
| [statistics](stats_guide.md) (`stats`) | probability distributions: normal, log-normal, t, chi-squared, F, gamma, beta, exponential, binomial, Poisson, negative binomial, noncentral t, chi-squared and F; tails and quantiles to 1e-300; random draws; incomplete gamma and beta functions; hypothesis tests on slices and DataFrame columns, with p-value adjustment; ANOVA and Tukey's HSD; GLMs; survival analysis; linear and generalized linear mixed models; power analysis |
| [Bayesian statistics](bayes_guide.md) (`bayes`) | priors, posteriors and evidence; conjugate models for proportions, counts, waiting times, normal and multivariate normal data and categories; Bayes factors; equal-tailed and highest-density intervals, summaries of draws; MCMC sampling (NUTS, Metropolis, slice) and diagnostics; the Laplace approximation, PSIS, LOO and WAIC; default Bayes factors and bridge sampling; Bayesian linear regression and model averaging; Bayesian meta-analysis and GLMs; model checking, prior sensitivity, model weights and decisions; dynamic linear models, change points and stochastic volatility; Gaussian processes; variational inference; mixture models |
| [analytics](analytics_guide.md) | rolling and exponentially weighted statistics, covariance and PCA, autocorrelation and stationarity tests, decomposition and smoothing, ARIMA, SARIMA and ARIMAX, GARCH, VAR and Granger causality, cointegration, Kalman filters, regression diagnostics |
| [machine learning](ml_guide.md) (`analytics/ML`) | from DataFrames to model inputs, linear and regularised regression, Fama–MacBeth, classification, sample weights, SVMs, trees and ensembles, the MLP, k-means and Gaussian mixtures, preprocessing, metrics, cross-validation, hyper-parameter search, pipelines, saving models |
| [neural networks](nn_guide.md) | layers, MLPs, sequential models, losses, optimizers and training loops, GPT, BERT, GAN and VAE, saving and loading, transfer learning, tokenizers |
| [optimize](optimize_guide.md) | choosing a solver; Newton's method with analytic derivatives; Hessians from a gradient; roots and minima of functions of one variable; Nelder–Mead; linear assignment; pointers to L-BFGS, least squares, calibration and the training optimisers |

### Finance

The `finance` package has six parts:

| Guide | Covers |
|---|---|
| [1. options and simulation](finance_options_guide.md) | Black–Scholes, implied volatility, Greeks by autograd, Monte Carlo exotics, American options (trees, finite differences, Longstaff–Schwartz), COS pricing, quasi-Monte Carlo, rough volatility |
| [2. volatility models, exotics and FX](finance_volatility_guide.md) | SABR, Heston pricing and calibration, exotics under Heston and Merton, local volatility, variance swaps, FX options |
| [3. dates, curves, bonds and inflation](finance_fixed_income_guide.md) | calendars, day counters, schedules, yield curves, bonds, callable and convertible bonds, inflation |
| [4. swaps, rate options and credit](finance_rates_credit_guide.md) | swaps, Hull–White caps, floors and swaptions, G2++ and Bermudans, CDS, CDO tranches, copulas |
| [5. portfolio construction and risk analytics](finance_portfolio_guide.md) | mean–variance and constrained portfolios, Black–Litterman, CVaR, risk parity, factor models, rolling analytics |
| [6. risk measurement, backtesting and market data](finance_risk_guide.md) | VaR and expected shortfall, extreme value theory, GARCH risk, performance metrics, backtesting, Yahoo Finance data |

The `ml_finance` package has five parts:

| Guide | Covers |
|---|---|
| [1. methods](ml_finance_methods_guide.md) | triple-barrier labels, sample weights, fractional differencing, feature importance, deflated Sharpe ratio and backtest overfitting, rank IC, HRP, transaction costs, conformal intervals |
| [2. asset pricing](ml_finance_asset_pricing_guide.md) | instrumented PCA, the conditional autoencoder, the neural SDF, event studies, implied correlation and dispersion |
| [3. forecasting](ml_finance_forecasting_guide.md) | N-BEATS and PatchTST, probabilistic and token forecasts, volatility ensembles, hidden Markov regimes, Kalman pairs trading |
| [4. derivatives, execution and synthetic data](ml_finance_derivatives_guide.md) | optimal execution and market making, deep BSDE, deep calibration, deep hedging, TimeGAN |
| [5. RL, order books, text and integration](ml_finance_rl_integration_guide.md) | trading environments, PPO, offline CQL, DeepLOB, graph attention, FinBERT sentiment and the Sharpe loss, the orchestrator |

And one more guide:

| Guide | Covers |
|---|---|
| [behavioural finance](behavioral_finance_guide.md) | prospect theory and option prices under it, portfolio choice, cross-sectional signals, the disposition effect, herding, investor sentiment, equilibrium models, heuristics |

### Other languages

| Guide | Covers |
|---|---|
| [C interface](capi_guide.md) (`capi`) | building the shared library, a first call from C, the conventions (arrays, status codes, defaults, enums, handles, options structs, threads), fitted models as handles, DataFrames, examples in C++, Python, Rust and Java, callbacks (objectives, log densities) written in your own language, adding procedures with the generator `tools/capi_gen` |

### End-to-end examples

| Example | Shows |
|---|---|
| [sector rotation](e2e_sector_rotation_guide.md) (`examples/sector_rotation`) | a complete strategy on real data: Yahoo Finance prices, features without look-ahead, an LSTM on the GPU against a ridge regression and a momentum rule, purged walk-forward testing, long/short portfolios with trading costs, the probabilistic and deflated Sharpe ratios, charts, Excel and HTML output |
| [volatility](e2e_volatility_guide.md) (`examples/volatility`) | volatility forecasting on 33 years of SPY and VIX data: GJR-GARCH, a HAR regression, an LSTM and a Mamba network on the GPU, Diebold–Mariano tests, hidden-Markov regimes, delta-hedged short straddles priced at the VIX, and a backtest of the 99% value at risk |
| [personality](e2e_personality_guide.md) (`examples/personality`) | does a 50-statement Big Five questionnaire measure five traits? 19 692 real answers: data cleaning, parallel analysis, MAP and fit indices, maximum-likelihood factors with varimax and promax, split-half congruence, clustering of the statements, alpha and omega, t-tests, effect sizes, MANOVA, discriminant analysis and loess age curves |
| [clinical trials](e2e_clinical_trials_guide.md) (`examples/clinical_trials`) | survival analysis of two classic trials (colon cancer chemotherapy, D-penicillamine in PBC) on their published patient data: Kaplan-Meier curves, log-rank and Cox models, proportional-hazards tests, restricted mean survival time, subgroups and interaction tests, log-rank power, competing risks, the Mayo prognostic model with martingale residuals, external validation and parametric models, time-varying laboratory values |
| [climate](e2e_climate_guide.md) (`examples/climate`) | 133 years of daily weather at Potsdam (DWD) and the Mauna Loa CO₂ record (NOAA): trends with autocorrelation (Newey-West, Mann-Kendall with Hamed-Rao), Sen's slope, Pettitt's change point, seasonal Mann-Kendall, quantile regression of daily temperatures, Poisson against negative binomial counts of hot and frost days, GEV and non-stationary GEV return levels with profile-likelihood intervals, STL of the Keeling curve |
| [football](e2e_football_guide.md) (`examples/football`) | twenty Bundesliga seasons (football-data.co.uk) with the `bayes` package: the home advantage in a Bayesian random-effects meta-analysis, the ghost games of 2020/21 against its prediction and Bayes factors with default and scaled priors, a hierarchical Poisson model of attack and defence written as a log density and sampled by NUTS, PSIS-LOO model comparison, the second half of 2023/24 simulated from the first, and the model's forecasts against the bookmakers' |
| [audio profile](gpu_guide.md#audio-sized-training-steps) (`examples/audio_profile`) | memory and step time of FastSpeech 2- and Vocos-sized training steps (10-s clips, a GAN step on 1-s segments) on the CPU and the GPU, with a leak check |

The [test catalog](test_catalog.md) lists every test file and what it checks.

## 3. Where to start

Every path starts with the [core guide](core_guide.md), since most of Wotan reads and writes DataFrames. To load your own files or market data, read the [data in and out guide](data_io_guide.md) next. After that:

- **Data analysis and statistics:** [statistics](stats_guide.md) for distributions, hypothesis tests, ANOVA, GLMs, survival analysis, mixed models and power analysis, [Bayesian statistics](bayes_guide.md), [analytics](analytics_guide.md), then [machine learning](ml_guide.md); [plot](plot_guide.md) for charts.
- **Deep learning:** [tensor](tensor_guide.md) for autograd and graph scopes, then [neural networks](nn_guide.md).
- **Derivatives pricing:** finance parts [1](finance_options_guide.md) and [2](finance_volatility_guide.md); for rates and credit, parts [3](finance_fixed_income_guide.md) and [4](finance_rates_credit_guide.md).
- **Portfolios and risk:** finance parts [5](finance_portfolio_guide.md) and [6](finance_risk_guide.md), then [ml_finance part 1](ml_finance_methods_guide.md) for the statistics that keep backtests honest.
- **Machine learning for finance:** the [tensor](tensor_guide.md) and [neural network](nn_guide.md) guides first, then the five `ml_finance` parts. Part 1 is the foundation for the others.
- **From another language** (C, C++, Python, Rust, Java): the [C interface guide](capi_guide.md); the guide of the package you call describes what each procedure does.

To see how the packages fit together in one program, read the [sector-rotation](e2e_sector_rotation_guide.md) or the [volatility](e2e_volatility_guide.md) example; for the statistics package on data outside finance, the [personality](e2e_personality_guide.md), [clinical trials](e2e_clinical_trials_guide.md) and [climate](e2e_climate_guide.md) examples; for Bayesian statistics, the [football](e2e_football_guide.md) example.

The linear algebra guide is for when you need matrices directly. Most packages take and return slices or DataFrames.

## 4. Conventions used throughout

**Numbers.** Values are `f64` throughout. Rates, volatilities and returns are decimals (0.05 for 5%), and time is in years unless a guide says otherwise.

**Memory.** Ownership is explicit, as usual in Odin: whoever creates something frees it.
- A procedure that returns a DataFrame, a model or a result struct gives you something to free, with the matching `destroy_*` or `*_free` procedure or `delete` for plain slices. Each guide has a section on the rules of its package.
- Procedures that allocate take an `allocator` parameter, which defaults to `context.allocator`. Some use `context.temp_allocator` for scratch space. In a loop, clear it with `free_all(context.temp_allocator)`.
- Put a `defer` right after each allocation, as the examples do.
- Build with `-debug` and wrap `context.allocator` in a `mem.Tracking_Allocator`, and every leak is reported with the line that allocated it. The [core guide](core_guide.md#1-setup) shows the setup.

**Graph scopes.** Tensor operations allocate their outputs in the active `Graph_Scope`: one arena per forward and backward pass. `graph_end` frees the whole graph at once. Parameters live outside the scope and survive it. Copy out any value you need before `graph_end`. The [tensor guide](tensor_guide.md#11-memory-management-and-graph-scopes) explains the details. Some models own a scope and use it in their training procedures; the guides show which.

**Failure.** Network calls such as `net.read_yahoo` return `(value, ok)`, with `ok` false when a request fails or returns no data. The file loaders panic when a file cannot be read. Numerical procedures return NaN when a result is undefined, for example a correlation from one component, and the guides say where that happens. Many procedures check their inputs, such as matching lengths, with an `assert` that names the procedure.

**Randomness.** Procedures that sample use Odin's global generator. Call `rand.reset(seed)` first for reproducible results. The guides' examples do.

## 5. Tests and validation

`main.odin` is the test driver. It calls the test procedures in `tests/`, about 440 of them in about 250 files. Run it with `odin run . -o:speed -debug` from the repository root. The full run takes a while. To run only some tests, comment the others out in `main.odin`, or call them from your own small `main`.

There are three kinds of test:
- **Reference tests** compare results with established libraries: QuantLib, statsmodels, SciPy, scikit-learn, PyTorch, Hugging Face, hmmlearn, pykalman, TA-Lib, NumPy and pandas. The reference values are hard-coded in the tests.
- **Contract tests** check properties: gradients against finite differences, identical results across thread counts, save/load round trips, memory fully released.
- **Examples and demos** print results, often next to published values. Some write charts to `plots/`.

Checks print `OK` or `FAIL`. Failed checks are counted, and the program exits with code 1 if any failed. Tests that need real market data report an unreachable source as a failure. They never substitute made-up data. Almost every test seeds the random generator from its own name, so results do not depend on which tests ran before.

Each guide's validation section lists what its examples and tests were compared against. The [test catalog](test_catalog.md) has the details per file; tests marked 🌐 need network access.

## 6. Packages without a guide

A few small packages support the others and have no guide of their own:

| Package | Contents | Documented in |
|---|---|---|
| `data` | the MNIST loader | the CNN tests; `scripts/` downloads the data |
| `util` | the worker pool for parallel loops (a loop inside a parallel loop gets its share of the threads; `parallel_max_threads` caps them), quicksort | used internally |
| `zip_min` | a minimal ZIP reader for the Excel importer | used internally |
| `parquet` | the Parquet format behind `io.parquet_load` and `ex.parquet_save`: metadata, encodings, Snappy | [data in and out, section 7](data_io_guide.md#7-parquet) |
| `zstd` | Zstandard compression and decompression for Parquet | used internally |
