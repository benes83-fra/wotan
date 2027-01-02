# Wotan from other languages: the C interface

`capi` turns Wotan into a shared library with a C interface, `wotan.dll` (`wotan.so`, `wotan.dylib`), described by one header, [`capi/wotan.h`](../capi/wotan.h). Every language that can call C can use it: C and C++ directly, Python through `ctypes` (or cffi), Rust through `extern "C"`, Java through the Foreign Function & Memory API, and others such as C#, Go, Julia and R in the same way.

The header declares 5161 functions:

- **The `stats` package, generated from its source:** 672 procedures of `stats`; the rest are hand-written (below), so all of it is available. They cover distributions, hypothesis tests, ANOVA, GLMs, survival analysis, mixed models, multivariate methods, smoothing, meta-analysis, power analysis and more. A fitted model is a *handle*, read through generated functions and freed with its `_free`; there are 65 kinds, from `wotan_stats_glm_result` to `wotan_stats_cox_result`.
- **The `finance` and `analytics` packages, generated the same way:** 363 procedures of `finance` (dates, calendars, schedules and day counts, dated and inflation-linked bonds, CPI fixings and zero inflation curves, option pricing and Greeks, implied volatility, Heston and SABR calibration to a volatility surface, Heston and Merton prices of a strike grid by COS, local and rough volatility, Monte Carlo paths, bonds, variance swaps, Value at Risk, factor models, portfolio measures, mean-variance, constrained, minimum-CVaR and Black-Litterman portfolios, yield, CDS and inflation curves, copula fits, dated bonds, swaps and CDS, Sobol sequences; hand-written: backtests, calibrated stochastic discount factors, the efficient frontier, portfolios under an objective of your own, prices from callbacks and as tensors, convertible bonds, CDS indices, [Calibration, portfolios and differentiable prices](#calibration-portfolios-and-differentiable-prices-from-c)) and 126 of `analytics` (the autocorrelations of a DataFrame column, returns, stationarity, unit-root and cointegration tests, the HP filter, seasonal and STL decompositions, Holt-Winters, GARCH, Kalman filtering, ARIMA, SARIMA and ARIMAX fits and forecasts, regime-switching GARCH, PCA, VAR fits, regression diagnostics, rolling covariance matrices of a DataFrame, the covariance matrix and PCA transforms of nested arrays; hand-written: rolling and exponentially weighted aggregations of DataFrame columns, PCAs at every row, VAR impulse responses and GARCH error quantiles, [Rolling windows over a DataFrame](#rolling-windows-over-a-dataframe)). Section 12 says what is left out.
- **The `bayes` package, generated the same way:** 162 procedures: conjugate updates, predictives and HDIs of the `stats` distributions, Bayesian change points (`bocpd`, `bayes_changepoints`), model fits (Bayesian GARCH and ARMA, Gaussian processes, dynamic linear models, multivariate regression, meta-analysis), Laplace approximations, variational inference and bridge sampling of a log density you write, posterior diagnostics (R-hat, ESS, MCSE, HDI), PSIS-LOO and WAIC, Bayesian meta-analysis, Bayes factors (t-tests, correlations, proportions, contingency tables, regressions), Bayesian linear regression and model averaging, the Kalman machinery of dynamic linear models, Gaussian-process prediction, power-scaling sensitivity, and the predictions, LOO and saved files of a fitted GLM.
- **The `linalg` package, generated the same way:** 88 procedures: matrix inverses, LU, QR and Cholesky factorizations and solves (also in place on factors you keep), symmetric and general eigenvalues, the SVD and pseudo-inverse, condition numbers, covariance and correlation matrices, products and Kronecker products, products accumulated into a matrix, and the SIMD vector kernels (sums, products, `axpy`, activations and their derivatives). A matrix goes in as a row-major array with its numbers of rows and columns, and comes back as a `wotan_matrix_f64`.
- **The `optimize` package, generated the same way:** 39 procedures: L-BFGS, Nelder-Mead, Newton's method, least squares and calibration of a function you write, scalar root finding and minimisation, the assignment problem, the stateful optimizers (SGD, Adam, RMSProp, L-BFGS) as handles, single SGD, Adam and RMSProp steps on arrays you keep, a Hessian from a gradient you write, and learning-rate schedules.
- **The `ml` package (`wotan/analytics/ML`), generated the same way:** 156 procedures: OLS, WLS, GLS, ridge, lasso and elastic net, regression with robust covariances, logistic regression, linear and kernel SVMs, support vector regression, multilayer perceptrons, one-vs-rest classifiers, decision trees, random forests, gradient boosting, k-nearest neighbours, Gaussian naive Bayes, k-means, Gaussian mixtures and principal-component regression as handles with their predictions; scalers, label and one-hot encoders, pipelines (built step by step, fitted, saved and loaded), cross-validation splits and the classification, regression and clustering metrics; log loss, the classification report, the statistics of trees, forests and k-means, and model selection by BIC for Gaussian mixtures. Hand-written: 30 more for model selection, with your own models and samplers as callbacks ([Model selection](#model-selection)): cross-validation splitters and their folds, the built-in evaluators of one fold, cross-validation, grid and random search, the random searches of the built-in models, the train/test split and Fama-MacBeth regressions.
- **The `behavioral_finance` package, generated the same way:** 82 procedures: prospect theory (values, decision weights, option prices under a log-normal or Heston distribution, Tversky-Kahneman values of return series), behavioral portfolio theory with mental accounts, the models of Barberis-Shleifer-Vishny, Hong-Stein, De Long-Shleifer-Summers-Waldmann and extrapolative CAPM (solutions and simulations), anchoring and the 52-week-high signal, the disposition effect (reference prices, capital-gains overhang, Odean's counts from trades), herding (cross-sectional dispersion, Christie-Huang and Chang-Cheng-Khorana regressions), investor sentiment (Baker-Wurgler index), lottery and salience measures, momentum, information discreteness and double sorts. Cross-sectional signals come back as a `wotan_array_array_f64`, one row per asset.
- **The `ml_finance` package, generated the same way:** 151 procedures: backtest statistics (probabilistic and deflated Sharpe ratios, minimum track record length, the probability of backtest overfitting), hierarchical risk parity, labeling (CUSUM filter, daily volatility, triple-barrier labels, sample uniqueness and sequential bootstrap, time-decay weights, fractional differentiation), feature importance from fitted importances and scores, feature clustering, IPCA, hidden Markov regimes, Kalman pairs trading, the volatility risk premium and dispersion backtests, Almgren-Chriss execution and Avellaneda-Stoikov quotes, transaction costs, rank IC, probabilistic forecast scores (pinball, coverage, CRPS, VaR and ES of Gaussian and Student t forecasts), and the procedures of the deep models whose arguments are numbers and handles:
  - creating a deep Heston calibrator or a CQL trading network and applying it, and switching a model's training mode (training them is hand-written);
  - conditional autoencoders: fitting on panels, factors, R²;
  - TimeGAN: its training phases and synthetic data;
  - the token forecaster: creating and sampling (its loss and optimizer registration are hand-written, [Time series as tokens](#time-series-as-tokens-from-c));
  - deep hedgers and neural SDFs: creating, saving, loading (training is hand-written);
  - the multi-asset trading environment's observations.

  N-BEATS, PatchTST and PPO agents are created and read here. Running and training them, DeepLOB, the trading environments' steps, the training of deep hedgers, neural SDFs and conditional autoencoders, TimeGAN's losses, and the remaining models (CQL, deep BSDE, deep Heston calibration, the volatility forecasters, the probabilistic forecaster, the sentiment analyzer) are hand-written ([Neural models of ml_finance](#neural-models-of-ml_finance-from-c)), and so are the feature importances, the orchestrator's daily step, the correlation graph of assets and the cross-validation of a graph-attention forecaster ([Feature importance and the orchestrator](#feature-importance-and-the-orchestrator-from-c)).
- **The `plot` package, generated the same way:** 35 procedures: PNG charts written to a path (line, multi-line, scatter and bar charts, histograms, heatmaps, Q-Q plots, forest and funnel plots of meta-analyses, and the Bayesian plots: traces, rank histograms, autocorrelation, pairs, posterior densities and intervals, energy, posterior predictive densities and statistics, Pareto k, PIT ECDF, power-scaling), each with a `wotan_plot_plotconfig` (NULL: the default chart), and a small raster API (`wotan_plot_image_new`, lines, rectangles, text, `wotan_plot_image_save_png`). Images are at most 16384 pixels a side. Another 42 hand-written functions draw charts of your own: axes, coverage buffers for anti-aliased shapes, legends, text in the embedded fonts, pixels, and PNG files in memory ([Charts of your own](#charts-of-your-own-from-c)).
- **Tensors (`tensor`), hand-written:** 104 functions: tensors as nodes of a computation graph, about 80 differentiable ops and layers (element-wise, reductions, matrix products, Cholesky solves, losses, convolutions, pooling, normalisations, embeddings, RNN, GRU and LSTM cells, a state-space scan, attention, sequence ops, CTC), back-propagation, and graph scopes (section 4, [Tensors](#tensors-gradients-from-c)).
- **Neural networks (`nn`), hand-written:** 163 functions: Sequential models of 22 kinds of layers (dense, convolutional, recurrent, attention, Transformer encoders, Mamba, mixtures of experts, graph attention, TCN) and their layers on their own, positional encodings, cross-attention and Transformer decoder blocks, GPT models with cached generation and sampling, BERT models, the GPT-2, WordPiece and time-series tokenizers, VAEs, GANs and MLPs, the Adam (also on a learning-rate schedule) and SGD optimizers, parameter and model files, checkpoints of whole training states, image augmentation and probabilistic losses (section 4, [Neural networks](#neural-networks-from-c), [GPT](#gpt-from-c), [the GPT-2 tokenizer](#the-gpt-2-tokenizer-from-c), [BERT and WordPiece](#bert-and-wordpiece-from-c), [VAEs, GANs and MLPs](#vaes-gans-and-mlps-from-c), [time series as tokens](#time-series-as-tokens-from-c), [layers on their own](#layers-on-their-own-from-c), [checkpoints and schedules](#checkpoints-and-learning-rate-schedules-from-c) and [image augmentation](#image-augmentation-from-c)).
- **DataFrames:** build one column by column or read a CSV, Excel, JSON, JSON Lines, HTML or Parquet file, pass it to any `*_from_df` function, and write it back in any of these formats.
- **Hand-written functions:** the procedures of `stats` that take a distribution, a statistic or curve you write, 2 x 2 tables per stratum or groups of matrices (the one-sample Kolmogorov-Smirnov and Cramér-von Mises tests, probability plots, the bootstrap, permutation tests, `nls`, Cochran-Mantel-Haenszel, `box_m`, `icc`), spline bases, `lowess` and the printed summaries of fitted models; 95 procedures of `bayes`: MCMC on a log density written in your language, Bayesian GLMs with all their options and from DataFrame columns, multivariate regression from DataFrame columns, models written with tensor operations, whose gradients Wotan computes ([Tensor models](#tensor-models-from-c)), and the `lp_` log densities they are made of. They return handles of the generated `bayes` types; the calibrations of prospect theory to option prices (log-normal and Heston), `prospect_portfolio_optimize`, `mental_account_portfolio` and `generate_behavioral_signal` of `behavioral_finance`; the event study (`wotan_ml_finance_compute_car`), the dispersion and volatility-risk-premium signals and the token forecaster's loss and optimizer registration of `ml_finance`; and the maximum likelihood fits of 18 distributions (`wotan_stats_fit_normal`, `_fit_gamma`, `_fit_weibull`, ...), which return one struct, `wotan_stats_distribution_fit`: the fitted parameters in the order the distribution's functions take them, their standard errors and covariance (NaN for a parameter that is fixed or unused), the log-likelihood, AIC, BIC and whether the fit converged.

A tool, `tools/capi_gen`, writes the wrappers of these seven packages and the whole header from Odin's own source, so the header always matches the library.

This guide is for two readers. Sections 1 to 9 are for programmers who call Wotan from another language; section 10 is for Wotan developers who extend the interface. Every example was compiled and run against the current code, and the output shown is the real output.

## Contents

1. [Building the library](#1-building-the-library)
2. [A first call from C](#2-a-first-call-from-c)
3. [The conventions](#3-the-conventions)
4. [Fitted models and other handles](#4-fitted-models-and-other-handles)
5. [Python](#5-python)
6. [DataFrames](#6-dataframes)
7. [Rust](#7-rust)
8. [Java](#8-java)
9. [Your own functions: callbacks](#9-your-own-functions-callbacks)
10. [Extending the interface](#10-extending-the-interface)
11. [Accuracy and validation](#11-accuracy-and-validation)
12. [Limits](#12-limits)
13. [Quick reference](#13-quick-reference)

## 1. Building the library

From the repository root:

```
odin build capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
```

This writes `wotan.dll` and its import library `wotan.lib`. Use `-linker:lld` on Windows: the default linker writes an import library whose entries name a descriptor it does not contain, and Microsoft's `link.exe` (used by Rust and MSVC C++) refuses it. MinGW's gcc links against the DLL itself and works either way. On Linux and macOS, name the output `libwotan.so` or `libwotan.dylib`. The library has been built and tested on Windows only so far.

The DLL needs only Windows' own system libraries, not even a C runtime. Put it next to your program or on the `PATH`, and the header [`capi/wotan.h`](../capi/wotan.h) on your include path.

## 2. A first call from C

Welch's t-test on R's `sleep` data, the extra hours of sleep of ten patients under two drugs:

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    double a[] = {0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0};
    double b[] = {1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4};
    wotan_stats_mean_test_result r;
    wotan_status s = wotan_stats_t_test_two_sample(a, 10, b, 10, 0.0, 0,
        WOTAN_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r);
    if (s != WOTAN_STATUS_OK) {
        fprintf(stderr, "%s\n", wotan_last_error());
        return 1;
    }
    printf("t = %.4f, df = %.2f, p = %.4f, 95%% CI [%.3f, %.3f]\n",
           r.statistic, r.df, r.p_value, r.ci_low, r.ci_high);

    /* one value is not a sample */
    s = wotan_stats_t_test_two_sample(a, 1, b, 10, 0.0, 0,
        WOTAN_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r);
    printf("status %d: %s\n", s, wotan_last_error());
    return 0;
}
```

```
gcc first.c wotan.dll -o first.exe
```

```
t = -1.8608, df = 17.78, p = 0.0794, 95% CI [-3.365, 0.205]
status 2: wotan_stats_t_test_two_sample: the input is not valid for stats.t_test_two_sample
```

These are R's `t.test(extra ~ group, data = sleep)` numbers. The header comment of each function is the Odin procedure's own documentation, followed by the defaults of its Odin arguments:

```c
/*
 * Two-sample t-test: is mean(x) - mean(y) equal to mu? By default Welch's
 * test, which does not assume equal variances (as R's t.test); equal_var
 * gives Student's test with the pooled variance (scipy's default). Needs 2
 * values in each sample.
 *
 * Wraps stats.t_test_two_sample. Defaults in Odin: mu = 0.0, equal_var = 0, alternative = WOTAN_STATS_ALTERNATIVE_TWO_SIDED, confidence = 0.95.
 */
WOTAN_API wotan_status wotan_stats_t_test_two_sample(
    const double *x,
    int64_t x_len,
    const double *y,
    int64_t y_len,
    double mu,
    int32_t equal_var,
    wotan_stats_alternative alternative,
    double confidence,
    wotan_stats_mean_test_result *out_res);
```

The [statistics guide](stats_guide.md) describes each procedure in full. The C function does the same thing under the name `wotan_stats_<procedure>`.

## 3. The conventions

**Names.** Functions are `wotan_<package>_<procedure>` and types `wotan_<package>_<type>`, all lower case. Enum constants are `WOTAN_<TYPE>_<VALUE>`, for example `WOTAN_STATS_ALTERNATIVE_LESS`. When an Odin type and a procedure would get the same C name, the type gets a suffix: `_result` for a struct (`wotan_stats_extremal_index_result`), `_kind` for an enum (`wotan_stats_p_adjust_kind`). The functions of a handle start with the handle's name: `wotan_stats_glm_result_get_params`, `..._count_names`, `..._free`.

**Arrays in.** An Odin slice becomes a pointer and a length: `x` and `x_len`. A slice of slices (the groups of an ANOVA, the predictor columns of a GLM) becomes an array of pointers, their lengths and their count: `x`, `x_lens`, `x_count`. Matrices are row-major. Booleans are 32-bit integers in arrays too, and lists of names are arrays of C strings. A function only reads its arrays, which the header marks `const`; the arrays it writes are named `out...`. A matrix (`linalg.Matrix(f64)`) is a row-major pointer with its numbers of rows and columns: `A`, `A_rows`, `A_cols`. Where Odin leaves a matrix out by default (`omega` of `wotan_finance_black_litterman`), NULL means the default.

**Structs as arguments.** A parameter whose type is a small struct of numbers is passed one field at a time. The normal distribution `d: Normal` becomes `d_mu, d_sigma`. A fixed-size array, such as the 2 x 2 table of `wotan_stats_fisher_exact`, is a pointer to its values in row-major order; the comment says how many. A function that solves for one unknown, such as `wotan_stats_solve_power_t_two_sample`, takes NAN (from `<math.h>`) for it:

```c
double z;
wotan_stats_normal_ppf(0.0, 1.0, 0.975, &z);   /* 1.959964 */
```

A struct that holds other structs, such as the swap conventions `wotan_finance_swapconventions` (whose tenors are `wotan_finance_period` structs), is passed by `const` pointer instead.

**Dates, calendars and complex numbers.**
- **Dates** are a `wotan_core_date` of `year`, `month` and `day`, passed by value. A parameter whose Odin default is the zero date (`termination` of `wotan_finance_day_count_days`) takes `{0, 0, 0}` for "no date". Every other date must exist, in years 1 to 9999. Arrays of dates are a pointer and a length, like other arrays.
- **Calendars** (`finance.Calendar`, a set of markets) are a `uint32_t` with bit `1 << WOTAN_FINANCE_CALENDARMARKET_...` set for each market. A day is a business day when it is one in every market of the set, and 0 is the calendar without holidays. A bit of no market is refused.
- **Complex numbers** are a `wotan_complex` of `re` and `im`.

**Options structs.** A parameter that holds arrays or texts, such as `wotan_stats_glm_options`, is passed by pointer, and NULL gives the defaults. These structs start with `struct_size` and a zero field means the default, so zero the struct and set `struct_size`, which is what each `*_options_init` function does. An array in an options struct is a pointer with a `_len` field (a `[]bool` is an array of `int32_t`, a `[][]f64` a pointer to arrays with `_lens` and `_count`), and a fixed-size array such as `tuning[3]` is held in the struct. An optional number (`Maybe(f64)` or `Maybe(int)` in Odin) is a number with a `has_` flag: set `has_trim = 1` and `trim = 0.2` to give it. When a later version adds fields at the end, a program compiled against the older, shorter struct keeps working: Wotan reads only the bytes `struct_size` says are there and gives the new fields their defaults. A `struct_size` of 0 is refused with `WOTAN_STATUS_INVALID_ARGUMENT`.

An options struct can hold others. A nested options struct is a pointer, NULL for its defaults: `wotan_bayes_dlm_options` points to the sampler's `wotan_bayes_sample_options` through its `sample` field. A small struct of numbers, such as a prior (`wotan_bayes_scale_prior`), is held by value, and a zero one is the default; an array of them is a fixed array (`priors[4]`, indexed by an enum the comment names) or a pointer with `_len`. An array of options structs, such as the terms of `wotan_bayes_gp`, is a pointer with `_len`, and each element needs its `struct_size` (call its `_init`). An error in a nested field names its path: `options.sample.metric is out of range`.

**Random numbers.** Functions that draw random numbers (MCMC, simulation, bootstraps) take them from a generator per calling thread. By default it starts from a random seed. `wotan_set_seed(seed)` seeds the calling thread's generator: the calls after it continue one stream from that seed, so the same seed followed by the same calls gives the same results, bit for bit, on any number of worker threads. `wotan_set_seed(0)` goes back to random seeds.

**Callbacks.** A function that calls code of yours, such as an objective to minimise, takes a function pointer and a `void *user_data` that Wotan hands back to it unchanged. Its type is in the header (`wotan_optimize_valuegradfunc`). Section 9 shows how to write one.

**Results.** Functions return a `wotan_status` and write their results through `out_...` pointers. A function that works in place, such as a solve or an optimizer step, writes into your arrays instead: they are the non-const pointers of its declaration (`double *out_b` in `wotan_linalg_chol_solve`). The status is one of:

| Status | Meaning |
|---|---|
| `WOTAN_STATUS_OK` (0) | success |
| `WOTAN_STATUS_INVALID_ARGUMENT` (1) | a NULL pointer or handle, a negative length, an enum value out of range, options without `struct_size` |
| `WOTAN_STATUS_FAILED` (2) | Wotan rejected the input (the Odin procedure returned `ok = false`), or the computation failed |

After a failure, `wotan_last_error()` returns a message naming the function and the reason. The message belongs to the calling thread and stays valid until that thread's next call; a successful call clears it. Wotan's distribution procedures have no `ok` result and report invalid parameters (a negative standard deviation, a probability outside [0, 1]) as NaN, as in Odin. Their C functions return `WOTAN_STATUS_OK` with a NaN result in that case.

**What comes back.** A number or a struct of numbers is written to your variable. An array comes back as a `wotan_array_f64` (or `wotan_array_i64`, which also carries a `[]bool` as 0 and 1): read it with `wotan_array_f64_data(a, &len)` and free it with `wotan_array_f64_free`. Bytes (an encoded PNG) come back as a `wotan_array_u8` in the same way. Rows of arrays (a signal per asset) come back as a `wotan_array_array_f64`: `wotan_array_array_f64_count(a)` rows, row `i` from `wotan_array_array_f64_row(a, i, &len)`, all freed by `wotan_array_array_f64_free`. A matrix comes back as a `wotan_matrix_f64`: `wotan_matrix_f64_data(m, &rows, &cols)` gives its values in row-major order, and `wotan_matrix_f64_free` frees it. A fitted model and any other result that holds arrays comes back as a handle (section 4). A function that returns a handle sets it to NULL when it fails.

**Text out.** A function that returns text copies it into your buffer: `(…, char *out_buf, int64_t buf_len)`. It writes at most `buf_len - 1` bytes and a terminating NUL, and returns the full length of the text. If the return value is `buf_len` or more, the text was cut; call again with a larger buffer.

**Defaults.** C has no default arguments, so every argument is passed. The comment of each function lists the defaults of the Odin procedure.

**Memory.** You free what you get: handles with their `_free`, arrays with `wotan_array_*_free`. Arrays you pass in belong to you; Wotan reads them during the call and keeps no pointer to them afterwards. Pointers that accessors return are borrowed and stay valid until the handle is freed.

**Threads.** Every function may be called from any thread, also from several at once, as long as two threads do not change the same handle at the same time. Wotan's own loops run on a pool of worker threads that it starts on the first parallel call and keeps for the life of the process. `wotan_set_max_threads(n)` caps them (0 = one per logical processor, 1 = serial); call it before anything else.

**Version.** `wotan_api_version()` returns the version of the interface in the loaded library. Compare it with `WOTAN_API_VERSION` from the header you compiled against.

## 4. Fitted models and other handles

A function whose Odin procedure returns a struct that holds arrays, such as a fitted GLM, returns a handle: an opaque pointer, `wotan_stats_glm_result *`. You read the handle through functions generated for each of its fields, pass it to the functions that take the model (prediction, summaries, tests), and free it with its `_free`.

Doll and Hill's British doctors, coronary deaths by age and smoking, as a Poisson regression with the log person-years as offset:

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* Doll and Hill: coronary deaths of British doctors by age and smoking */
    double age[]    = {40, 50, 60, 70, 80, 40, 50, 60, 70, 80};
    double smoker[] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    double pyears[] = {18790, 10673, 5710, 2585, 1462, 52407, 43248, 28612, 12663, 5317};
    double deaths[] = {2, 12, 28, 28, 31, 32, 104, 206, 186, 102};
    double age10[10], logpy[10];
    for (int i = 0; i < 10; i++) {
        age10[i] = (age[i] - 60) / 10;
        logpy[i] = log(pyears[i]);
    }

    /* the options: rates per person-year through the offset */
    wotan_stats_glm_options o;
    wotan_stats_glm_options_init(&o);
    o.offset = logpy;
    o.offset_len = 10;

    const double *x[] = {smoker, age10};
    int64_t x_lens[] = {10, 10};
    const char *names[] = {"smoker", "age10"};
    wotan_stats_glm_result *fit;
    if (wotan_stats_glm(deaths, 10, x, x_lens, 2, names, 2, WOTAN_STATS_FAMILY_POISSON, &o, &fit)) {
        fprintf(stderr, "%s\n", wotan_last_error());
        return 1;
    }

    int64_t k;
    const double *b = wotan_stats_glm_result_get_params(fit, &k);
    const double *lo = wotan_stats_glm_result_get_ci_low(fit, NULL);
    const double *hi = wotan_stats_glm_result_get_ci_high(fit, NULL);
    for (int64_t j = 0; j < k; j++) {
        char name[64];
        wotan_stats_glm_result_get_names(fit, j, name, sizeof name);
        printf("%-10s rate ratio %.3f [%.3f, %.3f]\n", name, exp(b[j]), exp(lo[j]), exp(hi[j]));
    }
    printf("deviance %.2f on %.0f df\n", wotan_stats_glm_result_get_deviance(fit),
           wotan_stats_glm_result_get_df_resid(fit));

    /* expected deaths per 1000 person-years of a smoker and a non-smoker at 65 */
    double s[] = {1, 0}, a[] = {0.5, 0.5}, off[] = {log(1000), log(1000)};
    const double *xn[] = {s, a};
    int64_t xn_lens[] = {2, 2};
    wotan_array_f64 *mu;
    if (wotan_stats_glm_predict(fit, xn, xn_lens, 2, off, 2, &mu) == WOTAN_STATUS_OK) {
        const double *m = wotan_array_f64_data(mu, NULL);
        printf("at 65: %.2f (smoker) and %.2f (non-smoker) deaths per 1000 person-years\n", m[0], m[1]);
        wotan_array_f64_free(mu);
    }
    wotan_stats_glm_result_free(fit);
    return 0;
}
```

```
Intercept  rate ratio 0.004 [0.003, 0.004]
smoker     rate ratio 1.501 [1.217, 1.852]
age10      rate ratio 2.307 [2.179, 2.442]
deviance 69.18 on 7 df
at 65: 8.34 (smoker) and 5.56 (non-smoker) deaths per 1000 person-years
```

The predictors of `glm` are columns, one array per predictor. The interface generates one function per field of the Odin result struct, named after the field. The [statistics guide](stats_guide.md) documents the fields, and so does the comment above each function in the header:

| Field in Odin | Functions |
|---|---|
| a number, `n: int` | `int64_t ..._get_n(h)` (0 for a NULL handle) |
| a flag, an enum | `int32_t ..._get_converged(h)`, `wotan_stats_family ..._get_family(h)` |
| an array, `params: []f64` | `const double *..._get_params(h, &len)`: borrowed until the handle is freed |
| a text, `name: string` | `int64_t ..._get_name(h, buf, buf_len)`: copied into your buffer |
| a list of texts, `names: []string` | `..._count_names(h)` and `..._get_names(h, i, buf, buf_len)` |
| an array of number structs, `pairs: []Tukey_Pair` | `..._count_pairs(h)` and `..._get_pairs(h, i, &pair)` |
| a matrix, `posterior_cov: linalg.Matrix(f64)` | `const double *..._get_posterior_cov(h, &rows, &cols)`: row-major, borrowed until the handle is freed |
| a struct of numbers and arrays, `params: GARCH_Params` | one function per field of it: `..._get_params_omega(h)`, `const double *..._get_params_alpha(h, &len)` |
| a struct that is itself a handle, `fit: ArimaFitResult` | `wotan_analytics_arimafitresult *..._get_fit(h)`: a borrowed handle, read with its own functions; valid until the outer handle is freed, never freed by you |
| an array of rows with texts or arrays, `terms: []Anova_Term` | `..._count_terms(h)`, then one function per field of a row with the row index: `..._get_terms_name(h, i, buf, buf_len)`, `..._get_terms_p_value(h, i)` |

An index out of range returns 0, NULL or −1 (for texts), or `WOTAN_STATUS_INVALID_ARGUMENT` (for structs). A few fields have no function: the allocator a result keeps, data a model keeps for its own refits, and texts the handle does not own. `odin run tools/capi_gen/cmd -- -list` lists them.

### Dates, calendars and curves from C

The functions of `finance` that work on real dates take `wotan_core_date` values and calendars as bitmasks (section 3).
- **Calendar arithmetic:** business days, holidays, adjustments by a business-day convention, IMM and Easter dates, day counts and year fractions.
- **Schedules:** `wotan_finance_make_schedule` gives a handle whose dates `wotan_finance_schedule_get_dates` returns. A schedule must run forward and have at most 10000 periods: generating it takes time that grows with the square of its periods.
- **Swaps and curves:** dated swaps and CDS take conventions such as `wotan_finance_swapconventions`. `wotan_finance_bootstrap_yield_curve_dated` builds a curve on real dates from deposits and par swaps.
- **Bonds:** a `wotan_finance_datedbond` or `wotan_finance_inflationlinkedbond` holds a pointer to its schedule handle, which must outlive the call; the bond is passed by pointer.
- **Inflation:** `wotan_finance_cpi_index_new` makes a CPI index from monthly fixings (each the first of a month, consecutive), which the inflation functions take. `wotan_finance_bootstrap_zero_inflation_curve` fits a zero inflation curve to zero-coupon swap quotes, and `wotan_finance_cpi_index_set_curve` lets the index forecast the months after its fixings from that curve (borrowed: keep it until the index is freed).
- **Rate curves:** the Hull-White and G2++ pricers start from a `wotan_finance_rate_curve`. Its `kind` selects a flat rate, a yield curve handle, or a discount function of yours with its `user_data`.

The example checks a TARGET holiday, bootstraps a EUR curve on real dates, reads discount factors on the dates of a schedule, and hands the curve to a Hull-White pricer's rate curve.

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* a calendar is a bitmask of markets: here euro TARGET2 */
    uint32_t target = 1u << WOTAN_FINANCE_CALENDARMARKET_TARGET;
    wotan_core_date christmas = {2025, 12, 25}, adjusted;
    int32_t open;
    wotan_finance_is_business_day(target, christmas, &open);
    wotan_finance_calendar_adjust(target, christmas, WOTAN_FINANCE_BUSINESSDAYCONVENTION_FOLLOWING, &adjusted);
    printf("25 Dec 2025 is a business day: %d; following: %04d-%02d-%02d\n", open, adjusted.year, adjusted.month, adjusted.day);

    /* EUR swap conventions: T+2, fixed 1Y 30/360, float 6M ACT/360, modified following */
    wotan_finance_swapconventions conv = {0};
    conv.calendar = target;
    conv.settlement_days = 2;
    conv.fixed_tenor = (wotan_finance_period){1, WOTAN_FINANCE_TIMEUNIT_YEARS};
    conv.fixed_convention = WOTAN_FINANCE_BUSINESSDAYCONVENTION_MODIFIEDFOLLOWING;
    conv.fixed_day_count = WOTAN_FINANCE_DAYCOUNTCONVENTION_THIRTY_360;
    conv.float_tenor = (wotan_finance_period){6, WOTAN_FINANCE_TIMEUNIT_MONTHS};
    conv.float_convention = WOTAN_FINANCE_BUSINESSDAYCONVENTION_MODIFIEDFOLLOWING;
    conv.float_day_count = WOTAN_FINANCE_DAYCOUNTCONVENTION_ACT_360;
    conv.fixing_days = 2;

    /* a curve on real dates from a 6M deposit and 2Y, 5Y and 10Y par swaps */
    wotan_core_date today = {2025, 12, 22}, spot;
    wotan_finance_swap_spot_date(&conv, today, &spot);
    wotan_finance_curvequote quotes[] = {
        {WOTAN_FINANCE_CURVEQUOTEKIND_DEPOSIT, {6, WOTAN_FINANCE_TIMEUNIT_MONTHS}, 0.0215},
        {WOTAN_FINANCE_CURVEQUOTEKIND_SWAP, {2, WOTAN_FINANCE_TIMEUNIT_YEARS}, 0.0225},
        {WOTAN_FINANCE_CURVEQUOTEKIND_SWAP, {5, WOTAN_FINANCE_TIMEUNIT_YEARS}, 0.0245},
        {WOTAN_FINANCE_CURVEQUOTEKIND_SWAP, {10, WOTAN_FINANCE_TIMEUNIT_YEARS}, 0.0270},
    };
    wotan_finance_yieldcurve *curve;
    if (wotan_finance_bootstrap_yield_curve_dated(today, quotes, 4, &conv, NULL,
                                                  WOTAN_FINANCE_CURVEINTERPOLATION_LINEARZERO, &curve) != WOTAN_STATUS_OK) {
        printf("error: %s\n", wotan_last_error());
        return 1;
    }
    printf("spot date %04d-%02d-%02d\n", spot.year, spot.month, spot.day);

    /* discount factors on the annual fixed-leg dates of a 5Y swap */
    wotan_finance_schedule *sch;
    wotan_core_date end = {spot.year + 5, spot.month, spot.day}, none = {0, 0, 0};
    wotan_finance_make_schedule(spot, end, 1, WOTAN_FINANCE_TIMEUNIT_YEARS, target,
                                WOTAN_FINANCE_BUSINESSDAYCONVENTION_MODIFIEDFOLLOWING,
                                WOTAN_FINANCE_BUSINESSDAYCONVENTION_MODIFIEDFOLLOWING,
                                WOTAN_FINANCE_DATEGENERATIONRULE_BACKWARD, 0, none, none, &sch);
    int64_t n;
    const wotan_core_date *dates = wotan_finance_schedule_get_dates(sch, &n);
    for (int64_t i = 1; i < n; i++) {
        double df;
        wotan_finance_yield_curve_discount_factor_date(curve, dates[i], &df);
        printf("%04d-%02d-%02d  discount factor %.6f\n", dates[i].year, dates[i].month, dates[i].day, df);
    }

    /* the same curve as the initial curve of a Hull-White model: 5Y forward rate */
    wotan_finance_rate_curve rc = {WOTAN_FINANCE_RATE_CURVE_KIND_YIELD_CURVE, 0, curve, NULL, NULL};
    double fwd;
    wotan_finance_rate_curve_forward(&rc, 5.0, &fwd);
    printf("instantaneous forward at 5y: %.4f%%\n", 100 * fwd);

    wotan_finance_schedule_free(sch);
    wotan_finance_yieldcurve_free(curve);
    return 0;
}
```

```
25 Dec 2025 is a business day: 0; following: 2025-12-29
spot date 2025-12-24
2026-12-24  discount factor 0.978248
2027-12-24  discount factor 0.956353
2028-12-27  discount factor 0.933182
2029-12-24  discount factor 0.909792
2030-12-24  discount factor 0.885628
instantaneous forward at 5y: 2.7574%
```

The 26th of December is a TARGET holiday and the 27th and 28th fall on a weekend, so Christmas 2025 adjusts to the 29th. The 2028 payment date, a Sunday before two holidays, moves to the 27th.

### Backtests from C

A backtest runs a strategy over the rows of a DataFrame: one row per bar, one float column of prices per symbol.
- **Runners:**
  - `wotan_finance_backtest_run` calls your `wotan_finance_strategy_fn` once per bar.
  - `wotan_finance_backtest_portfolio_run` calls a `wotan_finance_portfolio_strategy_fn` every `rebalance_frequency` bars. It writes target weights in the order of the symbols, and market orders then move the portfolio to them.
  - Both take the commission and slippage rates, the risk-free rate of the Sharpe ratio and the initial capital.
  - With `intrabar`, orders fill against the open, high and low of the bar, from the columns `<symbol>_Open`, `_High` and `_Low`.
- **The strategy's context** is valid only during its call, and the functions refuse it afterwards.
  - Read the bar, prices (`_get_price`, and `_get_price_at` for earlier bars only), the cash and positions.
  - Submit market, limit, stop and stop-limit orders, cancel them, and process resting ones.
  - The library's strategies run on the context too: SMA crossover, mean reversion, momentum and pairs trading, and the equal-weight, inverse-volatility and minimum-variance weights.
- **The result** holds the equity curve, a summary (returns, Sharpe ratio, drawdown, win rate, fills) and every fill with its symbol. `wotan_finance_plot_equity_curve` and `_plot_backtest_drawdown` chart it.

The example combines the library's SMA crossover with a stop-loss of its own, then rebalances two assets to minimum-variance weights every 21 bars. The prices come from `rand()`, so the numbers differ between platforms.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

#define BARS 500

/* the library's SMA crossover, plus a stop-loss of our own at 5% below the entry */
static void sma_with_stop(wotan_finance_strategy_context *ctx, void *user) {
    int *stops = user;
    double qty, entry, price;
    wotan_finance_context_position(ctx, "SPY", &qty, &entry);
    wotan_finance_context_get_price(ctx, "SPY", &price);
    if (qty > 0 && price < 0.95 * entry) {
        int64_t id;
        wotan_finance_order_status st;
        wotan_finance_context_submit_order(ctx, "SPY", WOTAN_FINANCE_ORDER_SIDE_SELL, qty,
                                           WOTAN_FINANCE_ORDER_TYPE_MARKET, 0, 0, &id, &st);
        (*stops)++;
        return;
    }
    wotan_finance_sma_crossover_strategy(ctx, "SPY", 10, 40, 0.95);
}

/* rebalance to minimum-variance weights over the last 60 bars, cash before that */
static int32_t min_variance(wotan_finance_strategy_context *ctx, double *weights, int64_t n, void *user) {
    if (wotan_finance_context_current_bar(ctx) < 60) return 1;
    return wotan_finance_portfolio_min_variance(ctx, 60, weights, n) == WOTAN_STATUS_OK;
}

static void report(const char *name, wotan_finance_backtest_result *r) {
    wotan_finance_backtest_summary s;
    wotan_finance_backtest_result_get_summary(r, &s);
    printf("%-14s return %6.2f%%  Sharpe %5.2f  max drawdown %6.2f%%  fills %3lld\n", name,
           100 * s.total_return, s.sharpe_ratio, 100 * s.max_drawdown, (long long)s.total_trades);
}

int main(void) {
    /* two price series of geometric random walks with a little drift */
    static double spy[BARS], tlt[BARS];
    srand(11);
    spy[0] = 400, tlt[0] = 100;
    for (int i = 1; i < BARS; i++) {
        double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
        double z1 = sqrt(-2 * log(u)) * cos(6.283185307179586 * v), z2 = sqrt(-2 * log(u)) * sin(6.283185307179586 * v);
        spy[i] = spy[i - 1] * exp(0.0004 + 0.012 * z1);
        tlt[i] = tlt[i - 1] * exp(0.0001 + 0.007 * (-0.3 * z1 + 0.95 * z2));
    }
    wotan_core_dataframe *df;
    wotan_core_dataframe_new(&df);
    wotan_core_dataframe_add_f64(df, "SPY", spy, BARS);
    wotan_core_dataframe_add_f64(df, "TLT", tlt, BARS);

    const char *one[] = {"SPY"}, *both[] = {"SPY", "TLT"};
    int stops = 0;
    wotan_finance_backtest_result *r;
    if (wotan_finance_backtest_run(df, one, 1, sma_with_stop, &stops, 100000, 0.001, 0.0005, 0.02, 0, &r) != WOTAN_STATUS_OK) {
        printf("error: %s\n", wotan_last_error());
        return 1;
    }
    report("SMA + stop", r);
    printf("stops hit: %d\n", stops);
    wotan_finance_backtest_result_free(r);

    wotan_finance_backtest_portfolio_run(df, both, 2, min_variance, NULL, 21, 100000, 0.001, 0.0005, 0.02, 0, &r);
    report("min variance", r);
    wotan_finance_backtest_fill f;
    char sym[8];
    wotan_finance_backtest_result_get_fill(r, 0, &f);
    wotan_finance_backtest_result_get_fill_symbol(r, 0, sym, sizeof sym);
    printf("first fill: bar %lld, %s %.1f %s at %.2f\n", (long long)f.fill_bar,
           f.side == WOTAN_FINANCE_ORDER_SIDE_BUY ? "buy" : "sell", f.quantity, sym, f.fill_price);
    wotan_finance_backtest_result_free(r);
    wotan_core_dataframe_free(df);
    return 0;
}
```

```
SMA + stop     return -21.88%  Sharpe -1.72  max drawdown -23.94%  fills  16
stops hit: 2
min variance   return   4.11%  Sharpe  0.04  max drawdown  -5.90%  fills  36
first fill: bar 63, buy 75.6 SPY at 412.17
```

The first rebalancing with a full lookback falls on bar 63, the third after bar 60.

### Calibration, portfolios and differentiable prices from C

The parts of `finance` that take functions, tensors or option chains work as follows:
- **Stochastic discount factors.** `wotan_finance_optionchain_new` makes an option chain from arrays. Six `wotan_finance_calibrate_sdf_*` functions fit a discount factor to its prices: linear, power utility, quadratic, exponential, and with two or four factors. Each returns the discount factor as a handle and a `wotan_finance_sdf_calibration` with the pricing errors. `converged` 0 means the optimum lies at the edge of the search range. Two-factor discount factors also have charts (`wotan_finance_plot_sdf_surface_2d`, `_plot_sdf_vs_returns`).
- **Portfolios.** `wotan_finance_portfolio_metrics` and `_portfolio_metrics_with_cvar` summarise given weights. `wotan_finance_efficient_frontier` returns a handle with one portfolio per point. `wotan_finance_constrained_minimize` minimises a function of yours over the portfolios that your limits allow.
- **Limits nobody can meet** are refused when the bounds on the weights cannot add up to 1, or when a single group's limits are out of reach. Several overlapping groups can still contradict each other; the weights returned then break a group limit, so check them.
- **Prices from callbacks.** `wotan_finance_cos_option_prices` prices a strike grid from a characteristic function, `wotan_finance_mc_compute_crn_delta_gamma` and `_crn_vega` give the Greeks of a Monte Carlo pricer, and `wotan_finance_price_payoff_continuous` prices a payoff on a state-price density.
- **Differentiable prices.** `wotan_finance_black_scholes_price` and the Hull-White and G2++ caplet and floorlet prices take and return tensors, so gradients reach their inputs ([Tensors](#tensors-gradients-from-c)).
- **Instruments.** `wotan_finance_price_convertible_bond` values convertible bonds, with calls, puts and cash dividends. `wotan_finance_create_payer_swap` fills in a swap for `wotan_finance_price_swap`. `wotan_finance_datedswap_set_current_fixing` and `_set_overnight_fixings` give a seasoned swap its past fixings. `wotan_finance_price_cds_index_intrinsic` values an index from its constituents' curves.

The example recovers the risk aversion behind Black-Scholes prices, which is (drift − rate) / volatility², then uses the frontier, an objective with limits, and option deltas from back-propagation.

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

#define N 2000 /* states of the market */
#define K 7    /* options */
#define A 3    /* assets */

/* variance plus a pull towards equal weights */
static const double COV[A * A] = {0.0100, 0.0030, 0.0010,
                                  0.0030, 0.0400, 0.0120,
                                  0.0010, 0.0120, 0.0900};

static double objective(const double *w, int64_t n, void *user) {
    double pull = *(double *)user, f = 0;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) f += w[i] * COV[i * n + j] * w[j];
        f += pull * (w[i] - 1.0 / n) * (w[i] - 1.0 / n);
    }
    return f;
}

static void gradient(const double *w, int64_t n, double *g, void *user) {
    double pull = *(double *)user;
    for (int64_t i = 0; i < n; i++) {
        g[i] = 2 * pull * (w[i] - 1.0 / n);
        for (int64_t j = 0; j < n; j++) g[i] += 2 * COV[i * n + j] * w[j];
    }
}

int main(void) {
    /* 1. the discount factor behind option prices: one-year returns of a stock
       with drift 7% and volatility 20%, and Black-Scholes calls at a rate of 2% */
    static double returns[N];
    double strikes[K], years[K], vols[K], prices[K];
    wotan_finance_optiontype types[K];
    for (int i = 0; i < N; i++) {
        double z;
        wotan_finance_norm_inv((i + 0.5) / N, &z);
        returns[i] = exp(0.07 - 0.5 * 0.04 + 0.2 * z) - 1;
    }
    for (int k = 0; k < K; k++) {
        strikes[k] = 85 + 5 * k;
        years[k] = 1;
        vols[k] = 0.2;
        types[k] = WOTAN_FINANCE_OPTIONTYPE_CALL;
        wotan_finance_black_scholes_call(100, strikes[k], 1, 0.02, 0.2, &prices[k]);
    }
    wotan_finance_optionchain *chain;
    wotan_finance_optionchain_new(strikes, years, vols, prices, types, K, &chain);
    wotan_finance_stochasticdiscountfactor *sdf;
    wotan_finance_sdf_calibration fit;
    if (wotan_finance_calibrate_sdf_power_utility(returns, N, 0.02, chain, 100, 1, &sdf, &fit) != WOTAN_STATUS_OK) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    int64_t np;
    const double *p = wotan_finance_stochasticdiscountfactor_get_parameters(sdf, &np);
    printf("risk aversion %.3f (theory %.3f), rmse %.4f, largest error %.4f\n",
           p[0], (0.07 - 0.02) / 0.04, fit.rmse, fit.max_error);
    wotan_finance_stochasticdiscountfactor_free(sdf);
    wotan_finance_optionchain_free(chain);

    /* 2. the efficient frontier of three assets */
    double mu[A] = {0.03, 0.06, 0.09};
    wotan_finance_frontier *front;
    wotan_finance_efficient_frontier(mu, A, COV, 0.02, 4, &front);
    for (int64_t i = 0; i < wotan_finance_efficient_frontier_count(front); i++) {
        wotan_finance_portfolio_summary s;
        wotan_finance_efficient_frontier_get(front, i, &s);
        const double *w = wotan_finance_efficient_frontier_get_weights(front, i, NULL);
        printf("return %.4f  volatility %.4f  Sharpe %.3f  weights %6.3f %6.3f %6.3f\n",
               s.expected_return, s.volatility, s.sharpe_ratio, w[0], w[1], w[2]);
    }
    wotan_finance_efficient_frontier_free(front);

    /* 3. an objective of your own under limits: long only, at most 50% each */
    wotan_finance_portfolioconstraints limits;
    wotan_finance_portfolioconstraints_init(&limits);
    limits.no_short_selling = 1;
    limits.max_weight = 0.5;
    double pull = 0.02;
    wotan_array_f64 *best;
    wotan_finance_constrained_minimize(A, objective, gradient, &pull, &limits, NULL, 10000, 1e-12, &best);
    const double *w = wotan_array_f64_data(best, NULL);
    printf("own objective: %.4f %.4f %.4f\n", w[0], w[1], w[2]);
    wotan_array_f64_free(best);

    limits.max_weight = 0.3; /* three assets reach 90% at most */
    if (wotan_finance_constrained_minimize(A, objective, gradient, &pull, &limits, NULL, 10000, 1e-12, &best) != WOTAN_STATUS_OK)
        printf("refused: %s\n", wotan_last_error());

    /* 4. option prices with gradients: the deltas of three calls in one pass */
    double spot[3] = {90, 100, 110}, strike[3] = {100, 100, 100}, T[3] = {1, 1, 1};
    double rate[3] = {0.02, 0.02, 0.02}, sigma[3] = {0.2, 0.2, 0.2}, price[3], delta[3];
    wotan_tensor *tS, *tK, *tT, *tr, *ts, *out, *sum;
    wotan_tensor_new(spot, 3, 3, 1, 1, &tS); /* requires_grad = 1 */
    wotan_tensor_new(strike, 3, 3, 1, 0, &tK);
    wotan_tensor_new(T, 3, 3, 1, 0, &tT);
    wotan_tensor_new(rate, 3, 3, 1, 0, &tr);
    wotan_tensor_new(sigma, 3, 3, 1, 0, &ts);
    wotan_finance_black_scholes_price(tS, tK, tT, tr, ts, WOTAN_FINANCE_OPTIONTYPE_CALL, &out);
    wotan_tensor_values(out, price, 3);
    wotan_tensor_sum(out, &sum);
    wotan_tensor_backward(sum);
    wotan_tensor_grad(tS, delta, 3);
    for (int i = 0; i < 3; i++) printf("spot %3.0f  price %7.4f  delta %.4f\n", spot[i], price[i], delta[i]);
    wotan_tensor_free_graph(&sum, 1);
    wotan_tensor_free(tS); wotan_tensor_free(tK); wotan_tensor_free(tT);
    wotan_tensor_free(tr); wotan_tensor_free(ts);
    return 0;
}
```

```
risk aversion 1.249 (theory 1.250), rmse 0.0019, largest error 0.0028
return 0.0380  volatility 0.0920  Sharpe 0.196  weights  0.801  0.131  0.068
return 0.0553  volatility 0.1227  Sharpe 0.288  weights  0.423  0.309  0.268
return 0.0727  volatility 0.1866  Sharpe 0.282  weights  0.046  0.486  0.468
return 0.0900  volatility 0.2603  Sharpe 0.269  weights -0.332  0.663  0.668
own objective: 0.5000 0.3288 0.1712
refused: wotan_finance_constrained_minimize: no portfolio meets the constraints, or one of them is not finite
spot  90  price  4.1476  delta 0.3719
spot 100  price  8.9160  delta 0.5793
spot 110  price 15.6088  delta 0.7507
```

With shorting allowed, the frontier's last point is 33% short in the first asset. The cap of 50% binds in the third part. The `wotan_finance_sdf_calibration` errors come from the grid of the search and from 2000 states standing for a continuous distribution.

### Bayesian models as callbacks from C

Some methods of `bayes` need a model as several functions, not one log density. In C each is a struct of callbacks, turned into a model handle.
- **Sequential Monte Carlo:** a `wotan_bayes_smc_callbacks` holds the log prior, the log likelihood and a prior draw. `wotan_bayes_smc_model_new` makes the model and `wotan_bayes_smc` runs it. The result holds the draws, the log evidence and its standard error.
- **LOO with moment matching:** a `wotan_bayes_loo_callbacks` holds the log posterior and the pointwise log likelihood. `wotan_bayes_loo_moment_match` takes the posterior draws on the unconstrained scale.
- **Power-scaling:** a `wotan_bayes_powerscale_callbacks` holds the log posterior, and the log prior and log likelihood to scale (either may be NULL). Sensitivity, sequences and moment matching take it. `wotan_bayes_powerscale_sequence_result_get_stat` and `wotan_bayes_powerscale_sensitivity_result_get_k_hat` read the results by component: 0 for the prior, 1 for the likelihood.
- **SBC and k-fold:** `wotan_bayes_sbc` takes a prior draw, a simulator and a posterior. `wotan_bayes_kfold` takes a fit of the training rows. Both callbacks return arrays of draws, which Wotan copies.
- **A fitted GLM** gives these models ready-made: `wotan_bayes_glm_smc_model`, `_glm_loo_model` and `_glm_powerscale_model`. The model borrows the fit, so keep the fit until the model is freed.

Callbacks may run on several threads at once. SMC's `serial` option keeps them on the calling thread, for callbacks that are not thread-safe.

The example compares two prior scales for a normal mean by their SMC log evidence, against the closed form. The prior draws come from `rand()`, so the numbers differ between platforms.

```c
#include <math.h>

#define PI 3.14159265358979323846
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

/* y_i ~ N(mu, 1) with mu ~ N(0, tau^2): which prior scale do the data favour? */
typedef struct { const double *y; int n; double tau; } Model;

static double log_prior(const double *x, int64_t x_len, double *grad, int64_t grad_len, void *data) {
    Model *m = data;
    return -0.5 * log(2 * PI * m->tau * m->tau) - 0.5 * x[0] * x[0] / (m->tau * m->tau);
}

static double log_lik(const double *x, int64_t x_len, double *grad, int64_t grad_len, void *data) {
    Model *m = data;
    double s = 0;
    for (int i = 0; i < m->n; i++) s += -0.5 * log(2 * PI) - 0.5 * (m->y[i] - x[0]) * (m->y[i] - x[0]);
    return s;
}

static void prior_draw(double *out_x, int64_t out_x_len, void *data) {
    Model *m = data;
    double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
    out_x[0] = m->tau * sqrt(-2 * log(u)) * cos(2 * PI * v);
}

/* log p(y) in closed form: y ~ N(0, I + tau^2 11') */
static double exact(const Model *m) {
    double yy = 0, sy = 0, n = m->n, t2 = m->tau * m->tau;
    for (int i = 0; i < m->n; i++) yy += m->y[i] * m->y[i], sy += m->y[i];
    return -0.5 * n * log(2 * PI) - 0.5 * log(1 + n * t2) - 0.5 * (yy - t2 * sy * sy / (1 + n * t2));
}

int main(void) {
    const double y[] = {0.8, 1.9, 1.2, 0.4, 1.6, 2.2, 0.9, 1.3, 1.1, 0.7};
    wotan_set_seed(1);
    srand(1);
    wotan_bayes_smc_options opt;
    wotan_bayes_smc_options_init(&opt);
    opt.serial = 1; /* prior_draw uses rand(), which is not thread-safe */

    double logz[2];
    const double taus[2] = {1.0, 10.0};
    for (int k = 0; k < 2; k++) {
        Model m = {y, 10, taus[k]};
        wotan_bayes_smc_callbacks cb = {log_prior, log_lik, prior_draw, &m};
        wotan_bayes_smc_model *model;
        wotan_bayes_smc_result *res;
        wotan_bayes_smc_model_new(&cb, &model);
        if (wotan_bayes_smc(model, 1, &opt, &res) != WOTAN_STATUS_OK) {
            printf("error: %s\n", wotan_last_error());
            return 1;
        }
        logz[k] = wotan_bayes_smc_result_get_log_evidence(res);
        printf("tau = %4.1f: log p(y) = %.3f +- %.3f (exact %.3f)\n", taus[k], logz[k],
               wotan_bayes_smc_result_get_log_evidence_se(res), exact(&m));
        wotan_bayes_smc_result_free(res);
        wotan_bayes_smc_model_free(model);
    }
    printf("Bayes factor tau=1 over tau=10: %.2f\n", exp(logz[0] - logz[1]));
    return 0;
}
```

```
tau =  1.0: log p(y) = -12.471 +- 0.011 (exact -12.458)
tau = 10.0: log p(y) = -14.086 +- 0.016 (exact -14.056)
Bayes factor tau=1 over tau=10: 5.03
```

Both estimates lie within two standard errors of the exact log evidence. The data favour the tighter prior by a factor of about 5.

### In C++

A `std::unique_ptr` with the `_free` function as deleter frees a handle for you. Fitting a Bayesian GLM is hand-written: `wotan_bayes_glm` takes the data and an options struct, `wotan_bayes_glm_options` (trials, offset, group-level terms, smooth terms, censoring, priors, the sampler's options), and returns a handle of the generated type `wotan_bayes_bayes_glm` (the package prefix and the Odin type `Bayes_Glm`). Everything else on the fit is generated: its fields, its summaries and its predictions. Here it is on the 23 shuttle flights before Challenger:

```cpp
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>
#include "wotan.h"

// a handle that frees itself, and a status that throws
using glm_ptr = std::unique_ptr<wotan_bayes_bayes_glm, decltype(&wotan_bayes_bayes_glm_free)>;
using array_ptr = std::unique_ptr<wotan_array_f64, decltype(&wotan_array_f64_free)>;
static void check(wotan_status s) {
    if (s != WOTAN_STATUS_OK) throw std::runtime_error(wotan_last_error());
}

int main() {
    // the 23 shuttle flights before Challenger: temperature (°F), O-ring failure
    std::vector<double> temp = {66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78,
                                67, 53, 67, 75, 70, 81, 76, 79, 75, 58, 76};
    std::vector<double> fail = {0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0,
                                0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0};
    wotan_bayes_glm_options o;
    wotan_bayes_glm_options_init(&o);  // NULL sampler options: NUTS, 4 chains of 1000 draws
    wotan_set_seed(42);                // this thread's random numbers start from seed 42

    wotan_bayes_bayes_glm *raw = nullptr;
    check(wotan_bayes_glm(temp.data(), fail.data(), 23, 1, WOTAN_BAYES_GLM_FAMILY_BINOMIAL, &o, &raw));
    glm_ptr fit(raw, &wotan_bayes_bayes_glm_free);

    wotan_bayes_chain_summary s;
    check(wotan_bayes_bayes_glm_get_summary(fit.get(), wotan_bayes_bayes_glm_get_slope_index(fit.get()), &s));
    std::printf("temperature: %.3f per degree [%.3f, %.3f], R-hat %.3f\n",
                s.draws.mean, s.draws.lower, s.draws.upper, s.rhat);

    // draws of the mean response at 31 °F; no zero-inflation, smooth or auxiliary predictors
    double x31 = 31;
    wotan_array_f64 *mu = nullptr;
    check(wotan_bayes_bayes_glm_mean(fit.get(), &x31, 1, -1, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, &mu));
    array_ptr p(mu, &wotan_array_f64_free);
    int64_t n;
    const double *v = wotan_array_f64_data(p.get(), &n);
    double m = 0;
    for (int64_t i = 0; i < n; i++) m += v[i];
    std::printf("P(failure at 31 F) = %.3f over %lld draws\n", m / n, (long long)n);
}
```

```
temperature: -0.254 per degree [-0.501, -0.077], R-hat 1.001
P(failure at 31 F) = 0.988 over 4000 draws
```

This is the logistic regression of the [Bayesian statistics guide](bayes_guide.md#a-first-model), sampled by NUTS with 4 chains of 1000 draws after 1000 warmup iterations. `wotan_set_seed` makes the run reproducible (section 3). The sampler's settings are a `wotan_bayes_sample_options` that `o.sample` can point to; NULL takes the defaults. A summary nests the summary of the draws (`s.draws.mean`, `s.draws.lower`) with the diagnostics (`s.rhat`, `s.ess_bulk`). `wotan_bayes_bayes_glm_get_draws(fit, &len)` returns the draws themselves, `wotan_bayes_bayes_glm_get_q(fit)` parameters per draw with draw `s`, parameter `j` at `[s * q + j]`, borrowed like every array an accessor returns. `wotan_bayes_bayes_glm_mean` takes the new predictors and, for models that have them, the predictors of zero-inflation, the smooth terms and the auxiliary parameter; pass NULL and 0 for those the model lacks, and a wrong count is refused.

### Bayesian GLMs from a DataFrame

`wotan_bayes_glm_from_df` takes the response and the predictors by column name. A text column enters as contrasts against its first label, and `"a:b"` and `"a*b"` are interactions. Its `wotan_bayes_glm_df_options` names the columns of group-level terms, trials, offsets, smooth terms, censoring and the predictors of zero inflation or of the auxiliary parameter. The design it returns names the parameters after the columns and turns other rows into data for predictions:

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    // insects left in 72 plots treated with sprays A to F (R's InsectSprays)
    double count[72] = {10, 7,  20, 14, 14, 12, 10, 23, 17, 20, 14, 13, 11, 17, 21, 11, 16, 14,
                        17, 17, 19, 21, 7,  13, 0,  1,  7,  2,  3,  1,  2,  1,  3,  0,  1,  4,
                        3,  5,  12, 6,  4,  3,  5,  5,  5,  5,  2,  4,  3,  5,  3,  5,  3,  6,
                        1,  1,  3,  2,  6,  4,  11, 9,  15, 22, 15, 16, 13, 10, 26, 26, 24, 13};
    const char *label[6] = {"A", "B", "C", "D", "E", "F"}, *spray[72];
    for (int i = 0; i < 72; i++) spray[i] = label[i / 12];
    wotan_core_dataframe *df;
    wotan_core_dataframe_new(&df);
    wotan_core_dataframe_add_f64(df, "count", count, 72);
    wotan_core_dataframe_add_string(df, "spray", spray, 72);

    const char *terms[1] = {"spray"};
    wotan_bayes_bayes_glm *fit;
    wotan_bayes_glm_design *design;
    wotan_set_seed(1);
    if (wotan_bayes_glm_from_df(df, "count", terms, 1, WOTAN_BAYES_GLM_FAMILY_NEGATIVE_BINOMIAL,
                                NULL, NULL, &fit, &design)) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    wotan_string_list *names;
    wotan_bayes_glm_param_names(fit, design, &names);
    for (int64_t j = 0; j < wotan_string_list_count(names); j++) {
        char name[64];
        wotan_bayes_chain_summary s;
        wotan_string_list_get(names, j, name, sizeof name);
        wotan_bayes_bayes_glm_get_summary(fit, j, &s);
        printf("%-12s %6.2f [%5.2f, %5.2f]\n", name, s.draws.mean, s.draws.lower, s.draws.upper);
    }

    // new counts for the rows of the frame, all of them treated with spray C
    wotan_stats_model_set set;
    wotan_stats_model_set_init(&set);
    set.name = "spray";
    set.level = "C";
    wotan_array_f64 *x, *y;
    wotan_array_i64 *rows;
    wotan_bayes_glm_new_data *extra;
    wotan_bayes_glm_design_new(design, df, &set, 1, 0, &x, &extra, &rows);
    int64_t nx, ny, over = 0;
    const double *px = wotan_array_f64_data(x, &nx);
    wotan_bayes_bayes_glm_predict(fit, px, nx, extra, &y);
    const double *py = wotan_array_f64_data(y, &ny);
    for (int64_t i = 0; i < ny; i++) over += py[i] > 5;
    printf("P(more than 5 insects with C) = %.3f\n", (double)over / ny);

    wotan_array_f64_free(x);
    wotan_array_f64_free(y);
    wotan_array_i64_free(rows);
    wotan_bayes_glm_new_data_free(extra);
    wotan_string_list_free(names);
    wotan_bayes_glm_design_free(design);
    wotan_bayes_bayes_glm_free(fit);
    wotan_core_dataframe_free(df);
}
```

```
Intercept      2.68 [ 2.43,  2.94]
b_spray[T.B]   0.05 [-0.31,  0.40]
b_spray[T.C]  -1.96 [-2.47, -1.45]
b_spray[T.D]  -1.09 [-1.49, -0.68]
b_spray[T.E]  -1.43 [-1.87, -0.99]
b_spray[T.F]   0.14 [-0.22,  0.49]
shape          7.45 [ 4.35, 11.79]
P(more than 5 insects with C) = 0.045
```

- **From arrays:** `wotan_bayes_glm` takes the same model as arrays. New rows are then a `wotan_bayes_glm_new_rows`, which `wotan_bayes_glm_new_data_new` turns into the handle `wotan_bayes_bayes_glm_predict` takes. NULL instead of the handle means new groups, one trial and no offset.
- **Related functions:** `wotan_bayes_glm_prior` draws from the prior, `wotan_bayes_glm_load` reads a fit saved by `wotan_bayes_bayes_glm_save`, and `wotan_bayes_glm_model_new` makes the model without sampling it.
- **Several responses:** `wotan_bayes_mvreg_from_df` fits a multivariate regression in the same way. `wotan_bayes_mvreg_predict_df` predicts the rows of a DataFrame, and `wotan_bayes_mvreg_predict` rows given as arrays.

### Tensors: gradients from C

`wotan_tensor` gives C the reverse-mode autodiff engine of the `tensor` package. A tensor is a node of a computation graph, and the pointer you hold is the node itself, not a copy. An op such as `wotan_tensor_linear` returns a new node that refers to its inputs, and `wotan_tensor_backward` walks those references back to the tensors that require a gradient.

**Values and shapes.** A tensor holds a matrix of `rows x cols` doubles in row-major order, read with `wotan_tensor_values` and written with `wotan_tensor_set_values`. It also has a logical shape `[n, c, h, w]` (`wotan_tensor_shape`), which the ops that treat a tensor as a batch read. For a tensor made by `wotan_tensor_new`, the shape is `[rows, cols, 1, 1]`. Softmax and the log-softmax work over the last dimension of the logical shape that is not 1. Every op checks its shapes first. A wrong shape fails with `WOTAN_STATUS_INVALID_ARGUMENT`, a message, and `*out` set to NULL.

**Gradients.** Make the parameters with `requires_grad` set to 1, build the loss from them, and call `wotan_tensor_backward(loss)`. `wotan_tensor_grad` then copies d loss / d parameter. It returns 0 when a tensor holds no gradient. Gradients add up over backward passes, so call `wotan_tensor_zero_grad` before each one.

**Who frees what.**
- **Leaves:** tensors made by `wotan_tensor_new` or `wotan_tensor_new_4d`. Free each with `wotan_tensor_free`.
- **Op results:** free them all in one call, `wotan_tensor_free_graph(roots, n)`, which frees every op result reachable from the roots and keeps the leaves. Free roots that share nodes in the same call.
- **Ops whose inputs need no gradient:** they record no graph, so the result is a leaf; free it with `wotan_tensor_free`.
- **A graph scope:** the simpler way for a training loop. Between `wotan_tensor_scope_begin` and `wotan_tensor_scope_end`, every op result made on the calling thread lives in the scope's arena, and `_end` releases all of them at once. The memory is kept for the next step.
- **After a free:** a node must not be used once it or one of its inputs is freed. As with any C pointer, the library cannot detect this.

Gradient descent on a straight line:

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* y = 2x + 1 at five points; fit w and b by gradient descent */
    double x[5] = {0, 1, 2, 3, 4}, y[5] = {1, 3, 5, 7, 9};
    double w0 = 0, b0 = 0;
    wotan_tensor *X, *Y, *W, *B;
    wotan_tensor_new(x, 5, 5, 1, 0, &X);
    wotan_tensor_new(y, 5, 5, 1, 0, &Y);
    wotan_tensor_new(&w0, 1, 1, 1, 1, &W); /* requires_grad = 1 */
    wotan_tensor_new(&b0, 1, 1, 1, 1, &B);

    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    double loss = 0;
    for (int step = 0; step < 500; step++) {
        wotan_tensor_scope_begin(scope, 0);
        wotan_tensor *pred, *l;
        wotan_tensor_linear(X, W, B, &pred); /* X @ W + B */
        wotan_tensor_mse_loss(pred, Y, &l);
        wotan_tensor_zero_grad(W);
        wotan_tensor_zero_grad(B);
        wotan_tensor_backward(l);
        wotan_tensor_item(l, &loss);
        wotan_tensor_scope_end(scope); /* pred and l are gone */

        double w, b, gw, gb;
        wotan_tensor_values(W, &w, 1);
        wotan_tensor_values(B, &b, 1);
        wotan_tensor_grad(W, &gw, 1);
        wotan_tensor_grad(B, &gb, 1);
        w -= 0.05 * gw;
        b -= 0.05 * gb;
        wotan_tensor_set_values(W, &w, 1);
        wotan_tensor_set_values(B, &b, 1);
    }
    double w, b;
    wotan_tensor_values(W, &w, 1);
    wotan_tensor_values(B, &b, 1);
    printf("w = %.6f, b = %.6f, loss = %.2e\n", w, b, loss);

    wotan_tensor *bad;
    if (wotan_tensor_matmul(W, X, &bad) != WOTAN_STATUS_OK)
        printf("refused: %s\n", wotan_last_error());

    wotan_tensor_scope_free(scope);
    wotan_tensor_free(X); wotan_tensor_free(Y);
    wotan_tensor_free(W); wotan_tensor_free(B);
    return 0;
}
```

```
w = 2.000000, b = 1.000000, loss = 1.75e-15
refused: wotan_tensor_matmul: the columns of a must match the rows of b
```

The ops:
- **Element-wise:**
  - arithmetic (`add`, `sub`, `mul`, `div`, a bias row, scaling, clamping);
  - activations (ReLU, leaky ReLU, GELU, sigmoid, tanh, softplus, dropout);
  - `exp`, `log`, `sqrt`, `abs`, `sin`, `cos`, `sign`, `lgamma` and the normal CDF.
- **Reductions:** sums, means, row sums, log-sum-exp, softmax and log-softmax, entropy, masked sums and means, a top-k mask.
- **Matrices:** products, a dense layer, transpose, reshape, flatten, column slices, concatenation, and a Cholesky factor and triangular solve that gradients pass through.
- **Losses:** MSE, L1, binary cross-entropy, cross-entropy over class indices, the KL divergence of a Gaussian, the negative Sharpe ratio, CTC (`wotan_tensor_ctc_loss`, with a reduction of `wotan_tensor_loss_reduction`), and the prospect-theory utility.
- **Layers:**
  - 2-D convolutions of `[n, c, h, w]`, and 1-D convolutions of channels-last sequences `[batch, t, c]` with dilation, padding, stride and groups;
  - max and average pooling;
  - batch, layer and RMS normalisation, and embeddings, whose indices are the values of a tensor;
  - RNN, GRU and LSTM cells over a whole sequence, and the selective state-space scan of Mamba;
  - scaled dot-product attention (plain, with an additive mask, or tiled as flash attention) and multi-head attention with a mask or key padding;
  - the permutes between heads and sequences.
- **Sequences `[batch, t, c]`:** steps picked by index, sliced, padded (`wotan_tensor_time_pad`), repeated by durations (a length regulator), overlap-added into signals (an inverse STFT), and masks of padded batches.

The shapes each op expects are in its header comment. Ops that build their output from integer arguments, such as paddings, lengths and the work buffers of convolutions, refuse more than 2²⁸ values, since an allocation that fails would end the process. `wotan_tensor_detach` copies values into a new leaf without a gradient.

### Neural networks from C

`wotan_nn_sequential` is a model of the `nn` package: layers applied in order, each added with a `wotan_nn_sequential_add_...` function. The model owns the layers' parameters, which start from the library's random initialisation; `wotan_set_seed` fixes it. The layers are:
- dense layers and activations (`wotan_nn_activation`);
- dropout and flatten;
- 2-D convolutions, max and average pooling, and batch normalisation;
- RNN, GRU and LSTM layers, starting from zero states;
- embeddings;
- multi-head self-attention, layer and RMS normalisation, feed-forward blocks, and Transformer encoders;
- graph attention, which keeps its own copy of the adjacency matrix;
- Mamba blocks and mixtures of experts;
- 1-D convolutions and TCN blocks.

`wotan_nn_sequential_forward(model, x, &out)` runs the model and returns a node of the graph, as an op does, so a loss built on it back-propagates into the parameters. It checks each layer's input before running that layer. An input that does not fit fails with a message that names the layer, and the partial results are freed. Sequences go in as `[batch, seq, features]`, made with `wotan_tensor_new_4d`. Layers that add their input to their result (Transformer encoders, Mamba, graph attention, a TCN block whose channels do not change) need the sequence stored that way, as one row.

`wotan_nn_adam` and `wotan_nn_sgd` update the parameters registered with them. `wotan_nn_sequential_add_to_adam` registers a model's trainable parameters, and `wotan_nn_adam_add_param` registers any tensor, optionally with its own learning rate. `_step` updates every registered parameter that holds a gradient. `_set_learning_rate` serves schedules, and `_clip_grad_norm` limits the joint norm of the gradients.

Other functions:
- `wotan_nn_sequential_set_frozen` freezes or unfreezes a range of layers.
- `wotan_nn_sequential_parameters` lists the parameters (borrowed tensors).
- `wotan_nn_save_parameters` and `wotan_nn_load_parameters` write and read them, with Adam's state if you pass the optimizer. Loading into tensors of other shapes changes nothing and reports `out_ok = 0`.
- `wotan_nn_gaussian_nll_loss`, `wotan_nn_student_t_nll_loss` and `wotan_nn_quantile_loss` give the losses of probabilistic forecasts.

Fitting sin(3x) with one hidden layer:

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* y = sin(3x) at 64 points of [-1, 1] */
    double x[64], y[64];
    for (int i = 0; i < 64; i++) {
        x[i] = -1 + 2.0 * i / 63;
        y[i] = sin(3 * x[i]);
    }
    wotan_tensor *X, *Y;
    wotan_tensor_new(x, 64, 64, 1, 0, &X);
    wotan_tensor_new(y, 64, 64, 1, 0, &Y);

    wotan_set_seed(1); /* the initial weights */
    wotan_nn_sequential *model = wotan_nn_sequential_new();
    wotan_nn_sequential_add_linear(model, 1, 16);
    wotan_nn_sequential_add_activation(model, WOTAN_NN_ACTIVATION_TANH);
    wotan_nn_sequential_add_linear(model, 16, 1);

    wotan_nn_adam *opt;
    wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt);
    wotan_nn_sequential_add_to_adam(model, opt);

    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    for (int epoch = 0; epoch <= 2000; epoch++) {
        wotan_tensor_scope_begin(scope, 0);
        wotan_tensor *pred, *loss;
        wotan_nn_adam_zero_grad(opt);
        wotan_nn_sequential_forward(model, X, &pred);
        wotan_tensor_mse_loss(pred, Y, &loss);
        wotan_tensor_backward(loss);
        double l;
        wotan_tensor_item(loss, &l);
        wotan_tensor_scope_end(scope);
        wotan_nn_adam_step(opt);
        if (epoch % 500 == 0) printf("epoch %4d  loss %.6f\n", epoch, l);
    }

    /* two features per row: the first layer takes one */
    double two[4] = {0};
    wotan_tensor *bad, *out;
    wotan_tensor_new(two, 4, 2, 2, 0, &bad);
    if (wotan_nn_sequential_forward(model, bad, &out) != WOTAN_STATUS_OK)
        printf("refused: %s\n", wotan_last_error());

    wotan_tensor_scope_free(scope);
    wotan_nn_adam_free(opt);
    wotan_nn_sequential_free(model);
    wotan_tensor_free(X); wotan_tensor_free(Y); wotan_tensor_free(bad);
    return 0;
}
```

```
epoch    0  loss 0.346136
epoch  500  loss 0.004809
epoch 1000  loss 0.001570
epoch 1500  loss 0.000782
epoch 2000  loss 0.000451
refused: wotan_nn_sequential_forward: layer 0: the input does not match the in_features (1) of a linear layer
```

### GPT from C

`wotan_nn_gpt` is the library's decoder-only Transformer: token and learned position embeddings, pre-norm blocks of causal self-attention and a feed-forward network or a mixture of experts, a final norm and the output projection to the vocabulary. `wotan_nn_gpt_new` takes the sizes and the variants: FlashAttention, experts, RMSNorm, the output weights tied to the token embedding, and the tanh approximation of GELU.

The input is token ids `[batch, seq]`, made with `wotan_tensor_new_4d(ids, n, batch, seq, 1, 1, ...)` or as a `batch` × `seq` matrix. The ids must be whole numbers below the vocabulary size and `seq` at most `max_seq_len`.

- **Training.** `wotan_nn_gpt_forward` returns logits `[batch, seq, vocab]` as a node of the graph, so a loss built on them, such as `wotan_tensor_cross_entropy_loss` with one target per position, back-propagates into the parameters. Attention is causal. An optional additive `[seq, seq]` mask goes on top. With experts, `wotan_nn_gpt_forward_aux` also returns the load-balancing loss as a node of the same graph: add it, weighted, to the loss, so that freeing the loss's graph frees both.
- **Generation.** `wotan_nn_gpt_cache` keeps the keys and values of the positions seen so far. Each `wotan_nn_gpt_forward_cached` call computes only the new tokens and gives the logits of a full forward over the whole sequence, up to rounding. It records no graph, so free its logits with `wotan_tensor_free`. A cache holds at most `max_seq_len` positions: `wotan_nn_gpt_cache_reset` starts over.
- **Sampling.** `wotan_nn_gpt_sample_temperature`, `_top_k` and `_top_p` pick the next token from one position's logits. They draw from the generator of `wotan_set_seed`. A temperature of 0 picks the largest logit, and a repetition penalty above 1 makes recently seen tokens less likely.

The model also has a parameter list in the optimizer's order, `wotan_nn_gpt_add_to_adam` and `_add_to_sgd`, freezing of all parameters or a range of blocks, and model files (`wotan_nn_gpt_save` and `_load`, which store the configuration with the weights). `wotan_nn_gpt_replace_output_head` puts a new head on the model for another vocabulary. It frees the old head's tensors, so take the parameter list again and register the model with a new optimizer.

Training a small GPT to continue a cycle of 5 tokens, then generating from a prompt through the cache:

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* a vocabulary of 5 tokens; the model learns to continue the cycle
       0 1 2 3 4 0 1 ... from any start: 5 sequences of 8 tokens */
    enum { V = 5, L = 8, B = 5 };
    double ids[B * L];
    int64_t next[B * L];
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < L; i++) {
            ids[b * L + i] = (b + i) % V;
            next[b * L + i] = (b + i + 1) % V;
        }
    }
    wotan_tensor *x;
    wotan_tensor_new_4d(ids, B * L, B, L, 1, 1, 0, &x); /* [batch 5, seq 8] */

    wotan_set_seed(1);
    wotan_nn_gpt *gpt;
    /* vocab 5, d_model 16, 2 heads, d_ff 32, 2 blocks, at most 16 positions,
       no FlashAttention or experts, dropout 0, LayerNorm, untied, exact GELU */
    wotan_nn_gpt_new(V, 16, 2, 32, 2, 16, 0, 0, 0, 0, 0.0, 0, 0, 0, &gpt);

    wotan_nn_adam *opt;
    wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &opt);
    wotan_nn_gpt_add_to_adam(gpt, opt);

    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    for (int step = 0; step <= 100; step++) {
        wotan_tensor_scope_begin(scope, 0);
        wotan_tensor *logits, *loss;
        wotan_nn_adam_zero_grad(opt);
        wotan_nn_gpt_forward(gpt, x, NULL, 0, 1, &logits);
        wotan_tensor_cross_entropy_loss(logits, next, B * L, &loss);
        wotan_tensor_backward(loss);
        double l;
        wotan_tensor_item(loss, &l);
        wotan_tensor_scope_end(scope);
        wotan_nn_adam_step(opt);
        if (step % 50 == 0) printf("step %3d  loss %.4f\n", step, l);
    }

    /* generation: the prompt 2 3, then one token at a time through the cache */
    wotan_nn_gpt_cache *cache;
    wotan_nn_gpt_cache_new(gpt, 1, &cache);
    double tok[2] = {2, 3};
    int n = 2;
    printf("generated: 2 3");
    for (int i = 0; i < 10; i++) {
        wotan_tensor *in, *logits;
        wotan_tensor_new_4d(tok, n, 1, n, 1, 1, 0, &in);
        wotan_nn_gpt_forward_cached(gpt, cache, in, &logits);
        double v[2 * V];
        wotan_tensor_values(logits, v, n * V);
        int64_t t;
        /* the last position's logits; temperature 0 = greedy */
        wotan_nn_gpt_sample_temperature(v + (n - 1) * V, V, 0.0, NULL, 0, 1.0, &t);
        printf(" %lld", (long long)t);
        tok[0] = (double)t;
        n = 1;
        wotan_tensor_free(in);
        wotan_tensor_free(logits);
    }
    printf("\n");

    /* the cache holds 11 positions and at most 16: 6 more are refused */
    wotan_tensor *more, *out;
    double six[6] = {0, 1, 2, 3, 4, 0};
    wotan_tensor_new_4d(six, 6, 1, 6, 1, 1, 0, &more);
    if (wotan_nn_gpt_forward_cached(gpt, cache, more, &out) != WOTAN_STATUS_OK)
        printf("refused: %s\n", wotan_last_error());

    wotan_tensor_free(more);
    wotan_nn_gpt_cache_free(cache);
    wotan_tensor_scope_free(scope);
    wotan_nn_adam_free(opt);
    wotan_nn_gpt_free(gpt);
    wotan_tensor_free(x);
    return 0;
}
```

```
step   0  loss 1.8675
step  50  loss 0.0037
step 100  loss 0.0015
generated: 2 3 4 0 1 2 3 4 0 1 2 3
refused: wotan_nn_gpt_forward_cached: 11 cached and 6 new positions exceed max_seq_len (16); reset the cache
```

### The GPT-2 tokenizer from C

`wotan_nn_bpe` is GPT-2's byte-level BPE tokenizer, as Hugging Face's `GPT2Tokenizer`. It turns UTF-8 text into token ids and back, and any text round-trips byte for byte. There are two ways to get one:
- `wotan_nn_bpe_load` reads a `vocab.json` and `merges.txt`, such as GPT-2's own.
- `wotan_nn_bpe_train` learns one from texts, as Hugging Face's `ByteLevelBPETokenizer` does. The vocabulary starts with the special tokens and the 256 byte symbols, then grows by merging frequent pairs. `wotan_nn_bpe_save` writes the two files, which `GPT2Tokenizer` also reads.

Special tokens such as `<|endoftext|>` are never split: in a text they become their own id.

The other functions:
- `wotan_nn_bpe_encode` returns the ids of a text as an array.
- `wotan_nn_bpe_decode` and `wotan_nn_bpe_id_to_token` copy text into your buffer and report the full length, so a short buffer can be enlarged and the call repeated.
- `wotan_nn_bpe_token_to_id` looks up a token as the vocabulary writes it: `Ġ` marks a leading space.
- `wotan_nn_bpe_tokenize_batch` encodes several texts as a batch of ids `[n, L]`, padded and with an attention mask. The ids tensor goes straight into `wotan_nn_gpt_forward`, and the vocabulary size from `wotan_nn_bpe_info` is the `vocab_size` of a matching GPT model.

A vocabulary file with an id above 2²⁴ is refused.

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* a tokenizer learned from three texts: <|endoftext|> (id 0), the 256
       byte symbols, then up to 300 tokens in all from merges */
    const char *texts[] = {"the cat sat on the mat", "the dog sat on the log",
                           "a cat and a dog"};
    const char *specials[] = {"<|endoftext|>"};
    wotan_nn_bpe *tok;
    wotan_nn_bpe_train(texts, 3, 300, specials, 1, 0, 32, &tok);
    int64_t vocab;
    wotan_nn_bpe_info(tok, &vocab, NULL, NULL, NULL);
    printf("vocabulary: %lld tokens\n", (long long)vocab);

    /* text to ids and back */
    wotan_array_i64 *ids;
    wotan_nn_bpe_encode(tok, "the cat sat<|endoftext|>a dog", &ids);
    int64_t n;
    const int64_t *v = wotan_array_i64_data(ids, &n);
    printf("ids:");
    for (int64_t i = 0; i < n; i++) printf(" %lld", (long long)v[i]);
    char text[64], token[16];
    int64_t len;
    wotan_nn_bpe_decode(tok, v, n, text, sizeof text, &len);
    printf("\ndecoded: %s\n", text);
    wotan_nn_bpe_id_to_token(tok, v[1], token, sizeof token, &len);
    printf("id %lld is \"%s\" (Ġ marks a leading space)\n", (long long)v[1], token);

    /* a batch for a GPT model: ids [3, L] padded to the longest text, and the mask */
    wotan_tensor *batch, *mask;
    wotan_nn_bpe_tokenize_batch(tok, texts, 3, 0, 1, &batch, &mask);
    int64_t shape[4];
    wotan_tensor_shape(batch, shape);
    printf("batch: [%lld, %lld]\n", (long long)shape[0], (long long)shape[1]);

    wotan_tensor_free(batch);
    wotan_tensor_free(mask);
    wotan_array_i64_free(ids);
    wotan_nn_bpe_free(tok);
    return 0;
}
```

```
vocabulary: 277 tokens
ids: 259 267 270 0 65 268
decoded: the cat sat<|endoftext|>a dog
id 267 is "Ġcat" (Ġ marks a leading space)
batch: [3, 6]
```

### BERT and WordPiece from C

`wotan_nn_bert` is the library's BERT: a bidirectional Transformer encoder with token, position and segment embeddings, and two heads.
- The **masked-language-model head** gives logits over the vocabulary at every position.
- The **classifier** on the pooled `[CLS]` position gives next-sentence prediction out of the box. `wotan_nn_bert_replace_head` gives it any number of classes for fine-tuning.

`wotan_nn_wordpiece` is BERT's tokenizer, as Hugging Face's `BertTokenizer`. It loads a `vocab.txt`, such as bert-base-uncased's, cased or uncased. `wotan_nn_wordpiece_tokenize_batch` turns texts, or sentence pairs, into the three tensors BERT takes: ids, segment ids and the attention mask, each `[n, L]`. Each row is `[CLS] text [SEP]` or `[CLS] a [SEP] b [SEP]`, cut to `max_len` and padded with `[PAD]`. Words the vocabulary cannot spell become `[UNK]`. The vocabulary size from `wotan_nn_wordpiece_info` is the `vocab_size` of a matching model.

`wotan_nn_bert_forward(model, ids, segment_ids, training, &mlm, &cls)` returns both heads' logits as nodes of one graph. Passing NULL for `&mlm` skips that head, which is what classification needs. When you keep both, free them together: `wotan_tensor_free_graph` with the loss and the other logits in one call. Id 0 is padding, which attention skips.

The rest matches GPT: the parameter list, registering with Adam or SGD, freezing all parameters or a range of blocks, and model files (`wotan_nn_bert_save` and `_load`, which also read the library's converted Hugging Face checkpoints). `wotan_nn_bert_set_layer_norm_eps` sets the LayerNorm epsilon: Hugging Face's checkpoints use 1e-12.

Fine-tuning a small BERT to tell positive from negative sentences:

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* a small vocabulary; bert-base-uncased's vocab.txt loads the same way */
    FILE *f = fopen("vocab.txt", "w");
    fputs("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\nfilm\nplot\nwas\nis\n"
          "great\ngood\nfun\nbad\ndull\nawful\nvery\nnot\n!\n.\n", f);
    fclose(f);
    wotan_nn_wordpiece *tok;
    wotan_nn_wordpiece_load("vocab.txt", 16, 1, &tok); /* uncased */
    int64_t vocab;
    wotan_nn_wordpiece_info(tok, &vocab, NULL, NULL, NULL, NULL, NULL);

    /* labelled sentences: 1 = positive, 0 = negative */
    const char *train[] = {"The film was great!", "The plot is very good.",
                           "The film was fun.", "The plot was dull.",
                           "The film is awful!", "The plot is very bad."};
    int64_t labels[] = {1, 1, 1, 0, 0, 0};
    wotan_tensor *ids, *segs, *mask;
    wotan_nn_wordpiece_tokenize_batch(tok, train, NULL, 6, 1, &ids, &segs, &mask);

    /* a small BERT whose classifier has 2 classes */
    wotan_set_seed(3);
    wotan_nn_bert *bert;
    wotan_nn_bert_new(vocab, 16, 2, 32, 2, 16, 0, 0.0, &bert);
    wotan_nn_adam *opt;
    wotan_nn_adam_new(0.005, 0.9, 0.999, 1e-8, 0, &opt);
    wotan_nn_bert_add_to_adam(bert, opt);

    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    for (int step = 0; step <= 60; step++) {
        wotan_tensor_scope_begin(scope, 0);
        wotan_tensor *logits, *loss;
        wotan_nn_adam_zero_grad(opt);
        /* NULL: no MLM logits, only the classifier's [6, 2] */
        wotan_nn_bert_forward(bert, ids, segs, 1, NULL, &logits);
        wotan_tensor_cross_entropy_loss(logits, labels, 6, &loss);
        wotan_tensor_backward(loss);
        double l;
        wotan_tensor_item(loss, &l);
        wotan_tensor_scope_end(scope);
        wotan_nn_adam_step(opt);
        if (step % 20 == 0) printf("step %2d  loss %.4f\n", step, l);
    }

    /* new sentences */
    const char *test[] = {"The plot was very great!", "The film is not fun, dull."};
    wotan_tensor *tids, *tsegs, *tmask, *logits;
    wotan_nn_wordpiece_tokenize_batch(tok, test, NULL, 2, 1, &tids, &tsegs, &tmask);
    wotan_nn_bert_forward(bert, tids, tsegs, 0, NULL, &logits);
    double v[4];
    wotan_tensor_values(logits, v, 4);
    for (int i = 0; i < 2; i++)
        printf("%-28s %s\n", test[i], v[2 * i + 1] > v[2 * i] ? "positive" : "negative");
    wotan_tensor_free_graph(&logits, 1);

    /* "awful" is in the vocabulary, "terrible" is not: [UNK] */
    wotan_array_i64 *enc;
    wotan_nn_wordpiece_encode(tok, "awful terrible", &enc);
    int64_t n;
    const int64_t *e = wotan_array_i64_data(enc, &n);
    printf("awful terrible -> %lld %lld\n", (long long)e[0], (long long)e[1]);

    wotan_array_i64_free(enc);
    wotan_tensor_free(tids); wotan_tensor_free(tsegs); wotan_tensor_free(tmask);
    wotan_tensor_free(ids); wotan_tensor_free(segs); wotan_tensor_free(mask);
    wotan_tensor_scope_free(scope);
    wotan_nn_adam_free(opt);
    wotan_nn_bert_free(bert);
    wotan_nn_wordpiece_free(tok);
    return 0;
}
```

```
step  0  loss 0.7298
step 20  loss 0.1970
step 40  loss 0.0028
step 60  loss 0.0015
The plot was very great!     positive
The film is not fun, dull.   negative
awful terrible -> 15 1
```

### VAEs, GANs and MLPs from C

The library's small generative models and its multilayer perceptron each have a handle:
- **`wotan_nn_vae`, a variational autoencoder.** Its encoder has one hidden ReLU layer and gives the mean and log-variance of the latent variables, both clamped to [−5, 5]. Its decoder has two hidden ReLU layers and a tanh output in [−1, 1]. `wotan_nn_vae_encode` returns `mu` and `log_var` as nodes of one graph. `wotan_nn_vae_reparameterize` draws `z = mu + exp(log_var / 2)·ε`, so gradients flow back into the encoder, and `wotan_nn_vae_decode` maps `z` back to data. `wotan_tensor_kl_divergence(mu, log_var)` is the KL term of the loss.
- **`wotan_nn_generator` and `wotan_nn_discriminator`, a GAN.** The generator maps noise to data with a tanh output. The discriminator gives the probability that each row is real, or with `sigmoid` 0 the raw score of a WGAN critic. You write the training loop: detach the generated batch (`wotan_tensor_detach`) for the discriminator's step, and give each network its own optimizer.
- **`wotan_nn_mlp`, a multilayer perceptron.** It is a stack of dense layers with one activation between them, and its forward takes an optional dropout probability.

Each model's `_parameters` function lists its weights and biases. Register them with `wotan_nn_adam_add_param` or `wotan_nn_sgd_add_param`, or pass them to `wotan_nn_save_parameters`. The VAE (two files: encoder and decoder), the generator and the discriminator also have `_save` and `_load`. A file whose layers do not fit together is refused. Draws (the reparameterization, dropout) come from the generator of `wotan_set_seed`.

A VAE with one latent variable learns points on a curve; decoding a grid of latent values traces the curve:

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

enum { B = 64 }; /* points per step */

int main(void) {
    /* points (t, 0.8 sin 3t) of a curve, t uniform in [-1, 1]; a VAE with
       one latent variable learns to place them along it */
    srand(1);
    wotan_set_seed(1);
    wotan_nn_vae *vae;
    wotan_nn_vae_new(2, 32, 1, &vae); /* 2 values -> 32 -> 1 latent */
    wotan_tensor_list *ps;
    wotan_nn_vae_parameters(vae, &ps);
    wotan_nn_adam *opt;
    wotan_nn_adam_new(0.003, 0.9, 0.999, 1e-8, 0, &opt);
    for (int64_t i = 0; i < wotan_tensor_list_count(ps); i++)
        wotan_nn_adam_add_param(opt, wotan_tensor_list_get(ps, i), 0);

    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    for (int step = 0; step <= 4000; step++) {
        double pts[2 * B];
        for (int i = 0; i < B; i++) {
            double t = 2.0 * rand() / RAND_MAX - 1;
            pts[2 * i] = t;
            pts[2 * i + 1] = 0.8 * sin(3 * t);
        }
        wotan_tensor *x;
        wotan_tensor_new(pts, 2 * B, B, 2, 0, &x);
        wotan_tensor_scope_begin(scope, 0);
        wotan_tensor *mu, *log_var, *z, *recon, *rec_loss, *kl, *kl_w, *loss;
        wotan_nn_adam_zero_grad(opt);
        wotan_nn_vae_encode(vae, x, &mu, &log_var);
        wotan_nn_vae_reparameterize(mu, log_var, &z); /* z = mu + sigma eps */
        wotan_nn_vae_decode(vae, z, &recon);
        wotan_tensor_mse_loss(recon, x, &rec_loss);
        wotan_tensor_kl_divergence(mu, log_var, &kl);
        wotan_tensor_scale(kl, 0.001, &kl_w);
        wotan_tensor_add(rec_loss, kl_w, &loss);
        wotan_tensor_backward(loss);
        double l;
        wotan_tensor_item(loss, &l);
        wotan_tensor_scope_end(scope);
        wotan_nn_adam_step(opt);
        wotan_tensor_free(x);
        if (step % 1000 == 0) printf("step %4d  loss %.5f\n", step, l);
    }

    /* decode a grid of latent values: points along the curve */
    double zs[9];
    for (int i = 0; i < 9; i++) zs[i] = -2 + 0.5 * i;
    wotan_tensor *z, *out;
    wotan_tensor_new(zs, 9, 9, 1, 0, &z);
    wotan_nn_vae_decode(vae, z, &out);
    double v[18];
    wotan_tensor_values(out, v, 18);
    for (int i = 0; i < 9; i++)
        printf("z %5.2f -> (%6.3f, %6.3f)  0.8 sin(3x) = %6.3f\n", zs[i], v[2 * i], v[2 * i + 1],
               0.8 * sin(3 * v[2 * i]));
    wotan_tensor_free_graph(&out, 1);
    wotan_tensor_free(z);

    wotan_tensor_scope_free(scope);
    wotan_nn_adam_free(opt);
    wotan_tensor_list_free(ps);
    wotan_nn_vae_free(vae);
    return 0;
}
```

```
step    0  loss 0.34539
step 1000  loss 0.00491
step 2000  loss 0.00474
step 3000  loss 0.00479
step 4000  loss 0.00513
z -2.00 -> (-0.745, -0.618)  0.8 sin(3x) = -0.630
z -1.50 -> (-0.557, -0.785)  0.8 sin(3x) = -0.796
z -1.00 -> (-0.335, -0.685)  0.8 sin(3x) = -0.676
z -0.50 -> (-0.160, -0.364)  0.8 sin(3x) = -0.370
z  0.00 -> ( 0.001,  0.017)  0.8 sin(3x) =  0.002
z  0.50 -> ( 0.172,  0.398)  0.8 sin(3x) =  0.395
z  1.00 -> ( 0.379,  0.716)  0.8 sin(3x) =  0.726
z  1.50 -> ( 0.575,  0.774)  0.8 sin(3x) =  0.791
z  2.00 -> ( 0.767,  0.617)  0.8 sin(3x) =  0.595
```

### Time series as tokens from C

`wotan_nn_ts_tokenizer` is Chronos' tokenizer for time series. It divides a series by its scale, the mean |value| of its context (`wotan_nn_ts_scale`). Each scaled value becomes the token of its bin: the bins have evenly spaced centers on [`low`, `high`], and ids below `n_special` are special. Missing values (NaN) become `pad_id`, with 0 in the attention mask.
- `wotan_nn_ts_encode` and `_decode` convert values to tokens and back at a given scale; decoding gives the bin centers.
- `wotan_nn_ts_encode_context` keeps a context's last `context_length` values and returns their scale.
- `wotan_nn_ts_encode_batch` left-pads contexts of different lengths into one batch of tokens and masks for a model such as `wotan_nn_gpt`.

`ml_finance`'s token forecaster puts this tokenizer and a GPT together. `wotan_ml_finance_token_forecaster_new` takes the window lengths, the vocabulary and bin range, and the model's sizes. `wotan_ml_finance_token_forecaster_loss` is the next-token cross-entropy of a batch of windows; call it inside a graph scope, because the tokens live there. `wotan_ml_finance_token_forecaster_add_to_adam` registers the model with Adam. `wotan_ml_finance_token_forecaster_sample` draws whole sample paths of the forecast, path by path through the key-value cache, so any statistic of the paths has a forecast: quantiles per step (`wotan_ml_finance_prob_forecast_sample_quantiles`), the sum over the horizon, the minimum of a path.

The bin range matters. Chronos' default, [−15, 15], suits series that swing far from their mean. A series that stays near its mean needs a narrower range, or most of its values fall into a few bins.

Training a small forecaster on a seasonal series and forecasting the last 6 values from the 24 before them:

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

enum { N = 400, C = 24, H = 6, B = 32, PATHS = 200 };

int main(void) {
    /* a monthly-style series: level 10, a 12-step season and noise */
    double y[N];
    srand(5);
    for (int t = 0; t < N; t++)
        y[t] = 10 + 3 * sin(6.283185307179586 * t / 12) + 0.3 * (2.0 * rand() / RAND_MAX - 1);

    /* a small GPT over 256 tokens: 24 values of context, 6 to forecast. Each
       window is divided by its context's mean |value| (about 10 here), so the
       bins cover 0.4 ..= 1.6 of it (Chronos' default range is -15 ..= 15) */
    wotan_set_seed(5);
    wotan_ml_finance_tokenforecaster *fc;
    if (wotan_ml_finance_token_forecaster_new(C, H, 256, 0.4, 1.6, 32, 4, 64, 2, 0.0, &fc) != WOTAN_STATUS_OK) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    wotan_nn_adam *opt;
    wotan_nn_adam_new(0.003, 0.9, 0.999, 1e-8, 0, &opt);
    wotan_ml_finance_token_forecaster_add_to_adam(fc, opt);

    /* training on random windows of C + H values from the first N - H points */
    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    double win[B * (C + H)];
    for (int step = 0; step <= 300; step++) {
        for (int b = 0; b < B; b++) {
            int s = rand() % (N - H - (C + H));
            for (int i = 0; i < C + H; i++) win[b * (C + H) + i] = y[s + i];
        }
        wotan_tensor_scope_begin(scope, 0); /* the loss needs a graph scope */
        wotan_tensor *loss;
        wotan_nn_adam_zero_grad(opt);
        wotan_ml_finance_token_forecaster_loss(fc, win, B * (C + H), B, 1, &loss);
        wotan_tensor_backward(loss);
        double l;
        wotan_tensor_item(loss, &l);
        wotan_tensor_scope_end(scope);
        wotan_nn_adam_step(opt);
        if (step % 100 == 0) printf("step %3d  cross-entropy %.3f\n", step, l);
    }

    /* 200 sample paths of the last H values from the C values before them */
    wotan_array_f64 *paths;
    wotan_ml_finance_token_forecaster_sample(fc, y + N - H - C, C, PATHS, 1.0, 0, &paths);
    int64_t n;
    const double *p = wotan_array_f64_data(paths, &n); /* [PATHS, H] row-major */
    double levels[3] = {0.1, 0.5, 0.9};
    printf("step   q10    q50    q90   actual\n");
    for (int h = 0; h < H; h++) {
        double col[PATHS], q[3];
        for (int s = 0; s < PATHS; s++) col[s] = p[s * H + h];
        wotan_ml_finance_prob_forecast_sample_quantiles(col, PATHS, levels, 3, q, 3);
        printf("%4d  %5.2f  %5.2f  %5.2f   %5.2f\n", h + 1, q[0], q[1], q[2], y[N - H + h]);
    }

    wotan_array_f64_free(paths);
    wotan_tensor_scope_free(scope);
    wotan_nn_adam_free(opt);
    wotan_ml_finance_tokenforecaster_free(fc);
    return 0;
}
```

```
step   0  cross-entropy 5.671
step 100  cross-entropy 2.489
step 200  cross-entropy 1.110
step 300  cross-entropy 0.656
step   q10    q50    q90   actual
   1   7.37   7.37   7.37    7.61
   2   8.23   8.23   8.23    8.56
   3   9.75  10.18  11.23   10.27
   4  11.55  11.65  13.13   11.26
   5  11.46  12.51  12.84   12.58
   6  11.50  12.74  13.03   12.86
```

The medians follow the season, but the intervals of the first two steps are too narrow (q10 = q90): after 300 steps the small model is overconfident close to the context. Longer training made the intervals worse, as the model memorized the training windows: judge a forecaster on windows it was not trained on, for example with `wotan_ml_finance_prob_forecast_sample_crps`.

### Layers on their own from C

A Sequential model's layers can also be used one at a time. `wotan_nn_sequential_layer_kind` and `_layer_parameters` give layer `i`'s kind and its parameters; the recurrent layers list `w_ih`, `w_hh` and `bias` (a GRU also `bias_hn`), the arguments of `wotan_tensor_rnn`, `_gru` and `_lstm`. `wotan_nn_sequential_remove_last` drops the last layer, so a new one can take its place, for example a new head for fine-tuning.

Layer `i` can also run alone, with inputs the Sequential forward does not take:
- `wotan_nn_sequential_layer_forward` runs it on its own: the activations of one layer, or a model run layer by layer, which gives the same result as the whole forward.
- `_layer_forward_state` runs an RNN, GRU or LSTM layer, or a Mamba layer, from a given initial state instead of zeros. The state gets a gradient if it requires one. An RNN or GRU's last output step is its final hidden state, so a long series can be processed in chunks. An LSTM's final cell state is not returned.
- `_layer_forward_masked` runs attention with key padding (1 attends to a key, 0 hides it, as in a tokenizer's attention mask) or an additive mask (`wotan_nn_causal_mask` builds the causal one).
- `_layer_forward_graph` runs graph attention with another adjacency than the one the layer was made with.
- `_layer_forward_moe` runs a mixture of experts and also returns its load-balancing loss as a node of the same graph.

Three layers exist only on their own:
- `wotan_nn_positional_encoding` adds the sinusoidal encoding of "Attention Is All You Need" to `[batch, seq, d_model]` inputs.
- `wotan_nn_cross_attention` lets queries from one sequence attend to another (an encoder's output).
- `wotan_nn_decoder_block` is the original Transformer's decoder block: causal self-attention, cross-attention to the encoder output and a feed-forward network, each with a residual connection and LayerNorm. Its decoder input must be stored as one row, as `wotan_tensor_new_4d` makes it, because the block adds it to its result.

A single position (`batch · seq = 1`) is refused by Mamba layers, where the library fails on it, and by graph attention, which reads one node in a batch of one as a plain matrix.

Streaming a series through a GRU in two chunks, then a decoder block:

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

enum { T = 12, H = 4 }; /* 12 steps of one feature, 4 hidden units */

int main(void) {
    double x[T];
    for (int t = 0; t < T; t++) x[t] = sin(0.5 * t);

    wotan_set_seed(2);
    wotan_nn_sequential *m = wotan_nn_sequential_new();
    wotan_nn_sequential_add_recurrent(m, 1, 1, H); /* kind 1: GRU, 1 -> 4 */
    wotan_nn_layer_kind kind;
    wotan_nn_sequential_layer_kind(m, 0, &kind);
    printf("layer 0 is a GRU: %d\n", kind == WOTAN_NN_LAYER_KIND_GRU);

    /* the whole series at once: hidden states [1, 12, 4] */
    wotan_tensor *all, *whole;
    wotan_tensor_new_4d(x, T, 1, T, 1, 1, 0, &all);
    wotan_nn_sequential_layer_forward(m, 0, all, &whole);
    double ref[T * H];
    wotan_tensor_values(whole, ref, T * H);

    /* the same in two chunks of 6 steps: the second starts from the last
       hidden state of the first */
    double h[H] = {0}, out[T * H];
    for (int c = 0; c < 2; c++) {
        wotan_tensor *chunk, *h0, *y;
        wotan_tensor_new_4d(x + 6 * c, 6, 1, 6, 1, 1, 0, &chunk);
        wotan_tensor_new(h, H, 1, H, 0, &h0);
        wotan_nn_sequential_layer_forward_state(m, 0, chunk, h0, NULL, &y);
        wotan_tensor_values(y, out + 6 * c * H, 6 * H);
        for (int k = 0; k < H; k++) h[k] = out[(6 * c + 5) * H + k]; /* last step */
        wotan_tensor_free_graph(&y, 1);
        wotan_tensor_free(chunk);
        wotan_tensor_free(h0);
    }
    double diff = 0;
    for (int i = 0; i < T * H; i++) diff = fmax(diff, fabs(out[i] - ref[i]));
    printf("chunked vs whole: largest difference %.1e\n", diff);

    /* a decoder block: 3 decoder positions attend causally to themselves and
       to 5 encoder positions (d_model 8, 2 heads) */
    wotan_nn_decoder_block *dec;
    wotan_nn_decoder_block_new(8, 2, 16, 0, &dec);
    double d[3 * 8], e[5 * 8], mask[9];
    for (int i = 0; i < 24; i++) d[i] = 0.1 * (i % 7);
    for (int i = 0; i < 40; i++) e[i] = 0.05 * (i % 9);
    wotan_tensor *din, *enc, *dout;
    wotan_tensor_new_4d(d, 24, 1, 3, 8, 1, 0, &din);
    wotan_tensor_new_4d(e, 40, 1, 5, 8, 1, 0, &enc);
    wotan_nn_causal_mask(3, mask, 9); /* the block is causal; this mask adds nothing */
    wotan_nn_decoder_block_forward(dec, din, enc, mask, 9, &dout);
    int64_t shape[4];
    wotan_tensor_shape(dout, shape);
    printf("decoder output: [%lld, %lld, %lld]\n", (long long)shape[0], (long long)shape[1], (long long)shape[2]);

    /* a single position is refused by layers that cannot take it */
    wotan_nn_sequential *mb = wotan_nn_sequential_new();
    wotan_nn_sequential_add_mamba(mb, 8, 4);
    wotan_tensor *one, *bad;
    wotan_tensor_new_4d(d, 8, 1, 1, 8, 1, 0, &one);
    if (wotan_nn_sequential_forward(mb, one, &bad) != WOTAN_STATUS_OK) printf("refused: %s\n", wotan_last_error());

    wotan_tensor_free_graph(&dout, 1);
    wotan_tensor_free_graph(&whole, 1);
    wotan_tensor_free(din); wotan_tensor_free(enc); wotan_tensor_free(all); wotan_tensor_free(one);
    wotan_nn_decoder_block_free(dec);
    wotan_nn_sequential_free(m);
    wotan_nn_sequential_free(mb);
    return 0;
}
```

```
layer 0 is a GRU: 1
chunked vs whole: largest difference 0.0e+00
decoder output: [1, 3, 8]
refused: wotan_nn_sequential_forward: layer 0: a Mamba layer needs batch * seq >= 2 (the library fails on a single position)
```

### Checkpoints and learning-rate schedules from C

`wotan_nn_save_checkpoint` saves a whole training state in one file: the Sequential model (every layer's configuration, weights and frozen flags), the Adam optimizer's state (settings, step counts and moments) and an epoch. `wotan_nn_load_checkpoint` returns a new model, a new optimizer with the model's trainable parameters registered and their moments restored, and the epoch. Training resumed from it takes the same steps as training that never stopped. The loaded model starts in evaluation mode, so switch it with `wotan_nn_sequential_set_training` before training it further.

`wotan_nn_sequential_load_partial` loads a checkpoint's layers into an existing model where position, kind and configuration match, and skips the others. Use it for transfer learning: load a trained body, keep a new head.

A file that is missing, truncated or not a checkpoint fails. So does one whose stored tensor has another size than its layer's configuration fixes.

The learning-rate schedules come from `optimize`:
- `wotan_optimize_lr_constant`, `_step_decay`, `_linear_decay` and `_cosine` each make a `wotan_optimize_lr_schedule`, optionally with a linear warmup.
- `wotan_optimize_lr_schedule_at` gives the rate of any step in closed form, so training can resume at any step.
- With SGD, pass that rate to `wotan_nn_sgd_set_learning_rate` before each step.
- With Adam, `wotan_nn_adam_step_scheduled(opt, &schedule, step)` takes the step at the schedule's rate. Parameters registered with their own rates are each scheduled as a separate group, as torch schedules param groups: a cosine takes each of them to the same final rate.

A cosine schedule with warmup, and a run interrupted by a checkpoint that ends exactly where the uninterrupted run ends:

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

enum { N = 32, STEPS = 100 };

static double train(wotan_nn_sequential *m, wotan_nn_adam *opt, const wotan_optimize_lr_schedule *s,
                    wotan_tensor *x, wotan_tensor *y, int from, int to) {
    double l = 0;
    for (int step = from; step < to; step++) {
        wotan_tensor *pred, *loss;
        wotan_nn_adam_zero_grad(opt);
        wotan_nn_sequential_forward(m, x, &pred);
        wotan_tensor_mse_loss(pred, y, &loss);
        wotan_tensor_backward(loss);
        wotan_tensor_item(loss, &l);
        wotan_tensor_free_graph(&loss, 1);
        wotan_nn_adam_step_scheduled(opt, s, step); /* the rate of this step */
    }
    return l;
}

int main(void) {
    double xv[N], yv[N];
    for (int i = 0; i < N; i++) {
        xv[i] = -1 + 2.0 * i / (N - 1);
        yv[i] = xv[i] * xv[i];
    }
    wotan_tensor *x, *y;
    wotan_tensor_new(xv, N, N, 1, 0, &x);
    wotan_tensor_new(yv, N, N, 1, 0, &y);

    /* a cosine from 0.05 to 0.001 over 100 steps, after 10 warmup steps from 0.2 * 0.05 */
    wotan_optimize_lr_schedule s;
    wotan_optimize_lr_cosine(0.05, STEPS, 0.001, 10, 0.2, &s);
    for (int step = 0; step <= 100; step += 25) {
        double lr;
        wotan_optimize_lr_schedule_at(s.decay, s.base_lr, s.final_lr, s.total_steps, s.step_size,
                                      s.gamma, s.warmup_steps, s.warmup_start, step, 0, &lr);
        printf("step %3d  learning rate %.5f\n", step, lr);
    }

    /* the same model trained twice: 100 steps in one go, and 50 steps, a
       checkpoint, then 50 more steps from the loaded checkpoint */
    double loss[2];
    for (int run = 0; run < 2; run++) {
        wotan_set_seed(4); /* the same initial weights */
        wotan_nn_sequential *m = wotan_nn_sequential_new();
        wotan_nn_sequential_add_linear(m, 1, 16);
        wotan_nn_sequential_add_activation(m, WOTAN_NN_ACTIVATION_TANH);
        wotan_nn_sequential_add_linear(m, 16, 1);
        wotan_nn_adam *opt;
        wotan_nn_adam_new(0.05, 0.9, 0.999, 1e-8, 0, &opt);
        wotan_nn_sequential_add_to_adam(m, opt);
        if (run == 0) {
            loss[0] = train(m, opt, &s, x, y, 0, STEPS);
        } else {
            train(m, opt, &s, x, y, 0, 50);
            int32_t ok;
            wotan_nn_save_checkpoint(m, opt, "fit.ckpt", 50, &ok);
            wotan_nn_sequential_free(m);
            wotan_nn_adam_free(opt);

            int64_t epoch;
            wotan_nn_load_checkpoint("fit.ckpt", &m, &opt, &epoch);
            wotan_nn_sequential_set_training(m, 1); /* loaded models start in evaluation mode */
            loss[1] = train(m, opt, &s, x, y, (int)epoch, STEPS);
        }
        wotan_nn_sequential_free(m);
        wotan_nn_adam_free(opt);
    }
    printf("final loss: in one go %.10f, resumed from the checkpoint %.10f\n", loss[0], loss[1]);

    wotan_tensor_free(x);
    wotan_tensor_free(y);
    return 0;
}
```

```
step   0  learning rate 0.01000
step  25  learning rate 0.04672
step  50  learning rate 0.02975
step  75  learning rate 0.00975
step 100  learning rate 0.00100
final loss: in one go 0.0611629659, resumed from the checkpoint 0.0611629659
```

### Image augmentation from C

`wotan_nn_affine_transform_image` rotates one `height` x `width` image (row-major) counter-clockwise by `angle_deg` degrees, scales it by `scale` about its center and shifts it by `(tx, ty)` pixels into `out`. Every output pixel samples the input bilinearly at its inverse-mapped position, with zeros outside the image, as torchvision's `affine(img, -angle_deg, [tx, ty], scale, 0)`. `out` must hold `width * height` values and must not overlap the input.

`wotan_nn_augment_batch(batch, rotation_range, translation_range, scale_range, &out)` applies one random transformation per image of a batch of logical shape `[n, c, h, w]`, the same for all channels of an image:
- the angle is uniform in ±`rotation_range` degrees;
- the shifts are integers uniform in ±`translation_range` pixels;
- the scale is uniform in 1 ± `scale_range`, which must be below 1.

The draws come from the generator of `wotan_set_seed`, so a seeded run repeats. The result is a new tensor without a gradient and outside the batch's graph; free it with `wotan_tensor_free`. To train without augmentation, use the batch itself (the library's `apply = false`).

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

static void show(const double *img, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) printf(" %4.2f", img[y * w + x]);
        printf("\n");
    }
}

int main(void) {
    /* a horizontal bar in a 5 x 5 image */
    double bar[25] = {0}, out[25];
    for (int x = 1; x < 4; x++) bar[2 * 5 + x] = 1;

    /* 90 degrees counter-clockwise about the center: the bar stands upright */
    wotan_nn_affine_transform_image(bar, 25, 5, 5, 90, 0, 0, 1, out, 25);
    printf("rotated by 90 degrees:\n");
    show(out, 5, 5);

    /* shifted one pixel right and one down */
    wotan_nn_affine_transform_image(bar, 25, 5, 5, 0, 1, 1, 1, out, 25);
    printf("shifted by (1, 1):\n");
    show(out, 5, 5);

    /* a batch of 4 images with 2 channels each: one random transformation per
       image, the same for both channels */
    double data[4 * 2 * 25];
    for (int i = 0; i < 4 * 2; i++)
        for (int p = 0; p < 25; p++) data[i * 25 + p] = bar[p];
    wotan_tensor *batch, *aug;
    wotan_tensor_new_4d(data, 4 * 2 * 25, 4, 2, 5, 5, 0, &batch);
    wotan_set_seed(3);
    if (wotan_nn_augment_batch(batch, 15, 1, 0.1, &aug) != WOTAN_STATUS_OK) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    double v[4 * 2 * 25];
    wotan_tensor_values(aug, v, 4 * 2 * 25);
    for (int n = 0; n < 4; n++) {
        double sum = 0, diff = 0; /* diff: the largest |channel 1 - channel 0| */
        for (int p = 0; p < 25; p++) {
            sum += v[(n * 2) * 25 + p];
            double d = fabs(v[(n * 2) * 25 + p] - v[(n * 2 + 1) * 25 + p]);
            if (d > diff) diff = d;
        }
        printf("image %d: sum of channel 0 %.4f, largest |channel 1 - channel 0| %.1f\n", n, sum, diff);
    }
    wotan_tensor_free(aug);
    wotan_tensor_free(batch);
    return 0;
}
```

```
rotated by 90 degrees:
 0.00 0.00 0.00 0.00 0.00
 0.00 0.00 1.00 0.00 0.00
 0.00 0.00 1.00 0.00 0.00
 0.00 0.00 1.00 0.00 0.00
 0.00 0.00 0.00 0.00 0.00
shifted by (1, 1):
 0.00 0.00 0.00 0.00 0.00
 0.00 0.00 0.00 0.00 0.00
 0.00 0.00 0.00 0.00 0.00
 0.00 0.00 1.00 1.00 1.00
 0.00 0.00 0.00 0.00 0.00
image 0: sum of channel 0 3.1696, largest |channel 1 - channel 0| 0.0
image 1: sum of channel 0 2.6375, largest |channel 1 - channel 0| 0.0
image 2: sum of channel 0 2.6557, largest |channel 1 - channel 0| 0.0
image 3: sum of channel 0 3.0905, largest |channel 1 - channel 0| 0.0
```

### Neural models of ml_finance from C

The generated functions create the neural models of `ml_finance` and read their settings. The hand-written ones below run and train them on tensors (section 4, [Tensors](#tensors-gradients-from-c)).

**DeepLOB** classifies limit-order-book windows.
- **Model:** `wotan_ml_finance_deeplob_new(time_steps, price_levels, num_classes, hidden_dim, dropout_prob, seq_backend, &m)` makes one. Its sequence layer is a `wotan_nn_seq_backend`: LSTM, GRU, Mamba or TCN.
- **Data:** `wotan_ml_finance_deeplob_lobster_windows` turns a LOBSTER order book into windows of logical shape `[n, 3, time_steps, levels]`, with labels (0 down, 1 stationary, 2 up) and future returns. `wotan_ml_finance_deeplob_norm_fit` gives the mean and standard deviation of each channel and level on the training windows, and `_norm_apply` standardises any windows in place with them.
- **Training:** `wotan_ml_finance_deeplob_forward` gives the logits as a node of the graph. Register the parameters with `wotan_ml_finance_deeplob_add_to_adam`. `wotan_ml_finance_deeplob_train` and `_eval` switch dropout on and off.
- **Inception block:** `wotan_ml_finance_inception_block_forward` runs the model's inception block (`wotan_ml_finance_deeplob_get_inception`) on its own.

**N-BEATS and PatchTST** forecast windows of a series. `wotan_ml_finance_forecast_windows` cuts a series into input windows and the values after them.
- **Graph or values:** `_forward` gives the forecasts as a node of the graph, `_predict` as values without a graph.
- **Training:** `_parameters` lists the trainable tensors to register with an Adam optimizer. `_train_step(model, x, y, adam, &loss)` takes one step on the mean squared error; its graph lives in the model's own scope.
- **PatchTST channels:** each row of `x` is one channel of one sample, and an array of channel indices picks each row's RevIN parameters (NULL: channel 0 for all). `wotan_ml_finance_patchtst_loss` gives the mean squared error as a node.

**PPO** learns a trading policy through an agent and an environment.
- **Environments:** `wotan_ml_finance_trading_env_new` makes the one-asset environment (actions 0 hold, 1 buy, 2 sell). `wotan_ml_finance_new_multi_asset_env` makes the multi-asset one, whose actions are target weights. `_reset` and `_step` write each observation into an array of `obs_dim` values, and `_step` also returns the reward and whether the episode ended. Both environments keep copies of their prices, volumes, indicators and actions.
- **Acting:** `wotan_ml_finance_ppo_agent_select_action` samples an action from the agent's policy and returns its log probability and the critic's value. Store the transition in the agent's buffer (`wotan_ml_finance_ppoagent_get_buffer`) with `wotan_ml_finance_rollout_buffer_add`, which copies the state.
- **Updating:** `wotan_ml_finance_ppo_agent_update` runs the clipped PPO update on the buffer and clears it. When a rollout stops inside an episode, pass the critic's value of the next state (`wotan_ml_finance_ppo_agent_value`) as `last_value`.
- **Parts:** `wotan_ml_finance_compute_gae`, `wotan_ml_finance_ppo_minibatch_loss` (inside a graph scope) and the categorical draws are available on their own.

The random draws come from the generator of `wotan_set_seed`: dropout, PPO's actions and the update's shuffles. A seeded program repeats.

The example trains N-BEATS on a seasonal series with a trend, then runs five episodes of a PPO agent. Five episodes are only enough to show the loop: the agent does not learn to trade in that time.

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

int main(void) {
    wotan_set_seed(7);

    /* N-BEATS: windows of 12 values forecast the next 3 of a seasonal series */
    double series[200];
    for (int i = 0; i < 200; i++) series[i] = 10 + sin(i * 3.14159265358979 / 6) + 0.01 * i;
    wotan_matrix_f64 *X, *Y;
    wotan_ml_finance_forecast_windows(series, 200, 12, 3, &X, &Y);
    int64_t n, in, h;
    const double *xv = wotan_matrix_f64_data(X, &n, &in);
    const double *yv = wotan_matrix_f64_data(Y, &n, &h);
    wotan_tensor *x, *y;
    wotan_tensor_new(xv, n * in, n, in, 0, &x);
    wotan_tensor_new(yv, n * h, n, h, 0, &y);

    wotan_ml_finance_nbeats *model;
    /* generic: 2 blocks of 2 layers of 32 units; relative inputs */
    wotan_ml_finance_nbeats_new(12, 3, 0, 2, 2, 32, 0, 0, 0, 1, &model);
    wotan_tensor_list *params;
    wotan_ml_finance_nbeats_parameters(model, &params);
    wotan_nn_adam *adam;
    wotan_nn_adam_new(0.005, 0.9, 0.999, 1e-8, 0, &adam);
    for (int64_t i = 0; i < wotan_tensor_list_count(params); i++)
        wotan_nn_adam_add_param(adam, wotan_tensor_list_get(params, i), 0);
    for (int step = 0; step <= 300; step++) {
        double loss;
        wotan_ml_finance_nbeats_train_step(model, x, y, adam, &loss);
        if (step % 100 == 0) printf("step %3d  mse %.2e\n", step, loss);
    }
    wotan_array_f64 *pred;
    wotan_ml_finance_nbeats_predict(model, x, &pred);
    const double *p = wotan_array_f64_data(pred, NULL);
    int64_t last = n - 1;
    printf("last window: forecast %.3f %.3f %.3f, actual %.3f %.3f %.3f\n",
           p[last * 3], p[last * 3 + 1], p[last * 3 + 2], yv[last * 3], yv[last * 3 + 1], yv[last * 3 + 2]);
    wotan_array_f64_free(pred);
    wotan_tensor_list_free(params); /* the list only: the model owns its tensors */
    wotan_nn_adam_free(adam);
    wotan_ml_finance_nbeats_free(model);
    wotan_tensor_free(x);
    wotan_tensor_free(y);
    wotan_matrix_f64_free(X);
    wotan_matrix_f64_free(Y);

    /* PPO: an agent trades one asset in the trading environment */
    double prices[120], volumes[120];
    for (int i = 0; i < 120; i++) {
        prices[i] = 100 + 8 * sin(i * 0.15) + 0.05 * i;
        volumes[i] = 1000 + 100 * (i % 5);
    }
    wotan_ml_finance_trading_env *env;
    wotan_ml_finance_trading_env_new(prices, 120, volumes, 120, NULL, 0, 0, 10, 0.001, 10, &env);
    int64_t obs_dim = wotan_ml_finance_trading_env_get_obs_dim(env); /* 10 days x (price, volume) */
    wotan_ml_finance_ppoagent *agent;
    wotan_ml_finance_new_ppo_agent(obs_dim, 3, 32, 0.99, 0.95, 0.2, 0.5, 0.01, 1e-3, &agent);
    wotan_ml_finance_rolloutbuffer *buffer = wotan_ml_finance_ppoagent_get_buffer(agent);
    double obs[20];
    for (int episode = 0; episode < 5; episode++) {
        wotan_ml_finance_trading_env_reset(env, obs, obs_dim);
        double total = 0;
        int32_t done = 0;
        while (!done) {
            wotan_tensor *state;
            wotan_tensor_new(obs, obs_dim, 1, obs_dim, 0, &state);
            int64_t action;
            double log_prob, value, reward;
            wotan_ml_finance_ppo_agent_select_action(agent, state, &action, &log_prob, &value);
            wotan_ml_finance_trading_env_step(env, action, obs, obs_dim, &reward, &done);
            wotan_ml_finance_rollout_buffer_add(buffer, state, action, log_prob, reward, value, done);
            wotan_tensor_free(state); /* the buffer keeps a copy */
            total += reward;
        }
        wotan_ml_finance_ppo_update_stats stats;
        wotan_ml_finance_ppo_agent_update(agent, 4, 32, 0, 0, &stats); /* the episode ended: no bootstrap */
        printf("episode %d  reward %8.4f  cash %.2f  policy loss %8.4f  entropy %.4f\n", episode, total,
               wotan_ml_finance_trading_env_get_cash(env), stats.policy_loss, stats.entropy);
    }
    wotan_ml_finance_ppoagent_free(agent);
    wotan_ml_finance_trading_env_free(env);
    return 0;
}
```

```
step   0  mse 7.76e-01
step 100  mse 2.69e-06
step 200  mse 1.07e-10
step 300  mse 2.96e-15
last window: forecast 12.470 11.980 11.490, actual 12.470 11.980 11.490
episode 0  reward  -0.2760  cash 99924.21  policy loss  -0.0027  entropy 1.0927
episode 1  reward  -0.2186  cash 100030.13  policy loss  -0.0037  entropy 1.0916
episode 2  reward  -0.2620  cash 99894.51  policy loss  -0.0032  entropy 1.0892
episode 3  reward  -0.3085  cash 99845.24  policy loss  -0.0020  entropy 1.0863
episode 4  reward  -0.2653  cash 99888.12  policy loss   0.0001  entropy 1.0832
```

**Deep hedging** learns a hedging strategy from simulated paths.
- **Paths:** a tensor of logical shape `[paths, dates, features, 1]` holds the state at each date. The hedging instruments' prices come first, one column per instrument (`num_assets`), and the payoffs are one value per path.
- **Training:** register the network with `wotan_ml_finance_deep_hedger_add_to_adam`. `wotan_ml_finance_deep_hedger_train_step(h, paths, payoffs, adam, &loss)` takes one step on the risk of the hedged P&L: its variance, or its CVaR at the configured `cvar_alpha` in (0, 1].
- **Results:** `wotan_ml_finance_deep_hedging_evaluate` gives every path's hedged P&L and final spot, ready for `wotan_ml_finance_deep_hedging_plot_pnl_vs_spot`. `wotan_ml_finance_compute_hedging_loss` gives the risk of any P&L tensor as a node of the graph.

**The neural SDF** prices assets with a stochastic discount factor m_t = network(z_t)² + ε of states z.
- **Training:** register the network with `wotan_ml_finance_neural_sdf_add_to_adam`. `wotan_ml_finance_neural_sdf_train_step(m, z, r, adam, &loss)` takes one step on states `[T, input_size]` and returns `[T, num_assets]`.
- **Results:** `_series` gives the m_t, `_evaluate` the pricing error of each asset. `_values` and `_loss` give the same as nodes of the graph.

**The conditional autoencoder** trains on a panel of `wotan_ml_finance_ca_panel_new`. Register its parameters with `wotan_ml_finance_ca_add_to_adam` and call `wotan_ml_finance_ca_train_step`, or let `wotan_ml_finance_ca_fit` run the whole loop. `wotan_ml_finance_ca_fitted` gives the fitted returns as a node.

**TimeGAN** trains through its generated steps (`wotan_ml_finance_timegan_train_joint_step` and the phases before it). For a loop of your own:
- `wotan_ml_finance_timegan_generator_loss` and `_discriminator_loss` take real sequences `[batch, T, feature_dim, 1]` and noise `[batch, T, latent_dim, 1]`.
- `_supervised_loss` and `_moment_loss` give the two parts on their own.
- `wotan_ml_finance_timegan_parameters` lists the tensors of one of the five networks.
- `wotan_ml_finance_timegan_scaler_fit`, `_scale` and `_unscale` map data to [0, 1] per feature and back.

**The summary of a backtest** needs no model: `wotan_ml_finance_vrpbacktestresult_new(daily_pnl, n, equity_curve, n, positions, n, &result)` computes the total P&L, Sharpe ratio, maximum drawdown, win rate and number of trades of daily series. Pass `NULL, 0` for the equity curve to use the running sum of the P&L. Read the numbers with the `wotan_ml_finance_vrpbacktestresult_get_...` functions.

`wotan_ml_finance_sharpe_loss` and `wotan_ml_finance_cross_sectional_rank_ic` score portfolio returns and cross-sectional predictions.

Losses that build constant tensors of their own must be called inside a graph scope (`wotan_tensor_scope_begin`). These are the hedging loss, the SDF loss, the four TimeGAN losses and the PPO minibatch loss. Outside a scope these functions fail with `WOTAN_STATUS_INVALID_ARGUMENT`, because nothing would free those tensors.

The example hedges an at-the-money call on paths of geometric Brownian motion, rebalanced ten times over three months. The paths come from the C library's `rand()`, so the numbers differ between platforms.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

#define B 512 /* paths */
#define S 11  /* dates: 10 rebalancing steps over three months */
#define F 2   /* state: spot (the hedging instrument's price first), time */

static double normal(void) { /* Box-Muller on rand() */
    double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

static double sd(const double *x, int64_t n) {
    double m = 0, s = 0;
    for (int64_t i = 0; i < n; i++) m += x[i] / n;
    for (int64_t i = 0; i < n; i++) s += (x[i] - m) * (x[i] - m) / (n - 1);
    return sqrt(s);
}

int main(void) {
    wotan_set_seed(3);
    srand(3);

    /* geometric Brownian motion from 1.0, volatility 20%, and an at-the-money call */
    static double paths[B * S * F], payoffs[B];
    double dt = 0.25 / (S - 1);
    for (int b = 0; b < B; b++) {
        double spot = 1.0;
        for (int k = 0; k < S; k++) {
            if (k > 0) spot *= exp(-0.02 * dt + 0.2 * sqrt(dt) * normal());
            paths[(b * S + k) * F] = spot;
            paths[(b * S + k) * F + 1] = (double)k / (S - 1);
        }
        payoffs[b] = spot > 1.0 ? spot - 1.0 : 0.0;
    }
    wotan_tensor *x, *y;
    wotan_tensor_new_4d(paths, B * S * F, B, S, F, 1, 0, &x);
    wotan_tensor_new(payoffs, B, B, 1, 0, &y);

    /* a hedger minimising the variance of the hedged P&L, without costs */
    wotan_ml_finance_deephedger *h;
    wotan_nn_adam *adam;
    wotan_ml_finance_deep_hedger_new(F, 16, 2, WOTAN_ML_FINANCE_RISKMEASURE_VARIANCE, 0, 0, 1, &h);
    wotan_nn_adam_new(0.01, 0.9, 0.999, 1e-8, 0, &adam);
    wotan_ml_finance_deep_hedger_add_to_adam(h, adam);
    for (int step = 0; step <= 400; step++) {
        double loss;
        if (wotan_ml_finance_deep_hedger_train_step(h, x, y, adam, &loss) != WOTAN_STATUS_OK) {
            printf("error: %s\n", wotan_last_error());
            return 1;
        }
        if (step % 100 == 0) printf("step %3d  variance of the P&L %.3e\n", step, loss);
    }

    /* the hedged P&L of every path against the payoff alone */
    wotan_array_f64 *pnl, *spot;
    wotan_ml_finance_deep_hedging_evaluate(h, x, y, &pnl, &spot);
    int64_t n;
    const double *p = wotan_array_f64_data(pnl, &n);
    printf("sd of the payoff %.4f, of the hedged P&L %.4f\n", sd(payoffs, B), sd(p, n));

    wotan_array_f64_free(pnl);
    wotan_array_f64_free(spot);
    wotan_nn_adam_free(adam);
    wotan_ml_finance_deephedger_free(h);
    wotan_tensor_free(x);
    wotan_tensor_free(y);
    return 0;
}
```

```
step   0  variance of the P&L 4.227e-03
step 100  variance of the P&L 6.590e-04
step 200  variance of the P&L 3.003e-04
step 300  variance of the P&L 1.765e-04
step 400  variance of the P&L 1.756e-04
sd of the payoff 0.0605, of the hedged P&L 0.0133
```

The hedge removes most of the payoff's risk. What is left comes mostly from rebalancing only ten times.

**The other models** follow the same pattern: a forward pass gives a node of the graph, and `_add_to_adam` or `_parameters` hands the weights to an optimizer.
- **CQL:** `wotan_ml_finance_cql_network_forward` gives the Q-values of states `[batch, state_dim]`. `wotan_ml_finance_cql_loss` gives the conservative Q-learning loss of the taken actions against a target network's Q-values. `wotan_ml_finance_generate_trading_dataset`, `_cql_trading_dataset` and `_cql_trading_state` build the offline data of the trading example.
- **Deep BSDE:** `wotan_ml_finance_deep_bsde_bs_loss` simulates Black-Scholes paths and gives the loss of a call on the maximum of the assets. The price estimate is `wotan_ml_finance_deep_bsde_y0`. `_bs_forward` gives the terminal Y and prices.
- **Deep Heston calibration:** `wotan_ml_finance_generate_heston_calibration_dataset` draws Heston models with their implied-volatility grids. `wotan_ml_finance_deep_heston_calibrator_forward` maps grids `[batch, 20]` to scaled parameters, and `wotan_ml_finance_deep_heston_calibrate` turns one grid into parameters.
- **Volatility forecasters:**
  - the feed-forward one takes flattened windows `[batch, flat_input]`;
  - the recurrent one (`wotan_ml_finance_lstm_volatility_forecaster_new`, with an LSTM, GRU, Mamba or TCN layer) takes windows `[batch, seq_len, input_size, 1]`;
  - the ensemble mixes the recurrent one (`wotan_ml_finance_ensemblevolatilityforecaster_get_lstm`) with GARCH. Set its weight with `_set_ensemble_weight`, for example to the result of `wotan_ml_finance_compute_optimal_weight`.
- **Probabilistic forecaster:** `wotan_ml_finance_prob_forecaster_new` makes a Gaussian, Student-t or quantile forecaster over `horizon` steps. `_forward` gives its outputs (the ones that do not apply come back NULL) and `_loss` the negative log-likelihood or pinball loss.
- **Sentiment analyzer:** `wotan_ml_finance_analyze_text` gives the logits of token ids, and `wotan_ml_finance_sentiment_probabilities` and `_predict` read one row of them by class. `wotan_ml_finance_sentiment_analyzer_get_bert` lends the BERT model inside, so the `wotan_nn_bert_` functions fine-tune, freeze and save it. Do not free it on its own.

The sequence models (the recurrent volatility forecasters and the probabilistic forecaster) need their windows stored as one row, which is how `wotan_tensor_new_4d` stores them. With Mamba, batch × steps must be at least 2. `wotan_ml_finance_cql_loss` and the deep BSDE's functions must be called inside a graph scope.

The example trains the deep Heston calibrator on 2,000 random models and calibrates a surface it has not seen.

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    wotan_set_seed(11);

    /* 2000 random Heston models: their implied-vol grids and scaled parameters */
    wotan_tensor *x, *y;
    wotan_ml_finance_generate_heston_calibration_dataset(2000, &x, &y);

    /* a network from the 20 implied vols to the 5 parameters, trained on the MSE */
    wotan_ml_finance_deephestoncalibrator *net;
    wotan_nn_adam *adam;
    wotan_ml_finance_deep_heston_calibrator_new(64, &net);
    wotan_nn_adam_new(1e-3, 0.9, 0.999, 1e-8, 0, &adam);
    wotan_ml_finance_deep_heston_calibrator_add_to_adam(net, adam);
    wotan_tensor_scope *scope = wotan_tensor_scope_new();
    for (int epoch = 0; epoch <= 2000; epoch++) {
        wotan_tensor *pred, *loss;
        wotan_tensor_scope_begin(scope, 0);
        wotan_ml_finance_deep_heston_calibrator_forward(net, x, &pred);
        wotan_tensor_mse_loss(pred, y, &loss);
        wotan_nn_adam_zero_grad(adam);
        wotan_tensor_backward(loss);
        wotan_nn_adam_step(adam);
        double mse;
        wotan_tensor_item(loss, &mse);
        if (epoch % 500 == 0) printf("epoch %4d  mse %.2e\n", epoch, mse);
        wotan_tensor_scope_end(scope);
    }

    /* calibrate a surface the network has not seen */
    double ivs[20];
    int32_t priced;
    wotan_ml_finance_deep_heston_surface(0.04, 1.5, 0.05, 0.5, -0.6, ivs, 20, &priced);
    wotan_ml_finance_finance_heston_params p;
    wotan_ml_finance_deep_heston_calibrate(net, ivs, 20, &p);
    printf("        v0     kappa  theta  sigma  rho\n");
    printf("true    %.4f %.3f  %.4f %.3f  %.3f\n", 0.04, 1.5, 0.05, 0.5, -0.6);
    printf("network %.4f %.3f  %.4f %.3f  %.3f\n", p.v0, p.kappa, p.theta, p.sigma, p.rho);

    wotan_tensor_scope_free(scope);
    wotan_nn_adam_free(adam);
    wotan_ml_finance_deephestoncalibrator_free(net);
    wotan_tensor_free(x);
    wotan_tensor_free(y);
    return 0;
}
```

```
epoch    0  mse 5.43e-01
epoch  500  mse 1.20e-02
epoch 1000  mse 5.52e-03
epoch 1500  mse 3.57e-03
epoch 2000  mse 2.72e-03
        v0     kappa  theta  sigma  rho
true    0.0400 1.500  0.0500 0.500  -0.600
network 0.0404 1.705  0.0513 0.522  -0.622
```

Four of the five parameters land within 6%. Kappa, the speed of mean reversion, is the hardest to read from a surface of four expiries.

### Feature importance and the orchestrator from C

The feature importances of López de Prado score a classifier out of sample.
- **The classifier** is a `wotan_ml_finance_importance_model`. `wotan_ml_finance_rf_importance_model` and `wotan_ml_finance_dt_importance_model` make a random forest or a decision tree with the settings of `wotan_ml_rf_fit` and `wotan_ml_dt_fit`, with a Gini or entropy criterion. `wotan_ml_finance_importance_model_new` takes your own classifier as three callbacks (section 9):
  - `fit` gets the training rows, their labels and the sample weights (NULL when there are none), and returns your model, or NULL on failure;
  - `predict_proba` writes the probability of every class for the test rows. Wotan passes the classes: the sorted labels of the whole sample, so a class the training rows lacked gets 0. It returns 0 on failure;
  - `free_fn` frees a model (it may be NULL).

  A callback that fails makes the call return `WOTAN_STATUS_FAILED`.
- **The splits** come from a `wotan_ml_cv_splitter`. Its kind is KFold, stratified KFold, time series, purged KFold (labels that span several days, with an embargo after each test block) or combinatorial purged. Settings that would leave a training split empty are refused, and so is a combinatorial splitter of more than 4096 splits.
- **MDA** (`wotan_ml_finance_mda_importance`) permutes each feature, or each group of features, in the test rows and measures the drop of the score: negative log loss or accuracy. A nonzero `seed` fixes the permutations; with 0 they come from the generator of `wotan_set_seed`.
- **SFI** (`wotan_ml_finance_sfi_importance`) fits the classifier on each feature alone.
- **MDI** (`wotan_ml_finance_mdi_importance`) reads the impurity decreases of a forest fitted with `wotan_ml_rf_fit`.

Each gives a `wotan_ml_finance_importanceresult` with a mean and a standard error per feature or group.

In the example, the label follows feature 0, feature 1 is a noisy copy of it, and features 2 and 3 are noise. The forest is scored on purged 5-fold CV.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

#define N 400
#define F 4

static void print_result(const char *name, wotan_ml_finance_importanceresult *r) {
    int64_t n;
    const double *mean = wotan_ml_finance_importanceresult_get_mean(r, &n);
    const double *se = wotan_ml_finance_importanceresult_get_std_err(r, &n);
    printf("%-4s", name);
    for (int64_t j = 0; j < n; j++) printf("  %7.3f (%.3f)", mean[j], se[j]);
    printf("\n");
}

int main(void) {
    wotan_set_seed(5);
    srand(5);

    /* the label follows feature 0; feature 1 copies it with noise; 2 and 3 are noise */
    static double X[N * F], y[N];
    for (int i = 0; i < N; i++) {
        double signal = rand() / (double)RAND_MAX - 0.5;
        X[i * F + 0] = signal;
        X[i * F + 1] = signal + 0.2 * (rand() / (double)RAND_MAX - 0.5);
        X[i * F + 2] = rand() / (double)RAND_MAX - 0.5;
        X[i * F + 3] = rand() / (double)RAND_MAX - 0.5;
        double noise = 0.3 * (rand() / (double)RAND_MAX - 0.5);
        y[i] = signal + noise > 0 ? 1 : 0;
    }

    /* a random forest of 50 trees, scored out of sample on purged 5-fold CV
       (each label spans 3 days, 2 days of embargo) */
    wotan_ml_finance_importance_model *rf;
    wotan_ml_finance_rf_importance_model(50, 1, 2, 5, 1, 0, WOTAN_ML_TREECRITERION_GINI, WOTAN_ML_CLASSWEIGHT_NONE, &rf);
    wotan_ml_cv_splitter cv = {0};
    cv.kind = WOTAN_ML_CV_KIND_PURGED_KFOLD;
    cv.n_splits = 5;
    cv.label_horizon = 3;
    cv.embargo = 2;

    printf("          feature 0        feature 1        feature 2        feature 3\n");
    wotan_ml_finance_importanceresult *mda, *sfi;
    double oos;
    wotan_ml_finance_mda_importance(rf, X, N, F, y, N, &cv, NULL, 0, WOTAN_ML_FINANCE_IMPORTANCESCORING_NEG_LOG_LOSS, NULL, NULL, 0, 1, &mda, &oos);
    print_result("MDA", mda);
    wotan_ml_finance_sfi_importance(rf, X, N, F, y, N, &cv, NULL, 0, WOTAN_ML_FINANCE_IMPORTANCESCORING_NEG_LOG_LOSS, &sfi);
    print_result("SFI", sfi);
    printf("out-of-sample score of the full model: %.3f\n", oos);

    /* MDA again with features 0 and 1 as one group */
    int64_t g0[] = {0, 1}, g1[] = {2}, g2[] = {3};
    const int64_t *groups[] = {g0, g1, g2};
    int64_t lens[] = {2, 1, 1};
    wotan_ml_finance_importanceresult *grouped;
    wotan_ml_finance_mda_importance(rf, X, N, F, y, N, &cv, NULL, 0, WOTAN_ML_FINANCE_IMPORTANCESCORING_NEG_LOG_LOSS, groups, lens, 3, 1, &grouped, &oos);
    printf("          features 0+1     feature 2        feature 3\n");
    print_result("MDA", grouped);

    wotan_ml_finance_importanceresult_free(mda);
    wotan_ml_finance_importanceresult_free(sfi);
    wotan_ml_finance_importanceresult_free(grouped);
    wotan_ml_finance_importance_model_free(rf);
    return 0;
}
```

```
          feature 0        feature 1        feature 2        feature 3
MDA     0.611 (0.046)    0.504 (0.056)   -0.012 (0.018)   -0.030 (0.061)
SFI    -0.336 (0.169)   -0.462 (0.172)   -0.778 (0.093)   -0.727 (0.024)
out-of-sample score of the full model: -0.197
          features 0+1     feature 2        feature 3
MDA     0.810 (0.023)   -0.015 (0.013)   -0.017 (0.056)
```

MDA and SFI both rank the two informative features above the noise. Permuting features 0 and 1 together costs more than permuting either alone, because the forest can fall back on the other copy when only one is permuted.

**The orchestrator** runs one trading day with `wotan_ml_finance_orchestrator_step`. It takes the current regime and its annualised mean and volatility, a volatility forecast with its interval, the VRP signal, HRP weights and prices. The last asset is the bond.
- **Decision:** the action and exposure go into a `wotan_ml_finance_orchestrator_decision`. The target weights, trades and Avellaneda-Stoikov bid and ask quotes go into your arrays of `n_assets` values; pass NULL for any you don't need.
- **State:** the `wotan_ml_finance_orchestratorstate` from `wotan_ml_finance_orchestrator_init` keeps the same values, and `wotan_ml_finance_orchestratorstate_get_regime_history` returns its regimes so far. `wotan_ml_finance_orchestrator_mark_to_market` books the day's returns.

**Asset graphs** connect assets by the correlation of their features.
- **The graph:** `wotan_ml_finance_compute_correlation_adjacency` builds it from features of logical shape `[batch, assets, time_steps, 1]`: the non-negative correlations, with each row scaled to sum to 1. It can serve as the adjacency of `wotan_nn_sequential_add_gat`.
- **Cross-validation:** `wotan_ml_finance_gat_cross_val_score` cross-validates a graph-attention forecaster on windows `[windows, assets, time_steps, 1]` in time order, with targets `[windows, assets, 1, 1]`. It needs at least two assets.
  - In each block fold, the training windows within `embargo` of the validation block are purged (-1: `time_steps`), and the graph comes from the training windows.
  - The model trains with early stopping, and the results go into your array of `n_splits` `wotan_ml_finance_gat_fold_result`: the validation block's mean rank IC, its best loss and the epochs trained.
  - A fold whose training windows were all purged gives NaN.

### Charts of your own from C

The `wotan_plot_..._png` functions write finished charts to a file. For any other chart, draw on an image with the functions those charts are made of; the [plot guide](plot_guide.md), section 10, explains the steps:

- **Axes:** `wotan_plot_axes_setup` lays out the plot box, ticks and labels for an image from a config and the range of the data. The axes copy the config's texts and do not keep the image: every drawing call takes an image of the size they were laid out for, so one layout can serve many frames.
- **Data to pixels:** `wotan_plot_axes_px` and `_py` for one value, `wotan_plot_axes_to_pixels` for arrays (in place if you like).
- **Shapes:** collect lines, polylines and discs of one colour in a coverage buffer (`wotan_plot_coverage_new`, `_cov_segment`, `_cov_polyline`, `_cov_disc`), then draw them with `wotan_plot_cov_flush`. The buffer covers the plot box of the axes, or a whole image when `ax` is NULL. `wotan_plot_fill_rect_clipped` draws bars.
- **Text:** `wotan_plot_draw_string` anchors a UTF-8 text at a point; `wotan_plot_text_width` and `wotan_plot_font_get` measure it.
- **Result:** `wotan_plot_image_save_png` writes a file, `wotan_plot_image_encode_png` gives the same bytes in memory, and `wotan_plot_image_get_pixels` the raw RGBA pixels.

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

#define N 60

int main(void) {
    double day[N], price[N], volume[N], px[N], py[N];
    for (int i = 0; i < N; i++) {
        day[i] = i;
        price[i] = 50 + 0.1 * i + 4 * sin(i / 6.0) + sin(i * 1.9);
        volume[i] = 40 + 25 * fabs(sin(i * 0.7));
    }

    /* the config: zero fields are the defaults, filled in by config_resolve */
    wotan_plot_plotconfig cfg;
    wotan_plot_plotconfig_init(&cfg);
    cfg.width = 700;
    cfg.height = 420;
    cfg.title = "Price and volume";
    cfg.x_label = "day";
    cfg.show_grid = 1;
    wotan_plot_config_resolve(&cfg, &cfg);

    /* an image, and axes laid out for it: 0 to 60 in y, from zero */
    wotan_plot_image *img;
    wotan_plot_image_new(cfg.width, cfg.height, &img);
    wotan_plot_image_clear(img, 255, 255, 255, 255);
    wotan_plot_axes_options opts;
    wotan_plot_axes_options_init(&opts);
    opts.y_from_zero = 1;
    wotan_plot_axes *ax;
    if (wotan_plot_axes_setup(img, &cfg, 0, N - 1, 0, 60, &opts, &ax) != WOTAN_STATUS_OK) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    wotan_plot_axes_draw_grid(ax, img);

    /* volume bars in the lower fifth, in translucent blue */
    double zero = wotan_plot_axes_py(ax, 0);
    for (int i = 0; i < N; i++) {
        double x = wotan_plot_axes_px(ax, day[i]);
        wotan_plot_fill_rect_clipped(ax, img, x - 3, wotan_plot_axes_py(ax, volume[i] / 65 * 12), x + 3, zero,
                                     31, 119, 180, 90);
    }

    /* the price: a line 2 pixels wide through a coverage buffer, in red */
    wotan_plot_coverage *cv;
    wotan_plot_coverage_new(ax, 0, 0, &cv);
    wotan_plot_axes_to_pixels(ax, day, price, N, px, py);
    wotan_plot_cov_polyline(cv, px, py, N, 1.0, WOTAN_PLOT_LINESTYLE_SOLID);
    wotan_plot_cov_flush(img, cv, 214, 39, 40, 255);

    /* the frame with ticks and texts, a legend, and a note at the last day */
    wotan_plot_axes_draw_frame(ax, img);
    wotan_plot_legend_entry entries[] = {{"price", {214, 39, 40, 255}, WOTAN_PLOT_LINESTYLE_SOLID, 0},
                                         {"volume", {31, 119, 180, 255}, WOTAN_PLOT_LINESTYLE_SOLID, 1}};
    const double *xs[] = {day}, *ys[] = {price};
    int64_t lens[] = {N};
    wotan_plot_axes_draw_legend(ax, img, entries, 2, xs, ys, lens, 1);
    char note[32];
    snprintf(note, sizeof note, "%.1f", price[N - 1]);
    wotan_plot_draw_string(img, 13, 1, px[N - 1], py[N - 1] + 5, note, 214, 39, 40, 255, WOTAN_PLOT_H_ALIGN_RIGHT,
                           WOTAN_PLOT_V_ALIGN_TOP, NULL);

    /* the PNG file's bytes, for a web response or a window */
    wotan_array_u8 *png;
    int64_t n;
    wotan_plot_image_encode_png(img, &png);
    const uint8_t *bytes = wotan_array_u8_data(png, &n);
    FILE *f = fopen("price.png", "wb");
    fwrite(bytes, 1, n, f);
    fclose(f);

    wotan_plot_axes_layout l;
    wotan_plot_axes_get_layout(ax, &l);
    printf("plot box: %lld..%lld x %lld..%lld of %lld x %lld pixels\n", (long long)l.left, (long long)l.right,
           (long long)l.top, (long long)l.bottom, (long long)l.width, (long long)l.height);
    printf("y ticks:");
    int64_t ticks;
    char label[32];
    wotan_plot_axes_get_yticks(ax, &ticks);
    for (int64_t i = 0; i < ticks; i++) {
        wotan_plot_axes_get_ylabels(ax, i, label, sizeof label);
        printf(" %s", label);
    }
    printf("\nPNG: %lld bytes, starts with %c%c%c\n", (long long)n, bytes[1], bytes[2], bytes[3]);

    wotan_array_u8_free(png);
    wotan_plot_coverage_free(cv);
    wotan_plot_axes_free(ax);
    wotan_plot_image_free(img);
    return 0;
}
```

```
plot box: 60..680 x 31..370 of 700 x 420 pixels
y ticks: 0 10 20 30 40 50 60
PNG: 18242 bytes, starts with PNG
```

The picture looks like the price and volume chart of the plot guide. The bars are translucent, so the grid shows through; the line is drawn in one flush, so its joints are not blended twice. The legend takes the data points to find the corner that hides the fewest.

## 5. Python

The `ctypes` module of the standard library loads the DLL. Declare each function's argument types once. NumPy arrays pass without copying when they are `float64` and contiguous:

```python
import ctypes as C
import numpy as np

lib = C.CDLL("./wotan.dll")
D, I32, I64, U64, P = C.c_double, C.c_int32, C.c_int64, C.c_uint64, C.c_void_p
DP = C.POINTER(D)
lib.wotan_last_error.restype = C.c_char_p

class MeanTest(C.Structure):
    _fields_ = [(n, D) for n in ("statistic", "p_value", "df", "estimate",
                                 "std_error", "ci_low", "ci_high")]

lib.wotan_stats_t_test_two_sample.argtypes = [DP, I64, DP, I64, D, I32, I32, D,
                                              C.POINTER(MeanTest)]

def ptr(a):
    return a.ctypes.data_as(DP)   # no copy: the array must be float64 and contiguous

a = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])
b = np.array([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
r = MeanTest()
if lib.wotan_stats_t_test_two_sample(ptr(a), len(a), ptr(b), len(b), 0.0, 0, 0, 0.95, C.byref(r)):
    raise RuntimeError(lib.wotan_last_error().decode())
print(f"t = {r.statistic:.4f}, p = {r.p_value:.4f}")
```

```
t = -1.8608, p = 0.0794
```

A `ctypes.Structure` must list the fields of the C struct in the same order and with the same types; the header shows them. Handles need no structure: declare them as `c_void_p`. `ctypes` releases the GIL while a Wotan function runs, so other Python threads keep running. An array an accessor returns becomes a NumPy view with `np.ctypeslib.as_array(pointer, shape=(n,))`; copy it if you need it after the handle is freed.

## 6. DataFrames

A `wotan_core_dataframe` holds named, typed columns of equal length. Build one with `wotan_core_dataframe_new` and the `wotan_core_dataframe_add_*` functions, or read one from a file (`wotan_importer_*`, below). Then pass it to any of the `*_from_df` functions, which name their columns as text. The `stats` guide describes what each one does with the columns: factors from text columns, interactions such as `"a*b"`, rows with missing values left out.

The British doctors again, from Python, with smoking as a text column. `glm_from_df` turns it into an indicator against its first level, as patsy does:

```python
import ctypes as C
import numpy as np

lib = C.CDLL("./wotan.dll")
D, I32, I64, P, DP = C.c_double, C.c_int32, C.c_int64, C.c_void_p, C.POINTER(C.c_double)
lib.wotan_last_error.restype = C.c_char_p
lib.wotan_core_dataframe_new.argtypes = [C.POINTER(P)]
lib.wotan_core_dataframe_add_f64.argtypes = [P, C.c_char_p, DP, I64]
lib.wotan_core_dataframe_add_string.argtypes = [P, C.c_char_p, C.POINTER(C.c_char_p), I64]
lib.wotan_core_dataframe_free.argtypes = [P]
lib.wotan_stats_glm_from_df.argtypes = [P, C.c_char_p, C.POINTER(C.c_char_p), I64, I32, P,
                                        C.c_char_p, C.c_char_p, C.POINTER(P)]
lib.wotan_stats_glm_result_get_params.argtypes = [P, C.POINTER(I64)]
lib.wotan_stats_glm_result_get_params.restype = DP
lib.wotan_stats_glm_result_get_names.argtypes = [P, I64, C.c_char_p, I64]
lib.wotan_stats_glm_result_get_names.restype = I64
lib.wotan_stats_glm_result_free.argtypes = [P]

def check(status):
    if status:
        raise RuntimeError(lib.wotan_last_error().decode())

def strings(values):
    return (C.c_char_p * len(values))(*[v.encode() for v in values])

# Doll and Hill's British doctors
age = np.array([40, 50, 60, 70, 80, 40, 50, 60, 70, 80], dtype=float)
smoking = ["no"] * 5 + ["yes"] * 5
pyears = np.array([18790, 10673, 5710, 2585, 1462, 52407, 43248, 28612, 12663, 5317.0])
deaths = np.array([2, 12, 28, 28, 31, 32, 104, 206, 186, 102.0])

df = P()
check(lib.wotan_core_dataframe_new(C.byref(df)))
for name, col in [("deaths", deaths), ("age10", (age - 60) / 10), ("logpy", np.log(pyears))]:
    col = np.ascontiguousarray(col)
    check(lib.wotan_core_dataframe_add_f64(df, name.encode(), col.ctypes.data_as(DP), len(col)))
check(lib.wotan_core_dataframe_add_string(df, b"smoking", strings(smoking), len(smoking)))

POISSON = 2   # WOTAN_STATS_FAMILY_POISSON in wotan.h
fit = P()
check(lib.wotan_stats_glm_from_df(df, b"deaths", strings(["smoking", "age10"]), 2, POISSON,
                                  None, None, b"logpy", C.byref(fit)))
k = I64()
b = np.ctypeslib.as_array(lib.wotan_stats_glm_result_get_params(fit, C.byref(k)), shape=(k.value,))
buf = C.create_string_buffer(64)
for j in range(k.value):
    lib.wotan_stats_glm_result_get_names(fit, j, buf, 64)
    print(f"{buf.value.decode():16s} {np.exp(b[j]):.3f}")
lib.wotan_stats_glm_result_free(fit)
lib.wotan_core_dataframe_free(df)
```

```
Intercept        0.004
smoking[T.yes]   1.501
age10            2.307
```

The `None` arguments are the options (defaults) and the column of binomial trials (none); `b"logpy"` names the offset column.

**The DataFrame functions:**

- **Adding columns.** `add_f64`, `add_i64`, `add_bool` (32-bit integers) and `add_string` (C strings, NULL = missing) copy the values, and the name too. A column whose length differs from the DataFrame's rows, or a name that is already there, is refused with `WOTAN_STATUS_INVALID_ARGUMENT`.
- **Reading back.**
  - `wotan_core_dataframe_rows` and `_cols` give the size.
  - `_column_name(h, j, buf, len)` and `_column_type(h, name)` describe a column; the type is `WOTAN_CORE_COLUMN_TYPE_INVALID` for an unknown name.
  - `_get_f64` copies a Float or Int column into your array, missing values as NaN. `_get_i64` copies an Int or Bool column, missing values as 0, and `_is_null(h, name, row)` tells them apart.
  - `_get_string(h, name, row, buf, len)` gives any cell as text, a missing value as "".
- **Reading files.** Each returns a new DataFrame; a file that cannot be read or parsed gives `WOTAN_STATUS_FAILED`, and the reason is also printed to stderr.
  - CSV: `wotan_importer_csv_load(path, &df)` (commas, types inferred), and `wotan_importer_csv_load_with(path, sep, types, types_len, null_tokens, null_tokens_len, &df)` with another separator (`';'`), one `wotan_core_column_type` per header field (NULL infers them; types that do not fit the header give `FAILED`) and the texts read as null (NULL: `"NA"`, `"null"`, `"None"` and the empty field). `wotan_importer_csv_load_from_string` reads CSV text in memory the same way.
  - Excel: `wotan_importer_xlsx_load(path, sheet, &df)` reads the sheet named `sheet`, or the first if `sheet` is NULL; `wotan_importer_xlsx_sheet_names(path, &list)` gives the names as a `wotan_string_list` (`wotan_string_list_count`, `_get(list, i, buf, len)`, `_free`).
  - JSON: `wotan_importer_json_load(path, null_tokens, n, &df)` (an array of objects) and `wotan_importer_jsonl_load` (one object per line).
  - HTML: `wotan_importer_html_load(path, index, id, &df)` reads the `<table>` whose id is `id`, or table number `index` if `id` is NULL; `wotan_importer_html_load_from_string(html, &df)` reads the first table of a text.
  - Parquet: `wotan_importer_parquet_load(path, &df)`, and `wotan_importer_parquet_load_columns(path, columns, n, &df)`, which reads only the named columns. `wotan_importer_parquet_info_read(path, &info)` reads only the footer: `wotan_importer_parquet_info_rows`, `_columns`, `_row_groups`, `_row_group_rows(info, g)`, and per column `_column_name`, `_column_type` (the type it gets in a DataFrame; `INVALID` if Wotan cannot load it), `_column_parquet_type` (as stored), `_column_nullable` and `_column_reason`, then `_created_by` and `_free`.
- **Writing files.** `wotan_exporter_csv_save(df, path)` and `_csv_save_with(df, path, sep)`; `wotan_exporter_csv_string(df, sep, buf, len)` gives the CSV text by the text convention. `wotan_exporter_xlsx_save`, `_json_save`, `_jsonl_save` and `_html_save(df, path)`. `wotan_exporter_parquet_save(df, path)` writes Snappy pages; `_parquet_save_with(df, path, compression, level, row_group_rows, dictionary)` chooses the codec (`WOTAN_EXPORTER_PARQUET_COMPRESSION_ZSTD` and the others), its level, the rows per row group (0: 1048576) and dictionary encoding of text columns. A file that cannot be written gives `WOTAN_STATUS_FAILED`. Each reader reads back what the matching writer wrote, with the same values and types (the [data I/O guide](data_io_guide.md) has the details of each format).
- **Freeing.** `wotan_core_dataframe_free`. Functions that return a DataFrame (`describe_from_df`, `crosstab`) return a new one for you to free.

### Rolling windows over a DataFrame

`wotan_analytics_rolling_apply_many` runs aggregations over a moving window of a column: a `wotan_analytics_rolling_window` names the DataFrame, the column, the window length, the fewest non-null values a row needs (`min_periods`) and whether the window is centred. Each `wotan_core_aggregator` gives the output column's name, the kind and, for `COV`, `CORR`, `EWM_COV` and `EWM_CORR`, the second column (`other`). The results match pandas' `rolling` and `ewm`:

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

int main(void) {
    /* ten days of a price and its traded volume (day 4's price is missing) */
    double price[]  = {100.0, 101.5, 100.8, NAN, 102.9, 104.1, 103.2, 105.0, 106.4, 105.7};
    int64_t volume[] = {120, 150, 90, 200, 170, 160, 110, 220, 210, 130};
    wotan_core_dataframe *df;
    wotan_core_dataframe_new(&df);
    wotan_core_dataframe_add_f64(df, "price", price, 10);
    wotan_core_dataframe_add_i64(df, "volume", volume, 10);

    /* a 3-day window over price that needs 2 values; four statistics at once */
    wotan_analytics_rolling_window win = {df, "price", 3, 2, 0};
    wotan_core_aggregator aggs[] = {
        {.name = "mean", .kind = WOTAN_CORE_AGGREGATION_KIND_MEAN},
        {.name = "max", .kind = WOTAN_CORE_AGGREGATION_KIND_MAX},
        {.name = "n", .kind = WOTAN_CORE_AGGREGATION_KIND_COUNT},
        {.name = "cov_vol", .kind = WOTAN_CORE_AGGREGATION_KIND_COV, .other = "volume"},
    };
    wotan_core_dataframe *out;
    if (wotan_analytics_rolling_apply_many(&win, aggs, 4, &out) != WOTAN_STATUS_OK) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    double mean[10], max[10], n[10], cov[10];
    wotan_core_dataframe_get_f64(out, "mean", mean, 10);
    wotan_core_dataframe_get_f64(out, "max", max, 10);
    wotan_core_dataframe_get_f64(out, "n", n, 10); /* Count of a Float column is Float */
    wotan_core_dataframe_get_f64(out, "cov_vol", cov, 10);

    /* the exponentially weighted mean (alpha 0.5, pandas' adjust = true) */
    wotan_array_f64 *ewm;
    wotan_analytics_ewm_mean_column(&win, 0.5, 1, 0, &ewm);
    const double *e = wotan_array_f64_data(ewm, NULL);

    printf("day   mean     max      n   cov_vol   ewm\n");
    for (int i = 0; i < 10; i++)
        printf("%2d  %7.3f  %7.3f  %.0f  %8.3f  %7.3f\n", i + 1, mean[i], max[i], n[i], cov[i], e[i]);

    wotan_array_f64_free(ewm);
    wotan_core_dataframe_free(out);
    wotan_core_dataframe_free(df);
    return 0;
}
```

```
day   mean     max      n   cov_vol   ewm
 1      nan      nan  nan       nan      nan
 2  100.750  101.500  2    22.500  101.000
 3  100.767  101.500  3    10.500  100.886
 4  101.150  101.500  2    21.000  100.886
 5  101.850  102.900  2    84.000  102.287
 6  103.500  104.100  2    -6.000  103.342
 7  103.400  104.100  3     2.500  103.266
 8  104.100  105.000  3    49.500  104.164
 9  104.867  106.400  3    84.000  105.302
10  105.700  106.400  3    -3.500  105.503
```

pandas gives the same numbers for `rolling(3, min_periods=2)` and `ewm(alpha=0.5)`, except that its EWM mean of day 1 is 100: the window's `min_periods` (2 here) also applies to the EWM functions.

- **The rules.** The window of row i is rows i − window + 1 to i, or, when centred, i − window/2 to i + (window − 1)/2; `wotan_analytics_rolling_bounds` gives them. Nulls and NaNs inside the window are skipped, and a row whose window holds fewer than max(min_periods, 1) values is null. The window may be longer than the DataFrame.
- **The result types.** Sum, Min, Max and Count of an Int column stay Int; Mean, Median and Quantile give Float; Count of a Float column is Float; Var, Cov and Corr use the sample estimator (n − 1). Bool columns count trues for Sum and give the fraction of trues for Mean. Date, time and String columns have Min, Max and Count, durations also Sum, Mean, Median and Quantile; kinds that mean nothing for a type give nulls.
- **One aggregation.** `wotan_analytics_rolling_apply(&win, &agg, &df)` returns a DataFrame with one column, named by `agg.name`. The names of several aggregations must differ.
- **EWM.** In an aggregator, the EWM kinds use pandas' `adjust=False`, with `alpha` in (0, 1] and `bias` for the biased variance. `wotan_analytics_ewm_mean_column`, `_ewm_var_column`, `_ewm_std_column`, `_ewm_cov_column(&win, other, ...)` and `_ewm_corr_column` take `adjust` and `ignore_na` and return the values as a `wotan_array_f64`, NaN where null. They ignore the window's length and centring.
- **Matrices and PCAs.** `wotan_analytics_rolling_cov_matrix`, `_rolling_corr_matrix` and `_ewm_cov_matrix` give long DataFrames (`row`, `col_i`, `col_j`, value). `wotan_analytics_extract_cov_matrix_row` reads the matrix of one row, as a `wotan_array_array_f64`. `wotan_analytics_rolling_pca` and `_ewm_pca` return a `wotan_analytics_pca_list` with one PCA per row (`wotan_analytics_pca_list_count`, and `_get(list, i)`, a borrowed `wotan_analytics_pcaresult` valid until `_pca_list_free`). A row with too few values has a PCA without eigenvalues.

## 7. Rust

Declare the functions in an `extern "C"` block and link against the import library:

```rust
use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
#[derive(Default)]
struct MeanTest { statistic: f64, p_value: f64, df: f64, estimate: f64, std_error: f64, ci_low: f64, ci_high: f64 }

#[link(name = "wotan", kind = "dylib")]
extern "C" {
    fn wotan_last_error() -> *const c_char;
    fn wotan_stats_normal_ppf(d_mu: f64, d_sigma: f64, p: f64, out_result: *mut f64) -> i32;
    fn wotan_stats_t_test_two_sample(x: *const f64, x_len: i64, y: *const f64, y_len: i64, mu: f64,
        equal_var: i32, alternative: i32, confidence: f64, out_res: *mut MeanTest) -> i32;
}

fn check(status: i32) -> Result<(), String> {
    if status == 0 { return Ok(()); }
    Err(unsafe { CStr::from_ptr(wotan_last_error()) }.to_string_lossy().into_owned())
}

fn main() -> Result<(), String> {
    let a = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];
    let b = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];
    let mut r = MeanTest::default();
    check(unsafe { wotan_stats_t_test_two_sample(a.as_ptr(), a.len() as i64, b.as_ptr(), b.len() as i64,
        0.0, 0, 0, 0.95, &mut r) })?;
    println!("t = {:.4}, p = {:.4}", r.statistic, r.p_value);
    let mut z = 0.0;
    check(unsafe { wotan_stats_normal_ppf(0.0, 1.0, 0.975, &mut z) })?;
    println!("z(0.975) = {:.6}", z);
    // one value: wotan rejects it, and check turns the status into an Err
    let e = check(unsafe { wotan_stats_t_test_two_sample(a.as_ptr(), 1, b.as_ptr(), b.len() as i64,
        0.0, 0, 0, 0.95, &mut r) });
    println!("{:?}", e);
    Ok(())
}
```

```
rustc -O --edition 2021 main.rs -L <folder of wotan.lib>
```

```
t = -1.8608, p = 0.0794
z(0.975) = 1.959964
Err("wotan_stats_t_test_two_sample: the input is not valid for stats.t_test_two_sample")
```

In a Cargo project, a `build.rs` with `println!("cargo:rustc-link-search=<folder>")` does the same as `-L`. The `bindgen` tool can generate the `extern` block and the `#[repr(C)]` structs from `wotan.h`. A handle fits a struct holding the raw pointer, with `Drop` calling its `_free`.

## 8. Java

Java 22 and later have the Foreign Function & Memory API as standard; Java 21 has it as a preview (compile and run with `--enable-preview`). A downcall handle describes a function's C signature:

```java
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import static java.lang.foreign.ValueLayout.*;

public class TTest {
    public static void main(String[] args) throws Throwable {
        Linker linker = Linker.nativeLinker();
        SymbolLookup wotan = SymbolLookup.libraryLookup(Path.of("wotan.dll"), Arena.global());
        MethodHandle tTest = linker.downcallHandle(
            wotan.find("wotan_stats_t_test_two_sample").orElseThrow(),
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG,
                JAVA_DOUBLE, JAVA_INT, JAVA_INT, JAVA_DOUBLE, ADDRESS));
        MethodHandle lastError = linker.downcallHandle(
            wotan.find("wotan_last_error").orElseThrow(), FunctionDescriptor.of(ADDRESS));

        double[] a = {0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0};
        double[] b = {1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4};
        try (Arena arena = Arena.ofConfined()) {
            // wotan_stats_mean_test_result: 7 doubles
            MemorySegment r = arena.allocate(7 * 8);
            int status = (int) tTest.invokeExact(arena.allocateArray(JAVA_DOUBLE, a), (long) a.length,
                arena.allocateArray(JAVA_DOUBLE, b), (long) b.length, 0.0, 0, 0, 0.95, r);
            if (status != 0) {
                MemorySegment msg = ((MemorySegment) lastError.invokeExact()).reinterpret(512);
                throw new RuntimeException(msg.getUtf8String(0));
            }
            System.out.printf(java.util.Locale.ROOT, "t = %.4f, df = %.2f, p = %.4f%n",
                r.getAtIndex(JAVA_DOUBLE, 0), r.getAtIndex(JAVA_DOUBLE, 2), r.getAtIndex(JAVA_DOUBLE, 1));
        }
    }
}
```

```
javac --release 21 --enable-preview TTest.java
java --enable-preview --enable-native-access=ALL-UNNAMED TTest
```

```
t = -1.8608, df = 17.78, p = 0.0794
```

Java 22 renamed two methods: `allocateArray` is `allocateFrom` and `getUtf8String` is `getString`. A pointer returned by Wotan (an error message, a handle, a borrowed array) arrives as a segment of length zero; `reinterpret` gives it a length. The `jextract` tool generates the handles and struct layouts from `wotan.h`.

## 9. Your own functions: callbacks

Optimizers, root finders, `stats.nls`, the samplers of `bayes` and the feature importances of `ml_finance` call a function you write. You pass a function pointer and a `void *` for your data, which Wotan hands back to every call unchanged. Each callback type is in the header, named after its Odin type (`wotan_optimize_valuegradfunc` for `optimize.ValueGradFunc`). In a callback:

- An array comes as a pointer and its length, as everywhere else: `x` and `x_len`.
- The first array is the point to evaluate, and you only read it (`const`). The arrays after it are for you to fill, such as `grad` or `out_residuals`.
- A callback whose Odin type also returns whether the value is defined, such as `wotan_optimize_newton_func`, gets `int32_t *out_ok`, set to 1. Set it to 0 to say the value is not defined at `x`.

Passing NULL as the function is refused with `WOTAN_STATUS_INVALID_ARGUMENT`. Minimising Rosenbrock's function with L-BFGS, in C:

```c
#include <stdio.h>
#include "wotan.h"

/* Rosenbrock's function with parameter a (passed as user data) and its gradient */
static double rosenbrock(const double *x, int64_t x_len, double *grad, int64_t grad_len, void *user_data) {
    double a = *(const double *)user_data;
    double u = a - x[0], v = x[1] - x[0] * x[0];
    if (grad_len > 0) {
        grad[0] = -2.0 * u - 400.0 * x[0] * v;
        grad[1] = 200.0 * v;
    }
    return u * u + 100.0 * v * v;
}

int main(void) {
    double a = 1.0;
    double x[2] = {-1.2, 1.0}; /* the start, overwritten with the minimiser */
    wotan_optimize_lbfgs_result res;
    if (wotan_optimize_lbfgs_minimize(rosenbrock, x, 2, &a, 1000, 1e-6, 10, &res) != WOTAN_STATUS_OK) {
        fprintf(stderr, "%s\n", wotan_last_error());
        return 1;
    }
    printf("minimum at (%.6f, %.6f), f = %.3g, %lld iterations, converged %d\n",
           x[0], x[1], res.f, (long long)res.n_iter, res.converged);
    return 0;
}
```

```
minimum at (1.000000, 1.000000), f = 5.18e-17, 42 iterations, converged 1
```

### A statistic or a curve of your own

`wotan_stats_bootstrap` and `wotan_stats_permutation_test` take a statistic you write. It gets the samples as an array of pointers, their lengths and their number, and returns one number. The samples may be resampled ones, so use the lengths you are given (the BCa interval leaves one value out at a time), and copy a sample before you sort it. With `parallel` set, several threads call it at once.

`wotan_stats_nls` fits a curve you write by nonlinear least squares: the callback fills `fitted` from the parameters. Its options take bounds, weights and the analytic Jacobian. The fit keeps the callback and the `void *`, because profile intervals and robust covariances evaluate the curve again. Keep the data behind the pointer alive until you free the fit.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "wotan.h"

static int by_value(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(const double *x, int64_t n) {
    double v[64], m; /* a copy: the samples are read-only */
    for (int64_t i = 0; i < n; i++) v[i] = x[i];
    qsort(v, n, sizeof *v, by_value);
    m = v[n / 2];
    return n % 2 ? m : 0.5 * (m + v[n / 2 - 1]);
}

/* the statistic: difference of the medians of two samples */
static double median_difference(const double *const *samples, const int64_t *lens, int64_t count, void *user_data) {
    return median(samples[0], lens[0]) - median(samples[1], lens[1]);
}

/* the curve v s / (k + s) at the concentrations s, passed as user data */
static void michaelis_menten(const double *p, int64_t p_len, double *fitted, int64_t n, void *user_data) {
    const double *s = user_data;
    for (int64_t i = 0; i < n; i++) fitted[i] = p[0] * s[i] / (p[1] + s[i]);
}

int main(void) {
    /* extra hours of sleep under two drugs (R's sleep data) */
    double a[10] = {0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0};
    double b[10] = {1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4};
    const double *samples[2] = {a, b};
    int64_t lens[2] = {10, 10};
    wotan_set_seed(1);

    wotan_stats_bootstrap_options o;
    wotan_stats_bootstrap_options_init(&o); /* 9999 resamples, BCa, 95 % */
    wotan_stats_bootstrap_result boot;
    if (wotan_stats_bootstrap(samples, lens, 2, median_difference, NULL, &o, &boot, NULL)) goto failed;
    printf("difference of medians %.2f, 95%% interval [%.2f, %.2f]\n", boot.statistic, boot.ci_low, boot.ci_high);

    wotan_stats_permutation_result perm;
    if (wotan_stats_permutation_test(samples, lens, 2, median_difference, NULL,
                                     WOTAN_STATS_PERMUTATION_TYPE_INDEPENDENT,
                                     WOTAN_STATS_ALTERNATIVE_TWO_SIDED, 200000, 1, &perm, NULL)) goto failed;
    printf("permutation test: p = %.4f (%s)\n", perm.p_value, perm.exact ? "exact" : "random");

    /* enzyme velocity against substrate concentration (R's Puromycin, treated) */
    double conc[12] = {0.02, 0.02, 0.06, 0.06, 0.11, 0.11, 0.22, 0.22, 0.56, 0.56, 1.10, 1.10};
    double rate[12] = {76, 47, 97, 107, 123, 139, 159, 152, 191, 201, 207, 200};
    double start[2] = {200, 0.05};
    const char *names[2] = {"Vmax", "K"};
    wotan_stats_nls_result *fit;
    if (wotan_stats_nls(rate, 12, michaelis_menten, start, 2, names, 2, conc, NULL, &fit)) goto failed;
    char text[2000];
    wotan_stats_nls_summary(fit, text, sizeof text);
    printf("%s", text);
    wotan_stats_nls_result_free(fit);
    return 0;
failed:
    printf("%s\n", wotan_last_error());
    return 1;
}
```

```
difference of medians -1.40, 95% interval [-4.05, 0.90]
permutation test: p = 0.2135 (exact)
Nonlinear least squares: 12 observations, 2 parameters

                   Estimate     Std. Error    t value   Pr(>|t|)
Vmax                212.684        6.94716     30.615  3.241e-11
K                 0.0641213     0.00828095      7.743  1.565e-05

Residual standard error: 10.9337 on 10 degrees of freedom
Log-likelihood -44.6355, AIC 95.271, BIC 96.7257
Iterations: 17, achieved convergence tolerance: 9.16e-15
```

The two samples of 10 have 184,756 distinct permutations, fewer than the 200,000 allowed, so the test is exact.

The tests that compare data with a distribution (`wotan_stats_ks_test_one_sample`, `wotan_stats_cramer_von_mises`, `wotan_stats_prob_plot`) and `wotan_stats_fit` name it by a constant, with its parameters in an array: `WOTAN_STATS_DISTRIBUTION_GAMMA` with `{shape, scale}`, for example. The comment of each constant in the header lists the parameters. To test against a distribution function you write, use the functions that end in `_fn`.

### A log density

`wotan_bayes_sample` runs NUTS (or Metropolis, slice sampling, variational inference) on a log density you write in your own language. `wotan_bayes_laplace`, `wotan_bayes_variational` and `wotan_bayes_bridge_sampling` take the same kind of function. Its type is `wotan_bayes_log_density`:

```c
typedef double (*wotan_bayes_log_density)(const double *x, int64_t x_len, double *grad, int64_t grad_len, void *data);
```

It returns the log density at `x` up to a constant. With `has_gradient` set in the options, it also writes the gradient into `grad` when `grad_len` is not 0. When only the value is needed, `grad` is NULL and `grad_len` is 0. Without `has_gradient`, Wotan takes central differences, which costs 2 · `x_len` extra calls per gradient.

Continuing the Python example of section 5, a correlated normal written in Python:

```python
class SampleOptions(C.Structure):
    _fields_ = [("struct_size", I64), ("sampler", I32), ("chains", I64), ("warmup", I64),
                ("draws", I64), ("init", DP), ("init_len", I64), ("inits", DP), ("inits_len", I64),
                ("init_radius", D), ("init_jitter", D), ("has_gradient", I32), ("target_accept", D),
                ("max_depth", I64), ("step_size", D), ("metric", I32), ("inv_metric", DP),
                ("inv_metric_len", I64), ("serial", I32), ("vi", P), ("smc", P)]

lib.wotan_set_seed.argtypes = [U64]
LOGP = C.CFUNCTYPE(D, DP, I64, DP, I64, P)
lib.wotan_bayes_sample.argtypes = [LOGP, P, I64, C.POINTER(SampleOptions), C.POINTER(P)]
for f in ("chains", "draws", "dim"):
    getattr(lib, "wotan_bayes_sample_result_get_" + f).argtypes = [P]
    getattr(lib, "wotan_bayes_sample_result_get_" + f).restype = I64
lib.wotan_bayes_sample_result_get_samples.argtypes = [P, C.POINTER(I64)]
lib.wotan_bayes_sample_result_get_samples.restype = DP
lib.wotan_bayes_sample_result_free.argtypes = [P]

RHO = 0.9

@LOGP
def logp(x, x_len, grad, grad_len, user):
    x0, x1 = x[0], x[1]
    d = 1.0 - RHO * RHO
    if grad_len:
        grad[0] = -(x0 - RHO * x1) / d
        grad[1] = -(x1 - RHO * x0) / d
    return -0.5 * (x0 * x0 - 2.0 * RHO * x0 * x1 + x1 * x1) / d

o = SampleOptions()
lib.wotan_bayes_sample_options_init(C.byref(o))
o.has_gradient = 1
lib.wotan_set_seed(7)  # this thread's random numbers start from seed 7
h = P()
if lib.wotan_bayes_sample(logp, None, 2, C.byref(o), C.byref(h)):
    raise RuntimeError(lib.wotan_last_error().decode())
shape = tuple(getattr(lib, "wotan_bayes_sample_result_get_" + f)(h) for f in ("chains", "draws", "dim"))
n = I64()
# a view of wotan's memory, valid until the handle is freed
x = np.ctypeslib.as_array(lib.wotan_bayes_sample_result_get_samples(h, C.byref(n)), shape=shape).copy()
lib.wotan_bayes_sample_result_free(h)
flat = x.reshape(-1, 2)
print(f"{x.shape}: means {flat.mean(axis=0).round(3)}, correlation {np.corrcoef(flat.T)[0, 1]:.3f}")
```

```
(4, 1000, 2): means [-0.059 -0.067], correlation 0.900
```

**Threads.** The chains run in parallel, so the function is called from several of Wotan's worker threads at once. Other procedures that run in parallel do the same, such as `least_squares` and `calibrate` with `parallel` set. It must not change shared state without a lock. Set `serial = 1` to run the chains one after another on the calling thread. In Python, each call takes the GIL, so the chains take turns and a Python log density is no faster with four chains than with one. That is fine for small models. For large ones, write the density in C, Rust or Numba, or use the models Wotan has built in, such as `wotan_bayes_glm`. Java and Rust callbacks run truly in parallel.

**Errors in the callback.** Return NaN or −infinity for a point outside the support. Do not let an exception or a panic cross into Wotan: in Python, `ctypes` prints the exception and returns 0; in Rust, catch panics with `std::panic::catch_unwind`.

**The log densities of Wotan's models** have the same type, with the model's handle as `data`: `wotan_bayes_glm_log_density`, `_mvreg_log_density`, `_arma_log_density`, `_garch_log_density`, `_dlm_log_density` and `_gp_log_density`. Pass one to `wotan_bayes_laplace` or `wotan_bayes_bridge_sampling`, or add your own terms to it in a callback.

### Tensor models from C

A log density needs its gradient for NUTS. Written with tensor operations, it gets the gradient from Wotan. The model is a function that takes the parameters as a 1 x n tensor and returns the log density as a 1 x 1 tensor. A parameter layout names the parameters and maps constrained ones (positive, simplex, ordered, correlation matrices and others) to the sampler's scale; the log Jacobian is added for you. The eight schools, with the between-school sd `tau` positive and the school effects written as `mu + tau z`:

```c
#include <stdio.h>
#include "wotan.h"

// eight schools' coaching effects and their standard errors (Rubin 1981)
static const double Y[8] = {28, 8, -3, 7, -1, 1, 18, 12}, SE[8] = {15, 10, 16, 11, 9, 11, 10, 18};

// y_j ~ N(mu + tau z_j, se_j), z_j ~ N(0, 1), mu ~ N(0, 5), tau ~ half-Cauchy(0, 5)
static wotan_tensor *schools(wotan_tensor *p, void *data) {
    wotan_bayes_param_layout_result *l = data;
    wotan_tensor *mu, *tau, *z, *mus, *theta, *y, *se, *zero, *one, *five, *a, *b, *lp;
    wotan_status s = 0;
    s |= wotan_bayes_tensor_param(l, p, "mu", &mu);
    s |= wotan_bayes_tensor_param(l, p, "tau", &tau);
    s |= wotan_bayes_tensor_param(l, p, "z", &z);
    s |= wotan_bayes_const_row(Y, 8, &y);
    s |= wotan_bayes_const_row(SE, 8, &se);
    s |= wotan_bayes_const_fill(0, 1, &zero);
    s |= wotan_bayes_const_fill(1, 1, &one);
    s |= wotan_bayes_const_fill(5, 1, &five);
    s |= wotan_bayes_broadcast(tau, 8, &a);
    s |= wotan_tensor_mul(a, z, &b);
    s |= wotan_bayes_broadcast(mu, 8, &mus);
    s |= wotan_tensor_add(mus, b, &theta);
    s |= wotan_bayes_lp_normal(y, theta, se, &lp);
    s |= wotan_bayes_lp_normal(z, zero, one, &a);
    s |= wotan_tensor_add(lp, a, &lp);
    s |= wotan_bayes_lp_normal(mu, zero, five, &a);
    s |= wotan_tensor_add(lp, a, &lp);
    s |= wotan_bayes_lp_cauchy(tau, zero, five, &a);
    s |= wotan_tensor_add(lp, a, &lp);
    return s == WOTAN_STATUS_OK ? lp : NULL;
}

int main(void) {
    wotan_bayes_param par[3];
    for (int i = 0; i < 3; i++) wotan_bayes_param_init(&par[i]);
    par[0].name = "mu";
    par[1].name = "tau";
    par[1].constraint = WOTAN_BAYES_CONSTRAINT_POSITIVE;
    par[2].name = "z";
    par[2].size = 8;
    wotan_bayes_param_layout_result *layout;
    wotan_bayes_param_layout(par, 3, &layout);
    wotan_bayes_tensor_problem *problem;
    wotan_bayes_tensor_problem_new(schools, layout, layout, &problem);

    wotan_bayes_sample_options o;
    wotan_bayes_sample_options_init(&o);
    o.has_gradient = 1;  // from the tensor graph
    o.draws = 4000;
    o.target_accept = 0.95;
    wotan_set_seed(1);
    wotan_bayes_sample_result *x, *draws;
    if (wotan_bayes_sample(wotan_bayes_tensor_log_density, problem,
                           wotan_bayes_param_layout_result_get_dim(layout), &o, &x)) {
        printf("%s\n", wotan_last_error());
        return 1;
    }
    wotan_bayes_params_draws(layout, x, &draws);  // the draws of mu, tau and z, not of log tau
    for (int j = 0; j < 2; j++) {
        wotan_bayes_chain_summary s;
        wotan_bayes_sample_summary(draws, j, 0.95, &s);
        printf("%-3s %.2f, sd %.2f, 95%% [%.2f, %.2f], R-hat %.3f\n", par[j].name, s.draws.mean,
               s.draws.sd, s.draws.lower, s.draws.upper, s.rhat);
    }
    wotan_bayes_sample_result_free(draws);
    wotan_bayes_sample_result_free(x);
    wotan_bayes_tensor_problem_free(problem);
    wotan_bayes_param_layout_result_free(layout);
}
```

```
mu  4.44, sd 3.39, 95% [-2.28, 11.00], R-hat 1.000
tau 3.66, sd 3.28, 95% [0.14, 12.15], R-hat 1.001
```

- **Log densities:** `wotan_bayes_lp_<name>` is the sum over a row of observations. The `_pointwise` form is the row of its terms, for `wotan_bayes_lp_mixture`. A 1 x 1 argument counts for every observation. There are the normal, lognormal, Student t, Cauchy, exponential, gamma, inverse gamma, beta, Weibull, Poisson, binomial, negative binomial, categorical, ordered logistic, multivariate normal, Dirichlet and LKJ distributions, and the tail probabilities for censored data (`_lccdf`, `_lcdf`).
- **Data and indexing:** `wotan_bayes_const_row` and `_const_matrix` copy data into the graph, `_gather` picks the group effect of every observation, and `_tensor_gp_cov` is the covariance matrix of a Gaussian process.
- **Memory:** free nothing inside the model. A graph scope around each evaluation holds the tensors. Outside a model, these functions need a scope of your own (`wotan_tensor_scope_begin`).
- **Errors:** return NULL when an operation fails; the log density is then NaN.
- **Threads:** the chains call the model at the same time, so it must not change shared data.

### Model selection

The cross-validation and search functions of `ml` take the model as an evaluator you write: it fits on the training rows it is given and returns a score on the other rows (higher is better). An evaluator may call one of the eleven built-in evaluators (`wotan_ml_ridge_cv_evaluator`, `_logistic_cv_evaluator`, `_rf_cv_evaluator`, ...), which fit Wotan's model on one fold. The random searches of the built-in models take a sampler you write, which fills the model's parameter struct for a seed.

A random search for the penalty of a ridge regression, then the scores per fold of the best penalty and of a baseline written in C:

```c
#include <math.h>
#include <stdio.h>
#include "wotan.h"

/* lambda = 10^(seed % 7 - 3): 0.001 to 1000 */
static void draw_lambda(uint64_t seed, void *out_params, void *data) {
    wotan_ml_ridgeparams *p = out_params;
    p->lambda = pow(10.0, (double)(seed % 7) - 3.0);
}

/* a baseline model written in C: predict the mean of the training rows; RÂ² on the others */
static double mean_model(const double *X, int64_t rows, int64_t cols, const double *y,
                         const int64_t *train, int64_t n_train, const int64_t *val, int64_t n_val, void *data) {
    double m = 0, ybar = 0, ss_res = 0, ss_tot = 0;
    for (int64_t i = 0; i < n_train; i++) m += y[train[i]] / n_train;
    for (int64_t i = 0; i < n_val; i++) ybar += y[val[i]] / n_val;
    for (int64_t i = 0; i < n_val; i++) {
        ss_res += (y[val[i]] - m) * (y[val[i]] - m);
        ss_tot += (y[val[i]] - ybar) * (y[val[i]] - ybar);
    }
    return 1 - ss_res / ss_tot;
}

/* the built-in ridge evaluator, called from a C evaluator with its parameters as data */
static double ridge_model(const double *X, int64_t rows, int64_t cols, const double *y,
                          const int64_t *train, int64_t n_train, const int64_t *val, int64_t n_val, void *data) {
    double score;
    wotan_ml_ridge_cv_evaluator(X, rows, cols, y, rows, train, n_train, val, n_val, data, &score);
    return score;
}

int main(void) {
    enum { N = 60, K = 4 };
    double X[N * K], y[N];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) X[i * K + j] = sin(1.3 * i + 0.7 * j * j);
        y[i] = 2 * X[i * K] - X[i * K + 1] + 0.5 * X[i * K + 3] + 0.3 * cos(4.1 * i);
    }

    /* random search over lambda: 7 draws, 5-fold cross-validation */
    wotan_ml_ridgeparams best;
    double best_r2;
    wotan_ml_random_search_ridge(X, N, K, y, N, 5, 7, draw_lambda, NULL, 0, &best, &best_r2);
    printf("best lambda %g, mean R2 %.4f\n", best.lambda, best_r2);

    /* the scores per fold on the search's folds (KFold, shuffled with seed 42): the best ridge and the baseline */
    wotan_array_f64 *ridge, *base;
    wotan_ml_cross_val_score(X, N, K, y, N, 5, ridge_model, &best, 1, 42, &ridge);
    wotan_ml_cross_val_score(X, N, K, y, N, 5, mean_model, NULL, 1, 42, &base);
    const double *r = wotan_array_f64_data(ridge, NULL), *b = wotan_array_f64_data(base, NULL);
    double sum = 0;
    for (int f = 0; f < 5; f++) {
        printf("fold %d: ridge %.4f  mean %.4f\n", f + 1, r[f], b[f]);
        sum += r[f];
    }
    printf("mean of the ridge folds %.4f\n", sum / 5);
    wotan_array_f64_free(ridge);
    wotan_array_f64_free(base);
    return 0;
}
```

```
best lambda 0.001, mean R2 0.9621
fold 1: ridge 0.9782  mean -0.1232
fold 2: ridge 0.9572  mean -0.0048
fold 3: ridge 0.9699  mean -0.6042
fold 4: ridge 0.9385  mean -0.7851
fold 5: ridge 0.9668  mean -0.0557
mean of the ridge folds 0.9621
```

The searches use a KFold split shuffled with seed 42, so the mean over the same folds is the search's score.

- **Evaluators.** `wotan_ml_evaluator_fn` receives X (row-major), y, the training and validation row indices and a data pointer. `wotan_ml_cross_val_score(X, rows, cols, y, n, n_splits, evaluator, data, shuffle, random_state, &scores)` uses KFold; `_cross_val_score_cv` takes a `wotan_ml_cv_splitter` (KFold, stratified, time series, purged, combinatorial purged). `wotan_ml_cv_make_folds` gives a splitter's folds (`wotan_ml_cv_fold_set_count`, `_get_train`, `_get_test`, `_free`).
- **The built-in evaluators.** Classifiers score accuracy, regressors R²; trees, forests and boosting choose by their criterion or loss. Before fitting, they check the model's conditions on the training rows: labels 0 or 1 for logistic regression, labels without NaN for trees and k-NN, two classes for log-loss boosting (also in the training rows of its early-stopping holdout), lambda ≥ 0.
- **Searches.** `wotan_ml_grid_search(..., evaluator, candidates, n, &best_index, &best_score)` passes each `candidates[i]` to the evaluator as its data. `wotan_ml_random_search(..., evaluator, n_iter, sampler, sampler_data, seed, &best, &best_score)` calls `sampler(seed + i, sampler_data)` for each candidate. Both have a `_cv` variant with a splitter. The first of equal scores wins.
- **The built-in models.** `wotan_ml_grid_search_<model>` (generated) take an array of parameter structs. `wotan_ml_random_search_<model>` take a `wotan_ml_params_sampler_fn`, which fills `out_params` for `seed + i`; Wotan draws all candidates first and checks each on every training fold.
- **Splits.** `wotan_ml_train_test_split` returns the training and test rows as two `wotan_matrix_f64` and two `wotan_array_f64`.
- **Threads.** The evaluator and the sampler run on the calling thread.

## 10. Extending the interface

This section is for Wotan developers.

**The generator.** `tools/capi_gen` reads the packages listed in its `PACKAGES` table with Odin's parser (`core:odin/parser`). It writes the exported wrappers into `capi/gen_<package>.odin`, together with the mirror types, handles, accessors and options structs they need. It then reads every file of `capi`, the hand-written ones and the generated ones, and writes `capi/wotan.h` from their exported procedures, types, constants and comments. After changing `capi` or a wrapped package, run it from the repository root:

```
odin run tools/capi_gen/cmd
```

```
analytics: 107 procedures wrapped, 117 functions reading handles
bayes: 133 procedures wrapped, 422 functions reading handles
behavioral_finance: 82 procedures wrapped, 31 functions reading handles
finance: 275 procedures wrapped, 123 functions reading handles
linalg: 88 procedures wrapped, 6 functions reading handles
ml: 146 procedures wrapped, 127 functions reading handles
ml_finance: 151 procedures wrapped, 120 functions reading handles
optimize: 39 procedures wrapped, 50 functions reading handles
plot: 35 procedures wrapped, 2 functions reading handles
stats: 672 procedures wrapped, 976 functions reading handles
left out:
```

`-- -check` only reports whether the files are current, and the test `capi_test` fails when they are not. `-- -list` also lists every procedure left out and every field without an accessor, with the reason. Never edit `gen_*.odin` or `wotan.h` by hand.

**How Odin types become C.**

| Odin | C |
|---|---|
| `f64`, `int`, `bool`, an enum of the package (also one with an integer backing type, `enum u8`) | `double`, `int64_t`, `int32_t`, `int32_t` with constants |
| `u8` (a field of a struct of numbers, such as a colour) | `uint8_t` |
| `string` | `const char *` |
| `[]f64`, `[]int`, `[]bool`, `[]string` | pointer and `_len` (`bool` as `int32_t`, strings as `const char *`) |
| `[]E` of an enum (a parameter) | a pointer to the C enum values and `_len`, each checked |
| `[][]f64`, `[][]int` | pointers, `_lens` and `_count` |
| `[N]f64`, `[N][M]int` (a parameter) | a pointer to N (N·M, row-major) values; the comment says how many |
| a struct of numbers and enums (a parameter), also one of numbers from a package wrapped before (`fin.Heston_Params` in `behavioral_finance`) | one argument per field, `d_mu, d_sigma` |
| `[]S` of such a struct (a parameter) | a pointer to C structs and `_len` |
| a struct named `..._Options`, or one holding texts or slices (a parameter) | an options struct by pointer, with `struct_size` and `_init`; `Maybe(f64)` and `Maybe(int)` as `has_x` and `x` |
| in an options struct: another options struct, a struct of numbers, `[]S` or `[Enum]S` of such a struct, `[]O` of options structs | a pointer (NULL = defaults), the struct by value, a pointer with `_len` or a fixed array, a pointer with `_len` |
| `[]O` of options structs (a parameter) | a pointer and `_len`; each element with its `struct_size` |
| an options struct whose default is a constant (`config: PlotConfig = DEFAULT_PLOT_CONFIG`) | a pointer; NULL passes the constant, a struct passes its fields (zero fields are zero in Odin) |
| `^O` of an options struct with the default `nil` | a pointer; NULL is `nil` |
| a struct held as a handle, with the default `T{}` (`new: Glm_New_Data = {}`) | the handle; NULL is the zero struct |
| a struct of numbers, enums, fixed arrays and such structs (a result) | a C struct, copied |
| `[N]f64` (a result) | `out_x` receives N values |
| a struct with a destroy procedure (a result, or `^T` and `T` parameters) | a handle with `_free` and accessors |
| `[]f64`, `[]int`, `[]bool` (a result) | `wotan_array_f64`, `wotan_array_i64` (`bool` as 0 and 1) |
| `[][]f64` (a result whose rows it owns, listed in `OWNED_ROWS`) | `wotan_array_array_f64` |
| `[]S` of a struct of numbers (a result) | a handle `wotan_<pkg>_<s>_array` with `_count`, `_get(h, i, &s)` and `_free` |
| `linalg.Matrix(f64)`, `^linalg.Matrix(f64)` (a parameter) | a row-major pointer, `_rows` and `_cols`; Wotan works on a copy, unless the name is in `OUTPUT_PARAMS` (`out_A`, the caller's array) |
| `linalg.Matrix(f64)` (a result) | `wotan_matrix_f64` |
| `core.DataFrame` (a result), `^core.DataFrame` (a parameter) | `wotan_core_dataframe *` |
| an allocator (of any name), `#caller_location` | left out |
| a default that names a constant (`QUANTILE_TYPE_DEFAULT`, `math.QNAN_F64`, `math.F64_EPSILON`, `TTEST_SCALE :: math.SQRT_TWO / 2`) | its value in the comment (`7`, `NAN`, `0.70710678118654757`) |
| a struct parameter whose default is a constant (`p := BSV_1998`) | the fields as arguments; the comment names the constant, whose values you pass |
| a procedure type of numbers, enums and `[]f64` with one `rawptr` (a parameter, with its `rawptr`) | a function pointer type and `void *`; arrays as pointer and `_len`, those after the first named `out_` unless named `grad`; `(f64, bool)` as a `double` result and `int32_t *out_ok` |
| a callback parameter with the default `nil` (also a procedure type written in place), a procedure-typed field of an options struct | left out (`nil` in Odin) |
| a last result `ok: bool` | the status |

**Handles.** A struct of the package becomes a handle when the package has a destroy procedure for it: a public procedure named `..._destroy` or `destroy_...` (or, when there is none, `..._free` or `free_...`) whose first parameter is the struct or a pointer to it and whose other parameters have defaults. The generator gives the handle a `_free` that calls it. A field gets an accessor only when its type has one (the table in section 4); a field that is a struct of numbers, enums, dates and arrays (the fitted parameters of a model) gets one accessor per field of its own, `_get_<field>_<subfield>`. Texts, arrays, matrices and nested handles also need the destroy procedure's body to mention the field, so a handle never hands out memory it does not own. A result struct that holds arrays but has no destroy procedure in the library gets none in C either: the generator cannot tell which arrays the struct owns (`PortfolioMetrics.weights` is the caller's), so such a struct needs a free procedure in its package first. A procedure without results is wrapped when it takes a handle, since it changes the handle, as `glm_set_robust_cov` does.

**The tables in the generator.**

| Table | Purpose |
|---|---|
| `PACKAGES` | the packages to wrap, with the prefix of their C names and, for a package in a subdirectory, its directory (`ml` is `wotan/analytics/ML`). The order matters: a package may use the enums of a package before it (`ml`'s options hold `optimize`'s `OptimizerType`), as that package's mirror type, and its structs of numbers (`behavioral_finance` takes `finance`'s `Heston_Params`) through a mirror of its own, and the header declares the generated files in this order |
| `EXCLUDE` | procedures to leave out although their signature has a C form, as `package.procedure`: `bayes.sample`, which is hand-written; `linalg` kernels that factor in place into packed layouts, and the steps that need those factors (`qr_qty`, `band_chol_solve`); `cholesky`, which panics where `cholesky_try` reports; procedures that only print; procedures that panic on input no cheap check can find (`analytics.johansen_test` on collinear series, `finance.load_market_data` on a file without dates, which `try_load_market_data` reports); `ml.dt_build_node`, one recursion step of a tree fit that grows a tree in place |
| `PRECHECKS` | checks a wrapper makes before calling a procedure that would panic, assert or index out of bounds on some input: an Odin condition over the wrapper's parameters (`len(a_x) < 3` for `analytics.hp_filter`) and a message. True rejects the call with `WOTAN_STATUS_INVALID_ARGUMENT`. Longer conditions are private helpers in `capi/checks.odin`. An entry naming a procedure that is not wrapped is an error |
| `EXTRA_DESTROY` | destroy procedures whose names the rule misses (`metrics_free_classification_report`) |
| `OWNED_ROWS` | procedures whose `[][]f64` result owns each of its rows, so that `wotan_array_array_f64_free` may free them (`behavioral_finance.past_return`); other `[][]f64` results are left out, as their rows may point into the input |
| `OUTPUT_PARAMS` | slice parameters a procedure writes although their name does not start with `out` (`stats.chi_square_contingency.expected`, the start `x` that `optimize.lbfgs_minimize` overwrites, the `b` a solve overwrites); they become `out_<name>` in C, which makes them non-const in the header. A procedure without results is wrapped only if it writes such a parameter (or one whose name starts with `out`), changes a handle or returns `ok` |

**Adding a package.** A wrapper hands its arguments to the Odin procedure unchanged. If that procedure asserts or indexes out of bounds on bad input, the process of the caller ends, and a Python user loses their session. Before adding a package to `PACKAGES`, find the procedures that can panic on bad input: search the package and the packages it calls for `panic` and `assert`, then run the sweep of section 11, which also finds failed bounds checks. Give each such procedure an entry in `PRECHECKS` (or leave it out with `EXCLUDE`). `stats` has 1; `linalg` has 29, mostly for matrices that are not square or do not fit the vector (and `spd_inverse`, which first tries a Cholesky factorization of a copy); `finance` and `analytics` have 68, for example for a Kalman filter whose matrices do not fit `N`, a Monte Carlo path index outside the array, a seasonal decomposition of less than two periods, DataFrame columns that are missing or not numeric, a covariance that does not fit the weights, or too few observations for a VAR or ARIMAX fit. Where a procedure panics on a matrix that is not positive definite, the check runs the same Cholesky factorization on a copy first (the mean-variance portfolios; `black_litterman` builds P τΣ Pᵀ + Ω as the procedure does), which doubles that part of the work; `ml` has 92, for example y or sample weights that do not fit X, labels other than 0/1 for logistic regression or -1/+1 for the SVMs, an X for a prediction with another number of columns than the model was fitted on (for trees, fewer columns than their splits use), labels or scores with NaN where the procedure panics on them, and a pipeline whose model cannot be fitted on the data (its labels, its parameters); `optimize` has 3, for learning-rate schedules that end before their warmup; `bayes` has 5, for example new data for a fitted GLM with the wrong number of predictors. A condition can read a handle's Odin value (`fit.value.model.p`). The generator assumes that slice parameters are only read, apart from those named `out...` and those in `OUTPUT_PARAMS`. Check new packages for procedures that write into their inputs.

**Hand-written functions.** Write them in a file of `capi` named after the package (`bayes.odin`, `core.odin`, `importer.odin`); input checks for generated wrappers go in `checks.odin`. Write by hand only what the generator cannot express, such as a curated options struct or a check the generated wrapper lacks, and reuse the generated types: `wotan_bayes_sample` takes the generated callback type `Bayes_Log_Density` and calls it through the generated trampoline, and returns the generated handle `Bayes_Sample_Result`, whose fields and `_free` are generated. The header puts `capi.odin` first, then `core.odin`, the generated files and the other hand-written files, so a hand-written file may use generated types. Follow the rules the header generator relies on:

- Exported procedures use the `"c"` calling convention, carry `@(export, link_name = "wotan_<package>_<name>")` with the procedure's own name, and return a `Status` when they can fail.
- The first statement sets the context: `context = _context()` (Odin's default context, with the generator of `wotan_set_seed`). Roll temp memory back with `runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()`, never `free_all`, so that an Odin caller on the same thread keeps its own temp memory.
- Types are named `<Package>_<Type>` and enums are `enum i32`. A struct whose fields all have a C type becomes a C struct. Any other struct becomes an opaque handle, for example one that holds a Wotan result (`Core_Dataframe :: struct {df: w.DataFrame}`).
- Pointer parameters the function writes are named `out...` (or `grad` in a log density); all others are `const` in C. Text goes out through `out_buf: [^]byte, buf_len: i64` and the helper `_copy_string`.
- Check every input before Wotan sees it, with `_slice`, `_slices`, `_strings`, `_bools` and `_read_options` from `capi.odin`, and report through `_fail` or `_fail_in`.
- Change `context` only at function scope: a change inside an `if` block ends with the block.
- The comment above a declaration becomes its comment in the header, and a trailing comment on a struct field becomes the field's comment.

The generator fails with a message when two declarations would get the same C name or a parameter has no C type.

## 11. Accuracy and validation

- **The interface changes no bit.** Five programs ran the same computations: native Odin calling Wotan directly, and C (gcc), Python (`ctypes`), Rust (`rustc`) and Java 21 through the DLL. They printed the raw bits of every result: the t-test, the draws, summaries and posterior means of a seeded Bayesian GLM, and NUTS draws of a log density written in each language. All five printed the same bits. The callbacks of the other languages ran on Wotan's worker threads.
- **The values are right.** The t-test matches scipy's `ttest_ind(equal_var = False)` within 7e-16. The Bayesian GLM's posterior means and standard deviations on the Challenger data are within 0.84 Monte Carlo standard errors of the exact posterior (from quadrature), with R-hat below 1.001.
- **Invalid input does not crash.** A sweep called each of the 5098 functions in its own process, four times. The arguments were:
  1. empty arrays and zeros;
  2. one element of 1.0;
  3. three NaNs;
  4. varied values in arrays of unequal length (the first 5 long, the others 3), with a DataFrame holding a numeric column `x` wherever a DataFrame is taken, a fitted binomial GLM wherever a `wotan_bayes_bayes_glm` is taken, a NUTS sample wherever a `wotan_bayes_sample_result` is taken, and a small fitted model for 16 more handle types of `bayes` (GLM, ARMA, GARCH, dynamic linear, Gaussian process and multivariate regression models, their designs, parameter layouts, LOO results and others). The tensor functions of `bayes` got rows of different lengths inside a graph scope.

  Options and other structs passed by pointer were NULL in the first case and zeroed in the others, and handles other than those were NULL. Dates were the zero date, 29 February 2024, 29 February 2023 (refused) and 30 June 2025; calendars 0, 1, every bit (refused) and 3. Callbacks were NULL in the first case; in the others a stub computed Σ (x_i − 0.3)² (negated for log densities) and its gradient. Before the checks of `PRECHECKS` were added, 60 functions of `finance` and `analytics`, 53 of `behavioral_finance` (argument assertions), 39 of `ml_finance`, 46 of `ml`, 29 of `linalg`, 5 of `bayes`, 3 of `optimize` and 1 of `stats` crashed on some of these inputs (one, `min_cvar_portfolio` at a confidence of 1, looped forever). With them, none of the 19964 calls crashes or hangs: each returns a status, NaN or an empty result. The sweep catches crashes: a deliberate write through a NULL pointer showed up as one. Functions that take a handle other than a DataFrame or one of these `bayes` types were only called with NULL.
- **Threads.** Eight host threads fitting the same seeded GLM at once got the same bits as one thread. Each thread got its own error message.
- **Memory.** 300 fits in a row with create and free left the process memory unchanged. The tests run under a tracking allocator and leak nothing.
- **The tests.** `capi_test` and `capi_handles_test` (see the [test catalog](test_catalog.md)) run in the test suite. They check that the generated files are current, and compare generated and hand-written functions with the Odin procedures they wrap, bit for bit:
  - fitted models read through their handles;
  - predictions as array handles;
  - DataFrames built, read back, passed to `glm_from_df`, and written to and read from CSV (also with `;` and as a string), Excel, JSON, JSON Lines, HTML and Parquet (also Zstd with row groups, its footer and a choice of columns) with the same bits, nulls and types; given CSV column types and null tokens;
  - options structs, `Maybe` options, rows of an ANOVA table, `[]bool` parameters, 2 x 2 tables and fixed-size results;
  - a procedure that changes a handle (`glm_set_robust_cov`);
  - `compute_greeks`, `implied_volatility`, `hp_filter` and `adf_test`, and inputs that `PRECHECKS` refuses;
  - a Bayesian GLM and a NUTS sample read through the generated `bayes` handles and their summaries, seeded with `wotan_set_seed`;
  - a dynamic linear model whose options hold the sampler's options, and the path an error in a nested field names;
  - `linalg` on a 3 x 3 matrix: the inverse, `eigh` (also against numpy), a Cholesky solve and `lu_factor` writing the caller's arrays; a non-square inverse and a matrix that is not positive definite are refused;
  - model results as handles: an ARIMA fit and its forecast, the fit inside an auto-ARIMA result (a borrowed handle), and a bootstrapped CDS curve passed back to `get_survival_prob`;
  - `finance` on a 3 x 3 covariance: the minimum-variance weights (also against numpy) and a Black-Litterman posterior with omega NULL, which keeps Odin's default; a covariance that is not positive definite and weights of the wrong length are refused;
  - machine learning: a regression tree, a standard-scaler + ridge pipeline and a logistic regression fitted with L-BFGS (an enum of `optimize` in `ml`'s options), each used for predictions; an X with too few columns for the tree or the pipeline, sample weights for ridge, labels other than 0/1, an optimizer out of range and a NaN score are refused;
  - the distribution fits (`fit_gamma`, `fit_binomial`) through `wotan_stats_distribution_fit`, and options with a `u64` seed (`mvn_cdf` by the lattice rule), a fixed array (`rlm`'s tuning) and a `[]bool` (`loess`'s parametric flags), each with the direct call's bits;
  - procedures that work in place: `lu_solve_factored` on the factor of `lu_factor`, an accumulating matrix product, two Adam steps and Heston prices by COS write the caller's arrays with the direct calls' bits; a pivot out of range and arrays of the wrong size are refused;
  - `behavioral_finance`: BSV beliefs with the values of the default constant, past returns as a `wotan_array_array_f64`, Odean's disposition counts from trades given as C structs, `double_sort` into the caller's arrays, sentiment lags as 0/1, a behavioral Heston price, a prospect-theory calibration with one parameter held, a mental account and the behavioral signal's texts, each with the direct call's bits; lookback 0, a sale larger than the position, an expiry of 0 and a probability of 1 are refused;
  - `ml_finance`: HRP weights with a linkage enum backed by `u8`, triple-barrier labels as an array of C structs, the probability of backtest overfitting with its metric left at `nil`, time-decay weights in place, an event study (CARs and the matched dates as copies) and the VRP signal's text, each with the direct call's bits; an asset without variance, an event outside the targets, an odd number of blocks and an index past the labels are refused;
  - `plot`: a line chart with the default config (NULL) and with texts, `u8` colours, a grid and a dashed line, a forest plot with its summary, and lines drawn on an image of the raster API (also past its edges) write the same PNG bytes as the direct calls; an image of 20000 pixels and a negative size are refused. A chart built step by step on axes (bars, a dashed line with a gap, a disc, a legend, text) has the pixels, layout, tick labels and PNG bytes of the same calls in Odin, and Pillow and zlib read the PNG of the example in section 4 back to its pixels. A fuzz run outside the suite made about 85,000 calls of all functions of `plot` with random configs, NaN, infinite and huge values, without a crash or a hang;
  - `tensor`: gradients of sum(x @ w) against their closed form; a dense layer with tanh and an MSE loss, softmax and cross-entropy, and a Cholesky solve in a graph scope give the direct calls' values and gradients bit for bit; wrong shapes, targets out of range and scope misuse are refused, and every node is freed. Every layer (convolutions, pooling, normalisations, embeddings, recurrent cells, the state-space scan, attention, sequence ops, CTC, prospect utility) gives the direct call's output and input gradients bit for bit, and bad shapes, indices, labels and sizes are refused. A fuzz run outside the suite called the layers 38,000 times with random and slightly wrong shapes and arguments, without a crash;
  - `nn`: a CNN, a text model with Transformer encoders, a recurrent stack (LSTM, GRU, RNN, Mamba, mixture of experts, attention) and a temporal model (conv1d, TCN, graph attention) built from C give the outputs and parameter gradients of the library's own forward bit for bit. Adam fits a regression, an SGD step is p − lr·g, parameter files round-trip and refuse other shapes, frozen layers leave the trainable parameters, and the losses match. Bad inputs and settings are refused, and every node is freed. A fuzz run outside the suite ran 24,000 random stacks of layers on random inputs without a crash;
  - GPT: a model made in C gives the logits and parameter gradients of the library's forward bit for bit, with the ids stored as one row or one row per sequence. Cached generation gives the library's cached logits bit for bit and the full forward's within 1e-10. The load-balancing loss of a model with experts joins the graph. Sampling is greedy at temperature 0, applies the repetition penalty and repeats under a seed. A saved model loads with the same logits, and freezing, a new output head and Adam training work. Bad ids, masks, caches and settings are refused, and every node is freed. A fuzz run outside the suite made 6,000 random models (experts, tied weights, new heads, frozen blocks) and called the forward, the cache and the samplers on random and slightly wrong ids and masks, without a crash;
  - GPT-2 tokenizer: one trained from C encodes, decodes and batches as the library's tokenizer. Special tokens stay whole, text comes back byte for byte, and a short buffer gets the cut text and the full length. Saved files load back to the same ids, the token and id lookups work, and its batch feeds a GPT model. GPT-2's own vocabulary, when it has been downloaded, gives "Hello world" = 15496 995. Bad arguments and a vocabulary with an absurd id are refused. A fuzz run outside the suite trained about 1,200 tokenizers on random texts (invalid UTF-8, partial special tokens), encoded and decoded 23,860 texts and random ids, and loaded 60 pairs of malformed vocabulary and merges files, without a crash;
  - BERT and WordPiece: the tokenizer encodes, decodes and batches texts and sentence pairs as the library's tokenizer, and reports the vocabulary size as the largest id + 1. A BERT model made in C gives the MLM and classifier logits and the parameter gradients of the library's forward bit for bit, and skipping the MLM head leaves the classifier's logits unchanged. A new 3-class head fine-tunes with Adam, a saved model loads with the same logits, and freezing works. bert-base-uncased's vocabulary, when it has been downloaded, gives `[CLS] hello world [SEP]` = 101 7592 2088 102. Bad ids, segment ids and settings are refused, and every node is freed. A fuzz run outside the suite loaded 5,200 tokenizers from valid, empty and odd vocabularies, tokenized random texts and pairs (invalid UTF-8, special tokens, CJK), and ran 2,250 BERT forwards and backward passes on them, some with bad segment ids, without a crash;
  - VAE, GAN and MLP: made in C, they give the outputs of the library's forwards bit for bit, and the MLP and the VAE decoder also the parameter gradients. The reparameterized draw repeats under a seed and carries the gradient back to the encoder. An MLP and a VAE train with Adam. Saved VAEs, generators and discriminators load with the same outputs, while swapped, foreign and truncated files are refused. Bad inputs and sizes are refused, and every node is freed. A fuzz run outside the suite tried 9,000 random models of these kinds with sizes 0 to 5, so many were refused. It ran 1,280 forwards on matching and mismatched inputs and loaded randomly corrupted model files, without a crash;
  - time-series tokenizer and token forecaster: the tokenizer scales, encodes (NaN to the padding id, EOS), decodes and batches as the library's tokenizer. A token forecaster made in C gives the library's loss bit for bit, trains with Adam, and samples paths that repeat under a seed. The nine `ml_finance` models whose constructors return their own pointer (conditional autoencoder, deep hedger, multi-asset environment, N-BEATS, neural SDF, PatchTST, PPO agent, rollout buffer, TimeGAN) are made and freed; a freed handle is freed once, and putting back a second free crashes the test. A fuzz run outside the suite made these models with random sizes and, in 2,800 rounds, called the functions that take them (panels of other widths, empty and singular panels, wrong data lengths, batch sizes of 0, steps past the data, configurations that do not match a saved file, contexts with NaN), without a crash;
  - layers on their own: a Sequential's layer kinds and parameters are reported, and running a model layer by layer gives its forward bit for bit. LSTM, GRU and Mamba from given states, attention with key padding or an additive mask, graph attention with another adjacency and a mixture of experts with its load-balancing loss give the outputs of the library's calls bit for bit. The last layer is replaced. Positional encodings, cross-attention and decoder blocks match the library. Single positions for Mamba and graph attention, and other bad inputs, are refused, and every node is freed. A fuzz run outside the suite ran 27,000 rounds of random models, layer indices, states, masks, adjacencies and decoder inputs (with and without NaN, with inputs that require gradients), without a crash;
  - checkpoints and schedules: a checkpoint saved from C loads with the same weights and epoch, and training resumed from it takes the same steps, bit for bit, as the original. A partial load fills the matching layers. Truncated and missing files are refused. Adam's scheduled step equals the library's for parameters with their own rates under a cosine with warmup, and bad schedules are refused. A fuzz run outside the suite saved 1,800 random models, damaged the files (bit flips, overwritten bytes, cuts) and loaded them 7,200 times as checkpoints and 7,200 times partially into other random models, then trained what loaded, without a crash. Before stored tensor sizes were checked against the layers' configurations, 2 of the 6 runs crashed;
  - image augmentation: one image transformed from C equals the library's bit for bit, and a shift moves every pixel. A batch augmented after `wotan_set_seed` equals the library's `augment_batch` under the same seed, as a new tensor, with the batch unchanged. Bad ranges and overlapping buffers are refused;
  - neural models of `ml_finance`: under the same seeds, the C results equal the library's bit for bit for:
    - DeepLOB: LOBSTER windows, normalisation, the inception block, the forward pass, and a training step with dropout;
    - N-BEATS (generic and interpretable) and PatchTST: forwards, losses, training steps and predictions;
    - a PPO agent on the trading environment: an episode cut off inside, a minibatch loss and the bootstrapped update;
    - GAE and categorical draws.

    The multi-asset environment made from C keeps its own copies of its inputs. Bad shapes, channels, actions and buffers are refused. A fuzz run outside the suite made random models and environments and called them about 34,000 times with random, often wrong, shapes, NaN inputs and actions out of range, without a crash;
  - training `ml_finance` models: under the same seeds, the C results equal the library's bit for bit for:
    - a deep hedger with variance and with CVaR: training steps, the evaluated P&L, and the hedging loss with its gradient;
    - a neural SDF: training steps, its series, pricing errors, values and loss;
    - a conditional autoencoder: training steps and fitted returns, with and without a constant premium;
    - TimeGAN: the generator, discriminator, supervised and moment losses, and the scaler.

    The Sharpe loss and the rank IC match too. Bad shapes and settings are refused, and so are a checkpoint loaded with another number of instruments than its network gives and losses called outside a scope. A fuzz run outside the suite called these functions about 21,000 times with random sizes, wrong shapes, NaN and infinite inputs, invalid risk measures and calls inside and outside scopes, without a crash;
  - the other `ml_finance` models: under the same seeds, the C results equal the library's bit for bit for:
    - CQL: the generated and rebuilt datasets, trading states, Q-values, and the loss with its gradient;
    - deep BSDE: the forward pass and the loss on seeded paths;
    - deep Heston calibration: the dataset and the forward pass;
    - the volatility forecasters: the feed-forward one, the recurrent one with each of the four sequence layers, and the ensemble;
    - the probabilistic forecaster: Gaussian, quantile and Student-t outputs and losses;
    - the sentiment analyzer: logits, probabilities, predictions and its BERT model.

    Bad shapes, actions, quantile levels, ids and settings are refused. A fuzz run outside the suite called these functions about 50,000 times. It covered random sizes, every sequence layer with random batches and steps, inputs stored in the wrong layout, NaN and infinite values, and ids out of range, without a crash;
  - feature importances and the orchestrator:
    - under the same seeds, MDA (with and without groups), SFI and MDI with forests and trees give the library's results bit for bit, under KFold, stratified, time-series and purged splitters;
    - a classifier of C callbacks gives the results of the same tree in the library, and each fitted model is freed once. A failing callback gives `WOTAN_STATUS_FAILED`;
    - three orchestrator days give the library's decisions, quotes and state.

    Splitters the library would stop on, bad groups, NaN labels, and orchestrator arrays shorter than the state's assets are refused. A fuzz run outside the suite made about 84,000 calls, about 2,000 of them complete importance runs. It used random splitters of every kind, random data with NaN and infinite values, zero weights, callbacks that fail or write NaN, and orchestrator days with NaN, infinite and zero inputs and wrong lengths, without a crash;
  - asset graphs: the correlation adjacency equals the library's bit for bit. A graph-attention forecaster cross-validated from C gives the library's fold results under the same seed, with the default embargo (which leaves the middle fold without training windows) and a given one. A single asset, bad shapes, splits and heads are refused. A fuzz run outside the suite made about 5,000 calls, 2,400 of them on mostly valid inputs. About 1,200 complete cross-validations ran on data with NaN, infinite and constant values, without a crash;
  - dates and the other new argument types: under the same seeds or inputs, these give the library's results:
    - business days under TARGET, US and joint calendars, adjustments, advances, IMM and Easter dates, day counts and year fractions;
    - a schedule read back from its handle;
    - swap conventions passed as a struct holding periods (spot dates, dated swaps) and a curve bootstrapped on dates;
    - complex functions, Sobol points with 64-bit seeds and a rolling volatility returned as an array;
    - rate curves of all three kinds, including a C discount function.

    Invalid dates, calendar bits, curve kinds, enums inside structs, short arrays and Sobol points past the sequence's end are refused. A fuzz run outside the suite made about 167,000 calls with random dates (the zero date, invalid ones, years 1 and 9999), calendars, conventions, schedules, quotes, rate curves and Hull-White pricer arguments, without a crash or a hang;
  - bonds, inflation and backtests: under the same inputs, these give the library's results:
    - a dated bond holding a schedule handle (clean price, yield, cashflows, a price on a curve);
    - a CPI index made from C with a bootstrapped zero inflation curve (fixings, a swap's fair rate, a linker's price);
    - backtests with C strategies: the library's SMA crossover plus a limit order, and inverse-volatility weights every 10 bars.

    A bond without a schedule, months that are not consecutive firsts of the month, stale contexts, unknown symbols, intrabar fills without OHLC columns, a fast period above the slow one, a zero rebalancing period and a failing strategy are refused. A fuzz run outside the suite made about 60,000 calls. It used random bonds and schedules, CPI indices, inflation bootstraps, swaps with zero dates, and backtests whose C strategies called every context function with random symbols, periods and prices, without a crash or a hang;
  - Bayesian models as callbacks: SMC, LOO moment matching, power-scaling sensitivity, sequences and moment matching, SBC and k-fold cross-validation of models written as C callbacks give the library's results bit for bit, and SMC's log evidence matches the closed form. Conjugate updates and HDIs of `stats` distributions match. Missing callbacks, draws and log likelihoods of the wrong size, a third power-scaling component, zero simulations and out-of-range folds are refused. A fuzz run outside the suite made about 19,000 calls with callbacks that return NaN, infinities or NULL, random dimensions, draws, folds and options, and the models of small GLM fits, without a crash;
  - Bayesian GLMs, multivariate regression and tensor models: GLMs with varying slopes, offsets, priors, smooth terms, a modelled sigma, zero inflation, censoring and an empty category, GLMs and multivariate regressions of DataFrame columns, prior draws, saved fits, predictions of new rows and groups, and the parameter names equal the library's bit for bit. So do the log densities of six kinds of model with their gradients, a hierarchical tensor model with its NUTS draws from four parallel chains, every `lp_` function with its gradients, PSIS, model weights and the median probability model. Wrong sizes, categories, enums, another fit's design, calls outside a graph scope and models that fail are refused or give NaN. A fuzz run outside the suite made about 10 million calls with random data (also NaN, infinite and huge values), options, columns, groups, tensors and layouts without a crash or a hang;
  - analytics windows and fitted parameters: rolling aggregations of Float, Int, Bool and String columns (one and several at once, centred, with a second column, over a window longer than the frame), the EWM columns, rolling and EWM PCAs, the covariance and PCA transforms of nested arrays, VAR impulse responses and GARCH error quantiles give the library's results bit for bit, and the fitted parameters of GARCH and Holt-Winters fits read back. Duplicate names, missing or mistyped columns, alpha outside (0, 1], uneven rows and horizons whose size would overflow are refused. A fuzz run outside the suite made 704,000 calls with random frames, aggregators, windows and arrays without a crash;
  - model selection: splitter folds, the eleven built-in evaluators of one fold, cross-validation, grid search (a C evaluator, the generated `grid_search_ridge`, a splitter) and random search (a C sampler of candidates, the built-in ridge and tree searches with C samplers) give the library's results bit for bit, as do the train/test split, Fama-MacBeth, log loss, the classification report, tree and k-means statistics and GMM selection. Labels a fold cannot be fitted on, NaN labels for k-NN, samplers drawing invalid parameters and bad indices are refused. A fuzz run outside the suite made 146,000 calls with random data, labels, parameters, indices and splitters without a crash;
  - the hand-written part of `stats`: Kolmogorov-Smirnov, Cramér-von Mises and probability plots for all 29 distributions, fits, the bootstrap and permutation tests with a C statistic (also in parallel), stratified 2 x 2 tables, MANOVA, Box's M, ICC, survival from DataFrames, spline bases, `lowess`, `loess_smooth`, GAM terms, `nls` with a C curve, Jacobian and bounds, and the summaries equal the library's bit for bit; wrong lengths, enum values, parameter counts, negative counts and out-of-range sizes are refused. A fuzz run outside the suite made about 108,000 calls with NaN, infinities, extreme parameters and wrong sizes without a crash or an endless loop;
  - C callbacks: L-BFGS and Nelder-Mead on Rosenbrock's function, a root, and least squares of a curve with user data (also checked against scipy), `out_ok = 0`, and a NULL callback;
  - every error path and the versioning of options structs.

## 12. Limits

- **Platforms.** Built and tested on Windows x64 only. Linux and macOS builds should need only the output name, but have not been tried.
- **Coverage.** All of `stats` but its frees, all of `finance` but its frees and three procedures (363 generated, the rest hand-written), 126 of `analytics`'s 206 (114 generated, 12 hand-written), all of `bayes` but its frees and `laplace_normal` (162 generated, 95 hand-written), 88 of `linalg`'s 112, 39 of `optimize`'s 50, 186 of `ml`'s 274 (156 generated, 30 hand-written) and all of `behavioral_finance` but its frees and one internal objective (82 generated, 5 hand-written), 243 of `ml_finance`'s 286 (151 generated, 92 hand-written) and all of `plot` but its frees and `png_write_chunk` (35 generated, 30 hand-written); `-- -list` names the rest.

  In `finance`, three procedures are left out. Two work on maps: `context_get_prices` (read the prices one symbol at a time with `wotan_finance_context_get_price`) and `portfolio_update`. The third, `discount_fn_yield_curve`, adapts a curve to an Odin callback; the C functions take a `wotan_finance_rate_curve`. In `analytics`, they are mostly the Kalman filters of a fixed-size state and the extended and unscented ones (generic in Odin; the scalar Kalman filters are wrapped), the per-type procedures that `rolling_apply` dispatches to, the aggregator constructors (`make_ewm_*`: fill a `wotan_core_aggregator` instead) and the objectives of the ARIMA and GARCH optimizers.

  In `bayes`, `laplace_normal` is left out: it returns the mode and covariance that the Laplace result has accessors for.

  In `ml_finance`, the procedures left out are frees and internals whose work other functions do: `decision_free`, `event_study_result_free` and `timegan_scaler_free` (their results come as copies), `env_reset` and `env_step` (each environment's `_reset` and `_step`), and `new_trading_env` (`wotan_ml_finance_trading_env_new`).

  In `ml`, those left out are the primitives of the binary model files (`read_f64`, `write_matrix`, the model readers and writers; the models' own save and load functions are wrapped) and the frees of results that C frees through its handles.

  In `finance` and `analytics`, `johansen_test` is in `EXCLUDE`: it panics on collinear series, which only the test itself finds.

  In `linalg`, those left out are generic (`matmul` on fixed-size matrices), factor into packed layouts or work on such factors (`qr_factor`, `qr_qty`, `band_chol_solve`), panic on a matrix that is not positive definite (`cholesky`; `cholesky_try` reports it), or return a struct holding other types (`lstsq`).

  In `optimize`, the procedures left out take a matrix (`optimizer_*_step_mat`). Options fields that are callbacks, such as the analytic Jacobian of `least_squares` and the `stop` test of `newton_minimize`, are not in the C structs, so Wotan's defaults apply (central differences, no early stop).

  Of the other packages, the interface has DataFrames and their files, and of `tensor` the graph, back-propagation, scopes, the ops and the layers (hand-written). Left out are the GPU backend and the in-place writes of a key-value cache (`tensor_write_steps`). Of `nn`, the interface has Sequential models with every layer kind, the optimizers, parameter files and losses (hand-written); GPT models with their key-value cache and sampling, BERT models, VAEs, GANs and MLPs, the GPT-2, WordPiece and time-series tokenizers, layers used on their own, positional encodings, cross-attention and Transformer decoder blocks, checkpoints, Adam steps on a learning-rate schedule and image augmentation: all of `nn`.

  In `plot`, `png_write_chunk` is left out: it writes to an open Odin file. The charts write to a path only; for a PNG in memory, draw the chart yourself ([Charts of your own](#charts-of-your-own-from-c)) or read the file back.
- **Crashes instead of errors.** Inputs are checked at the boundary (with `PRECHECKS` where a procedure would panic), and neither the sweep nor long runs of calls of `finance`, `behavioral_finance`, `analytics`, `ml`, `ml_finance` and `stats` with random arguments (sizes, orders, dates, missing columns, handles of other calls) leave a known crash. A bug in Wotan that asserts or indexes out of bounds would still end the calling process, as it ends an Odin program. Functions that take a handle check the handle, but the sweep tried them with valid handles and mismatched data only for DataFrames, the main handles of `bayes` and those of the six packages above.
- **Large models take time.** The limits on sizes keep a call from exhausting the memory, not from being slow. An ARIMA model may have up to 2000 states, and the cost of its likelihood grows steeply with their number: a fit with a season of a few hundred can take many minutes. Support vector machines stop after 10 million updates when `max_iter` is 0 or negative, which takes a few seconds per fit when the classes overlap and `C` is large; grid searches multiply that. Counts of trees, estimators, starts, iterations and epochs of the `ml` and `ml_finance` fits are at most 2^24. The networks of `ml_finance` have at most 1024 hidden layers, and 2^28 values per weight matrix and in all hidden layers together.
- **Image size.** Charts and images are at most 16384 pixels a side (`PLOT_MAX_SIDE`), checked against the config after its defaults; `plot` does not report an allocation that fails, so a larger image is refused at the boundary. The pairs plot draws a panel of at least 200 pixels per coordinate, so it takes at most 79 coordinates, and the forest and interval plots, which grow with their rows, take a few hundred. Charts write nothing (`out_result` 0) for more than 1,000,000 bins or evaluation points.
- **Output on stderr.** The CSV reader prints the reason a file cannot be read to stderr, besides returning `WOTAN_STATUS_FAILED`.
- **Extreme parameters take time.** The distribution functions of beta, F, t and binomial type need about √(largest parameter) steps, the beta-binomial n steps, and the noncentral ones √nc sums: with parameters of 1e12 or more a call can take seconds, and a quantile makes several.
- **Memory of the thread pool.** Each worker thread keeps about 4 MB of scratch memory. After the first parallel call on a machine with 16 logical processors the process holds about 70 MB more. `wotan_set_max_threads(1)` avoids the pool.
- **Callbacks in Python** run one at a time because of the GIL (section 9).

## 13. Quick reference

**Library**

| Function | Purpose |
|---|---|
| `wotan_api_version()` | the interface version of the loaded library |
| `wotan_last_error()` | the message of the last failure on this thread |
| `wotan_set_max_threads(n)` | cap Wotan's worker threads (0 = all, 1 = serial) |
| `wotan_set_seed(seed)` | seed this thread's random numbers (0 = random seeds) |
| `wotan_array_f64_data(a, &len)`, `wotan_array_f64_free(a)` | an array of doubles a function returned (also `_i64`, `_u8`) |
| `wotan_matrix_f64_data(m, &rows, &cols)`, `wotan_matrix_f64_free(m)` | a matrix a function returned, row-major |

**Generated (`stats`)**: search `wotan.h` for a procedure's name.

| Function | Purpose |
|---|---|
| `wotan_stats_<procedure>(...)` | one per procedure of the [statistics guide](stats_guide.md) |
| `wotan_stats_<options>_init(&o)` | defaults for an options struct |
| `wotan_stats_<result>_get_<field>(h, ...)` | a field of a handle |
| `wotan_stats_<result>_count_<field>(h)` | the length of an array field read element by element |
| `wotan_stats_<result>_get_<field>_<subfield>(h, i, ...)` | a field of row `i` of an array of rows |
| `wotan_stats_<result>_free(h)` | free a handle |
| `wotan_stats_bootstrap(samples, lens, n, statistic, data, &o, &out, &dist)`, `_permutation_test(...)` | resampling with your statistic |
| `wotan_stats_nls(y, n, model, start, k, names, k, data, &o, &fit)` | fit your curve; `_nls_prediction`, `_nls_summary` |
| `wotan_stats_ks_test_one_sample(x, n, dist, params, k, ...)`, `_fit`, `_prob_plot` | a distribution by its constant and parameters |
| `wotan_stats_spline_basis_new(kind, x, n, &o, &basis, &design)`, `_spline_basis_predict` | B-spline and natural spline bases |
| `wotan_stats_<model>_summary(fit, buf, len)` | the printed table of a model; returns the text's length |

**Charts (`plot`)**

| Function | Purpose |
|---|---|
| `wotan_plot_<chart>_png(..., path, &cfg, &ok)` | a finished chart as a file; `&cfg` NULL = the default look |
| `wotan_plot_plotconfig_init(&cfg)`, `wotan_plot_config_resolve(&cfg, &out)` | a config; its defaults filled in |
| `wotan_plot_image_new(w, h, &img)`, `_image_clear`, `_image_get_pixels` / `_set_pixels`, `_image_free` | an RGBA image |
| `wotan_plot_image_save_png(img, path, &ok)`, `_image_encode_png(img, &bytes)` | a PNG file, its bytes |
| `wotan_plot_axes_setup(img, &cfg, xmin, xmax, ymin, ymax, &opts, &ax)`, `_axes_free` | lay out axes |
| `wotan_plot_axes_draw_grid` / `_draw_frame(ax, img)`, `_axes_draw_legend(ax, img, entries, n, xs, ys, lens, k)` | grid, frame and texts, legend |
| `wotan_plot_axes_px(ax, x)` / `_py(ax, y)`, `_axes_to_pixels(ax, xs, ys, n, px, py)` | data to pixels |
| `wotan_plot_axes_get_layout(ax, &l)`, `_get_xticks` / `_yticks` / `_xlabels` / `_ylabels` / `_xoffset` / `_yoffset` | what was laid out |
| `wotan_plot_coverage_new(ax, w, h, &cv)`, `_cov_segment` / `_cov_disc` / `_cov_polyline`, `_cov_flush(img, cv, r, g, b, a)` | anti-aliased shapes |
| `wotan_plot_fill_rect_clipped(ax, img, x0, y0, x1, y1, r, g, b, a)` | a bar |
| `wotan_plot_draw_string(img, size, bold, x, y, text, r, g, b, a, h_align, v_align, &width)`, `_text_width`, `_font_get`, `_font_glyph` | text |
| `wotan_plot_nice_ticks`, `_format_ticks`, `_format_ticks_offset` | tick positions and labels |
| `wotan_plot_zlib_compress`, `_png_filter_rows`, `_crc32_checksum` / `_crc32_update` | the encoder's parts |

**DataFrames and files**

| Function | Purpose |
|---|---|
| `wotan_core_dataframe_new(&df)`, `wotan_core_dataframe_free(df)` | an empty DataFrame; free one |
| `wotan_core_dataframe_add_f64` / `_add_i64` / `_add_bool` / `_add_string(df, name, values, n)` | add a column (copied) |
| `wotan_core_dataframe_rows(df)`, `_cols(df)` | its size |
| `wotan_core_dataframe_column_name(df, j, buf, len)`, `_column_type(df, name)` | describe a column |
| `wotan_core_dataframe_get_f64` / `_get_i64(df, name, out, out_len)` | copy a column |
| `wotan_core_dataframe_get_string(df, name, row, buf, len)`, `_is_null(df, name, row)` | one cell as text; is it missing? |
| `wotan_importer_csv_load(path, &df)`, `_csv_load_with(path, sep, types, n, null_tokens, n, &df)`, `_csv_load_from_string(text, ...)` | read CSV |
| `wotan_importer_xlsx_load(path, sheet, &df)`, `_xlsx_sheet_names(path, &list)` | read Excel |
| `wotan_importer_json_load` / `_jsonl_load(path, null_tokens, n, &df)` | read JSON, JSON Lines |
| `wotan_importer_html_load(path, index, id, &df)`, `_html_load_from_string(html, &df)` | read an HTML table |
| `wotan_importer_parquet_load(path, &df)`, `_parquet_load_columns(path, columns, n, &df)` | read Parquet |
| `wotan_importer_parquet_info_read(path, &info)`, `wotan_importer_parquet_info_*` | a Parquet file's footer |
| `wotan_exporter_csv_save(df, path)`, `_csv_save_with(df, path, sep)`, `_csv_string(df, sep, buf, len)` | write CSV |
| `wotan_exporter_xlsx_save` / `_json_save` / `_jsonl_save` / `_html_save(df, path)` | write Excel, JSON, JSON Lines, HTML |
| `wotan_exporter_parquet_save(df, path)`, `_parquet_save_with(df, path, compression, level, row_group_rows, dictionary)` | write Parquet |
| `wotan_string_list_count` / `_get` / `_free` | a list of texts (sheet names) |
| `wotan_array_array_f64_count` / `_row` / `_free` | rows of arrays (a signal per asset) |
| `wotan_<pkg>_<s>_array_count` / `_get` / `_free` | an array of structs (`wotan_ml_finance_triplebarrierlabel_array`) |

**Hand-written**

| Function | Purpose |
|---|---|
| `wotan_bayes_sample_options_init(o)` | defaults for `wotan_bayes_sample_options` |
| `wotan_bayes_sample(f, user, dim, options, &h)` | MCMC on your log density → `wotan_bayes_sample_result` handle |
| `wotan_bayes_sample_summary(h, j, prob, &s)` | mean, sd, intervals, MCSE, ESS, R-hat of coordinate `j` |
| `wotan_bayes_glm_options_init(o)` | defaults for `wotan_bayes_glm_options` |
| `wotan_bayes_glm(x, y, n, p, family, options, &h)` | a Bayesian GLM sampled by NUTS → `wotan_bayes_bayes_glm` handle |
| `wotan_bayes_glm_from_df(df, response, terms, n, family, df_options, options, &h, &design)` | the same from DataFrame columns, with a design for names and new rows |
| `wotan_bayes_glm_param_names(h, design, &names)` | the parameters' names (`design` may be NULL) |
| `wotan_bayes_glm_design_new(design, df, set, n, fitted_rows, &x, &new, &rows)` | the data of other rows for `wotan_bayes_bayes_glm_predict` |
| `wotan_bayes_glm_new_data_new(m, rows, &new)` | the same from arrays |
| `wotan_bayes_glm_prior`, `_glm_load`, `_glm_model_new` | prior draws, a saved fit, the model alone |
| `wotan_bayes_mvreg_from_df`, `_mvreg_predict_df`, `_mvreg_predict`, `_mvreg_mean` | multivariate regression of DataFrame columns, predictions |
| `wotan_bayes_glm_log_density`, `_mvreg_`, `_arma_`, `_garch_`, `_dlm_`, `_gp_log_density` | a model's log density as a callback (`data`: the model) |
| `wotan_bayes_tensor_problem_new(model, data, layout, &problem)` | a log density written with tensor operations; sample `wotan_bayes_tensor_log_density` with it |
| `wotan_bayes_lp_<name>`, `wotan_bayes_lp_<name>_pointwise` | log densities as tensor operations |
| `wotan_bayes_psis`, `wotan_bayes_loo_model_weights`, `wotan_bayes_sample_chains` | Pareto-smoothed importance sampling, model weights, a coordinate's draws per chain |

**Generated, on the handles of these two**

| Function | Purpose |
|---|---|
| `wotan_bayes_sample_result_get_chains` / `_get_draws` / `_get_dim(h)` | the shape of the draws |
| `wotan_bayes_sample_result_get_samples(h, &len)` | the draws, `[(c * draws + i) * dim + j]` (borrowed) |
| `wotan_bayes_sample_result_get_divergences(h)` | NUTS divergent transitions |
| `wotan_bayes_sample_result_free(h)` | free the handle |
| `wotan_bayes_bayes_glm_get_q(h)`, `_get_slope_index(h)` | parameters per draw, where the slopes start |
| `wotan_bayes_bayes_glm_get_draws(h, &len)` | the draws, `[s * q + j]` (borrowed) |
| `wotan_bayes_bayes_glm_get_summary(h, j, &s)` | the summary of parameter `j` |
| `wotan_bayes_bayes_glm_mean(h, x_new, p, group, ..., &a)` | draws of the mean response at `x_new` (array handle) |
| `wotan_bayes_bayes_glm_free(h)` | free the handle |

**Tensors**

| Function | Purpose |
|---|---|
| `wotan_tensor_new(data, n, rows, cols, requires_grad, &t)`, `_new_4d` | a leaf |
| `wotan_tensor_<op>(a, [b,] ..., &out)` | an op or layer: a new node of the graph |
| `wotan_tensor_backward(root)`, `_backward_with_grad(root, g, n)` | back-propagation |
| `wotan_tensor_values` / `_grad(t, out, len)`, `_set_values(t, data, n)`, `_item(t, &v)` | read and write values, read gradients |
| `wotan_tensor_rows` / `_cols` / `_numel(t)`, `_shape(t, out4)` | the matrix and the logical shape |
| `wotan_tensor_zero_grad(t)`, `_detach(t, &out)` | reset a gradient, copy without one |
| `wotan_tensor_scope_new()`, `_begin(s, no_grad)`, `_end(s)`, `_free(s)` | one arena per graph |
| `wotan_tensor_free(t)`, `wotan_tensor_free_graph(roots, n)` | free a leaf, free the op results of graphs |

**Neural networks**

| Function | Purpose |
|---|---|
| `wotan_nn_sequential_new()`, `_add_<layer>(m, ...)`, `_free(m)` | build a model |
| `wotan_nn_sequential_forward(m, x, &out)` | run it (each layer's input checked) |
| `wotan_nn_sequential_set_training(m, on)`, `_set_frozen(m, start, end, on)` | modes, freezing |
| `wotan_nn_sequential_parameters(m, all, &list)`, `wotan_tensor_list_count` / `_get` / `_free` | the parameters |
| `wotan_nn_adam_new(lr, b1, b2, eps, wd, &o)`, `wotan_nn_sgd_new(lr, momentum, wd, nesterov, &o)` | optimizers |
| `wotan_nn_<opt>_add_param` / `_step` / `_zero_grad` / `_set_learning_rate` / `_clip_grad_norm` / `_free` | training |
| `wotan_nn_sequential_add_to_adam` / `_add_to_sgd(m, o)` | register a model |
| `wotan_nn_save_parameters` / `_load_parameters(path, params, n, adam, &ok)` | parameter files |
| `wotan_nn_gaussian_nll_loss`, `_student_t_nll_loss`, `_quantile_loss` | probabilistic losses |
| `wotan_nn_gpt_new(vocab, d, heads, d_ff, layers, max_seq, ..., &g)`, `_free(g)`, `_config(g, ...)` | a GPT model |
| `wotan_nn_gpt_forward(g, ids, mask, n, training, &logits)`, `_forward_aux(..., &logits, &aux)` | logits in the graph (training) |
| `wotan_nn_gpt_cache_new(g, batch, &c)`, `_forward_cached(g, c, ids, &logits)`, `wotan_nn_gpt_cache_reset` / `_length` / `_free` | generation through the key-value cache |
| `wotan_nn_gpt_sample_temperature` / `_top_k` / `_top_p(logits, n, ..., &token)` | the next token |
| `wotan_nn_gpt_parameters`, `_add_to_adam` / `_add_to_sgd`, `_set_frozen_all` / `_set_frozen_blocks`, `_replace_output_head` | training and fine-tuning |
| `wotan_nn_gpt_save(g, path, &ok)`, `wotan_nn_gpt_load(path, use_flash, &g)` | model files |
| `wotan_nn_bpe_load(vocab, merges, max_len, &t)`, `_train(texts, n, vocab_size, specials, k, min_freq, max_len, &t)`, `_save`, `_free` | a GPT-2 tokenizer |
| `wotan_nn_bpe_encode(t, text, &ids)`, `_decode(t, ids, n, buf, len, &len)` | text to ids and back |
| `wotan_nn_bpe_token_to_id`, `_id_to_token`, `_info` | the vocabulary |
| `wotan_nn_bpe_tokenize_batch(t, texts, n, special, pad_to_longest, &ids, &mask)` | a padded batch of ids for a GPT model |
| `wotan_nn_bert_new(vocab, d, heads, d_ff, layers, max_seq, flash, dropout, &b)`, `_free`, `_config` | a BERT model |
| `wotan_nn_bert_forward(b, ids, segments, training, &mlm_or_NULL, &cls)` | MLM and classifier logits in the graph |
| `wotan_nn_bert_parameters`, `_add_to_adam` / `_add_to_sgd`, `_set_frozen_all` / `_set_frozen_blocks`, `_replace_head`, `_set_layer_norm_eps` | training and fine-tuning |
| `wotan_nn_bert_save(b, path, &ok)`, `wotan_nn_bert_load(path, use_flash, &b)` | model files |
| `wotan_nn_wordpiece_load(vocab, max_len, lowercase, &t)`, `_free`, `_info` | a WordPiece tokenizer |
| `wotan_nn_wordpiece_encode`, `_decode(..., skip_special, buf, len, &len)`, `_token_to_id`, `_id_to_token` | text to ids and back |
| `wotan_nn_wordpiece_tokenize_batch(t, texts, pairs_or_NULL, n, pad_to_longest, &ids, &segments, &mask)` | a padded batch for BERT |
| `wotan_nn_vae_new(input, hidden, latent, &v)`, `_encode(v, x, &mu, &log_var)`, `_reparameterize(mu, log_var, &z)`, `_decode(v, z, &x)` | a VAE |
| `wotan_nn_generator_new(noise, hidden, data, &g)`, `_forward(g, noise, &x)`; `wotan_nn_discriminator_new(data, hidden, &d)`, `_forward(d, x, sigmoid, &p)` | a GAN |
| `wotan_nn_mlp_new(sizes, n, activation, &m)`, `_forward(m, x, drop_prob, training, &y)` | an MLP |
| `wotan_nn_<vae / generator / discriminator / mlp>_parameters`, `_free`; `_save` / `_load` (not the MLP) | parameters, files |
| `wotan_nn_ts_tokenizer_new(n_tokens, low, high, context, eos, n_special, pad, eos_id, &t)`, `_info`, `_free`; `wotan_nn_ts_scale` | a time-series tokenizer |
| `wotan_nn_sequential_layer_kind` / `_layer_parameters(m, i, ...)`, `wotan_nn_sequential_remove_last(m)` | a model's layers |
| `wotan_nn_sequential_layer_forward(m, i, x, &y)`, `_forward_state(..., h_0, c_0, &y)`, `_forward_masked(..., key_padding, n, mask, n, &y)`, `_forward_graph(..., adjacency, &y)`, `_forward_moe(..., &y, &aux)` | layer i on its own |
| `wotan_nn_causal_mask(seq, out, n)`; `wotan_nn_positional_encoding_new` / `_forward` / `_free` | masks, positional encodings |
| `wotan_nn_cross_attention_new(d, heads, flash, &a)`, `_forward(a, q, enc, &y)`; `wotan_nn_decoder_block_new(d, heads, d_ff, flash, &b)`, `_forward(b, dec, enc, mask, n, &y)`; `_parameters`, `_free` | cross-attention, decoder blocks |
| `wotan_nn_save_checkpoint(m, adam, path, epoch, &ok)`, `wotan_nn_load_checkpoint(path, &m, &adam, &epoch)`, `wotan_nn_sequential_load_partial(m, path, &loaded, &skipped)` | checkpoints |
| `wotan_optimize_lr_cosine` / `_linear_decay` / `_step_decay` / `_constant(..., &s)`, `wotan_optimize_lr_schedule_at`, `wotan_nn_adam_step_scheduled(adam, &s, step)` | learning-rate schedules |
| `wotan_nn_affine_transform_image(img, n, w, h, angle, tx, ty, scale, out, n)`, `wotan_nn_augment_batch(batch, rotation, translation, scale_range, &out)` | image augmentation |
| `wotan_ml_finance_deeplob_new` / `_forward` / `_add_to_adam`, `_deeplob_lobster_windows`, `_deeplob_norm_fit` / `_apply` | DeepLOB |
| `wotan_ml_finance_nbeats_` / `_patchtst_forward`, `_train_step(m, x, y, [channels, n,] adam, &loss)`, `_predict`, `_parameters` | N-BEATS, PatchTST |
| `wotan_ml_finance_ppo_agent_select_action` / `_value` / `_update`, `_rollout_buffer_add`, `_trading_env_new` / `_reset` / `_step`, `_multi_asset_env_reset` / `_step` | PPO and environments |
| `wotan_ml_finance_deep_hedger_add_to_adam` / `_train_step(h, paths, payoffs, adam, &loss)`, `_deep_hedging_evaluate(h, paths, payoffs, &pnl, &spot)`, `_compute_hedging_loss` | deep hedging |
| `wotan_ml_finance_neural_sdf_add_to_adam` / `_train_step(m, z, r, adam, &loss)` / `_series` / `_evaluate` / `_values` / `_loss` | neural SDF |
| `wotan_ml_finance_ca_add_to_adam` / `_train_step` / `_fitted`, `wotan_ml_finance_timegan_generator_loss` / `_discriminator_loss` / `_parameters` / `_scaler_fit` | conditional autoencoder, TimeGAN |
| `wotan_ml_finance_cql_network_forward` / `_add_to_adam`, `_cql_loss`, `wotan_ml_finance_deep_bsde_bs_loss` / `_add_to_adam` | CQL, deep BSDE |
| `wotan_ml_finance_deep_heston_calibrator_forward` / `_add_to_adam`, `_generate_heston_calibration_dataset` | deep Heston calibration |
| `wotan_ml_finance_lstm_volatility_forecaster_new` / `_forward`, `_ensemble_volatility_new`, `_prob_forecaster_new` / `_forward` / `_loss` | volatility and probabilistic forecasters |
| `wotan_ml_finance_analyze_text`, `_sentiment_probabilities` / `_predict`, `_sentiment_analyzer_get_bert` | sentiment |
| `wotan_ml_finance_rf_importance_model` / `_dt_importance_model` / `_importance_model_new(fit, predict_proba, free, user, &m)`, `_mda_importance` / `_sfi_importance(m, X, rows, cols, y, n, &cv, ...)`, `_mdi_importance(forest, ...)` | feature importance |
| `wotan_ml_finance_orchestrator_init`, `_orchestrator_step(state, ..., &decision, weights, trades, bids, asks, n)`, `_orchestrator_mark_to_market` | orchestrator |
| `wotan_ml_finance_compute_correlation_adjacency(features, assets, steps, &adj)`, `_gat_cross_val_score(features, targets, n_splits, ..., results, n_splits)` | asset graphs |
| `wotan_core_date`, `wotan_finance_is_business_day(cal, d, &ok)`, `_calendar_adjust` / `_advance`, `_year_fraction`, `_make_schedule`, `_bootstrap_yield_curve_dated` | dates, calendars, dated curves |
| `wotan_finance_rate_curve{kind, rate, curve, fn, user_data}` | the initial curve of the Hull-White and G2++ pricers |
| `wotan_finance_backtest_run(df, symbols, n, strategy, user, capital, commission, slippage, rf, intrabar, &r)`, `_backtest_portfolio_run`, `wotan_finance_context_*`, `_backtest_result_get_summary` / `_get_fill` | backtests |
| `wotan_finance_optionchain_new`, `_calibrate_sdf_linear` / `_power_utility` / `_quadratic` / `_exponential` / `_multifactor_2d` / `_4d(..., &sdf, &fit)`, `_plot_sdf_surface_2d` | stochastic discount factors ([Calibration, portfolios and differentiable prices](#calibration-portfolios-and-differentiable-prices-from-c)) |
| `wotan_finance_portfolio_metrics`, `_efficient_frontier(mu, n, cov, rf, points, &h)` / `_get` / `_get_weights`, `_constrained_minimize(n, f, grad, user, &limits, init, max_iter, tol, &w)` | portfolios |
| `wotan_finance_cos_option_prices(cf, user, strikes, n, ...)`, `_mc_compute_crn_delta_gamma`, `_price_payoff_continuous` | prices from callbacks |
| `wotan_finance_black_scholes_price(S, K, T, r, sigma, type, &prices)`, `_hull_white_caplet_price_tensor`, `_hull_white_2f_caplet_price_tensor` | option prices as tensors |
| `wotan_finance_price_convertible_bond`, `_price_cds_index_intrinsic`, `_create_payer_swap`, `_datedswap_set_current_fixing` / `_set_overnight_fixings` | convertibles, CDS indices, swaps |
| `wotan_finance_cpi_index_new` / `_set_curve` / `_free`, `_bootstrap_zero_inflation_curve`, `_dated_bond_*`, `_inflation_linked_bond_*` | inflation and dated bonds |
| `wotan_bayes_smc_model_new(&callbacks, &m)` / `_glm_smc_model`, `wotan_bayes_smc(m, dim, &options, &r)`, `_loo_moment_match`, `_powerscale_*_model`, `_sbc`, `_kfold` | Bayesian models as callbacks |
| `wotan_analytics_rolling_apply_many(&win, aggs, n, &df)`, `_rolling_apply`, `_ewm_*_column`, `_rolling_pca`, `_ewm_pca`, `_var_irf` | rolling windows over a DataFrame, PCAs per row, impulse responses ([Rolling windows over a DataFrame](#rolling-windows-over-a-dataframe)) |
| `wotan_ml_cross_val_score(..., evaluator, data, ...)`, `_cross_val_score_cv`, `_grid_search(_cv)`, `_random_search(_cv)`, `_random_search_<model>`, `_<model>_cv_evaluator`, `_cv_make_folds`, `_train_test_split` | model selection with evaluators and samplers written in C ([Model selection](#model-selection)) |
| `wotan_nn_ts_encode` / `_encode_context` / `_decode`, `wotan_nn_ts_encode_batch(t, series, lens, n, &ids, &mask, &scales)` | values to tokens and back |
| `wotan_ml_finance_token_forecaster_new` / `_loss` / `_add_to_adam` / `_sample`, `wotan_ml_finance_tokenforecaster_free` | a token forecaster |

**Generated (`finance`)**

| Function | Purpose |
|---|---|
| `wotan_finance_compute_greeks(S, K, T, r, sigma, type, q, &g)` | price and Greeks of a European option |

**Rebuilding the interface**

| Command | Purpose |
|---|---|
| `odin run tools/capi_gen/cmd` | regenerate `gen_*.odin` and `wotan.h` |
| `odin run tools/capi_gen/cmd -- -check` | report whether they are current |
| `odin run tools/capi_gen/cmd -- -list` | also list what is left out, with the reason |
| `odin build capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll` | build the library |
