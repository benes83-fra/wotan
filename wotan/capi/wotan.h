/*
 * wotan.h: the C interface of wotan.
 *
 * Build the library with
 *     odin build wotan/capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
 * and link against wotan.lib (Windows) or wotan.so / wotan.dylib.
 *
 * Conventions:
 *   - Arrays are a pointer and a length; matrices are row-major.
 *   - Functions that can fail return a wotan_status; on failure
 *     wotan_last_error() gives the reason (per thread, valid until the next
 *     call on that thread).
 *   - Options structs start with struct_size. A zero field means the
 *     default, so zero the struct and set struct_size, or call its
 *     *_options_init function. Passing NULL gives all defaults.
 *   - Results that hold arrays are opaque handles, read through accessors
 *     and freed with their *_free function. Pointers returned by accessors
 *     are borrowed and stay valid until the handle is freed.
 *   - Booleans and enums are 32-bit integers.
 *   - Every function may be called from any thread.
 */
#ifndef WOTAN_H
#define WOTAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(WOTAN_STATIC)
#define WOTAN_API __declspec(dllimport)
#else
#define WOTAN_API
#endif

#define WOTAN_API_VERSION 1

typedef enum wotan_status {
    WOTAN_OK = 0,
    WOTAN_INVALID_ARGUMENT = 1,
    WOTAN_FAILED = 2
} wotan_status;

/* ---- Library ------------------------------------------------------------ */

/* The interface version of the loaded library; compare with WOTAN_API_VERSION. */
WOTAN_API int32_t wotan_api_version(void);
/* The reason the last failed call on this thread failed ("" after success). */
WOTAN_API const char *wotan_last_error(void);
/* Threads used by wotan's parallel loops: 0 = one per logical processor,
   1 = serial. Set it before calling other functions. */
WOTAN_API void wotan_set_max_threads(int32_t n);

/* ---- stats: t-tests ----------------------------------------------------- */

enum { WOTAN_TWO_SIDED = 0, WOTAN_LESS = 1, WOTAN_GREATER = 2 };

typedef struct wotan_mean_test {
    double statistic; /* t */
    double p_value;
    double df;
    double estimate;  /* the mean, or the difference of means x - y */
    double std_error;
    double ci_low;    /* one-sided alternatives leave one end infinite */
    double ci_high;
} wotan_mean_test;

/* Is the mean of x equal to mu? confidence 0 = 0.95. */
WOTAN_API wotan_status wotan_t_test_one_sample(const double *x, int64_t n, double mu,
                                               int32_t alternative, double confidence,
                                               wotan_mean_test *out);
/* Is mean(x) - mean(y) equal to mu? Welch's test, or Student's with equal_var. */
WOTAN_API wotan_status wotan_t_test_two_sample(const double *x, int64_t nx, const double *y,
                                               int64_t ny, double mu, int32_t equal_var,
                                               int32_t alternative, double confidence,
                                               wotan_mean_test *out);

/* ---- finance: Black-Scholes --------------------------------------------- */

typedef struct wotan_greeks {
    double price;
    double delta;
    double gamma;
    double vega;  /* per percentage point of sigma (dV/dsigma / 100) */
    double theta; /* per calendar day, the change as time passes (dV/dt / 365) */
    double rho;   /* per percentage point of r (dV/dr / 100) */
} wotan_greeks;

/* A European option on a non-dividend stock: S spot, K strike, T years,
   r continuous rate, sigma volatility; is_put 0 = call, 1 = put. */
WOTAN_API wotan_status wotan_black_scholes(double S, double K, double T, double r,
                                           double sigma, int32_t is_put, wotan_greeks *out);

/* ---- bayes: summaries --------------------------------------------------- */

typedef struct wotan_chain_summary {
    int64_t n;                    /* draws over all chains */
    double mean, sd, median;
    double lower, upper;          /* equal-tailed interval */
    double hdi_lower, hdi_upper;  /* highest-density interval */
    double prob;                  /* the intervals' probability */
    double mcse_mean, mcse_sd;
    double ess_bulk, ess_tail;
    double rhat;                  /* NaN for a single chain */
} wotan_chain_summary;

/* ---- bayes: MCMC on your own log density -------------------------------- */

/* The log density (up to a constant) at x[0 .. dim-1]. With has_gradient set,
   write the gradient into grad when grad is not NULL. Called from several
   threads at once (one per chain) unless serial is set. */
typedef double (*wotan_log_density)(const double *x, double *grad, int64_t dim, void *user);

enum { WOTAN_NUTS = 0, WOTAN_METROPOLIS = 1, WOTAN_SLICE = 2, WOTAN_VARIATIONAL = 3 };

typedef struct wotan_sample_options {
    int64_t struct_size;
    int32_t sampler;      /* WOTAN_NUTS (default) ... WOTAN_VARIATIONAL */
    int32_t chains;       /* 0 = 4 */
    int32_t warmup;       /* 0 = 1000, -1 = none */
    int32_t draws;        /* 0 = 1000 */
    int32_t has_gradient; /* the log density fills grad; otherwise central differences */
    int32_t serial;       /* run the chains one after another on the calling thread */
    uint64_t seed;        /* 0 = a random seed */
    double init_radius;   /* random starts uniform in (-r, r); 0 = 2 */
    const double *init;   /* NULL, or the start of every chain (dim values) */
} wotan_sample_options;

typedef struct wotan_sample_result wotan_sample_result;

WOTAN_API void wotan_sample_options_init(wotan_sample_options *o);
WOTAN_API wotan_status wotan_sample(wotan_log_density f, void *user, int64_t dim,
                                    const wotan_sample_options *options,
                                    wotan_sample_result **out);
WOTAN_API void wotan_sample_free(wotan_sample_result *h);
WOTAN_API void wotan_sample_dims(const wotan_sample_result *h, int64_t *chains,
                                 int64_t *draws, int64_t *dim);
/* chain c, draw i, coordinate j at [(c * draws + i) * dim + j]; borrowed */
WOTAN_API const double *wotan_sample_draws(const wotan_sample_result *h);
WOTAN_API int64_t wotan_sample_divergences(const wotan_sample_result *h);
/* coordinate j over all chains; prob 0 = 0.95 */
WOTAN_API wotan_status wotan_sample_summary(const wotan_sample_result *h, int64_t j,
                                            double prob, wotan_chain_summary *out);

/* ---- bayes: GLMs -------------------------------------------------------- */

enum {
    WOTAN_GAUSSIAN = 0, WOTAN_BINOMIAL = 1, WOTAN_POISSON = 2, WOTAN_NEGATIVE_BINOMIAL = 3,
    WOTAN_GAMMA = 4, WOTAN_STUDENT_T = 5, WOTAN_ORDINAL = 6, WOTAN_BETA = 7,
    WOTAN_EXPONENTIAL = 8, WOTAN_WEIBULL = 9, WOTAN_LOGNORMAL = 10,
    WOTAN_ZERO_INFLATED_POISSON = 11, WOTAN_ZERO_INFLATED_NEGATIVE_BINOMIAL = 12,
    WOTAN_HURDLE_POISSON = 13, WOTAN_HURDLE_NEGATIVE_BINOMIAL = 14, WOTAN_CATEGORICAL = 15
};

typedef struct wotan_bayes_glm_options {
    int64_t struct_size;
    int32_t chains;        /* 0 = 4 */
    int32_t warmup;        /* 0 = 1000, -1 = none */
    int32_t draws;         /* 0 = 1000 */
    int32_t serial;
    uint64_t seed;         /* 0 = a random seed */
    const double *trials;  /* binomial: n trials per row, or NULL (y in {0, 1}) */
    const double *offset;  /* n values added to the linear predictor, or NULL */
    const int64_t *groups; /* n group indices 0 .. G-1 for a varying intercept, or NULL */
} wotan_bayes_glm_options;

typedef struct wotan_bayes_glm_fit wotan_bayes_glm_fit;

WOTAN_API void wotan_bayes_glm_options_init(wotan_bayes_glm_options *o);
/* x: n x p predictors, row-major, without an intercept column; y: n values. */
WOTAN_API wotan_status wotan_bayes_glm(const double *x, const double *y, int64_t n, int64_t p,
                                       int32_t family, const wotan_bayes_glm_options *options,
                                       wotan_bayes_glm_fit **out);
WOTAN_API void wotan_bayes_glm_free(wotan_bayes_glm_fit *h);
/* draws over all chains; q parameters per draw (intercept first, the p slopes
   from slope_index, then the family's other parameters) */
WOTAN_API void wotan_bayes_glm_dims(const wotan_bayes_glm_fit *h, int64_t *draws, int64_t *q,
                                    int64_t *slope_index);
/* draw s, parameter j at [s * q + j]; borrowed */
WOTAN_API const double *wotan_bayes_glm_draws(const wotan_bayes_glm_fit *h);
WOTAN_API wotan_status wotan_bayes_glm_summary(const wotan_bayes_glm_fit *h, int64_t j,
                                               wotan_chain_summary *out);
/* The draws of the mean response at the p predictors x_new, into out (at
   least draws values). group: a fitted group, or -1 for a new one. Not for
   categorical fits or fits with zero-inflation, auxiliary or smooth predictors. */
WOTAN_API wotan_status wotan_bayes_glm_mean(const wotan_bayes_glm_fit *h, const double *x_new,
                                            int64_t p, int64_t group, double *out,
                                            int64_t out_len);

#ifdef __cplusplus
}
#endif

#endif /* WOTAN_H */
