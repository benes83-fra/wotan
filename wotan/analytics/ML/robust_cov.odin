package ML

import l "../../linalg"
import st "../../stats"
import "core:math"
import "core:mem"

// ============================================================================
// Robust standard errors for OLS (statsmodels OLS(...).fit(cov_type=…))
// ============================================================================
// Sandwich covariance V = (XᵀX)⁻¹ M (XᵀX)⁻¹ with
//   HC0: M = Σ e_i² x_i x_iᵀ                     (White)
//   HC1: HC0 · n / (n - k)
//   HC2: e_i² / (1 - h_i),  HC3: e_i² / (1 - h_i)²   (h_i = leverage)
//   HAC: Newey-West, M = Γ_0 + Σ_{j=1}^{L} (1 - j/(L+1)) (Γ_j + Γ_jᵀ),
//        Γ_j = Σ_t (x_t e_t)(x_{t-j} e_{t-j})ᵀ; optional · n/(n - k)
//   Cluster: M = Σ_g (Σ_{i∈g} x_i e_i)(…)ᵀ · G/(G-1) · (n-1)/(n-k)
// Inference as statsmodels: z-tests (normal) unless use_t, then t with
// df = n - k (clusters: G - 1); F = Wald test that all slopes (all coefficients
// except a constant column) are 0, divided by their number, ~ F(q, df).

CovType :: enum {
	NonRobust, // classical σ² (XᵀX)⁻¹ (ols_fit)
	HC0,
	HC1,
	HC2,
	HC3,
	HAC, // Newey-West
	Cluster,
}

RobustCovSpec :: struct {
	type:                  CovType,
	maxlags:               int, // HAC lags L (< 0: ⌊4 (n/100)^(2/9)⌋, statsmodels' default rule)
	hac_correction:        bool, // HAC: multiply by n/(n-k) (statsmodels use_correction, default off)
	groups:                []int, // Cluster: group label of every observation
	cluster_no_correction: bool, // Cluster: skip G/(G-1)·(n-1)/(n-k) (statsmodels use_correction=False)
	use_t:                 bool, // t / F with finite df instead of normal (statsmodels use_t)
}

// OLS fit with robust standard errors
ols_fit_robust :: proc(
	X: ^l.Matrix(f64),
	y: []f64,
	spec: RobustCovSpec,
	method: OLSMethod = .Cholesky,
	allocator: mem.Allocator = context.allocator,
) -> OLSResult {
	res := ols_fit(X, y, method, allocator)
	ols_set_robust_cov(&res, X, spec)
	return res
}

// Replace vcov / stderr / tvalues / pvalues / CIs / F of an OLS result (fitted
// on X) by the robust versions. β, residuals, R² and σ² are unchanged.
ols_set_robust_cov :: proc(res: ^OLSResult, X: ^l.Matrix(f64), spec: RobustCovSpec) {
	n, k := X.rows, X.cols
	if len(res.beta) != k || len(res.residuals) != n do panic("ols_set_robust_cov: res was not fitted on this X")
	if spec.type == .NonRobust do panic("ols_set_robust_cov: use ols_fit for the classical covariance")
	e := res.residuals

	// bread: (XᵀX)⁻¹ (pseudo-inverse if rank deficient, like statsmodels)
	XtX := l.xtx_simd(X, context.temp_allocator)
	defer l.matrix_free(&XtX)
	B := l.matrix_new(f64, k, k, context.temp_allocator)
	defer l.matrix_free(&B)
	_ols_inverse(&XtX, &B)

	// leverages for HC2 / HC3
	hat: []f64
	if spec.type == .HC2 || spec.type == .HC3 {
		hat = make([]f64, n, context.temp_allocator)
		for i in 0 ..< n {
			xi := X.data[i * k:(i + 1) * k]
			h := 0.0
			for a in 0 ..< k {
				s := 0.0
				for b in 0 ..< k {s += B.data[a * k + b] * xi[b]}
				h += xi[a] * s
			}
			hat[i] = h
		}
	}
	opts := st.Robust_Cov_Options {
		hac_correction = spec.hac_correction,
		groups         = spec.groups,
		cluster_adjust = .None if spec.cluster_no_correction else .Full,
	}
	switch spec.type {
	case .NonRobust:
	case .HC0:
		opts.type = .HC0
	case .HC1:
		opts.type = .HC1
	case .HC2:
		opts.type = .HC2
	case .HC3:
		opts.type = .HC3
	case .HAC:
		opts.type = .HAC
		if spec.maxlags >= 0 do opts.maxlags = spec.maxlags
	case .Cluster:
		opts.type = .Cluster
		if len(spec.groups) != n do panic("ols_set_robust_cov: need one group label per observation")
	}
	V, G, ok := st.sandwich_cov(B.data, X.data[:n * k], e, hat, opts, context.temp_allocator)
	if !ok do panic("ols_set_robust_cov: invalid specification (fewer than 2 clusters, n <= k)")
	copy(res.vcov.data, V)
	df_inf := f64(res.df_resid)
	if spec.type == .Cluster do df_inf = f64(G - 1) // statsmodels adjust_df

	// coefficient inference
	crit := student_t_ppf(0.975, df_inf) if spec.use_t else _NORM_975
	for j in 0 ..< k {
		se := math.sqrt(res.vcov.data[j * k + j])
		res.stderr[j] = se
		t := res.beta[j] / se if se > 0 else math.nan_f64()
		res.tvalues[j] = t
		res.pvalues[j] =
			student_t_sf2(t, df_inf) if spec.use_t else math.erfc(math.abs(t) / math.SQRT_TWO)
		res.ci_low[j] = res.beta[j] - crit * se
		res.ci_high[j] = res.beta[j] + crit * se
	}

	// Wald F for all slopes (statsmodels fvalue with a robust cov_type)
	const_idx := _ols_constant_index(X)
	idx := make([dynamic]int, 0, k, context.temp_allocator)
	defer delete(idx)
	for j in 0 ..< k {if j != const_idx do append(&idx, j)}
	q := len(idx)
	res.fstat, res.f_pvalue = math.nan_f64(), math.nan_f64()
	if q > 0 {
		R := l.matrix_new(f64, q, q, context.temp_allocator)
		Ri := l.matrix_new(f64, q, q, context.temp_allocator)
		defer {
			l.matrix_free(&R)
			l.matrix_free(&Ri)
		}
		for a in 0 ..< q {
			for b in 0 ..< q {R.data[a * q + b] = res.vcov.data[idx[a] * k + idx[b]]}
		}
		_ols_inverse(&R, &Ri)
		w := 0.0
		for a in 0 ..< q {
			for b in 0 ..< q {w += res.beta[idx[a]] * Ri.data[a * q + b] * res.beta[idx[b]]}
		}
		res.fstat = w / f64(q)
		res.f_pvalue = f_dist_sf(res.fstat, f64(q), df_inf)
	}
	res.cov_type = spec.type
}

@(private = "file")
_NORM_975 :: 1.959963984540054 // standard normal 97.5 % quantile

// Index of the first constant (non-zero, identical in every row) column, -1 if none
_ols_constant_index :: proc(X: ^l.Matrix(f64)) -> int {
	if X.rows == 0 do return -1
	for j in 0 ..< X.cols {
		v0 := X.data[j]
		if v0 == 0.0 do continue
		same := true
		for i in 1 ..< X.rows {
			if X.data[i * X.cols + j] != v0 {same = false; break}
		}
		if same do return j
	}
	return -1
}
