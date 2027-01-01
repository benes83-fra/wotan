package analytics

import l "../linalg"
import ml "./ML"
import "core:math"

// ============================================================================
// Phillips-Perron unit-root test (as arch.unitroot.PhillipsPerron)
// ============================================================================
// Regression y_t = [deterministic terms] + ρ y_{t-1} + u_t, then a non-parametric
// (Newey-West, Bartlett) correction for serial correlation in u:
//   γ₀ = mean(u²), λ² = γ₀ + 2 Σ_{j=1}^{L} (1 - j/(L+1)) γ_j,  s² = SSR / (n - k)
//   Z_τ = sqrt(γ₀/λ²) · (ρ̂ - 1)/se(ρ̂) - ½ (λ² - γ₀)/λ · n se(ρ̂) / s
//   Z_ρ = n (ρ̂ - 1) - ½ n² se(ρ̂)² / s² · (λ² - γ₀)
// H0: unit root. Z_τ uses the ADF (MacKinnon) distribution: p-value and critical
// values as adf_test; Z_ρ is returned without p-value (it needs separate tables).
// lags < 0: ⌈12 (n/100)^¼⌉ (arch's default).

PPTestType :: enum {
	Tau, // Z_τ (default, p-value available)
	Rho, // Z_ρ (statistic only)
}

PPResult :: struct {
	statistic: f64,
	p_value:   f64, // MacKinnon (Z_τ only; NaN for Z_ρ)
	crit:      [3]f64, // 1 %, 5 %, 10 % (Z_τ only)
	lags:      int, // Newey-West lags
	nobs:      int, // regression observations (n - 1)
	rho:       f64, // ρ̂, coefficient of y_{t-1}
}

phillips_perron_test :: proc(
	y: []f64,
	lags: int = -1,
	trend: CointTrend = .Constant,
	test_type: PPTestType = .Tau,
) -> PPResult {
	N := len(y)
	if trend == .ConstantTrendSq do panic("phillips_perron_test: trend must be None, Constant or ConstantTrend")
	L := lags if lags >= 0 else int(math.ceil(12 * math.pow(f64(N) / 100, 0.25)))
	n := N - 1
	kdet := int(trend)
	k := 1 + kdet
	if n <= k + 2 do panic("phillips_perron_test: series too short")
	X := l.matrix_new(f64, n, k, context.temp_allocator)
	defer l.matrix_free(&X)
	yy := y[1:]
	for t in 0 ..< n {
		X.data[t * k] = y[t] // y_{t-1}
		if kdet >= 1 do X.data[t * k + 1] = 1
		if kdet >= 2 do X.data[t * k + 2] = f64(t + 1)
	}
	fit := ml.ols_fit(&X, yy, allocator = context.temp_allocator)
	defer ml.ols_result_free(&fit, context.temp_allocator)
	u := fit.residuals
	nf := f64(n)
	gamma0, ssr := 0.0, 0.0
	for v in u {ssr += v * v}
	gamma0 = ssr / nf
	lam2 := gamma0
	for j in 1 ..= min(L, n - 1) {
		g := 0.0
		for t in j ..< n {g += u[t] * u[t - j]}
		lam2 += 2 * (1 - f64(j) / (f64(L) + 1)) * g / nf
	}
	s2 := ssr / f64(n - k)
	rho := fit.beta[0]
	se := fit.stderr[0]
	res := PPResult {
		lags = L,
		nobs = n,
		rho  = rho,
	}
	if test_type == .Tau {
		lam := math.sqrt(lam2)
		res.statistic =
			math.sqrt(gamma0 / lam2) * (rho - 1) / se -
			0.5 * ((lam2 - gamma0) / lam) * (nf * se / math.sqrt(s2))
		res.p_value = mackinnon_pvalue(res.statistic, trend, 1)
		res.crit = mackinnon_critical_values(1, trend, n)
	} else {
		res.statistic = nf * (rho - 1) - 0.5 * (nf * nf * se * se / s2) * (lam2 - gamma0)
		res.p_value = math.nan_f64()
		nan := math.nan_f64()
		res.crit = {nan, nan, nan}
	}
	return res
}
