package main

// Stage 2: is Potsdam getting warmer, and how fast? The annual mean
// temperature, 1893 to the last complete year.
//
// - the least squares trend, with naive and with Newey-West (HAC) standard
//   errors: neighbouring years are alike (the residuals are autocorrelated),
//   so the naive standard error is too small
// - the Mann-Kendall test, which needs no normality, and its Hamed-Rao
//   version for autocorrelated series; Sen's slope with its interval
// - Pettitt's change-point test: when did the level shift? The slopes
//   before and after
// - a loess curve for the chart

import an "../../wotan/analytics"
import st "../../wotan/stats"
import "core:fmt"
import "core:math"
import "core:slice"

Segment :: struct {
	first, last: int, // years
	mean:        f64,
	sen:         st.Sens_Slope_Result, // per year
}

Warming :: struct {
	slope, se_naive, se_hac: f64, // least squares, °C per year
	hac_lags:                int,
	r1:                      f64, // lag-1 autocorrelation of the residuals
	mk, mk_hr:               st.Mann_Kendall_Result,
	sen:                     st.Sens_Slope_Result, // °C per year
	pettitt:                 st.Pettitt_Result,
	change_year:             int, // the first year after the shift
	before, after:           Segment,
	early, recent:           f64, // mean of the first and of the last 30 years
	warmest:                 [10]int, // years, warmest first
	smooth:                  []f64, // loess of the annual means
}

warming :: proc(a: ^Annual) -> (r: Warming) {
	n := a.n
	// least squares (a Gaussian GLM), then the Newey-West covariance
	ols, _ := st.glm(a.tmean, {a.year}, {"year"}, .Gaussian, {use_t = true})
	r.slope, r.se_naive = ols.params[1], ols.std_errors[1]
	resid := make([]f64, n, context.temp_allocator)
	for i in 0 ..< n {resid[i] = a.tmean[i] - ols.fitted[i]}
	r.r1 = an.acf(resid, 1, context.temp_allocator)[1]
	r.hac_lags = int(4 * math.pow(f64(n) / 100, 2.0 / 9)) // the default of glm_set_robust_cov
	_ = st.glm_set_robust_cov(&ols, {type = .HAC})
	r.se_hac = ols.std_errors[1]

	r.mk, _ = st.mann_kendall(a.tmean)
	r.mk_hr, _ = st.mann_kendall(a.tmean, {hamed_rao = true})
	r.sen, _ = st.sens_slope(a.tmean, a.year)

	r.pettitt, _ = st.pettitt_test(a.tmean)
	k := r.pettitt.change
	r.change_year = int(a.year[k])
	segment :: proc(a: ^Annual, lo, hi: int) -> (s: Segment) {
		s.first, s.last = int(a.year[lo]), int(a.year[hi - 1])
		s.mean = mean(a.tmean[lo:hi])
		s.sen, _ = st.sens_slope(a.tmean[lo:hi], a.year[lo:hi])
		return
	}
	r.before = segment(a, 0, k)
	r.after = segment(a, k, n)
	r.early = mean(a.tmean[:30])
	r.recent = mean(a.tmean[n - 30:])

	Year_Temp :: struct {
		t:    f64,
		year: int,
	}
	ranked := make([]Year_Temp, n, context.temp_allocator)
	for i in 0 ..< n {ranked[i] = {a.tmean[i], int(a.year[i])}}
	slice.sort_by(ranked, proc(x, y: Year_Temp) -> bool {return x.t > y.t})
	for i in 0 ..< 10 {r.warmest[i] = ranked[i].year}

	lo, _ := st.loess(a.tmean, {a.year}, nil, {span = 0.3})
	r.smooth = slice.clone(lo.fitted)
	return
}

print_warming :: proc(a: ^Annual, r: ^Warming) {
	fmt.printfln(
		"  annual mean %d-%d: %.2f °C in the first 30 years, %.2f °C in the last 30 (+%.2f)",
		int(a.year[0]),
		int(a.year[a.n - 1]),
		r.early,
		r.recent,
		r.recent - r.early,
	)
	fmt.printf("  the 10 warmest years:")
	for y in r.warmest {fmt.printf(" %d", y)}
	fmt.println()
	fmt.printfln(
		"  least squares trend %.2f °C per century; standard error %.3f naive, %.3f Newey-West (%d lags; residual lag-1 autocorrelation %.2f)",
		100 * r.slope,
		100 * r.se_naive,
		100 * r.se_hac,
		r.hac_lags,
		r.r1,
	)
	fmt.printfln(
		"  Mann-Kendall: tau %.3f, z %.2f, p %.1e; Hamed-Rao for autocorrelation: variance x %.2f, z %.2f, p %.1e",
		r.mk.tau,
		r.mk.z,
		r.mk.p_value,
		r.mk_hr.correction,
		r.mk_hr.z,
		r.mk_hr.p_value,
	)
	fmt.printfln(
		"  Sen's slope %.2f °C per century (95%% CI %.2f to %.2f)",
		100 * r.sen.slope,
		100 * r.sen.ci_low,
		100 * r.sen.ci_high,
	)
	fmt.printfln(
		"  Pettitt: a shift after %d (K = %.0f, p = %.1e)",
		r.change_year - 1,
		r.pettitt.statistic,
		r.pettitt.p_value,
	)
	for s in ([2]Segment{r.before, r.after}) {
		fmt.printfln(
			"    %d-%d: mean %.2f °C, Sen's slope %.2f °C per decade (95%% CI %.2f to %.2f)",
			s.first,
			s.last,
			s.mean,
			10 * s.sen.slope,
			10 * s.sen.ci_low,
			10 * s.sen.ci_high,
		)
	}
}
