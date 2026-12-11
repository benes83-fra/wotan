package main

// Stage 6: the Keeling curve, and what it has to do with Potsdam.
//
// - STL splits the monthly Mauna Loa series into trend, seasonal cycle
//   (plants of the northern hemisphere take up CO2 in summer) and
//   remainder
// - the yearly growth of the annual mean: does CO2 rise ever faster? A
//   Mann-Kendall test and Sen's slope on the growth rates
// - Potsdam's annual mean temperature against log2 of the CO2 concentration
//   (the radiative forcing of CO2 grows with its logarithm), with
//   Newey-West standard errors. The slope is "°C per doubling of CO2" at
//   this station. It is an association between two trending series: other
//   drivers (aerosols, which cooled Europe until the 1980s and have since
//   been cleaned up, circulation, land use) are not separated from CO2,
//   and a single station is not the globe.

import an "../../wotan/analytics"
import st "../../wotan/stats"
import "core:fmt"
import "core:math"

Keeling :: struct {
	first, last:      int, // complete years
	annual:           []f64, // annual means, ppm
	years:            []f64,
	trend:            []f64, // STL trend of the monthly series
	monthly:          []f64,
	amplitude_early:  f64, // peak-to-trough of the seasonal cycle, first and last 10 years
	amplitude_late:   f64,
	growth:           []f64, // annual mean minus the previous year's, ppm per year
	growth_decades:   [dynamic]Decade_Growth,
	growth_mk:        st.Mann_Kendall_Result,
	growth_sen:       st.Sens_Slope_Result, // ppm per year, per year
	// Potsdam's annual mean on log2(CO2), the overlapping years
	per_doubling:     f64,
	se_naive, se_hac: f64,
	lo, hi:           f64, // 95%, Newey-West
	r2:               f64,
}

Decade_Growth :: struct {
	decade: int,
	growth: f64,
}

keeling :: proc(c: ^Co2, a: ^Annual) -> (k: Keeling) {
	// complete calendar years
	first := c.year[0] + (0 if c.month[0] == 1 else 1)
	last := c.year[c.n - 1] - (0 if c.month[c.n - 1] == 12 else 1)
	k.first, k.last = first, last
	ny := last - first + 1
	k.annual = make([]f64, ny)
	k.years = make([]f64, ny)
	k.monthly = make([]f64, 12 * ny)
	for i in 0 ..< c.n {
		if c.year[i] < first || c.year[i] > last {continue}
		j := c.year[i] - first
		k.annual[j] += math.round(100 * c.ppm[i]) // hundredths of a ppm, exact (see tenths in data.odin)
		k.monthly[12 * j + c.month[i] - 1] = c.ppm[i]
	}
	for j in 0 ..< ny {k.years[j] = f64(first + j)}
	// growth from the exact sums, then the means
	k.growth = make([]f64, ny - 1)
	for j in 1 ..< ny {k.growth[j - 1] = (k.annual[j] - k.annual[j - 1]) / 1200}
	for j in 0 ..< ny {k.annual[j] /= 1200}

	stl := an.stl_decompose(k.monthly, {period = 12, robust = true})
	k.trend = stl.trend
	amp :: proc(s: []f64, years: int, from: int) -> f64 {
		tot := 0.0
		for j in from ..< from + years {
			lo, hi := math.inf_f64(1), math.inf_f64(-1)
			for v in s[12 * j:12 * j + 12] {lo, hi = min(lo, v), max(hi, v)}
			tot += hi - lo
		}
		return tot / f64(years)
	}
	k.amplitude_early = amp(stl.seasonal, 10, 0)
	k.amplitude_late = amp(stl.seasonal, 10, ny - 10)

	k.growth_mk, _ = st.mann_kendall(k.growth)
	k.growth_sen, _ = st.sens_slope(k.growth, k.years[1:])
	// mean growth per decade (the years of the decade that have a growth rate)
	k.growth_decades = make([dynamic]Decade_Growth)
	for j := 0; j < len(k.growth); {
		dec := (first + 1 + j) / 10 * 10
		s, m := 0.0, 0
		for j < len(k.growth) &&
		    (first + 1 + j) / 10 * 10 == dec {s += k.growth[j]; m += 1; j += 1}
		append(&k.growth_decades, Decade_Growth{dec, s / f64(m)})
	}

	// Potsdam on log2 CO2 over the common years
	y0 := max(first, int(a.year[0]))
	y1 := min(last, int(a.year[a.n - 1]))
	m := y1 - y0 + 1
	t := make([]f64, m, context.temp_allocator)
	l2 := make([]f64, m, context.temp_allocator)
	for i in 0 ..< m {
		t[i] = a.tmean[y0 + i - int(a.year[0])]
		l2[i] = math.log2(k.annual[y0 + i - first])
	}
	fit, _ := st.glm(t, {l2}, {"log2_co2"}, .Gaussian, {use_t = true}, context.temp_allocator)
	k.per_doubling, k.se_naive = fit.params[1], fit.std_errors[1]
	k.r2 = 1 - fit.deviance / fit.null_deviance
	_ = st.glm_set_robust_cov(&fit, {type = .HAC})
	k.se_hac, k.lo, k.hi = fit.std_errors[1], fit.ci_low[1], fit.ci_high[1]
	return
}

print_keeling :: proc(k: ^Keeling) {
	ny := len(k.annual)
	fmt.printfln(
		"  Mauna Loa %d-%d: %.1f ppm -> %.1f ppm; seasonal cycle %.1f ppm peak to trough in the first 10 years, %.1f in the last 10",
		k.first,
		k.last,
		k.annual[0],
		k.annual[ny - 1],
		k.amplitude_early,
		k.amplitude_late,
	)
	fmt.printf("  growth per year by decade:")
	for g in k.growth_decades {fmt.printf(" %ds %.2f", g.decade, g.growth)}
	fmt.println(" ppm")
	fmt.printfln(
		"  the growth itself grows: Mann-Kendall z %.2f, p %.1e; Sen's slope %.3f ppm per year, per decade (95%% CI %.3f to %.3f)",
		k.growth_mk.z,
		k.growth_mk.p_value,
		10 * k.growth_sen.slope,
		10 * k.growth_sen.ci_low,
		10 * k.growth_sen.ci_high,
	)
	fmt.printfln(
		"  Potsdam's annual mean on log2(CO2): %.2f °C per doubling (95%% CI %.2f to %.2f, Newey-West; se %.2f naive, %.2f HAC), R² %.2f",
		k.per_doubling,
		k.lo,
		k.hi,
		k.se_naive,
		k.se_hac,
		k.r2,
	)
}
