package main

// Stage 4: counts of days. Hot days (maximum >= 30 °C), summer days
// (>= 25 °C), tropical nights (minimum >= 20 °C), frost days (minimum
// < 0 °C) and ice days (maximum < 0 °C) per year, as the DWD defines its
// climate indices.
//
// A count per year calls for a Poisson regression on the year. The counts
// vary far more than a Poisson count would (a hot summer brings many hot
// days at once): the dispersion is well above 1, and the negative binomial
// regression fits much better. Its rate ratio per decade, with an interval
// that takes the extra variation into account, is the trend.

import st "../../wotan/stats"
import "core:fmt"
import "core:math"

Count_Index :: struct {
	name:                string,
	counts:              []f64,
	early, recent:       f64, // mean count in the first and the last 30 years
	dispersion:          f64, // Poisson: Pearson chi2 / df
	aic_poisson, aic_nb: f64,
	alpha:               f64, // negative binomial: Var = mu + alpha mu²
	ratio, lo, hi:       f64, // rate ratio per decade, 95% interval
	p:                   f64,
	fitted:              []f64, // negative binomial fit per year
}

count_trends :: proc(a: ^Annual) -> (r: [5]Count_Index) {
	n := a.n
	decades := make([]f64, n, context.temp_allocator)
	for i in 0 ..< n {decades[i] = (a.year[i] - a.year[0]) / 10}
	names := [5]string{"hot days", "summer days", "tropical nights", "frost days", "ice days"}
	series := [5][]f64{a.hot_days, a.summer_days, a.tropical_nights, a.frost_days, a.ice_days}
	for k in 0 ..< 5 {
		c := &r[k]
		c.name, c.counts = names[k], series[k]
		c.early, c.recent = mean(series[k][:30]), mean(series[k][n - 30:])
		pois, _ := st.glm(
			series[k],
			{decades},
			{"decade"},
			.Poisson,
			allocator = context.temp_allocator,
		)
		nb, _ := st.glm(series[k], {decades}, {"decade"}, .Negative_Binomial)
		c.dispersion = pois.pearson_chi2 / pois.df_resid
		c.aic_poisson, c.aic_nb = pois.aic, nb.aic
		c.alpha = nb.alpha
		c.ratio, c.lo, c.hi =
			math.exp(nb.params[1]), math.exp(nb.ci_low[1]), math.exp(nb.ci_high[1])
		c.p = nb.p_values[1]
		c.fitted = nb.fitted
	}
	return
}

print_counts :: proc(r: ^[5]Count_Index) {
	fmt.println(
		"  index            first 30 y  last 30 y   Poisson dispersion  AIC Poisson / NB   rate ratio per decade (95% CI)   p",
	)
	for &c in r {
		fmt.printfln(
			"  %-16s %6.1f     %6.1f       %5.2f              %6.1f / %6.1f    %.3f (%.3f to %.3f)              %.1e",
			c.name,
			c.early,
			c.recent,
			c.dispersion,
			c.aic_poisson,
			c.aic_nb,
			c.ratio,
			c.lo,
			c.hi,
			c.p,
		)
	}
}
