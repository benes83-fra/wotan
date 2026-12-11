package main

// Stage 5: extremes. The hottest day and the wettest day of every year
// (block maxima), modelled with the generalized extreme value (GEV)
// distribution, the limit law of maxima.
//
// - heat: a GEV whose location moves with the year (non-stationary) against
//   one that stays put; the likelihood-ratio test; the 100-year hottest day
//   in the climate of the first and of the last year; how rare the
//   station's record is in each
// - rain: no trend (Mann-Kendall, the same likelihood-ratio test); return
//   levels with delta-method and profile-likelihood intervals. The shape is
//   positive (a heavy tail), and the two intervals differ: the profile
//   interval is skewed upwards, as the likelihood is

import st "../../wotan/stats"
import "core:fmt"
import "core:math"

RETURN_PERIODS :: [4]f64{10, 20, 50, 100}

Heat :: struct {
	mk:           st.Mann_Kendall_Result,
	stationary:   st.Fit_Result(st.Gen_Extreme),
	trend:        st.Gev_Regression_Result,
	first, last:  f64, // years
	level_first:  st.Return_Level, // 100-year level in the first year's climate
	level_last:   st.Return_Level,
	record:       f64,
	record_year:  int,
	period_first: f64, // the record's return period in the first year's climate (+Inf beyond its upper end)
	upper_first:  f64, // the upper end of the first year's distribution (shape < 0)
	period_last:  f64,
	curve_first:  []f64, // return levels on CURVE_T, for the chart
	curve_last:   []f64,
}

Rain :: struct {
	mk:          st.Mann_Kendall_Result,
	fit:         st.Fit_Result(st.Gen_Extreme),
	trend_p:     f64, // likelihood-ratio test of a linear trend in the location
	delta:       [len(RETURN_PERIODS)]st.Return_Level,
	profile:     [len(RETURN_PERIODS)]st.Return_Level,
	record:      f64,
	record_year: int,
	period:      f64, // the record's return period
}

// return periods of the chart's curves
CURVE_T :: [?]f64{1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500}

extremes :: proc(a: ^Annual) -> (h: Heat, r: Rain) {
	n := a.n
	h.mk, _ = st.mann_kendall(a.tmax)
	h.stationary, _ = st.fit_gen_extreme(a.tmax)
	h.trend, _ = st.gev_regression(a.tmax, {a.year}, {"year"}, nil, nil)
	h.first, h.last = a.year[0], a.year[n - 1]
	h.level_first, _ = st.gev_regression_return_level(&h.trend, 100, {h.first})
	h.level_last, _ = st.gev_regression_return_level(&h.trend, 100, {h.last})
	h.record, h.record_year = record(a.tmax, a.year)
	d0, _ := st.gev_regression_distribution(&h.trend, {h.first})
	d1, _ := st.gev_regression_distribution(&h.trend, {h.last})
	h.period_first = 1 / st.gen_extreme_sf(d0, h.record)
	h.period_last = 1 / st.gen_extreme_sf(d1, h.record)
	h.upper_first = d0.loc - d0.scale / d0.shape if d0.shape < 0 else math.inf_f64(1)
	ts := CURVE_T
	h.curve_first = make([]f64, len(ts))
	h.curve_last = make([]f64, len(ts))
	for t, i in ts {
		h.curve_first[i] = st.gen_extreme_isf(d0, 1 / t)
		h.curve_last[i] = st.gen_extreme_isf(d1, 1 / t)
	}

	r.mk, _ = st.mann_kendall(a.precip_max)
	r.fit, _ = st.fit_gen_extreme(a.precip_max)
	tr, _ := st.gev_regression(
		a.precip_max,
		{a.year},
		{"year"},
		nil,
		nil,
		allocator = context.temp_allocator,
	)
	r.trend_p = tr.lr_p_value
	for t, i in RETURN_PERIODS {
		r.delta[i], _ = st.gev_return_level(r.fit, nil, t, method = .Delta)
		r.profile[i], _ = st.gev_return_level(r.fit, a.precip_max, t)
	}
	r.record, r.record_year = record(a.precip_max, a.year)
	r.period = 1 / st.gen_extreme_sf(r.fit.dist, r.record)
	return
}

@(private = "file")
record :: proc(x, year: []f64) -> (v: f64, y: int) {
	v = math.inf_f64(-1)
	for e, i in x {if e > v {v, y = e, int(year[i])}}
	return
}

print_extremes :: proc(h: ^Heat, r: ^Rain) {
	t := &h.trend
	fmt.printfln(
		"  hottest day of the year: Mann-Kendall z %.2f, p %.1e; GEV shape %.3f (bounded above)",
		h.mk.z,
		h.mk.p_value,
		h.stationary.dist.shape,
	)
	fmt.printfln(
		"  location trend %.2f °C per century (95%% CI %.2f to %.2f); likelihood ratio %.1f, p %.1e; AIC %.1f against %.1f stationary",
		100 * t.params[1],
		100 * t.ci_low[1],
		100 * t.ci_high[1],
		t.lr_statistic,
		t.lr_p_value,
		t.aic,
		h.stationary.aic,
	)
	for l, k in ([2]st.Return_Level{h.level_first, h.level_last}) {
		fmt.printfln(
			"  100-year hottest day in the climate of %d: %.1f °C (95%% CI %.1f to %.1f)",
			int(h.first if k == 0 else h.last),
			l.level,
			l.ci_low,
			l.ci_high,
		)
	}
	if math.is_inf(h.period_first) {
		fmt.printfln(
			"  the record, %.1f °C in %d: above the upper end of the distribution fitted for %d (%.1f °C); once in %.0f years in the climate of %d",
			h.record,
			h.record_year,
			int(h.first),
			h.upper_first,
			h.period_last,
			int(h.last),
		)
	} else {
		fmt.printfln(
			"  the record, %.1f °C in %d: once in %.0f years in the climate of %d, once in %.0f years in that of %d",
			h.record,
			h.record_year,
			h.period_first,
			int(h.first),
			h.period_last,
			int(h.last),
		)
	}
	fmt.printfln(
		"  wettest day of the year: Mann-Kendall z %.2f, p %.2f; trend in a GEV location p %.2f; GEV shape %.3f (se %.3f, heavy tail)",
		r.mk.z,
		r.mk.p_value,
		r.trend_p,
		r.fit.dist.shape,
		r.fit.se[0],
	)
	fmt.println("  return period   level (mm)   delta-method 95% CI    profile-likelihood 95% CI")
	for t, i in RETURN_PERIODS {
		d, p := r.delta[i], r.profile[i]
		fmt.printfln(
			"  %4.0f years      %6.1f       %6.1f to %6.1f       %6.1f to %6.1f",
			t,
			d.level,
			d.ci_low,
			d.ci_high,
			p.ci_low,
			p.ci_high,
		)
	}
	fmt.printfln(
		"  the record, %.1f mm in %d: a %.0f-year event",
		r.record,
		r.record_year,
		r.period,
	)
}
