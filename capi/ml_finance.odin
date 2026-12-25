package capi

// Hand-written wrappers of ml_finance whose results hold texts: the event
// study (its matched dates point into the input) and the dispersion and
// volatility-risk-premium signals (a recommendation).

import "base:runtime"
import "core:strings"
import mlf "../wotan/ml_finance"

// The numbers of an event study; the CARs and dates are separate results.
Ml_Finance_Event_Study :: struct {
	event_window_start: i64,
	event_window_end:   i64,
	mean_car:           f64,
	t_statistic:        f64,
	num_events:         i64,
}

// The numbers of a dispersion signal; the recommendation goes to a buffer.
Ml_Finance_Dispersion_Signal :: struct {
	index_iv:            f64,
	index_rv:            f64,
	avg_comp_iv:         f64,
	avg_comp_rv:         f64,
	implied_corr:        f64,
	realized_corr:       f64,
	correlation_premium: f64,
	signal:              f64,
	recommendation_len:  i64, // the full length of the recommendation
}

// The numbers of a volatility-risk-premium signal; the recommendation goes to
// a buffer.
Ml_Finance_VRP_Signal :: struct {
	vix_annualized:     f64, // implied volatility (VIX) in %
	rv_annualized:      f64, // forecast realized volatility in %
	vrp:                f64, // implied minus realized, in volatility points
	z_score:            f64, // historical z-score of the VRP
	signal:             f64, // in [-1, 1]
	recommendation_len: i64, // the full length of the recommendation
}

// Cumulative abnormal returns around events (a constant-mean model): returns
// per date of all_dates, each event date looked up in all_dates; estimation
// window [est_start, est_end) and event window [evt_start, evt_end] relative
// to the event. out_cars receives the CAR of each event used, out_dates its
// date (events not found, near the edges or with non-finite returns are
// skipped).
@(export, link_name = "wotan_ml_finance_compute_car")
wotan_ml_finance_compute_car :: proc "c" (
	all_dates: [^]cstring,
	all_dates_len: i64,
	returns: [^]f64,
	returns_len: i64,
	event_dates: [^]cstring,
	event_dates_len: i64,
	est_start, est_end, evt_start, evt_end: i64,
	out: ^Ml_Finance_Event_Study,
	out_cars: ^^Array_F64,
	out_dates: ^^String_List,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_compute_car"
	if out == nil || out_cars == nil || out_dates == nil {return _fail(.Invalid_Argument, fn + ": out, out_cars or out_dates is NULL")}
	out_cars^, out_dates^ = nil, nil
	ad, aok := _strings(all_dates, all_dates_len)
	r, rok := _slice(returns, returns_len)
	ed, eok := _strings(event_dates, event_dates_len)
	if !aok || !rok || !eok {return _fail(.Invalid_Argument, fn + ": an array is NULL or its length is negative")}
	if len(ad) != len(r) {return _fail(.Invalid_Argument, fn + ": needs one return per date")}
	res := mlf.compute_car(ad, r, ed, int(est_start), int(est_end), int(evt_start), int(evt_end), context.allocator)
	out^ = {i64(res.event_window_start), i64(res.event_window_end), res.mean_car, res.t_statistic, i64(res.num_events)}
	// the dates point into event_dates: copied; the CARs move to the array
	dates := make([]string, len(res.dates))
	for d, i in res.dates {dates[i] = strings.clone(d)}
	delete(res.dates)
	out_cars^ = new_clone(Array_F64{res.car_values})
	out_dates^ = new_clone(String_List{dates})
	return .Ok
}

// The implied-against-realized correlation signal of an index and its
// components (one realized volatility and one weight per implied volatility).
// The recommendation is copied into buf (see the text convention).
@(export, link_name = "wotan_ml_finance_compute_dispersion_signal")
wotan_ml_finance_compute_dispersion_signal :: proc "c" (
	index_iv, index_rv: f64,
	comp_ivs: [^]f64,
	comp_ivs_len: i64,
	comp_rvs: [^]f64,
	comp_rvs_len: i64,
	weights: [^]f64,
	weights_len: i64,
	hist_corr_mean, hist_corr_std: f64,
	out_recommendation_buf: [^]byte,
	recommendation_buf_len: i64,
	out: ^Ml_Finance_Dispersion_Signal,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_compute_dispersion_signal"
	if out == nil {return _fail(.Invalid_Argument, fn + ": out is NULL")}
	iv, iok := _slice(comp_ivs, comp_ivs_len)
	rv, rok := _slice(comp_rvs, comp_rvs_len)
	w, wok := _slice(weights, weights_len)
	if !iok || !rok || !wok {return _fail(.Invalid_Argument, fn + ": an array is NULL or its length is negative")}
	if len(rv) != len(iv) || len(w) != len(iv) {return _fail(.Invalid_Argument, fn + ": needs one realized volatility and one weight per component")}
	s := mlf.compute_dispersion_signal(index_iv, index_rv, iv, rv, w, hist_corr_mean, hist_corr_std)
	out^ = {
		s.index_iv, s.index_rv, s.avg_comp_iv, s.avg_comp_rv, s.implied_corr, s.realized_corr,
		s.correlation_premium, s.signal, _copy_string(s.recommendation, out_recommendation_buf, recommendation_buf_len),
	}
	return .Ok
}

// The volatility risk premium of the VIX against a forecast of daily realized
// volatility, as a z-score against its history and a signal in [-1, 1]. The
// recommendation is copied into buf (see the text convention).
@(export, link_name = "wotan_ml_finance_compute_vrp")
wotan_ml_finance_compute_vrp :: proc "c" (
	vix_level, forecast_rv_daily, hist_vrp_mean, hist_vrp_std: f64,
	out_recommendation_buf: [^]byte,
	recommendation_buf_len: i64,
	out: ^Ml_Finance_VRP_Signal,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_ml_finance_compute_vrp: out is NULL")}
	s := mlf.compute_vrp(vix_level, forecast_rv_daily, hist_vrp_mean, hist_vrp_std)
	out^ = {s.vix_annualized, s.rv_annualized, s.vrp, s.z_score, s.signal, _copy_string(s.recommendation, out_recommendation_buf, recommendation_buf_len)}
	return .Ok
}
