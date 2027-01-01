package capi

// Hand-written wrappers of finance whose types the generator does not
// express: option chains from arrays, the calibrations of a stochastic
// discount factor and their charts, procedures taking callbacks, differentiable
// option prices, portfolio summaries and the efficient frontier, swaps, CDS
// indices, convertible bonds and the segments of a rolling GARCH fit.

import "base:runtime"
import "core:math"
import "core:slice"
import fin "../wotan/finance"
import la "../wotan/linalg"
import w "../wotan/core"

@(private)
_all_finite :: proc "contextless" (v: []f64) -> bool {
	for x in v {if math.is_nan(x) || math.is_inf(x) {return false}}
	return true
}

// ---------------------------------------------------------------------------
// Option chains
// ---------------------------------------------------------------------------

// An option chain from arrays of n values each (copied): strikes, expiries in
// years, implied volatilities (NULL: zeros), market prices and option types.
// Free it with wotan_finance_optionchain_free.
@(export, link_name = "wotan_finance_optionchain_new")
wotan_finance_optionchain_new :: proc "c" (strikes, expiries, implied_vols, market_prices: [^]f64, option_types: [^]Finance_OptionType, n: i64, out: ^^Finance_OptionChain) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_optionchain_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if n < 1 || strikes == nil || expiries == nil || market_prices == nil || option_types == nil {return _fail_in(.Invalid_Argument, fn, "needs n >= 1 and strikes, expiries, market_prices and option_types")}
	for t in option_types[:n] {if t < min(Finance_OptionType) || t > max(Finance_OptionType) {return _fail_in(.Invalid_Argument, fn, "an option type is not a wotan_finance_optiontype")}}
	h := new(Finance_OptionChain)
	c := &h.value
	c.strikes = slice.clone(strikes[:n])
	c.expiries = slice.clone(expiries[:n])
	c.implied_vols = slice.clone(implied_vols[:n]) if implied_vols != nil else make([]f64, n)
	c.market_prices = slice.clone(market_prices[:n])
	c.option_types = make([]string, n)
	for t, i in option_types[:n] {c.option_types[i] = "call" if t == .Call else "put"}
	c.n_options = int(n)
	out^ = h
	return .Ok
}

// ---------------------------------------------------------------------------
// Calibrating a stochastic discount factor
// ---------------------------------------------------------------------------

// How well a calibrated stochastic discount factor prices the options
Finance_Sdf_Calibration :: struct {
	rmse:         f64, // of the option prices
	max_error:    f64, // largest absolute pricing error of an option
	n_iterations: i64, // points of the grid search
	converged:    i32, // 1: the optimum lies inside the search range
}

@(private)
_sdf_in :: proc(fn: string, factors: [][]f64, rate: f64, chain: ^Finance_OptionChain, spot, period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	_clear_error()
	if out_sdf == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "out_sdf or out is NULL")}
	out_sdf^, out^ = nil, {}
	if chain == nil {return _fail_in(.Invalid_Argument, fn, "option_chain is NULL")}
	c := &chain.value
	n := len(factors[0])
	if n < 2 {return _fail_in(.Invalid_Argument, fn, "needs at least 2 returns")}
	for f in factors {if len(f) != n || !_all_finite(f) {return _fail_in(.Invalid_Argument, fn, "needs finite values, one of every factor per return")}}
	for r in factors[0] {if !(r > -1) {return _fail_in(.Invalid_Argument, fn, "needs returns above -1")}}
	if !_all_finite({rate, spot, period}) || !(spot > 0) || period < 0 || rate <= -1 {return _fail_in(.Invalid_Argument, fn, "needs spot_price > 0, risk_free_rate > -1 and returns_period >= 0")}
	if c.n_options < 1 || !_all_finite(c.strikes) || !_all_finite(c.market_prices) {return _fail_in(.Invalid_Argument, fn, "needs a chain of options with finite strikes and prices")}
	for t, i in c.option_types {
		if t != "call" && t != "put" {return _fail_in(.Invalid_Argument, fn, "an option of the chain is neither a call nor a put")}
		if period > 0 && !(c.expiries[i] >= 0 && c.expiries[i] < math.INF_F64) {return _fail_in(.Invalid_Argument, fn, "needs expiries >= 0")}
	}
	return .Ok
}

@(private)
_sdf_out :: proc(r: fin.CalibrationResult, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	out_sdf^ = new_clone(Finance_StochasticDiscountFactor{r.sdf})
	out^ = {r.rmse, r.max_error, i64(r.n_iterations), 1 if r.converged else 0}
	return .Ok
}

@(private)
_Sdf_Fit :: #type proc(returns: []f64, rate: f64, chain: ^fin.OptionChain, spot: f64, allocator: runtime.Allocator, period: f64, verbose: bool) -> fin.CalibrationResult

@(private)
_sdf_fit :: proc(fn: string, returns: [^]f64, returns_len: i64, rate: f64, chain: ^Finance_OptionChain, spot, period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration, fit: _Sdf_Fit) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	r, ok := _slice(returns, returns_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "market_returns is NULL or its length is negative")}
	if s := _sdf_in(fn, {r}, rate, chain, spot, period, out_sdf, out); s != .Ok {return s}
	return _sdf_out(fit(r, rate, &chain.value, spot, context.allocator, period, false), out_sdf, out)
}

// Fits M = a + b R (R = 1 + the market return) to the option prices, with a
// set by E[M] = the risk-free discount: a grid search of b over [-10, 0].
// Parameters of the result: a, b. tolerance: an rmse below it also counts as
// converged (1e-6 in Odin). returns_period 0: one period for every option;
// above 0: the years per return, and each option is priced at its own expiry
// with risk_free_rate per year (continuous). Free out_sdf with
// wotan_finance_stochasticdiscountfactor_free.
@(export, link_name = "wotan_finance_calibrate_sdf_linear")
wotan_finance_calibrate_sdf_linear :: proc "c" (market_returns: [^]f64, market_returns_len: i64, risk_free_rate: f64, option_chain: ^Finance_OptionChain, spot_price, tolerance, returns_period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_calibrate_sdf_linear"
	r, ok := _slice(market_returns, market_returns_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "market_returns is NULL or its length is negative")}
	if s := _sdf_in(fn, {r}, risk_free_rate, option_chain, spot_price, returns_period, out_sdf, out); s != .Ok {return s}
	return _sdf_out(fin.calibrate_sdf_linear(r, risk_free_rate, &option_chain.value, spot_price, tolerance = tolerance, returns_period = returns_period, verbose = false), out_sdf, out)
}

// Fits M = beta R^-gamma, gamma in [0.5, 10]. Parameters: gamma, beta.
// Arguments and results as in wotan_finance_calibrate_sdf_linear.
@(export, link_name = "wotan_finance_calibrate_sdf_power_utility")
wotan_finance_calibrate_sdf_power_utility :: proc "c" (market_returns: [^]f64, market_returns_len: i64, risk_free_rate: f64, option_chain: ^Finance_OptionChain, spot_price, returns_period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	context = _context()
	return _sdf_fit("wotan_finance_calibrate_sdf_power_utility", market_returns, market_returns_len, risk_free_rate, option_chain, spot_price, returns_period, out_sdf, out, fin.calibrate_sdf_power_utility)
}

// Fits M = a + b R + c R^2, b in [-20, 20] and c in [-10, 10]. Parameters: a,
// b, c. Arguments and results as in wotan_finance_calibrate_sdf_linear.
@(export, link_name = "wotan_finance_calibrate_sdf_quadratic")
wotan_finance_calibrate_sdf_quadratic :: proc "c" (market_returns: [^]f64, market_returns_len: i64, risk_free_rate: f64, option_chain: ^Finance_OptionChain, spot_price, returns_period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	context = _context()
	return _sdf_fit("wotan_finance_calibrate_sdf_quadratic", market_returns, market_returns_len, risk_free_rate, option_chain, spot_price, returns_period, out_sdf, out, fin.calibrate_sdf_quadratic)
}

// Fits M proportional to exp(-gamma R), gamma in [-5, 5]. Parameter: gamma.
// Arguments and results as in wotan_finance_calibrate_sdf_linear.
@(export, link_name = "wotan_finance_calibrate_sdf_exponential")
wotan_finance_calibrate_sdf_exponential :: proc "c" (market_returns: [^]f64, market_returns_len: i64, risk_free_rate: f64, option_chain: ^Finance_OptionChain, spot_price, returns_period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	context = _context()
	return _sdf_fit("wotan_finance_calibrate_sdf_exponential", market_returns, market_returns_len, risk_free_rate, option_chain, spot_price, returns_period, out_sdf, out, fin.calibrate_sdf_exponential)
}

// Fits M proportional to exp(b1 market + b2 volatility), both in [-5, 5]; the
// n returns and n values of the volatility factor belong together.
// Parameters: b1, b2. Arguments and results as in
// wotan_finance_calibrate_sdf_linear.
@(export, link_name = "wotan_finance_calibrate_sdf_multifactor_2d")
wotan_finance_calibrate_sdf_multifactor_2d :: proc "c" (market_returns, volatility_proxy: [^]f64, n: i64, risk_free_rate: f64, option_chain: ^Finance_OptionChain, spot_price, returns_period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_calibrate_sdf_multifactor_2d"
	a, ok1 := _slice(market_returns, n)
	b, ok2 := _slice(volatility_proxy, n)
	if !ok1 || !ok2 {return _fail_in(.Invalid_Argument, fn, "a factor is NULL or n is negative")}
	if s := _sdf_in(fn, {a, b}, risk_free_rate, option_chain, spot_price, returns_period, out_sdf, out); s != .Ok {return s}
	return _sdf_out(fin.calibrate_sdf_multifactor_2d(a, b, risk_free_rate, &option_chain.value, spot_price, returns_period = returns_period, verbose = false), out_sdf, out)
}

// Fits M proportional to exp(b1 market + b2 volatility + b3 momentum + b4
// macro), each in [-5, 5], from n values of every factor. Parameters: b1 to
// b4. The grid has 20000 points, each pricing every option on every return.
// Arguments and results as in wotan_finance_calibrate_sdf_linear.
@(export, link_name = "wotan_finance_calibrate_sdf_multifactor_4d")
wotan_finance_calibrate_sdf_multifactor_4d :: proc "c" (market_returns, volatility_proxy, momentum_factor, macro_factor: [^]f64, n: i64, risk_free_rate: f64, option_chain: ^Finance_OptionChain, spot_price, returns_period: f64, out_sdf: ^^Finance_StochasticDiscountFactor, out: ^Finance_Sdf_Calibration) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_calibrate_sdf_multifactor_4d"
	f: [4][]f64
	for p, i in ([4][^]f64{market_returns, volatility_proxy, momentum_factor, macro_factor}) {
		ok: bool
		f[i], ok = _slice(p, n)
		if !ok {return _fail_in(.Invalid_Argument, fn, "a factor is NULL or n is negative")}
	}
	if s := _sdf_in(fn, f[:], risk_free_rate, option_chain, spot_price, returns_period, out_sdf, out); s != .Ok {return s}
	return _sdf_out(fin.calibrate_sdf_multifactor_4d(f[0], f[1], f[2], f[3], risk_free_rate, &option_chain.value, spot_price, returns_period = returns_period, verbose = false), out_sdf, out)
}

@(private)
_Sdf_Plot :: #type proc(c: ^fin.CalibrationResult, market_returns, volatility_proxy: []f64, path: string, allocator: runtime.Allocator, verbose: bool) -> bool

@(private)
_sdf_plot :: proc(fn: string, sdf: ^Finance_StochasticDiscountFactor, market_returns, volatility_proxy: [^]f64, n: i64, path: cstring, plot: _Sdf_Plot) -> Status {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if sdf == nil || path == nil {return _fail_in(.Invalid_Argument, fn, "sdf or output_path is NULL")}
	a, ok1 := _slice(market_returns, n)
	b, ok2 := _slice(volatility_proxy, n)
	if !ok1 || !ok2 || n < 1 {return _fail_in(.Invalid_Argument, fn, "a factor is NULL or n is below 1")}
	if sdf.value.model_type != .Exponential_Utility || len(sdf.value.parameters) != 2 {return _fail_in(.Invalid_Argument, fn, "sdf is not a result of wotan_finance_calibrate_sdf_multifactor_2d")}
	c := fin.CalibrationResult{sdf = sdf.value}
	if !plot(&c, a, b, string(path), context.allocator, false) {return _fail_in(.Failed, fn, "the chart could not be drawn or written")}
	return .Ok
}

// Heatmap (PNG) of a two-factor SDF over the market return (-10% to 10%) and
// the volatility factor (-5% to 5%); sdf comes from
// wotan_finance_calibrate_sdf_multifactor_2d, the n returns and factor values
// are those it was fitted to
@(export, link_name = "wotan_finance_plot_sdf_surface_2d")
wotan_finance_plot_sdf_surface_2d :: proc "c" (sdf: ^Finance_StochasticDiscountFactor, market_returns, volatility_proxy: [^]f64, n: i64, output_path: cstring) -> Status {
	context = _context()
	return _sdf_plot("wotan_finance_plot_sdf_surface_2d", sdf, market_returns, volatility_proxy, n, output_path, fin.plot_sdf_surface_2d)
}

// Chart (PNG) of a two-factor SDF's values against the market returns;
// arguments as in wotan_finance_plot_sdf_surface_2d
@(export, link_name = "wotan_finance_plot_sdf_vs_returns")
wotan_finance_plot_sdf_vs_returns :: proc "c" (sdf: ^Finance_StochasticDiscountFactor, market_returns, volatility_proxy: [^]f64, n: i64, output_path: cstring) -> Status {
	context = _context()
	return _sdf_plot("wotan_finance_plot_sdf_vs_returns", sdf, market_returns, volatility_proxy, n, output_path, fin.plot_sdf_vs_returns)
}

// ---------------------------------------------------------------------------
// Callbacks
// ---------------------------------------------------------------------------

// A payoff as a function of the state (wotan_finance_price_payoff_continuous)
// or a price as a function of the spot (wotan_finance_mc_compute_crn_delta_gamma)
Finance_Value_Fn :: #type proc "c" (x: f64, user_data: rawptr) -> f64

// A price as a function of the spot and the volatility
Finance_Price_Vol_Fn :: #type proc "c" (S, sigma: f64, user_data: rawptr) -> f64

// The C callback running on this thread: the library's procedure types carry
// no user data
@(private)
_Value_Run :: struct {
	fn:   Finance_Value_Fn,
	vol:  Finance_Price_Vol_Fn,
	user: rawptr,
}

@(private, thread_local)
_value_run: _Value_Run

@(private)
_value_tramp :: proc(x: f64) -> f64 {return _value_run.fn(x, _value_run.user)}

@(private)
_vol_tramp :: proc(S, sigma: f64) -> f64 {return _value_run.vol(S, sigma, _value_run.user)}

// The price of a payoff, a function of the state, on a state-price density
// (trapezoidal rule)
@(export, link_name = "wotan_finance_price_payoff_continuous")
wotan_finance_price_payoff_continuous :: proc "c" (payoff: Finance_Value_Fn, user_data: rawptr, spd: ^Finance_StatePriceDensity, out: ^^Finance_PDPMResult) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_price_payoff_continuous"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if payoff == nil || spd == nil {return _fail_in(.Invalid_Argument, fn, "payoff or spd is NULL")}
	prev := _value_run
	_value_run = {fn = payoff, user = user_data}
	r := fin.price_payoff_continuous(_value_tramp, &spd.value)
	_value_run = prev
	out^ = new_clone(Finance_PDPMResult{r})
	return .Ok
}

// Delta and gamma of a Monte Carlo price by central differences of 1% of S_0;
// price must use the same random numbers in every call
@(export, link_name = "wotan_finance_mc_compute_crn_delta_gamma")
wotan_finance_mc_compute_crn_delta_gamma :: proc "c" (S_0: f64, price: Finance_Value_Fn, user_data: rawptr, out_delta, out_gamma: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_finance_mc_compute_crn_delta_gamma"
	if out_delta == nil || out_gamma == nil || price == nil {return _fail_in(.Invalid_Argument, fn, "price, out_delta or out_gamma is NULL")}
	prev := _value_run
	_value_run = {fn = price, user = user_data}
	out_delta^, out_gamma^ = fin.mc_compute_crn_delta_gamma(S_0, _value_tramp)
	_value_run = prev
	return .Ok
}

// Vega (per unit of volatility) of a Monte Carlo price by a central
// difference of 1% of sigma (at least 0.001); price must use the same random
// numbers in every call
@(export, link_name = "wotan_finance_mc_compute_crn_vega")
wotan_finance_mc_compute_crn_vega :: proc "c" (S_0, sigma: f64, price: Finance_Price_Vol_Fn, user_data: rawptr, out_vega: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_finance_mc_compute_crn_vega"
	if out_vega == nil || price == nil {return _fail_in(.Invalid_Argument, fn, "price or out_vega is NULL")}
	prev := _value_run
	_value_run = {vol = price, user = user_data}
	out_vega^ = fin.mc_compute_crn_vega(S_0, sigma, _vol_tramp)
	_value_run = prev
	return .Ok
}

// E[exp(iu ln S_T)] under the pricing measure, written to out_phi; called with
// complex u in the strip -1 <= Im(u) <= 0 and a little beyond
Finance_Characteristic_Fn :: #type proc "c" (u: Complex, user_data: rawptr, out_phi: ^Complex)

@(private)
_Cf_Ctx :: struct {
	fn:   Finance_Characteristic_Fn,
	user: rawptr,
}

@(private)
_cf_tramp :: proc(u: complex128, data: rawptr) -> complex128 {
	c := (^_Cf_Ctx)(data)
	phi: Complex
	c.fn(_complex_out(u), c.user, &phi)
	return complex(phi.re, phi.im)
}

// European option prices under any model with a characteristic function, by the
// COS method: one price per strike into out_prices. discount: the discount
// factor to expiry. In Odin L = 20 (half-width of the range in standard
// deviations), min_terms = 64 and max_terms = 65536 (at most 2^22 here).
@(export, link_name = "wotan_finance_cos_option_prices")
wotan_finance_cos_option_prices :: proc "c" (cf: Finance_Characteristic_Fn, user_data: rawptr, strikes: [^]f64, strikes_len: i64, discount: f64, opt: Finance_OptionType, L: f64, min_terms, max_terms: i64, out_prices: [^]f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_cos_option_prices"
	if cf == nil {return _fail_in(.Invalid_Argument, fn, "cf is NULL")}
	k, ok1 := _slice(strikes, strikes_len)
	o, ok2 := _slice(out_prices, strikes_len)
	if !ok1 || !ok2 {return _fail_in(.Invalid_Argument, fn, "strikes or out_prices is NULL or their length is negative")}
	for x in k {if !(x > 0) {return _fail_in(.Invalid_Argument, fn, "needs strikes above 0")}}
	if opt < min(Finance_OptionType) || opt > max(Finance_OptionType) {return _fail_in(.Invalid_Argument, fn, "opt is not a wotan_finance_optiontype")}
	if !(L > 0) || min_terms < 1 || max_terms < min_terms || max_terms > 1 << 22 {return _fail_in(.Invalid_Argument, fn, "needs L > 0 and 1 <= min_terms <= max_terms <= 2^22")}
	ctx := _Cf_Ctx{cf, user_data}
	fin.cos_option_prices(_cf_tramp, &ctx, k, discount, fin.OptionType(opt), o, L, int(min_terms), int(max_terms))
	return .Ok
}

// An objective of n portfolio weights
Finance_Objective_Fn :: #type proc "c" (weights: [^]f64, n: i64, user_data: rawptr) -> f64

// Its gradient, written to out_grad (n values)
Finance_Gradient_Fn :: #type proc "c" (weights: [^]f64, n: i64, out_grad: [^]f64, user_data: rawptr)

@(private)
_Objective_Ctx :: struct {
	f:    Finance_Objective_Fn,
	grad: Finance_Gradient_Fn,
	user: rawptr,
}

// The n weights that minimise f over the portfolios the constraints allow (NULL:
// only fully invested), from init (NULL: equal weights). Scale f and its
// gradient to about 1: tol (1e-12 in Odin) applies to the projected gradient
// step; max_iter is 10000 in Odin. The global minimum for a convex f, else a
// stationary point near init.
@(export, link_name = "wotan_finance_constrained_minimize")
wotan_finance_constrained_minimize :: proc "c" (n: i64, f: Finance_Objective_Fn, grad: Finance_Gradient_Fn, user_data: rawptr, constraints: ^Finance_PortfolioConstraints, init: [^]f64, max_iter: i64, tol: f64, out_weights: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_constrained_minimize"
	if out_weights == nil {return _fail_in(.Invalid_Argument, fn, "out_weights is NULL")}
	out_weights^ = nil
	if f == nil || grad == nil {return _fail_in(.Invalid_Argument, fn, "f or grad is NULL")}
	if n < 1 || n > 1 << 20 || max_iter < 0 {return _fail_in(.Invalid_Argument, fn, "needs 1 <= n <= 2^20 and max_iter >= 0")}
	c: fin.PortfolioConstraints
	if constraints != nil {
		msg: string
		c, msg = _finance_portfolioconstraints_in(constraints)
		if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	}
	if _constraints_bad(c, n) {return _fail_in(.Invalid_Argument, fn, "no portfolio meets the constraints, or one of them is not finite")}
	start := init[:n] if init != nil else nil
	if !_all_finite(start) {return _fail_in(.Invalid_Argument, fn, "init must be finite")}
	ctx := _Objective_Ctx{f, grad, user_data}
	r := fin.constrained_minimize(
		int(n),
		proc(x: []f64, user: rawptr) -> f64 {
			o := (^_Objective_Ctx)(user)
			return o.f(raw_data(x), i64(len(x)), o.user)
		},
		proc(x, g: []f64, user: rawptr) {
			o := (^_Objective_Ctx)(user)
			o.grad(raw_data(x), i64(len(x)), raw_data(g), o.user)
		},
		&ctx,
		c,
		init = start,
		max_iter = int(max_iter),
		tol = tol,
	)
	out_weights^ = new_clone(Array_F64{r})
	return .Ok
}

// ---------------------------------------------------------------------------
// Differentiable prices
// ---------------------------------------------------------------------------

@(private)
_same_all :: proc(ts: ..^Tensor) -> bool {
	for t in ts[1:] {if !_same(ts[0], t) {return false}}
	return true
}

// Black-Scholes prices of a batch of options: the five tensors have the same
// rows and columns. Gradients reach every input that requires them; free the
// prices with wotan_tensor_free_graph.
@(export, link_name = "wotan_finance_black_scholes_price")
wotan_finance_black_scholes_price :: proc "c" (S, K, T, r, sigma: ^Tensor, opt: Finance_OptionType, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_finance_black_scholes_price"
	if s := _begin(fn, out, S, K, T, r, sigma); s != .Ok {return s}
	if opt < min(Finance_OptionType) || opt > max(Finance_OptionType) {return _fail_in(.Invalid_Argument, fn, "opt is not a wotan_finance_optiontype")}
	if !_same_all(S, K, T, r, sigma) {return _fail_in(.Invalid_Argument, fn, "the tensors differ in rows or columns")}
	out^ = _th(fin.black_scholes_price(_tt(S), _tt(K), _tt(T), _tt(r), _tt(sigma), fin.OptionType(opt), context.allocator))
	return .Ok
}

// (a + b + sqrt((a - b)^2 + 1e-6)) / 2: a maximum with a gradient everywhere,
// of two tensors of the same rows and columns
@(export, link_name = "wotan_finance_tensor_smooth_max")
wotan_finance_tensor_smooth_max :: proc "c" (a, b: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_finance_tensor_smooth_max"
	if s := _begin(fn, out, a, b); s != .Ok {return s}
	if !_same(a, b) {return _fail_in(.Invalid_Argument, fn, "the tensors differ in rows or columns")}
	out^ = _th(fin.tensor_smooth_max(_tt(a), _tt(b), context.allocator))
	return .Ok
}

@(private)
_caplet_in :: proc(fn: string, out: ^^Tensor, ts: ..^Tensor) -> Status {
	if s := _begin(fn, out, ..ts); s != .Ok {return s}
	if !_same_all(..ts) || ts[0].value.data.cols != 1 {return _fail_in(.Invalid_Argument, fn, "the tensors must be columns (n x 1) of the same length")}
	return .Ok
}

// Hull-White caplet prices (notional 1), one per row: the start and end of the
// accrual period, the simple forward rate F over it, the strike K and the
// discount factor P to T_end, each n x 1. Needs a > 0. Free the prices with
// wotan_tensor_free_graph.
@(export, link_name = "wotan_finance_hull_white_caplet_price_tensor")
wotan_finance_hull_white_caplet_price_tensor :: proc "c" (a, sigma: f64, T_start, T_end, F, K, P: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_finance_hull_white_caplet_price_tensor"
	if s := _caplet_in(fn, out, T_start, T_end, F, K, P); s != .Ok {return s}
	if !(a > 0) {return _fail_in(.Invalid_Argument, fn, "needs a > 0")}
	out^ = _th(fin.hull_white_caplet_price_tensor(a, sigma, _tt(T_start), _tt(T_end), _tt(F), _tt(K), _tt(P), context.allocator))
	return .Ok
}

// Hull-White floorlet prices; arguments as in
// wotan_finance_hull_white_caplet_price_tensor
@(export, link_name = "wotan_finance_hull_white_floorlet_price_tensor")
wotan_finance_hull_white_floorlet_price_tensor :: proc "c" (a, sigma: f64, T_start, T_end, F, K, P: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_finance_hull_white_floorlet_price_tensor"
	if s := _caplet_in(fn, out, T_start, T_end, F, K, P); s != .Ok {return s}
	if !(a > 0) {return _fail_in(.Invalid_Argument, fn, "needs a > 0")}
	out^ = _th(fin.hull_white_floorlet_price_tensor(a, sigma, _tt(T_start), _tt(T_end), _tt(F), _tt(K), _tt(P), context.allocator))
	return .Ok
}

// Caplet prices under the two-factor Hull-White model (G2++), a and b above 0;
// tensors as in wotan_finance_hull_white_caplet_price_tensor
@(export, link_name = "wotan_finance_hull_white_2f_caplet_price_tensor")
wotan_finance_hull_white_2f_caplet_price_tensor :: proc "c" (params: ^Finance_HW2_Params, T_start, T_end, F, K, P: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_finance_hull_white_2f_caplet_price_tensor"
	if s := _caplet_in(fn, out, T_start, T_end, F, K, P); s != .Ok {return s}
	if params == nil || !(params.a > 0 && params.b > 0) {return _fail_in(.Invalid_Argument, fn, "needs params with a > 0 and b > 0")}
	p := fin.HW2_Params{params.a, params.b, params.sigma, params.eta, params.rho}
	out^ = _th(fin.hull_white_2f_caplet_price_tensor(p, _tt(T_start), _tt(T_end), _tt(F), _tt(K), _tt(P), context.allocator))
	return .Ok
}

// ---------------------------------------------------------------------------
// Portfolios
// ---------------------------------------------------------------------------

// Expected return, volatility and Sharpe ratio of a portfolio
Finance_Portfolio_Summary :: struct {
	expected_return: f64,
	volatility:      f64,
	sharpe_ratio:    f64, // 0 for a volatility of 0
}

// The same with the historical CVaR (positive losses)
Finance_Portfolio_Cvar_Summary :: struct {
	expected_return: f64,
	volatility:      f64,
	sharpe_ratio:    f64,
	cvar_95:         f64,
	cvar_99:         f64,
}

@(private)
_portfolio_in :: proc(fn: string, weights, mu: [^]f64, n: i64, cov: [^]f64) -> (wts, m: []f64, C: la.Matrix(f64), st: Status) {
	ok1, ok2, ok3: bool
	wts, ok1 = _slice(weights, n)
	m, ok2 = _slice(mu, n)
	if !ok1 || !ok2 || n < 1 {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "weights or expected_returns is NULL or n is below 1")}
	C, ok3 = _matrix(cov, n, n)
	if !ok3 {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "cov_matrix is NULL")}
	return wts, m, C, .Ok
}

// The metrics of n weights with n expected returns and their n x n covariance
// matrix (row-major)
@(export, link_name = "wotan_finance_portfolio_metrics")
wotan_finance_portfolio_metrics :: proc "c" (weights, expected_returns: [^]f64, n: i64, cov_matrix: [^]f64, risk_free_rate: f64, out: ^Finance_Portfolio_Summary) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_portfolio_metrics"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	wts, m, C, st := _portfolio_in(fn, weights, expected_returns, n, cov_matrix)
	if st != .Ok {return st}
	r := fin.portfolio_metrics(wts, m, &C, risk_free_rate)
	out^ = {r.expected_return, r.volatility, r.sharpe_ratio}
	return .Ok
}

// wotan_finance_portfolio_metrics with the CVaR of the portfolio over the
// observed returns (returns_data: periods x n, row-major)
@(export, link_name = "wotan_finance_portfolio_metrics_with_cvar")
wotan_finance_portfolio_metrics_with_cvar :: proc "c" (weights, expected_returns: [^]f64, n: i64, returns_data: [^]f64, periods: i64, cov_matrix: [^]f64, risk_free_rate: f64, out: ^Finance_Portfolio_Cvar_Summary) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_portfolio_metrics_with_cvar"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	wts, m, C, st := _portfolio_in(fn, weights, expected_returns, n, cov_matrix)
	if st != .Ok {return st}
	R, ok := _matrix(returns_data, periods, n)
	if !ok || periods < 1 {return _fail_in(.Invalid_Argument, fn, "returns_data is NULL or periods is below 1")}
	r := fin.portfolio_metrics_with_cvar(wts, m, &R, &C, risk_free_rate)
	out^ = {r.expected_return, r.volatility, r.sharpe_ratio, r.cvar_95, r.cvar_99}
	return .Ok
}

// An efficient frontier: read its points with the functions below, free it
// with wotan_finance_efficient_frontier_free
Finance_Frontier :: struct {
	points: []fin.EfficientFrontierPoint,
}

// The efficient frontier (shorting allowed) of n assets at n_points target
// returns, from the minimum-variance portfolio's up to the highest expected
// return (20 in Odin); cov_matrix is n x n, row-major and positive definite
@(export, link_name = "wotan_finance_efficient_frontier")
wotan_finance_efficient_frontier :: proc "c" (expected_returns: [^]f64, n: i64, cov_matrix: [^]f64, risk_free_rate: f64, n_points: i64, out: ^^Finance_Frontier) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_efficient_frontier"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	_, m, C, st := _portfolio_in(fn, expected_returns, expected_returns, n, cov_matrix)
	if st != .Ok {return st}
	if _spd_bad(C) {return _fail_in(.Invalid_Argument, fn, "cov_matrix must be positive definite")}
	if n_points < 1 || !_fits(n_points, n) {return _fail_in(.Invalid_Argument, fn, "needs n_points >= 1 (and at most 2^28 weights in all)")}
	out^ = new_clone(Finance_Frontier{fin.efficient_frontier(m, &C, risk_free_rate, int(n_points))})
	return .Ok
}

// The number of points
@(export, link_name = "wotan_finance_efficient_frontier_count")
wotan_finance_efficient_frontier_count :: proc "c" (h: ^Finance_Frontier) -> i64 {
	return i64(len(h.points)) if h != nil else 0
}

// Point i: its expected return, volatility and Sharpe ratio
@(export, link_name = "wotan_finance_efficient_frontier_get")
wotan_finance_efficient_frontier_get :: proc "c" (h: ^Finance_Frontier, i: i64, out: ^Finance_Portfolio_Summary) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_finance_efficient_frontier_get"
	if h == nil || out == nil || i < 0 || i >= i64(len(h.points)) {return _fail_in(.Invalid_Argument, fn, "h or out is NULL or i is not a point")}
	p := h.points[i]
	out^ = {p.expected_return, p.volatility, p.sharpe_ratio}
	return .Ok
}

// The weights of point i, valid until the frontier is freed (NULL: no such
// point)
@(export, link_name = "wotan_finance_efficient_frontier_get_weights")
wotan_finance_efficient_frontier_get_weights :: proc "c" (h: ^Finance_Frontier, i: i64, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0}
	if h == nil || i < 0 || i >= i64(len(h.points)) {return nil}
	if out_len != nil {out_len^ = i64(len(h.points[i].weights))}
	return raw_data(h.points[i].weights)
}

// Frees a frontier (NULL is ignored)
@(export, link_name = "wotan_finance_efficient_frontier_free")
wotan_finance_efficient_frontier_free :: proc "c" (h: ^Finance_Frontier) {
	if h == nil {return}
	context = _context()
	fin.efficient_frontier_free(h.points)
	free(h)
}

// Replaces the loadings of a factor analysis, for example by those of
// wotan_finance_varimax_rotation, so that wotan_finance_compute_factor_scores
// scores the rotated factors: n_factors rows of the same lengths as before
// (copied)
@(export, link_name = "wotan_finance_factoranalysisresult_set_loadings")
wotan_finance_factoranalysisresult_set_loadings :: proc "c" (fa: ^Finance_FactorAnalysisResult, loadings: [^][^]f64, loadings_lens: [^]i64, loadings_count: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_factoranalysisresult_set_loadings"
	if fa == nil {return _fail_in(.Invalid_Argument, fn, "fa is NULL")}
	rows, ok := _slices(loadings, loadings_lens, loadings_count)
	if !ok || _rows_differ(rows, fa.value.loadings) {return _fail_in(.Invalid_Argument, fn, "needs one row per factor with one loading per variable")}
	for r, i in rows {copy(fa.value.loadings[i], r)}
	return .Ok
}

// The value of a backtest's portfolio at the current bar's prices: its cash
// and positions (negative when short)
@(export, link_name = "wotan_finance_context_total_value")
wotan_finance_context_total_value :: proc "c" (c: ^Finance_Strategy_Context, out: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_context_total_value"
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	held := make([dynamic]string, context.temp_allocator)
	for s in ctx.portfolio.positions {append(&held, s)}
	out^ = fin.portfolio_total_value(ctx.portfolio, fin.context_get_prices(ctx, held[:], context.temp_allocator))
	return .Ok
}

// ---------------------------------------------------------------------------
// Swaps and CDS indices
// ---------------------------------------------------------------------------

@(private)
_create_swap :: proc(fn: string, notional, fixed_rate, maturity, payment_frequency: f64, day_count: Finance_DayCountConvention, out: ^Finance_InterestRateSwap, payer: bool) -> Status {
	_clear_error()
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = {}
	if day_count < min(Finance_DayCountConvention) || day_count > max(Finance_DayCountConvention) {return _fail_in(.Invalid_Argument, fn, "day_count is not a wotan_finance_daycountconvention")}
	dc := fin.DayCountConvention(day_count)
	s := fin.create_payer_swap(notional, fixed_rate, maturity, payment_frequency, dc) if payer else fin.create_receiver_swap(notional, fixed_rate, maturity, payment_frequency, dc)
	out^ = {
		struct_size    = size_of(Finance_InterestRateSwap),
		notional       = s.notional,
		effective_date = s.effective_date,
		maturity       = s.maturity,
		payer_leg      = _finance_swapleg(s.payer_leg),
		receiver_leg   = _finance_swapleg(s.receiver_leg),
		direction      = Finance_SwapDirection(s.direction),
	}
	return .Ok
}

// Fills out with a spot-starting swap paying fixed_rate (maturity and
// payment_frequency in years; 0.25 and ACT/360 in Odin), for
// wotan_finance_price_swap
@(export, link_name = "wotan_finance_create_payer_swap")
wotan_finance_create_payer_swap :: proc "c" (notional, fixed_rate, maturity, payment_frequency: f64, day_count: Finance_DayCountConvention, out: ^Finance_InterestRateSwap) -> Status {
	context = _context()
	return _create_swap("wotan_finance_create_payer_swap", notional, fixed_rate, maturity, payment_frequency, day_count, out, true)
}

// Fills out with a spot-starting swap receiving fixed_rate; arguments as in
// wotan_finance_create_payer_swap
@(export, link_name = "wotan_finance_create_receiver_swap")
wotan_finance_create_receiver_swap :: proc "c" (notional, fixed_rate, maturity, payment_frequency: f64, day_count: Finance_DayCountConvention, out: ^Finance_InterestRateSwap) -> Status {
	context = _context()
	return _create_swap("wotan_finance_create_receiver_swap", notional, fixed_rate, maturity, payment_frequency, day_count, out, false)
}

// Gives a seasoned dated swap the rate of its floating coupon in progress
// (has_rate 0: none), already set on the curves' reference date: the fixing of
// a term rate, or for an overnight leg the rate compounded so far. Without it
// such a swap's value is NaN.
@(export, link_name = "wotan_finance_datedswap_set_current_fixing")
wotan_finance_datedswap_set_current_fixing :: proc "c" (swap: ^Finance_DatedSwap, has_rate: i32, rate: f64) -> Status {
	context = _context()
	_clear_error()
	if swap == nil {return _fail_in(.Invalid_Argument, "wotan_finance_datedswap_set_current_fixing", "swap is NULL")}
	if has_rate != 0 {swap.value.current_fixing = rate} else {swap.value.current_fixing = nil}
	return .Ok
}

// Gives a seasoned dated swap the past daily fixings of its overnight index
// (copied, in any order; n 0: none): its overnight coupon in progress is then
// compounded day by day, and the rate of
// wotan_finance_datedswap_set_current_fixing is not used
@(export, link_name = "wotan_finance_datedswap_set_overnight_fixings")
wotan_finance_datedswap_set_overnight_fixings :: proc "c" (swap: ^Finance_DatedSwap, fixings: [^]Finance_Overnight_Fixing, n: i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_finance_datedswap_set_overnight_fixings"
	if swap == nil {return _fail_in(.Invalid_Argument, fn, "swap is NULL")}
	f, ok := _slice(fixings, n)
	if !ok {return _fail_in(.Invalid_Argument, fn, "fixings is NULL or n is negative")}
	for x in f {if _date_bad(x.date) || x.date == {} {return _fail_in(.Invalid_Argument, fn, "a fixing has no valid date")}}
	delete(swap.value.overnight_fixings)
	swap.value.overnight_fixings = make([]fin.Overnight_Fixing, len(f)) if len(f) > 0 else nil
	for x, i in f {swap.value.overnight_fixings[i] = {_date_in(x.date), x.rate}}
	return .Ok
}

// Intrinsic value of a CDS index position: the index contract valued name by
// name on the n constituents' hazard curves with notional times weight, and
// summed. Leave defaulted names out; the weights of the others then add up to
// the index factor.
@(export, link_name = "wotan_finance_price_cds_index_intrinsic")
wotan_finance_price_cds_index_intrinsic :: proc "c" (index: ^Finance_DatedCDS, constituents: [^]^Finance_CDS_Curve, weights: [^]f64, n: i64, discount: ^Finance_YieldCurve, out: ^Finance_DatedCDSResult) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_price_cds_index_intrinsic"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	if index == nil || discount == nil {return _fail_in(.Invalid_Argument, fn, "index or discount is NULL")}
	c, ok1 := _slice(constituents, n)
	wts, ok2 := _slice(weights, n)
	if !ok1 || !ok2 || n < 1 {return _fail_in(.Invalid_Argument, fn, "constituents or weights is NULL or n is below 1")}
	curves := make([]^fin.CDS_Curve, n, context.temp_allocator)
	for h, i in c {
		if h == nil {return _fail_in(.Invalid_Argument, fn, "a constituent is NULL")}
		curves[i] = &h.value
	}
	out^ = _finance_datedcdsresult(fin.price_cds_index_intrinsic(index.value, curves, wts, &discount.value))
	return .Ok
}

// ---------------------------------------------------------------------------
// Convertible bonds
// ---------------------------------------------------------------------------

// The side that may act on a date of a convertible's callability
Finance_Convertible_Call_Type :: enum i32 {
	Call = 0, // the issuer redeems at the price (the holder may convert instead)
	Put  = 1, // the holder sells back at the price
}

Finance_Convertible_Callability :: struct {
	date:    Core_Date,
	type:    Finance_Convertible_Call_Type,
	price:   f64, // per face
	clean:   i32, // 1: the price excludes accrued interest
	trigger: f64, // soft call: only if the share price is at least trigger * face / ratio; 0 = hard call
}

// A bond convertible into conversion_ratio shares between two dates
Finance_Convertible_Bond :: struct {
	bond:             Finance_DatedBond,
	conversion_ratio: f64,
	conversion_start: Core_Date,
	conversion_end:   Core_Date,
	callability:      [^]Finance_Convertible_Callability, // NULL: none
	callability_len:  i64,
}

Finance_Cash_Dividend :: struct {
	date:   Core_Date,
	amount: f64,
}

// The share and the rates, constant to maturity
Finance_Convertible_Market :: struct {
	spot:          f64,
	rate:          f64, // continuously compounded, ACT/365F
	dividend:      f64, // continuous dividend yield
	volatility:    f64,
	credit_spread: f64,
	dividends:     [^]Finance_Cash_Dividend, // NULL: none
	dividends_len: i64,
}

// The value (dirty price) of a convertible bond on a date, on a
// Tsiveriotis-Fernandes tree of n_steps steps (801 in Odin, at most 20000)
@(export, link_name = "wotan_finance_price_convertible_bond")
wotan_finance_price_convertible_bond :: proc "c" (bond: ^Finance_Convertible_Bond, valuation: Core_Date, market: ^Finance_Convertible_Market, n_steps: i64, out_price: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_price_convertible_bond"
	if out_price == nil {return _fail_in(.Invalid_Argument, fn, "out_price is NULL")}
	if bond == nil || market == nil {return _fail_in(.Invalid_Argument, fn, "bond or market is NULL")}
	b := bond.bond
	bad :: proc(d: Core_Date) -> bool {return _date_bad(d) || d == {}}
	if b.schedule == nil || len(b.schedule.value.dates) < 2 {return _fail_in(.Invalid_Argument, fn, "bond.bond.schedule is NULL or has no period")}
	if b.day_count < min(Finance_DayCountConvention) || b.day_count > max(Finance_DayCountConvention) || b.payment_convention < min(Finance_BusinessDayConvention) || b.payment_convention > max(Finance_BusinessDayConvention) {
		return _fail_in(.Invalid_Argument, fn, "bond.bond.day_count or payment_convention is out of range")
	}
	if bad(bond.conversion_start) || bad(bond.conversion_end) || bad(valuation) {return _fail_in(.Invalid_Argument, fn, "valuation, conversion_start or conversion_end is not a valid date")}
	cb := fin.ConvertibleBond {
		bond = {b.face_value, b.coupon_rate, b.schedule.value, fin.DayCountConvention(b.day_count), fin.BusinessDayConvention(b.payment_convention), int(b.settlement_days)},
		conversion_ratio = bond.conversion_ratio,
		conversion_start = _date_in(bond.conversion_start),
		conversion_end = _date_in(bond.conversion_end),
	}
	calls, ok1 := _slice(bond.callability, bond.callability_len)
	divs, ok2 := _slice(market.dividends, market.dividends_len)
	if !ok1 || !ok2 {return _fail_in(.Invalid_Argument, fn, "callability or dividends is NULL or its length is negative")}
	cb.callability = make([]fin.ConvertibleCallability, len(calls), context.temp_allocator)
	for c, i in calls {
		if bad(c.date) || c.type < min(Finance_Convertible_Call_Type) || c.type > max(Finance_Convertible_Call_Type) {return _fail_in(.Invalid_Argument, fn, "a callability has no valid date or type")}
		cb.callability[i] = {_date_in(c.date), fin.ConvertibleCallType(c.type), c.price, c.clean != 0, c.trigger}
	}
	m := fin.ConvertibleMarket{spot = market.spot, rate = market.rate, dividend = market.dividend, volatility = market.volatility, credit_spread = market.credit_spread}
	m.dividends = make([]fin.CashDividend, len(divs), context.temp_allocator)
	for d, i in divs {
		if bad(d.date) {return _fail_in(.Invalid_Argument, fn, "a dividend has no valid date")}
		m.dividends[i] = {_date_in(d.date), d.amount}
	}
	dates := cb.bond.schedule.dates
	v := _date_in(valuation)
	if !w.date_less(v, dates[len(dates) - 1]) && !w.date_less(v, cb.conversion_end) {return _fail_in(.Invalid_Argument, fn, "needs a valuation before the maturity or the end of the conversion")}
	if !(m.volatility > 0) || !(m.spot > 0) || !(cb.conversion_ratio > 0) || n_steps < 1 || n_steps > 20000 {return _fail_in(.Invalid_Argument, fn, "needs spot, volatility and conversion_ratio above 0 and 1 <= n_steps <= 20000")}
	out_price^ = fin.price_convertible_bond(cb, v, m, int(n_steps))
	return .Ok
}

// ---------------------------------------------------------------------------
// Risk
// ---------------------------------------------------------------------------

// VaR and expected shortfall (positive losses) at confidence p from a fit of
// wotan_finance_evt_fit; valid in the tail, (1 - p) n_total <= n_exceedances.
// NaN for a fit without exceedances.
@(export, link_name = "wotan_finance_evt_var_es")
wotan_finance_evt_var_es :: proc "c" (evt: ^Finance_EVT_Result, p: f64, out_var, out_es: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_finance_evt_var_es"
	if evt == nil || out_var == nil || out_es == nil {return _fail_in(.Invalid_Argument, fn, "evt, out_var or out_es is NULL")}
	if !(p > 0 && p < 1) {return _fail_in(.Invalid_Argument, fn, "needs p in (0, 1)")}
	r := fin.EVT_Result{threshold = evt.threshold, xi = evt.xi, beta = evt.beta, n_exceedances = int(evt.n_exceedances), n_total = int(evt.n_total)}
	out_var^, out_es^ = fin.evt_var_es(&r, p)
	return .Ok
}

// The number of fits of a wotan_finance_garch_out_of_sample run: the training
// fit and one per refit
@(export, link_name = "wotan_finance_garch_outofsample_count_segments")
wotan_finance_garch_outofsample_count_segments :: proc "c" (h: ^Finance_GARCH_OutOfSample) -> i64 {
	return i64(len(h.value.segments)) if h != nil else 0
}

// Segment i: out_start, the first return its fit forecasts, and out_mu, the
// mean of the returns before it
@(export, link_name = "wotan_finance_garch_outofsample_get_segment")
wotan_finance_garch_outofsample_get_segment :: proc "c" (h: ^Finance_GARCH_OutOfSample, i: i64, out_start: ^i64, out_mu: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_finance_garch_outofsample_get_segment"
	if h == nil || out_start == nil || out_mu == nil || i < 0 || i >= i64(len(h.value.segments)) {return _fail_in(.Invalid_Argument, fn, "h, out_start or out_mu is NULL or i is not a segment")}
	out_start^, out_mu^ = i64(h.value.segments[i].start), h.value.segments[i].mu
	return .Ok
}

// The GARCH fit of segment i (NULL: no such segment). It belongs to h: read it
// with the wotan_analytics_garch_result_ functions, do not free it.
@(export, link_name = "wotan_finance_garch_outofsample_get_segment_fit")
wotan_finance_garch_outofsample_get_segment_fit :: proc "c" (h: ^Finance_GARCH_OutOfSample, i: i64) -> ^Analytics_GARCH_Result {
	if h == nil || i < 0 || i >= i64(len(h.value.segments)) {return nil}
	return (^Analytics_GARCH_Result)(&h.value.segments[i].fit)
}
#assert(size_of(Analytics_GARCH_Result) == size_of(type_of(fin.GARCH_Segment{}.fit)))

// The segment whose fit forecasts return t (0 for the training returns; -1
// when t is not a return of the run)
@(export, link_name = "wotan_finance_garch_out_of_sample_segment")
wotan_finance_garch_out_of_sample_segment :: proc "c" (h: ^Finance_GARCH_OutOfSample, t: i64) -> i64 {
	if h == nil || t < 0 || t >= i64(len(h.value.resid)) {return -1}
	context = _context()
	s := fin.garch_out_of_sample_segment(&h.value, int(t))
	return i64((uintptr(s) - uintptr(raw_data(h.value.segments))) / size_of(fin.GARCH_Segment))
}

// ---------------------------------------------------------------------------
// The objectives of the smile calibrations
// ---------------------------------------------------------------------------

@(private)
_surface_in :: proc(fn: string, points: [^]Finance_VolSurfacePoint, n: i64, S: f64) -> (md: []fin.VolSurfacePoint, st: Status) {
	p, ok := _slice(points, n)
	if !ok || n < 1 {return nil, _fail_in(.Invalid_Argument, fn, "market_data is NULL or empty")}
	if !(S > 0) {return nil, _fail_in(.Invalid_Argument, fn, "needs S > 0")}
	md = make([]fin.VolSurfacePoint, n, context.temp_allocator)
	for x, i in p {
		if !(x.strike > 0 && x.expiry > 0) {return nil, _fail_in(.Invalid_Argument, fn, "each point needs a strike and an expiry above 0")}
		md[i] = {x.strike, x.expiry, x.implied_vol, x.market_price}
	}
	return md, .Ok
}

// The RMSE of the implied volatilities of SABR parameters against market
// quotes: what wotan_finance_calibrate_sabr minimises
@(export, link_name = "wotan_finance_sabr_objective_fn")
wotan_finance_sabr_objective_fn :: proc "c" (params: ^Finance_SABR_Params, market_data: [^]Finance_VolSurfacePoint, market_data_len: i64, S, r: f64, out_rmse: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_sabr_objective_fn"
	if params == nil || out_rmse == nil {return _fail_in(.Invalid_Argument, fn, "params or out_rmse is NULL")}
	md, st := _surface_in(fn, market_data, market_data_len, S)
	if st != .Ok {return st}
	ctx := fin.SABR_CalibrationContext{market_data = md, S = S, r = r}
	x := [4]f64{params.alpha, params.beta, params.rho, params.nu}
	out_rmse^ = fin.sabr_objective_fn(x[:], &ctx)
	return .Ok
}

// The RMSE of Heston call prices against the Black-Scholes prices of the
// quoted volatilities, plus feller_weight times the violation of 2 kappa theta
// > sigma^2 (0: no penalty)
@(export, link_name = "wotan_finance_heston_objective_fn")
wotan_finance_heston_objective_fn :: proc "c" (params: ^Finance_Heston_Params, market_data: [^]Finance_VolSurfacePoint, market_data_len: i64, S, r, feller_weight: f64, out_rmse: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_heston_objective_fn"
	if params == nil || out_rmse == nil {return _fail_in(.Invalid_Argument, fn, "params or out_rmse is NULL")}
	md, st := _surface_in(fn, market_data, market_data_len, S)
	if st != .Ok {return st}
	ctx := fin.Heston_CalibrationContext{market_data = md, S = S, r = r, feller_weight = feller_weight}
	x := [5]f64{params.v0, params.kappa, params.theta, params.sigma, params.rho}
	out_rmse^ = fin.heston_objective_fn(x[:], &ctx)
	return .Ok
}
