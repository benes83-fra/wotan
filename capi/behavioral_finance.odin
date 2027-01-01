package capi

// Hand-written wrappers of behavioral_finance whose types the generator does
// not express: the prospect-theory calibrations (a bit_set in their setup),
// prospect_portfolio_optimize (finance's constraints with a non-zero
// default), generate_behavioral_signal (texts) and mental_account_portfolio
// (weights without a free procedure).

import "base:runtime"
import bf "../wotan/behavioral_finance"
import fin "../wotan/finance"

// The parameters of cumulative prospect theory (behavioral_finance's
// Prospect_Params): gain and loss curvature, loss aversion, probability
// weighting of gains and of losses (0 = gamma) and the weighting function.
Behavioral_Finance_Prospect_Values :: struct {
	alpha:       f64,
	beta:        f64,
	lambda:      f64,
	gamma:       f64,
	gamma_minus: f64,
	weighting:   Behavioral_Finance_CPT_Weighting,
}

// A parameter of the calibrations: bit (1 << value) of the fixed mask holds it.
Behavioral_Finance_Prospect_Param :: enum i32 {
	Alpha,
	Beta,
	Lambda,
	Gamma,
	Gamma_Minus,
}
#assert(len(Behavioral_Finance_Prospect_Param) == len(bf.Prospect_Param))

// Options of the calibrations: zero the struct and set struct_size (or call
// wotan_behavioral_finance_prospect_calibration_setup_init); a zero field is
// the default.
Behavioral_Finance_Prospect_Calibration_Setup :: struct {
	struct_size: i64,
	side:        Behavioral_Finance_CPT_Side,
	frame:       Behavioral_Finance_CPT_Frame,
	init:        Behavioral_Finance_Prospect_Values, // start and the value of fixed parameters; alpha 0 = Tversky and Kahneman (1992)
	fixed:       i64, // bit (1 << wotan_behavioral_finance_prospect_param): held at init
	max_iter:    i64, // 0 = 200
	n_points:    i64, // grid cells (0 = 1000 log-normal, 4000 Heston); else at least 2
}

// The result of a calibration.
Behavioral_Finance_Prospect_Calibration :: struct {
	params:     Behavioral_Finance_Prospect_Values,
	rmse:       f64,
	converged:  i32,
	iterations: i64,
}

// The signal of generate_behavioral_signal; the texts go to the buffers.
Behavioral_Finance_Behavioral_Signal :: struct {
	conviction: f64, // 0 .. 1
	bvrp:       f64, // implied minus historical volatility
	regime_len: i64, // the full length of the regime text
	action_len: i64, // the full length of the action text
}

// The scalars of a mental account's portfolio; the weights are an array.
Behavioral_Finance_Mental_Account_Result :: struct {
	gamma:           f64, // implied risk aversion
	expected_return: f64,
	volatility:      f64,
	status:          Behavioral_Finance_Mental_Account_Status,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_behavioral_finance_prospect_calibration_setup_init")
wotan_behavioral_finance_prospect_calibration_setup_init :: proc "c" (out: ^Behavioral_Finance_Prospect_Calibration_Setup) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Behavioral_Finance_Prospect_Calibration_Setup)
}

@(private)
_bf_values_in :: proc(v: Behavioral_Finance_Prospect_Values) -> (p: bf.Prospect_Params, ok: bool) {
	if v.weighting < min(Behavioral_Finance_CPT_Weighting) || v.weighting > max(Behavioral_Finance_CPT_Weighting) {return}
	return {v.alpha, v.beta, v.lambda, v.gamma, v.gamma_minus, bf.CPT_Weighting(v.weighting)}, true
}

@(private)
_bf_values_out :: proc(p: bf.Prospect_Params) -> Behavioral_Finance_Prospect_Values {
	return {p.alpha, p.beta, p.lambda, p.gamma, p.gamma_minus, Behavioral_Finance_CPT_Weighting(p.weighting)}
}

// the arguments both calibrations share, checked: the points (strike and
// expiry above 0), the option types (one per point, or none) and the setup
@(private)
_bf_calibration_in :: proc(
	fn: string,
	points: [^]Finance_VolSurfacePoint,
	points_len: i64,
	S: f64,
	setup: ^Behavioral_Finance_Prospect_Calibration_Setup,
	opt_types: [^]Finance_OptionType,
	opt_types_len: i64,
) -> (
	md: []fin.VolSurfacePoint,
	types: []fin.OptionType,
	st: bf.Prospect_Calibration_Setup,
	status: Status,
) {
	pc, pok := _slice(points, points_len)
	if !pok || points_len < 1 {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "market_data is NULL or empty")}
	if !(S > 0) {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "needs S > 0")}
	md = make([]fin.VolSurfacePoint, len(pc), context.temp_allocator)
	for p, i in pc {
		if !(p.strike > 0 && p.expiry > 0) {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "each point needs a strike and an expiry above 0")}
		md[i] = {p.strike, p.expiry, p.implied_vol, p.market_price}
	}
	tc, tok := _slice(opt_types, opt_types_len)
	if !tok || (opt_types_len != 0 && opt_types_len != points_len) {
		return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "needs one option type per point (or none)")
	}
	if len(tc) > 0 {
		types = make([]fin.OptionType, len(tc), context.temp_allocator)
		for t, i in tc {
			if t < min(Finance_OptionType) || t > max(Finance_OptionType) {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "an option type is out of range")}
			types[i] = fin.OptionType(t)
		}
	}
	m, ok := _read_options(setup, Behavioral_Finance_Prospect_Calibration_Setup)
	if !ok {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "struct_size of the options is not set")}
	if m.side < min(Behavioral_Finance_CPT_Side) || m.side > max(Behavioral_Finance_CPT_Side) ||
	   m.frame < min(Behavioral_Finance_CPT_Frame) || m.frame > max(Behavioral_Finance_CPT_Frame) {
		return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "options.side or options.frame is out of range")
	}
	init, iok := _bf_values_in(m.init)
	if !iok {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "options.init.weighting is out of range")}
	if m.fixed < 0 || m.fixed >= 1 << len(bf.Prospect_Param) {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "options.fixed has bits of no parameter")}
	if m.n_points < 0 || m.n_points == 1 || m.max_iter < 0 {return {}, {}, {}, _fail_in(.Invalid_Argument, fn, "options.n_points must be 0 or at least 2, options.max_iter at least 0")}
	st = {
		side     = bf.CPT_Side(m.side),
		frame    = bf.CPT_Frame(m.frame),
		init     = init,
		fixed    = transmute(bit_set[bf.Prospect_Param])u8(m.fixed),
		max_iter = int(m.max_iter),
		n_points = int(m.n_points),
	}
	return md, types, st, .Ok
}

@(private)
_bf_calibration_out :: proc(r: bf.Prospect_CalibrationResult) -> Behavioral_Finance_Prospect_Calibration {
	return {_bf_values_out(r.params), r.rmse, 1 if r.converged else 0, i64(r.iterations)}
}

// Calibrates cumulative prospect theory to option prices under a log-normal
// distribution (mu, sigma above 0) of the underlying. setup NULL: the
// defaults; opt_types NULL: calls.
@(export, link_name = "wotan_behavioral_finance_calibrate_prospect_theory")
wotan_behavioral_finance_calibrate_prospect_theory :: proc "c" (
	market_data: [^]Finance_VolSurfacePoint,
	market_data_len: i64,
	S, r, mu, sigma: f64,
	setup: ^Behavioral_Finance_Prospect_Calibration_Setup,
	opt_types: [^]Finance_OptionType,
	opt_types_len: i64,
	out: ^Behavioral_Finance_Prospect_Calibration,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_behavioral_finance_calibrate_prospect_theory"
	if out == nil {return _fail(.Invalid_Argument, fn + ": out is NULL")}
	md, types, st, status := _bf_calibration_in(fn, market_data, market_data_len, S, setup, opt_types, opt_types_len)
	if status != .Ok {return status}
	if !(sigma > 0) || !_all_finite({mu, sigma}) || _prospect_quotes_bad(md, types, st, S, r) {return _fail(.Invalid_Argument, fn + ": needs finite S, r, mu, sigma with S, sigma > 0, strikes and expiries > 0 and n_points of 0 or at least 2")}
	out^ = _bf_calibration_out(bf.calibrate_prospect_theory(md, S, r, mu, sigma, st, types))
	return .Ok
}

// Calibrates cumulative prospect theory to option prices under Heston's
// model (finance's Heston_Params as v0, kappa, theta, sigma, rho). setup NULL:
// the defaults; opt_types NULL: calls.
@(export, link_name = "wotan_behavioral_finance_calibrate_behavioral_heston")
wotan_behavioral_finance_calibrate_behavioral_heston :: proc "c" (
	market_data: [^]Finance_VolSurfacePoint,
	market_data_len: i64,
	S, r: f64,
	v0, kappa, theta, sigma, rho: f64,
	setup: ^Behavioral_Finance_Prospect_Calibration_Setup,
	opt_types: [^]Finance_OptionType,
	opt_types_len: i64,
	out: ^Behavioral_Finance_Prospect_Calibration,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_behavioral_finance_calibrate_behavioral_heston"
	if out == nil {return _fail(.Invalid_Argument, fn + ": out is NULL")}
	md, types, st, status := _bf_calibration_in(fn, market_data, market_data_len, S, setup, opt_types, opt_types_len)
	if status != .Ok {return status}
	if !(v0 >= 0 && theta >= 0 && v0 + theta > 0) || !_all_finite({v0, kappa, theta, sigma, rho}) || _prospect_quotes_bad(md, types, st, S, r) {return _fail(.Invalid_Argument, fn + ": needs finite parameters with S > 0, v0 and theta >= 0 and not both 0, strikes and expiries > 0 and n_points of 0 or at least 2")}
	hp := fin.Heston_Params{v0, kappa, theta, sigma, rho}
	out^ = _bf_calibration_out(bf.calibrate_behavioral_heston(md, S, r, hp, st, types))
	return .Ok
}

// The weights that maximise the prospect-theory value of a portfolio's period
// returns (returns_data: rows = periods, cols = assets, row-major) relative to
// reference. constraints NULL: no short selling (Odin's default).
@(export, link_name = "wotan_behavioral_finance_prospect_portfolio_optimize")
wotan_behavioral_finance_prospect_portfolio_optimize :: proc "c" (
	returns_data: [^]f64,
	returns_data_rows, returns_data_cols: i64,
	params: ^Behavioral_Finance_Prospect_Values,
	reference: f64,
	constraints: ^Finance_PortfolioConstraints,
	out_weights: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_behavioral_finance_prospect_portfolio_optimize"
	if out_weights == nil {return _fail(.Invalid_Argument, fn + ": out_weights is NULL")}
	out_weights^ = nil
	if params == nil {return _fail(.Invalid_Argument, fn + ": params is NULL")}
	R, rok := _matrix(returns_data, returns_data_rows, returns_data_cols)
	if !rok || returns_data_rows < 1 || returns_data_cols < 1 {return _fail(.Invalid_Argument, fn + ": returns_data is NULL or empty")}
	p, pok := _bf_values_in(params^)
	if !pok {return _fail(.Invalid_Argument, fn + ": params.weighting is out of range")}
	c := fin.PortfolioConstraints{no_short_selling = true}
	if constraints != nil {
		msg: string
		c, msg = _finance_portfolioconstraints_in(constraints)
		if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	}
	if !_all_finite(R.data) || !_all_finite({reference}) || _constraints_bad(c, returns_data_cols) {return _fail(.Invalid_Argument, fn + ": needs finite returns and constraints that can be met")}
	out_weights^ = new_clone(Array_F64{bf.prospect_portfolio_optimize(&R, p, reference, c)})
	return .Ok
}

// The regime, the suggested action and their conviction from prospect-theory
// parameters and historical against implied volatility. The texts are copied
// into the buffers (see the text convention); out receives their full lengths.
@(export, link_name = "wotan_behavioral_finance_generate_behavioral_signal")
wotan_behavioral_finance_generate_behavioral_signal :: proc "c" (
	market_params: ^Behavioral_Finance_Prospect_Values,
	hist_vol, avg_implied_vol: f64,
	out_regime_buf: [^]byte,
	regime_buf_len: i64,
	out_action_buf: [^]byte,
	action_buf_len: i64,
	out: ^Behavioral_Finance_Behavioral_Signal,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_behavioral_finance_generate_behavioral_signal"
	if out == nil || market_params == nil {return _fail(.Invalid_Argument, fn + ": market_params or out is NULL")}
	p, pok := _bf_values_in(market_params^)
	if !pok {return _fail(.Invalid_Argument, fn + ": market_params.weighting is out of range")}
	s := bf.generate_behavioral_signal(p, hist_vol, avg_implied_vol)
	out^ = {
		conviction = s.conviction,
		bvrp       = s.bvrp,
		regime_len = _copy_string(s.regime, out_regime_buf, regime_buf_len),
		action_len = _copy_string(s.action, out_action_buf, action_buf_len),
	}
	return .Ok
}

// The portfolio of one mental account (Shefrin and Statman's behavioral
// portfolio theory): mean-variance with the account's shortfall constraint.
// cov: positive definite, n x n for n means, row-major. account.share is
// not used.
@(export, link_name = "wotan_behavioral_finance_mental_account_portfolio")
wotan_behavioral_finance_mental_account_portfolio :: proc "c" (
	mu: [^]f64,
	mu_len: i64,
	cov: [^]f64,
	cov_rows, cov_cols: i64,
	account: ^Behavioral_Finance_Mental_Account,
	long_only: i32,
	out_weights: ^^Array_F64,
	out: ^Behavioral_Finance_Mental_Account_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_behavioral_finance_mental_account_portfolio"
	if out_weights == nil || out == nil {return _fail(.Invalid_Argument, fn + ": out_weights or out is NULL")}
	out_weights^ = nil
	if account == nil {return _fail(.Invalid_Argument, fn + ": account is NULL")}
	m, mok := _slice(mu, mu_len)
	C, cok := _matrix(cov, cov_rows, cov_cols)
	if !mok || !cok {return _fail(.Invalid_Argument, fn + ": mu or cov is NULL or its size is negative")}
	a, msg := _behavioral_finance_mental_account_in(account)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	a.share = 1
	if _bpt_bad(mu_len, cov_rows, cov_cols, {a}) || _spd_bad(C) {
		return _fail(.Invalid_Argument, fn + ": needs a positive definite n x n cov for n means, a probability in (0, 1) and a universe of n flags (or none) holding an asset")
	}
	r := bf.mental_account_portfolio(m, &C, a, long_only != 0)
	out^ = {r.gamma, r.expected_return, r.volatility, Behavioral_Finance_Mental_Account_Status(r.status)}
	out_weights^ = new_clone(Array_F64{r.weights})
	return .Ok
}
