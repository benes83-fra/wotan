package capi

import "base:runtime"
import fin "../finance"

Finance_Option_Type :: enum i32 {
	Call,
	Put,
}
#assert(len(Finance_Option_Type) == len(fin.OptionType))

// The price and Greeks of a European option
Finance_Greeks :: struct {
	price: f64,
	delta: f64, // dV/dS
	gamma: f64, // d2V/dS2
	vega:  f64, // per percentage point of sigma (dV/dsigma / 100)
	theta: f64, // per calendar day, the change as time passes (dV/dt / 365)
	rho:   f64, // per percentage point of r (dV/dr / 100)
}

// Black-Scholes price and Greeks of a European option on a stock without
// dividends: S spot, K strike, T years to expiry, r continuous rate, sigma
// volatility.
@(export, link_name = "wotan_finance_black_scholes")
wotan_finance_black_scholes :: proc "c" (
	S, K, T, r, sigma: f64,
	option_type: Finance_Option_Type,
	out: ^Finance_Greeks,
) -> Status {
	context = runtime.default_context()
	_clear_error()
	if out == nil || option_type < min(Finance_Option_Type) || option_type > max(Finance_Option_Type) {
		return _fail(.Invalid_Argument, "wotan_finance_black_scholes: out is NULL or option_type is not valid")
	}
	if !(S > 0) || !(K > 0) || !(T > 0) || !(sigma > 0) || r != r {
		return _fail(
			.Invalid_Argument,
			"wotan_finance_black_scholes: S, K, T and sigma must be positive and r a number",
		)
	}
	g := fin.compute_greeks(S, K, T, r, sigma, fin.OptionType(option_type))
	out^ = {g.price, g.delta, g.gamma, g.vega, g.theta, g.rho}
	return .Ok
}
