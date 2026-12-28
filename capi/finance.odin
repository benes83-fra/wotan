package capi

// The conversion of the C form of finance.Rate_Curve (the initial discount
// curve of the Hull-White and G2++ pricers), used by the generated wrappers.

import fin "../wotan/finance"

// A C discount function with its user data, called through a
// fin.Discount_Fn
@(private)
_Rate_Curve_Ctx :: struct {
	fn:        Finance_Rate_Curve_Fn,
	user_data: rawptr,
}

@(private)
_rate_curve_tramp :: proc(t: f64, user_data: rawptr) -> f64 {
	c := (^_Rate_Curve_Ctx)(user_data)
	return c.fn(t, c.user_data)
}

// The library curve of a C one, or why it is not valid; a Discount_Fn curve
// keeps its context in the temporary allocator (valid for the call)
@(private)
_rate_curve_in :: proc(c: ^Finance_Rate_Curve) -> (rc: fin.Rate_Curve, msg: string) {
	if c == nil {return 0, "the rate curve is NULL"}
	switch c.kind {
	case .Flat:
		return c.rate, ""
	case .Yield_Curve:
		if c.curve == nil {return 0, "the rate curve's curve is NULL"}
		return &(^Finance_YieldCurve)(c.curve).value, ""
	case .Discount_Fn:
		if c.fn == nil {return 0, "the rate curve's fn is NULL"}
		ctx := new_clone(_Rate_Curve_Ctx{c.fn, c.user_data}, context.temp_allocator)
		return fin.Discount_Curve{fn = _rate_curve_tramp, user_data = ctx}, ""
	}
	return 0, "the rate curve's kind is not a wotan_finance_rate_curve_kind"
}
