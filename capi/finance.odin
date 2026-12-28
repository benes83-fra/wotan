package capi

// Hand-written parts of finance: the conversion of the C form of
// finance.Rate_Curve (used by the generated wrappers) and the CPI index.

import "base:runtime"
import "core:math"
import "core:strings"
import fin "../wotan/finance"
import w "../wotan/core"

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

// ---------------------------------------------------------------------------
// CPI index
// ---------------------------------------------------------------------------

// A CPI index from published fixings: months (each the first of a month,
// consecutive and increasing) and their values, n of each (n may be 0 when a
// curve forecasts every month). The arrays are copied.
@(export, link_name = "wotan_finance_cpi_index_new")
wotan_finance_cpi_index_new :: proc "c" (months: [^]Core_Date, months_len: i64, values: [^]f64, values_len: i64, out: ^^Finance_CPIIndex) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_cpi_index_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	m, ok1 := _slice(months, months_len)
	v, ok2 := _slice(values, values_len)
	if !ok1 || !ok2 {return _fail_in(.Invalid_Argument, fn, "months or values is NULL or its length is negative")}
	if len(m) != len(v) {return _fail_in(.Invalid_Argument, fn, "needs one value per month")}
	for d, i in m {
		if _date_bad(d) || d == {} || d.day != 1 {return _fail_in(.Invalid_Argument, fn, "months must be valid dates on the first of a month")}
		if i > 0 {
			p := m[i - 1]
			next := Core_Date{p.year + (1 if p.month == 12 else 0), 1 if p.month == 12 else p.month + 1, 1}
			if d != next {return _fail_in(.Invalid_Argument, fn, "months must be consecutive")}
		}
	}
	idx := new(Finance_CPIIndex)
	idx.value.months = make([]w.Date, len(m))
	for d, i in m {idx.value.months[i] = _date_in(d)}
	idx.value.values = make([]f64, len(v))
	copy(idx.value.values, v)
	out^ = idx
	return .Ok
}

// Sets the zero inflation curve that forecasts the months after the
// fixings (NULL: none). The index borrows it: keep the curve until the index
// is freed or given another curve.
@(export, link_name = "wotan_finance_cpi_index_set_curve")
wotan_finance_cpi_index_set_curve :: proc "c" (index: ^Finance_CPIIndex, curve: ^Finance_ZeroInflationCurve) -> Status {
	context = _context()
	_clear_error()
	if index == nil {return _fail_in(.Invalid_Argument, "wotan_finance_cpi_index_set_curve", "index is NULL")}
	index.value.curve = nil if curve == nil else &curve.value
	return .Ok
}

// Frees a CPI index (NULL is ignored); its curve is not freed
@(export, link_name = "wotan_finance_cpi_index_free")
wotan_finance_cpi_index_free :: proc "c" (index: ^Finance_CPIIndex) {
	if index == nil {return}
	context = _context()
	delete(index.value.months)
	delete(index.value.values)
	free(index)
}

// ---------------------------------------------------------------------------
// Backtests
// ---------------------------------------------------------------------------

// The state of a running backtest, borrowed by a strategy for one call:
// read it and place orders with the wotan_finance_context_ functions
Finance_Strategy_Context :: struct {
	value: fin.StrategyContext,
}

// A strategy, called once per bar with the backtest's context
Finance_Strategy_Fn :: #type proc "c" (ctx: ^Finance_Strategy_Context, user_data: rawptr)

// A portfolio strategy, called on rebalancing bars: writes a target weight
// per symbol into out_weights (in the order of the run's symbols, n_symbols
// values, all 0 on entry); returns 0 to stop the backtest with
// WOTAN_STATUS_FAILED
Finance_Portfolio_Strategy_Fn :: #type proc "c" (ctx: ^Finance_Strategy_Context, out_weights: [^]f64, n_symbols: i64, user_data: rawptr) -> i32

// The side of an order (finance.OrderSide)
Finance_Order_Side :: enum i32 {
	Buy  = 0,
	Sell = 1,
}

// The type of an order (finance.OrderType)
Finance_Order_Type :: enum i32 {
	Market    = 0,
	Limit     = 1, // limit_price
	Stop      = 2, // stop_price
	StopLimit = 3, // stop_price, then limit_price
}

// What happened to a submitted order (finance.OrderStatus)
Finance_Order_Status :: enum i32 {
	Filled   = 0, // on the current bar
	Pending  = 1, // resting until it triggers or is cancelled
	Rejected = 2, // invalid quantity, trigger price or current price
}

// The numbers of a backtest result
Finance_Backtest_Summary :: struct {
	total_return:  f64,
	annual_return: f64, // geometric, bars / 252 years
	sharpe_ratio:  f64,
	max_drawdown:  f64, // <= 0
	win_rate:      f64,
	profit_factor: f64,
	total_trades:  i64, // fills
	round_trips:   i64, // closed round trips
	open_orders:   i64, // orders still resting at the end
}

// One fill of a backtest; its symbol comes from
// wotan_finance_backtest_result_get_fill_symbol
Finance_Backtest_Fill :: struct {
	order_id:    i64,
	side:        Finance_Order_Side,
	order_type:  Finance_Order_Type,
	quantity:    f64,
	limit_price: f64,
	stop_price:  f64,
	fill_price:  f64,
	fill_bar:    i64,
	commission:  f64,
}

// The result of a backtest: its equity curve, summary and fills. Free it with
// wotan_finance_backtest_result_free.
Finance_Backtest_Result :: struct {
	value: fin.BacktestResult,
	names: [dynamic]string, // the fills' symbols (owned)
}

// The backtest running on this thread: the C strategy, the symbols it named
// (copies, so that orders may keep them) and whether it failed
@(private)
_Bt_Run :: struct {
	fn:     Finance_Strategy_Fn,
	pfn:    Finance_Portfolio_Strategy_Fn,
	user:   rawptr,
	ctx:    ^fin.StrategyContext, // set on the first call
	names:  map[string]string,
	failed: bool,
}

@(private, thread_local)
_bt_run: ^_Bt_Run

@(private)
_bt_tramp :: proc(ctx: ^fin.StrategyContext) {
	r := _bt_run
	r.ctx = ctx
	r.fn((^Finance_Strategy_Context)(ctx), r.user)
}

@(private)
_bt_portfolio_tramp :: proc(ctx: ^fin.StrategyContext, allocator: runtime.Allocator) -> map[string]f64 {
	r := _bt_run
	r.ctx = ctx
	out := make(map[string]f64, allocator)
	if r.failed {return out}
	n := len(ctx.symbols)
	wts := make([]f64, n)
	defer delete(wts)
	if r.pfn((^Finance_Strategy_Context)(ctx), raw_data(wts), i64(n), r.user) == 0 {
		r.failed = true
		return out
	}
	for s, i in ctx.symbols {out[s] = wts[i]}
	return out
}

// a numeric column of the frame named name (and, for intrabar bars, its
// _Open, _High and _Low columns)
@(private)
_bt_column_bad :: proc(df: ^w.DataFrame, name: string, intrabar: bool) -> bool {
	has :: proc(df: ^w.DataFrame, name: string) -> bool {
		i, ok := df.name_to_index[name]
		return ok && df.columns[i].type == .Float
	}
	if !has(df, name) {return true}
	if intrabar {
		for suffix in ([]string{"_Open", "_High", "_Low"}) {
			if !has(df, _concat_tmp(name, suffix)) {return true}
		}
	}
	return false
}

@(private)
_concat_tmp :: proc(a, b: string) -> string {
	buf := make([]u8, len(a) + len(b), context.temp_allocator)
	copy(buf, a)
	copy(buf[len(a):], b)
	return string(buf)
}

// the context of the running backtest, or why ctx is not one
@(private)
_bt_ctx :: proc(c: ^Finance_Strategy_Context) -> (^fin.StrategyContext, string) {
	if c == nil {return nil, "ctx is NULL"}
	if _bt_run == nil || _bt_run.ctx != &c.value {return nil, "ctx is not the context of a backtest running on this thread"}
	return &c.value, ""
}

// a symbol of the frame as a string the run keeps (orders hold their symbol)
@(private)
_bt_symbol :: proc(ctx: ^fin.StrategyContext, sym: cstring) -> (string, string) {
	if sym == nil {return "", "symbol is NULL"}
	s := string(sym)
	if _bt_column_bad(ctx.data, s, ctx.config.intrabar) {return "", "symbol must name a float column of the frame (with _Open, _High and _Low columns for intrabar fills)"}
	if kept, ok := _bt_run.names[s]; ok {return kept, ""}
	kept := strings.clone(s, runtime.heap_allocator())
	_bt_run.names[kept] = kept
	return kept, ""
}

@(private)
_bt_config :: proc(initial_capital, commission_rate, slippage_rate, risk_free_rate: f64, intrabar: i32) -> fin.BacktestConfig {
	return {initial_capital = initial_capital, commission_rate = commission_rate, slippage_rate = slippage_rate, risk_free_rate = risk_free_rate, intrabar = intrabar != 0}
}

// runs a backtest with the C strategy of r; the result's symbols are copied
@(private)
_bt_execute :: proc(fn: string, df: ^Core_Dataframe, symbols: [^]cstring, symbols_len: i64, r: ^_Bt_Run, rebalance_frequency: i64, cfg: fin.BacktestConfig, out: ^^Finance_Backtest_Result) -> Status {
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if df == nil {return _fail_in(.Invalid_Argument, fn, "df is NULL")}
	syms, ok := _strings(symbols, symbols_len)
	if !ok || len(syms) == 0 {return _fail_in(.Invalid_Argument, fn, "symbols is NULL or empty")}
	for s in syms {if _bt_column_bad(&df.df, s, cfg.intrabar) {return _fail_in(.Invalid_Argument, fn, "every symbol must name a float column of df (with _Open, _High and _Low columns for intrabar fills)")}}
	if r.pfn != nil && rebalance_frequency < 1 {return _fail_in(.Invalid_Argument, fn, "rebalance_frequency must be at least 1")}
	r.names = make(map[string]string, runtime.heap_allocator())
	kept := make([]string, len(syms))
	defer delete(kept)
	for s, i in syms {
		if k, found := r.names[s]; found {kept[i] = k; continue}
		k := strings.clone(s, runtime.heap_allocator())
		r.names[k] = k
		kept[i] = k
	}
	prev := _bt_run
	_bt_run = r
	res: fin.BacktestResult
	if r.pfn != nil {
		res = fin.backtest_portfolio_run(&df.df, kept, _bt_portfolio_tramp, int(rebalance_frequency), cfg)
	} else {
		res = fin.backtest_run(&df.df, kept, _bt_tramp, cfg)
	}
	_bt_run = prev
	h := new_clone(Finance_Backtest_Result{value = res})
	// the fills' symbols point into the run's copies: copy them into the result
	own := make(map[string]string)
	defer delete(own)
	for &t in h.value.trades {
		k, found := own[t.order.symbol]
		if !found {
			k = strings.clone(t.order.symbol)
			own[t.order.symbol] = k
			append(&h.names, k)
		}
		t.order.symbol = k
	}
	for _, v in r.names {delete(v, runtime.heap_allocator())}
	delete(r.names)
	if r.failed {
		wotan_finance_backtest_result_free(h)
		return _fail_in(.Failed, fn, "the strategy reported a failure")
	}
	out^ = h
	return .Ok
}

// Runs strategy on every bar of df (rows in time order; each symbol a float
// column of prices, and for intrabar fills also <symbol>_Open, _High and _Low
// columns): pending orders are processed, the strategy is called with the
// context, and the portfolio is marked to the bar's prices. Commission and
// slippage are rates of the traded value; risk_free_rate enters the Sharpe
// ratio. The library's defaults: 100000, 0.001, 0.0005, 0.02, 0.
@(export, link_name = "wotan_finance_backtest_run")
wotan_finance_backtest_run :: proc "c" (
	df: ^Core_Dataframe,
	symbols: [^]cstring,
	symbols_len: i64,
	strategy: Finance_Strategy_Fn,
	user_data: rawptr,
	config_initial_capital, config_commission_rate, config_slippage_rate, config_risk_free_rate: f64,
	config_intrabar: i32,
	out: ^^Finance_Backtest_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_backtest_run"
	if strategy == nil {
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "strategy is NULL")
	}
	r := _Bt_Run{fn = strategy, user = user_data}
	return _bt_execute(fn, df, symbols, symbols_len, &r, 0, _bt_config(config_initial_capital, config_commission_rate, config_slippage_rate, config_risk_free_rate, config_intrabar), out)
}

// Runs a portfolio strategy on df as wotan_finance_backtest_run: every
// rebalance_frequency bars (from bar 0) it gives target weights, and market
// orders move each position to its weight of the portfolio's value (sells
// first, trades under 1% of the value skipped). The library's default
// rebalance_frequency is 21.
@(export, link_name = "wotan_finance_backtest_portfolio_run")
wotan_finance_backtest_portfolio_run :: proc "c" (
	df: ^Core_Dataframe,
	symbols: [^]cstring,
	symbols_len: i64,
	strategy: Finance_Portfolio_Strategy_Fn,
	user_data: rawptr,
	rebalance_frequency: i64,
	config_initial_capital, config_commission_rate, config_slippage_rate, config_risk_free_rate: f64,
	config_intrabar: i32,
	out: ^^Finance_Backtest_Result,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_backtest_portfolio_run"
	if strategy == nil {
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "strategy is NULL")
	}
	r := _Bt_Run{pfn = strategy, user = user_data}
	return _bt_execute(fn, df, symbols, symbols_len, &r, rebalance_frequency, _bt_config(config_initial_capital, config_commission_rate, config_slippage_rate, config_risk_free_rate, config_intrabar), out)
}

// Frees a backtest result (NULL is ignored)
@(export, link_name = "wotan_finance_backtest_result_free")
wotan_finance_backtest_result_free :: proc "c" (h: ^Finance_Backtest_Result) {
	if h == nil {return}
	context = _context()
	delete(h.value.equity_curve)
	delete(h.value.trades)
	for s in h.names {delete(s)}
	delete(h.names)
	free(h)
}

// The portfolio's value after each bar (borrowed); out_len gets the bars
@(export, link_name = "wotan_finance_backtest_result_get_equity_curve")
wotan_finance_backtest_result_get_equity_curve :: proc "c" (h: ^Finance_Backtest_Result, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0}
	if h == nil {return nil}
	if out_len != nil {out_len^ = i64(len(h.value.equity_curve))}
	return raw_data(h.value.equity_curve)
}

// The return, risk and trade numbers of a backtest
@(export, link_name = "wotan_finance_backtest_result_get_summary")
wotan_finance_backtest_result_get_summary :: proc "c" (h: ^Finance_Backtest_Result, out: ^Finance_Backtest_Summary) -> Status {
	context = _context()
	_clear_error()
	if h == nil || out == nil {return _fail_in(.Invalid_Argument, "wotan_finance_backtest_result_get_summary", "h or out is NULL")}
	v := &h.value
	out^ = {v.total_return, v.annual_return, v.sharpe_ratio, v.max_drawdown, v.win_rate, v.profit_factor, i64(v.total_trades), i64(v.round_trips), i64(v.open_orders)}
	return .Ok
}

// The number of fills
@(export, link_name = "wotan_finance_backtest_result_count_fills")
wotan_finance_backtest_result_count_fills :: proc "c" (h: ^Finance_Backtest_Result) -> i64 {
	return 0 if h == nil else i64(len(h.value.trades))
}

// Fill i
@(export, link_name = "wotan_finance_backtest_result_get_fill")
wotan_finance_backtest_result_get_fill :: proc "c" (h: ^Finance_Backtest_Result, i: i64, out: ^Finance_Backtest_Fill) -> Status {
	context = _context()
	_clear_error()
	if h == nil || out == nil || i < 0 || i >= i64(len(h.value.trades)) {return _fail_in(.Invalid_Argument, "wotan_finance_backtest_result_get_fill", "invalid handle, index or output")}
	t := h.value.trades[i]
	out^ = {i64(t.order_id), Finance_Order_Side(t.order.side), Finance_Order_Type(t.order.order_type), t.order.quantity, t.order.limit_price, t.order.stop_price, t.fill_price, i64(t.fill_time), t.commission}
	return .Ok
}

// The symbol of fill i into out_buf (see the text conventions); -1 for an
// invalid handle or index
@(export, link_name = "wotan_finance_backtest_result_get_fill_symbol")
wotan_finance_backtest_result_get_fill_symbol :: proc "c" (h: ^Finance_Backtest_Result, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.trades)) {return -1}
	return _copy_string(h.value.trades[i].order.symbol, out_buf, buf_len)
}

@(private)
_bt_plot :: proc(fn: string, h: ^Finance_Backtest_Result, path: cstring, out_ok: ^i32, drawdown: bool) -> Status {
	if h == nil || path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, fn, "h, path or out_ok is NULL")}
	ok := fin.plot_backtest_drawdown(&h.value, string(path)) if drawdown else fin.plot_equity_curve(&h.value, string(path))
	out_ok^ = 1 if ok else 0
	return .Ok
}

// Writes the equity curve as a PNG line chart to path; out_ok: whether it
// was written
@(export, link_name = "wotan_finance_plot_equity_curve")
wotan_finance_plot_equity_curve :: proc "c" (h: ^Finance_Backtest_Result, path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_plot("wotan_finance_plot_equity_curve", h, path, out_ok, false)
}

// Writes the drawdown of the equity curve as a PNG chart to path
@(export, link_name = "wotan_finance_plot_backtest_drawdown")
wotan_finance_plot_backtest_drawdown :: proc "c" (h: ^Finance_Backtest_Result, path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_plot("wotan_finance_plot_backtest_drawdown", h, path, out_ok, true)
}

// ---------------------------------------------------------------------------
// The context of a strategy (only inside its call)
// ---------------------------------------------------------------------------

// The current bar (row of the frame); -1 for a ctx that is not running
@(export, link_name = "wotan_finance_context_current_bar")
wotan_finance_context_current_bar :: proc "c" (c: ^Finance_Strategy_Context) -> i64 {
	context = _context()
	ctx, msg := _bt_ctx(c)
	if msg != "" {return -1}
	return i64(ctx.current_bar)
}

// The symbol's price at bar (0 ..= the current bar: no look-ahead)
@(export, link_name = "wotan_finance_context_get_price_at")
wotan_finance_context_get_price_at :: proc "c" (c: ^Finance_Strategy_Context, symbol: cstring, bar: i64, out: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_context_get_price_at"
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	s, smsg := _bt_symbol(ctx, symbol)
	if smsg != "" {return _fail_in(.Invalid_Argument, fn, smsg)}
	if bar < 0 || bar > i64(ctx.current_bar) {return _fail_in(.Invalid_Argument, fn, "bar must be in 0 ..= the current bar")}
	v, null := w.column_at_float(w.column(ctx.data, s), int(bar))
	out^ = math.nan_f64() if null else v
	return .Ok
}

// The symbol's price at the current bar
@(export, link_name = "wotan_finance_context_get_price")
wotan_finance_context_get_price :: proc "c" (c: ^Finance_Strategy_Context, symbol: cstring, out: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_context_get_price"
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	s, smsg := _bt_symbol(ctx, symbol)
	if smsg != "" {return _fail_in(.Invalid_Argument, fn, smsg)}
	out^ = fin.context_get_price(ctx, s)
	return .Ok
}

// The portfolio's cash
@(export, link_name = "wotan_finance_context_cash")
wotan_finance_context_cash :: proc "c" (c: ^Finance_Strategy_Context, out: ^f64) -> Status {
	context = _context()
	_clear_error()
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_finance_context_cash", msg)}
	if out == nil {return _fail_in(.Invalid_Argument, "wotan_finance_context_cash", "out is NULL")}
	out^ = ctx.portfolio.cash
	return .Ok
}

// The position in symbol: its quantity (negative when short; 0 without one)
// and average price
@(export, link_name = "wotan_finance_context_position")
wotan_finance_context_position :: proc "c" (c: ^Finance_Strategy_Context, symbol: cstring, out_quantity, out_avg_price: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_context_position"
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if out_quantity == nil || out_avg_price == nil {return _fail_in(.Invalid_Argument, fn, "an output is NULL")}
	if symbol == nil {return _fail_in(.Invalid_Argument, fn, "symbol is NULL")}
	out_quantity^, out_avg_price^ = 0, 0
	if p, ok := ctx.portfolio.positions[string(symbol)]; ok {out_quantity^, out_avg_price^ = p.quantity, p.avg_price}
	return .Ok
}

// Submits an order: a market order fills at the current price (with
// slippage), others rest until their limit or stop price is reached.
// out_id gets its id (0 when rejected), out_status what happened.
@(export, link_name = "wotan_finance_context_submit_order")
wotan_finance_context_submit_order :: proc "c" (
	c: ^Finance_Strategy_Context,
	symbol: cstring,
	side: Finance_Order_Side,
	quantity: f64,
	order_type: Finance_Order_Type,
	limit_price, stop_price: f64,
	out_id: ^i64,
	out_status: ^Finance_Order_Status,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_context_submit_order"
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if out_id == nil || out_status == nil {return _fail_in(.Invalid_Argument, fn, "out_id or out_status is NULL")}
	if side < min(Finance_Order_Side) || side > max(Finance_Order_Side) {return _fail_in(.Invalid_Argument, fn, "side is not a wotan_finance_order_side")}
	if order_type < min(Finance_Order_Type) || order_type > max(Finance_Order_Type) {return _fail_in(.Invalid_Argument, fn, "order_type is not a wotan_finance_order_type")}
	s, smsg := _bt_symbol(ctx, symbol)
	if smsg != "" {return _fail_in(.Invalid_Argument, fn, smsg)}
	id, st := fin.context_submit_order(ctx, {symbol = s, side = fin.OrderSide(side), quantity = quantity, order_type = fin.OrderType(order_type), limit_price = limit_price, stop_price = stop_price})
	out_id^, out_status^ = i64(id), Finance_Order_Status(st)
	return .Ok
}

// Cancels a resting order; out_ok: whether it was resting
@(export, link_name = "wotan_finance_context_cancel_order")
wotan_finance_context_cancel_order :: proc "c" (c: ^Finance_Strategy_Context, id: i64, out_ok: ^i32) -> Status {
	context = _context()
	_clear_error()
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_finance_context_cancel_order", msg)}
	if out_ok == nil {return _fail_in(.Invalid_Argument, "wotan_finance_context_cancel_order", "out_ok is NULL")}
	out_ok^ = 1 if fin.context_cancel_order(ctx, int(id)) else 0
	return .Ok
}

// Fills the resting orders the current bar reaches (the runner does this
// before calling the strategy)
@(export, link_name = "wotan_finance_context_process_pending_orders")
wotan_finance_context_process_pending_orders :: proc "c" (c: ^Finance_Strategy_Context) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_finance_context_process_pending_orders", msg)}
	fin.context_process_pending_orders(ctx)
	return .Ok
}

// ---------------------------------------------------------------------------
// The library's strategies, called from a strategy with its context
// ---------------------------------------------------------------------------

@(private)
_bt_strategy_in :: proc(fn: string, c: ^Finance_Strategy_Context, syms: ..cstring) -> (ctx: ^fin.StrategyContext, names: [2]string, st: Status) {
	msg: string
	ctx, msg = _bt_ctx(c)
	if msg != "" {return nil, {}, _fail_in(.Invalid_Argument, fn, msg)}
	for s, i in syms {
		names[i], msg = _bt_symbol(ctx, s)
		if msg != "" {return nil, {}, _fail_in(.Invalid_Argument, fn, msg)}
	}
	return ctx, names, .Ok
}

// SMA crossover: buys position_size of the cash when the fast average crosses
// above the slow one, sells the position on the cross back (1 <= fast_period
// <= slow_period)
@(export, link_name = "wotan_finance_sma_crossover_strategy")
wotan_finance_sma_crossover_strategy :: proc "c" (c: ^Finance_Strategy_Context, symbol: cstring, fast_period, slow_period: i64, position_size: f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_sma_crossover_strategy"
	ctx, n, st := _bt_strategy_in(fn, c, symbol)
	if st != .Ok {return st}
	if fast_period < 1 || fast_period > slow_period || slow_period > 1 << 24 {return _fail_in(.Invalid_Argument, fn, "needs 1 <= fast_period <= slow_period")}
	fin.sma_crossover_strategy(ctx, n[0], int(fast_period), int(slow_period), position_size)
	return .Ok
}

// Mean reversion: buys below the lookback mean minus num_std_dev standard
// deviations, sells above the mean plus them (lookback >= 2)
@(export, link_name = "wotan_finance_mean_reversion_strategy")
wotan_finance_mean_reversion_strategy :: proc "c" (c: ^Finance_Strategy_Context, symbol: cstring, lookback: i64, num_std_dev, position_size: f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_mean_reversion_strategy"
	ctx, n, st := _bt_strategy_in(fn, c, symbol)
	if st != .Ok {return st}
	if lookback < 2 || lookback > 1 << 24 {return _fail_in(.Invalid_Argument, fn, "needs lookback >= 2")}
	fin.mean_reversion_strategy(ctx, n[0], int(lookback), num_std_dev, position_size)
	return .Ok
}

// Momentum: long while the return over lookback bars is positive
@(export, link_name = "wotan_finance_momentum_strategy")
wotan_finance_momentum_strategy :: proc "c" (c: ^Finance_Strategy_Context, symbol: cstring, lookback: i64, position_size: f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_finance_momentum_strategy"
	ctx, n, st := _bt_strategy_in(fn, c, symbol)
	if st != .Ok {return st}
	if lookback < 1 || lookback > 1 << 24 {return _fail_in(.Invalid_Argument, fn, "needs lookback >= 1")}
	fin.momentum_strategy(ctx, n[0], int(lookback), position_size)
	return .Ok
}

@(private)
_bt_pairs :: proc(fn: string, c: ^Finance_Strategy_Context, symbol1, symbol2: cstring, lookback: i64, entry_z_score, exit_z_score, position_size: f64, full: bool) -> Status {
	ctx, n, st := _bt_strategy_in(fn, c, symbol1, symbol2)
	if st != .Ok {return st}
	if lookback < 2 || lookback > 1 << 24 {return _fail_in(.Invalid_Argument, fn, "needs lookback >= 2")}
	if full {
		fin.pairs_trading_full(ctx, n[0], n[1], int(lookback), entry_z_score, exit_z_score, position_size)
	} else {
		fin.pairs_trading_strategy(ctx, n[0], n[1], int(lookback), entry_z_score, exit_z_score, position_size)
	}
	return .Ok
}

// Pairs trading on the spread of symbol1 and symbol2 (z-score over lookback
// bars, entering beyond entry_z_score, leaving inside exit_z_score); trades
// symbol1 only
@(export, link_name = "wotan_finance_pairs_trading_strategy")
wotan_finance_pairs_trading_strategy :: proc "c" (c: ^Finance_Strategy_Context, symbol1, symbol2: cstring, lookback: i64, entry_z_score, exit_z_score, position_size: f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_pairs("wotan_finance_pairs_trading_strategy", c, symbol1, symbol2, lookback, entry_z_score, exit_z_score, position_size, false)
}

// Pairs trading as wotan_finance_pairs_trading_strategy, trading both legs
// with a hedge ratio
@(export, link_name = "wotan_finance_pairs_trading_full")
wotan_finance_pairs_trading_full :: proc "c" (c: ^Finance_Strategy_Context, symbol1, symbol2: cstring, lookback: i64, entry_z_score, exit_z_score, position_size: f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_pairs("wotan_finance_pairs_trading_full", c, symbol1, symbol2, lookback, entry_z_score, exit_z_score, position_size, true)
}

@(private)
_bt_weights :: proc(fn: string, c: ^Finance_Strategy_Context, kind: int, lookback: i64, out_weights: [^]f64, out_len: i64) -> Status {
	ctx, msg := _bt_ctx(c)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if out_weights == nil || out_len != i64(len(ctx.symbols)) {return _fail_in(.Invalid_Argument, fn, "out_weights needs one value per symbol of the run")}
	if kind != 0 && (lookback < 2 || lookback > 1 << 24) {return _fail_in(.Invalid_Argument, fn, "needs lookback >= 2")}
	m: map[string]f64
	switch kind {
	case 0:
		m = fin.portfolio_equal_weight(ctx, context.temp_allocator)
	case 1:
		m = fin.portfolio_inverse_volatility(ctx, context.temp_allocator, int(lookback))
	case:
		m = fin.portfolio_min_variance(ctx, context.temp_allocator, int(lookback))
	}
	for s, i in ctx.symbols {out_weights[i] = m[s] or_else 0}
	return .Ok
}

// Equal weights: 95% of the portfolio spread evenly over the run's symbols,
// into out_weights (in the run's symbol order, out_len = their number)
@(export, link_name = "wotan_finance_portfolio_equal_weight")
wotan_finance_portfolio_equal_weight :: proc "c" (c: ^Finance_Strategy_Context, out_weights: [^]f64, out_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_weights("wotan_finance_portfolio_equal_weight", c, 0, 0, out_weights, out_len)
}

// Inverse-volatility weights over the last lookback bars (the library's
// default 60)
@(export, link_name = "wotan_finance_portfolio_inverse_volatility")
wotan_finance_portfolio_inverse_volatility :: proc "c" (c: ^Finance_Strategy_Context, lookback: i64, out_weights: [^]f64, out_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_weights("wotan_finance_portfolio_inverse_volatility", c, 1, lookback, out_weights, out_len)
}

// Minimum-variance weights over the last lookback bars (the library's
// default 120)
@(export, link_name = "wotan_finance_portfolio_min_variance")
wotan_finance_portfolio_min_variance :: proc "c" (c: ^Finance_Strategy_Context, lookback: i64, out_weights: [^]f64, out_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _bt_weights("wotan_finance_portfolio_min_variance", c, 2, lookback, out_weights, out_len)
}
