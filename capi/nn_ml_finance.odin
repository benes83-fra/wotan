package capi

// Hand-written wrappers of the ml_finance neural models whose procedures take
// tensors or an optimizer: DeepLOB (made here, as its configuration holds an
// nn enum) with its order-book windows and normalisation, the forward passes
// and training of N-BEATS and PatchTST, the PPO agent with its rollout buffer
// and the two trading environments. Every procedure checks its shapes first
// and fails with WOTAN_INVALID_ARGUMENT instead of stopping the process.

import "base:runtime"
import "core:fmt"
import "core:math"
import la "../wotan/linalg"
import nn "../wotan/nn"
import mlf "../wotan/ml_finance"
import wt "../wotan/tensor"

// The sequence layer of a DeepLOB model (nn.SeqBackend)
Nn_Seq_Backend :: enum i32 {
	LSTM  = 0,
	GRU   = 1,
	Mamba = 2,
	TCN   = 3, // 3 causal TCN blocks, kernel 3, dilations 1, 2, 4
}

// A copy of a tensor's values as a new [1, n] leaf (the shape the models'
// first linear layer expects of one state)
@(private)
_row_copy :: proc(x: ^Tensor) -> ^wt.Tensor {
	v := wt.tensor_values(_tt(x))
	return wt.tensor_new(la.matrix_from_flat(v, 1, len(v)), false)
}

// The [rows, cols] matrix of a tensor made by wotan_tensor_new (or an op)
@(private)
_rc :: proc(x: ^Tensor) -> (rows, cols: i64) {
	return i64(x.value.data.rows), i64(x.value.data.cols)
}

// ---------------------------------------------------------------------------
// DeepLOB
// ---------------------------------------------------------------------------

// A DeepLOB classifier of limit-order-book windows [batch, 3, time_steps,
// price_levels] (mid, spread and imbalance per level): two 3x3 convolutions,
// 2x2 max pooling, an inception block, a sequence layer over the pooled steps
// and a linear head on its last step giving num_classes logits. dropout_prob
// applies to the last step in training mode (0 means the default 0.3). The
// model starts in training mode (wotan_ml_finance_deeplob_eval). Free it with
// wotan_ml_finance_deeplob_free.
@(export, link_name = "wotan_ml_finance_deeplob_new")
wotan_ml_finance_deeplob_new :: proc "c" (
	time_steps, price_levels, num_classes, hidden_dim: i64,
	dropout_prob: f64,
	seq_backend: Nn_Seq_Backend,
	out: ^^Ml_Finance_DeepLOB,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_deeplob_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if time_steps < 2 || price_levels < 2 || num_classes < 1 || hidden_dim < 1 {
		return _fail_in(.Invalid_Argument, fn, "time_steps and price_levels must be at least 2 (pooled by 2), num_classes and hidden_dim at least 1")
	}
	if !(dropout_prob >= 0 && dropout_prob < 1) {return _fail_in(.Invalid_Argument, fn, "dropout_prob must be in [0, 1)")}
	if seq_backend < .LSTM || seq_backend > .TCN {return _fail_in(.Invalid_Argument, fn, "seq_backend is not a wotan_nn_seq_backend")}
	feat := 32 * (price_levels / 2)
	if !_fits(time_steps, price_levels, 32) || !_fits(feat, 4 * hidden_dim) || !_fits(hidden_dim, 4 * hidden_dim) || !_fits(hidden_dim, num_classes) {
		return _fail_in(.Invalid_Argument, fn, "the model exceeds 2^28 values per tensor")
	}
	cfg := mlf.DeepLOBConfig {
		time_steps   = int(time_steps),
		price_levels = int(price_levels),
		num_classes  = int(num_classes),
		hidden_dim   = int(hidden_dim),
		dropout_prob = dropout_prob,
		seq_backend  = nn.SeqBackend(seq_backend),
	}
	out^ = (^Ml_Finance_DeepLOB)(mlf.deeplob_new(cfg))
	return .Ok
}

// Logits [batch, num_classes] (a node of the graph) of windows of logical
// shape [batch, 3, T, price_levels], T >= 2 (any number of steps; the model's
// time_steps is not checked). With the Mamba sequence layer, batch * (T / 2)
// must exceed 1.
@(export, link_name = "wotan_ml_finance_deeplob_forward")
wotan_ml_finance_deeplob_forward :: proc "c" (model: ^Ml_Finance_DeepLOB, input: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_deeplob_forward"
	if s := _begin(fn, out, input); s != .Ok {return s}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	c := model.value.config
	sh := input.value.shape
	if sh[0] < 1 || sh[1] != 3 || sh[2] < 2 || sh[3] != c.price_levels || sh[0] * sh[1] * sh[2] * sh[3] != _numel(input) {
		return _fail_in(.Invalid_Argument, fn, fmt.tprintf("input must have the logical shape [batch, 3, T >= 2, %d]", c.price_levels))
	}
	B, T := i64(sh[0]), i64(sh[2])
	if c.seq_backend == .Mamba && B * (T / 2) == 1 {return _fail_in(.Invalid_Argument, fn, "the Mamba sequence layer needs batch * (T / 2) > 1")}
	if !_fits(B, 32, T, i64(c.price_levels)) || !_fits(B, T, 4 * i64(c.hidden_dim)) {return _fail_in(.Invalid_Argument, fn, "the batch exceeds 2^28 values per tensor")}
	out^ = _th(mlf.deeplob_forward(&model.value, _tt(input)))
	return .Ok
}

// Registers all trainable parameters of the model with the optimizer
@(export, link_name = "wotan_ml_finance_deeplob_add_to_adam")
wotan_ml_finance_deeplob_add_to_adam :: proc "c" (model: ^Ml_Finance_DeepLOB, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if model == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_deeplob_add_to_adam", "model or opt is NULL")}
	mlf.deeplob_add_to_adam(&model.value, &opt.value)
	return .Ok
}

// The inception block of a DeepLOB model (wotan_ml_finance_deeplob_get_
// inception) on x of logical shape [batch, 32, h, w]: 1x1, 1x1-3x3 and
// 1x1-5x5 branches with ReLU, concatenated to [batch, 32, h, w] (graph).
@(export, link_name = "wotan_ml_finance_inception_block_forward")
wotan_ml_finance_inception_block_forward :: proc "c" (block: ^Ml_Finance_InceptionBlock, x: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_inception_block_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if block == nil {return _fail_in(.Invalid_Argument, fn, "block is NULL")}
	sh := x.value.shape
	cin := block.value.b1_1x1.in_channels
	if sh[0] < 1 || sh[1] != cin || sh[2] < 1 || sh[3] < 1 || sh[0] * sh[1] * sh[2] * sh[3] != _numel(x) {
		return _fail_in(.Invalid_Argument, fn, fmt.tprintf("x must have the logical shape [batch, %d, h, w]", cin))
	}
	if !_fits(i64(sh[0]), i64(cin), i64(sh[2] + 4), i64(sh[3] + 4)) || !_fits(i64(sh[2]), i64(sh[3]), 25 * i64(cin)) {
		return _fail_in(.Invalid_Argument, fn, "x exceeds 2^28 values per tensor")
	}
	out^ = _th(mlf.inception_block_forward(&block.value, _tt(x)))
	return .Ok
}

// DeepLOB windows and labels from a LOBSTER order book: book is n_rows events
// row-major [n_rows, 4 * levels], per level (ask price, ask size, bid price,
// bid size). Window w covers events w .. w + time_steps - 1; its label is the
// move after it (2 up, 0 down, 1 within ±threshold of the mean level-1 mid of
// the next horizon events) and future_return the level-1 mid horizon events
// later over the last one, minus 1. out_inputs is a new leaf of logical shape
// [n, 3, time_steps, levels] (mid, spread and imbalance per level, not
// normalised; free it with wotan_tensor_free), n = n_rows - time_steps -
// horizon + 1; too few rows: WOTAN_FAILED.
@(export, link_name = "wotan_ml_finance_deeplob_lobster_windows")
wotan_ml_finance_deeplob_lobster_windows :: proc "c" (
	book: [^]f64,
	book_len: i64,
	n_rows, levels, time_steps, horizon: i64,
	threshold: f64,
	out_inputs: ^^Tensor,
	out_labels: ^^Array_I64,
	out_future_returns: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_deeplob_lobster_windows"
	if s := _begin(fn, out_inputs); s != .Ok {return s}
	if out_labels == nil || out_future_returns == nil {return _fail_in(.Invalid_Argument, fn, "out_labels or out_future_returns is NULL")}
	out_labels^, out_future_returns^ = nil, nil
	b, ok := _slice(book, book_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "book is NULL or its length is negative")}
	if levels < 1 || time_steps < 1 || horizon < 1 || n_rows < 0 || !_fits(n_rows, 4, levels) {
		return _fail_in(.Invalid_Argument, fn, "levels, time_steps and horizon must be at least 1")
	}
	if book_len != n_rows * 4 * levels {return _fail_in(.Invalid_Argument, fn, "book must hold n_rows * 4 * levels values")}
	if math.is_nan(threshold) {return _fail_in(.Invalid_Argument, fn, "threshold is NaN")}
	n := n_rows - time_steps - horizon + 1
	if n < 1 {return _fail_in(.Failed, fn, "too few rows: n_rows must exceed time_steps + horizon - 1")}
	if !_fits(n, 4, time_steps, levels) {return _fail_in(.Invalid_Argument, fn, "the windows exceed 2^28 values")}
	inputs, labels, fut := mlf.deeplob_lobster_windows(b, int(n_rows), int(levels), int(time_steps), int(horizon), threshold)
	lab := make([]i64, len(labels))
	for v, i in labels {lab[i] = i64(v)}
	delete(labels)
	out_inputs^ = _th(inputs)
	out_labels^ = new_clone(Array_I64{lab})
	out_future_returns^ = new_clone(Array_F64{fut})
	return .Ok
}

// The mean and standard deviation of every channel and level over the windows
// and time steps of x (logical shape [n, c, T, levels]), each c * levels
// values channel-major; a constant feature gets the standard deviation 1. Fit
// them on the training windows and apply them to all with
// wotan_ml_finance_deeplob_norm_apply.
@(export, link_name = "wotan_ml_finance_deeplob_norm_fit")
wotan_ml_finance_deeplob_norm_fit :: proc "c" (x: ^Tensor, out_mean, out_std: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_deeplob_norm_fit"
	if x == nil || out_mean == nil || out_std == nil {return _fail_in(.Invalid_Argument, fn, "x, out_mean or out_std is NULL")}
	out_mean^, out_std^ = nil, nil
	sh := x.value.shape
	if sh[0] < 1 || sh[1] < 1 || sh[2] < 1 || sh[3] < 1 || sh[0] * sh[1] * sh[2] * sh[3] != _numel(x) {
		return _fail_in(.Invalid_Argument, fn, "x must have a logical shape [n, c, T, levels]")
	}
	nm := mlf.deeplob_norm_fit(_tt(x))
	out_mean^ = new_clone(Array_F64{nm.mean})
	out_std^ = new_clone(Array_F64{nm.std})
	return .Ok
}

// In place: x <- (x - mean) / std per channel and level, with the c * levels
// values of wotan_ml_finance_deeplob_norm_fit
@(export, link_name = "wotan_ml_finance_deeplob_norm_apply")
wotan_ml_finance_deeplob_norm_apply :: proc "c" (x: ^Tensor, mean: [^]f64, mean_len: i64, std: [^]f64, std_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_deeplob_norm_apply"
	if x == nil {return _fail_in(.Invalid_Argument, fn, "x is NULL")}
	m, ok := _slice(mean, mean_len)
	s, ok2 := _slice(std, std_len)
	if !ok || !ok2 {return _fail_in(.Invalid_Argument, fn, "mean or std is NULL or its length is negative")}
	sh := x.value.shape
	if sh[0] < 1 || sh[1] < 1 || sh[2] < 1 || sh[3] < 1 || sh[0] * sh[1] * sh[2] * sh[3] != _numel(x) {
		return _fail_in(.Invalid_Argument, fn, "x must have a logical shape [n, c, T, levels]")
	}
	if len(m) != sh[1] * sh[3] || len(s) != len(m) {return _fail_in(.Invalid_Argument, fn, "mean and std must hold c * levels values each")}
	mlf.deeplob_norm_apply(_tt(x), mlf.DeepLOBNorm{mean = m, std = s})
	return .Ok
}

// ---------------------------------------------------------------------------
// N-BEATS
// ---------------------------------------------------------------------------

@(private)
_nbeats_bad :: proc(m: ^Ml_Finance_NBeats, x, y: ^Tensor) -> string {
	c := m.value.config
	B, cols := _rc(x)
	if B < 1 || cols != i64(c.input_size) {return fmt.tprintf("x must be a [batch, %d] matrix", c.input_size)}
	if y != nil {
		yr, yc := _rc(y)
		if yr != B || yc != i64(c.horizon) {return fmt.tprintf("y must be a [%d, %d] matrix", B, c.horizon)}
	}
	widest := i64(max(c.input_size, c.horizon, c.layer_size, c.seasonality_layer_size))
	for &b in m.value.blocks {widest = max(widest, i64(b.theta.weights.data.cols))}
	if !_fits(B, widest) {return "the batch exceeds 2^28 values per tensor"}
	return ""
}

// Forecasts [batch, horizon] (a node of the graph) of windows x [batch,
// input_size] (oldest value first)
@(export, link_name = "wotan_ml_finance_nbeats_forward")
wotan_ml_finance_nbeats_forward :: proc "c" (model: ^Ml_Finance_NBeats, x: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_nbeats_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	if msg := _nbeats_bad(model, x, nil); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _th(mlf.nbeats_forward(&model.value, _tt(x), wt._scope_or(context.allocator)))
	return .Ok
}

// One training step: the mean squared error of the forecasts of x [batch,
// input_size] against y [batch, horizon], gradients zeroed, back-propagated
// and one Adam step (register the parameters with
// wotan_ml_finance_nbeats_parameters first). out_loss gets the loss before
// the step. The graph lives in the model's own scope.
@(export, link_name = "wotan_ml_finance_nbeats_train_step")
wotan_ml_finance_nbeats_train_step :: proc "c" (model: ^Ml_Finance_NBeats, x, y: ^Tensor, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_nbeats_train_step"
	if model == nil || x == nil || y == nil || opt == nil || out_loss == nil {return _fail_in(.Invalid_Argument, fn, "model, x, y, opt or out_loss is NULL")}
	if msg := _nbeats_bad(model, x, y); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out_loss^ = mlf.nbeats_train_step(&model.value, _tt(x), _tt(y), &opt.value)
	return .Ok
}

// Forecasts of x [batch, input_size] without a graph: batch * horizon values
// row-major
@(export, link_name = "wotan_ml_finance_nbeats_predict")
wotan_ml_finance_nbeats_predict :: proc "c" (model: ^Ml_Finance_NBeats, x: ^Tensor, out: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_nbeats_predict"
	if model == nil || x == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "model, x or out is NULL")}
	out^ = nil
	if msg := _nbeats_bad(model, x, nil); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = new_clone(Array_F64{mlf.nbeats_predict(&model.value, _tt(x))})
	return .Ok
}

// The trainable tensors of the model (each distinct block's layers, then its
// theta head; weights and biases), borrowed, in a list
@(export, link_name = "wotan_ml_finance_nbeats_parameters")
wotan_ml_finance_nbeats_parameters :: proc "c" (model: ^Ml_Finance_NBeats, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	if model == nil || out == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_nbeats_parameters", "model or out is NULL")}
	ps := mlf.nbeats_parameters(&model.value)
	out^ = _tensor_list(ps[:])
	delete(ps)
	return .Ok
}

@(private)
_tensor_list :: proc(ps: []^wt.Tensor) -> ^Tensor_List {
	items := make([]^Tensor, len(ps))
	for p, i in ps {items[i] = _th(p)}
	return new_clone(Tensor_List{items})
}

// ---------------------------------------------------------------------------
// PatchTST
// ---------------------------------------------------------------------------

// x [R, input_size], y (if any) R * horizon values, channels NULL (all 0) or
// R channel indices below config.channels
@(private)
_patchtst_bad :: proc(m: ^Ml_Finance_PatchTST, x, y: ^Tensor, channels: []i64) -> string {
	c := m.value.config
	R, cols := _rc(x)
	if R < 1 || cols != i64(c.input_size) {return fmt.tprintf("x must be a [rows, %d] matrix", c.input_size)}
	if y != nil && i64(_numel(y)) != R * i64(c.horizon) {return fmt.tprintf("y must hold rows * horizon = %d values", R * i64(c.horizon))}
	if channels != nil {
		if i64(len(channels)) != R {return "channels must hold one index per row of x (or be NULL)"}
		for ch in channels {if ch < 0 || ch >= i64(c.channels) {return fmt.tprintf("a channel is outside 0 ..< %d", c.channels)}}
	}
	np, d := i64(m.value.n_patches), i64(c.d_model)
	if !_fits(R, np, max(d, i64(c.d_ff), i64(c.patch_len))) || !_fits(R, i64(c.n_heads), np, np) || !_fits(R * np, np) || !_fits(R, max(np * d, i64(c.input_size), i64(c.horizon))) {
		return "the batch exceeds 2^28 values per tensor"
	}
	return ""
}

@(private)
_channels :: proc(ch: [^]i64, n: i64) -> ([]i64, []int, bool) {
	c, ok := _slice(ch, n)
	if !ok {return nil, nil, false}
	if len(c) == 0 {return nil, nil, true}
	out := make([]int, len(c), context.temp_allocator)
	for v, i in c {out[i] = int(v)}
	return c, out, true
}

// Forecasts (a node of the graph) of the rows of x [R, input_size], each row
// one channel of one sample: R * horizon values with logical shape [R,
// horizon, 1, 1]. channels (channels_len = R) picks each row's RevIN
// parameters; NULL with channels_len 0 uses channel 0 for all.
@(export, link_name = "wotan_ml_finance_patchtst_forward")
wotan_ml_finance_patchtst_forward :: proc "c" (model: ^Ml_Finance_PatchTST, x: ^Tensor, channels: [^]i64, channels_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_patchtst_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	c64, ch, ok := _channels(channels, channels_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "channels is NULL or its length is negative")}
	if msg := _patchtst_bad(model, x, nil, c64); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _th(mlf.patchtst_forward(&model.value, _tt(x), ch, wt._scope_or(context.allocator)))
	return .Ok
}

// The mean squared error (a node of the graph) of the forecasts of x against
// y (R * horizon values, row-major)
@(export, link_name = "wotan_ml_finance_patchtst_loss")
wotan_ml_finance_patchtst_loss :: proc "c" (model: ^Ml_Finance_PatchTST, x, y: ^Tensor, channels: [^]i64, channels_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_patchtst_loss"
	if s := _begin(fn, out, x, y); s != .Ok {return s}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	c64, ch, ok := _channels(channels, channels_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "channels is NULL or its length is negative")}
	if msg := _patchtst_bad(model, x, y, c64); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _th(mlf.patchtst_loss(&model.value, _tt(x), _tt(y), ch, wt._scope_or(context.allocator)))
	return .Ok
}

// One training step on the mean squared error (gradients zeroed, one Adam
// step; register wotan_ml_finance_patchtst_parameters first); out_loss gets
// the loss before the step. The graph lives in the model's own scope.
@(export, link_name = "wotan_ml_finance_patchtst_train_step")
wotan_ml_finance_patchtst_train_step :: proc "c" (model: ^Ml_Finance_PatchTST, x, y: ^Tensor, channels: [^]i64, channels_len: i64, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_patchtst_train_step"
	if model == nil || x == nil || y == nil || opt == nil || out_loss == nil {return _fail_in(.Invalid_Argument, fn, "model, x, y, opt or out_loss is NULL")}
	c64, ch, ok := _channels(channels, channels_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "channels is NULL or its length is negative")}
	if msg := _patchtst_bad(model, x, y, c64); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out_loss^ = mlf.patchtst_train_step(&model.value, _tt(x), _tt(y), ch, &opt.value)
	return .Ok
}

// Forecasts of x without a graph: R * horizon values row-major
@(export, link_name = "wotan_ml_finance_patchtst_predict")
wotan_ml_finance_patchtst_predict :: proc "c" (model: ^Ml_Finance_PatchTST, x: ^Tensor, channels: [^]i64, channels_len: i64, out: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_patchtst_predict"
	if model == nil || x == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "model, x or out is NULL")}
	out^ = nil
	c64, ch, ok := _channels(channels, channels_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "channels is NULL or its length is negative")}
	if msg := _patchtst_bad(model, x, nil, c64); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = new_clone(Array_F64{mlf.patchtst_predict(&model.value, _tt(x), ch)})
	return .Ok
}

// The trainable tensors (embedding, positional encoding, encoder blocks,
// head, RevIN), borrowed, in a list
@(export, link_name = "wotan_ml_finance_patchtst_parameters")
wotan_ml_finance_patchtst_parameters :: proc "c" (model: ^Ml_Finance_PatchTST, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	if model == nil || out == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_patchtst_parameters", "model or out is NULL")}
	ps := mlf.patchtst_parameters(&model.value)
	out^ = _tensor_list(ps[:])
	delete(ps)
	return .Ok
}

// ---------------------------------------------------------------------------
// PPO
// ---------------------------------------------------------------------------

// The averages of a PPO update over its samples
Ml_Finance_PPO_Update_Stats :: struct {
	policy_loss: f64, // mean of -min(r A, clip(r) A)
	value_loss:  f64, // mean of (V - R)^2
	entropy:     f64,
	total_loss:  f64, // policy + value_coef value - entropy_coef entropy
	n_updates:   i64, // samples summed over (epochs x buffer size)
}

@(private)
_stats_out :: proc(s: mlf.PPOUpdateStats) -> Ml_Finance_PPO_Update_Stats {
	return {s.policy_loss, s.value_loss, s.entropy, s.total_loss, i64(s.n_updates)}
}

// An action sampled from the policy for state (obs_dim values), its log
// probability and the critic's value of the state; no graph. The draw comes
// from the generator of wotan_set_seed.
@(export, link_name = "wotan_ml_finance_ppo_agent_select_action")
wotan_ml_finance_ppo_agent_select_action :: proc "c" (agent: ^Ml_Finance_PPOAgent, state: ^Tensor, out_action: ^i64, out_log_prob, out_value: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_ppo_agent_select_action"
	if agent == nil || state == nil || out_action == nil || out_log_prob == nil || out_value == nil {return _fail_in(.Invalid_Argument, fn, "agent, state or an output is NULL")}
	if _numel(state) != agent.value.obs_dim {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("state must hold obs_dim = %d values", agent.value.obs_dim))}
	s := _row_copy(state)
	defer wt.tensor_free(s)
	a, lp, v := mlf.ppo_agent_select_action(&agent.value, s)
	out_action^, out_log_prob^, out_value^ = i64(a), lp, v
	return .Ok
}

// The critic's value of state (obs_dim values), e.g. of the state after the
// last stored transition, for the update's last_value
@(export, link_name = "wotan_ml_finance_ppo_agent_value")
wotan_ml_finance_ppo_agent_value :: proc "c" (agent: ^Ml_Finance_PPOAgent, state: ^Tensor, out_value: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_ppo_agent_value"
	if agent == nil || state == nil || out_value == nil {return _fail_in(.Invalid_Argument, fn, "agent, state or out_value is NULL")}
	if _numel(state) != agent.value.obs_dim {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("state must hold obs_dim = %d values", agent.value.obs_dim))}
	s := _row_copy(state)
	defer wt.tensor_free(s)
	out_value^ = mlf.ppo_agent_value(&agent.value, s)
	return .Ok
}

// The agent's rollout buffer (borrowed: it lives as long as the agent), to
// store transitions with wotan_ml_finance_rollout_buffer_add and read them
// with the wotan_ml_finance_rolloutbuffer_get_... functions (the arrays hold
// capacity entries, the first size of them used); NULL for NULL.
@(export, link_name = "wotan_ml_finance_ppoagent_get_buffer")
wotan_ml_finance_ppoagent_get_buffer :: proc "c" (agent: ^Ml_Finance_PPOAgent) -> ^Ml_Finance_RolloutBuffer {
	if agent == nil {return nil}
	return (^Ml_Finance_RolloutBuffer)(agent.value.buffer)
}

// Appends a transition: a copy of state (the buffer owns it), the action, its
// log probability under the policy that chose it, the reward, the critic's
// value and done (non-zero: the last transition of an episode). The buffer
// grows when full.
@(export, link_name = "wotan_ml_finance_rollout_buffer_add")
wotan_ml_finance_rollout_buffer_add :: proc "c" (buf: ^Ml_Finance_RolloutBuffer, state: ^Tensor, action: i64, log_prob, reward, value: f64, done: i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_rollout_buffer_add"
	if buf == nil || state == nil {return _fail_in(.Invalid_Argument, fn, "buf or state is NULL")}
	if action < 0 || action > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "action must not be negative")}
	if buf.value.size >= TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "the buffer is full (2^28 transitions)")}
	mlf.rollout_buffer_add(&buf.value, _row_copy(state), int(action), log_prob, reward, value, done != 0)
	return .Ok
}

// The buffer's transitions fit the agent: states of obs_dim values, actions
// below action_space
@(private)
_buffer_bad :: proc(agent: ^mlf.PPOAgent) -> string {
	b := agent.buffer
	for i in 0 ..< b.size {
		if b.states[i] == nil || wt.tensor_numel(b.states[i]) != agent.obs_dim {return fmt.tprintf("transition %d: the state does not hold obs_dim = %d values", i, agent.obs_dim)}
		if b.actions[i] < 0 || b.actions[i] >= agent.action_space {return fmt.tprintf("transition %d: the action is outside 0 ..< %d", i, agent.action_space)}
	}
	return ""
}

// The PPO update on the agent's buffer: GAE advantages, then epochs passes
// over shuffled minibatches of batch_size, one Adam step each; clears the
// buffer. has_last_value non-zero bootstraps with last_value (V of the state
// after the last transition, wotan_ml_finance_ppo_agent_value) when the
// rollout stopped inside an episode; else V of the last state is used. The
// shuffles come from the generator of wotan_set_seed. out_stats may be NULL.
@(export, link_name = "wotan_ml_finance_ppo_agent_update")
wotan_ml_finance_ppo_agent_update :: proc "c" (agent: ^Ml_Finance_PPOAgent, epochs, batch_size: i64, last_value: f64, has_last_value: i32, out_stats: ^Ml_Finance_PPO_Update_Stats) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_ppo_agent_update"
	if agent == nil {return _fail_in(.Invalid_Argument, fn, "agent is NULL")}
	if epochs < 0 || epochs > i64(max(i32)) || batch_size < 1 || batch_size > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "epochs must not be negative and batch_size must be at least 1")}
	if msg := _buffer_bad(&agent.value); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	lv: Maybe(f64) = last_value if has_last_value != 0 else nil
	s := mlf.ppo_agent_update(&agent.value, int(epochs), int(batch_size), lv)
	if out_stats != nil {out_stats^ = _stats_out(s)}
	return .Ok
}

// The loss of one minibatch (buffer transitions `rows`) for advantages
// (normalised) and returns of the whole buffer (at least size values each): a
// node of the graph whose gradient is the clipped PPO objective's, its value
// in out_objective and the sums of the parts in out_stats (may be NULL). Call
// it inside a graph scope (wotan_tensor_scope_begin).
@(export, link_name = "wotan_ml_finance_ppo_minibatch_loss")
wotan_ml_finance_ppo_minibatch_loss :: proc "c" (
	agent: ^Ml_Finance_PPOAgent,
	rows: [^]i64,
	rows_len: i64,
	advantages: [^]f64,
	advantages_len: i64,
	returns: [^]f64,
	returns_len: i64,
	out_loss: ^^Tensor,
	out_objective: ^f64,
	out_stats: ^Ml_Finance_PPO_Update_Stats,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_ppo_minibatch_loss"
	if s := _begin(fn, out_loss); s != .Ok {return s}
	if agent == nil || out_objective == nil {return _fail_in(.Invalid_Argument, fn, "agent or out_objective is NULL")}
	r, ok1 := _slice(rows, rows_len)
	adv, ok2 := _slice(advantages, advantages_len)
	ret, ok3 := _slice(returns, returns_len)
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "rows, advantages or returns is NULL or its length is negative")}
	n := agent.value.buffer.size
	if len(r) == 0 {return _fail_in(.Invalid_Argument, fn, "rows is empty")}
	for i in r {if i < 0 || i >= i64(n) {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("a row is outside the buffer's 0 ..< %d", n))}}
	if len(adv) < n || len(ret) < n {return _fail_in(.Invalid_Argument, fn, "advantages and returns need a value per stored transition")}
	if msg := _buffer_bad(&agent.value); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if wt.graph_active_scope() == nil {return _fail_in(.Invalid_Argument, fn, "call it inside a graph scope (wotan_tensor_scope_begin)")}
	ri := make([]int, len(r), context.temp_allocator)
	for v, i in r {ri[i] = int(v)}
	loss, obj, st := mlf.ppo_minibatch_loss(&agent.value, ri, adv, ret)
	out_loss^ = _th(loss)
	out_objective^ = obj
	if out_stats != nil {out_stats^ = _stats_out(st)}
	return .Ok
}

// Generalised advantage estimation (as CleanRL): rewards, values and dones
// (0/1, 1 = the last transition of an episode) of equal length; with
// has_last_value non-zero, last_value bootstraps after the last transition
// (else V of the last state is used)
@(export, link_name = "wotan_ml_finance_compute_gae")
wotan_ml_finance_compute_gae :: proc "c" (
	rewards: [^]f64,
	rewards_len: i64,
	values: [^]f64,
	values_len: i64,
	dones: [^]u8,
	dones_len: i64,
	gamma, gae_lambda, last_value: f64,
	has_last_value: i32,
	out: ^^Array_F64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_compute_gae"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	r, ok1 := _slice(rewards, rewards_len)
	v, ok2 := _slice(values, values_len)
	d, ok3 := _slice(dones, dones_len)
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "rewards, values or dones is NULL or its length is negative")}
	if len(v) != len(r) || len(d) != len(r) {return _fail_in(.Invalid_Argument, fn, "rewards, values and dones must have the same length")}
	db := make([]bool, len(d), context.temp_allocator)
	for x, i in d {db[i] = x != 0}
	lv: Maybe(f64) = last_value if has_last_value != 0 else nil
	out^ = new_clone(Array_F64{mlf.compute_gae(r, v, db, gamma, gae_lambda, context.allocator, lv)})
	return .Ok
}

// An index drawn from the categorical distribution of probs' values (the last
// index when they sum to less than the draw); the draw comes from the
// generator of wotan_set_seed
@(export, link_name = "wotan_ml_finance_tensor_categorical_sample")
wotan_ml_finance_tensor_categorical_sample :: proc "c" (probs: ^Tensor, out_index: ^i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_ml_finance_tensor_categorical_sample"
	if probs == nil || out_index == nil {return _fail_in(.Invalid_Argument, fn, "probs or out_index is NULL")}
	out_index^ = i64(mlf.tensor_categorical_sample(_tt(probs)))
	return .Ok
}

// log probs[index], floored at -30 (p <= 1e-10); -DBL_MAX for an index
// outside the values
@(export, link_name = "wotan_ml_finance_tensor_categorical_log_prob")
wotan_ml_finance_tensor_categorical_log_prob :: proc "c" (probs: ^Tensor, index: i64) -> f64 {
	if probs == nil {return math.nan_f64()}
	context = _context()
	if index < 0 || index >= i64(_numel(probs)) {return -math.F64_MAX}
	return mlf.tensor_categorical_log_prob(_tt(probs), int(index))
}

// ---------------------------------------------------------------------------
// Trading environments
// ---------------------------------------------------------------------------

// A one-asset trading environment (actions 0 hold, 1 buy, 2 sell); see the
// guide. It keeps copies of its inputs.
Ml_Finance_Trading_Env :: struct {
	value: mlf.TradingEnv,
}

// A one-asset trading environment on daily prices and volumes (n values each)
// and indicators (n * n_indicators values, row-major [day, indicator]):
// observations of window days (obs_dim = window * (2 + n_indicators)).
// Free it with wotan_ml_finance_trading_env_free.
@(export, link_name = "wotan_ml_finance_trading_env_new")
wotan_ml_finance_trading_env_new :: proc "c" (
	prices: [^]f64,
	prices_len: i64,
	volumes: [^]f64,
	volumes_len: i64,
	indicators: [^]f64,
	indicators_len: i64,
	n_indicators, window: i64,
	transaction_fee: f64,
	max_position: i32,
	out: ^^Ml_Finance_Trading_Env,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_trading_env_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	p, ok1 := _slice(prices, prices_len)
	v, ok2 := _slice(volumes, volumes_len)
	ind, ok3 := _slice(indicators, indicators_len)
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "prices, volumes or indicators is NULL or its length is negative")}
	if window < 1 || prices_len <= window || volumes_len != prices_len {return _fail_in(.Invalid_Argument, fn, "needs window >= 1, more prices than the window and one volume per price")}
	if n_indicators < 0 || !_fits(prices_len, n_indicators) || indicators_len != prices_len * n_indicators || !_fits(window, 2 + n_indicators) {
		return _fail_in(.Invalid_Argument, fn, "indicators must hold one row of n_indicators >= 0 values per day")
	}
	if !(transaction_fee >= 0) || math.is_inf(transaction_fee) || max_position < 0 {return _fail_in(.Invalid_Argument, fn, "transaction_fee and max_position must be finite and not negative")}
	out^ = (^Ml_Finance_Trading_Env)(mlf.new_trading_env(p, v, ind, int(n_indicators), int(window), transaction_fee, max_position))
	return .Ok
}

// Frees the environment (NULL is ignored)
@(export, link_name = "wotan_ml_finance_trading_env_free")
wotan_ml_finance_trading_env_free :: proc "c" (env: ^Ml_Finance_Trading_Env) {
	if env == nil {return}
	context = _context()
	mlf.trading_env_free(&env.value)
}

// The observation size (0 for NULL)
@(export, link_name = "wotan_ml_finance_trading_env_get_obs_dim")
wotan_ml_finance_trading_env_get_obs_dim :: proc "c" (env: ^Ml_Finance_Trading_Env) -> i64 {return env == nil ? 0 : i64(env.value.env.obs_dim)}

// The cash after the last step (0 for NULL)
@(export, link_name = "wotan_ml_finance_trading_env_get_cash")
wotan_ml_finance_trading_env_get_cash :: proc "c" (env: ^Ml_Finance_Trading_Env) -> f64 {return env == nil ? 0 : env.value.cash}

// The shares held after the last step (0 for NULL)
@(export, link_name = "wotan_ml_finance_trading_env_get_inventory")
wotan_ml_finance_trading_env_get_inventory :: proc "c" (env: ^Ml_Finance_Trading_Env) -> i64 {return env == nil ? 0 : i64(env.value.inventory)}

// The average cost of the position (0 when flat or for NULL)
@(export, link_name = "wotan_ml_finance_trading_env_get_entry_price")
wotan_ml_finance_trading_env_get_entry_price :: proc "c" (env: ^Ml_Finance_Trading_Env) -> f64 {return env == nil ? 0 : env.value.entry_price}

// The observation size of a multi-asset environment (0 for NULL)
@(export, link_name = "wotan_ml_finance_multiassetenv_get_obs_dim")
wotan_ml_finance_multiassetenv_get_obs_dim :: proc "c" (env: ^Ml_Finance_MultiAssetEnv) -> i64 {return env == nil ? 0 : i64(env.value.env.obs_dim)}

// The number of actions of a multi-asset environment (0 for NULL)
@(export, link_name = "wotan_ml_finance_multiassetenv_get_action_space")
wotan_ml_finance_multiassetenv_get_action_space :: proc "c" (env: ^Ml_Finance_MultiAssetEnv) -> i64 {return env == nil ? 0 : i64(env.value.env.action_space)}

@(private)
_obs_out :: proc(obs: mlf.Observation, out: [^]f64) {
	if out != nil {copy(out[:len(obs.data)], obs.data)}
	delete(obs.data)
}

@(private)
_env_reset :: proc(fn: string, env: ^mlf.Environment, out_obs: [^]f64, obs_len: i64) -> Status {
	if out_obs != nil && obs_len != i64(env.obs_dim) {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("out_obs must hold obs_dim = %d values", env.obs_dim))}
	_obs_out(mlf.env_reset(env), out_obs)
	return .Ok
}

@(private)
_env_step :: proc(fn: string, env: ^mlf.Environment, action: i64, out_obs: [^]f64, obs_len: i64, out_reward: ^f64, out_done: ^i32) -> Status {
	if action < 0 || action >= i64(env.action_space) {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("action must be in 0 ..< %d", env.action_space))}
	if out_obs != nil && obs_len != i64(env.obs_dim) {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("out_obs must hold obs_dim = %d values", env.obs_dim))}
	st := mlf.env_step(env, int(action))
	_obs_out(st.observation, out_obs)
	if out_reward != nil {out_reward^ = st.reward}
	if out_done != nil {out_done^ = i32(st.done)}
	return .Ok
}

// Starts an episode; the first observation goes to out_obs (obs_dim values;
// NULL skips it)
@(export, link_name = "wotan_ml_finance_trading_env_reset")
wotan_ml_finance_trading_env_reset :: proc "c" (env: ^Ml_Finance_Trading_Env, out_obs: [^]f64, obs_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if env == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_trading_env_reset", "env is NULL")}
	return _env_reset("wotan_ml_finance_trading_env_reset", &env.value.env, out_obs, obs_len)
}

// One step with action (0 hold, 1 buy, 2 sell): the next observation (NULL
// skips it), the reward and done (1 at the episode's end; later steps change
// nothing). out_reward and out_done may be NULL.
@(export, link_name = "wotan_ml_finance_trading_env_step")
wotan_ml_finance_trading_env_step :: proc "c" (env: ^Ml_Finance_Trading_Env, action: i64, out_obs: [^]f64, obs_len: i64, out_reward: ^f64, out_done: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if env == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_trading_env_step", "env is NULL")}
	return _env_step("wotan_ml_finance_trading_env_step", &env.value.env, action, out_obs, obs_len, out_reward, out_done)
}

// Starts an episode of a multi-asset environment; the first observation goes
// to out_obs (obs_dim values; NULL skips it)
@(export, link_name = "wotan_ml_finance_multi_asset_env_reset")
wotan_ml_finance_multi_asset_env_reset :: proc "c" (env: ^Ml_Finance_MultiAssetEnv, out_obs: [^]f64, obs_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if env == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_multi_asset_env_reset", "env is NULL")}
	return _env_reset("wotan_ml_finance_multi_asset_env_reset", &env.value.env, out_obs, obs_len)
}

// One rebalancing step to the weights of action (an index into the
// environment's action definitions): the next observation (NULL skips it),
// the reward and done. out_reward and out_done may be NULL.
@(export, link_name = "wotan_ml_finance_multi_asset_env_step")
wotan_ml_finance_multi_asset_env_step :: proc "c" (env: ^Ml_Finance_MultiAssetEnv, action: i64, out_obs: [^]f64, obs_len: i64, out_reward: ^f64, out_done: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if env == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_multi_asset_env_step", "env is NULL")}
	return _env_step("wotan_ml_finance_multi_asset_env_step", &env.value.env, action, out_obs, obs_len, out_reward, out_done)
}
