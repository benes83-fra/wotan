package capi

// Hand-written wrappers of the ml_finance neural models whose procedures take
// tensors or an optimizer: DeepLOB (made here, as its configuration holds an
// nn enum) with its order-book windows and normalisation, the forward passes
// and training of N-BEATS and PatchTST, the PPO agent with its rollout buffer
// and the two trading environments, the training of the deep hedger, the
// neural SDF and the conditional autoencoder, TimeGAN's losses and scaler, the
// Sharpe loss and the rank IC on tensors. Every procedure checks its shapes
// first and fails with WOTAN_INVALID_ARGUMENT instead of stopping the process.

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

// ---------------------------------------------------------------------------
// Shared checks of the training wrappers below
// ---------------------------------------------------------------------------

// The input and output widths of a network made only of linear layers and
// activations whose widths chain (the networks of the deep hedger and the
// neural SDF; a loaded checkpoint may hold any network)
@(private)
_mlp_io :: proc(s: ^nn.Sequential) -> (n_in, n_out: int, ok: bool) {
	if s == nil {return}
	prev := -1
	for &layer in s.layers {
		#partial switch v in layer {
		case nn.LinearLayer:
			if v.weights == nil || v.bias == nil {return}
			r, c := v.weights.data.rows, v.weights.data.cols
			if v.bias.data.rows * v.bias.data.cols != c {return}
			if prev == -1 {n_in = r} else if r != prev {return}
			prev = c
		case nn.Activation:
		case:
			return
		}
	}
	if prev == -1 {return}
	return n_in, prev, true
}

// The parameters of networks as a list (borrowed tensors)
@(private)
_net_list :: proc(nets: ..^nn.Sequential) -> ^Tensor_List {
	ps := make([dynamic]^wt.Tensor, context.temp_allocator)
	for s in nets {
		q := nn.sequential_parameters(s, context.temp_allocator)
		append(&ps, ..q[:])
	}
	return _tensor_list(ps[:])
}

// Wrappers whose losses build constant tensors need a graph scope: outside
// one, the constants and the intermediates of inputs without gradient would
// be reachable from no graph
@(private)
_need_scope :: proc(fn: string) -> Status {
	if wt.graph_active_scope() == nil {return _fail_in(.Invalid_Argument, fn, "call it inside a graph scope (wotan_tensor_scope_begin)")}
	return .Ok
}

// ---------------------------------------------------------------------------
// Deep hedging
// ---------------------------------------------------------------------------

// paths [batch, steps >= 2, features, 1] with the hedging instruments' prices
// in the first num_assets columns, one payoff per path; the network must take
// features inputs and give num_assets holdings
@(private)
_hedger_bad :: proc(h: ^Ml_Finance_DeepHedger, paths, payoffs: ^Tensor) -> string {
	c := h.value.config
	A := max(c.num_assets, 1)
	n_in, n_out, ok := _mlp_io(h.value.network)
	if !ok {return "the hedger's network must be linear layers and activations"}
	if n_out != A {return fmt.tprintf("the network gives %d outputs, num_assets is %d", n_out, A)}
	sh := paths.value.shape
	if sh[0] < 1 || sh[1] < 2 || sh[2] != n_in || sh[3] != 1 || sh[0] * sh[1] * sh[2] != _numel(paths) {
		return fmt.tprintf("paths must have the logical shape [batch, steps >= 2, %d, 1]", n_in)
	}
	if sh[2] < A {return "paths need the prices of num_assets instruments"}
	if _numel(payoffs) != sh[0] {return "payoffs need one value per path"}
	if c.risk_measure == .CVaR && !(c.cvar_alpha > 0 && c.cvar_alpha <= 1) {return "the hedger's cvar_alpha must be in (0, 1]"}
	widest := n_in
	for &layer in h.value.network.layers {if v, is := layer.(nn.LinearLayer); is {widest = max(widest, v.weights.data.cols)}}
	if !_fits(i64(sh[0]), i64(widest)) || !_fits(i64(sh[0]), i64(sh[2])) {return "the batch exceeds 2^28 values per tensor"}
	return ""
}

// Registers the hedging network's weights and biases with the optimizer
@(export, link_name = "wotan_ml_finance_deep_hedger_add_to_adam")
wotan_ml_finance_deep_hedger_add_to_adam :: proc "c" (hedger: ^Ml_Finance_DeepHedger, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if hedger == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_deep_hedger_add_to_adam", "hedger or opt is NULL")}
	nn.sequential_add_to_adam(hedger.value.network, &opt.value)
	return .Ok
}

// The hedging network's weights and biases, borrowed, in a list
@(export, link_name = "wotan_ml_finance_deep_hedger_parameters")
wotan_ml_finance_deep_hedger_parameters :: proc "c" (hedger: ^Ml_Finance_DeepHedger, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if hedger == nil || out == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_deep_hedger_parameters", "hedger or out is NULL")}
	out^ = _net_list(hedger.value.network)
	return .Ok
}

@(private)
_hedger_step :: proc(fn: string, hedger: ^Ml_Finance_DeepHedger, paths, payoffs: ^Tensor, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	if hedger == nil || paths == nil || payoffs == nil || opt == nil || out_loss == nil {return _fail_in(.Invalid_Argument, fn, "hedger, paths, payoffs, opt or out_loss is NULL")}
	if msg := _hedger_bad(hedger, paths, payoffs); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out_loss^ = mlf.deep_hedger_train_step(&hedger.value, _tt(paths), _tt(payoffs), &opt.value)
	return .Ok
}

// One training step on paths [batch, steps, features, 1] (the state at each
// date; the instruments' prices in the first num_assets columns) and payoffs
// (one per path): the hedging P&L sum_k delta_k (S_{k+1} - S_k) - costs -
// payoff, its risk (variance or CVaR, from the configuration) as the loss,
// gradients zeroed, back-propagated and one Adam step (register the network
// with wotan_ml_finance_deep_hedger_add_to_adam first). out_loss gets the
// loss before the step.
@(export, link_name = "wotan_ml_finance_deep_hedger_train_step")
wotan_ml_finance_deep_hedger_train_step :: proc "c" (hedger: ^Ml_Finance_DeepHedger, paths, payoffs: ^Tensor, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _hedger_step("wotan_ml_finance_deep_hedger_train_step", hedger, paths, payoffs, opt, out_loss)
}

// The same step as wotan_ml_finance_deep_hedger_train_step (which already
// hedges num_assets instruments)
@(export, link_name = "wotan_ml_finance_deep_hedger_train_step_multi")
wotan_ml_finance_deep_hedger_train_step_multi :: proc "c" (hedger: ^Ml_Finance_DeepHedger, paths, payoffs: ^Tensor, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _hedger_step("wotan_ml_finance_deep_hedger_train_step_multi", hedger, paths, payoffs, opt, out_loss)
}

// The terminal hedging P&L of every path (no graph) and the first column of
// its last date (the spot), for plots such as
// wotan_ml_finance_deep_hedging_plot_pnl_vs_spot
@(export, link_name = "wotan_ml_finance_deep_hedging_evaluate")
wotan_ml_finance_deep_hedging_evaluate :: proc "c" (hedger: ^Ml_Finance_DeepHedger, paths, payoffs: ^Tensor, out_pnl, out_spot: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_deep_hedging_evaluate"
	if out_pnl == nil || out_spot == nil {return _fail_in(.Invalid_Argument, fn, "out_pnl or out_spot is NULL")}
	out_pnl^, out_spot^ = nil, nil
	if hedger == nil || paths == nil || payoffs == nil {return _fail_in(.Invalid_Argument, fn, "hedger, paths or payoffs is NULL")}
	if msg := _hedger_bad(hedger, paths, payoffs); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	pnl, spot := mlf.deep_hedging_evaluate(&hedger.value, _tt(paths), _tt(payoffs), context.allocator)
	out_pnl^ = new_clone(Array_F64{pnl})
	out_spot^ = new_clone(Array_F64{spot})
	return .Ok
}

// The risk of P&L values pnl (any shape) as a node of the graph: their
// variance, or with CVaR the mean of the worst cvar_alpha share (cvar_alpha in
// (0, 1]) as a positive number. Call it inside a graph scope.
@(export, link_name = "wotan_ml_finance_compute_hedging_loss")
wotan_ml_finance_compute_hedging_loss :: proc "c" (pnl: ^Tensor, risk_measure: Ml_Finance_RiskMeasure, cvar_alpha: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_compute_hedging_loss"
	if s := _begin(fn, out, pnl); s != .Ok {return s}
	if risk_measure < min(Ml_Finance_RiskMeasure) || risk_measure > max(Ml_Finance_RiskMeasure) {return _fail_in(.Invalid_Argument, fn, "risk_measure is not a valid ml_finance_riskmeasure")}
	if risk_measure == .CVaR && !(cvar_alpha > 0 && cvar_alpha <= 1) {return _fail_in(.Invalid_Argument, fn, "cvar_alpha must be in (0, 1]")}
	if s := _need_scope(fn); s != .Ok {return s}
	out^ = _th(mlf.compute_hedging_loss(_tt(pnl), mlf.RiskMeasure(risk_measure), cvar_alpha, wt._scope_or(context.allocator)))
	return .Ok
}

// ---------------------------------------------------------------------------
// Neural stochastic discount factor
// ---------------------------------------------------------------------------

// z [T, input] (and r [T, ...] if given); the network takes input values and
// gives 1
@(private)
_sdf_bad :: proc(model: ^Ml_Finance_NeuralSDF, z, r: ^Tensor, assets: bool) -> string {
	n_in, n_out, ok := _mlp_io(model.value.network)
	if !ok || n_out != 1 {return "the model's network must be linear layers and activations giving one value"}
	T, cols := _rc(z)
	if T < 1 || cols != i64(n_in) {return fmt.tprintf("z must be a [T, %d] matrix", n_in)}
	widest := n_in
	for &layer in model.value.network.layers {if v, is := layer.(nn.LinearLayer); is {widest = max(widest, v.weights.data.cols)}}
	if !_fits(T, i64(widest)) {return "T exceeds 2^28 values per tensor"}
	if r != nil {
		rr, rc := _rc(r)
		if rr != T || rc < 1 {return fmt.tprintf("r must be a [%d, assets] matrix", T)}
		if assets && rc != i64(model.value.config.num_assets) {return fmt.tprintf("r must have num_assets = %d columns", model.value.config.num_assets)}
		if !_fits(T, rc) {return "r exceeds 2^28 values"}
	}
	return ""
}

// Registers the network's weights and biases with the optimizer
@(export, link_name = "wotan_ml_finance_neural_sdf_add_to_adam")
wotan_ml_finance_neural_sdf_add_to_adam :: proc "c" (model: ^Ml_Finance_NeuralSDF, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if model == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_neural_sdf_add_to_adam", "model or opt is NULL")}
	nn.sequential_add_to_adam(model.value.network, &opt.value)
	return .Ok
}

// The network's weights and biases, borrowed, in a list
@(export, link_name = "wotan_ml_finance_neural_sdf_parameters")
wotan_ml_finance_neural_sdf_parameters :: proc "c" (model: ^Ml_Finance_NeuralSDF, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if model == nil || out == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_neural_sdf_parameters", "model or out is NULL")}
	out^ = _net_list(model.value.network)
	return .Ok
}

// The SDF values m_t = network(z_t)^2 + epsilon [T, 1] of states z [T,
// input_size], a node of the graph
@(export, link_name = "wotan_ml_finance_neural_sdf_values")
wotan_ml_finance_neural_sdf_values :: proc "c" (model: ^Ml_Finance_NeuralSDF, z: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_neural_sdf_values"
	if s := _begin(fn, out, z); s != .Ok {return s}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	if msg := _sdf_bad(model, z, nil, false); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	rec := nn.forward_record_begin()
	m := mlf.neural_sdf_values(&model.value, _tt(z), wt._scope_or(context.allocator))
	nn.forward_record_end(rec, m)
	out^ = _th(m)
	return .Ok
}

// The loss sum_i (mean_t m_t R_{t,i} - 1)^2 + variance_penalty Var(m) of SDF
// values m [T, 1] and returns r [T, N], a node of the graph. Call it inside a
// graph scope.
@(export, link_name = "wotan_ml_finance_neural_sdf_loss")
wotan_ml_finance_neural_sdf_loss :: proc "c" (m, r: ^Tensor, variance_penalty: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_neural_sdf_loss"
	if s := _begin(fn, out, m, r); s != .Ok {return s}
	T, mc := _rc(m)
	rr, rc := _rc(r)
	if T < 1 || mc != 1 {return _fail_in(.Invalid_Argument, fn, "m must be a [T, 1] matrix")}
	if rr != T || rc < 1 {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("r must be a [%d, assets] matrix", T))}
	if s := _need_scope(fn); s != .Ok {return s}
	out^ = _th(mlf.neural_sdf_loss(_tt(m), _tt(r), variance_penalty, wt._scope_or(context.allocator)))
	return .Ok
}

// One training step on states z [T, input_size] and returns r [T,
// num_assets]: the loss of wotan_ml_finance_neural_sdf_loss with the model's
// variance_penalty, gradients zeroed, back-propagated and one Adam step
// (register the network with wotan_ml_finance_neural_sdf_add_to_adam first).
// out_loss gets the loss before the step.
@(export, link_name = "wotan_ml_finance_neural_sdf_train_step")
wotan_ml_finance_neural_sdf_train_step :: proc "c" (model: ^Ml_Finance_NeuralSDF, z, r: ^Tensor, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_neural_sdf_train_step"
	if model == nil || z == nil || r == nil || opt == nil || out_loss == nil {return _fail_in(.Invalid_Argument, fn, "model, z, r, opt or out_loss is NULL")}
	if msg := _sdf_bad(model, z, r, true); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out_loss^ = mlf.neural_sdf_train_step(&model.value, _tt(z), _tt(r), &opt.value)
	return .Ok
}

// The SDF series m_t of states z [T, input_size] without a graph (T values)
@(export, link_name = "wotan_ml_finance_neural_sdf_series")
wotan_ml_finance_neural_sdf_series :: proc "c" (model: ^Ml_Finance_NeuralSDF, z: ^Tensor, out: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_neural_sdf_series"
	if model == nil || z == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "model, z or out is NULL")}
	out^ = nil
	if msg := _sdf_bad(model, z, nil, false); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = new_clone(Array_F64{mlf.neural_sdf_series(&model.value, _tt(z), context.allocator)})
	return .Ok
}

// The pricing errors |mean_t m_t R_{t,i} - 1| of the model's SDF on states z
// [T, input_size] for returns r [T, N] (N values)
@(export, link_name = "wotan_ml_finance_neural_sdf_evaluate")
wotan_ml_finance_neural_sdf_evaluate :: proc "c" (model: ^Ml_Finance_NeuralSDF, z, r: ^Tensor, out: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_neural_sdf_evaluate"
	if model == nil || z == nil || r == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "model, z, r or out is NULL")}
	out^ = nil
	if msg := _sdf_bad(model, z, r, false); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = new_clone(Array_F64{mlf.neural_sdf_evaluate(&model.value, _tt(z), _tt(r), context.allocator)})
	return .Ok
}

// ---------------------------------------------------------------------------
// Conditional autoencoder
// ---------------------------------------------------------------------------

// The trainable tensors of the beta network, then the factor network
// (weights and biases), borrowed, in a list
@(export, link_name = "wotan_ml_finance_ca_parameters")
wotan_ml_finance_ca_parameters :: proc "c" (m: ^Ml_Finance_ConditionalAutoencoder, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if m == nil || out == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_ca_parameters", "m or out is NULL")}
	out^ = _net_list(m.value.beta_net, m.value.factor_net)
	return .Ok
}

// Registers the parameters of both networks with the optimizer
@(export, link_name = "wotan_ml_finance_ca_add_to_adam")
wotan_ml_finance_ca_add_to_adam :: proc "c" (m: ^Ml_Finance_ConditionalAutoencoder, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if m == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_ca_add_to_adam", "m or opt is NULL")}
	nn.sequential_add_to_adam(m.value.beta_net, &opt.value)
	nn.sequential_add_to_adam(m.value.factor_net, &opt.value)
	return .Ok
}

// One training step on a panel: the gradients of MSE + L1 penalty
// (wotan_ml_finance_ca_gradients) and one Adam step (register the parameters
// with wotan_ml_finance_ca_add_to_adam first). out_loss gets the loss before
// the step.
@(export, link_name = "wotan_ml_finance_ca_train_step")
wotan_ml_finance_ca_train_step :: proc "c" (m: ^Ml_Finance_ConditionalAutoencoder, p: ^Ml_Finance_CAPanel, opt: ^Nn_Adam, out_loss: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_ca_train_step"
	if m == nil || p == nil || opt == nil || out_loss == nil {return _fail_in(.Invalid_Argument, fn, "m, p, opt or out_loss is NULL")}
	if _ca_misfit(m, p) {return _fail_in(.Invalid_Argument, fn, "the panel must have n_chars characteristics")}
	out_loss^ = mlf.ca_train_step(&m.value, &p.value, &opt.value)
	return .Ok
}

// The fitted returns beta(Z_i)' f [n, 1] of the panel's observations, a node
// of the graph: f the factors of the observation's date, or with lambda
// (n_factors values) that constant premium for every date
@(export, link_name = "wotan_ml_finance_ca_fitted")
wotan_ml_finance_ca_fitted :: proc "c" (m: ^Ml_Finance_ConditionalAutoencoder, p: ^Ml_Finance_CAPanel, lambda: [^]f64, lambda_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_ca_fitted"
	if s := _begin(fn, out); s != .Ok {return s}
	if m == nil || p == nil {return _fail_in(.Invalid_Argument, fn, "m or p is NULL")}
	lam, ok := _slice(lambda, lambda_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "lambda is NULL with a positive length, or its length is negative")}
	if _ca_misfit(m, p, lam) {return _fail_in(.Invalid_Argument, fn, "the panel must have n_chars characteristics and lambda none or n_factors values")}
	rec := nn.forward_record_begin()
	f := mlf.ca_fitted(&m.value, &p.value, wt._scope_or(context.allocator), lam if len(lam) > 0 else nil)
	nn.forward_record_end(rec, f)
	out^ = _th(f)
	return .Ok
}

// ---------------------------------------------------------------------------
// TimeGAN losses and scaling
// ---------------------------------------------------------------------------

// The five networks of a TimeGAN
Ml_Finance_TimeGAN_Network :: enum i32 {
	Embedder      = 0,
	Recovery      = 1,
	Generator     = 2,
	Supervisor    = 3,
	Discriminator = 4,
}

// The trainable tensors of one of the networks, borrowed, in a list (the
// model's own optimizers train them in the wotan_ml_finance_train_* steps)
@(export, link_name = "wotan_ml_finance_timegan_parameters")
wotan_ml_finance_timegan_parameters :: proc "c" (tg: ^Ml_Finance_TimeGAN, network: Ml_Finance_TimeGAN_Network, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_timegan_parameters"
	if tg == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "tg or out is NULL")}
	out^ = nil
	v := &tg.value
	nets := [Ml_Finance_TimeGAN_Network]^nn.Sequential{.Embedder = v.embedder, .Recovery = v.recovery, .Generator = v.generator, .Supervisor = v.supervisor, .Discriminator = v.discriminator}
	if network < min(Ml_Finance_TimeGAN_Network) || network > max(Ml_Finance_TimeGAN_Network) {return _fail_in(.Invalid_Argument, fn, "network is not a valid ml_finance_timegan_network")}
	out^ = _net_list(nets[network])
	return .Ok
}

// x [batch, T >= 2, feature_dim, 1] and z [batch, T, latent_dim, 1]
@(private)
_tg_bad :: proc(tg: ^Ml_Finance_TimeGAN, x, z: ^Tensor) -> string {
	v := &tg.value
	xs, zs := x.value.shape, z.value.shape
	if xs[0] < 1 || xs[1] < 2 || xs[2] != v.feature_dim || xs[3] != 1 || xs[0] * xs[1] * xs[2] != _numel(x) {
		return fmt.tprintf("x must have the logical shape [batch, T >= 2, %d, 1]", v.feature_dim)
	}
	if zs[0] != xs[0] || zs[1] != xs[1] || zs[2] != v.latent_dim || zs[3] != 1 || zs[0] * zs[1] * zs[2] != _numel(z) {
		return fmt.tprintf("z must have the logical shape [%d, %d, %d, 1]", xs[0], xs[1], v.latent_dim)
	}
	if _timegan_too_large(tg, i64(xs[0]), i64(xs[1])) {return "batch * T * the widest layer exceeds 2^28"}
	return ""
}

// The joint-phase generator loss on real sequences x and noise z (as
// wotan_ml_finance_timegan_train_joint_step): BCE(1, D(S(G(z)))) + BCE(1,
// D(G(z))) + 100 sqrt(L_S) + 100 L_V, and the supervised loss L_S, both nodes
// of one graph. Call it inside a graph scope.
@(export, link_name = "wotan_ml_finance_timegan_generator_loss")
wotan_ml_finance_timegan_generator_loss :: proc "c" (tg: ^Ml_Finance_TimeGAN, x, z: ^Tensor, out_g_loss, out_l_s: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_timegan_generator_loss"
	if s := _begin(fn, out_g_loss, x, z); s != .Ok {return s}
	if out_l_s == nil {return _fail_in(.Invalid_Argument, fn, "out_l_s is NULL")}
	out_l_s^ = nil
	if tg == nil {return _fail_in(.Invalid_Argument, fn, "tg is NULL")}
	if msg := _tg_bad(tg, x, z); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if s := _need_scope(fn); s != .Ok {return s}
	g, ls := mlf.timegan_generator_loss(&tg.value, _tt(x), _tt(z), wt._scope_or(context.allocator))
	out_g_loss^, out_l_s^ = _th(g), _th(ls)
	return .Ok
}

// The discriminator loss BCE(1, D(E(x))) + BCE(0, D(S(G(z)))) + BCE(0,
// D(G(z))), a node of the graph. Call it inside a graph scope.
@(export, link_name = "wotan_ml_finance_timegan_discriminator_loss")
wotan_ml_finance_timegan_discriminator_loss :: proc "c" (tg: ^Ml_Finance_TimeGAN, x, z: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_timegan_discriminator_loss"
	if s := _begin(fn, out, x, z); s != .Ok {return s}
	if tg == nil {return _fail_in(.Invalid_Argument, fn, "tg is NULL")}
	if msg := _tg_bad(tg, x, z); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if s := _need_scope(fn); s != .Ok {return s}
	out^ = _th(mlf.timegan_discriminator_loss(&tg.value, _tt(x), _tt(z), wt._scope_or(context.allocator)))
	return .Ok
}

// The supervised loss MSE(h[:, 1:], h_sup[:, :-1]) of latents h and h_sup of
// equal size, read as [batch, T >= 2, L] with L = h's third dimension: the
// supervisor's output at step t predicts the embedding at t + 1. A node of the
// graph; call it inside a graph scope.
@(export, link_name = "wotan_ml_finance_timegan_supervised_loss")
wotan_ml_finance_timegan_supervised_loss :: proc "c" (h, h_sup: ^Tensor, batch: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_timegan_supervised_loss"
	if s := _begin(fn, out, h, h_sup); s != .Ok {return s}
	n := i64(_numel(h))
	L := i64(h.value.shape[2])
	if batch < 1 || L < 1 || n % (batch * L) != 0 || n / (batch * L) < 2 {return _fail_in(.Invalid_Argument, fn, "h must hold batch * T * L values with T >= 2 (L its third dimension)")}
	if i64(_numel(h_sup)) != n {return _fail_in(.Invalid_Argument, fn, "h_sup must have as many values as h")}
	if s := _need_scope(fn); s != .Ok {return s}
	out^ = _th(mlf.timegan_supervised_loss(_tt(h), _tt(h_sup), int(batch)))
	return .Ok
}

// The moment loss L_V of generated and real sequences x_hat and x of equal
// size (batch sequences each): mean over (step, feature) of |sd(x_hat) -
// sd(x)| + |mean(x_hat) - mean(x)|, the moments over the batch. A node of the
// graph; call it inside a graph scope.
@(export, link_name = "wotan_ml_finance_timegan_moment_loss")
wotan_ml_finance_timegan_moment_loss :: proc "c" (x_hat, x: ^Tensor, batch: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_timegan_moment_loss"
	if s := _begin(fn, out, x_hat, x); s != .Ok {return s}
	n := i64(_numel(x))
	if batch < 1 || n % batch != 0 {return _fail_in(.Invalid_Argument, fn, "x must hold batch sequences")}
	if i64(_numel(x_hat)) != n {return _fail_in(.Invalid_Argument, fn, "x_hat must have as many values as x")}
	if s := _need_scope(fn); s != .Ok {return s}
	out^ = _th(mlf.timegan_moment_loss(_tt(x_hat), _tt(x), int(batch), wt._scope_or(context.allocator)))
	return .Ok
}

// The per-feature minimum (out_lo) and range + 1e-7 (out_span) of data
// [rows, feature_dim] row-major, for min-max scaling
@(export, link_name = "wotan_ml_finance_timegan_scaler_fit")
wotan_ml_finance_timegan_scaler_fit :: proc "c" (data: [^]f64, data_len, feature_dim: i64, out_lo, out_span: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_timegan_scaler_fit"
	if out_lo == nil || out_span == nil {return _fail_in(.Invalid_Argument, fn, "out_lo or out_span is NULL")}
	out_lo^, out_span^ = nil, nil
	d, ok := _slice(data, data_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "data is NULL or its length is negative")}
	if feature_dim < 1 || i64(len(d)) < feature_dim || i64(len(d)) % feature_dim != 0 {return _fail_in(.Invalid_Argument, fn, "data must hold one or more rows of feature_dim >= 1 values")}
	s := mlf.timegan_scaler_fit(d, int(feature_dim), context.allocator)
	out_lo^ = new_clone(Array_F64{s.lo})
	out_span^ = new_clone(Array_F64{s.span})
	return .Ok
}

@(private)
_tg_scaling :: proc(fn: string, data: [^]f64, data_len: i64, lo: [^]f64, lo_len: i64, span: [^]f64, span_len: i64, inverse: bool) -> Status {
	d, ok1 := _slice(data, data_len)
	l, ok2 := _slice(lo, lo_len)
	s, ok3 := _slice(span, span_len)
	if !ok1 || !ok2 || !ok3 {return _fail_in(.Invalid_Argument, fn, "data, lo or span is NULL or its length is negative")}
	if len(l) < 1 || len(s) != len(l) || len(d) % len(l) != 0 {return _fail_in(.Invalid_Argument, fn, "lo and span need feature_dim >= 1 values each and data whole rows of them")}
	sc := mlf.TimeGANScaler{l, s}
	if inverse {mlf.timegan_unscale(d, sc)} else {mlf.timegan_scale(d, sc)}
	return .Ok
}

// Scales data [rows, feature_dim] in place: (x - lo) / span per feature
@(export, link_name = "wotan_ml_finance_timegan_scale")
wotan_ml_finance_timegan_scale :: proc "c" (data: [^]f64, data_len: i64, lo: [^]f64, lo_len: i64, span: [^]f64, span_len: i64) -> Status {
	context = _context()
	_clear_error()
	return _tg_scaling("wotan_ml_finance_timegan_scale", data, data_len, lo, lo_len, span, span_len, false)
}

// Undoes wotan_ml_finance_timegan_scale in place: x * span + lo per feature
@(export, link_name = "wotan_ml_finance_timegan_unscale")
wotan_ml_finance_timegan_unscale :: proc "c" (data: [^]f64, data_len: i64, lo: [^]f64, lo_len: i64, span: [^]f64, span_len: i64) -> Status {
	context = _context()
	_clear_error()
	return _tg_scaling("wotan_ml_finance_timegan_unscale", data, data_len, lo, lo_len, span, span_len, true)
}

// ---------------------------------------------------------------------------
// Portfolio losses and metrics on tensors
// ---------------------------------------------------------------------------

// The negative Sharpe ratio of returns (any shape) in excess of
// risk_free_rate, a node of the graph (as wotan_tensor_sharpe_loss)
@(export, link_name = "wotan_ml_finance_sharpe_loss")
wotan_ml_finance_sharpe_loss :: proc "c" (returns: ^Tensor, risk_free_rate: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	if s := _begin("wotan_ml_finance_sharpe_loss", out, returns); s != .Ok {return s}
	out^ = _th(mlf.sharpe_loss(_tt(returns), risk_free_rate))
	return .Ok
}

// The Spearman rank IC between predictions and targets of the logical shape
// [periods, assets, 1, 1] per period, summarised (mean, sample sd, ICIR,
// share of positive ICs, number of valid periods)
@(export, link_name = "wotan_ml_finance_cross_sectional_rank_ic")
wotan_ml_finance_cross_sectional_rank_ic :: proc "c" (preds, targets: ^Tensor, out: ^Ml_Finance_RankICResult) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_cross_sectional_rank_ic"
	if preds == nil || targets == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "preds, targets or out is NULL")}
	ps, ts := preds.value.shape, targets.value.shape
	if ps != ts {return _fail_in(.Invalid_Argument, fn, "preds and targets differ in shape")}
	if ps[0] < 1 || ps[1] < 1 || ps[2] != 1 || ps[3] != 1 || ps[0] * ps[1] != _numel(preds) {return _fail_in(.Invalid_Argument, fn, "preds must have the logical shape [periods, assets, 1, 1]")}
	r := mlf.cross_sectional_rank_ic(_tt(preds), _tt(targets), context.temp_allocator)
	out^ = {mean_ic = r.mean_ic, std_ic = r.std_ic, icir = r.icir, positive_ic_ratio = r.positive_ic_ratio, num_periods = i64(r.num_periods)}
	return .Ok
}
