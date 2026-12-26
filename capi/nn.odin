package capi

// Hand-written wrappers of nn: Sequential models built layer by layer, the
// Adam and SGD optimizers, parameter files and the probabilistic losses. A
// forward pass checks the input of every layer before running it, so a shape
// that does not fit fails with WOTAN_INVALID_ARGUMENT instead of stopping the
// process.

import "base:runtime"
import "core:fmt"
import nn "../wotan/nn"
import wt "../wotan/tensor"

// A model: layers applied in order (wotan_nn_sequential_add_...). It owns the
// parameters of its layers; free it with wotan_nn_sequential_free.
Nn_Sequential :: struct {
	seq: ^nn.Sequential,
}

// The Adam optimizer (AdamW with a weight decay); free it with
// wotan_nn_adam_free.
Nn_Adam :: struct {
	value: nn.Adam,
}

// Stochastic gradient descent with momentum; free it with wotan_nn_sgd_free.
Nn_SGD :: struct {
	value: nn.SGD,
}

// Tensors a function returned (the parameters of a model): borrowed, valid
// while their owner lives; free only the list with wotan_tensor_list_free.
Tensor_List :: struct {
	items: []^Tensor,
}

// An activation layer of wotan_nn_sequential_add_activation
Nn_Activation :: enum i32 {
	None       = 0,
	ReLU       = 1,
	Sigmoid    = 2,
	Tanh       = 3,
	Leaky_ReLU = 4,
	Gelu       = 5,
	Softmax    = 6,
	Softplus   = 7,
	Gelu_Tanh  = 8, // the tanh approximation (GPT-2's gelu_new)
}

// The number of tensors (0 for NULL)
@(export, link_name = "wotan_tensor_list_count")
wotan_tensor_list_count :: proc "c" (h: ^Tensor_List) -> i64 {
	return 0 if h == nil else i64(len(h.items))
}

// Tensor i (borrowed: do not free it), or NULL when i is out of range
@(export, link_name = "wotan_tensor_list_get")
wotan_tensor_list_get :: proc "c" (h: ^Tensor_List, i: i64) -> ^Tensor {
	if h == nil || i < 0 || i >= i64(len(h.items)) {return nil}
	return h.items[i]
}

// Frees the list, not the tensors (NULL is ignored).
@(export, link_name = "wotan_tensor_list_free")
wotan_tensor_list_free :: proc "c" (h: ^Tensor_List) {
	if h == nil {return}
	context = _context()
	delete(h.items)
	free(h)
}

// ---------------------------------------------------------------------------
// Sequential models
// ---------------------------------------------------------------------------

// A new empty model in training mode
@(export, link_name = "wotan_nn_sequential_new")
wotan_nn_sequential_new :: proc "c" () -> ^Nn_Sequential {
	context = _context()
	return new_clone(Nn_Sequential{nn.sequential_new()})
}

// Frees the model with its layers and parameters (NULL is ignored). Results of
// earlier forward passes must be freed first; optimizers holding its
// parameters must not step afterwards.
@(export, link_name = "wotan_nn_sequential_free")
wotan_nn_sequential_free :: proc "c" (h: ^Nn_Sequential) {
	if h == nil {return}
	context = _context()
	nn.sequential_free(h.seq)
	free(h)
}

// The number of layers (0 for NULL)
@(export, link_name = "wotan_nn_sequential_len")
wotan_nn_sequential_len :: proc "c" (h: ^Nn_Sequential) -> i64 {
	return 0 if h == nil else i64(len(h.seq.layers))
}

// Training mode (non-zero: dropout active, batch norm on batch statistics) or
// evaluation mode (0)
@(export, link_name = "wotan_nn_sequential_set_training")
wotan_nn_sequential_set_training :: proc "c" (h: ^Nn_Sequential, training: i32) -> Status {
	context = _context()
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, "wotan_nn_sequential_set_training", "h is NULL")}
	if training != 0 {nn.sequential_train(h.seq)} else {nn.sequential_eval(h.seq)}
	return .Ok
}

@(private = "file")
_add :: proc(fn: string, h: ^Nn_Sequential, bad: string, make_layer: proc(args: []int, fargs: []f64) -> nn.Layer, args: []int, fargs: []f64 = nil) -> Status {
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if bad != "" {return _fail_in(.Invalid_Argument, fn, bad)}
	nn.sequential_add(h.seq, make_layer(args, fargs))
	return .Ok
}

// a message unless every size is 1 ..= 2^28 and so is their product (a weight)
@(private = "file")
_sizes_bad :: proc(xs: ..i64) -> string {
	for x in xs {if x < 1 {return "the sizes must be at least 1"}}
	if !_fits(..xs) {return "a weight of these sizes exceeds 2^28 values"}
	return ""
}

// A dense layer x @ W + b with W [in_features, out_features] (Xavier) and b
// [1, out_features]
@(export, link_name = "wotan_nn_sequential_add_linear")
wotan_nn_sequential_add_linear :: proc "c" (h: ^Nn_Sequential, in_features, out_features: i64) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_linear", h, _sizes_bad(in_features, out_features), proc(a: []int, _: []f64) -> nn.Layer {
		return nn.linear_layer_new(a[0], a[1])
	}, {int(in_features), int(out_features)})
}

// An activation applied to every value (softmax: over the last dimension)
@(export, link_name = "wotan_nn_sequential_add_activation")
wotan_nn_sequential_add_activation :: proc "c" (h: ^Nn_Sequential, activation: Nn_Activation) -> Status {
	context = _context()
	bad := "" if activation >= .None && activation <= .Gelu_Tanh else "activation is not a wotan_nn_activation"
	return _add("wotan_nn_sequential_add_activation", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		return nn.Activation(a[0])
	}, {int(activation)})
}

// Inverted dropout with probability drop_prob in [0, 1), active in training
// mode
@(export, link_name = "wotan_nn_sequential_add_dropout")
wotan_nn_sequential_add_dropout :: proc "c" (h: ^Nn_Sequential, drop_prob: f64) -> Status {
	context = _context()
	bad := "" if drop_prob >= 0 && drop_prob < 1 else "drop_prob must be in [0, 1)"
	return _add("wotan_nn_sequential_add_dropout", h, bad, proc(_: []int, f: []f64) -> nn.Layer {
		return nn.dropout_layer_new(f[0])
	}, nil, {drop_prob})
}

// [n, c, h, w] to [n, c·h·w]
@(export, link_name = "wotan_nn_sequential_add_flatten")
wotan_nn_sequential_add_flatten :: proc "c" (h: ^Nn_Sequential) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_flatten", h, "", proc(_: []int, _: []f64) -> nn.Layer {return nn.FlattenLayer{}}, nil)
}

// A 2-D convolution of [n, in_channels, h, w] with a kernel_h x kernel_w
// kernel, strides and zero paddings per axis, and a bias when use_bias is
// non-zero
@(export, link_name = "wotan_nn_sequential_add_conv2d")
wotan_nn_sequential_add_conv2d :: proc "c" (h: ^Nn_Sequential, in_channels, out_channels, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w: i64, use_bias: i32) -> Status {
	context = _context()
	bad := _sizes_bad(out_channels, in_channels, kernel_h, kernel_w)
	if bad == "" && (stride_h < 1 || stride_w < 1 || pad_h < 0 || pad_w < 0 || !_fits(stride_h) || !_fits(stride_w) || !_fits(pad_h) || !_fits(pad_w)) {
		bad = "strides must be at least 1 and paddings 0 ..= 2^28"
	}
	return _add("wotan_nn_sequential_add_conv2d", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		return nn.conv2d_layer_new(a[0], a[1], a[2], a[4], a[6], a[8] != 0, kernel_w = a[3], stride_w = a[5], padding_w = a[7])
	}, {int(in_channels), int(out_channels), int(kernel_h), int(kernel_w), int(stride_h), int(stride_w), int(pad_h), int(pad_w), int(use_bias)})
}

// Max pooling with a kernel x kernel window
@(export, link_name = "wotan_nn_sequential_add_max_pool2d")
wotan_nn_sequential_add_max_pool2d :: proc "c" (h: ^Nn_Sequential, kernel, stride: i64) -> Status {
	context = _context()
	bad := _sizes_bad(kernel, stride)
	return _add("wotan_nn_sequential_add_max_pool2d", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		return nn.maxpool2d_layer_new(a[0], a[1])
	}, {int(kernel), int(stride)})
}

// Average pooling with a kernel x kernel window
@(export, link_name = "wotan_nn_sequential_add_avg_pool2d")
wotan_nn_sequential_add_avg_pool2d :: proc "c" (h: ^Nn_Sequential, kernel, stride: i64) -> Status {
	context = _context()
	bad := _sizes_bad(kernel, stride)
	return _add("wotan_nn_sequential_add_avg_pool2d", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		return nn.avgpool2d_layer_new(a[0], a[1])
	}, {int(kernel), int(stride)})
}

// Batch normalisation of [n, num_features, h, w] (running statistics updated
// with momentum in training mode)
@(export, link_name = "wotan_nn_sequential_add_batch_norm_2d")
wotan_nn_sequential_add_batch_norm_2d :: proc "c" (h: ^Nn_Sequential, num_features: i64, eps, momentum: f64) -> Status {
	context = _context()
	bad := _sizes_bad(num_features)
	return _add("wotan_nn_sequential_add_batch_norm_2d", h, bad, proc(a: []int, f: []f64) -> nn.Layer {
		return nn.batch_norm_2d_layer_new(a[0], f[0], f[1])
	}, {int(num_features)}, {eps, momentum})
}

// A recurrent layer over [batch, seq, input_size] starting from zero states:
// kind 0 an Elman RNN, 1 a GRU, 2 an LSTM; [batch, seq, hidden_size]
@(export, link_name = "wotan_nn_sequential_add_recurrent")
wotan_nn_sequential_add_recurrent :: proc "c" (h: ^Nn_Sequential, kind, input_size, hidden_size: i64) -> Status {
	context = _context()
	bad := _sizes_bad(input_size, 4 * hidden_size)
	if bad == "" && !_fits(hidden_size, 4 * hidden_size) {bad = "a weight of these sizes exceeds 2^28 values"}
	if kind < 0 || kind > 2 {bad = "kind must be 0 (RNN), 1 (GRU) or 2 (LSTM)"}
	return _add("wotan_nn_sequential_add_recurrent", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		switch a[0] {
		case 0:
			return nn.rnn_layer_new(a[1], a[2])
		case 1:
			return nn.gru_layer_new(a[1], a[2])
		}
		return nn.lstm_layer_new(a[1], a[2])
	}, {int(kind), int(input_size), int(hidden_size)})
}

// A lookup table of num_embeddings rows of embedding_dim: input [batch, seq]
// holds indices 0 ..< num_embeddings; [batch, seq, embedding_dim]
@(export, link_name = "wotan_nn_sequential_add_embedding")
wotan_nn_sequential_add_embedding :: proc "c" (h: ^Nn_Sequential, num_embeddings, embedding_dim: i64) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_embedding", h, _sizes_bad(num_embeddings, embedding_dim), proc(a: []int, _: []f64) -> nn.Layer {
		return nn.embedding_layer_new(a[0], a[1])
	}, {int(num_embeddings), int(embedding_dim)})
}

@(private = "file")
_heads_bad :: proc(d_model, num_heads: i64) -> string {
	if b := _sizes_bad(d_model, d_model); b != "" {return b}
	if num_heads < 1 || d_model % num_heads != 0 {return "num_heads must divide d_model"}
	return ""
}

// Multi-head self-attention over [batch, seq, d_model] with num_heads heads
// (dividing d_model); flash non-zero computes it in tiles, causal non-zero
// hides later positions
@(export, link_name = "wotan_nn_sequential_add_multi_head_attention")
wotan_nn_sequential_add_multi_head_attention :: proc "c" (h: ^Nn_Sequential, d_model, num_heads: i64, flash, causal: i32) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_multi_head_attention", h, _heads_bad(d_model, num_heads), proc(a: []int, _: []f64) -> nn.Layer {
		return nn.multi_head_attention_layer_new(a[0], a[1], a[2] != 0, a[3] != 0)
	}, {int(d_model), int(num_heads), int(flash), int(causal)})
}

// Layer normalisation over the last d_model values (rms non-zero: RMS
// normalisation, no bias)
@(export, link_name = "wotan_nn_sequential_add_layer_norm")
wotan_nn_sequential_add_layer_norm :: proc "c" (h: ^Nn_Sequential, d_model: i64, eps: f64, rms: i32) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_layer_norm", h, _sizes_bad(d_model), proc(a: []int, f: []f64) -> nn.Layer {
		return nn.rms_norm_layer_new(a[0], f[0]) if a[1] != 0 else nn.layer_norm_layer_new(a[0], f[0])
	}, {int(d_model), int(rms)}, {eps})
}

// A position-wise feed-forward block: linear d_model → d_ff, GELU (gelu_tanh
// non-zero: the tanh approximation), linear d_ff → d_model
@(export, link_name = "wotan_nn_sequential_add_ffn")
wotan_nn_sequential_add_ffn :: proc "c" (h: ^Nn_Sequential, d_model, d_ff: i64, gelu_tanh: i32) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_ffn", h, _sizes_bad(d_model, d_ff), proc(a: []int, _: []f64) -> nn.Layer {
		return nn.ffn_layer_new(a[0], a[1], a[2] != 0)
	}, {int(d_model), int(d_ff), int(gelu_tanh)})
}

// num_layers post-norm Transformer encoder blocks (self-attention and a
// feed-forward block, each with a residual and layer norm) over [batch, seq,
// d_model]; num_layers 1 adds a single block
@(export, link_name = "wotan_nn_sequential_add_transformer_encoder")
wotan_nn_sequential_add_transformer_encoder :: proc "c" (h: ^Nn_Sequential, num_layers, d_model, num_heads, d_ff: i64) -> Status {
	context = _context()
	bad := _heads_bad(d_model, num_heads)
	if bad == "" {bad = _sizes_bad(d_model, d_ff)}
	if bad == "" && (num_layers < 1 || num_layers > 1024) {bad = "num_layers must be 1 ..= 1024"}
	return _add("wotan_nn_sequential_add_transformer_encoder", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		if a[0] == 1 {return nn.transformer_encoder_block_new(a[1], a[2], a[3])}
		return nn.transformer_encoder_new(a[0], a[1], a[2], a[3])
	}, {int(num_layers), int(d_model), int(num_heads), int(d_ff)})
}

// A graph attention layer over [batch, nodes, in_features]: a linear map to
// hidden_dim, then attention of each node over its neighbours, weighted by
// log(adjacency) (adjacency [nodes, nodes], 0: no edge). The model keeps a
// copy of adjacency.
@(export, link_name = "wotan_nn_sequential_add_gat")
wotan_nn_sequential_add_gat :: proc "c" (h: ^Nn_Sequential, in_features, hidden_dim, num_heads: i64, adjacency: ^Tensor) -> Status {
	context = _context()
	fn :: "wotan_nn_sequential_add_gat"
	bad := _heads_bad(hidden_dim, num_heads)
	if bad == "" {bad = _sizes_bad(in_features, hidden_dim)}
	if adjacency == nil {bad = "adjacency is NULL"} else if adjacency.value.data.rows != adjacency.value.data.cols {bad = "adjacency must be square"}
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if bad != "" {return _fail_in(.Invalid_Argument, fn, bad)}
	// the layer frees its adjacency with the model: it gets a copy
	nn.sequential_add(h.seq, nn.gat_layer_new(int(in_features), int(hidden_dim), int(num_heads), wt.tensor_detach(_tt(adjacency))))
	return .Ok
}

// A Mamba block over [batch, seq, d_model] (layer norm, input-dependent state
// space scan with d_state states per channel, residual)
@(export, link_name = "wotan_nn_sequential_add_mamba")
wotan_nn_sequential_add_mamba :: proc "c" (h: ^Nn_Sequential, d_model, d_state: i64) -> Status {
	context = _context()
	return _add("wotan_nn_sequential_add_mamba", h, _sizes_bad(d_model, d_model, d_state), proc(a: []int, _: []f64) -> nn.Layer {
		return nn.mamba_layer_new(a[0], a[1])
	}, {int(d_model), int(d_state)})
}

// A mixture of num_experts feed-forward experts over [batch, seq, d_model],
// each position routed to its top_k experts (1 ..= num_experts)
@(export, link_name = "wotan_nn_sequential_add_moe")
wotan_nn_sequential_add_moe :: proc "c" (h: ^Nn_Sequential, d_model, d_ff, num_experts, top_k: i64) -> Status {
	context = _context()
	bad := _sizes_bad(d_model, d_ff, num_experts)
	if bad == "" && (top_k < 1 || top_k > num_experts) {bad = "top_k must be 1 ..= num_experts"}
	return _add("wotan_nn_sequential_add_moe", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		return nn.moe_layer_new(a[0], a[1], a[2], a[3])
	}, {int(d_model), int(d_ff), int(num_experts), int(top_k)})
}

// A 1-D convolution of channels-last sequences [batch, t, in_channels]: kernel
// size, dilation, zero padding on both sides (causal non-zero: dilation·(k -
// 1) on the left only), a bias when use_bias is non-zero, stride and groups
@(export, link_name = "wotan_nn_sequential_add_conv1d")
wotan_nn_sequential_add_conv1d :: proc "c" (h: ^Nn_Sequential, in_channels, out_channels, kernel_size, dilation, padding: i64, causal, use_bias: i32, stride, groups: i64) -> Status {
	context = _context()
	bad := _sizes_bad(out_channels, in_channels, kernel_size)
	if bad == "" && (dilation < 1 || stride < 1 || padding < 0 || !_fits(dilation, kernel_size) || !_fits(padding) || !_fits(stride)) {
		bad = "dilation and stride must be at least 1, padding 0 ..= 2^28"
	}
	if bad == "" && (groups < 1 || in_channels % groups != 0 || out_channels % groups != 0) {bad = "groups must divide in_channels and out_channels"}
	return _add("wotan_nn_sequential_add_conv1d", h, bad, proc(a: []int, _: []f64) -> nn.Layer {
		return nn.conv1d_layer_new(a[0], a[1], a[2], a[3], a[4], a[5] != 0, a[6] != 0, stride = a[7], groups = a[8])
	}, {int(in_channels), int(out_channels), int(kernel_size), int(dilation), int(padding), int(causal), int(use_bias), int(stride), int(groups)})
}

// A temporal convolution block over [batch, t, in_channels]: two causal
// dilated convolutions with ReLU and dropout, and a residual (a 1 x 1
// convolution when the channels differ)
@(export, link_name = "wotan_nn_sequential_add_tcn_block")
wotan_nn_sequential_add_tcn_block :: proc "c" (h: ^Nn_Sequential, in_channels, out_channels, kernel_size, dilation: i64, dropout: f64) -> Status {
	context = _context()
	bad := _sizes_bad(out_channels, max(in_channels, out_channels), kernel_size)
	if bad == "" && (in_channels < 1 || dilation < 1 || !_fits(dilation, kernel_size)) {bad = "in_channels and dilation must be at least 1"}
	if bad == "" && !(dropout >= 0 && dropout < 1) {bad = "dropout must be in [0, 1)"}
	return _add("wotan_nn_sequential_add_tcn_block", h, bad, proc(a: []int, f: []f64) -> nn.Layer {
		return nn.tcn_block_new(a[0], a[1], a[2], a[3], f[0])
	}, {int(in_channels), int(out_channels), int(kernel_size), int(dilation)}, {dropout})
}

// x [batch, seq, d] with d its feature size, as the attention layers read it;
// residual (the layer adds x to a result stored as one row): x stored as one
// row as well
@(private = "file")
_seq_bad :: proc(x: ^wt.Tensor, d: int, residual := false) -> bool {
	if residual && x.data.rows != 1 {return true}
	return x.shape[2] != d || x.shape[3] != 1 || !(x.data.cols == d || x.data.rows == 1)
}

// a message when x does not fit the layer
@(private = "file")
_layer_bad :: proc(layer: ^nn.Layer, x: ^wt.Tensor) -> string {
	xs := x.shape
	X := _th(x)
	switch &l in layer {
	case nn.LinearLayer:
		if !_inner_ok(X, _th(l.weights)) {return fmt.tprintf("the input does not match the in_features (%d) of a linear layer", l.in_features)}
	case nn.Conv2dLayer:
		if xs[1] != l.in_channels {return fmt.tprintf("a conv2d layer takes [n, %d, h, w]", l.in_channels)}
		if xs[2] + 2 * l.padding < l.kernel_size || xs[3] + 2 * l.padding_w < l.kernel_w {return "the padded input of a conv2d layer is smaller than its kernel"}
		oh, ow := i64((xs[2] + 2 * l.padding - l.kernel_size) / l.stride + 1), i64((xs[3] + 2 * l.padding_w - l.kernel_w) / l.stride_w + 1)
		if !_fits(i64(xs[0]), i64(l.in_channels * l.kernel_size * l.kernel_w), oh, ow) || !_fits(i64(xs[0]), i64(l.out_channels), oh, ow) {
			return "the output of a conv2d layer exceeds 2^28 values"
		}
	case nn.MaxPool2dLayer:
		if l.kernel_size > xs[2] || l.kernel_size > xs[3] {return "a pooling kernel is larger than its input"}
	case nn.AvgPool2dLayer:
		if l.kernel_size > xs[2] || l.kernel_size > xs[3] {return "a pooling kernel is larger than its input"}
	case nn.DropoutLayer, nn.Activation, nn.FlattenLayer:
	case nn.BatchNorm2dLayer:
		if xs[1] != l.num_features {return fmt.tprintf("a batch norm layer takes [n, %d, h, w]", l.num_features)}
	case nn.RNNLayer:
		if xs[3] != 1 || xs[2] != l.input_size {return fmt.tprintf("a recurrent layer takes [batch, seq, %d]", l.input_size)}
	case nn.GRULayer:
		if xs[3] != 1 || xs[2] != l.input_size {return fmt.tprintf("a recurrent layer takes [batch, seq, %d]", l.input_size)}
	case nn.LSTMLayer:
		if xs[3] != 1 || xs[2] != l.input_size {return fmt.tprintf("a recurrent layer takes [batch, seq, %d]", l.input_size)}
	case nn.EmbeddingLayer:
		for v in wt.tensor_values(x)[:xs[0] * xs[1]] {
			if !(v >= 0 && v < f64(l.num_embeddings)) {return fmt.tprintf("an embedding index is outside 0 ..< %d", l.num_embeddings)}
		}
	case nn.MultiHeadAttentionLayer:
		if _seq_bad(x, l.d_model) {return fmt.tprintf("an attention layer takes [batch, seq, %d]", l.d_model)}
	case nn.LayerNormLayer:
		d := l.d_model
		if l.rms ? wt.tensor_numel(x) % d != 0 : !(x.data.cols == d || (x.data.rows == 1 && x.data.cols % d == 0)) {
			return fmt.tprintf("a layer norm takes rows of %d values", d)
		}
	case nn.FFNLayer:
		if !_inner_ok(X, _th(l.fc1.weights)) {return fmt.tprintf("the input does not match the d_model (%d) of a feed-forward layer", l.d_model)}
	case nn.TransformerEncoderBlock:
		if _seq_bad(x, l.d_model, true) {return fmt.tprintf("an encoder takes [batch, seq, %d] stored as one row", l.d_model)}
	case nn.TransformerEncoder:
		if _seq_bad(x, l.d_model, true) {return fmt.tprintf("an encoder takes [batch, seq, %d] stored as one row", l.d_model)}
	case nn.GATLayer:
		a := l.adjacency
		if xs[2] * xs[3] != l.linear.in_features || x.data.rows != 1 {return fmt.tprintf("a GAT layer takes [batch, nodes, %d] stored as one row", l.linear.in_features)}
		if a.data.rows != xs[1] {return "the adjacency of a GAT layer must be [nodes, nodes] for the nodes of its input"}
	case nn.MambaLayer:
		if _seq_bad(x, l.d_model, !l.plain) {return fmt.tprintf("a Mamba layer takes [batch, seq, %d] stored as one row", l.d_model)}
		if !_fits(i64(xs[0]), i64(xs[1]), i64(l.d_model), i64(l.d_state)) {return "the states of a Mamba layer exceed 2^28 values"}
	case nn.MoELayer:
		if xs[2] * xs[3] != l.d_model {return fmt.tprintf("a mixture-of-experts layer takes [batch, seq, %d]", l.d_model)}
	case nn.Conv1dLayer:
		return _conv1d_layer_bad(&l, xs)
	case nn.TCNBlock:
		// without a 1 x 1 convolution the residual is x itself, which the block
		// adds to its one-row output: x must be stored as one row as well
		if l.downsample.weight == nil && x.data.rows != 1 {
			return "a TCN block whose channels do not change takes a sequence stored as one row (wotan_tensor_new_4d)"
		}
		return _conv1d_layer_bad(&l.conv1, xs)
	}
	return ""
}

@(private = "file")
_conv1d_layer_bad :: proc(l: ^nn.Conv1dLayer, xs: [4]int) -> string {
	if xs[3] != 1 || xs[2] != l.in_channels {return fmt.tprintf("a conv1d layer takes [batch, t, %d]", l.in_channels)}
	B, T := i64(xs[0]), i64(xs[1])
	span := T + i64(l.pad_left + l.pad_right) - i64(l.dilation * (l.kernel_size - 1))
	if span < 1 {return "a sequence is shorter than the receptive field of a conv1d layer"}
	t_out := (span - 1) / i64(max(l.stride, 1)) + 1
	if !_fits(B, t_out, i64(l.out_channels)) || !_fits(B, t_out, i64(l.kernel_size), i64(l.in_channels)) || !_fits(B, T + i64(l.pad_left + l.pad_right), i64(l.in_channels)) {
		return "the output of a conv1d layer exceeds 2^28 values"
	}
	return ""
}

// The model applied to x: a new node of x's graph. Each layer's input is
// checked before it runs; on a refusal the partial results are freed and the
// message names the layer.
@(export, link_name = "wotan_nn_sequential_forward")
wotan_nn_sequential_forward :: proc "c" (h: ^Nn_Sequential, x: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_sequential_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	s := h.seq
	input := _tt(x)
	cur := input
	rec := nn.forward_record_begin()
	for &layer, i in s.layers {
		if msg := _layer_bad(&layer, cur); msg != "" {
			// free what the earlier layers made
			if cur != input && cur.requires_grad {
				nn.forward_record_end(rec, cur)
				wt.tensor_free_graph(cur)
			} else {
				nn.forward_record_end(rec)
			}
			return _fail_in(.Invalid_Argument, fn, fmt.tprintf("layer %d: %s", i, msg))
		}
		// the library's forward on this layer alone (a one-layer view of the model)
		one := nn.Sequential {
			training  = s.training,
			allocator = s.allocator,
		}
		(^runtime.Raw_Dynamic_Array)(&one.layers)^ = {
			data = &s.layers[i],
			len  = 1,
			cap  = 1,
		}
		cur = nn.sequential_forward(&one, cur)
	}
	nn.forward_record_end(rec, cur)
	if cur == input {
		// no layers: a copy, so that the result is never the input itself
		cur = wt.tensor_detach(input)
	}
	out^ = _th(cur)
	return .Ok
}

// The parameters of the model in layer order (all non-zero: also frozen ones);
// borrowed tensors in a list
@(export, link_name = "wotan_nn_sequential_parameters")
wotan_nn_sequential_parameters :: proc "c" (h: ^Nn_Sequential, all: i32, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_sequential_parameters"
	if h == nil || out == nil {return _fail_in(.Invalid_Argument, fn, "h or out is NULL")}
	ps := nn.sequential_parameters(h.seq, all = all != 0)
	items := make([]^Tensor, len(ps))
	for p, i in ps {items[i] = _th(p)}
	delete(ps)
	out^ = new_clone(Tensor_List{items})
	return .Ok
}

// Freezes (no gradient) the layers start ..< end, or unfreezes them with
// frozen 0
@(export, link_name = "wotan_nn_sequential_set_frozen")
wotan_nn_sequential_set_frozen :: proc "c" (h: ^Nn_Sequential, start, end: i64, frozen: i32) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_sequential_set_frozen"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if start < 0 || end < start || end > i64(len(h.seq.layers)) {return _fail_in(.Invalid_Argument, fn, "the layers are out of range")}
	if frozen != 0 {
		nn.sequential_freeze_range(h.seq, int(start), int(end))
	} else {
		// unfreeze_all, then freeze the rest again would lose other ranges: set
		// requires_grad on the range's parameters directly
		for &layer in h.seq.layers[start:end] {
			ps := make([dynamic]^wt.Tensor, context.temp_allocator)
			nn.layer_parameters(&layer, &ps, all = true)
			for p in ps {nn.tensor_set_requires_grad(p, true)}
		}
	}
	return .Ok
}

// Registers every trainable parameter of the model with the optimizer
@(export, link_name = "wotan_nn_sequential_add_to_adam")
wotan_nn_sequential_add_to_adam :: proc "c" (h: ^Nn_Sequential, opt: ^Nn_Adam) -> Status {
	context = _context()
	_clear_error()
	if h == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_sequential_add_to_adam", "h or opt is NULL")}
	nn.sequential_add_to_adam(h.seq, &opt.value)
	return .Ok
}

// Registers every trainable parameter of the model with the optimizer
@(export, link_name = "wotan_nn_sequential_add_to_sgd")
wotan_nn_sequential_add_to_sgd :: proc "c" (h: ^Nn_Sequential, opt: ^Nn_SGD) -> Status {
	context = _context()
	_clear_error()
	if h == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_sequential_add_to_sgd", "h or opt is NULL")}
	nn.sequential_add_to_sgd(h.seq, &opt.value)
	return .Ok
}

// ---------------------------------------------------------------------------
// Optimizers
// ---------------------------------------------------------------------------

// A new Adam optimizer: learning rate > 0, betas in [0, 1), epsilon > 0,
// weight_decay >= 0 (decoupled, AdamW; 0 is Adam). PyTorch's defaults are
// 0.001, 0.9, 0.999, 1e-8, 0.
@(export, link_name = "wotan_nn_adam_new")
wotan_nn_adam_new :: proc "c" (learning_rate, beta_1, beta_2, epsilon, weight_decay: f64, out: ^^Nn_Adam) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_adam_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if !(learning_rate > 0) || !(beta_1 >= 0 && beta_1 < 1) || !(beta_2 >= 0 && beta_2 < 1) || !(epsilon > 0) || !(weight_decay >= 0) {
		return _fail_in(.Invalid_Argument, fn, "learning_rate and epsilon must be positive, the betas in [0, 1), weight_decay not negative")
	}
	out^ = new_clone(Nn_Adam{nn.adam_new(learning_rate, beta_1, beta_2, epsilon, weight_decay = weight_decay)})
	return .Ok
}

// Frees the optimizer, not the parameters (NULL is ignored).
@(export, link_name = "wotan_nn_adam_free")
wotan_nn_adam_free :: proc "c" (opt: ^Nn_Adam) {
	if opt == nil {return}
	context = _context()
	nn.adam_free(&opt.value)
	free(opt)
}

// Registers a parameter; lr > 0 gives it its own learning rate (it then
// scales with later changes of the optimizer's rate), lr 0 the optimizer's
@(export, link_name = "wotan_nn_adam_add_param")
wotan_nn_adam_add_param :: proc "c" (opt: ^Nn_Adam, param: ^Tensor, lr: f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_adam_add_param"
	if opt == nil || param == nil {return _fail_in(.Invalid_Argument, fn, "opt or param is NULL")}
	if !(lr >= 0) {return _fail_in(.Invalid_Argument, fn, "lr must not be negative")}
	if lr > 0 {nn.adam_add_param_with_lr(&opt.value, _tt(param), lr)} else {nn.adam_add_param(&opt.value, _tt(param))}
	return .Ok
}

// One update of every registered parameter that holds a gradient
@(export, link_name = "wotan_nn_adam_step")
wotan_nn_adam_step :: proc "c" (opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_adam_step", "opt is NULL")}
	nn.adam_step(&opt.value)
	return .Ok
}

// Sets the gradients of the registered parameters to zero
@(export, link_name = "wotan_nn_adam_zero_grad")
wotan_nn_adam_zero_grad :: proc "c" (opt: ^Nn_Adam) -> Status {
	context = _context()
	_clear_error()
	if opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_adam_zero_grad", "opt is NULL")}
	nn.adam_zero_grad(&opt.value)
	return .Ok
}

// Changes the learning rate (> 0), e.g. for a schedule
@(export, link_name = "wotan_nn_adam_set_learning_rate")
wotan_nn_adam_set_learning_rate :: proc "c" (opt: ^Nn_Adam, learning_rate: f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_adam_set_learning_rate"
	if opt == nil {return _fail_in(.Invalid_Argument, fn, "opt is NULL")}
	if !(learning_rate > 0) {return _fail_in(.Invalid_Argument, fn, "learning_rate must be positive")}
	opt.value.learning_rate = learning_rate
	return .Ok
}

// Scales the gradients of the registered parameters so that their joint norm
// is at most max_norm (> 0); out_norm receives the norm before (may be NULL)
@(export, link_name = "wotan_nn_adam_clip_grad_norm")
wotan_nn_adam_clip_grad_norm :: proc "c" (opt: ^Nn_Adam, max_norm: f64, out_norm: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_adam_clip_grad_norm"
	if opt == nil {return _fail_in(.Invalid_Argument, fn, "opt is NULL")}
	if !(max_norm > 0) {return _fail_in(.Invalid_Argument, fn, "max_norm must be positive")}
	n := nn.clip_grad_norm_adam(&opt.value, max_norm)
	if out_norm != nil {out_norm^ = n}
	return .Ok
}

// A new SGD optimizer: learning rate > 0, momentum in [0, 1), weight_decay >=
// 0 (an L2 penalty), nesterov non-zero for Nesterov momentum
@(export, link_name = "wotan_nn_sgd_new")
wotan_nn_sgd_new :: proc "c" (learning_rate, momentum, weight_decay: f64, nesterov: i32, out: ^^Nn_SGD) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_sgd_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if !(learning_rate > 0) || !(momentum >= 0 && momentum < 1) || !(weight_decay >= 0) {
		return _fail_in(.Invalid_Argument, fn, "learning_rate must be positive, momentum in [0, 1), weight_decay not negative")
	}
	out^ = new_clone(Nn_SGD{nn.sgd_new(learning_rate, momentum = momentum, weight_decay = weight_decay, nesterov = nesterov != 0)})
	return .Ok
}

// Frees the optimizer, not the parameters (NULL is ignored).
@(export, link_name = "wotan_nn_sgd_free")
wotan_nn_sgd_free :: proc "c" (opt: ^Nn_SGD) {
	if opt == nil {return}
	context = _context()
	nn.sgd_free(&opt.value)
	free(opt)
}

// Registers a parameter
@(export, link_name = "wotan_nn_sgd_add_param")
wotan_nn_sgd_add_param :: proc "c" (opt: ^Nn_SGD, param: ^Tensor) -> Status {
	context = _context()
	_clear_error()
	if opt == nil || param == nil {return _fail_in(.Invalid_Argument, "wotan_nn_sgd_add_param", "opt or param is NULL")}
	nn.sgd_add_param(&opt.value, _tt(param))
	return .Ok
}

// One update of every registered parameter that holds a gradient
@(export, link_name = "wotan_nn_sgd_step")
wotan_nn_sgd_step :: proc "c" (opt: ^Nn_SGD) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_sgd_step", "opt is NULL")}
	nn.sgd_step(&opt.value)
	return .Ok
}

// Sets the gradients of the registered parameters to zero
@(export, link_name = "wotan_nn_sgd_zero_grad")
wotan_nn_sgd_zero_grad :: proc "c" (opt: ^Nn_SGD) -> Status {
	context = _context()
	_clear_error()
	if opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_sgd_zero_grad", "opt is NULL")}
	nn.sgd_zero_grad(&opt.value)
	return .Ok
}

// Changes the learning rate (> 0)
@(export, link_name = "wotan_nn_sgd_set_learning_rate")
wotan_nn_sgd_set_learning_rate :: proc "c" (opt: ^Nn_SGD, learning_rate: f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_sgd_set_learning_rate"
	if opt == nil {return _fail_in(.Invalid_Argument, fn, "opt is NULL")}
	if !(learning_rate > 0) {return _fail_in(.Invalid_Argument, fn, "learning_rate must be positive")}
	opt.value.learning_rate = learning_rate
	return .Ok
}

// Scales the gradients of the registered parameters so that their joint norm
// is at most max_norm (> 0); out_norm receives the norm before (may be NULL)
@(export, link_name = "wotan_nn_sgd_clip_grad_norm")
wotan_nn_sgd_clip_grad_norm :: proc "c" (opt: ^Nn_SGD, max_norm: f64, out_norm: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_sgd_clip_grad_norm"
	if opt == nil {return _fail_in(.Invalid_Argument, fn, "opt is NULL")}
	if !(max_norm > 0) {return _fail_in(.Invalid_Argument, fn, "max_norm must be positive")}
	n := nn.clip_grad_norm_sgd(&opt.value, max_norm)
	if out_norm != nil {out_norm^ = n}
	return .Ok
}

// ---------------------------------------------------------------------------
// Parameter files
// ---------------------------------------------------------------------------

// Saves the values of the tensors in order with their frozen flags and, when
// opt is not NULL, the Adam state of those registered in it. out_ok is 1, or
// 0 when the file cannot be written.
@(export, link_name = "wotan_nn_save_parameters")
wotan_nn_save_parameters :: proc "c" (path: cstring, params: [^]^Tensor, params_len: i64, opt: ^Nn_Adam, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_save_parameters"
	if path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, fn, "path or out_ok is NULL")}
	ps, ok := _slice(params, params_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "params is NULL or its length is negative")}
	for p in ps {if p == nil {return _fail_in(.Invalid_Argument, fn, "a tensor is NULL")}}
	out_ok^ = 1 if nn.save_parameters(string(path), transmute([]^wt.Tensor)ps, nil if opt == nil else &opt.value) else 0
	return .Ok
}

// Loads a file of wotan_nn_save_parameters into the tensors, which must have
// the stored count and shapes, and their frozen flags; with opt, the Adam
// state of the parameters registered in it (registered as when saving).
// out_ok is 0, and nothing changes, for a missing or foreign file or a count
// or shape that does not match.
@(export, link_name = "wotan_nn_load_parameters")
wotan_nn_load_parameters :: proc "c" (path: cstring, params: [^]^Tensor, params_len: i64, opt: ^Nn_Adam, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_load_parameters"
	if path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, fn, "path or out_ok is NULL")}
	ps, ok := _slice(params, params_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "params is NULL or its length is negative")}
	for p in ps {if p == nil {return _fail_in(.Invalid_Argument, fn, "a tensor is NULL")}}
	meta, lok := nn.load_parameters(string(path), transmute([]^wt.Tensor)ps, nil if opt == nil else &opt.value)
	delete(meta)
	out_ok^ = 1 if lok else 0
	return .Ok
}

// ---------------------------------------------------------------------------
// Probabilistic losses: a 1 x 1 result
// ---------------------------------------------------------------------------

// The Gaussian negative log-likelihood ½·mean(log v + (target - mu)² / v), v =
// max(var, eps) (mu, var and target: the same rows and columns)
@(export, link_name = "wotan_nn_gaussian_nll_loss")
wotan_nn_gaussian_nll_loss :: proc "c" (mu, var_, target: ^Tensor, eps: f64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_gaussian_nll_loss"
	if s := _begin(fn, out, mu, var_, target); s != .Ok {return s}
	if !_same(mu, var_) || !_same(mu, target) {return _fail_in(.Invalid_Argument, fn, "mu, var and target must have the same rows and columns")}
	out^ = _th(nn.gaussian_nll_loss(_tt(mu), _tt(var_), _tt(target), eps))
	return .Ok
}

// The Student-t negative log-likelihood (with all constants) of target under
// location mu, scale sigma > 0 and nu > 0 degrees of freedom, averaged (all
// four: the same rows and columns; nu may be learned)
@(export, link_name = "wotan_nn_student_t_nll_loss")
wotan_nn_student_t_nll_loss :: proc "c" (mu, sigma, nu, target: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_student_t_nll_loss"
	if s := _begin(fn, out, mu, sigma, nu, target); s != .Ok {return s}
	if !_same(mu, sigma) || !_same(mu, nu) || !_same(mu, target) {return _fail_in(.Invalid_Argument, fn, "mu, sigma, nu and target must have the same rows and columns")}
	out^ = _th(nn.student_t_nll_loss(_tt(mu), _tt(sigma), _tt(nu), _tt(target)))
	return .Ok
}

// The pinball loss of predicted quantiles pred (len(quantiles) values per
// target, column j at level quantiles[j] in (0, 1)) for the targets
@(export, link_name = "wotan_nn_quantile_loss")
wotan_nn_quantile_loss :: proc "c" (pred: ^Tensor, target: [^]f64, target_len: i64, quantiles: [^]f64, quantiles_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_quantile_loss"
	if s := _begin(fn, out, pred); s != .Ok {return s}
	y, yok := _slice(target, target_len)
	q, qok := _slice(quantiles, quantiles_len)
	if !yok || !qok || len(y) == 0 || len(q) == 0 {return _fail_in(.Invalid_Argument, fn, "target or quantiles is NULL or empty")}
	if _numel(pred) != len(y) * len(q) {return _fail_in(.Invalid_Argument, fn, "pred must hold len(quantiles) values per target")}
	for v in q {if !(v > 0 && v < 1) {return _fail_in(.Invalid_Argument, fn, "the quantile levels must be in (0, 1)")}}
	out^ = _th(nn.quantile_loss(_tt(pred), y, q))
	return .Ok
}
