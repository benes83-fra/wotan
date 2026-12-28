package capi

// Hand-written wrappers of nn: Sequential models built layer by layer (and
// their layers used on their own), positional encodings, cross-attention and
// Transformer decoder blocks, GPT models with cached generation and
// sampling, BERT models, the GPT-2, WordPiece and time-series tokenizers,
// VAEs, GANs and MLPs, the training of ml_finance's token forecaster, the
// Adam (also on a learning-rate schedule) and SGD optimizers, parameter files
// and checkpoints, image augmentation and the probabilistic losses. A
// forward pass checks the input of every layer before running it, so a shape
// that does not fit fails with WOTAN_STATUS_INVALID_ARGUMENT instead of stopping the
// process.

import "base:runtime"
import "core:encoding/json"
import "core:fmt"
import "core:math"
import "core:os"
import nn "../wotan/nn"
import tk "../wotan/nn/tokenizers"
import mlf "../wotan/ml_finance"
import la "../wotan/linalg"
import wt "../wotan/tensor"
import wopt "../wotan/optimize"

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

// the library's forward of layer i alone (a one-layer view of the model)
@(private = "file")
_one_layer_forward :: proc(s: ^nn.Sequential, i: int, x: ^wt.Tensor) -> ^wt.Tensor {
	one := nn.Sequential {
		training  = s.training,
		allocator = s.allocator,
	}
	(^runtime.Raw_Dynamic_Array)(&one.layers)^ = {
		data = &s.layers[i],
		len  = 1,
		cap  = 1,
	}
	return nn.sequential_forward(&one, x)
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
		// one row of in_features values reads as a [1, in] matrix, not [1, 1, in]
		if xs[0] * xs[1] == 1 {return "a GAT layer needs more than one node in a batch of one (the library reads a single node as a plain matrix)"}
	case nn.MambaLayer:
		if _seq_bad(x, l.d_model, !l.plain) {return fmt.tprintf("a Mamba layer takes [batch, seq, %d] stored as one row", l.d_model)}
		if !_fits(i64(xs[0]), i64(xs[1]), i64(l.d_model), i64(l.d_state)) {return "the states of a Mamba layer exceed 2^28 values"}
		// the library crashes (depending on the weights) on a single position
		if xs[0] * xs[1] == 1 {return "a Mamba layer needs batch * seq >= 2 (the library fails on a single position)"}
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
		cur = _one_layer_forward(s, i, cur)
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

// ---------------------------------------------------------------------------
// GPT
// ---------------------------------------------------------------------------

// A decoder-only Transformer (GPT): token and learned position embeddings,
// pre-norm blocks of causal self-attention and a feed-forward network (or a
// mixture of experts), a final norm and the output projection to the
// vocabulary. Free it with wotan_nn_gpt_free.
Nn_GPT :: struct {
	model: ^nn.GPTModel,
}

// The keys and values of the positions a GPT model has seen (generation
// token by token); free it with wotan_nn_gpt_cache_free.
Nn_GPT_Cache :: struct {
	value: nn.GPT_KV_Cache,
	model: ^nn.GPTModel,
	scope: wt.Graph_Scope,
}

// A new GPT model with random weights. Every size must be at least 1 and
// d_model a multiple of num_heads; dropout (on the attention and
// feed-forward outputs in training) in [0, 1). use_moe non-zero gives every
// block a mixture of num_experts experts of which top_k (1 ..= num_experts)
// run per token; otherwise num_experts and top_k are ignored. rms_norm
// non-zero uses RMSNorm instead of LayerNorm, tie_embeddings non-zero reuses
// the token embedding as the output weights, gelu_tanh non-zero the tanh
// approximation of GELU (GPT-2), use_flash non-zero FlashAttention.
@(export, link_name = "wotan_nn_gpt_new")
wotan_nn_gpt_new :: proc "c" (vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len: i64, use_flash, use_moe: i32, num_experts, top_k: i64, dropout: f64, rms_norm, tie_embeddings, gelu_tanh: i32, out: ^^Nn_GPT) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_gpt_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if vocab_size < 1 || d_model < 1 || num_heads < 1 || d_ff < 1 || num_layers < 1 || max_seq_len < 1 {
		return _fail_in(.Invalid_Argument, fn, "every size must be at least 1")
	}
	if d_model % num_heads != 0 {return _fail_in(.Invalid_Argument, fn, "d_model must be a multiple of num_heads")}
	if !(dropout >= 0 && dropout < 1) {return _fail_in(.Invalid_Argument, fn, "dropout must be in [0, 1)")}
	if use_moe != 0 && (num_experts < 1 || top_k < 1 || top_k > num_experts) {
		return _fail_in(.Invalid_Argument, fn, "num_experts must be at least 1 and top_k in 1 ..= num_experts")
	}
	experts := num_experts if use_moe != 0 else 1
	if !_fits(vocab_size, d_model) || !_fits(max_seq_len, d_model) || !_fits(d_model, d_model) || !_fits(experts, d_model, d_ff) || !_fits(num_layers, 4 * d_model * d_model + 2 * experts * d_model * d_ff) {
		return _fail_in(.Invalid_Argument, fn, "the model exceeds 2^28 values per weight matrix or block")
	}
	m := new(nn.GPTModel)
	m^ = nn.gpt_model_new(
		int(vocab_size),
		int(d_model),
		int(num_heads),
		int(d_ff),
		int(num_layers),
		int(max_seq_len),
		use_flash = use_flash != 0,
		use_moe = use_moe != 0,
		num_experts = int(experts),
		top_k = int(top_k) if use_moe != 0 else 1,
		dropout = dropout,
		rms_norm = rms_norm != 0,
		tie_embeddings = tie_embeddings != 0,
		gelu_tanh = gelu_tanh != 0,
	)
	out^ = new_clone(Nn_GPT{m})
	return .Ok
}

// Frees the model and its parameters (NULL is ignored)
@(export, link_name = "wotan_nn_gpt_free")
wotan_nn_gpt_free :: proc "c" (h: ^Nn_GPT) {
	if h == nil {return}
	context = _context()
	nn.gpt_model_free(h.model)
	free(h.model)
	free(h)
}

// The model's sizes; any out pointer may be NULL
@(export, link_name = "wotan_nn_gpt_config")
wotan_nn_gpt_config :: proc "c" (h: ^Nn_GPT, out_vocab_size, out_d_model, out_num_heads, out_d_ff, out_num_layers, out_max_seq_len: ^i64) -> Status {
	context = _context()
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, "wotan_nn_gpt_config", "h is NULL")}
	m := h.model
	vals := [6]int{m.vocab_size, m.d_model, m.num_heads, m.d_ff, m.num_layers, m.max_seq_len}
	outs := [6]^i64{out_vocab_size, out_d_model, out_num_heads, out_d_ff, out_num_layers, out_max_seq_len}
	for o, i in outs {if o != nil {o^ = i64(vals[i])}}
	return .Ok
}

// Why token ids [batch, seq] (with `start` positions before them) do not fit
// the model, or ""
@(private = "file")
_gpt_ids_bad :: proc(m: ^nn.GPTModel, ids: ^wt.Tensor, start: int) -> string {
	// ids index the token embedding (after wotan_nn_gpt_replace_output_head
	// its vocabulary differs from vocab_size, the head's)
	return _ids_bad(ids, m.token_emb.num_embeddings, m.max_seq_len, max(m.vocab_size, m.d_ff, m.d_model), m.num_heads, start)
}

// Why ids [batch, seq] (with `start` positions before them) do not fit a
// model of `tokens` token embeddings and max_seq_len positions, or ""
// (widest: the largest last dimension of its tensors)
@(private = "file")
_ids_bad :: proc(ids: ^wt.Tensor, tokens, max_seq_len, widest, heads, start: int, what := "token id") -> string {
	s := ids.shape
	if s[2] != 1 || s[3] != 1 || s[0] < 1 || s[1] < 1 || s[0] * s[1] != len(ids.data.data) {
		return "ids must have the shape [batch, seq]"
	}
	if start + s[1] > max_seq_len {
		if start == 0 {return fmt.tprintf("the sequence is longer than max_seq_len (%d)", max_seq_len)}
		return fmt.tprintf("%d cached and %d new positions exceed max_seq_len (%d); reset the cache", start, s[1], max_seq_len)
	}
	for v in ids.data.data {
		if !(v >= 0 && v < f64(tokens)) || v != f64(int(v)) {
			return fmt.tprintf("a %s is not an integer in 0 ..< %d", what, tokens)
		}
	}
	b, n := i64(s[0]), i64(s[1])
	if !_fits(b, n, i64(widest)) || !_fits(b, i64(heads), n, i64(start) + n) {
		return "the batch exceeds 2^28 values per tensor"
	}
	return ""
}

// Logits [batch, seq, vocab_size] of token ids [batch, seq] (integers in
// 0 ..< the vocab_size the model was made with, seq <= max_seq_len; a
// tensor of rows = batch, cols = seq or of wotan_tensor_new_4d(ids, n,
// batch, seq, 1, 1)). Attention is causal;
// mask, if not NULL, is an additive [seq, seq] mask on top (mask_len =
// seq * seq; -1e9 hides a key). training non-zero applies dropout. The
// logits are part of the graph of the parameters: wotan_tensor_free_graph
// of them, or of a loss made from them, frees it.
@(export, link_name = "wotan_nn_gpt_forward")
wotan_nn_gpt_forward :: proc "c" (h: ^Nn_GPT, ids: ^Tensor, mask: [^]f64, mask_len: i64, training: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	return _gpt_forward("wotan_nn_gpt_forward", h, ids, mask, mask_len, training, out, nil)
}

// wotan_nn_gpt_forward of a mixture-of-experts model that also gives the
// load-balancing loss summed over the blocks as a tensor of the same graph
// (out_aux; NULL for a model without experts). Add it, weighted, to the loss
// before wotan_tensor_backward: wotan_tensor_free_graph of that loss then
// frees both. Its value is also wotan_nn_gpt_aux_loss_value.
@(export, link_name = "wotan_nn_gpt_forward_aux")
wotan_nn_gpt_forward_aux :: proc "c" (h: ^Nn_GPT, ids: ^Tensor, mask: [^]f64, mask_len: i64, training: i32, out: ^^Tensor, out_aux: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_gpt_forward_aux"
	if out_aux == nil {
		_clear_error()
		if out != nil {out^ = nil}
		return _fail_in(.Invalid_Argument, fn, "out_aux is NULL")
	}
	out_aux^ = nil
	return _gpt_forward(fn, h, ids, mask, mask_len, training, out, out_aux)
}

@(private = "file")
_gpt_forward :: proc(fn: string, h: ^Nn_GPT, ids: ^Tensor, mask: [^]f64, mask_len: i64, training: i32, out: ^^Tensor, out_aux: ^^Tensor) -> Status {
	if s := _begin(fn, out, ids); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	m := h.model
	if msg := _gpt_ids_bad(m, _tt(ids), 0); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	mk, ok := _slice(mask, mask_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "mask is NULL or its length is negative")}
	seq := _tt(ids).shape[1]
	if mk != nil && len(mk) != seq * seq {return _fail_in(.Invalid_Argument, fn, "mask must hold seq * seq values")}
	logits := nn.gpt_model_forward(m, _tt(ids), mk, training != 0, aux_loss = out_aux != nil)
	out^ = _th(logits)
	if out_aux != nil {out_aux^ = _th(m.aux_loss)}
	return .Ok
}

// The load-balancing loss of the last forward pass (0 without experts)
@(export, link_name = "wotan_nn_gpt_aux_loss_value")
wotan_nn_gpt_aux_loss_value :: proc "c" (h: ^Nn_GPT) -> f64 {
	return 0 if h == nil else h.model.total_aux_loss
}

// A new, empty cache for generating `batch` sequences with the model
@(export, link_name = "wotan_nn_gpt_cache_new")
wotan_nn_gpt_cache_new :: proc "c" (h: ^Nn_GPT, batch: i64, out: ^^Nn_GPT_Cache) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_gpt_cache_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	m := h.model
	if batch < 1 || !_fits(batch, i64(m.max_seq_len), i64(m.d_model)) {return _fail_in(.Invalid_Argument, fn, "batch must be at least 1 and batch * max_seq_len * d_model at most 2^28")}
	c := new(Nn_GPT_Cache)
	c.value = nn.gpt_kv_cache_new(m, int(batch))
	c.model = m
	out^ = c
	return .Ok
}

// Frees the cache (NULL is ignored)
@(export, link_name = "wotan_nn_gpt_cache_free")
wotan_nn_gpt_cache_free :: proc "c" (c: ^Nn_GPT_Cache) {
	if c == nil {return}
	context = _context()
	nn.gpt_kv_cache_free(&c.value)
	wt.graph_scope_destroy(&c.scope)
	free(c)
}

// Forgets every cached position (to start a new sequence)
@(export, link_name = "wotan_nn_gpt_cache_reset")
wotan_nn_gpt_cache_reset :: proc "c" (c: ^Nn_GPT_Cache) -> Status {
	context = _context()
	_clear_error()
	if c == nil {return _fail_in(.Invalid_Argument, "wotan_nn_gpt_cache_reset", "c is NULL")}
	nn.gpt_kv_cache_reset(&c.value)
	return .Ok
}

// The number of cached positions (0 for NULL); at most max_seq_len
@(export, link_name = "wotan_nn_gpt_cache_length")
wotan_nn_gpt_cache_length :: proc "c" (c: ^Nn_GPT_Cache) -> i64 {
	return 0 if c == nil else i64(c.value.length)
}

// Logits [batch, n, vocab_size] of the n new token ids [batch, n] that
// follow the cached positions; their keys and values join the cache. Equal
// to the last n positions of wotan_nn_gpt_forward over the whole sequence
// (without dropout). Records no graph: free the logits with
// wotan_tensor_free. Fails when the cache belongs to another model, its
// batch differs, or the sequence would pass max_seq_len (reset the cache and
// feed the last tokens again).
@(export, link_name = "wotan_nn_gpt_forward_cached")
wotan_nn_gpt_forward_cached :: proc "c" (h: ^Nn_GPT, c: ^Nn_GPT_Cache, ids: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_gpt_forward_cached"
	if s := _begin(fn, out, ids); s != .Ok {return s}
	if h == nil || c == nil {return _fail_in(.Invalid_Argument, fn, "h or c is NULL")}
	if c.model != h.model {return _fail_in(.Invalid_Argument, fn, "the cache belongs to another model")}
	x := _tt(ids)
	if msg := _gpt_ids_bad(h.model, x, c.value.length); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if x.shape[0] != c.value.batch {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("the batch differs from the cache's (%d)", c.value.batch))}
	// a no-grad scope of the cache: every intermediate goes at its end
	wt.graph_begin(&c.scope, no_grad = true)
	logits := nn.gpt_model_forward_cached(h.model, &c.value, x)
	res := wt.tensor_new(la.matrix_from_flat(logits.data.data, logits.data.rows, logits.data.cols), false, context.allocator)
	res.shape = logits.shape
	wt.graph_end(&c.scope)
	out^ = _th(res)
	return .Ok
}

@(private = "file")
_sample_args :: proc(fn: string, logits: [^]f64, n: i64, recent: [^]i64, recent_len: i64, out_token: ^i64) -> ([]f64, []int, Status) {
	_clear_error()
	if out_token == nil {return nil, nil, _fail_in(.Invalid_Argument, fn, "out_token is NULL")}
	out_token^ = -1
	v, ok := _slice(logits, n)
	if !ok || n < 1 {return nil, nil, _fail_in(.Invalid_Argument, fn, "logits is NULL or empty")}
	r, rok := _slice(recent, recent_len)
	if !rok {return nil, nil, _fail_in(.Invalid_Argument, fn, "recent is NULL or its length is negative")}
	toks := make([]int, len(r), context.temp_allocator)
	for x, i in r {toks[i] = int(x)}
	return v, toks, .Ok
}

// Samples a token index from logits (one position, n = vocab_size values)
// with probabilities softmax(logits / temperature); temperature <= 0 picks
// the largest logit. A repetition penalty > 1 divides the positive logits of
// the tokens in recent (ids outside 0 ..< n are ignored) by it and
// multiplies their negative ones (1: none). Draws from the generator of
// wotan_set_seed.
@(export, link_name = "wotan_nn_gpt_sample_temperature")
wotan_nn_gpt_sample_temperature :: proc "c" (logits: [^]f64, n: i64, temperature: f64, recent: [^]i64, recent_len: i64, penalty: f64, out_token: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	v, r, s := _sample_args("wotan_nn_gpt_sample_temperature", logits, n, recent, recent_len, out_token)
	if s != .Ok {return s}
	out_token^ = i64(nn.gpt_sample_temperature(v, temperature, r, penalty))
	return .Ok
}

// wotan_nn_gpt_sample_temperature among the k largest logits only (k <= 0 or
// k >= n: all)
@(export, link_name = "wotan_nn_gpt_sample_top_k")
wotan_nn_gpt_sample_top_k :: proc "c" (logits: [^]f64, n: i64, k: i64, temperature: f64, recent: [^]i64, recent_len: i64, penalty: f64, out_token: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	v, r, s := _sample_args("wotan_nn_gpt_sample_top_k", logits, n, recent, recent_len, out_token)
	if s != .Ok {return s}
	out_token^ = i64(nn.gpt_sample_top_k(v, int(clamp(k, 0, n)), temperature, r, penalty))
	return .Ok
}

// wotan_nn_gpt_sample_temperature among the smallest set of most likely
// tokens whose probability reaches p (nucleus sampling; p >= 1: all)
@(export, link_name = "wotan_nn_gpt_sample_top_p")
wotan_nn_gpt_sample_top_p :: proc "c" (logits: [^]f64, n: i64, p: f64, temperature: f64, recent: [^]i64, recent_len: i64, penalty: f64, out_token: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	v, r, s := _sample_args("wotan_nn_gpt_sample_top_p", logits, n, recent, recent_len, out_token)
	if s != .Ok {return s}
	out_token^ = i64(nn.gpt_sample_top_p(v, p, temperature, r, penalty))
	return .Ok
}

// The model's parameters (all non-zero: also frozen ones) in the order of
// the optimizer state; borrowed tensors in a list
@(export, link_name = "wotan_nn_gpt_parameters")
wotan_nn_gpt_parameters :: proc "c" (h: ^Nn_GPT, all: i32, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_gpt_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	ps := nn.gpt_model_parameters(h.model, all = all != 0)
	items := make([]^Tensor, len(ps))
	for p, i in ps {items[i] = _th(p)}
	delete(ps)
	out^ = new_clone(Tensor_List{items})
	return .Ok
}

// Registers every trainable parameter of the model with the optimizer
@(export, link_name = "wotan_nn_gpt_add_to_adam")
wotan_nn_gpt_add_to_adam :: proc "c" (h: ^Nn_GPT, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_gpt_add_to_adam", "h or opt is NULL")}
	nn.gpt_model_add_to_optimizer(h.model, &opt.value)
	return .Ok
}

// Registers every trainable parameter of the model with the optimizer
@(export, link_name = "wotan_nn_gpt_add_to_sgd")
wotan_nn_gpt_add_to_sgd :: proc "c" (h: ^Nn_GPT, opt: ^Nn_SGD) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_gpt_add_to_sgd", "h or opt is NULL")}
	ps := nn.gpt_model_parameters(h.model, context.temp_allocator)
	for p in ps {nn.sgd_add_param(&opt.value, p)}
	return .Ok
}

// Freezes (no gradient) every parameter, or unfreezes them with frozen 0
@(export, link_name = "wotan_nn_gpt_set_frozen_all")
wotan_nn_gpt_set_frozen_all :: proc "c" (h: ^Nn_GPT, frozen: i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, "wotan_nn_gpt_set_frozen_all", "h is NULL")}
	if frozen != 0 {nn.gpt_freeze_all(h.model)} else {nn.gpt_unfreeze_all(h.model)}
	return .Ok
}

// Freezes the blocks start ..< end, or unfreezes them with frozen 0
@(export, link_name = "wotan_nn_gpt_set_frozen_blocks")
wotan_nn_gpt_set_frozen_blocks :: proc "c" (h: ^Nn_GPT, start, end: i64, frozen: i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_gpt_set_frozen_blocks"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if start < 0 || end < start || end > i64(len(h.model.blocks)) {return _fail_in(.Invalid_Argument, fn, "the blocks are out of range")}
	if frozen != 0 {
		nn.gpt_freeze_blocks(h.model, int(start), int(end))
	} else {
		ps := make([dynamic]^wt.Tensor, context.temp_allocator)
		for &block in h.model.blocks[start:end] {nn.gpt_block_parameters(&block, &ps, all = true)}
		for p in ps {nn.tensor_set_requires_grad(p, true)}
	}
	return .Ok
}

// Replaces the output projection by a new random one for new_vocab_size
// tokens (fine-tuning on another vocabulary; a tied head gets its own
// weights, the token embedding keeps the old vocabulary). The old head's
// tensors are freed: take the parameter list again and register the model
// with a new optimizer.
@(export, link_name = "wotan_nn_gpt_replace_output_head")
wotan_nn_gpt_replace_output_head :: proc "c" (h: ^Nn_GPT, new_vocab_size: i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_gpt_replace_output_head"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if new_vocab_size < 1 || !_fits(new_vocab_size, i64(h.model.d_model)) {return _fail_in(.Invalid_Argument, fn, "new_vocab_size must be at least 1 and new_vocab_size * d_model at most 2^28")}
	nn.gpt_replace_output_head(h.model, int(new_vocab_size), context.allocator)
	return .Ok
}

// Saves the model (configuration, weights and frozen flags) to a file;
// out_ok is 0 when it cannot be written
@(export, link_name = "wotan_nn_gpt_save")
wotan_nn_gpt_save :: proc "c" (h: ^Nn_GPT, path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_gpt_save"
	if h == nil || path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, fn, "h, path or out_ok is NULL")}
	out_ok^ = 1 if nn.save_gpt_model(h.model, string(path)) else 0
	return .Ok
}

// Loads a model saved by wotan_nn_gpt_save (or the library's save_gpt_model);
// use_flash applies to files of older versions that do not store it. Fails
// for a missing, foreign or truncated file.
@(export, link_name = "wotan_nn_gpt_load")
wotan_nn_gpt_load :: proc "c" (path: cstring, use_flash: i32, out: ^^Nn_GPT) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_gpt_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if path == nil {return _fail_in(.Invalid_Argument, fn, "path is NULL")}
	m, ok := nn.load_gpt_model(string(path), use_flash != 0)
	if !ok {return _fail_in(.Failed, fn, "the file is missing, not a GPT model or truncated")}
	out^ = new_clone(Nn_GPT{m})
	return .Ok
}

// ---------------------------------------------------------------------------
// GPT-2 tokenizer (byte-level BPE)
// ---------------------------------------------------------------------------

// A byte-level BPE tokenizer as GPT-2's (Hugging Face's GPT2Tokenizer): text
// to token ids and back. Free it with wotan_nn_bpe_free.
Nn_BPE :: struct {
	value: tk.BPETokenizer,
}

// The largest token id a loaded vocabulary may have
@(private = "file")
BPE_MAX_ID :: 1 << 24

// Loads a tokenizer from Hugging Face's vocab.json and merges.txt (GPT-2's,
// or those of wotan_nn_bpe_save). max_len (at least 1) is the length of the
// rows of wotan_nn_bpe_tokenize_batch without pad_to_longest, and where
// longer texts are cut. Fails for a missing or invalid file, or ids above
// 2^24.
@(export, link_name = "wotan_nn_bpe_load")
wotan_nn_bpe_load :: proc "c" (vocab_path, merges_path: cstring, max_len: i64, out: ^^Nn_BPE) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bpe_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if vocab_path == nil || merges_path == nil {return _fail_in(.Invalid_Argument, fn, "a path is NULL")}
	if max_len < 1 || max_len > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "max_len must be in 1 ..= 2^28")}
	// the library sizes its id table by the largest id: refuse absurd ids
	// before it allocates (a failed allocation would end the process)
	if data, err := os.read_entire_file(string(vocab_path), context.temp_allocator); err == nil {
		vocab: map[string]int
		if json.unmarshal(data, &vocab, allocator = context.temp_allocator) == nil {
			for _, id in vocab {
				if id > BPE_MAX_ID {return _fail_in(.Failed, fn, "the vocabulary has an id above 2^24")}
			}
		}
	}
	tok, ok := tk.bpe_tokenizer_new(string(vocab_path), string(merges_path), int(max_len))
	if !ok {return _fail_in(.Failed, fn, "the vocabulary or merges file is missing or invalid")}
	out^ = new_clone(Nn_BPE{tok})
	return .Ok
}

// Learns a tokenizer from texts as Hugging Face's ByteLevelBPETokenizer: the
// vocabulary starts with the special tokens (ids 0, 1, ...; never split, and
// cut out of the texts before counting; e.g. "<|endoftext|>") and the 256
// byte symbols, then merges the most frequent pair of adjacent symbols until
// it has vocab_size tokens or no pair occurs min_frequency times (at least
// once). max_len as in wotan_nn_bpe_load.
@(export, link_name = "wotan_nn_bpe_train")
wotan_nn_bpe_train :: proc "c" (texts: [^]cstring, texts_len: i64, vocab_size: i64, special_tokens: [^]cstring, special_tokens_len: i64, min_frequency: i64, max_len: i64, out: ^^Nn_BPE) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bpe_train"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	ts, ok := _strings(texts, texts_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "texts is NULL or its length is negative")}
	sp, sok := _strings(special_tokens, special_tokens_len)
	if !sok {return _fail_in(.Invalid_Argument, fn, "special_tokens is NULL or its length is negative")}
	for s in sp {if s == "" {return _fail_in(.Invalid_Argument, fn, "a special token is empty")}}
	if vocab_size < 1 || vocab_size > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "vocab_size must be in 1 ..= 2^28")}
	if max_len < 1 || max_len > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "max_len must be in 1 ..= 2^28")}
	tok := tk.bpe_train(ts, int(vocab_size), sp, int(max(min_frequency, 0)), int(max_len))
	out^ = new_clone(Nn_BPE{tok})
	return .Ok
}

// Frees the tokenizer (NULL is ignored)
@(export, link_name = "wotan_nn_bpe_free")
wotan_nn_bpe_free :: proc "c" (tok: ^Nn_BPE) {
	if tok == nil {return}
	context = _context()
	tk.bpe_tokenizer_free(&tok.value)
	free(tok)
}

// Writes vocab.json and merges.txt as Hugging Face does (wotan_nn_bpe_load
// and GPT2Tokenizer read them); out_ok is 0 when a file cannot be written
@(export, link_name = "wotan_nn_bpe_save")
wotan_nn_bpe_save :: proc "c" (tok: ^Nn_BPE, vocab_path, merges_path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if tok == nil || vocab_path == nil || merges_path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bpe_save", "tok, a path or out_ok is NULL")}
	out_ok^ = 1 if tk.bpe_save(&tok.value, string(vocab_path), string(merges_path)) else 0
	return .Ok
}

// The vocabulary size (largest id + 1; the vocab_size of a GPT model that
// reads these ids), max_len, and the ids of padding and of the unknown token
// (GPT-2: <|endoftext|>); any out pointer may be NULL
@(export, link_name = "wotan_nn_bpe_info")
wotan_nn_bpe_info :: proc "c" (tok: ^Nn_BPE, out_vocab_size, out_max_len, out_pad_id, out_unk_id: ^i64) -> Status {
	context = _context()
	_clear_error()
	if tok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bpe_info", "tok is NULL")}
	v := &tok.value
	vals := [4]int{len(v.ids_to_tokens), v.max_len, v.pad_id, v.unk_id}
	outs := [4]^i64{out_vocab_size, out_max_len, out_pad_id, out_unk_id}
	for o, i in outs {if o != nil {o^ = i64(vals[i])}}
	return .Ok
}

// The token ids of a UTF-8 text (no special tokens added, nothing cut or
// padded); special tokens in the text (such as <|endoftext|>) become their
// ids. Free the array with wotan_array_i64_free.
@(export, link_name = "wotan_nn_bpe_encode")
wotan_nn_bpe_encode :: proc "c" (tok: ^Nn_BPE, text: cstring, out: ^^Array_I64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bpe_encode"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if tok == nil || text == nil {return _fail_in(.Invalid_Argument, fn, "tok or text is NULL")}
	ids := tk.bpe_encode(&tok.value, string(text), context.temp_allocator)
	data := make([]i64, len(ids))
	for id, i in ids {data[i] = i64(id)}
	out^ = new_clone(Array_I64{data})
	return .Ok
}

// The text of token ids (ids outside the vocabulary are skipped), copied
// with a terminating NUL into out_buf (cut to buf_len - 1 bytes); out_len is
// its full length in bytes, so a caller can size the buffer and call again.
// The text may end inside a UTF-8 character when the ids do.
@(export, link_name = "wotan_nn_bpe_decode")
wotan_nn_bpe_decode :: proc "c" (tok: ^Nn_BPE, ids: [^]i64, ids_len: i64, out_buf: [^]byte, buf_len: i64, out_len: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bpe_decode"
	if tok == nil || out_len == nil {return _fail_in(.Invalid_Argument, fn, "tok or out_len is NULL")}
	out_len^ = 0
	v, ok := _slice(ids, ids_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "ids is NULL or its length is negative")}
	if buf_len < 0 || (out_buf == nil && buf_len > 0) {return _fail_in(.Invalid_Argument, fn, "out_buf is NULL or buf_len is negative")}
	text := tk.bpe_decode(&tok.value, transmute([]int)v, context.temp_allocator)
	out_len^ = _copy_string(text, out_buf, buf_len)
	return .Ok
}

// The id of a token of the vocabulary (as GPT-2 writes it: a leading space
// is "Ġ"), or -1 in out_id when it has none
@(export, link_name = "wotan_nn_bpe_token_to_id")
wotan_nn_bpe_token_to_id :: proc "c" (tok: ^Nn_BPE, token: cstring, out_id: ^i64) -> Status {
	context = _context()
	_clear_error()
	if tok == nil || token == nil || out_id == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bpe_token_to_id", "tok, token or out_id is NULL")}
	id, found := tok.value.vocab[string(token)]
	out_id^ = i64(id) if found else -1
	return .Ok
}

// The token of an id as the vocabulary writes it (a leading space is "Ġ"),
// copied as wotan_nn_bpe_decode copies text; fails for an id outside
// 0 ..< vocab_size
@(export, link_name = "wotan_nn_bpe_id_to_token")
wotan_nn_bpe_id_to_token :: proc "c" (tok: ^Nn_BPE, id: i64, out_buf: [^]byte, buf_len: i64, out_len: ^i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_bpe_id_to_token"
	if tok == nil || out_len == nil {return _fail_in(.Invalid_Argument, fn, "tok or out_len is NULL")}
	out_len^ = 0
	if buf_len < 0 || (out_buf == nil && buf_len > 0) {return _fail_in(.Invalid_Argument, fn, "out_buf is NULL or buf_len is negative")}
	if id < 0 || id >= i64(len(tok.value.ids_to_tokens)) {return _fail_in(.Invalid_Argument, fn, "id is outside 0 ..< vocab_size")}
	out_len^ = _copy_string(tok.value.ids_to_tokens[id], out_buf, buf_len)
	return .Ok
}

// Texts as a batch: token ids [n, L] (a tensor for wotan_nn_gpt_forward) and
// the attention mask [n, L] (1 at tokens, 0 at padding). Each text is
// encoded, cut to max_len and padded with the padding id; L is the longest
// text's length with pad_to_longest non-zero, else max_len.
// add_special_tokens non-zero adds [CLS] and [SEP] where the vocabulary has
// them (GPT-2's has none). Free both with wotan_tensor_free.
@(export, link_name = "wotan_nn_bpe_tokenize_batch")
wotan_nn_bpe_tokenize_batch :: proc "c" (tok: ^Nn_BPE, texts: [^]cstring, texts_len: i64, add_special_tokens, pad_to_longest: i32, out_ids: ^^Tensor, out_mask: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bpe_tokenize_batch"
	if out_ids == nil || out_mask == nil {return _fail_in(.Invalid_Argument, fn, "out_ids or out_mask is NULL")}
	out_ids^, out_mask^ = nil, nil
	if tok == nil {return _fail_in(.Invalid_Argument, fn, "tok is NULL")}
	ts, ok := _strings(texts, texts_len)
	if !ok || len(ts) == 0 {return _fail_in(.Invalid_Argument, fn, "texts is NULL or empty")}
	if !_fits(i64(len(ts)), i64(tok.value.max_len)) {return _fail_in(.Invalid_Argument, fn, "the batch exceeds 2^28 values (texts * max_len)")}
	ids, mask := tk.bpe_tokenize_batch_to_tensors(&tok.value, ts, context.allocator, add_special_tokens != 0, pad_to_longest != 0)
	out_ids^, out_mask^ = _th(ids), _th(mask)
	return .Ok
}

// ---------------------------------------------------------------------------
// BERT
// ---------------------------------------------------------------------------

// A bidirectional Transformer encoder (BERT): token, position and segment
// embeddings with a LayerNorm, post-norm encoder blocks, and two heads: masked
// language modelling (MLM, logits over the vocabulary at every position) and
// a classifier on the pooled [CLS] position (next sentence prediction, or any
// classes after wotan_nn_bert_replace_nsp_head). Free it with
// wotan_nn_bert_free.
Nn_BERT :: struct {
	model: ^nn.BERTModel,
}

// A new BERT model with random weights. Every size must be at least 1 and
// d_model a multiple of num_heads; dropout (on the attention and
// feed-forward outputs in training) in [0, 1); use_flash non-zero:
// FlashAttention where no padding is masked.
@(export, link_name = "wotan_nn_bert_new")
wotan_nn_bert_new :: proc "c" (vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len: i64, use_flash: i32, dropout: f64, out: ^^Nn_BERT) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bert_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if vocab_size < 1 || d_model < 1 || num_heads < 1 || d_ff < 1 || num_layers < 1 || max_seq_len < 1 {
		return _fail_in(.Invalid_Argument, fn, "every size must be at least 1")
	}
	if d_model % num_heads != 0 {return _fail_in(.Invalid_Argument, fn, "d_model must be a multiple of num_heads")}
	if !(dropout >= 0 && dropout < 1) {return _fail_in(.Invalid_Argument, fn, "dropout must be in [0, 1)")}
	if !_fits(vocab_size, d_model) || !_fits(max_seq_len, d_model) || !_fits(d_model, d_model) || !_fits(d_model, d_ff) || !_fits(num_layers, 4 * d_model * d_model + 2 * d_model * d_ff) {
		return _fail_in(.Invalid_Argument, fn, "the model exceeds 2^28 values per weight matrix or block")
	}
	m := new(nn.BERTModel)
	m^ = nn.bert_model_new(int(vocab_size), int(d_model), int(num_heads), int(d_ff), int(num_layers), int(max_seq_len), use_flash = use_flash != 0, dropout = dropout)
	out^ = new_clone(Nn_BERT{m})
	return .Ok
}

// Frees the model and its parameters (NULL is ignored)
@(export, link_name = "wotan_nn_bert_free")
wotan_nn_bert_free :: proc "c" (h: ^Nn_BERT) {
	if h == nil {return}
	context = _context()
	nn.bert_model_free(h.model)
	free(h.model)
	free(h)
}

// The model's sizes (vocab_size: the MLM head's; num_classes: the
// classifier's); any out pointer may be NULL
@(export, link_name = "wotan_nn_bert_config")
wotan_nn_bert_config :: proc "c" (h: ^Nn_BERT, out_vocab_size, out_d_model, out_num_heads, out_d_ff, out_num_layers, out_max_seq_len, out_num_classes: ^i64) -> Status {
	context = _context()
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bert_config", "h is NULL")}
	m := h.model
	vals := [7]int{m.vocab_size, m.d_model, m.num_heads, m.d_ff, m.num_layers, m.max_seq_len, m.nsp_head.out_features}
	outs := [7]^i64{out_vocab_size, out_d_model, out_num_heads, out_d_ff, out_num_layers, out_max_seq_len, out_num_classes}
	for o, i in outs {if o != nil {o^ = i64(vals[i])}}
	return .Ok
}

// Runs the model on token ids [batch, seq] (integers in 0 ..< the vocab_size
// the model was made with; id 0 is padding, which attention skips) and
// segment ids of the same shape (0: first sentence, 1: second), as
// wotan_nn_wordpiece_tokenize_batch makes them. out_mlm gets the MLM logits
// [batch, seq, vocab_size]; NULL skips the MLM head (classification). out_nsp
// gets the classifier's logits [batch, num_classes]. Both are nodes of one
// graph: free them together, e.g. wotan_tensor_free_graph of a loss and the
// other logits in one call. training non-zero applies dropout.
@(export, link_name = "wotan_nn_bert_forward")
wotan_nn_bert_forward :: proc "c" (h: ^Nn_BERT, ids, segment_ids: ^Tensor, training: i32, out_mlm, out_nsp: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_bert_forward"
	if out_mlm != nil {out_mlm^ = nil}
	if s := _begin(fn, out_nsp, ids, segment_ids); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	m := h.model
	x, sg := _tt(ids), _tt(segment_ids)
	widest := max(m.d_ff, m.d_model, m.mlm_head.out_features if out_mlm != nil else 1)
	if msg := _ids_bad(x, m.token_emb.num_embeddings, m.max_seq_len, widest, m.num_heads, 0); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if sg.shape != x.shape || len(sg.data.data) != len(x.data.data) {return _fail_in(.Invalid_Argument, fn, "segment_ids must have the shape of ids")}
	if msg := _ids_bad(sg, 2, m.max_seq_len, widest, m.num_heads, 0, "segment id"); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if !_fits(i64(x.shape[0]), i64(m.nsp_head.out_features)) {return _fail_in(.Invalid_Argument, fn, "the batch exceeds 2^28 values per tensor")}
	mlm, nsp := nn.bert_model_forward(m, x, sg, training != 0, skip_mlm = out_mlm == nil)
	if out_mlm != nil {out_mlm^ = _th(mlm)}
	out_nsp^ = _th(nsp)
	return .Ok
}

// The model's parameters (all non-zero: also frozen ones) in the order of
// the optimizer state; borrowed tensors in a list
@(export, link_name = "wotan_nn_bert_parameters")
wotan_nn_bert_parameters :: proc "c" (h: ^Nn_BERT, all: i32, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_bert_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	ps := nn.bert_model_parameters(h.model, all = all != 0)
	items := make([]^Tensor, len(ps))
	for p, i in ps {items[i] = _th(p)}
	delete(ps)
	out^ = new_clone(Tensor_List{items})
	return .Ok
}

// Registers every trainable parameter of the model with the optimizer
@(export, link_name = "wotan_nn_bert_add_to_adam")
wotan_nn_bert_add_to_adam :: proc "c" (h: ^Nn_BERT, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bert_add_to_adam", "h or opt is NULL")}
	nn.bert_model_add_to_optimizer(h.model, &opt.value)
	return .Ok
}

// Registers every trainable parameter of the model with the optimizer
@(export, link_name = "wotan_nn_bert_add_to_sgd")
wotan_nn_bert_add_to_sgd :: proc "c" (h: ^Nn_BERT, opt: ^Nn_SGD) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bert_add_to_sgd", "h or opt is NULL")}
	ps := nn.bert_model_parameters(h.model, context.temp_allocator)
	for p in ps {nn.sgd_add_param(&opt.value, p)}
	return .Ok
}

// Freezes (no gradient) every parameter, or unfreezes them with frozen 0
@(export, link_name = "wotan_nn_bert_set_frozen_all")
wotan_nn_bert_set_frozen_all :: proc "c" (h: ^Nn_BERT, frozen: i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bert_set_frozen_all", "h is NULL")}
	if frozen != 0 {nn.bert_freeze_all(h.model)} else {nn.bert_unfreeze_all(h.model)}
	return .Ok
}

// Freezes the encoder blocks start ..< end, or unfreezes them with frozen 0
@(export, link_name = "wotan_nn_bert_set_frozen_blocks")
wotan_nn_bert_set_frozen_blocks :: proc "c" (h: ^Nn_BERT, start, end: i64, frozen: i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bert_set_frozen_blocks"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if start < 0 || end < start || end > i64(len(h.model.encoder_blocks)) {return _fail_in(.Invalid_Argument, fn, "the blocks are out of range")}
	if frozen != 0 {
		nn.bert_freeze_blocks(h.model, int(start), int(end))
	} else {
		ps := make([dynamic]^wt.Tensor, context.temp_allocator)
		for &block in h.model.encoder_blocks[start:end] {nn.bert_block_parameters(&block, &ps, all = true)}
		for p in ps {nn.tensor_set_requires_grad(p, true)}
	}
	return .Ok
}

// The epsilon of every LayerNorm (positive; the model starts with 1e-5,
// Hugging Face's BERT checkpoints use 1e-12)
@(export, link_name = "wotan_nn_bert_set_layer_norm_eps")
wotan_nn_bert_set_layer_norm_eps :: proc "c" (h: ^Nn_BERT, eps: f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_bert_set_layer_norm_eps"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if !(eps > 0 && eps < 1) {return _fail_in(.Invalid_Argument, fn, "eps must be in (0, 1)")}
	nn.bert_set_layer_norm_eps(h.model, eps)
	return .Ok
}

// Replaces the classifier on the pooled [CLS] position by a new random one
// for num_classes classes (fine-tuning for classification), or the MLM head
// by one for new_vocab_size tokens (with mlm non-zero; the token embedding
// keeps the old vocabulary). The old head's tensors are freed: take the
// parameter list again and register the model with a new optimizer.
@(export, link_name = "wotan_nn_bert_replace_head")
wotan_nn_bert_replace_head :: proc "c" (h: ^Nn_BERT, mlm: i32, size: i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_bert_replace_head"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if size < 1 || !_fits(size, i64(h.model.d_model)) {return _fail_in(.Invalid_Argument, fn, "size must be at least 1 and size * d_model at most 2^28")}
	if mlm != 0 {
		nn.bert_replace_mlm_head(h.model, int(size), context.allocator)
	} else {
		nn.bert_replace_nsp_head(h.model, int(size), context.allocator)
	}
	return .Ok
}

// Saves the model (configuration, weights, heads and frozen flags) to a
// file; out_ok is 0 when it cannot be written
@(export, link_name = "wotan_nn_bert_save")
wotan_nn_bert_save :: proc "c" (h: ^Nn_BERT, path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_bert_save", "h, path or out_ok is NULL")}
	out_ok^ = 1 if nn.save_bert_model(h.model, string(path)) else 0
	return .Ok
}

// Loads a model saved by wotan_nn_bert_save (or the library's
// save_bert_model, e.g. a converted Hugging Face checkpoint); use_flash
// applies to files of older versions that do not store it. Fails for a
// missing, foreign or truncated file.
@(export, link_name = "wotan_nn_bert_load")
wotan_nn_bert_load :: proc "c" (path: cstring, use_flash: i32, out: ^^Nn_BERT) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_bert_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if path == nil {return _fail_in(.Invalid_Argument, fn, "path is NULL")}
	m, ok := nn.load_bert_model(string(path), use_flash != 0)
	if !ok {return _fail_in(.Failed, fn, "the file is missing, not a BERT model or truncated")}
	out^ = new_clone(Nn_BERT{m})
	return .Ok
}

// ---------------------------------------------------------------------------
// WordPiece tokenizer (BERT)
// ---------------------------------------------------------------------------

// BERT's WordPiece tokenizer, as Hugging Face's BertTokenizer. Free it with
// wotan_nn_wordpiece_free.
Nn_WordPiece :: struct {
	value: tk.WordPieceTokenizer,
	size:  int, // largest id + 1 (the library also counts a final empty line)
}

// Loads a tokenizer from a vocab.txt (one token per line, the id is the line
// number), such as bert-base-uncased's. lowercase non-zero lowercases and
// strips accents (uncased models), 0 keeps them (cased models). max_len (at
// least 3: [CLS] a [SEP] b [SEP]) is the length of the rows of
// wotan_nn_wordpiece_tokenize_batch without pad_to_longest, and where longer
// inputs are cut. Fails for a missing file.
@(export, link_name = "wotan_nn_wordpiece_load")
wotan_nn_wordpiece_load :: proc "c" (vocab_path: cstring, max_len: i64, lowercase: i32, out: ^^Nn_WordPiece) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_wordpiece_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if vocab_path == nil {return _fail_in(.Invalid_Argument, fn, "vocab_path is NULL")}
	if max_len < 3 || max_len > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "max_len must be in 3 ..= 2^28")}
	tok, ok := tk.wordpiece_tokenizer_new(string(vocab_path), int(max_len), lowercase = lowercase != 0)
	if !ok {return _fail_in(.Failed, fn, "the vocabulary file cannot be read")}
	size := 0
	for _, id in tok.vocab {size = max(size, id + 1)}
	out^ = new_clone(Nn_WordPiece{tok, size})
	return .Ok
}

// Frees the tokenizer (NULL is ignored)
@(export, link_name = "wotan_nn_wordpiece_free")
wotan_nn_wordpiece_free :: proc "c" (tok: ^Nn_WordPiece) {
	if tok == nil {return}
	context = _context()
	tk.wordpiece_tokenizer_free(&tok.value)
	free(tok)
}

// The vocabulary size (largest id + 1: the vocab_size of a BERT model that
// reads these ids), max_len and the ids of [PAD], [UNK], [CLS] and [SEP] (0
// where the vocabulary lacks them); any out pointer may be NULL
@(export, link_name = "wotan_nn_wordpiece_info")
wotan_nn_wordpiece_info :: proc "c" (tok: ^Nn_WordPiece, out_vocab_size, out_max_len, out_pad_id, out_unk_id, out_cls_id, out_sep_id: ^i64) -> Status {
	context = _context()
	_clear_error()
	if tok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_wordpiece_info", "tok is NULL")}
	v := &tok.value
	vals := [6]int{tok.size, v.max_len, v.pad_id, v.unk_id, v.cls_id, v.sep_id}
	outs := [6]^i64{out_vocab_size, out_max_len, out_pad_id, out_unk_id, out_cls_id, out_sep_id}
	for o, i in outs {if o != nil {o^ = i64(vals[i])}}
	return .Ok
}

// The token ids of a UTF-8 text (no [CLS] / [SEP] added, nothing cut or
// padded); special tokens in the text become their ids, words that cannot
// be matched [UNK]. Free the array with wotan_array_i64_free.
@(export, link_name = "wotan_nn_wordpiece_encode")
wotan_nn_wordpiece_encode :: proc "c" (tok: ^Nn_WordPiece, text: cstring, out: ^^Array_I64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_wordpiece_encode"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if tok == nil || text == nil {return _fail_in(.Invalid_Argument, fn, "tok or text is NULL")}
	ids := tk.wordpiece_encode(&tok.value, string(text), context.temp_allocator)
	data := make([]i64, len(ids))
	for id, i in ids {data[i] = i64(id)}
	out^ = new_clone(Array_I64{data})
	return .Ok
}

// The text of token ids as Hugging Face's decode (tokens joined by spaces,
// ## continuations attached; skip_special_tokens non-zero leaves out [CLS],
// [SEP], [PAD], ...), copied as wotan_nn_bpe_decode copies text
@(export, link_name = "wotan_nn_wordpiece_decode")
wotan_nn_wordpiece_decode :: proc "c" (tok: ^Nn_WordPiece, ids: [^]i64, ids_len: i64, skip_special_tokens: i32, out_buf: [^]byte, buf_len: i64, out_len: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_wordpiece_decode"
	if tok == nil || out_len == nil {return _fail_in(.Invalid_Argument, fn, "tok or out_len is NULL")}
	out_len^ = 0
	v, ok := _slice(ids, ids_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "ids is NULL or its length is negative")}
	if buf_len < 0 || (out_buf == nil && buf_len > 0) {return _fail_in(.Invalid_Argument, fn, "out_buf is NULL or buf_len is negative")}
	text := tk.wordpiece_decode(&tok.value, transmute([]int)v, context.temp_allocator, skip_special_tokens != 0)
	out_len^ = _copy_string(text, out_buf, buf_len)
	return .Ok
}

// The id of a token of the vocabulary (continuations as "##ing"), or -1 in
// out_id when it has none
@(export, link_name = "wotan_nn_wordpiece_token_to_id")
wotan_nn_wordpiece_token_to_id :: proc "c" (tok: ^Nn_WordPiece, token: cstring, out_id: ^i64) -> Status {
	context = _context()
	_clear_error()
	if tok == nil || token == nil || out_id == nil {return _fail_in(.Invalid_Argument, "wotan_nn_wordpiece_token_to_id", "tok, token or out_id is NULL")}
	id, found := tok.value.vocab[string(token)]
	out_id^ = i64(id) if found else -1
	return .Ok
}

// The token of an id, copied as wotan_nn_bpe_decode copies text ("" for an
// empty line of the vocabulary); fails for an id outside 0 ..< vocab_size
@(export, link_name = "wotan_nn_wordpiece_id_to_token")
wotan_nn_wordpiece_id_to_token :: proc "c" (tok: ^Nn_WordPiece, id: i64, out_buf: [^]byte, buf_len: i64, out_len: ^i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_wordpiece_id_to_token"
	if tok == nil || out_len == nil {return _fail_in(.Invalid_Argument, fn, "tok or out_len is NULL")}
	out_len^ = 0
	if buf_len < 0 || (out_buf == nil && buf_len > 0) {return _fail_in(.Invalid_Argument, fn, "out_buf is NULL or buf_len is negative")}
	if id < 0 || id >= i64(tok.size) {return _fail_in(.Invalid_Argument, fn, "id is outside 0 ..< vocab_size")}
	out_len^ = _copy_string(tok.value.ids_to_tokens[id], out_buf, buf_len)
	return .Ok
}

// Texts (or sentence pairs texts[i], pairs[i]; pairs NULL: single texts) as
// a batch for wotan_nn_bert_forward: token ids, segment ids and the
// attention mask, each [n, L]. Each row is [CLS] text [SEP] or [CLS] a [SEP]
// b [SEP] (segment 1 for b [SEP]), cut to max_len (a pair: the longer text
// first) and padded with [PAD]; L is the longest row with pad_to_longest
// non-zero, else max_len. Free the three with wotan_tensor_free.
@(export, link_name = "wotan_nn_wordpiece_tokenize_batch")
wotan_nn_wordpiece_tokenize_batch :: proc "c" (tok: ^Nn_WordPiece, texts: [^]cstring, pairs: [^]cstring, n: i64, pad_to_longest: i32, out_ids, out_segment_ids, out_mask: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_wordpiece_tokenize_batch"
	if out_ids == nil || out_segment_ids == nil || out_mask == nil {return _fail_in(.Invalid_Argument, fn, "an out pointer is NULL")}
	out_ids^, out_segment_ids^, out_mask^ = nil, nil, nil
	if tok == nil {return _fail_in(.Invalid_Argument, fn, "tok is NULL")}
	ts, ok := _strings(texts, n)
	if !ok || len(ts) == 0 {return _fail_in(.Invalid_Argument, fn, "texts is NULL or empty")}
	ps: []string
	if pairs != nil {ps, _ = _strings(pairs, n)}
	if !_fits(i64(len(ts)), i64(tok.value.max_len)) {return _fail_in(.Invalid_Argument, fn, "the batch exceeds 2^28 values (texts * max_len)")}
	ids, segs, mask := tk.tokenize_batch_to_tensors(&tok.value, ts, context.allocator, ps, pad_to_longest != 0)
	out_ids^, out_segment_ids^, out_mask^ = _th(ids), _th(segs), _th(mask)
	return .Ok
}

// ---------------------------------------------------------------------------
// VAE, GAN and MLP
// ---------------------------------------------------------------------------

// A variational autoencoder: an encoder x → (mu, log_var) (a hidden ReLU
// layer; both outputs clamped to [-5, 5]) and a decoder z → x (two hidden
// ReLU layers, tanh output in [-1, 1]). Free it with wotan_nn_vae_free.
Nn_VAE :: struct {
	enc: nn.VAEEncoder,
	dec: nn.VAEDecoder,
}

// A GAN generator: noise → data (two hidden ReLU layers, tanh output in
// [-1, 1]). Free it with wotan_nn_generator_free.
Nn_Generator :: struct {
	value: nn.Generator,
}

// A GAN discriminator: data → the probability that it is real (two hidden
// ReLU layers, sigmoid output), or the raw score of a WGAN critic. Free it
// with wotan_nn_discriminator_free.
Nn_Discriminator :: struct {
	value: nn.Discriminator,
}

// A multilayer perceptron: dense layers with one activation between them
// and none after the last. Free it with wotan_nn_mlp_free.
Nn_MLP :: struct {
	value: nn.MLP,
}

// Why x [rows, in] does not fit the first of the layers, or ""; widest: the
// largest layer width
@(private = "file")
_dense_bad :: proc(x: ^Tensor, first: ^nn.LinearLayer, widest: int) -> string {
	if !_inner_ok(x, _th(first.weights)) {return fmt.tprintf("the input does not match the in_features (%d) of the first layer", first.in_features)}
	if !_fits(i64(x.value.data.rows), i64(widest)) {return "the batch exceeds 2^28 values per tensor"}
	return ""
}

// The weights and biases of layers as a list (borrowed tensors)
@(private = "file")
_linear_list :: proc(layers: ..^nn.LinearLayer) -> ^Tensor_List {
	items := make([]^Tensor, 2 * len(layers))
	for l, i in layers {
		items[2 * i] = _th(l.weights)
		items[2 * i + 1] = _th(l.bias)
	}
	return new_clone(Tensor_List{items})
}

// whether each layer has weights and a bias that fit and takes the previous
// one's outputs (layers of a loaded file)
@(private = "file")
_chain_ok :: proc(layers: ..^nn.LinearLayer) -> bool {
	for l, i in layers {
		if l.weights == nil || l.bias == nil || len(l.bias.data.data) != l.out_features {return false}
		if i > 0 && l.in_features != layers[i - 1].out_features {return false}
	}
	return true
}

@(private = "file")
_sizes_ok :: proc(sizes: ..i64) -> bool {
	for s in sizes {if s < 1 {return false}}
	for i in 0 ..< len(sizes) - 1 {if !_fits(sizes[i], sizes[i + 1]) {return false}}
	return true
}

// A new VAE with random weights for input_dim values per row, hidden_dim
// hidden units and latent_dim latent variables (all at least 1)
@(export, link_name = "wotan_nn_vae_new")
wotan_nn_vae_new :: proc "c" (input_dim, hidden_dim, latent_dim: i64, out: ^^Nn_VAE) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_vae_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if !_sizes_ok(input_dim, hidden_dim, latent_dim) || !_fits(hidden_dim, hidden_dim) || !_fits(hidden_dim, input_dim) {
		return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and each weight matrix at most 2^28 values")
	}
	out^ = new_clone(Nn_VAE{nn.vae_encoder_new(int(input_dim), int(hidden_dim), int(latent_dim)), nn.vae_decoder_new(int(latent_dim), int(hidden_dim), int(input_dim))})
	return .Ok
}

// Frees the VAE and its parameters (NULL is ignored)
@(export, link_name = "wotan_nn_vae_free")
wotan_nn_vae_free :: proc "c" (h: ^Nn_VAE) {
	if h == nil {return}
	context = _context()
	nn.vae_encoder_free(&h.enc)
	nn.vae_decoder_free(&h.dec)
	free(h)
}

// Encodes x [rows, input_dim]: the mean and log-variance of the latent
// distribution, each [rows, latent_dim], nodes of one graph (free them
// together, e.g. with the loss built from them)
@(export, link_name = "wotan_nn_vae_encode")
wotan_nn_vae_encode :: proc "c" (h: ^Nn_VAE, x: ^Tensor, out_mu, out_log_var: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_vae_encode"
	if out_log_var != nil {out_log_var^ = nil}
	if s := _begin(fn, out_mu, x); s != .Ok {return s}
	if out_log_var == nil {return _fail_in(.Invalid_Argument, fn, "out_log_var is NULL")}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if msg := _dense_bad(x, &h.enc.fc1, max(h.enc.fc1.out_features, h.enc.fc_mu.out_features)); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	mu, lv := nn.vae_encoder_forward(&h.enc, _tt(x))
	out_mu^, out_log_var^ = _th(mu), _th(lv)
	return .Ok
}

// Draws z = mu + exp(log_var / 2) · ε with ε ~ N(0, 1) (the
// reparameterization trick: gradients flow into mu and log_var), from the
// generator of wotan_set_seed; mu and log_var have the same rows and cols
@(export, link_name = "wotan_nn_vae_reparameterize")
wotan_nn_vae_reparameterize :: proc "c" (mu, log_var: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_vae_reparameterize"
	if s := _begin(fn, out, mu, log_var); s != .Ok {return s}
	if !_same(mu, log_var) {return _fail_in(.Invalid_Argument, fn, "mu and log_var must have the same rows and cols")}
	out^ = _th(nn.reparameterize(_tt(mu), _tt(log_var), context.allocator))
	return .Ok
}

// Decodes z [rows, latent_dim] to [rows, input_dim] (values in [-1, 1])
@(export, link_name = "wotan_nn_vae_decode")
wotan_nn_vae_decode :: proc "c" (h: ^Nn_VAE, z: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_vae_decode"
	if s := _begin(fn, out, z); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if msg := _dense_bad(z, &h.dec.fc1, max(h.dec.fc1.out_features, h.dec.fc3.out_features)); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _th(nn.vae_decoder_forward(&h.dec, _tt(z)))
	return .Ok
}

// The 12 parameters, encoder first (weights and bias of each layer); borrowed
// tensors in a list
@(export, link_name = "wotan_nn_vae_parameters")
wotan_nn_vae_parameters :: proc "c" (h: ^Nn_VAE, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_vae_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	out^ = _linear_list(&h.enc.fc1, &h.enc.fc_mu, &h.enc.fc_logvar, &h.dec.fc1, &h.dec.fc2, &h.dec.fc3)
	return .Ok
}

// Saves the encoder and the decoder to two files; out_ok is 0 when one
// cannot be written
@(export, link_name = "wotan_nn_vae_save")
wotan_nn_vae_save :: proc "c" (h: ^Nn_VAE, encoder_path, decoder_path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || encoder_path == nil || decoder_path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_vae_save", "h, a path or out_ok is NULL")}
	ok := nn.save_vae_encoder(&h.enc, string(encoder_path))
	ok = nn.save_vae_decoder(&h.dec, string(decoder_path)) && ok
	out_ok^ = 1 if ok else 0
	return .Ok
}

// Loads a VAE saved by wotan_nn_vae_save; fails for a missing, foreign or
// truncated file, or an encoder and decoder of different sizes
@(export, link_name = "wotan_nn_vae_load")
wotan_nn_vae_load :: proc "c" (encoder_path, decoder_path: cstring, out: ^^Nn_VAE) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_vae_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if encoder_path == nil || decoder_path == nil {return _fail_in(.Invalid_Argument, fn, "a path is NULL")}
	enc, eok := nn.load_vae_encoder(string(encoder_path))
	dec, dok := nn.load_vae_decoder(string(decoder_path))
	defer {
		if eok {free(enc)}
		if dok {free(dec)}
	}
	if !eok || !dok {
		if eok {nn.vae_encoder_free(enc)}
		if dok {nn.vae_decoder_free(dec)}
		return _fail_in(.Failed, fn, "a file is missing, not a VAE encoder / decoder or truncated")
	}
	e, d := enc, dec
	fits := _chain_ok(&e.fc1, &e.fc_mu) && _chain_ok(&e.fc1, &e.fc_logvar) && e.fc_logvar.out_features == e.fc_mu.out_features &&
		_chain_ok(&e.fc_mu, &d.fc1, &d.fc2, &d.fc3) && d.fc3.out_features == e.fc1.in_features
	if !fits {
		nn.vae_encoder_free(enc)
		nn.vae_decoder_free(dec)
		return _fail_in(.Failed, fn, "the encoder and decoder do not fit together")
	}
	out^ = new_clone(Nn_VAE{enc^, dec^})
	return .Ok
}

// A new generator with random weights (sizes at least 1)
@(export, link_name = "wotan_nn_generator_new")
wotan_nn_generator_new :: proc "c" (noise_dim, hidden_dim, data_dim: i64, out: ^^Nn_Generator) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_generator_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if !_sizes_ok(noise_dim, hidden_dim, hidden_dim, data_dim) {return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and each weight matrix at most 2^28 values")}
	out^ = new_clone(Nn_Generator{nn.generator_new(int(noise_dim), int(hidden_dim), int(data_dim))})
	return .Ok
}

// Frees the generator (NULL is ignored)
@(export, link_name = "wotan_nn_generator_free")
wotan_nn_generator_free :: proc "c" (h: ^Nn_Generator) {
	if h == nil {return}
	context = _context()
	nn.generator_free(&h.value)
	free(h)
}

// Data [rows, data_dim] (values in [-1, 1]) from noise [rows, noise_dim]
@(export, link_name = "wotan_nn_generator_forward")
wotan_nn_generator_forward :: proc "c" (h: ^Nn_Generator, noise: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_generator_forward"
	if s := _begin(fn, out, noise); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	g := &h.value
	if msg := _dense_bad(noise, &g.fc1, max(g.fc1.out_features, g.fc3.out_features)); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _th(nn.generator_forward(g, _tt(noise)))
	return .Ok
}

// The 6 parameters (weights and bias of each layer); borrowed tensors in a list
@(export, link_name = "wotan_nn_generator_parameters")
wotan_nn_generator_parameters :: proc "c" (h: ^Nn_Generator, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_generator_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	out^ = _linear_list(&h.value.fc1, &h.value.fc2, &h.value.fc3)
	return .Ok
}

// Saves the generator; out_ok is 0 when the file cannot be written
@(export, link_name = "wotan_nn_generator_save")
wotan_nn_generator_save :: proc "c" (h: ^Nn_Generator, path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_generator_save", "h, path or out_ok is NULL")}
	out_ok^ = 1 if nn.save_generator(&h.value, string(path)) else 0
	return .Ok
}

// Loads a generator saved by wotan_nn_generator_save; fails for a missing,
// foreign or truncated file
@(export, link_name = "wotan_nn_generator_load")
wotan_nn_generator_load :: proc "c" (path: cstring, out: ^^Nn_Generator) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_generator_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if path == nil {return _fail_in(.Invalid_Argument, fn, "path is NULL")}
	g, ok := nn.load_generator(string(path))
	if !ok {return _fail_in(.Failed, fn, "the file is missing, not a generator or truncated")}
	if !_chain_ok(&g.fc1, &g.fc2, &g.fc3) {
		nn.generator_free(g)
		free(g)
		return _fail_in(.Failed, fn, "the layers in the file do not fit together")
	}
	out^ = new_clone(Nn_Generator{g^})
	free(g)
	return .Ok
}

// A new discriminator with random weights (sizes at least 1)
@(export, link_name = "wotan_nn_discriminator_new")
wotan_nn_discriminator_new :: proc "c" (data_dim, hidden_dim: i64, out: ^^Nn_Discriminator) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_discriminator_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if !_sizes_ok(data_dim, hidden_dim, hidden_dim) {return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and each weight matrix at most 2^28 values")}
	out^ = new_clone(Nn_Discriminator{nn.discriminator_new(int(data_dim), int(hidden_dim))})
	return .Ok
}

// Frees the discriminator (NULL is ignored)
@(export, link_name = "wotan_nn_discriminator_free")
wotan_nn_discriminator_free :: proc "c" (h: ^Nn_Discriminator) {
	if h == nil {return}
	context = _context()
	nn.discriminator_free(&h.value)
	free(h)
}

// For data [rows, data_dim]: [rows, 1] probabilities that each row is real,
// or with sigmoid 0 the raw scores (a WGAN critic; logits for
// wotan_tensor_bce_loss)
@(export, link_name = "wotan_nn_discriminator_forward")
wotan_nn_discriminator_forward :: proc "c" (h: ^Nn_Discriminator, data: ^Tensor, sigmoid: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_discriminator_forward"
	if s := _begin(fn, out, data); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	d := &h.value
	if msg := _dense_bad(data, &d.fc1, d.fc1.out_features); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if sigmoid != 0 {
		out^ = _th(nn.discriminator_forward(d, _tt(data)))
	} else {
		// the library's raw-score forward does not record its intermediates
		rec := nn.forward_record_begin()
		y := nn.discriminator_forward_no_sigmoid(d, _tt(data))
		nn.forward_record_end(rec, y)
		out^ = _th(y)
	}
	return .Ok
}

// The 6 parameters (weights and bias of each layer); borrowed tensors in a list
@(export, link_name = "wotan_nn_discriminator_parameters")
wotan_nn_discriminator_parameters :: proc "c" (h: ^Nn_Discriminator, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_discriminator_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	out^ = _linear_list(&h.value.fc1, &h.value.fc2, &h.value.fc3)
	return .Ok
}

// Saves the discriminator; out_ok is 0 when the file cannot be written
@(export, link_name = "wotan_nn_discriminator_save")
wotan_nn_discriminator_save :: proc "c" (h: ^Nn_Discriminator, path: cstring, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_discriminator_save", "h, path or out_ok is NULL")}
	out_ok^ = 1 if nn.save_discriminator(&h.value, string(path)) else 0
	return .Ok
}

// Loads a discriminator saved by wotan_nn_discriminator_save; fails for a
// missing, foreign or truncated file
@(export, link_name = "wotan_nn_discriminator_load")
wotan_nn_discriminator_load :: proc "c" (path: cstring, out: ^^Nn_Discriminator) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_discriminator_load"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if path == nil {return _fail_in(.Invalid_Argument, fn, "path is NULL")}
	d, ok := nn.load_discriminator(string(path))
	if !ok {return _fail_in(.Failed, fn, "the file is missing, not a discriminator or truncated")}
	if !_chain_ok(&d.fc1, &d.fc2, &d.fc3) {
		nn.discriminator_free(d)
		free(d)
		return _fail_in(.Failed, fn, "the layers in the file do not fit together")
	}
	out^ = new_clone(Nn_Discriminator{d^})
	free(d)
	return .Ok
}

// A new MLP with random weights: dense layers sizes[0] → sizes[1] → ... →
// sizes[n - 1] (n at least 2, every size at least 1), the activation after
// each layer but the last
@(export, link_name = "wotan_nn_mlp_new")
wotan_nn_mlp_new :: proc "c" (sizes: [^]i64, sizes_len: i64, activation: Nn_Activation, out: ^^Nn_MLP) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_mlp_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	sz, ok := _slice(sizes, sizes_len)
	if !ok || len(sz) < 2 || len(sz) > 1024 {return _fail_in(.Invalid_Argument, fn, "sizes must hold 2 to 1024 sizes")}
	if !_sizes_ok(..sz) {return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and each weight matrix at most 2^28 values")}
	if activation < .None || activation > .Gelu_Tanh {return _fail_in(.Invalid_Argument, fn, "activation is not a wotan_nn_activation")}
	s := make([]int, len(sz), context.temp_allocator)
	for v, i in sz {s[i] = int(v)}
	out^ = new_clone(Nn_MLP{nn.mlp_new(s, nn.Activation(activation))})
	return .Ok
}

// Frees the MLP (NULL is ignored)
@(export, link_name = "wotan_nn_mlp_free")
wotan_nn_mlp_free :: proc "c" (h: ^Nn_MLP) {
	if h == nil {return}
	context = _context()
	nn.mlp_free(&h.value)
	free(h)
}

// Runs the MLP on x [rows, sizes[0]]: [rows, sizes[n - 1]]. With training
// non-zero, dropout with probability drop_prob (in [0, 1)) follows each
// hidden activation.
@(export, link_name = "wotan_nn_mlp_forward")
wotan_nn_mlp_forward :: proc "c" (h: ^Nn_MLP, x: ^Tensor, drop_prob: f64, training: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_mlp_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if !(drop_prob >= 0 && drop_prob < 1) {return _fail_in(.Invalid_Argument, fn, "drop_prob must be in [0, 1)")}
	widest := 1
	for l in h.value.layers {widest = max(widest, l.out_features)}
	if msg := _dense_bad(x, &h.value.layers[0], widest); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _th(nn.mlp_forward(&h.value, _tt(x), drop_prob, training != 0))
	return .Ok
}

// The weights and bias of each layer, in order; borrowed tensors in a list
@(export, link_name = "wotan_nn_mlp_parameters")
wotan_nn_mlp_parameters :: proc "c" (h: ^Nn_MLP, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_mlp_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	ls := make([]^nn.LinearLayer, len(h.value.layers), context.temp_allocator)
	for &l, i in h.value.layers {ls[i] = &l}
	out^ = _linear_list(..ls)
	return .Ok
}

// ---------------------------------------------------------------------------
// Time-series tokenizer (Chronos) and the token forecaster's training
// ---------------------------------------------------------------------------

// Chronos' tokenizer for time series: a series is divided by its scale (the
// mean |value| of its context) and each scaled value becomes the token of
// its bin among n_tokens - n_special - 1 bins whose centers are spaced evenly
// on [low, high]; missing values (NaN) become pad_id. A language model over
// these tokens (wotan_nn_gpt) forecasts by sampling the next tokens. Free it
// with wotan_nn_ts_tokenizer_free.
Nn_TS_Tokenizer :: struct {
	value: tk.TimeSeriesTokenizer,
}

// A new tokenizer. Chronos' values: n_tokens 4096, low -15, high 15,
// context_length 512, n_special 2, pad_id 0, eos_id 1, use_eos 0 for a
// decoder-only model (chronos-t5, an encoder-decoder, appends EOS). Needs at
// least 2 bins (n_tokens >= n_special + 3), low < high, context_length >= 1
// and the special ids in 0 ..< n_special.
@(export, link_name = "wotan_nn_ts_tokenizer_new")
wotan_nn_ts_tokenizer_new :: proc "c" (n_tokens: i64, low, high: f64, context_length: i64, use_eos: i32, n_special, pad_id, eos_id: i64, out: ^^Nn_TS_Tokenizer) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_ts_tokenizer_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if n_special < 0 || n_tokens - n_special - 1 < 2 || n_tokens > 1 << 24 {return _fail_in(.Invalid_Argument, fn, "needs n_special >= 0 and n_special + 3 <= n_tokens <= 2^24")}
	if !(high > low) || math.is_inf(low) || math.is_inf(high) {return _fail_in(.Invalid_Argument, fn, "needs finite low < high")}
	if context_length < 1 || context_length > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "context_length must be in 1 ..= 2^28")}
	if pad_id < 0 || pad_id >= max(n_special, 1) || eos_id < 0 || eos_id >= max(n_special, 1) {return _fail_in(.Invalid_Argument, fn, "pad_id and eos_id must be in 0 ..< n_special")}
	tok := tk.ts_tokenizer_new(int(n_tokens), low, high, int(context_length), use_eos != 0, int(n_special), int(pad_id), int(eos_id))
	out^ = new_clone(Nn_TS_Tokenizer{tok})
	return .Ok
}

// Frees the tokenizer (NULL is ignored)
@(export, link_name = "wotan_nn_ts_tokenizer_free")
wotan_nn_ts_tokenizer_free :: proc "c" (tok: ^Nn_TS_Tokenizer) {
	if tok == nil {return}
	context = _context()
	tk.ts_tokenizer_free(&tok.value)
	free(tok)
}

// The tokenizer's settings; any out pointer may be NULL
@(export, link_name = "wotan_nn_ts_tokenizer_info")
wotan_nn_ts_tokenizer_info :: proc "c" (tok: ^Nn_TS_Tokenizer, out_n_tokens, out_n_special, out_pad_id, out_eos_id, out_context_length: ^i64, out_low, out_high: ^f64) -> Status {
	context = _context()
	_clear_error()
	if tok == nil {return _fail_in(.Invalid_Argument, "wotan_nn_ts_tokenizer_info", "tok is NULL")}
	v := &tok.value
	vals := [5]int{v.n_tokens, v.n_special, v.pad_id, v.eos_id, v.context_length}
	outs := [5]^i64{out_n_tokens, out_n_special, out_pad_id, out_eos_id, out_context_length}
	for o, i in outs {if o != nil {o^ = i64(vals[i])}}
	if out_low != nil {out_low^ = v.low}
	if out_high != nil {out_high^ = v.high}
	return .Ok
}

// The scale of a context: the mean |value| of its non-missing values, 1 when
// that is not positive
@(export, link_name = "wotan_nn_ts_scale")
wotan_nn_ts_scale :: proc "c" (values: [^]f64, values_len: i64, out: ^f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_ts_scale"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	v, ok := _slice(values, values_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "values is NULL or its length is negative")}
	out^ = tk.ts_scale(v)
	return .Ok
}

@(private = "file")
_ids_out :: proc(ids, mask: []int, out_ids, out_mask: ^^Array_I64) {
	a := make([]i64, len(ids))
	b := make([]i64, len(mask))
	for v, i in ids {a[i] = i64(v)}
	for v, i in mask {b[i] = i64(v)}
	out_ids^ = new_clone(Array_I64{a})
	out_mask^ = new_clone(Array_I64{b})
}

// Tokens of values at the given scale and the attention mask (0 at missing
// values), with eos_id appended when the tokenizer uses EOS. Free both
// arrays with wotan_array_i64_free.
@(export, link_name = "wotan_nn_ts_encode")
wotan_nn_ts_encode :: proc "c" (tok: ^Nn_TS_Tokenizer, values: [^]f64, values_len: i64, scale: f64, out_ids, out_mask: ^^Array_I64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_ts_encode"
	if out_ids == nil || out_mask == nil {return _fail_in(.Invalid_Argument, fn, "out_ids or out_mask is NULL")}
	out_ids^, out_mask^ = nil, nil
	if tok == nil {return _fail_in(.Invalid_Argument, fn, "tok is NULL")}
	v, ok := _slice(values, values_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "values is NULL or its length is negative")}
	ids, mask := tk.ts_encode(&tok.value, v, scale, context.temp_allocator)
	_ids_out(ids, mask, out_ids, out_mask)
	return .Ok
}

// A context: its last context_length values, their scale (out_scale) and
// their tokens and mask as wotan_nn_ts_encode gives them
@(export, link_name = "wotan_nn_ts_encode_context")
wotan_nn_ts_encode_context :: proc "c" (tok: ^Nn_TS_Tokenizer, values: [^]f64, values_len: i64, out_ids, out_mask: ^^Array_I64, out_scale: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_ts_encode_context"
	if out_ids == nil || out_mask == nil || out_scale == nil {return _fail_in(.Invalid_Argument, fn, "an out pointer is NULL")}
	out_ids^, out_mask^ = nil, nil
	if tok == nil {return _fail_in(.Invalid_Argument, fn, "tok is NULL")}
	v, ok := _slice(values, values_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "values is NULL or its length is negative")}
	ids, mask, scale := tk.ts_encode_context(&tok.value, v, context.temp_allocator)
	_ids_out(ids, mask, out_ids, out_mask)
	out_scale^ = scale
	return .Ok
}

// Values of tokens at the given scale: their bin centers times the scale
// (special tokens and ids out of range: the nearest bin, as Chronos). Free
// the array with wotan_array_f64_free.
@(export, link_name = "wotan_nn_ts_decode")
wotan_nn_ts_decode :: proc "c" (tok: ^Nn_TS_Tokenizer, ids: [^]i64, ids_len: i64, scale: f64, out: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_ts_decode"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if tok == nil {return _fail_in(.Invalid_Argument, fn, "tok is NULL")}
	v, ok := _slice(ids, ids_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "ids is NULL or its length is negative")}
	out^ = new_clone(Array_F64{tk.ts_decode(&tok.value, transmute([]int)v, scale)})
	return .Ok
}

// Contexts of different lengths (series[i] of lens[i] values) as one batch:
// tokens and attention mask [n, L] (L: the longest context after cutting to
// context_length; shorter ones are left-padded with pad_id) for
// wotan_nn_gpt_forward, and each series' scale (out_scales, n values). Free
// the tensors with wotan_tensor_free and the scales with
// wotan_array_f64_free.
@(export, link_name = "wotan_nn_ts_encode_batch")
wotan_nn_ts_encode_batch :: proc "c" (tok: ^Nn_TS_Tokenizer, series: [^][^]f64, lens: [^]i64, n: i64, out_ids, out_mask: ^^Tensor, out_scales: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_ts_encode_batch"
	if out_ids == nil || out_mask == nil || out_scales == nil {return _fail_in(.Invalid_Argument, fn, "an out pointer is NULL")}
	out_ids^, out_mask^, out_scales^ = nil, nil, nil
	if tok == nil {return _fail_in(.Invalid_Argument, fn, "tok is NULL")}
	ss, ok := _slices(series, lens, n)
	if !ok || len(ss) == 0 {return _fail_in(.Invalid_Argument, fn, "series or lens is NULL, or n is not positive")}
	L := 0
	for s in ss {L = max(L, min(len(s), tok.value.context_length) + (1 if tok.value.use_eos else 0))}
	if L == 0 {return _fail_in(.Invalid_Argument, fn, "every series is empty")}
	if !_fits(n, i64(L)) {return _fail_in(.Invalid_Argument, fn, "the batch exceeds 2^28 values")}
	ids, mask, scales := tk.ts_encode_batch_to_tensors(&tok.value, ss)
	out_ids^, out_mask^ = _th(ids), _th(mask)
	out_scales^ = new_clone(Array_F64{scales})
	return .Ok
}

// The next-token cross-entropy of a token forecaster on a batch of windows
// (batch rows of context_length + prediction_length values, row-major, no
// NaN; each scaled by its context): a node of the graph, for
// wotan_tensor_backward. Call it inside a graph scope
// (wotan_tensor_scope_begin): the tokens live in the scope. training non-zero
// applies dropout.
@(export, link_name = "wotan_ml_finance_token_forecaster_loss")
wotan_ml_finance_token_forecaster_loss :: proc "c" (model: ^Ml_Finance_TokenForecaster, windows: [^]f64, windows_len: i64, batch: i64, training: i32, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_ml_finance_token_forecaster_loss"
	if s := _begin(fn, out); s != .Ok {return s}
	if model == nil {return _fail_in(.Invalid_Argument, fn, "model is NULL")}
	w, ok := _slice(windows, windows_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "windows is NULL or its length is negative")}
	c := model.value.config
	T := i64(c.context_length + c.prediction_length)
	if batch < 1 || i64(len(w)) != batch * T {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("windows must hold batch >= 1 rows of %d values", T))}
	for v in w {if math.is_nan(v) {return _fail_in(.Invalid_Argument, fn, "missing values (NaN) are not supported")}}
	if !_fits(batch, T, i64(max(c.n_tokens, c.d_ff, c.d_model))) || !_fits(batch, i64(c.num_heads), T, T) {return _fail_in(.Invalid_Argument, fn, "the batch exceeds 2^28 values per tensor")}
	if wt.graph_active_scope() == nil {return _fail_in(.Invalid_Argument, fn, "call it inside a graph scope (wotan_tensor_scope_begin)")}
	out^ = _th(mlf.token_forecaster_loss(&model.value, w, int(batch), training != 0))
	return .Ok
}

// Registers the forecaster's trainable parameters with the optimizer
@(export, link_name = "wotan_ml_finance_token_forecaster_add_to_adam")
wotan_ml_finance_token_forecaster_add_to_adam :: proc "c" (model: ^Ml_Finance_TokenForecaster, opt: ^Nn_Adam) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if model == nil || opt == nil {return _fail_in(.Invalid_Argument, "wotan_ml_finance_token_forecaster_add_to_adam", "model or opt is NULL")}
	mlf.token_forecaster_add_to_adam(&model.value, &opt.value)
	return .Ok
}

// ---------------------------------------------------------------------------
// Layers on their own: layer i of a Sequential, positional encodings,
// cross-attention and Transformer decoder blocks
// ---------------------------------------------------------------------------

// The kind of a layer of a Sequential model
Nn_Layer_Kind :: enum i32 {
	Linear                    = 0,
	Conv2d                    = 1,
	Max_Pool2d                = 2,
	Avg_Pool2d                = 3,
	Dropout                   = 4,
	Batch_Norm_2d             = 5,
	Activation                = 6,
	Flatten                   = 7,
	RNN                       = 8,
	GRU                       = 9,
	LSTM                      = 10,
	Embedding                 = 11,
	Multi_Head_Attention      = 12,
	Layer_Norm                = 13, // also RMSNorm
	FFN                       = 14,
	Transformer_Encoder_Block = 15,
	Transformer_Encoder       = 16,
	GAT                       = 17,
	Mamba                     = 18,
	MoE                       = 19,
	Conv1d                    = 20,
	TCN_Block                 = 21,
}

// layer i of the model, or a message
@(private = "file")
_layer_at :: proc(h: ^Nn_Sequential, i: i64) -> (^nn.Layer, string) {
	if h == nil {return nil, "h is NULL"}
	if i < 0 || i >= i64(len(h.seq.layers)) {return nil, fmt.tprintf("layer %d does not exist (the model has %d)", i, len(h.seq.layers))}
	return &h.seq.layers[i], ""
}

// The kind of layer i
@(export, link_name = "wotan_nn_sequential_layer_kind")
wotan_nn_sequential_layer_kind :: proc "c" (h: ^Nn_Sequential, i: i64, out: ^Nn_Layer_Kind) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_sequential_layer_kind"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	k: Nn_Layer_Kind
	switch _ in l {
	case nn.LinearLayer:
		k = .Linear
	case nn.Conv2dLayer:
		k = .Conv2d
	case nn.MaxPool2dLayer:
		k = .Max_Pool2d
	case nn.AvgPool2dLayer:
		k = .Avg_Pool2d
	case nn.DropoutLayer:
		k = .Dropout
	case nn.BatchNorm2dLayer:
		k = .Batch_Norm_2d
	case nn.Activation:
		k = .Activation
	case nn.FlattenLayer:
		k = .Flatten
	case nn.RNNLayer:
		k = .RNN
	case nn.GRULayer:
		k = .GRU
	case nn.LSTMLayer:
		k = .LSTM
	case nn.EmbeddingLayer:
		k = .Embedding
	case nn.MultiHeadAttentionLayer:
		k = .Multi_Head_Attention
	case nn.LayerNormLayer:
		k = .Layer_Norm
	case nn.FFNLayer:
		k = .FFN
	case nn.TransformerEncoderBlock:
		k = .Transformer_Encoder_Block
	case nn.TransformerEncoder:
		k = .Transformer_Encoder
	case nn.GATLayer:
		k = .GAT
	case nn.MambaLayer:
		k = .Mamba
	case nn.MoELayer:
		k = .MoE
	case nn.Conv1dLayer:
		k = .Conv1d
	case nn.TCNBlock:
		k = .TCN_Block
	}
	out^ = k
	return .Ok
}

// The parameters of layer i (all non-zero: also frozen ones) in the order of
// wotan_nn_sequential_parameters; borrowed tensors in a list. The recurrent
// layers list w_ih, w_hh, bias (GRU: and bias_hn), the arguments of
// wotan_tensor_rnn / _gru / _lstm.
@(export, link_name = "wotan_nn_sequential_layer_parameters")
wotan_nn_sequential_layer_parameters :: proc "c" (h: ^Nn_Sequential, i: i64, all: i32, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_sequential_layer_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	ps := make([dynamic]^wt.Tensor, context.temp_allocator)
	nn.layer_parameters(l, &ps, all = all != 0)
	items := make([]^Tensor, len(ps))
	for p, k in ps {items[k] = _th(p)}
	out^ = new_clone(Tensor_List{items})
	return .Ok
}

// Removes the last layer and frees its parameters (to replace it: remove,
// then add the new layer; register the model with a new optimizer). Fails
// for a model without layers.
@(export, link_name = "wotan_nn_sequential_remove_last")
wotan_nn_sequential_remove_last :: proc "c" (h: ^Nn_Sequential) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_sequential_remove_last"
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	if len(h.seq.layers) == 0 {return _fail_in(.Invalid_Argument, fn, "the model has no layers")}
	nn.layer_free(&h.seq.layers[len(h.seq.layers) - 1])
	pop(&h.seq.layers)
	return .Ok
}

// Runs layer i alone on x (its input checked as by wotan_nn_sequential_forward):
// the activations of one layer, or a model run layer by layer
@(export, link_name = "wotan_nn_sequential_layer_forward")
wotan_nn_sequential_layer_forward :: proc "c" (h: ^Nn_Sequential, i: i64, x: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_sequential_layer_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if m := _layer_bad(l, _tt(x)); m != "" {return _fail_in(.Invalid_Argument, fn, m)}
	rec := nn.forward_record_begin()
	y := _one_layer_forward(h.seq, int(i), _tt(x))
	nn.forward_record_end(rec, y)
	if y == _tt(x) {y = wt.tensor_detach(y)} // a layer without effect (dropout in evaluation): a copy
	out^ = _th(y)
	return .Ok
}

// Runs recurrent layer i (RNN, GRU, LSTM) or Mamba layer i on x from the
// initial state h_0 instead of zeros: [batch, hidden_size] values for the
// recurrent layers (LSTM: also the cell state c_0, else NULL),
// batch · d_model · d_state for Mamba. Gradients reach h_0 and c_0 when they
// require them. The outputs are the layer's, as in a Sequential.
@(export, link_name = "wotan_nn_sequential_layer_forward_state")
wotan_nn_sequential_layer_forward_state :: proc "c" (h: ^Nn_Sequential, i: i64, x, h_0, c_0: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_sequential_layer_forward_state"
	if s := _begin(fn, out, x, h_0); s != .Ok {return s}
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	if m := _layer_bad(l, _tt(x)); m != "" {return _fail_in(.Invalid_Argument, fn, m)}
	B := i64(_tt(x).shape[0])
	n := i64(_numel(h_0))
	is_lstm := false
	want: i64
	#partial switch &v in l {
	case nn.RNNLayer:
		want = B * i64(v.hidden_size)
	case nn.GRULayer:
		want = B * i64(v.hidden_size)
	case nn.LSTMLayer:
		want, is_lstm = B * i64(v.hidden_size), true
	case nn.MambaLayer:
		want = B * i64(v.d_model) * i64(v.d_state)
	case:
		return _fail_in(.Invalid_Argument, fn, "layer i is not a recurrent or Mamba layer")
	}
	if n != want {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("h_0 must hold %d values", want))}
	if is_lstm != (c_0 != nil) {return _fail_in(.Invalid_Argument, fn, "c_0 is for LSTM layers only, and LSTM layers need it")}
	if c_0 != nil && i64(_numel(c_0)) != want {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("c_0 must hold %d values", want))}
	y: ^wt.Tensor
	#partial switch &v in l {
	case nn.RNNLayer:
		y = nn.rnn_layer_forward(&v, _tt(x), _tt(h_0))
	case nn.GRULayer:
		y = nn.gru_layer_forward(&v, _tt(x), _tt(h_0))
	case nn.LSTMLayer:
		y = nn.lstm_layer_forward(&v, _tt(x), _tt(h_0), _tt(c_0))
	case nn.MambaLayer:
		y = nn.mamba_layer_forward(&v, _tt(x), _tt(h_0))
	}
	out^ = _th(y)
	return .Ok
}

// Runs attention layer i on x [batch, seq, d_model] with a mask: key_padding
// (batch · seq values, 1 attend and 0 hide a key, as from a tokenizer's
// attention mask) or an additive mask (seq · seq values, -1e9 hides a key;
// wotan_nn_causal_mask), not both. A causal layer stays causal.
@(export, link_name = "wotan_nn_sequential_layer_forward_masked")
wotan_nn_sequential_layer_forward_masked :: proc "c" (h: ^Nn_Sequential, i: i64, x: ^Tensor, key_padding: [^]f64, key_padding_len: i64, mask: [^]f64, mask_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_sequential_layer_forward_masked"
	if s := _begin(fn, out, x); s != .Ok {return s}
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	mha, is_mha := &l.(nn.MultiHeadAttentionLayer)
	if !is_mha {return _fail_in(.Invalid_Argument, fn, "layer i is not a multi-head attention layer")}
	if m := _layer_bad(l, _tt(x)); m != "" {return _fail_in(.Invalid_Argument, fn, m)}
	kp, kok := _slice(key_padding, key_padding_len)
	mk, mok := _slice(mask, mask_len)
	if !kok || !mok {return _fail_in(.Invalid_Argument, fn, "key_padding or mask is NULL with a positive length, or a length is negative")}
	if (kp == nil) == (mk == nil) {return _fail_in(.Invalid_Argument, fn, "give key_padding or mask (one of them)")}
	B, S := _tt(x).shape[0], _tt(x).shape[1]
	if !_fits(i64(B), i64(mha.num_heads), i64(S), i64(S)) {return _fail_in(.Invalid_Argument, fn, "the attention weights exceed 2^28 values")}
	if kp != nil {
		if len(kp) != B * S {return _fail_in(.Invalid_Argument, fn, "key_padding must hold batch * seq values")}
		// the library copies the padding into its own mask
		pad := wt.tensor_new(la.matrix_from_flat(kp, 1, len(kp)), false)
		pad.shape = {B, S, 1, 1}
		out^ = _th(nn.multi_head_attention_layer_forward(mha, _tt(x), pad))
		wt.tensor_free(pad)
	} else {
		if len(mk) != S * S {return _fail_in(.Invalid_Argument, fn, "mask must hold seq * seq values")}
		out^ = _th(nn.masked_multi_head_attention_layer_forward(mha, _tt(x), mk))
	}
	return .Ok
}

// Runs graph-attention layer i on x [batch, nodes, features] (stored as one
// row) with another adjacency [nodes, nodes] than the one the layer was made
// with (non-zero: an edge); the layer keeps its own
@(export, link_name = "wotan_nn_sequential_layer_forward_graph")
wotan_nn_sequential_layer_forward_graph :: proc "c" (h: ^Nn_Sequential, i: i64, x, adjacency: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_sequential_layer_forward_graph"
	if s := _begin(fn, out, x, adjacency); s != .Ok {return s}
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	g, is_gat := &l.(nn.GATLayer)
	if !is_gat {return _fail_in(.Invalid_Argument, fn, "layer i is not a graph-attention layer")}
	xs := _tt(x).shape
	if xs[2] * xs[3] != g.linear.in_features || _tt(x).data.rows != 1 {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("a GAT layer takes [batch, nodes, %d] stored as one row", g.linear.in_features))}
	if xs[0] * xs[1] == 1 {return _fail_in(.Invalid_Argument, fn, "a GAT layer needs more than one node in a batch of one (the library reads a single node as a plain matrix)")}
	a := _tt(adjacency)
	if a.data.rows != xs[1] || a.data.cols != xs[1] {return _fail_in(.Invalid_Argument, fn, "adjacency must be [nodes, nodes] for the nodes of x")}
	if !_fits(i64(xs[0]), i64(g.num_heads), i64(xs[1]), i64(xs[1])) {return _fail_in(.Invalid_Argument, fn, "the attention weights exceed 2^28 values")}
	out^ = _th(nn.gat_layer_forward(g, _tt(x), a))
	return .Ok
}

// Runs mixture-of-experts layer i on x and also gives its load-balancing
// loss as a node of the same graph (out_aux): add it, weighted, to the loss,
// so that freeing the loss's graph frees both
@(export, link_name = "wotan_nn_sequential_layer_forward_moe")
wotan_nn_sequential_layer_forward_moe :: proc "c" (h: ^Nn_Sequential, i: i64, x: ^Tensor, out, out_aux: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_sequential_layer_forward_moe"
	if out_aux != nil {out_aux^ = nil}
	if s := _begin(fn, out, x); s != .Ok {return s}
	if out_aux == nil {return _fail_in(.Invalid_Argument, fn, "out_aux is NULL")}
	l, msg := _layer_at(h, i)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	m, is_moe := &l.(nn.MoELayer)
	if !is_moe {return _fail_in(.Invalid_Argument, fn, "layer i is not a mixture-of-experts layer")}
	if e := _layer_bad(l, _tt(x)); e != "" {return _fail_in(.Invalid_Argument, fn, e)}
	out^ = _th(nn.moe_layer_forward(m, _tt(x), _tt(x).allocator, aux_loss = true))
	out_aux^ = _th(m.aux_loss)
	return .Ok
}

// Fills out (seq_len · seq_len values) with the additive causal mask: 0 on
// and below the diagonal, -1e9 above it (row i: the query, column j: the key)
@(export, link_name = "wotan_nn_causal_mask")
wotan_nn_causal_mask :: proc "c" (seq_len: i64, out: [^]f64, out_len: i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_causal_mask"
	if seq_len < 1 || out == nil || out_len != seq_len * seq_len {return _fail_in(.Invalid_Argument, fn, "needs seq_len >= 1 and out of seq_len * seq_len values")}
	for r in 0 ..< seq_len {
		for k in 0 ..< seq_len {out[r * seq_len + k] = -1e9 if k > r else 0}
	}
	return .Ok
}

// The sinusoidal positional encoding of "Attention Is All You Need",
// precomputed for max_seq_len positions of d_model values. Free it with
// wotan_nn_positional_encoding_free.
Nn_Positional_Encoding :: struct {
	value: nn.PositionalEncoding,
}

// A new encoding (sizes at least 1)
@(export, link_name = "wotan_nn_positional_encoding_new")
wotan_nn_positional_encoding_new :: proc "c" (max_seq_len, d_model: i64, out: ^^Nn_Positional_Encoding) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_positional_encoding_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if max_seq_len < 1 || d_model < 1 || !_fits(max_seq_len, d_model) {return _fail_in(.Invalid_Argument, fn, "the sizes must be at least 1 and max_seq_len * d_model at most 2^28")}
	out^ = new_clone(Nn_Positional_Encoding{nn.positional_encoding_new(int(max_seq_len), int(d_model))})
	return .Ok
}

// Frees the encoding (NULL is ignored)
@(export, link_name = "wotan_nn_positional_encoding_free")
wotan_nn_positional_encoding_free :: proc "c" (pe: ^Nn_Positional_Encoding) {
	if pe == nil {return}
	context = _context()
	nn.positional_encoding_free(&pe.value)
	free(pe)
}

// x [batch, seq, d_model] (seq <= max_seq_len) plus the encoding of
// positions 0 ..< seq; gradients flow to x
@(export, link_name = "wotan_nn_positional_encoding_forward")
wotan_nn_positional_encoding_forward :: proc "c" (pe: ^Nn_Positional_Encoding, x: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_positional_encoding_forward"
	if s := _begin(fn, out, x); s != .Ok {return s}
	if pe == nil {return _fail_in(.Invalid_Argument, fn, "pe is NULL")}
	xs := _tt(x).shape
	if xs[3] != 1 || xs[2] != pe.value.embed_dim || xs[1] > pe.value.max_seq_len || _numel(x) != xs[0] * xs[1] * xs[2] {
		return _fail_in(.Invalid_Argument, fn, fmt.tprintf("x must be [batch, seq <= %d, %d]", pe.value.max_seq_len, pe.value.embed_dim))
	}
	out^ = _th(nn.positional_encoding_forward(&pe.value, _tt(x)))
	return .Ok
}

// Cross-attention: queries from one sequence (a decoder's) attend to the
// keys and values of another (an encoder's output). Free it with
// wotan_nn_cross_attention_free.
Nn_Cross_Attention :: struct {
	value: nn.CrossAttentionLayer,
}

// A Transformer decoder block (post-norm, as the original Transformer):
// causal self-attention, cross-attention to the encoder output and a
// feed-forward network, each with a residual connection and LayerNorm. Free
// it with wotan_nn_decoder_block_free.
Nn_Decoder_Block :: struct {
	value: nn.TransformerDecoderBlock,
}

@(private = "file")
_attn_sizes_bad :: proc(d_model, num_heads, d_ff: i64) -> bool {
	return d_model < 1 || num_heads < 1 || d_model % num_heads != 0 || d_ff < 1 || !_fits(d_model, d_model) || !_fits(d_model, d_ff)
}

// why decoder input dec [batch, seq_q, d] and encoder output enc [batch,
// seq_k, d] do not fit, or ""; residual: dec must be stored as one row
@(private = "file")
_cross_bad :: proc(dec, enc: ^wt.Tensor, d, heads, d_ff: int, residual: bool) -> string {
	if _seq_bad(dec, d, residual) {
		return fmt.tprintf("the decoder input must be [batch, seq, %d]%s", d, " stored as one row" if residual else "")
	}
	if _seq_bad(enc, d) || enc.shape[0] != dec.shape[0] {return fmt.tprintf("the encoder output must be [batch, seq, %d] with the decoder input's batch", d)}
	B, Q, K := i64(dec.shape[0]), i64(dec.shape[1]), i64(enc.shape[1])
	if !_fits(B, i64(heads), Q, max(Q, K)) || !_fits(B, max(Q, K), i64(max(d, d_ff))) {return "the attention weights exceed 2^28 values"}
	return ""
}

// A new cross-attention layer (d_model a multiple of num_heads; use_flash:
// FlashAttention)
@(export, link_name = "wotan_nn_cross_attention_new")
wotan_nn_cross_attention_new :: proc "c" (d_model, num_heads: i64, use_flash: i32, out: ^^Nn_Cross_Attention) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_cross_attention_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if _attn_sizes_bad(d_model, num_heads, 1) {return _fail_in(.Invalid_Argument, fn, "d_model must be a positive multiple of num_heads")}
	out^ = new_clone(Nn_Cross_Attention{nn.cross_attention_layer_new(int(d_model), int(num_heads), use_flash != 0)})
	return .Ok
}

// Frees the layer (NULL is ignored)
@(export, link_name = "wotan_nn_cross_attention_free")
wotan_nn_cross_attention_free :: proc "c" (h: ^Nn_Cross_Attention) {
	if h == nil {return}
	context = _context()
	nn.cross_attention_layer_free(&h.value)
	free(h)
}

// Queries [batch, seq_q, d_model] attending to encoder_output [batch, seq_k,
// d_model] (no mask): [batch, seq_q, d_model]
@(export, link_name = "wotan_nn_cross_attention_forward")
wotan_nn_cross_attention_forward :: proc "c" (h: ^Nn_Cross_Attention, queries, encoder_output: ^Tensor, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_cross_attention_forward"
	if s := _begin(fn, out, queries, encoder_output); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	v := &h.value
	if m := _cross_bad(_tt(queries), _tt(encoder_output), v.d_model, v.num_heads, v.d_model, false); m != "" {return _fail_in(.Invalid_Argument, fn, m)}
	out^ = _th(nn.cross_attention_layer_forward(v, _tt(queries), _tt(encoder_output)))
	return .Ok
}

// The 8 parameters: weights and bias of the query, key, value and output
// projections; borrowed tensors in a list
@(export, link_name = "wotan_nn_cross_attention_parameters")
wotan_nn_cross_attention_parameters :: proc "c" (h: ^Nn_Cross_Attention, out: ^^Tensor_List) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_cross_attention_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	v := &h.value
	out^ = _linear_list(&v.q_proj, &v.k_proj, &v.v_proj, &v.out_proj)
	return .Ok
}

// A new decoder block (d_model a multiple of num_heads, d_ff >= 1; use_flash:
// FlashAttention where no mask is given)
@(export, link_name = "wotan_nn_decoder_block_new")
wotan_nn_decoder_block_new :: proc "c" (d_model, num_heads, d_ff: i64, use_flash: i32, out: ^^Nn_Decoder_Block) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_nn_decoder_block_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if _attn_sizes_bad(d_model, num_heads, d_ff) {return _fail_in(.Invalid_Argument, fn, "d_model must be a positive multiple of num_heads and d_ff at least 1")}
	out^ = new_clone(Nn_Decoder_Block{nn.transformer_decoder_block_new(int(d_model), int(num_heads), int(d_ff), use_flash != 0)})
	return .Ok
}

// Frees the block (NULL is ignored)
@(export, link_name = "wotan_nn_decoder_block_free")
wotan_nn_decoder_block_free :: proc "c" (h: ^Nn_Decoder_Block) {
	if h == nil {return}
	context = _context()
	nn.transformer_decoder_block_free(&h.value)
	free(h)
}

// The block on decoder_input [batch, seq_q, d_model] (stored as one row, as
// wotan_tensor_new_4d makes it: the block adds it to its result) and
// encoder_output [batch, seq_k, d_model]: [batch, seq_q, d_model]. The
// self-attention is causal; mask, if not NULL, is an additive [seq_q, seq_q]
// mask on top (mask_len = seq_q · seq_q).
@(export, link_name = "wotan_nn_decoder_block_forward")
wotan_nn_decoder_block_forward :: proc "c" (h: ^Nn_Decoder_Block, decoder_input, encoder_output: ^Tensor, mask: [^]f64, mask_len: i64, out: ^^Tensor) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_decoder_block_forward"
	if s := _begin(fn, out, decoder_input, encoder_output); s != .Ok {return s}
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	v := &h.value
	dec := _tt(decoder_input)
	if m := _cross_bad(dec, _tt(encoder_output), v.d_model, v.num_heads, v.d_ff, true); m != "" {return _fail_in(.Invalid_Argument, fn, m)}
	mk, ok := _slice(mask, mask_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "mask is NULL with a positive length, or its length is negative")}
	if mk != nil && len(mk) != dec.shape[1] * dec.shape[1] {return _fail_in(.Invalid_Argument, fn, "mask must hold seq_q * seq_q values")}
	out^ = _th(nn.transformer_decoder_block_forward(v, dec, _tt(encoder_output), mk))
	return .Ok
}

// The block's parameters: its self-attention, cross-attention, feed-forward
// network and three LayerNorms, in that order; borrowed tensors in a list
@(export, link_name = "wotan_nn_decoder_block_parameters")
wotan_nn_decoder_block_parameters :: proc "c" (h: ^Nn_Decoder_Block, out: ^^Tensor_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_decoder_block_parameters"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if h == nil {return _fail_in(.Invalid_Argument, fn, "h is NULL")}
	v := &h.value
	ps := make([dynamic]^wt.Tensor, context.temp_allocator)
	parts := []nn.Layer{v.masked_mha}
	for &p in parts {nn.layer_parameters(&p, &ps, all = true)}
	ca := _linear_list(&v.cross_attn.q_proj, &v.cross_attn.k_proj, &v.cross_attn.v_proj, &v.cross_attn.out_proj)
	for t in ca.items {append(&ps, _tt(t))}
	delete(ca.items)
	free(ca)
	rest := []nn.Layer{v.ffn, v.ln1, v.ln2, v.ln3}
	for &p in rest {nn.layer_parameters(&p, &ps, all = true)}
	items := make([]^Tensor, len(ps))
	for p, k in ps {items[k] = _th(p)}
	out^ = new_clone(Tensor_List{items})
	return .Ok
}

// ---------------------------------------------------------------------------
// Checkpoints and scheduled Adam steps
// ---------------------------------------------------------------------------

// Saves a whole training state: the model (every layer's configuration,
// weights and frozen flags), the Adam optimizer's state (its settings, step
// counts and moments; opt NULL: none) and an epoch (0 ..< 2^31). out_ok is 0
// when the file cannot be written.
@(export, link_name = "wotan_nn_save_checkpoint")
wotan_nn_save_checkpoint :: proc "c" (h: ^Nn_Sequential, opt: ^Nn_Adam, path: cstring, epoch: i64, out_ok: ^i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_save_checkpoint"
	if h == nil || path == nil || out_ok == nil {return _fail_in(.Invalid_Argument, fn, "h, path or out_ok is NULL")}
	if epoch < 0 || epoch > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "epoch must be in 0 ..< 2^31")}
	if opt != nil {
		out_ok^ = 1 if nn.save_checkpoint(h.seq, &opt.value, string(path), int(epoch)) else 0
	} else {
		none := nn.adam_new()
		defer nn.adam_free(&none)
		out_ok^ = 1 if nn.save_checkpoint(h.seq, &none, string(path), int(epoch)) else 0
	}
	return .Ok
}

// Loads a checkpoint of wotan_nn_save_checkpoint: a new model (in
// evaluation mode: wotan_nn_sequential_set_training to resume training;
// frozen parameters frozen again), a new Adam optimizer with the model's
// trainable parameters registered and its state restored (moments that do
// not fit the model start from zero), and the epoch. Fails for a missing,
// foreign, truncated or damaged file (a tensor whose size differs from its
// layer's configuration). Free them with wotan_nn_sequential_free and
// wotan_nn_adam_free.
@(export, link_name = "wotan_nn_load_checkpoint")
wotan_nn_load_checkpoint :: proc "c" (path: cstring, out_model: ^^Nn_Sequential, out_opt: ^^Nn_Adam, out_epoch: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_load_checkpoint"
	if out_model == nil || out_opt == nil || out_epoch == nil {return _fail_in(.Invalid_Argument, fn, "an out pointer is NULL")}
	out_model^, out_opt^, out_epoch^ = nil, nil, 0
	if path == nil {return _fail_in(.Invalid_Argument, fn, "path is NULL")}
	m, o, epoch, ok := nn.load_checkpoint(string(path))
	if !ok {return _fail_in(.Failed, fn, "the file is missing, not a checkpoint, truncated or damaged")}
	out_model^ = new_clone(Nn_Sequential{m})
	out_opt^ = new_clone(Nn_Adam{o^}) // the optimizer's struct moves into the handle
	free(o)
	out_epoch^ = i64(epoch)
	return .Ok
}

// Loads the layers of a checkpoint into the model where they match (same
// position, kind and configuration) and leaves the others as they are, as
// for a new output head: out_loaded and out_skipped count them (either may be
// NULL). Fails for a missing, foreign, truncated or damaged file; layers
// before the damage may then be loaded already.
@(export, link_name = "wotan_nn_sequential_load_partial")
wotan_nn_sequential_load_partial :: proc "c" (h: ^Nn_Sequential, path: cstring, out_loaded, out_skipped: ^i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_sequential_load_partial"
	if h == nil || path == nil {return _fail_in(.Invalid_Argument, fn, "h or path is NULL")}
	loaded, skipped, ok := nn.sequential_load_partial(h.seq, string(path))
	if out_loaded != nil {out_loaded^ = i64(loaded)}
	if out_skipped != nil {out_skipped^ = i64(skipped)}
	if !ok {return _fail_in(.Failed, fn, "the file is missing, not a checkpoint, truncated or damaged")}
	return .Ok
}

// wotan_nn_adam_step at step `step` (0, 1, ...) of a learning-rate schedule
// (wotan_optimize_lr_constant / _step_decay / _linear_decay / _cosine): every
// parameter is scheduled as its own torch param group from its base rate
// (the schedule's base_lr times its rate / the optimizer's rate when it was
// added; wotan_nn_adam_add_param with its own rate). Warmup, step and linear
// decay scale all rates alike; a cosine takes each to the same final_lr. Sets
// the optimizer's learning rate to the schedule's. For SGD, set
// wotan_optimize_lr_schedule_at's rate with wotan_nn_sgd_set_learning_rate.
@(export, link_name = "wotan_nn_adam_step_scheduled")
wotan_nn_adam_step_scheduled :: proc "c" (opt: ^Nn_Adam, schedule: ^Optimize_LR_Schedule, step: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_adam_step_scheduled"
	if opt == nil || schedule == nil {return _fail_in(.Invalid_Argument, fn, "opt or schedule is NULL")}
	s := schedule^
	if s.decay < .Constant || s.decay > .Cosine {return _fail_in(.Invalid_Argument, fn, "schedule.decay is not a wotan_optimize_lr_decay")}
	if !(s.base_lr > 0) || math.is_inf(s.base_lr) || !(s.final_lr >= 0) || math.is_inf(s.final_lr) {return _fail_in(.Invalid_Argument, fn, "base_lr must be positive and final_lr not negative (finite)")}
	if s.warmup_steps < 0 || !(s.warmup_start >= 0 && s.warmup_start <= 1) || step < 0 {return _fail_in(.Invalid_Argument, fn, "warmup_steps and step must not be negative, warmup_start in [0, 1]")}
	if s.decay == .Step && (s.step_size < 1 || !(s.gamma > 0)) {return _fail_in(.Invalid_Argument, fn, "a step decay needs step_size >= 1 and gamma > 0")}
	if (s.decay == .Linear || s.decay == .Cosine) && s.total_steps <= s.warmup_steps {return _fail_in(.Invalid_Argument, fn, "total_steps must exceed warmup_steps")}
	ls := wopt.LR_Schedule {
		decay        = wopt.LR_Decay(s.decay),
		base_lr      = s.base_lr,
		final_lr     = s.final_lr,
		total_steps  = int(s.total_steps),
		step_size    = int(s.step_size),
		gamma        = s.gamma,
		warmup_steps = int(s.warmup_steps),
		warmup_start = s.warmup_start,
	}
	nn.adam_step_scheduled(&opt.value, ls, int(step))
	return .Ok
}

// ---------------------------------------------------------------------------
// Image augmentation
// ---------------------------------------------------------------------------

// Rotates one height x width image (row-major) by angle_deg degrees
// (counter-clockwise), scales it by `scale` about its center and shifts it by
// (tx, ty) pixels into out (width * height values; it must not overlap
// input): every output pixel samples the input bilinearly at its
// inverse-mapped position, with zeros outside the image, as torchvision's
// affine(img, -angle_deg, [tx, ty], scale, 0). A negative scale also mirrors
// the image through its center.
@(export, link_name = "wotan_nn_affine_transform_image")
wotan_nn_affine_transform_image :: proc "c" (
	input: [^]f64,
	input_len: i64,
	width, height: i64,
	angle_deg: f64,
	tx, ty: i64,
	scale: f64,
	out: [^]f64,
	out_len: i64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_nn_affine_transform_image"
	img, ok := _slice(input, input_len)
	dst, ok2 := _slice(out, out_len)
	if !ok || !ok2 {return _fail_in(.Invalid_Argument, fn, "input or out is NULL or its length is negative")}
	if width < 1 || height < 1 || width > TENSOR_MAX_NUMEL || height > TENSOR_MAX_NUMEL || width * height > TENSOR_MAX_NUMEL {
		return _fail_in(.Invalid_Argument, fn, "width and height must be at least 1 (and the image at most 2^28 values)")
	}
	if input_len != width * height || out_len != width * height {return _fail_in(.Invalid_Argument, fn, "input and out must hold width * height values")}
	if math.is_nan(angle_deg) || math.is_inf(angle_deg) || math.is_nan(scale) || math.is_inf(scale) || scale == 0 {
		return _fail_in(.Invalid_Argument, fn, "angle_deg must be finite and scale finite and not 0")
	}
	if tx < -TENSOR_MAX_NUMEL || tx > TENSOR_MAX_NUMEL || ty < -TENSOR_MAX_NUMEL || ty > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "tx and ty must be within ±2^28")}
	a, b := uintptr(input), uintptr(out)
	size := uintptr(input_len) * size_of(f64)
	if a < b + size && b < a + size {return _fail_in(.Invalid_Argument, fn, "out must not overlap input")}
	nn.affine_transform_image(img, dst, int(width), int(height), angle_deg, int(tx), int(ty), scale)
	return .Ok
}

// A new tensor of the shape of `batch` (logical shape [n, c, h, w]) with one
// random affine transformation per image, the same for all its channels
// (wotan_nn_affine_transform_image): angle uniform in ±rotation_range
// degrees, integer shifts uniform in ±translation_range pixels, scale uniform
// in 1 ± scale_range (scale_range < 1). The draws come from the generator of
// wotan_set_seed. The result is a leaf without a gradient that is not part of
// batch's graph; free it with wotan_tensor_free. (The library's
// AugmentationConfig.apply = false, which returns the batch itself, is "do
// not call this".)
@(export, link_name = "wotan_nn_augment_batch")
wotan_nn_augment_batch :: proc "c" (
	batch: ^Tensor,
	rotation_range: f64,
	translation_range: i64,
	scale_range: f64,
	out: ^^Tensor,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	fn :: "wotan_nn_augment_batch"
	if s := _begin(fn, out, batch); s != .Ok {return s}
	sh := batch.value.shape
	if sh[0] < 1 || sh[1] < 1 || sh[2] < 1 || sh[3] < 1 || sh[0] * sh[1] * sh[2] * sh[3] != _numel(batch) {
		return _fail_in(.Invalid_Argument, fn, "batch must have a logical shape [n, c, h, w] (wotan_tensor_new_4d or wotan_tensor_reshape)")
	}
	if !(rotation_range >= 0) || math.is_inf(rotation_range) {return _fail_in(.Invalid_Argument, fn, "rotation_range must be finite and not negative")}
	if translation_range < 0 || translation_range > TENSOR_MAX_NUMEL {return _fail_in(.Invalid_Argument, fn, "translation_range must be in 0 ..= 2^28")}
	if !(scale_range >= 0 && scale_range < 1) {return _fail_in(.Invalid_Argument, fn, "scale_range must be in [0, 1)")}
	cfg := nn.AugmentationConfig {
		rotation_range    = rotation_range,
		translation_range = int(translation_range),
		scale_range       = scale_range,
		apply             = true,
	}
	out^ = _th(nn.augment_batch(_tt(batch), cfg, context.allocator))
	return .Ok
}
