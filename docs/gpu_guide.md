# The `gpu` package: a user guide

`wotan/gpu` runs the `tensor` autograd engine and the `nn` optimizers on a GPU. It uses WebGPU compute shaders through wgpu-native, so the same code runs on Vulkan, DirectX 12 and Metal: Windows, Linux and macOS.

The GPU is opt-in. A program that never calls `gpu.init` runs entirely on the CPU, exactly as described in the [tensor guide](tensor_guide.md) and the [nn guide](nn_guide.md). A program that does call it keeps the same tensor and `nn` calls. It moves its parameters and data to the device and reads results through a few sync procedures.

The guide assumes you know the [tensor guide](tensor_guide.md), in particular graph scopes, and the training loop from the [nn guide](nn_guide.md).

Every example was compiled and run against the current code on an NVIDIA RTX 3060 Laptop GPU (Vulkan), and the output shown is the real output.

## Contents

1. [Setup](#1-setup)
2. [Training on the GPU](#2-training-on-the-gpu)
3. [Where tensors live](#3-where-tensors-live)
4. [Ops with and without GPU kernels](#4-ops-with-and-without-gpu-kernels)
5. [Transformers on the GPU](#5-transformers-on-the-gpu)
6. [Convolutional networks on the GPU](#6-convolutional-networks-on-the-gpu)
7. [Finance models on the GPU](#7-finance-models-on-the-gpu)
8. [Optimizers, clipping and checkpoints](#8-optimizers-clipping-and-checkpoints)
9. [Memory](#9-memory)
10. [Precision](#10-precision)
11. [Performance](#11-performance)
12. [Choosing the adapter](#12-choosing-the-adapter)
13. [Validation](#13-validation)
14. [Quick reference](#14-quick-reference)

## 1. Setup

```odin
import gpu "wotan/gpu"
import nn "wotan/nn"
import t "wotan/tensor"
```

Only programs that import `wotan/gpu` need the wgpu-native library; the rest of Wotan never links it. Odin's `vendor:wgpu` package expects the library in its `lib` folder:

- **Windows:** the Odin distribution ships it (`vendor/wgpu/lib/wgpu-windows-x86_64-msvc-release`).
- **Linux and macOS:** download the release named in `vendor/wgpu/doc.odin` from the [wgpu-native releases](https://github.com/gfx-rs/wgpu-native/releases) and unzip it into `vendor/wgpu/lib` under the name it was released with.

A missing library stops the build with a message saying where it should be.

`gpu.init` opens the GPU. It returns `false` when there is no usable adapter; `gpu.init_error()` says why, and the program can carry on on the CPU:

```odin
if !gpu.init() {
	fmt.println("no GPU:", gpu.init_error())
	// everything still works, on the CPU
}
defer gpu.shutdown()
```

`gpu.shutdown` waits for the GPU and releases it. Tensors that are still on the device lose their device data. Move what you keep back first with `gpu.to_host`.

## 2. Training on the GPU

This trains a small MLP on 256 points of `y = sin(x0 − x2)`. Compared with a CPU training loop, the only new lines are `gpu.init`, the three `gpu.to_device` calls, and `t.tensor_item` to read the loss:

```odin
main :: proc() {
	if !gpu.init() {
		fmt.println("no GPU:", gpu.init_error())
		return
	}
	defer gpu.shutdown()
	info := gpu.device_info()
	fmt.printfln("GPU: %s (%v)", info.name, info.backend)

	// y = sin(x0 - x2) for 256 random points in [-1, 1]^4
	rand.reset(42)
	xm := l.matrix_new(f64, 256, 4)
	ym := l.matrix_new(f64, 256, 1)
	for i in 0 ..< 256 {
		for j in 0 ..< 4 {xm.data[i * 4 + j] = 2 * rand.float64() - 1}
		ym.data[i] = math.sin(xm.data[i * 4] - xm.data[i * 4 + 2])
	}
	x := t.tensor_new(xm)
	y := t.tensor_new(ym)
	defer {t.tensor_free(x); t.tensor_free(y)}

	model := nn.sequential_new()
	defer nn.sequential_free(model)
	nn.sequential_add(model, nn.linear_layer_new(4, 64), nn.Activation.Tanh, nn.linear_layer_new(64, 1))
	params := nn.sequential_parameters(model)
	defer delete(params)
	opt := nn.adam_new(0.01)
	defer nn.adam_free(&opt)
	for p in params {nn.adam_add_param(&opt, p)}

	// the only GPU-specific lines: move parameters and data to the device
	gpu.to_device(params[:])
	gpu.to_device(x)
	gpu.to_device(y)

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	for step in 0 ..< 200 {
		t.graph_begin(&scope)
		loss := t.tensor_mse_loss(nn.sequential_forward(model, x), y)
		t.tensor_backward(loss)
		if step % 50 == 0 || step == 199 {fmt.printfln("step %3d  loss %.5f", step, t.tensor_item(loss))}
		t.graph_end(&scope)
		nn.adam_step(&opt)
		nn.adam_zero_grad(&opt)
	}

	st := gpu.stats()
	fallbacks := 0
	for n in st.forward_fallbacks {fallbacks += n}
	for n in st.backward_fallbacks {fallbacks += n}
	fmt.printfln("kernel launches %d, submissions %d, downloads %d, CPU fallbacks %d", st.dispatches, st.flushes, st.downloads, fallbacks)
}
```

Output:

```
GPU: NVIDIA GeForce RTX 3060 Laptop GPU (Vulkan)
step   0  loss 0.44436
step  50  loss 0.01022
step 100  loss 0.00908
step 150  loss 0.00818
step 199  loss 0.00695
kernel launches 2600, submissions 25, downloads 5, CPU fallbacks 0
```S

The forward pass, the backward pass and the Adam step all ran on the GPU: 13 kernel launches per step and no CPU fallback. Ops do not wait for each other. They are recorded and submitted together, and the program waits for the GPU only when it reads a value: here, the 5 printed losses.

## 3. Where tensors live

A tensor is on the CPU until `gpu.to_device` moves it, or until a GPU op produces it. On the device, its data and its gradient live in GPU memory, and `t.data.data` / `t.grad.data` are **nil**: the host keeps no copy, so a model trained on the GPU holds no `f64` arrays of its parameters and gradients in host memory. Reading them directly fails at once instead of returning stale numbers. `rows`, `cols` and `shape` stay valid.

Read device values through the sync procedures:

| Procedure | Returns |
|---|---|
| `t.tensor_values(x)` | the data as `[]f64`, downloaded first if needed |
| `t.tensor_grad_values(x)` | the gradient (nil if there is none) |
| `t.tensor_item(x)` | the value of a one-element tensor, e.g. a loss |
| `t.tensor_sync_host(x)` | nothing; makes `x.data.data` and `x.grad.data` current |
| `t.tensor_is_on_device(x)` | whether the tensor has device storage |
| `t.tensor_numel(x)` | the element count (`len(x.data.data)` is 0 on the device) |

A sync allocates the host copy. It stays valid until a GPU op writes the tensor again, which frees it, so do not keep the slice beyond that point. To change values in place, sync, write, then call `t.tensor_mark_host_dirty(x)`: the next GPU op uploads the new values.

```odin
m := l.matrix_new(f64, 2, 3)
for &v, i in m.data {v = f64(i)}
x := t.tensor_new(m, requires_grad = true)
gpu.to_device(x)
fmt.println("on device:", t.tensor_is_on_device(x), " x.data.data == nil:", x.data.data == nil)
fmt.println("values:", t.tensor_values(x)) // downloads, the host copy is valid again

// edit the synced host copy in place, then tell the backend
t.tensor_values(x)[0] = 10
t.tensor_mark_host_dirty(x)

// an op without a GPU kernel runs on the CPU automatically; switching the
// softmax kernel off shows it
gpu.set_kernel_enabled(.Softmax, false)
probs := t.tensor_softmax(x)
loss := t.tensor_sum(t.tensor_mul(probs, probs))
t.tensor_backward(loss)
gpu.set_kernel_enabled(.Softmax, true)
fmt.printfln("loss %.6f", t.tensor_item(loss))
fmt.printfln("grad %.6f", t.tensor_grad_values(x))
st := gpu.stats()
fmt.println("softmax forward on the CPU:", st.forward_fallbacks[.Softmax], " backward:", st.backward_fallbacks[.Softmax])

t.tensor_free_graph(loss)
gpu.to_host(x) // back to the CPU: data and gradient downloaded
fmt.println("back on the host:", x.data.data, " grad:", len(x.grad.data), "values")
t.tensor_free(x)
```

Output:

```
on device: true  x.data.data == nil: true
values: [0, 1, 2, 3, 4, 5]
loss 1.509626
grad [0.000916, -0.000246, -0.000670, -0.075718, -0.130105, 0.205823]
softmax forward on the CPU: 1  backward: 1
back on the host: [10, 1, 2, 3, 4, 5]  grad: 6 values
```

**Placement rules:**
- An op runs on the GPU when at least one input is on the device and the op has a GPU kernel. Its output is then on the device.
- A host tensor used by a GPU op is uploaded automatically: constants, masks, targets. Its host data stays valid. `gpu.stats().auto_uploads` counts these uploads. Inputs that are reused every step should be moved once with `to_device`.
- Ops whose inputs are all on the host run on the CPU, exactly as without a GPU.
- `t.tensor_detach` of a device tensor returns a device tensor.
- `gpu.to_host(x)` downloads the data and gradient and frees the device buffers, so `x` is an ordinary CPU tensor again.

`gpu.init({strict = true})` makes every automatic upload panic instead. This helps find a forgotten `to_device`.

## 4. Ops with and without GPU kernels

These ops have GPU kernels for the forward and the backward pass:

| Group | Ops |
|---|---|
| element-wise | `tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `tensor_neg`, `tensor_scale`, `tensor_exp`, `tensor_log`, `tensor_sqrt`, `tensor_abs`, `tensor_sin`, `tensor_cos`, `tensor_sign`, `tensor_clamp`, `tensor_norm_cdf`, `tensor_gate_mul` |
| activations | `tensor_relu`, `tensor_leaky_relu`, `tensor_sigmoid`, `tensor_tanh`, `tensor_softplus`, `tensor_gelu`, `tensor_gelu_tanh`, `tensor_softmax` |
| linear | `tensor_matmul` (both the 2-D and the flattened `[1, N·in]` form), `tensor_add_bias` (both forms), `tensor_linear` (both forms; the bias is added by the matrix-product kernel) |
| reductions and losses | `tensor_sum`, `tensor_mean`, `tensor_masked_sum`, `tensor_masked_mean` (the mask is uploaded with each call), `tensor_sum_dim1`, `tensor_logsumexp_dim1`, `tensor_mse_loss`, `tensor_l1_loss`, `tensor_cross_entropy_loss`, `tensor_bce_loss`, `tensor_binary_cross_entropy` |
| normalisation and dropout | `tensor_layer_norm`, `tensor_rms_norm`, `tensor_batch_norm_2d`, `tensor_dropout` |
| convolution and pooling | `tensor_conv2d`, `tensor_conv1d`, `tensor_max_pool2d`, `tensor_avg_pool2d`, `tensor_flatten` |
| finance and VAE | `tensor_sharpe_loss`, `tensor_prospect_value`, `tensor_prob_weighting`, `tensor_prospect_utility`, `tensor_normalize_time`, `tensor_permute_lob`, `tensor_lgamma`, `tensor_entropy`, `tensor_kl_divergence`, `nn.reparameterize`, `tensor_top_k_mask` (no gradient) |
| sequences | `tensor_embedding`, `tensor_permute_mha`, `tensor_permute_mha_inverse`, `tensor_scaled_dot_product_attention`, `tensor_masked_scaled_dot_product_attention`, `tensor_flash_attention`, `tensor_multi_head_attention` (one node; its kernels read and write the `[batch, seq, heads·head_dim]` layout directly) |
| shape | `tensor_reshape`, `tensor_as_matrix`, `tensor_transpose`, `tensor_slice_cols`, `tensor_concat` |
| linear algebra | `tensor_cholesky` (one workgroup steps through the columns), `tensor_triangular_solve` (one workgroup per right-hand column); n up to 2048, larger matrices on the CPU |
| recurrent | `tensor_lstm`, `tensor_gru` (with or without `bias_hn`), `tensor_rnn` (used by the LSTM, GRU and RNN layers and sequence blocks of `nn`), `tensor_ssm` (Mamba's selective scan, `d_state` up to 256) |

With these, MLPs, CNNs, TCNs, GPT (with flash attention, RMSNorm, tied embeddings or mixture-of-experts layers), BERT, VAEs and the `ml_finance` models train without any CPU fallback, and so do the LSTM, GRU, RNN and Mamba layers.

**Recurrent layers** (LSTM, GRU, tanh RNN) step through time one step after another, so the GPU runs the steps in order and the sequences of a batch side by side:
- The input projection `x @ W_ih` of all steps is one matrix product. The recurrence runs with one workgroup per sequence, whose threads share the hidden units and wait for each other between steps.
- The backward pass runs back through time and keeps the gate gradients of every step. The weight, bias and input gradients are then matrix products over all steps at once, as on the CPU.
- The states and gates the backward pass needs stay on the device, in the layout the CPU keeps them.
- Large layers run each pass as several launches of a block of steps, and each launch is submitted to the GPU on its own. Windows resets a GPU whose submission runs longer than about 2 s ("device lost"); the backward pass of one LSTM layer over 160 sequences of 160 steps with 768 hidden units takes about 1 s on the RTX 3060 Laptop GPU, so a deep stack of such layers would otherwise exceed this in one submission. A block holds as many steps as fit into 2³¹ multiply-adds of the hidden-to-hidden product (batch × hidden × gate columns per step), about 35 ms of backward pass on that GPU; small layers run in one launch. The values do not depend on the blocks. `gpu.set_recurrent_steps(n)` fixes the steps per launch (0, the default, chooses them).

The GPU gains most from many sequences and many hidden units. A training step of one layer (Adam, MSE on its outputs, loss read every step), measured on the RTX 3060 Laptop GPU and its host CPU (Ryzen 7 6800H) with `-o:speed`: best of five rounds, the GPU timed after it has run the model for at least 0.4 s:

| Layer | Batch | Steps | Input | Hidden | CPU | GPU |
|---|---|---|---|---|---|---|
| LSTM | 16 | 20 | 8 | 32 | 1.2 ms | 0.48 ms (2.5×) |
| LSTM | 64 | 50 | 16 | 128 | 43 ms | 6.8 ms (6.2×) |
| LSTM | 128 | 100 | 32 | 256 | 423 ms | 42 ms (10×) |
| GRU | 16 | 20 | 8 | 32 | 0.70 ms | 0.55 ms (1.3×) |
| GRU | 64 | 50 | 16 | 128 | 33 ms | 6.8 ms (4.8×) |
| GRU | 128 | 100 | 32 | 256 | 288 ms | 39 ms (7.3×) |
| RNN | 16 | 20 | 8 | 32 | 0.31 ms | 0.47 ms (0.7×) |
| RNN | 64 | 50 | 16 | 128 | 13 ms | 2.6 ms (5.0×) |
| RNN | 128 | 100 | 32 | 256 | 104 ms | 16 ms (6.4×) |

A small RNN does too little work per step for the GPU to pay off; from a few dozen sequences and about a hundred hidden units on, all three layers are faster on the GPU.

**Mamba's selective scan** (`tensor_ssm`) keeps a state of `d_state` values per channel. The GPU gives every state value of every channel and sequence its own thread, and walks the steps in one launch. Each step, the threads of a channel add their contributions to the output in workgroup memory. The backward pass runs back through the steps in one launch, and two short launches add up the gradients that sum over channels or steps (those of A, B, C and D). A channel's states must fit in one workgroup, so `d_state` up to 256 runs on the GPU and larger ones on the CPU; devices that bind fewer than 12 storage buffers per kernel also run the scan on the CPU. A training step of one Mamba layer (`nn.mamba_layer_new`, `d_state` 16; RMSNorm, five linear layers, the scan), measured as above:

| Batch | Steps | `d_model` | CPU | GPU |
|---|---|---|---|---|
| 16 | 20 | 32 | 1.1 ms | 0.91 ms (1.2×) |
| 64 | 50 | 128 | 40 ms | 8.6 ms (4.6×) |
| 128 | 100 | 256 | 373 ms | 43 ms (8.7×) |

`gpu.has_kernel(op)` answers the same question in code.

An op whose kernel is switched off (`gpu.set_kernel_enabled`) or cannot run on the device (see the scan above) still accepts device tensors. It downloads its inputs, runs the CPU code, and returns a host tensor, which the next GPU op uploads. The backward pass does the same for nodes without a GPU kernel. Results are correct either way; the fallback only costs transfers. `gpu.stats()` counts fallbacks per op (`forward_fallbacks[op]`, `backward_fallbacks[op]`), which shows what a model would gain from more kernels.

## 5. Transformers on the GPU

GPT, BERT and the transformer layers of `nn` run on the GPU the same way: move the parameters, keep the calls. This trains a GPT with flash attention and dropout to continue sequences that count up modulo 16:

```odin
VOCAB :: 16
SEQ :: 16
BATCH :: 32

main :: proc() {
	if !gpu.init() {return}
	defer gpu.shutdown()

	// a GPT with 2 blocks; the task: continue a sequence that counts up mod 16
	rand.reset(1)
	model := nn.gpt_model_new(VOCAB, 64, 4, 128, 2, SEQ, use_flash = true, dropout = 0.1)
	defer nn.gpt_model_free(&model)
	params := nn.gpt_model_parameters(&model)
	defer delete(params)
	opt := nn.adam_new(0.003)
	defer nn.adam_free(&opt)
	for p in params {nn.adam_add_param(&opt, p)}
	gpu.to_device(params[:])

	mask := nn.create_causal_mask(SEQ, context.allocator)
	defer delete(mask)
	targets := make([]int, BATCH * SEQ)
	defer delete(targets)
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	for step in 0 ..< 300 {
		ids_m := l.matrix_new(f64, 1, BATCH * SEQ)
		for b in 0 ..< BATCH {
			start := rand.int_max(VOCAB)
			for s in 0 ..< SEQ {
				ids_m.data[b * SEQ + s] = f64((start + s) % VOCAB)
				targets[b * SEQ + s] = (start + s + 1) % VOCAB
			}
		}
		ids := t.tensor_new(ids_m)
		ids.shape = {BATCH, SEQ, 1, 1}

		t.graph_begin(&scope)
		logits := nn.gpt_model_forward(&model, ids, mask, true)
		loss := t.tensor_cross_entropy_loss(logits, targets)
		t.tensor_backward(loss)
		if step % 100 == 0 || step == 299 {fmt.printfln("step %3d  loss %.4f", step, t.tensor_item(loss))}
		t.graph_end(&scope)
		nn.clip_grad_norm(&opt, 1.0)
		nn.adam_step(&opt)
		nn.adam_zero_grad(&opt)
		t.tensor_free(ids)
	}

	st := gpu.stats()
	fallbacks := 0
	for n in st.forward_fallbacks {fallbacks += n}
	for n in st.backward_fallbacks {fallbacks += n}
	fmt.printfln("automatic uploads %d (token and position ids), CPU fallbacks %d", st.auto_uploads, fallbacks)
}
```

Output:

```
step   0  loss 3.6016
step 100  loss 0.0008
step 200  loss 0.0004
step 299  loss 0.0003
automatic uploads 600 (token and position ids), CPU fallbacks 0
```

The token ids are host tensors, made fresh every step; they are uploaded automatically, together with the position ids GPT builds in its forward pass. Everything else ran on the GPU.

How the transformer ops behave on the GPU:
- **Attention:** plain, masked and flash attention compute the same attention as on the CPU. The scores, the masked softmax and the weighted sum are batched over all sequences and heads. Flash attention's causal mask, and the causal mask and padding of `key_padding`, are applied inside the softmax kernel. The `nn` attention layers call `tensor_multi_head_attention`, which records one node on the GPU: its matrix products read the heads straight out of the projected `[batch, seq, heads·head_dim]` tensors and write the result back in that layout, so no permute runs in either pass.
- **Dropout:** by default the masks are drawn on the CPU from `core:math/rand`, exactly as the CPU op draws them, and uploaded. With the same seed, a GPU run uses the same masks as a CPU run. Drawing and uploading a mask element by element is slow for large activations: with 17 dropout sites on `[256, 1024]` activations, one forward and backward pass takes 57 ms. `t.set_dropout_masks(.Counter)` makes the masks on the GPU instead, with a counter-based generator (Philox4x32-10) keyed by one draw from `core:math/rand` per call. The same pass then takes 4.3 ms, and nothing is uploaded. The CPU op uses the same generator in this mode, so CPU and GPU runs with the same seed still get the same masks. The two modes give different masks for the same seed; see the [tensor guide](tensor_guide.md#7-normalisation-and-dropout).
- **Embeddings:** token ids that are still on the host are checked against the vocabulary size, as on the CPU. Ids that only exist on the device are not checked; an id outside the vocabulary gives a zero row and no gradient. The weight gradient is summed per vocabulary row over the positions of its id, in position order: the backward sorts the positions by id on the device (a stable radix sort, one pass per 8 bits of the vocabulary size), so it reads nothing back and its cost does not depend on where the ids live.
- **KV cache:** for a model on the GPU, `gpt_model_forward_cached` keeps every block's keys and values in device tensors of `max_seq_len` positions. Each call writes the new keys and values in place, and attention reads the whole cache with the positions not written yet masked out (their weights are exactly zero), so the only transfer per call is reading the logits. Per generated token (greedy, logits read every token), a GPT with `d_model` 256 and 4 blocks takes 1.4 ms on the GPU against 3.8 ms on the CPU; a small model (`d_model` 64, 2 blocks) is faster on the CPU (0.07 ms against 0.44 ms), because each token costs about one launch per op and a wait for the logits.
- **Host steps inside the models:** a few model steps need values on the host and download them. Mixture-of-experts layers choose their top-k experts on the host. BERT builds its padding mask from host token ids. Each costs one download per forward pass.

## 6. Convolutional networks on the GPU

Convolutions, pooling, batch norm and flatten have GPU kernels, so CNNs built from `nn` layers train entirely on the GPU. This trains a small CNN to tell three noisy line patterns apart (rows, columns, diagonals) and then evaluates it on a fresh batch:

```odin
N :: 48
SIZE :: 16

// N noisy 16x16 images of three patterns: rows, columns, diagonals
images :: proc() -> (x: ^t.Tensor, labels: []int) {
	m := l.matrix_new(f64, 1, N * SIZE * SIZE)
	labels = make([]int, N)
	for n in 0 ..< N {
		labels[n] = rand.int_max(3)
		shift := rand.int_max(4)
		for i in 0 ..< SIZE {
			for j in 0 ..< SIZE {
				line := [3]int{i, j, (i + j)}[labels[n]]
				m.data[(n * SIZE + i) * SIZE + j] = (line + shift) % 4 == 0 ? 1 : 0
				m.data[(n * SIZE + i) * SIZE + j] += 1.5 * rand.float64()
			}
		}
	}
	x = t.tensor_new(m)
	x.shape = {N, 1, SIZE, SIZE}
	return
}

main :: proc() {
	if !gpu.init() {return}
	defer gpu.shutdown()

	rand.reset(7)
	model := nn.sequential_new()
	defer nn.sequential_free(model)
	nn.sequential_add(
		model,
		nn.conv2d_layer_new(1, 8, 3, padding = 1, use_bias = false), // batch norm follows
		nn.batch_norm_2d_layer_new(8),
		nn.Activation.ReLU,
		nn.maxpool2d_layer_new(2), // 8x8
		nn.conv2d_layer_new(8, 16, 3, padding = 1),
		nn.Activation.ReLU,
		nn.avgpool2d_layer_new(2), // 4x4
		nn.FlattenLayer{},
		nn.linear_layer_new(16 * 4 * 4, 3),
	)
	params := nn.sequential_parameters(model)
	defer delete(params)
	opt := nn.adam_new(0.01)
	defer nn.adam_free(&opt)
	for p in params {nn.adam_add_param(&opt, p)}
	gpu.to_device(params[:])

	x, labels := images()
	defer {t.tensor_free(x); delete(labels)}
	gpu.to_device(x)

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	for step in 0 ..< 60 {
		t.graph_begin(&scope)
		loss := t.tensor_cross_entropy_loss(nn.sequential_forward(model, x), labels)
		t.tensor_backward(loss)
		if step % 20 == 0 || step == 59 {fmt.printfln("step %2d  loss %.4f", step, t.tensor_item(loss))}
		t.graph_end(&scope)
		nn.adam_step(&opt)
		nn.adam_zero_grad(&opt)
	}

	// evaluation: batch norm uses its running statistics
	nn.sequential_eval(model)
	test_x, test_labels := images()
	defer {t.tensor_free(test_x); delete(test_labels)}
	t.graph_begin(&scope)
	logits := t.tensor_values(nn.sequential_forward(model, test_x))
	correct := 0
	for n in 0 ..< N {
		best := 0
		for c in 1 ..< 3 {if logits[n * 3 + c] > logits[n * 3 + best] {best = c}}
		if best == test_labels[n] {correct += 1}
	}
	t.graph_end(&scope)
	fmt.printfln("test accuracy %d / %d", correct, N)

	bn := model.layers[1].(nn.BatchNorm2dLayer)
	fmt.printfln("running mean of channel 0: %.4f (on the device: %v)", t.tensor_values(bn.running_mean)[0], t.tensor_is_on_device(bn.running_mean))
	st := gpu.stats()
	fallbacks := 0
	for n in st.forward_fallbacks {fallbacks += n}
	for n in st.backward_fallbacks {fallbacks += n}
	fmt.printfln("automatic uploads %d, CPU fallbacks %d", st.auto_uploads, fallbacks)
}
```

Output:

```
step  0  loss 1.0757
step 20  loss 0.0713
step 40  loss 0.0007
step 59  loss 0.0001
test accuracy 48 / 48
running mean of channel 0: 0.0914 (on the device: true)
automatic uploads 3, CPU fallbacks 0
```

The three automatic uploads are the batch norm's running mean and variance, which `sequential_parameters` does not return because they are not trained, and the test batch.

How these ops behave on the GPU:
- **Convolutions:** `tensor_conv2d` and `tensor_conv1d` copy the input patches into a column buffer (im2col) and multiply it with the weight in one matrix product. The backward pass builds the column buffer again instead of keeping it. A grouped `tensor_conv1d` (`groups > 1`, e.g. depthwise) is computed directly instead, one thread per output value, because a product per group would be tiny. Its weight gradient uses one workgroup per weight value, which sums over the batch and the output steps. The buffer holds `C_in · kH · kW` values per output position of the whole batch; like any tensor, it must fit in one storage buffer (see [Memory](#9-memory)).
- **CTC loss:** the forward variables of each sample are computed by one workgroup, which steps through time inside the kernel. With a gradient, they stay on the device for the backward pass. That pass computes the backward variables the same way, then one thread per log-probability. The other kernels in this guide don't loop over time like this. An impossible sample gives +inf and NaN as on the CPU. If the forward pass ran on the CPU, the backward pass runs there too.
- **Time indexing:** `tensor_index_select_time` and the ops built on it (slicing, padding, length regulation) run one thread per output value. For the gradient, the CPU lists, for every input step, the output steps that read it. The GPU then adds those up in a fixed order, so repeated steps give the same result on every run.
- **Overlap-add:** `tensor_overlap_add` runs one thread per output sample, which adds up the frames that cover it. The window and the per-sample normalisation are computed on the CPU when the op is recorded and uploaded with each launch. The gradient is one thread per frame value.
- **TCNs:** `nn.tcn_block_new` and `nn.sequential_add_tcn` use `tensor_conv1d`, so dilated causal convolutions, their dropout and the residual connection all run on the GPU.
- **Pooling:** max pooling keeps no argmax indices on the device. Its backward pass finds the largest value of each window again, taking the first one in row-major order when values tie, as on the CPU.
- **Batch norm:** the running mean and variance move to the device the first time a GPU batch norm uses them, and training-mode steps update them there. Read them with `t.tensor_values`. `nn.save_checkpoint` and the other save procedures sync them like parameters.
- **A bias in front of batch norm** has a gradient of exactly zero, because batch norm subtracts every per-channel constant. In `f32`, Adam turns the rounding residue into steps of the learning rate (see [Precision](#10-precision)), so such a bias and the running mean that tracks it drift on the GPU without changing the output. The example therefore builds that convolution with `use_bias = false`, the usual choice on any device.
- **DeepLOB** (`ml_finance`) runs entirely on the GPU with any of its sequence layers (TCN, LSTM, GRU, Mamba).

## 7. Finance models on the GPU

The models of `ml_finance` keep their training calls. Move the parameters, and the model's own losses, transforms and training steps run on the GPU. This trains a deep hedger for an at-the-money call with the CVaR of the hedged loss as the objective:

```odin
PATHS :: 512
DATES :: 10

main :: proc() {
	if !gpu.init() {return}
	defer gpu.shutdown()

	// GBM paths of (spot, time to maturity) and the payoff of an at-the-money call
	rand.reset(3)
	pm := l.matrix_new(f64, 1, PATHS * DATES * 2)
	payoff := l.matrix_new(f64, PATHS, 1)
	for b in 0 ..< PATHS {
		s := 1.0
		for k in 0 ..< DATES {
			pm.data[(b * DATES + k) * 2] = s
			pm.data[(b * DATES + k) * 2 + 1] = 1 - f64(k) / f64(DATES)
			s *= math.exp(-0.02 / f64(DATES) + 0.2 * math.sqrt(1 / f64(DATES)) * rand.float64_normal(0, 1))
		}
		payoff.data[b] = max(pm.data[(b * DATES + DATES - 1) * 2] - 1, 0)
	}
	paths := t.tensor_new(pm)
	paths.shape = {PATHS, DATES, 2, 1}
	payoffs := t.tensor_new(payoff)
	defer {t.tensor_free(paths); t.tensor_free(payoffs)}

	hedger := ml.deep_hedger_new(
		{state_size = 2, hidden_size = 32, num_layers = 2, risk_measure = .CVaR, cvar_alpha = 0.1, transaction_cost = 0.001, num_assets = 1},
	)
	defer ml.deep_hedger_free(hedger)
	params := nn.sequential_parameters(hedger.network)
	defer delete(params)
	opt := nn.adam_new(0.005)
	defer nn.adam_free(&opt)
	for p in params {nn.adam_add_param(&opt, p)}
	gpu.to_device(params[:]) // the hedging network trains on the GPU

	for step in 0 ..< 300 {
		loss := ml.deep_hedger_train_step(hedger, paths, payoffs, &opt)
		if step % 100 == 0 || step == 299 {fmt.printfln("step %3d  CVaR(90%%) of the hedged loss %.4f", step, loss)}
	}
	st := gpu.stats()
	fallbacks := 0
	for n in st.forward_fallbacks {fallbacks += n}
	for n in st.backward_fallbacks {fallbacks += n}
	fmt.printfln("CPU fallbacks %d, downloads %d", fallbacks, st.downloads)
}
```

Output:

```
step   0  CVaR(90%) of the hedged loss 0.2147
step 100  CVaR(90%) of the hedged loss 0.1278
step 200  CVaR(90%) of the hedged loss 0.1214
step 299  CVaR(90%) of the hedged loss 0.1189
CPU fallbacks 0, downloads 600
```

The paths stay on the host: the hedger reads them there to build each date's network input, and the GPU ops upload those inputs. The two downloads per step are the P&L, whose worst outcomes the CVaR weights are chosen from, and the returned loss.

How the finance and VAE ops behave on the GPU:
- **Element-wise transforms** (`tensor_prospect_value`, `tensor_prob_weighting`, `tensor_lgamma`) and the scalar losses (`tensor_sharpe_loss`, `tensor_prospect_utility`, `tensor_entropy`, `tensor_kl_divergence`) are computed on the GPU in `f32`. `tensor_lgamma` uses a Stirling series with a reflection below 0.5, and its gradient, the digamma function, uses the same recurrence and series as the CPU.
- **`nn.reparameterize`** draws its noise on the CPU from `core:math/rand`, exactly as the CPU version does, and uploads it. With the same seed, a GPU run samples the same `z` as a CPU run.
- **`tensor_top_k_mask`** builds its mask on the GPU when the probabilities are there. The mask is a constant without a gradient, as on the CPU.

Some `ml_finance` steps work on host values and download what they need. Each is one transfer per call:

| Model | Host step |
|---|---|
| deep hedging | CVaR tail weights from the P&L |
| conditional autoencoder | the L1 subgradient of the weights (when `l1 > 0`); the early-stopping snapshot of the best weights |
| CQL | the soft update of the target network (`cql_soft_update`) |
| PPO | sampling the action from the policy's probabilities |
| token forecasting, sentiment | reading the logits to sample or to report probabilities |
| GAT training in `metrics` | the early-stopping snapshot |

Inputs that a model reads on the host, such as the deep hedger's paths or DeepLOB's normalisation statistics, can stay on the host. If they are on the device, the model downloads them once.

## 8. Optimizers, clipping and checkpoints

`nn.adam_step`, `nn.sgd_step` and `nn.clip_grad_norm` work on device parameters without any change to the calls:
- **Adam and SGD:** the update of a parameter is one fused kernel, and the optimizer state (Adam's moments, SGD's velocity) lives only on the device: for a device parameter, `Adam.moment_1[i]`, `moment_2[i]` and `SGD.velocity[i]` are nil. One Adam launch updates up to four parameters that share the learning rate and the step count.
- **Gradient clipping:** the gradient norm is computed on the GPU and read back once per call. One launch sums the squares of up to seven gradients, and one launch scales up to eight gradients when the norm is above the limit.

`nn.save_checkpoint` and the other `nn` save procedures read device parameters and device optimizer state through the sync procedures; `save_checkpoint` copies the Adam moments to the host for the file and frees the copies afterwards. A checkpoint saved from a GPU model loads on the CPU, and the reverse. After loading into a model whose parameters are already on the device, the next GPU op uploads the loaded values. `nn.save_parameters` / `nn.load_parameters` (a parameter list of any model, see the nn guide) work the same way: loaded Adam moments go back to the device at the next step, and a run resumed on the GPU from such a file is bit-for-bit identical to the uninterrupted GPU run.

Optimizer state follows the parameter. If a parameter returns to the host with `gpu.to_host`, the next `adam_step` copies its moments back from the device and continues on the CPU.

## 9. Memory

Device buffers come from a pool and go back to it:
- `t.tensor_free` and `t.tensor_free_graph` return the buffers of the tensors they free.
- `t.graph_end` returns the buffers of every tensor created in the scope.

With a graph scope, a training loop allocates GPU memory only in its first steps; `gpu.stats().pool_bytes` then stays flat (the test suite checks this). Parameters, their gradients and the optimizer state are created outside the scope and survive `graph_end`, as on the CPU.

**Size classes.** A buffer is rounded up to its size class: powers of two up to 4 KB, above that four classes per doubling. A buffer is therefore at most a quarter larger than its tensor: a tensor of 1.2 MB gets a buffer of 1.25 MiB. A free buffer serves only requests of its own class, so a loop with fixed shapes gets the same buffers every step.

**Shapes that change.** When the shapes change from step to step (batches of sequences with different lengths), each step needs buffers of other classes. Before the pool grows beyond 1.25 times the peak memory in use, it gives back the free buffers that have been unused the longest; `gpu.stats().buffers_given_back` counts them. If the device runs out of memory for a new buffer, the pool gives back every free buffer and tries once more. If that fails too, it panics with the size of the buffer and the memory in use.

`gpu.stats()` reports the memory of the pool (`pool_bytes`), the part in use by tensors and optimizer state (`live_bytes`) and the peak of that (`peak_live_bytes`). `gpu.release_cached()` gives every free buffer back to the device and restarts the peak, for instance after an evaluation with a large batch, so that the pool stays as small as the next phase allows.

A single tensor must fit in one storage buffer of the device (`maxStorageBufferBindingSize`, 2 GB on the GPU used here). A larger one panics with the size in the message.

### Audio-sized training steps

The program [`examples/audio_profile`](../examples/audio_profile) measures training steps of two audio models built from wotan layers, with their published layer sizes:
- **FastSpeech 2** (34.7 M parameters) on 10-s clips: 938 mel frames and 120 phonemes per clip.
- **Vocos** (13.5 M parameters), the generator plus a mel L1 loss, on 10-s clips.
- **A full Vocos GAN step** (55.2 M parameters with the discriminators) on 1-s segments: a discriminator update, then a generator update.

Each run prints the mean step time, the peak working set of the process, the graph arena, the GPU buffer pool with the peak memory in use, and kernel launches and CPU fallbacks per step. It also checks that live tensors, heap and pool stay flat from the third step on:

```
odin run examples/audio_profile -o:speed -- fs2 gpu 5 8   # configuration, device, steps, batch
```

Results on the RTX 3060 Laptop GPU (6 GB) and its host (Ryzen 7 6800H, 31 GB). All runs were leak-free with no CPU fallbacks:

| Step | Batch | CPU: time, peak memory | GPU: time, pool | GPU: peak in use, host peak | GPU launches |
|---|---|---|---|---|---|
| FastSpeech 2, 10 s | 4 | 5.9 s, 4.4 GB | 0.46 s, 2.2 GB | 2.2 GB, 1.0 GB | 787 |
| FastSpeech 2, 10 s | 8 | 11.0 s, 7.7 GB | 0.93 s, 3.9 GB | 3.7 GB, 1.2 GB | 787 |
| Vocos generator, 10 s | 4 | 4.3 s, 5.1 GB | 0.19 s, 2.4 GB | 2.3 GB, 0.6 GB | 262 |
| Vocos generator, 10 s | 8 | 8.0 s, 9.7 GB | 0.38 s, 4.5 GB | 4.4 GB, 0.6 GB | 262 |
| Vocos GAN step, 1 s | 4 | 16.8 s, 5.7 GB | 0.74 s, 3.1 GB | 2.9 GB, 1.1 GB | 2950 |
| Vocos GAN step, 1 s | 8 | 31.1 s, 9.7 GB | 1.5 s, 5.3 GB | 4.8 GB, 1.1 GB | 2950 |

Memory grows linearly with the batch. At batch 16 none of the three steps fits in 6 GB of GPU memory: they would need about 7.4 GB (FastSpeech 2), 8.8 GB (Vocos) and 9.7 GB (GAN) in use, and stop with the out-of-memory message. On the CPU, batch 16 needs about 14 GB (FastSpeech 2) to 19 GB (Vocos). The host peak of a GPU run is the working set of the whole process; it holds no copies of parameters, gradients or optimizer state (see [Where tensors live](#3-where-tensors-live)).

Where the GPU memory goes: the activations each layer keeps for the backward pass, and attention scores. With a padding mask, attention cannot use FlashAttention, so each layer computes `[batch·heads, S, S]` scores, in the forward pass and again in the backward pass. The padding mask itself is only `S` values per sequence (`key_padding`).

## 10. Precision

The GPU computes in `f32`. The host API stays `f64`: values are converted to `f32` on upload and back to `f64` on download. Results therefore agree with the CPU engine to `f32` precision, not bit for bit:
- **single ops:** relative differences of about 1e-7;
- **matrix products and long reductions:** up to about 1e-6;
- **40 Adam steps of an MLP:** about 1e-6 (see [Validation](#13-validation)).

**Run to run.** No kernel adds floating-point values atomically: every sum runs in a fixed order. The same program on the same GPU therefore gives the same results bit for bit on every run (dropout included, once the generator is reseeded), and a training run resumed from a checkpoint repeats the uninterrupted one.

Where results need `f64` accuracy, keep those tensors on the CPU. A program can train one model on the GPU and price with another on the CPU.

**Adam and parameters with a zero gradient.** Some parameters have a gradient that is exactly zero in exact arithmetic. Two examples: the bias of an attention layer's key projection (adding a constant to every key shifts all scores of a softmax row equally), and the bias of a convolution or linear layer directly followed by batch norm (batch norm subtracts every per-channel constant). What the computation actually produces is a rounding residue: about 1e-17 on the CPU, which Adam's epsilon (1e-8) absorbs, but about 1e-8 in `f32`, which Adam normalises into full learning-rate steps. On the GPU such parameters therefore drift slowly. The model's output does not change, because they have no effect on it (PyTorch in `f32` behaves the same way).

## 11. Performance

The GPU pays off when the work per step is large: wide layers, large batches, big matrix products. For small models it depends on how often the program reads a result. Every read of a device value waits until the GPU has finished all recorded work, so a loop that reads its loss after every step pays that wait every step.

Mean time of one Adam training step (forward, backward, update), measured by the test suite (`gpu_speed_report`) on the RTX 3060 Laptop GPU and its host CPU (Ryzen 7 6800H, 8 cores), built with `-o:speed`, best of five runs. The GPU column shows the loss read after every step, and read once at the end of the loop:

| Model | Batch | CPU | GPU, loss every step | GPU, loss at the end |
|---|---|---|---|---|
| MLP 16, 64, 64, 1 | 64 | 0.18 ms | 0.28 ms (0.6×) | 0.10 ms (1.8×) |
| MLP 64, 256, 256, 1 | 256 | 1.88 ms | 0.43 ms (4.4×) | 0.25 ms (7.5×) |
| MLP 256, 1024, 1024, 1 | 512 | 37.6 ms | 2.33 ms (16×) | 2.08 ms (18×) |
| MLP 512, 2048, 2048, 1 | 1024 | 245 ms | 13.1 ms (19×) | 12.3 ms (20×) |
| GPT (2 blocks, width 32, 4 heads) | 6 × 12 tokens | 1.76 ms | 1.52 ms (1.2×) | 0.81 ms (2.2×) |

The training tests of the suite read the loss after every step and the GPT test also clips the gradients (another read), so their step times are close to the middle column: about 1.8 ms on both devices for the GPT, 0.3 ms on the CPU against 0.6 ms on the GPU for the CNN of section 6, and 0.1 ms against 0.8 ms for the TCN. For such small models the CPU is the better choice when the loop reads a result every step. Timings on a laptop vary between runs with clock speeds and power state. After a second or more without GPU work (a pause, or a long phase on the CPU), the driver lowers the GPU's clocks, and the first few hundred milliseconds of small steps then run 2 to 5 times slower; large steps raise the clocks again almost at once. Time a small model after it has run on the GPU for a moment, not right after a long CPU phase. Debug builds (`-debug`) slow the CPU engine several times more than the GPU path, so compare the two devices in an optimized build.

**Where a small model's time goes.** A small model's kernels finish in a few microseconds. The cost is recording them: wgpu needs about 1.5 µs to encode one kernel launch, more than the GPU needs to run a small one. The backend therefore keeps the number of launches low:
- `tensor_linear` (used by `nn.linear_forward`) adds the bias inside the matrix-product kernel, and its backward pass needs no copy of the output gradient.
- A gradient buffer is not cleared before the backward pass: the first kernel that writes the gradient overwrites it, the next ones add to it.
- One Adam launch updates up to four parameters that share the learning rate and the step count.
- Layer norm and RMS norm keep the per-row mean and scale of the forward pass for the backward pass instead of computing them again.
- Multi-head attention reads and writes the heads in place (see [section 5](#5-transformers-on-the-gpu)), so the permutes into and out of the per-head layout do not run.
- The backward pass of an addition, subtraction, multiplication or division computes the gradients of both operands in one launch (residual connections).
- `tensor_gelu` is one launch forward and one backward. On the CPU it records `tensor_norm_cdf` and `tensor_mul`, so CPU results are those of the two ops.
- Up to three linear layers on the same input, recorded one after the other, run together: the query, key and value projections of attention take one launch forward and three backward (bias, input and weight gradients) instead of three and nine. The values are the same as with one launch per layer. `gpu.set_linear_grouping(false)` turns this off for comparisons.
- `clip_grad_norm` handles several gradients per launch (see [section 8](#8-optimizers-clipping-and-checkpoints)).

The GPT of section 5 records about 119 kernel launches per training step: 101 for the forward and backward pass, 10 for the Adam step and 5 to 10 for `clip_grad_norm` over its 34 parameters (5 to sum the squares; 5 more to scale, in the steps where the norm is above the limit). The smaller GPT of the table above, without dropout and clipping, records 110.

Most of the remaining launches are matrix products (one per linear layer forward, two backward) and one launch per op for the rest.

**Matrix products** use a register-tiled kernel: a workgroup computes a 64×64 block of the result, each thread a 4×4 block held in registers. Products with fewer than 32 rows or columns (`gpu.MATMUL_TILED_MIN`) use a kernel with 16×16 blocks and one result per thread, which wastes less work on small shapes. `gpu.benchmark_matmul` times a product with the current choice, and `gpu.set_matmul_kernel` forces one kernel for comparisons. Measured by the test suite (square products, `-o:speed`):

| Size | 16×16 kernel | Register-tiled | Speed-up |
|---|---|---|---|
| 256 | 0.077 ms (438 GFLOP/s) | 0.051 ms (660 GFLOP/s) | 1.5× |
| 512 | 0.440 ms (610 GFLOP/s) | 0.149 ms (1798 GFLOP/s) | 2.9× |
| 1024 | 3.490 ms (615 GFLOP/s) | 0.888 ms (2419 GFLOP/s) | 3.9× |
| 2048 | 30.201 ms (569 GFLOP/s) | 5.857 ms (2933 GFLOP/s) | 5.2× |

Products with a transposed operand, as in the backward pass, run at the same speed.

**How the work reaches the GPU.** Ops record their kernel launches and return at once. The recorded work is submitted every 128 launches, so the GPU starts while the CPU is still recording, and whenever the host reads a value. Uploads during a step do not interrupt this: their data goes through a staging buffer and is copied into place in recorded order. The parameters of all launches of a submission are written to the GPU in one transfer, and the resource bindings of each launch are cached. A training loop with graph scopes uses the same buffers every step (`graph_end` returns them so that the next step gets them in the same order), so from its third step on every launch finds its bindings in the cache (`gpu.stats().bind_group_hits`).

**What makes it fast:**
- **Keep tensors on the device.** Every read of a device value (`tensor_item`, `tensor_values`) waits for the GPU to finish all recorded work. Read the loss every few steps, not every step, when speed matters.
- **Move reused inputs once.** `to_device` on data used every step avoids a re-upload per step.
- **Use a graph scope.** It recycles the same device buffers every step, which keeps the binding cache warm and the memory pool flat.
- **Check the fallbacks.** An op on the fallback costs a download and an upload. `gpu.stats()` shows which ops they are.

## 12. Choosing the adapter

`gpu.init` takes `gpu.Options`:

| Field | Default | Meaning |
|---|---|---|
| `backend` | `.Auto` | `.Vulkan`, `.DX12`, `.Metal` or `.OpenGL` to force one; `.Auto` prefers Vulkan or Metal, then DX12 |
| `prefer` | `.Discrete` | `.Integrated` picks an integrated GPU over a discrete one |
| `allow_software` | `false` | also accept a software adapter (Microsoft Basic Render Driver, lavapipe): slow, but runs without a GPU |
| `strict` | `false` | panic on automatic uploads (see [section 3](#3-where-tensors-live)) |

`gpu.device_info()` returns the chosen adapter's name, vendor, backend and type.

## 13. Validation

The GPU suite is a separate program, so that the main test suite builds without the wgpu library:

```
odin run gpu_tests -collection:root=. -debug
```

It compares every GPU result with the CPU engine, which is itself validated against PyTorch:
- **every op with a kernel:** forward and backward, with a random upstream gradient, including masked and causal attention, LSTMs, GRUs (with and without `bias_hn`) and tanh RNNs (each also with more hidden units than a workgroup has threads, and 40 steps), Mamba's scan (`d_state` 2 and 16, 40 steps of 70 channels), repeated embedding ids, wide softmax rows, convolutions with stride, padding and dilation, overlapping pooling windows, and the finance and VAE ops (lgamma also below 0.5, a Sharpe ratio over more returns than one workgroup, top-k masks, seeded reparameterization). Most ops agree to 1e-7 or better and matrix products to 7e-7. The largest difference, 3.5e-6, is tanh of inputs scaled by 30, where the f32 rounding of the scaled input dominates.
- **both matrix-product kernels:** every op built on matrix products (products, attention, convolutions) with each kernel forced, including the register-tiled kernel on products smaller than one tile, and products of 70×90 by 90×65 and larger with partial tiles.
- **the same ops with their kernel disabled,** through the CPU fallback.
- **training:** 40 Adam steps of MLPs with five activations, SGD with Nesterov momentum and gradient clipping, and a model with every kernel disabled. Losses and final parameters agree with the CPU to 4e-6 or better.
- **gradient clipping over many parameters:** 18 gradients from 1 to 70,000 elements, including one parameter listed twice, one kept on the host and one whose gradient was changed on the host. The norm and the clipped gradients agree with the CPU to 1e-6, and the call uses 3 launches to sum and 3 to scale.
- **convolutional models:** 10 steps of a CNN (convolutions with stride and padding, batch norm, max and average pooling, flatten, dropout) and of a TCN (dilated causal convolutions, dropout, residual connections). Losses and parameters, including the batch norm's running statistics, agree with the CPU to 2e-6; neither model uses a CPU fallback. Separate checks cover the running-statistics update and evaluation mode, and a backward pass on the CPU after a forward pass on the GPU (the CPU then finds the max-pool argmax and fetches the batch-norm statistics, the Sharpe ratio's mean and standard deviation and the recurrent layers' and the scan's saved states from the device).
- **`ml_finance` models:** a deep hedger with CVaR, N-BEATS, PatchTST, a neural SDF, a conditional autoencoder with L1 penalty and early stopping, CQL with soft target updates, DeepLOB with the TCN, LSTM, GRU and Mamba sequence layers, the volatility forecaster with an LSTM, a GRU and a Mamba layer, and a VAE, each trained a few steps on both devices from the same seed. Losses and parameters agree with the CPU to 1e-5 or better (PatchTST: except its attention key biases, see [Precision](#10-precision)), with no CPU fallback.
- **KV cache:** cached generation logits of three GPTs (batch 1 and 2, mixture of experts) fed in pieces and again after a reset agree with the CPU to 2e-6, with one download per call (the logits) where no layer reads values on the host.
- **dropout masks:** with `.Counter`, the GPU drops the same elements as the CPU (output and gradient within 1e-7 of the CPU's), uploads nothing, and a backward pass on the CPU reads the device mask.
- **recurrent blocks:** LSTM, GRU and RNN run in blocks of 4 steps and of 1 step (`gpu.set_recurrent_steps`) give the output and gradients of one launch bit for bit, with one submission per block.
- **embedding order:** ids that repeat with a different gradient at every position (vocabularies of 37, 40 and 3000 ids, two ids outside the vocabulary): two runs, ids only on the device, and two accumulated backwards give the same weight gradient bit for bit, within 5e-7 of the sums in `f64`.
- **transformers:** 12 steps of four small GPTs (layer norm and GELU; flash attention; RMSNorm, tied embeddings and tanh GELU; mixture of experts) and a BERT with padding masks, all with dropout on and the same masks on both devices. Losses agree with the CPU to 1e-6 and parameters to 2e-4 or better, except the attention key biases (see [Precision](#10-precision)). None of these models uses a CPU fallback.
- **residency:** host copies, sync procedures, automatic uploads, `to_host`, detach. Training with Adam and with SGD keeps no host copies of parameters, gradients, moments or velocity (the host memory of model and optimizer falls by at least 24 and 8 bytes per parameter), a checkpoint frees the moment copies it makes, and after `to_host` a CPU step continues from the device state: three GPU steps and one CPU step end where four GPU steps end, to 5e-8.
- **memory:** a scoped training loop with two scopes per step keeps the pool size flat and gets the same buffers every step: from the third step on, every launch finds its bindings in the cache. A debug build reports no leaks. Buffers have the expected size classes. Training with 500 to 8000 rows per step matches the CPU to 3e-6, while the pool gives buffers back and never holds more than 1.25 times the peak in use.
- **checkpoints:** saved from the GPU, loaded on the CPU, parameters and Adam moments identical. A parameter list saved with `save_parameters` and loaded into an optimiser that already holds device moments resumes the GPU run bit for bit, with the moments back on the device.

Without a usable adapter the suite prints `SKIP` and exits with code 0.

## 14. Quick reference

| Procedure | Purpose |
|---|---|
| `gpu.init(opts := Options{}) -> bool` | open the GPU; false if there is none (`gpu.init_error()`) |
| `gpu.shutdown()` | release the GPU |
| `gpu.is_active()` | whether the GPU is open |
| `gpu.device_info() -> Device_Info` | adapter name, vendor, backend, type |
| `gpu.to_device(x)` / `gpu.to_device(xs)` | move tensors to the GPU |
| `gpu.to_host(x)` / `gpu.to_host(xs)` | move tensors back to the CPU |
| `gpu.synchronize()` | wait until the GPU has finished all recorded work |
| `gpu.stats() -> Stats` / `gpu.reset_stats()` | launches, cached bindings, submissions, transfers, pool size, memory in use and its peak, buffers given back, automatic uploads, fallbacks per op |
| `gpu.release_cached()` | give the pool's free buffers back to the device and restart its peak |
| `gpu.has_kernel(op)` | whether an op has a GPU kernel |
| `gpu.set_kernel_enabled(op, enabled)` | run an op through the CPU fallback (testing, comparisons) |
| `gpu.set_matmul_kernel(k)` | `.Auto` (default), `.Tiled` or `.Simple` matrix-product kernel |
| `gpu.set_linear_grouping(enabled)` | run linear layers on one input together (default on; turn off for comparisons) |
| `gpu.set_recurrent_steps(n) -> previous` | time steps per launch of the LSTM, GRU and RNN kernels (default 0: chosen from the work; for comparisons and tests) |
| `t.set_dropout_masks(m) -> previous` | `.Stream` (default: masks drawn on the host and uploaded) or `.Counter` (masks made on the GPU, the same on the CPU) |
| `gpu.benchmark_matmul(M, N, K, reps, trans_a, trans_b) -> f64` | milliseconds per product with the current kernel |
| `t.tensor_values(x)`, `t.tensor_grad_values(x)`, `t.tensor_item(x)` | read device data on the host |
| `t.tensor_sync_host(x)` | make `x.data.data` and `x.grad.data` current |
| `t.tensor_mark_host_dirty(x)`, `t.tensor_mark_grad_host_dirty(x)` | after writing a synced host copy in place |
| `t.tensor_is_on_device(x)`, `t.tensor_numel(x)` | residency and element count |
