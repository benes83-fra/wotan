package bayes

import w "../core"
import l "../linalg"
import st "../stats"
import tn "../tensor"
import "core:math"
import "core:mem"

// Log densities of your own with gradients by the tensor package's
// automatic differentiation: write the log density with tensor operations,
// and tensor_log_density gives sample, laplace and bridge_sampling its
// exact gradient.
//
// The parameters arrive as one row tensor (1 x n); tensor_param picks a
// named parameter's values out of it. Data enter as constant rows
// (const_row). The lp_* procedures are the common log densities, with
// every constant, summed over a row of observations; a 1 x 1 argument is
// broadcast over the row:
//
//     // y_i ~ N(α + β x_i, σ²), σ > 0
//     model :: proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor {
//         d := (^Data)(data)
//         alpha := by.tensor_param(d.layout, p, "alpha")
//         beta := by.tensor_param(d.layout, p, "beta")
//         sigma := by.tensor_param(d.layout, p, "sigma")
//         mu := tn.tensor_add(by.broadcast(alpha, d.n), tn.tensor_matmul(beta, by.const_row(p, d.x)))  // beta 1 x 1, x 1 x n
//         return by.lp_normal(by.const_row(p, d.y), mu, sigma)
//     }
//
// A Tensor_Problem pairs the model with a Param_Layout (transforms.odin):
// the model sees the constrained values, and the log Jacobian is added for
// it. The graph lives in context.temp_allocator for the duration of one
// evaluation.

// A log density of the parameters p (a 1 x n row: the constrained values
// with a layout, else the sampler's x), returning a 1 x 1 tensor
Tensor_Model :: #type proc(p: ^tn.Tensor, data: rawptr) -> ^tn.Tensor

Tensor_Problem :: struct {
	model:  Tensor_Model,
	data:   rawptr,
	layout: ^Param_Layout, // nil: the model sees x itself
}

// The Log_Density of a Tensor_Problem (data: ^Tensor_Problem) for sample,
// laplace and bridge_sampling, with the gradient from tensor_backward:
//
//     prob := by.Tensor_Problem{model = model, data = &data, layout = &layout}
//     res, ok := by.sample(by.tensor_log_density, &prob, layout.dim, {has_gradient = true})
tensor_log_density :: proc(x: []f64, grad: []f64, data: rawptr) -> f64 {
	pr := (^Tensor_Problem)(data)
	w.TEMP_GUARD()
	ta := context.temp_allocator
	m := l.matrix_new(f64, 1, len(x), ta)
	copy(m.data, x)
	X := tn.tensor_new(m, grad != nil, ta)
	out: ^tn.Tensor
	if pr.layout != nil {
		vals, lj := tensor_constrain(pr.layout^, X)
		out = tn.tensor_add(pr.model(vals, pr.data), lj)
	} else {
		out = pr.model(X, pr.data)
	}
	lp := out.data.data[0]
	if grad != nil {
		for &g in grad {g = 0}
		if !math.is_nan(lp) && !math.is_inf(lp) && out.requires_grad {
			tn.tensor_backward(out, ta)
			if X.grad.data != nil {copy(grad, X.grad.data)}
		}
	}
	return lp
}

// ---------------------------------------------------------------------------
// building blocks

// where a constant beside like is made: the active graph scope, else like's
// allocator
@(private = "file")
_const_alloc :: proc(like: ^tn.Tensor) -> mem.Allocator {return tn._scope_or(like.allocator)}

// A constant row (no gradient) with the values, in the active graph scope or
// like's allocator
const_row :: proc(like: ^tn.Tensor, values: []f64) -> ^tn.Tensor {
	m := l.matrix_new(f64, 1, len(values), _const_alloc(like))
	copy(m.data, values)
	return tn.tensor_new(m, false, _const_alloc(like))
}

// A constant rows x cols matrix (row-major values), for designs: a
// product with a parameter row, beta (1 x p) times xᵀ (p x n), gives the
// linear predictors of n observations; a one-hot G x n matrix gathers group
// effects (1 x G) into a row of n
const_matrix :: proc(like: ^tn.Tensor, values: []f64, rows, cols: int) -> ^tn.Tensor {
	assert(len(values) == rows * cols, "const_matrix: sizes")
	m := l.matrix_new(f64, rows, cols, _const_alloc(like))
	copy(m.data, values)
	return tn.tensor_new(m, false, _const_alloc(like))
}

// A constant row of n copies of v
const_fill :: proc(like: ^tn.Tensor, v: f64, n := 1) -> ^tn.Tensor {
	m := l.matrix_new(f64, 1, n, _const_alloc(like))
	for &x in m.data {x = v}
	return tn.tensor_new(m, false, _const_alloc(like))
}

// a (1 x 1) repeated n times as a row; a row of n values unchanged
broadcast :: proc(a: ^tn.Tensor, n: int) -> ^tn.Tensor {
	if a.data.cols == n {return a}
	assert(a.data.rows == 1 && a.data.cols == 1, "broadcast: a 1 x 1 tensor or a row of n values")
	return tn.tensor_matmul(a, const_fill(a, 1, n))
}

// values[index[i]] for every i: a row (1 x len(index)) of the entries of a
// row of G values, such as the group effects of the observations
// (tensor_embedding, a lookup with a scatter-add gradient)
gather :: proc(values: ^tn.Tensor, index: []int) -> ^tn.Tensor {
	G := values.data.cols
	assert(values.data.rows == 1, "gather: a row of values")
	n := len(index)
	m := l.matrix_new(f64, 1, n, _const_alloc(values))
	for g, i in index {
		assert(g >= 0 && g < G, "gather: index out of range")
		m.data[i] = f64(g)
	}
	idx := tn.tensor_new(m, false, _const_alloc(values))
	idx.shape = {1, n, 1, 1}
	table := tn.tensor_reshape(values, {G, 1, 1, 1})
	return tn.tensor_reshape(tn.tensor_embedding(idx, table), {1, n, 1, 1})
}

// The values of the parameter named name: a 1 x n row of p
tensor_param :: proc(layout: Param_Layout, p: ^tn.Tensor, name: string) -> ^tn.Tensor {
	for s in layout.slots {
		if s.name == name {return tn.tensor_slice_cols(p, s.value_first, s.n_values)}
	}
	panic("tensor_param: no parameter of that name")
}

@(private = "file")
_add_c :: proc(a: ^tn.Tensor, c: f64) -> ^tn.Tensor {return tn.tensor_add(
		a,
		const_fill(a, c, a.data.cols),
	)}

@(private = "file")
_sq :: proc(a: ^tn.Tensor) -> ^tn.Tensor {return tn.tensor_mul(a, a)}

@(private = "file")
_cols :: proc(args: ..^tn.Tensor) -> int {
	n := 1
	for a in args {n = max(n, a.data.cols)}
	return n
}

// ---------------------------------------------------------------------------
// constraints

// The constrained values (1 x layout.n_values) of the sampler's x (1 x
// layout.dim) and the log Jacobian (1 x 1), as tensor operations
tensor_constrain :: proc(
	layout: Param_Layout,
	x: ^tn.Tensor,
) -> (
	values, log_jacobian: ^tn.Tensor,
) {
	pieces := make([dynamic]^tn.Tensor, 0, 4 * len(layout.slots), context.temp_allocator)
	ljs := make([dynamic]^tn.Tensor, 0, 4 * len(layout.slots), context.temp_allocator)
	for s in layout.slots {
		n := s.size
		y: ^tn.Tensor // nil for a 1 x 1 correlation factor, which has no free value
		if s.n_free > 0 {y = tn.tensor_slice_cols(x, s.first, s.n_free)}
		switch s.constraint {
		case .Real:
			append(&pieces, y)
		case .Positive, .Lower, .Upper:
			e := tn.tensor_exp(y)
			if s.constraint == .Lower {
				e = _add_c(e, s.lower)
			} else if s.constraint == .Upper {
				e = tn.tensor_sub(const_fill(x, s.upper, n), e)
			}
			append(&pieces, e)
			append(&ljs, tn.tensor_sum(y))
		case .Interval:
			wd := s.upper - s.lower
			append(&pieces, _add_c(tn.tensor_scale(tn.tensor_sigmoid(y), wd), s.lower))
			// log(wd z (1 - z)) = log wd - softplus(-y) - softplus(y)
			sp := tn.tensor_add(tn.tensor_softplus(tn.tensor_neg(y)), tn.tensor_softplus(y))
			append(&ljs, _add_c(tn.tensor_neg(tn.tensor_sum(sp)), f64(n) * math.ln(wd)))
		case .Ordered, .Positive_Ordered:
			// cumulative sums of y_0 (or e^y_0) and e^y_k: a product with triangular ones
			inc: ^tn.Tensor
			if s.constraint == .Ordered && n > 1 {
				inc = tn.tensor_concat(
					[]^tn.Tensor {
						tn.tensor_slice_cols(y, 0, 1),
						tn.tensor_exp(tn.tensor_slice_cols(y, 1, n - 1)),
					},
					1,
				)
				append(&ljs, tn.tensor_sum(tn.tensor_slice_cols(y, 1, n - 1)))
			} else if s.constraint == .Ordered {
				inc = y
			} else {
				inc = tn.tensor_exp(y)
				append(&ljs, tn.tensor_sum(y))
			}
			append(&pieces, tn.tensor_matmul(inc, _ones_upper(x, n, n, true)))
		case .Simplex:
			K := n
			off := make([]f64, K - 1, context.temp_allocator)
			for k in 0 ..< K - 1 {off[k] = -math.ln(f64(K - k - 1))}
			u := tn.tensor_add(y, const_row(x, off))
			log_z := tn.tensor_neg(tn.tensor_softplus(tn.tensor_neg(u)))
			log_1mz := tn.tensor_neg(tn.tensor_softplus(u))
			// log stick_k = Σ_{j<k} log(1 - z_j), for k = 0 .. K-1
			log_stick := tn.tensor_matmul(log_1mz, _ones_upper(x, K - 1, K, false))
			stick := tn.tensor_exp(log_stick)
			first := tn.tensor_mul(tn.tensor_slice_cols(stick, 0, K - 1), tn.tensor_exp(log_z))
			append(
				&pieces,
				tn.tensor_concat([]^tn.Tensor{first, tn.tensor_slice_cols(stick, K - 1, 1)}, 1),
			)
			append(
				&ljs,
				tn.tensor_sum(tn.tensor_slice_cols(log_stick, 0, K - 1)),
				tn.tensor_sum(log_z),
				tn.tensor_sum(log_1mz),
			)
		case .Cholesky_Corr:
			if n == 1 {
				append(&pieces, const_fill(x, 1))
				continue
			}
			z := tn.tensor_tanh(y)
			// log(1 - tanh² y) = -2 log cosh y = -2 (softplus(2y) - y - log 2)
			lc := tn.tensor_sub(tn.tensor_softplus(tn.tensor_scale(y, 2)), y)
			append(
				&ljs,
				_add_c(tn.tensor_scale(tn.tensor_sum(lc), -2), 2 * f64(s.n_free) * math.LN2),
			)
			entries := make([]^tn.Tensor, n * n, context.temp_allocator)
			zero := const_fill(x, 0)
			for &e in entries {e = zero}
			entries[0] = const_fill(x, 1)
			kk := 0
			for i in 1 ..< n {
				S: ^tn.Tensor
				for j in 0 ..< i {
					zk := tn.tensor_slice_cols(z, kk, 1)
					v: ^tn.Tensor
					if j == 0 {
						v = zk
					} else {
						r2 := tn.tensor_sub(const_fill(x, 1), S)
						append(&ljs, tn.tensor_scale(tn.tensor_log(r2), 0.5))
						v = tn.tensor_mul(zk, tn.tensor_sqrt(r2))
					}
					entries[i * n + j] = v
					S = _sq(v) if S == nil else tn.tensor_add(S, _sq(v))
					kk += 1
				}
				entries[i * n + i] = tn.tensor_sqrt(tn.tensor_sub(const_fill(x, 1), S))
			}
			append(&pieces, tn.tensor_concat(entries, 1))
		case .Cholesky_Cov:
			entries := make([]^tn.Tensor, n * n, context.temp_allocator)
			zero := const_fill(x, 0)
			for &e in entries {e = zero}
			kk := 0
			for i in 0 ..< n {
				for j in 0 ..= i {
					yk := tn.tensor_slice_cols(y, kk, 1)
					if i == j {
						entries[i * n + j] = tn.tensor_exp(yk)
						append(&ljs, yk)
					} else {
						entries[i * n + j] = yk
					}
					kk += 1
				}
			}
			append(&pieces, tn.tensor_concat(entries, 1))
		}
	}
	values = pieces[0] if len(pieces) == 1 else tn.tensor_concat(pieces[:], 1)
	log_jacobian = const_fill(x, 0)
	for t in ljs {log_jacobian = tn.tensor_add(log_jacobian, t)}
	return
}

// a constant rows x cols matrix with ones where j < k (strict) or j ≤ k
@(private = "file")
_ones_upper :: proc(like: ^tn.Tensor, rows, cols: int, inclusive: bool) -> ^tn.Tensor {
	m := l.matrix_new(f64, rows, cols, _const_alloc(like))
	for j in 0 ..< rows {
		for k in 0 ..< cols {if j < k || (inclusive && j == k) {m.data[j * cols + k] = 1}}
	}
	return tn.tensor_new(m, false, _const_alloc(like))
}

// ---------------------------------------------------------------------------
// log densities. lp_X is the sum over a row of observations; lp_X_pointwise
// gives the 1 x n row of the observations' terms (for mixtures, lp_mixture,
// or pointwise log-likelihoods). 1 x 1 arguments are broadcast.

LOG_SQRT_2PI :: 0.91893853320467274178

lp_normal_pointwise :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, mu, sigma)
	s := broadcast(sigma, n)
	z := tn.tensor_div(tn.tensor_sub(broadcast(y, n), broadcast(mu, n)), s)
	t := tn.tensor_add(tn.tensor_log(s), tn.tensor_scale(_sq(z), 0.5))
	return _add_c(tn.tensor_neg(t), -LOG_SQRT_2PI)
}

lp_normal :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_normal_pointwise(y, mu, sigma))
}

lp_lognormal_pointwise :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, mu, sigma)
	ly := tn.tensor_log(broadcast(y, n))
	return tn.tensor_sub(lp_normal_pointwise(ly, mu, sigma), ly)
}

lp_lognormal :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_lognormal_pointwise(y, mu, sigma))
}

lp_student_t_pointwise :: proc(y, nu, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, nu, mu, sigma)
	v, s := broadcast(nu, n), broadcast(sigma, n)
	z := tn.tensor_div(tn.tensor_sub(broadcast(y, n), broadcast(mu, n)), s)
	q := _add_c(tn.tensor_div(_sq(z), v), 1)
	t := tn.tensor_sub(
		tn.tensor_lgamma(tn.tensor_scale(_add_c(v, 1), 0.5)),
		tn.tensor_lgamma(tn.tensor_scale(v, 0.5)),
	)
	t = tn.tensor_sub(t, tn.tensor_scale(tn.tensor_log(tn.tensor_scale(v, math.PI)), 0.5))
	t = tn.tensor_sub(t, tn.tensor_log(s))
	return tn.tensor_sub(t, tn.tensor_mul(tn.tensor_scale(_add_c(v, 1), 0.5), tn.tensor_log(q)))
}

lp_student_t :: proc(y, nu, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_student_t_pointwise(y, nu, mu, sigma))
}

lp_cauchy_pointwise :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, mu, sigma)
	s := broadcast(sigma, n)
	z := tn.tensor_div(tn.tensor_sub(broadcast(y, n), broadcast(mu, n)), s)
	t := tn.tensor_add(
		tn.tensor_log(tn.tensor_scale(s, math.PI)),
		tn.tensor_log(_add_c(_sq(z), 1)),
	)
	return tn.tensor_neg(t)
}

lp_cauchy :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_cauchy_pointwise(y, mu, sigma))
}

// rate λ: λ e^(-λ y)
lp_exponential_pointwise :: proc(y, rate: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, rate)
	r := broadcast(rate, n)
	return tn.tensor_sub(tn.tensor_log(r), tn.tensor_mul(r, broadcast(y, n)))
}

lp_exponential :: proc(y, rate: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_exponential_pointwise(y, rate))
}

// shape a, rate b
lp_gamma_pointwise :: proc(y, shape, rate: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, shape, rate)
	a, b, x := broadcast(shape, n), broadcast(rate, n), broadcast(y, n)
	t := tn.tensor_sub(tn.tensor_mul(a, tn.tensor_log(b)), tn.tensor_lgamma(a))
	t = tn.tensor_add(t, tn.tensor_mul(_add_c(a, -1), tn.tensor_log(x)))
	return tn.tensor_sub(t, tn.tensor_mul(b, x))
}

lp_gamma :: proc(y, shape, rate: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_gamma_pointwise(y, shape, rate))
}

lp_beta_pointwise :: proc(y, a, b: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, a, b)
	p, q, x := broadcast(a, n), broadcast(b, n), broadcast(y, n)
	t := tn.tensor_mul(_add_c(p, -1), tn.tensor_log(x))
	t = tn.tensor_add(
		t,
		tn.tensor_mul(_add_c(q, -1), tn.tensor_log(tn.tensor_sub(const_fill(x, 1, n), x))),
	)
	t = tn.tensor_add(t, tn.tensor_lgamma(tn.tensor_add(p, q)))
	return tn.tensor_sub(t, tn.tensor_add(tn.tensor_lgamma(p), tn.tensor_lgamma(q)))
}

lp_beta :: proc(y, a, b: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_beta_pointwise(y, a, b))
}

// Poisson counts k at log rates eta
lp_poisson_log_pointwise :: proc(k: []f64, eta: ^tn.Tensor) -> ^tn.Tensor {
	n := len(k)
	e := broadcast(eta, n)
	c := make([]f64, n, context.temp_allocator)
	for v, i in k {c[i] = -st.log_gamma(v + 1)}
	t := tn.tensor_sub(tn.tensor_mul(const_row(e, k), e), tn.tensor_exp(e))
	return tn.tensor_add(t, const_row(e, c))
}

lp_poisson_log :: proc(k: []f64, eta: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_poisson_log_pointwise(k, eta))
}

// k successes in trials at log odds eta
lp_binomial_logit_pointwise :: proc(k, trials: []f64, eta: ^tn.Tensor) -> ^tn.Tensor {
	n := len(k)
	e := broadcast(eta, n)
	c := make([]f64, n, context.temp_allocator)
	for v, i in k {c[i] = st.log_gamma(trials[i] + 1) - st.log_gamma(v + 1) - st.log_gamma(trials[i] - v + 1)}
	t := tn.tensor_sub(
		tn.tensor_mul(const_row(e, k), e),
		tn.tensor_mul(const_row(e, trials), tn.tensor_softplus(e)),
	)
	return tn.tensor_add(t, const_row(e, c))
}

lp_binomial_logit :: proc(k, trials: []f64, eta: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_binomial_logit_pointwise(k, trials, eta))
}

// negative binomial counts k with log means eta and dispersion phi (NB2:
// variance μ + μ²/φ)
lp_neg_binomial_2_log_pointwise :: proc(k: []f64, eta, phi: ^tn.Tensor) -> ^tn.Tensor {
	n := len(k)
	e, f := broadcast(eta, n), broadcast(phi, n)
	kk := const_row(e, k)
	c := make([]f64, n, context.temp_allocator)
	for v, i in k {c[i] = -st.log_gamma(v + 1)}
	t := tn.tensor_sub(tn.tensor_lgamma(tn.tensor_add(kk, f)), tn.tensor_lgamma(f))
	t = tn.tensor_add(t, tn.tensor_mul(f, tn.tensor_log(f)))
	t = tn.tensor_sub(
		t,
		tn.tensor_mul(tn.tensor_add(f, kk), tn.tensor_log(tn.tensor_add(f, tn.tensor_exp(e)))),
	)
	t = tn.tensor_add(t, tn.tensor_mul(kk, e))
	return tn.tensor_add(t, const_row(e, c))
}

lp_neg_binomial_2_log :: proc(k: []f64, eta, phi: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_neg_binomial_2_log_pointwise(k, eta, phi))
}

// The multivariate normal density of the rows of y (n x d, row-major) with
// mean mu (1 x d) and covariance L Lᵀ, L (1 x d², row-major) lower
// triangular; vectorized over the n rows (pointwise: a 1 x n row)
lp_multi_normal_cholesky_pointwise :: proc(y: []f64, d: int, mu, L: ^tn.Tensor) -> ^tn.Tensor {
	n := len(y) / d
	assert(
		n * d == len(y) && mu.data.cols == d && L.data.cols == d * d,
		"lp_multi_normal_cholesky: sizes",
	)
	zs := make([]^tn.Tensor, d, context.temp_allocator)
	col := make([]f64, n, context.temp_allocator)
	lp := const_fill(mu, -f64(d) * LOG_SQRT_2PI, n)
	for i in 0 ..< d {
		for r in 0 ..< n {col[r] = y[r * d + i]}
		res := tn.tensor_sub(const_row(mu, col), broadcast(tn.tensor_slice_cols(mu, i, 1), n))
		for j in 0 ..< i {
			res = tn.tensor_sub(
				res,
				tn.tensor_matmul(tn.tensor_slice_cols(L, i * d + j, 1), zs[j]),
			)
		}
		lii := tn.tensor_slice_cols(L, i * d + i, 1)
		zs[i] = tn.tensor_div(res, broadcast(lii, n))
		lp = tn.tensor_sub(
			lp,
			tn.tensor_add(tn.tensor_scale(_sq(zs[i]), 0.5), broadcast(tn.tensor_log(lii), n)),
		)
	}
	return lp
}

lp_multi_normal_cholesky :: proc(y: []f64, d: int, mu, L: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_multi_normal_cholesky_pointwise(y, d, mu, L))
}

// ---------------------------------------------------------------------------
// More distributions, and censored observations
//
// A censored observation enters with the log of its tail probability:
// right-censored (the value exceeds y, as the survival time of a subject
// still alive) with the lccdf, log P(Y > y), left-censored (at most y) with
// the lcdf, log P(Y ≤ y).

// Weibull with shape k and scale λ: log k - log λ + (k - 1) log(y/λ) - (y/λ)^k
lp_weibull_pointwise :: proc(y, shape, scale: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, shape, scale)
	k, s, x := broadcast(shape, n), broadcast(scale, n), broadcast(y, n)
	z := tn.tensor_sub(tn.tensor_log(x), tn.tensor_log(s)) // log(y/λ)
	t := tn.tensor_add(
		tn.tensor_sub(tn.tensor_log(k), tn.tensor_log(s)),
		tn.tensor_mul(_add_c(k, -1), z),
	)
	return tn.tensor_sub(t, tn.tensor_exp(tn.tensor_mul(k, z)))
}

lp_weibull :: proc(y, shape, scale: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_weibull_pointwise(y, shape, scale))
}

// log P(Y > y) of the Weibull: -(y/λ)^k
lp_weibull_lccdf_pointwise :: proc(y, shape, scale: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, shape, scale)
	k, s, x := broadcast(shape, n), broadcast(scale, n), broadcast(y, n)
	z := tn.tensor_sub(tn.tensor_log(x), tn.tensor_log(s))
	return tn.tensor_neg(tn.tensor_exp(tn.tensor_mul(k, z)))
}

lp_weibull_lccdf :: proc(y, shape, scale: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_weibull_lccdf_pointwise(y, shape, scale))
}

// log P(Y > y) of the exponential with rate λ: -λ y
lp_exponential_lccdf_pointwise :: proc(y, rate: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, rate)
	return tn.tensor_neg(tn.tensor_mul(broadcast(rate, n), broadcast(y, n)))
}

lp_exponential_lccdf :: proc(y, rate: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_exponential_lccdf_pointwise(y, rate))
}

// log P(Y ≤ y) of N(μ, σ²): log Φ((y - μ)/σ), accurate for (y - μ)/σ above
// about -37 (below, Φ underflows)
lp_normal_lcdf_pointwise :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, mu, sigma)
	z := tn.tensor_div(tn.tensor_sub(broadcast(y, n), broadcast(mu, n)), broadcast(sigma, n))
	return tn.tensor_log(tn.tensor_norm_cdf(z))
}

lp_normal_lcdf :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_normal_lcdf_pointwise(y, mu, sigma))
}

// log P(Y > y) of N(μ, σ²): log Φ((μ - y)/σ), accurate for (y - μ)/σ below
// about 37
lp_normal_lccdf_pointwise :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, mu, sigma)
	z := tn.tensor_div(tn.tensor_sub(broadcast(mu, n), broadcast(y, n)), broadcast(sigma, n))
	return tn.tensor_log(tn.tensor_norm_cdf(z))
}

lp_normal_lccdf :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_normal_lccdf_pointwise(y, mu, sigma))
}

// log P(Y > y) of the lognormal (μ, σ the mean and sd of log Y)
lp_lognormal_lccdf_pointwise :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return lp_normal_lccdf_pointwise(tn.tensor_log(y), mu, sigma)
}

lp_lognormal_lccdf :: proc(y, mu, sigma: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_lognormal_lccdf_pointwise(y, mu, sigma))
}

// inverse gamma with shape a and scale b: a log b - log Γ(a) - (a + 1) log y - b/y
lp_inv_gamma_pointwise :: proc(y, shape, scale: ^tn.Tensor) -> ^tn.Tensor {
	n := _cols(y, shape, scale)
	a, b, x := broadcast(shape, n), broadcast(scale, n), broadcast(y, n)
	t := tn.tensor_sub(tn.tensor_mul(a, tn.tensor_log(b)), tn.tensor_lgamma(a))
	t = tn.tensor_sub(t, tn.tensor_mul(_add_c(a, 1), tn.tensor_log(x)))
	return tn.tensor_sub(t, tn.tensor_div(b, x))
}

lp_inv_gamma :: proc(y, shape, scale: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_inv_gamma_pointwise(y, shape, scale))
}

// Dirichlet(α) at the simplex θ (both 1 x K): log Γ(Σ α) - Σ log Γ(α_k) +
// Σ (α_k - 1) log θ_k (1 x 1)
lp_dirichlet :: proc(theta, alpha: ^tn.Tensor) -> ^tn.Tensor {
	t := tn.tensor_lgamma(tn.tensor_sum(alpha))
	t = tn.tensor_sub(t, tn.tensor_sum(tn.tensor_lgamma(alpha)))
	return tn.tensor_add(t, tn.tensor_sum(tn.tensor_mul(_add_c(alpha, -1), tn.tensor_log(theta))))
}

// Categories k_i in 0 .. K-1 with the logits of each category, as for
// lp_mixture: etas[c] is a 1 x n row (or 1 x 1, broadcast) of category c's
// logits. log softmax(η_i)[k_i], a 1 x n row. Fix one category's logits at
// 0 (const_fill) to identify the model.
lp_categorical_logit_pointwise :: proc(k: []int, etas: []^tn.Tensor) -> ^tn.Tensor {
	n := len(k)
	K := len(etas)
	assert(K >= 2, "lp_categorical_logit: at least two categories")
	cols := make([]^tn.Tensor, K, context.temp_allocator)
	for e, c in etas {cols[c] = tn.tensor_transpose(broadcast(e, n))}
	block := tn.tensor_concat(cols, 1) // n x K
	ls := tn.tensor_reshape(tn.tensor_log_softmax(block), {1, n * K, 1, 1})
	idx := make([]int, n, context.temp_allocator)
	for v, i in k {
		assert(v >= 0 && v < K, "lp_categorical_logit: a category outside 0 .. K-1")
		idx[i] = i * K + v
	}
	return gather(ls, idx)
}

lp_categorical_logit :: proc(k: []int, etas: []^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_categorical_logit_pointwise(k, etas))
}

// The ordered logistic (cumulative logit) model of bayes_glm's Ordinal
// family: categories k_i in 0 .. K-1 at linear predictors eta (1 x n) with
// increasing cutpoints c (1 x K-1), P(y ≤ k) = logistic(c_k - η). Stably:
// log P(y = k) = a + log(1 - e^{-(c_k - c_{k-1})}) - softplus(a) - softplus(b)
// with a = c_k - η, b = c_{k-1} - η, and -softplus(-a), -softplus(b) for the
// first and the last category.
lp_ordered_logistic_pointwise :: proc(k: []int, eta, cuts: ^tn.Tensor) -> ^tn.Tensor {
	n := eta.data.cols
	K1 := cuts.data.cols
	assert(len(k) == n, "lp_ordered_logistic: one category per value of eta")
	ta := context.temp_allocator
	first, last, mid := make([dynamic]int, ta), make([dynamic]int, ta), make([dynamic]int, ta)
	for v, i in k {
		assert(v >= 0 && v <= K1, "lp_ordered_logistic: a category outside 0 .. K-1")
		if v == 0 {append(&first, i)} else if v == K1 {append(&last, i)} else {append(&mid, i)}
	}
	parts := make([dynamic]^tn.Tensor, ta)
	order := make([dynamic]int, ta) // the row of each value of the concatenation
	cut_at :: proc(cuts: ^tn.Tensor, rows: []int, k: []int, shift: int) -> ^tn.Tensor {
		idx := make([]int, len(rows), context.temp_allocator)
		for r, i in rows {idx[i] = k[r] + shift}
		return gather(cuts, idx)
	}
	if len(first) > 0 {
		a := tn.tensor_sub(cut_at(cuts, first[:], k, 0), gather(eta, first[:]))
		append(&parts, tn.tensor_neg(tn.tensor_softplus(tn.tensor_neg(a))))
		append(&order, ..first[:])
	}
	if len(last) > 0 {
		b := tn.tensor_sub(cut_at(cuts, last[:], k, -1), gather(eta, last[:]))
		append(&parts, tn.tensor_neg(tn.tensor_softplus(b)))
		append(&order, ..last[:])
	}
	if len(mid) > 0 {
		ca, cb := cut_at(cuts, mid[:], k, 0), cut_at(cuts, mid[:], k, -1)
		e := gather(eta, mid[:])
		a, b := tn.tensor_sub(ca, e), tn.tensor_sub(cb, e)
		gap := tn.tensor_sub(ca, cb)
		one := const_fill(gap, 1, len(mid))
		t := tn.tensor_add(a, tn.tensor_log(tn.tensor_sub(one, tn.tensor_exp(tn.tensor_neg(gap)))))
		append(
			&parts,
			tn.tensor_sub(t, tn.tensor_add(tn.tensor_softplus(a), tn.tensor_softplus(b))),
		)
		append(&order, ..mid[:])
	}
	all := parts[0] if len(parts) == 1 else tn.tensor_concat(parts[:], 1)
	all = tn.tensor_reshape(all, {1, n, 1, 1})
	// back to the order of the rows
	inv := make([]int, n, ta)
	for r, pos in order {inv[r] = pos}
	return gather(all, inv)
}

lp_ordered_logistic :: proc(k: []int, eta, cuts: ^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_ordered_logistic_pointwise(k, eta, cuts))
}

// The log density of a finite mixture, Σ_i log Σ_k w_k p_k(y_i), from the
// log weights (1 x K, such as tensor_log of a Simplex parameter) and every
// component's pointwise log densities terms[k] (1 x n each, an
// lp_*_pointwise of the observations under component k). The sum over
// components is a log-sum-exp per observation (exact gradients, no
// overflow). The component parameters are not identified by the likelihood
// alone (label switching): order them, for instance by an Ordered mean.
lp_mixture :: proc(log_weights: ^tn.Tensor, terms: []^tn.Tensor) -> ^tn.Tensor {
	return tn.tensor_sum(lp_mixture_pointwise(log_weights, terms))
}

// log Σ_k w_k p_k(y_i) for every observation: a 1 x n row
lp_mixture_pointwise :: proc(log_weights: ^tn.Tensor, terms: []^tn.Tensor) -> ^tn.Tensor {
	k := len(terms)
	assert(
		k >= 1 && log_weights.data.rows == 1 && log_weights.data.cols == k,
		"lp_mixture: one row of terms per weight",
	)
	n := terms[0].data.cols
	for t in terms {
		assert(
			t.data.rows == 1 && t.data.cols == n,
			"lp_mixture: terms must be rows of equal length",
		)
	}
	// columns log w_k + terms[k] (n x 1), side by side as an n x K block
	cols := make([]^tn.Tensor, k, context.temp_allocator)
	for t, j in terms {
		wj := broadcast(tn.tensor_slice_cols(log_weights, j, 1), n)
		cols[j] = tn.tensor_transpose(tn.tensor_add(t, wj))
	}
	block := cols[0] if k == 1 else tn.tensor_concat(cols, 1)
	lse := tn.tensor_logsumexp_dim1(block, k) // n x 1
	return tn.tensor_reshape(lse, {1, n, 1, 1})
}

// The LKJ(eta) density of the Cholesky factor L (1 x d², row-major) of a
// correlation matrix, as lkj_cholesky_log_density
lp_lkj_cholesky :: proc(L: ^tn.Tensor, d: int, eta: f64) -> ^tn.Tensor {
	c := 0.0
	for k in 1 ..< d {
		dk := f64(d - k)
		b := eta + (dk - 1) / 2
		c -= (2 * eta - 2 + dk) * dk * math.LN2 + dk * st.log_beta(b, b)
	}
	lp := const_fill(L, c)
	for i in 1 ..< d {
		coef := f64(d - i - 1) + 2 * eta - 2
		if coef !=
		   0 {lp = tn.tensor_add(lp, tn.tensor_scale(tn.tensor_log(tn.tensor_slice_cols(L, i * d + i, 1)), coef))}
	}
	return lp
}

// ---------------------------------------------------------------------------
// latent Gaussian processes

// The n x n covariance sd² g(r) + jitter I of a Gaussian process at points
// with the pairwise distances dist (n x n, row-major, |x_i - x_j|; data),
// r = dist / length, for the kernels of gp.odin that depend on the distance
// alone: .Squared_Exponential, .Matern12, .Matern32 and .Matern52; sd and
// length are 1 x 1 tensors. With tensor_cholesky it gives a latent GP in a
// tensor model, non-centred as f = μ + L z with z ~ N(0, I):
//
//     L := tn.tensor_cholesky(by.tensor_gp_cov(.Squared_Exponential, dist, n, sd, length))
//     f := tn.tensor_add(by.broadcast(mu, n), tn.tensor_transpose(tn.tensor_matmul(L, tn.tensor_transpose(z))))
tensor_gp_cov :: proc(
	kernel: Gp_Kernel,
	dist: []f64,
	n: int,
	sd, length: ^tn.Tensor,
	jitter := 1e-8,
) -> ^tn.Tensor {
	assert(len(dist) == n * n, "tensor_gp_cov: dist is n x n")
	r := tn.tensor_div(const_matrix(sd, dist, n, n), _square(length, n))
	g: ^tn.Tensor
	#partial switch kernel {
	case .Squared_Exponential:
		g = tn.tensor_exp(tn.tensor_scale(_sq(r), -0.5))
	case .Matern12:
		g = tn.tensor_exp(tn.tensor_neg(r))
	case .Matern32:
		a := tn.tensor_scale(r, math.sqrt(3.0))
		g = tn.tensor_mul(tn.tensor_add(a, _ones(a, n)), tn.tensor_exp(tn.tensor_neg(a)))
	case .Matern52:
		a := tn.tensor_scale(r, math.sqrt(5.0))
		poly := tn.tensor_add(tn.tensor_add(a, _ones(a, n)), tn.tensor_scale(_sq(a), 1.0 / 3))
		g = tn.tensor_mul(poly, tn.tensor_exp(tn.tensor_neg(a)))
	case:
		panic("tensor_gp_cov: a kernel of the distance (squared exponential or Matérn)")
	}
	k := tn.tensor_mul(_square(_sq(sd), n), g)
	eye := make([]f64, n * n, context.temp_allocator)
	for i in 0 ..< n {eye[i * n + i] = jitter}
	return tn.tensor_add(k, const_matrix(sd, eye, n, n))
}

// a 1 x 1 tensor repeated over an n x n matrix
@(private = "file")
_square :: proc(a: ^tn.Tensor, n: int) -> ^tn.Tensor {
	return tn.tensor_matmul(
		tn.tensor_transpose(const_fill(a, 1, n)),
		tn.tensor_matmul(a, const_fill(a, 1, n)),
	)
}

// an n x n matrix of ones
@(private = "file")
_ones :: proc(like: ^tn.Tensor, n: int) -> ^tn.Tensor {
	v := make([]f64, n * n, context.temp_allocator)
	for &x in v {x = 1}
	return const_matrix(like, v, n, n)
}
