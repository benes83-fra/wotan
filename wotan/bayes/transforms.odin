package bayes

import w "../core"
import st "../stats"
import "core:math"
import "core:mem"
import "core:strings"

// Constrained parameters for log densities of your own. The samplers work
// on the whole real line; a parameter with a constraint (a standard
// deviation, a probability, a simplex of shares, a correlation matrix) is
// sampled as unconstrained values y and transformed, as in Stan:
//
//     value = T(y),   log p_y(y) = log p(T(y)) + log |det J_T(y)|
//
// A Param_Layout lists the parameters and their constraints and maps the
// sampler's vector x to the constrained values:
// - params_constrain gives the values and the log Jacobian, which belongs
//   in the log density;
// - params_gradient turns the gradient of the log density by the values
//   into the gradient by x, the Jacobian's own gradient included;
// - params_unconstrain maps values back to x, for initial values;
// - params_draws turns a Sample_Result into draws of the values.
// With tensor_log_density (tensor_density.odin) the transforms run inside
// the tensor graph and the tensor package differentiates them: all of this
// happens behind the scenes.

Constraint :: enum {
	Real, // y itself
	Positive, // e^y
	Lower, // lower + e^y
	Upper, // upper - e^y
	Interval, // lower + (upper - lower) logistic(y)
	Simplex, // size values ≥ 0 summing to 1, from size - 1 values (Stan's stick-breaking)
	Ordered, // increasing: y_0, y_0 + e^y_1, ...
	Positive_Ordered, // increasing and positive: e^y_0, e^y_0 + e^y_1, ...
	Cholesky_Corr, // the Cholesky factor of a size x size correlation matrix, from size(size-1)/2 values (Stan's)
	Cholesky_Cov, // a lower-triangular size x size matrix with positive diagonal: the Cholesky factor of a covariance matrix, from size(size+1)/2 values (the diagonal as logs)
}

// One parameter: a scalar (size 0 or 1) or a vector of size values; for
// Simplex the number of shares; for the Cholesky factors the dimension,
// whose values are the size x size matrix, row-major, zeros above the
// diagonal. lower and upper for Lower, Upper and Interval.
Param :: struct {
	name:         string,
	constraint:   Constraint,
	size:         int,
	lower, upper: f64,
}

// A parameter's place in x and in the values
Param_Slot :: struct {
	using param: Param,
	first:       int, // in x
	n_free:      int,
	value_first: int,
	n_values:    int,
}

Param_Layout :: struct {
	slots:     []Param_Slot,
	dim:       int, // unconstrained values: the sampler's dim
	n_values:  int,
	allocator: mem.Allocator,
}

param_layout_destroy :: proc(l: ^Param_Layout) {
	for s in l.slots {delete(s.name, l.allocator)}
	delete(l.slots, l.allocator)
	l^ = {}
}

// The layout of params (the names are copied). ok = false for a negative size, a simplex of fewer
// than 2 shares, bounds that are not finite or an empty interval.
param_layout :: proc(
	params: []Param,
	allocator := context.allocator,
) -> (
	l: Param_Layout,
	ok: bool,
) {
	l.slots = make([]Param_Slot, len(params), allocator)
	l.allocator = allocator
	for p, i in params {
		n := p.size if p.size > 0 else 1
		if p.size < 0 {
			param_layout_destroy(&l)
			return {}, false
		}
		s := Param_Slot {
			param       = p,
			first       = l.dim,
			value_first = l.n_values,
		}
		s.size = n
		s.name = strings.clone(p.name, allocator)
		l.slots[i] = s
		switch p.constraint {
		case .Real, .Positive, .Ordered, .Positive_Ordered:
			s.n_free, s.n_values = n, n
		case .Lower:
			s.n_free, s.n_values = n, n
			if !_finite1(p.lower) {param_layout_destroy(&l); return {}, false}
		case .Upper:
			s.n_free, s.n_values = n, n
			if !_finite1(p.upper) {param_layout_destroy(&l); return {}, false}
		case .Interval:
			s.n_free, s.n_values = n, n
			if !_finite1(p.lower) || !_finite1(p.upper) || !(p.lower < p.upper) {
				param_layout_destroy(&l)
				return {}, false
			}
		case .Simplex:
			if n < 2 {param_layout_destroy(&l); return {}, false}
			s.n_free, s.n_values = n - 1, n
		case .Cholesky_Corr:
			s.n_free, s.n_values = n * (n - 1) / 2, n * n
		case .Cholesky_Cov:
			s.n_free, s.n_values = n * (n + 1) / 2, n * n
		}
		l.slots[i] = s
		l.dim += s.n_free
		l.n_values += s.n_values
	}
	return l, true
}

// The index of the first value of the parameter named name, or -1
param_value_index :: proc(l: Param_Layout, name: string) -> int {
	for s in l.slots {if s.name == name {return s.value_first}}
	return -1
}

// the most partial derivatives _tf_slot lists for a slot
@(private)
_tf_max_entries :: proc(s: Param_Slot) -> int {return s.n_values * s.n_free + s.n_values}

// A partial derivative of a value by a coordinate of x
@(private)
_Tf_Entry :: struct {
	value, x: i32,
	d:        f64,
}

// The values of slot s from its y into v; the log Jacobian; with entries
// (not nil) the nonzero ∂v/∂y (indices within the slot), with dlogj (not
// nil, n_free) the gradient of the log Jacobian
@(private)
_tf_slot :: proc(
	s: ^Param_Slot,
	y: []f64,
	v: []f64,
	entries: ^[dynamic]_Tf_Entry,
	dlogj: []f64,
) -> f64 {
	n := s.size
	lj := 0.0
	add :: proc(e: ^[dynamic]_Tf_Entry, value, x: int, d: f64) {
		if e != nil {append(e, _Tf_Entry{i32(value), i32(x), d})}
	}
	switch s.constraint {
	case .Real:
		for k in 0 ..< n {
			v[k] = y[k]
			add(entries, k, k, 1)
		}
	case .Positive, .Lower, .Upper:
		for k in 0 ..< n {
			e := math.exp(y[k])
			switch s.constraint {
			case .Lower:
				v[k] = s.lower + e
			case .Upper:
				v[k] = s.upper - e
			case .Positive,
			     .Real,
			     .Interval,
			     .Simplex,
			     .Ordered,
			     .Positive_Ordered,
			     .Cholesky_Corr,
			     .Cholesky_Cov:
				v[k] = e
			}
			lj += y[k]
			if dlogj != nil {dlogj[k] = 1}
			add(entries, k, k, -e if s.constraint == .Upper else e)
		}
	case .Interval:
		wd := s.upper - s.lower
		for k in 0 ..< n {
			z := _sigmoid(y[k])
			v[k] = s.lower + wd * z
			// log(wd z (1 - z)) = log wd - log(1 + e^-y) - log(1 + e^y)
			lj += math.ln(wd) - st.log1pexp(-y[k]) - st.log1pexp(y[k])
			if dlogj != nil {dlogj[k] = 1 - 2 * z}
			add(entries, k, k, wd * z * (1 - z))
		}
	case .Ordered, .Positive_Ordered:
		acc := 0.0
		for k in 0 ..< n {
			if k == 0 && s.constraint == .Ordered {
				acc = y[0]
				add(entries, 0, 0, 1)
			} else {
				e := math.exp(y[k])
				acc += e
				lj += y[k]
				if dlogj != nil {dlogj[k] = 1}
			}
			v[k] = acc
			// v_k depends on y_0 .. y_k
			if k > 0 || s.constraint == .Positive_Ordered {
				for j in 0 ..= k {
					dj := 1.0 if (j == 0 && s.constraint == .Ordered) else math.exp(y[j])
					add(entries, k, j, dj)
				}
			}
		}
	case .Simplex:
		// stick-breaking: z_k = logistic(y_k - log(K - k - 1)), v_k = stick z_k
		K := n
		w.TEMP_GUARD()
		zs := make([]f64, K - 1, context.temp_allocator)
		stick := 1.0
		for k in 0 ..< K - 1 {
			u := y[k] - math.ln(f64(K - k - 1))
			z := _sigmoid(u)
			zs[k] = z
			v[k] = stick * z
			lj += math.ln(stick) - st.log1pexp(-u) - st.log1pexp(u)
			if entries != nil {
				add(entries, k, k, stick * z * (1 - z))
				for j in 0 ..< k {add(entries, k, j, -z * stick * zs[j])}
			}
			stick -= v[k]
		}
		v[K - 1] = stick
		if entries != nil {for j in 0 ..< K - 1 {add(entries, K - 1, j, -stick * zs[j])}}
		if dlogj != nil {
			for j in 0 ..< K - 1 {dlogj[j] = 1 - 2 * zs[j] - f64(K - 2 - j) * zs[j]}
		}
	case .Cholesky_Corr:
		K := n * (n - 1) / 2
		w.TEMP_GUARD()
		dL := make([]f64, K * n * n, context.temp_allocator) if entries != nil else nil
		lj = _cholesky_corr_constrain(y[:K], n, v[:n * n], dL, dlogj)
		if entries != nil {
			for q in 0 ..< K {
				for e in 0 ..< n * n {if dL[q * n * n + e] != 0 {add(entries, e, q, dL[q * n * n + e])}}
			}
		}
	case .Cholesky_Cov:
		for &x in v[:n * n] {x = 0}
		kk := 0
		for i in 0 ..< n {
			for j in 0 ..= i {
				if i == j {
					e := math.exp(y[kk])
					v[i * n + j] = e
					lj += y[kk]
					if dlogj != nil {dlogj[kk] = 1}
					add(entries, i * n + j, kk, e)
				} else {
					v[i * n + j] = y[kk]
					if dlogj != nil {dlogj[kk] = 0}
					add(entries, i * n + j, kk, 1)
				}
				kk += 1
			}
		}
	}
	return lj
}

// The constrained values (layout.n_values) at the sampler's x
// (layout.dim), and the log Jacobian to add to the log density
params_constrain :: proc(l: Param_Layout, x: []f64, values: []f64) -> (log_jacobian: f64) {
	assert(len(x) == l.dim && len(values) == l.n_values, "params_constrain: sizes")
	for &s in l.slots {
		log_jacobian += _tf_slot(
			&s,
			x[s.first:s.first + s.n_free],
			values[s.value_first:s.value_first + s.n_values],
			nil,
			nil,
		)
	}
	return
}

// The gradient by x of log p(values(x)) + log Jacobian, from dvalues, the
// gradient of log p by the values: grad = Jᵀ dvalues + ∇ log Jacobian
// (assigned, not added)
params_gradient :: proc(l: Param_Layout, x: []f64, dvalues: []f64, grad: []f64) {
	assert(
		len(x) == l.dim && len(dvalues) == l.n_values && len(grad) == l.dim,
		"params_gradient: sizes",
	)
	w.TEMP_GUARD()
	v := make([]f64, l.n_values, context.temp_allocator)
	e := make([dynamic]_Tf_Entry, 0, 64, context.temp_allocator)
	for &s in l.slots {
		clear(&e)
		reserve(&e, _tf_max_entries(s)) // no growth inside _tf_slot's scratch scope
		g := grad[s.first:s.first + s.n_free]
		for &v in g {v = 0}
		_tf_slot(
			&s,
			x[s.first:s.first + s.n_free],
			v[s.value_first:s.value_first + s.n_values],
			&e,
			g,
		)
		for en in e {g[en.x] += en.d * dvalues[s.value_first + int(en.value)]}
	}
}

// The sampler's x for the constrained values: the inverse of
// params_constrain, for initial values. ok = false for values outside
// their constraint (a non-positive scale, values not increasing, shares not
// positive or not summing to 1 within 1e-8, a factor that is not a valid
// Cholesky factor).
params_unconstrain :: proc(l: Param_Layout, values: []f64, x: []f64) -> (ok: bool) {
	assert(len(x) == l.dim && len(values) == l.n_values, "params_unconstrain: sizes")
	for s in l.slots {
		v := values[s.value_first:s.value_first + s.n_values]
		y := x[s.first:s.first + s.n_free]
		n := s.size
		switch s.constraint {
		case .Real:
			copy(y, v)
		case .Positive:
			for k in 0 ..< n {if !(v[k] > 0) {return}; y[k] = math.ln(v[k])}
		case .Lower:
			for k in 0 ..< n {if !(v[k] > s.lower) {return}; y[k] = math.ln(v[k] - s.lower)}
		case .Upper:
			for k in 0 ..< n {if !(v[k] < s.upper) {return}; y[k] = math.ln(s.upper - v[k])}
		case .Interval:
			for k in 0 ..< n {
				if !(v[k] > s.lower && v[k] < s.upper) {return}
				z := (v[k] - s.lower) / (s.upper - s.lower)
				y[k] = math.ln(z / (1 - z))
			}
		case .Ordered, .Positive_Ordered:
			for k in 0 ..< n {
				if k == 0 {
					if s.constraint == .Ordered {
						y[0] = v[0]
					} else {
						if !(v[0] > 0) {return}
						y[0] = math.ln(v[0])
					}
				} else {
					if !(v[k] > v[k - 1]) {return}
					y[k] = math.ln(v[k] - v[k - 1])
				}
			}
		case .Simplex:
			t := 0.0
			for p in v {
				if !(p > 0) {return}
				t += p
			}
			if !(abs(t - 1) <= 1e-8) {return}
			stick := 1.0
			for k in 0 ..< n - 1 {
				z := v[k] / stick
				if !(z > 0 && z < 1) {return}
				y[k] = math.ln(z / (1 - z)) + math.ln(f64(n - k - 1))
				stick -= v[k]
			}
		case .Cholesky_Corr:
			kk := 0
			for i in 1 ..< n {
				S := 0.0
				for j in 0 ..< i {
					z := v[i * n + j] / math.sqrt(1 - S)
					if !(abs(z) < 1) {return}
					y[kk] = math.atanh(z)
					S += v[i * n + j] * v[i * n + j]
					kk += 1
				}
				if !(abs(S + v[i * n + i] * v[i * n + i] - 1) <= 1e-8) {return}
			}
		case .Cholesky_Cov:
			kk := 0
			for i in 0 ..< n {
				for j in 0 ..= i {
					if i == j {
						if !(v[i * n + i] > 0) {return}
						y[kk] = math.ln(v[i * n + i])
					} else {
						y[kk] = v[i * n + j]
					}
					kk += 1
				}
			}
		}
	}
	return true
}

// The draws of the constrained values: a Sample_Result with dim =
// layout.n_values and the chains and draws of r (only samples is set; free
// it with sample_result_destroy), ready for sample_summary
params_draws :: proc(
	l: Param_Layout,
	r: Sample_Result,
	allocator := context.allocator,
) -> Sample_Result {
	S := r.chains * r.draws
	out := Sample_Result {
		dim       = l.n_values,
		chains    = r.chains,
		draws     = r.draws,
		samples   = make([]f64, S * l.n_values, allocator),
		allocator = allocator,
	}
	for s in 0 ..< S {
		params_constrain(
			l,
			r.samples[s * r.dim:(s + 1) * r.dim],
			out.samples[s * l.n_values:(s + 1) * l.n_values],
		)
	}
	return out
}
