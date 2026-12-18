package bayes

import w "../core"
import la "../linalg"
import "../util"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:slice"

// Sparse GP regression through M inducing inputs z_1 .. z_M (Quiñonero-
// Candela and Rasmussen 2005; Titsias 2009). The function values u = f(Z)
// summarize f: Q = K_fu K_uu⁻¹ K_uf replaces the n x n kernel matrix, and
// the cost of the likelihood, its gradient and the predictions falls from
// O(n³) to O(n M²).
//
// - VFE (variational free energy, Titsias): the likelihood is the lower
//   bound log N(y | 0, Q + σ²I) - tr(K - Q) / (2σ²) on the exact log
//   marginal likelihood. Maximizing it fits the hyperparameters and the
//   inducing inputs towards the exact GP; the gap closes as Z covers the
//   data. The predictions are those of the variational posterior of u.
// - FITC (fully independent training conditional, Snelson and Ghahramani
//   2006): an exact model of its own, with covariance Q + diag(K - Q) + σ²I,
//   so the variance of every point is kept exactly. Its likelihood is that
//   model's, not a bound; it can fit the noise too small (Bauer et al. 2016).
//
// The mean basis works as for the exact GP (REML). Both reduce to the exact
// GP when the inducing inputs are the distinct data inputs.

// How a regression model computes its likelihood
Gp_Approx :: enum {
	Exact,
	VFE, // Titsias' variational bound
	FITC, // fully independent training conditional
}

// Inducing inputs by k-means (k-means++ starts, then Lloyd's iterations) on
// the inputs scaled by their sds, from a fixed seed so that the model does
// not depend on the random state; at most the number of distinct inputs (all
// of them when M reaches it).
@(private)
_gp_kmeans :: proc(x: []f64, n, d, M: int, allocator: mem.Allocator) -> []f64 {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	// the distinct rows, in lexicographic order
	Rows :: struct {
		x: []f64,
		d: int,
	}
	rows := Rows{x, d}
	idx := make([]int, n, ta)
	for i in 0 ..< n {idx[i] = i}
	context.user_ptr = &rows
	less :: proc(a, b: int) -> bool {
		r := (^Rows)(context.user_ptr)
		for k in 0 ..< r.d {
			va, vb := r.x[a * r.d + k], r.x[b * r.d + k]
			if va != vb {return va < vb}
		}
		return false
	}
	slice.sort_by(idx, less)
	uniq := make([dynamic]int, 0, n, ta)
	for i in idx {
		if len(uniq) > 0 && !less(uniq[len(uniq) - 1], i) {continue}
		append(&uniq, i)
	}
	nu := len(uniq)
	if M >= nu {
		out := make([]f64, nu * d, allocator)
		for i, r in uniq {copy(out[r * d:][:d], x[i * d:][:d])}
		return out
	}
	// scaled distinct points (k-means on the distinct rows: ties do not pull)
	sd := make([]f64, d, ta)
	for k in 0 ..< d {
		mu, ss := 0.0, 0.0
		for i in 0 ..< n {mu += x[i * d + k]}
		mu /= f64(n)
		for i in 0 ..< n {ss += (x[i * d + k] - mu) * (x[i * d + k] - mu)}
		sd[k] = math.sqrt(ss / f64(n))
		if !(sd[k] > 0) {sd[k] = 1}
	}
	p := make([]f64, nu * d, ta)
	for i, r in uniq {for k in 0 ..< d {p[r * d + k] = x[i * d + k] / sd[k]}}
	dist2 :: proc(a, b: []f64) -> f64 {
		s := 0.0
		for v, k in a {e := v - b[k]; s += e * e}
		return s
	}
	state := rand.create(0x6b6d65616e73)
	gen := rand.default_random_generator(&state)
	c := make([]f64, M * d, ta)
	near := make([]f64, nu, ta)
	first := rand.int_max(nu, gen)
	copy(c[:d], p[first * d:][:d])
	for i in 0 ..< nu {near[i] = dist2(p[i * d:][:d], c[:d])}
	for j in 1 ..< M {
		tot := 0.0
		for v in near {tot += v}
		pick := nu - 1
		if tot > 0 {
			u := rand.float64(gen) * tot
			for v, i in near {
				u -= v
				if u < 0 {pick = i; break}
			}
		}
		copy(c[j * d:][:d], p[pick * d:][:d])
		for i in 0 ..< nu {near[i] = min(near[i], dist2(p[i * d:][:d], c[j * d:][:d]))}
	}
	assign := make([]int, nu, ta)
	for &a in assign {a = -1}
	cnt := make([]int, M, ta)
	for iter in 0 ..< 100 {
		changed := false
		for i in 0 ..< nu {
			best, bd := 0, math.INF_F64
			for j in 0 ..< M {
				dv := dist2(p[i * d:][:d], c[j * d:][:d])
				if dv < bd {best, bd = j, dv}
			}
			if assign[i] != best {assign[i] = best; changed = true}
			near[i] = bd
		}
		if !changed && iter > 0 {break}
		for &v in c {v = 0}
		for &v in cnt {v = 0}
		for i in 0 ..< nu {
			j := assign[i]
			cnt[j] += 1
			for k in 0 ..< d {c[j * d + k] += p[i * d + k]}
		}
		for j in 0 ..< M {
			if cnt[j] > 0 {
				for k in 0 ..< d {c[j * d + k] /= f64(cnt[j])}
				continue
			}
			// an empty cluster takes the point farthest from its centre
			far := 0
			for i in 0 ..< nu {if near[i] > near[far] {far = i}}
			copy(c[j * d:][:d], p[far * d:][:d])
			near[far] = 0
		}
	}
	out := make([]f64, M * d, allocator)
	for j in 0 ..< M {for k in 0 ..< d {out[j * d + k] = c[j * d + k] * sd[k]}}
	return out
}

// The pieces of the sparse likelihood at θ and Z (temp)
@(private = "file")
_Gps_State :: struct {
	M:      int,
	Lu:     []f64, // M x M factor of K_uu + jitter I
	At:     []f64, // n x M: rows a_i = Lu⁻¹ k_u(x_i)
	As:     []f64, // M x n: a_ui / √Λ_i
	kd:     []f64, // k(x_i, x_i)
	lam:    []f64, // Λ: σ² (VFE) or k_ii - q_ii + σ² (FITC)
	LB:     []f64, // M x M factor of B = I + Σ a_i a_iᵀ / Λ_i
	alpha:  []f64, // P y = C⁻¹ (y - H β̂), C = Q + Λ
	beta:   []f64, // β̂
	la:     []f64, // factor of Hᵀ C⁻¹ H
	cih:    []f64, // C⁻¹ H, n x m
	trace:  f64, // VFE: Σ (k_ii - q_ii) / (2σ²)
	loglik: f64,
	ok:     bool,
}

// The work of the likelihood and its gradient is split into rows (one data
// point or one inducing input each, written by one task) and fixed chunks of
// data points whose sums are added in chunk order, so the results do not
// depend on the number of threads.
@(private = "file")
GPS_CHUNKS :: 64

@(private = "file")
_Gps_Job :: struct {
	m:                  ^Gp_Model,
	s:                  ^_Gps_State,
	ev, z:              []f64,
	rr:                 []f64, // k_ii - q_ii
	// gradient
	Wt, Et, Wm, Em, Vm: []f64,
	WE, WV, Wa:         []f64,
	gii, Dt, Dm, Kuu:   []f64,
	cfac:               []f64, // c_i
	cg, cz, cdk, cda:   []f64, // per chunk: θ and z sums, scratch
	want_g, want_z:     bool,
}

// rows a_i = Lu⁻¹ k_u(x_i), k_ii and k_ii - q_ii
@(private = "file")
_gps_rows_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	m, s := jb.m, jb.s
	d, M := m.d, s.M
	for i in begin ..< end {
		xi := m.x[i * d:][:d]
		a := s.At[i * M:][:M]
		for u in 0 ..< M {a[u] = _gp_k(m, jb.ev, jb.z[u * d:][:d], xi, nil)}
		la.lower_solve(s.Lu, M, a)
		s.kd[i] = _gp_k(m, jb.ev, xi, xi, nil)
		jb.rr[i] = s.kd[i] - la.dot_simd(a, a)
	}
}

// B = I + Σ a_i a_iᵀ / Λ_i, row u (lower triangle)
@(private = "file")
_gps_b_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	s := jb.s
	n, M := jb.m.n, s.M
	for u in begin ..< end {
		au := s.As[u * n:][:n]
		for v in 0 ..= u {s.LB[u * M + v] = la.dot_simd(au, s.As[v * n:][:n]) + (1 if u == v else 0)}
	}
}

// C⁻¹ v in place: v/Λ - Λ⁻¹ Aᵀ B⁻¹ A Λ⁻¹ v
@(private = "file")
_gps_cinv :: proc(s: ^_Gps_State, v: []f64) {
	M := s.M
	n := len(v)
	t := make([]f64, M, context.temp_allocator)
	vs := make([]f64, n, context.temp_allocator)
	for e, i in v {vs[i] = e / math.sqrt(s.lam[i])}
	for u in 0 ..< M {t[u] = la.dot_simd(s.As[u * n:][:n], vs)}
	la.chol_solve(s.LB, M, t)
	for &e, i in v {e = (e - la.dot_simd(s.At[i * M:][:M], t)) / s.lam[i]}
}

@(private = "file")
_gps_state :: proc(m: ^Gp_Model, th: []f64, z: []f64) -> (s: _Gps_State) {
	ev := _gp_ev(th)
	n, d, mb := m.n, m.d, m.m
	M := len(z) / d
	s.M = M
	ta := context.temp_allocator
	s.loglik = math.NEG_INF_F64
	s.Lu = make([]f64, M * M, ta)
	for u in 0 ..< M {
		for v in 0 ..= u {s.Lu[u * M + v] = _gp_k(m, ev, z[u * d:][:d], z[v * d:][:d], nil)}
		s.Lu[u * M + u] += m.jitter
	}
	if !la.chol_factor(s.Lu, M) {return}
	s.At = make([]f64, n * M, ta)
	s.kd = make([]f64, n, ta)
	s.lam = make([]f64, n, ta)
	jb := _Gps_Job {
		m  = m,
		s  = &s,
		ev = ev,
		z  = z,
		rr = make([]f64, n, ta),
	}
	util.parallel_for(n, &jb, _gps_rows_body)
	noise := math.exp(2 * th[0])
	tr := 0.0
	for i in 0 ..< n {
		if m.approx == .FITC {
			s.lam[i] = max(jb.rr[i], 0) + noise
		} else {
			s.lam[i] = noise
			tr += jb.rr[i]
		}
	}
	s.trace = tr / (2 * noise)
	s.As = make([]f64, M * n, ta)
	for i in 0 ..< n {
		sl := 1 / math.sqrt(s.lam[i])
		for u in 0 ..< M {s.As[u * n + i] = s.At[i * M + u] * sl}
	}
	s.LB = make([]f64, M * M, ta)
	util.parallel_for(M, &jb, _gps_b_body)
	if !la.chol_factor(s.LB, M) {return}
	half_log_det := 0.0
	for u in 0 ..< M {half_log_det += math.ln(s.LB[u * M + u])}
	for v in s.lam {half_log_det += 0.5 * math.ln(v)}
	s.alpha = make([]f64, n, ta)
	copy(s.alpha, m.y)
	_gps_cinv(&s, s.alpha)
	if mb > 0 {
		s.cih = make([]f64, n * mb, ta)
		col := make([]f64, n, ta)
		for c in 0 ..< mb {
			for i in 0 ..< n {col[i] = m.h[i * mb + c]}
			_gps_cinv(&s, col)
			for i in 0 ..< n {s.cih[i * mb + c] = col[i]}
		}
		s.la = make([]f64, mb * mb, ta)
		s.beta = make([]f64, mb, ta)
		for a in 0 ..< mb {
			for b in 0 ..= a {
				acc := 0.0
				for i in 0 ..< n {acc += m.h[i * mb + a] * s.cih[i * mb + b]}
				s.la[a * mb + b] = acc
			}
			acc := 0.0
			for i in 0 ..< n {acc += s.cih[i * mb + a] * m.y[i]}
			s.beta[a] = acc
		}
		if !la.chol_factor(s.la, mb) {return}
		la.chol_solve(s.la, mb, s.beta)
		for c in 0 ..< mb {half_log_det += math.ln(s.la[c * mb + c])}
		for i in 0 ..< n {for c in 0 ..< mb {s.alpha[i] -= s.cih[i * mb + c] * s.beta[c]}}
	}
	ypy := 0.0
	for i in 0 ..< n {ypy += m.y[i] * s.alpha[i]}
	s.loglik = -0.5 * ypy - half_log_det - 0.5 * f64(n - mb) * math.ln(2 * math.PI) - s.trace
	s.ok = _finite1(s.loglik)
	if !s.ok {s.loglik = math.NEG_INF_F64}
	return
}

// rows w_i = Lu⁻ᵀ a_i and e_i = LB⁻¹ a_i / Λ_i
@(private = "file")
_gps_we_rows_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	s := jb.s
	M := s.M
	for i in begin ..< end {
		wi := jb.Wt[i * M:][:M]
		copy(wi, s.At[i * M:][:M])
		la.lower_t_solve(s.Lu, M, wi)
		ei := jb.Et[i * M:][:M]
		copy(ei, s.At[i * M:][:M])
		la.lower_solve(s.LB, M, ei)
		for &e in ei {e /= s.lam[i]}
	}
}

// W Eᵀ, W V and W α, row u
@(private = "file")
_gps_we_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	s := jb.s
	n, mb, M := jb.m.n, jb.m.m, s.M
	for u in begin ..< end {
		wu := jb.Wm[u * n:][:n]
		for v in 0 ..< M {jb.WE[u * M + v] = la.dot_simd(wu, jb.Em[v * n:][:n])}
		for c in 0 ..< mb {jb.WV[u * mb + c] = la.dot_simd(wu, jb.Vm[c * n:][:n])}
		jb.Wa[u] = la.dot_simd(wu, s.alpha)
	}
}

// per data point: G_ii and d_i = (W G)[:, i] - c_i w_i (K̄_uf[:, i] = 2 d_i)
@(private = "file")
_gps_d_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	m, s := jb.m, jb.s
	mb, M := m.m, s.M
	noise := s.lam[0] if m.approx == .VFE else 0
	for i in begin ..< end {
		wi := jb.Wt[i * M:][:M]
		ei := jb.Et[i * M:][:M]
		pii := 1 / s.lam[i] - la.dot_simd(ei, ei)
		for c in 0 ..< mb {pii -= jb.Vm[c * m.n + i] * jb.Vm[c * m.n + i]}
		gii := 0.5 * (s.alpha[i] * s.alpha[i] - pii)
		jb.gii[i] = gii
		ci := gii if m.approx == .FITC else -1 / (2 * noise)
		jb.cfac[i] = ci
		di := jb.Dt[i * M:][:M]
		for u in 0 ..< M {
			// (W P)[:, i] = w_i / Λ_i - (W Eᵀ) e_i - (W V) v_i
			wp := wi[u] / s.lam[i] - la.dot_simd(jb.WE[u * M:][:M], ei)
			for c in 0 ..< mb {wp -= jb.WV[u * mb + c] * jb.Vm[c * m.n + i]}
			di[u] = 0.5 * (jb.Wa[u] * s.alpha[i] - wp) - ci * wi[u]
		}
	}
}

// K̄_uu row u = -Σ_i d_i[u] w_iᵀ
@(private = "file")
_gps_kuu_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	n, M := jb.m.n, jb.s.M
	for u in begin ..< end {
		du := jb.Dm[u * n:][:n]
		for v in 0 ..< M {jb.Kuu[u * M + v] = -la.dot_simd(du, jb.Wm[v * n:][:n])}
	}
}

// the chain through k(z_u, x_i) and k(x_i, x_i), per chunk of data points
@(private = "file")
_gps_chain_body :: proc(data: rawptr, begin, end: int) {
	jb := (^_Gps_Job)(data)
	m, s := jb.m, jb.s
	n, d, M, dim := m.n, m.d, s.M, m.dim
	for c in begin ..< end {
		g := jb.cg[c * dim:][:dim]
		gz := jb.cz[c * M * d:][:M * d]
		dk := jb.cdk[c * dim:][:dim]
		da := jb.cda[c * d:][:d]
		for &v in g {v = 0}
		for &v in gz {v = 0}
		dkp: []f64
		if jb.want_g {dkp = dk}
		dap: []f64
		if jb.want_z {dap = da}
		for i in c * n / GPS_CHUNKS ..< (c + 1) * n / GPS_CHUNKS {
			xi := m.x[i * d:][:d]
			di := jb.Dt[i * M:][:M]
			for u in 0 ..< M {
				if jb.want_z {for &e in da {e = 0}}
				_gp_k(m, jb.ev, jb.z[u * d:][:d], xi, dkp, dap)
				kb := 2 * di[u]
				if jb.want_g {for q in 1 ..< dim {g[q] += kb * dk[q]}}
				if jb.want_z {for k in 0 ..< d {gz[u * d + k] += kb * da[k]}}
			}
			if jb.want_g {
				_gp_k(m, jb.ev, xi, xi, dk)
				for q in 1 ..< dim {g[q] += jb.cfac[i] * dk[q]}
			}
		}
	}
}

// The sparse log likelihood at θ and the inducing inputs z, with its
// gradients by θ (grad) and by z (gz) when not nil. Through the adjoints of
// K_uf, K_uu and diag K: with G = ½(ααᵀ - P) the adjoint of C, W = K_uu⁻¹
// K_uf and the FITC or VFE corrections c_i (G_ii or -1/(2σ²)),
//   K̄_uf[:, i] = 2 (W G)[:, i] - 2 c_i w_i,  K̄_uu = -Σ_i ((W G)[:, i] - c_i w_i) w_iᵀ,
//   k̄_ii = c_i,  σ̄² = Σ G_ii (+ trace / σ² for VFE).
// Callers hold a TEMP_GUARD.
@(private)
_gps_loglik :: proc(m: ^Gp_Model, th: []f64, z: []f64, grad: []f64, gz: []f64) -> f64 {
	s := _gps_state(m, th, z)
	if !s.ok {
		if grad != nil {for &g in grad {g = 0}}
		if gz != nil {for &g in gz {g = 0}}
		return math.NEG_INF_F64
	}
	if grad == nil && gz == nil {return s.loglik}
	n, d, mb, M := m.n, m.d, m.m, s.M
	ta := context.temp_allocator
	noise := math.exp(2 * th[0])
	jb := _Gps_Job {
		m      = m,
		s      = &s,
		ev     = _gp_ev(th),
		z      = z,
		Wt     = make([]f64, n * M, ta),
		Et     = make([]f64, n * M, ta),
		Wm     = make([]f64, M * n, ta),
		Em     = make([]f64, M * n, ta),
		WE     = make([]f64, M * M, ta),
		WV     = make([]f64, M * max(mb, 1), ta),
		Wa     = make([]f64, M, ta),
		gii    = make([]f64, n, ta),
		cfac   = make([]f64, n, ta),
		Dt     = make([]f64, n * M, ta),
		Dm     = make([]f64, M * n, ta),
		Kuu    = make([]f64, M * M, ta),
		want_g = grad != nil,
		want_z = gz != nil,
	}
	util.parallel_for(n, &jb, _gps_we_rows_body)
	for i in 0 ..< n {
		for u in 0 ..< M {
			jb.Wm[u * n + i] = jb.Wt[i * M + u]
			jb.Em[u * n + i] = jb.Et[i * M + u]
		}
	}
	// REML: P = C⁻¹ - V Vᵀ with rows v_i = L_A⁻¹ (C⁻¹H)_i, kept as m x n
	if mb > 0 {
		jb.Vm = make([]f64, mb * n, ta)
		v := make([]f64, mb, ta)
		for i in 0 ..< n {
			copy(v, s.cih[i * mb:][:mb])
			la.lower_solve(s.la, mb, v)
			for c in 0 ..< mb {jb.Vm[c * n + i] = v[c]}
		}
	}
	util.parallel_for(M, &jb, _gps_we_body)
	util.parallel_for(n, &jb, _gps_d_body)
	for i in 0 ..< n {for u in 0 ..< M {jb.Dm[u * n + i] = jb.Dt[i * M + u]}}
	util.parallel_for(M, &jb, _gps_kuu_body)
	for u in 0 ..< M {
		for v in 0 ..< u {
			a := 0.5 * (jb.Kuu[u * M + v] + jb.Kuu[v * M + u])
			jb.Kuu[u * M + v], jb.Kuu[v * M + u] = a, a
		}
	}
	sbar := 0.0
	for v in jb.gii {sbar += v}
	if m.approx == .VFE {sbar += s.trace / noise}
	// chain to θ and z through the kernel's derivatives
	jb.cg = make([]f64, GPS_CHUNKS * m.dim, ta)
	jb.cz = make([]f64, GPS_CHUNKS * M * d, ta)
	jb.cdk = make([]f64, GPS_CHUNKS * m.dim, ta)
	jb.cda = make([]f64, GPS_CHUNKS * d, ta)
	util.parallel_for(GPS_CHUNKS, &jb, _gps_chain_body)
	if grad != nil {for &g in grad {g = 0}}
	if gz != nil {for &g in gz {g = 0}}
	for c in 0 ..< GPS_CHUNKS {
		if grad != nil {for q in 1 ..< m.dim {grad[q] += jb.cg[c * m.dim + q]}}
		if gz != nil {for k in 0 ..< M * d {gz[k] += jb.cz[c * M * d + k]}}
	}
	dk := make([]f64, m.dim, ta)
	da := make([]f64, d, ta)
	for u in 0 ..< M {
		zu := z[u * d:][:d]
		for v in 0 ..< M {
			// θ: the lower triangle; z: every entry, ∂K_uv/∂z_u = ∂k(z_u, z_v)/∂a
			// from both K_uv and K_vu (2 ∂a on the diagonal)
			need_g := grad != nil && v <= u
			if !need_g && gz == nil {continue}
			if gz != nil {for &e in da {e = 0}}
			_gp_k(m, jb.ev, zu, z[v * d:][:d], dk if need_g else nil, da if gz != nil else nil)
			if need_g {
				wgt := jb.Kuu[u * M + v] * (1 if u == v else 2)
				for q in 1 ..< m.dim {grad[q] += wgt * dk[q]}
			}
			if gz != nil {for k in 0 ..< d {gz[u * d + k] += 2 * jb.Kuu[u * M + v] * da[k]}}
		}
	}
	if grad != nil {grad[0] = sbar * 2 * noise}
	return s.loglik
}

// The predictions of a sparse model (gp_predict): with a*_ = Lu⁻¹ k_u(x*),
// mean = h*ᵀβ̂ + a*ᵀ A α and Cov(f*_a, f*_b) = k(a, b) - a*_aᵀ a*_b +
// (LB⁻¹ a*_a)ᵀ (LB⁻¹ a*_b) + R_aᵀ (Hᵀ C⁻¹ H)⁻¹ R_b with R = h* - (C⁻¹ H)ᵀ Q_f*.
@(private)
_gps_predict :: proc(
	m: ^Gp_Model,
	th: []f64,
	xs: []f64,
	basis_new: []f64,
	full_cov: bool,
	allocator: mem.Allocator,
) -> (
	p: Gp_Prediction,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	s := _gps_state(m, th, m.inducing)
	if !s.ok {return}
	ev := _gp_ev(th)
	n, d, mb, M := m.n, m.d, m.m, s.M
	k := len(xs) / d
	z := m.inducing
	// A α (M) and A C⁻¹ H (M x m)
	aa := make([]f64, M, ta)
	ah := make([]f64, M * max(mb, 1), ta)
	for i in 0 ..< n {
		a := s.At[i * M:][:M]
		for u in 0 ..< M {
			aa[u] += a[u] * s.alpha[i]
			for c in 0 ..< mb {ah[u * mb + c] += a[u] * s.cih[i * mb + c]}
		}
	}
	as_ := make([]f64, k * M, ta) // a*
	bs := make([]f64, k * M, ta) // LB⁻¹ a*
	hs := make([]f64, k * max(mb, 1), ta)
	if mb > 0 {_gp_basis(m, xs, k, basis_new, hs)}
	p.allocator = allocator
	p.mean = make([]f64, k, allocator)
	p.var_f = make([]f64, k, allocator)
	for a in 0 ..< k {
		xa := xs[a * d:][:d]
		ar := as_[a * M:][:M]
		for u in 0 ..< M {ar[u] = _gp_k(m, ev, z[u * d:][:d], xa, nil)}
		la.lower_solve(s.Lu, M, ar)
		br := bs[a * M:][:M]
		copy(br, ar)
		la.lower_solve(s.LB, M, br)
		mu := la.dot_simd(ar, aa)
		for c in 0 ..< mb {mu += hs[a * mb + c] * s.beta[c]}
		p.mean[a] = mu
		if mb > 0 {
			// R = h* - (A C⁻¹ H)ᵀ a*, kept as L_A⁻¹ R
			r := hs[a * mb:][:mb]
			for c in 0 ..< mb {
				acc := 0.0
				for u in 0 ..< M {acc += ah[u * mb + c] * ar[u]}
				r[c] -= acc
			}
			la.lower_solve(s.la, mb, r)
		}
	}
	if full_cov {p.cov = make([]f64, k * k, allocator)}
	for a in 0 ..< k {
		for b in 0 ..= a {
			if b != a && !full_cov {continue}
			acc := _gp_k(m, ev, xs[a * d:][:d], xs[b * d:][:d], nil)
			acc -= la.dot_simd(as_[a * M:][:M], as_[b * M:][:M])
			acc += la.dot_simd(bs[a * M:][:M], bs[b * M:][:M])
			for c in 0 ..< mb {acc += hs[a * mb + c] * hs[b * mb + c]}
			if a == b {p.var_f[a] = acc}
			if full_cov {p.cov[a * k + b], p.cov[b * k + a] = acc, acc}
		}
	}
	p.var_y = make([]f64, k, allocator)
	noise := math.exp(2 * th[0])
	for a in 0 ..< k {p.var_y[a] = p.var_f[a] + noise}
	return p, true
}
