package stats

import w "../core"
import la "../linalg"
import "core:math"

// Rotation of a loading matrix (principal components or factors) towards
// simple structure. The orthogonal rotations maximise the orthomax
// criterion Σ_j [Σ_i λ_ij⁴ - (γ/p) (Σ_i λ_ij²)²] by R's SVD algorithm
// (stats::varimax): the rotation T is replaced by the polar factor U Vᵀ
// of B = Λᵀ (Z³ - (γ/p) Z diag(Σ_i z_ij²)), Z = Λ T, until the criterion's
// increase falls below eps. The loadings settle to about sqrt(eps): the
// default 1e-14 stops at the rounding level of the criterion, at the
// maximum; R's default eps = 1e-5 gives R's results, which can stop 1e-2
// short of the maximum when the criterion is flat. Promax (stats::promax)
// raises the varimax solution to a power and fits it obliquely by least
// squares.

Rotation_Method :: enum {
	Varimax, // orthomax γ = 1 (stats::varimax)
	Quartimax, // orthomax γ = 0
	Equamax, // orthomax γ = k / 2
	Promax, // oblique: varimax, then the target Λ |Λ|^(power-1) (stats::promax)
}

Rotation_Options :: struct {
	method:       Rotation_Method,
	no_normalize: bool, // skip Kaiser's normalisation (rows scaled to unit length during the rotation; R's normalize = FALSE)
	eps:          f64, // stop when the criterion grows by less than this factor (0 = 1e-14: the maximum; 1e-5 gives R's results)
	power:        f64, // promax exponent m (0 = 4, R's default)
	max_iter:     int, // 0 = 1000, as R
}

Rotation_Result :: struct {
	loadings:   []f64, // p x k row-major, the rotated loadings
	rotation:   []f64, // k x k: loadings = input · rotation (R's rotmat)
	phi:        []f64, // k x k correlations of the rotated factors (identity for an orthogonal rotation)
	iterations: int, // of the orthomax step
	converged:  bool, // the criterion settled within max_iter
}

rotation_destroy :: proc(r: ^Rotation_Result, allocator := context.allocator) {
	delete(r.loadings, allocator)
	delete(r.rotation, allocator)
	delete(r.phi, allocator)
	r^ = {}
}

// Rotates the p x k loadings (row-major; Pca_Result.loadings, say). With
// k = 1 nothing turns (R returns the input): identity rotation. Rows of
// zeros are left out of the Kaiser normalisation (R gives NaN). ok is false
// for k < 1, a length that is not a multiple of k, non-finite loadings, a
// negative eps, power < 1 or loadings whose promax target cannot be fitted
// (collinear columns).
rotate_loadings :: proc(
	loadings: []f64,
	k: int,
	options := Rotation_Options{},
	allocator := context.allocator,
) -> (
	res: Rotation_Result,
	ok: bool,
) {
	if k < 1 || len(loadings) == 0 || len(loadings) % k != 0 || !_all_finite(loadings) {return}
	eps := options.eps if options.eps != 0 else 1e-14
	power := options.power if options.power != 0 else 4
	max_iter := options.max_iter if options.max_iter > 0 else 1000
	if !(eps > 0) || !(power >= 1) || math.is_inf(power) || options.max_iter < 0 {return}
	p := len(loadings) / k
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	res.loadings = make([]f64, p * k, allocator)
	res.rotation = make([]f64, k * k, allocator)
	res.phi = make([]f64, k * k, allocator)
	for i in 0 ..< k {res.phi[i * k + i] = 1}
	if k == 1 {
		copy(res.loadings, loadings)
		res.rotation[0] = 1
		res.converged = true
		return res, true
	}
	gamma: f64
	switch options.method {
	case .Varimax, .Promax:
		gamma = 1
	case .Quartimax:
		gamma = 0
	case .Equamax:
		gamma = f64(k) / 2
	}
	res.iterations, res.converged = _orthomax(
		loadings,
		p,
		k,
		gamma,
		!options.no_normalize,
		eps,
		max_iter,
		res.loadings,
		res.rotation,
	)
	if options.method != .Promax {return res, true}

	// promax: U = least-squares fit of the target Q = x |x|^(m-1) on x,
	// columns scaled by sqrt(diag((UᵀU)⁻¹)); loadings x U, rotation T U,
	// factor correlations (UᵀU)⁻¹ of the scaled U
	x := res.loadings
	a := make([]f64, p * k, context.temp_allocator) // column-major x for the QR
	for i in 0 ..< p {for j in 0 ..< k {a[j * p + i] = x[i * k + j]}}
	qraux := make([]f64, k, context.temp_allocator)
	rank, _ := la.qr_factor(a, p, k, qraux, .Fail, 1e-7)
	if rank < k {
		rotation_destroy(&res, allocator)
		return {}, false
	}
	u := make([]f64, k * k, context.temp_allocator)
	y := make([]f64, p, context.temp_allocator)
	for j in 0 ..< k {
		for i in 0 ..< p {
			v := x[i * k + j]
			y[i] = v * math.pow(abs(v), power - 1)
		}
		la.qr_qty(a, p, qraux, k, y)
		la.qr_r_solve(a, p, k, y)
		for i in 0 ..< k {u[i * k + j] = y[i]}
	}
	g := make([]f64, k * k, context.temp_allocator)
	_gram(u, k, k, g)
	if !la.chol_factor(g, k) {
		rotation_destroy(&res, allocator)
		return {}, false
	}
	gi := make([]f64, k * k, context.temp_allocator)
	la.chol_inverse(g, k, gi)
	for j in 0 ..< k {
		d := math.sqrt(gi[j * k + j])
		for i in 0 ..< k {u[i * k + j] *= d}
	}
	t := make([]f64, k * k, context.temp_allocator)
	copy(t, res.rotation)
	_matmul(t, u, res.rotation, k)
	z := make([]f64, p * k, context.temp_allocator)
	_matmul(x, u, z, p, k, k)
	copy(res.loadings, z)
	_gram(u, k, k, g)
	if !la.chol_factor(g, k) {
		rotation_destroy(&res, allocator)
		return {}, false
	}
	la.chol_inverse(g, k, res.phi)
	return res, true
}

// ---------------------------------------------------------------------------

// R's varimax loop with a general γ: z (p x k) the rotated loadings, tt
// (k x k) the rotation
@(private = "file")
_orthomax :: proc(
	x0: []f64,
	p, k: int,
	gamma: f64,
	normalize: bool,
	eps: f64,
	max_iter: int,
	z, tt: []f64,
) -> (
	iterations: int,
	converged: bool,
) {
	x := make([]f64, p * k, context.temp_allocator)
	copy(x, x0)
	sc := make([]f64, p, context.temp_allocator)
	for i in 0 ..< p {
		sc[i] = 1
		if !normalize {continue}
		ss := 0.0
		for j in 0 ..< k {ss += x[i * k + j] * x[i * k + j]}
		if ss > 0 {sc[i] = math.sqrt(ss)}
		for j in 0 ..< k {x[i * k + j] /= sc[i]}
	}
	for i in 0 ..< k {for j in 0 ..< k {tt[i * k + j] = 1 if i == j else 0}}
	m := make([]f64, p * k, context.temp_allocator)
	cs := make([]f64, k, context.temp_allocator)
	b := make([]f64, k * k, context.temp_allocator)
	v := make([]f64, k * k, context.temp_allocator)
	s := make([]f64, k, context.temp_allocator)
	d := 0.0
	for it in 1 ..= max_iter {
		iterations = it
		_matmul(x, tt, z, p, k, k)
		for j in 0 ..< k {
			cs[j] = 0
			for i in 0 ..< p {cs[j] += z[i * k + j] * z[i * k + j]}
		}
		for i in 0 ..< p {
			for j in 0 ..< k {
				zz := z[i * k + j]
				m[i * k + j] = zz * zz * zz - gamma / f64(p) * zz * cs[j]
			}
		}
		// b = xᵀ m
		for r in 0 ..< k {
			for c in 0 ..< k {
				t := 0.0
				for i in 0 ..< p {t += x[i * k + r] * m[i * k + c]}
				b[r * k + c] = t
			}
		}
		la.svd_jacobi_inplace(b, k, k, v, s)
		// tt = U Vᵀ
		for r in 0 ..< k {
			for c in 0 ..< k {
				t := 0.0
				for l in 0 ..< k {t += b[r * k + l] * v[c * k + l]}
				tt[r * k + c] = t
			}
		}
		dpast := d
		d = 0
		for sv in s {d += sv}
		if d < dpast * (1 + eps) {
			converged = true
			break
		}
	}
	_matmul(x, tt, z, p, k, k)
	for i in 0 ..< p {for j in 0 ..< k {z[i * k + j] *= sc[i]}}
	return
}

// g (n x n) = aᵀ a for a (m x n), row-major
@(private)
_gram :: proc(a: []f64, m, n: int, g: []f64) {
	for r in 0 ..< n {
		for c in 0 ..= r {
			t := 0.0
			for i in 0 ..< m {t += a[i * n + r] * a[i * n + c]}
			g[r * n + c] = t
			g[c * n + r] = t
		}
	}
}
