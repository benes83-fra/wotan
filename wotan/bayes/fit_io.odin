package bayes

import w "../core"
import st "../stats"
import "core:encoding/endian"
import "core:fmt"
import "core:mem"
import "core:os"

// ============================================================================
// Saving fits and exporting draws
// ============================================================================
// Draw files are little-endian binary files and hold the draws exactly.
//   sample_result_save / sample_result_load: any sampler's Sample_Result
//     (draws, per-draw statistics, step sizes, metric), so a long run of a
//     custom model need not be repeated.
//   bayes_glm_save / bayes_glm_load: a fitted Bayes_Glm. The file holds the
//     sampler's result, not the data: loading rebuilds the model from the
//     same data and options, checks that the model's log density at three
//     stored draws is the saved one (so other data, priors or terms are
//     refused), and recomputes the natural draws, the summary and the
//     pointwise log likelihood.
// draws_frame and bayes_glm_draws_frame put draws in a DataFrame (columns
// chain, draw, then one per parameter), for exporter.csv_save or
// exporter.parquet_save and so for ArviZ, R or a spreadsheet.
//
// Layout (version 1): the magic WOTAN_DRAWS or WOTAN_BGLM, the version
// (i32). A sample block: dim, chains, draws, sampler, metric, max_depth
// (i32), divergences (i64), then samples, log_density, accept_stat,
// energy, step_size and inv_metric as a count (i64) and f64 values,
// divergent as a count and one byte each, tree_depth and n_leapfrog as a
// count and i64 values (count 0: not recorded). A GLM file follows its
// sample block with the family, n, p and dim (i32), the log evidence and
// its standard error (f64), and three draw indices (i64) with the log
// density at each (f64).

DRAWS_FILE_MAGIC :: "WOTAN_DRAWS"
GLM_FILE_MAGIC :: "WOTAN_BGLM"
FIT_FILE_VERSION :: 1

// Writes r to path; false (with the reason on stderr) if the file cannot be
// written.
sample_result_save :: proc(r: Sample_Result, path: string) -> bool {
	buf := make([dynamic]u8, 0, 64 + 8 * len(r.samples), context.allocator)
	defer delete(buf)
	append(&buf, DRAWS_FILE_MAGIC)
	_fio_i32(&buf, FIT_FILE_VERSION)
	_fio_put_sample(&buf, r)
	return _fio_write(path, buf[:])
}

// Reads a file of sample_result_save. ok = false (with the reason on stderr)
// for a missing, foreign, truncated or inconsistent file.
sample_result_load :: proc(
	path: string,
	allocator := context.allocator,
) -> (
	r: Sample_Result,
	ok: bool,
) {
	data, rok := _fio_read(path, DRAWS_FILE_MAGIC)
	if !rok {return}
	defer delete(data)
	rd := _Fio_Reader {
		data = data,
		pos  = len(DRAWS_FILE_MAGIC) + 4,
		ok   = true,
	}
	r, ok = _fio_get_sample(&rd, allocator)
	if ok && rd.pos != len(rd.data) {
		sample_result_destroy(&r)
		ok = false
	}
	if !ok {fmt.eprintfln("%s: not a valid draws file", path)}
	return
}

// Writes fit's sampler result and the checks of bayes_glm_load to path;
// false (with the reason on stderr) if the file cannot be written.
bayes_glm_save :: proc(fit: ^Bayes_Glm, path: string) -> bool {
	m := &fit.model
	r := fit.sample
	buf := make([dynamic]u8, 0, 128 + 8 * len(r.samples), context.allocator)
	defer delete(buf)
	append(&buf, GLM_FILE_MAGIC)
	_fio_i32(&buf, FIT_FILE_VERSION)
	_fio_put_sample(&buf, r)
	_fio_i32(&buf, int(m.family))
	_fio_i32(&buf, m.n)
	_fio_i32(&buf, m.p)
	_fio_i32(&buf, m.dim)
	_fio_f64(&buf, fit.log_evidence)
	_fio_f64(&buf, fit.log_evidence_se)
	for d in _fio_check_draws(r) {
		_fio_i64(&buf, d)
		lp := 0.0
		if d >= 0 {lp = bayes_glm_log_density(r.samples[d * m.dim:][:m.dim], nil, m)}
		_fio_f64(&buf, lp)
	}
	return _fio_write(path, buf[:])
}

// Loads a fit of bayes_glm_save for the data and options it was fitted
// with (as for bayes_glm). ok = false (with the reason on stderr) for a
// missing, foreign or truncated file, invalid data or options, or when the
// rebuilt model is not the saved one: another family, size, number of
// parameters, or log density at the stored draws (relative 1e-9: other
// data, priors or terms).
bayes_glm_load :: proc(
	path: string,
	x: []f64,
	y: []f64,
	p: int,
	family: Glm_Family,
	options := Bayes_Glm_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Glm,
	ok: bool,
) {
	data, rok := _fio_read(path, GLM_FILE_MAGIC)
	if !rok {return}
	defer delete(data)
	rd := _Fio_Reader {
		data = data,
		pos  = len(GLM_FILE_MAGIC) + 4,
		ok   = true,
	}
	r, sok := _fio_get_sample(&rd, allocator)
	if !sok {
		fmt.eprintfln("%s: not a valid fit file", path)
		return
	}
	fam, n, fp, dim := _fio_get_i32(&rd), _fio_get_i32(&rd), _fio_get_i32(&rd), _fio_get_i32(&rd)
	le, le_se := _fio_get_f64(&rd), _fio_get_f64(&rd)
	idx: [3]int
	lps: [3]f64
	for k in 0 ..< 3 {idx[k], lps[k] = _fio_get_i64(&rd), _fio_get_f64(&rd)}
	if !rd.ok || rd.pos != len(rd.data) || dim != r.dim {
		fmt.eprintfln("%s: not a valid fit file", path)
		sample_result_destroy(&r)
		return
	}
	m, mok := bayes_glm_model(x, y, p, family, options, allocator)
	if !mok {
		sample_result_destroy(&r)
		return
	}
	same := fam == int(family) && n == m.n && fp == m.p && dim == m.dim
	S := r.chains * r.draws
	for k in 0 ..< 3 {
		if !same {break}
		d := idx[k]
		if d < 0 {continue}
		if d >= S {
			same = false
			break
		}
		lp := bayes_glm_log_density(r.samples[d * dim:][:dim], nil, &m)
		same = abs(lp - lps[k]) <= 1e-9 * max(1, abs(lps[k])) || (lp == lps[k])
	}
	if !same {
		fmt.eprintfln(
			"%s: the file was saved for another model (data, family, priors or terms)",
			path,
		)
		bayes_glm_model_destroy(&m)
		sample_result_destroy(&r)
		return
	}
	fit.model = m
	fit.allocator = allocator
	fit.sample = r
	_glm_finish(&fit)
	fit.log_evidence, fit.log_evidence_se = le, le_se
	return fit, true
}

// The draws of r in a DataFrame: columns chain and draw (Int, from 0), then
// one Float column per coordinate, named by names (nil: x[0], x[1], ...).
// A name that is already a column gets the suffix _2, _3, ...
// The frame owns its column names; free it with core.destroy_dataframe.
draws_frame :: proc(
	r: Sample_Result,
	names: []string = nil,
	allocator := context.allocator,
) -> w.DataFrame {
	assert(names == nil || len(names) == r.dim, "draws_frame: names needs one name per coordinate")
	return _fio_frame(r.samples, r.dim, r.chains, r.draws, names, allocator)
}

// The natural draws of fit (Bayes_Glm.draws) in a DataFrame, named by
// bayes_glm_param_names (by columns with the design of
// bayes_glm_from_df). Free it with core.destroy_dataframe.
bayes_glm_draws_frame :: proc(
	fit: ^Bayes_Glm,
	allocator := context.allocator,
	design: ^Glm_Design = nil,
) -> w.DataFrame {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	names := bayes_glm_param_names(fit, context.temp_allocator, design)
	return _fio_frame(fit.draws, fit.q, fit.sample.chains, fit.sample.draws, names, allocator)
}

// Names of the natural parameters of fit, in the order of Bayes_Glm.draws,
// after brms where it has one: Intercept (ordinal: Intercept[1] ...
// Intercept[K-1]; categorical: mu1_Intercept ... mu{K-1}_Intercept, for
// the categories 1 .. K-1 against category 0), b[1] ... b[p] (categorical:
// mu1_b[1] ... per category), sigma, phi (beta) or shape (negative
// binomial, gamma, Weibull), sigma_b[j] / phi_b[j] / shape_b[j] (aux_x
// slopes), nu, zi (zero-inflated) or hu (hurdle), or zi_Intercept and
// zi_b[j] / hu_Intercept and hu_b[j] with zi_x, hs_tau and hs_c
// (horseshoe), per group-level term t (from 1) sd_t[a], cor_t[a,b] and
// r_t[g,a] (from 1; a = 1 is the intercept if the term has one;
// categorical: prefixed muk_ per category's copy), per
// smooth term k (from 1) s_k_lin, s_k_sd and s_k_b[j] (Spline) or s_k_sd,
// s_k_lscale and s_k_b[j] (Gp). With the design of bayes_glm_from_df the
// names use the columns instead of numbers: b_age, b_wc[T.yes],
// shape_b_fem[T.Women], sd_Subject[Intercept], sd_Subject[Days],
// cor_Subject[Days,Intercept], r_Subject[308,Days], s_times_sd.
// Allocated with allocator (the slice and each string).
bayes_glm_param_names :: proc(
	fit: ^Bayes_Glm,
	allocator := context.allocator,
	design: ^Glm_Design = nil,
) -> []string {
	m := &fit.model
	dz := design
	// with a design: names of columns (b_age, sd_Subject[Days], ...)
	col :: proc(dz: ^Glm_Design, mm: ^st.Model_Matrix, j: int) -> string {
		return fmt.tprintf("_%s", mm.names[j]) if dz != nil else fmt.tprintf("[%d]", j + 1)
	}
	out := make([]string, fit.q, allocator)
	set :: proc(out: []string, i: int, a: mem.Allocator, format: string, args: ..any) {
		out[i] = fmt.aprintf(format, ..args, allocator = a)
	}
	cat := m.family == .Categorical
	if m.family == .Ordinal {
		for k in 0 ..< m.n_icpt {set(out, k, allocator, "Intercept[%d]", k + 1)}
	} else if cat {
		for k in 0 ..< m.n_icpt {set(out, k, allocator, "mu%d_Intercept", k + 1)}
	} else {
		set(out, 0, allocator, "Intercept")
	}
	if cat {
		for k in 0 ..< m.n_icpt {
			for j in 0 ..< m.p {set(out, fit.slope_index + k * m.p + j, allocator, "mu%d_b%s", k + 1, col(dz, &dz.x if dz != nil else nil, j))}
		}
	} else {
		for j in 0 ..< m.p {set(out, fit.slope_index + j, allocator, "b%s", col(dz, &dz.x if dz != nil else nil, j))}
	}
	aux := "sigma"
	#partial switch m.family {
	case .Beta:
		aux = "phi"
	case .Negative_Binomial,
	     .Zero_Inflated_Negative_Binomial,
	     .Hurdle_Negative_Binomial,
	     .Gamma,
	     .Weibull:
		aux = "shape"
	}
	if fit.sigma_index >= 0 {set(out, fit.sigma_index, allocator, "sigma")}
	if fit.aux_index >= 0 {set(out, fit.aux_index, allocator, "%s", aux)}
	for j in 0 ..< m.aux_p {set(out, fit.aux_slope_index + j, allocator, "%s_b%s", aux, col(dz, &dz.aux if dz != nil else nil, j))}
	if fit.nu_index >= 0 {set(out, fit.nu_index, allocator, "nu")}
	if fit.zi_index >= 0 {
		zn :=
			"hu" if m.family == .Hurdle_Poisson || m.family == .Hurdle_Negative_Binomial else "zi"
		if m.zi_p == 0 {
			set(out, fit.zi_index, allocator, "%s", zn)
		} else {
			set(out, fit.zi_index, allocator, "%s_Intercept", zn)
			for j in 0 ..< m.zi_p {set(out, fit.zi_slope_index + j, allocator, "%s_b%s", zn, col(dz, &dz.zi if dz != nil else nil, j))}
		}
	}
	if fit.hs_index >= 0 {
		set(out, fit.hs_index, allocator, "hs_tau")
		set(out, fit.hs_index + 1, allocator, "hs_c")
	}
	for t, ti in fit.terms {
		// categorical: one copy per category k, prefixed muk_
		pre := fmt.tprintf("mu%d_", t.category) if cat else ""
		tn := ti / max(m.blocks, 1) + 1
		// the term, its coefficients and groups: numbers, or with a design
		// the grouping column, the coefficients' columns and the labels
		tname := fmt.tprintf("%d", tn)
		coef := make([]string, t.d, context.temp_allocator)
		for a in 0 ..< t.d {
			coef[a] = fmt.tprintf("%d", a + 1)
			if dz == nil {continue}
			if t.intercept {
				coef[a] = "Intercept" if a == 0 else dz.x.names[t.slopes[a - 1]]
			} else {
				coef[a] = dz.x.names[t.slopes[a]]
			}
		}
		if dz != nil {tname = dz.group_columns[tn - 1]}
		for a in 0 ..< t.d {set(out, t.tau + a, allocator, "%ssd_%s[%s]", pre, tname, coef[a])}
		kk := 0
		for a in 1 ..< t.d {
			for b in 0 ..< a {
				set(out, t.cor + kk, allocator, "%scor_%s[%s,%s]", pre, tname, coef[a], coef[b])
				kk += 1
			}
		}
		for g in 0 ..< t.n_groups {
			gl := dz.group_labels[tn - 1][g] if dz != nil else fmt.tprintf("%d", g + 1)
			for a in 0 ..< t.d {set(out, t.u + g * t.d + a, allocator, "%sr_%s[%s,%s]", pre, tname, gl, coef[a])}
		}
	}
	for ix, k in fit.smooths {
		sn := dz.smooth_columns[k] if dz != nil else fmt.tprintf("%d", k + 1)
		if ix.lin >= 0 {set(out, ix.lin, allocator, "s_%s_lin", sn)}
		set(out, ix.sd, allocator, "s_%s_sd", sn)
		if ix.ls >= 0 {set(out, ix.ls, allocator, "s_%s_lscale", sn)}
		for j in 0 ..< ix.k {set(out, ix.coef + j, allocator, "s_%s_b[%d]", sn, j + 1)}
	}
	return out
}

// draws S x q (chains x draws rows) as a frame with chain and draw columns
// (a name that is taken gets _2, _3, ...)
@(private = "file")
_fio_frame :: proc(
	values: []f64,
	q, chains, draws: int,
	names: []string,
	allocator: mem.Allocator,
) -> w.DataFrame {
	S := chains * draws
	df := w.dataframe_new(allocator)
	cc := w.column_new("chain", .Int, S, allocator)
	dc := w.column_new("draw", .Int, S, allocator)
	for c in 0 ..< chains {
		for i in 0 ..< draws {
			w.append_int(&cc, c)
			w.append_int(&dc, i)
		}
	}
	w.add_column(&df, cc)
	w.add_column(&df, dc)
	for j in 0 ..< q {
		col := w.column_new("", .Float, S, allocator)
		name := names[j] if names != nil else fmt.tprintf("x[%d]", j)
		unique := name
		for k := 2; (unique in df.name_to_index); k += 1 {unique = fmt.tprintf("%s_%d", name, k)}
		w.column_own_name(&col, unique)
		for s in 0 ..< S {w.append_float(&col, values[s * q + j])}
		w.add_column(&df, col)
	}
	df.rows = S
	return df
}

// three draws whose log density bayes_glm_load checks: the first, the
// middle and the last (-1 when there are fewer)
@(private = "file")
_fio_check_draws :: proc(r: Sample_Result) -> [3]int {
	S := r.chains * r.draws
	if S <= 0 || len(r.samples) != S * r.dim {return {-1, -1, -1}}
	return {0, S / 2, S - 1}
}

@(private = "file")
_fio_write :: proc(path: string, data: []u8) -> bool {
	if err := os.write_entire_file(path, data); err != nil {
		fmt.eprintfln("Failed to write %s: %v", path, err)
		return false
	}
	return true
}

// the file's bytes after checking its magic and version (heap allocated)
@(private = "file")
_fio_read :: proc(path: string, magic: string) -> (data: []u8, ok: bool) {
	err: os.Error
	data, err = os.read_entire_file(path, context.allocator)
	if err != nil {
		fmt.eprintfln("Failed to read %s: %v", path, err)
		return nil, false
	}
	ml := len(magic)
	if len(data) < ml + 4 || string(data[:ml]) != magic {
		fmt.eprintfln(
			"%s is not a wotan %s file",
			path,
			"fit" if magic == GLM_FILE_MAGIC else "draws",
		)
		delete(data)
		return nil, false
	}
	v, _ := endian.get_i32(data[ml:ml + 4], .Little)
	if v != FIT_FILE_VERSION {
		fmt.eprintfln("%s: unknown file version %d", path, v)
		delete(data)
		return nil, false
	}
	return data, true
}

@(private = "file")
_fio_i32 :: proc(b: ^[dynamic]u8, v: int) {
	t: [4]u8
	endian.put_i32(t[:], .Little, i32(v))
	append(b, ..t[:])
}

@(private = "file")
_fio_i64 :: proc(b: ^[dynamic]u8, v: int) {
	t: [8]u8
	endian.put_i64(t[:], .Little, i64(v))
	append(b, ..t[:])
}

@(private = "file")
_fio_f64 :: proc(b: ^[dynamic]u8, v: f64) {
	t: [8]u8
	endian.put_f64(t[:], .Little, v)
	append(b, ..t[:])
}

@(private = "file")
_fio_put_sample :: proc(b: ^[dynamic]u8, r: Sample_Result) {
	_fio_i32(b, r.dim)
	_fio_i32(b, r.chains)
	_fio_i32(b, r.draws)
	_fio_i32(b, int(r.sampler))
	_fio_i32(b, int(r.metric))
	_fio_i32(b, r.max_depth)
	_fio_i64(b, r.divergences)
	floats :: proc(b: ^[dynamic]u8, v: []f64) {
		_fio_i64(b, len(v))
		for x in v {_fio_f64(b, x)}
	}
	ints :: proc(b: ^[dynamic]u8, v: []int) {
		_fio_i64(b, len(v))
		for x in v {_fio_i64(b, x)}
	}
	floats(b, r.samples)
	floats(b, r.log_density)
	floats(b, r.accept_stat)
	floats(b, r.energy)
	floats(b, r.step_size)
	floats(b, r.inv_metric)
	_fio_i64(b, len(r.divergent))
	for v in r.divergent {append(b, u8(1) if v else u8(0))}
	ints(b, r.tree_depth)
	ints(b, r.n_leapfrog)
}

@(private = "file")
_Fio_Reader :: struct {
	data: []u8,
	pos:  int,
	ok:   bool,
}

@(private = "file")
_fio_take :: proc(rd: ^_Fio_Reader, n: int) -> []u8 {
	if !rd.ok || n < 0 || n > len(rd.data) - rd.pos {
		rd.ok = false
		return nil
	}
	defer rd.pos += n
	return rd.data[rd.pos:rd.pos + n]
}

@(private = "file")
_fio_get_i32 :: proc(rd: ^_Fio_Reader) -> int {
	t := _fio_take(rd, 4)
	if t == nil {return 0}
	v, _ := endian.get_i32(t, .Little)
	return int(v)
}

@(private = "file")
_fio_get_i64 :: proc(rd: ^_Fio_Reader) -> int {
	t := _fio_take(rd, 8)
	if t == nil {return 0}
	v, _ := endian.get_i64(t, .Little)
	return int(v)
}

@(private = "file")
_fio_get_f64 :: proc(rd: ^_Fio_Reader) -> f64 {
	t := _fio_take(rd, 8)
	if t == nil {return 0}
	v, _ := endian.get_f64(t, .Little)
	return v
}

// a count of elements of size bytes: non-negative and within the file
@(private = "file")
_fio_count :: proc(rd: ^_Fio_Reader, size: int) -> int {
	c := _fio_get_i64(rd)
	if c < 0 || c > (len(rd.data) - rd.pos) / size {rd.ok = false}
	return c if rd.ok else 0
}

@(private = "file")
_fio_get_sample :: proc(
	rd: ^_Fio_Reader,
	allocator: mem.Allocator,
) -> (
	r: Sample_Result,
	ok: bool,
) {
	r.allocator = allocator
	r.dim, r.chains, r.draws = _fio_get_i32(rd), _fio_get_i32(rd), _fio_get_i32(rd)
	sampler, metric := _fio_get_i32(rd), _fio_get_i32(rd)
	r.max_depth = _fio_get_i32(rd)
	r.divergences = _fio_get_i64(rd)
	floats :: proc(rd: ^_Fio_Reader, a: mem.Allocator) -> []f64 {
		c := _fio_count(rd, 8)
		if c == 0 {return nil}
		v := make([]f64, c, a)
		for &x in v {x = _fio_get_f64(rd)}
		return v
	}
	ints :: proc(rd: ^_Fio_Reader, a: mem.Allocator) -> []int {
		c := _fio_count(rd, 8)
		if c == 0 {return nil}
		v := make([]int, c, a)
		for &x in v {x = _fio_get_i64(rd)}
		return v
	}
	r.samples = floats(rd, allocator)
	r.log_density = floats(rd, allocator)
	r.accept_stat = floats(rd, allocator)
	r.energy = floats(rd, allocator)
	r.step_size = floats(rd, allocator)
	r.inv_metric = floats(rd, allocator)
	nd := _fio_count(rd, 1)
	if nd > 0 {
		r.divergent = make([]bool, nd, allocator)
		bytes := _fio_take(rd, nd)
		if bytes != nil {for v, i in bytes {r.divergent[i] = v != 0}}
	}
	r.tree_depth = ints(rd, allocator)
	r.n_leapfrog = ints(rd, allocator)

	// consistency: sizes and enum values
	S := r.chains * r.draws
	per_draw :: proc(n, S: int) -> bool {return n == 0 || n == S}
	ok =
		rd.ok &&
		r.dim >= 1 &&
		r.chains >= 1 &&
		r.draws >= 1 &&
		len(r.samples) == S * r.dim &&
		per_draw(len(r.log_density), S) &&
		per_draw(len(r.accept_stat), S) &&
		per_draw(len(r.energy), S) &&
		per_draw(len(r.divergent), S) &&
		per_draw(len(r.tree_depth), S) &&
		per_draw(len(r.n_leapfrog), S) &&
		(len(r.step_size) == 0 || len(r.step_size) == r.chains) &&
		(len(r.inv_metric) == 0 ||
				len(r.inv_metric) == r.chains * r.dim ||
				len(r.inv_metric) == r.chains * r.dim * r.dim) &&
		sampler >= 0 &&
		sampler <= int(max(Sampler)) &&
		metric >= 0 &&
		metric <= int(max(Metric)) &&
		r.divergences >= 0
	if !ok {
		sample_result_destroy(&r)
		return {}, false
	}
	r.sampler, r.metric = Sampler(sampler), Metric(metric)
	return r, true
}
