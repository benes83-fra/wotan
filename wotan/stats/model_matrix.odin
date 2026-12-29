package stats

import w "../core"
import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"

// ============================================================================
// Design matrices from DataFrame columns
// ============================================================================
// model_matrix builds the predictor matrix of a regression from terms
// written as in R and Python formulas (patsy, which statsmodels uses):
//
//     "age"                 a numeric column
//     "region"              a String column: a categorical variable
//     "age:region"          an interaction: the product of its parts
//     "region*sex"          region + sex + region:sex
//     "a*b*c"               every main effect and interaction of a, b, c
//
// The columns and their coding are those of patsy's dmatrix (same names,
// same values, same order with Model_Order.Patsy):
// - a categorical variable with levels l_0 .. l_{L-1} (sorted, or in
//   options.levels; l_0 is the reference) is coded by treatment contrasts,
//   columns "g[T.l_1]" .. "g[T.l_{L-1}]", where the model already spans the
//   reference (through the intercept or a lower-order term), and by all L
//   indicators "g[l_0]" .. otherwise: so an interaction without its main
//   effects, or a model without intercept, stays full rank (patsy's rule,
//   which agrees with R's for models with all their lower-order terms);
//   the contrasts of a variable with one level have no columns;
// - a numeric variable is one column, its value; an interaction's columns
//   are the products of its parts' columns ("a:b", "region[T.M]:sex[T.M]",
//   "age:sex[F]"), the leftmost part varying fastest;
// - rows with a null in any column used (or in options.required, such as
//   the response) are dropped; rows lists the ones kept.
// Terms are deduplicated by their set of variables. Patsy's order puts the
// intercept and the terms of categorical variables only first, then the
// terms with numeric variables, grouped by those variables in the order
// they first appear, each group by degree. Model_Order.Formula keeps the
// order of the terms as given (with a*b expanded by degree), as the
// *_from_df fitters do. The intercept column is left out by default,
// since the fitters add their own; the coding assumes an intercept unless
// options.no_intercept.
//
//     mm, _ := stats.model_matrix(&df, {"region*sex", "age"}, {required = {"vote"}})
//     defer stats.model_matrix_destroy(&mm)
//     // mm.x is n x p row-major, mm.names the column names, mm.rows the rows used

// A categorical variable and its levels; the first is the reference
Model_Factor :: struct {
	name:   string,
	levels: []string,
}

// The order of the terms
Model_Order :: enum {
	Patsy, // patsy's: categorical-only terms first, then grouped by numeric variables, by degree
	Formula, // as given, a*b expanded by degree
}

Model_Matrix_Options :: struct {
	no_intercept:     bool, // a model without intercept: the first categorical term is coded by all its indicators
	intercept_column: bool, // put a column "Intercept" of ones first (patsy's dmatrix has it)
	levels:           []Model_Factor, // the order of a categorical variable's levels (all of them; the first is the reference); default sorted
	factors:          []string, // Int or Bool columns to treat as categorical (labels as fmt prints them; Bool false, true)
	required:         []string, // further columns whose nulls drop a row (the response, weights)
	order:            Model_Order,
}

// Sets a variable of model_matrix_new to a value for every row: a numeric
// variable to value (or with shift its own value plus value), a
// categorical one to level
Model_Set :: struct {
	name:  string,
	value: f64,
	shift: bool,
	level: string,
}

// One part of a term's coding (internal): its variables in the term's
// order, and per categorical variable whether all its indicators are used
Model_Subterm :: struct {
	vars: []int,
	full: []bool,
}

Model_Matrix :: struct {
	n, p:      int,
	x:         []f64, // n x p row-major
	names:     []string, // per column
	term_of:   []int, // per column: its term in terms
	terms:     []string, // the terms in column order ("Intercept", "age", "region:sex", ...)
	rows:      []int, // the rows of the DataFrame used, in order
	factors:   []Model_Factor, // the categorical variables and their levels
	// the coding, for model_matrix_new
	var_names: []string, // every variable used
	var_cat:   []int, // per variable: its index in factors, or -1 if numeric
	subterms:  []Model_Subterm, // in column order
	allocator: mem.Allocator,
}

model_matrix_destroy :: proc(m: ^Model_Matrix) {
	a := m.allocator
	delete(m.x, a)
	for s in m.names {delete(s, a)}
	delete(m.names, a)
	delete(m.term_of, a)
	for s in m.terms {delete(s, a)}
	delete(m.terms, a)
	delete(m.rows, a)
	for f in m.factors {
		delete(f.name, a)
		for l in f.levels {delete(l, a)}
		delete(f.levels, a)
	}
	delete(m.factors, a)
	for s in m.var_names {delete(s, a)}
	delete(m.var_names, a)
	delete(m.var_cat, a)
	for s in m.subterms {
		delete(s.vars, a)
		delete(s.full, a)
	}
	delete(m.subterms, a)
	m^ = {}
}

// The group index (0 .. G-1, -1 for a null) of every row of a String, Int
// or Bool column, and the sorted labels: for group-level terms and
// categorical responses. ok = false for a missing column or another type.
factor_codes :: proc(
	df: ^w.DataFrame,
	name: string,
	allocator := context.allocator,
) -> (
	codes: []int,
	labels: []string,
	ok: bool,
) {
	return _group_codes(df, name, allocator)
}

// The design matrix of terms on df's columns. ok = false for an unknown
// column, a categorical variable of another type than String (unless in
// options.factors), a numeric one that is not Int, Float or Bool, a level
// of the data missing from options.levels, an empty term, more than 64
// variables, or no rows without nulls.
model_matrix :: proc(
	df: ^w.DataFrame,
	terms: []string,
	options := Model_Matrix_Options{},
	allocator := context.allocator,
) -> (
	mm: Model_Matrix,
	ok: bool,
) {
	return _mm_build(df, terms, options, nil, allocator)
}

// The columns of mm (copies, column j at [j]) for the fitters that take
// predictors as columns; free with delete of each and of the slice
model_matrix_columns :: proc(mm: ^Model_Matrix, allocator := context.allocator) -> [][]f64 {
	cols := make([][]f64, mm.p, allocator)
	for j in 0 ..< mm.p {
		cols[j] = make([]f64, mm.n, allocator)
		for i in 0 ..< mm.n {cols[j][i] = mm.x[i * mm.p + j]}
	}
	return cols
}

// The design matrix of mm's terms and coding on another DataFrame (or the
// same, for predictions and counterfactual averages), with the variables in
// set overridden for every row. Rows with a null in a variable used (and
// not set) are dropped; rows lists the ones kept. ok = false for a missing
// column, a level unknown to mm (outside the rows where its variable is
// set), or a set naming a variable mm does not use or an unknown level.
model_matrix_new :: proc(
	mm: ^Model_Matrix,
	df: ^w.DataFrame,
	set: []Model_Set = nil,
	allocator := context.allocator,
) -> (
	x: []f64,
	rows: []int,
	ok: bool,
) {
	nv := len(mm.var_names)
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	for s in set {
		found := false
		for v in mm.var_names {if v == s.name {found = true}}
		if !found {return}
	}
	vals := make([][]f64, nv, ta) // numeric values, or level indices
	nrow := -1
	for name, v in mm.var_names {
		idx, found := df.name_to_index[name]
		if !found {return}
		c := &df.columns[idx]
		if nrow < 0 {nrow = c.len} else if c.len != nrow {return}
		vals[v] = make([]f64, c.len, ta)
		is_set := false
		for s in set {if s.name == name {is_set = true}}
		if mm.var_cat[v] >= 0 {
			f := mm.factors[mm.var_cat[v]]
			if !is_set {
				codes, labels := _mm_codes(df, name, c, ta) or_return
				remap := make([]int, len(labels), ta)
				for l, k in labels {
					remap[k] = -1
					for fl, j in f.levels {if fl == l {remap[k] = j}}
				}
				for code, i in codes {
					vals[v][i] = -1
					if code < 0 {continue}
					if remap[code] < 0 {return}
					vals[v][i] = f64(remap[code])
				}
			}
		} else {
			if c.type != .Int && c.type != .Float && c.type != .Bool {return}
			for i in 0 ..< c.len {
				x, null := w.column_at_numeric(c, i)
				vals[v][i] = x if !null else _MM_NULL
			}
		}
		for s in set {
			if s.name != name {continue}
			if mm.var_cat[v] >= 0 {
				lev := -1
				for fl, j in mm.factors[mm.var_cat[v]].levels {if fl == s.level {lev = j}}
				if lev < 0 {return}
				for &x in vals[v] {x = f64(lev)}
			} else {
				for &x in vals[v] {
					if s.shift {
						if x != _MM_NULL {x += s.value}
					} else {
						x = s.value
					}
				}
			}
		}
	}
	if nrow < 0 {nrow = df.rows}
	kept := make([dynamic]int, 0, ta)
	for i in 0 ..< nrow {
		keep := true
		for v in 0 ..< nv {
			if mm.var_cat[v] >= 0 {
				if vals[v][i] < 0 {keep = false}
			} else if vals[v][i] == _MM_NULL {keep = false}
		}
		if keep {append(&kept, i)}
	}
	nlev := make([]int, len(mm.factors), ta)
	for f, k in mm.factors {nlev[k] = len(f.levels)}
	x = make([]f64, len(kept) * mm.p, allocator)
	_mm_fill(mm.subterms, mm.var_cat, nlev, vals, kept[:], mm.p, x)
	rows = make([]int, len(kept), allocator)
	copy(rows, kept[:])
	return x, rows, true
}

// a numeric null in the value arrays
@(private = "file")
_MM_NULL :: 1.7976931348623157e308

// category codes of a column: String via _group_codes, Int and Bool too
@(private = "file")
_mm_codes :: proc(
	df: ^w.DataFrame,
	name: string,
	c: ^w.Column,
	a: mem.Allocator,
) -> (
	codes: []int,
	labels: []string,
	ok: bool,
) {
	#partial switch c.type {
	case .String, .Int, .Bool:
		return _group_codes(df, name, a)
	}
	return
}

// whether row i of a column is null
@(private = "file")
_mm_null :: proc(c: ^w.Column, i: int) -> bool {
	col, k := w.column_resolve(c, i)
	return col.nulls[k]
}

// the number of columns of part k of a subterm: 1 for a numeric variable,
// L - 1 (contrasts) or L (indicators) for a categorical one with L levels
@(private = "file")
_mm_part_cols :: proc(s: Model_Subterm, k: int, var_cat: []int, nlev: []int) -> int {
	c := var_cat[s.vars[k]]
	if c < 0 {return 1}
	return nlev[c] if s.full[k] else nlev[c] - 1
}

// whether a subterm has no columns: contrasts of a variable with one level
@(private = "file")
_mm_no_cols :: proc(s: Model_Subterm, var_cat: []int, nlev: []int) -> bool {
	for _, k in s.vars {if _mm_part_cols(s, k, var_cat, nlev) < 1 {return true}}
	return false
}

// the rows' columns of the subterms into x (len(rows) x p row-major):
// vals[v][i] is variable v's value or level index in row i
@(private = "file")
_mm_fill :: proc(
	subs: []Model_Subterm,
	var_cat: []int,
	nlev: []int,
	vals: [][]f64,
	rows: []int,
	p: int,
	x: []f64,
) {
	for r, ri in rows {
		row := x[ri * p:(ri + 1) * p]
		j := 0
		for s in subs {
			if _mm_no_cols(s, var_cat, nlev) {continue}
			np := len(s.vars)
			idx: [64]int // the current column of each part
			for {
				v := 1.0
				for k in 0 ..< np {
					vr := s.vars[k]
					if var_cat[vr] < 0 {
						v *= vals[vr][r]
					} else {
						// indicator of level idx (full) or idx + 1 (contrast)
						lev := idx[k] if s.full[k] else idx[k] + 1
						if int(vals[vr][r]) != lev {v = 0}
					}
				}
				row[j] = v
				j += 1
				// next combination, leftmost fastest
				k := 0
				for k < np {
					idx[k] += 1
					if idx[k] < _mm_part_cols(s, k, var_cat, nlev) {break}
					idx[k] = 0
					k += 1
				}
				if k == np {break}
			}
		}
	}
}

// the parsed terms: per term its variables (indices into vars), in the
// order written
@(private = "file")
_mm_parse :: proc(
	terms: []string,
	vars: ^[dynamic]string,
	a: mem.Allocator,
) -> (
	out: [dynamic][]int,
	ok: bool,
) {
	out = make([dynamic][]int, 0, a)
	var_of :: proc(vars: ^[dynamic]string, name: string) -> int {
		for v, i in vars {if v == name {return i}}
		append(vars, name)
		return len(vars) - 1
	}
	add :: proc(out: ^[dynamic][]int, t: []int) {
		// deduplicated by the set of variables
		for o in out {
			if len(o) != len(t) {continue}
			same := true
			for v in t {if !slice.contains(o, v) {same = false}}
			if same {return}
		}
		append(out, t)
	}
	for term in terms {
		if strings.contains(term, "*") {
			parts := strings.split(term, "*", a)
			ids := make([dynamic]int, 0, a)
			for pt in parts {
				nm := strings.trim_space(pt)
				if nm == "" || strings.contains(nm, ":") {return}
				v := var_of(vars, nm)
				if !slice.contains(ids[:], v) {append(&ids, v)}
			}
			// every non-empty subset, by size, then in the order written
			m := len(ids)
			if m > 16 {return}
			for size in 1 ..= m {
				for mask in 1 ..< (1 << uint(m)) {
					c := 0
					for b in 0 ..< m {if mask & (1 << uint(b)) != 0 {c += 1}}
					if c != size {continue}
					t := make([dynamic]int, 0, a)
					for b in 0 ..< m {if mask & (1 << uint(b)) != 0 {append(&t, ids[b])}}
					add(&out, t[:])
				}
			}
			continue
		}
		parts := strings.split(term, ":", a)
		t := make([dynamic]int, 0, a)
		for pt in parts {
			nm := strings.trim_space(pt)
			if nm == "" {return}
			v := var_of(vars, nm)
			if !slice.contains(t[:], v) {append(&t, v)}
		}
		add(&out, t[:])
	}
	return out, true
}

// model_matrix with an extra row mask (nil = all rows)
@(private)
_mm_build :: proc(
	df: ^w.DataFrame,
	terms: []string,
	options: Model_Matrix_Options,
	keep_in: []bool,
	allocator: mem.Allocator,
) -> (
	mm: Model_Matrix,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	vars := make([dynamic]string, 0, ta)
	parsed := _mm_parse(terms, &vars, ta) or_return
	if len(parsed) == 0 && options.no_intercept {return}
	nv := len(vars)
	if nv > 64 {return}

	// the variables: categorical (codes) or numeric (values)
	nrow := -1
	is_cat := make([]bool, nv, ta)
	vals := make([][]f64, nv, ta)
	labels_of := make([][]string, nv, ta)
	for name, v in vars {
		idx, found := df.name_to_index[name]
		if !found {return}
		c := &df.columns[idx]
		if nrow < 0 {nrow = c.len} else if c.len != nrow {return}
		forced := slice.contains(options.factors, name)
		vals[v] = make([]f64, c.len, ta)
		if c.type == .String || forced {
			is_cat[v] = true
			codes, labels := _mm_codes(df, name, c, ta) or_return
			// the levels: given, or sorted
			levels := labels
			for f in options.levels {if f.name == name {levels = f.levels}}
			remap := make([]int, len(labels), ta)
			for l, k in labels {
				remap[k] = -1
				for fl, j in levels {if fl == l {remap[k] = j}}
				if remap[k] < 0 {return}
			}
			labels_of[v] = levels
			for code, i in codes {vals[v][i] = f64(remap[code]) if code >= 0 else -1}
		} else {
			if c.type != .Int && c.type != .Float && c.type != .Bool {return}
			for i in 0 ..< c.len {
				x, null := w.column_at_numeric(c, i)
				vals[v][i] = x if !null else _MM_NULL
			}
		}
	}
	if nrow < 0 {nrow = df.rows}
	if keep_in != nil && len(keep_in) != nrow {return}
	keep := make([]bool, nrow, ta)
	for i in 0 ..< nrow {
		keep[i] = keep_in == nil || keep_in[i]
		for v in 0 ..< nv {
			if is_cat[v] {
				if vals[v][i] < 0 {keep[i] = false}
			} else if vals[v][i] == _MM_NULL {keep[i] = false}
		}
	}
	for name in options.required {
		idx, found := df.name_to_index[name]
		if !found {return}
		c := &df.columns[idx]
		if c.len != nrow {return}
		for i in 0 ..< nrow {if _mm_null(c, i) {keep[i] = false}}
	}
	kept := make([dynamic]int, 0, ta)
	for k, i in keep {if k {append(&kept, i)}}
	if len(kept) == 0 {return}

	// the coding: terms in buckets by their numeric variables
	Term :: struct {
		vars:   []int,
		index:  int, // in the order written (the intercept -1)
		bucket: u64, // its numeric variables
	}
	all := make([dynamic]Term, 0, ta)
	if !options.no_intercept {append(&all, Term{nil, -1, 0})}
	for t, i in parsed {
		b: u64
		for v in t {if !is_cat[v] {b |= 1 << uint(v)}}
		append(&all, Term{t, i, b})
	}
	buckets := make([dynamic]u64, 0, ta)
	append(&buckets, 0)
	for t in all {if !slice.contains(buckets[:], t.bucket) {append(&buckets, t.bucket)}}
	Term_Coding :: struct {
		term: Term,
		subs: [dynamic]Model_Subterm,
	}
	Sub :: struct {
		pos:  [dynamic]int, // positions in the term's categorical variables
		full: [dynamic]bool,
	}
	coded := make([dynamic]Term_Coding, 0, ta)
	for b in buckets {
		bt := make([dynamic]Term, 0, ta)
		for t in all {if t.bucket == b {append(&bt, t)}}
		slice.stable_sort_by(bt[:], proc(x, y: Term) -> bool {return len(x.vars) < len(y.vars)})
		used := make([dynamic]u64, 0, ta) // categorical subsets already spanned
		for t in bt {
			cats := make([dynamic]int, 0, ta)
			for v in t.vars {if is_cat[v] {append(&cats, v)}}
			// the subsets of the categorical variables, by size, then
			// lexicographically by position (patsy's _subsets_sorted)
			subs := make([dynamic]Sub, 0, ta)
			for pos in _mm_subsets_sorted(len(cats), ta) {
				mask: u64
				for q in pos {mask |= 1 << uint(cats[q])}
				if slice.contains(used[:], mask) {continue}
				append(&used, mask)
				sb := Sub{make([dynamic]int, 0, ta), make([dynamic]bool, 0, ta)}
				for q in pos {append(&sb.pos, q); append(&sb.full, false)}
				append(&subs, sb)
			}
			// absorb (patsy's _simplify_subterms): a subterm one variable
			// larger, containing a smaller one, takes it over and codes the
			// extra variable by all its indicators
			for {
				changed := false
				outer: for si := 0; si < len(subs); si += 1 {
					for li := si + 1; li < len(subs); li += 1 {
						short, long := &subs[si], &subs[li]
						if len(long.pos) - len(short.pos) != 1 {continue}
						contains := true
						for q, qi in short.pos {
							k, f := slice.linear_search(long.pos[:], q)
							if !f || long.full[k] != short.full[qi] {contains = false}
						}
						if !contains {continue}
						extra := -1
						for q, k in long.pos {if !slice.contains(short.pos[:], q) {extra = k}}
						if long.full[extra] {continue}
						long.full[extra] = true
						ordered_remove(&subs, si)
						changed = true
						break outer
					}
				}
				if !changed {break}
			}
			tc := Term_Coding{t, make([dynamic]Model_Subterm, 0, ta)}
			for sb in subs {
				// the subterm's variables in the term's order: the numeric ones
				// and the categorical ones of the subset
				vs := make([dynamic]int, 0, ta)
				fs := make([dynamic]bool, 0, ta)
				for v in t.vars {
					if !is_cat[v] {
						append(&vs, v)
						append(&fs, false)
						continue
					}
					q, _ := slice.linear_search(cats[:], v)
					k, f := slice.linear_search(sb.pos[:], q)
					if f {
						append(&vs, v)
						append(&fs, sb.full[k])
					}
				}
				append(&tc.subs, Model_Subterm{vs[:], fs[:]})
			}
			append(&coded, tc)
		}
	}
	if options.order == .Formula {
		slice.stable_sort_by(
			coded[:],
			proc(x, y: Term_Coding) -> bool {return x.term.index < y.term.index},
		)
	}

	// the result
	mm.allocator = allocator
	ncat := 0
	for c in is_cat {if c {ncat += 1}}
	mm.var_names = make([]string, nv, allocator)
	mm.var_cat = make([]int, nv, allocator)
	mm.factors = make([]Model_Factor, ncat, allocator)
	nlev := make([]int, ncat, ta)
	fi := 0
	for name, v in vars {
		mm.var_names[v] = strings.clone(name, allocator)
		mm.var_cat[v] = -1
		if !is_cat[v] {continue}
		mm.var_cat[v] = fi
		lv := make([]string, len(labels_of[v]), allocator)
		for l, k in labels_of[v] {lv[k] = strings.clone(l, allocator)}
		mm.factors[fi] = {strings.clone(name, allocator), lv}
		nlev[fi] = len(lv)
		fi += 1
	}
	subs_out := make([dynamic]Model_Subterm, 0, allocator)
	names := make([dynamic]string, 0, allocator)
	term_of := make([dynamic]int, 0, allocator)
	term_names := make([dynamic]string, 0, allocator)
	for tc in coded {
		t := tc.term
		is_icpt := t.index < 0
		if is_icpt && !options.intercept_column {continue}
		ti := len(term_names)
		if is_icpt {
			append(&term_names, strings.clone("Intercept", allocator))
		} else {
			parts := make([]string, len(t.vars), ta)
			for v, k in t.vars {parts[k] = vars[v]}
			append(&term_names, strings.join(parts, ":", allocator))
		}
		for st in tc.subs {
			s := Model_Subterm {
				make([]int, len(st.vars), allocator),
				make([]bool, len(st.full), allocator),
			}
			copy(s.vars, st.vars)
			copy(s.full, st.full)
			append(&subs_out, s)
			if _mm_no_cols(s, mm.var_cat, nlev) {continue}
			// the column names, leftmost fastest
			np := len(s.vars)
			idx: [64]int
			for {
				if np == 0 {
					append(&names, strings.clone("Intercept", allocator))
				} else {
					b := strings.builder_make(ta)
					for k in 0 ..< np {
						if k > 0 {strings.write_byte(&b, ':')}
						v := s.vars[k]
						strings.write_string(&b, vars[v])
						if is_cat[v] {
							lev := idx[k] if s.full[k] else idx[k] + 1
							fmt.sbprintf(
								&b,
								"[%s%s]",
								"" if s.full[k] else "T.",
								labels_of[v][lev],
							)
						}
					}
					append(&names, strings.clone(strings.to_string(b), allocator))
				}
				append(&term_of, ti)
				k := 0
				for k < np {
					idx[k] += 1
					if idx[k] < _mm_part_cols(s, k, mm.var_cat, nlev) {break}
					idx[k] = 0
					k += 1
				}
				if k == np {break}
			}
		}
	}
	mm.subterms = subs_out[:]
	mm.names = names[:]
	mm.term_of = term_of[:]
	mm.terms = term_names[:]
	mm.n = len(kept)
	mm.p = len(names)
	mm.rows = make([]int, mm.n, allocator)
	copy(mm.rows, kept[:])
	mm.x = make([]f64, mm.n * mm.p, allocator)
	_mm_fill(mm.subterms, mm.var_cat, nlev, vals, kept[:], mm.p, mm.x)
	return mm, true
}

// the subsets of 0 .. m-1 as patsy's _subsets_sorted orders them: by size,
// then lexicographically
@(private = "file")
_mm_subsets_sorted :: proc(m: int, a: mem.Allocator) -> [][]int {
	out := make([dynamic][]int, 0, a)
	for size in 0 ..= m {
		c := make([]int, size, a)
		for k in 0 ..< size {c[k] = k}
		for {
			cp := make([]int, size, a)
			copy(cp, c)
			append(&out, cp)
			k := size - 1
			for k >= 0 && c[k] == m - size + k {k -= 1}
			if k < 0 {break}
			c[k] += 1
			for q in k + 1 ..< size {c[q] = c[q - 1] + 1}
		}
	}
	return out[:]
}
