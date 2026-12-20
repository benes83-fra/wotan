package bayes

import w "../core"
import st "../stats"
import "core:mem"
import "core:slice"
import "core:strings"

// ============================================================================
// Bayesian GLMs from DataFrame columns
// ============================================================================
// bayes_glm_from_df fits bayes_glm to the columns of a DataFrame:
//
//     d := by.Glm_Df_Options{terms = {{groups = "Subject", slopes = {"Days"}}}}
//     fit, design, ok := by.bayes_glm_from_df(&df, "Reaction", {"Days"}, .Gaussian, d)
//     defer {by.bayes_glm_destroy(&fit); by.glm_design_destroy(&design)}
//
// - the predictors are terms of stats.model_matrix ("age", a String column
//   as treatment contrasts, "a:b", "a*b"), and so are the predictors of π
//   (zi) and of σ, φ, a or k (aux);
// - the response is numeric, or a String column: for the binomial family
//   with two labels (the second is 1), for the ordinal and categorical
//   families with its labels as the categories (sorted, or in
//   response_levels);
// - group-level terms name their grouping column (String, Int or Bool) and
//   their varying slopes by design column name ("Days", "wc[T.yes]");
// - trials, offset, censoring (String none / right / left / interval, or
//   Int 0 .. 3), y_upper and the smooth terms' covariates are columns too;
// - rows with a null in any column used are left out (y_upper only matters
//   for interval-censored rows); design.rows lists the rows used.
// The slices of options that these columns replace (trials, offset,
// groups, terms, zi_x, zi_p, aux_x, aux_p, smooths, censoring, y_upper,
// categories) are ignored; its priors and sampler options apply.
// glm_design_new builds the predictors and Glm_New_Data of other rows for
// bayes_glm_predict and bayes_glm_mean, and the fitted rows' counterfactual
// designs for bayes_glm_avg_comparison_at; bayes_glm_param_names with the
// design names the parameters by their columns.

// A group-level term by column: the grouping column, and the varying
// slopes as names of design columns (stats.model_matrix's names)
Glm_Df_Term :: struct {
	groups:       string,
	no_intercept: bool,
	slopes:       []string,
}

// A smooth term of a column (smooth.x is taken from the column)
Glm_Df_Smooth :: struct {
	column: string,
	smooth: Glm_Smooth,
}

Glm_Df_Options :: struct {
	groups:          string, // shorthand for a first term with a varying intercept per value of this column
	terms:           []Glm_Df_Term, // group-level terms (after the one of groups)
	trials, offset:  string, // binomial trials; added to η
	zi:              []string, // terms of the predictors of logit π (zero-inflated and hurdle families)
	aux:             []string, // terms of the predictors of the log auxiliary parameter
	smooths:         []Glm_Df_Smooth,
	censoring:       string, // String none / right / left / interval, or Int 0 .. 3
	y_upper:         string, // the upper bounds of interval-censored rows
	response_levels: []string, // a String response's labels in order (default sorted)
	design:          st.Model_Matrix_Options, // levels and factors of the designs (the terms keep the order given; no_intercept is not supported)
}

// The columns behind a bayes_glm_from_df fit. Free with glm_design_destroy.
Glm_Design :: struct {
	x, zi, aux:      st.Model_Matrix, // the designs of the predictors, of π and of the auxiliary parameter (p = 0 when unused)
	has_zi, has_aux: bool,
	rows:            []int, // the DataFrame rows used
	response_labels: []string, // a String response: the label of each code
	group_columns:   []string, // per term
	group_labels:    [][]string, // per term: the label of each group index
	smooth_columns:  []string,
	trials, offset:  string,
	allocator:       mem.Allocator,
}

glm_design_destroy :: proc(d: ^Glm_Design) {
	a := d.allocator
	st.model_matrix_destroy(&d.x)
	if d.has_zi {st.model_matrix_destroy(&d.zi)}
	if d.has_aux {st.model_matrix_destroy(&d.aux)}
	delete(d.rows, a)
	for s in d.response_labels {delete(s, a)}
	delete(d.response_labels, a)
	for s in d.group_columns {delete(s, a)}
	delete(d.group_columns, a)
	for g in d.group_labels {
		for s in g {delete(s, a)}
		delete(g, a)
	}
	delete(d.group_labels, a)
	for s in d.smooth_columns {delete(s, a)}
	delete(d.smooth_columns, a)
	delete(d.trials, a)
	delete(d.offset, a)
	d^ = {}
}

// bayes_glm on DataFrame columns (see above). ok = false for a missing
// column or one of the wrong type, a String response with the wrong number
// of labels for the family (or a label missing from response_levels), a
// slope that is not a design column, an unknown censoring label, an
// interval-censored row without y_upper, no rows left, or what bayes_glm
// rejects.
bayes_glm_from_df :: proc(
	df: ^w.DataFrame,
	response: string,
	predictors: []string,
	family: Glm_Family,
	df_options := Glm_Df_Options{},
	options := Bayes_Glm_Options{},
	allocator := context.allocator,
) -> (
	fit: Bayes_Glm,
	design: Glm_Design,
	ok: bool,
) {
	d := df_options
	if d.design.no_intercept {return}
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator

	// every column whose nulls drop a row
	req := make([dynamic]string, 0, ta)
	append(&req, response)
	for s in d.design.required {append(&req, s)}
	_df_add_vars(&req, predictors)
	_df_add_vars(&req, d.zi)
	_df_add_vars(&req, d.aux)
	term_spec := make([dynamic]Glm_Df_Term, 0, ta)
	if d.groups != "" {append(&term_spec, Glm_Df_Term{groups = d.groups})}
	for t in d.terms {append(&term_spec, t)}
	for t in term_spec {append(&req, t.groups)}
	for name in ([3]string{d.trials, d.offset, d.censoring}) {if name != "" {append(&req, name)}}
	for s in d.smooths {append(&req, s.column)}

	mo := d.design
	mo.order = .Formula
	mo.required = req[:]
	mo.intercept_column = false
	design.allocator = allocator
	design.x = st.model_matrix(df, predictors, mo, allocator) or_return
	fail := true
	defer if fail {glm_design_destroy(&design)}
	rows := design.x.rows
	n := len(rows)
	same_rows :: proc(a, b: []int) -> bool {return slice.equal(a, b)}
	if len(d.zi) > 0 {
		design.zi = st.model_matrix(df, d.zi, mo, allocator) or_return
		design.has_zi = true
		if !same_rows(design.zi.rows, rows) {return}
	}
	if len(d.aux) > 0 {
		design.aux = st.model_matrix(df, d.aux, mo, allocator) or_return
		design.has_aux = true
		if !same_rows(design.aux.rows, rows) {return}
	}

	// the response
	yc := _df_column(df, response) or_return
	y := make([]f64, n, ta)
	if yc.type == .String {
		codes, labels := st.factor_codes(df, response, ta) or_return
		order := d.response_levels if d.response_levels != nil else labels
		remap := make([]int, len(labels), ta)
		for l, k in labels {
			remap[k] = -1
			for o, j in order {if o == l {remap[k] = j}}
			if remap[k] < 0 {return}
		}
		#partial switch family {
		case .Binomial:
			if len(order) != 2 {return}
		case .Ordinal, .Categorical:
		case:
			return
		}
		for r, i in rows {y[i] = f64(remap[codes[r]])}
		design.response_labels = make([]string, len(order), allocator)
		for l, k in order {design.response_labels[k] = strings.clone(l, allocator)}
	} else {
		for r, i in rows {
			v, _ := w.column_at_numeric(yc, r)
			y[i] = v
		}
	}
	o := options
	o.trials, o.offset, o.groups, o.terms, o.zi_x, o.aux_x, o.smooths, o.censoring, o.y_upper =
		nil, nil, nil, nil, nil, nil, nil, nil, nil
	o.zi_p, o.aux_p, o.categories = 0, 0, 0
	if (family == .Ordinal || family == .Categorical) && design.response_labels != nil {
		o.categories = len(design.response_labels)
	}
	numeric :: proc(df: ^w.DataFrame, name: string, rows: []int) -> (v: []f64, ok: bool) {
		c := _df_column(df, name) or_return
		if c.type != .Int && c.type != .Float && c.type != .Bool {return}
		v = make([]f64, len(rows), context.temp_allocator)
		for r, i in rows {v[i], _ = w.column_at_numeric(c, r)}
		return v, true
	}
	if d.trials != "" {o.trials = numeric(df, d.trials, rows) or_return}
	if d.offset != "" {o.offset = numeric(df, d.offset, rows) or_return}
	design.trials = strings.clone(d.trials, allocator)
	design.offset = strings.clone(d.offset, allocator)
	if design.has_zi {
		o.zi_x = design.zi.x
		o.zi_p = design.zi.p
	}
	if design.has_aux {
		o.aux_x = design.aux.x
		o.aux_p = design.aux.p
	}

	// group-level terms
	nt := len(term_spec)
	design.group_columns = make([]string, nt, allocator)
	design.group_labels = make([][]string, nt, allocator)
	terms := make([]Glm_Group_Term, nt, ta)
	for t, ti in term_spec {
		design.group_columns[ti] = strings.clone(t.groups, allocator)
		g: []int
		g, design.group_labels[ti] = _df_groups(df, t.groups, rows, allocator) or_return
		sl := make([]int, len(t.slopes), ta)
		for name, k in t.slopes {
			j, found := slice.linear_search(design.x.names, name)
			if !found {return}
			sl[k] = j
		}
		terms[ti] = {
			groups       = g,
			no_intercept = t.no_intercept,
			slopes       = sl,
		}
	}
	o.terms = terms

	// censoring
	if d.censoring != "" {
		c := _df_column(df, d.censoring) or_return
		cens := make([]Censoring, n, ta)
		any_interval := false
		for r, i in rows {
			if c.type == .String {
				s, _ := w.column_at_string(c, r)
				switch s {
				case "none":
					cens[i] = .None
				case "right":
					cens[i] = .Right
				case "left":
					cens[i] = .Left
				case "interval":
					cens[i] = .Interval
				case:
					return
				}
			} else {
				if c.type != .Int {return}
				v, _ := w.column_at_int(c, r)
				if v < 0 || v > 3 {return}
				cens[i] = Censoring(v)
			}
			if cens[i] == .Interval {any_interval = true}
		}
		o.censoring = cens
		if any_interval {
			uc := _df_column(df, d.y_upper) or_return
			if uc.type != .Int && uc.type != .Float {return}
			up := make([]f64, n, ta)
			for r, i in rows {
				if cens[i] != .Interval {continue}
				v, null := w.column_at_numeric(uc, r)
				if null {return}
				up[i] = v
			}
			o.y_upper = up
		}
	}

	// smooth terms
	design.smooth_columns = make([]string, len(d.smooths), allocator)
	sm := make([]Glm_Smooth, len(d.smooths), ta)
	for s, k in d.smooths {
		design.smooth_columns[k] = strings.clone(s.column, allocator)
		sm[k] = s.smooth
		sm[k].x = numeric(df, s.column, rows) or_return
	}
	o.smooths = sm

	fit = bayes_glm(design.x.x, y, design.x.p, family, o, allocator) or_return
	design.rows = make([]int, n, allocator)
	copy(design.rows, rows)
	fail = false
	return fit, design, true
}

// The predictors x (rows x p, row-major) and the Glm_New_Data of the rows
// of df for a fit of bayes_glm_from_df, with the variables in set held at
// values (stats.model_matrix_new): for bayes_glm_predict, bayes_glm_mean
// (one row of x) and, with fitted_rows on the fit's own DataFrame, the
// counterfactual designs of bayes_glm_avg_prediction_at and
// bayes_glm_avg_comparison_at (one row per fitted row, in order). Groups
// map to the fitted ones by label; an unknown label is a new group (rows
// with the same label share it), a null one a new group of its own. Rows
// with a null in another column used are left out (rows lists the rest).
// ok = false for a missing column, a level unknown to the design, or
// fitted_rows when a fitted row is not available. Free with delete(x),
// glm_new_data_destroy(&new) and delete(rows).
glm_design_new :: proc(
	design: ^Glm_Design,
	df: ^w.DataFrame,
	set: []st.Model_Set = nil,
	fitted_rows := false,
	allocator := context.allocator,
) -> (
	x: []f64,
	new: Glm_New_Data,
	rows: []int,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = w.is_temp_allocator(allocator))
	ta := context.temp_allocator
	// each design's rows, intersected
	Part :: struct {
		x:    []f64,
		rows: []int,
		p:    int,
	}
	parts := make([dynamic]Part, 0, ta)
	set_for :: proc(mm: ^st.Model_Matrix, set: []st.Model_Set) -> []st.Model_Set {
		out := make([dynamic]st.Model_Set, 0, context.temp_allocator)
		for s in set {if slice.contains(mm.var_names, s.name) {append(&out, s)}}
		return out[:]
	}
	{
		px, pr := st.model_matrix_new(&design.x, df, set_for(&design.x, set), ta) or_return
		append(&parts, Part{px, pr, design.x.p})
	}
	if design.has_zi {
		px, pr := st.model_matrix_new(&design.zi, df, set_for(&design.zi, set), ta) or_return
		append(&parts, Part{px, pr, design.zi.p})
	}
	if design.has_aux {
		px, pr := st.model_matrix_new(&design.aux, df, set_for(&design.aux, set), ta) or_return
		append(&parts, Part{px, pr, design.aux.p})
	}
	nrow := df.rows
	keep := make([]bool, nrow, ta)
	if fitted_rows {
		for r in design.rows {
			if r >= nrow {return}
			keep[r] = true
		}
	} else {
		for &k in keep {k = true}
	}
	for &pt in parts {
		in_part := make([]bool, nrow, ta)
		for r in pt.rows {if r < nrow {in_part[r] = true}}
		for &k, r in keep {k = k && in_part[r]}
	}
	extra := make([dynamic]^w.Column, 0, ta)
	for name in ([2]string{design.trials, design.offset}) {
		if name == "" {continue}
		c := _df_column(df, name) or_return
		append(&extra, c)
	}
	for name in design.smooth_columns {append(&extra, _df_column(df, name) or_return)}
	for c in extra {for r in 0 ..< nrow {if keep[r] {_, null := w.column_at_numeric(c, r); if null {keep[r] = false}}}}
	kept := make([dynamic]int, 0, ta)
	for k, r in keep {if k {append(&kept, r)}}
	if fitted_rows && len(kept) != len(design.rows) {return}
	m := len(kept)
	pick :: proc(pt: Part, kept: []int, a: mem.Allocator) -> []f64 {
		return _df_pick(pt.x, pt.p, pt.rows, kept, a)
	}
	x = pick(parts[0], kept[:], allocator)
	pi := 1
	if design.has_zi {
		new.zi_x = pick(parts[pi], kept[:], allocator)
		pi += 1
	}
	if design.has_aux {new.aux_x = pick(parts[pi], kept[:], allocator)}
	numeric :: proc(df: ^w.DataFrame, name: string, kept: []int, a: mem.Allocator) -> []f64 {
		c := _df_column(df, name) or_else nil
		v := make([]f64, len(kept), a)
		for r, i in kept {v[i], _ = w.column_at_numeric(c, r)}
		return v
	}
	if design.trials != "" {new.trials = numeric(df, design.trials, kept[:], allocator)}
	if design.offset != "" {new.offset = numeric(df, design.offset, kept[:], allocator)}
	ns := len(design.smooth_columns)
	if ns > 0 {
		new.smooth_x = make([]f64, m * ns, allocator)
		for name, k in design.smooth_columns {
			v := numeric(df, name, kept[:], ta)
			for i in 0 ..< m {new.smooth_x[i * ns + k] = v[i]}
		}
	}
	// groups by label: fitted ones keep their index, unknown labels share
	// new indices from G on, nulls are -1
	nt := len(design.group_columns)
	gs := make([][]int, nt, allocator)
	for name, t in design.group_columns {
		gs[t] = _df_new_groups(df, name, design.group_labels[t], kept[:], allocator) or_return
	}
	if nt > 0 {
		new.groups = gs[0]
		if nt > 1 {
			new.more_groups = make([][]int, nt - 1, allocator)
			copy(new.more_groups, gs[1:])
		}
	}
	delete(gs, allocator)
	rows = make([]int, m, allocator)
	copy(rows, kept[:])
	return x, new, rows, true
}

// Frees the slices of a Glm_New_Data from glm_design_new
glm_new_data_destroy :: proc(new: ^Glm_New_Data, allocator := context.allocator) {
	delete(new.groups, allocator)
	for g in new.more_groups {delete(g, allocator)}
	delete(new.more_groups, allocator)
	delete(new.trials, allocator)
	delete(new.offset, allocator)
	delete(new.zi_x, allocator)
	delete(new.smooth_x, allocator)
	delete(new.aux_x, allocator)
	new^ = {}
}

// a column by name
@(private)
_df_column :: proc(df: ^w.DataFrame, name: string) -> (c: ^w.Column, ok: bool) {
	idx, found := df.name_to_index[name]
	if !found {return nil, false}
	return &df.columns[idx], true
}

// adds the variables of model terms ("a", "a:b", "a*b") to req, each once
@(private)
_df_add_vars :: proc(req: ^[dynamic]string, terms: []string) {
	for t in terms {
		for part in strings.split_multi(t, {"*", ":"}, context.temp_allocator) {
			nm := strings.trim_space(part)
			if nm != "" && !slice.contains(req[:], nm) {append(req, nm)}
		}
	}
}

// The groups 0 .. G-1 of the DataFrame rows `rows` of a grouping column,
// numbering only the labels present in those rows (in sorted label order),
// and those labels: g in the temp allocator, the labels (slice and strings)
// in allocator
@(private)
_df_groups :: proc(
	df: ^w.DataFrame,
	name: string,
	rows: []int,
	allocator: mem.Allocator,
) -> (
	g: []int,
	labels: []string,
	ok: bool,
) {
	ta := context.temp_allocator
	codes, all := st.factor_codes(df, name, ta) or_return
	remap := make([]int, len(all), ta)
	for &v in remap {v = -1}
	for r in rows {remap[codes[r]] = 0}
	n_used := 0
	for &v in remap {
		if v == 0 {
			v = n_used
			n_used += 1
		}
	}
	g = make([]int, len(rows), ta)
	for r, i in rows {g[i] = remap[codes[r]]}
	labels = make([]string, n_used, allocator)
	for v, l in remap {if v >= 0 {labels[v] = strings.clone(all[l], allocator)}}
	return g, labels, true
}

// New rows' groups by label against a fit's labels: a fitted label keeps
// its index, unknown labels share new indices from G on, nulls are -1
@(private)
_df_new_groups :: proc(
	df: ^w.DataFrame,
	name: string,
	fitted: []string,
	rows: []int,
	allocator: mem.Allocator,
) -> (
	g: []int,
	ok: bool,
) {
	ta := context.temp_allocator
	codes, labels := st.factor_codes(df, name, ta) or_return
	next := len(fitted)
	idx := make([]int, len(labels), ta)
	for l, k in labels {
		j, found := slice.linear_search(fitted, l)
		if found {idx[k] = j} else {idx[k] = next; next += 1}
	}
	g = make([]int, len(rows), allocator)
	for r, i in rows {g[i] = idx[codes[r]] if codes[r] >= 0 else -1}
	return g, true
}

// The rows of a design x (p columns, one row per DataFrame row in prow,
// ascending) that are in kept (ascending), as a len(kept) x p array
@(private)
_df_pick :: proc(x: []f64, p: int, prow: []int, kept: []int, allocator: mem.Allocator) -> []f64 {
	out := make([]f64, len(kept) * p, allocator)
	k := 0
	for r, i in prow {
		for k < len(kept) && kept[k] < r {k += 1}
		if k < len(kept) && kept[k] == r {copy(out[k * p:(k + 1) * p], x[i * p:(i + 1) * p])}
	}
	return out
}
