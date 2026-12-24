package tests

import c "../capi"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"

// Handles in the C interface (capi), called through its exported
// procedures:
//
// - a fitted model as a handle: Doll and Hill's British doctors (Poisson
//   with log person-years as the offset, set in an options struct) give the
//   coefficients, standard errors, deviance and names of st.glm; a name
//   copied into a short buffer is cut and NUL-terminated, the full length
//   returned; predictions from the handle (an array handle) equal
//   st.glm_predict;
// - a DataFrame built column by column: rows, columns, names, types, values
//   back as numbers and text, missing strings; glm_from_df on it equals glm
//   on the arrays; written to CSV and Parquet and read back with the same
//   values; a column of another length or a repeated name is refused;
// - an array result (p_adjust), an array of structs read row by row (Tukey's
//   HSD on PlantGrowth), Maybe(f64) options (describe with and without the
//   trim), a []bool parameter (Cox model of R's aml data);
// - NULL handles and options without struct_size give Invalid_Argument.
capi_handles_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== C interface: handles (capi) ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	same :: proc(a: [^]f64, n: i64, b: []f64) -> bool {
		if a == nil || int(n) != len(b) {return false}
		for v, i in b {if a[i] != v {return false}}
		return true
	}

	// British doctors: age band, smoker, person-years, coronary deaths
	n := len(_CAPI_BRESLOW)
	y, smoker, age10, logpy := make([]f64, n), make([]f64, n), make([]f64, n), make([]f64, n)
	defer delete(y)
	defer delete(smoker)
	defer delete(age10)
	defer delete(logpy)
	for r, i in _CAPI_BRESLOW {
		y[i], smoker[i], age10[i], logpy[i] = r[3], r[1], (r[0] - 60) / 10, math.ln(r[2])
	}
	want, wok := st.glm(y, {smoker, age10}, {"smoker", "age10"}, .Poisson, {offset = logpy})
	defer st.glm_destroy(&want)

	// 1. a fitted model as a handle
	{
		o: c.Stats_Glm_Options
		c.wotan_stats_glm_options_init(&o)
		o.offset = &logpy[0]
		o.offset_len = i64(n)
		cols := [2][^]f64{&smoker[0], &age10[0]}
		lens := [2]i64{i64(n), i64(n)}
		names := [2]cstring{"smoker", "age10"}
		h: ^c.Stats_Glm_Result
		s := c.wotan_stats_glm(&y[0], i64(n), &cols[0], &lens[0], 2, &names[0], 2, .Poisson, &o, &h)
		ok := s == .Ok && wok
		if ok {
			k: i64
			ok &&= same(c.wotan_stats_glm_result_get_params(h, &k), k, want.params)
			ok &&= same(c.wotan_stats_glm_result_get_std_errors(h, &k), k, want.std_errors)
			ok &&= c.wotan_stats_glm_result_get_deviance(h) == want.deviance
			ok &&= c.wotan_stats_glm_result_get_n(h) == i64(want.n)
			ok &&= c.wotan_stats_glm_result_get_converged(h) == 1
			ok &&= c.wotan_stats_glm_result_get_family(h) == .Poisson
		}
		expect(&passed, &total, ok, fmt.tprintf("glm (British doctors, Poisson, offset in the options): smoking rate ratio %.3f; coefficients, standard errors, deviance of st.glm", math.exp(want.params[1])))

		buf: [64]byte
		short: [4]byte
		nn := c.wotan_stats_glm_result_count_names(h)
		l0 := c.wotan_stats_glm_result_get_names(h, 0, &buf[0], 64)
		l1 := c.wotan_stats_glm_result_get_names(h, 0, &short[0], 4)
		lx := c.wotan_stats_glm_result_get_names(h, 3, &buf[0], 64)
		l2 := c.wotan_stats_glm_result_get_names(h, 2, &buf[0], 64)
		expect(
			&passed,
			&total,
			nn == 3 && l0 == 9 && string(short[:3]) == "Int" && short[3] == 0 && l1 == 9 && lx == -1 && l2 == 5 && string(cstring(&buf[0])) == "age10",
			"names: Intercept, smoker, age10; a short buffer gets a cut, terminated copy and the full length; index out of range: -1",
		)

		cols2 := [2][^]f64{&smoker[0], &age10[0]}
		arr: ^c.Array_F64
		sp := c.wotan_stats_glm_predict(h, &cols2[0], &lens[0], 2, &logpy[0], i64(n), &arr)
		wp, _ := st.glm_predict(&want, {smoker, age10}, logpy)
		defer delete(wp)
		k: i64
		d := c.wotan_array_f64_data(arr, &k)
		expect(&passed, &total, sp == .Ok && same(d, k, wp), "glm_predict from the handle: an array handle with st.glm_predict's values")
		c.wotan_array_f64_free(arr)

		var: ^c.Array_F64
		sn := c.wotan_stats_glm_predict(nil, &cols2[0], &lens[0], 2, nil, 0, &var)
		bad := c.Stats_Glm_Options{}
		hb: ^c.Stats_Glm_Result
		sb := c.wotan_stats_glm(&y[0], i64(n), &cols[0], &lens[0], 2, &names[0], 2, .Poisson, &bad, &hb)
		msg := string(c.wotan_last_error())
		expect(&passed, &total, sn == .Invalid_Argument && var == nil && sb == .Invalid_Argument && hb == nil && msg == "wotan_stats_glm: struct_size of the options is not set", "a NULL model handle, options without struct_size: Invalid_Argument")
		// options with a Maybe(int) field, a procedure that changes the handle
		ro: c.Stats_Robust_Cov_Options
		c.wotan_stats_robust_cov_options_init(&ro)
		ro.type = .HC0
		sr := c.wotan_stats_glm_set_robust_cov(h, &ro)
		hac := ro
		hac.type = .HAC
		hac.has_maxlags = 1
		hac.maxlags = 2
		w2, _ := st.glm(y, {smoker, age10}, {"smoker", "age10"}, .Poisson, {offset = logpy})
		defer st.glm_destroy(&w2)
		_ = st.glm_set_robust_cov(&w2, {type = .HC0})
		rse := c.wotan_stats_glm_result_get_std_errors(h, &k)
		ok2 := sr == .Ok && same(rse, k, w2.std_errors) && c.wotan_stats_glm_result_get_cov_type(h) == .HC0
		h2: ^c.Stats_Glm_Result
		_ = c.wotan_stats_glm(&y[0], i64(n), &cols[0], &lens[0], 2, &names[0], 2, .Poisson, &o, &h2)
		sh := c.wotan_stats_glm_set_robust_cov(h2, &hac)
		w3, _ := st.glm(y, {smoker, age10}, {"smoker", "age10"}, .Poisson, {offset = logpy})
		defer st.glm_destroy(&w3)
		_ = st.glm_set_robust_cov(&w3, {type = .HAC, maxlags = 2})
		ok2 &&= sh == .Ok && same(c.wotan_stats_glm_result_get_std_errors(h2, &k), k, w3.std_errors)
		c.wotan_stats_glm_result_free(h2)
		expect(&passed, &total, ok2, "glm_set_robust_cov changes the handle: HC0, and HAC with maxlags given through has_maxlags, as st.glm_set_robust_cov")
		c.wotan_stats_glm_result_free(h)
	}

	// 2. DataFrames
	{
		df: ^c.Core_Dataframe
		ok := c.wotan_core_dataframe_new(&df) == .Ok
		ints := make([]i64, n)
		defer delete(ints)
		for i in 0 ..< n {ints[i] = i64(_CAPI_BRESLOW[i][0])}
		labels := []cstring{"a", "b", nil, "d", "e", "f", "g", "h", "i", "j"}
		ok &&= c.wotan_core_dataframe_add_f64(df, "deaths", &y[0], i64(n)) == .Ok
		ok &&= c.wotan_core_dataframe_add_f64(df, "smoker", &smoker[0], i64(n)) == .Ok
		ok &&= c.wotan_core_dataframe_add_f64(df, "age10", &age10[0], i64(n)) == .Ok
		ok &&= c.wotan_core_dataframe_add_f64(df, "logpy", &logpy[0], i64(n)) == .Ok
		ok &&= c.wotan_core_dataframe_add_i64(df, "age", &ints[0], i64(n)) == .Ok
		ok &&= c.wotan_core_dataframe_add_string(df, "label", &labels[0], i64(n)) == .Ok
		short := c.wotan_core_dataframe_add_f64(df, "short", &y[0], 3)
		dup := c.wotan_core_dataframe_add_f64(df, "age10", &y[0], i64(n))
		buf: [32]byte
		back: [10]f64
		ages: [10]i64
		ok &&= c.wotan_core_dataframe_rows(df) == i64(n) && c.wotan_core_dataframe_cols(df) == 6
		ok &&= c.wotan_core_dataframe_column_name(df, 4, &buf[0], 32) == 3 && string(cstring(&buf[0])) == "age"
		ok &&= c.wotan_core_dataframe_column_type(df, "label") == .String && c.wotan_core_dataframe_column_type(df, "nope") == .Invalid
		ok &&= c.wotan_core_dataframe_get_f64(df, "age10", &back[0], 10) == .Ok && same(&back[0], 10, age10)
		ok &&= c.wotan_core_dataframe_get_i64(df, "age", &ages[0], 10) == .Ok && ages[9] == 80
		ok &&= c.wotan_core_dataframe_get_f64(df, "age", &back[0], 10) == .Ok && back[0] == 40
		ok &&= c.wotan_core_dataframe_is_null(df, "label", 2) == 1 && c.wotan_core_dataframe_is_null(df, "label", 3) == 0
		ok &&= c.wotan_core_dataframe_get_string(df, "label", 3, &buf[0], 32) == 1 && string(cstring(&buf[0])) == "d"
		ok &&= c.wotan_core_dataframe_get_string(df, "deaths", 1, &buf[0], 32) == 2 && string(cstring(&buf[0])) == "12"
		ok &&= c.wotan_core_dataframe_get_string(df, "label", 2, &buf[0], 32) == 0
		expect(&passed, &total, ok && short == .Invalid_Argument && dup == .Invalid_Argument, "DataFrame column by column: rows, names, types, numbers and text back, a missing string; another length or a repeated name refused")

		preds := []cstring{"smoker", "age10"}
		h: ^c.Stats_Glm_Result
		s := c.wotan_stats_glm_from_df(df, "deaths", &preds[0], 2, .Poisson, nil, nil, "logpy", &h)
		k: i64
		p := c.wotan_stats_glm_result_get_params(h, &k)
		expect(&passed, &total, s == .Ok && same(p, k, want.params), "glm_from_df on the DataFrame (offset column by name) = glm on the arrays")
		c.wotan_stats_glm_result_free(h)

		csv, pq: ^c.Core_Dataframe
		ok = c.wotan_exporter_csv_save(df, "demo_files/capi_frame.csv") == .Ok
		ok &&= c.wotan_importer_csv_load("demo_files/capi_frame.csv", &csv) == .Ok
		ok &&= c.wotan_exporter_parquet_save(df, "demo_files/capi_frame.parquet") == .Ok
		ok &&= c.wotan_importer_parquet_load("demo_files/capi_frame.parquet", &pq) == .Ok
		ok &&= c.wotan_core_dataframe_get_f64(pq, "logpy", &back[0], 10) == .Ok && same(&back[0], 10, logpy)
		ok &&= c.wotan_core_dataframe_get_f64(csv, "age10", &back[0], 10) == .Ok && same(&back[0], 10, age10)
		ok &&= c.wotan_core_dataframe_is_null(pq, "label", 2) == 1 && c.wotan_core_dataframe_rows(csv) == 10
		missing: ^c.Core_Dataframe
		sm := c.wotan_importer_csv_load("demo_files/no_such_file.csv", &missing)
		expect(&passed, &total, ok && sm == .Failed && missing == nil, "the DataFrame written to CSV and Parquet and read back; a missing file: Failed")
		c.wotan_core_dataframe_free(csv)
		c.wotan_core_dataframe_free(pq)

		// the other formats, each written and read back: logpy's bits, the
		// null label and the column types survive
		back_ok :: proc(h: ^c.Core_Dataframe, want: []f64) -> bool {
			b: [10]f64
			if c.wotan_core_dataframe_get_f64(h, "logpy", &b[0], 10) != .Ok {return false}
			for v, i in want {if b[i] != v {return false}}
			return c.wotan_core_dataframe_rows(h) == 10 && c.wotan_core_dataframe_is_null(h, "label", 2) == 1 && c.wotan_core_dataframe_column_type(h, "age") == .Int
		}
		fmt_ok := [6]bool{}
		xl, js, jl, ht, sc, ss, typed, cols: ^c.Core_Dataframe
		names: ^c.String_List
		ok = c.wotan_exporter_xlsx_save(df, "demo_files/capi_frame.xlsx") == .Ok
		ok &&= c.wotan_importer_xlsx_sheet_names("demo_files/capi_frame.xlsx", &names) == .Ok && c.wotan_string_list_count(names) == 1
		sheet: [64]byte
		ok &&= c.wotan_string_list_get(names, 0, &sheet[0], 64) > 0 && c.wotan_string_list_get(names, 1, nil, 0) == -1
		ok &&= c.wotan_importer_xlsx_load("demo_files/capi_frame.xlsx", cstring(&sheet[0]), &xl) == .Ok
		fmt_ok[0] = ok && back_ok(xl, logpy)
		ok = c.wotan_exporter_json_save(df, "demo_files/capi_frame.json") == .Ok && c.wotan_importer_json_load("demo_files/capi_frame.json", nil, 0, &js) == .Ok
		fmt_ok[1] = ok && back_ok(js, logpy)
		ok = c.wotan_exporter_jsonl_save(df, "demo_files/capi_frame.jsonl") == .Ok && c.wotan_importer_jsonl_load("demo_files/capi_frame.jsonl", nil, 0, &jl) == .Ok
		fmt_ok[2] = ok && back_ok(jl, logpy)
		ok = c.wotan_exporter_html_save(df, "demo_files/capi_frame.html") == .Ok && c.wotan_importer_html_load("demo_files/capi_frame.html", 0, nil, &ht) == .Ok
		fmt_ok[3] = ok && back_ok(ht, logpy)
		// semicolons, through a file and through a string
		ok = c.wotan_exporter_csv_save_with(df, "demo_files/capi_frame_semi.csv", ';') == .Ok
		ok &&= c.wotan_importer_csv_load_with("demo_files/capi_frame_semi.csv", ';', nil, 0, nil, 0, &sc) == .Ok
		text_len := c.wotan_exporter_csv_string(df, ';', nil, 0)
		text := make([]byte, text_len + 1)
		defer delete(text)
		ok &&= c.wotan_exporter_csv_string(df, ';', &text[0], text_len + 1) == text_len
		ok &&= c.wotan_importer_csv_load_from_string(cstring(&text[0]), ';', nil, 0, nil, 0, &ss) == .Ok
		fmt_ok[4] = ok && back_ok(sc, logpy) && back_ok(ss, logpy)
		// Parquet with Zstd and row groups of 4 rows: the footer, then two columns
		info: ^c.Importer_Parquet_Info
		ok = c.wotan_exporter_parquet_save_with(df, "demo_files/capi_frame_zstd.parquet", .Zstd, 5, 4, 1) == .Ok
		ok &&= c.wotan_importer_parquet_info_read("demo_files/capi_frame_zstd.parquet", &info) == .Ok
		ok &&= c.wotan_importer_parquet_info_rows(info) == 10 && c.wotan_importer_parquet_info_columns(info) == 6
		ok &&= c.wotan_importer_parquet_info_row_groups(info) == 3 && c.wotan_importer_parquet_info_row_group_rows(info, 2) == 2
		ok &&= c.wotan_importer_parquet_info_column_name(info, 4, &buf[0], 32) == 3 && string(cstring(&buf[0])) == "age"
		ok &&= c.wotan_importer_parquet_info_column_type(info, 4) == .Int && c.wotan_importer_parquet_info_column_nullable(info, 5) == 1
		ok &&= c.wotan_importer_parquet_info_column_parquet_type(info, 3, &buf[0], 32) > 0 && c.wotan_importer_parquet_info_column_reason(info, 3, nil, 0) == 0
		ok &&= c.wotan_importer_parquet_info_column_name(info, 6, nil, 0) == -1
		pick := []cstring{"label", "age"}
		ok &&= c.wotan_importer_parquet_load_columns("demo_files/capi_frame_zstd.parquet", &pick[0], 2, &cols) == .Ok
		ok &&= c.wotan_core_dataframe_cols(cols) == 2 && c.wotan_core_dataframe_column_name(cols, 0, &buf[0], 32) == 5
		ok &&= c.wotan_core_dataframe_get_i64(cols, "age", &ages[0], 10) == .Ok && ages[9] == 80
		fmt_ok[5] = ok
		// given types and null tokens; types that do not fit, a type out of range
		types := []c.Core_Column_Type{.Float, .Float, .Float, .Float, .Float, .String}
		nulls := []cstring{"b"}
		ok = c.wotan_importer_csv_load_with("demo_files/capi_frame.csv", ',', &types[0], 6, &nulls[0], 1, &typed) == .Ok
		ok &&= c.wotan_core_dataframe_column_type(typed, "age") == .Float && c.wotan_core_dataframe_is_null(typed, "label", 1) == 1
		bad: ^c.Core_Dataframe
		ok &&= c.wotan_importer_csv_load_with("demo_files/capi_frame.csv", ',', &types[0], 2, nil, 0, &bad) == .Failed && bad == nil
		types[0] = .Invalid
		ok &&= c.wotan_importer_csv_load_with("demo_files/capi_frame.csv", ',', &types[0], 6, nil, 0, &bad) == .Invalid_Argument
		ok &&= c.wotan_importer_html_load("demo_files/capi_frame.html", 0, "no_such_id", &bad) == .Failed
		ok &&= c.wotan_exporter_parquet_save_with(df, "demo_files/x.parquet", c.Exporter_Parquet_Compression(9), 0, 0, 1) == .Invalid_Argument
		expect(&passed, &total, fmt_ok == {true, true, true, true, true, true} && ok, fmt.tprintf("the DataFrame through Excel (sheet by name), JSON, JSON Lines, HTML, CSV with ';' (file and string) and Parquet with Zstd (footer: rows, row groups, column types; two columns read): bits, nulls and types kept %v; given types and null tokens, and types that do not fit refused", fmt_ok))
		for h in ([]^c.Core_Dataframe{xl, js, jl, ht, sc, ss, typed, cols}) {c.wotan_core_dataframe_free(h)}
		c.wotan_string_list_free(names)
		c.wotan_importer_parquet_info_free(info)
		c.wotan_core_dataframe_free(df)
	}

	// 3. arrays, arrays of structs, Maybe options, booleans
	{
		pv := []f64{0.01, 0.04, 0.03, 0.005, 0.2}
		arr: ^c.Array_F64
		s := c.wotan_stats_p_adjust(&pv[0], 5, .Holm, &arr)
		wa, _ := st.p_adjust(pv, .Holm)
		defer delete(wa)
		k: i64
		expect(&passed, &total, s == .Ok && same(c.wotan_array_f64_data(arr, &k), k, wa), "p_adjust (Holm): an array handle")
		c.wotan_array_f64_free(arr)

		ctrl := []f64{4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14}
		trt1 := []f64{4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69}
		trt2 := []f64{6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26}
		ptrs := [3][^]f64{&ctrl[0], &trt1[0], &trt2[0]}
		lens := [3]i64{10, 10, 10}
		wt, _ := st.tukey_hsd({ctrl, trt1, trt2})
		defer st.tukey_destroy(&wt)
		th: ^c.Stats_Tukey_Result
		s = c.wotan_stats_tukey_hsd(&ptrs[0], &lens[0], 3, 0.95, &th)
		ok := s == .Ok && c.wotan_stats_tukey_result_count_pairs(th) == 3 && c.wotan_stats_tukey_result_get_mse(th) == wt.mse
		for wp, i in wt.pairs {
			gp: c.Stats_Tukey_Pair
			ok &&= c.wotan_stats_tukey_result_get_pairs(th, i64(i), &gp) == .Ok
			ok &&= gp.i == i64(wp.i) && gp.j == i64(wp.j) && gp.diff == wp.diff && gp.p_value == wp.p_value && gp.ci_low == wp.ci_low
		}
		gx: c.Stats_Tukey_Pair
		ok &&= c.wotan_stats_tukey_result_get_pairs(th, 3, &gx) == .Invalid_Argument
		expect(&passed, &total, ok, fmt.tprintf("Tukey's HSD (PlantGrowth): 3 pairs read one by one (trt2 - trt1 p = %.4f); index 3 refused", wt.pairs[2].p_value))
		c.wotan_stats_tukey_result_free(th)

		// the rows of an ANOVA table hold a name: one accessor per field, with the row index
		yall := make([]f64, 30)
		defer delete(yall)
		grp := make([]i64, 30)
		defer delete(grp)
		for v, i in ctrl {yall[i] = v}
		for v, i in trt1 {yall[10 + i], grp[10 + i] = v, 1}
		for v, i in trt2 {yall[20 + i], grp[20 + i] = v, 2}
		wan, _ := st.anova(yall, {transmute([]int)grp}, {"group"})
		defer st.anova_table_destroy(&wan)
		fp := [1][^]i64{&grp[0]}
		fl := [1]i64{30}
		fnm := [1]cstring{"group"}
		ah: ^c.Stats_Anova_Table
		s = c.wotan_stats_anova(&yall[0], 30, &fp[0], &fl[0], 1, &fnm[0], 1, 1, .II, &ah)
		ok = s == .Ok && c.wotan_stats_anova_table_count_terms(ah) == i64(len(wan.terms))
		for t, i in wan.terms {
			nb: [32]byte
			ok &&= c.wotan_stats_anova_table_get_terms_name(ah, i64(i), &nb[0], 32) == i64(len(t.name)) && string(cstring(&nb[0])) == t.name
			ok &&= c.wotan_stats_anova_table_get_terms_df(ah, i64(i)) == t.df && c.wotan_stats_anova_table_get_terms_sum_sq(ah, i64(i)) == t.sum_sq
			ok &&= math.is_nan(t.f) || c.wotan_stats_anova_table_get_terms_f(ah, i64(i)) == t.f
		}
		ok &&= c.wotan_stats_anova_table_get_terms_name(ah, 9, nil, 0) == -1
		expect(&passed, &total, ok, fmt.tprintf("ANOVA (PlantGrowth as a factor): the table's rows read field by field with an index (F = %.3f)", wan.terms[0].f))
		c.wotan_stats_anova_table_free(ah)

		wd0, _ := st.describe(ctrl)
		wd2, _ := st.describe(ctrl, {trim = 0.2})
		d0, d2: c.Stats_Description
		o: c.Stats_Describe_Options
		c.wotan_stats_describe_options_init(&o)
		s0 := c.wotan_stats_describe(&ctrl[0], 10, nil, &d0)
		o.has_trim = 1
		o.trim = 0.2
		s2 := c.wotan_stats_describe(&ctrl[0], 10, &o, &d2)
		expect(&passed, &total, s0 == .Ok && s2 == .Ok && d0.trimmed_mean == wd0.trimmed_mean && d2.trimmed_mean == wd2.trimmed_mean && d0.trimmed_mean != d2.trimmed_mean && d2.sd == wd2.sd, "describe: a Maybe(f64) option (trim) given and not given")

		// fixed-size arrays in and out, NaN marking the unknown of a power calculation
		tea := [4]i64{3, 1, 1, 3} // Fisher's lady tasting tea
		gf: c.Stats_Fisher_Result
		sf := c.wotan_stats_fisher_exact(&tea[0], .Two_Sided, &gf)
		wf, _ := st.fisher_exact({{3, 1}, {1, 3}})
		five: [5]f64
		s5 := c.wotan_stats_fivenum(&ctrl[0], 10, &five[0])
		w5, _ := st.fivenum(ctrl)
		nn: f64
		sp := c.wotan_stats_solve_power_t_two_sample(0.5, math.nan_f64(), 0.05, 0.8, 1, .Two_Sided, &nn)
		wn, _ := st.solve_power_t_two_sample(effect_size = 0.5, power = 0.8)
		expect(
			&passed,
			&total,
			sf == .Ok && gf.p_value == wf.p_value && s5 == .Ok && five == w5 && sp == .Ok && nn == wn,
			fmt.tprintf("Fisher's exact test of a 2 x 2 table (tea tasting, p = %.4f), fivenum's 5 values, solve_power with NaN for the unknown (n = %.2f per group)", gf.p_value, nn),
		)

		event := make([]i32, len(_CAPI_AML_EVENT))
		defer delete(event)
		for e, i in _CAPI_AML_EVENT {event[i] = 1 if e else 0}
		group := make([]f64, len(_CAPI_AML_TIME))
		defer delete(group)
		for i in 11 ..< len(group) {group[i] = 1}
		wc, cok := st.cox_ph(_CAPI_AML_TIME, _CAPI_AML_EVENT, {group}, {"x"})
		defer st.cox_destroy(&wc)
		gp := [1][^]f64{&group[0]}
		gl := [1]i64{i64(len(group))}
		gn := [1]cstring{"x"}
		ch: ^c.Stats_Cox_Result
		s = c.wotan_stats_cox_ph(&_CAPI_AML_TIME[0], 23, &event[0], 23, &gp[0], &gl[0], 1, &gn[0], 1, nil, &ch)
		ok = s == .Ok && cok
		if ok {ok = same(c.wotan_stats_cox_result_get_params(ch, &k), k, wc.params) && same(c.wotan_stats_cox_result_get_std_errors(ch, &k), k, wc.std_errors)}
		expect(&passed, &total, ok, fmt.tprintf("Cox model (aml): event as 0/1 integers; hazard ratio %.3f as st.cox_ph", wc.hazard_ratios[0]))
		c.wotan_stats_cox_result_free(ch)
	}

	fmt.printf("capi handles: %d/%d passed\n", passed, total)
}

// R's survival::aml: weeks to relapse, relapse (1) or censored, maintained (0) or not (1)
@(private = "file")
_CAPI_AML_TIME := []f64{9, 13, 13, 18, 23, 28, 31, 34, 45, 48, 161, 5, 5, 8, 8, 12, 16, 23, 27, 30, 33, 43, 45}
@(private = "file")
_CAPI_AML_EVENT := []bool {
	true, true, false, true, true, false, true, true, false, true, false,
	true, true, true, true, true, false, true, true, true, true, true, true,
}

// boot's breslow (Doll and Hill): age, smoker, person-years, coronary deaths
@(private = "file")
_CAPI_BRESLOW := [10][4]f64 {
	{40, 0, 18790, 2},
	{50, 0, 10673, 12},
	{60, 0, 5710, 28},
	{70, 0, 2585, 28},
	{80, 0, 1462, 31},
	{40, 1, 52407, 32},
	{50, 1, 43248, 104},
	{60, 1, 28612, 206},
	{70, 1, 12663, 186},
	{80, 1, 5317, 102},
}
