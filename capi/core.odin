package capi

import "base:runtime"
import w "../wotan/core"

// The type of a DataFrame column
Core_Column_Type :: enum i32 {
	Invalid, // no such column
	Int,
	Float,
	Bool,
	String,
	Date,
	Time,
	Datetime,
	Duration,
}
#assert(len(Core_Column_Type) == len(w.ColumnType))

// A DataFrame: named, typed columns of equal length. Build it column by
// column, or read it from a file (wotan_importer_*); free it with
// wotan_core_dataframe_free. The *_from_df functions take it.
Core_Dataframe :: struct {
	df: w.DataFrame,
}

// An empty DataFrame
@(export, link_name = "wotan_core_dataframe_new")
wotan_core_dataframe_new :: proc "c" (out: ^^Core_Dataframe) -> Status {
	context = runtime.default_context()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_core_dataframe_new: out is NULL")}
	out^ = new_clone(Core_Dataframe{w.dataframe_new()})
	return .Ok
}

// Frees the DataFrame (NULL is ignored).
@(export, link_name = "wotan_core_dataframe_free")
wotan_core_dataframe_free :: proc "c" (h: ^Core_Dataframe) {
	if h == nil {return}
	context = runtime.default_context()
	w.destroy_dataframe(&h.df)
	free(h)
}

// The number of rows
@(export, link_name = "wotan_core_dataframe_rows")
wotan_core_dataframe_rows :: proc "c" (h: ^Core_Dataframe) -> i64 {
	if h == nil {return 0}
	return i64(h.df.rows)
}

// The number of columns
@(export, link_name = "wotan_core_dataframe_cols")
wotan_core_dataframe_cols :: proc "c" (h: ^Core_Dataframe) -> i64 {
	if h == nil {return 0}
	return i64(len(h.df.columns))
}

// Copies the name of column j into out_buf (with a NUL); returns its length,
// or -1 when there is no column j.
@(export, link_name = "wotan_core_dataframe_column_name")
wotan_core_dataframe_column_name :: proc "c" (h: ^Core_Dataframe, j: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || j < 0 || j >= i64(len(h.df.columns)) {return -1}
	return _copy_string(h.df.columns[j].name, out_buf, buf_len)
}

// The type of the column called name; Invalid when there is none
@(export, link_name = "wotan_core_dataframe_column_type")
wotan_core_dataframe_column_type :: proc "c" (h: ^Core_Dataframe, name: cstring) -> Core_Column_Type {
	if h == nil || name == nil {return .Invalid}
	context = runtime.default_context()
	i, ok := h.df.name_to_index[string(name)]
	if !ok {return .Invalid}
	return Core_Column_Type(h.df.columns[i].type)
}

// the column called name, or a message
@(private = "file")
_column :: proc(h: ^Core_Dataframe, name: cstring) -> (^w.Column, string) {
	if h == nil || name == nil {return nil, "the DataFrame or the name is NULL"}
	i, ok := h.df.name_to_index[string(name)]
	if !ok {return nil, "no column of that name"}
	return &h.df.columns[i], ""
}

// checks before adding a column of n values called name
@(private = "file")
_can_add :: proc(fn: string, h: ^Core_Dataframe, name: cstring, n: i64) -> (Status, bool) {
	if h == nil || name == nil || string(name) == "" || n < 0 {
		return _fail_in(.Invalid_Argument, fn, "the DataFrame or the name is NULL, or n is negative"), false
	}
	if string(name) in h.df.name_to_index {
		return _fail_in(.Invalid_Argument, fn, "a column of that name exists"), false
	}
	if len(h.df.columns) > 0 && int(n) != h.df.rows {
		return _fail_in(.Invalid_Argument, fn, "the column's length differs from the DataFrame's rows"), false
	}
	return .Ok, true
}

@(private = "file")
_add :: proc(h: ^Core_Dataframe, col: w.Column, name: cstring) {
	col := col
	w.column_own_name(&col, string(name)) // the caller's string may not outlive the call
	w.add_column(&h.df, col)
}

// Adds a Float column of n values (NaN stays NaN).
@(export, link_name = "wotan_core_dataframe_add_f64")
wotan_core_dataframe_add_f64 :: proc "c" (h: ^Core_Dataframe, name: cstring, values: [^]f64, n: i64) -> Status {
	context = runtime.default_context()
	_clear_error()
	if st, ok := _can_add("wotan_core_dataframe_add_f64", h, name, n); !ok {return st}
	v, vok := _slice(values, n)
	if !vok {return _fail(.Invalid_Argument, "wotan_core_dataframe_add_f64: values is NULL")}
	_add(h, w.column_from_floats("", v), name)
	return .Ok
}

// Adds an Int column of n values.
@(export, link_name = "wotan_core_dataframe_add_i64")
wotan_core_dataframe_add_i64 :: proc "c" (h: ^Core_Dataframe, name: cstring, values: [^]i64, n: i64) -> Status {
	context = runtime.default_context()
	_clear_error()
	if st, ok := _can_add("wotan_core_dataframe_add_i64", h, name, n); !ok {return st}
	v, vok := _slice(values, n)
	if !vok {return _fail(.Invalid_Argument, "wotan_core_dataframe_add_i64: values is NULL")}
	_add(h, w.column_from_ints("", transmute([]int)v), name)
	return .Ok
}

// Adds a Bool column of n values (0 = false).
@(export, link_name = "wotan_core_dataframe_add_bool")
wotan_core_dataframe_add_bool :: proc "c" (h: ^Core_Dataframe, name: cstring, values: [^]i32, n: i64) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if st, ok := _can_add("wotan_core_dataframe_add_bool", h, name, n); !ok {return st}
	v, vok := _bools(values, n)
	if !vok {return _fail(.Invalid_Argument, "wotan_core_dataframe_add_bool: values is NULL")}
	_add(h, w.column_from_bools("", v), name)
	return .Ok
}

// Adds a String column of n texts; a NULL entry is a missing value. The
// texts are copied.
@(export, link_name = "wotan_core_dataframe_add_string")
wotan_core_dataframe_add_string :: proc "c" (h: ^Core_Dataframe, name: cstring, values: [^]cstring, n: i64) -> Status {
	context = runtime.default_context()
	_clear_error()
	if st, ok := _can_add("wotan_core_dataframe_add_string", h, name, n); !ok {return st}
	v, vok := _slice(values, n)
	if !vok {return _fail(.Invalid_Argument, "wotan_core_dataframe_add_string: values is NULL")}
	col := w.column_new("", .String, len(v))
	for s in v {
		if s == nil {w.append_null(&col)} else {w.append_string(&col, string(s))}
	}
	_add(h, col, name)
	return .Ok
}

// Copies a Float or Int column into out (at least rows values); missing
// values become NaN.
@(export, link_name = "wotan_core_dataframe_get_f64")
wotan_core_dataframe_get_f64 :: proc "c" (h: ^Core_Dataframe, name: cstring, out: [^]f64, out_len: i64) -> Status {
	context = runtime.default_context()
	_clear_error()
	col, msg := _column(h, name)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_core_dataframe_get_f64", msg)}
	if out == nil || out_len < i64(col.len) {return _fail(.Invalid_Argument, "wotan_core_dataframe_get_f64: out is NULL or shorter than the rows")}
	#partial switch col.type {
	case .Float:
		for i in 0 ..< col.len {
			v, null := w.column_at_float(col, i)
			out[i] = transmute(f64)u64(0x7FF8_0000_0000_0000) if null else v
		}
	case .Int:
		for i in 0 ..< col.len {
			v, null := w.column_at_int(col, i)
			out[i] = transmute(f64)u64(0x7FF8_0000_0000_0000) if null else f64(v)
		}
	case:
		return _fail(.Invalid_Argument, "wotan_core_dataframe_get_f64: the column is neither Float nor Int")
	}
	return .Ok
}

// Copies an Int or Bool column into out (at least rows values); missing
// values become 0 (see wotan_core_dataframe_is_null).
@(export, link_name = "wotan_core_dataframe_get_i64")
wotan_core_dataframe_get_i64 :: proc "c" (h: ^Core_Dataframe, name: cstring, out: [^]i64, out_len: i64) -> Status {
	context = runtime.default_context()
	_clear_error()
	col, msg := _column(h, name)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_core_dataframe_get_i64", msg)}
	if out == nil || out_len < i64(col.len) {return _fail(.Invalid_Argument, "wotan_core_dataframe_get_i64: out is NULL or shorter than the rows")}
	#partial switch col.type {
	case .Int:
		for i in 0 ..< col.len {
			v, _ := w.column_at_int(col, i)
			out[i] = i64(v)
		}
	case .Bool:
		for i in 0 ..< col.len {
			v, _ := w.column_at_bool(col, i)
			out[i] = 1 if v else 0
		}
	case:
		return _fail(.Invalid_Argument, "wotan_core_dataframe_get_i64: the column is neither Int nor Bool")
	}
	return .Ok
}

// 1 if the value in row of the column is missing, 0 if not, -1 for an
// unknown column or a row out of range
@(export, link_name = "wotan_core_dataframe_is_null")
wotan_core_dataframe_is_null :: proc "c" (h: ^Core_Dataframe, name: cstring, row: i64) -> i32 {
	context = runtime.default_context()
	col, msg := _column(h, name)
	if msg != "" || row < 0 || row >= i64(col.len) {return -1}
	return 1 if w.is_null(col, int(row)) else 0
}

// Copies the value in row of the column, of any type, as text into out_buf
// (with a NUL); returns its length, -1 for an unknown column or a row out of
// range. A missing value is "".
@(export, link_name = "wotan_core_dataframe_get_string")
wotan_core_dataframe_get_string :: proc "c" (h: ^Core_Dataframe, name: cstring, row: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	col, msg := _column(h, name)
	if msg != "" || row < 0 || row >= i64(col.len) {return -1}
	if w.is_null(col, int(row)) {return _copy_string("", out_buf, buf_len)}
	return _copy_string(w.column_value_string(col, int(row)), out_buf, buf_len)
}
