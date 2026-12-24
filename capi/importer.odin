package capi

import "base:runtime"
import "core:slice"
import ex "../wotan/exporter"
import io "../wotan/importer"
import w "../wotan/core"

// Reads a CSV file (comma-separated, a header row, types inferred) into a
// new DataFrame.
@(export, link_name = "wotan_importer_csv_load")
wotan_importer_csv_load :: proc "c" (path: cstring, out: ^^Core_Dataframe) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_csv_load: path or out is NULL")}
	out^ = nil
	df, ok := io.try_csv_load(string(path))
	if !ok {return _fail(.Failed, "wotan_importer_csv_load: the file cannot be read or parsed")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads a Parquet file into a new DataFrame.
@(export, link_name = "wotan_importer_parquet_load")
wotan_importer_parquet_load :: proc "c" (path: cstring, out: ^^Core_Dataframe) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_parquet_load: path or out is NULL")}
	out^ = nil
	df, ok := io.parquet_load(string(path))
	if !ok {return _fail(.Failed, "wotan_importer_parquet_load: the file cannot be read")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Writes the DataFrame as a CSV file (comma-separated, a header row).
@(export, link_name = "wotan_exporter_csv_save")
wotan_exporter_csv_save :: proc "c" (h: ^Core_Dataframe, path: cstring) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_csv_save: the DataFrame or path is NULL")}
	if !ex.csv_save(&h.df, string(path)) {return _fail(.Failed, "wotan_exporter_csv_save: the file cannot be written")}
	return .Ok
}

// Writes the DataFrame as a Parquet file (Snappy compression).
@(export, link_name = "wotan_exporter_parquet_save")
wotan_exporter_parquet_save :: proc "c" (h: ^Core_Dataframe, path: cstring) -> Status {
	context = runtime.default_context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_parquet_save: the DataFrame or path is NULL")}
	if !ex.parquet_save(&h.df, string(path)) {return _fail(.Failed, "wotan_exporter_parquet_save: the file cannot be written")}
	return .Ok
}

// the column types and null tokens of the CSV and JSON loaders: types NULL
// (or types_len 0) infers them; null_tokens NULL takes the defaults
@(private = "file")
_load_args :: proc(fn: string, types: [^]Core_Column_Type, types_len: i64, null_tokens: [^]cstring, null_tokens_len: i64) -> (t: []w.ColumnType, nulls: []string, st: Status) {
	if types != nil && types_len > 0 {
		ct, ok := _slice(types, types_len)
		if !ok {return nil, nil, _fail_in(.Invalid_Argument, fn, "types_len is negative")}
		t = make([]w.ColumnType, len(ct), context.temp_allocator)
		for v, i in ct {
			if v <= .Invalid || v > max(Core_Column_Type) {return nil, nil, _fail_in(.Invalid_Argument, fn, "types holds a value that is not a column type")}
			t[i] = w.ColumnType(v)
		}
	} else if types_len < 0 {
		return nil, nil, _fail_in(.Invalid_Argument, fn, "types_len is negative")
	}
	nulls = slice.clone(io.DEFAULT_NULL_TOKEN, context.temp_allocator)
	if null_tokens != nil {
		ok: bool
		nulls, ok = _strings(null_tokens, null_tokens_len)
		if !ok {return nil, nil, _fail_in(.Invalid_Argument, fn, "null_tokens_len is negative")}
		for v in nulls {if raw_data(v) == nil {return nil, nil, _fail_in(.Invalid_Argument, fn, "null_tokens holds NULL")}}
	}
	return t, nulls, .Ok
}

// Reads a CSV file with a separator sep (',' for commas), column types given
// (one per header field, in order; types NULL infers them) and the texts read
// as null (null_tokens NULL: "NA", "null", "None" and the empty field).
@(export, link_name = "wotan_importer_csv_load_with")
wotan_importer_csv_load_with :: proc "c" (path: cstring, sep: u8, types: [^]Core_Column_Type, types_len: i64, null_tokens: [^]cstring, null_tokens_len: i64, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_csv_load_with: path or out is NULL")}
	out^ = nil
	t, nulls, st := _load_args("wotan_importer_csv_load_with", types, types_len, null_tokens, null_tokens_len)
	if st != .Ok {return st}
	df, ok := io.try_csv_load(string(path), t, sep, nulls)
	if !ok {return _fail(.Failed, "wotan_importer_csv_load_with: the file cannot be read or parsed (or the types do not fit its columns)")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads CSV text held in memory, as wotan_importer_csv_load_with reads a file.
@(export, link_name = "wotan_importer_csv_load_from_string")
wotan_importer_csv_load_from_string :: proc "c" (text: cstring, sep: u8, types: [^]Core_Column_Type, types_len: i64, null_tokens: [^]cstring, null_tokens_len: i64, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || text == nil {return _fail(.Invalid_Argument, "wotan_importer_csv_load_from_string: text or out is NULL")}
	out^ = nil
	t, nulls, st := _load_args("wotan_importer_csv_load_from_string", types, types_len, null_tokens, null_tokens_len)
	if st != .Ok {return st}
	df, ok := io.try_csv_load_from_string(string(text), context.allocator, t, sep, nulls)
	if !ok {return _fail(.Failed, "wotan_importer_csv_load_from_string: the text cannot be parsed (or the types do not fit its columns)")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads a sheet of an Excel workbook (.xlsx): the sheet named sheet, or the
// first sheet if sheet is NULL. The first row holds the column names; types
// are inferred, and date-formatted cells become Date or Datetime columns.
@(export, link_name = "wotan_importer_xlsx_load")
wotan_importer_xlsx_load :: proc "c" (path: cstring, sheet: cstring, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_xlsx_load: path or out is NULL")}
	out^ = nil
	df: w.DataFrame
	ok: bool
	if sheet == nil {
		df, ok = io.try_xlsx_load(string(path))
	} else {
		df, ok = io.try_xlsx_load_sheet(string(path), string(sheet))
	}
	if !ok {return _fail(.Failed, "wotan_importer_xlsx_load: the file cannot be read, is not an .xlsx workbook or has no such sheet")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// The names of the sheets of an Excel workbook (.xlsx), in workbook order.
@(export, link_name = "wotan_importer_xlsx_sheet_names")
wotan_importer_xlsx_sheet_names :: proc "c" (path: cstring, out: ^^String_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_xlsx_sheet_names: path or out is NULL")}
	out^ = nil
	names, ok := io.try_xlsx_sheet_names(string(path))
	if !ok {return _fail(.Failed, "wotan_importer_xlsx_sheet_names: the file cannot be read or is not an .xlsx workbook")}
	out^ = new_clone(String_List{names})
	return .Ok
}

// Reads a <table> of an HTML file: the one whose id attribute is id, or, if
// id is NULL, table number index (0 for the first). The header row (<th>
// cells) gives the column names; types are inferred.
@(export, link_name = "wotan_importer_html_load")
wotan_importer_html_load :: proc "c" (path: cstring, index: i64, id: cstring, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_html_load: path or out is NULL")}
	out^ = nil
	if id == nil && index < 0 {return _fail(.Invalid_Argument, "wotan_importer_html_load: index is negative")}
	df: w.DataFrame
	ok: bool
	if id != nil {
		df, ok = io.try_html_load_table_id(string(path), string(id))
	} else {
		df, ok = io.try_html_load_table_index(string(path), int(index))
	}
	if !ok {return _fail(.Failed, "wotan_importer_html_load: the file cannot be read or has no such table")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads the first <table> of HTML text held in memory.
@(export, link_name = "wotan_importer_html_load_from_string")
wotan_importer_html_load_from_string :: proc "c" (html: cstring, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || html == nil {return _fail(.Invalid_Argument, "wotan_importer_html_load_from_string: html or out is NULL")}
	out^ = nil
	df, ok := io.try_html_load_from_string(string(html))
	if !ok {return _fail(.Failed, "wotan_importer_html_load_from_string: the text holds no table")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads a JSON file holding an array of objects (one row each, the keys
// naming the columns); null_tokens as for wotan_importer_csv_load_with.
@(export, link_name = "wotan_importer_json_load")
wotan_importer_json_load :: proc "c" (path: cstring, null_tokens: [^]cstring, null_tokens_len: i64, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_json_load: path or out is NULL")}
	out^ = nil
	_, nulls, st := _load_args("wotan_importer_json_load", nil, 0, null_tokens, null_tokens_len)
	if st != .Ok {return st}
	df, ok := io.try_json_load(string(path), nulls)
	if !ok {return _fail(.Failed, "wotan_importer_json_load: the file cannot be read or is not an array of objects")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads a JSON Lines file (one object per line).
@(export, link_name = "wotan_importer_jsonl_load")
wotan_importer_jsonl_load :: proc "c" (path: cstring, null_tokens: [^]cstring, null_tokens_len: i64, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_jsonl_load: path or out is NULL")}
	out^ = nil
	_, nulls, st := _load_args("wotan_importer_jsonl_load", nil, 0, null_tokens, null_tokens_len)
	if st != .Ok {return st}
	df, ok := io.try_jsonl_load(string(path), nulls)
	if !ok {return _fail(.Failed, "wotan_importer_jsonl_load: the file cannot be read or a line is not an object")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// Reads only the named columns of a Parquet file (in the order given), which
// skips the others' data.
@(export, link_name = "wotan_importer_parquet_load_columns")
wotan_importer_parquet_load_columns :: proc "c" (path: cstring, columns: [^]cstring, columns_len: i64, out: ^^Core_Dataframe) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_parquet_load_columns: path or out is NULL")}
	out^ = nil
	cols, cok := _strings(columns, columns_len)
	if !cok || columns_len == 0 {return _fail(.Invalid_Argument, "wotan_importer_parquet_load_columns: columns is NULL or empty")}
	for c in cols {if raw_data(c) == nil {return _fail(.Invalid_Argument, "wotan_importer_parquet_load_columns: columns holds NULL")}}
	df, ok := io.parquet_load(string(path), cols)
	if !ok {return _fail(.Failed, "wotan_importer_parquet_load_columns: the file cannot be read or has no such column")}
	out^ = new_clone(Core_Dataframe{df})
	return .Ok
}

// The footer of a Parquet file: its row count, its columns (name, type in a
// DataFrame, type as stored, whether nullable, and why Wotan cannot load it
// if it cannot), its row groups and the writing library. Read it with the
// wotan_importer_parquet_info_* functions, free it with
// wotan_importer_parquet_info_free.
Importer_Parquet_Info :: struct {
	info: io.Parquet_Info,
}

// Reads the footer of the Parquet file at path (the data is not read).
@(export, link_name = "wotan_importer_parquet_info_read")
wotan_importer_parquet_info_read :: proc "c" (path: cstring, out: ^^Importer_Parquet_Info) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil || path == nil {return _fail(.Invalid_Argument, "wotan_importer_parquet_info_read: path or out is NULL")}
	out^ = nil
	info, ok := io.parquet_info(string(path))
	if !ok {return _fail(.Failed, "wotan_importer_parquet_info_read: the file cannot be read or is not a Parquet file")}
	out^ = new_clone(Importer_Parquet_Info{info})
	return .Ok
}

// Frees the footer (NULL is ignored).
@(export, link_name = "wotan_importer_parquet_info_free")
wotan_importer_parquet_info_free :: proc "c" (h: ^Importer_Parquet_Info) {
	if h == nil {return}
	context = runtime.default_context()
	io.destroy_parquet_info(&h.info)
	free(h)
}

// The number of rows (0 for NULL).
@(export, link_name = "wotan_importer_parquet_info_rows")
wotan_importer_parquet_info_rows :: proc "c" (h: ^Importer_Parquet_Info) -> i64 {
	return 0 if h == nil else i64(h.info.rows)
}

// The number of top-level columns (0 for NULL).
@(export, link_name = "wotan_importer_parquet_info_columns")
wotan_importer_parquet_info_columns :: proc "c" (h: ^Importer_Parquet_Info) -> i64 {
	return 0 if h == nil else i64(len(h.info.columns))
}

// The number of row groups (0 for NULL).
@(export, link_name = "wotan_importer_parquet_info_row_groups")
wotan_importer_parquet_info_row_groups :: proc "c" (h: ^Importer_Parquet_Info) -> i64 {
	return 0 if h == nil else i64(len(h.info.row_groups))
}

// The rows of row group g; -1 for NULL or g out of range.
@(export, link_name = "wotan_importer_parquet_info_row_group_rows")
wotan_importer_parquet_info_row_group_rows :: proc "c" (h: ^Importer_Parquet_Info, g: i64) -> i64 {
	if h == nil || g < 0 || g >= i64(len(h.info.row_groups)) {return -1}
	return i64(h.info.row_groups[g].rows)
}

// The name of column j, copied into buf; -1 for NULL or j out of range.
@(export, link_name = "wotan_importer_parquet_info_column_name")
wotan_importer_parquet_info_column_name :: proc "c" (h: ^Importer_Parquet_Info, j: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || j < 0 || j >= i64(len(h.info.columns)) {return -1}
	return _copy_string(h.info.columns[j].name, out_buf, buf_len)
}

// The type column j gets in a DataFrame; INVALID if Wotan cannot load it (see
// wotan_importer_parquet_info_column_reason), for NULL or j out of range.
@(export, link_name = "wotan_importer_parquet_info_column_type")
wotan_importer_parquet_info_column_type :: proc "c" (h: ^Importer_Parquet_Info, j: i64) -> Core_Column_Type {
	if h == nil || j < 0 || j >= i64(len(h.info.columns)) {return .Invalid}
	return Core_Column_Type(h.info.columns[j].type)
}

// The type of column j as stored, such as "INT64 TIMESTAMP(MICROS, UTC)",
// copied into buf; -1 for NULL or j out of range.
@(export, link_name = "wotan_importer_parquet_info_column_parquet_type")
wotan_importer_parquet_info_column_parquet_type :: proc "c" (h: ^Importer_Parquet_Info, j: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || j < 0 || j >= i64(len(h.info.columns)) {return -1}
	return _copy_string(h.info.columns[j].parquet_type, out_buf, buf_len)
}

// 1 if column j may hold nulls, else 0 (also for NULL or j out of range).
@(export, link_name = "wotan_importer_parquet_info_column_nullable")
wotan_importer_parquet_info_column_nullable :: proc "c" (h: ^Importer_Parquet_Info, j: i64) -> i32 {
	if h == nil || j < 0 || j >= i64(len(h.info.columns)) {return 0}
	return 1 if h.info.columns[j].nullable else 0
}

// Why Wotan cannot load column j ("" if it can), copied into buf; -1 for
// NULL or j out of range.
@(export, link_name = "wotan_importer_parquet_info_column_reason")
wotan_importer_parquet_info_column_reason :: proc "c" (h: ^Importer_Parquet_Info, j: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || j < 0 || j >= i64(len(h.info.columns)) {return -1}
	return _copy_string(h.info.columns[j].reason, out_buf, buf_len)
}

// The library that wrote the file, if it says ("" otherwise), copied into
// buf; -1 for NULL.
@(export, link_name = "wotan_importer_parquet_info_created_by")
wotan_importer_parquet_info_created_by :: proc "c" (h: ^Importer_Parquet_Info, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil {return -1}
	return _copy_string(h.info.created_by, out_buf, buf_len)
}

// Writes the DataFrame as a CSV file with the separator sep (',' for commas).
@(export, link_name = "wotan_exporter_csv_save_with")
wotan_exporter_csv_save_with :: proc "c" (h: ^Core_Dataframe, path: cstring, sep: u8) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_csv_save_with: the DataFrame or path is NULL")}
	if !ex.csv_save(&h.df, string(path), sep) {return _fail(.Failed, "wotan_exporter_csv_save_with: the file cannot be written")}
	return .Ok
}

// The DataFrame as CSV text with the separator sep, copied into buf (see the
// text convention); -1 for a NULL DataFrame.
@(export, link_name = "wotan_exporter_csv_string")
wotan_exporter_csv_string :: proc "c" (h: ^Core_Dataframe, sep: u8, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil {return -1}
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	text := ex.csv_string(&h.df, sep, context.temp_allocator)
	return _copy_string(text, out_buf, buf_len)
}

// Writes the DataFrame as an Excel workbook (.xlsx) with one sheet; Date and
// Datetime columns get date formats.
@(export, link_name = "wotan_exporter_xlsx_save")
wotan_exporter_xlsx_save :: proc "c" (h: ^Core_Dataframe, path: cstring) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_xlsx_save: the DataFrame or path is NULL")}
	if !ex.xlsx_save(&h.df, string(path), context.allocator) {return _fail(.Failed, "wotan_exporter_xlsx_save: the file cannot be written")}
	return .Ok
}

// Writes the DataFrame as an HTML <table> (cell text escaped, nulls empty).
@(export, link_name = "wotan_exporter_html_save")
wotan_exporter_html_save :: proc "c" (h: ^Core_Dataframe, path: cstring) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_html_save: the DataFrame or path is NULL")}
	if !ex.try_html_write(&h.df, string(path), context.allocator) {return _fail(.Failed, "wotan_exporter_html_save: the file cannot be written")}
	return .Ok
}

// Writes the DataFrame as a JSON array of objects, one per row.
@(export, link_name = "wotan_exporter_json_save")
wotan_exporter_json_save :: proc "c" (h: ^Core_Dataframe, path: cstring) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_json_save: the DataFrame or path is NULL")}
	if !ex.try_json_write(&h.df, string(path), context.allocator) {return _fail(.Failed, "wotan_exporter_json_save: the file cannot be written")}
	return .Ok
}

// Writes the DataFrame as JSON Lines, one object per row.
@(export, link_name = "wotan_exporter_jsonl_save")
wotan_exporter_jsonl_save :: proc "c" (h: ^Core_Dataframe, path: cstring) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_jsonl_save: the DataFrame or path is NULL")}
	if !ex.try_jsonl_write(&h.df, string(path), context.allocator) {return _fail(.Failed, "wotan_exporter_jsonl_save: the file cannot be written")}
	return .Ok
}

// The codec of Parquet pages
Exporter_Parquet_Compression :: enum i32 {
	None,
	Snappy, // the default of wotan_exporter_parquet_save, as in pandas
	Gzip, // a little larger than Zstd and several times slower
	Lz4, // written as LZ4_RAW
	Zstd, // smaller than Snappy, a little slower
}
#assert(len(Exporter_Parquet_Compression) == len(ex.Parquet_Compression))

// Writes the DataFrame as a Parquet file with the codec compression, at
// compression_level for Zstd (1 to 12) or Gzip (1 to 9; 0 takes the codec's
// default, levels out of range are clamped), row_group_rows rows per row group
// (0: 1048576), and String columns dictionary-encoded if dictionary is 1
// while the dictionary stays under 1 MiB.
@(export, link_name = "wotan_exporter_parquet_save_with")
wotan_exporter_parquet_save_with :: proc "c" (h: ^Core_Dataframe, path: cstring, compression: Exporter_Parquet_Compression, compression_level: i64, row_group_rows: i64, dictionary: i32) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if h == nil || path == nil {return _fail(.Invalid_Argument, "wotan_exporter_parquet_save_with: the DataFrame or path is NULL")}
	if compression < min(Exporter_Parquet_Compression) || compression > max(Exporter_Parquet_Compression) {return _fail(.Invalid_Argument, "wotan_exporter_parquet_save_with: compression is out of range")}
	if row_group_rows < 0 {return _fail(.Invalid_Argument, "wotan_exporter_parquet_save_with: row_group_rows is negative")}
	rg := int(row_group_rows) if row_group_rows > 0 else 1 << 20
	if !ex.parquet_save(&h.df, string(path), ex.Parquet_Compression(compression), rg, dictionary != 0, int(compression_level)) {
		return _fail(.Failed, "wotan_exporter_parquet_save_with: the file cannot be written")
	}
	return .Ok
}
