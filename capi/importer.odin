package capi

import "base:runtime"
import ex "../wotan/exporter"
import io "../wotan/importer"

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
