package capi

// The C interface of wotan: a shared library that C, C++, Rust, Python, Java
// and any other language with a C foreign function interface can call. Build
// it with
//
//     odin build capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
//
// (wotan.so on Linux, wotan.dylib on macOS), which also writes the import
// library wotan.lib on Windows. On Windows use lld: the default linker
// writes an import library that MSVC's link.exe rejects.
//
// The package has two parts. The hand-written files (this one, bayes.odin,
// core.odin, importer.odin) wrap what needs handles, callbacks or options structs. The
// gen_*.odin files are written by tools/capi_gen from the public procedures
// of the wrapped packages. The generator also writes the header wotan.h from
// all of them; never edit either by hand. docs/capi_guide.md is the guide.
//
// Rules for the hand-written files, which the header generator relies on:
//   - Exported procedures use the "c" calling convention, are named
//     wotan_<package>_<procedure> (link_name the same) and return a Status
//     when they can fail; their first statement sets the context.
//   - Types are named <Package>_<Type>; they become wotan_<package>_<type>.
//     Enums are `enum i32`. A struct whose fields all have a C type becomes a
//     C struct; any other struct (for example one holding a wotan result)
//     becomes an opaque handle.
//   - Pointer parameters the function writes are named out... (or grad in a
//     log density); all others are const in C.
//   - Temp memory is rolled back with runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD,
//     never free_all: an Odin caller on the same thread keeps its own.
//   - Inputs are checked before wotan sees them: an assert or a failed bounds
//     check inside wotan would end the calling process.

import "base:runtime"
import fin "../wotan/finance"
import "core:math/rand"
import "core:mem"
import "core:slice"
import "core:strings"
import la "../wotan/linalg"
import "../wotan/util"

#assert(size_of(int) == 8, "the C interface assumes a 64-bit target")

// The version of the interface; it changes when a function or struct changes incompatibly.
API_VERSION :: 1

// The result of a function that can fail
Status :: enum i32 {
	Ok               = 0,
	Invalid_Argument = 1, // a NULL pointer, a negative length, an enum value out of range, ...
	Failed           = 2, // wotan rejected the input, or the computation failed
}

@(private = "file", thread_local)
_error_buf: [512]u8

@(private)
_fail :: proc(status: Status, msg: string) -> Status {
	n := min(len(msg), len(_error_buf) - 1)
	copy(_error_buf[:n], msg)
	_error_buf[n] = 0
	return status
}

@(private)
_clear_error :: proc() {
	_error_buf[0] = 0
}

// a slice over n values at p; ok = false for a negative n or a nil pointer
// with n > 0
@(private)
_slice :: proc(p: [^]$T, n: i64) -> ([]T, bool) {
	if n < 0 || (p == nil && n > 0) {return nil, false}
	if n == 0 {return nil, true}
	return p[:n], true
}

// count slices from count pointers and lengths, in the temp allocator
@(private)
_slices :: proc(p: [^][^]f64, lens: [^]i64, count: i64) -> ([][]f64, bool) {
	if count < 0 || (count > 0 && (p == nil || lens == nil)) {return nil, false}
	out := make([][]f64, count, context.temp_allocator)
	for i in 0 ..< count {
		s, ok := _slice(p[i], lens[i])
		if !ok {return nil, false}
		out[i] = s
	}
	return out, true
}

// count []int from count pointers and lengths, in the temp allocator
@(private)
_int_slices :: proc(p: [^][^]i64, lens: [^]i64, count: i64) -> ([][]int, bool) {
	if count < 0 || (count > 0 && (p == nil || lens == nil)) {return nil, false}
	out := make([][]int, count, context.temp_allocator)
	for i in 0 ..< count {
		s, ok := _slice(p[i], lens[i])
		if !ok {return nil, false}
		out[i] = transmute([]int)s
	}
	return out, true
}

// n booleans from 32-bit integers, in the temp allocator
@(private)
_bools :: proc(p: [^]i32, n: i64) -> (out: []bool, ok: bool) {
	s := _slice(p, n) or_return
	out = make([]bool, len(s), context.temp_allocator)
	for v, i in s {out[i] = v != 0}
	return out, true
}

// n strings from C strings (NULL = ""), in the temp allocator; the bytes stay the caller's
@(private)
_strings :: proc(p: [^]cstring, n: i64) -> (out: []string, ok: bool) {
	s := _slice(p, n) or_return
	out = make([]string, len(s), context.temp_allocator)
	for v, i in s {out[i] = string(v)}
	return out, true
}

// copies s into buf with a terminating NUL (cut to buf_len - 1 bytes);
// returns the length of s, so a caller can size the buffer and call again
@(private)
_copy_string :: proc "contextless" (s: string, buf: [^]byte, buf_len: i64) -> i64 {
	if buf != nil && buf_len > 0 {
		k := min(i64(len(s)), buf_len - 1)
		for i in 0 ..< k {buf[i] = s[i]}
		buf[k] = 0
	}
	return i64(len(s))
}

// _fail with the message "fn: msg"
@(private)
_fail_in :: proc(status: Status, fn, msg: string) -> Status {
	buf: [512]u8
	n := copy(buf[:], fn)
	n += copy(buf[n:], ": ")
	n += copy(buf[n:], msg)
	return _fail(status, string(buf[:n]))
}

// the message of a nested options struct's field: "options.metric is out of
// range" in options.sample becomes "options.sample.metric is out of range"
@(private)
_nested_msg :: proc(field, msg: string) -> string {
	rest := strings.trim_prefix(msg, "options.")
	sep := "." if len(rest) < len(msg) else ": "
	return strings.concatenate({"options.", field, sep, rest}, context.temp_allocator)
}

// the options struct at p, the fields beyond the caller's struct_size left
// at zero (their defaults); a nil p gives all defaults
@(private)
_read_options :: proc(p: rawptr, $T: typeid) -> (o: T, ok: bool) {
	if p == nil {return {}, true}
	size := (^i64)(p)^
	if size < size_of(i64) {return {}, false}
	mem.copy(&o, p, min(int(size), size_of(T)))
	return o, true
}

// The interface version of the loaded library; compare it with WOTAN_API_VERSION.
@(export, link_name = "wotan_api_version")
wotan_api_version :: proc "c" () -> i32 {
	return API_VERSION
}

// The reason the last failed call on this thread failed ("" after a success).
@(export, link_name = "wotan_last_error")
wotan_last_error :: proc "c" () -> cstring {
	return cstring(&_error_buf[0])
}

// Threads used by wotan's parallel loops: 0 = one per logical processor,
// 1 = serial. Set it before calling other functions.
@(export, link_name = "wotan_set_max_threads")
wotan_set_max_threads :: proc "c" (n: i32) {
	util.parallel_max_threads = max(int(n), 0)
}

@(thread_local, private)
_seeded: bool
@(thread_local, private)
_rng: rand.Default_Random_State

// Seeds the random numbers of the calling thread: every later call on this
// thread that draws random numbers (MCMC, simulation, bootstrap) continues
// one stream from the seed, so the same seed and the same calls give the
// same results, bit for bit, on any number of worker threads. 0 returns to
// random seeds (the default).
@(export, link_name = "wotan_set_seed")
wotan_set_seed :: proc "c" (seed: u64) {
	context = runtime.default_context()
	_seeded = seed != 0
	if _seeded {_rng = rand.create(seed)}
}

// The context of an exported function: Odin's default, with the thread's
// generator when wotan_set_seed seeded it
@(private)
_context :: proc "contextless" () -> (c: runtime.Context) {
	// a named result, not context: a change of context inside the if block
	// would end with the block
	c = runtime.default_context()
	if _seeded {c.random_generator = rand.default_random_generator(&_rng)}
	return
}

// An array of doubles a function returned: read it with
// wotan_array_f64_data, free it with wotan_array_f64_free.
Array_F64 :: struct {
	data: []f64,
}

// The values and their number; borrowed until the array is freed.
@(export, link_name = "wotan_array_f64_data")
wotan_array_f64_data :: proc "c" (h: ^Array_F64, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.data))}
	if h == nil {return nil}
	return raw_data(h.data)
}

// Frees the array (NULL is ignored).
@(export, link_name = "wotan_array_f64_free")
wotan_array_f64_free :: proc "c" (h: ^Array_F64) {
	if h == nil {return}
	context = runtime.default_context()
	delete(h.data)
	free(h)
}

// A matrix a function returned: read it with wotan_matrix_f64_data, free it
// with wotan_matrix_f64_free.
Matrix_F64 :: struct {
	value: la.Matrix(f64),
}

// The values in row-major order, with the numbers of rows and columns;
// borrowed until the matrix is freed.
@(export, link_name = "wotan_matrix_f64_data")
wotan_matrix_f64_data :: proc "c" (h: ^Matrix_F64, out_rows: ^i64, out_cols: ^i64) -> [^]f64 {
	if out_rows != nil {out_rows^ = 0 if h == nil else i64(h.value.rows)}
	if out_cols != nil {out_cols^ = 0 if h == nil else i64(h.value.cols)}
	if h == nil {return nil}
	return raw_data(h.value.data)
}

// Frees the matrix (NULL is ignored).
@(export, link_name = "wotan_matrix_f64_free")
wotan_matrix_f64_free :: proc "c" (h: ^Matrix_F64) {
	if h == nil {return}
	context = runtime.default_context()
	la.matrix_free(&h.value)
	free(h)
}

// a row-major matrix from a pointer and its dimensions: a copy in the temp
// allocator (the procedure may overwrite it), or with view the caller's
// memory (a matrix the procedure writes for the caller)
@(private)
_matrix :: proc(p: [^]f64, rows, cols: i64, view := false) -> (m: la.Matrix(f64), ok: bool) {
	if rows < 0 || cols < 0 || (rows > 0 && cols > max(i64) / rows) || (p == nil && rows * cols > 0) {return}
	data := p[:rows * cols]
	if !view {data = slice.clone(data, context.temp_allocator)}
	return {rows = int(rows), cols = int(cols), data = data, allocator = context.temp_allocator}, true
}

// An array of 64-bit integers a function returned: read it with
// wotan_array_i64_data, free it with wotan_array_i64_free.
Array_I64 :: struct {
	data: []i64,
}

// The values and their number; borrowed until the array is freed.
@(export, link_name = "wotan_array_i64_data")
wotan_array_i64_data :: proc "c" (h: ^Array_I64, out_len: ^i64) -> [^]i64 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.data))}
	if h == nil {return nil}
	return raw_data(h.data)
}

// Frees the array (NULL is ignored).
@(export, link_name = "wotan_array_i64_free")
wotan_array_i64_free :: proc "c" (h: ^Array_I64) {
	if h == nil {return}
	context = runtime.default_context()
	delete(h.data)
	free(h)
}

// Bytes a function returned (an encoded PNG): read them with
// wotan_array_u8_data, free them with wotan_array_u8_free.
Array_U8 :: struct {
	data: []u8,
}

// The bytes and their number; borrowed until the array is freed.
@(export, link_name = "wotan_array_u8_data")
wotan_array_u8_data :: proc "c" (h: ^Array_U8, out_len: ^i64) -> [^]u8 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.data))}
	if h == nil {return nil}
	return raw_data(h.data)
}

// Frees the array (NULL is ignored).
@(export, link_name = "wotan_array_u8_free")
wotan_array_u8_free :: proc "c" (h: ^Array_U8) {
	if h == nil {return}
	context = runtime.default_context()
	delete(h.data)
	free(h)
}

// Arrays of values a function returned, one per row (a signal per asset):
// read them with wotan_array_array_f64_count and wotan_array_array_f64_row,
// free them with wotan_array_array_f64_free. Rows may differ in length.
Array_Array_F64 :: struct {
	rows: [][]f64,
}

// The number of rows (0 for NULL).
@(export, link_name = "wotan_array_array_f64_count")
wotan_array_array_f64_count :: proc "c" (h: ^Array_Array_F64) -> i64 {
	return 0 if h == nil else i64(len(h.rows))
}

// Row i and its length; borrowed until the arrays are freed. NULL (and a
// length of 0) for NULL or an index out of range.
@(export, link_name = "wotan_array_array_f64_row")
wotan_array_array_f64_row :: proc "c" (h: ^Array_Array_F64, i: i64, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0}
	if h == nil || i < 0 || i >= i64(len(h.rows)) {return nil}
	if out_len != nil {out_len^ = i64(len(h.rows[i]))}
	return raw_data(h.rows[i])
}

// Frees the rows and the handle (NULL is ignored).
@(export, link_name = "wotan_array_array_f64_free")
wotan_array_array_f64_free :: proc "c" (h: ^Array_Array_F64) {
	if h == nil {return}
	context = runtime.default_context()
	for r in h.rows {delete(r)}
	delete(h.rows)
	free(h)
}

// a []bool result as 0 and 1, the []bool freed
@(private)
_bools_out :: proc(v: []bool) -> []i64 {
	out := make([]i64, len(v))
	for x, i in v {out[i] = 1 if x else 0}
	delete(v)
	return out
}

// A list of texts a function returned (the sheet names of a workbook): read
// it with wotan_string_list_count and wotan_string_list_get, free it with
// wotan_string_list_free.
String_List :: struct {
	items: []string,
}

// The number of texts (0 for NULL).
@(export, link_name = "wotan_string_list_count")
wotan_string_list_count :: proc "c" (h: ^String_List) -> i64 {
	return 0 if h == nil else i64(len(h.items))
}

// Text i, copied into buf (see the text convention); -1 for NULL or an index
// out of range.
@(export, link_name = "wotan_string_list_get")
wotan_string_list_get :: proc "c" (h: ^String_List, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.items)) {return -1}
	return _copy_string(h.items[i], out_buf, buf_len)
}

// Frees the list (NULL is ignored).
@(export, link_name = "wotan_string_list_free")
wotan_string_list_free :: proc "c" (h: ^String_List) {
	if h == nil {return}
	context = runtime.default_context()
	for t in h.items {delete(t)}
	delete(h.items)
	free(h)
}

// A bit_set of an enum as the bits 1 << value (the enum's values start at 0
// and run on)
@(private)
_set_bad :: proc "contextless" (bits: u32, $S: typeid/bit_set[$E]) -> bool {
	n := u32(len(E))
	return n < 32 && bits >> n != 0
}

@(private)
_set_of :: proc "contextless" (bits: u32, $S: typeid/bit_set[$E]) -> (s: S) {
	for e in E {if bits & (1 << u32(e)) != 0 {s += {e}}}
	return
}

@(private)
_set_in :: proc "contextless" (bits: u32, $S: typeid/bit_set[$E]) -> (S, bool) {
	if _set_bad(bits, S) {return {}, false}
	return _set_of(bits, S), true
}

@(private)
_set_out :: proc "contextless" (s: $S/bit_set[$E]) -> (bits: u32) {
	for e in s {bits |= 1 << u32(e)}
	return
}

// A complex number
Complex :: struct {
	re: f64,
	im: f64,
}

@(private)
_complex_out :: proc "contextless" (z: complex128) -> Complex {return {real(z), imag(z)}}

// The kind of a Finance_Rate_Curve
Finance_Rate_Curve_Kind :: enum i32 {
	Flat        = 0, // a flat continuously compounded rate: P(0, t) = exp(-rate t)
	Yield_Curve = 1, // a bootstrapped curve (curve: a wotan_finance_yieldcurve *)
	Discount_Fn = 2, // your discount function P(0, t)
}

// A discount function P(0, t) for a Finance_Rate_Curve; user_data is the
// curve's. It may be called from several threads at once.
Finance_Rate_Curve_Fn :: #type proc "c" (t: f64, user_data: rawptr) -> f64

// The initial discount curve of the Hull-White and G2++ pricers
// (finance.Rate_Curve): set kind and its field
Finance_Rate_Curve :: struct {
	kind:      Finance_Rate_Curve_Kind,
	rate:      f64, // Flat
	curve:     rawptr, // Yield_Curve: a wotan_finance_yieldcurve * (borrowed)
	fn:        Finance_Rate_Curve_Fn, // Discount_Fn
	user_data: rawptr, // Discount_Fn: passed to fn
}

// A CPI index: published monthly fixings and, optionally, a zero inflation
// curve (borrowed) that forecasts the months after them. Make it with
// wotan_finance_cpi_index_new, free it with wotan_finance_cpi_index_free.
Finance_CPIIndex :: struct {
	value: fin.CPIIndex,
}
