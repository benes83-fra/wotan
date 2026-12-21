package capi

// The C interface of wotan: a shared library that C, C++, Rust, Python, Java
// and any other language with a C foreign function interface can call. Build
// it with
//
//     odin build wotan/capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
//
// (wotan.so on Linux, wotan.dylib on macOS), which also writes the import
// library wotan.lib on Windows. On Windows use lld: the default linker
// writes an import library that MSVC's link.exe rejects.
//
// The package has two parts. The hand-written files (this one, bayes.odin,
// finance.odin) wrap what needs handles, callbacks or options structs. The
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

import "core:mem"
import "../util"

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
