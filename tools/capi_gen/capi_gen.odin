package capi_gen

// The generator of wotan's C interface. It does two things:
//
// 1. For each package in PACKAGES it reads the package's source with Odin's
//    own parser and writes wotan/capi/gen_<package>.odin: an exported C
//    wrapper for every public procedure whose signature has a C form (see
//    _param_kind and _result_kind), with mirror structs and enums for the
//    types they use.
// 2. It reads every file of wotan/capi, the hand-written ones and the
//    generated ones, and writes the C header wotan/capi/wotan.h from the
//    exported procedures, types and constants, with their comments.
//
// Run it from the repository root after changing wotan/capi or a wrapped
// package:   odin run tools/capi_gen/cmd
// generate(write = false) only checks that the files are current.

import "core:fmt"
import "core:odin/ast"
import "core:odin/parser"
import "core:odin/tokenizer"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"

// The packages whose procedures are wrapped. Add a package here once its
// procedures validate their input (an assert or a failed bounds check inside
// a wrapped procedure ends the calling process).
Wrapped_Package :: struct {
	name:   string, // the directory under wotan/
	prefix: string, // of the C names: wotan_<prefix>_...
}
PACKAGES := []Wrapped_Package{{"stats", "stats"}}

// Procedures left out although their signature has a C form
EXCLUDE := []string{}

// Slice parameters a wrapped procedure writes (package.procedure.parameter).
// They are named out_<name> in C, which makes them non-const in the header.
// Slice parameters whose Odin name starts with out are found without this.
OUTPUT_PARAMS := []string{"stats.chi_square_contingency.expected"}

Report :: struct {
	wrapped:    map[string]int, // per package
	skipped:    map[string]int, // per reason
	up_to_date: bool, // every file already had the generated content
	changed:    [dynamic]string, // files that differ (written unless check only)
}

// Generates the wrappers and the header under root (the repository root);
// write = false only compares. Allocates with context.allocator, which
// should be an arena.
generate :: proc(root: string, write: bool) -> (r: Report, ok: bool) {
	r.up_to_date = true
	capi_dir := _join({root, "wotan", "capi"})
	outputs := make(map[string]string)
	for p in PACKAGES {
		code, gok := _wrap_package(root, p, &r)
		if !gok {return r, false}
		outputs[_join({capi_dir, fmt.aprintf("gen_%s.odin", p.name)})] = code
	}
	// the header is built from the package as it will be: the hand-written
	// files on disk and the generated files' new content
	header, hok := _header(capi_dir, outputs)
	if !hok {return r, false}
	outputs[_join({capi_dir, "wotan.h"})] = header
	paths := make([dynamic]string)
	for path in outputs {append(&paths, path)}
	slice.sort(paths[:])
	for path in paths {
		want := outputs[path]
		have, rerr := os.read_entire_file(path, context.allocator)
		if rerr == nil && string(have) == want {continue}
		r.up_to_date = false
		append(&r.changed, path)
		if write {
			if os.write_entire_file(path, transmute([]u8)want) != nil {return r, false}
		}
	}
	return r, true
}

// ---------------------------------------------------------------------------
// Reading a package
// ---------------------------------------------------------------------------

Enum_Info :: struct {
	names:      []string,
	contiguous: bool, // values 0, 1, 2, ... (no explicit values)
}

Package_Info :: struct {
	enums:   map[string]Enum_Info,
	structs: map[string]^ast.Struct_Type,
	procs:   [dynamic]Proc_Decl,
	files:   [dynamic]^ast.File,
}

Proc_Decl :: struct {
	name: string,
	decl: ^ast.Value_Decl,
	lit:  ^ast.Proc_Lit,
	file: ^ast.File,
}

_join :: proc(parts: []string) -> string {
	s, _ := filepath.join(parts)
	return s
}

_parse :: proc(dir: string) -> (pkg: ^ast.Package, ok: bool) {
	p := parser.default_parser({.Optional_Semicolons})
	return parser.parse_package_from_path(dir, &p)
}

_sorted_files :: proc(pkg: ^ast.Package, first := "") -> []^ast.File {
	files := make([dynamic]^ast.File)
	for _, f in pkg.files {append(&files, f)}
	slice.sort_by(files[:], proc(a, b: ^ast.File) -> bool {return a.fullpath < b.fullpath})
	if first != "" {
		for f, i in files {
			if filepath.base(f.fullpath) == first {
				ordered_remove(&files, i)
				inject_at(&files, 0, f)
				break
			}
		}
	}
	return files[:]
}

_is_private :: proc(d: ^ast.Value_Decl, name: string) -> bool {
	if strings.has_prefix(name, "_") {return true}
	for a in d.attributes {
		for e in a.elems {
			#partial switch v in e.derived_expr {
			case ^ast.Ident:
				if v.name == "private" {return true}
			case ^ast.Field_Value:
				if id, iok := v.field.derived_expr.(^ast.Ident); iok && id.name == "private" {return true}
			}
		}
	}
	return false
}

_name_of :: proc(e: ^ast.Expr) -> string {
	if id, ok := e.derived_expr.(^ast.Ident); ok {return id.name}
	return ""
}

_src :: proc(f: ^ast.File, n: ^ast.Node) -> string {
	return f.src[n.pos.offset:n.end.offset]
}

_collect :: proc(pkg: ^ast.Package) -> Package_Info {
	info: Package_Info
	for f in _sorted_files(pkg) {
		append(&info.files, f)
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || vd.is_mutable || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if name == "" {continue}
			#partial switch v in vd.values[0].derived_expr {
			case ^ast.Enum_Type:
				names := make([dynamic]string)
				contiguous := true
				for fe in v.fields {
					#partial switch fv in fe.derived_expr {
					case ^ast.Ident:
						append(&names, fv.name)
					case ^ast.Field_Value:
						append(&names, _name_of(fv.field))
						contiguous = false
					}
				}
				info.enums[name] = {names[:], contiguous && v.base_type == nil}
			case ^ast.Struct_Type:
				if v.poly_params == nil && !v.is_raw_union {info.structs[name] = v}
			case ^ast.Proc_Lit:
				if !_is_private(vd, name) {append(&info.procs, Proc_Decl{name, vd, v, f})}
			}
		}
	}
	return info
}

// ---------------------------------------------------------------------------
// Classifying signatures
// ---------------------------------------------------------------------------

Kind :: enum {
	Unsupported,
	F64,
	Int,
	Bool,
	Enum, // a contiguous enum of the package
	Slice_F64,
	Slice_Int,
	Slice_Slice_F64,
	Flat_Struct, // a struct of scalars, passed as one argument per field
	Struct, // results only: a struct of scalars, nested structs and fixed arrays
	Drop, // the allocator and #caller_location: not passed from C
}

Param :: struct {
	name:      string, // in Odin
	cname:     string, // in C (Odin's name unless it is a C keyword)
	kind:      Kind,
	type_name: string, // of an enum or struct
	default:   string, // the Odin default value, as written
}

C_KEYWORDS := []string {
	"auto", "char", "const", "default", "do", "double", "extern", "float", "goto",
	"int", "long", "register", "restrict", "short", "signed", "sizeof", "static",
	"switch", "typedef", "union", "unsigned", "void", "volatile", "while", "case",
	"break", "continue", "else", "enum", "for", "if", "return", "struct", "inline",
	"true", "false", "bool",
}

_cname :: proc(name: string) -> string {
	if slice.contains(C_KEYWORDS, name) {return fmt.aprintf("%s_", name)}
	return name
}

_scalar_kind :: proc(info: ^Package_Info, name: string) -> (Kind, bool) {
	switch name {
	case "f64":
		return .F64, true
	case "int":
		return .Int, true
	case "bool":
		return .Bool, true
	}
	if e, ok := info.enums[name]; ok && e.contiguous {return .Enum, true}
	return .Unsupported, false
}

// a struct whose fields are all scalars or enums (for parameters)
_flat_struct :: proc(info: ^Package_Info, name: string) -> bool {
	s, ok := info.structs[name]
	if !ok || s.fields == nil || len(s.fields.list) == 0 {return false}
	for f in s.fields.list {
		if .Using in f.flags || f.type == nil {return false}
		if _, sok := _scalar_kind(info, _name_of(f.type)); !sok {return false}
	}
	return true
}

// a struct of scalars, enums, fixed arrays of f64 or int and such structs
// (for results)
_result_struct :: proc(info: ^Package_Info, name: string, depth := 0) -> bool {
	if depth > 4 {return false}
	s, ok := info.structs[name]
	if !ok || s.fields == nil || len(s.fields.list) == 0 {return false}
	for f in s.fields.list {
		if .Using in f.flags || f.type == nil {return false}
		if _, _, aok := _fixed_array(f.type); aok {continue}
		n := _name_of(f.type)
		if _, sok := _scalar_kind(info, n); sok {continue}
		if n != "" && _result_struct(info, n, depth + 1) {continue}
		return false
	}
	return true
}

// [N]f64 or [N]int with a literal N: the element type name and N
_fixed_array :: proc(t: ^ast.Expr) -> (elem: string, n: int, ok: bool) {
	a, aok := t.derived_expr.(^ast.Array_Type)
	if !aok || a.len == nil {return}
	lit, lok := a.len.derived_expr.(^ast.Basic_Lit)
	if !lok || lit.tok.kind != .Integer {return}
	e := _name_of(a.elem)
	if e != "f64" && e != "int" {return}
	v := 0
	for c in lit.tok.text {
		if c < '0' || c > '9' {return}
		v = v * 10 + int(c - '0')
	}
	return e, v, true
}

_type_kind :: proc(info: ^Package_Info, t: ^ast.Expr) -> (Kind, string) {
	#partial switch v in t.derived_expr {
	case ^ast.Ident:
		if k, ok := _scalar_kind(info, v.name); ok {return k, v.name}
		if _flat_struct(info, v.name) {return .Flat_Struct, v.name}
	case ^ast.Array_Type:
		if v.len != nil {break}
		switch _name_of(v.elem) {
		case "f64":
			return .Slice_F64, ""
		case "int":
			return .Slice_Int, ""
		}
		if inner, ok := v.elem.derived_expr.(^ast.Array_Type); ok && inner.len == nil && _name_of(inner.elem) == "f64" {
			return .Slice_Slice_F64, ""
		}
	case ^ast.Selector_Expr:
		if v.field.name == "Allocator" {return .Drop, ""}
	}
	return .Unsupported, ""
}

_default_kind :: proc(info: ^Package_Info, e: ^ast.Expr) -> (Kind, string) {
	#partial switch v in e.derived_expr {
	case ^ast.Basic_Lit:
		#partial switch v.tok.kind {
		case .Float:
			return .F64, "f64"
		case .Integer:
			return .Int, "int"
		}
	case ^ast.Unary_Expr:
		if v.op.kind == .Sub && v.expr != nil {return _default_kind(info, v.expr)}
	case ^ast.Ident:
		if v.name == "true" || v.name == "false" {return .Bool, "bool"}
	case ^ast.Selector_Expr:
		base := _name_of(v.expr)
		if base == "context" {return .Drop, ""}
		if en, ok := info.enums[base]; ok && en.contiguous {return .Enum, base}
	case ^ast.Basic_Directive:
		if v.name == "caller_location" {return .Drop, ""}
	}
	return .Unsupported, ""
}

Result :: struct {
	name:      string,
	kind:      Kind,
	type_name: string,
}

Signature :: struct {
	params:  []Param,
	results: []Result,
	has_ok:  bool, // the last result is ok: bool
}

// the C form of a procedure's signature, or the reason it has none
_signature :: proc(info: ^Package_Info, pd: Proc_Decl) -> (sig: Signature, reason: string) {
	pt := pd.lit.type
	if pt.generic || pd.lit.where_clauses != nil {return {}, "generic"}
	params := make([dynamic]Param)
	if pt.params != nil {
		for f in pt.params.list {
			if .Ellipsis in f.flags || .Using in f.flags {return {}, "variadic or using parameter"}
			k: Kind
			tn: string
			if f.type != nil {
				k, tn = _type_kind(info, f.type)
			} else if f.default_value != nil {
				k, tn = _default_kind(info, f.default_value)
			}
			if k == .Unsupported {
				return {}, _reason(f.type if f.type != nil else f.default_value)
			}
			def := _src(pd.file, f.default_value) if f.default_value != nil else ""
			for n in f.names {
				name := _name_of(n)
				if name == "" {return {}, "unnamed parameter"}
				if k == .Drop && name != "allocator" && name != "loc" {
					return {}, "unsupported parameter"
				}
				append(&params, Param{name, _cname(name), k, tn, def})
			}
		}
	}
	results := make([dynamic]Result)
	if pt.results == nil || len(pt.results.list) == 0 {return {}, "no results"}
	for f, fi in pt.results.list {
		k: Kind
		tn := _name_of(f.type) if f.type != nil else ""
		if fa, _, aok := _fixed_array(f.type); aok && fa != "" {
			return {}, "array result"
		}
		if sk, sok := _scalar_kind(info, tn); sok {
			k = sk
		} else if tn != "" && _result_struct(info, tn) {
			k = .Struct
		} else if f.type != nil {
			if a, aok := f.type.derived_expr.(^ast.Array_Type); aok && a.len == nil {
				return {}, "result: slice (needs a handle)"
			}
			if tn != "" && tn in info.structs {return {}, "result: struct holding slices (needs a handle)"}
			return {}, fmt.aprintf("result: %s", _reason(f.type))
		} else {
			return {}, "result without type"
		}
		if len(f.names) == 0 {
			append(&results, Result{"result" if len(pt.results.list) == 1 else fmt.aprintf("result%d", fi), k, tn})
		}
		for n in f.names {append(&results, Result{_name_of(n), k, tn})}
	}
	last := results[len(results) - 1]
	sig.has_ok = last.name == "ok" && last.kind == .Bool
	if sig.has_ok {pop(&results)}
	if len(results) == 0 {return {}, "no results"}
	for p in params {
		for r in results {
			if fmt.tprintf("out_%s", r.name) == p.cname {return {}, "name clash"}
		}
	}
	return {params[:], results[:], sig.has_ok}, ""
}

// a short reason for the report
_reason :: proc(t: ^ast.Expr) -> string {
	if t == nil {return "parameter without type"}
	#partial switch v in t.derived_expr {
	case ^ast.Pointer_Type:
		return "pointer"
	case ^ast.Array_Type:
		return "fixed array" if v.len != nil else "slice of another type"
	case ^ast.Dynamic_Array_Type:
		return "dynamic array"
	case ^ast.Map_Type:
		return "map"
	case ^ast.Selector_Expr:
		return "type of another package (DataFrame, Matrix, ...)"
	case ^ast.Proc_Type:
		return "procedure"
	case ^ast.Ident:
		switch v.name {
		case "string":
			return "string"
		case "rawptr":
			return "rawptr"
		}
		return "struct or enum with other fields"
	}
	return "other"
}

// ---------------------------------------------------------------------------
// Writing the wrappers
// ---------------------------------------------------------------------------

_pascal :: proc(prefix: string) -> string {
	b := strings.builder_make()
	up := true
	for c in prefix {
		if c == '_' {
			strings.write_rune(&b, c)
			up = true
			continue
		}
		strings.write_rune(&b, c - 32 if up && c >= 'a' && c <= 'z' else c)
		up = false
	}
	return strings.to_string(b)
}

_comment_lines :: proc(g: ^ast.Comment_Group) -> []string {
	lines := make([dynamic]string)
	if g == nil {return lines[:]}
	for t in g.list {
		text := t.text
		if strings.has_prefix(text, "//") {
			text = strings.trim_prefix(text[2:], " ")
			append(&lines, strings.trim_right_space(text))
		} else if strings.has_prefix(text, "/*") {
			body := strings.trim_suffix(strings.trim_prefix(text, "/*"), "*/")
			for l in strings.split_lines(body) {
				append(&lines, strings.trim_space(strings.trim_left(strings.trim_space(l), "*")))
			}
		}
	}
	return lines[:]
}

Wrap_State :: struct {
	info:          ^Package_Info,
	pkg:           Wrapped_Package,
	alias:         string, // the import alias in the generated file
	type_prefix:   string, // Stats_
	needed_enums:  map[string]bool,
	needed_struct: [dynamic]string, // nested first
	proc_names:    map[string]bool, // of the wrapped procedures
}

// the mirror type of a package type: Stats_Name, or Stats_Name_Result when
// the package has a wrapped procedure of the same name (C names are lower case)
_mirror :: proc(s: ^Wrap_State, name: string) -> string {
	if strings.to_lower(name) in s.proc_names {return fmt.aprintf("%s%s_Result", s.type_prefix, name)}
	return fmt.aprintf("%s%s", s.type_prefix, name)
}

_need_struct :: proc(s: ^Wrap_State, name: string) {
	if slice.contains(s.needed_struct[:], name) {return}
	st := s.info.structs[name]
	for f in st.fields.list {
		n := _name_of(f.type)
		if e, ok := s.info.enums[n]; ok && e.contiguous {s.needed_enums[n] = true}
		if _, ok := s.info.structs[n]; ok {_need_struct(s, n)}
	}
	append(&s.needed_struct, name)
}

_wrap_package :: proc(root: string, p: Wrapped_Package, r: ^Report) -> (code: string, ok: bool) {
	pkg := _parse(_join({root, "wotan", p.name})) or_return
	info := _collect(pkg)
	s := Wrap_State {
		info        = &info,
		pkg         = p,
		alias       = fmt.aprintf("w_%s", p.name),
		type_prefix = fmt.aprintf("%s_", _pascal(p.prefix)),
	}
	body := strings.builder_make()
	count := 0
	Wrapped :: struct {
		pd:  Proc_Decl,
		sig: Signature,
	}
	wrapped := make([dynamic]Wrapped)
	for pd in info.procs {
		if slice.contains(EXCLUDE, pd.name) {
			r.skipped["excluded"] += 1
			continue
		}
		sig, reason := _signature(&info, pd)
		if reason != "" {
			r.skipped[reason] += 1
			continue
		}
		for &prm in sig.params {
			if slice.contains(OUTPUT_PARAMS, fmt.tprintf("%s.%s.%s", p.name, pd.name, prm.name)) {
				prm.cname = fmt.aprintf("out_%s", prm.name)
			}
		}
		append(&wrapped, Wrapped{pd, sig})
		s.proc_names[pd.name] = true
	}
	for w in wrapped {
		pd, sig := w.pd, w.sig
		for prm in sig.params {
			if prm.kind == .Enum {s.needed_enums[prm.type_name] = true}
		}
		for res in sig.results {
			if res.kind == .Enum {s.needed_enums[res.type_name] = true}
			if res.kind == .Struct {_need_struct(&s, res.type_name)}
		}
		_write_wrapper(&body, &s, pd, sig)
		count += 1
	}
	r.wrapped[p.name] = count

	b := strings.builder_make()
	fmt.sbprintf(&b, "// Code generated by tools/capi_gen from wotan/%s. DO NOT EDIT.\n", p.name)
	fmt.sbprintf(&b, "// Regenerate with: odin run tools/capi_gen/cmd\n\npackage capi\n\n")
	fmt.sbprintf(&b, "import \"base:runtime\"\nimport %s \"../%s\"\n\n", s.alias, p.name)
	enum_names := make([dynamic]string)
	for n in s.needed_enums {append(&enum_names, n)}
	slice.sort(enum_names[:])
	for n in enum_names {
		e := info.enums[n]
		fmt.sbprintf(&b, "%s :: enum i32 {{\n", _mirror(&s, n))
		for f in e.names {fmt.sbprintf(&b, "\t%s,\n", f)}
		fmt.sbprintf(&b, "}}\n#assert(len(%s) == len(%s.%s))\n\n", _mirror(&s, n), s.alias, n)
	}
	for n in s.needed_struct {_write_mirror_struct(&b, &s, n)}
	strings.write_string(&b, strings.to_string(body))
	return strings.to_string(b), true
}

_field_kind :: proc(s: ^Wrap_State, t: ^ast.Expr) -> (kind: Kind, name: string, n: int, elem: string) {
	if e, an, aok := _fixed_array(t); aok {return .Unsupported, "", an, e}
	name = _name_of(t)
	if k, ok := _scalar_kind(s.info, name); ok {return k, name, 0, ""}
	return .Struct, name, 0, ""
}

_write_mirror_struct :: proc(b: ^strings.Builder, s: ^Wrap_State, name: string) {
	st := s.info.structs[name]
	mirror := _mirror(s, name)
	fmt.sbprintf(b, "%s :: struct {{\n", mirror)
	for f in st.fields.list {
		k, tn, n, elem := _field_kind(s, f.type)
		ct: string
		switch {
		case n > 0:
			ct = fmt.aprintf("[%d]%s", n, "f64" if elem == "f64" else "i64")
		case k == .F64:
			ct = "f64"
		case k == .Int:
			ct = "i64"
		case k == .Bool:
			ct = "i32"
		case k == .Enum:
			ct = _mirror(s, tn)
		case:
			ct = _mirror(s, tn)
		}
		comment := strings.join(_comment_lines(f.comment), " ")
		for fname in f.names {
			fmt.sbprintf(b, "\t%s: %s,", _name_of(fname), ct)
			if comment != "" {fmt.sbprintf(b, " // %s", comment)}
			strings.write_string(b, "\n")
		}
	}
	fmt.sbprintf(b, "}}\n\n")
	fmt.sbprintf(b, "@(private)\n_%s :: proc \"contextless\" (v: %s.%s) -> (r: %s) {{\n", strings.to_lower(mirror), s.alias, name, mirror)
	for f in st.fields.list {
		k, tn, n, elem := _field_kind(s, f.type)
		for fn in f.names {
			fname := _name_of(fn)
			switch {
			case n > 0 && elem == "f64":
				fmt.sbprintf(b, "\tr.%s = v.%s\n", fname, fname)
			case n > 0:
				fmt.sbprintf(b, "\tfor i in 0 ..< %d {{r.%s[i] = i64(v.%s[i])}}\n", n, fname, fname)
			case k == .F64:
				fmt.sbprintf(b, "\tr.%s = v.%s\n", fname, fname)
			case k == .Int:
				fmt.sbprintf(b, "\tr.%s = i64(v.%s)\n", fname, fname)
			case k == .Bool:
				fmt.sbprintf(b, "\tr.%s = 1 if v.%s else 0\n", fname, fname)
			case k == .Enum:
				fmt.sbprintf(b, "\tr.%s = %s(v.%s)\n", fname, _mirror(s, tn), fname)
			case:
				fmt.sbprintf(b, "\tr.%s = _%s(v.%s)\n", fname, strings.to_lower(_mirror(s, tn)), fname)
			}
		}
	}
	fmt.sbprintf(b, "\treturn\n}}\n\n")
}

_write_wrapper :: proc(b: ^strings.Builder, s: ^Wrap_State, pd: Proc_Decl, sig: Signature) {
	cfn := fmt.aprintf("wotan_%s_%s", s.pkg.prefix, pd.name)
	// the documentation: the procedure's own, then the defaults
	for l in _comment_lines(pd.decl.docs) {
		strings.write_string(b, "//")
		if l != "" {fmt.sbprintf(b, " %s", l)}
		strings.write_string(b, "\n")
	}
	defaults := make([dynamic]string)
	for prm in sig.params {
		if prm.kind != .Drop && prm.default != "" {
			append(&defaults, fmt.aprintf("%s = %s", prm.cname, _c_default(s, prm)))
		}
	}
	if pd.decl.docs != nil {strings.write_string(b, "//\n")}
	fmt.sbprintf(b, "// Wraps %s.%s.", s.pkg.name, pd.name)
	if len(defaults) > 0 {fmt.sbprintf(b, " Defaults in Odin: %s.", strings.join(defaults[:], ", "))}
	strings.write_string(b, "\n")
	fmt.sbprintf(b, "@(export, link_name = \"%s\")\n%s :: proc \"c\" (\n", cfn, cfn)
	for prm in sig.params {
		switch prm.kind {
		case .F64:
			fmt.sbprintf(b, "\t%s: f64,\n", prm.cname)
		case .Int:
			fmt.sbprintf(b, "\t%s: i64,\n", prm.cname)
		case .Bool:
			fmt.sbprintf(b, "\t%s: i32,\n", prm.cname)
		case .Enum:
			fmt.sbprintf(b, "\t%s: %s,\n", prm.cname, _mirror(s, prm.type_name))
		case .Slice_F64:
			fmt.sbprintf(b, "\t%s: [^]f64,\n\t%s_len: i64,\n", prm.cname, prm.cname)
		case .Slice_Int:
			fmt.sbprintf(b, "\t%s: [^]i64,\n\t%s_len: i64,\n", prm.cname, prm.cname)
		case .Slice_Slice_F64:
			fmt.sbprintf(b, "\t%s: [^][^]f64,\n\t%s_lens: [^]i64,\n\t%s_count: i64,\n", prm.cname, prm.cname, prm.cname)
		case .Flat_Struct:
			st := s.info.structs[prm.type_name]
			for f in st.fields.list {
				k, tn := _type_kind(s.info, f.type)
				for fn in f.names {
					fname := fmt.aprintf("%s_%s", prm.cname, _name_of(fn))
					switch k {
					case .F64:
						fmt.sbprintf(b, "\t%s: f64,\n", fname)
					case .Int:
						fmt.sbprintf(b, "\t%s: i64,\n", fname)
					case .Bool:
						fmt.sbprintf(b, "\t%s: i32,\n", fname)
					case .Enum:
						fmt.sbprintf(b, "\t%s: %s,\n", fname, _mirror(s, tn))
					case .Unsupported, .Slice_F64, .Slice_Int, .Slice_Slice_F64, .Flat_Struct, .Struct, .Drop:
					}
				}
			}
		case .Drop, .Unsupported, .Struct:
		}
	}
	for res in sig.results {
		t: string
		#partial switch res.kind {
		case .F64:
			t = "f64"
		case .Int:
			t = "i64"
		case .Bool:
			t = "i32"
		case .Enum, .Struct:
			t = _mirror(s, res.type_name)
		}
		fmt.sbprintf(b, "\tout_%s: ^%s,\n", res.name, t)
	}
	strings.write_string(b, ") -> Status {\n\tcontext = runtime.default_context()\n\truntime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()\n\t_clear_error()\n")
	// checks and conversions
	for prm in sig.params {
		#partial switch prm.kind {
		case .Slice_F64, .Slice_Int:
			fmt.sbprintf(b, "\ta_%s, %s_ok := _slice(%s, %s_len)\n", prm.cname, prm.cname, prm.cname, prm.cname)
			fmt.sbprintf(b, "\tif !%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL or its length is negative\")}}\n", prm.cname, cfn, prm.cname)
		case .Slice_Slice_F64:
			fmt.sbprintf(b, "\ta_%s, %s_ok := _slices(%s, %s_lens, %s_count)\n", prm.cname, prm.cname, prm.cname, prm.cname, prm.cname)
			fmt.sbprintf(b, "\tif !%s_ok {{return _fail(.Invalid_Argument, \"%s: %s, %s_lens or %s_count is not valid\")}}\n", prm.cname, cfn, prm.cname, prm.cname, prm.cname)
		case .Enum:
			_enum_check(b, s, cfn, prm.cname, prm.type_name)
		case .Flat_Struct:
			st := s.info.structs[prm.type_name]
			for f in st.fields.list {
				k, tn := _type_kind(s.info, f.type)
				if k != .Enum {continue}
				for fn in f.names {_enum_check(b, s, cfn, fmt.aprintf("%s_%s", prm.cname, _name_of(fn)), tn)}
			}
		}
	}
	for res in sig.results {
		fmt.sbprintf(b, "\tif out_%s == nil {{return _fail(.Invalid_Argument, \"%s: out_%s is NULL\")}}\n", res.name, cfn, res.name)
	}
	// the call
	strings.write_string(b, "\t")
	for res, i in sig.results {
		if i > 0 {strings.write_string(b, ", ")}
		fmt.sbprintf(b, "r_%s", res.name)
	}
	if sig.has_ok {strings.write_string(b, ", r_ok")}
	fmt.sbprintf(b, " := %s.%s(", s.alias, pd.name)
	first := true
	for prm in sig.params {
		if prm.kind == .Drop {continue}
		if !first {strings.write_string(b, ", ")}
		first = false
		fmt.sbprintf(b, "%s = ", prm.name)
		switch prm.kind {
		case .F64:
			strings.write_string(b, prm.cname)
		case .Int:
			fmt.sbprintf(b, "int(%s)", prm.cname)
		case .Bool:
			fmt.sbprintf(b, "%s != 0", prm.cname)
		case .Enum:
			fmt.sbprintf(b, "%s.%s(%s)", s.alias, prm.type_name, prm.cname)
		case .Slice_F64, .Slice_Slice_F64:
			fmt.sbprintf(b, "a_%s", prm.cname)
		case .Slice_Int:
			fmt.sbprintf(b, "transmute([]int)a_%s", prm.cname)
		case .Flat_Struct:
			fmt.sbprintf(b, "%s.%s{{", s.alias, prm.type_name)
			st := s.info.structs[prm.type_name]
			fi := 0
			for f in st.fields.list {
				k, tn := _type_kind(s.info, f.type)
				for fn in f.names {
					if fi > 0 {strings.write_string(b, ", ")}
					fi += 1
					n := _name_of(fn)
					v := fmt.aprintf("%s_%s", prm.cname, n)
					#partial switch k {
					case .Int:
						v = fmt.aprintf("int(%s)", v)
					case .Bool:
						v = fmt.aprintf("%s != 0", v)
					case .Enum:
						v = fmt.aprintf("%s.%s(%s)", s.alias, tn, v)
					}
					fmt.sbprintf(b, "%s = %s", n, v)
				}
			}
			strings.write_string(b, "}")
		case .Drop, .Unsupported, .Struct:
		}
	}
	strings.write_string(b, ")\n")
	if sig.has_ok {
		fmt.sbprintf(b, "\tif !r_ok {{return _fail(.Failed, \"%s: the input is not valid for %s.%s\")}}\n", cfn, s.pkg.name, pd.name)
	}
	for res in sig.results {
		#partial switch res.kind {
		case .F64:
			fmt.sbprintf(b, "\tout_%s^ = r_%s\n", res.name, res.name)
		case .Int:
			fmt.sbprintf(b, "\tout_%s^ = i64(r_%s)\n", res.name, res.name)
		case .Bool:
			fmt.sbprintf(b, "\tout_%s^ = 1 if r_%s else 0\n", res.name, res.name)
		case .Enum:
			fmt.sbprintf(b, "\tout_%s^ = %s(r_%s)\n", res.name, _mirror(s, res.type_name), res.name)
		case .Struct:
			fmt.sbprintf(b, "\tout_%s^ = _%s(r_%s)\n", res.name, strings.to_lower(_mirror(s, res.type_name)), res.name)
		}
	}
	strings.write_string(b, "\treturn .Ok\n}\n\n")
}

// an Odin default value as C writes it: enum constants by their C names,
// booleans as 0 and 1
_c_default :: proc(s: ^Wrap_State, prm: Param) -> string {
	#partial switch prm.kind {
	case .Bool:
		switch prm.default {
		case "false":
			return "0"
		case "true":
			return "1"
		}
	case .Enum:
		dot := strings.last_index_byte(prm.default, '.')
		if dot >= 0 {
			field := prm.default[dot + 1:]
			return fmt.aprintf("WOTAN_%s_%s", strings.to_upper(_mirror(s, prm.type_name)), strings.to_upper(field))
		}
	}
	return prm.default
}

_enum_check :: proc(b: ^strings.Builder, s: ^Wrap_State, cfn, name, type_name: string) {
	m := _mirror(s, type_name)
	fmt.sbprintf(b, "\tif %s < min(%s) || %s > max(%s) {{return _fail(.Invalid_Argument, \"%s: %s is not a valid %s\")}}\n", name, m, name, m, cfn, name, strings.to_lower(m))
}

// ---------------------------------------------------------------------------
// The header
// ---------------------------------------------------------------------------

HEADER_PRELUDE :: `/*
 * wotan.h: the C interface of wotan.
 *
 * Generated by tools/capi_gen from wotan/capi. DO NOT EDIT; regenerate with
 *     odin run tools/capi_gen/cmd
 *
 * Build the library with
 *     odin build wotan/capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
 * and link against wotan.lib (Windows) or wotan.so / wotan.dylib. The guide is
 * docs/capi_guide.md.
 *
 * Conventions:
 *   - Names are wotan_<package>_<procedure> and wotan_<package>_<type>.
 *   - Arrays are a pointer and a length; matrices are row-major. Arrays a
 *     function writes are named out...; all other arrays are only read.
 *   - Functions that can fail return a wotan_status; on failure
 *     wotan_last_error() gives the reason (per thread, valid until the next
 *     call on that thread). Results are written through out_... pointers.
 *   - C has no default arguments: every argument is passed. The comment of a
 *     function lists the defaults of the Odin procedure it wraps.
 *   - Options structs start with struct_size. A zero field means the
 *     default, so zero the struct and set struct_size, or call its
 *     *_options_init function. Passing NULL gives all defaults.
 *   - Results that hold arrays are opaque handles, read through accessors
 *     and freed with their *_free function. Pointers returned by accessors
 *     are borrowed and stay valid until the handle is freed.
 *   - Booleans and enums are 32-bit integers.
 *   - Every function may be called from any thread.
 */
#ifndef WOTAN_H
#define WOTAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(WOTAN_STATIC)
#define WOTAN_API __declspec(dllimport)
#else
#define WOTAN_API
#endif
`

HEADER_END :: `
#ifdef __cplusplus
}
#endif

#endif /* WOTAN_H */
`

Capi_Type_Kind :: enum {
	Enum,
	Struct,
	Opaque,
	Callback,
}

Header_State :: struct {
	types: map[string]Capi_Type_Kind,
	file:  ^ast.File,
}

_c_type_name :: proc(name: string) -> string {
	return fmt.aprintf("wotan_%s", strings.to_lower(name))
}

// the C type of an Odin type in wotan/capi; mutable: the pointee is written
_c_type :: proc(h: ^Header_State, t: ^ast.Expr, mutable: bool) -> (ctype: string, ok: bool) {
	#partial switch v in t.derived_expr {
	case ^ast.Ident:
		switch v.name {
		case "f64":
			return "double", true
		case "f32":
			return "float", true
		case "i64":
			return "int64_t", true
		case "i32":
			return "int32_t", true
		case "u64":
			return "uint64_t", true
		case "u32":
			return "uint32_t", true
		case "u8":
			return "uint8_t", true
		case "rawptr":
			return "void *", true
		case "cstring":
			return "const char *", true
		}
		if _, known := h.types[v.name]; known {return _c_type_name(v.name), true}
	case ^ast.Multi_Pointer_Type:
		inner := _c_type(h, v.elem, false) or_return
		if _, pok := v.elem.derived_expr.(^ast.Multi_Pointer_Type); pok {
			return fmt.aprintf("%s const *", inner), true
		}
		return fmt.aprintf("%s%s *", "" if mutable else "const ", inner), true
	case ^ast.Pointer_Type:
		if inner, iok := v.elem.derived_expr.(^ast.Pointer_Type); iok {
			n := _name_of(inner.elem)
			if h.types[n] == .Opaque {return fmt.aprintf("%s **", _c_type_name(n)), true}
			return "", false
		}
		n := _name_of(v.elem)
		if k, known := h.types[n]; known && k == .Opaque {return fmt.aprintf("%s *", _c_type_name(n)), true}
		inner := _c_type(h, v.elem, false) or_return
		return fmt.aprintf("%s%s *", "" if mutable else "const ", inner), true
	}
	return "", false
}

_decl :: proc(ctype, name: string) -> string {
	if strings.has_suffix(ctype, "*") {return fmt.aprintf("%s%s", ctype, name)}
	return fmt.aprintf("%s %s", ctype, name)
}

_mutable_name :: proc(name: string) -> bool {
	return strings.has_prefix(name, "out") || name == "grad"
}

_write_doc :: proc(b: ^strings.Builder, g: ^ast.Comment_Group, indent := "") {
	lines := _comment_lines(g)
	if len(lines) == 0 {return}
	if len(lines) == 1 {
		fmt.sbprintf(b, "%s/* %s */\n", indent, lines[0])
		return
	}
	fmt.sbprintf(b, "%s/*\n", indent)
	for l in lines {
		if l == "" {fmt.sbprintf(b, "%s *\n", indent)} else {fmt.sbprintf(b, "%s * %s\n", indent, l)}
	}
	fmt.sbprintf(b, "%s */\n", indent)
}

_params :: proc(h: ^Header_State, pt: ^ast.Proc_Type, where_: string) -> (s: string, ok: bool) {
	parts := make([dynamic]string)
	if pt.params != nil {
		for f in pt.params.list {
			for n in f.names {
				name := _name_of(n)
				ct, cok := _c_type(h, f.type, _mutable_name(name))
				if !cok {
					fmt.eprintfln("capi_gen: %s: parameter %s has no C type", where_, name)
					return "", false
				}
				append(&parts, _decl(ct, name))
			}
		}
	}
	if len(parts) == 0 {return "void", true}
	one := strings.join(parts[:], ", ")
	if len(one) <= 70 {return one, true}
	return fmt.aprintf("\n    %s", strings.join(parts[:], ",\n    ")), true
}

_result_type :: proc(h: ^Header_State, pt: ^ast.Proc_Type, where_: string) -> (string, bool) {
	if pt.results == nil || len(pt.results.list) == 0 {return "void", true}
	if len(pt.results.list) > 1 || len(pt.results.list[0].names) > 1 {
		fmt.eprintfln("capi_gen: %s returns several values", where_)
		return "", false
	}
	ct, ok := _c_type(h, pt.results.list[0].type, false)
	if !ok {fmt.eprintfln("capi_gen: %s: the result has no C type", where_)}
	return ct, ok
}

_link_name :: proc(d: ^ast.Value_Decl) -> (name: string, exported: bool) {
	for a in d.attributes {
		for e in a.elems {
			#partial switch v in e.derived_expr {
			case ^ast.Ident:
				if v.name == "export" {exported = true}
			case ^ast.Field_Value:
				fname := _name_of(v.field)
				if fname == "export" {exported = true}
				if fname == "link_name" {
					if lit, ok := v.value.derived_expr.(^ast.Basic_Lit); ok {name = strings.trim(lit.tok.text, "\"")}
				}
			}
		}
	}
	return
}

// the header from the files of dir; generated files' new content in overrides
_header :: proc(dir: string, overrides: map[string]string) -> (header: string, ok: bool) {
	pkg, pok := parser.collect_package(dir)
	if !pok {return "", false}
	for path, content in overrides {
		base := filepath.base(path)
		found := false
		for _, f in pkg.files {
			if filepath.base(f.fullpath) == base {
				f.src = content
				found = true
			}
		}
		if !found {
			f := ast.new(ast.File, tokenizer.Pos{}, tokenizer.Pos{})
			f.pkg = pkg
			f.src = content
			f.fullpath = _join({pkg.fullpath, base})
			pkg.files[f.fullpath] = f
		}
	}
	p := parser.default_parser({.Optional_Semicolons})
	if !parser.parse_package(pkg, &p) {return "", false}
	h: Header_State
	files := _sorted_files(pkg, "capi.odin")
	// the types, first pass
	for f in files {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if _is_private(vd, name) {continue}
			#partial switch v in vd.values[0].derived_expr {
			case ^ast.Enum_Type:
				h.types[name] = .Enum
			case ^ast.Struct_Type:
				h.types[name] = .Struct
			case ^ast.Helper_Type, ^ast.Proc_Type:
				h.types[name] = .Callback
			}
		}
	}
	// structs with a field C cannot hold are opaque
	for f in files {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			st, sok := vd.values[0].derived_expr.(^ast.Struct_Type)
			if !sok || h.types[name] != .Struct {continue}
			for fld in st.fields.list {
				if _, _, aok := _fixed_array(fld.type); aok {continue}
				if _, cok := _c_type(&h, fld.type, false); !cok || .Using in fld.flags {
					h.types[name] = .Opaque
					break
				}
			}
		}
	}

	// every C name once: C has one namespace for types and functions
	seen := make(map[string]string)
	for f in files {
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if _is_private(vd, name) {continue}
			cn: string
			if _, is_type := h.types[name]; is_type {
				cn = _c_type_name(name)
			} else if _, is_proc := vd.values[0].derived_expr.(^ast.Proc_Lit); is_proc {
				link, exported := _link_name(vd)
				if !exported {continue}
				cn = link if link != "" else name
			} else {
				continue
			}
			if prev, dup := seen[cn]; dup {
				fmt.eprintfln("capi_gen: the C name %s is used by %s and %s", cn, prev, name)
				return "", false
			}
			seen[cn] = name
		}
	}

	b := strings.builder_make()
	strings.write_string(&b, HEADER_PRELUDE)
	for f in files {
		h.file = f
		base := filepath.base(f.fullpath)
		section := strings.trim_suffix(strings.trim_prefix(base, "gen_"), ".odin")
		if base == "capi.odin" {section = "library"}
		generated := strings.has_prefix(base, "gen_")
		fmt.sbprintf(&b, "\n/* ---- %s%s ---- */\n", section, " (generated from the package's procedures)" if generated else "")
		for d in f.decls {
			vd, vok := d.derived_stmt.(^ast.Value_Decl)
			if !vok || len(vd.names) != 1 || len(vd.values) != 1 {continue}
			name := _name_of(vd.names[0])
			if _is_private(vd, name) {continue}
			where_ := fmt.aprintf("%s: %s", base, name)
			#partial switch v in vd.values[0].derived_expr {
			case ^ast.Basic_Lit:
				if !vd.is_mutable && v.tok.kind == .Integer {
					strings.write_string(&b, "\n")
					_write_doc(&b, vd.docs)
					fmt.sbprintf(&b, "#define WOTAN_%s %s\n", strings.to_upper(name), v.tok.text)
				}
			case ^ast.Enum_Type:
				cn := _c_type_name(name)
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				fmt.sbprintf(&b, "typedef int32_t %s;\nenum {{\n", cn)
				value := 0
				for fe in v.fields {
					fname: string
					#partial switch fv in fe.derived_expr {
					case ^ast.Ident:
						fname = fv.name
					case ^ast.Field_Value:
						fname = _name_of(fv.field)
						lit, lok := fv.value.derived_expr.(^ast.Basic_Lit)
						if !lok {
							fmt.eprintfln("capi_gen: %s: enum values must be integer literals", where_)
							return "", false
						}
						value = 0
						for c in lit.tok.text {value = value * 10 + int(c - '0')}
					}
					fmt.sbprintf(&b, "    WOTAN_%s_%s = %d,\n", strings.to_upper(name), strings.to_upper(fname), value)
					value += 1
				}
				strings.write_string(&b, "};\n")
			case ^ast.Struct_Type:
				cn := _c_type_name(name)
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				if h.types[name] == .Opaque {
					fmt.sbprintf(&b, "typedef struct %s %s;\n", cn, cn)
					continue
				}
				fmt.sbprintf(&b, "typedef struct %s {{\n", cn)
				for fld in v.fields.list {
					comment := strings.join(_comment_lines(fld.comment), " ")
					for fn in fld.names {
						fname := _name_of(fn)
						decl: string
						if elem, n, aok := _fixed_array(fld.type); aok {
							decl = fmt.aprintf("%s %s[%d]", "double" if elem == "f64" else "int64_t", fname, n)
						} else {
							ct, _ := _c_type(&h, fld.type, false)
							decl = _decl(ct, fname)
						}
						if comment != "" {
							fmt.sbprintf(&b, "    %s; /* %s */\n", decl, comment)
						} else {
							fmt.sbprintf(&b, "    %s;\n", decl)
						}
					}
				}
				fmt.sbprintf(&b, "}} %s;\n", cn)
			case ^ast.Helper_Type, ^ast.Proc_Type:
				pt: ^ast.Proc_Type
				#partial switch hv in vd.values[0].derived_expr {
				case ^ast.Helper_Type:
					pt, _ = hv.type.derived_expr.(^ast.Proc_Type)
				case ^ast.Proc_Type:
					pt = hv
				}
				if pt == nil {continue}
				ps := _params(&h, pt, where_) or_return
				rt := _result_type(&h, pt, where_) or_return
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				fmt.sbprintf(&b, "typedef %s(*%s)(%s);\n", rt if strings.has_suffix(rt, "*") else fmt.aprintf("%s ", rt), _c_type_name(name), ps)
			case ^ast.Proc_Lit:
				link, exported := _link_name(vd)
				if !exported {continue}
				if link == "" {link = name}
				ps := _params(&h, v.type, where_) or_return
				rt := _result_type(&h, v.type, where_) or_return
				strings.write_string(&b, "\n")
				_write_doc(&b, vd.docs)
				fmt.sbprintf(&b, "WOTAN_API %s(%s);\n", _decl(rt, link), ps)
			}
		}
	}
	strings.write_string(&b, HEADER_END)
	return strings.to_string(b), true
}

