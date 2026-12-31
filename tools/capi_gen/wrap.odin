package capi_gen

// Writing capi/gen_<package>.odin: the C wrappers of a package's
// procedures, the mirror types they use, the handles of results that hold
// memory (with their _free and accessor functions) and the options structs.

import "core:fmt"
import "core:odin/ast"
import "core:path/filepath"
import "core:slice"
import "core:strings"

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

Kind :: enum {
	Unsupported,
	F64,
	Int,
	Bool,
	Enum, // a contiguous enum of the package
	String,
	Maybe_F64, // fields of options structs
	Maybe_Int,
	Slice_F64,
	Slice_Int,
	Slice_Bool,
	Slice_String,
	Slice_Slice_F64,
	Slice_Slice_Int,
	Fixed_F64, // [N]f64
	Fixed_Int,
	Fixed2_F64, // parameters: [N][M]f64, row-major
	Fixed2_Int,
	Struct, // a struct of numbers, enums, fixed arrays and such structs: copied
	Flat_Struct, // parameters: a struct of numbers and enums, one argument per field
	Slice_Struct, // fields: a slice of Structs, read element by element
	Slice_Row, // fields: a slice of structs with texts or arrays, read field by field; parameters: an array of options structs
	Enum_Array, // options fields: [Enum]Struct of a flat struct, a fixed array in C
	Options, // parameters: a struct of numbers, enums, strings and slices, by pointer
	Handle, // a struct with a destroy procedure: an opaque handle
	Handle_Ptr,
	Frame, // core's DataFrame
	Frame_Ptr,
	Drop, // the allocator and #caller_location: not passed from C
	Callback, // a procedure type of numbers, enums, []f64 and one rawptr: a C function pointer
	User_Data, // rawptr: the user data of the callback
	Proc_Field, // options fields of a procedure type: left out in C (nil in Odin)
	Matrix, // linalg.Matrix(f64): a row-major pointer with _rows and _cols in, a wotan_matrix_f64 out
	Matrix_Ptr,
	U64, // options fields: u64 (a seed)
	U8, // fields of structs of numbers: u8 (a colour channel)
	Options_Ptr, // parameters: ^ of an options struct with the default nil (NULL in C)
	Date, // core's Date: a Core_Date by value
	Bit_Set, // a bit_set of a contiguous enum of the package: u32, bit 1 << value
	Slice_Date, // []core.Date: a pointer and a length
	Slice_Enum, // []Enum: the C enum values (int32_t) and a length
	Struct_Ptr, // parameters: a struct of numbers holding other such structs, by const pointer to its mirror
	Complex, // complex128: a Complex {re, im}
	Column, // results: core's Column of floats, as an Array_F64 (NaN for nulls)
	Rate_Curve, // finance.Rate_Curve: a Finance_Rate_Curve by pointer
	Extern_Ptr, // ^ of a struct whose handle is hand-written (EXTERN_HANDLES): its mirror by pointer
}

Ty :: struct {
	kind: Kind,
	name: string, // the type of an enum, struct or handle
	n:    int, // fixed arrays: the length (the rows of [N][M])
	m:    int, // [N][M]: the columns
	key:  string, // Enum_Array: the enum indexing it
}

// names C or C++ reserve, given a trailing _
C_KEYWORDS := []string {
	"auto", "char", "const", "default", "do", "double", "extern", "float", "goto",
	"int", "long", "register", "restrict", "short", "signed", "sizeof", "static",
	"switch", "typedef", "union", "unsigned", "void", "volatile", "while", "case",
	"break", "continue", "else", "enum", "for", "if", "return", "struct", "inline",
	"true", "false", "bool",
	// C++, for the header compiled as C++
	"new", "delete", "class", "this", "template", "typename", "namespace", "using",
	"public", "private", "protected", "virtual", "friend", "operator", "explicit",
	"mutable", "try", "catch", "throw", "export", "and", "or", "not", "xor",
}

_cname :: proc(name: string) -> string {
	if slice.contains(C_KEYWORDS, name) {return fmt.aprintf("%s_", name)}
	return name
}

_scalar :: proc(info: ^Package_Info, name: string) -> (Ty, bool) {
	switch name {
	case "f64":
		return {kind = .F64}, true
	case "int":
		return {kind = .Int}, true
	case "bool":
		return {kind = .Bool}, true
	case "u64":
		return {kind = .U64}, true
	case "u8":
		return {kind = .U8}, true
	case "complex128":
		return {kind = .Complex}, true
	case "string":
		return {kind = .String}, true
	}
	if e, ok := info.enums[name]; ok && e.contiguous {return {kind = .Enum, name = name}, true}
	return {}, false
}

// [N]f64 or [N]int with a literal N: the element type name and N
_fixed_array :: proc(t: ^ast.Expr) -> (elem: string, n: int, ok: bool) {
	if t == nil {return}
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

_fields_ok :: proc(info: ^Package_Info, name: string, allowed: bit_set[Kind], depth: int) -> bool {
	s, ok := info.structs[name]
	if !ok || s.fields == nil || len(s.fields.list) == 0 {return false}
	for f in s.fields.list {
		if .Using in f.flags || f.type == nil {return false}
		if _ty(info, f.type, depth + 1).kind not_in allowed {return false}
	}
	return true
}

// the structs (and slices of structs) an options struct holds are flat;
// nested options structs are checked when they are classified
_nested_flat :: proc(info: ^Package_Info, name: string, depth: int) -> bool {
	for f in info.structs[name].fields.list {
		ty := _ty(info, f.type, depth + 1)
		if (ty.kind == .Struct || ty.kind == .Slice_Struct) && !_flat(info, ty.name) {return false}
	}
	return true
}

// the C form of an Odin type of a package, or Unsupported
_ty :: proc(info: ^Package_Info, t: ^ast.Expr, depth := 0) -> Ty {
	if t == nil || depth > 6 {return {}}
	#partial switch v in t.derived_expr {
	case ^ast.Ident:
		if s, ok := _scalar(info, v.name); ok {return s}
		if v.name == "rawptr" {return {kind = .User_Data}}
		if v.name == "Rate_Curve" && "Discount_Curve" in info.structs {return {kind = .Rate_Curve}}
		if en, ok := info.bit_sets[v.name]; ok {
			if e, eok := info.enums[en]; eok && e.contiguous && len(e.names) <= 32 {return {kind = .Bit_Set, name = v.name, key = en}}
		}
		if cb, ok := info.callbacks[v.name]; ok {
			if _callback_ok(info, cb.pt) {return {kind = .Callback, name = v.name}}
			return {kind = .Proc_Field, name = v.name}
		}
		if _, ok := info.structs[v.name]; ok {
			if _, has := info.destroy[v.name]; has {return {kind = .Handle, name = v.name}}
			// a struct named ..._Options is always an options struct, also inside another one
			if !strings.has_suffix(v.name, "_Options") && _fields_ok(info, v.name, {.F64, .Int, .Bool, .Enum, .Fixed_F64, .Fixed_Int, .Struct, .U8, .Date, .Bit_Set, .Complex, .Handle}, depth) {
				return {kind = .Struct, name = v.name}
			}
			if _fields_ok(info, v.name, {.F64, .Int, .Bool, .Enum, .String, .Maybe_F64, .Maybe_Int, .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_String, .Slice_Slice_F64, .Fixed_F64, .Fixed_Int, .U64, .Struct, .Slice_Struct, .Options, .Enum_Array, .Slice_Row, .Callback, .Proc_Field, .Date, .Bit_Set}, depth) &&
			   _nested_flat(info, v.name, depth) {
				return {kind = .Options, name = v.name}
			}
		}
	case ^ast.Proc_Type:
		return {kind = .Proc_Field}
	case ^ast.Pointer_Type:
		if slice.contains(EXTERN_HANDLES, _name_of(v.elem)) && _name_of(v.elem) in info.structs {return {kind = .Extern_Ptr, name = _name_of(v.elem)}}
		inner := _ty(info, v.elem, depth + 1)
		#partial switch inner.kind {
		case .Handle:
			return {kind = .Handle_Ptr, name = inner.name}
		case .Frame:
			return {kind = .Frame_Ptr}
		case .Matrix:
			return {kind = .Matrix_Ptr}
		case .Options:
			return {kind = .Options_Ptr, name = inner.name}
		}
	case ^ast.Selector_Expr:
		if fe, ok := info.other_enums[fmt.tprintf("%s.%s", _name_of(v.expr), v.field.name)]; ok {
			return {kind = .Enum, name = fmt.aprintf("%s.%s", fe.pkg, fe.type)}
		}
		if fs, ok := info.other_structs[fmt.tprintf("%s.%s", _name_of(v.expr), v.field.name)]; ok {
			return {kind = .Struct, name = fmt.aprintf("%s.%s", fs.pkg, fs.type)}
		}
		switch v.field.name {
		case "Date":
			return {kind = .Date}
		case "Column":
			return {kind = .Column}
		case "DataFrame":
			return {kind = .Frame}
		case "Allocator":
			return {kind = .Drop}
		}
	case ^ast.Array_Type:
		if v.len != nil {
			// [Enum]Struct: an enumerated array of a flat struct
			if key, kok := v.len.derived_expr.(^ast.Ident); kok {
				if en, eok := info.enums[key.name]; eok && en.contiguous {
					inner := _ty(info, v.elem, depth + 1)
					if inner.kind == .Struct && _flat(info, inner.name) {
						return {kind = .Enum_Array, name = inner.name, n = len(en.names), key = key.name}
					}
				}
				return {}
			}
			e, n, ok := _fixed_array(t)
			if ok {return {kind = .Fixed_F64 if e == "f64" else .Fixed_Int, n = n}}
			// [N][M]f64 or [N][M]int
			lit, lok := v.len.derived_expr.(^ast.Basic_Lit)
			if !lok || lit.tok.kind != .Integer {return {}}
			ie, im, iok := _fixed_array(v.elem)
			if !iok {return {}}
			rows := 0
			for ch in lit.tok.text {rows = rows * 10 + int(ch - '0')}
			return {kind = .Fixed2_F64 if ie == "f64" else .Fixed2_Int, n = rows, m = im}
		}
		inner := _ty(info, v.elem, depth + 1)
		#partial switch inner.kind {
		case .F64:
			return {kind = .Slice_F64}
		case .Int:
			return {kind = .Slice_Int}
		case .Bool:
			return {kind = .Slice_Bool}
		case .String:
			return {kind = .Slice_String}
		case .Slice_F64:
			return {kind = .Slice_Slice_F64}
		case .Slice_Int:
			return {kind = .Slice_Slice_Int}
		case .Struct:
			return {kind = .Slice_Struct, name = inner.name}
		case .Options:
			return {kind = .Slice_Row, name = inner.name}
		case .Date:
			return {kind = .Slice_Date}
		case .Enum:
			return {kind = .Slice_Enum, name = inner.name}
		}
	case ^ast.Call_Expr:
		callee := _name_of(v.expr)
		if sel, sok := v.expr.derived_expr.(^ast.Selector_Expr); sok {callee = sel.field.name}
		if callee == "Matrix" && len(v.args) == 1 && _name_of(v.args[0]) == "f64" {return {kind = .Matrix}}
		if _name_of(v.expr) == "Maybe" && len(v.args) == 1 {
			switch _name_of(v.args[0]) {
			case "f64":
				return {kind = .Maybe_F64}
			case "int":
				return {kind = .Maybe_Int}
			}
		}
	}
	return {}
}

// a procedure type C can call through: parameters f64, int, bool, enums and
// []f64 plus exactly one rawptr (the user data); results none, f64, int,
// bool or (f64, bool)
_callback_ok :: proc(info: ^Package_Info, pt: ^ast.Proc_Type) -> bool {
	if pt.generic || pt.params == nil {return false}
	users := 0
	for f in pt.params.list {
		if _name_of(f.type) == "rawptr" {
			users += len(f.names)
			continue
		}
		#partial switch _ty(info, f.type, 5).kind {
		case .F64, .Int, .Bool, .Enum, .Slice_F64:
		case:
			return false
		}
	}
	if users != 1 {return false}
	ks := _callback_results(info, pt)
	switch len(ks) {
	case 0:
		return true
	case 1:
		return ks[0] == .F64 || ks[0] == .Int || ks[0] == .Bool
	case 2:
		return ks[0] == .F64 && ks[1] == .Bool
	}
	return false
}

_callback_results :: proc(info: ^Package_Info, pt: ^ast.Proc_Type) -> []Kind {
	ks := make([dynamic]Kind)
	if pt.results == nil {return ks[:]}
	for f in pt.results.list {
		k := _ty(info, f.type, 5).kind
		for _ in 0 ..< max(1, len(f.names)) {append(&ks, k)}
	}
	return ks[:]
}

// the type of a parameter given by its default value only
_default_ty :: proc(info: ^Package_Info, e: ^ast.Expr) -> Ty {
	#partial switch v in e.derived_expr {
	case ^ast.Basic_Lit:
		#partial switch v.tok.kind {
		case .Float:
			return {kind = .F64}
		case .Integer:
			return {kind = .Int}
		case .String:
			return {kind = .String}
		}
	case ^ast.Unary_Expr:
		if v.op.kind == .Sub && v.expr != nil {return _default_ty(info, v.expr)}
	case ^ast.Ident:
		if v.name == "true" || v.name == "false" {return {kind = .Bool}}
		if c, ok := info.consts[v.name]; ok {return c.ty}
		if t, ok := info.struct_consts[v.name]; ok {return _ty(info, t)}
	case ^ast.Selector_Expr:
		// math.QNAN_F64, math.INF_F64: constants of Odin's core
		if strings.has_suffix(v.field.name, "_F64") || strings.has_prefix(v.field.name, "F64_") {return {kind = .F64}}
		base := _name_of(v.expr)
		if imp, iok := v.expr.derived_expr.(^ast.Implicit); iok && imp.tok.text == "context" {
			return {kind = .Drop} // context.allocator: context is a keyword, not an identifier
		}
		if en, ok := info.enums[base]; ok && en.contiguous {return {kind = .Enum, name = base}}
	case ^ast.Basic_Directive:
		if v.name == "caller_location" {return {kind = .Drop}}
	case ^ast.Comp_Lit:
		return _ty(info, v.type)
	}
	return {}
}

// structs of the packages whose handles capi writes by hand (the mirror's
// value field is the struct): a pointer to one is passed as that handle
EXTERN_HANDLES := []string{"CPIIndex"}

// result types with a destroy procedure that only hand-written functions
// return: their handles and accessors are generated all the same
FORCE_HANDLES := []string{"bayes.Smc_Result", "bayes.Powerscale_Sensitivity", "bayes.Powerscale_Sequence", "bayes.Powerscale_Mm", "bayes.Sbc_Result", "ml.Fama_MacBeth_Result"}

// a struct holding a handle (by value, not owned): it can go in, by pointer,
// but not come back
_holds_handle :: proc(info: ^Package_Info, name: string, depth := 0) -> bool {
	st, ok := info.structs[name]
	if !ok || st.fields == nil || depth > 4 {return false}
	for f in st.fields.list {
		ty := _ty(info, f.type)
		if ty.kind == .Handle {return true}
		if (ty.kind == .Struct || ty.kind == .Slice_Struct) && _holds_handle(info, ty.name, depth + 1) {return true}
	}
	return false
}

// a struct of numbers, enums, dates, fixed arrays and such structs: read
// from its C mirror field by field (_write_flat_in)
_nested :: proc(info: ^Package_Info, name: string, depth: int) -> bool {
	if depth > 4 || !_fields_ok(info, name, {.F64, .Int, .Bool, .Enum, .U8, .Date, .Bit_Set, .Complex, .Fixed_F64, .Fixed_Int, .Struct, .Handle}, 0) {return false}
	for f in info.structs[name].fields.list {
		ty := _ty(info, f.type)
		if ty.kind == .Struct && !_nested(info, ty.name, depth + 1) {return false}
	}
	return true
}

// a struct of numbers and enums only, passed one argument per field
_flat :: proc(info: ^Package_Info, name: string) -> bool {
	return _fields_ok(info, name, {.F64, .Int, .Bool, .Enum, .U8, .Date, .Bit_Set}, 0)
}

Param :: struct {
	name:    string, // in Odin
	cname:   string, // in C
	ty:      Ty,
	default: string, // the Odin default value, as written
}

Result :: struct {
	name: string,
	ty:   Ty,
}

Signature :: struct {
	params:  []Param,
	results: []Result,
	has_ok:  bool, // the last result is ok: bool
	writes:  bool, // changes a handle or writes an array parameter
}

PARAM_KINDS :: bit_set[Kind]{
	.F64, .Int, .Bool, .Enum, .String, .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_String,
	.Fixed_F64, .Fixed_Int, .Fixed2_F64, .Fixed2_Int,
	.Slice_Slice_F64, .Slice_Slice_Int, .Flat_Struct, .Options, .Slice_Row, .Handle, .Handle_Ptr, .Frame_Ptr, .Drop,
	.Callback, .User_Data, .Matrix, .Matrix_Ptr, .Slice_Struct, .Options_Ptr, .Date, .Bit_Set, .Slice_Date, .Slice_Enum,
	.Struct_Ptr, .Complex, .U64, .Rate_Curve, .Extern_Ptr,
}
RESULT_KINDS :: bit_set[Kind]{.F64, .Int, .Bool, .Enum, .Struct, .Date, .Bit_Set, .Complex, .Column, .Fixed_F64, .Fixed_Int, .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_Slice_F64, .Slice_Struct, .Handle, .Frame, .Matrix}

// the C form of a procedure's signature, or the reason it has none
_signature :: proc(info: ^Package_Info, pd: Proc_Decl) -> (sig: Signature, reason: string) {
	pt := pd.lit.type
	if pt.generic || pd.lit.where_clauses != nil {return {}, "generic"}
	if _is_destroy(info, pd.name) {return {}, "destroy procedure (the handle's _free)"}
	params := make([dynamic]Param)
	takes_handle := false
	if pt.params != nil {
		for f in pt.params.list {
			if .Ellipsis in f.flags || .Using in f.flags {return {}, "variadic or using parameter"}
			ty := _ty(info, f.type) if f.type != nil else (_default_ty(info, f.default_value) if f.default_value != nil else Ty{})
			def := _src(pd.file, f.default_value) if f.default_value != nil else ""
			// an optional callback: not passed from C, so Odin's nil applies
			if (ty.kind == .Callback || ty.kind == .Proc_Field) && def == "nil" {continue}
			if ty.kind == .Struct || ty.kind == .Options {
				if strings.has_suffix(ty.name, "_Options") && ty.kind == .Struct {
					ty.kind = .Options
				} else if ty.kind == .Struct {
					if _flat(info, ty.name) {
						ty.kind = .Flat_Struct
					} else if _nested(info, ty.name, 0) {
						ty.kind = .Struct_Ptr
					} else {
						return {}, "struct parameter with arrays"
					}
				}
				if ty.kind == .Options && def != "" && strings.trim_space(def) != "{}" && strings.trim_space(def) != fmt.tprintf("%s{{}}", ty.name) &&
				   strings.trim_space(def) not_in info.struct_consts {
					return {}, "options with a default that is not zero"
				}
			}
			if ty.kind not_in PARAM_KINDS {
				return {}, _reason(f.type if f.type != nil else f.default_value)
			}
			if ty.kind == .Slice_Struct && !_nested(info, ty.name, 0) {return {}, "slice of structs with arrays"}
			if ty.kind == .Options_Ptr && strings.trim_space(def) != "nil" {return {}, "pointer to an options struct without the default nil"}
			if ty.kind == .Handle_Ptr || ty.kind == .Frame_Ptr {takes_handle = true}
			for n in f.names {
				name := _name_of(n)
				if name == "" {return {}, "unnamed parameter"}
				// an allocator of any name, #caller_location
				if ty.kind == .Drop && name != "loc" && !_is_allocator(f) {
					return {}, "unsupported parameter"
				}
				append(&params, Param{name, _cname(name), ty, def})
			}
		}
	}
	results := make([dynamic]Result)
	if pt.results != nil {
		for f, fi in pt.results.list {
			ty := _ty(info, f.type)
			// a pointer to a struct whose destroy procedure frees it: the
			// library's pointer becomes the handle (value is its only field)
			if ty.kind == .Handle_Ptr && !info.destroy_frees[ty.name] {return {}, "result: pointer to a handle type its destroy procedure does not free"}
			if (ty.kind == .Struct || ty.kind == .Slice_Struct) && _holds_handle(info, ty.name) {return {}, "result: struct holding a handle"}
			if ty.kind not_in RESULT_KINDS && ty.kind != .Handle_Ptr {
				if ty.kind == .Options {return {}, "result: struct holding other types"}
				return {}, fmt.aprintf("result: %s", _reason(f.type))
			}
			if len(f.names) == 0 {
				append(&results, Result{"result" if len(pt.results.list) == 1 else fmt.aprintf("result%d", fi), ty})
			}
			for n in f.names {
				rn := _name_of(n)
				if rn == "_" {rn = fmt.aprintf("result%d", len(results))} // an unnamed result
				append(&results, Result{rn, ty})
			}
		}
	}
	callbacks, users := 0, 0
	for p in params {
		if p.ty.kind == .Callback {callbacks += 1}
		if p.ty.kind == .User_Data {users += 1}
	}
	if callbacks > 1 {return {}, "several callbacks"}
	if callbacks != users {return {}, "rawptr without a callback" if users > callbacks else "callback without user data"}
	if len(results) > 0 {
		last := results[len(results) - 1]
		sig.has_ok = last.name == "ok" && last.ty.kind == .Bool
		if sig.has_ok {pop(&results)}
	}
	// without results, a procedure must report ok, change a handle or write
	// an array (named out..., or listed in OUTPUT_PARAMS: checked by the caller)
	sig.writes = takes_handle
	for p in params {
		for r in results {
			if fmt.tprintf("out_%s", r.name) == p.cname {return {}, "name clash"}
		}
	}
	return {params[:], results[:], sig.has_ok, sig.writes}, ""
}

// a parameter of type mem.Allocator, or with the default context.allocator
// or context.temp_allocator
_is_allocator :: proc(f: ^ast.Field) -> bool {
	if f.type != nil {
		if sel, ok := f.type.derived_expr.(^ast.Selector_Expr); ok && sel.field.name == "Allocator" {return true}
	}
	if f.default_value != nil {
		if sel, ok := f.default_value.derived_expr.(^ast.Selector_Expr); ok && strings.has_suffix(sel.field.name, "allocator") {return true}
	}
	return false
}

_is_destroy :: proc(info: ^Package_Info, name: string) -> bool {
	for _, d in info.destroy {if d.name == name {return true}}
	return false
}

// a short reason for the report
_reason :: proc(t: ^ast.Expr) -> string {
	if t == nil {return "parameter without type"}
	#partial switch v in t.derived_expr {
	case ^ast.Pointer_Type:
		return "pointer to a type without a handle"
	case ^ast.Array_Type:
		return "fixed array" if v.len != nil else "slice of another type"
	case ^ast.Dynamic_Array_Type:
		return "dynamic array"
	case ^ast.Map_Type:
		return "map"
	case ^ast.Selector_Expr:
		return fmt.aprintf("type of another package (%s)", v.field.name)
	case ^ast.Proc_Type:
		return "procedure"
	case ^ast.Comp_Lit:
		return "struct with other fields"
	case ^ast.Ident:
		switch v.name {
		case "rawptr":
			return "rawptr"
		}
		return fmt.aprintf("struct or enum with other fields (%s)", v.name)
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
	// a comment closer would end the C comment of the header
	for &l in lines {l, _ = strings.replace_all(l, "*/", "* /")}
	return lines[:]
}

_write_comment :: proc(b: ^strings.Builder, lines: []string, indent := "") {
	for l in lines {
		if l == "" {fmt.sbprintf(b, "%s//\n", indent)} else {fmt.sbprintf(b, "%s// %s\n", indent, l)}
	}
}

Wrap_State :: struct {
	struct_arrays: [dynamic]string, // structs returned as arrays: their _Array handles
	info:          ^Package_Info,
	pkg:           Wrapped_Package,
	alias:         string, // the import alias in the generated file
	type_prefix:   string, // Stats_
	proc_names:    map[string]bool, // of the wrapped procedures
	enums:         map[string]bool,
	structs:       [dynamic]string, // nested first
	options:       [dynamic]string,
	handles:       [dynamic]string,
	callbacks:     [dynamic]string,
	no_accessor:   [dynamic]string, // "Type.field" of handles
	accessors:     int,
	imports:       map[string]string, // other wrapped packages whose enums are used: name -> directory
}

// the mirror type of a package type: Stats_Name, or, when the package has a
// wrapped procedure of the same name (C names are lower case), Stats_Name_Kind
// for an enum and Stats_Name_Result for a struct
_mirror :: proc(s: ^Wrap_State, name: string) -> string {
	if fe, ok := _foreign(s, name); ok {return fe.mirror}
	if strings.to_lower(name) in s.proc_names {
		return fmt.aprintf("%s%s_%s", s.type_prefix, name, "Kind" if name in s.info.enums else "Result")
	}
	return fmt.aprintf("%s%s", s.type_prefix, name)
}

// an enum of another wrapped package: its name is "package.Type"
_foreign :: proc(s: ^Wrap_State, name: string) -> (fe: Foreign_Enum, ok: bool) {
	if strings.index_byte(name, '.') < 0 {return}
	for _, f in s.info.other_enums {
		if fmt.tprintf("%s.%s", f.pkg, f.type) == name {return f, true}
	}
	for _, f in s.info.other_structs {
		if fmt.tprintf("%s.%s", f.pkg, f.type) == name {return f, true}
	}
	return
}

// the Odin type of a package type, through the generated file's import
_odin_type :: proc(s: ^Wrap_State, name: string) -> string {
	if fe, ok := _foreign(s, name); ok {
		s.imports[fe.pkg] = fe.dir
		return fmt.aprintf("w_%s.%s", fe.pkg, fe.type)
	}
	return fmt.aprintf("%s.%s", s.alias, name)
}

// the C name of a mirror type, which prefixes its functions
_c_base :: proc(s: ^Wrap_State, name: string) -> string {
	return fmt.aprintf("wotan_%s", strings.to_lower(_mirror(s, name)))
}

_need :: proc(s: ^Wrap_State, ty: Ty) {
	#partial switch ty.kind {
	case .Enum:
		if _, other := _foreign(s, ty.name); !other {s.enums[ty.name] = true}
	case .Bit_Set:
		_need(s, {kind = .Enum, name = ty.key})
	case .Slice_Enum:
		_need(s, {kind = .Enum, name = ty.name})
	case .Struct_Ptr:
		_need(s, {kind = .Struct, name = ty.name})
	case .Struct, .Slice_Struct, .Flat_Struct:
		if ty.kind == .Flat_Struct || slice.contains(s.structs[:], ty.name) {
			if ty.kind == .Flat_Struct {
				for f in s.info.structs[ty.name].fields.list {_need(s, _ty(s.info, f.type))}
			}
			return
		}
		for f in s.info.structs[ty.name].fields.list {_need(s, _ty(s.info, f.type))}
		append(&s.structs, ty.name)
	case .Enum_Array:
		_need(s, {kind = .Struct, name = ty.name})
	case .Options_Ptr:
		_need(s, {kind = .Options, name = ty.name})
	case .Slice_Row:
		for f in s.info.structs[ty.name].fields.list {
			fty := _ty(s.info, f.type)
			if fty.kind in ROW_KINDS {_need(s, fty)}
		}
	case .Options:
		if slice.contains(s.options[:], ty.name) {return}
		for f in s.info.structs[ty.name].fields.list {
			fty := _ty(s.info, f.type)
			// an array of options structs: each element converted as options
			if fty.kind == .Callback {continue} // left out in C
			if fty.kind == .Slice_Row {_need(s, {kind = .Options, name = fty.name})} else {_need(s, fty)}
		}
		append(&s.options, ty.name)
	case .Callback:
		if slice.contains(s.callbacks[:], ty.name) {return}
		for f in s.info.callbacks[ty.name].pt.params.list {_need(s, _ty(s.info, f.type))}
		append(&s.callbacks, ty.name)
	case .Handle, .Handle_Ptr:
		if slice.contains(s.handles[:], ty.name) {return}
		append(&s.handles, ty.name)
		for f in s.info.structs[ty.name].fields.list {
			fty := _ty(s.info, f.type)
			if fty.kind in ACCESSOR_KINDS || fty.kind == .Handle {_need(s, fty)}
			// a nested struct with arrays (the fitted parameters): its fields' accessors
			if fty.kind == .Options {
				for sf in s.info.structs[fty.name].fields.list {
					sty := _ty(s.info, sf.type)
					if sty.kind in NESTED_KINDS {_need(s, sty)}
				}
			}
		}
	}
}

ACCESSOR_KINDS :: bit_set[Kind]{
	.F64, .Int, .Bool, .Enum, .String, .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_String,
	.Slice_Slice_F64, .Fixed_F64, .Fixed_Int, .Struct, .Slice_Struct, .Slice_Row, .Matrix, .Date, .Bit_Set, .Slice_Date, .Complex,
}
// the fields of a nested struct with arrays that get accessors
NESTED_KINDS :: bit_set[Kind]{.F64, .Int, .Bool, .Enum, .Slice_F64, .Slice_Int, .Slice_Bool, .Fixed_F64, .Fixed_Int, .Date}
// the fields of the elements of a Slice_Row with accessors
ROW_KINDS :: bit_set[Kind]{.F64, .Int, .Bool, .Enum, .String, .Slice_F64, .Slice_Int, .Slice_Bool, .Fixed_F64, .Fixed_Int, .Struct, .Date, .Bit_Set}

_wrap_package :: proc(root: string, p: Wrapped_Package, r: ^Report) -> (code: string, ok: bool) {
	dir := p.dir if p.dir != "" else p.name
	pkg := _parse(_join({root, "wotan", dir})) or_return
	info := _collect(pkg)
	_foreign_enums(&info, r, fmt.aprintf("%s_", _pascal(p.prefix)))
	r.infos[dir] = new_clone(info)
	r.pkg_of_dir[dir] = p.name
	s := Wrap_State {
		info        = &info,
		pkg         = p,
		alias       = fmt.aprintf("w_%s", p.name),
		type_prefix = fmt.aprintf("%s_", _pascal(p.prefix)),
	}
	Wrapped :: struct {
		pd:  Proc_Decl,
		sig: Signature,
	}
	wrapped := make([dynamic]Wrapped)
	for pd in info.procs {
		if slice.contains(EXCLUDE, fmt.tprintf("%s.%s", p.name, pd.name)) {
			r.skipped["excluded"] += 1
			continue
		}
		sig, reason := _signature(&info, pd)
		if reason != "" {
			r.skipped[reason] += 1
			append(&r.left_out, fmt.aprintf("%s.%s: %s", p.name, pd.name, reason))
			continue
		}
		for &prm in sig.params {
			if slice.contains(OUTPUT_PARAMS, fmt.tprintf("%s.%s.%s", p.name, pd.name, prm.name)) {
				prm.cname = fmt.aprintf("out_%s", prm.name)
			}
			#partial switch prm.ty.kind {
			case .Slice_F64, .Slice_Int, .Matrix, .Matrix_Ptr:
				if _mutable_name(prm.cname) {sig.writes = true}
			}
		}
		rows_owned := true
		for res in sig.results {
			if res.ty.kind == .Slice_Slice_F64 && !slice.contains(OWNED_ROWS, fmt.tprintf("%s.%s", p.name, pd.name)) {rows_owned = false}
		}
		if !rows_owned {
			r.skipped["result: slice of another type"] += 1
			append(&r.left_out, fmt.aprintf("%s.%s: result: slice of another type", p.name, pd.name))
			continue
		}
		if len(sig.results) == 0 && !sig.writes && !sig.has_ok {
			r.skipped["no results"] += 1
			append(&r.left_out, fmt.aprintf("%s.%s: no results", p.name, pd.name))
			continue
		}
		append(&wrapped, Wrapped{pd, sig})
		s.proc_names[pd.name] = true
	}
	for w in wrapped {
		for prm in w.sig.params {
			// an array of options structs: each element converted as options
			if prm.ty.kind == .Slice_Row {_need(&s, {kind = .Options, name = prm.ty.name})} else {_need(&s, prm.ty)}
		}
		for res in w.sig.results {
			_need(&s, res.ty)
			if res.ty.kind == .Slice_Struct && !slice.contains(s.struct_arrays[:], res.ty.name) {append(&s.struct_arrays, res.ty.name)}
		}
	}
	// handles that only hand-written functions return
	for fh in FORCE_HANDLES {
		dot := strings.index_byte(fh, '.')
		if fh[:dot] == p.name {_need(&s, {kind = .Handle, name = fh[dot + 1:]})}
	}
	body := strings.builder_make()
	for w in wrapped {_write_wrapper(&body, &s, w.pd, w.sig)}
	r.wrapped[p.name] = len(wrapped)
	for pc in PRECHECKS {
		dot := strings.index_byte(pc.proc_, '.')
		if pc.proc_[:dot] == p.name && pc.proc_[dot + 1:] not_in s.proc_names {
			fmt.eprintfln("capi_gen: PRECHECKS names %s, which is not wrapped", pc.proc_)
			return "", false
		}
	}

	b := strings.builder_make()
	fmt.sbprintf(&b, "// Code generated by tools/capi_gen from wotan/%s. DO NOT EDIT.\n", dir)
	fmt.sbprintf(&b, "// Regenerate with: odin run tools/capi_gen/cmd\n\npackage capi\n\n")
	fmt.sbprintf(&b, "import \"base:runtime\"\nimport %s \"../wotan/%s\"\n", s.alias, dir)
	imp_names := make([dynamic]string)
	for n in s.imports {append(&imp_names, n)}
	slice.sort(imp_names[:])
	for n in imp_names {fmt.sbprintf(&b, "import w_%s \"../wotan/%s\"\n", n, s.imports[n])}
	fmt.sbprintf(&b, "\n")
	enum_names := make([dynamic]string)
	for n in s.enums {append(&enum_names, n)}
	slice.sort(enum_names[:])
	for n in enum_names {
		r.enum_mirrors[fmt.aprintf("%s.%s", p.name, n)] = {_mirror(&s, n), dir, p.name, n}
		e := info.enums[n]
		fmt.sbprintf(&b, "%s :: enum i32 {{\n", _mirror(&s, n))
		for f in e.names {fmt.sbprintf(&b, "\t%s,\n", f)}
		fmt.sbprintf(&b, "}}\n#assert(len(%s) == len(%s.%s))\n\n", _mirror(&s, n), s.alias, n)
	}
	for n in s.structs {_write_struct(&b, &s, n)}
	for n in s.options {_write_options(&b, &s, n)}
	for n in s.handles {_write_handle(&b, &s, n, r)}
	for n in s.callbacks {_write_callback(&b, &s, n)}
	for n in s.struct_arrays {_write_struct_array(&b, &s, n)}
	strings.write_string(&b, strings.to_string(body))
	r.accessors[p.name] = s.accessors
	for f in s.no_accessor {append(&r.left_out, fmt.aprintf("%s.%s: field without accessor", p.name, f))}
	return strings.to_string(b), true
}

// the Odin type of a field of a mirror struct
_mirror_field_type :: proc(s: ^Wrap_State, ty: Ty) -> string {
	#partial switch ty.kind {
	case .F64:
		return "f64"
	case .Int:
		return "i64"
	case .Bool:
		return "i32"
	case .Enum, .Struct:
		return _mirror(s, ty.name)
	case .Fixed_F64:
		return fmt.aprintf("[%d]f64", ty.n)
	case .Fixed_Int:
		return fmt.aprintf("[%d]i64", ty.n)
	case .U8:
		return "u8"
	case .Date:
		return "Core_Date"
	case .Bit_Set:
		return "u32"
	case .Complex:
		return "Complex"
	case .Handle:
		return fmt.aprintf("^%s", _mirror(s, ty.name))
	}
	return "?"
}

// the conversion of a wotan value to its mirror type
_to_mirror :: proc(s: ^Wrap_State, ty: Ty, v: string) -> string {
	#partial switch ty.kind {
	case .F64, .Fixed_F64:
		return v
	case .Int:
		return fmt.aprintf("i64(%s)", v)
	case .Bool:
		return fmt.aprintf("1 if %s else 0", v)
	case .Enum:
		return fmt.aprintf("%s(%s)", _mirror(s, ty.name), v)
	case .Struct:
		return fmt.aprintf("_%s(%s)", strings.to_lower(_mirror(s, ty.name)), v)
	case .Date:
		return fmt.aprintf("_date_out(%s)", v)
	case .Bit_Set:
		return fmt.aprintf("_set_out(%s)", v)
	case .Complex:
		return fmt.aprintf("_complex_out(%s)", v)
	}
	return v
}

// a struct of numbers: its mirror and the conversion
_write_struct :: proc(b: ^strings.Builder, s: ^Wrap_State, name: string) {
	st := s.info.structs[name]
	mirror := _mirror(s, name)
	fmt.sbprintf(b, "%s :: struct {{\n", mirror)
	for f in st.fields.list {
		ty := _ty(s.info, f.type)
		comment := strings.join(_comment_lines(f.comment), " ")
		for fname in f.names {
			fmt.sbprintf(b, "\t%s: %s,", _name_of(fname), _mirror_field_type(s, ty))
			if comment != "" {fmt.sbprintf(b, " // %s", comment)}
			strings.write_string(b, "\n")
		}
	}
	fmt.sbprintf(b, "}}\n\n")
	fmt.sbprintf(b, "@(private)\n_%s :: proc \"contextless\" (v: %s) -> (r: %s) {{\n", strings.to_lower(mirror), _odin_type(s, name), mirror)
	for f in st.fields.list {
		ty := _ty(s.info, f.type)
		for fn in f.names {
			fname := _name_of(fn)
			if ty.kind == .Handle {
				fmt.sbprintf(b, "\tr.%s = nil // a handle the struct does not own: not handed out\n", fname)
			} else if ty.kind == .Fixed_Int {
				fmt.sbprintf(b, "\tfor i in 0 ..< %d {{r.%s[i] = i64(v.%s[i])}}\n", ty.n, fname, fname)
			} else {
				fmt.sbprintf(b, "\tr.%s = %s\n", fname, _to_mirror(s, ty, fmt.tprintf("v.%s", fname)))
			}
		}
	}
	fmt.sbprintf(b, "\treturn\n}}\n\n")
}

// an options struct: its C mirror (struct_size first, zero = default), its
// _init function and the conversion that checks it
_write_options :: proc(b: ^strings.Builder, s: ^Wrap_State, name: string) {
	st := s.info.structs[name]
	mirror := _mirror(s, name)
	cbase := _c_base(s, name)
	for l in _comment_lines(s.info.struct_docs[name]) {fmt.sbprintf(b, "// %s\n", l)}
	fmt.sbprintf(b, "// Options: zero the struct and set struct_size (or call %s_init); a zero field is the default.\n", cbase)
	fmt.sbprintf(b, "%s :: struct {{\n\tstruct_size: i64,\n", mirror)
	for f in st.fields.list {
		ty := _ty(s.info, f.type)
		if ty.kind == .Callback || ty.kind == .Proc_Field {continue}
		comment := strings.join(_comment_lines(f.comment), " ")
		for fn in f.names {
			n := _name_of(fn)
			t: string
			#partial switch ty.kind {
			case .F64:
				t = "f64"
			case .Int:
				t = "i64"
			case .Bool:
				t = "i32"
			case .Enum:
				t = _mirror(s, ty.name)
			case .String:
				t = "cstring"
			case .Maybe_F64:
				fmt.sbprintf(b, "\thas_%s: i32, // 1: %s is given\n", n, n)
				t = "f64"
			case .Maybe_Int:
				fmt.sbprintf(b, "\thas_%s: i32, // 1: %s is given\n", n, n)
				t = "i64"
			case .Slice_F64:
				t = "[^]f64"
			case .Slice_Int:
				t = "[^]i64"
			case .Slice_String:
				t = "[^]cstring"
			case .Slice_Bool:
				t = "[^]i32"
			case .Slice_Slice_F64:
				t = "[^][^]f64"
			case .Fixed_F64:
				t = fmt.aprintf("[%d]f64", ty.n)
			case .Fixed_Int:
				t = fmt.aprintf("[%d]i64", ty.n)
			case .U64:
				t = "u64"
			case .Date:
				t = "Core_Date"
			case .Bit_Set:
				t = "u32"
				comment = fmt.aprintf("%s%sbits 1 << %s", comment, "; " if comment != "" else "", _c_base(s, ty.key))
			case .Struct:
				t = _mirror(s, ty.name)
			case .Slice_Struct, .Slice_Row:
				t = fmt.aprintf("[^]%s", _mirror(s, ty.name))
			case .Enum_Array:
				t = fmt.aprintf("[%d]%s", ty.n, _mirror(s, ty.name))
				idx := fmt.aprintf("indexed by %s", _c_base(s, ty.key))
				comment = idx if comment == "" else fmt.aprintf("%s (%s)", comment, idx)
			case .Options:
				t = fmt.aprintf("^%s", _mirror(s, ty.name))
				if comment == "" {comment = "NULL: the defaults"} else {comment = fmt.aprintf("%s (NULL: the defaults)", comment)}
			}
			fmt.sbprintf(b, "\t%s: %s,", n, t)
			if comment != "" {fmt.sbprintf(b, " // %s", comment)}
			strings.write_string(b, "\n")
			#partial switch ty.kind {
			case .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_String, .Slice_Struct, .Slice_Row:
				fmt.sbprintf(b, "\t%s_len: i64,\n", n)
			case .Slice_Slice_F64:
				fmt.sbprintf(b, "\t%s_lens: [^]i64, // the length of each array\n\t%s_count: i64, // the number of arrays\n", n, n)
			}
		}
	}
	strings.write_string(b, "}\n\n")
	fmt.sbprintf(b, "// Sets the options to their defaults (zero) and struct_size.\n")
	fmt.sbprintf(b, "@(export, link_name = \"%s_init\")\n%s_init :: proc \"c\" (out: ^%s) {{\n", cbase, cbase, mirror)
	fmt.sbprintf(b, "\tif out == nil {{return}}\n\tout^ = {{}}\n\tout.struct_size = size_of(%s)\n}}\n\n", mirror)
	fmt.sbprintf(b, "@(private)\n_%s_in :: proc(p: ^%s) -> (o: %s.%s, msg: string) {{\n", strings.to_lower(mirror), mirror, s.alias, name)
	fmt.sbprintf(b, "\tm, ok := _read_options(p, %s)\n\tif !ok {{return {{}}, \"struct_size of the options is not set\"}}\n", mirror)
	for f in st.fields.list {
		ty := _ty(s.info, f.type)
		if ty.kind == .Callback || ty.kind == .Proc_Field {continue}
		for fn in f.names {
			n := _name_of(fn)
			#partial switch ty.kind {
			case .F64:
				fmt.sbprintf(b, "\to.%s = m.%s\n", n, n)
			case .Int:
				fmt.sbprintf(b, "\to.%s = int(m.%s)\n", n, n)
			case .Bool:
				fmt.sbprintf(b, "\to.%s = m.%s != 0\n", n, n)
			case .Enum:
				em := _mirror(s, ty.name)
				fmt.sbprintf(b, "\tif m.%s < min(%s) || m.%s > max(%s) {{return {{}}, \"options.%s is out of range\"}}\n", n, em, n, em, n)
				fmt.sbprintf(b, "\to.%s = %s(m.%s)\n", n, _odin_type(s, ty.name), n)
			case .String:
				fmt.sbprintf(b, "\to.%s = string(m.%s)\n", n, n)
			case .Maybe_F64:
				fmt.sbprintf(b, "\tif m.has_%s != 0 {{o.%s = m.%s}}\n", n, n, n)
			case .Maybe_Int:
				fmt.sbprintf(b, "\tif m.has_%s != 0 {{o.%s = int(m.%s)}}\n", n, n, n)
			case .Slice_F64, .Slice_Int, .Slice_String:
				helper := "_strings" if ty.kind == .Slice_String else "_slice"
				fmt.sbprintf(b, "\t%s_s, %s_ok := %s(m.%s, m.%s_len)\n", n, n, helper, n, n)
				fmt.sbprintf(b, "\tif !%s_ok {{return {{}}, \"options.%s is NULL or its length is negative\"}}\n", n, n)
				if ty.kind == .Slice_Int {
					fmt.sbprintf(b, "\to.%s = transmute([]int)%s_s\n", n, n)
				} else {
					fmt.sbprintf(b, "\to.%s = %s_s\n", n, n)
				}
			case .Slice_Bool:
				fmt.sbprintf(b, "\t%s_s, %s_ok := _bools(m.%s, m.%s_len)\n", n, n, n, n)
				fmt.sbprintf(b, "\tif !%s_ok {{return {{}}, \"options.%s is NULL or its length is negative\"}}\n", n, n)
				fmt.sbprintf(b, "\to.%s = %s_s\n", n, n)
			case .Slice_Slice_F64:
				fmt.sbprintf(b, "\t%s_s, %s_ok := _slices(m.%s, m.%s_lens, m.%s_count)\n", n, n, n, n, n)
				fmt.sbprintf(b, "\tif !%s_ok {{return {{}}, \"options.%s, %s_lens or %s_count is not valid\"}}\n", n, n, n, n)
				fmt.sbprintf(b, "\to.%s = %s_s\n", n, n)
			case .Fixed_F64, .U64:
				fmt.sbprintf(b, "\to.%s = m.%s\n", n, n)
			case .Date:
				fmt.sbprintf(b, "\tif _date_bad(m.%s) {{return {{}}, \"options.%s is not a valid date\"}}\n\to.%s = _date_in(m.%s)\n", n, n, n, n)
			case .Bit_Set:
				fmt.sbprintf(b, "\t%s_set, %s_set_ok := _set_in(m.%s, %s)\n\tif !%s_set_ok {{return {{}}, \"options.%s has bits of no %s\"}}\n\to.%s = %s_set\n", n, n, n, _odin_type(s, ty.name), n, n, ty.key, n, n)
			case .Fixed_Int:
				fmt.sbprintf(b, "\tfor v, i in m.%s {{o.%s[i] = int(v)}}\n", n, n)
			case .Struct:
				_write_flat_in(b, s, ty.name, fmt.tprintf("m.%s", n), fmt.tprintf("o.%s", n), fmt.tprintf("options.%s", n), "\t")
			case .Slice_Struct:
				fmt.sbprintf(b, "\t%s_s, %s_ok := _slice(m.%s, m.%s_len)\n", n, n, n, n)
				fmt.sbprintf(b, "\tif !%s_ok {{return {{}}, \"options.%s is NULL or its length is negative\"}}\n", n, n)
				fmt.sbprintf(b, "\to.%s = make([]%s, len(%s_s), context.temp_allocator)\n", n, _odin_type(s, ty.name), n)
				fmt.sbprintf(b, "\tfor &e, i in %s_s {{\n", n)
				_write_flat_in(b, s, ty.name, "e", fmt.tprintf("o.%s[i]", n), fmt.tprintf("options.%s", n), "\t\t")
				strings.write_string(b, "\t}\n")
			case .Slice_Row:
				fmt.sbprintf(b, "\t%s_s, %s_ok := _slice(m.%s, m.%s_len)\n", n, n, n, n)
				fmt.sbprintf(b, "\tif !%s_ok {{return {{}}, \"options.%s is NULL or its length is negative\"}}\n", n, n)
				fmt.sbprintf(b, "\to.%s = make([]%s, len(%s_s), context.temp_allocator)\n", n, _odin_type(s, ty.name), n)
				fmt.sbprintf(b, "\tfor &e, i in %s_s {{\n", n)
				fmt.sbprintf(b, "\t\temsg: string\n\t\to.%s[i], emsg = _%s_in(&e)\n", n, strings.to_lower(_mirror(s, ty.name)))
				fmt.sbprintf(b, "\t\tif emsg != \"\" {{return {{}}, _nested_msg(\"%s[i]\", emsg)}}\n\t}}\n", n)
			case .Enum_Array:
				fmt.sbprintf(b, "\tfor &e, i in m.%s {{\n", n)
				_write_flat_in(b, s, ty.name, "e", fmt.tprintf("o.%s[%s.%s(i)]", n, s.alias, ty.key), fmt.tprintf("options.%s", n), "\t\t")
				strings.write_string(b, "\t}\n")
			case .Options:
				fmt.sbprintf(b, "\t%s_o, %s_msg := _%s_in(m.%s)\n", n, n, strings.to_lower(_mirror(s, ty.name)), n)
				fmt.sbprintf(b, "\tif %s_msg != \"\" {{return {{}}, _nested_msg(\"%s\", %s_msg)}}\n", n, n, n)
				fmt.sbprintf(b, "\to.%s = %s_o\n", n, n)
			}
		}
	}
	strings.write_string(b, "\treturn o, \"\"\n}\n\n")
}

// an array of a struct of numbers a procedure returned: a handle with the
// number of elements, element i as the struct's mirror, and _free
_write_struct_array :: proc(b: ^strings.Builder, s: ^Wrap_State, name: string) {
	m := _mirror(s, name)
	cbase := fmt.aprintf("%s_array", _c_base(s, name))
	fmt.sbprintf(b, "// An array of %s a function returned: read it with %s_count and\n// %s_get, free it with %s_free.\n", m, cbase, cbase, cbase)
	fmt.sbprintf(b, "%s_Array :: struct {{\n\tdata: []%s,\n}}\n\n", m, _odin_type(s, name))
	fmt.sbprintf(b, "// The number of elements (0 for NULL).\n@(export, link_name = \"%s_count\")\n%s_count :: proc \"c\" (h: ^%s_Array) -> i64 {{\n\treturn 0 if h == nil else i64(len(h.data))\n}}\n\n", cbase, cbase, m)
	fmt.sbprintf(b, "// Element i.\n@(export, link_name = \"%s_get\")\n%s_get :: proc \"c\" (h: ^%s_Array, i: i64, out: ^%s) -> Status {{\n\tcontext = runtime.default_context()\n", cbase, cbase, m, m)
	fmt.sbprintf(b, "\tif h == nil || out == nil || i < 0 || i >= i64(len(h.data)) {{return _fail(.Invalid_Argument, \"%s_get: invalid handle, index or output\")}}\n", cbase)
	fmt.sbprintf(b, "\tout^ = %s\n\treturn .Ok\n}}\n\n", _to_mirror(s, Ty{kind = .Struct, name = name}, "h.data[i]"))
	fmt.sbprintf(b, "// Frees the array (NULL is ignored).\n@(export, link_name = \"%s_free\")\n%s_free :: proc \"c\" (h: ^%s_Array) {{\n\tif h == nil {{return}}\n\tcontext = runtime.default_context()\n\tdelete(h.data)\n\tfree(h)\n}}\n\n", cbase, cbase, m)
}

// the fields of a flat struct from its C mirror src into dst, enums checked
_write_flat_in :: proc(b: ^strings.Builder, s: ^Wrap_State, name, src, dst, label, indent: string, cfn := "") {
	for f in s.info.structs[name].fields.list {
		ty := _ty(s.info, f.type)
		for fn in f.names {
			n := _name_of(fn)
			#partial switch ty.kind {
			case .F64, .U8:
				fmt.sbprintf(b, "%s%s.%s = %s.%s\n", indent, dst, n, src, n)
			case .Int:
				fmt.sbprintf(b, "%s%s.%s = int(%s.%s)\n", indent, dst, n, src, n)
			case .Bool:
				fmt.sbprintf(b, "%s%s.%s = %s.%s != 0\n", indent, dst, n, src, n)
			case .Enum:
				em := _mirror(s, ty.name)
				if cfn != "" {
					fmt.sbprintf(b, "%sif %s.%s < min(%s) || %s.%s > max(%s) {{return _fail(.Invalid_Argument, \"%s: %s.%s is out of range\")}}\n", indent, src, n, em, src, n, em, cfn, label, n)
				} else {
					fmt.sbprintf(b, "%sif %s.%s < min(%s) || %s.%s > max(%s) {{return {{}}, \"%s.%s is out of range\"}}\n", indent, src, n, em, src, n, em, label, n)
				}
				fmt.sbprintf(b, "%s%s.%s = %s(%s.%s)\n", indent, dst, n, _odin_type(s, ty.name), src, n)
			case .Date:
				if cfn != "" {
					fmt.sbprintf(b, "%sif _date_bad(%s.%s) {{return _fail(.Invalid_Argument, \"%s: %s.%s is not a valid date\")}}\n", indent, src, n, cfn, label, n)
				} else {
					fmt.sbprintf(b, "%sif _date_bad(%s.%s) {{return {{}}, \"%s.%s is not a valid date\"}}\n", indent, src, n, label, n)
				}
				fmt.sbprintf(b, "%s%s.%s = _date_in(%s.%s)\n", indent, dst, n, src, n)
			case .Bit_Set:
				if cfn != "" {
					fmt.sbprintf(b, "%sif _set_bad(%s.%s, %s) {{return _fail(.Invalid_Argument, \"%s: %s.%s has bits of no %s\")}}\n", indent, src, n, _odin_type(s, ty.name), cfn, label, n, ty.key)
				} else {
					fmt.sbprintf(b, "%sif _set_bad(%s.%s, %s) {{return {{}}, \"%s.%s has bits of no %s\"}}\n", indent, src, n, _odin_type(s, ty.name), label, n, ty.key)
				}
				fmt.sbprintf(b, "%s%s.%s = _set_of(%s.%s, %s)\n", indent, dst, n, src, n, _odin_type(s, ty.name))
			case .Complex:
				fmt.sbprintf(b, "%s%s.%s = complex(%s.%s.re, %s.%s.im)\n", indent, dst, n, src, n, src, n)
			case .Fixed_F64:
				fmt.sbprintf(b, "%s%s.%s = %s.%s\n", indent, dst, n, src, n)
			case .Fixed_Int:
				fmt.sbprintf(b, "%sfor v, i in %s.%s {{%s.%s[i] = int(v)}}\n", indent, src, n, dst, n)
			case .Struct:
				_write_flat_in(b, s, ty.name, fmt.tprintf("%s.%s", src, n), fmt.tprintf("%s.%s", dst, n), fmt.tprintf("%s.%s", label, n), indent, cfn)
			case .Handle:
				if cfn != "" {
					fmt.sbprintf(b, "%sif %s.%s == nil {{return _fail(.Invalid_Argument, \"%s: %s.%s is NULL\")}}\n", indent, src, n, cfn, label, n)
				} else {
					fmt.sbprintf(b, "%sif %s.%s == nil {{return {{}}, \"%s.%s is NULL\"}}\n", indent, src, n, label, n)
				}
				fmt.sbprintf(b, "%s%s.%s = %s.%s.value\n", indent, dst, n, src, n)
			}
		}
	}
}

// a handle passed by value whose Odin default is the zero value (T{})
_zero_handle :: proc(prm: Param) -> bool {
	return prm.ty.kind == .Handle && strings.has_suffix(strings.trim_space(prm.default), "{}")
}

// does the destroy procedure's body mention .field (so the handle owns it)?
_owned :: proc(body, field: string) -> bool {
	needle := fmt.tprintf(".%s", field)
	rest := body
	for {
		i := strings.index(rest, needle)
		if i < 0 {return false}
		after := i + len(needle)
		if after >= len(rest) {return true}
		c := rest[after]
		if !(c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {return true}
		rest = rest[after:]
	}
}

// a handle: the opaque type, its _free and one accessor per field
_write_handle :: proc(b: ^strings.Builder, s: ^Wrap_State, name: string, r: ^Report) {
	st := s.info.structs[name]
	mirror := _mirror(s, name)
	cbase := _c_base(s, name)
	d := s.info.destroy[name]
	body := _src(d.file, d.lit)
	_write_comment(b, _comment_lines(s.info.struct_docs[name]))
	fmt.sbprintf(b, "// A handle: read it with the %s_get_... functions, free it with %s_free.\n", cbase, cbase)
	fmt.sbprintf(b, "%s :: struct {{\n\tvalue: %s.%s,\n}}\n\n", mirror, s.alias, name)
	fmt.sbprintf(b, "// Frees the handle (NULL is ignored).\n@(export, link_name = \"%s_free\")\n%s_free :: proc \"c\" (h: ^%s) {{\n", cbase, cbase, mirror)
	// a destroy procedure that frees the struct frees the handle (value is its first field)
	free_h := "" if s.info.destroy_frees[name] else "\tfree(h)\n"
	extra := ""
	for e in EXTRA_FREE {if e[0] == fmt.tprintf("%s.%s", s.alias[2:], name) {extra = fmt.tprintf("\t%s\n", e[1])}}
	fmt.sbprintf(b, "\tif h == nil {{return}}\n\tcontext = runtime.default_context()\n%s\t%s.%s(%sh.value)\n%s}}\n\n", extra, s.alias, d.name, "" if s.info.destroy_by_value[name] else "&", free_h)
	for f in st.fields.list {
		ty := _ty(s.info, f.type)
		comment := _comment_lines(f.comment)
		for fn in f.names {
			fname := _name_of(fn)
			if strings.has_prefix(fname, "_") {continue}
			if ty.kind == .Handle {
				// a nested handle (the fit of an auto-ARIMA): borrowed, valid while h
				// lives; its own accessors read it
				if !_owned(body, fname) {
					append(&s.no_accessor, fmt.aprintf("%s.%s (not freed by %s)", name, fname, d.name))
					continue
				}
				em := _mirror(s, ty.name)
				fn_name := fmt.aprintf("%s_get_%s", cbase, fname)
				_write_comment(b, comment)
				fmt.sbprintf(b, "// Borrowed: valid while h lives; do not free it.\n")
				fmt.sbprintf(b, "@(export, link_name = \"%s\")\n%s :: proc \"c\" (h: ^%s) -> ^%s {{\n\tif h == nil {{return nil}}\n\treturn (^%s)(&h.value.%s)\n}}\n\n", fn_name, fn_name, mirror, em, em, fname)
				s.accessors += 1
				continue
			}
			if ty.kind == .Options && !_holds_handle(s.info, ty.name) {
				// a nested struct with arrays (the fitted parameters of a model):
				// one accessor per field, named ..._get_<field>_<subfield>
				for sf in s.info.structs[ty.name].fields.list {
					sty := _ty(s.info, sf.type)
					for sn in sf.names {
						sub := _name_of(sn)
						if strings.has_prefix(sub, "_") {continue}
						if sty.kind not_in NESTED_KINDS || (sty.kind in OWNED_KINDS && !_owned(body, sub)) {
							append(&s.no_accessor, fmt.aprintf("%s.%s.%s", name, fname, sub))
							continue
						}
						_write_accessor(b, s, mirror, fmt.aprintf("%s_get_%s_%s", cbase, fname, sub), _comment_lines(sf.comment), sty, fmt.aprintf("h.value.%s.%s", fname, sub), "")
					}
				}
				continue
			}
			if ty.kind not_in ACCESSOR_KINDS || ((ty.kind == .Struct || ty.kind == .Slice_Struct) && _holds_handle(s.info, ty.name)) {
				append(&s.no_accessor, fmt.aprintf("%s.%s", name, fname))
				continue
			}
			if ty.kind in OWNED_KINDS && !_owned(body, fname) {
				append(&s.no_accessor, fmt.aprintf("%s.%s (not freed by %s)", name, fname, d.name))
				continue
			}
			v := fmt.aprintf("h.value.%s", fname)
			if ty.kind == .Slice_Row {
				// a count, then one accessor per field of the elements, with an index
				_write_count(b, s, cbase, fname, mirror, v)
				for rf in s.info.structs[ty.name].fields.list {
					rty := _ty(s.info, rf.type)
					for rn in rf.names {
						sub := _name_of(rn)
						if strings.has_prefix(sub, "_") {continue}
						if rty.kind not_in ROW_KINDS || (rty.kind in OWNED_KINDS && !_owned(body, sub)) {
							append(&s.no_accessor, fmt.aprintf("%s.%s[i].%s", name, fname, sub))
							continue
						}
						_write_accessor(b, s, mirror, fmt.aprintf("%s_get_%s_%s", cbase, fname, sub), _comment_lines(rf.comment), rty, fmt.aprintf("%s[i].%s", v, sub), v)
					}
				}
				continue
			}
			_write_accessor(b, s, mirror, fmt.aprintf("%s_get_%s", cbase, fname), comment, ty, v, "")
		}
	}
}

// the kinds whose memory a handle must own for an accessor to hand it out
OWNED_KINDS :: bit_set[Kind]{.String, .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_String, .Slice_Slice_F64, .Slice_Struct, .Slice_Row, .Matrix, .Slice_Date}

// one accessor of a handle: v reads the value from h (and the index i when
// rows, the slice it indexes, is given)
_write_accessor :: proc(b: ^strings.Builder, s: ^Wrap_State, mirror, fn_name: string, comment: []string, ty: Ty, v, rows: string) {
	#partial switch ty.kind {
	case .Slice_String, .Slice_Slice_F64, .Slice_Struct:
		// arrays read element by element: their count first
		count, _ := strings.replace(fn_name, "_get_", "_count_", 1)
		fmt.sbprintf(b, "// The number of elements of %s.\n", v[len("h.value."):])
		fmt.sbprintf(b, "@(export, link_name = \"%s\")\n%s :: proc \"c\" (h: ^%s) -> i64 {{\n\tif h == nil {{return 0}}\n\treturn i64(len(%s))\n}}\n\n", count, count, mirror, v)
		s.accessors += 1
	}
	_write_comment(b, comment)
	fmt.sbprintf(b, "@(export, link_name = \"%s\")\n%s :: proc \"c\" (h: ^%s, ", fn_name, fn_name, mirror)
	if rows != "" {strings.write_string(b, "i: i64, ")}
	bad := "h == nil" if rows == "" else fmt.aprintf("h == nil || i < 0 || i >= i64(len(%s))", rows)
	s.accessors += 1
	#partial switch ty.kind {
	case .F64:
		fmt.sbprintf(b, ") -> f64 {{\n\tif %s {{return 0}}\n\treturn %s\n}}\n\n", bad, v)
	case .Int:
		fmt.sbprintf(b, ") -> i64 {{\n\tif %s {{return 0}}\n\treturn i64(%s)\n}}\n\n", bad, v)
	case .Bool:
		fmt.sbprintf(b, ") -> i32 {{\n\tif %s {{return 0}}\n\treturn 1 if %s else 0\n}}\n\n", bad, v)
	case .Enum:
		em := _mirror(s, ty.name)
		fmt.sbprintf(b, ") -> %s {{\n\tif %s {{return {{}}}}\n\treturn %s(%s)\n}}\n\n", em, bad, em, v)
	case .Date:
		fmt.sbprintf(b, ") -> Core_Date {{\n\tif %s {{return {{}}}}\n\treturn _date_out(%s)\n}}\n\n", bad, v)
	case .Bit_Set:
		fmt.sbprintf(b, ") -> u32 {{\n\tif %s {{return 0}}\n\treturn _set_out(%s)\n}}\n\n", bad, v)
	case .Complex:
		fmt.sbprintf(b, ") -> Complex {{\n\tif %s {{return {{}}}}\n\treturn _complex_out(%s)\n}}\n\n", bad, v)
	case .Slice_Date:
		fmt.sbprintf(b, "out_len: ^i64) -> [^]Core_Date {{\n\tif %s {{\n\t\tif out_len != nil {{out_len^ = 0}}\n\t\treturn nil\n\t}}\n", bad)
		fmt.sbprintf(b, "\tif out_len != nil {{out_len^ = i64(len(%s))}}\n\treturn ([^]Core_Date)(raw_data(%s))\n}}\n\n", v, v)
	case .String:
		fmt.sbprintf(b, "out_buf: [^]byte, buf_len: i64) -> i64 {{\n\tif %s {{return -1}}\n\treturn _copy_string(%s, out_buf, buf_len)\n}}\n\n", bad, v)
	case .Slice_F64, .Slice_Int, .Slice_Bool, .Fixed_F64, .Fixed_Int:
		elem := "f64"
		switch {
		case ty.kind == .Slice_Int || ty.kind == .Fixed_Int:
			elem = "i64"
		case ty.kind == .Slice_Bool:
			elem = "u8"
		}
		ptr := fmt.aprintf("([^]%s)(raw_data(%s))", elem, v)
		length := fmt.aprintf("len(%s)", v)
		if ty.kind == .Fixed_F64 || ty.kind == .Fixed_Int {
			ptr = fmt.aprintf("([^]%s)(&%s[0])", elem, v)
			length = fmt.aprintf("%d", ty.n)
		}
		fmt.sbprintf(b, "out_len: ^i64) -> [^]%s {{\n\tif %s {{\n\t\tif out_len != nil {{out_len^ = 0}}\n\t\treturn nil\n\t}}\n", elem, bad)
		fmt.sbprintf(b, "\tif out_len != nil {{out_len^ = i64(%s)}}\n\treturn %s\n}}\n\n", length, ptr)
	case .Matrix:
		// row-major values, owned by the handle
		fmt.sbprintf(b, "out_rows: ^i64, out_cols: ^i64) -> [^]f64 {{\n\tif %s {{\n\t\tif out_rows != nil {{out_rows^ = 0}}\n\t\tif out_cols != nil {{out_cols^ = 0}}\n\t\treturn nil\n\t}}\n", bad)
		fmt.sbprintf(b, "\tif out_rows != nil {{out_rows^ = i64(%s.rows)}}\n\tif out_cols != nil {{out_cols^ = i64(%s.cols)}}\n\treturn raw_data(%s.data)\n}}\n\n", v, v, v)
	case .Slice_String:
		fmt.sbprintf(b, "i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {{\n")
		fmt.sbprintf(b, "\tif h == nil || i < 0 || i >= i64(len(%s)) {{return -1}}\n\treturn _copy_string(%s[i], out_buf, buf_len)\n}}\n\n", v, v)
	case .Slice_Slice_F64:
		fmt.sbprintf(b, "i: i64, out_len: ^i64) -> [^]f64 {{\n")
		fmt.sbprintf(b, "\tif h == nil || i < 0 || i >= i64(len(%s)) {{\n\t\tif out_len != nil {{out_len^ = 0}}\n\t\treturn nil\n\t}}\n", v)
		fmt.sbprintf(b, "\tif out_len != nil {{out_len^ = i64(len(%s[i]))}}\n\treturn raw_data(%s[i])\n}}\n\n", v, v)
	case .Slice_Struct:
		em := _mirror(s, ty.name)
		fmt.sbprintf(b, "i: i64, out: ^%s) -> Status {{\n\tcontext = runtime.default_context()\n", em)
		fmt.sbprintf(b, "\tif h == nil || out == nil || i < 0 || i >= i64(len(%s)) {{return _fail(.Invalid_Argument, \"%s: invalid handle, index or output\")}}\n", v, fn_name)
		fmt.sbprintf(b, "\tout^ = %s\n\treturn .Ok\n}}\n\n", _to_mirror(s, Ty{kind = .Struct, name = ty.name}, fmt.tprintf("%s[i]", v)))
	case .Struct:
		em := _mirror(s, ty.name)
		fmt.sbprintf(b, "out: ^%s) -> Status {{\n\tcontext = runtime.default_context()\n", em)
		fmt.sbprintf(b, "\tif %s || out == nil {{return _fail(.Invalid_Argument, \"%s: invalid handle, index or output\")}}\n", bad, fn_name)
		fmt.sbprintf(b, "\tout^ = %s\n\treturn .Ok\n}}\n\n", _to_mirror(s, ty, v))
	}
}

_write_count :: proc(b: ^strings.Builder, s: ^Wrap_State, cbase, fname, mirror, v: string) {
	fn_name := fmt.aprintf("%s_count_%s", cbase, fname)
	fmt.sbprintf(b, "// The number of elements of %s.\n", fname)
	fmt.sbprintf(b, "@(export, link_name = \"%s\")\n%s :: proc \"c\" (h: ^%s) -> i64 {{\n\tif h == nil {{return 0}}\n\treturn i64(len(%s))\n}}\n\n", fn_name, fn_name, mirror, v)
	s.accessors += 1
}

// the Odin declaration of a wrapper's C parameter(s)
_param_decl :: proc(b: ^strings.Builder, s: ^Wrap_State, prm: Param) {
	n := prm.cname
	ty := prm.ty
	#partial switch ty.kind {
	case .F64:
		fmt.sbprintf(b, "\t%s: f64,\n", n)
	case .Int:
		fmt.sbprintf(b, "\t%s: i64,\n", n)
	case .Bool:
		fmt.sbprintf(b, "\t%s: i32,\n", n)
	case .U8:
		fmt.sbprintf(b, "\t%s: u8,\n", n)
	case .Date:
		fmt.sbprintf(b, "\t%s: Core_Date,\n", n)
	case .Bit_Set:
		fmt.sbprintf(b, "\t%s: u32,\n", n)
	case .Slice_Date:
		fmt.sbprintf(b, "\t%s: [^]Core_Date,\n\t%s_len: i64,\n", n, n)
	case .Slice_Enum:
		fmt.sbprintf(b, "\t%s: [^]%s,\n\t%s_len: i64,\n", n, _mirror(s, ty.name), n)
	case .Struct_Ptr:
		fmt.sbprintf(b, "\t%s: ^%s,\n", n, _mirror(s, ty.name))
	case .Complex:
		fmt.sbprintf(b, "\t%s: Complex,\n", n)
	case .U64:
		fmt.sbprintf(b, "\t%s: u64,\n", n)
	case .Rate_Curve:
		fmt.sbprintf(b, "\t%s: ^Finance_Rate_Curve,\n", n)
	case .Extern_Ptr:
		fmt.sbprintf(b, "\t%s: ^%s,\n", n, _mirror(s, ty.name))
	case .Enum:
		fmt.sbprintf(b, "\t%s: %s,\n", n, _mirror(s, ty.name))
	case .String:
		fmt.sbprintf(b, "\t%s: cstring,\n", n)
	case .Slice_F64:
		fmt.sbprintf(b, "\t%s: [^]f64,\n\t%s_len: i64,\n", n, n)
	case .Slice_Int:
		fmt.sbprintf(b, "\t%s: [^]i64,\n\t%s_len: i64,\n", n, n)
	case .Slice_Bool:
		fmt.sbprintf(b, "\t%s: [^]i32,\n\t%s_len: i64,\n", n, n)
	case .Slice_String:
		fmt.sbprintf(b, "\t%s: [^]cstring,\n\t%s_len: i64,\n", n, n)
	case .Slice_Slice_F64:
		fmt.sbprintf(b, "\t%s: [^][^]f64,\n\t%s_lens: [^]i64,\n\t%s_count: i64,\n", n, n, n)
	case .Slice_Slice_Int:
		fmt.sbprintf(b, "\t%s: [^][^]i64,\n\t%s_lens: [^]i64,\n\t%s_count: i64,\n", n, n, n)
	case .Flat_Struct:
		for f in s.info.structs[ty.name].fields.list {
			fty := _ty(s.info, f.type)
			for fn in f.names {
				_param_decl(b, s, Param{cname = fmt.aprintf("%s_%s", n, _name_of(fn)), ty = fty})
			}
		}
	case .Options, .Options_Ptr, .Handle, .Handle_Ptr:
		fmt.sbprintf(b, "\t%s: ^%s,\n", n, _mirror(s, ty.name))
	case .Slice_Row, .Slice_Struct:
		fmt.sbprintf(b, "\t%s: [^]%s,\n\t%s_len: i64,\n", n, _mirror(s, ty.name), n)
	case .Frame_Ptr:
		fmt.sbprintf(b, "\t%s: ^Core_Dataframe,\n", n)
	case .Matrix, .Matrix_Ptr:
		fmt.sbprintf(b, "\t%s: [^]f64,\n\t%s_rows: i64,\n\t%s_cols: i64,\n", n, n, n)
	case .Callback:
		fmt.sbprintf(b, "\t%s: %s,\n", n, _mirror(s, ty.name))
	case .User_Data:
		fmt.sbprintf(b, "\t%s: rawptr,\n", n)
	case .Fixed_F64, .Fixed2_F64:
		fmt.sbprintf(b, "\t%s: [^]f64,\n", n)
	case .Fixed_Int, .Fixed2_Int:
		fmt.sbprintf(b, "\t%s: [^]i64,\n", n)
	}
}

// an Odin default value as C writes it: enum constants by their C names,
// booleans as 0 and 1
_c_default :: proc(s: ^Wrap_State, prm: Param) -> string {
	#partial switch prm.ty.kind {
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
			return fmt.aprintf("WOTAN_%s_%s", strings.to_upper(_mirror(s, prm.ty.name)), strings.to_upper(field))
		}
	case .Options, .Slice_F64, .Slice_Int, .Slice_String, .Slice_Bool:
		return ""
	case .String:
		if prm.default == "\"\"" {return "NULL"}
	case .Date:
		if strings.has_suffix(strings.trim_space(prm.default), "{}") {return "{0, 0, 0} (no date)"}
	case .Bit_Set:
		if strings.trim_space(prm.default) == "{}" {return "0"}
	}
	if c, ok := s.info.consts[prm.default]; ok {return c.text}
	if strings.has_suffix(prm.default, "QNAN_F64") {return "NAN"}
	if strings.has_suffix(prm.default, "NEG_INF_F64") {return "-INFINITY"}
	if strings.has_suffix(prm.default, "INF_F64") {return "INFINITY"}
	return prm.default
}

_enum_check :: proc(b: ^strings.Builder, s: ^Wrap_State, cfn, name, type_name: string) {
	m := _mirror(s, type_name)
	fmt.sbprintf(b, "\tif %s < min(%s) || %s > max(%s) {{return _fail(.Invalid_Argument, \"%s: %s is not a valid %s\")}}\n", name, m, name, m, cfn, name, strings.to_lower(m))
}

_write_wrapper :: proc(b: ^strings.Builder, s: ^Wrap_State, pd: Proc_Decl, sig: Signature) {
	cfn := fmt.aprintf("wotan_%s_%s", s.pkg.prefix, pd.name)
	_write_comment(b, _comment_lines(pd.decl.docs))
	defaults := make([dynamic]string)
	for prm in sig.params {
		if prm.ty.kind != .Drop && prm.default != "" {
			if d := _c_default(s, prm); d != "" {append(&defaults, fmt.aprintf("%s = %s", prm.cname, d))}
		}
	}
	notes := make([dynamic]string)
	for prm in sig.params {
		#partial switch prm.ty.kind {
		case .Options:
			append(&notes, fmt.aprintf("%s NULL = defaults", prm.cname))
		case .Fixed_F64, .Fixed_Int:
			append(&notes, fmt.aprintf("%s: %d values", prm.cname, prm.ty.n))
		case .Fixed2_F64, .Fixed2_Int:
			append(&notes, fmt.aprintf("%s: %d x %d values, row-major", prm.cname, prm.ty.n, prm.ty.m))
		case .Matrix, .Matrix_Ptr:
			append(&notes, fmt.aprintf("%s: %s_rows x %s_cols values, row-major", prm.cname, prm.cname, prm.cname))
		case .Bit_Set:
			append(&notes, fmt.aprintf("%s: bits 1 << %s", prm.cname, _c_base(s, prm.ty.key)))
		case .Flat_Struct:
			for f in s.info.structs[prm.ty.name].fields.list {
				fty := _ty(s.info, f.type)
				if fty.kind != .Bit_Set {continue}
				for fn in f.names {append(&notes, fmt.aprintf("%s_%s: bits 1 << %s", prm.cname, _name_of(fn), _c_base(s, fty.key)))}
			}
		}
	}
	for res in sig.results {
		#partial switch res.ty.kind {
		case .Fixed_F64, .Fixed_Int:
			append(&notes, fmt.aprintf("out_%s receives %d values", res.name, res.ty.n))
		}
	}
	if pd.decl.docs != nil {strings.write_string(b, "//\n")}
	fmt.sbprintf(b, "// Wraps %s.%s.", s.pkg.name, pd.name)
	if len(defaults) > 0 {fmt.sbprintf(b, " Defaults in Odin: %s.", strings.join(defaults[:], ", "))}
	if len(notes) > 0 {fmt.sbprintf(b, " %s.", strings.join(notes[:], "; "))}
	strings.write_string(b, "\n")
	fmt.sbprintf(b, "@(export, link_name = \"%s\")\n%s :: proc \"c\" (\n", cfn, cfn)
	for prm in sig.params {_param_decl(b, s, prm)}
	for res in sig.results {
		t: string
		#partial switch res.ty.kind {
		case .F64:
			t = "^f64"
		case .Int:
			t = "^i64"
		case .Bool:
			t = "^i32"
		case .Enum, .Struct:
			t = fmt.aprintf("^%s", _mirror(s, res.ty.name))
		case .Date:
			t = "^Core_Date"
		case .Bit_Set:
			t = "^u32"
		case .Complex:
			t = "^Complex"
		case .Column:
			t = "^^Array_F64"
		case .Slice_F64:
			t = "^^Array_F64"
		case .Slice_Int, .Slice_Bool:
			t = "^^Array_I64"
		case .Slice_Slice_F64:
			t = "^^Array_Array_F64"
		case .Slice_Struct:
			t = fmt.aprintf("^^%s_Array", _mirror(s, res.ty.name))
		case .Handle, .Handle_Ptr:
			t = fmt.aprintf("^^%s", _mirror(s, res.ty.name))
		case .Frame:
			t = "^^Core_Dataframe"
		case .Matrix:
			t = "^^Matrix_F64"
		case .Fixed_F64:
			t = "[^]f64"
		case .Fixed_Int:
			t = "[^]i64"
		}
		fmt.sbprintf(b, "\tout_%s: %s,\n", res.name, t)
	}
	strings.write_string(b, ") -> Status {\n\tcontext = _context() // with the seed of wotan_set_seed\n\truntime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()\n\t_clear_error()\n")
	// outputs first, so that a failure leaves handles NULL
	for res in sig.results {
		fmt.sbprintf(b, "\tif out_%s == nil {{return _fail(.Invalid_Argument, \"%s: out_%s is NULL\")}}\n", res.name, cfn, res.name)
		#partial switch res.ty.kind {
		case .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_Slice_F64, .Slice_Struct, .Handle, .Handle_Ptr, .Frame, .Matrix, .Column:
			fmt.sbprintf(b, "\tout_%s^ = nil\n", res.name)
		}
	}
	for prm in sig.params {
		n := prm.cname
		#partial switch prm.ty.kind {
		case .Slice_F64, .Slice_Int, .Slice_Bool, .Slice_String:
			helper := "_slice"
			#partial switch prm.ty.kind {
			case .Slice_Bool:
				helper = "_bools"
			case .Slice_String:
				helper = "_strings"
			}
			fmt.sbprintf(b, "\ta_%s, a_%s_ok := %s(%s, %s_len)\n", n, n, helper, n, n)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL or its length is negative\")}}\n", n, cfn, n)
		case .Slice_Slice_F64, .Slice_Slice_Int:
			helper := "_slices" if prm.ty.kind == .Slice_Slice_F64 else "_int_slices"
			fmt.sbprintf(b, "\ta_%s, a_%s_ok := %s(%s, %s_lens, %s_count)\n", n, n, helper, n, n, n)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s, %s_lens or %s_count is not valid\")}}\n", n, cfn, n, n, n)
		case .Enum:
			_enum_check(b, s, cfn, n, prm.ty.name)
		case .Date:
			// the zero date only where the Odin default is the zero date ("no date")
			if strings.has_suffix(strings.trim_space(prm.default), "{}") {
				fmt.sbprintf(b, "\tif _date_bad(%s) {{return _fail(.Invalid_Argument, \"%s: %s is not a valid date\")}}\n", n, cfn, n)
			} else {
				fmt.sbprintf(b, "\tif _date_bad(%s) || %s == {{}} {{return _fail(.Invalid_Argument, \"%s: %s is not a valid date\")}}\n", n, n, cfn, n)
			}
		case .Bit_Set:
			fmt.sbprintf(b, "\tif _set_bad(%s, %s) {{return _fail(.Invalid_Argument, \"%s: %s has bits of no %s\")}}\n", n, _odin_type(s, prm.ty.name), cfn, n, strings.to_lower(_c_base(s, prm.ty.key)))
		case .Extern_Ptr:
			fmt.sbprintf(b, "\tif %s == nil {{return _fail(.Invalid_Argument, \"%s: %s is NULL\")}}\n", n, cfn, n)
		case .Struct_Ptr:
			fmt.sbprintf(b, "\tif %s == nil {{return _fail(.Invalid_Argument, \"%s: %s is NULL\")}}\n\ta_%s: %s\n", n, cfn, n, n, _odin_type(s, prm.ty.name))
			_write_flat_in(b, s, prm.ty.name, n, fmt.tprintf("a_%s", n), n, "\t", cfn)
		case .Rate_Curve:
			fmt.sbprintf(b, "\ta_%s, a_%s_msg := _rate_curve_in(%s)\n", n, n, n)
			fmt.sbprintf(b, "\tif a_%s_msg != \"\" {{return _fail_in(.Invalid_Argument, \"%s\", a_%s_msg)}}\n", n, cfn, n)
		case .Slice_Enum:
			// each value checked, then converted to the library's enum
			m := _mirror(s, prm.ty.name)
			fmt.sbprintf(b, "\ta_%s_c, a_%s_ok := _slice(%s, %s_len)\n", n, n, n, n)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL or its length is negative\")}}\n", n, cfn, n)
			fmt.sbprintf(b, "\ta_%s := make([]%s, len(a_%s_c), context.temp_allocator)\n", n, _odin_type(s, prm.ty.name), n)
			fmt.sbprintf(b, "\tfor v, i in a_%s_c {{\n\t\tif v < min(%s) || v > max(%s) {{return _fail(.Invalid_Argument, \"%s: %s holds a value that is not a valid %s\")}}\n\t\ta_%s[i] = %s(v)\n\t}}\n", n, m, m, cfn, n, strings.to_lower(m), n, _odin_type(s, prm.ty.name))
		case .Slice_Date:
			fmt.sbprintf(b, "\ta_%s, a_%s_ok := _dates_in(%s, %s_len)\n", n, n, n, n)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL, its length is negative or a date is not valid\")}}\n", n, cfn, n)
		case .Flat_Struct:
			for f in s.info.structs[prm.ty.name].fields.list {
				fty := _ty(s.info, f.type)
				for fn in f.names {
					fp := fmt.aprintf("%s_%s", n, _name_of(fn))
					#partial switch fty.kind {
					case .Enum:
						_enum_check(b, s, cfn, fp, fty.name)
					case .Date:
						fmt.sbprintf(b, "\tif _date_bad(%s) {{return _fail(.Invalid_Argument, \"%s: %s is not a valid date\")}}\n", fp, cfn, fp)
					case .Bit_Set:
						fmt.sbprintf(b, "\tif _set_bad(%s, %s) {{return _fail(.Invalid_Argument, \"%s: %s has bits of no %s\")}}\n", fp, _odin_type(s, fty.name), cfn, fp, strings.to_lower(_c_base(s, fty.key)))
					}
				}
			}
		case .Slice_Row:
			fmt.sbprintf(b, "\ta_%s_c, a_%s_ok := _slice(%s, %s_len)\n", n, n, n, n)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL or its length is negative\")}}\n", n, cfn, n)
			fmt.sbprintf(b, "\ta_%s := make([]%s, len(a_%s_c), context.temp_allocator)\n", n, _odin_type(s, prm.ty.name), n)
			fmt.sbprintf(b, "\tfor &e, i in a_%s_c {{\n", n)
			fmt.sbprintf(b, "\t\temsg: string\n\t\ta_%s[i], emsg = _%s_in(&e)\n", n, strings.to_lower(_mirror(s, prm.ty.name)))
			fmt.sbprintf(b, "\t\tif emsg != \"\" {{return _fail_in(.Invalid_Argument, \"%s\", _nested_msg(\"%s[i]\", emsg))}}\n\t}}\n", cfn, n)
		case .Slice_Struct:
			fmt.sbprintf(b, "\ta_%s_c, a_%s_ok := _slice(%s, %s_len)\n", n, n, n, n)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL or its length is negative\")}}\n", n, cfn, n)
			fmt.sbprintf(b, "\ta_%s := make([]%s, len(a_%s_c), context.temp_allocator)\n", n, _odin_type(s, prm.ty.name), n)
			fmt.sbprintf(b, "\tfor &e, i in a_%s_c {{\n", n)
			_write_flat_in(b, s, prm.ty.name, "e", fmt.tprintf("a_%s[i]", n), fmt.tprintf("%s[i]", n), "\t\t", cfn)
			strings.write_string(b, "\t}\n")
		case .Options, .Options_Ptr:
			fmt.sbprintf(b, "\ta_%s, a_%s_msg := _%s_in(%s)\n", n, n, strings.to_lower(_mirror(s, prm.ty.name)), n)
			fmt.sbprintf(b, "\tif a_%s_msg != \"\" {{return _fail_in(.Invalid_Argument, \"%s\", a_%s_msg)}}\n", n, cfn, n)
			// NULL: Odin's default, a constant (DEFAULT_PLOT_CONFIG)
			if d := strings.trim_space(prm.default); d in s.info.struct_consts {
				fmt.sbprintf(b, "\tif %s == nil {{a_%s = %s.%s}}\n", n, n, s.alias, d)
			}
		case .Handle, .Handle_Ptr, .Frame_Ptr:
			// a pointer whose Odin default is nil: NULL keeps that default
			// (and a handle whose default is the zero value, T{}: NULL is that)
			if !(prm.ty.kind == .Handle_Ptr && strings.trim_space(prm.default) == "nil") && !_zero_handle(prm) {
				fmt.sbprintf(b, "\tif %s == nil {{return _fail(.Invalid_Argument, \"%s: %s is NULL\")}}\n", n, cfn, n)
			}
		case .Matrix, .Matrix_Ptr:
			view := ", view = true" if strings.has_prefix(n, "out") else ""
			fmt.sbprintf(b, "\ta_%s, a_%s_ok := _matrix(%s, %s_rows, %s_cols%s)\n", n, n, n, n, n, view)
			fmt.sbprintf(b, "\tif !a_%s_ok {{return _fail(.Invalid_Argument, \"%s: %s is NULL or its dimensions are negative\")}}\n", n, cfn, n)
		case .Callback:
			fmt.sbprintf(b, "\tif %s == nil {{return _fail(.Invalid_Argument, \"%s: %s is NULL\")}}\n", n, cfn, n)
			user := ""
			for q in sig.params {if q.ty.kind == .User_Data {user = q.cname}}
			fmt.sbprintf(b, "\ta_%s := _%s_Ctx{{%s, %s}}\n", n, _mirror(s, prm.ty.name), n, user)
		case .Fixed_F64, .Fixed_Int, .Fixed2_F64, .Fixed2_Int:
			fmt.sbprintf(b, "\tif %s == nil {{return _fail(.Invalid_Argument, \"%s: %s is NULL\")}}\n", n, cfn, n)
			elem := "f64" if prm.ty.kind == .Fixed_F64 || prm.ty.kind == .Fixed2_F64 else "int"
			if prm.ty.kind == .Fixed_F64 || prm.ty.kind == .Fixed_Int {
				fmt.sbprintf(b, "\ta_%s: [%d]%s\n\tfor i in 0 ..< %d {{a_%s[i] = %s(%s[i])}}\n", n, prm.ty.n, elem, prm.ty.n, n, elem, n)
			} else {
				fmt.sbprintf(b, "\ta_%s: [%d][%d]%s\n", n, prm.ty.n, prm.ty.m, elem)
				fmt.sbprintf(b, "\tfor r in 0 ..< %d {{for c in 0 ..< %d {{a_%s[r][c] = %s(%s[r * %d + c])}}}}\n", prm.ty.n, prm.ty.m, n, elem, n, prm.ty.m)
			}
		}
	}
	for pc in PRECHECKS {
		if pc.proc_ == fmt.tprintf("%s.%s", s.pkg.name, pd.name) {
			fmt.sbprintf(b, "\tif %s {{return _fail(.Invalid_Argument, \"%s: %s\")}}\n", pc.bad, cfn, pc.msg)
		}
	}
	// the call
	strings.write_string(b, "\t")
	outs := 0
	for res in sig.results {
		if outs > 0 {strings.write_string(b, ", ")}
		fmt.sbprintf(b, "res_%s", res.name)
		outs += 1
	}
	if sig.has_ok {
		if outs > 0 {strings.write_string(b, ", ")}
		strings.write_string(b, "res_ok")
		outs += 1
	}
	if outs > 0 {strings.write_string(b, " := ")}
	fmt.sbprintf(b, "%s.%s(", s.alias, pd.name)
	owned := false // a result holds memory
	for res in sig.results {if res.ty.kind in (bit_set[Kind]{.Slice_F64, .Slice_Int, .Slice_Bool, .Slice_Slice_F64, .Slice_Struct, .Handle, .Handle_Ptr, .Frame, .Matrix, .Column}) {owned = true}}
	first := true
	for prm in sig.params {
		// a result on the default context.temp_allocator would be released by
		// the wrapper's temp guard before C reads it
		on_temp := owned && strings.trim_space(prm.default) == "context.temp_allocator"
		if prm.ty.kind == .Drop && (prm.default != "" || prm.name == "loc") && !on_temp {continue}
		if !first {strings.write_string(b, ", ")}
		if prm.ty.kind == .Drop {
			// an allocator without a default
			fmt.sbprintf(b, "%s = context.allocator", prm.name)
			first = false
			continue
		}
		first = false
		n := prm.cname
		fmt.sbprintf(b, "%s = ", prm.name)
		#partial switch prm.ty.kind {
		case .F64:
			strings.write_string(b, n)
		case .Int:
			fmt.sbprintf(b, "int(%s)", n)
		case .Bool:
			fmt.sbprintf(b, "%s != 0", n)
		case .Enum:
			fmt.sbprintf(b, "%s(%s)", _odin_type(s, prm.ty.name), n)
		case .String:
			fmt.sbprintf(b, "string(%s)", n)
		case .Slice_F64, .Slice_Bool, .Slice_String, .Slice_Slice_F64, .Slice_Slice_Int, .Options, .Slice_Row, .Slice_Struct, .Fixed_F64, .Fixed_Int, .Fixed2_F64, .Fixed2_Int:
			fmt.sbprintf(b, "a_%s", n)
		case .Slice_Int:
			fmt.sbprintf(b, "transmute([]int)a_%s", n)
		case .Date:
			fmt.sbprintf(b, "_date_in(%s)", n)
		case .Bit_Set:
			fmt.sbprintf(b, "_set_of(%s, %s)", n, _odin_type(s, prm.ty.name))
		case .Slice_Date, .Slice_Enum, .Struct_Ptr, .Rate_Curve:
			fmt.sbprintf(b, "a_%s", n)
		case .Complex:
			fmt.sbprintf(b, "complex(%s.re, %s.im)", n, n)
		case .U64:
			strings.write_string(b, n)
		case .Handle:
			if _zero_handle(prm) {
				fmt.sbprintf(b, "(%s{{}} if %s == nil else %s.value)", _odin_type(s, prm.ty.name), n, n)
			} else {
				fmt.sbprintf(b, "%s.value", n)
			}
		case .Matrix:
			fmt.sbprintf(b, "a_%s", n)
		case .Options_Ptr:
			fmt.sbprintf(b, "nil if %s == nil else &a_%s", n, n)
		case .Matrix_Ptr:
			// NULL keeps an Odin default of nil (not an empty matrix)
			if strings.trim_space(prm.default) == "nil" {
				fmt.sbprintf(b, "nil if %s == nil else &a_%s", n, n)
			} else {
				fmt.sbprintf(b, "&a_%s", n)
			}
		case .Callback:
			fmt.sbprintf(b, "_%s_tramp", strings.to_lower(_mirror(s, prm.ty.name)))
		case .User_Data:
			for q in sig.params {if q.ty.kind == .Callback {fmt.sbprintf(b, "&a_%s", q.cname)}}
		case .Extern_Ptr:
			fmt.sbprintf(b, "&%s.value", n)
		case .Handle_Ptr:
			if strings.trim_space(prm.default) == "nil" {
				fmt.sbprintf(b, "nil if %s == nil else &%s.value", n, n)
			} else {
				fmt.sbprintf(b, "&%s.value", n)
			}
		case .Frame_Ptr:
			fmt.sbprintf(b, "&%s.df", n)
		case .Flat_Struct:
			fmt.sbprintf(b, "%s{{", _odin_type(s, prm.ty.name))
			fi := 0
			for f in s.info.structs[prm.ty.name].fields.list {
				fty := _ty(s.info, f.type)
				for fn in f.names {
					if fi > 0 {strings.write_string(b, ", ")}
					fi += 1
					fname := _name_of(fn)
					v := fmt.aprintf("%s_%s", n, fname)
					#partial switch fty.kind {
					case .Int:
						v = fmt.aprintf("int(%s)", v)
					case .Bool:
						v = fmt.aprintf("%s != 0", v)
					case .Enum:
						v = fmt.aprintf("%s(%s)", _odin_type(s, fty.name), v)
					case .Date:
						v = fmt.aprintf("_date_in(%s)", v)
					case .Bit_Set:
						v = fmt.aprintf("_set_of(%s, %s)", v, _odin_type(s, fty.name))
					}
					fmt.sbprintf(b, "%s = %s", fname, v)
				}
			}
			strings.write_string(b, "}")
		}
	}
	strings.write_string(b, ")\n")
	if sig.has_ok {
		fmt.sbprintf(b, "\tif !res_ok {{return _fail(.Failed, \"%s: the input is not valid for %s.%s\")}}\n", cfn, s.pkg.name, pd.name)
	}
	for res in sig.results {
		o := fmt.aprintf("out_%s", res.name)
		rv := fmt.aprintf("res_%s", res.name)
		#partial switch res.ty.kind {
		case .F64, .Int, .Bool, .Enum, .Struct, .Date, .Bit_Set, .Complex:
			fmt.sbprintf(b, "\t%s^ = %s\n", o, _to_mirror(s, res.ty, rv))
		case .Column:
			fmt.sbprintf(b, "\t%s^ = new_clone(Array_F64{{_column_f64(&%s)}})\n", o, rv)
		case .Slice_F64:
			fmt.sbprintf(b, "\t%s^ = new_clone(Array_F64{{%s}})\n", o, rv)
		case .Slice_Int:
			fmt.sbprintf(b, "\t%s^ = new_clone(Array_I64{{transmute([]i64)%s}})\n", o, rv)
		case .Slice_Bool:
			// as 0 and 1
			fmt.sbprintf(b, "\t%s^ = new_clone(Array_I64{{_bools_out(%s)}})\n", o, rv)
		case .Slice_Slice_F64:
			fmt.sbprintf(b, "\t%s^ = new_clone(Array_Array_F64{{%s}})\n", o, rv)
		case .Slice_Struct:
			fmt.sbprintf(b, "\t%s^ = new_clone(%s_Array{{%s}})\n", o, _mirror(s, res.ty.name), rv)
		case .Handle:
			fmt.sbprintf(b, "\t%s^ = new_clone(%s{{%s}})\n", o, _mirror(s, res.ty.name), rv)
		case .Handle_Ptr:
			// the struct the library allocated is the handle
			fmt.sbprintf(b, "\tif %s == nil {{return _fail(.Failed, \"%s: no result\")}}\n\t%s^ = (^%s)(%s)\n", rv, cfn, o, _mirror(s, res.ty.name), rv)
		case .Frame:
			fmt.sbprintf(b, "\t%s^ = new_clone(Core_Dataframe{{%s}})\n", o, rv)
		case .Matrix:
			fmt.sbprintf(b, "\t%s^ = new_clone(Matrix_F64{{%s}})\n", o, rv)
		case .Fixed_F64:
			fmt.sbprintf(b, "\tfor i in 0 ..< %d {{%s[i] = %s[i]}}\n", res.ty.n, o, rv)
		case .Fixed_Int:
			fmt.sbprintf(b, "\tfor i in 0 ..< %d {{%s[i] = i64(%s[i])}}\n", res.ty.n, o, rv)
		}
	}
	strings.write_string(b, "\treturn .Ok\n}\n\n")
}


// a callback type: its C function pointer type, which takes slices as pointer
// and length (slices after the first are the callback's outputs, out_ in C)
// and, for an (f64, bool) result, the bool through out_ok (preset to 1); and
// the trampoline that wotan calls, which calls the C function with the
// caller's user data
_write_callback :: proc(b: ^strings.Builder, s: ^Wrap_State, name: string) {
	cb := s.info.callbacks[name]
	m := _mirror(s, name)
	ks := _callback_results(s.info, cb.pt)
	cps := make([dynamic]string) // the C function's parameters
	tps := make([dynamic]string) // the trampoline's
	args := make([dynamic]string) // the trampoline's call of the C function
	user := ""
	first_slice := true
	for f in cb.pt.params.list {
		ty := _ty(s.info, f.type)
		for nm in f.names {
			n := _cname(_name_of(nm))
			if ty.kind == .User_Data {
				user = n
				if len(ks) == 2 {
					append(&cps, "out_ok: ^i32")
					append(&args, "&ok")
				}
				append(&cps, fmt.aprintf("%s: rawptr", n))
				append(&tps, fmt.aprintf("%s: rawptr", n))
				append(&args, "ctx.user_data")
				continue
			}
			#partial switch ty.kind {
			case .F64:
				append(&cps, fmt.aprintf("%s: f64", n))
				append(&tps, fmt.aprintf("%s: f64", n))
				append(&args, n)
			case .Int:
				append(&cps, fmt.aprintf("%s: i64", n))
				append(&tps, fmt.aprintf("%s: int", n))
				append(&args, fmt.aprintf("i64(%s)", n))
			case .Bool:
				append(&cps, fmt.aprintf("%s: i32", n))
				append(&tps, fmt.aprintf("%s: bool", n))
				append(&args, fmt.aprintf("i32(1) if %s else 0", n))
			case .Enum:
				append(&cps, fmt.aprintf("%s: %s", n, _mirror(s, ty.name)))
				append(&tps, fmt.aprintf("%s: %s", n, _odin_type(s, ty.name)))
				append(&args, fmt.aprintf("%s(%s)", _mirror(s, ty.name), n))
			case .Slice_F64:
				cn := n if first_slice || _mutable_name(n) else fmt.aprintf("out_%s", n)
				first_slice = false
				append(&cps, fmt.aprintf("%s: [^]f64", cn), fmt.aprintf("%s_len: i64", cn))
				append(&tps, fmt.aprintf("%s: []f64", n))
				append(&args, fmt.aprintf("raw_data(%s)", n), fmt.aprintf("i64(len(%s))", n))
			}
		}
	}
	cret, tret := "", ""
	if len(ks) > 0 {
		#partial switch ks[0] {
		case .F64:
			cret, tret = " -> f64", " -> f64"
		case .Int:
			cret, tret = " -> i64", " -> int"
		case .Bool:
			cret, tret = " -> i32", " -> bool"
		}
		if len(ks) == 2 {tret = " -> (f64, bool)"}
	}
	_write_comment(b, _comment_lines(cb.docs))
	if cb.docs != nil {strings.write_string(b, "//\n")}
	fmt.sbprintf(b, "// The C form of %s.%s. It may be called from several threads at once when the procedure runs in parallel.\n", s.pkg.name, name)
	fmt.sbprintf(b, "%s :: #type proc \"c\" (%s)%s\n\n", m, strings.join(cps[:], ", "), cret)
	fmt.sbprintf(b, "@(private)\n_%s_Ctx :: struct {{\n\tfn:        %s,\n\tuser_data: rawptr,\n}}\n\n", m, m)
	fmt.sbprintf(b, "@(private)\n_%s_tramp :: proc(%s)%s {{\n", strings.to_lower(m), strings.join(tps[:], ", "), tret)
	fmt.sbprintf(b, "\tctx := (^_%s_Ctx)(%s)\n", m, user)
	call := fmt.aprintf("ctx.fn(%s)", strings.join(args[:], ", "))
	switch {
	case len(ks) == 0:
		fmt.sbprintf(b, "\t%s\n", call)
	case len(ks) == 2:
		fmt.sbprintf(b, "\tok: i32 = 1\n\tf := %s\n\treturn f, ok != 0\n", call)
	case ks[0] == .Bool:
		fmt.sbprintf(b, "\treturn %s != 0\n", call)
	case ks[0] == .Int:
		fmt.sbprintf(b, "\treturn int(%s)\n", call)
	case:
		fmt.sbprintf(b, "\treturn %s\n", call)
	}
	strings.write_string(b, "}\n\n")
}

// the enums of wrapped packages (generated before this one) that this
// package's files reach through an import: "optim.OptimizerType" -> its mirror
_foreign_enums :: proc(info: ^Package_Info, r: ^Report, type_prefix: string) {
	for f in info.files {
		for imp in f.imports {
			path := strings.trim(imp.relpath.text, "\"")
			alias := imp.name.text if imp.name.text != "" else filepath.base(path)
			for _, fe in r.enum_mirrors {
				if path != fe.dir && !strings.has_suffix(path, fmt.tprintf("/%s", fe.dir)) {continue}
				info.other_enums[fmt.aprintf("%s.%s", alias, fe.type)] = fe
			}
			// the structs of numbers of a wrapped package before this one: a
			// mirror of this package, converted through that package's import
			for dir, other in r.infos {
				if path != dir && !strings.has_suffix(path, fmt.tprintf("/%s", dir)) {continue}
				for name, st in other.structs {
					if !_fields_ok(other, name, {.F64, .Int, .Bool}, 0) {continue}
					pkg := r.pkg_of_dir[dir]
					key := fmt.aprintf("%s.%s", pkg, name)
					info.other_structs[fmt.aprintf("%s.%s", alias, name)] = {fmt.aprintf("%s%s_%s", type_prefix, _pascal(pkg), name), dir, pkg, name}
					info.structs[key] = st
				}
			}
		}
	}
}
