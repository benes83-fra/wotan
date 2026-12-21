package main

// Regenerates wotan's C interface: wotan/capi/gen_*.odin and wotan/capi/wotan.h.
// Run from the repository root:
//     odin run tools/capi_gen/cmd             write the files
//     odin run tools/capi_gen/cmd -- -check   only report whether they are current

import "core:fmt"
import "core:mem/virtual"
import "core:os"
import "core:slice"
import gen ".."

main :: proc() {
	arena: virtual.Arena
	_ = virtual.arena_init_growing(&arena)
	context.allocator = virtual.arena_allocator(&arena)
	check := len(os.args) > 1 && os.args[1] == "-check"
	r, ok := gen.generate(".", !check)
	if !ok {
		fmt.eprintln("capi_gen: failed (run it from the repository root)")
		os.exit(1)
	}
	for name, n in r.wrapped {fmt.printfln("%s: %d procedures wrapped", name, n)}
	reasons := make([dynamic]string)
	for k in r.skipped {append(&reasons, k)}
	slice.sort(reasons[:])
	fmt.println("left out:")
	for k in reasons {fmt.printfln("  %4d  %s", r.skipped[k], k)}
	if r.up_to_date {
		fmt.println("all files are current")
	} else {
		for p in r.changed {fmt.printfln("%s %s", "out of date:" if check else "written:", p)}
		if check {os.exit(1)}
	}
}
