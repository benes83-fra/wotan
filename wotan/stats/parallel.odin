package stats

import "../util"
import "core:math/rand"

// Helpers for the loops that run on util.parallel_for's worker pool.
//
// Work is split so that the result never depends on the number of threads:
// each output is computed by one task, in the same order as on one thread.
// Random replicates are drawn in fixed blocks (of _RNG_BLOCK, or 1 for
// expensive replicates), each block from its own generator seeded from
// context.random_generator before the loop, so a seeded generator gives the
// same result with any number of threads.
// A task body runs with the worker's context: its scratch memory goes on
// that thread's temp allocator, released by a TEMP_GUARD in the body.

// units of work (about one floating-point operation each) below which a task
// is not worth waking a thread for
@(private)
_PAR_GRAIN :: 50_000.0

// replicates per random-number block
@(private)
_RNG_BLOCK :: 256

// The number of tasks for n items of `cost` units each: one per thread, but
// none smaller than _PAR_GRAIN units, so small problems stay on the calling
// thread.
@(private)
_par_tasks :: proc(n: int, cost: f64) -> int {
	by_work := int(f64(n) * cost / _PAR_GRAIN)
	return max(1, min(util.parallel_thread_count(), n, by_work))
}

// One seed per block of `block` replicates (temp), drawn from
// context.random_generator. Expensive replicates take a block of 1.
@(private)
_block_seeds :: proc(replicates: int, block := _RNG_BLOCK) -> []u64 {
	nb := (replicates + block - 1) / block
	seeds := make([]u64, nb, context.temp_allocator)
	for &s in seeds {s = rand.uint64()}
	return seeds
}
