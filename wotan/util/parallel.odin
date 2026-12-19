package util

import "base:runtime"
import "core:os"
import "core:sync"
import "core:thread"

// ============================================================================
// Shared worker pool for data-parallel loops
// ============================================================================
// Threads are started once (lazily) and sleep on a semaphore between jobs, so a
// parallel loop only pays for a wake-up. A loop splits its threads among its
// ranges: a loop of t ranges gives each range a share of
// parallel_thread_count() / t threads, and a parallel_for called inside a range
// (e.g. a threaded likelihood inside one of four parallel MCMC chains) uses at
// most that share, taken from the workers that are idle at the time. With a
// share of 1 (an outer loop over all threads) a nested call runs serially on
// the calling thread. A call never waits for a busy worker, so nesting cannot
// deadlock.

// parallel_max_threads caps the threads used by parallel_for
// (0 = one per logical processor, 1 = always serial).
parallel_max_threads := 0

// Body of a parallel loop: processes the index range [begin, end).
Parallel_Body :: proc(data: rawptr, begin, end: int)

// parallel_thread_count returns how many threads parallel_for would use.
parallel_thread_count :: proc() -> int {
	n := parallel_max_threads
	if n <= 0 {n = os.get_processor_core_count()}
	return clamp(n, 1, MAX_WORKERS + 1)
}

// parallel_for runs body over [0, n), split into `tasks` contiguous ranges of
// near-equal size (0 = one per available thread; fewer when fewer threads are
// available). The calling thread processes the first range itself. Each index
// is handled by exactly one task, so results do not depend on the number of
// threads as long as body writes disjoint outputs.
parallel_for :: proc(n: int, data: rawptr, body: Parallel_Body, tasks := 0) {
	if n <= 0 {return}
	limit := parallel_thread_count()
	avail := limit if _share == 0 else min(_share, limit)
	t := tasks if tasks > 0 else avail
	t = min(t, n, avail)
	if t <= 1 {
		body(data, 0, n)
		return
	}

	// take up to t - 1 idle workers and a completion slot
	slots: [MAX_WORKERS]int
	got := 0
	disp := -1
	sync.mutex_lock(&_pool.mutex)
	_pool_ensure_workers(limit - 1)
	for k in 0 ..< _pool.started {
		if got == t - 1 {break}
		if _pool.busy[k] {continue}
		_pool.busy[k] = true
		slots[got] = k
		got += 1
	}
	if got > 0 {
		for d in 0 ..< MAX_WORKERS {
			if !_pool.disp_busy[d] {
				_pool.disp_busy[d] = true
				disp = d
				break
			}
		}
	}
	sync.mutex_unlock(&_pool.mutex)
	if got == 0 {
		body(data, 0, n)
		return
	}

	t = got + 1
	chunk := (n + t - 1) / t
	used := (n + chunk - 1) / chunk // drop empty trailing ranges
	if used < t {
		sync.mutex_lock(&_pool.mutex)
		for k in used - 1 ..< got {_pool.busy[slots[k]] = false}
		sync.mutex_unlock(&_pool.mutex)
		t = used
	}
	share := max(avail / t, 1)

	wg := &_pool.done[disp]
	sync.wait_group_add(wg, t - 1)
	for k in 1 ..< t {
		// data is only used until wait_group_wait below, so it may be on the caller's
		// stack: the explicit conversion tells the escape check that this is intended
		s := slots[k - 1]
		_pool.jobs[s] = _Pool_Job {
			body,
			rawptr(data),
			k * chunk,
			min(n, (k + 1) * chunk),
			disp,
			share,
		}
		sync.sema_post(&_pool.wake[s])
	}

	// the calling thread takes the first range with its share of the threads
	saved := _share
	_share = share
	body(data, 0, min(n, chunk))
	_share = saved

	sync.wait_group_wait(wg)
	sync.mutex_lock(&_pool.mutex)
	_pool.disp_busy[disp] = false
	sync.mutex_unlock(&_pool.mutex)
}

MAX_WORKERS :: 63

@(private = "file")
_Pool_Job :: struct {
	body:       Parallel_Body,
	data:       rawptr,
	begin, end: int,
	disp:       int, // the completion slot of the dispatching call
	share:      int, // the threads a nested call may use
}

@(private = "file")
_Worker_Pool :: struct {
	mutex:     sync.Mutex, // guards busy, disp_busy and started
	wake:      [MAX_WORKERS]sync.Sema,
	jobs:      [MAX_WORKERS]_Pool_Job,
	busy:      [MAX_WORKERS]bool, // the worker has a job
	// one completion slot per running dispatch (each one holds at least one
	// worker, so MAX_WORKERS slots suffice); static, so a worker that is
	// still leaving wait_group_done never touches freed memory
	done:      [MAX_WORKERS]sync.Wait_Group,
	disp_busy: [MAX_WORKERS]bool,
	started:   int,
}

@(private = "file")
_pool: _Worker_Pool

// the threads a parallel_for on this thread may use: 0 outside any parallel
// loop (all of them), else the share of the enclosing range
@(private = "file", thread_local)
_share: int

@(private = "file")
_pool_ensure_workers :: proc(n: int) {
	// The workers live for the whole process; allocate them outside any tracking
	// allocator so debug builds do not report them as leaks at exit.
	context.allocator = runtime.heap_allocator()
	for _pool.started < n {
		thread.create_and_start_with_poly_data(_pool.started, proc(slot: int) {
			for {
				sync.sema_wait(&_pool.wake[slot])
				j := _pool.jobs[slot]
				_share = j.share
				j.body(j.data, j.begin, j.end)
				_share = 1
				sync.mutex_lock(&_pool.mutex)
				_pool.busy[slot] = false
				sync.mutex_unlock(&_pool.mutex)
				sync.wait_group_done(&_pool.done[j.disp])
			}
		})
		_pool.started += 1
	}
}
