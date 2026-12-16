package optimize

import "core:math"
import "core:mem"

// ============================================================================
// Linear assignment
// ============================================================================

// The linear sum assignment problem (scipy.optimize.linear_sum_assignment):
// cost is a rows x cols matrix (row-major); each row is assigned to at most
// one column and each column to at most one row, min(rows, cols) pairs in
// all, so that the summed cost of the pairs is minimal (maximal when
// maximize is true). col_for_row[i] is the column of row i, or -1 when
// rows > cols and row i is left out. The algorithm is the shortest
// augmenting path method of Crouse (2016), as in scipy: O(n³) for n x n.
//
// ok = false (nothing allocated) for a size that does not match, a NaN
// entry, -Inf when minimizing (+Inf when maximizing), or when no complete
// assignment has a finite cost (every row's allowed columns are blocked by
// infinite costs).
linear_sum_assignment :: proc(
	cost: []f64,
	rows, cols: int,
	maximize := false,
	allocator := context.allocator,
) -> (
	col_for_row: []int,
	ok: bool,
) {
	if rows < 0 || cols < 0 || len(cost) != rows * cols {return nil, false}
	for v in cost {
		if math.is_nan(v) || (maximize ? v == math.inf_f64(1) : v == math.inf_f64(-1)) {
			return nil, false
		}
	}
	col_for_row = make([]int, rows, allocator)
	for &c in col_for_row {c = -1}
	if rows == 0 || cols == 0 {return col_for_row, true}

	// work on a matrix with no more rows than columns (transposed if needed),
	// minimizing
	transpose := rows > cols
	nr, nc := rows, cols
	if transpose {nr, nc = cols, rows}
	c := make([]f64, nr * nc, context.temp_allocator)
	defer delete(c, context.temp_allocator)
	for i in 0 ..< rows {
		for j in 0 ..< cols {
			v := -cost[i * cols + j] if maximize else cost[i * cols + j]
			if transpose {c[j * nc + i] = v} else {c[i * nc + j] = v}
		}
	}

	col4row, solved := _lsap(c, nr, nc, context.temp_allocator)
	defer delete(col4row, context.temp_allocator)
	if !solved {
		delete(col_for_row, allocator)
		return nil, false
	}
	if transpose {
		for j, i in col4row {col_for_row[j] = i} 	// row i of the transpose is column i
	} else {
		copy(col_for_row, col4row)
	}
	return col_for_row, true
}

// shortest augmenting path for nr <= nc, minimizing; col4row[i] = column of row i
@(private = "file")
_lsap :: proc(c: []f64, nr, nc: int, allocator: mem.Allocator) -> (col4row: []int, ok: bool) {
	INF :: math.F64_MAX
	u := make([]f64, nr, allocator)
	v := make([]f64, nc, allocator)
	spc := make([]f64, nc, allocator)
	path := make([]int, nc, allocator)
	row4col := make([]int, nc, allocator)
	sr := make([]bool, nr, allocator)
	sc := make([]bool, nc, allocator)
	remaining := make([]int, nc, allocator)
	defer {
		delete(u, allocator)
		delete(v, allocator)
		delete(spc, allocator)
		delete(path, allocator)
		delete(row4col, allocator)
		delete(sr, allocator)
		delete(sc, allocator)
		delete(remaining, allocator)
	}
	col4row = make([]int, nr, allocator)
	for &x in col4row {x = -1}
	for &x in row4col {x = -1}
	for &x in path {x = -1}

	for cur in 0 ..< nr {
		// Dijkstra over reduced costs from row cur to a free column
		min_val := 0.0
		i := cur
		n_rem := nc
		for it in 0 ..< nc {remaining[it] = nc - it - 1}
		for &x in sr {x = false}
		for &x in sc {x = false}
		for &x in spc {x = INF}
		sink := -1
		for sink == -1 {
			index := -1
			lowest := INF
			sr[i] = true
			for it in 0 ..< n_rem {
				j := remaining[it]
				r := min_val + c[i * nc + j] - u[i] - v[j]
				if r < spc[j] {
					path[j] = i
					spc[j] = r
				}
				if spc[j] < lowest || (spc[j] == lowest && row4col[j] == -1) {
					lowest = spc[j]
					index = it
				}
			}
			min_val = lowest
			if index < 0 || min_val >= INF {
				delete(col4row, allocator)
				return nil, false
			}
			j := remaining[index]
			if row4col[j] == -1 {sink = j} else {i = row4col[j]}
			sc[j] = true
			n_rem -= 1
			remaining[index] = remaining[n_rem]
		}

		// update the dual variables
		u[cur] += min_val
		for r in 0 ..< nr {
			if sr[r] && r != cur {u[r] += min_val - spc[col4row[r]]}
		}
		for j in 0 ..< nc {
			if sc[j] {v[j] -= min_val - spc[j]}
		}

		// augment along the path
		j := sink
		for {
			r := path[j]
			row4col[j] = r
			col4row[r], j = j, col4row[r]
			if r == cur {break}
		}
	}
	return col4row, true
}
