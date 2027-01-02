package stats

import w "../core"
import "../util"
import "core:math"

// Hierarchical clustering (R's hclust, cutree and cophenetic; dist for
// the dissimilarities). hclust is a port of R's Fortran (F. Murtagh's
// nearest-neighbour list with Lance-Williams updates, and hcass2 for the
// merge matrix and the leaf order), so merges, heights, ties and order
// are R's.
//
// Dissimilarities are "condensed": the n(n-1)/2 values d(i, j), i < j, in
// the order (0,1), (0,2), .., (0,n-1), (1,2), .. (R's dist and scipy's
// pdist use the same order).

Linkage :: enum {
	Complete, // R's default: the largest dissimilarity between the clusters
	Single, // the smallest
	Average, // UPGMA: the mean over all pairs
	Mcquitty, // WPGMA: the mean of the two merged clusters' dissimilarities
	Median, // WPGMC (Gower); meant for squared Euclidean distances
	Centroid, // UPGMC; meant for squared Euclidean distances
	Ward_D, // Ward's criterion on the dissimilarities as given (R's "ward.D"; for squared distances)
	Ward_D2, // Ward's method on Euclidean distances (squared inside; R's "ward.D2", scipy's "ward")
}

Hclust_Result :: struct {
	merge:  []int, // (n-1) x 2 row-major, R's convention: -i is observation i (1-based), +k the cluster of merge k (1-based)
	height: []f64, // n-1 merge heights
	order:  []int, // the observations (0-based) in dendrogram order (R's order - 1)
	n:      int,
	method: Linkage,
}

hclust_destroy :: proc(r: ^Hclust_Result, allocator := context.allocator) {
	delete(r.merge, allocator)
	delete(r.height, allocator)
	delete(r.order, allocator)
	r^ = {}
}

Distance_Metric :: enum {
	Euclidean,
	Maximum, // Chebyshev
	Manhattan,
	Canberra, // Σ |x - y| / |x + y|, 0/0 terms left out (and the sum scaled up for them, as R)
	Binary, // share of the non-zero positions where exactly one is non-zero
	Minkowski, // (Σ |x - y|^p)^(1/p)
}

// Condensed dissimilarities between the rows of x (R's dist). p is the
// Minkowski power. ok is false for ragged or non-finite rows, fewer than
// 2 rows, or p <= 0.
distances :: proc(
	x: [][]f64,
	metric := Distance_Metric.Euclidean,
	p := 2.0,
	allocator := context.allocator,
) -> (
	d: []f64,
	ok: bool,
) {
	m := _mv_columns(x) or_return
	n := len(x)
	if n < 2 || (metric == .Minkowski && !(p > 0)) || math.is_inf(p) {return}
	d = make([]f64, n * (n - 1) / 2, allocator)
	Job :: struct {
		x:      [][]f64,
		d:      []f64,
		metric: Distance_Metric,
		p:      f64,
		m, n:   int,
	}
	job := Job{x, d, metric, p, m, n}
	// row i fills d[i n - i (i + 1) / 2 ..] with its distances to the later
	// rows. Rows get shorter towards the end, so item q takes rows from both
	// ends in turn (0, n - 1, 1, n - 2, ...): any range of items then has
	// about the same work.
	rows :: proc(data: rawptr, begin, end: int) {
		jb := (^Job)(data)
		x, metric, p, m, n := jb.x, jb.metric, jb.p, jb.m, jb.n
		for q in begin ..< end {
			i := q / 2 if q % 2 == 0 else n - 1 - q / 2
			idx := i * n - i * (i + 1) / 2
			for j in i + 1 ..< n {
				a, b := x[i], x[j]
				v := 0.0
				switch metric {
				case .Euclidean:
					for k in 0 ..< m {v += (a[k] - b[k]) * (a[k] - b[k])}
					v = math.sqrt(v)
				case .Maximum:
					for k in 0 ..< m {v = max(v, abs(a[k] - b[k]))}
				case .Manhattan:
					for k in 0 ..< m {v += abs(a[k] - b[k])}
				case .Canberra:
					used := 0
					for k in 0 ..< m {
						num, den := abs(a[k] - b[k]), abs(a[k] + b[k])
						if num == 0 && den == 0 {continue}
						used += 1
						v += num / den
					}
					v = v * f64(m) / f64(used) if used > 0 else math.nan_f64()
				case .Binary:
					total, diff := 0, 0
					for k in 0 ..< m {
						ia, ib := a[k] != 0, b[k] != 0
						if ia || ib {
							total += 1
							if ia != ib {diff += 1}
						}
					}
					v = f64(diff) / f64(total) if total > 0 else 0
				case .Minkowski:
					for k in 0 ..< m {v += math.pow(abs(a[k] - b[k]), p)}
					v = math.pow(v, 1 / p)
				}
				jb.d[idx] = v
				idx += 1
			}
		}
	}
	util.parallel_for(n, &job, rows, _par_tasks(n, f64(n * m) / 2))
	return d, true
}

// Agglomerative clustering of n objects from their condensed
// dissimilarities d (length n(n-1)/2). members (nil = all 1) gives the
// sizes of objects that are themselves clusters (R's members). Ward_D2
// squares d internally and reports heights on the distance scale; Median
// and Centroid use d as given (pass squared Euclidean distances, as in
// R). ok is false for a length that is not n(n-1)/2 with n >= 2, NaN
// dissimilarities, members of the wrong length or not positive, or
// clusters that are infinitely far apart (also by overflow).
hclust :: proc(
	d: []f64,
	method := Linkage.Complete,
	members: []f64 = nil,
	allocator := context.allocator,
) -> (
	res: Hclust_Result,
	ok: bool,
) {
	n := int(math.round((1 + math.sqrt(1 + 8 * f64(len(d)))) / 2))
	if n < 2 || n * (n - 1) / 2 != len(d) {return}
	for v in d {if math.is_nan(v) {return}}
	if members != nil {
		if len(members) != n {return}
		for v in members {if !(v > 0) || math.is_inf(v) {return}}
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	diss := make([]f64, len(d), context.temp_allocator)
	copy(diss, d)
	membr := make([]f64, n, context.temp_allocator)
	for i in 0 ..< n {membr[i] = members[i] if members != nil else 1}
	flag := make([]bool, n, context.temp_allocator)
	nn := make([]int, n, context.temp_allocator)
	disnn := make([]f64, n, context.temp_allocator)
	ia := make([]int, n, context.temp_allocator)
	ib := make([]int, n, context.temp_allocator)
	crit := make([]f64, n, context.temp_allocator)
	for i in 0 ..< n {flag[i] = true}
	// 0-based index of (i, j), i < j, in the condensed vector
	off :: #force_inline proc(n, i, j: int) -> int {return i * n - i * (i + 1) / 2 + j - i - 1}
	if method == .Ward_D2 {for &v in diss {v = v * v}}
	INF := math.inf_f64(1)
	im, jm, jj := 0, 0, 0
	for i in 0 ..< n - 1 {
		dmin := INF
		for j in i + 1 ..< n {
			v := diss[off(n, i, j)]
			if dmin > v {
				dmin = v
				jm = j
			}
		}
		nn[i] = jm
		disnn[i] = dmin
	}
	ncl := n
	for ncl > 1 {
		// the least dissimilarity in the list of nearest neighbours
		dmin := INF
		for i in 0 ..< n - 1 {
			if flag[i] && disnn[i] < dmin {
				dmin = disnn[i]
				im = i
				jm = nn[i]
			}
		}
		if dmin == INF {return} // no finite dissimilarity left
		ncl -= 1
		i2, j2 := min(im, jm), max(im, jm)
		step := n - ncl - 1
		ia[step], ib[step] = i2, j2
		crit[step] = math.sqrt(dmin) if method == .Ward_D2 else dmin
		flag[j2] = false
		// dissimilarities from the new cluster (Lance-Williams)
		dmin = INF
		xx := diss[off(n, i2, j2)]
		for k in 0 ..< n {
			if !flag[k] || k == i2 {continue}
			ind1 := off(n, i2, k) if i2 < k else off(n, k, i2)
			ind2 := off(n, j2, k) if j2 < k else off(n, k, j2)
			mi, mj, mk := membr[i2], membr[j2], membr[k]
			switch method {
			case .Ward_D, .Ward_D2:
				diss[ind1] =
					((mi + mk) * diss[ind1] + (mj + mk) * diss[ind2] - mk * xx) / (mi + mj + mk)
			case .Single:
				diss[ind1] = min(diss[ind1], diss[ind2])
			case .Complete:
				diss[ind1] = max(diss[ind1], diss[ind2])
			case .Average:
				diss[ind1] = (mi * diss[ind1] + mj * diss[ind2]) / (mi + mj)
			case .Mcquitty:
				diss[ind1] = (diss[ind1] + diss[ind2]) / 2
			case .Median:
				diss[ind1] = ((diss[ind1] + diss[ind2]) - xx / 2) / 2
			case .Centroid:
				diss[ind1] =
					(mi * diss[ind1] + mj * diss[ind2] - mi * mj * xx / (mi + mj)) / (mi + mj)
			}
			if i2 < k {
				if diss[ind1] < dmin {
					dmin = diss[ind1]
					jj = k
				}
			} else if diss[ind1] < disnn[k] {
				// R's fix for non-monotone methods: i2 may become k's nearest neighbour
				disnn[k] = diss[ind1]
				nn[k] = i2
			}
		}
		membr[i2] += membr[j2]
		disnn[i2] = dmin
		nn[i2] = jj
		// nearest neighbours that pointed at the merged clusters
		for i in 0 ..< n - 1 {
			if flag[i] && (nn[i] == i2 || nn[i] == j2) {
				dm := INF
				for j in i + 1 ..< n {
					if flag[j] && diss[off(n, i, j)] < dm {
						dm = diss[off(n, i, j)]
						jj = j
					}
				}
				nn[i] = jj
				disnn[i] = dm
			}
		}
	}

	// hcass2: merge matrix in R's convention and the leaf order
	m := n - 1
	iia := make([]int, m, context.temp_allocator)
	iib := make([]int, m, context.temp_allocator)
	for i in 0 ..< m {
		iia[i] = ia[i] + 1
		iib[i] = ib[i] + 1
	}
	for i in 0 ..< m - 1 {
		k := min(ia[i], ib[i]) + 1
		for j in i + 1 ..< m {
			if ia[j] + 1 == k {iia[j] = -(i + 1)}
			if ib[j] + 1 == k {iib[j] = -(i + 1)}
		}
	}
	for i in 0 ..< m {
		iia[i], iib[i] = -iia[i], -iib[i]
		if iia[i] > 0 && iib[i] < 0 {iia[i], iib[i] = iib[i], iia[i]}
		if iia[i] > 0 && iib[i] > 0 {iia[i], iib[i] = min(iia[i], iib[i]), max(iia[i], iib[i])}
	}
	ord := make([dynamic]int, 0, n, context.temp_allocator)
	append(&ord, iia[m - 1], iib[m - 1])
	for i := m - 1; i >= 1; i -= 1 {
		for v, j in ord {
			if v == i {
				ord[j] = iia[i - 1]
				inject_at(&ord, j + 1, iib[i - 1])
				break
			}
		}
	}
	res.merge = make([]int, 2 * m, allocator)
	res.height = make([]f64, m, allocator)
	res.order = make([]int, n, allocator)
	for i in 0 ..< m {
		res.merge[2 * i], res.merge[2 * i + 1] = iia[i], iib[i]
		res.height[i] = crit[i]
	}
	for v, i in ord {res.order[i] = -v - 1}
	res.n = n
	res.method = method
	return res, true
}

// hclust of the rows of x with the dissimilarities of distances(x, metric)
// (Euclidean by default), for Median and Centroid the squared ones.
hclust_rows :: proc(
	x: [][]f64,
	method := Linkage.Complete,
	metric := Distance_Metric.Euclidean,
	allocator := context.allocator,
) -> (
	res: Hclust_Result,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	d := distances(x, metric, 2, context.temp_allocator) or_return
	if method == .Median || method == .Centroid {for &v in d {v *= v}}
	return hclust(d, method, nil, allocator)
}

// Cluster of each observation (0-based, numbered by first appearance in
// observation order: R's cutree - 1) when the tree is cut into k groups.
// ok is false for k outside 1 .. n.
cutree :: proc(
	r: ^Hclust_Result,
	k: int,
	allocator := context.allocator,
) -> (
	groups: []int,
	ok: bool,
) {
	n := r.n
	if k < 1 || k > n {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	// union of the first n - k merges
	parent := make([]int, n, context.temp_allocator)
	for i in 0 ..< n {parent[i] = i}
	find :: proc(parent: []int, i: int) -> int {
		r := i
		for parent[r] != r {r = parent[r]}
		return r
	}
	rep := make([]int, n - 1, context.temp_allocator) // an observation of each merged cluster
	for s in 0 ..< n - k {
		a, b := r.merge[2 * s], r.merge[2 * s + 1]
		ra := -a - 1 if a < 0 else rep[a - 1]
		rb := -b - 1 if b < 0 else rep[b - 1]
		x, y := find(parent, ra), find(parent, rb)
		parent[y] = x
		rep[s] = x
	}
	groups = make([]int, n, allocator)
	label := make([]int, n, context.temp_allocator)
	for &v in label {v = -1}
	next := 0
	for i in 0 ..< n {
		root := find(parent, i)
		if label[root] < 0 {
			label[root] = next
			next += 1
		}
		groups[i] = label[root]
	}
	return groups, true
}

// cutree at height h: the merges with height <= h are kept (R's cutree(h
// = )). ok is false for heights that decrease (centroid / median trees,
// R: "the 'height' component of 'tree' is not sorted").
cutree_height :: proc(
	r: ^Hclust_Result,
	h: f64,
	allocator := context.allocator,
) -> (
	groups: []int,
	ok: bool,
) {
	for i in 1 ..< len(r.height) {if r.height[i] < r.height[i - 1] {return}}
	kept := 0
	for v in r.height {if v <= h {kept += 1}}
	return cutree(r, r.n - kept, allocator)
}

// Cophenetic dissimilarities (R's cophenetic, scipy's cophenet): for each
// pair the height of the merge that first joins them, condensed.
cophenetic :: proc(r: ^Hclust_Result, allocator := context.allocator) -> []f64 {
	n := r.n
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	out := make([]f64, n * (n - 1) / 2, allocator)
	members := make([][dynamic]int, n - 1, context.temp_allocator)
	for s in 0 ..< n - 1 {
		members[s] = make([dynamic]int, 0, 4, context.temp_allocator)
		side :: proc(members: [][dynamic]int, v: int) -> []int {
			if v < 0 {
				t := make([]int, 1, context.temp_allocator)
				t[0] = -v - 1
				return t
			}
			return members[v - 1][:]
		}
		a := side(members, r.merge[2 * s])
		b := side(members, r.merge[2 * s + 1])
		for i in a {
			for j in b {
				lo, hi := min(i, j), max(i, j)
				out[lo * n - lo * (lo + 1) / 2 + hi - lo - 1] = r.height[s]
			}
		}
		append(&members[s], ..a)
		append(&members[s], ..b)
	}
	return out
}

// The tree as scipy's linkage matrix Z ((n-1) x 4 row-major): the two
// cluster ids (observations 0 .. n-1, merge k is n + k), smaller first,
// the height and the size of the new cluster.
hclust_scipy_linkage :: proc(r: ^Hclust_Result, allocator := context.allocator) -> []f64 {
	n := r.n
	z := make([]f64, 4 * (n - 1), allocator)
	size := make([]int, n - 1, context.temp_allocator)
	defer delete(size, context.temp_allocator)
	for s in 0 ..< n - 1 {
		ids: [2]int
		sz := 0
		for t in 0 ..< 2 {
			v := r.merge[2 * s + t]
			if v < 0 {
				ids[t] = -v - 1
				sz += 1
			} else {
				ids[t] = n + v - 1
				sz += size[v - 1]
			}
		}
		size[s] = sz
		z[4 * s] = f64(min(ids[0], ids[1]))
		z[4 * s + 1] = f64(max(ids[0], ids[1]))
		z[4 * s + 2] = r.height[s]
		z[4 * s + 3] = f64(sz)
	}
	return z
}
