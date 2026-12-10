package stats

import w "../core"
import la "../linalg"
import "core:fmt"
import "core:math"
import "core:slice"

// Survival analysis of right-censored data: the Kaplan-Meier estimator and
// the log-rank family of tests (R's survfit and survdiff, statsmodels'
// SurvfuncRight and survdiff). Cox regression is in cox.odin.
//
// Every subject has a time and an event flag: true when the event (death,
// failure, default) happened at that time, false when the subject was
// censored then, i.e. still event-free when last seen.

// How the confidence interval of S(t) is formed from Greenwood's variance.
Km_Conf_Type :: enum {
	Log, // exp(log S ± z se(log S)), upper end capped at 1 (R's default)
	Log_Log, // on log(-log S), always inside [0, 1] (Stata, SAS, statsmodels)
	Plain, // S ± z se(S), clipped to [0, 1]
}

// Options of kaplan_meier. The zero value gives 95% intervals of type Log
// and no delayed entry.
Km_Options :: struct {
	entry:      []f64, // delayed entry (left truncation): subject i is at risk on (entry[i], time[i]]; nil = from the start
	confidence: f64, // level of the intervals (0 = 0.95)
	conf_type:  Km_Conf_Type,
}

// The Kaplan-Meier estimate, one row per distinct time (event or censoring)
// in increasing order. Rows where only censorings happen repeat the
// survival of the row before.
Km_Result :: struct {
	time:        []f64,
	n_at_risk:   []f64, // subjects at risk just before the time
	n_events:    []f64,
	n_censored:  []f64,
	survival:    []f64, // S(t), the probability of no event up to and including t
	std_error:   []f64, // Greenwood's standard error of S(t); NaN once S(t) = 0
	ci_low:      []f64, // NaN once S(t) = 0
	ci_high:     []f64,
	n:           int, // subjects
	events:      int, // events in total
	median:      f64, // median survival time; NaN if S never falls below 0.5
	median_low:  f64, // confidence interval of the median (R's rule); NaN when not reached
	median_high: f64,
	confidence:  f64,
	conf_type:   Km_Conf_Type,
}

// Kaplan-Meier estimate of the survival function S(t) = P(T > t).
// Returns ok = false when the lengths differ, a time is not finite, an
// entry is not below its time, or there are no subjects.
//
//     km, _ := stats.kaplan_meier(months, died)
//     defer stats.km_destroy(&km)
//     fmt.println(km.median, km.median_low, km.median_high)
//     fmt.println(stats.km_survival_at(&km, 12))
kaplan_meier :: proc(
	time: []f64,
	event: []bool,
	options := Km_Options{},
	allocator := context.allocator,
) -> (
	res: Km_Result,
	ok: bool,
) {
	n := len(time)
	if n == 0 || len(event) != n || !_all_finite(time) {return {}, false}
	entry := options.entry
	if entry != nil {
		if len(entry) != n {return {}, false}
		for e, i in entry {if !(e < time[i]) || math.is_inf(e) {return {}, false}}
	}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	idx := _order(time)
	// entries in increasing order, to count those that entered before t
	ent_sorted: []f64
	if entry != nil {ent_sorted = _sorted(entry)}
	rows := 0
	for k in 0 ..< n {if k == 0 || time[idx[k]] != time[idx[k - 1]] {rows += 1}}

	res.time = make([]f64, rows, allocator)
	res.n_at_risk = make([]f64, rows, allocator)
	res.n_events = make([]f64, rows, allocator)
	res.n_censored = make([]f64, rows, allocator)
	res.survival = make([]f64, rows, allocator)
	res.std_error = make([]f64, rows, allocator)
	res.ci_low = make([]f64, rows, allocator)
	res.ci_high = make([]f64, rows, allocator)
	res.n = n
	res.confidence = conf
	res.conf_type = options.conf_type
	z := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)

	s, g := 1.0, 0.0 // survival and Greenwood's sum Σ d / (n (n - d))
	gs: _Sum
	k, r, ne := 0, 0, 0
	for k < n {
		t := time[idx[k]]
		d, c := 0, 0
		start := k
		for k < n && time[idx[k]] == t {
			if event[idx[k]] {d += 1} else {c += 1}
			k += 1
		}
		at_risk := n - start
		if entry != nil {
			// subtract those that have not entered yet: entry >= t
			at_risk -= len(ent_sorted) - _count_below(ent_sorted, t)
		}
		nr := f64(at_risk)
		if d > 0 {
			s *= 1 - f64(d) / nr
			if d <
			   at_risk {_sum_add(&gs, f64(d) / (nr * (nr - f64(d))))} else {_sum_add(&gs, math.inf_f64(1))}
			g = _sum(gs)
		}
		ne += d
		res.time[r] = t
		res.n_at_risk[r] = nr
		res.n_events[r] = f64(d)
		res.n_censored[r] = f64(c)
		res.survival[r] = s
		res.std_error[r], res.ci_low[r], res.ci_high[r] = _km_ci(s, g, z, options.conf_type)
		r += 1
	}
	res.events = ne
	res.median = _km_quantile(res.time, res.survival, 0.5)
	// the median's interval: where the lower and upper bands cross 0.5 (R)
	res.median_low = _km_quantile(res.time, res.ci_low, 0.5)
	res.median_high = _km_quantile(res.time, res.ci_high, 0.5)
	return res, true
}

km_destroy :: proc(r: ^Km_Result, allocator := context.allocator) {
	delete(r.time, allocator)
	delete(r.n_at_risk, allocator)
	delete(r.n_events, allocator)
	delete(r.n_censored, allocator)
	delete(r.survival, allocator)
	delete(r.std_error, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	r^ = {}
}

// S(t) of a Kaplan-Meier estimate: 1 before the first time, the step
// function up to the last observed time, NaN after it (unknown) unless the
// estimate has reached 0.
km_survival_at :: proc(r: ^Km_Result, t: f64) -> f64 {
	m := len(r.time)
	if m == 0 || math.is_nan(t) {return math.nan_f64()}
	if t < r.time[0] {return 1}
	if t > r.time[m - 1] {
		return 0 if r.survival[m - 1] == 0 else math.nan_f64()
	}
	lo, hi := 0, m - 1 // last row with time <= t
	for lo < hi {
		mid := (lo + hi + 1) / 2
		if r.time[mid] <= t {lo = mid} else {hi = mid - 1}
	}
	return r.survival[lo]
}

// Restricted mean survival time of a Kaplan-Meier estimate: the area
// ∫₀^τ S(t) dt under the curve up to tau, the expected time without event
// within the first tau time units (R's print(survfit, rmean = tau),
// survRM2's rmst1). The standard error is
// √(Σ A_j² d_j / (n_j (n_j - d_j))) over the event times t_j ≤ tau, with
// A_j = ∫_{t_j}^τ S(t) dt. Returns ok = false when tau is not above 0 or
// lies beyond the last observed time while S is still above 0 there (the
// curve is unknown).
km_rmst :: proc(r: ^Km_Result, tau: f64) -> (rmst, std_error: f64, ok: bool) {
	m := len(r.time)
	if m == 0 || !(tau > 0) || math.is_inf(tau) {return}
	if tau > r.time[m - 1] && r.survival[m - 1] != 0 {return}
	// rows with time < tau; S is constant on [time[j], time[j + 1])
	last := 0
	for last < m && r.time[last] < tau {last += 1}
	// walk back from tau: area holds ∫_{time[j]}^τ S
	area: _Sum
	vs: _Sum
	right := tau
	for j := last - 1; j >= 0; j -= 1 {
		_sum_add(&area, r.survival[j] * (right - r.time[j]))
		right = r.time[j]
		d, nr := r.n_events[j], r.n_at_risk[j]
		if d > 0 && d < nr {
			a := _sum(area)
			_sum_add(&vs, a * a * d / (nr * (nr - d)))
		}
	}
	// before the first time S = 1
	_sum_add(&area, min(right, tau))
	return _sum(area), math.sqrt(_sum(vs)), true
}

// The comparison of two groups by their restricted mean survival times, as
// survRM2's rmst2. Index 0 is the group with the smaller label; the
// difference and ratio are group 1 against group 0.
Rmst_Result :: struct {
	tau:             f64,
	labels:          [2]int,
	n, events:       [2]int,
	rmst:            [2]f64, // ∫₀^τ S(t) dt per group
	std_error:       [2]f64,
	ci_low, ci_high: [2]f64, // rmst ± z se
	difference:      f64, // rmst[1] - rmst[0]
	difference_se:   f64,
	difference_low:  f64,
	difference_high: f64,
	difference_p:    f64, // two-sided z test of no difference
	ratio:           f64, // rmst[1] / rmst[0], interval and test on the log scale
	ratio_low:       f64,
	ratio_high:      f64,
	ratio_p:         f64,
	confidence:      f64,
}

// Compares the restricted mean survival times up to tau of the two groups
// in group (any two integer labels). tau = NaN takes the smaller of the two
// groups' largest times, survRM2's default. Unlike the hazard ratio, the
// difference needs no proportional hazards: it is the time without event
// gained within the first tau time units. Returns ok = false for different
// lengths, a non-finite time, not exactly two groups, an invalid confidence,
// or a tau that one group's curve does not reach (see km_rmst).
//
//     rm, _ := stats.rmst_test(years, died, arm, tau = 10)
//     fmt.println(rm.difference, rm.difference_low, rm.difference_high, rm.difference_p)
rmst_test :: proc(
	time: []f64,
	event: []bool,
	group: []int,
	tau := math.QNAN_F64,
	confidence := 0.95,
) -> (
	res: Rmst_Result,
	ok: bool,
) {
	n := len(time)
	if n == 0 || len(event) != n || len(group) != n || !_all_finite(time) {return}
	if !_valid_confidence(confidence) {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	labels := _int_labels(group, ta)
	if len(labels) != 2 {return}
	t_g: [2][dynamic]f64
	ev_g: [2][dynamic]bool
	for g in 0 ..< 2 {
		t_g[g] = make([dynamic]f64, 0, n, ta)
		ev_g[g] = make([dynamic]bool, 0, n, ta)
	}
	for i in 0 ..< n {
		g := 0 if group[i] == labels[0] else 1
		append(&t_g[g], time[i])
		append(&ev_g[g], event[i])
	}
	tau := tau
	if math.is_nan(tau) {
		tau = min(slice.max(t_g[0][:]), slice.max(t_g[1][:]))
	}
	z := normal_isf(STANDARD_NORMAL, (1 - confidence) / 2)
	for g in 0 ..< 2 {
		km := kaplan_meier(t_g[g][:], ev_g[g][:], allocator = ta) or_return
		res.rmst[g], res.std_error[g] = km_rmst(&km, tau) or_return
		res.ci_low[g] = res.rmst[g] - z * res.std_error[g]
		res.ci_high[g] = res.rmst[g] + z * res.std_error[g]
		res.n[g], res.events[g] = km.n, km.events
		res.labels[g] = labels[g]
	}
	res.tau, res.confidence = tau, confidence
	res.difference = res.rmst[1] - res.rmst[0]
	res.difference_se = math.hypot(res.std_error[0], res.std_error[1])
	res.difference_low = res.difference - z * res.difference_se
	res.difference_high = res.difference + z * res.difference_se
	res.difference_p = 2 * normal_sf(STANDARD_NORMAL, abs(res.difference) / res.difference_se)
	// log ratio by the delta method
	lr := math.ln(res.rmst[1] / res.rmst[0])
	se := math.hypot(res.std_error[0] / res.rmst[0], res.std_error[1] / res.rmst[1])
	res.ratio = res.rmst[1] / res.rmst[0]
	res.ratio_low = math.exp(lr - z * se)
	res.ratio_high = math.exp(lr + z * se)
	res.ratio_p = 2 * normal_sf(STANDARD_NORMAL, abs(lr) / se)
	return res, true
}

// How tied events enter the cumulative hazard (R's survfit ctype).
Na_Ties :: enum {
	Nelson_Aalen, // d / n per time (ctype = 1)
	Fleming_Harrington, // Σ_{l<d} 1 / (n - l): the d tied events leave one at a time (ctype = 2)
}

// Options of nelson_aalen. The zero value is the Nelson-Aalen estimate
// with 95% intervals of type Log and no delayed entry.
Na_Options :: struct {
	entry:      []f64, // delayed entry: subject i is at risk on (entry[i], time[i]]; nil = from the start
	ties:       Na_Ties,
	confidence: f64, // level of the intervals (0 = 0.95)
	conf_type:  Km_Conf_Type, // intervals of S(t) = exp(-H(t)), formed like those of kaplan_meier
}

// The cumulative hazard estimate, one row per distinct time (event or
// censoring) in increasing order, as R's survfit(stype = 2).
Na_Result :: struct {
	time:        []f64,
	n_at_risk:   []f64, // subjects at risk just before the time
	n_events:    []f64,
	n_censored:  []f64,
	cumhaz:      []f64, // H(t), the cumulative hazard up to and including t
	std_error:   []f64, // standard error of H(t): √(Σ d / n²), Fleming-Harrington Σ_{l<d} 1 / (n - l)²
	survival:    []f64, // exp(-H(t)), the Breslow (Fleming-Harrington) estimate of S(t)
	ci_low:      []f64, // interval of S(t); log S has standard error std_error
	ci_high:     []f64,
	n:           int,
	events:      int,
	median:      f64, // median of exp(-H); NaN if it never falls below 0.5
	median_low:  f64,
	median_high: f64,
	confidence:  f64,
	conf_type:   Km_Conf_Type,
}

// Nelson-Aalen estimate of the cumulative hazard H(t) and of the survival
// function exp(-H(t)). Returns ok = false when the lengths differ, a time is
// not finite, an entry is not below its time, or there are no subjects.
//
//     na, _ := stats.nelson_aalen(months, died)
//     defer stats.na_destroy(&na)
//     fmt.println(na.cumhaz, na.std_error)
nelson_aalen :: proc(
	time: []f64,
	event: []bool,
	options := Na_Options{},
	allocator := context.allocator,
) -> (
	res: Na_Result,
	ok: bool,
) {
	n := len(time)
	if n == 0 || len(event) != n || !_all_finite(time) {return {}, false}
	entry := options.entry
	if entry != nil {
		if len(entry) != n {return {}, false}
		for e, i in entry {if !(e < time[i]) || math.is_inf(e) {return {}, false}}
	}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return {}, false}
	w.TEMP_GUARD(ignore = _is_temp(allocator))

	idx := _order(time)
	ent_sorted: []f64
	if entry != nil {ent_sorted = _sorted(entry)}
	rows := 0
	for k in 0 ..< n {if k == 0 || time[idx[k]] != time[idx[k - 1]] {rows += 1}}
	res.time = make([]f64, rows, allocator)
	res.n_at_risk = make([]f64, rows, allocator)
	res.n_events = make([]f64, rows, allocator)
	res.n_censored = make([]f64, rows, allocator)
	res.cumhaz = make([]f64, rows, allocator)
	res.std_error = make([]f64, rows, allocator)
	res.survival = make([]f64, rows, allocator)
	res.ci_low = make([]f64, rows, allocator)
	res.ci_high = make([]f64, rows, allocator)
	res.n = n
	res.confidence = conf
	res.conf_type = options.conf_type
	z := normal_isf(STANDARD_NORMAL, (1 - conf) / 2)

	hs, vs: _Sum
	k, r, ne := 0, 0, 0
	for k < n {
		t := time[idx[k]]
		d, c := 0, 0
		start := k
		for k < n && time[idx[k]] == t {
			if event[idx[k]] {d += 1} else {c += 1}
			k += 1
		}
		at_risk := n - start
		if entry != nil {at_risk -= len(ent_sorted) - _count_below(ent_sorted, t)}
		nr := f64(at_risk)
		switch options.ties {
		case .Nelson_Aalen:
			if d > 0 {
				_sum_add(&hs, f64(d) / nr)
				_sum_add(&vs, f64(d) / (nr * nr))
			}
		case .Fleming_Harrington:
			for l in 0 ..< d {
				_sum_add(&hs, 1 / (nr - f64(l)))
				_sum_add(&vs, 1 / ((nr - f64(l)) * (nr - f64(l))))
			}
		}
		ne += d
		h, v := _sum(hs), _sum(vs)
		s := math.exp(-h)
		res.time[r] = t
		res.n_at_risk[r] = nr
		res.n_events[r] = f64(d)
		res.n_censored[r] = f64(c)
		res.cumhaz[r] = h
		res.std_error[r] = math.sqrt(v)
		res.survival[r] = s
		_, res.ci_low[r], res.ci_high[r] = _km_ci(s, v, z, options.conf_type)
		r += 1
	}
	res.events = ne
	res.median = _km_quantile(res.time, res.survival, 0.5)
	res.median_low = _km_quantile(res.time, res.ci_low, 0.5)
	res.median_high = _km_quantile(res.time, res.ci_high, 0.5)
	return res, true
}

na_destroy :: proc(r: ^Na_Result, allocator := context.allocator) {
	delete(r.time, allocator)
	delete(r.n_at_risk, allocator)
	delete(r.n_events, allocator)
	delete(r.n_censored, allocator)
	delete(r.cumhaz, allocator)
	delete(r.std_error, allocator)
	delete(r.survival, allocator)
	delete(r.ci_low, allocator)
	delete(r.ci_high, allocator)
	r^ = {}
}

// number of sorted values strictly below t
@(private)
_count_below :: proc(sorted: []f64, t: f64) -> int {
	lo, hi := 0, len(sorted)
	for lo < hi {
		mid := (lo + hi) / 2
		if sorted[mid] < t {lo = mid + 1} else {hi = mid}
	}
	return lo
}

// standard error and interval of S from Greenwood's sum g = var(log S)
@(private)
_km_ci :: proc(s, g, z: f64, ct: Km_Conf_Type) -> (se, lo, hi: f64) {
	nan := math.nan_f64()
	if s == 0 || math.is_inf(g) {return nan, nan, nan}
	sl := math.sqrt(g) // se of log S
	se = s * sl
	if g == 0 {return 0, s, s}
	switch ct {
	case .Log:
		lo = s * math.exp(-z * sl)
		hi = min(1, s * math.exp(z * sl))
	case .Log_Log:
		ls := math.ln(s)
		lo = math.pow(s, math.exp(-z * sl / ls))
		hi = math.pow(s, math.exp(z * sl / ls))
	case .Plain:
		lo = max(0, s - z * se)
		hi = min(1, s + z * se)
	}
	return se, lo, hi
}

// The first time a decreasing step curve y falls below p (R's
// quantile.survfit): when it sits at p on a stretch, the midpoint between the
// start of that stretch and the time it drops below. NaN entries count as 0
// (the bands are undefined once S = 0). NaN when y stays at p or above.
@(private)
_km_quantile :: proc(x, y: []f64, p: f64) -> f64 {
	tol := math.sqrt(f64(2.220446049250313e-16))
	prev_x, prev_y := math.nan_f64(), math.nan_f64()
	for i in 0 ..< len(x) {
		v := y[i]
		if math.is_nan(v) {v = 0}
		if i > 0 && v == prev_y {continue} 	// keep the first row of each value
		if v < p - tol {
			if !math.is_nan(prev_y) && abs(prev_y - p) < tol {return (prev_x + x[i]) / 2}
			return x[i]
		}
		prev_x, prev_y = x[i], v
	}
	return math.nan_f64()
}

// ---------------------------------------------------------------------------
// log-rank tests

// The weight of each event time in a test of the log-rank family. n is the
// number at risk and S(t-) the pooled Kaplan-Meier estimate just before t.
Logrank_Weight :: enum {
	Log_Rank, // 1 (Mantel-Cox)
	Gehan_Breslow, // n: the generalised Wilcoxon test, early differences count more
	Tarone_Ware, // √n
	Fleming_Harrington, // S(t-)^p (1 - S(t-))^q; p = 1, q = 0 is R's survdiff(rho = 1)
}

// Options of logrank_test. The zero value is the plain log-rank test.
Logrank_Options :: struct {
	weight: Logrank_Weight,
	p, q:   f64, // exponents of Fleming_Harrington
	strata: []int, // stratum of each subject: the test sums the per-stratum comparisons (nil = one stratum)
}

Logrank_Result :: struct {
	using test: Test_Result, // chi-squared statistic with df = groups - 1
	labels:     []int, // the group labels in increasing order
	n:          []int, // subjects per group
	observed:   []f64, // events per group
	expected:   []f64, // events expected per group if the survival curves were equal
}

// Tests whether the survival curves of the groups are equal: the log-rank
// test (with options.weight its weighted relatives) for k >= 2 groups,
// chi-squared with k - 1 degrees of freedom (R's survdiff). group holds any
// integer label per subject. Returns ok = false for different lengths, a
// non-finite time, fewer than two groups or no events.
logrank_test :: proc(
	time: []f64,
	event: []bool,
	group: []int,
	options := Logrank_Options{},
	allocator := context.allocator,
) -> (
	res: Logrank_Result,
	ok: bool,
) {
	n := len(time)
	if n == 0 || len(event) != n || len(group) != n || !_all_finite(time) {return {}, false}
	if options.strata != nil && len(options.strata) != n {return {}, false}
	if options.weight == .Fleming_Harrington &&
	   !(options.p >= 0 && options.q >= 0 && !math.is_inf(options.p) && !math.is_inf(options.q)) {
		return {}, false
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator

	labels := _int_labels(group, ta)
	kg := len(labels)
	if kg < 2 {return {}, false}
	code := make([]int, n, ta)
	for g, i in group {code[i], _ = slice.binary_search(labels, g)}
	strata := options.strata
	if strata == nil {strata = make([]int, n, ta)}

	// subjects sorted by stratum, then time
	ord := make([]int, n, ta)
	for i in 0 ..< n {ord[i] = i}
	Ctx :: struct {
		t: []f64,
		s: []int,
	}
	ctx := Ctx{time, strata}
	context.user_ptr = &ctx
	slice.sort_by(ord, proc(a, b: int) -> bool {
		c := (^Ctx)(context.user_ptr)
		if c.s[a] != c.s[b] {return c.s[a] < c.s[b]}
		if c.t[a] != c.t[b] {return c.t[a] < c.t[b]}
		return a < b
	})

	m := kg - 1
	u := make([]_Sum, kg, ta)
	obs := make([]_Sum, kg, ta)
	exp_ := make([]_Sum, kg, ta)
	v := make([]_Sum, m * m, ta)
	at := make([]int, kg, ta) // at risk per group
	dg := make([]int, kg, ta) // events per group at the current time
	cnt := make([]int, kg, ta)
	events := 0

	b := 0
	for b < n {
		e := b // stratum [b, e)
		for e < n && strata[ord[e]] == strata[ord[b]] {e += 1}
		slice.zero(at)
		for k in b ..< e {at[code[ord[k]]] += 1; cnt[code[ord[k]]] += 1}
		nrisk := e - b
		km := 1.0 // pooled S(t-)
		k := b
		for k < e {
			t := time[ord[k]]
			slice.zero(dg)
			d, leave := 0, k
			for leave < e && time[ord[leave]] == t {
				if event[ord[leave]] {dg[code[ord[leave]]] += 1; d += 1}
				leave += 1
			}
			if d > 0 {
				nr := f64(nrisk)
				wt := 1.0
				switch options.weight {
				case .Log_Rank:
				case .Gehan_Breslow:
					wt = nr
				case .Tarone_Ware:
					wt = math.sqrt(nr)
				case .Fleming_Harrington:
					wt = math.pow(km, options.p) * math.pow(1 - km, options.q)
				}
				fd := f64(d)
				vf := fd * (nr - fd) / (nr - 1) if nrisk > 1 else 0
				for j in 0 ..< kg {
					pj := f64(at[j]) / nr
					_sum_add(&obs[j], f64(dg[j]))
					_sum_add(&exp_[j], fd * pj)
					_sum_add(&u[j], wt * (f64(dg[j]) - fd * pj))
					if j < m {
						for l in 0 ..< m {
							pl := f64(at[l]) / nr
							_sum_add(
								&v[j * m + l],
								wt * wt * vf * pj * ((1 if j == l else 0) - pl),
							)
						}
					}
				}
				events += d
				km *= 1 - fd / nr
			}
			for q in k ..< leave {at[code[ord[q]]] -= 1}
			nrisk -= leave - k
			k = leave
		}
		b = e
	}
	if events == 0 {return {}, false}
	uu := make([]f64, m, ta)
	vv := make([]f64, m * m, ta)
	for j in 0 ..< m {uu[j] = _sum(u[j])}
	for j in 0 ..< m * m {vv[j] = _sum(v[j])}
	stat, rank := _quad_form_inv(vv, uu, m)
	res.statistic = stat
	res.df = f64(rank)
	res.p_value = chi_squared_sf(Chi_Squared{res.df}, stat) if rank > 0 else math.nan_f64()
	res.labels = slice.clone(labels, allocator)
	res.n = slice.clone(cnt, allocator)
	res.observed = make([]f64, kg, allocator)
	res.expected = make([]f64, kg, allocator)
	for j in 0 ..< kg {
		res.observed[j] = _sum(obs[j])
		res.expected[j] = _sum(exp_[j])
	}
	return res, true
}

logrank_destroy :: proc(r: ^Logrank_Result, allocator := context.allocator) {
	delete(r.labels, allocator)
	delete(r.n, allocator)
	delete(r.observed, allocator)
	delete(r.expected, allocator)
	r^ = {}
}

// logrank_test on DataFrame columns: time (numeric), event (Bool or numeric,
// nonzero = event), group and optional strata (Int, Bool or String). Rows
// with a null in a column used are left out. String groups are numbered in
// sorted order of their labels, which group_labels returns.
logrank_test_from_df :: proc(
	df: ^w.DataFrame,
	time, event, group: string,
	options := Logrank_Options{},
	strata := "",
	allocator := context.allocator,
) -> (
	res: Logrank_Result,
	group_labels: []string,
	ok: bool,
) {
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	t, ev, keep := _surv_columns(df, time, event) or_return
	gcodes, glabels := _group_codes(df, group, ta) or_return
	scodes: []int
	if strata != "" {scodes, _ = _group_codes(df, strata, ta) or_return}
	rows := make([dynamic]int, 0, ta)
	for k, i in keep {
		if k && gcodes[i] >= 0 && (scodes == nil || scodes[i] >= 0) {append(&rows, i)}
	}
	nr := len(rows)
	tt := make([]f64, nr, ta)
	ee := make([]bool, nr, ta)
	gg := make([]int, nr, ta)
	ss: []int
	if scodes != nil {ss = make([]int, nr, ta)}
	for r, i in rows {
		tt[i], ee[i], gg[i] = t[r], ev[r], gcodes[r]
		if ss != nil {ss[i] = scodes[r]}
	}
	opts := options
	opts.strata = ss
	res = logrank_test(tt, ee, gg, opts, allocator) or_return
	group_labels = make([]string, len(res.labels), allocator)
	for l, j in res.labels {group_labels[j] = fmt.aprint(glabels[l], allocator = allocator)}
	return res, group_labels, true
}

// time, event and the rows without nulls of two DataFrame columns
@(private)
_surv_columns :: proc(
	df: ^w.DataFrame,
	time, event: string,
) -> (
	t: []f64,
	ev: []bool,
	keep: []bool,
	ok: bool,
) {
	ta := context.temp_allocator
	tc := _numeric_column(df, time) or_return
	ec := _numeric_column(df, event) or_return
	n := tc.len
	t = make([]f64, n, ta)
	ev = make([]bool, n, ta)
	keep = make([]bool, n, ta)
	for i in 0 ..< n {
		v, null := w.column_at_numeric(tc, i)
		e, enull := w.column_at_numeric(ec, i)
		t[i], ev[i], keep[i] = v, e != 0, !null && !enull
	}
	return t, ev, keep, true
}

// sorted distinct values
@(private)
_int_labels :: proc(x: []int, allocator := context.temp_allocator) -> []int {
	s := slice.clone(x, allocator)
	slice.sort(s)
	return slice.unique(s)
}

// uᵀ V⁻ u for a symmetric positive semi-definite m x m V, with a Cholesky
// factorisation that skips pivots that vanish (a generalised inverse, as R's
// survdiff); rank is the number of pivots kept.
@(private)
_quad_form_inv :: proc(v, u: []f64, m: int) -> (q: f64, rank: int) {
	ta := context.temp_allocator
	l := make([]f64, m * m, ta)
	copy(l, v)
	skip := make([]bool, m, ta)
	y := make([]f64, m, ta)
	rank = la.chol_factor_semidefinite(l, m, 1e-10, skip)
	for j in 0 ..< m {
		if skip[j] {continue}
		s := u[j]
		for k in 0 ..< j {if !skip[k] {s -= l[j * m + k] * y[k]}}
		y[j] = s / l[j * m + j]
		q += y[j] * y[j]
	}
	return q, rank
}
