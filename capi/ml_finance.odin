package capi

// Hand-written wrappers of ml_finance whose results hold texts: the event
// study (its matched dates point into the input) and the dispersion and
// volatility-risk-premium signals (a recommendation); the feature importances
// (MDI, MDA, SFI) with their models and cross-validation splitters; and the
// orchestrator's daily step.

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:strings"
import la "../wotan/linalg"
import ml "../wotan/analytics/ML"
import mlf "../wotan/ml_finance"

// The numbers of an event study; the CARs and dates are separate results.
Ml_Finance_Event_Study :: struct {
	event_window_start: i64,
	event_window_end:   i64,
	mean_car:           f64,
	t_statistic:        f64,
	num_events:         i64,
}

// The numbers of a dispersion signal; the recommendation goes to a buffer.
Ml_Finance_Dispersion_Signal :: struct {
	index_iv:            f64,
	index_rv:            f64,
	avg_comp_iv:         f64,
	avg_comp_rv:         f64,
	implied_corr:        f64,
	realized_corr:       f64,
	correlation_premium: f64,
	signal:              f64,
	recommendation_len:  i64, // the full length of the recommendation
}

// The numbers of a volatility-risk-premium signal; the recommendation goes to
// a buffer.
Ml_Finance_VRP_Signal :: struct {
	vix_annualized:     f64, // implied volatility (VIX) in %
	rv_annualized:      f64, // forecast realized volatility in %
	vrp:                f64, // implied minus realized, in volatility points
	z_score:            f64, // historical z-score of the VRP
	signal:             f64, // in [-1, 1]
	recommendation_len: i64, // the full length of the recommendation
}

// Cumulative abnormal returns around events (a constant-mean model): returns
// per date of all_dates, each event date looked up in all_dates; estimation
// window [est_start, est_end) and event window [evt_start, evt_end] relative
// to the event. out_cars receives the CAR of each event used, out_dates its
// date (events not found, near the edges or with non-finite returns are
// skipped).
@(export, link_name = "wotan_ml_finance_compute_car")
wotan_ml_finance_compute_car :: proc "c" (
	all_dates: [^]cstring,
	all_dates_len: i64,
	returns: [^]f64,
	returns_len: i64,
	event_dates: [^]cstring,
	event_dates_len: i64,
	est_start, est_end, evt_start, evt_end: i64,
	out: ^Ml_Finance_Event_Study,
	out_cars: ^^Array_F64,
	out_dates: ^^String_List,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_compute_car"
	if out == nil || out_cars == nil || out_dates == nil {return _fail(.Invalid_Argument, fn + ": out, out_cars or out_dates is NULL")}
	out_cars^, out_dates^ = nil, nil
	ad, aok := _strings(all_dates, all_dates_len)
	r, rok := _slice(returns, returns_len)
	ed, eok := _strings(event_dates, event_dates_len)
	if !aok || !rok || !eok {return _fail(.Invalid_Argument, fn + ": an array is NULL or its length is negative")}
	if len(ad) != len(r) {return _fail(.Invalid_Argument, fn + ": needs one return per date")}
	res := mlf.compute_car(ad, r, ed, int(est_start), int(est_end), int(evt_start), int(evt_end), context.allocator)
	out^ = {i64(res.event_window_start), i64(res.event_window_end), res.mean_car, res.t_statistic, i64(res.num_events)}
	// the dates point into event_dates: copied; the CARs move to the array
	dates := make([]string, len(res.dates))
	for d, i in res.dates {dates[i] = strings.clone(d)}
	delete(res.dates)
	out_cars^ = new_clone(Array_F64{res.car_values})
	out_dates^ = new_clone(String_List{dates})
	return .Ok
}

// The implied-against-realized correlation signal of an index and its
// components (one realized volatility and one weight per implied volatility).
// The recommendation is copied into buf (see the text convention).
@(export, link_name = "wotan_ml_finance_compute_dispersion_signal")
wotan_ml_finance_compute_dispersion_signal :: proc "c" (
	index_iv, index_rv: f64,
	comp_ivs: [^]f64,
	comp_ivs_len: i64,
	comp_rvs: [^]f64,
	comp_rvs_len: i64,
	weights: [^]f64,
	weights_len: i64,
	hist_corr_mean, hist_corr_std: f64,
	out_recommendation_buf: [^]byte,
	recommendation_buf_len: i64,
	out: ^Ml_Finance_Dispersion_Signal,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_compute_dispersion_signal"
	if out == nil {return _fail(.Invalid_Argument, fn + ": out is NULL")}
	iv, iok := _slice(comp_ivs, comp_ivs_len)
	rv, rok := _slice(comp_rvs, comp_rvs_len)
	w, wok := _slice(weights, weights_len)
	if !iok || !rok || !wok {return _fail(.Invalid_Argument, fn + ": an array is NULL or its length is negative")}
	if len(rv) != len(iv) || len(w) != len(iv) {return _fail(.Invalid_Argument, fn + ": needs one realized volatility and one weight per component")}
	s := mlf.compute_dispersion_signal(index_iv, index_rv, iv, rv, w, hist_corr_mean, hist_corr_std)
	out^ = {
		s.index_iv, s.index_rv, s.avg_comp_iv, s.avg_comp_rv, s.implied_corr, s.realized_corr,
		s.correlation_premium, s.signal, _copy_string(s.recommendation, out_recommendation_buf, recommendation_buf_len),
	}
	return .Ok
}

// The volatility risk premium of the VIX against a forecast of daily realized
// volatility, as a z-score against its history and a signal in [-1, 1]. The
// recommendation is copied into buf (see the text convention).
@(export, link_name = "wotan_ml_finance_compute_vrp")
wotan_ml_finance_compute_vrp :: proc "c" (
	vix_level, forecast_rv_daily, hist_vrp_mean, hist_vrp_std: f64,
	out_recommendation_buf: [^]byte,
	recommendation_buf_len: i64,
	out: ^Ml_Finance_VRP_Signal,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_ml_finance_compute_vrp: out is NULL")}
	s := mlf.compute_vrp(vix_level, forecast_rv_daily, hist_vrp_mean, hist_vrp_std)
	out^ = {s.vix_annualized, s.rv_annualized, s.vrp, s.z_score, s.signal, _copy_string(s.recommendation, out_recommendation_buf, recommendation_buf_len)}
	return .Ok
}

// ---------------------------------------------------------------------------
// Cross-validation splitters
// ---------------------------------------------------------------------------

// The kind of a cross-validation splitter (ml.CVKind)
Ml_CV_Kind :: enum i32 {
	KFold                = 0, // contiguous folds of the (optionally shuffled) samples
	Stratified_KFold     = 1, // every fold keeps the class proportions of y
	Time_Series          = 2, // walk-forward: train on the past, test on the next block
	Purged_KFold         = 3, // contiguous folds, overlapping labels purged, an embargo after each test block
	Combinatorial_Purged = 4, // CPCV: every choice of n_test_groups of n_splits groups as the test set
}

// A cross-validation splitter (ml.CVSplitter); the fields a kind does not
// use are ignored (set them to 0)
Ml_CV_Splitter :: struct {
	kind:           Ml_CV_Kind,
	n_splits:       i64, // train/test splits (>= 2); groups for the purged kinds
	shuffle:        i32, // KFold, Stratified_KFold: shuffle first (not with the purged kinds)
	random_state:   i64, // seed of the shuffle
	test_size:      i64, // Time_Series: samples per test block (0: n / (n_splits + 1))
	gap:            i64, // Time_Series: samples dropped between train and test
	max_train_size: i64, // Time_Series: 0 = expanding window, else rolling
	label_horizon:  i64, // purged: sample i's label uses observations i ..= i + label_horizon
	label_end:      [^]i64, // purged: per sample the last observation of its label (NULL: label_horizon)
	label_end_len:  i64,
	embargo:        i64, // purged: samples after each test block also kept out of training
	n_test_groups:  i64, // Combinatorial_Purged: test groups per split (0: 2)
}

// The most folds a splitter may make (Combinatorial_Purged makes C(n_splits,
// n_test_groups) of them)
@(private)
CV_MAX_FOLDS :: 4096

// The library splitter of a C one, or a message saying why cv_make_folds
// would stop the process on it (for n samples and labels y), or why a fold
// would be empty
@(private)
_cv_in :: proc(c: ^Ml_CV_Splitter, n: int, y: []f64) -> (cv: ml.CVSplitter, msg: string) {
	if c == nil {return cv, "cv is NULL"}
	if c.kind < min(Ml_CV_Kind) || c.kind > max(Ml_CV_Kind) {return cv, "cv.kind is not a wotan_ml_cv_kind"}
	le, ok := _slice(c.label_end, c.label_end_len)
	if !ok {return cv, "cv.label_end is NULL with a positive length, or its length is negative"}
	k := c.n_splits
	N := i64(n)
	if k < 2 {return cv, "cv.n_splits must be at least 2"}
	switch c.kind {
	case .KFold:
		if k > N {return cv, "KFold needs n_splits <= the number of samples"}
	case .Stratified_KFold:
		if k > N {return cv, "Stratified_KFold needs n_splits <= the number of samples"}
		largest := 0
		for v in y {
			cnt := 0
			for u in y {if u == v {cnt += 1}}
			largest = max(largest, cnt)
		}
		if k > i64(largest) {return cv, "Stratified_KFold needs n_splits <= the largest class count"}
	case .Time_Series:
		if k + 1 > N {return cv, "Time_Series needs n_splits + 1 <= the number of samples"}
		if c.gap < 0 || c.test_size < 0 || c.max_train_size < 0 {return cv, "gap, test_size and max_train_size must not be negative"}
		ts := c.test_size if c.test_size > 0 else N / (k + 1)
		if ts > N || N - c.gap - ts * k <= 0 {return cv, "too few samples for n_splits, test_size and gap"}
	case .Purged_KFold, .Combinatorial_Purged:
		if k > N {return cv, "purged CV needs n_splits <= the number of samples"}
		if c.shuffle != 0 {return cv, "purged CV keeps the time order: shuffle must be 0"}
		if c.label_horizon < 0 || c.embargo < 0 {return cv, "label_horizon and embargo must not be negative"}
		if le != nil && len(le) != n {return cv, "label_end needs one entry per sample"}
		for e, i in le {if e < i64(i) {return cv, "label_end[i] must be >= i"}}
		if c.label_horizon > N || c.embargo > N {return cv, "label_horizon and embargo must not exceed the number of samples"}
		if c.kind == .Combinatorial_Purged {
			g := c.n_test_groups if c.n_test_groups > 0 else 2
			if g >= k {return cv, "Combinatorial_Purged needs n_test_groups < n_splits"}
			folds: i64 = 1 // C(k, g), stopped once above the cap
			for i in 0 ..< g {
				folds = folds * (k - i) / (i + 1)
				if folds > CV_MAX_FOLDS {return cv, "Combinatorial_Purged would make more than 4096 splits"}
			}
		}
	}
	if c.kind != .Combinatorial_Purged && k > CV_MAX_FOLDS {return cv, "more than 4096 splits"}
	cv = ml.CVSplitter {
		kind           = ml.CVKind(c.kind),
		n_splits       = int(k),
		shuffle        = c.shuffle != 0,
		random_state   = int(c.random_state),
		test_size      = int(c.test_size),
		gap            = int(c.gap),
		max_train_size = int(c.max_train_size),
		label_horizon  = int(c.label_horizon),
		label_end      = transmute([]int)le,
		embargo        = int(c.embargo),
		n_test_groups  = int(c.n_test_groups),
	}
	return cv, ""
}

// ---------------------------------------------------------------------------
// Feature importance
// ---------------------------------------------------------------------------

// Fits a classifier to X [rows, cols] row-major, labels y and sample weights
// (NULL when none were given); returns the fitted model, or NULL on failure
Ml_Finance_Importance_Fit :: #type proc "c" (X: [^]f64, rows, cols: i64, y: [^]f64, sample_weight: [^]f64, user: rawptr) -> rawptr

// Writes the class probabilities of X [rows, cols] into out_proba [rows,
// n_classes] row-major, for the given classes (the sorted labels of the whole
// sample; a class the model never saw gets 0); returns 0 on failure
Ml_Finance_Importance_Predict_Proba :: #type proc "c" (model: rawptr, X: [^]f64, rows, cols: i64, classes: [^]f64, n_classes: i64, out_proba: [^]f64, user: rawptr) -> i32

// Frees a model of the fit callback
Ml_Finance_Importance_Free :: #type proc "c" (model: rawptr, user: rawptr)

@(private)
_Imp_Kind :: enum {Forest, Tree, Callbacks}

// A classifier for the MDA and SFI importances: a random forest, a decision
// tree or C callbacks
Ml_Finance_Importance_Model :: struct {
	kind:    _Imp_Kind,
	rf:      ml.RFParams,
	tree:    ml.TreeParams,
	fit:     Ml_Finance_Importance_Fit,
	predict: Ml_Finance_Importance_Predict_Proba,
	free_fn: Ml_Finance_Importance_Free,
	user:    rawptr,
}

// The library model of the C callbacks, the sorted classes and whether a
// callback failed
@(private)
_C_Imp :: struct {
	m:       ^Ml_Finance_Importance_Model,
	classes: []f64,
	failed:  bool,
}

@(private)
_c_imp_model :: proc(c: ^_C_Imp) -> mlf.ImportanceModel {
	fit :: proc(X: ^la.Matrix(f64), y: []f64, w: []f64, user: rawptr, allocator: runtime.Allocator) -> rawptr {
		c := (^_C_Imp)(user)
		if c.failed {return nil}
		m := c.m.fit(raw_data(X.data), i64(X.rows), i64(X.cols), raw_data(y), raw_data(w) if w != nil else nil, c.m.user)
		if m == nil {c.failed = true}
		return m
	}
	predict :: proc(model: rawptr, X: ^la.Matrix(f64), allocator: runtime.Allocator) -> (la.Matrix(f64), []f64) {
		c := (^_C_Imp)(_c_imp_current)
		K := len(c.classes)
		p := la.matrix_new(f64, X.rows, K, allocator)
		if model == nil || c.failed {
			for &v in p.data {v = 1 / f64(K)}
		} else if c.m.predict(model, raw_data(X.data), i64(X.rows), i64(X.cols), raw_data(c.classes), i64(K), raw_data(p.data), c.m.user) == 0 {
			c.failed = true
			for &v in p.data {v = 1 / f64(K)}
		}
		return p, c.classes
	}
	free_model :: proc(model: rawptr, allocator: runtime.Allocator) {
		c := (^_C_Imp)(_c_imp_current)
		if model != nil && c.m.free_fn != nil {c.m.free_fn(model, c.m.user)}
	}
	return {fit = fit, predict_proba = predict, free = free_model, user = c}
}

// predict_proba and free get no user pointer: the C model of the running
// importance call (one per thread)
@(private, thread_local)
_c_imp_current: rawptr

// An importance model of a random forest with these settings (a
// classification criterion). Free it with
// wotan_ml_finance_importance_model_free.
@(export, link_name = "wotan_ml_finance_rf_importance_model")
wotan_ml_finance_rf_importance_model :: proc "c" (
	params_n_trees, params_max_features, params_min_samples, params_max_depth: i64,
	params_bootstrap, params_oob_score: i32,
	params_criterion: Ml_TreeCriterion,
	params_class_weight: Ml_ClassWeight,
	out: ^^Ml_Finance_Importance_Model,
) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_ml_finance_rf_importance_model"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if params_criterion < .Gini || params_criterion > max(Ml_TreeCriterion) {return _fail_in(.Invalid_Argument, fn, "params_criterion must be a classification criterion (Gini or Entropy)")}
	if params_class_weight < min(Ml_ClassWeight) || params_class_weight > max(Ml_ClassWeight) {return _fail_in(.Invalid_Argument, fn, "params_class_weight is not a valid ml_classweight")}
	out^ = new_clone(Ml_Finance_Importance_Model{kind = .Forest, rf = ml.RFParams{n_trees = int(params_n_trees), max_features = int(params_max_features), min_samples = int(params_min_samples), max_depth = int(params_max_depth), bootstrap = params_bootstrap != 0, oob_score = params_oob_score != 0, criterion = ml.TreeCriterion(params_criterion), class_weight = ml.ClassWeight(params_class_weight)}})
	return .Ok
}

// An importance model of a decision tree with these settings (a
// classification criterion). Free it with
// wotan_ml_finance_importance_model_free.
@(export, link_name = "wotan_ml_finance_dt_importance_model")
wotan_ml_finance_dt_importance_model :: proc "c" (
	params_max_depth, params_min_samples, params_max_features: i64,
	params_criterion: Ml_TreeCriterion,
	params_class_weight: Ml_ClassWeight,
	out: ^^Ml_Finance_Importance_Model,
) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_ml_finance_dt_importance_model"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if params_criterion < .Gini || params_criterion > max(Ml_TreeCriterion) {return _fail_in(.Invalid_Argument, fn, "params_criterion must be a classification criterion (Gini or Entropy)")}
	if params_class_weight < min(Ml_ClassWeight) || params_class_weight > max(Ml_ClassWeight) {return _fail_in(.Invalid_Argument, fn, "params_class_weight is not a valid ml_classweight")}
	out^ = new_clone(Ml_Finance_Importance_Model{kind = .Tree, tree = ml.TreeParams{max_depth = int(params_max_depth), min_samples = int(params_min_samples), max_features = int(params_max_features), criterion = ml.TreeCriterion(params_criterion), class_weight = ml.ClassWeight(params_class_weight)}})
	return .Ok
}

// An importance model of your own classifier: fit and predict_proba are
// required, free_fn may be NULL; user is passed to each. Free it with
// wotan_ml_finance_importance_model_free.
@(export, link_name = "wotan_ml_finance_importance_model_new")
wotan_ml_finance_importance_model_new :: proc "c" (fit: Ml_Finance_Importance_Fit, predict_proba: Ml_Finance_Importance_Predict_Proba, free_fn: Ml_Finance_Importance_Free, user: rawptr, out: ^^Ml_Finance_Importance_Model) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_ml_finance_importance_model_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if fit == nil || predict_proba == nil {return _fail_in(.Invalid_Argument, fn, "fit or predict_proba is NULL")}
	out^ = new_clone(Ml_Finance_Importance_Model{kind = .Callbacks, fit = fit, predict = predict_proba, free_fn = free_fn, user = user})
	return .Ok
}

// Frees an importance model (NULL is ignored)
@(export, link_name = "wotan_ml_finance_importance_model_free")
wotan_ml_finance_importance_model_free :: proc "c" (m: ^Ml_Finance_Importance_Model) {
	if m == nil {return}
	context = _context()
	free(m)
}

// The inputs of MDA and SFI: the matrix, labels, weights, splitter and
// model, checked; for the library's models every training fold is checked
// as their fit would be
@(private)
_imp_inputs :: proc(
	fn: string,
	model: ^Ml_Finance_Importance_Model,
	X: [^]f64, X_rows, X_cols: i64,
	y: [^]f64, y_len: i64,
	cv: ^Ml_CV_Splitter,
	sample_weight: [^]f64, sample_weight_len: i64,
	scoring: Ml_Finance_ImportanceScoring,
) -> (Xm: la.Matrix(f64), yv, wv: []f64, split: ml.CVSplitter, status: Status) {
	status = .Invalid_Argument
	if model == nil {_fail_in(.Invalid_Argument, fn, "model is NULL"); return}
	ok1, ok2, ok3: bool
	Xm, ok1 = _matrix(X, X_rows, X_cols)
	yv, ok2 = _slice(y, y_len)
	wv, ok3 = _slice(sample_weight, sample_weight_len)
	if !ok1 || !ok2 || !ok3 {_fail_in(.Invalid_Argument, fn, "X, y or sample_weight is NULL or a size is negative"); return}
	if X_rows < 2 || X_cols < 1 || i64(len(yv)) != X_rows {_fail_in(.Invalid_Argument, fn, "needs at least 2 rows and 1 column, and one label per row"); return}
	if _any_nan(yv) {_fail_in(.Invalid_Argument, fn, "labels must not be NaN"); return}
	if _ml_weights_bad(wv, len(yv)) {_fail_in(.Invalid_Argument, fn, "sample weights need one finite value >= 0 per row, not all 0"); return}
	if scoring < min(Ml_Finance_ImportanceScoring) || scoring > max(Ml_Finance_ImportanceScoring) {_fail_in(.Invalid_Argument, fn, "scoring is not a valid ml_finance_importancescoring"); return}
	msg: string
	split, msg = _cv_in(cv, int(X_rows), yv)
	if msg != "" {_fail_in(.Invalid_Argument, fn, msg); return}
	folds := ml.cv_make_folds(split, int(X_rows), yv, context.temp_allocator)
	for f in folds {
		if len(f.train) == 0 || len(f.test) == 0 {_fail_in(.Invalid_Argument, fn, "a split has no training or no test samples (purging and embargo removed them)"); return}
		if model.kind != .Callbacks && len(wv) > 0 {
			s := 0.0
			for i in f.train {s += wv[i]}
			if !(s > 0) {_fail_in(.Invalid_Argument, fn, "the sample weights of a training split are all 0"); return}
		}
	}
	status = .Ok
	return
}

@(private)
_imp_library_model :: proc(model: ^Ml_Finance_Importance_Model, cimp: ^_C_Imp) -> mlf.ImportanceModel {
	switch model.kind {
	case .Forest:
		return mlf.rf_importance_model(&model.rf)
	case .Tree:
		return mlf.dt_importance_model(&model.tree)
	case .Callbacks:
		return _c_imp_model(cimp)
	}
	return {}
}

// The sorted distinct labels
@(private)
_imp_classes :: proc(y: []f64) -> []f64 {
	c := make([dynamic]f64, context.temp_allocator)
	for v in y {
		found := false
		for u in c {if u == v {found = true; break}}
		if !found {append(&c, v)}
	}
	for i in 1 ..< len(c) {
		for j := i; j > 0 && c[j - 1] > c[j]; j -= 1 {c[j - 1], c[j] = c[j], c[j - 1]}
	}
	return c[:]
}

// Mean decrease accuracy (López de Prado): for each split of cv, the model is
// fitted on the training rows and scored on the test rows (negative log loss
// or accuracy), then again with each feature (or each group of features:
// groups of column indices, NULL for none) permuted. The result holds the
// mean relative drop and its standard error per feature or group;
// out_oos_score gets the mean unpermuted score. seed 0 draws the
// permutations from the generator of wotan_set_seed, else from its own
// sequence. A callback that fails gives WOTAN_STATUS_FAILED.
@(export, link_name = "wotan_ml_finance_mda_importance")
wotan_ml_finance_mda_importance :: proc "c" (
	model: ^Ml_Finance_Importance_Model,
	X: [^]f64, X_rows, X_cols: i64,
	y: [^]f64, y_len: i64,
	cv: ^Ml_CV_Splitter,
	sample_weight: [^]f64, sample_weight_len: i64,
	scoring: Ml_Finance_ImportanceScoring,
	groups: [^][^]i64, groups_lens: [^]i64, groups_count: i64,
	seed: u64,
	out_result: ^^Ml_Finance_ImportanceResult,
	out_oos_score: ^f64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_mda_importance"
	if out_result == nil || out_oos_score == nil {return _fail_in(.Invalid_Argument, fn, "out_result or out_oos_score is NULL")}
	out_result^ = nil
	Xm, yv, wv, split, st := _imp_inputs(fn, model, X, X_rows, X_cols, y, y_len, cv, sample_weight, sample_weight_len, scoring)
	if st != .Ok {return st}
	gs, gok := _int_slices(groups, groups_lens, groups_count)
	if !gok || _groups_bad(gs, X_cols) {return _fail_in(.Invalid_Argument, fn, "groups must hold column indices of X")}
	if groups_count == 0 {gs = nil}
	cimp := _C_Imp{m = model, classes = _imp_classes(yv)}
	prev := _c_imp_current
	_c_imp_current = &cimp
	defer _c_imp_current = prev
	r, oos := mlf.mda_importance(_imp_library_model(model, &cimp), &Xm, yv, split, wv if len(wv) > 0 else nil, mlf.ImportanceScoring(scoring), gs, seed)
	if cimp.failed {
		mlf.importance_result_free(&r)
		return _fail_in(.Failed, fn, "a callback of the model failed")
	}
	out_result^ = new_clone(Ml_Finance_ImportanceResult{r})
	out_oos_score^ = oos
	return .Ok
}

// Single feature importance: for each feature, the model fitted on that
// feature alone and scored out of sample over the splits of cv; the result
// holds the mean score and its standard error per feature. A callback that
// fails gives WOTAN_STATUS_FAILED.
@(export, link_name = "wotan_ml_finance_sfi_importance")
wotan_ml_finance_sfi_importance :: proc "c" (
	model: ^Ml_Finance_Importance_Model,
	X: [^]f64, X_rows, X_cols: i64,
	y: [^]f64, y_len: i64,
	cv: ^Ml_CV_Splitter,
	sample_weight: [^]f64, sample_weight_len: i64,
	scoring: Ml_Finance_ImportanceScoring,
	out_result: ^^Ml_Finance_ImportanceResult,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_sfi_importance"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	Xm, yv, wv, split, st := _imp_inputs(fn, model, X, X_rows, X_cols, y, y_len, cv, sample_weight, sample_weight_len, scoring)
	if st != .Ok {return st}
	cimp := _C_Imp{m = model, classes = _imp_classes(yv)}
	prev := _c_imp_current
	_c_imp_current = &cimp
	defer _c_imp_current = prev
	r := mlf.sfi_importance(_imp_library_model(model, &cimp), &Xm, yv, split, wv if len(wv) > 0 else nil, mlf.ImportanceScoring(scoring))
	if cimp.failed {
		mlf.importance_result_free(&r)
		return _fail_in(.Failed, fn, "a callback of the model failed")
	}
	out_result^ = new_clone(Ml_Finance_ImportanceResult{r})
	return .Ok
}

// Mean decrease impurity of a fitted random forest: each feature's (or
// group's) impurity decrease per tree, averaged over the trees and scaled to
// sum to 1, with standard errors. n_features: the forest's training columns.
@(export, link_name = "wotan_ml_finance_mdi_importance")
wotan_ml_finance_mdi_importance :: proc "c" (
	forest: ^Ml_RandomForest,
	n_features: i64,
	groups: [^][^]i64, groups_lens: [^]i64, groups_count: i64,
	out_result: ^^Ml_Finance_ImportanceResult,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_mdi_importance"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if forest == nil {return _fail_in(.Invalid_Argument, fn, "forest is NULL")}
	if n_features < 1 || !_fits(i64(max(len(forest.value.trees), 1)), n_features) {return _fail_in(.Invalid_Argument, fn, "n_features must be at least 1 (trees * n_features at most 2^28)")}
	gs, gok := _int_slices(groups, groups_lens, groups_count)
	if !gok || _groups_bad(gs, n_features) {return _fail_in(.Invalid_Argument, fn, "groups must hold feature indices below n_features")}
	if len(forest.value.trees) == 0 {return _fail_in(.Invalid_Argument, fn, "the forest has no trees")}
	out_result^ = new_clone(Ml_Finance_ImportanceResult{mlf.mdi_importance(&forest.value, int(n_features), gs if groups_count > 0 else nil)})
	return .Ok
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

// The numbers of an orchestrator decision; the per-asset arrays go to the
// caller's buffers
Ml_Finance_Orchestrator_Decision :: struct {
	action:        Ml_Finance_RegimeAction,
	regime:        i64,
	vol_forecast:  f64,
	vol_lower:     f64,
	vol_upper:     f64,
	vrp_signal:    f64,
	position_mult: f64,
	exposure:      f64, // sum of the target weights (the rest is cash)
}

// One day of the orchestrator: the regime (with its annualised mean and
// volatility) picks an action, the volatility forecast and its interval set
// the confidence, the VRP signal and confidence scale the exposure (capped at
// max_gross), and the HRP weights of the equities (all but the last asset, a
// bond) fill the equity share. The state records the targets, trades,
// Avellaneda-Stoikov quotes and the day. out_target_weights, out_trades,
// out_bid_quotes and out_ask_quotes (n_assets values each, out_len =
// n_assets) may each be NULL.
@(export, link_name = "wotan_ml_finance_orchestrator_step")
wotan_ml_finance_orchestrator_step :: proc "c" (
	state: ^Ml_Finance_OrchestratorState,
	regime: i64,
	regime_mean, regime_vol, vol_forecast, vol_lower, vol_upper, vrp_signal: f64,
	hrp_weights: [^]f64, hrp_weights_len: i64,
	prices: [^]f64, prices_len: i64,
	total_capital: f64,
	as_params_sigma, as_params_gamma, as_params_k, as_params_T: f64,
	max_gross: f64,
	out_decision: ^Ml_Finance_Orchestrator_Decision,
	out_target_weights, out_trades, out_bid_quotes, out_ask_quotes: [^]f64,
	out_len: i64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_finance_orchestrator_step"
	if state == nil || out_decision == nil {return _fail_in(.Invalid_Argument, fn, "state or out_decision is NULL")}
	n := state.value.n_assets
	w, ok1 := _slice(hrp_weights, hrp_weights_len)
	p, ok2 := _slice(prices, prices_len)
	if !ok1 || !ok2 {return _fail_in(.Invalid_Argument, fn, "hrp_weights or prices is NULL or its length is negative")}
	if n < 2 || len(w) != n || len(p) != n {return _fail_in(.Invalid_Argument, fn, fmt.tprintf("needs a state of 2 or more assets (the last the bond) and %d weights and prices", n))}
	if regime < i64(min(int)) || regime > i64(max(int)) {return _fail_in(.Invalid_Argument, fn, "regime is out of range")}
	any_out := out_target_weights != nil || out_trades != nil || out_bid_quotes != nil || out_ask_quotes != nil
	if any_out && out_len != i64(n) {return _fail_in(.Invalid_Argument, fn, "out_len must be n_assets")}
	if math.is_nan(max_gross) {return _fail_in(.Invalid_Argument, fn, "max_gross is NaN")}
	d := mlf.orchestrator_step(&state.value, int(regime), regime_mean, regime_vol, vol_forecast, vol_lower, vol_upper, vrp_signal, w, p, total_capital, {sigma = as_params_sigma, gamma = as_params_gamma, k = as_params_k, T = as_params_T}, max_gross)
	defer mlf.decision_free(&d, state.value.allocator)
	out_decision^ = {
		action        = Ml_Finance_RegimeAction(d.action),
		regime        = i64(d.regime),
		vol_forecast  = d.vol_forecast,
		vol_lower     = d.vol_lower,
		vol_upper     = d.vol_upper,
		vrp_signal    = d.vrp_signal,
		position_mult = d.position_mult,
		exposure      = d.exposure,
	}
	for pair in ([][2]rawptr{{out_target_weights, raw_data(d.target_weights)}, {out_trades, raw_data(d.trades)}, {out_bid_quotes, raw_data(d.bid_quotes)}, {out_ask_quotes, raw_data(d.ask_quotes)}}) {
		if pair[0] != nil {runtime.mem_copy(pair[0], pair[1], n * size_of(f64))}
	}
	return .Ok
}

// The regime of every day so far (borrowed, valid until the next step or the
// state's free); out_len gets their number
@(export, link_name = "wotan_ml_finance_orchestratorstate_get_regime_history")
wotan_ml_finance_orchestratorstate_get_regime_history :: proc "c" (h: ^Ml_Finance_OrchestratorState, out_len: ^i64) -> [^]i64 {
	if out_len != nil {out_len^ = 0}
	if h == nil {return nil}
	if out_len != nil {out_len^ = i64(len(h.value.regime_history))}
	return ([^]i64)(raw_data(h.value.regime_history))
}
