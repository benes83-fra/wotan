package capi

// Hand-written parts of ml (wotan/analytics/ML): cross-validation splitters
// and their folds, model selection (the built-in evaluators of one fold,
// cross-validation, grid and random search with evaluators and samplers
// written in C), the train/test split and Fama-MacBeth regressions.

import "base:runtime"
import "core:math"
import la "../wotan/linalg"
import ml "../wotan/analytics/ML"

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
		if ts > N || c.gap > N || N - c.gap - ts * k <= 0 {return cv, "too few samples for n_splits, test_size and gap"}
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


// The folds of a splitter: free them with wotan_ml_cv_fold_set_free
Ml_CV_Fold_Set :: struct {
	folds: []ml.CVFold,
}

// The train/test index sets of every split of cv over n samples (y: the
// labels, needed by Stratified_KFold; NULL otherwise), as
// sklearn's splitter.split(X, y)
@(export, link_name = "wotan_ml_cv_make_folds")
wotan_ml_cv_make_folds :: proc "c" (cv: ^Ml_CV_Splitter, n: i64, y: [^]f64, y_len: i64, out_result: ^^Ml_CV_Fold_Set) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_cv_make_folds"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	ys, ok := _slice(y, y_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "y is NULL with a positive length, or its length is negative")}
	if n < 0 || n > 1 << 28 {return _fail_in(.Invalid_Argument, fn, "n must be in 0 to 2^28")}
	if ys != nil && i64(len(ys)) != n {return _fail_in(.Invalid_Argument, fn, "y needs n values")}
	if cv != nil && cv.kind == .Stratified_KFold && ys == nil {return _fail_in(.Invalid_Argument, fn, "Stratified_KFold needs y")}
	c, msg := _cv_in(cv, int(n), ys)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out_result^ = new_clone(Ml_CV_Fold_Set{ml.cv_make_folds(c, int(n), ys)})
	return .Ok
}

// The number of folds (0 for NULL)
@(export, link_name = "wotan_ml_cv_fold_set_count")
wotan_ml_cv_fold_set_count :: proc "c" (h: ^Ml_CV_Fold_Set) -> i64 {
	return 0 if h == nil else i64(len(h.folds))
}

// The training indices of fold i (NULL for a bad index); borrowed until h
// is freed
@(export, link_name = "wotan_ml_cv_fold_set_get_train")
wotan_ml_cv_fold_set_get_train :: proc "c" (h: ^Ml_CV_Fold_Set, i: i64, out_len: ^i64) -> [^]i64 {
	if out_len != nil {out_len^ = 0}
	if h == nil || i < 0 || i >= i64(len(h.folds)) {return nil}
	if out_len != nil {out_len^ = i64(len(h.folds[i].train))}
	return ([^]i64)(raw_data(h.folds[i].train))
}

// The test indices of fold i (NULL for a bad index); borrowed until h is
// freed
@(export, link_name = "wotan_ml_cv_fold_set_get_test")
wotan_ml_cv_fold_set_get_test :: proc "c" (h: ^Ml_CV_Fold_Set, i: i64, out_len: ^i64) -> [^]i64 {
	if out_len != nil {out_len^ = 0}
	if h == nil || i < 0 || i >= i64(len(h.folds)) {return nil}
	if out_len != nil {out_len^ = i64(len(h.folds[i].test))}
	return ([^]i64)(raw_data(h.folds[i].test))
}

// Frees the folds (NULL is ignored)
@(export, link_name = "wotan_ml_cv_fold_set_free")
wotan_ml_cv_fold_set_free :: proc "c" (h: ^Ml_CV_Fold_Set) {
	if h == nil {return}
	context = runtime.default_context()
	ml.cv_folds_free(h.folds)
	free(h)
}

// ---------------------------------------------------------------------------
// The built-in evaluators
// ---------------------------------------------------------------------------

// the models of the built-in evaluators
@(private = "file")
_Kind :: enum {
	Logistic,
	SVR,
	KNN,
	Random_Forest,
	Ridge,
	Lasso,
	Elastic_Net,
	Linear_SVM,
	Kernel_SVM,
	Gradient_Boosting,
	Decision_Tree,
}

// the library parameters of a C struct of the same fields (f64, i64 as int,
// i32 as bool, enums checked against the library's values), or why not
@(private = "file")
_params_in :: proc(dst: ^$L, src: ^$C) -> string {
	if src == nil {return "params is NULL"}
	lt := runtime.type_info_base(type_info_of(L)).variant.(^runtime.Type_Info_Struct)
	ct := runtime.type_info_base(type_info_of(C)).variant.(^runtime.Type_Info_Struct)
	assert(lt.field_count == ct.field_count)
	for i in 0 ..< int(ct.field_count) {
		assert(lt.names[i] == ct.names[i])
		sp := rawptr(uintptr(src) + ct.offsets[i])
		dp := rawptr(uintptr(dst) + lt.offsets[i])
		ft := runtime.type_info_base(lt.types[i])
		#partial switch e in ft.variant {
		case ^runtime.Type_Info_Float:
			(^f64)(dp)^ = (^f64)(sp)^
		case ^runtime.Type_Info_Integer:
			(^int)(dp)^ = int((^i64)(sp)^)
		case ^runtime.Type_Info_Boolean:
			(^bool)(dp)^ = (^i32)(sp)^ != 0
		case ^runtime.Type_Info_Enum:
			v := (^i32)(sp)^
			found := false
			for ev in e.values {if i64(ev) == i64(v) {found = true}}
			if !found {return "params holds an enum value out of range"}
			switch ft.size {
			case 1:
				(^i8)(dp)^ = i8(v)
			case 2:
				(^i16)(dp)^ = i16(v)
			case 4:
				(^i32)(dp)^ = v
			case:
				(^i64)(dp)^ = i64(v)
			}
		case:
			panic("_params_in: a field type without a C form")
		}
	}
	return ""
}

// the evaluator of a kind
@(private = "file")
_evaluator :: proc(k: _Kind) -> ml.ModelEvaluator {
	switch k {
	case .Logistic:
		return ml.logistic_cv_evaluator
	case .SVR:
		return ml.svr_cv_evaluator
	case .KNN:
		return ml.knn_cv_evaluator
	case .Random_Forest:
		return ml.rf_cv_evaluator
	case .Ridge:
		return ml.ridge_cv_evaluator
	case .Lasso:
		return ml.lasso_cv_evaluator
	case .Elastic_Net:
		return ml.elastic_net_cv_evaluator
	case .Linear_SVM:
		return ml.linear_svm_cv_evaluator
	case .Kernel_SVM:
		return ml.kernel_svm_cv_evaluator
	case .Gradient_Boosting:
		return ml.gb_cv_evaluator
	case .Decision_Tree:
		return ml.dt_cv_evaluator
	}
	return nil
}

// why the model of kind k with library parameters p cannot be fitted on the
// labels y (the training rows of a fold), or ""
@(private = "file")
_fit_bad :: proc(k: _Kind, p: rawptr, y: []f64) -> string {
	if len(y) == 0 {return "a fold has no training rows"}
	over: bool
	switch k {
	case .Logistic: over = _ml_counts_bad((^ml.LogisticParams)(p)^)
	case .SVR: over = _ml_counts_bad((^ml.SVRParams)(p)^)
	case .Linear_SVM: over = _ml_counts_bad((^ml.SVMParams)(p)^)
	case .Kernel_SVM: over = _ml_counts_bad((^ml.KernelSVMParams)(p)^)
	case .Random_Forest: over = _ml_counts_bad((^ml.RFParams)(p)^)
	case .Lasso: over = _ml_counts_bad((^ml.LassoParams)(p)^)
	case .Elastic_Net: over = _ml_counts_bad((^ml.ElasticNetParams)(p)^)
	case .Gradient_Boosting: over = _ml_counts_bad((^ml.GBParams)(p)^)
	case .KNN, .Ridge, .Decision_Tree:
	}
	if over {return "max_iter, n_trees and n_estimators must be at most 2^24"}
	switch k {
	case .Logistic:
		if _ml_logistic_fit_bad(i64(len(y)), y, nil, (^ml.LogisticParams)(p).C) {return "logistic regression needs C > 0 and labels 0 or 1"}
	case .SVR, .Linear_SVM, .Kernel_SVM:
	case .KNN:
		if (^ml.KNNParams)(p).k < 1 || _any_nan(y) {return "k-nearest neighbours need k >= 1 and labels without NaN"}
	case .Random_Forest:
		q := (^ml.RFParams)(p)
		if _ml_tree_fit_bad(i64(len(y)), y, nil, q.criterion == .MSE, q.class_weight != .None) {return "a classification forest needs labels without NaN, class_weight only with Gini or Entropy"}
	case .Decision_Tree:
		q := (^ml.TreeParams)(p)
		if _ml_tree_fit_bad(i64(len(y)), y, nil, q.criterion == .MSE, q.class_weight != .None) {return "a classification tree needs labels without NaN, class_weight only with Gini or Entropy"}
	case .Ridge:
		if !((^ml.RidgeParams)(p).lambda >= 0) {return "ridge needs lambda >= 0"}
	case .Lasso:
		if !((^ml.LassoParams)(p).lambda >= 0) {return "lasso needs lambda >= 0"}
	case .Elastic_Net:
		q := (^ml.ElasticNetParams)(p)
		if !(q.lambda >= 0) || !(q.l1_ratio >= 0 && q.l1_ratio <= 1) {return "elastic net needs lambda >= 0 and 0 <= l1_ratio <= 1"}
	case .Gradient_Boosting:
		q := (^ml.GBParams)(p)
		if _ml_gb_fit_bad(i64(len(y)), y, nil, q.loss == .Log_Loss, i64(q.n_iter_no_change), q.validation_fraction, i64(q.random_state)) {
			return "gradient boosting needs two classes without NaN for Log_Loss (also in the training rows of the early-stopping holdout, with every validation label among them) and room for that holdout"
		}
	}
	return ""
}

// why kind k with parameters p cannot be evaluated on a fold of every split
// in folds, or ""
@(private = "file")
_folds_bad :: proc(k: _Kind, p: rawptr, y: []f64, folds: []ml.CVFold) -> string {
	for f in folds {
		yt := make([]f64, len(f.train), context.temp_allocator)
		for i, j in f.train {yt[j] = y[i]}
		if msg := _fit_bad(k, p, yt); msg != "" {return msg}
	}
	return ""
}

// The library form of indices into n rows (they must all name a row)
@(private = "file")
_rows_in :: proc(p: [^]i64, n: i64, rows: i64) -> ([]int, bool) {
	s, ok := _slice(p, n)
	if !ok {return nil, false}
	for v in s {if v < 0 || v >= rows {return nil, false}}
	return transmute([]int)s, true
}

// one fold of a built-in evaluator
@(private = "file")
_eval_one :: proc(fn: string, k: _Kind, X: [^]f64, rows, cols: i64, y: [^]f64, y_len: i64, train: [^]i64, train_len: i64, val: [^]i64, val_len: i64, p: ^$C, $L: typeid, out: ^f64) -> Status {
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out_score is NULL")}
	m, mok := _matrix(X, rows, cols, true)
	ys, yok := _slice(y, y_len)
	if !mok || !yok {return _fail_in(.Invalid_Argument, fn, "X or y is NULL, or a size is negative")}
	if y_len != rows {return _fail_in(.Invalid_Argument, fn, "y needs one value per row of X")}
	tr, tok := _rows_in(train, train_len, rows)
	va, vok := _rows_in(val, val_len, rows)
	if !tok || !vok {return _fail_in(.Invalid_Argument, fn, "train_idx and val_idx must name rows of X")}
	lp: L
	if msg := _params_in(&lp, p); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	yt := make([]f64, len(tr), context.temp_allocator)
	for i, j in tr {yt[j] = ys[i]}
	if msg := _fit_bad(k, &lp, yt); msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out^ = _evaluator(k)(&m, ys, tr, va, &lp, context.allocator)
	return .Ok
}

// The score of a logistic regression fitted on the rows train_idx of X
// (rows x cols, row-major) and y, on the rows val_idx: accuracy. Labels 0
// or 1, C > 0.
@(export, link_name = "wotan_ml_logistic_cv_evaluator")
wotan_ml_logistic_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_LogisticParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_logistic_cv_evaluator", .Logistic, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.LogisticParams, out_score)
}

// Support vector regression on one fold (as wotan_ml_logistic_cv_evaluator): R².
@(export, link_name = "wotan_ml_svr_cv_evaluator")
wotan_ml_svr_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_SVRParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_svr_cv_evaluator", .SVR, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.SVRParams, out_score)
}

// k-nearest neighbours on one fold: accuracy (k >= 1).
@(export, link_name = "wotan_ml_knn_cv_evaluator")
wotan_ml_knn_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_KNNParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_knn_cv_evaluator", .KNN, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.KNNParams, out_score)
}

// A random forest on one fold: R² for criterion MSE, else accuracy.
@(export, link_name = "wotan_ml_rf_cv_evaluator")
wotan_ml_rf_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_RFParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_rf_cv_evaluator", .Random_Forest, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.RFParams, out_score)
}

// Ridge regression (with an unpenalised intercept) on one fold: R² (lambda >= 0).
@(export, link_name = "wotan_ml_ridge_cv_evaluator")
wotan_ml_ridge_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_RidgeParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_ridge_cv_evaluator", .Ridge, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.RidgeParams, out_score)
}

// The lasso (with an unpenalised intercept) on one fold: R² (lambda >= 0).
@(export, link_name = "wotan_ml_lasso_cv_evaluator")
wotan_ml_lasso_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_LassoParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_lasso_cv_evaluator", .Lasso, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.LassoParams, out_score)
}

// The elastic net (with an unpenalised intercept) on one fold: R² (lambda
// >= 0, 0 <= l1_ratio <= 1).
@(export, link_name = "wotan_ml_elastic_net_cv_evaluator")
wotan_ml_elastic_net_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_ElasticNetParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_elastic_net_cv_evaluator", .Elastic_Net, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.ElasticNetParams, out_score)
}

// A linear SVM (one-vs-rest, any labels) on one fold: accuracy.
@(export, link_name = "wotan_ml_linear_svm_cv_evaluator")
wotan_ml_linear_svm_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_SVMParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_linear_svm_cv_evaluator", .Linear_SVM, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.SVMParams, out_score)
}

// A kernel SVM (one-vs-rest, any labels) on one fold: accuracy.
@(export, link_name = "wotan_ml_kernel_svm_cv_evaluator")
wotan_ml_kernel_svm_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_KernelSVMParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_kernel_svm_cv_evaluator", .Kernel_SVM, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.KernelSVMParams, out_score)
}

// Gradient boosting on one fold: R² for Squared_Error, else accuracy.
@(export, link_name = "wotan_ml_gb_cv_evaluator")
wotan_ml_gb_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_GBParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_gb_cv_evaluator", .Gradient_Boosting, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.GBParams, out_score)
}

// A decision tree on one fold: R² for criterion MSE, else accuracy.
@(export, link_name = "wotan_ml_dt_cv_evaluator")
wotan_ml_dt_cv_evaluator :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, train_idx: [^]i64, train_idx_len: i64, val_idx: [^]i64, val_idx_len: i64, params: ^Ml_TreeParams, out_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _eval_one("wotan_ml_dt_cv_evaluator", .Decision_Tree, X, X_rows, X_cols, y, y_len, train_idx, train_idx_len, val_idx, val_idx_len, params, ml.TreeParams, out_score)
}

// The check of the generated grid_search_<model> wrappers: every candidate
// on the training rows of every fold of their splitter (KFold, shuffled, seed
// 42)
@(private)
_ml_grid_bad :: proc(kind: string, y: []f64, n_splits: i64, grid: []$P) -> bool {
	k: _Kind
	switch kind {
	case "logistic": k = .Logistic
	case "svr": k = .SVR
	case "knn": k = .KNN
	case "random_forest": k = .Random_Forest
	case "ridge": k = .Ridge
	case "lasso": k = .Lasso
	case "elastic_net": k = .Elastic_Net
	case "linear_svm": k = .Linear_SVM
	case "kernel_svm": k = .Kernel_SVM
	case "gradient_boosting": k = .Gradient_Boosting
	case "decision_tree": k = .Decision_Tree
	case: panic("_ml_grid_bad: unknown kind")
	}
	folds := ml.cv_make_folds({kind = .KFold, n_splits = int(n_splits), shuffle = true, random_state = 42}, len(y), y, context.temp_allocator)
	for &p in grid {if _folds_bad(k, &p, y, folds) != "" {return true}}
	return false
}

// ---------------------------------------------------------------------------
// Cross-validation and searches with C evaluators
// ---------------------------------------------------------------------------

// A model evaluator: fit on the rows train (n_train indices) of X (rows x
// cols, row-major) and y, score on the rows val; higher is better. data is
// the user data of cross-validation, or the candidate of a search.
Ml_Evaluator_Fn :: #type proc "c" (X: [^]f64, rows, cols: i64, y: [^]f64, train: [^]i64, n_train: i64, val: [^]i64, n_val: i64, data: rawptr) -> f64

// A sampler of random search: the candidate (the user data the evaluator
// gets) for seed
Ml_Sampler_Fn :: #type proc "c" (seed: u64, data: rawptr) -> rawptr

// A sampler of the random searches of a built-in model: fills out_params
// (the function's parameter struct, zeroed) for seed
Ml_Params_Sampler_Fn :: #type proc "c" (seed: u64, out_params: rawptr, data: rawptr)

@(private = "file", thread_local)
_ev_fn: Ml_Evaluator_Fn
@(private = "file", thread_local)
_sm_fn: Ml_Sampler_Fn
@(private = "file", thread_local)
_sm_data: rawptr

@(private = "file")
_ev_call :: proc(X: ^la.Matrix(f64), y: []f64, train, val: []int, data: rawptr) -> f64 {
	tr := transmute([]i64)train
	va := transmute([]i64)val
	return _ev_fn(raw_data(X.data), i64(X.rows), i64(X.cols), raw_data(y), raw_data(tr), i64(len(tr)), raw_data(va), i64(len(va)), data)
}

// cross-validation: user_data is the C data
@(private = "file")
_ev_direct :: proc(X: ^la.Matrix(f64), y: []f64, train, val: []int, user_data: rawptr, _: runtime.Allocator) -> f64 {
	return _ev_call(X, y, train, val, user_data)
}

// searches: user_data points to the candidate
@(private = "file")
_ev_deref :: proc(X: ^la.Matrix(f64), y: []f64, train, val: []int, user_data: rawptr, _: runtime.Allocator) -> f64 {
	return _ev_call(X, y, train, val, (^rawptr)(user_data)^)
}

@(private = "file")
_sm_tramp :: proc(seed: u64) -> rawptr {
	return _sm_fn(seed, _sm_data)
}

// X, y and the splitter of a cross-validation or search, or a failed status
@(private = "file")
_cv_args :: proc(fn: string, X: [^]f64, rows, cols: i64, y: [^]f64, y_len: i64, n_splits: i64, cv: ^Ml_CV_Splitter, shuffle: bool, random_state: i64) -> (m: la.Matrix(f64), ys: []f64, c: ml.CVSplitter, st: Status) {
	ok, yok: bool
	m, ok = _matrix(X, rows, cols, true)
	ys, yok = _slice(y, y_len)
	if !ok || !yok {return m, ys, c, _fail_in(.Invalid_Argument, fn, "X or y is NULL, or a size is negative")}
	if y_len != rows {return m, ys, c, _fail_in(.Invalid_Argument, fn, "y needs one value per row of X")}
	if cv == nil {
		if n_splits < 2 || n_splits > rows {return m, ys, c, _fail_in(.Invalid_Argument, fn, "needs 2 <= n_splits <= rows")}
		c = {kind = .KFold, n_splits = int(n_splits), shuffle = shuffle, random_state = int(random_state)}
		return m, ys, c, .Ok
	}
	msg: string
	c, msg = _cv_in(cv, int(rows), ys)
	if msg != "" {return m, ys, c, _fail_in(.Invalid_Argument, fn, msg)}
	return m, ys, c, .Ok
}

// The scores of evaluator on every fold of a KFold split into n_splits
// (shuffled with random_state when shuffle is nonzero), as sklearn's
// cross_val_score; data goes to every call
@(export, link_name = "wotan_ml_cross_val_score")
wotan_ml_cross_val_score :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, evaluator: Ml_Evaluator_Fn, data: rawptr, shuffle: i32, random_state: i64, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_cross_val_score"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if evaluator == nil {return _fail_in(.Invalid_Argument, fn, "evaluator is NULL")}
	m, ys, _, st := _cv_args(fn, X, X_rows, X_cols, y, y_len, n_splits, nil, shuffle != 0, random_state)
	if st != .Ok {return st}
	saved := _ev_fn
	_ev_fn = evaluator
	defer _ev_fn = saved
	out_result^ = new_clone(Array_F64{ml.cross_val_score(&m, ys, int(n_splits), _ev_direct, data, shuffle != 0, int(random_state))})
	return .Ok
}

// The scores of evaluator on every fold of the splitter cv
@(export, link_name = "wotan_ml_cross_val_score_cv")
wotan_ml_cross_val_score_cv :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, cv: ^Ml_CV_Splitter, evaluator: Ml_Evaluator_Fn, data: rawptr, out_result: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_cross_val_score_cv"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	if evaluator == nil {return _fail_in(.Invalid_Argument, fn, "evaluator is NULL")}
	if cv == nil {return _fail_in(.Invalid_Argument, fn, "cv is NULL")}
	m, ys, c, st := _cv_args(fn, X, X_rows, X_cols, y, y_len, 0, cv, false, 0)
	if st != .Ok {return st}
	saved := _ev_fn
	_ev_fn = evaluator
	defer _ev_fn = saved
	out_result^ = new_clone(Array_F64{ml.cross_val_score_cv(&m, ys, c, _ev_direct, data)})
	return .Ok
}

@(private = "file")
_grid :: proc(fn: string, X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, cv: ^Ml_CV_Splitter, evaluator: Ml_Evaluator_Fn, candidates: [^]rawptr, n: i64, out_index: ^i64, out_score: ^f64) -> Status {
	if out_index == nil || out_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best_index or out_best_score is NULL")}
	if evaluator == nil {return _fail_in(.Invalid_Argument, fn, "evaluator is NULL")}
	cands, ok := _slice(candidates, n)
	if !ok {return _fail_in(.Invalid_Argument, fn, "candidates is NULL or n is negative")}
	if n > 1 << 20 {return _fail_in(.Invalid_Argument, fn, "n must be at most 2^20")}
	m, ys, c, st := _cv_args(fn, X, X_rows, X_cols, y, y_len, n_splits, cv, true, 42)
	if st != .Ok {return st}
	saved := _ev_fn
	_ev_fn = evaluator
	defer _ev_fn = saved
	// the candidates' positions as the parameters: the best one is the index
	idx := make([]rawptr, len(cands), context.temp_allocator)
	for i in 0 ..< len(cands) {idx[i] = rawptr(uintptr(i + 1))}
	ctx := _Grid_Ctx{cands}
	saved_grid := _grid_cands
	_grid_cands = &ctx
	defer _grid_cands = saved_grid
	best, score := ml.grid_search_cv(&m, ys, c, _ev_grid, idx)
	out_index^ = i64(uintptr(best)) - 1
	out_score^ = score
	return .Ok
}

@(private = "file")
_Grid_Ctx :: struct {
	cands: []rawptr,
}

@(private = "file", thread_local)
_grid_cands: ^_Grid_Ctx

// a search over positions: user_data points to position + 1
@(private = "file")
_ev_grid :: proc(X: ^la.Matrix(f64), y: []f64, train, val: []int, user_data: rawptr, _: runtime.Allocator) -> f64 {
	i := int(uintptr((^rawptr)(user_data)^)) - 1
	return _ev_call(X, y, train, val, _grid_cands.cands[i])
}

// The candidate with the best mean score over a KFold split into n_splits
// (shuffled, seed 42), as ml.grid_search: the evaluator gets candidates[i] as
// its data. out_best_index is its position (-1 without candidates, with
// out_best_score = -DBL_MAX); the first of equal scores wins.
@(export, link_name = "wotan_ml_grid_search")
wotan_ml_grid_search :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, evaluator: Ml_Evaluator_Fn, candidates: [^]rawptr, n: i64, out_best_index: ^i64, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _grid("wotan_ml_grid_search", X, X_rows, X_cols, y, y_len, n_splits, nil, evaluator, candidates, n, out_best_index, out_best_score)
}

// The grid search over the splitter cv
@(export, link_name = "wotan_ml_grid_search_cv")
wotan_ml_grid_search_cv :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, cv: ^Ml_CV_Splitter, evaluator: Ml_Evaluator_Fn, candidates: [^]rawptr, n: i64, out_best_index: ^i64, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if cv == nil {
		_clear_error()
		return _fail_in(.Invalid_Argument, "wotan_ml_grid_search_cv", "cv is NULL")
	}
	return _grid("wotan_ml_grid_search_cv", X, X_rows, X_cols, y, y_len, 0, cv, evaluator, candidates, n, out_best_index, out_best_score)
}

@(private = "file")
_random :: proc(fn: string, X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, cv: ^Ml_CV_Splitter, evaluator: Ml_Evaluator_Fn, n_iter: i64, sampler: Ml_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^rawptr, out_score: ^f64) -> Status {
	if out_best == nil || out_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	if evaluator == nil || sampler == nil {return _fail_in(.Invalid_Argument, fn, "evaluator or sampler is NULL")}
	if n_iter > 1 << 20 {return _fail_in(.Invalid_Argument, fn, "n_iter must be at most 2^20")}
	m, ys, c, st := _cv_args(fn, X, X_rows, X_cols, y, y_len, n_splits, cv, true, 42)
	if st != .Ok {return st}
	saved_ev, saved_sm, saved_data := _ev_fn, _sm_fn, _sm_data
	_ev_fn, _sm_fn, _sm_data = evaluator, sampler, sampler_data
	defer {_ev_fn, _sm_fn, _sm_data = saved_ev, saved_sm, saved_data}
	best, score := ml.random_search_cv(&m, ys, c, _ev_deref, int(n_iter), _sm_tramp, seed)
	out_best^ = best
	out_score^ = score
	return .Ok
}

// Random search as ml.random_search: n_iter candidates sampler(seed + i,
// sampler_data), each scored by its mean over a KFold split into n_splits
// (shuffled, seed 42); out_best is the best candidate (NULL for n_iter <= 0,
// with out_best_score = -DBL_MAX). The evaluator gets the candidate as its
// data.
@(export, link_name = "wotan_ml_random_search")
wotan_ml_random_search :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, evaluator: Ml_Evaluator_Fn, n_iter: i64, sampler: Ml_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^rawptr, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	return _random("wotan_ml_random_search", X, X_rows, X_cols, y, y_len, n_splits, nil, evaluator, n_iter, sampler, sampler_data, seed, out_best, out_best_score)
}

// Random search over the splitter cv
@(export, link_name = "wotan_ml_random_search_cv")
wotan_ml_random_search_cv :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, cv: ^Ml_CV_Splitter, evaluator: Ml_Evaluator_Fn, n_iter: i64, sampler: Ml_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^rawptr, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if cv == nil {return _fail_in(.Invalid_Argument, "wotan_ml_random_search_cv", "cv is NULL")}
	return _random("wotan_ml_random_search_cv", X, X_rows, X_cols, y, y_len, 0, cv, evaluator, n_iter, sampler, sampler_data, seed, out_best, out_best_score)
}

// ---------------------------------------------------------------------------
// Random searches of the built-in models
// ---------------------------------------------------------------------------

// the candidates drawn in C before the search, read back by the library's
// sampler (seed - base)
@(private = "file", thread_local)
_rs_buf: rawptr
@(private = "file", thread_local)
_rs_base: u64

@(private = "file")
_rs_get :: proc($P: typeid, seed: u64) -> P {
	return ([^]P)(_rs_buf)[seed - _rs_base]
}

// draws n_iter candidates of kind k in C, converts and checks each on every
// training fold of the search's splitter; the library candidates, or a
// failed status
@(private = "file")
_rs_draw :: proc(fn: string, k: _Kind, X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits, n_iter: i64, sampler: Ml_Params_Sampler_Fn, data: rawptr, seed: u64, $C, $L: typeid) -> (m: la.Matrix(f64), ys: []f64, cands: []L, st: Status) {
	if sampler == nil {return m, ys, cands, _fail_in(.Invalid_Argument, fn, "sampler is NULL")}
	if n_iter > 1 << 20 {return m, ys, cands, _fail_in(.Invalid_Argument, fn, "n_iter must be at most 2^20")}
	c: ml.CVSplitter
	m, ys, c, st = _cv_args(fn, X, X_rows, X_cols, y, y_len, n_splits, nil, true, 42)
	if st != .Ok {return}
	folds := ml.cv_make_folds(c, int(X_rows), ys, context.temp_allocator)
	cands = make([]L, max(n_iter, 0), context.temp_allocator)
	for i in 0 ..< max(n_iter, 0) {
		cp: C
		sampler(seed + u64(i), &cp, data)
		if msg := _params_in(&cands[i], &cp); msg != "" {return m, ys, cands, _fail_in(.Invalid_Argument, fn, msg)}
		if msg := _folds_bad(k, &cands[i], ys, folds); msg != "" {return m, ys, cands, _fail_in(.Invalid_Argument, fn, msg)}
	}
	return m, ys, cands, .Ok
}

// Random search of a logistic regression (labels 0 or 1, C > 0; accuracy): sampler(seed + i, &params, sampler_data) fills
// n_iter candidates (each checked on every training fold first), each
// scored by its mean over a KFold split into n_splits (shuffled, seed 42), as
// ml.random_search_logistic. out_best gets the best candidate (zero for
// n_iter <= 0, with out_best_score = -DBL_MAX).
@(export, link_name = "wotan_ml_random_search_logistic")
wotan_ml_random_search_logistic :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_LogisticParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_logistic"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Logistic, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_LogisticParams, ml.LogisticParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_logistic(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.LogisticParams {return _rs_get(ml.LogisticParams, s)}, seed)
	out_best^ = _ml_logisticparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of support vector regression (R²), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_svr")
wotan_ml_random_search_svr :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_SVRParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_svr"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .SVR, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_SVRParams, ml.SVRParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_svr(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.SVRParams {return _rs_get(ml.SVRParams, s)}, seed)
	out_best^ = _ml_svrparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of k-nearest neighbours (k >= 1; accuracy), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_knn")
wotan_ml_random_search_knn :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_KNNParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_knn"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .KNN, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_KNNParams, ml.KNNParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_knn(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.KNNParams {return _rs_get(ml.KNNParams, s)}, seed)
	out_best^ = _ml_knnparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of a random forest (R² for criterion MSE, else accuracy), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_random_forest")
wotan_ml_random_search_random_forest :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_RFParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_random_forest"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Random_Forest, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_RFParams, ml.RFParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_random_forest(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.RFParams {return _rs_get(ml.RFParams, s)}, seed)
	out_best^ = _ml_rfparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of ridge regression (lambda >= 0; R²), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_ridge")
wotan_ml_random_search_ridge :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_RidgeParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_ridge"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Ridge, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_RidgeParams, ml.RidgeParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_ridge(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.RidgeParams {return _rs_get(ml.RidgeParams, s)}, seed)
	out_best^ = _ml_ridgeparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of the lasso (lambda >= 0; R²), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_lasso")
wotan_ml_random_search_lasso :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_LassoParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_lasso"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Lasso, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_LassoParams, ml.LassoParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_lasso(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.LassoParams {return _rs_get(ml.LassoParams, s)}, seed)
	out_best^ = _ml_lassoparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of a one-vs-rest linear SVM (accuracy), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_linear_svm")
wotan_ml_random_search_linear_svm :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_SVMParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_linear_svm"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Linear_SVM, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_SVMParams, ml.SVMParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_linear_svm(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.SVMParams {return _rs_get(ml.SVMParams, s)}, seed)
	out_best^ = _ml_svmparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of a one-vs-rest kernel SVM (accuracy), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_kernel_svm")
wotan_ml_random_search_kernel_svm :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_KernelSVMParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_kernel_svm"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Kernel_SVM, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_KernelSVMParams, ml.KernelSVMParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_kernel_svm(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.KernelSVMParams {return _rs_get(ml.KernelSVMParams, s)}, seed)
	out_best^ = _ml_kernelsvmparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of gradient boosting (R² for Squared_Error, else accuracy), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_gradient_boosting")
wotan_ml_random_search_gradient_boosting :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_GBParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_gradient_boosting"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Gradient_Boosting, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_GBParams, ml.GBParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_gradient_boosting(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.GBParams {return _rs_get(ml.GBParams, s)}, seed)
	out_best^ = _ml_gbparams(best)
	out_best_score^ = score
	return .Ok
}

// Random search of a decision tree (R² for criterion MSE, else accuracy), as wotan_ml_random_search_logistic
@(export, link_name = "wotan_ml_random_search_decision_tree")
wotan_ml_random_search_decision_tree :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, n_splits: i64, n_iter: i64, sampler: Ml_Params_Sampler_Fn, sampler_data: rawptr, seed: u64, out_best: ^Ml_TreeParams, out_best_score: ^f64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_random_search_decision_tree"
	if out_best == nil || out_best_score == nil {return _fail_in(.Invalid_Argument, fn, "out_best or out_best_score is NULL")}
	m, ys, cands, st := _rs_draw(fn, .Decision_Tree, X, X_rows, X_cols, y, y_len, n_splits, n_iter, sampler, sampler_data, seed, Ml_TreeParams, ml.TreeParams)
	if st != .Ok {return st}
	saved_buf, saved_base := _rs_buf, _rs_base
	_rs_buf, _rs_base = raw_data(cands), seed
	defer {_rs_buf, _rs_base = saved_buf, saved_base}
	best, score := ml.random_search_decision_tree(&m, ys, int(n_splits), int(n_iter), proc(s: u64) -> ml.TreeParams {return _rs_get(ml.TreeParams, s)}, seed)
	out_best^ = _ml_treeparams(best)
	out_best_score^ = score
	return .Ok
}

// ---------------------------------------------------------------------------
// Train/test split, Fama-MacBeth
// ---------------------------------------------------------------------------

// Splits X (rows x cols) and y into training and test rows, as sklearn's
// train_test_split: ceil(rows * test_size) test rows (0 < test_size < 1,
// leaving rows on both sides), drawn after a shuffle with random_state when
// shuffle is nonzero (else the last rows)
@(export, link_name = "wotan_ml_train_test_split")
wotan_ml_train_test_split :: proc "c" (X: [^]f64, X_rows, X_cols: i64, y: [^]f64, y_len: i64, test_size: f64, shuffle: i32, random_state: i64, out_X_train: ^^Matrix_F64, out_X_test: ^^Matrix_F64, out_y_train: ^^Array_F64, out_y_test: ^^Array_F64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_train_test_split"
	if out_X_train == nil || out_X_test == nil || out_y_train == nil || out_y_test == nil {return _fail_in(.Invalid_Argument, fn, "an output is NULL")}
	out_X_train^, out_X_test^, out_y_train^, out_y_test^ = nil, nil, nil, nil
	m, mok := _matrix(X, X_rows, X_cols, true)
	ys, yok := _slice(y, y_len)
	if !mok || !yok {return _fail_in(.Invalid_Argument, fn, "X or y is NULL, or a size is negative")}
	if y_len != X_rows {return _fail_in(.Invalid_Argument, fn, "y needs one value per row of X")}
	if !(test_size > 0 && test_size < 1) {return _fail_in(.Invalid_Argument, fn, "test_size must be in (0, 1)")}
	n_test := i64(math.ceil(f64(X_rows) * test_size))
	if n_test < 1 || X_rows - n_test < 1 {return _fail_in(.Invalid_Argument, fn, "too few rows for this test_size")}
	s := ml.train_test_split(&m, ys, test_size, shuffle != 0, int(random_state))
	out_X_train^ = new_clone(Matrix_F64{s.X_train})
	out_X_test^ = new_clone(Matrix_F64{s.X_test})
	out_y_train^ = new_clone(Array_F64{s.y_train})
	out_y_test^ = new_clone(Array_F64{s.y_test})
	return .Ok
}

// Fama-MacBeth regressions: one OLS per period of y_t on X_t, the estimate
// the mean of the per-period coefficients with its standard error (sample
// standard deviation over sqrt(T), or Newey-West with nw_lags > 0 lags).
// The periods are stacked: period t has rows[t] rows of X (cols columns,
// row-major) and of y, one after the other. Periods with fewer rows than
// columns, or a rank-deficient design, are skipped.
@(export, link_name = "wotan_ml_fama_macbeth")
wotan_ml_fama_macbeth :: proc "c" (X: [^]f64, X_len: i64, cols: i64, rows: [^]i64, n_periods: i64, y: [^]f64, y_len: i64, nw_lags: i64, out_result: ^^Ml_Fama_MacBeth_Result) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_ml_fama_macbeth"
	if out_result == nil {return _fail_in(.Invalid_Argument, fn, "out_result is NULL")}
	out_result^ = nil
	xs, xok := _slice(X, X_len)
	rs, rok := _slice(rows, n_periods)
	ys, yok := _slice(y, y_len)
	if !xok || !rok || !yok {return _fail_in(.Invalid_Argument, fn, "X, rows or y is NULL, or a length is negative")}
	if n_periods < 1 || cols < 1 {return _fail_in(.Invalid_Argument, fn, "needs at least one period and one column")}
	total: i64
	for r in rs {
		if r < 0 || r > y_len {return _fail_in(.Invalid_Argument, fn, "rows must be >= 0 and add up to the length of y")}
		total += r
	}
	if total != y_len || cols > X_len || total != X_len / cols || X_len % cols != 0 {return _fail_in(.Invalid_Argument, fn, "rows must add up to the length of y, and X needs that many rows of cols values")}
	if nw_lags < 0 || nw_lags > n_periods {return _fail_in(.Invalid_Argument, fn, "nw_lags must be in 0 to n_periods")}
	Xs := make([]la.Matrix(f64), n_periods, context.temp_allocator)
	Ys := make([][]f64, n_periods, context.temp_allocator)
	at: i64
	for r, t in rs {
		Xs[t] = {rows = int(r), cols = int(cols), data = xs[at * cols:(at + r) * cols], allocator = context.temp_allocator}
		Ys[t] = ys[at:at + r]
		at += r
	}
	out_result^ = new_clone(Ml_Fama_MacBeth_Result{ml.fama_macbeth(Xs, Ys, int(nw_lags))})
	return .Ok
}
