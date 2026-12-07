package stats

import "core:math"

// Standard errors and intervals of predictions from fitted models (R's
// predict(se.fit = TRUE) and predict.lm(interval = ), statsmodels'
// get_prediction): glm_prediction and nls_prediction fill a
// Model_Prediction.

Predict_Interval :: enum {
	None,
	Confidence, // for the mean response
	Prediction, // for a new observation: the residual variance σ²/w is added
}

Predict_Options :: struct {
	interval:   Predict_Interval,
	confidence: f64, // level of the intervals (0 = 0.95)
	offset:     []f64, // glm_prediction: offsets of the new observations (nil = none)
	weights:    []f64, // prediction intervals: weights >= 0 of the new observations, variance σ²/w (nil = 1; 0 gives ±Inf)
	cov:        []f64, // parameter covariance to use instead of the fit's (p x p row-major), e.g. a robust one
}

Model_Prediction :: struct {
	fit:            []f64, // the mean response
	se_fit:         []f64, // its standard error (delta method)
	linear:         []f64, // glm_prediction: the linear predictor; nil for nls
	se_linear:      []f64,
	low:            []f64, // the interval; nil with interval None
	high:           []f64,
	df:             f64, // degrees of freedom of the t quantile of the intervals (Inf: normal quantile)
	residual_scale: f64, // σ: √dispersion of a GLM, the residual standard error of nls
}

model_prediction_destroy :: proc(p: ^Model_Prediction, allocator := context.allocator) {
	delete(p.fit, allocator)
	delete(p.se_fit, allocator)
	delete(p.linear, allocator)
	delete(p.se_linear, allocator)
	delete(p.low, allocator)
	delete(p.high, allocator)
	p^ = {}
}

// checks the options shared by the prediction procedures for m new
// observations and p parameters; returns the covariance to use and the
// level
@(private)
_predict_check :: proc(
	options: ^Predict_Options,
	fit_cov: []f64,
	m, p: int,
) -> (
	cov: []f64,
	conf: f64,
	ok: bool,
) {
	cov = options.cov if options.cov != nil else fit_cov
	if len(cov) != p * p {return}
	conf = options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return}
	if options.weights != nil {
		if len(options.weights) != m {return}
		for v in options.weights {if !(v >= 0) || math.is_inf(v) {return}}
	}
	if options.offset != nil && len(options.offset) != m {return}
	return cov, conf, true
}

@(private)
_predict_alloc :: proc(
	pred: ^Model_Prediction,
	m: int,
	interval: Predict_Interval,
	allocator := context.allocator,
) {
	pred.fit = make([]f64, m, allocator)
	pred.se_fit = make([]f64, m, allocator)
	if interval != .None {
		pred.low = make([]f64, m, allocator)
		pred.high = make([]f64, m, allocator)
	}
}

// √(gᵀ V g) for V p x p row-major
@(private)
_quad_se :: proc(cov: []f64, g: []f64) -> f64 {
	p := len(g)
	s: _Sum
	for a in 0 ..< p {
		if g[a] == 0 {continue}
		r := 0.0
		for b in 0 ..< p {if g[b] != 0 {r += cov[a * p + b] * g[b]}}
		_sum_add(&s, g[a] * r)
	}
	v := _sum(s)
	if v < 0 {v = 0}
	return math.sqrt(v)
}
