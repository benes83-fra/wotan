package stats

import w "../core"
import opt "../optimize"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

// Inference on linear functions Lβ of estimated parameters:
//
// - wald_test: the joint Wald test of Lβ = c (R's car::linearHypothesis,
//   statsmodels' wald_test), for any parameters with a covariance;
//   glm_wald_test, nls_wald_test and glm_wald_terms on fitted models.
// - linear_contrasts: each row of Lβ - c with its standard error, test and
//   interval, adjusted for multiplicity (R's multcomp::glht with its
//   single-step adjustment, p.adjust methods, Tukey); glm_contrasts.
// - glm_marginal_means: estimated marginal means over a reference grid
//   (R's emmeans) and glm_pairwise for their pairwise differences.
//
// All use the covariance stored in the fit, so a robust one set by
// glm_set_robust_cov / nls_set_robust_cov carries over.

// ---------------------------------------------------------------------------
// Wald tests

// The Wald test of Lβ = c for parameters params (p) with covariance cov
// (p x p row-major): L is q x p row-major, c has q values (nil = 0). With
// df = 0 the statistic W = (Lβ - c)ᵀ (L V Lᵀ)⁻ (Lβ - c) is chi-squared on
// r = rank(L V Lᵀ) degrees of freedom; with df > 0 it is F = W / r on (r,
// df) degrees of freedom. A rank-deficient L V Lᵀ uses a generalized
// inverse (redundant rows count once). ok is false for sizes that do not
// fit, negative df or a zero L V Lᵀ.
wald_test :: proc(
	params, cov, L: []f64,
	c: []f64 = nil,
	df := 0.0,
) -> (
	res: Test_Result,
	ok: bool,
) {
	p := len(params)
	if p == 0 || len(cov) != p * p || len(L) == 0 || len(L) % p != 0 || !(df >= 0) {return}
	q := len(L) / p
	if c != nil && len(c) != q {return}
	w.TEMP_GUARD()
	ta := context.temp_allocator
	d := make([]f64, q, ta)
	v := make([]f64, q * q, ta)
	_lin_comb(params, cov, L, c, d, v)
	stat, rank := _quad_form_inv(v, d, q)
	if rank == 0 {return}
	r := f64(rank)
	if df == 0 {
		res = {
			statistic = stat,
			df        = r,
			p_value   = chi_squared_sf(Chi_Squared{r}, stat),
		}
	} else {
		F := stat / r
		res = {
			statistic = F,
			df        = r,
			df2       = df,
			p_value   = fisher_f_sf(Fisher_F{r, df}, F),
		}
	}
	return res, true
}

// The Wald test of Lβ = c on a GLM (car::linearHypothesis): F on the
// fit's t degrees of freedom when it uses t statistics (df_resid, or
// clusters - 1 after a Cluster glm_set_robust_cov), else chi-squared.
glm_wald_test :: proc(r: ^Glm_Result, L: []f64, c: []f64 = nil) -> (res: Test_Result, ok: bool) {
	return wald_test(r.params, r.cov, L, c, _glm_wald_df(r) if r.use_t else 0)
}

// The Wald test of Lβ = c on an nls fit: F on df_resid (clusters - 1
// after a Cluster nls_set_robust_cov).
nls_wald_test :: proc(r: ^Nls_Result, L: []f64, c: []f64 = nil) -> (res: Test_Result, ok: bool) {
	return wald_test(r.params, r.cov, L, c, _nls_wald_df(r))
}

// Joint Wald tests that all coefficients of a term are 0, one row per term
// in the order of the columns (statsmodels' wald_test_terms, R's
// car::Anova(type = 3, test.statistic = "Wald") for treatment contrasts):
// the columns "g[T.a]", "g[T.b]" form the term g, "a:b" an interaction
// (glm_drop1's grouping); the intercept is a term of its own. statistic
// is chi-squared, or F with use_t (as glm_wald_test); deviance and aic of
// the rows are NaN.
glm_wald_terms :: proc(
	r: ^Glm_Result,
	allocator := context.allocator,
) -> (
	t: Term_Table,
	ok: bool,
) {
	p := len(r.params)
	if p == 0 || len(r.names) != p {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	term_of := make([]int, p, ta)
	names := make([dynamic]string, 0, p, ta)
	comps_of := make([dynamic][]string, 0, p, ta)
	for nm, j in r.names {
		tn, comps := _term_name(nm)
		if r.intercept && j == 0 {tn, comps = "Intercept", nil}
		k := -1
		for c, i in comps_of {
			if names[i] == tn || (comps != nil && slice.equal(c, comps)) {k = i}
		}
		if k < 0 {
			k = len(names)
			append(&names, tn)
			append(&comps_of, comps)
		}
		term_of[j] = k
	}
	df := _glm_wald_df(r) if r.use_t else 0
	rows := make([]Term_Row, len(names), allocator)
	for nm, k in names {
		m := 0
		for v in term_of {if v == k {m += 1}}
		L := make([]f64, m * p, ta)
		i := 0
		for v, j in term_of {
			if v == k {
				L[i * p + j] = 1
				i += 1
			}
		}
		tr, tok := wald_test(r.params, r.cov, L, nil, df)
		rows[k] = Term_Row {
			term      = strings.clone(nm, allocator),
			df        = tr.df if tok else f64(m),
			deviance  = math.nan_f64(),
			aic       = math.nan_f64(),
			statistic = tr.statistic if tok else math.nan_f64(),
			p_value   = tr.p_value if tok else math.nan_f64(),
		}
	}
	return Term_Table{rows = rows, allocator = allocator}, true
}

// ---------------------------------------------------------------------------
// Contrasts with multiplicity adjustment

// How linear_contrasts adjusts p-values and intervals for testing several
// contrasts at once.
Contrast_Adjust :: enum {
	Single_Step, // exact max-|t| over the joint distribution (multivariate t or normal): multcomp's default
	None,
	Tukey, // studentized range for all pairwise differences of k means (emmeans' pairs default)
	Bonferroni,
	Sidak,
	Holm, // step-down; intervals Bonferroni
	Holm_Sidak, // intervals Sidak
	Hochberg, // intervals Bonferroni
	Hommel, // intervals Bonferroni
	BH, // false discovery rate; intervals unadjusted
	BY,
}

Contrast_Options :: struct {
	adjust:      Contrast_Adjust,
	confidence:  f64, // level of the intervals (0 = 0.95); family-wise for adjusted intervals
	alternative: Alternative, // one-sided intervals are open at one end
	mvt:         Mvn_Options, // Single_Step: lattice rule options (0 = abs_tol 1e-4, max_evaluations 200_000)
}

Contrast_Result :: struct {
	names:     []string, // as given, or "c1", "c2", ...
	estimate:  []f64, // Lβ - c
	std_error: []f64,
	statistic: []f64, // estimate / std_error: t, or z with df = Inf
	p_value:   []f64, // adjusted
	ci_low:    []f64,
	ci_high:   []f64,
	df:        f64, // Inf: normal reference
	critical:  f64, // the quantile of the intervals (estimate ± critical std_error)
	allocator: mem.Allocator,
}

contrast_result_destroy :: proc(r: ^Contrast_Result) {
	a := r.allocator
	for s in r.names {delete(s, a)}
	delete(r.names, a)
	delete(r.estimate, a)
	delete(r.std_error, a)
	delete(r.statistic, a)
	delete(r.p_value, a)
	delete(r.ci_low, a)
	delete(r.ci_high, a)
	r^ = {}
}

// Each row of Lβ - c (L q x p row-major, c nil = 0) for parameters params
// with covariance cov: estimate, standard error √(L V Lᵀ)_ii, statistic,
// p-value and interval, adjusted by options.adjust; df = Inf (or 0) gives
// z statistics, finite df t statistics. Single_Step is multcomp's
// summary/confint of glht: p_i = P(max_j |T_j| >= |t_i|) under the joint
// distribution of the statistics (multivariate t on df with their
// correlation; one-sided: the max or min of T_j), intervals from its
// quantile. Its probabilities come from mvt_probability: quadrature
// (about 1e-13) for one-factor correlations and, with z statistics, up to
// three contrasts; otherwise the lattice rule to options.mvt.abs_tol (1e-4
// by default; multcomp uses 1e-3), also for singular correlations
// (contrasts that are combinations of others, as in multcomp). Each
// probability takes up to options.mvt.max_evaluations points; q of them
// plus about ten for the quantile cost up to a few seconds with t
// statistics. Tukey needs q = k (k - 1) / 2 contrasts (the pairs of k
// means) and a two-sided alternative. ok is false for sizes that do not
// fit or a contrast with variance 0.
linear_contrasts :: proc(
	params, cov, L: []f64,
	c: []f64 = nil,
	df := 0.0,
	names: []string = nil,
	options := Contrast_Options{},
	allocator := context.allocator,
) -> (
	res: Contrast_Result,
	ok: bool,
) {
	p := len(params)
	if p == 0 || len(cov) != p * p || len(L) == 0 || len(L) % p != 0 || !(df >= 0) {return}
	q := len(L) / p
	if (c != nil && len(c) != q) || (names != nil && len(names) != q) {return}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return}
	dfe := df if df > 0 else math.inf_f64(1)
	alt := options.alternative
	k := 0
	if options.adjust == .Tukey {
		if alt != .Two_Sided {return}
		for k = 2; k * (k - 1) / 2 < q; k += 1 {}
		if k * (k - 1) / 2 != q {return}
	}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	d := make([]f64, q, ta)
	v := make([]f64, q * q, ta)
	_lin_comb(params, cov, L, c, d, v)
	for i in 0 ..< q {if !(v[i * q + i] > 0) {return}}

	res.allocator = allocator
	res.df = dfe
	res.names = make([]string, q, allocator)
	for i in 0 ..< q {
		res.names[i] =
			strings.clone(names[i], allocator) if names != nil else fmt.aprintf("c%d", i + 1, allocator = allocator)
	}
	res.estimate = make([]f64, q, allocator)
	res.std_error = make([]f64, q, allocator)
	res.statistic = make([]f64, q, allocator)
	res.p_value = make([]f64, q, allocator)
	res.ci_low = make([]f64, q, allocator)
	res.ci_high = make([]f64, q, allocator)
	raw := make([]f64, q, ta)
	for i in 0 ..< q {
		se := math.sqrt(v[i * q + i])
		res.estimate[i], res.std_error[i] = d[i], se
		t := d[i] / se
		res.statistic[i] = t
		raw[i] = _p_t(t, dfe, alt) if !math.is_inf(dfe) else _p_normal(t, alt)
	}

	// p-values
	sided := 1.0 if alt == .Two_Sided else 0.0 // one more tail for two-sided quantiles
	mf := f64(q)
	switch options.adjust {
	case .None:
		copy(res.p_value, raw)
	case .Single_Step:
		mv := _ss_setup(v, q, dfe, options.mvt) or_return
		for i in 0 ..< q {
			t := res.statistic[i]
			lo, hi: f64
			switch alt {
			case .Two_Sided:
				lo, hi = -abs(t), abs(t)
			case .Less:
				lo, hi = t, math.inf_f64(1)
			case .Greater:
				lo, hi = math.inf_f64(-1), t
			}
			pr := _ss_prob(&mv, lo, hi) or_return
			res.p_value[i] = clamp(1 - pr, 0, 1)
		}
		res.critical = _ss_quantile(&mv, alt, conf)
		if math.is_nan(res.critical) {return}
	case .Tukey:
		sr := Studentized_Range{f64(k), dfe}
		for i in 0 ..< q {res.p_value[i] = studentized_range_sf(sr, abs(res.statistic[i]) * math.SQRT_TWO)}
	case .Bonferroni, .Sidak, .Holm, .Holm_Sidak, .Hochberg, .Hommel, .BH, .BY:
		m := [Contrast_Adjust]P_Adjust {
			.Single_Step = .Bonferroni,
			.None        = .Bonferroni,
			.Tukey       = .Bonferroni,
			.Bonferroni  = .Bonferroni,
			.Sidak       = .Sidak,
			.Holm        = .Holm,
			.Holm_Sidak  = .Holm_Sidak,
			.Hochberg    = .Hochberg,
			.Hommel      = .Hommel,
			.BH          = .BH,
			.BY          = .BY,
		}
		adj := p_adjust(raw, m[options.adjust], ta) or_return
		copy(res.p_value, adj)
	}

	// intervals: the per-interval tail probability a
	if options.adjust != .Single_Step {
		a := (1 - conf) / (1 + sided)
		#partial switch options.adjust {
		case .Bonferroni, .Holm, .Hochberg, .Hommel:
			a /= mf
		case .Sidak, .Holm_Sidak:
			a = -expm1(math.log1p(-(1 - conf)) / mf) / (1 + sided)
		}
		if options.adjust == .Tukey {
			res.critical =
				studentized_range_isf(Studentized_Range{f64(k), dfe}, 1 - conf) / math.SQRT_TWO
		} else {
			res.critical =
				student_t_isf(Student_T{dfe}, a) if !math.is_inf(dfe) else normal_isf(STANDARD_NORMAL, a)
		}
	}
	for i in 0 ..< q {
		e, se := res.estimate[i], res.std_error[i]
		res.ci_low[i] = e - res.critical * se
		res.ci_high[i] = e + res.critical * se
		if alt == .Less {res.ci_low[i] = math.inf_f64(-1)}
		if alt == .Greater {res.ci_high[i] = math.inf_f64(1)}
	}
	return res, true
}

// linear_contrasts on the coefficients of a GLM, z statistics or t on the
// fit's t degrees of freedom (as glm_wald_test).
glm_contrasts :: proc(
	r: ^Glm_Result,
	L: []f64,
	c: []f64 = nil,
	names: []string = nil,
	options := Contrast_Options{},
	allocator := context.allocator,
) -> (
	res: Contrast_Result,
	ok: bool,
) {
	return linear_contrasts(
		r.params,
		r.cov,
		L,
		c,
		_glm_wald_df(r) if r.use_t else 0,
		names,
		options,
		allocator,
	)
}

// ---------------------------------------------------------------------------
// Estimated marginal means

// How the levels of the factors not in the means are weighted.
Marginal_Weights :: enum {
	Equal, // every level alike (emmeans' default)
	Proportional, // by the level's share of the observations (emmeans' "proportional")
}

// A covariate held at a given value instead of its mean (emmeans' at)
Marginal_At :: struct {
	name:  string,
	value: f64,
}

Marginal_Options :: struct {
	weights:         Marginal_Weights,
	at:              []Marginal_At,
	confidence:      f64, // 0 = 0.95
	reference_label: string, // label of a factor's reference level when the fit has no level names ("" = "reference")
}

Marginal_Means :: struct {
	labels:    []string, // one per cell: the levels, joined by ", " (the first factor varies fastest)
	linear:    []f64, // the mean of the linear predictor over the grid (emmeans' emmean on the link scale)
	se_linear: []f64,
	fit:       []f64, // the inverse link of linear (emmeans' type = "response")
	se_fit:    []f64, // delta method
	ci_low:    []f64, // the interval of linear mapped through the inverse link
	ci_high:   []f64,
	df:        f64, // Inf: normal quantiles
	L:         []f64, // the grid row of every cell (cells x p row-major): linear = L β
	allocator: mem.Allocator,
}

marginal_means_destroy :: proc(m: ^Marginal_Means) {
	a := m.allocator
	for s in m.labels {delete(s, a)}
	delete(m.labels, a)
	delete(m.linear, a)
	delete(m.se_linear, a)
	delete(m.fit, a)
	delete(m.se_fit, a)
	delete(m.ci_low, a)
	delete(m.ci_high, a)
	delete(m.L, a)
	m^ = {}
}

// Estimated marginal means of a GLM for every combination of the levels
// of factors (R's emmeans(fit, ~ a) or ~ a * b): the linear predictor
// averaged over a reference grid in which the other factors take every
// level (weighted by options.weights) and every covariate its mean (or
// its value in options.at). The structure comes from the column names:
// "g[T.x]" is level x of factor g, "a:b" the product of its parts, any
// other name a covariate; a factor's levels are those of glm_from_df, else
// the reference (options.reference_label) and the levels with columns. As
// in emmeans each column of a product is evaluated at the grid point, so
// a covariate and its square given as separate columns are both held at
// their means. Covariates appearing only in products need options.at.
// Intervals: linear ± q se_linear through the inverse link, q the t
// quantile with use_t (as glm_wald_test), else normal. ok is false for an
// unknown factor or covariate.
glm_marginal_means :: proc(
	r: ^Glm_Result,
	factors: []string,
	options := Marginal_Options{},
	allocator := context.allocator,
) -> (
	mm: Marginal_Means,
	ok: bool,
) {
	p := len(r.params)
	if p == 0 || len(factors) == 0 || r.data.x == nil {return}
	conf := options.confidence if options.confidence != 0 else 0.95
	if !_valid_confidence(conf) {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	mm.allocator = allocator
	ref := options.reference_label if options.reference_label != "" else "reference"

	// the factors of the model and their levels
	Fac :: struct {
		name:   string,
		levels: [dynamic]string,
		share:  [dynamic]f64, // observed share of each level
	}
	facs := make([dynamic]Fac, 0, ta)
	fac_index :: proc(facs: []Fac, name: string) -> int {
		for f, i in facs {if f.name == name {return i}}
		return -1
	}
	column_mean :: proc(r: ^Glm_Result, j: int) -> f64 {
		s: _Sum
		for v in r.data.x[j * r.n:(j + 1) * r.n] {_sum_add(&s, v)}
		return _sum(s) / f64(r.n)
	}
	for f in r.data.factors {
		fc := Fac {
			name   = f.name,
			levels = make([dynamic]string, 0, ta),
			share  = make([dynamic]f64, 0, ta),
		}
		for l in f.levels {append(&fc.levels, l)}
		append(&facs, fc)
	}
	for nm in r.names {
		for part in strings.split(nm, ":", ta) {
			b := strings.index(part, "[T.")
			if b <= 0 || !strings.has_suffix(part, "]") {continue}
			fname, lvl := part[:b], part[b + 3:len(part) - 1]
			i := fac_index(facs[:], fname)
			if i < 0 {
				append(
					&facs,
					Fac {
						name = fname,
						levels = make([dynamic]string, 0, ta),
						share = make([dynamic]f64, 0, ta),
					},
				)
				i = len(facs) - 1
				append(&facs[i].levels, ref)
			}
			if !slice.contains(facs[i].levels[:], lvl) {append(&facs[i].levels, lvl)}
		}
	}
	for &f in facs {
		resize(&f.share, len(f.levels))
		rest := 1.0
		for l, li in f.levels {
			if li == 0 {continue}
			col := fmt.tprintf("%s[T.%s]", f.name, l)
			j := -1
			for nm, jj in r.names {if nm == col {j = jj}}
			if j < 0 {
				f.share[li] = math.nan_f64()
				continue
			}
			f.share[li] = column_mean(r, j)
			rest -= f.share[li]
		}
		f.share[0] = rest
	}
	focal := make([]int, len(factors), ta)
	for name, i in factors {
		focal[i] = fac_index(facs[:], name)
		if focal[i] < 0 {return}
	}

	// cells: the first factor varies fastest
	ncell := 1
	for fi in focal {ncell *= len(facs[fi].levels)}
	cell_level := make([]int, ncell * len(focal), ta)
	for cidx in 0 ..< ncell {
		rem := cidx
		for fi, k in focal {
			nl := len(facs[fi].levels)
			cell_level[cidx * len(focal) + k] = rem % nl
			rem /= nl
		}
	}

	// the grid value of one part of a column name in a cell
	mm.L = make([]f64, ncell * p, allocator)
	for nm, j in r.names {
		if r.intercept && j == 0 {
			for cidx in 0 ..< ncell {mm.L[cidx * p] = 1}
			continue
		}
		for cidx in 0 ..< ncell {
			val := 1.0
			for part in strings.split(nm, ":", ta) {
				b := strings.index(part, "[T.")
				if b > 0 && strings.has_suffix(part, "]") {
					fname, lvl := part[:b], part[b + 3:len(part) - 1]
					fi := fac_index(facs[:], fname)
					li := -1
					for l, ii in facs[fi].levels {if l == lvl {li = ii}}
					k := -1
					for f, kk in focal {if f == fi {k = kk}}
					if k >= 0 {
						val *= 1 if cell_level[cidx * len(focal) + k] == li else 0
					} else if options.weights == .Equal {
						val *= 1 / f64(len(facs[fi].levels))
					} else {
						s := facs[fi].share[li]
						if math.is_nan(s) {
							marginal_means_destroy(&mm)
							return {}, false
						}
						val *= s
					}
				} else {
					x := math.nan_f64()
					for a in options.at {if a.name == part {x = a.value}}
					if math.is_nan(x) {
						for nm2, jj in r.names {if nm2 == part {x = column_mean(r, jj)}}
					}
					if math.is_nan(x) {
						marginal_means_destroy(&mm)
						return {}, false
					}
					val *= x
				}
			}
			mm.L[cidx * p + j] = val
		}
	}

	// the means
	mm.df = _glm_wald_df(r) if r.use_t else math.inf_f64(1)
	q :=
		student_t_isf(Student_T{mm.df}, (1 - conf) / 2) if !math.is_inf(mm.df) else normal_isf(STANDARD_NORMAL, (1 - conf) / 2)
	mm.labels = make([]string, ncell, allocator)
	mm.linear = make([]f64, ncell, allocator)
	mm.se_linear = make([]f64, ncell, allocator)
	mm.fit = make([]f64, ncell, allocator)
	mm.se_fit = make([]f64, ncell, allocator)
	mm.ci_low = make([]f64, ncell, allocator)
	mm.ci_high = make([]f64, ncell, allocator)
	for cidx in 0 ..< ncell {
		parts := make([]string, len(focal), ta)
		for fi, k in focal {parts[k] = facs[fi].levels[cell_level[cidx * len(focal) + k]]}
		mm.labels[cidx] = strings.join(parts, ", ", allocator)
		g := mm.L[cidx * p:(cidx + 1) * p]
		eta := 0.0
		for v, j in g {eta += v * r.params[j]}
		se := _quad_se(r.cov, g)
		mu, _, dmu := _linkinv(r.link, eta)
		mm.linear[cidx], mm.se_linear[cidx] = eta, se
		mm.fit[cidx], mm.se_fit[cidx] = mu, abs(dmu) * se
		mm.ci_low[cidx], mm.ci_high[cidx] = _link_interval(r.link, eta - q * se, eta + q * se)
	}
	return mm, true
}

// All pairwise differences of marginal means on the linear-predictor
// scale (emmeans' pairs): "a - b" for every pair a before b, with the
// adjustment of options (Tukey is emmeans' default, Single_Step
// multcomp's). For log and logit links exp(estimate) and exp of the
// interval are ratios and odds ratios of the means.
glm_pairwise :: proc(
	r: ^Glm_Result,
	mm: ^Marginal_Means,
	options := Contrast_Options{},
	allocator := context.allocator,
) -> (
	res: Contrast_Result,
	ok: bool,
) {
	p := len(r.params)
	k := len(mm.labels)
	if k < 2 || len(mm.L) != k * p {return}
	w.TEMP_GUARD(ignore = _is_temp(allocator))
	ta := context.temp_allocator
	q := k * (k - 1) / 2
	L := make([]f64, q * p, ta)
	names := make([]string, q, ta)
	i := 0
	for a in 0 ..< k {
		for b in a + 1 ..< k {
			for j in 0 ..< p {L[i * p + j] = mm.L[a * p + j] - mm.L[b * p + j]}
			names[i] = fmt.tprintf("%s - %s", mm.labels[a], mm.labels[b])
			i += 1
		}
	}
	return glm_contrasts(r, L, nil, names, options, allocator)
}

// ---------------------------------------------------------------------------
// internals

// d = L β - c and v = L V Lᵀ (q x q)
@(private = "file")
_lin_comb :: proc(params, cov, L, c, d, v: []f64) {
	p := len(params)
	q := len(d)
	lv := make([]f64, q * p, context.temp_allocator)
	for i in 0 ..< q {
		li := L[i * p:(i + 1) * p]
		s: _Sum
		for j in 0 ..< p {
			if li[j] != 0 {_sum_add(&s, li[j] * params[j])}
		}
		d[i] = _sum(s) - (c[i] if c != nil else 0)
		for b in 0 ..< p {
			acc := 0.0
			for a in 0 ..< p {if li[a] != 0 {acc += li[a] * cov[a * p + b]}}
			lv[i * p + b] = acc
		}
	}
	for i in 0 ..< q {
		for k in 0 ..< q {
			acc := 0.0
			for b in 0 ..< p {if L[k * p + b] != 0 {acc += lv[i * p + b] * L[k * p + b]}}
			v[i * q + k] = acc
		}
	}
	// exact symmetry
	for i in 0 ..< q {
		for k in i + 1 ..< q {
			m := 0.5 * (v[i * q + k] + v[k * q + i])
			v[i * q + k], v[k * q + i] = m, m
		}
	}
}

// the joint distribution of the statistics for the single-step
// adjustment: their correlation (mvt_probability merges correlations of ±1
// and handles singular ones)
@(private = "file")
_Single_Step :: struct {
	corr:    []f64, // q x q
	q:       int,
	df:      f64,
	options: Mvn_Options,
	lo, hi:  []f64, // scratch bounds
	alt:     Alternative,
	conf:    f64,
}

@(private = "file")
_ss_setup :: proc(v: []f64, q: int, df: f64, opts: Mvn_Options) -> (s: _Single_Step, ok: bool) {
	ta := context.temp_allocator
	s.q = q
	s.df = df
	s.options = opts
	if s.options.abs_tol == 0 {s.options.abs_tol = 1e-4}
	if s.options.max_evaluations == 0 {s.options.max_evaluations = 200_000}
	s.corr = make([]f64, q * q, ta)
	for a in 0 ..< q {
		for b in 0 ..< q {
			s.corr[a * q + b] =
				1 if a == b else v[a * q + b] / math.sqrt(v[a * q + a] * v[b * q + b])
		}
	}
	s.lo = make([]f64, q, ta)
	s.hi = make([]f64, q, ta)
	return s, true
}

// P(lo <= T_j <= hi for every contrast j)
@(private = "file")
_ss_prob :: proc(s: ^_Single_Step, lo, hi: f64) -> (prob: f64, ok: bool) {
	for k in 0 ..< s.q {s.lo[k], s.hi[k] = lo, hi}
	r := mvt_probability(s.lo, s.hi, nil, s.corr, s.df, s.options) or_return
	return r.probability, true
}

// the quantile c of the simultaneous intervals: P(|T_j| <= c) = conf
// (two-sided) or P(T_j <= c) = conf for every j
@(private = "file")
_ss_quantile :: proc(s: ^_Single_Step, alt: Alternative, conf: f64) -> f64 {
	s.alt, s.conf = alt, conf
	gap :: proc(c: f64, data: rawptr) -> f64 {
		s := (^_Single_Step)(data)
		lo, hi := -c, c
		if s.alt == .Less {hi = math.inf_f64(1)}
		if s.alt == .Greater {lo = math.inf_f64(-1)}
		// Less: intervals (-Inf, est + c se] hold when every T_j >= -c
		pr, ok := _ss_prob(s, lo, hi)
		if !ok {return math.nan_f64()}
		return pr - s.conf
	}
	// the quantile lies between the unadjusted one and Bonferroni's; widen
	// only if the lattice rule's noise puts a sign wrong. Illinois steps to
	// 1e-6: the error of the probabilities limits the quantile anyway
	tail := (1 - conf) / (2 if alt == .Two_Sided else 1)
	quant :: proc(df, a: f64) -> f64 {
		return(
			student_t_isf(Student_T{df}, a) if !math.is_inf(df) else normal_isf(STANDARD_NORMAL, a) \
		)
	}
	a, b := quant(s.df, tail), quant(s.df, tail / f64(s.q))
	// beyond the f64 range with few degrees of freedom (below about 0.008 at 95%)
	if math.is_inf(a) {return a}
	b = min(max(b, a + 1e-3), max(f64))
	fa, fb := gap(a, s), gap(b, s)
	for fa > 0 && a > 1e-3 {
		b, fb = a, fa
		a *= 0.5
		fa = gap(a, s)
	}
	for fb < 0 && b < 1e3 {
		a, fa = b, fb
		b *= 2
		fb = gap(b, s)
	}
	if math.is_nan(fa) || math.is_nan(fb) || fa > 0 || fb < 0 {return math.nan_f64()}
	if fa == 0 {return a}
	if fb == 0 {return b}
	r, _ := opt.find_root_from(gap, a, b, fa, fb, s, 1e-6)
	return r
}
