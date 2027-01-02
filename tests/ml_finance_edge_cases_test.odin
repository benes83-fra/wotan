package tests

import w "../wotan/core"
import fin "../wotan/finance"
import l "../wotan/linalg"
import mlf "../wotan/ml_finance"
import nn "../wotan/nn"
import t "../wotan/tensor"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"

// Edge cases of ml_finance:
// - a holding period or a warmup far beyond the data
// - IPCA of data that does not identify the factors: NaN and converged = false
// - option quotes with a NaN or infinite field
// - hedging payoffs stored as a row, a column or a matrix

ml_finance_edge_cases_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== ml_finance edge cases ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	N :: 60
	px, py: [N]f64
	for i in 0 ..< N {
		px[i] = 100 + 4 * math.sin(f64(i) * 0.7)
		py[i] = 3 + 1.5 * px[i] + math.cos(f64(i) * 1.9)
	}

	// max_holding = max(int) is the last bar, as 0
	{
		target: [N]f64
		for &v in target {v = 0.05}
		events := []int{2, 30, N - 2}
		a := mlf.triple_barrier_labels(px[:], events, target[:], {profit_taking = 1, stop_loss = 1, max_holding = max(int)})
		defer delete(a)
		b := mlf.triple_barrier_labels(px[:], events, target[:], {profit_taking = 1, stop_loss = 1})
		defer delete(b)
		expect(&passed, &total, len(a) == 3 && slice.equal(a, b), "triple barrier: a holding period beyond the data")
	}

	// fewer valid rows than warmup_window: the filter starts at the first row
	{
		df := w.df_from(w.column_from_floats("x", px[:]), w.column_from_floats("y", py[:]))
		defer w.destroy_dataframe(&df)
		cfg := mlf.DEFAULT_KALMAN_PAIRS_CONFIG
		cfg.warmup_window = max(int)
		a := mlf.kalman_pairs_strategy(&df, "x", "y", cfg)
		defer mlf.pairs_trading_result_free(&a)
		cfg.warmup_window = N + 1
		b := mlf.kalman_pairs_strategy(&df, "x", "y", cfg)
		defer mlf.pairs_trading_result_free(&b)
		expect(
			&passed,
			&total,
			len(a.betas) == N && slice.equal(a.betas, b.betas) && slice.equal(a.returns, b.returns),
			"pairs strategy: a warmup beyond the data",
		)
	}

	// IPCA: 4 dates of 10 rows, 3 characteristics
	{
		R, L :: 40, 3
		X := l.matrix_new(f64, R, L)
		defer l.matrix_free(&X)
		y: [R]f64
		times: [R]int
		for i in 0 ..< R {
			for j in 0 ..< L {X.data[i * L + j] = math.sin(f64(i) * (1.3 + 0.9 * f64(j)) + f64(j))}
			times[i] = i / 10
			y[i] = X.data[i * L] * math.cos(f64(times[i])) + 0.1 * math.sin(f64(i) * 5)
		}
		fit_nan :: proc(m: ^mlf.IPCA) -> bool {
			for v in m.gamma.data {if !math.is_nan(v) {return false}}
			for v in m.factors.data {if !math.is_nan(v) {return false}}
			return !m.converged
		}
		good := mlf.ipca_fit(&X, y[:], times[:], {n_factors = 1})
		defer mlf.ipca_free(&good)
		f: [1]f64
		one := l.Matrix(f64){data = X.data[:10 * L], rows = 10, cols = L}
		mlf.ipca_factor_at(&good, &one, y[:10], f[:])
		expect(
			&passed,
			&total,
			good.converged && !fit_nan(&good) && abs(f[0] - good.factors.data[0]) < 1e-3,
			"IPCA: identified factors",
		)

		zero := mlf.ipca_fit(&X, make([]f64, R, context.temp_allocator), times[:], {n_factors = 1})
		defer mlf.ipca_free(&zero)
		for i in 0 ..< R {X.data[i * L + 2] = X.data[i * L]} // collinear characteristics
		coll := mlf.ipca_fit(&X, y[:], times[:], {n_factors = 1})
		defer mlf.ipca_free(&coll)
		y[3] = math.nan_f64()
		nan := mlf.ipca_fit(&X, y[:], times[:], {n_factors = 1})
		defer mlf.ipca_free(&nan)
		pred := mlf.ipca_predict(&zero, &X, times[:])
		defer delete(pred)
		expect(
			&passed,
			&total,
			fit_nan(&zero) && fit_nan(&coll) && fit_nan(&nan) && math.is_nan(pred[0]),
			"IPCA: no returns, collinear characteristics or a NaN give NaN and converged = false",
		)
		for v in 0 ..< 10 * L {X.data[v] = 0}
		mlf.ipca_factor_at(&good, &one, y[:10], f[:])
		expect(&passed, &total, math.is_nan(f[0]), "IPCA: a date without characteristics has no factor")
	}

	// quotes with a NaN or infinite field are ignored
	{
		nan, inf := math.nan_f64(), math.inf_f64(1)
		clean := []fin.VolSurfacePoint{{90, 1, 0.22, 0}, {110, 1, 0.18, 0}, {90, 2, 0.24, 0}, {110, 2, 0.2, 0}}
		dirty := []fin.VolSurfacePoint {
			{100, nan, 0.5, 0},
			clean[0],
			{100, 1, nan, 0},
			clean[1],
			{nan, 2, 0.5, 0},
			clean[2],
			{100, inf, 0.5, 0},
			clean[3],
			{105, inf, 0.5, 0},
		}
		a, b: [mlf.DEEP_HESTON_N_GRID]f64
		ok1 := mlf.deep_heston_grid_from_surface(clean, 100, 0.01, a[:])
		ok2 := mlf.deep_heston_grid_from_surface(dirty, 100, 0.01, b[:])
		ok3 := mlf.deep_heston_grid_from_surface(dirty[:1], 100, 0.01, b[:])
		expect(&passed, &total, ok1 && ok2 && !ok3 && a == b, "volatility grid: quotes with NaN or infinite fields")
	}

	// payoffs of any layout train the same network
	{
		paths_data := l.matrix_new(f64, 1, 4 * 3)
		copy(paths_data.data, px[:12])
		paths := t.tensor_new(paths_data, false)
		defer t.tensor_free(paths)
		paths.shape = {4, 3, 1, 1}
		losses: [3]f64
		weights: [3]f64
		for dims, i in ([3][2]int{{4, 1}, {1, 4}, {2, 2}}) {
			seed_test("hedger")
			h := mlf.deep_hedger_new({state_size = 1, hidden_size = 4, num_layers = 1, risk_measure = .Variance, transaction_cost = 0.01, num_assets = 1})
			defer mlf.deep_hedger_free(h)
			opt := nn.adam_new(0.01, 0.9, 0.999, 1e-8)
			defer nn.adam_free(&opt)
			nn.sequential_add_to_adam(h.network, &opt)
			pay_data := l.matrix_new(f64, dims[0], dims[1])
			copy(pay_data.data, []f64{1, 0, 2, 0.5})
			pay := t.tensor_new(pay_data, false)
			defer t.tensor_free(pay)
			mlf.deep_hedger_train_step(h, paths, pay, &opt)
			losses[i] = mlf.deep_hedger_train_step(h, paths, pay, &opt)
			weights[i] = h.network.layers[0].(nn.LinearLayer).weights.data.data[0]
		}
		expect(
			&passed,
			&total,
			losses[0] > 0 && losses == losses[0] && weights == weights[0],
			"deep hedging: payoffs as a column, a row or a matrix",
		)
	}

	fmt.printf("ml_finance edge cases summary: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}
