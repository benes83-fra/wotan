package main

// Stage 3: which part of the year, and which part of the distribution,
// warms?
//
// - the seasonal Mann-Kendall test on the monthly means: each month
//   compared with the same month of other years, so the seasonal cycle
//   does not mask the trend; Sen's slope for every month, with Holm's
//   correction for the 12 tests
// - quantile regression of the daily values on the year: do hot summer
//   days warm faster than ordinary ones, the coldest winter nights faster
//   than mild ones? One line per quantile, with Hall-Sheather standard
//   errors (R's default for large samples)

import st "../../wotan/stats"
import "core:fmt"

MONTHS :: [12]string {
	"Jan",
	"Feb",
	"Mar",
	"Apr",
	"May",
	"Jun",
	"Jul",
	"Aug",
	"Sep",
	"Oct",
	"Nov",
	"Dec",
}
QUANTILES :: [5]f64{0.05, 0.25, 0.5, 0.75, 0.95}

Month_Trend :: struct {
	sen:    st.Sens_Slope_Result, // °C per year
	p:      f64, // Mann-Kendall
	p_holm: f64,
}

Quantile_Trend :: struct {
	tau:              f64,
	slope, lo, hi:    f64, // °C per year, 95% interval
	at_start, at_end: f64, // the fitted quantile in the first and the last year
}

Seasons :: struct {
	smk:      st.Seasonal_Mann_Kendall_Result,
	months:   [12]Month_Trend,
	summer:   [len(QUANTILES)]Quantile_Trend, // daily maximum, June to August
	winter:   [len(QUANTILES)]Quantile_Trend, // daily minimum, December to February
	n_summer: int,
	n_winter: int,
	first:    int, // years
	last:     int,
}

seasons :: proc(d: ^Data) -> (r: Seasons) {
	r.smk, _ = st.seasonal_mann_kendall(d.monthly, 12)
	years := d.annual.year
	ny := d.annual.n
	p := make([]f64, 12, context.temp_allocator)
	for m in 0 ..< 12 {
		x := make([]f64, ny, context.temp_allocator)
		for j in 0 ..< ny {x[j] = d.monthly[12 * j + m]}
		r.months[m].sen, _ = st.sens_slope(x, years)
		p[m] = r.smk.season[m].p_value
		r.months[m].p = p[m]
	}
	holm, _ := st.p_adjust(p, .Holm, context.temp_allocator)
	for m in 0 ..< 12 {r.months[m].p_holm = holm[m]}

	s := &d.station
	quantiles :: proc(y, yr: []f64, out: []Quantile_Trend) {
		q := QUANTILES
		first, last := yr[0], yr[len(yr) - 1]
		for tau, k in q {
			fit, _ := st.quantreg(y, {yr}, {"year"}, tau, allocator = context.temp_allocator)
			b0, b1 := fit.params[0], fit.params[1]
			out[k] = {tau, b1, fit.ci_low[1], fit.ci_high[1], b0 + b1 * first, b0 + b1 * last}
		}
	}
	sy := make([dynamic]f64, context.temp_allocator)
	sx := make([dynamic]f64, context.temp_allocator)
	wy := make([dynamic]f64, context.temp_allocator)
	wx := make([dynamic]f64, context.temp_allocator)
	for i in 0 ..< s.n {
		switch s.month[i] {
		case 6, 7, 8:
			append(&sy, s.tmax[i])
			append(&sx, f64(s.year[i]))
		case 12, 1, 2:
			append(&wy, s.tmin[i])
			append(&wx, f64(s.year[i]))
		}
	}
	r.n_summer, r.n_winter = len(sy), len(wy)
	r.first, r.last = s.first_year, s.last_year
	quantiles(sy[:], sx[:], r.summer[:])
	quantiles(wy[:], wx[:], r.winter[:])
	return
}

print_seasons :: proc(r: ^Seasons) {
	months := MONTHS
	fmt.printfln(
		"  seasonal Mann-Kendall on %d monthly means: S %.0f, z %.2f, p %.1e; Sen's slope %.2f °C per century",
		r.smk.n,
		r.smk.s,
		r.smk.z,
		r.smk.p_value,
		100 * r.smk.slope,
	)
	fmt.println("  month  °C per century (95% CI)      p (Holm)")
	for m in 0 ..< 12 {
		t := &r.months[m]
		fmt.printfln(
			"  %s    %5.2f (%5.2f to %5.2f)       %.1e",
			months[m],
			100 * t.sen.slope,
			100 * t.sen.ci_low,
			100 * t.sen.ci_high,
			t.p_holm,
		)
	}
	for k in 0 ..< 2 {
		q := r.summer[:] if k == 0 else r.winter[:]
		fmt.printfln(
			"  %s (%d days): quantile, °C per century (95%% CI), fitted %d -> %d",
			"summer daily maximum, Jun-Aug" if k == 0 else "winter daily minimum, Dec-Feb",
			r.n_summer if k == 0 else r.n_winter,
			r.first,
			r.last,
		)
		for t in q {
			fmt.printfln(
				"    %4.2f  %5.2f (%5.2f to %5.2f)   %6.1f -> %6.1f °C",
				t.tau,
				100 * t.slope,
				100 * t.lo,
				100 * t.hi,
				t.at_start,
				t.at_end,
			)
		}
	}
}
