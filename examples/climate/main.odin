package main

// End-to-end example: 133 years of daily weather at Potsdam, and the CO2
// record of Mauna Loa.
//
//     odin run examples/climate -o:speed      (from the repository root)
//
// 1. data       DWD station Potsdam (daily, since 1893), NOAA Mauna Loa CO2 (data.odin)
// 2. warming    the annual mean: trend with autocorrelation, Mann-Kendall,
//               Sen's slope, the change point                           (warming.odin)
// 3. seasons    every month, every quantile of the daily values         (seasons.odin)
// 4. counts     hot days, frost days...: Poisson against negative binomial (counts.odin)
// 5. extremes   the hottest and the wettest day of the year: GEV,
//               non-stationary GEV, return levels                       (extremes.odin)
// 6. CO2        the Keeling curve: STL, accelerating growth, and Potsdam
//               against it                                              (co2.odin)
// 7. report     charts, HTML table, Excel                                (report.odin)
//
// Without a network connection the program stops at step 1: it never makes
// up data.

import "core:fmt"
import vmem "core:mem/virtual"
import "core:os"
import "core:time"

main :: proc() {
	// Everything the run keeps lives in one arena, released at the end
	arena: vmem.Arena
	_ = vmem.arena_init_growing(&arena)
	defer vmem.arena_destroy(&arena)
	context.allocator = vmem.arena_allocator(&arena)
	run_start := time.tick_now()

	fmt.println("1. Data")
	d, ok := load_data()
	if !ok {os.exit(1)}
	fmt.printfln(
		"  Potsdam (%s): %d days, %d-%d, no gaps; Mauna Loa CO2: %d months, %d/%02d to %d/%02d",
		d.station.file,
		d.station.n,
		d.station.first_year,
		d.station.last_year,
		d.co2.n,
		d.co2.year[0],
		d.co2.month[0],
		d.co2.year[d.co2.n - 1],
		d.co2.month[d.co2.n - 1],
	)

	fmt.println("2. Warming: the annual mean temperature")
	wr := warming(&d.annual)
	print_warming(&d.annual, &wr)
	free_all(context.temp_allocator)

	fmt.println("3. Seasons and quantiles")
	se := seasons(&d)
	print_seasons(&se)
	free_all(context.temp_allocator)

	fmt.println("4. Counts of days")
	counts := count_trends(&d.annual)
	print_counts(&counts)
	free_all(context.temp_allocator)

	fmt.println("5. Extremes")
	heat, rain := extremes(&d.annual)
	print_extremes(&heat, &rain)
	free_all(context.temp_allocator)

	fmt.println("6. CO2")
	k := keeling(&d.co2, &d.annual)
	print_keeling(&k)
	free_all(context.temp_allocator)

	fmt.println("7. Report")
	write_charts(&d, &wr, &se, &counts, &heat, &k)
	write_tables(&d, &wr, &heat)
	fmt.printfln(
		"  written to %s: climate_annual.png, climate_months.png, climate_quantiles.png, climate_hot_days.png, climate_return_levels.png, climate_co2.png, trends.html, potsdam_annual.xlsx",
		OUT_DIR,
	)
	fmt.printfln("done in %.1f s", time.duration_seconds(time.tick_since(run_start)))
}
