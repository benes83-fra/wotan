package main

// End-to-end example: does a 50-statement personality questionnaire measure
// the five traits it was built for? Real answers of 19 719 people.
//
//     odin run examples/personality -o:speed      (from the repository root)
//
// 1. data         openpsychometrics.org's Big Five data, cleaned       (data.odin)
// 2. structure    how many factors: parallel analysis, MAP, the fit
//                 of 1 to 8 factors, what the extra factors are         (structure.odin)
// 3. factors      five factors: loadings, reverse-keyed statements,
//                 factor correlations, split halves, clustering         (factors.odin)
// 4. reliability  alpha and omega per trait, scale scores              (reliability.odin)
// 5. groups       women and men, age                                   (groups.odin)
// 6. report       charts, HTML tables, Excel                           (report.odin)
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
	s, ok := load_survey()
	if !ok {os.exit(1)}
	fmt.printfln(
		"  %d people answered; dropped %d with a skipped statement and %d straight-liners (the same answer to all 50)",
		s.n_raw,
		s.skipped,
		s.liners,
	)
	fmt.printfln(
		"  %d people left; %d ages from 100 up treated as unknown (%d of them look like birth years)",
		s.n,
		s.bad_age,
		s.years,
	)

	fmt.println("2. How many factors?")
	st_ := how_many_factors(&s)
	print_structure(&st_)
	free_all(context.temp_allocator)

	fmt.println("3. Five factors")
	f := five_factors(&s)
	print_factors(&f)
	free_all(context.temp_allocator)

	fmt.println("4. Reliability")
	sc := score_scales(&s, &f)
	print_scales(&sc)
	free_all(context.temp_allocator)

	fmt.println("5. Groups")
	g := compare_groups(&s, &sc)
	print_groups(&g)
	free_all(context.temp_allocator)

	fmt.println("6. Report")
	write_charts(&st_, &f, &g)
	write_tables(&s, &st_, &f, &sc, &g)
	fmt.printfln(
		"  written to %s: scree.png, loadings.png, age.png, gender.png, model_fit.html, statements.html, scales.html, scores.xlsx",
		OUT_DIR,
	)
	fmt.printfln("done in %.1f s", time.duration_seconds(time.tick_since(run_start)))
}
