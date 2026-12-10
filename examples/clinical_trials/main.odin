package main

// End-to-end example: survival analysis of two classic clinical trials,
// on the published patient data.
//
//     odin run examples/clinical_trials -o:speed      (from the repository root)
//
// 1. data        R's colon, pbc and pbcseq tables (Rdatasets)          (data.odin)
// 2. colon       a trial that worked: chemotherapy after colon cancer
//                surgery; curves, log-rank, Cox, RMST, subgroups, power (colon.odin)
// 3. pbc trial   a trial that did not: D-penicillamine in PBC; what
//                "no effect" means, competing risks                    (pbc_trial.odin)
// 4. mayo model  the prognostic model built from the PBC trial, checked
//                on patients outside it; parametric models             (mayo.odin)
// 5. follow-up   the model with the latest laboratory values,
//                (start, stop] rows                                    (follow_up.odin)
// 6. report      charts, HTML tables, Excel                            (report.odin)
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
		"  colon: %d patients; pbc: %d patients (%d in the trial), %d deaths, %d transplants; pbcseq: %d visits of %d patients",
		d.colon.n,
		d.pbc.n,
		d.pbc.n_trial,
		d.pbc.n_deaths,
		d.pbc.n_tx,
		d.visits.n,
		d.visits.patients,
	)

	fmt.println("2. Colon cancer: levamisole and fluorouracil after surgery")
	colon := colon_trial(&d.colon)
	print_colon(&d.colon, &colon)
	free_all(context.temp_allocator)

	fmt.println("3. PBC: D-penicillamine against placebo")
	pt := pbc_trial(&d.pbc)
	print_pbc_trial(&pt)
	free_all(context.temp_allocator)

	fmt.println("4. The Mayo model")
	mayo := mayo_model(&d.pbc)
	print_mayo(&mayo)
	free_all(context.temp_allocator)

	fmt.println("5. Follow-up visits")
	fu := follow_up(&d.visits)
	print_follow_up(&fu)
	free_all(context.temp_allocator)

	fmt.println("6. Report")
	write_charts(&colon, &pt, &mayo)
	write_tables(&d, &colon, &mayo, &fu)
	fmt.printfln(
		"  written to %s: colon_survival.png, colon_subgroups.png, pbc_incidence.png, mayo_bilirubin.png, mayo_validation.png, colon.html, subgroups.html, mayo_model.html, pbc_patients.xlsx",
		OUT_DIR,
	)
	fmt.printfln("done in %.1f s", time.duration_seconds(time.tick_since(run_start)))
}
