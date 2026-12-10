package main

// Stage 1: the data. Three tables of R's survival package, as published by
// the Rdatasets project, downloaded on every run and never replaced by
// made-up data:
//
// - colon: the adjuvant chemotherapy trial of Moertel et al. (1990). 929
//   patients operated on for stage C colon cancer were randomised to
//   observation, levamisole, or levamisole plus fluorouracil (5-FU). Two
//   rows per patient: time to recurrence and time to death.
// - pbc: the Mayo Clinic trial of D-penicillamine in primary biliary
//   cholangitis (1974-1984), 312 randomised patients, plus 106 patients who
//   met the criteria but did not take part (followed for survival only).
// - pbcseq: the follow-up visits of the 312 trial patients, with the
//   laboratory values measured at each visit.
//
// All times are converted from days to years.

import w "../../wotan/core"
import im "../../wotan/importer"
import net "../../wotan/net"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"

RDATASETS :: "https://vincentarelbundock.github.io/Rdatasets/csv/survival/"
DAYS_PER_YEAR :: 365.25

ARMS :: [3]string{"Observation", "Levamisole", "Lev + 5-FU"}

// one row per patient of the colon trial
Colon :: struct {
	n:           int,
	arm:         []int, // 0 observation, 1 levamisole, 2 levamisole + 5-FU
	death_years: []f64,
	died:        []bool,
	recur_years: []f64, // time to recurrence (or censoring)
	recurred:    []bool,
	age:         []f64,
	male:        []f64,
	nodes4:      []f64, // more than 4 lymph nodes with cancer
	extent:      []f64, // spread of the tumour: 1 submucosa, 2 muscle, 3 serosa, 4 contiguous structures
	obstruct:    []f64, // tumour obstructed the colon
	differ:      []f64, // differentiation: 1 well, 2 moderate, 3 poor; NaN when unknown
}

// one row per patient of the PBC data
Pbc :: struct {
	n:        int,
	years:    []f64,
	cause:    []int, // 0 censored, 1 death, 2 liver transplant
	trial:    []bool, // randomised (the first 312)
	dpen:     []int, // 1 D-penicillamine, 0 placebo, -1 not in the trial
	age:      []f64,
	female:   []f64,
	edema:    []f64, // 0 none, 0.5 untreated or resolved by diuretics, 1 despite diuretics
	bili:     []f64, // serum bilirubin, mg/dl
	albumin:  []f64, // g/dl
	protime:  []f64, // prothrombin time, seconds; NaN when unknown
	n_trial:  int,
	n_deaths: int,
	n_tx:     int, // transplants
}

// one row per visit of a trial patient
Visits :: struct {
	n:        int,
	id:       []int,
	day:      []f64, // years since entry, of the visit
	futime:   []f64, // years of follow-up of the patient
	died:     []bool, // the patient died at futime
	age:      []f64, // age at entry
	edema:    []f64,
	bili:     []f64,
	albumin:  []f64,
	protime:  []f64,
	patients: int,
}

Data :: struct {
	colon:  Colon,
	pbc:    Pbc,
	visits: Visits,
}

// downloads a table and reads it into a DataFrame
@(private = "file")
fetch :: proc(name: string) -> (df: w.DataFrame, ok: bool) {
	ensure_out_dir()
	url := fmt.tprintf("%s%s.csv", RDATASETS, name)
	path := out_path(fmt.tprintf("%s.csv", name))
	if !net.download_file(url, path) {
		fmt.printfln("could not download %s (no network?)", url)
		return
	}
	bytes, err := os.read_entire_file(path, context.allocator)
	if err != nil {
		fmt.printfln("cannot read %s", path)
		return
	}
	return im.try_csv_load_from_string(string(bytes))
}

@(private = "file")
col :: proc(df: ^w.DataFrame, name: string) -> ^w.Column {
	c := w.column(df, name)
	if c == nil {fmt.printfln("column %s missing", name)}
	return c
}

// the numeric value at row i, NaN for a null
@(private = "file")
num :: proc(c: ^w.Column, i: int) -> f64 {
	v, null := w.column_at_numeric(c, i)
	return math.nan_f64() if null else v
}

load_data :: proc() -> (d: Data, ok: bool) {
	d.colon = load_colon() or_return
	d.pbc = load_pbc() or_return
	d.visits = load_visits() or_return
	return d, true
}

@(private = "file")
load_colon :: proc() -> (c: Colon, ok: bool) {
	df := fetch("colon") or_return
	names := []string {
		"id",
		"rx",
		"sex",
		"age",
		"obstruct",
		"differ",
		"extent",
		"node4",
		"status",
		"time",
		"etype",
	}
	cs := make([]^w.Column, len(names), context.temp_allocator)
	for nm, j in names {
		cs[j] = col(&df, nm)
		if cs[j] == nil {return}
	}
	id, rx, sex, age, obstruct, differ, extent, node4, status, time, etype :=
		cs[0], cs[1], cs[2], cs[3], cs[4], cs[5], cs[6], cs[7], cs[8], cs[9], cs[10]
	rows := id.len
	// patients by id; every patient has a recurrence row (etype 1) and a death row (etype 2)
	max_id := 0
	for i in 0 ..< rows {max_id = max(max_id, int(num(id, i)))}
	slot := make([]int, max_id + 1, context.temp_allocator)
	slice.fill(slot, -1)
	arm_codes := [3]string{"Obs", "Lev", "Lev+5FU"}
	n := 0
	for i in 0 ..< rows {
		k := int(num(id, i))
		if slot[k] < 0 {slot[k] = n; n += 1}
	}
	c.n = n
	c.arm = make([]int, n)
	c.death_years = make([]f64, n)
	c.died = make([]bool, n)
	c.recur_years = make([]f64, n)
	c.recurred = make([]bool, n)
	c.age = make([]f64, n)
	c.male = make([]f64, n)
	c.nodes4 = make([]f64, n)
	c.extent = make([]f64, n)
	c.obstruct = make([]f64, n)
	c.differ = make([]f64, n)
	seen := make([]u8, n, context.temp_allocator) // bit 1 recurrence row, bit 2 death row
	for i in 0 ..< rows {
		p := slot[int(num(id, i))]
		label, _ := w.column_at_string(rx, i)
		arm := -1
		for a, j in arm_codes {if label == a {arm = j}}
		if arm < 0 {
			fmt.printfln("colon: unknown treatment %q", label)
			return
		}
		c.arm[p] = arm
		c.age[p] = num(age, i)
		c.male[p] = num(sex, i)
		c.nodes4[p] = num(node4, i)
		c.extent[p] = num(extent, i)
		c.obstruct[p] = num(obstruct, i)
		c.differ[p] = num(differ, i)
		years := num(time, i) / DAYS_PER_YEAR
		ev := num(status, i) == 1
		switch int(num(etype, i)) {
		case 1:
			c.recur_years[p], c.recurred[p] = years, ev
			seen[p] |= 1
		case 2:
			c.death_years[p], c.died[p] = years, ev
			seen[p] |= 2
		}
	}
	for s in seen {if s != 3 {fmt.println("colon: a patient lacks a recurrence or a death row"); return}}
	return c, true
}

@(private = "file")
load_pbc :: proc() -> (p: Pbc, ok: bool) {
	df := fetch("pbc") or_return
	names := []string{"time", "status", "trt", "age", "sex", "edema", "bili", "albumin", "protime"}
	cs := make([]^w.Column, len(names), context.temp_allocator)
	for nm, j in names {
		cs[j] = col(&df, nm)
		if cs[j] == nil {return}
	}
	n := cs[0].len
	p.n = n
	p.years = make([]f64, n)
	p.cause = make([]int, n)
	p.trial = make([]bool, n)
	p.dpen = make([]int, n)
	p.age = make([]f64, n)
	p.female = make([]f64, n)
	p.edema = make([]f64, n)
	p.bili = make([]f64, n)
	p.albumin = make([]f64, n)
	p.protime = make([]f64, n)
	for i in 0 ..< n {
		p.years[i] = num(cs[0], i) / DAYS_PER_YEAR
		switch int(num(cs[1], i)) {
		case 2:
			p.cause[i] = 1
			p.n_deaths += 1
		case 1:
			p.cause[i] = 2
			p.n_tx += 1
		}
		trt := num(cs[2], i)
		p.trial[i] = !math.is_nan(trt)
		p.dpen[i] = -1 if math.is_nan(trt) else (1 if trt == 1 else 0)
		if p.trial[i] {p.n_trial += 1}
		p.age[i] = num(cs[3], i)
		sx, _ := w.column_at_string(cs[4], i)
		p.female[i] = 1 if sx == "f" else 0
		p.edema[i] = num(cs[5], i)
		p.bili[i] = num(cs[6], i)
		p.albumin[i] = num(cs[7], i)
		p.protime[i] = num(cs[8], i)
	}
	if p.n_trial < 100 {
		fmt.printfln("pbc: only %d trial patients", p.n_trial)
		return
	}
	return p, true
}

@(private = "file")
load_visits :: proc() -> (v: Visits, ok: bool) {
	df := fetch("pbcseq") or_return
	names := []string {
		"id",
		"futime",
		"status",
		"age",
		"day",
		"edema",
		"bili",
		"albumin",
		"protime",
	}
	cs := make([]^w.Column, len(names), context.temp_allocator)
	for nm, j in names {
		cs[j] = col(&df, nm)
		if cs[j] == nil {return}
	}
	n := cs[0].len
	v.n = n
	v.id = make([]int, n)
	v.futime = make([]f64, n)
	v.died = make([]bool, n)
	v.age = make([]f64, n)
	v.day = make([]f64, n)
	v.edema = make([]f64, n)
	v.bili = make([]f64, n)
	v.albumin = make([]f64, n)
	v.protime = make([]f64, n)
	last := -1
	for i in 0 ..< n {
		v.id[i] = int(num(cs[0], i))
		v.futime[i] = num(cs[1], i) / DAYS_PER_YEAR
		v.died[i] = num(cs[2], i) == 2
		v.age[i] = num(cs[3], i)
		v.day[i] = num(cs[4], i) / DAYS_PER_YEAR
		v.edema[i] = num(cs[5], i)
		v.bili[i] = num(cs[6], i)
		v.albumin[i] = num(cs[7], i)
		v.protime[i] = num(cs[8], i)
		if v.id[i] != last {v.patients += 1; last = v.id[i]}
		// the visits of a patient are consecutive and in time order
		if i > 0 && v.id[i] == v.id[i - 1] && !(v.day[i] > v.day[i - 1]) {
			fmt.printfln("pbcseq: visits of patient %d out of order", v.id[i])
			return
		}
	}
	return v, true
}
