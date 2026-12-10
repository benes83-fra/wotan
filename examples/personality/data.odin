package main

// Stage 1: the data. 19 719 people who took an online Big Five personality
// test (openpsychometrics.org, about 2012): 50 statements rated from
// 1 = disagree to 5 = agree, plus age, gender and a few other questions.
// The file comes as a zip archive; it is downloaded on every run and never
// replaced by made-up data.
//
// Cleaning, reported line by line:
// - answers of 0 are items the person skipped: such rows are dropped
// - straight-liners, who gave the same answer to all 50 statements, did not
//   read them: dropped
// - ages: the form took free text; values from 100 up (many are birth
//   years such as 1985) are treated as unknown, not guessed

import w "../../wotan/core"
import im "../../wotan/importer"
import net "../../wotan/net"
import zip "../../wotan/zip_min"
import "core:fmt"
import "core:math"

DATA_URL :: "https://openpsychometrics.org/_rawdata/BIG5.zip"
DATA_ENTRY :: "BIG5/data.csv"

N_ITEMS :: 50
TRAITS :: [5]string {
	"Extraversion",
	"Neuroticism",
	"Agreeableness",
	"Conscientiousness",
	"Openness",
}
TRAIT_LETTERS :: "ENACO"

// the statements, in the order of the columns E1..E10, N1..N10, A1.., C1.., O1..
ITEM_TEXT := [N_ITEMS]string {
	"I am the life of the party.",
	"I don't talk a lot.",
	"I feel comfortable around people.",
	"I keep in the background.",
	"I start conversations.",
	"I have little to say.",
	"I talk to a lot of different people at parties.",
	"I don't like to draw attention to myself.",
	"I don't mind being the center of attention.",
	"I am quiet around strangers.",
	"I get stressed out easily.",
	"I am relaxed most of the time.",
	"I worry about things.",
	"I seldom feel blue.",
	"I am easily disturbed.",
	"I get upset easily.",
	"I change my mood a lot.",
	"I have frequent mood swings.",
	"I get irritated easily.",
	"I often feel blue.",
	"I feel little concern for others.",
	"I am interested in people.",
	"I insult people.",
	"I sympathize with others' feelings.",
	"I am not interested in other people's problems.",
	"I have a soft heart.",
	"I am not really interested in others.",
	"I take time out for others.",
	"I feel others' emotions.",
	"I make people feel at ease.",
	"I am always prepared.",
	"I leave my belongings around.",
	"I pay attention to details.",
	"I make a mess of things.",
	"I get chores done right away.",
	"I often forget to put things back in their proper place.",
	"I like order.",
	"I shirk my duties.",
	"I follow a schedule.",
	"I am exacting in my work.",
	"I have a rich vocabulary.",
	"I have difficulty understanding abstract ideas.",
	"I have a vivid imagination.",
	"I am not interested in abstract ideas.",
	"I have excellent ideas.",
	"I do not have a good imagination.",
	"I am quick to understand things.",
	"I use difficult words.",
	"I spend time reflecting on things.",
	"I am full of ideas.",
}

Survey :: struct {
	items:   [][]f64, // n x 50 answers 1..5, as given (reverse-keyed items not yet reversed)
	age:     []f64, // NaN when unknown
	gender:  []int, // 1 male, 2 female, 3 other, 0 not answered
	n:       int,
	// what the cleaning removed
	n_raw:   int,
	skipped: int, // rows with a skipped statement
	liners:  int, // straight-liners
	bad_age: int, // ages from 100 up
	years:   int, // of those, values that look like a birth year (1900..2012)
}

item_name :: proc(j: int) -> string {
	letters := TRAIT_LETTERS
	return fmt.tprintf("%c%d", letters[j / 10], j % 10 + 1)
}

// load_survey: false if the file cannot be downloaded or read
load_survey :: proc() -> (s: Survey, ok: bool) {
	ensure_out_dir()
	zip_path := out_path("BIG5.zip")
	if !net.download_file(DATA_URL, zip_path) {
		fmt.printfln("could not download %s (no network?)", DATA_URL)
		return
	}
	bytes, read_ok := zip.zip_read_file(zip_path, DATA_ENTRY, context.allocator)
	if !read_ok {
		fmt.printfln("%s holds no readable %s", zip_path, DATA_ENTRY)
		return
	}
	df, csv_ok := im.try_csv_load_from_string(string(bytes), sep = '\t')
	if !csv_ok {return}

	cols: [N_ITEMS]^w.Column
	for j in 0 ..< N_ITEMS {
		cols[j] = w.column(&df, item_name(j))
		if cols[j] == nil {
			fmt.printfln("column %s missing", item_name(j))
			return
		}
	}
	age_col, gender_col := w.column(&df, "age"), w.column(&df, "gender")
	if age_col == nil || gender_col == nil {return}

	n_raw := cols[0].len
	items := make([dynamic][]f64, 0, n_raw)
	ages := make([dynamic]f64, 0, n_raw)
	genders := make([dynamic]int, 0, n_raw)
	s.n_raw = n_raw
	row_loop: for i in 0 ..< n_raw {
		row := make([]f64, N_ITEMS)
		for j in 0 ..< N_ITEMS {
			v, null := w.column_at_numeric(cols[j], i)
			if null || v < 1 || v > 5 {
				s.skipped += 1
				delete(row)
				continue row_loop
			}
			row[j] = v
		}
		same := true
		for j in 1 ..< N_ITEMS {same &&= row[j] == row[0]}
		if same {
			s.liners += 1
			delete(row)
			continue
		}
		a, no_age := w.column_at_numeric(age_col, i)
		if no_age || a >= 100 {
			if !no_age {
				s.bad_age += 1
				if a >= 1900 && a <= 2012 {s.years += 1}
			}
			a = math.nan_f64()
		}
		g, _ := w.column_at_numeric(gender_col, i)
		append(&items, row)
		append(&ages, a)
		append(&genders, int(g))
	}
	s.items, s.age, s.gender, s.n = items[:], ages[:], genders[:], len(items)
	if s.n < 100 {
		fmt.printfln("only %d usable rows in %s", s.n, DATA_ENTRY)
		return
	}
	return s, true
}
