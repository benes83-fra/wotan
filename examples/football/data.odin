package main

// Stage 1: the data, downloaded on every run and never replaced by made-up
// data: every Bundesliga match of the twenty seasons 2005/06 to 2024/25
// from football-data.co.uk (one CSV file per season, 306 matches each),
// with the final score and, where the file has them, the average
// bookmaker odds for a home win, a draw and an away win.

import net "../../wotan/net"
import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"

FIRST_SEASON :: 2005 // 2005/06
LAST_SEASON :: 2024 // 2024/25
URL :: "https://football-data.co.uk/mmz4281/%02d%02d/D1.csv"

Match :: struct {
	season:     int, // the year it started: 2023 for 2023/24
	date:       int, // yyyymmdd
	home, away: string,
	hg, ag:     int, // full-time goals
	odds:       [3]f64, // average decimal odds for home win, draw, away win (0 when missing)
}

Data :: struct {
	matches: []Match, // by season, in the order of the files (by date)
}

load_data :: proc() -> (d: Data, ok: bool) {
	ensure_out_dir()
	all := make([dynamic]Match)
	for s in FIRST_SEASON ..= LAST_SEASON {
		url := fmt.tprintf(URL, s % 100, (s + 1) % 100)
		path := out_path(fmt.tprintf("D1_%d.csv", s))
		if !net.download_file(url, path) {
			fmt.printfln("could not download %s (no network?)", url)
			return
		}
		got := parse_season(path, s, &all) or_return
		if got != 306 {
			fmt.printfln("%s: %d matches, expected 306", url, got)
			return
		}
	}
	return Data{all[:]}, true
}

// the matches of one season's file; the columns are found by name, since
// the files' layouts differ between seasons
@(private = "file")
parse_season :: proc(path: string, season: int, out: ^[dynamic]Match) -> (n: int, ok: bool) {
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		fmt.printfln("could not read %s", path)
		return
	}
	text := string(bytes)
	text = strings.trim_prefix(text, "\xef\xbb\xbf") // a byte order mark in some files
	lines := strings.split_lines(text, context.temp_allocator)
	if len(lines) < 2 {return}
	header := strings.split(strings.trim_space(lines[0]), ",", context.temp_allocator)
	find :: proc(h: []string, names: ..string) -> int {
		for name in names {for c, i in h {if c == name {return i}}}
		return -1
	}
	c_date, c_home, c_away :=
		find(header, "Date"), find(header, "HomeTeam"), find(header, "AwayTeam")
	c_hg, c_ag := find(header, "FTHG"), find(header, "FTAG")
	c_odds := [3]int {
		find(header, "AvgH", "BbAvH"),
		find(header, "AvgD", "BbAvD"),
		find(header, "AvgA", "BbAvA"),
	}
	if c_date < 0 || c_home < 0 || c_away < 0 || c_hg < 0 || c_ag < 0 {
		fmt.printfln("%s: columns missing", path)
		return
	}
	for line in lines[1:] {
		f := strings.split(strings.trim_space(line), ",", context.temp_allocator)
		if len(f) <= max(c_hg, c_ag) || f[c_home] == "" {continue}
		m := Match {
			season = season,
			home   = strings.clone(f[c_home]),
			away   = strings.clone(f[c_away]),
		}
		hg, ok1 := strconv.parse_int(f[c_hg])
		ag, ok2 := strconv.parse_int(f[c_ag])
		date, ok3 := parse_date(f[c_date])
		if !ok1 || !ok2 || !ok3 {
			fmt.printfln("%s: unreadable row %q", path, line)
			return
		}
		m.hg, m.ag, m.date = hg, ag, date
		for c, k in c_odds {
			if c >= 0 && c < len(f) {
				if v, okv := strconv.parse_f64(f[c]); okv && v > 1 {m.odds[k] = v}
			}
		}
		append(out, m)
		n += 1
	}
	return n, true
}

// dd/mm/yy or dd/mm/yyyy as yyyymmdd
@(private = "file")
parse_date :: proc(s: string) -> (int, bool) {
	p := strings.split(s, "/", context.temp_allocator)
	if len(p) != 3 {return 0, false}
	d, ok1 := strconv.parse_int(p[0])
	m, ok2 := strconv.parse_int(p[1])
	y, ok3 := strconv.parse_int(p[2])
	if !ok1 || !ok2 || !ok3 {return 0, false}
	if y < 100 {y += 2000}
	return y * 10000 + m * 100 + d, true
}

// the teams of a season's matches, sorted by name, and each match's home
// and away team as indices into them
season_teams :: proc(ms: []Match) -> (teams: []string, home, away: []int) {
	names := make([dynamic]string)
	for m in ms {
		found := false
		for t in names {if t == m.home {found = true}}
		if !found {append(&names, m.home)}
	}
	// insertion sort keeps this free of a comparison callback
	for i in 1 ..< len(names) {
		for j := i; j > 0 && names[j] < names[j - 1]; j -= 1 {
			names[j], names[j - 1] = names[j - 1], names[j]
		}
	}
	index :: proc(names: []string, s: string) -> int {
		for t, i in names {if t == s {return i}}
		return -1
	}
	home = make([]int, len(ms))
	away = make([]int, len(ms))
	for m, i in ms {
		home[i] = index(names[:], m.home)
		away[i] = index(names[:], m.away)
	}
	return names[:], home, away
}

// the matches of one season
season_matches :: proc(d: ^Data, season: int) -> []Match {
	first, last := -1, -1
	for m, i in d.matches {
		if m.season == season {
			if first < 0 {first = i}
			last = i
		}
	}
	return d.matches[first:last + 1]
}
