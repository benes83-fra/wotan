package main

// Stage 1: the data, downloaded on every run and never replaced by made-up
// data:
//
// - the daily climate record of the Deutscher Wetterdienst (DWD) station
//   Potsdam (id 3987), the "Säkularstation" on the Telegrafenberg: measured
//   at the same place since 1 January 1893, one of the longest unbroken
//   records in the world. The historical archive (a zip file, renamed by DWD
//   every year as it grows) holds daily mean, maximum and minimum air
//   temperature (°C, 2 m) and precipitation (mm). The station has never
//   moved; in March 1978 the thermometers changed from a psychrometer to an
//   electrical PT 100 sensor (DWD's instrument metadata).
// - the monthly mean CO2 concentration at Mauna Loa, Hawaii, of NOAA's
//   Global Monitoring Laboratory (ppm, since March 1958; the Keeling curve).
//
// Only complete calendar years are used.

import w "../../wotan/core"
import im "../../wotan/importer"
import net "../../wotan/net"
import zip "../../wotan/zip_min"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"

DWD_DIR :: "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/daily/kl/historical/"
STATION :: "03987"
CO2_URL :: "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv"

// one row per day
Station :: struct {
	n:          int,
	year:       []int,
	month:      []int,
	tmean:      []f64, // daily mean air temperature, °C
	tmax:       []f64, // daily maximum
	tmin:       []f64, // daily minimum
	precip:     []f64, // precipitation, mm
	first_year: int,
	last_year:  int,
	file:       string, // the archive's name
}

// one row per calendar year
Annual :: struct {
	n:               int,
	year:            []f64,
	tmean:           []f64, // mean of the daily means
	tmax:            []f64, // hottest day: the largest daily maximum
	precip:          []f64, // total precipitation
	precip_max:      []f64, // wettest day
	hot_days:        []f64, // daily maximum >= 30 °C
	summer_days:     []f64, // daily maximum >= 25 °C
	tropical_nights: []f64, // daily minimum >= 20 °C
	frost_days:      []f64, // daily minimum < 0 °C
	ice_days:        []f64, // daily maximum < 0 °C
}

// monthly Mauna Loa CO2
Co2 :: struct {
	n:     int,
	year:  []int,
	month: []int,
	ppm:   []f64,
}

Data :: struct {
	station: Station,
	annual:  Annual,
	monthly: []f64, // mean temperature of every month, January of the first year first
	co2:     Co2,
}

load_data :: proc() -> (d: Data, ok: bool) {
	d.station = load_station() or_return
	d.annual = annual_series(&d.station)
	d.monthly = monthly_means(&d.station)
	d.co2 = load_co2() or_return
	return d, true
}

// the column whose name is `name` once the padding is trimmed (DWD pads
// its headers to the width of the values)
@(private = "file")
col :: proc(df: ^w.DataFrame, name: string) -> ^w.Column {
	for &c in df.columns {if strings.trim_space(c.name) == name {return &c}}
	fmt.printfln("column %s missing", name)
	return nil
}

@(private = "file")
num :: proc(c: ^w.Column, i: int) -> f64 {
	v, null := w.column_at_numeric(c, i)
	return math.nan_f64() if null else v
}

@(private = "file")
load_station :: proc() -> (s: Station, ok: bool) {
	ensure_out_dir()
	// the archive's name carries its last date: find it in the directory listing
	listing, got := net.http_get(DWD_DIR, context.temp_allocator)
	if !got {
		fmt.printfln("could not read %s (no network?)", DWD_DIR)
		return
	}
	prefix := "tageswerte_KL_" + STATION + "_"
	start := strings.index(listing, prefix)
	if start < 0 {
		fmt.printfln("no archive of station %s in %s", STATION, DWD_DIR)
		return
	}
	end := strings.index(listing[start:], ".zip")
	s.file = strings.clone(listing[start:start + end + 4])
	zip_path := out_path(s.file)
	if !net.download_file(
		strings.concatenate({DWD_DIR, s.file}, context.temp_allocator),
		zip_path,
	) {
		fmt.printfln("could not download %s", s.file)
		return
	}
	// the daily values are the archive's produkt_klima_tag_*.txt
	entries, listed := zip.zip_list(zip_path, context.temp_allocator)
	if !listed {return}
	entry := ""
	for e in entries {if strings.has_prefix(e, "produkt_klima_tag_") {entry = e}}
	bytes, read_ok := zip.zip_read_file(zip_path, entry, context.allocator)
	if entry == "" || !read_ok {
		fmt.printfln("%s holds no daily values", zip_path)
		return
	}
	// semicolon separated; -999 marks a missing value
	df, csv_ok := im.try_csv_load_from_string(string(bytes), sep = ';', null_tokens = {"-999"})
	if !csv_ok {return}
	date, tmk, txk, tnk, rsk :=
		col(&df, "MESS_DATUM"), col(&df, "TMK"), col(&df, "TXK"), col(&df, "TNK"), col(&df, "RSK")
	if date == nil || tmk == nil || txk == nil || tnk == nil || rsk == nil {return}
	rows := df.rows
	// complete years only: from the first 1 January to the last 31 December
	first, last := -1, -1
	for i in 0 ..< rows {
		ymd := int(num(date, i))
		if first < 0 && ymd % 10000 == 101 {first = i}
		if ymd % 10000 == 1231 {last = i}
	}
	if first < 0 || last < first {
		fmt.println("no complete year in the station record")
		return
	}
	n := last - first + 1
	s.n = n
	s.year, s.month = make([]int, n), make([]int, n)
	s.tmean, s.tmax, s.tmin, s.precip =
		make([]f64, n), make([]f64, n), make([]f64, n), make([]f64, n)
	missing := 0
	for k in 0 ..< n {
		i := first + k
		ymd := int(num(date, i))
		s.year[k], s.month[k] = ymd / 10000, (ymd / 100) % 100
		s.tmean[k], s.tmax[k], s.tmin[k], s.precip[k] =
			num(tmk, i), num(txk, i), num(tnk, i), num(rsk, i)
		for v in ([4]f64{s.tmean[k], s.tmax[k], s.tmin[k], s.precip[k]}) {if math.is_nan(v) {missing += 1}}
	}
	s.first_year, s.last_year = s.year[0], s.year[n - 1]
	// every day present, no value missing: the analyses below rely on it
	days := 0
	for y in s.first_year ..= s.last_year {days += 366 if (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)) else 365}
	if days != n || missing > 0 {
		fmt.printfln("the record has gaps: %d days of %d, %d missing values", n, days, missing)
		return
	}
	return s, true
}

@(private = "file")
annual_series :: proc(s: ^Station) -> (a: Annual) {
	n := s.last_year - s.first_year + 1
	a.n = n
	a.year, a.tmean, a.tmax, a.precip, a.precip_max =
		make([]f64, n), make([]f64, n), make([]f64, n), make([]f64, n), make([]f64, n)
	a.hot_days, a.summer_days, a.tropical_nights = make([]f64, n), make([]f64, n), make([]f64, n)
	a.frost_days, a.ice_days = make([]f64, n), make([]f64, n)
	days := make([]f64, n, context.temp_allocator)
	for j in 0 ..< n {
		a.year[j] = f64(s.first_year + j)
		a.tmax[j] = math.inf_f64(-1)
	}
	for i in 0 ..< s.n {
		j := s.year[i] - s.first_year
		days[j] += 1
		a.tmean[j] += tenths(s.tmean[i])
		a.precip[j] += s.precip[i]
		a.tmax[j] = max(a.tmax[j], s.tmax[i])
		a.precip_max[j] = max(a.precip_max[j], s.precip[i])
		if s.tmax[i] >= 30 {a.hot_days[j] += 1}
		if s.tmax[i] >= 25 {a.summer_days[j] += 1}
		if s.tmin[i] >= 20 {a.tropical_nights[j] += 1}
		if s.tmin[i] < 0 {a.frost_days[j] += 1}
		if s.tmax[i] < 0 {a.ice_days[j] += 1}
	}
	for j in 0 ..< n {a.tmean[j] /= 10 * days[j]}
	return
}

// DWD reports temperatures in tenths of a degree. Means are summed in
// tenths, which are whole numbers and add up exactly: two months whose
// values have the same sum get exactly the same mean. The rank tests below
// count such ties, and a sum in floating point, rounded differently
// depending on the order of the values, would break some of them.
tenths :: proc(v: f64) -> f64 {return math.round(10 * v)}

@(private = "file")
monthly_means :: proc(s: ^Station) -> []f64 {
	n := 12 * (s.last_year - s.first_year + 1)
	m := make([]f64, n)
	days := make([]f64, n, context.temp_allocator)
	for i in 0 ..< s.n {
		k := 12 * (s.year[i] - s.first_year) + s.month[i] - 1
		m[k] += tenths(s.tmean[i])
		days[k] += 1
	}
	for k in 0 ..< n {m[k] /= 10 * days[k]}
	return m
}

@(private = "file")
load_co2 :: proc() -> (c: Co2, ok: bool) {
	path := out_path("co2_mm_mlo.csv")
	if !net.download_file(CO2_URL, path) {
		fmt.printfln("could not download %s (no network?)", CO2_URL)
		return
	}
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {return}
	// "#" lines are NOAA's notes; then year,month,decimal date,average,...
	ys := make([dynamic]int)
	ms := make([dynamic]int)
	ppm := make([dynamic]f64)
	header := true
	for line in strings.split_lines(string(bytes), context.temp_allocator) {
		if len(line) == 0 || line[0] == '#' {continue}
		if header {header = false; continue}
		f := strings.split(strings.trim_space(line), ",", context.temp_allocator)
		if len(f) < 4 {continue}
		y, ok1 := strconv.parse_int(f[0])
		m, ok2 := strconv.parse_int(f[1])
		v, ok3 := strconv.parse_f64(f[3])
		if !ok1 || !ok2 || !ok3 || v < 0 {continue}
		append(&ys, y)
		append(&ms, m)
		append(&ppm, v)
	}
	if len(ppm) < 24 {
		fmt.println("the CO2 file holds no data")
		return
	}
	return Co2{len(ppm), ys[:], ms[:], ppm[:]}, true
}
