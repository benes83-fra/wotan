# End-to-end example: 133 years of weather at Potsdam

This example analyses one of the longest unbroken weather records in the world with Wotan, from the raw daily values to the conclusions. The Deutscher Wetterdienst (DWD) has measured at the same spot on the Telegrafenberg in Potsdam every day since 1 January 1893. The station never moved, and no day is missing. The questions are the ones every climate report asks:

1. **Is it getting warmer, and how fast?** The annual mean temperature: trend tests that cope with autocorrelation, a trend estimate that ignores outliers, and the year the level shifted.
2. **Which part of the year, and which part of the distribution?** Every month, and quantile regressions of the daily values: do hot days warm faster than ordinary ones, the coldest nights faster than mild ones?
3. **How many hot days, how many frost days?** Counts per year, with the right model for counts that vary more than Poisson counts.
4. **What about the extremes?** The hottest and the wettest day of each year, with extreme value distributions: how hot is a 100-year hot day now, and how much rain falls on a 100-year wet day?
5. **And CO₂?** The Keeling curve from Mauna Loa: its seasonal cycle, its accelerating rise, and how Potsdam's temperature moves with it.

The program is in [`examples/climate`](../examples/climate), one file per stage. Each section below shows the important code and the real output of a run on 2026-12-11.

The results, in short:
- **Potsdam has warmed by 1.7 °C.** The last 30 years average 10.10 °C, against 8.40 °C in the first 30. Nine of the ten warmest years came after 2013. The trend over the whole record is 1.54 °C per century, and it is significant even after allowing for the autocorrelation of the series: Hamed-Rao p = 7e-6.
- **Most of it came after 1987.** Pettitt's test puts the shift after 1987. Before it, the trend was 0.04 °C per decade, with an interval that includes no trend at all. Since 1988 it has been 0.49 °C per decade.
- **Every month warms**, August most (2.2 °C per century). The warmest summer days warm twice as fast as the coolest (2.0 to 2.3 against 1.0 °C per century). The coldest winter nights warm fastest of all (3.2 °C per century, against 0.9 for a typical winter night): severe cold is disappearing.
- **Hot days have more than doubled** (6.5 a year in the first 30 years, 14.4 in the last 30); frost days fell from 94 to 74. The counts are strongly overdispersed, and the negative binomial model is the right one: AIC 807 against 932.
- **The 100-year hottest day went from 36.8 °C to 39.5 °C.** The record of 38.9 °C (2022) is above the upper end of the GEV distribution fitted for 1893; in today's climate it comes once in about 36 years.
- **Rain shows no trend.** Neither the total nor the wettest day of the year has changed. The 100-year wet day brings about 102 mm, with a profile-likelihood interval from 80 to 152 mm. The interval is wide and lopsided because rain extremes have a heavy tail.
- **CO₂ rises ever faster**: 0.86 ppm a year in the 1960s, 2.62 in the 2020s. Potsdam's temperature follows log₂(CO₂) with a slope of 5.8 °C per doubling. That is an association between two trending series at one station, not an estimate of the climate's sensitivity (section 8).

## Contents

1. [Running the example](#1-running-the-example)
2. [The data](#2-the-data)
3. [Warming: the annual mean](#3-warming-the-annual-mean)
4. [Every month, every quantile](#4-every-month-every-quantile)
5. [Counts of days](#5-counts-of-days)
6. [Extremes: the hottest day](#6-extremes-the-hottest-day)
7. [Extremes: the wettest day](#7-extremes-the-wettest-day)
8. [Carbon dioxide](#8-carbon-dioxide)
9. [The report](#9-the-report)
10. [Things to try](#10-things-to-try)
11. [Validation](#11-validation)
12. [The packages used](#12-the-packages-used)

## 1. Running the example

From the repository root:

```sh
odin run examples/climate -o:speed
```

- **Network:** the program downloads the DWD archive of the station (a 1.2 MB zip file) and NOAA's CO₂ table (40 kB) on every run. Without a connection it stops after step 1 with a message, and does not invent data.
- **Time:** about 4 seconds on the test machine (Ryzen 7 6800H), almost all of it the two downloads; the analysis itself takes a fraction of a second.
- **Output:** the charts, an HTML table, an Excel workbook and the downloaded files go to `examples/climate/output/`.

Nothing in the example is random, so every run on the same data gives the same output. DWD extends the archive once a year, and NOAA adds a month every month: later runs include the new data.

## 2. The data

| Source | Content |
|---|---|
| [DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/daily/kl/historical/), station 3987 Potsdam | daily mean, maximum and minimum air temperature at 2 m (°C, in tenths), daily precipitation (mm), and more; 1 January 1893 to 31 December 2025 |
| [NOAA Global Monitoring Laboratory](https://gml.noaa.gov/ccgg/trends/), Mauna Loa | monthly mean CO₂ concentration (ppm), March 1958 to October 2026 |

DWD renames the archive every year: the name carries its last date (`tageswerte_KL_03987_18930101_20251231_hist.zip`). `data.odin` therefore reads the directory listing first and takes the name from there. It downloads the archive and reads the daily values from inside it with `zip_min`. The file is semicolon separated, with `-999` for a missing value, and `importer.try_csv_load_from_string` reads it directly:

```odin
entries, listed := zip.zip_list(zip_path, context.temp_allocator)
for e in entries {if strings.has_prefix(e, "produkt_klima_tag_") {entry = e}}
bytes, read_ok := zip.zip_read_file(zip_path, entry, context.allocator)
df, csv_ok := im.try_csv_load_from_string(string(bytes), sep = ';', null_tokens = {"-999"})
```

The loader keeps complete calendar years and checks that every day is present and no value is missing. Both checks pass: the four series used here have no gaps in 133 years. The station's metadata records one change of instruments: in March 1978 the psychrometer thermometer was replaced by an electrical PT 100 sensor. Section 3 comes back to it.

Annual and monthly means are summed in tenths of a degree, which are whole numbers. That makes the sums exact: two months whose values have the same sum get exactly the same mean, and the rank tests below see them as ties. A floating-point sum depends on the order of the values and would break some of those ties.

```
1. Data
  Potsdam (tageswerte_KL_03987_18930101_20251231_hist.zip): 48577 days, 1893-2025, no gaps; Mauna Loa CO2: 824 months, 1958/03 to 2026/10
```

## 3. Warming: the annual mean

`warming.odin` looks at the mean temperature of each year in four ways.

**Least squares, with honest standard errors.** A straight line through the 133 annual means gives the trend. Its usual standard error assumes that the years are independent, but warm years cluster: the residuals have a lag-1 autocorrelation of 0.32. Newey-West (HAC) standard errors allow for that. The fit is a Gaussian GLM, and `glm_set_robust_cov` swaps its covariance for the sandwich:

```odin
ols, _ := st.glm(a.tmean, {a.year}, {"year"}, .Gaussian, {use_t = true})
r.slope, r.se_naive = ols.params[1], ols.std_errors[1]
_ = st.glm_set_robust_cov(&ols, {type = .HAC})
r.se_hac = ols.std_errors[1]
```

**Mann-Kendall and Sen's slope.** The Mann-Kendall test counts the pairs of years in which the later one is warmer, against those in which it is cooler. It needs no normality and no straight line, only a monotonic trend. Like least squares, it assumes independent years. The Hamed-Rao version inflates the variance of its statistic by a factor estimated from the autocorrelations of the ranks. Sen's slope is the median of the slopes between all pairs of years, a trend estimate that a few odd years cannot move:

```odin
r.mk, _ = st.mann_kendall(a.tmean)
r.mk_hr, _ = st.mann_kendall(a.tmean, {hamed_rao = true})
r.sen, _ = st.sens_slope(a.tmean, a.year)
```

**When did it change?** Pettitt's test looks for the split of the series into two parts whose levels differ most, by a rank statistic. Sen's slope is then estimated for each part:

```odin
r.pettitt, _ = st.pettitt_test(a.tmean)
k := r.pettitt.change // a.tmean[:k] before the shift, a.tmean[k:] after
```

```
2. Warming: the annual mean temperature
  annual mean 1893-2025: 8.40 °C in the first 30 years, 10.10 °C in the last 30 (+1.70)
  the 10 warmest years: 2024 2019 2018 2023 2020 2022 2014 2015 2025 2007
  least squares trend 1.54 °C per century; standard error 0.179 naive, 0.250 Newey-West (4 lags; residual lag-1 autocorrelation 0.32)
  Mann-Kendall: tau 0.418, z 7.14, p 9.3e-13; Hamed-Rao for autocorrelation: variance x 2.52, z 4.49, p 7.0e-06
  Sen's slope 1.54 °C per century (95% CI 1.17 to 1.90)
  Pettitt: a shift after 1987 (K = 2878, p = 1.6e-09)
    1893-1987: mean 8.59 °C, Sen's slope 0.04 °C per decade (95% CI -0.01 to 0.10)
    1988-2025: mean 9.97 °C, Sen's slope 0.49 °C per decade (95% CI 0.29 to 0.69)
```

![Annual mean temperature](images/e2e_cl_annual.png)

The warming is not in doubt. Least squares and Sen's slope agree on 1.54 °C per century. Autocorrelation makes the evidence weaker than the naive tests claim, but not weak. The Newey-West standard error is 40% larger than the naive one. The Hamed-Rao correction multiplies the variance of the Mann-Kendall statistic by 2.5 and lowers z from 7.1 to 4.5: p = 7e-6 instead of 1e-12.

The straight line hides the shape, which the loess curve and Pettitt's split show. For almost a century the temperature hardly moved: 0.04 °C per decade until 1987, with an interval that includes zero. Since the late 1980s it has risen by about half a degree per decade, twelve times as fast. Two cautions:
- **The test does not say the change was abrupt.** Pettitt's test finds where two parts of a series differ most; a smooth acceleration gives a small p-value too. The loess curve suggests an acceleration rather than a step.
- **The shift is not the change of instruments.** The thermometers changed in March 1978, ten years before the split. A step at the instrument change would have put the change point there.

## 4. Every month, every quantile

`seasons.odin` asks where in the year and where in the distribution the warming happens.

**Every month.** The seasonal Mann-Kendall test compares each month only with the same month of other years, so the seasonal cycle, which is far larger than the trend, does not get in the way. The test adds up the statistics of the 12 months. Sen's slope is then computed per month, and the 12 monthly tests are corrected with Holm's method:

```odin
r.smk, _ = st.seasonal_mann_kendall(d.monthly, 12)
for m in 0 ..< 12 {
	x := make([]f64, ny, context.temp_allocator)
	for j in 0 ..< ny {x[j] = d.monthly[12 * j + m]}
	r.months[m].sen, _ = st.sens_slope(x, years)
	p[m] = r.smk.season[m].p_value
}
holm, _ := st.p_adjust(p, .Holm, context.temp_allocator)
```

**Every quantile.** A trend in the mean says nothing about the tails. Quantile regression fits one line per quantile of the daily values: the 5% line for the cool days, the 95% line for the hot ones. It is run on the daily maximum of every summer day (June to August, 12 236 days) and on the daily minimum of every winter night (December to February, 12 002 days). The standard errors are R's default for large samples: a Huber sandwich with the Hall-Sheather bandwidth.

```odin
for tau, k in q {
	fit, _ := st.quantreg(y, {yr}, {"year"}, tau, allocator = context.temp_allocator)
	b0, b1 := fit.params[0], fit.params[1]
	out[k] = {tau, b1, fit.ci_low[1], fit.ci_high[1], b0 + b1 * first, b0 + b1 * last}
}
```

```
3. Seasons and quantiles
  seasonal Mann-Kendall on 1596 monthly means: S 21753, z 12.21, p 2.6e-34; Sen's slope 1.51 °C per century
  month  °C per century (95% CI)      p (Holm)
  Jan     1.57 ( 0.29 to  2.80)       3.3e-02
  Feb     1.16 (-0.12 to  2.46)       8.3e-02
  Mar     1.47 ( 0.43 to  2.44)       1.8e-02
  Apr     1.79 ( 0.99 to  2.65)       1.4e-04
  May     1.26 ( 0.56 to  1.91)       5.3e-03
  Jun     1.43 ( 0.64 to  2.13)       2.7e-03
  Jul     1.23 ( 0.55 to  1.94)       2.7e-03
  Aug     2.20 ( 1.52 to  2.81)       9.1e-09
  Sep     1.38 ( 0.72 to  2.02)       9.2e-04
  Oct     1.39 ( 0.65 to  2.08)       2.7e-03
  Nov     1.60 ( 0.83 to  2.33)       5.6e-04
  Dec     1.49 ( 0.50 to  2.50)       1.2e-02
  summer daily maximum, Jun-Aug (12236 days): quantile, °C per century (95% CI), fitted 1893 -> 2025
    0.05   1.01 ( 0.70 to  1.32)     15.6 ->   17.0 °C
    0.25   1.45 ( 1.20 to  1.71)     19.2 ->   21.1 °C
    0.50   1.91 ( 1.62 to  2.20)     21.8 ->   24.4 °C
    0.75   2.25 ( 1.91 to  2.59)     25.0 ->   27.9 °C
    0.95   2.03 ( 1.55 to  2.51)     30.0 ->   32.7 °C
  winter daily minimum, Dec-Feb (12002 days): quantile, °C per century (95% CI), fitted 1893 -> 2025
    0.05   3.21 ( 2.41 to  4.02)    -14.4 ->  -10.2 °C
    0.25   2.11 ( 1.70 to  2.51)     -6.3 ->   -3.6 °C
    0.50   0.94 ( 0.69 to  1.18)     -1.9 ->   -0.6 °C
    0.75   1.15 ( 0.91 to  1.40)      0.4 ->    1.9 °C
    0.95   1.30 ( 0.93 to  1.68)      3.8 ->    5.5 °C
```

![Warming by month](images/e2e_cl_months.png)

Every month has warmed by 1.2 to 2.2 °C per century. The winter months vary most from year to year, so their intervals are widest; February's includes zero, and after Holm's correction it is the only month without a significant trend. August stands out at 2.2 °C per century.

![Quantile slopes](images/e2e_cl_quantiles.png)

The quantile regressions show that the distribution changes shape, not only position:
- **Summer:** the warm half of the summer days warms twice as fast as the cool tail. The 5% quantile of the daily maximum rose by 1.0 °C per century, the 75% and 95% quantiles by about 2. The summer distribution has widened towards the heat. A typical hot day (the 95% quantile) went from 30.0 to 32.7 °C.
- **Winter:** the opposite. The coldest nights (5% quantile of the daily minimum) warmed by 3.2 °C per century, more than three times as fast as the median night. The lower tail is pulled in: a 5%-cold winter night went from -14.4 to -10.2 °C. The winter distribution has narrowed.

## 5. Counts of days

`counts.odin` counts five kinds of day per year, as the DWD defines its climate indices: hot days (maximum ≥ 30 °C), summer days (≥ 25 °C), tropical nights (minimum ≥ 20 °C), frost days (minimum < 0 °C) and ice days (maximum < 0 °C).

A count calls for Poisson regression. The year enters in decades since 1893, so that the exponentiated coefficient is the rate ratio per decade. Each index is fitted twice, as Poisson and as negative binomial (with its α estimated by maximum likelihood, as R's `glm.nb`):

```odin
pois, _ := st.glm(series[k], {decades}, {"decade"}, .Poisson, allocator = context.temp_allocator)
nb, _ := st.glm(series[k], {decades}, {"decade"}, .Negative_Binomial)
c.dispersion = pois.pearson_chi2 / pois.df_resid
c.ratio, c.lo, c.hi = math.exp(nb.params[1]), math.exp(nb.ci_low[1]), math.exp(nb.ci_high[1])
```

```
4. Counts of days
  index            first 30 y  last 30 y   Poisson dispersion  AIC Poisson / NB   rate ratio per decade (95% CI)   p
  hot days            6.5       14.4        3.17               932.2 /  807.4    1.077 (1.049 to 1.106)              4.0e-08
  summer days        33.5       53.6        3.49              1193.4 / 1035.1    1.044 (1.031 to 1.058)              4.4e-11
  tropical nights     0.1        1.2        1.64               246.2 /  227.6    1.224 (1.107 to 1.353)              8.2e-05
  frost days         94.1       74.4        3.72              1332.1 / 1152.5    0.977 (0.968 to 0.986)              8.1e-07
  ice days           24.1       16.9        8.13              1674.0 / 1054.6    0.961 (0.935 to 0.987)              3.2e-03
```

![Hot days and tropical nights](images/e2e_cl_hot_days.png)

A Poisson count has a variance equal to its mean; these counts vary 1.6 to 8 times as much. Hot days come in heat waves and hot summers, ice days in cold winters, so whole years are high or low together. Fitted as Poisson, the trends would look far more certain than they are. The negative binomial model adds a variance term α μ², and its AIC is lower for every index, by 19 to 619 points.

The trends are clear in all five indices:
- **Hot days** rise by 7.7% per decade, which more than doubles their rate over 133 years. 2018 had 33.
- **Tropical nights** rise by 22% per decade: 24 in the 97 years before 1990, 39 in the 36 years since.
- **Frost days** fall by 2.3% per decade and **ice days** by 3.9%.

## 6. Extremes: the hottest day

The hottest day of each year is a maximum of 365 values. Extreme value theory says that such block maxima follow, approximately, a generalized extreme value (GEV) distribution, whatever the distribution of the single days. Its shape parameter decides the tail: negative means a finite upper end, positive a heavy tail.

`extremes.odin` fits two GEVs to the annual maxima: one fixed in time, and one whose location moves linearly with the year (a non-stationary GEV, as ismev's `gev.fit` with `mul` or extRemes' `fevd` with `location.fun`). The return level for T years is the value exceeded once in T years on average, the 1 - 1/T quantile. In a changing climate it depends on the year, and `gev_regression_return_level` gives it for the climate of any year, with a delta-method interval:

```odin
h.stationary, _ = st.fit_gen_extreme(a.tmax)
h.trend, _ = st.gev_regression(a.tmax, {a.year}, {"year"}, nil, nil)
h.level_first, _ = st.gev_regression_return_level(&h.trend, 100, {h.first})
h.level_last, _ = st.gev_regression_return_level(&h.trend, 100, {h.last})
d1, _ := st.gev_regression_distribution(&h.trend, {h.last})
h.period_last = 1 / st.gen_extreme_sf(d1, h.record)
```

```
5. Extremes
  hottest day of the year: Mann-Kendall z 4.25, p 2.1e-05; GEV shape -0.225 (bounded above)
  location trend 2.02 °C per century (95% CI 1.19 to 2.86); likelihood ratio 19.9, p 8.2e-06; AIC 554.5 against 572.4 stationary
  100-year hottest day in the climate of 1893: 36.8 °C (95% CI 35.8 to 37.8)
  100-year hottest day in the climate of 2025: 39.5 °C (95% CI 38.6 to 40.3)
  the record, 38.9 °C in 2022: above the upper end of the distribution fitted for 1893 (38.4 °C); once in 36 years in the climate of 2025
```

![Return levels of the hottest day](images/e2e_cl_return_levels.png)

The hottest day of the year has warmed by 2.0 °C per century, faster than the annual mean. The likelihood-ratio test of the moving location against the fixed one gives p = 8e-6, and the AIC prefers it by 18 points. The shape is negative (-0.22): summer heat has a finite upper end, which moves up with the location.

The 100-year hottest day went from 36.8 °C in the climate of 1893 to 39.5 °C in that of 2025; the two intervals do not overlap. The record of 38.9 °C, set in 2022, lies above the upper end of the distribution fitted for 1893 (38.4 °C). In today's climate it is a 36-year event. The straight line is an assumption. Section 3 suggests that the warming has accelerated, so the location may have risen faster recently than the line says, and today's return levels may be somewhat low.

## 7. Extremes: the wettest day

The same tools on the wettest day of each year give the opposite answer. There is no trend: Mann-Kendall p = 0.47, and a GEV with a moving location is no better than a fixed one (p = 0.59). A stationary GEV is therefore fitted, and its return levels get two kinds of interval:
- **Delta method:** the level ± 1.96 standard errors, symmetric.
- **Profile likelihood:** every level whose profile log-likelihood (maximised over the other parameters) lies within χ²₁(0.95)/2 of the maximum. Coles (2001) recommends it for long return periods, where the likelihood is far from symmetric.

```odin
r.fit, _ = st.fit_gen_extreme(a.precip_max)
for t, i in RETURN_PERIODS {
	r.delta[i], _ = st.gev_return_level(r.fit, nil, t, method = .Delta)
	r.profile[i], _ = st.gev_return_level(r.fit, a.precip_max, t)
}
```

```
  wettest day of the year: Mann-Kendall z 0.72, p 0.47; trend in a GEV location p 0.59; GEV shape 0.191 (se 0.085, heavy tail)
  return period   level (mm)   delta-method 95% CI    profile-likelihood 95% CI
    10 years        56.3         49.5 to   63.1         50.7 to   65.2
    20 years        68.1         56.8 to   79.4         59.4 to   84.1
    50 years        85.9         65.1 to  106.8         71.0 to  117.6
   100 years       101.6         70.2 to  132.9         80.0 to  151.7
  the record, 104.8 mm in 1978: a 114-year event
```

The shape is positive (0.19): the tail of heavy rain is heavy, and the rarest events lie far beyond the usual ones. That makes long return levels uncertain, and the two intervals show it differently. The delta-method interval is symmetric and reaches down to 70 mm for the 100-year day. The profile interval is shifted upwards, to 80 to 152 mm: the data rule out a small 100-year level more firmly than a large one. The record of 104.8 mm (1978) is about a 100-year event.

That warming has not (yet) made the heaviest rain heavier at this station does not contradict physics. A warmer atmosphere holds more water, but a single station's annual maxima are noisy: 133 values with a heavy tail can hide a trend of a few percent per decade. Pooling many stations is the usual remedy.

## 8. Carbon dioxide

`co2.odin` turns to the Mauna Loa record. STL (seasonal-trend decomposition by loess, `analytics.stl_decompose`) splits the monthly series into a trend, a seasonal cycle and a remainder. The cycle comes from the plants of the northern hemisphere, which take up CO₂ in summer. The yearly growth of the annual mean is then tested for a trend of its own, and Potsdam's annual mean temperature is regressed on log₂ of the CO₂ concentration: the warming effect of CO₂ grows with its logarithm, so the slope reads as "°C per doubling".

```odin
stl := an.stl_decompose(k.monthly, {period = 12, robust = true})
k.growth_mk, _ = st.mann_kendall(k.growth)
k.growth_sen, _ = st.sens_slope(k.growth, k.years[1:])
fit, _ := st.glm(t, {l2}, {"log2_co2"}, .Gaussian, {use_t = true}, context.temp_allocator)
_ = st.glm_set_robust_cov(&fit, {type = .HAC})
```

```
6. CO2
  Mauna Loa 1959-2025: 316.0 ppm -> 427.3 ppm; seasonal cycle 5.9 ppm peak to trough in the first 10 years, 6.7 in the last 10
  growth per year by decade: 1960s 0.86 1970s 1.22 1980s 1.64 1990s 1.53 2000s 1.91 2010s 2.40 2020s 2.62 ppm
  the growth itself grows: Mann-Kendall z 7.08, p 1.5e-12; Sen's slope 0.284 ppm per year, per decade (95% CI 0.233 to 0.336)
  Potsdam's annual mean on log2(CO2): 5.83 °C per doubling (95% CI 4.55 to 7.10, Newey-West; se 0.66 naive, 0.64 HAC), R² 0.54
```

![CO2 at Mauna Loa](images/e2e_cl_co2.png)

CO₂ rose from 316 to 427 ppm, and not at a steady pace: the yearly growth itself rises, by 0.28 ppm a year per decade. The 1990s are the one decade below their predecessor. The seasonal cycle has grown from 5.9 to 6.7 ppm.

Potsdam's annual mean follows log₂(CO₂) closely (R² 0.54 for single years), with 5.8 °C per doubling. That number is not the climate's sensitivity to CO₂. The IPCC's best estimate of the global transient response is 1.8 °C per doubling. The regression differs from it for several reasons:
- **Land warms faster than the globe,** which is two-thirds ocean, and central Europe faster than most land.
- **Other influences rose over the same years.** European air pollution (aerosols) dimmed the sun until about the 1980s and has been cleaned up since, which adds warming of its own after that time.
- **Any series that trends over the same decades would fit.** A regression of one trending series on another cannot tell causes apart.

The statistics are sound: Newey-West standard errors, a significant slope. The interpretation needs physics, and the example does not pretend otherwise.

## 9. The report

`report.odin` writes six charts, an HTML table and an Excel workbook (`exporter.html_write`, `exporter.xlsx_save` on DataFrames built with `core.df_from`):

| File | Contents |
|---|---|
| `climate_annual.png` | the annual means, the loess curve and the levels before and after the shift (section 3) |
| `climate_months.png`, `climate_quantiles.png` | Sen's slope per month and the quantile regression slopes, as forest plots (section 4) |
| `climate_hot_days.png` | hot days and tropical nights with their negative binomial trends (section 5) |
| `climate_return_levels.png` | return levels of the hottest day in the climates of 1893 and 2025, and the record (section 6) |
| `climate_co2.png` | the Keeling curve and its STL trend (section 8) |
| `trends.html` | Mann-Kendall (plain and Hamed-Rao) and Sen's slope for nine annual series: mean temperature, hottest day, precipitation, wettest day and the five day counts |
| `potsdam_annual.xlsx` | the annual series with the loess curve and the fitted GEV location |

The forest plots are `plot.forest_png`, the procedure that draws meta-analyses, with a reference line at 0. The return-level chart plots against log₁₀ of the return period, so that 10 and 100 years are evenly spaced.

## 10. Things to try

Each of these is a small change in one file:
- **Another station:** change `STATION` in `data.odin` to another DWD station id with daily data, for example 01048 (Dresden-Klotzsche, since 1934) or 00433 (Berlin-Tempelhof, since 1948). The loader insists on a record without gaps and stops otherwise; most stations have some, so it has to learn to skip incomplete years first. Shorter records give wider intervals, and stations that moved may show breaks of their own in Pettitt's test.
- **The scale of the hottest day:** pass `{a.year}` as the scale covariate of `gev_regression` to let the spread of the annual maxima change too; the likelihood-ratio test tells whether it does.
- **Peaks over threshold:** instead of one value per year, take every day above the 99th percentile of the daily precipitation and fit a generalized Pareto distribution with `fit_gen_pareto`; more data, narrower intervals.
- **A trend since 1988 only:** repeat the GEV regression of section 6 on the years after Pettitt's change point.
- **Smooth trends in the counts:** a GAM (`stats.gam`) with a smooth function of the year in place of the straight line of section 5.

## 11. Validation

Every number in the output above was recomputed independently in Python, from the same downloaded files:

| Quantity | Reference | Agreement |
|---|---|---|
| annual and monthly means, counts, warmest years, records | pandas | all printed digits |
| least squares, Newey-West standard errors, lag-1 autocorrelation | statsmodels `OLS` with `HAC` (4 lags), `acf` | all printed digits |
| Mann-Kendall, Hamed-Rao, seasonal Mann-Kendall | pymannkendall; a line-by-line port of R's `trend` package for tau | all printed digits |
| Sen's slope with interval, Pettitt's test | a port of R's `trend::sens.slope` and `pettitt.test` | all printed digits |
| Holm-adjusted p-values | statsmodels `multipletests` | all printed digits |
| quantile regression slopes and intervals | statsmodels `QuantReg`, with R's "nid" standard errors written in NumPy | all printed digits |
| Poisson and negative binomial GLMs | statsmodels `GLM`, `NegativeBinomial` (α), GLM covariance at the fitted α (as `glm.nb`) | all printed digits |
| GEV fits, GEV regression, likelihood-ratio test, return levels, return periods | maximum likelihood with SciPy (Nelder-Mead, BFGS), numerical Hessian | all printed digits |
| STL seasonal amplitude | statsmodels `STL` (robust) | all printed digits |
| CO₂ growth, its trend tests, regression on log₂ CO₂ | pandas, pymannkendall, statsmodels `OLS` with `HAC` (3 lags) | all printed digits |

The profile-likelihood intervals of section 7 agree with an independent SciPy profile (Nelder-Mead and BFGS refits for each level, roots by `brentq`) to 1e-15.

The new procedures behind sections 3, 4, 6 and 7 (`mann_kendall`, `seasonal_mann_kendall`, `sens_slope`, `pettitt_test`, `gev_return_level`, `gev_regression`, `gev_regression_return_level`) are validated in `stats_trend_test`:
- against ports of R's `trend` and `modifiedmk` packages and pymannkendall, on R's Nile and nottem data
- against 40-digit mpmath references for the GEV
- against the published Port Pirie fit of Coles (2001)

See the [stats guide, section 42](stats_guide.md#42-accuracy-and-validation).

## 12. The packages used

| Stage | Package | Procedures |
|---|---|---|
| data | `net`, `zip_min`, `importer`, `core` | `http_get`, `download_file`, `zip_list`, `zip_read_file`, `try_csv_load_from_string`, `column_at_numeric` |
| warming | `stats`, `analytics` | `glm`, `glm_set_robust_cov`, `acf`, `mann_kendall`, `sens_slope`, `pettitt_test`, `loess` |
| seasons | `stats` | `seasonal_mann_kendall`, `sens_slope`, `p_adjust`, `quantreg` |
| counts | `stats` | `glm` (Poisson, negative binomial) |
| extremes | `stats` | `mann_kendall`, `fit_gen_extreme`, `gev_regression`, `gev_regression_distribution`, `gev_regression_return_level`, `gev_return_level`, `gen_extreme_sf`, `gen_extreme_isf` |
| CO₂ | `analytics`, `stats` | `stl_decompose`, `mann_kendall`, `sens_slope`, `glm`, `glm_set_robust_cov` |
| report | `plot`, `exporter`, `core` | `multi_line_png`, `forest_png`, `html_write`, `xlsx_save`, `df_from`, `column_from_*` |
