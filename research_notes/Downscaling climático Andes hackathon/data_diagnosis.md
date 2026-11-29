# Data diagnosis: GFS to WRF downscaling (Andes)

Read-only EDA of `data/train.npz`, `data/test.npz` and `data/static.npz`. Scratch scripts: `/tmp/claude-1000/-home-luciel-Projects-personal-Iathoncitos/b2a0faa0-c1cd-4d85-b721-859c0b35c7ec/scratchpad/eda/p1.py`..`p7.py` and `common.py` (these may be deleted when the scratchpad is cleaned).

Conventions used everywhere below:
- `val` = times >= `2024061600` (336 h, 14 days; 2024-06-22 is missing). `trn` = the rest (2599 h).
- Metric = `1 - mean_v(RMSE_v / RMSE_clim_v)`. The denominator is the hourly climatology fitted on `trn` and evaluated on `val`, exactly as in the starter notebook: RH 17.177, T 2.010, U 2.261, V 1.946. This reproduces the notebook.
- "Scored-hours" means the same metric on `val` restricted to UTC hours 00, 03, ..., 21 (112 h). Its own climatology denominators are 16.846 / 2.023 / 2.215 / 1.898.
- `Xi` = GFS bilinearly interpolated to the WRF grid with `F.grid_sample(align_corners=True)` and the starter notebook's grid code. GFS row 0 is north and WRF row 0 is south; the grid maps lat/lon correctly.
- Anomaly = value minus the hourly (UTC hour) climatology of the fit set.

## 0. Headline findings

1. **WRF is re-initialised from GFS every day at 00 UTC.** UTC hour equals forecast lead time.
   - At 00 UTC, Y is almost the interpolated GFS. Median per-pixel anomaly correlation of Y with Xi is RH 0.94, T 0.98, U 0.98, V 0.95. The same correlation is 0.47-0.81 at 01 UTC and 0.19-0.74 at 12 UTC.
   - Y has a hard discontinuity between 23 and 00 UTC. The mean absolute second difference of Y at 00 is RH 17.8, T 4.2, U 2.9, V 2.8, versus about 4-7, 0.6-0.9 and 1.0-1.5 at other hours.
   - Errors of every GFS-based baseline grow with lead hour (section 4).
2. **A plain linear model beats the CNN baseline.** A ridge on the flattened 5-frame GFS window (t-2..t+2) scores **0.355** on `val`. The CNN scores 0.338.
   - Replacing hour 00 with a per-pixel OLS on Xi gives **0.359**, or **0.364 on scored hours**.
   - The noise level is high. A day-block bootstrap of the score has sd ≈ 0.02 over 14 days.
3. **The test period is drier and more extreme than train.**
   - Test X RH is 9 points lower than the train mean and 3.5 points lower than June.
   - 11 % of test T values fall outside the per-pixel train [min, max]. For T, 20 % fall outside the train [p1, p99], against about 2 % expected.
   - The Y-minus-GFS RH bias drifts strongly by month, from +2.5 to -5.0. Any constant bias or climatology prior will be biased in July.
4. **Wind is the hard part.** WRF wind std is 1.8× (U) and 2.4× (V) the interpolated-GFS std. The median per-pixel anomaly correlation is only 0.44 for U and 0.24 for V, and V is below 0.3 at 60 % of pixels.
5. **The output is not low-rank.** 90 % of anomaly variance needs 20 EOFs for RH, 42 for T, 109 for U and 162 for V. For 99 % it needs 367 / 630 / 592 / 685.

## 1. Time coverage

Method: parse the times, then compare against a full hourly `date_range` (`p1.py`).

**Train** has 2935 of 3216 hours from 2024-02-18 00 to 2024-06-30 23. It is sorted with no duplicates, and 281 hours are missing. The main gaps are:

| Gap | Hours missing |
|---|---|
| 2024-03-20 23 to 03-25 23 | 121 |
| 2024-04-24 00 to 04-27 23 | 96 |
| 2024-05-31 (whole day) | 24 |
| 2024-06-22 (whole day, inside `val`) | 24 |
| 03-04 and 03-05, 21-23 h | 3 each |
| 03-31, 22-23 h | 2 |
| 04-28, 15-16 h | 2 |
| 04-29, 22-23 h | 2 |
| 04-15 05h, 04-17 23h, 04-28 13h, 05-17 06h | 1 each |

- Hours of day are nearly balanced, 117-123 per hour. Hour 23 is the least covered.
- 99.5 % of train hours have t-1 and t+1 available, and 99.2 % have t-2 and t+2.

**Test** has 792 of 816 hours from 2024-07-02 00 to 2024-08-04 23. It is contiguous except for **2024-07-31, which is missing entirely** (24 h). Every UTC hour appears 33 times.
- The test times are hourly, but only every 3rd hour is scored. `sample_submission.csv` has 646 800 rows = 264 times × 2450 pixels, at hours {00, 03, ..., 21}.
- For scored test hours, **t+1 and t+2 are available 100 %** and t-1 and t-2 are available 99.2 %. Only 2024-08-01 00 lacks the past hours, because of the 07-31 gap.
- Future GFS frames can therefore be used at inference.

There are no NaNs or infs in any array. DEM ranges 115-5782 m.
- The WRF grid spans lat -10.26 to -8.40 (Δ 0.027°) and lon -78.03 to -77.10 (Δ 0.027°).
- The GFS grid spans lat -7.25 to -11.25 and lon -79 to -76 at 0.25°. The WRF domain sits well inside the GFS domain.

## 2. Baselines on `val` (official metric)

Method in `p2.py`, `p5.py` and `p6.py`. Each RMSE is pooled over time, rows and columns per variable.

| Model | Score (all h) | RH | T | U | V | Score (scored h) |
|---|---|---|---|---|---|---|
| (a) hourly climatology (`trn`) | 0.000 | 17.177 | 2.010 | 2.261 | 1.946 | 0.000 |
| (b) Xi raw (bilinear GFS) | **-0.316** | 15.439 | 3.759 | 2.553 | 2.656 | – |
| (b2) Xi + per-pixel, per-hour mean bias (Y-Xi on `trn`) | 0.185 | 12.116 | 1.340 | 2.067 | 1.892 | – |
| (c1) per-pixel, per-hour OLS on Xi[4 vars] + intercept (24×2450 fits) | 0.288 | 10.511 | 1.062 | 1.861 | 1.720 | – |
| (c2) clim + per-pixel OLS of Y-anom on Xi-anom (4 vars, pooled hours) | 0.273 | 10.908 | 1.086 | 1.878 | 1.754 | – |
| (c3) same as c2 with Xi lags t-2..t (12 feats) | 0.279 | 10.823 | 1.072 | 1.869 | 1.743 | – |
| (c4) same as c2 with Xi lags t-2..t+2 (20 feats) | 0.285 | 10.728 | 1.061 | 1.853 | 1.731 | – |
| (d1) ridge on the 1-frame full GFS (17·13·4 = 884 feats) | 0.345 | 9.502 | 0.921 | 1.717 | 1.654 | – |
| (d3) ridge on the 3-frame window t-2..t (2652 feats) | 0.349 | 9.439 | 0.913 | 1.705 | 1.646 | – |
| (d5) ridge on the 5-frame window t-2..t+2 (4420 feats) | **0.355** | 9.271 | 0.897 | 1.692 | 1.641 | 0.347 |
| (d9) ridge on the 9-frame window t-4..t+4, λ = 1e4 | 0.356 | 9.197 | 0.896 | 1.694 | 1.644 | 0.349 |
| d5 with hour 00 replaced by b2 | 0.359 | 9.141 | 0.901 | 1.683 | 1.632 | 0.363 |
| **d5 with hour 00 replaced by per-pixel OLS on Xi (h = 0 only)** | **0.359** | 9.135 | 0.900 | 1.683 | 1.632 | **0.364** |
| d5 fitted per hour (24 separate ridges, λ = 3e3) | 0.327 | 9.26 | 1.079 | 1.727 | 1.659 | 0.328 |
| d5 + same-day 00 UTC GFS frame as an extra frame | 0.352 | 9.338 | 0.912 | 1.696 | 1.643 | 0.346 |
| PCR (d5, top-100 SVD comps of the window) | 0.342 | 9.472 | 0.918 | 1.724 | 1.677 | – |
| CNN baseline (starter, from the brief) | 0.338 | 9.99 | 0.97 | 1.72 | 1.61 | – |

**Ridge details**
- Features are the window minus its hourly climatology (fit set), divided by one global std per variable, then flattened.
- The target is the Y anomaly with respect to the fit-set hourly climatology, for all 9800 outputs jointly. Multi-output ridge with a shared design is identical to per-pixel ridge. Both features and targets are centred.
- λ was selected on an inner split: fit on `trn` before 06-01 and evaluate on 06-01..06-15. It came out 3e3-1e4, and the oracle λ on `val` is the same. The ridge was then refitted on all of `trn`.
- PCR with k = 20 / 50 / 100 / 200 / 400 scores 0.303 / 0.328 / 0.342 / 0.337 / 0.315 (5-frame). Truncation is worse than ridge.

**Takeaways**
- The full GFS spatial context matters: ridge beats per-pixel models by about 0.07. Future frames (t+1, t+2) add about 0.006.
- Per-hour fits overfit, with about 108 samples per hour.
- At hour 00, a per-pixel OLS reaches RH 5.60, T 0.26, U 0.20, V 0.17. The pooled ridge only reaches 9.51 / 0.79 / 0.86 / 0.84, so any model must treat lead hour 0 specially. The reason is in section 0.
- At hours 01-03, ridge is better than b2. For example at 03 UTC, ridge gets RH 8.74, U 1.76 against b2's 11.71 and 2.00.
- Ridge (d5) RMSE by hour:

| UTC hour | RH | T | U | V |
|---|---|---|---|---|
| 00 | 9.51 | 0.79 | 0.86 | 0.84 |
| 03 | 8.74 | 0.83 | 1.76 | 1.52 |
| 06 | 9.44 | 0.95 | 1.77 | 1.69 |
| 09 | 10.34 | 1.00 | 1.80 | 1.76 |
| 12 | 10.94 | 1.01 | 1.74 | 1.71 |
| 15 | 9.15 | 0.95 | 1.69 | 1.66 |
| 18 | 8.29 | 0.88 | 1.61 | 1.63 |
| 21 | 8.53 | 0.91 | 1.80 | 1.89 |

**Noise and validation reliability**
- For d5, a 500× day-block bootstrap over the 14 val days gives score mean 0.352, sd 0.020, 90 % CI [0.318, 0.383]. The denominator was recomputed on each resample.
- Per-day scores range from 0.16 (06-19) to 0.47 (06-23).
- Differences below about 0.01-0.02 on this split are not significant.
- Ridge fitted on Feb-May and evaluated on all of June scores 0.382 with a Feb-May climatology denominator. That denominator is inflated by drift (see section 3).

## 3. Seasonal drift

Method in `p3.py` and `p7.py`. Each cell is the mean / std over all pixels and times in the month.

| Source | Month | n | RH | T (K) | U | V |
|---|---|---|---|---|---|---|
| Y | 2 | 288 | 77.07/19.98 | 282.96/5.89 | 0.98/3.17 | 0.02/2.61 |
| Y | 3 | 615 | 81.16/15.73 | 283.37/5.65 | -0.35/3.09 | -0.40/2.42 |
| Y | 4 | 617 | 80.88/13.90 | 283.11/5.54 | -0.36/2.76 | -0.38/2.34 |
| Y | 5 | 719 | 71.72/18.13 | 283.16/5.62 | -0.51/2.78 | -0.38/2.54 |
| Y | 6 | 696 | 61.10/21.88 | 282.05/5.81 | -0.54/2.95 | -0.42/2.66 |
| Xi | 2 | 288 | 74.57/15.35 | 283.03/5.82 | 0.98/1.70 | 0.27/1.16 |
| Xi | 3 | 615 | 78.26/12.42 | 283.30/5.58 | -0.04/1.75 | -0.04/1.14 |
| Xi | 4 | 617 | 78.82/12.23 | 282.99/5.42 | -0.09/1.60 | -0.05/1.12 |
| Xi | 5 | 719 | 73.54/15.30 | 282.90/5.29 | -0.30/1.58 | -0.07/1.16 |
| Xi | 6 | 696 | 66.06/18.24 | 281.78/5.46 | -0.37/1.66 | -0.12/1.16 |
| Xi test | 7 | 696 | **59.85**/20.19 | 281.77/5.51 | **-1.00**/1.82 | -0.39/1.25 |
| Xi test | 8 | 96 | 61.51/17.55 | 282.14/5.22 | 0.02/1.68 | -0.21/1.35 |
| X GFS (full 17×13 grid) | 2-6 | – | 80.4 → 73.7 | 289.5 → 287.1 | 0.04 → -0.57 | 1.08 → 1.04 |
| X GFS test | 7 / 8 | – | 70.2 / 70.2 | 286.8 / 287.2 | -0.92 / -0.46 | 1.02 / 0.97 |

**How different the test X is**
- Test X mean minus the train X mean, in train-std units: RH -0.57, T -0.18, U -0.23, V -0.02. In raw units that is -9.0 %, -1.30 K, -0.43, -0.05.
- Against June only: RH -0.22, T -0.05, U -0.16, V -0.01 (raw -3.5 %, -0.34 K, -0.30, -0.03).
- Fraction of test X values outside the per-pixel train [min, max]: RH 1.5 %, **T 11.4 %**, U 0.7 %, V 0.6 %.
- Outside the per-pixel train [p1, p99]: RH 7.0 %, **T 19.8 %**, U 6.1 %, V 6.0 %, against about 2 % expected.
- The diurnal amplitude grows into the dry season. The max-min of the hourly domain-mean Xi for RH/T is 24.6/6.1 in March, 35.6/8.5 in June, 38.9/9.6 in July and 41.7/9.2 in August. For Y it is 16.6/5.3 in March and 23.4/7.4 in June. Test hours are colder at night and warmer by day, beyond the train range.

**Bias drift of Y against GFS**
- The domain mean of (Y - Xi) by month, for RH, is **+2.5, +2.9, +2.1, -1.8, -5.0** (Feb to Jun). T goes -0.08 → +0.27, U stays at about -0.2 and V at about -0.3.
- The WRF-GFS RH relation is not stationary. A static per-pixel bias correction will be off by several % RH in July.
- Monthly fits of domain-mean Y_RH = a·Xi_RH + b give a = 0.73, 0.69, 0.59, 0.69, 0.76 for Feb-Jun.

**Is the climatology biased for June?**
- Feb-May climatology evaluated on June: mean (Y - clim) is RH **-16.4**, T -1.14, U -0.31, V -0.08, and its RMSE for RH is 24.99.
- The `trn` climatology (Feb-Jun 15) evaluated on `val`: the bias is RH -7.6, T -1.27 K, U +0.05, V +0.04. The climatology is too wet and too warm for late June.
- A climatology from June 1-15 only has a val bias of RH +11.3, T -0.49, with RMSE 17.38 / 1.50 / 2.35 / 1.85. It is better for T but not for RH, because within-June variability is large.
- Linear trend of the daily domain mean, with the diurnal cycle removed, per 30 days:

| Series | Period | RH | T | U | V |
|---|---|---|---|---|---|
| Y | Feb-Jun | -5.2 | -0.30 | -0.21 | -0.06 |
| Y | Apr-Jun | -8.4 | -0.53 | -0.06 | -0.02 |
| Xi | Feb-Jun | -2.9 | -0.37 | -0.21 | -0.05 |
| Xi | Apr-Jun | -5.5 | -0.57 | -0.10 | -0.02 |
| Xi test | Jul-Aug | -7.8 | +0.03 | -0.24 | -0.27 |

- The ridge val bias (pred - Y) is RH -3.4, T +0.19, U +0.03, V -0.11. It is much smaller than the climatology's bias of +7.6 / +1.27. The GFS-driven model tracks the drift.
- The Kaggle denominator is the "hourly climatology" RMSE on test. If that climatology comes from Feb-Jun train, it will be strongly biased in July, with RH 10-15 % too wet. That inflates the denominators and makes test scores look higher than `val`. This is an assumption: the organisers' climatology source is unknown.

## 4. Error structure

Method in `p3.py`. Per-pixel RMSE is taken over `val` times, and its correlation with DEM is computed across the 2450 pixels.

**By UTC hour (val RMSE: RH / T / U / V)**

| Hour | Climatology | Xi raw | Xi + bias (b2) |
|---|---|---|---|
| 00 | **12.5 / 1.56 / 0.90 / 0.51** | 7.9 / 2.40 / 0.37 / 0.29 | **5.8 / 0.36 / 0.25 / 0.19** |
| 03 | 15.5 / 1.91 / 2.16 / 1.69 | – | 11.7 / 1.19 / 2.00 / 1.61 |
| 06 | 15.3 / 2.03 / 2.25 / 2.00 | – | – |
| 09 | – | – | 14.0 / 1.49 / 2.24 / 2.05 |
| 12 | 16.5 / 2.33 / 2.33 / 2.05 | 18.8 / 3.56 / 2.68 / 2.70 | 14.7 / 1.33 / 2.24 / 2.04 |
| 17 | – | – | 10.3 / 1.39 / 2.00 / 1.86 |
| 18 | 19.7 / 2.05 / 2.39 / 1.97 | – | – |
| 20 | 21.4 (RH max) | – | – |
| 21 | 21.4 / 1.95 / 2.53 / 2.28 | 14.6 / 4.04 / 2.96 / 3.37 | 12.1 / 1.47 / 2.22 / 2.25 |
| 22 | – | – | 12.5 / 1.42 / 2.24 / **2.30** |

- **Climatology** RH error peaks in the afternoon (20-21 UTC = 15-16 local) at 21.4. Wind error is lowest at 00 and roughly 2.2-2.5 for the rest of the day.
- **Xi raw** T error is a lapse-rate effect, see the DEM paragraph below.
- **Xi + bias (b2)** wind error rises within 3 h to about 2.0 for U and about 1.6 for V, and V peaks at 21-22 UTC. RH has a second hump at 09-12 UTC (night).

**By pixel and elevation**

DEM quintile edges are 115 / 2612 / 3454 / 4016 / 4367 / 5782 m. The west of the domain is low and the east high: the mean of column 0 is 1914 m and the mean of the last column is 3909 m.

| Model | RH | T | U | V |
|---|---|---|---|---|
| Climatology, per-pixel RMSE min/median/max | 5.0 / 15.7 / 37.8 | 1.0 / 1.8 / 4.8 | 0.6 / 1.9 / **8.5** | 0.7 / 1.6 / **8.1** |
| Climatology, corr(RMSE, DEM) | -0.07 | -0.49 | +0.25 | -0.02 |
| Xi raw, per-pixel RMSE median | 13.3 | 2.5 | 2.1 | 2.0 |
| Xi + bias, per-pixel RMSE median | 11.0 | 1.07 | 1.67 | 1.54 |

- RMSE by DEM quintile, low to high, for the climatology:
  - RH 20.1, 17.9, 15.3, 15.3, 16.8.
  - T 2.68, 1.68, 1.79, 1.87, 1.86. The low western slopes and coast are worst.
  - U 2.05, 2.17, 2.13, 2.28, **2.63**. The highest terrain is worst.
- RMSE by DEM quintile for Xi + bias:
  - T 1.85, 1.35, 1.12, 1.11, 1.11.
  - U 1.98, 2.16, 2.01, 2.00, 2.18.
  - V 2.04, 2.10, 1.79, 1.71, 1.80.
- The mean bias of Xi raw minus Y in T, by quintile, is -1.9, -2.2, -0.2, +0.9, +2.3 K, with slope ≈ **+1.1 K/km**. GFS is too cold low down and too warm high up, a smoothed-topography effect. The RH bias has the opposite sign: +7.0, +8.6, +1.8, -1.4, -3.3.
- The worst 5 % of pixels for U (Xi + bias) have a mean DEM of 3720 m, against a domain mean of 3457 m, and lie in columns 0-19. The worst 5 % for V have a mean DEM of 3079 m.
- The per-pixel anomaly std of Y, min/median/max, is:
  - U 0.57 / 1.92 / 7.36, with corr to DEM +0.46. High ridges are gusty.
  - T 0.93 / 1.34 / 3.23, with corr to DEM -0.58.
- A few pixels have wind RMSE about 8 m/s. They have heavy tails: Y |wind| reaches 26.9 m/s, while the p99.9 is 13.7.

**Correlation of WRF with GFS, per pixel (all train)**

| Var | Raw corr p10 / median / p90 | Anomaly corr p10 / median / p90 | Anomaly corr min | corr(anomaly corr, DEM) | Share of pixels with anomaly corr < 0.3 |
|---|---|---|---|---|---|
| RH | 0.52 / 0.75 / 0.86 | 0.62 / 0.71 / 0.85 | – | – | 0.1 % |
| T | 0.71 / 0.91 / 0.95 | 0.55 / 0.72 / 0.79 | -0.49 | – | 4.6 % |
| U | 0.34 / 0.64 / 0.81 | **0.09 / 0.44 / 0.78** | -0.30 | +0.42 | 31 % |
| V | 0.02 / 0.45 / 0.72 | **0.04 / 0.24 / 0.53** | -0.25 | +0.25 | **60 %** |

- For U, wind at high pixels follows GFS better than in the valleys.
- The cross terms are weak: the median correlation of Y_U with Xi_V is 0.17, and of Y_V with Xi_U is 0.10.
- The std ratio Y/Xi (per-pixel median) is U 1.81 and V 2.37. WRF wind is much more variable, so local terrain-channelled flow is not resolved by GFS.

## 5. EOF/PCA of Y anomalies

Method in `p4.py`. SVD per variable of the (time × 2450) anomaly matrix, with anomalies taken against the hourly climatology of all train.

| Var | k for 90 / 95 / 99 % | Variance explained by k = 1 / 5 / 10 / 20 / 50 |
|---|---|---|
| RH | 20 / 64 / 367 | 0.59 / 0.81 / 0.86 / 0.90 / 0.94 |
| T | 42 / 135 / 630 | 0.41 / 0.76 / 0.82 / 0.86 / 0.91 |
| U | 109 / 216 / 592 | 0.37 / 0.56 / 0.64 / 0.72 / 0.83 |
| V | 162 / 290 / 685 | 0.13 / 0.38 / 0.50 / 0.60 / 0.75 |
| Joint, standardised per variable | 185 / 407 / 1196 | – |

**Out-of-sample floor.** `val` anomalies were projected onto the top-k `trn` EOFs; the residual RMSE is the best a perfect rank-k head could reach.

| Var | k = 5 | 10 | 20 | 50 | 100 | 200 | Total anomaly RMSE |
|---|---|---|---|---|---|---|---|
| RH | 7.47 | 6.05 | 5.07 | 3.96 | 3.25 | 2.56 | 17.18 |
| T | 0.79 | 0.69 | 0.60 | 0.49 | 0.42 | 0.35 | 2.01 |
| U | 1.60 | 1.43 | 1.28 | 1.03 | 0.83 | 0.63 | 2.26 |
| V | 1.51 | 1.34 | 1.21 | 0.98 | 0.80 | 0.61 | 1.95 |

Implications:
- A low-rank head with k ≥ 50-100 per variable would not limit the current models, whose RMSE is about 9.3 / 0.9 / 1.7 / 1.6.
- With k = 5-10, the wind floor (1.3-1.6) is near the current errors, so it is risky.
- For RH and T a k ≈ 20-50 head is a plausible regulariser. For U and V use k ≥ 100, or none.

## 6. Other observations

- **Ranges and units are sane.**
  - RH in Y is 0-100 (no values above 100, about 1e-5 below 1 %). RH in X is 6-100.
  - T in Y is 259-302 K, X train 263.6-308.9 K, X test 263.5-**309.9** K. The test exceeds the train maximum.
  - Wind in Y runs from -19.8 to 26.9, but GFS only from -8.4 to 10.6.
  - No constant pixels (std < 1e-4) in X or Y, and no exactly repeated consecutive frames.
- **Extreme frames.**
  - 2024-02-20 and 02-21 around 21 UTC carry the largest wind anomalies: the domain-mean U anomaly is +6σ and V is +7σ. This may be an outlier event worth down-weighting or inspecting.
  - Driest RH: 2024-06-01 10-12 UTC (-3.4σ). Coldest T: 2024-06-20 14-16 UTC (-3σ). Both are plausible synoptic events.
- **Temporal structure of X.** The second difference of X shows no 3-hourly interpolation artefact. Kinks appear at 11-13 UTC (sunrise, local 06-08) and at 22-00 UTC. GFS looks hourly and is not linearly interpolated.
  - GFS spatial second differences along lon/lat show no odd/even pattern, so the 0.25° data is native.
- **Y discontinuity at 23→00 UTC.** The WRF run restarts every day (see section 0).
  - Implication: windows that cross 00 UTC mix two WRF runs. Y at hour 23 and Y at 00 of the next day are not continuous.
  - Lead hour (= UTC hour) is a first-class feature. Hour 00 is nearly deterministic from GFS.
- **Lag correlation.** Median per-pixel anomaly correlation of Xi(t+k) with Y(t):

| k | RH | T | U | V |
|---|---|---|---|---|
| -6 | 0.58 | 0.39 | 0.31 | 0.12 |
| -3 | 0.65 | 0.59 | 0.36 | 0.17 |
| -1 | 0.70 | 0.70 | 0.41 | 0.22 |
| 0 | 0.71 | 0.72 | 0.44 | 0.24 |
| +1 | **0.72** | 0.69 | 0.43 | 0.23 |
| +2 | 0.72 | 0.63 | 0.41 | 0.20 |
| +3 | 0.71 | 0.56 | 0.39 | 0.18 |
| +6 | 0.65 | 0.36 | 0.32 | 0.12 |

  - Correlation peaks at k = 0, except RH, which peaks at k = +1/+2. That supports using future frames, which test provides.
- **Persistence of Y anomalies** (median per pixel):

| Lag | RH | T | U | V |
|---|---|---|---|---|
| 1 h | 0.92 | 0.86 | 0.74 | 0.71 |
| 3 h | 0.79 | 0.66 | 0.46 | 0.38 |
| 24 h | 0.64 | 0.60 | 0.39 | 0.28 |

- **Adding the same-day 00 UTC GFS frame** (the WRF initial condition) to the ridge did not help: 0.352 against 0.354.
- **The test gap on 2024-07-31 is a whole day.** On 08-01 00 UTC the windows fall back to t, which is the starter's behaviour.

## Suggested next steps (not executed)

1. Use ridge (d5/d9) plus a per-pixel OLS at hour 00 as a strong cheap baseline, about 0.36 (0.364 on scored hours).
2. Give the CNN a residual-on-ridge or lead-hour-aware head, and make hour 00 GFS-anchored.
3. Add t+1/t+2 frames.
4. For drift robustness, predict anomalies relative to a GFS-conditioned baseline rather than to the Feb-Jun climatology. The RH bias changes by 7-8 % across months, and the test is drier and has a larger diurnal amplitude than any train month.
5. Validate also on "fit Feb-May → June" to mimic extrapolation into a new season.
