# Reference paper (Carhuancho et al., 2025) and related Andes/Peru downscaling work

Source-access note (read first):
- The full text of the journal article (ScienceDirect, DOI 10.1016/j.aiig.2025.100143) could NOT be read. ScienceDirect served a CAPTCHA to both automated fetches and the browser, and the Elsevier full-text API requires a key. Only the title, authors, abstract, highlights and keywords were obtained (Wayback snapshot of 2025-08-02, Crossref, OpenAlex).
- The PUCP undergraduate thesis by the paper's first author, advised by the paper's second author, WAS read in full (PDF from the PUCP DSpace API). Its title is "Desarrollo de un modelo de predicción espaciotemporal de variables atmosféricas en zonas de glaciares usando redes neuronales artificiales" (Christian Andre Carhuancho Rodriguez; advisor Dr. Edwin Rafael Villanueva Talavera; Lima, 2026; handle 20.500.12404/33909). It describes the same task: GFS to WRF over the Cordillera Blanca, a ConvLSTM, four variables (T, RH, U, V), and the same three subregions (coast, mountain, jungle). Its code listings use exactly the hackathon's grid shapes: input (3, 17, 13, 4) and output 70 x 35. Almost all the architectural detail below comes from the thesis. It is very likely, but not verified, that the paper reports the same or a close version.
- Thesis links: [Thesis PDF (PUCP DSpace API)](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content); [Handle](http://hdl.handle.net/20.500.12404/33909). The `tesis.pucp.edu.pe/bitstreams/.../download` URL and `cris.pucp.edu.pe` sit behind the Anubis bot wall, but the `/server/api/core/bitstreams/<id>/content` route serves the PDF directly.

## Q1. Exact architecture, inputs, DEM use, temporal window, loss, normalization, optimizer, epochs

### Takeaway
The model is a "dual-input" Keras ConvLSTM2D network. Main input: GFS (3 hourly steps x 17 x 13 x 4 vars). Second input: an SRTM DEM (100 x 100 x 1) processed by a small CNN, resized to 70 x 35 and tiled over time. The GFS branch is upsampled inside the network (ConvLSTM, UpSampling2D x2 twice, Conv2D, crop, Resizing(70,35)). The two branches are concatenated and passed through two more ConvLSTM2D layers. A Conv3D head then outputs 4 variables for t, t+1 and t+2. Training uses MSE loss, Adam with lr about 0.0102 (random search), batch 64, up to 2000 epochs, early stopping with patience 200, no shuffling, and tiny filter counts (8/8/16), with about 1.12 M parameters.

### Cited Findings
**Paper-level facts (journal article metadata only)**
- Authors: Christian Carhuancho and Edwin Villanueva (affiliation a), and Christian Yarlequé, Romel Erick Principe and Marcia Castromonte (affiliations b/c). OpenAlex lists all five under Pontificia Universidad Católica del Perú. The funder is PUCP. Published Dec 2025, vol. 6, issue 2, article 100143, CC-BY 4.0 — [Crossref](https://api.crossref.org/works/10.1016/j.aiig.2025.100143); [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.aiig.2025.100143)
- The paper's highlights say: "The model, based on ConvLSTM, predicts temperature, humidity, and wind accurately". "It runs up to 18× faster than WRF with lower memory and storage needs". It shows promising accuracy across regions with varied topography and climate — [ScienceDirect page, Wayback snapshot 2025-08-02](http://web.archive.org/web/20250802063335/https://www.sciencedirect.com/science/article/pii/S2666544125000395)
- The abstract claims "higher downscaling performance for the four target weather variables studied (temperature, relative humidity, zonal and meridional wind) over coastal, mountain, and jungle regions". Keywords include "Deep learning models" and "RNN models" — [Wayback snapshot](http://web.archive.org/web/20250802063335/https://www.sciencedirect.com/science/article/pii/S2666544125000395)

**Data pipeline (thesis)**
- WRF was run hourly, day by day, from 08/11/2023 to 06/08/2024 (11 months). Domain D1 is described as 15 km and D2 as 3 km. D2 is the study area, split into western (R1), central (R2) and eastern (R3) subregions — [Thesis, pp. 40-41](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- WRF namelist example shown in the thesis (dated 14/09/2022): max_dom = 2, e_we = 43/19, e_sn = 113/37, e_vert = 45, p_top = 5000 Pa, dx = 18000/6000 m, parent_grid_ratio = 3, time_step = 60 s, physics_suite = 'tropical', cu_physics = 0 in both domains, radt = 15, gwd_opt = 1, damp_opt = 3, zdamp = 5000, non_hydrostatic, spec_bdy_width = 5, interval_seconds = 3600, history_interval = 60. The text says physics and dynamics were kept at their default values — [Thesis, Fig. 3, pp. 37-40](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- GFS input is cropped to the study area plus an extra margin of about ±1.1° (~125 km) N-S and E-W, "to preserve spatial continuity and reduce overfitting risk". Preliminary baseline tests improved with this extended zone. GFS is reorganised into a regular 17 rows (lat) x 13 cols (lon) matrix at 0.25° (~27 km) — [Thesis, pp. 42-43](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- The text says WRF output matrices are 36 rows x 18 cols and cover exactly the study region. However, all code listings resize or reshape the output to (70, 35), and the encoder-decoder Dense layer has 9800 = 70*35*4 units — [Thesis, pp. 43, 49, 56-58](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- DEM: SRTM at 30 m. A baseline comparison found SRTM "significantly superior" to the elevation field shipped in GFS, so SRTM was adopted. The DEM covers the Cordillera Blanca and adjacent areas — [Thesis, pp. 43-44](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Storage format: one folder per day (YYYYMMDD) holding 24 pairs of `YYYYMMDDHH_GFS.npy` / `YYYYMMDDHH_WRF.npy` — [Thesis, Fig. 6, pp. 44-45](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- GFS provides 15 candidate surface variables: T2m, RH2m, U10, V10, sp, vis, gust, fsr (roughness), lsm, prate, csnow, crain, cape, cin and SUNSD. WRF targets are T, RH, U and V — [Thesis, Table 6, pp. 45-46](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Split: of the 154 available days, the last 5 days are the test set, the previous 5 days the validation set, and the rest training — [Thesis, p. 46](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)

**Temporal window (thesis)**
- Samples are built with a 1-hour stride sliding window. Inputs are 3 steps (t-2, t-1, t) and outputs are 3 steps (t, t+1, t+2) of WRF. Five time points span each sample. A larger window was rejected because it reduces the sample count with less than one year of data — [Thesis, Fig. 9, pp. 49-50](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)

**Predictor selection (thesis)**
- Seven GFS variable groups (G1-G7, from all 15 down to the 4 base variables) were tested with a base ConvLSTM: 100 epochs, batch 32, 6 days training and 1 day validation, early stopping patience 20, 50 independent runs per group. G2 (T, RH, U, V only) gave the lowest mean validation RMSE and the smallest IQR, so only those 4 were used — [Thesis, Table 7, Fig. 12, pp. 53-55](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)

**ConvLSTM baseline code (thesis, Fig. 13, verbatim structure)**
- `main_input` (3, 17, 13, 4), then: ConvLSTM2D(8, 3x3, same, relu, return_sequences), BatchNorm, TimeDistributed UpSampling2D(2,2); ConvLSTM2D(8), BatchNorm, UpSampling2D(2,2); TimeDistributed Conv2D(8, 3x3, relu); Cropping2D((0,0),(0,17)); Resizing(70, 35).
- `elevation_input` (100, 100, 1), then: Conv2D(8) and MaxPool2, Conv2D(8) and MaxPool2, Conv2D(64), UpSampling x2 twice, Conv2D(8), Cropping2D(15,15), Resizing(70,35), then expand and tile across the 3 time steps.
- The branches are concatenated on channels, followed by ConvLSTM2D(8)+BN twice and the output Conv3D(4 filters, 3x3x3, linear, same), giving (3, 70, 35, 4) — [Thesis, pp. 55-57](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)

**Encoder-decoder comparison model (thesis, Fig. 14)**
- TimeDistributed Conv2D(16, 2x2, selu, L2) + BN three times, then Flatten. The DEM branch is Conv(16)+MaxPool twice, Conv(16), Flatten. Then LSTM(32, tanh, dropout 0.02, recurrent_dropout 0.3), Dense(256, tanh), concatenation with the DEM features, RepeatVector(3), LSTM(32), TimeDistributed Dense(9800) and Reshape(70, 35, 4) — [Thesis, pp. 57-58](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)

**Training settings (thesis, Table 8)**
- Loss: MSE. Max epochs: 2000. Batch: 64. Shuffle: False ("because we work with temporal data"). EarlyStopping patience = 200 with restore_best_weights = True, plus ModelCheckpoint on best val loss — [Thesis, pp. 60-61](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Hyperparameter tuning used a Keras Tuner random search. Filters for main/elev/combined in {8, 16, 32, 64}; LSTM dropout and recurrent dropout in [0, 0.5]; Adam learning rate in [1e-4, 1e-2] — [Thesis, Table 12, pp. 68-69](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Best configuration: filters main = 8, elev = 8, combined = 16; dropout = 0, recurrent dropout = 0; lr = 0.010154; batch = 64; val_loss = 1.613. Models with 32-64 filters did worse (val_loss > 2.7). Every top-5 configuration had zero dropout — [Thesis, Table 13, pp. 70-71](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Software and hardware: TensorFlow 2.13.1, Keras 2.3.1 (as written), Python 3.10.12, NVIDIA RTX A5500, Threadripper PRO 5955WX. Weights & Biases is listed as a tool — [Thesis, Table 15, p. 74-75 and objectives table](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- No explicit input or target normalization (min-max or z-score) is described anywhere in the thesis. Only BatchNormalization layers inside the network appear — [Thesis (searched full text)](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)

### Inferences
- The hackathon data almost certainly comes from this pipeline. The GFS 17 x 13 grid with an extended margin, the 70 x 35 WRF grid, the 4 variables and the 3-hour GFS window all match the thesis code exactly. The WRF run period (Nov 2023 to 6 Aug 2024) also contains the hackathon's Feb-Jun train and Jul-Aug test windows. Because the GFS grid includes a ~1.1° buffer, the WRF domain lies inside the GFS grid. Cropping or aligning the GFS sub-window that overlaps the WRF domain (plus context) is worth getting right.
- The 36 x 18 versus 70 x 35 discrepancy, together with the namelist example's 18/6 km, suggests an older 6 km configuration (19 x 37 staggered, i.e. 18 x 36 mass points, about 108 x 216 km). The final 3 km grid, 70 x 35 (about 105 x 210 km), covers roughly the same footprint. This is inference only.
- The reference model is very small (8-16 filters) and learns upsampling with UpSampling2D, crop and Resizing, not with interpolation outside the network. A modern recipe should beat it comfortably on 2,935 hours: a U-Net or residual network on bilinearly or bicubically interpolated GFS plus a high-resolution DEM and derived terrain features, with per-variable standardisation, predicting residuals over interpolated GFS or climatology.
- The finding that "extra GFS variables hurt" came from 6 training days and 1 validation day, so it is weak evidence. It is irrelevant anyway if the hackathon only ships T, RH, U and V.
- The t+1 and t+2 outputs are a forecasting add-on. The hackathon apparently needs only the current hour from a 3-hour GFS window, so the multi-horizon head is unnecessary. The t-2..t context is the transferable piece.
- shuffle=False combined with patience 200 and lr ~0.01 is an unusual recipe. Shuffling across samples is normally safe for training when validation is a separate time block.

### Gaps
- The journal paper's own methods section, tables and figures could not be read (CAPTCHA). Whether the paper uses the same 154-day split, tuned hyperparameters and Table 14 numbers is unverified.
- The thesis gives no explicit normalization scheme, no interpolation of GFS outside the network, and no hour-of-day or land-cover features.

## Q2. Per-variable results, hardest variables/regions/hours, baselines

### Takeaway
On the 5-day test set, the tuned ConvLSTM had RMSE of about 13-20 % for RH, 0.35-0.89 K for T, 1.4-2.9 m/s for U and 0.3-3.3 m/s for V, depending on region and step. The central mountain region R2 was worst, especially for wind. The only comparisons are against WRF itself (the target) and an LSTM encoder-decoder; there is no interpolation or climatology baseline. No hour-of-day or night-versus-day analysis was found.

### Cited Findings
- Sub-regions: R1 western, 48-3798 m (coast and low sierra); R2 central, 891-6688 m (highest peaks); R3 eastern, 1644-4652 m (toward the Amazon). The thesis abstract cites peaks up to 6768 m. The paper abstract says "6500 m" — [Thesis, pp. 59-60, abstract](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content); [Paper abstract](http://web.archive.org/web/20250802063335/https://www.sciencedirect.com/science/article/pii/S2666544125000395)
- Test RMSE of the tuned ConvLSTM (Table 14), in RH % / T K / U m/s / V m/s for t, t+1, t+2:
  - R1: RH 18.09 / 16.71 / 16.42; T 0.35 / 0.46 / 0.85; U 1.40 / 1.37 / 1.36; V 0.52 / 3.31 / 0.54
  - R2: RH 15.78 / 19.97 / 13.35; T 0.68 / 0.41 / 0.89; U 2.61 / 2.86 / 1.41; V 1.58 / 1.97 / 0.30
  - R3: RH 17.65 / 17.42 / 15.85; T 0.44 / 0.45 / 0.85; U 1.72 / 1.77 / 1.37; V 0.85 / 3.09 / 0.50
  - Source: [Thesis, Table 14, p. 73](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Validation RMSE of the tuned model at step t, which is much lower than test for RH and wind: RH 4.49 / 7.11 / 5.13 and U 0.04 / 0.10 / 0.06 for R1 / R2 / R3 — [Thesis, Table 14](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Baseline (untuned) validation RMSE at step t:
  - ConvLSTM: RH 26.78 / 21.26 / 25.91; T 2.76 / 3.92 / 2.99; U 3.91 / 3.03 / 3.77; V 3.41 / 3.28 / 3.39
  - Encoder-decoder: RH 34.76 / 32.46 / 34.37; T 2.92 / 3.91 / 3.11
  - ConvLSTM generalised better, especially for T, U and V, and reproduced terrain shape better in its maps. The encoder-decoder gave diffuse relief — [Thesis, Tables 9-10, pp. 61-62](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Model comparison: 25 runs per architecture. Total RMSE of the best epoch per run was about 0.932-0.981 for ConvLSTM and 0.956-0.977 for the encoder-decoder, likely in a normalized or combined unit (not stated). Mann-Whitney U = 70.0, p = 1.33e-6, so ConvLSTM was significantly better — [Thesis, Table 11, pp. 64-67](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Regional explanation: R1 (coast) was most accurate thanks to a stable atmosphere (cold upwelling SST, SE Pacific anticyclone, low-level inversion). R2 (mountains) had higher RMSE, "particularly for wind components", due to steep gradients, microclimates and easterlies interacting with the Andes. R3 was low because of coherent Amazon moisture transport — [Thesis, pp. 73-74](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- RMSE "showed an increasing trend with the time horizon", as expected for the forecast steps. Future work proposed: weighted loss or multi-scale approaches that give more importance to mountainous R2, bias correction with stations, and multi-year data — [Thesis, Ch. 5, pp. 77-79](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Computational cost (tuned ConvLSTM vs WRF):
  - Model: 13 MB; 1,121,752 params; 125,400,576 FLOPs; training 179.15 s; peak training memory 434.45 MB.
  - Inference for 1 simulated day: 0.08 s vs 386 s for WRF; 300 vs 0.06 predictions/s.
  - WRF program size 2.306 GB plus 29 GB required.
  - The thesis claims about 5000× faster prediction, while the paper's highlight says "up to 18× faster" (conflict noted) — [Thesis, Table 16, pp. 75-77](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content); [Paper highlights](http://web.archive.org/web/20250802063335/https://www.sciencedirect.com/science/article/pii/S2666544125000395)

### Inferences
- RH is by far the hardest variable in absolute terms (test RMSE 13-20 %). Validation and test differ greatly (RH 4-7 % on validation vs 16-18 % on test), which points to strong distribution shift between consecutive 5-day blocks: seasonality or regime change at the end of the period. For the hackathon, with Feb-Jun training (wet-to-dry transition) and Jul-Aug test (dry season), expect a similar shift. RH and wind are likely where the normalized-RMSE metric is lost or won. Strategies that help with shift include climatology anchoring, residual learning on GFS, and seasonal or diurnal features.
- Relative to the hackathon metric (RMSE divided by the RMSE of hourly climatology), T is probably the easiest to beat climatology on, because the GFS signal is strong and lapse-rate-driven. Mountain wind (R2) is probably hardest.
- The thesis sets no simple baseline such as bilinear GFS, so we cannot know how much skill the ConvLSTM adds over interpolation. Our own baselines (interpolation, interpolation plus lapse-rate correction, hourly climatology) must be built from scratch.

### Gaps
- No hour-of-day or nighttime error breakdown was found in the thesis. The paper may contain one (unverified).
- The paper's per-variable metrics (possibly R², MAE or bias) could not be read.
- The unit of the "total RMSE" in Table 11 (about 0.93-0.98) is not explained.

## Q3. Code, supplementary material, follow-ups by the same authors

### Takeaway
No public code repository URL was found. The thesis lists "Repositorio en GitHub" as a verification deliverable but gives no link, and the code appears only as listings inside the thesis. The only follow-up found is the 2026 PUCP thesis itself. The paper has 2 citations, neither from the same group.

### Cited Findings
- The thesis objectives table lists the "Código fuente de implementación del flujo de entrenamiento" with the verification medium "Repositorio en GitHub" and tools Python, TensorFlow Keras and Weights & Biases. No URL is given; the only GitHub reference is to github.com/about — [Thesis, objectives table, p. ~10 and refs](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Thesis metadata: deposited 2026-05-13; degree Ingeniero Informático; subjects include "Aprendizaje profundo" and "Metereología--Modelos de simulación" — [PUCP DSpace item API](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b)
- Citing works (OpenAlex/Semantic Scholar, Nov 2026): "Climate Data-Driven Risk and Impact Assessment for Tamil Nadu Using Deep Learning" (IEEE ICIETSD 2026) and "On the status of atmospheric chemistry in Latin America and the Caribbean" (Elementa 2026) — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.aiig.2025.100143); [OpenAlex](https://api.openalex.org/works?filter=cites:W4412463078)
- Author ORCIDs: Carhuancho 0009-0007-6917-2686, Villanueva 0000-0002-6540-1230, Yarlequé 0000-0003-1798-6526, Castromonte 0009-0004-2875-5445 — [Crossref](https://api.crossref.org/works/10.1016/j.aiig.2025.100143)

### Inferences
- The thesis's WRF section also discusses pollutant dispersion, and one passage says WRF outputs were used "to represent the distribution of particulate matter". This suggests the WRF setup was inherited from an air-quality project at PUCP; Yarlequé, Principe and Castromonte are likely the WRF/atmospheric co-authors. This is inference.

### Gaps
- A GitHub search for a public repo was attempted only briefly, with no hit. A dedicated search by author handle was not done.
- No supplementary material for the paper could be checked (paywall-like CAPTCHA).

## Q4. Related Andes/Peru downscaling and WRF work suggesting useful predictors

### Takeaway
No other deep-learning WRF emulator for Peru was found. The most relevant related work is:
- a bias-corrected 4 km WRF dataset for the Rio Santa (Cordillera Blanca) and Vilcanota basins,
- PISCOt v1.2, Peru's gridded temperature product, whose predictors are elevation, MODIS LST, lat/lon and a topographic dissection index,
- an Andes modelling review stressing that grids under 6 km and an unsmoothed SRTM DEM matter for slope and valley winds,
- general CNN wind-downscaling work using topography, land-sea mask and roughness as static predictors.

### Cited Findings
- Potter et al. (2023), npj Climate and Atmospheric Science 6:96: WRF at 4 km over the Rio Santa basin (Cordillera Blanca) and Vilcanota-Urubamba, 1980-2018. Precipitation and temperature were bias-corrected with 35 precipitation and 26 temperature stations in the Rio Santa domain. Warming is about 0.016 °C/yr in the Rio Santa. Data are archived at NERC EIDC — [npj PDF](https://www.nature.com/articles/s41612-023-00409-z.pdf); [EGU21-8669 abstract](https://meetingorganizer.copernicus.org/EGU21/EGU21-8669.html)
- EGU21-8669 (Potter, Orr, Fyffe, ... Pellicciotti): in the Cordillera Blanca, precipitation "mostly increases with elevation and distance upstream" — [EGU21-8669](https://meetingorganizer.copernicus.org/EGU21/EGU21-8669.html)
- PISCOt v1.2 (Huerta et al., 2023, Scientific Data 10:847): daily Tmax/Tmin for Peru at 0.01° (~1 km), 1981-2020. Predictors: MODIS LST, elevation, latitude, longitude and a topographic dissection index (regression kriging and GWR kriging). Daily cross-validation MAE is 1.36 °C (Tmax) and 1.11 °C (Tmin). The authors advise caution at high elevations. Code is at GitHub adrHuerta/PISCOt_v1-2 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692097)
- Junquas et al. (2024), Frontiers in Earth Science review of Andes atmospheric modelling:
  - Grid spacing "below 6 km" is needed for slope flows, mountain-valley winds and organized deep convection, and 1 km for slope and valley processes in the eastern Ecuadorian Andes.
  - SRTM topography outperformed the default USGS DEM, and a non-smoothed SRTM improved WRF precipitation in an Ecuadorian glacier region.
  - Surface temperature is overestimated over parts of the high Andes.
  - Source: [Frontiers](https://frontiersin.org/articles/10.3389/feart.2024.1427837/full)
- Thesis citations on Andean predictability: Aliaga-Nestares et al. (2023, Weather and Forecasting) on coastal stability and inversions; Chimborazo, Minder & Vuille (2022, J. Climate) on elevation-dependent warming in the tropical Andes; Martinez et al. (2024) on eastern-Andes hydroclimate — [Thesis references](https://tesis.pucp.edu.pe/server/api/core/bitstreams/5a52c12e-561b-4c2e-8621-68d6fc44151b/content)
- Höhlein et al. (2020), Meteorological Applications 27:e1961: CNN wind downscaling from ERA5 (31 km) to HRES (9 km) over the Alps. Four architectures were compared with a multi-linear regression baseline, and the U-Net-based DeepRU "infers situation-dependent wind structures". Tested predictors were geopotential and roughness (atmospheric) and land-sea mask and topography (static high-resolution fields). Inference takes under 10 ms — [arXiv 2008.12257](https://arxiv.org/abs/2008.12257)
- Sha et al. (2020, JAMC Part II, with Part I on 2 m temperature): a UNet downscaling from 0.25° to 4 km in complex terrain (western North America) with high-resolution elevation as input — [JAMC](https://journals.ametsoc.org/view/journals/apme/59/12/jamc-d-20-0058.1.xml)
- A SENAMHI EGU26 abstract evaluates a WRF configuration forced by CMIP6 (dynamical, not deep learning). No SENAMHI deep-learning emulator was found — [EGU26-13236](https://meetingorganizer.copernicus.org/EGU26/EGU26-13236.html?pdf)

### Inferences
- Predictors worth adding beyond the reference model's raw DEM:
  - high-resolution elevation, and the elevation difference between the WRF cell and the GFS-interpolated orography (lapse-rate signal for T and RH);
  - slope, aspect, a topographic dissection or TPI-like index (as used by PISCOt);
  - lat/lon coordinates;
  - land-sea mask and distance to coast (R1 coastal regime);
  - roughness or land cover proxies (for wind);
  - hour-of-day and day-of-year sin/cos (diurnal slope and valley winds and the coastal inversion);
  - a per-pixel hourly climatology computed from training WRF (aligned with the metric's denominator).
- Using an unsmoothed SRTM-like DEM at native resolution and pooling to 3 km (mean, std and max per cell) is consistent with the review's finding that topography detail matters in the Andes.

### Gaps
- The npj full text (WRF physics, wind and RH validation) was not read: the nature.com HTML redirected to a login page. Only the abstract-level facts are recorded.
- No deep-learning downscaling study specifically over Peru or the Cordillera Blanca, other than the Carhuancho work, was found in these searches.
