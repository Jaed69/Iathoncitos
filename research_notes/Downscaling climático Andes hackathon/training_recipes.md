# Training recipes for small-data DL weather downscaling under a seasonal train/test shift (GFS 27 km -> WRF 3 km, Cordillera Blanca) + rule compliance

Scope note: web evidence came from primary papers and docs. Where no web source existed, findings come from inspecting the competition's own files in the repo, cited as local paths: `data/*.npz`, `train/starter_notebook.ipynb`, `README.md`, `REPORTE_PRODUCTO.md`. These local findings are facts about this dataset, not literature.

### Dataset facts measured locally (shared context for all sections)
- Train: X (2935, 17, 13, 4), Y (2935, 70, 35, 4). Test: X (792, 17, 13, 4). The vars are RH, T, U, V. Static data has the DEM (70x35) and lat/lon for both grids. — [local: data/train.npz, data/test.npz, data/static.npz](/home/luciel/Projects/personal/Iathoncitos/data/)
- The train set has 13 gaps longer than 1 h. The largest are 2024-03-20 22h -> 03-26 00h (about 5 days), 2024-04-23 23h -> 04-28 00h (about 4 days), 2024-05-30 23h -> 06-01 00h and 2024-06-21 23h -> 06-23 00h. The rest are a few hours each. — [local: data/train.npz](/home/luciel/Projects/personal/Iathoncitos/data/train.npz)
- The test set is hourly from 2024-07-02 00h to 2024-08-04 23h. Its only gap is 2024-07-30 23h -> 2024-08-01 00h (July 31 is missing). That gives 696 July hours and 96 August hours. Kaggle scores only every 3 h (00, 03, …, 21 UTC), but the hours in between are present in test X. — [local: data/test.npz](/home/luciel/Projects/personal/Iathoncitos/data/test.npz); [local: train/starter_notebook.ipynb](/home/luciel/Projects/personal/Iathoncitos/train/starter_notebook.ipynb)
- **The seasonal drift is measurable and continues into the test months.** Domain-mean GFS input by month:
  - RH: Feb 80.4, Mar 81.8, Apr 82.1, May 79.5, Jun 73.7, **Jul 70.2**, **Aug 70.2**
  - T (K): 289.5, 289.3, 288.8, 288.1, 287.1, **286.8**, 287.2
  - U: 0.04, -0.36, -0.44, -0.57, -0.57, **-0.92**, -0.46
  - V: about 1.0 throughout

  Domain-mean WRF target RH: Feb 77.1, Mar 81.0, Apr 80.8, May 71.6, **Jun 61.1**. Over Feb-Jun, the RH standard deviation across space and time rises from about 14-16 (Mar-Apr) to 21.9 (Jun). — [local: data/train.npz, data/test.npz](/home/luciel/Projects/personal/Iathoncitos/data/)
- From Mar to Jun, WRF RH drops about 20 points while GFS RH drops only about 8. The GFS-to-WRF mapping for RH is strongly non-linear or season-dependent in the drying direction, and July inputs (GFS RH 70, U -0.92) lie outside the training range for monthly means. — [local: data/train.npz, data/test.npz](/home/luciel/Projects/personal/Iathoncitos/data/)
- Regional climatology: the Cordillera Blanca dry season is roughly May-September and the wet season December-March. The test window (Jul-Aug) is therefore core dry season, and the training data spans the end of the wet season and the transition. — [ESSD 2022, Mateo et al. dataset paper](https://essd.copernicus.org/articles/14/2865/2022/essd-14-2865-2022.pdf); [Bonshoms et al. 2022 ERA5-Land validation](https://cris.unibo.it/retrieve/a615e7d1-0561-4fa6-b60b-16b9a9760fad/Bonshoms2022_Article_ValidationOfERA5-LandTemperatu.pdf). The second paper notes that the glacier influence on the daily cycle is more prominent in the dry months.
- Official metric as implemented in the starter: the climatology is the per-hour (24 hours) mean of the training Y. The score is `1 - mean_v(RMSE_v / RMSE_clim_v)`, with RMSE pooled over time, rows and columns. The starter's validation is the last two weeks of June (`times >= 2024061600`), and its notebook says: "Nunca uses un split aleatorio". — [local: train/starter_notebook.ipynb](/home/luciel/Projects/personal/Iathoncitos/train/starter_notebook.ipynb)

---

## Q1. Validation design for autocorrelated hourly data; estimating Jul-Aug from Feb-Jun; final retrain

### Takeaway
Use out-of-sample, time-ordered validation that mimics the "future, drier month" condition, never random splits. The most faithful proxy is late-June hold-out(s) plus forward-chaining (rolling-origin) folds with a 24-48 h embargo, weighted toward the latest folds. Then retrain on all data with a fixed number of epochs or steps chosen from the folds, and use EMA/SWA rather than early stopping on a non-existent validation set. Expect local scores to be biased relative to the LB, because the denominator (climatology RMSE) changes with the validation period.

### Cited Findings
- Random CV underestimates predictive error for structured (temporal, spatial) data. Block CV was "nearly universally more appropriate than random cross-validation if the goal is predicting to new data or predictor space". The paper also warns that blocking can force extrapolation, so block design needs care. — [Roberts et al. 2017, Ecography 40:913-929 (PDF)](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- Bergmeir & Benítez (2012) found that blocked CV gave more robust model selection for time series, with no practical consequences of its theoretical flaws in their study. — [Bergmeir & Benítez 2012, Information Sciences](https://research.monash.edu/en/publications/on-the-use-of-cross-validation-for-time-series-predictor-evaluati/)
- Bergmeir, Hyndman & Koo (2018) showed that plain K-fold CV is valid for purely autoregressive models with uncorrelated residuals, and in that setting it can beat out-of-sample (OOS) evaluation. — [Bergmeir, Hyndman & Koo 2018](https://bridges.monash.edu/articles/journal_contribution/A_Note_on_the_Validity_of_Cross-Validation_for_Evaluating_Time_Series_Prediction/21521274/1)
- For **non-stationary** series, the most accurate performance estimates come from out-of-sample methods, particularly the holdout "repeated in multiple testing periods". Blocked CV is recommended mainly for stationary series. — [Cerqueira, Torgo & Mozetič 2020, Machine Learning](https://link.springer.com/10.1007/s10994-020-05910-7)
- This problem is non-stationary in exactly the train -> test direction, as the local monthly means above show (GFS RH 82 -> 74 -> 70; WRF RH 81 -> 61 by June). — [local: data/train.npz, data/test.npz](/home/luciel/Projects/personal/Iathoncitos/data/)
- The starter uses a single fold (last 2 weeks of June). The team's baseline scores 0.338 on it versus 0.428 on the public LB (from the task brief). — [local: train/starter_notebook.ipynb](/home/luciel/Projects/personal/Iathoncitos/train/starter_notebook.ipynb)

### Inferences
- **Recommended scheme (minutes on a T4, since the baseline trains at about 1 s per epoch):**
  1. **Primary fold, the most test-like:** train on Feb 18 – Jun 7, embargo Jun 8-9, validate Jun 10-30. Keep the existing "Jun 16-30" fold as a second primary fold for comparability with past numbers.
  2. **Forward-chaining folds** (rolling origin, "holdout repeated in multiple testing periods" per Cerqueira et al.): validate on Apr 15-30, May 1-15, May 16-31 and Jun 1-15, each training only on data before it and leaving a 24-48 h embargo. With 3-lag inputs, the strongest leakage is between adjacent hours, and the diurnal cycle repeats every 24 h. A 24 h embargo removes most of the direct overlap, and 48 h is conservative.
  3. Score each fold with **that fold's own climatology denominator**, computed from its training portion as in the starter. Aggregate with weights favoring late folds (for example 0.5 on the June folds), because July is drier than every training month.
  4. Choose hyperparameters by mean **and** worst-fold score. Prefer configurations whose gains hold on the late folds, which are the most "extrapolative".
- **"Reverse-time" or "most-different-month" folds** (for example train on May-Jun and test on Feb-Mar) test robustness to season shift in the opposite direction. They are informative about how much the model leans on seasonal climatology, but do not use them for selection: the test shift direction (drying) is known.
- **Adversarial validation (inference):** train a quick classifier on GFS X to separate train months from test X. This shows which train hours look most like July inputs (likely late June) and can define a "July-like" validation subset. It uses only official data and test X without labels, but see Q5 on the risk of using test X.
- **The local-vs-LB gap is expected.** The metric is a ratio, and a June-only validation with a Feb-mid-June climatology inflates RMSE_clim for RH: the climatology mean is too humid for late June. That changes the score even when model RMSE is constant. Judge changes by the **delta versus baseline on the same fold**, not by absolute level.
- **Final retrain:** fix the epoch or step budget from the folds. Scale it up with the larger dataset (for example epochs × 1.0-1.1, or keep the same number of gradient steps). Retrain on all of Feb-Jun with 3-5 seeds and average. Recompute the climatology and normalization statistics on the full data, or a June-weighted version (see Q3). Don't early-stop on an artificial final validation set; use EMA or SWA weights instead (see Q2).

### Gaps
- I found no published rule for embargo length in hourly gridded weather data. The 24-48 h figure is an inference from 3-lag inputs and the 24 h diurnal period, not a sourced number.
- It is unknown which climatology the official LB uses (computed from all train Y, or something else). The starter's local implementation uses the training-period hourly climatology. If the official denominator is computed from all Feb-Jun train Y, it is fixed and independent of our modelling, but the tasks's materials don't confirm this.

---

## Q2. Regularization and augmentation valid for fixed-terrain geophysical grids; weight decay, early stopping, EMA/SWA, schedules

### Takeaway
Geometric flips and rotations are invalid: terrain is fixed, the target is tied to the DEM, and U/V would need sign or rotation changes. Prefer augmentations that perturb the **inputs** in physically plausible ways: small Gaussian noise (equivalent to Tikhonov smoothness regularization), random lag or channel dropout, and label-aware mixup in time (C-Mixup). Combine them with AdamW weight decay and a cosine/OneCycle schedule ending in SWA or EMA weight averaging. These are cheap, single-model, and particularly suited to about 3k correlated samples.

### Cited Findings
- **Input noise:** for small noise, minimizing sum-of-squares error with input noise is equivalent to adding a Tikhonov regularizer on the network's first derivatives. The equivalence is approximate and holds for small noise. — [Bishop 1995, Neural Computation 7(1):108-116](https://pages.cs.wisc.edu/~yliang/cs760_fall18/Bishop_Noise.pdf); [Aston portal](https://research.aston.ac.uk/en/publications/training-with-noise-is-equivalent-to-tikhonov-regularization/)
- **Mixup for regression:** vanilla mixup can create badly wrong labels for continuous targets. C-Mixup instead samples mixing partners by **label similarity**. The authors report gains of 6.56% (in-distribution), 4.76% (task generalization) and 5.82% (OOD robustness) over the best prior approach, and argue that mixing close-label examples averages out domain-specific information. These are the authors' own experiments; I found no independent replication. — [Yao et al. 2022, C-Mixup, NeurIPS (arXiv 2210.05775)](https://arxiv.org/abs/2210.05775); [code: huaxiuyao/C-Mixup](https://arxiv.org/pdf/2210.05775)
- **SWA:** averaging SGD iterates along a constant or cyclical learning-rate trajectory gives wider optima and better generalization, with almost no computational overhead. It approximates Fast Geometric Ensembling at the cost of a single model and is a core PyTorch optimizer (`torch.optim.swa_utils`). — [Izmailov et al. 2018, UAI (arXiv 1803.05407)](https://arxiv.org/abs/1803.05407v3); [PMLR](https://proceedings.mlr.press/r16/izmailov18a.html); [code](https://www.github.com/timgaripov/swa)
- CNN downscaling outputs tend to be overly smooth and struggle to recover sharp small-scale features from coarse inputs. This motivates residual or correction formulations. — [Residual corrective NN for SST downscaling (arXiv; identifier unusual, verify)](https://arxiv.org/pdf/2608.10022)
- A residual encoder-decoder that predicts the difference between interpolated low-resolution input and the fine target has been used for WRF 12 km -> 1.33 km. — [Alizadeh et al., CMAS 2024 extended abstract](https://cmascenter.org/conference/2024/abstracts/Alizadeh_et_al_Extended%20Abstract.pdf)
- A study of ERA5 -> WRF deep-learning downscaling examines how training dataset size and composition affect generalization, using bilinear interpolation as a baseline. — [EMS2024-491](https://meetingorganizer.copernicus.org/EMS2024/EMS2024-491.html)

### Inferences
- **Valid augmentations (ranked by expected value and risk):**
  1. **Gaussian input noise** on normalized GFS channels (σ ≈ 0.02-0.1 in z-score units), applied per sample. It is also a proxy for the GFS-analysis vs Open-Meteo-forecast mismatch in the product. This is Bishop-style smoothness regularization.
  2. **Temporal lag dropout:** randomly zero or replace t-1 and t-2 (for example with t) with p≈0.1-0.2. The model then stays robust when lags are missing: gaps in train, the July 31 gap in test, and the first hours of a live forecast. It also discourages over-reliance on lag differences.
  3. **Channel (variable) dropout** with p≈0.05-0.1 forces cross-variable redundancy. Use it with caution: RH depends strongly on T.
  4. **C-Mixup in time:** mix pairs of hours with similar targets or similar hour-of-day (inputs and targets mixed with the same λ, for example Beta(0.2-0.4)). Restrict partners to the **same hour of day**, so the diurnal phase and the climatology anchor stay consistent, and to nearby dates or similar RH regimes. Mixing is linear while T-RH physics is not, so keep λ near 0 or 1 (a small Beta α).
  5. **Small spatial jitter of the coarse input:** a sub-grid shift of the bilinear sampling grid by ±0.25 GFS cell. This is plausible because GFS positioning errors are real. Never shift the DEM or target.
  6. **Invalid:** flips, rotations and crops of the output domain, all of which break the fixed DEM-target correspondence and wind direction semantics.
- **Weight decay:** use AdamW with wd ≈ 1e-4 to 1e-2 on conv weights, excluding biases, norms and the learned static map. Put an explicit L2 or a total-variation penalty on the learned static map: in the starter it is a free 8×70×35 parameter and can memorize the Feb-Jun mean bias.
- **Dropout:** use Dropout2d (spatial) at p≈0.1 in the decoder, not standard per-pixel dropout, which neighboring pixels make redundant.
- **Schedule:** use OneCycle or cosine decay over the fixed budget, then a short constant or cyclic LR tail with SWA (or EMA, decay ≈ 0.99-0.999 per step). The weight average replaces early stopping in the final all-data retrain.
- **Early stopping** is useful only inside CV folds, to find the epoch budget. With strongly correlated hours, the effective sample size is closer to about 120 days than 2,935 hours, so expect fast overfitting. A small model with more regularization probably beats a larger one.
- **Seed ensembling** (3-5 seeds, plus models from different folds) is the cheapest reliable gain on a T4. At about 1 s per epoch, a 5-seed × 5-fold ensemble costs only minutes.

### Gaps
- I found no source quantifying augmentation gains specifically for regional WRF downscaling with about 3k samples. The magnitude of each gain must be measured on the folds from Q1.
- I found no sourced, peer-reviewed comparison of EMA versus SWA for regression on small geophysical datasets. Recommending EMA is an inference from general practice.

---

## Q3. Loss design matching the metric; target parameterization; robust climatology under the seasonal shift

### Takeaway
Train on per-variable **normalized RMSE**, dividing by each variable's climatology RMSE, so the loss gradient matches `mean_v(RMSE_v/RMSE_clim_v)`. Predict a **residual over a physically meaningful baseline**, preferably over the bilinearly interpolated GFS anomaly plus the hourly climatology. Make the climatology robust to the drying trend: use a recency- or June-weighted hourly climatology, plus a learned or GFS-driven bias term, because a flat Feb-Jun climatology is too humid and too warm for July.

### Cited Findings
- The metric divides each variable's RMSE by the climatology RMSE over time, rows and columns, then averages across the 4 variables. The starter predicts an anomaly from the hourly climatology, normalized by the anomaly standard deviation, and the notebook lists "pérdida por variable" as a suggested improvement. — [local: train/starter_notebook.ipynb](/home/luciel/Projects/personal/Iathoncitos/train/starter_notebook.ipynb)
- The training-period monthly WRF RH mean falls from about 81 (Mar-Apr) to 61 (Jun), and GFS input RH falls further to 70 in July from 74 in June. A Feb-Jun hourly climatology therefore sits about 10+ RH points too humid for June, and probably more for July. — [local: data/train.npz, data/test.npz](/home/luciel/Projects/personal/Iathoncitos/data/)
- CNN perfect-prognosis downscaling has been evaluated for extrapolation to unseen climates. Baño-Medina et al. compared CNNs with linear and generalized linear models for European temperature and precipitation and examined extrapolation explicitly. A follow-up found that CNNs depart less from raw GCM output under end-of-century conditions, a sign of more plausible extrapolation. — [Baño-Medina, Manzanas & Gutiérrez 2020, GMD 13:2109](https://www.geosci-model-dev.net/13/2109/2020/); [Climate Dynamics 2021, s00382-021-05847-0](https://link.springer.com/article/10.1007/s00382-021-05847-0)
- Hernanz et al. (2024) found that a UNET emulator degraded considerably out of distribution, and linear regression showed a similar drop. For temperature with a strong linear predictor relationship, they concluded that simple linear methods may be more appropriate than deep learning. — [Hernanz et al. 2024, Atmospheric Science Letters (DOI 10.1002/asl.1195)](https://doaj.org/article/8648721b1bdb4cef93ad73a5975c0fce)
- Residual learning over the interpolated low-resolution input is an established design for WRF downscaling. — [Alizadeh et al., CMAS 2024](https://cmascenter.org/conference/2024/abstracts/Alizadeh_et_al_Extended%20Abstract.pdf)

### Inferences
- **Loss matched to the metric.** The metric is `S = mean_v RMSE_v / c_v`, with c_v the climatology RMSE on the evaluation period. Options:
  - (a) **Direct:** `L = Σ_v sqrt(mean_batch (ŷ_v - y_v)²) / c_v`, with c_v from the training-fold climatology. The batch RMSE is a biased but consistent surrogate. Use large batches (whole days, or 64-256 hours) so the sqrt is stable.
  - (b) **MSE weighted by 1/c_v²**, a smooth surrogate. Because ∂(RMSE_v/c_v)/∂MSE_v = 1/(2·c_v·RMSE_v), the exact metric gives more weight to variables where the model is *already* relatively good. Option (a) captures this; option (b) does not.
  - Normalizing targets by the **anomaly standard deviation** (as in the starter) is close to, but not the same as, normalizing by c_v. When the climatology is good, c_v ≈ the anomaly standard deviation, so in practice switching to explicit c_v weighting mostly changes the relative weight of RH versus wind.
  - **MSE vs Huber:** the metric is RMSE, so MSE is the consistent choice. Huber (δ ≈ 1-2 σ) is useful only if a few outlier hours dominate, for example wind gusts. Try it only as an ablation.
- **Target parameterization options, best first for shift robustness:**
  1. **ŷ = clim_h + A(GFS_interp - GFS_clim_h) + f_θ(·):** model the WRF anomaly as a function of the **GFS anomaly**, both relative to their own hourly climatologies, plus a CNN residual. When July GFS is drier than the Feb-Jun mean, the GFS anomaly carries that signal into the prediction instead of the model having to extrapolate absolute values. This is the "GFS-derived anomaly" mitigation.
  2. **Residual over bilinear GFS plus a lapse-rate or DEM correction** (for example T + Γ·Δz). This is physically anchored, robust for T, and less reliant on a season-biased climatology.
  3. **Anomaly versus a Feb-Jun flat hourly climatology** (the current baseline). It is the most exposed to the seasonal bias.
- **Robust climatology mitigations,** all using only official data:
  - **Recency-weighted hourly climatology:** weight training days by exp(-(T_end - t)/τ) with τ ≈ 15-30 days, or use June-only. This is closest to July conditions.
  - **Hour-of-day × linear day-of-year trend:** fit clim(h, doy) = a_h + b_h·doy per pixel. Extrapolating to July is risky because the drying may saturate. Clamp the trend or blend it with June-only, and validate on the late-June folds.
  - **Input-conditioned climatology:** regress the WRF hourly mean on the GFS daily-mean state. This is effectively option 1 above.
  - **Learned global bias per variable,** conditioned on a few large-scale GFS predictors (domain-mean RH, T, U). It is small and less prone to overfit than a free static map.
  - **Linear-model backbone + CNN residual:** given Hernanz et al., a per-pixel linear regression on interpolated GFS (plus lags) may extrapolate T more gracefully than a CNN. A stack (linear baseline + CNN residual) or an ensemble of both is a low-risk hedge.
- **Multi-task balancing:** all 4 variables share one network, and the per-variable 1/c_v weighting already balances them toward the metric. GradNorm or uncertainty weighting is unnecessary because the metric fixes the weights.

### Gaps
- I found no paper on correcting a short-record hourly climatology for an unseen season in DL downscaling. The mitigations above are inferences and must be validated on late-June folds.
- RH is bounded (0-100) and depends on T. I found no source on whether predicting a dewpoint or specific-humidity transform and then converting back improves RH RMSE. It is worth an ablation.

---

## Q4. Longer temporal context and t+1 GFS; seed ensembling; pretrained weather foundation models and the "only official data" rule

### Takeaway
More lags and future hours (t+1, t+2) are consistent with both the competition's test data (a contiguous hourly sequence) and the live product (an Open-Meteo forecast with up to 16 days of hourly steps). They carry low compliance risk as long as only test X is used, never labels, but the model must handle missing neighbors at sequence edges and gaps. Fine-tuning public foundation models (Aurora, ClimaX, Prithvi WxC) is a gray area: the official materials say "only official data" for training, and those weights encode external reanalysis data. The weights' size and their global, 0.25°+ design also make them a poor fit for a 17×13 input on a T4. Licensing differs as well: Aurora's weights are non-commercial. Treat them as high risk and low expected gain.

### Cited Findings
- Test X is a contiguous hourly sequence from Jul 2 00h to Aug 4 23h, missing only July 31. The starter builds 3-hour windows [t-2, t-1, t], and scored hours are every 3 h, so t+1 and t+2 exist in test X for almost every scored hour. — [local: data/test.npz](/home/luciel/Projects/personal/Iathoncitos/data/test.npz); [local: README.md](/home/luciel/Projects/personal/Iathoncitos/README.md)
- The product's helper `make_windows` produces `(horas, 3, 17, 13, 4) = [t-2, t-1, t]`, and the product must use "el mismo modelo con el que compites en Kaggle, alimentado con el pronóstico GFS de Open-Meteo". — [local: README.md](/home/luciel/Projects/personal/Iathoncitos/README.md)
- Open-Meteo GFS API details:
  - `forecast_days` ranges 0-16 (default 7). Data is hourly up to 120 h, then 3-hourly interpolated to hourly.
  - `past_days` can return past data.
  - Pressure-level variables (T, RH, wind) come at 0.25°, and GFS updates every 6 h.
  - Wind is exposed as speed and direction, not raw U/V, so U/V must be reconstructed. The repo's `gfs_forecast.py` evidently does this, since it returns U and V.

  — [Open-Meteo GFS API docs](https://open-meteo.com/en/docs/gfs-api)
- Data rule in the repo: "`gfs_forecast.py` es solo para el producto. Para entrenar y para la submission de Kaggle solo se puede usar la data oficial de la competencia". The final notebook must be reproducible "solo con la data oficial". The product report allows "variables extra creadas a partir de la data oficial". — [local: README.md](/home/luciel/Projects/personal/Iathoncitos/README.md); [local: REPORTE_PRODUCTO.md](/home/luciel/Projects/personal/Iathoncitos/REPORTE_PRODUCTO.md)
- On other platforms, organizers usually allow pretrained weights that are publicly available at competition start, while banning external raw data. An AICrowd organizer said "publicly available pre-trained models & embeddings" are fine but "external raw data is not allowed". Some participants argue this conflicts with "no data other than the Data" clauses, because pretrained weights embed external data. These are not Kaggle rules for this competition. — [AICrowd external-data guidelines](https://discourse.aicrowd.com/t/guidelines-for-using-external-dataset/8539); [DrivenData: pre-trained models and external data](https://community.drivendata.org/t/pre-trained-models-and-external-data/2597); [DrivenData: are pretrained models allowed](https://community.drivendata.org/t/are-pretrained-models-allowed/9639)
- **Aurora:** the code is MIT, but the Hugging Face weights carry **CC BY-NC-SA 4.0** (non-commercial). Microsoft's FAQ and Azure page describe the model as MIT, so the sources conflict, and the HF model card is the most direct source for the weights. Aurora was pretrained on over a million hours of diverse weather and climate data and is fine-tuned for forecasting, not downscaling. — [HF microsoft/aurora README](https://huggingface.co/microsoft/aurora/blob/main/README.md); [Aurora FAQ](https://www.microsoft.com/en-us/research/project/aurora-forecasting/faq/); [ECMWF ai-models-aurora](https://github.com/ecmwf-lab/ai-models-aurora)
- **Prithvi WxC:** 2.3B parameters, trained on 160 MERRA-2 variables, released on HF under **CDLA-Permissive-2.0**. A rollout variant's README was changed to Apache-2.0; current status is unverified. It can be fine-tuned for downscaling, and a 21M-parameter variant was used in a downscaling validation. — [HF Prithvi-WxC-1.0-2300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M); [Prithvi WxC paper, arXiv 2409.13598](https://arxiv.org/abs/2409.13598); [EGU25-17360](https://meetingorganizer.copernicus.org/EGU25/EGU25-17360.html)
- **ClimaX** can be fine-tuned for downscaling (with a larger learning rate than pretraining). Its code is on GitHub (microsoft/ClimaX). — [ClimaX, arXiv 2301.10343](https://arxiv.org/pdf/2301.10343)

### Inferences
- **t+1 and t+2 legitimacy:**
  - In the Kaggle task, test X is given as a full sequence, and using test X features at inference (not for training) is standard prediction, not transductive training. A centered window (t-2..t+2) is a feature design using only official X.
  - In the live product, Open-Meteo returns a forecast up to 16 days ahead, so t+1 and t+2 exist for every hour except the last 1-2 of the horizon. There, fall back to duplicating t, which is exactly what lag or lead dropout training (Q2) prepares the model for.
  - Residual risk: graders may argue that future-hour inputs are a form of "leakage". That argument is weak, because X is the GFS forecast and not the WRF target. State the design explicitly in REPORTE_PRODUCTO.md.
  - The product helper builds [t-2, t-1, t] only. The team must extend it to the same window as training. This is required by "el mismo modelo".
- **Edge handling:** for train gaps (13 of them) and the July 31 test gap, pad missing neighbors with the nearest available hour and add a binary "neighbor-missing" channel, or rely on lag dropout. Never window across a multi-day gap as if hours were consecutive.
- **More lags (t-6, t-12, t-24):** the t-24 lag adds information about the same hour the previous day and the diurnal persistence of the WRF state. Daily-mean GFS over the past 24-48 h captures the slow drying trend. Both are cheap channels. Expect diminishing returns and more overfitting with 3k samples; validate on the folds.
- **Seed or fold ensembling** gives the best gain per minute (see Q2). Average 3-5 seeds × (optionally) fold models, all trained only on official data.
- **Foundation-model risk summary:**
  - **Rules:** "solo con la data oficial" for training. The README stresses data, and the brief says "any publicly available AI model and AI tools are allowed". A pretrained checkpoint is arguably a "publicly available AI model", but its weights encode external reanalysis (ERA5 or MERRA-2), which conflicts with the spirit of "training ONLY on official data". **Ask the organizers in writing before using one.** Without an explicit yes, the risk is disqualification.
  - **Licensing:** Aurora's HF weights are non-commercial (CC BY-NC-SA 4.0), which may matter if the product is to be commercialized. Prithvi WxC (CDLA-Permissive-2.0) is more permissive.
  - **Practicality:** these models expect global or large-domain grids with many variables and pressure levels, while the input here is a 17×13×4 patch. Most pretrained capacity would go unused, and fine-tuning the 1.3-2.3B-parameter models within T4 memory and an hour of runtime is impractical. The small Prithvi variant is closer, but still mismatched in variables.
  - **Expected gain:** low relative to a well-regularized small CNN or UNet with a robust anomaly formulation.
  - Using **generic** public backbones (for example an ImageNet-pretrained ResNet encoder) carries the same "external data in weights" ambiguity and unclear benefit for 4-channel met fields.

### Gaps
- I could not access this competition's Kaggle rules page; my evidence is the repo README, the report template and the task brief. Whether "any publicly available AI model" explicitly covers pretrained weights trained on external data is unconfirmed. It needs organizer clarification.
- I did not verify ClimaX's weight license, or Aurora's exact parameter count, memory needs or variable requirements, from primary sources in this session.
- It is unknown whether the official test X is a GFS analysis or a forecast. Either way, the Open-Meteo product uses forecasts, so there is a train/product distribution gap; input noise (Q2) partly addresses it.

---

## Q5. Transductive or self-supervised use of test inputs X (no labels): legitimacy and risk

### Takeaway
Using test X **at inference time** (windows, t±k features, per-sequence normalization with fixed rules) is standard and low risk. **Fitting anything on test X:** self-supervised pretraining, pseudo-labeling, normalization statistics or climatology adjustments from test X, adversarial domain adaptation, or test-time training. On other platforms this is commonly ruled prohibited by default, even when unlabeled. It also cannot be reproduced in the live product without changes. Treat it as high risk unless the organizers explicitly allow it.

### Cited Findings
- A DrivenData organizer wrote: "Training on the test set is not allowed in any form. This includes but is not limited to: unsupervised parameter fitting (like PCA), self-supervised learning, manual annotations, pseudo-labeling." The default rules preclude "using information gathered across multiple test samples during training". — [DrivenData: self-supervised or pseudo-label on test data](https://community.drivendata.org/t/are-self-supervised-or-pseudo-label-on-test-data-allowed/10314)
- Another DrivenData clarification: self-supervised learning is allowed on training data but not on test data, "to mitigate the potential for overfitting". — [DrivenData: unsupervised/self-supervised on test images](https://community.drivendata.org/t/is-unsupervised-self-supervised-learning-of-test-images-allowed/8146)
- A Codalab challenge (UG2+ 2021) allowed external data but not "any prior knowledge about the testing set". — [Codalab UG2+ forum](https://competitions.codalab.org/forums/24725/5590)
- A DrivenData case was ruled non-compliant only after months of work, showing that the rule wording and an early clarification matter. — [DrivenData: pseudo labeling](https://community.drivendata.org/t/pseudo-labeling/5412)
- Repo rule: the final notebook trains "solo con la data oficial". Test X *is* official data, so the literal rule does not clearly ban it. — [local: README.md](/home/luciel/Projects/personal/Iathoncitos/README.md)

### Inferences
- **The risk depends on the technique:**
  - **Low risk:** using test X as inference input, including t±k windows and features computed per hour or per window from X alone.
  - **Medium risk:** global, fixed-rule statistics over all of test X, such as the July mean GFS used to shift the climatology. This is "information gathered across multiple test samples". It can be replicated in the product (for example a rolling 30-day mean of recent GFS), but it changes the model's behavior based on test-set aggregates.
  - **High risk:**
    - self-supervised pretraining on test X
    - pseudo-labeling test hours and retraining
    - adversarial domain adaptation (DANN) with test X as the target domain
    - test-time training
    - adversarial validation used to *weight* training samples

    These fit parameters on test X, which is what the forum rulings ban, and they are hard to defend as reproducible "trained solo con la data oficial" if the judges read "official training data".
- **Rule-safe alternative capturing most of the benefit:** a **causal, online-replicable** trend feature computed only from GFS hours *preceding* t, for example a trailing 7-30-day mean of the GFS anomaly. It works identically in the Kaggle test sequence (seed it with the end of June train X) and in the live product (Open-Meteo `past_days`). It is an input feature, not a training procedure on test X.
- If the team wants a transductive method, ask the organizers in the participants' group first (README: "Dudas sobre la data o las reglas: en el grupo de participantes") and keep a fully non-transductive fallback submission.

### Gaps
- I found no Kaggle-specific official text on unlabeled-test usage, and no ruling for this hackathon. The evidence comes from DrivenData, AICrowd and Codalab conventions, which are analogous but not binding.
- I found no evidence on how much transductive adaptation would help for a 17×13 GFS input with a July shift. The size of the potential gain is unknown.
