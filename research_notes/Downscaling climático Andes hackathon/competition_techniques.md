# Proven competition techniques for gridded weather / downscaling regression (RMSE leaderboards)

Scope: techniques from past competitions (Kaggle LEAP ClimSim 2024, AMS 2013-2014 Solar Energy Prediction, Weather4cast NeurIPS 2022/2023, NTIRE 2017 super-resolution, How Much Did It Rain I/II, WiDS 2023) and downscaling literature, read against the hackathon-ia-pucp-2026 setup: GFS 17x13 grid to WRF 70x35 grid; RH, T, U, V; about 2,935 hourly training samples (Feb-Jun 2024); test Jul 2 - Aug 4 2024; metric 1 - mean_vars(RMSE / RMSE_hourly_climatology); baseline CNN 0.43, leader 0.52.

Research budget note: Kaggle discussion pages for ClimSim could not be fetched directly. ClimSim winner details come from the organizers' follow-up paper (arXiv 2511.20963), not from the winners' own posts. AMS Solar details come from the organizers' summary manuscript (pages read in full).

## Q1. What did winning solutions in relevant gridded-regression competitions actually do?

### Takeaway
No single trick wins. Winners combined a strong but ordinary model family (GBRT in 2014, ConvNeXt/LSTM/transformer hybrids in 2024) with careful input representation, robust losses, temporally blocked validation and weighted ensembles of diverse models. In ClimSim, once preprocessing, post-processing and ensembling were controlled for, the gap between winners and a plain U-Net "nearly vanished". The craft around the model matters more than the architecture.

### Cited Findings
**Kaggle LEAP - Atmospheric Physics using AI (ClimSim), 2024** (about 700 teams, more than 10,000 submissions, $50k prize)
- Placings and architectures: 1st Squeezeformer (conv + transformer, 384-d embedding); 2nd pure ResLSTM (bidirectional LSTM + LayerNorm + GELU); 3rd "Pao model" (separate scalar/vertical embeddings, conv + transformer + BiLSTM); 4th 1D ConvNeXt with large-kernel depthwise convs; 5th MLP encoder-decoder + BiLSTM + GRU. — [Lin et al., Crowdsourcing the Frontier (arXiv 2511.20963)](https://arxiv.org/html/2511.20963v2)
- 1st place "confidence head": an extra head predicts each output's loss. Total loss = Huber(prediction) + Huber(confidence prediction), weighted 50/50. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- 1st place "multirepresentation inputs": each vertical profile is fed three ways (level-wise normalization, column-wise normalization, sign-preserving log transform). — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- 2nd place "vertical difference loss": an extra Huber term on differences between adjacent levels of the output profile, a structure-aware auxiliary loss. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2). A TeamZ Lab walkthrough also describes smooth L1 loss with an auxiliary difference loss and fine-tuning models on groups of target labels. — [Recapio digest of Kaggle Solution Walkthroughs](https://recapio.com/digest/kaggle-solution-walkthroughs-leap-atmospheric-physics-using-ai-climsim-with-teamz-lab-shu-ju-shi-yan)
- Domain-knowledge post-processing: competitors commonly overwrote one hard target (stratospheric liquid cloud tendency) with an analytic rule (−q_l/1200). The organizers suggest this explains much of the gap between their U-Net submission and the top entries, because the U-Net got negative R² on those outputs. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- Winning submissions were "often weighted averages of very different architectures". — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2). The 10th-place team (H2O.ai, "Updraft") learned ensemble weights per target rather than one global weight. — [H2O.ai blog](https://h2o.ai/blog/2024/ai-for-climate-science--insights-from-the-leap-atmospheric-physi/)
- Once feature selection, normalization, training settings, post-processing and ensembling were unified, the leaderboard gap between winners and the U-Net "nearly vanished". Offline gains from the confidence loss, difference loss and multirepresentation were smaller than the gain from an expanded input-variable list. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- The organizers' unified reproduction recipe: AdamW, Huber loss, lr 1e-4, step decay, batch 1024, 12 epochs. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)

**AMS 2013-2014 Solar Energy Prediction (Kaggle; GEFS 16x9 grid to 98 stations; MAE)**. This is the closest structural analogue: a coarse NWP grid mapped to fine points.
- "All of the winning methods made use of the same regression technique, Gradient Boosted Regression Trees". They differed in parameter choices and interpolation methods. — [McGovern et al. contest summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- 1st place (Eustaquio & Titericz) trained 13 GBRTs per site: 11 on individual ensemble members, plus 2 on the ensemble median and maximum. Inputs were the 4 surrounding grid points × 5 intraday times × 15 variables (300 values), plus lat/lon, station ID and distances to grid points. — [summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- 1st place combined members with Nelder-Mead-optimized weights minimizing MAE. It built a second ensemble that weights predictions at nearby sites (spatial smoothing). It averaged the two and multiplied by 1.01 as a final bias correction. Private MAE was 2.11 MJ/m², about 13% of the mean. "No manual feature engineering was performed". — [summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- 2nd place (Lazorthes) used inverse-distance linear interpolation of the 4 nearest grid points, plus spatially/temporally averaged features, elevation, lat/lon and month (128 features). It trained one pooled model for all stations, because per-station models "never gave more accurate predictions". It ensembled 12 GBRTs (R gbm, Laplace/MAE loss, 2000-3000 trees, depth 6-8, shrinkage 0.05, bag fraction 0.7). — [summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- 3rd place (Zhang) trained one GBRT on the nearest grid point and one on a distance-weighted 4-point average, blended 1:2 with CV-chosen weights. It added day-of-year, lat/lon and an engineered temporal-difference feature. — [summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- Student winner (Louppe & Prettenhofer): Gaussian-process (kriging) interpolation of the coarse grid to sites, using the GP variance as a feature, then GBRT with LAD loss and an average over several random seeds. It reports 17.17% relative improvement over the spline baseline. — [summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- A plain Catmull-Rom spline interpolation benchmark got MAE 2.61, against the winner's 2.11. 118 of 160 teams matched or beat it once its code was released. — [summary manuscript](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)

**Weather4cast (NeurIPS 2022/2023)**
- The 2022 Core Transfer 1st place targeted robustness to spatio-temporal shift ("overfitting to locality and seasonality"). It used a domain-generalization training strategy, an optimized combination of hyperparameters and augmentations, and test-time augmentation. Only the abstract was available, with no per-component gains. — [Seo et al., arXiv 2212.02968](https://arxiv.org/abs/2212.02968v2)
- 2022 2nd place: 3D U-Nets + EarthFormers, final prediction via ensemble + threshold optimization. — [arXiv 2212.02998](https://arxiv.org/pdf/2212.02998.pdf)
- 2022 3rd place: "ensembling different transformers with some baseline models achieves the best performance". — [Belousov et al., arXiv 2212.02456](https://arxiv.org/abs/2212.02456)
- 2023: an ensemble of lightweight learners on a WeatherFusionNet backbone won 1st on the core and nowcasting leaderboards. — [Weather4cast search result, arXiv 2401.09424](https://pdf.arxiv.org/pdf/2401.09424)

**NTIRE 2017 super-resolution (EDSR, 1st/2nd place)**
- Geometric self-ensemble (8 flip/rotation variants, inverted and averaged) gave +0.05 to +0.22 dB PSNR. Examples: DIV2K val ×4 29.25 → 29.38; Urban100 ×4 26.64 → 26.86. The authors say this is about the same gain as a conventional ensemble of separately trained models. — [EDSR paper (ar5iv 1707.02921)](https://ar5iv.arxiv.org/html/1707.02921)
- Caveat stated by the authors: geometric self-ensemble is valid only for symmetric degradation (for example bicubic downsampling). — [EDSR paper](https://ar5iv.arxiv.org/html/1707.02921)
- L1 loss trained slightly better than L2 even when scored on PSNR, which is an L2-based metric (DIV2K ×2 34.44 vs 34.40 dB). Residual scaling of 0.1 stabilized wide networks. — [EDSR paper](https://ar5iv.arxiv.org/html/1707.02921)

**How Much Did It Rain I/II (Kaggle)**
- Rain I winner (Devin Anzelmo): the key insight was to split the data by number of radar scans per row. Rows with 1 scan were 95% zero rain; rows with 17 or more scans were only 48% zero. This is regime-specific modelling. — [Winner's interview (mirror)](https://cnblogs.com/yymn/p/4617045.html)
- Rain II winner used recurrent neural networks over variable-length radar sequences. — [CSDN copy of winner's blog](https://blog.csdn.net/ningyanggege/article/details/80626326); [simaaron/kaggle-Rain](https://github.com/simaaron/kaggle-Rain)

**Downscaling literature (not competitions, but directly on-task)**
- A terrain-aware residual U-Net learns a correction on top of bilinearly interpolated ERA5 2 m temperature, using a DEM as input. It "substantially improves predictive skill relative to both reference methods" (preprint). — [EGUsphere 2026-4059](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-4059/)
- DeepRU (wind downscaling, U-Net with residual connections, topography among the inputs): interpolating the coarse input to the target scale after the input block improved reconstruction accuracy. — [Höhlein et al. 2020](https://arxiv.org/pdf/2008.12257)
- For 10 m wind corrections, elevation-derived features explained little variance (R² 0.08) compared with richer static descriptors (0.16-0.29). Elevation helps temperature much more than wind. — [arXiv 2608.12271](https://arxiv.org/pdf/2608.12271)

### Inferences
- The AMS Solar setup (a coarse NWP grid of about 16x9 mapped to fine targets, a few thousand time samples) is closer to this hackathon than ClimSim is. The fact that pooled GBRT on neighbor-grid-point features won there suggests a per-pixel GBDT (features: the k nearest GFS cells, all 4 variables, hour of day, static pixel coordinates/ID, plus the CNN's prediction) is a strong, diverse blend partner for the CNN.
- With only about 2,935 samples, the ClimSim lesson (the U-Net is fine; the gains come from preprocessing, ensembling and post-processing) suggests not spending the remaining budget on exotic architectures. The space between 0.43 and 0.52 is more likely closed by residual-over-interpolation targets, per-variable normalization, ensembling and bias correction.
- Predicting the residual over an upsampled GFS field (or over the hourly climatology) is the downscaling equivalent of the EDSR / residual-U-Net design. It is the most consistently reported structural win.

### Gaps
- The ClimSim 1st-place Kaggle write-up (exact EMA/SWA use, ensemble size, per-trick leaderboard deltas) could not be fetched. Only organizer summaries are cited.
- I found no public Kaggle competition that is exactly NWP-to-regional-model downscaling with an RMSE/climatology metric, and no winner write-up quantifying each trick's gain for such a task.
- No quantitative per-component gains were available for the Weather4cast 2022 transfer winner (abstract only).

## Q2. Which tricks consistently helped (ensembling, TTA, EMA/SWA, loss weighting, normalization, multi-task, CV, pseudo-labeling, post-processing, GBDT blending)?

### Takeaway
The tricks with repeated evidence are diverse-model weighted ensembles (all of ClimSim, AMS and Weather4cast), seed averaging, robust losses (Huber/L1/Laplace), structure-aware auxiliary losses, multi-representation normalization, temporally blocked CV, and small calibrated bias corrections. Geometric TTA is proven in super-resolution but its symmetry assumption breaks for geolocated fields with wind vectors. Pseudo-labeling is unproven for regression under shift and is rule-dependent.

### Cited Findings
- **Weighted ensembles of diverse architectures**: standard among ClimSim winners. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2). The same pattern in Weather4cast 2022 2nd and 3rd place. — [arXiv 2212.02998](https://arxiv.org/pdf/2212.02998.pdf); [arXiv 2212.02456](https://arxiv.org/abs/2212.02456). AMS 1st place used Nelder-Mead-optimized ensemble weights. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- **Per-target ensemble weights**: the ClimSim 10th-place team learned weights per target. — [H2O.ai blog](https://h2o.ai/blog/2024/ai-for-climate-science--insights-from-the-leap-atmospheric-physi/)
- **Seed averaging / bagging**: AMS 2nd place (12 GBRTs, to reduce overfitting risk) and the student winner (several seeds averaged, to reduce variance). — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- **Test-time self-ensemble**: +0.05 to +0.22 dB in super-resolution, about equal to a model ensemble, but valid only under symmetric degradation. — [EDSR](https://ar5iv.arxiv.org/html/1707.02921). Weather4cast 2022 transfer 1st place used TTA (unspecified). — [arXiv 2212.02968](https://arxiv.org/abs/2212.02968v2)
- **Robust loss even for squared-error metrics**: EDSR found L1 ≥ L2 on PSNR. — [EDSR](https://ar5iv.arxiv.org/html/1707.02921). ClimSim winners and the organizers' unified recipe used Huber. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2). AMS winners used MAE/LAD losses, though the metric there was MAE. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- **Auxiliary / multi-task heads**: the ClimSim 1st-place confidence head (predict own loss, 50/50 weight). The 2nd-place difference loss on output structure. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- **Input/target normalization variants**: the ClimSim 1st place fed three normalizations of the same field at once. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- **Temporal-block CV**: AMS 1st place used "3 fold continuous cross-validation over consecutive 4 year periods". — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- **Post-processing / bias correction**: AMS 1st place applied a global ×1.01 multiplicative correction after ensembling, plus a spatial-neighbor ensemble. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf). ClimSim competitors overwrote poorly learned outputs with physics rules. — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2)
- **GBDT on interpolated grid features**: all AMS winners. A pooled model across stations beat per-station models. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- **Pseudo-labeling**: The Kaggle Book says its benefit "can't be known beforehand", must be tested empirically, and may worsen results when pseudo-labels are noisy. — [The Kaggle Book, pseudo-labeling section](https://subscription.packtpub.com/book/data/9781801817479/9/ch09lvl1sec52/pseudo-labeling). Chris Deotte's regression recipe: train, predict test, retrain on train + pseudo-labeled test, using K-fold to avoid leakage. — [NVIDIA blog](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/). In BirdCLEF 2025, top teams used self-training, with the warning that weak filtering "import[s] the teacher's mistakes and amplif[ies] them". — [BirdCLEF 2025 top-3 review](https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master/static/slides/Birdclef_2025_top3_solution_review.pdf)

### Inferences
- **Metric-matched loss weighting (high priority, cheap).** The score averages RMSE/RMSE_clim over 4 variables, so each variable's error is divided by its own climatology RMSE. Training on MSE of targets standardized by per-variable (ideally per-hour) climatological RMSE makes the loss proportional to the metric. Unweighted MSE in physical units would let RH (%) dominate U/V (m/s). This follows from the metric definition; no competition source quantifies it.
- **Target = residual over hourly climatology or over upsampled GFS.** The denominator is the hourly climatology RMSE, so predicting anomalies from the per-pixel hourly climatology directly optimizes the improvement over that reference. This is supported by the residual-learning evidence (EDSR, the residual U-Net downscaling preprint, DeepRU).
- **TTA caution.** Horizontal/vertical flips are not label-preserving here: geography is fixed (Cordillera Blanca), and U/V change sign under flips. Flip-TTA would need U/V sign flips and still breaks topography, so it likely hurts. Use seed, snapshot and fold ensembles instead. Small input-noise TTA or multiple GFS-interpolation variants are safer.
- **EMA/SWA.** I found no competition-specific evidence in this research. With about 3k samples and a noisy validation set, EMA of weights is a cheap variance reducer worth a CV test, but it remains unproven here.
- **Pseudo-labeling on test X.** Test inputs are official data, so this is likely rule-compatible, but organizer confirmation is needed. Expected gain for regression is small or uncertain. Its main plausible benefit is adapting normalization or statistics to the Jul-Aug regime. Rank it low, after ensembling and bias correction.
- **Spatial smoothing post-process** (analogue of AMS 1st place's neighbor ensemble) could help RMSE for noisy CNN outputs. Tune it on temporal CV.

### Gaps
- No source found with quantified EMA/SWA/snapshot gains in a weather-regression Kaggle competition.
- No source found where pseudo-labeling helped a regression task under seasonal shift.
- Whether the hackathon rules allow using test inputs for unsupervised/semi-supervised training was not verified (needs the competition rules page).

## Q3. How did winners handle distribution shift between training and test periods (seasonal shift Feb-Jun → Jul-Aug)?

### Takeaway
Evidence is thin but consistent. The tools that recur are: validate on contiguous time blocks; give models seasonality/time features or train for robustness to seasonality; apply light global bias corrections; and train the final model on all available data. Explicit adversarial validation appears only in mid-ranked write-ups.

### Cited Findings
- The Weather4cast 2022 transfer winner identified "overfitting to locality and seasonality" as the core failure. It countered it with a domain-generalization training strategy, augmentation selection and TTA (details only in the full paper). — [arXiv 2212.02968](https://arxiv.org/abs/2212.02968v2)
- The AMS Solar public/private split was by time: train 1994-2007, public 2008-2009, private 2010-Nov 2012. Winners used contiguous multi-year CV folds. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- AMS: errors of all top methods followed the seasonal cycle of the target (lowest Dec-Jan, highest May-Jun). Month/day-of-year features were used by 2nd, 3rd and student winners. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)
- WiDS 2023 (sub-seasonal temperature): one participant used adversarial validation to detect train/test drift and dropped drifting features. That author placed in the top 50%, so this is not winning evidence. — [Tianyi Ma write-up](https://tianyimasf.github.io/pages/article/0.html)
- ClimSim offline-vs-online: models that looked equal offline diverged online. A related 2026 paper argues "robust climate emulation requires out-of-distribution generalisation". — [arXiv 2511.20963](https://arxiv.org/html/2511.20963v2); [arXiv 2605.22248](https://arxiv.org/pdf/2605.22248)

### Inferences
- **Validation design.** Hold out the latest contiguous block (for example June, the closest to Jul-Aug in the austral dry season) as the main validation fold. Also run blocked K-fold by month. Prefer models that are good on the last block, not just on average.
- **Day-of-year features are risky** when the test months (Jul-Aug) are entirely outside the training range (Feb-Jun). A tree or NN extrapolating on day-of-year is unreliable. Prefer hour-of-day (cyclic) plus physically meaningful inputs (GFS fields carry the seasonal signal). If a seasonal feature is used, use one that is in-range, such as the GFS domain-mean T.
- **Retrain on all data** (including the validation month) for the final submissions, with the epoch count fixed from CV. June is the most test-like data, so leaving it out costs the most.
- **Bias correction for shift.** The climatology in the metric denominator is "hourly". If the per-pixel hourly mean of WRF shifts between Feb-Jun and Jul-Aug, a residual model may carry a systematic bias. GFS-anchored residuals (WRF minus upsampled GFS) are more shift-robust than residuals from the training-period climatology, because GFS itself carries the July signal. Compare both on the June block.
- **Adversarial validation** (classifier train-vs-test on GFS inputs) is cheap and can flag drifting input channels, but it is evidence-light as a winning trick.

### Gaps
- No winner write-up found that explicitly tackled an out-of-season test window (train months not overlapping test months) in a gridded weather Kaggle competition.
- WiDS 2023 winning methods were not found.

## Q4. Common pitfalls (leaderboard overfitting, shake-up) and how to pick the 2 final submissions

### Takeaway
The public leaderboard is a noisy, partial sample. With 10 submissions/day and a time-based public/private split, the standard defence is to trust a temporally faithful CV. Pick one submission that is best-by-CV (robust ensemble) and one hedge that is best-by-public-LB or structurally different, never two near-duplicates.

### Cited Findings
- Common advice: choose "your best model based on the leaderboard and your best based on your local validation results". If the leaderboard is distrusted, pick two very different models/ensembles with strong validation. — [DataCamp, Winning a Kaggle Competition in Python](https://campus.datacamp.com/courses/winning-a-kaggle-competition-in-python/modeling?ex=12)
- Practitioners report that ranks can fall far on the private leaderboard, and that CV is recommended for model selection. — [Machine Learning Mastery, Model Selection Tips From Competitive ML](https://www.machinelearningmastery.com/model-selection/); [The Kaggle Book summary, designing good validation](https://alibakh62.github.io/pages/content/book_summary/the_kaggle_book/designing_good_validation.html)
- Counter-evidence: a Zindi competitor chose 2 submissions by CV and found they underperformed on private. A hedge across different approaches is advisable. — [Zindi discussion](https://zindi.africa/discussions/15064)
- Another Zindi participant reported the best private submissions were also those with the best CV. — [Zindi discussion](https://zindi.africa/competitions/dataorg-financial-health-prediction-challenge/discussions/31247)
- AMS Solar is an example of a time-split public/private board where daily submissions (5/day) were allowed. Winners relied on internal contiguous CV. — [AMS summary](https://orbi.uliege.be/bitstream/2268/177115/1/SolarEnergyManuscript.pdf)

### Inferences
- **Public/private here is likely a split of 3-hourly test timestamps** (264 scored hours of 792; the exact split is unknown). If the split is random within Jul 2-Aug 4, public and private share the same regime and the shake-up should be moderate. If it is by date block, it can be larger. Check the competition page.
- **Pitfall: tuning ensemble weights or bias corrections on the public LB.** With about 4 variables × limited timestamps, LB-tuned constants overfit. Fit weights and bias on the June out-of-fold block instead, and use the LB only as a sanity check.
- **Suggested final pair:** (1) a CV-selected ensemble (several seeds/folds of the CNN/U-Net, plus a per-pixel GBDT blend, plus a metric-weighted loss), retrained on all data; (2) a hedge differing in one big axis (for example a GFS-residual target vs a climatology-residual target, or a public-LB-best variant), provided its CV is not clearly worse.
- **Pitfall: TTA with flips on geolocated fields** and day-of-year extrapolation (see Q2/Q3).

### Gaps
- Exact public/private split mechanics of hackathon-ia-pucp-2026 not checked.
- No quantitative shake-up statistics found for time-split weather competitions.

---

### Prioritized catalog for this setup (inference, ranked by expected impact / cost)

1. Metric-matched loss: per-variable (per-hour) standardization by climatology RMSE, so the loss is proportional to the score. Cheap, directly tied to the metric.
2. Residual target: predict WRF minus (bilinear/bicubic-upsampled GFS) or minus (per-pixel hourly climatology), and add static inputs (pixel lat/lon, a learned per-pixel embedding; WRF terrain is only allowed if derivable from official data). Sources: EDSR, residual U-Net downscaling, DeepRU.
3. Temporal-block CV with the last month as main holdout; final retrain on all data. Sources: AMS 1st place, Weather4cast transfer.
4. Seed/fold/snapshot ensemble of the CNN, with weights fitted per variable on OOF predictions. Sources: ClimSim, AMS, Weather4cast, H2O per-target weights.
5. Per-pixel GBDT blend partner (LightGBM on k-nearest GFS cells + hour + pixel ID + CNN OOF prediction). Source: AMS all winners.
6. Huber/L1 vs MSE ablation (an L2 metric does not guarantee MSE is best). Sources: EDSR, ClimSim.
7. Light post-processing: per-variable global bias/scale correction fit on the latest block (AMS ×1.01 analogue); optional spatial smoothing.
8. Auxiliary losses: spatial-gradient (difference) loss on output fields (analogue of the ClimSim 2nd-place vertical difference loss); multi-representation inputs.
9. Low priority / test carefully: EMA/SWA, pseudo-labeling on test inputs (confirm rules), adversarial validation, geometric TTA (likely harmful here).
