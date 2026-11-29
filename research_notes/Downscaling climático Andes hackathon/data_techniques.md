# Data-centric techniques for small-data DL downscaling (GFS 27 km -> WRF 3 km, Cordillera Blanca)

Context assumed throughout: input GFS grid 17x13 (RH %, T K, U, V), target WRF grid 70x35 (same variables), fixed DEM 70x35, ~2,935 hourly training samples (Feb-Jun 2024), test Jul-Aug 2024. Metric: 1 - mean_vars(RMSE / RMSE_hourly_climatology). Only official competition data may be used.

## Q1. Geometric symmetry: are flips/rotations or equivariant networks valid when the terrain is fixed?

### Takeaway
Plain geographic flips or rotations of the input alone are invalid. A joint flip of GFS input, WRF target and DEM, with the wind components sign-flipped, produces a *physically plausible but never-observed* "mirror world". It is approximate at best, because sun geometry, the diurnal cycle and the fixed GFS bias pattern are not mirror-symmetric. Use it only as low-probability regularization or pretraining, and A/B test it. Rotation-equivariant CNNs (e2cnn/escnn) have weak justification here, because the dataset is not "rotationally consistent". They are low priority.

### Cited Findings
- In geophysical SR augmentation, the transform must preserve the physical input-output relationship. Flips and 90-degree rotations are applied jointly to inputs and their matching targets — [Oya precipitation paper, arXiv 2511.10562](https://arxiv.org/pdf/2511.10562)
- No peer-reviewed downscaling study was found that evaluates flip/rotation augmentation specifically. In a neighboring geophysical task (solar flares), augmentation helped a little, and the "full" set (adding horizontal flips and rotations) did not clearly beat a "conservative" physically motivated subset — [arXiv 2308.15410](https://arxiv.org/pdf/2308.15410)
- Yasuda & Onishi define "rotational consistency" (the low/high-resolution pair is invariant under rotation) as necessary and sufficient for an SR model to learn rotational equivariance from data. A fluid system's symmetry may not carry over to a dataset that is not rotationally consistent, for example when rotation does not commute with how the low-resolution fields are generated. They make two SR CNNs for 2D velocity fields equivariant by sharing kernel weights across rotations — [arXiv 2202.11099](https://arxiv.org/abs/2202.11099v4)
- In turbulence SR, standard CNNs partly learn rotational symmetry without augmentation, because turbulence supplies "implicit rotational augmentation". Small scales are near-isotropic, while larger scales inherit anisotropy. Explicit rotational augmentation still improved generalization to unseen test data — [Balla et al., NeurIPS 2025, arXiv 2509.20683](https://arxiv.org/abs/2509.20683)
- An SO(3)-equivariant UNet for mixed scalar and vector fields on the sphere beat standard CNNs on *rotated* wind data. That is a forecasting/autoencoding study, not downscaling — [arXiv 2503.09456](https://arxiv.org/abs/2503.09456?context=cs)
- The SR-specific "geometric self-ensemble" (EDSR+) exists as a test-time technique in EDSR, the NTIRE 2017 winner — [Lim et al. 2017, arXiv 1707.02921](https://arxiv.org/abs/1707.02921)
- Wind CNN downscaling over the Alps (WRF 9 km -> 1 km, about 29k hourly samples) reported no data augmentation at all. It relied on static terrain predictors such as topography, LR-HR topography difference, slope, aspect and wind-topography interaction terms — [Dupuy et al. 2023, NPG 30:553](https://npg.copernicus.org/articles/30/553/2023/)

### Inferences
- **Valid joint transforms on this grid.** The 70x35 grid is non-square, so only the dihedral subset {identity, E-W flip, N-S flip, 180-degree rotation} keeps the shape; 90-degree rotations change the shape and are out. Each transform must act on GFS input, WRF target, DEM and any coordinate channels together:
  - E-W flip (x -> -x): U -> -U; V, T and RH unchanged.
  - N-S flip (y -> -y): V -> -V.
  - 180-degree rotation: both U and V negate.
  - Check the latitude ordering of each array (north-up vs south-up) and the WRF grid orientation (a Lambert/Mercator projection makes grid-relative U/V differ slightly from earth-relative). Apply the identical transform to the GFS 17x13 field.
- **Why joint flips are still approximate here.** These are reasoning-based inferences, not sourced:
  - The Cordillera Blanca is at about 9 S, where Coriolis is weak, so this source of asymmetry is small.
  - Insolation is not symmetric. An E-W flip turns morning-heated east-facing slopes into west-facing ones while the hour-of-day features stay the same. A N-S flip swaps the sun-facing (north-facing in austral winter) slopes. Both break the diurnal valley/slope-wind and T/RH cycles.
  - The GFS-vs-WRF systematic bias field is location-specific, and flipping teaches a mirrored bias that never occurs at test time.
  - Recommendation: if tried, apply with p around 0.1-0.25 or only during a pretraining phase, then fine-tune on unflipped data. Judge it by validation skill, not by intuition. Expect a neutral or negative effect for T and RH (strongly diurnal and terrain-locked) and possibly a small help for U/V.
- **Equivariant CNNs.** Inputs here always come with the same DEM orientation, so the dataset is not rotation-consistent in the Yasuda & Onishi sense. An e2cnn/escnn network (U/V as a vector field, T/RH/DEM as scalars) would only buy parameter efficiency, not extra data. The engineering cost is high for a hackathon. The library papers ([e2cnn, arXiv 1911.08251](https://arxiv.org/abs/1911.08251)) were not fetched this session.
- **Geometric self-ensemble at test time** is only meaningful if the model was trained with the same joint flips. Even then, it averages over mirror worlds that are not the test world. Prefer seed/fold/snapshot ensembles (see Q5).

### Gaps
- I found no study that quantifies joint flip augmentation (with vector sign handling) for terrain-locked regional downscaling. The effect has to be measured empirically on a held-out validation split.
- I found no source on how much insolation asymmetry degrades mirrored samples in tropical Andes valleys.

## Q2. Patch-based / random-crop training, coordinate and DEM channels

### Takeaway
Patch training is standard in large-domain downscaling (CorrDiff, DeepSD), mainly for memory and scalability. On a tiny 70x35 grid it adds no new information, only a translation-style regularization. If used, keep absolute position (lat/lon or normalized i/j) and DEM as channels so the model still knows where it is. Infer on the full grid, or on overlapping tiles with blending.

### Cited Findings
- CorrDiff (25 km ERA5 -> 2 km WRF over Taiwan) is a two-stage model: a UNet regression for the mean, then a diffusion model for the residual — [arXiv 2309.15214](https://arxiv.org/html/2309.15214v4)
- NVIDIA PhysicsNeMo's patch-based CorrDiff splits the target region into smaller subsets during training and generation, for memory-constrained environments or large domains — [PhysicsNeMo CorrDiff docs](https://docs.nvidia.com/physicsnemo/25.08/physicsnemo/examples/weather/corrdiff/README.html)
- A 2026 follow-up trains on random 128x128 km patches. At inference it uses overlapping tiles (stride 112 km) with linear blending, which keeps group-normalization statistics consistent with training — [arXiv 2610.33482](https://arxiv.org/pdf/2610.33482)
- DeepSD (stacked SRCNN) trains on 38x38 sub-images and feeds high-resolution elevation at each stacked stage as an auxiliary input — [DeepSD, arXiv 1703.03126](https://arxiv.org/pdf/1703.03126); [code](https://www.github.com/tjvandal/deepsd)
- Adding static high-resolution fields (topography, land-sea mask) was examined in Höhlein et al.'s comparative study of four CNNs for wind downscaling (31 -> 9 km). Their U-Net "DeepRU" performed best, and deep CNNs replicated variance best in mountainous areas — [Höhlein et al. 2020, arXiv 2008.12257](https://arxiv.org/pdf/2008.12257)
- Wind-Topo associates multi-scale atmospheric states with high-resolution topography (50 m). Against alpine stations, it cut COSMO-1 bias and MAE from 0.72 / 1.77 m/s to -0.07 / 1.21 m/s — [Dujardin & Lehning 2022, QJRMS](https://infoscience.epfl.ch/record/293316)
- Dupuy et al. used topography, LR-HR topography difference, land-sea mask, slope, aspect and wind-topography interaction predictors (35 predictors in total) — [NPG 2023](https://npg.copernicus.org/articles/30/553/2023/)

### Inferences
- **DEM-derived channels** are cheap, legal (official DEM) and well supported: elevation, slope, aspect (as sin/cos), Laplacian/curvature, LR-HR elevation difference, and a terrain-position index.
  - Compute the LR-HR difference by coarsening the DEM to the GFS footprint and re-interpolating.
  - Add normalized i/j or lat/lon coordinate channels (the CoordConv idea; [Liu et al., arXiv 1807.03247](https://arxiv.org/abs/1807.03247), not fetched this session). Alternatively, add a learned per-pixel embedding (a free 70x35xC parameter map). With a fixed domain, a learned bias map is the simplest way to absorb location-specific climatology.
- **Random crops** (for example 48x32 out of 70x35) with coordinate and DEM channels act like dropout over context. Consider them only if the full-grid model overfits.
  - GFS context: crop the GFS field consistently (its footprint is larger than the WRF domain, about 460x350 km vs 210x105 km), or keep the full GFS field as global context.
  - Normalization: use GroupNorm/LayerNorm or none (EDSR removed BN, see Q5). Train/infer consistency issues are small at full-grid inference.
- The data-scarcity lever is location-specific static information (DEM features plus a learned location embedding), not crops.

### Gaps
- I found no study measuring patch training vs full-domain training on very small fixed grids (under 100x100).

## Q3. Physical consistency: U/V vs speed/direction, RH bounds, T-RH consistency, hard constraints

### Takeaway
The metric is RMSE on U and V, so predict U and V directly with an MSE-type loss; speed/direction parameterizations target a different objective. Enforce RH in [0,100] with a bounded output or with clipping, which can never increase RMSE when the truth lies in bounds. Do **not** impose mass-conservation hard constraints between the GFS input and the WRF output: they come from different models, and such constraints hurt when the data violates them.

### Cited Findings
- Dupuy et al. predicted U/V. For *speed*, they used a pinball-inspired loss (tau = 0.3, epsilon = 4.3 m/s) to remove the negative speed bias that MSE produces. For *direction*, they used a separate CNN on normalized (u, v) with a unit-norm penalty (alpha = 0.2). Predicting direction directly with a cosine loss performed poorly, likely because of the 0/360-degree discontinuity. Results: speed MAE 1.02 -> 0.69 m/s, direction MAE 25.9 -> 15.5 degrees — [NPG 2023](https://npg.copernicus.org/articles/30/553/2023/)
- Harder et al.'s hard constraint layers enforce that the mean of each HR super-pixel equals the LR pixel:
  - additive: y = ỹ + x - mean(ỹ)
  - multiplicative: y = ỹ·x / mean(ỹ)
  - softmax: y = exp(ỹ)·x / mean(exp(ỹ)), which also guarantees nonnegativity
  - scaled additive
  — [Harder et al., arXiv 2208.05424](https://arxiv.org/html/2208.05424v9)
- When LR is a true coarsening of HR, the constraints *improved* RMSE as well:
  - ERA5 TCW 4x: 0.657 unconstrained vs 0.575-0.606 constrained.
  - ERA5 temperature: 0.459 -> 0.270.
  - Soft constraints (loss penalty) worsened RMSE in every case shown.
  - Inference-time clipping of negatives helped only slightly (0.661 -> 0.657).
  — [Harder et al.](https://arxiv.org/html/2208.05424v9)
- When LR and HR come from *different simulations*, the constraint holds only approximately:
  - WRF temperature: 0.952 -> 0.950, negligible.
  - NorESM: the unconstrained model was best (2.348 vs about 2.885).
  - The authors warn that a biased LR input passes its bias into the HR prediction through the constraint.
  — [Harder et al.](https://arxiv.org/html/2208.05424v9)

### Inferences
- **U/V vs speed/direction.** The minimizer of expected squared error on U and V is the conditional mean of each component. Predicting speed and direction separately and recombining gives a different estimator (mean speed times mean direction is not the mean vector), which can only match or worsen U/V RMSE in expectation. Keep U/V outputs with MSE loss. Speed or direction terms are at most a small auxiliary loss (they help realism, not the metric). Normalize U and V with the *same* scale factor if you want to keep rotation structure; per-component standardization is fine for the metric.
- **RH bounds.**
  - Output option: RH = 100·sigmoid(z). This is the same idea as Harder's bounded softmax layer, and with lambda-tuning it stays near-linear in the bulk.
  - Clipping option: clip to [0,100] at inference. Clipping is a projection onto a convex set that contains the truth, so it never increases per-sample squared error (math reasoning, not a paper).
  - Sigmoid outputs can saturate gradients near 100% RH (cloudy/wet-season valleys). Simple clipping is the safer default; try the sigmoid head as an A/B.
  - Check whether WRF RH in the training data ever exceeds 100 (WRF can report slight supersaturation relative to water). If it does, clip to the observed maximum instead.
- **No hard mass constraint from GFS.** GFS and WRF are different models (the NorESM-type case in Harder et al.), so a hard constraint ties predictions to GFS's coarse means and biases. Two safer alternatives:
  - Use the *coarsened WRF* constraint only during a pseudo-pair pretraining stage (see Q4), where it is exact.
  - Or predict a residual over interpolated GFS without any constraint.
- **T-RH consistency.** T and RH are linked through saturation vapor pressure (RH = e/e_s(T)). One option is to predict T and a moisture variable less tied to T, then derive RH with a Magnus/Tetens formula; this needs pressure, which can be approximated from DEM elevation with the hypsometric relation. That is an untested idea. Because the metric scores RH directly, derived RH could amplify T errors into RH errors, so validate it before adopting it.

### Gaps
- I found no downscaling study that quantifies enforcing T-RH thermodynamic consistency vs predicting RH directly under an RMSE metric.
- Dupuy's paper did not report U/V RMSE for the speed-loss model, so the speed-loss vs MSE trade-off on U/V RMSE is unquantified.

## Q4. Value/time-space augmentation and synthetic pairs (noise, lag dropout, mixup/C-Mixup, temporal interpolation, pseudo-GFS from coarsened WRF)

### Takeaway
The most promising "extra data" trick that stays within the rules is building pseudo-LR inputs by coarsening the official WRF targets (the "perfect framework" in RCM-emulator terms). Use it as pretraining or auxiliary pairs, then fine-tune on real GFS -> WRF, because real GFS differs from coarsened WRF (the "imperfect framework" is harder). For regression, plain mixup can create wrong labels; C-Mixup (label-similarity pair sampling) is the evidence-backed variant. Input noise and lag dropout are cheap regularizers, with no domain-specific evidence found.

### Cited Findings
- Vanilla mixup applied directly to regression "may yield arbitrarily incorrect labels". C-Mixup samples pairs with probability based on label similarity and reports gains of 6.56% (in-distribution), 4.76% (task generalization) and 5.82% (out-of-distribution robustness) over the best prior approach on 11 datasets. The authors also give theory showing lower MSE than vanilla mixup or feature-similarity mixup — [Yao et al., NeurIPS 2022, arXiv 2210.05775](https://arxiv.org/abs/2210.05775); [code](https://github.com/huaxiuyao/C-Mixup)
- RCM emulators (Doury/Boé line) train on **upscaled RCM predictors** so that the network learns the RCM's downscaling function, because GCM and RCM differ at large scales — [EGU2020 presentation](https://presentations.copernicus.org/EGU2020/EGU2020-13434_presentation.pdf)
- The "perfect" framework (upscaled-RCM predictors) vs the "imperfect" framework (real GCM predictors): imperfect-framework training "is more challenging and leads to model-dependent patterns" — [Climate Dynamics 2024, s00382-024-07350-8](https://link.springer.com/article/10.1007/s00382-024-07350-8)
- Perfect-model settings "isolate the RCM downscaling function" from GCM-RCM inconsistencies that "may otherwise limit transferability" — [arXiv 2606.14570](https://arxiv.org/pdf/2606.14570)
- Transferability experiments used bias-adjusted GCM predictors obtained by "a simple monthly adjustment of mean values (relative to the upscaled RCM)" — [arXiv 2311.03378](https://arxiv.org/pdf/2311.03378)
- PP-style training learns a low-to-high-resolution mapping; MOS-style training (model output -> target) also includes bias correction — [Harder et al.](https://arxiv.org/pdf/2208.05424); VALUE synthesis: [Maraun et al. 2019](https://research.birmingham.ac.uk/files/59150953/maraun_etal_2019_synthesis.pdf)
- DeepSD itself was trained on pairs made by upscaling a high-resolution product and was applied to coarse inputs — [DeepSD, arXiv 1703.03126](https://arxiv.org/pdf/1703.03126)
- The turbulence-SR study built low-resolution inputs by box-filtering and 4x downsampling the HR fields — [arXiv 2509.20683](https://arxiv.org/abs/2509.20683)

### Inferences
- **Legitimacy of pseudo-GFS from WRF.** It uses only official competition data (the WRF targets of the training period), so it should comply with the "official data only" rule. Confirm with the organizers' rules text; this is an interpretation, not a source. It must never use test-period targets, which don't exist anyway.
- **How to build pseudo-pairs.**
  - Block-average WRF to roughly a 27 km footprint and resample onto the *exact GFS 17x13 grid geometry* over the overlapping area. The GFS footprint (~460x350 km) is larger than the WRF domain (~210x105 km), so the non-overlapping GFS pixels must be filled: with real GFS values for that hour (a hybrid input), or masked.
  - Randomize the degradation for augmentation: kernel (box/Gaussian), sub-grid offset, additive noise matched to GFS-minus-coarsened-WRF residual statistics, and a mean bias drawn from the empirical GFS-WRF difference distribution. This is the classic "degradation modeling" route of blind SR, which teaches robustness to the real-input gap.
  - Schedule: pretrain on pseudo-pairs, then fine-tune on real pairs; or co-train with a flag channel (real = 1, pseudo = 0) and set the flag to 1 at inference.
- **Main caveat.** Pseudo-pairs teach "spatial detail given perfect coarse fields" but not "GFS bias correction", which is likely a large share of the error in complex terrain. Evaluate only on real GFS validation pairs.
- **C-Mixup for fields.** Mix (x_i, y_i) and (x_j, y_j) with j sampled by target similarity (for example a Gaussian kernel on a low-dimensional embedding of y, such as domain-mean T/RH/U/V or PCA scores), with a Beta(alpha, alpha) mixing weight. Physical caveat: a convex combination of two fields is not a valid atmospheric state when nonlinear terrain effects differ (inversions, flow blocking, RH saturation). Restricting to label-similar pairs, as C-Mixup does, limits this. **Temporal interpolation** between adjacent hours is a special case of label-similar mixing and is physically the safest version.
- **Gaussian noise on GFS inputs.** Small noise (for example 0.05-0.2 SD in standardized units) is a cheap robustness regularizer against GFS errors. No downscaling-specific evidence was found. Tune the amplitude per variable on validation.
- **Lag dropout and shuffling over a 3-hour window.** Randomly zeroing (with a mask channel) or replacing one or two input lags pushes the model to use the current hour and reduces over-reliance on any single lag. Shuffling lag order destroys temporal-derivative information (tendencies), so prefer dropout over shuffle.
- **Seasonal shift.** Training is Feb-Jun (wet to dry transition) and test is Jul-Aug (core dry season, from my general knowledge of the Andean climate, not sourced here). Augmentations that widen the input distribution (noise, C-Mixup, pseudo-pairs with random biases) target exactly the OOD-robustness setting where C-Mixup reported its largest relative gain. Validate on the latest training block (for example June) as a proxy for July-August.

### Gaps
- I found no published quantitative comparison of perfect vs imperfect framework performance (upscaled-RCM vs raw GCM predictors) for this kind of setup.
- I found no geophysical-downscaling evaluation of mixup, C-Mixup, input-noise or lag-dropout augmentation.
- I found no source evaluating "blind-SR" style randomized degradations for weather downscaling specifically.

## Q5. Super-resolution-specific architecture and loss tricks: which remain valid with fixed terrain and a non-integer scale?

### Takeaway
High value and valid: residual learning over an interpolated (or climatology) baseline, interpolate-then-conv or a coordinate-query (LIIF-style) decoder, DEM and coordinate channels, no BatchNorm, and MSE loss weighted per variable to mirror the metric. Gradient/spectral losses improve realism but tend to cost RMSE, so skip them or use a tiny weight. PixelShuffle does not fit naturally: 17x13 -> 70x35 is a non-integer, anisotropic scale (about 4.1x by 2.7x), and the grids are not nested. Geometric self-ensemble is invalid unless trained with joint flips; use seed/fold/snapshot ensembles instead.

### Cited Findings
- EDSR removed BatchNorm because it "limits the network's range flexibility", which saved about 40% of training memory vs SRResNet. It used residual scaling to stabilize wide networks and a geometric self-ensemble (EDSR+), and ranked first in NTIRE 2017 — [Lim et al. 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/papers/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.pdf); [arXiv 1707.02921](https://arxiv.org/abs/1707.02921)
- CorrDiff's design is residual: the UNet predicts the conditional mean, and the diffusion stage only models the residual — [arXiv 2309.15214](https://arxiv.org/html/2309.15214v4)
- LIIF predicts the value at a continuous coordinate from nearby deep features plus the coordinate. It supports size-varied ground truths and arbitrary output resolutions, and it extrapolated to x30 at test time — [Chen et al., CVPR 2021, arXiv 2012.09161](https://arxiv.org/abs/2012.09161)
- A-LIIF notes that LIIF suffers structural distortion and ringing at edges because all pixels share one model — [arXiv 2208.04318](https://arxiv.org/abs/2208.04318)
- MSE-trained SR outputs are overly smooth — [arXiv 2109.09076](https://arxiv.org/pdf/2109.09076)
- In FastNet, spectral or gradient losses alone slightly worsened RMSE; combined, they came close to MSE-level RMSE with better physical realism. The authors frame the RMSE-vs-spectral trade-off (double penalty) as unavoidable — [FastNet, arXiv 2509.17601](https://arxiv.org/html/2509.17601v1)
- In an extreme-heat downscaling ablation over 15 loss configurations, the gradient loss mattered most for sharp gradients (a realism target, not an RMSE target) — [arXiv 2609.40140](https://arxiv.org/pdf/2609.40140)
- A PSD (spectral) loss improved geographic generalization in climate downscaling — [arXiv 2510.13722](https://arxiv.org/html/2510.13722v1)
- Höhlein et al.: deep U-Net-style CNNs (DeepRU) beat shallower CNNs and multilinear regression for wind downscaling, especially in mountainous areas and at high magnification — [arXiv 2008.12257](https://arxiv.org/pdf/2008.12257)

### Inferences
- **Residual target (highest value).** Predict y - b, where b is one of:
  - bilinear/bicubic-interpolated GFS on the WRF grid,
  - the per-pixel hourly training climatology of WRF (mean by pixel x hour-of-day),
  - or a cheap linear/ridge model.
  The metric normalizes by the hourly-climatology RMSE, so a climatology-anomaly residual directly targets the "beat climatology" part of the score. Consider stacking: climatology + ridge on GFS anomalies + CNN on the residual.
- **Upsampling path.** The scale is non-integer and the grids are not nested (different projections and footprints). Two options:
  - (a) Regrid GFS onto the 70x35 WRF grid (bilinear in lat/lon) and run a full-resolution UNet with DEM and coordinate channels. This is the simplest and most robust.
  - (b) Encode GFS at native 17x13 (keeping the full wider context) and decode with a LIIF-style MLP queried at each WRF pixel's geographic coordinate, plus DEM features at that pixel. This handles any scale and misalignment.
  PixelShuffle ([ESPCN, arXiv 1609.05158](https://arxiv.org/abs/1609.05158), not fetched) or transposed convolution would need an integer factor, for example upsampling 4x then resampling or cropping, which adds a misalignment step. Option (a) is the recommended hackathon default; (b) is a stretch goal.
- **Learned upsampling from the native grid vs pre-interpolated input.** Pre-interpolation keeps the network fully convolutional on the target grid and lets DEM channels align pixel-by-pixel. A native-grid encoder preserves the larger GFS context (synoptic flow upstream of the cordillera). A hybrid is to feed the interpolated GFS plus a global context vector (pooled from the full 17x13 GFS field) through FiLM/broadcast.
- **Loss = metric.** Train with per-variable MSE on the original physical scale, weighted by 1/RMSE_hourly_climatology_var², or equivalently compute RMSE_var / RMSE_clim_var per batch. This aligns the training objective with the competition score. Avoid L1, perceptual, GAN or diffusion objectives for the final submission, because they optimize something other than RMSE (the conditional median, or sharpness).
- **Deep supervision and multi-scale losses.** An auxiliary MSE on intermediate decoder outputs, or on coarsened predictions vs coarsened targets, is RMSE-compatible and may help optimization on small data. No source was found quantifying it for downscaling.
- **Test-time ensembling (valid variants).**
  - Average K seeds / K CV folds / snapshot checkpoints. Averaging reduces variance, which always helps the RMSE of a mean predictor.
  - Average predictions under small input noise (noise TTA).
  - Flip-TTA only if trained with joint flips, and validate it.
- **Stability.** Avoid BatchNorm on a ~3k-sample set (EDSR reasoning); use GroupNorm or none, residual scaling, weight decay and early stopping on a time-blocked validation set.

### Gaps
- I found no source quantifying LIIF-style decoders vs regrid+UNet on non-integer-scale weather downscaling.
- I found no source quantifying deep supervision or multi-scale losses for downscaling RMSE.
- The modified spherical-harmonic loss (arXiv 2501.19374) claims to reduce blurring "without the usual trade-off", but I could not confirm its RMSE results.

## Q6. Data cleaning and normalization (per-pixel standardization, hourly anomalies, RH transforms, missing hours)

### Takeaway
Per-pixel, per-hour-of-day anomaly targets (WRF minus hourly climatology), scaled by per-pixel SD, are the natural representation for a climatology-normalized RMSE metric. RH transforms (logit, Box-Cox) change what the loss optimizes; if used, compute the loss after the inverse transform, in % units. Mask missing hours; never interpolate targets across gaps for the validation set.

### Cited Findings
- The competition metric normalizes RMSE by the RMSE of the hourly climatology per variable (task statement; no external source).
- Harder et al. show that a constraint or transform tied to a biased LR input can transfer that bias into the HR output — [arXiv 2208.05424](https://arxiv.org/html/2208.05424v9)
- I found no external source on per-pixel standardization or RH-logit transforms in downscaling benchmarks within this session's search budget.

### Inferences
- **Target normalization.** z = (y - clim[pixel, hour]) / sd[pixel] (or sd[pixel, hour] if enough samples per hour: about 2,935 / 24 ≈ 122 per hour-of-day, which is acceptable for a mean, noisier for an SD).
  - Compute clim/sd on training folds only.
  - The Feb-Jun climatology differs from Jul-Aug (dry season). The metric's "hourly climatology" baseline must be computed somewhere, and whether the organizers compute it from training or test-period data is unknown (see Gaps). If from test-period WRF, the model must beat a baseline that already "knows" the Jul-Aug mean. That makes bias correction of the seasonal mean shift (driven by GFS inputs) critical, and a pure training-climatology residual is risky; the GFS anomaly must carry the seasonal signal.
- **Inputs.**
  - Standardize GFS per variable (global, or per GFS pixel).
  - Add hour-of-day and day-of-year as sin/cos. Be cautious: day-of-year extrapolates out of range for Jul-Aug, so prefer GFS-derived seasonal signals or omit day-of-year.
  - Add GFS anomalies vs GFS hourly climatology as extra channels.
- **RH.** If using logit(RH/100) for inputs, clip to [0.5, 99.5] first. For the output, prefer predicting RH in % (or a residual in %) with an MSE loss, then clip to [0,100] (see Q3). Box-Cox is unnecessary for a bounded, non-skewed variable like RH.
- **U/V.** Standardize with a shared scale to keep vector geometry, and do not center per pixel if using flip augmentation (the mean would then need flipping too). Otherwise, per-pixel centering is fine.
- **Missing hours.**
  - Drop samples with missing targets.
  - For missing GFS lags in a 3-hour window, use a zero-fill plus mask channel. This doubles as the lag-dropout augmentation from Q4.
  - Use time-blocked CV (for example by month, or by contiguous 1-2 week blocks) to avoid leakage from strong hour-to-hour autocorrelation. Random splits will overestimate skill.
- Check the data for WRF spin-up artifacts (if WRF was run in daily cycles), constant/frozen fields and RH > 100 before training. These are generic QC steps, not sourced.

### Gaps
- Whether the metric's hourly climatology is computed from training-period or test-period WRF is unknown, and it materially changes strategy. Ask the organizers or read the competition rules.
- I found no literature evidence comparing logit-RH vs raw-RH training under an RMSE-on-% metric.

## Q7. Ranked catalog: what to implement first (expected gain vs effort for this competition)

### Takeaway
Rank by (expected RMSE skill gain) / (implementation time), given ~3k samples, a fixed domain and an RMSE-vs-hourly-climatology metric. Residual/anomaly targets, DEM and coordinate channels, metric-aligned loss, time-blocked CV and ensembling come first. Pseudo-pairs from coarsened WRF are next. Joint flips and equivariant networks come last.

### Cited Findings
- Residual/mean-plus-residual design: CorrDiff — [arXiv 2309.15214](https://arxiv.org/html/2309.15214v4); EDSR — [arXiv 1707.02921](https://arxiv.org/abs/1707.02921)
- Static terrain predictors are central in complex-terrain wind downscaling — [Dupuy et al. 2023](https://npg.copernicus.org/articles/30/553/2023/); [Wind-Topo](https://infoscience.epfl.ch/record/293316); [Höhlein et al.](https://arxiv.org/pdf/2008.12257)
- C-Mixup gains, especially out of distribution — [arXiv 2210.05775](https://arxiv.org/abs/2210.05775)
- Perfect-framework pretraining on upscaled high-resolution model output — [EGU2020](https://presentations.copernicus.org/EGU2020/EGU2020-13434_presentation.pdf); [Doury et al. 2024](https://link.springer.com/article/10.1007/s00382-024-07350-8)
- Hard constraints hurt when LR and HR come from different models — [Harder et al.](https://arxiv.org/html/2208.05424v9)
- Spectral and gradient losses trade away RMSE — [FastNet](https://arxiv.org/html/2509.17601v1)

### Inferences
Ranked list. Effort is S/M/L, gain is my judgment from the cited evidence plus reasoning, not measured:

| Rank | Technique | Expected effect on this metric | Effort | Validity notes |
|---|---|---|---|---|
| 1 | Residual target over hourly per-pixel WRF climatology and/or regridded GFS (stacked ridge -> CNN) | Large | S | Always valid |
| 2 | Loss = per-variable MSE weighted by 1/RMSE_clim² (metric-aligned), in physical units | Medium-Large | S | Always valid |
| 3 | DEM-derived channels (elevation, slope, aspect sin/cos, curvature, LR-HR elevation diff) + coordinate channels / learned per-pixel embedding | Medium-Large | S | Valid; terrain is fixed and official |
| 4 | Time-blocked CV + ensembling over folds/seeds/snapshots | Medium | S | Valid; variance reduction |
| 5 | Regrid GFS -> 70x35 + small UNet (GroupNorm/no BN, dropout, weight decay, early stopping); keep pooled full-GFS context vector | Medium | S-M | Valid; handles non-integer scale |
| 6 | Clip RH to [0,100] (or sigmoid head); predict U/V (not speed/dir) | Small, never negative (clipping) | S | Valid |
| 7 | Gaussian input noise + lag dropout with mask channels | Small-Medium (robustness to seasonal shift) | S | Valid; tune amplitude |
| 8 | Pseudo-GFS pairs from coarsened WRF with randomized degradations -> pretrain, then fine-tune on real GFS | Medium for detail, uncertain for bias correction | M | Uses official data only; must validate on real GFS |
| 9 | C-Mixup / temporal-neighbor interpolation of samples | Small-Medium, uncertain | M | Valid if label-similar pairs; physical-linearity caveat |
| 10 | LIIF-style coordinate decoder from native 17x13 encoder | Uncertain | M-L | Valid; elegant for misaligned grids |
| 11 | Joint flips (input+target+DEM, U/V sign flips) at low probability or pretraining only; flip-TTA only if trained so | Uncertain, possibly negative for T/RH | S | Approximate symmetry only (insolation, GFS bias) |
| 12 | Gradient/spectral/perceptual losses | Likely negative for RMSE | S | Use only as tiny auxiliary weight, if at all |
| 13 | Hard mass-conservation constraint vs GFS input | Likely negative | S | Invalid premise (different models) |
| 14 | e2cnn/escnn rotation-equivariant network | Unlikely gain, high cost | L | Dataset not rotation-consistent |

### Gaps
- None of these rankings is backed by a head-to-head experiment on this exact setup. They need on-site ablations with time-blocked validation (for example, train Feb-May, validate June, as the closest proxy for Jul-Aug).
