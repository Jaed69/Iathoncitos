# Deep learning architectures for regional downscaling (GFS 27 km -> WRF 3 km, Cordillera Blanca)

Scope note: about 15 tool calls. Several primary PDFs could not be fully read: Höhlein et al. 2020 was over the size limit, the Dupuy et al. NPG PDF timed out, and the PUCP Andes paper sits behind a bot wall. Numbers below come only from pages that were actually read. Anything else is listed under Gaps.

## Which architectures perform best for deterministic RMSE-type metrics?

### Takeaway
Use a deterministic network trained with MSE, L1 or Charbonnier loss that learns a residual on top of interpolated input. The best options are a U-Net, an EDSR-style ResNet, or a Swin transformer (SwinIR/Swin2SR). The transformers edge out U-Net and EDSR by a small margin, at roughly 7x the training cost. Fourier neural operators do worse than SwinIR and EDSR on standard downscaling. Diffusion (CorrDiff) does not beat its own regression U-Net on MAE in a meaningful way. GAN results do not show RMSE gains, and RMSE-trained networks win on RMSE.

### Cited Findings
- **Swin2SR vs U-Net vs DeepESD, ERA5 -> CERRA near-surface temperature (Iberia).** Annual RMSE (K): bicubic 1.30, DeepESD 1.00, UNet 0.96, Swin2SR 0.92. Annual MAE: bicubic 1.01, DeepESD 0.75, UNet 0.72, Swin2SR 0.68. Swin2SR ranks first in every season (DJF/MAM/JJA/SON RMSE 0.91/0.89/0.96/0.89, against UNet 0.97/0.92/1.00/0.94).
  - Both Swin2SR and UNet are about 30M params; DeepESD is about 300M.
  - Training time on one V100: 10 h for UNet, 72 h for Swin2SR.
  - Loss is Charbonnier, with early stopping when validation loss does not improve by at least 1% over 10 epochs.
  - All three deep models learn residuals over bicubic interpolation.
  - The paper also gives UNet's RMSE as 0.99 in its text, against 0.96 in Table 1.
  - Source: [Pérez et al. 2024, arXiv 2410.12728](https://arxiv.org/html/2410.12728v1)
- **SwinIR, EDSR, SRCNN and neural operators, ERA5 -> ERA5 wind speed at 8x (standard downscaling).** MSE in (m/s)^2: bicubic 1.23, SRCNN 1.14, EDSR 0.51, SwinIR 0.36, vanilla FNO 1.36, DFNO 0.75, DUNO 0.69, DAFNO 0.65, DCNO 0.45.
  - SwinIR also has the best MAE: 0.38 m/s, against 0.73 for bicubic and 0.44 for EDSR.
  - Vanilla FNO is worse than bicubic.
  - The authors' takeaway is that "SwinIR outperforms every other model in both the standard and zero-shot downscaling." All Downscaling-NO models were trained with MSE.
  - Source: [Sinha et al., "On the Effectiveness of Neural Operators at Zero-Shot Weather Downscaling", arXiv 2409.13955](https://arxiv.org/pdf/2409.13955v1)
- **CorrDiff (Taiwan, ERA5 25 km -> 2 km WRF-like, 4 outputs incl. t2m, u10, v10, radar).** MAE for t2m / u10 / v10: UNet regression 0.64 / 1.10 / 1.21; CorrDiff ensemble mean 0.65 / 1.08 / 1.19; random forest 0.81 / 1.14 / 1.26; ERA5 interpolation 0.97 / 1.17 / 1.27.
  - The diffusion stage changes deterministic error by at most about 0.02. It is slightly worse for t2m and slightly better for winds.
  - The authors call the MAE degradation "slight" and "expected."
  - Training cost was about 2M steps for the regression UNet, plus 28M EDM steps on 16 DGX nodes. That is far beyond a hackathon budget.
  - Source: [Mardani et al., CorrDiff, arXiv 2309.15214v4](https://arxiv.org/html/2309.15214v4)
- **Interpolation gains are uneven across variables.** In CorrDiff, the learned models cut t2m MAE by about 34% vs interpolation (0.97 -> 0.64) but 10 m winds by only about 5-6% (1.17 -> 1.10, 1.27 -> 1.21). Wind is the hardest variable to improve. Source: [Mardani et al.](https://arxiv.org/html/2309.15214v4)
- **GAN vs RMSE-trained networks.** In precipitation work, the RMSE-trained RCNN "achieves the best RMSE, which is unsurprising since it was specifically trained to optimize this metric." The GAN won only on log-spectral distance. Source: [Leinonen et al., arXiv 2005.10374](https://arxiv.org/pdf/2005.10374)
- In a second precipitation GAN study, the GAN ensemble-mean RMSE was only marginally better than a deterministic MSE CNN. Single GAN samples were judged on realism, not RMSE. Source: [Harris et al., arXiv 2204.02028](https://arxiv.org/pdf/2204.02028)
- A 2026 GMD comparison of CNN, GAN and diffusion for precipitation states that deterministic CNNs "often yield overly smooth predictions." Diffusion gives the most physically coherent structure but at much higher cost. Source: [GMD 19, 7545, 2026](https://gmd.copernicus.org/articles/19/7545/2026/gmd-19-7545-2026.pdf)
- **U-Net CNNs on WRF wind (SE France, including the SW Alps).** Statistical downscaling of WRF wind cuts error by about 40% vs the 9 km WRF forecast. Source: [Dupuy et al., NPG 30, 553, 2023](https://npg.copernicus.org/articles/30/553/2023/npg-30-553-2023.pdf). The figure comes from a search snippet; the full text could not be read.
- **Höhlein et al. 2020 (ERA5 31 km -> HRES 9 km, 100 m wind, Alps).** The study compared four CNN architectures against multi-linear regression. Its U-Net-based DeepRU gave "superior downscaling quality," and inference takes under 10 ms. Source: [Höhlein et al., Meteorol. Appl. 2020, arXiv 2008.12257](https://arxiv.org/abs/2008.12257v2)
- **TerraWind (terrain-aware wind downscaling, Eastern China).** It reports a 25.6% lower wind-speed RMSE and 35.3% lower MAE vs four DL baselines. Source: [GRL Dec 2024 via DOAJ](https://doaj.org/article/e1db8867007244b0bc7c80cdc23ce87e) (search snippet)
- **TAUT (hybrid U-Net + Swin + 3D conv + terrain-adaptive module, 2 m T, SW China).** It beats bilinear, SRCNN, U-Net and EDVR on every metric (MAE, RMSE, COR, ACC, PSNR, SSIM). Source: [Remote Sensing 18(3) 416, 2026](https://www.mdpi.com/2072-4292/18/3/416) (exact numbers not retrieved)

### Inferences
- The margin from a transformer is small: about 4% in RMSE over U-Net in Pérez et al. (0.92 vs 0.96 K). A strong U-Net/ResNet is the best cost/benefit choice for a few-day budget on about 3k samples. Transformers are data-hungry, and both benchmarks used years of data.
- The current gap is 0.43 vs 0.52. That is likely more about inputs, residual target and recipe than about swapping U-Net for Swin.
- Diffusion and GANs should be excluded for an RMSE metric. At best they match the regression backbone (CorrDiff), and they cost far more.
- Vanilla FNO should be skipped. It is worse than bicubic in the benchmark above.

### Gaps
- No ConvLSTM or temporal-model downscaling paper with RMSE numbers was retrieved. The benefit of the t-2..t window over channel stacking is unverified.
- Exact RMSE numbers for Höhlein's DeepRU and the other models were not retrieved because the PDF was too large.
- No direct ESRGAN vs MSE-U-Net RMSE comparison for wind or temperature was found. The evidence is from precipitation only.
- The PUCP study "Generating high-resolution climate data in the Andes using artificial intelligence" (temperature, RH, u, v vs WRF, with RNN keywords) could not be accessed. Source: [PUCP CRIS](https://cris.pucp.edu.pe/es/publications/generating-high-resolution-climate-data-in-the-andes-using-artifi/)

## How do papers inject topography and static fields, and what gains are reported?

### Takeaway
The dominant practice is to concatenate high-resolution static fields (orography, land-sea mask, roughness, positional or lat/lon embeddings) as input channels at target resolution. Some models instead route them through a separate covariate-embedding encoder. The clearest quantified wind gain is about 10-13% lower RMSE.

### Cited Findings
- **Canadian HRDPS wind downscaling (GDPS about 20 km -> HRDPS 2.5 km, u10/v10).** Adding orography, land-water mask and roughness length as HR conditioning through a covariate-embedding path cut median RMSE:
  - u10: 1.142 -> 0.997 m/s (about -12.7%)
  - v10: 1.116 -> 1.015 m/s (about -9.1%)
  - Bilinear reaches u10 RMSE 1.224 and nearest neighbour 1.252.
  - The generator is a U-Net with residual-in-residual dense blocks and pixel-shuffle.
  - The checkpoints compared differ.
  - Source: [arXiv 2412.06958](https://arxiv.org/html/2412.06958v3)
- **Sha et al. 2020 (UNet, 0.25° -> 4 km daily TMAX/TMIN over the complex terrain of the western US).** Inputs are HR elevation, LR elevation and LR temperature.
  - The UNet-AE variant adds an extra output branch that reconstructs HR elevation, an auxiliary loss. It allows semi-supervised fine-tuning.
  - UNet-AE reaches more than 10% lower MAE than the original UNet on an unseen domain.
  - Source: [Sha et al., JAMC 2020 (UCAR record)](https://impacts.ucar.edu/en/publications/deep-learning-based-gridded-downscaling-of-surface-meteorological-4/)
- **Höhlein et al.** explicitly tested topography, land-sea mask, geopotential height and surface roughness as extra predictors for CNN wind downscaling. The magnitude of the gain was not retrieved. Source: [arXiv 2008.12257](https://arxiv.org/abs/2008.12257v2)
- **CorrDiff** uses "static grid embeddings" plus 4 channels of sinusoidal positional embedding rather than listing raw lat/lon. Source: [Mardani et al.](https://arxiv.org/html/2309.15214v4)
- **Pérez et al.** feed static orography and land-sea mask in the tiling variant. Source: [arXiv 2410.12728](https://arxiv.org/html/2410.12728v1)
- **TerraWind and TAUT** use dedicated terrain-aware modules. TAUT's ablation reports independent contributions from the terrain module, Swin module and 3D conv. Sources: [TerraWind GRL 2024](https://doaj.org/article/e1db8867007244b0bc7c80cdc23ce87e); [TAUT, Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/3/416)

### Inferences
- For a fixed 70x35 domain, the following are all cheap and in line with the literature:
  - Concatenate the HR DEM.
  - Add DEM-derived slope, aspect or Laplacian, plus the difference between HR DEM and GFS orography interpolated to HR.
  - Add a learned per-pixel static embedding, i.e. free parameters of shape C x 70 x 35. With one fixed domain this acts like a per-pixel bias/correction map.
- The "HR minus LR elevation" signal matters most for temperature (lapse rate) and RH.
- An auxiliary DEM-reconstruction loss in the style of Sha et al. is a low-cost regulariser.

### Gaps
- No ablation was found that quantifies a learned static embedding against raw DEM concatenation.
- No reported per-variable topography gain was found for temperature or RH.

## Residual learning vs direct prediction (over interpolated input or climatology)

### Takeaway
Residual learning over the interpolated coarse field is standard in the strongest deterministic models: Swin2SR, UNet and DeepESD in Pérez et al., and the CorrDiff stage 2. CorrDiff also uses a two-stage design, a regression mean first and then a residual. No paper retrieved tests residuals over hourly climatology directly.

### Cited Findings
- In Pérez et al., Swin2SR is designed to "learn the residuals stemming from bicubic interpolation over ERA5," and UNet and DeepESD also add their output to the interpolated input. Source: [arXiv 2410.12728](https://arxiv.org/html/2410.12728v1)
- SRCNN and the baseline pipelines in Sinha et al. upsample the LR input with bicubic interpolation before the CNN layers. The Downscaling-NO models use residual and dense blocks from ESRGAN before interpolation. Source: [arXiv 2409.13955](https://arxiv.org/pdf/2409.13955v1)
- CorrDiff's approach is to predict the mean with a regression UNet, then model the residual with diffusion. The regression stage alone gives nearly all of the deterministic skill. Source: [Mardani et al.](https://arxiv.org/html/2309.15214v4)
- A 2026 SST downscaling paper is titled "Residual Corrective Neural Network," which reflects the same residual-correction trend. Source: [arXiv 2608.10022](https://arxiv.org/pdf/2608.10022) (title only)

### Inferences
- The baseline already predicts the anomaly vs hourly climatology. A natural improvement is a hybrid target: predict `y - clim_WRF(hour, pixel)` and give the network both `clim_WRF(hour)` and `interp(GFS_t) - clim_GFS_interp(hour)` as inputs.
- The metric normalises by climatology RMSE, so the climatology residual is directly aligned with it.
- A per-variable loss weighted by 1/RMSE_clim(var) matches the metric exactly.
- A second-stage correction model, CorrDiff-style but deterministic, is cheap to try: for example, a small CNN trained on stage-1 residuals.

### Gaps
- No study was found that compares residual-over-climatology with residual-over-interpolation head to head.

## Typical model sizes and training recipes for small datasets

### Takeaway
The published SOTA models are large and trained on years of data: about 30M params (Swin2SR/UNet) on 29 years, and about 24k samples for CorrDiff. No retrieved paper targets about 3k samples. The recipes that carry over are Charbonnier or L1/MSE loss, early stopping, per-channel normalisation, patch or crop training, and EMA of weights.

### Cited Findings
- **Pérez et al.:** about 30M params for UNet and Swin2SR, 29 years of 3-hourly training data, Charbonnier loss, instance normalisation, and early stopping at less than 1% improvement over 10 epochs. Source: [arXiv 2410.12728](https://arxiv.org/html/2410.12728v1)
- **CorrDiff:** 24,154 training images, Adam with lr 2e-4 and betas (0.9, 0.99), EMA, dropout 0.13, batch 512. Source: [Mardani et al.](https://arxiv.org/html/2309.15214v4)
- **Canadian HRDPS wind:** 7,150 training files, but 832 random 128x128 crops per file pair. Batch 32, lr 2.5e-4, 65,250 steps on one A100. Source: [arXiv 2412.06958](https://arxiv.org/html/2412.06958v3)
- **Sinha et al.:** per-channel mean/std normalisation, 32x32 coarse patches, MSE loss, one year of training data split 80/20 train/validation. Source: [arXiv 2409.13955](https://arxiv.org/pdf/2409.13955v1)
- A 2024 study on the limits of DL downscaling found that, for temperature (strong linear relation with predictors), "simple linear methods might be more appropriate." Source: [search result, Atmospheric Science Letters Feb 2024 via DOAJ](https://doaj.org/article/8648721b1bdb4cef93ad73a5975c0fce) (snippet only)
- A 2026 preprint on data-efficient km-scale downscaling of extreme heat ("Less is more: error-distance scaling relation") addresses data efficiency directly. Source: [arXiv 2609.40140](https://arxiv.org/pdf/2609.40140) (title and snippet only, numbers not retrieved)

### Inferences
- With about 2,935 hours (strongly autocorrelated, effectively a few hundred independent states), aim for roughly 0.5-5M params rather than 30M. Use the following:
  - weight decay and dropout
  - EMA
  - an ensemble of 3-5 seeds or folds (cheap, and it reliably lowers RMSE)
  - flip augmentation is invalid here because terrain and wind direction are fixed, so do not use it
- Validation should use a held-out contiguous block, for example late June. The test period (Jul-Aug, dry season) is out of distribution relative to Feb-Jun (wet to dry transition). Climatology computed only from training months may be biased for the test period.
- A strong linear or ridge per-pixel baseline on GFS anomalies is worth stacking, per the "linear may suffice for temperature" finding.

### Gaps
- No paper was found that reports a recipe specifically for about 3k hourly samples on a single small domain.

## Concrete RMSE improvements per variable in comparable studies

### Takeaway
Typical deterministic DL gains over interpolation are:
- temperature: about 25-35%
- wind: about 5-15% when going from reanalysis or global to km-scale model output, up to about 40% in WRF-to-WRF wind settings

Relative humidity gains were not quantified in any source retrieved.

### Cited Findings
- **Temperature (ERA5 -> CERRA):** RMSE 1.30 -> 0.92 K, about -29% (Swin2SR), and 1.30 -> 0.96 K, about -26% (UNet). Source: [arXiv 2410.12728](https://arxiv.org/html/2410.12728v1)
- **t2m (ERA5 -> 2 km Taiwan):** MAE 0.97 -> 0.64 K, about -34% (UNet). Source: [Mardani et al.](https://arxiv.org/html/2309.15214v4)
- **u10 / v10 (ERA5 -> 2 km Taiwan):** MAE 1.17 -> 1.10 (-6%) and 1.27 -> 1.21 (-5%) for UNet. CorrDiff reaches 1.08 and 1.19. Source: [Mardani et al.](https://arxiv.org/html/2309.15214v4)
- **u10 (GDPS -> HRDPS, Canada):** RMSE from bilinear 1.224 to 0.993 m/s, about -19%. Source: [arXiv 2412.06958](https://arxiv.org/html/2412.06958v3)
- **Wind speed (ERA5 -> ERA5, 8x):** MSE 1.23 -> 0.36 (m/s)^2 with SwinIR, about -46% RMSE. This is a synthetic coarsening setup, so it is easier than a cross-model one. Source: [arXiv 2409.13955](https://arxiv.org/pdf/2409.13955v1)
- **WRF wind (SE France):** about 40% error reduction vs the 9 km forecast. Source: [Dupuy et al., NPG 2023](https://npg.copernicus.org/articles/30/553/2023/npg-30-553-2023.pdf) (snippet)
- **FiLMeR WRF-scale surface emulator:** t2m RMSE 1.50 K. Source: [EGUsphere 2026-4377](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-4377/egusphere-2026-4377.pdf) (snippet)

### Inferences
- In this hackathon metric, wind U/V will likely be the limiting terms. Gains from DL over a climatology/interpolation baseline are smallest for wind in cross-model settings like CorrDiff and Canada.
- Effort is probably best spent on terrain-driven wind features (DEM gradients, terrain-relative flow, GFS wind × slope) and on temperature/RH lapse-rate features.

### Gaps
- No RH-specific downscaling RMSE numbers were found.
- No study maps GFS to WRF over the Andes with published per-variable numbers.
