# Physically-motivated feature engineering for GFS (27 km) -> WRF (3 km) downscaling of wind, T and RH over the Cordillera Blanca

Scope: features computable only from the 70x35 DEM, lat/lon grids, UTC timestamps and the coarse GFS fields (RH, T, U, V), plus modeling tricks, ranked by expected effect on RMSE (wind first).
Research budget note: about 19 tool calls. Full text was read for the Helbig et al. 2026 preprint (enhanced DEVINE), Getter et al. 2023 (CNN 25 km -> 3 km wind) and the Le Toumelin et al. 2024 NPG paper. Wind-Topo (Dujardin & Lehning 2022) and Höhlein et al. 2020 were read only as abstracts and metadata, because their PDFs could not be fetched (too large or redirected).

## Q1. Terrain descriptors for wind downscaling: which appear in ML papers, and how much do they help?

### Takeaway
Every leading ML wind-downscaling model in mountains gives the network high-resolution terrain plus a few hand-crafted descriptors: TPI, Sx (maximum upwind slope), slope, aspect, curvature/Laplacian, relative elevation, and wind-direction-dependent terms such as slope in the wind direction and the deflection angle. In Wind-Topo, terrain plus these descriptors cut station MAE by about 32% compared with the raw NWP. The most directly useful are the wind-direction-dependent descriptors, which combine the GFS wind direction with DEM aspect and slope. They are cheap to compute and directly encode speed-up, sheltering and deflection.

### Cited Findings
- **Wind-Topo (Dujardin & Lehning 2022, QJRMS).** A deep-learning model that learns how high-resolution topography interacts with a coarser atmospheric state (COSMO-1, ~1.1 km), outputting 50 m winds. At alpine validation stations, it reduced COSMO-1's bias from 0.72 to -0.07 m/s and MAE from 1.77 to 1.21 m/s. The outputs show ridge acceleration, sheltering and deflection. — [EPFL Infoscience record](https://infoscience.epfl.ch/record/293316); [QJRMS article](https://rmets.onlinelibrary.wiley.com/doi/full/10.1002/qj.4265)
  - Its descriptors include TPI (height relative to surroundings) and maximum upwind slope Sx (exposure or shelter for a given wind direction).
  - Inputs come as "full" and "zoom" patches of both the NWP data and the topography (multi-scale context), plus descriptor values at the station.
  - It was trained on 261 stations and validated on 60 independent stations (Oct 2016 to Oct 2017).
  - The exact radii and scales of the descriptors were not retrievable (see Gaps). — [Wiley](https://rmets.onlinelibrary.wiley.com/doi/full/10.1002/qj.4265); [EnviDat model/code (AGPL)](https://www.envidat.ch/metadata/wind-topo_model)
- **Wind-Topo precursor (AGU 2020).** A multi-resolution CNN combining 2D NWP fields and "various topographic descriptors" at multiple spatial resolutions, trained on 330 Swiss stations. — [EPFL Infoscience](https://infoscience.epfl.ch/record/283312?ln=en)
- **DEVINE, original (Le Toumelin et al. 2023, AIES).** A CNN trained to emulate the ARPS model on 7,279 synthetic Gaussian topographies, then applied to AROME forecasts. It reduced AROME's mean wind-speed bias by 27% at 61 French Alps sites, with the largest gains at the highest, most exposed stations. Wind direction changed only slightly. — [HAL](https://hal-emse.ccsd.cnrs.fr/LJK-PS-SVH/hal-03930087v1)
- **DEVINE + correction ANNs (Le Toumelin et al. 2024, NPG 31:75-97).** Correction networks upstream of DEVINE (AROME 1.3 km -> 30 m). — [NPG](https://npg.copernicus.org/articles/31/75/2024/)
  - ANNdirection uses 2 topographic and 2 NWP inputs. ANNspeed uses 5 topographic and 12 NWP inputs.
  - TPI500m is the pixel elevation minus the mean elevation within a 500 m radius.
  - Curvature follows Liston & Elder (2006), and the Laplacian follows Le Toumelin et al. (2023). Slope is the RMS slope from first-order finite differences.
  - Aspect and the angle α = arctan(tan(slope)·cos(wind_dir − aspect)), i.e. the terrain slope seen along the wind, are averaged over a 3x3 window.
  - NWP inputs include temperature, humidity and boundary-layer height.
- **NPG 2024 results.** NN+DEVINE improved RMSE, MAE and correlation over both DEVINE and raw AROME, but not mean bias. In Corsica and the Pyrenees (out of domain), speed RMSE rose 7% relative to AROME, while direction MAE fell by 6°. This is a warning that correction networks can transfer poorly. — [NPG](https://npg.copernicus.org/articles/31/75/2024/)
- **Enhanced DEVINE (Helbig et al. 2026, EGUsphere preprint).** It introduces two wind-direction-dependent topographic input features, from DEM aspect ψ, slope and the coarse wind direction wd, plus relative elevation. — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)
  - **Deflection** (Ryan 1977; Liston & Elder 2006): θd = −0.5·σS·sgn(σS)·sin(2(ψ − wd)), where σS = ζ·cos(wd − ψ) is the slope in the wind direction and ζ = atan(sqrt((∂x z)² + (∂y z)²)).
  - **Vertical-wind downscaling factor** Ydsc(Δψ, μ) = [a' − b'·Δψ + c'·erf(d'·Δψ)]·(e' + μ^f'), with a' = −0.087122, b' = 0.4788, c' = 2.068, d' = 0.6298, e' = −0.046577, f' = 0.72451.
    - μ = sqrt(((∂x z)² + (∂y z)²)/2) is a slope parameter.
    - Δψ is the aspect relative to the wind direction: −90° to 0° means sheltered, 0° to 90° means exposed.
  - **Relative elevation** zr = z − mean(z) over the domain.
- **Enhanced DEVINE performance.** It generalized well to unseen mountain regions when flow is mainly terrain-forced. Station wind-speed MAE was about 1.13 m/s, but it degraded under complex atmosphere–terrain interactions (downslope windstorm MAE about 5.6 m/s). — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)
- **Limitation shared by all such models.** Current CNN high-resolution wind models (Wind-Topo, DEVINE, etc.) "primarily capture near-surface terrain-forced winds, sheltering, speed-up, deflection, and channeling". Thermally driven or synoptically driven flows are represented only if already resolved in the low-resolution forcing, and systematic forcing errors can persist or be amplified. — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)
- **Laplacian sign convention.** The terrain Laplacian (Helbig et al. 2017) is positive for concave terrain (valleys, hollows) and negative for convex terrain (ridges). DEVINE error spread grew on steeper slopes. — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)
- **Sx (Winstral et al. 2002).** A terrain parameter based on maximum upwind slopes relative to a wind direction, characterizing "the degree of shelter or exposure of a point provided by the upwind terrain". It was later used in SVR and GAM wind models (Foresti 2011; Robert 2013) and in Winstral 2017 regression maps of 25 m wind speed. — [NOAA repository](https://repository.library.noaa.gov/view/noaa/54254/noaa_54254_DS1.pdf); [Scilit (Winstral 2002)](https://scilit.com/publications/41a7c3d94a28d80b13c06cfbc3468339)
- **Höhlein et al. 2020 (Met. Apps 27(6), DOI 10.1002/met.1961).** Downscaled ERA5 31 km 100 m winds to 9 km HRES over the Alps. They compared four CNNs with multi-linear regression and tested adding geopotential height, surface roughness, land-sea mask and topography. The U-Net-like DeepRU "is able to infer situation-dependent wind structures that cannot be reconstructed by other models", with inference under 10 ms. Quantitative ablation gains could not be retrieved. — [arXiv 2008.12257](https://arxiv.org/abs/2008.12257v2)
- **Getter et al. 2023 (arXiv 2211.16708).** The closest analogue to our setup: CNN downscaling of surface wind speed from 25, 48 and 100 km to 3 km. Inputs combined coarse wind speed, fine topography and a diurnal cycle encoding. Models with coarse wind plus fine topography gave the best performance. — [arXiv 2211.16708](https://arxiv.org/pdf/2211.16708v2)

### Inferences
These are inferences for our 27 km -> 3 km, 70x35 case.

- **Scale of the target.** At 3 km, WRF does not resolve the 50 m ridge speed-up that Wind-Topo and DEVINE target. What it does resolve is valley-scale channeling (Santa valley, Callejón de Huaylas), blocking by the Cordillera Blanca and Negra, and valley/slope thermal circulations. Descriptors should therefore be computed at 3 km pixel scale and at larger smoothing scales (TPI over about 3, 9, 15 and 27 km radii; 1, 3, 5 and 9 pixels), not 500 m.
- **Ranking for the U/V gap, highest first.**
  1. Wind-direction-dependent descriptors computed from the GFS wind interpolated to 3 km: slope along the wind σS = slope·cos(wd − aspect), the deflection θd, and the exposure term Δψ. A cheap proxy for each is the dot product of the GFS wind vector with the DEM gradient (∇z·V, the orographic "vertical motion" w ≈ V·∇z) and the cross product (∇z × V).
  2. Multi-scale TPI and Laplacian, which flag valley versus ridge.
  3. Sx computed for the 8 or 16 compass directions, then selected or interpolated to the hourly GFS direction. With the 70x35 grid, dmax can only be a few pixels (≤ 10 pixels ≈ 30 km).
  4. Sub-grid elevation difference Δz = z_WRF − z_GFS-cell. GFS orography is not provided, so approximate it with a block mean or bilinear-smoothed DEM over each 27 km cell.
  5. Plain slope and aspect encoded as sin/cos, plus the valley-axis orientation from smoothed DEM gradients. This lets the model project the coarse wind onto the along-valley direction.
- **Why CNN-on-DEM alone may not be enough.** Our CNN probably already sees the DEM. The explicit V·∇z and along-valley-projection features give it direction-coupled terms that a small CNN, trained on only ~5 months, may not discover by itself.
- **Domain edges.** With a 70x35 domain, compute descriptors with reflective or edge padding and be aware that Sx and large-radius TPI are biased at the edges.

### Gaps
- Exact Wind-Topo descriptor scales and radii, and any ablation quantifying each descriptor's contribution, could not be retrieved; the full QJRMS text was inaccessible.
- No paper found that quantifies the relative benefit of TPI versus Sx versus Laplacian specifically at 3 km target resolution.
- The exact Sx formula and default dmax from Winstral 2002 were not confirmed in fetched text. The usual form is Sx = max over upwind cells within dmax of atan((z_j − z_i)/d_ij), but this is from memory, not a fetched source.
- Höhlein 2020 quantitative ablation numbers for adding topography were not retrieved.

## Q2. Temperature lapse-rate correction, RH adjustments, thermally driven circulations and time and solar encoding

### Takeaway
Elevation-difference features, whether as a lapse-rate pre-correction or as an input Δz, are standard and well-supported for T downscaling. In the Cordillera Blanca, lapse rate and valley winds have extreme diurnal variability. So use a learned, time-dependent correction (Δz crossed with hour or solar elevation), not a fixed 6.5 K/km. Thermally driven up-valley and upslope winds peak mid-to-late afternoon in the Santa valley and weaken into the night. CNN downscalers cannot produce them unless time and solar information is supplied, but a naive single-sine time encoding hurt out-of-sample generalization in one 3 km study.

### Cited Findings
- **Explicit lapse-rate pre-correction.** An hourly ERA5-Land downscaling study corrects coarse Ta using an elevation-based reference and an hourly environmental lapse rate, then trains ML on the corrected value (R² about 0.88 to 0.97). — [Atmosphere 2024 (Bhakare et al.)](https://iris.unitn.it/retrieve/232ce4bc-0ccd-412a-8abf-c1601ce8474d/Bhakare%20et%20al%20Atmosphere%202024%20Downscaling%20temperature.pdf)
- **Elevation difference as an input.** Convolutional conditional neural processes for downscaling use "true elevation" and the "difference between the true and grid-scale elevation" as inputs. — [arXiv 2101.07950](https://arxiv.org/pdf/2101.07950)
- **Physical motivation.** Temperature has a strong, direct relationship with elevation (lapse rate) that models can learn from topography. — [arXiv 2510.20228](https://arxiv.org/pdf/2510.20228)
- **Hellström et al. 2017 (Annals AAG), Llanganuco Valley, Cordillera Blanca (~9°S).** Sensors plus WRF show distinct diurnal and seasonal mountain-wind regimes, including "extreme diurnal variability" of the along-valley temperature lapse rate and the valley wind. Thermally driven up-valley and slope winds converging with easterlies aloft enhance late-afternoon and evening convection. — [IDEAS/RePEc](https://ideas.repec.org/a/taf/raagxx/v107y2017i2p260-273.html)
- **Rosales et al. 2022 (Atmosphere 13:344), WRF for the Santa River basin.** A channeled, thermally orographic flow along the Santa valley intensifies with upslope cross-valley winds in mid-afternoon and weakens in late afternoon and early night. — [MDPI](https://www2.mdpi.com/2073-4433/13/2/344); [IRD PDF](https://horizon.documentation.ird.fr/exl-doc/pleins_textes/2022-04/010084348.pdf)
- **Getter et al. 2023 (25 km -> 3 km wind).** A diurnal channel encoded as sin(2π·t/96) over 15-minute steps "results in lower out-of-sample generalizability". The authors attribute this to a single timestamp being too coarse to capture regionally varying diurnal cycles, and to a stronger diurnal cycle in the test region than in training. — [arXiv 2211.16708](https://arxiv.org/pdf/2211.16708v2)
- **Thermal flows are not modeled by terrain-forced emulators.** DEVINE does not account for "upslope and downslope thermal flows". AROME speed errors peak at 10–20 h lead time, which the authors link to the daily wind-speed maximum. — [NPG 2024](https://npg.copernicus.org/articles/31/75/2024/)

### Inferences
These derive from standard physics, with no external source fetched.

- **Temperature.** Feed T_GFS_interp + Γ·Δz as a baseline channel, with Γ = −6.5 K/km as a prior, and predict the residual. Also feed Δz and Δz crossed with sin/cos of local solar hour, so the network can learn a diurnally varying lapse rate. This matters because nocturnal inversions and cold-air pooling in the Santa valley are stronger in the dry season, with clear skies and longwave cooling.
- **RH.** Do not lapse-adjust RH directly. Instead:
  1. Convert GFS RH and T to dewpoint or specific humidity q, which is conserved better with height than RH.
  2. Lapse-adjust T, and adjust Td with a smaller dewpoint lapse rate (about −1.5 to −2 K/km is a common textbook value; verify before use).
  3. Recompute RH with the Magnus formula.
  4. Feed this "physically adjusted RH" as a channel and predict the residual.
  This keeps T and RH physically consistent.
- **Solar geometry from timestamp and lat/lon.** Compute solar declination, hour angle (local solar time = UTC + lon/15 h, about UTC−5.1 h here), solar elevation h and azimuth A. Then compute the slope-aspect insolation proxy cos(i) = cos(slope)·sin(h) + sin(slope)·cos(h)·cos(A − aspect), clipped at 0, and optionally cast shadows from the DEM.
- **Using solar terms for wind.** The anabatic/katabatic forcing is roughly proportional to the slope-heating anomaly. Useful features are cos(i), cos(i) minus its spatial mean, and an "upslope unit vector × insolation" pair: −∇z/|∇z|·cos(i) as two channels (u, v). These give the model the direction and sign of the thermally driven slope wind, with sign reversal at night when sin(h) < 0.
- **Along-valley thermal wind.** Project the upslope vector onto the smoothed valley axis, then multiply by sin/cos of the hour.
- **Time encoding.** Use both sin and cos of the local hour, not only sin as in Getter, which is ambiguous. Prefer solar elevation over clock hour, because it is physically tied to the forcing and transfers across seasons.
- **Day of year.** Avoid day-of-year as a raw input: training covers Feb–Jun and testing Jul–Aug, so it would be pure extrapolation (see Q4).

### Gaps
- No source found that quantifies RMSE gains from slope-insolation or solar-elevation features for gridded ML wind downscaling.
- Observed or modeled magnitudes and timing of Santa-valley winds in Jul–Aug (dry season) specifically were not retrieved; the full Hellström and Rosales texts were not read.
- Dewpoint lapse-rate values are not sourced here.

## Q3. Predicting wind as speed+direction vs U/V; equivariance and rotation tricks; loss choices

### Takeaway
Station-based correction networks (DEVINE-ANN) predict direction and speed separately with custom losses. However, the hackathon metric is RMSE on U and V, so training directly on U/V with MSE (or a residual over interpolated GFS U/V) is aligned with the metric. Rotation equivariance through direction-dependent features and rotational augmentation is the main recent architectural trick.

### Cited Findings
- **DEVINE correction ANNs: speed and direction, not u/v.**
  - Each network adds a correction to the NWP value through a skip connection, which is residual learning.
  - The direction loss is a cosine distance, L = 1 − cos(dir_obs − dir_model).
  - The speed loss is speed_obs·τ·MSE, with τ = 0.6 for underestimation and 0.4 for overestimation. Replacing it with plain MSE raised test MAE by 12%.
  - Training is sequential (direction, then speed) with DEVINE frozen. — [NPG 2024](https://npg.copernicus.org/articles/31/75/2024/)
- **Enhanced DEVINE rotational augmentation.**
  - The original DEVINE required rotating the topography to a fixed westerly inflow and rotating predictions back, which lost data in the domain corners.
  - Direction-dependent features remove this and enable rotational augmentation at 5° steps over 360°, expanding 7,859 grids by a factor of 72 to 565,848.
  - All rotations of the same terrain are kept in the same train/validation split to avoid leakage.
  - Rotations are applied to the input features and the wind vectors jointly, followed by central cropping. — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)
- **Probabilistic loss.** Getter et al. used a Gumbel negative log-likelihood (outputting location and scale) as an alternative to MSE, aimed at subgrid variability and extremes, and evaluated with CRPS. — [arXiv 2211.16708](https://arxiv.org/pdf/2211.16708v2)
- **Direction errors.** Wind direction errors need circular statistics, and direction is unstable at low wind speed (the preprint excludes low speeds when evaluating direction). — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)

### Inferences
- **Loss.** Because the score is per-variable RMSE normalized by climatology RMSE, train on U and V with MSE, weighting each variable's loss by 1 / clim_RMSE² for that variable so the training objective matches the metric. Speed and direction losses (cosine, asymmetric) optimize something else and add instability at low speeds. Use them only as auxiliary losses, if at all.
- **Residual target.** Predict ΔU, ΔV relative to bilinearly interpolated GFS U/V, or relative to an hourly climatology of WRF U/V for each pixel and hour from training data. The latter is attractive because the metric is normalized against hourly climatology: the climatology carries the terrain-locked mean diurnal valley wind, and the network learns the anomaly.
- **Rotation augmentation.** Literal rotation augmentation is not appropriate. It is used for synthetic and transferable terrain, whereas we have a single fixed domain, and rotating the Andes would destroy the real geographic signal (east-west asymmetry, Coriolis is negligible near 9°S). The useful lesson is to express the GFS wind relative to the terrain through direction-dependent features (σS, θd, V·∇z, along- and cross-valley components).
- **Low-skill wind and the MSE optimum.** When wind skill is low, MSE-optimal predictions shrink toward the conditional mean. Ensembling and averaging (several seeds, snapshots) usually lowers RMSE further. This is standard ML practice, not sourced here.

### Gaps
- No source found that directly compares U/V MSE against speed/direction targets for gridded wind downscaling scored on U/V RMSE.
- No direct evidence found for E(2)-equivariant CNNs in fixed-domain wind downscaling.

## Q4. Season and distribution shift (train Feb–Jun mostly wet, test Jul–Aug dry): which predictors are robust?

### Takeaway
No literature was found on this specific wet-to-dry shift for ML downscaling in the Andes. Sources do show that thermal and valley wind regimes have strong seasonal character in the Cordillera Blanca, that time encodings can hurt out-of-sample generalization, and that correction networks can degrade when moved out of domain. Physically grounded, state-dependent predictors (terrain × current GFS state, solar geometry) should transfer better than calendar features or memorized climatology.

### Cited Findings
- **Seasonality of the wind regime.** The Llanganuco Valley mountain-wind regime has "distinct diurnal and seasonal characteristics". — [IDEAS/RePEc (Hellström 2017)](https://ideas.repec.org/a/taf/raagxx/v107y2017i2p260-273.html)
- **Time encoding and generalization.** Diurnal-cycle encoding lowered out-of-sample generalizability where the test region's diurnal cycle was stronger than in training. — [arXiv 2211.16708](https://arxiv.org/pdf/2211.16708v2)
- **Out-of-domain correction.** The DEVINE correction ANNs increased speed RMSE by 7% out of domain (Corsica, Pyrenees). — [NPG 2024](https://npg.copernicus.org/articles/31/75/2024/)
- **Terrain-forced vs complex flow.** Terrain-forced emulation transfers well across regions and driving data, but degrades for regimes absent from training (downslope windstorms). — [EGUsphere preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/egusphere-2026-5871.pdf)

### Inferences
- **Robust features.** Static terrain descriptors; terrain × GFS-wind interaction features; lapse-rate-adjusted T and physically recomputed RH baselines; solar elevation and slope insolation. Solar declination changes Jul–Aug versus Feb–Jun, so the seasonal change in insolation is encoded physically, not by date.
- **Risky features.** Day-of-year or month (pure extrapolation), a per-pixel climatology computed from train months only, and hard-coded wet-season diurnal cycles.
- **Climatology normalization.** If the metric's "hourly climatology" is computed on test-period data, the dry-season diurnal amplitude will differ from training. A residual-over-climatology target trained on Feb–Jun could be biased. Validate by holding out the driest training month (June, the closest to Jul–Aug) as the validation split rather than a random split.
- **Dry-season physics to expect.** Clearer skies mean larger diurnal T range, stronger nocturnal inversions and katabatic drainage, stronger afternoon up-valley winds and lower RH. So the interaction features Δz × solar elevation and insolation × upslope vector should carry the shift better than raw hour-of-day.
- **Reducing overfit.** Weight later training months (May–Jun) more heavily, and use the fewest features that encode physics directly.

### Gaps
- No published ML downscaling study found for the Peruvian Andes or for a wet-to-dry seasonal shift.
- No quantitative evidence found on how much each feature class reduces error under seasonal shift.
