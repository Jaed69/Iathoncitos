# Derived indices from T2m / RH / 10-m wind and low-cost delivery channels for rural Peru (Cordillera Blanca)

Scope note: research done 2026-11-29 within a ~20-call budget. Items marked "UNVERIFIED IN SESSION" come from the researcher's prior knowledge of standard formulas and were not re-confirmed against a fetched primary source; the report writer should present them as "standard formula, verify before shipping" or drop them.

## A1. Frost risk (heladas): definitions, crop thresholds, black frost

### Takeaway
A meteorological frost is air temperature <= 0 °C at 1.25-2.0 m (directly computable from the model's T2m); an agronomic frost is crop-specific damage, so the product should show several thresholds (e.g., 0, -2/-3, -5 °C) rather than one. Low dew point on cold nights is the T+RH signal for "helada negra" (frost damage without visible hoar frost).

### Cited Findings
- FAO definition: a frost is the occurrence of an air temperature of 0 °C or lower, measured at 1.25-2.0 m above ground inside a proper instrument shelter. — [FAO, Frost Protection (Spanish ed.), ch.](https://fao.org/4/y7223s/y7223s02.pdf)
- "Helada agrometeorológica" is defined by tissue damage, not by 0 °C; not every temperature <= 0 °C causes damage, the threshold depends on the crop, and intensity and duration also matter. — [UNLP agrometeorology course material](https://aulavirtual.agro.unlp.edu.ar/mod/resource/view.php?id=105760); [Meteored Chile](https://www.meteored.cl/noticias/ciencia/que-son-las-heladas-agrometeorologicas-definicion-y-clasificaciones.html)
- A SENAMHI-FAO (2010) agreement characterised meteorological and agronomic frosts in Peru, including first/last frost dates and frost-free periods for several critical crop temperature thresholds: 6, 3, 0, -3 and -6 °C. — [SENAMHI document 01404SENA-1](https://web2.senamhi.gob.pe/load/file/01404SENA-1.pdf)
- SENAMHI publishes "Las heladas en las actividades agrarias" and a frost comic ("historieta heladas") for farmer outreach — useful as tone/format references for communication. — [gob.pe SENAMHI publication](https://www.gob.pe/institucion/senamhi/informes-publicaciones/2764139-las-heladas-en-las-actividades-agrarias); [SENAMHI historieta](https://www.senamhi.gob.pe/pdf/grafica/historieta-heladas.pdf)
- Potato: most cultivated potatoes are severely damaged at air temperatures below about -2 to -3 °C; some clones bred with wild *S. commersonii* survive about -5 °C after cold acclimation. — [ASHS 2017 conference abstract](https://ashs.confex.com/ashs/2017/webprogramarchives/Paper27266.html)
- A 2024 Frontiers in Plant Science study states that for *S. tuberosum* subsp. *andigenum* frost damage is likely at "2 °C or lower" (likely referring to a canopy/leaf or shelter-to-canopy offset context; see Inferences). — [Frontiers in Plant Science 2024, 10.3389/fpls.2024.1358565](https://www.frontiersin.org/articles/10.3389/fpls.2024.1358565/full)
- Frost-hardy native bitter potatoes (*S. juzepczukii*, non-bitter *S. ajanhuiri*) were the most frost-resistant genotypes in a CIP modelling study of High Andes frost risk; bitter varieties are ~25% of Altiplano potato area (one estimate). — [CIP, Managing Potato Biodiversity to Cope with Frost Risk in the High Andes](https://cipotato.org/publication/managing-potato-biodiversity-to-cope-with-frost-risk-in-the-high-andes-a-modeling-perspective/); [PLoS ONE 2014 via DOAJ](https://doaj.org/article/222651ff39574c1abe6a2f47a13d87e7)
- Some tropical crops are damaged at air temperatures above 0 °C. — [FAO Frost Protection](https://fao.org/4/y7223s/y7223s06.pdf)

### Inferences
- Shelter (2-m) air temperature on clear, calm nights is typically warmer than plant-canopy temperature, which explains why the "2 °C" andigenum figure and the "-2 to -3 °C" figure coexist: one is a 2-m warning level, the other a tissue-damage level. A practical tiered alert from T2m: "watch" T2m_min <= 2 °C, "frost" <= 0 °C, "damage to common potato" <= -2 °C, "severe / bitter-potato only" <= -5 °C. This tiering mirrors the multi-threshold approach of the SENAMHI-FAO study.
- Black frost ("helada negra") vs white frost: if the nighttime dew point Td is below 0 °C and well below the forecast minimum temperature reach, no hoar frost forms and tissue freezes without visible warning — a dry-air (low RH) night is therefore both a stronger radiative cooling night and a "silent" frost. Dew point is computable from T and RH (Magnus formula, see A5). Rule of thumb for the product: flag "helada negra posible" when T_min <= 0 °C and Td_at_Tmin < T_min - 2 °C (threshold is a design choice, not from a cited source).
- Radiative-frost proxy from available inputs: low wind (< ~2 m/s) + low RH (dry air) + night hours = favourable radiative cooling. Cloud cover (the main driver) is NOT available, so this proxy is incomplete; the model's own T2m forecast already integrates GFS cloud effects implicitly.

### Gaps
- Quinoa, maize, broad bean (haba) and pasture critical temperatures were not found in this session (search returned no quinoa results). Needs FAO/INIA/SENAMHI crop-phenology tables.
- Exact SENAMHI official wording of "helada meteorológica" (likely T_min <= 0 °C) and its intensity classes (e.g., "helada moderada/fuerte/muy fuerte") was not retrieved.
- No source found validating the dew-point spread threshold for black frost.

## A2. Fire weather danger with only T, RH and wind (no precipitation)

### Takeaway
Usable without precipitation: Fosberg FFWI (T, RH, wind), Hot-Dry-Windy Index (VPD x wind), Angström index (T, RH only), Chandler Burning Index (T, RH, wind; UNVERIFIED IN SESSION). Not usable as designed: Canadian FWI (needs 24-h rain to track fuel moisture codes) and Nesterov (needs rain to reset the cumulative sum). These "instantaneous" indices describe atmospheric burning conditions, not fuel dryness, which is the key limitation to state.

### Cited Findings
- FFWI structure: T and RH are transformed to equilibrium moisture content (EMC, m), then to combustion efficiency eta; FFWI = eta * sqrt(1 + U^2) / 0.3002 with U in mph, eta = 1 - 2(m/30) + 1.5(m/30)^2 - 0.5(m/30)^3; scaled so that zero moisture and 30 mph wind gives 100; values range 0-100. — [arXiv 1812.11699 (appendix)](https://arxiv.org/pdf/1812.11699); [NOAA SPC Fosberg info](https://www.spc.noaa.gov/exper/firecomp/INFO/fosbinfo.html)
- NOAA SPC notes FFWI values >= 50 generally appear significant on a national scale. — [NOAA SPC Fosberg info](https://www.spc.noaa.gov/exper/firecomp/INFO/fosbinfo.html) (page returned HTTP 403 on fetch; figure taken from search snippet)
- A drought-modified FFWI exists (adds a Keetch-Byram drought factor, which requires rainfall). — [Goodrick 2002, Int. J. Wildland Fire WF02005](https://publish.csiro.au/WF/WF02005)
- HDW = wind speed (m/s) x vapour pressure deficit (hPa), using the maximum wind and maximum surface-adjusted VPD in the lowest 500 m of the atmosphere; designed to use weather inputs only. — [Srock et al. 2018, Atmosphere 9(7):279](https://mdpi.com/2073-4433/9/7/279); [McDonald, Srock, Charney 2018 climatology, USFS NRS](https://www.fs.usda.gov/nrs/pubs/jrnl/2018/nrs_2018_mcdonald_001.pdf); NWCG describes the layer as the lowest ~50 mb — [NWCG critical fire weather](https://nwcg.gov/publications/pms437/weather/critical-fire-weather)
- Angström index I = RH/20 + (27 - T)/10 (RH %, T °C, at 13:00 local); I < 2.0 fire occurrence very likely; 2.0-2.5 favourable; uses only meteorological parameters, no fuel moisture or wind. — [Semenova, Geophysica 2025](https://www.geophysica.fi/pdf/geophysica_2025_60_1_003_semenova.pdf); [Salvati et al. 2015](https://iris.uniroma1.it/retrieve/c5623f28-bd28-42d8-acc2-4a294808ebe9/Salvati_Analyzing-Behaviour_2015.pdf); one reference writes 29 instead of 27 (likely typo) — [arthurspass FWI calc help](https://arthurspass.com/fwicalc/help/fwicalc_web/html/fwic9f7b.htm); index table at [WikiFire WSL](https://wikifire.wsl.ch/table_indicesf861.pdf?fileId=15)
- Canadian FWI system components (FFMC, DMC, DC) are moisture codes driven by daily noon temperature, RH, wind and 24-h rainfall. — [NWCG PMS 437 CFFDRS FWI system](https://www.nwcg.gov/publications/pms437/cffdrs/fire-weather-index-fwi-system); [BC Wildfire Service FWI system](https://www2.gov.bc.ca/gov/content/safety/wildfire-status/prepare/weather-fire-danger/fire-weather/fire-weather-index-system)

### Inferences
- FFWI EMC (Simard 1968, as used by Fosberg) — UNVERIFIED IN SESSION, T in °F, h = RH %:
  - h < 10: m = 0.03229 + 0.281073 h - 0.000578 h T
  - 10 <= h < 50: m = 2.22749 + 0.160107 h - 0.01478 T
  - h >= 50: m = 21.0606 + 0.005565 h^2 - 0.00035 h T - 0.483199 h
  Implement, then unit-test against a published example before trusting it.
- Using the model's 2-m T/RH and 10-m wind for HDW is a "surface HDW" approximation; it will be lower than the 500-m-layer HDW and its US climatological percentiles will not transfer. Present relative (percentile vs. the model's own hindcast) rather than absolute thresholds.
- Recommended product: a "ventana de quema" (burning window) flag = FFWI low AND wind < some limit AND RH not extremely low — framed as "when burning is LESS likely to escape", since agricultural burns ("quemas") in the Andean dry season (Jun-Oct) are a common ignition source. Without precipitation and fuel data, label it "condiciones atmosféricas", never "riesgo de incendio" in the full sense.
- High altitude: T is low most of the year in the Cordillera Blanca, so Angström (T-dominated) will rarely signal; FFWI and HDW (RH- and wind-dominated) are better suited. Midday RH collapse in the dry season is the key signal.

### Gaps
- Chandler Burning Index formula and thresholds not retrieved.
- No source found on use of FFWI/HDW/Angström in Peru or Bolivia, nor on SENAMHI/SERFOR guidance for agricultural burning windows. (SERFOR and SENAMHI may publish fire-risk bulletins; not verified.)
- Nesterov index details (requires daily rain to reset) not fetched; stated from general knowledge.

## A3. Human cold stress: wind chill, frostbite, mountaineering

### Takeaway
The NWS / Environment Canada wind chill formula is directly computable from T and wind and is the standard choice; it is only defined for T <= 10 °C (50 °F) and wind > 3 mph (~1.3 m/s) and assumes no sun, so midday values in sunny high Andes overstate the cold. Frostbite times (30/10/5 min bands) come from the same NWS chart.

### Cited Findings
- NWS wind chill (°F, mph): WC = 35.74 + 0.6215 T - 35.75 V^0.16 + 0.4275 T V^0.16; defined only for T <= 50 °F and V > 3 mph. — [NWS Cold FAQs](https://www.weather.gov/safety/cold-faqs); [NWS archive (2001 formula)](https://webarchive.library.unt.edu/web/20120928065123/http://www.nws.noaa.gov/om/windchill)
- Some reproductions of the chart say "5 mph or greater", which conflicts with NWS "above 3 mph"; NWS is authoritative. — [TTUHSC copy of NWS chart](https://www.ttuhsc.edu/emergency/documents/NWSWindChillChart.pdf)
- Frostbite bands on the NWS chart: 30, 10 and 5 minutes of exposure; e.g., 0 °F and 15 mph -> wind chill -19 °F -> exposed skin can freeze in 30 min. — [NWS wind chill chart](https://www.weather.gov/safety/cold-wind-chill-chart)
- Frostbite requires actual air temperature below freezing, not just wind chill below freezing. — [NWS Cold FAQs](https://www.weather.gov/safety/cold-faqs)
- The chart assumes no solar effect (clear night); bright sunshine may raise wind chill by 10-18 °F; tests were on adults, so caution for children, elderly, and people in poor health. — [NWS Cold FAQs](https://www.weather.gov/safety/cold-faqs); [NWS wind chill brochure](https://www.weather.gov/media/owlie/wind-chill-brochure.pdf)

### Inferences
- Metric form (Environment Canada, equivalent to NWS) — UNVERIFIED IN SESSION: WCI = 13.12 + 0.6215 T - 11.37 V^0.16 + 0.3965 T V^0.16, T in °C, V in km/h at 10 m. The model's U/V are already at 10 m, which matches the formula's reference height (convert m/s x 3.6).
- For the Cordillera Blanca, the most valuable human-safety outputs are: (1) night/dawn wind chill for herders and travellers at 4,000-4,800 m passes; (2) wind speed at high camps/summits for mountaineers (Huaraz is a trekking/climbing hub). At 3 km the model represents ridge/summit winds poorly (orographic smoothing), so summit wind should be presented as "indicative".
- Apparent temperature (Steadman/Australian BoM) needs radiation for the full version; the shade version uses T, RH (vapour pressure) and wind only — UNVERIFIED IN SESSION: AT = T + 0.33 e - 0.70 ws - 4.00 (e hPa, ws m/s at 10 m).

### Gaps
- No source retrieved for mountaineering summit-wind turn-back thresholds (e.g., >15-20 m/s). Guide-industry rules of thumb exist but were not verified.
- Hypothermia risk adjustments for altitude (hypoxia, lower air density) not sourced.

## A4. Spray drift windows (wind + Delta-T)

### Takeaway
Delta-T (dry bulb minus wet bulb) between 2 and 8 °C plus wind roughly 3-15 km/h is the widely used Australian guideline for good spraying conditions; both inputs are computable from T, RH and wind. Note: one search on this topic was blocked by the tool's safety filter; findings come from a rephrased search.

### Cited Findings
- Delta-T = dry bulb - wet bulb temperature; indicates evaporation rate and droplet lifetime; common guideline: spray when Delta-T is 2-8, caution below 2 or above 10; one source says avoid above 12. — [GRDC Spray Application Manual, Module 10.3](https://grdc.com.au/resources-and-publications/grownotes/technical-manuals/spray-application-manual/preparing-for-spraying/module-10-weather-monitoring-for-spraying-operations/10.3-temperature-and-humidity); [GRDC practical tips for spraying (Jan 2025)](https://grdc.com.au/__data/assets/pdf_file/0025/618811/practical-tips-for-spraying-grdc-20250131.pdf)
- Delta-T below 2 encourages droplet survival and increases drift risk (often with inversions). — [GRDC Spray Application Manual](https://grdc.com.au/resources-and-publications/grownotes/technical-manuals/spray-application-manual/preparing-for-spraying/module-10-weather-monitoring-for-spraying-operations/10.3-temperature-and-humidity); [Nufarm 24-h inversion diagram](https://nufarm.com/au/wp-content/uploads/sites/22/2018/06/BR-Spraywise-2017-24-Hour-Inversion-Diagram.pdf)
- Western Australia DPIRD flags wind < 3 km/h or > 15 km/h, high temperature, low humidity and high Delta-T as drift/evaporation risks. — [DPIRD WA herbicides](https://www.agric.wa.gov.au/herbicides/herbicides?page=0%2C6)
- Delta-T should be "a guide, not a gatekeeper". — [Western Producer](https://www.producer.com/?p=322243)
- GRDC guidance on using forecast information to plan spraying exists (Module 10.5). — [GRDC Module 10.5](https://grdc.com.au/resources-and-publications/grownotes/technical-manuals/spray-application-manual/preparing-for-spraying/module-10-weather-monitoring-for-spraying-operations/10.5-using-forecast-information-for-planning-spraying-activities)

### Inferences
- Wet bulb from T and RH via Stull (2011, J. Appl. Meteor. Climatol.) — UNVERIFIED IN SESSION: Tw = T atan(0.151977 (RH + 8.313659)^0.5) + atan(T + RH) - atan(RH - 1.676331) + 0.00391838 RH^1.5 atan(0.023101 RH) - 4.686035 (T °C, RH %). Valid ~ RH 5-99 %, T -20 to 50 °C, at standard sea-level pressure. At 3,000-4,000 m (pressure ~60-70 kPa) the psychrometric wet bulb is lower than Stull's estimate; a pressure-aware iterative psychrometric solution (e.g., MetPy `wet_bulb_temperature` with pressure from elevation) is more correct and cheap.
- The model's 10-m wind overstates boom-height (~0.5-1 m) wind; calm-night low-wind hours with Delta-T < 2 identify inversion risk — product: "mejores horas para fumigar" hourly bar.

### Gaps
- No Peruvian (SENASA) guidance on spraying conditions retrieved.

## A5. Other indices: dew point, VPD, livestock cold, chuño drying, comfort

### Takeaway
Dew point and VPD are cheap, robust derived variables (FAO-56 equations). Culturally strong positive-use product: a "chuño window" = consecutive nights well below 0 °C with dry, sunny days. Livestock (alpaca crías) cold losses are well documented in Peru but no quantitative temperature thresholds were found.

### Cited Findings
- Chuño: potatoes freeze at night and dehydrate in the sun by day; black chuño takes ~5-10 days of frost and sun exposure; full tunta/white chuño (with river soaking) ~20 days. — [Grupo Animal](https://grupoanimal.mx/gastronomia/chuno-el-secreto-andino-para-que-una-papa-dure-20-anos); [Ecoportal](https://www.ecoportal.net/alimento-estrella/como-se-hace-para-que-una-papa-dure-20-anos-el-secreto-de-los-andes/)
- Night temperatures for tunta: a Peruvian INACAL technical norm context cites -4 °C to -15 °C; press reports cite below -15 °C in Puno; another cites a daily swing from 18 °C to -10 °C. — [Agraria.pe on INACAL norm (Feb 2021)](https://agraria.pe/noticias/inacal-aprobo-norma-tecnica-para-impulsar-buenas-practicas-d-23728); [La República 2020](https://larepublica.pe/sociedad/2020/07/06/en-puno-la-helada-es-indispensable-para-la-supervivencia-lrsd); [Ecoportal](https://www.ecoportal.net/alimento-estrella/como-se-hace-para-que-una-papa-dure-20-anos-el-secreto-de-los-andes/)
- Moisture loss in chuño results from cell lysis during freeze-thaw cycles; ~80% of tuber water removed. — [SciELO Bolivia review, RCFB 9(2)](https://www.scielo.org.bo/pdf/rcfb/v9n2/2310-0265-rcfb-9-02-84.pdf)
- Alpacas: friaje/cold mainly kills crías, few adults; a regional official estimated up to 60% of young can die (unverified estimate); alpacas have little body fat and no lanolin in fleece; wet coats plus wind increase vulnerability; recommendations include avoiding shearing during frosts and using stone corrals. — [El Búho 2013](https://elbuho.pe/archivo/2013/06/03/arequipa-crias-de-alpaca-y-cultivos-no-sobreviven-a-friaje-en-zonas-altas/index.html); [NPR 2016](https://www.npr.org/sections/thetwo-way/2016/07/21/486910805/tens-of-thousands-of-alpacas-die-in-peruvian-cold-snap); [Gestión](https://gestion.pe/peru/crias-de-alpaca-no-resistirian-fuertes-heladas-y-tasa-de-mortalidad-aumentaria-las-razones-clima-bajas-temperaturas-en-la-sierra-ascalpe-midagri-noticia/)
- Up to 180,000 alpaca deaths were attributed to cold in Ayacucho (2017 reports). — [Al Jazeera 2017](https://www.aljazeera.com/news/2017/1/14/cold-weather-kills-180000-alpacas-in-peru)
- Gestión cites a CENEPRED risk assessment saying cría mortality could rise up to four times during frosts. — [Gestión](https://gestion.pe/peru/crias-de-alpaca-no-resistirian-fuertes-heladas-y-tasa-de-mortalidad-aumentaria-las-razones-clima-bajas-temperaturas-en-la-sierra-ascalpe-midagri-noticia/)

### Inferences
- Saturation vapour pressure (FAO-56 eq. 11) — standard, UNVERIFIED IN SESSION: e_s(T) = 0.6108 exp(17.27 T / (T + 237.3)) kPa; actual e_a = e_s(T) RH/100; VPD = e_s - e_a. Source to cite after checking: FAO Irrigation and Drainage Paper 56, ch. 3 (https://www.fao.org/4/x0490e/x0490e07.htm). VPD > ~1.5-2 kPa midday = high evaporative demand (generic horticultural rule, not Andes-specific).
- Dew point (Magnus): gamma = ln(RH/100) + a T/(b + T); Td = b gamma / (a - gamma), a = 17.27, b = 237.3 °C (or 17.625/243.04). Valid roughly -40 to 50 °C; at T < 0 °C, use ice-phase constants (a = 22.46, b = 272.62) for frost point.
- "Chuño index" design (no cited threshold beyond the -4 °C lower bound from the INACAL context): count of consecutive days in the 48-h horizon with T_min <= -4 °C AND daytime RH low (e.g., < 40-50%) AND not humid nights. Only 48 h horizon limits it to "start now / wait".
- Alpaca cría alert: combine T_min (e.g., <= -10 °C at puna elevations) with night wind (wind chill) — note wetness (rain/snow) is a major driver and is NOT available; flag this limitation.
- Comfort indices (THI, Humidex, Heat Index) are irrelevant at these temperatures except valley floors (~2,000-2,500 m, e.g., Callejón de Huaylas); low priority.

### Gaps
- No peer-reviewed thresholds for alpaca/sheep neonatal cold stress (lower critical temperature) found.
- No academic source defining chuño-making meteorological windows quantitatively.

## A6. Communicating uncertainty from a deterministic model

### Takeaway
No external sources were collected in this session; recommendations below are inferences from standard forecast-verification practice.

### Cited Findings
- (none collected in session)

### Inferences
- Use the team's hold-out validation errors per lead time, per hour of day, and per elevation band to build empirical error distributions (quantiles of forecast-minus-observed residuals), then compute exceedance probability: P(T_min <= threshold) = P(residual <= threshold - forecast). This turns a deterministic forecast into a calibrated probability without an ensemble, provided residuals are roughly stationary.
- Communicate as 3-level traffic light (bajo / posible / probable) with plain-language action ("cubra sus plantas", "abrigue a las crías"), lead-time-dependent bands (RMSE grows with lead), and an explicit "fiabilidad" note. For thresholds close to 0 °C, a 1.5-2 °C RMSE makes "possible" a wide category — be honest.
- Show "how often this alert was right" (hit rate / false alarm ratio on the validation period) on the web page to build trust.

### Gaps
- WMO guidelines on communicating forecast uncertainty (WMO-No. 1023 / impact-based forecasting guidelines) not retrieved.

## B1. WhatsApp, SMS, Telegram, voice: costs in Peru (2025-2026)

### Takeaway
WhatsApp Cloud API moved to per-message pricing on 2025-07-01; as of 2026-10-01 service messages beyond 1,000/month and utility templates inside the customer-service window are charged, and Peru's utility rate rose to ~USD 0.03/message (third-party figures). User-initiated replies inside the 24-h window are the cheapest pattern. SMS via Twilio costs ~USD 0.25/segment in Peru (about 8x a WhatsApp utility message). Telegram bots are free but have low adoption in rural Peru (unverified).

### Cited Findings
- Meta: per-message pricing since 2025-07-01 (replaced conversation pricing); charged only for delivered business-to-user messages; categories marketing, utility, authentication, service, plus "Meta Business Agent" messages (added 2026-07-01, USD 2.00 per 1M tokens). — [Meta WhatsApp pricing docs](https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing)
- Service messages were free from 2024-11-01; from 2026-10-01 they are charged, with a free tier of 1,000 service messages per business phone number per month (no rollover); payment method required by 2026-09-30. — [Meta WhatsApp pricing docs](https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing)
- Utility templates sent inside an open customer service window were free 2025-07-01 to 2026-09-30 and are charged from 2026-10-01. The 24-h customer service window opens when the user messages or calls; outside it only templates can be sent. — [Meta WhatsApp pricing docs](https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing)
- Free entry point: users arriving via Click-to-WhatsApp ads open a window of up to 7 days in which replies are free. — [Meta WhatsApp pricing docs](https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing)
- Peru (+51) is a standalone rate-card market; Peru utility and authentication rates increased 2026-10-01; PEN billing currency available from 2026-04-01; Meta can change prices only on Jan 1 / Apr 1 / Jul 1 / Oct 1 with >= 1 month notice. — [Meta WhatsApp pricing docs](https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing)
- Third-party Peru rates (list, USD per delivered message, effective 2026-10-01): marketing ~0.0703, utility ~0.0300, authentication ~0.0121. — [Zernio WhatsApp pricing calculator](https://zernio.com/whatsapp-api-pricing); earlier figures utility ~0.0200 — [Zernio blog](https://zernio.com/blog/whatsapp-business-api-pricing); utility increase for Peru on 2026-10-01 confirmed by [Alibaba Cloud ChatApp notice](https://www.alibabacloud.com/help/en/chatapp/whatsapp-message-rate-adjustments-and-service-conversation-message-billing). ManyChat lists Jan 2026 Peru figures 0.0808/0.0230 with unclear columns — [ManyChat help](https://help.manychat.com/hc/en-us/articles/14281380243740). Official Meta rate card figures not retrieved directly.
- Twilio SMS to Peru: ~USD 0.2476 per segment (outbound), plus phone-number fees; prices may change without notice. — [Twilio SMS pricing Peru](https://www.twilio.com/en-us/sms/pricing/pe); Plivo lists USD 0.185 (Movistar) up to 0.38 depending on carrier — [Plivo Peru SMS pricing](https://www.plivo.com/sms/pricing/pe/); Peru's A2P market changed sharply in 2024 — [Sent.dm Peru SMS pricing](https://www.sent.dm/resources/peru-sms-pricing)

### Inferences
- Cost model for a hackathon demo: a pull design ("send 'helada Carhuaz' to the bot") keeps everything inside service-window replies -> first 1,000/month per number free; push daily alerts are utility templates at ~USD 0.03 each -> 1,000 farmers x 30 days = ~USD 900/month, so push should be limited to threshold-crossing alerts only (e.g., ~5 per month per user -> ~USD 150/month per 1,000 users).
- For the 9-day hackathon, the Meta Cloud API test number (free, limited recipient list) is enough for a demo; Twilio's WhatsApp sandbox is an alternative but adds Twilio per-message fees on top of Meta's.
- Telegram Bot API is free with no per-message fees and supports location pins and voice notes (UNVERIFIED IN SESSION) — fastest to build, but WhatsApp has far larger reach in rural Peru (not sourced here).
- Community radio scripts and printed posters cost nothing per user and reach non-smartphone users; the product can auto-generate a 60-s radio script per province daily (text + TTS audio).

### Gaps
- WhatsApp/Telegram/smartphone penetration in rural Áncash not sourced (INEI ENAHO / OSIPTEL data would answer it).
- IVR/voice-call costs in Peru (Twilio Voice) not retrieved.
- Official Meta Peru rate card numbers not fetched directly (third-party figures only).

## B2. Web hosting, scheduled precompute, and model inference on free tiers

### Takeaway
Safest free architecture: run the ~4 s CPU inference in a GitHub Actions cron job (free for public repos on standard runners), write forecast tiles/JSON to a static site (GitHub Pages or a static HF Space), and render with Leaflet. Streamlit Community Cloud (up to 2.7 GB RAM) can also run 80 MB PyTorch CPU models live. Hugging Face free CPU Basic for Gradio/Docker Spaces has been restricted for new free accounts since ~July 2026 (community reports), so do not depend on it.

### Cited Findings
- HF official hardware table: CPU Basic 2 vCPU, 16 GB RAM, 50 GB disk, "Free"; sleeps after 48 h of inactivity by default. — [HF Spaces hardware docs](https://huggingface.co/docs/hub/main/spaces-gpus); [HF pricing](https://huggingface.co/pricing)
- Since ~2026-07-09/12, community reports say new free accounts cannot host Gradio or Docker Spaces on cpu-basic; error text reported: "Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription." Existing pre-June-2026 Spaces mostly kept working (one user's sample: 249/250). No staff response in the thread. — [HF forum complaint thread](https://discuss.huggingface.co/t/official-community-complaint-revert-free-cpu-basic-spaces-and-remove-anti-developer-sdk-restrictions/177703); [HF forum: quota 0 on new account](https://discuss.huggingface.co/t/free-cpu-basic-quota-is-0-on-new-account/180764)
- Streamlit Community Cloud limits (docs dated Feb 2024): ~690 MB minimum to 2.7 GB maximum memory, 0.078-2 CPU cores; may change without notice. Apps without traffic for 12 hours go to sleep (docs); a forum thread reports 24-72 h depending on weekday. — [Streamlit resource limits](https://docs.streamlit.io/knowledge-base/deploy/resource-limits); [Streamlit manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app); [Streamlit forum on sleep](https://discuss.streamlit.io/t/how-to-prevent-the-app-enter-the-sleep-mode/87959)
- GitHub Actions: standard GitHub-hosted runners are free in public repositories; larger runners are always charged. — [GitHub Docs, Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions); GitHub announced pricing changes in Dec 2025 (self-hosted runner charges, later postponed per third-party report) — [GitHub changelog 2025-12-16](https://github.blog/changelog/2025-12-16-coming-soon-simpler-pricing-and-a-better-experience-for-github-actions/); [dev.to](https://dev.to/kalemi/how-github-actions-pricing-works-m0o)

### Inferences
- Precompute pipeline: cron every 6 h (aligned with GFS cycles + Open-Meteo availability lag) -> fetch Open-Meteo GFS -> run 8 U-Nets + ridge on CPU (~4 s, trivial for a 2-vCPU runner) -> compute indices -> write per-district JSON + PNG/COG tiles -> commit to `gh-pages` or upload as release asset. This also feeds the WhatsApp/Telegram bot (which then only reads JSON: no ML at request time, very cheap serverless).
- GitHub scheduled workflows in public repos are auto-disabled after 60 days without repo activity and cron can be delayed under load (UNVERIFIED IN SESSION; well-known GitHub behavior) — irrelevant for a 9-day hackathon but relevant for a pilot.
- Bot backend options: Cloudflare Workers / Vercel / Render free tiers to host the WhatsApp webhook (limits not verified in this session). Render free web services spin down when idle (unverified), adding cold-start latency to webhooks — Meta requires quick 200 responses.
- PWA: a Leaflet static page with a service worker can cache the latest 48-h forecast for offline use in low-coverage areas; payload per district can be a few KB of JSON.

### Gaps
- Render, Cloudflare Workers and Vercel free-tier limits not retrieved.
- GitHub Actions cron delays and 60-day disablement not confirmed from docs in session.

## B3. Offline/low-bandwidth, Quechua TTS, and point lookup

### Takeaway
Meta's MMS-TTS has a Quechua checkpoint `facebook/mms-tts-quy` (Ayacucho Quechua, VITS, CC-BY-NC-4.0, usable via Transformers >= 4.33); no official `quz` (Cusco) checkpoint was found, and Áncash Quechua (Quechua I, e.g., ISO `qwh` Huaylas) is a different variety — intelligibility for Cordillera Blanca speakers is not guaranteed. Voice notes generated with MMS can be sent over WhatsApp/Telegram and played on community radio.

### Cited Findings
- `facebook/mms-tts-quy` exists on Hugging Face: VITS architecture, licence cc-by-nc-4.0, MMS paper arXiv 2305.13516. — [HF facebook/mms-tts-quy](https://huggingface.co/facebook/mms-tts-quy/tree/20b46f473212527f0718def7dc186f98dd20a595)
- MMS-TTS covers 1,000+ languages, one checkpoint per language, available in Transformers from v4.33. — [HF facebook/mms-tts](https://huggingface.co/facebook/mms-tts)
- Third-party Quechua TTS fine-tunes exist (e.g., `pollitoconpapass/quz-tts-model`, `cportoca/MMS_Quechua_finetuned`), not Meta releases. — [HF quz-tts-model](https://huggingface.co/pollitoconpapass/quz-tts-model/tree/main); [HF MMS_Quechua_finetuned](https://huggingface.co/cportoca/MMS_Quechua_finetuned)

### Inferences
- CC-BY-NC-4.0 is fine for a hackathon/non-commercial pilot but blocks commercial use.
- Whether an MMS checkpoint exists for Áncash Quechua (e.g., `qwh`, `qvh`, `qxn`) should be checked on the Hub (`facebook/mms-tts-<iso>`); MMS covers many low-resource varieties, so it is plausible but unverified. Pre-recorded human voice clips for a fixed set of ~20 alert sentences (recorded by a native speaker) are the more reliable option for 9 days.
- SMS-sized (160-char GSM-7, avoid accents to stay in GSM-7) summaries: e.g., "HELADA FUERTE Carhuaz miercoles 5am -4C. Cubra papa, abrigue crias." Spanish accents force UCS-2 (70 chars/segment), doubling SMS cost.
- Point lookup: WhatsApp and Telegram both deliver shared location pins as lat/lon in the webhook payload (UNVERIFIED IN SESSION), which maps directly to the 3-km grid cell + elevation; free-text place names can be matched against a pre-built gazetteer of Áncash districts/centros poblados (INEI) instead of a paid geocoder; Nominatim (OSM) is free but has a 1 req/s usage policy (unverified).
- Elevation-adjust the grid-cell forecast to the user's point elevation with a lapse rate (~-6.5 °C/km, or the model's own) because 3-km cells span large altitude ranges in the Cordillera Blanca.

### Gaps
- Google Cloud TTS / Azure Quechua support not checked.
- INEI centros poblados gazetteer availability/format not checked.
- Nominatim usage policy and WhatsApp location message payload not verified in session.
