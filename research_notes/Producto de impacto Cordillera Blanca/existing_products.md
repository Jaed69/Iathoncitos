# Existing weather/climate-service products and early-warning systems for smallholders, rural, mountain and fire-prevention users (Peru, Andes, comparable regions)

Scope note: research done 2026-11-29 with web search plus a few page fetches (about 20 tool calls). Many numbers below come from search-result summaries of the cited pages rather than full-text reading. Where a figure is self-reported by the vendor, that is flagged. Items not verified are listed under Gaps, not asserted.

Context for the reader: the team's model outputs 2-m temperature, RH, wind U/V, hourly, 3 km, up to ~48 h, Cordillera Blanca (Áncash), downscaled from Open-Meteo GFS. No precipitation.

## Q1. What do Peruvian institutions (SENAMHI, MIDAGRI, INDECI/SISMATE, CENEPRED, SERFOR, IGP) and NGOs in Áncash already provide?

### Takeaway
Peru has a dense set of official warning channels (SENAMHI avisos with color levels, SISMATE cell broadcast, multisectoral frost/friaje and fire plans, CENEPRED risk scenarios, SERFOR heat-spot monitoring), but they are regional/departmental-scale, issued as press releases/web/social media, and pass through municipalities. No source found shows a district- or field-scale, hourly, 1–2-day frost or fire-weather forecast pushed to individual Áncash farmers. NGO work in Áncash (CARE Glaciares+) focused on glacier-lake flood risk, not agro-meteorological services.

### Cited Findings
**SENAMHI avisos and frost/friaje**
- SENAMHI issues color-coded avisos (yellow/orange/red) for frost and cold by department; e.g., an orange alert for "heladas extremas" covered 14 highland regions including Áncash, with intense cold and gusts up to 45 km/h — [RCR Perú](https://www.rcrperu.com/senamhi-activa-alerta-naranja-por-heladas-extremas-en-14-regiones-de-la-sierra/); an orange alert for falling temperature covered Lima and 12 regions in Nov 2025 — [Infobae 2025-11-19](https://www.infobae.com/peru/2025/11/19/vuelve-el-frio-senamhi-activa-alerta-naranja-por-drastico-descenso-de-temperatura-en-lima-y-12-regiones/).
- Current alert (as of 2026-11-29): red alert for unusually warm nights, 29 Nov–2 Dec 2026, 22 regions including Áncash, attributed to El Niño — [Infobae 2026-11-29](https://www.infobae.com/peru/2026/11/29/fenomeno-el-nino-provocara-noches-con-hasta-26-c-en-lima-y-la-costa-peruana-senamhi-advierte-ante-nueva-ola-de-calor-nocturna/); [Diario Correo](https://diariocorreo.pe/peru/senamhi-activa-alerta-roja-por-temperaturas-nocturnas-de-hasta-26-c-en-lima-y-otras-regiones-noticia/).
- SENAMHI's Áncash "Heladas y Friajes" page is dominated by friaje (jungle) press releases; communication is by press release, website and social media ("recomienda a la población mantenerse informada a través de la página web y redes sociales oficiales"); typical lead time 3–10 days (e.g., a 25 Jun 2025 notice covering 30 Jun–3 Jul); no district-level frost categories/thresholds shown on that page; sections "Avisos", "Distritos priorizados" and a link to the Observatorio Nacional del Tiempo, Agua y Clima exist — [SENAMHI Áncash Heladas y Friajes](https://www.senamhi.gob.pe/main.php?dp=ancash&p=heladas-y-friajes).
- SENAMHI/MIDAGRI preventive frost notices are reportedly sent to phones by SMS or WhatsApp without needing permanent internet — [AgroPerú](https://www.agroperu.pe/el-nino-la-tecnologia-agricola-para-la-adaptacion-al-cambio-climatico-es-clave-para-proteger-al-sector/) (trade press; no reach figures given).

**SISMATE (MTC/INDECI cell broadcast)**
- SISMATE uses Cell Broadcast to all phones on antennas in a geographic zone; works on 2G/3G/4G without mobile data; free to users; complementary to radio/TV — [MTC SISMATE](https://portal.mtc.gob.pe/comunicaciones/sismate/queessismate.html); [MTC at ITU 2021](https://www.itu.int/en/ITU-R/seminars/rrs/2021-Americas/Forum/Session%203_Emergency%20Communications/MTC%20PERU_SISMATE.pdf).
- Only INDECI triggers it, when it determines probability or confirmation of a disaster; a national test reached ~22.5 million people; only works where there is mobile coverage — [Gestión](https://gestion.pe/peru/sismate-recibiste-el-mensaje-de-alerta-temprana-y-hasta-cuando-continuara-indeci-mtc-desastres-naturales-sismos-noticia/); [Infobae 2026-11-04 drill](https://www.infobae.com/peru/2026/11/04/sismate-activo-alerta-en-celulares-de-peruanos-el-mensaje-que-sorprendio-hoy-durante-el-simulacro-por-sismo-seguido-de-tsunami/).
- SISMATE suffered unauthorized access used to send false quake/tsunami messages (MTC confirmed) — [ATV](https://www.atv.pe/noticia/sismate-que-es-como-funciona-hackeado/). Trust risk for any channel that over- or mis-alerts.

**Fire: SENAMHI + SERFOR + CENEPRED**
- SENAMHI issues numbered "Avisos de Condiciones Atmosféricas Favorables para Incendios Forestales"; e.g., Aviso N.° 10, 11–16 Oct 2026, southern highlands (Huancavelica, Ayacucho, Apurímac, Arequipa, Moquegua, Tacna, Puno), risk moderate to extreme — [Infobae 2026-10-15](https://www.infobae.com/peru/2026/10/15/senamhi-advierte-que-persisten-condiciones-secas-en-la-sierra-y-selva-del-pais/); [RPP](https://rpp.pe/peru/actualidad/senamhi-alerta-que-condiciones-climaticas-podrian-agravar-incendios-forestales-noticia-1712156).
- SENAMHI also produces a daily "Condiciones Atmosféricas de los Incendios Forestales" report for selva and sierra (example Sep 2024 in MINAM repository) — [SINIA/MINAM](https://sinia.minam.gob.pe/documentos/condiciones-atmosfericas-incendios-forestales-0).
- SERFOR's satellite system registered 3,312 heat spots on 11 Oct 2026 — [Infobae 2026-10-15](https://www.infobae.com/peru/2026/10/15/senamhi-advierte-que-persisten-condiciones-secas-en-la-sierra-y-selva-del-pais/) (via search summary).
- Plan Multisectorial ante Incendios Forestales 2025–2027 (DS 010-2025-PCM): >1 million people in 750 districts at high/very high risk (~511k very high, ~567k high) — [InfoRegión](https://inforegion.pe/el-nino-eleva-el-riesgo-de-incendios-forestales-en-el-peru-y-mas-de-un-millon-de-personas-de-750-distritos-podrian-quedar-expuestas-durante-la-temporada-2025-2026/); CENEPRED scenario — [CENEPRED escenario 2025–2027](https://sigrid.cenepred.gob.pe/sigridv3/storage/biblioteca//17792_escenario-de-riesgo-ante-incendios-forestales-en-el-marco-del-plan-multisectorial-2025-2027.pdf).
- Fire season normally 3–4 months; El Niño could extend it to 6 months — [La República 2026-09-18](https://larepublica.pe/sociedad/2026/09/18/fenomeno-el-nino-podria-ampliar-a-seis-meses-la-temporada-de-incendios-forestales-en-peru-567936).
- 2024 Peru wildfires: July–October 2024, at least 15 killed and 134 injured — [Wikipedia: 2024 Peru wildfires](https://en.wikipedia.org/wiki/2024_Peru_wildfires).

**Frost/friaje multisectoral plan and health (see Q5)**
- Plan Multisectorial ante Heladas y Friaje 2022–2024 (DS 047-2022-PCM), followed by a 2025–2027 plan with a monitoring and evaluation plan — [CENEPRED PMHF 2025–2027 M&E](https://sigrid.cenepred.gob.pe/sigridv3/storage/biblioteca/18526_6729942-plan-de-seguimiento-y-evaluacion-pmhf-2025-2027.pdf); [gob.pe](https://www.gob.pe/22681).

**IGP and pilots**
- IGP installed frost-alert technology at Huayao (Junín) in 2026, able to warn up to 2 days ahead, relying on municipalities and regional agriculture offices to relay to farmers — [HY Times 2026-05-19](https://hytimes.pe/2026/05/19/tecnologia-instalada-en-huayao-alertara-heladas-con-anticipacion-para-evitar-perdidas-en-el-agro/).
- Imata (Arequipa) high-Andean SAT (2014) gave information on extreme cold events 15 days ahead — [Universidad de Lima blog](https://www.ulima.edu.pe/investigacion/blog/sistemas-de-alerta-temprana-sat).
- Puno Red Cross/INDECI forecast-based (PbP) frost/snow project with automatic dispatch software sending email and SMS to regional/local SAT actors and community leaders — [Red Cross Climate Centre brochure](http://www.climatecentre.org/downloads/files/Brochure%20Tecnico%20-%20Puno.pdf).
- 2011–2012 DIPECHO community SAT for frost, snow and cold waves with Soluciones Prácticas, PREDES, Diakonie, Welthungerhilfe (Agro Acción Alemana) — [EIRD systematization](https://eird.org/pr14/cd/documentos/espanol/AmericadelSurHerramientasydocumentos/Alertatemprana/H_22_Agro_Accion_Alemana_PE_SAT.pdf). Project-bound; no evidence found that it persisted.

**NGOs in Áncash**
- Glaciares+ (COSUDE-funded, CARE Perú + University of Zurich, with ANA) ran ~7 years in Carhuaz and Huaraz on glacier risk and productive water use; produced flood safe-zone/evacuation maps distributed on a 2018 calendar to 2,000 families in the Quillcay sub-basin (Huaraz) — [COSUDE project page](https://www.eda.admin.ch/dezaprojects/SDC/en/2011/7F07833/phase2.html); [CARE Glaciares](https://www.care.org/our-work/food-and-nutrition/water/glaciares/); [Cooperación Suiza](https://www.cooperacionsuiza.pe/march-25-2018/).
- High-altitude climbing above 5,000 m in Huascarán National Park was prohibited during a rainy-season period (start 24 Dec, until end of March; year not stated in the summary) — [ExplorersWeb](https://explorersweb.com/high-altitude-climbing-banned-in-perus-cordillera-blanca/).

### Inferences
- The official pipeline is "national model → departmental aviso → municipality/press/social media". The missing layer is last-mile, hyper-local, short-lead (0–48 h) guidance. That is exactly what a 3-km hourly T2m/RH/wind product can supply (e.g., "your district, tonight 02:00–06:00, Tmin −3 °C at 3,800 m").
- Áncash frost products seem underserved relative to the southern Andes (Puno, Arequipa, Cusco get most pilots).
- A new product should feed official actors (municipal Oficina de Gestión del Riesgo, Agencia Agraria, INDECI) rather than compete with SENAMHI's mandate; legally only SENAMHI issues official avisos, so the product should be framed as decision support/complement.

### Gaps
- No evidence found of SENAMHI's own WRF/downscaling resolution for Áncash, its verification scores, or a district frost forecast map; the "Distritos priorizados" content was not retrieved.
- "Senamhi app" features, downloads and MIDAGRI SMS/WhatsApp reach numbers not found.
- CENEPRED frost-specific risk scenarios for Áncash not retrieved.
- Soluciones Prácticas, Helvetas, CONDESAN, Instituto de Montaña, Cáritas Huaraz climate-service work in Áncash not found in searches (Helvetas has an Adaptation Fund project with Profonanpe covering Áncash, but no climate-service details).
- No evaluation (reach, use, impact) of any Peruvian frost alert found.

## Q2. Which international smallholder climate services have measured impact, and how strong is the evidence?

### Takeaway
Rigorous evidence shows digital information changes behavior modestly but cheaply: the Science meta-review finds ~4% yield gains and 22% higher odds of adopting recommended inputs. The strongest RCT on forecasts specifically (Telangana monsoon onset) shows farmers re-size planting decisions by ~±21–22%. Most product-level impact claims (Ignitia, Farmer.Chat, IMD AAS) are self-reported or non-randomized. Participatory co-production (Colombia MTA) has positive but mostly qualitative evidence.

### Cited Findings
**Meta-evidence**
- Fabregas, Kremer & Schilbach (Science 2019): digital agricultural information raised yields by 4% and the odds of adopting recommended inputs by 22%; low cost per farmer — [Science review PDF (MIT)](https://economics.mit.edu/sites/default/files/2022-09/agricultural-advice-science.pdf); GiveWell notes wide confidence intervals and also cites a 1.6% figure without clear reconciliation — [GiveWell PxD](https://www.givewell.org/international/technical/programs/precision-agriculture-for-development).
- Six SMS extension experiments in East Africa (Fabregas, Kremer, Lowes, On, Zane, AEJ: Applied 2025): meta-analytic 1.22-fold increase in odds of acquiring recommended inputs — [AEJ 2025 PDF (ATAI)](https://www.atai-research.org/wp-content/uploads/2025/02/fabregas-et-al-2025-digital-information-provision-and-behavior-change-lessons-from-six-experiments-in-east-africa.pdf); [NBER w32048](https://www.nber.org/system/files/working_papers/w32048/w32048.pdf).
- A 2025 pooled analysis (Beach et al.) reportedly finds ~6% gains in yields and incomes — [ResearchGate meta-analysis](https://www.researchgate.net/publication/392450717_Meta-analysis_of_the_impacts_of_digital_information_interventions_on_agricultural_development) (seen via search summary only; verify before quoting).

**Forecast RCT (India)**
- Burlig, Jina, Kelley, Lane, Sahai (NBER w32173): 250 villages in Telangana randomized to forecast / insurance / control. Forecast recipients' beliefs moved 27% closer to the forecast onset date; told "later than expected" → land cultivated −22%, 31% less likely to add a crop; told "earlier" → +21% land, 36% more likely to grow a cash crop. Severe flooding disrupted profit translation — [NBER Digest 2024-06](https://www.nber.org/digest/202406/weather-forecasts-and-farming-practices-india); [J-PAL](https://www.povertyactionlab.org/evaluation/impact-long-range-weather-forecasts-farmers-india); [EPIC](https://epic.uchicago.edu/news/access-to-accurate-climate-trends-helps-farmers-make-better-investment-decisions/).

**Ignitia (West Africa, SMS rain forecasts)**
- 2018 Securing Water for Food evaluation (Ghana): mean annual income gain $476, median $168 (secondary cites ~$480) — [Rethink Priorities](https://rethinkpriorities.org/research-area/better-weather-forecasting/) (via search summary).
- Benin 2025 study, 180 farmers (120 users / 60 non-users, non-random): yields higher by 30% pepper, 22% maize, 20% soybean, 17% peanut, 13% cassava — [Zenodo](https://zenodo.org/records/15274309).
- Company-reported: 92% reported yield gains, 91% income gains (Ghana 2021); claims ~2x global-model accuracy in tropics; claims "up to 80%" income increase in Mali study — [UNDP Digital X](https://digitalx.undp.org/catalogs/ignitia.html); [The Index Project](https://theindexproject.org/post/ignitia). Marketing claims, unverified.
- IPA/Northwestern RCT (Udry et al.): 3,128 Ghana maize farmers, arms = ISKA daily SMS rain probability (today + tomorrow) / ISKA + weather-tailored maize guidance / control; "Results are forthcoming" — [IPA](https://poverty-action.org/study/can-text-message-weather-alerts-improve-decision-making-and-investment-outcomes-farmers-ghana).

**India IMD Agromet Advisory Services (GKMS/AAS, Meghdoot app)**
- NCAER 2015 (via secondary): annual economic benefit ~US$7.575 bn, potential US$32 bn with full uptake; 93% of farmers find forecasts reliable; later NCAER (2019/2020, cited inconsistently): 98% modified ≥1 of 9 practices — [ResearchGate review](https://www.researchgate.net/publication/323865944_Agrometeorological_Advisory_Services_for_Sustainable_Development_in_Indian_Agriculture); [IMD "Voices from the Field"](https://imdagrimet.gov.in/Files/Kalp_Sankalp/Final_merge_Voices.pdf). Survey-based, not causal.
- NCAP study: 10–25% economic benefit from adopting advisories — cited via [SAFOAM](https://safoam.org.in/admin/assets/upload/home/39125_Agrometeorological%20Activities%20in%20India.pdf).
- Meghdoot app, Ladakh (100 farmers, registered vs non-registered): barley yield +12.13%, wheat +16.71% — [IJEE](https://acspublisher.com/journals/index.php/ijee/article/view/1452). Small, non-random. ~92% satisfaction in Bidar survey (blog) — [IMD blog](https://imdweather1875.wordpress.com/2021/09/23/impact-and-feedback-of-gramin-krishimausam-sewa/).

**Digital Green Farmer.Chat (GenAI chatbot)**
- Self-reported: 60–80% of active users changed practices within 30–60 days; reach figures inconsistent (15,000 farmers / 12 M answers vs ~2.4 M farmers / >10 M queries; "10 lakh" = 1 M users milestone); ~€0.012 per interaction; Kenya: 8,805 users, 7 counties, >300,000 queries; IDinsight third-party: 67% of active users applied advice; three RCTs underway — [GitLab Foundation](https://www.gitlabfoundation.org/our-journey/empowering-kenyan-farmers-how-ai-is-revolutionizing-agriculture-with-digital-green); [Rural Voice](https://eng.ruralvoice.in/agritech/digital-green-ai-farming-assistant-crosses-10-lakh-users.html); [SAS-P](https://sas-p.nl/article/farmer-chat-helps-farmers-in-asia-and-africa-digital-green/); [High et al. 2026, SAGE](https://journals.sagepub.com/doi/10.1177/24551333251345224).

**Colombia / Latin America Mesas Técnicas Agroclimáticas (MTA)**
- CCAFS Working Paper 299 "Cosecha de Alcances" (2020): 25 MTAs (2014–2016) in Córdoba, Sucre, Cauca; >140 verified changes across 5 domains (trust in local climate info, understandable info, democratized knowledge, practice changes, institutional influence) — [CGSpace 10568/107255](https://cgspace.cgiar.org/handle/10568/107255).
- 2014: 170 rice farmers avoided losses >US$3.6 M (Córdoba, based on a forecast of a dry season) — [CCAFS MTA page](https://ccafs.cgiar.org/local-technical-agroclimatic-committees-mta-its-acronym-spanish); Cauca yield evidence rests on one doctoral thesis — [CCAFS "Bridging the gap"](https://ccafs.cgiar.org/sites/default/files/projects/attachments/Bridging%20the%20gap%20between%20climate%20science%20and%20farmers%20in%20Colombia.pdf).
- Scale: 39 MTAs across Guatemala, Honduras, Colombia, Nicaragua, Chile, Panama, El Salvador, Peru, Paraguay, Mexico (another source says 31 in 7 countries) — [CCAFS](https://ccafs.cgiar.org/local-technical-agroclimatic-committees-mta-its-acronym-spanish); [Research Outreach](https://researchoutreach.org/articles/enfrentandonos-gestion-riesgos-climaticos-colombia/). Still active in 2024 (Fenalce consolidation report) — [Fenalce 2024](https://www.fenalce.co/wp-content/uploads/2026/01/Consolidacion-Mesas-Tecnicas-Agroclimaticas-2024.pdf).

**Chile Agromet (INIA + partners)**
- RAN-AGROMET: public-private network of 433 automatic stations (INIA, FDF, Vinos de Chile, CEAZA); alert system notifies registered users of frost by phone or email; web platform alertas.agromet.cl lists stations by region with current alert; frost alert activated most precisely at 22:00 daily — [Agromet news](https://www.agromet.cl/nuevo-sistema-de-monitoreo-y-alertas-agromet); [alertas.agromet.cl](https://alertas.agromet.cl/); [Chile Agrícola](https://www.chileagricola.cl/sistema-de-pronostico-de-heladas/).
- Colombia (Boyacá, Oicatá) potato frost early-warning with a predictive mathematical model — [FAO AGRIS](https://agris.fao.org/search/en/providers/124867/records/69427ca9f2f3b97244069c14).

### Inferences
- Effect sizes for information-only services are modest; the value case rests on near-zero marginal cost per user and on avoided catastrophic losses (frost, fire) rather than average yield.
- Short-range (0–2 day) rain/frost info changes tactical actions (irrigate before frost, cover, harvest, delay burning); long-range info changes strategic actions (what/how much to plant). The team's 48-h product fits tactical frost/fire/heat decisions, not planting decisions.
- Chile's Agromet "station-anchored alert at 22:00 sent to registered phones" is the closest working template for a frost product; the Peru analog lacks dense stations, so a downscaled grid could fill that role if verified against the few existing stations.

### Gaps
- Esoko, iShamba, aWhere, Kenya Met county agro-advisories, PxD weather-specific programs: no rigorous impact numbers retrieved in this pass.
- Bolivia (SENAMHI Bolivia) and Ecuador (INAMHI) frost alert systems: not retrieved.
- Kisan SMS (mKisan) impact studies not retrieved.
- Primary NCAER reports not accessed; numbers are secondary citations.

## Q3. What do mountain/outdoor forecast products offer and lack for the Cordillera Blanca?

### Takeaway
Global products (Mountain-Forecast, Meteoblue, Meteoexploration, Snow-Forecast) give Huascarán elevation-banded forecasts in English, but publish no local verification; Meteoblue itself warns complex terrain is very hard to predict. No Peru-specific, Spanish/Quechua, offline-capable, verified mountain forecast was found.

### Cited Findings
- Mountain-Forecast has Huascarán pages per elevation (3,000–6,768 m), updated every 6 h, marketed as "thoroughly tested and trusted by climbers" (no verification statistics) — [Mountain-Forecast Huascarán 5000 m](https://www.mountain-forecast.com/peaks/Huascaran/forecasts/5000); [Mountain-Forecast home](https://mountain-forecast.com/).
- Meteoexploration offers Huascarán forecasts (incl. Spanish UI) — [Meteoexploration](https://www.meteoexploration.com/en/forecasts/Huascaran/?lang=es).
- Meteoblue offers multimodel comparison for places like Huarán, and states complex mountain terrain is very challenging and low clouds/precipitation can develop rapidly undetected — [Meteoblue multimodel](https://www.meteoblue.com/en/weather/forecast/multimodel/huar%c3%a1n_peru_3939280).
- Climbing above 5,000 m in Huascarán NP restricted during rainy season (Nov–Mar is low season with frequent snow/bad weather) — [ExplorersWeb](https://explorersweb.com/high-altitude-climbing-banned-in-perus-cordillera-blanca/).

### Inferences
- Climbers/guides are a small but paying, tech-literate segment; wind at ridge level and freezing level matter most. The team outputs 2-m variables only, so freezing-level/summit-wind products would be weak; valley/approach (trekking, camps at 4,000–5,000 m) temperatures and night lows are the defensible niche.
- Showing local verification (forecast vs. station) would itself be a differentiator, since no competitor publishes it for this range.

### Gaps
- No independent accuracy evaluation of any global product over the Cordillera Blanca found.
- Casa de Guías Huaraz practices and which forecasts guides use: not found.
- Windy feature set for Peru not researched in this pass.

## Q4. How are fire-weather products computed (inputs) and communicated?

### Takeaway
Every established fire-danger index needs precipitation: the Canadian FWI needs noon T, RH, 10-m wind and 24-h precipitation; Brazil INPE's Risco de Fogo is built on "days without rain" in the last 120 days, adjusted by min RH (<40% raises risk), max T and vegetation, and runs on GFS forecasts. The team's T/RH/wind are three of four FWI inputs, so a fire product needs a precipitation source (coarse GFS precipitation or satellite rainfall) for the fuel-moisture memory.

### Cited Findings
- FWI inputs: air temperature and RH at 2 m, wind at 10 m, 24-h precipitation ending at local standard noon — [CWFIS Data Sources and Methods](https://cwfis.cfs.nrcan.gc.ca/background/dsm/fwi); open implementation in R `cffdrs` — [CRAN cffdrs](https://cran.r-project.org/web/packages/cffdrs/refman/cffdrs.html).
- Canada's extended forecasts use the median of a 40-member ensemble to predict T, RH, wind and 24-h precipitation at >250 stations for 14 days; gridding uses inverse-distance-squared with elevation adjustment of temperature and RH recomputed from elevation-adjusted temperature — [CWFIS](https://cwfis.cfs.nrcan.gc.ca/background/dsm/fwi); [CWFIS seasonal backgrounder](https://cwfis.cfs.nrcan.gc.ca/downloads/docs/en/references/seasonal-forecast/seasonal-forecast-backgrounder.pdf).
- With daily climate data, daily max T, total precip, min/mean RH and mean wind are substituted for noon values — [NCAR Climate Data Guide FWI](https://www.climatedataguide.ucar.edu/climate-data/canadian-forest-fire-weather-index-fwi).
- INPE Risco de Fogo: base = "Dias de Secura" (consecutive days without rain in last 120 days), uses precipitation accumulated over 5, 10, 30, 60, 90, 120 days; basic risk per 7 vegetation types; adjusted by min RH (risk increases below 40%) and max T (linear); RF = Rb × FU × FT; five classes mínimo/baixo/médio/alto/crítico; operational inputs from GFS (precip, Tmax, RH) — [INPE method 2019](https://dataserver-coids.inpe.br/queimadas/queimadas/Publicacoes-Impacto/documentos/RiscoFogo_Sucinto_v11_2019.pdf); [INPE method 2013](https://dataserver-coids.inpe.br/queimadas/queimadas/Publicacoes-Impacto/documentos/RiscoFogo_Sucinto_20130911.pdf); [INPE 2024 yearbook](https://dataserver-coids.inpe.br/queimadas/queimadas/riscofogo_meteorologia/anuario_risco_de_fogo/anuario_risco_de_fogo_2024.pdf). Some versions add topographic and latitudinal effects — [INPE Serra do Cipó study](http://mtc-m16c.sid.inpe.br/col/sid.inpe.br/mtc-m16c/2021/12.09.11.43/doc/Martins_analise.pdf).
- Peru: SENAMHI communicates fire weather as numbered avisos with moderate→extreme risk by region, plus a daily condition report (see Q1); SERFOR reports satellite heat spots — [Infobae](https://www.infobae.com/peru/2026/10/15/senamhi-advierte-que-persisten-condiciones-secas-en-la-sierra-y-selva-del-pais/); [SINIA](https://sinia.minam.gob.pe/documentos/condiciones-atmosfericas-incendios-forestales-0).

### Inferences
- In the Andes, many fires start from agricultural burning (quema de pastos/rastrojos); an hour-by-hour "safe/unsafe burn window" (low wind, higher RH, early morning) is a decision people actually make, and needs only T/RH/wind for the next 48 h plus a dryness state from recent rain. This is a concrete fit for the team's hourly 3-km outputs that coarse daily regional avisos cannot give.
- The FFMC (fine fuel moisture) component responds within hours to RH/T/wind, so an hourly FFMC-like indicator is computable from the team's outputs, with precipitation taken from GFS/satellite at coarse resolution.

### Gaps
- GWIS (Copernicus/JRC) and NASA FIRMS details (resolution, forecast inputs, alert channels) not retrieved in this pass.
- Methodology of SENAMHI's own fire aviso (which index, which inputs) not found.
- No data found on the share of Áncash fires caused by agricultural burning.

## Q5. How do health-related cold/heat alerts (heladas, friaje, heat waves) reach people in Peru?

### Takeaway
The health response is planned through the Multisectoral Plan for Frost and Friaje (vaccination, medicines, IRA/pneumonia focus on under-5s and elderly), triggered by SENAMHI avisos; no evidence was found of targeted radio or Quechua-language alerting.

### Cited Findings
- Main risk: acute respiratory infections and pneumonia in children under 5, pregnant women and elderly in high-Andean and jungle areas; MINSA vaccinates under-5s and ≥60 against influenza and pneumococcus; report: 22,893 infants vaccinated against influenza and 21,297 against pneumococcus vs a goal of 209,901 under-5s in 10 prioritized regions — [Andina](https://andina.pe/agencia/noticia-minsa-fortalece-vacunacion-contra-influenza-y-neumococo-regiones-heladas-y-friaje-895939.aspx); [DGE teleconference](https://www.dge.gob.pe/portal/docs/tools/teleconferencia/2022/SE392022/04.pdf).
- Plan Multisectorial ante Heladas y Friaje 2022–2024 (DS 047-2022-PCM) and 2025–2027 M&E plan — [CENEPRED](https://sigrid.cenepred.gob.pe/sigridv3/storage/biblioteca/18526_6729942-plan-de-seguimiento-y-evaluacion-pmhf-2025-2027.pdf); MEF summary of frost/friaje effects — [MEF](https://www.mef.gob.pe/contenidos/archivos-descarga/01_Efectos_Heladas_y_Friajes-Resumen_Ejecutivo.pdf).
- Heat side: SENAMHI red alert for warm nights (up to 26 °C on the coast), 29 Nov–2 Dec 2026, 22 regions — [Infobae](https://www.infobae.com/peru/2026/11/29/fenomeno-el-nino-provocara-noches-con-hasta-26-c-en-lima-y-la-costa-peruana-senamhi-advierte-ante-nueva-ola-de-calor-nocturna/).

### Inferences
- Health actors (puestos de salud, Programa JUNTOS, schools) are an under-used channel: a 24–48 h hyper-local extreme-cold notice could time home visits or school schedules, but this is hypothesis, not evidence.

### Gaps
- No source on radio/Quechua communication of cold alerts; no evaluation of whether avisos change household behavior.

## Q6. What does evidence say makes climate information change decisions (channel, language, lead time, trust, co-production, cost)?

### Takeaway
Behavior changes when info is local, actionable (paired with a "what to do"), trusted, and cheap to receive; evidence is strongest for SMS/voice at very low cost per user, for pairing forecasts with advice (tested directly in the Ghana RCT design), and for participatory co-production building trust (MTA). Lead time must match the decision.

### Cited Findings
- Low cost scale: digital advice achieves ~4% yield gain at very low per-farmer cost — [Science 2019](https://economics.mit.edu/sites/default/files/2022-09/agricultural-advice-science.pdf); Farmer.Chat claims €0.012 per interaction — [GitLab Foundation](https://www.gitlabfoundation.org/our-journey/empowering-kenyan-farmers-how-ai-is-revolutionizing-agriculture-with-digital-green).
- Forecast + advice vs forecast alone is being tested explicitly (ISKA vs ISKA + maize guidance) — [IPA](https://poverty-action.org/study/can-text-message-weather-alerts-improve-decision-making-and-investment-outcomes-farmers-ghana).
- Farmers update beliefs toward a credible forecast (27% closer) and adjust investment in both directions — [NBER Digest](https://www.nber.org/digest/202406/weather-forecasts-and-farming-practices-india).
- Trust and understandability were the first two of five MTA transformation domains — [CGSpace WP 299](https://cgspace.cgiar.org/handle/10568/107255).
- No-data channels matter: SISMATE cell broadcast works without data on 2G+; SENAMHI/MIDAGRI notices by SMS/WhatsApp without permanent internet — [MTC](https://portal.mtc.gob.pe/comunicaciones/sismate/queessismate.html); [AgroPerú](https://www.agroperu.pe/el-nino-la-tecnologia-agricola-para-la-adaptacion-al-cambio-climatico-es-clave-para-proteger-al-sector/).
- Timing: Chile Agromet triggers frost alerts at 22:00, giving the night to act — [Chile Agrícola](https://www.chileagricola.cl/sistema-de-pronostico-de-heladas/).

### Inferences
- For Cordillera Blanca: push (SMS/WhatsApp/voice) beats pull (web/app); evening delivery for frost; a short action line per alert; Spanish plus Quechua (Ancash Quechua) audio; co-design with a local table (MTA-style, with Agencia Agraria, SENAMHI Huaraz, juntas de usuarios, comunidades campesinas).

### Gaps
- Direct comparative evidence on radio vs SMS vs voice vs WhatsApp, and on Quechua delivery, was not retrieved (Farm Radio International, PxD voice evidence not searched).

## Q7. Typical failures and what a new product could improve (comparative catalogue and gaps)

### Takeaway
Recurring failures: coarse/regional granularity, communication through press/social media rather than to the user, no verification shown to users, one-off donor projects that end (DIPECHO 2011–12, Imata 2014), vendor impact claims without rigorous evidence, and trust damage from false alerts (SISMATE hack). Opportunity: a verified, hyper-local, 0–48 h frost/burn-window/heat-cold decision service delivered by SMS/WhatsApp/voice, plugged into existing municipal and SENAMHI actors.

### Cited Findings
Comparative catalogue (fields not found are marked "n/f"):

| Product | Operator | Users | Channel | Content | Resolution / lead | Scale | Impact evidence | Cost | Weaknesses |
|---|---|---|---|---|---|---|---|---|---|
| SENAMHI avisos (frost, cold, heat, fire) | SENAMHI (state) | General public, authorities | Web, press, social media; SMS/WhatsApp mentioned | Color-coded warnings by department | Departmental; ~1–10 days | National | None found | Public | Coarse, push to individual not evidenced — [SENAMHI](https://www.senamhi.gob.pe/main.php?dp=ancash&p=heladas-y-friajes) |
| SISMATE | MTC + INDECI | All phones in zone | Cell broadcast (no data needed) | Disaster alerts | Antenna zone | ~22.5 M in test | None found | Free to user | Only INDECI triggers; hack incident — [Gestión](https://gestion.pe/peru/sismate-recibiste-el-mensaje-de-alerta-temprana-y-hasta-cuando-continuara-indeci-mtc-desastres-naturales-sismos-noticia/); [ATV](https://www.atv.pe/noticia/sismate-que-es-como-funciona-hackeado/) |
| SENAMHI fire avisos + SERFOR heat spots | SENAMHI, SERFOR | Authorities | Avisos, daily report | Fire-weather risk, satellite hotspots | Regional; days | National | None found | Public | Not hourly or local — [SINIA](https://sinia.minam.gob.pe/documentos/condiciones-atmosfericas-incendios-forestales-0) |
| IGP Huayao frost alert | IGP | Farmers via municipalities | Relay via local offices | Frost | Local; up to 2 days | Pilot (Junín) | None yet | n/f | Relay-dependent — [HY Times](https://hytimes.pe/2026/05/19/tecnologia-instalada-en-huayao-alertara-heladas-con-anticipacion-para-evitar-perdidas-en-el-agro/) |
| Puno PbP (Red Cross) | Cruz Roja, INDECI | SAT actors, leaders | Email, SMS | Frost/snow triggers | Local | Project | n/f | Donor | Project-bound — [Climate Centre](http://www.climatecentre.org/downloads/files/Brochure%20Tecnico%20-%20Puno.pdf) |
| Glaciares+ | CARE Perú, UZH, COSUDE | Huaraz/Carhuaz families | Maps, calendars | GLOF risk, evacuation | Sub-basin | 2,000 families (calendar) | n/f | Donor | Not agro-met — [COSUDE](https://www.eda.admin.ch/dezaprojects/SDC/en/2011/7F07833/phase2.html) |
| Ignitia / ISKA | Ignitia (private) | West African smallholders | SMS | Rain probability today/tomorrow | Local; 1–2 days | n/f | Non-random positive; RCT pending | Subscription (n/f) | Claims mostly self-reported — [IPA](https://poverty-action.org/study/can-text-message-weather-alerts-improve-decision-making-and-investment-outcomes-farmers-ghana) |
| IMD AAS / Meghdoot | IMD + agri universities | Indian farmers | App, SMS, bulletins | Forecast + crop advice | District/block | National | Surveys, non-random | Public | Survey-based benefit — [ResearchGate](https://www.researchgate.net/publication/323865944_Agrometeorological_Advisory_Services_for_Sustainable_Development_in_Indian_Agriculture) |
| Farmer.Chat | Digital Green (NGO) | Smallholders (Asia, Africa) | Chat (GenAI), multilingual | Q&A advice | n/a | ~1 M+ (inconsistent) | IDinsight 67% applied; RCTs pending | ~€0.012/interaction | Self-reported — [Rural Voice](https://eng.ruralvoice.in/agritech/digital-green-ai-farming-assistant-crosses-10-lakh-users.html) |
| MTA | CIAT/CCAFS, ministries, guilds | Farmer groups | Participatory tables + bulletins | Seasonal agroclimatic advice | Local; seasonal | 31–39 MTAs, 7–10 countries | Outcome harvesting, >140 changes | Public/donor | Seasonal, not short-range — [CGSpace](https://cgspace.cgiar.org/handle/10568/107255) |
| Agromet Chile | INIA, FDF, Vinos de Chile, CEAZA | Growers | Web, phone/email alerts | Frost alert | 433 stations; nightly | National | n/f | Public-private | Station-bound — [Agromet](https://www.agromet.cl/nuevo-sistema-de-monitoreo-y-alertas-agromet) |
| INPE Risco de Fogo | INPE (Brazil) | Fire agencies | Daily maps | Fire risk (5 classes) | Gridded; GFS-driven | National | n/f | Public | Daily, not hourly — [INPE](https://dataserver-coids.inpe.br/queimadas/queimadas/Publicacoes-Impacto/documentos/RiscoFogo_Sucinto_v11_2019.pdf) |
| Mountain-Forecast / Meteoblue | Private | Climbers, tourists | Web/app | Elevation forecasts | Global models; days | Global | None published locally | Freemium | No local verification, English-first — [Meteoblue](https://www.meteoblue.com/en/weather/forecast/multimodel/huar%c3%a1n_peru_3939280) |

### Inferences
- Gaps a 3-km, hourly, 48-h T/RH/wind product can credibly fill:
  1. Frost night alert per district/community and altitude band, sent at evening (Chile Agromet template), with one action line (riego, cobertura, cosecha anticipada, abrigo de animales).
  2. Agricultural-burn window ("hoy no queme / quema solo 06:00–09:00") using hourly RH/wind plus a coarse dryness state — matches Peru's fire problem and SENAMHI's regional fire avisos at a finer scale.
  3. Cold/heat household and health-post notices (friaje-style for the sierra) for under-5s and elderly.
  4. Public verification panel against SENAMHI/INAIGEM/ANA stations — builds trust, absent in competitors.
- Design rules from failures: integrate with institutions (municipal GRD, Agencia Agraria, SENAMHI Huaraz) for sustainability; avoid false-alarm fatigue (threshold + confidence); push over pull; Spanish + Quechua audio; feedback loop (SMS reply "1 = helada ocurrió").
- Hard limits to state honestly: no precipitation (no rainfall/snow/GLOF alerts; fire index needs external precip), 48-h horizon (tactical only), and downscaling skill must be shown against stations before claiming accuracy.

### Gaps
- Discontinued products and the reasons (beyond project end) were not systematically documented; specific discontinuation evidence (e.g., Esoko or other services) not retrieved.
- Cost per user for Peruvian channels (SMS bulk price, WhatsApp Business API) not researched.
- No user research from Áncash on preferred channels was found.
