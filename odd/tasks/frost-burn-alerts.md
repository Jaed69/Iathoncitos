# Frost and burn-window alerts (product, deliverable C)

Objective: build the hackathon product on the final Kaggle model — village-level frost alerts by altitude band plus an hourly "burn window" — fed by Open-Meteo GFS, with a static web map, shareable messages and a public verification panel.
Branch: `feat/frost-burn-alerts` (from `feat/kaggle-model-improvement`) · Delivery: ask-on-risk · Runner: `.venv/bin/python -m pytest tests/`.

## Specs

- S1. Product choice approved by the user: "SI dale con eso", answering the proposal "¿Vamos con helada + ventana de quema como producto, o con tu equipo tienen otro usuario en mente?". Primary user: rural highland families and farmers of the Cordillera Blanca / Callejón de Huaylas and Conchucos (Áncash); secondary: municipal risk offices, health posts, mountain agencies.
- S2. Original goal: "evalua aplciacion dodne podria tener gran impacto, y avarque la mayor cantidad, de perosnas, como veneficioar a mas personas, considrrdacion modelos o consectos ya exsiten, y mejroadodnoelso, con actividade en inmovacion, como la gamificacion o cosas conceptos de ese estilo, apra la uitlidas". Source of design: `reports/Producto de impacto Cordillera Blanca.md`.
- S3. Frost module: per village, hourly T2m at 3 km by altitude band around the village; tiers <= 2 °C (vigilancia), <= 0 °C (helada), <= -2 °C (daño a papa), <= -5 °C (severa); start hour and duration; probability from validation error; action line.
- S4. Burn-window module: hourly danger that an agricultural burn escapes, from Fosberg FFWI (T, RH, wind) with Hot-Dry-Windy and minimum RH as context; framed as decision support that discourages burning in high-danger hours; no precipitation claim.
- S5. End to end with the SAME Kaggle model (`models/`, `downscaling.ensemble`) fed by Open-Meteo GFS (`app/gfs_forecast.py`), live and in replay mode for past dates (dry-season demo), as required by the bases.
- S6. Engagement mechanisms with evidence (report section "Promotores y verificación"): impact-based "what to do" messages with a confidence word, shareable WhatsApp text for community promoters, public verification of the model (hit rate) instead of points/leaderboards; no LLM-generated forecasts.
- S7. Deliverables: rewritten `README.md` for the product and filled `REPORTE_PRODUCTO.md` (6 questions); reproducible, no API keys in the repo.
- Assumption: village list = district capitals and towns inside the 70x35 domain with approximate coordinates; altitude bands use the model's own 3-km pixels (DEM) within a radius of the village.
- Assumption: burn-danger thresholds on FFWI (<15 low, 15-30 moderate, 30-50 high, >=50 very high; NOAA SPC treats >=50 as significant) are a documented design choice, not an official SENAMHI/SERFOR scale.

## Tasks

- [x] T1 (S3,S4) inline — `app/indices.py`: dew point, frost tiers, wind chill, FFWI, HDW, burn-danger class; tests first (RED: import error; GREEN 8/8).
- [x] T2 (S1,S3,S5) inline — `app/places.py`, `app/forecast.py`: live/replay GFS -> ensemble -> per-pixel and per-village products. Replay 9-11 Jul 2024 and live run checked; `tests/test_product.py` written after the code (no RED).
- [x] T3 (S3,S4,S6) inline — `app/alerts.py`: Spanish message templates with action line, confidence word and WhatsApp share text; tests first (RED: import error; GREEN).
- [x] T4 (S6) inline — `app/verify.py`: frost detection skill of the model vs GFS interpolation on the jun2 validation fold (WRF truth) and night-time T error by hour -> `docs/data/verification.json`. Calibrated warning rules (L4).
- [x] T5 (S1,S5,S6) inline — `app/build.py` + static site in `docs/` (Leaflet map, time selector, village cards, share button, replay scenarios, verification tab). Checked in Chrome on localhost: map, card, WhatsApp link, verification tab, no console errors.
- [x] T6 (S5) inline — `.github/workflows/forecast.yml`: every 6 h builds `docs/data/live.json` and deploys `docs/` to GitHub Pages (no data commits). Risk: item 5 (CI/delivery). Not run: needs push + Pages source "GitHub Actions" (user decision).
- [x] T7 (S7) inline — README rewritten for the product; REPORTE_PRODUCTO.md answers the 6 questions with measured numbers (CPU inference 4.0 s / 28 h, 8 U-Nets x 1.49 M params). Team names, video link and Pages URL activation pending (team).

Route evidence: one coherent product with a shared JSON contract between pipeline and site; units are sequential (site depends on the pipeline schema), so no parallel-writer reason. All inline.
Forecast: ~1,200 authored lines.

## Log

- L1 (2026-11-29) user: "SI dale con eso"
- L2 (2026-11-29) domain check: WRF grid lat -10.26..-8.40, lon -78.03..-77.10 — covers the Callejón de Huaylas and the Conchucos side (Huari, Chavín, Pomabamba, Piscobamba, Sihuas, Chiquián), closing that gap of the report. `get_gfs_forecast(start_date, end_date)` reads Open-Meteo's historical-forecast archive, so replay mode stays inside the product rule.
- L3 (2026-11-29) verification (jun2 fold, WRF truth, night pixel-hours < 4500 m): night T RMSE model 0.86 °C vs GFS interp 3.55 / GFS+lapse 3.84. Frost (<= 0 °C) CSI model 0.285 (POD 0.32, FAR 0.26) vs GFS 0.06 / GFS+lapse 0.08 (FAR 0.92). Burn high+ CSI model 0.39; GFS never reaches high. Model bias on frost hours +1.06 °C (smooths extremes).
- L4 (2026-11-29) decision: calibrated warning rules on the same validation fold (not test): frost warns at forecast <= +0.5 °C (CSI 0.39, POD 0.57, FAR 0.45; GFS+lapse same POD with FAR 0.92); FFWI levels x0.9 (high from 27: CSI 0.44, POD 0.59, FAR 0.36). Implemented in `indices.ALERT_OFFSET_T`, `BURN_ALERT_LEVELS`; shown in the verification tab.
- L5 (2026-11-29) replay scenarios from the 2026 dry season (Open-Meteo GFS archive 15 Jun-15 Sep 2026 -> model): strongest frost night 10 Aug (13.5 % of farm pixels warned, min -2.7 °C); 28-29 Jun combines frost and high burn danger; 2 Sep has the largest high-burn area (61 %). Built as `docs/data/replay-*.json`; live forecast `docs/data/live.json` (52 h).
- L6 (2026-11-29) closure: commits eb71957, 2b62b34, 834738d, 5cf357d, 22eb9c8, 2a54bf5 on `feat/frost-burn-alerts` (6 commits, ~1,430 authored lines excluding data/research; nothing pushed). Tests 30 passed. Native review: `gentle-ai review assess --base-ref 4c4c5d4 --committed-only --escalate-item 5` -> risk high, review_due true; STATUS stopped at collect `intended_untracked_selection_required` (untracked `.atl/`), the selection JSON was rejected as not exact -> review not started. Pending (team): push + Pages source "GitHub Actions", team names, video, Quechua audios, Kaggle final selection.
