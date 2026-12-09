# product-brand
Objective: turn the Alerta Chacra site into a product people would use: mobile first, with a brand (logo, voice, story), an installable web app, and a short animation for the pitch video. Branch `feat/product-brand`; delivery: single PR to main (user approved merge and deploy for the product on 2026-12-08). Tests: `.venv/bin/python -m pytest -q`; the site is checked in headless Chrome at 390 and 1440 px.

## Specs
- S1: "mejora, el producto apra que sea algo que en verdad, se usar, [or eprsoasn" / "que sea faicl en celulare y web".
- S2: "que tenga perosnaslifad, pagina rpemien" / "un prduto de verdad con perosnals logo mara hsitoria asi podet enr el repsoete del producot".
- S3: "hasya qiza usar hypefrmas para tener una animacion para el video pich".
- Constraint (Bases, section d): the core stays the Kaggle model fed with Open-Meteo GFS; the data contract of `docs/data/*.json` does not change.

## Tasks
- [x] T1 (S1, S2) inline — brand (logo, palette, type, voice) and a mobile-first rebuild of `docs/` (my town tonight, map, towns, accuracy, story), installable (manifest, offline copy of the last forecast).
- [x] T2 (S3) delegated Sonnet (parallel unit, disjoint surface `pitch/`) — pitch animation as B-roll, MP4 1920x1080.
- [x] T3 (S2) inline — brand and story in REPORTE_PRODUCTO.md and README; deploy.

## Log
- L1 (2026-12-08, user): "Te doy libertar totla apra mejora, el producto apra que sea algo que en verdad, se usar, [or eprsoasn usa la herrmamaitas skill, y de mas necesrias, para si lograr esto, que sea faicl en celulare y web, que tenga perosnaslifad, pagina rpemien ya sea con skill esitlo, taste o de mas eskilm, para la mejora de front, y de mas, que sea un prduto de verdad con perosnals logo mara hsitoria asi podet enr el repsoete del producot, y hasya qiza usar hypefrmas para tener una animacion para el video pich, o hacer tal cual un priduto real de todo esoto"
- L2 (2026-12-08): the name "Alerta Chacra" is kept (the pitch video may already use it). The design-taste skill was read for its rules (plain copy, real subject on screen, one system, no violet, 44 px targets) but its full gate pipeline targets marketing sites and does not fit a map tool in the 3.5 h left before the deadline; the page is checked by hand in headless Chrome instead.
- L3 (2026-12-08): T2 done by the Sonnet writer with HyperFrames 0.10.25: `pitch/alerta-chacra.mp4`, 1920x1080, 30 fps, 47 s; grid colours are a synthetic field (illustration), the phone card is labelled "ejemplo".
- L4 (2026-12-08): the hourly chart exposed a one-hour drop of about 5 K at 19:00 local (00 UTC): the reference restarts from the GFS at that hour and the model reproduces it, so the town minimum landed at 19:00. `forecast.bridge_restart_hour` replaces each 00 UTC frame by the mean of 23 and 01 UTC in the product only (RED: 2 new tests failed, GREEN: 13 passed in tests/test_product.py + tests/test_alerts.py). Live forecast and the three replays rebuilt with the v7 weights.
- L5 (2026-12-08): T1 checked in headless Chrome at 390 and 1440 px (live and two replays): verdict card above the fold on a phone, WhatsApp share with a per-town link, burn hour strip, 48 h chart, map layers, town list, accuracy stats from verification.json, story, manifest + service worker. Risk: none (static site and product post-processing; the Kaggle model and data contract are unchanged).
- L6 (2026-12-08, user): "COmo ya estos en el producto pdoemos mejroar el mocelos, como dijsimos anetes" → rules section d forbids changing the core model; proposed a rain layer around it; user: "si dale". Added `app/rain.py` (GFS precipitation from Open-Meteo, 24 h sum, bilinear to 3 km) and `indices.rain_damping` (1 up to 0.5 mm, 0 from 5 mm; design choice, not calibrated). RED: collection error on `app.rain`; GREEN: 7 tests in `tests/test_rain.py`, suite 81 passed. Live build: rain flag true, danger lowered in most towns. Report and README accuracy figures aligned with `docs/data/verification.json` (0.85 °C, POD 0.59, FAR 0.44, bias +1.03).
