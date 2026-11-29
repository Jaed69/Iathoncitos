# Kaggle model improvement

Objective: raise the Kaggle score of team Iathoncitos (baseline 0.42782, rank 42/43; leader 0.52543 on 2026-11-29) within the rules.
Branch: `feat/kaggle-model-improvement` · Delivery: ask-on-risk · Runner: `.venv/bin/python -m pytest tests/` and `.venv/bin/python -m train.experiments.<name>`.

## Specs

- S1. Verify previous work: "revisa todo lo que se hizo compruebalo". Reproduce the diagnosis numbers (CNN 0.338, ridge 0.355 / 0.364 scored hours) with repository code.
- S2. Follow the plan in `reports/Downscaling climático Andes hackathon.md` step by step: "dale con lso paso sigueitnes". Steps 0-8 of its "Plan de mejora priorizado".
- S3. Stay inside the rules: "mientra se manetega dentor de los margenes, de lo permitidos". Train/predict only with official Kaggle data; nothing fitted on test X; no pretrained weather models; only the official DEM.
- S4. Goal: "actualemnte el lider tien un 0.52, nosostros etenr que harrazar".
- S5. Deliverable constraints (bases/README): final `train/submission_notebook.ipynb` reproducible (seeds, relative paths, saved outputs, runs on Kaggle/Colab), weights in `models/`, the product loads the same weights and the same model runs on Open-Meteo GFS.
- Assumption: a local gain counts only if it is >= 0.015 or repeats across folds (validation noise sd ~0.02).

## Tasks

- [ ] T0 (S1,S2) inline — validation infra: `downscaling/` package (data, metric on scored hours, temporal folds) + tests.
- [ ] T1 (S1,S2) inline — ridge 5-frame + hour-00 per-pixel OLS; Kaggle submission to calibrate local vs LB.
- [ ] T2 (S2) inline — lead-aware linear model.
- [ ] T3 (S2) inline — small U-Net on top of the linear base, metric-matched loss.
- [ ] T4 (S2) inline — terrain/physics features.
- [ ] T5 (S2) inline — drift robustness.
- [ ] T6 (S2) inline — regularization, EMA.
- [ ] T7 (S2) inline — ensemble.
- [ ] T8 (S2,S5) inline — retrain on all data, final notebook, weights, two final submissions.

Route evidence: all tasks inline; they are sequential (each builds on the previous result), so no parallel-writer reason exists.

## Log

- L1 (2026-11-29, user): "revisa todo lo que se hizo compruebalo, y dale con lso paso sigueitnes"
- L2 (2026-11-29): verified — Kaggle submission 59090148 scored 0.42782 (rank 42/43). `sample_submission.csv` equals the hourly climatology of ALL train (max abs diff 0.005 = rounding), so the leaderboard denominator is RMSE(all-train hourly climatology, test truth). Top 10 teams are within 0.507-0.525.
