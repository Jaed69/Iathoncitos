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
- L3 (2026-11-29): T0/T1 done, commit 2b0fd97. Reproduced with repo code: ridge5 0.347 and ridge5+ols00 0.364 on fold jun2 (diagnosis said 0.347/0.364). Folds (may, jun1, jun2), scored hours: ridge5+ols00 mean 0.344. Kaggle: linear base 0.47095 (sub 59091133).
- L4 (2026-11-29): T2 negative result. Lead-time kernel, 9-frame/day windows, per-variable lambda, RBF-on-PCs kernel, slow running-mean features: all within +-0.003 of the pooled ridge or worse (e04, e06, e07). Recency weights tau=40 d: +0.006. Linear family is at its ceiling.
- L5 (2026-11-29): T3 finding. A U-Net on the ridge residual over-fits from epoch 1 (0.318 < base 0.344, e03/e05). A stand-alone U-Net (corrects the climatology, hour 00 from OLS) is 0.318 single seed, 0.335 with 4 seeds, and 0.362 blended 50/50 with the ridge (e08-e10): errors are complementary, seed variance is large. Kaggle: 4-seed net 0.47958, blend ridge+net 0.49619 (rank ~21/43). On the leaderboard the net beats the ridge, the opposite of the local folds, so the folds under-rate the net.
- L6 (2026-11-29): diagnosis (e06/e07). Ridge residuals repeat at the same hour of the next day (corr 0.25-0.46) and the most recent half of the data beats all of it: seasonal drift, not capacity, is the main limit. Wind at night (03-12 UTC) has ratio 0.8-0.9, close to unpredictable from the 4 surface fields; 1 % of pixels hold 11-17 % of the U error.
- L7 (2026-11-29): `gentle-ai review assess` on 27d0506..2b0fd97 returned "unassessable" (untracked work-in-progress files); no review started, to be re-run on a clean tree.
- L8 (2026-11-29): official Evaluation page read. Fixed denominators: score = 1 - (RMSE_RH/25.360 + RMSE_T/2.0652 + RMSE_U/2.6776 + RMSE_V/2.0876)/4. Public leaderboard = ~30 % of the test DAYS (~10 days), private = ~70 %; the page says 5 submissions/day (the CLI counter showed 10). Consequence: public differences of ~0.02 are inside the noise of a 10-day sample (our 14-day folds have sd ~0.02), so selection must rely on the local folds, not on the public score.
- L9 (2026-11-29): three diagnostic submissions (blend with RH, T or U replaced by the climatology) scored 0.36321 / 0.35645 / 0.42755. They do not isolate per-variable ratios because the public subset has its own climatology RMSE; no more probes of this kind.
- L10 (2026-11-29): negative results. Recent-residual bias correction hurts in every setting (-0.002 to -0.08). Net variants within noise: mixup, recency weights, scored-hour weight, per-pixel output scale. Small positives (2-seed, June folds): per-pixel OLS local base +0.010, 9-frame window +0.005, slope features +0.002. A 14-net ensemble + ridge saturates at 0.414 (ridge + 4 nets: 0.411).
