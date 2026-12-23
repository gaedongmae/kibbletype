# M1 — Long-stay risk & care-budget model (trained on real PetFinder.my train.csv)

File: `notebooks/m1_adoption_risk_pipeline.py` · Export: `models/risk_model.json` (30,055 B) → synced to `web/models/risk_model.json` · Browser scorer: `web/js/m1_risk.js`

Status: **trained and validated on the real Kaggle PetFinder.my Adoption Prediction `train.csv`** — 14,993 rows, 24 columns, 5,595 rescuers (`data/train.csv`). The web app loads the export and scores 8 real listings in the browser.

## Reproduce

```bash
python3 notebooks/m1_adoption_risk_pipeline.py --train data/train.csv --out models/risk_model.json --metrics-out docs/m1_metrics.json
python3 notebooks/sync_m1_to_web.py        # validate + copy to web/models/risk_model.json
python3 notebooks/build_real_profiles.py   # pick 8 real rows + score -> web/data/pets_real.json
python3 notebooks/verify_m1_web.py         # browser parity + honesty badges (Playwright)
```

Environment note: this laptop has numpy / scipy / pandas only (**no scikit-learn, no LightGBM**), so the run used:

- **5-fold grouped-stratified split by `RescuerID`** (numpy implementation; a rescuer never appears in both train and validation — verified overlap = 0). The sklearn `StratifiedGroupKFold` branch is in the code and used automatically on Kaggle.
- **numpy L2 logistic discrete-time hazard** (65 features, 4 intervals: 0–1d, 1–7d, 7–30d, 30–90d). The LightGBM branch is present for the Kaggle runtime; the compact logistic export is what keeps browser scoring possible at **$0 server cost** (29.4 KB JSON).

## Results — 5-fold RescuerID-grouped OOF (REAL data, 2019)

- Dataset: **14,993 rows · 5,595 rescuers · long-stay (AdoptionSpeed = 4) rate 28.0 %** (distribution 0: 2.7 %, 1: 20.6 %, 2: 26.9 %, 3: 21.7 %, 4: 28.0 %).
- Folds: 2,844 / 3,005 / 3,842 / 2,626 / 2,676 rows; long-stay rate 29.8 / 28.6 / 25.1 / 29.0 / 28.6 %; **rescuer overlap 0**.
- Features: **65** (22 numeric + 43 top-K one-hot categoricals for State, Breed1, Gender, MaturitySize, FurLength). Leakage-safe: **no PetID, no RescuerID as feature (group key only), no Name/Description text, no AdoptionSpeed**.

| Metric (OOF) | Value | Baseline |
|---|---:|---:|
| AUROC (100d+ long stay) | **0.7226** | survival prior 0.4781 · species+age logistic 0.6408 |
| PR-AUC (base rate 0.280) | **0.4883** | species+age logistic 0.3692 |
| Brier | **0.1767** | prior 0.2018 · species+age 0.1949 |
| ECE (10 bins) | **0.0122** | species+age 0.0301 |
| QWK (5-class AdoptionSpeed) | **0.3352** | — |
| Top-10 % precision (long stay) | **0.604** | survival prior 0.2553 |
| Top-10 % recall (long stay) | 0.2159 | — |
| Expected-days MAE | 41.23 days | — |

Per-fold AUROC 0.7003–0.7503 · PR-AUC 0.4676–0.5449 · Brier 0.1625–0.1862 · QWK 0.3051–0.3599.

Speed-class thresholds on expected days (`30.63 / 45.75 / 54.83 / 62.64`) are quantile-matched on **training-fold** expected days to the training AdoptionSpeed class shares (no validation labels used). With naive fixed day cut-points (1/7/30/90) QWK was 0.030 — the model's expected-days rank carries the signal, so rank-preserving calibration is essential.

### Top features (average marginal effect on P(100d+) when feature ↑ 1 SD)

| # | Feature | Δ risk P(100d+) | Direction |
|---|---|---:|---|
| 1 | `age_log` (age) | **+12.87 pp** | older → longer stay |
| 2 | `type_cat` (cat vs dog) | **+10.63 pp** | cat → longer stay |
| 3 | `Breed1=307` (mixed/unknown short label code) | **+9.71 pp** | breed code 307 → longer stay |
| 4 | `log_photo` (photo count) | **−7.44 pp** | more photos → shorter stay |
| 5 | `quantity` (litter size) | **+4.91 pp** | larger litter → longer stay |
| 6 | `Breed1=266` | **−3.85 pp** | shorter stay |
| 7 | `photo_amt` | **+3.85 pp** | (collinear with `log_photo`) |
| 8 | `log_desc_len` (description length) | **−3.73 pp** | longer description → shorter stay |
| 9 | `sterilized_yes` | **+3.28 pp** | (confounded; descriptive only) |
| 10 | `Breed1=other` | **−2.47 pp** | shorter stay |

30–90d hazard interval standardized weights (top): `type_cat −0.77`, `age_log −0.58`, `Breed1=307 −0.54` (lower adoption hazard → longer stay), `log_desc_len +0.39`, `log_photo +0.39`, `log_desc_words −0.31`. Full lists: `docs/m1_metrics.json` → `top_features`. Breed/State **label CSVs were not downloaded**, so breeds/states are shown as dataset codes and the feature notes stay code-level. These are descriptive, not causal.

### Fairness audit (OOF top-10 % flag, threshold 0.5249)

| Slice | n | Long-stay rate | Selection rate @ top-10 % | Long-stay recall @ top-10 % | Pred mean risk | Calibration gap | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| dog | 8,132 | 29.7 % | 11.7 % | 25.7 % | 0.2999 | +0.0031 | 0.7289 |
| cat | 6,861 | 26.0 % | 7.9 % | 16.0 % | 0.2583 | −0.0016 | 0.7136 |
| age 0–3 mo | 7,952 | 18.5 % | 1.3 % | 4.0 % | 0.2107 | +0.0261 | 0.6837 |
| age 4–23 mo | 4,849 | 38.5 % | 11.0 % | 18.0 % | 0.3215 | −0.0638 | 0.6783 |
| age 24 mo+ | 2,192 | 39.3 % | 39.3 % | 59.2 % | 0.4458 | +0.0530 | 0.7165 |
| state 41326 (top count) | 8,714 | 24.7 % | 6.8 % | 15.5 % | 0.2498 | +0.0028 | 0.7187 |
| state 41401 | 3,845 | 31.0 % | 12.7 % | 25.1 % | 0.3072 | −0.0028 | 0.7364 |
| state 41327 | 843 | 35.6 % | 16.8 % | 31.0 % | 0.3664 | +0.0106 | 0.6593 |
| state 41336 | 507 | 26.0 % | 6.1 % | 12.1 % | 0.2585 | −0.0019 | 0.6552 |
| state 41330 | 420 | 33.6 % | 14.3 % | 25.5 % | 0.3451 | +0.0094 | 0.6205 |

Species parity: **selection-rate ratio dog/cat 1.479** · long-stay recall gap **+9.7 pp** (dogs) · calibration-gap difference **0.005** · AUROC gap **0.015**. Calibration is close across species (±0.3 pp) and within ±6.4 pp by age bucket; dogs are flagged more often largely because their observed long-stay rate is higher (29.7 % vs 26.0 %). Allocation is needs-based (risk-ranked), not demographic-parity-based — we report the gaps rather than hide them. Slices are observational, not causal.

## Assumptions

- Daily food cost **RM 4 / bowl-day** (parameterised; `daily_cost_rm` in JSON); 20 kibble = 1 bowl-day.
- Tail beyond 90 days approximated with the 30–90d hazard (capped at 180 days).
- 2019 data → 2026/2027 distribution shift: **recalibration expected before live deployment** (limitation).
- LightGBM path is written but has not been executed locally (lightgbm/sklearn are not installed on this laptop); re-verify the tree export branch on the first Kaggle run. The in-browser scorer currently supports the compact **logistic** export only.

## Web integration (real profiles)

- `web/models/risk_model.json` (30,055 B, byte-identical to `models/risk_model.json`) — validated + copied by `notebooks/sync_m1_to_web.py`.
- `web/js/m1_risk.js` mirrors `build_features()` + `survival_summary()`; **JS ↔ Python parity max |risk diff| 2.2e-16, |expected-wait diff| 2.8e-14, |budget diff| 1.1e-13** (`docs/m1_web_verification.json`).
- `web/data/pets_real.json` = 8 real `train.csv` listings (4 dogs + 4 cats, distinct rescuers, spanning the risk spectrum): Daisy 0.944, Blacky 0.910, Mew 0.792, Angel 0.766, Joey 0.548, Maya 0.548, Tinka 0.300, Troy 0.300. Observed outcomes: the top 4 were all still waiting at 100+ days; the lower half were adopted (31–90d, 1–7d, 1–7d, same day) — a real sanity check on the ranking. Each record keeps the `python_check` values for parity.
- Board labels: **"M1 · real model"**, **"Pet (real train.csv row)"**, OOF metrics line (AUROC 0.7226 · PR-AUC 0.4883 · Brier 0.1767 · ECE 0.0122 · top-10 % precision 0.604 vs 0.280 base · QWK 0.3352). **Simulated** badges remain on the sponsor dashboard, Type-a-thon pledges, funding state, payment rails and receipts.
- Fallback: `web/data/pets_simulated.json` (8 Simulated profiles) + `models/risk_model_demo.json` (self-test) are kept for offline checks and auto-used only if `pets_real.json` is missing.
