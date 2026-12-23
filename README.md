# 🐾 KibbleType — Type a bowl. Feed a wait.

**MVP** for the Kaggle **PetFinder.my — AI Fur Good ($50,000)** entry (concept A from [`strategy.md`](strategy.md)).
A static, zero-server-cost web app: a cat types with you for 30 seconds; a browser-side ML liveness model (M2) verifies the rhythm is human; verified kibble is routed by the long-stay risk model (**M1 — trained on the real Kaggle PetFinder.my `train.csv`, 14,993 rows**) to the real shelter listings who wait longest, and you get a shareable **Care Receipt**.

**Live demo:** https://gaedongmae.github.io/kibbletype/ · **Repository:** https://github.com/gaedongmae/kibbletype

## Try it (no build step, no dependencies)

```bash
cd web
python3 -m http.server 8000     # then open http://127.0.0.1:8000/
```

- The same `web/` folder is served at the live demo URL above (GitHub Pages, `gh-pages` branch). All asset fetches use relative paths (`css/app.css`, `js/app.js`, `models/*.json`, `data/*.json`), so it works under the `/kibbletype/` sub-path.

- **M1 real-data refresh (2 lines, after retraining):** `python3 notebooks/m1_adoption_risk_pipeline.py --train data/train.csv --out models/risk_model.json --metrics-out docs/m1_metrics.json && python3 notebooks/sync_m1_to_web.py && python3 notebooks/build_real_profiles.py` — trains on the real 14,993-row `train.csv`, validates + copies `models/risk_model.json` → `web/models/risk_model.json`, and refreshes the 8 real profiles in `web/data/pets_real.json`.

- Screen 1 **Arena**: 30 s typing sprint, cat moods/skins (skin strip moves below the sprint card on phones so the cat + target sentence share the screen with the keyboard up), WPM/accuracy/kibble, **Bot simulator** (mechanical / jitter / paste) to watch M2 block automation in real time.
- Screen 2 **Liveness Report & Care Receipt**: in-browser M2 verdict, trust score, "Why this verdict?" feature contributions, shareable Care Receipt (copy text / download PNG) — the pet line is a real PetFinder.my profile scored by M1; amounts are simulated.
- Screen 3 **Allocation Board & Sponsors**: M1 water-filling board on **8 real `train.csv` listings** scored in the browser by `web/models/risk_model.json` (real OOF metrics shown on the board), simulated sponsor dashboard with a live daily-cap slider, **Type-a-thon friend-pledge card** (simulated, 1-click invite preview/copy), and the unit-economics table (cost **$0–0.83 / 1,000 MAU·month** vs funds **RM 229–2,195 ≈ $55–526**).

## What is in this folder

| Path | Contents |
|---|---|
| `web/` | Static MVP app (`index.html`, `css/app.css`, `js/{app,cat,liveness,m1_risk}.js`, `models/m2_bot_model.json` 5.4 KB, `models/risk_model.json` 29.4 KB, `data/pets_real.json`, `data/pets_simulated.json` fallback) |
| `models/` | `m2_bot_model.json` (browser-ready weights + metrics + threshold), `risk_model.json` (**trained on real train.csv**), `risk_model_demo.json` (M1 self-test only) |
| `notebooks/` | `m2_typing_liveness.py` (train + export + metrics/plot), `m1_adoption_risk_pipeline.py` (real-data pipeline, sklearn/LightGBM + numpy fallback, `--self-test`), `sync_m1_to_web.py` (validate + copy M1 export → `web/models/`), `build_real_profiles.py` (pick + score 8 real rows → `web/data/pets_real.json`), `verify_web_mvp.py` (Playwright E2E, 10 checks), `verify_mobile_ux.py` (390 px mobile + keyboard-open layout checks), `verify_m1_web.py` (M1 browser↔Python parity + honesty badges) |
| `data/` | `train.csv` (real Kaggle PetFinder.my train.csv, 14,993 rows — **not committed**, see `.gitignore`), `pets_real.json`, `pets_simulated.json`, `synthetic/` (M1 synthetic schema CSV + M2 JS↔Python parity samples) |
| `docs/` | `ARCHITECTURE.md`, `M2_MODEL_CARD.md`, `M1_PIPELINE.md`, metrics JSONs (`m1_metrics.json`, `m2_metrics.json`, `m1_selftest_metrics.json`), verification JSONs (`web_verification.json`, `mobile_ux_verification.json`, `m1_web_verification.json`), M2 score plot |
| `strategy.md` | Pre-existing full competition strategy & rubric analysis |

## Verified so far (2026-12-23)

- **M1 (REAL data — PetFinder.my Adoption Prediction `train.csv`, 14,993 rows, 5,595 rescuers):** 5-fold **RescuerID-grouped** CV (overlap 0; numpy grouped-stratified split; sklearn/LightGBM not installed locally → compact L2 logistic discrete-time hazard, 65 leakage-safe features). OOF: **AUROC 0.7226**, PR-AUC 0.4883 (base 0.280), Brier 0.1767, ECE 0.0122, **QWK 0.3352**, top-10 % long-stay precision **0.604** vs 0.255 prior; baselines: survival prior 0.4781, species+age logistic 0.6408. Fairness audit (dog/cat selection-rate ratio 1.479, recall gap +9.7 pp, calibration-gap diff 0.005) and top features in `docs/M1_PIPELINE.md`. Export **29.4 KB** → `web/models/risk_model.json`; JS↔Python parity max risk diff **2.2e-16**.
- **M2 (SYNTHETIC data only):** 5-fold GroupKFold by typist / bot config → AUROC **0.9991**, PR-AUC 0.9982, **TPR 0.977 @ FPR ≤ 1 %** (threshold 0.4874), per-family recall 1.00 / 1.00 / 1.00 / 0.993 / 0.893; rule baseline AUROC 0.971. Export **5,525 bytes** (< 50 KB). JS↔Python parity max feature diff 2.5e-14.
- **Browser E2E (Playwright, headless Chromium):** **10/10 checks pass** — zero console/page errors, zero external requests, real human-like typed sprint → **Human Verified**, receipt 0.85 day of Daisy's (real profile) meals, PNG download; all 3 bot profiles → **Suspicious, 0 kibble**; board + sponsor slider render; mobile 390 px layout OK.
- **Mobile UX (Playwright, 390 px):** 8/8 checks — placeholder "Tap Start, then type here" fits and input is 16 px (no iOS zoom); stage → sprint → skins order with no horizontal overflow; with an on-screen keyboard (viewport 390×500 / 390×460) the cat SVG and target sentence are both inside the viewport; tap Start focuses the input; Board tab + Type-a-thon pledge card OK.
- **M1 in the web app (Playwright):** 6/6 — real model + 8 real profiles loaded, browser scoring parity 2.2e-16, board ranked by browser-computed risk with real OOF metrics, real vs simulated badges correct.
- Screenshots are generated locally by the verification scripts (under `downloads/`, not committed) — e.g. `kibbletype_mvp_1_arena.png` … `_5_mobile_arena.png`.

## Honest limitations

- **Real:** M1 model (trained on PetFinder.my Adoption Prediction `train.csv`, 14,993 real rows, 2019) and the 8 board/receipt profiles (real listings; observed AdoptionSpeed is displayed as outcome). Breed/State label CSVs were not downloaded, so breeds/states appear as dataset codes. 2019 → 2026/2027 distribution shift means recalibration is expected before live use. Local run used the numpy logistic fallback (no sklearn/LightGBM installed); LightGBM path is in the code for the Kaggle runtime.
- **Simulated:** sponsor pool, payments, pledges, funding state and receipts (no real donation); the sponsor brand and Type-a-thon friends are fictional. Funding state on the board is demo (all 0 funded).
- **M2** is trained on **synthetic** humans and synthetic bots; it validates the pipeline, not real-world accuracy. Retrain on consented play-test logs before submission.
- Not done in this pass (by design): Kaggle Writeup submission, YouTube upload, any PetFinder.my production request — **0 external calls made** at runtime (the app is fully static and loads only its own files).

## Deployment

- `web/` is the deployable artifact. The `gh-pages` branch carries the same `web/` files at its root, and GitHub Pages serves them at https://gaedongmae.github.io/kibbletype/.
- `data/train.csv` (the raw Kaggle PetFinder.my dataset) is **not** included in this repository; only the derived model weights and 8 real profile rows scored for the demo are committed. To retrain M1, download `train.csv` yourself from the Kaggle competition page and place it at `data/train.csv`.

## License

- Code and documentation: [MIT](LICENSE).
- Data note: PetFinder.my Adoption Prediction dataset is provided by PetFinder.my through Kaggle and is subject to the competition's rules; the raw `train.csv` is not redistributed here. Breed/State codes refer to that dataset's label files.
