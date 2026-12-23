# KibbleType MVP — Architecture, screens & rules

## 1. Product in one paragraph

**KibbleType — "Type a bowl. Feed a wait."** A static web app where a cute cat types with you in a 30-second sprint. A browser-side ML model (**M2**, `models/m2_bot_model.json`, 5.4 KB) checks that the keystroke rhythm is human; only a **Human-Verified** sprint earns kibble. Kibble is routed by a long-stay-risk model (**M1**, `models/risk_model.json`, 29.4 KB — trained on the real PetFinder.my `train.csv`, 14,993 rows) to the real shelter listings who wait longest and get a shareable **Care Receipt**. Sponsors fund a daily pool (RM 0.20 per verified sprint, cap RM 30/day), friends pledge per verified sprint, and a cosmetic "Kibble Club" (simulated checkout) adds a third payment rail. Everything runs on static hosting with client-side inference: **$0 server / $0 API / $0 per session**.

## 2. Screens

| # | Tab | What it shows |
|---|---|---|
| 1 | **Arena** | Inline SVG typing cat (10 free skins + 4 Kibble Club cosmetic previews; palettes/names adapted from the earlier Bongo Cat v27 "냥톡" 10-skin asset). Cat paws strike keys on every keystroke, mood changes with WPM (Idle → Focused → Happy → Turbo) and face swaps (v27 `faceIdle/faceFocus` idea). 30-second sprint: live timer, WPM, accuracy, kibble estimate, keys, progress bar, rotating target sentences. **Bot simulator** (DEMO): mechanical 130 ms / jitter 70±10 ms / paste burst. Privacy note. On phones (≤600 px) the stage is slimmed (SVG 136 px, 84 px while the keyboard is open) and the skin strip moves below the sprint card so cat + target sentence stay on screen together. |
| 2 | **Liveness Report & Care Receipt** | After every sprint: M2 verdict badge (`HUMAN VERIFIED ✓` / `SUSPICIOUS — NOT COUNTED` / `INSUFFICIENT DATA`), trust score (= 1 − p(bot)), p(bot) vs threshold, meter, stats, and **"Why this verdict?"** — top 6 feature contributions (red = pushes toward bot, teal = toward human) with human-readable values. If verified: shareable **Care Receipt** card ("0.85 day of Daisy's meals"), kibble → bowl-days, sponsor release & cap, M1 routing note, receipt ID, **Copy share text** + **Download receipt PNG** (canvas-drawn). The pet line is a **real PetFinder.my train.csv listing** scored by M1 in the browser; **amounts are simulated**. |
| 3 | **Allocation Board & Sponsors** | 8 **real PetFinder.my `train.csv` listings** (4 dogs + 4 cats, distinct rescuers) ranked by M1 risk `P(100d+)` scored in-browser from `web/models/risk_model.json` — risk bar, expected wait, care budget, funding progress, **today's water-filled allocation** (per-pet cap 25 %, per-rescuer cap 40 %), real OOF metrics line (AUROC 0.7226 · PR-AUC 0.4883 · Brier 0.1767 · top-10 % precision 0.604). Simulated sponsor dashboard for fictional brand *VetNest Malaysia*: daily-cap slider (RM 10–60, recalculates live), verified sprints, bot attempts blocked, kibble distributed, pool released/remaining, hosting+inference cost $0, bar chart of allocation by pet, abuse-defence list. **Type-a-thon friend-pledge card** (simulated, 1-click invite preview/copy). Unit-economics tables: cost **$0–0.83 / 1,000 MAU·month** vs funds **RM 229 / 897 / 2,195 (≈ $55 / 215 / 526)** — base cost ratio **< 0.4 %**, 99 %+ to animals, LLM API $0. |

## 3. Keystroke / ML data flow (privacy)

```
keydown  ──► classifyKey(e) → 'char' | 'space' | 'backspace' | 'enter' | 'other' | null (modifiers)
              │
              ├─ events.push({ t: performance.now() − startPerf, k })   ← ONLY timing + class (no key text)
              ├─ cat.press(keyIndex)                                    ← transient animation only
              └─ input.value  ──► compared with target in memory, cleared on reset (never stored)
paste    ──► prevented, pastes += 1 (hard rule + feature)
blur     ──► blurs += 1 (feature)

finish   ──► liveness.extractFeatures(events, pastes, blurs)  (20 features)
         ──► liveness.scoreSession(model, …) → p_bot, verdict, contributions
         ──► localStorage: aggregate session summary only (wpm, acc, p_bot, verdict, kibble, petId, receiptId)
```

- The UI's privacy claim is checked by `notebooks/verify_web_mvp.py`: events contain only `{t, k}`; the page issues **zero external requests** (all local static files only).
- No cookies, no analytics, no server, no API keys.

### M1 routing flow (real model, in-browser)

```
pets_real.json  ──► raw train.csv fields per profile (Type, Age, Breed1…, desc_chars/desc_words)  [8 real listings]
web/models/risk_model.json  ──► 4 logistic hazard models (65 features, z-scored) + class thresholds
web/js/m1_risk.js  extractRiskFeatures() ─► scoreRisk()  ──► h_t (4 intervals)
                         │
                         ├─ risk_100d = Π(1 − h_t)  = P(long stay ≥ 100d)   ← board order + water-filling
                         ├─ expected_wait_days = Σ S(t−1)·width_t + S(90)·min(180, 1/max(h₃, 0.02))
                         └─ care_budget_rm = expected_wait_days × RM 4/day (assumption)
```

- Parity with the Python pipeline is checked by `notebooks/verify_m1_web.py` (max |risk diff| 2.2e-16).
- The 8 real profiles are picked by `notebooks/build_real_profiles.py` from the 14,993-row `train.csv` (4 dogs + 4 cats, distinct rescuers, risk spectrum 0.30–0.94).
- **Simulated** remains: sponsor pool, payments, pledges, funding state, receipts, M2 synthetic-trained liveness.

## 4. Kibble, money and allocation (MVP rules — assumptions labelled)

| Rule | Value |
|---|---|
| Sprint length | 30 s, target sentence completes early → finish |
| Verified sprint kibble | 10 base (accuracy ≥ 85 %, else scaled) + up to 8 bonus for WPM (15→60) × accuracy (80→99 %) → **max 18 kibble** |
| Bowl-day | **20 kibble = 1 day of meals ≈ RM 4 food (assumption)** |
| Sponsor release | **RM 0.20 per verified sprint**, hard cap **RM 30/day** (slider 10–60 in dashboard demo) |
| Daily user cap | 10 verified sprints / device / day (displayed in abuse-defence list; UI ticker shows today's count) |
| Allocation | Water-filling in M1 risk order; per-pet daily cap 25 % of pot; per-rescuer daily cap 40 %; unmet remainder carries over |
| Demo funding state | 8 real `train.csv` profiles start at 0 funded bowls → today's pot flows to the risk-ranked top pets (top 4 at RM 7.50 cap each) |
| Payment rails (simulated) | Sponsor pool (CSR), type-a-thon pledges RM 5–20, Kibble Club RM 9.90/mo cosmetic, direct bowl top-up RM 5–20 — all **test-mode/simulated**, fictional brand names only |

Unit-economics tables on screen 3 mirror `strategy.md` §4.1 (FX 1 USD = RM 4.1745; FreeRice precedent; sponsor treated as CSR sponsorship, not CPM).

## 5. File map

```
work/petfinder_ai_fur_good/
├── README.md                      quickstart + status
├── strategy.md                    (pre-existing) full competition strategy
├── data/
│   ├── train.csv                  REAL PetFinder.my Adoption Prediction train.csv (14,993 rows; gitignored)
│   ├── pets_real.json             8 real train.csv listings + raw fields + python_check scores (copied to web/data/)
│   ├── pets_simulated.json        8 Simulated profiles (fallback only)
│   └── synthetic/
│       ├── m2_parity_samples.json 5 sessions (events + Python features + Python p_bot) for JS parity
│       └── m1_synthetic_train_demo.csv  Kaggle-schema synthetic CSV for M1 self-test
├── notebooks/
│   ├── m2_typing_liveness.py      synthetic human + 5 bot families → features → GroupKFold logistic → JSON + metrics + plot
│   ├── m1_adoption_risk_pipeline.py  real train.csv pipeline (+ --self-test with synthetic CSV)
│   ├── sync_m1_to_web.py          validate + copy models/risk_model.json → web/models/risk_model.json
│   ├── build_real_profiles.py     pick 8 real rows + score → web/data/pets_real.json
│   ├── verify_web_mvp.py          Playwright E2E (10 checks): parity, real human sprint, bot sims, board, PNG, screenshots
│   ├── verify_mobile_ux.py        Playwright 390 px mobile + keyboard-open (390×500) layout + pledge card checks
│   └── verify_m1_web.py           M1 browser ↔ Python parity + real/simulated badge checks
├── models/
│   ├── m2_bot_model.json          5,525 B — browser-ready M2 weights + metrics + threshold (copied to web/models/)
│   ├── risk_model.json            30,055 B — M1 trained on the real train.csv (copied to web/models/)
│   └── risk_model_demo.json       M1 self-test export (synthetic plumbing check only)
├── web/                           static app (no build). Serve this folder.
│   ├── index.html                 all three screens
│   ├── css/app.css
│   ├── js/app.js                  state, sprint engine, receipt, board, sponsor, pledge, share/PNG
│   ├── js/cat.js                  SVG typing cat, 14 skins (10 free + 4 premium preview)
│   ├── js/liveness.js             M2 feature extraction (JS mirror), scoring, bot demo streams
│   ├── js/m1_risk.js              M1 browser scoring (65 features + 4 hazard logistic chain)
│   ├── models/m2_bot_model.json · models/risk_model.json
│   └── data/pets_real.json · data/pets_simulated.json
└── docs/
    ├── M1_PIPELINE.md · M2_MODEL_CARD.md · ARCHITECTURE.md (root README.md = quickstart)
    ├── m1_metrics.json · m2_metrics.json · m1_selftest_metrics.json · web_verification.json
    ├── mobile_ux_verification.json · m1_web_verification.json
    └── m2_score_distribution.png
```

## 6. Run locally

```bash
cd work/petfinder_ai_fur_good/web
python3 -m http.server 8000
# open http://127.0.0.1:8000/
```

(ES modules and `fetch` need http://, not file://.)

Re-run everything:

```bash
python3 notebooks/m2_typing_liveness.py           # retrain/export M2 + metrics + plot
python3 notebooks/m1_adoption_risk_pipeline.py --train data/train.csv --out models/risk_model.json --metrics-out docs/m1_metrics.json
python3 notebooks/sync_m1_to_web.py                # validate + copy M1 export to web/models/
python3 notebooks/build_real_profiles.py           # 8 real profiles -> web/data/pets_real.json
python3 notebooks/verify_web_mvp.py                # Playwright E2E (10 checks) + screenshots to /workspace/downloads
python3 notebooks/verify_mobile_ux.py              # 390 px mobile + keyboard-open layout checks
python3 notebooks/verify_m1_web.py                 # M1 browser↔Python parity + real/simulated badges
```

## 7. Design decisions recorded

1. **Logistic regression for M2** — 20 tabular features, 5.4 KB JSON, fully auditable in the UI (contribution bars) and trivially portable to JS. Tree/GBM can be swapped in later via the same JSON schema if real data needs it.
2. **Threshold at the FPR ≤ 1 % OOF point (0.487)** — safety-first: an honest typist who is flagged can simply retry; a bot passing would drain the sponsor pool.
3. **Target sentences in English** — avoids Korean IME composition distorting keydown timing; the UI copy is English for the international judging panel (한국어 UI is a later P1 toggle).
4. **Paste = hard rule** — even with < 10 keys it is `suspicious`, not `insufficient`, so a paste burst is visibly blocked.
5. **Simulated funding state** — Rock & Kopi pre-funded so the water-filling and "receipt → Mochi" narrative is visible on first run without fake live data.
6. **Screenshots kept in `/workspace/downloads/`** (`kibbletype_mvp_1_arena.png … 5_mobile_arena.png`) for the user to view directly.
7. **Real M1 + honest scope badges** — M1 is trained on the real 14,993-row PetFinder.my `train.csv` and scored in-browser (29.4 KB logistic hazard export). Profiles on the board are 8 real listings; sponsor pool, payments, pledges, funding state and receipts stay labelled **Simulated** (header pill, board pill, receipt pill "SIMULATED AMOUNTS", footer).
8. **Mobile keyboard-friendly stage** (≤600 px): stage padding/SVG slimmer (136 px → 84 px at ≤560 px viewport height or `body.kbd-open` via `visualViewport`), tab labels short (`Receipt`, `Board & Sponsors`), skins moved below the sprint card, 16 px input (no iOS zoom), concise placeholder "Tap Start, then type here".
