#!/usr/bin/env python3
"""
KibbleType — M1: Long-stay risk & care-budget pipeline (skeleton that runs as-is).

Purpose
-------
PetFinder.my Adoption Prediction (`adoption-prediction/train.csv`, 14,993 rows,
24 columns) is the data source for M1:

  * Target : AdoptionSpeed (0 same-day, 1 1-7d, 2 8-30d, 3 31-90d, 4 = still
             unadopted after 100 days -> "long stay").
  * Model  : discrete-time survival model. For each interval t (0-1d, 1-7d,
             7-30d, 30-90d) a binary hazard model predicts P(adopted in t | still
             waiting at t). Survival S(90) = P(100d+ long stay), expected wait
             days = sum_t S(t-1)*width_t + tail, care budget = expected days x
             daily food cost (assumption, RM 4/day, parameterised).
  * Model class: LightGBM when installed (Kaggle notebook runtime), otherwise a
             numpy/scipy L2 logistic regression (works on a plain laptop with
             zero extra dependencies) — same person-period framing.
  * Validation: StratifiedGroupKFold by RescuerID (sklearn) or an equivalent
             numpy grouped-stratified split, so the same rescuer never appears
             in both train and validation. Metrics: AUROC, PR-AUC, Brier, ECE,
             QWK, top-10% precision/recall. Baselines: majority / survival prior,
             species+age logistic, full logistic. Error slices by species, age.
  * Export : `models/risk_model.json` with the linear hazard coefficients +
             encoders + scaler (browser-evaluable with no server, like M2),
             and LightGBM tree dump if LightGBM was used.

Status
------
The real `train.csv` (PetFinder.my Adoption Prediction, 14,993 rows, 24 columns,
5,595 rescuers) is in `data/train.csv`, so the real run is:

    python3 notebooks/m1_adoption_risk_pipeline.py \
        --train data/train.csv --out models/risk_model.json --metrics-out docs/m1_metrics.json

That writes the browser-evaluable `models/risk_model.json` (compact logistic
hazard export), `docs/m1_metrics.json` (5-fold RescuerID-grouped OOF metrics,
baselines, error slices, fairness audit, top features) and is mirrored to
`web/models/risk_model.json` with `python3 notebooks/sync_m1_to_web.py`.

`--self-test` still runs the whole pipeline on a synthetic Kaggle-schema CSV
(`models/risk_model_demo.json` + `docs/m1_selftest_metrics.json`) as a plumbing
check only; those numbers are NOT model results.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

try:  # optional accelerators — present on Kaggle, absent on the local laptop
    from sklearn.model_selection import StratifiedGroupKFold  # type: ignore
    HAS_SKLEARN = True
except Exception:  # pragma: no cover
    HAS_SKLEARN = False

try:
    import lightgbm as lgb  # type: ignore
    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

from scipy.optimize import minimize

EPS = 1e-9
N_INTERVALS = 4                      # 0-1d, 1-7d, 7-30d, 30-90d
INTERVAL_WIDTHS = [1.0, 6.0, 23.0, 60.0]
INTERVAL_NAMES = ["0-1d", "1-7d", "7-30d", "30-90d"]
CLASS_MIDPOINTS = [0.5, 4.0, 19.0, 60.0, 130.0]   # for expected-day MAE only
DAILY_COST_RM = 4.0                  # assumption, labelled everywhere
TOP_CATEGORICAL = {"State": 14, "Breed1": 14, "Gender": 3, "MaturitySize": 5, "FurLength": 4}
DROP_COLUMNS = {"PetID", "RescuerID", "Name", "Description", "AdoptionSpeed"}

REQUIRED = [
    "PetID", "AdoptionSpeed", "Type", "Name", "Age", "Breed1", "Breed2", "Gender",
    "Color1", "Color2", "Color3", "MaturitySize", "FurLength", "Vaccinated",
    "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "RescuerID",
    "VideoAmt", "PhotoAmt", "Description",
]


# ---------------------------------------------------------------------------
# Synthetic Kaggle-schema data (--self-test only)
# ---------------------------------------------------------------------------
def generate_synthetic_train_csv(path: Path, n: int = 3000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_rescuers = 700
    rescuer_ids = [f"r{u:05x}{rng.integers(10, 99)}" for u in range(n_rescuers)]
    rescuer_skill = {r: rng.normal(0, 0.45) for r in rescuer_ids}  # rescuer effect
    rows = []
    for i in range(n):
        rescuer = rescuer_ids[int(rng.integers(0, n_rescuers))]
        typ = int(rng.choice([1, 2], p=[0.45, 0.55]))
        age = int(max(0, rng.gamma(2.0, 8.0) - 2))
        breed1 = int(rng.integers(1, 40))
        breed2 = 0 if rng.random() < 0.75 else int(rng.integers(1, 40))
        gender = int(rng.choice([1, 2, 3], p=[0.45, 0.45, 0.10]))
        maturity = int(rng.choice([1, 2, 3, 4, 0], p=[0.35, 0.35, 0.2, 0.05, 0.05]))
        furlength = int(rng.choice([1, 2, 3, 0], p=[0.45, 0.35, 0.15, 0.05]))
        vaccinated = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        dewormed = int(rng.choice([1, 2, 3], p=[0.45, 0.4, 0.15]))
        sterilized = int(rng.choice([1, 2, 3], p=[0.25, 0.6, 0.15]))
        health = int(rng.choice([1, 2, 3, 0], p=[0.6, 0.28, 0.07, 0.05]))
        quantity = int(rng.choice([1, 2, 3, 4, 5], p=[0.6, 0.25, 0.09, 0.04, 0.02]))
        fee = int(rng.choice([0, 0, 0, 50, 100, 150, 250]))
        state = int(rng.integers(41324, 41338))
        photos = int(max(0, rng.poisson(3.0) - 1))
        videos = int(rng.binomial(1, 0.08))
        desc_len = int(max(0, rng.normal(450, 300)))
        has_name = 0 if rng.random() < 0.08 else 1
        # latent long-stay risk (synthetic structural signal)
        z = (
            0.035 * (age - 12)
            + 0.55 * (breed2 != 0)
            - 0.45 * (sterilized == 1)
            - 0.25 * (vaccinated == 1)
            - 0.22 * math.log1p(photos)
            - 0.18 * math.log1p(desc_len) / 2.0
            + 0.25 * (fee > 0)
            + 0.18 * (quantity > 1)
            - 0.15 * has_name
            + rescuer_skill[rescuer]
            + 0.3 * (typ == 1)
        )
        # thresholds -> ordinal AdoptionSpeed (4 = long stay, ~28% prior)
        cut = np.array([-2.2, -1.25, -0.35, 0.55])
        speed = int(np.searchsorted(cut, z + rng.normal(0, 0.9)))
        speed = min(speed, 4)
        rows.append({
            "PetID": f"{rng.integers(10**8, 10**9)}", "AdoptionSpeed": speed, "Type": typ,
            "Name": "Simba" if has_name else np.nan, "Age": age, "Breed1": breed1, "Breed2": breed2,
            "Gender": gender, "Color1": int(rng.integers(1, 8)), "Color2": int(rng.integers(0, 8)),
            "Color3": int(rng.integers(0, 8)), "MaturitySize": maturity, "FurLength": furlength,
            "Vaccinated": vaccinated, "Dewormed": dewormed, "Sterilized": sterilized, "Health": health,
            "Quantity": quantity, "Fee": fee, "State": state, "RescuerID": rescuer,
            "VideoAmt": videos, "PhotoAmt": photos,
            "Description": "synthetic " * int(desc_len // 10),
        })
    df = pd.DataFrame(rows, columns=REQUIRED)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Feature engineering (leakage-safe: no PetID, no RescuerID, no Name text)
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame, encoders: dict | None = None):
    """Returns (X, names, encoders). Numeric + top-K one-hot categoricals."""
    df = df.copy()
    for c in REQUIRED:
        if c not in df.columns:
            df[c] = np.nan
    num = pd.DataFrame(index=df.index)
    num["type_cat"] = (df["Type"] == 2).astype(float)
    age = df["Age"].fillna(0).clip(lower=0, upper=255).astype(float)
    num["age_log"] = np.log1p(age)
    num["age_missing"] = df["Age"].isna().astype(float)
    num["has_name"] = df["Name"].notna().astype(float)
    num["photo_amt"] = df["PhotoAmt"].fillna(0).astype(float)
    num["log_photo"] = np.log1p(num["photo_amt"].clip(lower=0))
    num["video_amt"] = df["VideoAmt"].fillna(0).astype(float)
    num["fee"] = df["Fee"].fillna(0).astype(float)
    num["fee_positive"] = (num["fee"] > 0).astype(float)
    num["quantity"] = df["Quantity"].fillna(1).astype(float)
    num["sterilized_yes"] = (df["Sterilized"] == 1).astype(float)
    num["vaccinated_yes"] = (df["Vaccinated"] == 1).astype(float)
    num["dewormed_yes"] = (df["Dewormed"] == 1).astype(float)
    num["health_healthy"] = (df["Health"] == 1).astype(float)
    num["health_severe"] = (df["Health"] == 3).astype(float)
    num["maturity_size"] = df["MaturitySize"].fillna(0).astype(float)
    num["fur_length"] = df["FurLength"].fillna(0).astype(float)
    num["pure_breed"] = (df["Breed2"].fillna(0) == 0).astype(float)
    num["n_colors"] = sum((df[f"Color{i}"].fillna(0) > 0).astype(float) for i in (1, 2, 3))
    desc = df["Description"].fillna("").astype(str)
    num["log_desc_len"] = np.log1p(desc.str.len())
    num["log_desc_words"] = np.log1p(desc.str.split().str.len())
    num["desc_missing"] = (desc.str.len() == 0).astype(float)

    cat_parts = []
    cat_names = []
    if encoders is None:
        encoders = {}
    for col, k in TOP_CATEGORICAL.items():
        vals = df[col].fillna(-1)
        if col not in encoders:
            vc = vals.value_counts().head(k).index.tolist()
            encoders[col] = [int(v) for v in vc]
        cats = encoders[col]
        for cv in cats:
            cat_parts.append((vals == cv).astype(float).rename(f"{col}={cv}"))
        cat_parts.append((~vals.isin(cats)).astype(float).rename(f"{col}=other"))
    cats_df = pd.concat(cat_parts, axis=1)
    X_df = pd.concat([num, cats_df], axis=1)
    return X_df.to_numpy(dtype=float), list(X_df.columns), encoders


# ---------------------------------------------------------------------------
# Metrics (numpy only)
# ---------------------------------------------------------------------------
def auroc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos = int(y.sum()); neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def pr_auc(y, s):
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(s), kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(1, int(ys.sum()))
    ap, prev = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += float(p) * (float(r) - prev); prev = float(r)
    return float(ap)


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins=10):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total, n = 0.0, len(y)
    for k in range(bins):
        m = (p >= edges[k]) & (p < edges[k + 1] if k < bins - 1 else p <= edges[k + 1])
        if m.sum() == 0:
            continue
        total += (m.sum() / n) * abs(float(y[m].mean() - p[m].mean()))
    return float(total)


def qwk(y_true, y_pred, K=5):
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    O = np.zeros((K, K))
    for t, p in zip(y_true, y_pred):
        O[t, p] += 1
    hist_t = O.sum(axis=1); hist_p = O.sum(axis=0); N = O.sum()
    E = np.outer(hist_t, hist_p) / max(N, 1)
    W = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            W[i, j] = (i - j) ** 2 / (K - 1) ** 2
    den = float((W * E).sum())
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# Logistic fit (numpy/scipy) + LightGBM wrapper
# ---------------------------------------------------------------------------
def fit_logistic(X, y, l2=1.0):
    n, d = X.shape
    y = np.asarray(y, dtype=float)

    def fg(theta):
        w, b = theta[:d], theta[d]
        z = X @ w + b
        ll = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 / n * float(w @ w)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        diff = (p - y) / n
        return ll, np.concatenate([X.T @ diff + (l2 / n) * w, [float(diff.sum())]])

    res = minimize(fg, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-11})
    return res.x[:d], float(res.x[d])


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit_hazard_model(X_tr, speed_tr, X_va, seed=0, use_lgbm=True, return_train_hazards=False):
    """Person-period discrete-time survival hazards for intervals 0..3.

    Returns (hazards_va [n_va, 4], info dict with exportable params) and, when
    return_train_hazards=True, also hazards_tr [n_tr, 4] (used to calibrate the
    AdoptionSpeed class thresholds on the training fold only).
    """
    n_va = X_va.shape[0]
    n_tr = X_tr.shape[0]
    hz_va = np.zeros((n_va, N_INTERVALS))
    hz_tr = np.zeros((n_tr, N_INTERVALS))
    params = {"n_intervals": N_INTERVALS, "intervals": INTERVAL_NAMES,
              "widths": INTERVAL_WIDTHS, "models": []}
    for t in range(N_INTERVALS):
        mask = speed_tr >= t
        Xt = X_tr[mask]
        yt = (speed_tr[mask] == t).astype(int)
        if use_lgbm and HAS_LGBM:
            model = lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed + t,
                verbosity=-1,
            )
            model.fit(Xt, yt)
            hz_va[:, t] = model.predict_proba(X_va)[:, 1]
            hz_tr[:, t] = model.predict_proba(X_tr)[:, 1]
            params["models"].append({"kind": "lightgbm", "interval": t,
                                     "dump": model.booster_.dump_model()})
        else:
            mu = Xt.mean(axis=0); sd = Xt.std(axis=0); sd[sd < 1e-8] = 1.0
            w, b = fit_logistic((Xt - mu) / sd, yt, l2=1.0)
            hz_va[:, t] = sigmoid(((X_va - mu) / sd) @ w + b)
            hz_tr[:, t] = sigmoid(((X_tr - mu) / sd) @ w + b)
            params["models"].append({"kind": "logistic", "interval": t,
                                     "bias": float(b), "mean": mu.tolist(),
                                     "scale": sd.tolist(), "weight": w.tolist()})
    if return_train_hazards:
        return hz_va, params, hz_tr
    return hz_va, params


def speed_class_thresholds(days_train, speed_train):
    """Quantile-match predicted expected-days to the training AdoptionSpeed class
    shares so the ordinal speed prediction (QWK) uses the model's ranking."""
    shares = np.bincount(speed_train, minlength=5) / max(1, len(speed_train))
    cums = np.cumsum(shares)[:-1]
    return [float(v) for v in np.quantile(days_train, cums)]


def survival_summary(hazards, class_thresholds=None):
    """S(90)=P(100d+ long stay), expected wait days, predicted AdoptionSpeed class."""
    h = np.clip(hazards, 1e-6, 1 - 1e-6)
    S = np.cumprod(1 - h, axis=1)            # S[:, t] = P(still waiting after interval t)
    risk_100 = S[:, -1]
    S_prev = np.concatenate([np.ones((h.shape[0], 1)), S[:, :-1]], axis=1)
    exp_days = (S_prev * np.asarray(INTERVAL_WIDTHS)).sum(axis=1)
    tail_h = np.maximum(h[:, -1], 0.02)
    exp_days = exp_days + S[:, -1] * np.minimum(180.0, 1.0 / tail_h)
    thresholds = [1.0, 7.0, 30.0, 90.0] if class_thresholds is None else class_thresholds
    pred_class = np.digitize(exp_days, thresholds)
    return risk_100, exp_days, pred_class, S


# ---------------------------------------------------------------------------
# Grouped stratified folds (sklearn if present, else numpy)
# ---------------------------------------------------------------------------
def make_folds(df, n_splits=5, seed=0):
    groups = df["RescuerID"].astype(str).to_numpy()
    y = df["AdoptionSpeed"].astype(int).to_numpy()
    if HAS_SKLEARN:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return np.array([-1] * len(df)), sgkf.split(np.zeros(len(df)), y, groups)
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups.tolist()))
    fold_of = {}
    strata = {}
    for g in uniq:
        lab = int(np.bincount(y[groups == g], minlength=5).argmax())
        strata.setdefault(lab, []).append(g)
    for lab, gs in strata.items():
        rng.shuffle(gs)
        offset = rng.integers(0, n_splits)
        for i, g in enumerate(gs):
            fold_of[g] = (i + offset) % n_splits
    folds = np.array([fold_of[g] for g in groups])
    splits = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(n_splits)]
    return folds, splits


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def evaluate(df, y_speed, y_long, risk, exp_days, pred_class):
    n = len(y_speed)
    top_k = max(1, int(math.ceil(0.10 * n)))
    order = np.argsort(-risk)[:top_k]
    out = {
        "n": int(n),
        "long_stay_rate": round(float(y_long.mean()), 4),
        "auroc_100d": round(auroc(y_long, risk), 4),
        "pr_auc_100d": round(pr_auc(y_long, risk), 4),
        "brier_100d": round(brier(y_long, risk), 4),
        "ece_100d": round(ece(y_long, risk), 4),
        "qwk_speed": round(qwk(y_speed, pred_class), 4),
        "top10pct_precision_long_stay": round(float(y_long[order].mean()), 4),
        "top10pct_recall_long_stay": round(float(y_long[order].sum() / max(1, y_long.sum())), 4),
        "expected_days_mae": round(float(np.mean(np.abs(
            exp_days - np.asarray([CLASS_MIDPOINTS[int(c)] for c in y_speed])))), 2),
    }
    return out


def run_pipeline(train_csv: Path, out_path: Path, docs_out: Path | None, seed: int = 42):
    df = pd.read_csv(train_csv)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"train.csv is missing required columns: {missing}")
    df = df[df["AdoptionSpeed"].notna()].copy()
    df["AdoptionSpeed"] = df["AdoptionSpeed"].astype(int)
    synthetic_data = "synthetic" in train_csv.name.lower()
    print(f"[data] {train_csv.name}: {len(df):,} rows, {df['RescuerID'].nunique():,} rescuers, "
          f"long-stay(4) rate={float((df['AdoptionSpeed'] == 4).mean()):.3f}")
    print("[data] AdoptionSpeed distribution:", df["AdoptionSpeed"].value_counts(normalize=True).sort_index().round(3).to_dict())

    X, feat_names, encoders = build_features(df)
    y_speed = df["AdoptionSpeed"].to_numpy()
    y_long = (y_speed == 4).astype(int)

    # ---- Baselines (OOF) ----
    print(f"[env] sklearn={HAS_SKLEARN} lightgbm={HAS_LGBM} features={X.shape[1]}")

    # ---- Grouped folds ----
    folds, splits = make_folds(df, n_splits=5, seed=seed)
    groups_arr = df["RescuerID"].astype(str).to_numpy()
    overlap = sum(len(set(groups_arr[tr].tolist()) & set(groups_arr[va].tolist())) for tr, va in splits)
    fold_sizes = [int(len(va)) for _, va in splits]
    fold_rates = [round(float(y_long[va].mean()), 4) for _, va in splits]
    group_check = {
        "group_column": "RescuerID",
        "n_groups": int(df["RescuerID"].nunique()),
        "n_folds": len(splits),
        "rescuer_overlap_between_train_and_val": int(overlap),
        "fold_sizes": fold_sizes,
        "fold_long_stay_rates": fold_rates,
        "split_strategy": "StratifiedGroupKFold via sklearn" if HAS_SKLEARN else "numpy grouped-stratified split (rescuer-stratified assignment, no group overlap)",
    }
    print(f"[groups] {group_check['split_strategy']} · overlap={overlap} · fold_sizes={fold_sizes} · fold long-stay rates={fold_rates}")
    if overlap != 0:
        raise SystemExit("GROUP LEAKAGE: a RescuerID appears in both train and validation folds")
    oof_risk = np.zeros(len(df)); oof_days = np.zeros(len(df)); oof_cls = np.zeros(len(df), dtype=int)
    oof_base_age = np.zeros(len(df)); oof_base_prior = np.zeros(len(df))
    fold_metrics = []

    age_col = feat_names.index("age_log")
    type_col = feat_names.index("type_cat")
    for k, (tr, va) in enumerate(splits):
        # baseline 1: survival prior (train long-stay rate)
        oof_base_prior[va] = float(y_long[tr].mean())
        # baseline 2: species + age logistic
        Xb_tr = X[tr][:, [type_col, age_col]]
        Xb_va = X[va][:, [type_col, age_col]]
        mu_b, sd_b = Xb_tr.mean(axis=0), Xb_tr.std(axis=0) + 1e-8
        wb, bb = fit_logistic((Xb_tr - mu_b) / sd_b, y_long[tr], l2=1.0)
        oof_base_age[va] = sigmoid(((Xb_va - mu_b) / sd_b) @ wb + bb)

        hz_va, _, hz_tr = fit_hazard_model(X[tr], y_speed[tr], X[va], seed=seed + k, return_train_hazards=True)
        risk, days, _, _ = survival_summary(hz_va)
        # Quantile-match expected-days thresholds to the TRAIN fold class shares (no val labels used)
        _, days_tr, _, _ = survival_summary(hz_tr)
        cls = np.digitize(days, speed_class_thresholds(days_tr, y_speed[tr]))
        oof_risk[va] = risk; oof_days[va] = days; oof_cls[va] = cls
        m = evaluate(df.iloc[va], y_speed[va], y_long[va], risk, days, cls)
        m["fold"] = k
        fold_metrics.append(m)
        print(f"[fold {k}] AUROC={m['auroc_100d']:.4f} PR-AUC={m['pr_auc_100d']:.4f} "
              f"Brier={m['brier_100d']:.4f} ECE={m['ece_100d']:.4f} QWK={m['qwk_speed']:.4f}")

    overall = evaluate(df, y_speed, y_long, oof_risk, oof_days, oof_cls)
    blockers = {
        "majority_survival_prior": {
            "auroc_100d": round(auroc(y_long, oof_base_prior), 4),
            "brier_100d": round(brier(y_long, oof_base_prior), 4),
            "top10pct_precision_long_stay": round(float(y_long[np.argsort(-oof_base_prior)[:int(math.ceil(0.1 * len(df)))]].mean()), 4),
        },
        "species_plus_age_logistic": {
            "auroc_100d": round(auroc(y_long, oof_base_age), 4),
            "pr_auc_100d": round(pr_auc(y_long, oof_base_age), 4),
            "brier_100d": round(brier(y_long, oof_base_age), 4),
            "ece_100d": round(ece(y_long, oof_base_age), 4),
        },
    }
    # Error slices: species and age bucket (from OOF)
    slices = {}
    for name, mask in [
        ("dog", (df["Type"] == 1).to_numpy()), ("cat", (df["Type"] == 2).to_numpy()),
        ("age_0_3m", (df["Age"].fillna(0) <= 3).to_numpy()),
        ("age_4_23m", ((df["Age"].fillna(0) > 3) & (df["Age"].fillna(0) <= 23)).to_numpy()),
        ("age_24m_plus", (df["Age"].fillna(0) > 23).to_numpy()),
    ]:
        if mask.sum() > 0:
            slices[name] = {"n": int(mask.sum()),
                            "long_stay_rate": round(float(y_long[mask].mean()), 4),
                            "auroc_100d": round(auroc(y_long[mask], oof_risk[mask]), 4),
                            "pred_mean_risk": round(float(oof_risk[mask].mean()), 4)}

    # ---- Fairness checks: who gets flagged at the top-10% allocation cut? ----
    n_all = len(df)
    k10 = max(1, int(math.ceil(0.10 * n_all)))
    top10_order = np.argsort(-oof_risk)[:k10]
    selected = np.zeros(n_all, dtype=bool)
    selected[top10_order] = True
    top10_threshold = float(oof_risk[top10_order].min())

    def slice_fair(mask):
        pos = int((y_long[mask] == 1).sum())
        return {
            "n": int(mask.sum()),
            "long_stay_rate": round(float(y_long[mask].mean()), 4),
            "selection_rate_at_top10pct": round(float(selected[mask].mean()), 4),
            "long_stay_recall_at_top10pct": round(float((selected[mask] & (y_long[mask] == 1)).sum() / max(1, pos)), 4),
            "pred_mean_risk": round(float(oof_risk[mask].mean()), 4),
            "calibration_gap": round(float(oof_risk[mask].mean() - y_long[mask].mean()), 4),
            "auroc_100d": round(auroc(y_long[mask], oof_risk[mask]), 4),
        }

    sp_masks = {"dog": (df["Type"] == 1).to_numpy(), "cat": (df["Type"] == 2).to_numpy()}
    age_masks = {
        "age_0_3m": (df["Age"].fillna(0) <= 3).to_numpy(),
        "age_4_23m": ((df["Age"].fillna(0) > 3) & (df["Age"].fillna(0) <= 23)).to_numpy(),
        "age_24m_plus": (df["Age"].fillna(0) > 23).to_numpy(),
    }
    sp_fair = {k: slice_fair(v) for k, v in sp_masks.items() if v.sum() > 0}
    age_fair = {k: slice_fair(v) for k, v in age_masks.items() if v.sum() > 0}
    state_counts = df["State"].value_counts().head(5)
    state_fair = {f"state_{int(s)}": slice_fair((df["State"] == s).to_numpy()) for s in state_counts.index}
    species_parity = {}
    if "dog" in sp_fair and "cat" in sp_fair:
        d, c = sp_fair["dog"], sp_fair["cat"]
        species_parity = {
            "selection_rate_ratio_dog_over_cat": round(d["selection_rate_at_top10pct"] / max(1e-9, c["selection_rate_at_top10pct"]), 3),
            "recall_gap_dog_minus_cat": round(d["long_stay_recall_at_top10pct"] - c["long_stay_recall_at_top10pct"], 4),
            "calibration_gap_diff_dog_minus_cat": round(d["calibration_gap"] - c["calibration_gap"], 4),
            "auroc_gap_dog_minus_cat": round(d["auroc_100d"] - c["auroc_100d"], 4),
        }
    fairness = {
        "definition": "OOF predictions. top-10% flagged by M1 risk (threshold = 90th percentile). selection_rate = share of the group flagged; recall = share of that group's long-stay pets flagged; calibration_gap = mean predicted risk minus actual long-stay rate.",
        "top10pct_threshold": round(top10_threshold, 4),
        "by_species": sp_fair,
        "by_age_bucket": age_fair,
        "by_state_top5_by_count": state_fair,
        "species_parity": species_parity,
        "note": "Descriptive parity audit only — slices are observational, not causal; 2019 data may drift for 2026/2027 live use.",
    }
    # ---- Final model on all rows (exported coefficients are the final model) ----
    hz_full, params, hz_full_tr = fit_hazard_model(X, y_speed, X, seed=seed, return_train_hazards=True)
    _, days_full_tr, _, _ = survival_summary(hz_full_tr)
    class_thresholds = speed_class_thresholds(days_full_tr, y_speed)
    # ---- Top features: average marginal effect on P(100d+ long stay) (+1 SD of each feature) ----
    logistic_models = [m for m in params["models"] if m.get("kind") == "logistic"]
    top_features_payload: dict = {}
    if logistic_models and len(logistic_models) == N_INTERVALS:
        T = len(logistic_models)
        W = np.array([m["weight"] for m in logistic_models])          # [T, d]
        mu = np.array([m["mean"] for m in logistic_models])          # [T, d]
        sd = np.array([m["scale"] for m in logistic_models])         # [T, d]
        bias = np.array([m["bias"] for m in logistic_models])        # [T]
        lin = np.stack([((X - mu[t]) / sd[t]) @ W[t] + bias[t] for t in range(T)], axis=1)  # [n, T]
        base_h = sigmoid(lin)
        base_risk = np.prod(1 - base_h, axis=1)
        d_risk = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            h_j = sigmoid(lin + W[:, j][None, :])   # z_j + 1 (one SD) adds weight[t, j] to each interval's logit
            d_risk[j] = float(np.mean(np.prod(1 - h_j, axis=1) - base_risk))
        order = np.argsort(-np.abs(d_risk))[:15]
        top_features_payload = {
            "note": "Average marginal effect on predicted P(100d+ long stay) when the feature increases by 1 SD (z-scored logistic hazard chain). Positive = higher value lowers adoption hazard and pushes toward longer stay. Descriptive, not causal.",
            "overall_top15": [{
                "feature": feat_names[j],
                "delta_risk_pp": round(float(d_risk[j] * 100), 3),
                "weights_by_interval": [round(float(W[t, j]), 4) for t in range(T)],
                "direction": "higher -> longer stay" if d_risk[j] > 0 else "higher -> shorter stay",
            } for j in order],
            "by_interval_top10": {
                interval: [{"feature": feat_names[j], "weight": round(float(W[t, j]), 4),
                            "direction": "higher adoption hazard" if W[t, j] > 0 else "lower adoption hazard"}
                           for j in np.argsort(-np.abs(W[t]))[:10]]
                for t, interval in enumerate(INTERVAL_NAMES)
            },
        }

    results = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_file": str(train_csv.name),
        "data_kind": "synthetic_selftest" if synthetic_data else "real_petfinder_train_csv",
        "rows": int(len(df)),
        "rescuers": int(df["RescuerID"].nunique()),
        "n_features": int(X.shape[1]),
        "validation": "StratifiedGroupKFold(n_splits=5, groups=RescuerID%s)" % (" via sklearn" if HAS_SKLEARN else ", numpy grouped-stratified split"),
        "model_class": "LightGBM discrete-time hazard" if HAS_LGBM else "numpy L2 logistic discrete-time hazard (fallback)",
        "leakage_check": {"uses_petid": False, "uses_rescuerid_as_feature": False,
                          "uses_name_text": False, "uses_description_text": False,
                          "uses_adoption_speed_as_feature": False},
        "group_check": group_check,
        "overall_oof": overall,
        "baselines": blockers,
        "error_slices": slices,
        "fairness": fairness,
        "top_features": top_features_payload,
        "folds": fold_metrics,
        "assumptions": {"daily_cost_rm": DAILY_COST_RM, "tail_days_cap": 180,
                        "speed_class_thresholds_days": [round(v, 2) for v in class_thresholds],
                        "speed_class_note": "AdoptionSpeed class cut-points are quantile-matched on training-fold expected days to the training class shares (rank-preserving calibration)."},
    }
    print("\n=== M1 OOF SUMMARY ===")
    print(json.dumps({k: overall[k] for k in overall}, indent=2))
    print("baselines:", json.dumps(blockers))
    print("fairness:", json.dumps(fairness["species_parity"]))
    print("top features:", [f["feature"] for f in top_features_payload.get("overall_top15", [])[:10]])

    # ---- Export ----
    export = {
        "model": "kibbletype-m1-adoption-risk",
        "version": "0.1.0-skeleton" if synthetic_data else "1.0.0-real",
        "created_at": results["generated_at"],
        "note": ("SELF-TEST export on synthetic CSV — plumbing check only, not model results." if synthetic_data else
                 "Trained on PetFinder.my Adoption Prediction train.csv (14,993 real rows, 5,595 rescuers) with 5-fold RescuerID-grouped CV; compact L2 logistic discrete-time hazard export, evaluated in-browser. Recalibrate for 2026/2027 live shift before production use."),
        "data_source": "synthetic self-test CSV" if synthetic_data else "PetFinder.my Adoption Prediction (Kaggle) train.csv",
        "browser_evaluable": bool(logistic_models) and len(logistic_models) == len(INTERVAL_NAMES),
        "feature_names": feat_names,
        "encoders": encoders,
        "daily_cost_rm": DAILY_COST_RM,
        "interval_names": INTERVAL_NAMES,
        "interval_widths": INTERVAL_WIDTHS,
        "hazard_params": params,
        "class_thresholds_days": [round(v, 4) for v in class_thresholds],
        "metrics": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(export), encoding="utf-8")
    print(f"[export] {out_path} ({out_path.stat().st_size:,} bytes)")
    if docs_out:
        docs_out.parent.mkdir(parents=True, exist_ok=True)
        docs_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[export] {docs_out}")
    return results


def main():
    ap = argparse.ArgumentParser()
    default_train = ROOT / "data" / "train.csv"
    if not default_train.exists():
        default_train = ROOT / "data" / "adoption-prediction" / "train.csv"
    ap.add_argument("--train", default=str(default_train))
    ap.add_argument("--out", default=str(ROOT / "models" / "risk_model.json"))
    ap.add_argument("--metrics-out", default=str(ROOT / "docs" / "m1_metrics.json"))
    ap.add_argument("--self-test", action="store_true",
                    help="Generate a synthetic Kaggle-schema CSV and run the whole pipeline")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_path = Path(args.train)
    if args.self_test:
        synth_csv = ROOT / "data" / "synthetic" / "m1_synthetic_train_demo.csv"
        generate_synthetic_train_csv(synth_csv, n=3000, seed=20261223)
        print(f"[self-test] wrote synthetic Kaggle-schema CSV: {synth_csv}")
        run_pipeline(synth_csv, ROOT / "models" / "risk_model_demo.json",
                     ROOT / "docs" / "m1_selftest_metrics.json", seed=args.seed)
        print("[self-test] OK — numbers are synthetic plumbing checks only, not model results.")
        return
    if not train_path.exists():
        print(f"[missing] {train_path} not found.\n"
              "  1) Download 'petfinder-adoption-prediction/train.csv' from Kaggle.\n"
              "  2) Save it to data/train.csv (or data/adoption-prediction/train.csv).\n"
              "  3) Re-run: python3 notebooks/m1_adoption_risk_pipeline.py --train data/train.csv\n"
              "  (Use --self-test meanwhile to verify the pipeline on a synthetic schema-identical CSV.)")
        sys.exit(2)
    run_pipeline(train_path, Path(args.out), Path(args.metrics_out), seed=args.seed)


if __name__ == "__main__":
    main()
