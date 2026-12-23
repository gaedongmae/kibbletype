#!/usr/bin/env python3
"""
KibbleType — build web/data/pets_real.json from REAL PetFinder.my train.csv rows.

Picks 8 real adoption listings (4 dogs + 4 cats spanning the M1 long-stay risk
spectrum), scores them with the exported M1 model (models/risk_model.json), and
writes the same file to data/pets_real.json and web/data/pets_real.json.

Honest notes recorded in the JSON:
  * IDs, names, ages, photos, description length and the observable outcome
    (AdoptionSpeed) are real rows from the Kaggle PetFinder.my Adoption
    Prediction train.csv (14,993 rows, 5,595 rescuers, 2019).
  * risk_100d / expected_wait_days / care_budget_rm are M1 model outputs
    (recomputed in the browser from web/models/risk_model.json for parity).
  * Breed / State label CSVs were not downloaded, so those columns are shown as
    dataset codes. Funding state, sponsor pool and receipts remain simulated.

Usage:  python3 notebooks/build_real_profiles.py
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import m1_adoption_risk_pipeline as pipe  # noqa: E402

TRAIN = ROOT / "data" / "train.csv"
MODEL = ROOT / "models" / "risk_model.json"
OUTS = [ROOT / "data" / "pets_real.json", ROOT / "web" / "data" / "pets_real.json"]
DAILY_COST_RM = 4.0
WAIT_MID = {0: 1, 1: 4, 2: 19, 3: 60, 4: 100}
OUTCOME = {
    0: "Adopted same day",
    1: "Adopted in 1–7 days",
    2: "Adopted in 8–30 days",
    3: "Adopted in 31–90 days",
    4: "Still waiting at 100+ days",
}
FACTOR_LABELS = {
    "type_cat": "Cat vs dog", "age_log": "Age", "age_missing": "Age missing", "has_name": "Has a name",
    "photo_amt": "Photo count", "log_photo": "Photo count", "video_amt": "Video count", "fee": "Adoption fee",
    "fee_positive": "Adoption fee", "quantity": "Litter size", "sterilized_yes": "Sterilized",
    "vaccinated_yes": "Vaccinated", "dewormed_yes": "Dewormed", "health_healthy": "Health: healthy",
    "health_severe": "Health: severe", "maturity_size": "Maturity size", "fur_length": "Fur length",
    "pure_breed": "Pure breed", "n_colors": "Colour count", "log_desc_len": "Description length",
    "log_desc_words": "Description detail", "desc_missing": "Description missing",
}
PALETTE = [
    ("#F2A04A", "#C96A22"), ("#8B5E3C", "#5B3A22"), ("#6B7280", "#3F4654"), ("#E9C46A", "#B07D2B"),
    ("#2B2B35", "#555566"), ("#FCF3E2", "#E8963F"), ("#D9A066", "#8A5A2B"), ("#9AA3AE", "#6B7480"),
    ("#F4F0E9", "#C9B8A6"), ("#8494A4", "#6C7C8C"),
]


def score_rows(model: dict, X: np.ndarray):
    models = model["hazard_params"]["models"]
    hz = np.zeros((X.shape[0], len(models)))
    zs = []
    for t, mm in enumerate(models):
        if mm.get("kind") != "logistic":
            raise SystemExit("This exporter only scores the compact logistic hazard export (browser-evaluable).")
        mu = np.array(mm["mean"]); sd = np.array(mm["scale"]); w = np.array(mm["weight"]); b = mm["bias"]
        z = ((X - mu) / sd) @ w + b
        zs.append(((X - mu) / sd))
        hz[:, t] = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    h = np.clip(hz, 1e-6, 1 - 1e-6)
    S = np.cumprod(1 - h, axis=1)
    risk = S[:, -1]
    widths = np.asarray(model["interval_widths"], dtype=float)
    S_prev = np.concatenate([np.ones((X.shape[0], 1)), S[:, :-1]], axis=1)
    days = (S_prev * widths).sum(axis=1) + S[:, -1] * np.minimum(180.0, 1.0 / np.maximum(h[:, -1], 0.02))
    return risk, days, hz, zs


def factor_label(name: str) -> str:
    if name in FACTOR_LABELS:
        return FACTOR_LABELS[name]
    if "=" in name:
        col, val = name.split("=", 1)
        friendly = {"Breed1": "Breed", "State": "State", "Gender": "Gender", "MaturitySize": "Maturity size",
                    "FurLength": "Fur length"}.get(col, col)
        return f"{friendly} #{val}"
    return name


def pick(rows: df_view, species: str, risk_lo: float, risk_hi: float, used_rescuers: set, used_breeds: set, name_max=12):
    sub = rows[(rows["species"] == species) & (rows["risk_100d"] >= risk_lo) & (rows["risk_100d"] < risk_hi)].copy()
    sub = sub[~sub["RescuerID"].isin(used_rescuers) & ~sub["Breed1"].isin(used_breeds)]
    sub = sub[sub["Name"].fillna("").str.match(r"^[A-Za-z][A-Za-z0-9 .'-]*$") & (sub["Name"].fillna("").str.len() <= name_max)]
    sub = sub[sub["Description"].fillna("").str.len() >= 60]
    sub = sub[sub["Age"].fillna(0) >= 2]
    if sub.empty:
        return None
    # deterministic: the highest-risk eligible row
    return sub.sort_values("risk_100d", ascending=False).iloc[0]


def main() -> int:
    if not TRAIN.exists():
        print(f"[missing] {TRAIN}")
        return 2
    if not MODEL.exists():
        print(f"[missing] {MODEL} — run notebooks/m1_adoption_risk_pipeline.py first")
        return 2
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    df = pd.read_csv(TRAIN)
    df = df[df["AdoptionSpeed"].notna()].reset_index(drop=True)
    X, feat_names, encoders = pipe.build_features(df)
    if feat_names != model["feature_names"]:
        raise SystemExit("feature_names mismatch between pipeline build and exported model")
    risk, days, hz, zs = score_rows(model, X)
    df["species"] = np.where(df["Type"] == 1, "dog", "cat")
    df["risk_100d"] = risk

    used_r, used_b = set(), set()
    plan = [
        ("cat", 0.85, 1.01), ("dog", 0.85, 1.01),
        ("cat", 0.55, 0.85), ("dog", 0.55, 0.85),
        ("cat", 0.30, 0.55), ("dog", 0.30, 0.55),
        ("cat", 0.0, 0.30), ("dog", 0.0, 0.30),
    ]
    chosen = []
    for species, lo, hi in plan:
        row = pick(df, species, lo, hi, used_r, used_b)
        if row is None:  # relax breed uniqueness but keep rescuer uniqueness
            row = pick(df, species, lo, hi, used_r, set())
        if row is None:  # widen band
            row = pick(df, species, (lo - 0.15), (hi + 0.2), used_r, set())
        if row is None:
            raise SystemExit(f"could not find a candidate for {species} {lo}-{hi}")
        used_r.add(row["RescuerID"]); used_b.add(row["Breed1"])
        chosen.append(row)

    weights = np.array([np.array(m["weight"]) for m in model["hazard_params"]["models"]])  # [4, d]
    class_thresholds = model.get("class_thresholds_days") or [30.63, 45.75, 54.83, 62.64]
    pets = []
    for i, row in enumerate(chosen):
        idx = int(row.name)
        z = zs[-1][idx]  # standardized features for the 30-90d hazard interval
        contribs = weights[-1] * z
        order = np.argsort(-np.abs(contribs))[:3]
        factors = [f"{factor_label(feat_names[j])} ({'↑ adoption hazard' if contribs[j] > 0 else '↓ adoption hazard → longer stay'})" for j in order]
        pet_id = str(row["PetID"])
        fur, accent = PALETTE[i % len(PALETTE)]
        desc = str(row["Description"]) if pd.notna(row["Description"]) else ""
        raw = {
            "Type": int(row["Type"]), "Age": int(row["Age"]), "Breed1": int(row["Breed1"]), "Breed2": int(row["Breed2"]),
            "Gender": int(row["Gender"]), "Color1": int(row["Color1"]), "Color2": int(row["Color2"]), "Color3": int(row["Color3"]),
            "MaturitySize": int(row["MaturitySize"]), "FurLength": int(row["FurLength"]),
            "Vaccinated": int(row["Vaccinated"]), "Dewormed": int(row["Dewormed"]), "Sterilized": int(row["Sterilized"]),
            "Health": int(row["Health"]), "Quantity": int(row["Quantity"]), "Fee": int(row["Fee"]), "State": int(row["State"]),
            "VideoAmt": int(row["VideoAmt"]), "PhotoAmt": float(row["PhotoAmt"]),
            "has_name": bool(pd.notna(row["Name"])), "desc_chars": len(desc), "desc_words": len(desc.split()),
        }
        sex = {1: "Male", 2: "Female", 3: "Mixed"}.get(int(row["Gender"]), "Unknown")
        breed = f"Breed #{int(row['Breed1'])}" + (" · mixed" if int(row["Breed2"]) != 0 else " · pure")
        pet = {
            "id": pet_id,
            "name": str(row["Name"]).strip(),
            "species": str(row["species"]),
            "breed": breed,
            "age_months": int(row["Age"]),
            "sex": sex,
            "days_waiting": WAIT_MID[int(row["AdoptionSpeed"])],
            "risk_100d": round(float(risk[idx]), 4),
            "photos": int(round(float(row["PhotoAmt"]))),
            "desc_chars": len(desc),
            "pure_breed": int(row["Breed2"]) == 0,
            "sterilized": int(row["Sterilized"]) == 1,
            "fur": fur, "accent": accent,
            "emoji": "cat" if str(row["species"]) == "cat" else "dog",
            "rescue_group": "R-" + str(row["RescuerID"])[:6],
            "factors": factors,
            "expected_wait_days": round(float(days[idx]), 1),
            "care_budget_rm": round(float(days[idx]) * DAILY_COST_RM, 2),
            "actual_adoption_speed": int(row["AdoptionSpeed"]),
            "actual_outcome": OUTCOME[int(row["AdoptionSpeed"])],
            "days_waiting_note": "AdoptionSpeed class representative wait (0–1d→1, 1–7d→4, 8–30d→19, 31–90d→60, 100d+→100 lower bound)",
            "simulated": False,
            "funded_bowls_demo": 0.0,
            "raw": raw,
            "python_check": {
                "risk_100d": float(risk[idx]),
                "expected_wait_days": float(days[idx]),
                "care_budget_rm": float(days[idx]) * DAILY_COST_RM,
            },
        }
        pets.append(pet)

    pets.sort(key=lambda p: -p["risk_100d"])
    overall = model["metrics"]["overall_oof"]
    payload = {
        "schema": "kibbletype.pets.v2",
        "source": "PetFinder.my Adoption Prediction train.csv (Kaggle) — 14,993 real rows, 5,595 rescuers",
        "source_kind": "real_train_rows_scored_by_m1",
        "source_note": (
            "8 real listings sampled from the Kaggle PetFinder.my Adoption Prediction train.csv (2019) spanning the "
            "M1 long-stay risk spectrum (4 dogs, 4 cats; distinct rescuers). IDs, names, age, photo count, description "
            "length and the observed outcome (AdoptionSpeed) are real dataset fields; risk_100d, expected_wait_days and "
            "care_budget_rm are M1 model outputs (re-scored in-browser from models/risk_model.json). Breed/State label "
            "files were not downloaded, so breed is shown as its dataset code. Funding state, sponsor pool, pledges, "
            "payment rails and receipts are still SIMULATED demo values."
        ),
        "currency": "MYR",
        "daily_cost_rm": DAILY_COST_RM,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "file": "models/risk_model.json",
            "version": model.get("version"),
            "trained_on": model.get("data_source"),
            "rows": model["metrics"].get("rows"),
            "rescuers": model["metrics"].get("rescuers"),
            "metrics_overall_oof": overall,
            "class_thresholds_days": class_thresholds,
        },
        "pets": pets,
    }
    for out in OUTS:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[wrote] {out} ({out.stat().st_size:,} bytes)")
    for p in pets:
        print(f"  {p['species']:3s} {p['name']:<12s} age={p['age_months']:3d}mo risk={p['risk_100d']:.3f} "
              f"wait={p['expected_wait_days']:5.1f}d budget=RM{p['care_budget_rm']:6.1f} actual={p['actual_outcome']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
