#!/usr/bin/env python3
"""KibbleType — one-shot sync of the trained M1 risk model into the static web app.

After the real Kaggle train.csv is downloaded and the pipeline has run:

    python3 notebooks/m1_adoption_risk_pipeline.py \
        --train data/adoption-prediction/train.csv \
        --out models/risk_model.json --metrics-out docs/m1_metrics.json
    python3 notebooks/sync_m1_to_web.py

Validates models/risk_model.json and copies it to web/models/risk_model.json.
It refuses a self-test / synthetic export unless --allow-synthetic is passed,
so the honest "Simulated" badge can never be flipped by accident.

What this does NOT do yet: the web UI still reads web/data/pets_simulated.json
for its 8 Simulated profiles and has no browser M1 evaluator, so copying the
model artifact alone does not change the scores shown on the board. The next
step when real data arrives is replacing those profiles with real PetID-level
rows scored by the exported model (same pattern as M2's liveness.js).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_KEYS = ("model", "feature_names", "interval_names", "interval_widths", "hazard_params", "metrics")


def validate(path: Path, allow_synthetic: bool) -> tuple[dict, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    problems = [f"missing key: {k}" for k in REQUIRED_KEYS if k not in data]
    if data.get("model") != "kibbletype-m1-adoption-risk":
        problems.append(f"unexpected model id: {data.get('model')!r}")
    n_feat = len(data.get("feature_names") or [])
    hp = data.get("hazard_params") or {}
    models = hp.get("models") or []
    if len(models) != len(data.get("interval_names") or []):
        problems.append("hazard_params.models does not match interval_names")
    for i, m in enumerate(models):
        if m.get("kind") == "logistic":
            for fld in ("weight", "mean", "scale"):
                if len(m.get(fld, [])) != n_feat:
                    problems.append(f"interval {i}: {fld} length != feature count ({n_feat})")
    overall = (data.get("metrics") or {}).get("overall_oof") or {}
    if not overall.get("auroc_100d"):
        problems.append("metrics.overall_oof.auroc_100d missing")
    data_file = str((data.get("metrics") or {}).get("data_file", ""))
    synthetic = ("synthetic" in data_file.lower()) or ("skeleton" in str(data.get("version", "")).lower())
    if synthetic and not allow_synthetic:
        problems.append(
            f"refusing synthetic/self-test export (data_file={data_file!r}); "
            "run the pipeline on the real train.csv first, or pass --allow-synthetic for a dry check"
        )
    return data, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "models" / "risk_model.json"))
    ap.add_argument("--dest", default=str(ROOT / "web" / "models" / "risk_model.json"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args()

    src, dest = Path(args.src), Path(args.dest)
    if not src.exists():
        print(f"[missing] {src} not found. Run notebooks/m1_adoption_risk_pipeline.py --train ... --out models/risk_model.json first.")
        return 2
    try:
        data, problems = validate(src, args.allow_synthetic)
    except Exception as exc:  # malformed JSON etc.
        print(f"[invalid] {src}: {exc}")
        return 1
    if problems:
        print(f"[invalid] {src}")
        for p in problems:
            print("  -", p)
        return 1
    metrics = data["metrics"]
    overall = metrics["overall_oof"]
    print(f"[ok] {src.name}: {src.stat().st_size:,} bytes · rows={metrics.get('rows')} · "
          f"model={metrics.get('model_class')} · OOF AUROC(100d+)={overall.get('auroc_100d')} · "
          f"data_file={metrics.get('data_file')}")
    if args.dry_run:
        print(f"[dry-run] would copy {src} -> {dest}")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    print(f"[synced] {dest} ({dest.stat().st_size:,} bytes, byte-identical={src.read_bytes() == dest.read_bytes()})")
    print("[note] The web app scores web/data/pets_real.json in the browser with web/models/risk_model.json. "
          "If you retrain the model, also re-run notebooks/build_real_profiles.py to refresh the profile scores "
          "(sponsor pool, payments, pledges and receipts remain simulated).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
