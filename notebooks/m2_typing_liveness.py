#!/usr/bin/env python3
"""
KibbleType — M2: Typing Liveness (human vs bot) from keystroke timing only.

What this script does
---------------------
1. Generates a *synthetic* dataset of typing sessions:
   - Human sessions: simulated typists with varied speed (fast -> slow), rhythm
     autocorrelation, thinking pauses at word starts, typos + backspaces, and an
     occasional focus-loss gap.
   - Bot sessions (5 families):
       A. fixed_period    - mechanical constant interval (auto-typer)
       B. jitter_uniform  - small uniform jitter around a fixed interval
       C. paste_or_burst  - paste event (0-3 keys) or ultra-fast macro bursts
       D. replay_constant - pre-recorded / constant-speed replay
       E. random_uniform  - independent uniform random intervals
2. Extracts ONLY timing features. Key *content* is never used: each key is reduced
   to a class in {char, space, backspace, enter, other} (allowed by the design:
   no text is stored or sent).
3. Trains a light L2 Logistic Regression (numpy/scipy, no sklearn needed) with
   GroupKFold by typist / bot-config so the same source never appears in both
   train and validation folds. A rule baseline is evaluated for comparison.
4. Reports AUROC, PR-AUC, TPR at FPR<=1%, confusion matrix, per-bot recall and
   worst human false positives (e.g. slow typists).
5. Exports `models/m2_bot_model.json` (also copied to `web/models/`) — a tiny
   JSON (<50 KB) that the static web app evaluates in the browser with zero
   server calls and $0 cost.

HONEST LIMITATION (surfaced in docs and in the UI)
-------------------------------------------------
All numbers here come from SYNTHETIC humans and SYNTHETIC bots. They validate
that the pipeline, features and browser export work, and they show how the
model behaves across typing styles, but they are NOT evidence of real-world
accuracy. Before submission the model must be retrained on consented play-test
logs (real humans + scripted bots driven at real browser event rates).

Usage
-----
    python3 notebooks/m2_typing_liveness.py            # train + export + plots
    python3 notebooks/m2_typing_liveness.py --seed 7
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
WEB_MODELS_DIR = ROOT / "web" / "models"
DOCS_DIR = ROOT / "docs"
SYNTH_DIR = ROOT / "data" / "synthetic"

EPS = 1e-9

# ---------------------------------------------------------------------------
# Feature specification (mirrored exactly in web/js/liveness.js)
# ---------------------------------------------------------------------------
FEATURES = [
    "log_n_keys",        # log1p(number of key events)
    "log_mean_iki",      # log(mean inter-key interval, ms)
    "log_std_iki",       # log(std of IKI + 1)
    "cv_iki",            # std / mean
    "iqr_ratio",         # (q75-q25) / median
    "p95_p50_ratio",     # q95 / median
    "p5_p50_ratio",      # q5 / median
    "skew_log_iki",      # skewness of log1p(IKI)
    "autocorr_lag1",     # lag-1 autocorrelation of IKI (bursty rhythm)
    "frac_pause",        # fraction of IKI > max(400ms, 2.5 x median)
    "frac_fast",         # fraction of IKI < 40ms
    "log_min_iki",       # log1p(min IKI)
    "space_ratio",       # mean IKI after a space / mean IKI
    "backspace_rate",    # backspaces / keys
    "frac_char",         # character keys / keys
    "rhythm_entropy",    # normalised entropy of log-spaced IKI histogram
    "local_cv",          # mean CV inside 8-key sliding windows
    "trend_corr",        # Pearson corr between key index and IKI
    "paste_flag",        # 1 if a paste event occurred
    "blur_flag",         # 1 if focus left the page during the session
]
FEATURE_DEFAULTS = {
    "log_n_keys": 0.0, "log_mean_iki": 5.0, "log_std_iki": 4.0, "cv_iki": 0.0,
    "iqr_ratio": 0.0, "p95_p50_ratio": 1.0, "p5_p50_ratio": 1.0, "skew_log_iki": 0.0,
    "autocorr_lag1": 0.0, "frac_pause": 0.0, "frac_fast": 0.0, "log_min_iki": 5.0,
    "space_ratio": 1.0, "backspace_rate": 0.0, "frac_char": 1.0, "rhythm_entropy": 0.0,
    "local_cv": 0.0, "trend_corr": 0.0, "paste_flag": 0.0, "blur_flag": 0.0,
}

ENTROPY_EDGES = [0, 30, 60, 100, 150, 220, 320, 500, 800, 1500]  # 10 log-spaced bins (+inf)

KEY_CLASSES = ("char", "space", "backspace", "enter", "other")


def quantile(sorted_x: np.ndarray, q: float) -> float:
    """Linear-interpolation quantile (same as numpy percentile 'linear')."""
    n = len(sorted_x)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_x[0])
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_x[lo] * (1 - frac) + sorted_x[hi] * frac)


def extract_features(events: list[dict], pastes: int = 0, blurs: int = 0) -> dict:
    """Timing-only features from keydown events [{t: ms, k: class}]."""
    f = dict(FEATURE_DEFAULTS)
    n = len(events)
    f["log_n_keys"] = math.log1p(n)
    f["paste_flag"] = 1.0 if pastes > 0 else 0.0
    f["blur_flag"] = 1.0 if blurs > 0 else 0.0
    if n == 0:
        return f
    counts = {c: 0 for c in KEY_CLASSES}
    for e in events:
        k = e["k"]
        counts[k if k in counts else "other"] += 1
    f["backspace_rate"] = counts["backspace"] / n
    f["frac_char"] = counts["char"] / n
    if n < 2:
        return f

    ts = [float(e["t"]) for e in events]
    ikis = [max(0.0, ts[i + 1] - ts[i]) for i in range(n - 1)]
    m = len(ikis)
    x = np.asarray(ikis, dtype=float)
    mean = float(x.mean())
    std = float(x.std())  # population std (ddof=0)
    sx = np.sort(x)
    q5, q25, q50, q75, q95 = (quantile(sx, q) for q in (0.05, 0.25, 0.5, 0.75, 0.95))
    f["log_mean_iki"] = math.log(mean + 1.0)
    f["log_std_iki"] = math.log(std + 1.0)
    f["cv_iki"] = std / (mean + EPS)
    f["iqr_ratio"] = (q75 - q25) / (q50 + EPS)
    f["p95_p50_ratio"] = q95 / (q50 + EPS)
    f["p5_p50_ratio"] = q5 / (q50 + EPS)

    logs = np.log1p(x)
    ml, sl = float(logs.mean()), float(logs.std())
    f["skew_log_iki"] = float(np.mean((logs - ml) ** 3) / (sl ** 3 + EPS))
    f["log_min_iki"] = math.log1p(float(x.min()))

    centered = x - mean
    denom = float(np.sum(centered ** 2))
    f["autocorr_lag1"] = float(np.sum(centered[:-1] * centered[1:]) / (denom + EPS))

    pause_thr = max(400.0, 2.5 * q50)
    f["frac_pause"] = float(np.mean(x > pause_thr))
    f["frac_fast"] = float(np.mean(x < 40.0))

    after_space = [ikis[i] for i in range(m) if events[i]["k"] == "space"]
    f["space_ratio"] = (float(np.mean(after_space)) / (mean + EPS)) if after_space else 1.0

    # Rhythm entropy over fixed log-spaced bins
    hist = np.zeros(len(ENTROPY_EDGES) + 1)
    for v in ikis:
        b = int(np.searchsorted(np.asarray(ENTROPY_EDGES, dtype=float), v, side="right"))
        hist[min(b, len(hist) - 1)] += 1
    p = hist[hist > 0] / m
    ent = float(-np.sum(p * np.log(p)))
    f["rhythm_entropy"] = ent / math.log(len(hist))

    # Local variability inside 8-key windows
    win = 8
    if m >= win:
        cvs = []
        for i in range(0, m - win + 1, 2):
            w = x[i:i + win]
            wm = w.mean()
            cvs.append(float(w.std() / (wm + EPS)))
        f["local_cv"] = float(np.mean(cvs))
    else:
        f["local_cv"] = f["cv_iki"]

    # Trend: does the interval drift across the session?
    idx = np.arange(m, dtype=float)
    if m > 2 and x.std() > 0 and idx.std() > 0:
        f["trend_corr"] = float(np.corrcoef(idx, x)[0, 1])
    else:
        f["trend_corr"] = 0.0

    return f


def feature_vector(feats: dict) -> np.ndarray:
    return np.asarray([float(feats[k]) for k in FEATURES], dtype=float)


# ---------------------------------------------------------------------------
# Synthetic generators
# ---------------------------------------------------------------------------
@dataclass
class Session:
    events: list = field(default_factory=list)  # list of (t_ms, key_class)
    pastes: int = 0
    blurs: int = 0
    group: str = ""
    label: int = 0  # 0 human, 1 bot
    bot_type: str = "human"
    user_note: str = ""

    def to_events(self):
        return [{"t": round(t, 2), "k": k} for t, k in self.events]


def _make_word_plan(rng, target_chars: int):
    words, total = [], 0
    while total < target_chars:
        L = int(rng.integers(3, 9))
        words.append(L)
        total += L + 1
    return words


def gen_human_session(rng: np.random.Generator, user: dict) -> Session:
    base = user["base"]
    sigma = user["sigma"]
    theta = user["theta"]
    typo = user["typo"]
    pause_prob = user["pause_prob"]
    pause_mean = user["pause_mean"]
    target = int(rng.integers(35, 85))
    words = _make_word_plan(rng, target)
    blur = rng.random() < 0.10
    blur_word = int(rng.integers(0, max(1, len(words) - 1))) if blur else -1

    events = []
    t = float(rng.uniform(350, 2400))  # first-key latency
    z_prev = float(rng.normal(0, 1))
    for wi, L in enumerate(words):
        for ci in range(L):
            z = theta * z_prev + math.sqrt(max(0.0, 1 - theta * theta)) * float(rng.normal(0, 1))
            z_prev = z
            iki = base * math.exp(sigma * z - 0.5 * sigma * sigma)
            if ci == 0:  # word-start latency: humans restart after the space
                iki *= 1.25
                if rng.random() < pause_prob:
                    iki += float(rng.lognormal(mean=math.log(pause_mean), sigma=0.45))
            iki *= float(rng.uniform(0.85, 1.20))  # bigram difficulty
            if wi == blur_word and ci == 1:
                iki += float(rng.uniform(1200, 3600))  # focus lost / distraction
            iki = max(18.0, iki)
            t += iki
            if rng.random() < typo:  # typo -> backspace -> correct key
                events.append((t, "char"))
                t += float(rng.uniform(110, 420))
                events.append((t, "backspace"))
                t += float(rng.uniform(80, 300))
                events.append((t, "char"))
            else:
                events.append((t, "char"))
        if wi < len(words) - 1:
            t += max(15.0, base * float(rng.lognormal(0.0, 0.35)))
            events.append((t, "space"))
    return Session(events=events, pastes=0, blurs=1 if blur else 0,
                   group=user["id"], label=0, bot_type="human", user_note=user["note"])


def _bot_char_events(rng, target_chars, iki_fn):
    words = _make_word_plan(rng, target_chars)
    events, t = [], float(rng.uniform(150, 900))
    for wi, L in enumerate(words):
        for _ in range(L):
            t += max(5.0, iki_fn(False))
            events.append((t, "char"))
        if wi < len(words) - 1:
            t += max(5.0, iki_fn(True))
            events.append((t, "space"))
    return events


def gen_bot_session(rng, cfg: dict) -> Session:
    typ = cfg["bot_type"]
    target = int(rng.integers(40, 85))
    pastes = 0
    if typ == "A_fixed_period":
        p = cfg["period"]
        ev = _bot_char_events(rng, target, lambda is_space: p)
    elif typ == "B_jitter_uniform":
        b, j = cfg["base"], cfg["jitter"]
        ev = _bot_char_events(rng, target, lambda is_space: b * (1 + rng.uniform(-j, j)))
    elif typ == "C_paste_or_burst":
        if cfg["mode"] == "paste":
            pastes = 1
            n_keys = int(rng.integers(0, 4))
            ev = [(200.0 + i * 60.0, "char") for i in range(n_keys)]
        else:
            p = cfg["period"]
            ev = _bot_char_events(rng, target, lambda is_space: p if not is_space else p * 3)
    elif typ == "D_replay_constant":
        b = cfg["base"]
        ev = _bot_char_events(rng, target, lambda is_space: max(8.0, float(rng.normal(b, 0.05 * b))))
    elif typ == "E_random_uniform":
        lo, hi = cfg["lo"], cfg["hi"]
        ev = _bot_char_events(rng, target, lambda is_space: float(rng.uniform(lo, hi)))
        if rng.random() < 0.5:  # random stray backspaces
            pos = int(rng.integers(3, max(4, len(ev) - 2)))
            t_b = ev[pos][0] + float(rng.uniform(20, 120))
            ev.insert(pos + 1, (t_b, "backspace"))
    else:
        raise ValueError(typ)
    return Session(events=ev, pastes=pastes, blurs=0, group=cfg["id"], label=1, bot_type=typ)


def build_dataset(seed: int = 20261223, n_users: int = 60, sessions_per_user: int = 25):
    rng = np.random.default_rng(seed)
    humans, users_meta = [], []
    for u in range(n_users):
        # Wide spread of real-world typing styles, including slow / hesitant typists
        base = float(np.exp(rng.uniform(math.log(75), math.log(290))))
        note = "slow-typist" if base > 220 else ("fast-typist" if base < 95 else "regular")
        user = {
            "id": f"user_{u:02d}",
            "base": base,
            "sigma": float(rng.uniform(0.14, 0.44)),
            "theta": float(rng.uniform(0.0, 0.45)),
            "typo": float(rng.uniform(0.0, 0.055)),
            "pause_prob": float(rng.uniform(0.04, 0.30)),
            "pause_mean": float(rng.uniform(320, 900)),
            "note": note,
        }
        users_meta.append(user)
        for _ in range(sessions_per_user):
            humans.append(gen_human_session(rng, user))

    bot_cfgs = []
    for t in ["A_fixed_period", "B_jitter_uniform", "C_paste_or_burst",
              "D_replay_constant", "E_random_uniform"]:
        for k in range(6):
            cid = f"bot_{t}_{k}"
            if t == "A_fixed_period":
                cfg = {"id": cid, "bot_type": t, "period": float(rng.uniform(100, 260))}
            elif t == "B_jitter_uniform":
                cfg = {"id": cid, "bot_type": t, "base": float(rng.uniform(70, 200)),
                       "jitter": float(rng.uniform(0.08, 0.25))}
            elif t == "C_paste_or_burst":
                cfg = {"id": cid, "bot_type": t,
                       "mode": "paste" if k % 2 == 0 else "burst",
                       "period": float(rng.uniform(15, 45))}
            elif t == "D_replay_constant":
                cfg = {"id": cid, "bot_type": t, "base": float(rng.uniform(110, 230))}
            else:
                lo = float(rng.uniform(25, 60))
                cfg = {"id": cid, "bot_type": t, "lo": lo, "hi": lo * float(rng.uniform(3, 9))}
            bot_cfgs.append(cfg)
    bots = []
    for cfg in bot_cfgs:
        for _ in range(sessions_per_user):
            bots.append(gen_bot_session(rng, cfg))
    return humans, bots, users_meta, bot_cfgs


# ---------------------------------------------------------------------------
# Metrics (numpy only)
# ---------------------------------------------------------------------------
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (step-wise)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(1, int(ys.sum()))
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += float(p) * float(r - prev_r)
        prev_r = float(r)
    return float(ap)


def tpr_at_fpr(y, s, max_fpr=0.01):
    """Choose the lowest threshold whose human FPR is <= max_fpr (ties handled)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    human = np.sort(s[y == 0])
    best = None
    for t in np.unique(human):
        fpr = float(np.mean(human >= t))
        if fpr <= max_fpr + 1e-12:
            best = float(t)
            break
    if best is None:
        best = float(human.max() + 1e-6)
    tpr = float(np.mean(s[y == 1] >= best))
    fpr = float(np.mean(human >= best))
    return tpr, fpr, best


def confusion(y, s, thr):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(s) >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


# ---------------------------------------------------------------------------
# Logistic regression (L2) + GroupKFold
# ---------------------------------------------------------------------------
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    w0 = np.zeros(d + 1)

    def loss_grad(theta):
        w, b = theta[:d], theta[d]
        z = X @ w + b
        # numerically stable log-loss
        logloss = np.mean(np.logaddexp(0, z) - y * z)
        reg = 0.5 * l2 / n * float(w @ w)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        diff = (p - y) / n
        gw = X.T @ diff + (l2 / n) * w
        gb = float(np.sum(diff))
        return logloss + reg, np.concatenate([gw, [gb]])

    res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-12})
    theta = res.x
    return theta[:d], float(theta[d])


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def group_folds(groups: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 0):
    """GroupKFold balanced across classes (a group is never split)."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups.tolist()))
    fold_of = {}
    for cls in (0, 1):
        g_cls = [g for g in uniq if labels[groups == g][0] == cls]
        rng.shuffle(g_cls)
        for i, g in enumerate(g_cls):
            fold_of[g] = i % n_splits
    return np.asarray([fold_of[g] for g in groups], dtype=int)


def rule_baseline_score(feats: dict) -> float:
    """Simple hand-written heuristic (no learning) for comparison."""
    score = 0.0
    if feats["paste_flag"] > 0:
        score += 5.0
    if feats["cv_iki"] < 0.08:
        score += 3.0
    if feats["frac_fast"] > 0.35:
        score += 2.0
    if feats["frac_pause"] < 0.005:
        score += 1.5
    if feats["backspace_rate"] < 0.002 and feats["cv_iki"] < 0.15:
        score += 1.0
    if feats["rhythm_entropy"] < 0.55:
        score += 1.0
    return score


# ---------------------------------------------------------------------------
# Main training / export
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out", type=str, default=str(MODELS_DIR / "m2_bot_model.json"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)

    humans, bots, users_meta, bot_cfgs = build_dataset(seed=args.seed)
    sessions = humans + bots
    print(f"[data] synthetic sessions: {len(humans)} human + {len(bots)} bot = {len(sessions)} "
          f"({len(users_meta)} simulated typists, {len(bot_cfgs)} bot configs)")

    feats_list, X_rows, y_rows, g_rows, bt_rows, notes = [], [], [], [], [], []
    for s in sessions:
        f = extract_features(s.to_events(), s.pastes, s.blurs)
        feats_list.append(f)
        X_rows.append(feature_vector(f))
        y_rows.append(s.label)
        g_rows.append(s.group)
        bt_rows.append(s.bot_type)
        notes.append(s.user_note)
    X = np.vstack(X_rows)
    y = np.asarray(y_rows, dtype=int)
    groups = np.asarray(g_rows)
    bot_types = np.asarray(bt_rows)

    folds = group_folds(groups, y, n_splits=5, seed=args.seed % 9973)
    oof = np.zeros(len(y))
    oof_rule = np.asarray([rule_baseline_score(f) for f in feats_list])
    fold_rows = []
    for k in range(5):
        tr, va = folds != k, folds == k
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd
        w, b = fit_logistic(Xtr, y[tr], l2=1.0)
        oof[va] = sigmoid(Xva @ w + b)
        fold_rows.append({"fold": k, "train": int(tr.sum()), "val": int(va.sum()),
                          "auroc": round(auroc(y[va], oof[va]), 4)})

    tpr1, fpr1, thr1 = tpr_at_fpr(y, oof, max_fpr=0.01)
    # make the deployed threshold the FPR<=1% operating point (safety-first gate)
    thr = float(thr1)
    cm = confusion(y, oof, thr)
    per_bot = {}
    for t in sorted(set(bot_types) - {"human"}):
        mask = bot_types == t
        per_bot[t] = {"n": int(mask.sum()),
                      "recall": round(float(np.mean(oof[mask] >= thr)), 4)}
    slow_mask = np.asarray([n == "slow-typist" for n in notes]) & (y == 0)
    fast_mask = np.asarray([n == "fast-typist" for n in notes]) & (y == 0)
    human_scores = oof[y == 0]
    worst_humans = np.argsort(-oof * (y == 0))[:3]

    metrics = {
        "auroc": round(auroc(y, oof), 4),
        "pr_auc": round(pr_auc(y, oof), 4),
        "tpr_at_fpr_1pct": round(tpr1, 4),
        "fpr_at_threshold": round(fpr1, 4),
        "decision_threshold": round(thr, 6),
        "confusion_at_threshold": cm,
        "per_bot_family_recall_at_threshold": per_bot,
        "human_false_positive_rate_at_threshold": round(float(np.mean(oof[y == 0] >= thr)), 4),
        "slow_typist_false_positive_rate": round(float(np.mean(oof[slow_mask] >= thr)), 4) if slow_mask.any() else None,
        "fast_typist_false_positive_rate": round(float(np.mean(oof[fast_mask] >= thr)), 4) if fast_mask.any() else None,
        "human_score_median": round(float(np.median(human_scores)), 4),
        "bot_score_median": round(float(np.median(oof[y == 1])), 4),
        "rule_baseline": {
            "auroc": round(auroc(y, oof_rule), 4),
            "pr_auc": round(pr_auc(y, oof_rule), 4),
        },
        "folds": fold_rows,
        "validation": "5-fold GroupKFold grouped by simulated typist / bot config (no source spans folds)",
        "data_source": "SYNTHETIC ONLY (not real human play logs) — retrain required before submission",
    }
    print(f"[cv] AUROC={metrics['auroc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
          f"TPR@FPR1%={metrics['tpr_at_fpr_1pct']:.4f}  threshold={thr:.4f}")
    print(f"[cv] confusion@thr TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}")
    print(f"[cv] per-bot recall: {json.dumps(per_bot)}")
    print(f"[cv] rule baseline AUROC={metrics['rule_baseline']['auroc']:.4f}")

    # ---- Final model on all data ----
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    w, b = fit_logistic((X - mu) / sd, y, l2=1.0)

    model = {
        "model": "kibbletype-m2-typing-liveness",
        "version": "1.0.0-mvp-synthetic",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "type": "logistic_regression_l2",
        "link": "sigmoid(bias + sum_i weight_i * (x_i - mean_i) / scale_i)",
        "score_meaning": "p_bot = probability the session was produced by an automated typer",
        "bias": round(float(b), 6),
        "features": [
            {"name": n, "mean": round(float(m), 6), "scale": round(float(s), 6),
             "weight": round(float(wi), 6)}
            for n, m, s, wi in zip(FEATURES, mu, sd, w)
        ],
        "decision_threshold": round(thr, 6),
        "threshold_policy": ("Flag as Suspicious when p_bot >= decision_threshold. The threshold is the "
                             "OOF operating point where synthetic-human false positives stay at or below 1% "
                             "(safety-first: a suspicious session is retried, never shrunk without notice)."),
        "min_events_for_verdict": 10,
        "metrics": metrics,
        "training_data": {
            "human_sessions": len(humans),
            "bot_sessions": len(bots),
            "simulated_typists": len(users_meta),
            "bot_configs": len(bot_cfgs),
            "bot_families": ["A_fixed_period", "B_jitter_uniform", "C_paste_or_burst",
                             "D_replay_constant", "E_random_uniform"],
            "source": "synthetic (numpy Generator seed=%d)" % args.seed,
            "honest_limitation": ("Synthetic data validates the pipeline only. Real players (including "
                                  "children, disabled typists and mobile thumb typists) produce rhythms our "
                                  "generator does not model. Retrain on consented play-test logs before "
                                  "submission; keep the round threshold conservative."),
        },
        "privacy": ("Keystroke CONTENT is never stored or transmitted. Features use only inter-key timing and "
                    "key classes (char / space / backspace / enter / other)."),
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    size_bytes = out_path.stat().st_size
    shutil.copyfile(out_path, WEB_MODELS_DIR / "m2_bot_model.json")
    print(f"[export] {out_path} ({size_bytes} bytes) + web/models/m2_bot_model.json")
    assert size_bytes < 50_000, "model JSON must stay under 50 KB"

    # ---- Metrics JSON + parity samples ----
    (DOCS_DIR / "m2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rng_p = np.random.default_rng(args.seed + 1)
    parity = []
    for s in [humans[0], humans[1], bots[0], bots[len(bots) // 5], bots[-1]]:
        parity.append({
            "label": s.label,
            "bot_type": s.bot_type,
            "note": s.user_note,
            "pastes": s.pastes,
            "blurs": s.blurs,
            "events": s.to_events()[:400],
            "python_features": extract_features(s.to_events(), s.pastes, s.blurs),
        })
    # Re-score parity sessions with the final model for a JS parity check
    pv = []
    for item in parity:
        xv = feature_vector(item["python_features"])
        item["python_p_bot"] = round(float(sigmoid(np.asarray(w) @ ((xv - mu) / sd) + b)), 6)
        pv.append(item)
    (SYNTH_DIR / "m2_parity_samples.json").write_text(json.dumps(pv), encoding="utf-8")
    print(f"[parity] wrote {len(pv)} sample sessions to {SYNTH_DIR / 'm2_parity_samples.json'}")

    # ---- Plot: score distributions + per-bot recall ----
    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            bins = np.linspace(0, 1, 41)
            axes[0].hist(oof[y == 0], bins=bins, alpha=0.6, label="Human (synthetic)", color="#3fa7d6")
            axes[0].hist(oof[y == 1], bins=bins, alpha=0.6, label="Bot (synthetic, 5 families)", color="#ef476f")
            axes[0].axvline(thr, color="black", linestyle="--", label=f"threshold={thr:.3f}")
            axes[0].set_xlabel("p_bot (out-of-fold)")
            axes[0].set_ylabel("sessions")
            axes[0].set_title(f"GroupKFold OOF scores — AUROC {metrics['auroc']:.3f}, TPR@FPR1% {tpr1:.3f}")
            axes[0].legend(fontsize=8)

            names = list(per_bot.keys())
            recalls = [per_bot[t]["recall"] for t in names]
            axes[1].bar(range(len(names)), recalls, color="#6c5ce7")
            axes[1].set_xticks(range(len(names)))
            axes[1].set_xticklabels([n.replace("_", "\n", 1) for n in names], fontsize=8)
            axes[1].set_ylim(0, 1.05)
            axes[1].set_ylabel("recall at threshold")
            axes[1].set_title("Per-bot-family detection (synthetic)")
            for i, r in enumerate(recalls):
                axes[1].text(i, min(r + 0.02, 1.02), f"{r:.2f}", ha="center", fontsize=8)
            fig.tight_layout()
            fig.savefig(DOCS_DIR / "m2_score_distribution.png", dpi=130)
            plt.close(fig)
            print(f"[plot] {DOCS_DIR / 'm2_score_distribution.png'}")
        except Exception as exc:  # pragma: no cover
            print("[plot] skipped:", exc)

    print("[done] M2 training & export complete.")


if __name__ == "__main__":
    main()
