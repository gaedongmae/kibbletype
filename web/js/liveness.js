/* ============================================================================
   KibbleType — M2 typing liveness: browser feature extraction + model scoring
   + demo bot event generators.

   Privacy rule: key CONTENT is never stored or sent. Events keep only
     { t: ms since session start, k: 'char' | 'space' | 'backspace' | 'enter' | 'other' }
   Session metadata keeps only counters (paste events, focus-blur events).

   The feature formulas below are a line-by-line mirror of
   notebooks/m2_typing_liveness.py (verified by a JS<->Python parity test).
   ========================================================================== */

export const FEATURE_NAMES = [
  "log_n_keys", "log_mean_iki", "log_std_iki", "cv_iki", "iqr_ratio",
  "p95_p50_ratio", "p5_p50_ratio", "skew_log_iki", "autocorr_lag1",
  "frac_pause", "frac_fast", "log_min_iki", "space_ratio", "backspace_rate",
  "frac_char", "rhythm_entropy", "local_cv", "trend_corr", "paste_flag", "blur_flag",
];

export const FEATURE_DEFAULTS = {
  log_n_keys: 0, log_mean_iki: 5, log_std_iki: 4, cv_iki: 0, iqr_ratio: 0,
  p95_p50_ratio: 1, p5_p50_ratio: 1, skew_log_iki: 0, autocorr_lag1: 0,
  frac_pause: 0, frac_fast: 0, log_min_iki: 5, space_ratio: 1, backspace_rate: 0,
  frac_char: 1, rhythm_entropy: 0, local_cv: 0, trend_corr: 0, paste_flag: 0, blur_flag: 0,
};

export const FEATURE_LABELS = {
  log_n_keys: "Keys in session",
  log_mean_iki: "Average gap between keys",
  log_std_iki: "Spread of key gaps",
  cv_iki: "Rhythm variability (CV)",
  iqr_ratio: "Mid-spread / median gap",
  p95_p50_ratio: "Pause tail vs median gap",
  p5_p50_ratio: "Fastest gaps vs median",
  skew_log_iki: "Long-pause skew",
  autocorr_lag1: "Burst / pause alternation",
  frac_pause: "Thinking-pause share",
  frac_fast: "Very-fast gap share",
  log_min_iki: "Fastest gap",
  space_ratio: "Word-start latency",
  backspace_rate: "Backspace / correction rate",
  frac_char: "Letter-key share",
  rhythm_entropy: "Rhythm diversity",
  local_cv: "Local rhythm wobble",
  trend_corr: "Speed drift over time",
  paste_flag: "Paste event",
  blur_flag: "Focus left page",
};

const ENTROPY_EDGES = [0, 30, 60, 100, 150, 220, 320, 500, 800, 1500];
const EPS = 1e-9;

export function quantile(sorted, q) {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/** Extract timing-only features from events [{t, k}] and counters. */
export function extractFeatures(events, pastes = 0, blurs = 0) {
  const f = { ...FEATURE_DEFAULTS };
  const n = events.length;
  f.log_n_keys = Math.log1p(n);
  f.paste_flag = pastes > 0 ? 1 : 0;
  f.blur_flag = blurs > 0 ? 1 : 0;
  if (n === 0) return f;

  const counts = { char: 0, space: 0, backspace: 0, enter: 0, other: 0 };
  for (const e of events) {
    if (counts[e.k] !== undefined) counts[e.k] += 1; else counts.other += 1;
  }
  f.backspace_rate = counts.backspace / n;
  f.frac_char = counts.char / n;
  if (n < 2) return f;

  const ikis = [];
  for (let i = 0; i < n - 1; i++) ikis.push(Math.max(0, events[i + 1].t - events[i].t));
  const m = ikis.length;
  let sum = 0;
  for (const v of ikis) sum += v;
  const mean = sum / m;
  let vsum = 0;
  for (const v of ikis) vsum += (v - mean) * (v - mean);
  const std = Math.sqrt(vsum / m); // population std (ddof=0), same as numpy

  const sx = ikis.slice().sort((a, b) => a - b);
  const q5 = quantile(sx, 0.05), q25 = quantile(sx, 0.25), q50 = quantile(sx, 0.5);
  const q75 = quantile(sx, 0.75), q95 = quantile(sx, 0.95);

  f.log_mean_iki = Math.log(mean + 1);
  f.log_std_iki = Math.log(std + 1);
  f.cv_iki = std / (mean + EPS);
  f.iqr_ratio = (q75 - q25) / (q50 + EPS);
  f.p95_p50_ratio = q95 / (q50 + EPS);
  f.p5_p50_ratio = q5 / (q50 + EPS);

  // skew of log1p(IKI)
  let sumL = 0;
  const logs = ikis.map(v => Math.log1p(v));
  for (const v of logs) sumL += v;
  const ml = sumL / m;
  let varL = 0;
  for (const v of logs) varL += (v - ml) * (v - ml);
  const sl = Math.sqrt(varL / m);
  let m3 = 0;
  for (const v of logs) m3 += (v - ml) ** 3;
  f.skew_log_iki = (m3 / m) / (sl ** 3 + EPS);
  f.log_min_iki = Math.log1p(sx[0]);

  // lag-1 autocorrelation
  let num = 0, den = 0;
  for (let i = 0; i < m; i++) {
    const c = ikis[i] - mean;
    den += c * c;
    if (i < m - 1) num += c * (ikis[i + 1] - mean);
  }
  // note: Python sums centered[:-1]*centered[1:] over m-1 terms; identical to loop above
  f.autocorr_lag1 = num / (den + EPS);

  const pauseThr = Math.max(400, 2.5 * q50);
  let nPause = 0, nFast = 0;
  for (const v of ikis) {
    if (v > pauseThr) nPause++;
    if (v < 40) nFast++;
  }
  f.frac_pause = nPause / m;
  f.frac_fast = nFast / m;

  // mean gap after a space key / overall mean
  let ssSum = 0, ssN = 0;
  for (let i = 0; i < m; i++) {
    if (events[i].k === "space") { ssSum += ikis[i]; ssN++; }
  }
  f.space_ratio = ssN > 0 ? (ssSum / ssN) / (mean + EPS) : 1;

  // rhythm entropy over fixed log-spaced bins (10 bin boundaries -> 11 slots)
  const bins = new Array(ENTROPY_EDGES.length + 1).fill(0);
  for (const v of ikis) {
    let b = 0;
    while (b < ENTROPY_EDGES.length && v >= ENTROPY_EDGES[b]) b++;
    // searchsorted(side='right'): first edge strictly greater than v → index = count(edges <= v)
    bins[Math.min(b, bins.length - 1)]++;
  }
  let ent = 0;
  for (const c of bins) {
    if (c > 0) { const p = c / m; ent -= p * Math.log(p); }
  }
  f.rhythm_entropy = ent / Math.log(bins.length);

  // local CV within 8-key sliding windows (step 2)
  const win = 8;
  if (m >= win) {
    let acc = 0, cnt = 0;
    for (let i = 0; i + win <= m; i += 2) {
      let wm = 0;
      for (let j = i; j < i + win; j++) wm += ikis[j];
      wm /= win;
      let wv = 0;
      for (let j = i; j < i + win; j++) wv += (ikis[j] - wm) ** 2;
      const ws = Math.sqrt(wv / win);
      acc += ws / (wm + EPS); cnt++;
    }
    f.local_cv = cnt > 0 ? acc / cnt : f.cv_iki;
  } else {
    f.local_cv = f.cv_iki;
  }

  // trend: Pearson corr between key index and IKI
  if (m > 2 && std > 0) {
    const im = (m - 1) / 2;
    let iv = 0;
    for (let i = 0; i < m; i++) iv += (i - im) * (i - im);
    const isd = Math.sqrt(iv / m);
    let cov = 0;
    for (let i = 0; i < m; i++) cov += (i - im) * (ikis[i] - mean);
    cov /= m;
    f.trend_corr = isd > 0 ? cov / (isd * std) : 0;
  } else {
    f.trend_corr = 0;
  }
  return f;
}

export function featureVector(f) {
  return FEATURE_NAMES.map(k => Number(f[k]));
}

/** Load the exported M2 JSON model. */
export async function loadModel(url = "models/m2_bot_model.json") {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`M2 model not found at ${url} (${res.status})`);
  return res.json();
}

/**
 * Score a session in the browser with no server call.
 * Returns verdict + per-feature contributions (for the explainability panel).
 */
export function scoreSession(model, events, { pastes = 0, blurs = 0 } = {}) {
  const feats = extractFeatures(events, pastes, blurs);
  const nKeys = events.length;
  let z = model.bias;
  const contributions = [];
  for (const spec of model.features) {
    const x = Number(feats[spec.name] ?? 0);
    const zs = (x - spec.mean) / (spec.scale || 1);
    const contrib = spec.weight * zs;
    z += contrib;
    contributions.push({ name: spec.name, value: x, contrib });
  }
  const pBot = 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, z))));
  // A paste event is a hard rule: suspicious even with very few keys.
  const insufficient = nKeys < (model.min_events_for_verdict || 10) && pastes === 0;
  const suspicious = pastes > 0 || pBot >= model.decision_threshold;
  let verdict = "verified";
  if (insufficient) verdict = "insufficient";
  else if (suspicious) verdict = "suspicious";
  contributions.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
  return {
    feats,
    pBot,
    verdict,
    confidence: insufficient ? 0 : (1 - pBot),
    threshold: model.decision_threshold,
    contributions,
    nKeys,
  };
}

/* ----------------------------- demo bots ---------------------------------- */
/** Small deterministic PRNG so demo bot runs are reproducible. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Build a synthetic keystroke stream for the demo "Bot simulator".
 * profile:
 *   'mechanical' — constant 130 ms timing, no typos        (family A)
 *   'jitter'     — 70 ms ± 10 ms uniform jitter            (family B)
 *   'paste'      — 3 keys then a paste event               (family C)
 */
export function buildBotEvents(targetText, profile = "mechanical", seed = 7) {
  const rnd = mulberry32(seed);
  const events = [];
  let t = 180;
  const words = targetText.split(" ");
  let lastWordLen = 0, wordIdx = 0;
  let typed = "";
  for (const word of words) {
    lastWordLen = word.length; wordIdx++;
    for (let i = 0; i < word.length; i++) {
      if (profile === "mechanical") t += 130;
      else if (profile === "jitter") t += 70 + (rnd() * 20 - 10);
      else t += 60;
      events.push({ t, k: "char" });
      typed += "•"; // placeholder; the runner reveals characters from targetText
      if (profile === "paste" && events.length >= 3) {
        return { events, pastes: 1, totalText: targetText, finishT: t + 90, profile };
      }
    }
    if (wordIdx < words.length) {
      if (profile === "mechanical") t += 130;
      else if (profile === "jitter") t += 70 + (rnd() * 20 - 10);
      else t += 60;
      events.push({ t, k: "space" });
    }
  }
  return { events, pastes: 0, totalText: targetText, finishT: t + 120, profile };
}
