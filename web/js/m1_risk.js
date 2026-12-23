/* ============================================================================
   KibbleType — M1 browser scoring: long-stay risk P(100d+), expected wait,
   care budget. Mirrors notebooks/m1_adoption_risk_pipeline.py (build_features
   + survival_summary) so the static site keeps $0 server inference.
   Supports the compact logistic discrete-time hazard export (4 intervals).
   ========================================================================== */

export async function loadRiskModel(url = "models/risk_model.json") {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error("M1 model fetch failed: " + res.status);
  const text = await res.text();
  return { model: JSON.parse(text), bytes: new Blob([text]).size };
}

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const sigmoid = (z) => 1 / (1 + Math.exp(-clamp(z, -40, 40)));
const num = (v, d = 0) => (v === null || v === undefined || Number.isNaN(Number(v)) ? d : Number(v));

/** Numeric features, exactly the Python pipeline's definitions (leakage-safe). */
function numericFeatures(raw) {
  const ageRaw = raw.Age === null || raw.Age === undefined ? null : Number(raw.Age);
  const age = ageRaw === null ? 0 : clamp(ageRaw, 0, 255);
  const photoAmt = raw.PhotoAmt == null ? 0 : Number(raw.PhotoAmt);
  const fee = raw.Fee == null ? 0 : Number(raw.Fee);
  const quantity = raw.Quantity == null ? 1 : Number(raw.Quantity);
  const descChars = raw.desc_chars == null ? 0 : Number(raw.desc_chars);
  const descWords = raw.desc_words == null ? 0 : Number(raw.desc_words);
  const nColors = [raw.Color1, raw.Color2, raw.Color3].filter((c) => (c == null ? 0 : Number(c)) > 0).length;
  return {
    type_cat: Number(raw.Type) === 2 ? 1 : 0,
    age_log: Math.log1p(age),
    age_missing: ageRaw === null ? 1 : 0,
    has_name: raw.has_name ? 1 : 0,
    photo_amt: photoAmt,
    log_photo: Math.log1p(clamp(photoAmt, 0, Infinity)),
    video_amt: raw.VideoAmt == null ? 0 : Number(raw.VideoAmt),
    fee,
    fee_positive: fee > 0 ? 1 : 0,
    quantity,
    sterilized_yes: Number(raw.Sterilized) === 1 ? 1 : 0,
    vaccinated_yes: Number(raw.Vaccinated) === 1 ? 1 : 0,
    dewormed_yes: Number(raw.Dewormed) === 1 ? 1 : 0,
    health_healthy: Number(raw.Health) === 1 ? 1 : 0,
    health_severe: Number(raw.Health) === 3 ? 1 : 0,
    maturity_size: num(raw.MaturitySize, 0),
    fur_length: num(raw.FurLength, 0),
    pure_breed: num(raw.Breed2, 0) === 0 ? 1 : 0,
    n_colors: nColors,
    log_desc_len: Math.log1p(descChars),
    log_desc_words: Math.log1p(descWords),
    desc_missing: descChars === 0 ? 1 : 0,
  };
}

/** Feature vector ordered exactly like model.feature_names (65 features). */
export function extractRiskFeatures(raw, encoders, featureNames) {
  const numFeats = numericFeatures(raw);
  return featureNames.map((name) => {
    if (Object.prototype.hasOwnProperty.call(numFeats, name)) return numFeats[name];
    if (name.endsWith("=other")) {
      const col = name.slice(0, -6);
      const enc = (encoders[col] || []).map(Number);
      const v = raw[col] == null ? -1 : Number(raw[col]);
      return enc.includes(v) ? 0 : 1;
    }
    const eq = name.indexOf("=");
    if (eq > 0) {
      const col = name.slice(0, eq);
      const val = Number(name.slice(eq + 1));
      const v = raw[col] == null ? -1 : Number(raw[col]);
      return v === val ? 1 : 0;
    }
    throw new Error("Unknown M1 feature: " + name);
  });
}

/** Score one raw PetFinder.my-style profile with the exported M1 logistic hazards. */
export function scoreRisk(model, raw) {
  const names = model.feature_names;
  const x = extractRiskFeatures(raw, model.encoders, names);
  const models = model.hazard_params.models;
  const nT = models.length;
  const widths = model.interval_widths;
  const h = new Array(nT);
  let expectedWaitDays = 0;
  let S = 1;
  for (let t = 0; t < nT; t++) {
    const m = models[t];
    if (m.kind !== "logistic") throw new Error("Browser M1 scorer supports the logistic hazard export only");
    let z = m.bias;
    for (let j = 0; j < names.length; j++) z += m.weight[j] * ((x[j] - m.mean[j]) / m.scale[j]);
    h[t] = sigmoid(z);
    expectedWaitDays += S * widths[t];
    S *= 1 - h[t];
  }
  const risk = S; // S(90) = prod(1 - h_t)
  const tailH = Math.max(Math.min(Math.max(h[nT - 1], 1e-6), 1 - 1e-6), 0.02);
  expectedWaitDays += risk * Math.min(180, 1 / tailH);
  const thresholds = model.class_thresholds_days || [30.63, 45.75, 54.83, 62.64];
  let predClass = 0;
  while (predClass < thresholds.length && expectedWaitDays >= thresholds[predClass]) predClass++;
  const dailyCost = model.daily_cost_rm == null ? 4 : Number(model.daily_cost_rm);
  return {
    risk100d: risk,
    expectedWaitDays,
    careBudgetRm: expectedWaitDays * dailyCost,
    predClass,
    hazards: h,
    features: x,
  };
}
