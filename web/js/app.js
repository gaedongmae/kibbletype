/* ============================================================================
   KibbleType MVP — app controller (static site, ES module, no build step).
   ========================================================================== */
import { createCat, SKINS } from "./cat.js";
import {
  loadModel, scoreSession, buildBotEvents, extractFeatures, featureVector,
  FEATURE_LABELS,
} from "./liveness.js";
import { loadRiskModel, scoreRisk } from "./m1_risk.js";

/* ------------------------------ constants -------------------------------- */
const SPRINT_MS = 30_000;
const MIN_KEYS_FOR_VERDICT = 10;
const KIBBLE_PER_BOWL_DAY = 20;      // 20 kibble = 1 day of meals
const DAILY_COST_RM = 4.0;           // assumption: RM 4 / bowl-day
const SPONSOR_RELEASE_RM = 0.20;     // released per verified sprint
const DAILY_USER_SPRINT_CAP = 10;
const PET_DAILY_CAP_SHARE = 0.25;    // max share of today's pot per pet
const RESCUER_CAP_SHARE = 0.40;      // max share of today's pot per rescuer
const DEMO_SEED = { verifiedSessions: 47, blockedBots: 11, reachDevices: 38, kibble: 640 };
const STORAGE_KEY = "kibbletype_mvp_v1";

const SENTENCES = [
  "Every gentle keystroke can become a warm bowl for a waiting cat.",
  "The orange cat taps the keys and dreams of a sunny windowsill.",
  "Little paws make big meals when kind people type together.",
  "A patient cat waits by the door for someone to say hello.",
  "Slow and steady typing still fills the bowl one kibble at a time.",
  "Curiosity leads kittens to keyboards and kindness leads them home.",
  "Purring softly, the tabby watches letters appear on the screen.",
  "One small sprint today could be the start of a new family tomorrow.",
];

// Demo "funded so far" values (bowl-days). Rock & Kopi are already fully funded,
// so today's pool flows to Mochi next — which is why Mochi stars in receipts.
const DEMO_FUNDED_BOWLS = {
  "SIM-003": 203, "SIM-002": 191, "SIM-001": 18.5, "SIM-004": 22.0,
  "SIM-005": 15.5, "SIM-006": 9.0, "SIM-007": 6.0, "SIM-008": 4.5,
};

/* ------------------------------ app state -------------------------------- */
const state = {
  model: null, modelBytes: 0, m1: null, m1Bytes: 0, petsData: null, pets: [], cat: null,
  skinId: "nurung", tab: "arena",
  running: false, botRunning: false, mode: "human",
  target: "", events: [], pastes: 0, blurs: 0,
  startPerf: 0, deadline: 0, raf: 0, sentenceIdx: 0,
  lastSession: null, history: [], dailyCap: 30,
  botPlan: null, lastKeyAt: 0, toastTimer: 0,
};

const $ = (sel) => document.querySelector(sel);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const todayKey = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD local
const fmt = (n, d = 2) => Number(n).toFixed(d);
const escapeHtml = (s) => s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* ------------------------------ boot ------------------------------------- */
async function loadModelWithSize() {
  const res = await fetch("models/m2_bot_model.json", { cache: "no-cache" });
  if (!res.ok) throw new Error("M2 model fetch failed: " + res.status);
  const text = await res.text();
  const bytes = new Blob([text]).size;
  return { model: JSON.parse(text), bytes };
}

/** Prefer the real PetFinder.my profiles (pets_real.json); fall back to the simulated demo set. */
async function loadPetsData() {
  for (const url of ["data/pets_real.json", "data/pets_simulated.json"]) {
    try {
      const res = await fetch(url, { cache: "no-cache" });
      if (res.ok) return await res.json();
    } catch { /* try next */ }
  }
  throw new Error("pets data fetch failed");
}

async function init() {
  try {
    const [m2, m1, petsRes] = await Promise.all([
      loadModelWithSize(),
      loadRiskModel("models/risk_model.json").catch(() => null),
      loadPetsData(),
    ]);
    state.model = m2.model;
    state.modelBytes = m2.bytes;
    state.m1 = m1 ? m1.model : null;
    state.m1Bytes = m1 ? m1.bytes : 0;
    state.petsData = petsRes;
    // M1 long-stay risk is scored IN THE BROWSER from raw profile fields + web/models/risk_model.json.
    // (pets_real.json carries the Python values as python_check; the file values are kept as fallback.)
    state.pets = petsRes.pets.map(p => {
      let risk = p.risk_100d, wait = p.expected_wait_days, budget = p.care_budget_rm, riskSource = "file";
      if (state.m1 && p.raw) {
        try {
          const sc = scoreRisk(state.m1, p.raw);
          risk = sc.risk100d; wait = sc.expectedWaitDays; budget = sc.careBudgetRm; riskSource = "browser";
        } catch (err) { console.warn("M1 browser scoring failed; using file values", err); }
      }
      return {
        ...p,
        risk_100d: risk, expected_wait_days: wait, care_budget_rm: budget,
        funded_bowls: p.funded_bowls_demo ?? DEMO_FUNDED_BOWLS[p.id] ?? 0,
        riskSource,
      };
    }).sort((a, b) => b.risk_100d - a.risk_100d);
  } catch (err) {
    document.body.insertAdjacentHTML("afterbegin",
      `<div style="padding:16px;background:#FDE4E5;color:#7A2A2D;font-weight:700">
        Could not load the local model/data files (${escapeHtml(String(err))}).
        Serve this folder over http (e.g. <code>python3 -m http.server</code>) — browsers block fetch on file://.
      </div>`);
    console.error(err);
    return;
  }

  // restore local state (aggregates only — never keystroke content)
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    if (saved.skinId && SKINS.some(s => s.id === saved.skinId)) state.skinId = saved.skinId;
    if (Array.isArray(saved.history)) state.history = saved.history.slice(-200);
    if (saved.dailyCap) state.dailyCap = saved.dailyCap;
    if (saved.lastSession && state.pets.some(p => p.id === saved.lastSession.petId)) state.lastSession = saved.lastSession;
  } catch { /* ignore */ }

  state.cat = createCat($("#catStage"));
  state.cat.setSkin(state.skinId);
  renderSkins();
  wireEvents();
  resetSprintUI();
  renderModelMeta();
  renderTodayTicker();
  renderBoard();
  renderSponsor();
  renderPledgePreview();
  if (state.lastSession) renderSession(state.lastSession);
  const hashTab = (location.hash || "").replace("#", "");
  setTab(["arena", "receipt", "board"].includes(hashTab) ? hashTab : "arena", false);
  requestAnimationFrame(tick);
  // test/QA hook (also used by notebooks/verify_web_mvp.py)
  window.__kibble = {
    state, extractFeatures, scoreSession, buildBotEvents, featureVector,
    renderSession, setTab, computeAllocation, downloadReceiptPng, buildShareText,
    buildPledgeInvite, scoreRisk,
  };
}

function saveLocal() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      skinId: state.skinId, history: state.history.slice(-200),
      dailyCap: state.dailyCap, lastSession: state.lastSession,
    }));
  } catch { /* storage full / disabled */ }
}

/* ------------------------------ tabs ------------------------------------- */
function setTab(tab, updateHash = true) {
  state.tab = tab;
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("hidden", v.id !== `view-${tab}`));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === tab));
  if (updateHash) history.replaceState(null, "", `#${tab}`);
  if (tab === "board") { renderBoard(); renderSponsor(); }
  window.scrollTo({ top: 0, behavior: "instant" });
}

/* ------------------------------ skins ------------------------------------ */
function renderSkins() {
  const strip = $("#skinStrip");
  strip.innerHTML = SKINS.map(s => `
    <button class="skin-chip ${s.id === state.skinId ? "sel" : ""} ${s.premium ? "premium" : ""}" data-skin="${s.id}" title="${escapeHtml(s.note)}">
      <span class="skin-dot" style="background:${s.colors.fur}"></span>
      <span>${escapeHtml(s.name)} <span style="opacity:.6;font-weight:600">${s.ko}</span></span>
      ${s.premium ? '<span class="lock">🔒</span>' : ""}
    </button>`).join("");
  strip.querySelectorAll(".skin-chip").forEach(btn => {
    btn.addEventListener("click", () => selectSkin(btn.dataset.skin));
  });
  updatePremiumNote();
}
function selectSkin(id) {
  const skin = SKINS.find(s => s.id === id) || SKINS[0];
  state.skinId = skin.id;
  state.cat.setSkin(skin.id);
  document.querySelectorAll(".skin-chip").forEach(b => b.classList.toggle("sel", b.dataset.skin === skin.id));
  updatePremiumNote();
  saveLocal();
}
function updatePremiumNote() {
  const skin = SKINS.find(s => s.id === state.skinId);
  $("#premiumNote").classList.toggle("hidden", !(skin && skin.premium));
}

/* ------------------------------ pet avatars ------------------------------ */
function petAvatarSvg(pet) {
  const ears = pet.species === "cat"
    ? `<path d="M14 27 L10 8 L28 18 Z" fill="${pet.fur}"/><path d="M50 27 L54 8 L36 18 Z" fill="${pet.fur}"/>`
    : `<ellipse cx="11" cy="30" rx="8" ry="15" fill="${pet.accent}"/><ellipse cx="53" cy="30" rx="8" ry="15" fill="${pet.accent}"/>`;
  return `<svg viewBox="0 0 64 64" role="img" aria-label="${escapeHtml(pet.name)} (${pet.simulated ? "simulated" : "real PetFinder.my profile"})">
    <rect width="64" height="64" rx="16" fill="#FFF3E0"/>
    ${ears}
    <ellipse cx="32" cy="37" rx="19" ry="17" fill="${pet.fur}"/>
    <ellipse cx="32" cy="44" rx="9" ry="6" fill="#FFF6E8" opacity=".85"/>
    <circle cx="25" cy="35" r="3.1" fill="#2B2330"/><circle cx="39" cy="35" r="3.1" fill="#2B2330"/>
    <circle cx="24" cy="34" r="1.05" fill="#fff"/><circle cx="38" cy="34" r="1.05" fill="#fff"/>
    <path d="M30 40 q2 -1.6 4 0 q-2 2.6 -4 0Z" fill="#F08A8A"/>
  </svg>`;
}

/* ------------------------------ sprint engine ---------------------------- */
function keyIndexFromKey(key) {
  // Transient: only to pick a keyboard keycap/paw for the animation. Never stored.
  if (!key) return 0;
  if (key === " ") return 4;
  const c = key.toUpperCase().charCodeAt(0);
  return isNaN(c) ? 0 : c % 10;
}
function classifyKey(e) {
  const k = e.key;
  if (k === " ") return "space";
  if (k === "Backspace") return "backspace";
  if (k === "Enter") return "enter";
  if (k === "Shift" || k === "Control" || k === "Alt" || k === "Meta" || k === "CapsLock" || k === "Tab") return null;
  if (k.length === 1) return "char";
  return "other";
}

function pickSentence() {
  state.sentenceIdx = (state.sentenceIdx + 1) % SENTENCES.length;
  return SENTENCES[state.sentenceIdx];
}

function resetSprintUI() {
  state.running = false; state.botRunning = false; state.botPlan = null;
  cancelAnimationFrame(state.raf);
  state.events = []; state.pastes = 0; state.blurs = 0;
  state.target = pickSentence();
  const input = $("#typeInput");
  input.value = "";
  input.disabled = true;
  $("#timer").textContent = "30.0s";
  $("#timer").classList.remove("low");
  $("#statWpm").textContent = "0";
  $("#statAcc").textContent = "100%";
  $("#statKibble").textContent = "0";
  $("#statKeys").textContent = "0";
  $("#progressFill").style.width = "0%";
  $("#btnStart").disabled = false;
  $("#btnBot").disabled = false;
  $("#typeInput").placeholder = "Tap Start, then type here";
  state.cat.reset();
  state.cat.setMood("idle");
  $("#moodChip").textContent = "😺 Idle";
  $("#liveMoodText").textContent = "Ready when you are.";
  renderTarget();
}

function startSprint(mode = "human") {
  if (state.running) return;
  const input = $("#typeInput");
  state.mode = mode;
  state.running = true;
  state.botRunning = mode === "bot";
  state.events = []; state.pastes = 0; state.blurs = 0;
  state.target = pickSentence();
  state.startPerf = performance.now();
  state.deadline = state.startPerf + SPRINT_MS;
  state.lastKeyAt = state.startPerf;
  input.value = "";
  $("#btnStart").disabled = true;
  $("#btnBot").disabled = true;
  $("#timer").classList.remove("low");
  renderTarget();

  if (mode === "bot") {
    input.disabled = true;
    input.placeholder = "Bot simulator is typing…";
    const profile = $("#botProfile").value;
    state.botPlan = { ...buildBotEvents(state.target, profile, Date.now() % 100000), nextIdx: 0 };
    state.cat.setMood("focus");
    $("#moodChip").textContent = "🤖 Bot typing";
    $("#liveMoodText").textContent = `🤖 Bot simulator (${profile}) is typing…`;
  } else {
    input.disabled = false;
    input.value = "";
    input.focus();
  }
  cancelAnimationFrame(state.raf);
  state.raf = requestAnimationFrame(tick);
}

function tick() {
  if (!state.running) return;
  const now = performance.now();
  const elapsed = now - state.startPerf;
  const left = Math.max(0, SPRINT_MS - elapsed);
  $("#timer").textContent = (left / 1000).toFixed(1) + "s";
  $("#timer").classList.toggle("low", left < 5000);

  if (state.botRunning && state.botPlan) {
    const plan = state.botPlan;
    const input = $("#typeInput");
    while (plan.nextIdx < plan.events.length && plan.events[plan.nextIdx].t <= elapsed) {
      const ev = plan.events[plan.nextIdx++];
      state.events.push({ t: ev.t, k: ev.k });
      state.cat.press(ev.k === "space" ? 4 : (plan.nextIdx * 3) % 10);
      // reveal characters from target for visual progress (content never stored)
      const nKeys = state.events.length;
      input.value = state.target.slice(0, Math.min(state.target.length, nKeys));
      renderTarget();
      updateLiveStats(ev.t);
    }
    if (plan.pastes > 0 && plan.nextIdx >= plan.events.length && elapsed >= plan.finishT) {
      state.pastes = plan.pastes;
      input.value = state.target;
      renderTarget();
      updateLiveStats(elapsed);
      finishSprint("completed");
      return;
    }
    if (plan.nextIdx >= plan.events.length && elapsed >= plan.finishT) {
      finishSprint("completed");
      return;
    }
  }
  if (left <= 0) { finishSprint("time"); return; }
  updateLiveStats(elapsed);
  state.raf = requestAnimationFrame(tick);
}

function currentMetrics(elapsedMs) {
  const target = state.target;
  const val = $("#typeInput").value;
  const len = Math.min(val.length, target.length);
  let correct = 0;
  for (let i = 0; i < len; i++) if (val[i] === target[i]) correct++;
  const elapsed = Math.max(1000, elapsedMs);
  const wpm = (correct / 5) / (elapsed / 60000);
  let forward = 0;
  for (const e of state.events) if (e.k === "char" || e.k === "space") forward++;
  const acc = forward > 0 ? clamp(correct / forward, 0, 1) : 1;
  return { correct, typed: val.length, forward, wpm, acc, elapsed };
}

function kibbleFor(wpm, acc) {
  // 10 base kibble (+ up to 8 bonus for speed & accuracy) -> 1 sprint <= 0.9 bowl-day
  if (acc < 0.5) return 0;
  const base = acc >= 0.85 ? 10 : Math.round(10 * (acc / 0.85));
  const sf = clamp((wpm - 15) / 45, 0, 1);
  const af = clamp((acc - 0.80) / 0.19, 0, 1);
  const bonus = Math.round(8 * sf * af);
  return Math.min(18, base + bonus);
}

function updateLiveStats(elapsedMs = performance.now() - state.startPerf) {
  const m = currentMetrics(elapsedMs);
  $("#statWpm").textContent = String(Math.round(m.wpm));
  $("#statAcc").textContent = Math.round(m.acc * 100) + "%";
  $("#statKibble").textContent = String(kibbleFor(m.wpm, m.acc));
  $("#statKeys").textContent = String(state.events.length);
  $("#progressFill").style.width = clamp((m.typed / Math.max(1, state.target.length)) * 100, 0, 100) + "%";

  if (!state.botRunning || !state.botPlan) {
    let mood = "idle";
    if (m.wpm >= 45) mood = "excited";
    else if (m.wpm >= 25) mood = "happy";
    else if (m.wpm >= 6 || state.events.length > 0 && performance.now() - state.lastKeyAt < 1200) mood = "focus";
    state.cat.setMood(mood);
    const chip = { idle: "😺 Idle", focus: "😼 Focused", happy: "😸 Happy", excited: "😻 Turbo" }[mood];
    $("#moodChip").textContent = chip;
    $("#liveMoodText").textContent = mood === "idle" ? "Ready when you are." : `${chip} — ${Math.round(m.wpm)} WPM · ${Math.round(m.acc * 100)}% accuracy`;
  }
}

function renderTarget() {
  const target = state.target || "";
  const val = $("#typeInput").value || "";
  let html = "";
  for (let i = 0; i < target.length; i++) {
    const ch = escapeHtml(target[i]);
    if (i < val.length) {
      html += val[i] === target[i] ? `<span class="ok">${ch}</span>` : `<span class="bad">${ch}</span>`;
    } else if (i === val.length) {
      html += `<span class="cur">${ch}</span>`;
    } else {
      html += ch;
    }
  }
  $("#targetText").innerHTML = html;
}

function finishSprint(reason) {
  if (!state.running) return;
  state.running = false;
  cancelAnimationFrame(state.raf);
  const now = performance.now();
  const elapsedMs = clamp(now - state.startPerf, 0, SPRINT_MS);
  const input = $("#typeInput");
  input.disabled = true;
  state.botRunning = false;

  const m = currentMetrics(elapsedMs);
  const events = state.events.slice();
  const scored = scoreSession(state.model, events, { pastes: state.pastes, blurs: state.blurs });

  let verdict = scored.verdict;
  let kibble = 0;
  if (verdict === "verified") kibble = kibbleFor(m.wpm, m.acc);
  if (verdict === "insufficient") kibble = 0;
  const bowlDays = kibble / KIBBLE_PER_BOWL_DAY;
  const pet = currentFocusPet();
  const session = {
    date: todayKey(), ts: Date.now(), verdict, pBot: scored.pBot, confidence: scored.confidence,
    wpm: m.wpm, acc: m.acc, elapsedMs, keys: events.length, kibble, bowlDays,
    pastes: state.pastes, blurs: state.blurs, reason,
    petId: pet.id, petName: pet.name,
    receiptId: `KT-${todayKey().replace(/-/g, "")}-${String((state.history.length + 101) % 10000).padStart(4, "0")}`,
    mode: state.mode,
    contributions: scored.contributions.slice(0, 10).map(c => ({ ...c })),
    feats: scored.feats,
  };
  state.lastSession = session;
  state.history.push({
    date: session.date, ts: session.ts, verdict, wpm: Number(m.wpm.toFixed(1)), acc: Number(m.acc.toFixed(3)),
    pBot: Number(scored.pBot.toFixed(4)), kibble, bowlDays, petId: pet.id, receiptId: session.receiptId,
  });
  if (state.history.length > 200) state.history = state.history.slice(-200);

  // add earned bowl-days to the focus pet's funded total (demo, in-memory)
  if (verdict === "verified" && bowlDays > 0) {
    pet.funded_bowls = Number((pet.funded_bowls + bowlDays).toFixed(2));
  }

  $("#btnStart").disabled = false;
  $("#btnBot").disabled = false;
  $("#typeInput").placeholder = "Press Start for another sprint";
  state.cat.setMood(verdict === "verified" ? "happy" : "idle");
  $("#moodChip").textContent = verdict === "verified" ? "😸 Verified!" : (verdict === "suspicious" ? "🙀 Bot-like!" : "😺 Idle");
  $("#liveMoodText").textContent = verdict === "verified"
    ? `Verified! +${kibble} kibble → ${pet.name}`
    : (verdict === "suspicious" ? "Suspicious rhythm — 0 kibble" : "Not enough keys — type at least 10 keys");

  renderTodayTicker();
  renderSession(session);
  saveLocal();
  // show the liveness report + care receipt
  setTab("receipt");
}

function currentFocusPet() {
  // first pet in risk order whose care budget is not fully funded yet
  for (const p of state.pets) {
    if (p.funded_bowls < p.care_budget_rm / DAILY_COST_RM - 0.01) return p;
  }
  return state.pets[0];
}

/* ------------------------------ key/input events ------------------------- */
function wireEvents() {
  const input = $("#typeInput");

  input.addEventListener("keydown", (e) => {
    if (!state.running || state.botRunning) return;
    const cls = classifyKey(e);
    if (!cls) return;
    if (cls === "enter") { e.preventDefault(); return; }
    const t = performance.now() - state.startPerf;
    state.events.push({ t, k: cls });
    state.lastKeyAt = performance.now();
    state.cat.press(keyIndexFromKey(e.key));
    // let the 'input' event fire naturally, then render
  });

  input.addEventListener("input", () => {
    if (!state.running || state.botRunning) return;
    if (input.value.length > state.target.length + 40) input.value = input.value.slice(0, state.target.length + 40);
    renderTarget();
    updateLiveStats();
    if (input.value.length >= state.target.length) finishSprint("completed");
  });

  input.addEventListener("paste", (e) => {
    if (!state.running || state.botRunning) return;
    e.preventDefault();
    state.pastes += 1;
    showToast("📋 Paste blocked — a pasted sprint is marked suspicious and earns 0 kibble. Type it yourself!");
  });

  input.addEventListener("blur", () => {
    if (state.running && !state.botRunning) state.blurs += 1;
  });

  $("#btnStart").addEventListener("click", () => startSprint("human"));
  $("#btnReset").addEventListener("click", () => { if (!state.running) resetSprintUI(); });
  $("#btnBot").addEventListener("click", () => startSprint("bot"));

  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => setTab(t.dataset.tab)));

  $("#btnShare").addEventListener("click", copyShareText);
  $("#btnPng").addEventListener("click", downloadReceiptPng);
  $("#btnPledgeInvite").addEventListener("click", copyPledgeInvite);
  $("#capRange").addEventListener("input", (e) => {
    state.dailyCap = Number(e.target.value);
    $("#capVal").textContent = `RM ${state.dailyCap}`;
    renderBoard(); renderSponsor(); saveLocal();
  });
  watchKeyboard();
}

/* Mobile keyboard: on iOS the layout viewport stays tall while visualViewport
   shrinks. Toggle .kbd-open so CSS can slim the cat stage on phones only. */
function watchKeyboard() {
  const vv = window.visualViewport;
  if (!vv) return;
  const update = () => {
    const shrunk = window.innerWidth <= 600 && (window.innerHeight - vv.height) > 120;
    document.body.classList.toggle("kbd-open", shrunk);
  };
  vv.addEventListener("resize", update);
  window.addEventListener("resize", update);
  update();
}

function showToast(msg) {
  let el = $("#toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "toast";
    el.style.cssText = "position:fixed;left:50%;bottom:24px;transform:translateX(-50%);background:#1E2233;color:#FFF7EA;padding:12px 18px;border-radius:14px;font-weight:700;font-size:.86rem;box-shadow:0 10px 30px rgba(0,0,0,.3);z-index:50;max-width:92vw;text-align:center";
    document.body.appendChild(el);
  }
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { el.style.display = "none"; }, 3200);
}

/* ------------------------------ receipt / report ------------------------- */
function formatFeatureValue(name, v) {
  if (name === "log_mean_iki" || name === "log_std_iki" || name === "log_min_iki") return `${Math.round(Math.expm1(v))} ms`;
  if (name === "log_n_keys") return `${Math.round(Math.expm1(v))} keys`;
  if (["frac_pause", "frac_fast", "backspace_rate", "frac_char", "rhythm_entropy"].includes(name)) return `${Math.round(v * 100)}%`;
  if (["cv_iki", "iqr_ratio", "local_cv", "autocorr_lag1", "skew_log_iki", "trend_corr"].includes(name)) return fmt(v, 2);
  if (["p95_p50_ratio", "p5_p50_ratio", "space_ratio"].includes(name)) return `${fmt(v, 2)}×`;
  if (name === "paste_flag" || name === "blur_flag") return v > 0.5 ? "yes" : "no";
  return fmt(v, 2);
}

function renderModelMeta() {
  $("#modelSize").textContent = `${(state.modelBytes / 1024).toFixed(1)} KB`;
}

function renderSession(s) {
  // ---- empty/body toggles ----
  const showReceipt = !!(s && s.verdict === "verified");
  $("#reportEmpty").classList.toggle("hidden", !!s);
  $("#reportBody").classList.toggle("hidden", !s);
  $("#receiptEmpty").classList.toggle("hidden", showReceipt);
  $("#receiptBody").classList.toggle("hidden", !showReceipt);
  $("#btnShare").disabled = !(s && s.verdict === "verified");
  $("#btnPng").disabled = !(s && s.verdict === "verified");

  if (!s) return;
  // contextual empty state beside the report
  const emptyEl = $("#receiptEmpty");
  if (s.verdict === "suspicious") {
    emptyEl.innerHTML = "🚫 <b>Session blocked by the M2 liveness model</b> — an automated rhythm earns 0 kibble and no care receipt. A real human can tap <b>Reset</b> and type it again.";
  } else if (s.verdict === "insufficient") {
    emptyEl.innerHTML = "Not enough keystrokes to score (need at least 10 keys). Run a full sprint in the <b>Arena</b> to receive your care receipt.";
  } else {
    emptyEl.innerHTML = "Your shareable care receipt appears here after a <b>verified</b> sprint. A suspicious session earns 0 kibble and no receipt.";
  }
  const thr = state.model.decision_threshold;
  const badge = $("#verdictBadge");
  badge.classList.remove("suspicious", "insufficient");
  if (s.verdict === "verified") {
    badge.textContent = "HUMAN VERIFIED ✓";
  } else if (s.verdict === "suspicious") {
    badge.textContent = "SUSPICIOUS — NOT COUNTED";
    badge.classList.add("suspicious");
  } else {
    badge.textContent = "INSUFFICIENT DATA";
    badge.classList.add("insufficient");
  }
  const trust = s.verdict === "insufficient" ? 0 : (1 - s.pBot);
  $("#trustScore").textContent = s.verdict === "insufficient" ? "—" : `${(trust * 100).toFixed(1)}%`;
  $("#pbotVal").textContent = fmt(s.pBot, 4);
  $("#thrVal").textContent = fmt(thr, 3);
  $("#trustMeter").style.width = `${clamp(trust * 100, 0, 100)}%`;
  $("#trustThr").style.left = `${clamp((1 - thr) * 100, 0, 100)}%`;

  $("#reportStats").innerHTML = [
    ["WPM", Math.round(s.wpm)], ["Accuracy", Math.round(s.acc * 100) + "%"],
    ["Time", (s.elapsedMs / 1000).toFixed(1) + "s"], ["Keys", s.keys],
    ["Kibble", "+" + s.kibble], ["Pastes / blurs", `${s.pastes} / ${s.blurs}`],
  ].map(([k, v]) => `<div class="report-stat"><b>${v}</b><span>${k}</span></div>`).join("");

  const top = (s.contributions || []).slice(0, 6);
  const maxAbs = Math.max(0.5, ...top.map(c => Math.abs(c.contrib)));
  $("#contribList").innerHTML = top.map(c => {
    const isBot = c.contrib > 0;
    const w = clamp(Math.abs(c.contrib) / maxAbs, 0, 1) * 50;
    const label = FEATURE_LABELS[c.name] || c.name;
    return `<div class="contrib-row">
      <div class="contrib-name">${escapeHtml(label)}<small>${escapeHtml(c.name)} = ${formatFeatureValue(c.name, c.value)}</small></div>
      <div class="contrib-bar"><i class="${isBot ? "bot" : "human"}" style="width:${w}%"></i></div>
      <div class="contrib-val ${isBot ? "bot" : "human"}">${isBot ? "+" : "−"}${fmt(Math.abs(c.contrib), 2)} ${isBot ? "bot" : "human"}</div>
    </div>`;
  }).join("");

  if (s.verdict !== "verified") return;

  const pet = state.pets.find(p => p.id === s.petId) || state.pets[0];
  $("#receiptAvatar").innerHTML = petAvatarSvg(pet);
  $("#receiptPetName").textContent = pet.name;
  $("#receiptPetSub").textContent = `Long-stay risk ${fmt(pet.risk_100d, 2)} · waiting ${pet.days_waiting} days · ${pet.simulated ? "Simulated profile" : "Real PetFinder.my profile"}`;
  const bowlDays = s.kibble / KIBBLE_PER_BOWL_DAY;
  const dayWord = bowlDays > 1.0001 ? "days" : "day";
  $("#receiptBig").textContent = `${bowlDays >= 1 ? fmt(bowlDays, 2).replace(/0$/, "").replace(/\.$/, "") : fmt(bowlDays, 2)} ${dayWord} of ${pet.name}'s meals`;
  $("#receiptKibble").textContent = `${s.kibble} kibble · 20 kibble = 1 bowl-day ≈ RM 4 food (assumption)`;
  const todayVerified = state.history.filter(h => h.date === todayKey() && h.verdict === "verified").length;
  const releasedToday = Math.min(state.dailyCap, (DEMO_SEED.verifiedSessions + todayVerified) * SPONSOR_RELEASE_RM);
  const dt = new Date(s.ts);
  $("#receiptLines").innerHTML = [
    ["Typing sprint", `${Math.round(s.wpm)} WPM · ${Math.round(s.acc * 100)}% accuracy · ${(s.elapsedMs / 1000).toFixed(1)}s`],
    ["Liveness (M2)", `Human-verified · trust ${(s.confidence * 100).toFixed(1)}% · p(bot) ${fmt(s.pBot, 3)}`],
    ["Kibble → meals", `${s.kibble} kibble → ${fmt(bowlDays, 2)} bowl-day ≈ RM ${fmt(bowlDays * DAILY_COST_RM, 2)} (RM 4/day assumption)`],
    ["Sponsor pool", `RM ${SPONSOR_RELEASE_RM.toFixed(2)} released · RM ${fmt(releasedToday, 2)} / RM ${state.dailyCap} cap today (simulated)`],
    ["M1 routing", `→ ${pet.name} (P 100d+ = ${fmt(pet.risk_100d, 2)}, expected wait ${Math.round(pet.expected_wait_days)} days)`],
    ["Date", dt.toLocaleString("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" })],
  ].map(([k, v]) => `<div class="receipt-line"><span>${escapeHtml(k)}</span><b>${escapeHtml(v)}</b></div>`).join("");
  $("#receiptId").textContent = `Receipt ${s.receiptId} · Simulated amounts · KibbleType MVP`;
}

function buildShareText() {
  const s = state.lastSession;
  if (!s) return "";
  const pet = state.pets.find(p => p.id === s.petId) || state.pets[0];
  const bowlDays = s.kibble / KIBBLE_PER_BOWL_DAY;
  return [
    `🐾 KibbleType Care Receipt (simulated donation · real M1 profile)`,
    `${pet.name} got ${bowlDays.toFixed(2)} day of meals from my verified 30-second typing sprint!`,
    `${Math.round(s.wpm)} WPM · ${Math.round(s.acc * 100)}% accuracy · Human-verified (trust ${(s.confidence * 100).toFixed(1)}%)`,
    `${s.kibble} kibble → ${bowlDays.toFixed(2)} bowl-day · sponsor pool matched RM ${SPONSOR_RELEASE_RM.toFixed(2)} (cap RM ${state.dailyCap}/day)`,
    `${pet.name} · ${pet.simulated ? "simulated profile" : "real PetFinder.my train.csv listing"} · M1 risk P(100d+) ${fmt(pet.risk_100d, 2)}`,
    `Type a bowl. Feed a wait. — KibbleType MVP for PetFinder.my AI Fur Good`,
  ].join("\n");
}

async function copyShareText() {
  const text = buildShareText();
  try {
    await navigator.clipboard.writeText(text);
    showToast("📋 Share text copied — paste it in WhatsApp / X!");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); showToast("📋 Share text copied!"); } catch { showToast("Copy failed — select the text manually."); }
    ta.remove();
  }
}

/* ------------------------------ Type-a-thon (simulated pledges) ---------- */
function buildPledgeInvite() {
  const pet = currentFocusPet();
  return `🐾 Join my KibbleType Type-a-thon: I type 30-second bowls for the shelter pets who wait longest — ${pet.name} has waited ${pet.days_waiting} days. Pledge RM 5–20 per verified sprint and type a bowl with me. Type a bowl. Feed a wait. (Simulated demo)`;
}
function renderPledgePreview() {
  const el = $("#pledgePreview");
  if (el) el.textContent = buildPledgeInvite();
}
async function copyPledgeInvite() {
  const text = buildPledgeInvite();
  try {
    await navigator.clipboard.writeText(text);
    showToast("📋 Type-a-thon invite copied — send it to a friend!");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); showToast("📋 Type-a-thon invite copied!"); } catch { showToast("Copy failed — select the text manually."); }
    ta.remove();
  }
}

function downloadReceiptPng() {
  const s = state.lastSession;
  if (!s || s.verdict !== "verified") return;
  const pet = state.pets.find(p => p.id === s.petId) || state.pets[0];
  const c = $("#receiptCanvas");
  const g = c.getContext("2d");
  const W = c.width, H = c.height;
  const grad = g.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, "#FFFDF8"); grad.addColorStop(1, "#FFF3E0");
  g.fillStyle = grad; g.fillRect(0, 0, W, H);
  // dashed border
  g.strokeStyle = "#E0B77A"; g.lineWidth = 6; g.setLineDash([18, 14]);
  g.strokeRect(36, 36, W - 72, H - 72);
  g.setLineDash([]);
  // header
  g.fillStyle = "#9A6A2A"; g.font = "800 26px system-ui, sans-serif";
  g.fillText("KIBBLETYPE · CARE RECEIPT", 80, 120);
  g.fillStyle = "#8A4B08"; g.font = "700 22px system-ui, sans-serif";
  g.fillText("SIMULATED AMOUNTS", W - 340, 120);
  // pet circle
  g.fillStyle = pet.fur; g.beginPath(); g.arc(150, 260, 70, 0, Math.PI * 2); g.fill();
  g.fillStyle = "#2B2330"; g.beginPath(); g.arc(126, 250, 9, 0, 7); g.arc(174, 250, 9, 0, 7); g.fill();
  g.fillStyle = "#F08A8A"; g.beginPath(); g.arc(150, 276, 8, 0, 7); g.fill();
  g.fillStyle = "#1E2233"; g.font = "900 64px system-ui, sans-serif"; g.fillText(pet.name, 250, 262);
  g.fillStyle = "#4A5068"; g.font = "600 26px system-ui, sans-serif";
  g.fillText(`Long-stay risk ${fmt(pet.risk_100d, 2)} · waiting ${pet.days_waiting} days`, 252, 304);
  // big line
  const bowlDays = s.kibble / KIBBLE_PER_BOWL_DAY;
  g.fillStyle = "#D9772B"; g.font = "900 92px system-ui, sans-serif";
  g.fillText(`${bowlDays >= 1 ? fmt(bowlDays, 2).replace(/0$/, "").replace(/\.$/, "") : fmt(bowlDays, 2)} ${bowlDays > 1.0001 ? "days" : "day"}`, 80, 520);
  g.font = "900 58px system-ui, sans-serif"; g.fillStyle = "#1E2233";
  g.fillText(`of ${pet.name}'s meals`, 80, 600);
  g.fillStyle = "#4A5068"; g.font = "600 28px system-ui, sans-serif";
  g.fillText(`${s.kibble} kibble · 20 kibble = 1 bowl-day ≈ RM 4 food (assumption)`, 80, 656);
  // divider
  g.strokeStyle = "#E0B77A"; g.lineWidth = 2; g.setLineDash([8, 8]);
  g.beginPath(); g.moveTo(80, 700); g.lineTo(W - 80, 700); g.stroke(); g.setLineDash([]);
  const rows = [
    ["Typing sprint", `${Math.round(s.wpm)} WPM · ${Math.round(s.acc * 100)}% accuracy · ${(s.elapsedMs / 1000).toFixed(1)}s`],
    ["Liveness (M2)", `Human-verified · trust ${(s.confidence * 100).toFixed(1)}% · p(bot) ${fmt(s.pBot, 3)}`],
    ["Sponsor pool", `RM ${SPONSOR_RELEASE_RM.toFixed(2)} released · cap RM ${state.dailyCap}/day (simulated)`],
    ["M1 routing", `→ ${pet.name} · P(100d+) ${fmt(pet.risk_100d, 2)} · expected wait ${Math.round(pet.expected_wait_days)}d`],
    ["Receipt", `${s.receiptId}`],
  ];
  let y = 770;
  for (const [k, v] of rows) {
    g.fillStyle = "#7C8299"; g.font = "700 24px system-ui, sans-serif"; g.fillText(k, 80, y);
    g.fillStyle = "#1E2233"; g.font = "700 27px system-ui, sans-serif"; g.fillText(v, 330, y);
    y += 58;
  }
  g.fillStyle = "#7C8299"; g.font = "500 22px system-ui, sans-serif";
  g.fillText("Simulated donation amounts · real M1 profile scored by KibbleType", 80, H - 110);
  g.fillText("Type a bowl. Feed a wait. — PetFinder.my AI Fur Good entry", 80, H - 72);
  c.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `kibbletype_receipt_${s.receiptId}.png`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    showToast("🖼️ Receipt PNG downloaded (simulated amounts).");
  }, "image/png");
}

/* ------------------------------ ticker / board / sponsor ---------------- */
function todayHistory() {
  return state.history.filter(h => h.date === todayKey());
}
function renderTodayTicker() {
  const t = todayHistory();
  const v = t.filter(h => h.verdict === "verified");
  $("#tickerCount").textContent = String(v.length);
  $("#tickerKibble").textContent = String(v.reduce((s, h) => s + (h.kibble || 0), 0));
}

/** Water-filling allocation of today's pot across pets, in risk order. */
function computeAllocation(pets, potRm) {
  const alloc = Object.fromEntries(pets.map(p => [p.id, 0]));
  let remaining = potRm;
  const rescuerUsed = {};
  const petCap = potRm * PET_DAILY_CAP_SHARE;
  const rescuerCap = potRm * RESCUER_CAP_SHARE;
  // iterate in risk order until no more can flow
  let progress = true;
  while (remaining > 0.005 && progress) {
    progress = false;
    for (const p of pets) {
      if (remaining <= 0.005) break;
      const need = Math.max(0, p.care_budget_rm - p.funded_bowls * DAILY_COST_RM);
      const petLeft = petCap - alloc[p.id];
      const resLeft = rescuerCap - (rescuerUsed[p.rescue_group] || 0);
      const give = Math.min(remaining, need, petLeft, resLeft);
      if (give > 0.005) {
        alloc[p.id] += give;
        rescuerUsed[p.rescue_group] = (rescuerUsed[p.rescue_group] || 0) + give;
        remaining -= give;
        progress = true;
      }
    }
  }
  return { alloc, unallocated: remaining };
}

function renderBoard() {
  if (!state.pets.length) return;
  const pot = state.dailyCap;
  const { alloc, unallocated } = computeAllocation(state.pets, pot);
  $("#potVal").textContent = `RM ${fmt(pot, 2)}`;
  $("#potNote").textContent = `Simulated sponsor cap · per-pet daily cap ${Math.round(PET_DAILY_CAP_SHARE * 100)}% · per-rescuer cap ${Math.round(RESCUER_CAP_SHARE * 100)}%`;

  const rows = state.pets.map((p, i) => {
    const budgetDays = p.care_budget_rm / DAILY_COST_RM;
    const fundedPct = clamp((p.funded_bowls / budgetDays) * 100, 0, 100);
    const met = p.funded_bowls >= budgetDays - 0.01;
    const a = alloc[p.id];
    return `<tr class="${i === 0 ? "" : ""}">
      <td>${i + 1}</td>
      <td><div class="pet-cell"><div class="pet-avatar">${petAvatarSvg(p)}</div><div>${escapeHtml(p.name)} ${met ? '<span class="pill pill-model" style="background:#DFF5EF;color:#0F6B60;border-color:#B9E3DC">✓ budget met</span>' : ""}<small>${escapeHtml(p.breed)} · ${p.age_months >= 12 ? Math.round(p.age_months / 12) + " yrs" : p.age_months + " mo"} · waiting ${p.days_waiting}d · expected ${Math.round(p.expected_wait_days)}d · ${p.simulated ? "Simulated" : "Real train.csv row"}</small></div></div></td>
      <td><div class="risk-wrap"><div class="risk-bar"><i style="width:${Math.round(p.risk_100d * 100)}%"></i></div><span class="risk-val">${fmt(p.risk_100d, 2)}</span></div></td>
      <td>RM ${Math.round(p.care_budget_rm)}</td>
      <td><div class="funded-wrap"><div class="funded-bar"><i style="width:${Math.round(fundedPct)}%"></i></div><span>${fmt(p.funded_bowls, 1)}/${Math.round(budgetDays)} bowls · ${Math.round(fundedPct)}%</span></div></td>
      <td>${a > 0.005 ? `<span class="alloc-pill">+ RM ${fmt(a, 2)}</span>` : `<span class="alloc-pill zero">${met ? "met" : "—"}</span>`}</td>
    </tr>`;
  }).join("");
  $("#boardBody").innerHTML = rows;

  const fundedCount = Object.values(alloc).filter(v => v > 0.005).length;
  $("#boardFoot").innerHTML = `Water-filling: pets are ranked by M1 long-stay risk and filled while the pot lasts, with a ${Math.round(PET_DAILY_CAP_SHARE * 100)}% per-pet and ${Math.round(RESCUER_CAP_SHARE * 100)}% per-rescuer daily cap to prevent concentration. <b>${fundedCount} of ${state.pets.length} pets</b> receive from today's RM ${fmt(pot, 2)}; unallocated RM ${fmt(unallocated, 2)} carries to tomorrow. Risk scores come from the real M1 model (PetFinder.my Adoption Prediction <code>train.csv</code> — 14,993 rows, 5,595 rescuers, 5-fold RescuerID-grouped CV) scored in your browser; the 8 profiles are real <code>train.csv</code> listings. Sponsor pool, funding state and receipts remain <b>Simulated</b> demo values.`;
  renderAllocChart(alloc, pot);
  renderM1Meta();
  renderPledgePreview();
}

function renderM1Meta() {
  const el = $("#m1Meta");
  if (!el) return;
  if (!state.m1) { el.textContent = "M1 model file not loaded — showing profile-file fallback scores."; return; }
  const o = (state.m1.metrics && state.m1.metrics.overall_oof) || {};
  const rows = state.m1.metrics && state.m1.metrics.rows ? Number(state.m1.metrics.rows).toLocaleString("en-US") : "14,993";
  const rescuers = state.m1.metrics && state.m1.metrics.rescuers ? Number(state.m1.metrics.rescuers).toLocaleString("en-US") : "5,595";
  el.innerHTML = `M1 in-browser inference · <code>models/risk_model.json</code> ${(state.m1Bytes / 1024).toFixed(1)} KB · trained on ${rows} PetFinder.my rows (${rescuers} rescuers, 5-fold RescuerID-grouped OOF): AUROC <b>${o.auroc_100d}</b> · PR-AUC <b>${o.pr_auc_100d}</b> · Brier <b>${o.brier_100d}</b> · ECE <b>${o.ece_100d}</b> · top-10% long-stay precision <b>${o.top10pct_precision_long_stay}</b> vs ${o.long_stay_rate} base · QWK <b>${o.qwk_speed}</b>`;
}

function renderAllocChart(alloc, pot) {
  const svg = $("#allocChart");
  const pets = state.pets;
  const W = 460, rowH = 25, top = 12, left = 86, maxBar = 300;
  const maxA = Math.max(0.01, ...Object.values(alloc));
  const h = top + pets.length * rowH + 10;
  svg.setAttribute("viewBox", `0 0 ${W} ${Math.max(230, h)}`);
  let out = "";
  pets.forEach((p, i) => {
    const y = top + i * rowH;
    const a = alloc[p.id] || 0;
    const w = maxBar * (a / maxA) * (Math.max(...Object.values(alloc)) ? 1 : 0);
    out += `<text x="${left - 8}" y="${y + 15}" text-anchor="end" font-size="11.5" font-weight="700" fill="#1E2233">${escapeHtml(p.name)}</text>`;
    out += `<rect x="${left}" y="${y + 4}" width="${maxBar}" height="13" rx="6.5" fill="#F0E7D8"/>`;
    if (a > 0.005) out += `<rect x="${left}" y="${y + 4}" width="${Math.max(4, w)}" height="13" rx="6.5" fill="url(#g1)"/>`;
    out += `<text x="${left + maxBar + 8}" y="${y + 15}" font-size="11.5" font-weight="700" fill="${a > 0 ? "#0F6B60" : "#9AA0B4"}">${a > 0.005 ? "RM " + fmt(a, 2) : "—"}</text>`;
  });
  svg.innerHTML = `<defs><linearGradient id="g1" x1="0" x2="1"><stop offset="0" stop-color="#F7AC5A"/><stop offset="1" stop-color="#E5484D"/></linearGradient></defs>${out}`;
}

function renderSponsor() {
  if (!state.pets.length) return;
  const t = todayHistory();
  const localVerified = t.filter(h => h.verdict === "verified").length;
  const localBlocked = t.filter(h => h.verdict === "suspicious").length;
  const localKibble = t.filter(h => h.verdict === "verified").reduce((s, h) => s + (h.kibble || 0), 0);
  const verified = DEMO_SEED.verifiedSessions + localVerified;
  const blocked = DEMO_SEED.blockedBots + localBlocked;
  const kibble = DEMO_SEED.kibble + localKibble;
  const released = Math.min(state.dailyCap, verified * SPONSOR_RELEASE_RM);
  const capLeft = Math.max(0, state.dailyCap - released);
  $("#capVal").textContent = `RM ${state.dailyCap}`;
  $("#sponsorBlurb").textContent = `CSR sponsorship · RM ${SPONSOR_RELEASE_RM.toFixed(2)} released per verified sprint · cap RM ${state.dailyCap}/day`;
  const metrics = [
    [String(verified), "Verified sprints today"],
    [String(blocked), "Bot attempts blocked"],
    [String(kibble), "Kibble distributed"],
    [`RM ${fmt(released, 2)}`, "Pool released today"],
    [`RM ${fmt(capLeft, 2)}`, "Cap remaining"],
    ["$0.00", "Hosting + inference"],
  ];
  $("#sponsorMetrics").innerHTML = metrics.map(([v, l]) => `<div class="sm"><b>${v}</b><span>${l}</span></div>`).join("");
}

/* ------------------------------ debug / tests ---------------------------- */
window.addEventListener("error", (e) => {
  // surface runtime errors in the page for local QA
  const box = document.createElement("div");
  box.style.cssText = "position:fixed;top:0;left:0;right:0;background:#7A2A2D;color:#fff;padding:8px 14px;font:12px monospace;z-index:99";
  box.textContent = "JS error: " + e.message;
  document.body.appendChild(box);
});

init();
