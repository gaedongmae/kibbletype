/* ============================================================================
   KibbleType — typing cat character (inline SVG, zero assets).
   Palette + skin names are adapted from the existing Bongo Cat v27 "냥톡"
   prototype's 10 cat skins (CAT_THEMES), extended with 4 cosmetic premium
   previews. Cosmetic skins never change donation power.
   ========================================================================== */

export const SKINS = [
  { id: "nurung", name: "Orange Tabby", ko: "누렁냥", premium: false, note: "Classic cheese tabby",
    colors: { fur: "#F2A04A", ear: "#F2A04A", earInner: "#F8C4B0", chest: "#FCE6C4", paw: "#FCE6C4", stripe: "#C96A22", eye: "#F8D04C", pupil: "#3A2214", whisker: "#FFF6E6", outline: "#FFF2D9", patch1: "#F2A04A", patch2: "#C96A22" } },
  { id: "kkamang", name: "Void Cat", ko: "까망냥", premium: false, note: "The original video cat",
    colors: { fur: "#26262D", ear: "#26262D", earInner: "#D58C94", chest: "#2F2F39", paw: "#2B2B35", stripe: "#EDE7D8", eye: "#F9CF3A", pupil: "#2E1A12", whisker: "#F8F4E9", outline: "#F1ECE0", patch1: "#26262D", patch2: "#EDE7D8" } },
  { id: "cheese", name: "Cheese Tabby", ko: "치즈냥", premium: false, note: "Warm orange tabby",
    colors: { fur: "#F0A64B", ear: "#F0A64B", earInner: "#F8C9A2", chest: "#FBE3C4", paw: "#F9D3A0", stripe: "#D9832E", eye: "#8ED36B", pupil: "#1E2A16", whisker: "#FFF8EC", outline: "#FFF2D9", patch1: "#F0A64B", patch2: "#D9832E" } },
  { id: "tuxedo", name: "Tuxedo", ko: "턱시도냥", premium: false, note: "Black tie & white gloves",
    colors: { fur: "#232329", ear: "#232329", earInner: "#7A3A44", chest: "#FBF8EF", paw: "#FBF8EF", stripe: "#FBF8EF", eye: "#7FE3D2", pupil: "#101A19", whisker: "#FBF8EF", outline: "#FFFFFF", patch1: "#232329", patch2: "#FBF8EF" } },
  { id: "calico", name: "Calico", ko: "삼색냥", premium: false, note: "Cream, orange & brown patches",
    colors: { fur: "#FCF3E2", ear: "#E8963F", earInner: "#F3A9B2", chest: "#FFF8EC", paw: "#F5CACE", stripe: "#DCBFA0", eye: "#8FCF63", pupil: "#1C2A14", whisker: "#FFF6E4", outline: "#FFF3E0", patch1: "#E8963F", patch2: "#4A3327" } },
  { id: "siamese", name: "Siamese", ko: "샴냥", premium: false, note: "Ivory with chocolate points",
    colors: { fur: "#F7EDDD", ear: "#5C463A", earInner: "#C79A96", chest: "#FFF8EC", paw: "#5C463A", stripe: "#DDCEB8", eye: "#6FA9E6", pupil: "#11202F", whisker: "#FFF6E8", outline: "#FFF4E4", patch1: "#5C463A", patch2: "#8C7464" } },
  { id: "russianblue", name: "Russian Blue", ko: "러시안블루", premium: false, note: "Blue-grey velvet",
    colors: { fur: "#8494A4", ear: "#8494A4", earInner: "#9E7F8D", chest: "#9BAAB8", paw: "#8D9DAC", stripe: "#6C7C8C", eye: "#57C68F", pupil: "#0F1F19", whisker: "#EAF1F6", outline: "#DCE6EE", patch1: "#8494A4", patch2: "#6C7C8C" } },
  { id: "white", name: "Odd-eye White", ko: "흰냥이", premium: false, note: "Snow white, one blue & one amber eye",
    colors: { fur: "#FFFFFF", ear: "#FFFFFF", earInner: "#F8C6CE", chest: "#FFFFFF", paw: "#FFFFFF", stripe: "#EDE7DC", eye: "#8FCDF2", pupil: "#2E2A33", whisker: "#CFC9C0", outline: "#CEC6B8", patch1: "#F1EBE0", patch2: "#FFB3BF" } },
  { id: "greyTabby", name: "Grey Tabby", ko: "회색태비", premium: false, note: "Soft silver stripes",
    colors: { fur: "#9AA3AE", ear: "#9AA3AE", earInner: "#E8A7B0", chest: "#D9DEE4", paw: "#C4CBD3", stripe: "#6B7480", eye: "#F2B84B", pupil: "#2A2416", whisker: "#F7F9FB", outline: "#E3E8ED", patch1: "#9AA3AE", patch2: "#6B7480" } },
  { id: "tortie", name: "Tortoiseshell", ko: "토터쉘냥", premium: false, note: "Dark mottled coat",
    colors: { fur: "#6B4A3A", ear: "#5A3D30", earInner: "#D9A09A", chest: "#8A614D", paw: "#8A614D", stripe: "#3E2A20", eye: "#E8A33D", pupil: "#20140C", whisker: "#F4E4D4", outline: "#D9C0A8", patch1: "#E8963F", patch2: "#2E1F18" } },
  // ---- cosmetic premium previews (Simulated checkout; spending never changes kibble) ----
  { id: "sakura", name: "Sakura", ko: "벚꽃냥", premium: true, note: "Pink petal coat",
    colors: { fur: "#FFD9E2", ear: "#FFC1CF", earInner: "#F7A8B8", chest: "#FFF2F5", paw: "#FFC9D6", stripe: "#F7A8B8", eye: "#F06C8E", pupil: "#3D1420", whisker: "#FFFFFF", outline: "#FFE9EF", patch1: "#FFC1CF", patch2: "#F7A8B8" } },
  { id: "mint", name: "Mint Cat", ko: "민트냥", premium: true, note: "Mint soda cream",
    colors: { fur: "#CFF5E7", ear: "#B4EBD8", earInner: "#F5B7C4", chest: "#EEFBF5", paw: "#B9EFDC", stripe: "#8BD9BE", eye: "#2CB67D", pupil: "#0F2B20", whisker: "#FFFFFF", outline: "#E6FAF3", patch1: "#B4EBD8", patch2: "#8BD9BE" } },
  { id: "midnight", name: "Midnight", ko: "미드나잇", premium: true, note: "Starry navy coat",
    colors: { fur: "#1B2440", ear: "#151C33", earInner: "#6D7BB0", chest: "#27325A", paw: "#232D50", stripe: "#3B4A80", eye: "#FFD166", pupil: "#0B1020", whisker: "#DCE3FF", outline: "#8C9BD8", patch1: "#27325A", patch2: "#3B4A80" } },
  { id: "cloud", name: "Cloud", ko: "구름냥", premium: true, note: "Fluffy sky white",
    colors: { fur: "#F8FAFF", ear: "#EDF2FF", earInner: "#FBCFE8", chest: "#FFFFFF", paw: "#FFFFFF", stripe: "#D8E1F5", eye: "#5AA9F0", pupil: "#1B2A46", whisker: "#C7D2E8", outline: "#C5D0E6", patch1: "#E4EBFA", patch2: "#BFD3F7" } },
];

const KEY_X0 = 78, KEY_W = 20, KEY_GAP = 5, KEY_COUNT = 10, KEY_Y = 197;
function keysMarkup() {
  let out = "";
  for (let i = 0; i < KEY_COUNT; i++) {
    const x = KEY_X0 + i * (KEY_W + KEY_GAP);
    out += `<rect class="keycap" data-key="${i}" x="${x}" y="${KEY_Y}" width="${KEY_W}" height="14" rx="3.5" fill="#4A5380"/>`;
  }
  return out;
}

function catMarkup() {
  return `
  <svg class="cat-svg" id="catSvg" viewBox="0 0 380 260" role="img" aria-label="KibbleType typing cat">
    <ellipse cx="190" cy="246" rx="150" ry="12" fill="#1E2233" opacity=".10"/>
    <!-- tail -->
    <path d="M258 190 q62 8 58 -46 q-3 -30 -28 -28 q-22 2 -16 26 q4 14 18 12" fill="none" stroke="var(--fur)"
          data-part="fur" stroke-width="17" stroke-linecap="round"/>
    <!-- body -->
    <ellipse cx="190" cy="166" rx="84" ry="62" data-part="fur" fill="#F2A04A"/>
    <ellipse cx="190" cy="178" rx="48" ry="40" data-part="chest" fill="#FCE6C4"/>
    <!-- head group -->
    <g class="head">
      <path d="M138 68 L126 22 Q125 15 132 17 L172 42 Z" data-part="ear" fill="#F2A04A" stroke-linejoin="round"/>
      <path d="M242 68 L254 22 Q255 15 248 17 L208 42 Z" data-part="ear" fill="#F2A04A" stroke-linejoin="round"/>
      <path d="M141 58 L135 32 L160 46 Z" data-part="earInner" fill="#F8C4B0"/>
      <path d="M239 58 L245 32 L220 46 Z" data-part="earInner" fill="#F8C4B0"/>
      <ellipse cx="190" cy="102" rx="67" ry="55" data-part="fur" fill="#F2A04A"/>
      <!-- color patches (calico / tortie / siamese mask etc.) -->
      <ellipse cx="158" cy="72" rx="24" ry="20" data-part="patch1" fill="#F2A04A" opacity=".0" class="patch p1"/>
      <ellipse cx="224" cy="70" rx="20" ry="18" data-part="patch2" fill="#C96A22" opacity=".0" class="patch p2"/>
      <!-- tabby forehead stripes -->
      <g class="stripes" opacity=".9">
        <path d="M190 48 v14" data-part="stripe" stroke="#C96A22" stroke-width="5" stroke-linecap="round" fill="none"/>
        <path d="M176 51 l4 12" data-part="stripe" stroke="#C96A22" stroke-width="4.5" stroke-linecap="round" fill="none"/>
        <path d="M204 51 l-4 12" data-part="stripe" stroke="#C96A22" stroke-width="4.5" stroke-linecap="round" fill="none"/>
      </g>

      <!-- faces (shown by data-mood) -->
      <g class="face face-idle">
        <ellipse cx="164" cy="100" rx="13" ry="12" data-part="eye" fill="#F8D04C"/>
        <ellipse cx="216" cy="100" rx="13" ry="12" data-part="eye" fill="#F8D04C"/>
        <ellipse cx="164" cy="102" rx="5.5" ry="7" data-part="pupil" fill="#3A2214"/>
        <ellipse cx="216" cy="102" rx="5.5" ry="7" data-part="pupil" fill="#3A2214"/>
        <path d="M151 95 a13 11 0 0 1 26 0 v-3 a13 13 0 0 0 -26 0 Z" data-part="fur" fill="#F2A04A"/>
        <path d="M203 95 a13 11 0 0 1 26 0 v-3 a13 13 0 0 0 -26 0 Z" data-part="fur" fill="#F2A04A"/>
      </g>
      <g class="face face-focus">
        <ellipse cx="164" cy="98" rx="13.5" ry="14" data-part="eye" fill="#F8D04C"/>
        <ellipse cx="216" cy="98" rx="13.5" ry="14" data-part="eye" fill="#F8D04C"/>
        <circle cx="165" cy="99" r="8" data-part="pupil" fill="#3A2214"/>
        <circle cx="215" cy="99" r="8" data-part="pupil" fill="#3A2214"/>
        <circle cx="160" cy="93" r="3" fill="#FFFFFF"/>
        <circle cx="210" cy="93" r="3" fill="#FFFFFF"/>
      </g>
      <g class="face face-happy">
        <path d="M151 102 q13 -16 26 0" data-part="pupil" stroke="#3A2214" stroke-width="5" stroke-linecap="round" fill="none"/>
        <path d="M203 102 q13 -16 26 0" data-part="pupil" stroke="#3A2214" stroke-width="5" stroke-linecap="round" fill="none"/>
        <path d="M155 100 q9 -10 18 0" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" fill="none" opacity=".5"/>
        <path d="M207 100 q9 -10 18 0" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" fill="none" opacity=".5"/>
      </g>
      <g class="face face-excited">
        <ellipse cx="164" cy="98" rx="14.5" ry="15.5" data-part="eye" fill="#F8D04C"/>
        <ellipse cx="216" cy="98" rx="14.5" ry="15.5" data-part="eye" fill="#F8D04C"/>
        <circle cx="165" cy="99" r="9.5" data-part="pupil" fill="#3A2214"/>
        <circle cx="215" cy="99" r="9.5" data-part="pupil" fill="#3A2214"/>
        <circle cx="159" cy="92" r="3.6" fill="#FFFFFF"/>
        <circle cx="209" cy="92" r="3.6" fill="#FFFFFF"/>
        <circle cx="169" cy="104" r="1.8" fill="#FFFFFF" opacity=".8"/>
        <circle cx="219" cy="104" r="1.8" fill="#FFFFFF" opacity=".8"/>
        <path d="M132 72 l3 7 7 3 -7 3 -3 7 -3 -7 -7 -3 7 -3 Z" fill="#FFE066"/>
        <path d="M246 74 l2.4 5.6 5.6 2.4 -5.6 2.4 -2.4 5.6 -2.4 -5.6 -5.6 -2.4 5.6 -2.4 Z" fill="#FFB703"/>
      </g>

      <!-- nose, mouth, whiskers, blush -->
      <path d="M184 113 q6 -5 12 0 q-6 7 -12 0 Z" fill="#F08A8A"/>
      <path d="M190 119 q-1 7 -10 6 M190 119 q1 7 10 6" stroke="#7A4A3A" stroke-width="3" stroke-linecap="round" fill="none"/>
      <g stroke-width="2.2" stroke-linecap="round" fill="none" class="whiskers">
        <path d="M134 108 l-30 -5" data-part="whisker" stroke="#FFF6E6"/>
        <path d="M134 117 l-30 5" data-part="whisker" stroke="#FFF6E6"/>
        <path d="M246 108 l30 -5" data-part="whisker" stroke="#FFF6E6"/>
        <path d="M246 117 l30 5" data-part="whisker" stroke="#FFF6E6"/>
      </g>
      <ellipse cx="146" cy="120" rx="10" ry="6" fill="#FF8FA3" opacity=".30"/>
      <ellipse cx="234" cy="120" rx="10" ry="6" fill="#FF8FA3" opacity=".30"/>
    </g>

    <!-- desk + keyboard -->
    <rect x="34" y="222" width="312" height="18" rx="9" fill="#E8D8C0"/>
    <rect x="34" y="222" width="312" height="6" rx="3" fill="#F6EBD9"/>
    <rect x="60" y="188" width="260" height="30" rx="11" fill="#2E3350"/>
    <rect x="60" y="188" width="260" height="8" rx="4" fill="#3D4470"/>
    <g class="keys">${keysMarkup()}</g>

    <!-- arms + paws -->
    <g class="paw paw-l" id="pawL">
      <path d="M132 158 Q104 172 100 198" fill="none" data-part="fur" stroke="#F2A04A" stroke-width="30" stroke-linecap="round"/>
      <ellipse cx="99" cy="201" rx="20" ry="13" data-part="paw" fill="#FCE6C4"/>
      <path d="M88 196 v10 M97 194 v12 M106 196 v10" stroke="#00000022" stroke-width="2" stroke-linecap="round"/>
    </g>
    <g class="paw paw-r" id="pawR">
      <path d="M248 158 Q276 172 280 198" fill="none" data-part="fur" stroke="#F2A04A" stroke-width="30" stroke-linecap="round"/>
      <ellipse cx="281" cy="201" rx="20" ry="13" data-part="paw" fill="#FCE6C4"/>
      <path d="M274 196 v10 M283 194 v12 M292 196 v10" stroke="#00000022" stroke-width="2" stroke-linecap="round"/>
    </g>

    <!-- speed lines (excited mood) -->
    <g class="speed" opacity="0">
      <path d="M28 130 l24 0" stroke="#FFB703" stroke-width="5" stroke-linecap="round"/>
      <path d="M16 150 l30 0" stroke="#FFB703" stroke-width="5" stroke-linecap="round"/>
      <path d="M352 130 l-24 0" stroke="#FFB703" stroke-width="5" stroke-linecap="round"/>
      <path d="M364 150 l-30 0" stroke="#FFB703" stroke-width="5" stroke-linecap="round"/>
    </g>
  </svg>`;
}

/**
 * Mount the cat SVG into `container`.
 * Returns controller: { setSkin, setMood, press, reset, skins }.
 */
export function createCat(container) {
  container.innerHTML = catMarkup();
  const svg = container.querySelector("#catSvg");
  const pawL = container.querySelector("#pawL");
  const pawR = container.querySelector("#pawR");
  const keys = [...container.querySelectorAll(".keycap")];
  let skin = SKINS[0];
  let skinCursor = 0;

  function setSkin(skinOrId) {
    skin = typeof skinOrId === "string" ? (SKINS.find(s => s.id === skinOrId) || SKINS[0]) : skinOrId;
    svg.querySelectorAll("[data-part]").forEach(el => {
      const part = el.getAttribute("data-part");
      const c = skin.colors[part];
      if (!c) return;
      const f = el.getAttribute("fill");
      if (f !== null && f !== "none") el.setAttribute("fill", c);
      const s = el.getAttribute("stroke");
      if (s !== null && s !== "none") el.setAttribute("stroke", c);
    });
    // special parts
    svg.style.setProperty("--fur", skin.colors.fur);
    const p1 = svg.querySelector(".p1"), p2 = svg.querySelector(".p2");
    if (p1) {
      const showPatch = ["calico", "tortie", "siamese", "sakura", "midnight", "cloud"].includes(skin.id);
      p1.setAttribute("opacity", showPatch ? (skin.id === "siamese" ? "0.55" : "0.92") : "0");
    }
    if (p2) {
      const showPatch = ["calico", "tortie", "sakura", "midnight", "cloud"].includes(skin.id);
      p2.setAttribute("opacity", showPatch ? "0.88" : "0");
    }
    // stripes stay visible only on tabby-like coats
    const stripes = svg.querySelector(".stripes");
    if (stripes) stripes.setAttribute("opacity", ["nurung", "cheese", "greyTabby", "tortie", "sakura", "mint", "midnight", "cloud"].includes(skin.id) ? "0.9" : "0");
    // eyes: white cat has two different eye colours
    if (skin.id === "white") {
      const eyes = svg.querySelectorAll('[data-part="eye"]');
      eyes.forEach((el, i) => el.setAttribute("fill", i % 2 === 0 ? "#8FCDF2" : "#F0C24E"));
    }
    svg.setAttribute("data-skin", skin.id);
  }

  function setMood(mood) { // idle | focus | happy | excited
    svg.setAttribute("data-mood", mood);
  }

  let pressToggle = 0;
  let releaseTimers = [];
  function press(keyIndex = null) {
    const useLeft = keyIndex != null ? keyIndex < 5 : (pressToggle % 2 === 0);
    pressToggle++;
    const paw = useLeft ? pawL : pawR;
    paw.classList.add("pressed");
    let kc = null;
    if (keyIndex != null) {
      kc = keys[Math.max(0, Math.min(KEY_COUNT - 1, keyIndex))];
    } else {
      kc = keys[Math.floor(Math.random() * KEY_COUNT)];
    }
    if (kc) kc.classList.add("down");
    svg.classList.add("bump");
    const t1 = setTimeout(() => paw.classList.remove("pressed"), 95);
    const t2 = setTimeout(() => { if (kc) kc.classList.remove("down"); }, 95);
    const t3 = setTimeout(() => svg.classList.remove("bump"), 120);
    releaseTimers.push(t1, t2, t3);
    if (releaseTimers.length > 60) releaseTimers = releaseTimers.slice(-30);
  }

  function reset() {
    pawL.classList.remove("pressed"); pawR.classList.remove("pressed");
    keys.forEach(k => k.classList.remove("down"));
    svg.classList.remove("bump");
  }

  setSkin(SKINS[0]);
  setMood("idle");
  return { setSkin, setMood, press, reset, get skin() { return skin; } };
}
