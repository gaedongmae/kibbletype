#!/usr/bin/env python3
"""
KibbleType — mobile (390 px) UX + keyboard-open layout verification (Playwright).

Checks
------
1. Placeholder "Tap Start, then type here" fits the input (measured, not guessed)
   and the input font is >= 16 px so iOS Safari does not auto-zoom.
2. At 390x844 the cat stage, target sentence and skin strip render in the right
   order (stage -> sprint -> skins) with no horizontal overflow.
3. With a phone keyboard open (viewport 390x500 and 390x430-ish) the cat SVG and
   the target sentence are both inside the viewport at the same time.
4. Tapping Start focuses the input and starts a running sprint on touch.
5. The Board tab on mobile renders 8 rows and the new Type-a-thon pledge card
   with a non-empty 1-click invite preview.
6. Desktop 1440 px: stage + sprint stay side-by-side (grid not broken).

Screenshots go to /workspace/tmp/kibble_mobile_check/.
Usage:  python3 notebooks/verify_mobile_ux.py
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import threading
from pathlib import Path

_WS = Path(__file__).resolve().parents[3]
if (_WS / ".pw" / "browsers").exists():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(_WS / ".pw" / "browsers"))
    _libs = str(_WS / ".pw" / "libs" / "usr" / "lib" / "x86_64-linux-gnu")
    if Path(_libs).exists():
        os.environ["LD_LIBRARY_PATH"] = _libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")

from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SHOTS = _WS / "tmp" / "kibble_mobile_check"
SHOTS.mkdir(parents=True, exist_ok=True)
PORT = 8766
PLACEHOLDER = "Tap Start, then type here"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def serve():
    handler = functools.partial(QuietHandler, directory=str(WEB))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


BOX_JS = """() => {
  const r = s => { const e = document.querySelector(s); if (!e) return null; const b = e.getBoundingClientRect();
    return {top: Math.round(b.top), bottom: Math.round(b.bottom), left: Math.round(b.left), right: Math.round(b.right),
            height: Math.round(b.height), width: Math.round(b.width)}; };
  const input = document.querySelector('#typeInput');
  const cs = getComputedStyle(input);
  const cv = document.createElement('canvas').getContext('2d');
  cv.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  const textW = cv.measureText(input.placeholder).width;
  return {
    catSvg: r('#catSvg'), catStage: r('#catStage'), target: r('#targetText'), input: r('#typeInput'),
    start: r('#btnStart'), stageCard: r('.stage-card'), sprintCard: r('.sprint-card'), skinsCard: r('.skins-card'),
    placeholder: input.placeholder, inputFont: cs.fontSize, inputBoxW: input.clientWidth,
    inputPad: parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight), placeholderTextW: Math.round(textW),
    innerW: window.innerWidth, innerH: window.innerHeight,
    docScrollW: document.documentElement.scrollWidth, docScrollH: document.documentElement.scrollHeight,
  };
}"""


def main():
    httpd = serve()
    url = f"http://127.0.0.1:{PORT}/index.html"
    errors: list[str] = []
    checks: list[dict] = []
    shots: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])

        # ---------- 1/2. mobile 390x844 ----------
        mctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                   is_mobile=True, has_touch=True)
        mpage = mctx.new_page()
        mpage.on("pageerror", lambda e: errors.append(f"mobile pageerror: {e}"))
        mpage.on("console", lambda m: errors.append(f"mobile console.error: {m.text}") if m.type == "error" else None)
        mpage.goto(url, wait_until="networkidle")
        mpage.wait_for_function("() => window.__kibble && window.__kibble.state.model && window.__kibble.state.pets.length > 0")
        mpage.wait_for_timeout(350)
        b = mpage.evaluate(BOX_JS)
        print("[390x844]", json.dumps({k: b[k] for k in ("catSvg", "target", "input", "stageCard", "sprintCard", "skinsCard")}))
        fits = b["placeholder"] == PLACEHOLDER and b["placeholderTextW"] <= b["inputBoxW"] - b["inputPad"]
        checks.append({"check": "mobile_placeholder_fits", "ok": fits, "placeholder": b["placeholder"],
                       "text_w": b["placeholderTextW"], "avail_w": round(b["inputBoxW"] - b["inputPad"]),
                       "input_font": b["inputFont"]})
        checks.append({"check": "mobile_input_font_16px_no_ios_zoom", "ok": parse_float(b["inputFont"]) >= 16,
                       "input_font": b["inputFont"]})
        order_ok = (b["stageCard"]["bottom"] <= b["sprintCard"]["top"] + 1
                    and b["sprintCard"]["bottom"] <= b["skinsCard"]["top"] + 1)
        no_overflow = b["docScrollW"] <= b["innerW"] + 1
        cat_in_view = b["catSvg"]["top"] >= 0 and b["catSvg"]["bottom"] <= 844
        checks.append({"check": "mobile_390_order_stage_sprint_skins_no_overflow",
                       "ok": order_ok and no_overflow and cat_in_view,
                       "stage": b["stageCard"], "sprint": b["sprintCard"], "skins": b["skinsCard"],
                       "docScrollW": b["docScrollW"], "innerW": b["innerW"]})
        shot = SHOTS / "mobile_390x844_full.png"
        mpage.screenshot(path=str(shot), full_page=True)
        shots.append(str(shot))

        # ---------- 4. tap Start on touch -> input focused ----------
        mpage.tap("#btnStart")
        mpage.wait_for_timeout(250)
        st = mpage.evaluate("""() => ({
            running: window.__kibble.state.running,
            inputDisabled: document.querySelector('#typeInput').disabled,
            activeId: document.activeElement ? document.activeElement.id : null,
        })""")
        checks.append({"check": "mobile_tap_start_focuses_input",
                       "ok": st["running"] and not st["inputDisabled"] and st["activeId"] == "typeInput", **st})
        print("[tap Start]", st)
        mpage.tap("#btnReset")
        mpage.wait_for_timeout(150)

        # ---------- 5. board tab + Type-a-thon pledge card on mobile ----------
        mpage.tap("#tabBoard")
        mpage.wait_for_timeout(350)
        board = mpage.evaluate("""() => ({
            rows: document.querySelectorAll('#boardBody tr').length,
            pledgeCard: !!document.querySelector('#pledgeCard'),
            pledgePreview: (document.querySelector('#pledgePreview') || {}).textContent || '',
            inviteBtn: !!document.querySelector('#btnPledgeInvite'),
            boardVisible: !document.querySelector('#view-board').classList.contains('hidden'),
            docScrollW: document.documentElement.scrollWidth,
        })""")
        print("[mobile board]", {k: (v if k != "pledgePreview" else v[:70] + "…") for k, v in board.items()})
        checks.append({"check": "mobile_board_and_typeathon_pledge_card",
                       "ok": board["rows"] == 8 and board["boardVisible"] and board["pledgeCard"] and board["inviteBtn"]
                             and "Type-a-thon" in board["pledgePreview"] and "Simulated" in board["pledgePreview"]
                             and board["docScrollW"] <= 391,
                       "rows": board["rows"], "pledge_card": board["pledgeCard"], "invite_btn": board["inviteBtn"],
                       "docScrollW": board["docScrollW"]})
        shot = SHOTS / "mobile_390x844_board.png"
        mpage.screenshot(path=str(shot), full_page=True)
        shots.append(str(shot))
        mctx.close()

        # ---------- 3. keyboard-open viewports ----------
        kb_results = {}
        for h in (500, 460):
            kctx = browser.new_context(viewport={"width": 390, "height": h}, device_scale_factor=2,
                                       is_mobile=True, has_touch=True)
            kpage = kctx.new_page()
            kpage.on("pageerror", lambda e: errors.append(f"kb pageerror: {e}"))
            kpage.goto(url, wait_until="networkidle")
            kpage.wait_for_function("() => window.__kibble && window.__kibble.state.model")
            kpage.wait_for_timeout(300)
            kb = kpage.evaluate(BOX_JS)
            cat_ok = kb["catSvg"]["top"] >= 0 and kb["catSvg"]["bottom"] <= h
            tgt_ok = kb["target"]["top"] >= 0 and kb["target"]["bottom"] <= h
            kb_results[str(h)] = {"catSvg": kb["catSvg"], "target": kb["target"], "input": kb["input"],
                                  "cat_visible": cat_ok, "target_visible": tgt_ok}
            print(f"[390x{h}]", json.dumps(kb_results[str(h)]))
            if h == 500:
                shot = SHOTS / "mobile_390x500_keyboard_open.png"
                kpage.screenshot(path=str(shot), full_page=False)
                shots.append(str(shot))
            kctx.close()
        checks.append({"check": "mobile_keyboard_open_cat_and_sentence_together_390x500",
                       "ok": kb_results["500"]["cat_visible"] and kb_results["500"]["target_visible"],
                       "viewport": "390x500", **kb_results["500"]})
        checks.append({"check": "mobile_keyboard_open_cat_and_sentence_together_390x460",
                       "ok": kb_results["460"]["cat_visible"] and kb_results["460"]["target_visible"],
                       "viewport": "390x460", **kb_results["460"]})

        # ---------- 6. desktop grid sanity ----------
        dctx = browser.new_context(viewport={"width": 1440, "height": 980}, device_scale_factor=1)
        dpage = dctx.new_page()
        dpage.on("pageerror", lambda e: errors.append(f"desktop pageerror: {e}"))
        dpage.goto(url, wait_until="networkidle")
        dpage.wait_for_function("() => window.__kibble && window.__kibble.state.model")
        dpage.wait_for_timeout(300)
        db = dpage.evaluate(BOX_JS)
        side_by_side = db["stageCard"]["right"] <= db["sprintCard"]["left"] + 1 and db["catSvg"]["width"] > 200
        skins_under_stage = db["skinsCard"]["top"] >= db["stageCard"]["bottom"] - 1
        checks.append({"check": "desktop_1440_arena_grid_intact", "ok": side_by_side and skins_under_stage,
                       "stage": db["stageCard"], "sprint": db["sprintCard"], "skins": db["skinsCard"],
                       "catSvg": db["catSvg"]})
        dctx.close()
        browser.close()

    httpd.shutdown()
    out = {"checks": checks, "screenshots": shots, "console_errors": errors,
           "all_ok": all(c["ok"] for c in checks) and not errors}
    (ROOT / "docs" / "mobile_ux_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== MOBILE UX VERIFY SUMMARY ===")
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"])
    print("console/page errors:", errors)
    print("ALL OK:", out["all_ok"])
    if not out["all_ok"]:
        raise SystemExit(1)


def parse_float(s: str) -> float:
    try:
        return float(str(s).replace("px", "").strip())
    except Exception:
        return 0.0


if __name__ == "__main__":
    main()
