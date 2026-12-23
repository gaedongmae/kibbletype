#!/usr/bin/env python3
"""
KibbleType MVP — end-to-end local browser verification (Playwright + local static server).

Checks
------
1. Page loads with zero console errors / page errors; M2 model & pets JSON load.
2. JS <-> Python feature parity + score parity on 5 saved synthetic sessions.
3. A real human-like typing sprint driven through the browser keyboard
   (variable delays, pauses, typos+backspace) gets verified and shows a Care Receipt.
4. Bot simulator: mechanical, jitter and paste profiles each get blocked
   (verdict 'suspicious', 0 kibble).
5. Allocation board + sponsor dashboard render and react to the daily-cap slider.
6. Screenshots saved to /workspace/downloads/kibbletype_mvp_*.png (desktop + mobile).

Usage:  python3 notebooks/verify_web_mvp.py
"""
from __future__ import annotations

import functools
import http.server
import json
import math
import os
import random
import socketserver
import threading
import time
from pathlib import Path

# Workspace-local Playwright runtime (headless shell + shared libs live under /workspace/.pw)
_WS = Path(__file__).resolve().parents[3]
if (_WS / ".pw" / "browsers").exists():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(_WS / ".pw" / "browsers"))
    _libs = str(_WS / ".pw" / "libs" / "usr" / "lib" / "x86_64-linux-gnu")
    if Path(_libs).exists():
        os.environ["LD_LIBRARY_PATH"] = _libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")

from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DOWNLOADS = ROOT.parents[1] / "downloads"
PARITY = ROOT / "data" / "synthetic" / "m2_parity_samples.json"
PORT = 8765


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # silence request spam
        pass


def serve():
    handler = functools.partial(QuietHandler, directory=str(WEB))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def human_type(page, target: str, rng: random.Random):
    """Type into the focused input with human-ish timing & occasional typos."""
    base = 158.0
    sigma = 0.32
    words = target.split(" ")
    first = True
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            delay = base * math.exp(sigma * rng.gauss(0, 1) - 0.5 * sigma * sigma)
            delay *= rng.uniform(0.85, 1.2)
            if ci == 0:
                delay *= 1.25
                if rng.random() < 0.22:
                    delay += math.exp(math.log(480) + 0.4 * rng.gauss(0, 1))
            if first:
                delay += 650
                first = False
            time.sleep(max(0.025, delay / 1000.0))
            # occasional typo -> wrong letter, pause, backspace, pause, correct key
            if rng.random() < 0.04 and ci < len(word) - 1:
                wrong = rng.choice("abcdefghijklmnopqrstuvwxyz")
                page.keyboard.type(wrong)
                time.sleep(rng.uniform(0.14, 0.34))
                page.keyboard.press("Backspace")
                time.sleep(rng.uniform(0.10, 0.22))
            page.keyboard.type(ch)
        if wi < len(words) - 1:
            time.sleep(max(0.03, (base * 1.5 * math.exp(0.35 * rng.gauss(0, 1))) / 1000.0))
            page.keyboard.type(" ")


def screenshot(page, name, full_page=True):
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    path = DOWNLOADS / name
    page.screenshot(path=str(path), full_page=full_page)
    return path


def main():
    httpd = serve()
    url = f"http://127.0.0.1:{PORT}/index.html"
    parity_samples = json.loads(PARITY.read_text(encoding="utf-8"))
    results = {"checks": [], "screenshots": []}
    errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        ctx = browser.new_context(viewport={"width": 1440, "height": 980}, device_scale_factor=1,
                                  accept_downloads=True)
        page = ctx.new_page()
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        req_urls = []
        page.on("request", lambda r: req_urls.append(r.url))

        page.goto(url, wait_until="networkidle")
        page.wait_for_function("() => window.__kibble && window.__kibble.state.model && window.__kibble.state.pets.length > 0")
        page.wait_for_timeout(400)

        model_bytes = page.evaluate("() => window.__kibble.state.modelBytes")
        model_info = page.evaluate("() => ({thr: window.__kibble.state.model.decision_threshold, metrics: window.__kibble.state.model.metrics})")
        print(f"[load] M2 model loaded in browser: {model_bytes} bytes; threshold={model_info['thr']}")
        results["checks"].append({"check": "page_load_no_errors", "ok": len(errors) == 0, "errors": list(errors)})
        results["model_bytes"] = model_bytes
        external = [u for u in req_urls if not u.startswith(f"http://127.0.0.1:{PORT}/") and not u.startswith("blob:") and not u.startswith("data:")]
        results["requests"] = sorted(set(req_urls))
        results["checks"].append({"check": "zero_external_requests", "ok": len(external) == 0, "external": external})
        print(f"[privacy] requests made by the page: {len(set(req_urls))} (all local static files); external={external}")
        s1 = screenshot(page, "kibbletype_mvp_1_arena.png")
        results["screenshots"].append(str(s1))
        print("[shot]", s1)

        # ---------- 2. JS <-> Python parity on saved synthetic sessions ----------
        parity = page.evaluate("""(samples) => {
            const K = window.__kibble;
            return samples.map(s => {
                const f = K.extractFeatures(s.events, s.pastes, s.blurs);
                const sc = K.scoreSession(K.state.model, s.events, {pastes: s.pastes, blurs: s.blurs});
                return {feats: f, pBot: sc.pBot, verdict: sc.verdict};
            });
        }""", parity_samples)
        max_feat_diff = 0.0
        max_prob_diff = 0.0
        for sample, got in zip(parity_samples, parity):
            for k, v in sample["python_features"].items():
                d = abs(float(got["feats"][k]) - float(v))
                max_feat_diff = max(max_feat_diff, d)
            max_prob_diff = max(max_prob_diff, abs(float(got["pBot"]) - float(sample["python_p_bot"])))
        print(f"[parity] max feature diff={max_feat_diff:.2e}  max p_bot diff={max_prob_diff:.2e}")
        results["checks"].append({"check": "js_python_feature_parity", "ok": max_feat_diff < 1e-6,
                                  "max_feature_diff": max_feat_diff})
        results["checks"].append({"check": "js_python_score_parity", "ok": max_prob_diff < 1e-5,
                                  "max_prob_diff": max_prob_diff})

        # ---------- 3. Human-like sprint ----------
        rng = random.Random(20261223)
        page.click("#btnStart")
        page.wait_for_timeout(120)
        target = page.evaluate("() => window.__kibble.state.target")
        print(f"[sprint] target ({len(target)} chars): {target}")
        t0 = time.time()
        human_type(page, target, rng)
        page.wait_for_function("() => window.__kibble.state.lastSession && !window.__kibble.state.running", timeout=8000)
        page.wait_for_timeout(500)
        hs = page.evaluate("() => window.__kibble.state.lastSession")
        print(f"[sprint] done in {time.time()-t0:.1f}s -> verdict={hs['verdict']} pBot={hs['pBot']:.4f} "
              f"wpm={hs['wpm']:.1f} acc={hs['acc']:.3f} kibble={hs['kibble']} bowlDays={hs['bowlDays']:.2f} pet={hs['petName']}")
        results["checks"].append({"check": "human_sprint_verified", "ok": hs["verdict"] == "verified" and hs["kibble"] > 0,
                                  "verdict": hs["verdict"], "pBot": hs["pBot"], "wpm": round(hs["wpm"], 1),
                                  "acc": round(hs["acc"], 3), "kibble": hs["kibble"], "pet": hs["petName"]})
        # privacy check: events kept in memory contain ONLY {t, k} — no key characters
        ev_keys = page.evaluate("() => Array.from(new Set(window.__kibble.state.events.flatMap(e => Object.keys(e)))).sort()")
        ev_classes = page.evaluate("() => Array.from(new Set(window.__kibble.state.events.map(e => e.k))).sort()")
        results["checks"].append({"check": "events_contain_only_timing_and_key_class",
                                  "ok": ev_keys == ["k", "t"] and set(ev_classes) <= {"char", "space", "backspace", "enter", "other"},
                                  "fields": ev_keys, "classes": ev_classes})
        page.wait_for_timeout(300)

        # receipt PNG download smoke test (real click + download event) — before screenshots
        try:
            page.evaluate("""() => {
              window.__pngSpy = [];
              const oc = HTMLAnchorElement.prototype.click;
              HTMLAnchorElement.prototype.click = function(){ window.__pngSpy.push('anchor:' + this.download); return oc.call(this); };
              const tb = HTMLCanvasElement.prototype.toBlob;
              HTMLCanvasElement.prototype.toBlob = function(cb, ...a){ window.__pngSpy.push('toBlob'); return tb.call(this, (b) => { window.__pngSpy.push('blob:' + (b ? b.size : 'null')); cb(b); }, ...a); };
            }""")
            dl_collected = []
            page.on("download", lambda d: dl_collected.append(d))
            for attempt in range(3):
                page.click("#btnPng", timeout=5000)
                for _ in range(30):
                    if dl_collected:
                        break
                    page.wait_for_timeout(100)
                if dl_collected:
                    break
            spy = page.evaluate("() => window.__pngSpy")
            print("[receipt] PNG spy:", spy)
            if dl_collected:
                fname = dl_collected[0].suggested_filename
                results["checks"].append({"check": "receipt_png_download", "ok": fname.endswith(".png"), "filename": fname})
                print("[receipt] PNG download triggered:", fname)
            else:
                results["checks"].append({"check": "receipt_png_download", "ok": False, "error": "no download event", "spy": spy})
                print("[receipt] PNG download: no download event")
        except Exception as exc:  # pragma: no cover
            results["checks"].append({"check": "receipt_png_download", "ok": False, "error": str(exc)})
            print("[receipt] PNG download failed:", exc)
        page.wait_for_timeout(3400)  # let the toast fade before the screenshot
        s2 = screenshot(page, "kibbletype_mvp_2_receipt_verified.png")
        results["screenshots"].append(str(s2))
        print("[shot]", s2)

        # ---------- 4. Bot simulator: 3 profiles ----------
        bot_results = {}
        for profile in ["mechanical", "jitter", "paste"]:
            page.click("#tabArena")
            page.wait_for_timeout(120)
            page.select_option("#botProfile", profile)
            page.click("#btnBot")
            page.wait_for_function(
                "() => window.__kibble.state.lastSession && window.__kibble.state.lastSession.mode === 'bot' && !window.__kibble.state.running",
                timeout=20000)
            page.wait_for_timeout(250)
            bs = page.evaluate("() => window.__kibble.state.lastSession")
            bot_results[profile] = {"verdict": bs["verdict"], "pBot": round(bs["pBot"], 4), "kibble": bs["kibble"],
                                    "keys": bs["keys"], "pastes": bs["pastes"]}
            print(f"[bot:{profile}] verdict={bs['verdict']} pBot={bs['pBot']:.4f} kibble={bs['kibble']} keys={bs['keys']}")
            if profile == "mechanical":
                page.wait_for_timeout(300)
                s3 = screenshot(page, "kibbletype_mvp_3_bot_blocked.png")
                results["screenshots"].append(str(s3))
                print("[shot]", s3)
        results["checks"].append({"check": "bot_profiles_blocked",
                                  "ok": all(v["verdict"] == "suspicious" and v["kibble"] == 0 for v in bot_results.values()),
                                  "bot_results": bot_results})

        # ---------- 5. Board + sponsor ----------
        page.click("#tabBoard")
        page.wait_for_timeout(400)
        board = page.evaluate("""() => ({
            rows: document.querySelectorAll('#boardBody tr').length,
            pot: document.querySelector('#potVal').textContent,
            allocs: [...document.querySelectorAll('#boardBody .alloc-pill')].map(e => e.textContent.trim()),
            metrics: [...document.querySelectorAll('#sponsorMetrics .sm b')].map(e => e.textContent),
            chartRects: document.querySelectorAll('#allocChart rect').length,
        })""")
        print("[board]", json.dumps(board, ensure_ascii=False))
        results["checks"].append({"check": "board_rendered", "ok": board["rows"] == 8 and board["chartRects"] > 8, "board": board})
        # cap slider interaction
        page.evaluate("""() => { const r = document.querySelector('#capRange'); r.value = 60; r.dispatchEvent(new Event('input', {bubbles:true})); }""")
        page.wait_for_timeout(200)
        pot60 = page.evaluate("() => document.querySelector('#potVal').textContent")
        print("[board] cap slider -> pot:", pot60)
        results["checks"].append({"check": "cap_slider_recalculates", "ok": pot60 == "RM 60.00", "pot": pot60})
        page.evaluate("""() => { const r = document.querySelector('#capRange'); r.value = 30; r.dispatchEvent(new Event('input', {bubbles:true})); }""")
        page.wait_for_timeout(200)
        s4 = screenshot(page, "kibbletype_mvp_4_board_sponsor.png")
        results["screenshots"].append(str(s4))
        print("[shot]", s4)

        ctx.close()

        # ---------- 7. Mobile screenshot ----------
        mctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        mpage = mctx.new_page()
        mpage.on("pageerror", lambda e: errors.append(f"mobile pageerror: {e}"))
        mpage.goto(url, wait_until="networkidle")
        mpage.wait_for_function("() => window.__kibble && window.__kibble.state.model")
        mpage.wait_for_timeout(500)
        s5 = screenshot(mpage, "kibbletype_mvp_5_mobile_arena.png")
        results["screenshots"].append(str(s5))
        print("[shot]", s5)
        mctx.close()
        browser.close()

    httpd.shutdown()
    results["console_errors"] = errors
    results["all_ok"] = all(c["ok"] for c in results["checks"]) and len(errors) == 0
    (ROOT / "docs" / "web_verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== VERIFY SUMMARY ===")
    for c in results["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"])
    print("console/page errors:", errors)
    print("ALL OK:", results["all_ok"])
    if not results["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
