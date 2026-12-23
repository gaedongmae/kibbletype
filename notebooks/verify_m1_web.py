#!/usr/bin/env python3
"""
KibbleType — real M1 model in the web app: parity + honesty-badge checks (Playwright).

Checks
------
1. Page loads with zero console/page errors and zero external requests.
2. web/models/risk_model.json (trained on the real PetFinder.my train.csv) is
   loaded in the browser together with 8 real profiles from pets_real.json.
3. JS <-> Python parity: browser scoreRisk() reproduces the Python-computed
   risk_100d / expected_wait_days / care_budget_rm for all 8 real profiles.
4. The board ranks real profiles by browser-computed risk and shows real OOF
   metrics (AUROC / PR-AUC / Brier / top-10% precision).
5. Honesty badges: real-data scope is labelled "real" and simulated scope
   (sponsors, payments, pledges, receipts) is labelled "simulated".

Usage:  python3 notebooks/verify_m1_web.py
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
PORT = 8767


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def serve():
    handler = functools.partial(QuietHandler, directory=str(WEB))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main():
    httpd = serve()
    url = f"http://127.0.0.1:{PORT}/index.html"
    errors: list[str] = []
    checks: list[dict] = []
    req_urls: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        ctx = browser.new_context(viewport={"width": 1440, "height": 980}, device_scale_factor=1)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console.error: {m.text}") if m.type == "error" else None)
        page.on("request", lambda r: req_urls.append(r.url))
        page.goto(url, wait_until="networkidle")
        page.wait_for_function("() => window.__kibble && window.__kibble.state.model && window.__kibble.state.pets.length > 0")
        page.wait_for_timeout(400)

        external = [u for u in req_urls if not u.startswith(f"http://127.0.0.1:{PORT}/") and not u.startswith("blob:") and not u.startswith("data:")]
        checks.append({"check": "page_load_zero_errors_zero_external", "ok": not errors and not external,
                       "errors": list(errors), "external": external})

        info = page.evaluate("""() => {
          const K = window.__kibble;
          const pets = K.state.pets.map(p => ({
            id: p.id, name: p.name, simulated: p.simulated, riskSource: p.riskSource,
            risk: p.risk_100d, wait: p.expected_wait_days, budget: p.care_budget_rm,
            py: p.python_check, raw: p.raw,
          }));
          const m1 = K.state.m1;
          const jsCheck = pets.map(p => K.scoreRisk(m1, p.raw));
          return {
            m1Bytes: K.state.m1Bytes, rows: m1.metrics.rows, rescuers: m1.metrics.rescuers,
            oof: m1.metrics.overall_oof, modelVersion: m1.version, source: m1.data_source,
            pets: pets.map((p, i) => ({...p, jsRisk: jsCheck[i].risk100d, jsWait: jsCheck[i].expectedWaitDays, jsBudget: jsCheck[i].careBudgetRm})),
          };
        }""")
        print(f"[m1] bytes={info['m1Bytes']} version={info['modelVersion']} rows={info['rows']} rescuers={info['rescuers']}")
        checks.append({"check": "m1_real_model_loaded", "ok": info["rows"] == 14993 and info["rescuers"] == 5595
                                                          and info["m1Bytes"] > 10000 and info["source"].startswith("PetFinder.my"),
                       "version": info["modelVersion"], "rows": info["rows"], "rescuers": info["rescuers"], "bytes": info["m1Bytes"]})

        pets = info["pets"]
        real_ok = len(pets) == 8 and all(p["simulated"] is False and p["riskSource"] == "browser" for p in pets)
        checks.append({"check": "eight_real_profiles_scored_in_browser", "ok": real_ok,
                       "names": [p["name"] for p in pets], "riskSource": [p["riskSource"] for p in pets]})

        max_risk = max(abs(p["jsRisk"] - p["py"]["risk_100d"]) for p in pets)
        max_wait = max(abs(p["jsWait"] - p["py"]["expected_wait_days"]) for p in pets)
        max_budget = max(abs(p["jsBudget"] - p["py"]["care_budget_rm"]) for p in pets)
        print(f"[parity] max |risk diff|={max_risk:.3e}  max |wait diff|={max_wait:.3e}  max |budget diff|={max_budget:.3e}")
        checks.append({"check": "js_python_m1_parity", "ok": max_risk < 1e-9 and max_wait < 1e-6 and max_budget < 1e-5,
                       "max_risk_diff": max_risk, "max_wait_diff": max_wait, "max_budget_diff": max_budget})

        page.click("#tabBoard")
        page.wait_for_timeout(400)
        board = page.evaluate("""() => ({
          rows: [...document.querySelectorAll('#boardBody tr')].map(tr => tr.querySelector('.pet-cell')?.innerText.split('\\n')[0].trim()),
          risks: [...document.querySelectorAll('#boardBody .risk-val')].map(e => e.textContent),
          m1Meta: document.querySelector('#m1Meta').textContent,
          headPills: [...document.querySelectorAll('.top-pills .pill')].map(e => e.textContent),
          boardPill: document.querySelector('.board-head .pill')?.textContent,
          sponsorPill: document.querySelector('.sponsor-card .pill')?.textContent,
          pledgePill: document.querySelector('#pledgeCard .pill')?.textContent,
          footer: document.querySelector('.footer').innerText,
          boardFoot: document.querySelector('#boardFoot').innerText,
          allocs: [...document.querySelectorAll('#boardBody .alloc-pill')].map(e => e.textContent.trim()),
        })""")
        print("[board] rows:", board["rows"])
        print("[board] risks:", board["risks"])
        print("[board] m1Meta:", board["m1Meta"][:200])
        ranked_ok = board["rows"][0] == pets[0]["name"] and len(board["rows"]) == 8
        meta_ok = all(s in board["m1Meta"] for s in ("0.7226", "0.4883", "0.1767", "0.604"))
        checks.append({"check": "board_ranked_by_browser_m1_with_real_metrics", "ok": ranked_ok and meta_ok,
                       "rows": board["rows"], "risks": board["risks"], "m1Meta": board["m1Meta"]})

        pills = board["headPills"]
        honest = (any("M1 real" in x and "14,993" in x for x in pills)
                  and any("simulated" in x.lower() for x in pills)
                  and "real model" in board["boardPill"].lower()
                  and "test mode" in board["sponsorPill"].lower()
                  and "simulated" in board["pledgePill"].lower()
                  and "Real:" in board["footer"] and "Simulated:" in board["footer"]
                  and "Simulated" in board["boardFoot"])
        checks.append({"check": "honest_real_vs_simulated_badges", "ok": honest,
                       "headPills": pills, "boardPill": board["boardPill"],
                       "sponsorPill": board["sponsorPill"], "pledgePill": board["pledgePill"]})
        ctx.close()
        browser.close()
    httpd.shutdown()

    out = {"checks": checks, "console_errors": errors,
           "all_ok": all(c["ok"] for c in checks) and not errors}
    (ROOT / "docs" / "m1_web_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== M1 WEB VERIFY SUMMARY ===")
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"])
    print("ALL OK:", out["all_ok"])
    if not out["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
