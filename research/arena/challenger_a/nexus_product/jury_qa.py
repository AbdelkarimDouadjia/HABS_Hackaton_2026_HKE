"""Browser acceptance for Nexus Jury mode (/jury). Drives Chromium with Playwright against a RUNNING server.

    python -m physiotrust.server --port 8780                       # synthetic engine
    python research/arena/challenger_a/nexus_product/jury_qa.py http://127.0.0.1:8780 [--video]

Writes jury/JURY_QA_RESULTS.json and jury/screenshots/*.png next to this file (and jury/video/*.webm with --video).
Every check records what was observed; nothing is asserted from memory.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE / "jury"
SHOTS = OUT / "screenshots"
REPO = HERE.parents[3]
TIMING = {"ms", "seconds", "latency", "predict_latency_ms", "fit_seconds"}
results: dict = {"checks": [], "parity": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def check(name, ok, detail=""):
    results["checks"].append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def replay(base, method, path, body):
    req = urllib.request.Request(base + path, data=None if body is None else body.encode(),
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def wait_chip(page, sel, timeout=180000):
    page.wait_for_function(
        f"(()=>{{const c=document.querySelector('{sel}');return c&&/^(Live|Recorded|Engine|Not)/.test(c.textContent)}})()",
        timeout=timeout)
    return page.locator(sel).text_content()


def no_overflow(page):
    return page.evaluate("document.scrollingElement.scrollWidth<=window.innerWidth+1")


def main(base, video):
    SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        # ---------------- desktop, live engine ----------------
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        captured = []

        def on_response(resp):
            if "/api/" in resp.url and resp.request.method in ("GET", "POST"):
                try:
                    body = resp.json()
                except Exception:
                    body = None
                captured.append({"method": resp.request.method, "path": resp.url.split(base, 1)[-1],
                                 "post": resp.request.post_data, "status": resp.status, "body": body})
        page.on("response", on_response)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(base + "/jury")
        page.wait_for_function("document.querySelector('#srcText').textContent.startsWith('Live')", timeout=30000)
        check("live engine label shown", True, page.locator("#srcText").text_content())
        check("persistent synthetic label", page.locator(".synth").is_visible(), page.locator(".synth").text_content())
        wait_chip(page, "#tlChip")
        page.wait_for_timeout(1200)
        page.screenshot(path=str(SHOTS / "d1_scene1_experiment.png"))

        page.keyboard.press("ArrowRight")
        check("focus moves to scene heading", page.evaluate("document.activeElement.tagName") == "H2",
              page.evaluate("document.activeElement.textContent"))
        wait_chip(page, "#s2Chip")
        for b in ("1", "5"):
            page.click(f"#budgets button[data-b='{b}']")
            page.wait_for_timeout(900)
        page.click("#budgets button[data-b='10']")
        page.wait_for_function("document.querySelector('#s2Chip').textContent.includes('budget 10')", timeout=180000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(SHOTS / "d2_scene2_calibration_b10.png"))
        page.click("#budgets button[data-b='5']")
        page.wait_for_timeout(900)
        page.screenshot(path=str(SHOTS / "d2b_scene2_calibration_b5.png"))

        page.keyboard.press("3")
        for m in ("EEG", "ECG", "Respiration", "EDA"):
            page.click(f"#sensors .sensor[data-m='{m}']")
            page.wait_for_function(f"document.querySelector('#s3Chip').textContent.includes('{m} removed')",
                                   timeout=180000)
            off = page.locator(".fcrow.off").count()
            sup = page.locator("#s3Body .kpi b").nth(1).text_content()
            check(f"missing {m}: affected rows marked, support zero", off > 0 and set(sup.split(" / ")) == {"0"},
                  f"{off} rows; support {sup}")
        page.wait_for_timeout(900)
        page.screenshot(path=str(SHOTS / "d3_scene3_missing_EDA.png"))

        page.keyboard.press("4")
        wait_chip(page, "#s4Chip")
        page.wait_for_timeout(1800)
        page.screenshot(path=str(SHOTS / "d4_scene4_uncertainty.png"))
        pred = next(c for c in reversed(captured) if c["path"] == "/api/predict")
        coords = pred["body"]["queries"][0]["coordinates"]
        labels = page.eval_on_selector_all("#s4Body .fcrow", "els=>els.map(e=>e.getAttribute('aria-label'))")
        shown = sum(1 for t, c in coords.items() for lab in labels if f"forecast {c['prediction']:.2f}" in lab)
        check("scene 4 rows display the engine's own predictions", shown == len(coords) == len(labels),
              f"{shown}/{len(coords)} predictions found in {len(labels)} rows")
        marg = page.locator("#mMarg").text_content()
        joint = page.locator("#mJoint").text_content()
        check("E16 meters read from registry", marg == "91.19%" and joint == "52.32%", f"{marg} / {joint}")

        page.keyboard.press("5")
        for cid, expect in (("b5", "INDETERMINATE"), ("b0", "INDETERMINATE"), ("eye", "REFUSED"), ("pre", "REFUSED")):
            page.click(f"#cases .case[data-c='{cid}']")
            page.wait_for_selector("#s5Body .vbadge", timeout=180000)
            badge = page.locator("#s5Body .vbadge").text_content()
            check(f"gateway case {cid} -> {expect}", badge.startswith(expect), badge)
            if cid == "b5":
                page.screenshot(path=str(SHOTS / "d5_scene5_gateway_indeterminate.png"))
            if cid == "eye":
                page.screenshot(path=str(SHOTS / "d5b_scene5_gateway_refused.png"))
        page.fill("#margin", "0.25")
        page.dispatch_event("#margin", "input")
        summary = page.locator("#sSummary").text_content()
        check("sandbox labelled illustrative and computed", "Illustration only" in summary and
              page.locator("#sandbox .chip.ill").is_visible(), summary[:90])

        page.keyboard.press("6")  # focus is on the slider: scene keys must be ignored there
        check("scene keys ignored while a slider has focus", page.locator("#s5").is_visible())
        page.evaluate("document.activeElement.blur()")
        page.keyboard.press("6")
        page.wait_for_function("document.querySelector('#s6Chip').textContent.startsWith('Live')", timeout=60000)
        tags = page.eval_on_selector_all("#evgrid .tag", "els=>els.map(e=>e.textContent)")
        check("registry checks match (17.31%, E16)", sum("matches the live registry" in t for t in tags) == 2, str(tags))
        page.wait_for_timeout(800)
        page.screenshot(path=str(SHOTS / "d6_scene6_evidence.png"), full_page=True)

        # keyboard reset
        page.keyboard.press("r")
        page.wait_for_timeout(500)
        check("R resets to scene 1", page.locator("#s1").is_visible() and page.locator("#s3Body .fcrow").count() == 0)
        for _ in range(40):  # tab until a control (not the page body) holds focus
            page.keyboard.press("Tab")
            if page.evaluate("['BUTTON','A','INPUT'].includes(document.activeElement.tagName)"):
                break
        ring = page.evaluate("getComputedStyle(document.activeElement).outlineStyle+' '+getComputedStyle(document.activeElement).outlineWidth")
        check("visible focus ring on Tab", "solid" in ring and "3px" in ring, ring)
        check("no page script errors (desktop)", not errors, "; ".join(errors)[:300])

        # ---------------- API parity ----------------
        wanted = [("GET", "/api/modes"), ("POST", "/api/mode"), ("POST", "/api/predict"), ("POST", "/api/decide")]
        seen = set()
        for c in captured:
            if (c["method"], c["path"]) not in wanted or c["body"] is None:
                continue
            key = (c["method"], c["path"], c["post"])
            if key in seen:
                continue
            seen.add(key)
            status, direct = replay(base, c["method"], c["path"], c["post"])
            a, b = strip(c["body"]), strip(direct)
            if c["path"] == "/api/modes":
                a, b = a.get("demonstration"), b.get("demonstration")
            label = c["path"] + (" " + json.dumps(json.loads(c["post"]))[:70] if c["post"] and c["path"] == "/api/mode" else "")
            if c["path"] in ("/api/predict", "/api/decide"):
                post = json.loads(c["post"])
                label += f" budget={post.get('budget')} eye={'pupil_level' in json.dumps(post)}"
            results["parity"].append({"scenario": label, "ui_http": c["status"], "direct_http": status,
                                      "identical": a == b and c["status"] == status})
        n_ok = sum(p["identical"] for p in results["parity"])
        check("API parity: UI-received vs direct replay", n_ok == len(results["parity"]) and n_ok >= 10,
              f"{n_ok}/{len(results['parity'])} identical")

        # ---------------- injected failures and hostile strings ----------------
        page2 = ctx.new_page()
        page2.route("**/api/predict", lambda r: r.fulfill(status=500, content_type="application/json",
                                                         body='{"error":"INTERNAL_ERROR"}'))
        page2.route("**/api/decide", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps(
            {"verdict": "<img src=x onerror=window.__x=1>", "reasons": ["<b id=inj>bold</b>"]})))
        page2.goto(base + "/jury#scene-4")
        page2.wait_for_function("document.querySelector('#s4Chip').textContent.startsWith('Engine')", timeout=60000)
        txt = page2.locator("#s4Body").text_content()
        check("HTTP 500 shown as failure, nothing substituted",
              "request failed" in txt and "No forecast or verdict has been substituted" in txt
              and page2.locator("#s4Body .fcrow").count() == 0, page2.locator("#s4Chip").text_content())
        page2.screenshot(path=str(SHOTS / "f1_backend_500_failure.png"))
        page2.keyboard.press("5")
        page2.click("#cases .case[data-c='b5']")
        page2.wait_for_selector("#s5Body .vbadge", timeout=30000)
        badge = page2.locator("#s5Body .vbadge").text_content()
        check("unknown verdict string shown as ENGINE ERROR, not refusal", badge == "ENGINE ERROR", badge)
        check("server strings never parsed as HTML",
              page2.locator("#s5Body img, #inj").count() == 0 and page2.evaluate("window.__x===undefined"))
        page2.unroute("**/api/decide")
        page2.route("**/api/decide", lambda r: r.abort("connectionrefused"))
        page2.click("#cases .case[data-c='b0']")
        page2.wait_for_function("document.querySelector('#s5Chip').textContent.startsWith('Engine')", timeout=30000)
        check("network failure shown as technical failure", "not a scientific refusal" in page2.locator("#s5Body").text_content(),
              page2.locator("#s5Chip").text_content())
        page2.screenshot(path=str(SHOTS / "f2_network_failure.png"))
        page2.close()

        page3 = ctx.new_page()
        page3.route("**/api/health", lambda r: r.abort("connectionrefused"))
        page3.goto(base + "/jury")
        page3.wait_for_selector(".down-card", timeout=30000)
        check("server down: explicit unavailable state", "did not answer" in page3.locator(".down-card").text_content(),
              page3.locator("#srcText").text_content())
        page3.screenshot(path=str(SHOTS / "f3_engine_unavailable.png"))
        page3.click("text=Present recorded evidence")
        wait_chip(page3, "#tlChip")
        check("recorded mode labelled as not live", page3.locator("#srcText").text_content().startswith("Recorded evidence")
              and "not live" in page3.locator("#tlChip").text_content(), page3.locator("#srcText").text_content())
        page3.keyboard.press("4")
        chip = wait_chip(page3, "#s4Chip")
        page3.wait_for_function("document.querySelector('#mMarg').textContent!=='—'", timeout=10000)
        check("recorded scene 4: forecast and E16 meters render, labelled",
              chip.startswith("Recorded") and page3.locator("#s4Body .fcrow").count() == 10
              and page3.locator("#mMarg").text_content() == "91.19%", chip)
        page3.wait_for_timeout(1500)
        page3.screenshot(path=str(SHOTS / "r1_recorded_mode_scene4.png"))
        for k in ("2", "3", "5", "6"):
            page3.keyboard.press(k)
        page3.wait_for_function("document.querySelector('#s6Chip').textContent.startsWith('Recorded')", timeout=10000)
        tags = page3.eval_on_selector_all("#evgrid .tag", "els=>els.map(e=>e.textContent)")
        check("recorded scene 6: registry checks match recorded entries",
              sum("matches the recorded registry" in t for t in tags) == 2, str(tags))
        page3.keyboard.press("3")
        page3.click("#sensors .sensor[data-m='ECG']")
        chip3 = wait_chip(page3, "#s3Chip")
        page3.keyboard.press("5")
        page3.click("#cases .case[data-c='eye']")
        chip5 = wait_chip(page3, "#s5Chip")
        check("recorded scenes 3 and 5 labelled recorded", chip3.startswith("Recorded") and chip5.startswith("Recorded"),
              f"{chip3} | {chip5}")
        page3.close()
        ctx.close()

        # ---------------- offline file:// ----------------
        ctx = browser.new_context(viewport={"width": 1280, "height": 860})
        page = ctx.new_page()
        page.goto((REPO / "physiotrust" / "studio" / "jury.html").resolve().as_uri())
        wait_chip(page, "#tlChip")
        check("file:// opens in labelled recorded mode", page.locator("#srcText").text_content().startswith("Recorded evidence"),
              page.locator("#srcText").text_content())
        ctx.close()

        # ---------------- reduced motion ----------------
        ctx = browser.new_context(viewport={"width": 1280, "height": 860}, reduced_motion="reduce")
        page = ctx.new_page()
        page.goto(base + "/jury")
        wait_chip(page, "#tlChip")
        dur = page.evaluate("getComputedStyle(document.querySelector('#s1')).animationDuration")
        dash = page.evaluate("getComputedStyle(document.querySelector('.wave path')).strokeDashoffset")
        check("prefers-reduced-motion disables animation", dur in ("1e-05s", "0.00001s", "0s") and dash in ("0px", "0"),
              f"scene animation {dur}, waveform dashoffset {dash}")
        ctx.close()
        ctx = browser.new_context(viewport={"width": 1280, "height": 860})
        page = ctx.new_page()
        page.goto(base + "/jury")
        wait_chip(page, "#tlChip")
        page.keyboard.press("m")
        dur = page.evaluate("getComputedStyle(document.querySelector('#s1')).animationDuration")
        check("M toggle reduces motion", page.locator("#calm").get_attribute("aria-pressed") == "true" and dur != "0.55s", dur)
        ctx.close()

        # ---------------- mobile ----------------
        ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        page = ctx.new_page()
        page.goto(base + "/jury")
        wait_chip(page, "#tlChip")
        page.wait_for_timeout(1000)
        ok = [no_overflow(page)]
        page.screenshot(path=str(SHOTS / "m1_scene1.png"), full_page=True)
        page.locator("#next").click()
        wait_chip(page, "#s2Chip")
        page.wait_for_timeout(900)
        ok.append(no_overflow(page))
        page.screenshot(path=str(SHOTS / "m2_scene2.png"), full_page=True)
        page.locator(".step[data-s='5']").click()
        page.click("#cases .case[data-c='eye']")
        page.wait_for_selector("#s5Body .vbadge", timeout=60000)
        ok.append(no_overflow(page))
        page.screenshot(path=str(SHOTS / "m5_scene5.png"), full_page=True)
        page.locator(".step[data-s='6']").click()
        page.wait_for_function("document.querySelector('#s6Chip').textContent.startsWith('Live')", timeout=60000)
        ok.append(no_overflow(page))
        page.screenshot(path=str(SHOTS / "m6_scene6.png"), full_page=True)
        check("mobile 390px: no horizontal overflow on scenes 1, 2, 5, 6", all(ok), str(ok))
        ctx.close()

        # ---------------- tour video ----------------
        if video:
            vdir = OUT / "video"
            vdir.mkdir(exist_ok=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(vdir),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.goto(base + "/jury")
            wait_chip(page, "#tlChip")
            t0 = time.time()
            page.keyboard.press("t")
            page.wait_for_function("document.querySelector('#tour').getAttribute('aria-pressed')==='false'",
                                   timeout=150000, polling=500)
            page.wait_for_timeout(1500)
            secs = round(time.time() - t0, 1)
            vpath = Path(page.video.path())
            ctx.close()
            final = vdir / "nexus_jury_tour.webm"
            if final.exists():
                final.unlink()
            vpath.rename(final)
            results["video"] = {"file": str(final.relative_to(HERE)), "tour_seconds": secs,
                                "bytes": final.stat().st_size,
                                "sha256": hashlib.sha256(final.read_bytes()).hexdigest()}
            check("tour completes within 90-120 s", 90 <= secs <= 120, f"{secs} s, {final.stat().st_size} bytes")
        browser.close()

    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["summary"] = {"passed": sum(c["pass"] for c in results["checks"]), "total": len(results["checks"])}
    (OUT / "JURY_QA_RESULTS.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"]))


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8780", "--video" in sys.argv)
