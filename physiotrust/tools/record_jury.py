"""Record the responses the Jury mode needs from a RUNNING PhysioTrust server, for the labelled offline mode.

    python -m physiotrust.server --port 8770          # in another terminal (fits on synthetic data)
    python physiotrust/tools/record_jury.py http://127.0.0.1:8770

Writes physiotrust/studio/jury_recorded.json and inlines the same JSON into physiotrust/studio/jury.html between the
RECORDED markers, so the page also works from file:// without a server. Every value is copied from an actual HTTP
response of the synthetic demonstration engine; nothing is computed or edited here except dropping fields the page
does not display. The page labels these values "Recorded, not live inference".
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1] / "studio"
START, END = "<!--RECORDED-->", "<!--/RECORDED-->"


def call(base, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code, out = r.status, json.load(r)
    except urllib.error.HTTPError as e:
        code, out = e.code, json.load(e)
    return {"http": code, "ms": round((time.perf_counter() - t) * 1000), "body": out}


def compact_predict(o):
    b = o["body"]
    q = b["queries"][0]
    return {"http": o["http"], "ms": o["ms"], "body": {
        "budget": b["budget"], "reliability": b["reliability"], "levels": b["levels"],
        "queries": [{"order": q["order"], "coordinates": q["coordinates"]}],
        "passport": {"limitations": b["passport"]["limitations"]},
        "provenance": {"engine_code_sha256": b["provenance"]["engine_code_sha256"],
                       "fitted_on": b["provenance"]["fitted_on"]}}}


def compact_decide(o):
    b = o["body"]
    return {"http": o["http"], "ms": o["ms"],
            "body": {k: b.get(k) for k in ("schema", "verdict", "reasons", "refusal", "target_decisions")}}


def timeline(req):
    keep = ("order", "start_s", "end_s")
    return {"rest_features": sorted(req.get("rest", {})), "budget": req["budget"],
            "support": [{k: s[k] for k in keep} for s in req["support"]],
            "queries": [{k: s[k] for k in keep} for s in req["queries"]]}


def main(base):
    health = call(base, "/api/health")
    demo = call(base, "/api/demo")["body"]
    case = {c["id"]: c["request"] for c in demo["cases"]}
    eye = next(f["request"] for f in demo["failures"] if f["label"].startswith("Eye"))
    modes = call(base, "/api/modes")["body"]
    ev = {c["id"]: c for c in call(base, "/api/evidence")["body"]["claims"]}
    rec = {
        "schema": "physiotrust.jury_recording/1",
        "captured_at": time.strftime("%Y-%m-%d %H:%M %Z"),
        "note": "Actual responses of the synthetic demonstration engine, recorded for offline presentation. "
                "Not live inference; not participant data.",
        "engine_code_sha256": health["body"]["engine_code_sha256"],
        "fitted_on": health["body"]["fitted_on"],
        "fit_seconds": health["body"]["fit_seconds"],
        "timeline": {"http": 200, "body": timeline(case["A-b5"])},
        "modes_demo": {"http": 200, "body": modes["demonstration"]},
        "mode_b10": call(base, "/api/mode", {"mode": "personal_calibration", "budget": 10}),
        "predict_A_b5": compact_predict(call(base, "/api/predict", case["A-b5"])),
        "decide_A_b5": compact_decide(call(base, "/api/decide", case["A-b5"])),
        "decide_A_b0": compact_decide(call(base, "/api/decide", case["A-b0"])),
        "decide_eye": compact_decide(call(base, "/api/decide", eye)),
        "mode_preonset": call(base, "/api/mode", {"mode": "sequential_preonset"}),
        "evidence": {"http": 200, "body": {k: ev[k] for k in ("PRED-AVAIL-BUDGET", "HABS-E16-SPLIT-CONFORMAL")
                                           if k in ev}},
    }
    for m in ("EEG", "ECG", "EDA", "Respiration"):
        rec[f"missing_{m}"] = call(base, "/api/mode", {"mode": "missing_measurement", "missing_modality": m})
    text = json.dumps(rec, indent=1, allow_nan=False)
    (STUDIO / "jury_recorded.json").write_text(text + "\n", encoding="utf-8")
    page = (STUDIO / "jury.html").read_text(encoding="utf-8")
    safe = text.replace("</", "<\\/")
    inline = START + '<script type="application/json" id="recorded">' + safe + "</script>" + END
    page, n = re.subn(re.escape(START) + ".*?" + re.escape(END), lambda _m: inline, page, flags=re.S)
    if n != 1:
        raise SystemExit("RECORDED markers not found exactly once in jury.html")
    (STUDIO / "jury.html").write_text(page, encoding="utf-8")
    print("recorded", len(text), "bytes; engine", rec["engine_code_sha256"][:12])


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8770")
