"""Local research API and studio for the PhysioTrust engine. Standard library only; binds to 127.0.0.1.

    python -m physiotrust.server [--port 8765] [--people 40]

At startup the real engine (eye-free M18 + reliability) is fitted on a seeded SYNTHETIC cohort. No HABS participant
data, model weights or per-participant results are loaded or served. Measured research results are served only as the
aggregate evidence registry (evidence.json), each value traceable to its receipt.

GET  /                  studio (single page; the original Studio, kept as the fallback)
GET  /nexus             PhysioTrust Nexus (redesigned experience on the same endpoints)
GET  /jury              Nexus Jury mode: six guided scenes on the same endpoints (recorded responses only when labelled)
GET  /api/health        status, fit report, timings, code fingerprint
GET  /api/capabilities  per-budget capability matrix and input schema
GET  /api/evidence      aggregate evidence registry
GET  /api/demo          synthetic demonstration requests and failure cases
GET  /api/modes         forecasting modes with their evidence class, limits, and an end-to-end synthetic demonstration
POST /api/mode          run one mode on the synthetic demonstration session; unsupported modes return HTTP 422
POST /api/predict       run the engine on a request (JSON); refusals return HTTP 422 with a stable error code
POST /api/decide        run the Evidence-to-Decision Gateway on a request (+ optional policy); REFUSE returns HTTP 422
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import gateway as G
from . import modes as M
from . import synthetic

HERE = Path(__file__).resolve().parent
MAX_BODY = 1_000_000
SEED = 20261125


class App:
    def __init__(self, people: int = 40, seed: int = SEED):
        t = time.perf_counter()
        self.train = synthetic.cohort(n_people=people, seed=seed)
        self.engine = E.Engine()
        self.fit_report = self.engine.fit(self.train, instance_kind="synthetic_demonstration",
                                          reference_label="synthetic cohort (demonstration only)")
        self.gateway = G.EvidenceGateway(self.engine)
        self.fit_seconds = round(time.perf_counter() - t, 2)
        self.lock = threading.Lock()
        self.latencies: list[float] = []
        self.demo = self._demo(seed)
        self.seed = seed
        self._modes = None

    def _demo(self, seed):
        people = synthetic.cohort(n_people=4, seed=seed + 1, id_prefix="demo")
        labels = ["Synthetic person A", "Synthetic person B", "Synthetic person C", "Synthetic person D"]
        cases = []
        for pid, label in zip(sorted(people.participant_id.unique()), labels):
            for budget in (0, 1, 3, 5, 10):
                cases.append({"id": f"{label[-1]}-b{budget}", "label": f"{label}, budget {budget}",
                              "request": synthetic.request_from(people, pid, budget)})
        base = synthetic.request_from(people, sorted(people.participant_id.unique())[0], 5)
        late = base["queries"][0]
        fail = [
            ("Eye-tracking field in the input", lambda r: r["rest"].update({"pupil_level": 3.1})),
            ("Participant identifier in the request", lambda r: r.update({"participant_id": "example-id"})),
            ("Unsupported budget (4 slots)", lambda r: r.update({"budget": 4})),
            ("Query inside the calibration window (clip 10)", lambda r: r.update(
                {"queries": [{k: v for k, v in r["support"][-1].items() if k != "observed"}],
                 "support": r["support"][:-1]})),
            ("Query that carries measured targets", lambda r: r["queries"][0].update({"observed": {"rr_mad": 1.0}})),
            ("Overlapping clips", lambda r: r["support"][1].update({"start_s": r["support"][0]["start_s"] + 1})),
            ("Unknown target name", lambda r: r["support"][0]["observed"].update({"skin_temperature": 0.2})),
            ("No resting recording (accepted, with a warning)", lambda r: r.update({"rest": {}})),
            ("Calibration clips missing from slots 1-5 (accepted, with a warning)",
             lambda r: r.update({"support": [s for s in r["support"] if s["order"] > 5]})),
        ]
        failures = []
        for label, mutate in fail:
            req = copy.deepcopy(base)
            mutate(req)
            failures.append({"label": label, "request": req})
        return {"note": "All demonstration inputs are synthetic (physiotrust/synthetic.py); targets of query clips are "
                        "withheld from the engine.", "cases": cases, "failures": failures}

    def predict(self, request):
        with self.lock:
            t = time.perf_counter()
            try:
                out = self.engine.predict(request)
            finally:
                self.latencies.append(time.perf_counter() - t)
        out["provenance"]["fitted_on"] = "synthetic cohort (demonstration only)"
        return out

    def decide(self, body):
        if isinstance(body, dict) and "request" in body and set(body) <= {"request", "policy"}:
            req, pol = body["request"], body.get("policy")
        else:
            req, pol = body, None
        with self.lock:
            t = time.perf_counter()
            try:
                out = self.gateway.decide(req, pol)
            finally:
                self.latencies.append(time.perf_counter() - t)
        if out.get("prediction") is not None:
            out["prediction"]["provenance"]["fitted_on"] = "synthetic cohort (demonstration only)"
        return out

    def modes(self):
        with self.lock:
            if self._modes is None:
                self._modes = {"modes": M.evidence_modes(), "limits": M.LIMITS,
                               "demonstration": M.demonstrate(self.engine, self.seed)}
            return self._modes

    def run_mode(self, body):
        if not isinstance(body, dict) or set(body) - {"mode", "budget", "missing_modality"}:
            raise M.ModeRefused("INVALID_MODE_REQUEST", "body must be an object with keys among mode, budget, "
                                "missing_modality")
        people = synthetic.cohort(n_people=4, seed=self.seed + 1, id_prefix="demo")
        base = synthetic.request_from(people, sorted(people.participant_id.unique())[0], 5)
        req = M.request_for(base, body.get("mode"), body.get("budget"), body.get("missing_modality"))
        with self.lock:
            out = self.engine.predict(req)
        return {"mode": body["mode"], "input": "synthetic session 'Synthetic person A'", "result": M.summarise(out)}

    def health(self):
        lat = np.array(self.latencies[-200:]) * 1000
        return {"status": "ok", "fitted": True, "fitted_on": "synthetic cohort (demonstration only)",
                "fit_seconds": self.fit_seconds, "fit": self.fit_report,
                "predict_latency_ms": ({"n": int(lat.size), "median": float(np.median(lat)), "max": float(lat.max())}
                                       if lat.size else None),
                "engine_code_sha256": E.code_fingerprint(),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}

    def capabilities(self):
        return {"matrix": E.capabilities(), "targets": {t: E.MODALITY[t] for t in E.TARGETS},
                "rest_features": E.REST, "clip_fields": list(E.CLIP_FIELDS), "budgets": list(E.rel.BUDGETS),
                "levels": [80, 90], "eye_data": "rejected (organizer restriction)",
                "evidence_status_vocabulary": E.EVIDENCE_STATUS,
                "not_supported": ["emotion, attention or memory scores", "arbitrary videos or advertisements",
                                  "clinical measurements", "eye-tracking inputs", "queries inside the calibration window",
                                  "days other than the validated Day-2 session protocol"]}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PhysioTrust/1"

        def log_message(self, fmt, *args):  # quiet: no request bodies are ever logged
            pass

        def _send(self, status, payload, ctype="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            from .interfaces import evidence_planner as EP
            routes = {"/api/health": app.health, "/api/capabilities": app.capabilities,
                      "/api/demo": lambda: app.demo, "/api/modes": app.modes,
                      "/api/evidence": lambda: json.loads((HERE / "evidence.json").read_text(encoding="utf-8")),
                      "/api/planner": lambda: {"ledger": EP.campaign_status_ledger(),
                                               "examples": EP.researcher_workflow_examples()}}
            if self.path in ("/", "/index.html"):
                return self._send(200, (HERE / "studio" / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path in ("/nexus", "/nexus/"):
                return self._send(200, (HERE / "studio" / "nexus.html").read_bytes(), "text/html; charset=utf-8")
            if self.path in ("/jury", "/jury/"):
                return self._send(200, (HERE / "studio" / "jury.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/jury_recorded.json":
                return self._send(200, (HERE / "studio" / "jury_recorded.json").read_bytes(), "application/json")
            if self.path == "/favicon.svg":
                return self._send(200, (HERE / "studio" / "favicon.svg").read_bytes(), "image/svg+xml")
            if self.path in routes:
                try:
                    return self._send(200, routes[self.path]())
                except Exception:  # never leak a traceback
                    return self._send(500, {"error": "INTERNAL_ERROR", "message": "the resource could not be produced"})
            self._send(404, {"error": "NOT_FOUND"})

        def do_POST(self):
            if self.path not in ("/api/predict", "/api/decide", "/api/mode"):
                return self._send(404, {"error": "NOT_FOUND"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, {"error": "INVALID_BODY_SIZE"})
            if length <= 0 or length > MAX_BODY:
                return self._send(413 if length > MAX_BODY else 400, {"error": "INVALID_BODY_SIZE"})
            try:
                def _reject_constant(name):
                    raise ValueError(f"non-finite JSON constant: {name}")
                request = json.loads(self.rfile.read(length), parse_constant=_reject_constant)
            except (ValueError, UnicodeDecodeError):
                return self._send(400, {"error": "INVALID_JSON", "message": "request body is not valid JSON"})
            try:
                if self.path == "/api/mode":
                    return self._send(200, app.run_mode(request))
                if self.path == "/api/decide":
                    decision = app.decide(request)
                    return self._send(422 if decision["verdict"] == "REFUSE" else 200, decision)
                return self._send(200, app.predict(request))
            except (E.EngineError, M.ModeRefused) as err:
                return self._send(422, err.as_dict())
            except Exception:  # never leak a traceback; malformed nesting the validator missed lands here
                return self._send(400, {"error": "MALFORMED_REQUEST", "message": "the request could not be interpreted"})

    return Handler


def serve(port=8765, people=40):
    app = App(people=people)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    print(f"PhysioTrust studio: http://127.0.0.1:{httpd.server_address[1]}/  (engine fitted on synthetic data in "
          f"{app.fit_seconds} s)", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--people", type=int, default=40)
    args = parser.parse_args()
    serve(args.port, args.people)
