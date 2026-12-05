"""CHALLENGER_A: personal-calibration boundary of within-video individual arousal response (labels; frozen protocol
`FROZEN_PROTOCOL.md`, sha256 recorded in CANDIDATE_MANIFEST.json).

    python -B research/arena/challenger_a/calibration_boundary.py --labels L --participants P --out RESULTS.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from physiotrust.raw import cohort_filter as CF  # noqa: E402

K_QUERY = 10
KS = (1, 3, 5, 10)
SEED = 20261205
N_BOOT = 1000


def allowlist(labels: Path, participants: Path) -> tuple[set, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(labels, Path(tmp) / "labels_train.csv")
        shutil.copyfile(participants, Path(tmp) / "participants_train.csv")
        pol, _, _ = CF.read_assignments(Path(tmp), pin=True)
    elig = {c for c, coh in pol.cohorts.items() if c not in pol.excluded and coh != "1"}
    return elig, {"policy": CF.POLICY_ID, "eligible": len(elig), "c1": len(pol.c1), "masked": len(pol.masked),
                  "ambiguous": len(pol.ambiguous),
                  "eligible_set_sha256": hashlib.sha256(",".join(sorted(elig)).encode()).hexdigest()}


def load(labels: Path, elig: set) -> pd.DataFrame:
    f = pd.read_csv(labels, usecols=["participant_id", "day", "video", "video_theme", "video_presentation_order",
                                     "rating_arousal"])
    f["pid"] = f.participant_id.astype(str).str.strip()
    f["r"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f["order"] = pd.to_numeric(f.video_presentation_order, errors="coerce")
    f = f[f.pid.isin(elig) & f.video_theme.astype(str).ne("testsubject")].dropna(subset=["r", "order", "day", "video"])
    f = f.sort_values(["pid", "day", "order"])
    f = f.drop_duplicates(["pid", "video"], keep="first")  # first exposure
    f["pos"] = f.groupby(["pid", "day"]).cumcount()
    f["fold"] = f.pid.map(lambda p: int(hashlib.sha256(p.encode()).hexdigest(), 16) % 5)
    f = f.rename(columns={"video_theme": "theme"}).reset_index(drop=True)
    return f[["pid", "day", "video", "theme", "order", "pos", "fold", "r"]]


def predictions(f: pd.DataFrame, wrong_person: bool = False) -> pd.DataFrame:
    """Per held fold: training-fold norms, personal offsets from support positions < k, T0-replica ridge."""
    out = []
    for fold in range(5):
        tr, te = f[f.fold != fold], f[f.fold == fold].copy()
        norm = tr.groupby("video").r.mean()
        gmean = float(tr.r.mean())
        te["norm"] = te.video.map(norm).fillna(gmean)
        tr = tr.assign(norm=tr.video.map(norm).fillna(gmean))
        te["dev"] = te.r - te.norm
        for k in KS:
            off = te[te.pos < k].groupby(["pid", "day"]).dev.mean().rename(f"off{k}")
            te = te.join(off, on=["pid", "day"])
        if wrong_person:  # deterministic other participant of the same fold, same day number
            for k in KS:
                src = te.drop_duplicates(["pid", "day"])[["pid", "day", f"off{k}"]].sort_values(["day", "pid"])
                rolled = src.groupby("day")[f"off{k}"].transform(lambda s: np.roll(s.to_numpy(), 1))
                mp = dict(zip(zip(src.pid, src.day), rolled))
                te[f"off{k}"] = [mp[(p, d)] for p, d in zip(te.pid, te.day)]
        yc = tr.r - tr.groupby("video").r.transform("mean")
        Xtr, Xte = tr[["order", "day", "norm"]].to_numpy(float), te[["order", "day", "norm"]].to_numpy(float)
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, yc)
        te["B1"] = model.predict(Xte)
        out.append(te)
    p = pd.concat(out).sort_index()
    p = p[p.pos >= K_QUERY]  # identical query cells for every arm
    p["B0"] = p.norm
    for k in KS:
        p[f"CAL{k}"] = p.norm + p[f"off{k}"]
    p["A1"] = p["CAL5"]
    p["A2"] = p["off5"] + p["B1"]
    return p


def concordance(p: pd.DataFrame, arms: list[str], contrasts: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """E20 statistic: same-video, same-fold, distinct-participant, untied pairs; videos weighted equally;
    zero-self-pair crossed participant x video bootstrap."""
    pids = {q: i for i, q in enumerate(sorted(p.pid.unique()))}
    vids = {v: i for i, v in enumerate(sorted(p.video.unique()))}
    P1, P2, V, W, S = [], [], [], [], {a: [] for a in arms}
    for (v, fold), g in p.groupby(["video", "fold"]):
        y = g.r.to_numpy(); pi = g.pid.map(pids).to_numpy()
        preds = {a: g[a].to_numpy(float) for a in arms}
        idx = [(i, j) for i in range(len(g)) for j in range(i + 1, len(g)) if pi[i] != pi[j] and y[i] != y[j]]
        for i, j in idx:
            sy = 1.0 if y[i] > y[j] else -1.0
            for a in arms:
                d = preds[a][i] - preds[a][j]
                S[a].append(0.5 if d == 0 else (1.0 if sy * d > 0 else 0.0))
            P1.append(pi[i]); P2.append(pi[j]); V.append(vids[v])
    P1, P2, V = map(np.asarray, (P1, P2, V))
    # equal weight per video: 1 / (number of untied pairs of that video across folds)
    cnt = np.bincount(V, minlength=len(vids)).astype(float)
    w0 = 1.0 / cnt[V]
    w0 /= w0.sum()
    S = {a: np.asarray(s) for a, s in S.items()}
    means = {a: float(np.sum(w0 * S[a])) for a in arms}
    rng = np.random.default_rng(seed)
    nP, nV = len(pids), len(vids)
    boots = {c: [] for c in contrasts}
    for _ in range(n_boot):
        wp = np.bincount(rng.integers(0, nP, nP), minlength=nP).astype(float)
        wv = np.bincount(rng.integers(0, nV, nV), minlength=nV).astype(float)
        wb = w0 * wv[V] * wp[P1] * wp[P2]
        sb = wb.sum()
        for c, (a, b) in contrasts.items():
            boots[c].append(float(np.sum(wb * (S[a] - S[b])) / sb))
    ci = {c: {"mean": means[a] - means[b], "ci95": [float(np.quantile(boots[c], .025)), float(np.quantile(boots[c], .975))]}
          for c, (a, b) in contrasts.items()}
    return {"pairs": int(len(w0)), "participants": nP, "videos": nV, "arm_concordance": means, "contrasts": ci}


def future_invariance(f: pd.DataFrame) -> bool:
    """A held participant's OWN later ratings (query positions) must not move their own predictions. Fold by fold,
    perturb only the held fold's query-time ratings; training-fold ratings (other people) legitimately feed norms.
    (Correction recorded in RUN.txt: the first test also perturbed training participants, which changes norms by design.)"""
    base = predictions(f)
    cols = ["B0", "B1", "A1", "A2", "CAL1", "CAL3", "CAL10"]
    for fold in range(5):
        g = f.copy()
        m = (g.fold == fold) & (g.pos >= K_QUERY)
        g.loc[m, "r"] = g.loc[m, "r"] + 3.0
        pert = predictions(g)
        sel_b, sel_p = base[base.fold == fold], pert[pert.fold == fold]
        if not np.allclose(sel_b[cols].to_numpy(float), sel_p[cols].to_numpy(float), equal_nan=True):
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--participants", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    proto = Path(__file__).with_name("FROZEN_PROTOCOL.md")
    man = json.loads(Path(__file__).with_name("CANDIDATE_MANIFEST.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(proto.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    sha_raw = hashlib.sha256(proto.read_bytes()).hexdigest()
    if man["frozen_protocol_sha256"] not in (sha, sha_raw):
        raise SystemExit("frozen protocol hash mismatch")
    elig, ev = allowlist(a.labels, a.participants)
    f = load(a.labels, elig)
    inv = future_invariance(f)
    if not inv:
        raise SystemExit("future-perturbation invariance failed")
    p = predictions(f)
    arms = ["B0", "B1", "A1", "A2", "CAL1", "CAL3", "CAL10"]
    main_res = concordance(p, arms, {"A1_minus_B1": ("A1", "B1"), "A2_minus_A1": ("A2", "A1"),
                                     "CAL1_minus_B1": ("CAL1", "B1"), "CAL3_minus_B1": ("CAL3", "B1"),
                                     "CAL10_minus_B1": ("CAL10", "B1")})
    wrong = concordance(predictions(f, wrong_person=True), ["A1", "B1"], {"wrong_A1_minus_B1": ("A1", "B1")}, n_boot=200)
    sup_th = p.groupby(["pid", "day"]).apply(lambda s: None)  # placeholder to keep groups aligned
    sup = f[f.pos < 5].groupby(["pid", "day"]).theme.apply(set)
    held = p[[t not in sup.get((q, d), set()) for q, d, t in zip(p.pid, p.day, p.theme)]]
    held_res = concordance(held, ["A1", "B1"], {"heldtheme_A1_minus_B1": ("A1", "B1")}, n_boot=400)
    lo = main_res["contrasts"]["A1_minus_B1"]["ci95"][0]
    mean = main_res["contrasts"]["A1_minus_B1"]["mean"]
    decision = ("calibration_dominates_physiology_boundary" if lo > 0.01 else
                "calibration_gain_unestablished" if mean > 0.01 else "no_calibration_gain")
    wc = wrong["arm_concordance"]["A1"]
    res = {"schema": "physiotrust.arena.challenger_a/1", "frozen_protocol_sha256": man["frozen_protocol_sha256"],
           "eligibility": ev, "population": {"first_exposure_rows": int(len(f)), "query_rows": int(len(p)),
                                             "sessions": int(f.groupby(['pid', 'day']).ngroups),
                                             "query_participants": int(p.pid.nunique()), "query_videos": int(p.video.nunique())},
           "future_perturbation_invariance": inv, "primary": main_res,
           "negative_control_wrong_person": {**wrong, "passes_within_0.01_of_0.5": abs(wc - 0.5) <= 0.01},
           "held_theme_sensitivity": held_res, "decision": decision,
           "e20_mounted_reference_not_matched": {"T2": 0.51868, "T3": 0.51882},
           "runtime_seconds": round(time.time() - t0, 1), "hardware": "local CPU"}
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "arm_concordance": main_res["arm_concordance"],
                      "contrasts": main_res["contrasts"], "wrong_person_A1": wc,
                      "held_theme": held_res["contrasts"], "pairs": main_res["pairs"], "pop": res["population"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
