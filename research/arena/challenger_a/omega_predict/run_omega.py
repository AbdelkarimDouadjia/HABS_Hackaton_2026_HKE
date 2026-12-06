"""OMEGA-P1 runner (frozen in FREEZE_OMEGA_P1.md). Local exposed cohort-2 cache only; aggregates only.

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B run_omega.py --phase A
    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B run_omega.py --phase B   # refuses unless A is GO

Participant codes stay in memory (grouping for the bootstrap); none is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from physiotrust import engine as E  # noqa: E402
from physiotrust.method import calibration as cal, robust_rest_eb as rr, session_models as sm  # noqa: E402

import joint_eb as jeb  # noqa: E402

CACHE = Path("C:/Users/pc/Desktop/Hackathon_Habs/wt-neon-beyond-m7/out/c2_day2_mounted_cache.pkl")
CACHE_SHA256 = "181663717149106034bf79ec07308d6405ba24b91533cde6cadc90f551620c18"
BUDGETS = (0, 1, 3, 5, 10)
JB = (1, 3, 5)
PRIMARY_K = 5
MODS = list(cal.TARGETS)
MOD_IDX = {m: [E.TARGETS.index(c) for c in cal.TARGETS[m]] for m in MODS}
J = len(E.TARGETS)
SEED_BOOT = 20261206
N_BOOT = 2000
GO_CLEAN = 0.005
GO_MASKED = 0.010
MARGIN = 0.010
ASPIRATION = 0.05
VIDEO_SHRINK = 5.0


# ----------------------------------------------------------------------------------------------- data
def load_frame() -> pd.DataFrame:
    blob = CACHE.read_bytes()
    if hashlib.sha256(blob).hexdigest() != CACHE_SHA256:
        raise SystemExit("unexpected cache contents")
    frame, _ = E.strip_eye(pickle.loads(blob))   # team-generated local cache; only the pinned bytes are unpickled
    return frame


def m18_from(S: np.ndarray, prior: np.ndarray, rules) -> np.ndarray:
    """apply_eb on an explicit support matrix (rows = support clips with order <= k)."""
    out = prior.copy()
    if S.shape[0] == 0:
        return out
    for j, (kind, lam) in enumerate(rules):
        out[j] = rr._eval_eb_1d(S[:, j], float(prior[j]), kind, lam)
    return out


def session_records(pop, test: pd.DataFrame) -> list[dict]:
    residual, _ = pop.residualize(test)
    stim = pd.Series(True, index=test.index)
    out = []
    for support, q in sm.sessions(test, stim, stim, True):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        prior = rr.predict_rest(pop.rest_m, {rc: rr.rest_value_from(q, rc) for rc in E.REST})
        sup = support.sort_values("order")
        S = residual.loc[sup.index].to_numpy(float)
        rec = {"pid": str(q.participant_id.iloc[0]), "prior": prior, "S": S, "order": sup.order.to_numpy(),
               "svid": sup.video.astype(str).to_numpy(), "Q": residual.loc[q.index].to_numpy(float),
               "qvid": q.video.astype(str).to_numpy(), "rules": pop.rules,
               "keys": [f"{q.participant_id.iloc[0]}|{v}|{o}" for v, o in zip(q.video, q.order)]}
        for k in BUDGETS:   # parity with the incumbent's own call
            ref = rr.apply_eb(support, residual, k, prior, pop.rules)
            mine = m18_from(S[rec["order"] <= k], prior, pop.rules)
            assert np.allclose(ref, mine, equal_nan=True), "apply_eb parity"
        out.append(rec)
    return out


def sk(rec, k):
    return rec["S"][rec["order"] <= k]


# ----------------------------------------------------------------------------------------------- endpoint
def em_mae(Q: np.ndarray, theta: np.ndarray, only: str | None = None) -> float:
    err = np.abs(Q - theta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_c = np.nanmean(err, axis=0)
        mods = [only] if only else MODS
        per_m = [np.nanmean(per_c[MOD_IDX[m]]) for m in mods]
    per_m = [v for v in per_m if np.isfinite(v)]
    return float(np.mean(per_m)) if per_m else float("nan")


def per_mod(Q, theta):
    return {m: em_mae(Q, theta, m) for m in MODS}


def oracle_const(Q: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(Q, axis=0)


def boot(diff: np.ndarray, base: np.ndarray, groups: np.ndarray) -> dict:
    """Participant (cluster) bootstrap of the mean difference and of the relative gain sum(diff)/sum(base)."""
    ok = np.isfinite(diff) & np.isfinite(base)
    diff, base, groups = diff[ok], base[ok], groups[ok]
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(SEED_BOOT)
    md, rg = [], []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, size=ug.size, replace=True)])
        md.append(diff[pick].mean())
        rg.append(diff[pick].sum() / base[pick].sum())
    return {"n": int(diff.size), "participants": int(ug.size), "mean_diff": float(diff.mean()),
            "mean_diff_ci95": [float(np.quantile(md, .025)), float(np.quantile(md, .975))],
            "rel_gain": float(diff.sum() / base.sum()),
            "rel_gain_ci95": [float(np.quantile(rg, .025)), float(np.quantile(rg, .975))]}


# ----------------------------------------------------------------------------------------------- arms
def video_effect(train_recs: list[dict]) -> dict:
    vals: dict[str, list[np.ndarray]] = {}
    for r in train_recs:
        for v, row in zip(np.concatenate([r["svid"], r["qvid"]]), np.vstack([r["S"], r["Q"]])):
            vals.setdefault(v, []).append(row)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for v, rows in vals.items():
            a = np.vstack(rows)
            n = np.isfinite(a).sum(axis=0)
            med = np.where(n > 0, np.nanmedian(a, axis=0), 0.0)
            out[v] = np.nan_to_num(med) * n / (n + VIDEO_SHRINK)
    return out


def apply_video(rec, veff):
    return np.vstack([veff.get(v, np.zeros(J)) for v in rec["qvid"]])


def joint_arms(rec, est_f, est_d, k, S=None):
    S = sk(rec, k) if S is None else S
    j1 = jeb.posterior(S, rec["prior"], est_f)
    j0 = jeb.posterior(S, rec["prior"], est_d)
    m18 = m18_from(S, rec["prior"], rec["rules"])
    return {"J0": j0, "J1": j1, "J1R": m18 + (j1 - j0), "M18": m18}


def masked(S: np.ndarray, m: str) -> np.ndarray:
    S = S.copy()
    S[:, MOD_IDX[m]] = np.nan
    return S


def evaluate(recs: list[dict], est_f: dict, est_d: dict, veff: dict | None, tag) -> list[dict]:
    """Per-session endpoint values for every arm/regime (participant code kept only for grouping)."""
    rows = []
    for r in recs:
        Q = r["Q"]
        row = {"group": r["pid"], "tag": tag, "POP": em_mae(Q, r["prior"])}
        for k in BUDGETS:
            row[f"M18@{k}"] = em_mae(Q, m18_from(sk(r, k), r["prior"], r["rules"]))
        for m, v in per_mod(Q, m18_from(sk(r, PRIMARY_K), r["prior"], r["rules"])).items():
            row[f"M18@5|{m}"] = v
        row["ORACLE_CONST"] = em_mae(Q, oracle_const(Q))
        for k in JB:
            arms = joint_arms(r, est_f, est_d, k)
            for a in ("J0", "J1", "J1R"):
                row[f"{a}@{k}"] = em_mae(Q, arms[a])
        arms5 = joint_arms(r, est_f, est_d, PRIMARY_K)
        for a in ("J0", "J1", "J1R"):
            for m, v in per_mod(Q, arms5[a]).items():
                row[f"{a}@5|{m}"] = v
        for m in MODS:   # masked-modality regime at k = 5, scored on the masked modality only
            am = joint_arms(r, est_f, est_d, PRIMARY_K, S=masked(sk(r, PRIMARY_K), m))
            for a in ("M18", "J0", "J1", "J1R"):
                row[f"MASK_{m}|{a}"] = em_mae(Q, am[a], m)
        if veff is not None:
            v = apply_video(r, veff)
            base5 = m18_from(sk(r, PRIMARY_K), r["prior"], r["rules"])
            row["M18V"] = em_mae(Q - v, base5)
            row["ORACLE_VIDEO_CONST"] = em_mae(Q - v, oracle_const(Q - v))
        rows.append(row)
    return rows


def diagnostics(recs: list[dict]) -> dict:
    """Corruption share and support-query stationarity on training sessions (no deployment use)."""
    out_n = tot = 0
    sup_m, q_m = [], []
    for r in recs:
        S = sk(r, 10)
        for j in range(J):
            col = S[np.isfinite(S[:, j]), j]
            if col.size >= 3:
                mad = 1.4826 * np.median(np.abs(col - np.median(col)))
                if mad > 1e-12:
                    out_n += int(np.sum(np.abs(col - np.median(col)) > 4 * mad))
                    tot += col.size
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sup_m.append(np.nanmean(S, axis=0) if S.shape[0] else np.full(J, np.nan))
            q_m.append(np.nanmedian(r["Q"], axis=0))
    sup_m, q_m = np.array(sup_m), np.array(q_m)
    corr = {}
    for j, c in enumerate(E.TARGETS):
        ok = np.isfinite(sup_m[:, j]) & np.isfinite(q_m[:, j])
        corr[c] = float(np.corrcoef(sup_m[ok, j], q_m[ok, j])[0, 1]) if ok.sum() >= 5 else None
    return {"support_values_beyond_4_robust_sd": out_n, "support_values_checked": tot,
            "corruption_share": out_n / tot if tot else None, "support_mean_vs_query_median_corr": corr}


def summarise(rows: list[dict], arms: list[str], ref: str) -> dict:
    g = np.array([r["group"] for r in rows])
    base = np.array([r[ref] for r in rows], float)
    out: dict = {"population_mean": {a: float(np.nanmean([r[a] for r in rows])) for a in arms}}
    out["vs_" + ref] = {a: boot(base - np.array([r[a] for r in rows], float), base, g) for a in arms if a != ref}
    return out


def masked_summary(rows):
    g = np.array([r["group"] for r in rows])
    res = {}
    for m in MODS:
        base = np.array([r[f"MASK_{m}|M18"] for r in rows], float)
        res[m] = {a: boot(base - np.array([r[f"MASK_{m}|{a}"] for r in rows], float), base, g)
                  for a in ("J0", "J1", "J1R")}
        res[m]["population_mean"] = {a: float(np.nanmean([r[f"MASK_{m}|{a}"] for r in rows]))
                                     for a in ("M18", "J0", "J1", "J1R")}
    res["mean_rel_gain_over_modalities"] = {a: float(np.mean([res[m][a]["rel_gain"] for m in MODS]))
                                            for a in ("J0", "J1", "J1R")}
    return res


def masked_avg_boot(rows, a) -> dict:
    """Amendment 1: cluster bootstrap of the four-modality mean relative gain over masked M18."""
    g = np.array([r["group"] for r in rows])
    ug = np.unique(g)
    idx = {x: np.flatnonzero(g == x) for x in ug}
    base = {m: np.array([r[f"MASK_{m}|M18"] for r in rows], float) for m in MODS}
    arm = {m: np.array([r[f"MASK_{m}|{a}"] for r in rows], float) for m in MODS}

    def stat(pick):
        vals = []
        for m in MODS:
            b, x = base[m][pick], arm[m][pick]
            ok = np.isfinite(b) & np.isfinite(x)
            vals.append((b[ok] - x[ok]).sum() / b[ok].sum())
        return float(np.mean(vals))

    rng = np.random.default_rng(SEED_BOOT)
    draws = [stat(np.concatenate([idx[x] for x in rng.choice(ug, size=ug.size, replace=True)])) for _ in range(N_BOOT)]
    return {"rel_gain": stat(np.arange(len(rows))),
            "rel_gain_ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]}


def code_hashes() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (HERE / "joint_eb.py", HERE / "run_omega.py", HERE / "FREEZE_OMEGA_P1.md")}


# ----------------------------------------------------------------------------------------------- phases
def phase_a(frame, cfg) -> dict:
    outer = sm.folds(frame, 4, "session-outer", cfg["seed"])
    rows, diag, theory, lams, t_fit = [], [], [], [], 0.0
    for f in sorted(outer.unique()):
        train = frame[outer != f]
        inner = sm.folds(train, 3, "omega-inner", cfg["seed"])
        recs = {}
        for i in sorted(inner.unique()):
            t = time.perf_counter()
            pop = E.Population(train[inner != i], cfg)
            t_fit += time.perf_counter() - t
            recs[int(i)] = session_records(pop, train[inner == i])
        allr = [r for v in recs.values() for r in v]
        diag.append(diagnostics(allr))
        est_all = jeb.estimate(allr)
        theory.append({"n5": jeb.theory_mse_ratio(est_all, 5), "n1": jeb.theory_mse_ratio(est_all, 1)})
        for i, ri in recs.items():
            other = [r for ii, v in recs.items() if ii != i for r in v]
            est_f, est_d = jeb.estimate(other), jeb.estimate(other, diagonal=True)
            lams.append({"lambda_b": est_f["lambda_b"], "lambda_w": est_f["lambda_w"], "n": est_f["n_sessions"]})
            rows += evaluate(ri, est_f, est_d, video_effect(other), int(f))
    arms = ["POP", *[f"M18@{k}" for k in BUDGETS], "ORACLE_CONST", "ORACLE_VIDEO_CONST", "M18V",
            *[f"{a}@{k}" for a in ("J0", "J1", "J1R") for k in JB]]
    clean = summarise(rows, arms, "M18@5")
    pm = clean["population_mean"]
    m5 = pm["M18@5"]
    mask = masked_summary(rows)
    go = {"clean": {a: clean["vs_M18@5"][f"{a}@5"]["rel_gain"] >= GO_CLEAN for a in ("J1", "J1R")},
          "masked": {a: mask["mean_rel_gain_over_modalities"][a] >= GO_MASKED for a in ("J1", "J1R")}}
    return {
        "phase": "A (training-only inner cross-fits; held outer folds untouched)",
        "entries": len(rows), "participants": len({r["group"] for r in rows}),
        "clean": clean,
        "per_modality_k5": {a: {m: float(np.nanmean([r[f"{a}@5|{m}"] for r in rows])) for m in MODS}
                            for a in ("M18", "J0", "J1", "J1R")},
        "masked_modality": mask,
        "headroom": {"H_const": (m5 - pm["ORACLE_CONST"]) / m5, "H_budget_5_to_10": (m5 - pm["M18@10"]) / m5,
                     "H_video": (m5 - pm["M18V"]) / m5, "H_video_const": (m5 - pm["ORACLE_VIDEO_CONST"]) / m5,
                     "pop_to_m18": (pm["POP"] - m5) / pm["POP"],
                     "budget_curve": {k: pm[f"M18@{k}"] for k in BUDGETS}},
        "diagnostics_by_outer_fold": diag,
        "gaussian_theory_full_vs_diagonal_mse_ratio": theory,
        "shrinkage": lams,
        "go": go, "go_any": bool(any(go["clean"].values()) or any(go["masked"].values())),
        "population_fit_seconds": round(t_fit, 1),
    }


def phase_b(frame, cfg, go: dict) -> dict:
    outer = sm.folds(frame, 4, "session-outer", cfg["seed"])
    rows, perm_rows, donor = [], [], []
    keys = []
    blocks = [MOD_IDX[m] for m in MODS]
    for f in sorted(outer.unique()):
        train, held = frame[outer != f], frame[outer == f]
        inner = sm.folds(train, 3, "omega-inner", cfg["seed"])
        trecs = []
        for i in sorted(inner.unique()):
            trecs += session_records(E.Population(train[inner != i], cfg), train[inner == i])
        est_f, est_d = jeb.estimate(trecs), jeb.estimate(trecs, diagonal=True)
        est_p = jeb.estimate(trecs, perm_blocks=blocks, rng=np.random.default_rng(SEED_BOOT + int(f)))
        hrecs = session_records(E.Population(train, cfg), held)
        keys += [k for r in hrecs for k in r["keys"]]
        rows += evaluate(hrecs, est_f, est_d, None, int(f))
        perm_rows += evaluate(hrecs, est_p, est_d, None, int(f))
        n = len(hrecs)
        for i, r in enumerate(hrecs):
            d = hrecs[(i + 1) % n]
            S = sk(d, PRIMARY_K)
            arms = joint_arms(r, est_f, est_d, PRIMARY_K, S=S)
            donor.append({"group": r["pid"], "POP": em_mae(r["Q"], r["prior"]),
                          "DONOR_M18": em_mae(r["Q"], arms["M18"]), "DONOR_J1R": em_mae(r["Q"], arms["J1R"])})
    arms = ["POP", *[f"M18@{k}" for k in BUDGETS], "ORACLE_CONST", *[f"{a}@{k}" for a in ("J0", "J1", "J1R") for k in JB]]
    clean = summarise(rows, arms, "M18@5")
    labels = {}   # Amendment 1: only for a regime in which the candidate passed GO
    for a in ("J1", "J1R"):
        for regime in ("clean", "masked"):
            if not go[regime][a]:
                continue
            if regime == "clean":
                b = clean["vs_M18@5"][f"{a}@5"]
                lower_ok = b["mean_diff_ci95"][0] > 0
            else:
                b = masked_avg_boot(rows, a)
                lower_ok = b["rel_gain_ci95"][0] > 0
            if b["rel_gain"] >= MARGIN and lower_ok:
                lab = "dev_gain_meaningful"
            elif b["rel_gain_ci95"][1] < MARGIN:
                lab = "dev_gain_excluded"
            else:
                lab = "dev_gain_inconclusive"
            labels[f"{a}|{regime}"] = {"label": lab, "rel_gain": b["rel_gain"], "rel_gain_ci95": b["rel_gain_ci95"],
                                       "ci_reaches_5pct": b["rel_gain_ci95"][1] >= ASPIRATION}
    perm = summarise(perm_rows, ["M18@5", "J1@5", "J1R@5"], "M18@5")
    return {"phase": "B (held outer folds; exposed C2; development confirmation)",
            "query_key_sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest(),
            "sessions": len(rows), "queries": len(keys), "clean": clean, "labels": labels,
            "per_modality_k5": {a: {m: float(np.nanmean([r[f"{a}@5|{m}"] for r in rows])) for m in MODS}
                                for a in ("M18", "J0", "J1", "J1R")},
            "masked_modality": masked_summary(rows),
            "negative_control_permuted_Sb": perm,
            "negative_control_donor_support": {a: float(np.mean([d[a] for d in donor]))
                                               for a in ("POP", "DONOR_M18", "DONOR_J1R")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("A", "B"), required=True)
    a = ap.parse_args()
    from threadpoolctl import threadpool_limits
    t0 = time.perf_counter()
    frame = load_frame()
    cfg = E.config()
    out = HERE / "OMEGA_P1_RESULTS.json"
    doc = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if a.phase == "A":
            if "A" in doc:
                raise SystemExit("Phase A already recorded; the freeze allows one run")
            doc = {"freeze": "FREEZE_OMEGA_P1.md", "code_sha256_at_phase_A": code_hashes(),
                   "cache_sha256": CACHE_SHA256, "rows": len(frame), "participants": int(frame.participant_id.nunique()),
                   "engine_code_sha256": E.code_fingerprint(), "A": phase_a(frame, cfg)}
            doc["A"]["seconds_total"] = round(time.perf_counter() - t0, 1)
        else:
            if "A" not in doc or not doc["A"]["go_any"]:
                raise SystemExit("Phase B refused: Phase A is missing or NO-GO (frozen rule)")
            if "B" in doc:
                raise SystemExit("Phase B already recorded; the freeze allows one run")
            now = code_hashes()
            for name in ("joint_eb.py", "FREEZE_OMEGA_P1.md"):   # Amendment 1: integrity check
                if now[name] != doc["code_sha256_at_phase_A"][name]:
                    raise SystemExit(f"Phase B refused: {name} changed since Phase A")
            doc["code_sha256_at_phase_B"] = now
            doc["amendment_1_sha256"] = hashlib.sha256((HERE / "AMENDMENT_1.md").read_bytes()).hexdigest()
            doc["B"] = phase_b(frame, cfg, doc["A"]["go"])
            doc["B"]["seconds_total"] = round(time.perf_counter() - t0, 1)
    out.write_bytes((json.dumps(doc, indent=1, allow_nan=False, default=float) + "\n").encode("utf-8"))
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
