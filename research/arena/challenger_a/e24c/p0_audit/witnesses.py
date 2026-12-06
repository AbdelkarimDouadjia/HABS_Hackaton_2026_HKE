"""P0 referee audit of the frozen E24C code (cc69bd8): minimal executable witnesses. Read-only with respect to
physiotrust/ (imports the frozen modules; never edits them). Synthetic witnesses run always; real-label diagnostics
run only when --labels/--participants are given (aggregate counts only; nothing participant-level is written).

    python -B research/arena/challenger_a/e24c/p0_audit/witnesses.py [--labels L --participants P] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from physiotrust import e24c_ordinal as O  # noqa: E402
from physiotrust import e24c_synth as SY  # noqa: E402

PHYS = list(SY.PHYS)


# ------------------------------------------------------------------ 5.1 inner-fold role boundary
def _inner_split(tr: pd.DataFrame, seed: int = 20261210) -> np.ndarray:
    pids = np.array(sorted(tr.pid.unique()))
    rng = np.random.default_rng(seed)
    inner = dict(zip(pids, rng.permutation(len(pids)) % O.INNER_FOLDS))
    return tr.pid.map(inner).to_numpy()


def phys_scores_role_correct(tr: pd.DataFrame, te: pd.DataFrame, phys, lagged, seed: int = 20261210):
    """Reference implementation (audit only, not frozen): inner-training targets recomputed from inner-training
    participants only (norms, deviations, session centring), so inner-validation ratings cannot enter."""
    Ztr, Zte = O._phys_matrix(tr, phys, lagged), O._phys_matrix(te, phys, lagged)
    qtr = (tr.pos >= O.QUERY_FROM).to_numpy()
    vid = tr.video.to_numpy()
    ydc = (tr.dev - tr.groupby(["pid", "day"]).dev.transform("mean")).to_numpy(float)
    g_te = O._ridge_scores(Ztr[qtr], ydc[qtr], vid[qtr], Zte)
    ifold = _inner_split(tr, seed)
    g_tr = np.zeros(len(tr))
    for k in range(O.INNER_FOLDS):
        itr = tr[ifold != k]
        s, n = itr.groupby("video").r.sum(), itr.groupby("video").r.size()
        sv, nv = itr.video.map(s).to_numpy(float), itr.video.map(n).to_numpy(float)
        g = float(itr.r.mean())
        nrm = np.where(nv > 1, (sv - itr.r.to_numpy(float)) / np.maximum(nv - 1, 1), g)
        dev = pd.Series(itr.r.to_numpy(float) - nrm, index=itr.index)
        y = (dev - dev.groupby([itr.pid, itr.day]).transform("mean")).to_numpy(float)
        fit = qtr[ifold != k]
        g_tr[ifold == k] = O._ridge_scores(Ztr[ifold != k][fit], y[fit], vid[ifold != k][fit], Ztr[ifold == k])
    return g_tr, g_te


def w51_inner_boundary(f: pd.DataFrame, phys=PHYS) -> dict:
    """Adversarial edit of one inner-validation group's ratings, physiology held fixed."""
    fold = sorted(f.fold.unique())[0]
    out = {}
    for name, fn in (("frozen", O.phys_scores), ("role_correct", phys_scores_role_correct)):
        tr, te = O.fold_norms(f, fold)
        tr = tr.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        g0, _ = fn(tr, te, phys, False)
        ifold = _inner_split(tr)
        k = 0
        valp = set(tr.pid[ifold == k])
        # adversarial edit: rewrite every rating of inner-validation group k; physiology fixed
        f2 = f.copy()
        m = f2.pid.isin(valp) & (f2.fold != fold)
        rng = np.random.default_rng(99)
        f2.loc[m, "r"] = rng.uniform(f.r.min(), f.r.max(), int(m.sum()))
        tr2, te2 = O.fold_norms(f2, fold)
        tr2 = tr2.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        g1, _ = fn(tr2, te2, phys, False)
        val = (ifold == k)
        d = np.abs(g1[val] - g0[val])
        out[name] = {"val_rows": int(val.sum()), "max_abs_change": float(d.max()),
                     "rel_to_score_sd": float(d.max() / max(np.std(g0[val]), 1e-12))}
    return out


def w51_decision_scope(frames: dict, phys=PHYS) -> dict:
    """Does the role-correct inner pipeline change held-participant PH1 - T?"""
    res = {}
    for s, f in frames.items():
        r = {}
        for name, fn in (("frozen", O.phys_scores), ("role_correct", phys_scores_role_correct)):
            orig = O.phys_scores
            O.phys_scores = fn
            try:
                ev = O.evaluate(f, phys, n_boot=1, n_ctrl=0, with_control=False)
            finally:
                O.phys_scores = orig
            r[name] = {"PH1_vs_T_acc": ev["contrasts"]["PH1_vs_T:acc"]["mean"],
                       "PH1_vs_T_ll": ev["contrasts"]["PH1_vs_T:ll_reduction"]["mean"]}
        r["abs_diff_acc"] = abs(r["frozen"]["PH1_vs_T_acc"] - r["role_correct"]["PH1_vs_T_acc"])
        r["abs_diff_ll"] = abs(r["frozen"]["PH1_vs_T_ll"] - r["role_correct"]["PH1_vs_T_ll"])
        res[s] = r
    return res


def placeholder_phys(f: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Audit-only physiology on a real rating design: 4 fixed columns = video effect + rating signal + noise,
    computed once from the ORIGINAL ratings and then held fixed (never a claim about real physiology)."""
    rng = np.random.default_rng(seed)
    g = f.copy()
    vids = sorted(g.video.unique())
    ve = dict(zip(vids, rng.normal(0, 1, len(vids))))
    z = (g.r - g.r.mean()) / g.r.std()
    for j in range(4):
        g[f"ph{j}"] = 0.6 * g.video.map(ve).to_numpy() + 0.4 * z.to_numpy() * (j % 2 * 2 - 1) + rng.normal(0, 1, len(g))
    return g


# ------------------------------------------------------------------ 5.2 algorithm (non-)invariance
def w52_counterexample() -> dict:
    """Referee's 3-participant example run through the frozen norm estimator."""
    rows = []
    for pid, (ra, rb) in {"p1": (6, 5), "p2": (6, 5), "p3": (1, 9)}.items():
        rows += [{"pid": pid, "video": "A", "r": ra, "fold": 1}, {"pid": pid, "video": "B", "r": rb, "fold": 1}]
    rows += [{"pid": "h", "video": "A", "r": 0.0, "fold": 0}, {"pid": "h", "video": "B", "r": 0.0, "fold": 0}]
    f = pd.DataFrame(rows)
    _, te = O.fold_norms(f, 0)
    before = te.set_index("video").norm.to_dict()
    g = f.copy()
    g.loc[(g.pid == "p3") & (g.video == "A"), "r"] = 4.5
    g.loc[(g.pid == "p3") & (g.video == "B"), "r"] = 5.5
    _, te2 = O.fold_norms(g, 0)
    after = te2.set_index("video").norm.to_dict()
    return {"norm_before": before, "norm_after": after,
            "population_order_before": "B>A" if before["B"] > before["A"] else "A>B",
            "population_order_after": "B>A" if after["B"] > after["A"] else "A>B",
            "every_personal_order_preserved": True}


def w52_pipeline(seed: int = 5) -> dict:
    """Strictly increasing per-session transform of TRAINING participants: targets unchanged, held predictions?"""
    f = SY.make(n_people=40, seed=seed, scale_sd=0.3, taste_sd=0.3)
    P0 = O.build(f)["pairs"]
    g = f.copy()
    m = g.fold != 0
    g.loc[m, "r"] = np.exp(g.loc[m, "r"] / 2.0)  # strictly increasing, nonlinear
    P1 = O.build(g)["pairs"]
    k = ["pid", "day", "va", "vb"]
    A0, A1 = P0.sort_values(k).reset_index(drop=True), P1.sort_values(k).reset_index(drop=True)
    out = {"all_pair_target_signs_identical": bool(np.array_equal(np.sign(A0.dr), np.sign(A1.dr)))}
    a, b = A0[A0.fold == 0].reset_index(drop=True), A1[A1.fold == 0].reset_index(drop=True)
    held0 = np.ones(len(a), bool)
    for arm in ("B0", "REF", "T"):
        d = np.abs(a.loc[held0, "p_" + arm].to_numpy() - b.loc[held0, "p_" + arm].to_numpy())
        out[f"max_abs_prob_change_{arm}"] = float(d.max())
        out[f"decision_flips_{arm}"] = int(((a.loc[held0, "p_" + arm] > .5) != (b.loc[held0, "p_" + arm] > .5)).sum())
    out["held_pairs"] = int(held0.sum())
    return out


# ------------------------------------------------------------------ 5.3 ties
def tie_inclusive_accuracy(acc_untied: np.ndarray, pid_untied: np.ndarray, pid_tied: np.ndarray) -> float:
    """Frozen definition: ties contribute 0.5; participant-equal weights over ALL eligible pairs (tied included)."""
    pid = np.r_[pid_untied, pid_tied]
    a = np.r_[acc_untied, np.full(len(pid_tied), 0.5)]
    return float(np.sum(O.participant_weights(pid) * a))


def w53_fixture() -> dict:
    """Hand-computable: participant X has 2 untied pairs (1 correct) + 2 ties; participant Y has 1 untied pair
    (correct), no ties. Exact = 0.5*mean_X + 0.5*mean_Y = 0.5*(1+0+0.5+0.5)/4 + 0.5*1 = 0.75."""
    acc = np.array([1.0, 0.0, 1.0]); pid = np.array(["X", "X", "Y"]); tied = np.array(["X", "X"])
    exact = tie_inclusive_accuracy(acc, pid, tied)
    untied_w = float(np.sum(O.participant_weights(pid) * acc))       # 0.5*0.5 + 0.5*1 = 0.75
    historical = untied_w * len(pid) / (len(pid) + len(tied))        # code at cc69bd8: acc * untied/total
    pooled_half = (untied_w * len(pid) + 0.5 * len(tied)) / (len(pid) + len(tied))
    return {"exact_frozen_definition": exact, "historical_field_formula": historical,
            "pooled_approximation": pooled_half, "hand_value": 0.75}


# ------------------------------------------------------------------ real-label diagnostics (aggregates only)
def real(labels: Path, participants: Path) -> dict:
    sys.path.insert(0, str(ROOT / "research" / "arena" / "challenger_a"))
    sys.path.insert(0, str(ROOT / "research" / "arena" / "challenger_a" / "e23c"))
    import run_part_l as E23L
    f, _ = E23L.frame(labels, participants)
    out = {"rows": int(len(f)), "dup_pid_video_rows": int(f.duplicated(["pid", "video"], keep=False).sum()),
           "dup_pid_video_cells": int(f[f.duplicated(["pid", "video"], keep=False)].groupby(["pid", "video"]).ngroups)}
    fb = 0
    for fold in sorted(f.fold.unique()):
        tr, _ = O.fold_norms(f, fold)
        n = tr.groupby("video").r.size()
        fb += int((tr.video.map(n) <= 1).sum())
    out["training_rows_on_global_fallback_norm"] = fb
    # rating grid and near-ties
    r = np.sort(f.r.unique())
    gaps = np.diff(r)
    out["distinct_rating_values"] = int(len(r))
    out["min_gap_between_distinct_values"] = float(gaps.min())
    B = O.build(f)
    P = B["pairs"]
    adr = np.abs(P.dr.to_numpy(float))
    out["pairs_total"] = int(len(P))
    out["exact_ties"] = int((adr == 0).sum())
    out["near_ties_0_to_1e-6"] = int(((adr > 0) & (adr <= 1e-6)).sum())
    out["ties_at_TIE_TOL"] = int((adr <= O.TIE_TOL).sum())
    tie = adr <= O.TIE_TOL
    corr = {}
    for arm in ("B0", "REF", "T"):
        acc, _ = O._scores(P[~tie], arm)
        corr[arm] = tie_inclusive_accuracy(acc, P.pid[~tie].to_numpy(), P.pid[tie].to_numpy())
    out["tie_inclusive_accuracy_exact"] = corr
    out["tie_inclusive_T_minus_REF_exact"] = corr["T"] - corr["REF"]
    # 5.5 surrogate information: adjacency / theme blocking on the untied pair design (positions = retained rows)
    th = {t_: i for i, t_ in enumerate(sorted(f.theme.astype(str).unique()))}
    tot = adj = prev_same = 0
    for fold in sorted(f.fold.unique()):
        _, te = O.fold_norms(f, fold)
        te = te.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        S = O.Sessions(te.assign(theme=te.theme.astype(str)), th)
        Pq = O.pairs(S)
        Pq = Pq[np.abs(Pq.dr) > O.TIE_TOL]
        ia, ib = Pq.ia.to_numpy(), Pq.ib.to_numpy()
        tot += len(Pq)
        adj += int((S.d.pos.to_numpy()[ib] - S.d.pos.to_numpy()[ia] == 1).sum())
        prev_same += int((S.th[ib - 1] == S.th[ib]).sum())
    d_ = f.sort_values(["pid", "day", "pos"])
    prev = d_.groupby(["pid", "day"]).theme.shift(1)
    out["surrogate_info"] = {"untied_pairs": tot, "adjacent_pairs_share": adj / tot,
                             "b_previous_retained_row_same_theme_share": prev_same / tot,
                             "consecutive_retained_rows_same_theme_share":
                                 float((d_.theme == prev).sum() / prev.notna().sum())}
    fp = placeholder_phys(f)
    ph = [f"ph{j}" for j in range(4)]
    out["w51_inner_boundary_real_design_placeholder_phys"] = w51_inner_boundary(fp, ph)
    out["w51_decision_scope_real_design_placeholder_phys"] = w51_decision_scope({"real_design": fp}, ph)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--participants", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {"schema": "e24c.p0_audit/1",
           "w51_inner_boundary_synthetic_complete_exposure": w51_inner_boundary(
               SY.make(n_people=60, seed=3, scale_sd=0.4, taste_sd=0.5, phys="interaction")),
           "w51_inner_boundary_synthetic_missing40": w51_inner_boundary(
               SY.make(n_people=60, seed=3, scale_sd=0.4, taste_sd=0.5, phys="interaction", missing=0.4)),
           "w51_decision_scope_synthetic_missing40": w51_decision_scope(
               {f"seed{s}": SY.make(n_people=60, seed=s, scale_sd=0.4, taste_sd=0.3, phys="interaction", missing=0.4)
                for s in (1, 2, 3)}),
           "w52_counterexample": w52_counterexample(),
           "w52_pipeline_transform": w52_pipeline(),
           "w53_tie_fixture": w53_fixture()}
    if a.labels and a.participants:
        res["real_label_diagnostics"] = real(a.labels, a.participants)
    a.out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
