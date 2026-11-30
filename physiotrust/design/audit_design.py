"""ECLIPSE design audit (stimulus side only) and E18 replicate table (aggregates only). Reproducible generator.

    python -B -m physiotrust.design.audit_design --labels LABELS_CSV --e18-receipt RECEIPT_JSON --out OUT_JSON

**Label side:**

- cohorts 2-5 only; cohort 1 (the protected C1 population) is dropped in code;
- the `testsubject` theme is excluded, as in E18;
- only stimulus-side quantities are computed (video norms from ratings, rater counts, themes, playlists);
- no physiological value is read;
- organizer masks are mount-side and are not available locally, so they are not applied here;
- nothing participant-level is written.

**E18 side:** aggregate fields of the frozen receipt only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust.design import identifiability as ID

COHORTS = (2, 3, 4, 5)
INVENTORY = 252  # first-exposure videos available to one person


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def label_audit(labels: Path, seed: int = 20261130, splits: int = 200) -> tuple[dict, pd.DataFrame]:
    cols = ["cohort", "participant_id", "day", "video", "video_theme", "rating_arousal"]
    f = pd.read_csv(labels, usecols=cols)
    f["rating_arousal"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f = f[f.cohort.isin(COHORTS) & f.video_theme.astype(str).ne("testsubject")]
    f = f.dropna(subset=["rating_arousal", "video", "day"]).copy()
    assert not f.cohort.eq(1).any()
    f["pid"] = f.participant_id.astype(str)
    pm = f.groupby(["video", "pid"]).rating_arousal.mean().rename("r").reset_index()
    rpv = pm.groupby("video").pid.nunique()
    rng = np.random.default_rng(seed)
    people = f.pid.unique()
    rs = []
    for _ in range(splits):
        h = set(rng.permutation(people)[: len(people) // 2])
        a = pm[pm.pid.isin(h)].groupby("video").r.mean()
        b = pm[~pm.pid.isin(h)].groupby("video").r.mean()
        j = a.index.intersection(b.index)
        rs.append(np.corrcoef(a[j], b[j])[0, 1])
    m = float(np.median(rs))
    pb = pm.groupby("video").r.mean()
    tw = f.groupby("video").rating_arousal.mean()
    z = (pb - pb.mean()) / pb.std()
    f["A"] = f.video.map(z)
    g = f.groupby(["pid", "day"])
    sizes = g.size()
    f["Ath"] = f.A - f.groupby(["pid", "day", "video_theme"]).A.transform("mean")
    share = (f.groupby(["pid", "day"]).Ath.apply(lambda x: float((x ** 2).sum()))
             / g.A.apply(lambda x: float(((x - x.mean()) ** 2).sum())))
    strata = f.groupby(["pid", "day", "video_theme"]).video.nunique()
    out = {
        "labels_sha256": _sha(labels), "cohorts": list(COHORTS), "excluded": ["cohort 1 (protected C1)", "theme testsubject"],
        "masks_applied": False, "rows": int(len(f)), "people": int(f.pid.nunique()), "videos": int(f.video.nunique()),
        "themes": int(f.video_theme.nunique()),
        "raters_per_video_min_median_max": [int(rpv.min()), float(rpv.median()), int(rpv.max())],
        "split_rater_norm_r_median_q025_q975": [m, float(np.quantile(rs, .025)), float(np.quantile(rs, .975))],
        "full_panel_reliability_spearman_brown": 2 * m / (1 + m),
        "e18_fold_norm_reliability_spearman_brown_k1_6": 1.6 * m / (1 + 0.6 * m),  # E18 norms use ~4/5 of raters
        "trial_vs_participant_weighted_norm_r": float(np.corrcoef(tw[pb.index], pb)[0, 1]),
        "trials_per_session_median_q25_q75": [float(sizes.median()), float(sizes.quantile(.25)), float(sizes.quantile(.75))],
        "session_sd_A_median": float(g.A.std(ddof=0).median()),
        "within_theme_share_of_session_S_AA_median_q25_q75": [float(share.median()), float(share.quantile(.25)),
                                                             float(share.quantile(.75))],
        "theme_strata_with_2plus_videos_share": float((strata >= 2).mean()),
    }
    norms = z.rename("A").to_frame().join(f.groupby("video").video_theme.first())
    return out, norms


def policies(norms: pd.DataFrame, n: int = 50, seed: int = 20261130) -> dict:
    A, th = norms.A.to_numpy(), norms.video_theme.astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    out = {}
    for name, pol, kw, reps in (("uniform", "uniform", {}, 200), ("balanced", "balanced", {}, 200),
                                ("theme_balanced", "theme_balanced", {}, 200),
                                ("extreme_theme_cap2", "extreme", {"theme_cap": 2}, 1),
                                ("extreme_theme_cap1", "extreme", {"theme_cap": 1}, 1)):
        vals = []
        for _ in range(reps):
            idx = ID.select_videos(A, th, n, pol, rng=rng, **kw)
            tot, wit = ID.within_theme_information(A[idx], th[idx])
            vals.append((tot / n, wit / max(tot, 1e-12), len(set(th[idx]))))
        a = np.array(vals)
        out[name] = {"information_per_trial": float(a[:, 0].mean()), "within_theme_share": float(a[:, 1].mean()),
                     "themes": float(a[:, 2].mean())}
    out["note"] = "five policies, none targeting within-theme contrast; the inventory maximum was not computed"
    return out


def e18_replicates(receipt: Path) -> dict:
    r = json.loads(receipt.read_text(encoding="utf-8"))
    a = r["E18"]["analysis"]
    sessions = r["inventory"]["available_recordings"]
    t_half = a["trials"] / sessions / 2  # receipt-derived approximation (available recordings as the denominator)
    out = {"receipt_sha256": _sha(receipt), "t_half_trials": t_half, "targets": {},
           "reading": "descriptive, post hoc, exposed population (17th look); parallel-replicate assumption; "
                      "approximate Fisher intervals (no participant bootstrap of r_within was stored)"}
    for t in a["P"]:
        row = {}
        for pw in ("P", "C"):
            x = a[pw][t]
            rw, rx, n = x["within_session_half_r_matched"], x["cross_day_half_r"], x["people_both_days"]
            lo, hi = ID.fisher_ci(rw, n)
            blo, _ = ID.fisher_ci(rw, n, 0.995)  # Bonferroni over 10 targets
            gap = x.get("half_gap_within_minus_cross_ci95") or [None, None]
            est = lo > 0
            node = {"n": n, "r_within": rw, "r_within_ci95": [lo, hi], "r_within_lower_bonferroni": blo,
                    "r_cross": rx, "gap_within_minus_cross_ci95": gap,
                    "status": "estimated_under_parallel_replicates" if est else "insufficient_within_day_covariance"}
            if est:
                node["ratio"] = rx / rw
                if None not in gap:  # conditional on r_within: ratio = 1 - gap / r_within
                    node["ratio_range_given_r_within"] = sorted([1 - gap[1] / rw, 1 - gap[0] / rw])
                node["ratio_cross_nuisance_half"] = ID.latent_region(rw, rx, 0.0, 0.5)
                k = t_half * (1 - rw) / rw  # post hoc Spearman-Brown projection (FREEZE_E18 declined Spearman-Brown)
                k_lo, k_hi = t_half * (1 - hi) / hi, t_half * (1 - lo) / lo
                node["trials_for_reliability_0_8"] = {"point": 4 * k, "range_from_r_within_ci": [4 * k_lo, 4 * k_hi],
                                                      "feasible_with_first_exposures": bool(4 * k <= INVENTORY)}
            row[pw] = node
        out["targets"][t] = row
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--e18-receipt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    lab, norms = label_audit(a.labels)
    res = {"design_audit": lab, "design_policies_50_trials": policies(norms), "e18": e18_replicates(a.e18_receipt),
           "identification_for_habs_design": ID.identification(
               {"sessions_per_person": 2, "gain_reference": False, "repeated_videos": False,
                "within_theme_share": lab["within_theme_share_of_session_S_AA_median_q25_q75"][0],
                "noise_scale_persistent": None})}
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"rows": lab["rows"], "people": lab["people"], "themes": lab["themes"],
                      "within_theme_share": lab["within_theme_share_of_session_S_AA_median_q25_q75"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
