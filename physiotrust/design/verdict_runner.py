"""VERDICT runner: writes the four VERDICT result JSONs from authorized inputs.

    python -B -W ignore -m physiotrust.design.verdict_runner --labels L --participants P --outdir O
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from physiotrust.design import assignment_graph as AG, verdict as V
from physiotrust.interfaces.query_scope import strict


def graph_counts(f, model, sigma2):
    pairs = se_ok = 0
    corater = []
    pm = f.groupby(["pid", "video"]).agg(theme=("video_theme", "first")).reset_index()
    sets = pm.groupby("pid").video.apply(set)
    for t, m in model.items():
        k = len(m["videos"])
        for i, j in itertools.combinations(range(k), 2):
            pairs += 1
            e = np.zeros(k); e[i], e[j] = 1, -1
            se_ok += int(np.sqrt(sigma2 * float(e @ m["Lp"] @ e)) <= 0.25)
            vi, vj = m["videos"][i], m["videos"][j]
            corater.append(int(sum(1 for s in sets if vi in s and vj in s)))
    day = f.groupby(["pid", "day", "video_theme"]).video.nunique().value_counts().sort_index()
    return {"independent_contrast_dimensions": int(sum(m["rank"] for m in model.values())),
            "pairwise_comparisons": pairs, "pairwise_with_se_le_0_25": se_ok,
            "direct_co_raters_per_pair_min_median_max": [int(min(corater)), float(np.median(corater)), int(max(corater))],
            "participant_day_theme_blocks_by_size": {str(k): int(v) for k, v in day.items()},
            "participant_theme_blocks_by_size": {str(k): int(v) for k, v in f.groupby(["pid", "video_theme"]).video.nunique().value_counts().sort_index().items()},
            "repeated_participant_video_ratings_averaged": int((f.groupby(["pid", "video"]).size() > 1).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--participants", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    elig, ev = V.authoritative_allowlist(a.labels, a.participants)
    f = V.load_ratings(a.labels, elig)
    sel = V.verify_selection(set(f.pid), elig)
    g = f.groupby(["pid", "video"]).agg(r=("rating_arousal", "mean"), theme=("video_theme", "first"),
                                         cohort=("cohort", "first"), day=("day", "min")).reset_index()
    model = AG.fit(g)
    au = AG.audit(g, model)
    sigma2 = au["residual_sigma2_block_model"]
    fp = {"eligibility": ev | sel, "matched_comparison": V.matched_comparison(f, reps=a.reps),
          "withdrawn": "CONVERGENCE [I_cross, I_cross + D] interval: invalid (see test_verdict counterexample)"}
    ident = {"eligibility": ev | sel, "graph": graph_counts(f, model, sigma2), "common_audience": V.common_audience(f, len(elig)),
             "observed_connectivity_vs_identification": "connectivity gives model-based estimability of participant-adjusted "
                                                        "contrasts, not causal or common-audience identification"}
    cert = {"eligibility": ev | sel, "certificate": V.directional_certificate(f)}
    acq = {"sigma2_participant_theme_block_model": sigma2, "weakest_pair_resistance": au["pair_effective_resistance_min_median_max"][2],
           "closed_form": {str(s2): V.pair_blocks_needed(au["pair_effective_resistance_min_median_max"][2], s2, 0.25)
                           for s2 in (1.5, sigma2, 3.0)},
           "note": "independent new participants rating the target pair; homoscedastic block model; projection, not a "
                   "measured requirement. Layer C sign identification instead needs n_a + n_b > N (see identification)."}
    for name, obj in (("VERDICT_FINITE_POPULATION_RESULTS.json", fp), ("VERDICT_ASSIGNMENT_IDENTIFICATION_RESULTS.json", ident),
                      ("VERDICT_CLUSTERED_CERTIFICATE_RESULTS.json", cert), ("VERDICT_MINIMUM_EVIDENCE_RESULTS.json", acq)):
        (a.outdir / name).write_text(json.dumps(strict(obj), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(strict({"primary": fp["matched_comparison"]["primary_robust_exact_minus_top_contrast"],
                             "arms_median": {k: v["median"] for k, v in fp["matched_comparison"]["by_arm"].items()},
                             "graph": ident["graph"], "common": {k: v for k, v in ident["common_audience"].items() if k not in ("assumptions", "resolution")},
                             "cert": {k: cert["certificate"][k] for k in ("least_squares", "irls_optimized", "radius_reduction", "status", "direction_in_estimable_subspace")},
                             "acq": acq["closed_form"]})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
