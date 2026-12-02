"""ATLAS runner: information frontier, baselines, certificates, inverse problem, descriptor uncertainty.

    python -B -W ignore -m physiotrust.design.atlas_runner --labels LABELS_CSV --outdir OUTDIR

Stimulus side only: cohorts 2-5; cohort 1 and the testsubject theme are dropped in code; no physiology is read.
The descriptor is the participant-balanced mean arousal rating per video, z-scored (ddof=1), as in
`audit_design.label_audit` and Neon's `load_real_habs_stimulus_inventory`.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust.design import audit_design as AD, catalog_design as CD

BUDGETS = (20, 30, 50, 80, 100)
SEED = 20261202


def _catalog(norms: pd.DataFrame) -> CD.Catalog:
    return CD.Catalog.make(norms.A.to_numpy(), norms.video_theme.astype(str).to_numpy())


def _top_pair_rule(cat: CD.Catalog, n: int) -> float:
    pairs = sorted((max(CD._ss(cat.values[list(p)]) for p in itertools.combinations(g.tolist(), 2))
                    for g in cat.theme_groups()), reverse=True)
    return float(sum(pairs[: n // 2])) if n % 2 == 0 else float("nan")


def _top_pair_selection(cat: CD.Catalog, n: int) -> list[int]:
    best = []
    for g in cat.theme_groups():
        pair = max(itertools.combinations(g.tolist(), 2), key=lambda p: CD._ss(cat.values[list(p)]))
        best.append((CD._ss(cat.values[list(pair)]), pair))
    best.sort(key=lambda x: -x[0])
    return sorted(c for _, pr in best[: n // 2] for c in pr)


def descriptor_uncertainty(labels: Path, splits: int = 100, n: int = 50, seed: int = SEED) -> dict:
    """Cross-fitted design evaluation: select on one random half of the raters, score every arm on the other half's
    norms (both directions). Arms: exact optimum, top-contrast rule, random pairs, random-theme max-contrast pair,
    uniform sampling. The held-out half's own optimum is also noise-inflated, so 'share of held-out optimum' is a
    pessimistic reading; arm-to-arm ratios on the same held-out norms are the fair comparison."""
    f = pd.read_csv(labels, usecols=["cohort", "participant_id", "video", "video_theme", "rating_arousal", "day"])
    f["rating_arousal"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f = f[f.cohort.isin(AD.COHORTS) & f.video_theme.astype(str).ne("testsubject")].dropna(
        subset=["rating_arousal", "video", "day"])
    f["pid"] = f.participant_id.astype(str)
    pm = f.groupby(["video", "pid"]).rating_arousal.mean().rename("r").reset_index()
    theme = f.groupby("video").video_theme.first().astype(str)
    videos = pm.groupby("video").r.mean().index
    rng = np.random.default_rng(seed)
    people = pm.pid.unique()

    def norms(mask):
        a = pm[mask].groupby("video").r.mean().reindex(videos)
        return None if a.isna().any() else CD.Catalog.make(((a - a.mean()) / a.std()).to_numpy(), theme[videos].to_numpy())

    rows = []
    for _ in range(splits):
        h = pm.pid.isin(set(rng.permutation(people)[: len(people) // 2]))
        ca, cb = norms(h), norms(~h)
        if ca is None or cb is None:
            continue
        for sel_cat, ev in ((ca, cb), (cb, ca)):
            opt_sel = CD.solve_exact(sel_cat, n, exact=True)["selection"]
            top_sel = _top_pair_selection(sel_cat, n)
            pe = CD.paired_theme_expectations(ev, n // 2)
            i_opt, i_top = CD.information(ev, opt_sel), CD.information(ev, top_sel)
            rows.append({"opt": i_opt, "top": i_top, "rand_pair": pe["random_pair"], "max_pair": pe["max_contrast_pair"],
                         "uniform": CD.uniform_expectation(ev, n), "heldout_opt": CD.frontier(ev, [n])[n],
                         "uniform_equiv": CD.uniform_equivalent_budget(ev, i_opt)})
    d = pd.DataFrame(rows)
    q = lambda x: [float(np.quantile(x, .025)), float(np.median(x)), float(np.quantile(x, .975))]
    return {"evaluations": int(len(d)), "budget": n,
            "heldout_information": {k: q(d[k]) for k in ("opt", "top", "rand_pair", "max_pair", "uniform", "heldout_opt")},
            "opt_over_top_rule": q(d.opt / d.top), "opt_over_random_pair": q(d.opt / d.rand_pair),
            "opt_over_max_contrast_pair": q(d.opt / d.max_pair), "opt_over_uniform": q(d.opt / d.uniform),
            "cross_fitted_uniform_equivalent_budget": q(d.uniform_equiv),
            "share_of_heldout_optimum_pessimistic": q(d.opt / d.heldout_opt),
            "reading": "select on rater half A, score on half B (and B->A). Half-panel norms are noisier than the full "
                       "panel, so absolute values differ from the full-panel frontier; ratios are on identical norms."}


def run(labels: Path, outdir: Path) -> tuple[dict, dict]:
    lab, norms = AD.label_audit(labels)
    cat = _catalog(norms)
    rng = np.random.default_rng(SEED)
    full = CD.frontier(cat, range(len(cat.values) + 1))
    total_ss = float(((cat.values - cat.values.mean()) ** 2).sum())
    i_all = CD.information(cat, range(len(cat.values)))
    rows = {}
    for n in BUDGETS:
        eu = CD.uniform_expectation(cat, n)
        pe = CD.paired_theme_expectations(cat, n // 2)
        rows[str(n)] = {"opt_exact": full[n], "top_contrast_theme_pairs_rule": _top_pair_rule(cat, n),
                        "uniform_expected": eu, "opt_over_uniform": full[n] / eu,
                        "uniform_equivalent_budget": CD.uniform_equivalent_budget(cat, full[n]),
                        "random_themes_random_pair_expected": pe["random_pair"],
                        "random_themes_max_contrast_pair_expected": pe["max_contrast_pair"],
                        "opt_over_random_pair": full[n] / pe["random_pair"],
                        "opt_over_max_contrast_pair": full[n] / pe["max_contrast_pair"]}
    g50, ls50 = CD.greedy(cat, 50), CD.local_search(cat, 50, rng, restarts=4, iters=3000)
    sens = []
    for ratio in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.35, 4.5):  # sigma / target SE; the only scale-free quantity
        r = CD.minimum_budget(cat, ratio, 1.0)
        sens.append({"sigma_over_target_se": ratio, **{k: v for k, v in r.items() if k != "certificate"}})
    frontier_out = {
        "schema": "physiotrust.atlas.information_frontier/1",
        "descriptor": "participant-balanced mean arousal rating per video (cohorts 2-5), z-scored ddof=1",
        "labels_sha256": lab["labels_sha256"], "clips": int(len(cat.values)), "themes": len(cat.theme_groups()),
        "clips_per_theme": sorted({len(g) for g in cat.theme_groups()}),
        "total_descriptor_ss": total_ss, "within_theme_information_all": i_all, "within_theme_share": i_all / total_ss,
        "frontier_exact": {str(k): v for k, v in full.items()},
        "budget_comparisons": rows,
        "heuristics_n50": {"greedy_marginal": g50["information"], "local_search_swap": ls50["information"]},
        "inverse_problem_sensitivity": sens,
        "inverse_problem_note": "Var(beta_hat) = sigma^2 / I under a homoscedastic fixed-effect model. No authorized "
                                "residual scale is available locally, so only the scale-free frontier is given.",
        "descriptor_uncertainty": descriptor_uncertainty(labels),
        "not_a_measure_of": ["physiological effect size", "prediction accuracy", "participant time savings"],
        "uniform_equivalent_note": "IN-SAMPLE: the full-panel optimum is selected and scored on the same norms. "
                                   "See descriptor_uncertainty for cross-fitted values. 1/E[I] is not E[estimator variance].",
    }
    s50 = CD.solve_exact(cat, 50, exact=True)
    tv = CD.two_visit_interval(cat, 50, rng, restarts=400)
    cert = {
        "schema": "physiotrust.atlas.optimality_certificates/1",
        "single_visit": {str(n): {"objective": full[n], "status": "exact",
                                   "method": "exhaustive per-theme options + DP multiple-choice knapsack",
                                   "constraint": f"exactly {n} distinct clips; unit cost; within-theme FE information"}
                         for n in BUDGETS},
        "single_visit_n50_selection_recomputed": s50["recomputed_information"],
        "two_visit_theme_disjoint_50_50": {k: v for k, v in tv.items() if k != "selection"},
        "two_visit_assumptions": ["identical per-clip availability in both visits", "unit cost",
                                  "additive within-theme information", "themes disjoint across visits",
                                  "union of the visits is a feasible single-visit design with exactly 100 clips"],
        "neon_reported_two_visit": {"visit1": 8.3505629770, "visit2": 8.0625110748,
                                    "gap_to_upper_bound": tv["upper_bound"] - 8.0625110748},
        "reproduction": "python -B -W ignore -m physiotrust.design.atlas_runner --labels <labels_train.csv> --outdir <dir>",
        "seed": SEED,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    for name, obj in (("ATLAS_INFORMATION_FRONTIER.json", frontier_out), ("ATLAS_OPTIMALITY_CERTIFICATES.json", cert)):
        (outdir / name).write_text(json.dumps(obj, indent=1, allow_nan=True, default=float) + "\n", encoding="utf-8")
    return frontier_out, cert


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    a = p.parse_args()
    fr, cert = run(a.labels, a.outdir)
    print(json.dumps({"opt": {k: fr["budget_comparisons"][k]["opt_exact"] for k in fr["budget_comparisons"]},
                      "two_visit_gap": cert["two_visit_theme_disjoint_50_50"].get("absolute_gap"),
                      "cross_fitted": {k: fr["descriptor_uncertainty"][k] for k in ("opt_over_top_rule", "opt_over_random_pair", "opt_over_max_contrast_pair", "cross_fitted_uniform_equivalent_budget")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
