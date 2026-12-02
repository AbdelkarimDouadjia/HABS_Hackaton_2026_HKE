"""CONVERGENCE: assignment-aware stimulus graph, block-adjusted descriptors and targeted acquisition (catalog).

**Population:**

- **Rows used:** the training-label rows of the 211-code allowlist, i.e. cohorts 2–5 with valid arousal ratings,
  cohort 1 and the `testsubject` theme dropped.
- **Authority:** the count must equal `non_c1_codes_passing_table_checks` of the pinned exclusion proof
  `H100_NON_C1_DEPLOYMENT/C1_EXCLUSION_PROOF.json`, which was computed on the same label file and covers all 36
  protected and 29 masked codes. This is a count-and-source match; the proof stores no ID list.
- **Ratings:** repeated ratings of a video by one participant are averaged first.
- **Output:** no participant-level membership is written.

**Model:** R_iv = alpha_{i,theme(v)} + mu_v + e_iv.

- **Per theme:** each participant × theme block with clip set C_b contributes L_b = I_{C_b} - 11^T/|C_b| to the
  information matrix. L_t = sum_b L_b is a weighted graph Laplacian.
- **Estimable contrasts:** a contrast c (with c^T 1 = 0) is estimable iff it lies in the column space of L_t, i.e.
  c is orthogonal to the indicator vector of every connected component.
- **Variance:** Var(c^T mu_hat) = sigma² c^T L_t^+ c (effective resistance for a pair contrast) under homoscedastic
  errors.
- **Caveat:** connectivity is not causal identification. Assignment was partly individualized (questionnaire-
  informed), so a participant-preference / stimulus interaction is not excluded: the missing-not-at-random caveat.

**Descriptors compared:**

- **A:** participant-balanced marginal means, theme-centered.
- **B:** block-adjusted least squares, mu_hat = L_t^+ sum_b (block-centered ratings), the minimum-norm solution in
  each theme; a mean-zero contrast within a component.
- **C:** not used. Every theme is connected, so no regularization is needed, and none is used to hide
  disconnection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROOF = Path("F:/HABS_Competition_Sprint_2026/H100_NON_C1_DEPLOYMENT/C1_EXCLUSION_PROOF.json")


def load_allowlisted(labels: Path, proof: Path = PROOF) -> tuple[pd.DataFrame, dict]:
    f = pd.read_csv(labels, usecols=["cohort", "participant_id", "day", "video", "video_theme", "rating_arousal"])
    f["rating_arousal"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f = f[f.cohort.isin([2, 3, 4, 5]) & f.video_theme.astype(str).ne("testsubject")].dropna(subset=["rating_arousal", "video"])
    f["pid"] = f.participant_id.astype(str)
    pr = json.loads(proof.read_text(encoding="utf-8"))
    sha = hashlib.sha256(labels.read_bytes()).hexdigest()
    auth = {"proof_policy": pr.get("policy"), "proof_passed": pr.get("passed"),
            "proof_labels_sha256_matches": pr["source_metadata_sha256"]["labels_train.csv"] == sha,
            "allowlist_count": int(f.pid.nunique()), "proof_non_c1_count": pr["non_c1_codes_passing_table_checks"],
            "protected_codes_covered": pr["protected_codes_covered_by_c1_exclusion"], "masked_excluded": pr["masked_recorded_codes_excluded"]}
    from physiotrust.design import verdict as V
    part = Path("F:/HABS_Competition_Sprint_2026/H100_NON_C1_DEPLOYMENT/qa/c2-local-input-view/participants_train.csv")
    eligible, ev = V.authoritative_allowlist(labels, part)
    auth |= {"set_check": V.verify_selection(set(f.pid.str.strip()), eligible), "eligible_set_sha256": ev["eligible_set_sha256"]}
    if not (auth["proof_passed"] and auth["proof_labels_sha256_matches"] and auth["set_check"]["sets_equal"]):
        raise RuntimeError(f"allowlist does not match the pinned exclusion proof: {auth}")
    rep = f.groupby(["pid", "video"]).size()
    auth["repeated_ratings_participant_video_pairs"] = int((rep > 1).sum())
    g = f.groupby(["pid", "video"]).agg(r=("rating_arousal", "mean"), theme=("video_theme", "first"),
                                         cohort=("cohort", "first"), day=("day", "min")).reset_index()
    themes_per_video = f.groupby("video").video_theme.nunique()
    auth["videos_with_inconsistent_theme"] = int((themes_per_video > 1).sum())
    return g, auth


def theme_laplacian(block_sets: list[list[int]], k: int) -> np.ndarray:
    L = np.zeros((k, k))
    for c in block_sets:
        m = len(c)
        if m < 2:
            continue
        idx = np.array(c)
        L[np.ix_(idx, idx)] += np.eye(m) - 1.0 / m
    return L


def components(L: np.ndarray) -> list[list[int]]:
    k = len(L)
    seen, comps = set(), []
    for s in range(k):
        if s in seen:
            continue
        stack, comp = [s], []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            stack += [v for v in range(k) if v != u and abs(L[u, v]) > 1e-12 and v not in seen]
        comps.append(sorted(comp))
    return comps


def fit(g: pd.DataFrame) -> dict:
    """Per theme: Laplacian, components, block-adjusted estimate, marginal estimate, residual SS and df."""
    out = {}
    for t, d in g.groupby("theme"):
        vids = sorted(d.video.unique())
        pos = {v: i for i, v in enumerate(vids)}
        k = len(vids)
        blocks = [[pos[v] for v in b.video] for _, b in d.groupby("pid")]
        L = theme_laplacian(blocks, k)
        rhs = np.zeros(k)
        for _, b in d.groupby("pid"):
            if len(b) < 2:
                continue
            rhs[[pos[v] for v in b.video]] += b.r.to_numpy() - b.r.mean()
        Lp = np.linalg.pinv(L)
        mu_b = Lp @ rhs
        marg = d.groupby("video").r.mean().reindex(vids).to_numpy()
        ss, df = 0.0, 0
        for _, b in d.groupby("pid"):
            if len(b) < 2:
                continue
            idx = [pos[v] for v in b.video]
            e = (b.r.to_numpy() - b.r.mean()) - (mu_b[idx] - mu_b[idx].mean())
            ss += float(e @ e)
            df += len(b) - 1
        comps = components(L)
        out[t] = {"videos": vids, "L": L, "Lp": Lp, "mu_block": mu_b, "mu_marginal": marg - marg.mean(),
                  "components": comps, "rank": int(np.linalg.matrix_rank(L, tol=1e-9)), "resid_ss": ss,
                  "resid_df_raw": df, "blocks": blocks,
                  "raters": d.groupby("video").pid.nunique().reindex(vids).to_numpy()}
    return out


def audit(g: pd.DataFrame, model: dict) -> dict:
    sizes = g.groupby(["pid", "theme"]).video.nunique().value_counts().sort_index().to_dict()
    pair_corater, comp_counts, est_contrasts, weak = [], [], 0, []
    for t, m in model.items():
        k = len(m["videos"])
        comp_counts.append(len(m["components"]))
        est_contrasts += m["rank"]
        L = m["L"]
        for i in range(k):
            for j in range(i + 1, k):
                e = np.zeros(k); e[i], e[j] = 1, -1
                weak.append(float(e @ m["Lp"] @ e) if len(m["components"]) == 1 else np.inf)
    blocks_cd = g.groupby(["pid", "theme"]).agg(n=("video", "nunique"), cohort=("cohort", "first"))
    by_cohort = {str(c): {str(k): int(v) for k, v in b.n.value_counts().sort_index().items()} for c, b in blocks_cd.groupby("cohort")}
    rv = g.groupby("video").pid.nunique()
    w = np.array([x for x in weak if np.isfinite(x)])
    total_df = sum(m["resid_df_raw"] for m in model.values()) - est_contrasts
    sigma2 = sum(m["resid_ss"] for m in model.values()) / max(total_df, 1)
    return {"themes": len(model), "videos": int(sum(len(m["videos"]) for m in model.values())),
            "raters_per_video_min_median_max": [int(rv.min()), float(rv.median()), int(rv.max())],
            "participant_theme_blocks_by_distinct_clips": {str(k): int(v) for k, v in sizes.items()},
            "blocks_by_cohort_and_size": by_cohort,
            "themes_by_component_count": {str(k): int(v) for k, v in pd.Series(comp_counts).value_counts().sort_index().items()},
            "independent_contrast_dimensions": int(est_contrasts),
            "possible_contrast_dimensions": int(sum(len(m["videos"]) - 1 for m in model.values())),
            "pairwise_comparisons": int(sum(len(m["videos"]) * (len(m["videos"]) - 1) // 2 for m in model.values())),
            "pair_effective_resistance_min_median_max": [float(w.min()), float(np.median(w)), float(w.max())],
            "residual_sigma2_block_model": float(sigma2), "residual_df": int(total_df),
            "assignment": "observed, partly questionnaire-informed (not randomized): connectivity is not causal identification"}


def split_half_reliability(g: pd.DataFrame, reps: int = 100, seed: int = 20261203) -> dict:
    """Participant-disjoint halves; correlation across halves of the within-theme centered descriptor, A vs B."""
    rng = np.random.default_rng(seed)
    people = g.pid.unique()
    ra, rb, cross = [], [], []
    for _ in range(reps):
        h = set(rng.permutation(people)[: len(people) // 2])
        m1, m2 = fit(g[g.pid.isin(h)]), fit(g[~g.pid.isin(h)])
        a1, a2, b1, b2 = [], [], [], []
        for t in m1:
            if t not in m2 or m1[t]["videos"] != m2[t]["videos"] or len(m1[t]["components"]) > 1 or len(m2[t]["components"]) > 1:
                continue
            a1 += list(m1[t]["mu_marginal"]); a2 += list(m2[t]["mu_marginal"])
            b1 += list(m1[t]["mu_block"]); b2 += list(m2[t]["mu_block"])
        ra.append(np.corrcoef(a1, a2)[0, 1]); rb.append(np.corrcoef(b1, b2)[0, 1]); cross.append(np.corrcoef(a1, b1)[0, 1])
    q = lambda x: [float(np.quantile(x, .025)), float(np.median(x)), float(np.quantile(x, .975))]
    d = np.array(rb) - np.array(ra)
    return {"reps": reps, "split_half_r_marginal_A": q(ra), "split_half_r_block_adjusted_B": q(rb),
            "B_minus_A_split_half_r": q(d), "share_B_better": float((d > 0).mean()),
            "within_half_corr_A_vs_B": q(cross),
            "reading": "participant-disjoint halves; quantiles across random halves (not independent experiments)"}


def acquisition(model: dict, sigma2: float, target_se: float) -> dict:
    """For the weakest-connected within-theme pair contrast: exact effect of one added participant block of each
    candidate type, and the number of identical added blocks needed for a target SE, under the fitted sigma²."""
    best = None
    for t, m in model.items():
        if len(m["components"]) > 1:
            continue
        k = len(m["videos"])
        for i in range(k):
            for j in range(i + 1, k):
                e = np.zeros(k); e[i], e[j] = 1, -1
                r = float(e @ m["Lp"] @ e)
                if best is None or r > best[0]:
                    best = (r, t, i, j)
    r0, t, i, j = best
    m = model[t]
    k = len(m["videos"])
    e = np.zeros(k); e[i], e[j] = 1, -1
    cands = {}
    for name, block in {"target_pair": [i, j], **{f"pair_{a}{b}": [a, b] for a in range(k) for b in range(a + 1, k) if {a, b} != {i, j}},
                        "full_triple": list(range(k))}.items():
        L1 = m["L"] + theme_laplacian([block], k)
        cands[name] = float(e @ np.linalg.pinv(L1) @ e)
    need = sigma2 / target_se ** 2  # required 1/resistance
    blocks_needed = {}
    for name in ("target_pair", "full_triple"):
        block = [i, j] if name == "target_pair" else list(range(k))
        L1, n = m["L"].copy(), 0
        while float(e @ np.linalg.pinv(L1) @ e) > 1 / need and n < 2000:
            L1 = L1 + theme_laplacian([block], k)
            n += 1
        blocks_needed[name] = n if n < 2000 else None
    return {"target_contrast": {"theme_index": sorted(model).index(t), "clip_indices": [i, j],
                                "current_resistance": r0, "current_se": float(np.sqrt(sigma2 * r0))},
            "one_added_block_resistance": cands, "best_single_block": min(cands, key=cands.get),
            "target_se": target_se, "sigma2_used": sigma2,
            "added_blocks_needed_for_target_se": blocks_needed,
            "note": "sigma² is the pooled block-model residual (estimated, homoscedastic assumption); a projection, "
                    "not a measured requirement. No ratings were fabricated."}


def run(labels: Path, outdir: Path) -> None:
    g, auth = load_allowlisted(labels)
    model = fit(g)
    au = audit(g, model) | {"authorization": auth}
    rel = split_half_reliability(g)
    acq = acquisition(model, au["residual_sigma2_block_model"], target_se=0.25)
    info_a = sum(float(m["mu_marginal"] @ m["mu_marginal"]) for m in model.values())
    info_b = sum(float(m["mu_block"] @ m["mu_block"]) for m in model.values())
    comp = {"schema": "physiotrust.convergence.descriptor_comparison/1", "population": "211-code allowlist (cohorts 2-5)",
            "scale": "raw arousal rating units", "within_theme_ss_marginal_A": info_a, "within_theme_ss_block_B": info_b,
            "split_half": rel,
            "estimands": {"A": "marginal observed-rater mean (mixes stimulus with rater composition)",
                          "B": "within-participant contrast under the additive participant x theme model"}}
    for name, obj in (("CONVERGENCE_ASSIGNMENT_AUDIT.json", au), ("CONVERGENCE_DESCRIPTOR_COMPARISON.json", comp),
                      ("CONVERGENCE_EVIDENCE_ACQUISITION.json", acq)):
        (outdir / name).write_text(json.dumps(obj, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"audit": {k: au[k] for k in ("participant_theme_blocks_by_distinct_clips", "themes_by_component_count",
                      "independent_contrast_dimensions", "pairwise_comparisons", "pair_effective_resistance_min_median_max",
                      "residual_sigma2_block_model")}, "split_half": {k: rel[k] for k in ("split_half_r_marginal_A", "split_half_r_block_adjusted_B",
                      "B_minus_A_split_half_r", "share_B_better", "within_half_corr_A_vs_B")}, "ss": [info_a, info_b],
                      "acq": {k: acq[k] for k in ("target_contrast", "best_single_block", "added_blocks_needed_for_target_se")}}, default=float))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    run(a.labels, a.outdir)
